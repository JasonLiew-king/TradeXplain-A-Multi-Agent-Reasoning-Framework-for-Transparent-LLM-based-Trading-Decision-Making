import argparse
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from langchain_community.callbacks import get_openai_callback

# Load environment variables from .env in the project root.
from dotenv import load_dotenv

# Force a non-GUI backend for headless chart updates.
os.environ.setdefault("MPLBACKEND", "Agg")

# Ensure the project root is on sys.path when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

import pandas as pd


DECISION_RE = re.compile(r"\b(BUY|SELL|HOLD)\b")

# Risk management defaults (overridden by DEFAULT_CONFIG["risk_management"]).
RISK_DEFAULTS = {
    "RISK_PCT_LONG": 0.01,
    "RISK_PCT_SHORT": 0.005,
    "MAX_NOTIONAL_PCT": 0.50,
    "STOP_ATR_MULT": 1.5,
    "TP_R_MULT": 2.0,
    "TRAIL_START_R": 1.0,
    "TRAIL_ATR_MULT": 1.0,
    "MAX_DAILY_LOSS_PCT": 0.03,
    "MAX_OPEN_POSITIONS": 5,
    "ATR_PERIOD": 14,
    # If ATR is unavailable, skip the trade to avoid undefined risk.
    "SKIP_TRADE_IF_NO_ATR": True,
}


@dataclass(frozen=True)
class DailyDecision:
    date: str
    decision: str
    price: float
    cash: float
    shares: float
    equity: float
    position_side: str
    qty: int
    entry_price: float
    stop_price: float
    take_profit_price: float
    trailing_enabled: bool
    atr: float
    action: str
    realized_pnl: float
    day_realized_pnl: float
    entries_blocked: bool


def _normalize_decision(raw_decision: str) -> str:
    if not raw_decision:
        return "HOLD"
    match = DECISION_RE.search(raw_decision.upper())
    return match.group(1) if match else "HOLD"


def _fetch_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    import yfinance as yf

    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)

    data = yf.download(
        symbol,
        start=start_date,
        end=end_dt.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )

    if data.empty:
        raise ValueError(
            f"No price data for {symbol} between {start_date} and {end_date}."
        )

    return data


def _risk_settings(config: dict) -> dict:
    settings = RISK_DEFAULTS.copy()
    settings.update(config.get("risk_management", {}))
    return settings


def _compute_atr(data: pd.DataFrame, period: int) -> pd.Series:
    high = data["High"]
    low = data["Low"]
    close = data["Close"] if "Close" in data.columns else data["Adj Close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def _size_position(
    equity: float,
    entry_price: float,
    stop_price: float,
    risk_pct: float,
    max_notional_pct: float,
) -> int:
    per_share_risk = abs(entry_price - stop_price)
    if per_share_risk <= 0:
        return 0

    dollar_risk_allowed = equity * risk_pct
    raw_qty = int(dollar_risk_allowed // per_share_risk)
    if raw_qty <= 0:
        return 0

    max_notional = equity * max_notional_pct
    max_qty_by_notional = int(max_notional // entry_price)
    qty = min(raw_qty, max_qty_by_notional)
    return max(qty, 0)


def _update_trailing_stop(
    side: str,
    price: float,
    atr: float,
    current_stop: float,
    trail_atr_mult: float,
) -> float:
    if atr <= 0:
        return current_stop
    if side == "long":
        return max(current_stop, price - trail_atr_mult * atr)
    if side == "short":
        return min(current_stop, price + trail_atr_mult * atr)
    return current_stop


def _daily_loss_limit_hit(day_realized_pnl: float, day_start_equity: float, max_daily_loss_pct: float) -> bool:
    if day_start_equity <= 0:
        return False
    return day_realized_pnl <= -max_daily_loss_pct * day_start_equity


def _apply_transaction_costs(
    price: float,
    qty: int,
    settings: dict,
    is_entry: bool,
) -> float:
    """Return the total transaction cost (fee + slippage) for a trade."""
    notional = qty * price
    fee = notional * settings.get("FEE_PCT", 0.0)
    slippage = notional * settings.get("SLIPPAGE_BPS", 0) / 10_000
    return fee + slippage


def _run_daily_backtest(
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float,
    debug: bool,
    plot_path: Path,
    csv_path: Path,
    config_overrides: dict = None,
    agent_system=None,
) -> list[DailyDecision]:
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    config = DEFAULT_CONFIG.copy()
    config["deep_think_llm"] = "gpt-4o"
    config["quick_think_llm"] = "gpt-4o-mini"
    config["max_debate_rounds"] = 1
    config["data_vendors"] = {
        "core_stock_apis": "yfinance",
        "technical_indicators": "yfinance",
        "fundamental_data": "alpha_vantage",
        "news_data": "alpha_vantage",
    }
    if config_overrides:
        config.update(config_overrides)

    execution_mode = config.get("execution_mode", "realistic")
    ideal_mode = execution_mode == "ideal"

    if agent_system is not None:
        ta = agent_system
    else:
        ta = TradingAgentsGraph(
            selected_analysts=["market", "social", "news", "fundamentals"],
            debug=debug,
            config=config,
        )

    data = _fetch_prices(symbol, start_date, end_date)
    price_col = "Close" if "Close" in data.columns else "Adj Close"
    settings = _risk_settings(config)
    atr_series = _compute_atr(data, settings["ATR_PERIOD"])

    cash = capital
    position_side: Optional[str] = None  # "long" | "short" | None
    qty = 0
    entry_price = 0.0
    stop_price = 0.0
    take_profit_price = 0.0
    trailing_enabled = False
    entry_atr = 0.0

    day_start_equity = capital
    day_realized_pnl = 0.0
    current_day = None

    decisions: list[DailyDecision] = []

    # ── Resume: restore state from existing CSV if present ───────────
    processed_dates: set[str] = set()
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        if not existing_df.empty:
            # Deduplicate — keep last occurrence of each date (handles restart artifacts)
            existing_df = existing_df.drop_duplicates(subset="date", keep="last")
            existing_df = existing_df.sort_values("date").reset_index(drop=True)
            last = existing_df.iloc[-1]

            # Restore portfolio state
            cash            = float(last["cash"])
            qty             = int(last["qty"])
            raw_side        = str(last["position_side"])
            position_side   = raw_side if raw_side != "flat" else None
            entry_price     = float(last["entry_price"])
            stop_price      = float(last["stop_price"])
            take_profit_price = float(last["take_profit_price"])
            trailing_enabled = str(last["trailing_enabled"]).lower() == "true"

            # Reconstruct entry_atr from stop distance (stop_dist = STOP_ATR_MULT * entry_atr)
            stop_atr_mult = settings.get("STOP_ATR_MULT", 1.0)
            if position_side is not None and stop_price > 0 and stop_atr_mult > 0:
                entry_atr = abs(entry_price - stop_price) / stop_atr_mult
            else:
                entry_atr = 0.0

            # Restore decisions list so the equity chart includes prior days
            decisions = [DailyDecision(**row) for row in existing_df.to_dict("records")]
            processed_dates = set(existing_df["date"].astype(str).tolist())

            last_date = sorted(processed_dates)[-1]
            print(f"[RESUME] Restored {len(processed_dates)} completed days. "
                  f"Last completed: {last_date}. Continuing from next trading day...")

    # ── Cost + time tracking ──────────────────────────────────────────
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0
    total_elapsed_seconds = 0.0
    cost_rows: list[dict] = []
    run_start_time = time.time()

    # Restore cost history from previous sessions (mirrors decisions resume logic)
    cost_csv_path = csv_path.parent / (csv_path.stem + "_cost.csv")
    if cost_csv_path.exists() and processed_dates:
        existing_cost = pd.read_csv(cost_csv_path)
        if not existing_cost.empty:
            # Keep only rows whose dates are already in processed_dates
            existing_cost = existing_cost[
                existing_cost["date"].astype(str).isin(processed_dates)
            ]
            if not existing_cost.empty:
                cost_rows = existing_cost.to_dict("records")
                total_input_tokens  = int(existing_cost["input_tokens"].sum())
                total_output_tokens = int(existing_cost["output_tokens"].sum())
                total_cost_usd      = float(existing_cost["cost_usd"].sum())
                total_elapsed_seconds = float(existing_cost.get("elapsed_seconds", pd.Series([0])).sum())
                print(f"[RESUME] Restored {len(cost_rows)} cost rows. "
                      f"Cumulative cost so far: ${total_cost_usd:.4f}")

    for idx, row in data.iterrows():
        trade_date = idx.strftime("%Y-%m-%d")
        if trade_date in processed_dates:
            continue  # already processed in a previous run — skip

        price = float(row[price_col])
        atr = float(atr_series.loc[idx]) if idx in atr_series.index else 0.0

        # Reset daily counters on day change.
        if current_day != trade_date:
            current_day = trade_date
            day_start_equity = cash + qty * price if position_side == "long" else cash - qty * price if position_side == "short" else cash
            day_realized_pnl = 0.0

        action = "HOLD"
        realized_pnl = 0.0

        # ── Get the model's decision (with cost + time tracking) ─────────
        day_start_time = time.time()
        with get_openai_callback() as cb:
            _, decision_raw = ta.propagate(symbol, trade_date)
        day_elapsed = time.time() - day_start_time

        day_input  = cb.prompt_tokens
        day_output = cb.completion_tokens
        day_cost   = cb.total_cost
        total_input_tokens  += day_input
        total_output_tokens += day_output
        total_cost_usd      += day_cost
        total_elapsed_seconds += day_elapsed

        cost_rows.append({
            "date":                trade_date,
            "input_tokens":        day_input,
            "output_tokens":       day_output,
            "total_tokens":        day_input + day_output,
            "cost_usd":            round(day_cost, 6),
            "cumulative_cost_usd": round(total_cost_usd, 6),
            "elapsed_seconds":     round(day_elapsed, 1),
        })

        print(
            f"[COST] {trade_date} | "
            f"in={day_input:,} out={day_output:,} | "
            f"day=${day_cost:.4f} | total=${total_cost_usd:.4f} | "
            f"time={day_elapsed:.1f}s"
        )

        decision = _normalize_decision(decision_raw)

        if ideal_mode:
            # ── IDEAL MODE: zero friction, full capital allocation ────
            # Exit existing position on signal reversal or opposing signal
            if position_side == "long" and decision in ("SELL", "HOLD"):
                cash += qty * price
                realized_pnl = (price - entry_price) * qty
                day_realized_pnl += realized_pnl
                qty = 0
                position_side = None
                action = "EXIT_LONG_SIGNAL"
            elif position_side == "short" and decision in ("BUY", "HOLD"):
                cash -= qty * price
                realized_pnl = (entry_price - price) * qty
                day_realized_pnl += realized_pnl
                qty = 0
                position_side = None
                action = "EXIT_SHORT_SIGNAL"

            # Enter new position with full capital
            if position_side is None and decision in ("BUY", "SELL"):
                is_long = decision == "BUY"
                qty = int(cash // price) if is_long else int(cash // price)
                if qty > 0:
                    entry_price = price
                    entry_atr = 0.0
                    stop_price = 0.0
                    take_profit_price = 0.0
                    trailing_enabled = False
                    position_side = "long" if is_long else "short"
                    if is_long:
                        cash -= qty * price
                        action = "ENTER_LONG"
                    else:
                        cash += qty * price
                        action = "ENTER_SHORT"

            entries_blocked = False

        else:
            # ── REALISTIC MODE: full risk management ──────────────────

            # First, manage exits for existing positions.
            if position_side == "long":
                if price <= stop_price and stop_price > 0:
                    cash += qty * price
                    realized_pnl = (price - entry_price) * qty
                    # Deduct transaction costs
                    cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                    cash -= cost
                    realized_pnl -= cost
                    qty = 0
                    position_side = None
                    action = "EXIT_LONG_STOP"
                elif price >= take_profit_price and take_profit_price > 0:
                    cash += qty * price
                    realized_pnl = (price - entry_price) * qty
                    cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                    cash -= cost
                    realized_pnl -= cost
                    qty = 0
                    position_side = None
                    action = "EXIT_LONG_TP"
            elif position_side == "short":
                if price >= stop_price and stop_price > 0:
                    cash -= qty * price
                    realized_pnl = (entry_price - price) * qty
                    cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                    cash -= cost
                    realized_pnl -= cost
                    qty = 0
                    position_side = None
                    action = "EXIT_SHORT_STOP"
                elif price <= take_profit_price and take_profit_price > 0:
                    cash -= qty * price
                    realized_pnl = (entry_price - price) * qty
                    cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                    cash -= cost
                    realized_pnl -= cost
                    qty = 0
                    position_side = None
                    action = "EXIT_SHORT_TP"

            if realized_pnl != 0.0:
                day_realized_pnl += realized_pnl
                trailing_enabled = False
                entry_price = 0.0
                stop_price = 0.0
                take_profit_price = 0.0
                entry_atr = 0.0

            # If still in a position, manage trailing stop.
            if position_side is not None and qty > 0:
                r_value = abs(entry_price - stop_price)
                if r_value > 0 and entry_atr > 0:
                    if position_side == "long" and (price - entry_price) >= settings["TRAIL_START_R"] * r_value:
                        trailing_enabled = True
                    elif position_side == "short" and (entry_price - price) >= settings["TRAIL_START_R"] * r_value:
                        trailing_enabled = True
                    if trailing_enabled:
                        stop_price = _update_trailing_stop(
                            position_side, price, entry_atr, stop_price, settings["TRAIL_ATR_MULT"]
                        )

            open_positions = 1 if position_side is not None and qty > 0 else 0
            entries_blocked = False
            if _daily_loss_limit_hit(day_realized_pnl, day_start_equity, settings["MAX_DAILY_LOSS_PCT"]):
                entries_blocked = True
                print(
                    f"RISK: Daily loss limit hit on {trade_date}. "
                    f"Day PnL={day_realized_pnl:.2f}, limit={-settings['MAX_DAILY_LOSS_PCT'] * day_start_equity:.2f}. "
                    "Blocking new entries."
                )
            if open_positions >= settings["MAX_OPEN_POSITIONS"]:
                entries_blocked = True
                print(
                    f"RISK: Max open positions reached ({settings['MAX_OPEN_POSITIONS']}). "
                    f"Blocking new entries on {trade_date}."
                )

            # Exit logic based on decision when in a position.
            if position_side == "long" and decision == "SELL" and qty > 0:
                cash += qty * price
                realized_pnl = (price - entry_price) * qty
                cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                cash -= cost
                realized_pnl -= cost
                qty = 0
                position_side = None
                day_realized_pnl += realized_pnl
                action = "EXIT_LONG_SIGNAL"
            elif position_side == "short" and decision == "BUY" and qty > 0:
                cash -= qty * price
                realized_pnl = (entry_price - price) * qty
                cost = _apply_transaction_costs(price, qty, settings, is_entry=False)
                cash -= cost
                realized_pnl -= cost
                qty = 0
                position_side = None
                day_realized_pnl += realized_pnl
                action = "EXIT_SHORT_SIGNAL"

            # Entry logic (risk sized) when flat and not blocked.
            if position_side is None and not entries_blocked:
                if settings["SKIP_TRADE_IF_NO_ATR"] and (atr <= 0):
                    entries_blocked = True
                    action = "SKIP_NO_ATR"
                elif decision in {"BUY", "SELL"}:
                    is_long = decision == "BUY"
                    risk_pct = settings["RISK_PCT_LONG"] if is_long else settings["RISK_PCT_SHORT"]
                    stop_dist = settings["STOP_ATR_MULT"] * atr
                    if stop_dist <= 0:
                        action = "SKIP_BAD_STOP"
                    else:
                        stop_price = price - stop_dist if is_long else price + stop_dist
                        r_value = abs(price - stop_price)
                        take_profit_price = (
                            price + settings["TP_R_MULT"] * r_value
                            if is_long
                            else price - settings["TP_R_MULT"] * r_value
                        )
                        sized_qty = _size_position(
                            cash,
                            price,
                            stop_price,
                            risk_pct,
                            settings["MAX_NOTIONAL_PCT"],
                        )
                        if sized_qty < 1:
                            action = "SKIP_SIZE_LT_1"
                        else:
                            qty = sized_qty
                            entry_price = price
                            entry_atr = atr
                            trailing_enabled = False
                            position_side = "long" if is_long else "short"
                            notional = qty * price
                            # Deduct entry transaction costs
                            cost = _apply_transaction_costs(price, qty, settings, is_entry=True)
                            if is_long:
                                cash -= notional + cost
                                action = "ENTER_LONG"
                            else:
                                cash += notional - cost
                                action = "ENTER_SHORT"

        if position_side == "long":
            equity = cash + qty * price
            shares = float(qty)
        elif position_side == "short":
            # Mark-to-market short: cash minus cost to cover.
            equity = cash - qty * price
            shares = float(-qty)
        else:
            equity = cash
            shares = 0.0

        decision_row = DailyDecision(
            date=trade_date,
            decision=decision,
            price=price,
            cash=cash,
            shares=shares,
            equity=equity,
            position_side=position_side or "flat",
            qty=int(qty),
            entry_price=float(entry_price),
            stop_price=float(stop_price),
            take_profit_price=float(take_profit_price),
            trailing_enabled=bool(trailing_enabled),
            atr=float(atr),
            action=action,
            realized_pnl=float(realized_pnl),
            day_realized_pnl=float(day_realized_pnl),
            entries_blocked=bool(entries_blocked),
        )
        decisions.append(decision_row)
        _append_decision_csv(decision_row, csv_path)
        _save_equity_chart(decisions, plot_path)
        # Save cost CSV per-day so it survives crashes and accumulates across sessions
        pd.DataFrame(cost_rows).to_csv(cost_csv_path, index=False)

    # ── Save cost summary ─────────────────────────────────────────────
    if cost_rows:
        cost_csv = csv_path.parent / (csv_path.stem + "_cost.csv")
        pd.DataFrame(cost_rows).to_csv(cost_csv, index=False)
        total_run_elapsed = time.time() - run_start_time
        avg_elapsed = total_elapsed_seconds / len(cost_rows) if cost_rows else 0.0
        print(
            f"\n[COST SUMMARY] "
            f"Total input={total_input_tokens:,}  "
            f"output={total_output_tokens:,}  "
            f"tokens={total_input_tokens + total_output_tokens:,}  "
            f"TOTAL COST=${total_cost_usd:.4f}  |  "
            f"avg={avg_elapsed:.1f}s/day  total_time={total_run_elapsed/60:.1f}min"
        )
        print(f"[COST] Breakdown saved to: {cost_csv}")

    return decisions


def _save_equity_chart(decisions: list[DailyDecision], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [d.date for d in decisions]
    equity = [d.equity for d in decisions]
    initial = equity[0] if equity else 0.0

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, equity, color="#1f77b4", linewidth=2, label="Equity")
    ax.axhline(initial, color="#2ca02c", linestyle="--", label="Initial")
    ax.set_title("TradeXplain Daily Equity Curve")
    ax.set_ylabel("Value")
    ax.set_xlabel("Date")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_decisions_csv(decisions: list[DailyDecision], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([d.__dict__ for d in decisions]).to_csv(output_path, index=False)

def _append_decision_csv(decision: DailyDecision, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([decision.__dict__])
    if output_path.exists():
        row.to_csv(output_path, mode="a", header=False, index=False)
    else:
        row.to_csv(output_path, mode="w", header=True, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TradeXplain daily decisions and plot equity curve."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. NVDA")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--capital",
        type=float,
        default=1.0,
        help="Starting capital (default: 1.0).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose LLM trace output.",
    )
    parser.add_argument(
        "--plot-path",
        default=None,
        help="Optional output path for the chart PNG.",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Optional output path for the decisions CSV.",
    )
    parser.add_argument(
        "--execution-mode",
        choices=["ideal", "realistic"],
        default="realistic",
        help="Execution mode: 'ideal' (zero friction) or 'realistic' (fees+slippage).",
    )

    args = parser.parse_args()

    plot_path = (
        Path(args.plot_path)
        if args.plot_path
        else Path("results")
        / "trade_xplain"
        / f"{args.symbol}_equity.png"
    )
    csv_path = (
        Path(args.csv_path)
        if args.csv_path
        else Path("results")
        / "trade_xplain"
        / f"{args.symbol}_decisions.csv"
    )

    decisions: list[DailyDecision] = []
    try:
        decisions = _run_daily_backtest(
            args.symbol,
            args.start,
            args.end,
            args.capital,
            args.debug,
            plot_path,
            csv_path,
            config_overrides={"execution_mode": args.execution_mode},
        )
    finally:
        # Ensure we at least emit outputs from whatever we have so far.
        if decisions:
            _save_equity_chart(decisions, plot_path)
            _save_decisions_csv(decisions, csv_path)
        elif csv_path.exists():
            existing = pd.read_csv(csv_path)
            if not existing.empty:
                decisions = [
                    DailyDecision(**row) for row in existing.to_dict("records")
                ]
                _save_equity_chart(decisions, plot_path)

    if not decisions:
        print("No decisions produced.")
        return

    start = decisions[0].equity
    end = decisions[-1].equity
    profit = end - start
    return_pct = (profit / start) * 100.0 if start else 0.0

    print(f"Initial: {start:.2f}")
    print(f"Final: {end:.2f}")
    print(f"Profit: {profit:.2f}")
    print(f"Return: {return_pct:.2f}%")
    print(f"Chart saved to: {plot_path}")
    print(f"Decisions saved to: {csv_path}")


if __name__ == "__main__":
    main()
