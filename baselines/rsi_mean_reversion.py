import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import sys

import pandas as pd
import numpy as np

try:
    from baselines.risk_utils import (
        compute_atr,
        daily_loss_limit_hit,
        risk_settings,
        size_position,
        update_trailing_stop,
    )
except ModuleNotFoundError:
    # Fallback when running as a script without package resolution.
    from risk_utils import (
        compute_atr,
        daily_loss_limit_hit,
        risk_settings,
        size_position,
        update_trailing_stop,
    )

# Force a non-GUI backend for chart saving.
os.environ.setdefault("MPLBACKEND", "Agg")

# Ensure project root is on sys.path when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class RSIDecision:
    date: str
    signal: int
    rsi: float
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


def _fetch_prices(symbol: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    end_dt = datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)
    data = yf.download(
        symbol,
        start=start_date,
        end=end_dt.strftime("%Y-%m-%d"),
        interval=interval,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if data.empty:
        raise ValueError(
            f"No price data for {symbol} between {start_date} and {end_date}."
        )
    return data


def _resample_to_4h(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)
    data = data.sort_index()
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Adj Close": "last" if "Adj Close" in data.columns else "last",
        "Volume": "sum",
    }
    agg = {k: v for k, v in agg.items() if k in data.columns}
    return data.resample("4h").agg(agg).dropna()


def _is_intraday(interval: str) -> bool:
    return interval.lower() not in {"1d", "1wk", "1mo"}


def _intraday_supported(start_date: str) -> bool:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    return (datetime.utcnow() - start_dt).days <= 730


def _compute_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    # Use NaN (not pd.NA) to keep the dtype numeric-safe for astype.
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return pd.to_numeric(rsi, errors="coerce").fillna(50.0).astype(float)


def run_rsi_mean_reversion(
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float,
    period: int,
    lower: float,
    upper: float,
    interval: str,
) -> list[RSIDecision]:
    actual_interval = interval
    if _is_intraday(interval) and not _intraday_supported(start_date):
        actual_interval = "1d"
        print("INFO: Intraday data unavailable for this date range; using daily data.")

    try:
        data = _fetch_prices(symbol, start_date, end_date, actual_interval)
    except ValueError:
        if _is_intraday(actual_interval):
            print("INFO: Intraday fetch failed; falling back to daily data.")
            actual_interval = "1d"
            data = _fetch_prices(symbol, start_date, end_date, actual_interval)
        else:
            raise

    if actual_interval != "1d":
        data = _resample_to_4h(data)

    price_col = "Close" if "Close" in data.columns else "Adj Close"
    data["rsi"] = _compute_rsi(data[price_col], period)
    settings = risk_settings()
    atr_series = compute_atr(data, settings["ATR_PERIOD"])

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

    decisions: list[RSIDecision] = []

    for idx, row in data.iterrows():
        trade_date = (
            idx.strftime("%Y-%m-%d %H:%M")
            if actual_interval != "1d"
            else idx.strftime("%Y-%m-%d")
        )
        price = float(row[price_col])
        rsi = float(row["rsi"])
        atr = float(atr_series.loc[idx]) if idx in atr_series.index else 0.0

        signal = 0
        if rsi < lower:
            signal = 1
        elif rsi > upper:
            signal = -1

        # Reset daily counters on day change.
        day_key = idx.strftime("%Y-%m-%d")
        if current_day != day_key:
            current_day = day_key
            if position_side == "long":
                day_start_equity = cash + qty * price
            elif position_side == "short":
                day_start_equity = cash - qty * price
            else:
                day_start_equity = cash
            day_realized_pnl = 0.0

        action = "HOLD"
        realized_pnl = 0.0

        # Manage exits first.
        if position_side == "long":
            if price <= stop_price and stop_price > 0:
                cash += qty * price
                realized_pnl = (price - entry_price) * qty
                qty = 0
                position_side = None
                action = "EXIT_LONG_STOP"
            elif price >= take_profit_price and take_profit_price > 0:
                cash += qty * price
                realized_pnl = (price - entry_price) * qty
                qty = 0
                position_side = None
                action = "EXIT_LONG_TP"
        elif position_side == "short":
            if price >= stop_price and stop_price > 0:
                cash -= qty * price
                realized_pnl = (entry_price - price) * qty
                qty = 0
                position_side = None
                action = "EXIT_SHORT_STOP"
            elif price <= take_profit_price and take_profit_price > 0:
                cash -= qty * price
                realized_pnl = (entry_price - price) * qty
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

        # Trailing stop after +1R.
        if position_side is not None and qty > 0:
            r_value = abs(entry_price - stop_price)
            if r_value > 0 and entry_atr > 0:
                if position_side == "long" and (price - entry_price) >= settings["TRAIL_START_R"] * r_value:
                    trailing_enabled = True
                elif position_side == "short" and (entry_price - price) >= settings["TRAIL_START_R"] * r_value:
                    trailing_enabled = True
                if trailing_enabled:
                    stop_price = update_trailing_stop(
                        position_side, price, entry_atr, stop_price, settings["TRAIL_ATR_MULT"]
                    )

        open_positions = 1 if position_side is not None and qty > 0 else 0
        entries_blocked = False
        if daily_loss_limit_hit(day_realized_pnl, day_start_equity, settings["MAX_DAILY_LOSS_PCT"]):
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

        # Signal-based exits.
        if position_side == "long" and signal == -1 and qty > 0:
            cash += qty * price
            realized_pnl = (price - entry_price) * qty
            qty = 0
            position_side = None
            day_realized_pnl += realized_pnl
            action = "EXIT_LONG_SIGNAL"
        elif position_side == "short" and signal == 1 and qty > 0:
            cash -= qty * price
            realized_pnl = (entry_price - price) * qty
            qty = 0
            position_side = None
            day_realized_pnl += realized_pnl
            action = "EXIT_SHORT_SIGNAL"

        # Entries when flat.
        if position_side is None and not entries_blocked and signal in {1, -1}:
            if settings["SKIP_TRADE_IF_NO_ATR"] and (atr <= 0):
                entries_blocked = True
                action = "SKIP_NO_ATR"
            else:
                is_long = signal == 1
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
                    sized_qty = size_position(
                        equity=cash,
                        entry_price=price,
                        stop_price=stop_price,
                        risk_pct=risk_pct,
                        max_notional_pct=settings["MAX_NOTIONAL_PCT"],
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
                        if is_long:
                            cash -= notional
                            action = "ENTER_LONG"
                        else:
                            try:
                                cash += notional
                                action = "ENTER_SHORT"
                            except Exception as exc:
                                print(f"RISK: Short entry rejected on {trade_date}: {exc}")
                                qty = 0
                                position_side = None
                                action = "SHORT_REJECTED"

        if position_side == "long":
            equity = cash + qty * price
            shares = float(qty)
        elif position_side == "short":
            equity = cash - qty * price
            shares = float(-qty)
        else:
            equity = cash
            shares = 0.0
        decisions.append(
            RSIDecision(
                date=trade_date,
                signal=signal,
                rsi=rsi,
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
        )

    return decisions


def _save_equity_chart(decisions: list[RSIDecision], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [d.date for d in decisions]
    equity = [d.equity for d in decisions]
    initial = equity[0] if equity else 0.0

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(dates, equity, color="#9467bd", linewidth=2, label="RSI Mean Reversion")
    ax.axhline(initial, color="#2ca02c", linestyle="--", label="Initial")
    ax.set_title("RSI Mean Reversion Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_decisions_csv(decisions: list[RSIDecision], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([d.__dict__ for d in decisions]).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RSI mean reversion baseline (period 14, 30/70 default)."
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
        "--period",
        type=int,
        default=14,
        help="RSI period (default: 14).",
    )
    parser.add_argument(
        "--lower",
        type=float,
        default=30.0,
        help="Buy threshold (default: 30).",
    )
    parser.add_argument(
        "--upper",
        type=float,
        default=70.0,
        help="Sell threshold (default: 70).",
    )
    parser.add_argument(
        "--interval",
        default="60m",
        help="Data interval (default: 60m). Use 60m for 4h resample.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a chart of the equity curve.",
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

    args = parser.parse_args()
    decisions = run_rsi_mean_reversion(
        args.symbol,
        args.start,
        args.end,
        args.capital,
        args.period,
        args.lower,
        args.upper,
        args.interval,
    )
    if not decisions:
        print("No decisions produced.")
        return

    csv_path = (
        Path(args.csv_path)
        if args.csv_path
        else Path("results")
        / "baseline"
        / f"{args.symbol.upper()}_rsi_mean_reversion.csv"
    )
    plot_path = (
        Path(args.plot_path)
        if args.plot_path
        else Path("results")
        / "baseline"
        / f"{args.symbol.upper()}_rsi_mean_reversion.png"
    )

    _save_decisions_csv(decisions, csv_path)
    if args.plot:
        _save_equity_chart(decisions, plot_path)
        print(f"Chart saved to: {plot_path}")

    start = decisions[0].equity
    end = decisions[-1].equity
    profit = end - start
    return_pct = (profit / start) * 100.0 if start else 0.0
    print(f"Initial: {start:.2f}")
    print(f"Final: {end:.2f}")
    print(f"Profit: {profit:.2f}")
    print(f"Return: {return_pct:.2f}%")
    print(f"Decisions saved to: {csv_path}")


if __name__ == "__main__":
    main()
