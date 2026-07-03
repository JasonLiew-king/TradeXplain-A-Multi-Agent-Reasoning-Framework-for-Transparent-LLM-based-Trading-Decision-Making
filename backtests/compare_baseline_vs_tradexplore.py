import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

# Force a non-GUI backend for chart saving.
os.environ.setdefault("MPLBACKEND", "Agg")


def _load_tradexplore_equity(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    if "date" not in data.columns or "equity" not in data.columns:
        raise ValueError("CSV must include 'date' and 'equity' columns.")
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")
    # Keep the last equity value per day if there are duplicates.
    data = data.groupby("date", as_index=False).last()
    return data[["date", "equity"]]


def _load_baseline_equity(csv_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    if "date" not in data.columns or "equity" not in data.columns:
        raise ValueError(f"CSV must include 'date' and 'equity': {csv_path}")
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")
    data = data.groupby("date", as_index=False).last()
    return data[["date", "equity"]]


def _fetch_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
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
    data = data.reset_index()
    data.rename(columns={"Date": "date"}, inplace=True)
    return data


def _build_buy_hold_equity(
    prices: pd.DataFrame, initial_capital: float
) -> pd.DataFrame:
    price_col = "Close" if "Close" in prices.columns else "Adj Close"
    prices = prices[["date", price_col]].copy()
    prices.rename(columns={price_col: "price"}, inplace=True)
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values("date")

    buy_price = float(prices.iloc[0]["price"])
    shares = initial_capital / buy_price
    prices["equity"] = shares * prices["price"]
    return prices[["date", "equity"]]


def _save_chart(
    tradexplore: pd.DataFrame,
    buy_hold: pd.DataFrame,
    symbol: str,
    output_path: Path,
    ema_curve: Optional[pd.DataFrame] = None,
    rsi_curve: Optional[pd.DataFrame] = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        tradexplore["date"],
        tradexplore["equity"],
        label="TradeXplain (Daily)",
        color="#1f77b4",
        linewidth=2,
        marker="o",
        markersize=3,
    )
    ax.plot(
        buy_hold["date"],
        buy_hold["equity"],
        label="Buy & Hold",
        color="#2ca02c",
        linewidth=2,
        linestyle="--",
        alpha=0.8,
    )
    if ema_curve is not None and not ema_curve.empty:
        ax.plot(
            ema_curve["date"],
            ema_curve["equity"],
            label="EMA Crossover (9/21)",
            color="#ff7f0e",
            linewidth=2,
        )
    if rsi_curve is not None and not rsi_curve.empty:
        ax.plot(
            rsi_curve["date"],
            rsi_curve["equity"],
            label="RSI Mean Reversion (30/70)",
            color="#9467bd",
            linewidth=2,
        )
    ax.set_title(f"{symbol.upper()} Equity Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare TradeXplain, Buy & Hold, RSI, and EMA equity curves."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. NVDA")
    parser.add_argument(
        "--decisions-csv",
        required=True,
        help="Path to TradeXplain decisions CSV.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for the comparison chart PNG.",
    )
    parser.add_argument(
        "--buy-hold-csv",
        default=None,
        help="Optional path to Buy & Hold equity curve CSV.",
    )
    parser.add_argument(
        "--ema-csv",
        default=None,
        help="Optional path to EMA crossover CSV.",
    )
    parser.add_argument(
        "--rsi-csv",
        default=None,
        help="Optional path to RSI mean reversion CSV.",
    )
    args = parser.parse_args()

    decisions_path = Path(args.decisions_csv)
    tradexplore = _load_tradexplore_equity(decisions_path)
    if tradexplore.empty:
        raise ValueError("TradeXplain CSV is empty.")

    start_date = tradexplore["date"].iloc[0].strftime("%Y-%m-%d")
    end_date = tradexplore["date"].iloc[-1].strftime("%Y-%m-%d")
    initial_capital = float(tradexplore["equity"].iloc[0])

    buy_hold = None
    if args.buy_hold_csv:
        bh_path = Path(args.buy_hold_csv)
        if bh_path.exists():
            buy_hold = _load_baseline_equity(bh_path)
    else:
        default_bh = Path("results") / "baseline" / f"{args.symbol.upper()}_buy_hold_curve.csv"
        if default_bh.exists():
            buy_hold = _load_baseline_equity(default_bh)

    if buy_hold is None:
        prices = _fetch_prices(args.symbol, start_date, end_date)
        buy_hold = _build_buy_hold_equity(prices, initial_capital)

    ema_curve = None
    rsi_curve = None
    if args.ema_csv:
        ema_path = Path(args.ema_csv)
        if ema_path.exists():
            ema_curve = _load_baseline_equity(ema_path)
    else:
        default_ema = Path("results") / "baseline" / f"{args.symbol.upper()}_ema_crossover.csv"
        if default_ema.exists():
            ema_curve = _load_baseline_equity(default_ema)

    if args.rsi_csv:
        rsi_path = Path(args.rsi_csv)
        if rsi_path.exists():
            rsi_curve = _load_baseline_equity(rsi_path)
    else:
        default_rsi = Path("results") / "baseline" / f"{args.symbol.upper()}_rsi_mean_reversion.csv"
        if default_rsi.exists():
            rsi_curve = _load_baseline_equity(default_rsi)

    output_path = (
        Path(args.output)
        if args.output
        else Path("results")
        / "compare"
        / f"{args.symbol.upper()}_all_models_compare.png"
    )

    _save_chart(tradexplore, buy_hold, args.symbol, output_path, ema_curve, rsi_curve)
    print(f"Comparison chart saved to: {output_path}")


if __name__ == "__main__":
    main()
