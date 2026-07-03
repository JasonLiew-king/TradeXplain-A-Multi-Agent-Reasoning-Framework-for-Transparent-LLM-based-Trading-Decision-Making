import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

# Force a non-GUI backend for chart saving.
os.environ.setdefault("MPLBACKEND", "Agg")


@dataclass(frozen=True)
class BuyHoldResult:
    symbol: str
    start_date: str
    end_date: str
    buy_date: str
    sell_date: str
    buy_price: float
    sell_price: float
    shares: float
    initial_capital: float
    final_value: float
    profit: float
    return_pct: float


def _fetch_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    # yfinance uses an exclusive end date; shift by one day to include end_date.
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


def _build_equity_curve(data: pd.DataFrame, capital: float) -> pd.DataFrame:
    price_col = "Close" if "Close" in data.columns else "Adj Close"
    curve = data[[price_col]].copy()
    curve.index = pd.to_datetime(curve.index)
    curve.rename(columns={price_col: "price"}, inplace=True)
    buy_price = float(curve["price"].iloc[0])
    shares = capital / buy_price
    curve["equity"] = shares * curve["price"]
    curve = curve.reset_index()
    # Robustly name the datetime column "date" regardless of source label.
    first_col = curve.columns[0]
    curve.rename(columns={first_col: "date"}, inplace=True)
    curve["date"] = pd.to_datetime(curve["date"])
    return curve[["date", "equity"]]


def _save_curve_csv(curve: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    curve_out = curve.copy()
    curve_out["date"] = curve_out["date"].dt.strftime("%Y-%m-%d")
    curve_out.to_csv(output_path, index=False)


def run_buy_hold(
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float = 1.0,
) -> BuyHoldResult:
    data = _fetch_prices(symbol, start_date, end_date)

    buy_row = data.iloc[0]
    sell_row = data.iloc[-1]
    buy_date = data.index[0].strftime("%Y-%m-%d")
    sell_date = data.index[-1].strftime("%Y-%m-%d")

    price_col = "Close" if "Close" in data.columns else "Adj Close"
    buy_price = float(buy_row[price_col])
    sell_price = float(sell_row[price_col])

    shares = capital / buy_price
    final_value = shares * sell_price
    profit = final_value - capital
    return_pct = (profit / capital) * 100.0

    return BuyHoldResult(
        symbol=symbol.upper(),
        start_date=start_date,
        end_date=end_date,
        buy_date=buy_date,
        sell_date=sell_date,
        buy_price=buy_price,
        sell_price=sell_price,
        shares=shares,
        initial_capital=capital,
        final_value=final_value,
        profit=profit,
        return_pct=return_pct,
    )


def _format_result(result: BuyHoldResult) -> str:
    return "\n".join(
        [
            f"Buy & Hold Baseline ({result.symbol})",
            f"Requested window: {result.start_date} to {result.end_date}",
            f"Actual trade dates: {result.buy_date} (buy) -> {result.sell_date} (sell)",
            f"Buy price: {result.buy_price:.2f}",
            f"Sell price: {result.sell_price:.2f}",
            f"Shares: {result.shares:.6f}",
            f"Initial capital: {result.initial_capital:.2f}",
            f"Final value: {result.final_value:.2f}",
            f"Profit: {result.profit:.2f}",
            f"Return: {result.return_pct:.2f}%",
        ]
    )


def _save_equity_chart(curve: pd.DataFrame, result: BuyHoldResult, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    initial = float(curve["equity"].iloc[0]) if not curve.empty else result.initial_capital

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(curve["date"], curve["equity"], color="#2ca02c", linewidth=2, label="Buy & Hold")
    ax.axhline(initial, color="#1f77b4", linestyle="--", label="Initial")
    ax.set_title(f"Buy & Hold Equity Curve ({result.symbol})")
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
        description="Buy & hold baseline for a given ticker and date range."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. NVDA")
    parser.add_argument(
        "--start",
        required=True,
        help="Start date (YYYY-MM-DD). Buy on first trading day on/after this date.",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date (YYYY-MM-DD). Sell on last trading day on/before this date.",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=1.0,
        help="Starting capital (default: 1.0).",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a chart comparing initial vs final value.",
    )
    parser.add_argument(
        "--plot-path",
        default=None,
        help="Optional output path for the chart PNG.",
    )

    args = parser.parse_args()
    result = run_buy_hold(args.symbol, args.start, args.end, args.capital)
    print(_format_result(result))
    if args.plot:
        data = _fetch_prices(args.symbol, args.start, args.end)
        curve = _build_equity_curve(data, args.capital)
        if args.plot_path:
            output_path = Path(args.plot_path)
        else:
            output_path = Path("results") / "baseline" / f"{result.symbol}_buy_hold.png"
        _save_equity_chart(curve, result, output_path)
        curve_csv_path = Path("results") / "baseline" / f"{result.symbol}_buy_hold_curve.csv"
        _save_curve_csv(curve, curve_csv_path)
        print(f"Chart saved to: {output_path}")
        print(f"Equity curve saved to: {curve_csv_path}")


if __name__ == "__main__":
    main()
