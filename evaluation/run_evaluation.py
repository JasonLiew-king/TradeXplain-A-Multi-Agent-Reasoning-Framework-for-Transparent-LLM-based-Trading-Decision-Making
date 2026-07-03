"""Unified evaluation harness for TradeXplain (RO1 + RO3).

Runs all comparison systems under identical conditions and produces a
consolidated comparison table with trading performance and explainability metrics.

Usage:
    python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-06-28 --capital 100000
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

# Ensure project root is on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from evaluation.metrics import compute_trading_metrics, compute_metrics_from_csv, MetricsResult
from evaluation.explainability_metrics import (
    compute_all_explainability_metrics,
    ExplainabilityMetrics,
)


# ── System Registry ──────────────────────────────────────────────────────

HEURISTIC_SYSTEMS = ["buy_hold", "ema_crossover", "rsi_mean_reversion", "sma_crossover", "macd_signal"]
LLM_SYSTEMS = ["single_agent", "naive_multi_agent", "tradexplain_structured"]
ALL_SYSTEMS = LLM_SYSTEMS + HEURISTIC_SYSTEMS


def _run_heuristic_baseline(
    system_name: str,
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float,
    output_dir: Path,
) -> Optional[Path]:
    """Run a heuristic baseline and return path to its CSV output."""
    csv_path = output_dir / f"{system_name}_decisions.csv"
    plot_path = output_dir / f"{system_name}_equity.png"

    try:
        if system_name == "buy_hold":
            from baselines.buy_hold import (
                run_buy_hold, _build_equity_curve, _save_equity_chart, _save_curve_csv,
                _fetch_prices as _bh_fetch_prices,
            )
            result = run_buy_hold(symbol, start_date, end_date, capital)
            data = _bh_fetch_prices(symbol, start_date, end_date)
            curve = _build_equity_curve(data, capital)
            _save_curve_csv(curve, csv_path)
            _save_equity_chart(curve, result, plot_path)

        elif system_name == "ema_crossover":
            from baselines.ema_crossover import run_ema_crossover, _save_equity_chart, _save_decisions_csv
            decisions = run_ema_crossover(symbol, start_date, end_date, capital, 9, 21, "1d")
            _save_decisions_csv(decisions, csv_path)
            _save_equity_chart(decisions, plot_path)

        elif system_name == "rsi_mean_reversion":
            from baselines.rsi_mean_reversion import run_rsi_mean_reversion, _save_equity_chart, _save_decisions_csv
            decisions = run_rsi_mean_reversion(symbol, start_date, end_date, capital, 14, 30, 70)
            _save_decisions_csv(decisions, csv_path)
            _save_equity_chart(decisions, plot_path)

        elif system_name == "sma_crossover":
            from baselines.sma_crossover import run_sma_crossover, _save_equity_chart, _save_decisions_csv
            decisions = run_sma_crossover(symbol, start_date, end_date, capital, 50, 200)
            _save_decisions_csv(decisions, csv_path)
            _save_equity_chart(decisions, plot_path)

        elif system_name == "macd_signal":
            from baselines.macd_signal import run_macd_signal, _save_equity_chart, _save_decisions_csv
            decisions = run_macd_signal(symbol, start_date, end_date, capital, 12, 26, 9)
            _save_decisions_csv(decisions, csv_path)
            _save_equity_chart(decisions, plot_path)

        else:
            print(f"WARNING: Unknown heuristic system: {system_name}")
            return None

        return csv_path

    except Exception as e:
        print(f"ERROR running {system_name}: {e}")
        return None


def _run_llm_system(
    system_name: str,
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float,
    execution_mode: str,
    output_dir: Path,
) -> Optional[Path]:
    """Run an LLM-based system and return path to its CSV output."""
    from tradingagents.default_config import DEFAULT_CONFIG
    from backtests.daily_trade_xplain import _run_daily_backtest

    csv_path = output_dir / f"{system_name}_decisions.csv"
    plot_path = output_dir / f"{system_name}_equity.png"

    config = DEFAULT_CONFIG.copy()
    config["execution_mode"] = execution_mode

    try:
        if system_name == "single_agent":
            from comparison_systems.single_agent import SingleAgentLLM
            config["structured_output"] = False
            agent = SingleAgentLLM(config=config)
            _run_daily_backtest(
                symbol, start_date, end_date, capital,
                debug=False, plot_path=plot_path, csv_path=csv_path,
                config_overrides={"execution_mode": execution_mode},
                agent_system=agent,
            )

        elif system_name == "naive_multi_agent":
            from tradingagents.graph.trading_graph import TradingAgentsGraph
            config["structured_output"] = False
            agent = TradingAgentsGraph(
                selected_analysts=["market", "social", "news", "fundamentals"],
                config=config,
            )
            _run_daily_backtest(
                symbol, start_date, end_date, capital,
                debug=False, plot_path=plot_path, csv_path=csv_path,
                config_overrides={"execution_mode": execution_mode, "structured_output": False},
                agent_system=agent,
            )

        elif system_name == "tradexplain_structured":
            from tradingagents.graph.trading_graph import TradingAgentsGraph
            config["structured_output"] = True
            agent = TradingAgentsGraph(
                selected_analysts=["market", "social", "news", "fundamentals"],
                config=config,
            )
            _run_daily_backtest(
                symbol, start_date, end_date, capital,
                debug=False, plot_path=plot_path, csv_path=csv_path,
                config_overrides={"execution_mode": execution_mode, "structured_output": True},
                agent_system=agent,
            )

        else:
            print(f"WARNING: Unknown LLM system: {system_name}")
            return None

        return csv_path

    except Exception as e:
        print(f"ERROR running {system_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


# ── Comparison Chart ─────────────────────────────────────────────────

def _save_comparison_chart(
    output_dir: Path,
    symbol: str,
    start_date: str,
    end_date: str,
    exclude: list[str] | None = None,
) -> None:
    """Auto-discover all *_decisions.csv files in output_dir and overlay their
    equity curves on a single chart. Saved as comparison_equity.png.

    Args:
        exclude: List of system names (stem of CSV without '_decisions') to skip,
                 e.g. ['ema_crossover', 'macd_signal']. Case-insensitive.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    excluded = {e.lower().strip() for e in (exclude or [])}

    COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    ]

    csv_files = sorted(output_dir.glob("*_decisions.csv"))
    if not csv_files:
        print("WARNING: No *_decisions.csv files found for comparison chart.")
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    initial_capital = None
    color_idx = 0

    for csv_path in csv_files:
        system_key = csv_path.stem.replace("_decisions", "")
        if system_key.lower() in excluded:
            print(f"[CHART] Excluding: {system_key}")
            continue

        system_name = system_key.replace("_", " ").title()
        try:
            df = pd.read_csv(csv_path)
            if "equity" not in df.columns:
                continue
            date_col = "date" if "date" in df.columns else df.columns[0]
            dates  = pd.to_datetime(df[date_col])
            equity = df["equity"].astype(float)

            if initial_capital is None:
                initial_capital = float(equity.iloc[0])

            color = COLORS[color_idx % len(COLORS)]
            color_idx += 1
            final_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
            label = f"{system_name} ({final_return:+.1f}%)"
            ax.plot(dates, equity, linewidth=1.8, color=color, label=label)

        except Exception as e:
            print(f"WARNING: Could not plot {csv_path.name}: {e}")

    if initial_capital is not None:
        ax.axhline(initial_capital, color="black", linestyle="--",
                   linewidth=0.9, alpha=0.5, label="Initial capital")

    ax.set_title(f"System Comparison — {symbol}  {start_date} → {end_date}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    out_path = output_dir / "comparison_equity.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[CHART] Comparison chart saved to: {out_path}")


# ── Results Collection ───────────────────────────────────────────────

def _collect_metrics(csv_path: Path, system_name: str) -> Optional[Dict]:
    """Load CSV and compute trading metrics."""
    try:
        df = pd.read_csv(csv_path)
        if "equity" not in df.columns:
            print(f"WARNING: No 'equity' column in {csv_path}")
            return None

        equity = df["equity"]
        trade_pnls = None
        if "realized_pnl" in df.columns:
            pnls = df["realized_pnl"].dropna()
            trade_pnls = pnls[pnls != 0].tolist()

        result = compute_trading_metrics(equity, trade_pnls=trade_pnls)
        metrics = result.to_dict()
        metrics["System"] = system_name
        return metrics

    except Exception as e:
        print(f"ERROR computing metrics for {system_name}: {e}")
        return None


# ── Main ─────────────────────────────────────────────────────────────

def run_evaluation(
    symbol: str,
    start_date: str,
    end_date: str,
    capital: float,
    execution_mode: str = "realistic",
    systems: Optional[List[str]] = None,
    output_dir: Optional[Path] = None,
    chart_exclude: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Run all systems and produce a comparison table.

    Args:
        symbol: Ticker symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        capital: Starting capital
        execution_mode: "ideal" or "realistic"
        systems: List of system names to run. If None, runs all.
        output_dir: Directory for outputs. Defaults to results/{symbol}/evaluation/

    Returns:
        DataFrame with one row per system and columns for all metrics
    """
    if systems is None:
        systems = ALL_SYSTEMS

    if output_dir is None:
        output_dir = Path("results") / symbol / "evaluation" / execution_mode

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"TradeXplain Unified Evaluation")
    print(f"Symbol: {symbol} | Period: {start_date} to {end_date}")
    print(f"Capital: ${capital:,.0f} | Mode: {execution_mode}")
    print(f"Systems: {', '.join(systems)}")
    print(f"{'='*60}")

    all_metrics = []
    csv_paths = {}

    # Run heuristic baselines
    for sys_name in systems:
        if sys_name in HEURISTIC_SYSTEMS:
            print(f"\n--- Running {sys_name} ---")
            csv_path = _run_heuristic_baseline(
                sys_name, symbol, start_date, end_date, capital, output_dir
            )
            if csv_path and csv_path.exists():
                csv_paths[sys_name] = csv_path
                metrics = _collect_metrics(csv_path, sys_name)
                if metrics:
                    all_metrics.append(metrics)
                    print(f"  Done: {metrics}")

    # Run LLM systems
    for sys_name in systems:
        if sys_name in LLM_SYSTEMS:
            print(f"\n--- Running {sys_name} ---")
            csv_path = _run_llm_system(
                sys_name, symbol, start_date, end_date, capital,
                execution_mode, output_dir
            )
            if csv_path and csv_path.exists():
                csv_paths[sys_name] = csv_path
                metrics = _collect_metrics(csv_path, sys_name)
                if metrics:
                    all_metrics.append(metrics)
                    print(f"  Done: {metrics}")

    if not all_metrics:
        print("\nNo results produced.")
        return pd.DataFrame()

    # Build comparison table
    results_df = pd.DataFrame(all_metrics)
    results_df = results_df.set_index("System")

    # Save results
    results_csv = output_dir / "comparison_results.csv"
    results_df.to_csv(results_csv)
    print(f"\n{'='*60}")
    print("COMPARISON RESULTS")
    print(f"{'='*60}")
    print(results_df.to_string())
    print(f"\nResults saved to: {results_csv}")

    # Generate overlapping comparison chart from all available CSVs
    _save_comparison_chart(output_dir, symbol, start_date, end_date, exclude=chart_exclude)

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Run TradeXplain unified evaluation across all systems."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. NVDA")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=100_000, help="Starting capital")
    parser.add_argument(
        "--execution-mode",
        choices=["ideal", "realistic"],
        default="realistic",
        help="Execution mode",
    )
    parser.add_argument(
        "--systems",
        nargs="*",
        default=None,
        help=f"Systems to run. Options: {', '.join(ALL_SYSTEMS)}. Default: all.",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=None,
        help="System names to exclude from comparison_equity.png chart only (still runs and saves CSVs).",
    )
    parser.add_argument(
        "--chart-only",
        action="store_true",
        help="Skip all system runs. Just redraw comparison_equity.png from existing CSVs (use with --exclude).",
    )

    args = parser.parse_args()

    if args.chart_only:
        output_dir = Path("results") / args.symbol / "evaluation" / args.execution_mode
        _save_comparison_chart(output_dir, args.symbol, args.start, args.end, exclude=args.exclude)
        return

    run_evaluation(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        capital=args.capital,
        execution_mode=args.execution_mode,
        systems=args.systems,
        chart_exclude=args.exclude,
    )


if __name__ == "__main__":
    main()
