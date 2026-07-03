"""Standalone CLI to regenerate the comparison equity chart.

Usage:
    python evaluation/comparison_chart.py --dir results/NVDA/evaluation/realistic --symbol NVDA --start 2024-01-02 --end 2024-03-29
    python evaluation/comparison_chart.py --dir results/NVDA/evaluation/realistic --symbol NVDA --start 2024-01-02 --end 2024-03-29 --exclude ema_crossover macd_signal
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.run_evaluation import _save_comparison_chart


def main():
    parser = argparse.ArgumentParser(
        description="Generate an overlapping equity comparison chart from existing CSVs."
    )
    parser.add_argument(
        "--dir", required=True,
        help="Folder containing *_decisions.csv files, e.g. results/NVDA/evaluation/realistic",
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. NVDA")
    parser.add_argument("--start",  required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",    required=True, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--exclude", nargs="*", default=[],
        metavar="SYSTEM",
        help=(
            "System name(s) to exclude (filename stem without '_decisions'), "
            "e.g. --exclude ema_crossover macd_signal"
        ),
    )

    args = parser.parse_args()
    output_dir = Path(args.dir)

    if not output_dir.exists():
        print(f"ERROR: Directory not found: {output_dir}")
        sys.exit(1)

    _save_comparison_chart(
        output_dir=output_dir,
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        exclude=args.exclude,
    )


if __name__ == "__main__":
    main()
