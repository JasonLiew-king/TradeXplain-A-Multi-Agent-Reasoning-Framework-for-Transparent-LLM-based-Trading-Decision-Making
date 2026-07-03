"""Statistical significance tests for explainability comparisons (RO2).

Reads the aggregate explainability_results_{label}.csv files (one row per
system, one column per metric) and computes:

  - Chi-square test of independence on the binary count-based metrics
    (Groundedness, Risk Coverage, Action Consistency, Contradiction Rate).
    Compares each pair of systems within a regime, plus the within-system
    bull-vs-bear shift.
  - Effect size (Cramer's V) so the user can argue practical significance
    not just p < 0.05.

The 6 columns in the input CSVs are PERCENTAGES already.  We back them
out to integer counts using the known sample size (61 days for 2024 Q1,
60 days for 2025 Q1) and run scipy.stats.chi2_contingency.

Usage:

    python evaluation/run_significance_tests.py \\
        --results-2024 assets/results_2024_3months/realistic/explainability_results_2024Q1.csv \\
        --results-2025 results/NVDA/evaluation/realistic/explainability_results_2025Q1.csv \\
        --n-2024 61 --n-2025 60 \\
        --output evaluation/significance_summary.csv
"""

from __future__ import annotations
import argparse
import math
import sys
from pathlib import Path
from itertools import combinations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from scipy import stats


# Metrics that are simple per-day binary outcomes (a day either is grounded
# or it isn't, etc.) and so can be modelled by a 2x2 contingency table.
BINARY_METRICS = [
    "Groundedness%",
    "RiskCoverage%",
    "ActionConsistency%",
    "ContradictionRate%",   # binary: contradiction present yes/no per day
]


def pct_to_count(pct: float, n: int) -> int:
    """Convert percentage back to integer count with rounding."""
    return int(round(pct / 100.0 * n))


def cramers_v(chi2: float, n: int, k_rows: int, k_cols: int) -> float:
    """Cramer's V effect size for a chi-square test of independence."""
    denom = n * (min(k_rows, k_cols) - 1)
    if denom <= 0:
        return 0.0
    return math.sqrt(chi2 / denom)


def two_proportions_chisq(succ_a: int, n_a: int, succ_b: int, n_b: int) -> dict:
    """Run chi-square on a 2x2 [[succ_a, fail_a],[succ_b, fail_b]] table."""
    fail_a = n_a - succ_a
    fail_b = n_b - succ_b
    table = [[succ_a, fail_a], [succ_b, fail_b]]

    # Chi-square requires no zero expected counts; fall back to Fisher exact
    # if the table is degenerate (e.g. all 0% or all 100%).
    try:
        chi2, p, dof, expected = stats.chi2_contingency(table, correction=True)
        method = "chi2"
    except ValueError:
        # All zeros / degenerate.
        chi2, p = 0.0, 1.0
        method = "degenerate"

    # Fisher's exact for small or degenerate cases (more reliable than chi2 here).
    if min(succ_a + succ_b, fail_a + fail_b) < 5 or method == "degenerate":
        try:
            _odds, p_fisher = stats.fisher_exact(table, alternative="two-sided")
            p = p_fisher
            method = "fisher_exact"
        except ValueError:
            pass

    n_total = n_a + n_b
    v = cramers_v(chi2, n_total, 2, 2) if method == "chi2" else float("nan")

    return {
        "method": method,
        "succ_a": succ_a, "n_a": n_a,
        "succ_b": succ_b, "n_b": n_b,
        "pct_a": round(succ_a / n_a * 100, 2) if n_a else 0,
        "pct_b": round(succ_b / n_b * 100, 2) if n_b else 0,
        "chi2": round(chi2, 4),
        "p": round(p, 6),
        "cramers_v": round(v, 4) if not math.isnan(v) else "n/a",
        "significant_at_0.05": "✓" if p < 0.05 else "✗",
    }


def pairwise_within_regime(df: pd.DataFrame, n: int, regime_label: str) -> list[dict]:
    """For each binary metric, test all pairs of systems."""
    rows = []
    systems = df.index.tolist()
    for metric in BINARY_METRICS:
        if metric not in df.columns:
            continue
        for sys_a, sys_b in combinations(systems, 2):
            succ_a = pct_to_count(df.loc[sys_a, metric], n)
            succ_b = pct_to_count(df.loc[sys_b, metric], n)
            res = two_proportions_chisq(succ_a, n, succ_b, n)
            res.update({
                "regime": regime_label,
                "metric": metric,
                "system_a": sys_a,
                "system_b": sys_b,
                "comparison": f"{sys_a} vs {sys_b}",
            })
            rows.append(res)
    return rows


def within_system_across_regime(
    df_a: pd.DataFrame, df_b: pd.DataFrame, n_a: int, n_b: int,
    label_a: str, label_b: str,
) -> list[dict]:
    """For each system, compare its bull-regime rate to its bear-regime rate
    on each binary metric."""
    rows = []
    for sys_name in df_a.index.intersection(df_b.index):
        for metric in BINARY_METRICS:
            if metric not in df_a.columns or metric not in df_b.columns:
                continue
            succ_a = pct_to_count(df_a.loc[sys_name, metric], n_a)
            succ_b = pct_to_count(df_b.loc[sys_name, metric], n_b)
            res = two_proportions_chisq(succ_a, n_a, succ_b, n_b)
            res.update({
                "regime": f"{label_a} vs {label_b}",
                "metric": metric,
                "system_a": sys_name,
                "system_b": sys_name,
                "comparison": f"{sys_name}: {label_a} vs {label_b}",
            })
            rows.append(res)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-2024", required=True, type=Path)
    p.add_argument("--results-2025", required=True, type=Path)
    p.add_argument("--n-2024", type=int, default=61, help="Days in 2024 Q1 sample")
    p.add_argument("--n-2025", type=int, default=60, help="Days in 2025 Q1 sample")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()

    df_2024 = pd.read_csv(args.results_2024).set_index("System")
    df_2025 = pd.read_csv(args.results_2025).set_index("System")

    print(f"[2024 Q1] {len(df_2024)} systems, n={args.n_2024} days")
    print(f"[2025 Q1] {len(df_2025)} systems, n={args.n_2025} days")
    print()

    all_rows = []
    all_rows += pairwise_within_regime(df_2024, args.n_2024, "2024Q1_bull")
    all_rows += pairwise_within_regime(df_2025, args.n_2025, "2025Q1_bear")
    all_rows += within_system_across_regime(
        df_2024, df_2025, args.n_2024, args.n_2025, "2024Q1", "2025Q1",
    )

    out_df = pd.DataFrame(all_rows)
    cols_first = ["regime", "metric", "comparison", "pct_a", "pct_b",
                  "chi2", "p", "cramers_v", "method", "significant_at_0.05"]
    other_cols = [c for c in out_df.columns if c not in cols_first]
    out_df = out_df[cols_first + other_cols]

    out_df.to_csv(args.output, index=False)
    print(f"Saved: {args.output}\n")

    # Print the headlines: significant within-regime comparisons sorted by p
    print("=" * 70)
    print("HEADLINE FINDINGS (significant comparisons, sorted by p-value)")
    print("=" * 70)
    sig = out_df[out_df["significant_at_0.05"] == "✓"].sort_values("p")
    print(sig[["regime", "metric", "comparison", "pct_a", "pct_b",
               "p", "cramers_v", "method"]].to_string(index=False))

    print()
    print("=" * 70)
    print("BINARY METRIC TESTS — ALL")
    print("=" * 70)
    for metric in BINARY_METRICS:
        sub = out_df[out_df["metric"] == metric]
        if sub.empty:
            continue
        print(f"\n--- {metric} ---")
        print(sub[["regime", "comparison", "pct_a", "pct_b", "p", "cramers_v",
                   "significant_at_0.05"]].to_string(index=False))


if __name__ == "__main__":
    main()
