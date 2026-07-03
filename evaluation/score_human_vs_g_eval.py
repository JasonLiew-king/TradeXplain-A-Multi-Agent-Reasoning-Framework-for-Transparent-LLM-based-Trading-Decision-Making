"""Compare a human-graded sample against the LLM judge (G-EVAL).

Reads:
  - human_grade_template_{label}.csv (you've filled in `your_score`)
  - explainability_per_day_{label}.csv  ← we'll add per-row G-EVAL here too,
    OR fall back to the average G-EVAL from explainability_results_{label}.csv

For each row, we re-run G-EVAL on that exact (date, system) pair so the
human score and G-EVAL score reference the same explanation text.

Outputs a small report:
  - Pearson + Spearman correlation between human and G-EVAL
  - Mean absolute difference
  - Per-row table

Usage:

    python evaluation/score_human_vs_g_eval.py \\
        --human-csv evaluation/human_grade/human_grade_template_2024Q1.csv \\
        --logs-dir assets/results_2024_3months/eval_results/NVDA \\
        --decisions-dir assets/results_2024_3months/realistic \\
        --output evaluation/human_grade/human_vs_geval_2024Q1.csv \\
        --judge-model gpt-4o-mini
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from scipy import stats
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from evaluation.run_explainability import SYSTEM_CONFIG, resolve_log_dir
from evaluation.explainability_metrics import compute_g_eval


def load_explanation(logs_dir: Path, sys_name: str, date: str) -> str:
    cfg = SYSTEM_CONFIG[sys_name]
    log_dir = resolve_log_dir(logs_dir, cfg["logs_subdir_candidates"])
    if log_dir is None:
        return ""
    files = sorted(log_dir.glob("full_states_log_*.json"))
    try:
        latest = json.loads(files[-1].read_text())
    except (json.JSONDecodeError, IndexError):
        latest = {}
    if len(latest) >= len(files):
        payload = latest
    else:
        payload = {}
        for f in files:
            try:
                payload.update(json.loads(f.read_text()))
            except json.JSONDecodeError:
                continue
    state = payload.get(date)
    if state is None:
        return ""
    text = cfg["explanation_extractor"](state)
    if isinstance(text, (dict, list)):
        text = json.dumps(text)
    return str(text or "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--human-csv", required=True, type=Path)
    p.add_argument("--logs-dir", required=True, type=Path)
    p.add_argument("--decisions-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--judge-model", default="gpt-4o-mini")
    args = p.parse_args()

    df = pd.read_csv(args.human_csv)
    if "your_score" not in df.columns:
        print("ERROR: your_score column missing.")
        return
    df = df[df["your_score"].notna() & (df["your_score"].astype(str).str.strip() != "")]
    df["your_score"] = df["your_score"].astype(float)
    if df.empty:
        print("ERROR: no rows have your_score filled in.")
        return
    print(f"Found {len(df)} graded rows.")

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=args.judge_model, temperature=0)

    g_eval_scores = []
    for _, row in df.iterrows():
        text = load_explanation(args.logs_dir, row["system"], row["date"])
        if not text:
            g_eval_scores.append(float("nan"))
            continue
        score = compute_g_eval([text], llm=llm)
        g_eval_scores.append(score)

    df["g_eval_score"] = g_eval_scores
    df["abs_diff"] = (df["your_score"] - df["g_eval_score"]).abs()

    df.to_csv(args.output, index=False)

    print("\n" + "=" * 60)
    print("HUMAN vs G-EVAL")
    print("=" * 60)
    print(df[["date", "system", "your_score", "g_eval_score", "abs_diff"]].to_string(index=False))

    # Correlations
    valid = df.dropna(subset=["g_eval_score"])
    if len(valid) >= 3:
        pearson_r, pearson_p = stats.pearsonr(valid["your_score"], valid["g_eval_score"])
        spearman_r, spearman_p = stats.spearmanr(valid["your_score"], valid["g_eval_score"])
        mad = valid["abs_diff"].mean()
        print()
        print(f"Pearson  r = {pearson_r:.3f}  (p = {pearson_p:.4f})")
        print(f"Spearman r = {spearman_r:.3f}  (p = {spearman_p:.4f})")
        print(f"Mean absolute difference = {mad:.3f} (on a 1–5 scale)")
        if pearson_r > 0.7:
            print("\n✅ Strong correlation — G-EVAL aligns with human judgement.")
        elif pearson_r > 0.4:
            print("\n⚠️ Moderate correlation — G-EVAL roughly tracks human judgement.")
        else:
            print("\n❌ Weak correlation — caveat G-EVAL results in the thesis.")
    else:
        print("Not enough valid rows for correlation.")

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
