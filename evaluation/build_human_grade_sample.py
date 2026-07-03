"""Build a human-grading sample for explainability validation (RO2 polish).

Picks N random trading days, extracts each system's explanation for that day,
and writes:

  - human_grade_template.csv : you fill in your_score (1-5) for each row
  - human_grade_explanations.txt : the actual explanation text for each row,
                                   so you don't have to dig through log JSONs

After you grade them, run:

    python evaluation/score_human_vs_g_eval.py

…to compute the correlation between your scores and G-EVAL.

Usage (2024 Q1 sample, default 5 days × 3 systems = 15 rows):

    python evaluation/build_human_grade_sample.py \\
        --logs-dir assets/results_2024_3months/eval_results/NVDA \\
        --decisions-dir assets/results_2024_3months/realistic \\
        --period-label 2024Q1 \\
        --n-days 5 \\
        --seed 42 \\
        --output-dir evaluation/human_grade
"""

from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from evaluation.run_explainability import (
    SYSTEM_CONFIG, resolve_log_dir, load_actions_by_date,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", required=True, type=Path)
    p.add_argument("--decisions-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--period-label", default="run")
    p.add_argument("--n-days", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    # Load all explanations for all systems, keyed by date.
    per_system = {}
    common_dates = None
    for sys_name, cfg in SYSTEM_CONFIG.items():
        log_dir = resolve_log_dir(args.logs_dir, cfg["logs_subdir_candidates"])
        if log_dir is None:
            print(f"  [skip] {sys_name}: no log folder")
            continue
        decisions_csv = args.decisions_dir / cfg["decisions_csv"]
        if not decisions_csv.exists():
            print(f"  [skip] {sys_name}: no decisions CSV")
            continue

        files = sorted(log_dir.glob("full_states_log_*.json"))
        # Latest file holds all dates for the multi-agent systems.
        try:
            latest_payload = json.loads(files[-1].read_text())
        except (json.JSONDecodeError, IndexError):
            latest_payload = {}

        if len(latest_payload) >= len(files):
            payload = latest_payload
        else:
            payload = {}
            for f in files:
                try:
                    payload.update(json.loads(f.read_text()))
                except json.JSONDecodeError:
                    continue

        actions = load_actions_by_date(decisions_csv)

        date_to_text = {}
        for date, state in payload.items():
            if date not in actions:
                continue
            text = cfg["explanation_extractor"](state)
            if isinstance(text, (dict, list)):
                text = json.dumps(text)
            text = str(text or "").strip()
            if not text:
                continue
            date_to_text[date] = (actions[date], text)

        per_system[sys_name] = date_to_text
        dates = set(date_to_text.keys())
        common_dates = dates if common_dates is None else common_dates & dates
        print(f"  {sys_name}: {len(date_to_text)} dates available")

    if not per_system or not common_dates:
        print("No common dates across systems. Aborting.")
        return

    common_dates = sorted(common_dates)
    sample = sorted(random.sample(common_dates, min(args.n_days, len(common_dates))))
    print(f"\nSampled {len(sample)} dates: {sample}")

    # Build the template + explanation file.
    template_rows = []
    text_chunks = []
    text_chunks.append(f"# Human-grading explanations — {args.period_label}\n")
    text_chunks.append(f"# Sampled dates: {sample}\n")
    text_chunks.append(f"# Seed: {args.seed}\n\n")
    text_chunks.append(
        "Rate each explanation 1–5 on overall quality "
        "(coherence, relevance, fluency, internal consistency).\n"
        "Then put your score in the `your_score` column of "
        f"human_grade_template_{args.period_label}.csv.\n\n"
    )

    for date in sample:
        text_chunks.append("=" * 80 + "\n")
        text_chunks.append(f"DATE: {date}\n")
        text_chunks.append("=" * 80 + "\n\n")
        for sys_name in per_system:
            if date not in per_system[sys_name]:
                continue
            action, text = per_system[sys_name][date]
            text_chunks.append(f"--- {sys_name} (action={action}) ---\n")
            # Truncate so the human grading task stays manageable
            text_chunks.append(text[:2500] + ("\n...(truncated)" if len(text) > 2500 else ""))
            text_chunks.append("\n\n")
            template_rows.append({
                "date": date,
                "system": sys_name,
                "action": action,
                "explanation_chars": len(text),
                "your_score": "",          # 1-5 — fill in by hand
                "your_notes": "",          # optional one-line note
            })

    template_csv = args.output_dir / f"human_grade_template_{args.period_label}.csv"
    pd.DataFrame(template_rows).to_csv(template_csv, index=False)
    text_path = args.output_dir / f"human_grade_explanations_{args.period_label}.txt"
    text_path.write_text("".join(text_chunks))

    print(f"\nSaved:")
    print(f"  Template CSV (fill 'your_score' column): {template_csv}")
    print(f"  Explanations text:                       {text_path}")
    print(f"\nGrade each row 1–5 on overall quality, then we'll correlate")
    print(f"your scores against G-EVAL automatically.")


if __name__ == "__main__":
    main()
