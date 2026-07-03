"""Explainability evaluation harness for RO2.

For each LLM system (single_agent, naive_multi_agent, tradexplain_structured),
walks its per-day log folder, extracts the explanation text, pairs it with the
actual BUY/SELL/HOLD decision from the decisions CSV, and runs all six
explainability metrics defined in evaluation/explainability_metrics.py.

Produces:
  - <output_dir>/explainability_results.csv : one row per system, metric columns
  - <output_dir>/explainability_per_day.csv : per-day readability/action match
                                              (optional, debug-friendly)

Usage (2024 Q1):

    python evaluation/run_explainability.py \\
        --symbol NVDA \\
        --logs-dir assets/results_2024_3months/eval_results/NVDA \\
        --decisions-dir assets/results_2024_3months/realistic \\
        --output-dir assets/results_2024_3months/realistic \\
        --period-label 2024Q1 \\
        --judge-model gpt-4o-mini

Usage (2025 Q1):

    python evaluation/run_explainability.py \\
        --symbol NVDA \\
        --logs-dir eval_results/NVDA \\
        --decisions-dir results/NVDA/evaluation/realistic \\
        --output-dir results/NVDA/evaluation/realistic \\
        --period-label 2025Q1 \\
        --judge-model gpt-4o-mini

Flags:
  --skip-llm-metrics   Skip G-EVAL + contradiction-rate (no token cost, still
                       computes readability, action consistency, groundedness,
                       risk coverage).
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from evaluation.explainability_metrics import compute_all_explainability_metrics


# Per-system wiring:
#   logs_subdir_candidates  — possible folder names to try (naming varied
#                             across runs due to an earlier log-path bug)
#   decisions_csv           — filename in decisions_dir
#   explanation_extractor   — callable(state_dict) -> str
SYSTEM_CONFIG = {
    "single_agent": {
        # Try new clean names first, then legacy names from earlier runs.
        "logs_subdir_candidates": ["single_agent", "SingleAgentLLM_logs"],
        "decisions_csv": "single_agent_decisions.csv",
        "explanation_extractor": lambda s: s.get("single_agent_response", "")
                                           or s.get("final_trade_decision", ""),
        "is_structured": False,
    },
    "naive_multi_agent": {
        "logs_subdir_candidates": ["naive_multi_agent", "NaiveMultiAgent_logs"],
        "decisions_csv": "naive_multi_agent_decisions.csv",
        "explanation_extractor": lambda s: s.get("final_trade_decision", ""),
        "is_structured": False,
    },
    "tradexplain_structured": {
        "logs_subdir_candidates": [
            "tradexplain_structured",                        # new clean name
            "TradeXplainStructured_logs",
            "tradexplain_TradeXplainStructured_logs",        # 2025 naming
            "TRADEXPLAIN_TradingAgentsStrategy_logs",        # 2024 naming
            "TradingAgentsStrategy_logs",                     # legacy
        ],
        "decisions_csv": "tradexplain_structured_decisions.csv",
        "explanation_extractor": lambda s: s.get("final_trade_decision", ""),
        "is_structured": True,
    },
}


def render_with_explainer(state: dict, mode: str = "normal") -> str:
    """Use the project's ExplainabilityModule to render a structured state into
    user-facing prose. Falls back to the raw final_trade_decision on error.

    This is what the *user* would actually read — not the raw JSON. Measuring
    readability on the rendered output gives a fairer comparison to the prose-
    based naive / single-agent systems.
    """
    try:
        from tradingagents.explainability import ExplainabilityModule
        # ExplainabilityModule expects a {date: state} mapping.
        date = state.get("trade_date", "unknown")
        module = ExplainabilityModule({date: state})
        return module.explain(date, mode=mode)
    except Exception as e:
        # If anything goes wrong we want to keep the run going, not crash.
        return state.get("final_trade_decision", "") or ""


def resolve_log_dir(logs_dir: Path, candidates: List[str]) -> Optional[Path]:
    for name in candidates:
        p = logs_dir / name
        if p.is_dir():
            return p
    return None


def load_system_logs(log_dir: Path, extractor, *,
                     render_structured: bool = False,
                     is_structured_system: bool = False) -> List[Tuple[str, str]]:
    """Return list of (date, explanation_text) sorted by date.

    TradingAgentsGraph.log_state accumulates every prior day into one dict and
    dumps it on every write, so the LAST file contains all unique dates.
    Reading only that file avoids counting the same date many times.

    SingleAgentLLM writes one date per file, so we fall back to iterating all
    files (and dedup by date) when the latest file has a single entry.
    """
    files = sorted(log_dir.glob("full_states_log_*.json"))
    if not files:
        return []

    # Prefer the latest file — for TradingAgentsGraph it holds all days.
    try:
        latest_payload = json.loads(files[-1].read_text())
    except json.JSONDecodeError:
        latest_payload = {}

    # If the latest file already holds every date (accumulating-write pattern)
    # we just use it. Otherwise (single-agent writes one date per file) we
    # iterate every file and dedup.
    if len(latest_payload) >= len(files):
        payload = latest_payload
    else:
        payload = {}
        for f in files:
            try:
                p = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            payload.update(p)   # later keys overwrite earlier duplicates

    out: List[Tuple[str, str]] = []
    for date, state in payload.items():
        if render_structured and is_structured_system:
            # Render the full structured state into user-facing prose using the
            # project's ExplainabilityModule (Normal mode). This is the text a
            # user would actually read, so it's the fair input for readability.
            explanation = render_with_explainer(state, mode="normal")
        else:
            explanation = extractor(state)
            if isinstance(explanation, (dict, list)):
                explanation = json.dumps(explanation)
        out.append((date, str(explanation or "")))
    out.sort(key=lambda t: t[0])
    return out


def load_actions_by_date(decisions_csv: Path) -> Dict[str, str]:
    df = pd.read_csv(decisions_csv)
    col = "decision" if "decision" in df.columns else (
          "signal" if "signal" in df.columns else
          "action")
    return dict(zip(df["date"].astype(str), df[col].astype(str).str.upper()))


def run_for_system(
    system_name: str,
    logs_dir: Path,
    decisions_dir: Path,
    llm=None,
    render_structured: bool = False,
) -> Optional[Tuple[Dict, pd.DataFrame]]:
    cfg = SYSTEM_CONFIG[system_name]

    log_dir = resolve_log_dir(logs_dir, cfg["logs_subdir_candidates"])
    if log_dir is None:
        print(f"  [skip] {system_name}: no log folder found under {logs_dir}")
        return None

    decisions_csv = decisions_dir / cfg["decisions_csv"]
    if not decisions_csv.exists():
        print(f"  [skip] {system_name}: no decisions CSV at {decisions_csv}")
        return None

    pairs = load_system_logs(
        log_dir, cfg["explanation_extractor"],
        render_structured=render_structured,
        is_structured_system=cfg.get("is_structured", False),
    )
    if not pairs:
        print(f"  [skip] {system_name}: no logs extracted from {log_dir}")
        return None

    actions_by_date = load_actions_by_date(decisions_csv)

    dates, explanations, actions = [], [], []
    for date, expl in pairs:
        if date not in actions_by_date:
            continue
        if not expl.strip():
            continue
        dates.append(date)
        explanations.append(expl)
        actions.append(actions_by_date[date])

    if not explanations:
        print(f"  [skip] {system_name}: no explanation/action pairs alignable")
        return None

    print(f"  {system_name}: {len(explanations)} explanations from {log_dir.name}")

    metrics = compute_all_explainability_metrics(
        explanations=explanations,
        actual_actions=actions,
        llm=llm,
    )

    per_day = pd.DataFrame({
        "date": dates,
        "action": actions,
        "explanation_chars": [len(e) for e in explanations],
    })
    per_day["system"] = system_name
    return metrics.to_dict(), per_day


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", required=True)
    p.add_argument("--logs-dir", required=True, type=Path,
                   help="Dir containing per-system *_logs/ subfolders, e.g. eval_results/NVDA")
    p.add_argument("--decisions-dir", required=True, type=Path,
                   help="Dir containing *_decisions.csv, e.g. results/NVDA/evaluation/realistic")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Where to write explainability_results.csv + per_day CSV")
    p.add_argument("--period-label", default="run",
                   help="Label embedded in output filenames, e.g. 2024Q1")
    p.add_argument("--judge-model", default="gpt-4o-mini",
                   help="LLM for G-EVAL + contradiction detection (gpt-4o-mini keeps cost low)")
    p.add_argument("--skip-llm-metrics", action="store_true",
                   help="Skip G-EVAL + contradiction-rate (zero token cost)")
    p.add_argument("--systems", nargs="*", default=list(SYSTEM_CONFIG.keys()),
                   help="Subset of systems to evaluate")
    p.add_argument("--render-with-explainer", action="store_true",
                   help="For structured systems, render the JSON state into "
                        "user-facing prose via tradingagents.explainability "
                        "before measuring readability/etc. Gives a fairer "
                        "comparison to prose-based naive/single-agent systems.")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    llm = None
    if not args.skip_llm_metrics:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=args.judge_model, temperature=0)
        print(f"[judge LLM] {args.judge_model}")
    else:
        print("[judge LLM] skipped (--skip-llm-metrics)")

    print(f"[logs dir]      {args.logs_dir}")
    print(f"[decisions dir] {args.decisions_dir}")
    print(f"[output dir]    {args.output_dir}")
    print(f"[systems]       {args.systems}")
    print()

    rows = []
    per_day_frames = []
    for sys_name in args.systems:
        if sys_name not in SYSTEM_CONFIG:
            print(f"  [skip] unknown system: {sys_name}")
            continue
        print(f"Computing metrics for: {sys_name}")
        result = run_for_system(
            sys_name, args.logs_dir, args.decisions_dir,
            llm=llm, render_structured=args.render_with_explainer,
        )
        if result is None:
            continue
        metrics_dict, per_day_df = result
        metrics_dict["System"] = sys_name
        rows.append(metrics_dict)
        per_day_frames.append(per_day_df)
        print(f"  {sys_name}: {metrics_dict}")
        print()

    if not rows:
        print("No systems produced metrics.")
        return

    results_df = pd.DataFrame(rows).set_index("System")
    out_csv = args.output_dir / f"explainability_results_{args.period_label}.csv"
    results_df.to_csv(out_csv)

    per_day_df = pd.concat(per_day_frames, ignore_index=True) if per_day_frames else pd.DataFrame()
    per_day_csv = args.output_dir / f"explainability_per_day_{args.period_label}.csv"
    per_day_df.to_csv(per_day_csv, index=False)

    print("=" * 60)
    print("EXPLAINABILITY RESULTS")
    print("=" * 60)
    print(results_df.to_string())
    print()
    print(f"Saved: {out_csv}")
    print(f"Saved: {per_day_csv}")


if __name__ == "__main__":
    main()
