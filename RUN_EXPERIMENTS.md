# RUN_EXPERIMENTS — TradeXplain Command Cheat-Sheet

Everything you need to reproduce the experiments, copy-paste ready. For *what* the project is and *how* it's built, see [README.md](README.md).

> **Conventions used below**
> - Working directory is always the repo root: `cd <repo>/tradeXplain`
> - The thesis used **NVDA**, two regimes — **2024 Q1 (bull)** and **2025 Q1 (bear)** — `$100,000` capital, `realistic` execution.
> - Systems run with `run_evaluation.py` write to `results/NVDA/evaluation/{mode}/` and logs to `eval_results/NVDA/{Variant}_logs/`.
> - **All LLM runs are resume-safe:** re-run the identical command to continue an interrupted run (processed dates are skipped instantly).

---

## 0. One-time environment setup

```bash
conda create -n trading_bot_junxian_fyp python=3.11
conda activate trading_bot_junxian_fyp
pip install -r requirements.txt
```

Create `.env` in the repo root:

```bash
OPENAI_API_KEY=sk-...
ALPHA_VANTAGE_API_KEY=...
FINNHUB_API_KEY=...
```

Quick checks (free):

```bash
python -c "import tradingagents.default_config as c; print(c.DEFAULT_CONFIG)"   # config loads
python backtests/risk_sanity_checks.py                                          # risk engine self-test
python main.py                                                                  # one decision: NVDA 2024-02-20 (uses OpenAI $)
```

---

## 1. Download offline data (REQUIRED before any backtest)

Backtests read pre-downloaded local news & fundamentals. Run once per ticker/period.

> If your repo is **not** at `C:\Users\User\Desktop\tradeExperiment\tradeXplain`, first edit the hard-coded `DATA_DIR` at the top of `download_finnhub_news.py` and `download_fundamentals.py` to `<your-repo>/results/data`.

```bash
# News — company + global market, both regimes (~15s each, rate-limited)
python download_finnhub_news.py --ticker NVDA --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --ticker NVDA --start 2025-01-01 --end 2025-03-31
python download_finnhub_news.py --global-market --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --global-market --start 2025-01-01 --end 2025-03-31

# Fundamentals — historical, look-ahead-safe (uses ~3 AV calls; free tier = 25/day)
python download_fundamentals.py --ticker NVDA
```

---

## 2. The full experiment, per regime (the "whole thing")

This runs all 8 systems (3 LLM + 5 heuristic) under identical conditions and produces the comparison table + equity chart.

### 2024 Q1 — bull regime
```bash
python evaluation/run_evaluation.py \
    --symbol NVDA --start 2024-01-02 --end 2024-03-29 \
    --capital 100000 --execution-mode realistic \
    --systems tradexplain_structured naive_multi_agent single_agent \
              buy_hold ema_crossover sma_crossover macd_signal rsi_mean_reversion
```

### 2025 Q1 — bear regime
```bash
python evaluation/run_evaluation.py \
    --symbol NVDA --start 2025-01-02 --end 2025-03-31 \
    --capital 100000 --execution-mode realistic \
    --systems tradexplain_structured naive_multi_agent single_agent \
              buy_hold ema_crossover sma_crossover macd_signal rsi_mean_reversion
```

**Output (per regime):** `results/NVDA/evaluation/realistic/` →
`{system}_decisions.csv`, `{system}_equity.png`, `comparison_results.csv`, `comparison_equity.png`.

> Omit `--systems` entirely to run **all 8** by default. Default `--capital` is `100000`, default `--execution-mode` is `realistic`.

---

## 3. Run systems individually (cost control / debugging)

```bash
# Free, fast — establish the performance floor first
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 \
    --capital 100000 --systems buy_hold ema_crossover sma_crossover macd_signal rsi_mean_reversion

# LLM systems — one at a time (each is resume-safe)
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --systems single_agent
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --systems naive_multi_agent
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --systems tradexplain_structured
```

Validate cheaply with a short window before committing to a full period:

```bash
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-01-10 --capital 100000 --systems tradexplain_structured
```

---

## 4. Ideal vs Realistic (RO3 — signal vs execution quality)

```bash
# Realistic (default): ATR stops + fees + slippage
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --execution-mode realistic

# Ideal: zero friction — isolates raw signal quality
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --execution-mode ideal
```

Loop both modes:
```bash
for MODE in ideal realistic; do
  python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 \
      --capital 100000 --execution-mode $MODE
done
```

---

## 5. Explainability metrics (RO2)

Run **after** the LLM backtests have produced logs + decisions CSVs.

> `--logs-dir` must contain the per-system log subfolders. Scripts write logs to `eval_results/NVDA/`; the curated thesis layout uses `results/NVDA/{period}/agent_logs`. Point `--logs-dir`/`--decisions-dir` at wherever yours actually are.

### Against the script's native output paths
```bash
# 2024 Q1
python evaluation/run_explainability.py \
    --symbol NVDA \
    --logs-dir eval_results/NVDA \
    --decisions-dir results/NVDA/evaluation/realistic \
    --output-dir results/NVDA/evaluation/realistic \
    --period-label 2024Q1 \
    --judge-model gpt-4o-mini
```

### Against the curated thesis layout
```bash
# 2024 Q1 (bull)
python evaluation/run_explainability.py \
    --symbol NVDA \
    --logs-dir results/NVDA/2024Q1_bull/agent_logs \
    --decisions-dir results/NVDA/2024Q1_bull/trading \
    --output-dir results/NVDA/2024Q1_bull/explainability \
    --period-label 2024Q1 --judge-model gpt-4o-mini

# 2025 Q1 (bear)
python evaluation/run_explainability.py \
    --symbol NVDA \
    --logs-dir results/NVDA/2025Q1_bear/agent_logs \
    --decisions-dir results/NVDA/2025Q1_bear/trading \
    --output-dir results/NVDA/2025Q1_bear/explainability \
    --period-label 2025Q1 --judge-model gpt-4o-mini
```

Free variant (skip the LLM-judged G-EVAL + contradiction metrics):
```bash
python evaluation/run_explainability.py --symbol NVDA \
    --logs-dir results/NVDA/2024Q1_bull/agent_logs \
    --decisions-dir results/NVDA/2024Q1_bull/trading \
    --output-dir results/NVDA/2024Q1_bull/explainability \
    --period-label 2024Q1 --skip-llm-metrics
```

**Output:** `explainability_results_{label}.csv` + `explainability_per_day_{label}.csv`.

---

## 6. Statistical significance tests (RO2/RO3)

Chi-square / Fisher-exact on the binary explainability metrics across both regimes.

```bash
python evaluation/run_significance_tests.py \
    --results-2024 results/NVDA/2024Q1_bull/explainability/explainability_results_2024Q1.csv \
    --results-2025 results/NVDA/2025Q1_bear/explainability/explainability_results_2025Q1.csv \
    --n-2024 61 --n-2025 60 \
    --output analysis/significance_summary.csv
```

---

## 7. Human grading vs G-EVAL (optional, RO2 validity)

```bash
# 1. Build a blind sample (default 5 days × 3 systems, seed 42)
python evaluation/build_human_grade_sample.py \
    --logs-dir results/NVDA/2024Q1_bull/agent_logs \
    --decisions-dir results/NVDA/2024Q1_bull/trading \
    --output-dir analysis/human_grade \
    --period-label 2024Q1 --n-days 5 --seed 42

# 2. Manually fill the 'your_score' (1-5) column in the generated template CSV.

# 3. Correlate human scores vs G-EVAL
python evaluation/score_human_vs_g_eval.py \
    --human-csv analysis/human_grade/human_grade_template_2024Q1.csv \
    --logs-dir results/NVDA/2024Q1_bull/agent_logs \
    --decisions-dir results/NVDA/2024Q1_bull/trading \
    --output analysis/human_grade/human_vs_geval_2024Q1.csv \
    --judge-model gpt-4o-mini
```

---

## 8. Charts

```bash
# Redraw the equity overlay from existing CSVs (no re-run)
python evaluation/comparison_chart.py --dir results/NVDA/evaluation/realistic \
    --symbol NVDA --start 2024-01-02 --end 2024-03-29

# Exclude buy_hold so the active strategies are readable
python evaluation/comparison_chart.py --dir results/NVDA/evaluation/realistic \
    --symbol NVDA --start 2024-01-02 --end 2024-03-29 --exclude buy_hold

# Same effect straight from the harness (charts only, no re-run)
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --chart-only --exclude buy_hold
```

---

## 9. Standalone baselines (optional, individual tuning)

Common flags: `--symbol --start --end --capital [--plot] [--plot-path] [--csv-path]`.

```bash
python baselines/buy_hold.py            --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --plot
python baselines/ema_crossover.py       --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --short 9 --long 21
python baselines/rsi_mean_reversion.py  --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --period 14 --lower 30 --upper 70
python baselines/sma_crossover.py       --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --short-period 50 --long-period 200
python baselines/macd_signal.py         --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --fast-period 12 --slow-period 26 --signal-period 9
```

---

## 10. Generate explanations programmatically (RO2 demo)

```python
from tradingagents.explainability.explainer import ExplainabilityModule

ex = ExplainabilityModule()
ex.load_from_json("eval_results/NVDA/TradeXplainStructured_logs/full_states_log_2024-02-20.json")
print(ex.explain("2024-02-20", mode="normal"))   # concise
print(ex.explain("2024-02-20", mode="expert"))   # full breakdown
```

Or live, off a fresh pipeline run:

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

cfg = DEFAULT_CONFIG.copy()
cfg["structured_output"] = True            # False = naive prose multi-agent
ta = TradingAgentsGraph(selected_analysts=["market","social","news","fundamentals"], config=cfg)
state, decision = ta.propagate("NVDA", "2024-02-20")
print(decision)
print(ta.explain("2024-02-20", mode="expert"))
```

---

## 11. Multi-ticker robustness (optional)

```bash
for TICKER in NVDA AAPL MSFT TSLA AMZN; do
  python evaluation/run_evaluation.py --symbol $TICKER --start 2024-01-02 --end 2024-03-29 \
      --capital 100000 --execution-mode realistic
done
```

(First download data for each ticker: `python download_finnhub_news.py --ticker $TICKER ...` and `python download_fundamentals.py --ticker $TICKER`.)

---

## 12. End-to-end recipe (single block)

```bash
# 0. env
conda activate trading_bot_junxian_fyp

# 1. data (both regimes)
python download_finnhub_news.py --ticker NVDA --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --ticker NVDA --start 2025-01-01 --end 2025-03-31
python download_finnhub_news.py --global-market --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --global-market --start 2025-01-01 --end 2025-03-31
python download_fundamentals.py --ticker NVDA

# 2. trading backtests — both regimes, all systems
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 100000 --execution-mode realistic
python evaluation/run_evaluation.py --symbol NVDA --start 2025-01-02 --end 2025-03-31 --capital 100000 --execution-mode realistic

# 3. explainability — both regimes (adjust dirs to where your logs are)
python evaluation/run_explainability.py --symbol NVDA --logs-dir eval_results/NVDA \
    --decisions-dir results/NVDA/evaluation/realistic --output-dir results/NVDA/evaluation/realistic \
    --period-label 2024Q1 --judge-model gpt-4o-mini
# (repeat for 2025 with the 2025 window of logs/decisions)

# 4. significance
python evaluation/run_significance_tests.py \
    --results-2024 results/NVDA/evaluation/realistic/explainability_results_2024Q1.csv \
    --results-2025 results/NVDA/evaluation/realistic/explainability_results_2025Q1.csv \
    --n-2024 61 --n-2025 60 --output analysis/significance_summary.csv

# 5. charts
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --chart-only --exclude buy_hold
```

---

## 13. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Error fetching news/fundamentals` during backtest | Run the §1 download scripts first; check `DATA_DIR` points at your repo's `results/data`. |
| Alpha Vantage `RateLimitError` | Free tier = 25 calls/day, 5/min. Downloads sleep between calls; just rerun later. |
| LLM run died midway | Re-run the **exact same** command — it resumes from the last CSV row. |
| `explainability` finds no logs | Point `--logs-dir` at the folder that actually holds `{system}/full_states_log_*.json` (script default vs curated layout differ — see README §12). |
| Want it cheaper while testing | Short date window, or keep both models on `gpt-4o-mini`, or run heuristic baselines only (free). |
| Resume seems to skip everything | That's expected — all `--start..--end` dates already in the CSV are skipped. Use a new/extended range or a fresh `--csv-path`. |
