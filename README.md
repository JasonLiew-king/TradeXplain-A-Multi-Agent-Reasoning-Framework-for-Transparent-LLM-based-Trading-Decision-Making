# TradeXplain

A multi-agent LLM trading framework with structured communication, adversarial debate, and built-in explainability. Built to research how coordination structure (single-agent vs. unstructured prose vs. structured JSON multi-agent) affects both **decision quality** and **explanation quality** in AI-driven trading.

This README is the **complete recreation guide** — read it top to bottom and you can rebuild, install, configure, and run the entire project from scratch. For a copy-paste list of just the commands needed to reproduce the experiments, see **[RUN_EXPERIMENTS.md](RUN_EXPERIMENTS.md)**.

> **Status note (kept current with source):** The framework was built on top of the open-source *TradingAgents* (LangGraph) skeleton and heavily extended with: Pydantic structured output, an explainability module, a shared deterministic risk engine, heuristic baselines, a single-agent comparison system, and a full evaluation harness (trading metrics + explainability metrics + statistical significance tests).

---

## 1. Research Objectives

| ID | Objective | Key Question |
|----|-----------|-------------|
| **RO1** | Multi-agent coordination comparison | Does structured communication improve decision quality over single-agent or unstructured-prose multi-agent approaches? |
| **RO2** | Transparent reasoning with explainability | Can a multi-agent pipeline produce understandable, *grounded* explanations of its trading logic? |
| **RO3** | Comprehensive evaluation | How does TradeXplain perform against baselines across financial metrics **and** explanation-quality metrics, across market regimes (bull/bear) and execution modes (ideal/realistic)? |

The headline experiments compare three LLM systems and five heuristic baselines on **NVDA** across two regimes: **2024 Q1 (bull, +88%)** and **2025 Q1 (bear, −21%)**, $100K capital, realistic execution.

---

## 2. The Three LLM Systems Being Compared (RO1)

All three LLM systems share the **same deterministic risk engine** (`baselines/risk_utils.py`) and the **same data**. Only the way the LLM produces its BUY/SELL/HOLD signal differs.

| System | Key in `--systems` | Description | How it's selected |
|--------|--------------------|-------------|-------------------|
| **Single-Agent LLM** | `single_agent` | One `gpt-4o-mini` call per day. All data dumped into one prompt. No roles, no debate, no schemas. Ends with `FINAL DECISION: BUY/SELL/HOLD`. | `comparison_systems/single_agent.py` (`SingleAgentLLM`) |
| **Naive Multi-Agent** | `naive_multi_agent` | The full LangGraph pipeline, but agents communicate in **free-form prose** (no Pydantic validation). | `config["structured_output"] = False` |
| **TradeXplain Structured** | `tradexplain_structured` | The full pipeline with an **enforced Pydantic JSON schema at every agent boundary**. This is the proposed system. | `config["structured_output"] = True` (default) |

The structured-vs-naive switch lives inside each agent, e.g. `tradingagents/agents/analysts/market_analyst.py`:

```python
if structured:
    structured_llm = llm.with_structured_output(AnalystReport)
    report = structured_llm.invoke(f"produce a structured report:\n\n{result.content}")
    report = report.model_dump_json()   # validated JSON string
else:
    report = result.content              # raw prose
```

### Heuristic baselines (also RO1/RO3 floor)

| System | Key | File | Default params |
|--------|-----|------|----------------|
| Buy & Hold | `buy_hold` | `baselines/buy_hold.py` | buy day 1, sell last day |
| EMA Crossover | `ema_crossover` | `baselines/ema_crossover.py` | short 9 / long 21, `60m` interval |
| RSI Mean Reversion | `rsi_mean_reversion` | `baselines/rsi_mean_reversion.py` | period 14, buy <30 / sell >70 |
| SMA Crossover | `sma_crossover` | `baselines/sma_crossover.py` | short 50 / long 200 (daily) |
| MACD Signal | `macd_signal` | `baselines/macd_signal.py` | fast 12 / slow 26 / signal 9 |

---

## 3. Architecture

```
                         TradeXplain Pipeline
                         ====================

 [Market Analyst] [Social/Sentiment] [News Analyst] [Fundamentals Analyst]
        |                |                 |                |
        v                v                 v                v
     AnalystReport    AnalystReport    AnalystReport    AnalystReport
        |                |                 |                |
        +--------+-------+--------+--------+
                 |
                 v
      [Bull Researcher] <--debate (max_debate_rounds)--> [Bear Researcher]
                 |
                 v
         [Research Manager]  --> JudgeDecision  (investment_plan)
                 |                               (gpt-4o "deep think")
                 v
            [Trader Agent]   --> TraderPlan      (trader_investment_plan)
                 |
                 v
  [Aggressive] <--debate (max_risk_discuss_rounds)--> [Conservative] <--> [Neutral]
                 |
                 v
          [Risk Manager]     --> FinalDecision (BUY/SELL/HOLD + position size)
                 |                               (gpt-4o "deep think")
                 v
       [Explainability Module]  --> Normal / Expert explanation   (RO2)
                 |
                 v
       [Deterministic Risk Engine]  --> sizing, ATR stops, fees, slippage
```

**10 agents total.** Only the two judges (**Research Manager** and **Risk Manager**) use the deep model `gpt-4o`; everything else uses `gpt-4o-mini`. The LLM only emits a BUY/SELL/HOLD signal — **all position sizing, stops, take-profits, and costs are deterministic** in the shared risk engine.

### The Risk Manager can veto the trader (structured system)
The Risk Manager normally passes the trader's action through, overriding it only when:
- **V1:** a concrete time-critical threat not yet priced in,
- **V2:** ≥2 analysts cite the same downside with high conviction **and** trader confidence < 50, or
- **V3:** the trader's entry/exit levels are inconsistent or missing.

It also outputs a position-size suggestion: *Full / Half / Small / No position*.

---

## 4. Technology Stack & Dependencies

- **Python ≥ 3.10** (developed on 3.11; conda recommended)
- **Orchestration:** LangGraph + LangChain (`langgraph 1.0.x`, `langchain 1.0.x`)
- **LLMs:** OpenAI via `langchain-openai` (`gpt-4o`, `gpt-4o-mini`). Anthropic / Google libraries are installed but not used by default.
- **Structured output:** Pydantic v2 (`pydantic 2.12.x`)
- **Vector memory:** ChromaDB (`chromadb 1.3.x`) with OpenAI embeddings
- **Data:** `yfinance`, Alpha Vantage (REST), `finnhub-python`, `praw` (Reddit), `stockstats`
- **Analysis/plots:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`

The full, version-pinned list is in [requirements.txt](requirements.txt). `pyproject.toml`/`setup.py` describe the inherited `tradingagents` package metadata but `requirements.txt` is the source of truth for the environment.

---

## 5. Setup

### 5.1 Create the environment & install

```bash
# (recommended) conda — Python 3.11
conda create -n trading_bot_junxian_fyp python=3.11
conda activate trading_bot_junxian_fyp

# OR a plain venv
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
```

> PyTorch is **not** in `requirements.txt` and is **not required** for the core experiments. Only install it if you extend the project with local models:
> `pip install torch torchvision torchaudio` (CPU) or `--index-url https://download.pytorch.org/whl/cu121` (CUDA).

### 5.2 Configure API keys

There is **no `.env.example`** — create a `.env` file in the project root (`tradeXplain/.env`) with these three keys:

```bash
OPENAI_API_KEY=sk-...            # all LLM calls (gpt-4o / gpt-4o-mini) + embeddings + LLM-judge
ALPHA_VANTAGE_API_KEY=...        # fundamentals + news sentiment downloads
FINNHUB_API_KEY=...              # company news headlines downloads
```

- `OPENAI_API_KEY` — required for all LLM systems and the G-EVAL / contradiction LLM judge.
- `ALPHA_VANTAGE_API_KEY` — required to **download** fundamentals & news (free tier: 25 calls/day, 5/min).
- `FINNHUB_API_KEY` — required to **download** company news (free tier: 60 calls/min).

`.env` is loaded by `main.py` and the scripts via `python-dotenv`.

### 5.3 Data directories (auto-resolved)

`tradingagents/default_config.py` resolves data paths **relative to the repo**, so no editing is normally needed:

```python
"data_dir":       <repo>/results/data
"data_cache_dir": <repo>/results/data_cache
"results_dir":    ./results            # override with env TRADINGAGENTS_RESULTS_DIR
```

> ⚠️ The two **download scripts hard-code an absolute `DATA_DIR`** (`C:\Users\User\Desktop\tradeExperiment\tradeXplain\results\data`). If your repo lives elsewhere, edit the `DATA_DIR` constant at the top of `download_finnhub_news.py` and `download_fundamentals.py` to point at `<your-repo>/results/data`.

### 5.4 Download the offline data (one-time, **required** before backtests)

The default config reads **local pre-downloaded** fundamentals & news (`fundamental_data: "local"`, `news_data: "local,openai"`) to avoid hammering rate-limited APIs during backtests. You must populate these once per ticker/period:

```bash
# Company + global market news (Finnhub headlines + Alpha Vantage sentiment), per period
python download_finnhub_news.py --ticker NVDA --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --ticker NVDA --start 2025-01-01 --end 2025-03-31
python download_finnhub_news.py --global-market --start 2024-01-01 --end 2024-03-31
python download_finnhub_news.py --global-market --start 2025-01-01 --end 2025-03-31

# Fundamentals (balance sheet, cash flow, income statement) — historical, look-ahead-safe
python download_fundamentals.py --ticker NVDA
```

Price data (`yfinance`) is fetched live/cached at runtime and needs no pre-download.

---

## 6. Quick Start

### Single trading decision (smoke test)

```bash
python main.py
```

Runs the full structured pipeline for **NVDA on 2024-02-20** (hardcoded in `main.py`; debug on, `max_debate_rounds=1`) and prints the final decision. Edit `main.py` to change ticker/date/models.

### Sanity-check the data layer

```bash
python test.py                       # times get_stock_stats_indicators_window for AAPL/MACD
python backtests/risk_sanity_checks.py   # asserts position sizing, daily-loss limit, ATR
```

### Full evaluation (all 8 systems, one command)

```bash
python evaluation/run_evaluation.py \
    --symbol NVDA --start 2024-01-02 --end 2024-03-29 \
    --capital 100000 --execution-mode realistic
```

→ writes everything to `results/NVDA/evaluation/realistic/`. **All LLM runs are resume-safe** — re-run the exact same command and already-processed dates are skipped.

See **[RUN_EXPERIMENTS.md](RUN_EXPERIMENTS.md)** for the complete, ordered command set.

---

## 7. Command Reference

### 7.1 Unified evaluation harness — `evaluation/run_evaluation.py`

Runs any subset of the 8 systems under identical conditions and builds the comparison table/chart.

| Flag | Type / default | Meaning |
|------|----------------|---------|
| `--symbol` | required | Ticker, e.g. `NVDA` |
| `--start` / `--end` | required | `YYYY-MM-DD` date range |
| `--capital` | float, `100000` | Starting capital |
| `--execution-mode` | `ideal` \| `realistic` (default `realistic`) | Friction model |
| `--systems` | list, default = all 8 | Any of: `single_agent naive_multi_agent tradexplain_structured buy_hold ema_crossover rsi_mean_reversion sma_crossover macd_signal` |
| `--exclude` | list | Systems to drop from the overlay chart only (still run & saved) |
| `--chart-only` | flag | Skip runs; just redraw `comparison_equity.png` from existing CSVs |

**Outputs** → `results/{symbol}/evaluation/{mode}/`:
`{system}_decisions.csv`, `{system}_equity.png`, `comparison_results.csv`, `comparison_equity.png`.

### 7.2 Heuristic baselines (each is standalone)

Common flags: `--symbol --start --end --capital [--plot] [--plot-path] [--csv-path]`. Extra per-strategy flags:

| Script | Extra flags (defaults) |
|--------|------------------------|
| `baselines/buy_hold.py` | *(none)* |
| `baselines/ema_crossover.py` | `--short 9 --long 21 --interval 60m` |
| `baselines/sma_crossover.py` | `--short-period 50 --long-period 200` |
| `baselines/rsi_mean_reversion.py` | `--period 14 --lower 30 --upper 70 --interval 60m` |
| `baselines/macd_signal.py` | `--fast-period 12 --slow-period 26 --signal-period 9` |

### 7.3 LLM backtest engine — `backtests/daily_trade_xplain.py`

The per-day engine used internally by the harness. Flags: `--symbol --start --end --capital [--debug] [--execution-mode ideal|realistic] [--plot-path] [--csv-path]`. Tracks per-day OpenAI token cost to a `*_decisions_cost.csv`. Resume-safe (restores portfolio state from the last CSV row, skips processed dates).

### 7.4 Explainability evaluation — `evaluation/run_explainability.py`

Walks each LLM system's log folder, extracts explanations, pairs them with the executed action, and computes the 6 explainability metrics.

| Flag | Default | Meaning |
|------|---------|---------|
| `--symbol` | required | Ticker |
| `--logs-dir` | required | Dir containing per-system log subfolders |
| `--decisions-dir` | required | Dir containing `{system}_decisions.csv` |
| `--output-dir` | required | Where to write the two output CSVs |
| `--period-label` | `run` | Suffix for output filenames (e.g. `2024Q1`) |
| `--judge-model` | `gpt-4o-mini` | LLM for G-EVAL + contradiction rate |
| `--skip-llm-metrics` | flag | Compute only the 4 free programmatic metrics |
| `--systems` | all LLM systems | Subset to evaluate |
| `--render-with-explainer` | flag | Render structured JSON to prose before scoring readability |

**Outputs:** `explainability_results_{label}.csv` (per-system summary) + `explainability_per_day_{label}.csv` (audit trail).

### 7.5 Statistical significance — `evaluation/run_significance_tests.py`

Chi-square / Fisher-exact tests on the binary explainability metrics across regimes.
Flags: `--results-2024 --results-2025 --n-2024 61 --n-2025 60 --output`.

### 7.6 Other evaluation tools

| Script | Purpose | Key flags |
|--------|---------|-----------|
| `evaluation/comparison_chart.py` | Redraw the equity overlay from existing CSVs | `--dir --symbol --start --end [--exclude ...]` |
| `evaluation/build_human_grade_sample.py` | Sample N random days × 3 systems for manual grading | `--logs-dir --decisions-dir --output-dir [--period-label] [--n-days 5] [--seed 42]` |
| `evaluation/score_human_vs_g_eval.py` | Correlate human scores vs G-EVAL | `--human-csv --logs-dir --decisions-dir --output [--judge-model]` |
| `backtests/compare_baseline_vs_tradexplore.py` | Overlay one baseline vs TradeXplain vs buy&hold | `--tradexplore-csv --symbol --start --end [--baseline-csv] [--output-path]` |

### 7.7 Data download scripts

| Script | Purpose | Flags |
|--------|---------|-------|
| `download_finnhub_news.py` | Pre-download company **or** global-market news (Finnhub headlines + AV sentiment) → `results/data/finnhub_data/news_data/{TICKER\|GLOBAL_MARKET}_data_formatted.json` | `--ticker T --start --end` *(company mode)* **or** `--global-market --start --end` |
| `download_fundamentals.py` | Pre-download AV balance sheet / cash flow / income statement → `results/data/.../{ticker}/*.json` | `--ticker T [--include-overview]` |

---

## 8. Explainability Module (RO2)

`tradingagents/explainability/explainer.py` → `ExplainabilityModule`.

```python
from tradingagents.explainability.explainer import ExplainabilityModule

ex = ExplainabilityModule()
ex.load_from_json("eval_results/NVDA/TradeXplainStructured_logs/full_states_log_2024-02-20.json")

print(ex.explain("2024-02-20", mode="normal"))   # concise, plain-language summary
print(ex.explain("2024-02-20", mode="expert"))   # full section-by-section breakdown
```

Or directly off a live graph: `ta.explain(trade_date, mode="normal"|"expert")` (see `TradingAgentsGraph` below).

- **Normal mode:** recommendation + confidence, a short "why", and risks to watch.
- **Expert mode:** all analyst reports → bull/bear debate → research-manager decision → trader plan → risk debate → final decision, each with structured fields.

---

## 9. Evaluation Metrics

### Trading performance — `evaluation/metrics.py`
`compute_metrics_from_csv(path, equity_column="equity")` and `compute_trading_metrics(equity_series, trade_pnls=None, risk_free_rate=0.0, annualisation_factor=252)` return a `MetricsResult` with:

| Field (`to_dict` key) | Meaning |
|------------------------|---------|
| `CR%` | Cumulative return |
| `MRR%` | Mean daily return |
| `Sharpe` | Annualised Sharpe (252) |
| `Sortino` | Annualised Sortino (downside dev only) |
| `MDD%` | Max drawdown |
| `MDDD` | Max drawdown duration (trading days) |
| `PF` | Profit factor (gross win / gross loss) |
| `Trades` | Round-trip trade count |
| `Win%` | Winning-trade rate |

### Explanation quality — `evaluation/explainability_metrics.py`
`compute_all_explainability_metrics(explanations, actual_actions, source_data=None, llm=None)` → `ExplainabilityMetrics`:

| Metric | Range | Method | Notes |
|--------|-------|--------|-------|
| G-EVAL | 1–5 | LLM-as-judge | needs `llm`; 0 if absent |
| Readability | 0–100 | Flesch Reading Ease | pure formula (penalises dense JSON) |
| Action Consistency | 0–100% | programmatic | explanation's action == executed action |
| Groundedness | 0–100% | programmatic | structured: any of `risk_flags/key_factors/reasons/evidence/key_metrics` populated; prose: ≥3 numeric refs |
| Contradiction Rate | 0–100% | LLM-as-judge | needs `llm`; lower is better |
| Risk Coverage | 0–100% | programmatic | `risk_flags` populated, or risk keywords present |

---

## 10. Structured Output Schemas

`tradingagents/agents/utils/schemas.py`. Enums: `ActionView{BUY,SELL,HOLD}`, `DebatePosition{BULLISH,BEARISH}`, `RiskStance{AGGRESSIVE,CONSERVATIVE,NEUTRAL}`.

| Schema | Used by | Fields |
|--------|---------|--------|
| `AnalystReport` | 4 analysts | `view, confidence(0-100), reasons[], risk_flags[], key_metrics[], summary` |
| `DebateArgument` | Bull/Bear | `position, confidence, key_points[], counterarguments[], evidence[], summary` |
| `JudgeDecision` | Research Manager | `decision, confidence, rationale, key_factors[], dissenting_view` |
| `TraderPlan` | Trader | `action, confidence, rationale, entry_conditions, exit_conditions` |
| `RiskAssessment` | 3 risk debaters | `stance, risk_level(1-10), key_risks[], mitigations[], counterarguments[], summary` |
| `FinalDecision` | Risk Manager | `action, confidence, rationale, risk_flags[], position_size_suggestion` |

---

## 11. Configuration Reference

`tradingagents/default_config.py` → `DEFAULT_CONFIG`. Verbatim key values:

```python
{
  "llm_provider": "openai",
  "deep_think_llm": "gpt-4o",        # judges only (Research Manager, Risk Manager)
  "quick_think_llm": "gpt-4o-mini",  # analysts, debaters, trader, single-agent
  "backend_url": "https://api.openai.com/v1",

  "structured_output": True,         # True = TradeXplain Structured; False = Naive Multi-Agent
  "max_debate_rounds": 1,
  "max_risk_discuss_rounds": 1,
  "max_recur_limit": 100,
  "execution_mode": "realistic",     # "ideal" or "realistic"

  "risk_management": {
    "RISK_PCT_LONG": 0.01,           # 1% equity risk per long
    "RISK_PCT_SHORT": 0.005,         # 0.5% per short
    "MAX_NOTIONAL_PCT": 0.50,        # max 50% equity per position
    "STOP_ATR_MULT": 2.5,            # stop = entry ∓ 2.5*ATR
    "TP_R_MULT": 3.0,                # take profit = 3R
    "TRAIL_START_R": 1.0,            # trail activates after +1R
    "TRAIL_ATR_MULT": 1.0,           # trail distance = 1.0*ATR
    "MAX_DAILY_LOSS_PCT": 0.03,      # 3% daily loss limit
    "MAX_OPEN_POSITIONS": 5,
    "ATR_PERIOD": 14,
    "SKIP_TRADE_IF_NO_ATR": True,
    "FEE_PCT": 0.001,                # 0.1% commission (realistic mode)
    "SLIPPAGE_BPS": 5,               # 5 bps slippage (realistic mode)
    "USE_NEXT_BAR_OPEN": True,       # execute at next bar open (latency)
  },

  "data_vendors": {
    "core_stock_apis": "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data": "local",     # pre-downloaded AV files, yfinance fallback
    "news_data": "local,openai",     # local first; comma = concatenate sources
  },
  "tool_vendors": {                  # per-tool fallback overrides
    "get_fundamentals": "local", "get_balance_sheet": "local",
    "get_cashflow": "local", "get_income_statement": "local",
    "get_news": "local", "get_global_news": "local",
  },
}
```

> **Two risk-parameter sources — important.** The **baselines** use `RISK_DEFAULTS` in `baselines/risk_utils.py` (`STOP_ATR_MULT=1.5`, `TP_R_MULT=2.0`). The **LLM systems** pass `DEFAULT_CONFIG["risk_management"]` (`STOP_ATR_MULT=2.5`, `TP_R_MULT=3.0`) via `config_overrides`. They are intentionally distinct; keep both in mind when reproducing exact equity curves.

### Execution modes

| Mode | Behaviour | Use |
|------|-----------|-----|
| `ideal` | no stops/sizing/fees; full capital per trade | isolate raw signal quality |
| `realistic` | ATR stops, trailing stops, risk sizing, 0.1% fees, 5 bps slippage, next-bar-open, daily loss limit | real-world conditions |

---

## 12. Project Structure

```
tradeXplain/
├── main.py                          # quick-start: NVDA 2024-02-20, structured pipeline
├── test.py                          # micro-benchmark of the indicator data path
├── requirements.txt                 # PINNED dependencies (source of truth)
├── pyproject.toml / setup.py        # inherited 'tradingagents' package metadata
├── .env                             # API keys (create yourself; not committed)
├── download_finnhub_news.py         # pre-download news (company / global market)
├── download_fundamentals.py         # pre-download AV fundamentals
├── tradexplain_skill.md             # deep reference: behaviour, findings, RO framing
│
├── tradingagents/                   # ── CORE FRAMEWORK ──
│   ├── default_config.py            # DEFAULT_CONFIG (see §11)
│   ├── agents/
│   │   ├── analysts/                # market / social_media / news / fundamentals _analyst.py
│   │   ├── researchers/             # bull_researcher.py, bear_researcher.py
│   │   ├── managers/                # research_manager.py (invest judge), risk_manager.py (final)
│   │   ├── risk_mgmt/               # aggresive_/conservative_/neutral_debator.py
│   │   ├── trader/trader.py
│   │   └── utils/
│   │       ├── schemas.py           # Pydantic structured-output schemas (§10)
│   │       ├── agent_states.py      # AgentState, InvestDebateState, RiskDebateState
│   │       ├── memory.py            # FinancialSituationMemory (ChromaDB + OpenAI embeddings)
│   │       ├── agent_utils.py       # tool exports + create_msg_delete()
│   │       ├── core_stock_tools.py  # get_stock_data
│   │       ├── technical_indicators_tools.py  # get_indicators
│   │       ├── fundamental_data_tools.py       # get_fundamentals/balance_sheet/cashflow/income
│   │       └── news_data_tools.py   # get_news/get_global_news/insider_*
│   ├── graph/
│   │   ├── trading_graph.py         # TradingAgentsGraph (orchestrator: propagate/explain/reflect)
│   │   ├── setup.py                 # GraphSetup — LangGraph topology
│   │   ├── propagation.py           # Propagator — initial AgentState
│   │   ├── conditional_logic.py     # ConditionalLogic — debate/analyst routing
│   │   ├── reflection.py            # Reflector — post-trade memory updates
│   │   └── signal_processing.py     # SignalProcessor — extract BUY/SELL/HOLD
│   ├── explainability/explainer.py  # ExplainabilityModule (normal/expert) — RO2
│   └── dataflows/                   # vendor integrations + routing
│       ├── interface.py             # route_to_vendor(), get_vendor(), fallback chains
│       ├── config.py                # get/set/initialize_config
│       ├── local.py                 # pre-downloaded files (yfin CSV, finnhub, AV, reddit, simfin)
│       ├── y_finance.py / yfin_utils.py
│       ├── alpha_vantage*.py        # stock / indicator / fundamentals / news / common
│       ├── openai.py                # LLM-synthesised fundamentals/news fallback
│       ├── reddit_utils.py          # reddit scraping
│       └── stockstats_utils.py      # technical indicator computation
│
├── comparison_systems/single_agent.py   # SingleAgentLLM (RO1 system a)
│
├── baselines/                       # heuristic baselines + shared risk engine
│   ├── buy_hold.py ema_crossover.py rsi_mean_reversion.py sma_crossover.py macd_signal.py
│   └── risk_utils.py                # RISK_DEFAULTS, ATR, sizing, trailing stops (SHARED)
│
├── backtests/
│   ├── daily_trade_xplain.py        # per-day LLM backtest engine (resume-safe, cost-tracked)
│   ├── compare_baseline_vs_tradexplore.py
│   └── risk_sanity_checks.py        # no-arg self-tests
│
├── evaluation/                      # ── EVALUATION HARNESS ──
│   ├── run_evaluation.py            # runs all 8 systems → comparison table/chart
│   ├── metrics.py                   # trading metrics (MetricsResult)
│   ├── explainability_metrics.py    # 6 explanation-quality metrics
│   ├── run_explainability.py        # RO2 harness over log folders
│   ├── run_significance_tests.py    # chi-square / Fisher on binary metrics
│   ├── comparison_chart.py          # redraw equity overlay
│   ├── build_human_grade_sample.py  # sample days for manual grading
│   └── score_human_vs_g_eval.py     # human vs G-EVAL correlation
│
├── analysis/                        # ── CROSS-PERIOD ANALYSIS ──
│   ├── RESULTS_INVENTORY.md         # full results catalogue + metric explanations + verdicts
│   ├── significance_summary.csv
│   └── human_grade/                 # template CSV + source explanation text
│
├── result_presentation/            # static HTML report (index/performance/explainability/...)
│
├── results/                         # ── OUTPUTS + INPUT DATA ──
│   ├── data/                        # INPUT: downloaded news, fundamentals, price CSVs (do not delete)
│   ├── data_cache/                  # INPUT: cached indicators
│   └── NVDA/
│       ├── evaluation/{mode}/       # what run_evaluation.py writes (decisions/equity/comparison)
│       ├── 2024Q1_bull/             # curated thesis layout: trading/ explainability/ agent_logs/
│       └── 2025Q1_bear/             #   (manually reorganised; see analysis/RESULTS_INVENTORY.md)
│
├── eval_results/                    # agent reasoning logs (per system, per day)
│   └── {TICKER}/{Variant}_logs/full_states_log_{date}.json
│
└── _archive/                        # old runs & backups (ignore)
```

### Two results layouts (don't be surprised)
- **Scripts write to** `results/{symbol}/evaluation/{mode}/` and logs to `eval_results/{TICKER}/{TradeXplainStructured_logs|NaiveMultiAgent_logs|SingleAgentLLM_logs}/`.
- **The thesis artefacts were then manually reorganised** into `results/NVDA/{2024Q1_bull,2025Q1_bear}/{trading,explainability,agent_logs}/`. `analysis/RESULTS_INVENTORY.md` is the authoritative map of that curated layout and the headline numbers.

---

## 13. Costs & Practical Notes

Per structured-pipeline run (one trading day): 4 analyst calls + bull/bear debate + 1 research-manager judge (`gpt-4o`) + 1 trader + 3 risk debaters + 1 risk-manager judge (`gpt-4o`). Single-agent = 1 `gpt-4o-mini` call/day. A 60-day, 3-LLM-system, 2-regime run is the bulk of the cost; baselines are free.

- **Resume:** all LLM runs append to their CSV and restore state from the last row — re-running the same command continues where it stopped. Safe to interrupt.
- **Logs accumulate per session:** the last `full_states_log_{date}.json` of a session contains every date from that session (used by the explainability harness).
- **Reduce cost while iterating:** keep both models on `gpt-4o-mini`, or run a 5–10 day window first to validate before scaling.

For deeper behavioural findings (single-agent's "always-BUY" bias, TradeXplain's short-timing weakness, regime-by-regime results, and RO framing guidance), see [tradexplain_skill.md](tradexplain_skill.md) and [analysis/RESULTS_INVENTORY.md](analysis/RESULTS_INVENTORY.md).

---

## 14. Reproducing the Thesis Results

The exact, ordered command sequence — data download → baselines → LLM systems → explainability → significance → charts, for both regimes and both execution modes — lives in **[RUN_EXPERIMENTS.md](RUN_EXPERIMENTS.md)**.
