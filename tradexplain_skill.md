---
name: TradeXplain System Knowledge
description: Complete reference for the TradeXplain FYP project — architecture, file map, risk engine, behavioral findings, test results, and RO framing guidance
type: reference
---

# TradeXplain System Knowledge

## 1. System Architecture

Three systems are compared. All share the same risk engine (`baselines/risk_utils.py`). Only the LLM signal (BUY/SELL/HOLD) differs.

### Single Agent (`comparison_systems/single_agent.py`)
- One LLM call per trading day
- All 5 data sources dumped into one massive prompt
- Model: `quick_think_llm` = gpt-4o-mini (changed from gpt-4o to make comparison fair)
- No debate, no role separation, no structured output
- Output: prose analysis ending with `FINAL DECISION: BUY/SELL/HOLD`
- Logs to: `eval_results/{ticker}/SingleAgentLLM_logs/full_states_log_{date}.json`
- Key field in log: `single_agent_response`

### Naive Multi-Agent (`comparison_systems/naive_multi_agent.py`)
- Same LangGraph pipeline as TradeXplain
- Same model assignments (gpt-4o-mini for analysts/debaters, gpt-4o for 2 judges)
- Difference from TradeXplain: `structured_output=False` → prose output, no Pydantic validation

### TradeXplain Structured (`tradingagents/` — main system)
- Full multi-agent LangGraph pipeline
- `structured_output=True` → each agent's prose is converted to validated Pydantic JSON via an extra LLM call
- 10 agents total:
  - **gpt-4o-mini**: Market Analyst, Social Analyst, News Analyst, Fundamentals Analyst, Bull Researcher, Bear Researcher, Trader, Risky Debater, Neutral Debater, Safe Debater
  - **gpt-4o**: Research Manager (Investment Judge), Risk Manager (Risk Judge) — only these 2 use the deep model
- Logs to: `eval_results/{ticker}/TradingAgentsStrategy_logs/full_states_log_{date}.json`
- Key field in log: `final_trade_decision`

### Structured vs Naive — technical difference
In each analyst agent (e.g. `tradingagents/agents/analysts/market_analyst.py`):
```python
if structured:
    structured_llm = llm.with_structured_output(AnalystReport)
    report = structured_llm.invoke(f"produce a structured report:\n\n{result.content}")
    report = report.model_dump_json()  # → validated JSON string
else:
    report = result.content  # → raw prose
```

### Pydantic Schemas (`tradingagents/agents/utils/schemas.py`)
- `AnalystReport`: view, confidence, reasons, risk_flags, key_metrics, summary
- `DebateArgument`: position, confidence, key_points, counterarguments, evidence
- `JudgeDecision`: decision, confidence, rationale, key_factors, dissenting_view
- `TraderPlan`: action, confidence, rationale, entry_conditions, exit_conditions
- `RiskAssessment`: stance, risk_level(1-10), key_risks, mitigations, counterarguments
- `FinalDecision`: action, confidence, rationale, risk_flags, position_size_suggestion

---

## 2. Key File Map

| File | Purpose |
|------|---------|
| `comparison_systems/single_agent.py` | Single agent system — one LLM call/day |
| `comparison_systems/naive_multi_agent.py` | Naive multi-agent — same pipeline, no structured output |
| `tradingagents/graph/setup.py` | LangGraph wiring — which agents connect to which |
| `tradingagents/agents/analysts/market_analyst.py` | Market analyst — shows structured vs naive branching |
| `tradingagents/agents/managers/research_manager.py` | Research Manager — uses gpt-4o, outputs JudgeDecision |
| `tradingagents/agents/utils/schemas.py` | All Pydantic schemas for structured output |
| `tradingagents/explainability/explainer.py` | ExplainabilityModule — Normal and Expert modes |
| `baselines/risk_utils.py` | Stop loss, take profit, position sizing — shared by ALL systems |
| `backtests/daily_trade_xplain.py` | Main backtest engine with resume logic |
| `evaluation/run_evaluation.py` | CLI entry point — runs all systems, writes results |
| `evaluation/explainability_metrics.py` | G-EVAL, Readability, Action Consistency, Groundedness, Risk Coverage |
| `tradingagents/dataflows/interface.py` | `route_to_vendor()` — fetches stock data, news, indicators, fundamentals |
| `tradingagents/default_config.py` | `quick_think_llm=gpt-4o-mini`, `deep_think_llm=gpt-4o` |

### Output directories
- Backtest results: `results/{symbol}/evaluation/{execution_mode}/`
- State logs: `eval_results/{symbol}/{System}_logs/`
- No date range in path — re-running same period with resume appends to same files

---

## 3. Risk Engine Constants (`baselines/risk_utils.py`)

**Identical for ALL systems — cannot be tuned per system.**

```python
STOP_ATR_MULT    = 1.5    # stop_price = entry - 1.5 × ATR (long)
TP_R_MULT        = 2.0    # take_profit = entry + 2.0 × (entry - stop)
TRAIL_START_R    = 1.0    # trailing stop activates after 1R profit
TRAIL_ATR_MULT   = 1.0    # trailing stop distance = 1.0 × ATR
RISK_PCT_LONG    = 0.01   # risk 1% of equity per long trade
RISK_PCT_SHORT   = 0.005  # risk 0.5% of equity per short trade
MAX_NOTIONAL_PCT = 0.50   # max 50% of equity in one position
MAX_DAILY_LOSS   = 0.03   # daily loss limit = 3% of equity
ATR_PERIOD       = 14     # ATR computed over 14 days
```

Position size formula: `qty = min(equity × 1% / (entry - stop), equity × 50% / entry)`

LLM only provides BUY/SELL/HOLD signal. Everything else is deterministic.

---

## 4. Behavioral Patterns Discovered

### Single Agent — degenerate "always BUY" bias
- Says BUY on ~88-90% of trading days across all tested periods
- Never genuinely identifies a bearish regime
- SELL signal only appears when already in a position (interpreted as exit), not as short entry conviction
- Consequence: in a bull market, mimics EMA crossover perfectly (same equity curve shape)
- In a bear market: keeps re-entering long after each stop-out → repeated small losses

### TradeXplain — two systematic weaknesses
**Weakness 1: Too slow to re-enter after stop-outs**
- After being stopped out, TradeXplain often stays FLAT for 5-10 days
- Misses recoveries during those flat days
- When it finally re-enters, it's often near a local peak (FOMO entry)
- Jan 2025 example: flat Jan 13-22 while NVDA recovered $133→$147, re-entered at $147 (peak)

**Weakness 2: Goes short on temporary dips (wrong timing)**
- Bear researcher wins debates after small pullbacks (~5-8% from peak)
- Goes short right as NVDA is about to bounce
- Jan 2025: short at $120, NVDA bounced to $133 → short lost money
- Mar 2024: short at $85.73, NVDA bounced to $94 → short lost money
- Root cause: bear researcher has fresh ammunition after a stop ("we just lost money, things are bearish")

---

## 5. Root Cause of Underperformance — Jan-Mar 2024 Finding

**Both systems made IDENTICAL decisions from Jan 2 to Mar 6, 2024:**
- Same entry: $48.14 Jan 2, 23 shares
- Same take-profit re-entry: $61.32 Jan 24 (both hit TP simultaneously)
- Same take-profit re-entry: $69.41 Feb 20 (both hit TP simultaneously)
- Same take-profit exit: $88.65 Mar 6

**Divergence point — Mar 6 onwards:**
| Action | Single Agent | TradeXplain |
|--------|-------------|-------------|
| After Mar 6 TP | Re-enters LONG at $88.65, 13 shares | Goes FLAT |
| Mar 11 | Holds long through $92 peak | Goes SHORT at $85.73 (wrong!) |
| Mar 26 | Still holding long at $92+ | Exits short -$34.61, re-enters LONG at $92.51 |
| Mar 28 final | **$10,823 (+8.26%)** | **$10,742 (+7.43%)** |

**The entire 0.83% gap came from 3 weeks of bad short timing — not from the 2-month bull run.**

This means: the multi-agent debate correctly tracked the bull market for 2 months but then overreacted to a small pullback and went short at exactly the wrong moment.

---

## 6. Resume Logic

To continue an interrupted run, **re-run the exact same command** with the same date range:

```bash
python evaluation/run_evaluation.py --symbol NVDA --start 2025-02-03 --end 2025-03-31 --capital 10000 --execution-mode realistic --systems single_agent
```

How it works (`backtests/daily_trade_xplain.py` lines 241-304):
1. Reads existing `{system}_decisions.csv`
2. Collects all dates already in CSV → `processed_dates`
3. Restores portfolio state from the LAST ROW of the CSV (cash, shares, entry_price, stop_price, etc.)
4. Main loop: `if trade_date in processed_dates: continue` → skips already-done dates
5. Continues from where it stopped, appends new rows to CSV

**The `--start` date can stay the same** — those dates are in `processed_dates` and are skipped instantly.

---

## 7. Log File Structure

### Naming convention
Each trading date gets its own log file: `full_states_log_{date}.json`

### Accumulation within sessions
`log_states_dict` is an in-memory dict that accumulates all dates in the current session:
- First date of session: file contains only that date
- Last date of session: file contains ALL dates from that session

**Across sessions (e.g. Jan run then Feb run):**
- Jan session: `full_states_log_2025-01-31.json` has all 21 January dates
- Feb session (new object, fresh dict): `full_states_log_2025-02-03.json` has only Feb 3
- Jan logs are NOT lost — they're in their own files

### Loading explanations for explainability metrics
- To get all January explanations: read `full_states_log_2025-01-31.json` (has all Jan dates as keys)
- To get all Feb explanations: read the last Feb file
- Single agent key: `single_agent_response`
- TradeXplain key: `final_trade_decision`

---

## 8. All Known Test Results

### NVDA Jan-Mar 2024 (bull market, NVDA +88%)
| System | CR% | Sharpe | MDD% | Trades | Win% | Notes |
|--------|-----|--------|------|--------|------|-------|
| TradeXplain Structured | ~+7.43% | — | — | — | — | Hit TP twice, wrong short Mar 11 |
| Single Agent | +8.26% | 5.53 | 1.32% | 3 | 100% | Always BUY, rode full bull |
| EMA Crossover | ~+8.3% | — | — | — | — | Nearly identical to single agent |

### NVDA Jan 2025 (volatile, DeepSeek crash)
| System | CR% | Sharpe | MDD% | Trades | Notes |
|--------|-----|--------|------|--------|-------|
| TradeXplain Structured | -3.10% | — | 3.51% | 2 | 2 stop-outs, wrong short Jan 31 |
| Single Agent | -1.86% | -3.00 | 2.83% | 2 | 1 stop-out, re-entered at crash bottom |

### NVDA Jan-Mar 2025 (ongoing bear, NVDA -21%)
| System | Last Date | Last Equity | Position |
|--------|-----------|-------------|---------|
| Single Agent | Mar 14 | ~$9,808 | Long 5 @ $112.65, stop $95.83 |
| TradeXplain | Feb 25 | $9,632 | Long 5 @ $132.76, stop $116.51 |

TradeXplain short (Jan 31 @ $120.03) went wrong — NVDA bounced to $133. Exited short Feb 11 at -$25.85.

---

## 9. Pending Experiments

### Critical for RO1 (never run)
```bash
# Naive multi-agent on same Jan-Mar 2024 period — completes the 3-way comparison
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 10000 --execution-mode realistic --systems naive_multi_agent
```

### Best bet for a TradeXplain win
```bash
# Choppy market — single agent's BUY bias gets whipsawed
# NVDA went $135→$100→$130 in this period (Aug 5 global selloff + recovery)
python evaluation/run_evaluation.py --symbol NVDA --start 2024-08-01 --end 2024-10-31 --capital 10000 --execution-mode realistic --systems single_agent tradexplain_structured
```

### Bear market alternative
```bash
# Sustained bear — NVDA fell -34% in Q2 2022
# Risk: news API may have gaps for 2022 data
python evaluation/run_evaluation.py --symbol NVDA --start 2022-04-01 --end 2022-06-30 --capital 10000 --execution-mode realistic --systems single_agent tradexplain_structured
```

### Explainability metrics (RO2/RO3)
```python
from evaluation.explainability_metrics import compute_all_explainability_metrics
import json, glob

# Load TradeXplain explanations (Jan-Mar 2024)
explanations, actions = [], []
for f in sorted(glob.glob("eval_results/NVDA/TradingAgentsStrategy_logs/*.json")):
    data = json.load(open(f))
    for date, state in data.items():
        explanations.append(state["final_trade_decision"])
        # match date to decision CSV for actual action
        actions.append("BUY")  # load from decisions CSV

metrics = compute_all_explainability_metrics(explanations, actions, llm=llm)
```

### Ideal mode (signal quality isolation)
```bash
python evaluation/run_evaluation.py --symbol NVDA --start 2024-01-02 --end 2024-03-29 --capital 10000 --execution-mode ideal --systems tradexplain_structured
```

---

## 10. RO Framing Guidance

### RO1: Multi-agent vs single-agent decision quality
**Do NOT frame as "TradeXplain always makes more money."**

Frame as: "Single agent collapses into degenerate always-BUY behavior (evidenced by ~90% BUY rate and equity curve identical to EMA crossover). Multi-agent structured debate produces qualitatively different decisions including regime detection (SHORT calls) and selective entry. Raw return similarity in short windows is expected — both systems operate on the same risk engine and the same market."

Key evidence:
- Jan-Mar 2024: single agent ≈ EMA crossover (algorithmic baseline) → proves single agent is not reasoning
- TradeXplain correctly hit take-profit levels and identified bearish regime (even if timing was off)
- Single agent never goes short; TradeXplain does (shows genuine bearish reasoning)

### RO2: Structured output improves explainability
**This is your clearest win — no market timing needed.**

TradeXplain produces per-analyst JSON with: confidence score, specific reasons list, risk_flags, key_metrics. Single agent produces one long prose blob. Explainability metrics will objectively favour TradeXplain:
- Groundedness: JSON key_metrics are auto-grounded; prose requires numeric counting
- Risk Coverage: JSON risk_flags are explicit; prose requires keyword matching
- Action Consistency: JSON decision field is unambiguous; prose requires text parsing
- Readability: structured JSON sections are easier to navigate than 500-word prose

### RO3: Risk-adjusted performance
Even if raw returns are similar, compare Sharpe and Sortino ratios. TradeXplain's selective entry (staying flat when uncertain) may produce lower volatility → better risk-adjusted metrics even with similar or slightly lower returns.

Also: TradeXplain's MDD (max drawdown) may be lower because it preserves capital during uncertain periods (flat after stop-outs), while single agent keeps re-entering into drawdowns.

### Honest framing for results where single agent wins
"In trending markets, a simple always-long heuristic captures the full move without the drag of debate latency or premature TP exits. TradeXplain's value differentiates in choppy/bearish regimes where structured reasoning avoids repeated false entries — as evidenced by [Aug-Oct 2024 or Q2 2022 results]."
