import time
import json

from tradingagents.agents.utils.schemas import FinalDecision


def create_risk_manager(llm, memory, config=None):
    config = config or {}
    structured = config.get("structured_output", False)

    def risk_manager_node(state) -> dict:

        company_name = state["company_of_interest"]

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        market_research_report = state["market_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]
        sentiment_report = state["sentiment_report"]
        trader_plan = state.get("trader_investment_plan") or state["investment_plan"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are the Risk Manager. Your role is to REFINE the Trader's proposed action, not to replace it. The Trader has already synthesised the bull/bear debate and market analysis into a decision; your job is position-sizing and risk control, not re-deciding direction.

**Trader's proposal (authoritative unless vetoed):**
{trader_plan}

**DEFAULT RULE**: Your `action` MUST equal the Trader's action (BUY / SELL / HOLD). Express caution through `position_size_suggestion` and `risk_flags` — do NOT downgrade BUY/SELL to HOLD unless at least one explicit veto condition below is met.

**Veto conditions** (only then may you override a BUY/SELL to HOLD):
  (V1) The risk debate surfaces a concrete, time-critical threat (e.g. imminent earnings miss, active regulatory action, confirmed supply-chain shock) that the Trader did not price in.
  (V2) Two or more risk analysts cite the SAME specific downside risk with high conviction, AND the Trader's confidence is below 50.
  (V3) The Trader's stated entry/exit levels are internally inconsistent or missing.

If none of V1–V3 applies, you must pass through the Trader's action. "Markets are uncertain", "overbought conditions", "macro volatility", or generic caution are NOT sufficient to veto — those are reasons to reduce position size, not to HOLD.

**Position sizing guidance** (apply instead of vetoing when risk is elevated but not critical):
  - Strong conviction + low risk → "Full position"
  - Moderate conviction or moderate risk → "Half position"
  - Low conviction or elevated risk → "Small position"
  - Only use "No position" / HOLD when a veto condition fires.

**Output fields:**
  - `action`: BUY / SELL / HOLD — equals Trader's action unless a veto fires.
  - `confidence`: your confidence in the final decision (0–100).
  - `rationale`: if passing through, briefly state which sizing tier and why. If vetoing, name the specific veto condition (V1/V2/V3) and cite the concrete risk.
  - `risk_flags`: list the top risk factors from the debate (these do NOT by themselves veto the trade).
  - `position_size_suggestion`: one of "Full position", "Half position", "Small position", "No position".

**Risk analysts' debate history:**
{history}

**Past reflections (context only — do not let generic caution override the Trader):**
{past_memory_str}
"""

        if structured:
            structured_llm = llm.with_structured_output(FinalDecision)
            response = structured_llm.invoke(prompt)

            # ── Deterministic pass-through safety net ──────────────────────
            # If the LLM still downgrades BUY/SELL → HOLD without explicitly
            # citing a veto condition (V1/V2/V3), restore the Trader's action.
            trader_action = ""
            try:
                trader_action = (
                    json.loads(trader_plan).get("action", "").upper()
                    if isinstance(trader_plan, str)
                    else ""
                )
            except (json.JSONDecodeError, AttributeError, TypeError):
                pass

            if (
                response.action.value == "HOLD"
                and trader_action in ("BUY", "SELL")
                and not any(v in (response.rationale or "") for v in ("V1", "V2", "V3"))
            ):
                from tradingagents.agents.utils.schemas import ActionView
                response.action = ActionView(trader_action)
                response.rationale = (
                    f"[Pass-through enforced: no explicit veto V1/V2/V3 cited] "
                    f"Trader proposed {trader_action}; risk is acknowledged via "
                    f"position_size_suggestion='{response.position_size_suggestion}' "
                    f"and risk_flags. Original risk-manager rationale: {response.rationale}"
                )

            decision_text = response.model_dump_json()
        else:
            response = llm.invoke(prompt)
            decision_text = response.content

        new_risk_debate_state = {
            "judge_decision": decision_text,
            "history": risk_debate_state["history"],
            "risky_history": risk_debate_state["risky_history"],
            "safe_history": risk_debate_state["safe_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_risky_response": risk_debate_state["current_risky_response"],
            "current_safe_response": risk_debate_state["current_safe_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": decision_text,
        }

    return risk_manager_node
