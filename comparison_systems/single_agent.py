"""Single-Agent LLM comparison system (RO1 system a).

One LLM handles everything end-to-end: data retrieval, analysis, and
decision-making.  No role separation, no debate, no structured output format.
"""

import os
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple

from langchain_openai import ChatOpenAI

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.interface import route_to_vendor


class SingleAgentLLM:
    """A single LLM agent that handles all analysis and trading decisions."""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or DEFAULT_CONFIG
        set_config(self.config)

        if self.config["llm_provider"].lower() in ("openai", "ollama", "openrouter"):
            self.llm = ChatOpenAI(
                model=self.config["quick_think_llm"],
                base_url=self.config["backend_url"],
            )
        else:
            raise ValueError(
                f"SingleAgentLLM only supports openai/ollama/openrouter, got: {self.config['llm_provider']}"
            )

        self.ticker = None
        self.log_states_dict = {}

    def _gather_data(self, ticker: str, trade_date: str) -> Dict[str, str]:
        """Fetch all raw data that the multi-agent system would normally use."""
        dt = datetime.strptime(trade_date, "%Y-%m-%d")
        start_date = (dt - timedelta(days=30)).strftime("%Y-%m-%d")
        end_date = trade_date

        data = {}

        # Stock price data
        try:
            data["stock_data"] = route_to_vendor("get_stock_data", ticker, start_date, end_date)
        except Exception as e:
            data["stock_data"] = f"Error fetching stock data: {e}"

        # Technical indicators
        try:
            data["indicators"] = route_to_vendor(
                "get_indicators", ticker, start_date, end_date,
                "close_50_sma,close_200_sma,macd,macds,macdh,rsi,boll_ub,boll_lb,atr"
            )
        except Exception as e:
            data["indicators"] = f"Error fetching indicators: {e}"

        # News
        try:
            data["news"] = route_to_vendor("get_news", ticker, start_date, end_date)
        except Exception as e:
            data["news"] = f"Error fetching news: {e}"

        # Global news
        try:
            data["global_news"] = route_to_vendor("get_global_news", trade_date, 7, 10)
        except Exception as e:
            data["global_news"] = f"Error fetching global news: {e}"

        # Fundamentals
        try:
            data["fundamentals"] = route_to_vendor("get_fundamentals", ticker)
        except Exception as e:
            data["fundamentals"] = f"Error fetching fundamentals: {e}"

        return data

    def propagate(self, company_name: str, trade_date: str) -> Tuple[Dict, str]:
        """Run the single-agent analysis for a company on a specific date.

        Returns the same (state_dict, decision) tuple as TradingAgentsGraph.propagate().
        """
        self.ticker = company_name
        data = self._gather_data(company_name, trade_date)

        prompt = f"""You are a financial analyst and trader. Based on the following market data for {company_name} as of {trade_date}, provide your trading recommendation.

Analyze ALL the data below and make a single, clear decision: BUY, SELL, or HOLD.

=== STOCK PRICE DATA ===
{data.get('stock_data', 'Not available')}

=== TECHNICAL INDICATORS ===
{data.get('indicators', 'Not available')}

=== COMPANY NEWS ===
{data.get('news', 'Not available')}

=== GLOBAL / MACRO NEWS ===
{data.get('global_news', 'Not available')}

=== COMPANY FUNDAMENTALS ===
{data.get('fundamentals', 'Not available')}

Provide your analysis and reasoning, then end with your final decision.
You MUST conclude with exactly one of: FINAL DECISION: BUY, FINAL DECISION: SELL, or FINAL DECISION: HOLD."""

        response = self.llm.invoke(prompt)
        full_response = response.content

        # Extract decision
        decision = self._extract_decision(full_response)

        # Build state dict compatible with the multi-agent format
        state = {
            "company_of_interest": company_name,
            "trade_date": trade_date,
            "single_agent_response": full_response,
            "raw_data": data,
            "final_trade_decision": full_response,
            # Placeholder fields for compatibility
            "market_report": "",
            "sentiment_report": "",
            "news_report": "",
            "fundamentals_report": "",
            "investment_debate_state": {
                "bull_history": "",
                "bear_history": "",
                "history": "",
                "current_response": "",
                "judge_decision": "",
            },
            "investment_plan": "",
            "trader_investment_plan": "",
            "risk_debate_state": {
                "risky_history": "",
                "safe_history": "",
                "neutral_history": "",
                "history": "",
                "judge_decision": "",
            },
        }

        # Log state
        self._log_state(trade_date, state)

        return state, decision

    def _extract_decision(self, text: str) -> str:
        """Extract BUY/SELL/HOLD from the response text."""
        text_upper = text.upper()
        # Look for explicit final decision markers
        for marker in ["FINAL DECISION:", "FINAL TRANSACTION PROPOSAL:"]:
            if marker in text_upper:
                after = text_upper.split(marker)[-1].strip()
                for action in ["BUY", "SELL", "HOLD"]:
                    if action in after[:20]:
                        return action

        # Fallback: find last occurrence of BUY/SELL/HOLD
        for action in ["BUY", "SELL", "HOLD"]:
            if action in text_upper:
                return action

        return "HOLD"

    def _log_state(self, trade_date: str, state: Dict):
        """Log the state to JSON, matching TradingAgentsGraph format."""
        self.log_states_dict[str(trade_date)] = {
            "company_of_interest": state["company_of_interest"],
            "trade_date": state["trade_date"],
            "system": "single_agent_llm",
            "single_agent_response": state["single_agent_response"],
            "final_trade_decision": state["final_trade_decision"],
        }

        directory = Path(f"eval_results/{self.ticker}/SingleAgentLLM_logs/")
        directory.mkdir(parents=True, exist_ok=True)

        with open(directory / f"full_states_log_{trade_date}.json", "w") as f:
            json.dump(self.log_states_dict, f, indent=4)

    def reflect_and_remember(self, returns_losses):
        """No-op: single agent has no memory system."""
        pass

    def process_signal(self, full_signal):
        """Extract decision from signal text."""
        return self._extract_decision(full_signal)
