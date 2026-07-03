# TradingAgents/graph/signal_processing.py

import json
from langchain_openai import ChatOpenAI


class SignalProcessor:
    """Processes trading signals to extract actionable decisions."""

    def __init__(self, quick_thinking_llm: ChatOpenAI, config=None):
        """Initialize with an LLM for processing."""
        self.quick_thinking_llm = quick_thinking_llm
        self.config = config or {}
        self.structured = self.config.get("structured_output", False)

    def process_signal(self, full_signal: str) -> str:
        """
        Process a full trading signal to extract the core decision.

        Args:
            full_signal: Complete trading signal text

        Returns:
            Extracted decision (BUY, SELL, or HOLD)
        """
        # If structured output is enabled, parse the JSON directly
        if self.structured:
            try:
                decision_data = json.loads(full_signal)
                action = decision_data.get("action", "").upper()
                if action in ("BUY", "SELL", "HOLD"):
                    return action
            except (json.JSONDecodeError, AttributeError):
                pass  # Fall through to LLM extraction

        # Fallback: use LLM to extract decision from prose
        messages = [
            (
                "system",
                "You are an efficient assistant designed to analyze paragraphs or financial reports provided by a group of analysts. Your task is to extract the investment decision: SELL, BUY, or HOLD. Provide only the extracted decision (SELL, BUY, or HOLD) as your output, without adding any additional text or information.",
            ),
            ("human", full_signal),
        ]

        return self.quick_thinking_llm.invoke(messages).content
