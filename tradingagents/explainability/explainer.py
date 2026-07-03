"""Explainability Module for TradeXplain (RO2).

Transforms internal reasoning logs into user-facing explanations in two modes:
  - Normal: concise, accessible summary for general audiences
  - Expert: detailed breakdown covering signals, debate arguments, and risk rationale
"""

import json
from typing import Dict, Optional


class ExplainabilityModule:
    """Generates human-readable explanations from TradeXplain state logs."""

    def __init__(self, log_states_dict: Dict[str, Dict] = None):
        """
        Args:
            log_states_dict: Mapping of trade_date -> full state dict
                             (as produced by TradingAgentsGraph._log_state)
        """
        self.log_states_dict = log_states_dict or {}

    def load_from_json(self, filepath: str):
        """Load state logs from a JSON file."""
        with open(filepath, "r") as f:
            self.log_states_dict = json.load(f)

    def explain(self, trade_date: str, mode: str = "normal") -> str:
        """Generate an explanation for a specific trading date.

        Args:
            trade_date: Date string (YYYY-MM-DD)
            mode: "normal" or "expert"

        Returns:
            Formatted explanation string
        """
        state = self.log_states_dict.get(str(trade_date))
        if state is None:
            return f"No trading data found for {trade_date}."

        if mode == "normal":
            return self._explain_normal(state)
        elif mode == "expert":
            return self._explain_expert(state)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'normal' or 'expert'.")

    # ── Normal Mode ──────────────────────────────────────────────────────

    def _explain_normal(self, state: Dict) -> str:
        """Concise, accessible summary for general audiences."""
        ticker = state.get("company_of_interest", "Unknown")
        date = state.get("trade_date", "Unknown")
        final_decision = state.get("final_trade_decision", "")

        # Try to parse structured output
        decision_data = self._try_parse_json(final_decision)

        if decision_data:
            action = decision_data.get("action", "UNKNOWN")
            confidence = decision_data.get("confidence", "N/A")
            rationale = decision_data.get("rationale", "No rationale provided.")
            risk_flags = decision_data.get("risk_flags", [])

            lines = [
                f"## Trading Decision for {ticker} on {date}",
                "",
                f"**Recommendation: {action}** (Confidence: {confidence}%)",
                "",
                f"**Why:** {rationale}",
            ]
            if risk_flags:
                lines.append("")
                lines.append(f"**Risks to watch:** {', '.join(risk_flags)}")
        else:
            # Unstructured output — extract key info from prose
            action = self._extract_action(final_decision)
            lines = [
                f"## Trading Decision for {ticker} on {date}",
                "",
                f"**Recommendation: {action}**",
                "",
                "**Summary:** " + self._truncate(final_decision, 500),
            ]

        # Add investment plan summary
        inv_plan = state.get("investment_plan", "")
        if inv_plan:
            plan_data = self._try_parse_json(inv_plan)
            if plan_data:
                lines.append("")
                lines.append(f"**Investment Judge Decision:** {plan_data.get('decision', 'N/A')} "
                             f"(Confidence: {plan_data.get('confidence', 'N/A')}%)")
            else:
                lines.append("")
                lines.append(f"**Investment Plan:** {self._truncate(inv_plan, 300)}")

        return "\n".join(lines)

    # ── Expert Mode ──────────────────────────────────────────────────────

    def _explain_expert(self, state: Dict) -> str:
        """Detailed breakdown for expert audiences."""
        ticker = state.get("company_of_interest", "Unknown")
        date = state.get("trade_date", "Unknown")

        sections = [
            f"# TradeXplain Expert Report — {ticker} ({date})",
            "",
        ]

        # 1. Analyst Reports
        sections.append("## 1. Analyst Reports")
        sections.append("")
        for report_key, label in [
            ("market_report", "Market / Technical Analysis"),
            ("sentiment_report", "Sentiment / Social Media Analysis"),
            ("news_report", "News / Macro Analysis"),
            ("fundamentals_report", "Fundamentals Analysis"),
        ]:
            report = state.get(report_key, "")
            sections.append(f"### {label}")
            sections.append("")
            if report:
                report_data = self._try_parse_json(report)
                if report_data:
                    sections.append(self._format_analyst_report(report_data))
                else:
                    sections.append(self._truncate(report, 1000))
            else:
                sections.append("*No data available*")
            sections.append("")

        # 2. Investment Debate
        inv_debate = state.get("investment_debate_state", {})
        sections.append("## 2. Investment Debate (Bull vs Bear)")
        sections.append("")

        bull_history = inv_debate.get("bull_history", "")
        bear_history = inv_debate.get("bear_history", "")

        if bull_history:
            sections.append("### Bull Arguments")
            sections.append(self._format_debate_entries(bull_history, "Bull"))
            sections.append("")

        if bear_history:
            sections.append("### Bear Arguments")
            sections.append(self._format_debate_entries(bear_history, "Bear"))
            sections.append("")

        judge_decision = inv_debate.get("judge_decision", "")
        if judge_decision:
            sections.append("### Research Manager Decision")
            judge_data = self._try_parse_json(judge_decision)
            if judge_data:
                sections.append(self._format_judge_decision(judge_data))
            else:
                sections.append(self._truncate(judge_decision, 800))
            sections.append("")

        # 3. Trader Plan
        trader_plan = state.get("trader_investment_decision",
                                state.get("trader_investment_plan", ""))
        if trader_plan:
            sections.append("## 3. Trader Plan")
            sections.append("")
            plan_data = self._try_parse_json(trader_plan)
            if plan_data:
                sections.append(self._format_trader_plan(plan_data))
            else:
                sections.append(self._truncate(trader_plan, 800))
            sections.append("")

        # 4. Risk Debate
        risk_debate = state.get("risk_debate_state", {})
        sections.append("## 4. Risk Management Debate")
        sections.append("")

        for key, label in [
            ("risky_history", "Aggressive Analyst"),
            ("safe_history", "Conservative Analyst"),
            ("neutral_history", "Neutral Analyst"),
        ]:
            history = risk_debate.get(key, "")
            if history:
                sections.append(f"### {label}")
                sections.append(self._format_debate_entries(history, label.split()[0]))
                sections.append("")

        risk_judge = risk_debate.get("judge_decision", "")
        if risk_judge:
            sections.append("### Risk Manager Final Decision")
            risk_data = self._try_parse_json(risk_judge)
            if risk_data:
                sections.append(self._format_final_decision(risk_data))
            else:
                sections.append(self._truncate(risk_judge, 800))
            sections.append("")

        # 5. Final Decision
        final = state.get("final_trade_decision", "")
        sections.append("## 5. Final Trade Decision")
        sections.append("")
        final_data = self._try_parse_json(final)
        if final_data:
            sections.append(self._format_final_decision(final_data))
        else:
            sections.append(self._truncate(final, 1000))

        return "\n".join(sections)

    # ── Formatting Helpers ───────────────────────────────────────────────

    def _format_analyst_report(self, data: Dict) -> str:
        """Format a structured AnalystReport."""
        lines = []
        lines.append(f"- **View:** {data.get('view', 'N/A')} "
                      f"(Confidence: {data.get('confidence', 'N/A')}%)")
        reasons = data.get("reasons", [])
        if reasons:
            lines.append("- **Reasons:**")
            for r in reasons:
                lines.append(f"  - {r}")
        risk_flags = data.get("risk_flags", [])
        if risk_flags:
            lines.append("- **Risk Flags:**")
            for rf in risk_flags:
                lines.append(f"  - {rf}")
        metrics = data.get("key_metrics", {})
        if metrics:
            lines.append("- **Key Metrics:**")
            for k, v in metrics.items():
                lines.append(f"  - {k}: {v}")
        summary = data.get("summary", "")
        if summary:
            lines.append(f"- **Summary:** {summary}")
        return "\n".join(lines)

    def _format_judge_decision(self, data: Dict) -> str:
        """Format a structured JudgeDecision."""
        lines = [
            f"- **Decision:** {data.get('decision', 'N/A')} "
            f"(Confidence: {data.get('confidence', 'N/A')}%)",
            f"- **Rationale:** {data.get('rationale', 'N/A')}",
        ]
        factors = data.get("key_factors", [])
        if factors:
            lines.append("- **Key Factors:**")
            for f in factors:
                lines.append(f"  - {f}")
        dissent = data.get("dissenting_view", "")
        if dissent:
            lines.append(f"- **Dissenting View:** {dissent}")
        return "\n".join(lines)

    def _format_trader_plan(self, data: Dict) -> str:
        """Format a structured TraderPlan."""
        lines = [
            f"- **Action:** {data.get('action', 'N/A')} "
            f"(Confidence: {data.get('confidence', 'N/A')}%)",
            f"- **Rationale:** {data.get('rationale', 'N/A')}",
            f"- **Entry Conditions:** {data.get('entry_conditions', 'N/A')}",
            f"- **Exit Conditions:** {data.get('exit_conditions', 'N/A')}",
        ]
        return "\n".join(lines)

    def _format_final_decision(self, data: Dict) -> str:
        """Format a structured FinalDecision."""
        lines = [
            f"- **Action:** {data.get('action', 'N/A')} "
            f"(Confidence: {data.get('confidence', 'N/A')}%)",
            f"- **Rationale:** {data.get('rationale', 'N/A')}",
        ]
        risk_flags = data.get("risk_flags", [])
        if risk_flags:
            lines.append("- **Risk Flags:**")
            for rf in risk_flags:
                lines.append(f"  - {rf}")
        pos_size = data.get("position_size_suggestion", "")
        if pos_size:
            lines.append(f"- **Position Size:** {pos_size}")
        return "\n".join(lines)

    def _format_debate_entries(self, history: str, prefix: str) -> str:
        """Format debate history, attempting to parse structured entries."""
        # Try to extract JSON objects from the history
        lines = []
        entries = history.strip().split(f"\n{prefix}")
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            # Try parsing as JSON (after removing the "Bull Analyst: " prefix etc.)
            json_start = entry.find("{")
            if json_start != -1:
                try:
                    data = json.loads(entry[json_start:])
                    confidence = data.get("confidence", "N/A")
                    points = data.get("key_points", data.get("key_risks", []))
                    summary = data.get("summary", "")
                    lines.append(f"- **Confidence:** {confidence}%")
                    if points:
                        for p in points[:5]:
                            lines.append(f"  - {p}")
                    if summary:
                        lines.append(f"  - *{summary}*")
                    continue
                except json.JSONDecodeError:
                    pass
            # Fallback: show truncated prose
            lines.append(f"- {self._truncate(entry, 400)}")
        return "\n".join(lines) if lines else "*No arguments recorded*"

    # ── Utilities ────────────────────────────────────────────────────────

    @staticmethod
    def _try_parse_json(text: str) -> Optional[Dict]:
        """Try to parse text as JSON. Returns dict on success, None on failure."""
        if not text:
            return None
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None

    @staticmethod
    def _extract_action(text: str) -> str:
        """Extract BUY/SELL/HOLD from prose text."""
        text_upper = text.upper()
        for marker in ["FINAL DECISION:", "FINAL TRANSACTION PROPOSAL:", "RECOMMENDATION:"]:
            if marker in text_upper:
                after = text_upper.split(marker)[-1].strip()
                for action in ["BUY", "SELL", "HOLD"]:
                    if action in after[:30]:
                        return action
        for action in ["BUY", "SELL", "HOLD"]:
            if action in text_upper:
                return action
        return "UNKNOWN"

    @staticmethod
    def _truncate(text: str, max_len: int) -> str:
        """Truncate text to max_len characters."""
        if len(text) <= max_len:
            return text
        return text[:max_len].rstrip() + "..."
