"""Pydantic schemas for structured agent output.

When config["structured_output"] is True, every agent emits one of these
schemas instead of free-form prose.  This is the core differentiator between
the *Naive Multi-Agent* (unstructured) and *TradeXplain Structured* variants.
"""

from __future__ import annotations
from typing import List, Dict, Optional
from enum import Enum
from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────

class ActionView(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class DebatePosition(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"


class RiskStance(str, Enum):
    AGGRESSIVE = "AGGRESSIVE"
    CONSERVATIVE = "CONSERVATIVE"
    NEUTRAL = "NEUTRAL"


# ── Analyst Reports ──────────────────────────────────────────────────────────

class AnalystReport(BaseModel):
    """Structured output for all four analyst agents."""
    view: ActionView = Field(description="Overall directional view: BUY, SELL, or HOLD")
    confidence: int = Field(ge=0, le=100, description="Confidence in the view (0-100)")
    reasons: List[str] = Field(description="Key reasons supporting the view")
    risk_flags: List[str] = Field(description="Identified risk factors or concerns")
    key_metrics: List[str] = Field(
        description="Important metrics observed, e.g. ['RSI: 72', 'MACD: bullish crossover']",
    )
    summary: str = Field(description="Concise narrative summary of the analysis")


# ── Debate Arguments ─────────────────────────────────────────────────────────

class DebateArgument(BaseModel):
    """Structured output for Bull and Bear researchers."""
    position: DebatePosition = Field(description="BULLISH or BEARISH stance")
    confidence: int = Field(ge=0, le=100, description="Confidence in position (0-100)")
    key_points: List[str] = Field(description="Main arguments supporting the position")
    counterarguments: List[str] = Field(
        description="Rebuttals to the opposing side's arguments"
    )
    evidence: List[str] = Field(
        description="Specific data points or facts cited as evidence"
    )
    summary: str = Field(description="Concise narrative summary of the argument")


# ── Judge / Manager Decisions ────────────────────────────────────────────────

class JudgeDecision(BaseModel):
    """Structured output for the Research Manager (investment judge)."""
    decision: ActionView = Field(description="BUY, SELL, or HOLD recommendation")
    confidence: int = Field(ge=0, le=100, description="Confidence in decision (0-100)")
    rationale: str = Field(description="Explanation of why this decision was reached")
    key_factors: List[str] = Field(
        description="Most important factors that influenced the decision"
    )
    dissenting_view: str = Field(
        description="Summary of the strongest opposing argument considered"
    )


# ── Trader Plan ──────────────────────────────────────────────────────────────

class TraderPlan(BaseModel):
    """Structured output for the Trader agent."""
    action: ActionView = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(ge=0, le=100, description="Confidence in action (0-100)")
    rationale: str = Field(description="Why this action was chosen")
    entry_conditions: str = Field(
        description="Conditions or price levels for entering the trade"
    )
    exit_conditions: str = Field(
        description="Conditions or price levels for exiting (stop-loss, take-profit)"
    )


# ── Risk Assessment ──────────────────────────────────────────────────────────

class RiskAssessment(BaseModel):
    """Structured output for Aggressive / Conservative / Neutral risk debaters."""
    stance: RiskStance = Field(description="AGGRESSIVE, CONSERVATIVE, or NEUTRAL")
    risk_level: int = Field(
        ge=1, le=10, description="Overall risk level assessment (1=very low, 10=very high)"
    )
    key_risks: List[str] = Field(description="Key risk factors identified")
    mitigations: List[str] = Field(description="Suggested risk mitigations")
    counterarguments: List[str] = Field(
        description="Rebuttals to the other risk perspectives"
    )
    summary: str = Field(description="Concise narrative summary of the risk assessment")


# ── Final Decision ───────────────────────────────────────────────────────────

class FinalDecision(BaseModel):
    """Structured output for the Risk Manager (final judge)."""
    action: ActionView = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(ge=0, le=100, description="Confidence in final decision (0-100)")
    rationale: str = Field(description="Full rationale for the final decision")
    risk_flags: List[str] = Field(description="Risk factors considered in final decision")
    position_size_suggestion: str = Field(
        description="Suggested position sizing approach (e.g., 'Full position', 'Half position', 'Small position')"
    )
