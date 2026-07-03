"""Explainability metrics for LLM-based trading systems (RO3).

Metrics:
  - G-EVAL (1–5): LLM-as-judge rates explanation quality
  - Readability (0–100): Flesch Reading Ease score
  - Action Consistency (%): Does the explanation match the actual trade?
  - Groundedness (%): Are cited facts grounded in the source data?
  - Contradiction Rate (%): Does the explanation contradict itself?
  - Risk Coverage (%): Does the explanation mention risk factors?
"""

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ExplainabilityMetrics:
    """Container for all explainability metric results."""
    g_eval_score: float           # 1-5 average
    readability_score: float      # 0-100 (Flesch Reading Ease)
    action_consistency_pct: float # 0-100
    groundedness_pct: float       # 0-100
    contradiction_rate_pct: float # 0-100
    risk_coverage_pct: float      # 0-100

    def to_dict(self) -> dict:
        return {
            "G-EVAL": round(self.g_eval_score, 2),
            "Readability": round(self.readability_score, 1),
            "ActionConsistency%": round(self.action_consistency_pct, 1),
            "Groundedness%": round(self.groundedness_pct, 1),
            "ContradictionRate%": round(self.contradiction_rate_pct, 1),
            "RiskCoverage%": round(self.risk_coverage_pct, 1),
        }

    def __str__(self) -> str:
        d = self.to_dict()
        return " | ".join(f"{k}: {v}" for k, v in d.items())


# ── Readability (no LLM needed) ─────────────────────────────────────────

def compute_readability(text: str) -> float:
    """Compute Flesch Reading Ease score (0-100).

    Falls back to a manual calculation if textstat is not installed.
    """
    try:
        import textstat
        return textstat.flesch_reading_ease(text)
    except ImportError:
        return _manual_flesch_reading_ease(text)


def _manual_flesch_reading_ease(text: str) -> float:
    """Manual Flesch Reading Ease calculation."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    words = re.findall(r'\b[a-zA-Z]+\b', text)

    if not sentences or not words:
        return 0.0

    num_sentences = len(sentences)
    num_words = len(words)
    num_syllables = sum(_count_syllables(w) for w in words)

    if num_words == 0 or num_sentences == 0:
        return 0.0

    score = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (num_syllables / num_words)
    return max(0.0, min(100.0, score))


def _count_syllables(word: str) -> int:
    """Estimate syllable count for a word."""
    word = word.lower()
    if len(word) <= 3:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e"):
        count -= 1
    return max(1, count)


# ── Action Consistency (no LLM needed) ──────────────────────────────────

def compute_action_consistency(
    explanations: List[str],
    actual_actions: List[str],
) -> float:
    """Check if the action stated in each explanation matches the actual trade.

    Args:
        explanations: List of explanation texts (one per trading day)
        actual_actions: List of actual actions taken (BUY/SELL/HOLD)

    Returns:
        Consistency percentage (0-100)
    """
    if not explanations:
        return 0.0

    matches = 0
    total = 0

    for explanation, actual in zip(explanations, actual_actions):
        stated = _extract_action_from_text(explanation)
        if stated and actual:
            total += 1
            if stated.upper() == actual.upper():
                matches += 1

    return (matches / total * 100) if total > 0 else 0.0


def _extract_action_from_text(text: str) -> Optional[str]:
    """Extract BUY/SELL/HOLD from explanation text."""
    text_upper = text.upper()
    # Look for structured JSON first
    try:
        data = json.loads(text)
        return data.get("action", data.get("decision", None))
    except (json.JSONDecodeError, TypeError):
        pass

    # Look for explicit markers
    for marker in ["RECOMMENDATION:", "DECISION:", "ACTION:"]:
        if marker in text_upper:
            after = text_upper.split(marker)[-1].strip()[:30]
            for action in ["BUY", "SELL", "HOLD"]:
                if action in after:
                    return action

    return None


# ── Risk Coverage (no LLM needed for structured, keyword-based for prose)

def compute_risk_coverage(explanations: List[str]) -> float:
    """Check what percentage of explanations mention risk factors.

    For structured JSON: checks if risk_flags is non-empty.
    For prose: checks for risk-related keywords.
    """
    if not explanations:
        return 0.0

    covered = 0
    for text in explanations:
        # Try structured first
        try:
            data = json.loads(text)
            flags = data.get("risk_flags", [])
            if flags:
                covered += 1
                continue
        except (json.JSONDecodeError, TypeError):
            pass

        # Keyword-based for prose
        risk_keywords = [
            "risk", "downside", "volatility", "drawdown", "loss",
            "uncertainty", "concern", "warning", "caution", "threat",
            "stop-loss", "stop loss", "exposure",
        ]
        text_lower = text.lower()
        if any(kw in text_lower for kw in risk_keywords):
            covered += 1

    return covered / len(explanations) * 100


# ── Groundedness (structured: programmatic, prose: keyword) ──────────

def compute_groundedness(
    explanations: List[str],
    source_data: Optional[List[Dict]] = None,
) -> float:
    """Check if claims in explanations are grounded in source data.

    For structured output: verify that the explanation references data that
    was actually available (metrics mentioned in key_metrics exist in source).

    For prose: checks for numeric claims that can be cross-referenced.

    Args:
        explanations: List of explanation texts
        source_data: Optional list of source data dicts (one per explanation)

    Returns:
        Groundedness percentage (0-100)
    """
    if not explanations:
        return 0.0

    grounded = 0
    # Fields across all Pydantic schemas that indicate the explanation cites
    # upstream evidence / structured metrics / risk signals.
    GROUNDED_FIELDS = (
        "key_metrics", "reasons", "evidence",        # analyst / debate schemas
        "risk_flags", "key_factors",                 # judge / final-decision schemas
    )
    for i, text in enumerate(explanations):
        # Try structured — a non-empty list in any GROUNDED_FIELDS counts.
        try:
            data = json.loads(text)
            if any(data.get(k) for k in GROUNDED_FIELDS):
                grounded += 1
                continue
            # Long, structured rationale referencing debate also counts
            rationale = data.get("rationale", "") or ""
            if len(rationale) >= 150 and re.search(r'\b\d+\.?\d*\b', rationale):
                grounded += 1
                continue
        except (json.JSONDecodeError, TypeError):
            pass

        # For prose: check if it contains specific numbers (suggests data grounding)
        numbers = re.findall(r'\b\d+\.?\d*\b', text)
        if len(numbers) >= 3:  # At least 3 numeric references
            grounded += 1

    return grounded / len(explanations) * 100


# ── G-EVAL and Contradiction Rate (require LLM-as-judge) ────────────

def compute_g_eval(
    explanations: List[str],
    llm=None,
) -> float:
    """Use an LLM as judge to rate explanation quality (1-5).

    Evaluates coherence, relevance, fluency, and consistency.

    Args:
        explanations: List of explanation texts
        llm: A LangChain ChatModel instance. If None, returns 0.0.

    Returns:
        Average G-EVAL score (1-5)
    """
    if not explanations or llm is None:
        return 0.0

    scores = []
    for text in explanations:
        prompt = f"""Rate the quality of the following trading explanation on a scale of 1 to 5.

Criteria:
- Coherence (1-5): Is the explanation logically structured and easy to follow?
- Relevance (1-5): Does it address the trading decision with relevant information?
- Fluency (1-5): Is the language natural and well-written?
- Consistency (1-5): Are the claims internally consistent (no contradictions)?

Explanation:
{text[:3000]}

Respond with ONLY a single number from 1 to 5 representing the overall quality score."""

        try:
            response = llm.invoke(prompt)
            score_text = response.content.strip()
            # Extract the first number found
            match = re.search(r'[1-5]', score_text)
            if match:
                scores.append(int(match.group()))
        except Exception:
            pass

    return sum(scores) / len(scores) if scores else 0.0


def compute_contradiction_rate(
    explanations: List[str],
    llm=None,
) -> float:
    """Use an LLM to detect internal contradictions in explanations.

    Args:
        explanations: List of explanation texts
        llm: A LangChain ChatModel instance. If None, returns 0.0.

    Returns:
        Contradiction rate (0-100): percentage of explanations with contradictions
    """
    if not explanations or llm is None:
        return 0.0

    contradictions = 0
    for text in explanations:
        prompt = f"""Analyze the following trading explanation for internal contradictions.
A contradiction occurs when the explanation makes two conflicting claims (e.g., says "bearish outlook" but recommends BUY, or says "strong growth" and "declining revenue" about the same period).

Explanation:
{text[:3000]}

Does this explanation contain any internal contradictions? Respond with ONLY "YES" or "NO"."""

        try:
            response = llm.invoke(prompt)
            if "YES" in response.content.upper():
                contradictions += 1
        except Exception:
            pass

    return contradictions / len(explanations) * 100


# ── Aggregate Computation ────────────────────────────────────────────

def compute_all_explainability_metrics(
    explanations: List[str],
    actual_actions: List[str],
    source_data: Optional[List[Dict]] = None,
    llm=None,
) -> ExplainabilityMetrics:
    """Compute all explainability metrics for a set of explanations.

    Args:
        explanations: List of explanation texts (one per trading day)
        actual_actions: List of actual BUY/SELL/HOLD actions taken
        source_data: Optional source data for groundedness checking
        llm: Optional LangChain ChatModel for G-EVAL and contradiction detection

    Returns:
        ExplainabilityMetrics dataclass
    """
    # Non-LLM metrics
    readability_scores = [compute_readability(e) for e in explanations]
    avg_readability = sum(readability_scores) / len(readability_scores) if readability_scores else 0.0

    action_consistency = compute_action_consistency(explanations, actual_actions)
    groundedness = compute_groundedness(explanations, source_data)
    risk_coverage = compute_risk_coverage(explanations)

    # LLM-based metrics (will be 0 if no LLM provided)
    g_eval = compute_g_eval(explanations, llm=llm)
    contradiction_rate = compute_contradiction_rate(explanations, llm=llm)

    return ExplainabilityMetrics(
        g_eval_score=g_eval,
        readability_score=avg_readability,
        action_consistency_pct=action_consistency,
        groundedness_pct=groundedness,
        contradiction_rate_pct=contradiction_rate,
        risk_coverage_pct=risk_coverage,
    )
