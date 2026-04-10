"""Ensemble Disagreement Score — Gap 6C.

Measures how much the Layer 1 swarm agents disagree with each other.
  0.0 = perfect consensus (all agents agree)
  1.0 = perfect disagreement (perfectly split)

Formula:
  disagreement = 1 - |sum(w_i * s_i)| / sum(w_i)
  where s_i = signal_score ∈ {-1, 0, +1} and w_i = confidence/100

Integration points:
  - Computed inside run_swarm_node() after consensus, added to state
  - L3 debate_chamber.py: skip debate if disagreement > 0.7; force DA if < 0.2
  - L4 trader_agent.py: kelly_size *= (1 - 0.5 * disagreement)  (already done)

ApexState field: ensemble_disagreement_score: float
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_SIG_SCORE = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}


def compute_disagreement(reports: dict[str, dict]) -> float:
    """
    Compute ensemble disagreement score from swarm agent reports.

    Parameters
    ----------
    reports : dict
        {agent_key: {"signal": str, "confidence": int, ...}}

    Returns
    -------
    float in [0, 1]
        0 = full consensus, 1 = perfectly split.
    """
    weighted_sum = 0.0
    total_weight = 0.0

    for agent_key, report in reports.items():
        if not isinstance(report, dict):
            continue
        signal = report.get("signal", "neutral")
        confidence = report.get("confidence", 0) / 100.0
        score = _SIG_SCORE.get(signal, 0.0)
        weighted_sum += score * confidence
        total_weight += confidence

    if total_weight < 1e-9:
        return 0.5  # no data → uncertain

    normalised_consensus = abs(weighted_sum) / total_weight   # 0 = split, 1 = unanimous
    disagreement = 1.0 - normalised_consensus
    return round(disagreement, 4)


def classify_disagreement(score: float) -> str:
    """Classify disagreement score into human-readable category."""
    if score < 0.20:
        return "consensus"         # strong agreement → groupthink risk
    elif score < 0.50:
        return "moderate"
    elif score < 0.70:
        return "mixed"
    else:
        return "divergent"         # skip debate → return uncertain


def should_force_devil_advocate(score: float) -> bool:
    """True when consensus is so strong that groupthink is likely."""
    return score < 0.20


def should_skip_debate(score: float) -> bool:
    """True when disagreement is so high that debate would be inconclusive."""
    return score >= 0.70
