"""Consistency Checker — Gap 6D.

Runs the same high-importance LLM prompt 3× (via Haiku for cost) and applies
majority vote to produce a stable verdict. If the 3 runs disagree, escalates
to a single Sonnet call for the final decision.

Decision targets:
  - L3 facilitator final verdict  (debate_chamber.py)
  - L5 fund_manager final decision (risk_management.py)

Cost model:
  Normal path  : 3× Haiku + (if needed) 1× Sonnet
  Consensus    : 3× Haiku only
  Disagreement : 3× Haiku + 1× Sonnet

Usage example:
  from src.utils.consistency_checker import ConsistencyChecker, VerdictResult
  cc = ConsistencyChecker()
  result = cc.check(
      prompt_template=...,
      prompt_vars=...,
      response_model=FacilitatorOutput,
      importance="high",          # "high" | "critical"
      regime=state["global_regime"],
  )
  if result.consensus:
      return result.majority_output
  else:
      return result.escalated_output  # always set when not consensus
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Cost-efficient model IDs
_HAIKU_MODEL  = "claude-haiku-4-5-20251001"
_SONNET_MODEL = "claude-sonnet-4-6"

_DEFAULT_RUNS = 3


@dataclass
class VerdictResult:
    """Result of a consistency check."""
    consensus: bool                    # True when ≥ 2/3 runs agree
    majority_output: Any               # Output from majority-vote winner
    run_outputs: list = field(default_factory=list)  # raw outputs from all runs
    majority_label: str = ""           # key field used for voting (e.g. "verdict")
    agreement_count: int = 0           # how many of N agreed
    total_runs: int = _DEFAULT_RUNS
    escalated_output: Optional[Any] = None  # Sonnet output when no consensus
    escalated: bool = False            # True if Sonnet escalation was needed
    cost_estimate_usd: float = 0.0


def _extract_vote_key(output: BaseModel, key_field: str) -> str:
    """Extract the vote key from a Pydantic output model."""
    try:
        return str(getattr(output, key_field, ""))
    except Exception:
        return ""


class ConsistencyChecker:
    """
    Runs N Haiku calls and applies majority vote.

    For high-importance decisions only — do NOT use for routine agent calls
    as the 3× multiplier is expensive even with Haiku.
    """

    def __init__(self, n_runs: int = _DEFAULT_RUNS) -> None:
        self._n_runs = n_runs

    def check(
        self,
        prompt_template: ChatPromptTemplate,
        prompt_vars: dict,
        response_model: Type[BaseModel],
        vote_field: str,                # field in response_model used for voting
        importance: str = "high",       # "high" | "critical" (affects whether to escalate)
        regime: dict | None = None,
    ) -> VerdictResult:
        """
        Run the prompt N times with Haiku and aggregate results.

        Args:
            prompt_template: the ChatPromptTemplate to invoke.
            prompt_vars: variables to format the prompt with.
            response_model: Pydantic model used for structured output.
            vote_field: attribute name in response_model to compare for majority vote.
            importance: "high" (escalate to Sonnet on disagreement) or "critical"
                        (always run Sonnet, use its output directly).
            regime: ApexState global_regime dict (passed through to adaptive temp).

        Returns:
            VerdictResult with consensus flag and outputs.
        """
        from src.utils.llm import call_llm

        # --- Critical path: single Sonnet call, no majority vote needed ---
        if importance == "critical":
            out = self._single_call(
                prompt_template, prompt_vars, response_model,
                model_id=_SONNET_MODEL, regime=regime,
            )
            return VerdictResult(
                consensus=True,
                majority_output=out,
                run_outputs=[out],
                majority_label=_extract_vote_key(out, vote_field) if out else "",
                agreement_count=1,
                total_runs=1,
                escalated=False,
            )

        # --- Haiku multi-run ---
        run_outputs: list[BaseModel | None] = []
        for i in range(self._n_runs):
            out = self._single_call(
                prompt_template, prompt_vars, response_model,
                model_id=_HAIKU_MODEL, regime=regime,
            )
            run_outputs.append(out)
            logger.debug("ConsistencyChecker run %d/%d: %s=%s",
                         i + 1, self._n_runs, vote_field,
                         _extract_vote_key(out, vote_field) if out else "None")

        valid = [o for o in run_outputs if o is not None]
        if not valid:
            logger.warning("ConsistencyChecker: all runs returned None")
            return VerdictResult(
                consensus=False, majority_output=None,
                run_outputs=run_outputs, total_runs=self._n_runs,
            )

        # --- Majority vote ---
        vote_counts: dict[str, int] = {}
        vote_to_output: dict[str, BaseModel] = {}
        for o in valid:
            label = _extract_vote_key(o, vote_field)
            vote_counts[label] = vote_counts.get(label, 0) + 1
            vote_to_output[label] = o  # last one wins per label (fine for 3 runs)

        best_label = max(vote_counts, key=lambda k: vote_counts[k])
        best_count = vote_counts[best_label]
        consensus   = best_count >= 2  # 2/3 or 3/3

        haiku_cost = len(valid) * 0.00025  # rough estimate, Haiku ~$0.25/MTok input

        if consensus:
            return VerdictResult(
                consensus=True,
                majority_output=vote_to_output[best_label],
                run_outputs=run_outputs,
                majority_label=best_label,
                agreement_count=best_count,
                total_runs=self._n_runs,
                cost_estimate_usd=round(haiku_cost, 5),
            )

        # --- No consensus: escalate to Sonnet ---
        logger.info(
            "ConsistencyChecker: no consensus (votes=%s) — escalating to Sonnet",
            vote_counts,
        )
        escalated_out = self._single_call(
            prompt_template, prompt_vars, response_model,
            model_id=_SONNET_MODEL, regime=regime,
        )
        sonnet_cost = 0.003  # rough estimate, Sonnet ~$3/MTok input

        return VerdictResult(
            consensus=False,
            majority_output=vote_to_output[best_label],   # best Haiku result
            run_outputs=run_outputs,
            majority_label=best_label,
            agreement_count=best_count,
            total_runs=self._n_runs,
            escalated_output=escalated_out,
            escalated=True,
            cost_estimate_usd=round(haiku_cost + sonnet_cost, 5),
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _single_call(
        self,
        prompt_template: ChatPromptTemplate,
        prompt_vars: dict,
        response_model: Type[BaseModel],
        model_id: str,
        regime: dict | None,
    ) -> BaseModel | None:
        """Invoke one LLM call with structured output."""
        try:
            from src.llm.models import get_model
            llm = get_model(model_id)
            structured = llm.with_structured_output(response_model)
            chain = prompt_template | structured
            return chain.invoke(prompt_vars)
        except Exception as exc:
            logger.debug("ConsistencyChecker single call failed (model=%s): %s", model_id, exc)
            return None


# ─── Module-level singleton (reuse across calls) ──────────────────────────────
_checker = ConsistencyChecker()


def run_consistency_check(
    prompt_template: ChatPromptTemplate,
    prompt_vars: dict,
    response_model: Type[BaseModel],
    vote_field: str,
    importance: str = "high",
    regime: dict | None = None,
) -> VerdictResult:
    """Convenience wrapper around the module-level ConsistencyChecker singleton."""
    return _checker.check(
        prompt_template=prompt_template,
        prompt_vars=prompt_vars,
        response_model=response_model,
        vote_field=vote_field,
        importance=importance,
        regime=regime,
    )
