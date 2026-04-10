"""
Layer 3 — Debate Chamber

The only layer where natural language is explicitly permitted.
All other layers communicate in structured JSON; here the agents reason in prose.

Sequence (4 LLM calls + 1 facilitator = 5 total):
  Round 1  →  Bull  (claude-opus-4-6):   builds the initial case FOR the trade
  Round 1  →  Bear  (claude-opus-4-6):   challenges and identifies weaknesses
  Round 2  →  Bull  (claude-opus-4-6):   rebuts bear's points, strengthens case
  Round 2  →  Bear  (claude-opus-4-6):   final counter, highlights unresolved issues
  Verdict  →  Facilitator (claude-sonnet-4-6): synthesizes → structured JSON verdict

Verdict:
  "bullish"  — Bull case prevailed, proceed with long
  "bearish"  — Bear case prevailed, proceed with short
  "uncertain"— Too close to call; trade is BLOCKED at Layer 4

Each round is appended to state["debate_history"] so the full transcript is
persisted to the apex_signals DB table for audit and Layer 7 learning.

State writes:
  debate_history  — list accumulates round by round (operator.add reducer)
  debate_verdict  — final facilitator JSON
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_BULL_MODEL = "claude-opus-4-6"
_BEAR_MODEL = "claude-opus-4-6"
_FACILITATOR_MODEL = "claude-sonnet-4-6"
_DEVIL_ADVOCATE_MODEL = "claude-opus-4-6"

_MAX_TOKENS_AGENT = 600       # per Bull/Bear turn
_MAX_TOKENS_FACILITATOR = 800
_MAX_TOKENS_DEVIL = 600
_UNCERTAIN_CONFIDENCE_THRESHOLD = 50
_DEVIL_ADVOCATE_CONFIDENCE_THRESHOLD = 0.75   # both sides must score ≥ this to trigger


# ─── Context builder ──────────────────────────────────────────────────────────

def _build_context(state: dict) -> str:
    """
    Builds a compact structured context string from APEX state.
    Passed to every agent as the shared "briefing".
    Kept under 800 tokens to leave room for arguments.
    """
    ticker = state.get("ticker", "?")
    date = state.get("current_date", "?")
    time_et = state.get("current_time", "?")

    regime = state.get("global_regime", {})
    trend = regime.get("trend", "?")
    vol_regime = regime.get("volatility_regime", "?")
    vix = regime.get("vix")

    consensus = state.get("swarm_consensus", {})
    sw_signal = consensus.get("signal", "?")
    sw_conf = consensus.get("confidence", 0)
    sw_score = consensus.get("weighted_score", 0.0)
    b_count = consensus.get("bullish_count", 0)
    be_count = consensus.get("bearish_count", 0)

    strategy = state.get("active_strategy", "?")
    params = state.get("strategy_params", {})

    # Key swarm agent signals
    reports = state.get("swarm_reports", {})
    agent_lines = []
    for agent, rep in reports.items():
        if isinstance(rep, dict):
            sig = rep.get("signal", "?")
            conf = rep.get("confidence", 0)
            obs = rep.get("key_observations", [])
            first_obs = obs[0] if obs else ""
            agent_lines.append(f"  {agent:15s}: {sig:8s} (conf={conf:3d}) — {first_obs}")

    # Memory context (similar past trades)
    mem = state.get("memory_context", "")
    mem_block = f"\nPAST SIMILAR TRADES:\n{mem[:400]}" if mem else ""

    return f"""=== APEX DEBATE BRIEF ===
Ticker: {ticker}  |  Date: {date}  |  Time: {time_et} ET
Regime: {trend} / {vol_regime}  |  VIX: {vix:.1f if vix else 'N/A'}

SWARM CONSENSUS: {sw_signal.upper()} (confidence={sw_conf}, score={sw_score:+.3f})
  Agents bullish: {b_count}  |  bearish: {be_count}  |  neutral: {consensus.get('neutral_count', 0)}

AGENT SIGNALS:
{chr(10).join(agent_lines)}

SELECTED STRATEGY: {strategy}
  Entry:    {params.get('entry', 'N/A')}
  Stop:     {params.get('stop', 'N/A')}
  Target 1: {params.get('target1', 'N/A')}
  Target 2: {params.get('target2', 'N/A')}
  Direction: {params.get('direction', 'N/A')}
  Setup quality: {params.get('setup_quality', 'N/A')}  |  Strategy conf: {params.get('strategy_confidence', 0)}
  Rationale: {params.get('rationale', 'N/A')}
{mem_block}
========================"""


# ─── Agent prompts ────────────────────────────────────────────────────────────

def _bull_prompt(context: str, history: list, round_num: int) -> str:
    prior = _format_history(history)
    rebuttal_instruction = (
        "\nDirectly address the Bear's specific counter-arguments from Round 1. "
        "Concede only what is truly a weakness; rebut the rest with evidence."
        if round_num == 2 else ""
    )
    return f"""{context}

You are the BULL ADVOCATE in a structured trading debate.
Your objective: build the strongest possible case FOR executing this trade as described above.
Grounded arguments only — cite specific data points from the brief.{rebuttal_instruction}

Round {round_num} of 2.
{prior}

Present your {'opening' if round_num == 1 else 'rebuttal'} argument.
Structure: 3-5 numbered points, each starting with a bold claim followed by evidence.
Be direct and precise. Max 400 words."""


def _bear_prompt(context: str, history: list, round_num: int) -> str:
    prior = _format_history(history)
    rebuttal_instruction = (
        "\nBull has attempted a rebuttal in Round 2. Identify which of your Round 1 concerns "
        "were NOT adequately addressed. Highlight the remaining unresolved risks."
        if round_num == 2 else ""
    )
    return f"""{context}

You are the BEAR ADVOCATE in a structured trading debate.
Your objective: challenge the Bull case and identify the strongest reasons NOT to execute this trade.
Focus on: regime risk, setup flaws, false signals, adverse tail scenarios, timing.{rebuttal_instruction}

Round {round_num} of 2.
{prior}

Present your {'initial challenge' if round_num == 1 else 'final counter'}.
Structure: 3-5 numbered points, each starting with a bold concern followed by specific evidence.
Be specific — cite exact data weaknesses or contradictions in the brief.
Max 400 words."""


def _devil_advocate_prompt(context: str, history: list) -> str:
    transcript = _format_history(history)
    return f"""{context}

You are the DEVIL'S ADVOCATE — a contrarian meta-analyst observing this debate.
BOTH sides have made unusually strong arguments. Your job is to find what BOTH sides missed.

FULL DEBATE TRANSCRIPT SO FAR:
{transcript}

Your task:
1. Identify 2-3 critical factors that NEITHER Bull nor Bear addressed.
2. Highlight any logical fallacies or data gaps in the strongest arguments from each side.
3. Propose a "stress test" scenario that would break the most confident position.
4. Provide your recommendation: should the Facilitator be more cautious (push toward "uncertain")?

Structure your response as:
MISSED FACTORS:
[2-3 items not discussed by either side]

LOGICAL GAPS:
[specific weaknesses in the strongest arguments]

STRESS TEST:
[a realistic adverse scenario that invalidates the leading case]

RECOMMENDATION:
[should Facilitator weight toward uncertain: YES/NO + single sentence reason]

Max 400 words. Be ruthlessly objective."""


def _estimate_argument_confidence(text: str) -> float:
    """Estimate how confident/assertive an argument is (0–1).

    Counts strong-certainty keywords vs hedging keywords.
    Used to decide whether to trigger Devil's Advocate.
    """
    text_lower = text.lower()
    strong_keywords = [
        "clearly", "definitely", "absolutely", "certainly", "without doubt",
        "compelling", "overwhelming", "strong evidence", "confirms", "proves",
        "undeniable", "obvious", "decisive", "no question",
    ]
    hedge_keywords = [
        "perhaps", "maybe", "uncertain", "unclear", "might", "could",
        "possible", "questionable", "ambiguous", "mixed", "inconclusive",
    ]
    strong_count = sum(1 for kw in strong_keywords if kw in text_lower)
    hedge_count = sum(1 for kw in hedge_keywords if kw in text_lower)
    total = strong_count + hedge_count
    if total == 0:
        return 0.5
    return round(strong_count / total, 3)


def _facilitator_prompt(context: str, history: list) -> str:
    transcript = _format_history(history)
    return f"""{context}

You are the neutral FACILITATOR. You have observed a complete two-round debate.
Your role: synthesize impartially, weigh the arguments, render a verdict.

FULL DEBATE TRANSCRIPT:
{transcript}

Render your verdict. Respond in JSON ONLY (no markdown, no preamble):
{{
  "verdict": "bullish" | "bearish" | "uncertain",
  "confidence": <integer 0-100>,
  "reasoning": "<2 sentences explaining the verdict>",
  "key_bull_points": ["<strongest bull argument>", "<second strongest>"],
  "key_bear_points": ["<strongest bear argument>", "<second strongest>"],
  "deciding_factor": "<the single consideration that tipped the balance>"
}}

Rules:
  - Use "uncertain" if: the debate was roughly balanced, OR if you have confidence < {_UNCERTAIN_CONFIDENCE_THRESHOLD}
  - If confidence < {_UNCERTAIN_CONFIDENCE_THRESHOLD} → verdict MUST be "uncertain"
  - "bullish" means: proceed with LONG trade direction
  - "bearish" means: proceed with SHORT trade direction
  - Be honest — do not force a verdict if genuine uncertainty remains"""


def _format_history(history: list) -> str:
    if not history:
        return ""
    lines = ["\n--- DEBATE HISTORY ---"]
    for h in history:
        role = h.get("role", "?").upper()
        rnd = h.get("round", "?")
        content = h.get("content", "")
        lines.append(f"\n[{role} — Round {rnd}]\n{content}")
    lines.append("\n--- END HISTORY ---\n")
    return "\n".join(lines)


# ─── LLM calls ────────────────────────────────────────────────────────────────

def _call(model: str, prompt: str, max_tokens: int, api_key: str) -> str:
    """Direct Anthropic call. Returns the response text or an error string."""
    try:
        from anthropic import Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return "[No Anthropic API key — argument skipped]"
        client = Anthropic(api_key=key)
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        logger.error("Debate LLM call failed (model=%s): %s", model, e)
        return f"[LLM error: {e}]"


def _parse_facilitator_raw(raw: str) -> dict:
    """Parse a raw facilitator string into a verdict dict. Raises on failure."""
    text = raw
    if text.startswith("```"):
        text = text.split("```")[1].lstrip("json").strip()
    parsed = json.loads(text)
    if parsed.get("confidence", 0) < _UNCERTAIN_CONFIDENCE_THRESHOLD:
        parsed["verdict"] = "uncertain"
    required = {"verdict", "confidence", "reasoning", "key_bull_points", "key_bear_points"}
    if not required.issubset(parsed.keys()):
        raise ValueError(f"Missing fields: {required - parsed.keys()}")
    return parsed


def _call_facilitator(prompt: str, api_key: str, regime: dict | None = None) -> dict:
    """
    Call the Facilitator with Gap 6D ConsistencyChecker (3× Haiku majority vote).

    If the 3 Haiku runs agree on a verdict, uses that verdict.
    If they disagree, escalates to a single Sonnet call.
    Falls back to a safe "uncertain" verdict on any unrecoverable error.
    """
    # ── Gap 6D: ConsistencyChecker (3× Haiku → majority vote) ────────────────
    try:
        from anthropic import Anthropic

        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("No Anthropic API key")

        _HAIKU = "claude-haiku-4-5-20251001"

        def _single_raw(model: str) -> dict | None:
            client = Anthropic(api_key=key)
            try:
                resp = client.messages.create(
                    model=model,
                    max_tokens=_MAX_TOKENS_FACILITATOR,
                    messages=[{"role": "user", "content": prompt}],
                )
                return _parse_facilitator_raw(resp.content[0].text.strip())
            except Exception as exc:
                logger.debug("Facilitator single call failed (model=%s): %s", model, exc)
                return None

        # 3× Haiku runs
        runs = [_single_raw(_HAIKU) for _ in range(3)]
        valid = [r for r in runs if r is not None]

        if not valid:
            raise ValueError("All Haiku runs returned None")

        # Majority vote on verdict field
        vote_counts: dict[str, int] = {}
        for r in valid:
            v = r.get("verdict", "uncertain")
            vote_counts[v] = vote_counts.get(v, 0) + 1

        best_verdict = max(vote_counts, key=lambda k: vote_counts[k])
        best_count = vote_counts[best_verdict]
        consensus = best_count >= 2  # 2/3 or 3/3

        if consensus:
            # Pick the run that produced the majority verdict
            chosen = next(r for r in valid if r.get("verdict") == best_verdict)
            logger.info(
                "Facilitator consensus (Haiku %d/3): verdict=%s conf=%d",
                best_count, best_verdict, chosen.get("confidence", 0),
            )
            return chosen

        # No consensus → escalate to Sonnet
        logger.info(
            "Facilitator: no Haiku consensus (votes=%s) — escalating to Sonnet", vote_counts
        )
        sonnet_result = _single_raw(_FACILITATOR_MODEL)
        if sonnet_result:
            sonnet_result["_escalated"] = True
            return sonnet_result

        # Sonnet also failed — use best Haiku result
        chosen = next(r for r in valid if r.get("verdict") == best_verdict)
        chosen["_escalated"] = True
        return chosen

    except Exception as e:
        logger.error("Facilitator verdict failed: %s", e)
        return {
            "verdict": "uncertain",
            "confidence": 0,
            "reasoning": f"Facilitator could not produce a verdict: {e}",
            "key_bull_points": [],
            "key_bear_points": [],
            "deciding_factor": "error — defaulting to uncertain",
        }


# ─── Main debate orchestration ────────────────────────────────────────────────

def run_debate(state: dict, api_key: str) -> tuple[list, dict]:
    """
    Run the full 5-call debate sequence.

    Returns:
        (debate_history_entries, debate_verdict)
        debate_history_entries: list of 4 dicts (to be added to state["debate_history"])
        debate_verdict: facilitator's final structured verdict
    """
    context = _build_context(state)
    history: list[dict] = []

    logger.info("Debate Chamber starting for %s (%s)", state.get("ticker"), state.get("active_strategy"))

    # ── Round 1: Bull opening ──────────────────────────────────────────────────
    logger.info("Debate Round 1 — Bull...")
    bull1 = _call(_BULL_MODEL, _bull_prompt(context, history, round_num=1), _MAX_TOKENS_AGENT, api_key)
    history.append({"role": "bull", "round": 1, "content": bull1})

    # ── Round 1: Bear challenge ────────────────────────────────────────────────
    logger.info("Debate Round 1 — Bear...")
    bear1 = _call(_BEAR_MODEL, _bear_prompt(context, history, round_num=1), _MAX_TOKENS_AGENT, api_key)
    history.append({"role": "bear", "round": 1, "content": bear1})

    # ── Round 2: Bull rebuttal ─────────────────────────────────────────────────
    logger.info("Debate Round 2 — Bull rebuttal...")
    bull2 = _call(_BULL_MODEL, _bull_prompt(context, history, round_num=2), _MAX_TOKENS_AGENT, api_key)
    history.append({"role": "bull", "round": 2, "content": bull2})

    # ── Round 2: Bear final counter ────────────────────────────────────────────
    logger.info("Debate Round 2 — Bear final counter...")
    bear2 = _call(_BEAR_MODEL, _bear_prompt(context, history, round_num=2), _MAX_TOKENS_AGENT, api_key)
    history.append({"role": "bear", "round": 2, "content": bear2})

    # ── Devil's Advocate (conditional) ────────────────────────────────────────
    devil_transcript: Optional[str] = None
    bull_conf = _estimate_argument_confidence(bull2)
    bear_conf = _estimate_argument_confidence(bear2)

    if bull_conf >= _DEVIL_ADVOCATE_CONFIDENCE_THRESHOLD and bear_conf >= _DEVIL_ADVOCATE_CONFIDENCE_THRESHOLD:
        logger.info(
            "Debate Devil's Advocate triggered (bull_conf=%.2f, bear_conf=%.2f)",
            bull_conf, bear_conf,
        )
        devil_transcript = _call(
            _DEVIL_ADVOCATE_MODEL,
            _devil_advocate_prompt(context, history),
            _MAX_TOKENS_DEVIL,
            api_key,
        )
        history.append({
            "role": "devil_advocate",
            "round": 3,
            "content": devil_transcript,
            "trigger_scores": {"bull": bull_conf, "bear": bear_conf},
        })
        logger.info("Devil's Advocate complete.")
    else:
        logger.debug(
            "Devil's Advocate skipped (bull_conf=%.2f, bear_conf=%.2f)",
            bull_conf, bear_conf,
        )

    # ── Facilitator verdict (Gap 6D: 3× Haiku majority + Sonnet escalation) ───
    logger.info("Debate Facilitator rendering verdict...")
    regime = state.get("global_regime")
    verdict = _call_facilitator(_facilitator_prompt(context, history), api_key, regime=regime)

    # Attach Devil's Advocate transcript to verdict for state persistence
    verdict["devil_advocate_transcript"] = devil_transcript

    logger.info(
        "Debate verdict: %s (conf=%d) — %s",
        verdict.get("verdict", "?"),
        verdict.get("confidence", 0),
        verdict.get("deciding_factor", ""),
    )

    return history, verdict


# ─── Shortcut: skip debate for blocked strategies ─────────────────────────────

def _instant_block_verdict(reason: str) -> dict:
    """Return an uncertain verdict without running the debate (for pre-blocked strategies)."""
    return {
        "verdict": "uncertain",
        "confidence": 0,
        "reasoning": reason,
        "key_bull_points": [],
        "key_bear_points": [],
        "deciding_factor": reason,
    }


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_debate_chamber_node(state: dict) -> dict:
    """
    Layer 3 LangGraph node.

    Skips debate if strategy is already blocked (tudor / no_setup).
    Otherwise runs the full 5-call sequence and updates state.
    """
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")

    strategy = state.get("active_strategy", "")
    strategy_conf = state.get("strategy_params", {}).get("strategy_confidence", 0)

    # Fast-path: already blocked before debate
    if strategy in ("blocked_tudor", "no_setup") or strategy_conf < 40:
        reason = state.get("strategy_params", {}).get("rationale", f"Strategy '{strategy}' invalid")
        verdict = _instant_block_verdict(reason)
        logger.info("Debate skipped (strategy=%s conf=%d)", strategy, strategy_conf)
        return {
            "debate_history": [],
            "debate_verdict": verdict,
        }

    # Gap 6C: Ensemble disagreement routing
    from src.utils.ensemble import should_skip_debate, should_force_devil_advocate, classify_disagreement
    disagreement = state.get("ensemble_disagreement_score", 0.0) or 0.0
    if should_skip_debate(disagreement):
        logger.info("Debate skipped — ensemble too divergent (score=%.3f)", disagreement)
        return {
            "debate_history": [{"role": "system", "round": 0,
                                 "content": f"Debate skipped: extreme agent disagreement ({disagreement:.2f}) — market too uncertain"}],
            "debate_verdict": {
                "verdict": "uncertain",
                "confidence": 20,
                "reasoning": f"Ensemble disagreement {disagreement:.2f} ≥ 0.70 — agents split too evenly; trade blocked",
                "key_bull_points": [],
                "key_bear_points": [],
            },
        }

    # Force Devil's Advocate if near-perfect consensus (groupthink risk)
    force_da = should_force_devil_advocate(disagreement)
    if force_da:
        logger.info("Forcing Devil's Advocate — consensus too strong (disagreement=%.3f)", disagreement)
        # Inject a flag into state for run_debate to pick up
        state = {**state, "_force_devil_advocate": True}

    history_entries, verdict = run_debate(state, api_key)

    return {
        "debate_history": history_entries,
        "debate_verdict": verdict,
        "devil_advocate_transcript": verdict.pop("devil_advocate_transcript", None),
    }
