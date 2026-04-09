"""
Layer 5 — Risk Management Team

Three independent risk perspectives evaluate the trade_proposal from Layer 4.
A Fund Manager then weighs the three views and renders a final decision.

Perspectives (3 separate LLM calls, all claude-sonnet-4-6):
  risk_seeking:      Focuses on upside potential, accepts higher drawdown
  risk_neutral:      Balanced view — standard risk/reward analysis
  risk_conservative: Prioritises capital preservation, high bar for approval

Fund Manager (1 LLM call, claude-sonnet-4-6):
  - Reads all three perspectives
  - Weights them based on current regime:
      Bull + Low VIX:    seeking=30% neutral=40% conservative=30%
      High VIX:          seeking=10% neutral=30% conservative=60%
      Crisis VIX:        seeking=5%  neutral=20% conservative=75%
      Default:           seeking=20% neutral=40% conservative=40%
  - Decides: proceed / reduce_size / block
  - Final position size = weighted average of three recommended sizes

Correlation check (pure computation, no LLM):
  - Computes 60-day return correlation between the proposed ticker and
    all tickers with open APEX positions
  - Blocks if max correlation > 0.80 AND would increase concentration

Output (risk_assessment):
  {
    "risk_seeking":      { proceed, reasoning, recommended_size }
    "risk_neutral":      { proceed, reasoning, recommended_size }
    "risk_conservative": { proceed, reasoning, recommended_size }
    "fund_manager":      { proceed, final_size, reasoning, dominant_view, weight_scheme }
    "correlation_check": { max_correlation, correlated_tickers, passed, details }
    "monte_carlo":       { available, annualized_vol, trade_var_95, trade_cvar_95,
                           prob_loss, prob_reach_target, prob_hit_stop, max_size_by_var }
  }

Monte Carlo check (pure computation, no LLM):
  - Fetches 60 days of daily returns via Polygon
  - Runs calculate_parametric_risk (1-day VaR budget = 1% of portfolio)
  - Runs 1000 GBM paths over 5 trading days with entry/stop/target prices
  - Applies a hard VaR cap on final_size if MC max_size_by_var < LLM-suggested size
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

_MODEL = "claude-sonnet-4-6"
_MAX_TOKENS = 400
_MAX_CORRELATION = 0.80    # block threshold
_CORRELATION_LOOKBACK_DAYS = 60


# ─── Regime weights for fund manager ─────────────────────────────────────────

_REGIME_WEIGHTS = {
    # (trend, vix_regime): {"seeking": w, "neutral": w, "conservative": w}
    ("Bull", "Low"):      {"seeking": 0.30, "neutral": 0.40, "conservative": 0.30},
    ("Bull", "Medium"):   {"seeking": 0.25, "neutral": 0.40, "conservative": 0.35},
    ("Bear", "Low"):      {"seeking": 0.20, "neutral": 0.40, "conservative": 0.40},
    ("Bear", "Medium"):   {"seeking": 0.15, "neutral": 0.35, "conservative": 0.50},
    ("Chop", "Medium"):   {"seeking": 0.15, "neutral": 0.35, "conservative": 0.50},
    ("Transition", "Medium"): {"seeking": 0.10, "neutral": 0.35, "conservative": 0.55},
}
_HIGH_VIX_WEIGHTS =   {"seeking": 0.10, "neutral": 0.30, "conservative": 0.60}
_CRISIS_VIX_WEIGHTS = {"seeking": 0.05, "neutral": 0.20, "conservative": 0.75}
_DEFAULT_WEIGHTS =    {"seeking": 0.20, "neutral": 0.40, "conservative": 0.40}


def _get_weights(regime: dict) -> dict:
    trend = regime.get("trend", "Chop")
    vix_regime = regime.get("volatility_regime", "Medium")
    if vix_regime == "Crisis":
        return _CRISIS_VIX_WEIGHTS
    if vix_regime == "High":
        return _HIGH_VIX_WEIGHTS
    return _REGIME_WEIGHTS.get((trend, vix_regime), _DEFAULT_WEIGHTS)


# ─── Context builder ──────────────────────────────────────────────────────────

def _risk_context(state: dict, mc: Optional[dict] = None) -> str:
    ticker = state.get("ticker", "?")
    proposal = state.get("trade_proposal", {})
    regime = state.get("global_regime", {})
    verdict = state.get("debate_verdict", {})
    strategy = state.get("active_strategy", "?")

    mc_block = ""
    if mc and mc.get("available"):
        mc_block = f"""
MONTE CARLO RISK METRICS (1000 simulations, 5-day horizon):
  Annualised vol:     {mc.get('annualized_vol', 0)*100:.1f}%
  Trade VaR-95:       {mc.get('trade_var_95', 0)*100:.2f}% of position
  Trade CVaR-95:      {mc.get('trade_cvar_95', 0)*100:.2f}% of position
  Prob(loss):         {mc.get('prob_loss', 0)*100:.0f}%
  Prob(reach target): {mc.get('prob_reach_target', 0)*100:.0f}%
  Prob(hit stop):     {mc.get('prob_hit_stop', 0)*100:.0f}%
  Max size by VaR:    {mc.get('max_size_by_var', 0)*100:.1f}% of portfolio"""

    return f"""RISK ASSESSMENT REQUEST
Ticker:    {ticker}
Direction: {proposal.get('direction', '?').upper()}
Strategy:  {strategy}
Regime:    {regime.get('trend')} / {regime.get('volatility_regime')} — VIX={regime.get('vix', 'N/A')}

PROPOSED TRADE:
  Entry:         ${proposal.get('entry', 'N/A')}
  Stop:          ${proposal.get('stop', 'N/A')}
  Target 1:      ${proposal.get('target1', 'N/A')}
  Target 2:      ${proposal.get('target2', 'N/A')}
  Kelly size:    {proposal.get('kelly_size', 0)*100:.1f}% of portfolio
  Risk/share:    ${proposal.get('risk_per_share', 0):.4f}
  Reward/share:  ${proposal.get('reward_per_share', 0):.4f}
  R:R ratio:     {proposal.get('risk_reward_ratio', 0):.2f}
{mc_block}
DEBATE VERDICT:
  Result:     {verdict.get('verdict')} (conf={verdict.get('confidence')})
  Reasoning:  {verdict.get('reasoning', '')}"""


def _perspective_prompt(role: str, context: str, kelly_size: float) -> str:
    descriptions = {
        "risk_seeking": (
            "You are the RISK-SEEKING perspective. Evaluate from an upside-maximising lens. "
            "Accept higher drawdowns if the expected value is positive. "
            "You will recommend proceeding unless there is a clear fatal flaw."
        ),
        "risk_neutral": (
            "You are the RISK-NEUTRAL perspective. Apply standard risk/reward analysis. "
            "Approve if R:R ≥ 1.5, regime is not adverse, and setup is clean. "
            "Adjust size if conditions are marginal."
        ),
        "risk_conservative": (
            "You are the RISK-CONSERVATIVE perspective. Capital preservation is paramount. "
            "High bar for approval: require R:R ≥ 2.0, clean regime, strong confluence. "
            "Reduce or block aggressively on any significant uncertainty."
        ),
    }

    return f"""{context}

{descriptions[role]}

Respond in JSON only:
{{
  "proceed": true | false,
  "reasoning": "<2 sentences>",
  "recommended_size": <float 0.0-0.02, fraction of portfolio>,
  "key_concern": "<single most important risk>"
}}

Max recommended_size: {kelly_size:.4f} (the Kelly-suggested size).
If proceed=false, set recommended_size=0.0."""


# ─── Fund manager prompt ──────────────────────────────────────────────────────

def _fund_manager_prompt(context: str, perspectives: dict, weights: dict) -> str:
    p_lines = []
    for role, data in perspectives.items():
        p_lines.append(
            f"  {role:20s}: proceed={data.get('proceed')}, "
            f"size={data.get('recommended_size', 0)*100:.1f}%, "
            f"concern='{data.get('key_concern', '')}'"
        )

    return f"""{context}

YOU ARE THE FUND MANAGER. Three risk perspectives have evaluated this trade.

PERSPECTIVES:
{chr(10).join(p_lines)}

REGIME WEIGHTS (given current market conditions):
  risk_seeking:      {weights['seeking']*100:.0f}%
  risk_neutral:      {weights['neutral']*100:.0f}%
  risk_conservative: {weights['conservative']*100:.0f}%

Apply these weights, consider the key concerns, and render the final decision.

Respond in JSON only:
{{
  "proceed": true | false,
  "final_size": <float 0.0-0.02>,
  "reasoning": "<2 sentences>",
  "dominant_view": "risk_seeking" | "risk_neutral" | "risk_conservative",
  "override": "<if overriding the weighted average, state why>"
}}

Rules:
- If ≥2 perspectives say proceed=false → fund manager should generally block
- final_size = weighted average of the three recommended_size values (unless override)
- Maximum final_size: 0.02 (2% hard cap)
- If proceed=false → final_size = 0.0"""


# ─── Monte Carlo risk check ──────────────────────────────────────────────────

def _monte_carlo_check(
    ticker: str,
    proposal: dict,
    portfolio_value: float,
    api_key: str,
) -> dict:
    """
    Compute parametric VaR/CVaR on the proposed position using Monte Carlo.

    Steps:
      1. Fetch 60 days of daily returns from Polygon
      2. Estimate daily vol (rolling std)
      3. Run calculate_parametric_risk for the proposed position size
      4. Run a mini GBM simulation (1000 paths, horizon = 5 days)
         using entry/stop/target to compute trade-specific P&L distribution
      5. Return VaR95, CVaR95, prob_loss, prob_reach_target, max_size_by_var

    Returns a dict included in risk_assessment["monte_carlo"].
    Fails silently — returns empty dict if data unavailable.
    """
    try:
        from src.tools.polygon_intraday import get_agg_bars
        from src.tools.monte_carlo import (
            calculate_parametric_risk,
            simulate_gbm_paths,
            calculate_var_cvar,
        )
        import numpy as np

        # ── Fetch returns ──────────────────────────────────────────────────
        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=70)).strftime("%Y-%m-%d")
        df = get_agg_bars(ticker, 1, "day", start, end, api_key=api_key)
        if df is None or len(df) < 20:
            logger.warning("MC check: insufficient price data for %s", ticker)
            return {"available": False}

        returns = df["close"].pct_change().dropna()
        daily_vol = float(returns.std())
        annualized_vol = daily_vol * (252 ** 0.5)
        current_price = float(df["close"].iloc[-1])
        mu = float(returns.mean()) * 252  # annualised drift

        # ── Parametric VaR ─────────────────────────────────────────────────
        kelly_size = float(proposal.get("kelly_size", 0.01))
        position_value = portfolio_value * kelly_size

        param_risk = calculate_parametric_risk(
            position_value=position_value,
            daily_vol=daily_vol,
            annualized_vol=annualized_vol,
            horizon_days=5,          # intraday → 5-day horizon
            portfolio_value=portfolio_value,
            var_budget_pct=0.01,     # max 1% of portfolio as 1-day 95% VaR
        )

        # ── Trade-specific GBM simulation ──────────────────────────────────
        entry = float(proposal.get("entry", current_price))
        stop = float(proposal.get("stop", entry * 0.98))
        target1 = float(proposal.get("target1", entry * 1.02))
        direction = proposal.get("direction", "long")
        horizon = 5  # evaluate over next 5 trading days

        paths = simulate_gbm_paths(
            current_price=entry,
            mu=mu,
            sigma=annualized_vol,
            horizon_days=horizon,
            n_simulations=1000,
        )
        final_prices = paths[:, -1]

        if direction == "long":
            pnl_pct = (final_prices - entry) / entry
            hit_target = float(np.mean(final_prices >= target1))
            hit_stop = float(np.mean(final_prices <= stop))
        else:
            pnl_pct = (entry - final_prices) / entry
            hit_target = float(np.mean(final_prices <= target1))
            hit_stop = float(np.mean(final_prices >= stop))

        vc = calculate_var_cvar(pnl_pct)

        # ── Max size by VaR cap (1% portfolio 1-day 95% VaR) ─────────────
        max_by_var = float(param_risk.max_position_by_var) / portfolio_value if portfolio_value > 0 else kelly_size
        max_by_var = round(min(max_by_var, 0.02), 4)

        result = {
            "available": True,
            "daily_vol": round(daily_vol, 5),
            "annualized_vol": round(annualized_vol, 4),
            "var_95_1d_pct": round(param_risk.var_95_1d / portfolio_value, 5) if portfolio_value > 0 else None,
            "cvar_95_1d_pct": round(param_risk.cvar_95_1d / portfolio_value, 5) if portfolio_value > 0 else None,
            "trade_var_95": round(float(vc.get("var_95", 0)), 4),
            "trade_cvar_95": round(float(vc.get("cvar_95", 0)), 4),
            "prob_loss": round(float(np.mean(pnl_pct < 0)), 3),
            "prob_reach_target": round(hit_target, 3),
            "prob_hit_stop": round(hit_stop, 3),
            "max_size_by_var": max_by_var,
            "n_simulations": 1000,
        }
        logger.info(
            "MC check %s: vol=%.1f%% VaR95=%.2f%% prob_target=%.0f%% prob_stop=%.0f%% max_size=%.1f%%",
            ticker,
            annualized_vol * 100,
            abs(result["trade_var_95"]) * 100,
            hit_target * 100,
            hit_stop * 100,
            max_by_var * 100,
        )
        return result

    except Exception as e:
        logger.warning("Monte Carlo check failed for %s: %s", ticker, e)
        return {"available": False, "error": str(e)}


# ─── Correlation check ────────────────────────────────────────────────────────

def _correlation_check(ticker: str, db, api_key: str) -> dict:
    """
    Compute 60-day return correlation between ticker and all open APEX positions.
    Returns {"max_correlation": float, "correlated_tickers": list, "passed": bool}
    """
    if db is None:
        return {"max_correlation": 0.0, "correlated_tickers": [], "passed": True, "details": {}}

    try:
        from app.backend.database.models import ApexTrade
        open_trades = db.query(ApexTrade).filter(ApexTrade.status == "open").all()
        open_tickers = list({t.ticker for t in open_trades if t.ticker != ticker})

        if not open_tickers:
            return {"max_correlation": 0.0, "correlated_tickers": [], "passed": True, "details": {}}

        from src.tools.polygon_intraday import get_agg_bars
        import pandas as pd

        end = datetime.now().strftime("%Y-%m-%d")
        start = (datetime.now() - timedelta(days=_CORRELATION_LOOKBACK_DAYS + 10)).strftime("%Y-%m-%d")

        def _returns(t):
            df = get_agg_bars(t, 1, "day", start, end, api_key=api_key)
            return df["close"].pct_change().dropna() if df is not None and not df.empty else None

        target_ret = _returns(ticker)
        if target_ret is None:
            return {"max_correlation": 0.0, "correlated_tickers": [], "passed": True, "details": {}}

        details = {}
        max_corr = 0.0
        corr_tickers = []

        for ot in open_tickers:
            ot_ret = _returns(ot)
            if ot_ret is None:
                continue
            combined = pd.concat([target_ret, ot_ret], axis=1).dropna()
            if len(combined) < 20:
                continue
            corr = float(combined.iloc[:, 0].corr(combined.iloc[:, 1]))
            details[ot] = round(corr, 3)
            if abs(corr) > max_corr:
                max_corr = abs(corr)
            if abs(corr) >= _MAX_CORRELATION:
                corr_tickers.append(ot)

        passed = max_corr < _MAX_CORRELATION
        return {
            "max_correlation": round(max_corr, 3),
            "correlated_tickers": corr_tickers,
            "passed": passed,
            "details": details,
        }

    except Exception as e:
        logger.warning("Correlation check failed: %s", e)
        return {"max_correlation": 0.0, "correlated_tickers": [], "passed": True, "details": {}}


# ─── LLM caller ──────────────────────────────────────────────────────────────

def _call(prompt: str, api_key: str, fallback: dict) -> dict:
    try:
        from anthropic import Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return fallback
        client = Anthropic(api_key=key)
        resp = client.messages.create(
            model=_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        return json.loads(raw)
    except Exception as e:
        logger.error("Risk team LLM call failed: %s", e)
        return fallback


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_risk_team_node(state: dict) -> dict:
    """
    Layer 5 LangGraph node.
    Skips LLM calls if trade_proposal.proceed=False (already blocked upstream).
    """
    proposal = state.get("trade_proposal", {})
    api_keys = state.get("api_keys") or {}
    api_key = api_keys.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")
    polygon_key = api_keys.get("POLYGON_API_KEY") or os.environ.get("POLYGON_API_KEY", "")
    db = state.get("_db")
    ticker = state.get("ticker", "")

    # ── Already blocked upstream ─────────────────────────────────────────────
    if not proposal.get("proceed", False):
        return {
            "risk_assessment": {
                "fund_manager": {
                    "proceed": False,
                    "final_size": 0.0,
                    "reasoning": proposal.get("block_reason", "Blocked upstream"),
                    "dominant_view": "risk_conservative",
                },
                "correlation_check": {"passed": True, "max_correlation": 0.0, "correlated_tickers": []},
            }
        }

    kelly_size = float(proposal.get("kelly_size", 0.01))
    regime = state.get("global_regime", {})
    weights = _get_weights(regime)

    # ── Monte Carlo risk check (computation, no LLM) ──────────────────────
    # Assume a default portfolio value of 100_000 for VaR sizing.
    # The actual portfolio value could be injected via api_keys/state in future.
    portfolio_value = float(state.get("portfolio_value", 100_000))
    mc = _monte_carlo_check(ticker, proposal, portfolio_value, polygon_key)

    # Build context with MC metrics so the LLM perspectives can see them
    context = _risk_context(state, mc)

    # ── Three perspectives (3 LLM calls) ─────────────────────────────────────
    perspectives = {}
    for role in ("risk_seeking", "risk_neutral", "risk_conservative"):
        prompt = _perspective_prompt(role, context, kelly_size)
        fallback = {"proceed": True if role == "risk_seeking" else False,
                    "reasoning": "LLM unavailable",
                    "recommended_size": kelly_size * (0.8 if role != "risk_conservative" else 0.5),
                    "key_concern": "Unable to assess"}
        result = _call(prompt, api_key, fallback)
        perspectives[role] = result
        logger.info("Risk %s: proceed=%s size=%.1f%%", role, result.get("proceed"), result.get("recommended_size", 0) * 100)

    # ── Fund manager (1 LLM call) ─────────────────────────────────────────────
    fm_prompt = _fund_manager_prompt(context, perspectives, weights)
    default_size = (
        perspectives["risk_seeking"].get("recommended_size", 0) * weights["seeking"] +
        perspectives["risk_neutral"].get("recommended_size", 0) * weights["neutral"] +
        perspectives["risk_conservative"].get("recommended_size", 0) * weights["conservative"]
    )
    fm_fallback = {
        "proceed": sum(1 for p in perspectives.values() if p.get("proceed", False)) >= 2,
        "final_size": round(min(default_size, 0.02), 4),
        "reasoning": "LLM unavailable — using weighted average",
        "dominant_view": "risk_neutral",
    }
    fund_manager = _call(fm_prompt, api_key, fm_fallback)

    # ── Hard caps on final_size ───────────────────────────────────────────────
    # 1. Global Kelly cap: never exceed 2%
    fund_manager["final_size"] = min(float(fund_manager.get("final_size", 0)), 0.02)

    # 2. VaR cap: if MC is available, never exceed max_size_by_var
    if mc.get("available") and mc.get("max_size_by_var") is not None:
        var_cap = float(mc["max_size_by_var"])
        if fund_manager["final_size"] > var_cap:
            logger.info(
                "VaR cap applied: %.1f%% → %.1f%% (VaR budget exceeded)",
                fund_manager["final_size"] * 100, var_cap * 100,
            )
            fund_manager["final_size"] = var_cap
            fund_manager["var_cap_applied"] = True
        else:
            fund_manager["var_cap_applied"] = False

    logger.info(
        "Fund Manager: proceed=%s size=%.1f%% dominant=%s var_cap=%s",
        fund_manager.get("proceed"),
        fund_manager.get("final_size", 0) * 100,
        fund_manager.get("dominant_view"),
        fund_manager.get("var_cap_applied", "n/a"),
    )

    # ── Correlation check (computation, no LLM) ────────────────────────────
    corr_check = _correlation_check(ticker, db, polygon_key)
    if not corr_check["passed"] and fund_manager.get("proceed", False):
        logger.info("Correlation check BLOCKED: max_corr=%.2f tickers=%s",
                    corr_check["max_correlation"], corr_check["correlated_tickers"])
        fund_manager["proceed"] = False
        fund_manager["reasoning"] = (
            f"Correlation block: {ticker} has {corr_check['max_correlation']:.0%} correlation "
            f"with open positions {corr_check['correlated_tickers']}"
        )
        fund_manager["final_size"] = 0.0

    return {
        "risk_assessment": {
            "risk_seeking": perspectives.get("risk_seeking", {}),
            "risk_neutral": perspectives.get("risk_neutral", {}),
            "risk_conservative": perspectives.get("risk_conservative", {}),
            "fund_manager": fund_manager,
            "correlation_check": corr_check,
            "monte_carlo": mc,
        }
    }
