"""
Layer 6 — DRL Engine

Responsibilities:
  1. Build 34-feature state vector from ApexState
  2. Load (or initialise) per-regime PPO model
  3. Run inference → action (0=skip, 1=long, 2=short) + action probabilities
  4. Record experience to DrlExperience table (replayed offline for training)

Model files: src/apex/layer6/models/{regime}_apex_ppo.zip
  If no model exists for a regime, a random-initialised model is created and saved.

State vector construction mirrors drl_env.py feature map exactly.

LangGraph node: run_drl_engine_node(state) → {"drl_signal": {...}}
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

from src.apex.layer6.drl_env import (
    ApexTradingEnv,
    OBS_DIM,
    F_TREND_ENC, F_VIX_NORM, F_VIX_PERCENTILE, F_VIX_DIR_ENC,
    F_SW_SCORE, F_SW_CONF, F_BULL_COUNT,
    F_RSI_D, F_MACD_D, F_RSI_4H, F_RSI_15, F_BB_PCT_B, F_TF_ALIGNED,
    F_VS_EMA20, F_VS_EMA50,
    F_VWAP_DEV, F_VOL_RATIO, F_PRICE_VS_POC, F_VOL_EXPANDING,
    F_STRAT_CONF, F_SETUP_QUALITY, F_DIRECTION_ENC,
    F_DEBATE_CONF, F_VERDICT_ENC, F_RISK_PROCEED, F_FM_SIZE,
    F_CP_RATIO, F_DARK_POOL, F_MACRO_SCORE, F_SECTOR_ROT,
    F_GEX_LEVEL, F_PCR_ZSCORE, F_DP_RATIO, F_SWEEP_SCORE,   # Gap spec features 30-33
)

logger = logging.getLogger(__name__)

_MODELS_DIR = Path(__file__).parent / "models"
_ACTION_MAP = {0: "skip", 1: "long", 2: "short"}

# DRL confidence threshold: if action_prob < threshold → defer to risk_assessment
_DRL_CONFIDENCE_THRESHOLD = 0.55


# ─── Model loading / creation ──────────────────────────────────────────────────

def _model_path(regime_key: str) -> Path:
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return _MODELS_DIR / f"{regime_key}_apex_ppo.zip"


def _load_or_create_model(regime_key: str):
    """
    Load PPO model for the given regime key (e.g. "Bull_Low").
    If no model exists, creates and saves a randomly initialised one.
    Returns the PPO model or None if stable-baselines3 is not available.
    """
    try:
        from stable_baselines3 import PPO
        path = _model_path(regime_key)
        if path.exists():
            logger.info("DRL: loading model %s", path)
            return PPO.load(str(path))
        else:
            logger.info("DRL: no model for regime %s — initialising random PPO", regime_key)
            env = ApexTradingEnv()
            model = PPO(
                "MlpPolicy",
                env,
                verbose=0,
                learning_rate=3e-4,
                n_steps=128,
                batch_size=32,
                n_epochs=4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
            )
            model.save(str(path))
            return model
    except ImportError:
        logger.warning("stable-baselines3 not installed — DRL inference disabled")
        return None
    except Exception as e:
        logger.error("DRL model load/create failed: %s", e)
        return None


def _regime_key(regime: dict) -> str:
    trend = regime.get("trend", "Chop")
    vol = regime.get("volatility_regime", "Medium")
    return f"{trend}_{vol}"


# ─── State vector builder ──────────────────────────────────────────────────────

def build_state_vector(state: dict) -> np.ndarray:
    """
    Construct the 30-feature observation vector from ApexState.
    All features are clipped to [-1, 1] or [0, 1] as documented in drl_env.py.
    """
    vec = np.zeros(OBS_DIM, dtype=np.float32)

    regime = state.get("global_regime", {})
    consensus = state.get("swarm_consensus", {})
    reports = state.get("swarm_reports", {})
    params = state.get("strategy_params", {})
    verdict = state.get("debate_verdict", {})
    risk = state.get("risk_assessment", {})
    proposal = state.get("trade_proposal", {})

    # ── Group 1: Global Regime ────────────────────────────────────────────────
    trend = regime.get("trend", "Chop")
    trend_enc = {"Bull": 1.0, "Bear": -1.0, "Transition": -0.5, "Chop": 0.0}.get(trend, 0.0)
    vix = float(regime.get("vix") or 20.0)
    vix_pct = float(regime.get("vix_percentile") or 0.5)
    vix_dir = regime.get("vix_direction", "stable")
    vix_dir_enc = {"rising": -1.0, "stable": 0.0, "falling": 1.0}.get(vix_dir, 0.0)

    vec[F_TREND_ENC]      = float(np.clip(trend_enc, -1, 1))
    vec[F_VIX_NORM]       = float(np.clip(vix / 35.0, 0, 1))
    vec[F_VIX_PERCENTILE] = float(np.clip(vix_pct, 0, 1))
    vec[F_VIX_DIR_ENC]    = float(np.clip(vix_dir_enc, -1, 1))

    # ── Group 2: Swarm Consensus ──────────────────────────────────────────────
    sw_score = float(consensus.get("weighted_score", 0.0))
    sw_conf  = float(consensus.get("confidence", 0)) / 100.0
    bull_ct  = float(consensus.get("bullish_count", 0)) / 6.0

    vec[F_SW_SCORE]   = float(np.clip(sw_score, -1, 1))
    vec[F_SW_CONF]    = float(np.clip(sw_conf, 0, 1))
    vec[F_BULL_COUNT] = float(np.clip(bull_ct, 0, 1))

    # ── Group 3: Technical ────────────────────────────────────────────────────
    tech = reports.get("technical", {}).get("data", {})
    daily = tech.get("daily", {})
    tf_4h = tech.get("4h", {})
    tf_15 = tech.get("15min", {})

    rsi_d    = float(daily.get("rsi", 50)) / 100.0
    macd_d   = float(np.tanh(daily.get("macd_hist", 0) / 0.5))  # normalise via tanh
    rsi_4h   = float(tf_4h.get("rsi", 50)) / 100.0
    rsi_15   = float(tf_15.get("rsi", 50)) / 100.0
    bb_pct_b = float(tf_15.get("bollinger_pct_b", 0.5))
    aligned  = float(tech.get("aligned_count", 0)) / 3.0
    vs_ema20 = float(np.clip(daily.get("close_vs_ema20", 0) * 10, -1, 1))  # ×10 then clip
    vs_ema50 = float(np.clip(daily.get("close_vs_ema50", 0) * 10, -1, 1))

    vec[F_RSI_D]    = float(np.clip(rsi_d, 0, 1))
    vec[F_MACD_D]   = float(np.clip(macd_d, -1, 1))
    vec[F_RSI_4H]   = float(np.clip(rsi_4h, 0, 1))
    vec[F_RSI_15]   = float(np.clip(rsi_15, 0, 1))
    vec[F_BB_PCT_B] = float(np.clip(bb_pct_b, 0, 1))
    vec[F_TF_ALIGNED] = float(np.clip(aligned, 0, 1))
    vec[F_VS_EMA20] = vs_ema20
    vec[F_VS_EMA50] = vs_ema50

    # ── Group 4: Microstructure ───────────────────────────────────────────────
    micro = reports.get("microstructure", {}).get("data", {})
    vwap_dev     = float(micro.get("vwap_dev_pct", 0)) / 5.0
    vol_ratio    = float(micro.get("vol_ratio", 1.0)) / 3.0
    price_vs_poc_str = micro.get("price_vs_poc", "at")
    price_vs_poc = {"above": 1.0, "at": 0.0, "below": -1.0}.get(price_vs_poc_str, 0.0)
    vol_expanding = 1.0 if micro.get("volume_expanding", False) else 0.0

    vec[F_VWAP_DEV]     = float(np.clip(vwap_dev, -1, 1))
    vec[F_VOL_RATIO]    = float(np.clip(vol_ratio, 0, 1))
    vec[F_PRICE_VS_POC] = price_vs_poc
    vec[F_VOL_EXPANDING] = vol_expanding

    # ── Group 5: Strategy ─────────────────────────────────────────────────────
    strat_conf    = float(params.get("strategy_confidence", 0)) / 100.0
    setup_quality = {"A": 1.0, "B": 0.66, "C": 0.33}.get(params.get("setup_quality", ""), 0.0)
    strategy_dir  = params.get("direction", "none")
    dir_enc       = {"long": 1.0, "none": 0.0, "short": -1.0}.get(strategy_dir, 0.0)

    vec[F_STRAT_CONF]    = float(np.clip(strat_conf, 0, 1))
    vec[F_SETUP_QUALITY] = setup_quality
    vec[F_DIRECTION_ENC] = dir_enc

    # ── Group 6: Debate & Risk ────────────────────────────────────────────────
    debate_conf  = float(verdict.get("confidence", 0)) / 100.0
    verdict_str  = verdict.get("verdict", "uncertain")
    verdict_enc  = {"bullish": 1.0, "uncertain": 0.0, "bearish": -1.0}.get(verdict_str, 0.0)

    fm = risk.get("fund_manager", {})
    risk_proceed_ct = sum(
        1 for k in ("risk_seeking", "risk_neutral", "risk_conservative")
        if risk.get(k, {}).get("proceed", False)
    )
    fm_size = float(fm.get("final_size", 0)) / 0.02  # normalise to [0,1]

    vec[F_DEBATE_CONF]  = float(np.clip(debate_conf, 0, 1))
    vec[F_VERDICT_ENC]  = verdict_enc
    vec[F_RISK_PROCEED] = float(risk_proceed_ct) / 3.0
    vec[F_FM_SIZE]      = float(np.clip(fm_size, 0, 1))

    # ── Group 7: Options & Macro ──────────────────────────────────────────────
    opt = reports.get("options_flow", {}).get("data", {})
    cp_ratio    = float(opt.get("cp_ratio", 1.0))
    cp_enc      = float(np.clip((1.5 - cp_ratio) / 1.5, -1, 1))
    dp_signal   = reports.get("options_flow", {}).get("signal", "neutral")
    dp_enc      = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}.get(dp_signal, 0.0)

    macro = reports.get("macro", {})
    macro_score = float(np.clip(macro.get("weighted_score", macro.get("macro_score", 0.0)), -1, 1))
    sector_bias = macro.get("data", {}).get("sector_bias", "neutral")
    sector_enc  = {"offensive": 1.0, "neutral": 0.0, "defensive": -1.0}.get(sector_bias, 0.0)

    vec[F_CP_RATIO]    = cp_enc
    vec[F_DARK_POOL]   = dp_enc
    vec[F_MACRO_SCORE] = macro_score
    vec[F_SECTOR_ROT]  = sector_enc

    # ── Group 8: Options Microstructure (features 30-33) — Gap spec ──────────
    of_snap = reports.get("options_flow", {}).get("data", {})
    # GEX level: positive GEX=1 (dealers long gamma, dampens moves),
    #            negative GEX=-1 (dealers short gamma, amplifies moves)
    gex_level_str = of_snap.get("gex_level", "neutral")
    gex_enc = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}.get(gex_level_str, 0.0)

    pcr_z = float(of_snap.get("pcr_zscore", 0.0))
    pcr_z_norm = float(np.clip(pcr_z / 3.0, -1.0, 1.0))   # ±3 → ±1

    dp_ratio = float(of_snap.get("dark_pool_ratio", 0.0))  # already 0-1

    sweep_count = float(of_snap.get("sweep_count_1h", 0))
    sweep_norm = float(np.clip(sweep_count / 20.0, 0.0, 1.0))   # 20 sweeps = max

    vec[F_GEX_LEVEL]  = gex_enc
    vec[F_PCR_ZSCORE] = pcr_z_norm
    vec[F_DP_RATIO]   = dp_ratio
    vec[F_SWEEP_SCORE] = sweep_norm

    return vec


# ─── Inference ────────────────────────────────────────────────────────────────

def _infer(model, obs: np.ndarray) -> tuple[int, float, list[float]]:
    """
    Run PPO inference. Returns (action, confidence, [prob_skip, prob_long, prob_short]).
    """
    try:
        import torch
        obs_tensor = torch.tensor(obs[np.newaxis, :], dtype=torch.float32)
        with torch.no_grad():
            dist = model.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.squeeze().numpy()
        action = int(np.argmax(probs))
        confidence = float(probs[action])
        return action, confidence, probs.tolist()
    except Exception as e:
        logger.warning("DRL inference failed: %s — falling back to risk_assessment", e)
        return 0, 0.0, [1.0, 0.0, 0.0]


# ─── Experience recording ─────────────────────────────────────────────────────

def record_experience(
    db,
    ticker: str,
    regime_key: str,
    obs: np.ndarray,
    action: int,
    reward: float,
    next_obs: Optional[np.ndarray],
    done: bool,
    apex_trade_id: Optional[int] = None,
):
    """
    Store a (s, a, r, s', done) tuple in DrlExperience for offline replay.
    """
    if db is None:
        return
    try:
        import json as _json
        from app.backend.database.models import DrlExperience
        exp = DrlExperience(
            ticker=ticker,
            regime=regime_key,
            state_vector=_json.dumps(obs.tolist()),
            action=action,
            reward=reward,
            next_state_vector=_json.dumps(next_obs.tolist()) if next_obs is not None else None,
            done=done,
            apex_trade_id=apex_trade_id,
        )
        db.add(exp)
        db.commit()
    except Exception as e:
        logger.warning("DRL experience recording failed: %s", e)


# ─── LangGraph node ───────────────────────────────────────────────────────────

def run_drl_engine_node(state: dict) -> dict:
    """
    Layer 6 LangGraph node.

    Builds state vector → loads per-regime PPO model → infers action.

    If proceed=False from Layer 5 risk assessment → immediately returns skip.
    If DRL confidence < threshold → defers to risk_assessment (does not override).
    """
    risk = state.get("risk_assessment", {})
    fm = risk.get("fund_manager", {})
    regime = state.get("global_regime", {})
    ticker = state.get("ticker", "")
    db = state.get("_db")

    # Fast-path: already blocked
    if not fm.get("proceed", False):
        return {
            "drl_signal": {
                "action": 0,
                "action_label": "skip",
                "confidence": 1.0,
                "probs": [1.0, 0.0, 0.0],
                "regime_key": _regime_key(regime),
                "deferred": False,
                "reason": "blocked upstream",
            }
        }

    # Build observation vector
    obs = build_state_vector(state)
    regime_key = _regime_key(regime)

    # Load / create model
    model = _load_or_create_model(regime_key)

    if model is None:
        # No DRL available → defer to risk_assessment
        risk_direction = state.get("trade_proposal", {}).get("direction", "none")
        action = {"long": 1, "short": 2, "none": 0}.get(risk_direction, 0)
        logger.info("DRL: model unavailable, deferring to risk_assessment (action=%s)", _ACTION_MAP[action])
        return {
            "drl_signal": {
                "action": action,
                "action_label": _ACTION_MAP[action],
                "confidence": 0.0,
                "probs": [1.0, 0.0, 0.0],
                "regime_key": regime_key,
                "deferred": True,
                "reason": "model unavailable",
                "state_vector": obs.tolist(),
            }
        }

    action, confidence, probs = _infer(model, obs)

    # Confidence gate: if DRL is unsure, defer to risk_assessment direction
    deferred = False
    if confidence < _DRL_CONFIDENCE_THRESHOLD:
        logger.info("DRL: low confidence %.2f — deferring to risk_assessment", confidence)
        risk_direction = state.get("trade_proposal", {}).get("direction", "none")
        action = {"long": 1, "short": 2, "none": 0}.get(risk_direction, 0)
        deferred = True

    logger.info(
        "DRL: regime=%s action=%s conf=%.2f deferred=%s",
        regime_key, _ACTION_MAP[action], confidence, deferred
    )

    return {
        "drl_signal": {
            "action": action,
            "action_label": _ACTION_MAP[action],
            "confidence": round(confidence, 4),
            "probs": [round(p, 4) for p in probs],
            "regime_key": regime_key,
            "deferred": deferred,
            "reason": "deferred — low confidence" if deferred else "drl_inference",
            "state_vector": obs.tolist(),
        }
    }
