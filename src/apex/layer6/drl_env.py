"""
Layer 6 — DRL Gymnasium Environment

Custom Gymnasium environment for the APEX trading decision.

Observation space: 34-feature vector derived from ApexState (see _STATE_FEATURES).
Action space: Discrete(3)
  0 = skip   (do not trade)
  1 = long
  2 = short

Reward function:
  reward = pnl_pct
         + sharpe_contribution
         - volatility_penalty
         - transaction_cost_penalty
         - drawdown_penalty

This environment is used offline for training and online for inference.
For inference (step_count=1) we call reset() with the current obs, then
read action probabilities without stepping — the actual env is single-step.

Episode structure:
  - Each episode = one trade decision
  - reset() receives the observation vector
  - step() receives the action, computes reward from the trade outcome
  - done=True after one step
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─── Feature index map (30 features) ─────────────────────────────────────────
# Group 1 — Global Regime (4)
F_TREND_ENC       = 0   # -1=Bear, 0=Chop/Transition, 1=Bull
F_VIX_NORM        = 1   # vix / 35, clipped [0,1]
F_VIX_PERCENTILE  = 2   # percentile [0,1]
F_VIX_DIR_ENC     = 3   # -1=rising, 0=stable, 1=falling

# Group 2 — Swarm Consensus (3)
F_SW_SCORE        = 4   # weighted_score clipped [-1,1]
F_SW_CONF         = 5   # confidence / 100
F_BULL_COUNT      = 6   # bullish_count / 6

# Group 3 — Technical (8)
F_RSI_D           = 7   # daily RSI / 100
F_MACD_D          = 8   # daily MACD hist normalised (tanh scale)
F_RSI_4H          = 9
F_RSI_15          = 10
F_BB_PCT_B        = 11  # Bollinger %B [0,1]
F_TF_ALIGNED      = 12  # aligned timeframe count / 3
F_VS_EMA20        = 13  # (close - EMA20) / EMA20, clipped [-0.1, 0.1] → [-1,1]
F_VS_EMA50        = 14  # (close - EMA50) / EMA50, clipped

# Group 4 — Microstructure (4)
F_VWAP_DEV        = 15  # vwap_dev_pct / 5, clipped [-1,1]
F_VOL_RATIO       = 16  # vol_ratio / 3, clipped [0,1]
F_PRICE_VS_POC    = 17  # -1=below POC, 0=at POC, 1=above
F_VOL_EXPANDING   = 18  # 0 or 1

# Group 5 — Strategy (3)
F_STRAT_CONF      = 19  # strategy_confidence / 100
F_SETUP_QUALITY   = 20  # A=1.0, B=0.66, C=0.33, else 0
F_DIRECTION_ENC   = 21  # -1=short, 0=none, 1=long

# Group 6 — Debate & Risk (4)
F_DEBATE_CONF     = 22  # debate confidence / 100
F_VERDICT_ENC     = 23  # -1=bearish, 0=uncertain, 1=bullish
F_RISK_PROCEED    = 24  # count of risk perspectives proceeding / 3
F_FM_SIZE         = 25  # fund_manager final_size / 0.02

# Group 7 — Options & Macro (4)
F_CP_RATIO        = 26  # (1.5 - cp_ratio) / 1.5 clipped [-1,1]  (put-heavy<0, call-heavy>0)
F_DARK_POOL       = 27  # -1=bearish, 0=neutral, 1=bullish
F_MACRO_SCORE     = 28  # macro weighted_score clipped [-1,1]
F_SECTOR_ROT      = 29  # -1=defensive, 0=neutral, 1=offensive

# Group 8 — Options Microstructure (4)  — Gap spec features 30-33
F_GEX_LEVEL       = 30  # -1=negative GEX (dealer short-gamma), 0=neutral, 1=positive
F_PCR_ZSCORE      = 31  # pcr_zscore / 3, clipped [-1,1]  (>2=extreme hedging)
F_DP_RATIO        = 32  # dark_pool_ratio (0-1); >0.5=institutional accumulation
F_SWEEP_SCORE     = 33  # sweep_count_1h normalised [0,1], clipped at 20 sweeps

OBS_DIM = 34

# ─── Reward hyper-parameters ──────────────────────────────────────────────────
_TC_PENALTY = 0.0005     # 0.05% transaction cost per trade
_VOL_SCALE  = 0.5        # multiplier for vol_penalty
_DD_SCALE   = 1.0        # multiplier for drawdown_penalty

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except ImportError:
    _GYM_AVAILABLE = False
    logger.warning("gymnasium not installed — DRL environment will not function")


class ApexTradingEnv:
    """
    Single-step trading decision environment.

    For offline training: call reset(obs) → step(action) → get reward.
    For online inference: just use the observation vector + PPO model.predict().

    Compatible with stable-baselines3 PPO.
    Implements the gymnasium.Env interface if gymnasium is installed,
    otherwise provides the same API manually.
    """

    # Gymnasium metadata
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode

        if _GYM_AVAILABLE:
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
            )
            self.action_space = spaces.Discrete(3)
        else:
            # Manual stubs for compatibility
            self.observation_space = _FakeBox(OBS_DIM)
            self.action_space = _FakeDiscrete(3)

        self._obs: Optional[np.ndarray] = None
        self._outcome: Optional[dict] = None   # set by caller before step()
        self._done = False

    # ─── Gymnasium interface ──────────────────────────────────────────────────

    def reset(self, obs: Optional[np.ndarray] = None, seed=None, options=None):
        """
        Reset environment. If obs is provided, load it as the current state.
        Returns (observation, info).
        """
        if obs is not None:
            self._obs = np.array(obs, dtype=np.float32)
        else:
            self._obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._outcome = None
        self._done = False
        return self._obs, {}

    def step(self, action: int):
        """
        Execute action. Outcome must be pre-loaded via set_outcome().

        Returns: (obs, reward, terminated, truncated, info)
        """
        if self._done:
            raise RuntimeError("Environment already done — call reset() first")

        reward = self._compute_reward(action, self._outcome or {})
        self._done = True

        info = {
            "action": action,
            "outcome": self._outcome,
            "reward": reward,
        }
        return self._obs, float(reward), True, False, info

    def set_outcome(self, outcome: dict):
        """
        Pre-load the trade outcome for reward calculation.

        outcome keys:
          pnl_pct      float  — realised P&L as fraction of portfolio (e.g. 0.012)
          max_drawdown float  — worst intra-trade drawdown (fraction, positive)
          volatility   float  — realised vol (std of returns, fraction)
          direction    str    — "long" | "short" | "skip"
        """
        self._outcome = outcome

    def render(self):
        pass

    def close(self):
        pass

    # ─── Reward computation ───────────────────────────────────────────────────

    def _compute_reward(self, action: int, outcome: dict) -> float:
        """
        Compute reward signal from trade outcome.

        Components:
          pnl_pct             — direct return contribution
          sharpe_contribution — scaled to reward consistent winners
          vol_penalty         — penalises volatile outcomes
          tc_penalty          — fixed per-trade cost
          drawdown_penalty    — penalises deep drawdowns
        """
        if not outcome:
            # No outcome info → small negative reward for taking action
            return -_TC_PENALTY if action != 0 else 0.0

        direction = outcome.get("direction", "skip")
        pnl_pct = float(outcome.get("pnl_pct", 0.0))
        max_dd = abs(float(outcome.get("max_drawdown", 0.0)))
        vol = abs(float(outcome.get("volatility", 0.0)))

        # Action vs direction alignment check
        action_dir = {0: "skip", 1: "long", 2: "short"}.get(action, "skip")
        direction_match = (action_dir == direction) or (action_dir == "skip" and direction == "skip")

        if action == 0:
            # Skip action: reward based on opportunity cost
            if direction in ("long", "short") and pnl_pct > 0:
                return -min(pnl_pct, 0.005)  # mild penalty for missed trade
            return 0.0

        if not direction_match:
            # Traded against the actual direction → penalise hard
            return -abs(pnl_pct) - _TC_PENALTY

        # Transaction cost
        tc_penalty = _TC_PENALTY

        # Sharpe-like contribution: reward per unit of realised vol
        sharpe_contrib = 0.0
        if vol > 0:
            sharpe_contrib = np.tanh(pnl_pct / vol) * 0.005
        elif pnl_pct > 0:
            sharpe_contrib = 0.003  # profitable with no measured vol

        # Volatility penalty
        vol_penalty = _VOL_SCALE * max(0.0, vol - 0.005)

        # Drawdown penalty (only if DD exceeds 1%)
        dd_penalty = _DD_SCALE * max(0.0, max_dd - 0.01)

        reward = pnl_pct + sharpe_contrib - vol_penalty - tc_penalty - dd_penalty
        return float(np.clip(reward, -0.10, 0.10))  # clip to ±10%


# ─── Fallback stubs when gymnasium not installed ──────────────────────────────

class _FakeBox:
    def __init__(self, dim):
        self.shape = (dim,)
        self.low = np.full(dim, -1.0, dtype=np.float32)
        self.high = np.full(dim, 1.0, dtype=np.float32)

class _FakeDiscrete:
    def __init__(self, n):
        self.n = n


# ─── Convenience: make Gymnasium-compatible if available ─────────────────────

if _GYM_AVAILABLE:
    ApexTradingEnv.__bases__ = (gym.Env,)
