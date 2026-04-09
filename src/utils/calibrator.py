"""LLM Confidence Calibrator — Platt Scaling.

Maps stated LLM confidence (0–1) to calibrated probability using a logistic
regression model trained on (stated_confidence, actual_outcome) pairs.

Schedule: weekly APScheduler job re-fits the model if ≥ 50 samples exist.

Integration point: called from ``call_llm()`` in src/utils/llm.py to post-process
the confidence field returned by any analyst agent.

Exposes:
  - GET /meta/calibration/{agent_name}  — current calibration coefficients + metrics
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

_MIN_SAMPLES = 50
_MAX_BUFFER = 1000       # max samples kept per agent


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class PlattCalibrator:
    """Platt Scaling calibrator for a single agent.

    Fits a logistic regression: P(correct) = σ(a * stated_conf + b)
    using gradient descent (no external dependencies).

    Parameters
    ----------
    lr : float — learning rate for online updates
    """

    def __init__(self, lr: float = 0.01) -> None:
        self._a: float = 1.0
        self._b: float = 0.0
        self._lr = lr
        self._fitted = False
        self._train_buf: deque[tuple[float, float]] = deque(maxlen=_MAX_BUFFER)
        # Calibration error metrics
        self._ece: Optional[float] = None  # Expected Calibration Error

    def add_sample(self, stated_confidence: float, outcome: float) -> None:
        """Add a training sample (online).

        Parameters
        ----------
        stated_confidence : float — agent's stated confidence (0-1)
        outcome : float — 1.0 if signal was correct, 0.0 otherwise
        """
        self._train_buf.append((stated_confidence, outcome))

        # Online gradient descent update
        z = self._a * stated_confidence + self._b
        p = _sigmoid(z)
        err = outcome - p
        self._a += self._lr * err * stated_confidence
        self._b += self._lr * err
        self._fitted = True

    def fit(self) -> bool:
        """Batch re-fit using all buffered samples (Platt scaling via gradient descent).

        Returns True if fit succeeded (≥ _MIN_SAMPLES available).
        """
        if len(self._train_buf) < _MIN_SAMPLES:
            return False

        samples = list(self._train_buf)
        # 100 epochs
        a, b = self._a, self._b
        lr = self._lr * 0.1  # smaller LR for batch fit
        for _ in range(100):
            grad_a = 0.0
            grad_b = 0.0
            for x, y in samples:
                z = a * x + b
                p = _sigmoid(z)
                err = y - p
                grad_a += err * x
                grad_b += err
            n = len(samples)
            a += lr * grad_a / n
            b += lr * grad_b / n

        self._a = a
        self._b = b
        self._fitted = True
        self._ece = self._compute_ece(samples)
        return True

    def calibrate(self, stated_confidence: float) -> float:
        """Map stated confidence to calibrated probability."""
        if not self._fitted:
            return stated_confidence
        z = self._a * stated_confidence + self._b
        return round(_sigmoid(z), 4)

    @property
    def coefficients(self) -> dict:
        return {
            "a": round(self._a, 4),
            "b": round(self._b, 4),
            "fitted": self._fitted,
            "sample_count": len(self._train_buf),
            "ece": round(self._ece, 4) if self._ece is not None else None,
        }

    def _compute_ece(self, samples: list[tuple[float, float]], n_bins: int = 10) -> float:
        """Expected Calibration Error (ECE)."""
        bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
        for x, y in samples:
            p_cal = self.calibrate(x)
            idx = min(int(p_cal * n_bins), n_bins - 1)
            bins[idx].append((p_cal, y))
        ece = 0.0
        n = len(samples)
        for b in bins:
            if b:
                acc = sum(y for _, y in b) / len(b)
                conf = sum(p for p, _ in b) / len(b)
                ece += (len(b) / n) * abs(acc - conf)
        return ece


class ConfidenceCalibrationService:
    """Manages PlattCalibrator instances for all agents.

    This is the session-level singleton wired into call_llm().
    """

    def __init__(self, db=None) -> None:
        self._db = db
        self._calibrators: dict[str, PlattCalibrator] = defaultdict(PlattCalibrator)

    # ------------------------------------------------------------------
    # Integration with call_llm()
    # ------------------------------------------------------------------

    def calibrate(self, agent_name: str, stated_confidence: float) -> float:
        """Return calibrated confidence for an agent.

        Call this inside call_llm() after extracting the 'confidence' field
        from the LLM response.
        """
        cal = self._calibrators[agent_name]
        return cal.calibrate(stated_confidence)

    def record_outcome(
        self, agent_name: str, stated_confidence: float, outcome: float
    ) -> None:
        """Record a ground-truth outcome for future calibration.

        Parameters
        ----------
        agent_name : str
        stated_confidence : float — original stated confidence (before calibration)
        outcome : float — 1.0 if signal was correct, 0.0 otherwise
        """
        self._calibrators[agent_name].add_sample(stated_confidence, outcome)
        self._persist(agent_name, stated_confidence, outcome)

    # ------------------------------------------------------------------
    # Weekly re-fit job
    # ------------------------------------------------------------------

    def refit_all(self) -> dict[str, bool]:
        """Re-fit all calibrators. Intended for weekly APScheduler job."""
        results = {}
        for name, cal in self._calibrators.items():
            ok = cal.fit()
            results[name] = ok
            if ok:
                logger.info("Calibrator re-fit: %s (ECE=%.4f)", name, cal._ece or 0)
                self._persist_coefficients(name, cal)
        return results

    def get_calibration_info(self, agent_name: str) -> dict:
        """Return calibration coefficients and metrics for an agent."""
        if agent_name not in self._calibrators:
            return {"agent_name": agent_name, "fitted": False, "error": "no data"}
        cal = self._calibrators[agent_name]
        return {"agent_name": agent_name, **cal.coefficients}

    # ------------------------------------------------------------------
    # DB persistence
    # ------------------------------------------------------------------

    def _persist(
        self, agent_name: str, stated_confidence: float, outcome: float
    ) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import CalibrationRecord

            row = CalibrationRecord(
                agent_name=agent_name,
                stated_confidence=stated_confidence,
                outcome=outcome,
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CalibrationService: persist failed: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass

    def _persist_coefficients(self, agent_name: str, cal: PlattCalibrator) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import CalibrationRecord

            row = CalibrationRecord(
                agent_name=agent_name,
                stated_confidence=0.0,  # sentinel for coefficient records
                outcome=-1.0,           # sentinel
                platt_a=cal._a,
                platt_b=cal._b,
                ece=cal._ece,
                sample_count=len(cal._train_buf),
                is_coefficient_row=True,
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("CalibrationService: persist coefficients failed: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass


def make_calibration_refit_job(service: ConfidenceCalibrationService):
    """Return a callable for APScheduler IntervalTrigger(weeks=1)."""

    def _job():
        logger.info("Calibration weekly re-fit job starting...")
        results = service.refit_all()
        fitted = sum(1 for v in results.values() if v)
        logger.info("Calibration re-fit complete: %d/%d agents fitted", fitted, len(results))

    return _job
