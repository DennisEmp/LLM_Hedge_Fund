"""Walk-Forward Regime Stratification Validator.

Splits a backtest into In-Sample (IS) and Out-of-Sample (OOS) windows,
stratified by HMM-identified regimes.  Flags overfitting when OOS Sharpe
< 50 % of IS Sharpe.

Records results in the RegimeValidationRecord table.

Regimes are identified via a simple 2-state HMM proxy (no external libs):
  - Returns series is smoothed with a 10-day rolling std.
  - High-vol windows → regime "volatile"; low-vol → regime "trending".
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

_ANNUALISE = math.sqrt(252)
_OVERFIT_THRESHOLD = 0.50       # OOS Sharpe must be ≥ 50% of IS Sharpe
_MIN_WINDOW = 30                # minimum number of days per fold
_IS_FRACTION = 0.70             # 70% in-sample, 30% OOS


@dataclass
class OverfitWarning:
    is_sharpe: float
    oos_sharpe: float
    ratio: float
    message: str
    regime_breakdown: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    is_sharpe: float
    oos_sharpe: float
    overfit_warning: Optional[OverfitWarning]
    regime_coverage: dict          # regime → fraction of OOS days
    fold_results: list[dict]       # per-fold IS/OOS Sharpe
    passed: bool
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RegimeValidator:
    """Validates backtest results for overfitting via walk-forward stratification.

    Parameters
    ----------
    db : SQLAlchemy session or None
    n_folds : int — number of walk-forward folds (default 3)
    """

    def __init__(self, db=None, n_folds: int = 3) -> None:
        self._db = db
        self._n_folds = n_folds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        portfolio_values: list[dict],
        backtest_name: str = "unnamed",
    ) -> ValidationResult:
        """Run walk-forward validation on an equity curve.

        Parameters
        ----------
        portfolio_values : list of {'Date': datetime, 'Portfolio Value': float}
        backtest_name : str — label for DB persistence

        Returns
        -------
        ValidationResult
        """
        if len(portfolio_values) < _MIN_WINDOW * 2:
            logger.warning("RegimeValidator: not enough data (%d rows)", len(portfolio_values))
            return ValidationResult(
                is_sharpe=0.0,
                oos_sharpe=0.0,
                overfit_warning=None,
                regime_coverage={},
                fold_results=[],
                passed=True,
            )

        df = pd.DataFrame(portfolio_values)
        df["return"] = df["Portfolio Value"].pct_change().fillna(0.0)
        df["regime"] = self._label_regimes(df["return"])

        fold_results = self._walk_forward(df)
        is_sharpe = float(np.mean([f["is_sharpe"] for f in fold_results if f["is_sharpe"] is not None]))
        oos_sharpe = float(np.mean([f["oos_sharpe"] for f in fold_results if f["oos_sharpe"] is not None]))

        overfit_warning = None
        passed = True
        if is_sharpe > 0.1:  # only flag if IS Sharpe is meaningfully positive
            ratio = oos_sharpe / is_sharpe if is_sharpe != 0 else 0.0
            if ratio < _OVERFIT_THRESHOLD:
                overfit_warning = OverfitWarning(
                    is_sharpe=round(is_sharpe, 3),
                    oos_sharpe=round(oos_sharpe, 3),
                    ratio=round(ratio, 3),
                    message=(
                        f"OOS Sharpe ({oos_sharpe:.3f}) is only "
                        f"{ratio:.0%} of IS Sharpe ({is_sharpe:.3f}) — "
                        "possible regime overfitting detected"
                    ),
                )
                passed = False
                logger.warning("RegimeValidator: %s", overfit_warning.message)

        regime_coverage = (
            df["regime"].value_counts(normalize=True).to_dict()
        )

        result = ValidationResult(
            is_sharpe=round(is_sharpe, 3),
            oos_sharpe=round(oos_sharpe, 3),
            overfit_warning=overfit_warning,
            regime_coverage={k: round(v, 3) for k, v in regime_coverage.items()},
            fold_results=fold_results,
            passed=passed,
        )
        self._persist(backtest_name, result)
        return result

    # ------------------------------------------------------------------
    # Regime labelling (2-state HMM proxy)
    # ------------------------------------------------------------------

    @staticmethod
    def _label_regimes(returns: pd.Series, window: int = 10) -> pd.Series:
        """Label each row as 'trending' or 'volatile' based on rolling volatility."""
        rolling_vol = returns.rolling(window, min_periods=3).std().fillna(returns.std())
        median_vol = rolling_vol.median()
        return rolling_vol.apply(lambda v: "volatile" if v > median_vol else "trending")

    # ------------------------------------------------------------------
    # Walk-forward folding
    # ------------------------------------------------------------------

    def _walk_forward(self, df: pd.DataFrame) -> list[dict]:
        n = len(df)
        fold_size = n // (self._n_folds + 1)
        results = []

        for i in range(self._n_folds):
            is_end = fold_size * (i + 2)
            oos_end = min(is_end + fold_size, n)
            is_df = df.iloc[:is_end]
            oos_df = df.iloc[is_end:oos_end]

            if len(is_df) < _MIN_WINDOW or len(oos_df) < _MIN_WINDOW:
                continue

            results.append({
                "fold": i + 1,
                "is_start": str(is_df.iloc[0]["Date"])[:10],
                "is_end": str(is_df.iloc[-1]["Date"])[:10],
                "oos_start": str(oos_df.iloc[0]["Date"])[:10] if not oos_df.empty else None,
                "oos_end": str(oos_df.iloc[-1]["Date"])[:10] if not oos_df.empty else None,
                "is_sharpe": self._sharpe(is_df["return"]),
                "oos_sharpe": self._sharpe(oos_df["return"]),
                "is_regime_mix": is_df["regime"].value_counts(normalize=True).to_dict(),
                "oos_regime_mix": oos_df["regime"].value_counts(normalize=True).to_dict() if not oos_df.empty else {},
            })

        return results

    @staticmethod
    def _sharpe(returns: pd.Series, rf: float = 0.0434 / 252) -> Optional[float]:
        if len(returns) < 5:
            return None
        excess = returns - rf
        std = float(excess.std())
        if std < 1e-12:
            return None
        return round(_ANNUALISE * float(excess.mean()) / std, 3)

    # ------------------------------------------------------------------
    # DB persistence
    # ------------------------------------------------------------------

    def _persist(self, backtest_name: str, result: ValidationResult) -> None:
        if self._db is None:
            return
        try:
            from app.backend.database.models import RegimeValidationRecord

            row = RegimeValidationRecord(
                backtest_name=backtest_name,
                is_sharpe=result.is_sharpe,
                oos_sharpe=result.oos_sharpe,
                overfit_ratio=(
                    result.overfit_warning.ratio if result.overfit_warning else None
                ),
                overfit_warning=(
                    result.overfit_warning.message if result.overfit_warning else None
                ),
                regime_coverage=result.regime_coverage,
                fold_results=result.fold_results,
                passed=result.passed,
            )
            self._db.add(row)
            self._db.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("RegimeValidator: persist failed: %s", exc)
            if self._db:
                try:
                    self._db.rollback()
                except Exception:
                    pass
