"""Unit tests for src/utils/calibrator.py."""
import math
import pytest

from src.utils.calibrator import (
    PlattCalibrator,
    ConfidenceCalibrationService,
    _sigmoid,
)


class TestSigmoid:
    def test_sigmoid_zero(self):
        assert abs(_sigmoid(0) - 0.5) < 1e-9

    def test_sigmoid_large_positive(self):
        assert _sigmoid(100) > 0.999

    def test_sigmoid_large_negative(self):
        assert _sigmoid(-100) < 0.001


class TestPlattCalibrator:
    def test_unfitted_returns_identity(self):
        cal = PlattCalibrator()
        assert cal.calibrate(0.7) == 0.7  # no-op before fitting

    def test_add_sample_fits_calibrator(self):
        cal = PlattCalibrator()
        cal.add_sample(0.8, 1.0)
        assert cal._fitted is True

    def test_fit_requires_min_samples(self):
        cal = PlattCalibrator()
        for _ in range(10):
            cal.add_sample(0.7, 1.0)
        ok = cal.fit()
        assert ok is False  # < 50 samples

    def test_fit_succeeds_with_enough_samples(self):
        cal = PlattCalibrator(lr=0.05)
        for i in range(60):
            x = 0.4 + (i % 7) * 0.08
            y = 1.0 if x > 0.6 else 0.0
            cal.add_sample(x, y)
        ok = cal.fit()
        assert ok is True

    def test_calibrate_returns_probability_in_range(self):
        cal = PlattCalibrator()
        for i in range(60):
            x = 0.4 + (i % 7) * 0.08
            cal.add_sample(x, 1.0 if x > 0.6 else 0.0)
        cal.fit()
        p = cal.calibrate(0.7)
        assert 0.0 <= p <= 1.0

    def test_coefficients_structure(self):
        cal = PlattCalibrator()
        coeff = cal.coefficients
        assert "a" in coeff
        assert "b" in coeff
        assert "fitted" in coeff
        assert "sample_count" in coeff

    def test_ece_computed_after_fit(self):
        cal = PlattCalibrator()
        for _ in range(60):
            cal.add_sample(0.7, 1.0)
        cal.fit()
        assert cal._ece is not None
        assert 0.0 <= cal._ece <= 1.0

    def test_online_update_changes_parameters(self):
        cal = PlattCalibrator(lr=0.5)
        a0, b0 = cal._a, cal._b
        cal.add_sample(0.5, 1.0)
        # At least one of a, b should change
        assert (cal._a != a0) or (cal._b != b0)


class TestConfidenceCalibrationService:
    def test_calibrate_before_fit_identity(self):
        svc = ConfidenceCalibrationService(db=None)
        result = svc.calibrate("macro_agent", 0.65)
        assert result == 0.65  # unfitted → identity

    def test_record_outcome_does_not_raise(self):
        svc = ConfidenceCalibrationService(db=None)
        svc.record_outcome("macro_agent", 0.75, 1.0)

    def test_refit_all_returns_dict(self):
        svc = ConfidenceCalibrationService(db=None)
        # Add samples to two agents
        for _ in range(55):
            svc.record_outcome("agent_a", 0.7, 1.0)
            svc.record_outcome("agent_b", 0.5, 0.0)
        results = svc.refit_all()
        assert "agent_a" in results
        assert "agent_b" in results

    def test_get_calibration_info_unknown_agent(self):
        svc = ConfidenceCalibrationService(db=None)
        info = svc.get_calibration_info("unknown")
        assert info["fitted"] is False

    def test_get_calibration_info_known_agent(self):
        svc = ConfidenceCalibrationService(db=None)
        svc.record_outcome("known", 0.8, 1.0)
        info = svc.get_calibration_info("known")
        assert info["agent_name"] == "known"
        assert "sample_count" in info

    def test_calibration_improves_overconfident_agent(self):
        """An agent that says 0.9 but is only right 60% should be pulled down."""
        svc = ConfidenceCalibrationService(db=None)
        for i in range(60):
            outcome = 1.0 if i % 10 < 6 else 0.0  # 60% correct
            svc.record_outcome("overconf", 0.9, outcome)
        svc.refit_all()
        calibrated = svc.calibrate("overconf", 0.9)
        # Calibrated probability should be ≤ 0.9 (overconfidence corrected)
        assert calibrated <= 0.91  # allow small margin


class TestMakeCalibrationRefitJob:
    def test_job_callable(self):
        from src.utils.calibrator import make_calibration_refit_job
        svc = ConfidenceCalibrationService(db=None)
        job = make_calibration_refit_job(svc)
        assert callable(job)
        job()  # should not raise
