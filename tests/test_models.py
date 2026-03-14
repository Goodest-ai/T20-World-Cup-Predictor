"""Tests for T20WC prediction models."""

from __future__ import annotations

import numpy as np
import pytest

from t20wc_predictor.backtesting.metrics import brier_score, calibration_error, log_loss
from t20wc_predictor.models.adjustment import PostTossAdjustment
from t20wc_predictor.models.calibration import ProbabilityCalibrator


class TestPostTossAdjustment:
    def test_zero_signals_returns_baseline(self):
        adj = PostTossAdjustment()
        p = adj.adjust(0.6)
        assert abs(p - 0.6) < 0.01

    def test_positive_signal_increases_probability(self):
        adj = PostTossAdjustment()
        adj.coefficients = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        p = adj.adjust(0.5, toss_signal=0.1)
        assert p > 0.5

    def test_tournament_form_signal(self):
        adj = PostTossAdjustment()
        adj.coefficients = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        p = adj.adjust(0.5, tournament_form_signal=0.2)
        assert p > 0.5

    def test_five_coefficients(self):
        adj = PostTossAdjustment()
        assert len(adj.coefficients) == 5
        assert adj.SIGNAL_NAMES == ["toss", "xi", "pitch", "weather", "tournament_form"]

    def test_fit_produces_coefficients(self):
        adj = PostTossAdjustment()
        n = 100
        rng = np.random.RandomState(42)
        baselines = rng.uniform(0.3, 0.7, n)
        toss = rng.randn(n) * 0.1
        xi = rng.randn(n) * 0.1
        pitch = rng.randn(n) * 0.1
        weather = rng.randn(n) * 0.1
        form = rng.randn(n) * 0.1
        outcomes = (rng.uniform(size=n) < baselines).astype(float)

        result = adj.fit(baselines, toss, xi, pitch, weather, form, outcomes)
        assert result["success"]
        assert len(result["coefficients"]) == 5

    def test_adjustment_bounded(self):
        adj = PostTossAdjustment()
        adj.coefficients = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        p = adj.adjust(0.99, toss_signal=1.0, xi_signal=1.0,
                       pitch_signal=1.0, weather_signal=1.0, tournament_form_signal=1.0)
        assert 0 <= p <= 1

    def test_toss_signal_computation(self):
        adj = PostTossAdjustment()
        sig = adj.compute_toss_signal(
            toss_winner="India", toss_decision="field",
            team_1="India", venue_toss_field_win_pct=0.6
        )
        assert sig > 0

        sig2 = adj.compute_toss_signal(
            toss_winner="England", toss_decision="field",
            team_1="India", venue_toss_field_win_pct=0.6
        )
        assert sig2 < 0


class TestCalibrator:
    def test_calibrate_identity(self):
        cal = ProbabilityCalibrator()
        preds = np.array([0.2, 0.4, 0.6, 0.8])
        actual = np.array([0, 0, 1, 1])
        cal.fit(preds, actual)
        calibrated = cal.calibrate(preds)
        assert all(0 <= p <= 1 for p in calibrated)

    def test_uncalibrated_passthrough(self):
        cal = ProbabilityCalibrator()
        raw = np.array([0.3, 0.7])
        result = cal.calibrate(raw)
        np.testing.assert_array_equal(result, raw)


class TestMetrics:
    def test_brier_score_perfect(self):
        pred = np.array([1.0, 0.0, 1.0])
        actual = np.array([1, 0, 1])
        assert brier_score(pred, actual) == 0.0

    def test_brier_score_naive(self):
        pred = np.array([0.5, 0.5, 0.5, 0.5])
        actual = np.array([1, 0, 1, 0])
        assert abs(brier_score(pred, actual) - 0.25) < 1e-10

    def test_log_loss_naive(self):
        pred = np.array([0.5, 0.5])
        actual = np.array([1, 0])
        assert abs(log_loss(pred, actual) - 0.693) < 0.001

    def test_log_loss_perfect(self):
        pred = np.array([0.999, 0.001])
        actual = np.array([1, 0])
        assert log_loss(pred, actual) < 0.01
