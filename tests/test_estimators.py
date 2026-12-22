"""Tests for cfar.estimators — validation, accuracy, determinism, speed."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from cfar import CalibrationError, EstimationResult, ValidationError, estimate_threshold


def beta_scores(n: int = 4000, a: float = 2.0, b: float = 8.0, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).beta(a, b, size=n)


def logit_normal_scores(
    n: int = 4000, mu: float = 0.0, sigma: float = 1.0, seed: int = 7
) -> np.ndarray:
    return expit(np.random.default_rng(seed).normal(mu, sigma, size=n))


class TestValidation:
    def test_too_few_samples(self):
        with pytest.raises(ValidationError):
            estimate_threshold(np.full(29, 0.5), 0.05)

    def test_nan_rejected(self):
        scores = beta_scores()
        scores[0] = np.nan
        with pytest.raises(ValidationError):
            estimate_threshold(scores, 0.05)

    def test_out_of_range_rejected(self):
        scores = beta_scores()
        scores[0] = 1.5
        with pytest.raises(ValidationError):
            estimate_threshold(scores, 0.05)

    def test_pfa_bounds(self):
        scores = beta_scores()
        for bad in (0.0, 0.5, -0.1, 1.0):
            with pytest.raises(ValidationError):
                estimate_threshold(scores, bad)

    def test_unknown_method(self):
        with pytest.raises(ValidationError):
            estimate_threshold(beta_scores(), 0.05, method="gumbel")

    def test_constant_scores_rejected(self):
        with pytest.raises(ValidationError):
            estimate_threshold(np.full(100, 0.42), 0.05)

    def test_2d_rejected(self):
        with pytest.raises(ValidationError):
            estimate_threshold(np.zeros((40, 2)), 0.05)


class TestEmpirical:
    def test_tracks_target_pfa_on_beta_data(self):
        scores = beta_scores()
        result = estimate_threshold(scores, 0.05, method="empirical")
        analytic = stats.beta.ppf(0.95, 2.0, 8.0)
        assert isinstance(result, EstimationResult)
        assert result.method == "empirical"
        assert result.threshold == pytest.approx(analytic, abs=0.02)
        assert result.simulated_pfa == pytest.approx(0.05, abs=0.02)
        assert result.ci_low <= result.threshold <= result.ci_high
        assert result.n_samples == 4000
        assert result.n_simulations == 0
        assert result.ks_pvalue == 1.0
        assert result.tail_params == {}

    def test_extreme_pfa(self):
        scores = beta_scores(n=20000, seed=3)
        result = estimate_threshold(scores, 0.01, method="empirical")
        assert result.threshold == pytest.approx(stats.beta.ppf(0.99, 2.0, 8.0), abs=0.02)


class TestBetaMonteCarlo:
    def test_tracks_target_pfa_on_beta_data(self):
        scores = beta_scores()
        result = estimate_threshold(scores, 0.05, method="beta_montecarlo")
        analytic = stats.beta.ppf(0.95, 2.0, 8.0)
        assert result.method == "beta_montecarlo"
        assert result.threshold == pytest.approx(analytic, abs=0.02)
        assert result.simulated_pfa == pytest.approx(0.05, abs=0.01)
        assert result.tail_params["a"] == pytest.approx(2.0, abs=0.4)
        assert result.tail_params["b"] == pytest.approx(8.0, abs=1.0)
        assert result.ks_pvalue > 0.05
        assert result.n_simulations == 100_000
        assert result.mc_samples.size == 100_000
        assert result.mc_samples.min() >= 0.0
        assert result.mc_samples.max() <= 1.0


class TestEVTMonteCarlo:
    def test_tracks_target_pfa_on_logit_normal_data(self):
        scores = logit_normal_scores()
        result = estimate_threshold(scores, 0.05)
        analytic = expit(stats.norm.ppf(0.95))
        assert result.method == "evt_montecarlo"
        assert result.threshold == pytest.approx(analytic, abs=0.02)
        assert result.simulated_pfa == pytest.approx(0.05, abs=0.01)
        assert set(result.tail_params) == {"xi", "sigma", "u", "tail_fraction"}
        assert 0.0 <= result.ks_pvalue <= 1.0
        assert result.ci_low <= result.ci_high
        assert result.n_simulations == 100_000
        assert result.mc_samples.min() >= 0.0 and result.mc_samples.max() <= 1.0

    def test_threshold_stays_bounded_on_spiky_data(self):
        rng = np.random.default_rng(3)
        scores = np.concatenate([rng.beta(1.5, 8.0, 3500), rng.uniform(0.9, 1.0, 500)])
        result = estimate_threshold(scores, 0.01)
        assert 0.0 < result.threshold <= 1.0
        assert abs(result.simulated_pfa - 0.01) < 0.005

    def test_degenerate_tail_raises(self):
        scores = np.concatenate([np.full(90, 0.1), np.full(10, 0.9)])
        with pytest.raises(CalibrationError):
            estimate_threshold(scores, 0.05)

    def test_fallback_quantile_for_short_tails(self):
        scores = logit_normal_scores(n=40, seed=5)
        result = estimate_threshold(scores, 0.05, n_simulations=2000, n_bootstrap=100)
        assert 0.0 < result.threshold < 1.0

    def test_thin_tail_falls_back_to_empirical_explicitly(self):
        scores = logit_normal_scores(n=40, seed=5)
        result = estimate_threshold(scores, 0.05, n_simulations=2000, n_bootstrap=100)
        assert result.tail_extrapolated is False
        assert 0 <= result.n_tail_exceedances < 10
        assert result.n_simulations == 0
        assert result.tail_params == {}
        assert result.threshold == pytest.approx(float(np.quantile(scores, 0.95)))

    def test_tail_fallback_recorded_not_silent(self):
        # requested 5% tail on n=100 -> 5 exceedances -> 0.80-quantile
        # fallback engages; the wider tail is RECORDED, never silent
        scores = logit_normal_scores(n=100, seed=7)
        result = estimate_threshold(scores, 0.05, tail_fraction=0.05)
        assert result.tail_fallback_used is True
        assert result.requested_tail_fraction == pytest.approx(0.05)
        assert result.actual_tail_fraction == pytest.approx(0.20, abs=0.01)
        assert result.model_based is True
        assert result.tail_extrapolated is True  # 0.05 < 0.20

    def test_no_fallback_when_requested_tail_is_thick_enough(self):
        scores = logit_normal_scores(n=4000, seed=7)
        result = estimate_threshold(scores, 0.05, tail_fraction=0.15)
        assert result.tail_fallback_used is False
        assert result.requested_tail_fraction == pytest.approx(0.15)
        assert result.actual_tail_fraction == pytest.approx(0.15, abs=0.005)

    def test_body_quantile_is_not_extrapolated(self):
        # target_pfa=0.20 with a 10% tail: the quantile lies in the
        # empirical body — the GPD was fitted but did not determine gamma
        scores = logit_normal_scores(seed=9)
        result = estimate_threshold(scores, 0.20, tail_fraction=0.10)
        assert result.model_based is True
        assert result.tail_extrapolated is False
        assert result.tail_fallback_used is False

    def test_beta_separates_model_from_extrapolation(self):
        scores = beta_scores()
        result = estimate_threshold(scores, 0.05, method="beta_montecarlo")
        assert result.model_based is True
        # quantile well inside the observed sample -> not extrapolated
        assert result.tail_extrapolated == (result.threshold > float(scores.max()))
        assert result.tail_extrapolated is False

    def test_empirical_is_not_model_based(self):
        result = estimate_threshold(beta_scores(), 0.05, method="empirical")
        assert result.model_based is False
        assert result.tail_extrapolated is False
        assert result.requested_tail_fraction is None
        assert result.actual_tail_fraction is None
        assert result.tail_fallback_used is False

    def test_normal_tail_records_extrapolation(self):
        result = estimate_threshold(logit_normal_scores(), 0.05)
        assert result.tail_extrapolated is True
        assert result.n_tail_exceedances >= 10
        assert result.model_based is True
        assert result.tail_fallback_used is False

    def test_simulated_pfa_is_deprecated_alias(self):
        result = estimate_threshold(beta_scores(), 0.05, method="empirical")
        assert result.simulated_pfa == result.reference_pfa

    def test_deterministic_given_seed(self):
        scores = logit_normal_scores()
        first = estimate_threshold(scores, 0.05, random_state=123)
        second = estimate_threshold(scores, 0.05, random_state=123)
        assert first.threshold == second.threshold
        assert first.ci_low == second.ci_low
        assert first.ci_high == second.ci_high
        other = estimate_threshold(scores, 0.05, random_state=124)
        assert other.threshold != first.threshold

    def test_accepts_generator_random_state(self):
        scores = logit_normal_scores(n=500, seed=9)
        result = estimate_threshold(scores, 0.05, random_state=np.random.default_rng(0))
        assert 0.0 < result.threshold < 1.0

    def test_calibration_speed(self):
        scores = logit_normal_scores(n=2000, seed=2)
        start = time.perf_counter()
        estimate_threshold(scores, 0.05)
        assert time.perf_counter() - start < 2.0


class TestSaturatedScores:
    """LLM yes/no scorers often saturate: point masses at the [0, 1] bounds.

    Logit-space EVT maps exact 0/1 scores to spikes at +/- 16.1 (clipped at
    1e-7). These tests pin the honest behavior: partial saturation
    calibrates but the tail fit is flagged by the KS advisory; a fully tied
    tail fails loudly instead of producing a silent garbage cutoff.
    """

    def test_evt_partial_saturation_calibrates_with_advisory(self):
        rng = np.random.default_rng(71)
        scores = np.concatenate([rng.uniform(0.0, 0.5, size=450), np.full(50, 1.0)])
        result = estimate_threshold(scores, 0.05)
        assert np.isfinite(result.threshold)
        assert 0.0 < result.threshold <= 1.0
        assert result.simulated_pfa == pytest.approx(0.05, abs=0.02)
        # the GPD tail model cannot fit the boundary spike; the audit must say so
        assert result.ks_pvalue < 0.05

    def test_evt_fully_tied_tail_raises(self):
        rng = np.random.default_rng(72)
        scores = np.concatenate([rng.uniform(0.0, 0.2, size=425), np.full(75, 0.9)])
        with pytest.raises(CalibrationError, match="degenerate tail"):
            estimate_threshold(scores, 0.05)

    def test_empirical_method_handles_saturation(self):
        rng = np.random.default_rng(73)
        scores = np.concatenate([rng.uniform(0.0, 0.5, size=450), np.full(50, 1.0)])
        result = estimate_threshold(scores, 0.05, method="empirical")
        # 10% of the mass sits at 1.0, so the 95th percentile is the boundary
        assert result.threshold == pytest.approx(1.0)
        assert result.simulated_pfa == pytest.approx(0.0, abs=1e-12)
