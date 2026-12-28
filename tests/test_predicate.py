"""Tests for cfar.predicate — the one strict threshold operator."""

from __future__ import annotations

import numpy as np
import pytest

from cfar import (
    MultiRouteCalibrator,
    RuntimeGate,
    ValidationError,
    exceeds,
    validate_pfa,
)


@pytest.fixture(scope="module")
def gate() -> RuntimeGate:
    rng = np.random.default_rng(0)
    evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(
        {"a": rng.beta(2, 8, 400), "b": rng.beta(2, 8, 400)}
    )
    return RuntimeGate(evidence.manifest)


class TestPureOperator:
    def test_equality_is_not_exceedance(self) -> None:
        assert exceeds(0.5, 0.5) is False
        assert exceeds(0.500001, 0.5) is True
        assert exceeds(0.499999, 0.5) is False

    def test_scalar_returns_bool(self) -> None:
        result = exceeds(0.7, 0.5)
        assert isinstance(result, bool)

    def test_array_broadcasts(self) -> None:
        scores = np.array([0.4, 0.5, 0.6])
        result = exceeds(scores, 0.5)
        assert result.tolist() == [False, False, True]

    def test_array_threshold_broadcasts(self) -> None:
        scores = np.array([0.1, 0.9])
        thresholds = np.array([0.2, 0.8])
        assert exceeds(scores, thresholds).tolist() == [False, True]

    def test_nan_is_pure_not_exceedance(self) -> None:
        # the pure operator does not validate; NaN comparisons are False
        assert exceeds(float("nan"), 0.5) is False


class TestGateExceeds:
    def test_matches_threshold_semantics(self, gate: RuntimeGate) -> None:
        threshold = gate._thresholds["a"]
        assert gate.exceeds("a", threshold) is False
        assert gate.exceeds("a", np.nextafter(threshold, 1.0)) is True
        assert gate.exceeds("a", np.nextafter(threshold, 0.0)) is False

    def test_unknown_route_refuses(self, gate: RuntimeGate) -> None:
        with pytest.raises(ValidationError, match="not calibrated"):
            gate.exceeds("ghost", 0.5)

    def test_non_numeric_refuses(self, gate: RuntimeGate) -> None:
        with pytest.raises(ValidationError, match="numeric"):
            gate.exceeds("a", "not-a-number")

    def test_out_of_range_refuses(self, gate: RuntimeGate) -> None:
        for bad in (1.5, -0.1, float("inf"), float("nan")):
            with pytest.raises(ValidationError, match="finite"):
                gate.exceeds("a", bad)


class TestCrossPathConsistency:
    def test_evaluate_agrees_with_exceeds(self, gate: RuntimeGate) -> None:
        scores = {"a": 0.999, "b": 0.001}
        triggered = gate.evaluate(scores)
        assert triggered == [
            route for route, score in scores.items() if gate.exceeds(route, score)
        ]

    def test_decide_agrees_with_exceeds(self, gate: RuntimeGate) -> None:
        scores = {"a": 0.999, "b": 0.001}
        decision = gate.decide(scores)
        assert decision.triggered_routes == tuple(
            route for route, score in scores.items() if gate.exceeds(route, score)
        )

    def test_validation_agrees_with_exceeds(self, gate: RuntimeGate) -> None:
        rng = np.random.default_rng(5)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_pfa(gate.manifest, fresh)
        manual = int(
            np.sum([exceeds(fresh[route], gate._thresholds[route]) for route in fresh])
        )
        assert report.routes["a"].n_exceedances == int(
            np.sum(exceeds(fresh["a"], gate._thresholds["a"]))
        )
        assert manual >= report.routes["a"].n_exceedances  # sanity: union >= per-route

    def test_atom_edge_case(self) -> None:
        """A threshold landing exactly on a score atom: strict > means the
        atom's mass is NOT counted — evaluate and validation must agree."""
        h0 = np.array([0.06] * 100 + [0.9] * 10)  # atom at 0.06
        evidence = MultiRouteCalibrator(target_pfa=0.05, method="empirical").calibrate(
            {"a": h0}
        )
        gate = RuntimeGate(evidence.manifest)
        threshold = gate._thresholds["a"]
        # a score exactly at the threshold does not fire anywhere
        assert gate.exceeds("a", threshold) is False
        assert gate.evaluate({"a": threshold}) == []
        # and validation counts it as a non-exceedance
        heldout = {"a": np.full(50, threshold)}
        report = validate_pfa(evidence.manifest, heldout, allow_overlap=True)
        assert report.routes["a"].n_exceedances == 0
