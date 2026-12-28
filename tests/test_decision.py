"""Tests for cfar.decision — explicit multi-route decision semantics."""

from __future__ import annotations

import numpy as np
import pytest

from cfar import (
    MultiRouteCalibrator,
    RuntimeGate,
    ValidationError,
    summarize_decisions,
)
from cfar.decision import RouteDecision, decide_route


@pytest.fixture(scope="module")
def gate() -> RuntimeGate:
    rng = np.random.default_rng(0)
    evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(
        {"a": rng.beta(2, 8, 400), "b": rng.beta(2, 8, 400)}
    )
    return RuntimeGate(evidence.manifest)


@pytest.fixture(scope="module")
def thresholds(gate: RuntimeGate) -> dict[str, float]:
    return dict(gate._thresholds)


def low(gate: RuntimeGate) -> float:
    return min(gate._thresholds.values()) * 0.5


class TestDecideStates:
    def test_correct_accept(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)}, true_route="a")
        assert d.state == "correct_accept"
        assert d.accepted_route == "a"
        assert d.triggered_routes == ("a",)

    def test_wrong_accept(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)}, true_route="b")
        assert d.state == "wrong_accept"
        assert d.accepted_route == "a"

    def test_abstain_zero(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": low(gate), "b": low(gate)}, true_route="a")
        assert d.state == "abstain_zero"
        assert d.accepted_route is None
        assert d.triggered_routes == ()

    def test_abstain_multiple_exactly_one_policy(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.999}, true_route="a")
        assert d.state == "abstain_multiple"
        assert d.accepted_route is None
        assert set(d.triggered_routes) == {"a", "b"}

    def test_ungraded_accept(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)})
        assert d.state == "accept"
        assert d.true_route is None

    def test_unknown_route_scored_is_uncalibrated(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate), "ghost": 0.9})
        assert d.state == "uncalibrated_route"
        assert d.accepted_route is None

    def test_unchecked_calibrated_route_is_uncalibrated(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999}, true_route="a")
        assert d.state == "uncalibrated_route"

    def test_invalid_score_is_uncalibrated(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": "not-a-number"})
        assert d.state == "uncalibrated_route"
        d = gate.decide({"a": 0.999, "b": 1.5})
        assert d.state == "uncalibrated_route"

    def test_invalid_identity_wins_over_everything(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)}, identity_verified=False)
        assert d.state == "invalid_identity"
        # even uncertifiable inputs report invalid_identity first
        d = gate.decide({"ghost": 0.9}, identity_verified=False)
        assert d.state == "invalid_identity"

    def test_triggered_reported_even_when_uncertifiable(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate), "ghost": 0.9})
        assert d.triggered_routes == ("a",)


class TestPolicies:
    def test_top_one_resolves_multiple(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.99}, policy="top_one", true_route="a")
        assert d.state == "correct_accept"
        assert d.accepted_route == "a"

    def test_top_one_tie_at_top_abstains(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.999}, policy="top_one")
        assert d.state == "abstain_multiple"

    def test_exactly_one_is_the_default(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.999})
        assert d.state == "abstain_multiple"
        assert d.policy == "exactly_one"

    def test_unknown_policy_refuses(self, gate: RuntimeGate) -> None:
        with pytest.raises(ValidationError, match="policy"):
            gate.decide({"a": 0.5, "b": 0.5}, policy="argmax")

    def test_true_route_must_be_calibrated(self, gate: RuntimeGate) -> None:
        with pytest.raises(ValidationError, match="not a calibrated route"):
            gate.decide({"a": 0.5, "b": 0.5}, true_route="ghost")


class TestDecideRouteStandalone:
    def test_standalone_matches_gate(self, thresholds: dict[str, float]) -> None:
        scores = {"a": 0.999, "b": 0.01}
        via_gate = decide_route(thresholds, scores, "a")
        assert via_gate.state == "correct_accept"

    def test_scores_must_be_mapping(self, thresholds: dict[str, float]) -> None:
        with pytest.raises(ValidationError, match="mapping"):
            decide_route(thresholds, [0.5, 0.5])  # type: ignore[arg-type]


class TestSummarizeDecisions:
    def test_graded_batch_metrics(self, gate: RuntimeGate) -> None:
        decisions = [
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="a"),  # correct
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="a"),  # correct
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="b"),  # wrong
            gate.decide({"a": low(gate), "b": low(gate)}, true_route="a"),  # zero
            gate.decide({"a": 0.999, "b": 0.999}, true_route="a"),  # conflict
        ]
        report = summarize_decisions(decisions)
        assert report.n == 5
        assert report.graded is True
        assert report.counts == {
            "abstain_multiple": 1,
            "abstain_zero": 1,
            "correct_accept": 2,
            "wrong_accept": 1,
        }
        assert report.coverage == 3 / 5
        assert report.accepted_precision == 2 / 3
        assert report.wrong_acceptance_rate == 1 / 5
        assert report.abstention_rate == 2 / 5
        assert report.conflict_rate == 1 / 5
        assert report.zero_activation_rate == 1 / 5

    def test_ungraded_batch_withholds_precision(self, gate: RuntimeGate) -> None:
        decisions = [
            gate.decide({"a": 0.999, "b": low(gate)}),
            gate.decide({"a": low(gate), "b": low(gate)}),
        ]
        report = summarize_decisions(decisions)
        assert report.graded is False
        assert report.coverage is None
        assert report.accepted_precision is None
        assert report.wrong_acceptance_rate is None
        assert report.abstention_rate == 0.5

    def test_mixed_batch_is_ungraded(self, gate: RuntimeGate) -> None:
        decisions = [
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="a"),
            gate.decide({"a": 0.999, "b": low(gate)}),
        ]
        report = summarize_decisions(decisions)
        assert report.graded is False
        assert report.coverage is None

    def test_all_abstain_has_no_precision(self, gate: RuntimeGate) -> None:
        decisions = [gate.decide({"a": low(gate), "b": low(gate)}, true_route="a")]
        report = summarize_decisions(decisions)
        assert report.graded is True
        assert report.accepted_precision is None
        assert report.coverage == 0.0

    def test_empty_batch_refuses(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            summarize_decisions([])

    def test_summary_mentions_states(self, gate: RuntimeGate) -> None:
        decisions = [
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="a"),
            gate.decide({"a": 0.999, "b": 0.999}, true_route="a"),
        ]
        text = summarize_decisions(decisions).summary()
        assert "correct_accept" in text
        assert "abstain_multiple" in text
        assert "conflict rate" in text.lower()


class TestDecisionAuditTrail:
    def test_decision_is_immutable(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)}, true_route="a")
        with pytest.raises(Exception):
            d.state = "wrong_accept"  # type: ignore[misc]

    def test_policy_recorded_on_decision(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.99}, policy="top_one")
        assert isinstance(d, RouteDecision)
        assert d.policy == "top_one"


class TestToDict:
    def test_route_decision_to_dict(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": low(gate)}, true_route="a")
        assert isinstance(d, RouteDecision)
        raw = d.to_dict()
        assert raw == {
            "state": "correct_accept",
            "accepted_route": "a",
            "triggered_routes": ["a"],
            "policy": "exactly_one",
            "true_route": "a",
        }
        # triggered_routes is a tuple on the object, a list in the dict
        assert isinstance(d.triggered_routes, tuple)
        assert isinstance(raw["triggered_routes"], list)

    def test_route_decision_to_dict_abstain(self, gate: RuntimeGate) -> None:
        d = gate.decide({"a": 0.999, "b": 0.999}, true_route="a")
        raw = d.to_dict()
        assert raw["state"] == "abstain_multiple"
        assert raw["accepted_route"] is None
        # triggered routes are reported even for abstaining decisions
        assert set(raw["triggered_routes"]) == {"a", "b"}
        assert raw["true_route"] == "a"

    def test_decision_to_dict_is_json_ready(self, gate: RuntimeGate) -> None:
        import json

        d = gate.decide({"a": 0.999, "b": low(gate)}, true_route="a")
        text = json.dumps({"decision": d.to_dict()})
        assert json.loads(text)["decision"]["state"] == "correct_accept"

    def test_report_to_dict_round_trip(self, gate: RuntimeGate) -> None:
        import json

        decisions = [
            gate.decide({"a": 0.999, "b": low(gate)}, true_route="a"),
            gate.decide({"a": 0.999, "b": 0.999}, true_route="a"),
            gate.decide({"a": low(gate), "b": low(gate)}, true_route="a"),
        ]
        report = summarize_decisions(decisions)
        raw = report.to_dict()
        assert raw["n"] == 3
        assert raw["graded"] is True
        assert raw["counts"] == {
            "correct_accept": 1,
            "abstain_multiple": 1,
            "abstain_zero": 1,
        }
        assert raw["coverage"] == pytest.approx(1 / 3)
        assert raw["accepted_precision"] == pytest.approx(1.0)
        assert raw["wrong_acceptance_rate"] == pytest.approx(0.0)
        assert raw["abstention_rate"] == pytest.approx(2 / 3)
        assert raw["conflict_rate"] == pytest.approx(1 / 3)
        assert raw["zero_activation_rate"] == pytest.approx(1 / 3)
        # JSON-ready end to end
        json.dumps(raw)
