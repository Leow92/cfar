"""Tests for cfar.calibrator — budgeting, recall, advisories, reports, gate."""

from __future__ import annotations

import hashlib
import json

import cfar
import time

import numpy as np
import pytest
from scipy.special import expit

from cfar import (
    CalibrationManifest,
    MultiRouteCalibrator,
    RuntimeGate,
    ThresholdCalibrator,
    ValidationError,
    estimate_threshold,
)

ROUTES = ("intent_router", "guardrail")


def h0(n: int = 2000, seed: int = 11) -> np.ndarray:
    return expit(np.random.default_rng(seed).normal(0.0, 1.0, size=n))


def h1(n: int = 2000, seed: int = 12) -> np.ndarray:
    return expit(np.random.default_rng(seed).normal(3.5, 1.0, size=n))


def make_h0_scores() -> dict[str, np.ndarray]:
    return {"intent_router": h0(seed=11), "guardrail": h0(seed=13)}


class TestMultiRouteCalibrator:
    def test_per_route_target_pfa(self):
        calibrator = MultiRouteCalibrator(
            target_pfa={"intent_router": 0.05, "guardrail": 0.01}
        )
        evidence = calibrator.calibrate(make_h0_scores())
        assert set(evidence.thresholds) == set(ROUTES)
        assert 0.0 < evidence.thresholds["intent_router"] < 1.0
        assert evidence.thresholds["guardrail"] > evidence.thresholds["intent_router"]
        assert evidence.manifest.routes["intent_router"].target_pfa == pytest.approx(0.05)

    def test_scalar_target_pfa_applies_to_all_routes(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        for artifact in evidence.manifest.routes.values():
            assert artifact.target_pfa == pytest.approx(0.05)

    def test_pfa_arguments_are_mutually_exclusive(self):
        with pytest.raises(ValidationError):
            MultiRouteCalibrator(target_pfa=0.05, system_pfa=0.05)
        with pytest.raises(ValidationError):
            MultiRouteCalibrator()

    def test_invalid_pfa_values_rejected(self):
        with pytest.raises(ValidationError):
            MultiRouteCalibrator(target_pfa=0.7)
        with pytest.raises(ValidationError):
            MultiRouteCalibrator(system_pfa=-0.1)

    def test_sidak_family_wise_budget(self):
        evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(make_h0_scores())
        assert evidence.manifest.system_pfa_budget == pytest.approx(0.05)
        expected = 1.0 - (1.0 - 0.05) ** (1.0 / len(ROUTES))
        for artifact in evidence.manifest.routes.values():
            assert artifact.target_pfa == pytest.approx(expected)
        solo = MultiRouteCalibrator(system_pfa=0.05).calibrate({"solo": h0(seed=21)})
        assert solo.manifest.routes["solo"].target_pfa == pytest.approx(0.05)

    def test_h1_recall_matches_manual_computation(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), h1_scores={"intent_router": h1()}
        )
        artifact = evidence.manifest.routes["intent_router"]
        manual = float(np.mean(h1() > artifact.threshold))
        assert artifact.h1_recall == pytest.approx(manual)
        assert artifact.h1_recall > 0.90
        assert not any(
            "recall" in a.lower() for a in evidence.advisories["intent_router"]
        )
        assert evidence.manifest.routes["guardrail"].h1_recall is None

    def test_low_recall_advisory(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"router": h0(seed=31)}, h1_scores={"router": h0(seed=32)}
        )
        assert evidence.manifest.routes["router"].h1_recall < 0.90
        assert any("recall" in a.lower() for a in evidence.advisories["router"])

    def test_ks_advisory_on_misspecified_fit(self):
        rng = np.random.default_rng(41)
        bimodal = np.concatenate(
            [rng.uniform(0.0, 0.35, 2000), rng.uniform(0.65, 1.0, 2000)]
        )
        evidence = MultiRouteCalibrator(
            target_pfa=0.05, method="beta_montecarlo"
        ).calibrate({"bimodal": bimodal})
        assert evidence.manifest.routes["bimodal"].ks_pvalue < 0.05
        assert any("ks" in a.lower() for a in evidence.advisories["bimodal"])

    def test_summary_table(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), h1_scores={"intent_router": h1()}
        )
        text = evidence.summary()
        assert "Route" in text and "Target PFA" in text and "H1 Recall" in text
        for route in ROUTES:
            assert route in text

    def test_manifest_json_roundtrip(self, tmp_path):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        path = evidence.save_manifest(tmp_path / "manifest.json")
        assert path.exists()
        loaded = CalibrationManifest.load(path)
        assert loaded == evidence.manifest
        raw = json.loads(path.read_text())
        assert raw["cfar_version"] == cfar.__version__
        assert raw["system_pfa_budget"] is None
        assert len(raw["routes"]["intent_router"]["h0_quantiles"]) == 101

    def test_export_report_is_self_contained(self, tmp_path):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), h1_scores={"intent_router": h1()}
        )
        path = evidence.export_report(tmp_path / "report.html")
        assert path.exists()
        report = path.read_text()
        assert report.startswith("<!DOCTYPE html>")
        assert "<svg" in report
        assert "intent_router" in report
        assert "</html>" in report
        for forbidden in ("<script", "href=", "src="):
            assert forbidden not in report

    def test_export_report_hashes_prompt_by_default(self, tmp_path):
        prompt = "Grade the risk of this transaction."
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), prompts={"intent_router": prompt}
        )
        report = evidence.export_report(tmp_path / "report.html").read_text()
        assert "Prompt SHA-256" in report
        # the FULL 64-char digest is shown (audit artifact, not truncated)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        assert digest in report
        assert prompt not in report  # raw prompt is opt-in only

    def test_export_report_includes_prompt_when_opted_in(self, tmp_path):
        prompt = "Grade the risk of this transaction."
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), prompts={"intent_router": prompt}
        )
        report = evidence.export_report(
            tmp_path / "report.html", include_prompt=True
        ).read_text()
        assert "Prompt SHA-256" in report
        assert prompt in report


class TestPromptRecording:
    def test_prompt_recorded_per_route(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), prompts={"intent_router": "an intent query"}
        )
        assert evidence.manifest.routes["intent_router"].prompt == "an intent query"
        assert evidence.manifest.routes["guardrail"].prompt is None

    def test_prompt_manifest_roundtrip(self, tmp_path):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), prompts={"intent_router": "an intent query"}
        )
        loaded = CalibrationManifest.load(evidence.save_manifest(tmp_path / "m.json"))
        assert loaded == evidence.manifest
        assert loaded.routes["intent_router"].prompt == "an intent query"

    def test_prompt_defaults_to_none(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        assert all(a.prompt is None for a in evidence.manifest.routes.values())

    def test_unknown_route_prompt_rejected(self):
        with pytest.raises(ValidationError, match="absent from h0_scores"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                make_h0_scores(), prompts={"nope": "x"}
            )

    def test_empty_prompt_rejected(self):
        with pytest.raises(ValidationError, match="non-empty string"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                make_h0_scores(), prompts={"guardrail": "  "}
            )


class TestScorerIdentity:
    def test_identity_recorded_and_verified(self):
        identity = {"intent_router": {"model": "d3-edge", "channel": "verbalized"}}
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), scorer_identity=identity
        )
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.scorer == {"model": "d3-edge", "channel": "verbalized"}
        assert evidence.manifest.routes["guardrail"].scorer is None
        assert evidence.manifest.verify_identity(identity) == []
        mismatches = evidence.manifest.verify_identity(
            {"intent_router": {"model": "other-model"}}
        )
        assert len(mismatches) == 1
        assert "mismatch" in mismatches[0]
        assert "d3-edge" in mismatches[0]

    def test_verify_identity_reports_missing_route_and_unrecorded_key(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        mismatches = evidence.manifest.verify_identity(
            {"nonexistent": {"model": "x"}, "intent_router": {"model": "x"}}
        )
        assert len(mismatches) == 2
        assert any("not present in the manifest" in m for m in mismatches)
        assert any("was not recorded" in m for m in mismatches)

    def test_prompt_hash_auto_recorded_in_identity(self):
        prompt = "Is this email a bill? Answer with a confidence."
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), prompts={"intent_router": prompt}
        )
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.scorer is not None
        assert set(artifact.scorer) == {"prompt_sha256"}
        assert artifact.scorer["prompt_sha256"] == hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()

    def test_identity_survives_manifest_roundtrip(self, tmp_path):
        identity = {"intent_router": {"model": "d3-edge"}}
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), scorer_identity=identity
        )
        loaded = CalibrationManifest.load(evidence.save_manifest(tmp_path / "m.json"))
        assert loaded.verify_identity(identity) == []
        assert loaded.verify_identity({"intent_router": {"model": "changed"}})

    def test_identity_validation(self):
        calibrator = MultiRouteCalibrator(target_pfa=0.05)
        with pytest.raises(ValidationError, match="absent from h0_scores"):
            calibrator.calibrate(make_h0_scores(), scorer_identity={"nope": {"model": "x"}})
        with pytest.raises(ValidationError, match="non-empty"):
            calibrator.calibrate(make_h0_scores(), scorer_identity={"intent_router": {}})
        with pytest.raises(ValidationError, match="non-empty string"):
            calibrator.calibrate(
                make_h0_scores(), scorer_identity={"intent_router": {"model": 3}}
            )

    def test_verify_identity_strict_reports_coverage_gaps(self):
        identity = {
            "intent_router": {"model": "d3-edge", "channel": "prob"},
            "guardrail": {"model": "m2"},
        }
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            make_h0_scores(), scorer_identity=identity
        )
        # partial check: only listed keys compared -> no mismatches
        assert evidence.manifest.verify_identity(
            {"intent_router": {"model": "d3-edge"}}
        ) == []
        # strict: absent route + unchecked key are reported
        strict = evidence.manifest.verify_identity(
            {"intent_router": {"model": "d3-edge"}}, strict=True
        )
        assert len(strict) == 2
        assert any("guardrail" in m and "absent from the expected" in m for m in strict)
        assert any("channel" in m and "not checked" in m for m in strict)
        # strict with complete coverage -> clean
        assert evidence.manifest.verify_identity(identity, strict=True) == []

    def test_prompt_sha256_conflict_rejected(self):
        calibrator = MultiRouteCalibrator(target_pfa=0.05)
        prompt = "the actual prompt"
        correct = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        with pytest.raises(ValidationError, match="prompt_sha256"):
            calibrator.calibrate(
                make_h0_scores(),
                prompts={"intent_router": prompt},
                scorer_identity={"intent_router": {"prompt_sha256": "deadbeef"}},
            )
        # the correct hash is accepted (idempotent)
        evidence = calibrator.calibrate(
            make_h0_scores(),
            prompts={"intent_router": prompt},
            scorer_identity={"intent_router": {"prompt_sha256": correct}},
        )
        assert evidence.manifest.routes["intent_router"].scorer == {
            "prompt_sha256": correct
        }


class TestTailExtrapolation:
    def test_thin_tail_advisory_and_fields(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"intent_router": h0(n=40, seed=11)}
        )
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.tail_extrapolated is False
        assert artifact.model_based is False
        assert artifact.tail_fallback_used is True
        assert 0 <= artifact.n_tail_exceedances < 10
        assert any("EMPIRICAL" in a for a in evidence.advisories["intent_router"])

    def test_tail_fallback_advisory_and_fields(self):
        # requested 5% tail on n=100 -> 0.80-quantile fallback engages;
        # mandatory advisory, requested/actual recorded in the artifact
        evidence = MultiRouteCalibrator(target_pfa=0.05, tail_fraction=0.05).calibrate(
            {"intent_router": h0(n=100, seed=11)}
        )
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.tail_fallback_used is True
        assert artifact.model_based is True
        assert artifact.requested_tail_fraction == pytest.approx(0.05)
        assert artifact.actual_tail_fraction == pytest.approx(0.20, abs=0.01)
        assert artifact.tail_extrapolated is True  # 0.05 < 0.20
        advisories = evidence.advisories["intent_router"]
        assert any("0.80-quantile fallback" in a for a in advisories)
        assert any("WIDER tail" in a for a in advisories)

    def test_normal_tail_extrapolated_without_advisory(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.tail_extrapolated is True
        assert artifact.n_tail_exceedances >= 10
        assert not any("EMPIRICAL" in a for a in evidence.advisories["intent_router"])

    def test_simulated_pfa_alias_on_artifact(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.simulated_pfa == artifact.reference_pfa

    def test_h0_sample_recorded_for_drift_monitor(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(make_h0_scores())
        artifact = evidence.manifest.routes["intent_router"]
        assert artifact.h0_sample is not None
        assert len(artifact.h0_sample) == 2000
        assert artifact.h0_sample == pytest.approx(list(h0(seed=11)))


class TestLegacyManifest:
    def test_pre_0_4_manifest_json_loads(self):
        legacy = {
            "cfar_version": "0.3.1",
            "created_at": "2025-01-01T00:00:00+00:00",
            "system_pfa_budget": None,
            "routes": {
                "intent_router": {
                    "route": "intent_router",
                    "threshold": 0.8,
                    "ci_low": 0.7,
                    "ci_high": 0.9,
                    "target_pfa": 0.05,
                    "simulated_pfa": 0.0512,
                    "method": "evt_montecarlo",
                    "n_samples": 2000,
                    "n_simulations": 100_000,
                    "ks_pvalue": 0.9,
                    "h1_recall": None,
                    "h0_quantiles": [0.1] * 101,
                    "tail_params": {},
                }
            },
        }
        manifest = CalibrationManifest.from_dict(legacy)
        artifact = manifest.routes["intent_router"]
        assert artifact.reference_pfa == pytest.approx(0.0512)
        assert artifact.simulated_pfa == artifact.reference_pfa
        assert artifact.tail_extrapolated is False
        assert artifact.n_tail_exceedances == 0
        assert artifact.scorer is None
        assert artifact.h0_sample is None
        assert artifact.prompt is None


class TestThresholdCalibrator:
    def test_single_route_calibration(self):
        evidence = ThresholdCalibrator(target_pfa=0.05).calibrate(
            h0(seed=51), h1_scores=h1(seed=52)
        )
        assert set(evidence.thresholds) == {ThresholdCalibrator.default_route}
        assert evidence.manifest.routes["default"].h1_recall is not None

    def test_matches_direct_estimator(self):
        scores = h0(seed=53)
        evidence = ThresholdCalibrator(target_pfa=0.05).calibrate(scores)
        direct = estimate_threshold(scores, 0.05)
        assert evidence.thresholds["default"] == pytest.approx(direct.threshold)


class TestRuntimeGate:
    def _evidence(self):
        calibrator = MultiRouteCalibrator(target_pfa={"a": 0.05, "b": 0.05})
        return calibrator.calibrate({"a": h0(seed=61), "b": h0(seed=62)})

    def test_trigger_and_ranking(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta, tb = evidence.thresholds["a"], evidence.thresholds["b"]
        assert gate.evaluate({"a": ta + 0.01, "b": tb + 0.02}) == ["b", "a"]
        assert gate.evaluate({"a": ta - 0.01, "b": tb - 0.01}) == []

    def test_min_margin_filters_runner_ups(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta, tb = evidence.thresholds["a"], evidence.thresholds["b"]
        scores = {"a": ta + 0.001, "b": tb + 0.10}
        assert gate.evaluate(scores, min_margin=0.05) == ["b"]
        assert gate.evaluate(scores, min_margin=0.0) == ["b", "a"]

    def test_unknown_routes_ignored(self):
        gate = RuntimeGate(self._evidence().manifest)
        assert gate.evaluate({"unknown_route": 0.99}) == []

    def test_evaluate_detailed_classifies_every_route(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta = evidence.thresholds["a"]
        report = gate.evaluate_detailed(
            {"a": ta + 0.01, "unknown_route": 0.99}
        )
        assert report.triggered_routes == ["a"]
        assert report.unchecked_calibrated_routes == ["b"]
        assert report.unknown_routes == ["unknown_route"]
        assert report.invalid_routes == []
        assert report.complete is False

    def test_evaluate_detailed_collects_invalid_scores(self):
        gate = RuntimeGate(self._evidence().manifest)
        report = gate.evaluate_detailed({"a": "not-a-number", "b": 0.01})
        assert report.invalid_routes == ["a"]
        assert report.triggered_routes == []
        assert report.complete is False

    def test_evaluate_detailed_complete_when_fully_scored(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta = evidence.thresholds["a"]
        report = gate.evaluate_detailed({"a": ta + 0.01, "b": 0.01})
        assert report.triggered_routes == ["a"]
        assert report.unchecked_calibrated_routes == []
        assert report.unknown_routes == []
        assert report.invalid_routes == []
        assert report.complete is True

    def test_strict_raises_on_unchecked_calibrated_routes(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta = evidence.thresholds["a"]
        with pytest.raises(ValidationError, match="strict"):
            gate.evaluate({"a": ta + 0.01}, strict=True)
        assert gate.evaluate({"a": ta + 0.01, "b": 0.01}, strict=True) == ["a"]

    def test_strict_rejects_unknown_routes(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        ta = evidence.thresholds["a"]
        with pytest.raises(ValidationError, match="absent from the manifest"):
            gate.evaluate({"a": ta + 0.01, "b": 0.01, "mystery": 0.5}, strict=True)
        # non-strict keeps ignoring unknown routes
        assert gate.evaluate({"a": ta + 0.01, "b": 0.01, "mystery": 0.5}) == ["a"]

    def test_invalid_scores_rejected(self):
        gate = RuntimeGate(self._evidence().manifest)
        with pytest.raises(ValidationError):
            gate.evaluate({"a": 1.5})
        with pytest.raises(ValidationError):
            gate.evaluate({"a": float("nan")})
        with pytest.raises(ValidationError):
            gate.evaluate({"a": 0.5}, min_margin=-0.1)

    def test_from_manifest(self, tmp_path):
        evidence = self._evidence()
        path = evidence.save_manifest(tmp_path / "manifest.json")
        gate = RuntimeGate.from_manifest(path)
        ta = evidence.thresholds["a"]
        assert gate.evaluate({"a": ta + 0.01}) == ["a"]

    def test_lookup_latency(self):
        evidence = self._evidence()
        gate = RuntimeGate(evidence.manifest)
        scores = {
            "a": evidence.thresholds["a"] + 0.01,
            "b": evidence.thresholds["b"] + 0.01,
        }
        gate.evaluate(scores)  # warm-up
        iterations = 2000
        start = time.perf_counter()
        for _ in range(iterations):
            gate.evaluate(scores)
        average = (time.perf_counter() - start) / iterations
        assert average < 1e-4  # < 0.1 ms per evaluate() call

class TestScoreContractFields:
    """0.6.0: score_semantics + decision_scope recorded and round-tripped."""

    def test_per_route_semantics_mapping(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(300, seed=1), "b": h0(300, seed=2)},
            score_semantics={"a": "normalized_choice", "b": "cosine"},
        )
        assert evidence.manifest.routes["a"].score_semantics == "normalized_choice"
        assert evidence.manifest.routes["b"].score_semantics == "cosine"

    def test_string_semantics_broadcasts(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(300, seed=1)},
            score_semantics="raw_logodds",
        )
        assert evidence.manifest.routes["a"].score_semantics == "raw_logodds"

    def test_decision_scope_recorded(self):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(300, seed=1)},
            decision_scope="first_action_original_query",
        )
        assert evidence.manifest.decision_scope == "first_action_original_query"

    def test_json_roundtrip(self, tmp_path):
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(300, seed=1)},
            score_semantics="cosine",
            decision_scope="first_action",
        )
        path = evidence.save_manifest(tmp_path / "m.json")
        loaded = CalibrationManifest.load(path)
        assert loaded.routes["a"].score_semantics == "cosine"
        assert loaded.decision_scope == "first_action"

    def test_legacy_manifest_defaults_none(self):
        raw = {
            "cfar_version": "0.5.1",
            "created_at": "2026-01-01T00:00:00+00:00",
            "system_pfa_budget": None,
            "routes": {
                "a": {
                    "route": "a", "threshold": 0.5, "ci_low": 0.4,
                    "ci_high": 0.6, "target_pfa": 0.05,
                    "reference_pfa": 0.05, "method": "empirical",
                    "n_samples": 10, "n_simulations": 0, "ks_pvalue": 1.0,
                    "h1_recall": None, "h0_quantiles": [0.1] * 101,
                    "tail_params": {},
                }
            },
        }
        manifest = CalibrationManifest.from_dict(raw)
        assert manifest.decision_scope is None
        assert manifest.routes["a"].score_semantics is None

    def test_unknown_semantics_route_refuses(self):
        with pytest.raises(ValidationError, match="absent from h0_scores"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                {"a": h0(300, seed=1)},
                score_semantics={"ghost": "cosine"},
            )

    def test_empty_semantics_refuses(self):
        with pytest.raises(ValidationError, match="non-empty"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                {"a": h0(300, seed=1)},
                score_semantics="",
            )

    def test_empty_decision_scope_refuses(self):
        with pytest.raises(ValidationError, match="non-empty"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                {"a": h0(300, seed=1)},
                decision_scope="  ",
            )
