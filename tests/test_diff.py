
from __future__ import annotations

import numpy as np
import pytest

from cfar import (
    CalibrationManifest,
    RouteArtifact,
    ValidationError,
    compare_manifests,
)


def art(
    route: str,
    threshold: float,
    *,
    prompt: str = "Classify the query.",
    scorer: dict | None = None,
    semantics: str = "probability",
    target: float = 0.05,
    method: str = "empirical",
) -> RouteArtifact:
    return RouteArtifact(
        route=route,
        threshold=threshold,
        ci_low=threshold - 0.01,
        ci_high=threshold + 0.01,
        target_pfa=target,
        reference_pfa=target,
        method=method,
        n_samples=500,
        n_simulations=0,
        ks_pvalue=0.5,
        h1_recall=None,
        h0_quantiles=[float(q) / 100 for q in range(101)],
        tail_params={},
        prompt=prompt,
        scorer=scorer or {"model": "m-1", "version": "1.0"},
        score_semantics=semantics,
    )


def manifest(routes: dict, scope: str = "first_action_original_query") -> CalibrationManifest:
    return CalibrationManifest(
        cfar_version="0.7.0",
        created_at="2025-01-01T00:00:00Z",
        system_pfa_budget=None,
        routes=routes,
        decision_scope=scope,
    )


@pytest.fixture
def old() -> CalibrationManifest:
    return manifest({"a": art("a", 0.50), "b": art("b", 0.60)})


@pytest.fixture
def new() -> CalibrationManifest:
    return manifest({"a": art("a", 0.55), "b": art("b", 0.65)})


class TestCompareManifests:
    def test_two_manifest_diff_comparable_both_changed(self, old, new):
        d = compare_manifests(old, new)
        assert d.comparable
        assert d.comparability_reasons == []
        assert d.old_sha256 == old.canonical_sha256()
        assert d.new_sha256 == new.canonical_sha256()
        by = {r.route: r for r in d.routes}
        assert by["a"].status == "changed"
        assert by["b"].status == "changed"
        assert by["a"].threshold_delta == pytest.approx(0.05)
        assert "threshold" in by["a"].changed_fields
        assert "ci" in by["a"].changed_fields
        assert by["a"].old_ci == (0.49, 0.51)
        assert by["a"].new_ci == (0.54, 0.56)
        # no reference scores -> no flip counts, not zero flips
        assert d.decision_flips is None
        assert d.total_decision_flips is None

    def test_identical_manifests_unchanged_same_sha(self, old):
        d = compare_manifests(old, manifest(dict(old.routes)))
        assert d.comparable
        assert all(r.status == "unchanged" for r in d.routes)
        assert all(r.changed_fields == [] for r in d.routes)
        assert d.old_sha256 == d.new_sha256

    def test_decision_flips_manual_verification(self, old, new):
        ref = np.linspace(0.0, 1.0, 101)
        d = compare_manifests(old, new, reference_scores={"a": ref, "b": ref})
        manual_a = int(np.sum((ref > 0.50) != (ref > 0.55)))
        manual_b = int(np.sum((ref > 0.60) != (ref > 0.65)))
        assert d.decision_flips == {"a": manual_a, "b": manual_b}
        assert d.total_decision_flips == manual_a + manual_b
        # strict operator: a score exactly at the old threshold does not
        # flip when the new threshold still excludes it
        assert "no statistical claims" in d.summary()

    def test_flip_count_uses_strict_operator(self, old, new):
        # 0.50 sits AT the old threshold (never an exceedance, strict >);
        # 0.55 sits AT the new threshold (exceeds old, not new)
        ref = np.array([0.50, 0.52, 0.55, 0.60])
        d = compare_manifests(old, new, reference_scores={"a": ref})
        manual = int(np.sum((ref > 0.50) != (ref > 0.55)))
        assert manual == 2  # 0.52 and 0.55 flip (True -> False)
        assert d.decision_flips == {"a": manual}

    def test_prompt_change_breaks_comparability(self, old):
        new_prompt = manifest(
            {"a": art("a", 0.55, prompt="Different prompt."), "b": art("b", 0.65)}
        )
        d = compare_manifests(old, new_prompt)
        assert not d.comparable
        assert any("prompt changed" in r for r in d.comparability_reasons)
        by = {r.route: r for r in d.routes}
        assert "prompt" in by["a"].changed_fields
        assert "prompt" not in by["b"].changed_fields

    def test_route_set_change_reason_and_added_status(self, old):
        grown = manifest(
            {"a": art("a", 0.55), "b": art("b", 0.65), "c": art("c", 0.70)}
        )
        d = compare_manifests(old, grown)
        assert not d.comparable
        assert any("route set changed" in r for r in d.comparability_reasons)
        by = {r.route: r for r in d.routes}
        assert by["c"].status == "added"
        assert by["c"].old_threshold is None
        assert by["c"].new_threshold == 0.70
        assert by["c"].threshold_delta is None

    def test_route_removal_reported(self, old):
        shrunk = manifest({"a": art("a", 0.55)})
        d = compare_manifests(old, shrunk)
        assert not d.comparable
        by = {r.route: r for r in d.routes}
        assert by["b"].status == "removed"
        assert by["b"].new_threshold is None

    def test_estimator_semantics_target_changes_flagged(self, old):
        changed = manifest(
            {
                "a": art("a", 0.55, method="evt_montecarlo"),
                "b": art("b", 0.65, semantics="cosine", target=0.02),
            }
        )
        d = compare_manifests(old, changed)
        assert not d.comparable
        reasons = " ".join(d.comparability_reasons)
        assert "estimator changed" in reasons
        assert "score semantics changed" in reasons
        assert "target PFA changed" in reasons
        by = {r.route: r for r in d.routes}
        assert "method" in by["a"].changed_fields
        assert "score_semantics" in by["b"].changed_fields
        assert "target_pfa" in by["b"].changed_fields

    def test_decision_scope_change_flags_comparability(self, old):
        rescoped = manifest(
            {"a": art("a", 0.55), "b": art("b", 0.65)},
            scope="later_agent_turn",
        )
        d = compare_manifests(old, rescoped)
        assert not d.comparable
        assert any("decision scope changed" in r for r in d.comparability_reasons)

    def test_unknown_reference_route_refuses(self, old, new):
        with pytest.raises(ValidationError, match="absent from one of the manifests"):
            compare_manifests(old, new, reference_scores={"zz": np.array([0.1])})

    def test_empty_reference_scores_refuse(self, old, new):
        with pytest.raises(ValidationError):
            compare_manifests(old, new, reference_scores={})

    def test_non_1d_reference_scores_refuse(self, old, new):
        with pytest.raises(ValidationError):
            compare_manifests(old, new, reference_scores={"a": np.zeros((2, 2))})

    def test_summary_is_deterministic_facts_only(self, old, new):
        text = compare_manifests(old, new).summary()
        assert "deterministic" in text.lower()
        assert "no statistical claims" in text
        assert "old sha256" in text
        assert "comparable: yes" in text
        # the honesty footer forbids the CI-overlap interpretation
        assert "Overlapping or non-overlapping CIs establish nothing" in text

    def test_summary_lists_comparability_reasons(self, old):
        grown = manifest({"a": art("a", 0.55), "b": art("b", 0.65), "c": art("c", 0.7)})
        text = compare_manifests(old, grown).summary()
        assert "comparable: NO" in text
        assert "route set changed" in text
