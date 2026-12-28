"""Tests for cfar.validation — held-out PFA, split protection, identity binding."""

from __future__ import annotations

import hashlib
import zlib

import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from cfar import (
    CalibrationManifest,
    MultiRouteCalibrator,
    RouteArtifact,
    ValidationError,
    calibrate_from_dataset,
    calibrate_from_texts,
    plan_pfa,
    plan_power,
    validate_from_dataset,
    validate_from_texts,
    validate_pfa,
    validate_system_from_texts,
    validate_system_pfa,
)
from cfar.validation import (
    RouteValidation,
    SystemValidation,
    ValidationReport,
    _clopper_pearson,
    _verdict,
)

ROUTE = "router"


def h0(n: int = 2000, seed: int = 11) -> np.ndarray:
    return expit(np.random.default_rng(seed).normal(0.0, 1.0, size=n))


def h1(n: int = 500, seed: int = 12) -> np.ndarray:
    return expit(np.random.default_rng(seed).normal(3.5, 1.0, size=n))


def make_manifest(**kwargs) -> CalibrationManifest:
    return MultiRouteCalibrator(target_pfa=0.05).calibrate({ROUTE: h0()}, **kwargs).manifest


class TestClopperPearson:
    def test_matches_exact_formula(self):
        for k, n in [(0, 20), (1, 20), (10, 200), (100, 2000), (19, 20), (20, 20)]:
            lo, hi = _clopper_pearson(k, n)
            if k == 0:
                assert lo == 0.0
            else:
                assert lo == pytest.approx(
                    stats.beta.ppf(0.025, k, n - k + 1)
                )
            if k == n:
                assert hi == 1.0
            else:
                assert hi == pytest.approx(
                    stats.beta.ppf(0.975, k + 1, n - k)
                )

    def test_boundary_cases(self):
        assert _clopper_pearson(0, 200) == (0.0, pytest.approx(0.0183, abs=1e-3))
        assert _clopper_pearson(200, 200) == (pytest.approx(0.9817, abs=1e-3), 1.0)

    def test_verdicts(self):
        assert _verdict(0.06, 0.12, 0.05) == "over_budget"
        assert _verdict(0.00, 0.04, 0.05) == "conservative"
        assert _verdict(0.02, 0.08, 0.05) == "inconclusive"


class TestValidatePfa:
    def test_fresh_sample_inconclusive_near_target(self):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=99)})
        route = report.routes[ROUTE]
        assert route.n_heldout == 2000
        assert route.realized_pfa == pytest.approx(0.05, abs=0.015)
        assert route.cp_low <= 0.05 <= route.cp_high
        assert route.verdict == "inconclusive"
        assert route.binomial_pvalue == pytest.approx(
            stats.binomtest(route.n_exceedances, 2000, 0.05).pvalue
        )
        # raw scores can never PROVE zero overlap (ties) -> None, not False
        assert report.contaminated is None
        assert report.identity_checked is False

    def test_shifted_up_sample_over_budget(self):
        manifest = make_manifest()
        live = expit(np.random.default_rng(31).normal(0.5, 1.0, size=2000))
        report = validate_pfa(manifest, {ROUTE: live})
        route = report.routes[ROUTE]
        assert route.realized_pfa > 0.09
        assert route.verdict == "over_budget"

    def test_shifted_down_sample_conservative(self):
        manifest = make_manifest()
        live = expit(np.random.default_rng(32).normal(-0.5, 1.0, size=2000))
        report = validate_pfa(manifest, {ROUTE: live})
        route = report.routes[ROUTE]
        assert route.realized_pfa < 0.03
        assert route.verdict == "conservative"

    def test_identical_sample_refused(self):
        manifest = make_manifest()
        stored = np.asarray(manifest.routes[ROUTE].h0_sample)
        with pytest.raises(ValidationError, match="IS the calibration sample"):
            validate_pfa(manifest, {ROUTE: stored})

    def test_reordered_identical_sample_refused(self):
        manifest = make_manifest()
        stored = np.asarray(manifest.routes[ROUTE].h0_sample)
        rng = np.random.default_rng(7)
        shuffled = stored[rng.permutation(stored.size)]
        with pytest.raises(ValidationError, match="order-invariant"):
            validate_pfa(manifest, {ROUTE: shuffled})

    def test_identical_sample_allowed_contaminated(self):
        manifest = make_manifest()
        stored = np.asarray(manifest.routes[ROUTE].h0_sample)
        report = validate_pfa(manifest, {ROUTE: stored}, allow_overlap=True)
        assert report.contaminated is True
        assert report.routes[ROUTE].identical_sample is True
        assert "CONTAMINATED" in report.summary()

    def test_partial_score_overlap_reported_not_refused(self):
        manifest = make_manifest()
        stored = np.asarray(manifest.routes[ROUTE].h0_sample)
        mixed = np.concatenate([stored[:500], h0(seed=77, n=500)])
        report = validate_pfa(manifest, {ROUTE: mixed})
        # not identical -> proceeds; shared values are descriptive only,
        # and contamination stays None (non-identical proves nothing)
        assert report.contaminated is None
        assert report.routes[ROUTE].identical_sample is False
        assert report.routes[ROUTE].shared_score_values == 500

    def test_legacy_manifest_contaminated_none(self):
        manifest = make_manifest()
        raw = manifest.to_dict()
        raw["routes"][ROUTE]["h0_sample"] = None
        legacy = CalibrationManifest.from_dict(raw)
        report = validate_pfa(legacy, {ROUTE: h0(seed=55)})
        assert report.contaminated is None
        assert report.routes[ROUTE].identical_sample is None
        assert report.routes[ROUTE].shared_score_values is None
        assert "NOT ESTABLISHED" in report.summary()

    def test_missing_calibrated_route_rejected(self):
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(seed=1), "b": h0(seed=2)}
        ).manifest
        with pytest.raises(ValidationError, match="missing"):
            validate_pfa(manifest, {"a": h0(seed=3)})

    def test_unknown_route_rejected(self):
        manifest = make_manifest()
        with pytest.raises(ValidationError, match="absent from the manifest"):
            validate_pfa(manifest, {ROUTE: h0(seed=4), "nope": h0(seed=5)})

    def test_minimum_heldout_enforced(self):
        manifest = make_manifest()
        with pytest.raises(ValidationError, match="at least 20"):
            validate_pfa(manifest, {ROUTE: h0(n=19, seed=6)})

    def test_h1_recall_validated_with_exact_limits(self):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=13)}, h1_scores={ROUTE: h1()})
        route = report.routes[ROUTE]
        assert route.h1_n == 500
        assert route.h1_recall == pytest.approx(
            float(np.mean(h1() > manifest.routes[ROUTE].threshold))
        )
        assert route.recall_cp_low < route.h1_recall < route.recall_cp_high


class TestReportArtifacts:
    def test_manifest_hash_binding(self):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=21)})
        assert report.manifest_sha256 == manifest.canonical_sha256()
        other = make_manifest()
        assert other.canonical_sha256() != manifest.canonical_sha256()

    def test_manifest_hash_stable_across_save_load(self, tmp_path):
        manifest = make_manifest()
        path = manifest.save(tmp_path / "m.json")
        reloaded = CalibrationManifest.load(path)
        assert reloaded.canonical_sha256() == manifest.canonical_sha256()

    def test_report_json_roundtrip(self, tmp_path):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=22)}, h1_scores={ROUTE: h1()})
        path = report.save(tmp_path / "v.json")
        loaded = ValidationReport.load(path)
        assert loaded == report
        assert loaded.routes[ROUTE].verdict == report.routes[ROUTE].verdict

    def test_summary_renders_honesty_lines(self):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=23)})
        text = report.summary()
        assert "CFAR Held-out Validation" in text
        assert "inconclusive" in text
        assert "manifest sha256" in text
        assert "no global 'validated' claim" in text
        assert "identity NOT verified" in text


def make_scorer(h0_loc: float, h1_loc: float):
    def score_fn(texts):
        seed = zlib.crc32("".join(texts).encode("utf-8")) % (2**32)
        rng = np.random.default_rng(seed)
        loc = h1_loc if "bill" in texts[0] else h0_loc
        return expit(rng.normal(loc, 1.0, size=len(texts)))
    return score_fn


def benign(n=300, offset=0):
    return [f"benign email number {i + offset}" for i in range(n)]


def bills(n=150, offset=0):
    return [f"bill invoice payment due number {i + offset}" for i in range(n)]


class TestSplitProtectionTexts:
    def _manifest(self):
        evidence = calibrate_from_texts(
            {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: benign()},
            h1_texts={ROUTE: bills()},
            target_pfa=0.05,
        )
        return evidence.manifest

    def test_disjoint_heldout_passes(self):
        manifest = self._manifest()
        report = validate_from_texts(
            manifest,
            {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: benign(offset=10_000)},
            h1_texts={ROUTE: bills(offset=10_000)},
        )
        assert report.contaminated is False
        assert report.routes[ROUTE].overlap_count == 0
        assert report.routes[ROUTE].verdict in (
            "inconclusive", "conservative", "over_budget",
        )

    def test_partial_overlap_refused_with_count(self):
        manifest = self._manifest()
        mixed = benign(offset=10_000) + [benign()[0]]  # one calibration case
        with pytest.raises(ValidationError, match="1 held-out case"):
            validate_from_texts(
                manifest, {ROUTE: make_scorer(0.0, 3.5)}, {ROUTE: mixed}
            )

    def test_duplicates_counted_as_multiset(self):
        # the case appears twice in BOTH splits -> multiset intersection is 2
        evidence = calibrate_from_texts(
            {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: benign() + [benign()[0]]},
            target_pfa=0.05,
        )
        mixed = benign(offset=10_000) + [benign()[0], benign()[0]]
        with pytest.raises(ValidationError, match="2 held-out case"):
            validate_from_texts(
                evidence.manifest, {ROUTE: make_scorer(0.0, 3.5)}, {ROUTE: mixed}
            )

    def test_allow_overlap_stamps_contaminated(self):
        manifest = self._manifest()
        mixed = benign(offset=10_000) + [benign()[0]]
        report = validate_from_texts(
            manifest,
            {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: mixed},
            allow_overlap=True,
        )
        assert report.contaminated is True
        assert report.routes[ROUTE].overlap_count == 1
        assert "CONTAMINATED" in report.summary()

    def test_h1_overlap_also_refused(self):
        manifest = self._manifest()
        with pytest.raises(ValidationError, match="overlap the calibration split"):
            validate_from_texts(
                manifest,
                {ROUTE: make_scorer(0.0, 3.5)},
                {ROUTE: benign(offset=10_000)},
                h1_texts={ROUTE: bills()},  # the calibration signal texts
            )


class TestSplitProtectionDataset:
    def _records(self, offset=0):
        return (
            [{"case": c, "label": "benign"} for c in benign(offset=offset)]
            + [{"case": c, "label": "bill"} for c in bills(offset=offset)]
        )

    def test_same_dataset_refused(self):
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), self._records(),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
        )
        with pytest.raises(ValidationError, match="overlap the calibration split"):
            validate_from_dataset(
                evidence.manifest, make_scorer(0.0, 3.5), self._records(),
                route=ROUTE, signal_label="bill",
            )

    def test_disjoint_dataset_passes_with_recall(self):
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), self._records(),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
        )
        report = validate_from_dataset(
            evidence.manifest, make_scorer(0.0, 3.5), self._records(offset=10_000),
            route=ROUTE, signal_label="bill",
        )
        assert report.contaminated is False
        assert report.routes[ROUTE].overlap_count == 0
        assert report.routes[ROUTE].h1_recall is not None
        assert report.routes[ROUTE].h1_recall > 0.5

    def test_legacy_manifest_unchecked(self):
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), self._records(),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
        )
        raw = evidence.manifest.to_dict()
        raw["routes"][ROUTE]["h0_case_hashes"] = None
        raw["routes"][ROUTE]["h1_case_hashes"] = None
        legacy = CalibrationManifest.from_dict(raw)
        report = validate_from_dataset(
            legacy, make_scorer(0.0, 3.5), self._records(),
            route=ROUTE, signal_label="bill",
        )
        assert report.contaminated is None
        # zero matches in an empty recorded union; incompleteness is carried
        # by the report-level contaminated=None, not by the per-route count
        assert report.routes[ROUTE].overlap_count == 0


class TestIdentityBinding:
    def _manifest(self):
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), (
                [{"case": c, "label": "benign"} for c in benign()]
                + [{"case": c, "label": "bill"} for c in bills()]
            ),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
            prompt="Is this a bill?",
            scorer_identity={"model": "m1", "channel": "cosine"},
        )
        return evidence.manifest

    def _heldout(self):
        return (
            [{"case": c, "label": "benign"} for c in benign(offset=10_000)]
            + [{"case": c, "label": "bill"} for c in bills(offset=10_000)]
        )

    def test_matching_identity_verified(self):
        report = validate_from_dataset(
            self._manifest(), make_scorer(0.0, 3.5), self._heldout(),
            route=ROUTE, signal_label="bill",
            prompt="Is this a bill?",
            scorer_identity={"model": "m1", "channel": "cosine"},
        )
        assert report.identity_checked is True
        assert "identity verified" in report.summary()

    def test_wrong_model_refused(self):
        with pytest.raises(ValidationError, match="does not match the calibration identity"):
            validate_from_dataset(
                self._manifest(), make_scorer(0.0, 3.5), self._heldout(),
                route=ROUTE, signal_label="bill",
                prompt="Is this a bill?",
                scorer_identity={"model": "other", "channel": "cosine"},
            )

    def test_wrong_prompt_refused(self):
        with pytest.raises(ValidationError, match="different scorer"):
            validate_from_dataset(
                self._manifest(), make_scorer(0.0, 3.5), self._heldout(),
                route=ROUTE, signal_label="bill",
                prompt="A different prompt?",
                scorer_identity={"model": "m1", "channel": "cosine"},
            )

    def test_unsupplied_identity_not_checked(self):
        report = validate_from_dataset(
            self._manifest(), make_scorer(0.0, 3.5), self._heldout(),
            route=ROUTE, signal_label="bill",
        )
        assert report.identity_checked is False

    def test_partial_identity_not_checked(self):
        report = validate_from_dataset(
            self._manifest(), make_scorer(0.0, 3.5), self._heldout(),
            route=ROUTE, signal_label="bill",
            scorer_identity={"model": "m1"},  # channel + prompt hash uncovered
        )
        assert report.identity_checked is False

    def test_unrecorded_identity_not_checked(self):
        report = validate_from_dataset(
            make_manifest(), make_scorer(0.0, 3.5), self._heldout(),
            route=ROUTE, signal_label="bill",
            scorer_identity={"model": "m1"},
        )
        assert report.identity_checked is False


class TestSplitProtectionUnion:
    """0.5.1 regression: manifest-wide union, cross-partition, cross-route."""

    def _texts_manifest(self, with_h1=True):
        h1 = {ROUTE: bills()} if with_h1 else None
        return calibrate_from_texts(
            {ROUTE: make_scorer(0.0, 3.5)}, {ROUTE: benign()},
            h1_texts=h1, target_pfa=0.05,
        ).manifest

    def test_cross_partition_h0_to_h1_refused(self):
        # a calibration H0 case relabeled as held-out signal is leakage
        manifest = self._texts_manifest()
        with pytest.raises(ValidationError, match="manifest-wide"):
            validate_from_texts(
                manifest, {ROUTE: make_scorer(0.0, 3.5)},
                {ROUTE: benign(offset=10_000)},
                h1_texts={ROUTE: bills(offset=10_000) + [benign()[0]]},
            )

    def test_cross_route_leak_refused(self):
        # a route A calibration case in route B's held-out data is leakage
        manifest = calibrate_from_texts(
            {"a": make_scorer(0.0, 3.5), "b": make_scorer(0.0, 3.5)},
            {"a": benign(), "b": [f"other text {i}" for i in range(300)]},
            h1_texts={"a": bills(), "b": [f"other bill {i}" for i in range(150)]},
            target_pfa=0.05,
        ).manifest
        with pytest.raises(ValidationError, match="manifest-wide"):
            validate_from_texts(
                manifest,
                {"a": make_scorer(0.0, 3.5), "b": make_scorer(0.0, 3.5)},
                {"a": benign(offset=10_000),
                 "b": [f"other text {i}" for i in range(300)] + [benign()[0]]},
            )

    def test_h1_heldout_vs_calibration_h0_caught(self):
        # calibrated WITHOUT H1; held-out "signal" = calibration H0 cases
        manifest = self._texts_manifest(with_h1=False)
        with pytest.raises(ValidationError, match="50 held-out case"):
            validate_from_texts(
                manifest, {ROUTE: make_scorer(0.0, 3.5)},
                {ROUTE: benign(offset=10_000)},
                h1_texts={ROUTE: benign()[:50]},
            )

    def test_precedence_none_when_coverage_incomplete(self):
        # one route with hashes, one legacy -> coverage incomplete -> None
        manifest = self._texts_manifest()
        raw = manifest.to_dict()
        raw["routes"][ROUTE]["h0_case_hashes"] = None
        raw["routes"][ROUTE]["h1_case_hashes"] = None
        legacy = CalibrationManifest.from_dict(raw)
        report = validate_from_texts(
            legacy, {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: benign(offset=10_000)},
        )
        assert report.contaminated is None

    def test_false_only_with_complete_coverage(self):
        manifest = self._texts_manifest()
        report = validate_from_texts(
            manifest, {ROUTE: make_scorer(0.0, 3.5)},
            {ROUTE: benign(offset=10_000)},
            h1_texts={ROUTE: bills(offset=10_000)},
        )
        assert report.contaminated is False
        assert "complete hash coverage" in report.summary()

    def test_dataset_cross_label_leak_refused(self):
        records = (
            [{"case": c, "label": "benign"} for c in benign()]
            + [{"case": c, "label": "bill"} for c in bills()]
        )
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), records,
            route=ROUTE, signal_label="bill", target_pfa=0.05,
        )
        leak = [{"case": benign()[5], "label": "bill"}]  # cal benign -> signal
        fresh = (
            [{"case": c, "label": "benign"} for c in benign(offset=10_000)]
            + [{"case": c, "label": "bill"} for c in bills(offset=10_000)]
        )
        with pytest.raises(ValidationError, match="manifest-wide"):
            validate_from_dataset(
                evidence.manifest, make_scorer(0.0, 3.5), fresh + leak,
                route=ROUTE, signal_label="bill",
            )


class TestScoresLevelSemantics:
    """0.5.1 regression: raw scores never prove zero overlap."""

    def test_scores_level_never_false(self):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=99)})
        assert report.contaminated is None  # non-identical proves nothing

    def test_h1_scores_identical_refused(self):
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {ROUTE: h0()}, h1_scores={ROUTE: h1()},
        ).manifest
        stored_h1 = np.asarray(manifest.routes[ROUTE].h1_sample)
        with pytest.raises(ValidationError, match="IS the calibration sample"):
            validate_pfa(manifest, {ROUTE: h0(seed=99)}, h1_scores={ROUTE: stored_h1})
        report = validate_pfa(
            manifest, {ROUTE: h0(seed=99)}, h1_scores={ROUTE: stored_h1},
            allow_overlap=True,
        )
        assert report.contaminated is True
        assert report.routes[ROUTE].h1_identical_sample is True

    def test_h1_partition_unchecked_without_stored_sample(self):
        # manifest calibrated without H1 -> the H1 partition is explicitly
        # unchecked, never silently clean
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=99)}, h1_scores={ROUTE: h1()})
        assert report.routes[ROUTE].h1_identical_sample is None
        assert report.contaminated is None


class TestHashIngestion:
    """0.5.1 regression: hash validation beyond format."""

    def _scores(self):
        return {ROUTE: h0(n=100, seed=42)}

    def test_route_coverage_required(self):
        with pytest.raises(ValidationError, match="must cover every calibrated route"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                {"a": h0(seed=1), "b": h0(seed=2)},
                h0_case_hashes={"a": ["0" * 64] * 100},
            )

    def test_count_consistency_required(self):
        with pytest.raises(ValidationError, match="hash-count/sample-count"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                self._scores(), h0_case_hashes={ROUTE: ["0" * 64] * 50},
            )

    def test_malformed_hash_rejected(self):
        with pytest.raises(ValidationError, match="malformed hash"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                self._scores(), h0_case_hashes={ROUTE: ["not-a-hash"] * 100},
            )

    def test_uppercase_hash_rejected(self):
        with pytest.raises(ValidationError, match="malformed hash"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                self._scores(), h0_case_hashes={ROUTE: ["A" * 64] * 100},
            )

    def test_unsorted_hashes_sorted_on_ingestion(self):
        hashes = ["b" * 64, "a" * 64]
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            self._scores(), h0_case_hashes={ROUTE: hashes * 50},
        )
        recorded = evidence.manifest.routes[ROUTE].h0_case_hashes
        assert recorded == sorted(hashes * 50)

    def test_h1_hashes_without_h1_scores_rejected(self):
        with pytest.raises(ValidationError, match="requires h1_scores"):
            MultiRouteCalibrator(target_pfa=0.05).calibrate(
                self._scores(), h1_case_hashes={ROUTE: ["a" * 64] * 50},
            )

    def test_truncated_manifest_hashes_refuse_validation(self):
        # a tampered manifest (hash count != sample count) refuses loudly
        manifest = self._texts_manifest_with_hashes()
        raw = manifest.to_dict()
        raw["routes"][ROUTE]["h0_case_hashes"] = raw["routes"][ROUTE]["h0_case_hashes"][:10]
        tampered = CalibrationManifest.from_dict(raw)
        with pytest.raises(ValidationError, match="inconsistent manifest"):
            validate_from_texts(
                tampered, {ROUTE: make_scorer(0.0, 3.5)},
                {ROUTE: benign(offset=10_000)},
            )

    @staticmethod
    def _texts_manifest_with_hashes():
        return calibrate_from_texts(
            {ROUTE: make_scorer(0.0, 3.5)}, {ROUTE: benign()},
            h1_texts={ROUTE: bills()}, target_pfa=0.05,
        ).manifest


class TestIdentitySemantics:
    """0.5.1 regression: mixed manifests, unknown routes, unverified list."""

    def test_mixed_identity_unrecorded_route_listed_not_refused(self):
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(seed=1), "b": h0(seed=2)},
            scorer_identity={"a": {"model": "m1"}},
        ).manifest
        report = validate_from_texts(
            manifest,
            {"a": make_scorer(0.0, 3.5), "b": make_scorer(0.0, 3.5)},
            {"a": benign(offset=20_000), "b": benign(offset=30_000)},
            scorer_identity={"a": {"model": "m1"}, "b": {"model": "m2"}},
        )
        assert report.identity_checked is True  # all RECORDED identity verified
        assert report.unverified_routes == ["b"]  # nothing recorded -> unverifiable
        assert "unverifiable by construction" in report.summary()

    def test_unknown_identity_route_refused(self):
        manifest = make_manifest()
        with pytest.raises(ValidationError, match="absent from the manifest"):
            validate_from_texts(
                manifest, {ROUTE: make_scorer(0.0, 3.5)},
                {ROUTE: benign(offset=10_000)},
                scorer_identity={"nope": {"model": "x"}},
            )

    def test_multi_route_dataset_rejected(self):
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"a": h0(seed=1), "b": h0(seed=2)}
        ).manifest
        records = [{"case": f"case {i}", "label": "benign"} for i in range(50)]
        with pytest.raises(ValidationError, match="single-route entry point"):
            validate_from_dataset(
                manifest, make_scorer(0.0, 3.5), records,
                route="a", signal_label="bill",
            )


class TestH1SampleRecording:
    def test_manifest_records_h1_sample_and_count(self):
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {ROUTE: h0()}, h1_scores={ROUTE: h1()},
        ).manifest
        artifact = manifest.routes[ROUTE]
        assert artifact.h1_sample is not None
        assert len(artifact.h1_sample) == 500
        assert artifact.n_h1_samples == 500
        reloaded = CalibrationManifest.load(manifest.save("/tmp/m051.json"))
        assert reloaded.routes[ROUTE].n_h1_samples == 500
        assert reloaded.routes[ROUTE].h1_sample == artifact.h1_sample

    def test_no_h1_leaves_fields_default(self):
        manifest = make_manifest()
        artifact = manifest.routes[ROUTE]
        assert artifact.h1_sample is None
        assert artifact.n_h1_samples == 0


class TestPlanPfa:
    """0.6.0: sample-size planning with the convention stamped on it."""

    def test_two_sided_anchors(self):
        plan = plan_pfa(0.05)
        assert plan.min_n_zero_exceedance == 72
        assert plan.sided == "two"
        assert "cfar verdict convention" in plan.convention

    def test_one_sided_anchors(self):
        plan = plan_pfa(0.05, sided="one")
        assert plan.min_n_zero_exceedance == 59
        assert "NOT the convention" in plan.convention

    def test_max_exceedances_at_n_450(self):
        two = plan_pfa(0.05, n=450)
        assert two.max_exceedances == 13
        assert two.upper_bound_at_max == pytest.approx(0.048894, abs=1e-5)
        one = plan_pfa(0.05, n=450, sided="one")
        assert one.max_exceedances == 14
        assert one.upper_bound_at_max == pytest.approx(0.048210, abs=1e-5)

    def test_too_small_n_reports_none(self):
        plan = plan_pfa(0.05, n=50)
        assert plan.max_exceedances is None
        assert plan.upper_bound_at_max is None
        assert "TOO SMALL" in plan.summary()

    def test_two_sided_matches_verdict_convention(self):
        # the planning bound must be the same limit the verdicts use
        plan = plan_pfa(0.05, n=450)
        assert plan.upper_bound_at_max == pytest.approx(
            _clopper_pearson(13, 450)[1]
        )

    def test_one_sided_never_matches_verdict_convention(self):
        plan = plan_pfa(0.05, n=450, sided="one")
        assert plan.upper_bound_at_max < _clopper_pearson(14, 450)[1]

    def test_min_n_is_tight(self):
        # one below the minimum fails, the minimum certifies
        plan = plan_pfa(0.05)
        n = plan.min_n_zero_exceedance
        assert _clopper_pearson(0, n)[1] < 0.05
        assert _clopper_pearson(0, n - 1)[1] >= 0.05

    def test_summary_carries_independence_caveat(self):
        assert "independent" in plan_pfa(0.05, n=100).summary()

    def test_invalid_inputs_refuse(self):
        for kwargs in (
            {"target_pfa": 0.0},
            {"target_pfa": 1.5},
            {"confidence": 0.0},
            {"confidence": 1.0},
            {"sided": "both"},
            {"n": 0},
            {"n": 10.5},
        ):
            base = {"target_pfa": 0.05}
            base.update(kwargs)
            with pytest.raises(ValidationError):
                plan_pfa(**base)


class TestSystemValidation:
    """0.6.0: joint any-rate validation, union-bound budget, cluster units."""

    def make_evidence(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        h0 = {"a": rng.beta(2, 8, 400), "b": rng.beta(2, 8, 400)}
        evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(h0)
        return evidence, h0, rng

    def test_any_route_event_counting(self):
        evidence, h0, rng = self.make_evidence()
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        assert report.unit == "case"
        assert report.n_units == 200
        manual = (
            (fresh["a"] > evidence.manifest.routes["a"].threshold)
            | (fresh["b"] > evidence.manifest.routes["b"].threshold)
        )
        assert report.n_exceedances == int(manual.sum())
        assert report.per_route_exceedances["a"] == int(
            (fresh["a"] > evidence.manifest.routes["a"].threshold).sum()
        )

    def test_verdict_from_exact_limits(self):
        evidence, h0, rng = self.make_evidence()
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        lo, hi = _clopper_pearson(report.n_exceedances, report.n_units)
        assert report.cp_low == pytest.approx(lo)
        assert report.cp_high == pytest.approx(hi)
        assert report.verdict == _verdict(lo, hi, 0.05)

    def test_target_defaults_to_manifest_budget(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        assert report.target_system_pfa == pytest.approx(0.05)

    def test_explicit_target_overrides(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(
            evidence.manifest, fresh, target_system_pfa=0.10
        )
        assert report.target_system_pfa == pytest.approx(0.10)

    def test_missing_budget_refuses(self):
        rng = np.random.default_rng(5)
        h0 = {"a": rng.beta(2, 8, 400), "b": rng.beta(2, 8, 400)}
        evidence = MultiRouteCalibrator(target_pfa=0.05).calibrate(h0)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        with pytest.raises(ValidationError, match="joint budget"):
            validate_system_pfa(evidence.manifest, fresh)

    def test_union_bound_reported(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        expected = sum(
            artifact.target_pfa for artifact in evidence.manifest.routes.values()
        )
        assert report.union_bound_budget == pytest.approx(expected)

    def test_cluster_unit_aggregates(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(21)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        ids = np.repeat(np.arange(50), 4)  # 50 clusters of 4 sibling cases
        report = validate_system_pfa(evidence.manifest, fresh, cluster_ids=ids)
        assert report.unit == "cluster"
        assert report.n_units == 50
        manual = (
            (fresh["a"] > evidence.manifest.routes["a"].threshold)
            | (fresh["b"] > evidence.manifest.routes["b"].threshold)
        )
        manual_clusters = sum(
            1 for c in range(50) if manual[c * 4:(c + 1) * 4].any()
        )
        assert report.n_exceedances == manual_clusters

    def test_raw_scores_contaminated_none(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        assert report.contaminated is None

    def test_identical_sample_refuses_then_contaminates(self):
        evidence, h0, _ = self.make_evidence()
        with pytest.raises(ValidationError, match="allow_overlap"):
            validate_system_pfa(evidence.manifest, h0)
        report = validate_system_pfa(evidence.manifest, h0, allow_overlap=True)
        assert report.contaminated is True

    def test_mismatched_sizes_refuse(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        bad = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 100)}
        with pytest.raises(ValidationError, match="SAME held-out"):
            validate_system_pfa(evidence.manifest, bad)

    def test_partial_coverage_refuses(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200)}
        with pytest.raises(ValidationError, match="missing"):
            validate_system_pfa(evidence.manifest, fresh)

    def test_unknown_route_refuses(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {
            "a": rng.beta(2, 8, 200),
            "b": rng.beta(2, 8, 200),
            "ghost": rng.beta(2, 8, 200),
        }
        with pytest.raises(ValidationError, match="absent from the manifest"):
            validate_system_pfa(evidence.manifest, fresh)

    def test_bad_cluster_ids_refuse(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        with pytest.raises(ValidationError, match="cluster_ids"):
            validate_system_pfa(
                evidence.manifest, fresh, cluster_ids=np.arange(10)
            )

    def test_save_load_roundtrip(self, tmp_path):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        report = validate_system_pfa(evidence.manifest, fresh)
        path = report.save(tmp_path / "system.json")
        loaded = SystemValidation.load(path)
        assert loaded.to_dict() == report.to_dict()

    def test_summary_mentions_union_bound(self):
        evidence, _, _ = self.make_evidence()
        rng = np.random.default_rng(99)
        fresh = {"a": rng.beta(2, 8, 200), "b": rng.beta(2, 8, 200)}
        text = validate_system_pfa(evidence.manifest, fresh).summary()
        assert "union-bound" in text
        assert "unit: case" in text


class TestSystemValidationFromTexts:
    """0.6.0: shared-stream system validation with hash split protection."""

    def make_manifest(self, seed: int = 3):
        rng = np.random.default_rng(seed)
        h0 = {
            "a": [f"benign a{i}" for i in range(300)],
            "b": [f"benign b{i}" for i in range(300)],
        }
        scorers = {
            "a": lambda t: rng.random(len(t)),
            "b": lambda t: rng.random(len(t)),
        }
        evidence = calibrate_from_texts(
            scorers, h0, system_pfa=0.05,
            scorer_identity={"a": {"model": "m1"}, "b": {"model": "m1"}},
        )
        return evidence.manifest, scorers, rng

    def test_clean_pass_with_hash_protection(self):
        manifest, scorers, rng = self.make_manifest()
        fresh = [f"fresh query {i}" for i in range(100)]
        report = validate_system_from_texts(
            manifest, scorers, fresh,
            scorer_identity={"a": {"model": "m1"}, "b": {"model": "m1"}},
        )
        assert report.contaminated is False
        assert report.identity_checked is True
        assert report.unit == "case" and report.n_units == 100

    def test_calibration_text_refuses(self):
        manifest, scorers, rng = self.make_manifest()
        fresh = [f"fresh query {i}" for i in range(100)] + ["benign a0"]
        with pytest.raises(ValidationError, match="overlap"):
            validate_system_from_texts(manifest, scorers, fresh)

    def test_identity_mismatch_refuses(self):
        manifest, scorers, rng = self.make_manifest()
        fresh = [f"fresh query {i}" for i in range(100)]
        with pytest.raises(ValidationError, match="identity"):
            validate_system_from_texts(
                manifest, scorers, fresh,
                scorer_identity={"a": {"model": "other"}, "b": {"model": "m1"}},
            )

    def test_no_identity_supplied_reports_unverified(self):
        manifest, scorers, rng = self.make_manifest()
        fresh = [f"fresh query {i}" for i in range(100)]
        report = validate_system_from_texts(manifest, scorers, fresh)
        assert report.identity_checked is False

    def test_cluster_ids_on_shared_stream(self):
        manifest, scorers, rng = self.make_manifest()
        fresh = [f"fresh query {i}" for i in range(100)]
        ids = np.repeat(np.arange(20), 5)
        report = validate_system_from_texts(
            manifest, scorers, fresh, cluster_ids=ids
        )
        assert report.unit == "cluster" and report.n_units == 20

class TestPlanPower:
    """0.7.0: verdict-distribution planning (detection, not just certification)."""

    def test_reviewer_anchors(self):
        plan = plan_power(0.05, 450, rates=[0.08])
        assert plan.over_budget_from == 33
        assert plan.conservative_to == 13
        row = plan.rows[0]
        assert row.p_over_budget == pytest.approx(0.723290, abs=1e-4)
        assert row.p_inconclusive == pytest.approx(0.276705, abs=1e-4)
        plan2 = plan_power(0.05, 1000, rates=[0.08])
        assert plan2.over_budget_from == 65
        assert plan2.rows[0].p_over_budget == pytest.approx(0.967693, abs=1e-4)

    def test_distribution_sums_to_one(self):
        for plan in (plan_power(0.05, 450), plan_power(0.02, 700)):
            for row in plan.rows:
                assert row.p_over_budget + row.p_inconclusive + row.p_conservative == pytest.approx(1.0)

    def test_cross_check_direct_summation(self):
        from scipy.stats import binom
        plan = plan_power(0.05, 450, rates=[0.08])
        direct = float(np.sum(binom.pmf(np.arange(33, 451), 450, 0.08)))
        assert direct == pytest.approx(plan.rows[0].p_over_budget, abs=1e-10)

    def test_false_over_budget_at_target(self):
        row = plan_power(0.05, 450, rates=[0.05]).rows[0]
        assert 0.01 < row.p_over_budget < 0.04  # ~2.5% nominal per side

    def test_false_conservative_surfaced(self):
        plan = plan_power(0.05, 450, rates=[0.06])
        assert 'safety-critical' in plan.summary()

    def test_default_grid_spans_target(self):
        plan = plan_power(0.05, 450)
        rates = [row.true_pfa for row in plan.rows]
        assert min(rates) < 0.05 < max(rates)
        assert 0.05 in rates

    def test_convention_is_the_verdict_rule(self):
        assert 'two-sided' in plan_power(0.05, 450).convention
        assert 'Clopper-Pearson' in plan_power(0.05, 450).convention

    def test_invalid_inputs_refuse(self):
        for kwargs in (
            {'target_pfa': 0.0},
            {'n': 0},
            {'n': 10.5},
            {'confidence': 1.0},
            {'rates': [0.0]},
            {'rates': [1.5]},
            {'rates': 'bad'},
        ):
            base = {'target_pfa': 0.05, 'n': 100}
            base.update(kwargs)
            with pytest.raises(ValidationError):
                plan_power(**base)


class TestExportReport:
    def test_self_contained_html(self, tmp_path):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=99)})
        out = report.export_report(tmp_path / "report.html")
        assert out.exists()
        html = out.read_text(encoding="utf-8")
        assert html.startswith("<!DOCTYPE html>")
        assert html.rstrip().endswith("</html>")
        # self-contained: no external resources of any kind
        assert "http://" not in html and "https://" not in html
        assert "src=" not in html and "href=" not in html
        assert "<script" not in html
        # the FULL 64-char manifest sha, not the 16-char summary prefix
        assert manifest.canonical_sha256() in html

    def test_banners_for_each_honesty_state(self, tmp_path):
        manifest = make_manifest()
        stored = np.asarray(manifest.routes[ROUTE].h0_sample)
        contaminated = validate_pfa(manifest, {ROUTE: stored}, allow_overlap=True)
        html = contaminated.export_report(tmp_path / "c.html").read_text(
            encoding="utf-8"
        )
        assert "CONTAMINATED" in html
        # no scorer_identity supplied -> unverified
        assert "IDENTITY UNVERIFIED" in html
        # identical sample realizes ~target -> limits straddle it
        assert "INCONCLUSIVE" in html

    def test_clean_report_has_no_banners(self, tmp_path):
        # text-level validation with matching identity + zero overlap is
        # the only path to a fully clean report (raw scores can never
        # verify identity)
        evidence = calibrate_from_dataset(
            make_scorer(0.0, 3.5), (
                [{"case": c, "label": "benign"} for c in benign()]
                + [{"case": c, "label": "bill"} for c in bills()]
            ),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
            prompt="Is this a bill?",
            scorer_identity={"model": "m1", "channel": "cosine"},
        )
        heldout = [{"case": c, "label": "benign"} for c in benign(offset=10_000)]
        report = validate_from_dataset(
            evidence.manifest, make_scorer(0.0, 3.5), heldout,
            route=ROUTE, signal_label="bill",
            prompt="Is this a bill?",
            scorer_identity={"model": "m1", "channel": "cosine"},
        )
        assert report.identity_checked is True
        assert report.contaminated is False
        html = report.export_report(tmp_path / "clean.html").read_text(
            encoding="utf-8"
        )
        assert "CONTAMINATED" not in html
        assert "IDENTITY UNVERIFIED" not in html

    def test_footer_disclaims_certificate(self, tmp_path):
        manifest = make_manifest()
        report = validate_pfa(manifest, {ROUTE: h0(seed=99)})
        html = report.export_report(tmp_path / "r.html").read_text(encoding="utf-8")
        assert "A validation report, not a certificate" in html

    def test_caller_strings_are_escaped(self, tmp_path):
        evil = "<script>alert(1)</script>"
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {evil: h0()}
        ).manifest
        report = validate_pfa(manifest, {evil: h0(seed=99)})
        html = report.export_report(tmp_path / "x.html").read_text(encoding="utf-8")
        assert "<script>" not in html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html

    def test_system_report_self_contained_with_banners(self, tmp_path):
        calib = {"a": h0(), "b": h0(seed=3)}
        manifest = MultiRouteCalibrator(target_pfa=0.05).calibrate(calib).manifest
        report = validate_system_pfa(
            manifest, calib, target_system_pfa=0.05, allow_overlap=True
        )
        html = report.export_report(tmp_path / "sys.html").read_text(
            encoding="utf-8"
        )
        assert html.startswith("<!DOCTYPE html>")
        assert "System-level" in html
        assert "CONTAMINATED" in html
        assert "IDENTITY UNVERIFIED" in html
        assert manifest.canonical_sha256() in html
        assert "http://" not in html and "https://" not in html
        assert "<script" not in html
        assert "A validation report, not a certificate" in html
