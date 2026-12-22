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
    validate_from_dataset,
    validate_from_texts,
    validate_pfa,
)
from cfar.validation import (
    RouteValidation,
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
        assert report.contaminated is False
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
        # not identical -> proceeds; shared values are descriptive only
        assert report.contaminated is False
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
        assert "NOT CHECKED" in report.summary()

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
        assert report.routes[ROUTE].overlap_count is None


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
