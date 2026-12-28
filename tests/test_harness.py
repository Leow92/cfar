"""Tests for cfar.harness — text-dataset calibration and scorer comparison."""

from __future__ import annotations

import hashlib
import zlib

import numpy as np
import pytest
from scipy.special import expit

from cfar import (
    MultiRouteCalibrator,
    ValidationError,
    calibrate_from_dataset,
    calibrate_from_texts,
    compare_scorers,
    compare_scorers_on_dataset,
    paired_recall_test,
)

ROUTE = "bills"


def benign_texts(n: int = 500) -> list[str]:
    return [f"benign email number {i}" for i in range(n)]


def bill_texts(n: int = 300) -> list[str]:
    return [f"bill invoice payment due number {i}" for i in range(n)]


def make_scorer(h0_loc: float, h1_loc: float) -> object:
    """Deterministic scorer: seed from text content, H1 texts score higher."""

    def score_fn(texts: list[str]) -> np.ndarray:
        seed = zlib.crc32("".join(texts).encode("utf-8")) % (2**32)
        rng = np.random.default_rng(seed)
        loc = h1_loc if "bill" in texts[0] else h0_loc
        return expit(rng.normal(loc, 1.0, size=len(texts)))

    return score_fn


def good_scorer() -> object:
    return make_scorer(h0_loc=0.0, h1_loc=3.5)


def bad_scorer() -> object:
    return make_scorer(h0_loc=0.0, h1_loc=0.2)


def datasets() -> dict[str, list[str]]:
    return {ROUTE: benign_texts()}


def h1_datasets() -> dict[str, list[str]]:
    return {ROUTE: bill_texts()}


class TestCalibrateFromTexts:
    def test_single_route_bare_scorer(self):
        evidence = calibrate_from_texts(
            good_scorer(), datasets(), h1_texts=h1_datasets(), target_pfa=0.05
        )
        assert set(evidence.thresholds) == {ROUTE}
        assert 0.0 < evidence.thresholds[ROUTE] < 1.0
        artifact = evidence.manifest.routes[ROUTE]
        assert artifact.h1_recall is not None and artifact.h1_recall > 0.90

    def test_matches_score_level_calibration(self):
        scorer = good_scorer()
        h0_scores = scorer(datasets()[ROUTE])
        h1_scores = scorer(h1_datasets()[ROUTE])
        direct = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {ROUTE: h0_scores}, h1_scores={ROUTE: h1_scores}
        )
        via_harness = calibrate_from_texts(
            {ROUTE: scorer}, datasets(), h1_texts=h1_datasets(), target_pfa=0.05
        )
        assert via_harness.thresholds[ROUTE] == pytest.approx(
            direct.thresholds[ROUTE]
        )

    def test_multi_route_mapping(self):
        scorers = {"a": good_scorer(), "b": good_scorer()}
        h0 = {"a": benign_texts(), "b": [f"other benign email {i}" for i in range(500)]}
        evidence = calibrate_from_texts(scorers, h0, system_pfa=0.05)
        assert set(evidence.thresholds) == {"a", "b"}
        assert evidence.manifest.system_pfa_budget == pytest.approx(0.05)

    def test_bare_scorer_rejected_for_multiple_routes(self):
        h0 = {"a": benign_texts(), "b": benign_texts()}
        with pytest.raises(ValidationError, match="exactly one route"):
            calibrate_from_texts(good_scorer(), h0, target_pfa=0.05)

    def test_scorer_mapping_route_mismatch_rejected(self):
        with pytest.raises(ValidationError, match="missing routes"):
            calibrate_from_texts({"a": good_scorer()}, datasets(), target_pfa=0.05)
        with pytest.raises(ValidationError, match="absent from h0_texts"):
            calibrate_from_texts(
                {ROUTE: good_scorer(), "extra": good_scorer()},
                datasets(),
                target_pfa=0.05,
            )

    def test_scorer_output_length_mismatch_rejected(self):
        def wrong_length(texts: list[str]) -> np.ndarray:
            return np.zeros(len(texts) - 1)

        with pytest.raises(ValidationError, match="returned 499 scores"):
            calibrate_from_texts(wrong_length, datasets(), target_pfa=0.05)

    def test_scorer_output_must_be_1d(self):
        def wrong_shape(texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts), 2))

        with pytest.raises(ValidationError, match="1-D"):
            calibrate_from_texts(wrong_shape, datasets(), target_pfa=0.05)

    def test_failing_scorer_wrapped_in_validation_error(self):
        def boom(texts: list[str]) -> np.ndarray:
            raise RuntimeError("model not loaded")

        with pytest.raises(ValidationError, match="failed on route"):
            calibrate_from_texts(boom, datasets(), target_pfa=0.05)

    def test_single_string_text_sample_rejected(self):
        with pytest.raises(ValidationError, match="single text"):
            calibrate_from_texts(
                good_scorer(), {ROUTE: "one email"}, target_pfa=0.05
            )

    def test_empty_text_sample_rejected(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            calibrate_from_texts(good_scorer(), {ROUTE: []}, target_pfa=0.05)

    def test_h1_unknown_route_rejected(self):
        with pytest.raises(ValidationError, match="absent from h0_texts"):
            calibrate_from_texts(
                good_scorer(), datasets(), h1_texts={"other": bill_texts()},
                target_pfa=0.05,
            )

    def test_budget_arguments_forwarded(self):
        with pytest.raises(ValidationError):
            calibrate_from_texts(good_scorer(), datasets())
        with pytest.raises(ValidationError):
            calibrate_from_texts(
                good_scorer(), datasets(), target_pfa=0.05, system_pfa=0.05
            )


def dataset_records(
    n_benign: int = 500, n_bill: int = 300
) -> list[dict[str, str]]:
    records = [
        {"case": text, "label": "benign"} for text in benign_texts(n_benign)
    ]
    records += [
        {"case": text, "label": "bill"} for text in bill_texts(n_bill)
    ]
    return records


class TestCalibrateFromDataset:
    def test_matches_text_level_calibration(self):
        scorer = good_scorer()
        records = dataset_records()
        via_dataset = calibrate_from_dataset(
            scorer, records, route=ROUTE, signal_label="bill", target_pfa=0.05
        )
        via_texts = calibrate_from_texts(
            {ROUTE: scorer},
            {ROUTE: benign_texts()},
            h1_texts={ROUTE: bill_texts()},
            target_pfa=0.05,
        )
        assert via_dataset.thresholds[ROUTE] == pytest.approx(
            via_texts.thresholds[ROUTE]
        )
        assert via_dataset.manifest.routes[ROUTE].h1_recall is not None

    def test_h1_optional(self):
        records = [{"case": text, "label": "benign"} for text in benign_texts()]
        evidence = calibrate_from_dataset(
            good_scorer(), records, route=ROUTE, signal_label="bill",
            target_pfa=0.05,
        )
        assert evidence.manifest.routes[ROUTE].h1_recall is None

    def test_loads_from_json_path(self, tmp_path):
        import json

        path = tmp_path / "dataset.json"
        path.write_text(json.dumps(dataset_records()), encoding="utf-8")
        evidence = calibrate_from_dataset(
            good_scorer(), path, route=ROUTE, signal_label="bill",
            target_pfa=0.05,
        )
        assert 0.0 < evidence.thresholds[ROUTE] < 1.0

    def test_no_benign_records_rejected(self):
        records = [{"case": text, "label": "bill"} for text in bill_texts()]
        with pytest.raises(ValidationError, match="no benign"):
            calibrate_from_dataset(
                good_scorer(), records, route=ROUTE, signal_label="bill",
                target_pfa=0.05,
            )

    def test_malformed_record_rejected(self):
        records = dataset_records(n_benign=100, n_bill=60)
        records.append({"case": "x", "label": "bill", "split": "calibration"})
        with pytest.raises(ValidationError, match="record"):
            calibrate_from_dataset(
                good_scorer(), records, route=ROUTE, signal_label="bill",
                target_pfa=0.05,
            )

    def test_prompt_recorded_in_manifest(self):
        evidence = calibrate_from_dataset(
            good_scorer(), dataset_records(), route=ROUTE,
            signal_label="bill", prompt="an email about a bill",
            target_pfa=0.05,
        )
        assert evidence.manifest.routes[ROUTE].prompt == "an email about a bill"

    def test_prompt_defaults_to_none(self):
        evidence = calibrate_from_dataset(
            good_scorer(), dataset_records(n_benign=100, n_bill=60),
            route=ROUTE, signal_label="bill", target_pfa=0.05,
        )
        assert evidence.manifest.routes[ROUTE].prompt is None

    def test_route_and_signal_label_validated(self):
        records = dataset_records(n_benign=100, n_bill=60)
        with pytest.raises(ValidationError, match="route"):
            calibrate_from_dataset(
                good_scorer(), records, route="  ", signal_label="bill",
                target_pfa=0.05,
            )
        with pytest.raises(ValidationError, match="signal_label"):
            calibrate_from_dataset(
                good_scorer(), records, route=ROUTE, signal_label="",
                target_pfa=0.05,
            )


class TestCompareScorersOnDataset:
    def test_ranks_good_scorer_first(self):
        comparison = compare_scorers_on_dataset(
            {"bad": bad_scorer(), "good": good_scorer()},
            dataset_records(),
            route=ROUTE,
            signal_label="bill",
            target_pfa=0.05,
        )
        assert [r.name for r in comparison.rankings] == ["good", "bad"]
        assert set(comparison.best.evidence.thresholds) == {ROUTE}

    def test_no_signal_records_rejected(self):
        records = [{"case": text, "label": "benign"} for text in benign_texts()]
        with pytest.raises(ValidationError, match="no signal"):
            compare_scorers_on_dataset(
                {"good": good_scorer()}, records, route=ROUTE,
                signal_label="bill", target_pfa=0.05,
            )

    def test_candidate_prompts_recorded(self):
        comparison = compare_scorers_on_dataset(
            {"good": good_scorer(), "bad": bad_scorer()},
            dataset_records(), route=ROUTE, signal_label="bill",
            prompts={"good": "prompt G"}, target_pfa=0.05,
        )
        by_name = {r.name: r for r in comparison.rankings}
        assert by_name["good"].evidence.manifest.routes[ROUTE].prompt == "prompt G"
        assert by_name["bad"].evidence.manifest.routes[ROUTE].prompt is None

    def test_candidate_identity_recorded(self):
        comparison = compare_scorers_on_dataset(
            {"good": good_scorer(), "bad": bad_scorer()},
            dataset_records(), route=ROUTE, signal_label="bill",
            scorer_identity={"good": {"model": "m1"}}, target_pfa=0.05,
        )
        by_name = {r.name: r for r in comparison.rankings}
        assert by_name["good"].evidence.manifest.routes[ROUTE].scorer == {
            "model": "m1"
        }
        assert by_name["bad"].evidence.manifest.routes[ROUTE].scorer is None

    def test_unknown_candidate_identity_rejected(self):
        with pytest.raises(ValidationError, match="unknown candidates"):
            compare_scorers_on_dataset(
                {"good": good_scorer()}, dataset_records(n_benign=100, n_bill=60),
                route=ROUTE, signal_label="bill",
                scorer_identity={"missing": {"model": "x"}}, target_pfa=0.05,
            )

    def test_unknown_candidate_prompt_rejected(self):
        with pytest.raises(ValidationError, match="unknown candidates"):
            compare_scorers_on_dataset(
                {"good": good_scorer()}, dataset_records(n_benign=100, n_bill=60),
                route=ROUTE, signal_label="bill",
                prompts={"missing": "x"}, target_pfa=0.05,
            )

    def test_non_callable_candidate_rejected(self):
        with pytest.raises(ValidationError, match="bare ScoreFn"):
            compare_scorers_on_dataset(
                {"not a scorer": "nope"}, dataset_records(n_benign=100, n_bill=60),
                route=ROUTE, signal_label="bill", target_pfa=0.05,
            )




class TestCompareScorers:
    def test_degenerate_candidate_skipped_not_fatal(self):
        constant = lambda texts: np.zeros(len(texts))  # noqa: E731
        comparison = compare_scorers(
            {"constant": constant, "good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        assert [r.name for r in comparison.rankings] == ["good"]
        assert len(comparison.failures) == 1
        assert comparison.failures[0].name == "constant"
        assert "constant" in comparison.failures[0].error
        assert comparison.best.name == "good"

    def test_failed_candidates_listed_in_summary(self):
        constant = lambda texts: np.zeros(len(texts))  # noqa: E731
        comparison = compare_scorers(
            {"constant": constant, "good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        text = comparison.summary()
        assert "Failed candidates" in text
        assert "constant" in text

    def test_all_candidates_failed_reports_names(self):
        constant = lambda texts: np.zeros(len(texts))  # noqa: E731
        comparison = compare_scorers(
            {"constant": constant},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        assert comparison.rankings == []
        with pytest.raises(ValidationError, match="constant"):
            _ = comparison.best

    def test_summary_renders_when_all_candidates_failed(self):
        constant = lambda texts: np.zeros(len(texts))  # noqa: E731
        comparison = compare_scorers(
            {"constant": constant},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        text = comparison.summary()
        assert "CFAR Scorer Comparison" in text
        assert "unset (no calibratable candidate)" in text
        assert "constant" in text

    def test_micro_recall_is_pooled_recall(self):
        comparison = compare_scorers(
            {"good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        ranking = comparison.rankings[0]
        # single route: pooled recall equals the per-route recall
        assert ranking.micro_recall == pytest.approx(ranking.mean_h1_recall)
        assert 0.0 <= ranking.micro_recall <= 1.0

    def test_ranks_good_scorer_first(self):
        comparison = compare_scorers(
            {"bad": bad_scorer(), "good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        assert [r.name for r in comparison.rankings] == ["good", "bad"]
        assert comparison.best.name == "good"
        assert comparison.best.mean_h1_recall > comparison.rankings[1].mean_h1_recall

    def test_pfa_held_by_construction(self):
        comparison = compare_scorers(
            {"good": good_scorer(), "bad": bad_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        for ranking in comparison.rankings:
            artifact = ranking.evidence.manifest.routes[ROUTE]
            assert artifact.simulated_pfa == pytest.approx(0.05, abs=0.01)

    def test_summary_table(self):
        comparison = compare_scorers(
            {"good": good_scorer(), "bad": bad_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        text = comparison.summary()
        assert "CFAR Scorer Comparison" in text
        assert "good" in text and "bad" in text
        assert "Macro Rec" in text and "Micro Rec" in text and "Micro 95% CI" in text
        assert "target_pfa" in text and "check advisories" in text

    def test_recall_ci_brackets_estimate(self):
        comparison = compare_scorers(
            {"good": good_scorer(), "bad": bad_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        for ranking in comparison.rankings:
            assert 0.0 <= ranking.recall_ci_low <= ranking.mean_h1_recall
            assert ranking.mean_h1_recall <= ranking.recall_ci_high <= 1.0

    def test_recall_ci_separates_clear_candidates(self):
        comparison = compare_scorers(
            {"good": good_scorer(), "bad": bad_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        by_name = {r.name: r for r in comparison.rankings}
        # 300-sample H1: recall 1.00 vs 0.635 must be statistically separated
        assert by_name["good"].recall_ci_low > by_name["bad"].recall_ci_high

    def test_multi_route_candidates(self):
        candidates = {
            "pair": {"a": good_scorer(), "b": good_scorer()},
        }
        h0 = {"a": benign_texts(), "b": [f"other benign email {i}" for i in range(500)]}
        h1 = {"a": bill_texts(), "b": bill_texts()}
        comparison = compare_scorers(
            candidates, h0, h1_texts=h1, system_pfa=0.05
        )
        ranking = comparison.best
        assert set(ranking.evidence.thresholds) == {"a", "b"}
        assert ranking.worst_h1_recall <= ranking.mean_h1_recall

    def test_h1_required(self):
        with pytest.raises(ValidationError, match="requires h1_texts"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=None, target_pfa=0.05
            )

    def test_empty_candidates_rejected(self):
        with pytest.raises(ValidationError, match="non-empty"):
            compare_scorers({}, datasets(), h1_texts=h1_datasets(), target_pfa=0.05)

    def test_candidate_route_mismatch_rejected(self):
        with pytest.raises(ValidationError, match="missing routes"):
            compare_scorers(
                {"good": {"wrong": good_scorer()}},
                datasets(),
                h1_texts=h1_datasets(),
                target_pfa=0.05,
            )

    def test_candidate_prompts_recorded(self):
        comparison = compare_scorers(
            {"good": good_scorer(), "bad": bad_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            prompts={"good": "prompt G"}, target_pfa=0.05,
        )
        by_name = {r.name: r for r in comparison.rankings}
        assert by_name["good"].evidence.manifest.routes[ROUTE].prompt == "prompt G"
        assert by_name["bad"].evidence.manifest.routes[ROUTE].prompt is None

    def test_per_route_prompts_recorded(self):
        h0 = {"a": benign_texts(), "b": benign_texts()}
        h1 = {"a": bill_texts(), "b": bill_texts()}
        comparison = compare_scorers(
            {"good": {"a": good_scorer(), "b": good_scorer()}},
            h0, h1_texts=h1,
            prompts={"good": {"a": "prompt A", "b": "prompt B"}},
            system_pfa=0.05,
        )
        routes = comparison.best.evidence.manifest.routes
        assert routes["a"].prompt == "prompt A"
        assert routes["b"].prompt == "prompt B"

    def test_string_prompt_broadcasts_to_all_routes(self):
        h0 = {"a": benign_texts(), "b": benign_texts()}
        h1 = {"a": bill_texts(), "b": bill_texts()}
        comparison = compare_scorers(
            {"good": {"a": good_scorer(), "b": good_scorer()}},
            h0, h1_texts=h1,
            prompts={"good": "shared prompt"}, system_pfa=0.05,
        )
        routes = comparison.best.evidence.manifest.routes
        assert routes["a"].prompt == "shared prompt"
        assert routes["b"].prompt == "shared prompt"

    def test_candidate_identity_recorded(self):
        comparison = compare_scorers(
            {"good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            scorer_identity={"good": {ROUTE: {"model": "m1", "channel": "cosine"}}},
            target_pfa=0.05,
        )
        artifact = comparison.best.evidence.manifest.routes[ROUTE]
        assert artifact.scorer == {"model": "m1", "channel": "cosine"}

    def test_candidate_identity_with_prompt_adds_hash(self):
        prompt = "Is this a bill?"
        comparison = compare_scorers(
            {"good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            prompts={"good": prompt},
            scorer_identity={"good": {ROUTE: {"model": "m1"}}},
            target_pfa=0.05,
        )
        artifact = comparison.best.evidence.manifest.routes[ROUTE]
        assert artifact.scorer is not None
        assert artifact.scorer["model"] == "m1"
        assert artifact.scorer["prompt_sha256"] == hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()

    def test_candidate_identity_validation(self):
        with pytest.raises(ValidationError, match="unknown candidates"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                scorer_identity={"missing": {ROUTE: {"model": "x"}}},
                target_pfa=0.05,
            )
        with pytest.raises(ValidationError, match="unknown routes"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                scorer_identity={"good": {"nope": {"model": "x"}}},
                target_pfa=0.05,
            )
        with pytest.raises(ValidationError, match="non-empty mapping"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                scorer_identity={"good": {ROUTE: {}}},
                target_pfa=0.05,
            )

    def test_unknown_candidate_prompt_rejected(self):
        with pytest.raises(ValidationError, match="unknown candidates"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                prompts={"missing": "x"}, target_pfa=0.05,
            )

    def test_unknown_route_in_prompt_rejected(self):
        with pytest.raises(ValidationError, match="unknown routes"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                prompts={"good": {"nope": "x"}}, target_pfa=0.05,
            )

    def test_empty_candidate_prompt_rejected(self):
        with pytest.raises(ValidationError, match="non-empty string"):
            compare_scorers(
                {"good": good_scorer()}, datasets(), h1_texts=h1_datasets(),
                prompts={"good": "   "}, target_pfa=0.05,
            )

    def test_advisory_count_reported(self):
        comparison = compare_scorers(
            {"bad": bad_scorer(), "good": good_scorer()},
            datasets(),
            h1_texts=h1_datasets(),
            target_pfa=0.05,
        )
        by_name = {r.name: r for r in comparison.rankings}
        assert by_name["bad"].n_advisories > by_name["good"].n_advisories


class TestPairedRecall:
    """0.6.0: paired, cluster-aware scorer comparison."""

    def make_comparison(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        h0 = {"r": [f"benign {i}" for i in range(300)]}
        h1 = {"r": [f"signal {i}" for i in range(120)]}

        def good(texts):
            base = np.array(
                [0.9 if t.startswith("signal") else 0.1 for t in texts]
            )
            return np.clip(base + rng.normal(0, 0.05, len(texts)), 0.0, 1.0)

        def weak(texts):
            base = np.array(
                [0.16 if t.startswith("signal") else 0.1 for t in texts]
            )
            return np.clip(base + rng.normal(0, 0.05, len(texts)), 0.0, 1.0)

        return compare_scorers(
            {"good": good, "weak": weak}, h0, h1, target_pfa=0.05
        )

    def test_separated_candidates(self):
        comparison = self.make_comparison()
        test = comparison.paired_recall()
        assert test.name_a == "good" and test.name_b == "weak"
        assert test.unit == "case" and test.n_units == 120
        assert test.only_a > test.only_b
        assert test.mcnemar_pvalue is not None
        assert test.mcnemar_pvalue < 0.05
        assert test.recall_diff > 0
        assert test.diff_ci_low <= test.recall_diff <= test.diff_ci_high
        assert "separated" in test.summary()

    def test_identical_scorers_have_no_discordants(self):
        rng = np.random.default_rng(11)
        h0 = {"r": [f"benign {i}" for i in range(300)]}
        h1 = {"r": [f"signal {i}" for i in range(120)]}

        def scorer(texts):
            base = np.array(
                [0.9 if t.startswith("signal") else 0.1 for t in texts]
            )
            return np.clip(base + rng.normal(0, 0.05, len(texts)), 0.0, 1.0)

        comparison = compare_scorers(
            {"one": scorer, "two": scorer}, h0, h1, target_pfa=0.05
        )
        test = comparison.paired_recall()
        assert test.only_a == 0 and test.only_b == 0
        assert test.mcnemar_pvalue is None
        assert "nothing to test" in test.summary()

    def test_cluster_unit(self):
        comparison = self.make_comparison()
        test = paired_recall_test(
            comparison.rankings[0].evidence,
            comparison.rankings[1].evidence,
            cluster_ids={"r": np.repeat(np.arange(30), 4)},
            n_bootstrap=500,
        )
        assert test.unit == "cluster"
        assert test.n_units == 30

    def test_cluster_ids_coverage_required(self):
        comparison = self.make_comparison()
        with pytest.raises(ValidationError, match="missing"):
            paired_recall_test(
                comparison.rankings[0].evidence,
                comparison.rankings[1].evidence,
                cluster_ids={},
            )

    def test_cluster_ids_length_must_match(self):
        comparison = self.make_comparison()
        with pytest.raises(ValidationError, match="one id per H1 case"):
            paired_recall_test(
                comparison.rankings[0].evidence,
                comparison.rankings[1].evidence,
                cluster_ids={"r": np.arange(10)},
            )

    def test_unpaired_evidences_refuse(self):
        comparison = self.make_comparison()
        rng = np.random.default_rng(13)
        other = MultiRouteCalibrator(target_pfa=0.05).calibrate(
            {"r": rng.beta(2, 8, 300)}
        )
        with pytest.raises(ValidationError, match="SAME H1"):
            paired_recall_test(comparison.rankings[0].evidence, other)

    def test_bad_bootstrap_refuses(self):
        comparison = self.make_comparison()
        with pytest.raises(ValidationError, match="n_bootstrap"):
            comparison.paired_recall(n_bootstrap=0)

    def test_single_candidate_refuses(self):
        rng = np.random.default_rng(17)
        h0 = {"r": [f"benign {i}" for i in range(300)]}
        h1 = {"r": [f"signal {i}" for i in range(120)]}

        def scorer(texts):
            base = np.array(
                [0.9 if t.startswith("signal") else 0.1 for t in texts]
            )
            return np.clip(base + rng.normal(0, 0.05, len(texts)), 0.0, 1.0)

        comparison = compare_scorers({"only": scorer}, h0, h1, target_pfa=0.05)
        with pytest.raises(ValidationError, match="at least two"):
            comparison.paired_recall()

class TestScoreContractThreading:
    """0.6.0: score_semantics + decision_scope thread through the texts API."""

    def test_texts_entry_point_records_fields(self):
        rng = np.random.default_rng(4)
        scorers = {"a": lambda t: rng.random(len(t))}
        evidence = calibrate_from_texts(
            scorers, {"a": [f"benign {i}" for i in range(300)]},
            target_pfa=0.05,
            score_semantics="probability",
            decision_scope="first_action_original_query",
        )
        assert evidence.manifest.routes["a"].score_semantics == "probability"
        assert evidence.manifest.decision_scope == "first_action_original_query"

    def test_dataset_entry_point_records_fields(self, tmp_path):
        import json as _json

        rng = np.random.default_rng(5)
        records = [
            {"case": f"benign {i}", "label": "ok"} for i in range(300)
        ] + [
            {"case": f"bill {i}", "label": "bill"} for i in range(50)
        ]
        path = tmp_path / "dataset.json"
        path.write_text(_json.dumps(records), encoding="utf-8")
        evidence = calibrate_from_dataset(
            lambda t: rng.random(len(t)), str(path),
            route="bills", signal_label="bill", target_pfa=0.05,
            score_semantics="cosine",
            decision_scope="first_action",
        )
        assert evidence.manifest.routes["bills"].score_semantics == "cosine"
        assert evidence.manifest.decision_scope == "first_action"
