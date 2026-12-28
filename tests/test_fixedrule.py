"""Tests for cfar.fixedrule — fixed-rule validation, measure not calibrate."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import beta

from cfar import (
    FixedRuleReport,
    PairedFixedRules,
    ValidationError,
    paired_fixed_rules,
    validate_fixed_rule,
)
from cfar.validation import _clopper_pearson, _verdict


def make_data(seed: int = 3, n_benign: int = 300, n_signal: int = 100):
    rng = np.random.default_rng(seed)
    gold = np.array([0] * n_benign + [1] * n_signal)
    preds = np.concatenate(
        [rng.random(n_benign) < 0.03, rng.random(n_signal) < 0.90]
    ).astype(int)
    return preds, gold, rng


class TestValidateFixedRule:
    def test_hand_counted_batch(self):
        preds = np.array([1, 0, 0, 1, 0, 1, 1, 0, 1, 0])
        gold = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        report = validate_fixed_rule(preds, gold)
        assert report.unit == "case"
        assert report.n_benign_units == 5 and report.n_signal_units == 5
        assert report.false_alarm_units == 2  # cases 0 and 3
        assert report.caught_units == 3  # cases 5, 6, 8
        assert report.false_alarm_rate == pytest.approx(2 / 5)
        assert report.catch_rate == pytest.approx(3 / 5)

    def test_cp_limits_match_scipy(self):
        preds, gold, _ = make_data()
        report = validate_fixed_rule(preds, gold)
        lo, hi = _clopper_pearson(report.false_alarm_units, report.n_benign_units)
        assert report.far_cp_low == pytest.approx(lo)
        assert report.far_cp_high == pytest.approx(hi)
        lo, hi = _clopper_pearson(report.caught_units, report.n_signal_units)
        assert report.catch_cp_low == pytest.approx(lo)
        assert report.catch_cp_high == pytest.approx(hi)

    def test_target_gives_verdict_from_cp_limits(self):
        preds, gold, _ = make_data()
        report = validate_fixed_rule(preds, gold, target_pfa=0.05)
        expected = _verdict(report.far_cp_low, report.far_cp_high, 0.05)
        assert report.far_verdict == expected
        assert report.target_pfa == pytest.approx(0.05)

    def test_no_target_no_verdict_language(self):
        preds, gold, _ = make_data()
        report = validate_fixed_rule(preds, gold)
        assert report.far_verdict is None
        assert report.target_pfa is None
        assert "No target given" in report.summary()

    def test_abstention_refuses_with_teaching_message(self):
        with pytest.raises(ValidationError, match="map abstention"):
            validate_fixed_rule(np.array([1, 2, 0]), np.array([0, 1, 0]))

    def test_unknown_string_outcome_refuses(self):
        with pytest.raises(ValidationError):
            validate_fixed_rule(
                np.array(["fire", "allow"]), np.array([0, 1])  # type: ignore[arg-type]
            )

    def test_empty_benign_denominator_refuses(self):
        with pytest.raises(ValidationError, match="empty denominator"):
            validate_fixed_rule(np.array([1, 1]), np.array([1, 1]))

    def test_empty_signal_denominator_refuses(self):
        with pytest.raises(ValidationError, match="empty denominator"):
            validate_fixed_rule(np.array([0, 0]), np.array([0, 0]))

    def test_mismatched_lengths_refuse(self):
        with pytest.raises(ValidationError, match="align case-by-case"):
            validate_fixed_rule(np.array([1, 0]), np.array([0, 1, 0]))

    def test_cluster_units_aggregate(self):
        preds, gold, _ = make_data(n_benign=200, n_signal=200)
        ids = np.repeat(np.arange(100), 4)  # 100 clusters of 4
        report = validate_fixed_rule(preds, gold, cluster_ids=ids)
        assert report.unit == "cluster"
        assert report.n_benign_units + report.n_signal_units == 100
        # manual cluster aggregation
        fired, signal = preds.astype(bool), gold.astype(bool)
        manual_fa = manual_caught = 0
        for c in range(100):
            sl = slice(c * 4, (c + 1) * 4)
            cluster_fires = bool(fired[sl].any())
            cluster_signal = bool(signal[sl].any())
            if not cluster_signal and cluster_fires:
                manual_fa += 1
            if cluster_signal and cluster_fires:
                manual_caught += 1
        assert report.false_alarm_units == manual_fa
        assert report.caught_units == manual_caught

    def test_identity_and_hashes_recorded(self):
        preds, gold, _ = make_data()
        report = validate_fixed_rule(
            preds, gold,
            rule_identity={"name": "legacy-cutoff", "version": "v3"},
            data_hashes={"eval_sha256": "abc123"},
        )
        assert report.rule_identity == {"name": "legacy-cutoff", "version": "v3"}
        assert report.data_hashes == {"eval_sha256": "abc123"}
        assert "legacy-cutoff" in report.summary()

    def test_bad_identity_refuses(self):
        preds, gold, _ = make_data()
        with pytest.raises(ValidationError, match="non-empty string"):
            validate_fixed_rule(preds, gold, rule_identity={"name": ""})

    def test_save_load_roundtrip(self, tmp_path):
        preds, gold, _ = make_data()
        report = validate_fixed_rule(
            preds, gold, target_pfa=0.05,
            rule_identity={"name": "blocklist"},
        )
        path = report.save(tmp_path / "fixed.json")
        loaded = FixedRuleReport.load(path)
        assert loaded.to_dict() == report.to_dict()

    def test_summary_carries_honesty_lines(self):
        preds, gold, _ = make_data()
        text = validate_fixed_rule(preds, gold).summary()
        assert "not a calibration" in text
        assert "operator responsibilities" in text
        assert "not joint system certification" in text


class TestPairedFixedRules:
    def make_rules(self, seed: int = 7):
        rng = np.random.default_rng(seed)
        gold = np.array([0] * 300 + [1] * 100)
        a = np.concatenate(
            [rng.random(300) < 0.10, rng.random(100) < 0.95]
        ).astype(int)
        b = np.concatenate(
            [rng.random(300) < 0.02, rng.random(100) < 0.50]
        ).astype(int)
        return a, b, gold

    def test_sides_are_separate(self):
        a, b, gold = self.make_rules()
        result = paired_fixed_rules(a, b, gold, n_bootstrap=1000)
        assert result.only_a_fires > result.only_b_fires  # A alarms more
        assert result.only_a_catches > result.only_b_catches  # A catches more
        assert result.far_mcnemar_pvalue is not None
        assert result.catch_mcnemar_pvalue is not None
        assert result.far_diff > 0 and result.catch_diff > 0
        assert result.far_diff_ci_low <= result.far_diff <= result.far_diff_ci_high
        assert result.catch_diff_ci_low <= result.catch_diff <= result.catch_diff_ci_high

    def test_identical_rules_no_discordants(self):
        a, _, gold = self.make_rules()
        result = paired_fixed_rules(a, a, gold, n_bootstrap=500)
        assert result.far_mcnemar_pvalue is None
        assert result.catch_mcnemar_pvalue is None
        assert "nothing to test" in result.summary()
        assert "not equal" in result.summary()

    def test_cluster_units(self):
        a, b, gold = self.make_rules()
        ids = np.repeat(np.arange(100), 4)
        result = paired_fixed_rules(a, b, gold, cluster_ids=ids, n_bootstrap=500)
        assert result.unit == "cluster"
        assert result.benign_units + result.signal_units == 100

    def test_mismatched_lengths_refuse(self):
        a, b, gold = self.make_rules()
        with pytest.raises(ValidationError, match="align"):
            paired_fixed_rules(a, b, gold[:-1])

    def test_abstention_refuses(self):
        with pytest.raises(ValidationError, match="map abstention"):
            paired_fixed_rules(
                np.array([1, 2]), np.array([1, 0]), np.array([0, 1])
            )

    def test_bad_bootstrap_refuses(self):
        a, b, gold = self.make_rules()
        with pytest.raises(ValidationError, match="n_bootstrap"):
            paired_fixed_rules(a, b, gold, n_bootstrap=0)

    def test_empty_side_refuses(self):
        with pytest.raises(ValidationError, match="both benign and signal"):
            paired_fixed_rules(
                np.array([1, 0]), np.array([1, 1]), np.array([1, 1])
            )

    def test_summary_mentions_two_tests(self):
        a, b, gold = self.make_rules()
        text = paired_fixed_rules(a, b, gold, n_bootstrap=500).summary()
        assert "false alarms (benign units)" in text
        assert "catch (signal units)" in text
        assert "pooled test would conflate" in text
