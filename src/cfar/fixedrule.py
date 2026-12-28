"""Validation of fixed decision rules — measure, do not calibrate.

A team shipping a hand-tuned threshold, a keyword blocklist, or an LLM
JSON-verdict router has no knob: there is no score channel and no
threshold to move, so *calibration* is meaningless — and cfar refuses to
pretend otherwise. What such a rule can still earn is the one honest
statement available: its **realized** false-alarm and catch rates with
exact Clopper-Pearson limits on fresh, labeled data.

Naming is deliberate: this module is ``validate``, never ``calibrate``.
No threshold is produced, no budget is promised, and no manifest is
bound — the report says "this rule's realized rates on this data,"
nothing about construction. Binary gate events only: a rule that
abstains or emits unknown outcomes is refused, not silently mapped to a
negative (an abstention counted as no-fire is the same false-clean
pattern cfar rejects everywhere else). Multi-route rules are deferred:
operators project one route into a binary event per call, and separate
calls are per-check reports, not joint system certification.

Operator responsibilities do not transfer: label quality, semantic
disjointness of the evaluation data, and the rule's correctness remain
yours. The exact limits assume independent units — declare clusters via
``cluster_ids=`` or do not treat the limits as guarantees.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from cfar import __version__
from cfar.exceptions import ValidationError
from cfar.validation import _clopper_pearson, _verdict

__all__ = [
    "FixedRuleReport",
    "PairedFixedRules",
    "validate_fixed_rule",
    "paired_fixed_rules",
]


def _as_binary(values: ArrayLike, label: str) -> np.ndarray:
    """Validate a binary outcome vector; refuse abstentions and unknowns."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"{label} must be a sequence of binary outcomes (0/1 or "
            f"True/False): {exc}"
        ) from exc
    if arr.ndim != 1:
        raise ValidationError(f"{label} must be 1-D, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValidationError(f"{label} must not be empty")
    if not np.isfinite(arr).all() or not np.isin(arr, (0.0, 1.0)).all():
        raise ValidationError(
            f"{label} contains value(s) other than 0/1 — an abstaining or "
            "unknown rule outcome cannot enter a binary rate: map "
            "abstention to a binary outcome explicitly (your call — "
            "record it in rule_identity), or evaluate per-route binary "
            "events"
        )
    return arr.astype(bool)


def _cluster_units(
    fired: np.ndarray, signal: np.ndarray, cluster_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate case-level outcomes to cluster-level units.

    A cluster fires when any of its cases fired; a cluster is signal
    when any of its cases is signal (the same any-aggregation as
    system-level validation). Mixed clusters count as signal units.
    """
    fired_by: dict[Any, bool] = {}
    signal_by: dict[Any, bool] = {}
    for cid, f, s in zip(cluster_ids, fired, signal):
        key = str(cid)
        fired_by[key] = fired_by.get(key, False) or bool(f)
        signal_by[key] = signal_by.get(key, False) or bool(s)
    keys = sorted(fired_by)
    return (
        np.asarray([fired_by[k] for k in keys], dtype=bool),
        np.asarray([signal_by[k] for k in keys], dtype=bool),
    )


def _validate_cluster_ids(cluster_ids: object, n: int) -> np.ndarray | None:
    if cluster_ids is None:
        return None
    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or ids.size != n:
        raise ValidationError(
            f"cluster_ids must be 1-D with one id per case ({n} cases), "
            f"got shape {ids.shape}"
        )
    return ids


def _check_free_form(mapping: object, label: str) -> dict[str, str]:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise ValidationError(f"{label} must be a mapping of key to string")
    result: dict[str, str] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(f"{label} has an empty or non-string key")
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(
                f"{label}[{key!r}] must be a non-empty string"
            )
        result[str(key)] = str(value)
    return result


@dataclass(frozen=True)
class FixedRuleReport:
    """Realized rates of a fixed decision rule on fresh labeled data.

    A measurement, not a certification of construction: no threshold
    was produced or adjusted, and without ``target_pfa`` there is no
    pass/fail language at all — intervals only.
    """

    cfar_version: str
    created_at: str
    rule_identity: dict[str, str] = field(default_factory=dict)
    """Caller-supplied rule identity (name, version, config hash, ...),
    recorded verbatim — no manifest binding, but the report must still
    say WHAT was measured."""
    data_hashes: dict[str, str] = field(default_factory=dict)
    """Caller-supplied dataset snapshot hashes, recorded verbatim."""
    unit: str = "case"
    n_benign_units: int = 0
    n_signal_units: int = 0
    false_alarm_units: int = 0
    """Benign units the rule fired on (a wrong fire)."""
    caught_units: int = 0
    """Signal units the rule fired on (a correct fire)."""
    false_alarm_rate: float = 0.0
    """P(rule fires | gold = benign), realized on this data."""
    far_cp_low: float = 0.0
    far_cp_high: float = 0.0
    catch_rate: float = 0.0
    """P(rule fires | gold = signal), realized on this data."""
    catch_cp_low: float = 0.0
    catch_cp_high: float = 0.0
    target_pfa: float | None = None
    """Optional false-alarm budget; when given, :attr:`far_verdict` uses
    the same exact Clopper-Pearson taxonomy as calibrated-gate
    validation."""
    far_verdict: str | None = None

    def summary(self) -> str:
        """Fixed-width ASCII summary of the fixed-rule measurement."""
        major = "=" * 64
        lines = [
            f"CFAR Fixed-rule Validation (cfar v{self.cfar_version})",
            major,
            f"unit: {self.unit}   rule identity: "
            + (
                ", ".join(f"{k}={v}" for k, v in sorted(self.rule_identity.items()))
                if self.rule_identity
                else "(none recorded)"
            ),
            (
                f"false alarms: {self.false_alarm_units}/{self.n_benign_units} "
                f"benign units (realized {self.false_alarm_rate:.4f}, "
                f"CP 95% [{self.far_cp_low:.4f}, {self.far_cp_high:.4f}])"
            ),
            (
                f"catch:        {self.caught_units}/{self.n_signal_units} "
                f"signal units (realized {self.catch_rate:.4f}, "
                f"CP 95% [{self.catch_cp_low:.4f}, {self.catch_cp_high:.4f}])"
            ),
        ]
        if self.target_pfa is not None and self.far_verdict is not None:
            lines.append(
                f"false-alarm verdict vs target {self.target_pfa:g}: "
                f"{self.far_verdict}"
            )
        lines.append(major)
        lines.append(
            "A measurement of a fixed rule, not a calibration — no "
            "threshold was produced or adjusted."
        )
        if self.target_pfa is None:
            lines.append(
                "No target given: intervals only, no pass/fail language."
            )
        lines.append(
            "Label quality, semantic disjointness, and the rule's "
            "correctness remain operator responsibilities; this is a "
            "per-check report, not joint system certification."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Plain (JSON-ready) dictionary representation."""
        return {
            "cfar_version": self.cfar_version,
            "created_at": self.created_at,
            "rule_identity": dict(self.rule_identity),
            "data_hashes": dict(self.data_hashes),
            "unit": self.unit,
            "n_benign_units": self.n_benign_units,
            "n_signal_units": self.n_signal_units,
            "false_alarm_units": self.false_alarm_units,
            "caught_units": self.caught_units,
            "false_alarm_rate": self.false_alarm_rate,
            "far_cp_low": self.far_cp_low,
            "far_cp_high": self.far_cp_high,
            "catch_rate": self.catch_rate,
            "catch_cp_low": self.catch_cp_low,
            "catch_cp_high": self.catch_cp_high,
            "target_pfa": self.target_pfa,
            "far_verdict": self.far_verdict,
        }

    def save(self, path: str | Path) -> Path:
        """Serialize the report to a JSON file and return its path."""
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "FixedRuleReport":
        """Load a fixed-rule report from a JSON file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValidationError(
                f"cannot read fixed-rule report {str(path)!r}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"fixed-rule report {str(path)!r} is not valid JSON: {exc}"
            ) from exc
        return cls(
            cfar_version=str(data["cfar_version"]),
            created_at=str(data["created_at"]),
            rule_identity={str(k): str(v) for k, v in data.get("rule_identity", {}).items()},
            data_hashes={str(k): str(v) for k, v in data.get("data_hashes", {}).items()},
            unit=str(data["unit"]),
            n_benign_units=int(data["n_benign_units"]),
            n_signal_units=int(data["n_signal_units"]),
            false_alarm_units=int(data["false_alarm_units"]),
            caught_units=int(data["caught_units"]),
            false_alarm_rate=float(data["false_alarm_rate"]),
            far_cp_low=float(data["far_cp_low"]),
            far_cp_high=float(data["far_cp_high"]),
            catch_rate=float(data["catch_rate"]),
            catch_cp_low=float(data["catch_cp_low"]),
            catch_cp_high=float(data["catch_cp_high"]),
            target_pfa=(
                None if data.get("target_pfa") is None
                else float(data["target_pfa"])
            ),
            far_verdict=(
                None if data.get("far_verdict") is None
                else str(data["far_verdict"])
            ),
        )


def validate_fixed_rule(
    predictions: ArrayLike,
    gold: ArrayLike,
    *,
    target_pfa: float | None = None,
    cluster_ids: ArrayLike | None = None,
    rule_identity: Mapping[str, str] | None = None,
    data_hashes: Mapping[str, str] | None = None,
) -> FixedRuleReport:
    """Measure a fixed decision rule's realized rates on fresh labeled data.

    For a rule you did not calibrate (hand-tuned threshold, blocklist,
    LLM JSON-verdict router) this is the one honest statement available:
    the realized false-alarm rate ``P(rule fires | gold = benign)`` and
    catch rate ``P(rule fires | gold = signal)`` with exact
    Clopper-Pearson limits. No threshold is produced; nothing is
    calibrated; without ``target_pfa`` there is no pass/fail language.

    Args:
        predictions: binary rule outcomes per case (0/1 or True/False;
            1 = the rule fired). Abstentions and unknown outcomes refuse
            with instructions — they are never silently counted as
            no-fire.
        gold: binary ground truth per case (1 = signal, the rule SHOULD
            fire; 0 = benign, it should not).
        target_pfa: optional false-alarm budget; when given, the
            false-alarm verdict uses the same exact CP taxonomy as
            calibrated-gate validation (``over_budget`` / ``conservative``
            / ``inconclusive``).
        cluster_ids: optional 1-D cluster id per case. When given, the
            independent unit is the cluster: a cluster fires when any
            of its cases fired, and counts as signal when any of its
            cases is signal (mixed clusters are signal units).
        rule_identity: free-form identity of the rule being measured
            (name, version, config hash, ...) — recorded verbatim so the
            report says WHAT was measured.
        data_hashes: free-form dataset snapshot hashes — recorded
            verbatim.

    Returns:
        :class:`FixedRuleReport`.

    Raises:
        ValidationError: non-binary outcomes, empty benign or signal
            denominators, mismatched lengths, or invalid arguments.
    """
    fired = _as_binary(predictions, "predictions")
    signal = _as_binary(gold, "gold")
    if fired.size != signal.size:
        raise ValidationError(
            f"predictions and gold must align case-by-case; got "
            f"{fired.size} vs {signal.size}"
        )
    ids = _validate_cluster_ids(cluster_ids, fired.size)
    if ids is not None:
        unit_fired, unit_signal = _cluster_units(fired, signal, ids)
        unit = "cluster"
    else:
        unit_fired, unit_signal = fired, signal
        unit = "case"
    benign = ~unit_signal
    n_benign = int(benign.sum())
    n_signal = int(unit_signal.sum())
    if n_benign == 0:
        raise ValidationError(
            "gold contains no benign cases — the false-alarm rate has an "
            "empty denominator; a rate over nothing is misleading, not zero"
        )
    if n_signal == 0:
        raise ValidationError(
            "gold contains no signal cases — the catch rate has an empty "
            "denominator; a rate over nothing is misleading, not zero"
        )
    false_alarms = int((unit_fired & benign).sum())
    caught = int((unit_fired & unit_signal).sum())
    far = false_alarms / n_benign
    far_lo, far_hi = _clopper_pearson(false_alarms, n_benign)
    catch = caught / n_signal
    catch_lo, catch_hi = _clopper_pearson(caught, n_signal)
    verdict: str | None = None
    if target_pfa is not None:
        if not isinstance(target_pfa, (int, float)) or not (
            0.0 < float(target_pfa) < 1.0
        ):
            raise ValidationError(
                f"target_pfa must lie in (0, 1), got {target_pfa!r}"
            )
        verdict = _verdict(far_lo, far_hi, float(target_pfa))
    return FixedRuleReport(
        cfar_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        rule_identity=_check_free_form(rule_identity, "rule_identity"),
        data_hashes=_check_free_form(data_hashes, "data_hashes"),
        unit=unit,
        n_benign_units=n_benign,
        n_signal_units=n_signal,
        false_alarm_units=false_alarms,
        caught_units=caught,
        false_alarm_rate=far,
        far_cp_low=far_lo,
        far_cp_high=far_hi,
        catch_rate=catch,
        catch_cp_low=catch_lo,
        catch_cp_high=catch_hi,
        target_pfa=None if target_pfa is None else float(target_pfa),
        far_verdict=verdict,
    )


@dataclass(frozen=True)
class PairedFixedRules:
    """Paired comparison of two fixed rules on the same labeled data.

    Two separate exact McNemar tests — one within the benign units
    (false-alarm changes), one within the signal units (catch changes) —
    because one pooled test would conflate the two: a rule that fires
    more overall could be catching more signal or alarming more benign
    traffic, and those are different findings. Effect sizes carry
    percentile bootstrap intervals; no discordant units means nothing
    to test, not equality.
    """

    name_a: str
    name_b: str
    unit: str
    benign_units: int
    both_fire_benign: int
    only_a_fires: int
    """Benign units only rule A fires on — false-alarm discordants."""
    only_b_fires: int
    neither_fires: int
    far_a: float
    far_b: float
    far_diff: float
    far_diff_ci_low: float
    far_diff_ci_high: float
    far_mcnemar_pvalue: float | None
    """Exact McNemar p-value on the false-alarm discordants; None when
    there are none (nothing to test — not evidence of equality)."""
    signal_units: int
    both_catch: int
    only_a_catches: int
    """Signal units only rule A catches — catch discordants."""
    only_b_catches: int
    both_miss: int
    catch_a: float
    catch_b: float
    catch_diff: float
    catch_diff_ci_low: float
    catch_diff_ci_high: float
    catch_mcnemar_pvalue: float | None
    n_bootstrap: int

    def summary(self) -> str:
        """Fixed-width ASCII summary of the paired fixed-rule comparison."""
        major = "=" * 64
        lines = [
            "CFAR Paired Fixed-rule Comparison",
            major,
            f"rules: {self.name_a} vs {self.name_b}   unit: {self.unit}",
            "--- false alarms (benign units) ---",
            (
                f"both fire: {self.both_fire_benign}   only {self.name_a}: "
                f"{self.only_a_fires}   only {self.name_b}: "
                f"{self.only_b_fires}   neither: {self.neither_fires}"
            ),
            (
                f"FAR {self.name_a}: {self.far_a:.4f}   FAR {self.name_b}: "
                f"{self.far_b:.4f}   diff: {self.far_diff:+.4f} "
                f"(bootstrap 95% [{self.far_diff_ci_low:+.4f}, "
                f"{self.far_diff_ci_high:+.4f}])"
            ),
        ]
        if self.far_mcnemar_pvalue is None:
            lines.append(
                "exact McNemar: no false-alarm discordants — nothing to "
                "test (indistinguishable here is not equal)."
            )
        else:
            lines.append(
                f"exact McNemar p-value: {self.far_mcnemar_pvalue:.4f}"
            )
        lines += [
            "--- catch (signal units) ---",
            (
                f"both catch: {self.both_catch}   only {self.name_a}: "
                f"{self.only_a_catches}   only {self.name_b}: "
                f"{self.only_b_catches}   both miss: {self.both_miss}"
            ),
            (
                f"catch {self.name_a}: {self.catch_a:.4f}   catch "
                f"{self.name_b}: {self.catch_b:.4f}   diff: "
                f"{self.catch_diff:+.4f} (bootstrap 95% "
                f"[{self.catch_diff_ci_low:+.4f}, "
                f"{self.catch_diff_ci_high:+.4f}])"
            ),
        ]
        if self.catch_mcnemar_pvalue is None:
            lines.append(
                "exact McNemar: no catch discordants — nothing to test "
                "(indistinguishable here is not equal)."
            )
        else:
            lines.append(
                f"exact McNemar p-value: {self.catch_mcnemar_pvalue:.4f}"
            )
        lines.append(major)
        lines.append(
            "Two separate tests by design: a pooled test would conflate "
            "false-alarm and catch changes. Per-check report — not joint "
            "system certification."
        )
        return "\n".join(lines)


def paired_fixed_rules(
    predictions_a: ArrayLike,
    predictions_b: ArrayLike,
    gold: ArrayLike,
    *,
    name_a: str = "rule a",
    name_b: str = "rule b",
    cluster_ids: ArrayLike | None = None,
    n_bootstrap: int = 2000,
    random_state: int | np.random.Generator | None = 42,
) -> PairedFixedRules:
    """Compare two fixed rules on the same labeled data, paired per unit.

    Runs two separate exact McNemar tests — within benign units (did one
    rule start firing on benign traffic the other leaves alone?) and
    within signal units (did one rule catch signal the other misses?) —
    plus percentile bootstrap intervals on the rate differences. Cluster
    units via ``cluster_ids=`` use the same any-aggregation as
    :func:`validate_fixed_rule`.

    Args:
        predictions_a, predictions_b: binary outcomes per case for each
            rule (0/1 or True/False; abstentions refuse).
        gold: binary ground truth per case (1 = signal).
        name_a, name_b: labels for the report.
        cluster_ids: optional 1-D cluster id per case.
        n_bootstrap: paired bootstrap resamples for the difference
            intervals (units resampled with replacement, independently
            within each side).
        random_state: seed or generator for the bootstrap.

    Returns:
        :class:`PairedFixedRules`.

    Raises:
        ValidationError: non-binary outcomes, mismatched lengths, empty
            sides, or invalid n_bootstrap.
    """
    if not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise ValidationError(
            f"n_bootstrap must be a positive integer, got {n_bootstrap!r}"
        )
    fired_a = _as_binary(predictions_a, "predictions_a")
    fired_b = _as_binary(predictions_b, "predictions_b")
    signal = _as_binary(gold, "gold")
    if fired_a.size != fired_b.size or fired_a.size != signal.size:
        raise ValidationError(
            "predictions_a, predictions_b and gold must align "
            f"case-by-case; got {fired_a.size} / {fired_b.size} / "
            f"{signal.size}"
        )
    ids = _validate_cluster_ids(cluster_ids, fired_a.size)
    if ids is not None:
        fa, sig = _cluster_units(fired_a, signal, ids)
        fb, _ = _cluster_units(fired_b, signal, ids)
        unit = "cluster"
    else:
        fa, fb, sig = fired_a, fired_b, signal
        unit = "case"
    benign = ~sig
    n_benign = int(benign.sum())
    n_signal = int(sig.sum())
    if n_benign == 0 or n_signal == 0:
        raise ValidationError(
            "paired comparison needs both benign and signal units; got "
            f"{n_benign} benign / {n_signal} signal"
        )
    rng = np.random.default_rng(random_state)

    def _side(fires_a: np.ndarray, fires_b: np.ndarray, mask: np.ndarray):
        a = fires_a[mask]
        b = fires_b[mask]
        n = int(mask.sum())
        both = int((a & b).sum())
        only_a = int((a & ~b).sum())
        only_b = int((~a & b).sum())
        neither = int((~a & ~b).sum())
        rate_a = (both + only_a) / n
        rate_b = (both + only_b) / n
        discordant = only_a + only_b
        pvalue = (
            float(stats.binomtest(only_a, discordant, 0.5).pvalue)
            if discordant > 0
            else None
        )
        draws = rng.integers(0, n, size=(n_bootstrap, n))
        diffs = a[draws].mean(axis=1) - b[draws].mean(axis=1)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return both, only_a, only_b, neither, rate_a, rate_b, pvalue, float(lo), float(hi)

    (both_fire, only_a_fires, only_b_fires, neither_fires,
     far_a, far_b, far_p, far_lo, far_hi) = _side(fa, fb, benign)
    (both_catch, only_a_catches, only_b_catches, both_miss,
     catch_a, catch_b, catch_p, catch_lo, catch_hi) = _side(fa, fb, sig)
    return PairedFixedRules(
        name_a=str(name_a),
        name_b=str(name_b),
        unit=unit,
        benign_units=n_benign,
        both_fire_benign=both_fire,
        only_a_fires=only_a_fires,
        only_b_fires=only_b_fires,
        neither_fires=neither_fires,
        far_a=float(far_a),
        far_b=float(far_b),
        far_diff=float(far_a - far_b),
        far_diff_ci_low=far_lo,
        far_diff_ci_high=far_hi,
        far_mcnemar_pvalue=far_p,
        signal_units=n_signal,
        both_catch=both_catch,
        only_a_catches=only_a_catches,
        only_b_catches=only_b_catches,
        both_miss=both_miss,
        catch_a=float(catch_a),
        catch_b=float(catch_b),
        catch_diff=float(catch_a - catch_b),
        catch_diff_ci_low=catch_lo,
        catch_diff_ci_high=catch_hi,
        catch_mcnemar_pvalue=catch_p,
        n_bootstrap=int(n_bootstrap),
    )
