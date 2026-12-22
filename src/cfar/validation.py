"""Independent held-out validation of a calibration.

Calibration derives a cutoff from an H0 sample, so the reference PFA
reported at calibration time is near the target *by construction* — it is
not evidence about fresh traffic. This module closes that gap: it
evaluates the calibrated thresholds on a **fresh, independent** held-out
H0 sample and reports the realized false-alarm rate with exact
Clopper-Pearson 95% limits.

Three entry levels, mirroring the calibration API:

* :func:`validate_pfa` — raw held-out score arrays.
* :func:`validate_from_texts` — held-out texts + the same ``ScoreFn``.
* :func:`validate_from_dataset` — a held-out labeled dataset file.

Split protection is built in. At the text/dataset levels cfar recorded a
full SHA-256 hash per calibration case in the manifest; validation
intersects the **manifest-wide union** of recorded hashes (H0 and H1,
all routes) with the union of every held-out case — cross-route and
cross-partition leakage both count, duplicates count, and detected
overlap always refuses. ``allow_overlap=True`` overrides the refusal and
stamps the report ``contaminated=True`` — the statistical verdicts are
then descriptive only. Precedence is ``True > None > False``: ``None``
means no overlap was found but coverage is incomplete (legacy manifests,
raw-score calibration); ``False`` requires complete hash coverage and
zero overlap. At the raw-score level only exact overlap is detectable
(order-invariant identical-sample match against the stored H0/H1
samples); non-identical arrays do not prove zero overlap under ties, so
raw-score validation reports ``contaminated=None`` unless an exact
overlap is acknowledged.

Honesty notes, by design:

* Verdicts come from exact Clopper-Pearson 95% limits: ``over_budget``
  (lower limit above the target), ``conservative`` (upper limit below),
  ``inconclusive`` (otherwise). Non-rejection is not proof of
  calibration — hence ``inconclusive``, not "consistent". There is no
  global "validated" verdict: per-route checks are per-check, and
  monitoring many routes inflates the family-wise flag rate.
* Case hashes detect exact-case overlap only — not near-duplicates —
  and a hash is not anonymization.
* Text/dataset validation verifies the scorer identity and prompt hash
  recorded in the manifest when you supply them; a mismatch refuses.
  Without them the report says ``identity_checked=False``.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from cfar import __version__
from cfar.exceptions import ValidationError
from cfar.harness import _case_hashes
from cfar.manifest import CalibrationManifest

__all__ = [
    "RouteValidation",
    "ValidationReport",
    "validate_pfa",
    "validate_from_texts",
    "validate_from_dataset",
]

_MIN_HELDOUT = 20
_CP_ALPHA = 0.05


def _clopper_pearson(exceedances: int, n: int, alpha: float = _CP_ALPHA) -> tuple[float, float]:
    """Exact Clopper-Pearson confidence limits for a binomial proportion."""
    lo = 0.0 if exceedances == 0 else float(
        stats.beta.ppf(alpha / 2.0, exceedances, n - exceedances + 1)
    )
    hi = 1.0 if exceedances == n else float(
        stats.beta.ppf(1.0 - alpha / 2.0, exceedances + 1, n - exceedances)
    )
    return lo, hi


def _verdict(cp_low: float, cp_high: float, target: float) -> str:
    if cp_low > target:
        return "over_budget"
    if cp_high < target:
        return "conservative"
    return "inconclusive"


def _validate_heldout(scores: ArrayLike, route: str, n_min: int = _MIN_HELDOUT) -> np.ndarray:
    try:
        arr = np.array(scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"held-out scores for route {route!r} must be numeric: {exc}") from exc
    if arr.ndim != 1:
        raise ValidationError(
            f"held-out scores for route {route!r} must be 1-D, got {arr.ndim}-D"
        )
    if arr.size < n_min:
        raise ValidationError(
            f"held-out validation for route {route!r} needs at least {n_min} "
            f"scores, got {arr.size}"
        )
    if not np.isfinite(arr).all():
        raise ValidationError(
            f"held-out scores for route {route!r} must be finite (no NaN or +/- Inf)"
        )
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValidationError(
            f"held-out scores for route {route!r} must lie within [0.0, 1.0]"
        )
    return arr


def _multiset_overlap(calibration: Sequence[str], heldout: Sequence[str]) -> int:
    """Count of shared cases with duplicates counted on both sides."""
    return sum((Counter(calibration) & Counter(heldout)).values())


def _recorded_hash_union(
    manifest: CalibrationManifest,
) -> tuple[Counter, bool]:
    """Manifest-wide multiset of recorded calibration case hashes and
    whether coverage is complete.

    The union spans H0 and H1 across **all routes** — a calibration case
    from any route and either partition contaminates any held-out
    partition. Hash-count/sample-count consistency is enforced: a
    truncated hash list would make split protection falsely clean, so an
    inconsistent manifest refuses loudly as a manifest-integrity error.
    Coverage is incomplete when any route lacks hashes for a partition
    that was calibrated (raw-score level, legacy manifests).
    """
    union: Counter = Counter()
    complete = True
    for artifact in manifest.routes.values():
        if artifact.h0_case_hashes is None:
            complete = False
        else:
            if len(artifact.h0_case_hashes) != artifact.n_samples:
                raise ValidationError(
                    f"route {artifact.route!r}: h0_case_hashes has "
                    f"{len(artifact.h0_case_hashes)} hashes but the manifest "
                    f"records {artifact.n_samples} calibration samples — "
                    "inconsistent manifest (truncated or tampered hash list)"
                )
            union.update(artifact.h0_case_hashes)
        if artifact.h1_case_hashes is None:
            if artifact.n_h1_samples > 0:
                complete = False
        else:
            if len(artifact.h1_case_hashes) != artifact.n_h1_samples:
                raise ValidationError(
                    f"route {artifact.route!r}: h1_case_hashes has "
                    f"{len(artifact.h1_case_hashes)} hashes but the manifest "
                    f"records {artifact.n_h1_samples} H1 samples — "
                    "inconsistent manifest (truncated or tampered hash list)"
                )
            union.update(artifact.h1_case_hashes)
    return union, complete


def _heldout_hash_union(
    h0_cases: Mapping[str, Sequence[str]],
    h1_cases: Mapping[str, Sequence[str]] | None,
) -> Counter:
    """Multiset of full SHA-256 hashes of every held-out case, H0 and H1
    across all routes."""
    union: Counter = Counter()
    for texts in h0_cases.values():
        union.update(_case_hashes(texts))
    if h1_cases:
        for texts in h1_cases.values():
            union.update(_case_hashes(texts))
    return union


def _overlap_refusal(total_overlap: int, allow_overlap: bool) -> None:
    if total_overlap > 0 and not allow_overlap:
        raise ValidationError(
            f"{total_overlap} held-out case(s) overlap the calibration "
            "split (manifest-wide H0+H1 hash union — cross-route and "
            "cross-partition matches count, duplicates counted) — refusing "
            "to validate on the same data. Pass allow_overlap=True for a "
            "contaminated, descriptive-only report."
        )


def _check_identity(
    manifest: CalibrationManifest,
    expected: Mapping[str, Mapping[str, str]],
) -> tuple[bool, list[str]]:
    """Verify the recorded scorer identity where one was recorded.

    Returns ``(identity_checked, unverified_routes)``. Routes in the
    manifest with **no recorded identity** cannot be verified — they are
    listed as unverified, not refused. Routes in ``expected`` that are
    unknown to the manifest remain errors. ``identity_checked=True``
    means every *recorded* identity was covered and matched; the
    unverified list keeps that claim honest.
    """
    unknown = sorted(set(expected) - set(manifest.routes))
    if unknown:
        raise ValidationError(
            f"scorer_identity contains routes absent from the manifest: {unknown}"
        )
    recorded = {r: a.scorer for r, a in manifest.routes.items() if a.scorer}
    unverified = sorted(r for r, a in manifest.routes.items() if not a.scorer)
    if not recorded:
        return False, unverified
    for route, entries in recorded.items():
        supplied = expected.get(route, {})
        if set(entries) - set(supplied):
            return False, unverified
    # strict=True would flag unverified routes as "absent from expected";
    # key completeness for recorded routes is already guaranteed by the
    # coverage loop above, so the partial (non-strict) comparison is exact
    # here.
    mismatches = manifest.verify_identity(
        {route: dict(expected[route]) for route in recorded}
    )
    if mismatches:
        raise ValidationError(
            "held-out validation refuses a scorer that does not match the "
            f"calibration identity: {mismatches}"
        )
    return True, unverified


@dataclass(frozen=True)
class RouteValidation:
    """Held-out validation outcome for one route."""

    route: str
    threshold: float
    target_pfa: float
    n_heldout: int
    n_exceedances: int
    """Held-out H0 scores above the calibrated threshold."""
    realized_pfa: float
    cp_low: float
    cp_high: float
    """Exact Clopper-Pearson 95% limits for ``realized_pfa`` — the basis of
    the verdict."""
    binomial_pvalue: float
    """Two-sided exact binomial p-value against ``target_pfa`` —
    descriptive output; verdicts come from the Clopper-Pearson limits."""
    verdict: str
    """``over_budget`` (CP lower limit above target), ``conservative``
    (CP upper limit below target), or ``inconclusive`` (target inside the
    limits — non-rejection is not proof of calibration)."""
    overlap_count: int | None = None
    """Cases shared with the calibration split: this route's held-out cases
    (H0+H1) matched against the manifest-wide union of recorded calibration
    hashes. Zero means zero matches in what was recorded — completeness of
    coverage is signaled by the report-level ``contaminated`` field, not
    here. None at the raw-score level (no case hashes exist)."""
    identical_sample: bool | None = None
    """Scores level only: the held-out H0 sample is the calibration H0
    sample (order-invariant exact match). None when no raw sample was
    stored."""
    h1_identical_sample: bool | None = None
    """Scores level only: the held-out H1 sample is the calibration H1
    sample (order-invariant exact match). None when no H1 was supplied or
    no calibration H1 sample was stored."""
    shared_score_values: int | None = None
    """Scores level only: held-out values also present in the calibration
    sample — descriptive, ambiguous under ties (saturated scorers share
    values legitimately). None when no raw sample was stored."""
    h1_n: int | None = None
    h1_recall: float | None = None
    recall_cp_low: float | None = None
    recall_cp_high: float | None = None
    """Held-out H1 recall with exact 95% limits, when a held-out signal
    sample was given."""


@dataclass(frozen=True)
class ValidationReport:
    """Bound, honest record of a held-out validation run."""

    cfar_version: str
    created_at: str
    manifest_sha256: str
    """SHA-256 of the validated manifest's canonical JSON — binds this
    report to the exact calibration."""
    contaminated: bool | None
    """True: held-out data overlaps the calibration split (only possible
    with ``allow_overlap=True``; verdicts are descriptive only). False:
    overlap was checked and is zero. None: overlap could not be checked
    (legacy manifest or raw-score calibration without a stored sample)."""
    identity_checked: bool
    """True only when the supplied scorer identity + prompt covered and
    matched everything **recorded** in the manifest. Routes with no
    recorded identity cannot be verified — see :attr:`unverified_routes`;
    True therefore does not mean every route's deployment identity was
    verified."""
    unverified_routes: list[str] = field(default_factory=list)
    """Manifest routes with no recorded scorer identity — their deployment
    identity is unverifiable by construction, listed instead of refused."""
    routes: dict[str, RouteValidation] = field(default_factory=dict)

    def summary(self) -> str:
        """Fixed-width ASCII table of the held-out results."""
        header = (
            f"{'Route':<16} {'n':>6} {'exceed':>6} {'PFA':>7} "
            f"{'CP 95%':<19} {'verdict':<14}"
        )
        major = "=" * len(header)
        lines = [
            f"CFAR Held-out Validation (cfar v{self.cfar_version})",
            major,
            f"manifest sha256 (first 16 of 64): {self.manifest_sha256[:16]}",
            header,
            "-" * len(header),
        ]
        for artifact in self.routes.values():
            cp = f"[{artifact.cp_low:.4f}, {artifact.cp_high:.4f}]"
            lines.append(
                f"{artifact.route:<16} {artifact.n_heldout:>6d} "
                f"{artifact.n_exceedances:>6d} {artifact.realized_pfa:>7.4f} "
                f"{cp:<19} {artifact.verdict:<14}"
            )
            if artifact.h1_recall is not None:
                rcp = f"[{artifact.recall_cp_low:.4f}, {artifact.recall_cp_high:.4f}]"
                lines.append(
                    f"{'  H1 recall':<16} {artifact.h1_n:>6d} {'':>6} "
                    f"{artifact.h1_recall:>7.4f} {rcp:<19}"
                )
        lines.append(major)
        if self.contaminated is True:
            lines.append(
                "CONTAMINATED: held-out data overlaps the calibration split "
                "(allow_overlap=True); verdicts are descriptive only."
            )
        elif self.contaminated is None:
            lines.append(
                "contamination NOT ESTABLISHED: overlap could not be fully "
                "checked (incomplete hash coverage, legacy manifest, or raw "
                "scores where ties make partial overlap uncheckable)."
            )
        else:
            lines.append(
                "no overlap with the calibration split (complete hash "
                "coverage, zero matches)."
            )
        if self.identity_checked:
            lines.append(
                "scorer identity verified against the manifest (recorded routes)."
            )
        else:
            lines.append(
                "scorer identity NOT verified: supply scorer_identity=/prompt= "
                "covering what the manifest recorded."
            )
        if self.unverified_routes:
            lines.append(
                "no identity recorded for: " + ", ".join(self.unverified_routes)
                + " — unverifiable by construction."
            )
        lines.append(
            "Verdicts are per-route exact 95% Clopper-Pearson checks; "
            "inconclusive is not validation, and there is no global "
            "'validated' claim."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Plain (JSON-ready) dictionary representation."""
        return {
            "cfar_version": self.cfar_version,
            "created_at": self.created_at,
            "manifest_sha256": self.manifest_sha256,
            "contaminated": self.contaminated,
            "identity_checked": self.identity_checked,
            "unverified_routes": list(self.unverified_routes),
            "routes": {name: asdict(artifact) for name, artifact in self.routes.items()},
        }

    def save(self, path: str | Path) -> Path:
        """Serialize the report to a JSON file and return its path."""
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ValidationReport":
        """Load a validation report from a JSON file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValidationError(f"cannot read validation report {str(path)!r}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"validation report {str(path)!r} is not valid JSON: {exc}"
            ) from exc
        routes = {
            name: RouteValidation(
                route=str(item["route"]),
                threshold=float(item["threshold"]),
                target_pfa=float(item["target_pfa"]),
                n_heldout=int(item["n_heldout"]),
                n_exceedances=int(item["n_exceedances"]),
                realized_pfa=float(item["realized_pfa"]),
                cp_low=float(item["cp_low"]),
                cp_high=float(item["cp_high"]),
                binomial_pvalue=float(item["binomial_pvalue"]),
                verdict=str(item["verdict"]),
                overlap_count=(
                    None if item.get("overlap_count") is None
                    else int(item["overlap_count"])
                ),
                identical_sample=(
                    None if item.get("identical_sample") is None
                    else bool(item["identical_sample"])
                ),
                h1_identical_sample=(
                    None if item.get("h1_identical_sample") is None
                    else bool(item["h1_identical_sample"])
                ),
                shared_score_values=(
                    None if item.get("shared_score_values") is None
                    else int(item["shared_score_values"])
                ),
                h1_n=None if item.get("h1_n") is None else int(item["h1_n"]),
                h1_recall=(
                    None if item.get("h1_recall") is None else float(item["h1_recall"])
                ),
                recall_cp_low=(
                    None if item.get("recall_cp_low") is None
                    else float(item["recall_cp_low"])
                ),
                recall_cp_high=(
                    None if item.get("recall_cp_high") is None
                    else float(item["recall_cp_high"])
                ),
            )
            for name, item in data["routes"].items()
        }
        return cls(
            cfar_version=str(data["cfar_version"]),
            created_at=str(data["created_at"]),
            manifest_sha256=str(data["manifest_sha256"]),
            contaminated=(
                None if data.get("contaminated") is None else bool(data["contaminated"])
            ),
            identity_checked=bool(data["identity_checked"]),
            unverified_routes=[str(r) for r in data.get("unverified_routes", [])],
            routes=routes,
        )


def _validate_routes(
    manifest: CalibrationManifest,
    heldout_h0: Mapping[str, np.ndarray],
    heldout_h1: Mapping[str, np.ndarray] | None,
    overlap_counts: Mapping[str, int | None],
    identical: Mapping[str, bool | None],
    h1_identical: Mapping[str, bool | None],
    shared_values: Mapping[str, int | None],
) -> dict[str, RouteValidation]:
    routes: dict[str, RouteValidation] = {}
    for route, artifact in manifest.routes.items():
        scores = heldout_h0[route]
        threshold = float(artifact.threshold)
        target = float(artifact.target_pfa)
        n = int(scores.size)
        k = int(np.sum(scores > threshold))
        realized = k / n
        cp_low, cp_high = _clopper_pearson(k, n)
        pvalue = float(stats.binomtest(k, n, target).pvalue)
        h1_n: int | None = None
        recall: float | None = None
        r_lo: float | None = None
        r_hi: float | None = None
        if heldout_h1 is not None and route in heldout_h1:
            h1_scores = heldout_h1[route]
            h1_n = int(h1_scores.size)
            hits = int(np.sum(h1_scores > threshold))
            recall = hits / h1_n
            r_lo, r_hi = _clopper_pearson(hits, h1_n)
        routes[route] = RouteValidation(
            route=route,
            threshold=threshold,
            target_pfa=target,
            n_heldout=n,
            n_exceedances=k,
            realized_pfa=realized,
            cp_low=cp_low,
            cp_high=cp_high,
            binomial_pvalue=pvalue,
            verdict=_verdict(cp_low, cp_high, target),
            overlap_count=overlap_counts.get(route),
            identical_sample=identical.get(route),
            h1_identical_sample=h1_identical.get(route),
            shared_score_values=shared_values.get(route),
            h1_n=h1_n,
            h1_recall=recall,
            recall_cp_low=r_lo,
            recall_cp_high=r_hi,
        )
    return routes


def _identical_multiset(a: np.ndarray, b: np.ndarray) -> bool:
    """Order-invariant exact multiset equality of two score samples."""
    return a.size == b.size and np.array_equal(np.sort(a), np.sort(b))


def _require_full_coverage(
    manifest: CalibrationManifest, supplied: Mapping[str, np.ndarray]
) -> None:
    missing = sorted(set(manifest.routes) - set(supplied))
    if missing:
        raise ValidationError(
            f"held-out validation requires every calibrated route; missing: "
            f"{missing} — a partially validated manifest is a footgun"
        )
    unknown = sorted(set(supplied) - set(manifest.routes))
    if unknown:
        raise ValidationError(
            f"held-out data contains routes absent from the manifest: {unknown}"
        )


def validate_pfa(
    manifest: CalibrationManifest,
    heldout_h0_scores: Mapping[str, ArrayLike],
    *,
    h1_scores: Mapping[str, ArrayLike] | None = None,
    allow_overlap: bool = False,
) -> ValidationReport:
    """Validate the calibrated thresholds on a fresh held-out H0 sample.

    Args:
        manifest: the calibration to validate.
        heldout_h0_scores: mapping of route name to a fresh, independent
            benign sample (n >= 20 per route, bounded ``[0, 1]``).
        h1_scores: optional held-out signal sample per route, for a
            recall check with exact 95% limits.
        allow_overlap: when True, proceed even if the held-out sample IS
            the calibration sample (order-invariant exact match); the
            report is stamped ``contaminated=True`` and the verdicts are
            descriptive only.

    Returns:
        :class:`ValidationReport` bound to the manifest via its canonical
        SHA-256.

    Raises:
        ValidationError: unknown or missing routes, invalid scores, or a
            held-out sample identical to the calibration sample without
            ``allow_overlap=True``.
    """
    if not isinstance(heldout_h0_scores, Mapping) or not heldout_h0_scores:
        raise ValidationError(
            "heldout_h0_scores must be a non-empty mapping of route name to score array"
        )
    _require_full_coverage(manifest, heldout_h0_scores)
    heldout = {
        route: _validate_heldout(scores, route)
        for route, scores in heldout_h0_scores.items()
    }
    heldout_h1: dict[str, np.ndarray] | None = None
    if h1_scores is not None:
        if not isinstance(h1_scores, Mapping):
            raise ValidationError("h1_scores must be a mapping of route name to score array")
        unknown = sorted(set(h1_scores) - set(manifest.routes))
        if unknown:
            raise ValidationError(
                f"h1_scores contains routes absent from the manifest: {unknown}"
            )
        heldout_h1 = {
            route: _validate_heldout(scores, route)
            for route, scores in h1_scores.items()
        }
    overlap_counts: dict[str, int | None] = {}
    identical: dict[str, bool | None] = {}
    h1_identical: dict[str, bool | None] = {}
    shared_values: dict[str, int | None] = {}
    any_identical = False
    for route, artifact in manifest.routes.items():
        stored = artifact.h0_sample
        live = heldout[route]
        if stored is None:
            identical[route] = None
            shared_values[route] = None
        else:
            stored_arr = np.asarray(stored, dtype=np.float64)
            same = _identical_multiset(live, stored_arr)
            identical[route] = bool(same)
            shared_values[route] = int(np.isin(live, stored_arr).sum())
            if same:
                any_identical = True
        if heldout_h1 is not None and route in heldout_h1:
            stored_h1 = artifact.h1_sample
            if stored_h1 is None:
                h1_identical[route] = None  # partition explicitly unchecked
            else:
                same_h1 = _identical_multiset(
                    heldout_h1[route], np.asarray(stored_h1, dtype=np.float64)
                )
                h1_identical[route] = bool(same_h1)
                if same_h1:
                    any_identical = True
        else:
            h1_identical[route] = None
        overlap_counts[route] = None  # no case hashes at this level
        if identical[route] or h1_identical[route]:
            if not allow_overlap:
                raise ValidationError(
                    f"route {route!r}: the held-out sample IS the calibration "
                    "sample (order-invariant exact match) — in-sample "
                    "evaluation is not validation. Pass allow_overlap=True "
                    "to proceed with a contaminated report."
                )
    routes = _validate_routes(
        manifest, heldout, heldout_h1, overlap_counts, identical,
        h1_identical, shared_values,
    )
    # Raw scores can never PROVE zero overlap: ties make partial overlap
    # uncheckable, so unless an exact overlap was acknowledged the honest
    # verdict is None — never False.
    contaminated: bool | None = True if any_identical else None
    return ValidationReport(
        cfar_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=manifest.canonical_sha256(),
        contaminated=contaminated,
        identity_checked=False,  # no scorer at the raw-score level
        unverified_routes=sorted(
            r for r, a in manifest.routes.items() if not a.scorer
        ),
        routes=routes,
    )


def validate_from_texts(
    manifest: CalibrationManifest,
    scorers: "ScoreFn | Mapping[str, ScoreFn]",  # noqa: F821
    heldout_h0_texts: Mapping[str, Sequence[str]],
    *,
    h1_texts: Mapping[str, Sequence[str]] | None = None,
    prompts: Mapping[str, str] | None = None,
    scorer_identity: Mapping[str, Mapping[str, str]] | None = None,
    allow_overlap: bool = False,
) -> ValidationReport:
    """Validate on held-out texts scored by the same ``ScoreFn``.

    Refuses when any held-out case (H0 or H1, any route) was part of the
    calibration split (H0 or H1, any route) — the check is a manifest-wide
    multiset intersection of full SHA-256 case hashes, so cross-route and
    cross-partition leakage both count. ``allow_overlap=True`` stamps the
    report contaminated. Verifies the recorded scorer identity and prompt
    hash when ``scorer_identity=`` / ``prompts=`` cover them.
    """
    from cfar.harness import (
        _resolve_scorers,
        _score_datasets,
        _validate_texts,
    )

    h0, h1 = _validate_texts(heldout_h0_texts, h1_texts)
    route_fns = _resolve_scorers(scorers, h0)
    _require_full_coverage(manifest, h0)
    recorded_union, coverage_complete = _recorded_hash_union(manifest)
    heldout_union = _heldout_hash_union(h0, h1)
    total_overlap = sum((recorded_union & heldout_union).values())
    _overlap_refusal(total_overlap, allow_overlap)
    overlap_counts: dict[str, int | None] = {}
    for route in manifest.routes:
        route_union = Counter(_case_hashes(h0[route]))
        if h1 is not None and route in h1:
            route_union.update(_case_hashes(h1[route]))
        overlap_counts[route] = sum((recorded_union & route_union).values())
    h0_scores, h1_scores = _score_datasets(route_fns, h0, h1, name="validator")
    expected_identity: dict[str, dict[str, str]] = {}
    if scorer_identity is not None:
        for route, entries in scorer_identity.items():
            expected_identity.setdefault(route, {}).update(entries)
    if prompts is not None:
        import hashlib as _hashlib

        for route, prompt in prompts.items():
            digest = _hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            expected_identity.setdefault(route, {})["prompt_sha256"] = digest
            recorded_prompt = manifest.routes[route].prompt if route in manifest.routes else None
            if recorded_prompt is not None and recorded_prompt != prompt:
                raise ValidationError(
                    f"route {route!r}: the supplied prompt differs from the "
                    "recorded calibration prompt — this validation would "
                    "evaluate a different scorer."
                )
    identity_checked, unverified = _check_identity(manifest, expected_identity)
    identical = {route: None for route in manifest.routes}
    h1_identical = {route: None for route in manifest.routes}
    shared_values = {route: None for route in manifest.routes}
    routes = _validate_routes(
        manifest, h0_scores, h1_scores, overlap_counts, identical,
        h1_identical, shared_values,
    )
    contaminated: bool | None
    if total_overlap > 0:
        contaminated = True
    elif not coverage_complete:
        contaminated = None
    else:
        contaminated = False
    return ValidationReport(
        cfar_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=manifest.canonical_sha256(),
        contaminated=contaminated,
        identity_checked=identity_checked,
        unverified_routes=unverified,
        routes=routes,
    )


def validate_from_dataset(
    manifest: CalibrationManifest,
    scorer: "ScoreFn",  # noqa: F821
    records: "str | Path | Sequence[Mapping[str, str] | DatasetRecord]",  # noqa: F821
    *,
    route: str,
    signal_label: str,
    prompt: str | None = None,
    scorer_identity: Mapping[str, str] | None = None,
    allow_overlap: bool = False,
) -> ValidationReport:
    """Validate on a held-out labeled dataset (``{"case", "label"}`` schema).

    The dataset is partitioned by label exactly as in calibration: benign
    records validate the PFA, ``signal_label`` records validate recall.
    Refuses when any held-out case (either label) was part of the
    calibration split (either partition, any route) — manifest-wide hash
    union, so cross-label and cross-route leakage both count. This is the
    single-route entry point; multi-route manifests are rejected (use
    :func:`validate_pfa` or :func:`validate_from_texts`).
    """
    from cfar.harness import _check_name, _resolve_dataset

    _check_name(route, "route")
    _check_name(signal_label, "signal_label")
    if route not in manifest.routes:
        raise ValidationError(
            f"route {route!r} is absent from the manifest; calibrated routes: "
            f"{sorted(manifest.routes)}"
        )
    if len(manifest.routes) != 1:
        raise ValidationError(
            "validate_from_dataset is the single-route entry point; the "
            f"manifest has {len(manifest.routes)} routes "
            f"({sorted(manifest.routes)}). Use validate_pfa or "
            "validate_from_texts for multi-route manifests."
        )
    h0_cases, h1_cases = _resolve_dataset(records, signal_label)
    artifact = manifest.routes[route]
    recorded_union, coverage_complete = _recorded_hash_union(manifest)
    heldout_union = _heldout_hash_union({route: h0_cases}, {route: h1_cases} if h1_cases else None)
    total_overlap = sum((recorded_union & heldout_union).values())
    _overlap_refusal(total_overlap, allow_overlap)
    h0_scores, h1_scores = _score_single(scorer, h0_cases, h1_cases)
    expected_identity: dict[str, dict[str, str]] = {}
    if scorer_identity is not None:
        expected_identity[route] = dict(scorer_identity)
    if prompt is not None:
        import hashlib as _hashlib

        expected_identity.setdefault(route, {})["prompt_sha256"] = _hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()
        if artifact.prompt is not None and artifact.prompt != prompt:
            raise ValidationError(
                f"route {route!r}: the supplied prompt differs from the "
                "recorded calibration prompt — this validation would "
                "evaluate a different scorer."
            )
    identity_checked, unverified = _check_identity(manifest, expected_identity)
    overlap_counts = {route: total_overlap}
    identical = {route: None}
    h1_identical = {route: None}
    shared_values = {route: None}
    routes = _validate_routes(
        manifest, {route: h0_scores},
        None if h1_scores is None else {route: h1_scores},
        overlap_counts, identical, h1_identical, shared_values,
    )
    contaminated: bool | None
    if total_overlap > 0:
        contaminated = True
    elif not coverage_complete:
        contaminated = None
    else:
        contaminated = False
    return ValidationReport(
        cfar_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=manifest.canonical_sha256(),
        contaminated=contaminated,
        identity_checked=identity_checked,
        unverified_routes=unverified,
        routes=routes,
    )


def _score_single(
    scorer: "ScoreFn", h0_cases: list[str], h1_cases: list[str]  # noqa: F821
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run one ScoreFn over the held-out cases, validating its output."""
    def _run(texts: list[str]) -> np.ndarray:
        try:
            out = np.asarray(scorer(texts), dtype=np.float64)
        except Exception as exc:
            raise ValidationError(f"scorer failed on held-out texts: {exc}") from exc
        if out.ndim != 1 or out.size != len(texts):
            raise ValidationError(
                "scorer must return one bounded [0, 1] score per held-out text"
            )
        if not np.isfinite(out).all() or out.min() < 0.0 or out.max() > 1.0:
            raise ValidationError("scorer output must be finite and within [0, 1]")
        return out

    h0_scores = _run(h0_cases)
    h1_scores = _run(h1_cases) if h1_cases else None
    return h0_scores, h1_scores
