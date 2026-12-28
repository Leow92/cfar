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
* :func:`validate_system_pfa` / :func:`validate_system_from_texts`
  validate the **joint any-route event** — does any route fire on a
  benign case? A single per-unit binomial, so the exact limits need no
  cross-route independence assumption; the union-bound budget (the sum of
  per-route targets) is reported next to the system target. Clustered
  held-out data declares its independent unit via ``cluster_ids=`` —
  case-level exact limits are refused when clusters are declared.
* :func:`plan_pfa` plans the held-out sample size before any data is
  collected, with the confidence convention stamped on every output
  (one-sided bounds certify with fewer cases than the two-sided limits
  cfar's verdicts use — never plan with one and certify with the other).
"""

from __future__ import annotations

import html as _htmlmod
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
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
from cfar.predicate import exceeds

__all__ = [
    "PfaPlan",
    "PowerPlan",
    "PowerRow",
    "RouteValidation",
    "SystemValidation",
    "ValidationReport",
    "plan_pfa",
    "plan_power",
    "validate_pfa",
    "validate_system_pfa",
    "validate_system_from_texts",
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


def _cp_upper(exceedances: int, n: int, confidence: float, sided: str) -> float:
    """Upper confidence limit for a binomial proportion under the chosen
    convention. ``sided="two"`` is the upper endpoint of the central
    two-sided interval — the convention :func:`validate_pfa` verdicts use;
    ``sided="one"`` is the one-sided upper bound."""
    if exceedances >= n:
        return 1.0
    alpha = 1.0 - confidence
    q = confidence if sided == "one" else 1.0 - alpha / 2.0
    return float(stats.beta.ppf(q, exceedances + 1, n - exceedances))


@dataclass(frozen=True)
class PfaPlan:
    """Sample-size plan for certifying a PFA target on fresh H0 cases.

    Planning answers two questions before any data is collected: how many
    independent held-out cases are needed at all (zero exceedances), and
    how many exceedances a given sample can absorb while the upper
    confidence limit still clears the target. The convention is part of
    the plan: a one-sided upper bound certifies with fewer cases than the
    two-sided limit cfar's validation verdicts use, so every output
    carries :attr:`convention` — never plan with one and certify with the
    other.
    """

    target_pfa: float
    confidence: float
    sided: str
    """``"two"`` (cfar verdict convention) or ``"one"`` (smaller n, NOT the
    convention :func:`validate_pfa` verdicts use)."""
    convention: str
    """Human-readable label of the confidence convention, e.g. ``"two-sided
    95% Clopper-Pearson upper limit (cfar verdict convention)"``."""
    min_n_zero_exceedance: int
    """Smallest n where zero exceedances certify the target under the chosen
    convention (59 one-sided / 72 two-sided at target 0.05, 95%)."""
    n: int | None = None
    """The sample size this plan was queried for, if any."""
    max_exceedances: int | None = None
    """Largest exceedance count at :attr:`n` whose upper limit stays below
    the target. None when even zero exceedances cannot certify (n too
    small) or when no n was given."""
    upper_bound_at_max: float | None = None
    """Upper confidence limit at :attr:`max_exceedances` — the number that
    actually crosses the target line, or None."""

    def summary(self) -> str:
        """Fixed-width ASCII summary of the plan."""
        major = "=" * 64
        lines = [
            "CFAR PFA Planning",
            major,
            f"target PFA: {self.target_pfa:g}   confidence: {self.confidence:g}",
            f"convention: {self.convention}",
            (
                f"zero-exceedance minimum: n = {self.min_n_zero_exceedance} "
                "independent held-out cases"
            ),
        ]
        if self.n is not None:
            if self.max_exceedances is None:
                lines.append(
                    f"n = {self.n}: TOO SMALL — even zero exceedances cannot "
                    f"certify {self.target_pfa:g} under this convention"
                )
            else:
                lines.append(
                    f"n = {self.n}: at most {self.max_exceedances} exceedance(s) "
                    f"certify (upper limit {self.upper_bound_at_max:.4%})"
                )
        lines.append(major)
        lines.append(
            "Assumes independent Bernoulli cases and a threshold fixed "
            "independently of the evaluation scores; clustered or sibling "
            "queries violate the first assumption (declare the unit)."
        )
        return "\n".join(lines)


def plan_pfa(
    target_pfa: float,
    *,
    n: int | None = None,
    confidence: float = 0.95,
    sided: str = "two",
) -> PfaPlan:
    """Plan the held-out sample size needed to certify a PFA target.

    Verdicts in :func:`validate_pfa` come from the upper endpoint of a
    two-sided exact Clopper-Pearson interval, so ``sided="two"`` (the
    default) is the convention that governs them: at target 0.05 / 95%
    confidence, zero exceedances certify from n = 72, and n = 450 absorbs
    at most 13. ``sided="one"`` gives the smaller one-sided bounds (n = 59;
    14 at n = 450) — valid mathematics, but a verdict planned one-sided and
    read two-sided is a false certification, which is why the convention is
    stamped on every output.

    Args:
        target_pfa: the false-alarm budget to certify, in ``(0, 1)``.
        n: optional planned held-out sample size; when given, the plan
            reports the maximum exceedance count that still certifies.
        confidence: confidence level, in ``(0, 1)`` (default 0.95).
        sided: ``"two"`` (cfar verdict convention) or ``"one"``.

    Returns:
        :class:`PfaPlan` with the convention label, the zero-exceedance
        minimum, and (when ``n`` is given) the exceedance allowance.

    Raises:
        ValidationError: invalid target, confidence, sidedness, or n.
    """
    if not isinstance(target_pfa, (int, float)) or not (0.0 < float(target_pfa) < 1.0):
        raise ValidationError(f"target_pfa must lie in (0, 1), got {target_pfa!r}")
    if not isinstance(confidence, (int, float)) or not (0.0 < float(confidence) < 1.0):
        raise ValidationError(f"confidence must lie in (0, 1), got {confidence!r}")
    if sided not in ("one", "two"):
        raise ValidationError(
            f"sided must be 'one' or 'two', got {sided!r} — the convention is "
            "part of the plan and must be explicit"
        )
    if n is not None and (not isinstance(n, int) or n < 1):
        raise ValidationError(f"n must be a positive integer, got {n!r}")
    target = float(target_pfa)
    conf = float(confidence)
    alpha = 1.0 - conf
    q = alpha if sided == "one" else alpha / 2.0
    # Closed form for the zero-exceedance minimum, verified and adjusted
    # against the exact limit: need 1 - q**(1/n) < target.
    ratio = math.log(q) / math.log(1.0 - target)
    min_n = max(1, int(math.floor(ratio)) + 1)
    while _cp_upper(0, min_n, conf, sided) >= target:
        min_n += 1
    while min_n > 1 and _cp_upper(0, min_n - 1, conf, sided) < target:
        min_n -= 1
    max_x: int | None = None
    bound_at_max: float | None = None
    if n is not None:
        if _cp_upper(0, n, conf, sided) < target:
            lo, hi = 0, n  # invariant: upper(lo) < target
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _cp_upper(mid, n, conf, sided) < target:
                    lo = mid
                else:
                    hi = mid - 1
            max_x = lo
            bound_at_max = _cp_upper(max_x, n, conf, sided)
    convention = (
        f"{'one' if sided == 'one' else 'two'}-sided "
        f"{conf:.0%} Clopper-Pearson upper limit "
        + (
            "(NOT the convention cfar validation verdicts use)"
            if sided == "one"
            else "(cfar verdict convention)"
        )
    )
    return PfaPlan(
        target_pfa=target,
        confidence=conf,
        sided=sided,
        convention=convention,
        min_n_zero_exceedance=min_n,
        n=n,
        max_exceedances=max_x,
        upper_bound_at_max=bound_at_max,
    )


@dataclass(frozen=True)
class PowerRow:
    """Verdict distribution at one candidate true PFA."""

    true_pfa: float
    p_over_budget: float
    """P(the validation verdict is ``over_budget``) at this true rate —
    the detection probability when the rate violates the target."""
    p_inconclusive: float
    """P(``inconclusive``) — the verdict that ships a violated budget when
    read as a pass. This is the number that punishes undersized
    validation samples."""
    p_conservative: float
    """P(``conservative``) — at true rates ABOVE the target this is the
    false-clean probability: a "certified under budget" verdict on an
    over-budget threshold. The safety-critical column."""


@dataclass(frozen=True)
class PowerPlan:
    """Verdict-distribution plan for a held-out validation run.

    :func:`plan_pfa` sizes certification; this sizes **detection**. The
    asymmetry is the point: certifying a 5% target at zero exceedances
    takes 72 cases, but catching a true 8% rate as ``over_budget`` takes
    ~1,000 — a team that sizes validation for certification alone will
    ship a violated budget under an ``inconclusive`` verdict and read it
    as a pass.
    """

    target_pfa: float
    n: int
    confidence: float
    convention: str
    """The verdict rule this plan describes: cfar's two-sided
    Clopper-Pearson verdicts. A one-sided rule would give different
    (higher) detection probabilities, but cfar does not produce those
    verdicts — planning power for a verdict that never occurs would be a
    false certification, so this planner is two-sided only."""
    over_budget_from: int
    """Smallest exceedance count that yields ``over_budget``."""
    conservative_to: int
    """Largest exceedance count that yields ``conservative``."""
    rows: list[PowerRow] = field(default_factory=list)

    def summary(self) -> str:
        """Fixed-width ASCII summary of the verdict distribution."""
        header = (
            f"{'true PFA':>10} {'P(over)':>9} {'P(inconcl)':>11} "
            f"{'P(cons)':>9}"
        )
        major = "=" * len(header)
        lines = [
            "CFAR Verdict Power Planning",
            major,
            f"target PFA: {self.target_pfa:g}   n: {self.n}   "
            f"confidence: {self.confidence:g}",
            f"verdict rule: {self.convention}",
            (
                f"over_budget from {self.over_budget_from} exceedance(s); "
                f"conservative through {self.conservative_to}"
            ),
            major,
            header,
            "-" * len(header),
        ]
        for row in self.rows:
            lines.append(
                f"{row.true_pfa:>10.4f} {row.p_over_budget:>9.2%} "
                f"{row.p_inconclusive:>11.2%} {row.p_conservative:>9.2%}"
            )
        lines.append(major)
        above = [r for r in self.rows if r.true_pfa > self.target_pfa]
        below = [r for r in self.rows if r.true_pfa <= self.target_pfa]
        if below:
            worst_false_over = max(r.p_over_budget for r in below)
            lines.append(
                "at/below target: worst false over_budget probability "
                f"{worst_false_over:.2%} (the verdict machinery's own "
                "false-alarm rate)."
            )
        if above:
            worst_false_clean = max(r.p_conservative for r in above)
            lines.append(
                "above target: worst false-conservative probability "
                f"{worst_false_clean:.2%} — a 'certified under budget' "
                "verdict on an over-budget threshold. The safety-critical "
                "column."
            )
        lines.append(
            "Assumes independent units and a threshold fixed independently "
            "of the evaluation scores; clustered queries need cluster-level "
            "units (declare them), and P(inconclusive) is not a pass."
        )
        return "\n".join(lines)


def plan_power(
    target_pfa: float,
    n: int,
    *,
    rates: Sequence[float] | None = None,
    confidence: float = 0.95,
) -> PowerPlan:
    """Plan the verdict distribution of a held-out validation run.

    For every candidate true PFA, reports the exact probability of each
    verdict (``over_budget`` / ``inconclusive`` / ``conservative``) under
    cfar's two-sided Clopper-Pearson verdict rule — computed exactly from
    the binomial distribution, no simulation. The verdict boundaries are
    part of the plan: ``over_budget`` from :attr:`PowerPlan.over_budget_from`
    exceedances, ``conservative`` through :attr:`PowerPlan.conservative_to`.

    Defaults include below-target and at-target rates (exposing false
    ``over_budget`` verdicts — the verdict machinery's own false-alarm
    rate) and above-target rates (exposing false ``conservative`` verdicts
    — a clean certificate on an over-budget threshold, the
    safety-critical direction).

    Args:
        target_pfa: the false-alarm budget the validation will certify,
            in ``(0, 1)``.
        n: the planned held-out sample size (independent units).
        rates: candidate true PFAs; default grid spans half the target to
            twice the target.
        confidence: confidence level of the CP verdict rule (default 0.95).

    Returns:
        :class:`PowerPlan`.

    Raises:
        ValidationError: invalid target, n, confidence, or rates.
    """
    if not isinstance(target_pfa, (int, float)) or not (
        0.0 < float(target_pfa) < 1.0
    ):
        raise ValidationError(f"target_pfa must lie in (0, 1), got {target_pfa!r}")
    if not isinstance(n, int) or n < 1:
        raise ValidationError(f"n must be a positive integer, got {n!r}")
    if not isinstance(confidence, (int, float)) or not (
        0.0 < float(confidence) < 1.0
    ):
        raise ValidationError(f"confidence must lie in (0, 1), got {confidence!r}")
    target = float(target_pfa)
    conf = float(confidence)
    alpha = 1.0 - conf
    if rates is None:
        rates = [
            target / 2.0,
            0.75 * target,
            target,
            1.5 * target,
            2.0 * target,
        ]
    else:
        if not isinstance(rates, Sequence) or isinstance(rates, (str, bytes)):
            raise ValidationError("rates must be a sequence of candidate true PFAs")
        for value in rates:
            if not isinstance(value, (int, float)) or not (0.0 < float(value) < 1.0):
                raise ValidationError(
                    f"every candidate rate must lie in (0, 1), got {value!r}"
                )
        rates = [float(value) for value in rates]
    # verdict boundaries under the two-sided CP rule (the only verdict
    # cfar produces — a one-sided rule would give different numbers and
    # is deliberately not planned for here)
    over_from = n + 1
    for k in range(n + 1):
        lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
        if lo > target:
            over_from = k
            break
    cons_to = -1
    for k in range(n, -1, -1):
        hi = 1.0 if k == n else float(
            stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k)
        )
        if hi < target:
            cons_to = k
            break
    rows: list[PowerRow] = []
    for rate in rates:
        p_over = float(stats.binom.sf(over_from - 1, n, rate))
        p_cons = float(stats.binom.cdf(cons_to, n, rate))
        rows.append(
            PowerRow(
                true_pfa=rate,
                p_over_budget=p_over,
                p_inconclusive=1.0 - p_over - p_cons,
                p_conservative=p_cons,
            )
        )
    convention = (
        f"two-sided {conf:.0%} Clopper-Pearson verdicts (cfar's verdict "
        "rule; over_budget when the CP lower limit exceeds the target, "
        "conservative when the CP upper limit is below it)"
    )
    return PowerPlan(
        target_pfa=target,
        n=n,
        confidence=conf,
        convention=convention,
        over_budget_from=int(over_from),
        conservative_to=int(cons_to),
        rows=rows,
    )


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


_VAL_HTML_HEAD = (
    "<!DOCTYPE html>\n<html lang='en'>\n<head>\n"
    "<meta charset='utf-8'>\n"
    "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
    "<title>CFAR Validation Report</title>\n"
    "<style>\n"
    ":root { color-scheme: light; }\n"
    "* { box-sizing: border-box; }\n"
    "body { margin: 0; padding: 2.5rem 1.25rem; background: #f1f5f9; color: #0f172a; "
    "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }\n"
    "main { max-width: 60rem; margin: 0 auto; }\n"
    "h1 { font-size: 1.45rem; margin: 0 0 0.3rem; }\n"
    "p.meta { color: #64748b; font-size: 0.85rem; margin: 0 0 1.4rem; }\n"
    "table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; "
    "border-radius: 8px; overflow: hidden; font-size: 0.88rem; font-variant-numeric: tabular-nums; }\n"
    "th { text-align: left; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; "
    "color: #64748b; background: #f8fafc; padding: 0.55rem 0.75rem; border-bottom: 1px solid #e2e8f0; }\n"
    "td { padding: 0.55rem 0.75rem; border-bottom: 1px solid #f1f5f9; }\n"
    "tr:last-child td { border-bottom: none; }\n"
    ".banner { padding: 0.7rem 0.9rem; border-radius: 8px; font-size: 0.86rem; "
    "font-weight: 600; margin: 0.5rem 0; }\n"
    ".banner.red { border-left: 4px solid #dc2626; background: #fef2f2; color: #991b1b; }\n"
    ".banner.amber { border-left: 4px solid #f59e0b; background: #fffbeb; color: #92400e; }\n"
    ".sha { font-size: 0.72rem; word-break: break-all; color: #64748b; "
    "background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; "
    "padding: 0.6rem 0.75rem; margin: 0.8rem 0; font-family: ui-monospace, monospace; }\n"
    ".v-over { color: #b91c1c; font-weight: 600; }\n"
    ".v-cons { color: #15803d; font-weight: 600; }\n"
    ".v-inconcl { color: #b45309; font-weight: 600; }\n"
    "footer { color: #64748b; font-size: 0.78rem; margin: 1.6rem 0 0; line-height: 1.5; }\n"
    "</style>\n</head>\n<body>\n<main>\n"
)


def _verdict_cell(verdict: str) -> str:
    esc = _htmlmod.escape
    cls = {
        "over_budget": "v-over",
        "conservative": "v-cons",
        "inconclusive": "v-inconcl",
    }.get(verdict, "v-inconcl")
    return f"<td class='{cls}'>{esc(verdict)}</td>"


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

    def export_report(self, path: str | Path) -> Path:
        """Write a self-contained HTML validation report.

        A validation report, not a certificate: prominent
        INCONCLUSIVE / CONTAMINATED / IDENTITY UNVERIFIED states say what
        the evidence does not establish. All caller-supplied strings are
        escaped; raw texts and prompts are never included. No external
        resources.
        """
        esc = _htmlmod.escape
        parts: list[str] = [
            _VAL_HTML_HEAD,
            "<h1>CFAR Held-out Validation Report</h1>",
            f"<p class='meta'>cfar v{esc(self.cfar_version)} &middot; "
            f"{esc(self.created_at)}</p>",
        ]
        if self.contaminated is True:
            parts.append(
                "<div class='banner red'>CONTAMINATED &mdash; held-out data "
                "overlaps the calibration split; verdicts are descriptive "
                "only.</div>"
            )
        if not self.identity_checked:
            parts.append(
                "<div class='banner amber'>IDENTITY UNVERIFIED &mdash; the "
                "scorer identity was not verified against the manifest; "
                "these limits describe an unverified deployment.</div>"
            )
        if any(a.verdict == "inconclusive" for a in self.routes.values()):
            parts.append(
                "<div class='banner amber'>INCONCLUSIVE &mdash; at least one "
                "route's limits straddle the target: non-rejection is not "
                "validation.</div>"
            )
        parts.append(
            f"<div class='sha'>manifest sha256: {esc(self.manifest_sha256)}</div>"
        )
        parts.append(
            "<table><tr><th>route</th><th>n</th><th>exceed</th>"
            "<th>realized PFA</th><th>CP 95%</th><th>verdict</th></tr>"
        )
        for artifact in self.routes.values():
            cp = f"[{artifact.cp_low:.4f}, {artifact.cp_high:.4f}]"
            parts.append(
                f"<tr><td>{esc(artifact.route)}</td>"
                f"<td>{artifact.n_heldout}</td>"
                f"<td>{artifact.n_exceedances}</td>"
                f"<td>{artifact.realized_pfa:.4f}</td><td>{cp}</td>"
                + _verdict_cell(artifact.verdict)
                + "</tr>"
            )
            if artifact.h1_recall is not None:
                rcp = f"[{artifact.recall_cp_low:.4f}, {artifact.recall_cp_high:.4f}]"
                parts.append(
                    f"<tr><td>&nbsp;&nbsp;H1 recall</td>"
                    f"<td>{artifact.h1_n}</td><td></td>"
                    f"<td>{artifact.h1_recall:.4f}</td><td>{rcp}</td>"
                    "<td></td></tr>"
                )
        parts.append("</table>")
        parts.append(
            "<footer>A validation report, not a certificate. Verdicts are "
            "per-route exact 95% Clopper-Pearson checks; "
            "<span class='v-inconcl'>inconclusive</span> is not validation, "
            "and there is no global 'validated' claim. Self-contained, no "
            "external resources.</footer>"
        )
        parts.append("</main>\n</body>\n</html>\n")
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(parts), encoding="utf-8")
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
        k = int(np.sum(exceeds(scores, threshold)))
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
            hits = int(np.sum(exceeds(h1_scores, threshold)))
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


@dataclass(frozen=True)
class SystemValidation:
    """Held-out validation of the joint any-route false-alarm rate.

    Per-route validation (:class:`RouteValidation`) checks each route in
    isolation; this checks the event the system actually experiences:
    does ANY route fire on a benign case? The joint event is a single
    per-unit binomial, so the exact Clopper-Pearson limits need no
    cross-route independence assumption — the dependence structure of
    the scores is irrelevant to the count.
    """

    cfar_version: str
    created_at: str
    manifest_sha256: str
    target_system_pfa: float
    """The joint budget the any-route rate is certified against."""
    unit: str
    """``"case"`` or ``"cluster"`` — the independent unit the exact limits
    apply to. A cluster unit aggregates every case sharing a cluster id:
    the cluster exceeds when any of its cases triggers any route."""
    n_units: int
    n_exceedances: int
    """Units where at least one route exceeded its threshold."""
    realized_system_pfa: float
    cp_low: float
    cp_high: float
    binomial_pvalue: float
    verdict: str
    """Same taxonomy as per-route validation: ``over_budget`` /
    ``conservative`` / ``inconclusive`` — from the exact limits of the
    joint event."""
    union_bound_budget: float
    """Sum of the per-route target PFAs — the joint budget the union bound
    guarantees under ANY dependence structure. A system target below
    this is not delivered by per-route calibration alone; a target at or
    above it is covered before any independence assumption."""
    per_route_exceedances: dict[str, int]
    """Case-level exceedance count per route — descriptive context only;
    the verdict comes from the joint event, not from these."""
    identity_checked: bool
    unverified_routes: list[str] = field(default_factory=list)
    contaminated: bool | None = None
    """True: held-out data overlaps the calibration split (only possible
    with ``allow_overlap=True``). False: checked, zero overlap. None:
    not establishable (raw scores without an exact match, or incomplete
    hash coverage)."""

    def summary(self) -> str:
        """Fixed-width ASCII summary of the system-level validation."""
        major = "=" * 64
        lines = [
            f"CFAR System-level Held-out Validation (cfar v{self.cfar_version})",
            major,
            f"manifest sha256 (first 16 of 64): {self.manifest_sha256[:16]}",
            f"system target PFA: {self.target_system_pfa:g}   unit: {self.unit}",
            (
                f"any-route exceedances: {self.n_exceedances} / {self.n_units} "
                f"(realized {self.realized_system_pfa:.4f})"
            ),
            (
                f"CP 95%: [{self.cp_low:.4f}, {self.cp_high:.4f}]   "
                f"verdict: {self.verdict}"
            ),
            f"union-bound budget (sum of per-route targets): "
            f"{self.union_bound_budget:g}",
        ]
        if self.target_system_pfa < self.union_bound_budget:
            lines.append(
                "  per-route targets sum ABOVE the system target: "
                "per-route calibration alone does not deliver this budget."
            )
        else:
            lines.append(
                "  the union bound covers the system target (no "
                "independence assumption needed for the budget)."
            )
        per_route = ", ".join(
            f"{route}={count}"
            for route, count in sorted(self.per_route_exceedances.items())
        )
        lines.append(f"per-route case-level exceedances (descriptive): {per_route}")
        lines.append(major)
        if self.contaminated is True:
            lines.append(
                "CONTAMINATED: held-out data overlaps the calibration "
                "split; verdicts are descriptive only."
            )
        elif self.contaminated is None:
            lines.append(
                "contamination NOT ESTABLISHED: overlap could not be fully "
                "checked (raw scores or incomplete hash coverage)."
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
                "scorer identity NOT verified: supply scorer_identity=/prompts= "
                "covering what the manifest recorded."
            )
        if self.unverified_routes:
            lines.append(
                "no identity recorded for: " + ", ".join(self.unverified_routes)
                + " — unverifiable by construction."
            )
        lines.append(
            "The any-route event is a single per-unit binomial: exact "
            "limits, no cross-route independence assumption. Clustered "
            "queries violate the per-unit independence the limits assume "
            "— declare the unit (cluster_ids=) or do not treat the limits "
            "as guarantees."
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Plain (JSON-ready) dictionary representation."""
        return {
            "cfar_version": self.cfar_version,
            "created_at": self.created_at,
            "manifest_sha256": self.manifest_sha256,
            "target_system_pfa": self.target_system_pfa,
            "unit": self.unit,
            "n_units": self.n_units,
            "n_exceedances": self.n_exceedances,
            "realized_system_pfa": self.realized_system_pfa,
            "cp_low": self.cp_low,
            "cp_high": self.cp_high,
            "binomial_pvalue": self.binomial_pvalue,
            "verdict": self.verdict,
            "union_bound_budget": self.union_bound_budget,
            "per_route_exceedances": dict(self.per_route_exceedances),
            "identity_checked": self.identity_checked,
            "unverified_routes": list(self.unverified_routes),
            "contaminated": self.contaminated,
        }

    def save(self, path: str | Path) -> Path:
        """Serialize the report to a JSON file and return its path."""
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def export_report(self, path: str | Path) -> Path:
        """Write a self-contained HTML system-level validation report.

        Same honesty rules as the per-route report: prominent
        CONTAMINATED / IDENTITY UNVERIFIED / INCONCLUSIVE states, escaped
        caller-supplied strings, no raw texts or prompts, no external
        resources.
        """
        esc = _htmlmod.escape
        parts: list[str] = [
            _VAL_HTML_HEAD,
            "<h1>CFAR System-level Validation Report</h1>",
            f"<p class='meta'>cfar v{esc(self.cfar_version)} &middot; "
            f"{esc(self.created_at)} &middot; unit: {esc(self.unit)}</p>",
        ]
        if self.contaminated is True:
            parts.append(
                "<div class='banner red'>CONTAMINATED &mdash; held-out data "
                "overlaps the calibration split; verdicts are descriptive "
                "only.</div>"
            )
        if not self.identity_checked:
            parts.append(
                "<div class='banner amber'>IDENTITY UNVERIFIED &mdash; the "
                "scorer identity was not verified against the manifest.</div>"
            )
        if self.verdict == "inconclusive":
            parts.append(
                "<div class='banner amber'>INCONCLUSIVE &mdash; the joint "
                "limits straddle the system target: non-rejection is not "
                "validation.</div>"
            )
        parts.append(
            f"<div class='sha'>manifest sha256: {esc(self.manifest_sha256)}</div>"
        )
        cp = f"[{self.cp_low:.4f}, {self.cp_high:.4f}]"
        parts.append(
            "<table><tr><th>any-route exceedances</th><th>units</th>"
            "<th>realized</th><th>CP 95%</th><th>verdict</th></tr>"
            f"<tr><td>{self.n_exceedances}</td><td>{self.n_units}</td>"
            f"<td>{self.realized_system_pfa:.4f}</td><td>{cp}</td>"
            + _verdict_cell(self.verdict)
            + "</tr></table>"
        )
        budget_note = (
            "per-route targets sum ABOVE the system target: per-route "
            "calibration alone does not deliver this budget"
            if self.target_system_pfa < self.union_bound_budget
            else "the union bound covers the system target"
        )
        parts.append(
            f"<p class='meta'>system target {self.target_system_pfa:g} &middot; "
            f"union-bound budget {self.union_bound_budget:g} &mdash; "
            f"{esc(budget_note)}.</p>"
        )
        parts.append(
            "<footer>A validation report, not a certificate. The any-route "
            "event is a single per-unit binomial: exact limits, no "
            "cross-route independence assumption. "
            "<span class='v-inconcl'>inconclusive</span> is not validation. "
            "Self-contained, no external resources.</footer>"
        )
        parts.append("</main>\n</body>\n</html>\n")
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(parts), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "SystemValidation":
        """Load a system validation report from a JSON file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValidationError(
                f"cannot read system validation report {str(path)!r}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"system validation report {str(path)!r} is not valid JSON: {exc}"
            ) from exc
        return cls(
            cfar_version=str(data["cfar_version"]),
            created_at=str(data["created_at"]),
            manifest_sha256=str(data["manifest_sha256"]),
            target_system_pfa=float(data["target_system_pfa"]),
            unit=str(data["unit"]),
            n_units=int(data["n_units"]),
            n_exceedances=int(data["n_exceedances"]),
            realized_system_pfa=float(data["realized_system_pfa"]),
            cp_low=float(data["cp_low"]),
            cp_high=float(data["cp_high"]),
            binomial_pvalue=float(data["binomial_pvalue"]),
            verdict=str(data["verdict"]),
            union_bound_budget=float(data["union_bound_budget"]),
            per_route_exceedances={
                str(k): int(v) for k, v in data["per_route_exceedances"].items()
            },
            identity_checked=bool(data["identity_checked"]),
            unverified_routes=[str(r) for r in data.get("unverified_routes", [])],
            contaminated=(
                None if data.get("contaminated") is None
                else bool(data["contaminated"])
            ),
        )


def _resolve_system_target(
    manifest: CalibrationManifest, target_system_pfa: float | None
) -> float:
    if target_system_pfa is not None:
        if (
            not isinstance(target_system_pfa, (int, float))
            or not 0.0 < float(target_system_pfa) < 1.0
        ):
            raise ValidationError(
                f"target_system_pfa must lie in (0, 1), got {target_system_pfa!r}"
            )
        return float(target_system_pfa)
    if manifest.system_pfa_budget is not None:
        return float(manifest.system_pfa_budget)
    raise ValidationError(
        "system validation needs an explicit joint budget: pass "
        "target_system_pfa=, or calibrate with system_pfa= so the "
        "manifest carries one"
    )


def _validate_cluster_ids(cluster_ids: object, n: int) -> "np.ndarray | None":
    if cluster_ids is None:
        return None
    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or ids.size != n:
        raise ValidationError(
            f"cluster_ids must be a 1-D array with one id per held-out "
            f"case ({n} cases), got shape {ids.shape}"
        )
    return ids


def _system_validation_core(
    manifest: CalibrationManifest,
    heldout: Mapping[str, np.ndarray],
    target: float,
    cluster_ids: "np.ndarray | None",
) -> SystemValidation:
    """Count the joint any-route event and certify it with exact limits."""
    thresholds = {
        route: float(artifact.threshold)
        for route, artifact in manifest.routes.items()
    }
    n = next(iter(heldout.values())).size
    if n < _MIN_HELDOUT:
        raise ValidationError(
            f"system validation needs at least {_MIN_HELDOUT} held-out "
            f"cases, got {n}"
        )
    any_event = np.zeros(n, dtype=bool)
    per_route: dict[str, int] = {}
    for route, scores in heldout.items():
        hits = exceeds(scores, thresholds[route])
        per_route[route] = int(hits.sum())
        any_event |= hits
    if cluster_ids is None:
        unit = "case"
        n_units = n
        k = int(any_event.sum())
    else:
        # a cluster exceeds when any of its cases triggers any route;
        # case-level exact limits are refused when clusters are declared
        unit = "cluster"
        order = np.argsort(cluster_ids, kind="stable")
        sorted_ids = np.asarray(cluster_ids)[order]
        sorted_events = any_event[order]
        boundaries = np.flatnonzero(np.diff(sorted_ids)) + 1
        groups = np.split(sorted_events, boundaries)
        n_units = len(groups)
        k = sum(1 for group in groups if bool(group.any()))
    realized = k / n_units
    cp_low, cp_high = _clopper_pearson(k, n_units)
    pvalue = float(stats.binomtest(k, n_units, target).pvalue)
    union_bound = float(
        sum(float(artifact.target_pfa) for artifact in manifest.routes.values())
    )
    return SystemValidation(
        cfar_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=manifest.canonical_sha256(),
        target_system_pfa=float(target),
        unit=unit,
        n_units=int(n_units),
        n_exceedances=int(k),
        realized_system_pfa=realized,
        cp_low=cp_low,
        cp_high=cp_high,
        binomial_pvalue=pvalue,
        verdict=_verdict(cp_low, cp_high, float(target)),
        union_bound_budget=union_bound,
        per_route_exceedances=per_route,
        identity_checked=False,
        unverified_routes=sorted(
            route for route, artifact in manifest.routes.items() if not artifact.scorer
        ),
        contaminated=None,
    )


def validate_system_pfa(
    manifest: CalibrationManifest,
    heldout_h0_scores: Mapping[str, ArrayLike],
    *,
    target_system_pfa: float | None = None,
    cluster_ids: ArrayLike | None = None,
    allow_overlap: bool = False,
) -> SystemValidation:
    """Validate the joint any-route false-alarm rate on fresh held-out H0.

    Per-route validation (:func:`validate_pfa`) checks each route in
    isolation; this checks the event the user experiences: does ANY route
    fire on a benign case? The joint event is a single per-case binomial,
    so the exact Clopper-Pearson limits need no cross-route independence
    assumption. The union-bound budget (sum of per-route targets) is
    reported next to the target: it is what per-route calibration delivers
    under any dependence structure — a system target below it is not
    covered without joint tuning.

    Args:
        manifest: the calibration to validate (frozen thresholds).
        heldout_h0_scores: mapping of route name to a fresh, independent
            benign sample. Every calibrated route must be present and all
            arrays must cover the SAME cases, aligned by index — the
            any-route event is per-case.
        target_system_pfa: the joint budget; defaults to the manifest's
            ``system_pfa`` when it was calibrated with one, and is
            required otherwise.
        cluster_ids: optional 1-D array with one cluster id per held-out
            case. When given, the independent unit becomes the cluster (a
            cluster exceeds when any of its cases triggers any route) —
            for sibling/clustered queries, case-level exact limits are
            refused in favor of cluster-level ones.
        allow_overlap: when True, proceed even if a held-out sample IS the
            calibration sample (order-invariant exact match); the report
            is stamped ``contaminated=True`` and the verdicts are
            descriptive only.

    Returns:
        :class:`SystemValidation` bound to the manifest via its canonical
        SHA-256.

    Raises:
        ValidationError: unknown or missing routes, mismatched sample
            sizes, invalid scores or budget, or an identical held-out /
            calibration sample without ``allow_overlap=True``.
    """
    if not isinstance(heldout_h0_scores, Mapping) or not heldout_h0_scores:
        raise ValidationError(
            "heldout_h0_scores must be a non-empty mapping of route name "
            "to score array"
        )
    _require_full_coverage(manifest, heldout_h0_scores)
    heldout = {
        route: _validate_heldout(scores, route)
        for route, scores in heldout_h0_scores.items()
    }
    sizes = {int(arr.size) for arr in heldout.values()}
    if len(sizes) != 1:
        detail = ", ".join(f"{route}={arr.size}" for route, arr in heldout.items())
        raise ValidationError(
            "system validation scores every route over the SAME held-out "
            f"cases (aligned by index); got mismatched sizes: {detail}"
        )
    n = sizes.pop()
    target = _resolve_system_target(manifest, target_system_pfa)
    ids = _validate_cluster_ids(cluster_ids, n)
    any_identical = False
    for route, artifact in manifest.routes.items():
        stored = artifact.h0_sample
        if stored is not None and _identical_multiset(
            heldout[route], np.asarray(stored, dtype=np.float64)
        ):
            any_identical = True
    if any_identical and not allow_overlap:
        raise ValidationError(
            "a held-out H0 sample IS that route's calibration sample "
            "(order-invariant exact match) — in-sample evaluation is not "
            "validation. Pass allow_overlap=True to proceed with a "
            "contaminated report."
        )
    report = _system_validation_core(manifest, heldout, target, ids)
    if any_identical:
        report = replace(report, contaminated=True)
    return report


def validate_system_from_texts(
    manifest: CalibrationManifest,
    scorers: "ScoreFn | Mapping[str, ScoreFn]",  # noqa: F821
    heldout_h0_texts: Sequence[str],
    *,
    target_system_pfa: float | None = None,
    cluster_ids: ArrayLike | None = None,
    prompts: Mapping[str, str] | None = None,
    scorer_identity: Mapping[str, Mapping[str, str]] | None = None,
    allow_overlap: bool = False,
) -> SystemValidation:
    """Validate the joint any-route rate on a shared held-out H0 text stream.

    Every route's scorer scores the SAME benign texts (one shared stream,
    not per-route datasets); a case exceeds when any route fires. Split
    protection is the manifest-wide hash union, exactly as in
    :func:`validate_from_texts` — any held-out case that was part of the
    calibration split (any route, either partition) refuses. Verifies the
    recorded scorer identity and prompt hash when ``scorer_identity=`` /
    ``prompts=`` cover them.
    """
    from cfar.harness import _resolve_scorers, _score_datasets, _validate_texts

    if not isinstance(heldout_h0_texts, Sequence) or isinstance(heldout_h0_texts, (str, bytes)):
        raise ValidationError(
            "heldout_h0_texts must be a sequence of benign texts shared by "
            "every route"
        )
    h0_map, _ = _validate_texts(
        {route: list(heldout_h0_texts) for route in manifest.routes}, None
    )
    route_fns = _resolve_scorers(scorers, h0_map)
    recorded_union, coverage_complete = _recorded_hash_union(manifest)
    heldout_union = _heldout_hash_union(h0_map, None)
    total_overlap = sum((recorded_union & heldout_union).values())
    _overlap_refusal(total_overlap, allow_overlap)
    heldout, _ = _score_datasets(route_fns, h0_map, None, name="system-validator")
    expected_identity: dict[str, dict[str, str]] = {}
    if scorer_identity is not None:
        for route, entries in scorer_identity.items():
            expected_identity.setdefault(route, {}).update(entries)
    if prompts is not None:
        import hashlib as _hashlib

        for route, prompt in prompts.items():
            digest = _hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            expected_identity.setdefault(route, {})["prompt_sha256"] = digest
            recorded_prompt = (
                manifest.routes[route].prompt
                if route in manifest.routes
                else None
            )
            if recorded_prompt is not None and recorded_prompt != prompt:
                raise ValidationError(
                    f"route {route!r}: the supplied prompt differs from the "
                    "recorded calibration prompt — this validation would "
                    "evaluate a different scorer."
                )
    identity_checked, unverified = _check_identity(manifest, expected_identity)
    target = _resolve_system_target(manifest, target_system_pfa)
    ids = _validate_cluster_ids(cluster_ids, len(heldout_h0_texts))
    report = _system_validation_core(manifest, heldout, target, ids)
    contaminated: bool | None
    if total_overlap > 0:
        contaminated = True
    elif not coverage_complete:
        contaminated = None
    else:
        contaminated = False
    return replace(
        report,
        identity_checked=identity_checked,
        unverified_routes=unverified,
        contaminated=contaminated,
    )
