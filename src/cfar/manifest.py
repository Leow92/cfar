"""Calibration manifest: serializable route artifacts and the runtime gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from numpy.typing import ArrayLike

from cfar.decision import RouteDecision, decide_route
from cfar.exceptions import ValidationError
from cfar.predicate import exceeds

__all__ = [
    "RouteArtifact",
    "CalibrationManifest",
    "GateReport",
    "RuntimeGate",
    "RouteDiff",
    "ManifestDiff",
    "compare_manifests",
]


@dataclass(frozen=True)
class RouteArtifact:
    """Immutable calibration record for a single route."""

    route: str
    threshold: float
    ci_low: float
    ci_high: float
    target_pfa: float
    reference_pfa: float
    """PFA of ``threshold`` on the reference distribution it was derived
    from (calibration sample or fitted-model draw) — near ``target_pfa``
    by construction; not independent validation."""
    method: str
    n_samples: int
    n_simulations: int
    ks_pvalue: float
    h1_recall: float | None
    h0_quantiles: list[float] = field(repr=False)
    """101-point percentile fingerprint ([0..100]) of the baseline H0 scores."""
    tail_params: dict[str, float]
    prompt: str | None = None
    """The task description / prompt behind the scorer, for the audit trail.

    The calibrated threshold is only valid for the scoring configuration
    that produced it — if the prompt changes, the manifest is stale and
    must be recalibrated. Recording it makes that checkable.
    """
    n_tail_exceedances: int = 0
    """Tail exceedances behind the GPD fit (EVT only; 0 otherwise)."""
    tail_extrapolated: bool = False
    """True only when the threshold is determined by the fitted tail model
    (EVT: target quantile inside the modeled tail; Beta: quantile beyond the
    observed sample). A model being fitted at all is :attr:`model_based` —
    the two are not synonyms."""
    model_based: bool = False
    """True when a fitted parametric model (Beta or GPD) participated in
    producing the threshold; False for direct empirical quantiles."""
    requested_tail_fraction: float | None = None
    """The ``tail_fraction`` requested at calibration time (EVT only)."""
    actual_tail_fraction: float | None = None
    """Tail fraction actually used (EVT only); differs from the request when
    the 0.80-quantile fallback engaged (:attr:`tail_fallback_used`)."""
    tail_fallback_used: bool = False
    """True when the requested tail had fewer than 10 exceedances and cfar
    used the 0.80-quantile tail instead (EVT only); mandatory advisory."""
    scorer: dict[str, str] | None = None
    """Scorer identity for deployment verification, e.g. model + version,
    channel/adapter, prompt hash, calibration dataset hash. Verify with
    :meth:`CalibrationManifest.verify_identity` before deploying."""
    h0_sample: list[float] | None = field(default=None, repr=False)
    """Raw baseline H0 score sample — the drift monitor's genuine two-sample
    reference. Legacy manifests store only the 101-point fingerprint."""
    h1_sample: list[float] | None = field(default=None, repr=False)
    """Raw calibration H1 (signal) score sample, when H1 scores were given.
    Lets held-out validation run its identical-sample check on the H1
    partition too; None (with :attr:`n_h1_samples` == 0) when no H1 was
    calibrated."""
    n_h1_samples: int = 0
    """Number of H1 (signal) calibration scores (0 when none). Pairs with
    :attr:`h1_case_hashes` for hash-count consistency checks."""
    h0_case_hashes: list[str] | None = field(default=None, repr=False)
    """Sorted full SHA-256 hashes of the H0 calibration cases (texts level
    and above). Powers split protection: :mod:`cfar.validation` refuses to
    validate on data that overlaps these. Detects exact-case overlap only —
    not near-duplicates — and a hash is not anonymization. None when the
    calibration never saw texts (raw-score level) or in legacy manifests."""
    h1_case_hashes: list[str] | None = field(default=None, repr=False)
    """Sorted full SHA-256 hashes of the H1 (signal) calibration cases, when
    H1 texts were given. Same semantics as :attr:`h0_case_hashes`."""
    score_semantics: str | None = None
    """The score contract behind the scores this threshold was calibrated
    on, e.g. ``"normalized_choice"`` (dependent probabilities that sum to
    one), ``"raw_logodds"``, ``"cosine"``, ``"probability"``. Thresholds
    are NOT transferable across semantics — a cutoff learned on normalized
    choice probabilities means something different than one learned on
    independent raw scores. Free-form string; recorded, not validated."""

    @property
    def simulated_pfa(self) -> float:
        """Deprecated alias for :attr:`reference_pfa`."""
        return self.reference_pfa


@dataclass
class CalibrationManifest:
    """Versioned, JSON-serializable collection of per-route calibration artifacts."""

    cfar_version: str
    created_at: str
    """UTC ISO-8601 creation timestamp."""
    system_pfa_budget: float | None
    """Joint Sidak FWER budget, or None when per-route target PFA was used."""
    routes: dict[str, RouteArtifact]
    decision_scope: str | None = None
    """The decision object these thresholds apply to, e.g.
    ``"first_action_original_query"``. A scorer calibrated on the original
    query is not automatically valid after tool observations or on later
    agent turns — stateful reuse needs a state-aware scorer, a new
    evaluation contract, and recalibration. Free-form string; recorded,
    not validated."""

    def to_dict(self) -> dict[str, Any]:
        """Plain (JSON-ready) dictionary representation of the manifest."""
        return {
            "cfar_version": self.cfar_version,
            "created_at": self.created_at,
            "system_pfa_budget": self.system_pfa_budget,
            "decision_scope": self.decision_scope,
            "routes": {name: asdict(artifact) for name, artifact in self.routes.items()},
        }

    def canonical_sha256(self) -> str:
        """SHA-256 of the canonical JSON of this manifest.

        Hashes the canonical serialization (``sort_keys=True``), not any
        file bytes, so the digest is stable across save/load round-trips
        and file formatting. :mod:`cfar.validation` binds every validation
        report to the exact calibration via this digest.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationManifest":
        """Rebuild a manifest from its dictionary representation.

        Accepts manifests written by older cfar versions: the pre-0.4 key
        ``simulated_pfa`` maps to :attr:`RouteArtifact.reference_pfa`, and
        the 0.4 fields (tail exceedances, extrapolation flag, scorer
        identity, raw H0 sample) default when absent.
        """
        try:
            routes = {
                name: RouteArtifact(
                    route=str(item["route"]),
                    threshold=float(item["threshold"]),
                    ci_low=float(item["ci_low"]),
                    ci_high=float(item["ci_high"]),
                    target_pfa=float(item["target_pfa"]),
                    reference_pfa=float(
                        item["reference_pfa"]
                        if "reference_pfa" in item
                        else item["simulated_pfa"]
                    ),
                    method=str(item["method"]),
                    n_samples=int(item["n_samples"]),
                    n_simulations=int(item["n_simulations"]),
                    ks_pvalue=float(item["ks_pvalue"]),
                    h1_recall=(
                        None if item.get("h1_recall") is None else float(item["h1_recall"])
                    ),
                    h0_quantiles=[float(v) for v in item["h0_quantiles"]],
                    tail_params={
                        str(k): float(v) for k, v in item.get("tail_params", {}).items()
                    },
                    prompt=(
                        None if item.get("prompt") is None else str(item["prompt"])
                    ),
                    n_tail_exceedances=int(item.get("n_tail_exceedances", 0)),
                    tail_extrapolated=bool(item.get("tail_extrapolated", False)),
                    model_based=bool(
                        item.get(
                            "model_based",
                            # inferable for pre-0.4.1 manifests: a Beta fit or an
                            # EVT run with simulations used a fitted model
                            item["method"] == "beta_montecarlo"
                            or (
                                item["method"] == "evt_montecarlo"
                                and int(item["n_simulations"]) > 0
                            ),
                        )
                    ),
                    requested_tail_fraction=(
                        None
                        if item.get("requested_tail_fraction") is None
                        else float(item["requested_tail_fraction"])
                    ),
                    actual_tail_fraction=(
                        None
                        if item.get("actual_tail_fraction") is None
                        else float(item["actual_tail_fraction"])
                    ),
                    tail_fallback_used=bool(item.get("tail_fallback_used", False)),
                    scorer=(
                        None
                        if item.get("scorer") is None
                        else {str(k): str(v) for k, v in item["scorer"].items()}
                    ),
                    h0_sample=(
                        None
                        if item.get("h0_sample") is None
                        else [float(v) for v in item["h0_sample"]]
                    ),
                    h1_sample=(
                        None
                        if item.get("h1_sample") is None
                        else [float(v) for v in item["h1_sample"]]
                    ),
                    n_h1_samples=int(item.get("n_h1_samples", 0)),
                    h0_case_hashes=(
                        None
                        if item.get("h0_case_hashes") is None
                        else [str(v) for v in item["h0_case_hashes"]]
                    ),
                    h1_case_hashes=(
                        None
                        if item.get("h1_case_hashes") is None
                        else [str(v) for v in item["h1_case_hashes"]]
                    ),
                    score_semantics=(
                        None
                        if item.get("score_semantics") is None
                        else str(item["score_semantics"])
                    ),
                )
                for name, item in data["routes"].items()
            }
            return cls(
                cfar_version=str(data["cfar_version"]),
                created_at=str(data["created_at"]),
                system_pfa_budget=(
                    None
                    if data.get("system_pfa_budget") is None
                    else float(data["system_pfa_budget"])
                ),
                decision_scope=(
                    None
                    if data.get("decision_scope") is None
                    else str(data["decision_scope"])
                ),
                routes=routes,
            )
        except KeyError as exc:
            raise ValidationError(f"manifest is missing required field: {exc}") from exc

    def verify_identity(
        self,
        expected: Mapping[str, Mapping[str, str]],
        *,
        strict: bool = False,
    ) -> list[str]:
        """Diff the recorded scorer identity against what you intend to deploy.

        By default this is a **partial** check: only the routes and keys you
        list in ``expected`` are compared, so an empty result means "every
        entry I checked matches" — not "the deployment is fully verified".
        Pass ``strict=True`` for complete coverage: every calibrated route
        must appear in ``expected``, and every identity key recorded at
        calibration time must be checked.

        Args:
            expected: mapping of route name to the identity entries you are
                about to deploy — e.g. ``{"router": {"model": "d3-edge",
                "prompt_sha256": "..."}}``.
            strict: when True, also report calibrated routes absent from
                ``expected`` and recorded identity keys you did not check.

        Returns:
            Human-readable mismatch strings; an empty list means every
            checked entry matches the recorded calibration identity (and,
            with ``strict=True``, that coverage is complete).
        """
        mismatches: list[str] = []
        for route, entries in expected.items():
            artifact = self.routes.get(route)
            if artifact is None:
                mismatches.append(
                    f"route {route!r}: not present in the manifest"
                )
                continue
            recorded = artifact.scorer or {}
            for key, value in entries.items():
                if key not in recorded:
                    mismatches.append(
                        f"route {route!r}: identity key {key!r} was not recorded "
                        "at calibration time"
                    )
                elif str(recorded[key]) != str(value):
                    mismatches.append(
                        f"route {route!r}: {key} mismatch — calibrated with "
                        f"{recorded[key]!r}, deploying {value!r}"
                    )
            if strict:
                for key in sorted(set(recorded) - set(entries)):
                    mismatches.append(
                        f"strict: route {route!r} recorded identity key "
                        f"{key!r} was not checked"
                    )
        if strict:
            for route in sorted(set(self.routes) - set(expected)):
                mismatches.append(
                    f"strict: calibrated route {route!r} is absent from the "
                    "expected identity — its deployment is unverified"
                )
        return mismatches

    def save(self, path: str | Path) -> Path:
        """Serialize the manifest to a JSON file and return its path."""
        target = Path(path)
        if target.parent and not target.parent.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationManifest":
        """Load a manifest from a JSON file."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValidationError(f"cannot read manifest file {str(path)!r}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"manifest file {str(path)!r} is not valid JSON: {exc}"
            ) from exc
        return cls.from_dict(data)


@dataclass(frozen=True)
class GateReport:
    """Structured outcome of :meth:`RuntimeGate.evaluate_detailed`.

    ``complete`` is True only when every calibrated route was scored, no
    unknown routes appeared, and no score was invalid — the precondition
    for the calibrated false-alarm budget to mean anything at runtime.
    """

    triggered_routes: list[str]
    """Calibrated routes whose score exceeded their threshold, best first."""
    unchecked_calibrated_routes: list[str]
    """Calibrated routes that received no score — fail-open risk: the gate
    cannot check them, so their false-alarm and recall guarantees do not
    apply to this call."""
    unknown_routes: list[str]
    """Routes in the score mapping that are absent from the manifest."""
    invalid_routes: list[str]
    """Routes whose score was non-numeric or outside [0, 1]."""
    complete: bool
    """True when ``unchecked``, ``unknown`` and ``invalid`` are all empty."""


class RuntimeGate:
    """Latency-critical route gate backed by a pre-cached threshold dict.

    Lookup is a plain ``dict`` access per route, keeping ``evaluate()`` in the
    microsecond range. Scores for routes absent from the manifest are ignored
    by ``evaluate()``; use :meth:`evaluate_detailed` (or ``strict=True``) when
    a missing calibrated route must not pass silently — for guardrails that
    is a fail-open condition.
    """

    def __init__(self, manifest: CalibrationManifest) -> None:
        self._manifest = manifest
        self._thresholds: dict[str, float] = {
            route: float(artifact.threshold)
            for route, artifact in manifest.routes.items()
        }

    @property
    def manifest(self) -> CalibrationManifest:
        return self._manifest

    @property
    def routes(self) -> tuple[str, ...]:
        return tuple(self._thresholds)

    @classmethod
    def from_manifest(cls, path: str | Path) -> "RuntimeGate":
        """Build a gate directly from a manifest JSON file."""
        return cls(CalibrationManifest.load(path))

    def evaluate_detailed(
        self, scores: Mapping[str, float], min_margin: float = 0.0
    ) -> GateReport:
        """Evaluate and return a structured report instead of only triggers.

        Unlike :meth:`evaluate`, invalid scores are collected into
        ``invalid_routes`` instead of raising, and routes are classified as
        triggered / unchecked / unknown so a fail-open call is visible.
        """
        if min_margin < 0.0:
            raise ValidationError(f"min_margin must be >= 0, got {min_margin}")
        thresholds = self._thresholds
        triggered: list[tuple[str, float]] = []
        invalid: list[str] = []
        for route, score in scores.items():
            threshold = thresholds.get(route)
            if threshold is None:
                continue
            try:
                value = float(score)
            except (TypeError, ValueError):
                invalid.append(route)
                continue
            if value != value or value < 0.0 or value > 1.0:
                invalid.append(route)
                continue
            if exceeds(value, threshold):
                triggered.append((route, value))
        unchecked = sorted(set(thresholds) - set(scores))
        unknown = sorted(set(scores) - set(thresholds))
        triggered.sort(key=lambda item: item[1], reverse=True)
        if min_margin > 0.0 and triggered:
            floor = triggered[0][1] - min_margin
            triggered = [item for item in triggered if item[1] >= floor]
        return GateReport(
            triggered_routes=[route for route, _ in triggered],
            unchecked_calibrated_routes=unchecked,
            unknown_routes=unknown,
            invalid_routes=invalid,
            complete=not (unchecked or unknown or invalid),
        )

    def evaluate(
        self,
        scores: Mapping[str, float],
        min_margin: float = 0.0,
        strict: bool = False,
    ) -> list[str]:
        """Return triggered routes sorted by descending score.

        A route triggers when its score exceeds the calibrated threshold.
        When ``min_margin > 0``, only routes within ``min_margin`` of the top
        triggered score are kept.

        Args:
            scores: mapping of route name to a confidence score in ``[0, 1]``.
            min_margin: minimum score relative to the top triggered route.
            strict: when True, raise if any calibrated route received no
                score, or if any scored route is unknown to the manifest —
                the fail-open guard for production gateways.

        Returns:
            Names of triggered routes, best score first.

        Raises:
            ValidationError: on non-numeric or out-of-range scores, or
                (``strict=True``) on unchecked calibrated routes.
        """
        if strict:
            unchecked = sorted(set(self._thresholds) - set(scores))
            if unchecked:
                raise ValidationError(
                    f"strict gate: calibrated routes were not scored: {unchecked}; "
                    "refusing to evaluate partially (fail-open risk)"
                )
            unknown = sorted(set(scores) - set(self._thresholds))
            if unknown:
                raise ValidationError(
                    f"strict gate: scores contain routes absent from the "
                    f"manifest: {unknown}; refusing to evaluate (deployment "
                    "inconsistency — the scorer does not match the calibration)"
                )
        if min_margin < 0.0:
            raise ValidationError(f"min_margin must be >= 0, got {min_margin}")
        thresholds = self._thresholds
        triggered: list[tuple[str, float]] = []
        for route, score in scores.items():
            threshold = thresholds.get(route)
            if threshold is None:
                continue
            try:
                value = float(score)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"score for route {route!r} must be numeric: {exc}"
                ) from exc
            if value != value or value < 0.0 or value > 1.0:
                raise ValidationError(
                    f"score for route {route!r} must be a finite value in [0, 1], "
                    f"got {score!r}"
                )
            if exceeds(value, threshold):
                triggered.append((route, value))
        if not triggered:
            return []
        triggered.sort(key=lambda item: item[1], reverse=True)
        if min_margin > 0.0:
            floor = triggered[0][1] - min_margin
            triggered = [item for item in triggered if item[1] >= floor]
        return [route for route, _ in triggered]

    def decide(
        self,
        scores: Mapping[str, float],
        true_route: str | None = None,
        *,
        policy: str = "exactly_one",
        identity_verified: bool = True,
    ) -> RouteDecision:
        """Decide one multi-route case with explicit abstention semantics.

        Unlike :meth:`evaluate` (which returns triggered routes and leaves
        the multi-route policy to the caller), ``decide`` classifies the
        case into the explicit taxonomy of :mod:`cfar.decision`:
        ``correct_accept`` / ``wrong_accept`` / ``accept`` (ungraded) /
        ``abstain_zero`` / ``abstain_multiple`` / ``uncalibrated_route`` /
        ``invalid_identity``. Under the default ``exactly_one`` policy,
        multiple activations abstain — never false-execute. Aggregate a
        batch with :func:`cfar.decision.summarize_decisions` for joint
        metrics (coverage, accepted precision, conflict and abstention
        rates).

        Args:
            scores: mapping of route name to a score in ``[0, 1]``. Every
                calibrated route must be scored and no unknown route may
                appear — otherwise the state is ``uncalibrated_route``
                (the decision cannot be certified; same fail-closed rule
                as the strict gate).
            true_route: optional ground-truth route for this case (must be
                a calibrated route); grades accepts into
                ``correct_accept`` / ``wrong_accept``.
            policy: ``"exactly_one"`` (default) or ``"top_one"`` (resolve
                multiple activations to the highest score; a tie at the
                top abstains).
            identity_verified: pass False when
                :meth:`~CalibrationManifest.verify_identity` reported a
                mismatch — the state is then ``invalid_identity`` and the
                thresholds do not apply to this call.

        Returns:
            :class:`cfar.decision.RouteDecision`.

        Raises:
            ValidationError: unknown policy, or a ground-truth route that
                is not a calibrated route.
        """
        return decide_route(
            self._thresholds,
            scores,
            true_route,
            policy=policy,
            identity_verified=identity_verified,
        )

    def exceeds(self, route: str, score: float) -> bool:
        """Strict exceedance under the calibrated contract: score > threshold.

        This is the one comparison a runtime should hand-roll *never*.
        cfar calibrates ``P(score > gamma | H0)`` with strict exceedance;
        an ``>=`` at one call site fires on score atoms the budget never
        accounted for, and validation — which counts with this operator —
        cannot see the mismatch. ``score == threshold`` returns False.

        Args:
            route: a calibrated route name.
            score: a finite score in ``[0, 1]``.

        Returns:
            True when the score strictly exceeds the route's threshold.

        Raises:
            ValidationError: unknown route, or a non-numeric / non-finite
                / out-of-range score.
        """
        threshold = self._thresholds.get(route)
        if threshold is None:
            raise ValidationError(
                f"route {route!r} is not calibrated; calibrated routes: "
                f"{sorted(self._thresholds)}"
            )
        try:
            value = float(score)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"score for route {route!r} must be numeric: {exc}"
            ) from exc
        if value != value or value < 0.0 or value > 1.0:
            raise ValidationError(
                f"score for route {route!r} must be a finite value in "
                f"[0, 1], got {score!r}"
            )
        return bool(exceeds(value, threshold))


@dataclass(frozen=True)
class RouteDiff:
    """Deterministic per-route diff between two manifest artifacts."""

    route: str
    status: str
    """``"unchanged"``, ``"changed"``, ``"added"`` (only in new), or
    ``"removed"`` (only in old)."""
    old_threshold: float | None
    new_threshold: float | None
    threshold_delta: float | None
    """``new - old``; None when the route exists in only one manifest."""
    old_ci: tuple[float, float] | None = None
    new_ci: tuple[float, float] | None = None
    changed_fields: list[str] = field(default_factory=list)
    """Artifact fields that differ (threshold, ci, target_pfa, method,
    n_samples, prompt, scorer identity, score_semantics)."""


@dataclass(frozen=True)
class ManifestDiff:
    """Deterministic diff between two calibration manifests.

    Facts only, by design: threshold and CI deltas, route additions and
    removals, prompt / identity / score-contract differences, manifest
    hashes, and — when a shared reference-score set is supplied — the
    number of decisions that flip between the two thresholds under the
    strict operator. NO statistical claims: overlapping or non-overlapping
    bootstrap CIs establish nothing about "recalibration noise" or
    operational distinguishability, so this diff makes neither claim.
    Operational impact needs fresh paired validation, not a CI comparison.
    """

    old_sha256: str
    new_sha256: str
    comparable: bool
    """False when a change breaks apples-to-apples threshold comparison
    (score semantics, decision scope, estimator, target PFA, route set,
    prompt, or scorer identity changed) — the diff still reports every
    fact; the flag says the threshold delta is not a like-for-like
    number."""
    comparability_reasons: list[str] = field(default_factory=list)
    routes: list[RouteDiff] = field(default_factory=list)
    decision_flips: dict[str, int] | None = None
    """Per-route count of reference cases whose decision flips between
    the two thresholds (strict operator); None when no reference scores
    were supplied."""
    total_decision_flips: int | None = None

    def summary(self) -> str:
        """Fixed-width ASCII summary of the deterministic diff."""
        header = (
            f"{'route':<20} {'status':<10} {'old':>9} {'new':>9} "
            f"{'delta':>9}  changed fields"
        )
        major = "=" * len(header)
        lines = [
            "CFAR Manifest Diff (deterministic)",
            major,
            f"old sha256: {self.old_sha256}",
            f"new sha256: {self.new_sha256}",
            "comparable: " + ("yes" if self.comparable else "NO"),
        ]
        for reason in self.comparability_reasons:
            lines.append(f"  - {reason}")
        lines += [major, header, "-" * len(header)]
        for diff in self.routes:
            old = "-" if diff.old_threshold is None else f"{diff.old_threshold:.4f}"
            new = "-" if diff.new_threshold is None else f"{diff.new_threshold:.4f}"
            delta = (
                "-" if diff.threshold_delta is None
                else f"{diff.threshold_delta:+.4f}"
            )
            fields = ", ".join(diff.changed_fields) or "-"
            lines.append(
                f"{diff.route:<20} {diff.status:<10} {old:>9} {new:>9} "
                f"{delta:>9}  {fields}"
            )
        lines.append(major)
        if self.decision_flips is not None:
            flips = ", ".join(
                f"{route}={count}"
                for route, count in sorted(self.decision_flips.items())
            )
            lines.append(
                f"decision flips on the reference scores (strict >): "
                f"{flips} (total {self.total_decision_flips})"
            )
        lines.append(
            "A deterministic artifact diff — no statistical claims. "
            "Overlapping or non-overlapping CIs establish nothing about "
            "operational distinguishability; for impact, re-validate on "
            "fresh paired data."
        )
        return "\n".join(lines)


def compare_manifests(
    old: CalibrationManifest,
    new: CalibrationManifest,
    *,
    reference_scores: Mapping[str, ArrayLike] | None = None,
) -> ManifestDiff:
    """Diff two calibration manifests — deterministic facts only.

    Reports per-route threshold and CI deltas, route additions/removals,
    and every changed artifact field (prompt, scorer identity, score
    semantics, estimator, target PFA, sample counts), plus both manifest
    hashes. ``comparable=False`` flags that a change breaks
    apples-to-apples threshold comparison; the facts are still reported.

    When ``reference_scores`` is supplied (a mapping of route name to a
    score array shared by both thresholds), the diff counts **decision
    flips**: cases whose strict-``>`` comparison changes between the old
    and new threshold. Deterministic counting — no statistical language.

    Args:
        old: the previous manifest.
        new: the candidate manifest.
        reference_scores: optional per-route score arrays over the same
            cases; routes must exist in both manifests.

    Returns:
        :class:`ManifestDiff`.

    Raises:
        ValidationError: reference scores for routes absent from either
            manifest.
    """
    import numpy as np

    reasons: list[str] = []
    if set(old.routes) != set(new.routes):
        reasons.append(
            "route set changed: added "
            f"{sorted(set(new.routes) - set(old.routes))}, removed "
            f"{sorted(set(old.routes) - set(new.routes))}"
        )
    if old.decision_scope != new.decision_scope:
        reasons.append(
            f"decision scope changed: {old.decision_scope!r} -> "
            f"{new.decision_scope!r}"
        )
    route_diffs: list[RouteDiff] = []
    for route in sorted(set(old.routes) | set(new.routes)):
        old_art = old.routes.get(route)
        new_art = new.routes.get(route)
        if old_art is None or new_art is None:
            route_diffs.append(
                RouteDiff(
                    route=route,
                    status="added" if old_art is None else "removed",
                    old_threshold=None if old_art is None else old_art.threshold,
                    new_threshold=None if new_art is None else new_art.threshold,
                    threshold_delta=None,
                )
            )
            continue
        changed: list[str] = []
        if old_art.threshold != new_art.threshold:
            changed.append("threshold")
        if (old_art.ci_low, old_art.ci_high) != (new_art.ci_low, new_art.ci_high):
            changed.append("ci")
        if old_art.target_pfa != new_art.target_pfa:
            changed.append("target_pfa")
            reasons.append(f"route {route!r}: target PFA changed")
        if old_art.method != new_art.method:
            changed.append("method")
            reasons.append(f"route {route!r}: estimator changed")
        if old_art.n_samples != new_art.n_samples:
            changed.append("n_samples")
        if old_art.prompt != new_art.prompt:
            changed.append("prompt")
            reasons.append(f"route {route!r}: prompt changed")
        if old_art.scorer != new_art.scorer:
            changed.append("scorer")
            reasons.append(f"route {route!r}: scorer identity changed")
        if old_art.score_semantics != new_art.score_semantics:
            changed.append("score_semantics")
            reasons.append(f"route {route!r}: score semantics changed")
        route_diffs.append(
            RouteDiff(
                route=route,
                status="changed" if changed else "unchanged",
                old_threshold=old_art.threshold,
                new_threshold=new_art.threshold,
                threshold_delta=new_art.threshold - old_art.threshold,
                old_ci=(old_art.ci_low, old_art.ci_high),
                new_ci=(new_art.ci_low, new_art.ci_high),
                changed_fields=changed,
            )
        )
    flips: dict[str, int] | None = None
    total_flips: int | None = None
    if reference_scores is not None:
        if not isinstance(reference_scores, Mapping) or not reference_scores:
            raise ValidationError(
                "reference_scores must be a non-empty mapping of route "
                "name to score array"
            )
        shared = set(old.routes) & set(new.routes)
        unknown = sorted(set(reference_scores) - shared)
        if unknown:
            raise ValidationError(
                f"reference_scores contains routes absent from one of the "
                f"manifests: {unknown}"
            )
        flips = {}
        total_flips = 0
        for route, scores in reference_scores.items():
            arr = np.asarray(scores, dtype=np.float64)
            if arr.ndim != 1 or arr.size == 0:
                raise ValidationError(
                    f"reference_scores for route {route!r} must be a "
                    "non-empty 1-D score array"
                )
            old_hits = exceeds(arr, old.routes[route].threshold)
            new_hits = exceeds(arr, new.routes[route].threshold)
            count = int(np.sum(old_hits != new_hits))
            flips[route] = count
            total_flips += count
    return ManifestDiff(
        old_sha256=old.canonical_sha256(),
        new_sha256=new.canonical_sha256(),
        comparable=not reasons,
        comparability_reasons=reasons,
        routes=route_diffs,
        decision_flips=flips,
        total_decision_flips=total_flips,
    )
