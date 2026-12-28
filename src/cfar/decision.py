"""Explicit multi-route decision semantics.

Per-route thresholds answer "does this route fire?"; they do not answer
"what should the system do?" Six independently calibrated routes are not
automatically a calibrated multi-route system, and a runtime dispatch
needs explicit states, not an implicit argmax. This module gives a
multi-route decision its honest taxonomy:

* ``correct_accept`` — exactly one route activates and it is the right one;
* ``wrong_accept`` — exactly one route activates and it is the wrong one;
* ``abstain_zero`` — no route activates;
* ``abstain_multiple`` — multiple routes activate and the policy abstains
  (under ``exactly_one``), or the top score is tied (under ``top_one``);
* ``uncalibrated_route`` — a relevant route lacks a valid calibrated
  threshold: an unknown route was scored, a calibrated route received no
  score, or a score was non-numeric / out of range — the decision cannot
  be certified;
* ``invalid_identity`` — the deployed scorer does not match the
  calibration identity; the thresholds do not apply to this call.

Abstention is a decision, not a failure: under ``exactly_one`` (the
default), multiple activations abstain rather than false-execute. The
ungraded counterpart ``accept`` appears when no ground-truth route is
supplied (production dispatch has no truth at runtime); graded metrics in
:class:`DecisionReport` are only computed for graded batches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from cfar.exceptions import ValidationError
from cfar.predicate import exceeds

__all__ = ["RouteDecision", "DecisionReport", "decide_route", "summarize_decisions"]

POLICIES = ("exactly_one", "top_one")
"""Supported activation policies. ``exactly_one`` (default): multiple
activations abstain — never false-execute. ``top_one``: resolve multiple
activations to the highest score; a tie at the top abstains."""

_DECISION_STATES = (
    "correct_accept",
    "wrong_accept",
    "accept",
    "abstain_zero",
    "abstain_multiple",
    "uncalibrated_route",
    "invalid_identity",
)


@dataclass(frozen=True)
class RouteDecision:
    """One multi-route decision with its explicit state."""

    state: str
    """One of :data:`_DECISION_STATES` — see the module docstring for the
    taxonomy. ``accept`` is the ungraded counterpart of
    ``correct_accept``/``wrong_accept`` (no ground truth supplied)."""
    accepted_route: str | None
    """The route the policy accepted, or None when the decision abstains
    or cannot be certified."""
    triggered_routes: tuple[str, ...]
    """Calibrated routes whose score exceeded their threshold, best score
    first — reported even for abstaining or uncertifiable decisions, so
    the audit trail shows what the gate saw."""
    policy: str
    """The activation policy in effect (see :data:`POLICIES`)."""
    true_route: str | None = None
    """The ground-truth route this case belonged to, when supplied."""

    def to_dict(self) -> dict:
        """Plain (JSON-ready) representation for decision logging.

        The decision log record needs more than this — schema and cfar
        versions, the manifest SHA-256, the input scores, the identity
        verification result, a timestamp, and a pseudonymous case id —
        see the production patterns in the README. This method covers
        the decision half of that record.
        """
        return {
            "state": self.state,
            "accepted_route": self.accepted_route,
            "triggered_routes": list(self.triggered_routes),
            "policy": self.policy,
            "true_route": self.true_route,
        }


def decide_route(
    thresholds: Mapping[str, float],
    scores: Mapping[str, float],
    true_route: str | None = None,
    *,
    policy: str = "exactly_one",
    identity_verified: bool = True,
) -> RouteDecision:
    """Decide a multi-route case against calibrated thresholds.

    State precedence: ``invalid_identity`` (the thresholds do not apply)
    beats ``uncalibrated_route`` (the decision cannot be certified), which
    beats the activation states. A calibrated route that received no
    score is an uncertifiable decision, not a silent pass — the same
    fail-closed rule as the strict gate.

    Args:
        thresholds: mapping of calibrated route name to its threshold.
        scores: mapping of route name to a score in ``[0, 1]``.
        true_route: optional ground-truth route for this case; when given
            it must be a calibrated route, and accepts are graded into
            ``correct_accept`` / ``wrong_accept``.
        policy: ``"exactly_one"`` (default; multiple activations abstain)
            or ``"top_one"`` (resolve to the highest score; a tie at the
            top abstains).
        identity_verified: False when the deployed scorer failed
            :meth:`~cfar.manifest.CalibrationManifest.verify_identity` —
            the calibrated thresholds do not apply to this call.

    Returns:
        :class:`RouteDecision`.

    Raises:
        ValidationError: unknown policy, or a ground-truth route that is
            not a calibrated route.
    """
    if policy not in POLICIES:
        raise ValidationError(
            f"policy must be one of {POLICIES}, got {policy!r}"
        )
    if not isinstance(scores, Mapping):
        raise ValidationError("scores must be a mapping of route name to score")
    if true_route is not None and true_route not in thresholds:
        raise ValidationError(
            f"true_route {true_route!r} is not a calibrated route "
            f"(calibrated: {sorted(thresholds)})"
        )
    triggered: list[tuple[str, float]] = []
    uncertifiable = False
    for route, score in scores.items():
        threshold = thresholds.get(route)
        if threshold is None:
            # a scored route the gate never calibrated
            uncertifiable = True
            continue
        try:
            value = float(score)
        except (TypeError, ValueError):
            uncertifiable = True
            continue
        if value != value or value < 0.0 or value > 1.0:
            uncertifiable = True
            continue
        if exceeds(value, threshold):
            triggered.append((route, value))
    if set(thresholds) - set(scores):
        # a calibrated route received no score: the decision is incomplete
        uncertifiable = True
    triggered.sort(key=lambda item: item[1], reverse=True)
    triggered_names = tuple(route for route, _ in triggered)
    if not identity_verified:
        return RouteDecision(
            state="invalid_identity",
            accepted_route=None,
            triggered_routes=triggered_names,
            policy=policy,
            true_route=true_route,
        )
    if uncertifiable:
        return RouteDecision(
            state="uncalibrated_route",
            accepted_route=None,
            triggered_routes=triggered_names,
            policy=policy,
            true_route=true_route,
        )
    if not triggered:
        return RouteDecision(
            state="abstain_zero",
            accepted_route=None,
            triggered_routes=triggered_names,
            policy=policy,
            true_route=true_route,
        )
    accepted: str | None = None
    if policy == "exactly_one":
        if len(triggered) == 1:
            accepted = triggered[0][0]
    else:  # top_one: resolve to the highest score; a tie at the top abstains
        if len(triggered) == 1 or triggered[0][1] > triggered[1][1]:
            accepted = triggered[0][0]
    if accepted is None:
        return RouteDecision(
            state="abstain_multiple",
            accepted_route=None,
            triggered_routes=triggered_names,
            policy=policy,
            true_route=true_route,
        )
    if true_route is None:
        state = "accept"
    elif accepted == true_route:
        state = "correct_accept"
    else:
        state = "wrong_accept"
    return RouteDecision(
        state=state,
        accepted_route=accepted,
        triggered_routes=triggered_names,
        policy=policy,
        true_route=true_route,
    )


@dataclass(frozen=True)
class DecisionReport:
    """Joint metrics over a batch of :class:`RouteDecision` objects.

    Graded metrics (coverage, accepted precision, wrong-acceptance rate)
    exist only when every decision was graded — a single ungraded
    ``accept`` makes the batch ungraded and those fields None, rather than
    silently mixing production traffic with evaluation truth.
    """

    n: int
    graded: bool
    """True when every decision carried ground truth (no ungraded
    ``accept`` states)."""
    counts: dict[str, int] = field(default_factory=dict)
    """Number of decisions per state (only states that occurred)."""
    coverage: float | None = None
    """Fraction of cases where a route was accepted (graded batches only)."""
    accepted_precision: float | None = None
    """correct_accept / all accepts (graded batches with accepts only)."""
    wrong_acceptance_rate: float | None = None
    """wrong_accept / n (graded batches only)."""
    abstention_rate: float = 0.0
    """(abstain_zero + abstain_multiple) / n."""
    conflict_rate: float = 0.0
    """abstain_multiple / n — the multiple-activation conflict rate."""
    zero_activation_rate: float = 0.0
    """abstain_zero / n."""

    def to_dict(self) -> dict:
        """Plain (JSON-ready) representation of the joint metrics."""
        return {
            "n": self.n,
            "graded": self.graded,
            "counts": dict(self.counts),
            "coverage": self.coverage,
            "accepted_precision": self.accepted_precision,
            "wrong_acceptance_rate": self.wrong_acceptance_rate,
            "abstention_rate": self.abstention_rate,
            "conflict_rate": self.conflict_rate,
            "zero_activation_rate": self.zero_activation_rate,
        }

    def summary(self) -> str:
        """Fixed-width ASCII summary of the joint decision metrics."""
        header = f"{'state':<20} {'count':>6} {'rate':>8}"
        major = "=" * len(header)
        lines = [
            f"CFAR Multi-route Decision Report (n = {self.n})",
            major,
            header,
            "-" * len(header),
        ]
        for state in _DECISION_STATES:
            if state in self.counts:
                lines.append(
                    f"{state:<20} {self.counts[state]:>6d} "
                    f"{self.counts[state] / self.n:>8.2%}"
                )
        lines.append(major)
        if self.graded:
            assert self.coverage is not None
            lines.append(f"coverage (accepts):        {self.coverage:>8.2%}")
            if self.accepted_precision is not None:
                lines.append(f"accepted precision:       {self.accepted_precision:>8.2%}")
            assert self.wrong_acceptance_rate is not None
            lines.append(f"wrong acceptance rate:    {self.wrong_acceptance_rate:>8.2%}")
        else:
            lines.append(
                "UNGRADED batch (production traffic, no ground truth) — "
                "precision/coverage metrics withheld."
            )
        lines.append(f"abstention rate:          {self.abstention_rate:>8.2%}")
        lines.append(f"conflict rate:            {self.conflict_rate:>8.2%}")
        lines.append(f"zero-activation rate:     {self.zero_activation_rate:>8.2%}")
        lines.append(major)
        lines.append(
            "Abstention is a decision, not a failure; uncalibrated_route "
            "and invalid_identity mark decisions the calibration cannot "
            "certify — count them, do not route around them."
        )
        return "\n".join(lines)


def summarize_decisions(decisions: list[RouteDecision]) -> DecisionReport:
    """Aggregate a batch of decisions into joint metrics.

    Raises:
        ValidationError: empty batch.
    """
    if not decisions:
        raise ValidationError("summarize_decisions needs at least one decision")
    counts: dict[str, int] = {}
    for decision in decisions:
        counts[decision.state] = counts.get(decision.state, 0) + 1
    n = len(decisions)
    graded = "accept" not in counts
    accepts = counts.get("correct_accept", 0) + counts.get("wrong_accept", 0)
    zero = counts.get("abstain_zero", 0)
    multiple = counts.get("abstain_multiple", 0)
    precision: float | None = None
    if graded and accepts > 0:
        precision = counts.get("correct_accept", 0) / accepts
    return DecisionReport(
        n=n,
        counts=dict(sorted(counts.items())),
        graded=graded,
        coverage=(accepts / n) if graded else None,
        accepted_precision=precision,
        wrong_acceptance_rate=(counts.get("wrong_accept", 0) / n) if graded else None,
        abstention_rate=(zero + multiple) / n,
        conflict_rate=multiple / n,
        zero_activation_rate=zero / n,
    )
