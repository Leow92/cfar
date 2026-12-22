"""Scoring harness: calibrate and compare scorers over raw text datasets.

cfar itself never loads models or inspects text content. You provide a
:class:`ScoreFn` — a callable that turns a batch of texts into bounded
``[0, 1]`` confidence scores, typically your model composed with a cfar
adapter::

    score_fn = lambda emails: from_cosine(model.encode(emails) @ desc_emb)
    score_fn = lambda emails: from_logits(llm_yes_logodds(emails))

The harness runs each scorer over your datasets, calibrates cutoffs, and
ranks candidate scorers by H1 recall at a fixed false-alarm budget. Because
the same ``ScoreFn`` is used offline and at runtime, the threshold is
derived from the exact scoring path that runs in production — record the
scorer identity (``scorer_identity=``) and monitor drift to detect when
that pairing breaks.

Labeled datasets in the ``{"case", "label"}`` schema (see
:mod:`cfar.dataset`) are accepted directly via :func:`calibrate_from_dataset`
and :func:`compare_scorers_on_dataset` — cfar validates the schema and
partitions H0 (benign) / H1 (signal) by label itself.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import ArrayLike

from cfar import __version__
from cfar.calibrator import CalibrationEvidence, MultiRouteCalibrator
from cfar.dataset import DatasetRecord, load_dataset, validate_dataset
from cfar.exceptions import CalibrationError, ValidationError

__all__ = [
    "ScoreFn",
    "calibrate_from_texts",
    "calibrate_from_dataset",
    "compare_scorers",
    "compare_scorers_on_dataset",
    "ScorerRanking",
    "ScorerComparison",
    "ScorerFailure",
]

ScoreFn = Callable[[Sequence[str]], ArrayLike]
"""Turns a batch of texts into a 1-D array of bounded ``[0, 1]`` scores."""


def _as_text_list(texts: object, label: str) -> list[str]:
    """Validate a text sample and return it as a list."""
    if isinstance(texts, str):
        raise ValidationError(
            f"{label} looks like a single text; pass a sequence of texts instead"
        )
    try:
        items = list(texts)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValidationError(f"{label} must be a sequence of texts: {exc}") from exc
    if not items:
        raise ValidationError(f"{label} must not be empty")
    return items


def _resolve_scorers(
    scorers: ScoreFn | Mapping[str, ScoreFn], h0_texts: Mapping[str, list[str]]
) -> dict[str, ScoreFn]:
    """Normalize a bare ScoreFn or a route mapping into route -> ScoreFn."""
    if callable(scorers):
        if len(h0_texts) != 1:
            raise ValidationError(
                "a bare ScoreFn is only valid when h0_texts has exactly one "
                f"route; got {len(h0_texts)} routes: {sorted(h0_texts)}"
            )
        return {next(iter(h0_texts)): scorers}
    if not isinstance(scorers, Mapping) or not scorers:
        raise ValidationError(
            "scorers must be a ScoreFn or a non-empty mapping of route to ScoreFn"
        )
    missing = sorted(set(h0_texts) - set(scorers))
    extra = sorted(set(scorers) - set(h0_texts))
    if missing:
        raise ValidationError(f"scorers is missing routes present in h0_texts: {missing}")
    if extra:
        raise ValidationError(f"scorers contains routes absent from h0_texts: {extra}")
    return {route: scorers[route] for route in h0_texts}


def _apply_scorer(
    name: str, route: str, score_fn: ScoreFn, texts: list[str]
) -> np.ndarray:
    """Run one scorer over one text sample and validate its output shape."""
    try:
        scores = score_fn(list(texts))
        arr = np.asarray(scores, dtype=np.float64)
    except ValidationError:
        raise
    except Exception as exc:  # user scorer failed; surface a clear message
        raise ValidationError(
            f"scorer {name!r} failed on route {route!r}: {exc}"
        ) from exc
    if arr.ndim != 1:
        raise ValidationError(
            f"scorer {name!r} must return 1-D scores for route {route!r}, "
            f"got {arr.ndim}-D"
        )
    if arr.shape[0] != len(texts):
        raise ValidationError(
            f"scorer {name!r} returned {arr.shape[0]} scores for route {route!r} "
            f"but received {len(texts)} texts"
        )
    return arr


def _validate_texts(
    h0_texts: Mapping[str, Sequence[str]],
    h1_texts: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]] | None]:
    if not isinstance(h0_texts, Mapping) or not h0_texts:
        raise ValidationError(
            "h0_texts must be a non-empty mapping of route name to benign texts"
        )
    h0 = {route: _as_text_list(texts, f"h0_texts for route {route!r}")
          for route, texts in h0_texts.items()}
    h1: dict[str, list[str]] | None = None
    if h1_texts is not None:
        if not isinstance(h1_texts, Mapping):
            raise ValidationError("h1_texts must be a mapping of route name to texts")
        unknown = sorted(set(h1_texts) - set(h0))
        if unknown:
            raise ValidationError(
                f"h1_texts contains routes absent from h0_texts: {unknown}"
            )
        h1 = {route: _as_text_list(texts, f"h1_texts for route {route!r}")
              for route, texts in h1_texts.items()}
    return h0, h1


def _case_hashes(texts: Sequence[str]) -> list[str]:
    """Sorted full SHA-256 hash per case — the split-protection fingerprint.

    Detects exact-case overlap only, not near-duplicates, and a hash is not
    anonymization (it identifies its input to anyone who has the input).
    """
    return sorted(
        hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts
    )


def _score_datasets(
    scorers: dict[str, ScoreFn],
    h0: dict[str, list[str]],
    h1: dict[str, list[str]] | None,
    name: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    h0_scores = {
        route: _apply_scorer(name, route, fn, h0[route])
        for route, fn in scorers.items()
    }
    h1_scores = None
    if h1 is not None:
        h1_scores = {
            route: _apply_scorer(name, route, scorers[route], h1[route])
            for route in h1
        }
    return h0_scores, h1_scores


def _make_calibrator(
    target_pfa: float | Mapping[str, float] | None,
    system_pfa: float | None,
    method: Any,
    n_simulations: int,
    n_bootstrap: int,
    tail_fraction: float,
    random_state: int | np.random.Generator | None,
) -> MultiRouteCalibrator:
    return MultiRouteCalibrator(
        target_pfa=target_pfa,
        system_pfa=system_pfa,
        method=method,
        n_simulations=n_simulations,
        n_bootstrap=n_bootstrap,
        tail_fraction=tail_fraction,
        random_state=random_state,
    )


def _check_name(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a non-empty string")


def _resolve_dataset(
    records: str | Path | Sequence[Any],
    signal_label: str,
) -> tuple[list[str], list[str]]:
    """Load/validate a dataset and partition it into (benign, signal) cases."""
    if isinstance(records, (str, Path)):
        validated = load_dataset(records)
    else:
        validated = validate_dataset(records)
    h0_cases: list[str] = []
    h1_cases: list[str] = []
    for record in validated:
        if record.label == signal_label:
            h1_cases.append(record.case)
        else:
            h0_cases.append(record.case)
    if not h0_cases:
        raise ValidationError(
            f"dataset contains no benign (label != {signal_label!r}) records"
        )
    return h0_cases, h1_cases


def _calibrate_texts(
    route_fns: dict[str, ScoreFn],
    h0: dict[str, list[str]],
    h1: dict[str, list[str]] | None,
    name: str,
    *,
    target_pfa: float | Mapping[str, float] | None,
    system_pfa: float | None,
    method: Any,
    n_simulations: int,
    n_bootstrap: int,
    tail_fraction: float,
    random_state: int | np.random.Generator | None,
    prompts: Mapping[str, str] | None = None,
    scorer_identity: Mapping[str, Mapping[str, str]] | None = None,
    h0_case_hashes: Mapping[str, Sequence[str]] | None = None,
    h1_case_hashes: Mapping[str, Sequence[str]] | None = None,
) -> CalibrationEvidence:
    """Score the text datasets with the given scorers and calibrate."""
    h0_scores, h1_scores = _score_datasets(route_fns, h0, h1, name=name)
    calibrator = _make_calibrator(
        target_pfa, system_pfa, method,
        n_simulations, n_bootstrap, tail_fraction, random_state,
    )
    return calibrator.calibrate(
        h0_scores, h1_scores=h1_scores, prompts=prompts,
        scorer_identity=scorer_identity,
        h0_case_hashes=h0_case_hashes, h1_case_hashes=h1_case_hashes,
    )


def calibrate_from_texts(
    scorers: ScoreFn | Mapping[str, ScoreFn],
    h0_texts: Mapping[str, Sequence[str]],
    h1_texts: Mapping[str, Sequence[str]] | None = None,
    *,
    target_pfa: float | Mapping[str, float] | None = None,
    system_pfa: float | None = None,
    method: Any = "evt_montecarlo",
    n_simulations: int = 100_000,
    n_bootstrap: int = 300,
    tail_fraction: float = 0.15,
    random_state: int | np.random.Generator | None = 42,
    prompts: Mapping[str, str] | None = None,
    scorer_identity: Mapping[str, Mapping[str, str]] | None = None,
) -> CalibrationEvidence:
    """Score the text datasets with your scorers and calibrate cutoffs.

    The one-call path from raw texts to a calibrated, auditable manifest:
    the harness runs each route's :class:`ScoreFn` over its benign (H0) and
    optional signal (H1) texts, then hands the resulting scores to
    :class:`~cfar.calibrator.MultiRouteCalibrator`.

    Args:
        scorers: a :class:`ScoreFn` (single-route shortcut, ``h0_texts``
            must then have exactly one route) or a mapping of route name to
            :class:`ScoreFn`. Each scorer receives the whole text batch at
            once and must return one bounded ``[0, 1]`` score per text.
        h0_texts: mapping of route name to benign / near-miss texts.
        h1_texts: optional mapping of route name to signal texts; used for
            the H1 recall check and audit histograms.
        target_pfa: per-route false-alarm budget (float or per-route
            mapping) — mutually exclusive with ``system_pfa``.
        system_pfa: joint Sidak family-wise budget split across routes.
        method, n_simulations, n_bootstrap, tail_fraction, random_state, prompts,
        scorer_identity: forwarded to
            :class:`~cfar.calibrator.MultiRouteCalibrator`.

    Returns:
        :class:`~cfar.calibrator.CalibrationEvidence` (thresholds, summary,
        manifest, HTML report).

    Raises:
        ValidationError: invalid datasets, scorer outputs, or budgets.
    """
    h0, h1 = _validate_texts(h0_texts, h1_texts)
    route_fns = _resolve_scorers(scorers, h0)
    return _calibrate_texts(
        route_fns, h0, h1, name="scorer",
        target_pfa=target_pfa, system_pfa=system_pfa, method=method,
        n_simulations=n_simulations, n_bootstrap=n_bootstrap,
        tail_fraction=tail_fraction, random_state=random_state,
        prompts=prompts,
        scorer_identity=scorer_identity,
        h0_case_hashes={route: _case_hashes(texts) for route, texts in h0.items()},
        h1_case_hashes=(
            None if h1 is None
            else {route: _case_hashes(texts) for route, texts in h1.items()}
        ),
    )


def calibrate_from_dataset(
    scorer: ScoreFn,
    records: str | Path | Sequence[Mapping[str, str] | DatasetRecord],
    *,
    route: str,
    signal_label: str,
    prompt: str | None = None,
    scorer_identity: Mapping[str, str] | None = None,
    target_pfa: float | Mapping[str, float] | None = None,
    system_pfa: float | None = None,
    method: Any = "evt_montecarlo",
    n_simulations: int = 100_000,
    n_bootstrap: int = 300,
    tail_fraction: float = 0.15,
    random_state: int | np.random.Generator | None = 42,
) -> CalibrationEvidence:
    """Calibrate one route directly from a labeled dataset.

    The dataset is validated against the ``{"case", "label"}`` schema (see
    :func:`cfar.validate_dataset`) and partitioned by label: records matching
    ``signal_label`` become the H1 (signal) sample, all others the H0
    (benign) sample. The scorer then runs over both, exactly as in
    :func:`calibrate_from_texts`.

    Args:
        scorer: :class:`ScoreFn` for the single route.
        records: a JSON file path or a sequence of raw records (mappings
            with ``case``/``label``) or :class:`DatasetRecord`s.
        route: name of the (single) route; keys the manifest thresholds.
        signal_label: label marking signal records; every other label is
            treated as benign H0 traffic.
        prompt: optional task description / prompt behind the scorer;
            recorded in the manifest — the threshold is only valid for the
            prompt that produced it, so changing the prompt means
            recalibrating.
        scorer_identity: optional flat mapping of identity entries for the
            single route (model + version, channel, dataset hash, ...);
            recorded for deployment verification via
            :meth:`~cfar.manifest.CalibrationManifest.verify_identity`.
        target_pfa, system_pfa, method, n_simulations, n_bootstrap,
        tail_fraction, random_state: forwarded to
            :class:`~cfar.calibrator.MultiRouteCalibrator`.

    Returns:
        :class:`~cfar.calibrator.CalibrationEvidence` (thresholds, summary,
        manifest, HTML report).

    Raises:
        ValidationError: malformed dataset, no benign records, or invalid
            budgets.
    """
    _check_name(route, "route")
    _check_name(signal_label, "signal_label")
    h0_cases, h1_cases = _resolve_dataset(records, signal_label)
    h1 = {route: h1_cases} if h1_cases else None
    return _calibrate_texts(
        {route: scorer}, {route: h0_cases}, h1, name="scorer",
        target_pfa=target_pfa, system_pfa=system_pfa, method=method,
        n_simulations=n_simulations, n_bootstrap=n_bootstrap,
        tail_fraction=tail_fraction, random_state=random_state,
        prompts=None if prompt is None else {route: prompt},
        scorer_identity=None if scorer_identity is None else {route: dict(scorer_identity)},
        h0_case_hashes={route: _case_hashes(h0_cases)},
        h1_case_hashes=None if h1 is None else {route: _case_hashes(h1_cases)},
    )


def _wilson_ci(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (pooled successes/n)."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@dataclass
class ScorerRanking:
    """One candidate's evaluation: evidence plus ranking metrics.

    Two recall aggregates are reported because they answer different
    questions: ``mean_h1_recall`` is the **macro** average (unweighted mean
    of per-route recalls — every route counts equally), ``micro_recall`` is
    the **pooled** proportion (all H1 cases together — every case counts
    equally). The Wilson interval attaches to the micro estimate only.
    Per-route recalls live in ``evidence``.
    """

    name: str
    evidence: CalibrationEvidence
    mean_h1_recall: float
    """Macro average of per-route H1 recalls (routes weighted equally)."""
    micro_recall: float
    """Micro (pooled) H1 recall across all routes' H1 samples."""
    recall_ci_low: float
    """Lower bound of the 95% Wilson interval on the micro (pooled) recall."""
    recall_ci_high: float
    """Upper bound of the 95% Wilson interval on the micro (pooled) recall."""
    worst_h1_recall: float
    """Lowest per-route H1 recall — the weakest link of the candidate."""
    n_advisories: int
    """Total calibration advisories fired across all routes."""


@dataclass
class ScorerFailure:
    """A candidate that could not be calibrated, with the reason.

    Failed candidates are skipped rather than aborting the comparison:
    a degenerate scorer (for example, one whose benign scores are constant)
    is a finding about that candidate, not a reason to discard the
    evaluation of the others.
    """

    name: str
    error: str
    """What went wrong, e.g. 'scores are constant; ...'."""


@dataclass
class ScorerComparison:
    """Ranked result of :func:`compare_scorers`, best candidate first."""

    rankings: list[ScorerRanking]
    failures: list[ScorerFailure] = field(default_factory=list)
    """Candidates that failed calibration, with reasons (may be empty)."""

    @property
    def best(self) -> ScorerRanking:
        """The top-ranked candidate."""
        if not self.rankings:
            failed = ", ".join(f.name for f in self.failures) or "none"
            raise ValidationError(
                "comparison contains no calibratable candidates "
                f"(failed: {failed})"
            )
        return self.rankings[0]

    def summary(self) -> str:
        """Fixed-width ASCII table of the ranking."""
        header = (
            f"{'Candidate':<28} {'Macro Rec':>9} {'Micro Rec':>9} "
            f"{'Micro 95% CI':<19} {'Worst Rec':>9} {'Adv':>4}  Thresholds"
        )
        major = "=" * len(header)
        minor = "-" * len(header)
        lines = [f"CFAR Scorer Comparison (cfar v{__version__})", major, header, minor]
        for ranking in self.rankings:
            thresholds = ", ".join(
                f"{route}={gamma:.4f}" for route, gamma in ranking.evidence.thresholds.items()
            )
            ci = f"[{ranking.recall_ci_low:.4f}, {ranking.recall_ci_high:.4f}]"
            lines.append(
                f"{ranking.name:<28} {ranking.mean_h1_recall:>9.4f} "
                f"{ranking.micro_recall:>9.4f} {ci:<19} "
                f"{ranking.worst_h1_recall:>9.4f} {ranking.n_advisories:>4d}  {thresholds}"
            )
        if self.failures:
            lines.append("Failed candidates (not ranked):")
            for failure in self.failures:
                lines.append(f"  {failure.name}: {failure.error}")
            lines.append(minor)
        budget = self._budget_label()
        lines.append(
            f"Budget: {budget} - PFA targeted on the fitted H0 model "
            "(check advisories); ranked by macro H1 recall, then fewest "
            "advisories. The 95% CI is on the micro (pooled) recall; "
            "non-overlapping CIs suggest a difference, overlapping CIs "
            "are inconclusive — candidates share the same H1 texts, so "
            "use a paired test for inference."
        )
        return "\n".join(lines)

    def _budget_label(self) -> str:
        if not self.rankings:
            return "unset (no calibratable candidate)"
        manifest = self.rankings[0].evidence.manifest
        if manifest.system_pfa_budget is not None:
            return f"system_pfa={manifest.system_pfa_budget:.4f} (Sidak FWER)"
        pfas = ", ".join(
            f"{artifact.route}={artifact.target_pfa:.4f}"
            for artifact in manifest.routes.values()
        )
        return f"per-route target_pfa ({pfas})"


def _rank_candidates(
    candidates: Mapping[str, ScoreFn | Mapping[str, ScoreFn]],
    h0: dict[str, list[str]],
    h1: dict[str, list[str]],
    *,
    target_pfa: float | Mapping[str, float] | None,
    system_pfa: float | None,
    method: Any,
    n_simulations: int,
    n_bootstrap: int,
    tail_fraction: float,
    random_state: int | np.random.Generator | None,
    candidate_prompts: Mapping[str, Mapping[str, str]] | None = None,
    candidate_identity: Mapping[str, Mapping[str, Mapping[str, str]]] | None = None,
    h0_case_hashes: Mapping[str, Sequence[str]] | None = None,
    h1_case_hashes: Mapping[str, Sequence[str]] | None = None,
) -> "ScorerComparison":
    """Calibrate every candidate on the same texts and rank them best-first.

    A candidate that cannot be calibrated (constant scores, degenerate tail,
    ...) is recorded as a failure and skipped; the others are still ranked.
    """
    rankings: list[ScorerRanking] = []
    failures: list[ScorerFailure] = []
    resolved = {name: _resolve_scorers(scorers, h0) for name, scorers in candidates.items()}
    for name, route_fns in resolved.items():
        try:
            evidence = _calibrate_texts(
                route_fns, h0, h1, name=str(name),
                target_pfa=target_pfa, system_pfa=system_pfa, method=method,
                n_simulations=n_simulations, n_bootstrap=n_bootstrap,
                tail_fraction=tail_fraction, random_state=random_state,
                prompts=None if candidate_prompts is None else candidate_prompts.get(name),
                scorer_identity=(
                    None if candidate_identity is None
                    else candidate_identity.get(name)
                ),
                h0_case_hashes=h0_case_hashes,
                h1_case_hashes=h1_case_hashes,
            )
            successes = 0.0
            n_h1 = 0
            recalls: list[float] = []
            for route, artifact in evidence.manifest.routes.items():
                if artifact.h1_recall is None:
                    continue
                h1_arr = evidence.h1_scores.get(route)
                n = 0 if h1_arr is None else int(np.size(h1_arr))
                successes += artifact.h1_recall * n
                n_h1 += n
                recalls.append(artifact.h1_recall)
            if not recalls:
                raise ValidationError(
                    f"candidate {name!r} produced no H1 recall; check h1 coverage"
                )
            ci_low, ci_high = _wilson_ci(successes, n_h1)
        except (ValidationError, CalibrationError) as exc:
            failures.append(ScorerFailure(name=str(name), error=str(exc)))
            continue
        rankings.append(
            ScorerRanking(
                name=str(name),
                evidence=evidence,
                mean_h1_recall=float(np.mean(recalls)),
                micro_recall=float(successes / n_h1),
                recall_ci_low=ci_low,
                recall_ci_high=ci_high,
                worst_h1_recall=float(np.min(recalls)),
                n_advisories=sum(len(items) for items in evidence.advisories.values()),
            )
        )
    order = sorted(
        range(len(rankings)),
        key=lambda i: (-rankings[i].mean_h1_recall, rankings[i].n_advisories, i),
    )
    return ScorerComparison(
        rankings=[rankings[i] for i in order], failures=failures
    )


def compare_scorers(
    candidates: Mapping[str, ScoreFn | Mapping[str, ScoreFn]],
    h0_texts: Mapping[str, Sequence[str]],
    h1_texts: Mapping[str, Sequence[str]],
    *,
    prompts: Mapping[str, str | Mapping[str, str]] | None = None,
    scorer_identity: Mapping[str, Mapping[str, Mapping[str, str]]] | None = None,
    target_pfa: float | Mapping[str, float] | None = None,
    system_pfa: float | None = None,
    method: Any = "evt_montecarlo",
    n_simulations: int = 100_000,
    n_bootstrap: int = 300,
    tail_fraction: float = 0.15,
    random_state: int | np.random.Generator | None = 42,
) -> ScorerComparison:
    """Evaluate candidate scorers on the same data and rank them best-first.

    Every candidate is calibrated on the same H0/H1 texts targeting the same
    per-route PFA budget, so the ranking is driven by how well each scorer
    separates signal from benign traffic: candidates are ordered by macro
    H1 recall (higher is better), then by fewest calibration advisories.
    The realized false-alarm rate on fresh traffic is a property of each
    candidate's score distribution — validate it on held-out H0 data.

    Args:
        candidates: mapping of candidate name to either a :class:`ScoreFn`
            (single-route shortcut) or a mapping of route name to
            :class:`ScoreFn` (multi-route). Candidates may freely mix signal
            types — one can embed while another reads LLM logits.
        h0_texts: mapping of route name to benign / near-miss texts.
        h1_texts: mapping of route name to signal texts; required, because
            recall is the ranking metric.
        prompts: optional mapping of candidate name to the task description
            / prompt behind its scorer — either a single string (recorded on
            every route the candidate calibrates) or, for multi-route
            candidates, a mapping of route name to prompt. Recorded in each
            candidate's manifest so the audit trail shows which prompt
            produced which threshold. Candidates absent from the mapping
            record no prompt.
        scorer_identity: optional mapping of candidate name to a mapping of
            route name to identity entries (e.g. model, channel, dataset
            hash) — recorded in each candidate's manifest for deployment
            verification via
            :meth:`~cfar.manifest.CalibrationManifest.verify_identity`.
            Candidates absent from the mapping record no identity (a
            ``prompt_sha256`` is still added automatically for candidates
            with a prompt).
        target_pfa, system_pfa, method, n_simulations, n_bootstrap,
        tail_fraction, random_state: forwarded to
            :class:`~cfar.calibrator.MultiRouteCalibrator`.

    Returns:
        :class:`ScorerComparison` with :attr:`ScorerComparison.best` and a
        :meth:`~ScorerComparison.summary` table; each entry carries the full
        :class:`~cfar.calibrator.CalibrationEvidence` for auditing.

    Raises:
        ValidationError: missing H1 data, invalid datasets, or scorer outputs.
    """
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValidationError(
            "candidates must be a non-empty mapping of candidate name to scorer(s)"
        )
    h0, h1 = _validate_texts(h0_texts, h1_texts)
    if h1 is None or not any(route in h0 for route in h1):
        raise ValidationError(
            "compare_scorers requires h1_texts (signal samples) to rank "
            "candidates by H1 recall"
        )
    candidate_prompts = None
    if prompts is not None:
        if not isinstance(prompts, Mapping):
            raise ValidationError("prompts must be a mapping of candidate name to prompt")
        unknown = sorted(set(prompts) - set(candidates))
        if unknown:
            raise ValidationError(
                f"prompts contains unknown candidates: {unknown}"
            )
        candidate_prompts = {}
        for name, prompt in prompts.items():
            if isinstance(prompt, Mapping):
                unknown_routes = sorted(set(prompt) - set(h0))
                if unknown_routes:
                    raise ValidationError(
                        f"prompts for candidate {name!r} contain unknown "
                        f"routes: {unknown_routes}"
                    )
                for route, value in prompt.items():
                    if not isinstance(value, str) or not value.strip():
                        raise ValidationError(
                            f"prompt for candidate {name!r} route {route!r} "
                            "must be a non-empty string"
                        )
                candidate_prompts[name] = dict(prompt)
            else:
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValidationError(
                        f"prompt for candidate {name!r} must be a non-empty string"
                    )
                candidate_prompts[name] = {route: prompt for route in h0}
    candidate_identity = None
    if scorer_identity is not None:
        if not isinstance(scorer_identity, Mapping):
            raise ValidationError(
                "scorer_identity must be a mapping of candidate name to "
                "route identity entries"
            )
        unknown = sorted(set(scorer_identity) - set(candidates))
        if unknown:
            raise ValidationError(
                f"scorer_identity contains unknown candidates: {unknown}"
            )
        candidate_identity = {}
        for name, routes in scorer_identity.items():
            if not isinstance(routes, Mapping) or not routes:
                raise ValidationError(
                    f"scorer_identity for candidate {name!r} must be a "
                    "non-empty mapping of route name to identity entries"
                )
            unknown_routes = sorted(set(routes) - set(h0))
            if unknown_routes:
                raise ValidationError(
                    f"scorer_identity for candidate {name!r} contains "
                    f"unknown routes: {unknown_routes}"
                )
            for route, entries in routes.items():
                if not isinstance(entries, Mapping) or not entries:
                    raise ValidationError(
                        f"scorer_identity for candidate {name!r} route "
                        f"{route!r} must be a non-empty mapping"
                    )
                for key, value in entries.items():
                    if not isinstance(key, str) or not key.strip():
                        raise ValidationError(
                            f"scorer_identity for candidate {name!r} route "
                            f"{route!r} has an empty key"
                        )
                    if not isinstance(value, str) or not value.strip():
                        raise ValidationError(
                            f"scorer_identity for candidate {name!r} route "
                            f"{route!r} key {key!r} must be a non-empty string"
                        )
            candidate_identity[name] = {
                route: dict(entries) for route, entries in routes.items()
            }
    return _rank_candidates(
        candidates, h0, h1,
        target_pfa=target_pfa, system_pfa=system_pfa, method=method,
        n_simulations=n_simulations, n_bootstrap=n_bootstrap,
        tail_fraction=tail_fraction, random_state=random_state,
        candidate_prompts=candidate_prompts,
        candidate_identity=candidate_identity,
        h0_case_hashes={route: _case_hashes(texts) for route, texts in h0.items()},
        h1_case_hashes={route: _case_hashes(texts) for route, texts in h1.items()},
    )


def compare_scorers_on_dataset(
    candidates: Mapping[str, ScoreFn],
    records: str | Path | Sequence[Mapping[str, str] | DatasetRecord],
    *,
    route: str,
    signal_label: str,
    prompts: Mapping[str, str] | None = None,
    scorer_identity: Mapping[str, Mapping[str, str]] | None = None,
    target_pfa: float | Mapping[str, float] | None = None,
    system_pfa: float | None = None,
    method: Any = "evt_montecarlo",
    n_simulations: int = 100_000,
    n_bootstrap: int = 300,
    tail_fraction: float = 0.15,
    random_state: int | np.random.Generator | None = 42,
) -> ScorerComparison:
    """Evaluate candidate scorers on a labeled dataset and rank them best-first.

    The dataset is validated against the ``{"case", "label"}`` schema and
    partitioned by label (``signal_label`` → H1, everything else → H0).
    Every candidate — a bare :class:`ScoreFn` — is then calibrated on that
    same partition under the same false-alarm budget and ranked exactly as
    in :func:`compare_scorers`: by mean H1 recall, then fewest advisories.

    Args:
        candidates: mapping of candidate name to a bare :class:`ScoreFn`
            (datasets are single-route; use :func:`compare_scorers` with
            per-route scorer mappings for multi-route setups).
        records: a JSON file path or a sequence of raw records (mappings
            with ``case``/``label``) or :class:`DatasetRecord`s.
        route: name of the (single) route; keys the manifest thresholds.
        signal_label: label marking signal records; every other label is
            treated as benign H0 traffic.
        prompts: optional mapping of candidate name to the task description
            / prompt behind its scorer; recorded in each candidate's
            manifest so the audit trail shows which prompt produced which
            threshold. Candidates absent from the mapping record no prompt.
        scorer_identity: optional mapping of candidate name to identity
            entries (e.g. model, channel, dataset hash) for the single
            route — recorded in each candidate's manifest for deployment
            verification via
            :meth:`~cfar.manifest.CalibrationManifest.verify_identity`.
        target_pfa, system_pfa, method, n_simulations, n_bootstrap,
        tail_fraction, random_state: forwarded to
            :class:`~cfar.calibrator.MultiRouteCalibrator`.

    Returns:
        :class:`ScorerComparison` with :attr:`ScorerComparison.best` and a
        :meth:`~ScorerComparison.summary` table.

    Raises:
        ValidationError: malformed dataset, no benign or no signal records,
            non-callable candidates, or invalid budgets.
    """
    _check_name(route, "route")
    _check_name(signal_label, "signal_label")
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValidationError(
            "candidates must be a non-empty mapping of candidate name to ScoreFn"
        )
    for name, scorer in candidates.items():
        if not callable(scorer):
            raise ValidationError(
                f"candidate {name!r} must be a bare ScoreFn; datasets are "
                "single-route"
            )
    h0_cases, h1_cases = _resolve_dataset(records, signal_label)
    if not h1_cases:
        raise ValidationError(
            f"dataset contains no signal (label == {signal_label!r}) records; "
            "recall is the ranking metric"
        )
    if prompts is not None:
        if not isinstance(prompts, Mapping):
            raise ValidationError("prompts must be a mapping of candidate name to prompt")
        unknown = sorted(set(prompts) - set(candidates))
        if unknown:
            raise ValidationError(
                f"prompts contains unknown candidates: {unknown}"
            )
        for name, prompt in prompts.items():
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValidationError(
                    f"prompt for candidate {name!r} must be a non-empty string"
                )
    candidate_identity = None
    if scorer_identity is not None:
        if not isinstance(scorer_identity, Mapping):
            raise ValidationError(
                "scorer_identity must be a mapping of candidate name to "
                "identity entries"
            )
        unknown = sorted(set(scorer_identity) - set(candidates))
        if unknown:
            raise ValidationError(
                f"scorer_identity contains unknown candidates: {unknown}"
            )
        for name, entries in scorer_identity.items():
            if not isinstance(entries, Mapping) or not entries:
                raise ValidationError(
                    f"scorer_identity for candidate {name!r} must be a "
                    "non-empty mapping of identity key to value"
                )
            for key, value in entries.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValidationError(
                        f"scorer_identity for candidate {name!r} has an empty key"
                    )
                if not isinstance(value, str) or not value.strip():
                    raise ValidationError(
                        f"scorer_identity for candidate {name!r} key {key!r} "
                        "must be a non-empty string"
                    )
        candidate_identity = {
            name: {route: dict(entries)}
            for name, entries in scorer_identity.items()
        }
    wrapped = {name: {route: scorer} for name, scorer in candidates.items()}
    candidate_prompts = (
        None if prompts is None
        else {name: {route: prompt} for name, prompt in prompts.items()}
    )
    return _rank_candidates(
        wrapped, {route: h0_cases}, {route: h1_cases},
        target_pfa=target_pfa, system_pfa=system_pfa, method=method,
        n_simulations=n_simulations, n_bootstrap=n_bootstrap,
        tail_fraction=tail_fraction, random_state=random_state,
        candidate_prompts=candidate_prompts,
        candidate_identity=candidate_identity,
        h0_case_hashes={route: _case_hashes(h0_cases)},
        h1_case_hashes={route: _case_hashes(h1_cases)},
    )
