"""Runtime drift monitoring against a stored calibration baseline.

The monitor compares a live benign sample against the baseline stored at
calibration time. Two baseline kinds exist:

* ``"sample"`` — the raw H0 score sample (manifests from cfar 0.4.0): the
  two-sample Kolmogorov-Smirnov test is valid and ``drift_detected`` is a
  boolean.
* ``"fingerprint"`` — the 101-point percentile fingerprint (legacy
  manifests): distances are reported, but the fingerprint is a set of
  ordered summary statistics, not an i.i.d. sample, so no validated null
  distribution exists — ``ks_pvalue`` and ``drift_detected`` are ``None``
  and no alarm is raised. Recalibrate to obtain a sample-backed baseline.

Two operational caveats, by design:

* ``alpha`` applies **per individual check**. Repeated checks (e.g. hourly)
  inflate the cumulative false-alarm rate; budget accordingly or use an
  alpha-spending scheme.
* ``live_h0_scores`` must be known-benign traffic. Obtain labels via
  verified samples, periodic human review, or gate-rejected traffic (note
  the selection bias) — unlabeled production traffic cannot be passed as-is.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from cfar.exceptions import ValidationError
from cfar.manifest import CalibrationManifest

__all__ = ["DriftReport", "DriftMonitor"]

_MIN_LIVE_SAMPLES = 20


@dataclass(frozen=True)
class DriftReport:
    """Result of comparing a live H0 sample against the calibrated baseline."""

    route: str
    ks_statistic: float
    ks_pvalue: float | None
    """Two-sample KS p-value for ``"sample"`` baselines; ``None`` for legacy
    fingerprint baselines — the null distribution does not hold for ordered
    quantiles, so no (mis)usable p-value is reported. Distances only."""
    wasserstein_distance: float
    baseline_median: float
    live_median: float
    drift_detected: bool | None
    """Boolean for ``"sample"`` baselines; ``None`` when the baseline is a
    legacy fingerprint (no validated null distribution — distances only)."""
    baseline_kind: str
    """``"sample"`` (raw baseline, valid KS) or ``"fingerprint"`` (legacy
    101-point summary; distances only, no p-value, no alarm)."""


class DriftMonitor:
    """Two-sample drift monitor over the manifest's stored H0 baseline.

    With a raw baseline sample (cfar >= 0.4.0 manifests) the two-sample KS
    test is exact under the null; with legacy fingerprint-only manifests the
    KS statistic and Wasserstein distance are reported as distances, but
    ``drift_detected`` is ``None`` — the p-value's null distribution does
    not hold for ordered quantiles, so no alarm is raised.
    """

    def __init__(self, manifest: CalibrationManifest, alpha: float = 0.01) -> None:
        try:
            level = float(alpha)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"alpha must be a float: {exc}") from exc
        if not 0.0 < level < 1.0:
            raise ValidationError(f"alpha must satisfy 0 < a < 1, got {alpha}")
        self._manifest = manifest
        self._alpha = level
        self._baselines: dict[str, np.ndarray] = {
            route: np.asarray(artifact.h0_sample, dtype=np.float64)
            for route, artifact in manifest.routes.items()
            if artifact.h0_sample is not None
        }
        self._fingerprints: dict[str, np.ndarray] = {
            route: np.asarray(artifact.h0_quantiles, dtype=np.float64)
            for route, artifact in manifest.routes.items()
            if artifact.h0_sample is None
        }

    @property
    def alpha(self) -> float:
        return self._alpha

    @classmethod
    def from_manifest(cls, path: str | Path, alpha: float = 0.01) -> "DriftMonitor":
        """Build a monitor directly from a manifest JSON file."""
        return cls(CalibrationManifest.load(path), alpha=alpha)

    def check(self, route: str, live_h0_scores: ArrayLike) -> DriftReport:
        """Compare a live benign sample against the stored baseline.

        Args:
            route: calibrated route name.
            live_h0_scores: fresh 1-D sample of *known-benign* scores
                (n >= 20) in ``[0, 1]`` — see the module docstring for how
                to obtain benign labels in production.

        Returns:
            Frozen :class:`DriftReport` with KS and Wasserstein statistics.
            ``drift_detected`` is ``None`` for legacy fingerprint baselines.

        Raises:
            ValidationError: unknown route or invalid live sample.
        """
        if route not in self._baselines and route not in self._fingerprints:
            raise ValidationError(
                f"unknown route {route!r}; calibrated routes: "
                f"{sorted(set(self._baselines) | set(self._fingerprints))}"
            )
        try:
            live = np.array(live_h0_scores, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"live scores must be numeric: {exc}") from exc
        if live.ndim != 1:
            raise ValidationError(f"live scores must be 1-D, got {live.ndim}-D")
        if live.size < _MIN_LIVE_SAMPLES:
            raise ValidationError(
                f"drift checks need at least {_MIN_LIVE_SAMPLES} live scores, "
                f"got {live.size}"
            )
        if not np.isfinite(live).all():
            raise ValidationError("live scores must be finite (no NaN or +/- Inf)")
        if live.min() < 0.0 or live.max() > 1.0:
            raise ValidationError("live scores must lie within [0.0, 1.0]")
        if route in self._baselines:
            baseline = self._baselines[route]
            kind = "sample"
        else:
            baseline = self._fingerprints[route]
            kind = "fingerprint"
        ks = stats.ks_2samp(baseline, live)
        wasserstein = stats.wasserstein_distance(baseline, live)
        return DriftReport(
            route=route,
            ks_statistic=float(ks.statistic),
            # A fingerprint is a deterministic 101-point quantile summary,
            # not a random sample: the KS null distribution does not hold,
            # so the p-value would be pseudo-statistics. Distances only.
            ks_pvalue=float(ks.pvalue) if kind == "sample" else None,
            wasserstein_distance=float(wasserstein),
            baseline_median=float(np.median(baseline)),
            live_median=float(np.median(live)),
            drift_detected=(
                bool(ks.pvalue < self._alpha) if kind == "sample" else None
            ),
            baseline_kind=kind,
        )
