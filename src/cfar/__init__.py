"""cfar — Constant False Alarm Rate calibration and gating for AI systems."""

from __future__ import annotations

# NOTE: __version__ must be defined before the submodule imports below;
# cfar.calibrator reads it at import time.
__version__ = "0.5.0"

from cfar.adapters import from_cosine, from_logits, from_logprobs
from cfar.calibrator import CalibrationEvidence, MultiRouteCalibrator, ThresholdCalibrator
from cfar.dataset import DatasetRecord, load_dataset, validate_dataset
from cfar.exceptions import CFARError, CalibrationError, ValidationError
from cfar.estimators import EstimationMethod, EstimationResult, estimate_threshold
from cfar.harness import (
    ScoreFn,
    ScorerComparison,
    ScorerFailure,
    ScorerRanking,
    calibrate_from_dataset,
    calibrate_from_texts,
    compare_scorers,
    compare_scorers_on_dataset,
)
from cfar.manifest import CalibrationManifest, GateReport, RouteArtifact, RuntimeGate
from cfar.monitor import DriftMonitor, DriftReport
from cfar.validation import (
    RouteValidation,
    ValidationReport,
    validate_from_dataset,
    validate_from_texts,
    validate_pfa,
)

__all__ = [
    "CFARError",
    "CalibrationError",
    "ValidationError",
    "from_logits",
    "from_cosine",
    "from_logprobs",
    "EstimationMethod",
    "EstimationResult",
    "estimate_threshold",
    "RouteArtifact",
    "CalibrationManifest",
    "GateReport",
    "RuntimeGate",
    "CalibrationEvidence",
    "ThresholdCalibrator",
    "MultiRouteCalibrator",
    "DriftMonitor",
    "DatasetRecord",
    "validate_dataset",
    "load_dataset",
    "ScoreFn",
    "calibrate_from_texts",
    "calibrate_from_dataset",
    "compare_scorers",
    "compare_scorers_on_dataset",
    "ScorerRanking",
    "ScorerComparison",
    "ScorerFailure",
    "DriftReport",
    "RouteValidation",
    "ValidationReport",
    "validate_pfa",
    "validate_from_texts",
    "validate_from_dataset",
    "__version__",
]
