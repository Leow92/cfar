"""cfar — Constant False Alarm Rate calibration and gating for AI systems."""

from __future__ import annotations

# NOTE: __version__ must be defined before the submodule imports below;
# cfar.calibrator reads it at import time.
__version__ = "0.7.0"

from cfar.adapters import from_cosine, from_logits, from_logprobs
from cfar.calibrator import CalibrationEvidence, MultiRouteCalibrator, ThresholdCalibrator
from cfar.dataset import DatasetRecord, load_dataset, validate_dataset
from cfar.decision import DecisionReport, RouteDecision, summarize_decisions
from cfar.exceptions import CFARError, CalibrationError, ValidationError
from cfar.fixedrule import (
    FixedRuleReport,
    PairedFixedRules,
    paired_fixed_rules,
    validate_fixed_rule,
)
from cfar.estimators import EstimationMethod, EstimationResult, estimate_threshold
from cfar.harness import (
    PairedRecallTest,
    ScoreFn,
    ScorerComparison,
    ScorerFailure,
    ScorerRanking,
    calibrate_from_dataset,
    calibrate_from_texts,
    compare_scorers,
    compare_scorers_on_dataset,
    paired_recall_test,
)
from cfar.manifest import (
    CalibrationManifest,
    GateReport,
    ManifestDiff,
    RouteArtifact,
    RouteDiff,
    RuntimeGate,
    compare_manifests,
)
from cfar.monitor import DriftMonitor, DriftReport
from cfar.predicate import exceeds
from cfar.validation import (
    PfaPlan,
    PowerPlan,
    PowerRow,
    plan_power,
    RouteValidation,
    SystemValidation,
    ValidationReport,
    plan_pfa,
    validate_from_dataset,
    validate_from_texts,
    validate_pfa,
    validate_system_from_texts,
    validate_system_pfa,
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
    "ManifestDiff",
    "RouteDiff",
    "compare_manifests",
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
    "PairedRecallTest",
    "paired_recall_test",
    "DecisionReport",
    "RouteDecision",
    "summarize_decisions",
    "DriftReport",
    "exceeds",
    "FixedRuleReport",
    "PairedFixedRules",
    "validate_fixed_rule",
    "paired_fixed_rules",
    "PowerPlan",
    "PowerRow",
    "plan_power",
    "RouteValidation",
    "ValidationReport",
    "SystemValidation",
    "PfaPlan",
    "validate_pfa",
    "validate_from_texts",
    "validate_from_dataset",
    "validate_system_pfa",
    "validate_system_from_texts",
    "plan_pfa",
    "__version__",
]
