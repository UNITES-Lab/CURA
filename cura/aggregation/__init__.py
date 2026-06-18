"""
Aggregation Module for CURA Clinical AI.

Provides methods for aggregating multiple expert opinions into
a single clinical recommendation using Bayesian inference,
calibration metrics for evaluating prediction quality,
selective prediction (Chow-style reject option),
and split conformal prediction with coverage guarantees.
"""

from .bayesian import (
    ExpertOpinion,
    BayesianResult,
    ConfidenceExtractor,
    BayesianAggregator,
    aggregate_expert_opinions,
    BAYESIAN_AGGREGATION_ENABLED,
    BAYESIAN_DEFAULT_CONFIDENCE,
    BAYESIAN_PRIOR_TYPE,
)

from .calibration import (
    CalibrationResult,
    compute_ece,
    compute_ece_from_posteriors,
    compute_calibration_metrics,
    generate_reliability_diagram_data,
    ECE_NUM_BINS,
)

from .selective import (
    SelectiveResult,
    risk_coverage_curve,
    compute_selective_metrics,
    paired_bootstrap_ci,
    bootstrap_accuracy_ci,
)

from .conformal import (
    ConformalCalibration,
    ConformalTestResult,
    calibrate_conformal,
    predict_conformal,
    run_conformal_evaluation,
)

__all__ = [
    # Bayesian aggregation
    "ExpertOpinion",
    "BayesianResult",
    "ConfidenceExtractor",
    "BayesianAggregator",
    "aggregate_expert_opinions",
    "BAYESIAN_AGGREGATION_ENABLED",
    "BAYESIAN_DEFAULT_CONFIDENCE",
    "BAYESIAN_PRIOR_TYPE",
    # Calibration metrics
    "CalibrationResult",
    "compute_ece",
    "compute_ece_from_posteriors",
    "compute_calibration_metrics",
    "generate_reliability_diagram_data",
    "ECE_NUM_BINS",
    # Selective prediction
    "SelectiveResult",
    "risk_coverage_curve",
    "compute_selective_metrics",
    "paired_bootstrap_ci",
    "bootstrap_accuracy_ci",
    # Conformal prediction
    "ConformalCalibration",
    "ConformalTestResult",
    "calibrate_conformal",
    "predict_conformal",
    "run_conformal_evaluation",
]
