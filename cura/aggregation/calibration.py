"""
Calibration Metrics for Bayesian Belief Aggregation.

This module provides Expected Calibration Error (ECE) and reliability
diagram data for evaluating the calibration of multi-expert predictions.

Key metrics:
- ECE: Expected Calibration Error (lower is better)
- MCE: Maximum Calibration Error
- Brier Score: Proper scoring rule for probabilistic predictions

References:
- Guo et al., "On Calibration of Modern Neural Networks", ICML 2017
- Naeini et al., "Obtaining Well Calibrated Probabilities Using Bayesian Binning", AAAI 2015
"""

import os
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# Number of bins for ECE calculation
ECE_NUM_BINS: int = int(os.getenv("ECE_NUM_BINS", "10"))


@dataclass
class CalibrationResult:
    """Results from calibration analysis."""
    # Main metrics
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    brier_score: float  # Brier score (proper scoring rule)

    # Per-bin data for reliability diagram
    bin_accuracies: list[float] = field(default_factory=list)
    bin_confidences: list[float] = field(default_factory=list)
    bin_counts: list[int] = field(default_factory=list)
    bin_edges: list[float] = field(default_factory=list)

    # Sample counts
    n_samples: int = 0
    n_bins: int = ECE_NUM_BINS


def compute_ece(
    confidences: list[float],
    predictions: list[str],
    ground_truths: list[str],
    n_bins: int = ECE_NUM_BINS,
) -> CalibrationResult:
    """
    Compute Expected Calibration Error (ECE) and related metrics.

    ECE = Σ (|B_m| / n) * |acc(B_m) - conf(B_m)|

    Args:
        confidences: List of confidence scores for each prediction (0-1)
        predictions: List of predicted answers
        ground_truths: List of correct answers
        n_bins: Number of bins for binning confidences

    Returns:
        CalibrationResult with ECE, MCE, Brier score, and per-bin data
    """
    if len(confidences) == 0:
        return CalibrationResult(
            ece=0.0,
            mce=0.0,
            brier_score=0.0,
            n_samples=0,
            n_bins=n_bins,
        )

    # Convert to numpy arrays
    confs = np.array(confidences)
    preds = np.array(predictions)
    truths = np.array(ground_truths)
    n_samples = len(confs)

    # Compute correctness (1 if correct, 0 if incorrect)
    correct = (preds == truths).astype(float)

    # Create bins
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(confs, bin_edges[1:-1])  # 0 to n_bins-1

    # Compute per-bin statistics
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    ece = 0.0
    mce = 0.0

    for bin_idx in range(n_bins):
        mask = bin_indices == bin_idx
        bin_count = mask.sum()
        bin_counts.append(int(bin_count))

        if bin_count > 0:
            bin_acc = correct[mask].mean()
            bin_conf = confs[mask].mean()
            bin_accuracies.append(float(bin_acc))
            bin_confidences.append(float(bin_conf))

            # ECE contribution
            calibration_gap = abs(bin_acc - bin_conf)
            ece += (bin_count / n_samples) * calibration_gap
            mce = max(mce, calibration_gap)
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append(0.0)

    # Compute Brier score: mean((confidence - correct)^2)
    # For multi-class, we use the confidence in the predicted class
    brier_score = float(np.mean((confs - correct) ** 2))

    return CalibrationResult(
        ece=float(ece),
        mce=float(mce),
        brier_score=brier_score,
        bin_accuracies=bin_accuracies,
        bin_confidences=bin_confidences,
        bin_counts=bin_counts,
        bin_edges=bin_edges.tolist(),
        n_samples=n_samples,
        n_bins=n_bins,
    )


def compute_ece_from_posteriors(
    posterior_probs: list[dict[str, float]],
    predictions: list[str],
    ground_truths: list[str],
    n_bins: int = ECE_NUM_BINS,
) -> CalibrationResult:
    """
    Compute ECE using full posterior probabilities.

    This version uses the probability assigned to the predicted class
    as the confidence, which is the standard approach for multi-class.

    Args:
        posterior_probs: List of dicts mapping choice -> probability
        predictions: List of predicted answers
        ground_truths: List of correct answers
        n_bins: Number of bins

    Returns:
        CalibrationResult
    """
    # Extract confidence as P(predicted_class)
    confidences = []
    for post, pred in zip(posterior_probs, predictions):
        if post and pred in post:
            confidences.append(post[pred])
        else:
            # If no posterior available, use default confidence
            confidences.append(0.5)

    return compute_ece(confidences, predictions, ground_truths, n_bins)


def generate_reliability_diagram_data(
    calibration_result: CalibrationResult,
) -> dict:
    """
    Generate data for plotting a reliability diagram.

    A reliability diagram plots bin accuracy (y-axis) vs bin confidence (x-axis).
    A perfectly calibrated model lies on the diagonal y=x.

    Args:
        calibration_result: Result from compute_ece()

    Returns:
        Dict with data for plotting:
        - bin_midpoints: x-coordinates (confidence)
        - bin_accuracies: y-coordinates (accuracy)
        - bin_counts: bar widths or marker sizes
        - diagonal: reference line coordinates
        - gap_areas: areas showing calibration gap
    """
    n_bins = calibration_result.n_bins
    bin_width = 1.0 / n_bins

    # Bin midpoints for x-axis
    bin_midpoints = [calibration_result.bin_edges[i] + bin_width / 2
                     for i in range(n_bins)]

    # Gap areas for visualization
    gap_areas = []
    for i in range(n_bins):
        if calibration_result.bin_counts[i] > 0:
            gap_areas.append({
                "x": bin_midpoints[i],
                "confidence": calibration_result.bin_confidences[i],
                "accuracy": calibration_result.bin_accuracies[i],
                "gap": abs(calibration_result.bin_accuracies[i] -
                          calibration_result.bin_confidences[i]),
                "count": calibration_result.bin_counts[i],
            })

    return {
        "bin_midpoints": bin_midpoints,
        "bin_accuracies": calibration_result.bin_accuracies,
        "bin_confidences": calibration_result.bin_confidences,
        "bin_counts": calibration_result.bin_counts,
        "bin_edges": calibration_result.bin_edges,
        "diagonal": {"x": [0, 1], "y": [0, 1]},
        "gap_areas": gap_areas,
        "ece": calibration_result.ece,
        "mce": calibration_result.mce,
        "n_samples": calibration_result.n_samples,
    }


# Convenience function
def compute_calibration_metrics(
    results: list[dict],
    confidence_key: str = "confidence",
    prediction_key: str = "prediction",
    ground_truth_key: str = "ground_truth",
) -> CalibrationResult:
    """
    Compute calibration metrics from a list of result dicts.

    Args:
        results: List of dicts with confidence, prediction, ground_truth
        confidence_key: Key for confidence value
        prediction_key: Key for prediction value
        ground_truth_key: Key for ground truth value

    Returns:
        CalibrationResult
    """
    confidences = []
    predictions = []
    ground_truths = []

    for r in results:
        # Get confidence, defaulting to 0.5 if not available
        conf = r.get(confidence_key, 0.5)
        if conf is None or conf == 0:
            conf = 0.5
        confidences.append(conf)
        predictions.append(r.get(prediction_key, ""))
        ground_truths.append(r.get(ground_truth_key, ""))

    return compute_ece(confidences, predictions, ground_truths)
