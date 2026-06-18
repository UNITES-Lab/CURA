"""
Split Conformal Prediction for CURA.

Provides distribution-free coverage guarantees for multi-class medical QA.
The prediction set is guaranteed to contain the true answer with probability
>= 1 - alpha under the exchangeability assumption.

Method:
1. Split data into calibration and test sets via seeded random permutation.
2. Calibrate: compute nonconformity scores s_i = 1 - p(y_i) on cal set,
   then q_hat = quantile at ceil((n+1)(1-alpha))/n level.
3. Predict: for each test sample, include all labels with 1-p(label) <= q_hat.

References:
- Vovk, Gammerman & Shafer, "Algorithmic Learning in a Random World", 2005
- Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction...", 2023
- Romano, Sesia & Candes, "Classification with Valid Adaptive Coverage", NeurIPS 2020
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


def _coverage_ci(k: int, n: int, ci_alpha: float = 0.05) -> tuple[float, float]:
    """Coverage confidence interval. Uses Clopper-Pearson (exact) if scipy available, else Wilson."""
    try:
        from scipy.stats import beta as beta_dist
        lo = float(beta_dist.ppf(ci_alpha / 2, k, n - k + 1)) if k > 0 else 0.0
        hi = float(beta_dist.ppf(1 - ci_alpha / 2, k + 1, n - k)) if k < n else 1.0
        return (lo, hi)
    except ImportError:
        # Wilson score interval (good approximation)
        if n == 0:
            return (0.0, 1.0)
        z = 1.96  # 95% CI
        p_hat = k / n
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        margin = z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
        return (max(0.0, center - margin), min(1.0, center + margin))


@dataclass
class ConformalCalibration:
    """Result of conformal calibration on the calibration split."""
    alpha: float
    q_hat: float
    n_calibration: int
    empirical_coverage_cal: float
    avg_set_size_cal: float
    seed: int


@dataclass
class ConformalTestResult:
    """Result of conformal evaluation on the test split."""
    alpha: float
    q_hat: float
    n_test: int
    empirical_coverage: float
    avg_set_size: float
    set_size_distribution: dict[int, int]  # {size: count}
    coverage_ci_95: tuple[float, float] = (0.0, 1.0)


def calibrate_conformal(
    posterior_probs: list[dict[str, float]],
    ground_truths: list[str],
    alpha: float = 0.10,
) -> ConformalCalibration:
    """
    Calibrate conformal prediction threshold q_hat.

    Computes nonconformity scores s_i = 1 - p_i(y_i) for each calibration
    sample, then sets q_hat as the ceil((n+1)(1-alpha))/n quantile.

    Args:
        posterior_probs: List of posterior probability dicts for calibration set.
        ground_truths: Ground truth labels for calibration set.
        alpha: Desired miscoverage rate (e.g., 0.10 for 90% coverage).

    Returns:
        ConformalCalibration with q_hat and diagnostics.
    """
    n = len(posterior_probs)
    if n == 0:
        return ConformalCalibration(
            alpha=alpha,
            q_hat=1.0,
            n_calibration=0,
            empirical_coverage_cal=0.0,
            avg_set_size_cal=0.0,
            seed=0,
        )

    # Compute nonconformity scores: s_i = 1 - p_i(y_i)
    scores = []
    for probs, gt in zip(posterior_probs, ground_truths):
        p_gt = probs.get(gt, 0.0)
        scores.append(1.0 - p_gt)

    scores_arr = np.array(scores)

    # Compute q_hat: quantile at level ceil((n+1)*(1-alpha)) / n
    # This ensures finite-sample coverage guarantee
    quantile_level = math.ceil((n + 1) * (1.0 - alpha)) / n
    quantile_level = min(quantile_level, 1.0)  # Clamp to [0, 1]

    # Use numpy quantile with method='higher' for conservative coverage
    q_hat = float(np.quantile(scores_arr, quantile_level, method='higher'))

    # Compute empirical coverage and avg set size on calibration set
    coverages = []
    set_sizes = []
    for probs, gt in zip(posterior_probs, ground_truths):
        pred_set = predict_conformal(probs, q_hat, ground_truth=gt)
        coverages.append(1.0 if pred_set["contains_gt"] else 0.0)
        set_sizes.append(pred_set["set_size"])

    empirical_coverage_cal = float(np.mean(coverages)) if coverages else 0.0
    avg_set_size_cal = float(np.mean(set_sizes)) if set_sizes else 0.0

    return ConformalCalibration(
        alpha=alpha,
        q_hat=q_hat,
        n_calibration=n,
        empirical_coverage_cal=empirical_coverage_cal,
        avg_set_size_cal=avg_set_size_cal,
        seed=0,  # Will be set by run_conformal_evaluation
    )


def predict_conformal(
    posterior_probs: dict[str, float],
    q_hat: float,
    ground_truth: str | None = None,
) -> dict:
    """
    Produce a conformal prediction set for a single sample.

    Includes all labels whose nonconformity score <= q_hat, i.e.,
    all labels with 1 - p(label) <= q_hat, equivalently p(label) >= 1 - q_hat.

    Args:
        posterior_probs: Dict mapping labels to posterior probabilities.
        q_hat: Calibrated nonconformity threshold.
        ground_truth: Optional ground truth for coverage evaluation.

    Returns:
        Dict with:
            - prediction_set: list of labels in the prediction set
            - set_size: size of the prediction set
            - contains_gt: whether ground truth is in the set (None if gt not provided)
            - argmax: the highest-probability label
    """
    # Include label if its nonconformity score <= q_hat
    # i.e., 1 - p(label) <= q_hat => p(label) >= 1 - q_hat
    p_threshold = 1.0 - q_hat

    prediction_set = []
    for label, prob in posterior_probs.items():
        if prob >= p_threshold:
            prediction_set.append(label)

    # Sort by probability descending for readability
    prediction_set.sort(key=lambda l: -posterior_probs.get(l, 0.0))

    # Argmax prediction
    argmax = max(posterior_probs, key=posterior_probs.get) if posterior_probs else ""

    # Fallback: empty prediction sets always include the argmax label
    if len(prediction_set) == 0 and argmax:
        prediction_set = [argmax]

    # Check if ground truth is covered
    contains_gt = None
    if ground_truth is not None:
        contains_gt = ground_truth in prediction_set

    return {
        "prediction_set": prediction_set,
        "set_size": len(prediction_set),
        "contains_gt": contains_gt,
        "argmax": argmax,
    }


def run_conformal_evaluation(
    posterior_probs: list[dict[str, float]],
    ground_truths: list[str],
    predictions: list[str],
    alphas: list[float] | None = None,
    cal_fraction: float = 0.5,
    min_cal: int = 200,
    seed: int = 42,
) -> dict:
    """
    Full split conformal prediction pipeline.

    1. Randomly split data into calibration and test sets using a seeded
       permutation (NOT first-half/second-half).
    2. Calibrate q_hat on the calibration set for each alpha.
    3. Evaluate prediction sets on the test set.

    Args:
        posterior_probs: List of posterior probability dicts for all samples.
        ground_truths: Ground truth labels for all samples.
        predictions: Argmax predictions for all samples.
        alphas: List of miscoverage rates to evaluate. Defaults to [0.05, 0.10, 0.20].
        cal_fraction: Fraction of data used for calibration (default 0.5).
        seed: Random seed for the permutation split.

    Returns:
        Dict with:
            - seed: random seed used
            - n_total: total number of samples
            - n_cal: number of calibration samples
            - n_test: number of test samples
            - per_alpha: dict mapping alpha -> {calibration: ..., test: ..., details: ...}
    """
    if alphas is None:
        alphas = [0.05, 0.10, 0.20]

    n_total = len(posterior_probs)
    if n_total == 0:
        return {
            "seed": seed,
            "n_total": 0,
            "n_cal": 0,
            "n_test": 0,
            "per_alpha": {},
        }

    # Seeded random permutation split
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_total)

    n_cal = max(int(math.ceil(n_total * cal_fraction)), min(min_cal, n_total))
    # Ensure at least 1 sample remains for the test set
    n_cal = min(n_cal, n_total - 1)
    cal_indices = indices[:n_cal]
    test_indices = indices[n_cal:]

    # Extract calibration and test sets
    cal_probs = [posterior_probs[i] for i in cal_indices]
    cal_truths = [ground_truths[i] for i in cal_indices]

    test_probs = [posterior_probs[i] for i in test_indices]
    test_truths = [ground_truths[i] for i in test_indices]
    test_preds = [predictions[i] for i in test_indices]

    per_alpha = {}

    for alpha in alphas:
        # Calibrate on calibration set
        cal_result = calibrate_conformal(cal_probs, cal_truths, alpha=alpha)
        cal_result.seed = seed
        q_hat = cal_result.q_hat

        # Evaluate on test set
        coverages = []
        set_sizes = []
        set_size_counts = {}
        test_details = []

        for probs, gt, pred in zip(test_probs, test_truths, test_preds):
            result = predict_conformal(probs, q_hat, ground_truth=gt)
            coverages.append(1.0 if result["contains_gt"] else 0.0)
            sz = result["set_size"]
            set_sizes.append(sz)
            set_size_counts[sz] = set_size_counts.get(sz, 0) + 1
            test_details.append({
                "ground_truth": gt,
                "argmax": result["argmax"],
                "prediction_set": result["prediction_set"],
                "set_size": sz,
                "contains_gt": result["contains_gt"],
            })

        n_test = len(test_probs)
        empirical_coverage = float(np.mean(coverages)) if coverages else 0.0
        avg_set_size = float(np.mean(set_sizes)) if set_sizes else 0.0

        n_covered = int(sum(coverages))
        coverage_ci_lo, coverage_ci_hi = _coverage_ci(n_covered, n_test)

        test_result = ConformalTestResult(
            alpha=alpha,
            q_hat=q_hat,
            n_test=n_test,
            empirical_coverage=empirical_coverage,
            avg_set_size=avg_set_size,
            set_size_distribution=set_size_counts,
            coverage_ci_95=(round(coverage_ci_lo, 4), round(coverage_ci_hi, 4)),
        )

        per_alpha[alpha] = {
            "calibration": {
                "alpha": cal_result.alpha,
                "q_hat": cal_result.q_hat,
                "n_calibration": cal_result.n_calibration,
                "empirical_coverage_cal": cal_result.empirical_coverage_cal,
                "avg_set_size_cal": cal_result.avg_set_size_cal,
                "seed": cal_result.seed,
            },
            "test": {
                "alpha": test_result.alpha,
                "q_hat": test_result.q_hat,
                "n_test": test_result.n_test,
                "empirical_coverage": test_result.empirical_coverage,
                "avg_set_size": test_result.avg_set_size,
                "set_size_distribution": test_result.set_size_distribution,
                "coverage_ci_95": [round(coverage_ci_lo, 4), round(coverage_ci_hi, 4)],
            },
            "details": test_details,
        }

    return {
        "seed": seed,
        "n_total": n_total,
        "n_cal": len(cal_indices),
        "n_test": len(test_indices),
        "per_alpha": per_alpha,
    }
