"""
Selective Prediction (Chow-style Reject Option).

Implements selective prediction where the system can abstain from answering
when its confidence is below a threshold. This trades coverage for accuracy:
by refusing to answer uncertain predictions, we improve accuracy on the
remaining (answered) subset.

Key metrics:
- Coverage: fraction of samples the system answers
- Selective accuracy: accuracy on the answered subset
- Selective risk: 1 - selective_accuracy
- AUROC: how well confidence discriminates correct vs incorrect
- Risk-coverage AUC: area under the risk-coverage curve (lower = better)

References:
- Chow, "On optimum recognition error and reject tradeoff", IEEE TIT 1970
- Geifman & El-Yaniv, "Selective Classification for Deep Neural Networks", NeurIPS 2017
- El-Yaniv & Wiener, "On the Foundations of Noise-free Selective Classification", JMLR 2010
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional

from .calibration import compute_ece


@dataclass
class SelectiveResult:
    """Results from selective prediction analysis."""
    threshold: float
    n_total: int
    n_answered: int
    n_abstained: int
    coverage: float            # n_answered / n_total
    selective_accuracy: float  # accuracy on answered subset
    selective_risk: float      # 1 - selective_accuracy
    auroc: float               # AUROC of confidence as correctness predictor
    risk_coverage_auc: float   # area under risk-coverage curve (lower=better)
    ece_answered: float        # ECE on answered subset
    brier_answered: float      # Brier score on answered subset


def risk_coverage_curve(
    confidences: list[float],
    predictions: list[str],
    ground_truths: list[str],
    score: str = "pmax",
    n_thresholds: int = 200,
) -> list[dict]:
    """
    Compute the risk-coverage curve.

    risk = 1 - accuracy on answered subset (0-1 loss).

    Samples are sorted by confidence descending (most confident answered first).
    As the confidence threshold decreases, more samples are included (coverage
    increases) and the risk typically rises because less-confident predictions
    tend to be less accurate.

    For each threshold, computes the selective risk (1 - accuracy) on the
    subset of samples whose selection score exceeds the threshold.

    Args:
        confidences: Confidence scores (max posterior probability) per sample.
        predictions: Predicted answer strings.
        ground_truths: Ground truth answer strings.
        score: Selection score type:
            - "pmax": use confidence directly (higher = more confident)
            - "entropy": use negative entropy (higher = more confident)
            - "margin": use confidence directly (same as pmax for argmax)
        n_thresholds: Number of threshold points to evaluate.

    Returns:
        List of dicts with keys: threshold, coverage, selective_accuracy,
        selective_risk. Sorted by coverage ascending.
    """
    if len(confidences) == 0:
        return []

    confs = np.array(confidences, dtype=float)
    preds = np.array(predictions)
    truths = np.array(ground_truths)
    correct = (preds == truths).astype(float)

    # Compute selection scores (higher = more confident = keep)
    if score == "pmax" or score == "margin":
        scores = confs.copy()
    elif score == "entropy":
        # Negative entropy: higher means less entropy = more confident
        # We only have pmax here, so approximate: -(-p*log(p) - (1-p)*log(1-p))
        # For proper entropy we'd need full posteriors. Use pmax as proxy.
        scores = confs.copy()
    else:
        raise ValueError(f"Unknown score type: {score}")

    # Generate thresholds spanning the range of scores
    s_min = float(scores.min())
    s_max = float(scores.max())
    # Add a small epsilon so we include all samples at the low end
    thresholds = np.linspace(s_min - 1e-9, s_max + 1e-9, n_thresholds)

    curve = []
    n_total = len(scores)

    for t in thresholds:
        mask = scores >= t
        n_answered = int(mask.sum())
        if n_answered == 0:
            continue

        coverage = n_answered / n_total
        sel_acc = float(correct[mask].mean())
        sel_risk = 1.0 - sel_acc

        curve.append({
            "threshold": float(t),
            "coverage": coverage,
            "selective_accuracy": sel_acc,
            "selective_risk": sel_risk,
        })

    # Remove duplicate coverage values (keep first = lowest threshold)
    seen_coverages = set()
    deduped = []
    for point in curve:
        cov_key = round(point["coverage"], 10)
        if cov_key not in seen_coverages:
            seen_coverages.add(cov_key)
            deduped.append(point)

    # Sort by coverage ascending
    deduped.sort(key=lambda x: x["coverage"])

    return deduped


def compute_selective_metrics(
    confidences: list[float],
    predictions: list[str],
    ground_truths: list[str],
    threshold: float = 0.5,
) -> SelectiveResult:
    """
    Compute selective prediction metrics at a given confidence threshold.

    Samples with confidence >= threshold are answered; the rest are abstained.

    Args:
        confidences: Confidence scores (max posterior probability) per sample.
        predictions: Predicted answer strings.
        ground_truths: Ground truth answer strings.
        threshold: Minimum confidence to answer (default 0.5).

    Returns:
        SelectiveResult with all selective prediction metrics.
    """
    if len(confidences) == 0:
        return SelectiveResult(
            threshold=threshold,
            n_total=0,
            n_answered=0,
            n_abstained=0,
            coverage=0.0,
            selective_accuracy=0.0,
            selective_risk=1.0,
            auroc=0.0,
            risk_coverage_auc=0.0,
            ece_answered=0.0,
            brier_answered=0.0,
        )

    confs = np.array(confidences, dtype=float)
    preds = np.array(predictions)
    truths = np.array(ground_truths)
    correct = (preds == truths).astype(float)

    n_total = len(confs)

    # Answered subset: confidence >= threshold
    answered_mask = confs >= threshold
    n_answered = int(answered_mask.sum())
    n_abstained = n_total - n_answered

    coverage = n_answered / n_total if n_total > 0 else 0.0

    if n_answered > 0:
        selective_accuracy = float(correct[answered_mask].mean())
    else:
        selective_accuracy = 0.0
    selective_risk = 1.0 - selective_accuracy

    # AUROC: how well confidence discriminates correct vs incorrect
    auroc = _compute_auroc(confs.tolist(), correct.tolist())

    # Risk-coverage AUC
    risk_coverage_auc = _compute_risk_coverage_auc(confs.tolist(), correct.tolist())

    # ECE and Brier on answered subset
    if n_answered > 0:
        ans_confs = confs[answered_mask].tolist()
        ans_preds = preds[answered_mask].tolist()
        ans_truths = truths[answered_mask].tolist()
        cal_result = compute_ece(ans_confs, ans_preds, ans_truths)
        ece_answered = cal_result.ece
        brier_answered = cal_result.brier_score
    else:
        ece_answered = 0.0
        brier_answered = 0.0

    return SelectiveResult(
        threshold=threshold,
        n_total=n_total,
        n_answered=n_answered,
        n_abstained=n_abstained,
        coverage=coverage,
        selective_accuracy=selective_accuracy,
        selective_risk=selective_risk,
        auroc=auroc,
        risk_coverage_auc=risk_coverage_auc,
        ece_answered=ece_answered,
        brier_answered=brier_answered,
    )


def _compute_auroc(scores: list[float], labels: list[float]) -> float:
    """
    Compute AUROC using the manual trapezoidal rule. No sklearn dependency.

    Higher scores should correspond to label=1 (correct prediction).

    Args:
        scores: Confidence scores.
        labels: Binary labels (1.0 = correct, 0.0 = incorrect).

    Returns:
        AUROC value in [0, 1]. Returns 0.5 if degenerate (all same label).
    """
    if len(scores) == 0 or len(labels) == 0:
        return 0.5

    n_pos = sum(1 for l in labels if l > 0.5)
    n_neg = len(labels) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort by score descending
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])

    # Compute TPR and FPR at each threshold
    tp = 0
    fp = 0
    roc_points = [(0.0, 0.0)]  # (FPR, TPR)

    prev_score = None
    for score, label in paired:
        if score != prev_score and prev_score is not None:
            fpr = fp / n_neg
            tpr = tp / n_pos
            roc_points.append((fpr, tpr))
        if label > 0.5:
            tp += 1
        else:
            fp += 1
        prev_score = score

    # Add final point
    roc_points.append((fp / n_neg, tp / n_pos))

    # Trapezoidal integration
    auc = 0.0
    for i in range(1, len(roc_points)):
        x0, y0 = roc_points[i - 1]
        x1, y1 = roc_points[i]
        auc += (x1 - x0) * (y0 + y1) / 2.0

    return float(auc)


def _compute_risk_coverage_auc(scores: list[float], correct: list[float]) -> float:
    """
    Compute area under the risk-coverage curve using trapezoidal rule.

    The risk-coverage curve plots selective risk (y) vs coverage (x).
    Lower AUC means the system can better separate confident-correct
    from confident-incorrect predictions.

    Args:
        scores: Confidence scores (higher = more confident).
        correct: Binary correctness labels (1.0 = correct, 0.0 = wrong).

    Returns:
        Risk-coverage AUC (lower is better). Returns overall risk if degenerate.
    """
    if len(scores) == 0:
        return 1.0

    n = len(scores)
    overall_risk = 1.0 - (sum(correct) / n)

    # Sort by score descending (most confident first)
    paired = sorted(zip(scores, correct), key=lambda x: -x[0])

    # Build risk-coverage curve: iterate from highest confidence to lowest
    cum_correct = 0.0
    cum_total = 0
    rc_points = []

    for score, c in paired:
        cum_total += 1
        cum_correct += c
        coverage = cum_total / n
        sel_risk = 1.0 - (cum_correct / cum_total)
        rc_points.append((coverage, sel_risk))

    # Trapezoidal integration
    auc = 0.0
    prev_cov, prev_risk = 0.0, 0.0
    for cov, risk in rc_points:
        auc += (cov - prev_cov) * (prev_risk + risk) / 2.0
        prev_cov = cov
        prev_risk = risk

    return float(auc)


def paired_bootstrap_ci(
    correct_a: list[bool],
    correct_b: list[bool],
    n_bootstrap: int = 10000,
    ci_alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap confidence interval for accuracy difference.

    Tests H0: accuracy_A == accuracy_B on the same sample set.

    Args:
        correct_a: Per-sample correctness for method A.
        correct_b: Per-sample correctness for method B.
        n_bootstrap: Number of bootstrap resamples.
        ci_alpha: Significance level (default 0.05 for 95% CI).
        seed: Random seed for reproducibility.

    Returns:
        Dict with: diff_mean, ci_lo, ci_hi, p_value (two-sided).
    """
    rng = np.random.RandomState(seed)
    n = len(correct_a)
    assert len(correct_b) == n, "Must be paired (same samples)"

    a = np.array(correct_a, dtype=float)
    b = np.array(correct_b, dtype=float)
    observed_diff = float(a.mean() - b.mean())

    boot_diffs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_diffs.append(float(a[idx].mean() - b[idx].mean()))

    boot_diffs = np.array(boot_diffs)
    ci_lo = float(np.percentile(boot_diffs, 100 * ci_alpha / 2))
    ci_hi = float(np.percentile(boot_diffs, 100 * (1 - ci_alpha / 2)))

    # Two-sided p-value: fraction of bootstrap diffs that cross zero
    p_value = float(np.mean(np.abs(boot_diffs) >= abs(observed_diff)))

    return {
        "diff_mean": round(observed_diff, 6),
        "ci_lo": round(ci_lo, 6),
        "ci_hi": round(ci_hi, 6),
        "p_value": round(p_value, 4),
        "n_bootstrap": n_bootstrap,
        "n_samples": n,
    }


def bootstrap_accuracy_ci(
    correct: list[bool],
    n_bootstrap: int = 10000,
    ci_alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    Bootstrap confidence interval for accuracy.

    Args:
        correct: Per-sample correctness flags.
        n_bootstrap: Number of bootstrap resamples.
        ci_alpha: Significance level.
        seed: Random seed.

    Returns:
        Dict with: accuracy, ci_lo, ci_hi.
    """
    rng = np.random.RandomState(seed)
    c = np.array(correct, dtype=float)
    n = len(c)

    if n == 0:
        return {"accuracy": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}

    observed = float(c.mean())
    boot_accs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_accs.append(float(c[idx].mean()))

    boot_accs = np.array(boot_accs)
    ci_lo = float(np.percentile(boot_accs, 100 * ci_alpha / 2))
    ci_hi = float(np.percentile(boot_accs, 100 * (1 - ci_alpha / 2)))

    return {
        "accuracy": round(observed, 6),
        "ci_lo": round(ci_lo, 6),
        "ci_hi": round(ci_hi, 6),
    }
