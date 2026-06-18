#!/usr/bin/env python3
"""
Plot Selective Prediction & Conformal Coverage Results.

Generates publication-ready figures from JSON results produced by
benchmark/run_benchmark.py --eval_selective --eval_conformal.

Figures:
1. Risk-coverage curve (coverage on x, selective risk on y)
2. Coverage vs avg prediction set size (conformal, multiple alphas)
3. ECE vs coverage (optional, if data available)

Usage:
    python experiments/selective_prediction/plot_selective.py \
        --selective experiments/selective_prediction/medmcqa/selective_medmcqa_expert_panel.json \
        --conformal experiments/selective_prediction/medmcqa/conformal_medmcqa_expert_panel.json \
        --output experiments/selective_prediction/figures/
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


# ===========================================================================
# Publication style
# ===========================================================================

def set_publication_style():
    """Set matplotlib parameters for publication-quality figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ===========================================================================
# Figure 1: Risk-Coverage Curve
# ===========================================================================

def plot_risk_coverage(selective_data: dict, output_dir: Path):
    """
    Plot the risk-coverage curve.

    X-axis: coverage (fraction of samples answered)
    Y-axis: selective risk (1 - selective accuracy)
    """
    rc_curve = selective_data.get("risk_coverage_curve", [])
    if not rc_curve:
        print("[WARN] No risk-coverage curve data found. Skipping plot.")
        return

    coverages = [p["coverage"] for p in rc_curve]
    risks = [p["selective_risk"] for p in rc_curve]

    sel_metrics = selective_data.get("selective", {})
    overall_acc = selective_data.get("overall_accuracy", None)
    benchmark = selective_data.get("benchmark", "unknown")

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    # Main curve
    ax.plot(coverages, risks, color="#2060A0", linewidth=2.0, label="Risk-coverage curve")

    # Overall risk reference line
    if overall_acc is not None:
        overall_risk = 1.0 - overall_acc
        ax.axhline(y=overall_risk, color="#A02020", linestyle=":", linewidth=1.2,
                    label=f"Overall risk = {overall_risk:.3f}")

    # Mark the operating point (from threshold)
    if sel_metrics:
        op_cov = sel_metrics.get("coverage", None)
        op_risk = sel_metrics.get("selective_risk", None)
        if op_cov is not None and op_risk is not None:
            ax.plot(op_cov, op_risk, "D", color="#D04020", markersize=8, zorder=5,
                    label=f"Operating point (t={sel_metrics.get('threshold', '?')})")

    # Annotate AUC
    rc_auc = sel_metrics.get("risk_coverage_auc", None)
    auroc = sel_metrics.get("auroc", None)
    annotation_parts = []
    if rc_auc is not None:
        annotation_parts.append(f"RC-AUC = {rc_auc:.4f}")
    if auroc is not None:
        annotation_parts.append(f"AUROC = {auroc:.4f}")
    if annotation_parts:
        ax.text(0.98, 0.98, "\n".join(annotation_parts),
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk")
    ax.set_title(f"Risk-Coverage Curve ({benchmark})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=-0.02)
    ax.legend(loc="upper left", framealpha=0.8)

    plt.tight_layout()
    filepath = output_dir / f"risk_coverage_{benchmark}.pdf"
    fig.savefig(filepath)
    filepath_png = output_dir / f"risk_coverage_{benchmark}.png"
    fig.savefig(filepath_png)
    plt.close(fig)
    print(f"  Saved: {filepath}")
    print(f"  Saved: {filepath_png}")


# ===========================================================================
# Figure 2: Coverage vs Avg Set Size (Conformal)
# ===========================================================================

def plot_conformal_coverage_vs_setsize(conformal_data: dict, output_dir: Path):
    """
    Plot empirical coverage vs average prediction set size for multiple alphas.

    Each alpha produces one point. The dashed line shows the target coverage.
    """
    per_alpha = conformal_data.get("per_alpha", {})
    if not per_alpha:
        print("[WARN] No conformal per-alpha data found. Skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    alphas = []
    coverages = []
    set_sizes = []
    targets = []

    for alpha_key, data in sorted(per_alpha.items(), key=lambda x: float(x[0])):
        alpha = float(alpha_key)
        test = data.get("test", {})
        emp_cov = test.get("empirical_coverage", 0)
        avg_ss = test.get("avg_set_size", 0)

        alphas.append(alpha)
        coverages.append(emp_cov)
        set_sizes.append(avg_ss)
        targets.append(1.0 - alpha)

    # Bar plot: each alpha is a group
    x_pos = np.arange(len(alphas))
    bar_width = 0.35

    bars_cov = ax.bar(x_pos - bar_width / 2, coverages, bar_width,
                       label="Empirical coverage", color="#2060A0", alpha=0.8)
    bars_ss = ax.bar(x_pos + bar_width / 2, set_sizes, bar_width,
                      label="Avg set size", color="#60A020", alpha=0.8)

    # Target coverage markers
    for i, (xp, target) in enumerate(zip(x_pos, targets)):
        ax.plot(xp - bar_width / 2, target, "_", color="#D04020", markersize=20,
                markeredgewidth=2.5, zorder=5,
                label="Target coverage" if i == 0 else None)

    # Value labels on bars
    for bar in bars_cov:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                f"{height:.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars_ss:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                f"{height:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"alpha={a:.2f}" for a in alphas])
    ax.set_ylabel("Value")
    ax.set_title("Conformal Prediction: Coverage vs Set Size")
    ax.legend(loc="upper right", framealpha=0.8)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    filepath = output_dir / "conformal_coverage_setsize.pdf"
    fig.savefig(filepath)
    filepath_png = output_dir / "conformal_coverage_setsize.png"
    fig.savefig(filepath_png)
    plt.close(fig)
    print(f"  Saved: {filepath}")
    print(f"  Saved: {filepath_png}")


# ===========================================================================
# Figure 3: Set Size Distribution (Conformal)
# ===========================================================================

def plot_conformal_setsize_distribution(conformal_data: dict, output_dir: Path):
    """
    Plot the distribution of prediction set sizes for each alpha.
    """
    per_alpha = conformal_data.get("per_alpha", {})
    if not per_alpha:
        return

    fig, axes = plt.subplots(1, len(per_alpha), figsize=(4.5 * len(per_alpha), 3.5),
                              squeeze=False)

    for idx, (alpha_key, data) in enumerate(sorted(per_alpha.items(), key=lambda x: float(x[0]))):
        alpha = float(alpha_key)
        test = data.get("test", {})
        dist = test.get("set_size_distribution", {})

        ax = axes[0][idx]

        if dist:
            sizes = sorted(int(k) for k in dist.keys())
            counts = [dist.get(str(s), dist.get(s, 0)) for s in sizes]
            total = sum(counts)
            fracs = [c / total for c in counts] if total > 0 else counts

            ax.bar(sizes, fracs, color="#2060A0", alpha=0.8, edgecolor="white")
            ax.set_xlabel("Set Size")
            ax.set_ylabel("Fraction")
            ax.set_title(f"alpha={alpha:.2f}")
            ax.set_xticks(sizes)

    plt.suptitle("Conformal Set Size Distributions", fontsize=13, y=1.02)
    plt.tight_layout()
    filepath = output_dir / "conformal_setsize_dist.pdf"
    fig.savefig(filepath)
    filepath_png = output_dir / "conformal_setsize_dist.png"
    fig.savefig(filepath_png)
    plt.close(fig)
    print(f"  Saved: {filepath}")
    print(f"  Saved: {filepath_png}")


# ===========================================================================
# Figure 4 (Optional): ECE vs Coverage
# ===========================================================================

def plot_ece_vs_coverage(selective_data: dict, output_dir: Path):
    """
    Plot ECE as a function of coverage by varying the confidence threshold.

    Uses the risk-coverage curve data to derive ECE at different coverage levels.
    This is an approximation -- we show the ECE at the operating point.
    """
    sel_metrics = selective_data.get("selective", {})
    if not sel_metrics:
        return

    rc_curve = selective_data.get("risk_coverage_curve", [])
    benchmark = selective_data.get("benchmark", "unknown")

    # We only have ECE at the operating point from the selective result
    # For a full ECE-vs-coverage curve we'd need to recompute ECE at each threshold
    # Show the operating point as an annotation
    ece_val = sel_metrics.get("ece_answered", None)
    coverage_val = sel_metrics.get("coverage", None)
    brier_val = sel_metrics.get("brier_answered", None)

    if ece_val is None or coverage_val is None:
        return

    fig, ax = plt.subplots(figsize=(5.0, 3.5))

    # Show the single operating point
    ax.plot(coverage_val, ece_val, "o", color="#2060A0", markersize=10, zorder=5,
            label=f"ECE={ece_val:.4f}")
    if brier_val is not None:
        ax.plot(coverage_val, brier_val, "s", color="#60A020", markersize=10, zorder=5,
                label=f"Brier={brier_val:.4f}")

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Calibration Metric")
    ax.set_title(f"Calibration at Operating Point ({benchmark})")
    ax.legend(loc="best", framealpha=0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=-0.02)

    plt.tight_layout()
    filepath = output_dir / f"ece_vs_coverage_{benchmark}.pdf"
    fig.savefig(filepath)
    filepath_png = output_dir / f"ece_vs_coverage_{benchmark}.png"
    fig.savefig(filepath_png)
    plt.close(fig)
    print(f"  Saved: {filepath}")
    print(f"  Saved: {filepath_png}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Plot selective prediction and conformal coverage results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selective", type=str, default=None,
                        help="Path to selective prediction JSON result file")
    parser.add_argument("--conformal", type=str, default=None,
                        help="Path to conformal prediction JSON result file")
    parser.add_argument("--output", type=str,
                        default="experiments/selective_prediction/figures/",
                        help="Output directory for figures")
    args = parser.parse_args()

    if args.selective is None and args.conformal is None:
        print("Error: Provide at least --selective or --conformal JSON path.")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_publication_style()

    if args.selective:
        sel_path = Path(args.selective)
        if not sel_path.exists():
            print(f"Error: File not found: {sel_path}")
            sys.exit(1)
        with open(sel_path) as f:
            selective_data = json.load(f)
        print(f"Loaded selective data: {sel_path}")

        plot_risk_coverage(selective_data, output_dir)
        plot_ece_vs_coverage(selective_data, output_dir)

    if args.conformal:
        conf_path = Path(args.conformal)
        if not conf_path.exists():
            print(f"Error: File not found: {conf_path}")
            sys.exit(1)
        with open(conf_path) as f:
            conformal_data = json.load(f)
        print(f"Loaded conformal data: {conf_path}")

        plot_conformal_coverage_vs_setsize(conformal_data, output_dir)
        plot_conformal_setsize_distribution(conformal_data, output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
