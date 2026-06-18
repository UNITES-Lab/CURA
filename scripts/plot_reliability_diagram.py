#!/usr/bin/env python3
"""
Generate Reliability Diagrams from Benchmark Results.

A reliability diagram (calibration curve) shows how well the predicted
confidences match the actual accuracy. A perfectly calibrated model
lies on the diagonal y=x.

Usage:
    python scripts/plot_reliability_diagram.py benchmark/results/medqa_expert_panel_*.json
    python scripts/plot_reliability_diagram.py --results_dir benchmark/results --output figures/calibration.png
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed. Install with: pip install matplotlib")


def load_benchmark_results(filepaths: list[str]) -> list[dict]:
    """Load benchmark results from JSON files."""
    results = []
    for filepath in filepaths:
        with open(filepath, 'r') as f:
            data = json.load(f)
            results.append(data)
    return results


def extract_calibration_data(result: dict) -> Optional[dict]:
    """Extract calibration data from a benchmark result."""
    # Check if calibration_data exists
    if "calibration_data" in result and result["calibration_data"]:
        return result["calibration_data"]

    # Try to compute from predictions
    if "predictions" in result:
        predictions = result["predictions"]
        # Filter predictions with Bayesian confidence
        bayesian_preds = [p for p in predictions
                        if p.get("bayesian_used") and p.get("confidence", 0) > 0]

        if bayesian_preds:
            from cura.aggregation.calibration import compute_ece, generate_reliability_diagram_data

            confidences = [p["confidence"] for p in bayesian_preds]
            preds = [p["prediction"] for p in bayesian_preds]
            truths = [p["ground_truth"] for p in bayesian_preds]

            cal_result = compute_ece(confidences, preds, truths)
            return generate_reliability_diagram_data(cal_result)

    return None


def plot_reliability_diagram(
    calibration_data: dict,
    title: str = "Reliability Diagram",
    output_path: Optional[str] = None,
    show: bool = True,
    ax: Optional[plt.Axes] = None,
) -> Optional[plt.Figure]:
    """
    Plot a reliability diagram (calibration curve).

    Args:
        calibration_data: Dict with bin_midpoints, bin_accuracies, bin_counts
        title: Plot title
        output_path: Path to save figure
        show: Whether to display the plot
        ax: Optional matplotlib axes to plot on

    Returns:
        matplotlib Figure if created
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Cannot plot: matplotlib not installed")
        return None

    # Create figure if no axes provided
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # Extract data
    bin_midpoints = calibration_data.get("bin_midpoints", [])
    bin_accuracies = calibration_data.get("bin_accuracies", [])
    bin_counts = calibration_data.get("bin_counts", [])
    ece = calibration_data.get("ece", 0)
    n_samples = calibration_data.get("n_samples", 0)

    n_bins = len(bin_midpoints)
    bin_width = 1.0 / n_bins if n_bins > 0 else 0.1

    # Plot diagonal (perfect calibration)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

    # Plot calibration bars
    colors = []
    for i, (mid, acc, conf, count) in enumerate(zip(
        bin_midpoints,
        bin_accuracies,
        calibration_data.get("bin_confidences", bin_midpoints),
        bin_counts
    )):
        if count > 0:
            # Determine color based on gap
            gap = abs(acc - conf)
            if gap < 0.1:
                color = '#2ecc71'  # Green - well calibrated
            elif gap < 0.2:
                color = '#f39c12'  # Orange - slight miscalibration
            else:
                color = '#e74c3c'  # Red - poor calibration

            # Plot bar
            ax.bar(mid, acc, width=bin_width * 0.8, alpha=0.7, color=color,
                  edgecolor='black', linewidth=0.5)

            # Add count annotation
            if count > 0:
                ax.annotate(f'n={count}', (mid, acc + 0.02), ha='center',
                           fontsize=8, alpha=0.7)

    # Plot gap areas
    for gap_info in calibration_data.get("gap_areas", []):
        x = gap_info["x"]
        conf = gap_info["confidence"]
        acc = gap_info["accuracy"]
        ax.plot([x, x], [min(conf, acc), max(conf, acc)],
               'r-', linewidth=2, alpha=0.5)

    # Styling
    ax.set_xlabel('Predicted Confidence', fontsize=12)
    ax.set_ylabel('Actual Accuracy', fontsize=12)
    ax.set_title(f'{title}\nECE = {ece:.4f}, n = {n_samples}', fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # Legend
    legend_elements = [
        plt.Line2D([0], [0], color='k', linestyle='--', label='Perfect'),
        mpatches.Patch(facecolor='#2ecc71', alpha=0.7, label='Gap < 0.1'),
        mpatches.Patch(facecolor='#f39c12', alpha=0.7, label='Gap 0.1-0.2'),
        mpatches.Patch(facecolor='#e74c3c', alpha=0.7, label='Gap > 0.2'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    if fig is not None:
        plt.tight_layout()

        # Save if path provided
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved: {output_path}")

        # Show if requested
        if show:
            plt.show()

    return fig


def plot_multiple_diagrams(
    results: list[dict],
    labels: list[str],
    output_path: Optional[str] = None,
    show: bool = True,
) -> Optional[plt.Figure]:
    """
    Plot multiple reliability diagrams in a grid.

    Args:
        results: List of benchmark results
        labels: Labels for each result
        output_path: Path to save figure
        show: Whether to display

    Returns:
        matplotlib Figure
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Cannot plot: matplotlib not installed")
        return None

    n_results = len(results)
    if n_results == 0:
        print("No results to plot")
        return None

    # Calculate grid size
    n_cols = min(3, n_results)
    n_rows = (n_results + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))

    # Handle single plot case
    if n_results == 1:
        axes = np.array([axes])

    axes = axes.flatten() if n_results > 1 else [axes]

    for i, (result, label) in enumerate(zip(results, labels)):
        cal_data = extract_calibration_data(result)
        if cal_data:
            plot_reliability_diagram(cal_data, title=label, show=False, ax=axes[i])
        else:
            axes[i].text(0.5, 0.5, 'No calibration data', ha='center', va='center')
            axes[i].set_title(label)

    # Hide unused axes
    for i in range(len(results), len(axes)):
        axes[i].axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")

    if show:
        plt.show()

    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Generate reliability diagrams from benchmark results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Reliability diagrams show calibration quality:
- X-axis: Predicted confidence
- Y-axis: Actual accuracy
- Perfect calibration: points on diagonal

Examples:
    # Single result file
    python scripts/plot_reliability_diagram.py benchmark/results/medqa_expert_panel_*.json

    # From results directory
    python scripts/plot_reliability_diagram.py --results_dir benchmark/results/

    # Save to file
    python scripts/plot_reliability_diagram.py results/*.json --output figures/calibration.png
        """
    )

    parser.add_argument("files", nargs="*", default=[],
                       help="Result JSON files to plot")
    parser.add_argument("--results_dir", type=str, default=None,
                       help="Directory containing result JSON files")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="Output path for figure")
    parser.add_argument("--no-show", action="store_true",
                       help="Don't display the plot")

    args = parser.parse_args()

    # Collect files
    files = list(args.files)
    if args.results_dir:
        results_dir = Path(args.results_dir)
        files.extend([str(f) for f in results_dir.glob("*.json")])

    if not files:
        print("No result files specified. Use positional args or --results_dir")
        return

    # Filter to files with Bayesian results
    valid_files = []
    for f in files:
        try:
            with open(f, 'r') as fp:
                data = json.load(fp)
                # Check if has calibration data or bayesian predictions
                if data.get("calibration_data") or data.get("ece", 0) > 0:
                    valid_files.append(f)
                elif data.get("predictions"):
                    bayesian_preds = [p for p in data["predictions"]
                                     if p.get("bayesian_used")]
                    if bayesian_preds:
                        valid_files.append(f)
        except Exception as e:
            print(f"Skipping {f}: {e}")

    if not valid_files:
        print("No files with calibration/Bayesian data found")
        return

    print(f"Found {len(valid_files)} files with calibration data")

    # Load and plot
    results = load_benchmark_results(valid_files)
    labels = [Path(f).stem for f in valid_files]

    if len(results) == 1:
        cal_data = extract_calibration_data(results[0])
        if cal_data:
            plot_reliability_diagram(
                cal_data,
                title=labels[0],
                output_path=args.output,
                show=not args.no_show,
            )
    else:
        plot_multiple_diagrams(
            results,
            labels,
            output_path=args.output,
            show=not args.no_show,
        )


if __name__ == "__main__":
    main()
