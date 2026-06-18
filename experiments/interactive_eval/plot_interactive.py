#!/usr/bin/env python3
"""Plot interactive evaluation results from AgentClinic cases.jsonl.

Generates three publication-quality figures:
1. Accuracy vs number of doctor turns (line/scatter)
2. Accuracy vs tool calls (turns with action=request_test)
3. Commit reliability: confidence bucket vs empirical accuracy (bar chart)

Usage:
    python plot_interactive.py --input cases.jsonl [--output_dir figures/]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cases(path: Path) -> list[dict]:
    """Load cases.jsonl, returning a list of dicts."""
    cases = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


# ---------------------------------------------------------------------------
# Plot 1: Accuracy vs Number of Turns
# ---------------------------------------------------------------------------

def plot_accuracy_vs_turns(cases: list[dict], output_dir: Path) -> None:
    """Scatter + smoothed line: accuracy vs the number of doctor turns used."""
    turn_bins: dict[int, list[bool]] = defaultdict(list)
    for c in cases:
        n_turns = c.get("num_turns", 0)
        em = bool(c.get("exact_match", False))
        turn_bins[n_turns].append(em)

    if not turn_bins:
        print("  No data for accuracy vs turns plot.")
        return

    turns_sorted = sorted(turn_bins.keys())
    accuracies = [sum(turn_bins[t]) / len(turn_bins[t]) for t in turns_sorted]
    counts = [len(turn_bins[t]) for t in turns_sorted]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))

    # Scatter: size proportional to count
    sizes = [max(30, c * 8) for c in counts]
    ax1.scatter(turns_sorted, accuracies, s=sizes, alpha=0.7, color="#2176AE",
                edgecolors="white", linewidths=0.5, zorder=3, label="Accuracy")
    ax1.plot(turns_sorted, accuracies, color="#2176AE", alpha=0.5, linewidth=1.5, zorder=2)

    ax1.set_xlabel("Number of Doctor Turns")
    ax1.set_ylabel("Exact-Match Accuracy")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Diagnostic Accuracy vs Interaction Length")

    # Secondary axis for counts
    ax2 = ax1.twinx()
    ax2.bar(turns_sorted, counts, alpha=0.15, color="#57A773", width=0.6, label="N cases")
    ax2.set_ylabel("Number of Cases", color="#57A773")
    ax2.tick_params(axis="y", labelcolor="#57A773")
    ax2.spines["right"].set_visible(True)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    fig.tight_layout()
    out_path = output_dir / "accuracy_vs_turns.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Accuracy vs Tool Calls (request_test turns)
# ---------------------------------------------------------------------------

def plot_accuracy_vs_tool_calls(cases: list[dict], output_dir: Path) -> None:
    """Accuracy vs number of request_test actions per case."""
    tool_bins: dict[int, list[bool]] = defaultdict(list)
    for c in cases:
        turn_log = c.get("turn_log", [])
        n_tests = sum(
            1 for t in turn_log
            if t.get("action") and t["action"].get("action") == "request_test"
        )
        em = bool(c.get("exact_match", False))
        tool_bins[n_tests].append(em)

    if not tool_bins:
        print("  No data for accuracy vs tool calls plot.")
        return

    bins_sorted = sorted(tool_bins.keys())
    accuracies = [sum(tool_bins[b]) / len(tool_bins[b]) for b in bins_sorted]
    counts = [len(tool_bins[b]) for b in bins_sorted]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))

    bar_width = 0.4
    x = np.arange(len(bins_sorted))

    ax1.bar(x - bar_width / 2, accuracies, bar_width, color="#E8651A", alpha=0.85,
            edgecolor="white", label="Accuracy")
    ax1.set_xlabel("Number of Test Requests")
    ax1.set_ylabel("Exact-Match Accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in bins_sorted])
    ax1.set_title("Diagnostic Accuracy vs Number of Test Requests")

    # Count overlay
    ax2 = ax1.twinx()
    ax2.bar(x + bar_width / 2, counts, bar_width, color="#6C757D", alpha=0.35, label="N cases")
    ax2.set_ylabel("Number of Cases", color="#6C757D")
    ax2.tick_params(axis="y", labelcolor="#6C757D")
    ax2.spines["right"].set_visible(True)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    out_path = output_dir / "accuracy_vs_tool_calls.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: Commit Reliability (Confidence Bucket vs Empirical Accuracy)
# ---------------------------------------------------------------------------

def plot_commit_reliability(cases: list[dict], output_dir: Path) -> None:
    """Bar chart: confidence bucket vs empirical accuracy (calibration view)."""
    # Collect the final doctor action's confidence and whether it was correct
    bucket_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bucket_labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]
    bucket_data: dict[str, list[bool]] = {lbl: [] for lbl in bucket_labels}

    for c in cases:
        turn_log = c.get("turn_log", [])
        # Find the last doctor turn
        doctor_turns = [t for t in turn_log if t.get("role") == "doctor" and t.get("action")]
        if not doctor_turns:
            continue
        last_action = doctor_turns[-1]["action"]
        conf = float(last_action.get("confidence", 0.0))
        em = bool(c.get("exact_match", False))

        # Assign to bucket
        for i in range(len(bucket_edges) - 1):
            if bucket_edges[i] <= conf < bucket_edges[i + 1] or (i == len(bucket_edges) - 2 and conf == bucket_edges[i + 1]):
                bucket_data[bucket_labels[i]].append(em)
                break

    # Filter out empty buckets for cleaner display
    non_empty_labels = [lbl for lbl in bucket_labels if bucket_data[lbl]]
    if not non_empty_labels:
        print("  No confidence data for reliability plot.")
        return

    empirical_acc = [sum(bucket_data[lbl]) / len(bucket_data[lbl]) for lbl in non_empty_labels]
    bucket_counts = [len(bucket_data[lbl]) for lbl in non_empty_labels]
    midpoints = [
        (bucket_edges[bucket_labels.index(lbl)] + bucket_edges[bucket_labels.index(lbl) + 1]) / 2
        for lbl in non_empty_labels
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(non_empty_labels))

    bars = ax.bar(x, empirical_acc, color="#5C4D7D", alpha=0.85, edgecolor="white", width=0.6)

    # Perfect calibration line
    ax.plot(x, midpoints, "k--", linewidth=1.2, alpha=0.5, label="Perfect calibration")

    # Annotate bar counts
    for i, (bar, cnt) in enumerate(zip(bars, bucket_counts)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"n={cnt}",
            ha="center", va="bottom", fontsize=9, color="#333",
        )

    ax.set_xlabel("Doctor Confidence Bucket")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(non_empty_labels)
    ax.set_title("Commit Reliability: Confidence vs Empirical Accuracy")
    ax.legend(loc="upper left")

    fig.tight_layout()
    out_path = output_dir / "commit_reliability.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot interactive evaluation results from cases.jsonl",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to cases.jsonl file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save figures (default: experiments/interactive_eval/figures/).",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).resolve().parent / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases(input_path)
    print(f"Loaded {len(cases)} cases from {input_path}")

    if not cases:
        print("No cases to plot.")
        sys.exit(0)

    print("Generating plots...")
    plot_accuracy_vs_turns(cases, output_dir)
    plot_accuracy_vs_tool_calls(cases, output_dir)
    plot_commit_reliability(cases, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
