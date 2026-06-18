#!/usr/bin/env python3
"""
generate_figures.py
Generate 4 publication-quality figures for VQA-RAD benchmark experiment.

Figures:
1. Overall accuracy bar chart across pipeline modes
2. Accuracy by question type (Closed vs Open) per mode
3. Qualitative examples panel (radiology images with Q&A)
4. Latency-accuracy trade-off analysis

Usage:
    python generate_figures.py
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from pathlib import Path
from PIL import Image


RESULTS_DIR = Path(__file__).parent / "results"

# Mode display names and colors
MODE_LABELS = {
    "baseline": "Baseline\n(Single LLM)",
    "expert_panel": "Expert Panel\n(2 Experts + Moderator)",
    "expert_debate": "Expert Debate\n(2 Experts, 3 Rounds)",
}
MODE_COLORS = {
    "baseline": "#4C72B0",
    "expert_panel": "#DD8452",
    "expert_debate": "#55A868",
}
MODE_SHORT = {
    "baseline": "Baseline",
    "expert_panel": "Expert Panel",
    "expert_debate": "Expert Debate",
}


def load_results():
    """Load all VQA-RAD result JSONs and metadata."""
    # Load metadata
    meta_path = RESULTS_DIR / "vqa_rad_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")
    with open(meta_path) as f:
        metadata = json.load(f)

    # Load per-mode results
    results = {}
    for json_file in sorted(RESULTS_DIR.glob("vqa_rad_*.json")):
        if "metadata" in json_file.name or "summary" in json_file.name:
            continue
        with open(json_file) as f:
            data = json.load(f)
        mode = data.get("mode", "unknown")
        # Keep the latest result for each mode
        results[mode] = data

    if not results:
        raise FileNotFoundError("No VQA-RAD result files found in results/")

    # Load summary if available
    summary_files = sorted(RESULTS_DIR.glob("experiment_summary_*.json"), reverse=True)
    summary = None
    if summary_files:
        with open(summary_files[0]) as f:
            summary = json.load(f)

    return results, metadata, summary


def compute_per_type_accuracy(predictions, metadata):
    """Compute accuracy broken down by answer_type (CLOSED/OPEN)."""
    stats = {"CLOSED": {"correct": 0, "total": 0}, "OPEN": {"correct": 0, "total": 0}}
    for pred in predictions:
        sid = pred["sample_id"]
        if sid in metadata:
            atype = metadata[sid].get("answer_type", "CLOSED")
            stats[atype]["total"] += 1
            if pred["is_correct"]:
                stats[atype]["correct"] += 1
    for atype in stats:
        n = stats[atype]["total"]
        stats[atype]["accuracy"] = stats[atype]["correct"] / n if n > 0 else 0.0
    return stats


def figure1_accuracy_bar_chart(results, output_path):
    """
    Figure 1: Overall accuracy comparison across pipeline modes.
    Simple, clean bar chart showing the main result.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    modes = [m for m in ["baseline", "expert_panel", "expert_debate"] if m in results]
    accuracies = [results[m]["accuracy"] * 100 for m in modes]
    colors = [MODE_COLORS.get(m, "#999999") for m in modes]
    labels = [MODE_LABELS.get(m, m) for m in modes]

    bars = ax.bar(range(len(modes)), accuracies, color=colors, width=0.6,
                  edgecolor="white", linewidth=1.5)

    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(0, max(accuracies) * 1.15)

    # Clean up
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)

    n_samples = results[modes[0]].get("n_samples", "?")
    ax.set_title(f"VQA-RAD Accuracy by Pipeline Mode (n={n_samples})",
                 fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure 1 saved: {output_path}")


def figure2_accuracy_by_question_type(results, metadata, output_path):
    """
    Figure 2: Grouped bar chart — accuracy by question type (Closed vs Open)
    for each pipeline mode. Shows where multi-agent reasoning helps most.
    """
    fig, ax = plt.subplots(figsize=(10, 5.5))

    modes = [m for m in ["baseline", "expert_panel", "expert_debate"] if m in results]
    n_modes = len(modes)

    bar_width = 0.25
    x = np.arange(n_modes)

    closed_accs = []
    open_accs = []
    overall_accs = []

    for m in modes:
        stats = compute_per_type_accuracy(results[m]["predictions"], metadata)
        closed_accs.append(stats["CLOSED"]["accuracy"] * 100)
        open_accs.append(stats["OPEN"]["accuracy"] * 100)
        overall_accs.append(results[m]["accuracy"] * 100)

    bars_closed = ax.bar(x - bar_width, closed_accs, bar_width, label="Closed (Yes/No)",
                          color="#4C72B0", edgecolor="white", linewidth=1)
    bars_open = ax.bar(x, open_accs, bar_width, label="Open (MCQ)",
                        color="#DD8452", edgecolor="white", linewidth=1)
    bars_overall = ax.bar(x + bar_width, overall_accs, bar_width, label="Overall",
                           color="#55A868", edgecolor="white", linewidth=1)

    # Value labels
    for bars in [bars_closed, bars_open, bars_overall]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([MODE_SHORT.get(m, m) for m in modes], fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(0, max(max(closed_accs), max(open_accs), max(overall_accs)) * 1.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, loc="upper right")

    # Add sample counts in subtitle
    stats_baseline = compute_per_type_accuracy(results[modes[0]]["predictions"], metadata)
    n_closed = stats_baseline["CLOSED"]["total"]
    n_open = stats_baseline["OPEN"]["total"]
    ax.set_title(f"VQA-RAD Accuracy by Question Type\n"
                 f"Closed: {n_closed} samples (Yes/No)  |  Open: {n_open} samples (MCQ)",
                 fontsize=13, fontweight="bold", pad=15)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure 2 saved: {output_path}")


def figure3_qualitative_examples(results, metadata, output_path):
    """
    Figure 3: Qualitative examples panel.
    Shows radiology images with the question, ground truth, and each mode's prediction.
    Select a mix of correct and incorrect examples.
    """
    modes = [m for m in ["baseline", "expert_panel", "expert_debate"] if m in results]
    if not modes:
        print("No results to generate qualitative examples.")
        return

    # Build prediction lookup: {sample_id: {mode: prediction_dict}}
    pred_lookup = {}
    for mode in modes:
        for pred in results[mode]["predictions"]:
            sid = pred["sample_id"]
            if sid not in pred_lookup:
                pred_lookup[sid] = {}
            pred_lookup[sid][mode] = pred

    # Select examples: find cases where modes disagree, or interesting patterns
    candidates = []
    for sid, preds in pred_lookup.items():
        if sid not in metadata:
            continue
        if len(preds) < len(modes):
            continue
        meta = metadata[sid]
        if not meta.get("image_path") or not Path(meta["image_path"]).exists():
            continue

        # Score: prefer samples where modes disagree (more interesting)
        answers = [preds[m]["prediction"] for m in modes if m in preds]
        n_unique = len(set(answers))
        correctness = [preds[m]["is_correct"] for m in modes if m in preds]
        n_correct = sum(correctness)

        candidates.append({
            "sid": sid,
            "meta": meta,
            "preds": preds,
            "n_unique": n_unique,
            "n_correct": n_correct,
            "answer_type": meta.get("answer_type", "CLOSED"),
        })

    # Select 6 examples: mix of agreement/disagreement and correct/incorrect
    # Sort by: disagreement first, then by mixed correctness
    candidates.sort(key=lambda c: (-c["n_unique"], abs(c["n_correct"] - len(modes) / 2)))

    # Take up to 3 where modes disagree, up to 3 where all agree
    disagree = [c for c in candidates if c["n_unique"] > 1][:3]
    agree = [c for c in candidates if c["n_unique"] == 1][:3]
    selected = disagree + agree
    if len(selected) < 6:
        # Fill remaining
        used_sids = {c["sid"] for c in selected}
        remaining = [c for c in candidates if c["sid"] not in used_sids]
        selected.extend(remaining[:6 - len(selected)])

    n_examples = min(len(selected), 6)
    if n_examples == 0:
        print("No valid examples found for qualitative figure.")
        return

    # Create figure
    n_cols = min(3, n_examples)
    n_rows = (n_examples + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(5.5 * n_cols, 5.5 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, hspace=0.45, wspace=0.3)

    for idx, example in enumerate(selected[:n_examples]):
        row = idx // n_cols
        col = idx % n_cols
        ax = fig.add_subplot(gs[row, col])

        # Load and display image
        img = Image.open(example["meta"]["image_path"])
        ax.imshow(img, cmap="gray" if img.mode == "L" else None)
        ax.axis("off")

        # Build caption
        q = example["meta"]["question"]
        if len(q) > 80:
            q = q[:77] + "..."
        gt_letter = example["meta"]["ground_truth"]
        options = example["meta"]["options"]
        gt_idx = ord(gt_letter) - ord("A")
        gt_text = options[gt_idx] if gt_idx < len(options) else gt_letter

        caption = f"Q: {q}\nGT: {gt_text}"
        for m in modes:
            if m in example["preds"]:
                pred = example["preds"][m]
                pred_letter = pred["prediction"]
                pred_idx = ord(pred_letter) - ord("A") if len(pred_letter) == 1 and pred_letter.isalpha() else -1
                pred_text = options[pred_idx] if 0 <= pred_idx < len(options) else pred_letter
                is_correct = pred["is_correct"]
                symbol = "\u2713" if is_correct else "\u2717"
                color_tag = "correct" if is_correct else "wrong"
                caption += f"\n{MODE_SHORT.get(m, m)}: {pred_text} {symbol}"

        atype = example.get("answer_type", "")
        ax.set_title(f"[{atype}] Sample {example['sid']}", fontsize=10, fontweight="bold")
        ax.text(0.5, -0.02, caption, transform=ax.transAxes, fontsize=8,
                va="top", ha="center", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0", alpha=0.9))

    fig.suptitle("VQA-RAD: Qualitative Examples Across Pipeline Modes",
                 fontsize=14, fontweight="bold", y=1.02)

    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure 3 saved: {output_path}")


def figure4_latency_accuracy_tradeoff(results, output_path):
    """
    Figure 4: Latency-accuracy trade-off.
    Scatter/bubble chart showing each mode's accuracy vs average latency,
    with per-sample latency distributions shown as violin/box.
    """
    modes = [m for m in ["baseline", "expert_panel", "expert_debate"] if m in results]
    if not modes:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5),
                                     gridspec_kw={"width_ratios": [1, 1.3]})

    # Left panel: Accuracy vs Latency scatter
    accs = []
    lats = []
    sizes = []
    colors = []
    for m in modes:
        r = results[m]
        accs.append(r["accuracy"] * 100)
        lats.append(r["avg_latency_ms"] / 1000)  # Convert to seconds
        sizes.append(r["n_samples"] * 5)
        colors.append(MODE_COLORS.get(m, "#999999"))

    for i, m in enumerate(modes):
        ax1.scatter(lats[i], accs[i], s=200, c=colors[i], zorder=5,
                    edgecolors="white", linewidth=2, label=MODE_SHORT.get(m, m))
        ax1.annotate(f"{accs[i]:.1f}%",
                     (lats[i], accs[i]),
                     textcoords="offset points", xytext=(12, 5),
                     fontsize=11, fontweight="bold", color=colors[i])

    ax1.set_xlabel("Average Latency (seconds)", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_title("Accuracy vs Latency Trade-off", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10, loc="best")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.3)

    # Right panel: Latency distribution per mode (box plot)
    latency_data = []
    labels = []
    box_colors = []
    for m in modes:
        per_sample_latency = [p["latency_ms"] / 1000 for p in results[m]["predictions"]
                              if p.get("latency_ms", 0) > 0]
        if per_sample_latency:
            latency_data.append(per_sample_latency)
            labels.append(MODE_SHORT.get(m, m))
            box_colors.append(MODE_COLORS.get(m, "#999999"))

    if latency_data:
        bp = ax2.boxplot(latency_data, tick_labels=labels, patch_artist=True,
                         widths=0.5, showfliers=True,
                         flierprops=dict(marker="o", markersize=3, alpha=0.5))
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(2)

        # Add median labels
        for i, data in enumerate(latency_data):
            median_val = np.median(data)
            ax2.text(i + 1, median_val, f" {median_val:.1f}s",
                     va="center", ha="left", fontsize=9, fontweight="bold")

    ax2.set_ylabel("Latency per Sample (seconds)", fontsize=12)
    ax2.set_title("Latency Distribution by Mode", fontsize=13, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Figure 4 saved: {output_path}")


def main():
    print("=" * 60)
    print("Generating VQA-RAD Benchmark Figures")
    print("=" * 60)

    results, metadata, summary = load_results()
    print(f"Loaded {len(results)} mode results, {len(metadata)} sample metadata entries")

    output_dir = RESULTS_DIR

    # Figure 1: Overall accuracy bar chart
    figure1_accuracy_bar_chart(
        results, output_dir / "fig1_accuracy_by_mode.png"
    )

    # Figure 2: Accuracy by question type
    figure2_accuracy_by_question_type(
        results, metadata, output_dir / "fig2_accuracy_by_question_type.png"
    )

    # Figure 3: Qualitative examples
    figure3_qualitative_examples(
        results, metadata, output_dir / "fig3_qualitative_examples.png"
    )

    # Figure 4: Latency-accuracy trade-off
    figure4_latency_accuracy_tradeoff(
        results, output_dir / "fig4_latency_accuracy_tradeoff.png"
    )

    print(f"\nAll figures saved to {output_dir}")


if __name__ == "__main__":
    main()
