#!/usr/bin/env python3
"""
generate_complex_figures.py
Generate 4 publication-quality complex figures.

Combines data from BOTH experiments:
- VQA-RAD benchmark (3 pipeline modes × 100 samples)
- CT Organ Classification (11 organs × 3 classifiers × 2 feature sets)

Figures:
1. Multi-panel VQA-RAD consensus analysis (heatmap + agreement + debate convergence)
2. CT Organ ΔAUC landscape (diverging heatmap + lollipop + feature Venn)
3. Cross-experiment system performance radar + parallel coordinates
4. VQA-RAD per-sample difficulty analysis (sorted heatmap + violin + transition matrix)
"""

import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors
import numpy as np
from pathlib import Path
from collections import Counter

# ── Paths ──────────────────────────────────────────────────────────────────────
VQA_DIR = Path(__file__).parent / "results"
CT_DIR = Path(__file__).parent.parent / "ct_organ_classification_advanced" / "results"

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

BLUE = '#4C72B0'
ORANGE = '#DD8452'
GREEN = '#55A868'
RED = '#C44E52'
PURPLE = '#8172B3'
GRAY = '#999999'
LIGHT_BLUE = '#A8C8E8'
LIGHT_ORANGE = '#F0C8A8'
LIGHT_GREEN = '#A8D8A8'


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_vqa_data():
    """Load all VQA-RAD results and metadata."""
    with open(VQA_DIR / "vqa_rad_metadata.json") as f:
        metadata = json.load(f)

    results = {}
    for p in sorted(VQA_DIR.glob("vqa_rad_*.json")):
        if "metadata" in p.name or "summary" in p.name:
            continue
        with open(p) as f:
            data = json.load(f)
        results[data["mode"]] = data
    return results, metadata


def load_ct_data():
    """Load CT organ classification experiment report."""
    reports = sorted(CT_DIR.glob("experiment_report_*.json"), reverse=True)
    if not reports:
        raise FileNotFoundError("No CT experiment report found")
    with open(reports[0]) as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: VQA-RAD Multi-Agent Consensus Analysis
#   (a) Per-sample correctness heatmap (sorted by difficulty)
#   (b) Agreement pattern bar chart (Venn-style breakdown)
#   (c) Accuracy by question type with CI
#   (d) Debate convergence & consensus analysis
# ═══════════════════════════════════════════════════════════════════════════════

def figure1_consensus_analysis(vqa_results, metadata, output_path):
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3,
                           left=0.06, right=0.97, top=0.92, bottom=0.06)

    modes = ["baseline", "expert_panel", "expert_debate"]
    mode_labels = ["Baseline", "Expert Panel", "Expert Debate"]

    # Build per-sample data
    sample_ids = sorted(metadata.keys(), key=int)
    pred_map = {}
    for mode in modes:
        if mode not in vqa_results:
            continue
        for p in vqa_results[mode]["predictions"]:
            if p["sample_id"] not in pred_map:
                pred_map[p["sample_id"]] = {}
            pred_map[p["sample_id"]][mode] = p

    # ── Panel (a): Per-sample correctness heatmap ──
    ax_a = fig.add_subplot(gs[0, 0])

    valid_ids = [sid for sid in sample_ids if sid in pred_map and len(pred_map[sid]) == len(modes)]
    # Sort by difficulty (total correct across modes), then by question type
    def sort_key(sid):
        n_correct = sum(1 for m in modes if pred_map[sid][m]["is_correct"])
        qtype = 0 if metadata[sid].get("answer_type") == "CLOSED" else 1
        return (n_correct, qtype, sid)

    valid_ids.sort(key=sort_key)

    # Build matrix
    matrix = np.zeros((len(valid_ids), len(modes)))
    qtypes = []
    for i, sid in enumerate(valid_ids):
        for j, mode in enumerate(modes):
            matrix[i, j] = 1 if pred_map[sid][mode]["is_correct"] else 0
        qtypes.append(metadata[sid].get("answer_type", "CLOSED"))

    # Custom colormap: red for wrong, green for correct
    cmap = mcolors.ListedColormap([RED, GREEN])

    im = ax_a.imshow(matrix, aspect='auto', cmap=cmap, interpolation='nearest')
    ax_a.set_xticks(range(len(modes)))
    ax_a.set_xticklabels(mode_labels, rotation=0, fontsize=9)
    ax_a.set_ylabel("Samples (sorted by difficulty →)", fontsize=10)

    # Add question type sidebar
    for i, qt in enumerate(qtypes):
        color = BLUE if qt == "CLOSED" else ORANGE
        ax_a.add_patch(plt.Rectangle((-0.6, i - 0.5), 0.3, 1,
                                      facecolor=color, edgecolor='none',
                                      clip_on=False))
    # Legend patches for sidebar
    ax_a.add_patch(plt.Rectangle((-0.6, -2.5), 0.3, 1, facecolor=BLUE,
                                  edgecolor='none', clip_on=False))
    ax_a.text(-0.45, -2.0, "Closed", fontsize=7, va='center', ha='left', clip_on=False)
    ax_a.add_patch(plt.Rectangle((-0.6, -4.0), 0.3, 1, facecolor=ORANGE,
                                  edgecolor='none', clip_on=False))
    ax_a.text(-0.45, -3.5, "Open", fontsize=7, va='center', ha='left', clip_on=False)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax_a, ticks=[0.25, 0.75], shrink=0.6, pad=0.02)
    cbar.ax.set_yticklabels(["Wrong", "Correct"], fontsize=8)

    ax_a.set_title("(a) Per-Sample Correctness Heatmap", fontweight='bold', fontsize=11)

    # ── Panel (b): Agreement pattern breakdown ──
    ax_b = fig.add_subplot(gs[0, 1])

    patterns = Counter()
    for sid in valid_ids:
        key = tuple(pred_map[sid][m]["is_correct"] for m in modes)
        patterns[key] += 1

    # Define pattern labels
    pattern_defs = [
        ((True, True, True), "All 3\nCorrect", GREEN),
        ((True, True, False), "BL+Panel\nOnly", LIGHT_BLUE),
        ((True, False, True), "BL+Debate\nOnly", LIGHT_GREEN),
        ((False, True, True), "Panel+Debate\nOnly", LIGHT_ORANGE),
        ((True, False, False), "Baseline\nOnly", BLUE),
        ((False, True, False), "Panel\nOnly", ORANGE),
        ((False, False, True), "Debate\nOnly", GREEN),
        ((False, False, False), "None\nCorrect", RED),
    ]

    xlabels = []
    values = []
    colors = []
    for pat, label, color in pattern_defs:
        count = patterns.get(pat, 0)
        if count > 0:
            xlabels.append(label)
            values.append(count)
            colors.append(color)

    bars = ax_b.bar(range(len(values)), values, color=colors,
                     edgecolor='white', linewidth=1.5, width=0.7)
    for bar, val in zip(bars, values):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                  str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax_b.set_xticks(range(len(xlabels)))
    ax_b.set_xticklabels(xlabels, fontsize=8)
    ax_b.set_ylabel("Number of Samples", fontsize=10)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_title("(b) Agreement Pattern Breakdown", fontweight='bold', fontsize=11)

    # ── Panel (c): Accuracy by question type with individual mode contributions ──
    ax_c = fig.add_subplot(gs[1, 0])

    # Compute per-type accuracy for each mode
    categories = ["CLOSED", "OPEN", "Overall"]
    cat_labels = ["Closed\n(Yes/No)", "Open\n(MCQ)", "Overall"]
    mode_colors = [BLUE, ORANGE, GREEN]

    bar_width = 0.22
    x = np.arange(len(categories))

    for mi, mode in enumerate(modes):
        accs = []
        for cat in categories:
            if cat == "Overall":
                total = sum(1 for sid in valid_ids)
                correct = sum(1 for sid in valid_ids if pred_map[sid][mode]["is_correct"])
            else:
                total = sum(1 for sid in valid_ids if metadata[sid].get("answer_type") == cat)
                correct = sum(1 for sid in valid_ids
                              if metadata[sid].get("answer_type") == cat
                              and pred_map[sid][mode]["is_correct"])
            accs.append(correct / total * 100 if total > 0 else 0)

        offset = (mi - 1) * bar_width
        bars = ax_c.bar(x + offset, accs, bar_width, label=mode_labels[mi],
                         color=mode_colors[mi], edgecolor='white', linewidth=1)
        for bar, acc in zip(bars, accs):
            ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                      f"{acc:.1f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(cat_labels, fontsize=10)
    ax_c.set_ylabel("Accuracy (%)", fontsize=10)
    ax_c.set_ylim(0, 108)
    ax_c.legend(loc='lower right', fontsize=9)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    # Add sample count annotations
    n_closed = sum(1 for sid in valid_ids if metadata[sid].get("answer_type") == "CLOSED")
    n_open = sum(1 for sid in valid_ids if metadata[sid].get("answer_type") == "OPEN")
    ax_c.text(0, -12, f"n={n_closed}", ha='center', fontsize=8, color=GRAY)
    ax_c.text(1, -12, f"n={n_open}", ha='center', fontsize=8, color=GRAY)
    ax_c.text(2, -12, f"n={len(valid_ids)}", ha='center', fontsize=8, color=GRAY)

    ax_c.set_title("(c) Accuracy by Question Type", fontweight='bold', fontsize=11)

    # ── Panel (d): Debate convergence + latency analysis ──
    ax_d = fig.add_subplot(gs[1, 1])

    if "expert_debate" in vqa_results:
        debate_preds = vqa_results["expert_debate"]["predictions"]
        rounds_data = {"1 Round\n(Immediate)": {"correct": 0, "wrong": 0, "latencies": []},
                       "2+ Rounds\n(Debated)": {"correct": 0, "wrong": 0, "latencies": []}}

        for pred in debate_preds:
            reasoning = pred.get("reasoning", "")
            m = re.search(r'Rounds: (\d+)', reasoning)
            n_rounds = int(m.group(1)) if m else 1
            key = "1 Round\n(Immediate)" if n_rounds == 1 else "2+ Rounds\n(Debated)"
            if pred["is_correct"]:
                rounds_data[key]["correct"] += 1
            else:
                rounds_data[key]["wrong"] += 1
            rounds_data[key]["latencies"].append(pred["latency_ms"] / 1000)

        # Stacked bar: correct vs wrong per round group
        labels = list(rounds_data.keys())
        corrects = [rounds_data[k]["correct"] for k in labels]
        wrongs = [rounds_data[k]["wrong"] for k in labels]
        totals = [c + w for c, w in zip(corrects, wrongs)]
        acc_pcts = [c / t * 100 if t > 0 else 0 for c, t in zip(corrects, totals)]

        x_pos = np.arange(len(labels))
        bar_width_d = 0.5

        ax_d.bar(x_pos, corrects, bar_width_d, color=GREEN, label='Correct', edgecolor='white')
        ax_d.bar(x_pos, wrongs, bar_width_d, bottom=corrects, color=RED,
                  label='Wrong', edgecolor='white')

        # Annotate with accuracy and count
        for i, (c, w, total, acc) in enumerate(zip(corrects, wrongs, totals, acc_pcts)):
            ax_d.text(i, total + 1, f"{acc:.0f}% acc\n(n={total})",
                      ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax_d.set_xticks(x_pos)
        ax_d.set_xticklabels(labels, fontsize=10)
        ax_d.set_ylabel("Number of Samples", fontsize=10)
        ax_d.legend(loc='upper right', fontsize=9)
        ax_d.spines['top'].set_visible(False)
        ax_d.spines['right'].set_visible(False)

        # Add secondary info: median latency
        for i, k in enumerate(labels):
            lats = rounds_data[k]["latencies"]
            if lats:
                med = np.median(lats)
                ax_d.text(i, -5, f"Med. latency: {med:.1f}s",
                          ha='center', fontsize=8, color=GRAY)

    ax_d.set_title("(d) Expert Debate: Convergence Analysis", fontweight='bold', fontsize=11)

    fig.suptitle("Figure 1: VQA-RAD Multi-Agent Consensus Analysis",
                 fontsize=14, fontweight='bold', y=0.97)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Figure 1 saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: CT Organ Classification — ΔAUC Landscape
#   (a) Diverging heatmap: ΔAUC (CURA − Expert) for 11 organs × 3 classifiers
#   (b) Per-organ lollipop plot of ΔAUC with error bars
#   (c) Feature category radar chart (overlaid)
#   (d) Feature Venn diagram with named features
# ═══════════════════════════════════════════════════════════════════════════════

def figure2_ct_organ_landscape(ct_data, output_path):
    fig = plt.figure(figsize=(18, 11))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30,
                           left=0.06, right=0.97, top=0.92, bottom=0.06)

    classifiers = ["LinearSVM", "XGBoost", "RandomForest"]
    clf_short = ["Linear\nSVM", "XGBoost", "Random\nForest"]
    organs = list(ct_data["class_names"].values())
    organ_short = ["Blad.", "Fem-L", "Fem-R", "Heart", "Kid-L",
                   "Kid-R", "Liver", "Lung-L", "Lung-R", "Panc.", "Spleen"]

    # ── Panel (a): Diverging heatmap of ΔAUC ──
    ax_a = fig.add_subplot(gs[0, 0])

    delta_auc = np.zeros((len(organs), len(classifiers)))
    for j, clf in enumerate(classifiers):
        for i, organ in enumerate(organs):
            expert_auc = ct_data["results"][clf]["expert"]["per_class"][organ]["AUC"]
            cura_auc = ct_data["results"][clf]["cura"]["per_class"][organ]["AUC"]
            delta_auc[i, j] = (cura_auc - expert_auc) * 100  # percentage points

    # Diverging colormap
    vmax = max(abs(delta_auc.min()), abs(delta_auc.max()))
    im = ax_a.imshow(delta_auc, cmap='RdYlGn', aspect='auto',
                      vmin=-vmax, vmax=vmax, interpolation='nearest')

    # Annotate cells
    for i in range(len(organs)):
        for j in range(len(classifiers)):
            val = delta_auc[i, j]
            color = 'white' if abs(val) > vmax * 0.6 else 'black'
            ax_a.text(j, i, f"{val:+.2f}", ha='center', va='center',
                      fontsize=8, fontweight='bold', color=color)

    ax_a.set_xticks(range(len(classifiers)))
    ax_a.set_xticklabels(clf_short, fontsize=9)
    ax_a.set_yticks(range(len(organs)))
    ax_a.set_yticklabels(organ_short, fontsize=9)

    cbar = plt.colorbar(im, ax=ax_a, shrink=0.8, pad=0.02)
    cbar.set_label("ΔAUC (CURA − Expert) [pp]", fontsize=9)

    ax_a.set_title("(a) Per-Organ ΔAUC Heatmap", fontweight='bold', fontsize=11)

    # ── Panel (b): Lollipop plot of ΔAUC per organ (averaged across classifiers) ──
    ax_b = fig.add_subplot(gs[0, 1])

    # For each organ, compute mean and std of ΔAUC across classifiers
    mean_deltas = []
    std_deltas = []
    for i, organ in enumerate(organs):
        deltas = []
        for clf in classifiers:
            e = ct_data["results"][clf]["expert"]["per_class"][organ]["AUC"]
            b = ct_data["results"][clf]["cura"]["per_class"][organ]["AUC"]
            deltas.append((b - e) * 100)
        mean_deltas.append(np.mean(deltas))
        std_deltas.append(np.std(deltas))

    # Sort by mean delta
    sort_idx = np.argsort(mean_deltas)
    y_pos = np.arange(len(organs))

    for idx, i in enumerate(sort_idx):
        color = GREEN if mean_deltas[i] > 0 else RED
        ax_b.hlines(idx, 0, mean_deltas[i], color=color, linewidth=2.5, alpha=0.8)
        ax_b.plot(mean_deltas[i], idx, 'o', color=color, markersize=8, zorder=5)
        ax_b.errorbar(mean_deltas[i], idx, xerr=std_deltas[i], fmt='none',
                       ecolor=color, capsize=4, alpha=0.6, linewidth=1.5)
        ax_b.text(mean_deltas[i] + (0.15 if mean_deltas[i] >= 0 else -0.15), idx,
                  f"{mean_deltas[i]:+.2f}", va='center',
                  ha='left' if mean_deltas[i] >= 0 else 'right',
                  fontsize=8, fontweight='bold', color=color)

    ax_b.axvline(0, color='black', linewidth=0.8, linestyle='-')
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([organ_short[i] for i in sort_idx], fontsize=9)
    ax_b.set_xlabel("Mean ΔAUC (pp)", fontsize=10)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_title("(b) Per-Organ Mean ΔAUC (±SD across classifiers)",
                    fontweight='bold', fontsize=11)

    # ── Panel (c): Feature category radar chart ──
    ax_c = fig.add_subplot(gs[1, 0], polar=True)

    categories = list(ct_data["features"]["expert_categories"].keys())
    n_cat = len(categories)

    # Normalize to max possible (from the 39 total features)
    max_per_cat = {"First-order": 9, "Shape": 8, "GLCM": 6, "Gradient": 4, "LBP": 4, "Frequency": 8}

    expert_vals = [ct_data["features"]["expert_categories"].get(c, 0) for c in categories]
    cura_vals = [ct_data["features"]["cura_categories"].get(c, 0) for c in categories]
    max_vals = [max_per_cat.get(c, 1) for c in categories]

    # Normalize to fractions
    expert_frac = [e / m if m > 0 else 0 for e, m in zip(expert_vals, max_vals)]
    cura_frac = [b / m if m > 0 else 0 for b, m in zip(cura_vals, max_vals)]

    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    expert_frac += expert_frac[:1]
    cura_frac += cura_frac[:1]
    angles += angles[:1]

    ax_c.plot(angles, expert_frac, 'o-', color=BLUE, linewidth=2, label='Expert (IBSI)', markersize=6)
    ax_c.fill(angles, expert_frac, alpha=0.15, color=BLUE)
    ax_c.plot(angles, cura_frac, 's-', color=ORANGE, linewidth=2, label='CURA Agent', markersize=6)
    ax_c.fill(angles, cura_frac, alpha=0.15, color=ORANGE)

    ax_c.set_xticks(angles[:-1])
    cat_labels_radar = [f"{c}\n({expert_vals[i]}/{max_vals[i]} vs {cura_vals[i]}/{max_vals[i]})"
                        for i, c in enumerate(categories)]
    ax_c.set_xticklabels(cat_labels_radar, fontsize=8)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_c.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7, color=GRAY)
    ax_c.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax_c.set_title("(c) Radiomics Feature Category Coverage",
                    fontweight='bold', fontsize=11, pad=20)

    # ── Panel (d): Feature Venn diagram (manual) ──
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_xlim(-2.5, 2.5)
    ax_d.set_ylim(-2.0, 2.0)
    ax_d.set_aspect('equal')
    ax_d.axis('off')

    expert_features = set(ct_data["features"]["expert"])
    cura_features = set(ct_data["features"]["cura"])
    overlap = expert_features & cura_features
    expert_only = expert_features - overlap
    cura_only = cura_features - overlap

    # Draw circles
    circle_expert = plt.Circle((-0.6, 0), 1.5, fill=True, facecolor=LIGHT_BLUE,
                                edgecolor=BLUE, linewidth=2, alpha=0.4)
    circle_cura = plt.Circle((0.6, 0), 1.5, fill=True, facecolor=LIGHT_ORANGE,
                                edgecolor=ORANGE, linewidth=2, alpha=0.4)
    ax_d.add_patch(circle_expert)
    ax_d.add_patch(circle_cura)

    # Labels
    ax_d.text(-1.5, 1.65, f"Expert (IBSI)\n{len(expert_features)} features",
              ha='center', fontsize=10, fontweight='bold', color=BLUE)
    ax_d.text(1.5, 1.65, f"CURA Agent\n{len(cura_features)} features",
              ha='center', fontsize=10, fontweight='bold', color=ORANGE)

    # Overlap region
    overlap_text = "\n".join(sorted(overlap))
    ax_d.text(0, 0.3, f"Overlap ({len(overlap)})", ha='center', fontsize=9,
              fontweight='bold', color='black')
    ax_d.text(0, -0.1, overlap_text, ha='center', fontsize=6.5,
              va='top', color='black', linespacing=1.3)

    # Expert-only features
    expert_only_text = "\n".join(sorted(expert_only))
    ax_d.text(-1.6, 0, f"Expert-only\n({len(expert_only)})", ha='center',
              fontsize=8, fontweight='bold', color=BLUE)
    ax_d.text(-1.6, -0.4, expert_only_text, ha='center', fontsize=5.5,
              va='top', color=BLUE, linespacing=1.2)

    # CURA-only features
    cura_only_text = "\n".join(sorted(cura_only))
    ax_d.text(1.6, 0, f"CURA-only\n({len(cura_only)})", ha='center',
              fontsize=8, fontweight='bold', color=ORANGE)
    ax_d.text(1.6, -0.4, cura_only_text, ha='center', fontsize=5.5,
              va='top', color=ORANGE, linespacing=1.2)

    ax_d.set_title("(d) Feature Selection Overlap (6/15 shared, 40%)",
                    fontweight='bold', fontsize=11, pad=15)

    fig.suptitle("Figure 2: CT Organ Classification — Expert vs CURA Feature Analysis",
                 fontsize=14, fontweight='bold', y=0.97)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Figure 2 saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Cross-Experiment System Performance Profile
#   (a) Spider/radar chart with 12+ axes (both experiments)
#   (b) Parallel coordinates: per-organ AUC as axes, lines by feature set
#   (c) Macro metric comparison (bar chart with error bars)
# ═══════════════════════════════════════════════════════════════════════════════

def figure3_cross_experiment_profile(vqa_results, metadata, ct_data, output_path):
    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.30,
                           left=0.05, right=0.97, top=0.91, bottom=0.07,
                           width_ratios=[1.2, 1.5, 1])

    modes = ["baseline", "expert_panel", "expert_debate"]
    mode_labels = ["Baseline", "Expert Panel", "Expert Debate"]
    mode_colors = [BLUE, ORANGE, GREEN]

    # ── Panel (a): Multi-axis radar covering both experiments ──
    ax_a = fig.add_subplot(gs[:, 0], polar=True)

    # Build axes: VQA metrics + CT macro metrics
    axis_labels = [
        "VQA\nOverall",
        "VQA\nClosed",
        "VQA\nOpen",
        "CT AUC\n(SVM)",
        "CT AUC\n(XGB)",
        "CT AUC\n(RF)",
        "CT Recall\n(SVM)",
        "CT Recall\n(XGB)",
        "CT Recall\n(RF)",
    ]

    # For VQA: use mode-specific values
    # For CT: use expert vs cura (map baseline→expert, panel→cura, debate→average)
    n_axes = len(axis_labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    vqa_valid_ids = [sid for sid in metadata
                     if all(any(p["sample_id"] == sid for p in vqa_results[m]["predictions"])
                            for m in modes if m in vqa_results)]

    # Compute VQA accuracies
    vqa_accs = {}
    for mode in modes:
        if mode not in vqa_results:
            continue
        pred_by_id = {p["sample_id"]: p for p in vqa_results[mode]["predictions"]}
        closed_correct = sum(1 for sid in vqa_valid_ids
                             if sid in pred_by_id and metadata[sid].get("answer_type") == "CLOSED"
                             and pred_by_id[sid]["is_correct"])
        closed_total = sum(1 for sid in vqa_valid_ids if metadata[sid].get("answer_type") == "CLOSED")
        open_correct = sum(1 for sid in vqa_valid_ids
                           if sid in pred_by_id and metadata[sid].get("answer_type") == "OPEN"
                           and pred_by_id[sid]["is_correct"])
        open_total = sum(1 for sid in vqa_valid_ids if metadata[sid].get("answer_type") == "OPEN")
        overall = (closed_correct + open_correct) / len(vqa_valid_ids) if vqa_valid_ids else 0
        vqa_accs[mode] = {
            "overall": overall,
            "closed": closed_correct / closed_total if closed_total > 0 else 0,
            "open": open_correct / open_total if open_total > 0 else 0,
        }

    clfs = ["LinearSVM", "XGBoost", "RandomForest"]
    ct_feature_map = {"baseline": "expert", "expert_panel": "cura", "expert_debate": "cura"}

    for mi, mode in enumerate(modes):
        if mode not in vqa_results:
            continue
        feat = ct_feature_map[mode]
        values = [
            vqa_accs[mode]["overall"],
            vqa_accs[mode]["closed"],
            vqa_accs[mode]["open"],
            ct_data["results"]["LinearSVM"][feat]["macro_AUC"],
            ct_data["results"]["XGBoost"][feat]["macro_AUC"],
            ct_data["results"]["RandomForest"][feat]["macro_AUC"],
            ct_data["results"]["LinearSVM"][feat]["macro_Recall"],
            ct_data["results"]["XGBoost"][feat]["macro_Recall"],
            ct_data["results"]["RandomForest"][feat]["macro_Recall"],
        ]
        values += values[:1]

        ax_a.plot(angles, values, 'o-', color=mode_colors[mi], linewidth=2,
                  label=mode_labels[mi], markersize=5)
        ax_a.fill(angles, values, alpha=0.08, color=mode_colors[mi])

    ax_a.set_xticks(angles[:-1])
    ax_a.set_xticklabels(axis_labels, fontsize=7.5)
    ax_a.set_ylim(0.5, 1.0)
    ax_a.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_yticklabels(["60%", "70%", "80%", "90%", "100%"], fontsize=7)
    ax_a.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax_a.set_title("(a) Cross-Experiment\nPerformance Profile",
                    fontweight='bold', fontsize=11, pad=25)

    # ── Panel (b): Parallel coordinates — per-organ AUC ──
    ax_b = fig.add_subplot(gs[0, 1:])

    organs = list(ct_data["class_names"].values())
    organ_short = ["Blad.", "Fem-L", "Fem-R", "Heart", "Kid-L",
                   "Kid-R", "Liver", "Lung-L", "Lung-R", "Panc.", "Spleen"]

    # One line per (classifier, feature_set) = 6 lines
    line_configs = [
        ("LinearSVM", "expert", BLUE, "--", "SVM-Expert"),
        ("LinearSVM", "cura", BLUE, "-", "SVM-CURA"),
        ("XGBoost", "expert", ORANGE, "--", "XGB-Expert"),
        ("XGBoost", "cura", ORANGE, "-", "XGB-CURA"),
        ("RandomForest", "expert", GREEN, "--", "RF-Expert"),
        ("RandomForest", "cura", GREEN, "-", "RF-CURA"),
    ]

    x_par = np.arange(len(organs))
    for clf, feat, color, ls, label in line_configs:
        aucs = [ct_data["results"][clf][feat]["per_class"][organ]["AUC"]
                for organ in organs]
        lw = 2.5 if "CURA" in label else 1.5
        alpha = 1.0 if "CURA" in label else 0.5
        ax_b.plot(x_par, aucs, ls, color=color, linewidth=lw, alpha=alpha,
                  label=label, marker='o' if "CURA" in label else 'x',
                  markersize=5)

    ax_b.set_xticks(x_par)
    ax_b.set_xticklabels(organ_short, fontsize=9, rotation=30)
    ax_b.set_ylabel("AUC (OVR)", fontsize=10)
    ax_b.set_ylim(0.85, 1.01)
    ax_b.grid(axis='y', alpha=0.3)
    ax_b.legend(ncol=3, fontsize=8, loc='lower left')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_title("(b) Per-Organ AUC: Parallel Coordinates (dashed=Expert, solid=CURA)",
                    fontweight='bold', fontsize=11)

    # ── Panel (c): VQA per-sample latency vs correctness violin ──
    ax_c = fig.add_subplot(gs[1, 1])

    violin_data = []
    violin_labels = []
    violin_colors = []

    for mi, mode in enumerate(modes):
        if mode not in vqa_results:
            continue
        correct_lat = [p["latency_ms"] / 1000 for p in vqa_results[mode]["predictions"]
                       if p["is_correct"] and p.get("latency_ms", 0) > 0]
        wrong_lat = [p["latency_ms"] / 1000 for p in vqa_results[mode]["predictions"]
                     if not p["is_correct"] and p.get("latency_ms", 0) > 0]

        if correct_lat:
            violin_data.append(correct_lat)
            violin_labels.append(f"{mode_labels[mi]}\n(Correct)")
            violin_colors.append(mode_colors[mi])
        if wrong_lat:
            violin_data.append(wrong_lat)
            violin_labels.append(f"{mode_labels[mi]}\n(Wrong)")
            violin_colors.append(RED)

    if violin_data:
        parts = ax_c.violinplot(violin_data, positions=range(len(violin_data)),
                                 showmeans=True, showmedians=True, showextrema=False)
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(violin_colors[i])
            pc.set_alpha(0.6)
        parts['cmeans'].set_color('black')
        parts['cmedians'].set_color('black')
        parts['cmedians'].set_linewidth(2)

        ax_c.set_xticks(range(len(violin_labels)))
        ax_c.set_xticklabels(violin_labels, fontsize=7.5, rotation=15)
        ax_c.set_ylabel("Latency (seconds)", fontsize=10)
        ax_c.spines['top'].set_visible(False)
        ax_c.spines['right'].set_visible(False)
        ax_c.set_title("(c) Latency Distribution (Correct vs Wrong)",
                        fontweight='bold', fontsize=11)

    # ── Panel (d): CT macro metrics comparison ──
    ax_d = fig.add_subplot(gs[1, 2])

    clf_labels = ["SVM", "XGB", "RF"]
    x_d = np.arange(len(clf_labels))
    bar_w = 0.35

    expert_auc = [ct_data["results"][c]["expert"]["macro_AUC"] for c in clfs]
    cura_auc = [ct_data["results"][c]["cura"]["macro_AUC"] for c in clfs]
    expert_auc_std = [ct_data["results"][c]["expert"]["macro_AUC_std"] for c in clfs]
    cura_auc_std = [ct_data["results"][c]["cura"]["macro_AUC_std"] for c in clfs]

    ax_d.bar(x_d - bar_w / 2, expert_auc, bar_w, yerr=expert_auc_std,
             color=BLUE, alpha=0.8, label='Expert', capsize=3, edgecolor='white')
    ax_d.bar(x_d + bar_w / 2, cura_auc, bar_w, yerr=cura_auc_std,
             color=ORANGE, alpha=0.8, label='CURA', capsize=3, edgecolor='white')

    for i in range(len(clf_labels)):
        delta = (cura_auc[i] - expert_auc[i]) * 100
        ax_d.text(i, max(expert_auc[i], cura_auc[i]) + expert_auc_std[i] + 0.002,
                  f"Δ={delta:+.2f}pp", ha='center', fontsize=8, fontweight='bold',
                  color=GREEN if delta > 0 else RED)

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(clf_labels, fontsize=10)
    ax_d.set_ylabel("Macro AUC", fontsize=10)
    ax_d.set_ylim(0.93, 1.0)
    ax_d.legend(fontsize=9)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.set_title("(d) CT Macro AUC\nwith Error Bars",
                    fontweight='bold', fontsize=11)

    fig.suptitle("Figure 3: Cross-Experiment CURA System Performance",
                 fontsize=14, fontweight='bold', y=0.96)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Figure 3 saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: VQA-RAD Prediction Transition & Error Analysis
#   (a) Prediction transition matrix (baseline → panel, baseline → debate)
#   (b) Per-sample difficulty spectrum (strip plot)
#   (c) Expert individual accuracy (Doctor vs Professor)
#   (d) Latency-accuracy Pareto frontier
# ═══════════════════════════════════════════════════════════════════════════════

def figure4_prediction_analysis(vqa_results, metadata, output_path):
    fig = plt.figure(figsize=(17, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.30,
                           left=0.06, right=0.97, top=0.92, bottom=0.06)

    modes = ["baseline", "expert_panel", "expert_debate"]
    mode_labels = ["Baseline", "Expert Panel", "Expert Debate"]
    mode_colors = [BLUE, ORANGE, GREEN]

    # Build per-sample prediction lookup
    pred_map = {}
    for mode in modes:
        if mode not in vqa_results:
            continue
        for p in vqa_results[mode]["predictions"]:
            if p["sample_id"] not in pred_map:
                pred_map[p["sample_id"]] = {}
            pred_map[p["sample_id"]][mode] = p

    valid_ids = [sid for sid in sorted(metadata.keys(), key=int)
                 if sid in pred_map and len(pred_map[sid]) == len(modes)]

    # ── Panel (a): Prediction transition matrices ──
    ax_a1 = fig.add_subplot(gs[0, 0])

    # Transition: baseline → expert_panel
    # 2x2 matrix: [baseline_correct/wrong] × [panel_correct/wrong]
    transitions = {}
    for target_mode, target_label in [("expert_panel", "Expert Panel"),
                                       ("expert_debate", "Expert Debate")]:
        mat = np.zeros((2, 2))
        for sid in valid_ids:
            bl = 1 if pred_map[sid]["baseline"]["is_correct"] else 0
            tg = 1 if pred_map[sid][target_mode]["is_correct"] else 0
            mat[1 - bl, 1 - tg] += 1  # flip so correct is top-left
        transitions[target_mode] = mat

    # Draw both transition matrices side by side in one panel
    combined_mat = np.zeros((2, 4))
    combined_mat[:, :2] = transitions["expert_panel"]
    combined_mat[:, 2:] = transitions["expert_debate"]

    # Custom drawing
    cell_labels = [["Correct", "Wrong"], ["Correct", "Wrong"]]
    row_labels = ["BL Correct", "BL Wrong"]

    for offset, (target, title) in enumerate([("expert_panel", "→ Panel"),
                                                ("expert_debate", "→ Debate")]):
        mat = transitions[target]
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                x = offset * 2.5 + j * 1.0
                y = 1 - i
                # Color: green diagonal (maintained/gained), red off-diagonal (lost)
                if i == j:  # diagonal: maintained
                    color = GREEN if i == 0 else RED  # correct→correct or wrong→wrong
                    alpha = 0.3 + 0.4 * (val / max(mat.max(), 1))
                else:  # off-diagonal
                    color = ORANGE if i == 1 else '#C44E52'  # wrong→correct or correct→wrong
                    alpha = 0.3 + 0.4 * (val / max(mat.max(), 1))

                rect = FancyBboxPatch((x - 0.4, y - 0.4), 0.8, 0.8,
                                       boxstyle="round,pad=0.05",
                                       facecolor=color, alpha=alpha,
                                       edgecolor='gray', linewidth=0.5)
                ax_a1.add_patch(rect)
                ax_a1.text(x, y, str(val), ha='center', va='center',
                           fontsize=14, fontweight='bold')

        # Column headers
        ax_a1.text(offset * 2.5 + 0, 1.7, "Correct", ha='center', fontsize=8)
        ax_a1.text(offset * 2.5 + 1, 1.7, "Wrong", ha='center', fontsize=8)
        ax_a1.text(offset * 2.5 + 0.5, 2.1, title, ha='center', fontsize=10, fontweight='bold')

    # Row labels
    ax_a1.text(-0.7, 1, "BL\nCorrect", ha='center', va='center', fontsize=8)
    ax_a1.text(-0.7, 0, "BL\nWrong", ha='center', va='center', fontsize=8)

    ax_a1.set_xlim(-1.2, 5.2)
    ax_a1.set_ylim(-0.8, 2.5)
    ax_a1.axis('off')
    ax_a1.set_title("(a) Prediction Transition Matrices", fontweight='bold', fontsize=11)

    # ── Panel (b): Per-sample difficulty strip plot ──
    ax_b = fig.add_subplot(gs[0, 1])

    # For each sample, compute "difficulty" = fraction of modes that got it wrong
    difficulties = []
    for sid in valid_ids:
        n_wrong = sum(1 for m in modes if not pred_map[sid][m]["is_correct"])
        qtype = metadata[sid].get("answer_type", "CLOSED")
        difficulties.append({"sid": sid, "n_wrong": n_wrong, "qtype": qtype})

    # Sort by difficulty
    difficulties.sort(key=lambda d: (d["n_wrong"], d["qtype"]))

    x_strip = np.arange(len(difficulties))
    for i, d in enumerate(difficulties):
        color = GREEN if d["n_wrong"] == 0 else ORANGE if d["n_wrong"] == 1 else \
                '#E8A838' if d["n_wrong"] == 2 else RED
        marker = 's' if d["qtype"] == "OPEN" else 'o'
        ax_b.scatter(i, d["n_wrong"], color=color, marker=marker, s=30, alpha=0.8,
                     edgecolors='white', linewidth=0.3)

    # Add region annotations
    n0 = sum(1 for d in difficulties if d["n_wrong"] == 0)
    n1 = sum(1 for d in difficulties if d["n_wrong"] == 1)
    n2 = sum(1 for d in difficulties if d["n_wrong"] == 2)
    n3 = sum(1 for d in difficulties if d["n_wrong"] == 3)

    ax_b.axhspan(-0.3, 0.3, alpha=0.05, color=GREEN)
    ax_b.axhspan(0.7, 1.3, alpha=0.05, color=ORANGE)
    ax_b.axhspan(1.7, 2.3, alpha=0.05, color='#E8A838')
    ax_b.axhspan(2.7, 3.3, alpha=0.05, color=RED)

    ax_b.text(len(difficulties) + 2, 0, f"Easy\n({n0})", fontsize=8, color=GREEN,
              fontweight='bold', va='center')
    ax_b.text(len(difficulties) + 2, 1, f"Medium\n({n1})", fontsize=8, color=ORANGE,
              fontweight='bold', va='center')
    ax_b.text(len(difficulties) + 2, 2, f"Hard\n({n2})", fontsize=8, color='#E8A838',
              fontweight='bold', va='center')
    ax_b.text(len(difficulties) + 2, 3, f"Very Hard\n({n3})", fontsize=8, color=RED,
              fontweight='bold', va='center')

    # Legend for markers
    ax_b.scatter([], [], marker='o', color=GRAY, label='Closed (Yes/No)', s=30)
    ax_b.scatter([], [], marker='s', color=GRAY, label='Open (MCQ)', s=30)
    ax_b.legend(loc='upper left', fontsize=8)

    ax_b.set_xlabel("Samples (sorted by difficulty)", fontsize=10)
    ax_b.set_ylabel("# Modes Wrong", fontsize=10)
    ax_b.set_yticks([0, 1, 2, 3])
    ax_b.set_yticklabels(["0/3", "1/3", "2/3", "3/3"])
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.set_title("(b) Sample Difficulty Spectrum", fontweight='bold', fontsize=11)

    # ── Panel (c): Expert individual accuracy (from expert_panel opinions) ──
    ax_c = fig.add_subplot(gs[1, 0])

    if "expert_panel" in vqa_results:
        # Extract individual expert answers from expert opinions
        expert_accs = {"Doctor": {"CLOSED": [0, 0], "OPEN": [0, 0]},
                       "Professor": {"CLOSED": [0, 0], "OPEN": [0, 0]},
                       "Moderator": {"CLOSED": [0, 0], "OPEN": [0, 0]}}

        for pred in vqa_results["expert_panel"]["predictions"]:
            sid = pred["sample_id"]
            if sid not in metadata:
                continue
            qtype = metadata[sid].get("answer_type", "CLOSED")
            gt = pred["ground_truth"]

            # Parse each expert's answer from their response
            for eo in pred.get("expert_opinions", []):
                name = eo.get("expert_name", "Unknown")
                response = eo.get("response", "")
                # Try to extract answer from [[X]] pattern
                match = re.search(r'\[\[([A-D])\]\]', response)
                if match and name in expert_accs:
                    expert_answer = match.group(1)
                    expert_accs[name][qtype][1] += 1  # total
                    if expert_answer == gt:
                        expert_accs[name][qtype][0] += 1  # correct

            # Moderator = final prediction
            expert_accs["Moderator"][qtype][1] += 1
            if pred["is_correct"]:
                expert_accs["Moderator"][qtype][0] += 1

        # Plot grouped bar chart: experts × question types
        expert_names = ["Doctor", "Professor", "Moderator"]
        x_e = np.arange(len(expert_names))
        bar_w = 0.25

        for qi, qtype in enumerate(["CLOSED", "OPEN", "Overall"]):
            accs = []
            for name in expert_names:
                if qtype == "Overall":
                    c = expert_accs[name]["CLOSED"][0] + expert_accs[name]["OPEN"][0]
                    t = expert_accs[name]["CLOSED"][1] + expert_accs[name]["OPEN"][1]
                else:
                    c = expert_accs[name][qtype][0]
                    t = expert_accs[name][qtype][1]
                accs.append(c / t * 100 if t > 0 else 0)

            color = [BLUE, ORANGE, GREEN][qi]
            label = ["Closed", "Open", "Overall"][qi]
            bars = ax_c.bar(x_e + (qi - 1) * bar_w, accs, bar_w,
                             color=color, label=label, edgecolor='white')
            for bar, acc in zip(bars, accs):
                if acc > 0:
                    ax_c.text(bar.get_x() + bar.get_width() / 2,
                              bar.get_height() + 0.5,
                              f"{acc:.0f}", ha='center', fontsize=7, fontweight='bold')

        ax_c.set_xticks(x_e)
        ax_c.set_xticklabels(expert_names, fontsize=10)
        ax_c.set_ylabel("Accuracy (%)", fontsize=10)
        ax_c.set_ylim(0, 110)
        ax_c.legend(fontsize=9, loc='lower right')
        ax_c.spines['top'].set_visible(False)
        ax_c.spines['right'].set_visible(False)

    ax_c.set_title("(c) Individual Expert Accuracy (Panel Mode)",
                    fontweight='bold', fontsize=11)

    # ── Panel (d): Latency-accuracy Pareto frontier with all 3 modes ──
    ax_d = fig.add_subplot(gs[1, 1])

    # Per-sample scatter: x=latency, y=cumulative accuracy at that latency
    for mi, mode in enumerate(modes):
        if mode not in vqa_results:
            continue
        preds = vqa_results[mode]["predictions"]

        # Sort by latency, compute running accuracy
        sorted_preds = sorted(preds, key=lambda p: p["latency_ms"])
        latencies = [p["latency_ms"] / 1000 for p in sorted_preds]
        cum_correct = np.cumsum([1 if p["is_correct"] else 0 for p in sorted_preds])
        cum_acc = cum_correct / np.arange(1, len(sorted_preds) + 1) * 100

        ax_d.plot(latencies, cum_acc, '-', color=mode_colors[mi],
                  linewidth=2, label=mode_labels[mi], alpha=0.9)

        # Mark final accuracy
        ax_d.plot(latencies[-1], cum_acc[-1], 'o', color=mode_colors[mi],
                  markersize=8, zorder=5)
        ax_d.annotate(f"{cum_acc[-1]:.1f}%",
                      (latencies[-1], cum_acc[-1]),
                      textcoords="offset points", xytext=(8, 3),
                      fontsize=9, fontweight='bold', color=mode_colors[mi])

    ax_d.set_xlabel("Per-Sample Latency (seconds, sorted)", fontsize=10)
    ax_d.set_ylabel("Cumulative Accuracy (%)", fontsize=10)
    ax_d.legend(fontsize=9)
    ax_d.grid(alpha=0.2)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.set_title("(d) Cumulative Accuracy Curve (sorted by latency)",
                    fontweight='bold', fontsize=11)

    fig.suptitle("Figure 4: VQA-RAD Prediction Analysis & Error Decomposition",
                 fontsize=14, fontweight='bold', y=0.97)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Figure 4 saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Generating Complex Publication Figures")
    print("(Publication style)")
    print("=" * 60)

    vqa_results, metadata = load_vqa_data()
    ct_data = load_ct_data()
    print(f"VQA-RAD: {len(vqa_results)} modes, {len(metadata)} samples")
    print(f"CT: {len(ct_data['class_names'])} organs, {len(ct_data['config']['classifiers'])} classifiers")

    output_dir = VQA_DIR

    # Figure 1
    figure1_consensus_analysis(
        vqa_results, metadata,
        output_dir / "fig1_consensus_analysis.png"
    )

    # Figure 2
    figure2_ct_organ_landscape(
        ct_data,
        output_dir / "fig2_ct_organ_landscape.png"
    )

    # Figure 3
    figure3_cross_experiment_profile(
        vqa_results, metadata, ct_data,
        output_dir / "fig3_cross_experiment_profile.png"
    )

    # Figure 4
    figure4_prediction_analysis(
        vqa_results, metadata,
        output_dir / "fig4_prediction_analysis.png"
    )

    print(f"\nAll 4 complex figures saved to {output_dir}")


if __name__ == "__main__":
    main()
