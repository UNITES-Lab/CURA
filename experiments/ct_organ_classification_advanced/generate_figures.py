#!/usr/bin/env python3
"""
Generate 4 publication-quality figures for CT Organ Classification experiment.

Figure 1: Performance comparison table (PNG + LaTeX) — MESHAgents Table 2 style
Figure 2: Sample CT images grid — example images per organ class
Figure 3: t-SNE comparison — Expert vs CURA feature space visualization
Figure 4: Feature category radar — radiomics category distribution
"""

import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from data_loader import FEATURE_CATEGORIES, ORGAN_CLASSES


def load_latest_results():
    """Load the most recent experiment results."""
    results_dir = Path(__file__).parent / "results"
    json_files = sorted(results_dir.glob("experiment_report_*.json"),
                        reverse=True)
    if not json_files:
        raise FileNotFoundError("No experiment results found in results/")
    with open(json_files[0]) as f:
        return json.load(f)


def shorten_organ_name(name):
    """Shorten organ names for table display."""
    short_names = {
        'bladder': 'Bladder', 'femur-left': 'Fem-L',
        'femur-right': 'Fem-R', 'heart': 'Heart',
        'kidney-left': 'Kid-L', 'kidney-right': 'Kid-R',
        'liver': 'Liver', 'lung-left': 'Lung-L',
        'lung-right': 'Lung-R', 'pancreas': 'Panc.',
        'spleen': 'Spleen',
    }
    return short_names.get(name, name[:7])


# ── Figure 1: Performance Comparison Table ──────────────────────────────

def create_table_figure(results, output_path):
    """Create a publication-quality table figure matching MESHAgents Table 2."""
    class_names = results['class_names']
    organ_ids = sorted(class_names.keys(), key=lambda k: int(k))
    organ_names = [class_names[k] for k in organ_ids]
    short_names = [shorten_organ_name(n) for n in organ_names]
    classifiers = results['config']['classifiers']
    n_organs = len(organ_names)

    # Summary statistics
    summary_parts = []
    for clf in classifiers:
        expert_pc = results['results'][clf]['expert']['per_class']
        cura_pc = results['results'][clf]['cura']['per_class']
        auc_diffs, rec_diffs = [], []
        for organ in organ_names:
            if organ in expert_pc and organ in cura_pc:
                e_auc = expert_pc[organ].get('AUC')
                b_auc = cura_pc[organ].get('AUC')
                e_rec = expert_pc[organ].get('Recall')
                b_rec = cura_pc[organ].get('Recall')
                if (e_auc is not None and b_auc is not None
                        and not np.isnan(e_auc) and not np.isnan(b_auc)):
                    auc_diffs.append(b_auc - e_auc)
                if (e_rec is not None and b_rec is not None
                        and not np.isnan(e_rec) and not np.isnan(b_rec)):
                    rec_diffs.append(b_rec - e_rec)
        if auc_diffs:
            summary_parts.append((
                clf, np.mean(auc_diffs), np.std(auc_diffs),
                np.mean(rec_diffs), np.std(rec_diffs),
            ))

    # Create figure
    fig_width = max(20, 2 + n_organs * 2)
    fig_height = 8
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    # Title
    title = ("Table 3: Performance comparison between Expert-selected "
             "(IBSI Standard) and CURA-discovered radiomics features\n"
             "on abdominal CT organ classification (OrganAMNIST). "
             "(Green/bold = CURA outperformed. Summary: ")
    for i, (clf, auc_m, auc_s, rec_m, rec_s) in enumerate(summary_parts):
        if i == 0:
            title += f"For {clf}, "
        else:
            title += f"for {clf}, "
        title += (f"$\\overline{{AUC}}$ = {auc_m:+.3f}"
                  f"$_{{\\pm{auc_s:.3f}}}$ and "
                  f"$\\overline{{Recall}}$ = {rec_m:+.3f}"
                  f"$_{{\\pm{rec_s:.3f}}}$")
        if i < len(summary_parts) - 1:
            title += "; "
        else:
            title += ".)"

    ax.text(0.5, 0.97, title, transform=ax.transAxes, fontsize=7.5,
            verticalalignment='top', horizontalalignment='center',
            fontfamily='serif', wrap=True,
            bbox=dict(boxstyle='square,pad=0.3', facecolor='white',
                      edgecolor='none'))

    # Table parameters
    left_margin = 0.06
    right_margin = 0.01
    top_start = 0.80
    row_height = 0.042
    col_width = (1 - left_margin - right_margin) / (n_organs * 2)
    label_width = left_margin - 0.005

    clf_bg = '#e8e8e8'
    green_color = '#006400'

    def draw_text(x, y, text, fontsize=7, ha='center', va='center',
                  fontweight='normal', color='black'):
        ax.text(x, y, text, fontsize=fontsize, ha=ha, va=va,
                fontweight=fontweight, color=color, fontfamily='serif',
                transform=ax.transAxes)

    def draw_line(y, x_start=left_margin, x_end=1 - right_margin, lw=0.5):
        ax.plot([x_start, x_end], [y, y], 'k-', lw=lw,
                transform=ax.transAxes)

    # Disease name headers
    y = top_start
    for i, name in enumerate(short_names):
        x = left_margin + (i * 2 + 1) * col_width
        draw_text(x, y, name, fontsize=7.5, fontweight='bold')

    y -= row_height * 0.7
    for i in range(n_organs):
        x_auc = left_margin + (i * 2 + 0.5) * col_width
        x_recall = left_margin + (i * 2 + 1.5) * col_width
        draw_text(x_auc, y, 'AUC', fontsize=6.5)
        draw_text(x_recall, y, 'Recall', fontsize=6.5)

    y -= row_height * 0.5
    draw_line(y, lw=1)

    # Classifier sections
    for clf in classifiers:
        y -= row_height
        ax.add_patch(plt.Rectangle(
            (left_margin - label_width, y - row_height * 0.4),
            1 - right_margin - left_margin + label_width,
            row_height * 0.8,
            facecolor=clf_bg, edgecolor='none',
            transform=ax.transAxes, zorder=0))
        draw_text(0.5, y, clf, fontsize=8.5, fontweight='bold')

        expert_pc = results['results'][clf]['expert']['per_class']
        cura_pc = results['results'][clf]['cura']['per_class']

        # Expert row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'Expert',
                  fontsize=7, ha='center')
        for i, organ in enumerate(organ_names):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width
            if organ in expert_pc:
                auc = expert_pc[organ].get('AUC')
                rec = expert_pc[organ].get('Recall')
                if auc is not None and not np.isnan(auc):
                    draw_text(x_auc, y, f"{auc:.3f}", fontsize=7)
                else:
                    draw_text(x_auc, y, "--", fontsize=7)
                if rec is not None and not np.isnan(rec):
                    draw_text(x_recall, y, f"{rec:.3f}", fontsize=7)
                else:
                    draw_text(x_recall, y, "--", fontsize=7)

        # CURA row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'CURA',
                  fontsize=7, ha='center')
        for i, organ in enumerate(organ_names):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width

            if organ in expert_pc and organ in cura_pc:
                e_auc = expert_pc[organ].get('AUC')
                b_auc = cura_pc[organ].get('AUC')
                e_rec = expert_pc[organ].get('Recall')
                b_rec = cura_pc[organ].get('Recall')

                if b_auc is not None and not np.isnan(b_auc):
                    better = (e_auc is not None and not np.isnan(e_auc)
                              and b_auc > e_auc)
                    if better:
                        draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=7,
                                  fontweight='bold', color=green_color)
                    else:
                        draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=7)
                else:
                    draw_text(x_auc, y, "--", fontsize=7)

                if b_rec is not None and not np.isnan(b_rec):
                    better = (e_rec is not None and not np.isnan(e_rec)
                              and b_rec > e_rec)
                    if better:
                        draw_text(x_recall, y, f"{b_rec:.3f}", fontsize=7,
                                  fontweight='bold', color=green_color)
                    else:
                        draw_text(x_recall, y, f"{b_rec:.3f}", fontsize=7)
                else:
                    draw_text(x_recall, y, "--", fontsize=7)

        y -= row_height * 0.3
        draw_line(y, lw=0.5)

    # Footnote
    n_images = results['config']['n_images']
    footnote = (
        f"Data: {n_images} abdominal CT images, OrganAMNIST "
        f"(MedMNIST v2, Xu et al. 2023)\n"
        f"Expert: IBSI Standard Radiomics — 15 features "
        f"(Zwanenburg et al., Radiology 2020)\n"
        f"CURA: Advanced Pipeline (A1 + ExpertPanel + ToM + Voting) "
        f"using Azure OpenAI gpt-4o\n"
        f"Evaluation: 11-class organ classification, "
        f"5-fold stratified CV"
    )
    ax.text(0.5, 0.02, footnote, transform=ax.transAxes, fontsize=6.5,
            verticalalignment='bottom', horizontalalignment='center',
            fontfamily='serif', style='italic')

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Table saved to {output_path}")


def generate_latex_table(results):
    """Generate LaTeX table."""
    class_names = results['class_names']
    organ_ids = sorted(class_names.keys(), key=lambda k: int(k))
    organ_names = [class_names[k] for k in organ_ids]
    short = [shorten_organ_name(n) for n in organ_names]
    classifiers = results['config']['classifiers']

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Comparison of Expert-selected and "
        r"CURA-discovered radiomics features for abdominal CT organ "
        r"classification on OrganAMNIST. Per-class AUC and Recall are "
        r"reported with 5-fold stratified cross-validation. "
        r"Bold green indicates CURA outperforms the expert baseline.}")
    lines.append(r"\label{tab:ct_expert_vs_cura}")
    lines.append(r"\resizebox{\textwidth}{!}{")

    col_spec = "ll" + "cc" * len(organ_names)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header row 1
    header1 = r" & "
    for name in short:
        header1 += r" & \multicolumn{2}{c}{" + name + "}"
    header1 += r" \\"
    lines.append(header1)

    # Header row 2
    header2 = r" & "
    for _ in organ_names:
        header2 += r" & AUC & Recall"
    header2 += r" \\"
    lines.append(header2)
    lines.append(r"\midrule")

    for clf in classifiers:
        lines.append(
            r"\multicolumn{" + str(2 + 2 * len(organ_names))
            + r"}{c}{\textbf{" + clf + r"}} \\")

        expert_pc = results['results'][clf]['expert']['per_class']
        cura_pc = results['results'][clf]['cura']['per_class']

        # Expert row
        expert_row = r"& Expert"
        for organ in organ_names:
            if organ in expert_pc:
                auc = expert_pc[organ].get('AUC')
                rec = expert_pc[organ].get('Recall')
                auc_s = (f"{auc:.3f}" if auc is not None
                         and not np.isnan(auc) else "--")
                rec_s = (f"{rec:.3f}" if rec is not None
                         and not np.isnan(rec) else "--")
                expert_row += f" & {auc_s} & {rec_s}"
            else:
                expert_row += " & -- & --"
        expert_row += r" \\"
        lines.append(expert_row)

        # CURA row
        cura_row = r"& CURA"
        for organ in organ_names:
            if organ in expert_pc and organ in cura_pc:
                e_auc = expert_pc[organ].get('AUC')
                b_auc = cura_pc[organ].get('AUC')
                e_rec = expert_pc[organ].get('Recall')
                b_rec = cura_pc[organ].get('Recall')

                if b_auc is not None and not np.isnan(b_auc):
                    auc_str = f"{b_auc:.3f}"
                    if (e_auc is not None and not np.isnan(e_auc)
                            and b_auc > e_auc):
                        auc_str = (r"\textbf{\textcolor{green}{"
                                   + auc_str + "}}")
                else:
                    auc_str = "--"

                if b_rec is not None and not np.isnan(b_rec):
                    rec_str = f"{b_rec:.3f}"
                    if (e_rec is not None and not np.isnan(e_rec)
                            and b_rec > e_rec):
                        rec_str = (r"\textbf{\textcolor{green}{"
                                   + rec_str + "}}")
                else:
                    rec_str = "--"

                cura_row += f" & {auc_str} & {rec_str}"
            else:
                cura_row += " & -- & --"
        cura_row += r" \\"
        lines.append(cura_row)

        if clf != classifiers[-1]:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


# ── Figure 2: Sample CT Images Grid ─────────────────────────────────────

def create_sample_images_figure(results, output_path):
    """Create a grid of sample CT images from each organ class."""
    from data_loader import load_dataset

    data = load_dataset()
    images = data['images']
    labels = data['y']
    class_names = data['class_names']

    n_classes = len(class_names)
    n_samples_per_class = 3
    rng = np.random.RandomState(42)

    fig, axes = plt.subplots(n_samples_per_class, n_classes,
                             figsize=(n_classes * 1.5, n_samples_per_class * 1.8))

    for cls_id in sorted(class_names.keys()):
        cls_mask = labels == cls_id
        cls_indices = np.where(cls_mask)[0]
        selected = rng.choice(cls_indices, n_samples_per_class, replace=False)

        for row, idx in enumerate(selected):
            img = images[idx]
            if img.ndim == 3:
                img = img[:, :, 0]
            ax = axes[row, cls_id]
            ax.imshow(img, cmap='gray', interpolation='nearest')
            ax.axis('off')

            if row == 0:
                ax.set_title(shorten_organ_name(class_names[cls_id]),
                             fontsize=9, fontweight='bold', fontfamily='serif')

    plt.suptitle("Sample Abdominal CT Images per Organ Class (OrganAMNIST)",
                 fontsize=12, fontfamily='serif', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Sample images saved to {output_path}")


# ── Figure 3: t-SNE Comparison ──────────────────────────────────────────

def create_tsne_figure(results, output_path):
    """Create side-by-side t-SNE visualizations of Expert vs CURA features."""
    from sklearn.manifold import TSNE
    from data_loader import load_dataset

    data = load_dataset()
    X = data['X']
    y = data['y']
    class_names = data['class_names']
    feature_names = data['feature_names']

    expert_features = results['features']['expert']
    cura_features = results['features']['cura']

    expert_idx = [feature_names.index(f) for f in expert_features
                  if f in feature_names]
    cura_idx = [feature_names.index(f) for f in cura_features
                  if f in feature_names]

    # Subsample for t-SNE (stratified, ~3000 points)
    rng = np.random.RandomState(42)
    n_per_class = 300
    sample_idx = []
    for cls_id in sorted(class_names.keys()):
        cls_mask = np.where(y == cls_id)[0]
        n_take = min(n_per_class, len(cls_mask))
        sample_idx.extend(rng.choice(cls_mask, n_take, replace=False))
    sample_idx = np.array(sample_idx)

    X_sample = X[sample_idx]
    y_sample = y[sample_idx]

    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler_e = StandardScaler()
    scaler_b = StandardScaler()
    X_expert = scaler_e.fit_transform(X_sample[:, expert_idx])
    X_cura = scaler_b.fit_transform(X_sample[:, cura_idx])

    # t-SNE
    print("  Computing t-SNE for Expert features...")
    tsne_e = TSNE(n_components=2, random_state=42, perplexity=30,
                  max_iter=1000)
    Z_expert = tsne_e.fit_transform(X_expert)

    print("  Computing t-SNE for CURA features...")
    tsne_b = TSNE(n_components=2, random_state=42, perplexity=30,
                  max_iter=1000)
    Z_cura = tsne_b.fit_transform(X_cura)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    colors = plt.cm.tab20(np.linspace(0, 1, len(class_names)))
    organ_order = sorted(class_names.keys())

    for cls_id in organ_order:
        mask = y_sample == cls_id
        label = shorten_organ_name(class_names[cls_id])
        ax1.scatter(Z_expert[mask, 0], Z_expert[mask, 1],
                    c=[colors[cls_id]], s=8, alpha=0.6, label=label)
        ax2.scatter(Z_cura[mask, 0], Z_cura[mask, 1],
                    c=[colors[cls_id]], s=8, alpha=0.6, label=label)

    ax1.set_title("Expert Features (IBSI Standard)",
                  fontsize=12, fontweight='bold', fontfamily='serif')
    ax2.set_title("CURA Features (Agent-Selected)",
                  fontsize=12, fontweight='bold', fontfamily='serif')

    for ax in [ax1, ax2]:
        ax.set_xlabel("t-SNE 1", fontfamily='serif')
        ax.set_ylabel("t-SNE 2", fontfamily='serif')
        ax.tick_params(labelsize=8)

    # Shared legend
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=6,
               fontsize=8, frameon=True, prop={'family': 'serif'},
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("t-SNE Visualization: Expert vs CURA Feature Spaces",
                 fontsize=14, fontweight='bold', fontfamily='serif', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  t-SNE figure saved to {output_path}")


# ── Figure 4: Feature Category Radar ────────────────────────────────────

def create_radar_figure(results, output_path):
    """Create radar chart comparing feature category distribution."""
    expert_features = results['features']['expert']
    cura_features = results['features']['cura']

    expert_cats = results['features'].get('expert_categories', {})
    cura_cats = results['features'].get('cura_categories', {})

    # If categories not in results, compute them
    if not expert_cats:
        for cat_name, cat_feats in FEATURE_CATEGORIES.items():
            cat_set = set(cat_feats)
            expert_cats[cat_name] = sum(1 for f in expert_features
                                        if f in cat_set)
            cura_cats[cat_name] = sum(1 for f in cura_features
                                        if f in cat_set)

    categories = list(FEATURE_CATEGORIES.keys())
    n_cats = len(categories)
    max_per_cat = [len(FEATURE_CATEGORIES[c]) for c in categories]

    # Normalize to fraction of available features per category
    expert_vals = [expert_cats.get(c, 0) / max_per_cat[i]
                   for i, c in enumerate(categories)]
    cura_vals = [cura_cats.get(c, 0) / max_per_cat[i]
                   for i, c in enumerate(categories)]

    # Radar chart
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    expert_vals_plot = expert_vals + [expert_vals[0]]
    cura_vals_plot = cura_vals + [cura_vals[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.plot(angles, expert_vals_plot, 'o-', linewidth=2, color='#2196F3',
            label='Expert (IBSI)', markersize=8)
    ax.fill(angles, expert_vals_plot, alpha=0.15, color='#2196F3')

    ax.plot(angles, cura_vals_plot, 's-', linewidth=2, color='#FF5722',
            label='CURA (Agent)', markersize=8)
    ax.fill(angles, cura_vals_plot, alpha=0.15, color='#FF5722')

    # Labels with counts
    labels_with_counts = []
    for i, cat in enumerate(categories):
        e_count = expert_cats.get(cat, 0)
        b_count = cura_cats.get(cat, 0)
        total = max_per_cat[i]
        labels_with_counts.append(
            f"{cat}\n(E:{e_count}/{total}, B:{b_count}/{total})"
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels_with_counts, fontsize=9, fontfamily='serif')
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['25%', '50%', '75%', '100%'], fontsize=8)
    ax.yaxis.set_label_position("right")

    ax.set_title("Feature Category Coverage:\nExpert (IBSI) vs CURA",
                 fontsize=14, fontweight='bold', fontfamily='serif',
                 pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1),
              fontsize=10, prop={'family': 'serif'})

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Radar chart saved to {output_path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    results = load_latest_results()
    output_dir = Path(__file__).parent / "results"

    print("Generating figures...")

    # Figure 1: Table
    print("\n[Figure 1] Performance comparison table")
    create_table_figure(results, output_dir / "table3_comparison.png")

    # LaTeX table
    latex = generate_latex_table(results)
    latex_path = output_dir / "table3_comparison.tex"
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"  LaTeX table saved to {latex_path}")

    # Figure 2: Sample images
    print("\n[Figure 2] Sample CT images")
    create_sample_images_figure(results, output_dir / "sample_ct_images.png")

    # Figure 3: t-SNE
    print("\n[Figure 3] t-SNE comparison")
    create_tsne_figure(results, output_dir / "tsne_comparison.png")

    # Figure 4: Feature radar
    print("\n[Figure 4] Feature category radar")
    create_radar_figure(results, output_dir / "feature_category_radar.png")

    print("\nAll figures generated.")


if __name__ == "__main__":
    main()
