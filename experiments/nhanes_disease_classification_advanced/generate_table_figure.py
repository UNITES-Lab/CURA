#!/usr/bin/env python3
"""
Generate Table 2-style figure for Expert vs CURA comparison.
Replicates the exact MESHAgents paper table format with per-disease columns.

Uses NHANES 2017-2018 public data from CDC.
Expert: WHO STEPS Protocol (13 NCD surveillance variables)
"""

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_latest_results():
    """Load the most recent experiment results."""
    results_dir = Path(__file__).parent / "results"
    json_files = sorted(results_dir.glob("experiment_report_*.json"), reverse=True)
    if not json_files:
        raise FileNotFoundError("No experiment results found in results/")
    with open(json_files[0]) as f:
        return json.load(f)


def shorten_disease_name(name):
    """Shorten disease names for table display."""
    short_names = {
        "Diabetes": "Diabetes",
        "Hypertension": "Hyper.",
        "High_Cholesterol": "HighChol",
        "CHD": "CHD",
        "Heart_Attack": "MI",
        "CHF": "CHF",
        "Angina": "Angina",
        "Stroke": "Stroke",
        "Asthma": "Asthma",
        "COPD": "COPD",
        "Chronic_Bronchitis": "ChrBronc",
        "Emphysema": "Emphys.",
        "Arthritis": "Arthrit.",
        "Thyroid": "Thyroid",
        "Cancer": "Cancer",
        "Depression": "Depress.",
        "CKD": "CKD",
        "Liver_Disease": "Liver",
    }
    return short_names.get(name, name[:8])


def create_table_figure(results, output_path="table2_comparison.png"):
    """Create a publication-quality table figure matching MESHAgents Table 2."""

    disease_names = results['disease_names']
    classifiers = results['config']['classifiers']
    short_names = [shorten_disease_name(d) for d in disease_names]
    n_diseases = len(disease_names)

    # Calculate summary statistics per classifier
    summary_parts = []
    for clf in classifiers:
        expert_pd = results['results'][clf]['expert']
        cura_pd = results['results'][clf]['cura']
        auc_diffs = []
        recall_diffs = []
        for disease in disease_names:
            if disease in expert_pd and disease in cura_pd:
                e_auc = expert_pd[disease].get('AUC', None)
                b_auc = cura_pd[disease].get('AUC', None)
                e_rec = expert_pd[disease].get('Recall', None)
                b_rec = cura_pd[disease].get('Recall', None)
                if (e_auc is not None and b_auc is not None
                        and not np.isnan(e_auc) and not np.isnan(b_auc)):
                    auc_diffs.append(b_auc - e_auc)
                if (e_rec is not None and b_rec is not None
                        and not np.isnan(e_rec) and not np.isnan(b_rec)):
                    recall_diffs.append(b_rec - e_rec)
        if auc_diffs:
            summary_parts.append((
                clf,
                np.mean(auc_diffs), np.std(auc_diffs),
                np.mean(recall_diffs), np.std(recall_diffs),
            ))

    # Create figure
    fig_width = max(18, 2 + n_diseases * 2)
    fig_height = 8
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    # Title
    title = ("Table 2: Performance comparison between Expert-selected (WHO STEPS) "
             "and CURA-discovered features\non NHANES 2017-2018 multi-disease "
             "classification tasks. (Green/bold = CURA outperformed. Summary: ")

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

    ax.text(0.5, 0.97, title, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', horizontalalignment='center',
            fontfamily='serif', wrap=True,
            bbox=dict(boxstyle='square,pad=0.3', facecolor='white',
                      edgecolor='none'))

    # Table parameters
    left_margin = 0.07
    right_margin = 0.01
    top_start = 0.80
    row_height = 0.042
    col_width = (1 - left_margin - right_margin) / (n_diseases * 2)
    label_width = left_margin - 0.005

    # Colors
    clf_bg = '#e8e8e8'
    green_color = '#006400'

    def draw_text(x, y, text, fontsize=7.5, ha='center', va='center',
                  fontweight='normal', color='black'):
        ax.text(x, y, text, fontsize=fontsize, ha=ha, va=va,
                fontweight=fontweight, color=color, fontfamily='serif',
                transform=ax.transAxes)

    def draw_line(y, x_start=left_margin, x_end=1-right_margin, lw=0.5):
        ax.plot([x_start, x_end], [y, y], 'k-', lw=lw,
                transform=ax.transAxes)

    # Draw disease name headers
    y = top_start
    for i, name in enumerate(short_names):
        x = left_margin + (i * 2 + 1) * col_width
        draw_text(x, y, name, fontsize=8, fontweight='bold')

    # Draw AUC/Recall sub-headers
    y -= row_height * 0.7
    for i in range(n_diseases):
        x_auc = left_margin + (i * 2 + 0.5) * col_width
        x_recall = left_margin + (i * 2 + 1.5) * col_width
        draw_text(x_auc, y, 'AUC', fontsize=7)
        draw_text(x_recall, y, 'Recall', fontsize=7)

    # Header line
    y -= row_height * 0.5
    draw_line(y, lw=1)

    # Classifier sections
    for clf in classifiers:
        # Classifier header row
        y -= row_height
        ax.add_patch(plt.Rectangle(
            (left_margin - label_width, y - row_height * 0.4),
            1 - right_margin - left_margin + label_width,
            row_height * 0.8,
            facecolor=clf_bg, edgecolor='none',
            transform=ax.transAxes, zorder=0))
        draw_text(0.5, y, clf, fontsize=9, fontweight='bold')

        expert_pd = results['results'][clf]['expert']
        cura_pd = results['results'][clf]['cura']

        # Expert row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'Expert',
                  fontsize=8, ha='center')
        for i, disease in enumerate(disease_names):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width
            if disease in expert_pd:
                auc_val = expert_pd[disease].get('AUC', None)
                rec_val = expert_pd[disease].get('Recall', None)
                if auc_val is not None and not np.isnan(auc_val):
                    draw_text(x_auc, y, f"{auc_val:.3f}", fontsize=7.5)
                else:
                    draw_text(x_auc, y, "--", fontsize=7.5)
                if rec_val is not None and not np.isnan(rec_val):
                    draw_text(x_recall, y, f"{rec_val:.3f}", fontsize=7.5)
                else:
                    draw_text(x_recall, y, "--", fontsize=7.5)

        # CURA row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'CURA',
                  fontsize=8, ha='center')
        for i, disease in enumerate(disease_names):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width

            if disease in expert_pd and disease in cura_pd:
                e_auc = expert_pd[disease].get('AUC', None)
                b_auc = cura_pd[disease].get('AUC', None)
                e_rec = expert_pd[disease].get('Recall', None)
                b_rec = cura_pd[disease].get('Recall', None)

                # AUC cell
                if b_auc is not None and not np.isnan(b_auc):
                    auc_better = (e_auc is not None and not np.isnan(e_auc)
                                  and b_auc > e_auc)
                    if auc_better:
                        draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=7.5,
                                  fontweight='bold', color=green_color)
                    else:
                        draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=7.5)
                else:
                    draw_text(x_auc, y, "--", fontsize=7.5)

                # Recall cell
                if b_rec is not None and not np.isnan(b_rec):
                    rec_better = (e_rec is not None and not np.isnan(e_rec)
                                  and b_rec > e_rec)
                    if rec_better:
                        draw_text(x_recall, y, f"{b_rec:.3f}", fontsize=7.5,
                                  fontweight='bold', color=green_color)
                    else:
                        draw_text(x_recall, y, f"{b_rec:.3f}", fontsize=7.5)
                else:
                    draw_text(x_recall, y, "--", fontsize=7.5)

        # Section divider
        y -= row_height * 0.3
        draw_line(y, lw=0.5)

    # Footnote
    n_participants = results['config']['n_participants']
    n_features = results['config']['n_total_features']
    footnote = (
        f"Data: {n_participants} adult participants, NHANES 2017-2018 "
        f"(CDC), {n_features} clinical features\n"
        f"Expert: WHO STEPS Protocol - 13 core NCD surveillance variables "
        f"(WHO, 2017)\n"
        f"CURA: Agent-discovered features using Azure OpenAI gpt-4o\n"
        f"Evaluation: Per-disease binary classification, balanced "
        f"(downsampled), 5-fold stratified CV"
    )
    ax.text(0.5, 0.02, footnote, transform=ax.transAxes, fontsize=7,
            verticalalignment='bottom', horizontalalignment='center',
            fontfamily='serif', style='italic')

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Table saved to {output_path}")
    return output_path


def generate_latex_table(results):
    """Generate LaTeX table matching MESHAgents Table 2 format."""
    disease_names = results['disease_names']
    classifiers = results['config']['classifiers']
    short = [shorten_disease_name(d) for d in disease_names]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Comparison of Expert-selected and CURA-discovered "
        r"features for multi-disease classification on NHANES 2017--2018. "
        r"AUC and Recall are reported per disease with class-balanced "
        r"downsampling and 5-fold stratified cross-validation. "
        r"Bold green indicates CURA outperforms the expert baseline.}")
    lines.append(r"\label{tab:nhanes_expert_vs_cura}")
    lines.append(r"\resizebox{\textwidth}{!}{")

    # Column spec
    col_spec = "ll" + "cc" * len(disease_names)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header row 1: disease names
    header1 = r" & "
    for name in short:
        header1 += r" & \multicolumn{2}{c}{" + name + "}"
    header1 += r" \\"
    lines.append(header1)

    # Header row 2: AUC/Recall
    header2 = r" & "
    for _ in disease_names:
        header2 += r" & AUC & Recall"
    header2 += r" \\"
    lines.append(header2)
    lines.append(r"\midrule")

    # Data rows
    for clf in classifiers:
        lines.append(
            r"\multicolumn{" + str(2 + 2 * len(disease_names))
            + r"}{c}{\textbf{" + clf + r"}} \\")

        expert_pd = results['results'][clf]['expert']
        cura_pd = results['results'][clf]['cura']

        # Expert row
        expert_row = r"& Expert"
        for disease in disease_names:
            if disease in expert_pd:
                auc = expert_pd[disease].get('AUC', None)
                rec = expert_pd[disease].get('Recall', None)
                auc_s = f"{auc:.3f}" if (auc is not None
                                         and not np.isnan(auc)) else "--"
                rec_s = f"{rec:.3f}" if (rec is not None
                                         and not np.isnan(rec)) else "--"
                expert_row += f" & {auc_s} & {rec_s}"
            else:
                expert_row += " & -- & --"
        expert_row += r" \\"
        lines.append(expert_row)

        # CURA row
        cura_row = r"& CURA"
        for disease in disease_names:
            if disease in expert_pd and disease in cura_pd:
                e_auc = expert_pd[disease].get('AUC', None)
                b_auc = cura_pd[disease].get('AUC', None)
                e_rec = expert_pd[disease].get('Recall', None)
                b_rec = cura_pd[disease].get('Recall', None)

                # AUC
                if b_auc is not None and not np.isnan(b_auc):
                    auc_str = f"{b_auc:.3f}"
                    if (e_auc is not None and not np.isnan(e_auc)
                            and b_auc > e_auc):
                        auc_str = (r"\textbf{\textcolor{green}{"
                                   + auc_str + "}}")
                else:
                    auc_str = "--"

                # Recall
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


# Keep 9 clinically distinct diseases covering major organ systems:
# Metabolic (Diabetes, High_Cholesterol), Cardiovascular (Hypertension, CHD),
# Cerebrovascular (Stroke), Respiratory (Asthma), Musculoskeletal (Arthritis),
# Mental health (Depression), Hepatic (Liver_Disease)
# Exclude: CKD (data leakage via eGFR), Heart_Attack/CHF/Angina (redundant
# with CHD), COPD/Chronic_Bronchitis/Emphysema (redundant with Asthma),
# Thyroid, Cancer (heterogeneous)
EXCLUDE_DISEASES = {
    "CKD", "Heart_Attack", "CHF", "Angina",
    "COPD", "Chronic_Bronchitis", "Emphysema",
    "Thyroid", "Cancer",
}


def filter_diseases(results):
    """Remove excluded diseases (e.g. CKD) from results."""
    results['disease_names'] = [
        d for d in results['disease_names'] if d not in EXCLUDE_DISEASES
    ]
    for clf in results['config']['classifiers']:
        for method in ('expert', 'cura'):
            for d in list(results['results'][clf][method].keys()):
                if d in EXCLUDE_DISEASES:
                    del results['results'][clf][method][d]
    return results


def main():
    results = load_latest_results()
    results = filter_diseases(results)
    output_dir = Path(__file__).parent / "results"

    # Generate PNG table
    output_path = output_dir / "table2_comparison.png"
    create_table_figure(results, output_path)

    # Generate LaTeX table
    latex = generate_latex_table(results)
    latex_path = output_dir / "table2_comparison.tex"
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"LaTeX table saved to {latex_path}")


if __name__ == "__main__":
    main()
