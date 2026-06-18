#!/usr/bin/env python3
"""
Generate Table 2-style figure for Expert vs CURA comparison.
Replicates the exact MESHAgents paper table format.

Uses REAL patient data from Phenopacket-Store.
Expert: phenotype.hpoa TAS/PCS annotations (Kohler et al. NAR 2021)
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
        "Developmental and epileptic encephalopathy 4": "DEE4",
        "Neurofibromatosis, type 1": "NF1",
        "KBG syndrome": "KBG",
        "Tubulointerstitial kidney disease, autosomal dominant, 1": "TIKD1",
        "Glass syndrome": "Glass",
        "Lipodystrophy, familial partial, type 2": "FPLD2",
        "Kleefstra syndrome 1": "Kleefstra",
        "White-Sutton syndrome": "White-Sutton",
        "Spinocerebellar ataxia 29, congenital nonprogressive": "SCA29",
    }
    return short_names.get(name, name[:12])


def create_table_figure(results, output_path="table2_comparison.png"):
    """Create a publication-quality table figure matching MESHAgents Table 2."""

    disease_ids = results['disease_ids']
    disease_names = results['disease_names']
    classifiers = ['SVM', 'LDA', 'AdaBoost']
    short_names = [shorten_disease_name(disease_names.get(did, did)) for did in disease_ids]
    n_diseases = len(disease_ids)

    # Calculate summary statistics
    summary_parts = []
    for clf in classifiers:
        expert_pd = results['results'][clf]['expert']['per_disease']
        cura_pd = results['results'][clf]['cura']['per_disease']
        auc_diffs = []
        recall_diffs = []
        for did in disease_ids:
            if did in expert_pd and did in cura_pd:
                auc_diffs.append(cura_pd[did]['AUC'] - expert_pd[did]['AUC'])
                recall_diffs.append(cura_pd[did]['Recall'] - expert_pd[did]['Recall'])
        summary_parts.append((clf, np.mean(auc_diffs), np.std(auc_diffs),
                             np.mean(recall_diffs), np.std(recall_diffs)))

    # Create figure
    fig_width = 16
    fig_height = 7
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')

    # Title
    title = ("Table 2: Performance comparison between Expert-selected and CURA-discovered "
             "phenotypes on disease classification tasks using REAL patient data "
             "(Phenopacket-Store). Expert: phenotype.hpoa TAS/PCS "
             "(Kohler et al., NAR 2021). (Green/bold = CURA outperformed. Summary: ")

    for i, (clf, auc_m, auc_s, rec_m, rec_s) in enumerate(summary_parts):
        if i == 0:
            title += f"For {clf}, "
        else:
            title += f"for {clf}, "
        title += f"$\\overline{{AUC}}$ = {auc_m:+.3f}$_{{\\pm{auc_s:.3f}}}$ and "
        title += f"$\\overline{{Recall}}$ = {rec_m:+.3f}$_{{\\pm{rec_s:.3f}}}$"
        if i < len(summary_parts) - 1:
            title += "; "
        else:
            title += ".)"

    ax.text(0.5, 0.98, title, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='center',
            fontfamily='serif', wrap=True,
            bbox=dict(boxstyle='square,pad=0.3', facecolor='white', edgecolor='none'))

    # Table parameters
    left_margin = 0.08
    right_margin = 0.02
    top_start = 0.78
    row_height = 0.045
    col_width = (1 - left_margin - right_margin) / (n_diseases * 2)
    label_width = left_margin - 0.01

    # Colors
    clf_bg = '#e8e8e8'
    green_color = '#006400'

    def draw_text(x, y, text, fontsize=8, ha='center', va='center',
                  fontweight='normal', color='black'):
        ax.text(x, y, text, fontsize=fontsize, ha=ha, va=va,
                fontweight=fontweight, color=color, fontfamily='serif',
                transform=ax.transAxes)

    def draw_line(y, x_start=left_margin, x_end=1-right_margin, lw=0.5):
        ax.plot([x_start, x_end], [y, y], 'k-', lw=lw, transform=ax.transAxes)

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
        ax.add_patch(plt.Rectangle((left_margin - label_width, y - row_height * 0.4),
                                    1 - right_margin - left_margin + label_width, row_height * 0.8,
                                    facecolor=clf_bg, edgecolor='none',
                                    transform=ax.transAxes, zorder=0))
        draw_text(0.5, y, clf, fontsize=9, fontweight='bold')

        expert_pd = results['results'][clf]['expert']['per_disease']
        cura_pd = results['results'][clf]['cura']['per_disease']

        # Expert row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'Expert', fontsize=8, ha='center')
        for i, did in enumerate(disease_ids):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width
            if did in expert_pd:
                draw_text(x_auc, y, f"{expert_pd[did]['AUC']:.3f}", fontsize=8)
                draw_text(x_recall, y, f"{expert_pd[did]['Recall']:.3f}", fontsize=8)

        # CURA row
        y -= row_height
        draw_text(left_margin - label_width / 2, y, 'CURA', fontsize=8, ha='center')
        for i, did in enumerate(disease_ids):
            x_auc = left_margin + (i * 2 + 0.5) * col_width
            x_recall = left_margin + (i * 2 + 1.5) * col_width

            if did in expert_pd and did in cura_pd:
                b_auc = cura_pd[did]['AUC']
                e_auc = expert_pd[did]['AUC']
                b_recall = cura_pd[did]['Recall']
                e_recall = expert_pd[did]['Recall']

                if b_auc > e_auc:
                    draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=8,
                             fontweight='bold', color=green_color)
                else:
                    draw_text(x_auc, y, f"{b_auc:.3f}", fontsize=8)

                if b_recall > e_recall:
                    draw_text(x_recall, y, f"{b_recall:.3f}", fontsize=8,
                             fontweight='bold', color=green_color)
                else:
                    draw_text(x_recall, y, f"{b_recall:.3f}", fontsize=8)

        # Section divider
        y -= row_height * 0.3
        draw_line(y, lw=0.5)

    # Footnote
    n_patients = results['config']['total_patients']
    footnote = (f"Data: {n_patients} real patients from Phenopacket-Store v0.1.26 "
                f"(published case reports)\n"
                f"Expert: phenotype.hpoa TAS/PCS (Kohler et al., NAR 2021. PMID: 33264411)\n"
                f"CURA: Advanced Pipeline (A1 + ExpertPanel + ToM + Voting) "
                f"using Azure OpenAI gpt-4o")
    ax.text(0.5, 0.02, footnote, transform=ax.transAxes, fontsize=8,
            verticalalignment='bottom', horizontalalignment='center',
            fontfamily='serif', style='italic')

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Table saved to {output_path}")
    return output_path


def generate_latex_table(results):
    """Generate LaTeX table matching MESHAgents Table 2 format."""
    disease_ids = results['disease_ids']
    disease_names = results['disease_names']
    classifiers = ['SVM', 'LDA', 'AdaBoost']

    short = [shorten_disease_name(disease_names.get(d, d)) for d in disease_ids]

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comparison of Expert-curated and "
                 r"CURA-discovered HPO phenotypes for rare disease "
                 r"classification on Phenopacket-Store. "
                 r"AUC and Recall are reported per disease with "
                 r"5-fold stratified cross-validation. "
                 r"Bold green indicates CURA outperforms "
                 r"the expert baseline.}")
    lines.append(r"\label{tab:expert_vs_cura}")
    lines.append(r"\resizebox{\textwidth}{!}{")

    # Column spec
    col_spec = "ll" + "cc" * len(disease_ids)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header row 1: disease names
    header1 = r" & "
    for i, name in enumerate(short):
        header1 += r" & \multicolumn{2}{c}{" + name + "}"
    header1 += r" \\"
    lines.append(header1)

    # Header row 2: AUC/Recall
    header2 = r" & "
    for _ in disease_ids:
        header2 += r" & AUC & Recall"
    header2 += r" \\"
    lines.append(header2)
    lines.append(r"\midrule")

    # Data rows
    for clf in classifiers:
        lines.append(r"\multicolumn{" + str(2 + 2 * len(disease_ids)) +
                     r"}{c}{\textbf{" + clf + r"}} \\")

        expert_pd = results['results'][clf]['expert']['per_disease']
        cura_pd = results['results'][clf]['cura']['per_disease']

        # Expert row
        expert_row = r"& Expert"
        for did in disease_ids:
            if did in expert_pd:
                expert_row += f" & {expert_pd[did]['AUC']:.3f} & {expert_pd[did]['Recall']:.3f}"
            else:
                expert_row += " & -- & --"
        expert_row += r" \\"
        lines.append(expert_row)

        # CURA row
        cura_row = r"& CURA"
        for did in disease_ids:
            if did in expert_pd and did in cura_pd:
                b_auc = cura_pd[did]['AUC']
                e_auc = expert_pd[did]['AUC']
                b_recall = cura_pd[did]['Recall']
                e_recall = expert_pd[did]['Recall']

                auc_str = f"{b_auc:.3f}"
                if b_auc > e_auc:
                    auc_str = r"\textbf{\textcolor{green}{" + auc_str + "}}"

                rec_str = f"{b_recall:.3f}"
                if b_recall > e_recall:
                    rec_str = r"\textbf{\textcolor{green}{" + rec_str + "}}"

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


def main():
    results = load_latest_results()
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
