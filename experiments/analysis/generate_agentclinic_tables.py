#!/usr/bin/env python3
"""
Generate paper-ready LaTeX table for AgentClinic results.

Reads metrics.csv and bootstrap CI JSON to produce:
  - agentclinic_results_table.tex

Usage:
    python experiments/analysis/generate_agentclinic_tables.py
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "agentclinic"
CI_JSON = Path(__file__).resolve().parent / "agentclinic_ci_results.json"
TABLES_DIR = RESULTS_DIR.parent.parent.parent / "selective_prediction" / "tables"

# Mode display order and labels
MODES = [
    ("immediate", "Immediate"),
    ("fixed5", "Fixed (T=5)"),
    ("uncertainty", "Uncertainty"),
]

DATASETS = ["NEJM", "MedQA"]


def load_metrics(dataset: str, mode: str) -> dict:
    """Load metrics.csv for a given dataset/mode combination."""
    csv_path = RESULTS_DIR / f"{dataset}_{mode}" / "metrics.csv"
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        row = next(reader)
    return row


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Load bootstrap CIs
    with open(CI_JSON) as f:
        ci_data = json.load(f)

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{AgentClinic interactive evaluation results. "
                 r"\textit{Immediate}: single-turn diagnosis (T=1). "
                 r"\textit{Fixed}: 5 turns of patient interaction. "
                 r"\textit{Uncertainty}: adaptive stopping based on confidence. "
                 r"95\% CI computed via bootstrap ($B=10{,}000$). "
                 r"NEJM results ($n=15$) have wide CIs due to limited sample size; "
                 r"these should be interpreted as directional trends only.}")
    lines.append(r"\label{tab:agentclinic_results}")
    lines.append(r"\begin{tabular}{llrccrc}")
    lines.append(r"\toprule")
    lines.append(
        r"Dataset & Mode & $n$ & Accuracy & 95\% CI & "
        r"Avg Turns & Cost (\$) \\"
    )
    lines.append(r"\midrule")

    for i, dataset in enumerate(DATASETS):
        for j, (mode_key, mode_label) in enumerate(MODES):
            metrics = load_metrics(dataset, mode_key)
            ci_key = f"{dataset}/{mode_key}"
            ci = ci_data["accuracy"].get(ci_key, {})

            n = int(metrics["n_scenarios"])
            acc = float(metrics["accuracy"])
            avg_turns = float(metrics["avg_turns"])
            cost = float(metrics["total_cost_usd"])

            ci_lo = ci.get("ci_lo", 0)
            ci_hi = ci.get("ci_hi", 0)
            ci_str = f"[{ci_lo:.2f}, {ci_hi:.2f}]"

            ds_label = dataset if j == 0 else ""
            lines.append(
                f"  {ds_label} & {mode_label} & {n} & "
                f"{acc:.1%} & {ci_str} & "
                f"{avg_turns:.1f} & {cost:.2f} \\\\"
            )
        if i < len(DATASETS) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex = "\n".join(lines)

    # Save
    output_path = TABLES_DIR / "agentclinic_results_table.tex"
    output_path.write_text(tex)
    print(f"Wrote {output_path}")

    print(f"\n{'='*70}")
    print(tex)


if __name__ == "__main__":
    main()
