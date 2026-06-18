#!/usr/bin/env python3
"""
Generate paper-ready LaTeX tables from conformal clinical analysis outputs.

Produces:
  - conformal_coverage_table.tex   (Benchmark, alpha, coverage, 95% CI, avg |S|, n_test)
  - conformal_clinical_table.tex   (rescue_rate, singleton_rate, E[|S||wrong], conformal_missed)

Usage:
    python experiments/analysis/generate_conformal_tables.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "experiments" / "selective_prediction"
TABLES_DIR = RESULTS_DIR / "tables"


def load_analysis():
    """Load the combined conformal clinical analysis JSON."""
    path = RESULTS_DIR / "conformal_clinical_analysis.json"
    with open(path) as f:
        return json.load(f)


def generate_coverage_table(results: list) -> str:
    """Conformal coverage table: Benchmark, alpha, coverage, 95% CI, avg |S|, n_test."""
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Conformal prediction coverage across benchmarks and significance levels. "
                 r"Coverage is empirical on the held-out test split ($n_\text{test}$); "
                 r"95\% CI is Clopper--Pearson exact.}")
    lines.append(r"\label{tab:conformal_coverage}")
    lines.append(r"\begin{tabular}{llcccr}")
    lines.append(r"\toprule")
    lines.append(r"Benchmark & $\alpha$ & Coverage & 95\% CI & Avg $|S|$ & $n_\text{test}$ \\")
    lines.append(r"\midrule")

    # Group by benchmark
    benchmarks = sorted(set(r["benchmark"] for r in results))
    for i, bench in enumerate(benchmarks):
        bench_results = [r for r in results if r["benchmark"] == bench]
        bench_results.sort(key=lambda r: r["alpha"])
        for j, r in enumerate(bench_results):
            ci = r.get("coverage_ci_95", [])
            ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if len(ci) >= 2 else "---"
            bench_label = bench.upper() if j == 0 else ""
            lines.append(
                f"  {bench_label} & {r['alpha']} & "
                f"{r['coverage']:.3f} & {ci_str} & "
                f"{r['avg_set_size']:.2f} & {r['n_test']} \\\\"
            )
        if i < len(benchmarks) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def generate_clinical_table(results: list) -> str:
    """Clinical analysis table: rescue_rate, singleton_rate, E[|S||wrong], conformal_missed."""
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Clinical safety properties of conformal prediction sets. "
                 r"\textit{Rescue rate}: fraction of top-1 errors where the ground truth "
                 r"is still contained in the prediction set ($n_\text{rescued}/n_\text{top1\_wrong}$). "
                 r"\textit{Singleton rate}: fraction of samples where $|S|=1$ (decisive prediction). "
                 r"$\mathbb{E}[|S|\mid\text{wrong}]$: mean set size conditioned on top-1 error. "
                 r"$n_\text{missed}$: conformal misses (ground truth not in set).}")
    lines.append(r"\label{tab:conformal_clinical}")
    lines.append(r"\begin{tabular}{llccccr}")
    lines.append(r"\toprule")
    lines.append(
        r"Benchmark & $\alpha$ & Rescue rate & Singleton rate & "
        r"$\mathbb{E}[|S|\mid\text{wrong}]$ & $n_\text{missed}$ & "
        r"$n_\text{top1\_wrong}$ \\"
    )
    lines.append(r"\midrule")

    benchmarks = sorted(set(r["benchmark"] for r in results))
    for i, bench in enumerate(benchmarks):
        bench_results = [r for r in results if r["benchmark"] == bench]
        bench_results.sort(key=lambda r: r["alpha"])
        for j, r in enumerate(bench_results):
            bench_label = bench.upper() if j == 0 else ""
            rescue_pct = f"{r['rescue_rate']*100:.1f}\\%"
            singleton_pct = f"{r['singleton_rate']*100:.1f}\\%"
            lines.append(
                f"  {bench_label} & {r['alpha']} & "
                f"{rescue_pct} & {singleton_pct} & "
                f"{r['avg_set_size_when_argmax_wrong']:.2f} & "
                f"{r['n_conformal_missed']} & {r['n_argmax_wrong']} \\\\"
            )
        if i < len(benchmarks) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_analysis()

    # Coverage table
    coverage_tex = generate_coverage_table(results)
    coverage_path = TABLES_DIR / "conformal_coverage_table.tex"
    coverage_path.write_text(coverage_tex)
    print(f"Wrote {coverage_path}")

    # Clinical table
    clinical_tex = generate_clinical_table(results)
    clinical_path = TABLES_DIR / "conformal_clinical_table.tex"
    clinical_path.write_text(clinical_tex)
    print(f"Wrote {clinical_path}")

    # Print both for visual inspection
    print(f"\n{'='*70}")
    print("conformal_coverage_table.tex:")
    print(f"{'='*70}")
    print(coverage_tex)
    print(f"\n{'='*70}")
    print("conformal_clinical_table.tex:")
    print(f"{'='*70}")
    print(clinical_tex)


if __name__ == "__main__":
    main()
