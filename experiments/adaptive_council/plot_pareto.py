#!/usr/bin/env python3
"""
Pareto Scatter and LaTeX Table Generator for Adaptive Council Experiments.

Reads result JSONs produced by ``run_adaptive_eval.py`` and generates:
1. Pareto scatter plot: x = avg_tokens, y = accuracy (per config, error bars from seeds).
2. Pareto scatter plot: x = avg_tokens, y = ECE.
3. ``results_table.tex``: mean +/- std in LaTeX tabular format.

Usage:
    python experiments/adaptive_council/plot_pareto.py \
        --results_dir experiments/adaptive_council/results \
        --benchmark medmcqa
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path (for imports if needed)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Matplotlib publication style
# =============================================================================

def setup_mpl_style():
    """Configure matplotlib for publication-quality figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.figsize": (6, 4),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "font.family": "serif",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "lines.linewidth": 1.5,
        "lines.markersize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


# =============================================================================
# Data loading & aggregation
# =============================================================================

def load_results(results_dir: Path, benchmark: str) -> dict[str, list[dict]]:
    """
    Load all result JSONs for a given benchmark, grouped by config label.

    Returns:
        Dict mapping label -> list of per-seed result dicts.
    """
    by_label: dict[str, list[dict]] = defaultdict(list)

    for json_file in sorted(results_dir.glob(f"{benchmark}_*.json")):
        if json_file.name.endswith("_summary.json"):
            continue
        if "run_meta" in json_file.name:
            continue
        try:
            with open(json_file) as f:
                data = json.load(f)
            label = data.get("label", "unknown")
            by_label[label].append(data)
        except Exception as e:
            print(f"Warning: skipping {json_file.name}: {e}")

    return dict(by_label)


def aggregate_by_label(by_label: dict[str, list[dict]]) -> dict[str, dict]:
    """
    For each label, compute mean +/- std across seeds for key metrics.

    Returns:
        Dict mapping label -> {metric: (mean, std)} for metric in
        accuracy, ece, brier, avg_tokens, avg_llm_calls, avg_experts, avg_latency_ms.
    """
    agg = {}
    for label, runs in by_label.items():
        metrics = defaultdict(list)
        for r in runs:
            metrics["accuracy"].append(r["accuracy"])
            metrics["ece"].append(r["ece"])
            metrics["brier"].append(r["brier"])
            metrics["avg_tokens"].append(r["avg_tokens"])
            metrics["avg_llm_calls"].append(r["avg_llm_calls"])
            metrics["avg_experts"].append(r["avg_experts"])
            metrics["avg_latency_ms"].append(r["avg_latency_ms"])

        agg[label] = {
            k: (float(np.mean(v)), float(np.std(v))) for k, v in metrics.items()
        }
    return agg


# =============================================================================
# Plotting
# =============================================================================

LABEL_STYLES = {
    "single":   {"marker": "o", "color": "#1f77b4", "label": "Single (1 expert)"},
    "fixed_3":  {"marker": "s", "color": "#ff7f0e", "label": "Fixed-3"},
    "fixed_5":  {"marker": "D", "color": "#2ca02c", "label": "Fixed-5"},
    "fixed_7":  {"marker": "p", "color": "#9467bd", "label": "Fixed-7"},
    "adaptive": {"marker": "*", "color": "#d62728", "label": "Adaptive Council"},
}


def plot_pareto_accuracy(agg: dict, output_path: Path, benchmark: str):
    """Pareto scatter: x = avg_tokens, y = accuracy."""
    plt = setup_mpl_style()

    fig, ax = plt.subplots()
    for label, stats in agg.items():
        style = LABEL_STYLES.get(label, {"marker": "^", "color": "gray", "label": label})
        tok_mean, tok_std = stats["avg_tokens"]
        acc_mean, acc_std = stats["accuracy"]
        ax.errorbar(
            tok_mean, acc_mean * 100,
            xerr=tok_std, yerr=acc_std * 100,
            fmt=style["marker"], color=style["color"],
            label=style["label"], capsize=4, markersize=10,
        )

    ax.set_xlabel("Average Tokens per Sample")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Cost-Accuracy Pareto ({benchmark.upper()})")
    ax.legend(loc="lower right")
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_pareto_ece(agg: dict, output_path: Path, benchmark: str):
    """Pareto scatter: x = avg_tokens, y = ECE."""
    plt = setup_mpl_style()

    fig, ax = plt.subplots()
    for label, stats in agg.items():
        style = LABEL_STYLES.get(label, {"marker": "^", "color": "gray", "label": label})
        tok_mean, tok_std = stats["avg_tokens"]
        ece_mean, ece_std = stats["ece"]
        ax.errorbar(
            tok_mean, ece_mean,
            xerr=tok_std, yerr=ece_std,
            fmt=style["marker"], color=style["color"],
            label=style["label"], capsize=4, markersize=10,
        )

    ax.set_xlabel("Average Tokens per Sample")
    ax.set_ylabel("ECE (lower is better)")
    ax.set_title(f"Cost-Calibration Pareto ({benchmark.upper()})")
    ax.legend(loc="upper right")
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


# =============================================================================
# LaTeX table
# =============================================================================

def write_latex_table(agg: dict, output_path: Path, benchmark: str):
    """
    Write a LaTeX tabular with mean +/- std for each config.
    """
    label_order = ["single", "fixed_3", "fixed_5", "fixed_7", "adaptive"]
    labels_present = [l for l in label_order if l in agg]

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{Adaptive Council Results on {benchmark.upper()} (mean $\pm$ std across seeds)}}",
        rf"\label{{tab:adaptive_{benchmark}}}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Config & Accuracy (\%) & ECE $\downarrow$ & Brier $\downarrow$ & Avg Tokens & Avg Calls & Avg Experts \\",
        r"\midrule",
    ]

    for label in labels_present:
        s = agg[label]
        acc_m, acc_s = s["accuracy"]
        ece_m, ece_s = s["ece"]
        brier_m, brier_s = s["brier"]
        tok_m, tok_s = s["avg_tokens"]
        call_m, call_s = s["avg_llm_calls"]
        exp_m, exp_s = s["avg_experts"]

        display = LABEL_STYLES.get(label, {}).get("label", label)
        line = (
            f"{display} & "
            f"${acc_m*100:.1f} \\pm {acc_s*100:.1f}$ & "
            f"${ece_m:.4f} \\pm {ece_s:.4f}$ & "
            f"${brier_m:.4f} \\pm {brier_s:.4f}$ & "
            f"${tok_m:.0f} \\pm {tok_s:.0f}$ & "
            f"${call_m:.1f} \\pm {call_s:.1f}$ & "
            f"${exp_m:.1f} \\pm {exp_s:.1f}$ \\\\"
        )
        lines.append(line)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    output_path.write_text("\n".join(lines) + "\n")
    print(f"Saved: {output_path}")


# =============================================================================
# Experts-used distribution (adaptive only)
# =============================================================================

def plot_experts_used_distribution(
    by_label: dict[str, list[dict]],
    output_path: Path,
    benchmark: str,
):
    """
    Bar chart showing what percentage of samples stopped at each stage count.

    Only considers adaptive configs (those with ``adaptive_meta`` in per-sample
    results).  Each bar represents a stage (1-based), and its height is the
    percentage of total adaptive samples that terminated at that stage.
    """
    plt = setup_mpl_style()

    # Collect stopped_at_stage across all adaptive runs/seeds
    stage_counts: dict[int, int] = {}
    total = 0

    for label, runs in by_label.items():
        for run in runs:
            for sample in run.get("per_sample", []):
                meta = sample.get("adaptive_meta")
                if meta is None:
                    continue
                stage = meta.get("stopped_at_stage", meta.get("total_stages_used", 0))
                # Fallback: infer from escalation_log length
                if stage == 0 and "escalation_log" in meta:
                    stage = len(meta["escalation_log"])
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
                total += 1

    if total == 0:
        print(f"No adaptive samples found — skipping experts_used_distribution plot.")
        return

    stages_sorted = sorted(stage_counts.keys())
    percentages = [100.0 * stage_counts[s] / total for s in stages_sorted]
    labels = [f"Stage {s}" for s in stages_sorted]

    fig, ax = plt.subplots()
    bars = ax.bar(labels, percentages, color="#d62728", edgecolor="black", linewidth=0.5)

    for bar, pct in zip(bars, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.5,
            f"{pct:.1f}%",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_xlabel("Escalation Stage")
    ax.set_ylabel("% of Samples")
    ax.set_title(f"Adaptive Council — Stage Distribution ({benchmark.upper()})")
    ax.set_ylim(0, max(percentages) * 1.2 if percentages else 100)

    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


# =============================================================================
# CLI
# =============================================================================

def discover_benchmarks(results_dir: Path) -> list[str]:
    """Auto-discover benchmark names from result JSON filenames."""
    benchmarks = set()
    for f in results_dir.glob("*.json"):
        for prefix in ("medmcqa_", "medqa_"):
            if f.name.startswith(prefix):
                benchmarks.add(prefix.rstrip("_"))
                break
    return sorted(benchmarks)


def main():
    parser = argparse.ArgumentParser(description="Generate Pareto plots and LaTeX table")
    parser.add_argument("--results_dir", type=str,
                        default="experiments/results/20260220T233407Z/adaptive_council",
                        help="Directory containing result JSONs")
    parser.add_argument("--benchmark", type=str, default=None,
                        choices=["medmcqa", "medqa"],
                        help="Benchmark name (default: auto-discover all)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for figures/tables (default: experiments/adaptive_council/)")
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / args.results_dir
    if args.output_dir:
        base_output = Path(args.output_dir)
    else:
        base_output = PROJECT_ROOT / "experiments" / "adaptive_council"
    figures_dir = base_output / "figures"
    tables_dir = base_output / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.exists():
        print(f"Error: results directory not found: {results_dir}")
        sys.exit(1)

    benchmarks = [args.benchmark] if args.benchmark else discover_benchmarks(results_dir)
    if not benchmarks:
        print(f"No benchmarks found in {results_dir}")
        sys.exit(1)
    print(f"Benchmarks: {benchmarks}")

    for benchmark in benchmarks:
        print(f"\n{'='*60}")
        print(f"  {benchmark.upper()}")
        print(f"{'='*60}")

        by_label = load_results(results_dir, benchmark)
        if not by_label:
            print(f"  No result files found for '{benchmark}'")
            continue

        agg = aggregate_by_label(by_label)

        print(f"  Found {len(agg)} configs:")
        for label, stats in sorted(agg.items()):
            acc_m, acc_s = stats["accuracy"]
            tok_m, tok_s = stats["avg_tokens"]
            n_seeds = len(by_label[label])
            print(f"    {label:30s}: acc={acc_m*100:.1f}+/-{acc_s*100:.1f}%, "
                  f"tokens={tok_m:.0f}+/-{tok_s:.0f}, seeds={n_seeds}")

        plot_pareto_accuracy(agg, figures_dir / f"pareto_accuracy_{benchmark}.pdf", benchmark)
        plot_pareto_ece(agg, figures_dir / f"pareto_ece_{benchmark}.pdf", benchmark)
        plot_experts_used_distribution(by_label, figures_dir / f"experts_used_{benchmark}.pdf", benchmark)
        write_latex_table(agg, tables_dir / f"results_table_{benchmark}.tex", benchmark)


if __name__ == "__main__":
    main()
