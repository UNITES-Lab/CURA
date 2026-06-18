#!/usr/bin/env python3
"""
Generate Pareto analysis report from partial sweep results.

Reads only DONE result files (validated by sweep_audit logic).
Outputs:
  - partial_pareto_points.csv
  - partial_pareto_report.md
  - figures/partial_pareto_accuracy_{benchmark}.pdf
  - figures/partial_pareto_ece_{benchmark}.pdf
  - figures/partial_experts_used_{benchmark}.pdf

Does NOT call any LLM.

Usage:
    python experiments/adaptive_council/partial_pareto_report.py
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ---------------------------------------------------------------------------
# Reuse is_result_done logic from sweep_audit
# ---------------------------------------------------------------------------

_REQUIRED_DONE_FIELDS = {
    "label", "seed", "accuracy", "ece", "avg_tokens", "avg_experts",
    "avg_llm_calls", "n_samples", "per_sample",
}

FILENAME_RE = re.compile(
    r"^(?P<benchmark>medmcqa|medqa)_(?P<label>.+)_seed(?P<seed>\d+)\.json$"
)


def is_result_done(path: Path) -> bool:
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return False
    if _REQUIRED_DONE_FIELDS - set(data.keys()):
        return False
    per_sample = data.get("per_sample", [])
    n_samples = data.get("n_samples", 0)
    if not per_sample or len(per_sample) != n_samples:
        return False
    if data.get("label") == "fixed_7" and data.get("avg_experts", 0) <= 5.5:
        return False
    return True


def load_done_results(results_dir: Path) -> list[dict]:
    results = []
    for f in sorted(results_dir.glob("*.json")):
        m = FILENAME_RE.match(f.name)
        if not m:
            continue
        if not is_result_done(f):
            continue
        with open(f) as fh:
            data = json.load(fh)
        data.setdefault("benchmark", m.group("benchmark"))
        data.setdefault("label", m.group("label"))
        data.setdefault("seed", int(m.group("seed")))

        # Extract stop-stage histogram from per_sample adaptive_meta
        stage_hist = {}
        for s in data.get("per_sample", []):
            meta = s.get("adaptive_meta")
            if meta:
                stage = meta.get("stopped_at_stage", len(meta.get("escalation_log", [])))
                stage_hist[stage] = stage_hist.get(stage, 0) + 1
        data["_stop_stage_hist"] = stage_hist
        results.append(data)
    return results


def aggregate(results: list[dict], benchmark: str) -> dict:
    """Aggregate by label, averaging across seeds."""
    by_label = defaultdict(list)
    for r in results:
        if r["benchmark"] == benchmark:
            by_label[r["label"]].append(r)

    agg = {}
    for label, runs in by_label.items():
        n = len(runs)
        agg[label] = {
            "accuracy_mean": float(np.mean([r["accuracy"] for r in runs])),
            "accuracy_std": float(np.std([r["accuracy"] for r in runs])) if n > 1 else 0.0,
            "ece_mean": float(np.mean([r["ece"] for r in runs])),
            "ece_std": float(np.std([r["ece"] for r in runs])) if n > 1 else 0.0,
            "tokens_mean": float(np.mean([r["avg_tokens"] for r in runs])),
            "tokens_std": float(np.std([r["avg_tokens"] for r in runs])) if n > 1 else 0.0,
            "experts_mean": float(np.mean([r["avg_experts"] for r in runs])),
            "n_seeds": n,
            "seeds": sorted(set(r["seed"] for r in runs)),
        }
        # Merge stop-stage histograms
        merged_hist = defaultdict(int)
        for r in runs:
            for stage, cnt in r.get("_stop_stage_hist", {}).items():
                merged_hist[stage] += cnt
        agg[label]["stop_stage_hist"] = dict(merged_hist)
    return agg


def pareto_optimal(points: list[tuple[float, float]], minimize_y=False) -> list[bool]:
    """Identify Pareto-optimal points for (cost, metric).

    Always minimizes cost (x). If minimize_y=False, maximizes y (accuracy).
    If minimize_y=True, minimizes y (ECE).
    """
    n = len(points)
    is_opt = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if minimize_y:
                # j dominates i if j has <= cost AND <= y (strict somewhere)
                if (points[j][0] <= points[i][0] and points[j][1] <= points[i][1] and
                        (points[j][0] < points[i][0] or points[j][1] < points[i][1])):
                    is_opt[i] = False
                    break
            else:
                # j dominates i if j has <= cost AND >= y (strict somewhere)
                if (points[j][0] <= points[i][0] and points[j][1] >= points[i][1] and
                        (points[j][0] < points[i][0] or points[j][1] > points[i][1])):
                    is_opt[i] = False
                    break
    return is_opt


def plot_pareto(agg: dict, benchmark: str, metric: str, output_path: Path,
                minimize_y=False, ylabel="", title_suffix=""):
    if not HAS_MPL:
        return

    labels = sorted(agg.keys())
    xs = [agg[l]["tokens_mean"] for l in labels]
    ys = [agg[l][f"{metric}_mean"] * (100 if metric == "accuracy" else 1) for l in labels]
    y_errs = [agg[l][f"{metric}_std"] * (100 if metric == "accuracy" else 1) for l in labels]

    points = list(zip(xs, ys))
    optimal = pareto_optimal(points, minimize_y=minimize_y)

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (x, y, yerr, lbl) in enumerate(zip(xs, ys, y_errs, labels)):
        color = "tab:blue" if optimal[i] else "lightgray"
        ec = "black" if optimal[i] else "gray"
        ax.errorbar(x, y, yerr=yerr, fmt="o", color=color, markersize=8,
                    capsize=3, ecolor="gray", markeredgecolor=ec, markeredgewidth=0.5)
        if optimal[i]:
            ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 5),
                        fontsize=7, fontweight="bold", color="tab:blue")
        else:
            ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 3),
                        fontsize=6, alpha=0.6)

    # Pareto frontier line
    opt_pts = sorted([(x, y) for x, y, o in zip(xs, ys, optimal) if o])
    if len(opt_pts) > 1:
        ax.plot([p[0] for p in opt_pts], [p[1] for p in opt_pts],
                "b--", alpha=0.4, linewidth=1.5)

    ax.set_xlabel("Avg Tokens per Sample")
    ax.set_ylabel(ylabel)
    ax.set_title(f"[PARTIAL] {title_suffix} ({benchmark.upper()})")
    ax.grid(True, alpha=0.3)

    # Partial watermark
    ax.text(0.98, 0.02, "PARTIAL DATA", transform=ax.transAxes,
            fontsize=12, color="red", alpha=0.3, ha="right", va="bottom",
            fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_experts_dist(results: list[dict], benchmark: str, output_path: Path):
    if not HAS_MPL:
        return

    bench_results = [r for r in results if r["benchmark"] == benchmark]
    if not bench_results:
        return

    labels_order = sorted(set(r["label"] for r in bench_results))
    means = []
    stds = []
    for lbl in labels_order:
        runs = [r for r in bench_results if r["label"] == lbl]
        all_exp = []
        for r in runs:
            for s in r.get("per_sample", []):
                all_exp.append(s.get("num_experts", 0))
        means.append(np.mean(all_exp) if all_exp else 0)
        stds.append(np.std(all_exp) if all_exp else 0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(labels_order)), means, yerr=stds, capsize=3,
           color="tab:green", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(labels_order)))
    ax.set_xticklabels(labels_order, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Experts Used")
    ax.set_title(f"[PARTIAL] Experts Used ({benchmark.upper()})")
    ax.grid(True, alpha=0.3, axis="y")
    ax.text(0.98, 0.98, "PARTIAL DATA", transform=ax.transAxes,
            fontsize=12, color="red", alpha=0.3, ha="right", va="top",
            fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def write_pareto_csv(all_agg: dict, output_path: Path):
    """Write partial_pareto_points.csv."""
    rows = []
    for bench, agg in sorted(all_agg.items()):
        labels = sorted(agg.keys())
        xs = [agg[l]["tokens_mean"] for l in labels]
        ys = [agg[l]["accuracy_mean"] for l in labels]
        points = list(zip(xs, ys))
        acc_optimal = pareto_optimal(points, minimize_y=False)

        ys_ece = [agg[l]["ece_mean"] for l in labels]
        points_ece = list(zip(xs, ys_ece))
        ece_optimal = pareto_optimal(points_ece, minimize_y=True)

        for i, label in enumerate(labels):
            a = agg[label]
            hist_str = json.dumps(a.get("stop_stage_hist", {}))
            rows.append({
                "benchmark": bench,
                "config": label,
                "n_seeds": a["n_seeds"],
                "seeds": ",".join(str(s) for s in a["seeds"]),
                "accuracy_mean": round(a["accuracy_mean"], 4),
                "accuracy_std": round(a["accuracy_std"], 4),
                "ece_mean": round(a["ece_mean"], 4),
                "ece_std": round(a["ece_std"], 4),
                "tokens_mean": round(a["tokens_mean"], 1),
                "tokens_std": round(a["tokens_std"], 1),
                "experts_mean": round(a["experts_mean"], 2),
                "stop_stage_hist": hist_str,
                "pareto_acc": acc_optimal[i],
                "pareto_ece": ece_optimal[i],
            })

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {output_path}")
    return rows


def write_report(all_agg: dict, rows: list, output_path: Path):
    """Write partial_pareto_report.md."""
    lines = [
        "# Partial Pareto Analysis Report",
        "",
        "**Status**: Generated from partial sweep data. Re-run after more configs complete.",
        "",
    ]

    for bench, agg in sorted(all_agg.items()):
        n_configs = len(agg)
        labels = sorted(agg.keys())

        # Pareto-optimal configs for accuracy
        xs = [agg[l]["tokens_mean"] for l in labels]
        ys = [agg[l]["accuracy_mean"] for l in labels]
        optimal = pareto_optimal(list(zip(xs, ys)), minimize_y=False)
        pareto_labels = [l for l, o in zip(labels, optimal) if o]

        lines.append(f"## {bench.upper()}")
        lines.append(f"")
        lines.append(f"- **Configs completed**: {n_configs}")
        lines.append(f"- **Seeds distribution**: {', '.join(l + '(' + str(agg[l]['n_seeds']) + ')' for l in labels)}")
        lines.append(f"")

        # Best accuracy
        best_acc_label = max(labels, key=lambda l: agg[l]["accuracy_mean"])
        ba = agg[best_acc_label]
        lines.append(f"### Best accuracy")
        lines.append(f"- **{best_acc_label}**: {ba['accuracy_mean']*100:.1f}% (±{ba['accuracy_std']*100:.1f}), "
                     f"tokens={ba['tokens_mean']:.0f}, experts={ba['experts_mean']:.1f}, seeds={ba['n_seeds']}")
        lines.append(f"")

        # Pareto-optimal configs
        lines.append(f"### Pareto-optimal configs (tokens→accuracy)")
        for l in pareto_labels:
            a = agg[l]
            lines.append(f"- **{l}**: acc={a['accuracy_mean']*100:.1f}%, tokens={a['tokens_mean']:.0f}, "
                         f"experts={a['experts_mean']:.1f}")
        lines.append(f"")

        # Early-stop analysis
        adaptive_configs = [l for l in labels if "adaptive" in l]
        if adaptive_configs:
            lines.append(f"### Early-stop signal")
            for l in adaptive_configs:
                a = agg[l]
                hist = a.get("stop_stage_hist", {})
                total_samples = sum(hist.values())
                if total_samples > 0:
                    # Check if experts_used_mean < 7
                    early_stop_pct = 100 * sum(v for k, v in hist.items() if int(k) < 4) / total_samples if total_samples else 0
                    lines.append(
                        f"- **{l}**: avg_experts={a['experts_mean']:.1f}, "
                        f"early_stop(<stage4)={early_stop_pct:.0f}%, "
                        f"stage_hist={json.dumps(hist, sort_keys=True)}"
                    )
                else:
                    lines.append(f"- **{l}**: avg_experts={a['experts_mean']:.1f} (no stage data)")
            lines.append(f"")

        # Trend summary
        lines.append(f"### Trend summary")
        if len(labels) >= 2:
            single_acc = agg.get("single", {}).get("accuracy_mean", 0)
            adaptive_accs = [(l, agg[l]["accuracy_mean"]) for l in adaptive_configs]
            if single_acc > 0 and adaptive_accs:
                best_adaptive = max(adaptive_accs, key=lambda x: x[1])
                delta = (best_adaptive[1] - single_acc) * 100
                lines.append(
                    f"- Single-expert baseline: {single_acc*100:.1f}%"
                )
                lines.append(
                    f"- Best adaptive ({best_adaptive[0]}): {best_adaptive[1]*100:.1f}% "
                    f"(Δ={delta:+.1f}pp vs single)"
                )
                if delta < 0:
                    lines.append(
                        f"- **Warning**: Adaptive configs are currently underperforming single-expert. "
                        f"More experts may be hurting. Consider whether the moderator aggregation "
                        f"degrades with redundant opinions."
                    )
                lines.append(f"")
            # Fixed panels
            fixed_configs = [l for l in labels if l.startswith("fixed_")]
            if fixed_configs:
                lines.append(f"- Fixed panel accuracies: " +
                             ", ".join(f"{l}={agg[l]['accuracy_mean']*100:.1f}%" for l in sorted(fixed_configs)))
                lines.append(f"")
        lines.append(f"")

    # Top 3-5 operating points
    lines.append("## Recommended Operating Points (Paper Candidates)")
    lines.append("")
    pareto_rows = [r for r in rows if r["pareto_acc"]]
    pareto_rows.sort(key=lambda r: (r["benchmark"], -r["accuracy_mean"]))
    for r in pareto_rows[:5]:
        lines.append(
            f"- **{r['benchmark']}/{r['config']}**: "
            f"acc={r['accuracy_mean']*100:.1f}%, "
            f"ece={r['ece_mean']:.4f}, "
            f"tokens={r['tokens_mean']:.0f}, "
            f"experts={r['experts_mean']:.1f}, "
            f"seeds={r['n_seeds']}"
        )
    lines.append("")

    output_path.write_text("\n".join(lines))
    print(f"  Saved: {output_path}")


def plot_combined_pareto(all_agg: dict, output_path: Path):
    """Generate a single combined Pareto figure (all benchmarks, accuracy only)."""
    if not HAS_MPL:
        return

    benchmarks = sorted(all_agg.keys())
    if not benchmarks:
        return

    fig, axes = plt.subplots(1, len(benchmarks), figsize=(6 * len(benchmarks), 5),
                             squeeze=False)

    for col, bench in enumerate(benchmarks):
        ax = axes[0, col]
        agg = all_agg[bench]
        labels = sorted(agg.keys())
        xs = [agg[l]["tokens_mean"] for l in labels]
        ys = [agg[l]["accuracy_mean"] * 100 for l in labels]
        y_errs = [agg[l]["accuracy_std"] * 100 for l in labels]

        points = list(zip(xs, ys))
        optimal = pareto_optimal(points, minimize_y=False)

        for i, (x, y, yerr, lbl) in enumerate(zip(xs, ys, y_errs, labels)):
            color = "tab:blue" if optimal[i] else "lightgray"
            ec = "black" if optimal[i] else "gray"
            ax.errorbar(x, y, yerr=yerr, fmt="o", color=color, markersize=8,
                        capsize=3, ecolor="gray", markeredgecolor=ec,
                        markeredgewidth=0.5)
            fontw = "bold" if optimal[i] else "normal"
            alpha = 1.0 if optimal[i] else 0.6
            ax.annotate(lbl, (x, y), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, fontweight=fontw, alpha=alpha)

        # Pareto frontier line
        opt_pts = sorted([(x, y) for x, y, o in zip(xs, ys, optimal) if o])
        if len(opt_pts) > 1:
            ax.plot([p[0] for p in opt_pts], [p[1] for p in opt_pts],
                    "b--", alpha=0.4, linewidth=1.5)

        ax.set_xlabel("Avg Tokens per Sample")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{bench.upper()}")
        ax.grid(True, alpha=0.3)
        ax.text(0.98, 0.02, "PARTIAL DATA", transform=ax.transAxes,
                fontsize=12, color="red", alpha=0.3, ha="right", va="bottom",
                fontweight="bold")

    fig.suptitle("Adaptive Council: Cost vs Accuracy (Partial Sweep)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def write_operating_points_tex(all_agg: dict, output_path: Path):
    """Write a LaTeX table with <=8 rows of key operating points."""
    # Collect all (benchmark, config) rows, select most informative ones
    rows = []
    for bench in sorted(all_agg.keys()):
        agg = all_agg[bench]
        labels = sorted(agg.keys())
        xs = [agg[l]["tokens_mean"] for l in labels]
        ys = [agg[l]["accuracy_mean"] for l in labels]
        optimal = pareto_optimal(list(zip(xs, ys)), minimize_y=False)

        for i, label in enumerate(labels):
            a = agg[label]
            rows.append({
                "benchmark": bench,
                "config": label,
                "accuracy_mean": a["accuracy_mean"],
                "accuracy_std": a["accuracy_std"],
                "ece_mean": a["ece_mean"],
                "tokens_mean": a["tokens_mean"],
                "experts_mean": a["experts_mean"],
                "n_seeds": a["n_seeds"],
                "pareto": optimal[i],
            })

    # If more than 8 rows, keep per benchmark: single, fixed_7,
    # lowest-cost adaptive (entropy=0.5 representative), best-accuracy adaptive
    if len(rows) > 8:
        keep = set()
        for bench in sorted(set(r["benchmark"] for r in rows)):
            bench_indices = [i for i, r in enumerate(rows) if r["benchmark"] == bench]
            # Always keep single and fixed_7
            for i in bench_indices:
                if rows[i]["config"] in ("single", "fixed_7"):
                    keep.add(i)
            # Lowest-cost adaptive (entropy=0.5 representative)
            adaptive_idx = [i for i in bench_indices if "adaptive" in rows[i]["config"]]
            if adaptive_idx:
                best_cost = min(adaptive_idx, key=lambda i: rows[i]["tokens_mean"])
                keep.add(best_cost)
                # Best-accuracy adaptive (if different)
                best_acc = max(adaptive_idx, key=lambda i: rows[i]["accuracy_mean"])
                if best_acc != best_cost:
                    keep.add(best_acc)
        rows = [rows[i] for i in sorted(keep)][:8]

    # Format LaTeX
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Adaptive Council Operating Points (Partial Sweep Data)}",
        r"\label{tab:adaptive_operating_points_partial}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Benchmark & Config & Acc.\ (\%) & ECE $\downarrow$ & Tokens & Experts & Seeds \\",
        r"\midrule",
    ]

    prev_bench = None
    for r in rows:
        if prev_bench is not None and r["benchmark"] != prev_bench:
            lines.append(r"\midrule")
        prev_bench = r["benchmark"]

        # Format config label
        cfg_display = r["config"].replace("_", r"\_")
        if r["config"] == "single":
            cfg_display = r"Single (1 expert)"
        elif r["config"].startswith("fixed_"):
            k = r["config"].split("_")[1]
            cfg_display = f"Fixed-{k}"
        elif r["config"].startswith("adaptive_"):
            # Config names like adaptive_p0.6_e0.3
            import re as _re
            pval = _re.search(r"p([\d.]+)", r["config"])
            eval_ = _re.search(r"e([\d.]+)", r["config"])
            params = []
            if pval:
                params.append(f"$p_{{\\max}}$={pval.group(1)}")
            if eval_:
                params.append(f"$H_{{\\theta}}$={eval_.group(1)}")
            cfg_display = f"Adaptive ({', '.join(params)})"

        pareto_mark = r" $\star$" if r["pareto"] else ""
        acc_str = f"${r['accuracy_mean']*100:.1f} \\pm {r['accuracy_std']*100:.1f}$"
        ece_str = f"${r['ece_mean']:.4f}$"
        tok_str = f"${r['tokens_mean']:.0f}$"
        exp_str = f"${r['experts_mean']:.1f}$"

        lines.append(
            f"  {r['benchmark'].upper()} & {cfg_display}{pareto_mark} & "
            f"{acc_str} & {ece_str} & {tok_str} & {exp_str} & {r['n_seeds']} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{7}{l}{\footnotesize $\star$ = Pareto-optimal (tokens $\to$ accuracy). "
        r"\textbf{Partial data}: sweep in progress.} \\",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    output_path.write_text("\n".join(lines))
    print(f"  Saved: {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Partial Pareto analysis (no LLM)")
    parser.add_argument(
        "--results_dir", type=str,
        default=str(PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "adaptive_council"),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = PROJECT_ROOT / "experiments" / "adaptive_council"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading DONE results from: {results_dir}")
    results = load_done_results(results_dir)
    print(f"Loaded {len(results)} DONE result files")

    if not results:
        print("No DONE results. Exiting.")
        return

    benchmarks = sorted(set(r["benchmark"] for r in results))
    all_agg = {}

    for bench in benchmarks:
        agg = aggregate(results, bench)
        all_agg[bench] = agg
        print(f"\n  {bench.upper()}: {len(agg)} configs")

        plot_pareto(agg, bench, "accuracy", figures_dir / f"partial_pareto_accuracy_{bench}.pdf",
                    minimize_y=False, ylabel="Accuracy (%)", title_suffix="Tokens vs Accuracy")
        plot_pareto(agg, bench, "ece", figures_dir / f"partial_pareto_ece_{bench}.pdf",
                    minimize_y=True, ylabel="ECE (lower is better)", title_suffix="Tokens vs ECE")
        plot_experts_dist(results, bench, figures_dir / f"partial_experts_used_{bench}.pdf")

    rows = write_pareto_csv(all_agg, output_dir / "partial_pareto_points.csv")
    write_report(all_agg, rows, output_dir / "partial_pareto_report.md")

    # --- Fixed-name combined Pareto figure ---
    plot_combined_pareto(all_agg, figures_dir / "adaptive_pareto_partial.pdf")

    # --- LaTeX operating-points table (<=8 rows) ---
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_operating_points_tex(all_agg, tables_dir / "adaptive_operating_points_partial.tex")


if __name__ == "__main__":
    main()
