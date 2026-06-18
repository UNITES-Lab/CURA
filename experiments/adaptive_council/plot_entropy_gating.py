#!/usr/bin/env python3
"""
Plot entropy-gating analysis: shows that the entropy threshold (not pmax)
controls early stopping in the adaptive council.

Reads partial_pareto_points.csv (no LLM calls).

Outputs:
  figures/entropy_gating_avg_experts.pdf
  figures/entropy_gating_full_escalation.pdf
  figures/experts_vs_tokens.pdf

Usage:
    python experiments/adaptive_council/plot_entropy_gating.py
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADAPTIVE_DIR = PROJECT_ROOT / "experiments" / "adaptive_council"
FIGURES_DIR = ADAPTIVE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Markers and colors for different pmax values
PMAX_STYLES = {
    0.6: {"marker": "o", "color": "#1f77b4", "label": "$p_{\\max}=0.6$"},
    0.7: {"marker": "s", "color": "#ff7f0e", "label": "$p_{\\max}=0.7$"},
    0.8: {"marker": "^", "color": "#2ca02c", "label": "$p_{\\max}=0.8$"},
    0.85: {"marker": "D", "color": "#d62728", "label": "$p_{\\max}=0.85$"},
    0.9: {"marker": "v", "color": "#9467bd", "label": "$p_{\\max}=0.9$"},
}


def load_adaptive_data(csv_path: Path) -> list[dict]:
    """Load only adaptive configs from partial_pareto_points.csv."""
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            config = row["config"]
            m = re.match(r"adaptive_p([\d.]+)_e([\d.]+)", config)
            if not m:
                continue
            pmax = float(m.group(1))
            entropy = float(m.group(2))

            # Compute full-escalation rate from stop_stage_hist
            hist_str = row.get("stop_stage_hist", "{}")
            try:
                hist = json.loads(hist_str)
            except json.JSONDecodeError:
                hist = {}

            total = sum(int(v) for v in hist.values())
            stage4_count = int(hist.get("4", 0))
            full_esc_rate = stage4_count / total if total > 0 else float("nan")

            rows.append({
                "benchmark": row["benchmark"],
                "config": config,
                "pmax": pmax,
                "entropy_threshold": entropy,
                "accuracy_mean": float(row["accuracy_mean"]),
                "accuracy_std": float(row["accuracy_std"]),
                "ece_mean": float(row["ece_mean"]),
                "tokens_mean": float(row["tokens_mean"]),
                "experts_mean": float(row["experts_mean"]),
                "full_esc_rate": full_esc_rate,
                "n_seeds": int(row["n_seeds"]),
                "total_samples": total,
            })
    return rows


def plot_entropy_vs_experts(data: list[dict], benchmark: str, output_path: Path):
    """Panel A: x=entropy_threshold, y=avg_experts_used, color/marker=pmax."""
    bdata = [d for d in data if d["benchmark"] == benchmark]
    if not bdata:
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))

    pmax_vals = sorted(set(d["pmax"] for d in bdata))
    for pm in pmax_vals:
        style = PMAX_STYLES.get(pm, {"marker": "x", "color": "gray", "label": f"$p_{{\\max}}$={pm}"})
        pts = sorted([d for d in bdata if d["pmax"] == pm], key=lambda d: d["entropy_threshold"])
        xs = [d["entropy_threshold"] for d in pts]
        ys = [d["experts_mean"] for d in pts]
        seeds_str = [f"n={d['n_seeds']}" for d in pts]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"],
                label=style["label"], linewidth=1.5, markersize=8)
        # Annotate seed count for multi-seed points
        for x, y, s, d in zip(xs, ys, seeds_str, pts):
            if d["n_seeds"] > 1:
                ax.annotate(s, (x, y), textcoords="offset points",
                            xytext=(4, -10), fontsize=6, alpha=0.6)

    # Reference lines
    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)
    ax.axhline(y=7.0, color="gray", linestyle=":", alpha=0.4, linewidth=0.8)
    ax.text(0.52, 1.1, "single expert", fontsize=7, color="gray", alpha=0.6)
    ax.text(0.52, 6.8, "full panel (7)", fontsize=7, color="gray", alpha=0.6)

    ax.set_xlabel("Entropy threshold $H_\\theta$", fontsize=11)
    ax.set_ylabel("Avg. experts used $\\bar{K}$", fontsize=11)
    ax.set_title(f"Entropy threshold controls expert count ({benchmark.upper()})", fontsize=11)
    ax.set_xlim(0.15, 0.55)
    ax.set_ylim(0, 7.8)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Partial data watermark
    ax.text(0.02, 0.98, "PARTIAL DATA", transform=ax.transAxes,
            fontsize=10, color="red", alpha=0.25, ha="left", va="top",
            fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_entropy_vs_full_escalation(data: list[dict], benchmark: str, output_path: Path):
    """Panel B: x=entropy_threshold, y=full_escalation_rate, color/marker=pmax."""
    bdata = [d for d in data if d["benchmark"] == benchmark and not np.isnan(d["full_esc_rate"])]
    if not bdata:
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))

    pmax_vals = sorted(set(d["pmax"] for d in bdata))
    for pm in pmax_vals:
        style = PMAX_STYLES.get(pm, {"marker": "x", "color": "gray", "label": f"$p_{{\\max}}$={pm}"})
        pts = sorted([d for d in bdata if d["pmax"] == pm], key=lambda d: d["entropy_threshold"])
        xs = [d["entropy_threshold"] for d in pts]
        ys = [d["full_esc_rate"] * 100 for d in pts]
        ax.plot(xs, ys, marker=style["marker"], color=style["color"],
                label=style["label"], linewidth=1.5, markersize=8)

    # 75% threshold line
    ax.axhline(y=75, color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax.text(0.16, 76.5, "deprioritization threshold (75%)", fontsize=7,
            color="red", alpha=0.7)

    ax.set_xlabel("Entropy threshold $H_\\theta$", fontsize=11)
    ax.set_ylabel("Full-escalation rate (%)", fontsize=11)
    ax.set_title(f"Full escalation rate vs. entropy threshold ({benchmark.upper()})", fontsize=11)
    ax.set_xlim(0.15, 0.55)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)

    ax.text(0.02, 0.98, "PARTIAL DATA", transform=ax.transAxes,
            fontsize=10, color="red", alpha=0.25, ha="left", va="top",
            fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_experts_vs_tokens(data: list[dict], benchmark: str, output_path: Path):
    """Panel C: x=avg_experts_used, y=avg_tokens (shows cost scaling)."""
    bdata = [d for d in data if d["benchmark"] == benchmark]
    if not bdata:
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))

    pmax_vals = sorted(set(d["pmax"] for d in bdata))
    for pm in pmax_vals:
        style = PMAX_STYLES.get(pm, {"marker": "x", "color": "gray", "label": f"$p_{{\\max}}$={pm}"})
        pts = [d for d in bdata if d["pmax"] == pm]
        xs = [d["experts_mean"] for d in pts]
        ys = [d["tokens_mean"] for d in pts]
        ax.scatter(xs, ys, marker=style["marker"], color=style["color"],
                   label=style["label"], s=60, edgecolors="black", linewidths=0.3)
        for d in pts:
            ax.annotate(f"e{d['entropy_threshold']}", (d["experts_mean"], d["tokens_mean"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=6, alpha=0.7)

    ax.set_xlabel("Avg. experts used $\\bar{K}$", fontsize=11)
    ax.set_ylabel("Avg. tokens per sample", fontsize=11)
    ax.set_title(f"Expert count vs. token cost ({benchmark.upper()})", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax.text(0.02, 0.98, "PARTIAL DATA", transform=ax.transAxes,
            fontsize=10, color="red", alpha=0.25, ha="left", va="top",
            fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def main():
    csv_path = ADAPTIVE_DIR / "partial_pareto_points.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run partial_pareto_report.py first.")
        sys.exit(1)

    data = load_adaptive_data(csv_path)
    print(f"Loaded {len(data)} adaptive configs from {csv_path.name}")

    benchmarks = sorted(set(d["benchmark"] for d in data))

    for bench in benchmarks:
        n_configs = len([d for d in data if d["benchmark"] == bench])
        print(f"\n  {bench.upper()}: {n_configs} adaptive configs")

        plot_entropy_vs_experts(
            data, bench,
            FIGURES_DIR / f"entropy_gating_avg_experts_{bench}.pdf",
        )
        plot_entropy_vs_full_escalation(
            data, bench,
            FIGURES_DIR / f"entropy_gating_full_escalation_{bench}.pdf",
        )
        plot_experts_vs_tokens(
            data, bench,
            FIGURES_DIR / f"experts_vs_tokens_{bench}.pdf",
        )

    # Also generate benchmark-agnostic versions for MedMCQA (primary benchmark)
    if "medmcqa" in benchmarks:
        import shutil
        for name in ["entropy_gating_avg_experts", "entropy_gating_full_escalation", "experts_vs_tokens"]:
            src = FIGURES_DIR / f"{name}_medmcqa.pdf"
            dst = FIGURES_DIR / f"{name}.pdf"
            if src.exists():
                shutil.copy2(src, dst)
                print(f"  Copied: {dst.name} (alias for medmcqa)")


if __name__ == "__main__":
    main()
