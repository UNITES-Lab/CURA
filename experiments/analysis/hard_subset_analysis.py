#!/usr/bin/env python3
"""
Hard vs Easy Subset Analysis for Adaptive Council Experiments.

Classifies samples as hard or easy based on single-model confidence and
uncertainty, then compares each adaptive-council configuration's accuracy,
ECE, and token usage on the two subsets.

Hard sample criteria (based on the ``single`` config):
    confidence < 0.6  OR  uncertainty > 0.3

Usage:
    python experiments/analysis/hard_subset_analysis.py \
        --results_dir experiments/results/20260220T233407Z/adaptive_council

    # Custom thresholds
    python experiments/analysis/hard_subset_analysis.py \
        --results_dir experiments/results/20260220T233407Z/adaptive_council \
        --conf_threshold 0.7 --unc_threshold 0.25
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project root on sys.path so ``cura`` is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cura.aggregation import bootstrap_accuracy_ci, compute_ece


# ============================================================================
# Data loading
# ============================================================================

def load_results(results_dir: Path, benchmark: str) -> dict[str, dict]:
    """
    Load result JSONs for *benchmark*, keyed by config label.

    Returns:
        Dict mapping label -> result dict (with ``per_sample`` list).
    """
    by_label: dict[str, dict] = {}

    for json_file in sorted(results_dir.glob(f"{benchmark}_*.json")):
        if json_file.name.endswith("_summary.json"):
            continue
        if "run_meta" in json_file.name:
            continue
        try:
            with open(json_file) as f:
                data = json.load(f)
            label = data.get("label", "unknown")
            by_label[label] = data
        except Exception as e:
            print(f"Warning: skipping {json_file.name}: {e}")

    return by_label


# ============================================================================
# Hard / easy classification
# ============================================================================

def classify_samples(
    single_result: dict,
    conf_threshold: float = 0.6,
    unc_threshold: float = 0.3,
) -> tuple[set[str], set[str]]:
    """
    Split sample IDs into hard and easy sets based on the single-model run.

    A sample is **hard** when:
        confidence < conf_threshold  OR  uncertainty > unc_threshold

    Args:
        single_result: Result dict for the ``single`` config.
        conf_threshold: Confidence below which a sample is hard.
        unc_threshold: Uncertainty above which a sample is hard.

    Returns:
        (hard_ids, easy_ids) -- sets of sample_id strings.
    """
    hard_ids: set[str] = set()
    easy_ids: set[str] = set()

    for sample in single_result["per_sample"]:
        sid = sample["sample_id"]
        conf = sample["confidence"]
        unc = sample["uncertainty"]

        if conf < conf_threshold or unc > unc_threshold:
            hard_ids.add(sid)
        else:
            easy_ids.add(sid)

    return hard_ids, easy_ids


# ============================================================================
# Subset metric computation
# ============================================================================

def compute_subset_metrics(
    per_sample: list[dict],
    subset_ids: set[str],
) -> dict:
    """
    Compute accuracy (with bootstrap CI), ECE, and average tokens for
    the samples whose ``sample_id`` is in *subset_ids*.

    Returns:
        Dict with keys: n, accuracy, ci_lo, ci_hi, ece, avg_tokens.
    """
    subset = [s for s in per_sample if s["sample_id"] in subset_ids]
    n = len(subset)

    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "ece": 0.0,
            "avg_tokens": 0.0,
        }

    correct = [s["is_correct"] for s in subset]
    confidences = [s["confidence"] for s in subset]
    predictions = [s["prediction"] for s in subset]
    ground_truths = [s["ground_truth"] for s in subset]
    tokens = [s["tokens"] for s in subset]

    # Bootstrap CI for accuracy
    acc_ci = bootstrap_accuracy_ci(correct, n_bootstrap=10000, seed=42)

    # ECE on subset (skip samples with zero confidence, which indicate errors)
    valid = [(c, p, g) for c, p, g in zip(confidences, predictions, ground_truths) if c > 0]
    if valid:
        v_confs, v_preds, v_truths = zip(*valid)
        cal = compute_ece(list(v_confs), list(v_preds), list(v_truths))
        ece = cal.ece
    else:
        ece = 0.0

    return {
        "n": n,
        "accuracy": acc_ci["accuracy"],
        "ci_lo": acc_ci["ci_lo"],
        "ci_hi": acc_ci["ci_hi"],
        "ece": round(ece, 4),
        "avg_tokens": round(float(np.mean(tokens)), 1),
    }


# ============================================================================
# Pretty-print helpers
# ============================================================================

HEADER_FMT = (
    "{label:12s}  {subset:6s}  {n:>5s}  {acc:>14s}  {ece:>8s}  {tokens:>10s}"
)

ROW_FMT = (
    "{label:12s}  {subset:6s}  {n:>5d}  "
    "{acc:>5.1f}% [{ci_lo:>5.1f}, {ci_hi:>5.1f}]  "
    "{ece:>8.4f}  {tokens:>10.1f}"
)


def print_summary_table(analysis: dict) -> None:
    """Print a human-readable summary table to stdout."""
    print()
    print("=" * 80)
    print("HARD vs EASY SUBSET ANALYSIS")
    print("=" * 80)
    print(f"  Confidence threshold : < {analysis['conf_threshold']}")
    print(f"  Uncertainty threshold: > {analysis['unc_threshold']}")
    print(f"  Hard samples         : {analysis['n_hard']}")
    print(f"  Easy samples         : {analysis['n_easy']}")
    print()

    header = HEADER_FMT.format(
        label="Config",
        subset="Subset",
        n="N",
        acc="Accuracy [95%CI]",
        ece="ECE",
        tokens="Avg Tokens",
    )
    print(header)
    print("-" * 80)

    for entry in analysis["configs"]:
        label = entry["label"]
        for subset_name in ("hard", "easy", "all"):
            m = entry[subset_name]
            print(ROW_FMT.format(
                label=label if subset_name == "hard" else "",
                subset=subset_name,
                n=m["n"],
                acc=m["accuracy"] * 100,
                ci_lo=m["ci_lo"] * 100,
                ci_hi=m["ci_hi"] * 100,
                ece=m["ece"],
                tokens=m["avg_tokens"],
            ))
        print()

    # Highlight: accuracy delta on hard subset vs single baseline
    single_hard = None
    for entry in analysis["configs"]:
        if entry["label"] == "single":
            single_hard = entry["hard"]
            break

    if single_hard is not None and single_hard["n"] > 0:
        print("-" * 80)
        print("Accuracy delta on HARD subset vs single baseline:")
        for entry in analysis["configs"]:
            if entry["label"] == "single":
                continue
            delta = entry["hard"]["accuracy"] - single_hard["accuracy"]
            sign = "+" if delta >= 0 else ""
            tok_ratio = (
                entry["hard"]["avg_tokens"] / single_hard["avg_tokens"]
                if single_hard["avg_tokens"] > 0
                else float("inf")
            )
            print(
                f"  {entry['label']:12s}: {sign}{delta*100:.1f}pp  "
                f"(token ratio: {tok_ratio:.2f}x)"
            )

    # Highlight: token savings on easy subset vs fixed configs
    print()
    print("Token usage on EASY subset (efficiency check):")
    for entry in analysis["configs"]:
        easy_tok = entry["easy"]["avg_tokens"]
        all_tok = entry["all"]["avg_tokens"]
        savings = (1 - easy_tok / all_tok) * 100 if all_tok > 0 else 0.0
        print(
            f"  {entry['label']:12s}: "
            f"easy={easy_tok:,.0f}  all={all_tok:,.0f}  "
            f"savings={savings:.1f}%"
        )

    print("=" * 80)


# ============================================================================
# Main analysis logic
# ============================================================================

def run_analysis(
    results_dir: Path,
    benchmark: str,
    conf_threshold: float,
    unc_threshold: float,
) -> dict:
    """
    Run the full hard-vs-easy analysis.

    Returns:
        Analysis dict ready for JSON serialisation and printing.
    """
    by_label = load_results(results_dir, benchmark)

    if "single" not in by_label:
        print("ERROR: 'single' config result not found. Cannot classify hard/easy.")
        sys.exit(1)

    single_result = by_label["single"]

    # 1. Classify samples
    hard_ids, easy_ids = classify_samples(
        single_result,
        conf_threshold=conf_threshold,
        unc_threshold=unc_threshold,
    )
    all_ids = hard_ids | easy_ids

    print(f"Loaded {len(by_label)} configs: {list(by_label.keys())}")
    print(f"Total samples: {len(all_ids)}  |  Hard: {len(hard_ids)}  |  Easy: {len(easy_ids)}")

    # 2. For each config, compute metrics on hard / easy / all subsets
    config_analyses = []

    # Deterministic ordering: single first, then sorted remaining
    label_order = ["single"] + sorted(l for l in by_label if l != "single")

    for label in label_order:
        result = by_label[label]
        per_sample = result["per_sample"]

        hard_metrics = compute_subset_metrics(per_sample, hard_ids)
        easy_metrics = compute_subset_metrics(per_sample, easy_ids)
        all_metrics = compute_subset_metrics(per_sample, all_ids)

        config_analyses.append({
            "label": label,
            "hard": hard_metrics,
            "easy": easy_metrics,
            "all": all_metrics,
        })

    analysis = {
        "benchmark": benchmark,
        "results_dir": str(results_dir),
        "conf_threshold": conf_threshold,
        "unc_threshold": unc_threshold,
        "n_hard": len(hard_ids),
        "n_easy": len(easy_ids),
        "hard_sample_ids": sorted(hard_ids),
        "easy_sample_ids": sorted(easy_ids),
        "configs": config_analyses,
    }

    return analysis


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Analyse accuracy/ECE/tokens on hard vs easy sample subsets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="experiments/results/20260220T233407Z/adaptive_council",
        help="Directory containing per-config result JSONs",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="medmcqa",
        help="Benchmark name prefix for JSON filenames (default: medmcqa)",
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=0.6,
        help="Confidence below which a sample is hard (default: 0.6)",
    )
    parser.add_argument(
        "--unc_threshold",
        type=float,
        default=0.3,
        help="Uncertainty above which a sample is hard (default: 0.3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for output JSON (default: <results_dir>/hard_subset_analysis.json)",
    )
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / args.results_dir
    if not results_dir.exists():
        print(f"ERROR: results directory not found: {results_dir}")
        sys.exit(1)

    analysis = run_analysis(
        results_dir=results_dir,
        benchmark=args.benchmark,
        conf_threshold=args.conf_threshold,
        unc_threshold=args.unc_threshold,
    )

    # Print summary
    print_summary_table(analysis)

    # Save JSON
    output_path = (
        Path(args.output)
        if args.output
        else results_dir / "hard_subset_analysis.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
