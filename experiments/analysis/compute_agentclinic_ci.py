#!/usr/bin/env python3
"""
Compute bootstrap confidence intervals for AgentClinic experiment results.

Reads cases.jsonl files from a timestamped results directory, computes per-mode
accuracy with 95% bootstrap CIs, and performs paired bootstrap comparisons
between modes on the same dataset.

Outputs:
  - A summary table to stdout
  - A JSON file with all CIs at experiments/analysis/agentclinic_ci_results.json
"""

import json
import sys
from itertools import combinations
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root setup so we can import cura
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cura.aggregation import bootstrap_accuracy_ci, paired_bootstrap_ci

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "agentclinic"
OUTPUT_JSON = Path(__file__).resolve().parent / "agentclinic_ci_results.json"

MODES = ["uncertainty", "immediate", "fixed5"]


def load_cases(jsonl_path: Path) -> list[dict]:
    """Load a cases.jsonl file, returning a list of case dicts."""
    cases = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def get_correctness(case: dict) -> bool:
    """Extract correctness from a case dict.

    Checks for 'exact_match', 'is_correct', and 'correct' fields in that order.
    """
    if "exact_match" in case:
        return bool(case["exact_match"])
    if "is_correct" in case:
        return bool(case["is_correct"])
    if "correct" in case:
        return bool(case["correct"])
    raise KeyError(f"No correctness field found in case: {list(case.keys())}")


def discover_datasets() -> list[str]:
    """Discover unique dataset names from the results directory structure.

    Directory names follow the pattern: {dataset}_{mode}
    """
    datasets = set()
    if not RESULTS_DIR.exists():
        print(f"ERROR: Results directory not found: {RESULTS_DIR}", file=sys.stderr)
        sys.exit(1)

    for subdir in sorted(RESULTS_DIR.iterdir()):
        if subdir.is_dir():
            name = subdir.name
            for mode in MODES:
                suffix = f"_{mode}"
                if name.endswith(suffix):
                    dataset = name[: -len(suffix)]
                    datasets.add(dataset)
                    break
    return sorted(datasets)


def main():
    datasets = discover_datasets()
    if not datasets:
        print("ERROR: No datasets found.", file=sys.stderr)
        sys.exit(1)

    print(f"Discovered datasets: {datasets}")
    print(f"Modes: {MODES}")
    print(f"Results directory: {RESULTS_DIR}")
    print()

    # -----------------------------------------------------------------------
    # 1. Load all data, keyed by (dataset, mode)
    # -----------------------------------------------------------------------
    # all_cases[(dataset, mode)] -> list of case dicts
    all_cases: dict[tuple[str, str], list[dict]] = {}
    for dataset in datasets:
        for mode in MODES:
            subdir_name = f"{dataset}_{mode}"
            jsonl_path = RESULTS_DIR / subdir_name / "cases.jsonl"
            if not jsonl_path.exists():
                print(f"WARNING: Missing {jsonl_path}", file=sys.stderr)
                continue
            cases = load_cases(jsonl_path)
            all_cases[(dataset, mode)] = cases

    # -----------------------------------------------------------------------
    # 2. Compute per-mode accuracy with bootstrap 95% CI
    # -----------------------------------------------------------------------
    accuracy_results: dict[str, dict] = {}  # key: "dataset/mode"

    print("=" * 78)
    print(f"{'Dataset':<12} {'Mode':<14} {'N':>5} {'Accuracy':>10} {'95% CI':>22}")
    print("-" * 78)

    for dataset in datasets:
        for mode in MODES:
            key = (dataset, mode)
            if key not in all_cases:
                continue
            cases = all_cases[key]
            correct_flags = [get_correctness(c) for c in cases]
            ci = bootstrap_accuracy_ci(correct_flags)

            label = f"{dataset}/{mode}"
            accuracy_results[label] = {
                "dataset": dataset,
                "mode": mode,
                "n_samples": len(correct_flags),
                "accuracy": ci["accuracy"],
                "ci_lo": ci["ci_lo"],
                "ci_hi": ci["ci_hi"],
            }

            print(
                f"{dataset:<12} {mode:<14} {len(correct_flags):>5} "
                f"{ci['accuracy']:>10.4f} "
                f"[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]"
            )
        # Blank line between datasets
        print()

    # -----------------------------------------------------------------------
    # 3. Paired bootstrap comparisons between modes on the same dataset
    # -----------------------------------------------------------------------
    paired_results: dict[str, dict] = {}

    print("=" * 78)
    print("Paired Bootstrap Comparisons (same dataset, different modes)")
    print("=" * 78)
    print(
        f"{'Dataset':<12} {'A vs B':<30} "
        f"{'Diff':>8} {'95% CI':>22} {'p-value':>9}"
    )
    print("-" * 78)

    for dataset in datasets:
        mode_pairs = list(combinations(MODES, 2))
        for mode_a, mode_b in mode_pairs:
            key_a = (dataset, mode_a)
            key_b = (dataset, mode_b)
            if key_a not in all_cases or key_b not in all_cases:
                continue

            cases_a = all_cases[key_a]
            cases_b = all_cases[key_b]

            # Build scenario_id -> correctness maps for alignment
            correct_map_a = {c["scenario_id"]: get_correctness(c) for c in cases_a}
            correct_map_b = {c["scenario_id"]: get_correctness(c) for c in cases_b}

            # Find common scenario_ids (intersection), preserving order
            common_ids = sorted(set(correct_map_a.keys()) & set(correct_map_b.keys()))

            if len(common_ids) == 0:
                print(
                    f"{dataset:<12} {mode_a} vs {mode_b:<20} "
                    f"  -- no overlapping scenario_ids --"
                )
                continue

            paired_a = [correct_map_a[sid] for sid in common_ids]
            paired_b = [correct_map_b[sid] for sid in common_ids]

            result = paired_bootstrap_ci(paired_a, paired_b)

            comparison_label = f"{dataset}/{mode_a}_vs_{mode_b}"
            paired_results[comparison_label] = {
                "dataset": dataset,
                "mode_a": mode_a,
                "mode_b": mode_b,
                "n_paired_samples": result["n_samples"],
                "diff_mean": result["diff_mean"],
                "ci_lo": result["ci_lo"],
                "ci_hi": result["ci_hi"],
                "p_value": result["p_value"],
                "n_bootstrap": result["n_bootstrap"],
            }

            sig = "*" if result["p_value"] < 0.05 else ""
            print(
                f"{dataset:<12} {mode_a + ' vs ' + mode_b:<30} "
                f"{result['diff_mean']:>+8.4f} "
                f"[{result['ci_lo']:>+.4f}, {result['ci_hi']:>+.4f}] "
                f"{result['p_value']:>8.4f} {sig}"
            )

        print()

    # -----------------------------------------------------------------------
    # 4. Save all results to JSON
    # -----------------------------------------------------------------------
    output = {
        "description": (
            "Bootstrap confidence intervals for AgentClinic experiment. "
            "Accuracy CIs use 10000 bootstrap resamples with 95% confidence level. "
            "Paired comparisons test difference in accuracy (A - B) on shared scenario_ids."
        ),
        "results_dir": str(RESULTS_DIR),
        "accuracy": accuracy_results,
        "paired_comparisons": paired_results,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
