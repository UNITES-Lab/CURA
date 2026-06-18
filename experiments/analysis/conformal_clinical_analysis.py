#!/usr/bin/env python3
"""
Conformal Clinical Analysis — singleton rate, set-size-when-wrong, safety properties.

Produces paper-ready metrics showing that conformal prediction sets provide
clinically meaningful safety guarantees:
  - Two orthogonal axes: top-1 correctness × conformal coverage
  - Singleton rate (how often the model is decisive)
  - Rescue rate (GT in set when argmax wrong)
  - 4 conditional mean set sizes

Outputs per-benchmark/alpha JSON + CSV files.

Usage:
    python experiments/analysis/conformal_clinical_analysis.py
    python experiments/analysis/conformal_clinical_analysis.py --results_dir experiments/selective_prediction
"""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EPS = 1e-6  # tolerance for floating-point sanity checks


def analyze_conformal(conformal_path: str, alpha: str = "0.1") -> dict:
    """Analyze conformal prediction details for clinical insights.

    Separates samples along two orthogonal axes:
      Axis 1 (top-1 correctness): argmax_right vs argmax_wrong
      Axis 2 (conformal coverage): conformal_covered vs conformal_missed
    """
    with open(conformal_path) as f:
        data = json.load(f)

    alpha_data = data["per_alpha"].get(alpha)
    if not alpha_data:
        available = list(data["per_alpha"].keys())
        raise ValueError(f"Alpha {alpha} not found. Available: {available}")

    details = alpha_data["details"]
    test_info = alpha_data["test"]
    cal_info = alpha_data["calibration"]
    n_test = len(details)

    # --- Two orthogonal axes ---
    # Axis 1: top-1 (argmax) correctness
    argmax_right = [d for d in details if d["argmax"] == d["ground_truth"]]
    argmax_wrong = [d for d in details if d["argmax"] != d["ground_truth"]]

    # Axis 2: conformal coverage (contains_gt)
    conformal_covered = [d for d in details if d["contains_gt"]]
    conformal_missed = [d for d in details if not d["contains_gt"]]

    # --- 4-cell cross-tabulation ---
    right_covered = [d for d in argmax_right if d["contains_gt"]]
    right_missed = [d for d in argmax_right if not d["contains_gt"]]
    wrong_covered = [d for d in argmax_wrong if d["contains_gt"]]  # "rescued"
    wrong_missed = [d for d in argmax_wrong if not d["contains_gt"]]

    # --- Sanity assert 1: rescued samples must have set_size >= 2 ---
    # If argmax != GT but GT is in the prediction set, the set must contain
    # at least the argmax element AND the GT element => size >= 2.
    for d in wrong_covered:
        assert d["set_size"] >= 2, (
            f"Rescued sample has set_size={d['set_size']} < 2. "
            f"argmax={d['argmax']}, gt={d['ground_truth']}, "
            f"prediction_set={d['prediction_set']}"
        )

    # --- Derived metrics ---
    singleton_count = sum(1 for d in details if d["set_size"] == 1)
    singleton_rate = singleton_count / n_test if n_test > 0 else 0
    singletons = [d for d in details if d["set_size"] == 1]
    singleton_accuracy = (
        sum(1 for d in singletons if d["contains_gt"]) / len(singletons)
        if singletons else 0
    )

    argmax_accuracy = len(argmax_right) / n_test if n_test > 0 else 0
    rescue_rate = len(wrong_covered) / len(argmax_wrong) if argmax_wrong else 0

    # 4 conditional mean set sizes
    def mean_size(items):
        if not items:
            return 0.0
        return sum(d["set_size"] for d in items) / len(items)

    avg_size_argmax_right = mean_size(argmax_right)
    avg_size_argmax_wrong = mean_size(argmax_wrong)
    avg_size_covered = mean_size(conformal_covered)
    avg_size_missed = mean_size(conformal_missed)

    # --- Sanity assert 2: E[|S| | top1_wrong] >= 1 + rescue_rate - eps ---
    # Proof: each rescued sample contributes set_size >= 2 to the sum,
    # each non-rescued sample contributes set_size >= 1.
    # So mean >= (2*n_rescued + 1*(n_wrong - n_rescued)) / n_wrong = 1 + rescue_rate.
    if argmax_wrong:
        lower_bound = 1.0 + rescue_rate
        assert avg_size_argmax_wrong >= lower_bound - EPS, (
            f"E[|S| | top1_wrong] = {avg_size_argmax_wrong:.4f} < "
            f"1 + rescue_rate = {lower_bound:.4f}. "
            f"This violates the set-size lower bound."
        )

    # Set size distribution helper
    def size_dist(items):
        dist = {}
        for d in items:
            s = d["set_size"]
            dist[s] = dist.get(s, 0) + 1
        return dict(sorted(dist.items()))

    # Non-singleton analysis
    non_singletons = [d for d in details if d["set_size"] > 1]
    non_singleton_coverage = (
        sum(1 for d in non_singletons if d["contains_gt"]) / len(non_singletons)
        if non_singletons else 0
    )

    return {
        # Identifiers
        "file": conformal_path,
        "alpha": float(alpha),
        "seed": data.get("seed"),
        "q_hat": cal_info.get("q_hat"),
        # Sample sizes
        "n_cal": data["n_cal"],
        "n_test": n_test,
        # Conformal coverage
        "coverage": test_info["empirical_coverage"],
        "coverage_ci_95": test_info.get("coverage_ci_95", []),
        "avg_set_size": test_info["avg_set_size"],
        "set_size_distribution": test_info["set_size_distribution"],
        # 4-cell counts (top1 x conformal)
        "n_right_covered": len(right_covered),
        "n_right_missed": len(right_missed),
        "n_wrong_covered": len(wrong_covered),   # = rescue_count
        "n_wrong_missed": len(wrong_missed),
        # Marginals
        "n_argmax_right": len(argmax_right),
        "n_argmax_wrong": len(argmax_wrong),
        "n_conformal_covered": len(conformal_covered),
        "n_conformal_missed": len(conformal_missed),
        # Rates
        "argmax_accuracy": round(argmax_accuracy, 4),
        "rescue_count": len(wrong_covered),
        "rescue_rate": round(rescue_rate, 4),
        "singleton_rate": round(singleton_rate, 4),
        "singleton_count": singleton_count,
        "singleton_accuracy": round(singleton_accuracy, 4),
        # 4 conditional mean set sizes
        "avg_set_size_when_argmax_right": round(avg_size_argmax_right, 3),
        "avg_set_size_when_argmax_wrong": round(avg_size_argmax_wrong, 3),
        "avg_set_size_when_covered": round(avg_size_covered, 3),
        "avg_set_size_when_missed": round(avg_size_missed, 3),
        # Set size distributions by axis
        "set_size_dist_argmax_right": size_dist(argmax_right),
        "set_size_dist_argmax_wrong": size_dist(argmax_wrong),
        # Non-singleton
        "non_singleton_count": len(non_singletons),
        "non_singleton_coverage": round(non_singleton_coverage, 4),
    }


# CSV column order for per-benchmark/alpha output
CSV_COLUMNS = [
    "benchmark", "alpha", "seed", "q_hat", "n_cal", "n_test",
    "coverage", "coverage_ci_lower", "coverage_ci_upper", "avg_set_size",
    "argmax_accuracy",
    "n_argmax_right", "n_argmax_wrong",
    "n_conformal_covered", "n_conformal_missed",
    "n_right_covered", "n_right_missed", "n_wrong_covered", "n_wrong_missed",
    "rescue_count", "rescue_rate",
    "singleton_count", "singleton_rate", "singleton_accuracy",
    "avg_set_size_when_argmax_right", "avg_set_size_when_argmax_wrong",
    "avg_set_size_when_covered", "avg_set_size_when_missed",
    "non_singleton_count", "non_singleton_coverage",
]


def write_per_benchmark_outputs(result: dict, benchmark: str, output_dir: Path):
    """Write per-benchmark/alpha JSON and CSV files."""
    alpha_str = str(result["alpha"]).replace(".", "")
    base = f"conformal_clinical_summary_{benchmark}_a{alpha_str}"

    # Flatten coverage CI for CSV
    ci = result.get("coverage_ci_95", [])
    flat = dict(result)
    flat["benchmark"] = benchmark
    flat["coverage_ci_lower"] = ci[0] if len(ci) >= 1 else ""
    flat["coverage_ci_upper"] = ci[1] if len(ci) >= 2 else ""

    # JSON
    json_path = output_dir / f"{base}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    # CSV
    csv_path = output_dir / f"{base}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(flat)

    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="Conformal clinical analysis")
    parser.add_argument(
        "--results_dir", type=str,
        default=str(PROJECT_ROOT / "experiments" / "selective_prediction"),
        help="Directory containing conformal result JSONs",
    )
    parser.add_argument(
        "--alphas", type=str, default="0.05,0.1,0.2",
        help="Comma-separated alpha levels to analyze",
    )
    args = parser.parse_args()

    alphas = [a.strip() for a in args.alphas.split(",")]

    # Find conformal source files (exclude analysis outputs)
    all_json = sorted(Path(args.results_dir).rglob("conformal_*.json"))
    conformal_files = [
        f for f in all_json
        if "clinical_" not in f.name and "summary_" not in f.name
    ]
    if not conformal_files:
        print(f"No conformal source files found in {args.results_dir}")
        return

    print(f"Found {len(conformal_files)} conformal source file(s):")
    for cf in conformal_files:
        print(f"  {cf}")

    all_results = []
    for cf in conformal_files:
        bench = cf.parent.name
        output_dir = cf.parent
        for alpha in alphas:
            try:
                result = analyze_conformal(str(cf), alpha)
                result["benchmark"] = bench
                all_results.append(result)

                # Write per-benchmark/alpha outputs
                jp, cp = write_per_benchmark_outputs(result, bench, output_dir)

                print(f"\n{'='*70}")
                print(f"  {bench.upper()} | alpha={alpha}")
                print(f"{'='*70}")
                print(f"  seed={result['seed']}  q_hat={result['q_hat']:.6g}")
                print(f"  n_cal={result['n_cal']}  n_test={result['n_test']}")
                print(f"  Coverage: {result['coverage']:.3f}  CI_95={result['coverage_ci_95']}")
                print(f"  Avg set size: {result['avg_set_size']:.2f}")
                print(f"  Argmax (top-1) accuracy: {result['argmax_accuracy']:.1%}")
                print(f"  Singleton rate: {result['singleton_rate']:.1%} ({result['singleton_count']}/{result['n_test']})")
                print(f"  Singleton accuracy: {result['singleton_accuracy']:.1%}")
                print()
                print(f"  --- 4-cell cross-tab (top1 x conformal) ---")
                print(f"                     | covered | missed | total")
                print(f"    argmax right      | {result['n_right_covered']:>7} | {result['n_right_missed']:>6} | {result['n_argmax_right']:>5}")
                print(f"    argmax wrong      | {result['n_wrong_covered']:>7} | {result['n_wrong_missed']:>6} | {result['n_argmax_wrong']:>5}")
                print(f"    total             | {result['n_conformal_covered']:>7} | {result['n_conformal_missed']:>6} | {result['n_test']:>5}")
                print()
                print(f"  Conditional mean |S|:")
                print(f"    E[|S| | argmax right]: {result['avg_set_size_when_argmax_right']:.3f}")
                print(f"    E[|S| | argmax wrong]: {result['avg_set_size_when_argmax_wrong']:.3f}")
                print(f"    E[|S| | covered]:      {result['avg_set_size_when_covered']:.3f}")
                print(f"    E[|S| | missed]:       {result['avg_set_size_when_missed']:.3f}")
                print()
                print(f"  Rescue: {result['rescue_count']}/{result['n_argmax_wrong']} = {result['rescue_rate']:.1%}")
                print(f"  Non-singleton coverage: {result['non_singleton_coverage']:.1%} ({result['non_singleton_count']} samples)")
                print(f"  -> {jp.name}, {cp.name}")

            except Exception as e:
                print(f"  Error analyzing {cf} alpha={alpha}: {e}")
                raise

    # Save combined results
    output_path = Path(args.results_dir) / "conformal_clinical_analysis.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nSaved combined analysis to: {output_path}")

    # Summary CSV (all benchmarks x alphas in one file)
    summary_csv = Path(args.results_dir) / "conformal_clinical_analysis.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            ci = r.get("coverage_ci_95", [])
            flat = dict(r)
            flat["coverage_ci_lower"] = ci[0] if len(ci) >= 1 else ""
            flat["coverage_ci_upper"] = ci[1] if len(ci) >= 2 else ""
            writer.writerow(flat)
    print(f"Saved summary CSV to: {summary_csv}")


if __name__ == "__main__":
    main()
