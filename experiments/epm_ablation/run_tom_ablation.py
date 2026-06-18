#!/usr/bin/env python3
"""
Theory of Mind Ablation Study.

Runs the SAME benchmark pipeline with ToM on/off via the existing switches.
No new pipeline is created — this script is a thin wrapper over run_benchmark().

Ablation A (Critical): Sequential reading (baseline) vs Perspective-Aware (ToM)
    - Condition 1: --no-tom (current system)
    - Condition 2: --tom   (ToM-augmented expert panel)

Usage:
    python experiments/epm_ablation/run_tom_ablation.py --benchmark medqa --n_samples 100
    python experiments/epm_ablation/run_tom_ablation.py --benchmark medqa --n_samples 20 --num_experts 3
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

from benchmark.run_benchmark import run_benchmark, save_results


def run_ablation(
    benchmark: str = "medqa",
    n_samples: int = 100,
    num_experts: int = 2,
    model: str | None = None,
    num_workers: int = 10,
    use_bayesian: bool = True,
    output_dir: str = "experiments/epm_ablation/results",
):
    """
    Run the ToM ablation: baseline (no ToM) vs ToM-enabled.

    Both conditions use the SAME pipeline via run_benchmark() —
    only the use_tom flag differs.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("THEORY OF MIND ABLATION STUDY")
    print(f"Benchmark: {benchmark} | Samples: {n_samples} | Experts: {num_experts}")
    print(f"Bayesian: {use_bayesian} | Model: {model or 'default'}")
    print("=" * 70)

    # =========================================================================
    # Condition 1: Baseline (no ToM)
    # =========================================================================
    print("\n" + "=" * 70)
    print("CONDITION 1: BASELINE (no Theory of Mind)")
    print("=" * 70)

    baseline_result = run_benchmark(
        benchmark=benchmark,
        mode="expert_panel",
        n_samples=n_samples,
        num_experts=num_experts,
        verbose=True,
        model=model,
        num_workers=num_workers,
        use_bayesian=use_bayesian,
        use_tom=False,  # Explicitly OFF
    )

    # =========================================================================
    # Condition 2: ToM Enabled (Tier 1 - Perspective-Aware Prompting)
    # =========================================================================
    print("\n" + "=" * 70)
    print("CONDITION 2: THEORY OF MIND ENABLED (Perspective-Aware Prompting)")
    print("=" * 70)

    tom_result = run_benchmark(
        benchmark=benchmark,
        mode="expert_panel",
        n_samples=n_samples,
        num_experts=num_experts,
        verbose=True,
        model=model,
        num_workers=num_workers,
        use_bayesian=use_bayesian,
        use_tom=True,  # Explicitly ON
    )

    # =========================================================================
    # Compare Results
    # =========================================================================
    acc_baseline = baseline_result.accuracy
    acc_tom = tom_result.accuracy
    acc_diff = acc_tom - acc_baseline

    ece_baseline = baseline_result.ece
    ece_tom = tom_result.ece
    ece_diff = ece_tom - ece_baseline  # negative = ToM better

    print("\n" + "=" * 70)
    print("ABLATION RESULTS: Theory of Mind")
    print("=" * 70)
    print(f"{'Metric':<25} {'Baseline':>12} {'ToM':>12} {'Diff':>12}")
    print("-" * 61)
    print(f"{'Accuracy':<25} {acc_baseline*100:>11.1f}% {acc_tom*100:>11.1f}% {acc_diff*100:>+11.1f}%")
    print(f"{'ECE (lower=better)':<25} {ece_baseline:>12.4f} {ece_tom:>12.4f} {ece_diff:>+12.4f}")
    print(f"{'Avg Latency (ms)':<25} {baseline_result.avg_latency_ms:>12.0f} {tom_result.avg_latency_ms:>12.0f} {tom_result.avg_latency_ms - baseline_result.avg_latency_ms:>+12.0f}")
    print(f"{'N Correct':<25} {baseline_result.n_correct:>12d} {tom_result.n_correct:>12d} {tom_result.n_correct - baseline_result.n_correct:>+12d}")
    print("=" * 70)

    verdict = "ToM WINS" if acc_tom > acc_baseline else "BASELINE WINS" if acc_baseline > acc_tom else "TIE"
    print(f"\nVerdict: {verdict}")

    # Per-question comparison
    baseline_correct_ids = {p.sample_id for p in baseline_result.predictions if p.is_correct}
    tom_correct_ids = {p.sample_id for p in tom_result.predictions if p.is_correct}
    tom_fixed = tom_correct_ids - baseline_correct_ids  # ToM got right, baseline got wrong
    tom_broke = baseline_correct_ids - tom_correct_ids   # Baseline got right, ToM got wrong

    print(f"\nPer-question analysis:")
    print(f"  ToM fixed (baseline wrong → ToM right): {len(tom_fixed)}")
    print(f"  ToM broke (baseline right → ToM wrong): {len(tom_broke)}")
    print(f"  Both correct: {len(baseline_correct_ids & tom_correct_ids)}")
    print(f"  Both wrong:   {n_samples - len(baseline_correct_ids | tom_correct_ids)}")

    # Save ablation summary
    ablation_summary = {
        "timestamp": timestamp,
        "benchmark": benchmark,
        "n_samples": n_samples,
        "num_experts": num_experts,
        "model": model or "default",
        "use_bayesian": use_bayesian,
        "baseline_accuracy": acc_baseline,
        "baseline_ece": ece_baseline,
        "baseline_n_correct": baseline_result.n_correct,
        "baseline_avg_latency_ms": baseline_result.avg_latency_ms,
        "tom_accuracy": acc_tom,
        "tom_ece": ece_tom,
        "tom_n_correct": tom_result.n_correct,
        "tom_avg_latency_ms": tom_result.avg_latency_ms,
        "accuracy_diff": acc_diff,
        "ece_diff": ece_diff,
        "tom_fixed_count": len(tom_fixed),
        "tom_broke_count": len(tom_broke),
        "tom_fixed_ids": list(tom_fixed),
        "tom_broke_ids": list(tom_broke),
        "verdict": verdict,
    }

    summary_path = results_dir / f"tom_ablation_{benchmark}_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(ablation_summary, f, indent=2)
    print(f"\nAblation summary saved to: {summary_path}")

    # Save full results
    save_results([baseline_result], results_dir)
    save_results([tom_result], results_dir)

    return ablation_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Theory of Mind Ablation Study")
    parser.add_argument("--benchmark", type=str, default="medqa",
                       choices=["medqa", "medmcqa", "mmlu"],
                       help="Benchmark to run ablation on")
    parser.add_argument("--n_samples", type=int, default=100,
                       help="Number of samples (same for both conditions)")
    parser.add_argument("--num_experts", type=int, default=2,
                       help="Number of experts in the panel")
    parser.add_argument("--model", type=str, default=None,
                       help="LLM model to use")
    parser.add_argument("--num_workers", type=int, default=10,
                       help="Parallel workers")
    parser.add_argument("--no-bayesian", action="store_true",
                       help="Disable Bayesian aggregation")
    parser.add_argument("--output_dir", type=str, default="experiments/epm_ablation/results",
                       help="Output directory")

    args = parser.parse_args()

    run_ablation(
        benchmark=args.benchmark,
        n_samples=args.n_samples,
        num_experts=args.num_experts,
        model=args.model,
        num_workers=args.num_workers,
        use_bayesian=not args.no_bayesian,
        output_dir=args.output_dir,
    )
