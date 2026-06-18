#!/usr/bin/env python3
"""
Ablation Study: Diversity Principle Validation.

This script runs ablation experiments to validate the "Diversity Principle":
- 7 diverse experts with different perspectives
- 7 copies of the same expert (Doctor persona repeated)

Key hypothesis: Cognitive diversity among experts drives calibration gains,
not ensemble scale. 7 diverse experts should outperform 7 identical copies.

Usage:
    python scripts/run_ablation_diversity.py --benchmark medqa --n_samples 50
    python scripts/run_ablation_diversity.py --benchmark all_text --n_samples 100
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict, field

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

# Import benchmark runner components
from benchmark.run_benchmark import (
    run_benchmark,
    BenchmarkResult,
    BENCHMARK_CONFIG,
)

# Import expert panel components
from cura.expert_panel import (
    ExpertPanel,
    ExpertPersona,
    DEFAULT_CLINICAL_EXPERTS,
    DOCTOR_PERSONA,
)


@dataclass
class AblationResult:
    """Result of ablation study."""
    benchmark: str
    n_samples: int
    timestamp: str

    # Diverse experts results
    diverse_accuracy: float
    diverse_ece: float
    diverse_n_correct: int

    # Copies results
    copies_accuracy: float
    copies_ece: float
    copies_n_correct: int

    # Comparison
    accuracy_gain: float  # diverse - copies
    ece_reduction: float  # copies - diverse (positive = diverse better)
    diversity_wins: bool


def create_copies_panel(num_experts: int = 7, model: str = None) -> ExpertPanel:
    """
    Create an expert panel with identical copies of the Doctor persona.

    This represents the "scaling hypothesis" - more experts of the same type.
    """
    # Create 7 copies of Doctor persona with slightly varied names
    copies = []
    for i in range(num_experts):
        copy = ExpertPersona(
            name=f"Doctor_{i+1}",
            title=DOCTOR_PERSONA.title,
            specialty=DOCTOR_PERSONA.specialty,
            perspective=DOCTOR_PERSONA.perspective,
            weight=DOCTOR_PERSONA.weight,
            default_confidence=DOCTOR_PERSONA.default_confidence,
        )
        copies.append(copy)

    panel = ExpertPanel(
        model=model,
        num_experts=num_experts,
        include_moderator=True,
    )
    # Override with copies
    panel.experts = copies
    return panel


def run_diverse_experiment(
    benchmark: str,
    n_samples: int,
    model: str = None,
) -> BenchmarkResult:
    """Run benchmark with diverse expert panel (default)."""
    print(f"\n{'='*60}")
    print("ABLATION: 7 DIVERSE EXPERTS")
    print(f"{'='*60}")

    return run_benchmark(
        benchmark=benchmark,
        mode="expert_panel",
        n_samples=n_samples,
        num_experts=7,  # Use all 7 diverse experts
        model=model,
        use_bayesian=True,  # Enable Bayesian for ECE calculation
    )


def run_copies_experiment(
    benchmark: str,
    n_samples: int,
    model: str = None,
) -> BenchmarkResult:
    """Run benchmark with copies of same expert."""
    print(f"\n{'='*60}")
    print("ABLATION: 7 COPIES OF DOCTOR")
    print(f"{'='*60}")

    # Temporarily patch ExpertPanel to use copies
    original_experts = DEFAULT_CLINICAL_EXPERTS.copy()

    # Create copies
    copies = []
    for i in range(7):
        copy = ExpertPersona(
            name=f"Doctor_{i+1}",
            title=DOCTOR_PERSONA.title,
            specialty=DOCTOR_PERSONA.specialty,
            perspective=DOCTOR_PERSONA.perspective,
            weight=DOCTOR_PERSONA.weight,
            default_confidence=DOCTOR_PERSONA.default_confidence,
        )
        copies.append(copy)

    # Monkey-patch the default experts list
    import cura.expert_panel as ep_module
    ep_module.DEFAULT_CLINICAL_EXPERTS = copies

    try:
        result = run_benchmark(
            benchmark=benchmark,
            mode="expert_panel",
            n_samples=n_samples,
            num_experts=7,
            model=model,
            use_bayesian=True,
        )
    finally:
        # Restore original experts
        ep_module.DEFAULT_CLINICAL_EXPERTS = original_experts

    return result


def run_ablation(
    benchmark: str,
    n_samples: int,
    model: str = None,
    output_dir: str = "benchmark/results/ablation",
) -> AblationResult:
    """
    Run full ablation study comparing diverse vs copies.

    Args:
        benchmark: Benchmark name
        n_samples: Number of samples
        model: LLM model
        output_dir: Output directory for results

    Returns:
        AblationResult with comparison metrics
    """
    print(f"\n{'='*70}")
    print(f"ABLATION STUDY: DIVERSITY PRINCIPLE")
    print(f"Benchmark: {benchmark}, Samples: {n_samples}")
    print(f"{'='*70}")

    # Run diverse experts
    diverse_result = run_diverse_experiment(benchmark, n_samples, model)

    # Run copies
    copies_result = run_copies_experiment(benchmark, n_samples, model)

    # Calculate comparison metrics
    accuracy_gain = diverse_result.accuracy - copies_result.accuracy
    ece_reduction = copies_result.ece - diverse_result.ece  # Positive = diverse better
    diversity_wins = diverse_result.accuracy > copies_result.accuracy

    result = AblationResult(
        benchmark=benchmark,
        n_samples=n_samples,
        timestamp=datetime.now().isoformat(),
        diverse_accuracy=diverse_result.accuracy,
        diverse_ece=diverse_result.ece,
        diverse_n_correct=diverse_result.n_correct,
        copies_accuracy=copies_result.accuracy,
        copies_ece=copies_result.ece,
        copies_n_correct=copies_result.n_correct,
        accuracy_gain=accuracy_gain,
        ece_reduction=ece_reduction,
        diversity_wins=diversity_wins,
    )

    # Print comparison
    print(f"\n{'='*70}")
    print("ABLATION RESULTS: DIVERSITY vs COPIES")
    print(f"{'='*70}")
    print(f"{'Metric':<20} {'Diverse':>12} {'Copies':>12} {'Δ':>12}")
    print(f"{'-'*56}")
    print(f"{'Accuracy':<20} {diverse_result.accuracy*100:>11.1f}% {copies_result.accuracy*100:>11.1f}% {accuracy_gain*100:>+11.1f}%")
    print(f"{'ECE (↓ better)':<20} {diverse_result.ece:>12.4f} {copies_result.ece:>12.4f} {-ece_reduction:>+12.4f}")
    print(f"{'N Correct':<20} {diverse_result.n_correct:>12} {copies_result.n_correct:>12} {diverse_result.n_correct - copies_result.n_correct:>+12}")
    print(f"{'-'*56}")
    print(f"DIVERSITY WINS: {'✓ YES' if diversity_wins else '✗ NO'}")

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = f"ablation_{benchmark}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = output_path / filename

    with open(filepath, 'w') as f:
        json.dump(asdict(result), f, indent=2)

    print(f"\nResults saved to: {filepath}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run ablation study: 7 diverse experts vs 7 copies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script validates the "Diversity Principle" from the paper:
- Hypothesis: Cognitive diversity drives calibration, not ensemble scale
- Test: 7 diverse experts vs 7 identical copies of Doctor

Expected outcome:
- Diverse experts should have higher accuracy
- Diverse experts should have lower ECE (better calibrated)

Examples:
    python scripts/run_ablation_diversity.py --benchmark medqa --n_samples 50
    python scripts/run_ablation_diversity.py --benchmark medmcqa --n_samples 100
        """
    )

    parser.add_argument("--benchmark", type=str, default="medqa",
                       choices=["medqa", "medmcqa", "mmlu", "nejm", "all_text"],
                       help="Benchmark to run")
    parser.add_argument("--n_samples", type=int, default=50,
                       help="Number of samples per condition")
    parser.add_argument("--model", type=str, default=None,
                       help="LLM model (default: azure-gpt-4.1)")
    parser.add_argument("--output_dir", type=str, default="benchmark/results/ablation",
                       help="Output directory for results")

    args = parser.parse_args()

    # Handle "all_text" as multiple benchmarks
    if args.benchmark == "all_text":
        benchmarks = ["medqa", "medmcqa", "mmlu", "nejm"]
        results = []
        for benchmark in benchmarks:
            try:
                result = run_ablation(
                    benchmark=benchmark,
                    n_samples=args.n_samples,
                    model=args.model,
                    output_dir=args.output_dir,
                )
                results.append(result)
            except Exception as e:
                print(f"[ERROR] {benchmark}: {e}")

        # Print aggregate summary
        if results:
            print(f"\n{'='*70}")
            print("AGGREGATE ABLATION RESULTS")
            print(f"{'='*70}")
            total_diverse_correct = sum(r.diverse_n_correct for r in results)
            total_copies_correct = sum(r.copies_n_correct for r in results)
            total_samples = sum(r.n_samples for r in results)
            avg_accuracy_gain = sum(r.accuracy_gain for r in results) / len(results)
            wins = sum(1 for r in results if r.diversity_wins)

            print(f"Benchmarks: {len(results)}")
            print(f"Diverse wins: {wins}/{len(results)}")
            print(f"Avg accuracy gain: {avg_accuracy_gain*100:+.1f}%")
            print(f"Total: Diverse {total_diverse_correct}/{total_samples} vs Copies {total_copies_correct}/{total_samples}")

    else:
        run_ablation(
            benchmark=args.benchmark,
            n_samples=args.n_samples,
            model=args.model,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
