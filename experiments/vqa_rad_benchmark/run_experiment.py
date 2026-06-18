#!/usr/bin/env python3
"""
run_experiment.py
VQA-RAD Benchmark: Baseline vs Expert Panel vs Expert Debate

Evaluates the CURA multi-agent pipeline on VQA-RAD, a radiology
visual question answering benchmark with 315 images and 3,515 QA pairs.

Three pipeline modes are compared:
1. Baseline — Single LLM (GPT-4.1) direct prompting with image
2. Expert Panel — Multi-agent panel (2 experts + moderator) with image
3. Expert Debate — Two experts iteratively debate (up to 3 rounds) with image

All modes receive the same base64-encoded radiology image and MCQ prompt.

Usage:
    python run_experiment.py
    python run_experiment.py --n_samples 200
    python run_experiment.py --modes baseline expert_panel
"""

import argparse
import json
import sys
import os
import shutil
from pathlib import Path
from datetime import datetime

# Resolve paths
EXPERIMENT_DIR = Path(__file__).parent
CURA_ROOT = EXPERIMENT_DIR.parent.parent  # CURA/
BENCHMARK_DIR = CURA_ROOT / "benchmark"

# Add CURA root to path so benchmark imports work
sys.path.insert(0, str(CURA_ROOT))
sys.path.insert(0, str(BENCHMARK_DIR))

from run_benchmark import run_benchmark, save_results, load_vqa_rad


def save_vqa_metadata(n_samples: int, output_dir: Path):
    """
    Load VQA-RAD samples and save metadata (answer_type, original_answer)
    keyed by sample_id. This is needed because PredictionResult does not
    preserve BenchmarkSample.metadata in the saved JSON.
    """
    samples = load_vqa_rad(n_samples)
    metadata = {}
    for s in samples:
        metadata[s.id] = {
            "answer_type": s.metadata.get("answer_type", "CLOSED"),
            "original_answer": s.metadata.get("original_answer", ""),
            "question": s.question,
            "options": s.options,
            "ground_truth": s.ground_truth,
            "image_path": s.image_path,
        }
    meta_path = output_dir / "vqa_rad_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved VQA-RAD metadata ({len(metadata)} samples) to {meta_path}")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="VQA-RAD Benchmark: Baseline vs Expert Panel vs Expert Debate"
    )
    parser.add_argument(
        "--n_samples", type=int, default=100,
        help="Number of VQA-RAD samples to evaluate (default: 100)"
    )
    parser.add_argument(
        "--modes", nargs="+",
        default=["baseline", "expert_panel", "expert_debate"],
        choices=["baseline", "expert_panel", "expert_debate"],
        help="Pipeline modes to evaluate (default: all three)"
    )
    parser.add_argument(
        "--num_experts", type=int, default=2,
        help="Number of experts for panel mode (default: 2)"
    )
    parser.add_argument(
        "--num_workers", type=int, default=10,
        help="Number of parallel workers (default: 10)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="LLM model name (default: azure-gpt-4.1)"
    )
    args = parser.parse_args()

    results_dir = EXPERIMENT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("VQA-RAD Benchmark Experiment")
    print("CURA Multi-Agent Pipeline Evaluation")
    print("=" * 70)
    print(f"Samples:    {args.n_samples}")
    print(f"Modes:      {', '.join(args.modes)}")
    print(f"Experts:    {args.num_experts}")
    print(f"Workers:    {args.num_workers}")
    print(f"Output:     {results_dir}")
    print("=" * 70)

    # Step 1: Save VQA-RAD metadata for figure generation
    print("\n[Step 1] Saving VQA-RAD metadata")
    print("-" * 40)
    metadata = save_vqa_metadata(args.n_samples, results_dir)

    # Step 2: Run benchmark for each mode
    all_results = []
    for mode in args.modes:
        print(f"\n[Step 2] Running mode: {mode}")
        print("-" * 40)

        result = run_benchmark(
            benchmark="vqa_rad",
            mode=mode,
            n_samples=args.n_samples,
            num_experts=args.num_experts,
            verbose=True,
            model=args.model,
            num_workers=args.num_workers,
        )
        all_results.append(result)

        # Save each result immediately (in case later modes fail)
        save_results([result], results_dir)

    # Step 3: Save combined summary report
    print(f"\n[Step 3] Saving summary report")
    print("-" * 40)

    summary = {
        "timestamp": timestamp,
        "config": {
            "n_samples": args.n_samples,
            "modes": args.modes,
            "num_experts": args.num_experts,
            "num_workers": args.num_workers,
            "model": args.model or "azure-gpt-4.1 (default)",
            "benchmark": "vqa_rad",
            "dataset": "VQA-RAD (flaviagiammarino/vqa-rad, HuggingFace)",
        },
        "results": {},
    }

    for result in all_results:
        # Per-mode summary
        summary["results"][result.mode] = {
            "accuracy": result.accuracy,
            "n_correct": result.n_correct,
            "n_samples": result.n_samples,
            "avg_latency_ms": result.avg_latency_ms,
        }

        # Compute per-question-type accuracy
        closed_correct = 0
        closed_total = 0
        open_correct = 0
        open_total = 0
        for pred in result.predictions:
            sid = pred.sample_id
            if sid in metadata:
                atype = metadata[sid]["answer_type"]
                if atype == "CLOSED":
                    closed_total += 1
                    if pred.is_correct:
                        closed_correct += 1
                else:
                    open_total += 1
                    if pred.is_correct:
                        open_correct += 1

        summary["results"][result.mode]["closed"] = {
            "accuracy": closed_correct / closed_total if closed_total > 0 else 0.0,
            "n_correct": closed_correct,
            "n_total": closed_total,
        }
        summary["results"][result.mode]["open"] = {
            "accuracy": open_correct / open_total if open_total > 0 else 0.0,
            "n_correct": open_correct,
            "n_total": open_total,
        }

    summary_path = results_dir / f"experiment_summary_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print(f"\n{'=' * 70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Mode':<18} {'Accuracy':>10} {'Closed':>10} {'Open':>10} {'Latency':>12}")
    print("-" * 70)
    for mode in args.modes:
        r = summary["results"].get(mode, {})
        acc = r.get("accuracy", 0) * 100
        cl = r.get("closed", {}).get("accuracy", 0) * 100
        op = r.get("open", {}).get("accuracy", 0) * 100
        lat = r.get("avg_latency_ms", 0)
        print(f"{mode:<18} {acc:>9.1f}% {cl:>9.1f}% {op:>9.1f}% {lat:>10.0f}ms")
    print("-" * 70)

    print(f"\n[Results saved]")
    print(f"  * {summary_path}")
    print(f"  * {results_dir}/vqa_rad_metadata.json")
    for r in all_results:
        fname = f"vqa_rad_{r.mode}_{r.timestamp.replace(':', '-')}.json"
        print(f"  * {results_dir / fname}")

    return all_results


if __name__ == "__main__":
    main()
