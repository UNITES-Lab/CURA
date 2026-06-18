#!/usr/bin/env python3
"""
Adaptive Council Evaluation Runner.

Sweeps multiple ExpertPanel configurations across medical benchmarks and
records accuracy, calibration (ECE/Brier), latency, token usage, and LLM
call counts.  Each configuration is evaluated over multiple random seeds
for statistical robustness.

Usage:
    python experiments/adaptive_council/run_adaptive_eval.py \
        --benchmark medmcqa --n_samples 50 --model azure-gpt-4.1

    # Run across multiple seeds
    python experiments/adaptive_council/run_adaptive_eval.py \
        --benchmark medqa --n_samples 100 --num_seeds 5

    # Custom output directory
    python experiments/adaptive_council/run_adaptive_eval.py \
        --benchmark medmcqa --output_dir results/adaptive_sweep
"""

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from cura.expert_panel import ExpertPanel, DEFAULT_ADAPTIVE_CONFIG
from cura.aggregation.bayesian import BayesianAggregator
from cura.aggregation.calibration import compute_ece, generate_reliability_diagram_data
from cura.usage_tracker import UsageTracker

# Reuse data loaders and answer extraction from the main benchmark runner
sys.path.insert(0, str(PROJECT_ROOT / "benchmark"))
from run_benchmark import (
    load_medmcqa,
    load_medqa,
    BenchmarkSample,
    extract_answer_from_text,
)


# =============================================================================
# Configurations to sweep
# =============================================================================

CONFIGS = [
    {
        "label": "single",
        "mode": "sequential",
        "num_experts": 1,
    },
    {
        "label": "fixed_3",
        "mode": "sequential",
        "num_experts": 3,
    },
    {
        "label": "fixed_5",
        "mode": "sequential",
        "num_experts": 5,
    },
    {
        "label": "fixed_7",
        "mode": "sequential",
        "num_experts": 7,
    },
    {
        "label": "adaptive",
        "mode": "adaptive",
        "adaptive_config": DEFAULT_ADAPTIVE_CONFIG,
    },
]


# =============================================================================
# Per-sample evaluation
# =============================================================================

def evaluate_sample(
    panel: ExpertPanel,
    sample: BenchmarkSample,
    aggregator: BayesianAggregator,
) -> dict:
    """
    Run a single sample through the expert panel and collect metrics.

    Returns a dict with keys:
        sample_id, ground_truth, prediction, is_correct, confidence,
        uncertainty, num_experts, latency_ms, llm_calls, tokens
    """
    all_labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    labels = all_labels[: len(sample.options)]
    options_str = "\n".join(f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options))
    full_question = f"{sample.question}\n\nOptions:\n{options_str}\n\nWhich option is correct? Provide the letter."

    # Reset usage tracker if present
    tracker: UsageTracker | None = panel._usage_tracker
    if tracker is not None:
        tracker.reset()

    t_start = time.time()

    result = panel.discuss(
        question=full_question,
        additional_context=sample.context or "",
        image_path=sample.image_path,
    )

    latency_ms = (time.time() - t_start) * 1000.0

    # For adaptive mode, use the Bayesian posterior argmax from the adaptive
    # meta (authoritative).  For sequential mode, compute Bayesian aggregation
    # from scratch.  Fall back to regex extraction from synthesis text only
    # when neither Bayesian source is available.
    adaptive_meta = result.get("adaptive_meta")
    bayesian = aggregator.aggregate(result, labels)
    confidence = bayesian.confidence
    uncertainty = bayesian.uncertainty

    if adaptive_meta and adaptive_meta.get("final_answer"):
        # Adaptive mode: use Bayesian posterior argmax computed during escalation
        pred = adaptive_meta["final_answer"]
    elif bayesian.selected_answer:
        # Sequential mode: use Bayesian aggregation computed above
        pred = bayesian.selected_answer
    else:
        # Fallback: regex extraction from moderator synthesis text
        synthesis = result.get("synthesis", "")
        pred = extract_answer_from_text(synthesis, labels) if synthesis else labels[0]

    # Assert: when adaptive_meta.final_answer exists, pred must match it
    if adaptive_meta and adaptive_meta.get("final_answer"):
        assert pred == adaptive_meta["final_answer"], (
            f"prediction mismatch: pred={pred} vs "
            f"adaptive_meta.final_answer={adaptive_meta['final_answer']}"
        )

    # Token / call stats
    usage_summary = tracker.summary() if tracker else {}
    total_tokens = usage_summary.get("total_tokens", 0)
    llm_calls = usage_summary.get("num_llm_calls", 0)

    # Number of experts used (adaptive may differ from config)
    num_experts = result.get("num_experts", len(panel.experts))

    return {
        "sample_id": sample.id,
        "ground_truth": sample.ground_truth,
        "prediction": pred,
        "is_correct": pred == sample.ground_truth,
        "confidence": round(confidence, 4),
        "uncertainty": round(uncertainty, 4),
        "num_experts": num_experts,
        "latency_ms": round(latency_ms, 1),
        "llm_calls": llm_calls,
        "tokens": total_tokens,
        "adaptive_meta": result.get("adaptive_meta"),
    }


# =============================================================================
# Full sweep for one config + benchmark + seed
# =============================================================================

def run_single_config(
    config: dict,
    samples: list[BenchmarkSample],
    model: str,
    seed: int,
) -> dict:
    """
    Evaluate a single configuration on a list of samples.

    Returns a dict with aggregate metrics and per-sample results.
    """
    random.seed(seed)
    label = config["label"]
    mode = config["mode"]
    num_experts = config.get("num_experts", 2)
    adaptive_cfg = config.get("adaptive_config")

    print(f"\n{'='*60}")
    print(f"Config: {label} | Mode: {mode} | Seed: {seed}")
    print(f"{'='*60}")

    panel = ExpertPanel(
        model=model,
        num_experts=num_experts,
        mode=mode,
        adaptive_config=adaptive_cfg,
        temperature=0,
        include_moderator=True,
        track_usage=True,
    )
    aggregator = BayesianAggregator()

    per_sample_results = []
    for idx, sample in enumerate(samples):
        print(f"  [{idx+1}/{len(samples)}] Sample {sample.id} ...", end=" ", flush=True)
        try:
            res = evaluate_sample(panel, sample, aggregator)
            per_sample_results.append(res)
            status = "OK" if res["is_correct"] else "WRONG"
            print(f"{status} (pred={res['prediction']}, gt={res['ground_truth']}, "
                  f"experts={res['num_experts']}, tokens={res['tokens']})")
        except Exception as e:
            print(f"ERROR: {e}")
            per_sample_results.append({
                "sample_id": sample.id,
                "ground_truth": sample.ground_truth,
                "prediction": "ERROR",
                "is_correct": False,
                "confidence": 0.0,
                "uncertainty": 1.0,
                "num_experts": 0,
                "latency_ms": 0.0,
                "llm_calls": 0,
                "tokens": 0,
                "adaptive_meta": None,
            })

    # Aggregate metrics
    n = len(per_sample_results)
    n_correct = sum(1 for r in per_sample_results if r["is_correct"])
    accuracy = n_correct / n if n > 0 else 0.0
    avg_latency = sum(r["latency_ms"] for r in per_sample_results) / n if n > 0 else 0.0
    avg_tokens = sum(r["tokens"] for r in per_sample_results) / n if n > 0 else 0.0
    avg_llm_calls = sum(r["llm_calls"] for r in per_sample_results) / n if n > 0 else 0.0
    avg_experts = sum(r["num_experts"] for r in per_sample_results) / n if n > 0 else 0.0

    # Calibration (ECE, Brier)
    confidences = [r["confidence"] for r in per_sample_results if r["confidence"] > 0]
    preds = [r["prediction"] for r in per_sample_results if r["confidence"] > 0]
    truths = [r["ground_truth"] for r in per_sample_results if r["confidence"] > 0]

    ece = 0.0
    brier = 0.0
    if confidences:
        cal = compute_ece(confidences, preds, truths)
        ece = cal.ece
        brier = cal.brier_score

    return {
        "label": label,
        "mode": mode,
        "seed": seed,
        "model": model,
        "n_samples": n,
        "accuracy": round(accuracy, 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "avg_latency_ms": round(avg_latency, 1),
        "avg_tokens": round(avg_tokens, 1),
        "avg_llm_calls": round(avg_llm_calls, 2),
        "avg_experts": round(avg_experts, 2),
        "per_sample": per_sample_results,
    }


# =============================================================================
# Atomic write + DONE validation helpers
# =============================================================================

_REQUIRED_DONE_FIELDS = {
    "label", "seed", "accuracy", "ece", "avg_tokens", "avg_experts",
    "avg_llm_calls", "n_samples", "per_sample",
}


def is_result_done(path: Path) -> bool:
    """Check whether a result JSON is complete (DONE status).

    A file is DONE iff:
      - It can be parsed as JSON
      - It contains all required fields
      - per_sample is non-empty and matches n_samples
      - label is not mislabeled (e.g. fixed_7 with avg_experts=5.0)
    """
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

    # Detect mislabeled fixed_7 (old 5-expert cap)
    if data.get("label") == "fixed_7" and data.get("avg_experts", 0) <= 5.5:
        return False

    return True


def atomic_write_json(data: dict, final_path: Path):
    """Write JSON atomically: write to tmp file, then os.rename."""
    tmp_fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", dir=str(final_path.parent),
    )
    try:
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(data, f, indent=2, default=str)
        os.rename(tmp_path, str(final_path))
    except Exception:
        # Clean up temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def isolate_duplicate(path: Path):
    """Move a file to a duplicates/ subdirectory for later inspection."""
    dup_dir = path.parent / "duplicates"
    dup_dir.mkdir(exist_ok=True)
    dest = dup_dir / path.name
    if dest.exists():
        dest = dup_dir / f"{path.stem}_{int(time.time())}{path.suffix}"
    shutil.move(str(path), str(dest))
    print(f"  [dedupe] Moved {path.name} -> duplicates/{dest.name}")


# =============================================================================
# CLI entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Council evaluation sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--benchmark", type=str, default="medmcqa",
                        choices=["medmcqa", "medqa"],
                        help="Benchmark to evaluate on (default: medmcqa)")
    parser.add_argument("--n_samples", type=int, default=50,
                        help="Number of samples per seed (default: 50)")
    parser.add_argument("--model", type=str, default="azure-gpt-4.1",
                        help="LLM model name (default: azure-gpt-4.1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed (default: 42)")
    parser.add_argument("--num_seeds", type=int, default=3,
                        help="Number of seeds to sweep (default: 3)")
    parser.add_argument("--output_dir", type=str,
                        default="experiments/adaptive_council/results",
                        help="Output directory for result JSONs")
    parser.add_argument("--sweep", action="store_true", default=False,
                        help="Enable threshold sweep mode")
    parser.add_argument("--sweep_pmax", type=str, default="0.6,0.7,0.8,0.9",
                        help="Comma-separated pmax thresholds (default: 0.6,0.7,0.8,0.9)")
    parser.add_argument("--sweep_entropy", type=str, default="0.2,0.3,0.4,0.5",
                        help="Comma-separated entropy thresholds (default: 0.2,0.3,0.4,0.5)")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Skip config-seed combos whose output JSON already exists")
    args = parser.parse_args()

    # Build config list based on sweep mode
    if args.sweep:
        pmax_vals = [float(x) for x in args.sweep_pmax.split(",")]
        entropy_vals = [float(x) for x in args.sweep_entropy.split(",")]
        configs = [c for c in CONFIGS if c["mode"] != "adaptive"]  # keep baselines
        for pm in pmax_vals:
            for et in entropy_vals:
                configs.append({
                    "label": f"adaptive_p{pm}_e{et}",
                    "mode": "adaptive",
                    "adaptive_config": {
                        "stages": [2, 3, 5, 7],
                        "pmax_threshold": pm,
                        "entropy_threshold": et,
                        "shuffle_check": False,
                    },
                })
    else:
        configs = CONFIGS

    # Load benchmark samples
    loaders = {
        "medmcqa": lambda n: load_medmcqa(n),
        "medqa": lambda n: load_medqa(n),
    }
    base_samples = loaders[args.benchmark](args.n_samples)
    print(f"Loaded {len(base_samples)} {args.benchmark} samples")

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    seeds = [args.seed + i for i in range(args.num_seeds)]

    for seed in seeds:
        for config in configs:
            fname = f"{args.benchmark}_{config['label']}_seed{seed}.json"
            out_path = output_dir / fname

            # --resume: skip only if result file is DONE (complete & valid)
            if args.resume and out_path.exists():
                if is_result_done(out_path):
                    print(f"  [resume] Skipping {fname} (DONE)")
                    try:
                        with open(out_path) as f:
                            cached = json.load(f)
                        cached.setdefault("benchmark", args.benchmark)
                        all_results.append(cached)
                    except Exception:
                        pass
                    continue
                else:
                    # File exists but is PARTIAL/FAILED — isolate and re-run
                    print(f"  [resume] {fname} is PARTIAL/FAILED — isolating and re-running")
                    isolate_duplicate(out_path)

            result = run_single_config(config, base_samples, args.model, seed)
            result["benchmark"] = args.benchmark
            all_results.append(result)

            # Atomic write: tmp file -> rename
            atomic_write_json(result, out_path)
            print(f"  Saved (atomic): {out_path}")

    # Save combined summary (without per-sample details, for quick inspection)
    summary = []
    for r in all_results:
        s = {k: v for k, v in r.items() if k != "per_sample"}
        summary.append(s)

    summary_path = output_dir / f"{args.benchmark}_summary.json"
    atomic_write_json(summary, summary_path)

    # Print final table
    print(f"\n{'='*80}")
    print(f"ADAPTIVE COUNCIL SWEEP SUMMARY — {args.benchmark.upper()}")
    print(f"{'='*80}")
    print(f"{'Label':12} {'Seed':>6} {'Acc':>8} {'ECE':>8} {'Brier':>8} "
          f"{'AvgTok':>10} {'AvgCalls':>10} {'AvgExperts':>12}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['label']:12} {r['seed']:>6} {r['accuracy']*100:>7.1f}% "
              f"{r['ece']:>8.4f} {r['brier']:>8.4f} "
              f"{r['avg_tokens']:>10.0f} {r['avg_llm_calls']:>10.1f} "
              f"{r['avg_experts']:>12.1f}")

    # Write run metadata
    meta = {
        "timestamp": datetime.now().isoformat(),
        "benchmark": args.benchmark,
        "model": args.model,
        "n_samples": args.n_samples,
        "seeds": seeds,
        "configs": [c["label"] for c in configs],
        "python_version": sys.version,
    }
    if args.sweep:
        meta["sweep"] = {
            "enabled": True,
            "pmax_thresholds": [float(x) for x in args.sweep_pmax.split(",")],
            "entropy_thresholds": [float(x) for x in args.sweep_entropy.split(",")],
        }
    try:
        import subprocess
        meta["git_hash"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        meta["git_hash"] = "unknown"

    with open(output_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()
