#!/usr/bin/env python3
"""
Hard/Easy Conditional Gain Analysis for Adaptive Council.

Uses single-expert confidence < 0.8 to split samples into hard/easy subsets,
then computes Δacc, ΔECE, Δtokens (config - single) for each completed
adaptive config on each subset.

Outputs:
  - hard_easy_delta.csv
  - hard_easy_report.md

Does NOT call any LLM.

Usage:
    python experiments/adaptive_council/hard_easy_delta.py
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

CONF_THRESHOLD = 0.8  # single-expert confidence threshold for hard/easy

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
        results.append(data)
    return results


def classify_hard_easy(single_run: dict) -> tuple[set, set]:
    """Split sample IDs into hard/easy based on single-expert confidence.

    Hard: confidence < CONF_THRESHOLD
    Easy: confidence >= CONF_THRESHOLD
    """
    hard_ids = set()
    easy_ids = set()
    for s in single_run.get("per_sample", []):
        sid = s["sample_id"]
        conf = s.get("confidence", 0)
        if conf < CONF_THRESHOLD:
            hard_ids.add(sid)
        else:
            easy_ids.add(sid)
    return hard_ids, easy_ids


def subset_metrics(run: dict, sample_ids: set) -> dict:
    """Compute acc, ECE proxy (mean |conf - correct|), and tokens on a subset."""
    samples = [s for s in run.get("per_sample", []) if s["sample_id"] in sample_ids]
    if not samples:
        return {"n": 0, "accuracy": 0, "avg_tokens": 0, "avg_confidence": 0}

    n = len(samples)
    correct = sum(1 for s in samples if s.get("is_correct", False))
    acc = correct / n
    tokens = sum(s.get("tokens", 0) for s in samples) / n
    conf = sum(s.get("confidence", 0) for s in samples) / n

    # Simple calibration proxy: mean |confidence - is_correct|
    cal_err = sum(
        abs(s.get("confidence", 0) - int(s.get("is_correct", False)))
        for s in samples
    ) / n

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "avg_tokens": round(tokens, 1),
        "avg_confidence": round(conf, 4),
        "calibration_error": round(cal_err, 4),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Hard/easy conditional gain (no LLM)")
    parser.add_argument(
        "--results_dir", type=str,
        default=str(PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "adaptive_council"),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = PROJECT_ROOT / "experiments" / "adaptive_council"

    results = load_done_results(results_dir)
    print(f"Loaded {len(results)} DONE results")

    # Group by (benchmark, seed)
    by_bench_seed = defaultdict(list)
    for r in results:
        by_bench_seed[(r["benchmark"], r["seed"])].append(r)

    csv_rows = []

    for (bench, seed), runs in sorted(by_bench_seed.items()):
        # Find single-expert baseline for this (benchmark, seed)
        single_runs = [r for r in runs if r["label"] == "single"]
        if not single_runs:
            print(f"  WARNING: No single baseline for {bench}/seed={seed}, skipping")
            continue
        single = single_runs[0]

        hard_ids, easy_ids = classify_hard_easy(single)
        print(f"\n  {bench.upper()} seed={seed}: {len(hard_ids)} hard, {len(easy_ids)} easy")

        # Single baseline metrics on each subset
        single_hard = subset_metrics(single, hard_ids)
        single_easy = subset_metrics(single, easy_ids)

        for r in runs:
            label = r["label"]
            config_hard = subset_metrics(r, hard_ids)
            config_easy = subset_metrics(r, easy_ids)

            delta_hard_acc = config_hard["accuracy"] - single_hard["accuracy"]
            delta_easy_acc = config_easy["accuracy"] - single_easy["accuracy"]
            delta_hard_tokens = config_hard["avg_tokens"] - single_hard["avg_tokens"]
            delta_easy_tokens = config_easy["avg_tokens"] - single_easy["avg_tokens"]
            delta_hard_cal = config_hard["calibration_error"] - single_hard["calibration_error"]
            delta_easy_cal = config_easy["calibration_error"] - single_easy["calibration_error"]

            csv_rows.append({
                "benchmark": bench,
                "seed": seed,
                "config": label,
                "n_hard": config_hard["n"],
                "n_easy": config_easy["n"],
                "hard_acc": config_hard["accuracy"],
                "easy_acc": config_easy["accuracy"],
                "single_hard_acc": single_hard["accuracy"],
                "single_easy_acc": single_easy["accuracy"],
                "delta_hard_acc": round(delta_hard_acc, 4),
                "delta_easy_acc": round(delta_easy_acc, 4),
                "hard_tokens": config_hard["avg_tokens"],
                "easy_tokens": config_easy["avg_tokens"],
                "single_hard_tokens": single_hard["avg_tokens"],
                "single_easy_tokens": single_easy["avg_tokens"],
                "delta_hard_tokens": round(delta_hard_tokens, 1),
                "delta_easy_tokens": round(delta_easy_tokens, 1),
                "delta_hard_cal": round(delta_hard_cal, 4),
                "delta_easy_cal": round(delta_easy_cal, 4),
            })

            if label != "single":
                print(f"    {label:30s} Δacc_hard={delta_hard_acc:+.1%} "
                      f"Δacc_easy={delta_easy_acc:+.1%} "
                      f"Δtok_hard={delta_hard_tokens:+.0f} "
                      f"Δtok_easy={delta_easy_tokens:+.0f}")

    # Write CSV
    csv_path = output_dir / "hard_easy_delta.csv"
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nWrote {csv_path}")
    else:
        print("\nNo data to write.")

    # Write report
    md_lines = [
        "# Hard/Easy Conditional Gain Report",
        "",
        f"**Definition**: Hard = single-expert confidence < {CONF_THRESHOLD}",
        "",
    ]

    # Aggregate across seeds for summary
    by_bench_config = defaultdict(list)
    for row in csv_rows:
        if row["config"] != "single":
            by_bench_config[(row["benchmark"], row["config"])].append(row)

    for (bench, config), rows in sorted(by_bench_config.items()):
        delta_h = np.mean([r["delta_hard_acc"] for r in rows])
        delta_e = np.mean([r["delta_easy_acc"] for r in rows])
        dtok_h = np.mean([r["delta_hard_tokens"] for r in rows])
        dtok_e = np.mean([r["delta_easy_tokens"] for r in rows])

        md_lines.append(
            f"- **{bench}/{config}** (seeds={len(rows)}): "
            f"Δacc_hard={delta_h:+.1%}, Δacc_easy={delta_e:+.1%}, "
            f"Δtok_hard={dtok_h:+.0f}, Δtok_easy={dtok_e:+.0f}"
        )

    md_lines.append("")
    md_lines.append("## Summary")
    md_lines.append("")

    # Check for the pattern: easy saves money, hard doesn't degrade
    any_promising = False
    for (bench, config), rows in sorted(by_bench_config.items()):
        delta_h = np.mean([r["delta_hard_acc"] for r in rows])
        delta_e = np.mean([r["delta_easy_acc"] for r in rows])
        dtok_e = np.mean([r["delta_easy_tokens"] for r in rows])
        if delta_e >= -0.02 and dtok_e < 0:
            md_lines.append(
                f"- **{bench}/{config}**: Easy subset saves tokens "
                f"(Δtok={dtok_e:+.0f}) with minimal accuracy loss "
                f"(Δacc={delta_e:+.1%}). Promising."
            )
            any_promising = True

    if not any_promising:
        md_lines.append(
            "No config currently shows the desired pattern of "
            "'easy saves money without accuracy loss'. All multi-expert "
            "configs add tokens on both subsets relative to single."
        )

    # Hard-case verdict
    hard_improvements = [
        (bench, config, np.mean([r["delta_hard_acc"] for r in rows]))
        for (bench, config), rows in by_bench_config.items()
    ]
    hard_improved = [(b, c, d) for b, c, d in hard_improvements if d > 0.01]
    hard_hurt = [(b, c, d) for b, c, d in hard_improvements if d < -0.01]

    md_lines.append("")
    if hard_improved:
        md_lines.append(
            f"Configs that help on hard cases: "
            + ", ".join(f"{b}/{c} ({d:+.1%})" for b, c, d in hard_improved)
        )
    if hard_hurt:
        md_lines.append(
            f"Configs that hurt on hard cases: "
            + ", ".join(f"{b}/{c} ({d:+.1%})" for b, c, d in hard_hurt)
        )
    if not hard_improved and not hard_hurt:
        md_lines.append("No strong signal on hard cases yet (all deltas within ±1%).")

    md_lines.append("")

    md_path = output_dir / "hard_easy_report.md"
    md_path.write_text("\n".join(md_lines))
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
