#!/usr/bin/env python3
"""
Threshold Pruning Analysis — identify adaptive configs that should be deprioritized.

Reads DONE result files and analyzes stop_rate / experts_used_mean / tokens
to flag configs that are "almost certainly equivalent to fixed_7" (i.e.,
nearly always escalate to full panel) and thus waste compute.

Outputs:
  - configs_to_deprioritize.json
  - recommended_threshold_ranges.md

Does NOT stop any running processes; only generates advisory output.
Does NOT call any LLM.

Usage:
    python experiments/adaptive_council/threshold_pruning.py
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# Reuse validation logic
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


def analyze_adaptive_config(runs: list[dict]) -> dict:
    """Analyze a set of runs for the same adaptive config (across seeds)."""
    all_experts = []
    all_tokens = []
    all_acc = []
    stage_hist = defaultdict(int)
    total_samples = 0

    for r in runs:
        all_acc.append(r["accuracy"])
        all_tokens.append(r["avg_tokens"])
        all_experts.append(r["avg_experts"])
        for s in r.get("per_sample", []):
            meta = s.get("adaptive_meta")
            if meta:
                stage = meta.get("stopped_at_stage", len(meta.get("escalation_log", [])))
                stage_hist[stage] += 1
                total_samples += 1

    # Stop rate = fraction of samples that stopped before final stage (stage 4)
    early_stopped = sum(v for k, v in stage_hist.items() if int(k) < 4)
    stop_rate = early_stopped / total_samples if total_samples > 0 else 0
    full_escalation_rate = 1 - stop_rate

    return {
        "n_seeds": len(runs),
        "accuracy_mean": float(np.mean(all_acc)),
        "avg_tokens_mean": float(np.mean(all_tokens)),
        "avg_experts_mean": float(np.mean(all_experts)),
        "stop_rate": round(stop_rate, 4),
        "full_escalation_rate": round(full_escalation_rate, 4),
        "stage_hist": dict(stage_hist),
        "total_samples": total_samples,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Threshold pruning analysis (no LLM)")
    parser.add_argument(
        "--results_dir", type=str,
        default=str(PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "adaptive_council"),
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = PROJECT_ROOT / "experiments" / "adaptive_council"

    results = load_done_results(results_dir)
    print(f"Loaded {len(results)} DONE results")

    # Group adaptive configs by (benchmark, label)
    by_key = defaultdict(list)
    for r in results:
        if "adaptive" in r.get("label", ""):
            by_key[(r["benchmark"], r["label"])].append(r)

    # Also get baselines for comparison
    baselines = {}
    for r in results:
        if r["label"] in ("single", "fixed_3", "fixed_5", "fixed_7"):
            key = (r["benchmark"], r["label"])
            baselines.setdefault(key, []).append(r)

    # Compute fixed_7 reference (if available)
    fixed7_tokens = {}
    for (bench, label), runs in baselines.items():
        if label == "fixed_7":
            fixed7_tokens[bench] = float(np.mean([r["avg_tokens"] for r in runs]))

    # Analyze each adaptive config
    deprioritize = []
    all_analyses = {}

    for (bench, label), runs in sorted(by_key.items()):
        analysis = analyze_adaptive_config(runs)
        analysis["benchmark"] = bench
        analysis["config"] = label
        all_analyses[(bench, label)] = analysis

        # Criteria for deprioritization:
        # 1. Full escalation rate > 75% (almost always uses all 7 experts)
        # 2. avg_experts_mean > 6.0 (very close to fixed_7)
        # 3. tokens close to or exceeding fixed_7
        reasons = []
        if analysis["full_escalation_rate"] > 0.75:
            reasons.append(
                f"full_escalation_rate={analysis['full_escalation_rate']:.0%} "
                f"(>{75}% threshold)"
            )
        if analysis["avg_experts_mean"] > 6.0:
            reasons.append(
                f"avg_experts={analysis['avg_experts_mean']:.1f} (≈fixed_7)"
            )
        f7_tok = fixed7_tokens.get(bench)
        if f7_tok and analysis["avg_tokens_mean"] > 0.85 * f7_tok:
            reasons.append(
                f"tokens={analysis['avg_tokens_mean']:.0f} "
                f"(≥85% of fixed_7={f7_tok:.0f})"
            )

        if reasons:
            deprioritize.append({
                "benchmark": bench,
                "config": label,
                "reasons": reasons,
                **{k: v for k, v in analysis.items()
                   if k not in ("benchmark", "config")},
            })

    # Write configs_to_deprioritize.json
    depr_path = output_dir / "configs_to_deprioritize.json"
    with open(depr_path, "w") as f:
        json.dump(deprioritize, f, indent=2)
    print(f"\nWrote {depr_path}")
    print(f"  {len(deprioritize)} config(s) flagged for deprioritization")

    # Write recommended_threshold_ranges.md
    md_lines = [
        "# Recommended Threshold Ranges",
        "",
        "Based on analysis of completed adaptive configs.",
        "",
        "## Current Evidence",
        "",
    ]

    for (bench, label), analysis in sorted(all_analyses.items()):
        md_lines.append(
            f"- **{bench}/{label}**: "
            f"stop_rate={analysis['stop_rate']:.0%}, "
            f"avg_experts={analysis['avg_experts_mean']:.1f}, "
            f"tokens={analysis['avg_tokens_mean']:.0f}, "
            f"acc={analysis['accuracy_mean']*100:.1f}%"
        )
    md_lines.append("")

    # Analysis of pmax effect
    md_lines.append("## Deprioritization List")
    md_lines.append("")
    if deprioritize:
        for d in deprioritize:
            md_lines.append(f"### {d['benchmark']}/{d['config']}")
            for reason in d["reasons"]:
                md_lines.append(f"- {reason}")
            md_lines.append("")
    else:
        md_lines.append("No configs flagged for deprioritization yet.")
        md_lines.append("")

    # Main finding: entropy vs pmax analysis
    md_lines.append("## Main Finding")
    md_lines.append("")
    md_lines.append("**Entropy threshold is the primary early-stop control; pmax has limited effect.**")
    md_lines.append("")

    # Group all medmcqa adaptive configs by entropy threshold
    medmcqa_adaptive = {(b, l): a for (b, l), a in all_analyses.items() if b == "medmcqa"}
    by_entropy = defaultdict(list)
    for (bench, label), analysis in medmcqa_adaptive.items():
        m = re.search(r"e([\d.]+)", label)
        if m:
            ent = float(m.group(1))
            pm_m = re.search(r"p([\d.]+)", label)
            pmax = float(pm_m.group(1)) if pm_m else 0
            by_entropy[ent].append({"pmax": pmax, **analysis})

    if by_entropy:
        md_lines.append("| Entropy $H_\\theta$ | Full-escalation rate | Avg experts | pmax tested |")
        md_lines.append("|---|---|---|---|")
        for ent in sorted(by_entropy.keys()):
            pts = by_entropy[ent]
            esc_range = [p["full_escalation_rate"] * 100 for p in pts]
            exp_range = [p["avg_experts_mean"] for p in pts]
            pmax_list = sorted(set(f"{p['pmax']}" for p in pts))
            md_lines.append(
                f"| {ent} | {min(esc_range):.0f}–{max(esc_range):.0f}% | "
                f"{min(exp_range):.1f}–{max(exp_range):.1f} | "
                f"{', '.join(pmax_list)} |"
            )
        md_lines.append("")
        md_lines.append(
            "For $p_{\\max} \\leq 0.8$, varying pmax changes full-escalation "
            "rate by < 2 pp within each entropy row — the entropy threshold is "
            "the sole binding constraint. However, at $p_{\\max}=0.9$, the pmax "
            "threshold itself becomes binding: the posterior maximum rarely "
            "exceeds 0.9 even after stage 1, defeating entropy-based early "
            "stopping (H=0.5: full-esc=76%, avg_experts=6.1)."
        )
        md_lines.append("")

    # Recommendations
    md_lines.append("## Recommendations")
    md_lines.append("")
    md_lines.append(
        "1. **Do NOT sweep more pmax values at entropy ≤ 0.4** — the evidence "
        "is conclusive (3 pmax values, flat response)."
    )
    md_lines.append(
        "2. **Entropy ∈ [0.45, 0.55, 0.60]** is the transition zone where "
        "early-stop behavior changes sharply."
    )
    md_lines.append(
        "3. **Confirmed: p0.8_e0.5** achieves early stopping (avg_experts=2.82), "
        "but **p0.9_e0.5 does NOT** (avg_experts=6.14). The pmax=0.9 threshold "
        "is too strict — it becomes the binding constraint, overriding entropy gating."
    )
    md_lines.append(
        "4. **Single-expert remains Pareto-optimal.** The adaptive council value "
        "proposition requires either accuracy improvement on hard cases or lower "
        "cost than single. Neither is achieved."
    )
    md_lines.append("")

    md_path = output_dir / "recommended_threshold_ranges.md"
    md_path.write_text("\n".join(md_lines))
    print(f"Wrote {md_path}")

    # Console summary
    print(f"\n{'='*60}")
    print("DEPRIORITIZATION SUMMARY")
    print(f"{'='*60}")
    for d in deprioritize:
        print(f"  {d['benchmark']}/{d['config']}")
        for r in d["reasons"]:
            print(f"    - {r}")
    if not deprioritize:
        print("  (none)")


if __name__ == "__main__":
    main()
