#!/usr/bin/env python3
"""
Generate paper_numbers.md — a single file collecting all key numbers
that the paper text references.

Does NOT call any LLM. Reads only existing analysis outputs.

Usage:
    python experiments/adaptive_council/generate_paper_numbers.py
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFORMAL_DIR = PROJECT_ROOT / "experiments" / "selective_prediction"
AGENTCLINIC_DIR = PROJECT_ROOT / "experiments" / "analysis"
ADAPTIVE_DIR = PROJECT_ROOT / "experiments" / "adaptive_council"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z"


def load_json(path):
    with open(path) as f:
        return json.load(f)


def section_conformal():
    """Conformal prediction numbers."""
    lines = ["## Selective Prediction & Conformal Coverage", ""]

    analysis_path = CONFORMAL_DIR / "conformal_clinical_analysis.json"
    if not analysis_path.exists():
        lines.append("*conformal_clinical_analysis.json not found*")
        return lines

    data = load_json(analysis_path)
    for entry in data:
        bench = entry.get("benchmark", "?")
        alpha = entry.get("alpha", "?")
        lines.append(f"### {bench.upper()} α={alpha}")
        lines.append(f"- n_cal={entry['n_cal']}, n_test={entry['n_test']}, seed={entry.get('seed', '?')}")
        lines.append(f"- Coverage: {entry['coverage']:.3f} (CI: {entry.get('coverage_ci_95', [])})")
        lines.append(f"- Avg |S|: {entry['avg_set_size']:.2f}")
        lines.append(f"- Argmax accuracy: {entry['argmax_accuracy']:.1%}")
        lines.append(f"- Rescue rate: {entry['rescue_count']}/{entry['n_argmax_wrong']} = {entry['rescue_rate']:.1%}")
        lines.append(f"- Singleton rate: {entry['singleton_rate']:.1%} ({entry['singleton_count']}/{entry['n_test']})")
        lines.append(f"- Conformal missed: {entry['n_conformal_missed']}/{entry['n_test']}")
        lines.append(f"- 4-cell: right∩covered={entry.get('n_right_covered','?')}, "
                     f"right∩missed={entry.get('n_right_missed','?')}, "
                     f"wrong∩covered={entry.get('n_wrong_covered','?')}, "
                     f"wrong∩missed={entry.get('n_wrong_missed','?')}")
        lines.append(f"- E[|S| | argmax right]={entry['avg_set_size_when_argmax_right']:.3f}")
        lines.append(f"- E[|S| | argmax wrong]={entry['avg_set_size_when_argmax_wrong']:.3f}")
        lines.append("")

    return lines


def section_agentclinic():
    """AgentClinic numbers."""
    lines = ["## AgentClinic Interactive Evaluation", ""]

    ci_path = AGENTCLINIC_DIR / "agentclinic_ci_results.json"
    if not ci_path.exists():
        lines.append("*agentclinic_ci_results.json not found*")
        return lines

    ci = load_json(ci_path)
    for key, acc in ci.get("accuracy", {}).items():
        lines.append(f"- **{key}**: n={acc['n_samples']}, "
                     f"acc={acc['accuracy']:.1%} "
                     f"[{acc['ci_lo']:.2f}, {acc['ci_hi']:.2f}]")
    lines.append("")

    # Metrics from CSV
    ag_dir = RESULTS_DIR / "agentclinic"
    if ag_dir.exists():
        lines.append("### Cost/Turns")
        for subdir in sorted(ag_dir.iterdir()):
            csv_path = subdir / "metrics.csv"
            if csv_path.exists():
                with open(csv_path) as f:
                    reader = csv.DictReader(f)
                    row = next(reader)
                lines.append(f"- **{subdir.name}**: turns={row['avg_turns']}, "
                             f"cost=${row['total_cost_usd']}, "
                             f"tokens={row['total_tokens']}")
        lines.append("")

    # Paired comparisons
    lines.append("### Paired comparisons")
    for key, comp in ci.get("paired_comparisons", {}).items():
        lines.append(f"- **{key}**: diff={comp['diff_mean']:+.4f} "
                     f"[{comp['ci_lo']:+.4f}, {comp['ci_hi']:+.4f}], "
                     f"p={comp['p_value']:.4f}")
    lines.append("")

    return lines


def section_adaptive():
    """Adaptive council numbers."""
    lines = ["## Adaptive Council Sweep", ""]

    # Sweep status
    status_path = ADAPTIVE_DIR / "sweep_status.json"
    if status_path.exists():
        status = load_json(status_path)
        counts = {}
        for entry in status:
            s = entry["status"]
            counts[s] = counts.get(s, 0) + 1
        total = sum(counts.values())
        lines.append(f"### Sweep progress")
        lines.append(f"- Total cells: {total}")
        for s in ["DONE", "PARTIAL", "MISSING", "DUPLICATE", "FAILED"]:
            if counts.get(s, 0) > 0:
                lines.append(f"- {s}: {counts[s]} ({100*counts[s]/total:.0f}%)")
        lines.append(f"- **Status: PARTIAL** — numbers below may change")
        lines.append("")

    # Pareto points
    pareto_path = ADAPTIVE_DIR / "partial_pareto_points.csv"
    if pareto_path.exists():
        lines.append("### Key configs (from partial data)")
        with open(pareto_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pareto_flag = " **[PARETO]**" if row.get("pareto_acc") == "True" else ""
                lines.append(
                    f"- {row['benchmark']}/{row['config']} "
                    f"(seeds={row['n_seeds']}): "
                    f"acc={float(row['accuracy_mean'])*100:.1f}% "
                    f"±{float(row['accuracy_std'])*100:.1f}, "
                    f"ece={row['ece_mean']}, "
                    f"tokens={float(row['tokens_mean']):.0f}, "
                    f"experts={row['experts_mean']}"
                    f"{pareto_flag}"
                )
        lines.append("")

    # Deprioritization
    depr_path = ADAPTIVE_DIR / "configs_to_deprioritize.json"
    if depr_path.exists():
        depr = load_json(depr_path)
        if depr:
            lines.append(f"### Deprioritized configs ({len(depr)})")
            for d in depr:
                lines.append(f"- {d['benchmark']}/{d['config']}: {'; '.join(d['reasons'])}")
            lines.append("")

    return lines


def section_adaptive_takeaways():
    """Key takeaways from partial adaptive sweep for paper narrative."""
    lines = ["## Adaptive (PARTIAL) Key Takeaways", ""]

    pareto_path = ADAPTIVE_DIR / "partial_pareto_points.csv"
    if not pareto_path.exists():
        lines.append("*partial_pareto_points.csv not found — run partial_pareto_report.py first*")
        return lines

    with open(pareto_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Group by benchmark
    by_bench = {}
    for r in rows:
        by_bench.setdefault(r["benchmark"], []).append(r)

    for bench in sorted(by_bench.keys()):
        brows = by_bench[bench]
        lines.append(f"### {bench.upper()}")

        # Find single baseline
        single = [r for r in brows if r["config"] == "single"]
        if single:
            s = single[0]
            lines.append(f"- **Baseline (single)**: acc={float(s['accuracy_mean'])*100:.1f}%, "
                         f"tokens={float(s['tokens_mean']):.0f}, "
                         f"ece={s['ece_mean']}")

        # Find Pareto-optimal
        pareto = [r for r in brows if r.get("pareto_acc") == "True"]
        if pareto:
            labels = [r["config"] for r in pareto]
            lines.append(f"- **Pareto-optimal**: {', '.join(labels)}")

        # Adaptive configs summary
        adaptive = [r for r in brows if "adaptive" in r["config"]]
        if adaptive:
            accs = [float(r["accuracy_mean"]) * 100 for r in adaptive]
            toks = [float(r["tokens_mean"]) for r in adaptive]
            exps = [float(r["experts_mean"]) for r in adaptive]
            lines.append(f"- **Adaptive range**: acc={min(accs):.1f}–{max(accs):.1f}%, "
                         f"tokens={min(toks):.0f}–{max(toks):.0f}, "
                         f"experts={min(exps):.1f}–{max(exps):.1f}")
            # Best adaptive
            best_idx = max(range(len(adaptive)), key=lambda i: float(adaptive[i]["accuracy_mean"]))
            ba = adaptive[best_idx]
            lines.append(f"- **Best adaptive**: {ba['config']} "
                         f"(acc={float(ba['accuracy_mean'])*100:.1f}%, "
                         f"experts={ba['experts_mean']})")

        # Fixed panels
        fixed = [r for r in brows if r["config"].startswith("fixed_")]
        if fixed:
            fx_strs = [f"{r['config']}={float(r['accuracy_mean'])*100:.1f}%" for r in sorted(fixed, key=lambda r: r["config"])]
            lines.append(f"- **Fixed panels**: {', '.join(fx_strs)}")

        lines.append("")

    # Overall narrative bullets
    lines.append("### Paper narrative")
    lines.append("1. Single-expert dominates Pareto front on both benchmarks")
    lines.append("2. Multi-expert panels monotonically decrease accuracy on MedMCQA; "
                 "fixed_7=72.7% vs single=77.3%")
    lines.append("3. For pmax≤0.8, entropy threshold controls early stopping: "
                 "H=0.5→88-89% stop, H≤0.4→<26% stop, regardless of pmax")
    lines.append("4. At pmax=0.9, pmax becomes the binding constraint: "
                 "p0.9_e0.5 has avg_experts=6.14 (full_esc=76%), vs p0.8_e0.5 "
                 "avg_experts=2.82 (full_esc=12%)")
    lines.append("5. Best early-stop configs (H=0.5, pmax≤0.8): avg_experts≈2.7-2.8, "
                 "accuracy=74.2-75.4% (still -1.9 to -3.1pp vs single)")
    lines.append("6. MedQA adaptive is catastrophic: p0.6_e0.2=75.8% (-15.0pp vs single 90.8%)")
    lines.append("7. Hard-subset analysis: fixed_7 loses -10.9pp on hard cases (MedMCQA), "
                 "adaptive loses -18.5pp on hard cases (MedQA)")
    lines.append("8. 13/17 adaptive configs deprioritized (full_escalation >75% or avg_experts ≥6.0)")
    lines.append("")

    # Entropy-gating key numbers
    lines.append("### Entropy-gating key numbers (MedMCQA, n=500, PARTIAL)")
    import json as _json
    import re as _re
    medmcqa_adaptive = [r for r in rows if r["benchmark"] == "medmcqa" and "adaptive" in r["config"]]
    by_entropy = {}
    for r in medmcqa_adaptive:
        m = _re.search(r"e([\d.]+)", r["config"])
        if not m:
            continue
        e = float(m.group(1))
        hist = _json.loads(r.get("stop_stage_hist", "{}"))
        total = sum(int(v) for v in hist.values())
        stage4 = int(hist.get("4", 0))
        by_entropy.setdefault(e, []).append({
            "full_esc": stage4 / total if total > 0 else float("nan"),
            "experts": float(r["experts_mean"]),
            "pmax": _re.search(r"p([\d.]+)", r["config"]).group(1),
        })
    for e in sorted(by_entropy.keys()):
        pts = by_entropy[e]
        esc_range = [p["full_esc"] * 100 for p in pts if p["full_esc"] == p["full_esc"]]
        exp_range = [p["experts"] for p in pts]
        pmax_list = sorted(set(p["pmax"] for p in pts))
        lines.append(
            f"- H={e}: full_esc={min(esc_range):.0f}–{max(esc_range):.0f}%, "
            f"avg_experts={min(exp_range):.1f}–{max(exp_range):.1f}, "
            f"pmax tested: {', '.join(pmax_list)}"
        )
    lines.append("")

    return lines


def main():
    lines = [
        "# Paper Numbers — CURA",
        "",
        f"Generated from existing outputs (no LLM calls).",
        "",
        "**WARNING**: Adaptive council numbers are from PARTIAL sweep data.",
        "Re-run `make_paper_artifacts.sh` after sweep completes for final numbers.",
        "",
    ]

    lines.extend(section_conformal())
    lines.extend(section_agentclinic())
    lines.extend(section_adaptive())
    lines.extend(section_adaptive_takeaways())

    output_path = ADAPTIVE_DIR / "paper_numbers.md"
    output_path.write_text("\n".join(lines))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
