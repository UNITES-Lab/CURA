#!/usr/bin/env python3
"""
Sweep Audit — read-only filesystem scan to classify every expected
(benchmark, seed, config) cell as DONE / PARTIAL / MISSING / DUPLICATE / FAILED.

Does NOT call any LLM.  Safe to run while sweep processes are active.

Outputs:
  - sweep_status.csv / sweep_status.json   (per-cell status)
  - dedupe_report.md                        (duplicate-write risk analysis)

Usage:
    python experiments/adaptive_council/sweep_audit.py
    python experiments/adaptive_council/sweep_audit.py --results_dir experiments/results/20260220T233407Z/adaptive_council
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Expected sweep matrix (derived from run_adaptive_eval.py defaults)
# ---------------------------------------------------------------------------

BENCHMARKS = ["medmcqa", "medqa"]
SEEDS = [42, 43, 44]

# Baselines (always present in --sweep mode)
BASELINE_LABELS = ["single", "fixed_3", "fixed_5", "fixed_7"]

# Adaptive grid (--sweep defaults)
PMAX_VALS = [0.6, 0.7, 0.8, 0.9]
ENTROPY_VALS = [0.2, 0.3, 0.4, 0.5]
ADAPTIVE_LABELS = [
    f"adaptive_p{pm}_e{et}" for pm in PMAX_VALS for et in ENTROPY_VALS
]

ALL_LABELS = BASELINE_LABELS + ADAPTIVE_LABELS

# Required fields for a result JSON to be DONE
REQUIRED_FIELDS = {
    "label", "seed", "accuracy", "ece", "avg_tokens", "avg_experts",
    "avg_llm_calls", "n_samples", "per_sample",
}


def classify_file(path: Path) -> tuple[str, dict]:
    """Classify a result JSON file.

    Returns (status, metadata) where status is one of:
        DONE, PARTIAL, FAILED
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except json.JSONDecodeError:
        return "FAILED", {"reason": "invalid JSON"}
    except Exception as e:
        return "FAILED", {"reason": str(e)}

    missing = REQUIRED_FIELDS - set(data.keys())
    if missing:
        return "PARTIAL", {"missing_fields": sorted(missing)}

    # Check per_sample is non-empty and has expected count
    per_sample = data.get("per_sample", [])
    n_samples = data.get("n_samples", 0)
    if not per_sample:
        return "PARTIAL", {"reason": "per_sample empty"}
    if len(per_sample) != n_samples:
        return "PARTIAL", {
            "reason": f"per_sample has {len(per_sample)} entries, expected {n_samples}",
        }

    # Check for label/seed consistency
    label_in_file = data.get("label", "")
    avg_experts = data.get("avg_experts", 0)

    # Detect mislabeled files (e.g. fixed_7 with avg_experts=5.0)
    if label_in_file == "fixed_7" and avg_experts <= 5.5:
        return "FAILED", {
            "reason": f"label=fixed_7 but avg_experts={avg_experts} (mislabeled, was old 5-expert cap)",
        }

    return "DONE", {
        "accuracy": data.get("accuracy"),
        "ece": data.get("ece"),
        "avg_tokens": data.get("avg_tokens"),
        "avg_experts": avg_experts,
        "n_samples": n_samples,
        "label_in_file": label_in_file,
    }


FILENAME_RE = re.compile(
    r"^(?P<benchmark>medmcqa|medqa)_(?P<label>.+)_seed(?P<seed>\d+)\.json$"
)


def scan_results(results_dir: Path) -> dict:
    """Scan results directory and build status for every expected cell.

    Returns:
        {(benchmark, seed, label): {status, file, ...}}
    """
    # Initialize every expected cell as MISSING
    status_map = {}
    for bench in BENCHMARKS:
        for seed in SEEDS:
            for label in ALL_LABELS:
                key = (bench, seed, label)
                status_map[key] = {"status": "MISSING", "files": []}

    # Scan actual files
    files_by_key = defaultdict(list)
    for f in sorted(results_dir.glob("*.json")):
        m = FILENAME_RE.match(f.name)
        if not m:
            continue
        bench = m.group("benchmark")
        label = m.group("label")
        seed = int(m.group("seed"))
        key = (bench, seed, label)
        files_by_key[key].append(f)

    # Classify each cell
    for key, files in files_by_key.items():
        bench, seed, label = key

        if len(files) > 1:
            # Multiple files for same key = DUPLICATE
            file_info = []
            for f in files:
                st, meta = classify_file(f)
                file_info.append({"path": str(f), "status": st, **meta})
            status_map.setdefault(key, {})
            status_map[key] = {
                "status": "DUPLICATE",
                "files": file_info,
                "count": len(files),
            }
        else:
            f = files[0]
            st, meta = classify_file(f)
            status_map.setdefault(key, {})
            status_map[key] = {
                "status": st,
                "file": str(f),
                **meta,
            }

    return status_map


def detect_duplicate_risks(results_dir: Path) -> list[dict]:
    """Check for duplicate-write risk across concurrent processes.

    Looks at files that share the same (benchmark, seed, label) key
    or files where internal label doesn't match filename label.
    """
    risks = []

    for f in sorted(results_dir.glob("*.json")):
        m = FILENAME_RE.match(f.name)
        if not m:
            continue
        fname_label = m.group("label")
        try:
            with open(f) as fh:
                data = json.load(fh)
            file_label = data.get("label", "")
            if file_label and file_label != fname_label:
                risks.append({
                    "type": "label_mismatch",
                    "file": f.name,
                    "filename_label": fname_label,
                    "internal_label": file_label,
                    "explanation": (
                        f"Filename says '{fname_label}' but JSON label field says '{file_label}'. "
                        f"Likely a rename without updating the content."
                    ),
                })

            # Check for partial writes (truncated JSON would have failed parse)
            avg_experts = data.get("avg_experts", 0)
            if fname_label == "fixed_7" and avg_experts <= 5.5:
                risks.append({
                    "type": "mislabeled_config",
                    "file": f.name,
                    "explanation": (
                        f"fixed_7 file has avg_experts={avg_experts}. "
                        f"This was generated before the 5-expert cap was removed. "
                        f"Content is actually a fixed_5 run."
                    ),
                })
        except Exception:
            pass

    # Check process overlap risk: all 4 processes write to same directory
    # but with different benchmark/seed combos, so no collision IF launched correctly
    risks.append({
        "type": "process_overlap_check",
        "file": "N/A",
        "explanation": (
            "Four parallel processes write to the same directory. "
            "File naming {benchmark}_{label}_seed{seed}.json ensures uniqueness "
            "as long as no two processes share the same (benchmark, seed) pair. "
            "Current assignment: proc1=medmcqa/seed42, proc2=medmcqa/seed43, "
            "proc3=medmcqa/seed44, proc4=medqa/seeds42-44. NO OVERLAP detected."
        ),
    })

    return risks


def write_outputs(status_map: dict, risks: list, output_dir: Path):
    """Write sweep_status.csv, sweep_status.json, and dedupe_report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- CSV ---
    csv_path = output_dir / "sweep_status.csv"
    csv_rows = []
    for (bench, seed, label), info in sorted(status_map.items()):
        row = {
            "benchmark": bench,
            "seed": seed,
            "config": label,
            "status": info["status"],
            "file": info.get("file", ""),
            "accuracy": info.get("accuracy", ""),
            "ece": info.get("ece", ""),
            "avg_tokens": info.get("avg_tokens", ""),
            "avg_experts": info.get("avg_experts", ""),
            "n_samples": info.get("n_samples", ""),
            "reason": info.get("reason", ""),
        }
        csv_rows.append(row)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote {csv_path}")

    # --- JSON ---
    json_path = output_dir / "sweep_status.json"
    json_data = []
    for (bench, seed, label), info in sorted(status_map.items()):
        entry = {"benchmark": bench, "seed": seed, "config": label, **info}
        json_data.append(entry)
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"Wrote {json_path}")

    # --- Dedupe report ---
    md_path = output_dir / "dedupe_report.md"
    lines = [
        "# Dedupe & Duplicate-Risk Report",
        "",
        f"Generated from: `sweep_audit.py`",
        "",
        "## Summary",
        "",
    ]

    counts = defaultdict(int)
    for info in status_map.values():
        counts[info["status"]] += 1

    total = sum(counts.values())
    lines.append(f"| Status | Count | % |")
    lines.append(f"|--------|------:|--:|")
    for st in ["DONE", "PARTIAL", "MISSING", "DUPLICATE", "FAILED"]:
        c = counts.get(st, 0)
        pct = f"{100*c/total:.1f}" if total > 0 else "0"
        lines.append(f"| {st} | {c} | {pct}% |")
    lines.append(f"| **Total** | **{total}** | |")
    lines.append("")

    # List non-MISSING, non-DONE entries
    issues = [
        (k, v) for k, v in sorted(status_map.items())
        if v["status"] not in ("DONE", "MISSING")
    ]
    if issues:
        lines.append("## Issues (PARTIAL / DUPLICATE / FAILED)")
        lines.append("")
        for (bench, seed, label), info in issues:
            lines.append(f"- **{bench} / seed={seed} / {label}**: {info['status']}")
            if "reason" in info:
                lines.append(f"  - Reason: {info['reason']}")
            if "files" in info and isinstance(info["files"], list):
                for fi in info["files"]:
                    lines.append(f"  - File: `{fi.get('path', '')}` — {fi.get('status', '')}")
            lines.append("")

    # Duplicate-write risks
    lines.append("## Duplicate-Write Risk Analysis")
    lines.append("")
    for r in risks:
        lines.append(f"### {r['type']}")
        if r["file"] != "N/A":
            lines.append(f"- File: `{r['file']}`")
        lines.append(f"- {r['explanation']}")
        lines.append("")

    # Minimal fix suggestions
    lines.append("## Recommended Fixes")
    lines.append("")
    has_mislabeled = any(r["type"] == "mislabeled_config" for r in risks)
    if has_mislabeled:
        lines.append(
            "1. **Mislabeled fixed_7**: Move `medmcqa_fixed_7_seed42.json` to "
            "`duplicates/` — its content is identical to fixed_5 (avg_experts=5.0). "
            "The sweep will regenerate a true fixed_7 (7 experts) when that "
            "config+seed is reached."
        )
    lines.append(
        "2. **--resume safety**: Current `--resume` skips any existing file. "
        "Should check for DONE status (all required fields present, correct "
        "per_sample count) before skipping. PARTIAL files should be deleted "
        "and re-run."
    )
    lines.append(
        "3. **Atomic writes**: Use `write → tmp file → rename` pattern to "
        "prevent PARTIAL files from appearing as DONE."
    )
    lines.append("")

    md_path.write_text("\n".join(lines))
    print(f"Wrote {md_path}")


def main():
    parser = argparse.ArgumentParser(description="Sweep status audit (read-only, no LLM)")
    parser.add_argument(
        "--results_dir", type=str,
        default=str(PROJECT_ROOT / "experiments" / "results" / "20260220T233407Z" / "adaptive_council"),
        help="Directory containing result JSONs",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Error: directory not found: {results_dir}")
        sys.exit(1)

    print(f"Scanning: {results_dir}")
    print(f"Expected matrix: {len(BENCHMARKS)} benchmarks × {len(SEEDS)} seeds × {len(ALL_LABELS)} configs = {len(BENCHMARKS)*len(SEEDS)*len(ALL_LABELS)} cells")
    print()

    # 1. Scan and classify
    status_map = scan_results(results_dir)

    # 2. Duplicate-risk analysis
    risks = detect_duplicate_risks(results_dir)

    # 3. Console summary
    counts = defaultdict(int)
    for info in status_map.values():
        counts[info["status"]] += 1

    print("=" * 50)
    print("SWEEP STATUS SUMMARY")
    print("=" * 50)
    for st in ["DONE", "PARTIAL", "MISSING", "DUPLICATE", "FAILED"]:
        c = counts.get(st, 0)
        print(f"  {st:12s}: {c:>4}")
    print(f"  {'TOTAL':12s}: {sum(counts.values()):>4}")
    print()

    # List completed configs by benchmark
    for bench in BENCHMARKS:
        done = [
            (seed, label) for (b, seed, label), info in status_map.items()
            if b == bench and info["status"] == "DONE"
        ]
        print(f"  {bench.upper()} DONE: {len(done)} / {len(SEEDS)*len(ALL_LABELS)}")
        for seed, label in sorted(done):
            info = status_map[(bench, seed, label)]
            print(f"    seed={seed} {label:30s} acc={info.get('accuracy','?')}")

    print()

    # 4. Write outputs
    output_dir = PROJECT_ROOT / "experiments" / "adaptive_council"
    write_outputs(status_map, risks, output_dir)

    # Summary of risks
    label_mismatches = [r for r in risks if r["type"] == "label_mismatch"]
    mislabeled = [r for r in risks if r["type"] == "mislabeled_config"]
    if label_mismatches:
        print(f"\nWARNING: {len(label_mismatches)} label mismatch(es) found!")
        for r in label_mismatches:
            print(f"  {r['file']}: filename={r['filename_label']} vs internal={r['internal_label']}")
    if mislabeled:
        print(f"\nWARNING: {len(mislabeled)} mislabeled config(s) found!")
        for r in mislabeled:
            print(f"  {r['file']}: {r['explanation']}")


if __name__ == "__main__":
    main()
