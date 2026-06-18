#!/usr/bin/env bash
# ============================================================================
# reproduce_all.sh — Full reproducibility script for CURA experiments
#
# Runs all experiment suites, captures metadata, and generates figures/tables.
#
# Usage:
#   bash experiments/reproduce_all.sh                # all defaults (paper-level)
#   bash experiments/reproduce_all.sh --dry-run      # print commands only
#   N_SAMPLES=20 MODEL=azure-gpt-4.1 bash experiments/reproduce_all.sh  # small test
#
# Paper-level defaults: N_SAMPLES=500, NUM_SEEDS=3, AGENTCLINIC_N=100
# ============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration (override via environment)
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N_SAMPLES="${N_SAMPLES:-500}"
MODEL="${MODEL:-azure-gpt-4.1}"
NUM_SEEDS="${NUM_SEEDS:-3}"
SEED="${SEED:-42}"
OUTPUT_BASE="${OUTPUT_BASE:-${PROJECT_ROOT}/experiments/results}"
DRY_RUN="${1:-}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

# AgentClinic is expensive (multi-turn), use fewer scenarios
AGENTCLINIC_N="${AGENTCLINIC_N:-100}"
AGENTCLINIC_TURNS="${AGENTCLINIC_TURNS:-10}"

# Adaptive sweep control
ADAPTIVE_SWEEP="${ADAPTIVE_SWEEP:-1}"  # 1=sweep, 0=fixed configs only
SWEEP_PMAX="${SWEEP_PMAX:-0.6,0.7,0.8,0.9}"
SWEEP_ENTROPY="${SWEEP_ENTROPY:-0.2,0.3,0.4,0.5}"

# Derived paths
RESULTS_DIR="${OUTPUT_BASE}/${TIMESTAMP}"
AGENTCLINIC_DIR="${RESULTS_DIR}/agentclinic"
SELECTIVE_DIR="${RESULTS_DIR}/selective_conformal"
ADAPTIVE_DIR="${RESULTS_DIR}/adaptive_council"
FIGURES_DIR="${RESULTS_DIR}/figures"

echo "============================================================"
echo "CURA Reproducibility Suite"
echo "============================================================"
echo "Project root      : ${PROJECT_ROOT}"
echo "Output            : ${RESULTS_DIR}"
echo "Model             : ${MODEL}"
echo "Samples (bench)   : ${N_SAMPLES}"
echo "Samples (clinic)  : ${AGENTCLINIC_N}"
echo "Seeds             : ${NUM_SEEDS}"
echo "Adaptive sweep    : ${ADAPTIVE_SWEEP}"
echo "Timestamp         : ${TIMESTAMP}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Helper: write run_meta.json for each experiment
# ---------------------------------------------------------------------------
write_meta() {
    local dir="$1"
    local experiment="$2"
    mkdir -p "${dir}"
    python3 -c "
import json, sys, platform, subprocess, datetime
meta = {
    'experiment': '${experiment}',
    'timestamp': '${TIMESTAMP}',
    'model': '${MODEL}',
    'n_samples': ${N_SAMPLES},
    'agentclinic_n': ${AGENTCLINIC_N},
    'seed': ${SEED},
    'num_seeds': ${NUM_SEEDS},
    'python_version': sys.version,
    'platform': platform.platform(),
    'decoding_params': {'temperature': 0, 'top_p': 1.0},
    'adaptive_sweep': bool(${ADAPTIVE_SWEEP}),
    'sweep_pmax': '${SWEEP_PMAX}'.split(',') if bool(${ADAPTIVE_SWEEP}) else [],
    'sweep_entropy': '${SWEEP_ENTROPY}'.split(',') if bool(${ADAPTIVE_SWEEP}) else [],
}
try:
    meta['git_hash'] = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd='${PROJECT_ROOT}',
        stderr=subprocess.DEVNULL
    ).decode().strip()
except Exception:
    meta['git_hash'] = 'unknown'
json.dump(meta, open('${dir}/run_meta.json', 'w'), indent=2)
print('  Wrote ${dir}/run_meta.json')
"
}

run_cmd() {
    echo "  CMD: $*"
    if [ "${DRY_RUN}" = "--dry-run" ]; then
        return 0
    fi
    "$@"
}

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
mkdir -p "${RESULTS_DIR}" "${FIGURES_DIR}"
cd "${PROJECT_ROOT}"

# Save overall config
write_meta "${RESULTS_DIR}" "reproduce_all"

# ---------------------------------------------------------------------------
# 1. AgentClinic interactive evaluation
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "[1/5] AgentClinic interactive evaluation"
echo "============================================================"

# 1a. Uncertainty-based policy (main)
echo "--- Mode: baseline_single (uncertainty-based commit) ---"
mkdir -p "${AGENTCLINIC_DIR}"
write_meta "${AGENTCLINIC_DIR}" "agentclinic"

for DATASET in NEJM MedQA; do
    echo "--- Dataset: ${DATASET} ---"
    run_cmd python benchmark/run_agentclinic.py \
        --dataset "${DATASET}" \
        --n_scenarios "${AGENTCLINIC_N}" \
        --doctor_model "${MODEL}" \
        --patient_model "${MODEL}" \
        --max_turns "${AGENTCLINIC_TURNS}" \
        --seed "${SEED}" \
        --mode baseline_single \
        --output_dir "${AGENTCLINIC_DIR}/${DATASET}_uncertainty"
done

# 1b. Immediate commit baseline (0 interaction)
echo "--- Mode: immediate_commit (no interaction baseline) ---"
for DATASET in NEJM MedQA; do
    echo "--- Dataset: ${DATASET} ---"
    run_cmd python benchmark/run_agentclinic.py \
        --dataset "${DATASET}" \
        --n_scenarios "${AGENTCLINIC_N}" \
        --doctor_model "${MODEL}" \
        --patient_model "${MODEL}" \
        --max_turns 1 \
        --seed "${SEED}" \
        --mode immediate_commit \
        --output_dir "${AGENTCLINIC_DIR}/${DATASET}_immediate"
done

# 1c. Fixed-turns baseline (fixed T=5)
echo "--- Mode: fixed_turns (T=5, no early commit) ---"
for DATASET in NEJM MedQA; do
    echo "--- Dataset: ${DATASET} ---"
    run_cmd python benchmark/run_agentclinic.py \
        --dataset "${DATASET}" \
        --n_scenarios "${AGENTCLINIC_N}" \
        --doctor_model "${MODEL}" \
        --patient_model "${MODEL}" \
        --max_turns 5 \
        --seed "${SEED}" \
        --mode fixed_turns \
        --output_dir "${AGENTCLINIC_DIR}/${DATASET}_fixed5"
done

# ---------------------------------------------------------------------------
# 2. Selective prediction + conformal calibration
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "[2/5] Selective prediction & conformal calibration"
echo "============================================================"
mkdir -p "${SELECTIVE_DIR}"
write_meta "${SELECTIVE_DIR}" "selective_conformal"

for BENCH in medmcqa medqa; do
    echo "--- Benchmark: ${BENCH} ---"
    run_cmd python benchmark/run_benchmark.py \
        --benchmark "${BENCH}" \
        --mode expert_panel \
        --n_samples "${N_SAMPLES}" \
        --model "${MODEL}" \
        --num_experts 2 \
        --bayesian \
        --eval_selective \
        --eval_conformal \
        --conformal_seed "${SEED}" \
        --output_dir "${SELECTIVE_DIR}" \
        --num_workers 5
done

# ---------------------------------------------------------------------------
# 3. Adaptive council sweep
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "[3/5] Adaptive council evaluation"
echo "============================================================"
mkdir -p "${ADAPTIVE_DIR}"
write_meta "${ADAPTIVE_DIR}" "adaptive_council"

SWEEP_FLAG=""
if [ "${ADAPTIVE_SWEEP}" = "1" ]; then
    SWEEP_FLAG="--sweep --sweep_pmax ${SWEEP_PMAX} --sweep_entropy ${SWEEP_ENTROPY}"
fi

for BENCH in medmcqa medqa; do
    echo "--- Benchmark: ${BENCH} ---"
    # shellcheck disable=SC2086
    run_cmd python experiments/adaptive_council/run_adaptive_eval.py \
        --benchmark "${BENCH}" \
        --n_samples "${N_SAMPLES}" \
        --model "${MODEL}" \
        --seed "${SEED}" \
        --num_seeds "${NUM_SEEDS}" \
        --output_dir "${ADAPTIVE_DIR}" \
        ${SWEEP_FLAG}
done

# ---------------------------------------------------------------------------
# 4. Plot generation
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "[4/5] Generating figures and tables"
echo "============================================================"

for BENCH in medmcqa medqa; do
    echo "--- Pareto plots: ${BENCH} ---"
    run_cmd python experiments/adaptive_council/plot_pareto.py \
        --results_dir "${ADAPTIVE_DIR}" \
        --benchmark "${BENCH}" \
        --output_dir "${FIGURES_DIR}"
done

# ---------------------------------------------------------------------------
# 5. Summary report
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "[5/5] Generating summary report"
echo "============================================================"

python3 -c "
import json, os, glob
results_dir = '${RESULTS_DIR}'
report = {'timestamp': '${TIMESTAMP}', 'model': '${MODEL}', 'experiments': {}}

# AgentClinic
clinic_dirs = glob.glob(os.path.join(results_dir, 'agentclinic', '*', 'metrics.csv'))
report['experiments']['agentclinic'] = {'n_result_files': len(clinic_dirs)}

# Selective/Conformal
sel_files = glob.glob(os.path.join(results_dir, 'selective_conformal', '*.json'))
report['experiments']['selective_conformal'] = {'n_result_files': len(sel_files)}

# Adaptive
adp_files = glob.glob(os.path.join(results_dir, 'adaptive_council', '*.json'))
report['experiments']['adaptive_council'] = {'n_result_files': len(adp_files)}

# Figures
fig_files = glob.glob(os.path.join(results_dir, 'figures', '*'))
report['experiments']['figures'] = {'n_files': len(fig_files)}

report_path = os.path.join(results_dir, 'experiment_report.json')
json.dump(report, open(report_path, 'w'), indent=2)
print(f'  Report: {report_path}')
for k, v in report['experiments'].items():
    print(f'    {k}: {v}')
"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "All experiments complete!"
echo "Results: ${RESULTS_DIR}"
echo "Figures: ${FIGURES_DIR}"
echo "============================================================"
