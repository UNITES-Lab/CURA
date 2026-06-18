#!/bin/bash
# make_paper_artifacts.sh — One-click paper artifact generation
#
# Reads only existing outputs (NO LLM calls).
# Generates: figures, tables, reports, and paper_numbers.md.
#
# Usage:
#   bash experiments/adaptive_council/make_paper_artifacts.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================================"
echo "  CURA Paper Artifact Generator"
echo "  Project root: $PROJECT_ROOT"
echo "  Timestamp: $(date -Iseconds)"
echo "============================================================"
echo ""

# --- 1. Sweep audit ---
echo "[1/6] Running sweep audit..."
python experiments/adaptive_council/sweep_audit.py 2>&1 | tail -20
echo ""

# --- 2. Conformal clinical analysis ---
echo "[2/6] Regenerating conformal clinical analysis..."
python experiments/analysis/conformal_clinical_analysis.py 2>&1 | tail -5
echo ""

# --- 3. Conformal tables ---
echo "[3/6] Generating conformal LaTeX tables..."
python experiments/analysis/generate_conformal_tables.py 2>&1
echo ""

# --- 4. AgentClinic tables ---
echo "[4/6] Generating AgentClinic LaTeX table..."
python experiments/analysis/generate_agentclinic_tables.py 2>&1
echo ""

# --- 5. Partial Pareto analysis ---
echo "[5/6] Generating partial Pareto analysis..."
python experiments/adaptive_council/partial_pareto_report.py 2>&1 | tail -15
echo ""

# --- 6. Threshold pruning ---
echo "[6/6] Running threshold pruning analysis..."
python experiments/adaptive_council/threshold_pruning.py 2>&1 | tail -10
echo ""

# --- 7. Hard/easy delta ---
echo "[bonus] Running hard/easy delta analysis..."
python experiments/adaptive_council/hard_easy_delta.py 2>&1 | tail -10
echo ""

# --- 8. Entropy gating plots ---
echo "[8] Generating entropy-gating analysis plots..."
python experiments/adaptive_council/plot_entropy_gating.py 2>&1 | tail -10
echo ""

# --- 9. Generate paper_numbers.md ---
echo "[9] Generating paper_numbers.md..."
python experiments/adaptive_council/generate_paper_numbers.py 2>&1
echo ""

echo "============================================================"
echo "  All artifacts generated successfully."
echo "============================================================"
echo ""
echo "Output locations:"
echo "  experiments/adaptive_council/sweep_status.{csv,json}"
echo "  experiments/adaptive_council/dedupe_report.md"
echo "  experiments/adaptive_council/partial_pareto_points.csv"
echo "  experiments/adaptive_council/partial_pareto_report.md"
echo "  experiments/adaptive_council/configs_to_deprioritize.json"
echo "  experiments/adaptive_council/recommended_threshold_ranges.md"
echo "  experiments/adaptive_council/hard_easy_delta.csv"
echo "  experiments/adaptive_council/hard_easy_report.md"
echo "  experiments/adaptive_council/fairness_audit.md"
echo "  experiments/adaptive_council/figures/adaptive_pareto_partial.pdf"
echo "  experiments/adaptive_council/figures/entropy_gating_avg_experts.pdf"
echo "  experiments/adaptive_council/figures/entropy_gating_full_escalation.pdf"
echo "  experiments/adaptive_council/figures/experts_vs_tokens.pdf"
echo "  experiments/adaptive_council/tables/adaptive_operating_points_partial.tex"
echo "  experiments/adaptive_council/figures/"
echo "  experiments/adaptive_council/tables/"
echo "  experiments/adaptive_council/paper_numbers.md"
echo "  experiments/selective_prediction/tables/"
echo "  experiments/selective_prediction/conformal_clinical_analysis.{csv,json}"
