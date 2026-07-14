#!/usr/bin/env bash
# Full TableMuLearner retrain: Phase1 + Phase2 + merge + Rt plots + uplift check.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
V2_DIR="${NS3_ROOT}/GOLD_Training_results/table_train_v2"
P2_DIR="${NS3_ROOT}/GOLD_Training_results/table_train_phase2"
COMBINED_DIR="${NS3_ROOT}/GOLD_Training_results/table_train_combined"
LOG="${LOG:-${NS3_ROOT}/GOLD_Training_results/table_train_full.log}"

cd "${NS3_ROOT}"

{
  echo "=== TableMuLearner full retrain pipeline ==="
  echo "Started $(date)"
} | tee "${LOG}"

bash "${NS3_ROOT}/run_table_convergence_reference_train.sh" 2>&1 | tee -a "${LOG}"
bash "${NS3_ROOT}/run_table_convergence_phase2.sh" 2>&1 | tee -a "${LOG}"

mkdir -p "${COMBINED_DIR}"

python3 "${NS3_ROOT}/Online_Training_results/merge_v2_phase2_convergence.py" \
  --v2-dir "${V2_DIR}" \
  --phase2-dir "${P2_DIR}" \
  --output-dir "${COMBINED_DIR}" \
  2>&1 | tee -a "${LOG}"

PHASE_BOUNDARY=$(python3 - <<'PY'
import csv
from pathlib import Path
p = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/table_train_combined/convergence_reward_iterations_clean.csv")
with p.open() as f:
    rows = [r for r in csv.DictReader(f) if r.get("epoch") == "1"]
print(rows[-1]["iteration"] if rows else 0)
PY
)

python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_combined.py" \
  --output-dir "${COMBINED_DIR}" \
  --phase-boundary "${PHASE_BOUNDARY}" \
  2>&1 | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${COMBINED_DIR}" \
  --v2-dir "${V2_DIR}" \
  --phase2-dir "${P2_DIR}" \
  --v2-prefix "gold_table_AItrans_3" \
  --phase2-prefix "gold_table_p2_AItrans_3" \
  --phase-boundary "${PHASE_BOUNDARY}" \
  --reward-only \
  2>&1 | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/check_rt_reward_uplift.py" \
  --v2-dir "${V2_DIR}" \
  --phase2-dir "${P2_DIR}" \
  --v2-prefix "gold_table_AItrans_3" \
  --phase2-prefix "gold_table_p2_AItrans_3" \
  --phase1-eps 40 \
  --out-csv "${COMBINED_DIR}/rt_reward_uplift_check.csv" \
  2>&1 | tee -a "${LOG}"

echo "=== Full pipeline done $(date) ===" | tee -a "${LOG}"
echo "Results: ${COMBINED_DIR}" | tee -a "${LOG}"
