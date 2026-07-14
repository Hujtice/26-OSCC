#!/usr/bin/env bash
# Parameterized multi-trace full pipeline (supports OUTPUT_DIR_OVERRIDE env vars).
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
V2_DIR="${OUTPUT_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_v2}"
P2_DIR="${PHASE2_OUTPUT_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_phase2}"
COMBINED_DIR="${COMBINED_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_combined}"
LOG="${LOG:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_full.log}"

TRAIN_TRACES="${TRAIN_TRACES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14}"
HOLDOUT_TRACE="${HOLDOUT_TRACE:-20}"
EPS_PER_TRACE="${EPS_PER_TRACE:-2}"
PHASE2_EPS="${PHASE2_EPS:-10}"
PHASE1_EPS=$(( $(echo "${TRAIN_TRACES}" | tr ',' '\n' | grep -c .) * EPS_PER_TRACE ))

export OUTPUT_DIR_OVERRIDE="${V2_DIR}"
export PHASE2_OUTPUT_OVERRIDE="${P2_DIR}"
export MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt.csv}"
export SOURCE_MODEL="${MODEL_NAME}"

cd "${NS3_ROOT}"

{
  echo "=== TableMuLearner multi-trace full pipeline ==="
  echo "Started $(date)"
  echo "Phase1: traces=[${TRAIN_TRACES}] x${EPS_PER_TRACE} = ${PHASE1_EPS} episodes"
  echo "Phase2: hold-out trace ${HOLDOUT_TRACE} x${PHASE2_EPS} episodes (frozen)"
  echo "lr=${OSCC_BANDIT_LR:-0.01} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY:-0.97}"
  echo "Model: ${MODEL_NAME:-gold_reference_table_mt.csv}"
} | tee "${LOG}"

TRAIN_TRACES="${TRAIN_TRACES}" EPS_PER_TRACE="${EPS_PER_TRACE}" \
  bash "${NS3_ROOT}/run_table_multitrace_reference_train.sh" 2>&1 | tee -a "${LOG}"

HOLDOUT_TRACE="${HOLDOUT_TRACE}" TRAIN_EPISODES="${PHASE2_EPS}" \
  bash "${NS3_ROOT}/run_table_multitrace_phase2.sh" 2>&1 | tee -a "${LOG}"

mkdir -p "${COMBINED_DIR}"

python3 "${NS3_ROOT}/Online_Training_results/merge_v2_phase2_convergence.py" \
  --v2-dir "${V2_DIR}" \
  --phase2-dir "${P2_DIR}" \
  --output-dir "${COMBINED_DIR}" \
  2>&1 | tee -a "${LOG}"

PHASE_BOUNDARY=$(python3 - <<PY
import csv
from pathlib import Path
p = Path("${COMBINED_DIR}/convergence_reward_iterations_clean.csv")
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
  --v2-dir "${V2_DIR}/episode_flat" \
  --phase2-dir "${P2_DIR}/episode_flat" \
  --v2-prefix "gold_table_mt" \
  --phase2-prefix "gold_table_mt_p2" \
  --phase-boundary "${PHASE_BOUNDARY}" \
  --reward-only \
  2>&1 | tee -a "${LOG}"

PLATEAU_START=$((PHASE1_EPS + 1))
PLATEAU_END=$((PHASE1_EPS + PHASE2_EPS))

set +e
python3 "${NS3_ROOT}/Online_Training_results/check_rt_reward_uplift.py" \
  --v2-dir "${V2_DIR}/episode_flat" \
  --phase2-dir "${P2_DIR}/episode_flat" \
  --v2-prefix "gold_table_mt" \
  --phase2-prefix "gold_table_mt_p2" \
  --phase1-eps "${PHASE1_EPS}" \
  --plateau-start "${PLATEAU_START}" \
  --plateau-end "${PLATEAU_END}" \
  --out-csv "${COMBINED_DIR}/rt_reward_uplift_check.csv" \
  2>&1 | tee -a "${LOG}"
CHECK_STATUS=$?
set -e

echo "=== Full pipeline done $(date) ===" | tee -a "${LOG}"
echo "Phase1 episodes: 1-${PHASE1_EPS}" | tee -a "${LOG}"
echo "Phase2 episodes: ${PLATEAU_START}-${PLATEAU_END} (hold-out trace ${HOLDOUT_TRACE})" | tee -a "${LOG}"
echo "Results: ${COMBINED_DIR}" | tee -a "${LOG}"
echo "Rt plot: ${COMBINED_DIR}/rt_group_episode_mean_convergence.png" | tee -a "${LOG}"

exit "${CHECK_STATUS}"
