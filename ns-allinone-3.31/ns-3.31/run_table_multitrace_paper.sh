#!/usr/bin/env bash
# Paper-style multi-trace pipeline (aligned with reference_train):
#   Phase1: multi-trace exploration (default 15 traces x 2 ep = 30 episodes)
#   Phase2: SAME trace 3 x 10 ep, frozen table (like reference_train phase2)
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
V2_DIR="${V2_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_v2}"
P2_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_phase2_paper"
COMBINED_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_combined_paper"
LOG="${LOG:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_paper.log}"

TRAIN_TRACES="${TRAIN_TRACES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14}"
EPS_PER_TRACE="${EPS_PER_TRACE:-2}"
PHASE2_TRACE="${PHASE2_TRACE:-3}"
PHASE2_EPS="${PHASE2_EPS:-10}"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt.csv}"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_table_mt.csv}"

PHASE1_EPS=$(( $(echo "${TRAIN_TRACES}" | tr ',' '\n' | grep -c .) * EPS_PER_TRACE ))
PLATEAU_START=$((PHASE1_EPS + 1))
PLATEAU_END=$((PHASE1_EPS + PHASE2_EPS))

cd "${NS3_ROOT}"

{
  echo "=== TableMuLearner paper-style pipeline ==="
  echo "Started $(date)"
  echo "Phase1 (existing): ${V2_DIR} (${PHASE1_EPS} episodes)"
  echo "Phase2: trace ${PHASE2_TRACE} x${PHASE2_EPS} ep (frozen, reference_train style)"
  echo "Model: models/${MODEL_NAME}"
} | tee "${LOG}"

if [[ ! -d "${V2_DIR}/episode_flat" ]]; then
  echo "Building episode_flat from Phase1 data..." | tee -a "${LOG}"
  python3 "${NS3_ROOT}/Online_Training_results/remap_multitrace_episodes.py" \
    --input-dir "${V2_DIR}" \
    --output-dir "${V2_DIR}/episode_flat" \
    --traces "${TRAIN_TRACES}" \
    --eps-per-trace "${EPS_PER_TRACE}" \
    --instance-template "gold_table_mt_AItrans_{trace}" \
    --output-prefix "gold_table_mt" \
    --global-ep-start 1 >> "${LOG}" 2>&1
fi

if [[ ! -f "${NS3_ROOT}/models/${SOURCE_MODEL}" ]]; then
  echo "ERROR: missing model models/${SOURCE_MODEL}" >&2
  exit 1
fi

MODEL_NAME="${MODEL_NAME}" SOURCE_MODEL="${SOURCE_MODEL}" \
  PHASE2_OUTPUT_OVERRIDE="${P2_DIR}" \
  HOLDOUT_TRACE="${PHASE2_TRACE}" \
  TRAIN_EPISODES="${PHASE2_EPS}" \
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

echo "=== Paper pipeline done $(date) ===" | tee -a "${LOG}"
echo "Phase1 episodes: 1-${PHASE1_EPS} (multi-trace)" | tee -a "${LOG}"
echo "Phase2 episodes: ${PLATEAU_START}-${PLATEAU_END} (trace ${PHASE2_TRACE}, frozen)" | tee -a "${LOG}"
echo "Results: ${COMBINED_DIR}" | tee -a "${LOG}"
echo "Rt plot: ${COMBINED_DIR}/rt_group_episode_mean_convergence.png" | tee -a "${LOG}"

exit "${CHECK_STATUS}"
