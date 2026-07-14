#!/usr/bin/env bash
# Phase1-only multi-trace retrain (no hold-out / no frozen Phase2).
# 15 traces x 6 ep = 90 episodes; last 6 ep are all on AItrans_14 (same-trace
# stable window) so late reward can converge to run-best without a Phase2 stage.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_retrain_v2"
MODEL_NAME="gold_reference_table_mt_retrain.csv"
LOG="${OUTPUT_DIR}/retrain.log"
NOHUP_OUT="${NS3_ROOT}/GOLD_Training_results/table_multitrace_retrain_v2_nohup.out"

TRAIN_TRACES="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14"
EPS_PER_TRACE=6
PHASE1_EPS=$((15 * EPS_PER_TRACE))  # 90
LATE_START=$((PHASE1_EPS - 5))      # 85..90 on AItrans_14

export TRAIN_TRACES EPS_PER_TRACE
export OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR}"
export MODEL_NAME
export CONTINUE=0
export OSCC_BANDIT_LR=0.006
export OSCC_BANDIT_BASELINE_DECAY=0.96
export OSCC_TABLE_MONOTONIC=0
export SEED_MODEL=global_rt_loss_mu_matrix.csv
export LOG="${OUTPUT_DIR}/table_multitrace_training.log"

mkdir -p "${OUTPUT_DIR}"
cd "${NS3_ROOT}"

# Fresh model from seed (do NOT warm-start: that causes immediate lock)
rm -f "models/${MODEL_NAME}"
cp -f "models/${SEED_MODEL}" "models/${MODEL_NAME}"

{
  echo "=== TableMuLearner Phase1-only retrain (single process) ==="
  echo "Started $(date)"
  echo "Traces: ${TRAIN_TRACES}"
  echo "Episodes/trace: ${EPS_PER_TRACE} (total ${PHASE1_EPS})"
  echo "Late window ep${LATE_START}-${PHASE1_EPS} = AItrans_14 only"
  echo "lr=${OSCC_BANDIT_LR} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY}"
  echo "Seed: ${SEED_MODEL} (fresh, no warm-start)"
} | tee "${LOG}"

# Direct call — no nested tee (avoids duplicate parallel launches)
bash "${NS3_ROOT}/run_table_multitrace_reference_train.sh" >> "${LOG}" 2>&1

python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${OUTPUT_DIR}" \
  --v2-dir "${OUTPUT_DIR}/episode_flat" \
  --phase2-dir "${OUTPUT_DIR}/episode_flat" \
  --v2-prefix "gold_table_mt" \
  --phase2-prefix "__phase1_only__" \
  --phase-boundary 0 \
  --reward-only >> "${LOG}" 2>&1

set +e
python3 "${NS3_ROOT}/Online_Training_results/check_rt_phase1_convergence.py" \
  --data-dir "${OUTPUT_DIR}/episode_flat" \
  --prefix "gold_table_mt" \
  --total-eps "${PHASE1_EPS}" \
  --late-start "${LATE_START}" \
  --optimal-ratio 0.90 \
  --out-csv "${OUTPUT_DIR}/rt_phase1_convergence_check.csv" \
  2>&1 | tee -a "${LOG}"
CHECK_STATUS=$?
set -e

echo "=== Phase1 retrain done $(date) status=${CHECK_STATUS} ===" | tee -a "${LOG}"
echo "Rt plot: ${OUTPUT_DIR}/rt_group_episode_mean_convergence.png" | tee -a "${LOG}"
exit "${CHECK_STATUS}"
