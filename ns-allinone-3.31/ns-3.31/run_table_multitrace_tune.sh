#!/usr/bin/env bash
# Tuned multi-trace retrain for Rt 2/3/4 hold-out generalization.
# Changes vs default:
#   - 20 training traces (0-19), hold-out 20
#   - 3 episodes per trace (60 exploration episodes)
#   - lower lr / baseline_decay for finer per-cell learning
#   - warm-start from previous multi-trace model
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"

export TRAIN_TRACES="${TRAIN_TRACES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19}"
export EPS_PER_TRACE="${EPS_PER_TRACE:-3}"
export HOLDOUT_TRACE="${HOLDOUT_TRACE:-20}"
export PHASE2_EPS="${PHASE2_EPS:-10}"

export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.006}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.96}"
export OSCC_TABLE_MONOTONIC="${OSCC_TABLE_MONOTONIC:-0}"

# Output dirs for tuned run (keep previous results)
export OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_v2_tune}"
export PHASE2_OUTPUT_OVERRIDE="${PHASE2_OUTPUT_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_phase2_tune}"
export COMBINED_DIR_OVERRIDE="${COMBINED_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_combined_tune}"
export MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt_tune.csv}"
export LOG="${LOG:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_tune.log}"

# Warm-start from previous multi-trace model if available
PREV_MODEL="${NS3_ROOT}/models/gold_reference_table_mt.csv"
if [[ -f "${PREV_MODEL}" ]]; then
  export SEED_MODEL="gold_reference_table_mt.csv"
  export CONTINUE=0
  mkdir -p "${NS3_ROOT}/models"
  cp -f "${PREV_MODEL}" "${NS3_ROOT}/models/${MODEL_NAME}"
  echo "Warm-start: ${PREV_MODEL} -> models/${MODEL_NAME}"
else
  export SEED_MODEL="${SEED_MODEL:-global_rt_loss_mu_matrix.csv}"
  export CONTINUE=0
fi

cd "${NS3_ROOT}"
export MODEL_NAME SOURCE_MODEL OUTPUT_DIR_OVERRIDE PHASE2_OUTPUT_OVERRIDE COMBINED_DIR_OVERRIDE
export TRAIN_TRACES EPS_PER_TRACE HOLDOUT_TRACE PHASE2_EPS
export OSCC_BANDIT_LR OSCC_BANDIT_BASELINE_DECAY OSCC_TABLE_MONOTONIC
bash "${NS3_ROOT}/run_table_multitrace_tune_full.sh" 2>&1 | tee "${LOG}"
