#!/usr/bin/env bash
# TableMuLearner Phase-1: multi-trace online training (N traces x M episodes).
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_v2}"
MODEL_DIR="${NS3_ROOT}/models"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt.csv}"
SEED_MODEL="${SEED_MODEL:-global_rt_loss_mu_matrix.csv}"
LOG="${LOG:-${OUTPUT_DIR}/table_multitrace_training.log}"
SUMMARY="${OUTPUT_DIR}/table_multitrace_summary.csv"

# 15 traces x 2 episodes = 30 exploration episodes (matches reference-style Phase1 length)
TRAIN_TRACES="${TRAIN_TRACES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14}"
EPS_PER_TRACE="${EPS_PER_TRACE:-2}"
INSTANCE_TEMPLATE="${INSTANCE_TEMPLATE:-gold_table_mt_AItrans_{trace}}"
CONTINUE="${CONTINUE:-0}"

export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.01}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.97}"
export OSCC_TABLE_MONOTONIC="${OSCC_TABLE_MONOTONIC:-0}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ "${CONTINUE}" != "1" ]]; then
  rm -f "${OUTPUT_DIR}/convergence_trace_summary.csv"
  rm -f "${OUTPUT_DIR}/convergence_reward_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_loss_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_policy_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_qoe_iterations.csv"
  if [[ ! -f "${MODEL_DIR}/${MODEL_NAME}" ]]; then
    rm -f "${MODEL_DIR}/${MODEL_NAME}"
    if [[ -f "${MODEL_DIR}/${SEED_MODEL}" ]]; then
      cp "${MODEL_DIR}/${SEED_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"
    fi
  fi
fi

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

IFS=',' read -ra TRACE_LIST <<< "${TRAIN_TRACES}"

{
  echo "=== TableMuLearner multi-trace Phase-1 ==="
  echo "Started $(date)"
  echo "Traces (${#TRACE_LIST[@]}): ${TRAIN_TRACES}"
  echo "Episodes per trace: ${EPS_PER_TRACE}"
  echo "Total exploration episodes: $((${#TRACE_LIST[@]} * EPS_PER_TRACE))"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "lr=${OSCC_BANDIT_LR} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY} monotonic=${OSCC_TABLE_MONOTONIC}"
  echo "seed=${SEED_MODEL}"
} | tee "${LOG}"

if [[ "${CONTINUE}" != "1" ]]; then
  echo "trace,instance,status,start_updates,end_updates,started_at,finished_at" > "${SUMMARY}"
fi

FAILED=0
for trace in "${TRACE_LIST[@]}"; do
  trace="${trace//[[:space:]]/}"
  [[ -n "${trace}" ]] || continue
  TRACE_FILE="${TRACE_DIR}/AItrans_${trace}.log"
  if [[ ! -f "${TRACE_FILE}" ]]; then
    echo "ERROR: missing trace file ${TRACE_FILE}" | tee -a "${LOG}"
    FAILED=1
    continue
  fi
  INSTANCE="${INSTANCE_TEMPLATE/\{trace\}/${trace}}"
  STARTED_AT="$(date '+%F %T')"
  START_UPDATES="$(read_model_updates)"

  echo "" | tee -a "${LOG}"
  echo "---------- Trace AItrans_${trace} x${EPS_PER_TRACE} ep, updates=${START_UPDATES} ----------" | tee -a "${LOG}"

  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_FILE}' \
    --it=${INSTANCE} \
    --folder="${OUTPUT_DIR#${NS3_ROOT}/}" \
    --learner=true \
    --learner_type=table \
    --table_lookup=true \
    --train_episodes=${EPS_PER_TRACE} \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --mu_table_model=models/${MODEL_NAME}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e

  REWARD_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  END_UPDATES="$(read_model_updates)"
  STATUS_STR="failed(${STATUS})"
  [[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]] && STATUS_STR="success"
  [[ "${STATUS_STR}" != "success" ]] && FAILED=1

  echo "${trace},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},$(date '+%F %T')" >> "${SUMMARY}"
  echo "Trace ${trace} done: ${STATUS_STR} updates=${START_UPDATES}->${END_UPDATES}" | tee -a "${LOG}"
done

python3 "${NS3_ROOT}/Online_Training_results/merge_multitrace_convergence.py" \
  --output-dir "${OUTPUT_DIR}" \
  --data-dir "${OUTPUT_DIR}" \
  --traces "${TRAIN_TRACES}" \
  --eps-per-trace "${EPS_PER_TRACE}" \
  --instance-template "gold_table_mt_AItrans_{trace}" \
  --epoch 1 >> "${LOG}" 2>&1

python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_evidence.py" \
  --output-dir "${OUTPUT_DIR}" --ma-window 500 --reward-zoom-max 0 >> "${LOG}" 2>&1 || true

python3 "${NS3_ROOT}/Online_Training_results/remap_multitrace_episodes.py" \
  --input-dir "${OUTPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}/episode_flat" \
  --traces "${TRAIN_TRACES}" \
  --eps-per-trace "${EPS_PER_TRACE}" \
  --instance-template "gold_table_mt_AItrans_{trace}" \
  --output-prefix "gold_table_mt" \
  --global-ep-start 1 >> "${LOG}" 2>&1

echo "Done Phase-1. failed_traces=${FAILED} table_visits=$(read_model_updates)" | tee -a "${LOG}"
[[ ${FAILED} -eq 0 ]] || exit 1
