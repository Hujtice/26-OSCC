#!/usr/bin/env bash
# Scheme B, Strategy A:
# - shared bandit model (overwrite / cumulative learning)
# - simulation CSV outputs may be overwritten (fixed --it per trace)
# - per-trace convergence log + per-epoch model checkpoints
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans copy 2"
OUTPUT_DIR="${NS3_ROOT}/Online_Training_results"
MODEL_DIR="${NS3_ROOT}/models"
CHECKPOINT_DIR="${MODEL_DIR}/checkpoints/multiepoch"
MODEL_NAME="online_train_multiepoch_bandit_theta.csv"
LOG="${OUTPUT_DIR}/multiepoch_training_console.log"
SUMMARY="${OUTPUT_DIR}/multiepoch_training_summary.csv"
EPOCHS="${EPOCHS:-5}"
EPOCH_OFFSET="${EPOCH_OFFSET:-0}"
CONTINUE="${CONTINUE:-0}"
TRACE_START="${TRACE_START:-11}"
TRACE_END="${TRACE_END:-20}"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${CHECKPOINT_DIR}"
cd "${NS3_ROOT}"

if [[ "${CONTINUE}" == "1" ]]; then
  LOG="${OUTPUT_DIR}/multiepoch_training_continue.log"
  SUMMARY="${OUTPUT_DIR}/multiepoch_training_continue_summary.csv"
else
  rm -f "${OUTPUT_DIR}/convergence_trace_summary.csv" "${OUTPUT_DIR}/convergence_reward_iterations.csv"
fi

START_UPDATES_INIT="$(python3 "${OUTPUT_DIR}/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0)"

{
  echo "=== Multi-epoch online training (Scheme B / Strategy A) ==="
  echo "Started at $(date)"
  echo "Continue mode: ${CONTINUE}"
  echo "Epoch offset: ${EPOCH_OFFSET}"
  echo "Epochs this run: ${EPOCHS}"
  echo "Global epochs: $((EPOCH_OFFSET + 1)) .. $((EPOCH_OFFSET + EPOCHS))"
  echo "Traces: AItrans_${TRACE_START}.log .. AItrans_${TRACE_END}.log"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "Start updates: ${START_UPDATES_INIT}"
  echo "Checkpoints: ${CHECKPOINT_DIR}/epoch_N.csv"
} | tee -a "${LOG}"

if [[ ! -f "${SUMMARY}" ]]; then
  echo "epoch,trace,instance,status,start_updates,end_updates,started_at,finished_at" > "${SUMMARY}"
fi

read_model_updates() {
  python3 "${OUTPUT_DIR}/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}"
}

for epoch in $(seq 1 "${EPOCHS}"); do
  global_epoch=$((EPOCH_OFFSET + epoch))
  echo "" | tee -a "${LOG}"
  echo "########## Global epoch ${global_epoch} (run ${epoch}/${EPOCHS}) started at $(date) ##########" | tee -a "${LOG}"

  for i in $(seq "${TRACE_START}" "${TRACE_END}"); do
    TRACE_FILE="${TRACE_DIR}/AItrans_${i}.log"
    INSTANCE="online_train_AItrans_${i}"
    REWARD_CSV="${OUTPUT_DIR}/${INSTANCE}_AItrans_gcc_1_mu=1.000000_L=0.010000_Frame-Rt-Reward.csv"
    LEARNER_CSV="${OUTPUT_DIR}/${INSTANCE}_AItrans_gcc_1_mu=1.000000_L=0.010000_learner_state.csv"
    STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
    START_UPDATES="$(read_model_updates)"

    echo "---------- Global epoch ${global_epoch}, Trace AItrans_${i}, start_updates=${START_UPDATES} ----------" | tee -a "${LOG}"

    set +e
    ./waf --run "webrtc-TFMN-AC-RL1 \
      --trace=${TRACE_FILE} \
      --it=${INSTANCE} \
      --folder=Online_Training_results \
      --learner=true \
      --learner_type=bandit \
      --train_episodes=1 \
      --skip=true \
      --frame_terminal_weight=1.5 \
      --model_dir=models \
      --bandit_model=${MODEL_NAME}" >> "${LOG}" 2>&1
    STATUS=$?
    set -e

    END_UPDATES="$(read_model_updates)"
    FINISHED_AT="$(date '+%Y-%m-%d %H:%M:%S')"

    if [[ ${STATUS} -eq 0 && -f "${REWARD_CSV}" ]]; then
      python3 "${OUTPUT_DIR}/append_convergence_log.py" \
        "${global_epoch}" "${i}" "${START_UPDATES}" "${REWARD_CSV}" "${LEARNER_CSV}" >> "${LOG}" 2>&1
      STATUS_STR="success"
    else
      STATUS_STR="failed(${STATUS})"
      echo "WARNING: trace AItrans_${i} epoch ${epoch} failed or missing reward csv" | tee -a "${LOG}"
    fi

    echo "${global_epoch},${i},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},${FINISHED_AT}" >> "${SUMMARY}"
  done

  cp "${MODEL_DIR}/${MODEL_NAME}" "${CHECKPOINT_DIR}/epoch_${global_epoch}.csv"
  echo "Global epoch ${global_epoch} checkpoint saved: updates=$(read_model_updates)" | tee -a "${LOG}"
done

echo "" | tee -a "${LOG}"
echo "=== Multi-epoch training completed at $(date) ===" | tee -a "${LOG}"
echo "Final model: ${MODEL_DIR}/${MODEL_NAME} (updates=$(read_model_updates))" | tee -a "${LOG}"

python3 "${OUTPUT_DIR}/plot_convergence_iteration.py" | tee -a "${LOG}"
