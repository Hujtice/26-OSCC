#!/usr/bin/env bash
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans copy 2"
OUTPUT_DIR="${NS3_ROOT}/Online_Training_results"
MODEL_DIR="${NS3_ROOT}/models"
MODEL_NAME="online_train_AItrans_11_20_bandit_theta.csv"
LOG="${OUTPUT_DIR}/training_console.log"
SUMMARY="${OUTPUT_DIR}/training_summary.csv"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}"

cd "${NS3_ROOT}"

{
  echo "=== Online training: AItrans_11.log .. AItrans_20.log ==="
  echo "Started at $(date)"
  echo "Trace dir: ${TRACE_DIR}"
  echo "Output dir: ${OUTPUT_DIR}"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
} | tee "${LOG}"

echo "trace_index,trace_file,instance,status,started_at,finished_at" > "${SUMMARY}"

for i in $(seq 11 20); do
  TRACE_FILE="${TRACE_DIR}/AItrans_${i}.log"
  INSTANCE="online_train_AItrans_${i}"
  STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"

  echo "" | tee -a "${LOG}"
  echo "========== Trace ${i}/20 (${TRACE_FILE}) started at ${STARTED_AT} ==========" | tee -a "${LOG}"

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

  FINISHED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
  if [[ ${STATUS} -eq 0 ]]; then
    STATUS_STR="success"
    echo "========== Trace ${i}/20 finished successfully at ${FINISHED_AT} ==========" | tee -a "${LOG}"
  else
    STATUS_STR="failed(${STATUS})"
    echo "========== Trace ${i}/20 FAILED (exit ${STATUS}) at ${FINISHED_AT} ==========" | tee -a "${LOG}"
  fi

  echo "${i},AItrans_${i}.log,${INSTANCE},${STATUS_STR},${STARTED_AT},${FINISHED_AT}" >> "${SUMMARY}"
done

echo "" | tee -a "${LOG}"
echo "=== All traces completed at $(date) ===" | tee -a "${LOG}"
echo "Model saved to: ${MODEL_DIR}/${MODEL_NAME}" | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/plot_training_rewards.py" | tee -a "${LOG}"
