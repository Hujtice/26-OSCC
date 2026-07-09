#!/usr/bin/env bash
# Single-trace convergence experiment: repeat one trace N times in one run.
# Goal: stationary environment -> smoother reward rise and decaying ||Δθ||.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/single_trace_10x"
MODEL_DIR="${NS3_ROOT}/models"
ARCHIVE_DIR="${OUTPUT_DIR}/archives"
MODEL_NAME="${MODEL_NAME:-gold_single_trace10_theta.csv}"
LOG="${LOG:-${OUTPUT_DIR}/gold_single_trace10_training.log}"
TRACE_ID="${TRACE_ID:-1}"
TRAIN_EPISODES="${TRAIN_EPISODES:-10}"
CONTINUE="${CONTINUE:-0}"

# Slower decay: ~42k updates expected, keep lr above floor longer than focused run.
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.008}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.0001}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.99998}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.06}"
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN:-0.002}"
export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY:-0.99998}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.99}"
export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP:-0.5}"
export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP:-1.5}"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${ARCHIVE_DIR}"
cd "${NS3_ROOT}"

if [[ "${CONTINUE}" != "1" ]]; then
  rm -f "${OUTPUT_DIR}/convergence_trace_summary.csv"
  rm -f "${OUTPUT_DIR}/convergence_reward_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_loss_iterations.csv"
  rm -f "${MODEL_DIR}/${MODEL_NAME}"
fi

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"
export OSCC_BANDIT_MODEL_PATH="${MODEL_DIR}/${MODEL_NAME}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"
INSTANCE="gold_single_AItrans_${TRACE_ID}"
STARTED_AT="$(date '+%F %T')"
START_UPDATES="$(read_model_updates)"

{
  echo "=== GOLD single-trace ${TRAIN_EPISODES}x convergence ==="
  echo "Started $(date)"
  echo "Trace: AItrans_${TRACE_ID}"
  echo "Output: ${OUTPUT_DIR}"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "lr=${OSCC_BANDIT_LR} -> min ${OSCC_BANDIT_LR_MIN} (decay ${OSCC_BANDIT_LR_DECAY})"
  echo "sigma=${OSCC_BANDIT_EXPLORATION_SIGMA} -> min ${OSCC_BANDIT_EXPLORATION_SIGMA_MIN} (decay ${OSCC_BANDIT_EXPLORATION_DECAY})"
} | tee "${LOG}"

echo "---------- Trace ${TRACE_ID} x${TRAIN_EPISODES} updates=${START_UPDATES} ----------" | tee -a "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/single_trace_10x \
  --learner=true \
  --learner_type=bandit \
  --train_episodes=${TRAIN_EPISODES} \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --bandit_model=${MODEL_NAME}" >> "${LOG}" 2>&1
STATUS=$?
set -e

REWARD_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
LEARNER_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*learner_state.csv 2>/dev/null | head -1 || true)
TRACE_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*learner_training_trace.csv 2>/dev/null | head -1 || true)
END_UPDATES="$(read_model_updates)"
FINISHED_AT="$(date '+%F %T')"

if [[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]]; then
  cp "${REWARD_CSV}" "${ARCHIVE_DIR}/epoch_1_trace_${TRACE_ID}_Frame-Rt-Reward.csv"
  [[ -n "${TRACE_CSV}" && -f "${TRACE_CSV}" ]] && \
    cp "${TRACE_CSV}" "${ARCHIVE_DIR}/epoch_1_trace_${TRACE_ID}_learner_training_trace.csv"
  QOE_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*OSCC_qoe.csv 2>/dev/null | head -1 || true)
  [[ -n "${QOE_CSV}" && -f "${QOE_CSV}" ]] && \
    cp "${QOE_CSV}" "${ARCHIVE_DIR}/epoch_1_trace_${TRACE_ID}_OSCC_qoe.csv"
  STATUS_STR="success"
else
  STATUS_STR="failed(${STATUS})"
fi

echo "1,${TRACE_ID},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},${FINISHED_AT}" \
  > "${OUTPUT_DIR}/gold_single_trace10_summary.csv"

export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1
python3 "${NS3_ROOT}/Online_Training_results/merge_multi_episode_convergence.py" \
  --output-dir "${OUTPUT_DIR}" --epoch 1 --trace "${TRACE_ID}" >> "${LOG}" 2>&1
python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_fitted.py" --output-dir "${OUTPUT_DIR}" --ma-window 1000
python3 "${NS3_ROOT}/Online_Training_results/plot_post_convergence_analysis.py" --output-dir "${OUTPUT_DIR}"

echo "Done. status=${STATUS_STR} updates=$(read_model_updates)" | tee -a "${LOG}"
echo "Figures: ${OUTPUT_DIR}/convergence_fitted_analysis.png" | tee -a "${LOG}"
