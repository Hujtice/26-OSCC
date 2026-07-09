#!/usr/bin/env bash
# Phase 2: fine-tune from v2 model with sigma=0 (pure exploitation) + low lr.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/reference_train_phase2"
MODEL_DIR="${NS3_ROOT}/models"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_v2_theta.csv}"
MODEL_NAME="${MODEL_NAME:-gold_reference_phase2_theta.csv}"
LOG="${LOG:-${OUTPUT_DIR}/gold_phase2_training.log}"
TRACE_ID="${TRACE_ID:-3}"
TRAIN_EPISODES="${TRAIN_EPISODES:-10}"
INSTANCE="gold_phase2_AItrans_${TRACE_ID}"

# Phase 2: no exploration, slow low-lr fine-tuning
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.00005}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.000001}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.99999}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.0}"
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN:-0.0}"
export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY:-1.0}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.998}"
export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP:-0.2}"
export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP:-0.8}"
export OSCC_BANDIT_REWARD_CLIP="${OSCC_BANDIT_REWARD_CLIP:-1.5}"
export OSCC_BANDIT_EPISODE_SMOOTH_REWARD="${OSCC_BANDIT_EPISODE_SMOOTH_REWARD:-1}"
export OSCC_BANDIT_ADVANTAGE_NORMALIZE="${OSCC_BANDIT_ADVANTAGE_NORMALIZE:-1}"
export OSCC_BANDIT_REWARD_VAR_DECAY="${OSCC_BANDIT_REWARD_VAR_DECAY:-0.9995}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ ! -f "${MODEL_DIR}/${SOURCE_MODEL}" ]]; then
  echo "ERROR: source model missing: ${MODEL_DIR}/${SOURCE_MODEL}" >&2
  exit 1
fi
cp -f "${MODEL_DIR}/${SOURCE_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"
export OSCC_BANDIT_MODEL_PATH="${MODEL_DIR}/${MODEL_NAME}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"
STARTED_AT="$(date '+%F %T')"
START_UPDATES="$(read_model_updates)"

{
  echo "=== GOLD Phase-2 fine-tune (sigma=0, low lr) ==="
  echo "Started $(date)"
  echo "Source model: ${SOURCE_MODEL} (updates=${START_UPDATES})"
  echo "Trace: AItrans_${TRACE_ID} x${TRAIN_EPISODES} episodes"
  echo "Output: ${OUTPUT_DIR}"
  echo "lr=${OSCC_BANDIT_LR} -> ${OSCC_BANDIT_LR_MIN} (decay ${OSCC_BANDIT_LR_DECAY})"
  echo "sigma=${OSCC_BANDIT_EXPLORATION_SIGMA} (pure exploitation)"
} | tee "${LOG}"

set +e
env \
  OSCC_BANDIT_LR="${OSCC_BANDIT_LR}" \
  OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN}" \
  OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY}" \
  OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA}" \
  OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN}" \
  OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY}" \
  OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY}" \
  OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP}" \
  OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP}" \
  OSCC_BANDIT_REWARD_CLIP="${OSCC_BANDIT_REWARD_CLIP}" \
  OSCC_BANDIT_EPISODE_SMOOTH_REWARD="${OSCC_BANDIT_EPISODE_SMOOTH_REWARD}" \
  OSCC_BANDIT_ADVANTAGE_NORMALIZE="${OSCC_BANDIT_ADVANTAGE_NORMALIZE}" \
  OSCC_BANDIT_REWARD_VAR_DECAY="${OSCC_BANDIT_REWARD_VAR_DECAY}" \
  ./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/reference_train_phase2 \
  --learner=true \
  --learner_type=bandit \
  --train_episodes=${TRAIN_EPISODES} \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --bandit_model=${MODEL_NAME}" >> "${LOG}" 2>&1
STATUS=$?
set -e

END_UPDATES="$(read_model_updates)"
FINISHED_AT="$(date '+%F %T')"
STATUS_STR="failed(${STATUS})"
REWARD_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
[[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]] && STATUS_STR="success"

echo "1,${TRACE_ID},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},${FINISHED_AT}" \
  > "${OUTPUT_DIR}/gold_phase2_summary.csv"

if [[ "${STATUS_STR}" == "success" ]]; then
  python3 "${NS3_ROOT}/Online_Training_results/merge_multi_episode_convergence.py" \
    --output-dir "${OUTPUT_DIR}" --epoch 2 --trace "${TRACE_ID}" \
    --instance-prefix "${INSTANCE}" >> "${LOG}" 2>&1
  python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
  python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_evidence.py" \
    --output-dir "${OUTPUT_DIR}" --ma-window 500 --reward-zoom-max 0
  python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_fitted.py" \
    --output-dir "${OUTPUT_DIR}" --ma-window 500
fi

echo "Done. status=${STATUS_STR} updates=${START_UPDATES}->${END_UPDATES}" | tee -a "${LOG}"
echo "Figures: ${OUTPUT_DIR}/convergence_evidence_fig.png" | tee -a "${LOG}"
