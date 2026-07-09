#!/usr/bin/env bash
# Convergence-focused GOLD retrain: lr/sigma decay + per-trace repeats.
# Goal: curves closer to reference (rising reward, decaying ||Δθ||).
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/focused"
MODEL_DIR="${NS3_ROOT}/models"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
ARCHIVE_DIR="${OUTPUT_DIR}/archives"
MODEL_NAME="${MODEL_NAME:-gold_focused_convergence_theta.csv}"
LOG="${LOG:-${OUTPUT_DIR}/gold_focused_training.log}"
EPOCHS="${EPOCHS:-2}"
TRACE_START="${TRACE_START:-1}"
TRACE_END="${TRACE_END:-20}"
SKIP_TRACES="${SKIP_TRACES:-12}"
TRAIN_EPISODES_PER_TRACE="${TRAIN_EPISODES_PER_TRACE:-3}"
CONTINUE="${CONTINUE:-0}"

# Decay schedules (now wired into BanditMuLearner via OSCC_BANDIT_* env)
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.008}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.0001}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.99995}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.06}"
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN:-0.002}"
export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY:-0.99995}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.99}"
export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP:-0.5}"
export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP:-1.5}"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${CHECKPOINT_DIR}" "${ARCHIVE_DIR}"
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

SUMMARY="${OUTPUT_DIR}/gold_focused_summary.csv"
if [[ "${CONTINUE}" != "1" ]]; then
  echo "epoch,trace,instance,status,start_updates,end_updates,started_at,finished_at" > "${SUMMARY}"
fi

is_trace_excluded() {
  local trace="$1"
  [[ -z "${SKIP_TRACES}" ]] && return 1
  local t
  IFS=',' read -ra SKIP_LIST <<< "${SKIP_TRACES}"
  for t in "${SKIP_LIST[@]}"; do
    t="${t//[[:space:]]/}"
    [[ -n "${t}" && "${trace}" == "${t}" ]] && return 0
  done
  return 1
}

{
  echo "=== GOLD focused convergence retrain ==="
  echo "Started $(date)"
  echo "Output: ${OUTPUT_DIR}"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "Per-trace repeats: ${TRAIN_EPISODES_PER_TRACE}"
  echo "lr=${OSCC_BANDIT_LR} -> min ${OSCC_BANDIT_LR_MIN} (decay ${OSCC_BANDIT_LR_DECAY})"
  echo "sigma=${OSCC_BANDIT_EXPLORATION_SIGMA} -> min ${OSCC_BANDIT_EXPLORATION_SIGMA_MIN} (decay ${OSCC_BANDIT_EXPLORATION_DECAY})"
} | tee "${LOG}"

for epoch in $(seq 1 "${EPOCHS}"); do
  echo "" | tee -a "${LOG}"
  echo "########## Epoch ${epoch}/${EPOCHS} $(date) ##########" | tee -a "${LOG}"
  for i in $(seq "${TRACE_START}" "${TRACE_END}"); do
    is_trace_excluded "${i}" && continue
    TRACE_FILE="${TRACE_DIR}/AItrans_${i}.log"
    INSTANCE="gold_focus_AItrans_${i}"
    STARTED_AT="$(date '+%F %T')"
    START_UPDATES="$(read_model_updates)"

    echo "---------- Epoch ${epoch} Trace ${i} x${TRAIN_EPISODES_PER_TRACE} updates=${START_UPDATES} ----------" | tee -a "${LOG}"

    set +e
    ./waf --run "webrtc-TFMN-AC-RL1 \
      --trace='${TRACE_FILE}' \
      --it=${INSTANCE} \
      --folder=GOLD_Training_results/focused \
      --learner=true \
      --learner_type=bandit \
      --train_episodes=${TRAIN_EPISODES_PER_TRACE} \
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
      cp "${REWARD_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_Frame-Rt-Reward.csv"
      [[ -n "${TRACE_CSV}" && -f "${TRACE_CSV}" ]] && \
        cp "${TRACE_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_learner_training_trace.csv"
      QOE_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*OSCC_qoe.csv 2>/dev/null | head -1 || true)
      [[ -n "${QOE_CSV}" && -f "${QOE_CSV}" ]] && \
        cp "${QOE_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_OSCC_qoe.csv"
      python3 "${NS3_ROOT}/Online_Training_results/append_convergence_log.py" \
        "${epoch}" "${i}" "${START_UPDATES}" "${REWARD_CSV}" "${LEARNER_CSV}" "${TRACE_CSV}" >> "${LOG}" 2>&1 || true
      STATUS_STR="success"
    else
      STATUS_STR="failed(${STATUS})"
    fi
    echo "${epoch},${i},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},${FINISHED_AT}" >> "${SUMMARY}"
  done
  cp "${MODEL_DIR}/${MODEL_NAME}" "${CHECKPOINT_DIR}/epoch_${epoch}.csv"
done

python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/rebuild_policy_convergence.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/rebuild_qoe_convergence.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_fitted.py" --output-dir "${OUTPUT_DIR}"
python3 "${NS3_ROOT}/Online_Training_results/plot_post_convergence_analysis.py" --output-dir "${OUTPUT_DIR}"

echo "Done. Model updates=$(read_model_updates)" | tee -a "${LOG}"
echo "Figures: ${OUTPUT_DIR}/convergence_fitted_analysis.png" | tee -a "${LOG}"
