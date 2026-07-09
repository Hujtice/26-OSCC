#!/usr/bin/env bash
# Retrain from scratch and log convergence for GOLD-equivalent paper figure.
# NOTE: bandit_w15_best_GOLD.csv only stores final theta; this run reproduces
# a fresh training trajectory with the same hyperparameters and trace set.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results"
MODEL_DIR="${NS3_ROOT}/models"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
ARCHIVE_DIR="${OUTPUT_DIR}/archives"
MODEL_NAME="${MODEL_NAME:-gold_convergence_bandit_theta.csv}"
LOG="${LOG:-${OUTPUT_DIR}/gold_convergence_training.log}"
SUMMARY="${OUTPUT_DIR}/gold_convergence_summary.csv"
EPOCHS="${EPOCHS:-2}"
EPOCH_OFFSET="${EPOCH_OFFSET:-0}"
TRACE_START="${TRACE_START:-1}"
TRACE_END="${TRACE_END:-20}"
SKIP_TRACES="${SKIP_TRACES:-12}"
TARGET_UPDATES="${TARGET_UPDATES:-0}"
CONTINUE="${CONTINUE:-0}"
RESUME_EPOCH="${RESUME_EPOCH:-1}"
RESUME_TRACE="${RESUME_TRACE:-11}"

# Convergence-oriented Bandit hyperparameters (override via env)
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.005}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.0005}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.99998}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.08}"
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN:-0.005}"
export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY:-0.99998}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.99}"
export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP:-0.5}"
export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP:-2.0}"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${CHECKPOINT_DIR}" "${ARCHIVE_DIR}"
cd "${NS3_ROOT}"

if [[ "${CONTINUE}" != "1" ]]; then
  rm -f "${OUTPUT_DIR}/convergence_trace_summary.csv" "${OUTPUT_DIR}/convergence_reward_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_loss_iterations.csv"
  rm -f "${MODEL_DIR}/${MODEL_NAME}"
fi

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"
export OSCC_BANDIT_MODEL_PATH="${MODEL_DIR}/${MODEL_NAME}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

{
  echo "=== GOLD convergence retrain ($(if [[ "${CONTINUE}" == "1" ]]; then echo "continue"; else echo "fresh theta"; fi), logged iterations) ==="
  echo "Started at $(date)"
  echo "Continue mode: ${CONTINUE}"
  if [[ "${CONTINUE}" == "1" ]]; then
    echo "Resume from: epoch ${RESUME_EPOCH}, trace AItrans_${RESUME_TRACE}"
    echo "Current updates: $(read_model_updates)"
  fi
  echo "Target updates: $(if [[ "${TARGET_UPDATES}" == "0" ]]; then echo "none (run all epochs)"; else echo "${TARGET_UPDATES}"; fi)"
  echo "Traces: AItrans_${TRACE_START}.log .. AItrans_${TRACE_END}.log (skip: ${SKIP_TRACES:-none})"
  echo "Epochs: ${EPOCHS}"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "Convergence logs: ${OUTPUT_DIR}/convergence_reward_iterations.csv"
  echo "Convergence: lr=${OSCC_BANDIT_LR} sigma=${OSCC_BANDIT_EXPLORATION_SIGMA} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY}"
} | tee -a "${LOG}"

if [[ "${CONTINUE}" != "1" ]]; then
  echo "epoch,trace,instance,status,start_updates,end_updates,started_at,finished_at" > "${SUMMARY}"
fi

should_skip_trace() {
  local epoch="$1"
  local trace="$2"
  if [[ "${CONTINUE}" != "1" ]]; then
    return 1
  fi
  if (( epoch < RESUME_EPOCH )); then
    return 0
  fi
  if (( epoch == RESUME_EPOCH && trace < RESUME_TRACE )); then
    return 0
  fi
  return 1
}

is_trace_excluded() {
  local trace="$1"
  if [[ -z "${SKIP_TRACES}" ]]; then
    return 1
  fi
  local t
  IFS=',' read -ra SKIP_LIST <<< "${SKIP_TRACES}"
  for t in "${SKIP_LIST[@]}"; do
    t="${t//[[:space:]]/}"
    if [[ -n "${t}" && "${trace}" == "${t}" ]]; then
      return 0
    fi
  done
  return 1
}

for epoch in $(seq $((EPOCH_OFFSET + 1)) "${EPOCHS}"); do
  run_idx=$((epoch - EPOCH_OFFSET))
  echo "" | tee -a "${LOG}"
  echo "########## Epoch ${epoch}/${EPOCHS} (run ${run_idx}/${EPOCHS}) started at $(date) ##########" | tee -a "${LOG}"

  for i in $(seq "${TRACE_START}" "${TRACE_END}"); do
    if is_trace_excluded "${i}"; then
      echo "Skipping trace AItrans_${i} (excluded via SKIP_TRACES=${SKIP_TRACES})" | tee -a "${LOG}"
      continue
    fi
    if should_skip_trace "${epoch}" "${i}"; then
      echo "Skipping epoch ${epoch} trace AItrans_${i} (already completed)" | tee -a "${LOG}"
      continue
    fi
    TRACE_FILE="${TRACE_DIR}/AItrans_${i}.log"
    INSTANCE="gold_conv_AItrans_${i}"
    STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
    START_UPDATES="$(read_model_updates)"

    echo "---------- Epoch ${epoch}, Trace AItrans_${i}, start_updates=${START_UPDATES} ----------" | tee -a "${LOG}"

    set +e
    ./waf --run "webrtc-TFMN-AC-RL1 \
      --trace='${TRACE_FILE}' \
      --it=${INSTANCE} \
      --folder=GOLD_Training_results \
      --learner=true \
      --learner_type=bandit \
      --train_episodes=1 \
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
    FINISHED_AT="$(date '+%Y-%m-%d %H:%M:%S')"

    if [[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]]; then
      cp "${REWARD_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_Frame-Rt-Reward.csv"
      if [[ -n "${TRACE_CSV}" && -f "${TRACE_CSV}" ]]; then
        cp "${TRACE_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_learner_training_trace.csv"
      fi
      QOE_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*OSCC_qoe.csv 2>/dev/null | head -1 || true)
      if [[ -n "${QOE_CSV}" && -f "${QOE_CSV}" ]]; then
        cp "${QOE_CSV}" "${ARCHIVE_DIR}/epoch_${epoch}_trace_${i}_OSCC_qoe.csv"
      fi
      python3 "${NS3_ROOT}/Online_Training_results/append_convergence_log.py" \
        "${epoch}" "${i}" "${START_UPDATES}" "${REWARD_CSV}" "${LEARNER_CSV}" "${TRACE_CSV}" >> "${LOG}" 2>&1 || {
        echo "WARNING: append_convergence_log failed for epoch ${epoch}" | tee -a "${LOG}"
      }
      STATUS_STR="success"
    else
      STATUS_STR="failed(${STATUS})"
      echo "WARNING: trace AItrans_${i} epoch ${epoch} failed or missing reward csv" | tee -a "${LOG}"
    fi

    echo "${epoch},${i},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},${FINISHED_AT}" >> "${SUMMARY}"
  done

  cp "${MODEL_DIR}/${MODEL_NAME}" "${CHECKPOINT_DIR}/epoch_${epoch}.csv"
  echo "Epoch ${epoch} checkpoint saved: updates=$(read_model_updates)" | tee -a "${LOG}"

  CURRENT_UPDATES="$(read_model_updates)"
  if [[ "${TARGET_UPDATES}" != "0" && "${CURRENT_UPDATES}" -ge "${TARGET_UPDATES}" ]]; then
    echo "Reached target updates (${CURRENT_UPDATES} >= ${TARGET_UPDATES}), stopping early." | tee -a "${LOG}"
    break
  fi
done

python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" \
  --output-dir "${OUTPUT_DIR}" | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/plot_reward_convergence_mpafec.py" \
  --iter-csv "${OUTPUT_DIR}/convergence_reward_iterations_clean.csv" \
  --out "${OUTPUT_DIR}/reward_convergence_GOLD_retrain.png" \
  --title "图 4-x OSCC Bandit 组级奖励收敛曲线" \
  --label "OSCC-Bandit" \
  --ma-window 3000 \
  --no-clean | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/plot_reward_convergence_v2.py" \
  --iter-csv "${OUTPUT_DIR}/convergence_reward_iterations_clean.csv" \
  --summary-csv "${OUTPUT_DIR}/convergence_trace_summary.csv" \
  --out "${OUTPUT_DIR}/reward_convergence_GOLD_multitrace_v2.png" \
  --title "OSCC Bandit 多 trace 收敛曲线" \
  --ma-window 3000 | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/plot_loss_convergence_mpafec.py" \
  --loss-csv "${OUTPUT_DIR}/convergence_loss_iterations_clean.csv" \
  --out "${OUTPUT_DIR}/loss_convergence_GOLD_real.png" \
  --title "图 4-x OSCC Bandit 在线训练损失收敛曲线" \
  --ma-window 3000 \
  --no-clean | tee -a "${LOG}"

bash "${OUTPUT_DIR}/plot_gold_convergence.sh" | tee -a "${LOG}"

echo "" | tee -a "${LOG}"
echo "=== GOLD convergence retrain completed at $(date) ===" | tee -a "${LOG}"
echo "Final model: ${MODEL_DIR}/${MODEL_NAME} (updates=$(read_model_updates))" | tee -a "${LOG}"
echo "Plot: ${OUTPUT_DIR}/reward_convergence_GOLD_retrain.png" | tee -a "${LOG}"
echo "Loss plot: ${OUTPUT_DIR}/loss_convergence_GOLD_real.png" | tee -a "${LOG}"
