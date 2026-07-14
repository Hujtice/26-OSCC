#!/usr/bin/env bash
# TableMuLearner Phase-1: per-(Rt,loss) online update on single trace.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/table_train_v2"
MODEL_DIR="${NS3_ROOT}/models"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_v2.csv}"
SEED_MODEL="${SEED_MODEL:-global_rt_loss_mu_matrix.csv}"
LOG="${LOG:-${OUTPUT_DIR}/table_v2_training.log}"
TRACE_ID="${TRACE_ID:-3}"
TRAIN_EPISODES="${TRAIN_EPISODES:-40}"
INSTANCE="gold_table_AItrans_${TRACE_ID}"

# Table learner hyperparams (applied via ApplyBanditEnvConfig in simulation.cc)
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.015}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.97}"
export OSCC_TABLE_MONOTONIC="${OSCC_TABLE_MONOTONIC:-0}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ "${CONTINUE:-0}" != "1" ]]; then
  rm -f "${OUTPUT_DIR}/convergence_trace_summary.csv"
  rm -f "${OUTPUT_DIR}/convergence_reward_iterations.csv"
  rm -f "${OUTPUT_DIR}/convergence_loss_iterations.csv"
  rm -f "${MODEL_DIR}/${MODEL_NAME}"
  if [[ -f "${MODEL_DIR}/${SEED_MODEL}" ]]; then
    cp "${MODEL_DIR}/${SEED_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"
  fi
fi

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"
STARTED_AT="$(date '+%F %T')"
START_UPDATES="$(read_model_updates)"

{
  echo "=== TableMuLearner Phase-1 training ==="
  echo "Started $(date)"
  echo "Trace: AItrans_${TRACE_ID} x${TRAIN_EPISODES} episodes"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
  echo "lr=${OSCC_BANDIT_LR} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY} monotonic=${OSCC_TABLE_MONOTONIC}"
  echo "seed=${MODEL_DIR}/${SEED_MODEL} -> ${MODEL_DIR}/${MODEL_NAME}"
} | tee "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/table_train_v2 \
  --learner=true \
  --learner_type=table \
  --table_lookup=true \
  --train_episodes=${TRAIN_EPISODES} \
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

echo "1,${TRACE_ID},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STARTED_AT},$(date '+%F %T')" \
  > "${OUTPUT_DIR}/table_v2_summary.csv"

if [[ "${STATUS_STR}" == "success" ]]; then
  python3 "${NS3_ROOT}/Online_Training_results/merge_multi_episode_convergence.py" \
    --output-dir "${OUTPUT_DIR}" --epoch 1 --trace "${TRACE_ID}" \
    --instance-prefix "${INSTANCE}" >> "${LOG}" 2>&1
  python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
  python3 "${NS3_ROOT}/Online_Training_results/plot_convergence_evidence.py" \
    --output-dir "${OUTPUT_DIR}" --ma-window 500 --reward-zoom-max 0
fi

echo "Done. status=${STATUS_STR} table_visits=$(read_model_updates)" | tee -a "${LOG}"
