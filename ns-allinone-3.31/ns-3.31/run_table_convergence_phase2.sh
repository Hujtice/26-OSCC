#!/usr/bin/env bash
# TableMuLearner Phase-2: frozen table (lookup-only), repeat episodes to verify plateau.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/table_train_phase2"
MODEL_DIR="${NS3_ROOT}/models"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_table_v2.csv}"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_phase2.csv}"
LOG="${LOG:-${OUTPUT_DIR}/table_phase2_training.log}"
TRACE_ID="${TRACE_ID:-3}"
TRAIN_EPISODES="${TRAIN_EPISODES:-10}"
INSTANCE="gold_table_p2_AItrans_${TRACE_ID}"

export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ ! -f "${MODEL_DIR}/${SOURCE_MODEL}" ]]; then
  echo "ERROR: source table missing: ${MODEL_DIR}/${SOURCE_MODEL}" >&2
  exit 1
fi
cp -f "${MODEL_DIR}/${SOURCE_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"

read_model_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"
START_UPDATES="$(read_model_updates)"

{
  echo "=== TableMuLearner Phase-2 (lookup-only, frozen table) ==="
  echo "Started $(date)"
  echo "Source: ${SOURCE_MODEL} visits=${START_UPDATES}"
  echo "Trace: AItrans_${TRACE_ID} x${TRAIN_EPISODES} episodes"
} | tee "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/table_train_phase2 \
  --learner=false \
  --table_lookup=true \
  --learner_type=table \
  --train_episodes=${TRAIN_EPISODES} \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --mu_table_model=${MODEL_NAME}" >> "${LOG}" 2>&1
STATUS=$?
set -e

REWARD_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
STATUS_STR="failed(${STATUS})"
[[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]] && STATUS_STR="success"

if [[ "${STATUS_STR}" == "success" ]]; then
  python3 "${NS3_ROOT}/Online_Training_results/merge_multi_episode_convergence.py" \
    --output-dir "${OUTPUT_DIR}" --epoch 2 --trace "${TRACE_ID}" \
    --instance-prefix "${INSTANCE}" >> "${LOG}" 2>&1
  python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"
fi

echo "Done. status=${STATUS_STR}" | tee -a "${LOG}"
