#!/usr/bin/env bash
# TableMuLearner Phase-2: hold-out trace, frozen table, repeat episodes for per-Rt plateau.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${PHASE2_OUTPUT_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_phase2}"
MODEL_DIR="${NS3_ROOT}/models"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_table_mt.csv}"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt_phase2.csv}"
LOG="${LOG:-${OUTPUT_DIR}/table_multitrace_phase2.log}"

HOLDOUT_TRACE="${HOLDOUT_TRACE:-20}"
TRAIN_EPISODES="${TRAIN_EPISODES:-10}"
INSTANCE="gold_table_mt_p2_AItrans_${HOLDOUT_TRACE}"

export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ ! -f "${MODEL_DIR}/${SOURCE_MODEL}" ]]; then
  echo "ERROR: source table missing: ${MODEL_DIR}/${SOURCE_MODEL}" >&2
  exit 1
fi
if [[ "${SOURCE_MODEL}" != "${MODEL_NAME}" ]]; then
  cp -f "${MODEL_DIR}/${SOURCE_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"
fi

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"

TRACE_FILE="${TRACE_DIR}/AItrans_${HOLDOUT_TRACE}.log"
if [[ ! -f "${TRACE_FILE}" ]]; then
  echo "ERROR: hold-out trace missing: ${TRACE_FILE}" >&2
  exit 1
fi

{
  echo "=== TableMuLearner hold-out Phase-2 (frozen table) ==="
  echo "Started $(date)"
  echo "Hold-out trace: AItrans_${HOLDOUT_TRACE} (NOT used in Phase-1 training)"
  echo "Episodes: ${TRAIN_EPISODES}"
  echo "Source model: ${SOURCE_MODEL}"
} | tee "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder="${OUTPUT_DIR#${NS3_ROOT}/}" \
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
  python3 "${NS3_ROOT}/Online_Training_results/merge_multitrace_convergence.py" \
    --output-dir "${OUTPUT_DIR}" \
    --data-dir "${OUTPUT_DIR}" \
    --traces "${HOLDOUT_TRACE}" \
    --eps-per-trace "${TRAIN_EPISODES}" \
    --instance-template "gold_table_mt_p2_AItrans_{trace}" \
    --epoch 2 >> "${LOG}" 2>&1
  python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" --output-dir "${OUTPUT_DIR}"

  # Flat episodes use local index 1..N; check_rt_reward_uplift adds phase1 offset.
  python3 "${NS3_ROOT}/Online_Training_results/remap_multitrace_episodes.py" \
    --input-dir "${OUTPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}/episode_flat" \
    --traces "${HOLDOUT_TRACE}" \
    --eps-per-trace "${TRAIN_EPISODES}" \
    --instance-template "gold_table_mt_p2_AItrans_{trace}" \
    --output-prefix "gold_table_mt_p2" \
    --global-ep-start 1 >> "${LOG}" 2>&1
fi

echo "Done Phase-2. status=${STATUS_STR}" | tee -a "${LOG}"
[[ "${STATUS_STR}" == "success" ]]
