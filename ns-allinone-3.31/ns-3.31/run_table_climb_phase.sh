#!/usr/bin/env bash
# Same-trace climb: continue Table updates (learner=true) to push per-Rt reward up.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUTPUT_DIR="${CLIMB_OUTPUT_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_climb}"
MODEL_DIR="${NS3_ROOT}/models"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_table_mt.csv}"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_mt_climb.csv}"
LOG="${LOG:-${OUTPUT_DIR}/table_multitrace_climb.log}"

CLIMB_TRACE="${CLIMB_TRACE:-20}"
TRAIN_EPISODES="${TRAIN_EPISODES:-15}"
INSTANCE="gold_table_mt_climb_AItrans_${CLIMB_TRACE}"

export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.010}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.96}"
export OSCC_TABLE_MONOTONIC="${OSCC_TABLE_MONOTONIC:-0}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

if [[ ! -f "${MODEL_DIR}/${SOURCE_MODEL}" ]]; then
  echo "ERROR: source table missing: ${MODEL_DIR}/${SOURCE_MODEL}" >&2
  exit 1
fi
cp -f "${MODEL_DIR}/${SOURCE_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"

export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"
TRACE_FILE="${TRACE_DIR}/AItrans_${CLIMB_TRACE}.log"

{
  echo "=== TableMuLearner climb (learner=true, same-trace) ==="
  echo "Started $(date)"
  echo "Trace: AItrans_${CLIMB_TRACE} x${TRAIN_EPISODES}"
  echo "Source: ${SOURCE_MODEL} -> ${MODEL_NAME}"
  echo "lr=${OSCC_BANDIT_LR} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY}"
} | tee "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder="${OUTPUT_DIR#${NS3_ROOT}/}" \
  --learner=true \
  --table_lookup=true \
  --learner_type=table \
  --train_episodes=${TRAIN_EPISODES} \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --mu_table_model=models/${MODEL_NAME}" >> "${LOG}" 2>&1
STATUS=$?
set -e

REWARD_CSV=$(ls -1 "${OUTPUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
STATUS_STR="failed(${STATUS})"
[[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]] && STATUS_STR="success"

if [[ "${STATUS_STR}" == "success" ]]; then
  python3 "${NS3_ROOT}/Online_Training_results/remap_multitrace_episodes.py" \
    --input-dir "${OUTPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}/episode_flat" \
    --traces "${CLIMB_TRACE}" \
    --eps-per-trace "${TRAIN_EPISODES}" \
    --instance-template "gold_table_mt_climb_AItrans_{trace}" \
    --output-prefix "gold_table_mt_climb" \
    --global-ep-start 1 >> "${LOG}" 2>&1
fi

echo "Done climb. status=${STATUS_STR}" | tee -a "${LOG}"
[[ "${STATUS_STR}" == "success" ]]
