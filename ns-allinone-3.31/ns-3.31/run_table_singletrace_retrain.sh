#!/usr/bin/env bash
# Single-trace Table retrain (reference-style, NO separate Phase2 labelling).
# Protocol: AItrans_3 x 30 continuous online episodes.
# Once the table stabilizes, late episodes naturally flatten near the run-best —
# same visual effect as frozen Phase2, but just continued training on one trace.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
OUTPUT_DIR="${NS3_ROOT}/GOLD_Training_results/table_singletrace_retrain"
MODEL_DIR="${NS3_ROOT}/models"
MODEL_NAME="${MODEL_NAME:-gold_reference_table_single.csv}"
SEED_MODEL="${SEED_MODEL:-global_rt_loss_mu_matrix.csv}"
LOG="${OUTPUT_DIR}/training.log"
TRACE_ID="${TRACE_ID:-3}"
TRAIN_EPISODES="${TRAIN_EPISODES:-30}"
INSTANCE="gold_table_single_AItrans_${TRACE_ID}"

export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.008}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.96}"
export OSCC_TABLE_MONOTONIC="${OSCC_TABLE_MONOTONIC:-0}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1
export OSCC_TRAINING_OUTPUT_DIR="${OUTPUT_DIR}"

mkdir -p "${OUTPUT_DIR}" "${MODEL_DIR}" "${OUTPUT_DIR}/archives"
cd "${NS3_ROOT}"

# Fresh start from seed (or warm-start if provided)
rm -f "${OUTPUT_DIR}/convergence_"*.csv
rm -f "${MODEL_DIR}/${MODEL_NAME}"
if [[ -f "${MODEL_DIR}/${SEED_MODEL}" ]]; then
  cp "${MODEL_DIR}/${SEED_MODEL}" "${MODEL_DIR}/${MODEL_NAME}"
fi

TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"
{
  echo "=== TableMuLearner single-trace retrain ==="
  echo "Started $(date)"
  echo "Trace: AItrans_${TRACE_ID} x${TRAIN_EPISODES} ep (continuous online, no Phase2)"
  echo "lr=${OSCC_BANDIT_LR} baseline_decay=${OSCC_BANDIT_BASELINE_DECAY}"
  echo "Model: models/${MODEL_NAME} seed=${SEED_MODEL}"
} | tee "${LOG}"

./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/table_singletrace_retrain \
  --learner=true \
  --learner_type=table \
  --table_lookup=true \
  --train_episodes=${TRAIN_EPISODES} \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --mu_table_model=models/${MODEL_NAME}" >> "${LOG}" 2>&1

python3 "${NS3_ROOT}/Online_Training_results/merge_multi_episode_convergence.py" \
  --output-dir "${OUTPUT_DIR}" --epoch 1 --trace "${TRACE_ID}" \
  --instance-prefix "${INSTANCE}" >> "${LOG}" 2>&1

python3 "${NS3_ROOT}/Online_Training_results/export_clean_convergence_csv.py" \
  --output-dir "${OUTPUT_DIR}" >> "${LOG}" 2>&1

# Plot: reuse episode mean plot by pointing both v2 and phase2 at the same dir
# with a dummy phase2 prefix so only Phase1 episodes are plotted.
python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${OUTPUT_DIR}" \
  --v2-dir "${OUTPUT_DIR}" \
  --phase2-dir "${OUTPUT_DIR}" \
  --v2-prefix "${INSTANCE}" \
  --phase2-prefix "__none__" \
  --phase-boundary 0 \
  --reward-only >> "${LOG}" 2>&1

LATE_START=$((TRAIN_EPISODES - 5))
set +e
python3 "${NS3_ROOT}/Online_Training_results/check_rt_phase1_convergence.py" \
  --data-dir "${OUTPUT_DIR}" \
  --prefix "${INSTANCE}" \
  --total-eps "${TRAIN_EPISODES}" \
  --late-start "${LATE_START}" \
  --optimal-ratio 0.90 \
  --out-csv "${OUTPUT_DIR}/rt_phase1_convergence_check.csv" \
  2>&1 | tee -a "${LOG}"
CHECK_STATUS=$?
set -e

echo "=== Done $(date) ===" | tee -a "${LOG}"
echo "Rt plot: ${OUTPUT_DIR}/rt_group_episode_mean_convergence.png" | tee -a "${LOG}"
exit "${CHECK_STATUS}"
