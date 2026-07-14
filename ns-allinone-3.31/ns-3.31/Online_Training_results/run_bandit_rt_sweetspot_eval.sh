#!/usr/bin/env bash
# Frozen Bandit eval on multiple traces: check whether Rt=4 remains the reward sweet spot.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUT_DIR="${NS3_ROOT}/GOLD_Training_results/bandit_rt_sweetspot_eval"
MODEL="${MODEL:-gold_reference_v2_theta.csv}"
TRACES="${TRACES:-0,3,7,12,15,20}"
LOG="${OUT_DIR}/eval.log"

mkdir -p "${OUT_DIR}"
cd "${NS3_ROOT}"
export OSCC_TRAINING_OUTPUT_DIR="${OUT_DIR}"
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

{
  echo "=== Bandit per-Rt sweet-spot multi-trace eval ==="
  echo "Started $(date)"
  echo "Model: models/${MODEL} (frozen / eval_only)"
  echo "Traces: ${TRACES}"
} | tee "${LOG}"

IFS=',' read -ra TRACE_LIST <<< "${TRACES}"
for t in "${TRACE_LIST[@]}"; do
  t="${t//[[:space:]]/}"
  [[ -z "${t}" ]] && continue
  TRACE_FILE="${TRACE_DIR}/AItrans_${t}.log"
  if [[ ! -f "${TRACE_FILE}" ]]; then
    echo "SKIP missing ${TRACE_FILE}" | tee -a "${LOG}"
    continue
  fi
  INSTANCE="bandit_sweet_t${t}"
  echo "" | tee -a "${LOG}"
  echo "---------- Trace AItrans_${t} ----------" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_FILE}' \
    --it=${INSTANCE} \
    --folder=GOLD_Training_results/bandit_rt_sweetspot_eval \
    --eval_only=true \
    --learner_type=bandit \
    --train_episodes=1 \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  REWARD_CSV=$(ls -1 "${OUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  if [[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]]; then
    echo "OK ${REWARD_CSV}" | tee -a "${LOG}"
  else
    echo "FAIL status=${STATUS}" | tee -a "${LOG}"
  fi
done

python3 "${NS3_ROOT}/Online_Training_results/analyze_bandit_rt_sweetspot.py" \
  --data-dir "${OUT_DIR}" \
  --out-csv "${OUT_DIR}/per_trace_rt_summary.csv" \
  2>&1 | tee -a "${LOG}"

echo "Done $(date)" | tee -a "${LOG}"
