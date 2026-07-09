#!/usr/bin/env bash
# Hold-out eval: baseline μ=1 vs trained θ_final on hold-out (12) and in-train traces.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUT_DIR="${NS3_ROOT}/GOLD_Training_results/diagnostics"
TRAINED_MODEL="${NS3_ROOT}/models/gold_retrain_real_loss_theta.csv"
HOLDOUT_TRACES="${HOLDOUT_TRACES:-12}"
IN_TRAIN_TRACES="${IN_TRAIN_TRACES:-3,7,15}"
LOG="${OUT_DIR}/holdout_eval.log"

mkdir -p "${OUT_DIR}"
cd "${NS3_ROOT}"

SUMMARY="${OUT_DIR}/holdout_eval_summary.csv"
echo "trace,model,holdout,mean_qoe,mean_reward,status,qoe_csv,reward_csv" > "${SUMMARY}"

run_eval() {
  local trace="$1"
  local model_name="$2"
  local holdout_flag="$3"
  shift 3
  local extra_args=("$@")
  local instance="diag_holdout_t${trace}_${model_name}"
  local started
  started="$(date '+%F %T')"
  echo "[${started}] trace=${trace} model=${model_name} holdout=${holdout_flag}" | tee -a "${LOG}"

  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${trace}.log' \
    --it=${instance} \
    --folder=GOLD_Training_results/diagnostics \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --train_episodes=1 \
    ${extra_args[*]}" >> "${LOG}" 2>&1
  local status=$?
  set -e

  local qoe_csv reward_csv mean_qoe mean_reward status_str
  qoe_csv=$(ls -1 "${OUT_DIR}/${instance}"*OSCC_qoe.csv 2>/dev/null | head -1 || true)
  reward_csv=$(ls -1 "${OUT_DIR}/${instance}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  mean_qoe=""
  mean_reward=""
  status_str="failed(${status})"
  if [[ ${status} -eq 0 && -n "${qoe_csv}" && -f "${qoe_csv}" ]]; then
    mean_qoe=$(python3 - <<PY
import csv, numpy as np
from pathlib import Path
vals=[]
for row in csv.reader(open("${qoe_csv}")):
    if not row or row[0].startswith('#') or row[0]=='frame_id': continue
    try: vals.append(float(row[10]))
    except: pass
print(f"{np.mean(vals):.4f}" if vals else "")
PY
)
    if [[ -n "${reward_csv}" && -f "${reward_csv}" ]]; then
      mean_reward=$(python3 - <<PY
import csv, numpy as np
vals=[]
for row in csv.reader(open("${reward_csv}")):
    if not row or row[0].startswith('#') or row[0]=='frame_id': continue
    try: vals.append(float(row[4]))
    except: pass
print(f"{np.mean(vals):.4f}" if vals else "")
PY
)
    fi
    status_str="success"
  fi
  echo "${trace},${model_name},${holdout_flag},${mean_qoe},${mean_reward},${status_str},${qoe_csv},${reward_csv}" >> "${SUMMARY}"
}

IFS=',' read -ra IN_TRAIN <<< "${IN_TRAIN_TRACES}"
IFS=',' read -ra HOLDOUT <<< "${HOLDOUT_TRACES}"

for t in "${HOLDOUT[@]}" "${IN_TRAIN[@]}"; do
  t="${t//[[:space:]]/}"
  [[ -z "${t}" ]] && continue
  holdout_flag="0"
  for h in "${HOLDOUT[@]}"; do
    h="${h//[[:space:]]/}"
    if [[ "${t}" == "${h}" ]]; then holdout_flag="1"; fi
  done
  run_eval "${t}" "baseline_mu1" "${holdout_flag}" "--learner=false" "--mu=1.0"
  run_eval "${t}" "trained_theta" "${holdout_flag}" \
    "--eval_only=true" \
    "--learner_type=bandit" \
    "--model_dir=models" \
    "--bandit_model=${TRAINED_MODEL}"
done

python3 "${NS3_ROOT}/Online_Training_results/summarize_convergence_diagnostics.py" \
  --diag-dir "${OUT_DIR}"

echo "Done. Summary: ${SUMMARY}" | tee -a "${LOG}"
