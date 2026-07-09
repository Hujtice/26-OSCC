#!/usr/bin/env bash
# Repeat training on a single trace to test within-environment ||Δθ|| decay.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
OUT_DIR="${NS3_ROOT}/GOLD_Training_results/diagnostics"
MODEL_DIR="${NS3_ROOT}/models"
MODEL_NAME="${MODEL_NAME:-single_trace_repeat_theta.csv}"
TRACE_ID="${TRACE_ID:-3}"
REPEAT_EPISODES="${REPEAT_EPISODES:-5}"
LOG="${OUT_DIR}/single_trace_repeat.log"

mkdir -p "${OUT_DIR}" "${MODEL_DIR}"
cd "${NS3_ROOT}"

if [[ ! -f "${MODEL_DIR}/${MODEL_NAME}" ]]; then
  cat > "${MODEL_DIR}/${MODEL_NAME}" <<EOF
# BanditMuLearner persistent theta (Route A, dim=7)
baseline,update_count
0,0
theta
0,0,0,0,0,0,0
EOF
fi

SUMMARY="${OUT_DIR}/single_trace_repeat_summary.csv"
echo "episode,trace,updates_start,updates_end,mean_reward,delta_theta_ma_early,delta_theta_ma_late,ratio_late_early,trace_csv,status" > "${SUMMARY}"

INSTANCE="diag_repeat_tr${TRACE_ID}"
TRACE_FILE="${TRACE_DIR}/AItrans_${TRACE_ID}.log"

read_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" \
    "${MODEL_DIR}/${MODEL_NAME}" 2>/dev/null || echo 0
}

{
  echo "=== Single-trace repeat: AItrans_${TRACE_ID} x ${REPEAT_EPISODES} ==="
  echo "Started $(date)"
  echo "Model: ${MODEL_DIR}/${MODEL_NAME}"
} | tee "${LOG}"

set +e
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='${TRACE_FILE}' \
  --it=${INSTANCE} \
  --folder=GOLD_Training_results/diagnostics \
  --learner=true \
  --learner_type=bandit \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --bandit_model=${MODEL_NAME} \
  --train_episodes=${REPEAT_EPISODES}" >> "${LOG}" 2>&1
STATUS=$?
set -e

for ep in $(seq 1 "${REPEAT_EPISODES}"); do
  reward_csv=$(ls -1 "${OUT_DIR}/${INSTANCE}_ep${ep}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  trace_csv=$(ls -1 "${OUT_DIR}/${INSTANCE}_ep${ep}"*learner_training_trace.csv 2>/dev/null | head -1 || true)
  if [[ -n "${trace_csv}" && -f "${trace_csv}" ]]; then
    cp "${trace_csv}" "${OUT_DIR}/repeat_ep${ep}_trace${TRACE_ID}_learner_training_trace.csv"
  fi

  mean_reward=""
  dt_early=""
  dt_late=""
  ratio=""
  status_ep="missing"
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
    status_ep="ok"
  fi
  if [[ -n "${trace_csv}" && -f "${trace_csv}" ]]; then
    read dt_early dt_late ratio <<< "$(python3 - <<PY
import csv, numpy as np
from pathlib import Path
p=Path("${trace_csv}")
dts=[]
for raw in csv.reader(p.open()):
    if not raw or raw[0].startswith('#') or raw[0]=='update': continue
    if len(raw)<9: continue
    try: dts.append(float(raw[8]))
    except: pass
if not dts:
    print("0 0 0"); raise SystemExit
arr=np.array(dts)
w=min(1000,len(arr)); ma=np.convolve(arr,np.ones(w)/w,mode='valid')
q=max(1,len(ma)//4)
e=ma[:q].mean(); l=ma[-q:].mean()
print(f"{e:.8e} {l:.8e} {l/max(e,1e-12):.4f}")
PY
)"
  fi
  echo "${ep},${TRACE_ID},,,${mean_reward},${dt_early},${dt_late},${ratio},${trace_csv},${status_ep}" >> "${SUMMARY}"
done

python3 "${NS3_ROOT}/Online_Training_results/summarize_convergence_diagnostics.py" \
  --diag-dir "${OUT_DIR}"

echo "Repeat training exit=${STATUS}. Summary: ${SUMMARY}" | tee -a "${LOG}"
