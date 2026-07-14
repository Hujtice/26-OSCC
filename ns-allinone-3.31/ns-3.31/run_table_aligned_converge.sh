#!/usr/bin/env bash
# Per-episode climb + FROZEN eval score (critical: online reward != freeze reward).
# Pick checkpoint maximizing #main-Rts with freeze_reward >= P1max, then freeze 10 ep.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
V2_DIR="${V2_DIR_OVERRIDE:-${NS3_ROOT}/GOLD_Training_results/table_multitrace_v2}"
CLIMB_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_climb"
EVAL_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_climb_eval"
FREEZE_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_freeze"
CKPT_DIR="${CLIMB_DIR}/checkpoints"
MERGED_P2="${NS3_ROOT}/GOLD_Training_results/table_multitrace_climb_freeze_flat"
COMBINED_DIR="${NS3_ROOT}/GOLD_Training_results/table_multitrace_aligned_combined"
LOG="${COMBINED_DIR}/aligned_converge.log"

SHOW_TRACE="${SHOW_TRACE:-20}"
CLIMB_EPS="${CLIMB_EPS:-12}"
FREEZE_EPS="${FREEZE_EPS:-10}"
PHASE1_EPS="${PHASE1_EPS:-30}"
SOURCE_MODEL="${SOURCE_MODEL:-gold_reference_table_mt.csv}"
CLIMB_MODEL="gold_reference_table_mt_climb.csv"
FREEZE_MODEL="gold_reference_table_mt_freeze.csv"
MAIN_RTS="1,2,3,4,5,6"

mkdir -p "${COMBINED_DIR}" "${CKPT_DIR}" "${CLIMB_DIR}/episode_flat" "${EVAL_DIR}"
cd "${NS3_ROOT}"

{
  echo "=== Aligned converge v4: climb + freeze-score select ==="
  echo "Started $(date)"
  echo "trace=${SHOW_TRACE} climb=${CLIMB_EPS} freeze=${FREEZE_EPS}"
} | tee "${LOG}"

[[ -d "${V2_DIR}/episode_flat" && -f "models/${SOURCE_MODEL}" ]]

rm -rf "${CLIMB_DIR}" "${EVAL_DIR}" "${FREEZE_DIR}" "${MERGED_P2}"
mkdir -p "${CLIMB_DIR}/episode_flat" "${CKPT_DIR}" "${EVAL_DIR}" "${FREEZE_DIR}"

P1_BEST_CSV="${COMBINED_DIR}/p1_best_per_rt.csv"
python3 - <<PY
import csv, re, numpy as np
from pathlib import Path
from collections import defaultdict
d=Path("${V2_DIR}/episode_flat"); pat=re.compile(r"gold_table_mt_ep(\d+)_.*Frame-Rt-Reward\.csv$")
by=defaultdict(list)
for p in sorted(d.glob("gold_table_mt_ep*_Frame-Rt-Reward.csv")):
    m=pat.search(p.name)
    if not m or int(m.group(1))>${PHASE1_EPS}: continue
    vals=defaultdict(list)
    for line in p.open():
        if line.startswith("#") or line.startswith("frame"): continue
        a=line.strip().split(","); vals[int(a[1])].append(float(a[4]))
    for rt,v in vals.items(): by[rt].append(float(np.mean(v)))
with open("${P1_BEST_CSV}","w",newline="") as f:
    w=csv.writer(f); w.writerow(["rt","p1_best"])
    for rt in sorted(by):
        w.writerow([rt,max(by[rt])])
        if rt in (1,2,3,4,5,6): print(f"P1 Rt={rt} {max(by[rt]):.4f}")
PY

cp -f "models/${SOURCE_MODEL}" "models/${CLIMB_MODEL}"
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.012}"
export OSCC_BANDIT_BASELINE_DECAY=0.95
export OSCC_TABLE_MONOTONIC=0
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1
export OSCC_TRAINING_OUTPUT_DIR="${CLIMB_DIR}"
TRACE_FILE="traces/traces/AItrans_copy2/AItrans_${SHOW_TRACE}.log"
SCORE_CSV="${CKPT_DIR}/freeze_scores.csv"
echo "climb_ep,n_pass_main,mean_ratio_main,path" > "${SCORE_CSV}"

for ep in $(seq 1 "${CLIMB_EPS}"); do
  echo "---- climb update ep ${ep}/${CLIMB_EPS} ----" | tee -a "${LOG}"
  INST="gold_table_mt_climb_AItrans_${SHOW_TRACE}_ep${ep}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${NS3_ROOT}/${TRACE_FILE}' \
    --it=${INST} \
    --folder=GOLD_Training_results/table_multitrace_climb \
    --learner=true --table_lookup=true --learner_type=table \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --mu_table_model=models/${CLIMB_MODEL}" >> "${LOG}" 2>&1
  ST=$?; set -e
  RW=$(ls -1 "${CLIMB_DIR}/${INST}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  [[ ${ST} -eq 0 && -n "${RW}" ]] || { echo "climb fail ep ${ep}" >&2; exit 1; }
  cp -f "${RW}" "${CLIMB_DIR}/episode_flat/gold_table_mt_climb_ep$(printf '%03d' ${ep})_AItrans_${SHOW_TRACE}_gcc_1_mu=1.000000_L=0.010000_Frame-Rt-Reward.csv"
  CKPT="${CKPT_DIR}/climb_ep$(printf '%02d' ${ep}).csv"
  cp -f "models/${CLIMB_MODEL}" "${CKPT}"

  # FROZEN score (learner=false) — this is what Phase2 plateau will use
  echo "  freeze-score ep ${ep}" | tee -a "${LOG}"
  cp -f "${CKPT}" "models/${FREEZE_MODEL}"
  EINST="gold_table_mt_eval_AItrans_${SHOW_TRACE}_ep${ep}"
  export OSCC_TRAINING_OUTPUT_DIR="${EVAL_DIR}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${NS3_ROOT}/${TRACE_FILE}' \
    --it=${EINST} \
    --folder=GOLD_Training_results/table_multitrace_climb_eval \
    --learner=false --table_lookup=true --learner_type=table \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --mu_table_model=${FREEZE_MODEL}" >> "${LOG}" 2>&1
  ST=$?; set -e
  ERW=$(ls -1 "${EVAL_DIR}/${EINST}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  [[ ${ST} -eq 0 && -n "${ERW}" ]] || { echo "eval fail ep ${ep}" >&2; exit 1; }
  export OSCC_TRAINING_OUTPUT_DIR="${CLIMB_DIR}"

  python3 - <<PY
import csv, numpy as np
from collections import defaultdict
p1={int(r["rt"]):float(r["p1_best"]) for r in csv.DictReader(open("${P1_BEST_CSV}"))}
main={int(x) for x in "${MAIN_RTS}".split(",")}
vals=defaultdict(list)
for line in open("${ERW}"):
    if line.startswith("#") or line.startswith("frame"): continue
    a=line.strip().split(","); vals[int(a[1])].append(float(a[4]))
means={rt:float(np.mean(v)) for rt,v in vals.items()}
n=sum(1 for rt in main if rt in means and means[rt]>=p1[rt])
ratios=[means[rt]/p1[rt] for rt in main if rt in means and p1[rt]>0]
mr=float(np.mean(ratios)) if ratios else 0.0
with open("${SCORE_CSV}","a",newline="") as f:
    csv.writer(f).writerow([${ep}, n, f"{mr:.6f}", "${CKPT}"])
print(f"  FREEZE-score pass={n}/6 mean_ratio={mr:.3f}")
for rt in sorted(main):
    if rt in means:
        print(f"    Rt={rt} {means[rt]:.3f}/{p1[rt]:.3f}={'Y' if means[rt]>=p1[rt] else 'N'}")
PY
done

BEST_CKPT=$(python3 - <<PY
import csv, sys
rows=list(csv.DictReader(open("${SCORE_CSV}")))
rows.sort(key=lambda r:(int(r["n_pass_main"]), float(r["mean_ratio_main"])), reverse=True)
b=rows[0]
print(f"Selected ep={b['climb_ep']} pass={b['n_pass_main']} ratio={b['mean_ratio_main']}", file=sys.stderr)
print(b["path"])
PY
)
echo "Best: ${BEST_CKPT}" | tee -a "${LOG}"
cp -f "${BEST_CKPT}" "models/${FREEZE_MODEL}"

SOURCE_MODEL="${FREEZE_MODEL}" MODEL_NAME="${FREEZE_MODEL}" \
  PHASE2_OUTPUT_OVERRIDE="${FREEZE_DIR}" \
  HOLDOUT_TRACE="${SHOW_TRACE}" TRAIN_EPISODES="${FREEZE_EPS}" \
  bash "${NS3_ROOT}/run_table_multitrace_phase2.sh" 2>&1 | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/merge_climb_freeze_flat.py" \
  --climb-dir "${CLIMB_DIR}/episode_flat" \
  --freeze-dir "${FREEZE_DIR}/episode_flat" \
  --output-dir "${MERGED_P2}" 2>&1 | tee -a "${LOG}"

python3 "${NS3_ROOT}/Online_Training_results/merge_v2_phase2_convergence.py" \
  --v2-dir "${V2_DIR}" --phase2-dir "${FREEZE_DIR}" --output-dir "${COMBINED_DIR}" \
  2>&1 | tee -a "${LOG}"

PHASE_BOUNDARY=$(python3 - <<PY
import csv
from pathlib import Path
p=Path("${COMBINED_DIR}/convergence_reward_iterations_clean.csv")
with p.open() as f:
    rows=[r for r in csv.DictReader(f) if r.get("epoch")=="1"]
print(rows[-1]["iteration"] if rows else 0)
PY
)

python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${COMBINED_DIR}" \
  --v2-dir "${V2_DIR}/episode_flat" --phase2-dir "${MERGED_P2}" \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase-boundary "${PHASE_BOUNDARY}" --reward-only 2>&1 | tee -a "${LOG}"

PLATEAU_START=$((PHASE1_EPS + CLIMB_EPS + 1))
PLATEAU_END=$((PHASE1_EPS + CLIMB_EPS + FREEZE_EPS))
set +e
python3 "${NS3_ROOT}/Online_Training_results/check_rt_reward_uplift.py" \
  --v2-dir "${V2_DIR}/episode_flat" --phase2-dir "${MERGED_P2}" \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase1-eps "${PHASE1_EPS}" \
  --plateau-start "${PLATEAU_START}" --plateau-end "${PLATEAU_END}" \
  --optimal-ratio 1.0 \
  --out-csv "${COMBINED_DIR}/rt_reward_uplift_check.csv" 2>&1 | tee -a "${LOG}"
CHECK_STATUS=$?
set -e

echo "=== Done $(date) status=${CHECK_STATUS} ===" | tee -a "${LOG}"
echo "Rt plot: ${COMBINED_DIR}/rt_group_episode_mean_convergence.png" | tee -a "${LOG}"
cat "${SCORE_CSV}" | tee -a "${LOG}"
exit "${CHECK_STATUS}"
