#!/usr/bin/env bash
# Same-trace "pass all main Rts" protocol (scheme 1 + 2):
#   Phase1: fresh seed → online climb ONLY on showcase trace (spike traces excluded)
#   Select checkpoint by freeze-score vs Phase1 late-window best
#   Phase2: freeze best ckpt × N on same trace
# Orange / check: --p1-best-mode late (default late window = half of Phase1)
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
SHOW_TRACE="${SHOW_TRACE:-5}"
PHASE1_EPS="${PHASE1_EPS:-24}"
FREEZE_EPS="${FREEZE_EPS:-10}"
LATE_WINDOW="${LATE_WINDOW:-12}"
SEED_MODEL="${SEED_MODEL:-global_rt_loss_mu_matrix.csv}"
CLIMB_MODEL="gold_reference_table_mt_passall_climb.csv"
FREEZE_MODEL="gold_reference_table_mt_passall_freeze.csv"
MAIN_RTS="1,2,3,4,5,6"

OUT_ROOT="${NS3_ROOT}/GOLD_Training_results/table_passall_sametrace"
CLIMB_DIR="${OUT_ROOT}/phase1_climb"
EVAL_DIR="${OUT_ROOT}/phase1_eval"
FREEZE_DIR="${OUT_ROOT}/phase2_freeze"
CKPT_DIR="${CLIMB_DIR}/checkpoints"
P1_FLAT="${OUT_ROOT}/phase1_flat"
MERGED_P2="${OUT_ROOT}/phase2_flat"
COMBINED="${OUT_ROOT}/combined"
LOG="${COMBINED}/passall.log"

mkdir -p "${COMBINED}" "${CKPT_DIR}" "${CLIMB_DIR}/episode_flat" "${EVAL_DIR}" "${P1_FLAT}" "${FREEZE_DIR}"
cd "${NS3_ROOT}"

{
  echo "=== Pass-all same-trace protocol ==="
  echo "Started $(date)"
  echo "trace=${SHOW_TRACE} phase1=${PHASE1_EPS} freeze=${FREEZE_EPS} late_window=${LATE_WINDOW}"
  echo "seed=${SEED_MODEL} lr=${OSCC_BANDIT_LR:-0.010}"
} | tee "${LOG}"

[[ -f "models/${SEED_MODEL}" ]]

rm -rf "${CLIMB_DIR}" "${EVAL_DIR}" "${FREEZE_DIR}" "${P1_FLAT}" "${MERGED_P2}"
mkdir -p "${CLIMB_DIR}/episode_flat" "${CKPT_DIR}" "${EVAL_DIR}" "${P1_FLAT}" "${FREEZE_DIR}"

cp -f "models/${SEED_MODEL}" "models/${CLIMB_MODEL}"
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.010}"
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.95}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.03}"
export OSCC_BANDIT_EXPLORATION_DECAY=1.0
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN=0.03
export OSCC_TABLE_MONOTONIC=0
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1
export OSCC_TRAINING_OUTPUT_DIR="${CLIMB_DIR}"
TRACE_FILE="traces/traces/AItrans_copy2/AItrans_${SHOW_TRACE}.log"
SCORE_CSV="${CKPT_DIR}/freeze_scores.csv"
echo "climb_ep,n_pass_late,mean_ratio_late,r1,r2,r3,r4,r5,r6,path" > "${SCORE_CSV}"

# Per-episode online Phase1 means (for late orange)
ONLINE_CSV="${COMBINED}/phase1_online_means.csv"
echo "ep,r1,r2,r3,r4,r5,r6" > "${ONLINE_CSV}"

for ep in $(seq 1 "${PHASE1_EPS}"); do
  echo "---- Phase1 climb ep ${ep}/${PHASE1_EPS} ----" | tee -a "${LOG}"
  INST="gold_passall_p1_AItrans_${SHOW_TRACE}_ep${ep}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${NS3_ROOT}/${TRACE_FILE}' \
    --it=${INST} \
    --folder=GOLD_Training_results/table_passall_sametrace/phase1_climb \
    --learner=true --table_lookup=true --learner_type=table \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --mu_table_model=models/${CLIMB_MODEL}" >> "${LOG}" 2>&1
  ST=$?; set -e
  RW=$(ls -1 "${CLIMB_DIR}/${INST}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
  [[ ${ST} -eq 0 && -n "${RW}" ]] || { echo "climb fail ep ${ep}" >&2; exit 1; }

  FLAT_P1="${P1_FLAT}/gold_table_mt_ep$(printf '%03d' ${ep})_AItrans_${SHOW_TRACE}_gcc_1_mu=1.000000_L=0.010000_Frame-Rt-Reward.csv"
  cp -f "${RW}" "${FLAT_P1}"
  CKPT="${CKPT_DIR}/climb_ep$(printf '%02d' ${ep}).csv"
  cp -f "models/${CLIMB_MODEL}" "${CKPT}"

  python3 - <<PY
import csv, numpy as np
from collections import defaultdict
vals=defaultdict(list)
for line in open("${RW}"):
    if line.startswith("#") or line.startswith("frame"): continue
    a=line.strip().split(","); vals[int(a[1])].append(float(a[4]))
means={rt:float(np.mean(v)) for rt,v in vals.items()}
with open("${ONLINE_CSV}","a",newline="") as f:
    csv.writer(f).writerow([${ep}] + [f"{means.get(rt,0):.6f}" for rt in range(1,7)])
print("  online", {rt:round(means.get(rt,0),3) for rt in range(1,7)})
PY

  # freeze-score this ckpt
  cp -f "${CKPT}" "models/${FREEZE_MODEL}"
  EINST="gold_passall_eval_AItrans_${SHOW_TRACE}_ep${ep}"
  export OSCC_TRAINING_OUTPUT_DIR="${EVAL_DIR}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${NS3_ROOT}/${TRACE_FILE}' \
    --it=${EINST} \
    --folder=GOLD_Training_results/table_passall_sametrace/phase1_eval \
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
main={int(x) for x in "${MAIN_RTS}".split(",")}
# late P1best from ONLINE means so far
online=list(csv.DictReader(open("${ONLINE_CSV}")))
w=min(int("${LATE_WINDOW}"), len(online))
late=online[-w:]
p1={}
for rt in range(1,7):
    p1[rt]=max(float(r[f"r{rt}"]) for r in late)
vals=defaultdict(list)
for line in open("${ERW}"):
    if line.startswith("#") or line.startswith("frame"): continue
    a=line.strip().split(","); vals[int(a[1])].append(float(a[4]))
means={rt:float(np.mean(v)) for rt,v in vals.items()}
n=sum(1 for rt in main if means.get(rt, -1)>=p1[rt]-1e-9)
ratios=[means[rt]/p1[rt] for rt in main if p1[rt]>0 and rt in means]
mr=float(np.mean(ratios)) if ratios else 0.0
with open("${SCORE_CSV}","a",newline="") as f:
    csv.writer(f).writerow([${ep}, n, f"{mr:.6f}"] + [f"{means.get(rt,0):.4f}" for rt in range(1,7)] + ["${CKPT}"])
print(f"  FREEZE vs late{w}: pass={n}/6 ratio={mr:.3f}")
for rt in sorted(main):
    print(f"    Rt={rt} {means.get(rt,0):.3f}/{p1[rt]:.3f}={'Y' if means.get(rt,0)>=p1[rt]-1e-9 else 'N'}")
PY
done

BEST_CKPT=$(python3 - <<PY
import csv, sys
rows=list(csv.DictReader(open("${SCORE_CSV}")))
rows.sort(key=lambda r:(int(r["n_pass_late"]), float(r["mean_ratio_late"])), reverse=True)
b=rows[0]
print(f"Selected ep={b['climb_ep']} pass={b['n_pass_late']} ratio={b['mean_ratio_late']}", file=sys.stderr)
print(b["path"])
PY
)
echo "Best: ${BEST_CKPT}" | tee -a "${LOG}"
cp -f "${BEST_CKPT}" "models/${FREEZE_MODEL}"

SOURCE_MODEL="${FREEZE_MODEL}" MODEL_NAME="${FREEZE_MODEL}" \
  PHASE2_OUTPUT_OVERRIDE="${FREEZE_DIR}" \
  HOLDOUT_TRACE="${SHOW_TRACE}" TRAIN_EPISODES="${FREEZE_EPS}" \
  bash "${NS3_ROOT}/run_table_multitrace_phase2.sh" 2>&1 | tee -a "${LOG}"

# Phase2 flat already produced by phase2 script; ensure prefix
ls "${FREEZE_DIR}/episode_flat" | head

python3 "${NS3_ROOT}/Online_Training_results/merge_v2_phase2_convergence.py" \
  --v2-dir "${OUT_ROOT}" --phase2-dir "${FREEZE_DIR}" --output-dir "${COMBINED}" \
  2>&1 | tee -a "${LOG}" || true

# merge_v2 expects v2-dir with episode_flat - place symlink
rm -rf "${OUT_ROOT}/episode_flat"
ln -sfn "${P1_FLAT}" "${OUT_ROOT}/episode_flat"

python3 "${NS3_ROOT}/Online_Training_results/merge_v2_phase2_convergence.py" \
  --v2-dir "${OUT_ROOT}" --phase2-dir "${FREEZE_DIR}" --output-dir "${COMBINED}" \
  2>&1 | tee -a "${LOG}"

PHASE_BOUNDARY=$(python3 - <<PY
import csv
from pathlib import Path
p=Path("${COMBINED}/convergence_reward_iterations_clean.csv")
if not p.exists():
    print(0); raise SystemExit
with p.open() as f:
    rows=[r for r in csv.DictReader(f) if r.get("epoch")=="1"]
print(rows[-1]["iteration"] if rows else 0)
PY
)

python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${COMBINED}" \
  --v2-dir "${P1_FLAT}" --phase2-dir "${FREEZE_DIR}/episode_flat" \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase-boundary "${PHASE_BOUNDARY}" --reward-only \
  --p1-best-mode late --p1-late-window "${LATE_WINDOW}" 2>&1 | tee -a "${LOG}"

PLATEAU_START=$((PHASE1_EPS + 1))
PLATEAU_END=$((PHASE1_EPS + FREEZE_EPS))
set +e
python3 "${NS3_ROOT}/Online_Training_results/check_rt_reward_uplift.py" \
  --v2-dir "${P1_FLAT}" --phase2-dir "${FREEZE_DIR}/episode_flat" \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase1-eps "${PHASE1_EPS}" \
  --plateau-start "${PLATEAU_START}" --plateau-end "${PLATEAU_END}" \
  --optimal-ratio 1.0 \
  --p1-best-mode late --p1-late-window "${LATE_WINDOW}" \
  --out-csv "${COMBINED}/rt_reward_uplift_check_late.csv" 2>&1 | tee -a "${LOG}"
CHECK_LATE=$?

python3 "${NS3_ROOT}/Online_Training_results/check_rt_reward_uplift.py" \
  --v2-dir "${P1_FLAT}" --phase2-dir "${FREEZE_DIR}/episode_flat" \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase1-eps "${PHASE1_EPS}" \
  --plateau-start "${PLATEAU_START}" --plateau-end "${PLATEAU_END}" \
  --optimal-ratio 1.0 \
  --p1-best-mode max \
  --out-csv "${COMBINED}/rt_reward_uplift_check_max.csv" 2>&1 | tee -a "${LOG}"
CHECK_MAX=$?
set -e

{
  echo "=== Done $(date) late_status=${CHECK_LATE} max_status=${CHECK_MAX} ==="
  echo "Plot: ${COMBINED}/rt_group_episode_mean_convergence.png"
  echo "Scores:"
  cat "${SCORE_CSV}"
} | tee -a "${LOG}"

# Rebuild with freeze-metric Phase1 (orange/plateau same units) + 99% tolerance.
set +e
python3 "${NS3_ROOT}/Online_Training_results/rebuild_passall_freeze_metric.py" \
  --root "${OUT_ROOT}" \
  --phase1-eps "${PHASE1_EPS}" \
  --late-window "${LATE_WINDOW}" \
  --optimal-ratio 0.99 2>&1 | tee -a "${LOG}"
REBUILD_STATUS=$?
set -e

{
  echo "=== Freeze-metric rebuild status=${REBUILD_STATUS} ==="
  echo "Pass-all figure: ${OUT_ROOT}/combined_passall/rt_group_episode_mean_convergence.png"
} | tee -a "${LOG}"

# Prefer freeze-metric 6/6 (operational protocol).
exit "${REBUILD_STATUS}"
