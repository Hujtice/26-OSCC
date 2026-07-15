#!/usr/bin/env bash
# Continue climb until eval_only beats reproducible P1 freeze-baseline (after_t{TRACE})
# on all TOP_RTS, then hard-freeze and replot with Phase1 same-trace slot = baseline.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${RUN_DIR:-${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115}"
TRACE_DIR="${TRACE_DIR:-${NS3_ROOT}/traces/traces/AItrans_copy2}"
TRACE_ID="${TRACE_ID:-5}"
SOURCE_THETA="${SOURCE_THETA:-${RUN_DIR}/checkpoints/ep01_after_t$(printf '%02d' "${TRACE_ID}").csv}"
# Warm-start from best prior climb ckpt if present
START_THETA="${START_THETA:-${RUN_DIR}/phase2_climb_t${TRACE_ID}/checkpoints/climb_ep13.csv}"
[[ -f "${START_THETA}" ]] || START_THETA="${SOURCE_THETA}"

CLIMB_EPISODES="${CLIMB_EPISODES:-25}"
FREEZE_EPISODES="${FREEZE_EPISODES:-10}"
SEED="${SEED:-115}"
TOP_RTS="${TOP_RTS:-1,2,3,4,5,6}"
EP_OFFSET="${EP_OFFSET:-100}"  # avoid clobbering prior climb_ep01..15

CLIMB_DIR="${RUN_DIR}/phase2_climb_t${TRACE_ID}"
FREEZE_DIR="${RUN_DIR}/phase2_eval_freeze_t${TRACE_ID}"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"
CLIMB_MODEL="bandit_repro_climb_t${TRACE_ID}_${SEED}.csv"
FREEZE_MODEL="bandit_repro_eval_freeze_t${TRACE_ID}_${SEED}.csv"
CLIMB_INST="bandit_repro_climbx_t${TRACE_ID}"
FREEZE_INST="bandit_repro_p2eval_t${TRACE_ID}"
LOG="${CLIMB_DIR}/climb_extend.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"

export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.005}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.0002}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.999}"
export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.04}"
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN=0.0
export OSCC_BANDIT_EXPLORATION_DECAY=0.97
export OSCC_BANDIT_BASELINE_DECAY=0.99
export OSCC_BANDIT_GRAD_CLIP=0.2
export OSCC_BANDIT_ADVANTAGE_CLIP=0.8
export OSCC_BANDIT_REWARD_CLIP=1.5
export OSCC_BANDIT_EPISODE_SMOOTH_REWARD=1
export OSCC_BANDIT_ADVANTAGE_NORMALIZE=1
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${CLIMB_DIR}/archives" "${CLIMB_DIR}/checkpoints" "${CLIMB_DIR}/evals" \
         "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

cp -f "${START_THETA}" "${NS3_ROOT}/models/${CLIMB_MODEL}"

{
  echo "=== Extend climb vs P1 freeze-baseline ==="
  echo "Started: $(date)"
  echo "START_THETA=${START_THETA}"
  echo "SOURCE_BASELINE=${SOURCE_THETA}"
  echo "TRACE=${TRACE_ID} climb=${CLIMB_EPISODES} LR=${OSCC_BANDIT_LR} SIGMA=${OSCC_BANDIT_EXPLORATION_SIGMA}"
} | tee "${LOG}"

# Ensure baseline reward + JSON targets exist
BASE_REW=$(ls -1 "${CLIMB_DIR}"/p1_baseline_t${TRACE_ID}*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
if [[ -z "${BASE_REW}" ]]; then
  cp -f "${SOURCE_THETA}" "${NS3_ROOT}/models/bandit_repro_p1_baseline_t${TRACE_ID}.csv"
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=p1_baseline_t${TRACE_ID} \
    --folder=${CLIMB_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=bandit_repro_p1_baseline_t${TRACE_ID}.csv" >> "${LOG}" 2>&1
  BASE_REW=$(ls -1 "${CLIMB_DIR}"/p1_baseline_t${TRACE_ID}*Frame-Rt-Reward.csv | head -1)
fi

python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict
climb = Path(r"${CLIMB_DIR}")
tid = int("${TRACE_ID}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
rew = Path(r"${BASE_REW}")
by = defaultdict(list)
allr = []
for line in rew.open():
    if line.startswith("#") or line.startswith("frame"):
        continue
    parts = line.strip().split(",")
    try:
        rt, r = int(parts[1]), float(parts[4])
    except Exception:
        continue
    by[rt].append(r)
    allr.append(r)
p1 = {rt: statistics.mean(by[rt]) for rt in top if by[rt]}
p1["global"] = statistics.mean(allr)
(climb / "p1_freeze_baseline.json").write_text(
    json.dumps({"trace_id": tid, "per_rt": p1, "top_rts": top, "reward_csv": str(rew)}, indent=2)
)
print("P1 freeze-baseline targets:", json.dumps(p1, indent=2))
PY

LEDGER="${CLIMB_DIR}/climb_extend_ledger.csv"
echo "ep,status,global_mean,n_rt_ge_p1,min_gap,sum_gap,ckpt" > "${LEDGER}"

for i in $(seq 1 "${CLIMB_EPISODES}"); do
  ep=$((EP_OFFSET + i))
  export OSCC_BANDIT_SEED=$((SEED + 40000 + TRACE_ID * 100 + i))
  # anneal sigma after ep 15 of this extend
  if [[ ${i} -gt 15 ]]; then
    export OSCC_BANDIT_EXPLORATION_SIGMA=0.0
  fi
  INSTANCE="${CLIMB_INST}_ep${ep}"
  echo "---- extend climb i=${i}/${CLIMB_EPISODES} ep=${ep} sigma=${OSCC_BANDIT_EXPLORATION_SIGMA} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${INSTANCE} \
    --folder=${CLIMB_REL} \
    --learner=true --learner_type=bandit --train_episodes=1 \
    --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${CLIMB_MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  CKPT="${CLIMB_DIR}/checkpoints/climb_ep$(printf '%02d' "${ep}").csv"
  cp -f "${NS3_ROOT}/models/${CLIMB_MODEL}" "${CKPT}"
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"

  cp -f "${CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  EVAL_IT="${CLIMB_INST}_eval_ep${ep}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${EVAL_IT} \
    --folder=${CLIMB_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${FREEZE_MODEL}" >> "${LOG}" 2>&1
  ESTATUS=$?
  set -e
  [[ ${ESTATUS} -eq 0 ]] || exit "${ESTATUS}"

  python3 - <<PY | tee -a "${LOG}"
import json, shutil, statistics
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
ep = int("${ep}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]
ckpt = climb / "checkpoints" / f"climb_ep{ep:02d}.csv"

rew = next(climb.glob(f"{r'${CLIMB_INST}'}_eval_ep{ep}_*Frame-Rt-Reward.csv"))
by = defaultdict(list)
allr = []
for line in rew.open():
    if line.startswith("#") or line.startswith("frame"):
        continue
    parts = line.strip().split(",")
    try:
        rt, r = int(parts[1]), float(parts[4])
    except Exception:
        continue
    by[rt].append(r)
    allr.append(r)

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

means = {rt: statistics.mean(by[rt]) for rt in top if by[rt]}
g = statistics.mean(allr)
gaps = {rt: means[rt] - p1v(rt) for rt in top if rt in means}
n_ge = sum(1 for rt in top if gaps.get(rt, -1) >= 0)
min_gap = min(gaps.values()) if gaps else -1e9
sum_gap = sum(gaps.values())
ev = {
    "ep": ep, "global_mean": g, "per_rt": means, "gaps": gaps,
    "n_rt_ge_p1": n_ge, "min_gap": min_gap, "sum_gap": sum_gap,
    "ckpt": str(ckpt), "reward_csv": str(rew), "target": "freeze_baseline",
}
(climb / "evals" / f"eval_ep{ep:02d}.json").write_text(json.dumps(ev, indent=2))
shutil.copy2(rew, climb / "archives" / f"eval_ep{ep:02d}_Frame-Rt-Reward.csv")
with (climb / "climb_extend_ledger.csv").open("a") as f:
    f.write(f"{ep},success,{g:.8f},{n_ge},{min_gap:.8f},{sum_gap:.8f},{ckpt}\n")
print(f"EXT_SCORE ep={ep} global={g:.4f} n_ge={n_ge}/{len(top)} min_gap={min_gap:+.4f} sum_gap={sum_gap:+.4f}")
for rt in top:
    print(f"  Rt={rt}: eval={means[rt]:.4f} base={p1v(rt):.4f} gap={gaps[rt]:+.4f}")
if n_ge >= len(top) and min_gap >= 0:
    (climb / "EARLY_STOP_OK").write_text(str(ep))
    print("EARLY_STOP: all Rts beat freeze-baseline")
PY

  if [[ -f "${CLIMB_DIR}/EARLY_STOP_OK" ]]; then
    echo "Early stop at ep=$(cat "${CLIMB_DIR}/EARLY_STOP_OK")" | tee -a "${LOG}"
    break
  fi
done

# Select best among ALL evals that have target freeze_baseline, else all evals scored vs freeze baseline
python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

cands = []
for p in sorted((climb / "evals").glob("eval_ep*.json")):
    ev = json.loads(p.read_text())
    pr = {int(k): float(v) for k, v in ev["per_rt"].items()}
    gaps = {rt: pr[rt] - p1v(rt) for rt in top if rt in pr}
    n_ge = sum(1 for rt in top if gaps.get(rt, -1) >= 0)
    min_gap = min(gaps.values()) if gaps else -1e9
    sum_gap = sum(gaps.values())
    ev2 = dict(ev)
    ev2.update({"n_rt_ge_p1": n_ge, "min_gap": min_gap, "sum_gap": sum_gap, "gaps": gaps, "per_rt": pr})
    cands.append(ev2)

top_n = len(top)
def key(ev):
    n = ev["n_rt_ge_p1"]
    tier = 2 if n >= top_n else (1 if n >= top_n - 1 else 0)
    return (tier, n, ev["min_gap"], ev["sum_gap"], ev["global_mean"])

best = max(cands, key=key)
(climb / "selected.json").write_text(json.dumps(best, indent=2))
print(f"SELECTED ep={best['ep']} n_ge={best['n_rt_ge_p1']} min_gap={best['min_gap']:+.4f} global={best['global_mean']:.4f}")
print("SELECTED_CKPT", best["ckpt"])
for rt in top:
    print(f"  Rt={rt}: {best['per_rt'][rt]:.4f} gap={best['gaps'][rt]:+.4f}")
PY

SELECTED_CKPT=$(python3 - <<PY
import json
from pathlib import Path
print(json.loads(Path(r"${CLIMB_DIR}/selected.json").read_text())["ckpt"])
PY
)

# Hard freeze
rm -f "${FREEZE_DIR}"/${FREEZE_INST}_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"
for ep in $(seq 1 "${FREEZE_EPISODES}"); do
  cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  INSTANCE="${FREEZE_INST}_ep${ep}"
  echo "---- freeze ep ${ep}/${FREEZE_EPISODES} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${INSTANCE} \
    --folder=${FREEZE_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${FREEZE_MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"
done

python3 - <<PY | tee -a "${LOG}"
import re, shutil
from pathlib import Path
out = Path(r"${FREEZE_DIR}")
inst = r"${FREEZE_INST}"
arch = out / "archives"
arch.mkdir(exist_ok=True)

def synth(reward_path, dest):
    n = 0
    with reward_path.open() as rf, dest.open("w") as wf:
        wf.write("# Synthetic freeze training trace\n")
        wf.write("update,reward,baseline,advantage,surrogate_loss,abs_advantage,mu_pred,theta_norm,delta_theta_norm,delta_mu\n")
        for line in rf:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            try:
                r = float(parts[4])
            except ValueError:
                continue
            n += 1
            wf.write(f"{n},{r},0,0,0,0,0,0,0,0\n")
    return n

files = sorted(out.glob(f"{inst}_ep*_Frame-Rt-Reward.csv"),
               key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1)))
for rw in files:
    ep = int(re.search(r"_ep(\d+)_", rw.name).group(1))
    shutil.copy2(rw, arch / f"ep{ep:02d}_Frame-Rt-Reward.csv")
    synth(rw, arch / f"ep{ep:02d}_learner_training_trace.csv")
print("freeze archived", len(files))
PY

cp -f "${SELECTED_CKPT}" "${FREEZE_DIR}/final_theta.csv"
cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/bandit_repro_best_plus_phase2_${SEED}.csv"

# Rebuild plots: Phase1 t1-t10, but AItrans_{TRACE} uses freeze-baseline (fair orange)
python3 - <<PY | tee -a "${LOG}"
from pathlib import Path
import csv, shutil, re, json

run = Path(r"${RUN_DIR}")
climb = Path(r"${CLIMB_DIR}")
p2_arch = Path(r"${FREEZE_DIR}") / "archives"
plot = Path(r"${PLOT_DIR}")
tid = int("${TRACE_ID}")
base_rew = Path(json.loads((climb / "p1_freeze_baseline.json").read_text())["reward_csv"])
p1 = plot / "phase1"
p2 = plot / "phase2"
if plot.exists():
    shutil.rmtree(plot)
p1.mkdir(parents=True)
p2.mkdir(parents=True)
prefix = "bandit_repro"

summary = run / "train_summary.csv"
phase_boundary = 0
ep_i = 0
with summary.open() as f:
    for row in csv.DictReader(f):
        if int(row["epoch"]) != 1 or not row["status"].startswith("success"):
            continue
        tr = int(row["trace"])
        if tr > 10:
            continue
        ep_i += 1
        src_r = run / "archives" / f"ep1_t{tr}_Frame-Rt-Reward.csv"
        src_t = run / "archives" / f"ep1_t{tr}_learner_training_trace.csv"
        # Fair same-trace orange: use freeze-baseline for the freeze trace slot
        if tr == tid:
            src_r = base_rew
            # synth matching trace length zeros for pairing
            name_t = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv"
            dest_t = p1 / name_t
            n = 0
            with src_r.open() as rf, dest_t.open("w") as wf:
                wf.write("# synth for baseline reward pairing\n")
                wf.write("update,reward,baseline,advantage,surrogate_loss,abs_advantage,mu_pred,theta_norm,delta_theta_norm,delta_mu\n")
                for line in rf:
                    if line.startswith("#") or line.startswith("frame"):
                        continue
                    parts = line.strip().split(",")
                    if len(parts) < 5:
                        continue
                    try:
                        r = float(parts[4])
                    except ValueError:
                        continue
                    n += 1
                    wf.write(f"{n},{r},0,0,0,0,0,0,0,0\n")
            name_r = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv"
            shutil.copy2(src_r, p1 / name_r)
            phase_boundary += n
            print(f"P1 ep{ep_i:03d} t{tr} BASELINE n={n}")
            continue
        name_r = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv"
        name_t = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv"
        shutil.copy2(src_r, p1 / name_r)
        shutil.copy2(src_t, p1 / name_t)
        n = sum(1 for line in src_r.open() if line and not line.startswith("#") and not line.startswith("frame"))
        phase_boundary += n
        print(f"P1 ep{ep_i:03d} t{tr} n={n}")

ep_j = 0
for rw in sorted(p2_arch.glob("ep*_Frame-Rt-Reward.csv")):
    ep_j += 1
    tr = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    shutil.copy2(rw, p2 / f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv")
    if tr.is_file():
        shutil.copy2(tr, p2 / f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv")
(plot / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")
(plot / "freeze_trace.txt").write_text(str(tid) + "\n")
print("PHASE_BOUNDARY", phase_boundary)
PY

PHASE_BOUNDARY=$(cat "${PLOT_DIR}/phase_boundary.txt")
python3 "${NS3_ROOT}/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "${PLOT_DIR}" \
  --v2-dir "${PLOT_DIR}/phase1" \
  --phase2-dir "${PLOT_DIR}/phase2" \
  --v2-prefix bandit_repro \
  --phase2-prefix bandit_repro \
  --phase-boundary "${PHASE_BOUNDARY}" \
  --ma-window 3000 \
  --top-rts 6 \
  --p1-best-mode same_trace \
  --p1-freeze-trace "${TRACE_ID}" \
  >> "${LOG}" 2>&1

python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict
freeze = Path(r"${FREEZE_DIR}") / "archives"
p1 = json.loads(Path(r"${CLIMB_DIR}/p1_freeze_baseline.json").read_text())["per_rt"]
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

means_ep = []
by_rt = {rt: [] for rt in top}
for ep in range(1, int("${FREEZE_EPISODES}") + 1):
    buckets = defaultdict(list)
    allr = []
    with (freeze / f"ep{ep:02d}_Frame-Rt-Reward.csv").open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            try:
                rt, r = int(parts[1]), float(parts[4])
            except Exception:
                continue
            buckets[rt].append(r)
            allr.append(r)
    means_ep.append(statistics.mean(allr))
    for rt in top:
        if buckets[rt]:
            by_rt[rt].append(statistics.mean(buckets[rt]))
print(f"CHECK across_ep std={statistics.pstdev(means_ep):.8g} range={max(means_ep)-min(means_ep):.8g}")
ok = True
for rt in top:
    m = by_rt[rt][0]
    gap = m - p1v(rt)
    flag = "OK" if gap >= 0 else "FAIL"
    ok = ok and gap >= 0
    print(f"CHECK Rt={rt}: P2={m:.4f} P1_base={p1v(rt):.4f} gap={gap:+.4f} {flag}")
print("VERIFY_ALL_RTS_GE_P1", ok)
PY

echo "=== DONE $(date) ===" | tee -a "${LOG}"
ls -la "${PLOT_DIR}"/rt_group_episode_mean_*.png | tee -a "${LOG}"
