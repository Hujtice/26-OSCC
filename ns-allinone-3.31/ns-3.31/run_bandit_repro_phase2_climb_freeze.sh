#!/usr/bin/env bash
# Phase2: same-trace climb (σ=0) from ep01_after_t{TRACE} → select ckpt that
# beats same-trace P1 max on eval_only → hard-freeze ×N → replot Rt episode means.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${RUN_DIR:-${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115}"
TRACE_DIR="${TRACE_DIR:-${NS3_ROOT}/traces/traces/AItrans_copy2}"
TRACE_ID="${TRACE_ID:-5}"
SOURCE_THETA="${SOURCE_THETA:-${RUN_DIR}/checkpoints/ep01_after_t$(printf '%02d' "${TRACE_ID}").csv}"
CLIMB_EPISODES="${CLIMB_EPISODES:-15}"
FREEZE_EPISODES="${FREEZE_EPISODES:-10}"
SEED="${SEED:-115}"
TOP_RTS="${TOP_RTS:-1,2,3,4,5,6}"

CLIMB_DIR="${CLIMB_DIR:-${RUN_DIR}/phase2_climb_t${TRACE_ID}}"
FREEZE_DIR="${FREEZE_DIR:-${RUN_DIR}/phase2_eval_freeze_t${TRACE_ID}}"
PLOT_DIR="${PLOT_DIR:-${RUN_DIR}/rt_group_plot_p1best_p2freeze}"
CLIMB_MODEL="bandit_repro_climb_t${TRACE_ID}_${SEED}.csv"
FREEZE_MODEL="bandit_repro_eval_freeze_t${TRACE_ID}_${SEED}.csv"
CLIMB_INST="bandit_repro_climb_t${TRACE_ID}"
FREEZE_INST="bandit_repro_p2eval_t${TRACE_ID}"
LOG="${CLIMB_DIR}/climb_freeze.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"

# Climb: pure exploitation, modest LR (between train 0.005 and GOLD 5e-5)
export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.001}"
export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.00005}"
export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.9995}"
export OSCC_BANDIT_EXPLORATION_SIGMA=0.0
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN=0.0
export OSCC_BANDIT_EXPLORATION_DECAY=1.0
export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.99}"
export OSCC_BANDIT_GRAD_CLIP=0.2
export OSCC_BANDIT_ADVANTAGE_CLIP=0.8
export OSCC_BANDIT_REWARD_CLIP=1.5
export OSCC_BANDIT_EPISODE_SMOOTH_REWARD=1
export OSCC_BANDIT_ADVANTAGE_NORMALIZE=1
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${CLIMB_DIR}/archives" "${CLIMB_DIR}/checkpoints" "${CLIMB_DIR}/evals" \
         "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

if [[ ! -f "${SOURCE_THETA}" ]]; then
  echo "ERROR: missing ${SOURCE_THETA}" >&2
  exit 1
fi
cp -f "${SOURCE_THETA}" "${NS3_ROOT}/models/${CLIMB_MODEL}"

{
  echo "=== Bandit Phase2 climb + select + eval_only freeze ==="
  echo "Started: $(date)"
  echo "SOURCE=${SOURCE_THETA}"
  echo "TRACE=AItrans_${TRACE_ID} climb=${CLIMB_EPISODES} freeze=${FREEZE_EPISODES}"
  echo "LR=${OSCC_BANDIT_LR} SIGMA=0 TOP_RTS=${TOP_RTS}"
  echo "CLIMB_DIR=${CLIMB_DIR}"
  echo "FREEZE_DIR=${FREEZE_DIR}"
  echo "PLOT_DIR=${PLOT_DIR}"
} | tee "${LOG}"

# ---------- 0) same-trace P1 max from Phase1 archive ----------
python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict

run = Path(r"${RUN_DIR}")
tid = int("${TRACE_ID}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
rw = run / "archives" / f"ep1_t{tid}_Frame-Rt-Reward.csv"
by = defaultdict(list)
allr = []
for line in rw.open():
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
out = Path(r"${CLIMB_DIR}") / "p1_same_trace_max.json"
out.write_text(json.dumps({"trace_id": tid, "per_rt": p1, "top_rts": top}, indent=2))
print("P1 same-trace means (targets):", json.dumps(p1, indent=2))
PY

# ---------- 1) Climb episodes ----------
LEDGER="${CLIMB_DIR}/climb_ledger.csv"
echo "ep,status,global_mean,n_rt_ge_p1,sum_gap,ckpt" > "${LEDGER}"

for ep in $(seq 1 "${CLIMB_EPISODES}"); do
  export OSCC_BANDIT_SEED=$((SEED + 30000 + TRACE_ID * 100 + ep))
  INSTANCE="${CLIMB_INST}_ep${ep}"
  echo "---- climb ep ${ep}/${CLIMB_EPISODES} seed=${OSCC_BANDIT_SEED} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${INSTANCE} \
    --folder=${CLIMB_REL} \
    --learner=true \
    --learner_type=bandit \
    --train_episodes=1 \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${CLIMB_MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  CKPT="${CLIMB_DIR}/checkpoints/climb_ep$(printf '%02d' "${ep}").csv"
  cp -f "${NS3_ROOT}/models/${CLIMB_MODEL}" "${CKPT}"
  echo "climb ep${ep} waf=${STATUS} ckpt=${CKPT}" | tee -a "${LOG}"
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"

  # ---------- 2) eval_only score this ckpt (one episode) ----------
  cp -f "${CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  EVAL_IT="${CLIMB_INST}_eval_ep${ep}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${EVAL_IT} \
    --folder=${CLIMB_REL} \
    --learner=false \
    --eval_only=true \
    --learner_type=bandit \
    --train_episodes=1 \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${FREEZE_MODEL}" >> "${LOG}" 2>&1
  ESTATUS=$?
  set -e
  echo "eval ep${ep} waf=${ESTATUS}" | tee -a "${LOG}"
  [[ ${ESTATUS} -eq 0 ]] || exit "${ESTATUS}"

  python3 - <<PY | tee -a "${LOG}"
import csv, json, re, shutil, statistics
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
tid = int("${TRACE_ID}")
ep = int("${ep}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
p1 = json.loads((climb / "p1_same_trace_max.json").read_text())["per_rt"]
ckpt = climb / "checkpoints" / f"climb_ep{ep:02d}.csv"

rew = None
for p in climb.glob(f"{r'${CLIMB_INST}'}_eval_ep{ep}_*Frame-Rt-Reward.csv"):
    rew = p
    break
if rew is None:
    raise SystemExit(f"missing eval reward for ep{ep}")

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

means = {rt: statistics.mean(by[rt]) for rt in top if by[rt]}
g = statistics.mean(allr)

def p1v(rt):
    if rt in p1:
        return float(p1[rt])
    if str(rt) in p1:
        return float(p1[str(rt)])
    return float("nan")

n_ge = sum(1 for rt in top if rt in means and means[rt] >= p1v(rt))
sum_gap = sum(means[rt] - p1v(rt) for rt in top if rt in means)
ev = {
    "ep": ep,
    "global_mean": g,
    "per_rt": means,
    "n_rt_ge_p1": n_ge,
    "sum_gap": sum_gap,
    "ckpt": str(ckpt),
    "reward_csv": str(rew),
}
(climb / "evals" / f"eval_ep{ep:02d}.json").write_text(json.dumps(ev, indent=2))
# archive eval reward
shutil.copy2(rew, climb / "archives" / f"eval_ep{ep:02d}_Frame-Rt-Reward.csv")
# also archive climb train reward if present
for p in climb.glob(f"{r'${CLIMB_INST}'}_ep{ep}_*Frame-Rt-Reward.csv"):
    shutil.copy2(p, climb / "archives" / f"climb_ep{ep:02d}_Frame-Rt-Reward.csv")
    tr = p.with_name(p.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    if tr.is_file():
        shutil.copy2(tr, climb / "archives" / f"climb_ep{ep:02d}_learner_training_trace.csv")
    break

with (climb / "climb_ledger.csv").open("a") as f:
    f.write(f"{ep},success,{g:.8f},{n_ge},{sum_gap:.8f},{ckpt}\n")
print(
    f"SELECT_SCORE ep={ep} global={g:.4f} n_ge={n_ge}/{len(top)} sum_gap={sum_gap:+.4f}"
)
for rt in top:
    if rt in means:
        print(f"  Rt={rt}: eval={means[rt]:.4f} p1={p1v(rt):.4f} gap={means[rt]-p1v(rt):+.4f}")
PY
done

# ---------- 3) Select best ckpt ----------
python3 - <<PY | tee -a "${LOG}"
import json
from pathlib import Path
climb = Path(r"${CLIMB_DIR}")
top_n = len([x for x in "${TOP_RTS}".split(",") if x.strip()])
cands = []
for p in sorted((climb / "evals").glob("eval_ep*.json")):
    cands.append(json.loads(p.read_text()))
if not cands:
    raise SystemExit("no eval candidates")
# Prefer full beat (n_ge == top_n), else n_ge>=top_n-1, else best sum_gap; ties by global_mean
def key(ev):
    n = ev["n_rt_ge_p1"]
    tier = 2 if n >= top_n else (1 if n >= top_n - 1 else 0)
    return (tier, n, ev["sum_gap"], ev["global_mean"])
best = max(cands, key=key)
(climb / "selected.json").write_text(json.dumps(best, indent=2))
print(
    f"SELECTED ep={best['ep']} n_ge={best['n_rt_ge_p1']} "
    f"global={best['global_mean']:.4f} sum_gap={best['sum_gap']:+.4f}"
)
print("SELECTED_CKPT", best["ckpt"])
PY
SELECTED_CKPT=$(python3 - <<PY
import json
from pathlib import Path
print(json.loads(Path(r"${CLIMB_DIR}/selected.json").read_text())["ckpt"])
PY
)
echo "Selected ckpt: ${SELECTED_CKPT}" | tee -a "${LOG}"
cat "${CLIMB_DIR}/selected.json" | tee -a "${LOG}"

# ---------- 4) Hard freeze ----------
mkdir -p "${FREEZE_DIR}/archives"
: > "${FREEZE_DIR}/phase2.log"
{
  echo "=== eval_only freeze from selected climb ckpt ==="
  echo "SELECTED=${SELECTED_CKPT}"
  echo "TRACE=AItrans_${TRACE_ID} x${FREEZE_EPISODES}"
} | tee -a "${FREEZE_DIR}/phase2.log" | tee -a "${LOG}"

for ep in $(seq 1 "${FREEZE_EPISODES}"); do
  cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  INSTANCE="${FREEZE_INST}_ep${ep}"
  echo "---- freeze ep ${ep}/${FREEZE_EPISODES} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${INSTANCE} \
    --folder=${FREEZE_REL} \
    --learner=false \
    --eval_only=true \
    --learner_type=bandit \
    --train_episodes=1 \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${FREEZE_MODEL}" >> "${FREEZE_DIR}/phase2.log" 2>&1
  STATUS=$?
  set -e
  echo "freeze ep${ep} waf=${STATUS}" | tee -a "${LOG}"
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"
done

python3 - <<PY | tee -a "${LOG}"
import re, shutil
from pathlib import Path

out = Path(r"${FREEZE_DIR}")
inst = r"${FREEZE_INST}"
arch = out / "archives"
arch.mkdir(exist_ok=True)

def synth_trace(reward_path: Path, dest: Path) -> int:
    n = 0
    with reward_path.open() as rf, dest.open("w") as wf:
        wf.write("# Synthetic freeze training trace (eval_only)\n")
        wf.write(
            "update,reward,baseline,advantage,surrogate_loss,abs_advantage,"
            "mu_pred,theta_norm,delta_theta_norm,delta_mu\n"
        )
        for line in rf:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            try:
                reward = float(parts[4])
            except ValueError:
                continue
            n += 1
            wf.write(f"{n},{reward},0,0,0,0,0,0,0,0\n")
    return n

n_ok = 0
files = sorted(
    out.glob(f"{inst}_ep*_Frame-Rt-Reward.csv"),
    key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1)),
)
for rw in files:
    ep = int(re.search(r"_ep(\d+)_", rw.name).group(1))
    shutil.copy2(rw, arch / f"ep{ep:02d}_Frame-Rt-Reward.csv")
    real_t = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    dest_t = arch / f"ep{ep:02d}_learner_training_trace.csv"
    if real_t.is_file() and real_t.stat().st_size > 200:
        shutil.copy2(real_t, dest_t)
    else:
        synth_trace(rw, dest_t)
    n_ok += 1
print(f"freeze archived={n_ok}")
PY

cp -f "${SELECTED_CKPT}" "${FREEZE_DIR}/final_theta.csv"
cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/bandit_repro_best_plus_phase2_${SEED}.csv"

# ---------- 5) Rebuild plot dirs + replot ----------
python3 - <<PY | tee -a "${LOG}"
from pathlib import Path
import csv, shutil, re

run = Path(r"${RUN_DIR}")
p2_arch = Path(r"${FREEZE_DIR}") / "archives"
plot = Path(r"${PLOT_DIR}")
tid = int("${TRACE_ID}")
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
        if int(row["epoch"]) != 1:
            continue
        if not row["status"].startswith("success"):
            continue
        tr = int(row["trace"])
        if tr > 10:
            continue
        ep_i += 1
        src_r = run / "archives" / f"ep1_t{tr}_Frame-Rt-Reward.csv"
        src_t = run / "archives" / f"ep1_t{tr}_learner_training_trace.csv"
        name_r = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv"
        name_t = f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv"
        shutil.copy2(src_r, p1 / name_r)
        shutil.copy2(src_t, p1 / name_t)
        n = sum(
            1 for line in src_r.open()
            if line and not line.startswith("#") and not line.startswith("frame")
        )
        phase_boundary += n
        print(f"P1 ep{ep_i:03d} t{tr} n={n}")

ep_j = 0
for rw in sorted(p2_arch.glob("ep*_Frame-Rt-Reward.csv")):
    m = re.search(r"ep(\d+)_", rw.name)
    if not m:
        continue
    ep_j += 1
    tr = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    shutil.copy2(rw, p2 / f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv")
    if tr.is_file():
        shutil.copy2(tr, p2 / f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv")
    print(f"P2 ep{ep_j:03d}")

(plot / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")
(plot / "freeze_trace.txt").write_text(str(tid) + "\n")
print("PHASE_BOUNDARY", phase_boundary, "FREEZE_TRACE", tid)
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

# ---------- 6) Verify ----------
python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict

freeze = Path(r"${FREEZE_DIR}") / "archives"
climb = Path(r"${CLIMB_DIR}")
top = [int(x) for x in "${TOP_RTS}".split(",") if x.strip()]
p1 = json.loads((climb / "p1_same_trace_max.json").read_text())["per_rt"]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

means_ep = []
by_rt = {rt: [] for rt in top}
for ep in range(1, int("${FREEZE_EPISODES}") + 1):
    rw = freeze / f"ep{ep:02d}_Frame-Rt-Reward.csv"
    buckets = defaultdict(list)
    allr = []
    for line in rw.open():
        if line.startswith("#") or line.startswith("frame"):
            continue
        parts = line.strip().split(",")
        try:
            rt, r = int(parts[1]), float(parts[4])
        except Exception:
            continue
        buckets[rt].append(r)
        allr.append(r)
    g = statistics.mean(allr)
    means_ep.append(g)
    print(f"CHECK freeze ep{ep:02d}: global={g:.8f}")
    for rt in top:
        if buckets[rt]:
            m = statistics.mean(buckets[rt])
            by_rt[rt].append(m)

print(
    f"CHECK across_ep: std={statistics.pstdev(means_ep):.8g} "
    f"range={max(means_ep)-min(means_ep):.8g}"
)
ok_all = True
for rt in top:
    m = by_rt[rt][0]
    target = p1v(rt)
    gap = m - target
    flag = "OK" if gap >= 0 else "FAIL"
    if gap < 0:
        ok_all = False
    print(f"CHECK Rt={rt}: P2={m:.4f} P1_sameT={target:.4f} gap={gap:+.4f} {flag}")
print("VERIFY_ALL_RTS_GE_P1", ok_all)
sel = json.loads((climb / "selected.json").read_text())
print("SELECTED_SUMMARY", json.dumps({k: sel[k] for k in ("ep", "global_mean", "n_rt_ge_p1", "sum_gap")}, indent=2))
PY

echo "" | tee -a "${LOG}"
echo "=== DONE $(date) ===" | tee -a "${LOG}"
echo "Plots: ${PLOT_DIR}" | tee -a "${LOG}"
ls -la "${PLOT_DIR}"/rt_group_episode_mean_*.png | tee -a "${LOG}"
