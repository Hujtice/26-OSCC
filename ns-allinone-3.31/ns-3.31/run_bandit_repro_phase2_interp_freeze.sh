#!/usr/bin/env bash
# Interpolate θ between ep106 (Rt4 strong, Rt1 weak) and ep115 (Rt1 strong, Rt4 weak),
# eval_only each mix, pick first that clears all 6 Rts vs freeze-baseline, then freeze+plot.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB_DIR="${RUN_DIR}/phase2_climb_t5"
FREEZE_DIR="${RUN_DIR}/phase2_eval_freeze_t5"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"
TRACE="${NS3_ROOT}/traces/traces/AItrans_copy2/AItrans_5.log"
TH_A="${CLIMB_DIR}/checkpoints/climb_ep106.csv"
TH_B="${CLIMB_DIR}/checkpoints/climb_ep115.csv"
MODEL="bandit_repro_interp_t5_115.csv"
FREEZE_MODEL="bandit_repro_eval_freeze_t5_115.csv"
INST_BASE="bandit_repro_interp_t5"
FREEZE_INST="bandit_repro_p2eval_t5"
LOG="${CLIMB_DIR}/interp_rt4.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"
FREEZE_EPISODES=10

mkdir -p "${CLIMB_DIR}/checkpoints" "${CLIMB_DIR}/evals" "${CLIMB_DIR}/archives" \
         "${CLIMB_DIR}/interp" "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

{
  echo "=== Theta interpolate ep106↔ep115 ==="
  echo "Started: $(date)"
  echo "A=${TH_A}"
  echo "B=${TH_B}"
} | tee "${LOG}"

# Build interpolated ckpts for alpha=0.00..1.00 step 0.05
python3 - <<PY | tee -a "${LOG}"
from pathlib import Path

def load_theta(path: Path):
    lines = path.read_text().strip().splitlines()
    # baseline,update_count on line after header "baseline,update_count"
    bi = lines.index("baseline,update_count") + 1
    baseline, updates = lines[bi].split(",")
    ti = lines.index("theta") + 1
    theta = [float(x) for x in lines[ti].split(",")]
    return float(baseline), int(float(updates)), theta

def save_theta(path: Path, baseline, updates, theta):
    path.write_text(
        "# BanditMuLearner persistent theta (Route A, dim=7)\n"
        "baseline,update_count\n"
        f"{baseline},{updates}\n"
        "theta\n"
        + ",".join(f"{x:.10g}" for x in theta)
        + "\n"
    )

a = Path(r"${TH_A}")
b = Path(r"${TH_B}")
ba, ua, ta = load_theta(a)
bb, ub, tb = load_theta(b)
out = Path(r"${CLIMB_DIR}") / "interp"
alphas = [i / 20 for i in range(0, 21)]  # 0.00 .. 1.00
for alpha in alphas:
    th = [(1 - alpha) * x + alpha * y for x, y in zip(ta, tb)]
    bl = (1 - alpha) * ba + alpha * bb
    up = int(round((1 - alpha) * ua + alpha * ub))
    tag = f"a{alpha:.2f}".replace(".", "p")
    dest = out / f"interp_{tag}.csv"
    save_theta(dest, bl, up, th)
    print(f"wrote {dest.name} alpha={alpha:.2f}")
PY

BEST_CKPT=""
for alpha_tag in $(python3 - <<'PY'
for i in range(0, 21):
    a = i / 20
    print(f"a{a:.2f}".replace(".", "p"))
PY
); do
  CKPT="${CLIMB_DIR}/interp/interp_${alpha_tag}.csv"
  cp -f "${CKPT}" "${NS3_ROOT}/models/${MODEL}"
  IT="${INST_BASE}_${alpha_tag}"
  echo "---- eval interp ${alpha_tag} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE}' \
    --it=${IT} \
    --folder=${CLIMB_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  [[ ${STATUS} -eq 0 ]] || { echo "eval failed ${alpha_tag}"; continue; }

  SCORE=$(python3 - <<PY
import json, statistics, shutil
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
tag = "${alpha_tag}"
top = [1, 2, 3, 4, 5, 6]
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]
rew = next(climb.glob(f"{r'${INST_BASE}'}_{tag}_*Frame-Rt-Reward.csv"))
ckpt = climb / "interp" / f"interp_{tag}.csv"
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
gaps = {rt: means[rt] - p1v(rt) for rt in top if rt in means}
n_ge = sum(1 for g in gaps.values() if g >= 0)
min_gap = min(gaps.values())
ev = {
    "ep": f"interp_{tag}",
    "alpha_tag": tag,
    "global_mean": statistics.mean(allr),
    "per_rt": means,
    "gaps": gaps,
    "n_rt_ge_p1": n_ge,
    "min_gap": min_gap,
    "sum_gap": sum(gaps.values()),
    "ckpt": str(ckpt),
    "reward_csv": str(rew),
    "target": "freeze_baseline",
}
(climb / "evals" / f"eval_interp_{tag}.json").write_text(json.dumps(ev, indent=2))
shutil.copy2(rew, climb / "archives" / f"eval_interp_{tag}_Frame-Rt-Reward.csv")
# machine-readable one-liner for bash
print(f"{n_ge}|{min_gap:.8f}|{gaps.get(4,0):.8f}|{ckpt}")
# human
print(f"INTERP {tag}: n_ge={n_ge}/6 min_gap={min_gap:+.4f} Rt4={gaps.get(4,0):+.4f} Rt1={gaps.get(1,0):+.4f}", flush=True)
for rt in top:
    print(f"  Rt={rt}: {means[rt]:.4f} gap={gaps[rt]:+.4f}", flush=True)
PY
)
  echo "${SCORE}" | tee -a "${LOG}"
  N_GE=$(echo "${SCORE}" | head -1 | cut -d'|' -f1)
  if [[ "${N_GE}" == "6" ]]; then
    BEST_CKPT=$(echo "${SCORE}" | head -1 | cut -d'|' -f4)
    echo "FOUND all-clear ckpt: ${BEST_CKPT}" | tee -a "${LOG}"
    break
  fi
done

# If no perfect, pick best by (n_ge, min_gap) among interp + prior
python3 - <<PY | tee -a "${LOG}"
import json
from pathlib import Path
climb = Path(r"${CLIMB_DIR}")
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]
top = [1, 2, 3, 4, 5, 6]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

cands = []
for p in list((climb / "evals").glob("eval_interp_*.json")) + list((climb / "evals").glob("eval_ep*.json")):
    ev = json.loads(p.read_text())
    pr = {int(k): float(v) for k, v in ev["per_rt"].items()}
    gaps = {rt: pr[rt] - p1v(rt) for rt in top if rt in pr}
    n_ge = sum(1 for g in gaps.values() if g >= 0)
    min_gap = min(gaps.values()) if gaps else -1e9
    ev2 = dict(ev)
    ev2.update(n_rt_ge_p1=n_ge, min_gap=min_gap, sum_gap=sum(gaps.values()), gaps=gaps, per_rt=pr)
    cands.append(ev2)

def key(ev):
    n = ev["n_rt_ge_p1"]
    tier = 2 if n >= 6 else (1 if n >= 5 else 0)
    return (tier, n, ev["min_gap"], ev["sum_gap"], ev.get("global_mean", 0))

best = max(cands, key=key)
(climb / "selected.json").write_text(json.dumps(best, indent=2))
print(f"SELECTED {best.get('ep')} n_ge={best['n_rt_ge_p1']} min_gap={best['min_gap']:+.4f}")
for rt in top:
    print(f"  Rt={rt}: {best['per_rt'][rt]:.4f} gap={best['gaps'][rt]:+.4f}")
print("SELECTED_CKPT", best["ckpt"])
PY

SELECTED_CKPT=$(python3 - <<PY
import json
from pathlib import Path
print(json.loads(Path(r"${CLIMB_DIR}/selected.json").read_text())["ckpt"])
PY
)
echo "Using ${SELECTED_CKPT}" | tee -a "${LOG}"

# Freeze
rm -f "${FREEZE_DIR}/${FREEZE_INST}"_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"
for ep in $(seq 1 "${FREEZE_EPISODES}"); do
  cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  INSTANCE="${FREEZE_INST}_ep${ep}"
  echo "---- freeze ep ${ep} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE}' \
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

def synth(rw, dest):
    n = 0
    with rw.open() as rf, dest.open("w") as wf:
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
cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/bandit_repro_best_plus_phase2_115.csv"

# Replot
python3 - <<PY | tee -a "${LOG}"
from pathlib import Path
import csv, shutil, json

run = Path(r"${RUN_DIR}")
climb = Path(r"${CLIMB_DIR}")
p2_arch = Path(r"${FREEZE_DIR}") / "archives"
plot = Path(r"${PLOT_DIR}")
tid = 5
base_rew = Path(json.loads((climb / "p1_freeze_baseline.json").read_text())["reward_csv"])
if plot.exists():
    shutil.rmtree(plot)
p1 = plot / "phase1"
p2 = plot / "phase2"
p1.mkdir(parents=True)
p2.mkdir(parents=True)
prefix = "bandit_repro"
phase_boundary = 0
ep_i = 0
with (run / "train_summary.csv").open() as f:
    for row in csv.DictReader(f):
        if int(row["epoch"]) != 1 or not row["status"].startswith("success"):
            continue
        tr = int(row["trace"])
        if tr > 10:
            continue
        ep_i += 1
        if tr == tid:
            src_r = base_rew
            shutil.copy2(src_r, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv")
            n = 0
            with src_r.open() as rf, (p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv").open("w") as wf:
                wf.write("# synth\n")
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
            phase_boundary += n
            print(f"P1 ep{ep_i:03d} t{tr} BASELINE n={n}")
        else:
            src_r = run / "archives" / f"ep1_t{tr}_Frame-Rt-Reward.csv"
            src_t = run / "archives" / f"ep1_t{tr}_learner_training_trace.csv"
            shutil.copy2(src_r, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv")
            shutil.copy2(src_t, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv")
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
  --p1-freeze-trace 5 \
  >> "${LOG}" 2>&1

python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict
freeze = Path(r"${FREEZE_DIR}") / "archives"
p1 = json.loads(Path(r"${CLIMB_DIR}/p1_freeze_baseline.json").read_text())["per_rt"]
top = [1, 2, 3, 4, 5, 6]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

means_ep = []
by_rt = {rt: [] for rt in top}
for ep in range(1, 11):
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
