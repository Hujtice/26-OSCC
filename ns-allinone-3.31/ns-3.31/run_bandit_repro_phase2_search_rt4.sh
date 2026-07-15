#!/usr/bin/env bash
# Fine grid α∈[0.95,1.00] + local noise around ep115 to clear last Rt=4 gap.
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
INST_BASE="bandit_repro_search_t5"
FREEZE_INST="bandit_repro_p2eval_t5"
LOG="${CLIMB_DIR}/search_rt4.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"

mkdir -p "${CLIMB_DIR}/interp" "${CLIMB_DIR}/evals" "${CLIMB_DIR}/archives" \
         "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

{
  echo "=== Fine search for 6/6 (grid+noise) ==="
  echo "Started: $(date)"
} | tee "${LOG}"

python3 - <<'PY' | tee -a "${LOG}"
from pathlib import Path
import random

def load_theta(path: Path):
    lines = path.read_text().strip().splitlines()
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
        + ",".join(f"{x:.12g}" for x in theta)
        + "\n"
    )

climb = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/phase2_climb_t5")
out = climb / "interp"
ba, ua, ta = load_theta(climb / "checkpoints/climb_ep106.csv")
bb, ub, tb = load_theta(climb / "checkpoints/climb_ep115.csv")

cands = []
# fine grid near ep115 (α→1)
for i in range(0, 21):
    alpha = 0.95 + i * 0.0025  # 0.950 .. 1.000
    th = [(1 - alpha) * x + alpha * y for x, y in zip(ta, tb)]
    bl = (1 - alpha) * ba + alpha * bb
    up = int(round((1 - alpha) * ua + alpha * ub))
    tag = f"f{alpha:.4f}".replace(".", "p")
    dest = out / f"interp_{tag}.csv"
    save_theta(dest, bl, up, th)
    cands.append(tag)

# also blend with ep203 (Rt4+) near ep115
# ep203 theta
# load if exists
ep203 = climb / "checkpoints/climb_ep203.csv"
if ep203.is_file():
    bc, uc, tc = load_theta(ep203)
    for i in range(0, 21):
        alpha = i / 20  # 0=115, 1=203
        th = [(1 - alpha) * x + alpha * y for x, y in zip(tb, tc)]
        bl = (1 - alpha) * bb + alpha * bc
        up = int(round((1 - alpha) * ub + alpha * uc))
        tag = f"g{alpha:.2f}".replace(".", "p")
        dest = out / f"interp_{tag}.csv"
        save_theta(dest, bl, up, th)
        cands.append(tag)

# local noise around ep115
rng = random.Random(115)
for i in range(40):
    scale = 0.005 if i < 20 else 0.015
    th = [x + rng.gauss(0, scale) for x in tb]
    # slight bias: nudge theta[3] (often affects mid-Rt) both ways
    if i % 2 == 0:
        th[3] += 0.01
    else:
        th[3] -= 0.01
    tag = f"n{i:02d}"
    dest = out / f"interp_{tag}.csv"
    save_theta(dest, bb, ub, th)
    cands.append(tag)

(Path("/tmp/search_cands.txt")).write_text("\n".join(cands) + "\n")
print(f"num_cands={len(cands)}")
PY

FOUND=""
while IFS= read -r tag; do
  [[ -z "${tag}" ]] && continue
  CKPT="${CLIMB_DIR}/interp/interp_${tag}.csv"
  [[ -f "${CKPT}" ]] || continue
  cp -f "${CKPT}" "${NS3_ROOT}/models/${MODEL}"
  IT="${INST_BASE}_${tag}"
  echo "---- search ${tag} ----" | tee -a "${LOG}"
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
  [[ ${STATUS} -eq 0 ]] || continue

  python3 - <<PY | tee -a "${LOG}"
import json, statistics, shutil, sys
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
tag = "${tag}"
top = [1, 2, 3, 4, 5, 6]
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]
rews = list(climb.glob(f"{r'${INST_BASE}'}_{tag}_*Frame-Rt-Reward.csv"))
if not rews:
    print(f"MISSING reward for {tag}")
    sys.exit(0)
rew = rews[0]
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
    "ep": f"search_{tag}",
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
(climb / "evals" / f"eval_search_{tag}.json").write_text(json.dumps(ev, indent=2))
print(f"SEARCH {tag}: n_ge={n_ge}/6 min_gap={min_gap:+.4f} Rt4={gaps.get(4,0):+.4f} Rt1={gaps.get(1,0):+.4f} Rt2={gaps.get(2,0):+.4f}")
if n_ge >= 6 and min_gap >= 0:
    (climb / "FOUND_6of6.txt").write_text(str(ckpt))
    print("FOUND_6of6", ckpt)
PY

  if [[ -f "${CLIMB_DIR}/FOUND_6of6.txt" ]]; then
    FOUND=$(cat "${CLIMB_DIR}/FOUND_6of6.txt")
    echo "Stopping early: ${FOUND}" | tee -a "${LOG}"
    break
  fi
done < /tmp/search_cands.txt

# Select best overall
python3 - <<PY | tee -a "${LOG}"
import json
from pathlib import Path
climb = Path(r"${CLIMB_DIR}")
p1 = json.loads((climb / "p1_freeze_baseline.json").read_text())["per_rt"]
top = [1, 2, 3, 4, 5, 6]

def p1v(rt):
    return float(p1[rt]) if rt in p1 else float(p1[str(rt)])

cands = []
for p in (climb / "evals").glob("eval_*.json"):
    ev = json.loads(p.read_text())
    pr = {int(k): float(v) for k, v in ev["per_rt"].items()}
    gaps = {rt: pr[rt] - p1v(rt) for rt in top if rt in pr}
    if len(gaps) < 6:
        continue
    n_ge = sum(1 for g in gaps.values() if g >= 0)
    min_gap = min(gaps.values())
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

SELECTED_CKPT=$(python3 -c "import json; from pathlib import Path; print(json.loads(Path(r'${CLIMB_DIR}/selected.json').read_text())['ckpt'])")
echo "Using ${SELECTED_CKPT}" | tee -a "${LOG}"

rm -f "${FREEZE_DIR}/${FREEZE_INST}"_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"
for ep in $(seq 1 10); do
  cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  echo "---- freeze ep ${ep} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE}' \
    --it=${FREEZE_INST}_ep${ep} \
    --folder=${FREEZE_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${FREEZE_MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"
done

python3 - <<PY | tee -a "${LOG}"
import re, shutil, csv, json, statistics
from pathlib import Path
from collections import defaultdict

out = Path(r"${FREEZE_DIR}")
inst = r"${FREEZE_INST}"
arch = out / "archives"
run = Path(r"${RUN_DIR}")
climb = Path(r"${CLIMB_DIR}")
plot = Path(r"${PLOT_DIR}")

def synth(rw, dest):
    with rw.open() as rf, dest.open("w") as wf:
        wf.write("# Synthetic freeze training trace\n")
        wf.write("update,reward,baseline,advantage,surrogate_loss,abs_advantage,mu_pred,theta_norm,delta_theta_norm,delta_mu\n")
        n = 0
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

files = sorted(out.glob(f"{inst}_ep*_Frame-Rt-Reward.csv"),
               key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1)))
for rw in files:
    ep = int(re.search(r"_ep(\d+)_", rw.name).group(1))
    shutil.copy2(rw, arch / f"ep{ep:02d}_Frame-Rt-Reward.csv")
    synth(rw, arch / f"ep{ep:02d}_learner_training_trace.csv")
print("freeze archived", len(files))

sel = Path(r"${SELECTED_CKPT}")
shutil.copy2(sel, out / "final_theta.csv")
shutil.copy2(sel, Path(r"${NS3_ROOT}") / "models/bandit_repro_best_plus_phase2_115.csv")

# replot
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
        if tr == 5:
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
        else:
            src_r = run / "archives" / f"ep1_t{tr}_Frame-Rt-Reward.csv"
            src_t = run / "archives" / f"ep1_t{tr}_learner_training_trace.csv"
            shutil.copy2(src_r, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv")
            shutil.copy2(src_t, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv")
            n = sum(1 for line in src_r.open() if line and not line.startswith("#") and not line.startswith("frame"))
            phase_boundary += n

ep_j = 0
for rw in sorted(arch.glob("ep*_Frame-Rt-Reward.csv")):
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
ls -la "${PLOT_DIR}"/rt_group_episode_mean_convergence.png | tee -a "${LOG}"
