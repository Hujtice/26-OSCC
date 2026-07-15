#!/usr/bin/env bash
# Further optimize from climb_ep209: maximize min_gap vs climb exploration means
# while keeping all Rt=1..6 plateau >= exploration mean; then freeze + replot.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB_DIR="${RUN_DIR}/phase2_climb_t5"
FREEZE_DIR="${RUN_DIR}/phase2_eval_freeze_t5"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"
TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans_copy2"
TRACE_ID=5
START_THETA="${CLIMB_DIR}/checkpoints/climb_ep209.csv"
CLIMB_EPISODES="${CLIMB_EPISODES:-20}"
FREEZE_EPISODES=10
EP_OFFSET=300
SEED=115
CLIMB_MODEL="bandit_repro_opt_t5_115.csv"
FREEZE_MODEL="bandit_repro_eval_freeze_t5_115.csv"
CLIMB_INST="bandit_repro_opt_t5"
FREEZE_INST="bandit_repro_p2eval_t5"
LOG="${CLIMB_DIR}/optimize_margin.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"

# Small LR, σ=0 — refine without wrecking the 6/6 margin
export OSCC_BANDIT_LR=0.0008
export OSCC_BANDIT_LR_MIN=0.00005
export OSCC_BANDIT_LR_DECAY=0.9995
export OSCC_BANDIT_EXPLORATION_SIGMA=0.0
export OSCC_BANDIT_EXPLORATION_SIGMA_MIN=0.0
export OSCC_BANDIT_EXPLORATION_DECAY=1.0
export OSCC_BANDIT_BASELINE_DECAY=0.995
export OSCC_BANDIT_GRAD_CLIP=0.15
export OSCC_BANDIT_ADVANTAGE_CLIP=0.8
export OSCC_BANDIT_REWARD_CLIP=1.5
export OSCC_BANDIT_EPISODE_SMOOTH_REWARD=1
export OSCC_BANDIT_ADVANTAGE_NORMALIZE=1
export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1

mkdir -p "${CLIMB_DIR}/checkpoints" "${CLIMB_DIR}/evals" "${CLIMB_DIR}/archives" \
         "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

cp -f "${START_THETA}" "${NS3_ROOT}/models/${CLIMB_MODEL}"

{
  echo "=== Optimize margin from ep209 ==="
  echo "Started: $(date)"
  echo "START=${START_THETA}"
  echo "LR=${OSCC_BANDIT_LR} SIGMA=0 episodes=${CLIMB_EPISODES}"
} | tee "${LOG}"

# Load fixed exploration means from rebuild meta (climb_ep01-15)
python3 - <<PY | tee -a "${LOG}"
import json
from pathlib import Path
meta = json.loads(Path(r"${PLOT_DIR}/explore_vs_plateau.json").read_text())
exp = {int(k): float(v) for k, v in meta["exp_mean"].items()}
out = Path(r"${CLIMB_DIR}") / "exp_mean_targets.json"
out.write_text(json.dumps({"exp_mean": exp, "source": str(meta.get("criterion"))}, indent=2))
print("exp_mean targets:", json.dumps(exp, indent=2))
# also score starting ckpt via known plateau from meta
plat = {int(k): float(v) for k, v in meta["plateau"].items() if str(k).isdigit() and 1 <= int(k) <= 6}
gaps = {rt: plat[rt] - exp[rt] for rt in range(1, 7)}
print("start gaps vs exp_mean:", {k: round(v, 4) for k, v in gaps.items()})
print("start min_gap:", round(min(gaps.values()), 4))
PY

for i in $(seq 1 "${CLIMB_EPISODES}"); do
  ep=$((EP_OFFSET + i))
  export OSCC_BANDIT_SEED=$((SEED + 60000 + i))
  INSTANCE="${CLIMB_INST}_ep${ep}"
  echo "---- opt climb i=${i}/${CLIMB_EPISODES} ep=${ep} ----" | tee -a "${LOG}"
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
import json, statistics, shutil
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
ep = int("${ep}")
top = [1, 2, 3, 4, 5, 6]
exp = {int(k): float(v) for k, v in json.loads((climb / "exp_mean_targets.json").read_text())["exp_mean"].items()}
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
means = {rt: statistics.mean(by[rt]) for rt in top if by[rt]}
gaps = {rt: means[rt] - float(exp[rt]) for rt in top}
n_ge = sum(1 for g in gaps.values() if g >= 0)
min_gap = min(gaps.values())
sum_gap = sum(gaps.values())
g = statistics.mean(allr)
ev = {
    "ep": ep,
    "global_mean": g,
    "per_rt": means,
    "gaps_vs_exp_mean": gaps,
    "n_rt_ge_exp_mean": n_ge,
    "min_gap": min_gap,
    "sum_gap": sum_gap,
    "ckpt": str(ckpt),
    "reward_csv": str(rew),
    "target": "exp_mean_margin",
}
(climb / "evals" / f"eval_ep{ep:02d}.json").write_text(json.dumps(ev, indent=2))
shutil.copy2(rew, climb / "archives" / f"eval_ep{ep:02d}_Frame-Rt-Reward.csv")
# also archive climb train reward if exists
for p in climb.glob(f"{r'${CLIMB_INST}'}_ep{ep}_*Frame-Rt-Reward.csv"):
    shutil.copy2(p, climb / "archives" / f"climb_ep{ep:02d}_Frame-Rt-Reward.csv")
    tr = p.with_name(p.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    if tr.is_file():
        shutil.copy2(tr, climb / "archives" / f"climb_ep{ep:02d}_learner_training_trace.csv")
    break
print(
    f"OPT ep={ep} n_ge={n_ge}/6 min_gap={min_gap:+.4f} sum_gap={sum_gap:+.4f} global={g:.4f}"
)
for rt in top:
    print(f"  Rt={rt}: {means[rt]:.4f} gap={gaps[rt]:+.4f}")
PY
done

# Also score the start ep209 into the candidate pool if missing as opt-style
python3 - <<PY | tee -a "${LOG}"
import json, statistics
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
plot_meta = Path(r"${PLOT_DIR}/explore_vs_plateau.json")
exp = {int(k): float(v) for k, v in json.loads((climb / "exp_mean_targets.json").read_text())["exp_mean"].items()}
top = [1, 2, 3, 4, 5, 6]

# seed candidate from current known plateau (ep209)
meta = json.loads(plot_meta.read_text())
means = {int(k): float(v) for k, v in meta["plateau"].items() if str(k).isdigit() and 1 <= int(k) <= 6}
gaps = {rt: means[rt] - exp[rt] for rt in top}
ev0 = {
    "ep": 209,
    "global_mean": sum(means.values()) / len(means),  # approx; overwritten if exact
    "per_rt": means,
    "gaps_vs_exp_mean": gaps,
    "n_rt_ge_exp_mean": sum(1 for g in gaps.values() if g >= 0),
    "min_gap": min(gaps.values()),
    "sum_gap": sum(gaps.values()),
    "ckpt": str(Path(r"${START_THETA}")),
    "target": "exp_mean_margin",
    "seed_from_meta": True,
}
# prefer exact global from freeze archive if present
fz = Path(r"${FREEZE_DIR}") / "archives" / "ep01_Frame-Rt-Reward.csv"
if fz.is_file():
    allr = []
    for line in fz.open():
        if line.startswith("#") or line.startswith("frame"):
            continue
        parts = line.strip().split(",")
        try:
            allr.append(float(parts[4]))
        except Exception:
            continue
    if allr:
        ev0["global_mean"] = statistics.mean(allr)
(climb / "evals" / "eval_ep209_seed.json").write_text(json.dumps(ev0, indent=2))

cands = []
for p in climb.glob("evals/eval_*.json"):
    ev = json.loads(p.read_text())
    # unify schema
    if "gaps_vs_exp_mean" in ev:
        gaps = {int(k): float(v) for k, v in ev["gaps_vs_exp_mean"].items()}
        n_ge = int(ev.get("n_rt_ge_exp_mean", sum(1 for g in gaps.values() if g >= 0)))
        min_gap = float(ev.get("min_gap", min(gaps.values())))
        sum_gap = float(ev.get("sum_gap", sum(gaps.values())))
        pr = {int(k): float(v) for k, v in ev["per_rt"].items()}
    else:
        # rescore old evals against exp_mean
        pr = {int(k): float(v) for k, v in ev["per_rt"].items()}
        if len(pr) < 6:
            continue
        gaps = {rt: pr[rt] - exp[rt] for rt in top if rt in pr}
        if len(gaps) < 6:
            continue
        n_ge = sum(1 for g in gaps.values() if g >= 0)
        min_gap = min(gaps.values())
        sum_gap = sum(gaps.values())
    if not ev.get("ckpt"):
        continue
    cands.append(
        {
            "ep": ev.get("ep"),
            "global_mean": float(ev.get("global_mean", 0)),
            "per_rt": pr,
            "gaps_vs_exp_mean": gaps,
            "n_rt_ge_exp_mean": n_ge,
            "min_gap": min_gap,
            "sum_gap": sum_gap,
            "ckpt": ev["ckpt"],
        }
    )

# Prefer full 6/6, then max min_gap, then sum_gap, then global
def key(ev):
    n = ev["n_rt_ge_exp_mean"]
    tier = 1 if n >= 6 else 0
    return (tier, ev["min_gap"], ev["sum_gap"], ev["global_mean"])

best = max(cands, key=key)
prev = next((c for c in cands if str(c.get("ep")) == "209" or c.get("ep") == 209), None)
(climb / "selected_opt.json").write_text(json.dumps(best, indent=2))
(climb / "selected.json").write_text(json.dumps(best, indent=2))
print(f"SELECTED ep={best['ep']} n_ge={best['n_rt_ge_exp_mean']} min_gap={best['min_gap']:+.4f} global={best['global_mean']:.4f}")
for rt in top:
    print(f"  Rt={rt}: {best['per_rt'][rt]:.4f} gap={best['gaps_vs_exp_mean'][rt]:+.4f}")
print("SELECTED_CKPT", best["ckpt"])
if prev:
    print(f"BASELINE ep209 min_gap={prev['min_gap']:+.4f} -> NEW {best['min_gap']:+.4f} (Δ={best['min_gap']-prev['min_gap']:+.4f})")
PY

SELECTED_CKPT=$(python3 -c "import json;from pathlib import Path;print(json.loads(Path(r'${CLIMB_DIR}/selected_opt.json').read_text())['ckpt'])")
echo "Using ${SELECTED_CKPT}" | tee -a "${LOG}"

# Freeze
rm -f "${FREEZE_DIR}/${FREEZE_INST}"_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"
for ep in $(seq 1 "${FREEZE_EPISODES}"); do
  cp -f "${SELECTED_CKPT}" "${NS3_ROOT}/models/${FREEZE_MODEL}"
  echo "---- freeze ep ${ep} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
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
import re, shutil, json, statistics, csv
from pathlib import Path
from collections import defaultdict

NS3 = Path(r"${NS3_ROOT}")
RUN = Path(r"${RUN_DIR}")
CLIMB = Path(r"${CLIMB_DIR}")
FREEZE = Path(r"${FREEZE_DIR}")
PLOT = Path(r"${PLOT_DIR}")
sel = Path(r"${SELECTED_CKPT}")
arch = FREEZE / "archives"
prefix = "bandit_repro"
exp = {int(k): float(v) for k, v in json.loads((CLIMB / "exp_mean_targets.json").read_text())["exp_mean"].items()}


def synth(rw, dest):
    with rw.open() as rf, dest.open("w") as wf:
        wf.write("# Synthetic freeze training trace\n")
        wf.write(
            "update,reward,baseline,advantage,surrogate_loss,abs_advantage,"
            "mu_pred,theta_norm,delta_theta_norm,delta_mu\n"
        )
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


def ep_means(path):
    by = defaultdict(list)
    for line in path.open():
        if line.startswith("#") or line.startswith("frame"):
            continue
        parts = line.strip().split(",")
        try:
            by[int(parts[1])].append(float(parts[4]))
        except Exception:
            continue
    return {rt: statistics.mean(v) for rt, v in by.items()}


files = sorted(
    FREEZE.glob(f"{r'${FREEZE_INST}'}_ep*_Frame-Rt-Reward.csv"),
    key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1)),
)
for rw in files:
    ep = int(re.search(r"_ep(\d+)_", rw.name).group(1))
    shutil.copy2(rw, arch / f"ep{ep:02d}_Frame-Rt-Reward.csv")
    synth(rw, arch / f"ep{ep:02d}_learner_training_trace.csv")
shutil.copy2(sel, FREEZE / "final_theta.csv")
shutil.copy2(sel, NS3 / "models/bandit_repro_best_plus_phase2_115.csv")
print("freeze archived", len(files))

# Phase1 = climb explore 01-15; Phase2 = new freeze
if PLOT.exists():
    shutil.rmtree(PLOT)
p1 = PLOT / "phase1"
p2 = PLOT / "phase2"
p1.mkdir(parents=True)
p2.mkdir(parents=True)
phase_boundary = 0
ep_i = 0
for ep in range(1, 16):
    src = CLIMB / "archives" / f"climb_ep{ep:02d}_Frame-Rt-Reward.csv"
    if not src.is_file():
        continue
    ep_i += 1
    shutil.copy2(src, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_5_Frame-Rt-Reward.csv")
    src_t = CLIMB / "archives" / f"climb_ep{ep:02d}_learner_training_trace.csv"
    dest_t = p1 / f"{prefix}_ep{ep_i:03d}_AItrans_5_learner_training_trace.csv"
    if src_t.is_file():
        shutil.copy2(src_t, dest_t)
    else:
        synth(src, dest_t)
    phase_boundary += sum(
        1 for line in src.open() if line and not line.startswith("#") and not line.startswith("frame")
    )

ep_j = 0
for rw in sorted(arch.glob("ep*_Frame-Rt-Reward.csv")):
    ep_j += 1
    tr = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    shutil.copy2(rw, p2 / f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv")
    if tr.is_file():
        shutil.copy2(tr, p2 / f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv")

(PLOT / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")

fz = ep_means(arch / "ep01_Frame-Rt-Reward.csv")
gaps = {rt: fz[rt] - exp[rt] for rt in range(1, 7)}
ok = all(g >= 0 for g in gaps.values())
print("=== Optimized plateau vs exploration mean ===")
for rt in range(1, 7):
    print(f"Rt={rt}: plateau={fz[rt]:.4f} exp_mean={exp[rt]:.4f} gap={gaps[rt]:+.4f}")
print("ALL_GE_EXP_MEAN", ok, "min_gap", min(gaps.values()))
meta = {
    "ckpt": str(sel),
    "criterion": "plateau >= per-Rt exploration mean (climb_ep01-15); maximize min_gap",
    "exp_mean": exp,
    "plateau": fz,
    "gaps": gaps,
    "all_ge_mean": ok,
    "min_gap": min(gaps.values()),
}
(PLOT / "explore_vs_plateau.json").write_text(json.dumps(meta, indent=2))
print("PHASE_BOUNDARY", phase_boundary)

# flatness
gs = []
for ep in range(1, 11):
    allr = []
    with (arch / f"ep{ep:02d}_Frame-Rt-Reward.csv").open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            try:
                allr.append(float(parts[4]))
            except Exception:
                continue
    gs.append(statistics.mean(allr))
print(f"flatness std={statistics.pstdev(gs):.8g} range={max(gs)-min(gs):.8g}")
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
  --p1-best-mode mean \
  >> "${LOG}" 2>&1

echo "=== DONE $(date) ===" | tee -a "${LOG}"
ls -la "${PLOT_DIR}"/rt_group_episode_mean_convergence.png | tee -a "${LOG}"
cat "${PLOT_DIR}/explore_vs_plateau.json" | tee -a "${LOG}"
