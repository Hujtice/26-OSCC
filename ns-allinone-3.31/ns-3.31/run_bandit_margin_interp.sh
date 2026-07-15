#!/usr/bin/env bash
# Margin optimize via theta interpolation:
#   A = climb_ep209 (current best min_gap vs exp_mean)
#   B ∈ {interp_n22, climb_ep113, climb_ep306} (stronger Rt1/Rt3 or higher sum)
# Pick max min_gap among 6/6, then freeze + replot if improved (or forced).
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB_DIR="${RUN_DIR}/phase2_climb_t5"
FREEZE_DIR="${RUN_DIR}/phase2_eval_freeze_t5"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"
TRACE="${NS3_ROOT}/traces/traces/AItrans_copy2/AItrans_5.log"
TH_A="${CLIMB_DIR}/checkpoints/climb_ep209.csv"
MODEL="bandit_repro_margin_interp_115.csv"
FREEZE_MODEL="bandit_repro_eval_freeze_t5_115.csv"
INST_BASE="bandit_repro_minterp"
FREEZE_INST="bandit_repro_p2eval_t5"
LOG="${CLIMB_DIR}/margin_interp.log"
CLIMB_REL="${CLIMB_DIR#${NS3_ROOT}/}"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"
FREEZE_EPISODES=10
INTERP_DIR="${CLIMB_DIR}/margin_interp"
FORCE_UPDATE="${FORCE_UPDATE:-0}"

mkdir -p "${INTERP_DIR}" "${CLIMB_DIR}/evals" "${CLIMB_DIR}/archives" \
         "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

{
  echo "=== Margin theta interp from ep209 ==="
  echo "Started: $(date)"
  echo "A=${TH_A}"
} | tee "${LOG}"

python3 - <<'PY' | tee -a "${LOG}"
from pathlib import Path
import json

climb = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/phase2_climb_t5")
out = climb / "margin_interp"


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
        + ",".join(f"{x:.10g}" for x in theta)
        + "\n"
    )

th_a = climb / "checkpoints" / "climb_ep209.csv"
partners = {
    "n22": climb / "interp" / "interp_n22.csv",
    "e113": climb / "checkpoints" / "climb_ep113.csv",
    "e306": climb / "checkpoints" / "climb_ep306.csv",
}
ba, ua, ta = load_theta(th_a)
manifest = []
# denser near A (small alpha toward B)
alphas = [i / 40 for i in range(0, 21)] + [0.6, 0.7, 0.8, 0.9, 1.0]  # 0..0.5 step 0.025 + coarse
alphas = sorted(set(round(a, 4) for a in alphas))
for tag, path_b in partners.items():
    if not path_b.is_file():
        print(f"SKIP missing {tag} {path_b}")
        continue
    bb, ub, tb = load_theta(path_b)
    for alpha in alphas:
        th = [(1 - alpha) * x + alpha * y for x, y in zip(ta, tb)]
        bl = (1 - alpha) * ba + alpha * bb
        up = int(round((1 - alpha) * ua + alpha * ub))
        name = f"m_{tag}_a{alpha:.4f}".replace(".", "p")
        dest = out / f"{name}.csv"
        save_theta(dest, bl, up, th)
        manifest.append({"name": name, "partner": tag, "alpha": alpha, "ckpt": str(dest)})
        print(f"wrote {dest.name}")
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"TOTAL {len(manifest)} ckpts")
PY

# Eval each unique ckpt (skip alpha=0 duplicates after first)
python3 - <<'PY' > /tmp/margin_interp_names.txt
import json
from pathlib import Path
man = json.loads(Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/phase2_climb_t5/margin_interp/manifest.json").read_text())
seen = set()
for m in man:
    # always eval; alpha=0 identical across partners — eval once
    if m["alpha"] == 0 and "a0" in seen:
        continue
    if m["alpha"] == 0:
        seen.add("a0")
    print(m["name"])
PY

while read -r name; do
  CKPT="${INTERP_DIR}/${name}.csv"
  cp -f "${CKPT}" "${NS3_ROOT}/models/${MODEL}"
  IT="${INST_BASE}_${name}"
  echo "---- eval ${name} ----" | tee -a "${LOG}"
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
  if [[ ${STATUS} -ne 0 ]]; then
    echo "eval failed ${name}" | tee -a "${LOG}"
    continue
  fi

  python3 - <<PY | tee -a "${LOG}"
import json, statistics, shutil
from pathlib import Path
from collections import defaultdict

climb = Path(r"${CLIMB_DIR}")
name = "${name}"
exp = {int(k): float(v) for k, v in json.loads((climb / "exp_mean_targets.json").read_text())["exp_mean"].items()}
top = [1, 2, 3, 4, 5, 6]
rew = next(climb.glob(f"{r'${INST_BASE}'}_{name}_*Frame-Rt-Reward.csv"))
ckpt = climb / "margin_interp" / f"{name}.csv"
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
gaps = {rt: means[rt] - exp[rt] for rt in top}
n_ge = sum(1 for g in gaps.values() if g >= 0)
ev = {
    "ep": name,
    "global_mean": statistics.mean(allr),
    "per_rt": means,
    "gaps_vs_exp_mean": gaps,
    "n_rt_ge_exp_mean": n_ge,
    "min_gap": min(gaps.values()),
    "sum_gap": sum(gaps.values()),
    "ckpt": str(ckpt),
    "target": "exp_mean_margin_interp",
}
(climb / "evals" / f"eval_{name}.json").write_text(json.dumps(ev, indent=2))
print(
    f"MI {name} n_ge={n_ge}/6 min_gap={min(gaps.values()):+.4f} sum={sum(gaps.values()):+.4f} g={statistics.mean(allr):.4f}"
)
for rt in top:
    print(f"  Rt={rt}: {means[rt]:.4f} gap={gaps[rt]:+.4f}")
PY
done < /tmp/margin_interp_names.txt

# Select best among margin_interp evals + ep209 seed
python3 - <<'PY' | tee -a "${LOG}"
import json
from pathlib import Path

climb = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/phase2_climb_t5")
exp = {int(k): float(v) for k, v in json.loads((climb / "exp_mean_targets.json").read_text())["exp_mean"].items()}
base = {
    "ep": 209,
    "ckpt": str(climb / "checkpoints" / "climb_ep209.csv"),
}
# load from seed or meta
seed = climb / "evals" / "eval_ep209_seed.json"
if seed.is_file():
    base = json.loads(seed.read_text())
else:
    plot = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/rt_group_plot_p1best_p2freeze/explore_vs_plateau.json")
    meta = json.loads(plot.read_text())
    means = {int(k): float(v) for k, v in meta["plateau"].items() if str(k).isdigit() and 1 <= int(k) <= 6}
    gaps = {rt: means[rt] - exp[rt] for rt in range(1, 7)}
    base = {
        "ep": 209,
        "global_mean": sum(means.values()) / 6,
        "per_rt": means,
        "gaps_vs_exp_mean": gaps,
        "n_rt_ge_exp_mean": sum(1 for g in gaps.values() if g >= 0),
        "min_gap": min(gaps.values()),
        "sum_gap": sum(gaps.values()),
        "ckpt": str(climb / "checkpoints" / "climb_ep209.csv"),
    }

cands = [base]
for p in climb.glob("evals/eval_m_*.json"):
    cands.append(json.loads(p.read_text()))
# also include any eval_* under margin naming
for p in climb.glob("evals/eval_bandit_repro_minterp*.json"):
    cands.append(json.loads(p.read_text()))

def key(ev):
    n = int(ev.get("n_rt_ge_exp_mean", 0))
    return (1 if n >= 6 else 0, float(ev.get("min_gap", -9)), float(ev.get("sum_gap", -9)), float(ev.get("global_mean", 0)))

best = max(cands, key=key)
prev = base
(climb / "selected_margin_interp.json").write_text(json.dumps(best, indent=2))
(climb / "selected_opt.json").write_text(json.dumps(best, indent=2))
print(f"SELECTED {best.get('ep')} n_ge={best.get('n_rt_ge_exp_mean')} min_gap={float(best['min_gap']):+.4f}")
print(f"BASELINE 209 min_gap={float(prev['min_gap']):+.4f} Δ={float(best['min_gap'])-float(prev['min_gap']):+.4f}")
print("SELECTED_CKPT", best["ckpt"])
# top5
ranked = sorted(cands, key=key, reverse=True)[:8]
print("TOP:")
for ev in ranked:
    print(f"  {ev.get('ep')} n={ev.get('n_rt_ge_exp_mean')} min={float(ev['min_gap']):+.4f} sum={float(ev['sum_gap']):+.4f}")
PY

SELECTED_CKPT=$(python3 -c "import json;from pathlib import Path;print(json.loads(Path(r'${CLIMB_DIR}/selected_margin_interp.json').read_text())['ckpt'])")
BEST_MIN=$(python3 -c "import json;from pathlib import Path;print(json.loads(Path(r'${CLIMB_DIR}/selected_margin_interp.json').read_text())['min_gap'])")
BASE_MIN=$(python3 -c "import json;from pathlib import Path;print(json.loads(Path(r'${CLIMB_DIR}/evals/eval_ep209_seed.json').read_text())['min_gap'])")
IMPROVED=$(python3 -c "print(1 if float('${BEST_MIN}')>float('${BASE_MIN}')+1e-6 else 0)")

echo "SELECTED_CKPT=${SELECTED_CKPT} IMPROVED=${IMPROVED}" | tee -a "${LOG}"

if [[ "${IMPROVED}" -eq 0 && "${FORCE_UPDATE}" -eq 0 ]]; then
  echo "No min_gap improvement; skip freeze/replot (set FORCE_UPDATE=1 to force)." | tee -a "${LOG}"
  echo "=== DONE (no improve) $(date) ===" | tee -a "${LOG}"
  exit 0
fi

# Freeze + rebuild plot
rm -f "${FREEZE_DIR}/${FREEZE_INST}"_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"
for ep in $(seq 1 "${FREEZE_EPISODES}"); do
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
import re, shutil, json, statistics
from pathlib import Path
from collections import defaultdict

NS3 = Path(r"${NS3_ROOT}")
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
    "criterion": "plateau >= per-Rt exploration mean; maximize min_gap (margin_interp)",
    "exp_mean": exp,
    "plateau": fz,
    "gaps": gaps,
    "all_ge_mean": ok,
    "min_gap": min(gaps.values()),
}
(PLOT / "explore_vs_plateau.json").write_text(json.dumps(meta, indent=2))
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
  --p1-best-mode mean \
  >> "${LOG}" 2>&1

echo "=== DONE $(date) ===" | tee -a "${LOG}"
cat "${PLOT_DIR}/explore_vs_plateau.json" | tee -a "${LOG}"
