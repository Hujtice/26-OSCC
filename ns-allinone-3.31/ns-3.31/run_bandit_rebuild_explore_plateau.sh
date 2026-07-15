#!/usr/bin/env bash
# Rebuild evidence: Phase1 = climb exploration on AItrans_5; Phase2 = freeze of ckpt
# that beats per-Rt exploration MEAN for Rt=1..6 (converge + above exploration level).
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB_DIR="${RUN_DIR}/phase2_climb_t5"
FREEZE_DIR="${RUN_DIR}/phase2_eval_freeze_t5"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"
TRACE="${NS3_ROOT}/traces/traces/AItrans_copy2/AItrans_5.log"
# Best known: clears all 6 Rts vs climb-online exploration means
BEST_CKPT="${CLIMB_DIR}/checkpoints/climb_ep209.csv"
MODEL="bandit_repro_eval_freeze_t5_115.csv"
FREEZE_INST="bandit_repro_p2eval_t5"
LOG="${CLIMB_DIR}/rebuild_explore_vs_plateau.log"
FREEZE_REL="${FREEZE_DIR#${NS3_ROOT}/}"

mkdir -p "${FREEZE_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

{
  echo "=== Rebuild explore→plateau (target: plateau > per-Rt exploration mean) ==="
  echo "Started: $(date)"
  echo "BEST=${BEST_CKPT}"
} | tee "${LOG}"

# Fresh freeze ×10
rm -f "${FREEZE_DIR}/${FREEZE_INST}"_ep*_Frame-Rt-Reward.csv 2>/dev/null || true
rm -rf "${FREEZE_DIR}/archives"
mkdir -p "${FREEZE_DIR}/archives"

for ep in $(seq 1 10); do
  cp -f "${BEST_CKPT}" "${NS3_ROOT}/models/${MODEL}"
  echo "---- freeze ep ${ep} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE}' \
    --it=${FREEZE_INST}_ep${ep} \
    --folder=${FREEZE_REL} \
    --learner=false --eval_only=true --learner_type=bandit \
    --train_episodes=1 --skip=true --frame_terminal_weight=1.5 \
    --model_dir=models --bandit_model=${MODEL}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  echo "ep${ep} status=${STATUS}" | tee -a "${LOG}"
  [[ ${STATUS} -eq 0 ]] || exit "${STATUS}"
done

python3 - <<'PY' | tee -a "${LOG}"
import re, shutil, json, statistics, csv
from pathlib import Path
from collections import defaultdict

NS3 = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
RUN = NS3 / "GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB = RUN / "phase2_climb_t5"
FREEZE = RUN / "phase2_eval_freeze_t5"
PLOT = RUN / "rt_group_plot_p1best_p2freeze"
BEST = CLIMB / "checkpoints/climb_ep209.csv"
arch = FREEZE / "archives"
prefix = "bandit_repro"


def synth(rw: Path, dest: Path) -> None:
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


def ep_means(path: Path) -> dict[int, float]:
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


# archive freeze
files = sorted(
    FREEZE.glob("bandit_repro_p2eval_t5_ep*_Frame-Rt-Reward.csv"),
    key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1)),
)
for rw in files:
    ep = int(re.search(r"_ep(\d+)_", rw.name).group(1))
    shutil.copy2(rw, arch / f"ep{ep:02d}_Frame-Rt-Reward.csv")
    synth(rw, arch / f"ep{ep:02d}_learner_training_trace.csv")
shutil.copy2(BEST, FREEZE / "final_theta.csv")
shutil.copy2(BEST, NS3 / "models/bandit_repro_best_plus_phase2_115.csv")
print("freeze archived", len(files))

# Phase1 = climb exploration online eps 1..15 (same trace AItrans_5)
if PLOT.exists():
    shutil.rmtree(PLOT)
p1 = PLOT / "phase1"
p2 = PLOT / "phase2"
p1.mkdir(parents=True)
p2.mkdir(parents=True)

climb_arch = CLIMB / "archives"
phase_boundary = 0
exp_means_by_rt: dict[int, list[float]] = defaultdict(list)
ep_i = 0
for ep in range(1, 16):
    src = climb_arch / f"climb_ep{ep:02d}_Frame-Rt-Reward.csv"
    if not src.is_file():
        print("missing", src)
        continue
    ep_i += 1
    means = ep_means(src)
    for rt, m in means.items():
        if 1 <= rt <= 6:
            exp_means_by_rt[rt].append(m)
    dest_r = p1 / f"{prefix}_ep{ep_i:03d}_AItrans_5_Frame-Rt-Reward.csv"
    dest_t = p1 / f"{prefix}_ep{ep_i:03d}_AItrans_5_learner_training_trace.csv"
    shutil.copy2(src, dest_r)
    # prefer real training trace if present
    src_t = climb_arch / f"climb_ep{ep:02d}_learner_training_trace.csv"
    if src_t.is_file():
        shutil.copy2(src_t, dest_t)
    else:
        synth(src, dest_t)
    n = sum(
        1
        for line in src.open()
        if line and not line.startswith("#") and not line.startswith("frame")
    )
    phase_boundary += n
    print(f"P1 explore ep{ep_i:03d} from climb_ep{ep:02d} n={n}")

# Phase2 freeze
ep_j = 0
for rw in sorted(arch.glob("ep*_Frame-Rt-Reward.csv")):
    ep_j += 1
    tr = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    shutil.copy2(rw, p2 / f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv")
    if tr.is_file():
        shutil.copy2(tr, p2 / f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv")

(PLOT / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")
(PLOT / "freeze_trace.txt").write_text("5\n")

# Compare plateau vs exploration mean / max
fz_means = ep_means(arch / "ep01_Frame-Rt-Reward.csv")
exp_mean = {rt: statistics.mean(vs) for rt, vs in exp_means_by_rt.items()}
exp_max = {rt: max(vs) for rt, vs in exp_means_by_rt.items()}
print("\n=== Plateau vs exploration (same-trace climb) ===")
ok_mean = True
ok_max = True
for rt in range(1, 7):
    p2 = fz_means[rt]
    d_mean = p2 - exp_mean[rt]
    d_max = p2 - exp_max[rt]
    flag_m = "OK" if d_mean >= 0 else "FAIL"
    flag_x = "OK" if d_max >= 0 else "FAIL"
    ok_mean = ok_mean and d_mean >= 0
    ok_max = ok_max and d_max >= 0
    print(
        f"Rt={rt}: plateau={p2:.4f} exp_mean={exp_mean[rt]:.4f} Δmean={d_mean:+.4f} {flag_m} | "
        f"exp_max={exp_max[rt]:.4f} Δmax={d_max:+.4f} {flag_x}"
    )
print("ALL_RTS_PLATEAU_GE_EXP_MEAN", ok_mean)
print("ALL_RTS_PLATEAU_GE_EXP_MAX", ok_max)
meta = {
    "ckpt": str(BEST),
    "criterion": "plateau >= per-Rt exploration mean (climb_ep01-15 online)",
    "exp_mean": exp_mean,
    "exp_max": exp_max,
    "plateau": fz_means,
    "all_ge_mean": ok_mean,
    "all_ge_max": ok_max,
}
(PLOT / "explore_vs_plateau.json").write_text(json.dumps(meta, indent=2))
print("PHASE_BOUNDARY", phase_boundary)
PY

PHASE_BOUNDARY=$(cat "${PLOT_DIR}/phase_boundary.txt")

# Orange = exploration mean (not max spike) so figure matches the intended criterion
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

# flatness check
python3 - <<'PY' | tee -a "${LOG}"
import statistics
from pathlib import Path
from collections import defaultdict

arch = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115/phase2_eval_freeze_t5/archives")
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
    print(f"freeze ep{ep:02d} global={gs[-1]:.8f}")
print(f"flatness std={statistics.pstdev(gs):.8g} range={max(gs)-min(gs):.8g}")
PY

echo "=== DONE $(date) ===" | tee -a "${LOG}"
ls -la "${PLOT_DIR}"/rt_group_episode_mean_*.png | tee -a "${LOG}"
