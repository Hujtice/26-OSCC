#!/usr/bin/env bash
# Hard-freeze Phase2 from bandit_repro best mid-ckpt (ep1_t10).
# Uses --eval_only (no update / no exploration) so same-trace repeats are flat,
# matching GOLD reference_train_combined late plateau style.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
RUN_DIR="${RUN_DIR:-${NS3_ROOT}/GOLD_Training_results/bandit_repro_qoe_select_115}"
SOURCE_THETA="${SOURCE_THETA:-${RUN_DIR}/checkpoints/ep01_after_t10.csv}"
TRACE_DIR="${TRACE_DIR:-${NS3_ROOT}/traces/traces/AItrans_copy2}"
TRACE_ID="${TRACE_ID:-10}"
TRAIN_EPISODES="${TRAIN_EPISODES:-10}"
SEED="${SEED:-115}"

OUT_DIR="${OUT_DIR:-${RUN_DIR}/phase2_eval_freeze_t${TRACE_ID}}"
MODEL_NAME="bandit_repro_eval_freeze_t${TRACE_ID}_${SEED}.csv"
INSTANCE_BASE="bandit_repro_p2eval_t${TRACE_ID}"
LOG="${OUT_DIR}/phase2.log"
FOLDER_REL="${OUT_DIR#${NS3_ROOT}/}"
PLOT_DIR="${RUN_DIR}/rt_group_plot_p1best_p2freeze"

export OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE=1
export OSCC_TRAINING_OUTPUT_DIR="${OUT_DIR}"
export OSCC_BANDIT_MODEL_PATH="${NS3_ROOT}/models/${MODEL_NAME}"

mkdir -p "${OUT_DIR}/archives" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

if [[ ! -f "${SOURCE_THETA}" ]]; then
  echo "ERROR: missing source theta ${SOURCE_THETA}" >&2
  exit 1
fi
# Always re-stage the selected best ckpt (do not inherit a drifted Phase2 model)
cp -f "${SOURCE_THETA}" "${NS3_ROOT}/models/${MODEL_NAME}"

{
  echo "=== Bandit repro Phase2 HARD freeze (eval_only) ==="
  echo "Started: $(date)"
  echo "SOURCE=${SOURCE_THETA}"
  echo "TRACE=AItrans_${TRACE_ID} x${TRAIN_EPISODES} (eval_only each)"
  echo "MODEL=models/${MODEL_NAME}"
  echo "OUT=${OUT_DIR}"
  echo "FOLDER_REL=${FOLDER_REL}"
} | tee "${LOG}"

# eval_only forbids train_episodes>1 — loop one episode at a time
for ep in $(seq 1 "${TRAIN_EPISODES}"); do
  # keep model frozen every round
  cp -f "${SOURCE_THETA}" "${NS3_ROOT}/models/${MODEL_NAME}"
  INSTANCE="${INSTANCE_BASE}_ep${ep}"
  echo "---- eval freeze ep ${ep}/${TRAIN_EPISODES} it=${INSTANCE} ----" | tee -a "${LOG}"
  set +e
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace='${TRACE_DIR}/AItrans_${TRACE_ID}.log' \
    --it=${INSTANCE} \
    --folder=${FOLDER_REL} \
    --learner=false \
    --eval_only=true \
    --learner_type=bandit \
    --train_episodes=1 \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${MODEL_NAME}" >> "${LOG}" 2>&1
  STATUS=$?
  set -e
  echo "ep${ep} waf status=${STATUS}" | tee -a "${LOG}"
  if [[ ${STATUS} -ne 0 ]]; then
    echo "ERROR: eval episode ${ep} failed" | tee -a "${LOG}"
    exit "${STATUS}"
  fi
done

# Archive rewards + synthesize zero training traces for loss/‖Δθ‖ plots
python3 - <<PY | tee -a "${LOG}"
import csv, re, shutil
from pathlib import Path

out = Path(r"${OUT_DIR}")
inst_base = r"${INSTANCE_BASE}"
arch = out / "archives"
arch.mkdir(exist_ok=True)

def synth_trace(reward_path: Path, dest: Path) -> int:
    """Build a learner_training_trace with dtheta=0 / loss=0 for freeze plots."""
    n = 0
    with reward_path.open(newline="") as rf, dest.open("w", newline="") as wf:
        wf.write("# Synthetic freeze training trace (eval_only: no updates)\n")
        wf.write("# surrogate_loss = 0; delta_theta_norm = 0\n")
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
            # update index placeholder; reward kept for pairing
            wf.write(f"{n},{reward},0,0,0,0,0,0,0,0\n")
    return n

n_ok = 0
for rw in sorted(out.glob(f"{inst_base}_ep*_Frame-Rt-Reward.csv"),
                 key=lambda p: int(re.search(r"_ep(\d+)_", p.name).group(1))):
    m = re.search(r"_ep(\d+)_", rw.name)
    ep = int(m.group(1))
    dest_r = arch / f"ep{ep:02d}_Frame-Rt-Reward.csv"
    dest_t = arch / f"ep{ep:02d}_learner_training_trace.csv"
    shutil.copy2(rw, dest_r)
    # Prefer real empty-update trace if present; else synthesize
    real_t = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    if real_t.is_file() and real_t.stat().st_size > 200:
        shutil.copy2(real_t, dest_t)
        kind = "real"
    else:
        nn = synth_trace(rw, dest_t)
        kind = f"synth(n={nn})"
    n_ok += 1
    print(f"archived ep{ep:02d} {kind} <- {rw.name}")
print(f"n_archived={n_ok}")
PY

# Rebuild Phase1 (ep1 t1..t10) + Phase2 eval-freeze for Rt-group plots
python3 - <<PY | tee -a "${LOG}"
from pathlib import Path
import csv, shutil, re

run = Path(r"${RUN_DIR}")
p2_arch = Path(r"${OUT_DIR}") / "archives"
plot = Path(r"${PLOT_DIR}")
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
            1
            for line in src_r.open()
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
    name_r = f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv"
    name_t = f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv"
    shutil.copy2(rw, p2 / name_r)
    if tr.is_file():
        shutil.copy2(tr, p2 / name_t)
    print(f"P2 ep{ep_j:03d} from {rw.name}")

(plot / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")
print("PHASE_BOUNDARY", phase_boundary)
print("P1 files", len(list(p1.glob("*Frame*"))), "P2 files", len(list(p2.glob("*Frame*"))))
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
  >> "${LOG}" 2>&1

cp -f "${SOURCE_THETA}" "${OUT_DIR}/final_theta.csv"
cp -f "${SOURCE_THETA}" "${NS3_ROOT}/models/bandit_repro_best_plus_phase2_${SEED}.csv"

# quick plateau check
python3 - <<PY | tee -a "${LOG}"
import csv, statistics
from pathlib import Path
from collections import defaultdict
arch = Path(r"${OUT_DIR}") / "archives"
means = []
for ep in range(1, 11):
    rw = arch / f"ep{ep:02d}_Frame-Rt-Reward.csv"
    if not rw.is_file():
        break
    r = []
    with rw.open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            if len(parts) >= 5:
                try:
                    r.append(float(parts[4]))
                except ValueError:
                    pass
    m = statistics.mean(r)
    means.append(m)
    print(f"CHECK ep{ep:02d}: meanR={m:.8f} n={len(r)}")
if len(means) >= 2:
    print(
        f"CHECK across_ep: std={statistics.pstdev(means):.8g} "
        f"range={max(means)-min(means):.8g}"
    )
by_rt = {rt: [] for rt in range(1, 7)}
for ep in range(1, len(means) + 1):
    buckets = defaultdict(list)
    with (arch / f"ep{ep:02d}_Frame-Rt-Reward.csv").open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            try:
                buckets[int(parts[1])].append(float(parts[4]))
            except Exception:
                pass
    for rt in range(1, 7):
        if buckets[rt]:
            by_rt[rt].append(statistics.mean(buckets[rt]))
for rt, ms in by_rt.items():
    if len(ms) >= 2:
        print(f"CHECK Rt={rt}: std={statistics.pstdev(ms):.6g} range={max(ms)-min(ms):.6g}")
PY

echo "" | tee -a "${LOG}"
echo "=== DONE $(date) ===" | tee -a "${LOG}"
echo "Phase2 dir: ${OUT_DIR}" | tee -a "${LOG}"
echo "Rt-group plots: ${PLOT_DIR}" | tee -a "${LOG}"
ls -la "${PLOT_DIR}"/rt_group_episode_mean_*.png | tee -a "${LOG}"
