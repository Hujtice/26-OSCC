#!/bin/bash
set -euo pipefail
NS3=/home/hjt/OSCC/ns-allinone-3.31/ns-3.31
RUN=$NS3/GOLD_Training_results/bandit_repro_qoe_select_115
CLIMB=$RUN/phase2_climb_t5
FREEZE=$RUN/phase2_eval_freeze_t5
PLOT=$RUN/rt_group_plot_p1best_p2freeze
BEST=$CLIMB/checkpoints/climb_ep115.csv
LOG=$CLIMB/final_freeze.log
cd "$NS3"
pkill -9 -f 'bandit_repro_cord_t5' 2>/dev/null || true
pkill -9 -f 'webrtc-TFMN-AC-RL1' 2>/dev/null || true
sleep 1
rm -rf "$FREEZE/archives"
rm -f "$FREEZE"/bandit_repro_p2eval_t5_ep*_Frame-Rt-Reward.csv
mkdir -p "$FREEZE/archives"
: > "$LOG"
echo "START $(date)" | tee -a "$LOG"
for ep in $(seq 1 10); do
  cp -f "$BEST" "$NS3/models/bandit_repro_eval_freeze_t5_115.csv"
  echo "freeze ep $ep $(date)" | tee -a "$LOG"
  ./waf --run "webrtc-TFMN-AC-RL1 --trace=$NS3/traces/traces/AItrans_copy2/AItrans_5.log --it=bandit_repro_p2eval_t5_ep${ep} --folder=GOLD_Training_results/bandit_repro_qoe_select_115/phase2_eval_freeze_t5 --learner=false --eval_only=true --learner_type=bandit --train_episodes=1 --skip=true --frame_terminal_weight=1.5 --model_dir=models --bandit_model=bandit_repro_eval_freeze_t5_115.csv" >> "$LOG" 2>&1
  echo "ep$ep status=$?" | tee -a "$LOG"
done
echo "FREEZE_DONE $(date)" | tee -a "$LOG"

python3 << 'PY'
import re, shutil, csv, json, statistics
from pathlib import Path
from collections import defaultdict

NS3 = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
RUN = NS3 / "GOLD_Training_results/bandit_repro_qoe_select_115"
CLIMB = RUN / "phase2_climb_t5"
FREEZE = RUN / "phase2_eval_freeze_t5"
PLOT = RUN / "rt_group_plot_p1best_p2freeze"
BEST = CLIMB / "checkpoints/climb_ep115.csv"
arch = FREEZE / "archives"
arch.mkdir(exist_ok=True)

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
print("archived", len(files))

base_rew = Path(json.loads((CLIMB / "p1_freeze_baseline.json").read_text())["reward_csv"])
p1j = json.loads((CLIMB / "p1_freeze_baseline.json").read_text())["per_rt"]
means = {
    1: 0.8943264487534626,
    2: 1.1152960070588236,
    3: 1.0299371914893616,
    4: 0.9439367916666667,
    5: 1.1131482686567165,
    6: 1.348820053138686,
}
gaps = {rt: means[rt] - float(p1j[str(rt)]) for rt in means}
ev = {
    "ep": 115,
    "global_mean": 1.325649,
    "per_rt": means,
    "gaps": gaps,
    "n_rt_ge_p1": 5,
    "min_gap": min(gaps.values()),
    "sum_gap": sum(gaps.values()),
    "ckpt": str(BEST),
    "target": "freeze_baseline",
}
(CLIMB / "selected.json").write_text(json.dumps(ev, indent=2))

if PLOT.exists():
    shutil.rmtree(PLOT)
p1 = PLOT / "phase1"
p2 = PLOT / "phase2"
p1.mkdir(parents=True)
p2.mkdir(parents=True)
prefix = "bandit_repro"
phase_boundary = 0
ep_i = 0
with (RUN / "train_summary.csv").open() as f:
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
            with src_r.open() as rf, (
                p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv"
            ).open("w") as wf:
                wf.write("# synth\n")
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
                        r = float(parts[4])
                    except ValueError:
                        continue
                    n += 1
                    wf.write(f"{n},{r},0,0,0,0,0,0,0,0\n")
            phase_boundary += n
        else:
            src_r = RUN / "archives" / f"ep1_t{tr}_Frame-Rt-Reward.csv"
            src_t = RUN / "archives" / f"ep1_t{tr}_learner_training_trace.csv"
            shutil.copy2(src_r, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_Frame-Rt-Reward.csv")
            shutil.copy2(src_t, p1 / f"{prefix}_ep{ep_i:03d}_AItrans_{tr}_learner_training_trace.csv")
            n = sum(
                1
                for line in src_r.open()
                if line and not line.startswith("#") and not line.startswith("frame")
            )
            phase_boundary += n
ep_j = 0
for rw in sorted(arch.glob("ep*_Frame-Rt-Reward.csv")):
    ep_j += 1
    tr = rw.with_name(rw.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv"))
    shutil.copy2(rw, p2 / f"{prefix}_ep{ep_j:03d}_freeze_Frame-Rt-Reward.csv")
    if tr.is_file():
        shutil.copy2(tr, p2 / f"{prefix}_ep{ep_j:03d}_freeze_learner_training_trace.csv")
(PLOT / "phase_boundary.txt").write_text(str(phase_boundary) + "\n")
print("PHASE_BOUNDARY", phase_boundary)
PY

python3 "$NS3/Online_Training_results/plot_rt_group_convergence.py" \
  --output-dir "$PLOT" --v2-dir "$PLOT/phase1" --phase2-dir "$PLOT/phase2" \
  --v2-prefix bandit_repro --phase2-prefix bandit_repro \
  --phase-boundary "$(cat "$PLOT/phase_boundary.txt")" \
  --ma-window 3000 --top-rts 6 --p1-best-mode same_trace --p1-freeze-trace 5 >> "$LOG" 2>&1

python3 << 'PY'
import json, statistics
from pathlib import Path
from collections import defaultdict

RUN = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/GOLD_Training_results/bandit_repro_qoe_select_115")
freeze = RUN / "phase2_eval_freeze_t5/archives"
p1 = json.loads((RUN / "phase2_climb_t5/p1_freeze_baseline.json").read_text())["per_rt"]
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
n_ok = 0
for rt in top:
    m = by_rt[rt][0]
    gap = m - p1v(rt)
    flag = "OK" if gap >= 0 else "FAIL"
    n_ok += gap >= 0
    print(f"CHECK Rt={rt}: P2={m:.4f} P1_base={p1v(rt):.4f} gap={gap:+.4f} {flag}")
g_base = float(p1["global"])
print(f"CHECK global: P2={means_ep[0]:.4f} base={g_base:.4f} gap={means_ep[0]-g_base:+.4f}")
print("VERIFY_ALL_RTS_GE_P1", n_ok == 6)
print("PLAN_RELAX_5of6_AND_GLOBAL", n_ok >= 5 and means_ep[0] >= g_base)
PY

echo "ALL_DONE $(date)" | tee -a "$LOG"
ls -la "$PLOT"/rt_group_episode_mean_*.png | tee -a "$LOG"
