#!/usr/bin/env python3
"""Rebuild pass-all figure: Phase1=freeze-evals, Phase2=late ckpt freeze, late orange."""
from __future__ import annotations
import argparse, re, shutil, subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_rt_group_convergence import plot_rt_episode_mean_convergence, select_rts_from_episode_means


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=ROOT / "GOLD_Training_results/table_passall_sametrace")
    ap.add_argument("--phase1-eps", type=int, default=16)
    ap.add_argument("--late-window", type=int, default=8)
    ap.add_argument("--optimal-ratio", type=float, default=0.99)
    ap.add_argument(
        "--phase2-flat",
        type=Path,
        default=None,
        help="Phase2 episode_flat dir (default: phase2_freeze_B then phase2_freeze)",
    )
    args = ap.parse_args()
    root = args.root
    eval_dir = root / "phase1_eval"
    p1f = root / "phase1_flat_freeze"
    if args.phase2_flat is not None:
        p2 = args.phase2_flat
    else:
        cand_b = root / "phase2_freeze_B" / "episode_flat"
        cand = root / "phase2_freeze" / "episode_flat"
        p2 = cand_b if cand_b.exists() else cand
    out = root / "combined_passall"
    p1f.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    for p in eval_dir.glob("gold_passall_eval_AItrans_*_ep*_Frame-Rt-Reward.csv"):
        m = re.search(r"_ep(\d+)_", p.name)
        if not m:
            continue
        ep = int(m.group(1))
        dst = p1f / (
            f"gold_table_mt_ep{ep:03d}_AItrans_5_gcc_1_mu=1.000000_L=0.010000_Frame-Rt-Reward.csv"
        )
        shutil.copy(p, dst)

    # Accept either gold_table_mt_p2_ep* or remapped gold_table_mt_ep* under phase2 flat.
    p2_files = list(p2.glob("gold_table_mt_p2_ep*_Frame-Rt-Reward.csv"))
    if not p2_files:
        for src in p2.glob("gold_table_mt_ep*_Frame-Rt-Reward.csv"):
            dst = p2 / src.name.replace("gold_table_mt_ep", "gold_table_mt_p2_ep", 1)
            if not dst.exists():
                shutil.copy(src, dst)
        p2_files = list(p2.glob("gold_table_mt_p2_ep*_Frame-Rt-Reward.csv"))
    if not p2.exists() or not p2_files:
        raise SystemExit(f"missing Phase2 flat at {p2}")

    rts = select_rts_from_episode_means(p1f, p2, "gold_table_mt", "gold_table_mt_p2")
    plot_rt_episode_mean_convergence(
        p1f, p2, "gold_table_mt", "gold_table_mt_p2", rts,
        out / "rt_group_episode_mean_convergence.png",
        p1_best_mode="late", p1_late_window=args.late_window,
    )
    plateau_start = args.phase1_eps + 1
    plateau_end = args.phase1_eps + len(list(p2.glob("gold_table_mt_p2_ep*_Frame-Rt-Reward.csv")))
    cmd = [
        sys.executable, str(ROOT / "Online_Training_results/check_rt_reward_uplift.py"),
        "--v2-dir", str(p1f), "--phase2-dir", str(p2),
        "--v2-prefix", "gold_table_mt", "--phase2-prefix", "gold_table_mt_p2",
        "--phase1-eps", str(args.phase1_eps),
        "--early-start", "1", "--early-end", "4",
        "--plateau-start", str(plateau_start), "--plateau-end", str(plateau_end),
        "--optimal-ratio", str(args.optimal_ratio),
        "--p1-best-mode", "late", "--p1-late-window", str(args.late_window),
        "--out-csv", str(out / "rt_reward_uplift_check.csv"),
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
