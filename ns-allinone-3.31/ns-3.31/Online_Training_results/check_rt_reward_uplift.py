#!/usr/bin/env python3
"""Check per-Rt reward uplift: plateau episodes should beat early baseline."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


def load_episode_rt_means(data_dir: Path, prefix: str, ep_offset: int = 0) -> dict[int, dict[int, float]]:
    """Return {rt: {global_episode: mean_reward}}."""
    pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
    out: dict[int, dict[int, float]] = defaultdict(dict)
    for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        m = pattern.search(reward_path.name)
        if not m:
            continue
        global_ep = int(m.group(1)) + ep_offset
        by_rt: dict[int, list[float]] = defaultdict(list)
        with reward_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                by_rt[int(parts[1])].append(float(parts[4]))
        for rt, vals in by_rt.items():
            out[rt][global_ep] = float(np.mean(vals))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate per-Rt reward uplift after training")
    parser.add_argument("--v2-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results/table_train_v2")
    parser.add_argument("--phase2-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results/table_train_phase2")
    parser.add_argument("--v2-prefix", type=str, default="gold_table_AItrans_3")
    parser.add_argument("--phase2-prefix", type=str, default="gold_table_p2_AItrans_3")
    parser.add_argument("--phase1-eps", type=int, default=40)
    parser.add_argument("--early-start", type=int, default=5, help="first early episode (1-based)")
    parser.add_argument("--early-end", type=int, default=10, help="last early episode (1-based)")
    parser.add_argument("--plateau-start", type=int, default=41, help="first plateau episode (1-based)")
    parser.add_argument("--plateau-end", type=int, default=50, help="last plateau episode (1-based)")
    parser.add_argument("--optimal-ratio", type=float, default=0.95,
                        help="plateau must reach this fraction of Phase1 per-Rt best")
    parser.add_argument(
        "--p1-best-mode",
        type=str,
        default="max",
        choices=["max", "late", "p95", "same_trace"],
        help="Phase1 best: global max / late window / P95 / max on --p1-freeze-trace only",
    )
    parser.add_argument("--p1-late-window", type=int, default=15,
                        help="window size when --p1-best-mode=late (last N of Phase1)")
    parser.add_argument(
        "--p1-freeze-trace",
        type=int,
        default=-1,
        help="Trace id for same_trace mode (match AItrans_N in Phase1 filenames)",
    )
    parser.add_argument("--main-rts", type=str, default="1,2,3,4,5,6")
    parser.add_argument("--min-rt-samples", type=int, default=100)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    v2 = load_episode_rt_means(args.v2_dir, args.v2_prefix, ep_offset=0)
    p2 = load_episode_rt_means(args.phase2_dir, args.phase2_prefix, ep_offset=args.phase1_eps)

    # Episode -> trace id for same_trace mode
    ep_trace: dict[int, int] = {}
    if args.p1_best_mode == "same_trace":
        if args.p1_freeze_trace < 0:
            raise SystemExit("--p1-freeze-trace required for same_trace mode")
        pat = re.compile(rf"{re.escape(args.v2_prefix)}_ep(\d+)_.*AItrans_(\d+)")
        for reward_path in sorted(args.v2_dir.glob(f"{args.v2_prefix}_ep*_Frame-Rt-Reward.csv")):
            m = pat.search(reward_path.name)
            if m:
                ep_trace[int(m.group(1))] = int(m.group(2))

    merged: dict[int, dict[int, float]] = defaultdict(dict)
    for rt, eps in v2.items():
        merged[rt].update(eps)
    for rt, eps in p2.items():
        merged[rt].update(eps)

    main_rts = [int(x) for x in args.main_rts.split(",") if x.strip()]
    early_eps = list(range(args.early_start, args.early_end + 1))
    plateau_eps = list(range(args.plateau_start, args.plateau_end + 1))

    def phase1_best_of(vals: list[float], eps_sorted: list[int] | None = None) -> float:
        if args.p1_best_mode == "max":
            return float(np.max(vals))
        if args.p1_best_mode == "p95":
            return float(np.percentile(vals, 95))
        if args.p1_best_mode == "same_trace":
            assert eps_sorted is not None
            kept = [v for e, v in zip(eps_sorted, vals) if ep_trace.get(e) == args.p1_freeze_trace]
            if not kept:
                raise SystemExit(
                    f"No Phase1 episodes on AItrans_{args.p1_freeze_trace} for same_trace mode"
                )
            return float(np.max(kept))
        # late: max over last W Phase1 episodes (chronological order of list)
        w = max(1, min(args.p1_late_window, len(vals)))
        return float(np.max(vals[-w:]))

    rows: list[dict[str, object]] = []
    passed_main = 0
    for rt in sorted(merged.keys()):
        ep_map = merged[rt]
        early_vals = [ep_map[e] for e in early_eps if e in ep_map]
        plateau_vals = [ep_map[e] for e in plateau_eps if e in ep_map]
        phase1_eps_sorted = sorted(e for e in range(1, args.phase1_eps + 1) if e in ep_map)
        phase1_vals = [ep_map[e] for e in phase1_eps_sorted]
        if not early_vals or not plateau_vals or not phase1_vals:
            continue
        early_mean = float(np.mean(early_vals))
        plateau_mean = float(np.mean(plateau_vals))
        phase1_best = phase1_best_of(phase1_vals, phase1_eps_sorted)
        plateau_std = float(np.std(plateau_vals))
        uplift = plateau_mean - early_mean
        gap_to_best = plateau_mean - phase1_best
        optimal_ratio = plateau_mean / phase1_best if phase1_best > 0 else 0.0
        improved = uplift > 0.0
        reached_optimal = plateau_mean >= phase1_best * args.optimal_ratio
        rows.append(
            {
                "rt": rt,
                "early_mean": early_mean,
                "phase1_best": phase1_best,
                "p1_best_mode": args.p1_best_mode,
                "plateau_mean": plateau_mean,
                "plateau_std": plateau_std,
                "uplift": uplift,
                "gap_to_best": gap_to_best,
                "optimal_ratio": optimal_ratio,
                "improved": int(improved),
                "reached_optimal": int(reached_optimal),
                "n_early_eps": len(early_vals),
                "n_plateau_eps": len(plateau_vals),
            }
        )
        if rt in main_rts and reached_optimal:
            passed_main += 1

    out_csv = args.out_csv or (args.v2_dir.parent / "table_train_combined" / "rt_reward_uplift_check.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    total_improved = sum(int(r["improved"]) for r in rows)
    total_optimal = sum(int(r["reached_optimal"]) for r in rows)
    mode_desc = args.p1_best_mode
    if args.p1_best_mode == "late":
        mode_desc = f"late{args.p1_late_window}"
    elif args.p1_best_mode == "same_trace":
        mode_desc = f"same_trace(AItrans_{args.p1_freeze_trace})"
    print(f"=== Per-Rt reward: plateau ep{args.plateau_start}-{args.plateau_end} "
          f"vs Phase1 best ({mode_desc}, ep1-{args.phase1_eps}) ===")
    print(f"{'Rt':>3} {'P1best':>8} {'plateau':>8} {'ratio':>7} {'opt':>4}")
    for r in rows:
        if int(r["rt"]) > 15:
            continue
        mark = "Y" if r["reached_optimal"] else "N"
        print(f"{int(r['rt']):3d} {r['phase1_best']:8.3f} {r['plateau_mean']:8.3f} "
              f"{float(r['optimal_ratio']):7.3f} {mark:>4}")

    print(f"\nPlateau reached >= {args.optimal_ratio:.0%} of Phase1 best: {total_optimal}/{len(rows)}")
    print(f"Main Rt {main_rts} reached optimal: {passed_main}/{len(main_rts)}")
    print(f"(legacy early uplift: {total_improved}/{len(rows)})")
    print(f"Saved -> {out_csv}")

    if passed_main < len(main_rts):
        print("FAIL: not all main Rt buckets reach Phase1-best level at plateau.", file=sys.stderr)
        sys.exit(1)
    print("PASS: all main Rt buckets reach per-Rt optimal at plateau.")


if __name__ == "__main__":
    main()
