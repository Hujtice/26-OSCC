#!/usr/bin/env python3
"""Phase1-only per-Rt convergence: late episodes should reach run-best level."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


def load_episode_rt_means(data_dir: Path, prefix: str) -> dict[int, dict[int, float]]:
    pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
    out: dict[int, dict[int, float]] = defaultdict(dict)
    for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        m = pattern.search(reward_path.name)
        if not m:
            continue
        ep = int(m.group(1))
        by_rt: dict[int, list[float]] = defaultdict(list)
        with reward_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                by_rt[int(parts[1])].append(float(parts[4]))
        for rt, vals in by_rt.items():
            out[rt][ep] = float(np.mean(vals))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase1 per-Rt convergence (no Phase2)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="gold_table_mt")
    parser.add_argument("--total-eps", type=int, required=True)
    parser.add_argument("--early-start", type=int, default=5)
    parser.add_argument("--early-end", type=int, default=10)
    parser.add_argument("--late-start", type=int, default=None,
                        help="first late episode (default: total_eps-5)")
    parser.add_argument("--late-end", type=int, default=None,
                        help="last late episode (default: total_eps)")
    parser.add_argument("--optimal-ratio", type=float, default=0.90,
                        help="late must reach this fraction of run-best (0.90 for Phase1-only)")
    parser.add_argument("--main-rts", type=str, default="1,2,3,4,5,6")
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    late_start = args.late_start if args.late_start is not None else max(1, args.total_eps - 5)
    late_end = args.late_end if args.late_end is not None else args.total_eps
    main_rts = [int(x) for x in args.main_rts.split(",") if x.strip()]
    early_eps = list(range(args.early_start, args.early_end + 1))
    late_eps = list(range(late_start, late_end + 1))
    all_eps = list(range(1, args.total_eps + 1))

    data = load_episode_rt_means(args.data_dir, args.prefix)
    rows: list[dict[str, object]] = []
    passed_main = 0

    for rt in sorted(data.keys()):
        ep_map = data[rt]
        early_vals = [ep_map[e] for e in early_eps if e in ep_map]
        late_vals = [ep_map[e] for e in late_eps if e in ep_map]
        run_vals = [ep_map[e] for e in all_eps if e in ep_map]
        if not early_vals or not late_vals or not run_vals:
            continue

        early_mean = float(np.mean(early_vals))
        late_mean = float(np.mean(late_vals))
        run_best = float(max(run_vals))
        ratio = late_mean / run_best if run_best > 0 else 0.0
        reached = ratio >= args.optimal_ratio
        improved = late_mean > early_mean

        if rt in main_rts and reached:
            passed_main += 1

        rows.append({
            "rt": rt,
            "early_mean": early_mean,
            "late_mean": late_mean,
            "run_best": run_best,
            "late_to_best_ratio": ratio,
            "uplift": late_mean - early_mean,
            "improved": int(improved),
            "reached_optimal": int(reached),
            "n_early_eps": len(early_vals),
            "n_late_eps": len(late_vals),
        })

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                w.writeheader()
                w.writerows(rows)

    print(f"=== Phase1-only: late ep{late_start}-{late_end} vs run-best (ep1-{args.total_eps}) ===")
    print(f"{'Rt':>4} {'early':>7} {'late':>7} {'best':>7} {'ratio':>7} {'opt':>4}")
    for r in rows:
        if int(r["rt"]) > 15:
            continue
        print(
            f"{int(r['rt']):4d} {r['early_mean']:7.3f} {r['late_mean']:7.3f} "
            f"{r['run_best']:7.3f} {r['late_to_best_ratio']:6.1%} "
            f"{'Y' if r['reached_optimal'] else 'N':>4}"
        )

    n_main = len([r for r in rows if int(r["rt"]) in main_rts])
    print(f"\nMain Rt {main_rts} reached >= {args.optimal_ratio:.0%} of run-best: {passed_main}/{n_main}")
    if args.out_csv:
        print(f"Saved -> {args.out_csv}")

    if passed_main < n_main:
        print("FAIL: not all main Rt buckets reach run-best level in late Phase1.", file=sys.stderr)
        sys.exit(1)
    print("PASS: all main Rt buckets converged within Phase1.")
    sys.exit(0)


if __name__ == "__main__":
    main()
