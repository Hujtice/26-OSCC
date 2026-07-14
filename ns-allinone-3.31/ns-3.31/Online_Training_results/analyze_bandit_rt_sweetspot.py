#!/usr/bin/env python3
"""Summarize per-Rt reward / occupancy for frozen Bandit multi-trace eval."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def analyze_file(path: Path) -> dict[int, dict[str, float]]:
    by_rt: dict[int, list[float]] = defaultdict(list)
    with path.open() as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            by_rt[int(parts[1])].append(float(parts[4]))
    total = sum(len(v) for v in by_rt.values())
    out: dict[int, dict[str, float]] = {}
    for rt, vals in by_rt.items():
        out[rt] = {
            "n": float(len(vals)),
            "occ": len(vals) / total if total else 0.0,
            "mean_reward": float(np.mean(vals)),
            "std_reward": float(np.std(vals)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--main-rts", type=str, default="1,2,3,4,5,6")
    args = parser.parse_args()
    main_rts = [int(x) for x in args.main_rts.split(",") if x.strip()]

    pat = re.compile(r"bandit_sweet_t(\d+)_.*Frame-Rt-Reward\.csv$")
    rows: list[dict[str, object]] = []
    print("=== Frozen Bandit per-Rt reward (eval_only) ===")
    print(f"{'trace':>6} {'bestRt':>6} {'bestR':>7}  " + " ".join(f"R{rt:>5}" for rt in main_rts))

    best_rt_votes: dict[int, int] = defaultdict(int)
    for path in sorted(args.data_dir.glob("bandit_sweet_t*_Frame-Rt-Reward.csv")):
        m = pat.search(path.name)
        if not m:
            continue
        trace = int(m.group(1))
        stats = analyze_file(path)
        if not stats:
            continue
        # Best among main Rts with enough samples
        cand = {
            rt: stats[rt]["mean_reward"]
            for rt in main_rts
            if rt in stats and stats[rt]["n"] >= 50
        }
        if not cand:
            continue
        best_rt = max(cand, key=cand.get)
        best_rt_votes[best_rt] += 1
        rw = [f"{cand.get(rt, float('nan')):6.3f}" for rt in main_rts]
        print(f"{trace:6d} {best_rt:6d} {cand[best_rt]:7.3f}  " + " ".join(rw))
        for rt in sorted(stats.keys()):
            s = stats[rt]
            rows.append(
                {
                    "trace": trace,
                    "rt": rt,
                    "n": int(s["n"]),
                    "occupancy": s["occ"],
                    "mean_reward": s["mean_reward"],
                    "std_reward": s["std_reward"],
                    "is_best_main": int(rt == best_rt),
                }
            )

    print("\nVotes for highest mean reward among Rt 1-6:")
    for rt in main_rts:
        print(f"  Rt={rt}: {best_rt_votes[rt]} traces")

    # Cross-trace mean for each Rt
    by_rt: dict[int, list[float]] = defaultdict(list)
    by_occ: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if int(r["rt"]) in main_rts and int(r["n"]) >= 50:
            by_rt[int(r["rt"])].append(float(r["mean_reward"]))
            by_occ[int(r["rt"])].append(float(r["occupancy"]))
    print("\nCross-trace mean reward / occupancy (Rt 1-6):")
    print(f"{'Rt':>4} {'mean_rw':>8} {'mean_occ':>9}")
    for rt in main_rts:
        if not by_rt[rt]:
            continue
        print(f"{rt:4d} {np.mean(by_rt[rt]):8.3f} {np.mean(by_occ[rt])*100:8.1f}%")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["trace", "rt", "n", "occupancy", "mean_reward", "std_reward", "is_best_main"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {args.out_csv}")


if __name__ == "__main__":
    main()
