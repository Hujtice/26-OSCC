#!/usr/bin/env python3
"""Build convergence_loss_iterations.csv from existing convergence_reward_iterations.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_REWARD_CSV = NS3_ROOT / "GOLD_Training_results" / "convergence_reward_iterations.csv"
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results" / "convergence_loss_iterations.csv"
BASELINE_DECAY = 0.95


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild loss convergence CSV from reward iterations")
    parser.add_argument("--reward-csv", type=Path, default=DEFAULT_REWARD_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--beta", type=float, default=BASELINE_DECAY)
    args = parser.parse_args()

    if not args.reward_csv.is_file():
        raise SystemExit(f"Missing reward csv: {args.reward_csv}")

    rows_out: list[dict[str, object]] = []
    with args.reward_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        baseline_by_key: dict[tuple[int, int], float] = {}
        for row in reader:
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            iteration = int(row["iteration"])
            reward = float(row["avg_reward"])
            key = (epoch, trace)
            baseline = reward if key not in baseline_by_key else (
                args.beta * baseline_by_key[key] + (1.0 - args.beta) * reward
            )
            baseline_by_key[key] = baseline
            advantage = reward - baseline
            rows_out.append(
                {
                    "epoch": epoch,
                    "trace": trace,
                    "iteration": iteration,
                    "surrogate_loss": -advantage,
                    "abs_advantage": abs(advantage),
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} rows to {args.out}")


if __name__ == "__main__":
    main()
