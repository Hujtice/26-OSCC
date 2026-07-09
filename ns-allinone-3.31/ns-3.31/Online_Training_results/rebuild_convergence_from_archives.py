#!/usr/bin/env python3
"""Rebuild convergence_reward_iterations.csv from per-epoch archived Frame-Rt-Reward files."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


def read_updates(model_path: Path) -> int:
    with model_path.open() as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    for i, line in enumerate(lines):
        if line == "baseline,update_count" and i + 1 < len(lines):
            return int(float(lines[i + 1].split(",")[1]))
    return 0


def load_rewards(path: Path) -> list[float]:
    rewards: list[float] = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "frame_id":
                continue
            try:
                rewards.append(float(row[4]))
            except (ValueError, IndexError):
                continue
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--trace", type=int, default=2)
    args = parser.parse_args()

    iter_csv = args.out_dir / "convergence_reward_iterations.csv"
    summary_csv = args.out_dir / "convergence_trace_summary.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted(
        args.archive_dir.glob("epoch_*_Frame-Rt-Reward.csv"),
        key=lambda p: int(re.search(r"epoch_(\d+)", p.name).group(1)),
    )
    if not archives:
        raise SystemExit(f"No archived reward files in {args.archive_dir}")

    with iter_csv.open("w", newline="") as f_iter, summary_csv.open("w", newline="") as f_sum:
        iter_writer = csv.DictWriter(f_iter, fieldnames=["epoch", "trace", "iteration", "avg_reward"])
        sum_writer = csv.DictWriter(
            f_sum,
            fieldnames=[
                "epoch",
                "trace",
                "start_updates",
                "end_updates",
                "n_rt_groups",
                "mean_avg_reward",
                "baseline",
                "theta_norm",
            ],
        )
        iter_writer.writeheader()
        sum_writer.writeheader()

        prev_updates = 0
        for archive in archives:
            epoch = int(re.search(r"epoch_(\d+)", archive.name).group(1))
            ckpt = args.checkpoint_dir / f"epoch_{epoch}.csv"
            end_updates = read_updates(ckpt) if ckpt.is_file() else prev_updates
            rewards = load_rewards(archive)
            if not rewards:
                continue
            span = max(end_updates - prev_updates, 1)
            mean_reward = sum(rewards) / len(rewards)
            sum_writer.writerow(
                {
                    "epoch": epoch,
                    "trace": args.trace,
                    "start_updates": prev_updates,
                    "end_updates": end_updates,
                    "n_rt_groups": len(rewards),
                    "mean_avg_reward": mean_reward,
                    "baseline": "",
                    "theta_norm": "",
                }
            )
            for idx, reward in enumerate(rewards):
                iteration = prev_updates + int(round((idx + 1) * span / len(rewards)))
                iter_writer.writerow(
                    {
                        "epoch": epoch,
                        "trace": args.trace,
                        "iteration": iteration,
                        "avg_reward": reward,
                    }
                )
            prev_updates = end_updates

    print(f"Rebuilt: {iter_csv}")
    print(f"Rebuilt: {summary_csv}")


if __name__ == "__main__":
    main()
