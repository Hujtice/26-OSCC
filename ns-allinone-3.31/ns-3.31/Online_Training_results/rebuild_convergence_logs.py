#!/usr/bin/env python3
"""Rebuild reward/loss convergence CSVs from summary + archives + training traces."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
BASELINE_DECAY = 0.95


def load_rewards(reward_path: Path) -> list[float]:
    rewards: list[float] = []
    with reward_path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "frame_id":
                continue
            try:
                rewards.append(float(row[4]))
            except (ValueError, IndexError):
                continue
    return rewards


def load_training_trace(trace_path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    with trace_path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 6:
                continue
            try:
                rows.append(
                    {
                        "iteration": int(float(raw[0])),
                        "surrogate_loss": float(raw[4]),
                        "abs_advantage": float(raw[5]),
                    }
                )
            except ValueError:
                continue
    return rows


def map_linear_iterations(n: int, start_updates: int, end_updates: int) -> list[int]:
    if n <= 0:
        return []
    span = max(end_updates - start_updates, 1)
    return [start_updates + int(round((idx + 1) * span / n)) for idx in range(n)]


def proxy_loss_from_rewards(
    rewards: list[float],
    start_updates: int,
    end_updates: int,
    beta: float = BASELINE_DECAY,
) -> list[dict[str, float | int]]:
    if not rewards:
        return []
    baseline = rewards[0]
    rows: list[dict[str, float | int]] = []
    for reward, iteration in zip(rewards, map_linear_iterations(len(rewards), start_updates, end_updates)):
        baseline = beta * baseline + (1.0 - beta) * reward
        advantage = reward - baseline
        rows.append(
            {
                "iteration": iteration,
                "surrogate_loss": -advantage,
                "abs_advantage": abs(advantage),
            }
        )
    return rows


def resolve_training_trace(
    output_dir: Path,
    archive_dir: Path,
    epoch: int,
    trace: int,
    start_updates: int,
    end_updates: int,
) -> list[dict[str, float | int]]:
    candidates = [
        archive_dir / f"epoch_{epoch}_trace_{trace}_learner_training_trace.csv",
        output_dir
        / f"gold_conv_AItrans_{trace}_AItrans_{trace}_gcc_1_mu=1.000000_L=0.010000_learner_training_trace.csv",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        rows = load_training_trace(path)
        if not rows:
            continue
        umin = int(rows[0]["iteration"])
        umax = int(rows[-1]["iteration"])
        span = max(end_updates - start_updates, 1)
        start_tol = max(500, int(span * 0.05))
        if (
            umin >= start_updates - 2
            and umax <= end_updates + 2
            and umin <= start_updates + start_tol
        ):
            return rows
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild convergence CSVs")
    parser.add_argument("--output-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results")
    parser.add_argument("--summary-csv", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir
    archive_dir = output_dir / "archives"
    summary_csv = args.summary_csv or (output_dir / "convergence_trace_summary.csv")
    reward_out = output_dir / "convergence_reward_iterations.csv"
    loss_out = output_dir / "convergence_loss_iterations.csv"

    if not summary_csv.is_file():
        raise SystemExit(f"Missing summary: {summary_csv}")

    reward_rows: list[dict[str, object]] = []
    loss_rows: list[dict[str, object]] = []

    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            start = int(row["start_updates"])
            end = int(row["end_updates"])

            reward_csv = archive_dir / f"epoch_{epoch}_trace_{trace}_Frame-Rt-Reward.csv"
            if not reward_csv.is_file():
                print(f"WARNING: missing archive {reward_csv}")
                continue

            rewards = load_rewards(reward_csv)
            for iteration, reward in zip(
                map_linear_iterations(len(rewards), start, end), rewards
            ):
                reward_rows.append(
                    {"epoch": epoch, "trace": trace, "iteration": iteration, "avg_reward": reward}
                )

            trace_loss = resolve_training_trace(output_dir, archive_dir, epoch, trace, start, end)
            if trace_loss:
                source = "trace"
                batch = trace_loss
            else:
                source = "proxy"
                batch = proxy_loss_from_rewards(rewards, start, end)

            for pl in batch:
                loss_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": int(pl["iteration"]),
                        "surrogate_loss": pl["surrogate_loss"],
                        "abs_advantage": pl["abs_advantage"],
                    }
                )
            print(
                f"epoch={epoch} trace={trace} rewards={len(rewards)} "
                f"iter={start}->{end} loss={len(batch)} ({source})"
            )

    reward_rows.sort(key=lambda r: (int(r["iteration"]), int(r["epoch"]), int(r["trace"])))
    loss_rows.sort(key=lambda r: (int(r["iteration"]), int(r["epoch"]), int(r["trace"])))

    with reward_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "trace", "iteration", "avg_reward"])
        w.writeheader()
        w.writerows(reward_rows)

    with loss_out.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"]
        )
        w.writeheader()
        w.writerows(loss_rows)

    print(f"Wrote {len(reward_rows)} reward rows -> {reward_out}")
    print(f"Wrote {len(loss_rows)} loss rows -> {loss_out}")


if __name__ == "__main__":
    main()
