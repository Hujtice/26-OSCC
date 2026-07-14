#!/usr/bin/env python3
"""Merge per-episode reward/trace CSVs into global convergence files."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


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


def load_training_trace(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    with path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 6:
                continue
            try:
                item: dict[str, float | int] = {
                    "iteration": int(float(raw[0])),
                    "reward": float(raw[1]),
                    "surrogate_loss": float(raw[4]),
                    "abs_advantage": float(raw[5]),
                }
                if len(raw) >= 8:
                    item["mu_pred"] = float(raw[6])
                    item["theta_norm"] = float(raw[7])
                if len(raw) >= 10:
                    item["delta_theta_norm"] = float(raw[8])
                    item["delta_mu"] = float(raw[9])
                rows.append(item)
            except ValueError:
                continue
    return rows


def load_qoe(path: Path) -> list[float]:
    values: list[float] = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "frame_id":
                continue
            try:
                values.append(float(row[10]))
            except (ValueError, IndexError):
                continue
    return values


def find_episode_files(output_dir: Path, trace_id: int, instance_prefix: str | None = None) -> list[tuple[int, Path, Path, Path | None]]:
    prefix = instance_prefix or f"gold_single_AItrans_{trace_id}"
    pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
    episodes: dict[int, tuple[Path, Path | None, Path | None]] = {}
    for reward_path in sorted(output_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        match = pattern.search(reward_path.name)
        if not match:
            continue
        ep = int(match.group(1))
        prefix = reward_path.name.replace("_Frame-Rt-Reward.csv", "")
        trace_path = output_dir / f"{prefix}_learner_training_trace.csv"
        qoe_path = output_dir / f"{prefix.replace('_mu=1.000000_L=0.010000', '')}_OSCC_qoe.csv"
        if not qoe_path.is_file():
            alt = output_dir / f"{prefix}_OSCC_qoe.csv"
            qoe_path = alt if alt.is_file() else None
        episodes[ep] = (
            reward_path,
            trace_path if trace_path.is_file() else None,
            qoe_path if qoe_path and qoe_path.is_file() else None,
        )
    return [(ep, *paths) for ep, paths in sorted(episodes.items())]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-episode single-trace training logs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--trace", type=int, default=1)
    parser.add_argument("--instance-prefix", type=str, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir
    archive_dir = output_dir / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    episodes = find_episode_files(output_dir, args.trace, args.instance_prefix)
    if not episodes:
        raise SystemExit(f"No episode reward files found in {output_dir}")

    reward_rows: list[dict[str, object]] = []
    loss_rows: list[dict[str, object]] = []
    policy_rows: list[dict[str, object]] = []
    qoe_rows: list[dict[str, object]] = []
    all_rewards: list[float] = []
    iter_offset = 0

    for ep, reward_path, trace_path, qoe_path in episodes:
        rewards = load_rewards(reward_path)
        trace = load_training_trace(trace_path) if trace_path else []
        if trace and len(trace) != len(rewards):
            print(
                f"WARNING: ep{ep} reward/trace length mismatch "
                f"{len(rewards)} vs {len(trace)}, using min length"
            )
        n = min(len(rewards), len(trace)) if trace else len(rewards)
        for idx in range(n):
            iteration = int(trace[idx]["iteration"]) if trace else iter_offset + idx + 1
            reward_val = float(trace[idx]["reward"]) if trace else rewards[idx]
            reward_rows.append(
                {
                    "epoch": args.epoch,
                    "trace": args.trace,
                    "iteration": iteration,
                    "avg_reward": reward_val,
                }
            )
            all_rewards.append(reward_val)
            if trace:
                item = trace[idx]
                loss_rows.append(
                    {
                        "epoch": args.epoch,
                        "trace": args.trace,
                        "iteration": iteration,
                        "surrogate_loss": item["surrogate_loss"],
                        "abs_advantage": item["abs_advantage"],
                    }
                )
                policy_rows.append(
                    {
                        "epoch": args.epoch,
                        "trace": args.trace,
                        "iteration": iteration,
                        "delta_theta_norm": float(item.get("delta_theta_norm", 0.0)),
                        "delta_mu": float(item.get("delta_mu", 0.0)),
                        "mu_pred": float(item.get("mu_pred", 0.0)),
                        "theta_norm": float(item.get("theta_norm", 0.0)),
                        "abs_advantage": float(item["abs_advantage"]),
                    }
                )
        if qoe_path:
            for iteration, qoe in zip(
                [int(r["iteration"]) for r in reward_rows[-n:]],
                load_qoe(qoe_path)[:n],
            ):
                qoe_rows.append(
                    {
                        "epoch": args.epoch,
                        "trace": args.trace,
                        "iteration": iteration,
                        "qoe": qoe,
                    }
                )
        print(f"ep{ep}: rewards={n} trace={'yes' if trace else 'no'} qoe={'yes' if qoe_path else 'no'}")
        if not trace:
            iter_offset += n

    if not reward_rows:
        raise SystemExit("No reward rows merged")

    if not loss_rows:
        beta = 0.95
        baseline = float(reward_rows[0]["avg_reward"])
        for row in reward_rows:
            reward_val = float(row["avg_reward"])
            baseline = beta * baseline + (1.0 - beta) * reward_val
            advantage = reward_val - baseline
            iteration = int(row["iteration"])
            loss_rows.append(
                {
                    "epoch": row["epoch"],
                    "trace": row["trace"],
                    "iteration": iteration,
                    "surrogate_loss": -advantage,
                    "abs_advantage": abs(advantage),
                }
            )
            policy_rows.append(
                {
                    "epoch": row["epoch"],
                    "trace": row["trace"],
                    "iteration": iteration,
                    "delta_theta_norm": 0.0,
                    "delta_mu": 0.0,
                    "mu_pred": 0.0,
                    "theta_norm": 0.0,
                    "abs_advantage": abs(advantage),
                }
            )
        print(f"NOTE: no learner trace found; built proxy loss/policy from {len(loss_rows)} rewards")

    start_updates = int(reward_rows[0]["iteration"])
    end_updates = int(reward_rows[-1]["iteration"])
    mean_reward = sum(all_rewards) / len(all_rewards)
    last_policy = policy_rows[-1] if policy_rows else {}

    summary_path = output_dir / "convergence_trace_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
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
        writer.writeheader()
        writer.writerow(
            {
                "epoch": args.epoch,
                "trace": args.trace,
                "start_updates": start_updates,
                "end_updates": end_updates,
                "n_rt_groups": len(reward_rows),
                "mean_avg_reward": mean_reward,
                "baseline": "",
                "theta_norm": last_policy.get("theta_norm", ""),
            }
        )

    def write_csv(name: str, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
        path = output_dir / name
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(
        "convergence_reward_iterations.csv",
        ["epoch", "trace", "iteration", "avg_reward"],
        reward_rows,
    )
    write_csv(
        "convergence_loss_iterations.csv",
        ["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"],
        loss_rows,
    )
    write_csv(
        "convergence_policy_iterations.csv",
        [
            "epoch",
            "trace",
            "iteration",
            "delta_theta_norm",
            "delta_mu",
            "mu_pred",
            "theta_norm",
            "abs_advantage",
        ],
        policy_rows,
    )
    write_csv(
        "convergence_qoe_iterations.csv",
        ["epoch", "trace", "iteration", "qoe"],
        qoe_rows,
    )

    last_ep_reward, last_ep_trace, last_ep_qoe = episodes[-1][1:]
    shutil.copy2(last_ep_reward, archive_dir / f"epoch_{args.epoch}_trace_{args.trace}_Frame-Rt-Reward.csv")
    if last_ep_trace:
        shutil.copy2(
            last_ep_trace,
            archive_dir / f"epoch_{args.epoch}_trace_{args.trace}_learner_training_trace.csv",
        )
    if last_ep_qoe:
        shutil.copy2(last_ep_qoe, archive_dir / f"epoch_{args.epoch}_trace_{args.trace}_OSCC_qoe.csv")

    print(
        f"Merged {len(episodes)} episodes -> {len(reward_rows)} rows, "
        f"iter {start_updates}->{end_updates}, mean_reward={mean_reward:.4f}"
    )


if __name__ == "__main__":
    main()
