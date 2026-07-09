#!/usr/bin/env python3
"""Append per-trace training samples for global convergence curves (Strategy A)."""

from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
OUTPUT_DIR = Path(os.environ.get("OSCC_TRAINING_OUTPUT_DIR", NS3_ROOT / "Online_Training_results"))
MODEL_PATH = Path(os.environ.get("OSCC_BANDIT_MODEL_PATH", NS3_ROOT / "models" / "online_train_multiepoch_bandit_theta.csv"))

SUMMARY_CSV = OUTPUT_DIR / "convergence_trace_summary.csv"
ITER_CSV = OUTPUT_DIR / "convergence_reward_iterations.csv"
LOSS_CSV = OUTPUT_DIR / "convergence_loss_iterations.csv"

BASELINE_DECAY = 0.95


def read_update_count(model_path: Path) -> int:
    if not model_path.is_file():
        return 0
    with model_path.open() as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    for i, line in enumerate(lines):
        if line == "baseline,update_count" and i + 1 < len(lines):
            parts = lines[i + 1].split(",")
            if len(parts) >= 2:
                try:
                    return int(float(parts[1]))
                except ValueError:
                    return 0
    return 0


def parse_learner_state(path: Path) -> dict[str, float | int | str]:
    result: dict[str, float | int | str] = {}
    if not path.is_file():
        return result
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line.startswith("# Final status:"):
                m = re.search(r"updates=(\d+)", line)
                if m:
                    result["bandit_updates"] = int(m.group(1))
                m = re.search(r"baseline=([0-9.eE+-]+)", line)
                if m:
                    result["baseline"] = float(m.group(1))
            if line.startswith("metric,value"):
                continue
            if "," in line and not line.startswith("#"):
                key, value = line.split(",", 1)
                if key in {"theta_norm", "baseline", "bandit_updates", "total_rt_groups"}:
                    try:
                        result[key] = float(value) if "." in value or "e" in value.lower() else int(value)
                    except ValueError:
                        result[key] = value
    return result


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
    if not trace_path.is_file():
        return rows
    with trace_path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 6:
                continue
            try:
                item: dict[str, float | int] = {
                    "iteration": int(float(raw[0])),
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
    iterations = map_linear_iterations(len(rewards), start_updates, end_updates)
    rows: list[dict[str, float | int]] = []
    for reward, iteration in zip(rewards, iterations):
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


def append_loss_iterations(
    epoch: int,
    trace: int,
    loss_rows: list[dict[str, float | int]],
) -> None:
    if not loss_rows:
        return
    write_header = not LOSS_CSV.exists()
    with LOSS_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"],
        )
        if write_header:
            writer.writeheader()
        for row in loss_rows:
            writer.writerow(
                {
                    "epoch": epoch,
                    "trace": trace,
                    "iteration": int(row["iteration"]),
                    "surrogate_loss": row["surrogate_loss"],
                    "abs_advantage": row["abs_advantage"],
                }
            )


def append_summary(row: dict[str, object]) -> None:
    write_header = not SUMMARY_CSV.exists()
    with SUMMARY_CSV.open("a", newline="") as f:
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
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_iterations(
    epoch: int,
    trace: int,
    start_updates: int,
    end_updates: int,
    rewards: list[float],
) -> None:
    if not rewards:
        return
    write_header = not ITER_CSV.exists()
    iterations = map_linear_iterations(len(rewards), start_updates, end_updates)
    with ITER_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "trace", "iteration", "avg_reward"],
        )
        if write_header:
            writer.writeheader()
        for reward, iteration in zip(rewards, iterations):
            writer.writerow(
                {
                    "epoch": epoch,
                    "trace": trace,
                    "iteration": iteration,
                    "avg_reward": reward,
                }
            )


def resolve_training_trace_csv(
    training_trace_csv: Path | None,
    learner_state_csv: Path | None,
) -> Path | None:
    if training_trace_csv is not None and training_trace_csv.is_file():
        return training_trace_csv
    if learner_state_csv is None:
        return None
    candidate = learner_state_csv.with_name(
        learner_state_csv.name.replace("_learner_state.csv", "_learner_training_trace.csv")
    )
    return candidate if candidate.is_file() else None


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(
            "usage: append_convergence_log.py <epoch> <trace> <start_updates> <reward_csv> "
            "[learner_state_csv] [learner_training_trace_csv]"
        )

    epoch = int(sys.argv[1])
    trace = int(sys.argv[2])
    start_updates = int(sys.argv[3])
    reward_csv = Path(sys.argv[4])
    learner_state_csv = Path(sys.argv[5]) if len(sys.argv) > 5 else None
    training_trace_csv = Path(sys.argv[6]) if len(sys.argv) > 6 else None

    rewards = load_rewards(reward_csv)
    learner = parse_learner_state(learner_state_csv) if learner_state_csv else {}
    end_updates = int(learner.get("bandit_updates", read_update_count(MODEL_PATH)))
    if end_updates < start_updates:
        end_updates = read_update_count(MODEL_PATH)

    trace_path = resolve_training_trace_csv(training_trace_csv, learner_state_csv)
    loss_rows = load_training_trace(trace_path) if trace_path else []
    loss_source = "trace"
    if loss_rows:
        umin = min(int(r["iteration"]) for r in loss_rows)
        umax = max(int(r["iteration"]) for r in loss_rows)
        span = max(end_updates - start_updates, 1)
        start_tol = max(500, int(span * 0.05))
        if umin < start_updates - 2 or umax > end_updates + 2 or umin > start_updates + start_tol:
            print(
                f"WARNING: training trace update range [{umin},{umax}] "
                f"outside [{start_updates},{end_updates}], using proxy"
            )
            loss_rows = []
    if not loss_rows:
        loss_rows = proxy_loss_from_rewards(rewards, start_updates, end_updates)
        loss_source = "proxy"

    mean_reward = sum(rewards) / len(rewards) if rewards else 0.0
    append_summary(
        {
            "epoch": epoch,
            "trace": trace,
            "start_updates": start_updates,
            "end_updates": end_updates,
            "n_rt_groups": len(rewards),
            "mean_avg_reward": mean_reward,
            "baseline": learner.get("baseline", ""),
            "theta_norm": learner.get("theta_norm", ""),
        }
    )
    append_iterations(epoch, trace, start_updates, end_updates, rewards)
    append_loss_iterations(epoch, trace, loss_rows)
    iter_lo = int(loss_rows[0]["iteration"]) if loss_rows else start_updates
    iter_hi = int(loss_rows[-1]["iteration"]) if loss_rows else end_updates
    print(
        f"logged epoch={epoch} trace={trace} "
        f"updates={start_updates}->{end_updates} mean_reward={mean_reward:.4f} n={len(rewards)} "
        f"loss_rows={len(loss_rows)} ({loss_source}) iter_range={iter_lo}->{iter_hi}"
    )


if __name__ == "__main__":
    main()
