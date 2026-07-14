#!/usr/bin/env python3
"""Merge multi-trace TableMuLearner runs into continuous convergence CSVs."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_multi_episode_convergence import load_qoe, load_rewards, load_training_trace


def parse_trace_list(spec: str) -> list[int]:
    traces: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            traces.extend(range(int(lo), int(hi) + 1))
        else:
            traces.append(int(part))
    return traces


def find_reward_file(data_dir: Path, instance_prefix: str, local_ep: int) -> Path | None:
    pattern = re.compile(
        rf"{re.escape(instance_prefix)}_ep{local_ep}_.*Frame-Rt-Reward\.csv$"
    )
    for path in sorted(data_dir.glob(f"{instance_prefix}_ep*_Frame-Rt-Reward.csv")):
        if pattern.search(path.name):
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-trace reward logs with continuous iterations")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--traces", type=str, required=True)
    parser.add_argument("--eps-per-trace", type=int, default=2)
    parser.add_argument("--instance-template", type=str, default="gold_table_mt_AItrans_{trace}")
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--iter-offset", type=int, default=0, help="Starting iteration offset (for Phase2 append)")
    parser.add_argument("--append", action="store_true", help="Append to existing convergence CSVs")
    args = parser.parse_args()

    traces = parse_trace_list(args.traces)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reward_rows: list[dict[str, object]] = []
    loss_rows: list[dict[str, object]] = []
    policy_rows: list[dict[str, object]] = []
    qoe_rows: list[dict[str, object]] = []
    iter_cursor = args.iter_offset
    saw_trace = False

    for trace in traces:
        instance_prefix = args.instance_template.format(trace=trace)
        for local_ep in range(1, args.eps_per_trace + 1):
            reward_path = find_reward_file(args.data_dir, instance_prefix, local_ep)
            if reward_path is None:
                raise SystemExit(f"Missing reward file trace={trace} ep={local_ep}")
            prefix = reward_path.name.replace("_Frame-Rt-Reward.csv", "")
            trace_path = args.data_dir / f"{prefix}_learner_training_trace.csv"
            qoe_path = args.data_dir / f"{prefix}_OSCC_qoe.csv"
            if not qoe_path.is_file():
                alt = args.data_dir / f"{prefix.replace('_mu=1.000000_L=0.010000', '')}_OSCC_qoe.csv"
                qoe_path = alt if alt.is_file() else Path("/dev/null")

            rewards = load_rewards(reward_path)
            trace_data = load_training_trace(trace_path) if trace_path.is_file() else []
            if trace_data:
                saw_trace = True
            n = min(len(rewards), len(trace_data)) if trace_data else len(rewards)
            for idx in range(n):
                iter_cursor += 1
                reward_val = float(trace_data[idx]["reward"]) if trace_data else rewards[idx]
                reward_rows.append(
                    {
                        "epoch": args.epoch,
                        "trace": trace,
                        "iteration": iter_cursor,
                        "avg_reward": reward_val,
                    }
                )
                if trace_data:
                    item = trace_data[idx]
                    loss_rows.append(
                        {
                            "epoch": args.epoch,
                            "trace": trace,
                            "iteration": iter_cursor,
                            "surrogate_loss": item["surrogate_loss"],
                            "abs_advantage": item["abs_advantage"],
                        }
                    )
                    policy_rows.append(
                        {
                            "epoch": args.epoch,
                            "trace": trace,
                            "iteration": iter_cursor,
                            "delta_theta_norm": float(item.get("delta_theta_norm", 0.0)),
                            "delta_mu": float(item.get("delta_mu", 0.0)),
                            "mu_pred": float(item.get("mu_pred", 0.0)),
                            "theta_norm": float(item.get("theta_norm", 0.0)),
                            "abs_advantage": float(item["abs_advantage"]),
                        }
                    )
                else:
                    loss_rows.append(
                        {
                            "epoch": args.epoch,
                            "trace": trace,
                            "iteration": iter_cursor,
                            "surrogate_loss": 0.0,
                            "abs_advantage": 0.0,
                        }
                    )
                    policy_rows.append(
                        {
                            "epoch": args.epoch,
                            "trace": trace,
                            "iteration": iter_cursor,
                            "delta_theta_norm": 0.0,
                            "delta_mu": 0.0,
                            "mu_pred": 0.0,
                            "theta_norm": 0.0,
                            "abs_advantage": 0.0,
                        }
                    )
            if qoe_path.is_file():
                qoe_vals = load_qoe(qoe_path)[:n]
                for row, qoe in zip(reward_rows[-n:], qoe_vals):
                    qoe_rows.append(
                        {
                            "epoch": args.epoch,
                            "trace": trace,
                            "iteration": row["iteration"],
                            "qoe": qoe,
                        }
                    )
            print(f"trace={trace} ep{local_ep}: rows={n} iter_end={iter_cursor}")

    if not reward_rows:
        raise SystemExit("No rows merged.")

    if not saw_trace:
        beta = 0.95
        baseline = float(reward_rows[0]["avg_reward"])
        for i, row in enumerate(reward_rows):
            reward_val = float(row["avg_reward"])
            baseline = beta * baseline + (1.0 - beta) * reward_val
            advantage = reward_val - baseline
            loss_rows[i]["surrogate_loss"] = -advantage
            loss_rows[i]["abs_advantage"] = abs(advantage)

    def write_csv(name: str, fieldnames: list[str], rows: list[dict[str, object]], append: bool) -> None:
        path = args.output_dir / name
        mode = "a" if append and path.is_file() else "w"
        with path.open(mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if mode == "w":
                writer.writeheader()
            writer.writerows(rows)

    write_csv(
        "convergence_reward_iterations.csv",
        ["epoch", "trace", "iteration", "avg_reward"],
        reward_rows,
        args.append,
    )
    write_csv(
        "convergence_loss_iterations.csv",
        ["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"],
        loss_rows,
        args.append,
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
        args.append,
    )
    write_csv(
        "convergence_qoe_iterations.csv",
        ["epoch", "trace", "iteration", "qoe"],
        qoe_rows,
        args.append,
    )

    mean_reward = sum(float(r["avg_reward"]) for r in reward_rows) / len(reward_rows)
    summary_path = args.output_dir / "convergence_trace_summary.csv"
    summary_mode = "a" if args.append and summary_path.is_file() else "w"
    with summary_path.open(summary_mode, newline="") as f:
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
        if summary_mode == "w":
            writer.writeheader()
        writer.writerow(
            {
                "epoch": args.epoch,
                "trace": traces[-1] if traces else 0,
                "start_updates": int(reward_rows[0]["iteration"]),
                "end_updates": int(reward_rows[-1]["iteration"]),
                "n_rt_groups": len(reward_rows),
                "mean_avg_reward": mean_reward,
                "baseline": "",
                "theta_norm": "",
            }
        )
    print(
        f"Merged {len(reward_rows)} rows, iter {reward_rows[0]['iteration']}->{reward_rows[-1]['iteration']}, "
        f"mean_reward={mean_reward:.4f}"
    )


if __name__ == "__main__":
    main()
