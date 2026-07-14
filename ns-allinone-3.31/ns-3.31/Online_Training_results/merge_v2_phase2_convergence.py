#!/usr/bin/env python3
"""Merge full Phase1 (v2) + Phase2 fine-tune into one continuous timeline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
V2_DIR = NS3_ROOT / "GOLD_Training_results/reference_train_v2"
P2_DIR = NS3_ROOT / "GOLD_Training_results/reference_train_phase2"
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results/reference_train_combined"


def load_rows(path: Path, max_iter: int | None = None) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    rows: list[dict[str, str]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            it = int(row["iteration"])
            if max_iter is not None and it > max_iter:
                continue
            rows.append(dict(row))
    return rows


def reindex_phase2(rows: list[dict[str, str]], offset: int) -> list[dict[str, str]]:
    if not rows:
        return []
    base = min(int(r["iteration"]) for r in rows)
    out: list[dict[str, str]] = []
    for row in rows:
        item = dict(row)
        item["iteration"] = str(int(row["iteration"]) - base + offset)
        item["epoch"] = "2"
        out.append(item)
    return out


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge full v2 (Phase1) + phase2 (Phase2) convergence CSVs")
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--phase2-dir", type=Path, default=P2_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--max-iter-v2",
        type=int,
        default=0,
        help="If >0, keep only v2 rows with iteration <= this; 0 = full Phase1",
    )
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    v2_cap = args.max_iter_v2 if args.max_iter_v2 > 0 else None

    specs = [
        ("convergence_reward_iterations_clean.csv", ["epoch", "trace", "iteration", "avg_reward"]),
        ("convergence_loss_iterations_clean.csv", ["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"]),
        (
            "convergence_policy_iterations.csv",
            ["epoch", "trace", "iteration", "delta_theta_norm", "delta_mu", "mu_pred", "theta_norm", "abs_advantage"],
        ),
        ("convergence_qoe_iterations.csv", ["epoch", "trace", "iteration", "qoe"]),
    ]

    phase_boundary = 0
    for fname, fields in specs:
        v2_rows = load_rows(args.v2_dir / fname, max_iter=v2_cap)
        p2_rows = load_rows(args.phase2_dir / fname)
        for row in p2_rows:
            row["epoch"] = "2"
        if v2_rows:
            phase_boundary = max(phase_boundary, max(int(r["iteration"]) for r in v2_rows))
        if p2_rows:
            p2_offset = phase_boundary
            for row in p2_rows:
                row["iteration"] = str(int(row["iteration"]) + p2_offset)
        merged = v2_rows + p2_rows
        merged.sort(key=lambda r: int(r["iteration"]))
        write_csv(out / fname, fields, merged)
        if merged:
            print(
                f"{fname}: v2={len(v2_rows)} phase2={len(p2_rows)} total={len(merged)} "
                f"iter {merged[0]['iteration']}..{merged[-1]['iteration']}"
            )
        else:
            print(f"{fname}: empty")

    v2_n = len(load_rows(args.v2_dir / "convergence_reward_iterations_clean.csv", max_iter=v2_cap))
    p2_n = len(load_rows(args.phase2_dir / "convergence_reward_iterations_clean.csv"))
    p2_start = phase_boundary + 1 if phase_boundary else 0
    p2_end = max(
        (int(r["iteration"]) for r in load_rows(args.phase2_dir / "convergence_reward_iterations_clean.csv")),
        default=p2_start,
    )
    summary_path = out / "convergence_trace_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch", "trace", "start_updates", "end_updates", "n_rt_groups",
                "mean_avg_reward", "baseline", "theta_norm",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "epoch": 1, "trace": 3, "start_updates": 1, "end_updates": phase_boundary,
            "n_rt_groups": v2_n, "mean_avg_reward": "", "baseline": "", "theta_norm": "",
        })
        writer.writerow({
            "epoch": 2, "trace": 3, "start_updates": p2_start,
            "end_updates": p2_end, "n_rt_groups": p2_n,
            "mean_avg_reward": "", "baseline": "", "theta_norm": "",
        })

    (out / "combined_meta.txt").write_text(
        f"max_iter_v2={args.max_iter_v2 or 'full'}\n"
        f"phase_boundary_iter={phase_boundary}\n"
        f"v2_rows={v2_n}\nphase2_rows={p2_n}\n"
        f"total_iter_end={p2_end}\n",
        encoding="utf-8",
    )
    print(f"Wrote merged CSVs -> {out}")


if __name__ == "__main__":
    main()
