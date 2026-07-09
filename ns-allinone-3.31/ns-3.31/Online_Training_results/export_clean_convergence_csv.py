#!/usr/bin/env python3
"""Export cleaned convergence CSVs with abnormal traces/points removed."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from convergence_filters import (  # noqa: E402
    load_excluded_traces_from_summary,
    row_is_valid_loss_row,
    row_is_valid_reward_row,
)

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export cleaned convergence CSV files")
    parser.add_argument("--output-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results")
    args = parser.parse_args()

    out = args.output_dir
    summary = out / "convergence_trace_summary.csv"
    reward_in = out / "convergence_reward_iterations.csv"
    loss_in = out / "convergence_loss_iterations.csv"
    reward_out = out / "convergence_reward_iterations_clean.csv"
    loss_out = out / "convergence_loss_iterations_clean.csv"

    excluded = load_excluded_traces_from_summary(summary)
    print(f"Excluded traces: {sorted(excluded)}")

    reward_kept = reward_dropped = 0
    with reward_in.open(newline="") as fin, reward_out.open("w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row_is_valid_reward_row(row, excluded):
                writer.writerow(row)
                reward_kept += 1
            else:
                reward_dropped += 1

    loss_kept = loss_dropped = 0
    with loss_in.open(newline="") as fin, loss_out.open("w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row_is_valid_loss_row(row, excluded):
                writer.writerow(row)
                loss_kept += 1
            else:
                loss_dropped += 1

    print(f"Reward: kept={reward_kept} dropped={reward_dropped} -> {reward_out}")
    print(f"Loss:   kept={loss_kept} dropped={loss_dropped} -> {loss_out}")


if __name__ == "__main__":
    main()
