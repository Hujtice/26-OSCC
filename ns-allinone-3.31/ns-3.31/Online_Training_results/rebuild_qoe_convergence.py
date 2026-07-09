#!/usr/bin/env python3
"""Build global QoE convergence CSV mapped to policy-update iterations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")


def map_linear_iterations(n: int, start_updates: int, end_updates: int) -> list[int]:
    if n <= 0:
        return []
    span = max(end_updates - start_updates, 1)
    return [start_updates + int(round((idx + 1) * span / n)) for idx in range(n)]


def load_qoe_rows(path: Path) -> list[float]:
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


def resolve_qoe_csv(
    output_dir: Path,
    archive_dir: Path,
    epoch: int,
    trace: int,
) -> Path | None:
    candidates = [
        archive_dir / f"epoch_{epoch}_trace_{trace}_OSCC_qoe.csv",
        output_dir
        / f"gold_conv_AItrans_{trace}_AItrans_{trace}_gcc_1_OSCC_qoe.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results")
    parser.add_argument("--summary-csv", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir
    archive_dir = output_dir / "archives"
    summary_csv = args.summary_csv or (output_dir / "convergence_trace_summary.csv")
    out_csv = output_dir / "convergence_qoe_iterations.csv"

    if not summary_csv.is_file():
        raise SystemExit(f"Missing summary: {summary_csv}")

    out_rows: list[dict[str, object]] = []
    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            if trace == 12:
                continue
            start = int(row["start_updates"])
            end = int(row["end_updates"])
            qoe_path = resolve_qoe_csv(output_dir, archive_dir, epoch, trace)
            if qoe_path is None:
                print(f"WARNING: missing QoE for epoch={epoch} trace={trace}")
                continue
            qoe_vals = load_qoe_rows(qoe_path)
            for iteration, qoe in zip(map_linear_iterations(len(qoe_vals), start, end), qoe_vals):
                out_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": iteration,
                        "qoe": qoe,
                    }
                )
            print(f"epoch={epoch} trace={trace} qoe_rows={len(qoe_vals)} from {qoe_path.name}")

    out_rows.sort(key=lambda r: (int(r["iteration"]), int(r["epoch"]), int(r["trace"])))
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "trace", "iteration", "qoe"])
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
