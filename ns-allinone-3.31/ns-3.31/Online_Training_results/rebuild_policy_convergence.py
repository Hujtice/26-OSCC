#!/usr/bin/env python3
"""Build global policy-convergence CSV (delta_theta, delta_mu) from training traces."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
LEARNING_RATE = 0.01
GRAD_CLIP = 1.0


def load_training_trace(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    with path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 8:
                continue
            try:
                row: dict[str, float | int] = {
                    "iteration": int(float(raw[0])),
                    "mu_pred": float(raw[6]),
                    "theta_norm": float(raw[7]),
                    "abs_advantage": float(raw[5]),
                }
                if len(raw) >= 10:
                    row["delta_theta_norm"] = float(raw[8])
                    row["delta_mu"] = float(raw[9])
                rows.append(row)
            except ValueError:
                continue
    return rows


def enrich_legacy_deltas(rows: list[dict[str, float | int]]) -> None:
    prev_mu = prev_norm = None
    for row in rows:
        mu = float(row["mu_pred"])
        norm = float(row["theta_norm"])
        aa = float(row["abs_advantage"])
        if "delta_theta_norm" not in row:
            if prev_norm is not None:
                row["delta_theta_norm"] = abs(norm - prev_norm)
            else:
                row["delta_theta_norm"] = LEARNING_RATE * aa * GRAD_CLIP
        if "delta_mu" not in row:
            row["delta_mu"] = abs(mu - prev_mu) if prev_mu is not None else 0.0
        prev_mu, prev_norm = mu, norm


def proxy_policy_from_loss(
    output_dir: Path,
    epoch: int,
    trace: int,
    start: int,
    end: int,
) -> list[dict[str, float | int]]:
    loss_csv = output_dir / "convergence_loss_iterations.csv"
    if not loss_csv.is_file():
        return []
    rows: list[dict[str, float | int]] = []
    with loss_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) != epoch or int(row["trace"]) != trace:
                continue
            it = int(row["iteration"])
            if it < start or it > end:
                continue
            aa = float(row["abs_advantage"])
            rows.append(
                {
                    "iteration": it,
                    "mu_pred": 0.0,
                    "theta_norm": 0.0,
                    "abs_advantage": aa,
                    "delta_theta_norm": LEARNING_RATE * aa * GRAD_CLIP,
                    "delta_mu": 0.0,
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
            enrich_legacy_deltas(rows)
            return rows
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results")
    parser.add_argument("--summary-csv", type=Path, default=None)
    args = parser.parse_args()

    output_dir = args.output_dir
    archive_dir = output_dir / "archives"
    summary_csv = args.summary_csv or (output_dir / "convergence_trace_summary.csv")
    out_csv = output_dir / "convergence_policy_iterations.csv"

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
            batch = resolve_training_trace(output_dir, archive_dir, epoch, trace, start, end)
            if not batch:
                batch = proxy_policy_from_loss(output_dir, epoch, trace, start, end)
                source = "proxy_bound" if batch else "missing"
            else:
                source = "trace"
            for item in batch:
                out_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": int(item["iteration"]),
                        "delta_theta_norm": float(item["delta_theta_norm"]),
                        "delta_mu": float(item["delta_mu"]),
                        "mu_pred": float(item["mu_pred"]),
                        "theta_norm": float(item["theta_norm"]),
                        "abs_advantage": float(item["abs_advantage"]),
                    }
                )
            print(f"epoch={epoch} trace={trace} policy_rows={len(batch)} ({source})")

    out_rows.sort(key=lambda r: (int(r["iteration"]), int(r["epoch"]), int(r["trace"])))
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "trace",
                "iteration",
                "delta_theta_norm",
                "delta_mu",
                "mu_pred",
                "theta_norm",
                "abs_advantage",
            ],
        )
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
