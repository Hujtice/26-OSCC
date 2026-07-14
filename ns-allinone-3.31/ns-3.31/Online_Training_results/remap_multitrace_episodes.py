#!/usr/bin/env python3
"""Flatten multi-trace episode CSVs into global episode index for Rt-group plots."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path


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
    parser = argparse.ArgumentParser(description="Remap trace-local episodes to global episode index")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--traces", type=str, required=True, help="e.g. 0,1,2,3 or 1-15")
    parser.add_argument("--eps-per-trace", type=int, default=2)
    parser.add_argument("--instance-template", type=str, default="gold_table_mt_AItrans_{trace}")
    parser.add_argument("--output-prefix", type=str, default="gold_table_mt")
    parser.add_argument("--global-ep-start", type=int, default=1)
    parser.add_argument("--manifest-csv", type=Path, default=None)
    args = parser.parse_args()

    traces = parse_trace_list(args.traces)
    if not traces:
        raise SystemExit("No traces specified.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    global_ep = args.global_ep_start

    for trace in traces:
        instance_prefix = args.instance_template.format(trace=trace)
        for local_ep in range(1, args.eps_per_trace + 1):
            src = find_reward_file(args.input_dir, instance_prefix, local_ep)
            if src is None:
                raise SystemExit(
                    f"Missing reward csv: trace={trace} local_ep={local_ep} "
                    f"prefix={instance_prefix} in {args.input_dir}"
                )
            dst_name = (
                f"{args.output_prefix}_ep{global_ep:03d}_"
                f"AItrans_{trace}_gcc_1_mu=1.000000_L=0.010000_Frame-Rt-Reward.csv"
            )
            dst = args.output_dir / dst_name
            shutil.copy2(src, dst)
            manifest_rows.append(
                {
                    "global_episode": global_ep,
                    "trace": trace,
                    "local_episode": local_ep,
                    "instance_prefix": instance_prefix,
                    "source": str(src),
                    "dest": str(dst),
                }
            )
            print(f"gep{global_ep:03d} <- trace {trace} ep{local_ep}: {src.name}")
            global_ep += 1

    manifest_path = args.manifest_csv or (args.output_dir / "episode_manifest.csv")
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Wrote {len(manifest_rows)} flat episodes -> {args.output_dir}")
    print(f"Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
