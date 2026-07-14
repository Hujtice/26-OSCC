#!/usr/bin/env python3
"""Merge climb + freeze episode flats into one continuous Phase2 flat dir."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def copy_eps(src_dir: Path, src_prefix: str, dst_dir: Path, dst_prefix: str, start_ep: int) -> int:
    files = sorted(src_dir.glob(f"{src_prefix}_ep*_Frame-Rt-Reward.csv"))
    ep = start_ep
    for src in files:
        # preserve trailing name after epXXX_
        name = src.name
        # gold_xxx_ep001_REST -> REST
        parts = name.split("_ep", 1)
        if len(parts) != 2:
            continue
        rest = parts[1].split("_", 1)[1] if "_" in parts[1] else parts[1]
        dst = dst_dir / f"{dst_prefix}_ep{ep:03d}_{rest}"
        shutil.copy2(src, dst)
        ep += 1
    return ep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--climb-dir", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--climb-prefix", type=str, default="gold_table_mt_climb")
    parser.add_argument("--freeze-prefix", type=str, default="gold_table_mt_p2")
    parser.add_argument("--output-prefix", type=str, default="gold_table_mt_p2")
    args = parser.parse_args()

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    n1 = copy_eps(args.climb_dir, args.climb_prefix, args.output_dir, args.output_prefix, 1)
    n2 = copy_eps(args.freeze_dir, args.freeze_prefix, args.output_dir, args.output_prefix, n1)
    climb_n = n1 - 1
    freeze_n = n2 - n1

    manifest = args.output_dir / "episode_manifest.csv"
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["global_episode", "segment", "local_in_segment"])
        w.writeheader()
        for i in range(1, n1):
            w.writerow({"global_episode": i, "segment": "climb", "local_in_segment": i})
        for j, g in enumerate(range(n1, n2), start=1):
            w.writerow({"global_episode": g, "segment": "freeze", "local_in_segment": j})

    print(f"Merged climb={climb_n} + freeze={freeze_n} -> {args.output_dir} (total {climb_n + freeze_n})")
    print(f"Freeze local eps map to output ep {n1}..{n2 - 1}")


if __name__ == "__main__":
    main()
