#!/usr/bin/env python3
"""Sweep Table checkpoints on one trace; rank by paper QoE (user analysis script)."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_frame_trace(skip_path: Path) -> pd.DataFrame:
    df = pd.read_csv(skip_path, header=None)
    if not df.empty:
        first = str(df.iloc[0, 0]).strip().lower()
        if first in {"frame_id", "frame id", "id"}:
            df = df.iloc[1:].reset_index(drop=True)
    return df


def paper_qoe_from_run(folder: Path, it: str) -> dict:
    loss_path = next(folder.glob(f"{it}*_loss.txt"))
    owd_path = next(folder.glob(f"{it}*_owd.txt"))
    qoe_path = next(folder.glob(f"{it}*_OSCC_qoe.csv"))
    skip_cands = list(folder.glob(f"{it}_frame_trace*.csv"))
    if not skip_cands:
        skip_cands = list(folder.glob(f"{it}*frame_trace*.csv"))
    if not skip_cands:
        raise FileNotFoundError(f"no frame_trace for it={it}")
    skip_path = skip_cands[0]

    loss_rate = float(pd.read_csv(loss_path, header=None).iloc[0, 0])  # percent points
    owd = pd.read_csv(owd_path, header=None, sep=r"\s+").iloc[:, 1].astype(float)
    qdf = pd.read_csv(qoe_path, header=None)
    util = pd.to_numeric(qdf.iloc[:, 1], errors="coerce").dropna()
    if str(qdf.iloc[0, 0]).strip().lower() in {"frame_id", "frame id", "id"}:
        util = pd.to_numeric(qdf.iloc[1:, 1], errors="coerce").dropna()
    mean_u = float(util.mean())
    mean_utilization = mean_u * 100.0 if mean_u <= 1.5 else mean_u

    mean_delay = float(owd.mean())
    p1 = float(np.percentile(owd, 1))
    p100 = float(np.percentile(owd, 100))
    qoe_delay = (p100 - mean_delay) / (p100 - p1) if p100 != p1 else 0.0

    df = load_frame_trace(skip_path)
    frame_ids = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().astype(int)
    skip_flags = pd.to_numeric(df.iloc[:, -1], errors="coerce").fillna(0).astype(int)
    first, last = int(frame_ids.iloc[0]), int(frame_ids.iloc[-1])
    total_frames = last - first + 1
    marked = int((skip_flags == 1).sum())
    missing = len(set(range(first, last + 1)) - set(frame_ids.tolist()))
    total_skip_rate = (marked + missing) / total_frames * 100.0

    qoe = (
        0.2 * mean_utilization
        + 0.2 * (100.0 * qoe_delay)
        + 0.3 * (100.0 - loss_rate)
        + 0.3 * (100.0 - total_skip_rate)
    )
    return {
        "paper_qoe": qoe,
        "util_pct": mean_utilization,
        "loss_pct": loss_rate,
        "skip_pct": total_skip_rate,
        "mean_owd_ms": mean_delay,
        "qoe_delay": qoe_delay,
        "qoe_U": 0.2 * mean_utilization,
        "qoe_D": 0.2 * 100.0 * qoe_delay,
        "qoe_L": 0.3 * (100.0 - loss_rate),
        "qoe_FSR": 0.3 * (100.0 - total_skip_rate),
        "recv_frames": int(len(frame_ids)),
        "expect_frames": int(total_frames),
    }


def run_eval(ns3: Path, trace: Path, it: str, model_relpath: str) -> None:
    # IMPORTANT: mu_table_model is resolved under ns-3.31 cwd, NOT model_dir.
    # Pass a path relative to ns-3 root (e.g. models/foo.csv or GOLD_.../ep02.csv).
    cmd = [
        "./waf",
        "--run",
        (
            f"webrtc-TFMN-AC-RL1 "
            f"--trace='{trace.as_posix()}' "
            f"--it={it} "
            f"--folder=trace_results "
            f"--learner=false --table_lookup=true --learner_type=table "
            f"--skip=true --frame_terminal_weight=1.5 "
            f"--model_dir=models "
            f"--mu_table_model={model_relpath} "
            f"--train_episodes=1"
        ),
    ]
    print("+", " ".join(cmd), flush=True)
    print(f"  (table path = {(ns3 / model_relpath).resolve()})", flush=True)
    if not (ns3 / model_relpath).is_file():
        raise FileNotFoundError(f"table not found: {ns3 / model_relpath}")
    subprocess.run(cmd, cwd=str(ns3), check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3-root", type=Path, default=Path("."))
    ap.add_argument(
        "--trace",
        type=Path,
        default=Path("traces/traces/AItrans/AItrans_2.log"),
    )
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument(
        "--reuse-showcase",
        action="store_true",
        help="Reuse existing table_showcase_freeze_AItrans_2 artifacts",
    )
    args = ap.parse_args()
    ns3 = args.ns3_root.resolve()
    trace = (ns3 / args.trace).resolve() if not args.trace.is_absolute() else args.trace

    # Paths relative to ns-3.31 cwd (required by main.cc ResolvePathUnderCwd).
    candidates = [
        ("cwd_showcase_freeze", "gold_reference_table_mt_showcase_freeze.csv"),  # what --mu_table_model=NAME without models/ loads
        ("models_mt_phase1", "models/gold_reference_table_mt.csv"),
        ("models_showcase_freeze", "models/gold_reference_table_mt_showcase_freeze.csv"),
        ("models_passall_freeze", "models/gold_reference_table_mt_passall_freeze.csv"),
        ("climb_t5_ep01", "GOLD_Training_results/table_climb_t5/checkpoints/ep01.csv"),
        ("climb_t5_ep02", "GOLD_Training_results/table_climb_t5/checkpoints/ep02.csv"),
        ("climb_t5_ep10", "GOLD_Training_results/table_climb_t5/checkpoints/ep10.csv"),
    ]

    rows = []
    for tag, rel in candidates:
        src = ns3 / rel
        if not src.is_file():
            print(f"SKIP missing {src}", flush=True)
            continue
        it = f"pq2_{tag}_AItrans_2"

        if tag == "cwd_showcase_freeze" and args.reuse_showcase:
            it_reuse = "table_showcase_freeze_AItrans_2"
            try:
                m = paper_qoe_from_run(ns3 / "trace_results", it_reuse)
                m.update({"tag": tag, "table": rel, "it": it_reuse})
                rows.append(m)
                print(f"REUSE {tag}: paper_qoe={m['paper_qoe']:.2f}", flush=True)
                continue
            except Exception as e:
                print(f"reuse failed ({e}), will re-run", flush=True)

        # Reuse prior correct-path loadcheck for ep02 if present
        if tag == "climb_t5_ep02":
            try:
                m = paper_qoe_from_run(ns3 / "trace_results", "loadcheck3")
                m.update({"tag": tag, "table": rel, "it": "loadcheck3"})
                rows.append(m)
                print(
                    f"REUSE loadcheck3 as {tag}: QoE={m['paper_qoe']:.2f} "
                    f"loss={m['loss_pct']:.2f}",
                    flush=True,
                )
                continue
            except Exception:
                pass

        run_eval(ns3, trace, it, rel)
        m = paper_qoe_from_run(ns3 / "trace_results", it)
        m.update({"tag": tag, "table": rel, "it": it})
        rows.append(m)
        print(
            f"DONE {tag}: QoE={m['paper_qoe']:.2f} loss={m['loss_pct']:.2f} "
            f"skip={m['skip_pct']:.2f} util={m['util_pct']:.2f}",
            flush=True,
        )

    rows.sort(key=lambda r: r["paper_qoe"], reverse=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "tag",
        "paper_qoe",
        "util_pct",
        "loss_pct",
        "skip_pct",
        "mean_owd_ms",
        "qoe_delay",
        "qoe_U",
        "qoe_D",
        "qoe_L",
        "qoe_FSR",
        "recv_frames",
        "expect_frames",
        "table",
        "it",
    ]
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print("\n=== RANKING (paper QoE, AItrans_2) ===", flush=True)
    for i, r in enumerate(rows, 1):
        print(
            f"{i:2d}. {r['tag']:<22} QoE={r['paper_qoe']:6.2f}  "
            f"loss={r['loss_pct']:5.2f}%  skip={r['skip_pct']:5.2f}%  "
            f"util={r['util_pct']:5.2f}%",
            flush=True,
        )
    print(f"\nWrote {args.out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
