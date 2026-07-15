#!/usr/bin/env python3
"""Freeze-eval a Bandit theta and score with the paper QoE formula."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse Table paper-QoE helpers
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_table_paper_qoe import paper_qoe_from_run  # noqa: E402


def run_freeze_eval(ns3: Path, trace: Path, it: str, bandit_model: str) -> None:
    cmd = [
        "./waf",
        "--run",
        (
            f"webrtc-TFMN-AC-RL1 "
            f"--trace='{trace.as_posix()}' "
            f"--it={it} "
            f"--folder=trace_results "
            f"--learner=false --eval_only=true --learner_type=bandit "
            f"--skip=true --frame_terminal_weight=1.5 "
            f"--model_dir=models "
            f"--bandit_model={bandit_model} "
            f"--train_episodes=1"
        ),
    ]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ns3), check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3-root", type=Path, default=Path("."))
    ap.add_argument("--theta", type=Path, required=True, help="Bandit theta csv to evaluate")
    ap.add_argument(
        "--trace",
        type=Path,
        default=Path("traces/traces/AItrans/AItrans_2.log"),
    )
    ap.add_argument("--it", type=str, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-csv-row", type=Path, default=None, help="Append one ledger row")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--epoch", type=int, default=-1)
    ap.add_argument("--trace-id", type=int, default=-1)
    ap.add_argument("--updates", type=int, default=-1)
    args = ap.parse_args()

    ns3 = args.ns3_root.resolve()
    theta = args.theta if args.theta.is_absolute() else (ns3 / args.theta)
    if not theta.is_file():
        raise SystemExit(f"missing theta: {theta}")

    # eval_only resolves bandit_model under model_dir when no slash — stage a copy
    staged = ns3 / "models" / f"_eval_{args.it}.csv"
    shutil.copy2(theta, staged)
    trace = args.trace if args.trace.is_absolute() else (ns3 / args.trace)

    run_freeze_eval(ns3, trace, args.it, staged.name)
    metrics = paper_qoe_from_run(ns3 / "trace_results", args.it)
    metrics.update(
        {
            "tag": args.tag or args.it,
            "epoch": args.epoch,
            "trace_id": args.trace_id,
            "updates": args.updates,
            "theta": str(theta.relative_to(ns3)) if str(theta).startswith(str(ns3)) else str(theta),
            "eval_trace": str(trace.relative_to(ns3)) if str(trace).startswith(str(ns3)) else str(trace),
            "it": args.it,
        }
    )

    print(
        f"PAPER_QOE tag={metrics['tag']} QoE={metrics['paper_qoe']:.4f} "
        f"loss={metrics['loss_pct']:.4f} skip={metrics['skip_pct']:.4f} "
        f"util={metrics['util_pct']:.4f}",
        flush=True,
    )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.out_csv_row:
        args.out_csv_row.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "tag",
            "epoch",
            "trace_id",
            "updates",
            "paper_qoe",
            "util_pct",
            "loss_pct",
            "skip_pct",
            "mean_owd_ms",
            "qoe_U",
            "qoe_D",
            "qoe_L",
            "qoe_FSR",
            "theta",
            "eval_trace",
            "it",
        ]
        write_header = not args.out_csv_row.exists()
        with args.out_csv_row.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                w.writeheader()
            w.writerow({k: metrics.get(k, "") for k in fields})

    return 0


if __name__ == "__main__":
    sys.exit(main())
