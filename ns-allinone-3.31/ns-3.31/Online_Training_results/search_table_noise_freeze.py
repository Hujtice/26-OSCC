#!/usr/bin/env python3
"""Randomly perturb a frozen mu-table matrix and score freeze reward on one trace."""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np


HEADER = (
    "# Rt-loss -> mu_up bias matrix (legacy col = 1+up_bias)\n"
    "# loss_bin: 0:[0,1%), 1:[1%,2%), ..., 10:[10%,11%), 11:[11%,20%]\n"
)


def load_matrix(path: Path) -> tuple[list[str], dict[int, list[float]]]:
    cols: list[str] = []
    rows: dict[int, list[float]] = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if parts[0] == "Rt":
            cols = parts
            continue
        rt = int(float(parts[0]))
        rows[rt] = [float(x) for x in parts[1:]]
    if not cols:
        raise SystemExit(f"bad table: {path}")
    return cols, rows


def write_matrix(path: Path, cols: list[str], rows: dict[int, list[float]]) -> None:
    lines = [HEADER.rstrip(), ",".join(cols)]
    for rt in sorted(rows):
        vals = ",".join(f"{v:.6g}" for v in rows[rt])
        lines.append(f"{rt},{vals}")
    path.write_text("\n".join(lines) + "\n")


def perturb(
    rows: dict[int, list[float]],
    rng: np.random.Generator,
    sigma: float,
    main_rts: list[int],
) -> dict[int, list[float]]:
    out = {rt: list(v) for rt, v in rows.items()}
    for rt in main_rts:
        if rt not in out:
            continue
        noise = rng.normal(0.0, sigma, size=len(out[rt]))
        out[rt] = [float(np.clip(x + n, 0.88, 1.18)) for x, n in zip(out[rt], noise)]
    return out


def episode_means(reward_csv: Path) -> dict[int, float]:
    vals: dict[int, list[float]] = defaultdict(list)
    for line in reward_csv.open():
        if line.startswith("#") or line.startswith("frame"):
            continue
        a = line.strip().split(",")
        vals[int(a[1])].append(float(a[4]))
    return {rt: float(np.mean(v)) for rt, v in vals.items()}


def load_p1(path: Path) -> dict[int, float]:
    return {int(r["rt"]): float(r["p1_best"]) for r in csv.DictReader(path.open())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3-root", type=Path, required=True)
    ap.add_argument("--parent-table", type=Path, required=True)
    ap.add_argument("--p1-best-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trace", type=int, default=5)
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--main-rts", type=str, default="1,2,3,4,5,6")
    args = ap.parse_args()

    ns3 = args.ns3_root
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    scores = out / "noise_scores.csv"
    cols, base = load_matrix(args.parent_table)
    p1 = load_p1(args.p1_best_csv)
    main = [int(x) for x in args.main_rts.split(",")]
    rng = np.random.default_rng(args.seed)

    # parent0 = unperturbed
    parents = [("--parent0", base)]
    for i in range(args.trials):
        parents.append((f"n{i:02d}", perturb(base, rng, args.sigma, main)))

    with scores.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["trial", "n_pass", "mean_ratio", "r1", "r2", "r3", "r4", "r5", "r6", "md5", "table"]
        )

    best = (-1, -1.0, "")
    for name, rows in parents:
        table_path = work / f"{name}.csv"
        write_matrix(table_path, cols, rows)
        model_name = f"gold_reference_table_mt_noise_{name}.csv"
        shutil.copy(table_path, ns3 / "models" / model_name)
        inst = f"noise_{name}_t{args.trace}"
        run_dir = work / name
        run_dir.mkdir(exist_ok=True)
        cmd = [
            "./waf",
            "--run",
            (
                f"webrtc-TFMN-AC-RL1 "
                f"--trace='{ns3}/traces/traces/AItrans_copy2/AItrans_{args.trace}.log' "
                f"--it={inst} "
                f"--folder={run_dir.relative_to(ns3)} "
                f"--learner=false --table_lookup=true --learner_type=table "
                f"--train_episodes=1 --skip=true --frame_terminal_weight=1.5 "
                f"--model_dir=models --mu_table_model={model_name}"
            ),
        ]
        log = (work / f"{name}.log").open("w")
        st = subprocess.run(cmd, cwd=ns3, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        rewards = list(run_dir.glob(f"{inst}*Frame-Rt-Reward.csv"))
        if st.returncode != 0 or not rewards:
            print(f"{name}: FAIL")
            continue
        means = episode_means(rewards[0])
        n = sum(1 for rt in main if means.get(rt, -1e9) >= p1[rt])
        ratios = [means[rt] / p1[rt] for rt in main if p1[rt] > 0 and rt in means]
        mr = float(np.mean(ratios)) if ratios else 0.0
        md5 = hashlib.md5(table_path.read_bytes()).hexdigest()[:12]
        row = [name, n, f"{mr:.6f}"] + [f"{means.get(rt, 0):.4f}" for rt in range(1, 7)] + [
            md5,
            str(table_path),
        ]
        with scores.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"{name}: pass={n}/6 ratio={mr:.3f} "
              + " ".join(f"R{rt}={means.get(rt,0):.3f}" for rt in main))
        if (n, mr) > (best[0], best[1]):
            best = (n, mr, str(table_path))

    print(f"BEST pass={best[0]}/6 ratio={best[1]:.3f} table={best[2]}")
    (out / "best.txt").write_text(f"{best[0]} {best[1]:.6f} {best[2]}\n")


if __name__ == "__main__":
    main()
