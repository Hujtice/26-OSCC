#!/usr/bin/env python3
"""Dual-panel convergence plot: iteration MA + per-trace/epoch means."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_iterations(iter_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[int, list[float]] = {}
    with iter_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            it = int(row["iteration"])
            buckets.setdefault(it, []).append(float(row["avg_reward"]))
    its = np.array(sorted(buckets))
    rw = np.array([float(np.mean(buckets[i])) for i in its])
    return its, rw


def load_summary(summary_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ends = [], [], []
    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            xs.append(int(row["trace"]))
            ys.append(float(row["mean_avg_reward"]))
            ends.append(int(row["end_updates"]))
    return np.asarray(xs), np.asarray(ys), np.asarray(ends)


def ma(y: np.ndarray, w: int) -> np.ndarray:
    w = max(1, min(w, len(y)))
    return np.convolve(y, np.ones(w) / w, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument("--title", type=str, default="OSCC Bandit 奖励收敛曲线")
    args = parser.parse_args()

    its, rw = load_iterations(args.iter_csv)
    traces, means, _ = load_summary(args.summary_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1, ax2 = axes

    stride = max(1, len(rw) // 2500)
    ax1.plot(its[::stride], rw[::stride], color="#9ecae1", alpha=0.12, linewidth=0.6)
    m = ma(rw, args.ma_window)
    mx = its[args.ma_window - 1 : args.ma_window - 1 + len(m)]
    ax1.plot(mx, m, color="#08519c", linewidth=2.3, label=f"MA-{args.ma_window}")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("组级奖励")
    ax1.set_title("(a) 全局 iteration 曲线")
    ax1.set_ylim(-0.3, 1.1)
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k" if x >= 1000 else f"{int(x)}"))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=9)

    ax2.plot(traces, means, "o-", color="#d62728", linewidth=2, markersize=6)
    ax2.axhline(float(np.mean(means)), color="gray", linestyle="--", alpha=0.7,
                label=f"均值={np.mean(means):.3f}")
    ax2.set_xlabel("trace 编号")
    ax2.set_ylabel("该 trace 平均 reward")
    ax2.set_title("(b) 各 trace 平均 reward")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)

    fig.suptitle(args.title, fontsize=13)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
