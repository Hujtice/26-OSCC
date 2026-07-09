#!/usr/bin/env python3
"""Plot MP-AFEC-style reward convergence curves (light raw + dark MA line)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from convergence_filters import (  # noqa: E402
    load_excluded_traces_from_summary,
    row_is_valid_reward_row,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_ITER_CSV = NS3_ROOT / "GOLD_Training_results" / "convergence_reward_iterations.csv"
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results" / "reward_convergence_GOLD_retrain.png"


def load_iteration_rewards(
    iter_csv: Path,
    max_iteration: int | None = None,
    *,
    clean: bool = False,
    summary_csv: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(summary_csv) if clean else set()
    buckets: dict[int, list[float]] = {}
    with iter_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if clean and not row_is_valid_reward_row(row, excluded):
                continue
            iteration = int(row["iteration"])
            if max_iteration is not None and iteration > max_iteration:
                continue
            reward = float(row["avg_reward"])
            buckets.setdefault(iteration, []).append(reward)
    if not buckets:
        return np.array([]), np.array([])
    iterations = np.array(sorted(buckets), dtype=np.int64)
    rewards = np.array([float(np.mean(buckets[i])) for i in iterations], dtype=np.float64)
    return iterations, rewards


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if y.size == 0:
        return np.array([])
    window = max(1, min(window, y.size))
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def plot_series(
    ax: plt.Axes,
    iterations: np.ndarray,
    rewards: np.ndarray,
    *,
    label: str,
    color: str,
    ma_window: int,
    raw_alpha: float = 0.16,
    raw_stride: int = 25,
) -> tuple[float, float, int]:
    raw_idx = np.arange(0, rewards.size, max(1, raw_stride))
    ax.plot(iterations[raw_idx], rewards[raw_idx], color=color, alpha=raw_alpha, linewidth=0.7)
    ma = moving_average(rewards, ma_window)
    ma_x = iterations[ma_window - 1 : ma_window - 1 + ma.size]
    ax.plot(ma_x, ma, color=color, linewidth=2.3, label=label)
    if ma.size == 0:
        return float("nan"), float("nan"), -1
    best_i = int(np.argmax(ma))
    return float(ma[-1]), float(ma[best_i]), int(ma_x[best_i])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MP-AFEC-style reward convergence")
    parser.add_argument("--iter-csv", type=Path, default=DEFAULT_ITER_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--title", type=str, default="图 4-x OSCC Bandit 组级奖励收敛曲线")
    parser.add_argument("--label", type=str, default="OSCC-Bandit")
    parser.add_argument("--ma-window", type=int, default=1000)
    parser.add_argument("--max-iteration", type=int, default=None)
    parser.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"))
    parser.add_argument("--clean", action="store_true", default=True, help="drop abnormal traces/points (default on)")
    parser.add_argument("--no-clean", action="store_false", dest="clean", help="plot raw CSV without filtering")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=NS3_ROOT / "GOLD_Training_results" / "convergence_trace_summary.csv",
    )
    args = parser.parse_args()

    it, rw = load_iteration_rewards(
        args.iter_csv, args.max_iteration, clean=args.clean, summary_csv=args.summary_csv
    )
    if it.size == 0:
        raise SystemExit(f"No reward samples in {args.iter_csv}")

    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    final_ma, best_ma, best_iter = plot_series(
        ax, it, rw, label=args.label, color="#1f77b4", ma_window=args.ma_window
    )

    ax.set_title(args.title + (" (cleaned)" if args.clean else ""), fontsize=13)
    ax.set_xlabel("iteration", fontsize=12)
    ax.set_ylabel("奖励", fontsize=12)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    if args.ylim:
        ax.set_ylim(args.ylim[0], args.ylim[1])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)

    print(f"Saved: {args.out}")
    print(f"Samples: {rw.size}, iteration range: {it.min()} .. {it.max()}")
    print(f"Best MA({args.ma_window}): {best_ma:.4f} at iteration {best_iter}")
    print(f"Final MA({args.ma_window}): {final_ma:.4f}")


if __name__ == "__main__":
    main()
