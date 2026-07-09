#!/usr/bin/env python3
"""Plot online-training surrogate loss / |advantage| convergence curves."""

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
    row_is_valid_loss_row,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_LOSS_CSV = NS3_ROOT / "GOLD_Training_results" / "convergence_loss_iterations.csv"
DEFAULT_REWARD_CSV = NS3_ROOT / "GOLD_Training_results" / "convergence_reward_iterations.csv"
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results" / "loss_convergence_GOLD.png"

BASELINE_DECAY = 0.95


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


def load_loss_csv(
    loss_csv: Path,
    max_iteration: int | None = None,
    *,
    clean: bool = False,
    summary_csv: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(summary_csv) if clean else set()
    buckets_loss: dict[int, list[float]] = {}
    buckets_abs: dict[int, list[float]] = {}
    with loss_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if clean and not row_is_valid_loss_row(row, excluded):
                continue
            iteration = int(row["iteration"])
            if max_iteration is not None and iteration > max_iteration:
                continue
            buckets_loss.setdefault(iteration, []).append(float(row["surrogate_loss"]))
            buckets_abs.setdefault(iteration, []).append(float(row["abs_advantage"]))
    if not buckets_loss:
        return np.array([]), np.array([]), np.array([])
    iterations = np.array(sorted(buckets_loss), dtype=np.int64)
    loss = np.array([float(np.mean(buckets_loss[i])) for i in iterations], dtype=np.float64)
    abs_adv = np.array([float(np.mean(buckets_abs[i])) for i in iterations], dtype=np.float64)
    return iterations, loss, abs_adv


def proxy_from_reward_csv(
    reward_csv: Path, beta: float = BASELINE_DECAY, max_iteration: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    buckets: dict[int, list[float]] = {}
    with reward_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            iteration = int(row["iteration"])
            if max_iteration is not None and iteration > max_iteration:
                continue
            buckets.setdefault(iteration, []).append(float(row["avg_reward"]))
    if not buckets:
        return np.array([]), np.array([]), np.array([])
    iterations = np.array(sorted(buckets), dtype=np.int64)
    rewards = np.array([float(np.mean(buckets[i])) for i in iterations], dtype=np.float64)
    baseline = rewards[0]
    loss = np.zeros_like(rewards)
    abs_adv = np.zeros_like(rewards)
    for i, reward in enumerate(rewards):
        baseline = beta * baseline + (1.0 - beta) * reward
        advantage = reward - baseline
        loss[i] = -advantage
        abs_adv[i] = abs(advantage)
    return iterations, loss, abs_adv


def plot_series(
    ax: plt.Axes,
    iterations: np.ndarray,
    values: np.ndarray,
    *,
    label: str,
    color: str,
    ma_window: int,
    raw_alpha: float = 0.16,
    raw_stride: int = 25,
) -> tuple[float, float, int]:
    raw_idx = np.arange(0, values.size, max(1, raw_stride))
    ax.plot(iterations[raw_idx], values[raw_idx], color=color, alpha=raw_alpha, linewidth=0.7)
    ma = moving_average(values, ma_window)
    ma_x = iterations[ma_window - 1 : ma_window - 1 + ma.size]
    ax.plot(ma_x, ma, color=color, linewidth=2.3, label=label)
    if ma.size == 0:
        return float("nan"), float("nan"), -1
    best_i = int(np.argmin(np.abs(ma)))
    return float(ma[-1]), float(ma[best_i]), int(ma_x[best_i])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot OSCC Bandit surrogate loss convergence")
    parser.add_argument("--loss-csv", type=Path, default=DEFAULT_LOSS_CSV)
    parser.add_argument("--reward-csv", type=Path, default=DEFAULT_REWARD_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--title", type=str, default="OSCC Bandit 在线训练损失收敛曲线")
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument("--max-iteration", type=int, default=None)
    parser.add_argument("--proxy-from-reward", action="store_true", help="use reward CSV proxy when loss CSV missing")
    parser.add_argument("--clean", action="store_true", default=True, help="drop abnormal traces/points (default on)")
    parser.add_argument("--no-clean", action="store_false", dest="clean", help="plot raw CSV without filtering")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=NS3_ROOT / "GOLD_Training_results" / "convergence_trace_summary.csv",
    )
    args = parser.parse_args()

    source = "loss_csv"
    if args.loss_csv.is_file():
        it, loss, abs_adv = load_loss_csv(
            args.loss_csv, args.max_iteration, clean=args.clean, summary_csv=args.summary_csv
        )
    elif args.proxy_from_reward and args.reward_csv.is_file():
        source = "reward_proxy"
        it, loss, abs_adv = proxy_from_reward_csv(args.reward_csv, max_iteration=args.max_iteration)
    else:
        raise SystemExit(f"No loss CSV at {args.loss_csv}; pass --proxy-from-reward with {args.reward_csv}")

    if it.size == 0:
        raise SystemExit("No loss samples to plot")

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 7.2), sharex=True)

    final_l, best_l, best_iter_l = plot_series(
        axes[0],
        it,
        loss,
        label=r"$\mathcal{L}_t=-A_t\mu_t$ (MA)",
        color="#d62728",
        ma_window=args.ma_window,
    )
    axes[0].axhline(0.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)
    axes[0].set_ylabel(r"Surrogate loss $\mathcal{L}_t$")
    axes[0].set_title(args.title + (" (cleaned)" if args.clean else ""))
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=9)

    final_a, best_a, best_iter_a = plot_series(
        axes[1],
        it,
        abs_adv,
        label=r"$|A_t|$ (MA)",
        color="#2ca02c",
        ma_window=args.ma_window,
    )
    axes[1].set_xlabel("iteration (policy update)")
    axes[1].set_ylabel(r"$|A_t|$")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(format_k))

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)

    print(f"Saved: {args.out}")
    print(f"Source: {source}, samples: {loss.size}, iteration range: {it.min()} .. {it.max()}")
    print(f"Final MA loss: {final_l:.4f}, nearest-to-0 MA loss: {best_l:.4f} at iter {best_iter_l}")
    print(f"Final MA |A|: {final_a:.4f}, min MA |A|: {best_a:.4f} at iter {best_iter_a}")


if __name__ == "__main__":
    main()
