#!/usr/bin/env python3
"""Paper-ready convergence figures (reward-centric, cleaned data)."""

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
    DEFAULT_EXCLUDED_TRACES,
    load_excluded_traces_from_summary,
    row_is_valid_reward_row,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT_DIR = NS3_ROOT / "GOLD_Training_results"


def load_reward_rows(
    reward_csv: Path,
    summary_csv: Path,
    *,
    min_iteration: int = 0,
    epoch: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(summary_csv)
    buckets: dict[int, list[float]] = {}
    with reward_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if not row_is_valid_reward_row(row, excluded):
                continue
            if epoch is not None and int(row["epoch"]) != epoch:
                continue
            it = int(row["iteration"])
            if it < min_iteration:
                continue
            buckets.setdefault(it, []).append(float(row["avg_reward"]))
    if not buckets:
        return np.array([]), np.array([])
    its = np.array(sorted(buckets), dtype=np.int64)
    rw = np.array([float(np.mean(buckets[i])) for i in its], dtype=np.float64)
    return its, rw


def load_summary_by_epoch(summary_csv: Path, epoch: int) -> dict[int, float]:
    excluded = load_excluded_traces_from_summary(summary_csv)
    out: dict[int, float] = {}
    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) != epoch:
                continue
            trace = int(row["trace"])
            if (epoch, trace) in excluded or trace == 12:
                continue
            out[trace] = float(row["mean_avg_reward"])
    return out


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if y.size == 0:
        return np.array([])
    window = max(1, min(window, y.size))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def plot_reward_ma_panel(ax, its: np.ndarray, rw: np.ndarray, ma_window: int, title: str) -> dict[str, float]:
    stride = max(1, len(rw) // 2000)
    ax.plot(its[::stride], rw[::stride], color="#9ecae1", alpha=0.15, linewidth=0.6, label="raw")
    ma = moving_average(rw, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#08519c", linewidth=2.4, label=f"MA-{ma_window}")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("Rt-group reward")
    ax.set_title(title)
    ax.set_ylim(-0.15, 1.35)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=9)
    k = max(1, len(ma) // 5)
    stats = {
        "ma_start": float(ma[0]),
        "ma_end": float(ma[-1]),
        "ma_max": float(ma.max()),
        "ma_early": float(ma[:k].mean()),
        "ma_late": float(ma[-k:].mean()),
    }
    ax.axhline(stats["ma_late"], color="#e6550d", linestyle="--", alpha=0.55, linewidth=1.0)
    ax.text(
        0.02,
        0.04,
        f"late MA ≈ {stats['ma_late']:.3f}",
        transform=ax.transAxes,
        fontsize=9,
        color="#e6550d",
    )
    return stats


def plot_epoch2_traces(ax, summary_csv: Path) -> None:
    means = load_summary_by_epoch(summary_csv, epoch=2)
    traces = np.array(sorted(means), dtype=np.int64)
    values = np.array([means[t] for t in traces], dtype=np.float64)
    ax.bar(traces, values, color="#6baed6", edgecolor="#2171b5", linewidth=0.6)
    avg = float(values.mean())
    ax.axhline(avg, color="#d62728", linestyle="--", linewidth=1.5, label=f"mean={avg:.3f}")
    ax.fill_between(
        [traces.min() - 0.5, traces.max() + 0.5],
        avg - values.std(),
        avg + values.std(),
        color="#d62728",
        alpha=0.08,
        label=f"±1σ={values.std():.3f}",
    )
    ax.set_xlabel("Trace index (AItrans_x, skip 12)")
    ax.set_ylabel("Mean Rt-group reward")
    ax.set_title("(b) Epoch-2 per-trace mean reward")
    ax.set_ylim(0.55, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="lower right")


def plot_epoch_compare(ax, summary_csv: Path) -> None:
    ep1 = load_summary_by_epoch(summary_csv, epoch=1)
    ep2 = load_summary_by_epoch(summary_csv, epoch=2)
    common = sorted(set(ep1) & set(ep2))
    x = np.arange(len(common))
    w = 0.38
    v1 = [ep1[t] for t in common]
    v2 = [ep2[t] for t in common]
    ax.bar(x - w / 2, v1, width=w, label="Epoch 1", color="#9ecae1", edgecolor="#4292c6")
    ax.bar(x + w / 2, v2, width=w, label="Epoch 2", color="#08519c", edgecolor="#08306b")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in common], fontsize=7, rotation=0)
    ax.set_xlabel("Trace index")
    ax.set_ylabel("Mean Rt-group reward")
    ax.set_title("(c) Epoch-1 vs Epoch-2 (same traces)")
    ax.set_ylim(0.55, 1.05)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    diff = np.mean(v2) - np.mean(v1)
    ax.text(
        0.02,
        0.95,
        f"Δmean(E2−E1)={diff:+.3f}",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
    )


def plot_quarter_box(ax, its: np.ndarray, rw: np.ndarray, ma_window: int) -> None:
    ma = moving_average(rw, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    n = len(ma)
    q = max(1, n // 4)
    labels = ["Q1\n(early)", "Q2", "Q3", "Q4\n(late)"]
    data = [ma[i * q : (i + 1) * q] if i < 3 else ma[3 * q :] for i in range(4)]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
    for patch in bp["boxes"]:
        patch.set(facecolor="#c6dbef", edgecolor="#2171b5")
    ax.set_ylabel(f"Reward MA-{ma_window}")
    ax.set_title("(d) Training phases (reward MA distribution)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    medians = [float(np.median(d)) for d in data if len(d)]
    ax.text(
        0.02,
        0.95,
        f"median: {medians[0]:.3f} → {medians[-1]:.3f}",
        transform=ax.transAxes,
        fontsize=9,
        va="top",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready convergence figures")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--reward-csv",
        type=Path,
        default=None,
        help="defaults to <output-dir>/convergence_reward_iterations_clean.csv",
    )
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument("--min-iteration", type=int, default=22827)
    args = parser.parse_args()

    out_dir = args.output_dir
    reward_csv = args.reward_csv or (out_dir / "convergence_reward_iterations_clean.csv")
    summary_csv = args.summary_csv or (out_dir / "convergence_trace_summary.csv")
    if not reward_csv.is_file():
        raise SystemExit(f"Missing {reward_csv}; run export_clean_convergence_csv.py first")

    its, rw = load_reward_rows(
        reward_csv, summary_csv, min_iteration=args.min_iteration
    )
    if its.size == 0:
        raise SystemExit("No reward samples after filtering")

    # --- Figure 1: single-panel main reward MA (for paper body) ---
    fig1, ax1 = plt.subplots(figsize=(7.4, 4.8))
    stats = plot_reward_ma_panel(
        ax1,
        its,
        rw,
        args.ma_window,
        "OSCC-Bandit online training: Rt-group reward convergence",
    )
    fig1.tight_layout()
    main_png = out_dir / "convergence_paper_reward_main.png"
    fig1.savefig(main_png, dpi=220)
    plt.close(fig1)

    # --- Figure 2: Epoch-2 only (cleaner x-axis) ---
    its2, rw2 = load_reward_rows(
        reward_csv, summary_csv, min_iteration=230000, epoch=2
    )
    fig2, ax2 = plt.subplots(figsize=(7.4, 4.8))
    plot_reward_ma_panel(
        ax2,
        its2,
        rw2,
        args.ma_window,
        "Epoch-2 reward convergence (19 traces, trace-12 skipped)",
    )
    fig2.tight_layout()
    ep2_png = out_dir / "convergence_paper_reward_epoch2.png"
    fig2.savefig(ep2_png, dpi=220)
    plt.close(fig2)

    # --- Figure 3: 4-panel comprehensive ---
    fig3, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    plot_reward_ma_panel(
        axes[0, 0],
        its,
        rw,
        args.ma_window,
        "(a) Global reward MA (cleaned)",
    )
    plot_epoch2_traces(axes[0, 1], summary_csv)
    plot_epoch_compare(axes[1, 0], summary_csv)
    plot_quarter_box(axes[1, 1], its, rw, args.ma_window)
    fig3.suptitle(
        "OSCC-Bandit training convergence (reward-based evidence)",
        fontsize=14,
        y=1.01,
    )
    fig3.tight_layout()
    combo_png = out_dir / "convergence_paper_fig.png"
    fig3.savefig(combo_png, dpi=220, bbox_inches="tight")
    plt.close(fig3)

    # stats file for paper text
    ep2 = load_summary_by_epoch(summary_csv, 2)
    ep2_vals = np.array(list(ep2.values()))
    stats_path = out_dir / "convergence_paper_stats.txt"
    with stats_path.open("w") as f:
        excluded = sorted(DEFAULT_EXCLUDED_TRACES | {(1, 12)})
        f.write(f"excluded_traces={excluded}\n")
        f.write(f"iteration_range={its.min()}..{its.max()}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"ma_start={stats['ma_start']:.4f}\n")
        f.write(f"ma_end={stats['ma_end']:.4f}\n")
        f.write(f"ma_max={stats['ma_max']:.4f}\n")
        f.write(f"ma_early={stats['ma_early']:.4f}\n")
        f.write(f"ma_late={stats['ma_late']:.4f}\n")
        f.write(f"epoch2_trace_mean={ep2_vals.mean():.4f}\n")
        f.write(f"epoch2_trace_std={ep2_vals.std():.4f}\n")
        f.write(f"epoch2_trace_min={ep2_vals.min():.4f}\n")
        f.write(f"epoch2_trace_max={ep2_vals.max():.4f}\n")

    print(f"Saved: {main_png}")
    print(f"Saved: {ep2_png}")
    print(f"Saved: {combo_png}")
    print(f"Saved: {stats_path}")
    print(
        f"MA {stats['ma_early']:.3f} -> {stats['ma_late']:.3f} "
        f"(max {stats['ma_max']:.3f}); Epoch2 mean={ep2_vals.mean():.3f}±{ep2_vals.std():.3f}"
    )


if __name__ == "__main__":
    main()
