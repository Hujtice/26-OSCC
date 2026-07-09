#!/usr/bin/env python3
"""Four-panel convergence evidence figure for OSCC-Bandit online training."""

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
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results"


def load_reward_series(reward_csv: Path, summary_csv: Path, max_iter: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(summary_csv)
    buckets: dict[int, list[float]] = {}
    with reward_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if not row_is_valid_reward_row(row, excluded):
                continue
            it = int(row["iteration"])
            if max_iter is not None and it > max_iter:
                continue
            buckets.setdefault(it, []).append(float(row["avg_reward"]))
    its = np.array(sorted(buckets), dtype=np.int64)
    vals = np.array([float(np.mean(buckets[i])) for i in its], dtype=np.float64)
    return its, vals


def load_metric_series(csv_path: Path, value_col: str, max_iter: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[int, list[float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            it = int(row["iteration"])
            if max_iter is not None and it > max_iter:
                continue
            buckets.setdefault(it, []).append(float(row[value_col]))
    its = np.array(sorted(buckets), dtype=np.int64)
    vals = np.array([float(np.mean(buckets[i])) for i in its], dtype=np.float64)
    return its, vals


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if y.size == 0:
        return np.array([])
    window = max(1, min(window, y.size))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def plot_reward_zoom(ax, its: np.ndarray, rw: np.ndarray, ma_window: int, max_iter: int | None = 50000) -> dict[str, float]:
    if max_iter is not None and max_iter > 0:
        mask = its <= max_iter
        its = its[mask]
        rw = rw[mask]
        title = f"(a) Reward learning curve (0–{max_iter // 1000}k updates)"
        ylim = (0.0, 1.45)
    else:
        title = "(a) Reward learning curve (full training)"
        ylim = (0.15, 1.05)
    stride = max(1, len(rw) // 1500)
    ax.plot(its[::stride], rw[::stride], color="#9ecae1", alpha=0.35, linewidth=0.6, label="raw")
    ma = moving_average(rw, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#08519c", linewidth=2.2, label=f"MA-{ma_window}")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("Rt-group reward")
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="lower right")
    k = max(1, len(ma) // 5)
    return {"ma_start": float(ma[0]), "ma_end": float(ma[-1]), "ma_late": float(ma[-k:].mean())}


def plot_log_metric(ax, its: np.ndarray, vals: np.ndarray, ma_window: int, title: str, ylabel: str, color: str):
    eps = 1e-12
    stride = max(1, len(vals) // 2000)
    ax.plot(its[::stride], np.maximum(vals[::stride], eps), color=color, alpha=0.08, linewidth=0.5)
    ma = moving_average(vals, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, np.maximum(ma, eps), color=color, linewidth=2.2, label=f"MA-{ma_window}")
    ax.set_yscale("log")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")
    k = max(1, len(ma) // 5)
    return {"ma_early": float(ma[:k].mean()), "ma_late": float(ma[-k:].mean())}


def plot_stability(ax, its: np.ndarray, abs_adv: np.ndarray, ma_window: int):
    ma = moving_average(abs_adv, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#2ca02c", linewidth=2.2, label=f"|A| MA-{ma_window}")
    ax.axhline(float(np.mean(ma)), color="gray", linestyle="--", alpha=0.7, label=f"mean={np.mean(ma):.3f}")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("|Advantage|")
    ax.set_title("(c) Surrogate training stability (|A_t|)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)


def plot_qoe(ax, its: np.ndarray, qoe: np.ndarray, ma_window: int):
    stride = max(1, len(qoe) // 2000)
    ax.plot(its[::stride], qoe[::stride], color="#fdae6b", alpha=0.12, linewidth=0.6)
    ma = moving_average(qoe, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#e6550d", linewidth=2.2, label=f"QoE MA-{ma_window}")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("QoE")
    ax.set_title("(d) QoE convergence")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    k = max(1, len(ma) // 5)
    return {"ma_start": float(ma[0]), "ma_end": float(ma[-1]), "ma_late": float(ma[-k:].mean())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ma-window", type=int, default=1000)
    parser.add_argument("--reward-zoom-max", type=int, default=50000,
                        help="Max iteration for reward panel; 0 = full range")
    args = parser.parse_args()

    out_dir = args.output_dir
    reward_csv = out_dir / "convergence_reward_iterations_clean.csv"
    loss_csv = out_dir / "convergence_loss_iterations_clean.csv"
    policy_csv = out_dir / "convergence_policy_iterations.csv"
    qoe_csv = out_dir / "convergence_qoe_iterations.csv"
    summary_csv = out_dir / "convergence_trace_summary.csv"

    for path in (reward_csv, loss_csv, policy_csv, qoe_csv, summary_csv):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    rw_it, rw = load_reward_series(reward_csv, summary_csv, max_iter=None)
    loss_it, abs_adv = load_metric_series(loss_csv, "abs_advantage")
    pol_it, dtheta = load_metric_series(policy_csv, "delta_theta_norm")
    # Use only rows with real learner traces (exclude lr*|A| proxy rows).
    _, theta_norm = load_metric_series(policy_csv, "theta_norm")
    trace_mask = theta_norm > 0.0
    pol_it = pol_it[trace_mask]
    dtheta = dtheta[trace_mask]
    qoe_it, qoe = load_metric_series(qoe_csv, "qoe")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    zoom_max = args.reward_zoom_max if args.reward_zoom_max > 0 else None
    rw_stats = plot_reward_zoom(axes[0, 0], rw_it, rw, args.ma_window, max_iter=zoom_max)
    dt_stats = plot_log_metric(
        axes[0, 1],
        pol_it,
        dtheta,
        args.ma_window,
        "(b) Parameter update norm ||Δθ|| (log scale)",
        "||Δθ||",
        "#9467bd",
    )
    plot_stability(axes[1, 0], loss_it, abs_adv, args.ma_window)
    qoe_stats = plot_qoe(axes[1, 1], qoe_it, qoe, args.ma_window)

    fig.suptitle(
        "OSCC-Bandit convergence evidence: learning + policy stabilization + QoE",
        fontsize=14,
        y=1.01,
    )
    fig.tight_layout()
    out_png = out_dir / "convergence_evidence_fig.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Single-panel ||Δθ|| for paper emphasis
    fig2, ax2 = plt.subplots(figsize=(7.4, 4.8))
    plot_log_metric(
        ax2,
        pol_it,
        dtheta,
        args.ma_window,
        "Parameter update norm ||Δθ|| vs. iteration",
        "||Δθ||",
        "#9467bd",
    )
    fig2.tight_layout()
    dtheta_png = out_dir / "convergence_delta_theta.png"
    fig2.savefig(dtheta_png, dpi=220)
    plt.close(fig2)

    stats_path = out_dir / "convergence_evidence_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"reward_zoom_max={args.reward_zoom_max}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"reward_ma_start={rw_stats['ma_start']:.4f}\n")
        f.write(f"reward_ma_end={rw_stats['ma_end']:.4f}\n")
        f.write(f"reward_ma_late={rw_stats['ma_late']:.4f}\n")
        f.write(f"delta_theta_ma_early={dt_stats['ma_early']:.6e}\n")
        f.write(f"delta_theta_ma_late={dt_stats['ma_late']:.6e}\n")
        f.write(f"qoe_ma_start={qoe_stats['ma_start']:.4f}\n")
        f.write(f"qoe_ma_end={qoe_stats['ma_end']:.4f}\n")
        f.write(f"qoe_ma_late={qoe_stats['ma_late']:.4f}\n")
        f.write(f"policy_rows={len(dtheta)}\n")
        if pol_it.size:
            f.write(f"policy_iter_range={int(pol_it.min())}..{int(pol_it.max())}\n")
        f.write("delta_theta_note=logged_from_learner_training_trace\n")

    print(f"Saved: {out_png}")
    print(f"Saved: {dtheta_png}")
    print(f"Saved: {stats_path}")
    print(
        f"Reward MA {rw_stats['ma_start']:.3f}->{rw_stats['ma_end']:.3f}; "
        f"||Δθ|| MA {dt_stats['ma_early']:.2e}->{dt_stats['ma_late']:.2e}; "
        f"QoE MA {qoe_stats['ma_start']:.1f}->{qoe_stats['ma_end']:.1f}"
    )


if __name__ == "__main__":
    main()
