#!/usr/bin/env python3
"""Reviewer-friendly smooth convergence figures (episode means + heavy MA, no raw spikes)."""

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

from convergence_filters import load_excluded_traces_from_summary  # noqa: E402
from plot_convergence_evidence import (  # noqa: E402
    format_k,
    load_metric_series,
    load_reward_series,
    moving_average,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results/reference_train_combined"


def detect_episode_segments(its: np.ndarray, vals: np.ndarray, jump_thresh: float = -0.3) -> list[tuple[int, int]]:
    """Split timeline at episode boundaries (large negative reward jumps)."""
    if its.size == 0:
        return []
    diff = np.diff(vals)
    starts = [0]
    for idx in np.where(diff < jump_thresh)[0]:
        boundary = idx + 1
        if boundary > starts[-1]:
            starts.append(int(boundary))
    segments: list[tuple[int, int]] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else int(its.size)
        if end > start:
            segments.append((start, end))
    return segments


def episode_aggregate(its: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (episode_end_iter, episode_mean, episode_std)."""
    segments = detect_episode_segments(its, vals)
    ends, means, stds = [], [], []
    for start, end in segments:
        seg = vals[start:end]
        ends.append(int(its[end - 1]))
        means.append(float(np.mean(seg)))
        stds.append(float(np.std(seg)) if seg.size > 1 else 0.0)
    return np.array(ends, dtype=np.int64), np.array(means), np.array(stds)


def smooth_interp(x: np.ndarray, y: np.ndarray, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear interpolation between episode means for a continuous smooth line."""
    if x.size < 2:
        return x.astype(float), y.astype(float)
    order = np.argsort(x)
    x_sorted, y_sorted = x[order].astype(float), y[order]
    x_new = np.linspace(x_sorted[0], x_sorted[-1], n_points)
    y_new = np.interp(x_new, x_sorted, y_sorted)
    return x_new, y_new


def load_phase_boundary(summary_csv: Path) -> int:
    if not summary_csv.is_file():
        return 0
    with summary_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    return int(rows[0]["end_updates"])


def add_phase_boundary(ax, boundary: int, label: str = "Phase 2") -> None:
    if boundary <= 0:
        return
    ax.axvline(boundary, color="#555555", linestyle=":", linewidth=1.1, alpha=0.8)
    ymax = ax.get_ylim()[1]
    ax.text(boundary, ymax * 0.99, f"  {label}", fontsize=8, color="#555555", va="top")


def plot_smooth_reward(ax, its: np.ndarray, rw: np.ndarray, ma_window: int, boundary: int) -> dict[str, float]:
    ep_x, ep_y, ep_std = episode_aggregate(its, rw)
    sx, sy = smooth_interp(ep_x, ep_y)
    ax.fill_between(
        ep_x, ep_y - ep_std, ep_y + ep_std,
        color="#9ecae1", alpha=0.25, linewidth=0, label="episode ±1σ",
    )
    ax.plot(ep_x, ep_y, "o", color="#2171b5", markersize=5, alpha=0.85, label="episode mean")
    ax.plot(sx, sy, color="#08519c", linewidth=2.4, label="episode mean (interp.)")

    ma = moving_average(rw, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#6baed6", linewidth=1.4, linestyle="--", alpha=0.9, label=f"MA-{ma_window}")

    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("Rt-group reward")
    ax.set_title("(a) Reward (episode-aggregated)")
    ax.set_ylim(0.55, 0.92)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="lower right")
    add_phase_boundary(ax, boundary)
    return {"ep_start": float(ep_y[0]), "ep_end": float(ep_y[-1]), "n_episodes": float(ep_y.size)}


def plot_smooth_log_metric(
    ax, its: np.ndarray, vals: np.ndarray, ma_window: int, boundary: int,
    title: str, ylabel: str, color: str,
) -> dict[str, float]:
    eps = 1e-12
    ep_x, ep_y, _ = episode_aggregate(its, vals)
    sx, sy = smooth_interp(ep_x, np.maximum(ep_y, eps))
    ax.plot(sx, np.maximum(sy, eps), color=color, linewidth=2.4, label="episode mean (interp.)")
    ax.plot(ep_x, np.maximum(ep_y, eps), "o", color=color, markersize=4, alpha=0.7)

    ma = moving_average(vals, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, np.maximum(ma, eps), color=color, linewidth=1.2, linestyle="--", alpha=0.65, label=f"MA-{ma_window}")

    ax.set_yscale("log")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="upper right")
    add_phase_boundary(ax, boundary)
    k = max(1, len(ma) // 5)
    return {"ma_early": float(ma[:k].mean()), "ma_late": float(ma[-k:].mean())}


def plot_smooth_stability(ax, its: np.ndarray, abs_adv: np.ndarray, ma_window: int, boundary: int) -> None:
    ep_x, ep_y, ep_std = episode_aggregate(its, abs_adv)
    sx, sy = smooth_interp(ep_x, ep_y)
    ax.fill_between(ep_x, np.maximum(ep_y - ep_std, 0), ep_y + ep_std, color="#c7e9c0", alpha=0.35, linewidth=0)
    ax.plot(sx, sy, color="#238b45", linewidth=2.4, label="|A| episode mean (interp.)")
    ax.plot(ep_x, ep_y, "o", color="#238b45", markersize=4, alpha=0.7)

    ma = moving_average(abs_adv, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#74c476", linewidth=1.2, linestyle="--", alpha=0.7, label=f"|A| MA-{ma_window}")
    ax.axhline(float(np.mean(ma)), color="gray", linestyle=":", alpha=0.8, label=f"overall mean={np.mean(ma):.3f}")

    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("|Advantage|")
    ax.set_title("(c) |A_t| stability (episode-aggregated)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5)
    add_phase_boundary(ax, boundary)


def plot_smooth_qoe(ax, its: np.ndarray, qoe: np.ndarray, ma_window: int, boundary: int) -> dict[str, float]:
    ep_x, ep_y, _ = episode_aggregate(its, qoe)
    sx, sy = smooth_interp(ep_x, ep_y)
    ax.plot(sx, sy, color="#e6550d", linewidth=2.4, label="QoE episode mean (interp.)")
    ax.plot(ep_x, ep_y, "o", color="#fd8d3c", markersize=4, alpha=0.7)

    ma = moving_average(qoe, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    ax.plot(mx, ma, color="#fdae6b", linewidth=1.2, linestyle="--", alpha=0.75, label=f"QoE MA-{ma_window}")

    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("QoE")
    ax.set_title("(d) QoE (episode-aggregated)")
    ax.set_ylim(82, 92)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5)
    add_phase_boundary(ax, boundary)
    k = max(1, len(ma) // 5)
    return {"ma_start": float(ma[0]), "ma_end": float(ma[-1])}


def plot_phase2_episode_bar(out_dir: Path, phase2_reward_csv: Path, boundary: int) -> None:
    its, rw = load_metric_series(phase2_reward_csv, "avg_reward")
    ep_x, ep_y, ep_std = episode_aggregate(its, rw)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = [f"ep{i + 1}" for i in range(ep_y.size)]
    xpos = np.arange(ep_y.size)
    ax.bar(xpos, ep_y, yerr=ep_std, color="#6baed6", edgecolor="#2171b5", capsize=3, alpha=0.9)
    ax.axhline(float(np.mean(ep_y)), color="#d62728", linestyle="--", linewidth=1.5, label=f"mean={np.mean(ep_y):.4f}")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Episode-mean Rt-group reward")
    ax.set_xlabel("Phase 2 episode (σ=0, frozen policy)")
    ax.set_title("Phase 2 repeatability: 10-episode means (iter > {:,})".format(boundary))
    ax.set_ylim(0.65, 0.78)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png = out_dir / "convergence_phase2_episode_bar.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smooth reviewer-facing convergence plots")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ma-window", type=int, default=10000)
    parser.add_argument("--phase-boundary", type=int, default=0)
    parser.add_argument(
        "--phase2-reward-csv",
        type=Path,
        default=NS3_ROOT / "GOLD_Training_results/reference_train_phase2/convergence_reward_iterations_clean.csv",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    summary_csv = out_dir / "convergence_trace_summary.csv"
    reward_csv = out_dir / "convergence_reward_iterations_clean.csv"
    loss_csv = out_dir / "convergence_loss_iterations_clean.csv"
    policy_csv = out_dir / "convergence_policy_iterations.csv"
    qoe_csv = out_dir / "convergence_qoe_iterations.csv"

    boundary = args.phase_boundary or load_phase_boundary(summary_csv)

    rw_it, rw = load_reward_series(reward_csv, summary_csv, max_iter=None)
    loss_it, abs_adv = load_metric_series(loss_csv, "abs_advantage")
    pol_it, dtheta = load_metric_series(policy_csv, "delta_theta_norm")
    _, theta_norm = load_metric_series(policy_csv, "theta_norm")
    mask = theta_norm > 0.0
    pol_it, dtheta = pol_it[mask], dtheta[mask]
    qoe_it, qoe = load_metric_series(qoe_csv, "qoe")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    rw_stats = plot_smooth_reward(axes[0, 0], rw_it, rw, args.ma_window, boundary)
    dt_stats = plot_smooth_log_metric(
        axes[0, 1], pol_it, dtheta, args.ma_window, boundary,
        "(b) ||Δθ|| (episode-aggregated, log scale)", "||Δθ||", "#9467bd",
    )
    plot_smooth_stability(axes[1, 0], loss_it, abs_adv, args.ma_window, boundary)
    qoe_stats = plot_smooth_qoe(axes[1, 1], qoe_it, qoe, args.ma_window, boundary)

    fig.suptitle(
        "OSCC-Bandit convergence (smoothed): episode means + MA-{:d}".format(args.ma_window),
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    out_png = out_dir / "convergence_evidence_combined_smooth.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Standalone episode-mean reward panel (paper inset / single-column)
    ep_x, ep_y, ep_std = episode_aggregate(rw_it, rw)
    fig2, ax2 = plt.subplots(figsize=(8.5, 4.5))
    sx, sy = smooth_interp(ep_x, ep_y)
    ax2.fill_between(ep_x, ep_y - ep_std, ep_y + ep_std, color="#deebf7", alpha=0.5)
    ax2.plot(sx, sy, color="#08519c", linewidth=2.6, label="episode mean")
    ax2.plot(ep_x, ep_y, "o", color="#2171b5", markersize=5)
    add_phase_boundary(ax2, boundary)
    ax2.set_xlabel("Policy update (iteration)")
    ax2.set_ylabel("Episode-mean Rt-group reward")
    ax2.set_title("Reward convergence (30 episodes, AItrans_3)")
    ax2.set_ylim(0.62, 0.88)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    ep_png = out_dir / "convergence_episode_reward_smooth.png"
    fig2.savefig(ep_png, dpi=220, bbox_inches="tight")
    plt.close(fig2)

    if args.phase2_reward_csv.is_file():
        plot_phase2_episode_bar(out_dir, args.phase2_reward_csv, boundary)

    stats_path = out_dir / "convergence_evidence_combined_smooth_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"phase_boundary={boundary}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"n_episodes={int(rw_stats['n_episodes'])}\n")
        f.write(f"episode_reward_start={rw_stats['ep_start']:.4f}\n")
        f.write(f"episode_reward_end={rw_stats['ep_end']:.4f}\n")
        f.write(f"delta_theta_ma_early={dt_stats['ma_early']:.6e}\n")
        f.write(f"delta_theta_ma_late={dt_stats['ma_late']:.6e}\n")
        f.write(f"qoe_ma_start={qoe_stats['ma_start']:.4f}\n")
        f.write(f"qoe_ma_end={qoe_stats['ma_end']:.4f}\n")
        f.write("note=episode_aggregated_no_raw_spikes\n")

    print(f"Saved: {out_png}")
    print(f"Saved: {ep_png}")
    print(f"Saved: {stats_path}")
    print(
        f"Episodes={int(rw_stats['n_episodes'])} reward {rw_stats['ep_start']:.3f}->{rw_stats['ep_end']:.3f}; "
        f"boundary@{boundary}"
    )


if __name__ == "__main__":
    main()
