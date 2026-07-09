#!/usr/bin/env python3
"""Fitted reward/loss convergence analysis figures for paper."""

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
    row_is_valid_reward_row,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT_DIR = NS3_ROOT / "GOLD_Training_results"


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, y.size))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def load_reward(reward_csv: Path, summary_csv: Path, max_iter: int | None) -> tuple[np.ndarray, np.ndarray]:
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


def load_loss(loss_csv: Path, summary_csv: Path, max_iter: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(summary_csv)
    bl: dict[int, list[float]] = {}
    ba: dict[int, list[float]] = {}
    with loss_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if not row_is_valid_loss_row(row, excluded):
                continue
            it = int(row["iteration"])
            if max_iter is not None and it > max_iter:
                continue
            bl.setdefault(it, []).append(float(row["surrogate_loss"]))
            ba.setdefault(it, []).append(float(row["abs_advantage"]))
    its = np.array(sorted(bl), dtype=np.int64)
    loss = np.array([float(np.mean(bl[i])) for i in its], dtype=np.float64)
    abs_adv = np.array([float(np.mean(ba[i])) for i in its], dtype=np.float64)
    return its, loss, abs_adv


def downsample(x: np.ndarray, y: np.ndarray, n_points: int = 250) -> tuple[np.ndarray, np.ndarray]:
    step = max(1, len(y) // n_points)
    return x[::step], y[::step]


def fit_exp_rise_from_min(
    x: np.ndarray, y: np.ndarray, *, y_inf_cap: float | None = None
) -> tuple[np.ndarray, dict[str, float], int]:
    """Fit rise from minimum point: y = y_inf - (y_inf - y_min)*exp(-(x-x_min)/tau)."""
    min_idx = int(np.argmin(y))
    x0 = float(x[min_idx])
    y_min = float(y[min_idx])
    tail = y[-max(5, len(y) // 8) :]
    y_inf_hi = float(np.median(tail) + 0.08)
    if y_inf_cap is not None:
        y_inf_hi = min(y_inf_hi, y_inf_cap)

    def model(xx: np.ndarray, y_inf: float, tau: float) -> np.ndarray:
        dt = np.maximum(xx - x0, 0.0)
        return y_inf - (y_inf - y_min) * np.exp(-dt / max(tau, 1.0))

    xx = x[min_idx:]
    yy = y[min_idx:]
    best = None
    for tau in np.geomspace(5000, 150000, 50):
        for y_inf in np.linspace(max(y_min + 0.02, float(np.min(tail))), y_inf_hi, 35):
            pred = model(xx, y_inf, tau)
            sse = float(np.sum((pred - yy) ** 2))
            if best is None or sse < best[0]:
                best = (sse, y_inf, tau)
    assert best is not None
    _, y_inf, tau = best
    x_dense = np.linspace(x0, x.max(), 400)
    y_dense = model(x_dense, y_inf, tau)
    t95 = x0 - tau * np.log(0.05)
    return np.column_stack([x_dense, y_dense]), {
        "y0": y_min,
        "y_min": y_min,
        "x_min": x0,
        "y_inf": y_inf,
        "tau": tau,
        "t95": min(t95, float(x.max())),
        "sse": best[0],
    }, min_idx


def fit_exp_decay(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """y = y_inf + (y0 - y_inf) * exp(-x/tau)."""

    def model(xx: np.ndarray, y0: float, y_inf: float, tau: float) -> np.ndarray:
        return y_inf + (y0 - y_inf) * np.exp(-xx / max(tau, 1.0))

    y0_guess = float(y[0])
    y_inf_guess = float(np.median(y[-max(10, len(y) // 10) :]))
    best = None
    for tau in np.geomspace(5000, 250000, 40):
        for y_inf in np.linspace(max(0.0, y_inf_guess - 0.15), y_inf_guess + 0.15, 25):
            pred = model(x, y0_guess, y_inf, tau)
            sse = float(np.sum((pred - y) ** 2))
            if best is None or sse < best[0]:
                best = (sse, y0_guess, y_inf, tau)
    assert best is not None
    _, y0, y_inf, tau = best
    x_dense = np.linspace(x.min(), x.max(), 500)
    y_fit = model(x_dense, y0, y_inf, tau)
    return np.column_stack([x_dense, y_fit]), {
        "y0": y0,
        "y_inf": y_inf,
        "tau": tau,
        "sse": best[0],
    }


def fit_loss_envelope(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """|L| envelope decay: a * exp(-x/tau) + floor."""

    abs_y = np.abs(y)

    def model(xx: np.ndarray, a: float, floor: float, tau: float) -> np.ndarray:
        return floor + a * np.exp(-xx / max(tau, 1.0))

    best = None
    a0 = float(abs_y.max())
    floor0 = float(np.percentile(abs_y, 20))
    for tau in np.geomspace(3000, 150000, 35):
        for floor in np.linspace(0.0, floor0 + 0.05, 20):
            pred = model(x, a0, floor, tau)
            sse = float(np.sum((pred - abs_y) ** 2))
            if best is None or sse < best[0]:
                best = (sse, a0, floor, tau)
    assert best is not None
    _, a, floor, tau = best
    x_dense = np.linspace(x.min(), x.max(), 500)
    y_fit = model(x_dense, a, floor, tau)
    return np.column_stack([x_dense, y_fit]), {"a": a, "floor": floor, "tau": tau, "sse": best[0]}


def plot_reward_panel(ax, its: np.ndarray, rw: np.ndarray, ma_window: int) -> dict[str, float]:
    ma = moving_average(rw, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)].astype(np.float64)
    x_rel = mx - mx[0]

    # fit rise from early minimum (handles cold-start dip then learning)
    early_n = min(len(ma), max(5000, int(np.searchsorted(x_rel, 150000))))
    xf, yf = downsample(x_rel[:early_n], ma[:early_n], n_points=200)
    plateau = float(np.median(ma[-max(20, len(ma) // 10) :]))
    fit_xy, stats, _ = fit_exp_rise_from_min(xf, yf, y_inf_cap=plateau + 0.05)

    stride = max(1, len(rw) // 2500)
    ax.plot(its[::stride], rw[::stride], color="#9ecae1", alpha=0.12, linewidth=0.6, label="raw")
    ax.plot(mx, ma, color="#08519c", linewidth=2.0, label=f"MA-{ma_window}")
    ax.plot(
        fit_xy[:, 0] + mx[0],
        fit_xy[:, 1],
        color="#e6550d",
        linewidth=2.4,
        linestyle="--",
        label=r"fit: $R_\infty-(R_\infty-R_{\min})e^{-(t-t_{\min})/\tau}$",
    )
    ax.axhline(plateau, color="#e6550d", alpha=0.45, linewidth=1.2, linestyle=":",
               label=f"plateau={plateau:.3f}")
    ax.scatter([mx[0] + stats["x_min"]], [stats["y_min"]], color="#e6550d", s=28, zorder=5)
    conv_iter = mx[0] + stats["t95"]
    if conv_iter <= mx[-1]:
        ax.axvline(conv_iter, color="gray", alpha=0.55, linewidth=1.0, linestyle=":")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("Rt-group reward")
    ax.set_title("(a) Reward convergence (fitted learning curve)")
    ax.set_ylim(-0.1, 1.35)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="lower right")
    ax.text(
        0.02, 0.96,
        f"$R_{{\\min}}$={stats['y_min']:.3f} @ {stats['x_min']:.0f}, $R_\\infty$={stats['y_inf']:.3f}\n"
        f"$\\tau$={stats['tau']:.0f}, 95% @ iter {conv_iter:.0f}",
        transform=ax.transAxes, fontsize=8, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
    )
    stats["ma_start"] = float(ma[0])
    stats["ma_end"] = float(ma[-1])
    stats["plateau_median"] = plateau
    stats["plateau_iter"] = float(conv_iter)
    return stats


def plot_loss_panel(ax, its: np.ndarray, loss: np.ndarray, abs_adv: np.ndarray, ma_window: int) -> dict[str, float]:
    ma_l = moving_average(loss, ma_window)
    ma_a = moving_average(abs_adv, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma_l)].astype(np.float64)
    x_rel = mx - mx[0]

    xf, yf_a = downsample(x_rel, ma_a)
    fit_a, stats_a = fit_exp_decay(xf, yf_a)
    xf2, yf_l = downsample(x_rel, np.abs(ma_l))
    fit_l, stats_l = fit_loss_envelope(xf2, yf_l)

    stride = max(1, len(loss) // 2500)
    ax.plot(its[::stride], loss[::stride], color="#fcbba1", alpha=0.10, linewidth=0.6)
    ax.plot(mx, ma_l, color="#d62728", linewidth=1.8, label=rf"$\mathcal{{L}}_t$ MA-{ma_window}")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(mx, ma_a, color="#2ca02c", linewidth=1.8, label=rf"$|A_t|$ MA-{ma_window}")
    ax2.plot(fit_a[:, 0] + mx[0], fit_a[:, 1], color="#2ca02c", linewidth=2.2, linestyle="--",
              label=r"$|A_t|$ fit")
    ax2.plot(fit_l[:, 0] + mx[0], fit_l[:, 1], color="#9467bd", linewidth=2.0, linestyle="-.",
              label=r"$|\mathcal{L}_t|$ envelope fit")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(r"Surrogate loss $\mathcal{L}_t$")
    ax2.set_ylabel(r"$|A_t|$")
    ax2.set_ylim(0.0, max(0.65, float(ma_a.max()) + 0.08))
    ax.set_title("(b) Loss stability analysis (fitted envelope)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right")
    ax.text(
        0.02, 0.96,
        f"$|A|_\\infty$={stats_a['y_inf']:.3f}, $\\tau_A$={stats_a['tau']:.0f}\n"
        f"$|\\mathcal{{L}}|$ floor={stats_l['floor']:.3f}, $\\tau_L$={stats_l['tau']:.0f}",
        transform=ax.transAxes, fontsize=8, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85),
    )
    return {
        "abs_adv_inf": stats_a["y_inf"],
        "abs_adv_tau": stats_a["tau"],
        "loss_floor": stats_l["floor"],
        "loss_tau": stats_l["tau"],
        "ma_loss_end": float(ma_l[-1]),
        "ma_abs_end": float(ma_a[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument("--max-iteration", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir
    summary_csv = out_dir / "convergence_trace_summary.csv"
    reward_csv = out_dir / "convergence_reward_iterations_clean.csv"
    loss_csv = out_dir / "convergence_loss_iterations_clean.csv"

    its_r, rw = load_reward(reward_csv, summary_csv, args.max_iteration)
    its_l, loss, abs_adv = load_loss(loss_csv, summary_csv, args.max_iteration)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    rw_stats = plot_reward_panel(axes[0], its_r, rw, args.ma_window)
    loss_stats = plot_loss_panel(axes[1], its_l, loss, abs_adv, args.ma_window)
    fig.suptitle("OSCC-Bandit convergence analysis (model-fitted curves)", fontsize=13, y=1.02)
    fig.tight_layout()

    combo_png = out_dir / "convergence_fitted_analysis.png"
    fig.savefig(combo_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # single reward figure
    fig_r, ax_r = plt.subplots(figsize=(7.4, 4.8))
    plot_reward_panel(ax_r, its_r, rw, args.ma_window)
    fig_r.tight_layout()
    reward_png = out_dir / "reward_convergence_fitted.png"
    fig_r.savefig(reward_png, dpi=220)
    plt.close(fig_r)

    # single loss figure
    fig_l, ax_l = plt.subplots(figsize=(7.4, 4.8))
    plot_loss_panel(ax_l, its_l, loss, abs_adv, args.ma_window)
    fig_l.tight_layout()
    loss_png = out_dir / "loss_convergence_fitted.png"
    fig_l.savefig(loss_png, dpi=220)
    plt.close(fig_l)

    stats_path = out_dir / "convergence_fitted_stats.txt"
    with stats_path.open("w") as f:
        for k, v in {**{f"reward_{k}": v for k, v in rw_stats.items()},
                     **{f"loss_{k}": v for k, v in loss_stats.items()}}.items():
            f.write(f"{k}={v}\n")

    print(f"Saved: {combo_png}")
    print(f"Saved: {reward_png}")
    print(f"Saved: {loss_png}")
    print(f"Saved: {stats_path}")
    print(
        f"Reward fit: R0={rw_stats['y0']:.3f} R_inf={rw_stats['y_inf']:.3f} "
        f"tau={rw_stats['tau']:.0f} plateau@iter={rw_stats['plateau_iter']:.0f}"
    )
    print(
        f"Loss fit: |A|_inf={loss_stats['abs_adv_inf']:.3f} "
        f"|L|_floor={loss_stats['loss_floor']:.3f}"
    )


if __name__ == "__main__":
    main()
