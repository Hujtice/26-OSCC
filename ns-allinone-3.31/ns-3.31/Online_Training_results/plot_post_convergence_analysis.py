#!/usr/bin/env python3
"""Post-convergence (steady-state) analysis figure."""

from __future__ import annotations

import argparse
import csv
import re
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
    row_is_valid_loss_row,
    row_is_valid_reward_row,
)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results"


def read_conv_iter(stats_path: Path, fallback: int = 131336) -> int:
    if not stats_path.is_file():
        return fallback
    text = stats_path.read_text()
    m = re.search(r"reward_plateau_iter=([0-9.]+)", text)
    return int(float(m.group(1))) if m else fallback


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, y.size))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def load_series(csv_path: Path, col: str, conv_iter: int, valid_fn) -> tuple[np.ndarray, np.ndarray]:
    excluded = load_excluded_traces_from_summary(
        csv_path.parent / "convergence_trace_summary.csv"
    )
    buckets: dict[int, list[float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if not valid_fn(row, excluded):
                continue
            it = int(row["iteration"])
            if it < conv_iter:
                continue
            buckets.setdefault(it, []).append(float(row[col]))
    if not buckets:
        return np.array([]), np.array([])
    its = np.array(sorted(buckets), dtype=np.int64)
    vals = np.array([float(np.mean(buckets[i])) for i in its], dtype=np.float64)
    return its, vals


def load_policy(csv_path: Path, conv_iter: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    buckets_d: dict[int, list[float]] = {}
    buckets_m: dict[int, list[float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if float(row.get("theta_norm", 0)) <= 0:
                continue
            it = int(row["iteration"])
            if it < conv_iter:
                continue
            buckets_d.setdefault(it, []).append(float(row["delta_theta_norm"]))
            buckets_m.setdefault(it, []).append(float(row["delta_mu"]))
    its = np.array(sorted(buckets_d), dtype=np.int64)
    dtheta = np.array([float(np.mean(buckets_d[i])) for i in its])
    dmu = np.array([float(np.mean(buckets_m[i])) for i in its])
    return its, dtheta, dmu


def row_is_valid_qoe_row(row: dict[str, str], excluded: set[tuple[int, int]]) -> bool:
    epoch = int(row.get("epoch", 1))
    trace = int(row.get("trace", 0))
    if trace == 12:
        return False
    return (epoch, trace) not in excluded


def load_epoch2_traces(summary_csv: Path) -> tuple[list[int], list[float], list[float]]:
    excluded = DEFAULT_EXCLUDED_TRACES | {(1, 12)}
    traces, rewards, qoes = [], [], []
    qoe_csv = summary_csv.parent / "convergence_qoe_iterations.csv"
    qoe_by_trace: dict[int, list[float]] = {}
    if qoe_csv.is_file():
        with qoe_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                if int(row["epoch"]) != 2:
                    continue
                trace = int(row["trace"])
                if (2, trace) in excluded or trace == 12:
                    continue
                qoe_by_trace.setdefault(trace, []).append(float(row["qoe"]))

    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) != 2:
                continue
            trace = int(row["trace"])
            if (2, trace) in excluded or trace == 12:
                continue
            traces.append(trace)
            rewards.append(float(row["mean_avg_reward"]))
            qoe_list = qoe_by_trace.get(trace, [])
            qoes.append(float(np.mean(qoe_list)) if qoe_list else float("nan"))
    return traces, rewards, qoes


def steady_stats(vals: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "cv": float(np.std(vals) / max(abs(np.mean(vals)), 1e-9)),
        "p05": float(np.percentile(vals, 5)),
        "p95": float(np.percentile(vals, 95)),
    }


def plot_steady_ts(ax, its: np.ndarray, vals: np.ndarray, ma_window: int, *, ylabel: str, color: str, title: str):
    ma = moving_average(vals, ma_window)
    mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
    st = steady_stats(ma)
    stride = max(1, len(vals) // 2000)
    ax.plot(its[::stride], vals[::stride], color=color, alpha=0.10, linewidth=0.6)
    ax.plot(mx, ma, color=color, linewidth=2.1, label=f"MA-{ma_window}")
    ax.axhline(st["mean"], color="#d62728", linestyle="--", linewidth=1.3, label=f"mean={st['mean']:.3f}")
    ax.fill_between(mx, st["mean"] - st["std"], st["mean"] + st["std"], color="#d62728", alpha=0.10,
                    label=f"±1σ={st['std']:.3f}")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")
    ax.text(0.02, 0.97, f"CV={st['cv']:.3f}\n[{st['p05']:.3f}, {st['p95']:.3f}]",
            transform=ax.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85))
    return st


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--conv-iter", type=int, default=None)
    parser.add_argument("--ma-window", type=int, default=2000)
    args = parser.parse_args()

    out_dir = args.output_dir
    stats_path = out_dir / "convergence_fitted_stats.txt"
    conv_iter = args.conv_iter if args.conv_iter is not None else read_conv_iter(stats_path)

    its_r, rw = load_series(
        out_dir / "convergence_reward_iterations_clean.csv",
        "avg_reward",
        conv_iter,
        row_is_valid_reward_row,
    )
    its_q, qoe = load_series(
        out_dir / "convergence_qoe_iterations.csv",
        "qoe",
        conv_iter,
        row_is_valid_qoe_row,
    )
    its_l, loss = load_series(
        out_dir / "convergence_loss_iterations_clean.csv",
        "surrogate_loss",
        conv_iter,
        row_is_valid_loss_row,
    )
    _, abs_adv = load_series(
        out_dir / "convergence_loss_iterations_clean.csv",
        "abs_advantage",
        conv_iter,
        row_is_valid_loss_row,
    )
    policy_csv = out_dir / "convergence_policy_iterations.csv"
    its_p = dtheta = dmu = np.array([])
    if policy_csv.is_file():
        its_p, dtheta, dmu = load_policy(policy_csv, conv_iter)

    traces, ep2_rw, ep2_qoe = load_epoch2_traces(out_dir / "convergence_trace_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    fig.suptitle(
        f"Post-convergence steady-state analysis (iteration ≥ {conv_iter:,})",
        fontsize=13,
        y=1.01,
    )

    st_r = plot_steady_ts(
        axes[0, 0], its_r, rw, args.ma_window,
        ylabel="Rt-group reward", color="#08519c",
        title="(a) Reward after convergence",
    )
    st_q = plot_steady_ts(
        axes[0, 1], its_q, qoe, args.ma_window,
        ylabel="QoE", color="#e6550d",
        title="(b) QoE after convergence",
    )

    ax = axes[1, 0]
    if dtheta.size:
        st_dt = plot_steady_ts(
            ax, its_p, dtheta, args.ma_window,
            ylabel=r"$||\Delta\theta||$", color="#9467bd",
            title="(c) Parameter update norm (steady state)",
        )
        ax.set_yscale("log")
    else:
        st_dt = plot_steady_ts(
            ax, its_l, abs_adv, args.ma_window,
            ylabel=r"$|A_t|$", color="#2ca02c",
            title="(c) |Advantage| after convergence",
        )

    ax4 = axes[1, 1]
    x = np.arange(len(traces))
    w = 0.38
    ax4.bar(x - w / 2, ep2_rw, width=w, color="#6baed6", edgecolor="#2171b5", label="mean reward")
    valid_qoe = [q for q in ep2_qoe if not np.isnan(q)]
    if valid_qoe:
        qoe_norm = np.array(ep2_qoe, dtype=float)
        qoe_plot = np.where(np.isnan(qoe_norm), np.nanmean(qoe_norm), qoe_norm)
        ax4b = ax4.twinx()
        ax4b.bar(x + w / 2, qoe_plot, width=w, color="#fdae6b", edgecolor="#e6550d", alpha=0.85, label="mean QoE")
        ax4b.set_ylabel("QoE", color="#e6550d")
        ax4b.tick_params(axis="y", labelcolor="#e6550d")
    ax4.axhline(float(np.mean(ep2_rw)), color="#08519c", linestyle="--", alpha=0.7)
    ax4.set_xticks(x)
    ax4.set_xticklabels([str(t) for t in traces], fontsize=7)
    ax4.set_xlabel("Trace index (Epoch-2, skip 12)")
    ax4.set_ylabel("Mean Rt-group reward")
    ax4.set_title("(d) Epoch-2 per-trace performance (converged θ)")
    ax4.grid(True, axis="y", linestyle="--", alpha=0.35)
    lines1, labels1 = ax4.get_legend_handles_labels()
    if valid_qoe:
        lines2, labels2 = ax4b.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper right")
    else:
        ax4.legend(fontsize=7)
    ax4.text(
        0.02, 0.97,
        f"reward={np.mean(ep2_rw):.3f}±{np.std(ep2_rw):.3f}",
        transform=ax4.transAxes, fontsize=8, va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
    )

    fig.tight_layout()
    out_png = out_dir / "convergence_post_analysis.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = out_dir / "convergence_post_stats.txt"
    with report.open("w") as f:
        f.write(f"conv_iter={conv_iter}\n")
        f.write(f"post_samples_reward={len(rw)}\n")
        f.write(f"reward_mean={st_r['mean']:.4f}\n")
        f.write(f"reward_std={st_r['std']:.4f}\n")
        f.write(f"reward_cv={st_r['cv']:.4f}\n")
        f.write(f"qoe_mean={st_q['mean']:.4f}\n")
        f.write(f"qoe_std={st_q['std']:.4f}\n")
        if dtheta.size:
            f.write(f"delta_theta_mean={st_dt['mean']:.6e}\n")
            f.write(f"delta_theta_std={st_dt['std']:.6e}\n")
        f.write(f"epoch2_reward_mean={np.mean(ep2_rw):.4f}\n")
        f.write(f"epoch2_reward_std={np.std(ep2_rw):.4f}\n")

    print(f"Saved: {out_png}")
    print(f"Saved: {report}")
    print(f"Post-conv iter>={conv_iter}: reward={st_r['mean']:.3f}±{st_r['std']:.3f}, QoE={st_q['mean']:.1f}±{st_q['std']:.1f}")


if __name__ == "__main__":
    main()
