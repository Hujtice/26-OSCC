#!/usr/bin/env python3
"""Plot combined v2+phase2 convergence with phase boundary marker."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from plot_convergence_evidence import (  # noqa: E402
    format_k,
    load_metric_series,
    load_reward_series,
    moving_average,
    plot_log_metric,
    plot_qoe,
    plot_reward_zoom,
    plot_stability,
)
from convergence_filters import load_excluded_traces_from_summary  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results/reference_train_combined"


def add_phase_boundary(axes, boundary: int, label: str = "Phase 2") -> None:
    for ax in axes:
        ax.axvline(boundary, color="#444444", linestyle=":", linewidth=1.2, alpha=0.75)
    axes[0].text(
        boundary, axes[0].get_ylim()[1] * 0.98, f"  {label}",
        fontsize=8, color="#444444", va="top",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ma-window", type=int, default=500)
    parser.add_argument("--phase-boundary", type=int, default=0,
                        help="Vertical line x-position; 0 = auto-detect from summary")
    args = parser.parse_args()

    out_dir = args.output_dir
    summary_csv = out_dir / "convergence_trace_summary.csv"
    reward_csv = out_dir / "convergence_reward_iterations_clean.csv"
    loss_csv = out_dir / "convergence_loss_iterations_clean.csv"
    policy_csv = out_dir / "convergence_policy_iterations.csv"
    qoe_csv = out_dir / "convergence_qoe_iterations.csv"

    excluded = load_excluded_traces_from_summary(summary_csv if summary_csv.is_file() else None)

    rw_it, rw = load_reward_series(reward_csv, summary_csv, max_iter=None)
    loss_it, abs_adv = load_metric_series(loss_csv, "abs_advantage")
    pol_it, dtheta = load_metric_series(policy_csv, "delta_theta_norm")
    _, theta_norm = load_metric_series(policy_csv, "theta_norm")
    mask = theta_norm > 0.0
    pol_it, dtheta = pol_it[mask], dtheta[mask]
    qoe_it, qoe = load_metric_series(qoe_csv, "qoe")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    rw_stats = plot_reward_zoom(axes[0, 0], rw_it, rw, args.ma_window, max_iter=None)
    axes[0, 0].set_title("(a) Reward: Phase1 exploration + Phase2 exploitation")
    dt_stats = plot_log_metric(
        axes[0, 1], pol_it, dtheta, args.ma_window,
        "(b) ||Δθ|| (log scale)", "||Δθ||", "#9467bd",
    )
    plot_stability(axes[1, 0], loss_it, abs_adv, args.ma_window)
    axes[1, 0].set_title("(c) |A_t| stability")
    qoe_stats = plot_qoe(axes[1, 1], qoe_it, qoe, args.ma_window)
    boundary = args.phase_boundary
    if boundary <= 0 and summary_csv.is_file():
        import csv
        with summary_csv.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            boundary = int(rows[0]["end_updates"])
    if boundary > 0:
        add_phase_boundary(axes.ravel(), boundary)

    fig.suptitle(
        "OSCC-Bandit two-phase convergence: exploration learning + exploitation stabilization",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    out_png = out_dir / "convergence_evidence_combined.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    stats_path = out_dir / "convergence_evidence_combined_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"phase_boundary={boundary}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"reward_ma_start={rw_stats['ma_start']:.4f}\n")
        f.write(f"reward_ma_end={rw_stats['ma_end']:.4f}\n")
        f.write(f"delta_theta_ma_early={dt_stats['ma_early']:.6e}\n")
        f.write(f"delta_theta_ma_late={dt_stats['ma_late']:.6e}\n")
        f.write(f"qoe_ma_start={qoe_stats['ma_start']:.4f}\n")
        f.write(f"qoe_ma_end={qoe_stats['ma_end']:.4f}\n")
        f.write(f"iter_range={int(rw_it.min())}..{int(rw_it.max())}\n")

    print(f"Saved: {out_png}")
    print(f"Saved: {stats_path}")
    print(f"Reward MA {rw_stats['ma_start']:.3f}->{rw_stats['ma_end']:.3f}; boundary@{boundary}")


if __name__ == "__main__":
    main()
