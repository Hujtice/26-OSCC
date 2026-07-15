#!/usr/bin/env python3
"""Plot bandit_repro run in the same 2x2 style as plot_convergence_combined.py."""

from __future__ import annotations

import argparse
import csv
import os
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
    load_metric_series,
    load_reward_series,
    plot_log_metric,
    plot_qoe,
    plot_reward_zoom,
    plot_stability,
)

# Avoid GOLD default exclude of (1,1)/(1,2) — those are valid here.
os.environ["OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE"] = "1"

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_RUN = NS3_ROOT / "GOLD_Training_results/bandit_repro_qoe_select_115"


def add_phase_boundary(axes, boundary: int, label: str = "Epoch-2 start") -> None:
    for ax in np.ravel(axes):
        ax.axvline(boundary, color="#444444", linestyle=":", linewidth=1.2, alpha=0.75)
    ax0 = np.ravel(axes)[0]
    ymin, ymax = ax0.get_ylim()
    ax0.text(
        boundary,
        ymax * 0.98,
        f"  {label}",
        fontsize=8,
        color="#444444",
        va="top",
    )


def build_summary(run_dir: Path) -> Path:
    """train_summary.csv -> convergence_trace_summary.csv (filter-compatible)."""
    src = run_dir / "train_summary.csv"
    dst = run_dir / "convergence_trace_summary.csv"
    out_rows = []
    with src.open(newline="") as f:
        for row in csv.DictReader(f):
            if not str(row.get("status", "")).startswith("success"):
                continue
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            start = int(float(row["start_updates"]))
            end = int(float(row["end_updates"]))
            # Prefer training-trace length as n_rt_groups
            tr = run_dir / "archives" / f"ep{epoch}_t{trace}_learner_training_trace.csv"
            n = max(end - start, 1)
            if tr.is_file():
                with tr.open() as tf:
                    n = sum(1 for line in tf if line and not line.startswith("#") and not line.startswith("update"))
            out_rows.append(
                {
                    "epoch": epoch,
                    "trace": trace,
                    "start_updates": start,
                    "end_updates": end,
                    "n_rt_groups": n,
                    "mean_avg_reward": 0.0,
                    "baseline": 0.0,
                    "theta_norm": 0.0,
                }
            )
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "trace",
                "start_updates",
                "end_updates",
                "n_rt_groups",
                "mean_avg_reward",
                "baseline",
                "theta_norm",
            ],
        )
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote summary {dst} rows={len(out_rows)}")
    return dst


def build_qoe_iterations(run_dir: Path, summary_csv: Path) -> Path:
    out_csv = run_dir / "convergence_qoe_iterations.csv"
    out_rows = []

    def map_iters(n: int, start: int, end: int) -> list[int]:
        if n <= 0:
            return []
        span = max(end - start, 1)
        return [start + int(round((idx + 1) * span / n)) for idx in range(n)]

    def load_qoe(path: Path) -> list[float]:
        vals = []
        with path.open(newline="") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("#") or row[0] == "frame_id":
                    continue
                try:
                    vals.append(float(row[10]))  # qoe column in OSCC_qoe.csv
                except (ValueError, IndexError):
                    continue
        return vals

    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            start = int(row["start_updates"])
            end = int(row["end_updates"])
            # repro_115_ep{E}_t{T}_..._OSCC_qoe.csv in run root
            cands = sorted(run_dir.glob(f"repro_*_ep{epoch}_t{trace}_*_OSCC_qoe.csv"))
            archived = run_dir / "archives" / f"ep{epoch}_t{trace}_OSCC_qoe.csv"
            path = cands[0] if cands else (archived if archived.is_file() else None)
            if path is None:
                print(f"WARN missing QoE ep{epoch} t{trace}")
                continue
            vals = load_qoe(path)
            for it, q in zip(map_iters(len(vals), start, end), vals):
                out_rows.append({"epoch": epoch, "trace": trace, "iteration": it, "qoe": q})
            print(f"QoE ep{epoch} t{trace}: {len(vals)} from {path.name}")

    out_rows.sort(key=lambda r: (int(r["iteration"]), int(r["epoch"]), int(r["trace"])))
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "trace", "iteration", "qoe"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {len(out_rows)} QoE rows -> {out_csv}")
    return out_csv


def ensure_clean_csvs(run_dir: Path) -> None:
    reward_in = run_dir / "convergence_reward_iterations.csv"
    loss_in = run_dir / "convergence_loss_iterations.csv"
    if not reward_in.is_file() or not loss_in.is_file():
        raise SystemExit("Missing reward/loss iteration CSVs; run plot_bandit_repro_convergence.py first.")
    # For this style plot, clean == raw copy (no GOLD default excludes)
    for src, dst_name in [
        (reward_in, "convergence_reward_iterations_clean.csv"),
        (loss_in, "convergence_loss_iterations_clean.csv"),
    ]:
        dst = run_dir / dst_name
        dst.write_bytes(src.read_bytes())
        print(f"Copied {dst.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument(
        "--phase-boundary",
        type=int,
        default=0,
        help="0=end of epoch 1 from summary",
    )
    parser.add_argument("--best-updates", type=int, default=117245)
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else NS3_ROOT / args.run_dir
    summary_csv = build_summary(run_dir)
    ensure_clean_csvs(run_dir)
    if not (run_dir / "convergence_policy_iterations.csv").is_file():
        raise SystemExit("Missing convergence_policy_iterations.csv")
    build_qoe_iterations(run_dir, summary_csv)

    reward_csv = run_dir / "convergence_reward_iterations_clean.csv"
    loss_csv = run_dir / "convergence_loss_iterations_clean.csv"
    policy_csv = run_dir / "convergence_policy_iterations.csv"
    qoe_csv = run_dir / "convergence_qoe_iterations.csv"

    rw_it, rw = load_reward_series(reward_csv, summary_csv, max_iter=None)
    loss_it, abs_adv = load_metric_series(loss_csv, "abs_advantage")
    pol_it, dtheta = load_metric_series(policy_csv, "delta_theta_norm")
    _, theta_norm = load_metric_series(policy_csv, "theta_norm")
    mask = theta_norm > 0.0
    if mask.size == pol_it.size:
        pol_it, dtheta = pol_it[mask], dtheta[mask]
    qoe_it, qoe = load_metric_series(qoe_csv, "qoe")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    rw_stats = plot_reward_zoom(axes[0, 0], rw_it, rw, args.ma_window, max_iter=None)
    # Autoscale y for this run (default ylim 0.15–1.05 clips ~1.4 peaks)
    if rw.size:
        lo = float(np.nanpercentile(rw, 1))
        hi = float(np.nanpercentile(rw, 99))
        pad = 0.05 * max(hi - lo, 0.2)
        axes[0, 0].set_ylim(max(0.0, lo - pad), hi + pad)
    axes[0, 0].set_title("(a) Reward: multi-trace Bandit online learning")
    if args.best_updates > 0:
        axes[0, 0].axvline(
            args.best_updates,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            alpha=0.85,
            label="paper-QoE best",
        )
        axes[0, 0].legend(fontsize=8, loc="lower right")

    dt_stats = plot_log_metric(
        axes[0, 1],
        pol_it,
        dtheta,
        args.ma_window,
        "(b) ||Δθ|| (log scale)",
        "||Δθ||",
        "#9467bd",
    )
    plot_stability(axes[1, 0], loss_it, abs_adv, args.ma_window)
    axes[1, 0].set_title("(c) |A_t| stability")
    qoe_stats = plot_qoe(axes[1, 1], qoe_it, qoe, args.ma_window)

    boundary = args.phase_boundary
    if boundary <= 0 and summary_csv.is_file():
        with summary_csv.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) == 1]
        if rows:
            boundary = max(int(r["end_updates"]) for r in rows)
    if boundary > 0:
        add_phase_boundary(axes, boundary, label="Epoch-2 start")

    fig.suptitle(
        "OSCC-Bandit repro (SEED=115): reward / ||Δθ|| / |A| / frame QoE",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = fig_dir / "convergence_evidence_combined.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    stats_path = fig_dir / "convergence_evidence_combined_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"phase_boundary={boundary}\n")
        f.write(f"best_updates={args.best_updates}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"reward_ma_start={rw_stats['ma_start']:.4f}\n")
        f.write(f"reward_ma_end={rw_stats['ma_end']:.4f}\n")
        f.write(f"delta_theta_ma_early={dt_stats['ma_early']:.6e}\n")
        f.write(f"delta_theta_ma_late={dt_stats['ma_late']:.6e}\n")
        f.write(f"qoe_ma_start={qoe_stats['ma_start']:.4f}\n")
        f.write(f"qoe_ma_end={qoe_stats['ma_end']:.4f}\n")
        if rw_it.size:
            f.write(f"iter_range={int(rw_it.min())}..{int(rw_it.max())}\n")

    print(f"Saved: {out_png}")
    print(f"Saved: {stats_path}")
    print(
        f"Reward MA {rw_stats['ma_start']:.3f}->{rw_stats['ma_end']:.3f}; "
        f"||Δθ|| {dt_stats['ma_early']:.2e}->{dt_stats['ma_late']:.2e}; "
        f"boundary@{boundary}"
    )


if __name__ == "__main__":
    main()
