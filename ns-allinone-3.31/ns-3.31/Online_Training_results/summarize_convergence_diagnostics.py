#!/usr/bin/env python3
"""Summarize hold-out eval and single-trace repeat diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def mean_qoe(path: Path) -> float | None:
    vals: list[float] = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "frame_id":
                continue
            try:
                vals.append(float(row[10]))
            except (ValueError, IndexError):
                continue
    return float(np.mean(vals)) if vals else None


def mean_reward(path: Path) -> float | None:
    vals: list[float] = []
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "frame_id":
                continue
            try:
                vals.append(float(row[4]))
            except (ValueError, IndexError):
                continue
    return float(np.mean(vals)) if vals else None


def delta_theta_stats(trace_path: Path) -> dict[str, float]:
    dts: list[float] = []
    with trace_path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 9:
                continue
            try:
                dts.append(float(raw[8]))
            except ValueError:
                continue
    if not dts:
        return {}
    arr = np.array(dts, dtype=np.float64)
    w = min(1000, len(arr))
    ma = np.convolve(arr, np.ones(w) / w, mode="valid")
    q = max(1, len(ma) // 4)
    return {
        "n_updates": float(len(arr)),
        "delta_theta_median": float(np.median(arr)),
        "delta_theta_ma_early": float(ma[:q].mean()),
        "delta_theta_ma_late": float(ma[-q:].mean()),
        "delta_theta_ma_ratio_late_early": float(ma[-q:].mean() / max(ma[:q].mean(), 1e-12)),
    }


def load_holdout_summary(summary_csv: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    return rows


def plot_holdout(rows: list[dict[str, object]], out_png: Path) -> None:
    traces = sorted({int(r["trace"]) for r in rows})
    models = sorted({str(r["model"]) for r in rows})
    x = np.arange(len(traces))
    width = 0.35 if len(models) == 2 else 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, metric, ylabel in [
        (axes[0], "mean_qoe", "Mean QoE"),
        (axes[1], "mean_reward", "Mean Rt-group reward"),
    ]:
        for i, model in enumerate(models):
            vals = []
            for t in traces:
                match = [r for r in rows if int(r["trace"]) == t and str(r["model"]) == model]
                vals.append(float(match[0][metric]) if match and match[0].get(metric) else np.nan)
            offset = (i - (len(models) - 1) / 2) * width
            ax.bar(x + offset, vals, width=width, label=model)
        ax.set_xticks(x)
        ax.set_xticklabels([str(t) for t in traces])
        ax.set_xlabel("Trace index")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    fig.suptitle("Hold-out / in-train eval: baseline μ=1 vs trained θ_final", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def plot_repeat(repeat_rows: list[dict[str, object]], out_png: Path) -> None:
    eps = [int(r["episode"]) for r in repeat_rows]
    early = [float(r["delta_theta_ma_early"]) for r in repeat_rows]
    late = [float(r["delta_theta_ma_late"]) for r in repeat_rows]
    reward = [float(r["mean_reward"]) for r in repeat_rows if r.get("mean_reward")]

    fig, ax1 = plt.subplots(figsize=(7.8, 4.8))
    ax1.plot(eps, early, "o-", color="#9467bd", label="||Δθ|| MA early-Q")
    ax1.plot(eps, late, "s-", color="#1f77b4", label="||Δθ|| MA late-Q")
    ax1.set_yscale("log")
    ax1.set_xlabel("Repeat episode on same trace")
    ax1.set_ylabel("||Δθ|| (log scale)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    if reward:
        ax2 = ax1.twinx()
        ax2.plot(eps[: len(reward)], reward, "^--", color="#d62728", alpha=0.8, label="mean reward")
        ax2.set_ylabel("Mean Rt-group reward", color="#d62728")
    ax1.set_title("Single-trace repeat (AItrans_3): policy stabilization within fixed environment")
    lines1, labels1 = ax1.get_legend_handles_labels()
    if reward:
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    else:
        ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-dir", type=Path, required=True)
    args = parser.parse_args()

    diag = args.diag_dir
    holdout_csv = diag / "holdout_eval_summary.csv"
    repeat_csv = diag / "single_trace_repeat_summary.csv"

    if holdout_csv.is_file():
        rows = load_holdout_summary(holdout_csv)
        plot_holdout(rows, diag / "holdout_eval_fig.png")
        print(f"Saved: {diag / 'holdout_eval_fig.png'}")

    if repeat_csv.is_file():
        with repeat_csv.open(newline="") as f:
            repeat_rows = list(csv.DictReader(f))
        plot_repeat(repeat_rows, diag / "single_trace_repeat_fig.png")
        print(f"Saved: {diag / 'single_trace_repeat_fig.png'}")

    report = diag / "diagnostics_report.txt"
    with report.open("w") as f:
        if holdout_csv.is_file():
            f.write("=== Hold-out eval ===\n")
            for row in load_holdout_summary(holdout_csv):
                f.write(
                    f"trace={row['trace']} model={row['model']} "
                    f"qoe={row.get('mean_qoe','')} reward={row.get('mean_reward','')} "
                    f"holdout={row.get('holdout','')}\n"
                )
        if repeat_csv.is_file():
            f.write("\n=== Single-trace repeat ===\n")
            with repeat_csv.open() as rf:
                f.write(rf.read())
    print(f"Saved: {report}")


if __name__ == "__main__":
    main()
