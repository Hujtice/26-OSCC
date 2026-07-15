#!/usr/bin/env python3
"""Rebuild + plot reward / surrogate-loss / ||Δθ|| from bandit_repro run archives."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if y.size == 0:
        return y
    window = max(1, min(window, int(y.size)))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def load_trace(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as f:
        for raw in csv.reader(f):
            if not raw or raw[0].startswith("#") or raw[0] == "update":
                continue
            if len(raw) < 9:
                continue
            try:
                rows.append(
                    {
                        "local_update": int(float(raw[0])),
                        "reward": float(raw[1]),
                        "surrogate_loss": float(raw[4]),
                        "abs_advantage": float(raw[5]),
                        "mu_pred": float(raw[6]),
                        "theta_norm": float(raw[7]),
                        "delta_theta_norm": float(raw[8]),
                        "delta_mu": float(raw[9]) if len(raw) > 9 else 0.0,
                    }
                )
            except ValueError:
                continue
    return rows


def rebuild(run_dir: Path) -> tuple[Path, Path, Path, int]:
    summary = run_dir / "train_summary.csv"
    archives = run_dir / "archives"
    if not summary.is_file():
        raise SystemExit(f"missing {summary}")

    reward_rows, loss_rows, policy_rows = [], [], []
    n_traces = 0
    with summary.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status", "").startswith("failed"):
                continue
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            start = int(float(row["start_updates"]))
            end = int(float(row["end_updates"]))
            path = archives / f"ep{epoch}_t{trace}_learner_training_trace.csv"
            if not path.is_file():
                print(f"WARN missing trace {path.name}")
                continue
            batch = load_trace(path)
            if not batch:
                continue
            n_traces += 1
            for item in batch:
                # Prefer cumulative global step from live model updates.
                it = start + int(item["local_update"])
                if it > end:
                    it = end
                reward_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": it,
                        "avg_reward": item["reward"],
                    }
                )
                loss_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": it,
                        "surrogate_loss": item["surrogate_loss"],
                        "abs_advantage": item["abs_advantage"],
                    }
                )
                policy_rows.append(
                    {
                        "epoch": epoch,
                        "trace": trace,
                        "iteration": it,
                        "delta_theta_norm": item["delta_theta_norm"],
                        "delta_mu": item["delta_mu"],
                        "mu_pred": item["mu_pred"],
                        "theta_norm": item["theta_norm"],
                        "abs_advantage": item["abs_advantage"],
                    }
                )

    reward_rows.sort(key=lambda r: r["iteration"])
    loss_rows.sort(key=lambda r: r["iteration"])
    policy_rows.sort(key=lambda r: r["iteration"])

    rew_csv = run_dir / "convergence_reward_iterations.csv"
    loss_csv = run_dir / "convergence_loss_iterations.csv"
    pol_csv = run_dir / "convergence_policy_iterations.csv"

    with rew_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "trace", "iteration", "avg_reward"])
        w.writeheader()
        w.writerows(reward_rows)
    with loss_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["epoch", "trace", "iteration", "surrogate_loss", "abs_advantage"]
        )
        w.writeheader()
        w.writerows(loss_rows)
    with pol_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "trace",
                "iteration",
                "delta_theta_norm",
                "delta_mu",
                "mu_pred",
                "theta_norm",
                "abs_advantage",
            ],
        )
        w.writeheader()
        w.writerows(policy_rows)

    print(f"traces={n_traces} reward_rows={len(reward_rows)} loss={len(loss_rows)} policy={len(policy_rows)}")
    return rew_csv, loss_csv, pol_csv, n_traces


def series_mean(path: Path, x_key: str, y_key: str) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[int, list[float]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            it = int(row[x_key])
            buckets.setdefault(it, []).append(float(row[y_key]))
    xs = np.array(sorted(buckets), dtype=np.int64)
    ys = np.array([float(np.mean(buckets[i])) for i in xs], dtype=np.float64)
    return xs, ys


def plot_ma(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    title: str,
    ylabel: str,
    color: str,
    *,
    logy: bool = False,
    mark_best: int | None = None,
) -> None:
    if x.size == 0:
        ax.set_title(title + " (empty)")
        return
    ax.plot(x, y, color=color, alpha=0.18, linewidth=0.6, label="raw")
    ma = moving_average(y, window)
    x_ma = x[window - 1 :]
    ax.plot(x_ma, ma, color=color, linewidth=2.0, label=f"MA-{window}")
    if mark_best is not None and x.min() <= mark_best <= x.max():
        ax.axvline(mark_best, color="gray", linestyle="--", linewidth=1.2, label=f"best ckpt @{mark_best}")
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Update iteration")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
    ax.grid(True, alpha=0.3)
    if logy:
        ax.set_yscale("log")
    ax.legend(fontsize=9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=Path("GOLD_Training_results/bandit_repro_qoe_select_115"),
    )
    ap.add_argument("--ma-window", type=int, default=3000)
    ap.add_argument(
        "--best-updates",
        type=int,
        default=117245,
        help="Vertical marker for selected best freeze ckpt (ep1_t10)",
    )
    args = ap.parse_args()
    run_dir = args.run_dir
    if not run_dir.is_absolute():
        run_dir = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31") / run_dir

    rew_csv, loss_csv, pol_csv, _ = rebuild(run_dir)
    out = run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    x_r, y_r = series_mean(rew_csv, "iteration", "avg_reward")
    x_l, y_l = series_mean(loss_csv, "iteration", "surrogate_loss")
    x_a, y_a = series_mean(loss_csv, "iteration", "abs_advantage")
    x_d, y_d = series_mean(pol_csv, "iteration", "delta_theta_norm")

    # 1) Reward
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_ma(
        ax,
        x_r,
        y_r,
        args.ma_window,
        "Bandit repro: group reward vs update",
        "Reward",
        "#1f77b4",
        mark_best=args.best_updates,
    )
    fig.tight_layout()
    p1 = out / "reward_convergence.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2) Loss + |A|
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    plot_ma(
        axes[0],
        x_l,
        np.abs(y_l),
        args.ma_window,
        "Surrogate loss |L| = |−A·μ|",
        "|surrogate loss|",
        "#d62728",
        logy=True,
        mark_best=args.best_updates,
    )
    plot_ma(
        axes[1],
        x_a,
        y_a,
        args.ma_window,
        "Advantage magnitude |A|",
        "|advantage|",
        "#ff7f0e",
        logy=True,
        mark_best=args.best_updates,
    )
    fig.tight_layout()
    p2 = out / "loss_advantage_convergence.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3) Gradient proxy ||Δθ||
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_ma(
        ax,
        x_d,
        y_d,
        args.ma_window,
        "Policy update norm ||Δθ|| (gradient step size proxy)",
        "||Δθ||",
        "#9467bd",
        logy=True,
        mark_best=args.best_updates,
    )
    fig.tight_layout()
    p3 = out / "delta_theta_convergence.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 4) Combined 1x3
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    plot_ma(axes[0], x_r, y_r, args.ma_window, "(a) Reward", "Reward", "#1f77b4", mark_best=args.best_updates)
    plot_ma(
        axes[1],
        x_l,
        np.abs(y_l),
        args.ma_window,
        "(b) |surrogate loss|",
        "|L|",
        "#d62728",
        logy=True,
        mark_best=args.best_updates,
    )
    plot_ma(
        axes[2],
        x_d,
        y_d,
        args.ma_window,
        "(c) ||Δθ||",
        "||Δθ||",
        "#9467bd",
        logy=True,
        mark_best=args.best_updates,
    )
    fig.suptitle("Bandit repro SEED=115 convergence (paper-QoE best @ ep1_t10)", fontsize=13, y=1.03)
    fig.tight_layout()
    p4 = out / "convergence_combined.png"
    fig.savefig(p4, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Also invoke classic GOLD stylers if available
    try:
        import subprocess

        ns3 = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
        subprocess.run(
            [
                "python3",
                str(ns3 / "Online_Training_results/plot_reward_convergence_mpafec.py"),
                "--iter-csv",
                str(rew_csv),
                "--out",
                str(out / "reward_convergence_mpafec.png"),
                "--title",
                "OSCC Bandit repro: group reward convergence",
                "--label",
                "Bandit-repro-115",
                "--ma-window",
                str(args.ma_window),
                "--no-clean",
            ],
            check=False,
        )
        subprocess.run(
            [
                "python3",
                str(ns3 / "Online_Training_results/plot_loss_convergence_mpafec.py"),
                "--loss-csv",
                str(loss_csv),
                "--out",
                str(out / "loss_convergence_mpafec.png"),
                "--title",
                "OSCC Bandit repro: surrogate loss convergence",
                "--ma-window",
                str(args.ma_window),
                "--no-clean",
            ],
            check=False,
        )
    except Exception as e:
        print("mpafec plot skip:", e)

    print("Saved:")
    for p in [p1, p2, p3, p4]:
        print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
