#!/usr/bin/env python3
"""Plot episode-level convergence (smoother than per-rt-group MA)."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_episode_means(output_dir: Path, prefix: str) -> tuple[list[int], list[float], list[float]]:
    pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
    episodes: dict[int, float] = {}
    qoe_map: dict[int, float] = {}
    for reward_path in sorted(output_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        m = pattern.search(reward_path.name)
        if not m:
            continue
        ep = int(m.group(1))
        rewards: list[float] = []
        with reward_path.open(newline="") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("#") or row[0] == "frame_id":
                    continue
                try:
                    rewards.append(float(row[4]))
                except ValueError:
                    continue
        if rewards:
            episodes[ep] = float(np.mean(rewards))
        qoe_path = reward_path.name.replace("_Frame-Rt-Reward.csv", "_OSCC_qoe.csv")
        qoe_path = reward_path.parent / qoe_path.replace(
            reward_path.name.split("_Frame-Rt-Reward.csv")[0].split("_mu=")[0] + "_OSCC_qoe.csv",
            "",
        )
        # simpler: replace suffix
        qoe_candidates = list(output_dir.glob(reward_path.name.replace("Frame-Rt-Reward", "OSCC_qoe")))
        if qoe_candidates:
            qvals: list[float] = []
            with qoe_candidates[0].open(newline="") as f:
                for row in csv.reader(f):
                    if not row or row[0].startswith("#") or row[0] == "frame_id":
                        continue
                    try:
                        qvals.append(float(row[10]))
                    except (ValueError, IndexError):
                        continue
            if qvals:
                qoe_map[ep] = float(np.mean(qvals))
    eps = sorted(episodes)
    return eps, [episodes[e] for e in eps], [qoe_map.get(e, np.nan) for e in eps]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    args = parser.parse_args()

    eps, rw, qoe = load_episode_means(args.output_dir, args.prefix)
    if not eps:
        raise SystemExit("No episode data found")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.array(eps)
    axes[0].plot(x, rw, "o-", color="#08519c", linewidth=2, markersize=6, label="episode mean")
    if len(rw) >= 3:
        ma = np.convolve(rw, np.ones(3) / 3, mode="valid")
        axes[0].plot(x[1:-1], ma, "--", color="#e6550d", linewidth=2, label="MA-3")
    axes[0].set_xlabel("Episode (repeat on same trace)")
    axes[0].set_ylabel("Mean Rt-group reward")
    axes[0].set_title("(a) Episode-level reward")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    qoe_valid = [(e, q) for e, q in zip(eps, qoe) if not np.isnan(q)]
    if qoe_valid:
        ex, qv = zip(*qoe_valid)
        axes[1].plot(ex, qv, "o-", color="#e6550d", linewidth=2, markersize=6, label="episode mean QoE")
        if len(qv) >= 3:
            ma = np.convolve(list(qv), np.ones(3) / 3, mode="valid")
            axes[1].plot(list(ex)[1:-1], ma, "--", color="#08519c", linewidth=2, label="MA-3")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("QoE")
    axes[1].set_title("(b) Episode-level QoE")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle("Episode-level convergence (same trace repeated)", fontsize=12, y=1.02)
    fig.tight_layout()
    out = args.output_dir / "episode_level_convergence.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    print(f"Reward ep1={rw[0]:.3f} ep{eps[-1]}={rw[-1]:.3f}")


if __name__ == "__main__":
    main()
