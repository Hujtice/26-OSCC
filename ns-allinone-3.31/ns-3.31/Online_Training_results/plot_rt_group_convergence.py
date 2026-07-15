#!/usr/bin/env python3
"""Per-Rt-group reward/loss convergence analysis across training."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results/reference_train_combined"

# ── 字体大小（stacked 图）────────────────────────────────────────────
AXIS_LABEL_SIZE = 28
TICK_LABEL_SIZE = 24
TITLE_SIZE = 18
LEGEND_SIZE = 24
MARKER_SIZE = 8
LINE_WIDTH = 2

DEFAULT_RT_ORDER = [1, 2, 3, 4, 5, 6]


def style_axis(ax, *, xlabel: str | None = None, ylabel: str | None = None, title: str | None = None) -> None:
    if title is not None:
        ax.set_title(title, fontsize=AXIS_LABEL_SIZE)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_SIZE)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)


def style_panel_axis(
    ax,
    *,
    row: int,
    col: int,
    nrows: int,
    ncols: int,
    rt: int,
    xlabel: str,
    ylabel: str,
) -> None:
    """Shared edge labels: ylabel on left column only, xlabel on bottom row only."""
    ax.set_title(f"Rt={rt}", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(ylabel if col == 0 else "", fontsize=AXIS_LABEL_SIZE)
    ax.set_xlabel(xlabel if row == nrows - 1 else "", fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE)


def select_plot_rts(
    grouped: dict[int, list],
    rt_order: list[int] | None = None,
    min_count: int = 500,
) -> list[int]:
    order = rt_order if rt_order is not None else DEFAULT_RT_ORDER
    return [rt for rt in order if rt in grouped and len(grouped[rt]) >= min_count]


def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if y.size == 0:
        return np.array([])
    window = max(1, min(window, y.size))
    return np.convolve(y, np.ones(window) / window, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def load_episode_pairs(reward_path: Path, trace_path: Path) -> list[tuple[int, int, float, float, float]]:
    """Return rows: (iteration, rt, reward, abs_advantage, abs_loss)."""
    rewards: list[tuple[int, float]] = []
    with reward_path.open(newline="") as f:
        for line in f:
            if line.startswith("#") or line.startswith("frame"):
                continue
            parts = line.strip().split(",")
            rewards.append((int(parts[1]), float(parts[4])))

    trace: list[tuple[int, float, float]] = []
    with trace_path.open(newline="") as f:
        for line in f:
            if line.startswith("#") or line.startswith("update"):
                continue
            parts = line.strip().split(",")
            trace.append((int(parts[0]), float(parts[5]), abs(float(parts[4]))))

    n = min(len(rewards), len(trace))
    rows: list[tuple[int, int, float, float, float]] = []
    for i in range(n):
        rt, rw = rewards[i]
        it, aa, loss = trace[i]
        rows.append((it, rt, rw, aa, loss))
    return rows


def load_training_dirs(dirs: list[Path], prefixes: list[str]) -> list[tuple[int, int, float, float, float]]:
    all_rows: list[tuple[int, int, float, float, float]] = []
    for data_dir, prefix in zip(dirs, prefixes):
        pattern = re.compile(rf"{re.escape(prefix)}_ep\d+_.*Frame-Rt-Reward\.csv$")
        for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
            if not pattern.search(reward_path.name):
                continue
            trace_path = reward_path.with_name(
                reward_path.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv")
            )
            if not trace_path.is_file():
                continue
            all_rows.extend(load_episode_pairs(reward_path, trace_path))
    return all_rows


def load_reward_only_dirs(dirs: list[Path], prefixes: list[str]) -> list[tuple[int, int, float, float, float]]:
    """Load Rt-group rewards from Frame-Rt-Reward.csv when learner trace is unavailable."""
    all_rows: list[tuple[int, int, float, float, float]] = []
    global_it = 1
    for data_dir, prefix in zip(dirs, prefixes):
        pattern = re.compile(rf"{re.escape(prefix)}_ep\d+_.*Frame-Rt-Reward\.csv$")
        for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
            if not pattern.search(reward_path.name):
                continue
            with reward_path.open(newline="") as f:
                for line in f:
                    if line.startswith("#") or line.startswith("frame"):
                        continue
                    parts = line.strip().split(",")
                    all_rows.append((global_it, int(parts[1]), float(parts[4]), float("nan"), float("nan")))
                    global_it += 1
    return all_rows


def select_rts_from_episode_means(
    v2_dir: Path,
    phase2_dir: Path,
    v2_prefix: str,
    phase2_prefix: str,
    rt_order: list[int] | None = None,
) -> list[int]:
    v2 = load_episode_means_by_rt(v2_dir, v2_prefix, "P1")
    p2 = load_episode_means_by_rt(phase2_dir, phase2_prefix, "P2")
    order = rt_order if rt_order is not None else DEFAULT_RT_ORDER
    return [rt for rt in order if rt in v2 or rt in p2]


def group_by_rt(rows: list[tuple[int, int, float, float, float]]) -> dict[int, list[tuple[int, float, float, float]]]:
    grouped: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)
    for it, rt, rw, aa, loss in rows:
        grouped[rt].append((it, rw, aa, loss))
    for rt in grouped:
        grouped[rt].sort(key=lambda x: x[0])
    return grouped


def top_rts(grouped: dict[int, list], n: int = 6, min_count: int = 500) -> list[int]:
    eligible = [(rt, len(vals)) for rt, vals in grouped.items() if len(vals) >= min_count]
    eligible.sort(key=lambda x: x[1], reverse=True)
    return [rt for rt, _ in eligible[:n]]


def summarize_rt(grouped: dict[int, list], phase_boundary: int, early_frac: float = 0.2) -> list[dict[str, str | float | int]]:
    summary: list[dict[str, str | float | int]] = []
    for rt in sorted(grouped):
        vals = grouped[rt]
        n = len(vals)
        if n < 20:
            continue
        k = max(1, int(n * early_frac))
        early = vals[:k]
        late = vals[-k:]
        p2 = [v for v in vals if v[0] > phase_boundary]
        p2_k = max(1, int(len(p2) * early_frac)) if p2 else 0

        def stats(seg):
            rw = np.array([x[1] for x in seg], dtype=float)
            aa = np.array([x[2] for x in seg], dtype=float)
            loss = np.array([x[3] for x in seg], dtype=float)
            return float(rw.mean()), float(rw.std()), float(aa.mean()), float(loss.mean())

        erw, ers, eaa, eloss = stats(early)
        lrw, lrs, laa, lloss = stats(late)
        p2rw, p2rs, p2aa, p2loss = stats(p2[-p2_k:]) if p2_k else (np.nan,) * 4

        summary.append({
            "rt": rt,
            "n_samples": n,
            "early_reward_mean": erw,
            "late_reward_mean": lrw,
            "reward_delta_late_minus_early": lrw - erw,
            "early_abs_advantage_mean": eaa,
            "late_abs_advantage_mean": laa,
            "abs_advantage_delta": laa - eaa,
            "early_abs_loss_mean": eloss,
            "late_abs_loss_mean": lloss,
            "phase2_late_reward_mean": p2rw,
            "phase2_late_reward_std": p2rs,
            "phase2_late_abs_advantage_mean": p2aa,
        })
    return summary


def write_summary_csv(path: Path, summary: list[dict]) -> None:
    if not summary:
        return
    fields = list(summary[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


def plot_rt_panels(
    grouped: dict[int, list],
    rts: list[int],
    phase_boundary: int,
    ma_window: int,
    value_idx: int,
    ylabel: str,
    title: str,
    out_path: Path,
    logy: bool = False,
    show_raw: bool = False,
) -> None:
    n = len(rts)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.6 * nrows), squeeze=False)

    for i, rt in enumerate(rts):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        vals = grouped[rt]
        its = np.array([x[0] for x in vals], dtype=np.int64)
        y = np.array([x[value_idx] for x in vals], dtype=np.float64)

        stride = max(1, len(y) // 1200)
        if show_raw:
            ax.plot(its[::stride], y[::stride], color="#9ecae1", alpha=0.25, linewidth=0.5)
        ma = moving_average(y, ma_window)
        mx = its[ma_window - 1 : ma_window - 1 + len(ma)]
        ax.plot(mx, ma, color="#08519c", linewidth=LINE_WIDTH, label=f"MA-{ma_window}")
        if phase_boundary > 0:
            ax.axvline(phase_boundary, color="#666666", linestyle=":", linewidth=1.0, alpha=0.8)
        style_panel_axis(
            ax, row=row, col=col, nrows=nrows, ncols=ncols, rt=rt,
            xlabel="Policy update", ylabel=ylabel,
        )
        ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))
        ax.grid(True, linestyle="--", alpha=0.35)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=LEGEND_SIZE, loc="best")

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_episode_means_by_rt(
    data_dir: Path,
    prefix: str,
    phase_tag: str,
) -> dict[int, list[tuple[int, float, str]]]:
    pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
    out: dict[int, list[tuple[int, float, str]]] = defaultdict(list)
    for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        m = pattern.search(reward_path.name)
        if not m:
            continue
        ep = int(m.group(1))
        by_rt: dict[int, list[float]] = defaultdict(list)
        with reward_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                by_rt[int(parts[1])].append(float(parts[4]))
        for rt, vals in by_rt.items():
            out[rt].append((ep, float(np.mean(vals)), phase_tag))
    for rt in out:
        out[rt].sort(key=lambda x: x[0])
    return out


def compute_p1_best(
    phase1_ys: list[float],
    mode: str,
    late_window: int,
    phase1_eps: list[int] | None = None,
    ep_trace: dict[int, int] | None = None,
    freeze_trace: int = -1,
) -> float:
    if not phase1_ys:
        return float("nan")
    if mode == "p95":
        return float(np.percentile(phase1_ys, 95))
    if mode == "mean":
        return float(np.mean(phase1_ys))
    if mode == "late":
        w = max(1, min(late_window, len(phase1_ys)))
        return float(max(phase1_ys[-w:]))
    if mode == "same_trace":
        if not phase1_eps or ep_trace is None or freeze_trace < 0:
            return float(max(phase1_ys))
        kept = [y for e, y in zip(phase1_eps, phase1_ys) if ep_trace.get(e) == freeze_trace]
        return float(max(kept)) if kept else float(max(phase1_ys))
    return float(max(phase1_ys))


def _episode_trace_map(v2_dir: Path, v2_prefix: str) -> dict[int, int]:
    pattern = re.compile(rf"{re.escape(v2_prefix)}_ep(\d+)_.*AItrans_(\d+)")
    out: dict[int, int] = {}
    for reward_path in sorted(v2_dir.glob(f"{v2_prefix}_ep*_Frame-Rt-Reward.csv")):
        m = pattern.search(reward_path.name)
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


def plot_rt_episode_mean_convergence(
    v2_dir: Path,
    phase2_dir: Path,
    v2_prefix: str,
    phase2_prefix: str,
    rts: list[int],
    out_path: Path,
    p1_best_mode: str = "max",
    p1_late_window: int = 15,
    p1_freeze_trace: int = -1,
) -> None:
    v2 = load_episode_means_by_rt(v2_dir, v2_prefix, "P1")
    p2 = load_episode_means_by_rt(phase2_dir, phase2_prefix, "P2")
    ep_trace = _episode_trace_map(v2_dir, v2_prefix) if p1_best_mode == "same_trace" else {}

    ncols = 3
    nrows = (len(rts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 5.5 * nrows), squeeze=False)
    if p1_best_mode == "late":
        mode_tag = f"late{p1_late_window}"
    elif p1_best_mode == "same_trace":
        mode_tag = f"sameT{p1_freeze_trace}"
    else:
        mode_tag = p1_best_mode

    for i, rt in enumerate(rts):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        xs: list[int] = []
        ys: list[float] = []
        p1_eps: list[int] = []
        ep_no = 1
        for ep_id, mean, _ in v2.get(rt, []):
            xs.append(ep_no)
            ys.append(mean)
            p1_eps.append(ep_id)
            ep_no += 1
        n_p1 = len(v2.get(rt, []))
        for _, mean, _ in p2.get(rt, []):
            xs.append(ep_no)
            ys.append(mean)
            ep_no += 1
        if not ys:
            ax.set_visible(False)
            continue

        p1_ys = ys[:n_p1] if n_p1 else ys
        p1_best = compute_p1_best(
            p1_ys, p1_best_mode, p1_late_window,
            phase1_eps=p1_eps, ep_trace=ep_trace, freeze_trace=p1_freeze_trace,
        )
        ax.axhline(p1_best, color="#e6550d", linestyle="--", linewidth=1.5,
                   label=f"P1 {mode_tag}={p1_best:.2f}")
        ax.plot(xs, ys, "o-", color="#2171b5", linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
                label="Episode mean")
        style_panel_axis(
            ax, row=row, col=col, nrows=nrows, ncols=ncols, rt=rt,
            xlabel="Episode index", ylabel="Episode-mean reward",
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        if i == 0:
            ax.legend(fontsize=LEGEND_SIZE, loc="best")

    for j in range(len(rts), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    left_axes = [axes[r][0] for r in range(nrows)]
    fig.align_ylabels(left_axes)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_phase2_only_ma(
    grouped: dict[int, list],
    rts: list[int],
    phase_boundary: int,
    ma_window: int,
    value_idx: int,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    ncols = 3
    nrows = (len(rts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.6 * nrows), squeeze=False)

    for i, rt in enumerate(rts):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        seg = [v for v in grouped[rt] if v[0] > phase_boundary]
        if not seg:
            ax.set_visible(False)
            continue
        y = np.array([v[1] if value_idx == 1 else v[2] if value_idx == 2 else v[3] for v in seg], dtype=float)
        occ = np.arange(1, len(y) + 1)
        eff_w = max(1, min(ma_window, len(y)))
        ma = moving_average(y, eff_w)
        mx = occ[eff_w - 1 : eff_w - 1 + len(ma)]
        ax.plot(mx, ma, color="#08519c", linewidth=LINE_WIDTH, label=f"MA-{ma_window}")
        style_panel_axis(
            ax, row=row, col=col, nrows=nrows, ncols=ncols, rt=rt,
            xlabel="Same-Rt occurrence index in Phase 2", ylabel=ylabel,
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=LEGEND_SIZE)

    for j in range(len(rts), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    left_axes = [axes[r][0] for r in range(nrows)]
    fig.align_ylabels(left_axes)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_phase2_episode_series(
    phase2_dir: Path,
    prefix: str,
) -> list[dict[int, list[tuple[float, float, float]]]]:
    """
    Per episode: rt -> [(reward, abs_advantage, abs_loss), ...] in trace order.
    """
    pattern = re.compile(rf"{re.escape(prefix)}_ep\d+_.*Frame-Rt-Reward\.csv$")
    episodes: list[dict[int, list[tuple[float, float, float]]]] = []
    for reward_path in sorted(phase2_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        if not pattern.search(reward_path.name):
            continue
        trace_path = reward_path.with_name(
            reward_path.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv")
        )
        if not trace_path.is_file():
            continue
        by_rt: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        rewards: list[tuple[int, float]] = []
        with reward_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                rewards.append((int(parts[1]), float(parts[4])))
        trace: list[tuple[float, float]] = []
        with trace_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("update"):
                    continue
                parts = line.strip().split(",")
                trace.append((float(parts[5]), abs(float(parts[4]))))
        n = min(len(rewards), len(trace))
        for i in range(n):
            rt, rw = rewards[i]
            aa, loss = trace[i]
            by_rt[rt].append((rw, aa, loss))
        episodes.append(dict(by_rt))
    return episodes


def compute_progress_bucket_stats(
    episodes: list[dict[int, list[tuple[float, float, float]]]],
    rts: list[int],
    n_bins: int = 20,
) -> dict[int, dict[str, np.ndarray]]:
    """
    For each Rt, average reward/|A|/|loss| over episode-progress bins across episodes.
    Returns rt -> {bin_center, reward_mean, reward_std, aa_mean, aa_std, loss_mean, loss_std, n}
    """
    accum: dict[int, list[list[list[float]]]] = {
        rt: [[[], [], []] for _ in range(n_bins)] for rt in rts
    }

    for ep in episodes:
        for rt in rts:
            seq = ep.get(rt, [])
            if len(seq) < n_bins:
                continue
            for idx, (rw, aa, loss) in enumerate(seq):
                frac = idx / max(len(seq) - 1, 1)
                b = min(n_bins - 1, int(frac * n_bins))
                accum[rt][b][0].append(rw)
                accum[rt][b][1].append(aa)
                accum[rt][b][2].append(loss)

    out: dict[int, dict[str, np.ndarray]] = {}
    centers = (np.arange(n_bins) + 0.5) / n_bins
    for rt in rts:
        rw_m, rw_s, aa_m, aa_s, loss_m, loss_s, counts = [], [], [], [], [], [], []
        for b in range(n_bins):
            rw_vals = accum[rt][b][0]
            aa_vals = accum[rt][b][1]
            loss_vals = accum[rt][b][2]
            counts.append(len(rw_vals))
            rw_m.append(float(np.mean(rw_vals)) if rw_vals else np.nan)
            rw_s.append(float(np.std(rw_vals)) if rw_vals else np.nan)
            aa_m.append(float(np.mean(aa_vals)) if aa_vals else np.nan)
            aa_s.append(float(np.std(aa_vals)) if aa_vals else np.nan)
            loss_m.append(float(np.mean(loss_vals)) if loss_vals else np.nan)
            loss_s.append(float(np.std(loss_vals)) if loss_vals else np.nan)
        out[rt] = {
            "bin_center": centers,
            "reward_mean": np.array(rw_m),
            "reward_std": np.array(rw_s),
            "aa_mean": np.array(aa_m),
            "aa_std": np.array(aa_s),
            "loss_mean": np.array(loss_m),
            "loss_std": np.array(loss_s),
            "count": np.array(counts, dtype=int),
        }
    return out


def write_progress_bucket_csv(path: Path, bucket_stats: dict[int, dict[str, np.ndarray]], n_bins: int) -> None:
    fields = [
        "rt", "progress_bin", "progress_center", "n_episode_samples",
        "reward_mean", "reward_std", "abs_advantage_mean", "abs_advantage_std",
        "abs_loss_mean", "abs_loss_std",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rt in sorted(bucket_stats):
            st = bucket_stats[rt]
            for b in range(n_bins):
                writer.writerow({
                    "rt": rt,
                    "progress_bin": b,
                    "progress_center": float(st["bin_center"][b]),
                    "n_episode_samples": int(st["count"][b]),
                    "reward_mean": st["reward_mean"][b],
                    "reward_std": st["reward_std"][b],
                    "abs_advantage_mean": st["aa_mean"][b],
                    "abs_advantage_std": st["aa_std"][b],
                    "abs_loss_mean": st["loss_mean"][b],
                    "abs_loss_std": st["loss_std"][b],
                })


def plot_rt_phase2_progress_buckets(
    bucket_stats: dict[int, dict[str, np.ndarray]],
    rts: list[int],
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    key_mean = f"{metric}_mean"
    key_std = f"{metric}_std"
    colors = plt.cm.tab10(np.linspace(0, 1, len(rts)))

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for i, rt in enumerate(rts):
        if rt not in bucket_stats:
            continue
        st = bucket_stats[rt]
        x = st["bin_center"] * 100.0
        y = st[key_mean]
        s = st[key_std]
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], "o-", color=colors[i], linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
                label=f"Rt={rt}")
        ax.fill_between(x[mask], y[mask] - s[mask], y[mask] + s[mask], color=colors[i], alpha=0.12)

    style_axis(ax, xlabel="Episode progress (%) within same-Rt occurrences", ylabel=ylabel)
    ax.set_xlim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=LEGEND_SIZE, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_rt_phase2_progress_panels(
    bucket_stats: dict[int, dict[str, np.ndarray]],
    rts: list[int],
    out_path: Path,
) -> None:
    """6-panel: per-Rt reward profile vs episode progress (10-ep average)."""
    ncols = 3
    nrows = (len(rts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.5, 3.6 * nrows), squeeze=False)

    for i, rt in enumerate(rts):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        if rt not in bucket_stats:
            ax.set_visible(False)
            continue
        st = bucket_stats[rt]
        x = st["bin_center"] * 100.0
        y = st["reward_mean"]
        s = st["reward_std"]
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], color="#08519c", linewidth=LINE_WIDTH, marker="o", markersize=MARKER_SIZE)
        ax.fill_between(x[mask], y[mask] - s[mask], y[mask] + s[mask], color="#9ecae1", alpha=0.35)
        style_panel_axis(
            ax, row=row, col=col, nrows=nrows, ncols=ncols, rt=rt,
            xlabel="Episode progress (%)", ylabel="Mean reward",
        )
        ax.set_xlim(0, 100)
        ax.grid(True, linestyle="--", alpha=0.35)

    for j in range(len(rts), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _trace_value_from_parts(parts: list[str], value_idx: int) -> float:
    """Map grouped value_idx to learner_training_trace.csv columns."""
    if value_idx == 2:
        return float(parts[5])  # abs_advantage
    if value_idx == 3:
        return abs(float(parts[4]))  # |surrogate_loss|
    if value_idx == 4:
        return float(parts[8])  # delta_theta_norm
    raise ValueError(f"unsupported trace value_idx={value_idx}")


def plot_rt_episode_metric_convergence(
    v2_dir: Path,
    phase2_dir: Path,
    v2_prefix: str,
    phase2_prefix: str,
    grouped: dict[int, list],
    rts: list[int],
    value_idx: int,
    ylabel: str,
    title: str,
    out_path: Path,
    logy: bool = False,
) -> None:
    """Episode-mean curves for |A| (2), |loss| (3), or |Δθ| (4)."""
    def episode_means_from_grouped(data_dir: Path, prefix: str) -> dict[int, list[float]]:
        pattern = re.compile(rf"{re.escape(prefix)}_ep(\d+)_.*Frame-Rt-Reward\.csv$")
        out: dict[int, list[float]] = defaultdict(list)
        for reward_path in sorted(data_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
            if not pattern.search(reward_path.name):
                continue
            trace_path = reward_path.with_name(
                reward_path.name.replace("Frame-Rt-Reward.csv", "learner_training_trace.csv")
            )
            if not trace_path.is_file():
                continue
            by_rt: dict[int, list[float]] = defaultdict(list)
            rewards: list[int] = []
            with reward_path.open(newline="") as f:
                for line in f:
                    if line.startswith("#") or line.startswith("frame"):
                        continue
                    parts = line.strip().split(",")
                    rewards.append(int(parts[1]))
            trace_vals: list[float] = []
            with trace_path.open(newline="") as f:
                for line in f:
                    if line.startswith("#") or line.startswith("update"):
                        continue
                    parts = line.strip().split(",")
                    trace_vals.append(_trace_value_from_parts(parts, value_idx))
            n = min(len(rewards), len(trace_vals))
            for i in range(n):
                by_rt[rewards[i]].append(trace_vals[i])
            for rt, vals in by_rt.items():
                out[rt].append(float(np.mean(vals)))
        return out

    v2 = episode_means_from_grouped(v2_dir, v2_prefix)
    p2 = episode_means_from_grouped(phase2_dir, phase2_prefix)

    ncols = 3
    nrows = (len(rts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 5.5 * nrows), squeeze=False)

    for i, rt in enumerate(rts):
        row, col = i // ncols, i % ncols
        ax = axes[row][col]
        ys: list[float] = []
        xs: list[int] = []
        ep_no = 1
        for mean in v2.get(rt, []):
            xs.append(ep_no)
            ys.append(mean)
            ep_no += 1
        for mean in p2.get(rt, []):
            xs.append(ep_no)
            ys.append(mean)
            ep_no += 1
        if not ys:
            ax.set_visible(False)
            continue
        plot_ys = [max(y, 1e-12) for y in ys] if logy else ys
        ax.plot(xs, plot_ys, "o-", color="#2171b5", linewidth=LINE_WIDTH, markersize=MARKER_SIZE)
        style_panel_axis(
            ax, row=row, col=col, nrows=nrows, ncols=ncols, rt=rt,
            xlabel="Episode index", ylabel=ylabel,
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        if logy:
            ax.set_yscale("log")

    for j in range(len(rts), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    left_axes = [axes[r][0] for r in range(nrows)]
    fig.align_ylabels(left_axes)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_phase2_repeatability(
    phase2_dir: Path,
    prefix: str,
    rts: list[int],
    out_path: Path,
) -> None:
    ep_by_rt: dict[int, list[float]] = defaultdict(list)
    for reward_path in sorted(phase2_dir.glob(f"{prefix}_ep*_Frame-Rt-Reward.csv")):
        by_rt: dict[int, list[float]] = defaultdict(list)
        with reward_path.open(newline="") as f:
            for line in f:
                if line.startswith("#") or line.startswith("frame"):
                    continue
                parts = line.strip().split(",")
                by_rt[int(parts[1])].append(float(parts[4]))
        for rt, vals in by_rt.items():
            ep_by_rt[rt].append(float(np.mean(vals)))

    labels, means, stds = [], [], []
    for rt in rts:
        if rt not in ep_by_rt:
            continue
        arr = np.array(ep_by_rt[rt], dtype=float)
        labels.append(f"Rt={rt}")
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=3, color="#6baed6", edgecolor="#2171b5", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylabel("Episode-mean reward (Phase 2, 10 repeats)")
    ax.set_title("Per-Rt repeatability under frozen policy (σ=0)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_early_late_bars(summary: list[dict], out_path: Path, top_n: int = 12) -> None:
    eligible = [r for r in summary if int(r["n_samples"]) >= 500]
    eligible.sort(key=lambda r: int(r["n_samples"]), reverse=True)
    rows = eligible[:top_n]
    if not rows:
        return

    labels = [f"Rt={int(r['rt'])}" for r in rows]
    early = [float(r["early_reward_mean"]) for r in rows]
    late = [float(r["late_reward_mean"]) for r in rows]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - width / 2, early, width, label="early 20%", color="#9ecae1", edgecolor="#3182bd")
    ax.bar(x + width / 2, late, width, label="late 20%", color="#08519c", edgecolor="#08306b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Rt-group reward")
    ax.set_title("Per-Rt reward: early vs late training (full Phase1+Phase2)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze convergence grouped by Rt value")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--v2-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results/reference_train_v2")
    parser.add_argument("--phase2-dir", type=Path, default=NS3_ROOT / "GOLD_Training_results/reference_train_phase2")
    parser.add_argument("--v2-prefix", type=str, default="gold_ref_AItrans_3")
    parser.add_argument("--phase2-prefix", type=str, default="gold_phase2_AItrans_3")
    parser.add_argument("--phase-boundary", type=int, default=249058)
    parser.add_argument("--ma-window", type=int, default=3000)
    parser.add_argument("--top-rts", type=int, default=6)
    parser.add_argument("--progress-bins", type=int, default=20)
    parser.add_argument(
        "--reward-only",
        action="store_true",
        help="Use Frame-Rt-Reward.csv only (for TableMuLearner without learner_training_trace)",
    )
    parser.add_argument(
        "--p1-best-mode",
        type=str,
        default="max",
        choices=["max", "mean", "late", "p95", "same_trace"],
        help="Orange P1 reference: max / mean / late window / P95 / same_trace",
    )
    parser.add_argument("--p1-late-window", type=int, default=15)
    parser.add_argument(
        "--p1-freeze-trace",
        type=int,
        default=-1,
        help="Trace id when --p1-best-mode=same_trace",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = (
        load_reward_only_dirs([args.v2_dir, args.phase2_dir], [args.v2_prefix, args.phase2_prefix])
        if args.reward_only
        else load_training_dirs([args.v2_dir, args.phase2_dir], [args.v2_prefix, args.phase2_prefix])
    )
    if not rows and not args.reward_only:
        rows = load_reward_only_dirs([args.v2_dir, args.phase2_dir], [args.v2_prefix, args.phase2_prefix])
        args.reward_only = True
    if not rows:
        raise SystemExit("No Rt-group training data found.")

    grouped = group_by_rt(rows)
    summary = summarize_rt(grouped, args.phase_boundary)
    write_summary_csv(out_dir / "rt_group_convergence_summary.csv", summary)

    rts = (
        select_rts_from_episode_means(args.v2_dir, args.phase2_dir, args.v2_prefix, args.phase2_prefix)
        if args.reward_only
        else select_plot_rts(grouped)
    )
    plot_rt_panels(
        grouped, rts, args.phase_boundary, args.ma_window,
        value_idx=1, ylabel="Rt-group reward",
        title=f"Per-Rt reward convergence (MA-{args.ma_window}, same-Rt samples)",
        out_path=out_dir / "rt_group_reward_convergence.png",
    )
    if not args.reward_only:
        plot_rt_panels(
            grouped, rts, args.phase_boundary, args.ma_window,
            value_idx=2, ylabel="|Advantage|",
            title=f"Per-Rt |A| convergence (MA-{args.ma_window}, same-Rt samples)",
            out_path=out_dir / "rt_group_advantage_convergence.png",
        )
        plot_rt_panels(
            grouped, rts, args.phase_boundary, args.ma_window,
            value_idx=3, ylabel="|surrogate loss|",
            title=f"Per-Rt |loss| convergence (MA-{args.ma_window}, same-Rt samples)",
            out_path=out_dir / "rt_group_loss_convergence.png", logy=True,
        )
    plot_rt_episode_mean_convergence(
        args.v2_dir, args.phase2_dir, args.v2_prefix, args.phase2_prefix, rts,
        out_dir / "rt_group_episode_mean_convergence.png",
        p1_best_mode=args.p1_best_mode,
        p1_late_window=args.p1_late_window,
        p1_freeze_trace=args.p1_freeze_trace,
    )
    plot_phase2_only_ma(
        grouped, rts, args.phase_boundary, args.ma_window,
        value_idx=1, ylabel="Rt-group reward",
        title=f"Phase 2 only: per-Rt reward (MA-{args.ma_window}, occurrence index)",
        out_path=out_dir / "rt_group_phase2_reward_ma.png",
    )
    if not args.reward_only:
        plot_phase2_only_ma(
            grouped, rts, args.phase_boundary, args.ma_window,
            value_idx=2, ylabel="|Advantage|",
            title=f"Phase 2 only: per-Rt |A| (MA-{args.ma_window}, occurrence index)",
            out_path=out_dir / "rt_group_phase2_advantage_ma.png",
        )
        plot_phase2_only_ma(
            grouped, rts, args.phase_boundary, args.ma_window,
            value_idx=3, ylabel="|surrogate loss|",
            title=f"Phase 2 only: per-Rt |loss| (MA-{args.ma_window}, occurrence index)",
            out_path=out_dir / "rt_group_phase2_loss_ma.png",
        )
        plot_rt_episode_metric_convergence(
            args.v2_dir, args.phase2_dir, args.v2_prefix, args.phase2_prefix, grouped, rts,
            value_idx=2, ylabel="Episode-mean |A|",
            title="Per-Rt |A| via episode means (Phase 2 = flat platform)",
            out_path=out_dir / "rt_group_episode_mean_advantage.png",
        )
        plot_rt_episode_metric_convergence(
            args.v2_dir, args.phase2_dir, args.v2_prefix, args.phase2_prefix, grouped, rts,
            value_idx=3, ylabel="Episode-mean |loss|",
            title="Per-Rt |loss| via episode means (Phase 2 = flat platform)",
            out_path=out_dir / "rt_group_episode_mean_loss.png",
        )
        plot_rt_episode_metric_convergence(
            args.v2_dir, args.phase2_dir, args.v2_prefix, args.phase2_prefix, grouped, rts,
            value_idx=4, ylabel=r"Episode-mean $||\Delta\theta||$",
            title="Per-Rt ||Δθ|| via episode means (Phase 2 → frozen policy)",
            out_path=out_dir / "rt_group_episode_mean_delta_theta.png",
            logy=True,
        )

        p2_episodes = load_phase2_episode_series(args.phase2_dir, args.phase2_prefix)
        bucket_stats = compute_progress_bucket_stats(p2_episodes, rts, n_bins=args.progress_bins)
        write_progress_bucket_csv(out_dir / "rt_group_phase2_progress_buckets.csv", bucket_stats, args.progress_bins)
        plot_rt_phase2_progress_panels(bucket_stats, rts, out_dir / "rt_group_phase2_progress_reward_panels.png")
        plot_rt_phase2_progress_buckets(
            bucket_stats, rts, metric="reward", ylabel="Mean Rt-group reward",
            title="Phase 2: reward vs episode progress (Rt-bucketed, 10-ep avg)",
            out_path=out_dir / "rt_group_phase2_progress_reward.png",
        )
        plot_rt_phase2_progress_buckets(
            bucket_stats, rts, metric="aa", ylabel="Mean |Advantage|",
            title="Phase 2: |A| vs episode progress (Rt-bucketed, 10-ep avg)",
            out_path=out_dir / "rt_group_phase2_progress_advantage.png",
        )
        plot_rt_phase2_progress_buckets(
            bucket_stats, rts, metric="loss", ylabel="Mean |surrogate loss|",
            title="Phase 2: |loss| vs episode progress (Rt-bucketed, 10-ep avg)",
            out_path=out_dir / "rt_group_phase2_progress_loss.png",
        )

    plot_early_late_bars(summary, out_dir / "rt_group_early_late_reward.png")
    plot_phase2_repeatability(
        args.phase2_dir, args.phase2_prefix, rts,
        out_dir / "rt_group_phase2_repeatability.png",
    )

    # Text stats
    adv_improved = sum(1 for r in summary if float(r["abs_advantage_delta"]) < 0)
    stable_p2 = [r for r in summary if int(r["n_samples"]) >= 500 and float(r["phase2_late_reward_std"]) < 0.01]
    stats_path = out_dir / "rt_group_convergence_stats.txt"
    with stats_path.open("w") as f:
        f.write(f"total_samples={len(rows)}\n")
        f.write(f"num_rt_buckets={len(grouped)}\n")
        f.write(f"phase_boundary={args.phase_boundary}\n")
        f.write(f"ma_window={args.ma_window}\n")
        f.write(f"top_rts={rts}\n")
        f.write(f"rt_with_lower_late_abs_advantage={adv_improved}/{len(summary)}\n")
        f.write(f"phase2_low_variance_rt_buckets={len(stable_p2)}\n")
        for r in summary[:15]:
            f.write(
                f"Rt={int(r['rt'])} n={int(r['n_samples'])} "
                f"reward {float(r['early_reward_mean']):.4f}->{float(r['late_reward_mean']):.4f} "
                f"|A| {float(r['early_abs_advantage_mean']):.4f}->{float(r['late_abs_advantage_mean']):.4f}\n"
            )

    print(f"Loaded {len(rows)} Rt-group samples across {len(grouped)} Rt buckets")
    print(f"Saved summary -> {out_dir / 'rt_group_convergence_summary.csv'}")
    print(f"Saved progress buckets -> {out_dir / 'rt_group_phase2_progress_buckets.csv'}")
    if args.reward_only:
        print("Reward-only mode: skipped trace-dependent |A|/|loss|/|Δθ| plots")
    else:
        print(f"Saved plots -> reward/|A|/loss/|Δθ| episode means + phase2 progress buckets")
        print(f"|A| decreased in late training for {adv_improved}/{len(summary)} Rt buckets")


if __name__ == "__main__":
    main()
