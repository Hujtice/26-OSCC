#!/usr/bin/env python3
"""
Synthetic reference convergence curves (ILLUSTRATION ONLY — not experimental data).

Use for understanding / slide reference. Do NOT use as paper results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NS3_ROOT = Path("/home/hjt/OSCC/ns-allinone-3.31/ns-3.31")
DEFAULT_OUT = NS3_ROOT / "GOLD_Training_results"


def ref_reward(t: np.ndarray, r0: float, r_inf: float, tau: float, t_min: float) -> np.ndarray:
    dt = np.maximum(t - t_min, 0.0)
    base = r_inf - (r_inf - r0) * np.exp(-dt / tau)
    noise = np.random.default_rng(42).normal(0, 0.04, size=t.size)
    return base + noise


def ref_decay(t: np.ndarray, y0: float, y_inf: float, tau: float) -> np.ndarray:
    return y_inf + (y0 - y_inf) * np.exp(-t / tau)


def ref_qoe(t: np.ndarray, q0: float, q_inf: float, tau: float) -> np.ndarray:
    base = q_inf - (q_inf - q0) * np.exp(-t / tau)
    noise = np.random.default_rng(7).normal(0, 0.3, size=t.size)
    return base + noise


def moving_average(y: np.ndarray, w: int) -> np.ndarray:
    w = max(1, min(w, y.size))
    return np.convolve(y, np.ones(w) / w, mode="valid")


def format_k(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"{x / 1000:.0f}k"
    return f"{int(x)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic reference convergence figure")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-iter", type=int, default=200000)
    args = parser.parse_args()

    rng = np.random.default_rng(2026)
    t = np.arange(0, args.max_iter + 1, 200, dtype=np.float64)

    # --- synthetic signals (typical online-bandit reference shapes) ---
    t_min = 8000.0
    r0, r_inf, tau_r = 0.42, 0.82, 22000.0
    reward_raw = ref_reward(t, r0, r_inf, tau_r, t_min)
    reward_ma = moving_average(reward_raw, 80)

    dtheta0, dtheta_inf, tau_dt = 2.5e-2, 4.0e-4, 35000.0
    dtheta_raw = ref_decay(t, dtheta0, dtheta_inf, tau_dt) * (1 + rng.normal(0, 0.15, t.size))
    dtheta_raw = np.clip(dtheta_raw, 1e-5, None)
    dtheta_ma = moving_average(dtheta_raw, 80)

    abs_a0, abs_a_inf, tau_a = 0.95, 0.45, 28000.0
    abs_a_raw = ref_decay(t, abs_a0, abs_a_inf, tau_a) + rng.normal(0, 0.03, t.size)
    abs_a_ma = moving_average(abs_a_raw, 80)

    loss_raw = -abs_a_raw * 0.05 + rng.normal(0, 0.02, t.size)
    loss_ma = moving_average(loss_raw, 80)

    qoe_raw = ref_qoe(t, 78.0, 86.5, 30000.0)
    qoe_ma = moving_average(qoe_raw, 80)

    mx = t[80 - 1 : 80 - 1 + len(reward_ma)]
    t95 = t_min - tau_r * np.log(0.05)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))

    # (a) reward
    ax = axes[0, 0]
    ax.plot(t[::5], reward_raw[::5], color="#9ecae1", alpha=0.35, linewidth=0.6)
    ax.plot(mx, reward_ma, color="#08519c", linewidth=2.2, label="MA (synthetic)")
    fit_x = np.linspace(t_min, t.max(), 200)
    fit_y = r_inf - (r_inf - r0) * np.exp(-(fit_x - t_min) / tau_r)
    ax.plot(fit_x, fit_y, color="#e6550d", linestyle="--", linewidth=2.2, label="ideal fit")
    ax.axhline(r_inf, color="#e6550d", alpha=0.4, linestyle=":")
    ax.axvline(t95, color="gray", alpha=0.5, linestyle=":")
    ax.set_title("(a) Reference: reward learning curve")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("Rt-group reward")
    ax.set_ylim(0.2, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.text(0.02, 0.04, f"$R_0$={r0:.2f}, $R_\\infty$={r_inf:.2f}, 95% @ {t95:.0f}",
            transform=ax.transAxes, fontsize=8)

    # (b) ||Δθ||
    ax = axes[0, 1]
    ax.plot(t[::5], dtheta_raw[::5], color="#de9ed6", alpha=0.25, linewidth=0.6)
    ax.plot(mx, dtheta_ma, color="#9467bd", linewidth=2.2, label="MA (synthetic)")
    ax.plot(t, ref_decay(t, dtheta0, dtheta_inf, tau_dt), color="#9467bd", linestyle="--", linewidth=2.0, label="ideal decay")
    ax.set_yscale("log")
    ax.set_title("(b) Reference: ||Δθ|| decay")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(r"$||\Delta\theta||$ (log)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)

    # (c) loss & |A|
    ax = axes[1, 0]
    ax.plot(mx, loss_ma, color="#d62728", linewidth=1.8, label=r"$\mathcal{L}_t$ MA")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(mx, abs_a_ma, color="#2ca02c", linewidth=1.8, label=r"$|A_t|$ MA")
    ax2.plot(t, ref_decay(t, abs_a0, abs_a_inf, tau_a), color="#2ca02c", linestyle="--", linewidth=2.0, label=r"$|A_t|$ ideal")
    ax.set_title("(c) Reference: loss stability + |A| decay")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel(r"Surrogate loss $\mathcal{L}_t$")
    ax2.set_ylabel(r"$|A_t|$")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.5, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)

    # (d) QoE
    ax = axes[1, 1]
    ax.plot(t[::5], qoe_raw[::5], color="#fdae6b", alpha=0.35, linewidth=0.6)
    ax.plot(mx, qoe_ma, color="#e6550d", linewidth=2.2, label="QoE MA (synthetic)")
    q_fit = 86.5 - (86.5 - 78.0) * np.exp(-t / 30000.0)
    ax.plot(t, q_fit, color="#e6550d", linestyle="--", linewidth=2.0, label="ideal rise")
    ax.set_title("(d) Reference: QoE convergence")
    ax.set_xlabel("Policy update (iteration)")
    ax.set_ylabel("QoE")
    ax.set_ylim(76, 88)
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)

    for ax in axes.ravel():
        ax.xaxis.set_major_formatter(plt.FuncFormatter(format_k))

    fig.suptitle(
        "REFERENCE ONLY — Synthetic convergence illustration (NOT experimental data)",
        fontsize=13,
        color="#b30000",
        y=1.02,
    )
    fig.text(
        0.5, 0.01,
        "For visual reference / teaching only. Paper figures must use real logs "
        "(convergence_fitted_analysis.png, convergence_post_analysis.png, holdout_eval_fig.png).",
        ha="center", fontsize=9, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])

    out_dir = args.output_dir
    out_png = out_dir / "convergence_reference_synthetic.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    note = out_dir / "convergence_reference_README.txt"
    note.write_text(
        "convergence_reference_synthetic.png is SYNTHETIC / ILLUSTRATION ONLY.\n"
        "Do not cite as experimental results.\n"
        "Real figures: convergence_fitted_analysis.png, convergence_post_analysis.png,\n"
        "              diagnostics/holdout_eval_fig.png\n",
        encoding="utf-8",
    )
    print(f"Saved: {out_png}")
    print(f"Saved: {note}")


if __name__ == "__main__":
    main()
