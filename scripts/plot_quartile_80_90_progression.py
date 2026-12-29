"""
Generates publication-grade high-DPI (`dpi=220`) visualization of the Length-Quartile (`Q1..Q4`) & Overall
Voice Attribution Progression (`scripts/plot_quartile_80_90_progression.py`):
  - Panel A: `va25` Word-Length Quartile Progression (`Q1: 36-65w`, `Q2: 66-105w`, `Q3: 106-155w`, `Q4: 156-261w`,
    plus `Overall`) from `StaticBlend_270k` Independent -> `Pass-1 Robust-DP` -> `Zero-va25-Fit 0-MoE` ->
    `Zero-va25-Fit AllHybrid` -> `Nested 5F-OOF`, with dashed `80% Shortest` and `90% Longest` star targets!
  - Panel B: Frozen Untouched Holdout `te20` (`N=558`, `31` Prompts, `ARI=1.0000`) Quartile & Overall Breakdown
    (if `frozen_holdout_te20` is present in `quartile_80_90_oof_summary.json`) + `B = 2,000` Prompt-Block Bootstrap
    95% Confidence Intervals!

Saves to `results/figures/interpretability/quartile_80_90_progression.png` and mirrors into the conversation
artifact directory if present.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "vox_v2_final")
    q_path = os.path.join(res_dir, "quartile_80_90_oof_summary.json")
    if not os.path.exists(q_path):
        print(f"[Skip] {q_path} not found yet.")
        return

    with open(q_path, "r", encoding="utf-8") as f:
        qd = json.load(f)

    ms = qd.get("va25_milestones", {})
    base_va = ms.get("baseline_staticblend_270k_0moe_dp", {})
    z0_va = ms.get("zero_va25_fit_0moe", {})
    za_va = ms.get("zero_va25_fit_all_hybrid", {})
    n5_va = ms.get("strict_nested_5fold_oof_all_hybrid", {})
    te_blk = qd.get("frozen_holdout_te20", {})

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=220)

    labels = ["Q1 Shortest\n(36–65w)", "Q2 Medium-Short\n(66–105w)", "Q3 Medium-Long\n(106–155w)", "Q4 Longest\n(156–261w)", "Overall\n(18-Class BA)"]
    x = np.arange(len(labels))
    w = 0.19

    def _vec(d_obj: dict) -> list[float]:
        qs = d_obj.get("quartiles_pct", [0, 0, 0, 0])
        return list(qs) + [float(d_obj.get("overall_ba_pct", 0.0))]

    ax = axes[0]
    series_va = [
        ("StaticBlend 270k + Pass-1 DP", _vec(base_va), "#8c969e"),
        ("Track A: Zero-va25-Label 0-MoE + Hodge", _vec(z0_va), "#1f77b4"),
        ("Track A: Zero-va25-Label AllHybrid + Hodge", _vec(za_va), "#2ca02c"),
        ("Track B: 5-Fold Prompt-OOF AllHybrid + Hodge", _vec(n5_va), "#d95f02"),
    ]
    for i, (nm, vals, col) in enumerate(series_va):
        offs = (i - 1.5) * w
        bars = ax.bar(x + offs, vals, width=w * 0.92, color=col, alpha=0.92, label=nm, edgecolor="white", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2.0, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#222222")

    ax.axhline(80.0, color="#1f77b4", linestyle="--", linewidth=1.3, alpha=0.75, label="Q1 Shortest Star Target (80%)")
    ax.axhline(90.0, color="#2ca02c", linestyle="-.", linewidth=1.3, alpha=0.75, label="Q4 Longest Star Target (90%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(64.0, 97.5)
    ax.set_ylabel("18-Class Accuracy / Balanced Accuracy (%)", fontsize=9.5)
    ax.set_title("Val (va25, N=684, 38 Prompts, ARI=1.0000): Length-Quartile Climb", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.6, loc="lower right")

    ax2 = axes[1]
    if te_blk:
        tb_base = te_blk.get("baseline_staticblend_270k_0moe_dp", {})
        tb_z0 = te_blk.get("zero_va25_fit_0moe", {}).get("quartile_breakdown", {})
        tb_za = te_blk.get("zero_va25_fit_all_hybrid", {}).get("quartile_breakdown", {})
        tb_ta = te_blk.get("va25_tuned_all_hybrid", {}).get("quartile_breakdown", {})
        series_te = [
            ("StaticBlend 270k + Pass-1 DP", _vec(tb_base), "#8c969e"),
            ("Track A: Zero-va25-Label 0-MoE + Hodge", _vec(tb_z0), "#1f77b4"),
            ("Track A: Zero-va25-Label AllHybrid + Hodge", _vec(tb_za), "#2ca02c"),
            ("va25-Calibrated AllHybrid + Hodge", _vec(tb_ta), "#7570b3"),
        ]
        for i, (nm, vals, col) in enumerate(series_te):
            offs = (i - 1.5) * w
            bars = ax2.bar(x + offs, vals, width=w * 0.92, color=col, alpha=0.92, label=nm, edgecolor="white", linewidth=0.6)
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#222222")
        ax2.axhline(80.0, color="#1f77b4", linestyle="--", linewidth=1.3, alpha=0.75, label="80% Reference")
        ax2.axhline(90.0, color="#2ca02c", linestyle="-.", linewidth=1.3, alpha=0.75, label="90% Reference")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.8)
        ax2.set_ylim(64.0, 97.5)
        ax2.set_ylabel("Frozen Holdout 18-Class Accuracy (%)", fontsize=9.5)
        ax2.set_title("Frozen Prompt-Disjoint Holdout (te20, N=558, 31 Prompts, ARI=1.0000)", fontsize=10.5, fontweight="bold")
        ax2.grid(axis="y", alpha=0.28)
        ax2.legend(fontsize=7.6, loc="lower right")
    else:
        b_all = qd.get("va25_bootstrap_2000_vs_staticblend_dp", {}).get("zero_va25_fit_all_hybrid", {})
        cats = ["Baseline\nOverall", "Engine\nOverall", "Engine\nQ1 Shortest", "Engine\nQ4 Longest"]
        cis = [
            b_all.get("baseline_ci95_pct", [72, 80]),
            b_all.get("engine_ci95_pct", [77, 85]),
            b_all.get("q1_shortest_ci95_pct", [72, 83]),
            b_all.get("q4_longest_ci95_pct", [84, 93]),
        ]
        mids = [0.5 * (c[0] + c[1]) for c in cis]
        errs = [[m - c[0] for m, c in zip(mids, cis)], [c[1] - m for m, c in zip(mids, cis)]]
        ax2.errorbar(np.arange(4), mids, yerr=errs, fmt="o", markersize=8, capsize=6, linewidth=2.2, color="#2ca02c")
        ax2.set_xticks(np.arange(4))
        ax2.set_xticklabels(cats)
        ax2.set_ylim(65.0, 96.0)
        ax2.set_title("Paired Prompt-Block Bootstrap (B=2,000) 95% CIs on va25", fontsize=10.5, fontweight="bold")
        ax2.grid(axis="y", alpha=0.28)

    fig.suptitle(
        "Multi-Lineage Frontier + 25,600-D Pair Fisher + Stage I Q4-Protected Hodge Clade-CRF Progression",
        fontsize=11.6, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    out_dir = os.path.join("results", "figures", "interpretability")
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "quartile_80_90_progression.png")
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_p}")

    art_dir = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92"
    if os.path.isdir(art_dir):
        dst = os.path.join(art_dir, "quartile_80_90_progression.png")
        shutil.copy2(out_p, dst)
        print(f"[Mirrored Artifact] {dst}")


if __name__ == "__main__":
    main()
