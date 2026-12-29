"""
Publication-quality diagnostics & plots for Full-Sequence Trajectory Probing:
  1. Stage-by-stage progression curve (Q1 -> Q2 -> Q3 -> Q4 + Q4-Q1 & Legendre slope vs Static M4)
  2. Markov 18x18 stationary-weighted JS-divergence heatmap (lab-ordered) & entropy/mixing-gap scatter
  3. Mean latent style trajectories across [0% -> 100%] in 2D LDA-PCA space + lm_head waveforms
  4. Learned Multi-Head Temporal Attention profiles from TrajectoryTCN & TrajectoryBiGRUAttn
  5. Head-to-head benchmark comparison & pairwise prediction disagreement heatmap
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from .config_data import get_labs

LAB_COLORS = {
    "OpenAI": "#10a37f",
    "Google": "#4285f4",
    "Anthropic": "#d97757",
    "Qwen": "#7c3aed",
    "ZAI": "#e11d48",
    "Moonshot": "#f59e0b",
}


def plot_stage_progression_curve(
    results_table: Dict[str, Dict[str, Dict[str, float]]],
    layer_ids: Sequence[int],
    out_path: str,
) -> str:
    """Plot Val & Untouched Test Balanced Accuracy and AUROC across progression stages."""
    stages = ["Q1_open", "Q2_early", "Q3_late", "Q4_close", "delta_Q4_Q1", "legendre_slope", "legendre_curv"]
    labels = ["Q1\n(0-25%)", "Q2\n(25-50%)", "Q3\n(50-75%)", "Q4\n(75-100%)", "Q4 - Q1\n(Drift)", "Legendre\nSlope", "Legendre\nCurv"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, metric, title in zip(
        axes,
        ("bal_acc", "auroc_ovr"),
        ("18-Class Balanced Accuracy Across Sequence Progression", "18-Class Macro OvR AUROC Across Sequence Progression"),
    ):
        x = np.arange(len(stages))
        for lid, color in zip(layer_ids, ("#2563eb", "#dc2626")):
            va_vals = [results_table.get(f"T1_L{lid}_{s}", {}).get("val", {}).get(metric, np.nan) for s in stages]
            te_vals = [results_table.get(f"T1_L{lid}_{s}", {}).get("test", {}).get(metric, np.nan) for s in stages]
            ax.plot(x[:4], va_vals[:4], marker="o", lw=2.2, color=color, label=f"L{lid} Val")
            ax.plot(x[:4], te_vals[:4], marker="s", lw=2.0, ls="--", color=color, alpha=0.8, label=f"L{lid} Test")
            ax.scatter(x[4:], va_vals[4:], marker="o", s=55, color=color)
            ax.scatter(x[4:], te_vals[4:], marker="s", s=55, color=color, alpha=0.8)

            # Static global-mean reference line for this layer
            m_te = results_table.get(f"T1_L{lid}_mean", {}).get("test", {}).get(metric, np.nan)
            if np.isfinite(m_te):
                ax.axhline(m_te, ls=":", lw=1.3, color=color, alpha=0.6, label=f"L{lid} Global Mean (Test={m_te:.3f})")

        ax.axvline(3.5, color="#64748b", ls="-.", lw=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(metric)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_markov_js_and_spectral(
    js_matrix: np.ndarray,
    entropy_rate: np.ndarray,
    mixing_gap: np.ndarray,
    classes: Sequence[str],
    title_prefix: str,
    out_path: str,
) -> str:
    """Plot lab-ordered 18x18 Markov JS-divergence heatmap + entropy rate vs spectral mixing gap."""
    classes_arr = np.asarray(classes, dtype=object)
    labs = get_labs(classes_arr)
    order = np.lexsort((classes_arr, labs))
    cls_ord = classes_arr[order]
    labs_ord = labs[order]
    D_ord = js_matrix[np.ix_(order, order)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.2, 1.0]})

    im = ax1.imshow(D_ord, cmap="viridis", aspect="auto")
    ax1.set_xticks(range(len(cls_ord)))
    ax1.set_yticks(range(len(cls_ord)))
    ax1.set_xticklabels(cls_ord, rotation=55, ha="right", fontsize=8)
    ax1.set_yticklabels(cls_ord, fontsize=8)
    # Draw lab-block dividers
    for i in range(1, len(labs_ord)):
        if labs_ord[i] != labs_ord[i - 1]:
            ax1.axhline(i - 0.5, color="white", lw=1.4)
            ax1.axvline(i - 0.5, color="white", lw=1.4)
    ax1.set_title(f"{title_prefix}: 18x18 Markov Transition JS Divergence", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Stationary-Weighted JS Divergence")

    for i, c in enumerate(classes_arr):
        lb = str(labs[i])
        ax2.scatter(
            mixing_gap[i],
            entropy_rate[i],
            s=85,
            color=LAB_COLORS.get(lb, "#475569"),
            edgecolors="black",
            linewidths=0.6,
            label=lb,
        )
        ax2.annotate(str(c), (mixing_gap[i], entropy_rate[i]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")

    # Deduplicate legend by lab
    handles, lg_labels = ax2.get_legend_handles_labels()
    by_label = dict(zip(lg_labels, handles))
    ax2.legend(by_label.values(), by_label.keys(), title="Lab", fontsize=8.5)
    ax2.set_xlabel("Spectral Mixing Gap  $1 - |\\lambda_2(P^{(m)})|$")
    ax2.set_ylabel("Markov Entropy Rate  $H(P^{(m)})$ (nats)")
    ax2.set_title(f"{title_prefix}: Mixing Gap vs. Transition Entropy Rate", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_style_trajectory_flows(
    v_seq_eval: np.ndarray,
    u_seq_eval: np.ndarray,
    y_eval_str: Sequence[str],
    layer_idx: int,
    layer_id: int,
    n_lda: int,
    out_path: str,
) -> str:
    """
    Left: Mean progression path [0% -> 100%] of each of the 6 labs in 2D PCA of LDA style coordinates.
    Right: Mean `lm_head` entropy & curvature progression waveforms across the 6 labs.
    """
    V = np.asarray(v_seq_eval[:, layer_idx, :, :n_lda], dtype=np.float32)  # (N, S, C)
    U = np.asarray(u_seq_eval, dtype=np.float32)  # (N, S, 6)
    labs = get_labs(y_eval_str)
    uniq_labs = sorted(np.unique(labs))
    S = V.shape[1]

    # Fit 2D PCA on step-level mean lab trajectories for clear macro flow visualization
    lab_paths = np.stack([V[labs == lb].mean(axis=0) for lb in uniq_labs], axis=0)  # (6, S, C)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(lab_paths.reshape(-1, n_lda))

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel 1: 2D style trajectory flow
    ax = axes[0]
    for k, lb in enumerate(uniq_labs):
        xy = pca.transform(lab_paths[k])  # (S, 2)
        col = LAB_COLORS.get(str(lb), "#334155")
        ax.plot(xy[:, 0], xy[:, 1], lw=2.3, color=col, label=str(lb))
        ax.scatter(xy[0, 0], xy[0, 1], marker="o", s=65, color=col, edgecolors="black", zorder=5)
        ax.scatter(xy[-1, 0], xy[-1, 1], marker="^", s=85, color=col, edgecolors="black", zorder=6)
        ax.annotate(
            "",
            xy=(xy[-1, 0], xy[-1, 1]),
            xytext=(xy[-3, 0], xy[-3, 1]),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.8),
        )
    ax.set_xlabel(f"Trajectory PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% EVR)")
    ax.set_ylabel(f"Trajectory PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% EVR)")
    ax.set_title(f"Mean Lab Style Trajectories (L{layer_id}: circle=Start, triangle=End)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # Panel 2 & 3: lm_head entropy (ch1) and local estimated decoding temperature (ch6, fallback ch2)
    prog = np.linspace(0, 100, S)
    ch_right = 6 if U.shape[-1] > 6 else 2
    ylab_right = "Local Estimated Temp $\\hat{\\tau}_t$" if ch_right == 6 else "Curvature $z_t$"
    title_right = "Estimated Decoding Temp Progression Across Passage" if ch_right == 6 else "Fast-DetectGPT Curvature Progression"
    for ax, ch, ylabel, title in zip(
        axes[1:],
        (1, ch_right),
        ("Predictive Entropy $H_t$ (nats)", ylab_right),
        ("Observer Entropy Progression Across Passage", title_right),
    ):
        for lb in uniq_labs:
            col = LAB_COLORS.get(str(lb), "#334155")
            mean_w = U[labs == lb, :, ch].mean(axis=0)
            ax.plot(prog, mean_w, lw=2.0, color=col, label=str(lb))
        ax.set_xlabel("Passage Progression (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_attention_profile(
    attn_dict: Dict[str, np.ndarray],
    out_path: str,
) -> str:
    """Plot mean learned multi-head attention weights across progression [0% -> 100%]."""
    n_models = len(attn_dict)
    fig, axes = plt.subplots(1, max(1, n_models), figsize=(6.5 * max(1, n_models), 4.2), squeeze=False)
    for ax, (name, attn) in zip(axes[0], attn_dict.items()):
        # attn: (N, H, S)
        mean_h = attn.mean(axis=0)  # (H, S)
        S = mean_h.shape[-1]
        prog = np.linspace(0, 100, S)
        for h_idx in range(mean_h.shape[0]):
            ax.plot(prog, mean_h[h_idx], lw=1.8, alpha=0.85, label=f"Head {h_idx + 1}")
        ax.plot(prog, mean_h.mean(axis=0), lw=2.8, color="black", ls="--", label="Mean Attention")
        ax.axhline(1.0 / S, color="grey", ls=":", lw=1.2, label="Uniform (1/S)")
        ax.set_xlabel("Passage Progression (%)")
        ax.set_ylabel("Learned Attention Weight")
        ax.set_title(f"{name}: Temporal Attention Profile", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison_and_disagreement(
    headline_metrics: Dict[str, Dict[str, Dict[str, float]]],
    test_probs_dict: Dict[str, np.ndarray],
    out_path: str,
) -> str:
    """Plot head-to-head Test Balanced Acc / AUROC bars alongside pairwise prediction disagreement."""
    names = list(headline_metrics.keys())
    te_bal = [headline_metrics[n]["test"]["bal_acc"] for n in names]
    va_bal = [headline_metrics[n]["val"]["bal_acc"] for n in names]
    te_auc = [headline_metrics[n]["test"]["auroc_ovr"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    y_pos = np.arange(len(names))
    ax1.barh(y_pos - 0.18, va_bal, height=0.34, color="#93c5fd", label="Val (n=684) Bal Acc")
    ax1.barh(y_pos + 0.18, te_bal, height=0.34, color="#1d4ed8", label="Untouched Test (n=558) Bal Acc")
    for i, (vb, tb, ta) in enumerate(zip(va_bal, te_bal, te_auc)):
        ax1.text(max(vb, tb) + 0.008, i, f"Test {tb:.3f} | AUROC {ta:.3f}", va="center", fontsize=8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, min(1.0, max(te_bal + va_bal) + 0.22))
    ax1.set_xlabel("18-Class Balanced Accuracy")
    ax1.set_title("Trajectory Probing Suite vs. Static Champion M4 (55/25/20)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Pairwise prediction disagreement on untouched test
    p_names = list(test_probs_dict.keys())
    M = len(p_names)
    preds = [test_probs_dict[k].argmax(axis=-1) for k in p_names]
    dis = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(M):
            dis[i, j] = float(np.mean(preds[i] != preds[j]))

    im = ax2.imshow(dis, cmap="magma", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(M))
    ax2.set_yticks(range(M))
    ax2.set_xticklabels(p_names, rotation=45, ha="right", fontsize=8)
    ax2.set_yticklabels(p_names, fontsize=8)
    for i in range(M):
        for j in range(M):
            ax2.text(j, i, f"{dis[i, j]*100:.0f}%", ha="center", va="center",
                     color="white" if dis[i, j] < 0.6 else "black", fontsize=7.5)
    ax2.set_title("Untouched Test Prediction Disagreement (%)", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
