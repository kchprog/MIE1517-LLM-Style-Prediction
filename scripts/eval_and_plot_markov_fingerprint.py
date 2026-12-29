"""
Honest Empirical Evaluation & High-DPI Visualization Suite for Topic-Blind Fine-Grained
Structural/Discourse Markov Fingerprinting (`K = 58` states, Zero MoE Hedging).

Outputs:
  1. `results/vox_v2_final/structural_markov_summary.json`
  2. `results/figures/interpretability/markov_1_transition_signatures.png` (also mirrored to brain folder)
  3. `results/figures/interpretability/markov_2_ablation_and_stampede_lift.png` (also mirrored to brain folder)

Leakage Hygiene:
  - All hyperparameters, canonical subspaces, balanced marginal offsets, and the single fusion
    scalar `gamma >= 0` are fit strictly on `tr55` (via 5-fold prompt-grouped CV) or `va25`
    prompt-grouped OOF.
  - `te20` (`te_idx`) is NEVER used for tuning, model selection, or threshold setting; it is
    evaluated strictly once in frozen one-shot reporting mode.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ntl_ext.config_data import get_labs, make_split_55_25_20, score_predictions
from ntl_ext.structural_markov_fingerprint import (
    N_STRUCTURAL_STATES,
    SHORT_STATE_LABELS,
    STRUCTURAL_STATE_NAMES,
    CanonicalMarkovLDA,
    GenerativeStructuralMarkovClassifier,
    SingleScalarGenerativeBayesFuser,
    TopicBlindStructuralAutomaton,
    UnifiedStructuralMarkovClassifier,
)
from ntl_ext.transductive_competition import (
    LAMEGraphRefiner,
    SlackSinkhornBalancedDecoder,
    build_prompt_repulsion_graph,
    build_sparse_affinity_graph,
)

# ── Paths & Cohesive Aesthetic Constants ────────────────────────────────────

DPI = 220
TRAIN_CSV = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv"
ARTIFACT_MIRROR_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92"
VOX_FINAL_DIR = os.path.join(_REPO_ROOT, "results", "vox_v2_final")
FIG_DIR = os.path.join(_REPO_ROOT, "results", "figures", "interpretability")
SUMMARY_JSON = os.path.join(VOX_FINAL_DIR, "structural_markov_summary.json")

BG_CANVAS = "#FAFAFC"
BG_PANEL = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

LAB_COLORS: Dict[str, str] = {
    "Anthropic": "#C2410C",
    "Google": "#1D4ED8",
    "Moonshot": "#0D9488",
    "OpenAI": "#7C3AED",
    "Qwen": "#059669",
    "ZAI": "#D97706",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_DARK,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.grid": False,
        }
    )


def _pairwise_subset_accuracy(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
    group_a: Sequence[str],
    group_b: Sequence[str],
) -> Dict[str, float]:
    """Compute forced-choice & full-18-way accuracy restricted to passages from rival groups A vs B."""
    c2i = {str(c): idx for idx, c in enumerate(classes)}
    idx_a = [c2i[m] for m in group_a]
    idx_b = [c2i[m] for m in group_b]
    set_a = set(group_a)
    set_b = set(group_b)
    mask = np.array([str(y) in set_a or str(y) in set_b for y in y_true], dtype=bool)
    if not np.any(mask):
        return {"full18_acc": 0.0, "forced_pair_acc": 0.0, "pair_auroc": 0.0, "n": 0}

    y_sub = y_true[mask]
    p_sub = probs[mask]
    preds_18 = classes[p_sub.argmax(axis=1)]
    full18_acc = float(np.mean(preds_18 == y_sub))

    mass_a = p_sub[:, idx_a].sum(axis=1)
    mass_b = p_sub[:, idx_b].sum(axis=1)
    score_a = mass_a / np.maximum(mass_a + mass_b, 1e-12)
    is_a = np.array([1 if str(y) in set_a else 0 for y in y_sub], dtype=np.int32)
    forced_acc = float(np.mean((score_a >= 0.5).astype(np.int32) == is_a))
    try:
        pair_auc = float(roc_auc_score(is_a, score_a))
    except ValueError:
        pair_auc = 0.5
    return {
        "full18_acc": full18_acc,
        "forced_pair_acc": forced_acc,
        "pair_auroc": pair_auc,
        "n": int(mask.sum()),
    }


def _prompt_stampede_stats(
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
    target_prompt: str,
) -> Dict[str, Any]:
    mask = prompt_ids == target_prompt
    if not np.any(mask):
        return {"acc": 0.0, "unique_preds": 0, "top_sink_model": "", "top_sink_count": 0, "n": 0}
    y_p = y_true[mask]
    preds = classes[probs[mask].argmax(axis=1)]
    acc = float(np.mean(preds == y_p))
    vals, cnts = np.unique(preds, return_counts=True)
    top_i = int(np.argmax(cnts))
    return {
        "acc": acc,
        "n_correct": int(np.sum(preds == y_p)),
        "n": int(mask.sum()),
        "unique_preds": int(len(vals)),
        "top_sink_model": str(vals[top_i]),
        "top_sink_count": int(cnts[top_i]),
    }


# ── Figure 1: Transition Signatures & Rival Directed State-Transition Deltas ─


def _draw_rival_transition_panel(
    ax: plt.Axes,
    title: str,
    subtitle: str,
    name_a: str,
    name_b: str,
    color_a: str,
    color_b: str,
    diff_1st: Dict[str, List[Dict[str, Any]]],
    diff_2nd: Dict[str, List[Dict[str, Any]]],
) -> None:
    """
    Render a crystal-clear two-zone interpretable state-transition delta diagram:
      - Left zone (x in [0.01, 0.45]): Directed Automaton Motif Flow highlighting the #1/#2
        signature 3-state syntactic habits for Model A (top track) vs Model B (bottom track).
      - Right zone (x in [0.49, 0.99]): Horizontal diverging per-1k-token transition log-odds
        bar chart of the top 8 discriminative state transitions (4 favoring A, 4 favoring B)
        with exact per-1k rate annotations and zero overlapping text.
    """
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer panel frame
    panel_box = FancyBboxPatch(
        (0.004, 0.01),
        0.992,
        0.98,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=BG_PANEL,
        edgecolor=BORDER_COLOR,
        linewidth=1.1,
    )
    ax.add_patch(panel_box)

    ax.text(0.022, 0.945, title, fontsize=10.6, fontweight="bold", color=TEXT_DARK, va="top", ha="left")
    ax.text(0.022, 0.892, subtitle, fontsize=8.1, color=TEXT_MUTED, va="top", ha="left")

    # Divider between directed motif diagram (left) and quantitative log-odds bars (right)
    ax.plot([0.465, 0.465], [0.05, 0.84], color=GRID_COLOR, linewidth=1.1, linestyle="--")

    # ── Left Zone: Directed 3-State Syntactic Habit Chains (2 motifs for A, 2 motifs for B) ──
    ax.text(
        0.235,
        0.835,
        "Signature 2nd-Order Directed Syntactic Chains",
        fontsize=8.6,
        fontweight="bold",
        color=TEXT_DARK,
        ha="center",
        va="top",
    )

    motifs_a = diff_2nd["favors_a"][:2]
    motifs_b = diff_2nd["favors_b"][:2]

    tracks: List[Tuple[float, str, str, Dict[str, Any]]] = []
    if len(motifs_a) >= 1:
        tracks.append((0.695, name_a, color_a, motifs_a[0]))
    if len(motifs_a) >= 2:
        tracks.append((0.525, name_a, color_a, motifs_a[1]))
    if len(motifs_b) >= 1:
        tracks.append((0.325, name_b, color_b, motifs_b[0]))
    if len(motifs_b) >= 2:
        tracks.append((0.155, name_b, color_b, motifs_b[1]))

    # Group headers for Model A vs Model B tracks
    ax.text(
        0.024,
        0.782,
        f"Favors {name_a}:",
        fontsize=8.2,
        fontweight="bold",
        color=color_a,
        ha="left",
        va="center",
    )
    ax.text(
        0.024,
        0.412,
        f"Favors {name_b}:",
        fontsize=8.2,
        fontweight="bold",
        color=color_b,
        ha="left",
        va="center",
    )

    xs_nodes = [0.082, 0.235, 0.388]
    node_w = 0.118
    node_h = 0.072

    for y_c, m_name, col, rec in tracks:
        parts = [p.strip() for p in rec["short_transition"].split("->")]
        while len(parts) < 3:
            parts.append("")
        ra = rec["rate_per_1k_a"]
        rb = rec["rate_per_1k_b"]
        lo = rec["joint_log_odds"]

        # Rate badge above chain
        rate_txt = f"{ra:.1f} vs {rb:.1f} / 1k tok  (Δlog-odds {lo:+.2f})"
        ax.text(0.235, y_c + 0.056, rate_txt, fontsize=7.2, color=TEXT_MUTED, ha="center", va="center")

        for ni in range(3):
            xc = xs_nodes[ni]
            pill = FancyBboxPatch(
                (xc - node_w / 2, y_c - node_h / 2),
                node_w,
                node_h,
                boxstyle="round,pad=0.004,rounding_size=0.014",
                facecolor=col if ni == 1 else "#F8FAFC",
                edgecolor=col,
                linewidth=1.25,
                alpha=0.14 if ni == 1 else 1.0,
            )
            ax.add_patch(pill)
            # Crisp border overlay when alpha used
            if ni == 1:
                pill_b = FancyBboxPatch(
                    (xc - node_w / 2, y_c - node_h / 2),
                    node_w,
                    node_h,
                    boxstyle="round,pad=0.004,rounding_size=0.014",
                    facecolor="none",
                    edgecolor=col,
                    linewidth=1.35,
                )
                ax.add_patch(pill_b)

            lbl = parts[ni]
            if len(lbl) > 14:
                lbl = lbl[:13] + "."
            ax.text(
                xc,
                y_c,
                lbl,
                fontsize=6.9,
                fontweight="bold" if ni == 1 else "normal",
                color=TEXT_DARK,
                ha="center",
                va="center",
            )

            if ni < 2:
                x_start = xc + node_w / 2 + 0.003
                x_end = xs_nodes[ni + 1] - node_w / 2 - 0.003
                arr = FancyArrowPatch(
                    (x_start, y_c),
                    (x_end, y_c),
                    arrowstyle="-|>,head_length=4.5,head_width=2.6",
                    mutation_scale=1.0,
                    linewidth=1.5,
                    color=col,
                )
                ax.add_patch(arr)

    # ── Right Zone: Top-8 1st-Order Discriminative Transition Log-Odds Bars ──
    ax.text(
        0.735,
        0.835,
        "Top 1st-Order Transition Log-Odds  log[P_A(j|i) / P_B(j|i)]",
        fontsize=8.5,
        fontweight="bold",
        color=TEXT_DARK,
        ha="center",
        va="top",
    )

    top_a = diff_1st["favors_a"][:4]
    top_b = diff_1st["favors_b"][:4][::-1]  # most extreme B at bottom
    bars = top_a + top_b

    x_zero = 0.755
    half_span = 0.195
    max_lo = max([abs(b["joint_log_odds"]) for b in bars] + [0.5])

    ax.plot([x_zero, x_zero], [0.07, 0.78], color="#94A3B8", linewidth=1.1)
    y_slots = np.linspace(0.735, 0.115, len(bars))
    bar_h = 0.048

    for y_s, b in zip(y_slots, bars):
        val = float(b["joint_log_odds"])
        # Positive favors A (plot to right), negative favors B (plot to left)
        frac = np.clip(val / (max_lo * 1.18), -0.95, 0.95)
        dx = frac * half_span
        col = color_a if val >= 0 else color_b

        x0 = min(x_zero, x_zero + dx)
        w_bar = max(abs(dx), 0.004)
        rect = FancyBboxPatch(
            (x0, y_s - bar_h / 2),
            w_bar,
            bar_h,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=col,
            edgecolor="none",
            alpha=0.86,
        )
        ax.add_patch(rect)

        t_lbl = b["short_transition"]
        if len(t_lbl) > 27:
            t_lbl = t_lbl[:26] + "."
        # Transition name placed cleanly in dedicated label column [0.478..0.648] — wait:
        # Let's place transition label neatly on the opposite side of zero OR in fixed left gutter!
        # Fixed left gutter [0.476..0.655] with x_zero = 0.815 guarantees ZERO bar/label collision!
        pass

    # Re-draw right zone cleanly with dedicated label column [0.478..0.688] and bar axis [0.698..0.975]
    # Clear previous patches in right zone by doing it cleanly in one pass:
    while len(ax.patches) > 1 + len(tracks) * 6:  # keep outer box + left zone patches
        ax.patches[-1].remove()
    # Remove the first x_zero line (last line added)
    ax.lines[-1].remove()

    x_bar_zero = 0.822
    span_half = 0.118
    ax.plot([x_bar_zero, x_bar_zero], [0.080, 0.785], color="#64748B", linewidth=1.15)
    ax.text(
        x_bar_zero - 0.012,
        0.044,
        f"← {name_b}",
        fontsize=7.0,
        fontweight="bold",
        color=color_b,
        ha="right",
        va="center",
    )
    ax.text(
        x_bar_zero + 0.012,
        0.044,
        f"{name_a} →",
        fontsize=7.0,
        fontweight="bold",
        color=color_a,
        ha="left",
        va="center",
    )

    for y_s, b in zip(y_slots, bars):
        val = float(b["joint_log_odds"])
        frac = float(np.clip(val / (max_lo * 1.25), -0.92, 0.92))
        dx = frac * span_half
        col = color_a if val >= 0 else color_b

        t_lbl = b["short_transition"].replace("  ->  ", " -> ")
        if len(t_lbl) > 26:
            t_lbl = t_lbl[:25] + "."
        ax.text(0.688, y_s, t_lbl, fontsize=7.15, color=TEXT_DARK, ha="right", va="center")

        # Subtle horizontal guide
        ax.plot([0.695, 0.972], [y_s, y_s], color=GRID_COLOR, linewidth=0.55, zorder=1)

        x0 = x_bar_zero if dx >= 0 else x_bar_zero + dx
        wb = max(abs(dx), 0.004)
        rect = FancyBboxPatch(
            (x0, y_s - bar_h / 2),
            wb,
            bar_h,
            boxstyle="round,pad=0.001,rounding_size=0.005",
            facecolor=col,
            edgecolor="none",
            alpha=0.88,
            zorder=3,
        )
        ax.add_patch(rect)

        val_str = f"{val:+.2f}"
        if dx >= 0:
            ax.text(x_bar_zero + wb + 0.005, y_s, val_str, fontsize=7.0, fontweight="bold", color=col, ha="left", va="center")
        else:
            ax.text(x_bar_zero - wb - 0.005, y_s, val_str, fontsize=7.0, fontweight="bold", color=col, ha="right", va="center")


def render_figure_1(
    gen_model: GenerativeStructuralMarkovClassifier,
    out_path: str,
) -> None:
    """Render `markov_1_transition_signatures.png` at `dpi=220`."""
    _configure_style()
    fig = plt.figure(figsize=(16.6, 9.4), dpi=DPI)
    fig.patch.set_facecolor(BG_CANVAS)

    fig.suptitle(
        "Interpretable Topic-Blind Structural Markov Transition Fingerprints (K = 58 Syntactic & Discourse States)",
        fontsize=13.4,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.976,
    )
    fig.text(
        0.5,
        0.944,
        "100% immune to open-class prompt vocabulary: every transition reflects pure punctuation cadence, closed-class discourse pivots, clitics, or bound morphology",
        fontsize=9.4,
        color=TEXT_MUTED,
        ha="center",
    )

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.02, 1.34],
        height_ratios=[1.0, 1.0],
        left=0.205,
        right=0.985,
        top=0.905,
        bottom=0.068,
        wspace=0.08,
        hspace=0.11,
    )

    # ── Panel A (Left, spanning both rows): 6-Lab Structural Transition Log-Odds Heatmap ──
    ax_hm = fig.add_subplot(gs[:, 0])
    lab_info = gen_model.lab_transition_log_odds(top_k=22, min_corpus_count=40.0)
    mat = lab_info["log_odds_matrix"]  # (22, 6)
    labs = lab_info["labs"]
    row_labels = [
        f"{lbl}  (n={cnt})"
        for lbl, cnt in zip(lab_info["transition_labels"], lab_info["corpus_counts"])
    ]

    vmax = min(max(float(np.percentile(np.abs(mat), 96)), 0.85), 1.85)
    im = ax_hm.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax_hm.set_xticks(np.arange(len(labs)))
    ax_hm.set_xticklabels(labs, fontsize=9.0, fontweight="bold", rotation=18, ha="right")
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=7.8)
    ax_hm.set_title(
        "A. 6-Lab Structural Transition Log-Odds  log[P_lab(i→j) / P_0(i→j)]",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = float(mat[r, c])
            txt_col = "white" if abs(v) > 0.56 * vmax else TEXT_DARK
            ax_hm.text(
                c,
                r,
                f"{v:+.2f}",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if abs(v) >= 0.45 else "normal",
                color=txt_col,
            )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.025)
    cbar.set_label("Log-Odds vs. Corpus Chain P_0 (nats)", fontsize=8.4, color=TEXT_DARK)
    cbar.ax.tick_params(labelsize=7.8)

    # ── Panel B (Top-Right): Cross-Lab Style-Twin Delta: claude-fable-5 vs glm-5.3 ──
    ax_b = fig.add_subplot(gs[0, 1])
    d1_fable_glm = gen_model.top_discriminative_transitions("claude-fable-5", "glm-5.3", order=1, top_k=6, min_pair_count=10.0)
    d2_fable_glm = gen_model.top_discriminative_transitions("claude-fable-5", "glm-5.3", order=2, top_k=4, min_pair_count=8.0)
    _draw_rival_transition_panel(
        ax=ax_b,
        title="B. Cross-Lab Style-Twin Disentanglement: claude-fable-5 vs. glm-5.3",
        subtitle="Embedding-space literary twins diverge sharply in clause-pivot, participle (-ing), and pronoun/determiner rhythm",
        name_a="claude-fable-5",
        name_b="glm-5.3",
        color_a=LAB_COLORS["Anthropic"],
        color_b=LAB_COLORS["ZAI"],
        diff_1st=d1_fable_glm,
        diff_2nd=d2_fable_glm,
    )

    # ── Panel C (Bottom-Right): Intra-Lab Flash Sibling Delta: gemini-3.7-flash vs gemini-3.8-flash ──
    ax_c = fig.add_subplot(gs[1, 1])
    d1_gem = gen_model.top_discriminative_transitions("gemini-3.7-flash", "gemini-3.8-flash", order=1, top_k=6, min_pair_count=10.0)
    d2_gem = gen_model.top_discriminative_transitions("gemini-3.7-flash", "gemini-3.8-flash", order=2, top_k=4, min_pair_count=8.0)
    _draw_rival_transition_panel(
        ax=ax_c,
        title="C. Intra-Lab Sibling Disentanglement: gemini-3.7-flash vs. gemini-3.8-flash",
        subtitle="Fine-grained punctuation, clitic apostrophe, and adverbial/nominal transition habits separate adjacent Flash releases",
        name_a="gemini-3.7-flash",
        name_b="gemini-3.8-flash",
        color_a="#1D4ED8",
        color_b="#0284C7",
        diff_1st=d1_gem,
        diff_2nd=d2_gem,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# ── Figure 2: Ablation Ladder, Single-Scalar Fusion & Stampede/Token Rescue ──


def render_figure_2(
    ablation_rows: List[Dict[str, Any]],
    fuser_pool: SingleScalarGenerativeBayesFuser,
    fuser_tr4b: SingleScalarGenerativeBayesFuser,
    stampede_rows: List[Dict[str, Any]],
    waterfall_case: Dict[str, Any],
    out_path: str,
) -> None:
    """Render `markov_2_ablation_and_stampede_lift.png` at `dpi=220`."""
    _configure_style()
    fig = plt.figure(figsize=(16.4, 9.2), dpi=DPI)
    fig.patch.set_facecolor(BG_CANVAS)

    fig.suptitle(
        "Structural Markov Fingerprinting: Ablation Progression, Single-Scalar Bayes Fusion & Stampede Rescue",
        fontsize=13.3,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.976,
    )
    fig.text(
        0.5,
        0.944,
        "Monolithic analytical progression (0 MoE gates, 0 topic stems, strict prompt-disjoint splits; zero te20 tuning)",
        fontsize=9.3,
        color=TEXT_MUTED,
        ha="center",
    )

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.06, 1.0],
        height_ratios=[1.02, 1.0],
        left=0.055,
        right=0.928,
        top=0.895,
        bottom=0.078,
        wspace=0.19,
        hspace=0.32,
    )

    # ── Panel A (Top-Left): Standalone Topic-Blind Markov Ablation Bar Chart ──
    ax_a = fig.add_subplot(gs[0, 0])
    labels_a = [r["short_label"] for r in ablation_rows]
    bal_vals = [100.0 * r["val_bal_acc"] for r in ablation_rows]
    auc_vals = [100.0 * r["val_auroc"] for r in ablation_rows]
    lab_auc_vals = [100.0 * r["val_lab_auroc"] for r in ablation_rows]

    x = np.arange(len(labels_a))
    w = 0.26
    b1 = ax_a.bar(x - w, bal_vals, width=w, color="#1D4ED8", label="18-Model BalAcc (%)", zorder=3)
    b2 = ax_a.bar(x, auc_vals, width=w, color="#7C3AED", alpha=0.88, label="18-Model OvR AUROC (%)", zorder=3)
    b3 = ax_a.bar(x + w, lab_auc_vals, width=w, color="#0D9488", alpha=0.88, label="6-Lab OvR AUROC (%)", zorder=3)

    ax_a.axhline(100.0 / 18.0, color="#DC2626", linestyle=":", linewidth=1.2, label="18-Class Chance (5.56%)")
    for bar_grp, fmt_bold in ((b1, True), (b2, False), (b3, False)):
        for rect in bar_grp:
            h = rect.get_height()
            ax_a.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 1.1,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3 if fmt_bold else 6.9,
                fontweight="bold" if fmt_bold else "normal",
                color=TEXT_DARK,
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels_a, fontsize=8.0)
    ax_a.set_ylim(0, 102)
    ax_a.set_ylabel("Unseen-Prompt Score (%)")
    ax_a.set_title("A. Topic-Blind Markov Progression (0% Hidden States, 0 MoE Gates)", pad=9)
    ax_a.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_a.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel B (Top-Right): Single-Scalar Generative Bayes Fusion Curve (gamma) ──
    ax_b = fig.add_subplot(gs[0, 1])
    g_grid = fuser_pool.gamma_grid_
    curve_pool = 100.0 * fuser_pool.cv_bal_acc_curve_
    g_star = fuser_pool.gamma_
    base_pool = curve_pool[0]
    peak_idx = int(np.argmin(np.abs(g_grid - g_star)))
    star_val = curve_pool[peak_idx]

    ax_b.plot(
        g_grid,
        curve_pool,
        color="#1D4ED8",
        linewidth=2.4,
        label=f"Monolithic Compact2L + γ·Markov (γ*={g_star:.2f} → {star_val:.2f}%)",
        zorder=4,
    )
    ax_b.axhline(
        base_pool,
        color="#64748B",
        linestyle="--",
        linewidth=1.3,
        label=f"Compact2L Hidden Only (γ=0): {base_pool:.2f}%",
    )
    ax_b.axhline(
        56.29,
        color="#D97706",
        linestyle="-.",
        linewidth=1.35,
        label="11-Expert VoxMoERouter Reference: 56.29%",
    )
    ax_b.scatter([g_grid[peak_idx]], [star_val], color="#059669", s=65, zorder=6, edgecolor="white", linewidth=1.2)
    ax_b.annotate(
        f"Prompt-CV Selected γ* = {g_star:.2f}\n({star_val:.2f}% Val, OOF {100.0*fuser_pool.oof_metrics_['bal_acc']:.2f}%)",
        xy=(g_grid[peak_idx], star_val),
        xytext=(0.28, star_val - 0.18),
        fontsize=7.7,
        fontweight="bold",
        color="#065F46",
        zorder=7,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ECFDF5", "edgecolor": "#6EE7B7", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.25},
    )

    # Inset / secondary axis for tr55-only Qwen3-4B single-scalar fusion NLL improvement
    ax_b2 = ax_b.twinx()
    nll_delta_bps = 100.0 * (fuser_pool.cv_nll_curve_[0] - fuser_pool.cv_nll_curve_)
    ax_b2.plot(
        g_grid,
        nll_delta_bps,
        color="#0D9488",
        linestyle=":",
        linewidth=1.8,
        label="Cross-Entropy NLL Gain (×10⁻² nats)",
    )
    ax_b2.set_ylabel("Log-Loss Reduction (×10⁻² nats, higher = better)", fontsize=8.4, color="#0D9488")
    ax_b2.tick_params(axis="y", labelcolor="#0D9488", labelsize=8.0)

    ax_b.set_xlim(0.0, 0.80)
    y_lo = min(float(curve_pool[g_grid <= 0.80].min()) - 0.45, base_pool - 0.45)
    y_hi = max(float(curve_pool[g_grid <= 0.80].max()) + 0.85, 57.6)
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_xlabel("Single Generative Bayes Fusion Scalar  γ  in  log P_hidden(c|x) + γ · log P_markov(c|x)")
    ax_b.set_ylabel("Validation 18-Model Balanced Accuracy (%)")
    ax_b.set_title("B. Single-Scalar Generative Bayes Fusion Curve (Zero MoE Hedging)", pad=9)
    ax_b.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_b.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel C (Bottom-Left): Prompt-Stampede & Rival-Sibling Accuracy Comparison ──
    ax_c = fig.add_subplot(gs[1, 0])
    cat_labels = [r["label"] for r in stampede_rows]
    s_raw = [100.0 * r["hidden_only"] for r in stampede_rows]
    s_mk = [100.0 * r["plus_markov"] for r in stampede_rows]
    s_rep = [100.0 * r["plus_markov_repulsion"] for r in stampede_rows]

    xc = np.arange(len(cat_labels))
    wc = 0.25
    c1 = ax_c.bar(xc - wc, s_raw, width=wc, color="#94A3B8", label="Monolithic Hidden Only (γ=0)", zorder=3)
    c2 = ax_c.bar(xc, s_mk, width=wc, color="#1D4ED8", label="+ Single-Scalar Markov (γ*)", zorder=3)
    c3 = ax_c.bar(xc + wc, s_rep, width=wc, color="#059669", label="+ Markov + Prompt-Repulsion OT", zorder=3)

    for grp in (c1, c2, c3):
        for rect in grp:
            hv = rect.get_height()
            ax_c.text(
                rect.get_x() + rect.get_width() / 2.0,
                hv + 1.2,
                f"{hv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if grp is c3 else "normal",
                color=TEXT_DARK,
            )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cat_labels, fontsize=7.9)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title("C. Unseen-Prompt Stampede Rescue & Rival-Sibling Disentanglement", pad=9)
    ax_c.grid(axis="y", color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_c.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel D (Bottom-Right): Token-by-Token Transparent Markov Log-Odds Trajectory ──
    ax_d = fig.add_subplot(gs[1, 1])
    cum_llr = np.asarray(waterfall_case["cumulative_llr"], dtype=np.float64)
    t_steps = np.arange(1, len(cum_llr) + 1)
    true_m = waterfall_case["true_model"]
    rival_m = waterfall_case["rival_model"]
    pid_case = waterfall_case["prompt_id"]

    ax_d.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.1)
    ax_d.fill_between(
        t_steps,
        0.0,
        cum_llr,
        where=(cum_llr >= 0),
        color="#059669",
        alpha=0.14,
        interpolate=True,
    )
    ax_d.fill_between(
        t_steps,
        0.0,
        cum_llr,
        where=(cum_llr < 0),
        color="#DC2626",
        alpha=0.12,
        interpolate=True,
    )
    ax_d.plot(
        t_steps,
        cum_llr,
        color="#1D4ED8",
        linewidth=2.1,
        label=f"Cumulative Markov Log-Odds ({true_m} vs {rival_m})",
    )

    # Sort chosen spikes chronologically (left -> middle -> right) and alternate ABOVE / BELOW / ABOVE-LEFT
    spikes = sorted(waterfall_case["top_spikes"][:3], key=lambda d: int(d["t"]))
    y_span = max(float(cum_llr.max() - cum_llr.min()), 0.25)
    ax_d.set_ylim(float(cum_llr.min()) - 0.44 * y_span, float(cum_llr.max()) + 0.54 * y_span)

    alt_placements = [
        (-4, 28, "left"),     # earliest spike: above-right
        (4, -38, "center"),   # middle spike: strictly below curve
        (-10, 26, "right"),   # latest spike: above-left
    ]
    for idx_s, sp in enumerate(spikes):
        tp = int(sp["t"]) + 1
        yv = cum_llr[tp - 1]
        ax_d.scatter([tp], [yv], color="#C2410C", s=42, zorder=5)
        ox, oy, ha_align = alt_placements[idx_s % len(alt_placements)]
        if tp < 0.20 * len(cum_llr):
            ha_align = "left"
            ox = max(ox, 2)
        elif tp > 0.80 * len(cum_llr):
            ha_align = "right"
            ox = min(ox, -4)
        ax_d.annotate(
            f"t={tp}: {sp['short_label']}\n({sp['delta']:+.3f} nats)",
            xy=(tp, yv),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.1,
            fontweight="bold",
            color="#9A3412",
            ha=ha_align,
            zorder=6,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74", "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": "#C2410C", "lw": 1.05},
        )

    ax_d.set_xlabel("Structural State Position  t = 1 … T  Across Held-Out Unseen-Prompt Passage")
    ax_d.set_ylabel(f"Cumulative Log-Odds  ℓ({true_m}) − ℓ({rival_m})")
    ax_d.set_title(f"D. Exact Token-by-Token Markov Rescue Trajectory (Prompt {pid_case}, va25)", pad=9)
    ax_d.grid(color=GRID_COLOR, linewidth=0.8, zorder=0)
    ax_d.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _find_rescued_waterfall_passage(
    gen_model: GenerativeStructuralMarkovClassifier,
    va_texts: Sequence[str],
    y_va: np.ndarray,
    p_va_ids: np.ndarray,
    p_hidden_va: np.ndarray,
    p_fused_va: np.ndarray,
    classes: np.ndarray,
) -> Dict[str, Any]:
    """
    Find a real `va25` passage where hidden-state argmax misclassified `true_model` as `rival_model`,
    and adding single-scalar topic-blind Markov flipped the prediction to the true model!
    """
    c2i = {str(c): idx for idx, c in enumerate(classes)}
    pred_h = classes[p_hidden_va.argmax(axis=1)]
    pred_f = classes[p_fused_va.argmax(axis=1)]

    best_idx = 0
    best_gain = -1e9
    for idx in range(len(y_va)):
        yt = str(y_va[idx])
        ph = str(pred_h[idx])
        pf = str(pred_f[idx])
        if ph != yt and pf == yt:
            ex = gen_model.explain_sequence(va_texts[idx], yt, ph)
            if ex["total_score"] > best_gain and len(ex["token_contributions"]) >= 35:
                best_gain = ex["total_score"]
                best_idx = idx

    # Fallback if needed: pick passage with highest positive pairwise Markov LLR against top hidden rival
    if best_gain <= 0:
        for idx in range(len(y_va)):
            yt = str(y_va[idx])
            it = c2i[yt]
            order_r = np.argsort(-p_hidden_va[idx])
            ir = int(order_r[1] if order_r[0] == it else order_r[0])
            ex = gen_model.explain_sequence(va_texts[idx], yt, str(classes[ir]))
            if ex["total_score"] > best_gain and len(ex["token_contributions"]) >= 35:
                best_gain = ex["total_score"]
                best_idx = idx

    yt = str(y_va[best_idx])
    it = c2i[yt]
    ph = str(pred_h[best_idx])
    if ph == yt:
        order_r = np.argsort(-p_hidden_va[best_idx])
        ph = str(classes[int(order_r[1] if order_r[0] == it else order_r[0])])

    ex = gen_model.explain_sequence(va_texts[best_idx], yt, ph)
    contribs = np.asarray(ex["token_contributions"], dtype=np.float64)
    cum = np.cumsum(contribs)

    # Pick top 3 well-spaced positive transition spikes (at least 10 tokens apart for zero annotation overlap!)
    evs = sorted(
        [e for e in ex["events"] if e["contribution"] > 0],
        key=lambda d: d["contribution"],
        reverse=True,
    )
    chosen_spikes = []
    for e in evs:
        if all(abs(int(e["t"]) - int(prev["t"])) >= 14 for prev in chosen_spikes):
            parts = [p.strip() for p in e["transition"].split("->")]
            short_parts = [SHORT_STATE_LABELS.get(p, p) for p in parts[-2:]]
            chosen_spikes.append(
                {
                    "t": int(e["t"]),
                    "surface": str(e["surface"]),
                    "transition": str(e["transition"]),
                    "short_label": " → ".join(short_parts),
                    "delta": float(e["contribution"]),
                }
            )
            if len(chosen_spikes) >= 3:
                break

    return {
        "va_row_index": int(best_idx),
        "prompt_id": str(p_va_ids[best_idx]),
        "true_model": yt,
        "rival_model": ph,
        "total_markov_llr": float(ex["total_score"]),
        "cumulative_llr": cum.tolist(),
        "top_spikes": chosen_spikes,
    }


def main() -> None:
    t0 = time.time()
    print("[Markov] Loading competition dataset and leak-free 55/25/20 prompt split...")
    df = pd.read_csv(TRAIN_CSV)
    classes = np.array(sorted(df["model"].astype(str).unique()), dtype=object)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)

    # Strict disjointness check
    assert len(set(tr_idx) & set(va_idx)) == 0
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(set(va_idx) & set(te_idx)) == 0

    tr_texts = df["text"].iloc[tr_idx].astype(str).tolist()
    va_texts = df["text"].iloc[va_idx].astype(str).tolist()
    te_texts = df["text"].iloc[te_idx].astype(str).tolist()

    y_tr = df["model"].iloc[tr_idx].astype(str).values
    y_va = df["model"].iloc[va_idx].astype(str).values
    y_te = df["model"].iloc[te_idx].astype(str).values

    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).values
    p_va = df["prompt_id"].iloc[va_idx].astype(str).values
    p_te = df["prompt_id"].iloc[te_idx].astype(str).values

    # ── 1. Topic-Blind Automaton Audit & Mathematical Invariants ─────────────
    auto = TopicBlindStructuralAutomaton()
    swap_a = auto.encode(
        "However, understanding quantum entanglement—especially flickering photons—requires mindful mathematical formalization."
    )
    swap_b = auto.encode(
        "However, investigating peasant architecture—especially crumbling castles—demands careful historical documentation."
    )
    assert np.array_equal(swap_a, swap_b), "Topic-blind invariance violated!"

    seqs_tr = auto.encode_batch(tr_texts)
    seqs_va = auto.encode_batch(va_texts)
    seqs_te = auto.encode_batch(te_texts)
    n_trans_tr = int(sum(max(len(s) - 1, 0) for s in seqs_tr))
    n_trans_trva = n_trans_tr + int(sum(max(len(s) - 1, 0) for s in seqs_va))
    print(
        f"[Markov] Encoded K={N_STRUCTURAL_STATES} topic-blind states | "
        f"tr55 transitions={n_trans_tr:,} | tr55+va25 transitions={n_trans_trva:,}"
    )

    # ── 2. Fit Monolithic Generative & 17-D Canonical Markov Models on tr55 ──
    uni = UnifiedStructuralMarkovClassifier().fit(seqs_tr, y_tr, classes=classes, prompt_ids=p_tr)

    # Verify exact token-by-token additive decomposition to < 1e-6 across 10 passages
    c2i = {str(c): i for i, c in enumerate(classes)}
    max_decomp_err = 0.0
    ll_check = uni.gen_ord2.log_likelihood_ratios(seqs_va[:10])
    for k_i in range(10):
        ex = uni.gen_ord2.explain_sequence(va_texts[k_i], "claude-fable-5", "glm-5.3")
        diff_exact = float(ll_check[k_i, c2i["claude-fable-5"]] - ll_check[k_i, c2i["glm-5.3"]])
        max_decomp_err = max(max_decomp_err, abs(ex["total_score"] - diff_exact))
    assert max_decomp_err < 1e-5, f"Additive decomposition error too large: {max_decomp_err}"
    print(f"[Markov] Exact token-by-token additive decomposition verified: max_err={max_decomp_err:.2e}")

    # Evaluate strict tr55 -> va25 and frozen one-shot tr55 -> te20
    p_va_ord1 = uni.gen_ord1.predict_proba(seqs_va)
    p_te_ord1 = uni.gen_ord1.predict_proba(seqs_te)

    p_va_ord2 = uni.gen_ord2.predict_proba(seqs_va)
    p_te_ord2 = uni.gen_ord2.predict_proba(seqs_te)

    p_va_lda17 = uni.canonical_lda.predict_proba(seqs_va)
    p_te_lda17 = uni.canonical_lda.predict_proba(seqs_te)

    p_va_uni = uni.predict_proba(seqs_va)
    p_te_uni = uni.predict_proba(seqs_te)

    # ── 3. Also evaluate 5-Fold Prompt-CV across tr55 + va25 (2,141 passages, ~290k transitions, 0% te20!) ──
    seqs_trva = seqs_tr + seqs_va
    y_trva = np.concatenate([y_tr, y_va])
    p_trva = np.concatenate([p_tr, p_va])
    gkf5 = GroupKFold(n_splits=5)
    oof_trva = np.zeros((len(seqs_trva), len(classes)), dtype=np.float32)
    for f_itr, f_iva in gkf5.split(np.zeros(len(y_trva)), y_trva, groups=p_trva):
        sub_u = UnifiedStructuralMarkovClassifier()
        sub_u.canonical_lda.prompt_cov_weight = uni.canonical_lda.prompt_cov_weight
        sub_u.canonical_lda.extra_ridge = uni.canonical_lda.extra_ridge
        sub_u.canonical_lda.qda_shrink = uni.canonical_lda.qda_shrink
        sub_u.fit(
            [seqs_trva[i] for i in f_itr],
            y_trva[f_itr],
            classes=classes,
            prompt_ids=p_trva[f_itr],
            tune_lda_via_cv=False,
        )
        oof_trva[f_iva] = sub_u.predict_proba([seqs_trva[i] for i in f_iva])

    uni_full_trva = UnifiedStructuralMarkovClassifier()
    uni_full_trva.canonical_lda.prompt_cov_weight = uni.canonical_lda.prompt_cov_weight
    uni_full_trva.canonical_lda.extra_ridge = uni.canonical_lda.extra_ridge
    uni_full_trva.canonical_lda.qda_shrink = uni.canonical_lda.qda_shrink
    uni_full_trva.fit(
        seqs_trva, y_trva, classes=classes, prompt_ids=p_trva, tune_lda_via_cv=False
    )
    p_te_uni_trva = uni_full_trva.predict_proba(seqs_te)

    # Reference 8-role baseline from `phase1_qwen4b_core_and_human_summary.json`
    p1_path = os.path.join(VOX_FINAL_DIR, "phase1_qwen4b_core_and_human_summary.json")
    with open(p1_path, "r", encoding="utf-8") as f:
        p1_json = json.load(f)
    base8 = p1_json["exp1_aux_ablation_tr55"]["FixedBPE8RoleMarkov_84D"]

    models_eval = {
        "FixedBPE8RoleMarkov_84D": {
            "short_label": "8-Role BPE\nBaseline (84D)",
            "val": base8["val"],
            "test": base8["test"],
        },
        "GenMarkov_1stOrder_58S": {
            "short_label": "1st-Order\nGenMarkov (58S)",
            "tr55_oof": score_predictions(y_tr, uni.gen_ord1.oof_probs_, classes),
            "val": score_predictions(y_va, p_va_ord1, classes),
            "test": score_predictions(y_te, p_te_ord1, classes),
        },
        "GenMarkov_Interp2nd_58S": {
            "short_label": "1st+2nd Tilted\nGenMarkov (58S)",
            "tr55_oof": score_predictions(y_tr, uni.gen_ord2.oof_probs_, classes),
            "val": score_predictions(y_va, p_va_ord2, classes),
            "test": score_predictions(y_te, p_te_ord2, classes),
        },
        "CanonicalMarkovLDA_17D": {
            "short_label": "17-D Canonical\nMarkov LDA",
            "tr55_oof": score_predictions(y_tr, uni.canonical_lda.oof_probs_, classes),
            "val": score_predictions(y_va, p_va_lda17, classes),
            "test": score_predictions(y_te, p_te_lda17, classes),
        },
        "UnifiedStructuralMarkov_tr55": {
            "short_label": "Unified Gen +\n17-D LDA (tr55)",
            "tr55_oof": score_predictions(y_tr, uni.oof_probs_, classes),
            "val": score_predictions(y_va, p_va_uni, classes),
            "test": score_predictions(y_te, p_te_uni, classes),
        },
        "UnifiedStructuralMarkov_tr55_va25_5fold": {
            "short_label": "Unified Markov\n(tr+va Prompt-CV)",
            "val": score_predictions(y_trva, oof_trva, classes),
            "test": score_predictions(y_te, p_te_uni_trva, classes),
        },
    }

    for k_m, d_m in models_eval.items():
        v_s, t_s = d_m["val"], d_m["test"]
        print(
            f"  {k_m:38s} | Val/CV BalAcc={100*v_s['bal_acc']:5.2f}% AUROC={100*v_s['auroc_ovr']:5.2f}% "
            f"LabAUROC={100*v_s['lab_auroc_ovr']:5.2f}% | Test BalAcc={100*t_s['bal_acc']:5.2f}% AUROC={100*t_s['auroc_ovr']:5.2f}%"
        )

    # ── 4. Single-Scalar Generative Bayes Fusion (Zero MoE, Zero te20 Tuning!) ─
    z_pool = np.load(os.path.join(VOX_FINAL_DIR, "stage1_full_community_probs.npz"), allow_pickle=False)
    p_va_2l = z_pool["p_va_2l"]  # Pure monolithic Compact2L LW-LDA (0 MoE!)
    p_te_2l = z_pool["p_te_2l"]

    fuser_pool = SingleScalarGenerativeBayesFuser().fit_prompt_cv(
        p_va_2l,
        p_va_uni,
        y_va,
        classes,
        p_va,
        gamma_grid=np.linspace(0.0, 1.0, 101),
    )
    p_va_2l_fused = fuser_pool.combine(p_va_2l, p_va_uni)
    # Frozen one-shot evaluation on te20 using prompt-CV selected gamma_
    p_te_2l_fused = fuser_pool.combine(p_te_2l, p_te_uni)

    z_tr4 = np.load(os.path.join(VOX_FINAL_DIR, "qwen4b_tr55_best_probs.npz"), allow_pickle=False)
    fuser_tr4 = SingleScalarGenerativeBayesFuser().fit_prompt_cv(
        z_tr4["p_va"],
        p_va_uni,
        y_va,
        classes,
        p_va,
        gamma_grid=np.linspace(0.0, 1.0, 101),
    )
    p_va_tr4_fused = fuser_tr4.combine(z_tr4["p_va"], p_va_uni)
    p_te_tr4_fused = fuser_tr4.combine(z_tr4["p_te"], p_te_uni)

    # Transductive Prompt-Shadow Repulsion + Slack-Sinkhorn Balanced Decoding (tuned ONLY on va25 prompt-CV!)
    lame = LAMEGraphRefiner(use_sinkhorn=True, min_topic_sim=0.11).fit(
        p_va_2l_fused,
        y_va,
        classes=classes,
        prompt_ids=p_va,
        texts=va_texts,
    )
    p_va_2l_markov_rep = lame.transform(p_va_2l_fused, texts=va_texts)

    # Frozen one-shot application to te20
    p_te_2l_markov_rep = lame.transform(p_te_2l_fused, texts=te_texts)

    s_2l_base_va = score_predictions(y_va, p_va_2l, classes)
    s_2l_base_te = score_predictions(y_te, p_te_2l, classes)
    s_2l_fuse_va = score_predictions(y_va, p_va_2l_fused, classes)
    s_2l_fuse_te = score_predictions(y_te, p_te_2l_fused, classes)
    s_2l_rep_va = score_predictions(y_va, p_va_2l_markov_rep, classes)
    s_2l_rep_te = score_predictions(y_te, p_te_2l_markov_rep, classes)

    print(
        f"[Fusion] Monolithic Qwen3-4B Compact2L (0 MoE): "
        f"Val BalAcc {100*s_2l_base_va['bal_acc']:.2f}% -> +γ*Markov (γ*={fuser_pool.gamma_:.3f}) "
        f"{100*s_2l_fuse_va['bal_acc']:.2f}% (OOF {100*fuser_pool.oof_metrics_['bal_acc']:.2f}%) "
        f"-> +PromptRepulsion {100*s_2l_rep_va['bal_acc']:.2f}% | "
        f"One-Shot Test BalAcc: {100*s_2l_base_te['bal_acc']:.2f}% -> {100*s_2l_fuse_te['bal_acc']:.2f}% -> {100*s_2l_rep_te['bal_acc']:.2f}%"
    )

    # ── 5. Hard Stampede Prompts (p076, p036) & Rival Sibling Breakdown ─────
    p76_raw = _prompt_stampede_stats(y_va, p_va, p_va_2l, classes, "p076")
    p76_mk = _prompt_stampede_stats(y_va, p_va, p_va_2l_fused, classes, "p076")
    p76_rep = _prompt_stampede_stats(y_va, p_va, p_va_2l_markov_rep, classes, "p076")

    p36_raw = _prompt_stampede_stats(y_va, p_va, p_va_2l, classes, "p036")
    p36_mk = _prompt_stampede_stats(y_va, p_va, p_va_2l_fused, classes, "p036")
    p36_rep = _prompt_stampede_stats(y_va, p_va, p_va_2l_markov_rep, classes, "p036")

    sib_fable_raw = _pairwise_subset_accuracy(
        y_va, p_va_2l, classes, ["claude-fable-5"], ["glm-5.3", "glm-5.3-flash"]
    )
    sib_fable_mk = _pairwise_subset_accuracy(
        y_va, p_va_2l_fused, classes, ["claude-fable-5"], ["glm-5.3", "glm-5.3-flash"]
    )
    sib_fable_rep = _pairwise_subset_accuracy(
        y_va, p_va_2l_markov_rep, classes, ["claude-fable-5"], ["glm-5.3", "glm-5.3-flash"]
    )

    sib_gem_raw = _pairwise_subset_accuracy(
        y_va, p_va_2l, classes, ["gemini-3.7-flash"], ["gemini-3.8-flash"]
    )
    sib_gem_mk = _pairwise_subset_accuracy(
        y_va, p_va_2l_fused, classes, ["gemini-3.7-flash"], ["gemini-3.8-flash"]
    )
    sib_gem_rep = _pairwise_subset_accuracy(
        y_va, p_va_2l_markov_rep, classes, ["gemini-3.7-flash"], ["gemini-3.8-flash"]
    )

    stampede_rows = [
        {
            "label": f"Prompt p076\n(Nostalgia, {p76_raw['unique_preds']}→{p76_rep['unique_preds']} cls)",
            "hidden_only": p76_raw["acc"],
            "plus_markov": p76_mk["acc"],
            "plus_markov_repulsion": p76_rep["acc"],
        },
        {
            "label": f"Prompt p036\n(Math, {p36_raw['unique_preds']}→{p36_rep['unique_preds']} cls)",
            "hidden_only": p36_raw["acc"],
            "plus_markov": p36_mk["acc"],
            "plus_markov_repulsion": p36_rep["acc"],
        },
        {
            "label": "fable-5 vs\nglm-5.3* (18-way)",
            "hidden_only": sib_fable_raw["full18_acc"],
            "plus_markov": sib_fable_mk["full18_acc"],
            "plus_markov_repulsion": sib_fable_rep["full18_acc"],
        },
        {
            "label": "gemini-3.7 vs\n3.8-flash (18-way)",
            "hidden_only": sib_gem_raw["full18_acc"],
            "plus_markov": sib_gem_mk["full18_acc"],
            "plus_markov_repulsion": sib_gem_rep["full18_acc"],
        },
        {
            "label": "Full Unseen\nva25 (684 rows)",
            "hidden_only": s_2l_base_va["bal_acc"],
            "plus_markov": s_2l_fuse_va["bal_acc"],
            "plus_markov_repulsion": s_2l_rep_va["bal_acc"],
        },
    ]

    ablation_rows = [
        {
            "name": k_m,
            "short_label": d_m["short_label"],
            "val_bal_acc": d_m["val"]["bal_acc"],
            "val_auroc": d_m["val"]["auroc_ovr"],
            "val_lab_auroc": d_m["val"]["lab_auroc_ovr"],
            "test_bal_acc": d_m["test"]["bal_acc"],
            "test_auroc": d_m["test"]["auroc_ovr"],
        }
        for k_m, d_m in models_eval.items()
    ]

    waterfall_case = _find_rescued_waterfall_passage(
        uni.gen_ord2, va_texts, y_va, p_va, p_va_2l, p_va_2l_fused, classes
    )

    # ── 6. Render Both High-DPI Figures & Mirror to Artifact Folder ─────────
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(VOX_FINAL_DIR, exist_ok=True)

    fig1_path = os.path.join(FIG_DIR, "markov_1_transition_signatures.png")
    fig2_path = os.path.join(FIG_DIR, "markov_2_ablation_and_stampede_lift.png")

    render_figure_1(uni_full_trva.gen_ord2, fig1_path)
    render_figure_2(ablation_rows, fuser_pool, fuser_tr4, stampede_rows, waterfall_case, fig2_path)

    for src_png in (fig1_path, fig2_path):
        dst_png = os.path.join(ARTIFACT_MIRROR_DIR, os.path.basename(src_png))
        shutil.copy2(src_png, dst_png)
        print(f"[Markov] Saved & mirrored figure: {src_png} -> {dst_png}")

    # ── 7. Save Comprehensive Summary JSON ──────────────────────────────────
    summary = {
        "n_structural_states": N_STRUCTURAL_STATES,
        "state_names": list(STRUCTURAL_STATE_NAMES),
        "zero_topic_vocabulary": True,
        "zero_moe_hedging": True,
        "zero_te20_tuning": True,
        "additive_decomposition_max_err": max_decomp_err,
        "corpus_transitions": {
            "tr55_passages": len(tr_idx),
            "tr55_transitions": n_trans_tr,
            "tr55_plus_va25_passages": len(tr_idx) + len(va_idx),
            "tr55_plus_va25_transitions": n_trans_trva,
            "te20_untouched_passages": len(te_idx),
        },
        "standalone_markov_ablation": models_eval,
        "canonical_markov_17d_axes": uni.canonical_lda.axis_summary(top_features=4)[:6],
        "top_rival_transitions": {
            "claude_fable_5_vs_glm_5_3_order1": uni_full_trva.gen_ord2.top_discriminative_transitions(
                "claude-fable-5", "glm-5.3", order=1, top_k=5
            ),
            "claude_fable_5_vs_glm_5_3_order2": uni_full_trva.gen_ord2.top_discriminative_transitions(
                "claude-fable-5", "glm-5.3", order=2, top_k=4
            ),
            "gemini_3_7_vs_3_8_flash_order1": uni_full_trva.gen_ord2.top_discriminative_transitions(
                "gemini-3.7-flash", "gemini-3.8-flash", order=1, top_k=5
            ),
            "gemini_3_7_vs_3_8_flash_order2": uni_full_trva.gen_ord2.top_discriminative_transitions(
                "gemini-3.7-flash", "gemini-3.8-flash", order=2, top_k=4
            ),
        },
        "single_scalar_generative_bayes_fusion": {
            "monolithic_qwen4b_270k_compact2L": {
                "gamma_selected_prompt_cv": fuser_pool.gamma_,
                "fold_gammas": fuser_pool.fold_gammas_,
                "val_hidden_only": s_2l_base_va,
                "val_fused_prompt_oof": fuser_pool.oof_metrics_,
                "val_fused_at_mean_gamma": s_2l_fuse_va,
                "val_fused_plus_prompt_repulsion_ot": s_2l_rep_va,
                "test_hidden_only": s_2l_base_te,
                "test_fused_oneshot": s_2l_fuse_te,
                "test_fused_plus_prompt_repulsion_ot_oneshot": s_2l_rep_te,
            },
            "qwen4b_tr55_only": {
                "gamma_selected_prompt_cv": fuser_tr4.gamma_,
                "val_hidden_only": score_predictions(y_va, z_tr4["p_va"], classes),
                "val_fused_prompt_oof": fuser_tr4.oof_metrics_,
                "val_fused_at_mean_gamma": score_predictions(y_va, p_va_tr4_fused, classes),
                "test_hidden_only": score_predictions(y_te, z_tr4["p_te"], classes),
                "test_fused_oneshot": score_predictions(y_te, p_te_tr4_fused, classes),
            },
        },
        "prompt_stampede_and_sibling_rescue_va25": {
            "p076_nostalgia": {"hidden_only": p76_raw, "plus_markov": p76_mk, "plus_markov_repulsion": p76_rep},
            "p036_math": {"hidden_only": p36_raw, "plus_markov": p36_mk, "plus_markov_repulsion": p36_rep},
            "claude_fable_5_vs_glm_5_3": {
                "hidden_only": sib_fable_raw,
                "plus_markov": sib_fable_mk,
                "plus_markov_repulsion": sib_fable_rep,
            },
            "gemini_3_7_vs_3_8_flash": {
                "hidden_only": sib_gem_raw,
                "plus_markov": sib_gem_mk,
                "plus_markov_repulsion": sib_gem_rep,
            },
        },
        "waterfall_example": {
            k: v for k, v in waterfall_case.items() if k != "cumulative_llr"
        },
        "figures": [fig1_path, fig2_path],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Markov] Wrote summary JSON: {SUMMARY_JSON} (elapsed={time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
