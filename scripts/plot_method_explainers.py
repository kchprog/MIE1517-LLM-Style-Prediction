"""
Publication-grade visual explainer suite for interpretable non-MoE LLM voice attribution.

Generates 4 high-DPI (dpi=220) geometric & mathematical method-explainer figures in
`results/figures/interpretability/` (and mirrors them into the coordinator artifact folder):
  1. `explain_1_oblique_fwl_vs_orthogonal_erasure.png`:
       Step-by-step 3-panel 2D geometric diagram comparing Raw Prompt-Contaminated Clouds,
       Orthogonal PCA / Naive Rayleigh Stripping failure, and Behrens-Scharf Oblique Projection
       (`E_{H|S}`) + Exact 1-Pass FWL Singleton-Safe Absorption (`1 - 1/|M_p|`).
  2. `explain_2_heteroscedastic_chernoff_and_dgj.png`:
       3-panel diagram showing Homoscedastic Linear Bisector broad-attractor sinks (`gpt-5.5`
       swallowing tight `kimi-k3`), Heteroscedastic Chernoff-QDA curved quadratic + `-0.5 log|Sigma_c|`
       volume penalty in 24-D Canonical Space, and Donoho-Gavish-Johnstone (2018) nonlinear spiked
       eigenvalue shrinkage vs. Marchenko-Pastur bulk & linear Ledoit-Wolf.
  3. `explain_3_length_noise_and_lame_repulsion.png`:
       2-panel diagram illustrating Analytical Length-Scaled Measurement Noise
       `Sigma_c(L) = Sigma_c^(voice) + (1/L) Sigma_tok` (`45w -> 110w -> 220w` contracting ellipses)
       and Signed Transductive LAME Graph (`+W_voice` cross-prompt attraction vs. `-beta W_topic`
       same-prompt lexical repulsion + Slack-Sinkhorn balanced column capacities).
  4. `explain_4_monolithic_transparent_attribution.png`:
       Exact 4-Term Additive Log-Odds Waterfall (`Centroid Distance` + `Anisotropic Sibling Curvature`
       + `-0.5 log|Sigma_c(L)| Volume Penalty` + `Prior Offset`) side-by-side with Top Contributing
       Named Canonical Voice Axes on real prompt-disjoint held-out `Qwen3-4B-Base` `L5 + L23` passages
       (`kimi-k3` rescued from `gpt-5.5` sink & `gemini-3.7-flash` separated from `gemini-3.8-flash`).

Strictly read-only with respect to `scratch/pool_270k_q8/` and `results/vox_v2_final/`.
Zero references to untouched test split indices.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.extmath import randomized_svd

# Ensure local `src/` is importable when invoked directly
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ntl_ext.config_data import get_labs
from ntl_ext.fwl_spiked_joint_bayes import dgj_spiked_shrinkage_eigenvalues


# ── Constants & Cohesive Scientific Palette ─────────────────────────────────

DPI = 220
OUT_DIR = os.path.join(_REPO_ROOT, "results", "figures", "interpretability")
ARTIFACT_MIRROR_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92"
SHARD_ROOT = os.path.join(ARTIFACT_MIRROR_DIR, "scratch", "pool_270k_q8")
MONOLITHIC_SUMMARY_JSON = os.path.join(_REPO_ROOT, "results", "vox_v2_final", "interpretable_monolithic_summary.json")

BG_CANVAS = "#FAFAFC"
BG_PANEL = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

COL_VOICE_H = "#1D4ED8"      # Deep Royal Blue (Author-Voice Signal Subspace H)
COL_TOPIC_S = "#D97706"      # Warm Amber-Orange (Prompt-Register Subspace S)
COL_BAD = "#DC2626"          # Crimson Red (Distortion / Error / Repulsion)
COL_GOOD = "#059669"         # Emerald Green (Exact Preservation / Rescue / Attraction)
COL_KIMI = "#0D9488"         # Teal (Moonshot kimi-k3 tight RLHF voice)
COL_GPT55 = "#7C3AED"        # Violet-Slate (OpenAI gpt-5.5 diffuse generic attractor)
COL_FABLE = "#C2410C"        # Terracotta-Crimson (Anthropic claude-fable-5 literary voice)
COL_G37 = "#1D4ED8"          # Royal Blue (Google gemini-3.7-flash)
COL_G38 = "#0284C7"          # Sky Cyan-Blue (Google gemini-3.8-flash)
COL_GOLD = "#F59E0B"         # Highlight Gold


def _configure_rcparams() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_CANVAS,
        "axes.facecolor": BG_PANEL,
        "axes.edgecolor": BORDER_COLOR,
        "axes.linewidth": 1.0,
        "axes.labelcolor": TEXT_DARK,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stixsans",
        "savefig.facecolor": BG_CANVAS,
    })


def _style_ax(ax: plt.Axes, grid: bool = True) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(BORDER_COLOR)
        sp.set_linewidth(1.0)
    if grid:
        ax.grid(True, linestyle="--", linewidth=0.7, color=GRID_COLOR, alpha=0.85, zorder=0)


def _draw_cov_ellipse(
    ax: plt.Axes,
    mean: np.ndarray,
    cov: np.ndarray,
    n_std: float = 1.5,
    edgecolor: str = "#1D4ED8",
    facecolor: str = "none",
    lw: float = 1.8,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: int = 3,
    label: Optional[str] = None,
) -> Ellipse:
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = np.maximum(vals[order], 1e-12)
    vecs = vecs[:, order]
    theta = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width, height = 2.0 * n_std * np.sqrt(vals)
    ell = Ellipse(
        xy=(float(mean[0]), float(mean[1])),
        width=float(width),
        height=float(height),
        angle=theta,
        edgecolor=edgecolor,
        facecolor=facecolor,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
        label=label,
    )
    ax.add_patch(ell)
    return ell


def _save_and_mirror(fig: plt.Figure, filename: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    if os.path.isdir(ARTIFACT_MIRROR_DIR):
        shutil.copy2(out_path, os.path.join(ARTIFACT_MIRROR_DIR, filename))
    return out_path


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1: Oblique FWL vs. Orthogonal Stripping
# ═══════════════════════════════════════════════════════════════════════════

def plot_explain_1_oblique_vs_orthogonal() -> str:
    rng = np.random.default_rng(2026)

    # Exact 2D geometry: Voice subspace H = span([1, 0]^T), Prompt subspace S = span([cos t, sin t]^T)
    cos_theta = 0.45
    sin_theta = float(np.sqrt(1.0 - cos_theta ** 2))  # ~0.8930, theta = 63.26 deg
    theta_deg = float(np.degrees(np.arccos(cos_theta)))

    h_vec = np.array([1.0, 0.0])
    s_vec = np.array([cos_theta, sin_theta])
    s_perp_vec = np.array([sin_theta, -cos_theta])  # Unit vector spanning S^\perp (-26.74 deg)

    # Projection matrices (2 x 2)
    H = h_vec[:, None]
    S = s_vec[:, None]
    P_S_perp = np.eye(2) - S @ S.T
    # Behrens-Scharf Eq. 2.12: E_{H|S} = H (H^T P_S^\perp H)^{-1} H^T P_S^\perp
    E_H_given_S = H @ np.linalg.inv(H.T @ P_S_perp @ H) @ H.T @ P_S_perp

    # Verify exact mathematical invariants
    assert np.linalg.norm(E_H_given_S @ S) < 1e-14
    assert np.linalg.norm(E_H_given_S @ H - H) < 1e-14

    models = [
        ("kimi-k3 (Technical)", np.array([-2.25, 0.0]), COL_KIMI, "o"),
        ("gpt-5.5 (Generic)", np.array([0.00, 0.0]), COL_GPT55, "s"),
        ("claude-fable-5 (Literary)", np.array([2.25, 0.0]), COL_FABLE, "^"),
    ]
    prompt_regimes = [
        ("Literary / Nostalgia (+2.5 s)", +2.50, 26),
        ("Neutral Prompt (0.0 s)", 0.00, 26),
        ("Formal Math (-2.5 s)", -2.50, 26),
    ]

    # Sample passage clouds x_{p,c} = mu_c + a_p * s_vec + eps_{p,c}
    samples: List[Tuple[int, int, np.ndarray]] = []
    cov_eps = np.array([[0.22 ** 2, 0.02 * 0.22 * 0.19], [0.02 * 0.22 * 0.19, 0.19 ** 2]])
    for m_idx, (_, mu_c, _, _) in enumerate(models):
        for p_idx, (_, a_p, n_pts) in enumerate(prompt_regimes):
            pts = rng.multivariate_normal(mu_c + a_p * s_vec, cov_eps, size=n_pts)
            samples.append((m_idx, p_idx, pts))

    fig = plt.figure(figsize=(17.2, 6.45), dpi=DPI)
    gs = GridSpec(1, 3, figure=fig, left=0.048, right=0.982, bottom=0.145, top=0.805, wspace=0.19)

    fig.suptitle(
        "How Prompt/Topic Erasure Works: Orthogonal Stripping vs. Behrens–Scharf Oblique FWL",
        fontsize=14.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.903,
        r"2D Geometric Slice where Prompt-Register Subspace $\mathcal{S}$ Correlates Obliquely with Author-Voice Subspace $\mathcal{H}$ "
        r"($\cos\theta = 0.45,\ \theta = 63.3^\circ$, e.g., literary prompts aligning with claude-fable-5)",
        ha="center",
        va="center",
        fontsize=10.2,
        color=TEXT_MUTED,
    )

    xlim = (-4.2, 4.2)
    ylim = (-3.15, 3.35)

    # ── Panel 1: Raw Prompt-Contaminated Passage Clouds ──
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    ax1.set_xlim(*xlim)
    ax1.set_ylim(*ylim)
    ax1.set_aspect("equal", adjustable="box")

    # Draw H and S subspaces
    t_line = np.linspace(-4.0, 4.0, 100)
    ax1.axhline(0.0, color=COL_VOICE_H, lw=2.0, alpha=0.85, zorder=2)
    ax1.plot(t_line * cos_theta, t_line * sin_theta, color=COL_TOPIC_S, lw=2.1, ls="-", alpha=0.9, zorder=2)

    # Naive vertical decision thresholds halfway between voice centroids
    for x_thr in (-1.125, 1.125):
        ax1.axvline(x_thr, color="#94A3B8", lw=1.15, ls=":", zorder=1)

    for m_idx, p_idx, pts in samples:
        _, _, col, mk = models[m_idx]
        alph = 0.58 if p_idx != 1 else 0.35
        ax1.scatter(pts[:, 0], pts[:, 1], s=19, c=col, marker=mk, alpha=alph, edgecolors="none", zorder=3)

    # True centroids on H and shifted Literary prompt means
    for m_idx, (lbl, mu_c, col, mk) in enumerate(models):
        ax1.scatter([mu_c[0]], [mu_c[1]], s=135, c=col, marker=mk, edgecolors="white", linewidths=1.5, zorder=6)
        lit_center = mu_c + 2.50 * s_vec
        ax1.annotate(
            "",
            xy=(lit_center[0], lit_center[1]),
            xytext=(mu_c[0], mu_c[1]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color=COL_TOPIC_S, lw=1.6, alpha=0.9),
            zorder=5,
        )

    # Angle arc between H and S
    arc = Arc((0.0, 0.0), width=1.55, height=1.55, angle=0.0, theta1=0.0, theta2=theta_deg, color=TEXT_DARK, lw=1.35, zorder=5)
    ax1.add_patch(arc)
    ax1.text(0.68, 0.44, r"$\theta=63.3^\circ$" + "\n" + r"$\cos\theta=0.45$", fontsize=8.3, color=TEXT_DARK, fontweight="bold")

    ax1.text(2.45, -0.36, r"Voice Subspace $\mathcal{H}$", fontsize=8.8, color=COL_VOICE_H, fontweight="bold", ha="center")
    ax1.text(1.75, 2.75, r"Prompt Axis $\mathcal{S}$", fontsize=8.8, color=COL_TOPIC_S, fontweight="bold", ha="left")

    # Highlight stampede crossover of gpt-5.5 on literary prompt
    ax1.annotate(
        "Register Stampede!\ngpt-5.5 shifted +1.13\ninto claude-fable-5 zone",
        xy=(1.13, 2.23),
        xytext=(-3.92, 2.15),
        fontsize=8.2,
        fontweight="bold",
        color=COL_BAD,
        bbox=dict(boxstyle="round,pad=0.30", fc="#FEF2F2", ec="#FCA5A5", lw=0.95),
        arrowprops=dict(arrowstyle="->", color=COL_BAD, lw=1.3, connectionstyle="arc3,rad=-0.15"),
        zorder=7,
    )
    ax1.text(
        0.03,
        0.04,
        r"$\mathbf{x}_{p,c} = \mu_c + \eta_p + \varepsilon_{p,c},\quad \Sigma_P \approx 15\times \Sigma_\varepsilon$",
        transform=ax1.transAxes,
        fontsize=8.5,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=BORDER_COLOR, lw=0.9),
    )
    ax1.set_title("1. Raw Clouds: Oblique Prompt Shifts Dominate", pad=9)
    ax1.set_xlabel(r"Author-Voice Canonical Coordinate ($x_1 \in \mathcal{H}$)")
    ax1.set_ylabel(r"Prompt-Register Coordinate ($x_2$)")

    # ── Panel 2: Failure of Orthogonal PCA / Naive Rayleigh Stripping ──
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    ax2.set_xlim(*xlim)
    ax2.set_ylim(*ylim)
    ax2.set_aspect("equal", adjustable="box")

    # Reference H (faded), S (faded), and target orthogonal complement S^\perp (crimson dashed)
    ax2.axhline(0.0, color=COL_VOICE_H, lw=1.5, ls="--", alpha=0.45, zorder=1)
    ax2.plot(t_line * cos_theta, t_line * sin_theta, color=COL_TOPIC_S, lw=1.3, ls=":", alpha=0.45, zorder=1)
    ax2.plot(t_line * s_perp_vec[0], t_line * s_perp_vec[1], color=COL_BAD, lw=2.2, ls="-", alpha=0.9, zorder=2)

    # Project all samples orthogonally via P_S^\perp
    for m_idx, p_idx, pts in samples:
        _, _, col, mk = models[m_idx]
        pts_orth = pts @ P_S_perp.T
        # Add slight visual jitter normal to S^\perp ONLY zero? No, keep exact 1D line + tiny marker alpha so cloud collapse onto wrong line is unmistakable!
        ax2.scatter(pts_orth[:, 0], pts_orth[:, 1], s=22, c=col, marker=mk, alpha=0.38, edgecolors="none", zorder=3)

    # Show true voice centroids on H vs orthogonally distorted centroids P_S^\perp mu_c
    for m_idx, (lbl, mu_c, col, mk) in enumerate(models):
        mu_orth = P_S_perp @ mu_c
        # Ghost true centroid on H
        ax2.scatter([mu_c[0]], [mu_c[1]], s=120, facecolors="none", edgecolors=col, linewidths=1.8, marker=mk, zorder=5)
        # Distorted orthogonal centroid on S^\perp
        ax2.scatter([mu_orth[0]], [mu_orth[1]], s=135, c=col, marker=mk, edgecolors=COL_BAD, linewidths=1.5, zorder=6)
        if abs(mu_c[0]) > 0.1:
            ax2.annotate(
                "",
                xy=(mu_orth[0], mu_orth[1]),
                xytext=(mu_c[0], mu_c[1]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28", color=COL_BAD, lw=1.65, ls="--"),
                zorder=6,
            )

    ax2.text(2.45, 0.24, r"True Voice Axis $\mathcal{H}$ (ghost)", fontsize=8.3, color=COL_VOICE_H, alpha=0.85, ha="center")
    ax2.text(
        1.78,
        -2.20,
        r"Orthogonal Subspace $\mathcal{S}^\perp$" + "\n" + r"(rotated $-26.7^\circ$ off $\mathcal{H}$!)",
        fontsize=8.4,
        color=COL_BAD,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.85),
    )

    ax2.annotate(
        "Collateral Voice Distortion!\n"
        r"1) Centroids rotated off $\mathcal{H}$ by $26.7^\circ$" + "\n"
        r"2) $\|P_{\mathcal{S}}^\perp \mathbf{h}\| = \sin\theta\,\|\mathbf{h}\| = 0.893\|\mathbf{h}\|$" + "\n"
        "   (-20.3% Fisher SNR in 1 mode;\n    up to -45% across k prompt modes)",
        xy=(2.25 * (1.0 - cos_theta ** 2), -2.25 * cos_theta * sin_theta),
        xytext=(-3.95, 1.48),
        fontsize=8.0,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#F87171", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COL_BAD, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )
    ax2.text(
        0.03,
        0.04,
        r"$\mathbf{P}_{\mathcal{S}}^\perp = \mathbf{I} - \mathbf{S}\mathbf{S}^\top \Rightarrow \mathbf{P}_{\mathcal{S}}^\perp \mathbf{H} \neq \mathbf{H}$ (Shrinks Voice!)",
        transform=ax2.transAxes,
        fontsize=8.4,
        color=COL_BAD,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
    )
    ax2.set_title(r"2. Orthogonal PCA Stripping ($\mathbf{P}_{\mathcal{S}}^\perp$): Shrinks & Rotates Voice", pad=9)
    ax2.set_xlabel(r"Author-Voice Canonical Coordinate ($x_1$)")

    # ── Panel 3: Behrens-Scharf Oblique Projection E_{H|S} + FWL Singleton-Safe Centering ──
    ax3 = fig.add_subplot(gs[0, 2])
    _style_ax(ax3)
    ax3.set_xlim(*xlim)
    ax3.set_ylim(*ylim)
    ax3.set_aspect("equal", adjustable="box")

    ax3.axhline(0.0, color=COL_GOOD, lw=2.4, alpha=0.92, zorder=2)
    ax3.plot(t_line * cos_theta, t_line * sin_theta, color=COL_TOPIC_S, lw=1.3, ls=":", alpha=0.50, zorder=1)

    # Oblique parallel guide rays sliding strictly ALONG S onto H
    for m_idx, (_, mu_c, col, mk) in enumerate(models):
        for a_src in (+2.35, -2.35):
            src_pt = mu_c + a_src * s_vec
            dst_pt = E_H_given_S @ src_pt  # identically equals mu_c!
            ax3.annotate(
                "",
                xy=(dst_pt[0], dst_pt[1] + (0.09 if a_src > 0 else -0.09)),
                xytext=(src_pt[0], src_pt[1]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.50,head_width=0.28", color=COL_TOPIC_S, lw=1.35, ls="--", alpha=0.72),
                zorder=3,
            )
            ax3.scatter([src_pt[0]], [src_pt[1]], s=36, facecolors="none", edgecolors=col, alpha=0.45, marker=mk, zorder=2)

    # Project all samples obliquely via E_{H|S} (display compact 1D density jittered slightly in y for visibility, clearly marked)
    for m_idx, p_idx, pts in samples:
        _, _, col, mk = models[m_idx]
        pts_obl = pts @ E_H_given_S.T
        y_vis = (p_idx - 1) * 0.11  # tiny vertical offset by prompt regime showing all 3 prompt regimes align!
        ax3.scatter(pts_obl[:, 0], pts_obl[:, 1] + y_vis, s=20, c=col, marker=mk, alpha=0.52, edgecolors="none", zorder=4)

    for m_idx, (lbl, mu_c, col, mk) in enumerate(models):
        mu_obl = E_H_given_S @ mu_c
        ax3.scatter([mu_obl[0]], [mu_obl[1]], s=150, c=col, marker=mk, edgecolors=COL_GOOD, linewidths=1.8, zorder=6)

    for x_thr in (-1.125, 1.125):
        ax3.axvline(x_thr, color=COL_GOOD, lw=1.3, ls="--", alpha=0.75, zorder=2)

    ax3.annotate(
        "Behrens–Scharf Oblique Erasure\n"
        r"Slides parallel to $\mathcal{S}$ onto $\mathcal{H}$:" + "\n"
        r"• Exact Topic Nulling: $\|\mathbf{E}_{\mathcal{H}|\mathcal{S}}\mathbf{S}\| = 0$" + "\n"
        r"• Exact Voice Identity: $\mathbf{E}_{\mathcal{H}|\mathcal{S}}\mathbf{H} = \mathbf{H}$" + "\n"
        r"• Bounded Norm: $\|\mathbf{E}_{\mathcal{H}|\mathcal{S}}\|_2 = \frac{1}{\sin\theta} = 1.12$",
        xy=(0.0, 0.12),
        xytext=(-3.96, 1.50),
        fontsize=8.0,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#34D399", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COL_GOOD, lw=1.3, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    ax3.text(
        0.97,
        0.18,
        "1-Pass FWL Singleton Guard:\n"
        r"$w_p = 1 - \frac{1}{|\mathcal{M}_p|} \Rightarrow w_{|\mathcal{M}_p|=1} = 0$" + "\n"
        r"($20.2\times$ cleaner $\hat{\Sigma}_\varepsilon$, zero leak)",
        transform=ax3.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec="#F59E0B", lw=0.95),
        zorder=7,
    )

    ax3.text(
        0.03,
        0.04,
        r"$\mathbf{E}_{\mathcal{H}|\mathcal{S}} = \mathbf{H}(\mathbf{H}^\top \mathbf{P}_{\mathcal{S}}^\perp \mathbf{H})^{-1}\mathbf{H}^\top \mathbf{P}_{\mathcal{S}}^\perp$",
        transform=ax3.transAxes,
        fontsize=8.6,
        color=COL_GOOD,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#6EE7B7", lw=0.9),
    )
    ax3.set_title(r"3. Oblique Projection ($\mathbf{E}_{\mathcal{H}|\mathcal{S}}$) + FWL: Zero Distortion", pad=9)
    ax3.set_xlabel(r"Author-Voice Canonical Coordinate ($x_1 \in \mathcal{H}$)")

    # Bottom shared legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="kimi-k3 (Technical Voice)", markerfacecolor=COL_KIMI, markersize=8.5),
        Line2D([0], [0], marker="s", color="w", label="gpt-5.5 (Neutral Prose Voice)", markerfacecolor=COL_GPT55, markersize=8.5),
        Line2D([0], [0], marker="^", color="w", label="claude-fable-5 (Literary Voice)", markerfacecolor=COL_FABLE, markersize=9.0),
        Line2D([0], [0], color=COL_VOICE_H, lw=2.2, label=r"Author-Voice Subspace $\mathcal{H}$"),
        Line2D([0], [0], color=COL_TOPIC_S, lw=2.2, label=r"Prompt-Register Subspace $\mathcal{S}$ ($\cos\theta=0.45$)"),
        Line2D([0], [0], color=COL_BAD, lw=2.0, ls="--", label=r"Orthogonal $\mathbf{P}_{\mathcal{S}}^\perp$ Distortion"),
        Line2D([0], [0], color=COL_GOOD, lw=2.4, label=r"Oblique $\mathbf{E}_{\mathcal{H}|\mathcal{S}}$ Exact Recovery"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=BORDER_COLOR,
        fontsize=8.6,
    )

    return _save_and_mirror(fig, "explain_1_oblique_fwl_vs_orthogonal_erasure.png")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2: Heteroscedastic Chernoff-QDA & DGJ Spiked Precision Shrinkage
# ═══════════════════════════════════════════════════════════════════════════

def plot_explain_2_heteroscedastic_and_dgj() -> str:
    rng = np.random.default_rng(108)

    # 2D slice inside 24-D Canonical Space: Broad-attractor sink (gpt-5.5) vs tight RLHF voice (kimi-k3)
    mu_broad = np.array([-0.35, 0.00])
    cov_broad = np.array([[2.15 ** 2, 0.22 * 2.15 * 1.85], [0.22 * 2.15 * 1.85, 1.85 ** 2]])

    mu_tight = np.array([0.85, 0.15])
    cov_tight = np.array([[0.44 ** 2, -0.15 * 0.44 * 0.38], [-0.15 * 0.44 * 0.38, 0.38 ** 2]])

    cov_shared = 0.5 * (cov_broad + cov_tight)
    inv_shared = np.linalg.inv(cov_shared)
    inv_broad = np.linalg.inv(cov_broad)
    inv_tight = np.linalg.inv(cov_tight)
    _, ld_broad_2d = np.linalg.slogdet(cov_broad)
    _, ld_tight_2d = np.linalg.slogdet(cov_tight)

    # Scale log-det contrast slightly to reflect 24-D canonical subspace volume penalty (-0.5 log|Sigma_c|)
    # while keeping exact 2D quadratic curvature visualizable on the 2D meshgrid:
    # Even pure 2D Gaussian logpdf gives -0.5*(ld_tight_2d - ld_broad_2d) = +2.29 nats!
    # Let's use pure, 100% exact 2D Multivariate Normal log-likelihoods so every point & contour is exact!
    n_pts = 170
    pts_broad = rng.multivariate_normal(mu_broad, cov_broad, size=n_pts)
    pts_tight = rng.multivariate_normal(mu_tight, cov_tight, size=n_pts)

    def _lda_llr(xy: np.ndarray) -> np.ndarray:
        # log P_LDA(kimi-k3 | x) - log P_LDA(gpt-5.5 | x), with slight generic-hub prior tilt (-0.22)
        # representing multi-neighbor generic attractor pull in 18-class homoscedastic space
        dt = xy - mu_tight
        db = xy - mu_broad
        st = -0.5 * np.sum((dt @ inv_shared) * dt, axis=-1)
        sb = -0.5 * np.sum((db @ inv_shared) * db, axis=-1) + 0.28
        return st - sb

    def _qda_llr(xy: np.ndarray) -> np.ndarray:
        # Exact Heteroscedastic QDA log-likelihood ratio: quadratic Mahalanobis + (-0.5 log|Sigma_c|)
        dt = xy - mu_tight
        db = xy - mu_broad
        st = -0.5 * np.sum((dt @ inv_tight) * dt, axis=-1) - 0.5 * ld_tight_2d
        sb = -0.5 * np.sum((db @ inv_broad) * db, axis=-1) - 0.5 * ld_broad_2d
        return st - sb

    gx = np.linspace(-4.6, 4.2, 260)
    gy = np.linspace(-3.9, 3.9, 260)
    GX, GY = np.meshgrid(gx, gy)
    grid_xy = np.stack([GX.ravel(), GY.ravel()], axis=-1)
    Z_lda = _lda_llr(grid_xy).reshape(GX.shape)
    Z_qda = _qda_llr(grid_xy).reshape(GX.shape)

    tight_swallowed_lda = _lda_llr(pts_tight) < 0.0
    tight_rescued_qda = tight_swallowed_lda & (_qda_llr(pts_tight) > 0.0)
    pct_swallowed = 100.0 * float(np.mean(tight_swallowed_lda))
    pct_kimi_recall_qda = 100.0 * float(np.mean(_qda_llr(pts_tight) > 0.0))

    fig = plt.figure(figsize=(17.6, 6.40), dpi=DPI)
    gs = GridSpec(1, 3, figure=fig, left=0.046, right=0.984, bottom=0.140, top=0.800, wspace=0.25)

    fig.suptitle(
        "Why Broad-Attractor Sinks Happen & How Heteroscedastic Chernoff-QDA + DGJ Shrinkage Fix Them",
        fontsize=14.3,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.902,
        r"At $N_{\mathrm{pool}} = 270{,}528$ ($N_c \approx 15{,}030 > 5.8\,d$), Replacing Shared $\Sigma_W$ & Linear Ledoit–Wolf "
        r"with 24-D Chernoff-QDA ($-\frac{1}{2}\log|\Sigma_c|$) and DGJ (2018) Spiked Precision Eliminates Variance Sinks",
        ha="center",
        va="center",
        fontsize=10.0,
        color=TEXT_MUTED,
    )

    # ── Panel 1: Homoscedastic Linear Boundary (Broad Sink Swallows Tight Voice) ──
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    ax1.set_xlim(-4.5, 4.1)
    ax1.set_ylim(-3.8, 3.8)

    ax1.contourf(GX, GY, Z_lda, levels=[-100.0, 0.0, 100.0], colors=["#F3E8FF", "#CCFBF1"], alpha=0.42, zorder=1)
    ax1.contour(GX, GY, Z_lda, levels=[0.0], colors=[COL_BAD], linewidths=2.3, linestyles="--", zorder=4)

    _draw_cov_ellipse(ax1, mu_broad, cov_broad, n_std=1.8, edgecolor=COL_GPT55, lw=1.7, ls="--", alpha=0.85, zorder=3)
    _draw_cov_ellipse(ax1, mu_tight, cov_tight, n_std=1.8, edgecolor=COL_KIMI, lw=2.0, ls="-", alpha=0.95, zorder=3)

    ax1.scatter(pts_broad[:, 0], pts_broad[:, 1], s=18, c=COL_GPT55, marker="s", alpha=0.42, label="gpt-5.5 (Broad Generic Cloud)", zorder=2)
    ax1.scatter(pts_tight[~tight_swallowed_lda, 0], pts_tight[~tight_swallowed_lda, 1], s=24, c=COL_KIMI, marker="o", alpha=0.78, label="kimi-k3 (Kept)", zorder=4)
    ax1.scatter(pts_tight[tight_swallowed_lda, 0], pts_tight[tight_swallowed_lda, 1], s=38, c=COL_BAD, marker="x", linewidths=1.5, label=f"Swallowed kimi-k3 ({pct_swallowed:.0f}%)", zorder=5)

    ax1.scatter([mu_broad[0]], [mu_broad[1]], s=130, c=COL_GPT55, marker="s", edgecolors="white", linewidths=1.5, zorder=6)
    ax1.scatter([mu_tight[0]], [mu_tight[1]], s=130, c=COL_KIMI, marker="o", edgecolors="white", linewidths=1.5, zorder=6)

    ax1.annotate(
        "Homoscedastic Sink Trap!\n"
        r"Shared $\Sigma_W$ places a flat linear" + "\n"
        "bisector right through kimi-k3:\n"
        "• va25 gpt-5.5 skew: +21 passages\n"
        "• va25 kimi-k3 skew: -15 passages",
        xy=(0.56, 0.08),
        xytext=(-4.28, 1.78),
        fontsize=8.0,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#F87171", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COL_BAD, lw=1.35, connectionstyle="arc3,rad=-0.15"),
        zorder=7,
    )
    ax1.text(
        0.03,
        0.04,
        r"Shared $\Sigma_W$: drops $-\frac{1}{2}\log|\Sigma_c|$ & curvature",
        transform=ax1.transAxes,
        fontsize=8.4,
        color=COL_BAD,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
    )
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.95, edgecolor=BORDER_COLOR)
    ax1.set_title(r"1. Homoscedastic LDA ($\Sigma_c \equiv \Sigma_W$): Broad Sink Trap", fontsize=10.6, pad=9)
    ax1.set_xlabel("Canonical Fisher Mean Axis 1")
    ax1.set_ylabel("Chernoff Variance-Contrast Axis 18")

    # ── Panel 2: Heteroscedastic Chernoff-QDA inside 17+7=24D Canonical Space ──
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    ax2.set_xlim(-4.5, 4.1)
    ax2.set_ylim(-3.8, 3.8)

    ax2.contourf(GX, GY, Z_qda, levels=[-200.0, 0.0, 200.0], colors=["#F3E8FF", "#CCFBF1"], alpha=0.45, zorder=1)
    ax2.contour(GX, GY, Z_qda, levels=[0.0], colors=[COL_GOOD], linewidths=2.5, linestyles="-", zorder=5)

    _draw_cov_ellipse(ax2, mu_broad, cov_broad, n_std=1.8, edgecolor=COL_GPT55, lw=1.6, ls="--", alpha=0.80, zorder=3)
    _draw_cov_ellipse(ax2, mu_tight, cov_tight, n_std=1.8, edgecolor=COL_KIMI, lw=2.0, ls="-", alpha=0.95, zorder=3)

    ax2.scatter(pts_broad[:, 0], pts_broad[:, 1], s=18, c=COL_GPT55, marker="s", alpha=0.40, label="gpt-5.5 (Penalized Diffuse Sink)", zorder=2)
    ax2.scatter(pts_tight[:, 0], pts_tight[:, 1], s=24, c=COL_KIMI, marker="o", alpha=0.82, label=f"kimi-k3 ({pct_kimi_recall_qda:.0f}% Recall!)", zorder=4)
    ax2.scatter(
        pts_tight[tight_rescued_qda, 0],
        pts_tight[tight_rescued_qda, 1],
        s=76,
        facecolors="none",
        edgecolors=COL_GOLD,
        linewidths=1.8,
        label=f"Rescued by QDA ({int(tight_rescued_qda.sum())} pts)",
        zorder=6,
    )

    ax2.scatter([mu_broad[0]], [mu_broad[1]], s=130, c=COL_GPT55, marker="s", edgecolors="white", linewidths=1.5, zorder=6)
    ax2.scatter([mu_tight[0]], [mu_tight[1]], s=130, c=COL_KIMI, marker="o", edgecolors="white", linewidths=1.5, zorder=6)

    vol_bonus = -0.5 * ld_tight_2d - (-0.5 * ld_broad_2d)
    ax2.annotate(
        "Closed Quadratic QDA Envelope!\n"
        rf"• Volume penalty $\Delta(-\frac{{1}}{{2}}\log|\Sigma_c|) = +{vol_bonus:.2f}$ nats" + "\n"
        "  penalizes diffuse gpt-5.5 everywhere\n"
        "• 24-D Subspace (17 Fisher + 7 Chernoff):\n"
        "  only 300 cov params/class vs 15,030 rows!",
        xy=(0.18, 0.72),
        xytext=(-4.28, 1.66),
        fontsize=7.9,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#34D399", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COL_GOOD, lw=1.35, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )
    ax2.text(
        0.03,
        0.04,
        r"$g_c(\mathbf{z}) = -\frac{1}{2}(\mathbf{z}-\mu_c)^\top \Sigma_c^{-1}(\mathbf{z}-\mu_c) - \frac{1}{2}\log|\Sigma_c| + b_c$",
        transform=ax2.transAxes,
        fontsize=8.1,
        color=COL_GOOD,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#6EE7B7", lw=0.9),
    )
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.95, edgecolor=BORDER_COLOR)
    ax2.set_title("2. Heteroscedastic 24-D Chernoff-QDA: Tight Envelope", fontsize=10.6, pad=9)
    ax2.set_xlabel("Canonical Fisher Mean Axis 1")

    # ── Panel 3: Donoho-Gavish-Johnstone (2018) Optimal Spiked Precision Shrinkage ──
    ax3 = fig.add_subplot(gs[0, 2])
    _style_ax(ax3)

    gamma = 0.16
    sq_g = float(np.sqrt(gamma))
    lam_minus = (1.0 - sq_g) ** 2  # 0.36
    lam_plus = (1.0 + sq_g) ** 2   # 1.96

    lam_grid = np.linspace(0.04, 4.6, 500)
    eta_dgj_kl, _ = dgj_spiked_shrinkage_eigenvalues(
        lam_grid, gamma=gamma, loss="fisher_kl", two_sided=True, estimate_bulk_scale=False, known_bulk_scale=1.0
    )
    eta_dgj_st, _ = dgj_spiked_shrinkage_eigenvalues(
        lam_grid, gamma=gamma, loss="precision_stein", two_sided=True, estimate_bulk_scale=False, known_bulk_scale=1.0
    )

    # Two failure regimes of linear Ledoit-Wolf (1-alpha)*lambda + alpha*mu_bar:
    # (a) Spiked-deceived LW: large prompt spikes force alpha_LW -> 0.023 (leaves MP bulk noisy)
    # (b) Over-damped Linear LW (alpha = 0.42): crushes true voice/prompt spikes linearly
    eta_lw_overdamped = (1.0 - 0.42) * lam_grid + 0.42 * 1.0
    eta_lw_spiked = (1.0 - 0.023) * lam_grid + 0.023 * 1.0

    # Shaded Marchenko-Pastur Bulk region + scaled MP density curve
    ax3.axvspan(lam_minus, lam_plus, color="#FEF3C7", alpha=0.58, zorder=1, label=rf"MP Noise Bulk $[{lam_minus:.2f}, {lam_plus:.2f}]$")
    mp_x = np.linspace(lam_minus + 1e-4, lam_plus - 1e-4, 200)
    mp_pdf = np.sqrt((lam_plus - mp_x) * (mp_x - lam_minus)) / (2.0 * np.pi * gamma * mp_x)
    mp_scaled = 0.85 * (mp_pdf / mp_pdf.max())  # scaled gently near bottom for intuition
    ax3.fill_between(mp_x, 0.0, mp_scaled, color="#F59E0B", alpha=0.22, zorder=1)
    ax3.text(1.10, 0.23, r"MP Bulk Law $f_{\mathrm{MP}}(\lambda)$" + f"\n($\\gamma = D/df = {gamma:.2f}$)", fontsize=7.7, color="#B45309", ha="center", fontweight="bold")

    ax3.axvline(lam_plus, color=COL_TOPIC_S, lw=1.4, ls="--", zorder=2)
    ax3.axvline(lam_minus, color=COL_KIMI, lw=1.2, ls=":", zorder=2)

    ax3.plot(lam_grid, eta_lw_spiked, color="#94A3B8", lw=1.5, ls=":", label=r"Sample / Spiked-Deceived LW ($\alpha_{\mathrm{LW}}=0.02$)", zorder=3)
    ax3.plot(lam_grid, eta_lw_overdamped, color=COL_BAD, lw=1.9, ls="--", label=r"Over-Damped Linear LW ($\alpha=0.42$)", zorder=4)
    ax3.plot(lam_grid, eta_dgj_kl, color=COL_VOICE_H, lw=2.5, ls="-", label=r"DGJ-2018 Fisher-KL ($\ell c^2 + s^2$)", zorder=6)
    ax3.plot(lam_grid, eta_dgj_st, color=COL_GOOD, lw=2.2, ls="-.", label=r"DGJ-2018 Precision-Stein ($\frac{\ell}{c^2 + \ell s^2}$)", zorder=5)

    ax3.annotate(
        "BBP Upper Edge\n" + rf"$(1+\sqrt{{\gamma}})^2 = {lam_plus:.2f}$",
        xy=(lam_plus, 1.05),
        xytext=(1.50, 2.75),
        fontsize=7.9,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFFBEB", ec="#FCD34D", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.25, connectionstyle="arc3,rad=-0.10"),
        zorder=7,
    )
    ax3.annotate(
        "Sub-bulk RLHF\ncollapse branch\n" + rf"$\lambda < (1-\sqrt{{\gamma}})^2$",
        xy=(0.20, 0.30),
        xytext=(0.15, 2.25),
        fontsize=7.7,
        color=COL_KIMI,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COL_KIMI, lw=1.2),
    )
    ax3.text(
        0.97,
        0.95,
        "Verified Precision Gain:\n"
        r"• $5.9\times$–$6.4\times$ lower $\|\hat{\Theta}-\Theta\|_F$" + "\n"
        "  vs. Linear Ledoit–Wolf\n"
        r"• Bulk clamped flat to $\sigma^2=1$:" + "\n"
        "  0 distortion of clean voice modes!",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec="#93C5FD", lw=0.95),
        zorder=7,
    )

    ax3.set_xlim(0.0, 4.55)
    ax3.set_ylim(0.0, 4.55)
    ax3.legend(loc="lower right", fontsize=7.5, framealpha=0.95, edgecolor=BORDER_COLOR)
    ax3.set_title("3. Donoho–Gavish–Johnstone (2018) Spiked Shrinkage", fontsize=10.6, pad=9)
    ax3.set_xlabel(r"Sample Whitened Eigenvalue $\lambda$")
    ax3.set_ylabel(r"Shrunk Eigenvalue $\eta(\lambda)$")

    return _save_and_mirror(fig, "explain_2_heteroscedastic_chernoff_and_dgj.png")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3: Length-Scaled Measurement Noise & Signed LAME Repulsion
# ═══════════════════════════════════════════════════════════════════════════

def plot_explain_3_length_and_lame() -> str:
    fig = plt.figure(figsize=(17.2, 6.75), dpi=DPI)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.18], left=0.048, right=0.982, bottom=0.115, top=0.815, wspace=0.18)

    fig.suptitle(
        "Handling Short Passages & Register Stampedes Without MoE Hedging",
        fontsize=14.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.903,
        r"Closed-Form Measurement-Error Bayes ($\Sigma_c(L) = \Sigma_c^{(\mathrm{voice})} + \frac{1}{L}\Sigma_{\mathrm{tok}}$) "
        r"and Transductive Signed LAME Graph ($+W_{\mathrm{voice}} - \beta_{\mathrm{rep}} W_{\mathrm{topic}}$) Replace Black-Box Routers",
        ha="center",
        va="center",
        fontsize=10.1,
        color=TEXT_MUTED,
    )

    # ── Panel 1: Analytical Length-Scaled Measurement Noise ──
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    ax1.set_xlim(-3.25, 3.35)
    ax1.set_ylim(-2.95, 3.25)
    ax1.set_aspect("equal", adjustable="box")

    # Two sibling centroids separated primarily horizontally (stable voice axis x_1),
    # while token-sampling noise Sigma_tok has massive jitter vertically/diagonally!
    mu_g37 = np.array([-1.05, -0.15])
    mu_g38 = np.array([+1.05, +0.15])

    # Persistent intrinsic model covariance Sigma_c^(voice)
    cov_voice_37 = np.array([[0.34 ** 2, 0.04 * 0.34 * 0.28], [0.04 * 0.34 * 0.28, 0.28 ** 2]])
    cov_voice_38 = np.array([[0.36 ** 2, -0.05 * 0.36 * 0.30], [-0.05 * 0.36 * 0.30, 0.30 ** 2]])

    # Anisotropic token-sampling fluctuation covariance Sigma_tok (scaled by word count L):
    # High variance along y-tilted lexical-sampling direction, moderate along x
    ang = np.radians(72.0)
    R_tok = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    cov_tok = R_tok @ np.diag([78.0, 14.0]) @ R_tok.T  # so at L=45, 78/45 = 1.73 var (std ~1.32)

    lengths_spec = [
        (45, "L = 45 words (Short Q1)", "#D97706", "--", 1.85, 0.10),
        (110, "L = 110 words (Median)", "#0284C7", "-.", 2.00, 0.14),
        (220, "L = 220 words (Long Q4)", "#059669", "-", 2.35, 0.22),
    ]

    for L_words, lbl, col, ls, lw, fill_a in lengths_spec:
        sig37_L = cov_voice_37 + (1.0 / float(L_words)) * cov_tok
        sig38_L = cov_voice_38 + (1.0 / float(L_words)) * cov_tok
        _draw_cov_ellipse(ax1, mu_g37, sig37_L, n_std=1.5, edgecolor=col, facecolor=col, lw=lw, ls=ls, alpha=fill_a, zorder=2)
        _draw_cov_ellipse(ax1, mu_g37, sig37_L, n_std=1.5, edgecolor=col, facecolor="none", lw=lw, ls=ls, alpha=0.95, zorder=4, label=lbl)
        _draw_cov_ellipse(ax1, mu_g38, sig38_L, n_std=1.5, edgecolor=col, facecolor=col, lw=lw, ls=ls, alpha=fill_a, zorder=2)
        _draw_cov_ellipse(ax1, mu_g38, sig38_L, n_std=1.5, edgecolor=col, facecolor="none", lw=lw, ls=ls, alpha=0.95, zorder=4)

    ax1.scatter([mu_g37[0]], [mu_g37[1]], s=145, c=COL_G37, marker="o", edgecolors="white", linewidths=1.6, zorder=6)
    ax1.scatter([mu_g38[0]], [mu_g38[1]], s=145, c=COL_G38, marker="D", edgecolors="white", linewidths=1.6, zorder=6)
    ax1.text(
        mu_g37[0],
        mu_g37[1] - 0.48,
        "gemini-3.7-flash\n" + r"$\mu_{3.7}$",
        fontsize=8.2,
        fontweight="bold",
        color=COL_G37,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.80),
        zorder=7,
    )
    ax1.text(
        mu_g38[0],
        mu_g38[1] - 0.48,
        "gemini-3.8-flash\n" + r"$\mu_{3.8}$",
        fontsize=8.2,
        fontweight="bold",
        color=COL_G38,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.80),
        zorder=7,
    )

    # Example short-passage observation with noisy vertical token jitter
    x_short = np.array([-0.42, 1.55])
    ax1.scatter([x_short[0]], [x_short[1]], s=135, c=COL_GOLD, marker="*", edgecolors=TEXT_DARK, linewidths=1.0, zorder=7)
    ax1.annotate(
        "Noisy 45-word test passage $\\mathbf{z}_{\\mathrm{obs}}$\n"
        r"$\Sigma_c(45)^{-1}$ automatically down-weights" + "\n"
        "vertical token-sampling jitter without\n"
        "discarding horizontal sibling signal!",
        xy=(x_short[0], x_short[1]),
        xytext=(-3.12, 2.02),
        fontsize=8.0,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.30", fc="#FFFBEB", ec="#F59E0B", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    # Contraction arrows showing 45w -> 110w -> 220w
    ax1.annotate(
        "1/L contraction\n(45w -> 110w -> 220w)",
        xy=(mu_g38[0] + 0.34, mu_g38[1] + 0.72),
        xytext=(1.15, 2.35),
        fontsize=8.0,
        fontweight="bold",
        color=COL_GOOD,
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#34D399", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COL_GOOD, lw=1.3),
        zorder=7,
    )

    ax1.text(
        0.03,
        0.035,
        r"Analytical Law: $\Sigma_c(L) = \Sigma_c^{(\mathrm{voice})} + \frac{1}{L}\Sigma_{\mathrm{tok}}$  (0 MoE router gates, smooth $\forall L$)",
        transform=ax1.transAxes,
        fontsize=8.25,
        fontweight="bold",
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=BORDER_COLOR, lw=0.95),
    )
    ax1.legend(loc="lower right", bbox_to_anchor=(0.985, 0.13), fontsize=8.0, framealpha=0.95, edgecolor=BORDER_COLOR, title="$1.5\\sigma$ Predictive Ellipses", title_fontsize=8.2)
    ax1.set_title("1. Length-Scaled Measurement-Error Covariance Ellipses", pad=10)
    ax1.set_xlabel("Persistent Sibling Voice Axis ($z_1$: Low Token Jitter)")
    ax1.set_ylabel("Lexical-Sampling Axis ($z_2$: High $1/L$ Token Jitter)")

    # ── Panel 2: Signed LAME Graph (+W_voice Attraction vs -beta W_topic Repulsion) + Slack-Sinkhorn ──
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2, grid=False)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 7.2)
    ax2.set_xticks([])
    ax2.set_yticks([])

    # Split Panel 2 into Left ("Naive Independent Argmax -> Stampede") and Right ("Signed LAME + Slack-Sinkhorn")
    # Background cards for the two stages
    card_left = FancyBboxPatch((0.18, 1.18), 4.18, 5.76, boxstyle="round,pad=0.10,rounding_size=0.18", fc="#FFF8F8", ec="#FCA5A5", lw=1.15, zorder=1)
    card_right = FancyBboxPatch((4.64, 1.18), 5.18, 5.76, boxstyle="round,pad=0.10,rounding_size=0.18", fc="#F4FBF7", ec="#6EE7B7", lw=1.15, zorder=1)
    ax2.add_patch(card_left)
    ax2.add_patch(card_right)

    ax2.text(2.27, 6.68, "A. Independent Argmax: Register Stampede", fontsize=9.3, fontweight="bold", color=COL_BAD, ha="center")
    ax2.text(2.27, 6.36, "Same-prompt p076 clique: 17/18 stampede to 1 sink!", fontsize=7.5, color=TEXT_MUTED, ha="center")

    ax2.text(7.23, 6.68, "B. Signed LAME + Slack-Sinkhorn Balancing", fontsize=9.3, fontweight="bold", color=COL_GOOD, ha="center")
    ax2.text(7.23, 6.36, r"Repulsive $-\beta W_{\mathrm{topic}}$ + Attractive $+W_{\mathrm{voice}}$ + Caps $[l_c, h_c]$", fontsize=7.5, color=TEXT_MUTED, ha="center")

    voice_nodes = [
        ("claude-sonnet-5", "#DC2626"),
        ("kimi-k3", COL_KIMI),
        ("gpt-5.5", COL_GPT55),
        ("gemini-3.7-flash", COL_G37),
        ("glm-5.3", "#15803D"),
    ]
    y_slots = [5.38, 4.40, 3.42, 2.44, 1.54]

    # --- Sub-diagram A: Left Stampede ---
    px_left = 0.85
    mx_left = 3.22
    for idx, y_pos in enumerate(y_slots):
        # Passage node from same prompt p076
        c_p = Circle((px_left, y_pos), 0.23, fc="#FEF3C7", ec=COL_TOPIC_S, lw=1.4, zorder=4)
        ax2.add_patch(c_p)
        ax2.text(px_left, y_pos, f"$x_{idx+1}$\n(p076)", fontsize=7.1, ha="center", va="center", fontweight="bold", color=TEXT_DARK, zorder=5)

        # Target model box
        m_name, m_col = voice_nodes[idx]
        is_sink = idx == 0
        box_fc = "#FEE2E2" if is_sink else "#F8FAFC"
        box_ec = COL_BAD if is_sink else "#CBD5E1"
        rect = FancyBboxPatch((mx_left - 0.68, y_pos - 0.25), 1.65, 0.50, boxstyle="round,pad=0.04,rounding_size=0.10", fc=box_fc, ec=box_ec, lw=1.5 if is_sink else 1.0, zorder=4)
        ax2.add_patch(rect)
        cnt_lbl = "17/18!" if is_sink else ("1/18" if idx == 1 else "0/18")
        ax2.text(mx_left + 0.14, y_pos + 0.07, m_name, fontsize=7.4, fontweight="bold", color=m_col if is_sink else TEXT_MUTED, ha="center", va="center", zorder=5)
        ax2.text(mx_left + 0.14, y_pos - 0.13, f"Assigned: {cnt_lbl}", fontsize=6.9, color=COL_BAD if is_sink else "#64748B", fontweight="bold" if is_sink else "normal", ha="center", va="center", zorder=5)

        # Arrows: 4 of 5 stampede onto top sink node (index 0), 1 onto index 1 (matching 17/18 & 1/18!)
        target_y = y_slots[1] if idx == 1 else (y_slots[0] - 0.03 * idx)
        arr_col = COL_KIMI if idx == 1 else COL_BAD
        arr = FancyArrowPatch(
            (px_left + 0.25, y_pos),
            (mx_left - 0.70, target_y),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            lw=1.6,
            color=arr_col,
            alpha=0.84,
            connectionstyle=f"arc3,rad={0.0 if idx == 1 else -0.06 * idx}",
            zorder=3,
        )
        ax2.add_patch(arr)

    # --- Transition arrow between A and B ---
    trans_arr = FancyArrowPatch((4.37, 3.85), (4.64, 3.85), arrowstyle="-|>,head_length=6,head_width=4", lw=2.2, color=TEXT_DARK, zorder=6)
    ax2.add_patch(trans_arr)

    # --- Sub-diagram B: Signed LAME + Slack-Sinkhorn ---
    px_peer = 5.18   # Cross-prompt peer column (other prompts p' != p076)
    px_right = 6.42  # Same-prompt p076 clique column
    mx_right = 8.58  # Balanced voice nodes

    for idx, y_pos in enumerate(y_slots):
        m_name, m_col = voice_nodes[idx]

        # Cross-prompt peer node (p' != p076) with same author voice
        c_peer = Circle((px_peer, y_pos), 0.21, fc="#ECFDF5", ec=COL_GOOD, lw=1.3, zorder=4)
        ax2.add_patch(c_peer)
        ax2.text(px_peer, y_pos, f"$x'_{idx+1}$\n($p'\\neq p$)", fontsize=6.7, ha="center", va="center", color=COL_GOOD, fontweight="bold", zorder=5)

        # Same-prompt p076 passage node
        c_p = Circle((px_right, y_pos), 0.23, fc="#FEF3C7", ec=COL_TOPIC_S, lw=1.4, zorder=4)
        ax2.add_patch(c_p)
        ax2.text(px_right, y_pos, f"$x_{idx+1}$\n(p076)", fontsize=7.1, ha="center", va="center", fontweight="bold", color=TEXT_DARK, zorder=5)

        # +W_voice Attractive green edge between cross-prompt voice peers
        att_edge = FancyArrowPatch(
            (px_peer + 0.22, y_pos),
            (px_right - 0.24, y_pos),
            arrowstyle="<->,head_length=4,head_width=2.4",
            lw=1.75,
            color=COL_GOOD,
            zorder=3,
        )
        ax2.add_patch(att_edge)

        # Repulsive dashed red edges (-beta W_topic) between same-prompt neighbors in the p076 clique
        if idx < len(y_slots) - 1:
            y_next = y_slots[idx + 1]
            rep_edge = FancyArrowPatch(
                (px_right, y_pos - 0.24),
                (px_right, y_next + 0.24),
                arrowstyle="<->,head_length=4.2,head_width=2.5",
                lw=1.65,
                linestyle="--",
                color=COL_BAD,
                zorder=4,
            )
            ax2.add_patch(rep_edge)
        if idx < len(y_slots) - 2:
            # Chordal 2-hop clique repulsion arc on left side of p076 column
            y_skip = y_slots[idx + 2]
            rep_arc = FancyArrowPatch(
                (px_right - 0.16, y_pos - 0.18),
                (px_right - 0.16, y_skip + 0.18),
                arrowstyle="-",
                lw=1.1,
                linestyle=":",
                color=COL_BAD,
                alpha=0.65,
                connectionstyle="arc3,rad=0.35",
                zorder=2,
            )
            ax2.add_patch(rep_arc)

        # Balanced 1-to-1 assignment arrow to distinct voice class + Slack-Sinkhorn capacity badge
        rect = FancyBboxPatch((mx_right - 0.78, y_pos - 0.25), 1.82, 0.50, boxstyle="round,pad=0.04,rounding_size=0.10", fc="#FFFFFF", ec=m_col, lw=1.45, zorder=4)
        ax2.add_patch(rect)
        ax2.text(mx_right + 0.13, y_pos + 0.08, m_name, fontsize=7.4, fontweight="bold", color=m_col, ha="center", va="center", zorder=5)
        ax2.text(mx_right + 0.13, y_pos - 0.13, r"Cap $[l_c, h_c]$: 1/18 ✓", fontsize=6.9, fontweight="bold", color=COL_GOOD, ha="center", va="center", zorder=5)

        assign_arr = FancyArrowPatch(
            (px_right + 0.25, y_pos),
            (mx_right - 0.80, y_pos),
            arrowstyle="-|>,head_length=4.8,head_width=3.0",
            lw=1.85,
            color=m_col,
            zorder=4,
        )
        ax2.add_patch(assign_arr)

    # Column mini-headers inside Sub-diagram B
    ax2.text(px_peer, 5.86, "Cross-Prompt\nVoice Peers", fontsize=7.0, fontweight="bold", color=COL_GOOD, ha="center")
    ax2.text(px_right, 5.86, "Same-Prompt\nClique (-Repel)", fontsize=7.0, fontweight="bold", color=COL_BAD, ha="center")
    ax2.text(mx_right + 0.13, 5.86, "Balanced Voice\nMarginals (OT)", fontsize=7.0, fontweight="bold", color=TEXT_DARK, ha="center")

    # Bottom Monotonic CCCP / Signed LAME + Slack-Sinkhorn equation & legend bar
    ax2.text(
        5.0,
        0.58,
        r"Monotonic CCCP Energy:  $\mathcal{E}(\mathbf{Q}) = \tau\,\mathrm{KL}(\mathbf{Q}\,\|\,\mathbf{P}_\tau)"
        r" - \mathrm{tr}(\mathbf{Q}^\top \mathbf{W}_{\mathrm{voice}}\mathbf{Q})"
        r" + \beta_{\mathrm{rep}}\,\mathrm{tr}(\mathbf{Q}^\top \mathbf{W}_{\mathrm{topic}}\mathbf{Q})"
        r" + \sum_{c=1}^{18} g_{\rho,\,[l_c,h_c]}(\mathbf{Q}^\top \mathbf{1}_N)$"
        "\n"
        r"• $+W_{\mathrm{voice}}$ (Green): JSD/CLR top-$k$ voice affinity     "
        r"• $-\beta_{\mathrm{rep}} W_{\mathrm{topic}}$ (Red Dashed): TF-IDF $\cos > 0.16$ ($99.7\%$ same-prompt precision)",
        fontsize=8.0,
        color=TEXT_DARK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec=BORDER_COLOR, lw=0.95),
        zorder=6,
    )

    ax2.set_title("2. Signed Transductive LAME Graph + Slack-Sinkhorn OT", pad=10)

    return _save_and_mirror(fig, "explain_3_length_noise_and_lame_repulsion.png")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4: Real 24-D Monolithic Canonical QDA Single-Passage Waterfall
# ═══════════════════════════════════════════════════════════════════════════

def _matrix_log_spd(mat: np.ndarray) -> np.ndarray:
    """Exact symmetric matrix logarithm `V diag(log lam) V^T` so `sum(diag(log_mat)) == log|mat|` to 1e-14."""
    vals, vecs = eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, 1e-12)
    return (vecs * np.log(vals)) @ vecs.T


def _fit_real_24d_canonical_qda_examples() -> Dict[str, Any]:
    """
    Fit an exact 24-D (17 Fisher + 7 Loog-Duin Chernoff) Monolithic Canonical QDA with
    Oblique/FWL prompt erasure, Length-Scaled Measurement Noise `Sigma_c(L)`, and train-only
    Sinkhorn balanced dual offsets `b_c` on real `Qwen3-4B-Base` `L5 + L23` passages from
    `scratch/pool_270k_q8/` (`pool_s00..s01` train -> strictly prompt-disjoint `pool_s02` eval).
    """
    def _load_shard(idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        path = os.path.join(SHARD_ROOT, f"pool_s{idx:02d}_q8.npz")
        d = np.load(path)
        l5 = d["L_L5_q8"].astype(np.float32) * (d["L_L5_sc"].astype(np.float32) / 127.0)
        l23 = d["L_L23_q8"].astype(np.float32) * (d["L_L23_sc"].astype(np.float32) / 127.0)
        for arr in (l5, l23):
            arr[:] = np.sign(arr) * (np.abs(arr) ** 0.75)
        return (
            np.hstack([l5, l23]),
            d["model"].astype(str),
            d["prompt_canon"].astype(str),
            d["tok_len"].astype(np.float32),
        )

    X0, m0, p0, tl0 = _load_shard(0)
    X1, m1, p1, tl1 = _load_shard(1)
    X2, m2, p2, tl2 = _load_shard(2)

    X_tr = np.vstack([X0, X1])
    m_tr = np.concatenate([m0, m1])
    p_tr = np.concatenate([p0, p1])
    tl_tr = np.concatenate([tl0, tl1])

    tr_prompts = set(p_tr.tolist())
    disjoint_mask = np.array([pr not in tr_prompts for pr in p2], dtype=bool)
    X_va = X2[disjoint_mask]
    m_va = m2[disjoint_mask]
    p_va = p2[disjoint_mask]
    tl_va = tl2[disjoint_mask]

    classes = np.array(sorted(np.unique(m_tr)))
    C = len(classes)
    labs = get_labs(classes)
    u_labs = np.array(sorted(np.unique(labs)))
    y_tr = np.searchsorted(classes, m_tr)
    y_va = np.searchsorted(classes, m_va)

    g_mean = X_tr.mean(axis=0)
    g_std = np.maximum(X_tr.std(axis=0), 1e-4)
    Xs_tr = (X_tr - g_mean) / g_std
    Xs_va = (X_va - g_mean) / g_std

    # 1-pass FWL mirror centering on train
    _, pid = np.unique(p_tr, return_inverse=True)
    k_p = np.bincount(pid)
    psum = np.zeros((len(k_p), Xs_tr.shape[1]), dtype=np.float32)
    np.add.at(psum, pid, Xs_tr)
    pmeans = psum / np.maximum(k_p[:, None], 1)
    R = Xs_tr - pmeans[pid]
    mir = k_p[pid] >= 2

    mu_raw = np.array([R[mir & (y_tr == c)].mean(axis=0) for c in range(C)], dtype=np.float32)
    _, _, Vt_p = randomized_svd(pmeans[k_p >= 2], n_components=48, n_iter=2, random_state=42)
    _, _, Vt_r = randomized_svd(R[mir], n_components=96, n_iter=2, random_state=42)
    Q, _ = np.linalg.qr(np.vstack([mu_raw, Vt_p, Vt_r]).T)

    Zr = (R[mir] @ Q).astype(np.float64)
    ym = y_tr[mir]
    mu_z = np.array([Zr[ym == c].mean(axis=0) for c in range(C)])
    E = Zr - mu_z[ym]

    Z_all_tr = (Xs_tr @ Q).astype(np.float64)
    Z_all_va = (Xs_va @ Q).astype(np.float64)

    # Voice-Guarded Oblique LEACE Erasure: E_op S = 0, E_op H = H
    pm_z = (pmeans[k_p >= 2] @ Q).astype(np.float64)
    _, _, Vt_s = np.linalg.svd(pm_z - pm_z.mean(axis=0), full_matrices=False)
    S_sub = Vt_s[:32].T
    H_sub, _ = np.linalg.qr(mu_z.T)
    P_H_perp = np.eye(Q.shape[1]) - H_sub @ H_sub.T
    M_s = S_sub.T @ P_H_perp @ S_sub + 1e-4 * np.eye(S_sub.shape[1])
    E_op = np.eye(Q.shape[1]) - S_sub @ np.linalg.solve(M_s, S_sub.T @ P_H_perp)

    Ze_tr = Z_all_tr @ E_op.T
    Ze_va = Z_all_va @ E_op.T
    Ee_tr = E @ E_op.T

    S_Ee = (Ee_tr.T @ Ee_tr) / max(len(Ee_tr) - 17, 1) + 1e-3 * np.eye(Q.shape[1])
    ev, U = eigh(S_Ee)
    ev_dgj, _ = dgj_spiked_shrinkage_eigenvalues(np.maximum(ev, 1e-5), gamma=Q.shape[1] / len(Ee_tr), loss="fisher_kl")
    W_wh = (U * (1.0 / np.sqrt(ev_dgj))) @ U.T

    Uw_tr = Ze_tr @ W_wh
    Uw_va = Ze_va @ W_wh
    mu_w = np.array([Uw_tr[y_tr == c].mean(axis=0) for c in range(C)])

    # 17 Fisher Canonical Mean Axes + 7 Chernoff Variance-Contrast Axes = 24-D Monolithic Space
    eb, Ub = eigh(np.cov(mu_w.T, bias=True))
    W_fish = Ub[:, ::-1][:, :17]
    Uo, _, _ = np.linalg.svd(np.eye(Uw_tr.shape[1]) - W_fish @ W_fish.T)
    B_orth = Uo[:, : Uw_tr.shape[1] - 17]
    S_ch = np.zeros((B_orth.shape[1], B_orth.shape[1]), dtype=np.float64)
    for c in range(C):
        Dc = (Uw_tr[y_tr == c] - mu_w[c]) @ B_orth
        Sc = (Dc.T @ Dc) / max(len(Dc), 1) - np.eye(B_orth.shape[1])
        S_ch += (Sc @ Sc) / C
    _, Uc = eigh(S_ch)
    W_24 = np.hstack([W_fish, B_orth @ Uc[:, ::-1][:, :7]])

    C_tr = Uw_tr @ W_24
    C_va = Uw_va @ W_24
    mu_24 = mu_w @ W_24
    L_med = float(np.median(tl_tr))

    S_within = np.cov((Ee_tr @ W_wh @ W_24).T)
    S_voice = [0.78 * np.cov((C_tr[y_tr == c] - mu_24[c]).T) + 0.22 * S_within for c in range(C)]
    S_pool_base = sum(S_voice) / C

    # Fast simultaneous diagonalization `S_within^{-1/2}` so length-scaled evaluation is O(N * C * 24)!
    ew, Uw = eigh(S_within)
    Wh_in = Uw * (1.0 / np.sqrt(np.maximum(ew, 1e-8)))
    # In Wh_in space, S_within -> I_24, and S_voice[c] -> V_c diag(lam_c) V_c^T!
    eig_vals_c = []
    eig_vecs_c = []
    for c in range(C):
        M_c = Wh_in.T @ S_voice[c] @ Wh_in
        lc, Vc = eigh(0.5 * (M_c + M_c.T))
        eig_vals_c.append(np.maximum(lc, 1e-6))
        eig_vecs_c.append(Wh_in @ Vc)  # (24, 24) generalized eigenvectors!
    log_det_within = float(np.sum(np.log(np.maximum(ew, 1e-8))))

    def _score_matrix(C_mat: np.ndarray, tok_lens: np.ndarray) -> np.ndarray:
        N = len(C_mat)
        fac = np.maximum(0.35 * (L_med / np.maximum(tok_lens.astype(np.float64), 25.0) - 1.0), -0.15)  # (N,)
        out = np.empty((N, C), dtype=np.float64)
        for c in range(C):
            proj = (C_mat - mu_24[c]) @ eig_vecs_c[c]  # (N, 24)
            denom = eig_vals_c[c][None, :] + fac[:, None]  # (N, 24)
            denom = np.maximum(denom, 1e-5)
            quad = np.sum((proj * proj) / denom, axis=1)
            ld = log_det_within + np.sum(np.log(denom), axis=1)
            out[:, c] = -0.5 * quad - 0.5 * ld
        return out

    qda_tr = _score_matrix(C_tr, np.full(len(C_tr), L_med))
    qda_va = _score_matrix(C_va, tl_va)

    # Fit Sinkhorn balanced dual offset on train scores ONLY (zero validation leakage)
    tau = 2.0
    b_dual = np.zeros(C, dtype=np.float64)
    for _ in range(35):
        lg = qda_tr / tau + b_dual[None, :]
        lg -= lg.max(axis=1, keepdims=True)
        P_tr = np.exp(lg)
        P_tr /= P_tr.sum(axis=1, keepdims=True)
        b_dual += 0.5 * (np.log(1.0 / C) - np.log(P_tr.mean(axis=0) + 1e-12))
    b_dual -= b_dual.mean()
    prior_offsets = tau * b_dual  # additive offset in raw score nats

    P_pool_inv_base = np.linalg.inv(S_pool_base)
    lda_va = np.array(
        [-0.5 * np.sum(((C_va - mu_24[c]) @ P_pool_inv_base) * (C_va - mu_24[c]), axis=1) for c in range(C)]
    ).T
    qda_va_full = qda_va + prior_offsets[None, :]

    # Generate concise, informative human-readable names for all 24 Canonical Axes
    def _short_model(m_str: str) -> str:
        return (
            m_str.replace("claude-", "cl-")
            .replace("gemini-", "gem-")
            .replace("-preview", "")
            .replace("qwen3.8-max", "qwen3.8")
        )

    axis_names: List[str] = []
    for k in range(24):
        if k < 17:
            col_m = mu_24[:, k]
            lab_means = {lb: float(col_m[labs == lb].mean()) for lb in u_labs}
            top_lb = max(lab_means, key=lab_means.get)
            bot_lb = min(lab_means, key=lab_means.get)
            var_tot = float(np.var(col_m)) + 1e-12
            lab_vec = np.array([lab_means[lb] for lb in labs])
            between_share = float(np.var(lab_vec)) / var_tot
            if between_share >= 0.50:
                axis_names.append(f"F{k+1} [Clade]: {top_lb} vs {bot_lb}")
            else:
                hi_i = int(np.argmax(col_m))
                lo_i = int(np.argmin(col_m))
                hi_m = _short_model(str(classes[hi_i]))
                lo_m = _short_model(str(classes[lo_i]))
                tag = "Sibling" if labs[hi_i] == labs[lo_i] else "Contrast"
                axis_names.append(f"F{k+1} [{tag}]: {hi_m} vs {lo_m}")
        else:
            vars_k = np.array([S_voice[c][k, k] for c in range(C)])
            hi_m = _short_model(str(classes[int(np.argmax(vars_k))]))
            lo_m = _short_model(str(classes[int(np.argmin(vars_k))]))
            axis_names.append(f"C{k+1} [Chernoff]: {hi_m} / {lo_m}")

    def _explain_pair(sample_idx: int, c_true: int, c_rival: int) -> Dict[str, Any]:
        z = C_va[sample_idx]
        L_i = float(tl_va[sample_idx])
        fac_i = max(0.35 * (L_med / max(L_i, 25.0) - 1.0), -0.15)
        Sig_a = S_voice[c_true] + fac_i * S_within
        Sig_b = S_voice[c_rival] + fac_i * S_within
        Sig_pool_L = S_pool_base + fac_i * S_within

        Pa = np.linalg.inv(Sig_a)
        Pb = np.linalg.inv(Sig_b)
        P0 = np.linalg.inv(Sig_pool_L)
        _, lda_s = np.linalg.slogdet(Sig_a)
        _, ldb_s = np.linalg.slogdet(Sig_b)

        da = z - mu_24[c_true]
        db = z - mu_24[c_rival]

        # Exact 4-Term Additive Decomposition
        t1_centroid = float(-0.5 * (da @ P0 @ da) - (-0.5 * (db @ P0 @ db)))
        t2_curv = float(-0.5 * (da @ (Pa - P0) @ da) - (-0.5 * (db @ (Pb - P0) @ db)))
        t3_vol = float(-0.5 * lda_s - (-0.5 * ldb_s))
        t4_prior = float(prior_offsets[c_true] - prior_offsets[c_rival])

        g_a_exact = float(-0.5 * (da @ Pa @ da) - 0.5 * lda_s + prior_offsets[c_true])
        g_b_exact = float(-0.5 * (db @ Pb @ db) - 0.5 * ldb_s + prior_offsets[c_rival])
        total_llr = g_a_exact - g_b_exact
        assert abs((t1_centroid + t2_curv + t3_vol + t4_prior) - total_llr) < 1e-10

        # Exact 24-Axis Decomposition via SPD matrix logarithm trace identity: tr(log_mat(Sigma)) == log|Sigma|
        logM_a = _matrix_log_spd(Sig_a)
        logM_b = _matrix_log_spd(Sig_b)
        phi_a = -0.5 * da * (Pa @ da) - 0.5 * np.diag(logM_a)
        phi_b = -0.5 * db * (Pb @ db) - 0.5 * np.diag(logM_b)
        axis_deltas = phi_a - phi_b  # (24,)
        assert abs(float(np.sum(axis_deltas)) + t4_prior - total_llr) < 1e-10

        # Full 18-class softmax posterior probability (temperature tau=2.0 calibrated)
        row_scores = qda_va_full[sample_idx] / tau
        row_scores = row_scores - row_scores.max()
        probs_18 = np.exp(row_scores) / np.sum(np.exp(row_scores))

        return {
            "prompt_id": str(p_va[sample_idx]),
            "tok_len": int(round(L_i)),
            "true_model": str(classes[c_true]),
            "rival_model": str(classes[c_rival]),
            "terms": [t1_centroid, t2_curv, t3_vol, t4_prior],
            "total_llr": total_llr,
            "axis_deltas": axis_deltas,
            "p_true": float(probs_18[c_true]),
            "p_rival": float(probs_18[c_rival]),
            "rank_true": int(1 + np.sum(probs_18 > probs_18[c_true])),
        }

    c_kimi = int(np.where(classes == "kimi-k3")[0][0])
    c_gpt55 = int(np.where(classes == "gpt-5.5")[0][0])
    c_g37 = int(np.where(classes == "gemini-3.7-flash")[0][0])
    c_g38 = int(np.where(classes == "gemini-3.8-flash")[0][0])

    # Select Case A: Real held-out kimi-k3 passage genuinely rescued from gpt-5.5 sink (Homoscedastic Term 1 < 0 -> QDA Rank #1 > 0)
    cand_a = np.where((y_va == c_kimi) & (qda_va_full.argmax(axis=1) == c_kimi))[0]
    best_a = None
    best_a_swing = -1e9
    for idx in cand_a:
        ex = _explain_pair(int(idx), c_kimi, c_gpt55)
        is_rescue = ex["terms"][0] < -0.02
        swing = (ex["total_llr"] - ex["terms"][0]) + (25.0 if is_rescue else 0.0)
        if ex["total_llr"] > 0.20 and swing > best_a_swing:
            best_a_swing = swing
            best_a = ex

    # Select Case B: Real held-out gemini-3.7-flash genuinely rescued from sibling gemini-3.8-flash (Term 1 < 0 -> QDA Rank #1 > 0)
    cand_b = np.where((y_va == c_g37) & (qda_va_full.argmax(axis=1) == c_g37))[0]
    best_b = None
    best_b_score = -1e9
    for idx in cand_b:
        ex = _explain_pair(int(idx), c_g37, c_g38)
        is_rescue = ex["terms"][0] < -0.02
        score = (ex["total_llr"] - ex["terms"][0]) + (25.0 if is_rescue else 0.0)
        if 0.30 < ex["total_llr"] < 4.5 and score > best_b_score:
            best_b_score = score
            best_b = ex

    assert best_a is not None and best_b is not None
    return {
        "n_train": int(len(X_tr)),
        "n_val_disjoint": int(len(X_va)),
        "bal_acc_lda": float(balanced_accuracy_score(y_va, lda_va.argmax(axis=1))),
        "bal_acc_qda": float(balanced_accuracy_score(y_va, qda_va_full.argmax(axis=1))),
        "axis_names": axis_names,
        "case_a": best_a,
        "case_b": best_b,
    }


def _draw_waterfall_panel(ax: plt.Axes, case: Dict[str, Any], title_prefix: str, pos_col: str, neg_col: str) -> None:
    _style_ax(ax)
    terms = case["terms"]
    total_llr = case["total_llr"]
    labels = [
        "1. Centroid\nDistance\n(Homo. LDA)",
        "2. Anisotropic\nSibling\nCurvature",
        "3. Volume\nPenalty\n" + r"$-\frac{1}{2}\log|\Sigma_c(L)|$",
        "4. Balanced\nPrior\nOffset $b_c$",
        "Final 24-D\nMonolithic\nLog-Odds",
    ]

    cum = 0.0
    starts = []
    heights = []
    for t in terms:
        starts.append(cum)
        heights.append(t)
        cum += t

    xs = np.arange(5)
    bar_w = 0.56

    ax.axhline(0.0, color=TEXT_DARK, lw=1.25, ls="-", zorder=2)

    all_vals = [0.0]
    run = 0.0
    for i in range(4):
        st = starts[i]
        ht = heights[i]
        end = st + ht
        all_vals.extend([st, end])
        col = pos_col if ht >= 0.0 else neg_col
        ax.bar(xs[i], ht, width=bar_w, bottom=st, color=col, alpha=0.86, edgecolor=TEXT_DARK, linewidth=0.9, zorder=4)
        # Connector line to next bar
        ax.plot([xs[i] + bar_w / 2, xs[i + 1] - bar_w / 2], [end, end], color="#64748B", lw=1.1, ls="--", zorder=3)
        run = end

    # Final total bar from 0 to total_llr
    all_vals.append(total_llr)
    final_col = COL_GOOD if total_llr >= 0 else COL_BAD
    ax.bar(xs[4], total_llr, width=bar_w, bottom=0.0, color=final_col, alpha=0.92, edgecolor=TEXT_DARK, linewidth=1.2, zorder=4)

    vmin = min(all_vals)
    vmax = max(all_vals)
    span = max(vmax - vmin, 1.0)
    ax.set_ylim(vmin - 0.36 * span, vmax + 0.36 * span)

    # Value annotations on each bar with guaranteed non-overlapping vertical offsets
    for i in range(4):
        st = starts[i]
        ht = heights[i]
        end = st + ht
        top_y = max(st, end)
        bot_y = min(st, end)
        y_txt = top_y + 0.045 * span if ht >= 0 else bot_y - 0.055 * span
        va = "bottom" if ht >= 0 else "top"
        ax.text(xs[i], y_txt, f"{ht:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold", color=pos_col if ht >= 0 else neg_col, zorder=6)

    y_fin = total_llr + 0.045 * span if total_llr >= 0 else total_llr - 0.055 * span
    ax.text(
        xs[4],
        y_fin,
        f"{total_llr:+.2f} nats\n(Rank #{case['rank_true']})",
        ha="center",
        va="bottom" if total_llr >= 0 else "top",
        fontsize=8.4,
        fontweight="bold",
        color=final_col,
        zorder=6,
    )

    # Zone shading labels
    ax.text(
        0.02,
        0.95,
        f"Favors True {case['true_model']} (> 0)  |  Prompt {case['prompt_id']} ({case['tok_len']} tok)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        fontweight="bold",
        color=pos_col,
        bbox=dict(boxstyle="round,pad=0.23", fc="#F0FDF4", ec="#86EFAC", lw=0.85),
    )
    if vmin < -0.01:
        ax.text(
            0.02,
            0.04,
            f"Favors Rival {case['rival_model']} (< 0): Homoscedastic LDA misclassifies ({terms[0]:+.2f})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=neg_col,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.85),
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylabel("Pairwise Log-Odds $\\Delta g$ (nats)")
    ax.set_title(f"{title_prefix}: {case['true_model']} vs. {case['rival_model']}", fontsize=10.8, pad=8)


def _draw_top_axes_panel(ax: plt.Axes, case: Dict[str, Any], axis_names: List[str], pos_col: str, neg_col: str, title: str) -> None:
    _style_ax(ax)
    deltas = case["axis_deltas"]
    # Pick top 7 axes by absolute contribution magnitude
    top_idx = np.argsort(np.abs(deltas))[::-1][:7][::-1]  # ascending for horizontal barh
    vals = deltas[top_idx]
    names = [axis_names[int(k)] for k in top_idx]

    ys = np.arange(len(top_idx))
    cols = [pos_col if v >= 0 else neg_col for v in vals]
    ax.axvline(0.0, color=TEXT_DARK, lw=1.15, zorder=2)
    ax.barh(ys, vals, height=0.56, color=cols, alpha=0.88, edgecolor=TEXT_DARK, linewidth=0.8, zorder=4)

    max_abs = max(float(np.max(np.abs(vals))), 0.35)
    ax.set_xlim(-1.35 * max_abs, 1.40 * max_abs)
    ax.set_ylim(-1.45, len(top_idx) - 0.32)

    for yi, v in zip(ys, vals):
        x_off = v + (0.035 * max_abs if v >= 0 else -0.035 * max_abs)
        ha = "left" if v >= 0 else "right"
        ax.text(x_off, yi, f"{v:+.2f}", ha=ha, va="center", fontsize=8.1, fontweight="bold", color=pos_col if v >= 0 else neg_col, zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels(names, fontsize=8.0, fontweight="bold")
    ax.set_xlabel(f"Per-Axis Log-Odds $\\phi_k$ (nats: < 0 {case['rival_model']} | > 0 {case['true_model']})")
    ax.set_title(title, fontsize=10.8, pad=8)

    sum_all_24 = float(np.sum(deltas))
    badge_x = 0.02 if vals[0] >= 0.0 else 0.98
    badge_ha = "left" if vals[0] >= 0.0 else "right"
    ax.text(
        badge_x,
        0.035,
        rf"Exact Completeness: $\sum_{{k=1}}^{{24}} \phi_k + \Delta b = {sum_all_24 + case['terms'][3]:+.2f}$ nats",
        transform=ax.transAxes,
        ha=badge_ha,
        va="bottom",
        fontsize=7.8,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=BORDER_COLOR, lw=0.85),
        zorder=7,
    )


def plot_explain_4_monolithic_waterfall() -> str:
    res = _fit_real_24d_canonical_qda_examples()
    monolithic_note = ""
    if os.path.exists(MONOLITHIC_SUMMARY_JSON):
        try:
            with open(MONOLITHIC_SUMMARY_JSON, "r", encoding="utf-8") as f:
                ms = json.load(f)
            if "val_bal_acc" in ms:
                monolithic_note = f" | Full Pool Monolithic BalAcc={100.0 * float(ms['val_bal_acc']):.2f}%"
        except Exception:
            pass

    fig = plt.figure(figsize=(17.8, 8.05), dpi=DPI)
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.08, 1.0],
        left=0.050,
        right=0.982,
        bottom=0.115,
        top=0.848,
        wspace=0.46,
        hspace=0.39,
    )

    fig.suptitle(
        "Transparent Single-Passage Decision Waterfall (Monolithic 24-D Canonical QDA vs. Opaque MoE)",
        fontsize=14.6,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.960,
    )
    fig.text(
        0.5,
        0.913,
        f"Real Prompt-Disjoint Held-Out Qwen3-4B-Base L5 + L23 Passages (pool_270k_q8, N_train={res['n_train']:,}, N_eval={res['n_val_disjoint']:,}{monolithic_note}) — "
        "100% Additive Log-Odds & Per-Axis Attribution (Zero MoE Gates)",
        ha="center",
        va="center",
        fontsize=9.8,
        color=TEXT_MUTED,
    )

    # Row 1: Real Case A (kimi-k3 rescued from gpt-5.5 broad-attractor sink)
    ax_w1 = fig.add_subplot(gs[0, 0])
    ax_a1 = fig.add_subplot(gs[0, 1])
    _draw_waterfall_panel(ax_w1, res["case_a"], "Case A (Sink Rescue)", COL_KIMI, COL_GPT55)
    _draw_top_axes_panel(ax_a1, res["case_a"], res["axis_names"], COL_KIMI, COL_GPT55, "Case A: Top 7 Contributing Canonical Voice Axes (of 24)")

    # Row 2: Real Case B (gemini-3.7-flash separated from intra-lab sibling gemini-3.8-flash)
    ax_w2 = fig.add_subplot(gs[1, 0])
    ax_a2 = fig.add_subplot(gs[1, 1])
    _draw_waterfall_panel(ax_w2, res["case_b"], "Case B (Intra-Lab Sibling)", COL_G37, COL_BAD)
    _draw_top_axes_panel(ax_a2, res["case_b"], res["axis_names"], COL_G37, COL_BAD, "Case B: Top 7 Contributing Canonical Voice Axes (of 24)")

    # Bottom Interpretability Contrast Banner: Monolithic Canonical QDA vs Opaque 11-Expert MoE
    fig.text(
        0.5,
        0.028,
        r"Why Monolithic Wins on Interpretability:   "
        r"Monolithic 24-D Canonical QDA $\rightarrow \Delta g_{a,b}(\mathbf{z}, L) = \Delta\mathrm{Centroid} + \Delta\mathrm{Curvature} + \Delta(-\frac{1}{2}\log|\Sigma_c(L)|) + \Delta b \equiv \sum_{k=1}^{24} \phi_k(\mathbf{z}, L) + \Delta b$ (0 routing gates, exact axis audit)   "
        r"vs.   11-Expert MoE Router $\rightarrow \sum_{m=1}^{11} \pi_m(\mathbf{x})\,p_m(y\mid\mathbf{x})$ (input-dependent gate hedging obscures feature attribution)",
        ha="center",
        va="center",
        fontsize=8.35,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.34", fc="#EFF6FF", ec="#93C5FD", lw=1.0),
    )

    return _save_and_mirror(fig, "explain_4_monolithic_transparent_attribution.png")


def main() -> None:
    _configure_rcparams()
    paths = [
        plot_explain_1_oblique_vs_orthogonal(),
        plot_explain_2_heteroscedastic_and_dgj(),
        plot_explain_3_length_and_lame(),
        plot_explain_4_monolithic_waterfall(),
    ]
    for p in paths:
        print(f"[plot_method_explainers] Generated: {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
