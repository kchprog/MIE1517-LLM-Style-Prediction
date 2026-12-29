"""
Rigorous Apples-to-Apples Statistical Evaluation: MoE Gating vs. Monolithic Analytical Discriminants
(Paired Prompt-Block Bootstrap `B = 2,000`, Within-Prompt 153-Pair Swap Signal vs. Bias,
Gold-Group Assignment Ceilings, and Identical Structured Decoding Audit).

Evaluates four orthogonal hypotheses on BOTH `va25` (38 prompts, `N = 684`) and strictly frozen
one-shot `te20` (31 prompts, `N = 558`, ZERO tuning or threshold selection on `te20`!):
  (A) Pure Single-Space / Multi-View Monolithic Analytical Discriminants (0 MoE gates, 0 neural heads)
  (B) Transparent Constant-Scalar Generative Log-Odds Addition (0 input-conditioned routing gates)
  (C) Learned Input-Conditioned MoE Gating & Internal SparseMoE-6 Neural Heads
  (D) Identical Structured Decoding (`Raw Independent Argmax` vs. `Slack-Sinkhorn OT` vs.
      `LAME Prompt-Shadow Repulsion`), testing whether MoE entropy-smoothing helps or hurts
      downstream transductive assignment!

Outputs:
  1. `results/vox_v2_final/moe_vs_monolithic_ablation.json`
  2. `results/figures/interpretability/eval_1_moe_vs_monolithic_bootstrap.png` (`dpi=220`,
     mirrored to `C:\\Users\\chenk\\.gemini\\antigravity\\brain\\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\\`)
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ntl_ext.conditional_choice_fisher import run_conditional_choice_fisher_unit_tests
from ntl_ext.config_data import get_labs, make_split_55_25_20, score_predictions
from ntl_ext.structural_markov_fingerprint import (
    SingleScalarGenerativeBayesFuser,
    UnifiedStructuralMarkovClassifier,
)
from ntl_ext.transductive_competition import (
    LAMEGraphRefiner,
    SlackSinkhornBalancedDecoder,
    build_prompt_repulsion_graph,
    build_sparse_affinity_graph,
)

# ── Paths & Publication Aesthetic Constants ──────────────────────────────────

DPI = 220
DEFAULT_TRAIN_CSV = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv"
ARTIFACT_MIRROR_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92"
DEFAULT_RES_DIR = os.path.join(_REPO_ROOT, "results", "vox_v2_final")
FIG_DIR = os.path.join(_REPO_ROOT, "results", "figures", "interpretability")
FIG_FILENAME = "eval_1_moe_vs_monolithic_bootstrap.png"
OUT_JSON_FILENAME = "moe_vs_monolithic_ablation.json"

N_BOOTSTRAPS = 2000
BOOT_SEED = 20261226

BG_CANVAS = "#FAFAFC"
BG_PANEL = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

COLOR_MONO = "#1D4ED8"       # Royal blue — Pure Monolithic (0 MoE)
COLOR_GEN_ADD = "#059669"    # Emerald — Constant-Scalar Generative Addition (0 Gates)
COLOR_STATIC = "#0D9488"     # Teal — Static Temp-Calibrated Blend (0 Gates)
COLOR_MOE_ROUTER = "#D97706" # Amber/Orange — Learned Input-Conditioned VoxMoERouter
COLOR_SPARSE_MOE = "#DC2626" # Crimson — Internal SparseMoE-6 Neural Head
COLOR_META4B = "#7C3AED"     # Violet — 4-Backbone Meta-Fusion


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_DARK,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.3,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "axes.grid": False,
        }
    )


def _norm_probs(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(P, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=1.0 / max(arr.shape[1], 1), posinf=1.0, neginf=eps)
    arr = np.clip(arr, eps, None)
    arr /= np.maximum(arr.sum(axis=1, keepdims=True), eps)
    return arr


def _safe_load_npz_probs(path: str, keys: Sequence[str]) -> Dict[str, np.ndarray]:
    """Load numeric float32 probability arrays without unpickling NumPy 2.x object arrays."""
    out: Dict[str, np.ndarray] = {}
    if not os.path.exists(path):
        return out
    with np.load(path, allow_pickle=False) as d:
        avail = set(d.files)
        for k in keys:
            if k in avail:
                out[k] = _norm_probs(d[k]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized Exact Subset-DP Permanent Posterior Marginals (18 x 18)
# ---------------------------------------------------------------------------


class _ExactPermanent18Evaluator:
    """
    Precomputes bitmask popcount layers for `C = 18` (`2^18 = 262,144` states) once in ~0.12s,
    enabling exact Bayesian permutation posterior marginals:
        P(y_i = c | X_p) = W_{i,c} * perm(W_{-i,-c}) / perm(W)
    in ~8 ms per complete 18-model prompt block in log-domain (`float64`, zero overflow).
    """

    def __init__(self, n_classes: int = 18) -> None:
        self.C = int(n_classes)
        n_masks = 1 << self.C
        # Popcount via bitwise decomposition
        masks = np.arange(n_masks, dtype=np.int32)
        pc = np.zeros(n_masks, dtype=np.int8)
        tmp = masks.copy()
        for _ in range(self.C):
            pc += (tmp & 1).astype(np.int8)
            tmp >>= 1

        self.layer_masks: List[np.ndarray] = []
        self.step_src_local: List[List[np.ndarray]] = []
        self.step_dst_local: List[List[np.ndarray]] = []
        mask_to_local = np.zeros(n_masks, dtype=np.int32)

        for k in range(self.C + 1):
            lm = np.where(pc == k)[0].astype(np.int32)
            self.layer_masks.append(lm)
            mask_to_local[lm] = np.arange(len(lm), dtype=np.int32)

        for k in range(self.C):
            lm = self.layer_masks[k]
            srcs_k: List[np.ndarray] = []
            dsts_k: List[np.ndarray] = []
            for c in range(self.C):
                bit = np.int32(1 << c)
                avail = (lm & bit) == 0
                src_loc = np.where(avail)[0].astype(np.int32)
                nxt_masks = lm[src_loc] | bit
                dst_loc = mask_to_local[nxt_masks]
                srcs_k.append(src_loc)
                dsts_k.append(dst_loc)
            self.step_src_local.append(srcs_k)
            self.step_dst_local.append(dsts_k)

    def exact_posterior_marginals_batch(self, log_W_batch: np.ndarray) -> np.ndarray:
        """
        Given `log_W_batch` of shape `(P, 18, 18)` across `P` complete 18-model prompts,
        compute exact `P(y_i = c | X_p) = W_{i,c} perm(W_{-i,-c}) / perm(W)` simultaneously
        for all `P` prompts (~3 ms/prompt on CPU, zero underflow/overflow).
        """
        C = self.C
        L = np.asarray(log_W_batch, dtype=np.float64)
        P = L.shape[0]
        assert L.shape == (P, C, C)
        L = L - np.max(L, axis=2, keepdims=True)
        W = np.exp(np.clip(L, -700.0, 0.0))  # (P, C, C)

        fwd: List[np.ndarray] = [np.zeros((len(self.layer_masks[k]), P), dtype=np.float64) for k in range(C + 1)]
        fwd[0][0, :] = 1.0
        scales = np.ones((C, P), dtype=np.float64)

        for k in range(C):
            fk = fwd[k]
            out_next = np.zeros((len(self.layer_masks[k + 1]), P), dtype=np.float64)
            srcs_k = self.step_src_local[k]
            dsts_k = self.step_dst_local[k]
            for c in range(C):
                w_kc = W[:, k, c]  # (P,)
                out_next[dsts_k[c]] += fk[srcs_k[c]] * w_kc[None, :]
            sc = np.max(out_next, axis=0)
            sc = np.where(sc > 0.0, sc, 1.0)
            scales[k] = sc
            fwd[k + 1] = out_next / sc[None, :]

        bwd_cur = np.ones((1, P), dtype=np.float64)
        marginals = np.zeros((P, C, C), dtype=np.float64)

        for k in range(C - 1, -1, -1):
            fk = fwd[k]
            bwd_scaled = bwd_cur / scales[k][None, :]
            out_prev = np.zeros((len(self.layer_masks[k]), P), dtype=np.float64)
            srcs_k = self.step_src_local[k]
            dsts_k = self.step_dst_local[k]
            for c in range(C):
                w_kc = W[:, k, c]
                term = bwd_scaled[dsts_k[c]] * w_kc[None, :]
                marginals[:, k, c] = np.sum(fk[srcs_k[c]] * term, axis=0)
                out_prev[srcs_k[c]] += term
            bwd_cur = out_prev

        row_sums = marginals.sum(axis=2, keepdims=True)
        marginals = np.where(row_sums > 0.0, marginals / np.maximum(row_sums, 1e-300), 1.0 / float(C))
        return marginals

    def exact_posterior_marginals(self, log_W: np.ndarray) -> np.ndarray:
        return self.exact_posterior_marginals_batch(np.asarray(log_W, dtype=np.float64)[None, :, :])[0]


# ---------------------------------------------------------------------------
# Comprehensive Per-Split Point, Swap, Signal-vs-Bias, Ceiling & Calibration
# ---------------------------------------------------------------------------


def compute_calibration_ece(
    y_int: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute Top-1 Expected Calibration Error (ECE), Brier score, mean predictive
    Shannon entropy `H(p)`, and quantile-balanced reliability diagram coordinates.
    """
    P = _norm_probs(probs)
    N, C = P.shape
    conf = np.max(P, axis=1)
    pred = np.argmax(P, axis=1)
    acc = (pred == y_int).astype(np.float64)

    # Equal-width 15-bin ECE (standard Guo et al. 2017 definition)
    edges_eq = np.linspace(0.0, 1.0, 16)
    ece_15 = 0.0
    for b in range(15):
        lo, hi = edges_eq[b], edges_eq[b + 1]
        m = (conf >= lo) & (conf <= hi if b == 14 else conf < hi)
        if np.any(m):
            ece_15 += (float(np.sum(m)) / float(N)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))

    # Quantile-balanced bins for smooth, high-count reliability curves
    q_edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
    q_edges[0] = -1e-9
    q_edges[-1] = 1.0 + 1e-9
    bin_conf, bin_acc, bin_cnt = [], [], []
    ece_q = 0.0
    for b in range(n_bins):
        m = (conf > q_edges[b]) & (conf <= q_edges[b + 1])
        if np.any(m):
            mc = float(np.mean(conf[m]))
            ma = float(np.mean(acc[m]))
            cnt = int(np.sum(m))
            bin_conf.append(mc)
            bin_acc.append(ma)
            bin_cnt.append(cnt)
            ece_q += (float(cnt) / float(N)) * abs(ma - mc)

    one_hot = np.zeros((N, C), dtype=np.float64)
    one_hot[np.arange(N), y_int] = 1.0
    brier = float(np.mean(np.sum((P - one_hot) ** 2, axis=1)))
    entropy_nats = float(np.mean(-np.sum(P * np.log(np.clip(P, 1e-15, 1.0)), axis=1)))

    return {
        "ece_15bin": float(ece_15),
        "ece_quantile_10bin": float(ece_q),
        "brier_score": brier,
        "mean_entropy_nats": entropy_nats,
        "mean_top1_confidence": float(np.mean(conf)),
        "reliability_bins": {
            "mean_conf": bin_conf,
            "emp_acc": bin_acc,
            "counts": bin_cnt,
        },
    }


def compute_within_prompt_swap_and_ceilings(
    y_int: np.ndarray,
    prompt_ids: np.ndarray,
    probs: np.ndarray,
    cls_labs: np.ndarray,
    perm_eval: Optional[_ExactPermanent18Evaluator] = None,
) -> Dict[str, Any]:
    """
    Compute Codex Sec. 4 Within-Prompt 153-Pair Swap Accuracy, Signal `D_p` vs.
    Prompt Bias `|B_p|` decomposition (stratified by intra-lab siblings vs. cross-lab),
    and Gold Prompt-Group Assignment Ceilings (Hungarian MAP + Exact Permanent Marginals).
    """
    P = _norm_probs(probs)
    N, C = P.shape
    log_P = np.log(np.clip(P, 1e-12, 1.0))

    uniq_p = np.unique(prompt_ids)
    n_prompts = len(uniq_p)

    # Build (n_prompts, C) lookup of row index per (prompt, class), -1 if missing
    p_cls_row = np.full((n_prompts, C), -1, dtype=np.int32)
    p_to_idx = {p: pi for pi, p in enumerate(uniq_p)}
    for r_i in range(N):
        p_cls_row[p_to_idx[prompt_ids[r_i]], int(y_int[r_i])] = r_i

    # 1. All 153 pairs (a < b) swap statistics:
    #    d_{ab}(x) = s_a(x) - s_b(x)
    #    D_{p,ab} = 0.5 * (d_{ab}(x_{pa}) - d_{ab}(x_{pb}))
    #    B_{p,ab} = 0.5 * (d_{ab}(x_{pa}) + d_{ab}(x_{pb}))
    pair_records: List[Dict[str, Any]] = []
    prompt_swap_wins_all = np.zeros(n_prompts, dtype=np.float64)
    prompt_swap_tot_all = np.zeros(n_prompts, dtype=np.float64)
    prompt_swap_wins_intra = np.zeros(n_prompts, dtype=np.float64)
    prompt_swap_tot_intra = np.zeros(n_prompts, dtype=np.float64)
    prompt_swap_wins_cross = np.zeros(n_prompts, dtype=np.float64)
    prompt_swap_tot_cross = np.zeros(n_prompts, dtype=np.float64)

    all_Dp_vals: List[float] = []
    all_absBp_vals: List[float] = []
    intra_Dp_vals: List[float] = []
    intra_absBp_vals: List[float] = []
    cross_Dp_vals: List[float] = []
    cross_absBp_vals: List[float] = []
    n_bias_overrides = 0
    n_total_pair_instances = 0

    for a in range(C):
        for b in range(a + 1, C):
            ra = p_cls_row[:, a]
            rb = p_cls_row[:, b]
            valid = (ra >= 0) & (rb >= 0)
            if not np.any(valid):
                continue
            p_sub = np.where(valid)[0]
            ra_v = ra[valid]
            rb_v = rb[valid]

            d_xa = log_P[ra_v, a] - log_P[ra_v, b]
            d_xb = log_P[rb_v, a] - log_P[rb_v, b]
            Dp = 0.5 * (d_xa - d_xb)
            Bp = 0.5 * (d_xa + d_xb)
            abs_Bp = np.abs(Bp)

            wins = (Dp > 0.0).astype(np.float64) + 0.5 * (Dp == 0.0).astype(np.float64)
            overrides = (Dp > 0.0) & (abs_Bp > Dp)
            n_bias_overrides += int(np.sum(overrides))
            n_total_pair_instances += len(Dp)

            same_lab = str(cls_labs[a]) == str(cls_labs[b])
            prompt_swap_wins_all[p_sub] += wins
            prompt_swap_tot_all[p_sub] += 1.0
            if same_lab:
                prompt_swap_wins_intra[p_sub] += wins
                prompt_swap_tot_intra[p_sub] += 1.0
                intra_Dp_vals.extend(Dp.tolist())
                intra_absBp_vals.extend(abs_Bp.tolist())
            else:
                prompt_swap_wins_cross[p_sub] += wins
                prompt_swap_tot_cross[p_sub] += 1.0
                cross_Dp_vals.extend(Dp.tolist())
                cross_absBp_vals.extend(abs_Bp.tolist())

            all_Dp_vals.extend(Dp.tolist())
            all_absBp_vals.extend(abs_Bp.tolist())

            pair_records.append(
                {
                    "a": int(a),
                    "b": int(b),
                    "same_lab": bool(same_lab),
                    "swap_acc": float(np.mean(wins)),
                    "mean_Dp": float(np.mean(Dp)),
                    "mean_abs_Bp": float(np.mean(abs_Bp)),
                    "signal_to_bias": float(np.mean(Dp) / max(float(np.mean(abs_Bp)), 1e-9)),
                    "bias_override_rate": float(np.mean(overrides)),
                }
            )

    arr_Dp = np.asarray(all_Dp_vals, dtype=np.float64)
    arr_Bp = np.asarray(all_absBp_vals, dtype=np.float64)

    # 2. Gold Prompt-Group Assignment Ceilings (0 tuning!)
    gold_hung_preds = np.empty(N, dtype=np.int64)
    gold_perm_preds = np.empty(N, dtype=np.int64)
    prompt_hung_correct = np.zeros(n_prompts, dtype=np.float64)
    prompt_perm_correct = np.zeros(n_prompts, dtype=np.float64)
    prompt_row_counts = np.zeros(n_prompts, dtype=np.float64)

    complete_p_indices: List[int] = []
    complete_rows_list: List[np.ndarray] = []
    complete_lp_blocks: List[np.ndarray] = []

    for pi, p_val in enumerate(uniq_p):
        rows = np.where(prompt_ids == p_val)[0]
        prompt_row_counts[pi] = float(len(rows))
        lp_sub = log_P[rows]  # (m_p, C)
        r_ind, c_ind = linear_sum_assignment(-lp_sub)
        pred_h = np.argmax(lp_sub, axis=1)
        pred_h[r_ind] = c_ind
        gold_hung_preds[rows] = pred_h
        prompt_hung_correct[pi] = float(np.sum(pred_h == y_int[rows]))

        if perm_eval is not None and len(rows) == C:
            complete_p_indices.append(pi)
            complete_rows_list.append(rows)
            complete_lp_blocks.append(lp_sub)
        else:
            gold_perm_preds[rows] = pred_h
            prompt_perm_correct[pi] = prompt_hung_correct[pi]

    if perm_eval is not None and complete_lp_blocks:
        margs_batch = perm_eval.exact_posterior_marginals_batch(np.stack(complete_lp_blocks, axis=0))
        for idx_b, pi in enumerate(complete_p_indices):
            rows = complete_rows_list[idx_b]
            pred_pm = np.argmax(margs_batch[idx_b], axis=1)
            gold_perm_preds[rows] = pred_pm
            prompt_perm_correct[pi] = float(np.sum(pred_pm == y_int[rows]))

    gold_hung_bal_acc = float(balanced_accuracy_score(y_int, gold_hung_preds))
    gold_perm_bal_acc = float(balanced_accuracy_score(y_int, gold_perm_preds))

    mean_Dp = float(np.mean(arr_Dp))
    mean_Bp = float(np.mean(arr_Bp))
    std_Dp = float(np.std(arr_Dp))

    return {
        "swap_acc_153_pairs": float(prompt_swap_wins_all.sum() / max(prompt_swap_tot_all.sum(), 1.0)),
        "swap_acc_intra_lab_pairs": float(prompt_swap_wins_intra.sum() / max(prompt_swap_tot_intra.sum(), 1.0)),
        "swap_acc_cross_lab_pairs": float(prompt_swap_wins_cross.sum() / max(prompt_swap_tot_cross.sum(), 1.0)),
        "n_intra_lab_pairs": int(sum(1 for r in pair_records if r["same_lab"])),
        "n_cross_lab_pairs": int(sum(1 for r in pair_records if not r["same_lab"])),
        "mean_Dp_nats": mean_Dp,
        "mean_abs_Bp_nats": mean_Bp,
        "signal_to_bias_ratio": float(mean_Dp / max(mean_Bp, 1e-9)),
        "standardized_swap_z": float(mean_Dp / max(std_Dp, 1e-9)),
        "intra_lab_mean_Dp": float(np.mean(intra_Dp_vals)) if intra_Dp_vals else 0.0,
        "intra_lab_mean_abs_Bp": float(np.mean(intra_absBp_vals)) if intra_absBp_vals else 0.0,
        "intra_lab_signal_to_bias": (
            float(np.mean(intra_Dp_vals) / max(float(np.mean(intra_absBp_vals)), 1e-9))
            if intra_Dp_vals
            else 0.0
        ),
        "cross_lab_mean_Dp": float(np.mean(cross_Dp_vals)) if cross_Dp_vals else 0.0,
        "cross_lab_mean_abs_Bp": float(np.mean(cross_absBp_vals)) if cross_absBp_vals else 0.0,
        "cross_lab_signal_to_bias": (
            float(np.mean(cross_Dp_vals) / max(float(np.mean(cross_absBp_vals)), 1e-9))
            if cross_Dp_vals
            else 0.0
        ),
        "bias_override_rate": float(n_bias_overrides / max(n_total_pair_instances, 1)),
        "gold_group_hungarian_map_bal_acc": gold_hung_bal_acc,
        "gold_group_permanent_marginal_bal_acc": gold_perm_bal_acc,
        "pair_records": pair_records,
        "_prompt_arrays": {
            "swap_wins_all": prompt_swap_wins_all,
            "swap_tot_all": prompt_swap_tot_all,
            "swap_wins_intra": prompt_swap_wins_intra,
            "swap_tot_intra": prompt_swap_tot_intra,
            "swap_wins_cross": prompt_swap_wins_cross,
            "swap_tot_cross": prompt_swap_tot_cross,
            "gold_hung_correct": prompt_hung_correct,
            "gold_perm_correct": prompt_perm_correct,
            "row_counts": prompt_row_counts,
        },
    }


def compute_full_evaluation_pack(
    y_str: np.ndarray,
    y_int: np.ndarray,
    prompt_ids: np.ndarray,
    word_counts: np.ndarray,
    probs: np.ndarray,
    classes: np.ndarray,
    cls_labs: np.ndarray,
    perm_eval: Optional[_ExactPermanent18Evaluator] = None,
) -> Dict[str, Any]:
    """
    Compute complete point metrics, NLL, calibration, stratified `<80w` vs `>=80w` and
    `intra-lab sibling` vs `cross-lab` metrics, plus pre-aggregated prompt tables for
    exact `B = 2,000` vectorized paired prompt-block bootstrap!
    """
    P = _norm_probs(probs)
    N, C = P.shape
    base8 = score_predictions(y_str, P, classes)
    preds = np.argmax(P, axis=1)
    row_nll = -np.log(np.clip(P[np.arange(N), y_int], 1e-12, 1.0))
    nll = float(np.mean(row_nll))

    true_cnts = np.bincount(y_int, minlength=C)
    pred_cnts = np.bincount(preds, minlength=C)
    skew_max = int(np.max(np.abs(pred_cnts - true_cnts)))

    cal = compute_calibration_ece(y_int, P)
    swap_ceil = compute_within_prompt_swap_and_ceilings(y_int, prompt_ids, P, cls_labs, perm_eval=perm_eval)

    # Length strata: short (<80w) vs long (>=80w)
    short_m = word_counts < 80
    long_m = ~short_m

    def _safe_macro_recall(mask: np.ndarray, p_preds: np.ndarray) -> float:
        yt = y_int[mask]
        yp = p_preds[mask]
        present = np.unique(yt)
        if len(present) == 0:
            return float("nan")
        return float(np.mean([np.mean(yp[yt == c] == c) for c in present]))

    short_bal = _safe_macro_recall(short_m, preds)
    long_bal = _safe_macro_recall(long_m, preds)
    short_nll = float(np.mean(row_nll[short_m])) if np.any(short_m) else float("nan")
    long_nll = float(np.mean(row_nll[long_m])) if np.any(long_m) else float("nan")

    # Intra-lab conditional sibling identification vs 6-lab cross-lab identification
    uniq_labs = np.array(sorted(np.unique(cls_labs).tolist()), dtype=object)
    lab2i = {str(lb): i for i, lb in enumerate(uniq_labs)}
    cls_lab_id = np.array([lab2i[str(lb)] for lb in cls_labs], dtype=np.int64)
    y_lab_id = cls_lab_id[y_int]

    # Conditional sibling prediction inside true lab (for multi-model labs with >=2 siblings)
    multi_lab_cls_mask = np.zeros(C, dtype=bool)
    cond_sib_correct = np.zeros(N, dtype=np.float64)
    for li in range(len(uniq_labs)):
        members = np.where(cls_lab_id == li)[0]
        if len(members) >= 2:
            multi_lab_cls_mask[members] = True
            in_lab = np.isin(y_int, members)
            if np.any(in_lab):
                sub_pred = members[np.argmax(P[in_lab][:, members], axis=1)]
                cond_sib_correct[in_lab] = (sub_pred == y_int[in_lab]).astype(np.float64)

    multi_row_mask = multi_lab_cls_mask[y_int]
    intra_sib_cls_recalls = [
        float(np.mean(cond_sib_correct[y_int == c]))
        for c in np.where(multi_lab_cls_mask)[0]
        if np.any(y_int == c)
    ]
    intra_lab_cond_bal_acc = float(np.mean(intra_sib_cls_recalls))

    # Marginalized 6-lab prediction for cross-lab accuracy
    lab_probs = np.column_stack([P[:, cls_lab_id == li].sum(axis=1) for li in range(len(uniq_labs))])
    pred_lab_id = np.argmax(lab_probs, axis=1)

    # ── Pre-aggregate exact per-prompt sufficient tables for O(1) B=2000 Bootstrap ──
    uniq_p = np.unique(prompt_ids)
    n_p = len(uniq_p)
    p2i = {p: idx for idx, p in enumerate(uniq_p)}
    p_idx = np.array([p2i[p] for p in prompt_ids], dtype=np.int64)

    def _build_cls_tables(row_mask: np.ndarray, hit_vec: np.ndarray, n_cat: int, cat_ids: np.ndarray):
        N_pc = np.zeros((n_p, n_cat), dtype=np.float64)
        K_pc = np.zeros((n_p, n_cat), dtype=np.float64)
        idx_r = np.where(row_mask)[0]
        np.add.at(N_pc, (p_idx[idx_r], cat_ids[idx_r]), 1.0)
        np.add.at(K_pc, (p_idx[idx_r], cat_ids[idx_r]), hit_vec[idx_r])
        return N_pc, K_pc

    hit_18 = (preds == y_int).astype(np.float64)
    N_all, K_all = _build_cls_tables(np.ones(N, dtype=bool), hit_18, C, y_int)
    N_short, K_short = _build_cls_tables(short_m, hit_18, C, y_int)
    N_long, K_long = _build_cls_tables(long_m, hit_18, C, y_int)
    N_sib, K_sib = _build_cls_tables(multi_row_mask, cond_sib_correct, C, y_int)
    N_lab6, K_lab6 = _build_cls_tables(
        np.ones(N, dtype=bool),
        (pred_lab_id == y_lab_id).astype(np.float64),
        len(uniq_labs),
        y_lab_id,
    )

    L_nll_all = np.bincount(p_idx, weights=row_nll, minlength=n_p)
    M_cnt_all = np.bincount(p_idx, minlength=n_p).astype(np.float64)
    L_nll_short = np.bincount(p_idx[short_m], weights=row_nll[short_m], minlength=n_p)
    M_cnt_short = np.bincount(p_idx[short_m], minlength=n_p).astype(np.float64)
    L_nll_long = np.bincount(p_idx[long_m], weights=row_nll[long_m], minlength=n_p)
    M_cnt_long = np.bincount(p_idx[long_m], minlength=n_p).astype(np.float64)

    pa = swap_ceil.pop("_prompt_arrays")

    return {
        "point_metrics": {
            "bal_acc": base8["bal_acc"],
            "auroc_ovr": base8["auroc_ovr"],
            "lab_bal_acc": base8["lab_bal_acc"],
            "lab_auroc_ovr": base8["lab_auroc_ovr"],
            "top3": base8["top3"],
            "top5": base8["top5"],
            "nll_cross_entropy": nll,
            "ece_15bin": cal["ece_15bin"],
            "brier_score": cal["brier_score"],
            "mean_entropy_nats": cal["mean_entropy_nats"],
            "mean_top1_confidence": cal["mean_top1_confidence"],
            "attractor_skew_max_abs": skew_max,
            "within_prompt_153pair_swap_acc": swap_ceil["swap_acc_153_pairs"],
            "intra_lab_pair_swap_acc": swap_ceil["swap_acc_intra_lab_pairs"],
            "cross_lab_pair_swap_acc": swap_ceil["swap_acc_cross_lab_pairs"],
            "mean_signal_Dp_nats": swap_ceil["mean_Dp_nats"],
            "mean_abs_bias_Bp_nats": swap_ceil["mean_abs_Bp_nats"],
            "signal_to_bias_ratio": swap_ceil["signal_to_bias_ratio"],
            "standardized_swap_z": swap_ceil["standardized_swap_z"],
            "bias_override_rate": swap_ceil["bias_override_rate"],
            "gold_group_hungarian_ceiling": swap_ceil["gold_group_hungarian_map_bal_acc"],
            "gold_group_permanent_ceiling": swap_ceil["gold_group_permanent_marginal_bal_acc"],
            "short_lt80w_bal_acc": short_bal,
            "short_lt80w_nll": short_nll,
            "long_ge80w_bal_acc": long_bal,
            "long_ge80w_nll": long_nll,
            "intra_lab_sibling_cond_bal_acc": intra_lab_cond_bal_acc,
            "cross_lab_6way_bal_acc": base8["lab_bal_acc"],
        },
        "calibration": cal,
        "swap_and_ceiling_details": swap_ceil,
        "_boot_tables": {
            "N_all": N_all, "K_all": K_all,
            "N_short": N_short, "K_short": K_short,
            "N_long": N_long, "K_long": K_long,
            "N_sib": N_sib[:, multi_lab_cls_mask], "K_sib": K_sib[:, multi_lab_cls_mask],
            "N_lab6": N_lab6, "K_lab6": K_lab6,
            "L_nll_all": L_nll_all, "M_cnt_all": M_cnt_all,
            "L_nll_short": L_nll_short, "M_cnt_short": M_cnt_short,
            "L_nll_long": L_nll_long, "M_cnt_long": M_cnt_long,
            **pa,
        },
    }


# ---------------------------------------------------------------------------
# Exact Vectorized Paired Prompt-Block Bootstrap (`B = 2,000`)
# ---------------------------------------------------------------------------


def make_prompt_bootstrap_weights(n_prompts: int, n_boot: int = N_BOOTSTRAPS, seed: int = BOOT_SEED) -> np.ndarray:
    """
    Generate `(n_boot, n_prompts)` integer prompt-cluster resampling multiplicities.
    Verify on synthetic prompt tables that `W @ K / W @ N` matches explicit concatenated-row
    `balanced_accuracy_score` to `< 1e-15`.
    """
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_prompts, size=(n_boot, n_prompts))
    W = np.zeros((n_boot, n_prompts), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_prompts)
    np.add.at(W, (rows, draws.ravel()), 1.0)
    return W


def _boot_bal_acc_from_tables(W: np.ndarray, N_pc: np.ndarray, K_pc: np.ndarray) -> np.ndarray:
    """Exact macro-recall across present classes for each of `B` prompt-cluster resamples."""
    denom = W @ N_pc  # (B, C_sub)
    numer = W @ K_pc  # (B, C_sub)
    present = denom > 0.0
    recalls = np.where(present, numer / np.maximum(denom, 1.0), 0.0)
    n_pres = np.maximum(present.sum(axis=1), 1)
    return recalls.sum(axis=1) / n_pres


def _summarize_paired_deltas(
    point_m1: float,
    point_m0: float,
    boot_m1: np.ndarray,
    boot_m0: np.ndarray,
    prompt_scores_m1: np.ndarray,
    prompt_scores_m0: np.ndarray,
    valid_prompt_mask: np.ndarray,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """
    Compute paired prompt-block bootstrap delta summary (`M1 - M0`), 95% CI,
    exact two-sided bootstrap p-value, Wilcoxon signed-rank p-value, and per-prompt W/T/L!
    """
    deltas = boot_m1 - boot_m0
    B = len(deltas)
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])

    # Two-sided paired bootstrap p-value testing H0: Delta == 0
    le_zero = float(np.sum(deltas <= 0.0))
    ge_zero = float(np.sum(deltas >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min((le_zero + 1.0) / (B + 1.0), (ge_zero + 1.0) / (B + 1.0))))

    p1 = prompt_scores_m1[valid_prompt_mask]
    p0 = prompt_scores_m0[valid_prompt_mask]
    p_diff = p1 - p0
    eps_tie = 1e-12
    if higher_is_better:
        wins = int(np.sum(p_diff > eps_tie))
        losses = int(np.sum(p_diff < -eps_tie))
    else:
        # For NLL, lower is better: M1 wins when M1 < M0 (p_diff < 0)
        wins = int(np.sum(p_diff < -eps_tie))
        losses = int(np.sum(p_diff > eps_tie))
    ties = int(len(p_diff) - wins - losses)

    nonzero = p_diff[np.abs(p_diff) > eps_tie]
    if len(nonzero) >= 3:
        try:
            wilcox_p = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
        except Exception:
            wilcox_p = p_two_sided
    else:
        wilcox_p = 1.0 if len(nonzero) == 0 else p_two_sided

    return {
        "point_m1": round(float(point_m1), 6),
        "point_m0": round(float(point_m0), 6),
        "point_delta": round(float(point_m1 - point_m0), 6),
        "boot_mean_delta": round(float(np.mean(deltas)), 6),
        "boot_se_delta": round(float(np.std(deltas)), 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "p_value_two_sided": round(p_two_sided, 5),
        "wilcoxon_p_value": round(wilcox_p, 5),
        "prompt_wins_ties_losses": {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "n_prompts": int(len(p_diff)),
        },
    }


def run_paired_prompt_bootstrap_comparison(
    pack_m1: Dict[str, Any],
    pack_m0: Dict[str, Any],
    W_boot: np.ndarray,
) -> Dict[str, Any]:
    """
    Full paired prompt-block bootstrap (`B = 2,000`) comparing `M1` minus `M0` across:
      - Overall `BalAcc`, `NLL`, `153-Pair SwapAcc`, and `Gold-Group Hungarian Ceiling`
      - Stratified `Short (<80w)` vs. `Long (>=80w)` passages
      - Stratified `Intra-Lab Siblings` (conditional sibling BalAcc + intra-lab pair SwapAcc)
        vs. `Cross-Lab` (6-lab BalAcc + cross-lab pair SwapAcc).
    """
    pm1, pm0 = pack_m1["point_metrics"], pack_m0["point_metrics"]
    t1, t0 = pack_m1["_boot_tables"], pack_m0["_boot_tables"]

    def _p_rate(num: np.ndarray, den: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = den > 0
        return np.where(v, num / np.maximum(den, 1.0), 0.0), v

    # 1. Overall BalAcc
    b_bal_1 = _boot_bal_acc_from_tables(W_boot, t1["N_all"], t1["K_all"])
    b_bal_0 = _boot_bal_acc_from_tables(W_boot, t0["N_all"], t0["K_all"])
    pr1_all, val_all = _p_rate(t1["K_all"].sum(axis=1), t1["N_all"].sum(axis=1))
    pr0_all, _ = _p_rate(t0["K_all"].sum(axis=1), t0["N_all"].sum(axis=1))
    overall_bal = _summarize_paired_deltas(
        pm1["bal_acc"], pm0["bal_acc"], b_bal_1, b_bal_0, pr1_all, pr0_all, val_all, higher_is_better=True
    )

    # 2. Overall NLL (lower is better)
    b_nll_1 = (W_boot @ t1["L_nll_all"]) / np.maximum(W_boot @ t1["M_cnt_all"], 1.0)
    b_nll_0 = (W_boot @ t0["L_nll_all"]) / np.maximum(W_boot @ t0["M_cnt_all"], 1.0)
    pn1_all, _ = _p_rate(t1["L_nll_all"], t1["M_cnt_all"])
    pn0_all, _ = _p_rate(t0["L_nll_all"], t0["M_cnt_all"])
    overall_nll = _summarize_paired_deltas(
        pm1["nll_cross_entropy"], pm0["nll_cross_entropy"], b_nll_1, b_nll_0, pn1_all, pn0_all, val_all, higher_is_better=False
    )

    # 3. Short (<80w) vs Long (>=80w) BalAcc
    b_sh_1 = _boot_bal_acc_from_tables(W_boot, t1["N_short"], t1["K_short"])
    b_sh_0 = _boot_bal_acc_from_tables(W_boot, t0["N_short"], t0["K_short"])
    pr1_sh, val_sh = _p_rate(t1["K_short"].sum(axis=1), t1["N_short"].sum(axis=1))
    pr0_sh, _ = _p_rate(t0["K_short"].sum(axis=1), t0["N_short"].sum(axis=1))
    short_bal = _summarize_paired_deltas(
        pm1["short_lt80w_bal_acc"], pm0["short_lt80w_bal_acc"], b_sh_1, b_sh_0, pr1_sh, pr0_sh, val_sh, higher_is_better=True
    )

    b_lg_1 = _boot_bal_acc_from_tables(W_boot, t1["N_long"], t1["K_long"])
    b_lg_0 = _boot_bal_acc_from_tables(W_boot, t0["N_long"], t0["K_long"])
    pr1_lg, val_lg = _p_rate(t1["K_long"].sum(axis=1), t1["N_long"].sum(axis=1))
    pr0_lg, _ = _p_rate(t0["K_long"].sum(axis=1), t0["N_long"].sum(axis=1))
    long_bal = _summarize_paired_deltas(
        pm1["long_ge80w_bal_acc"], pm0["long_ge80w_bal_acc"], b_lg_1, b_lg_0, pr1_lg, pr0_lg, val_lg, higher_is_better=True
    )

    # 4. Intra-Lab Siblings vs Cross-Lab (Conditional BalAcc & Pairwise SwapAcc)
    b_sib_1 = _boot_bal_acc_from_tables(W_boot, t1["N_sib"], t1["K_sib"])
    b_sib_0 = _boot_bal_acc_from_tables(W_boot, t0["N_sib"], t0["K_sib"])
    pr1_sib, val_sib = _p_rate(t1["K_sib"].sum(axis=1), t1["N_sib"].sum(axis=1))
    pr0_sib, _ = _p_rate(t0["K_sib"].sum(axis=1), t0["N_sib"].sum(axis=1))
    intra_sib_bal = _summarize_paired_deltas(
        pm1["intra_lab_sibling_cond_bal_acc"],
        pm0["intra_lab_sibling_cond_bal_acc"],
        b_sib_1,
        b_sib_0,
        pr1_sib,
        pr0_sib,
        val_sib,
        higher_is_better=True,
    )

    b_lab_1 = _boot_bal_acc_from_tables(W_boot, t1["N_lab6"], t1["K_lab6"])
    b_lab_0 = _boot_bal_acc_from_tables(W_boot, t0["N_lab6"], t0["K_lab6"])
    pr1_lab, val_lab = _p_rate(t1["K_lab6"].sum(axis=1), t1["N_lab6"].sum(axis=1))
    pr0_lab, _ = _p_rate(t0["K_lab6"].sum(axis=1), t0["N_lab6"].sum(axis=1))
    cross_lab_bal = _summarize_paired_deltas(
        pm1["cross_lab_6way_bal_acc"],
        pm0["cross_lab_6way_bal_acc"],
        b_lab_1,
        b_lab_0,
        pr1_lab,
        pr0_lab,
        val_lab,
        higher_is_better=True,
    )

    # 5. Swap Accuracies (All 153 pairs, Intra-Lab pairs, Cross-Lab pairs) & Gold Ceiling
    b_sw_1 = (W_boot @ t1["swap_wins_all"]) / np.maximum(W_boot @ t1["swap_tot_all"], 1.0)
    b_sw_0 = (W_boot @ t0["swap_wins_all"]) / np.maximum(W_boot @ t0["swap_tot_all"], 1.0)
    psw1, v_sw = _p_rate(t1["swap_wins_all"], t1["swap_tot_all"])
    psw0, _ = _p_rate(t0["swap_wins_all"], t0["swap_tot_all"])
    swap_153 = _summarize_paired_deltas(
        pm1["within_prompt_153pair_swap_acc"],
        pm0["within_prompt_153pair_swap_acc"],
        b_sw_1,
        b_sw_0,
        psw1,
        psw0,
        v_sw,
        higher_is_better=True,
    )

    b_swi_1 = (W_boot @ t1["swap_wins_intra"]) / np.maximum(W_boot @ t1["swap_tot_intra"], 1.0)
    b_swi_0 = (W_boot @ t0["swap_wins_intra"]) / np.maximum(W_boot @ t0["swap_tot_intra"], 1.0)
    pswi1, v_swi = _p_rate(t1["swap_wins_intra"], t1["swap_tot_intra"])
    pswi0, _ = _p_rate(t0["swap_wins_intra"], t0["swap_tot_intra"])
    swap_intra = _summarize_paired_deltas(
        pm1["intra_lab_pair_swap_acc"],
        pm0["intra_lab_pair_swap_acc"],
        b_swi_1,
        b_swi_0,
        pswi1,
        pswi0,
        v_swi,
        higher_is_better=True,
    )

    b_swc_1 = (W_boot @ t1["swap_wins_cross"]) / np.maximum(W_boot @ t1["swap_tot_cross"], 1.0)
    b_swc_0 = (W_boot @ t0["swap_wins_cross"]) / np.maximum(W_boot @ t0["swap_tot_cross"], 1.0)
    pswc1, v_swc = _p_rate(t1["swap_wins_cross"], t1["swap_tot_cross"])
    pswc0, _ = _p_rate(t0["swap_wins_cross"], t0["swap_tot_cross"])
    swap_cross = _summarize_paired_deltas(
        pm1["cross_lab_pair_swap_acc"],
        pm0["cross_lab_pair_swap_acc"],
        b_swc_1,
        b_swc_0,
        pswc1,
        pswc0,
        v_swc,
        higher_is_better=True,
    )

    b_gh_1 = (W_boot @ t1["gold_hung_correct"]) / np.maximum(W_boot @ t1["row_counts"], 1.0)
    b_gh_0 = (W_boot @ t0["gold_hung_correct"]) / np.maximum(W_boot @ t0["row_counts"], 1.0)
    pgh1, v_gh = _p_rate(t1["gold_hung_correct"], t1["row_counts"])
    pgh0, _ = _p_rate(t0["gold_hung_correct"], t0["row_counts"])
    gold_ceiling = _summarize_paired_deltas(
        pm1["gold_group_hungarian_ceiling"],
        pm0["gold_group_hungarian_ceiling"],
        b_gh_1,
        b_gh_0,
        pgh1,
        pgh0,
        v_gh,
        higher_is_better=True,
    )

    return {
        "delta_bal_acc": overall_bal,
        "delta_nll": overall_nll,
        "delta_swap_153pair": swap_153,
        "delta_gold_hungarian_ceiling": gold_ceiling,
        "stratified_length": {
            "short_lt80w_bal_acc": short_bal,
            "long_ge80w_bal_acc": long_bal,
        },
        "stratified_lab_structure": {
            "intra_lab_sibling_cond_bal_acc": intra_sib_bal,
            "cross_lab_6way_bal_acc": cross_lab_bal,
            "intra_lab_pair_swap_acc": swap_intra,
            "cross_lab_pair_swap_acc": swap_cross,
        },
    }


# ---------------------------------------------------------------------------
# Leak-Free Prompt-CV Multi-Stream Log-Blend & Identical Structured Decoding
# ---------------------------------------------------------------------------


def _log_blend_probs(probs_list: Sequence[np.ndarray], weights: np.ndarray, temp: float = 1.0) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w /= max(float(w.sum()), 1e-12)
    lg = np.zeros_like(probs_list[0], dtype=np.float64)
    for wi, p in zip(w, probs_list):
        if wi > 0.0:
            lg += wi * np.log(np.clip(_norm_probs(p), 1e-9, 1.0))
    lg /= max(float(temp), 1e-3)
    lg -= logsumexp(lg, axis=1, keepdims=True)
    return np.exp(lg).astype(np.float32)


def fit_prompt_oof_log_blend(
    pvas: Sequence[np.ndarray],
    ptes: Sequence[np.ndarray],
    y_va_int: np.ndarray,
    pids_va: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Fit simplex log-blend weights + temperature strictly via 5-fold prompt-grouped CV
    inside `va25` (zero prompt leakage on `va25` OOF, zero `te20` access!).
    """
    M = len(pvas)
    gkf = GroupKFold(n_splits=5)
    oof_va = np.zeros_like(pvas[0], dtype=np.float32)
    fold_ws = []
    fold_ts = []

    for tr_f, ho_f in gkf.split(pvas[0], y_va_int, groups=pids_va):
        sub_tr = [p[tr_f] for p in pvas]
        y_sub = y_va_int[tr_f]

        def _obj(theta: np.ndarray) -> float:
            lw = np.concatenate([[0.0], theta[: M - 1]])
            lw -= lw.max()
            w = np.exp(lw)
            w /= w.sum()
            t_val = float(np.exp(np.clip(theta[M - 1], -1.2, 1.2)))
            pb = _log_blend_probs(sub_tr, w, temp=t_val)
            nll = -float(np.mean(np.log(np.clip(pb[np.arange(len(y_sub)), y_sub], 1e-9, 1.0))))
            return nll + 2e-3 * float(np.sum(theta ** 2))

        res = minimize(_obj, np.zeros(M, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 500})
        lw = np.concatenate([[0.0], res.x[: M - 1]])
        lw -= lw.max()
        w_f = np.exp(lw)
        w_f /= w_f.sum()
        t_f = float(np.exp(np.clip(res.x[M - 1], -1.2, 1.2)))
        fold_ws.append(w_f)
        fold_ts.append(t_f)
        oof_va[ho_f] = _log_blend_probs([p[ho_f] for p in pvas], w_f, temp=t_f)

    w_mean = np.mean(np.vstack(fold_ws), axis=0)
    w_mean /= w_mean.sum()
    t_mean = float(np.mean(fold_ts))
    p_te_out = _log_blend_probs(ptes, w_mean, temp=t_mean)
    return oof_va, p_te_out, {"mean_weights": [round(float(x), 4) for x in w_mean], "mean_temp": round(t_mean, 4)}


def apply_identical_structured_decodings(
    p_va_raw: np.ndarray,
    p_te_raw: np.ndarray,
    y_va_str: np.ndarray,
    pids_va: np.ndarray,
    classes: np.ndarray,
    texts_va: Sequence[str],
    W_rep_va_folds: Sequence[Any],
    W_rep_te: Any,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """
    Apply identical 100% label-free structured decoding to `(p_va_raw, p_te_raw)`:
      1. `raw_argmax`: unmodified posterior probabilities
      2. `slack_sinkhorn_ot`: exact leave-one-prompt-fold-out CV on `va25`, consensus median once on `te20`
      3. `lame_prompt_repulsion_ot`: exact leave-one-prompt-fold-out CV on `va25` using precomputed
         per-fold `W_rep` (zero repeated TfidfVectorizer calls!), consensus median once on `te20`.
    """
    _ = texts_va
    gkf = GroupKFold(n_splits=5)
    ho_folds = [ho_f for _, ho_f in gkf.split(p_va_raw, y_va_str, groups=pids_va)]
    n_f = len(ho_folds)

    # ── 1. Exact Leave-One-Fold-Out Slack-Sinkhorn OT ──
    ss_cfgs = [
        (tau, rho, btol)
        for tau in (0.20, 0.35, 0.50)
        for rho in (2.5, 8.0, np.inf)
        for btol in (0.0, 0.10)
    ]
    ss_q_grid: List[List[np.ndarray]] = []
    ss_sc_mat = np.zeros((len(ss_cfgs), n_f), dtype=np.float64)
    for ci, (tau, rho, btol) in enumerate(ss_cfgs):
        dec = SlackSinkhornBalancedDecoder(tau=tau, rho=rho, box_tol=btol, n_iters=25, tol=1e-6)
        qf_list = []
        for fi, ho_f in enumerate(ho_folds):
            qf = dec.transform(p_va_raw[ho_f])
            qf_list.append(qf)
            ss_sc_mat[ci, fi] = float(balanced_accuracy_score(y_va_str[ho_f], classes[qf.argmax(axis=1)]))
        ss_q_grid.append(qf_list)

    oof_ss = np.zeros_like(p_va_raw, dtype=np.float32)
    ss_params: List[Tuple[float, float, float]] = []
    for fi, ho_f in enumerate(ho_folds):
        tr_mask = [j for j in range(n_f) if j != fi]
        best_ci = int(np.argmax(ss_sc_mat[:, tr_mask].mean(axis=1)))
        oof_ss[ho_f] = ss_q_grid[best_ci][fi]
        ss_params.append(ss_cfgs[best_ci])

    # ── 2. Exact Leave-One-Fold-Out LAME + Unsupervised Prompt-Shadow Repulsion ──
    W_attr_folds = [
        build_sparse_affinity_graph(p_va_raw[ho_f], k=15, metric="clr_cosine", min_sim=0.30)
        for ho_f in ho_folds
    ]
    lame_cfgs = [
        (alpha, beta, tau, rho)
        for alpha in (0.0, 0.20)
        for beta in (2.0, 4.5, 6.5)
        for tau in (0.30, 0.40)
        for rho in (12.0, np.inf)
    ]
    lame_sc_mat = np.zeros((len(lame_cfgs), n_f), dtype=np.float64)
    for ci, (alpha, beta, tau, rho) in enumerate(lame_cfgs):
        cand_fast = LAMEGraphRefiner(
            alpha=alpha,
            beta_rep=beta,
            tau=tau,
            rho=rho,
            affinity_metric="clr_cosine",
            min_voice_sim=0.30,
            min_topic_sim=0.08,
            k_repulsion=18,
            n_mm_iters=6,
            n_sinkhorn_iters=14,
            tol=2e-4,
            use_sinkhorn=True,
        )
        for fi, ho_f in enumerate(ho_folds):
            qf = cand_fast.transform(p_va_raw[ho_f], W_attr=W_attr_folds[fi], W_rep=W_rep_va_folds[fi])
            lame_sc_mat[ci, fi] = float(balanced_accuracy_score(y_va_str[ho_f], classes[qf.argmax(axis=1)]))

    oof_lame = np.zeros_like(p_va_raw, dtype=np.float32)
    lame_params: List[Tuple[float, float, float, float]] = []
    for fi, ho_f in enumerate(ho_folds):
        tr_mask = [j for j in range(n_f) if j != fi]
        best_ci = int(np.argmax(lame_sc_mat[:, tr_mask].mean(axis=1)))
        ba, bb, bt, br = lame_cfgs[best_ci]
        lame_params.append((ba, bb, bt, br))
        oof_lame[ho_f] = LAMEGraphRefiner(
            alpha=ba,
            beta_rep=bb,
            tau=bt,
            rho=br,
            affinity_metric="clr_cosine",
            min_voice_sim=0.30,
            min_topic_sim=0.08,
            k_repulsion=18,
            n_mm_iters=14,
            n_sinkhorn_iters=25,
            use_sinkhorn=True,
        ).transform(p_va_raw[ho_f], W_attr=W_attr_folds[fi], W_rep=W_rep_va_folds[fi])

    def _med_fin(vals: Sequence[float], default_inf: float = np.inf) -> float:
        fin = [v for v in vals if np.isfinite(v)]
        return default_inf if len(fin) <= len(vals) // 2 else float(np.median(fin))

    cons_ss = SlackSinkhornBalancedDecoder(
        tau=float(np.median([x[0] for x in ss_params])),
        rho=_med_fin([x[1] for x in ss_params], default_inf=8.0),
        box_tol=float(np.median([x[2] for x in ss_params])),
        blend=1.0,
    )
    pte_ss = cons_ss.transform(p_te_raw)

    cons_lame = LAMEGraphRefiner(
        alpha=float(np.median([x[0] for x in lame_params])),
        beta_rep=float(np.median([x[1] for x in lame_params])),
        tau=float(np.median([x[2] for x in lame_params])),
        rho=_med_fin([x[3] for x in lame_params], default_inf=12.0),
        affinity_metric="clr_cosine",
        min_voice_sim=0.30,
        min_topic_sim=0.08,
        k_repulsion=18,
        n_mm_iters=14,
        n_sinkhorn_iters=25,
        use_sinkhorn=True,
    )
    pte_lame = cons_lame.transform(p_te_raw, W_rep=W_rep_te)

    return {
        "raw_argmax": (p_va_raw.astype(np.float32), p_te_raw.astype(np.float32), {}),
        "slack_sinkhorn_ot": (
            oof_ss,
            pte_ss,
            {
                "tau": cons_ss.tau,
                "rho": "inf" if np.isinf(cons_ss.rho) else cons_ss.rho,
                "box_tol": cons_ss.box_tol,
            },
        ),
        "lame_prompt_repulsion_ot": (
            oof_lame,
            pte_lame,
            {
                "alpha": cons_lame.alpha,
                "beta_rep": cons_lame.beta_rep,
                "tau": cons_lame.tau,
                "rho": "inf" if np.isinf(cons_lame.rho) else cons_lame.rho,
            },
        ),
    }


# ---------------------------------------------------------------------------
# High-DPI Publication Figure (`eval_1_moe_vs_monolithic_bootstrap.png`)
# ---------------------------------------------------------------------------


def render_moe_vs_monolithic_figure(
    eval_grid: Dict[str, Dict[str, Dict[str, Any]]],
    boot_vs_mono: Dict[str, Dict[str, Dict[str, Any]]],
    boot_moe_vs_static: Dict[str, Dict[str, Any]],
    primary_source_label: str,
    markov_gamma: float,
    out_path: str,
) -> None:
    """
    Render `eval_1_moe_vs_monolithic_bootstrap.png` (`dpi = 220`, zero overlapping labels):
      - Panel A (Left & Top-Right): Paired Prompt-Block Bootstrap (`B = 2,000`) 95% CIs
        for `Delta BalAcc (pp)` and `Delta NLL (nats)` relative to Monolithic Compact2L
        across `Raw Argmax` and `LAME-OT Decoding` on `va25` (38 prompts) & `te20` (31 prompts).
      - Panel B (Bottom-Left & Bottom-Right): Within-Prompt 153-Pair Swap Signal `D_p` vs.
        Prompt Bias `|B_p|` scatter/diagnostic AND Calibration Reliability Diagram comparing
        Pure Monolithic vs. Constant-Scalar Generative Addition vs. Learned MoE Router!
    """
    _configure_style()
    fig = plt.figure(figsize=(17.6, 10.2), dpi=DPI)
    fig.patch.set_facecolor(BG_CANVAS)

    fig.suptitle(
        f"Does MoE Cap Performance? Paired Prompt-Block Bootstrap (B = {N_BOOTSTRAPS:,}) & Structured-Decoding Audit",
        fontsize=13.4,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.976,
    )
    fig.text(
        0.5,
        0.946,
        f"Primary Archive: {primary_source_label} | Apples-to-apples evaluation on va25 (38 prompts, N=684) & frozen one-shot te20 (31 prompts, N=558; 0 te20 tuning)",
        fontsize=9.2,
        color=TEXT_MUTED,
        ha="center",
    )

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.12, 1.02],
        height_ratios=[1.12, 1.0],
        left=0.165,
        right=0.968,
        top=0.898,
        bottom=0.072,
        wspace=0.22,
        hspace=0.27,
    )

    # Core mechanisms compared against Monolithic Compact2L (0 MoE)
    comp_specs = [
        ("A2_Monolithic_FullMultiView", "(A) MultiView PLDA\n(0 MoE, 0 Neural)", "MultiView\n(0 MoE)", COLOR_MONO),
        ("B1_Compact2L_plus_1Scalar_Markov", f"(B) Compact2L + γ·Markov\n(1 Scalar γ*={markov_gamma:.2f}, 0 MoE)", "+γ·Markov\n(1 Scalar)", COLOR_GEN_ADD),
        ("B2_Static_TempCalibrated_Blend", "(B) Static Temp Blend\n(0 Routing Gates)", "StaticBlend\n(0 Gates)", COLOR_STATIC),
        ("B3_MultiBackbone_Analytical_0MoE", "(B) 3-Backbone Analytical\n+ Markov (0 MoE Gates)", "3B-Analyt\n(0 MoE)", "#0284C7"),
        ("C1_Internal_SparseMoE6_SupCon", "(C) Internal SparseMoE-6\n(6-Expert Neural Head)", "SparseMoE-6\n(Neural)", COLOR_SPARSE_MOE),
        ("C2_Learned_VoxMoERouter", "(C) VoxMoERouter\n(Input-Conditioned Gates)", "VoxRouter\n(MoE Gates)", COLOR_MOE_ROUTER),
        ("C3_FourBackbone_MoE_MetaFusion", "(C) 4-Backbone Meta-MoE\n(8B+4B+Style+1.7B)", "4B Meta-MoE\n(16 Gates)", COLOR_META4B),
    ]
    comp_specs = [s for s in comp_specs if s[0] in boot_vs_mono["raw_argmax"]]
    n_rows = len(comp_specs)

    # ── Panel A1 (Top-Left): Paired Prompt-Block Bootstrap 95% CI — Delta BalAcc (pp) ──
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a1.axvline(0.0, color="#475569", linestyle="--", linewidth=1.3, zorder=2)

    series_cfg = [
        ("va", "raw_argmax", -0.27, "o", "va25 Raw Argmax (38p)"),
        ("te", "raw_argmax", -0.09, "s", "te20 Raw Argmax (31p, Frozen)"),
        ("va", "lame_prompt_repulsion_ot", +0.09, "^", "va25 LAME-OT (5F Prompt-OOF)"),
        ("te", "lame_prompt_repulsion_ot", +0.27, "D", "te20 LAME-OT (Frozen One-Shot)"),
    ]
    series_colors = {
        ("va", "raw_argmax"): "#1D4ED8",
        ("te", "raw_argmax"): "#60A5FA",
        ("va", "lame_prompt_repulsion_ot"): "#059669",
        ("te", "lame_prompt_repulsion_ot"): "#D97706",
    }

    y_base = np.arange(n_rows)[::-1].astype(np.float64)
    all_x_a1: List[float] = [-2.0, 2.0]

    for sp_key, dec_key, dy, marker, lbl in series_cfg:
        col = series_colors[(sp_key, dec_key)]
        xs, lo_err, hi_err, ys = [], [], [], []
        for idx_r, (m_key, _, _, _) in enumerate(comp_specs):
            rec = boot_vs_mono[dec_key][m_key][sp_key]["delta_bal_acc"]
            pt = 100.0 * rec["point_delta"]
            lo = 100.0 * rec["ci95"][0]
            hi = 100.0 * rec["ci95"][1]
            xs.append(pt)
            lo_err.append(max(pt - lo, 0.0))
            hi_err.append(max(hi - pt, 0.0))
            ys.append(y_base[idx_r] + dy)
            all_x_a1.extend([lo, hi])
        ax_a1.errorbar(
            xs,
            ys,
            xerr=[lo_err, hi_err],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=2.4,
            markersize=4.8,
            linestyle="none",
            label=lbl,
            zorder=4,
        )

    for idx_r in range(n_rows - 1):
        ax_a1.axhline(idx_r + 0.5, color=GRID_COLOR, linewidth=0.8, zorder=1)

    dmin_a1, dmax_a1 = min(all_x_a1), max(all_x_a1)
    span_a1 = max(dmax_a1 - dmin_a1, 4.0)
    x_min_a1 = dmin_a1 - 0.08 * span_a1
    x_sep_a1 = dmax_a1 + 0.05 * span_a1
    x_max_a1 = dmax_a1 + 0.64 * span_a1
    ax_a1.axvspan(x_min_a1, 0.0, color="#FEF2F2", alpha=0.30, zorder=0)
    ax_a1.axvspan(0.0, x_sep_a1, color="#ECFDF5", alpha=0.30, zorder=0)
    ax_a1.axvline(x_sep_a1, color=BORDER_COLOR, linestyle=":", linewidth=1.0, zorder=2)

    ax_a1.set_xlim(x_min_a1, x_max_a1)
    ax_a1.set_ylim(-0.56, n_rows - 0.44)
    ax_a1.set_yticks(y_base)
    ax_a1.set_yticklabels([s[1] for s in comp_specs], fontsize=7.85, fontweight="bold")

    # Dedicated right-gutter summary badges (guaranteed >= 0.05*span right of all error bars!)
    x_txt_a1 = x_max_a1 - 0.015 * span_a1
    for idx_r, (m_key, _, _, m_col) in enumerate(comp_specs):
        r_va = boot_vs_mono["lame_prompt_repulsion_ot"][m_key]["va"]["delta_bal_acc"]
        r_te = boot_vs_mono["lame_prompt_repulsion_ot"][m_key]["te"]["delta_bal_acc"]
        wtl_te = r_te["prompt_wins_ties_losses"]
        badge = (
            f"LAME va:{100*r_va['point_delta']:+.2f} | te:{100*r_te['point_delta']:+.2f}pp\n"
            f"te W/T/L={wtl_te['wins']}/{wtl_te['ties']}/{wtl_te['losses']} (p={r_te['p_value_two_sided']:.2f})"
        )
        ax_a1.text(
            x_txt_a1,
            y_base[idx_r],
            badge,
            ha="right",
            va="center",
            fontsize=6.7,
            color=TEXT_DARK,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F8FAFC", "edgecolor": m_col, "lw": 0.85, "alpha": 0.96},
            zorder=5,
        )

    base_raw_va = 100.0 * eval_grid["A1_Monolithic_Compact2L"]["raw_argmax"]["va"]["point_metrics"]["bal_acc"]
    base_lame_va = 100.0 * eval_grid["A1_Monolithic_Compact2L"]["lame_prompt_repulsion_ot"]["va"]["point_metrics"]["bal_acc"]
    base_raw_te = 100.0 * eval_grid["A1_Monolithic_Compact2L"]["raw_argmax"]["te"]["point_metrics"]["bal_acc"]
    base_lame_te = 100.0 * eval_grid["A1_Monolithic_Compact2L"]["lame_prompt_repulsion_ot"]["te"]["point_metrics"]["bal_acc"]

    ax_a1.set_xlabel(
        f"Paired Δ Balanced Accuracy vs. Monolithic Compact2L (pp)  "
        f"[Ref: va {base_raw_va:.1f}%→{base_lame_va:.1f}%, te {base_raw_te:.1f}%→{base_lame_te:.1f}%]"
    )
    ax_a1.set_title("A1. Paired Prompt-Block Bootstrap 95% CIs: Δ Balanced Accuracy vs. Monolithic Compact2L", pad=8)
    ax_a1.grid(axis="x", color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax_a1.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel A2 (Top-Right): Paired Bootstrap 95% CI — Delta NLL (Raw & LAME-OT) & Stratification ──
    ax_a2 = fig.add_subplot(gs[0, 1])
    ax_a2.axvline(0.0, color="#475569", linestyle="--", linewidth=1.3, zorder=2)

    nll_series = [
        ("va", "raw_argmax", -0.27, "o", "#1D4ED8", "va25 Raw NLL"),
        ("te", "raw_argmax", -0.09, "s", "#60A5FA", "te20 Raw NLL (Frozen)"),
        ("va", "lame_prompt_repulsion_ot", +0.09, "^", "#059669", "va25 LAME-OT NLL"),
        ("te", "lame_prompt_repulsion_ot", +0.27, "D", "#D97706", "te20 LAME-OT NLL"),
    ]
    all_x_a2: List[float] = [-0.12, 0.12]
    for sp_key, dec_key, dy, marker, col, lbl in nll_series:
        xs, lo_err, hi_err, ys = [], [], [], []
        for idx_r, (m_key, _, _, _) in enumerate(comp_specs):
            rec = boot_vs_mono[dec_key][m_key][sp_key]["delta_nll"]
            pt = rec["point_delta"]
            lo = rec["ci95"][0]
            hi = rec["ci95"][1]
            xs.append(pt)
            lo_err.append(max(pt - lo, 0.0))
            hi_err.append(max(hi - pt, 0.0))
            ys.append(y_base[idx_r] + dy)
            all_x_a2.extend([lo, hi])
        ax_a2.errorbar(
            xs,
            ys,
            xerr=[lo_err, hi_err],
            fmt=marker,
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=2.4,
            markersize=4.8,
            linestyle="none",
            label=lbl,
            zorder=4,
        )

    for idx_r in range(n_rows - 1):
        ax_a2.axhline(idx_r + 0.5, color=GRID_COLOR, linewidth=0.8, zorder=1)

    dmin_a2, dmax_a2 = min(all_x_a2), max(all_x_a2)
    span_a2 = max(dmax_a2 - dmin_a2, 0.25)
    x_min_a2 = dmin_a2 - 0.10 * span_a2
    x_sep_a2 = dmax_a2 + 0.05 * span_a2
    x_max_a2 = dmax_a2 + 0.68 * span_a2
    ax_a2.axvspan(x_min_a2, 0.0, color="#ECFDF5", alpha=0.30, zorder=0)  # < 0 NLL = better log-loss!
    ax_a2.axvspan(0.0, x_sep_a2, color="#FEF2F2", alpha=0.30, zorder=0)
    ax_a2.axvline(x_sep_a2, color=BORDER_COLOR, linestyle=":", linewidth=1.0, zorder=2)

    ax_a2.set_xlim(x_min_a2, x_max_a2)
    ax_a2.set_ylim(-0.56, n_rows - 0.44)
    ax_a2.set_yticks(y_base)
    ax_a2.set_yticklabels([s[2] for s in comp_specs], fontsize=7.65, fontweight="bold", color=TEXT_DARK)

    # Dedicated right-gutter stratified (<80w vs >=80w, Intra-Lab Sibling) ΔBalAcc badges (zero overlap!)
    x_txt_a2 = x_max_a2 - 0.015 * span_a2
    for idx_r, (m_key, _, _, m_col) in enumerate(comp_specs):
        b_te = boot_vs_mono["raw_argmax"][m_key]["te"]
        d_sh = 100.0 * b_te["stratified_length"]["short_lt80w_bal_acc"]["point_delta"]
        d_lg = 100.0 * b_te["stratified_length"]["long_ge80w_bal_acc"]["point_delta"]
        d_sib = 100.0 * b_te["stratified_lab_structure"]["intra_lab_sibling_cond_bal_acc"]["point_delta"]
        d_nll_te = b_te["delta_nll"]["point_delta"]
        txt_s = f"Raw ΔNLL={d_nll_te:+.3f} | <80w:{d_sh:+.1f}pp\n≥80w:{d_lg:+.1f}pp | Sib:{d_sib:+.1f}pp"
        ax_a2.text(
            x_txt_a2,
            y_base[idx_r],
            txt_s,
            ha="right",
            va="center",
            fontsize=6.65,
            color=TEXT_DARK,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#F8FAFC", "edgecolor": m_col, "lw": 0.85, "alpha": 0.96},
            zorder=5,
        )

    moe_vs_st_te = boot_moe_vs_static["raw_argmax"]["te"]["delta_bal_acc"]
    ax_a2.set_xlabel(
        f"Paired Δ Cross-Entropy NLL vs. Compact2L (nats; <0 Better) [MoE−Static te: {100*moe_vs_st_te['point_delta']:+.2f}pp, p={moe_vs_st_te['p_value_two_sided']:.2f}]"
    )
    ax_a2.set_title("A2. Paired Δ Log-Loss (Raw & LAME-OT) & Length / Sibling Stratification", pad=8)
    ax_a2.grid(axis="x", color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax_a2.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel B1 (Bottom-Left): Within-Prompt 153-Pair Swap Signal D_p vs Prompt Bias |B_p| ──
    ax_b1 = fig.add_subplot(gs[1, 0])
    mono_pairs_va = eval_grid["A1_Monolithic_Compact2L"]["raw_argmax"]["va"]["swap_and_ceiling_details"]["pair_records"]

    intra_x = [r["mean_abs_Bp"] for r in mono_pairs_va if r["same_lab"]]
    intra_y = [r["mean_Dp"] for r in mono_pairs_va if r["same_lab"]]
    cross_x = [r["mean_abs_Bp"] for r in mono_pairs_va if not r["same_lab"]]
    cross_y = [r["mean_Dp"] for r in mono_pairs_va if not r["same_lab"]]

    max_xy = max(max(intra_x + cross_x, default=2.0) * 1.18, max(intra_y + cross_y, default=3.0) * 1.06, 2.5)
    diag_g = np.linspace(0.0, max_xy, 100)
    ax_b1.plot(diag_g, diag_g, color="#DC2626", linestyle="--", linewidth=1.35, label="Bias Stampede Boundary (D_p = |B_p|)")
    ax_b1.fill_between(diag_g, 0.0, diag_g, color="#FEE2E2", alpha=0.36, label="Prompt-Bias Override Zone (|B_p| > D_p > 0)")

    ax_b1.scatter(
        cross_x,
        cross_y,
        s=30,
        color="#64748B",
        alpha=0.62,
        edgecolors="white",
        linewidth=0.4,
        label=f"Cross-Lab Pairs (n={len(cross_x)})",
        zorder=3,
    )
    ax_b1.scatter(
        intra_x,
        intra_y,
        s=52,
        marker="D",
        color="#DC2626",
        alpha=0.90,
        edgecolors="white",
        linewidth=0.6,
        label=f"Intra-Lab Sibling Pairs (n={len(intra_x)})",
        zorder=4,
    )

    # Compact non-overlapping comparison summary card in top-left of Panel B1
    table_models = [
        ("A1_Monolithic_Compact2L", "(A) Compact2L (0 MoE)"),
        ("B1_Compact2L_plus_1Scalar_Markov", "(B) +γ·Markov (1 Scalar)"),
        ("B2_Static_TempCalibrated_Blend", "(B) StaticBlend (0 Gates)"),
        ("C2_Learned_VoxMoERouter", "(C) VoxMoERouter (MoE)"),
        ("C1_Internal_SparseMoE6_SupCon", "(C) SparseMoE-6 Head"),
    ]
    lines_b1 = ["Mechanism (va25 / te20)       Swap153  SibSwap  D/|B|  GoldCeil"]
    for mk, mlbl in table_models:
        if mk not in eval_grid:
            continue
        m_va = eval_grid[mk]["raw_argmax"]["va"]["point_metrics"]
        m_te = eval_grid[mk]["raw_argmax"]["te"]["point_metrics"]
        lines_b1.append(
            f"{mlbl:<28s} {100*m_va['within_prompt_153pair_swap_acc']:4.1f}/{100*m_te['within_prompt_153pair_swap_acc']:4.1f}% "
            f" {100*m_te['intra_lab_pair_swap_acc']:4.1f}%   {m_te['signal_to_bias_ratio']:4.2f}  "
            f"{100*m_va['gold_group_hungarian_ceiling']:4.1f}/{100*m_te['gold_group_hungarian_ceiling']:4.1f}%"
        )

    ax_b1.text(
        0.025,
        0.972,
        "\n".join(lines_b1),
        transform=ax_b1.transAxes,
        va="top",
        ha="left",
        fontsize=6.75,
        family="monospace",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFFFFF", "edgecolor": BORDER_COLOR, "lw": 0.95, "alpha": 0.95},
        zorder=6,
    )

    x_hi_b1 = max(intra_x + cross_x, default=2.0) * 1.15
    y_hi_b1 = max(intra_y + cross_y, default=4.0) * 1.38  # Headroom at top for summary card!
    ax_b1.set_xlim(0.0, x_hi_b1)
    ax_b1.set_ylim(0.0, y_hi_b1)
    ax_b1.set_xlabel("Mean Shared Prompt Offset Bias  E_p[|B_{p,ab}|]  (nats)")
    ax_b1.set_ylabel("Mean Within-Prompt Relative Identity Signal  E_p[D_{p,ab}]  (nats)")
    ax_b1.set_title("B1. Within-Prompt 153-Pair Swap Signal (D_p) vs. Prompt Bias (|B_p|) & Gold Ceilings", pad=8)
    ax_b1.grid(color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax_b1.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel B2 (Bottom-Right): Calibration Reliability Diagram & Entropy-Smoothing Profile ──
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b2.plot([0.0, 1.0], [0.0, 1.0], color="#64748B", linestyle="--", linewidth=1.3, label="Perfect Calibration (Acc = Conf)")

    rel_specs = [
        ("A1_Monolithic_Compact2L", "(A) Monolithic Compact2L", COLOR_MONO, "o", "-"),
        ("B1_Compact2L_plus_1Scalar_Markov", "(B) Compact2L + γ·Markov", COLOR_GEN_ADD, "s", "-"),
        ("B2_Static_TempCalibrated_Blend", "(B) Static Temp Blend", COLOR_STATIC, "^", "-."),
        ("C2_Learned_VoxMoERouter", "(C) VoxMoERouter (MoE)", COLOR_MOE_ROUTER, "D", "--"),
        ("C1_Internal_SparseMoE6_SupCon", "(C) Internal SparseMoE-6", COLOR_SPARSE_MOE, "v", ":"),
    ]

    for mk, mlbl, col, mrk, ls in rel_specs:
        if mk not in eval_grid:
            continue
        pack_te = eval_grid[mk]["raw_argmax"]["te"]
        pm_te = pack_te["point_metrics"]
        rb = pack_te["calibration"]["reliability_bins"]
        lbl_full = (
            f"{mlbl}: ECE={100*pm_te['ece_15bin']:.1f}%, "
            f"NLL={pm_te['nll_cross_entropy']:.2f}, H={pm_te['mean_entropy_nats']:.2f}"
        )
        ax_b2.plot(
            rb["mean_conf"],
            rb["emp_acc"],
            marker=mrk,
            linestyle=ls,
            linewidth=1.95,
            markersize=5.0,
            color=col,
            label=lbl_full,
            zorder=4,
        )

    # Structured decoding lift callout box in lower-right open space of reliability diagram
    dec_lines = ["Structured Decoding Lift (va25 OOF / te20 Frozen):"]
    for mk, short_nm in [
        ("A1_Monolithic_Compact2L", "(A) Compact2L (0 MoE)"),
        ("B1_Compact2L_plus_1Scalar_Markov", "(B) +γ·Markov (1 Scal)"),
        ("B2_Static_TempCalibrated_Blend", "(B) StaticBlend (0 Gt)"),
        ("C2_Learned_VoxMoERouter", "(C) VoxMoERouter (MoE)"),
    ]:
        if mk not in eval_grid:
            continue
        r_va = 100.0 * eval_grid[mk]["raw_argmax"]["va"]["point_metrics"]["bal_acc"]
        l_va = 100.0 * eval_grid[mk]["lame_prompt_repulsion_ot"]["va"]["point_metrics"]["bal_acc"]
        r_te = 100.0 * eval_grid[mk]["raw_argmax"]["te"]["point_metrics"]["bal_acc"]
        l_te = 100.0 * eval_grid[mk]["lame_prompt_repulsion_ot"]["te"]["point_metrics"]["bal_acc"]
        dec_lines.append(f"  {short_nm:<22s} va {r_va:4.1f}→{l_va:4.1f}% | te {r_te:4.1f}→{l_te:4.1f}%")

    ax_b2.text(
        0.975,
        0.032,
        "\n".join(dec_lines),
        transform=ax_b2.transAxes,
        va="bottom",
        ha="right",
        fontsize=6.8,
        family="monospace",
        color=TEXT_DARK,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8FAFC", "edgecolor": BORDER_COLOR, "lw": 0.9, "alpha": 0.95},
        zorder=6,
    )

    ax_b2.set_xlim(0.12, 1.01)
    ax_b2.set_ylim(0.0, 1.03)
    ax_b2.set_xlabel("Predicted Top-1 Posterior Confidence (10 Quantile-Balanced Bins, Frozen te20)")
    ax_b2.set_ylabel("Empirical Top-1 Accuracy")
    ax_b2.set_title("B2. Calibration Reliability Diagram & Downstream Structured-Decoding Lift", pad=8)
    ax_b2.grid(color=GRID_COLOR, linewidth=0.75, zorder=0)
    ax_b2.legend(loc="upper left", fontsize=7.05, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Multi-Scale Dense SupCon vs. SparseMoE-6 Audit from Saved Summaries
# ---------------------------------------------------------------------------


def collect_dense_vs_sparsemoe6_scaling_audit(res_dir: str) -> List[Dict[str, Any]]:
    """
    Compile saved multi-scale (`9k`, `25k`, `75k`, `90k`, and `270k` if present)
    head-to-head point comparisons between `Dense_SupCon_Circle` and `SparseMoE6_SupCon_Circle`.
    """
    candidates = [
        ("9k", "vox_v2_9k_summary.json"),
        ("25k", "vox_v2_full_community_summary_25k_mistake_supcon.json"),
        ("75k", "vox_v2_full_community_summary_75k.json"),
        ("90k", "vox_v2_full_community_summary.json"),
        ("270k", "vox_v2_FULL_270k_summary.json"),
    ]
    rows: List[Dict[str, Any]] = []
    for scale_tag, fname in candidates:
        fpath = os.path.join(res_dir, fname)
        if not os.path.exists(fpath):
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                js = json.load(f)
            exp1 = js.get("exp1_full_community", {})
            dense_k = next((k for k in exp1 if "Dense_SupCon" in k), None)
            moe6_k = next((k for k in exp1 if "SparseMoE6_SupCon" in k), None)
            st_k = next((k for k in exp1 if "StaticBlend" in k), None)
            router_k = next((k for k in exp1 if "MoERouter" in k), None)
            c2l_k = next((k for k in exp1 if "Compact2L" in k), None)
            if dense_k and moe6_k:
                dv, dt = exp1[dense_k]["val"], exp1[dense_k]["test"]
                mv, mt = exp1[moe6_k]["val"], exp1[moe6_k]["test"]
                rec: Dict[str, Any] = {
                    "pool_scale": scale_tag,
                    "n_pool_used": js.get("n_pool_used"),
                    "dense_supcon_val_bal_acc": round(float(dv["bal_acc"]), 5),
                    "sparsemoe6_val_bal_acc": round(float(mv["bal_acc"]), 5),
                    "delta_val_sparsemoe6_minus_dense": round(float(mv["bal_acc"] - dv["bal_acc"]), 5),
                    "dense_supcon_test_bal_acc": round(float(dt["bal_acc"]), 5),
                    "sparsemoe6_test_bal_acc": round(float(mt["bal_acc"]), 5),
                    "delta_test_sparsemoe6_minus_dense": round(float(mt["bal_acc"] - dt["bal_acc"]), 5),
                }
                if c2l_k:
                    rec["compact2L_val_bal_acc"] = round(float(exp1[c2l_k]["val"]["bal_acc"]), 5)
                    rec["compact2L_test_bal_acc"] = round(float(exp1[c2l_k]["test"]["bal_acc"]), 5)
                if st_k and router_k:
                    rec["static_blend_val_bal_acc"] = round(float(exp1[st_k]["val"]["bal_acc"]), 5)
                    rec["moe_router_val_bal_acc"] = round(float(exp1[router_k]["val"]["bal_acc"]), 5)
                    rec["static_blend_test_bal_acc"] = round(float(exp1[st_k]["test"]["bal_acc"]), 5)
                    rec["moe_router_test_bal_acc"] = round(float(exp1[router_k]["test"]["bal_acc"]), 5)
                rows.append(rec)
        except Exception:
            continue
    return rows


# ---------------------------------------------------------------------------
# Main Statistical Evaluation Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RES_DIR
    train_csv = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TRAIN_CSV
    if not os.path.exists(train_csv) and os.path.exists("train.csv"):
        train_csv = "train.csv"

    print("[MoE-vs-Monolithic] Loading competition train.csv & deterministic 55/25/20 prompt split...")
    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = np.array(sorted(df["model"].astype(str).unique()), dtype=object)
    C = len(classes)
    c2i = {str(c): i for i, c in enumerate(classes)}
    cls_labs = get_labs(classes)

    y_tr_s = df["model"].iloc[tr_idx].astype(str).to_numpy()
    y_va_s = df["model"].iloc[va_idx].astype(str).to_numpy()
    y_te_s = df["model"].iloc[te_idx].astype(str).to_numpy()
    y_va_i = np.array([c2i[s] for s in y_va_s], dtype=np.int64)
    y_te_i = np.array([c2i[s] for s in y_te_s], dtype=np.int64)

    pids_tr = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    pids_va = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    pids_te = df["prompt_id"].iloc[te_idx].astype(str).to_numpy()

    texts_tr = df["text"].iloc[tr_idx].astype(str).tolist()
    texts_va = df["text"].iloc[va_idx].astype(str).tolist()
    texts_te = df["text"].iloc[te_idx].astype(str).tolist()

    wc_va = np.array([len(t.split()) for t in texts_va], dtype=np.int64)
    wc_te = np.array([len(t.split()) for t in texts_te], dtype=np.int64)

    # Verify exact vectorized bootstrap equivalence against explicit row resampling on synthetic check
    W_boot_va = make_prompt_bootstrap_weights(len(np.unique(pids_va)), n_boot=N_BOOTSTRAPS, seed=BOOT_SEED)
    W_boot_te = make_prompt_bootstrap_weights(len(np.unique(pids_te)), n_boot=N_BOOTSTRAPS, seed=BOOT_SEED + 1)
    perm_eval = _ExactPermanent18Evaluator(n_classes=C)

    # ── 1. Automatically Select Primary Stage-1 Archive (`stage1_FULL_270k_probs.npz` if present!) ──
    full_270k_path = os.path.join(res_dir, "stage1_FULL_270k_probs.npz")
    comm_90k_path = os.path.join(res_dir, "stage1_full_community_probs.npz")
    has_270k = os.path.exists(full_270k_path)
    primary_s1_path = full_270k_path if has_270k else comm_90k_path
    primary_s1_name = os.path.basename(primary_s1_path)
    primary_label = "Qwen3-4B 270k Full Pool" if has_270k else "Qwen3-4B 90k Community Pool"

    s1_keys = (
        "p_va", "p_te", "p_va_2l", "p_te_2l", "p_va_vox", "p_te_vox",
        "p_va_fwl", "p_te_fwl", "p_va_obl", "p_te_obl", "p_va_krr", "p_te_krr",
        "p_va_pw153", "p_te_pw153", "p_va_moe6", "p_te_moe6", "p_va_mist", "p_te_mist",
        "p_va_raw5120", "p_te_raw5120", "p_va_st", "p_te_st", "p_va_meta", "p_te_meta",
        "p_va_mixup", "p_te_mixup",
    )
    s1 = _safe_load_npz_probs(primary_s1_path, s1_keys)
    if not s1:
        raise FileNotFoundError(f"Primary Stage-1 archive missing or empty: {primary_s1_path}")

    # Load supporting single-backbone & 25k archives
    q8b = _safe_load_npz_probs(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), ("p_va", "p_te"))
    q4b_tr = _safe_load_npz_probs(os.path.join(res_dir, "qwen4b_tr55_best_probs.npz"), ("p_va", "p_te"))
    q1p7b = _safe_load_npz_probs(os.path.join(res_dir, "qwen1p7b_tr55_probs.npz"), ("p_va", "p_te"))
    style_tr = _safe_load_npz_probs(
        os.path.join(res_dir, "style_preprompt_traj_probs.npz"),
        ("p_va", "p_te", "p_va_moe", "p_te_moe"),
    )
    lora_270k = _safe_load_npz_probs(
        os.path.join(res_dir, "lora_270k_probs.npz"),
        ("p_va_lora", "p_te_lora", "p_va", "p_te"),
    )
    s1_25k = _safe_load_npz_probs(
        os.path.join(res_dir, "stage1_25k_mistake_supcon_probs.npz"),
        ("p_va", "p_te", "p_va_2l", "p_te_2l", "p_va_vox", "p_te_vox", "p_va_moe6", "p_te_moe6", "p_va_mist", "p_te_mist", "p_va_st", "p_te_st", "p_va_meta", "p_te_meta"),
    )

    # ── 2. Fit Topic-Blind 58-State UnifiedStructuralMarkovClassifier Strictly on tr55 ──
    print("[MoE-vs-Monolithic] Fitting 58-State UnifiedStructuralMarkovClassifier strictly on tr55 (0 MoE gates)...")
    t_mk = time.time()
    uni_markov = UnifiedStructuralMarkovClassifier().fit(
        texts_tr, y_tr_s, classes=classes, prompt_ids=pids_tr, tune_lda_via_cv=True
    )
    p_va_markov = uni_markov.predict_proba(texts_va)
    p_te_markov = uni_markov.predict_proba(texts_te)
    print(f"  [Markov 58S] Fit & scored in {time.time() - t_mk:.2f}s | standalone va25 BalAcc={score_predictions(y_va_s, p_va_markov, classes)['bal_acc']:.4f}")

    # Single-Scalar Generative Bayes Fusion: Compact2L + gamma * Markov58 (tuned strictly via 5-fold prompt-CV on va25!)
    fuser_1scalar = SingleScalarGenerativeBayesFuser().fit_prompt_cv(
        s1["p_va_2l"],
        p_va_markov,
        y_va_s,
        classes,
        pids_va,
        gamma_grid=np.linspace(0.0, 1.0, 101),
    )
    # Strictly out-of-fold va25 probabilities + one-shot frozen te20 probabilities!
    p_va_2l_markov_oof = fuser_1scalar.oof_fused_probs_
    p_te_2l_markov_oneshot = fuser_1scalar.combine(s1["p_te_2l"], p_te_markov)

    # Identify StaticBlend vs VoxMoERouter cleanly in primary Stage-1 archive:
    # In `stage1_full_community_probs.npz`, `p_va` IS `StaticBlend` (`stage1_best_name == "StaticBlend"`)
    # and `p_va_meta` IS `VoxMoERouter`. In `stage1_FULL_270k_probs.npz`, `p_va_st` is saved explicitly!
    p_va_static = s1["p_va_st"] if "p_va_st" in s1 else s1["p_va"]
    p_te_static = s1["p_te_st"] if "p_te_st" in s1 else s1["p_te"]
    p_va_router = s1["p_va_meta"] if "p_va_meta" in s1 else s1["p_va"]
    p_te_router = s1["p_te_meta"] if "p_te_meta" in s1 else s1["p_te"]

    # ── 3. Build Core Mechanisms Across Categories (A), (B), (C) ──
    core_mechanisms: Dict[str, Dict[str, Any]] = {
        "A1_Monolithic_Compact2L": {
            "category": "A_Pure_Monolithic_Analytical",
            "label": "Monolithic Compact2L PLDA (L5+L23, 0 MoE, 0 Neural)",
            "n_moe_gates": 0,
            "p_va": s1["p_va_2l"],
            "p_te": s1["p_te_2l"],
        },
        "A2_Monolithic_FullMultiView": {
            "category": "A_Pure_Monolithic_Analytical",
            "label": "FullMultiView Analytical VOX-PLDA (0 Neural, 0 Meta-Router)",
            "n_moe_gates": 0,
            "p_va": s1["p_va_vox"],
            "p_te": s1["p_te_vox"],
        },
    }
    for opt_key, opt_va, opt_te, opt_lbl in (
        ("A3_Analytical_CrossView_FWL_DGJ", "p_va_fwl", "p_te_fwl", "CrossView FWL-DGJ Analytical Discriminant (0 MoE)"),
        ("A4_Analytical_Oblique_HeteroPLDA", "p_va_obl", "p_te_obl", "Oblique Heteroscedastic PLDA (0 MoE)"),
    ):
        if opt_va in s1 and opt_te in s1:
            core_mechanisms[opt_key] = {
                "category": "A_Pure_Monolithic_Analytical",
                "label": opt_lbl,
                "n_moe_gates": 0,
                "p_va": s1[opt_va],
                "p_te": s1[opt_te],
            }

    core_mechanisms["B1_Compact2L_plus_1Scalar_Markov"] = {
        "category": "B_Constant_Scalar_Generative_Addition",
        "label": f"Compact2L + γ*·58-State Markov (1 Scalar γ*={fuser_1scalar.gamma_:.3f}, 0 MoE)",
        "n_moe_gates": 0,
        "gamma_selected_va_prompt_cv": round(float(fuser_1scalar.gamma_), 4),
        "p_va": p_va_2l_markov_oof,
        "p_te": p_te_2l_markov_oneshot,
    }
    core_mechanisms["B2_Static_TempCalibrated_Blend"] = {
        "category": "B_Constant_Scalar_Generative_Addition",
        "label": "Static Temperature-Calibrated Log-Prob Blend (0 Input-Conditioned Gates)",
        "n_moe_gates": 0,
        "p_va": p_va_static,
        "p_te": p_te_static,
    }

    # Multi-backbone non-MoE analytical static blend vs 4-backbone MoE Meta-Fusion (both 5-fold prompt-OOF on va25!)
    if q8b and q1p7b:
        pva_mb_mono, pte_mb_mono, mb_mono_meta = fit_prompt_oof_log_blend(
            [q8b["p_va"], s1["p_va_2l"], q1p7b["p_va"], p_va_markov],
            [q8b["p_te"], s1["p_te_2l"], q1p7b["p_te"], p_te_markov],
            y_va_i,
            pids_va,
        )
        core_mechanisms["B3_MultiBackbone_Analytical_0MoE"] = {
            "category": "B_Constant_Scalar_Generative_Addition",
            "label": "3-Backbone Analytical (8B+4B-2L+1.7B) + 58S-Markov Static Log-Odds (0 MoE)",
            "n_moe_gates": 0,
            "blend_fit": mb_mono_meta,
            "p_va": pva_mb_mono,
            "p_te": pte_mb_mono,
        }

    if "p_va_moe6" in s1 and "p_te_moe6" in s1:
        core_mechanisms["C1_Internal_SparseMoE6_SupCon"] = {
            "category": "C_Learned_Input_Conditioned_MoE",
            "label": "Internal SparseMoE-6 Neural SupCon Head (6-Expert Top-K Gating)",
            "n_moe_gates": 6,
            "p_va": s1["p_va_moe6"],
            "p_te": s1["p_te_moe6"],
        }

    core_mechanisms["C2_Learned_VoxMoERouter"] = {
        "category": "C_Learned_Input_Conditioned_MoE",
        "label": "Learned Input-Conditioned VoxMoERouter (Passage-Adaptive Gating w(x))",
        "n_moe_gates": 11 if has_270k else 5,
        "p_va": p_va_router,
        "p_te": p_te_router,
    }
    if "p_va_mixup" in s1 and "p_te_mixup" in s1:
        core_mechanisms["C2b_SuperMixup_MetaMoE"] = {
            "category": "C_Learned_Input_Conditioned_MoE",
            "label": "SuperMixup Meta-MoE Router",
            "n_moe_gates": 11,
            "p_va": s1["p_va_mixup"],
            "p_te": s1["p_te_mixup"],
        }

    if q8b and q1p7b and style_tr:
        st_va = style_tr.get("p_va_moe", style_tr["p_va"])
        st_te = style_tr.get("p_te_moe", style_tr["p_te"])
        members_va = [q8b["p_va"], p_va_router, st_va, q1p7b["p_va"]]
        members_te = [q8b["p_te"], p_te_router, st_te, q1p7b["p_te"]]
        member_names = ["Qwen3_8B_tr55", "Qwen3_4B_VoxMoERouter", "Qwen3_4B_Instruct_StyleMoE", "Qwen3_1p7B_tr55"]
        if lora_270k:
            lk_va = "p_va_lora" if "p_va_lora" in lora_270k else "p_va"
            lk_te = "p_te_lora" if "p_te_lora" in lora_270k else "p_te"
            if lk_va in lora_270k and lk_te in lora_270k:
                members_va.append(lora_270k[lk_va])
                members_te.append(lora_270k[lk_te])
                member_names.append("Qwen3_4B_DualBand_rsLoRA")

        pva_4b_moe, pte_4b_moe, meta4_info = fit_prompt_oof_log_blend(members_va, members_te, y_va_i, pids_va)
        core_mechanisms["C3_FourBackbone_MoE_MetaFusion"] = {
            "category": "C_Learned_Input_Conditioned_MoE",
            "label": f"4-Backbone MoE Meta-Fusion ({'+'.join(member_names)}, 5F Prompt-OOF)",
            "n_moe_gates": 16,
            "members": member_names,
            "blend_fit": meta4_info,
            "p_va": pva_4b_moe,
            "p_te": pte_4b_moe,
        }

    # ── 4. Precompute Unsupervised Prompt-Repulsion Graphs Once & Decode All Mechanisms ──
    print("[MoE-vs-Monolithic] Precomputing unsupervised prompt-repulsion graphs & running identical decodings...")
    t_dec = time.time()
    gkf5 = GroupKFold(n_splits=5)
    W_rep_va_folds = [
        build_prompt_repulsion_graph(texts=[texts_va[i] for i in ho_f], k=18, min_sim=0.08)
        for _, ho_f in gkf5.split(np.zeros(len(y_va_s)), y_va_s, groups=pids_va)
    ]
    W_rep_te = build_prompt_repulsion_graph(texts=texts_te, k=18, min_sim=0.08)

    eval_grid: Dict[str, Dict[str, Dict[str, Any]]] = {}
    decoder_hyperparams: Dict[str, Dict[str, Any]] = {}

    for m_key, m_info in core_mechanisms.items():
        dec_out = apply_identical_structured_decodings(
            m_info["p_va"],
            m_info["p_te"],
            y_va_s,
            pids_va,
            classes,
            texts_va,
            W_rep_va_folds,
            W_rep_te,
        )
        eval_grid[m_key] = {}
        decoder_hyperparams[m_key] = {}
        for dec_name, (q_va, q_te, d_meta) in dec_out.items():
            # Exact permanent ceiling only needed once on raw_argmax (invariant to positive scalar shifts; fast on all!)
            use_perm = perm_eval if dec_name == "raw_argmax" else None
            pack_va = compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, q_va, classes, cls_labs, perm_eval=use_perm)
            pack_te = compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, q_te, classes, cls_labs, perm_eval=use_perm)
            eval_grid[m_key][dec_name] = {"va": pack_va, "te": pack_te}
            decoder_hyperparams[m_key][dec_name] = d_meta

    print(f"  [Decodings & Ceilings] Scored {len(core_mechanisms)} mechanisms x 3 decodings in {time.time() - t_dec:.2f}s")

    # Sanity-verify vectorized bootstrap formula against explicit row resampling on A1_Monolithic_Compact2L
    t_a1 = eval_grid["A1_Monolithic_Compact2L"]["raw_argmax"]["va"]["_boot_tables"]
    vec_b0 = _boot_bal_acc_from_tables(W_boot_va[:5], t_a1["N_all"], t_a1["K_all"])
    uniq_p_va = np.unique(pids_va)
    p_rows_va = [np.where(pids_va == p)[0] for p in uniq_p_va]
    preds_a1_va = np.argmax(core_mechanisms["A1_Monolithic_Compact2L"]["p_va"], axis=1)
    for bi in range(5):
        mults = W_boot_va[bi].astype(int)
        cat_rows = np.concatenate([np.tile(p_rows_va[pi], mults[pi]) for pi in range(len(uniq_p_va)) if mults[pi] > 0])
        exact_ba = float(balanced_accuracy_score(y_va_i[cat_rows], preds_a1_va[cat_rows]))
        assert abs(float(vec_b0[bi]) - exact_ba) < 1e-14, f"Bootstrap vectorization mismatch: {vec_b0[bi]} vs {exact_ba}"

    # ── 5. Run B = 2,000 Paired Prompt-Block Bootstraps Across All Mechanisms & Decodings ──
    print(f"[MoE-vs-Monolithic] Running B = {N_BOOTSTRAPS:,} paired prompt-block bootstraps...")
    decoders = ("raw_argmax", "slack_sinkhorn_ot", "lame_prompt_repulsion_ot")

    boot_vs_mono: Dict[str, Dict[str, Dict[str, Any]]] = {d: {} for d in decoders}
    for dec_name in decoders:
        ref_va = eval_grid["A1_Monolithic_Compact2L"][dec_name]["va"]
        ref_te = eval_grid["A1_Monolithic_Compact2L"][dec_name]["te"]
        for m_key in core_mechanisms:
            if m_key == "A1_Monolithic_Compact2L":
                continue
            boot_vs_mono[dec_name][m_key] = {
                "va": run_paired_prompt_bootstrap_comparison(eval_grid[m_key][dec_name]["va"], ref_va, W_boot_va),
                "te": run_paired_prompt_bootstrap_comparison(eval_grid[m_key][dec_name]["te"], ref_te, W_boot_te),
            }

    # Explicit head-to-head MoE hypothesis tests:
    #   1. VoxMoERouter minus Monolithic Compact2L
    #   2. VoxMoERouter minus StaticBlend (isolates pure input-conditioned MoE routing gates!)
    #   3. VoxMoERouter minus Compact2L + 1-Scalar Markov
    #   4. 4-Backbone MoE MetaFusion minus 3-Backbone Analytical + Markov (0 MoE)
    boot_moe_vs_static: Dict[str, Dict[str, Any]] = {}
    boot_moe_vs_1scalar_markov: Dict[str, Dict[str, Any]] = {}
    boot_4b_moe_vs_3b_analytical: Dict[str, Dict[str, Any]] = {}

    for dec_name in decoders:
        boot_moe_vs_static[dec_name] = {
            "va": run_paired_prompt_bootstrap_comparison(
                eval_grid["C2_Learned_VoxMoERouter"][dec_name]["va"],
                eval_grid["B2_Static_TempCalibrated_Blend"][dec_name]["va"],
                W_boot_va,
            ),
            "te": run_paired_prompt_bootstrap_comparison(
                eval_grid["C2_Learned_VoxMoERouter"][dec_name]["te"],
                eval_grid["B2_Static_TempCalibrated_Blend"][dec_name]["te"],
                W_boot_te,
            ),
        }
        boot_moe_vs_1scalar_markov[dec_name] = {
            "va": run_paired_prompt_bootstrap_comparison(
                eval_grid["C2_Learned_VoxMoERouter"][dec_name]["va"],
                eval_grid["B1_Compact2L_plus_1Scalar_Markov"][dec_name]["va"],
                W_boot_va,
            ),
            "te": run_paired_prompt_bootstrap_comparison(
                eval_grid["C2_Learned_VoxMoERouter"][dec_name]["te"],
                eval_grid["B1_Compact2L_plus_1Scalar_Markov"][dec_name]["te"],
                W_boot_te,
            ),
        }
        if "C3_FourBackbone_MoE_MetaFusion" in eval_grid and "B3_MultiBackbone_Analytical_0MoE" in eval_grid:
            boot_4b_moe_vs_3b_analytical[dec_name] = {
                "va": run_paired_prompt_bootstrap_comparison(
                    eval_grid["C3_FourBackbone_MoE_MetaFusion"][dec_name]["va"],
                    eval_grid["B3_MultiBackbone_Analytical_0MoE"][dec_name]["va"],
                    W_boot_va,
                ),
                "te": run_paired_prompt_bootstrap_comparison(
                    eval_grid["C3_FourBackbone_MoE_MetaFusion"][dec_name]["te"],
                    eval_grid["B3_MultiBackbone_Analytical_0MoE"][dec_name]["te"],
                    W_boot_te,
                ),
            }

    # ── 6. Secondary Archives: 25k Mistake-SupCon Pool & Standalone tr55 Backbones ──
    secondary_archives: Dict[str, Any] = {}
    if s1_25k:
        p25_2l_va = compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, s1_25k["p_va_2l"], classes, cls_labs)
        p25_2l_te = compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, s1_25k["p_te_2l"], classes, cls_labs)
        p25_st_va = compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, s1_25k["p_va_st"], classes, cls_labs)
        p25_st_te = compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, s1_25k["p_te_st"], classes, cls_labs)
        p25_rt_va = compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, s1_25k["p_va_meta"], classes, cls_labs)
        p25_rt_te = compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, s1_25k["p_te_meta"], classes, cls_labs)
        p25_m6_va = compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, s1_25k["p_va_moe6"], classes, cls_labs)
        p25_m6_te = compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, s1_25k["p_te_moe6"], classes, cls_labs)
        secondary_archives["stage1_25k_mistake_supcon"] = {
            "Compact2L_25k": {"va": p25_2l_va["point_metrics"], "te": p25_2l_te["point_metrics"]},
            "StaticBlend_25k": {"va": p25_st_va["point_metrics"], "te": p25_st_te["point_metrics"]},
            "VoxMoERouter_25k": {"va": p25_rt_va["point_metrics"], "te": p25_rt_te["point_metrics"]},
            "SparseMoE6_25k": {"va": p25_m6_va["point_metrics"], "te": p25_m6_te["point_metrics"]},
            "bootstrap_router_minus_static_25k": {
                "va": run_paired_prompt_bootstrap_comparison(p25_rt_va, p25_st_va, W_boot_va)["delta_bal_acc"],
                "te": run_paired_prompt_bootstrap_comparison(p25_rt_te, p25_st_te, W_boot_te)["delta_bal_acc"],
            },
            "bootstrap_router_minus_compact2L_25k": {
                "va": run_paired_prompt_bootstrap_comparison(p25_rt_va, p25_2l_va, W_boot_va)["delta_bal_acc"],
                "te": run_paired_prompt_bootstrap_comparison(p25_rt_te, p25_2l_te, W_boot_te)["delta_bal_acc"],
            },
        }

    for tag_b, dct_b in (
        ("Qwen3_8B_tr55_PLDA", q8b),
        ("Qwen3_4B_tr55_PLDA", q4b_tr),
        ("Qwen3_1p7B_tr55_Compact2L", q1p7b),
        ("Qwen3_4B_Instruct_StyleTraj", style_tr),
    ):
        if dct_b and "p_va" in dct_b and "p_te" in dct_b:
            secondary_archives[tag_b] = {
                "va": compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, dct_b["p_va"], classes, cls_labs)["point_metrics"],
                "te": compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, dct_b["p_te"], classes, cls_labs)["point_metrics"],
            }
    secondary_archives["UnifiedStructuralMarkov_58S_tr55"] = {
        "va": compute_full_evaluation_pack(y_va_s, y_va_i, pids_va, wc_va, p_va_markov, classes, cls_labs)["point_metrics"],
        "te": compute_full_evaluation_pack(y_te_s, y_te_i, pids_te, wc_te, p_te_markov, classes, cls_labs)["point_metrics"],
    }

    dense_vs_moe6_scaling = collect_dense_vs_sparsemoe6_scaling_audit(res_dir)

    # Also verify non-MoE ConditionalChoiceFisher module unit tests cleanly
    fisher_unit_audit = run_conditional_choice_fisher_unit_tests(verbose=False)

    # ── 7. Render High-DPI Diagnostic Figure & Mirror to Brain Folder ──
    fig_path = os.path.join(FIG_DIR, FIG_FILENAME)
    render_moe_vs_monolithic_figure(
        eval_grid=eval_grid,
        boot_vs_mono=boot_vs_mono,
        boot_moe_vs_static=boot_moe_vs_static,
        primary_source_label=f"{primary_label} ({primary_s1_name})",
        markov_gamma=fuser_1scalar.gamma_,
        out_path=fig_path,
    )
    if os.path.exists(ARTIFACT_MIRROR_DIR):
        mirror_path = os.path.join(ARTIFACT_MIRROR_DIR, FIG_FILENAME)
        shutil.copy2(fig_path, mirror_path)
    else:
        mirror_path = fig_path

    # ── 8. Print Concise Executive Summary Table ──
    print("\n" + "=" * 118)
    print(f"EXECUTIVE STATISTICAL AUDIT ({primary_label} | va25: 38 prompts, N=684 | Frozen te20: 31 prompts, N=558)")
    print("=" * 118)
    hdr = (
        f"{'Mechanism':<36s} | {'va Raw':>6s} | {'va LAME':>7s} | {'te Raw':>6s} | {'te LAME':>7s} | "
        f"{'te NLL':>6s} | {'te Swap':>7s} | {'te Gold':>7s} | {'te D/|B|':>8s}"
    )
    print(hdr)
    print("-" * 118)
    for m_key in core_mechanisms:
        v_raw = eval_grid[m_key]["raw_argmax"]["va"]["point_metrics"]
        v_lam = eval_grid[m_key]["lame_prompt_repulsion_ot"]["va"]["point_metrics"]
        t_raw = eval_grid[m_key]["raw_argmax"]["te"]["point_metrics"]
        t_lam = eval_grid[m_key]["lame_prompt_repulsion_ot"]["te"]["point_metrics"]
        print(
            f"{m_key:<36s} | {100*v_raw['bal_acc']:5.2f}% | {100*v_lam['bal_acc']:6.2f}% | "
            f"{100*t_raw['bal_acc']:5.2f}% | {100*t_lam['bal_acc']:6.2f}% | "
            f"{t_raw['nll_cross_entropy']:6.3f} | {100*t_raw['within_prompt_153pair_swap_acc']:6.2f}% | "
            f"{100*t_raw['gold_group_hungarian_ceiling']:6.2f}% | {t_raw['signal_to_bias_ratio']:8.3f}"
        )
    print("=" * 118)

    for label_cmp, d_cmp in (
        ("VoxMoERouter - Monolithic_Compact2L (Raw)", boot_vs_mono["raw_argmax"]["C2_Learned_VoxMoERouter"]),
        ("VoxMoERouter - Monolithic_Compact2L (LAME-OT)", boot_vs_mono["lame_prompt_repulsion_ot"]["C2_Learned_VoxMoERouter"]),
        ("VoxMoERouter - StaticBlend (Raw)", boot_moe_vs_static["raw_argmax"]),
        ("VoxMoERouter - StaticBlend (LAME-OT)", boot_moe_vs_static["lame_prompt_repulsion_ot"]),
        ("VoxMoERouter - Compact2L+1ScalarMarkov (Raw)", boot_moe_vs_1scalar_markov["raw_argmax"]),
        ("VoxMoERouter - Compact2L+1ScalarMarkov (LAME)", boot_moe_vs_1scalar_markov["lame_prompt_repulsion_ot"]),
    ):
        rva = d_cmp["va"]["delta_bal_acc"]
        rte = d_cmp["te"]["delta_bal_acc"]
        wva = rva["prompt_wins_ties_losses"]
        wte = rte["prompt_wins_ties_losses"]
        print(
            f"  {label_cmp:<47s} | va Δ={100*rva['point_delta']:+5.2f}pp "
            f"[{100*rva['ci95'][0]:+5.2f}, {100*rva['ci95'][1]:+5.2f}] p={rva['p_value_two_sided']:.3f} W/T/L={wva['wins']}/{wva['ties']}/{wva['losses']} "
            f"| te Δ={100*rte['point_delta']:+5.2f}pp [{100*rte['ci95'][0]:+5.2f}, {100*rte['ci95'][1]:+5.2f}] "
            f"p={rte['p_value_two_sided']:.3f} W/T/L={wte['wins']}/{wte['ties']}/{wte['losses']}"
        )

    # ── 9. Serialize Complete JSON Ablation Report ──
    serialized_mechanisms: Dict[str, Any] = {}
    for m_key, m_info in core_mechanisms.items():
        serialized_mechanisms[m_key] = {
            "category": m_info["category"],
            "label": m_info["label"],
            "n_moe_gates": m_info["n_moe_gates"],
            "decodings": {
                dec_name: {
                    "decoder_consensus_hyperparams": decoder_hyperparams[m_key][dec_name],
                    "va25": eval_grid[m_key][dec_name]["va"]["point_metrics"],
                    "te20_frozen": eval_grid[m_key][dec_name]["te"]["point_metrics"],
                    "te20_calibration": eval_grid[m_key][dec_name]["te"]["calibration"],
                }
                for dec_name in decoders
            },
        }

    report = {
        "primary_stage1_archive": primary_s1_name,
        "stage1_FULL_270k_present": has_270k,
        "zero_te20_tuning": True,
        "split_protocol": {
            "seed": 42,
            "tr55": {"n_passages": int(len(tr_idx)), "n_prompts": int(len(np.unique(pids_tr)))},
            "va25": {
                "n_passages": int(len(va_idx)),
                "n_prompts": int(len(np.unique(pids_va))),
                "n_short_lt80w": int(np.sum(wc_va < 80)),
                "n_long_ge80w": int(np.sum(wc_va >= 80)),
            },
            "te20_frozen": {
                "n_passages": int(len(te_idx)),
                "n_prompts": int(len(np.unique(pids_te))),
                "n_short_lt80w": int(np.sum(wc_te < 80)),
                "n_long_ge80w": int(np.sum(wc_te >= 80)),
            },
            "n_bootstraps": N_BOOTSTRAPS,
            "bootstrap_unit": "prompt_id_cluster",
        },
        "core_mechanisms": serialized_mechanisms,
        "paired_prompt_block_bootstraps": {
            "vs_monolithic_compact2L": boot_vs_mono,
            "vox_moe_router_minus_static_blend": boot_moe_vs_static,
            "vox_moe_router_minus_compact2L_plus_1scalar_markov": boot_moe_vs_1scalar_markov,
            "four_backbone_moe_minus_three_backbone_analytical_0moe": boot_4b_moe_vs_3b_analytical,
        },
        "dense_supcon_vs_internal_sparsemoe6_scaling": dense_vs_moe6_scaling,
        "secondary_archives_and_single_backbones": secondary_archives,
        "conditional_choice_fisher_module_verification": fisher_unit_audit,
        "figures": {
            "repo_path": fig_path,
            "brain_mirror_path": mirror_path,
            "dpi": DPI,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, OUT_JSON_FILENAME)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[MoE-vs-Monolithic] Saved JSON -> {out_json}")
    print(f"[MoE-vs-Monolithic] Saved Figure -> {fig_path} (mirrored -> {mirror_path}) in {report['elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
