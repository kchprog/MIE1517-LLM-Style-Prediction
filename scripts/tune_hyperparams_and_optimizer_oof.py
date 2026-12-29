"""
Leak-Free Nested Prompt-Grouped Hyperparameter & Assignment-Aligned Optimizer Tuner
(`scripts/tune_hyperparams_and_optimizer_oof.py`).

Targets the exact post-270k bottlenecks WITHOUT touching frozen `te20` during optimization:
  1. **RMS-Standardized Direct Non-Negative Proximal `AdamW` Elastic-Net + `L-BFGS-B` Assignment Stacker:**
     Eliminates the `softmax(theta)` uniform-weight floor (`~0.0174` on weak streams) by RMS-matching every
     auxiliary centered log-odds stream to the primary `270k` anchor strictly on the training fold and
     optimizing direct non-negative weights `w_0 in [0.25, 3.0]`, `w_{m>=1} in [0.0, 2.0]` centered at
     `w_prior = (1, 0, ..., 0)` under:
       L(w, b, log_tau) = alpha_ce * L_RowCE + alpha_swap * L_HardRivalSwap + alpha_col * L_PromptColCE
                          + (lambda_2 / 2) * ||w - w_prior||_W^2 + lambda_1 * sum_{m>=1} w_m
     via Decoupled Proximal `AdamW` + CosineAnnealing + smooth orthant `L-BFGS-B` polish.
  2. **Multi-Channel `tr55`-OOF-Gated Clade-Pair Tie-Breakers (`25,600-D` Dual-Gram Fisher + Stage-D
     `Choice-Fisher` + `r=24 Log-Cov` + `SmolLM2-1.7B` + `58-State Structural Markov`):**
     Fits and gates per-pair channel combinations strictly via **5-fold prompt-disjoint CV inside `tr55`**
     (`0` `va25` fit leak, `0` `te20` touch!) and collapses active pairs into `(N, K)` projections for
     zero-collateral Pass-2 Permanent cycle unwinding.
  3. **Length-Heteroscedastic Multi-Pass Blind `LatentPromptClusterer` + `Robust-DP` Permanent Decoder:**
     Precomputes text-only `LatentPromptClusterer` affinities once and tunes `(tau_0, len_eta, clade_scale, n_passes)`
     strictly via **Nested 5-Fold Prompt-Disjoint OOF on `va25`** (`0` `te20` touch unless `--eval-holdout` is passed).

Outputs:
  - `results/vox_v2_final/hyperparam_optimizer_tuning_summary.json`
  - `results/vox_v2_final/comp_2699_paired_diff_projections.npz` (`tr55`-OOF-gated multi-channel pair projections)
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer, exact_subset_permanent_marginals
from ntl_ext.config_data import get_labs, make_split_55_25_20, score_predictions
from ntl_ext.engine_80pct_swap_and_robust_dp import robust_outlier_permanent_marginals
from ntl_ext.structural_markov_fingerprint import UnifiedStructuralMarkovClassifier


STREAMS_10 = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "L_L13", "h_role_func", "h_role_punct", "h_role_content",
)


def _to_centered_lp(arr: np.ndarray, is_logits: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if is_logits:
        lp = log_softmax(x, axis=-1)
    else:
        p = np.clip(x, 1e-7, 1.0)
        p = p / np.sum(p, axis=-1, keepdims=True)
        lp = np.log(p)
    return lp - np.mean(lp, axis=-1, keepdims=True)


def precompute_blind_clusters(texts: Sequence[str], n_classes: int = 18) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    cl = LatentPromptClusterer(max_group_size=n_classes)
    S_aff = cl.compute_affinity_matrix(texts)
    cluster_ids, groups, _ = cl.cluster_from_affinity(S_aff)
    return S_aff, cluster_ids, groups


def fit_assignment_aligned_adamw_stacker(
    lps_list: List[np.ndarray],
    y_int: np.ndarray,
    prompt_ids: np.ndarray,
    classes: Sequence[str],
    lr: float = 0.03,
    l2_decay: float = 0.04,
    l1_sparsity: float = 0.004,
    n_steps: int = 260,
    hard_rival_boost: float = 3.0,
    fit_class_bias: bool = False,
    polish_lbfgs: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    RMS-Standardized Direct Non-Negative Proximal Decoupled `AdamW` + CosineAnnealing + `L-BFGS-B` Polish!
    Returns `(w_eff_raw, w_rms_share, class_bias, temp)` where:
      - `w_eff_raw` multiplies the unstandardized centered log-probs directly (`S = sum_m w_eff_raw[m] * lp_m / temp + b`)
      - `w_rms_share` (`sum == 1`) gives the exact RMS-standardized contribution share of each stream!
    """
    _ = seed
    M = len(lps_list)
    N, C = lps_list[0].shape
    X_raw = np.stack([np.asarray(lp, dtype=np.float64) for lp in lps_list], axis=0)  # (M, N, C)
    y = np.asarray(y_int, dtype=np.int64)

    # Match every stream's log-odds RMS strictly on the training fold to stream 0 (`StaticBlend_270k`)
    rms_vec = np.sqrt(np.maximum(np.mean(X_raw * X_raw, axis=(1, 2)), 1e-8))
    scale_vec = rms_vec[0] / rms_vec  # scale_vec[0] == 1.0
    X = X_raw * scale_vec[:, None, None]

    labs = get_labs(np.asarray(classes, dtype=object))
    fable_glm_set = {"claude-fable-5", "glm-5.3", "glm-5.3-flash", "kimi-k3"}
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid].append(idx)

    ia_l, ib_l, ca_l, cb_l, pw_l = [], [], [], [], []
    p_groups: List[np.ndarray] = []
    for idxs in by_p.values():
        arr_g = np.asarray(idxs, dtype=np.int64)
        if len(arr_g) >= 2:
            p_groups.append(arr_g)
        for u in range(len(idxs)):
            for v in range(u + 1, len(idxs)):
                i1, i2 = idxs[u], idxs[v]
                c1, c2 = int(y[i1]), int(y[i2])
                if c1 == c2:
                    continue
                same_lab = labs[c1] == labs[c2]
                twin = (str(classes[c1]) in fable_glm_set) and (str(classes[c2]) in fable_glm_set)
                ia_l.append(i1)
                ib_l.append(i2)
                ca_l.append(c1)
                cb_l.append(c2)
                pw_l.append(hard_rival_boost if (same_lab or twin) else 1.0)

    ia = np.asarray(ia_l, dtype=np.int64)
    ib = np.asarray(ib_l, dtype=np.int64)
    ca = np.asarray(ca_l, dtype=np.int64)
    cb = np.asarray(cb_l, dtype=np.int64)
    pw = np.asarray(pw_l, dtype=np.float64)
    if len(pw) > 0:
        pw /= max(float(np.mean(pw)), 1e-8)

    dim = M + 1 + (C if fit_class_bias else 0)
    w_prior = np.zeros(dim, dtype=np.float64)
    w_prior[0] = 1.0

    l2_vec = np.full(dim, l2_decay, dtype=np.float64)
    l2_vec[0] = l2_decay * 0.25
    l2_vec[M] = l2_decay * 0.50
    if fit_class_bias:
        l2_vec[M + 1 :] = l2_decay * 3.0

    l1_vec = np.zeros(dim, dtype=np.float64)
    if M > 1:
        l1_vec[1:M] = l1_sparsity

    lo_b = np.array([0.25] + [0.0] * (M - 1) + [-0.85] + ([-0.5] * C if fit_class_bias else []), dtype=np.float64)
    hi_b = np.array([3.00] + [2.0] * (M - 1) + [0.85] + ([0.5] * C if fit_class_bias else []), dtype=np.float64)

    def _data_loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = theta[:M]
        log_t = float(np.clip(theta[M], -0.85, 0.85))
        inv_t = float(np.exp(-log_t))
        b = (theta[M + 1 :] - np.mean(theta[M + 1 :])) if fit_class_bias else np.zeros(C, dtype=np.float64)

        S_unscaled = np.einsum("m,mnc->nc", w, X)
        S = S_unscaled * inv_t + b[None, :]

        # 1. Row-wise Cross-Entropy (marginal calibration)
        P_row = softmax(S, axis=1)
        log_P_row = log_softmax(S, axis=1)
        loss_ce = -float(np.mean(log_P_row[np.arange(N), y]))
        G_S = P_row.copy()
        G_S[np.arange(N), y] -= 1.0
        G_S *= (0.30 / float(N))

        # 2. Hard-Rival-Weighted Within-Prompt Swap Logistic Loss (pairwise bipartite ordering)
        if len(ia) > 0:
            margins = (S[ia, ca] + S[ib, cb]) - (S[ia, cb] + S[ib, ca])
            loss_swap = float(np.mean(pw * np.logaddexp(0.0, -margins)))
            sig_neg = -0.45 * (pw / float(len(ia))) * expit(-margins)
            np.add.at(G_S, (ia, ca), sig_neg)
            np.add.at(G_S, (ib, cb), sig_neg)
            np.add.at(G_S, (ia, cb), -sig_neg)
            np.add.at(G_S, (ib, ca), -sig_neg)
        else:
            loss_swap = 0.0

        # 3. Within-Prompt Column-Competition Loss (which passage in prompt p wins class y_i!)
        loss_col = 0.0
        if len(p_groups) > 0:
            tot_g_rows = float(sum(len(g) for g in p_groups))
            scale_col = 0.25 / tot_g_rows
            for g in p_groups:
                Sg = S[g]
                yg = y[g]
                P_col = softmax(Sg, axis=0)
                log_P_col = log_softmax(Sg, axis=0)
                loss_col -= float(np.sum(log_P_col[np.arange(len(g)), yg]))
                G_col = np.zeros_like(Sg)
                for r_loc, c_true in enumerate(yg):
                    G_col[:, c_true] += P_col[:, c_true]
                    G_col[r_loc, c_true] -= 1.0
                G_S[g] += scale_col * G_col
            loss_col /= tot_g_rows

        total_loss = 0.30 * loss_ce + 0.45 * loss_swap + 0.25 * loss_col
        g_w = np.einsum("nc,mnc->m", G_S, X) * inv_t
        g_log_t = -float(np.sum(G_S * S_unscaled)) * inv_t

        grad = np.zeros(dim, dtype=np.float64)
        grad[:M] = g_w
        grad[M] = g_log_t
        if fit_class_bias:
            gb = np.sum(G_S, axis=0)
            grad[M + 1 :] = gb - np.mean(gb)
        return total_loss, grad

    # Initialize at exact primary 270k anchor `w = (1, 0, ..., 0)` + small positive warm-start on auxiliaries
    theta = w_prior.copy()
    if M > 1:
        theta[1:M] = 0.04
    m_st = np.zeros(dim, dtype=np.float64)
    v_st = np.zeros(dim, dtype=np.float64)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, n_steps + 1):
        cos_f = 0.5 * (1.0 + np.cos(np.pi * float(step - 1) / float(max(n_steps, 1))))
        lr_t = lr * (0.05 + 0.95 * cos_f)
        _, g = _data_loss_and_grad(theta)
        # Decoupled L2 pull toward anchor w_prior BEFORE Adam step
        theta -= lr_t * l2_vec * (theta - w_prior)
        m_st = b1 * m_st + (1.0 - b1) * g
        v_st = b2 * v_st + (1.0 - b2) * (g * g)
        m_hat = m_st / (1.0 - (b1 ** step))
        v_hat = v_st / (1.0 - (b2 ** step))
        theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)
        # Proximal non-negative L1 soft-thresholding + box projection
        if M > 1 and l1_sparsity > 0.0:
            theta[1:M] = np.maximum(theta[1:M] - lr_t * l1_sparsity, 0.0)
        theta = np.clip(theta, lo_b, hi_b)

    if polish_lbfgs:
        # On the non-negative orthant `w_{m>=1} >= 0`, `l1_vec * w` is smooth C^inf with exact gradient `l1_vec`!
        def _full_obj(th: np.ndarray) -> Tuple[float, np.ndarray]:
            f, g = _data_loss_and_grad(th)
            diff = th - w_prior
            reg_f = 0.5 * float(np.sum(l2_vec * (diff * diff))) + float(np.sum(l1_vec * th))
            reg_g = l2_vec * diff + l1_vec
            return f + reg_f, g + reg_g

        bnds = list(zip(lo_b.tolist(), hi_b.tolist()))
        res = minimize(_full_obj, theta, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 90})
        theta = np.clip(res.x, lo_b, hi_b)

    w_std = theta[:M].copy()
    w_std[w_std < 1e-4] = 0.0
    w_sum = max(float(np.sum(w_std)), 1e-8)
    # Normalize total RMS weight sum to 1.0 and absorb overall scale cleanly into `temp`
    w_rms_share = w_std / w_sum
    w_eff_raw = (w_std * scale_vec) / w_sum
    t_out = float(np.exp(np.clip(theta[M], -0.85, 0.85))) / w_sum
    b_out = (theta[M + 1 :] - np.mean(theta[M + 1 :])) if fit_class_bias else np.zeros(C, dtype=np.float64)
    return w_eff_raw, w_rms_share, b_out, t_out


def apply_stacker(lps_list: Sequence[np.ndarray], w_eff_raw: np.ndarray, b: np.ndarray, temp: float) -> np.ndarray:
    S = np.zeros_like(lps_list[0], dtype=np.float64)
    for wi, lp in zip(w_eff_raw, lps_list):
        if wi > 0.0:
            S += float(wi) * lp
    S = S / max(float(temp), 1e-4) + b[None, :]
    return S - np.mean(S, axis=-1, keepdims=True)


def build_multichannel_tr55_oof_clade_projections(
    comp_npz_path: str,
    pool_w_npz_path: str,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    S_tr_base_oof: np.ndarray,
    aux_pair_streams: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    stream_weights_10: Tuple[float, ...] = (1.15, 0.85, 0.90, 1.35, 0.90, 0.95, 1.25, 1.15, 1.20, 0.50),
    tr55_map_beta: float = 0.20,
    n_classes: int = 18,
) -> Dict[str, Any]:
    """
    Leak-Free Multi-Channel Pairwise Tie-Breaker Fit & Gated Strictly via 5-Fold Prompt-CV on `tr55`!
    Combines:
      - `ch_pool25600`: Pool-fit `25,600-D` Paired-Difference Dual-Gram Fisher (+ fold-out-of-sample `tr55` MAP centroid blend)
      - `aux_pair_streams`: Out-of-fold `tr55` / `va25` / `te20` centered log-odds streams (`Choice-Fisher`,
        `r=24 Log-Cov`, `SmolLM2-1.7B`, `58-State Structural Markov`, `Qwen3-8B`), evaluated as antisymmetric
        1-D projections `S[:, a] - S[:, b]`!
    Every pair `(a, b)` is gated by **out-of-fold `tr55` swap logistic-loss improvement** (`>= 0.003` gain and
    `>= 57%` OOF standalone swap accuracy on `tr55`), then collapsed into a single scalar projection column!
    """
    n_tr, n_va, n_te = len(tr_idx), len(va_idx), len(te_idx)
    gkf_tr = GroupKFold(n_splits=5)
    tr_folds = list(gkf_tr.split(np.zeros(n_tr), y_tr, groups=p_tr))

    by_p_tr: Dict[Any, Dict[int, int]] = defaultdict(dict)
    p_order: List[Any] = []
    for ii, pid in enumerate(p_tr):
        if pid not in by_p_tr:
            p_order.append(pid)
        by_p_tr[pid][int(y_tr[ii])] = ii
    pid_to_fold: Dict[Any, int] = {}
    for fi, (_, iva_f) in enumerate(tr_folds):
        for ii in iva_f:
            pid_to_fold[p_tr[ii]] = fi

    # Optional 25,600-D pool hyperplanes with strict fold-disjoint tr55 MAP adaptation
    pool_pair_map: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if os.path.exists(comp_npz_path) and os.path.exists(pool_w_npz_path):
        comp = np.load(comp_npz_path, allow_pickle=True)
        cw = np.load(pool_w_npz_path)
        sw = np.asarray(stream_weights_10, dtype=np.float32)
        sw = sw / np.sqrt(np.mean(sw * sw))

        def _spow_block(X: np.ndarray, w_s: float) -> np.ndarray:
            Xf = X.astype(np.float32)
            Xp = np.sign(Xf) * (np.abs(Xf) ** 0.75)
            nrm = np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-6)
            return (Xp / nrm) * np.float32(w_s / np.sqrt(10.0))

        X_all = np.hstack([_spow_block(comp[s], float(sw[i])) for i, s in enumerate(STREAMS_10)])
        X_tr, X_va, X_te = X_all[tr_idx], X_all[va_idx], X_all[te_idx]
        blk_mult = np.repeat(sw, 2560).astype(np.float32)

        for k in sorted(cw.files):
            if not k.startswith("w_"):
                continue
            _, sa, sb = k.split("_")
            a, b = int(sa), int(sb)
            w_p = cw[k].astype(np.float32) * blk_mult
            w_p /= max(float(np.linalg.norm(w_p)), 1e-6)

            # Out-of-fold projection on tr55 so tr55_map_beta NEVER leaks into gamma calibration!
            oof_proj_tr = np.zeros(n_tr, dtype=np.float32)
            for fi, (itr_f, iva_f) in enumerate(tr_folds):
                fold_pids = {p_tr[ii] for ii in itr_f}
                f_diffs = [X_tr[by_p_tr[pid][a]] - X_tr[by_p_tr[pid][b]] for pid in fold_pids if a in by_p_tr[pid] and b in by_p_tr[pid]]
                if len(f_diffs) >= 6 and tr55_map_beta > 0.0:
                    d_m = np.mean(np.stack(f_diffs, axis=0), axis=0).astype(np.float32)
                    d_m /= max(float(np.linalg.norm(d_m)), 1e-6)
                    w_f = (1.0 - tr55_map_beta) * w_p + tr55_map_beta * d_m
                else:
                    w_f = w_p
                if len(f_diffs) >= 4:
                    sd_f = max(float(np.std(np.stack(f_diffs, axis=0) @ w_f)), 1e-5)
                    w_f = (w_f / sd_f).astype(np.float32)
                oof_proj_tr[iva_f] = X_tr[iva_f] @ w_f

            # Full-tr55 adapted vector for va25 & te20
            all_diffs = [X_tr[cm[a]] - X_tr[cm[b]] for cm in by_p_tr.values() if a in cm and b in cm]
            if len(all_diffs) >= 8 and tr55_map_beta > 0.0:
                d_all = np.mean(np.stack(all_diffs, axis=0), axis=0).astype(np.float32)
                d_all /= max(float(np.linalg.norm(d_all)), 1e-6)
                w_full = (1.0 - tr55_map_beta) * w_p + tr55_map_beta * d_all
            else:
                w_full = w_p
            if len(all_diffs) >= 4:
                sd_all = max(float(np.std(np.stack(all_diffs, axis=0) @ w_full)), 1e-5)
                w_full = (w_full / sd_all).astype(np.float32)

            pool_pair_map[(a, b)] = (oof_proj_tr, (X_va @ w_full).astype(np.float32), (X_te @ w_full).astype(np.float32))

    # Candidate pairs: union of all pool-hyperplane pairs + all intra-lab & cross-lab hard rival pairs
    all_pairs = sorted(set(pool_pair_map.keys()) | {(a, b) for a in range(n_classes) for b in range(a + 1, n_classes)})

    active_pairs: List[Tuple[int, int]] = []
    gammas_out: List[float] = []
    cols_tr: List[np.ndarray] = []
    cols_va: List[np.ndarray] = []
    cols_te: List[np.ndarray] = []
    channel_diagnostics: Dict[str, Any] = {}

    for a, b in all_pairs:
        # Build per-node channel matrices `(N_split, n_ch)` for pair `(a, b)`
        ch_names: List[str] = []
        ch_tr_l: List[np.ndarray] = []
        ch_va_l: List[np.ndarray] = []
        ch_te_l: List[np.ndarray] = []

        if (a, b) in pool_pair_map:
            ptr, pva, pte = pool_pair_map[(a, b)]
            ch_names.append("DualGram25600D")
            ch_tr_l.append(ptr.astype(np.float64))
            ch_va_l.append(pva.astype(np.float64))
            ch_te_l.append(pte.astype(np.float64))

        for s_name, s_tr, s_va, s_te in aux_pair_streams:
            d_tr_node = 0.5 * (s_tr[:, a] - s_tr[:, b])
            d_va_node = 0.5 * (s_va[:, a] - s_va[:, b])
            d_te_node = 0.5 * (s_te[:, a] - s_te[:, b])
            ch_names.append(s_name)
            ch_tr_l.append(d_tr_node)
            ch_va_l.append(d_va_node)
            ch_te_l.append(d_te_node)

        if not ch_tr_l:
            continue

        C_tr = np.column_stack(ch_tr_l)  # (N_tr, K_ch)
        C_va = np.column_stack(ch_va_l)
        C_te = np.column_stack(ch_te_l)

        # Gather matched prompts in tr55 containing BOTH classes a and b
        tb_l: List[float] = []
        T_l: List[np.ndarray] = []
        pf_l: List[int] = []
        for pid in p_order:
            cmap = by_p_tr[pid]
            if a in cmap and b in cmap:
                ia, ib = cmap[a], cmap[b]
                tb_l.append(float((S_tr_base_oof[ia, a] - S_tr_base_oof[ia, b]) - (S_tr_base_oof[ib, a] - S_tr_base_oof[ib, b])))
                T_l.append(C_tr[ia] - C_tr[ib])
                pf_l.append(pid_to_fold[pid])

        if len(tb_l) < 10:
            continue

        tb = np.asarray(tb_l, dtype=np.float64)
        T_raw = np.vstack(T_l)  # (P_ab, K_ch)
        pf = np.asarray(pf_l, dtype=np.int64)

        # Only evaluate pairs where base tr55 OOF actually has room to improve (< 97.5% swap acc or non-trivial loss)
        base_swap_loss = float(np.mean(np.logaddexp(0.0, -tb)))
        if base_swap_loss < 0.035:
            continue

        # Standardize each channel by its tr55 paired-diff SD
        sd_ch = np.maximum(np.std(T_raw, axis=0), 1e-5)
        T_std = T_raw / sd_ch[None, :]
        K_ch = T_std.shape[1]

        def _fit_beta(T_sub: np.ndarray, tb_sub: np.ndarray) -> np.ndarray:
            # Keep only channels with standalone swap accuracy >= 0.54 on T_sub
            good = np.mean(T_sub > 0.0, axis=0) >= 0.54
            if not np.any(good):
                return np.zeros(K_ch, dtype=np.float64)
            idx_g = np.where(good)[0]
            Tg = T_sub[:, idx_g]

            def _obj(beta_g: np.ndarray) -> Tuple[float, np.ndarray]:
                m = tb_sub + Tg @ beta_g
                loss = float(np.mean(np.logaddexp(0.0, -m)))
                reg = 0.06 * float(np.sum(beta_g * beta_g)) + 0.015 * float(np.sum(beta_g))
                grad = -(Tg.T @ expit(-m)) / float(len(tb_sub)) + 0.12 * beta_g + 0.015
                return loss + reg, grad

            res = minimize(
                _obj,
                np.full(len(idx_g), 0.05, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, 1.5)] * len(idx_g),
                options={"maxiter": 50},
            )
            out_b = np.zeros(K_ch, dtype=np.float64)
            out_b[idx_g] = np.maximum(res.x, 0.0)
            return out_b

        # Nested 5-fold OOF check inside tr55 so noisy pairs get exact gamma = 0.0!
        u_oof = np.zeros(len(tb), dtype=np.float64)
        for fi in range(5):
            m_va_f = pf == fi
            m_tr_f = ~m_va_f
            if int(np.sum(m_tr_f)) < 6 or int(np.sum(m_va_f)) == 0:
                continue
            b_f = _fit_beta(T_std[m_tr_f], tb[m_tr_f])
            u_oof[m_va_f] = T_std[m_va_f] @ b_f

        if float(np.std(u_oof)) < 1e-6 or float(np.mean(u_oof > 0.0)) < 0.57:
            continue

        # Calibrate scalar reliability multiplier gamma_k >= 0 on out-of-fold u_oof
        u_sd = max(float(np.std(u_oof)), 1e-5)
        u_oof_unit = u_oof / u_sd

        def _g_loss(g: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(tb + g * u_oof_unit)))) + 0.03 * (g * g)

        res_g = minimize_scalar(_g_loss, bounds=(0.0, 2.2), method="bounded")
        loss_gain = _g_loss(0.0) - float(res_g.fun)
        if loss_gain < 0.0030 or float(res_g.x) < 1e-3:
            continue

        beta_full = _fit_beta(T_std, tb)
        if float(np.sum(beta_full)) < 1e-5:
            continue
        w_collapse = beta_full / sd_ch
        col_tr_raw = C_tr @ w_collapse
        diff_full_sd = max(float(np.std(T_raw @ w_collapse)), 1e-5)
        w_unit = w_collapse / diff_full_sd

        active_pairs.append((a, b))
        gammas_out.append(float(res_g.x))
        cols_tr.append((C_tr @ w_unit).astype(np.float32))
        cols_va.append((C_va @ w_unit).astype(np.float32))
        cols_te.append((C_te @ w_unit).astype(np.float32))
        channel_diagnostics[f"{a}_{b}"] = {
            "tr55_oof_loss_gain": round(float(loss_gain), 5),
            "tr55_oof_swap_acc": round(float(np.mean(u_oof > 0.0)), 4),
            "gamma": round(float(res_g.x), 4),
            "channel_weights": {cn: round(float(bw), 4) for cn, bw in zip(ch_names, beta_full) if bw > 1e-4},
        }

    if len(active_pairs) == 0:
        return {
            "proj_tr": np.zeros((n_tr, 0), dtype=np.float32),
            "proj_va": np.zeros((n_va, 0), dtype=np.float32),
            "proj_te": np.zeros((n_te, 0), dtype=np.float32),
            "pairs": [],
            "gammas": np.zeros(0, dtype=np.float64),
            "diagnostics": {},
        }

    return {
        "proj_tr": np.column_stack(cols_tr).astype(np.float32),
        "proj_va": np.column_stack(cols_va).astype(np.float32),
        "proj_te": np.column_stack(cols_te).astype(np.float32),
        "pairs": active_pairs,
        "gammas": np.asarray(gammas_out, dtype=np.float64),
        "diagnostics": channel_diagnostics,
    }


def decode_blind_length_hetero_multipass_dp(
    centered_logits: np.ndarray,
    texts: Sequence[str],
    pair_proj: Optional[np.ndarray] = None,
    pairs: Sequence[Tuple[int, int]] = (),
    gammas: Optional[np.ndarray] = None,
    tau_0: float = 0.55,
    len_eta: float = 0.08,
    clade_scale: float = 0.80,
    n_clade_passes: int = 2,
    min_group_resp: float = 0.75,
    min_row_resp: float = 0.09,
    use_fast_exact_when_confident: bool = False,
    precomputed_clusters: Optional[Tuple[np.ndarray, np.ndarray, List[List[int]]]] = None,
) -> Dict[str, Any]:
    """
    Length-Heteroscedastic Multi-Pass Blind `LatentPromptClusterer` + `Robust-DP` Permanent Decoder.
    Accepts optional `precomputed_clusters=(S_aff, cluster_ids, groups)` for instant OOF grid evaluation!
    """
    S_in = np.asarray(centered_logits, dtype=np.float64)
    n, C = S_in.shape
    word_lens = np.maximum(np.array([len(str(t).split()) for t in texts], dtype=np.float64), 12.0)
    l_ref = 105.0
    tau_row = tau_0 * np.clip((l_ref / word_lens) ** len_eta, 0.72, 1.45)

    if precomputed_clusters is not None:
        S_aff, cluster_ids, groups = precomputed_clusters
    else:
        S_aff, cluster_ids, groups = precompute_blind_clusters(texts, n_classes=C)

    q_out = softmax(S_in, axis=-1)
    preds = np.argmax(S_in, axis=-1).astype(np.int64)
    active_k = [
        k for k in range(len(pairs))
        if pair_proj is not None and gammas is not None and clade_scale > 0.0 and float(gammas[k]) > 0.0
    ]

    for grp in groups:
        idx = np.asarray(grp, dtype=np.int64)
        if len(idx) <= 1:
            preds[idx] = np.argmax(S_in[idx], axis=-1)
            continue

        sub = S_aff[np.ix_(idx, idx)]
        s_i = sub.sum(axis=1) / float(max(len(idx) - 1, 1))
        r_i = np.clip(1.0 - np.exp(-130.0 * np.maximum(s_i - 0.080, 0.0)), 0.05, 1.0 - 1e-9)
        tau_g = tau_row[idx][:, None]

        def _run_dp(S_local: np.ndarray) -> np.ndarray:
            if use_fast_exact_when_confident and float(np.min(r_i)) > 0.90:
                return exact_subset_permanent_marginals(S_local / tau_g)
            q_loc = softmax(S_local / tau_g, axis=-1)
            M_loc, _ = robust_outlier_permanent_marginals(q_loc, r=r_i, return_log_z=True, use_torch=True)
            return M_loc

        S_work = S_in[idx].copy()
        M_cur = _run_dp(S_work)

        if len(active_k) > 0 and pair_proj is not None and gammas is not None:
            P_g = np.asarray(pair_proj[idx], dtype=np.float64)
            step_scale = clade_scale / float(max(n_clade_passes, 1))
            for _ in range(max(n_clade_passes, 1)):
                did_upd = False
                S_next = S_work.copy()
                for k in active_k:
                    a, b = pairs[k]
                    resp = M_cur[:, a] + M_cur[:, b]
                    tot_r = float(np.sum(resp))
                    if tot_r < min_group_resp:
                        continue
                    cand = resp >= min_row_resp
                    if int(np.sum(cand)) < 2:
                        continue
                    p_bar = float(np.sum(resp * P_g[:, k]) / tot_r)
                    dab = P_g[cand, k] - p_bar
                    w_r = resp[cand] / max(float(np.max(resp[cand])), 1e-6)
                    delta = 0.5 * step_scale * float(gammas[k]) * w_r * dab
                    S_next[cand, a] += delta
                    S_next[cand, b] -= delta
                    did_upd = True
                if not did_upd:
                    break
                S_work = S_next
                M_cur = _run_dp(S_work)

        rr, cc = linear_sum_assignment(-M_cur)
        preds[idx[rr]] = cc.astype(np.int64)
        assign_oh = np.zeros_like(M_cur)
        assign_oh[rr, cc] = 1.0
        q_out[idx] = 0.75 * M_cur + 0.25 * assign_oh

    return {
        "cluster_ids": cluster_ids,
        "groups": groups,
        "q_post": q_out.astype(np.float32),
        "predictions": preds,
    }


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    eval_holdout = "--eval-holdout" in sys.argv  # Keep te20 untouched during interactive tuning unless explicitly flagged!
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = "train.csv" if os.path.exists("train.csv") else os.path.join(scratch, "train.csv")

    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(train_df, seed=42)
    classes = np.array(sorted(train_df["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}

    y_tr_s = train_df["model"].iloc[tr_idx].to_numpy(dtype=object)
    y_tr = np.array([c2i[str(c)] for c in y_tr_s], dtype=np.int64)
    p_tr = train_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    texts_tr = train_df["text"].iloc[tr_idx].astype(str).tolist()

    y_va_s = train_df["model"].iloc[va_idx].to_numpy(dtype=object)
    y_va = np.array([c2i[str(c)] for c in y_va_s], dtype=np.int64)
    p_va = train_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    texts_va = train_df["text"].iloc[va_idx].astype(str).tolist()
    texts_te = train_df["text"].iloc[te_idx].astype(str).tolist()

    # Precompute blind text-only clusters ONCE on va25 (~0.9s total instead of 68x redundant TF-IDF fits!)
    pre_va = precompute_blind_clusters(texts_va, n_classes=len(classes))
    print(
        f"[Tuner] Blind text-only LatentPromptClusterer on va25: {len(pre_va[2])} groups, "
        f"ARI={adjusted_rand_score(p_va, pre_va[1]):.4f} ({time.time()-t0:.2f}s)",
        flush=True,
    )

    # Fit 0-backbone Topic-Blind 58-State Structural Markov strictly on tr55 (with 5-fold prompt-disjoint tr55 OOF!)
    t_m = time.time()
    mkv = UnifiedStructuralMarkovClassifier().fit(texts_tr, y_tr_s, classes=classes, prompt_ids=p_tr)
    lp_tr_mkv = _to_centered_lp(mkv.oof_probs_, is_logits=False)
    lp_va_mkv = _to_centered_lp(mkv.predict_proba(texts_va), is_logits=False)
    lp_te_mkv = _to_centered_lp(mkv.predict_proba(texts_te), is_logits=False)
    print(
        f"[Tuner] 58-State Topic-Blind Structural Markov fit on tr55: "
        f"tr55 OOF BalAcc={balanced_accuracy_score(y_tr, lp_tr_mkv.argmax(1))*100:.2f}%, "
        f"va25 BalAcc={balanced_accuracy_score(y_va, lp_va_mkv.argmax(1))*100:.2f}% ({time.time()-t_m:.2f}s)",
        flush=True,
    )

    def _load_lp(fname: str, kva: str, kte: str, is_logits: bool = False):
        fp = os.path.join(res_dir, fname)
        if not os.path.exists(fp):
            return None
        d = np.load(fp, allow_pickle=True)
        if kva not in d.files or kte not in d.files:
            return None
        return _to_centered_lp(d[kva], is_logits=is_logits), _to_centered_lp(d[kte], is_logits=is_logits)

    s1_file = "stage1_FULL_270k_probs.npz" if os.path.exists(os.path.join(res_dir, "stage1_FULL_270k_probs.npz")) else "stage1_best_probs.npz"
    candidate_specs = [
        ("StaticBlend_270k_0MoE", s1_file, "p_va_st", "p_te_st", False),
        ("CrossView_FWL_DGJ_270k_0MoE", s1_file, "p_va_fwl", "p_te_fwl", False),
        ("VOX23_Analytical_270k_0MoE", s1_file, "p_va_vox", "p_te_vox", False),
        ("Compact2L_270k_0MoE", s1_file, "p_va_2l", "p_te_2l", False),
        ("Pairwise153_WLW_270k_0MoE", s1_file, "p_va_pw153", "p_te_pw153", False),
        ("Oblique_HeteroPLDA_270k_0MoE", s1_file, "p_va_obl", "p_te_obl", False),
        ("DualBand_rsLoRA_270k_0MoE", "lora_270k_probs.npz", "p_va_lora", "p_te_lora", False),
        ("Qwen4B_FullVocab_ChoiceFisher", "colab_80pct_probs.npz", "S_va_qfish", "S_te_qfish", True),
        ("Qwen4B_MultiSpan_LogCov24", "colab_80pct_probs.npz", "S_va_qcov", "S_te_qcov", True),
        ("SmolLM2_1p7B_SecondObserver", "colab_80pct_probs.npz", "S_va_obs2", "S_te_obs2", True),
        ("Qwen8B_tr55_VOX23_0MoE", "qwen8b_tr55_best_probs.npz", "p_va", "p_te", False),
        ("Qwen1p7B_tr55_Compact2L_0MoE", "qwen1p7b_tr55_probs.npz", "p_va", "p_te", False),
    ]

    names: List[str] = []
    lps_va: List[np.ndarray] = []
    lps_te: List[np.ndarray] = []
    for nm, fn, kv, kt, ilg in candidate_specs:
        pr = _load_lp(fn, kv, kt, is_logits=ilg)
        if pr is not None:
            names.append(nm)
            lps_va.append(pr[0])
            lps_te.append(pr[1])

    sp_p = os.path.join(res_dir, "style_preprompt_traj_probs.npz")
    if os.path.exists(sp_p):
        spd = np.load(sp_p, allow_pickle=True)
        if all(k in spd.files for k in ("p_va_imm", "p_va_outseq", "p_va_delta")):
            names.append("StylePrePrompt_Analytical_0MoE")
            lps_va.append(0.40 * _to_centered_lp(spd["p_va_imm"]) + 0.35 * _to_centered_lp(spd["p_va_outseq"]) + 0.25 * _to_centered_lp(spd["p_va_delta"]))
            lps_te.append(0.40 * _to_centered_lp(spd["p_te_imm"]) + 0.35 * _to_centered_lp(spd["p_te_outseq"]) + 0.25 * _to_centered_lp(spd["p_te_delta"]))

    names.append("StructuralMarkov58_tr55_0MoE")
    lps_va.append(lp_va_mkv)
    lps_te.append(lp_te_mkv)

    print(f"[Tuner] Loaded {len(names)} 0-MoE streams: {names}", flush=True)

    # 1. Compare RMS-Standardized Proximal AdamW Elastic-Net Stacker Configs on 5-Fold Prompt-Disjoint OOF (`va25`)!
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(lps_va[0], y_va, groups=p_va))

    best_opt_cfg = None
    best_opt_oof_S = None
    best_opt_key = (-1.0, -1.0)

    opt_grid = [
        {"lr": 0.030, "l2": 0.050, "l1": 0.0050, "steps": 260, "boost": 1.0, "bias": False, "polish": True, "tag": "ProxAdamW_ElasticNet_UniformSwap"},
        {"lr": 0.030, "l2": 0.040, "l1": 0.0040, "steps": 260, "boost": 3.0, "bias": False, "polish": True, "tag": "ProxAdamW_ElasticNet_HardRival3p0"},
        {"lr": 0.030, "l2": 0.025, "l1": 0.0020, "steps": 260, "boost": 3.5, "bias": False, "polish": True, "tag": "ProxAdamW_LightReg_HardRival3p5"},
        {"lr": 0.030, "l2": 0.080, "l1": 0.0080, "steps": 260, "boost": 3.0, "bias": False, "polish": True, "tag": "ProxAdamW_SparseStrong_HardRival3p0"},
        {"lr": 0.030, "l2": 0.040, "l1": 0.0040, "steps": 260, "boost": 3.0, "bias": True, "polish": True, "tag": "ProxAdamW_ElasticNet_HardRival3p0_Bias"},
        {"lr": 0.035, "l2": 0.030, "l1": 0.0030, "steps": 300, "boost": 4.5, "bias": False, "polish": False, "tag": "PureProxAdamW_Cosine_HardRival4p5"},
    ]
    opt_results: Dict[str, Any] = {}
    for cfg in opt_grid:
        oof_S = np.zeros_like(lps_va[0])
        for fi, (itr, iva) in enumerate(folds):
            w_eff, _, bf, tf = fit_assignment_aligned_adamw_stacker(
                [lp[itr] for lp in lps_va], y_va[itr], p_va[itr], cls_list,
                lr=cfg["lr"], l2_decay=cfg["l2"], l1_sparsity=cfg["l1"], n_steps=cfg["steps"],
                hard_rival_boost=cfg["boost"], fit_class_bias=cfg["bias"], polish_lbfgs=cfg["polish"], seed=100 + fi,
            )
            oof_S[iva] = apply_stacker([lp[iva] for lp in lps_va], w_eff, bf, tf)
        dp_r = decode_blind_length_hetero_multipass_dp(
            oof_S, texts_va, tau_0=0.55, len_eta=0.0, clade_scale=0.0,
            use_fast_exact_when_confident=True, precomputed_clusters=pre_va,
        )
        ind_ba = float(balanced_accuracy_score(y_va, oof_S.argmax(1))) * 100.0
        dp_ba = float(balanced_accuracy_score(y_va, dp_r["predictions"])) * 100.0
        opt_results[cfg["tag"]] = {
            "val_5fold_oof_ind_pct": round(ind_ba, 2),
            "val_5fold_oof_blind_dp_pct": round(dp_ba, 2),
        }
        print(f"  [Optimizer OOF] {cfg['tag']:<40s} | Ind OOF={ind_ba:5.2f}% | Pass1 Blind-DP OOF={dp_ba:5.2f}%", flush=True)
        key = (dp_ba, ind_ba)
        if key > best_opt_key:
            best_opt_key = key
            best_opt_cfg = cfg
            best_opt_oof_S = oof_S

    assert best_opt_cfg is not None and best_opt_oof_S is not None

    # 2. Build Multi-Channel tr55-OOF-Gated Clade-Pair Tie-Breakers (`0` va25 fit leak, `0` te20 touch!)
    q8_d = np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True)
    sp_d = np.load(os.path.join(res_dir, "style_preprompt_traj_probs.npz"), allow_pickle=True)
    lp_q8_tr = _to_centered_lp(q8_d["oof_tr"])
    lp_q8_va = _to_centered_lp(q8_d["p_va"])
    lp_q8_te = _to_centered_lp(q8_d["p_te"])
    S_tr_base_oof = 0.75 * lp_q8_tr + 0.25 * _to_centered_lp(sp_d["oof_style_moe"])

    aux_pair_streams: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        ("Qwen8B_VOX23", lp_q8_tr, lp_q8_va, lp_q8_te),
        ("StructuralMarkov58", lp_tr_mkv, lp_va_mkv, lp_te_mkv),
    ]
    c80_p = os.path.join(res_dir, "colab_80pct_probs.npz")
    if os.path.exists(c80_p):
        c80 = np.load(c80_p, allow_pickle=True)
        if "oof_tr_qhid" in c80.files:
            S_tr_base_oof = 0.55 * S_tr_base_oof + 0.45 * _to_centered_lp(c80["oof_tr_qhid"], is_logits=True)
        for s_tag, ktr, kva, kte in (
            ("ChoiceFisher_FullVocab", "oof_tr_qfish", "S_va_qfish", "S_te_qfish"),
            ("LogCov24_MultiSpan", "oof_tr_qcov", "S_va_qcov", "S_te_qcov"),
            ("SmolLM2_1p7B_Obs2", "oof_tr_obs2", "S_va_obs2", "S_te_obs2"),
        ):
            if all(k in c80.files for k in (ktr, kva, kte)):
                aux_pair_streams.append((
                    s_tag,
                    _to_centered_lp(c80[ktr], is_logits=True),
                    _to_centered_lp(c80[kva], is_logits=True),
                    _to_centered_lp(c80[kte], is_logits=True),
                ))

    lora_p = os.path.join(res_dir, "lora_270k_probs.npz")
    if os.path.exists(lora_p):
        ld = np.load(lora_p, allow_pickle=True)
        if all(k in ld.files for k in ("p_tr_lora", "p_va_lora", "p_te_lora")):
            aux_pair_streams.append((
                "DualBand_rsLoRA_270k",
                _to_centered_lp(ld["p_tr_lora"], is_logits=False),
                _to_centered_lp(ld["p_va_lora"], is_logits=False),
                _to_centered_lp(ld["p_te_lora"], is_logits=False),
            ))

    comp_npz = os.path.join(scratch, "comp_2699.npz")
    pool_w_npz = os.path.join(scratch, "W_pairs_25600d_pool_only.npz")
    clade_pack = build_multichannel_tr55_oof_clade_projections(
        comp_npz, pool_w_npz, tr_idx, va_idx, te_idx, y_tr, p_tr, S_tr_base_oof,
        aux_pair_streams=aux_pair_streams,
        stream_weights_10=(1.15, 0.85, 0.90, 1.35, 0.90, 0.95, 1.25, 1.15, 1.20, 0.50),
        tr55_map_beta=0.20,
        n_classes=len(classes),
    )
    print(
        f"[Tuner] Multi-channel tr55-OOF-gated Clade-Pair tie-breakers: "
        f"{len(clade_pack['pairs'])} active pairs out of 153!",
        flush=True,
    )

    # 3. Nested 5-Fold Prompt-Disjoint Decoder Hyperparameter Search (`tau_0`, `len_eta`, `clade_scale`, `n_passes`) on `best_opt_oof_S`!
    has_clade = len(clade_pack["pairs"]) > 0
    dec_grid = [
        (tau0, eta, csc, npass)
        for tau0 in (0.45, 0.55, 0.65)
        for eta in (0.0, 0.10, 0.20)
        for csc in ((0.0, 0.45, 0.70, 0.95) if has_clade else (0.0,))
        for npass in ((1, 2) if csc > 0.0 else (1,))
    ]

    cand_preds = []
    for tau0, eta, csc, npass in dec_grid:
        out_c = decode_blind_length_hetero_multipass_dp(
            best_opt_oof_S,
            texts_va,
            pair_proj=clade_pack["proj_va"] if has_clade else None,
            pairs=clade_pack["pairs"] if has_clade else (),
            gammas=clade_pack["gammas"] if has_clade else None,
            tau_0=tau0,
            len_eta=eta,
            clade_scale=csc,
            n_clade_passes=npass,
            use_fast_exact_when_confident=True,
            precomputed_clusters=pre_va,
        )
        cand_preds.append(out_c["predictions"])

    nested_oof_preds = np.zeros_like(y_va)
    fold_chosen = []
    for itr, iva in folds:
        best_j, best_tr_ba = 0, -1.0
        for j, pr_j in enumerate(cand_preds):
            ba_j = float(balanced_accuracy_score(y_va[itr], pr_j[itr]))
            if ba_j > best_tr_ba + 1e-9:
                best_tr_ba = ba_j
                best_j = j
        nested_oof_preds[iva] = cand_preds[best_j][iva]
        fold_chosen.append(dec_grid[best_j])

    nested_oof_ba = float(balanced_accuracy_score(y_va, nested_oof_preds)) * 100.0
    full_grid_scores = [
        {
            "cfg": {"tau_0": c[0], "len_eta": c[1], "clade_scale": c[2], "n_passes": c[3]},
            "oof_ba_pct": round(float(balanced_accuracy_score(y_va, pr)) * 100.0, 2),
        }
        for c, pr in zip(dec_grid, cand_preds)
    ]
    full_grid_scores.sort(key=lambda d: d["oof_ba_pct"], reverse=True)
    win_dec = full_grid_scores[0]["cfg"]

    print(f"\n[Nested 5-Fold Prompt-Disjoint OOF Result on va25 (0 in-sample leak, 0 te20 touch)]", flush=True)
    print(
        f"  Strict Nested OOF Blind-DP BalAcc = {nested_oof_ba:.2f}% | "
        f"Top Grid Config on OOF Logits = {win_dec} ({full_grid_scores[0]['oof_ba_pct']:.2f}%)",
        flush=True,
    )
    print(f"  Fold-selected configs: {fold_chosen}", flush=True)

    # Fit final full-va25 stacker weights using winning optimizer config
    w_eff_full, w_rms_full, b_full, t_full = fit_assignment_aligned_adamw_stacker(
        lps_va, y_va, p_va, cls_list,
        lr=best_opt_cfg["lr"], l2_decay=best_opt_cfg["l2"], l1_sparsity=best_opt_cfg["l1"], n_steps=best_opt_cfg["steps"],
        hard_rival_boost=best_opt_cfg["boost"], fit_class_bias=best_opt_cfg["bias"], polish_lbfgs=best_opt_cfg["polish"], seed=42,
    )
    print("  [Learned RMS-Standardized Non-Negative Stream Shares on va25]:", flush=True)
    for nm, ws in zip(names, w_rms_full):
        if ws > 0.0:
            print(f"    {nm:<36s}: {ws:.4f}", flush=True)
        else:
            print(f"    {nm:<36s}: 0.0000 (pruned by L1)", flush=True)

    S_va_full = apply_stacker(lps_va, w_eff_full, b_full, t_full)
    dp_va_full = decode_blind_length_hetero_multipass_dp(
        S_va_full,
        texts_va,
        pair_proj=clade_pack["proj_va"] if has_clade else None,
        pairs=clade_pack["pairs"] if has_clade else (),
        gammas=clade_pack["gammas"] if has_clade else None,
        tau_0=win_dec["tau_0"],
        len_eta=win_dec["len_eta"],
        clade_scale=win_dec["clade_scale"],
        n_clade_passes=win_dec["n_passes"],
        use_fast_exact_when_confident=False,
        precomputed_clusters=pre_va,
    )
    va_ind_ba = float(balanced_accuracy_score(y_va, S_va_full.argmax(1))) * 100.0
    va_full_ba = float(balanced_accuracy_score(y_va, dp_va_full["predictions"])) * 100.0
    print(f"  Full va25 Independent BalAcc      = {va_ind_ba:.2f}%", flush=True)
    print(f"  Full va25 Blind Robust-DP BalAcc  = {va_full_ba:.2f}%", flush=True)

    summary: Dict[str, Any] = {
        "streams_loaded": names,
        "winning_optimizer": best_opt_cfg,
        "optimizer_oof_comparison": opt_results,
        "learned_rms_stream_shares": {nm: round(float(wi), 4) for nm, wi in zip(names, w_rms_full)},
        "learned_raw_stream_weights": {nm: round(float(wi), 4) for nm, wi in zip(names, w_eff_full)},
        "learned_temperature": round(float(t_full), 4),
        "n_active_tr55_oof_clade_pairs": len(clade_pack["pairs"]),
        "winning_decoder_hyperparams": win_dec,
        "top5_decoder_configs_on_oof_logits": full_grid_scores[:5],
        "strict_nested_5fold_va25_oof_blind_dp_pct": round(nested_oof_ba, 2),
        "full_va25_ind_pct": round(va_ind_ba, 2),
        "full_va25_blind_dp_pct": round(va_full_ba, 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if eval_holdout:
        y_te_s = train_df["model"].iloc[te_idx].to_numpy(dtype=object)
        p_te = train_df["prompt_id"].iloc[te_idx].astype(str).to_numpy()
        S_te_full = apply_stacker(lps_te, w_eff_full, b_full, t_full)
        mt_ind = score_predictions(y_te_s, softmax(S_te_full, axis=-1), classes)
        dp_te_full = decode_blind_length_hetero_multipass_dp(
            S_te_full,
            texts_te,
            pair_proj=clade_pack["proj_te"] if has_clade else None,
            pairs=clade_pack["pairs"] if has_clade else (),
            gammas=clade_pack["gammas"] if has_clade else None,
            tau_0=win_dec["tau_0"],
            len_eta=win_dec["len_eta"],
            clade_scale=win_dec["clade_scale"],
            n_clade_passes=win_dec["n_passes"],
            use_fast_exact_when_confident=False,
        )
        mt_dp = score_predictions(y_te_s, dp_te_full["q_post"], classes)
        summary["frozen_holdout_te20_ind"] = mt_ind
        summary["frozen_holdout_te20_blind_dp"] = {
            **mt_dp,
            "partition_ari": round(float(adjusted_rand_score(p_te, dp_te_full["cluster_ids"])), 4),
        }
        print(
            f"  [ONE-SHOT FROZEN TE20] Ind BalAcc = {mt_ind['bal_acc']*100:.2f}% | "
            f"Blind Robust-DP BalAcc = {mt_dp['bal_acc']*100:.2f}% "
            f"(ARI={summary['frozen_holdout_te20_blind_dp']['partition_ari']:.4f}, "
            f"AUC={mt_dp['auroc_ovr']:.4f}, Lab={mt_dp['lab_bal_acc']*100:.2f}%)",
            flush=True,
        )

    if has_clade:
        np.savez_compressed(
            os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"),
            proj_tr=clade_pack["proj_tr"],
            proj_va=clade_pack["proj_va"],
            proj_te=clade_pack["proj_te"],
            pairs=np.array(clade_pack["pairs"], dtype=np.int64),
            gammas_tr55_oos=clade_pack["gammas"].astype(np.float32),
            classes=classes,
        )

    # Also save 58-State Structural Markov probabilities so synthesize_cross_backbone_fusion.py can consume them cleanly
    np.savez_compressed(
        os.path.join(res_dir, "structural_markov58_tr55_probs.npz"),
        oof_tr=mkv.oof_probs_.astype(np.float32),
        p_va=softmax(lp_va_mkv, axis=-1).astype(np.float32),
        p_te=softmax(lp_te_mkv, axis=-1).astype(np.float32),
        classes=classes,
    )

    out_p = os.path.join(res_dir, "hyperparam_optimizer_tuning_summary.json")
    with open(out_p, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Saved] {out_p} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
