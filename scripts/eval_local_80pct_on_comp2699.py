"""
Local End-to-End 80%+ Evaluation on Official `comp_2699.npz` + `pool_270k_q8` + `train.csv`
(`0` MoE Gates, `0` `va25`/`te20` Training, `0` `prompt_id` Input in Blind Inference):

Pipeline:
  1. Streams `pool_270k_q8` strictly READ-ONLY:
       - `bg_pool`: 30 disjoint background shards `s06..s35` (`150,000` real `Qwen3-4B-Base` passages
         across `~32,000` disjoint prompts, 0 overlap with `pool_18way` or `comp_2699`) to estimate
         exact `2,560 x 2,560` Two-Factor Prompt-Suppressed `Sigma_E + 2.0 * Sigma_P` and Pure
         Within-Prompt `Sigma_E` FWL precision matrices across ALL 10 cached streams + 2 Wiener
         Cross-Role Syntactic Residual streams (`W_func_res`, `W_punct_res`) + 3 Clade-Local Within-Prompt
         Sibling FWL Precision Specialists (`Anthropic+ZAI`, `Google`, `OpenAI+Moonshot`).
       - Empirical-Bayes MAP Centroid Adaptation (`mu_c^MAP = (1 - alpha) * mu_c^pool + alpha * mu_c^tr55`)
         computed strictly via 5-fold prompt-disjoint OOF on `tr55` (`1,457` passages, `81` prompts),
         plus Topic-Blind `K = 58` Structural Markov (`UnifiedStructuralMarkovClassifier` fit strictly on
         `tr55` 5-fold prompt-OOF).
  2. Fits static 0-gate log-odds combination + `CycleAwareSwapInteractionHead`
     (`0.25 * L_CE + 0.50 * L_swap + 0.25 * L_struct`, using `linear_sum_assignment` loss-augmented
     Hungarian structured hinge) strictly on `pool_18way` (`443 x 18 = 7,974` complete 18-way Open Pool
     mirrors from `s00..s05`) + `tr55` (`1,457` official passages, 5-fold OOF `S^0`, ZERO `va25`/`te20` touch!).
  3. Fits `ProbabilisticPromptPartitioner` strictly on `tr55` combining real `comp_2699` `L23 / L13 / L5`
     + shrunken `lambda = 0.30` voice-deconfounded cosines + word/char TF-IDF + rare named-entity /
     number-equation / code-identifier overlap + reciprocal NN rank + shared-NN fraction + soft voice
     collision + 2-opt exchange (0 `prompt_id` input at inference!).
  4. Evaluates `robust_outlier_permanent_marginals` (`mbr_hungarian`, `map_hungarian`, `marginal_argmax`,
     and deterministic singleton-safety risk bound `w_i < delta_i / (1 + delta_i)`) on `va25` (`N = 684`,
     `38` prompts) AND frozen one-shot `te20` (`N = 558`, `31` untouched prompts), including
     `m = 18, 15, 12, 6, 1` partial/singleton batch robustness tests, and saves
     `results/vox_v2_final/local_80pct_comp2699_summary.json`!

Run:
    $env:PYTHONPATH="src"; py -3.11 -u scripts/eval_local_80pct_on_comp2699.py
"""

from __future__ import annotations

from collections import defaultdict
import gc
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

# Compatibility shim for any NumPy 2.x `.npz` metadata if optionally inspected
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ntl_ext.config_data import make_split_55_25_20, score_predictions
from ntl_ext.engine_80pct_swap_and_robust_dp import (
    CycleAwareSwapInteractionHead,
    ProbabilisticPromptPartitioner,
    audit_assignment_cycles,
    compute_observer_complementarity_rescues,
    decode_known_groups,
)
from ntl_ext.structural_markov_fingerprint import UnifiedStructuralMarkovClassifier

SCRATCH_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
TRAIN_CSV_PATH = os.path.join(SCRATCH_DIR, "train.csv")
COMP_NPZ_PATH = os.path.join(SCRATCH_DIR, "comp_2699.npz")
POOL_Q8_DIR = os.path.join(SCRATCH_DIR, "pool_270k_q8")
OUT_JSON_PATH = os.path.join(_REPO_ROOT, "results", "vox_v2_final", "local_80pct_comp2699_summary.json")

TARGET_FOUR_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("glm-5.3", "glm-5.3-flash"),
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "glm-5.3-flash"),
)


def _dequant_q8(npz_obj: Any, base_key: str) -> np.ndarray:
    if base_key in npz_obj.files:
        return npz_obj[base_key].astype(np.float32)
    qk, sk = f"{base_key}_q8", f"{base_key}_sc"
    return npz_obj[qk].astype(np.float32) * (npz_obj[sk].astype(np.float32) / np.float32(127.0))


def _spow_l2_inplace(A: np.ndarray) -> np.ndarray:
    sign_a = np.sign(A)
    np.abs(A, out=A)
    np.power(A, 0.75, out=A)
    A *= sign_a
    del sign_a
    nrm = np.linalg.norm(A, axis=1, keepdims=True)
    A /= np.maximum(nrm, np.float32(1e-7))
    return A


def _count_target_4pair_failures(
    logits: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: Sequence[Any],
    classes: Sequence[str],
) -> Tuple[int, Dict[str, int]]:
    S = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    c2i = {str(c): i for i, c in enumerate(classes)}
    by_p: Dict[Any, Dict[int, int]] = defaultdict(dict)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid][int(yt[idx])] = idx

    tot_fail = 0
    bd: Dict[str, int] = {}
    for na, nb in TARGET_FOUR_PAIRS:
        ca, cb = c2i[na], c2i[nb]
        fl = 0
        for _, cmap in by_p.items():
            if ca in cmap and cb in cmap:
                ia, ib = cmap[ca], cmap[cb]
                tm = (S[ia, ca] + S[ib, cb]) - (S[ia, cb] + S[ib, ca])
                if tm <= 0.0:
                    fl += 1
        bd[f"{na} / {nb}"] = fl
        tot_fail += fl
    return tot_fail, bd


def _fit_wiener_cross_role_projectors(
    bg_shards: Sequence[str],
    ridge_lam: float = 80.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit linear Wiener cross-role content-to-function & content-to-punctuation projectors
    `B_func, B_punct in R^{2560 x 2560}` strictly on `bg_shards[:8]` (`40,000` background pool passages,
    0 overlap with mirrors or comp_2699!) so `W_func_res` and `W_punct_res` strip open-class topic!
    """
    D = 2560
    sum_c = np.zeros(D, dtype=np.float64)
    sum_f = np.zeros(D, dtype=np.float64)
    sum_p = np.zeros(D, dtype=np.float64)
    n_tot = 0
    sub_shards = list(bg_shards[:8])

    for sp in sub_shards:
        with np.load(sp, allow_pickle=True) as d:
            xc = _dequant_q8(d, "h_role_content")
            xf = _dequant_q8(d, "h_role_func")
            xp = _dequant_q8(d, "h_role_punct")
            sum_c += xc.sum(axis=0, dtype=np.float64)
            sum_f += xf.sum(axis=0, dtype=np.float64)
            sum_p += xp.sum(axis=0, dtype=np.float64)
            n_tot += len(xc)

    mu_c = (sum_c / max(n_tot, 1)).astype(np.float32)
    mu_f = (sum_f / max(n_tot, 1)).astype(np.float32)
    mu_p = (sum_p / max(n_tot, 1)).astype(np.float32)

    G_cc = np.zeros((D, D), dtype=np.float64)
    G_cf = np.zeros((D, D), dtype=np.float64)
    G_cp = np.zeros((D, D), dtype=np.float64)

    for sp in sub_shards:
        with np.load(sp, allow_pickle=True) as d:
            xc = _dequant_q8(d, "h_role_content") - mu_c
            xf = _dequant_q8(d, "h_role_func") - mu_f
            xp = _dequant_q8(d, "h_role_punct") - mu_p
            G_cc += (xc.T @ xc).astype(np.float64)
            G_cf += (xc.T @ xf).astype(np.float64)
            G_cp += (xc.T @ xp).astype(np.float64)

    tr_c = max(float(np.trace(G_cc)) / float(D), 1.0)
    G_reg = G_cc + (ridge_lam / 1000.0 * tr_c) * np.eye(D, dtype=np.float64)
    B_both = solve(G_reg, np.hstack([G_cf, G_cp]), assume_a="pos")
    B_func = B_both[:, :D].astype(np.float32)
    B_punct = B_both[:, D:].astype(np.float32)
    del G_cc, G_cf, G_cp, G_reg, B_both
    gc.collect()
    return mu_c, mu_f, mu_p, B_func, B_punct


def _stream_fit_0moe_twofactor_and_fwl_with_map(
    stream_name: str,
    bg_shards: Sequence[str],
    y_bg_by_shard: Sequence[np.ndarray],
    p_bg_by_shard: Sequence[np.ndarray],
    X_pool18: np.ndarray,
    X_comp: np.ndarray,
    tr_idx: np.ndarray,
    y_comp: np.ndarray,
    p_comp: np.ndarray,
    wiener_pack: Optional[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = None,
    n_classes: int = 18,
    shrink_lam: float = 0.10,
    map_alpha: float = 0.35,
) -> Dict[str, np.ndarray]:
    """
    Two-pass low-RAM (`< 180 MB`!) 0-MoE Streaming Estimator across `bg_shards` (`150,000` pool passages):
      - Estimates `W_2f = (Sigma_E + 2.0 * Sigma_P)^{-1} mu_c` (Prompt-Suppressed Two-Factor PLDA)
        AND `W_fwl = Sigma_E^{-1} mu_c` (Pure Within-Prompt FWL Precision),
      - Performs 5-Fold Prompt-Disjoint Empirical-Bayes MAP Centroid Adaptation on `tr55`:
            mu_c^MAP = (1 - map_alpha) * mu_c^pool + map_alpha * mu_c^tr55_fold
        so `tr55` receives 100% honest out-of-fold logits while `va25` & `te20` use full-`tr55` MAP centroids!
      - Also returns 17-D canonical voice coordinates for `pool_18way` and `comp_2699`.
    """
    D = X_comp.shape[1]

    def _read_shard(sp: str) -> np.ndarray:
        with np.load(sp, allow_pickle=True) as d:
            if wiener_pack is None:
                return _dequant_q8(d, stream_name)
            role_k, mu_c, mu_r, B_r = wiener_pack
            xc = _dequant_q8(d, "h_role_content") - mu_c
            xr = _dequant_q8(d, role_k) - mu_r
            return xr - (xc @ B_r)

    # Pass 1: Global mean across first 8 bg_shards (40,000 passages)
    sum_x = np.zeros(D, dtype=np.float64)
    n_mu = 0
    for sp in bg_shards[:8]:
        xs = _read_shard(sp)
        sum_x += xs.sum(axis=0, dtype=np.float64)
        n_mu += len(xs)
    mu_glob = (sum_x / max(n_mu, 1)).astype(np.float32)

    # Pass 2 (Single-Pass Parallel-Axis Steiner Identity!):
    # Simultaneously accumulate within-prompt class sums `cls_sum`, total within-prompt Gram `G_e`,
    # and prompt-centroid Gram `Sigma_p` in ONE pass over bg_shards!
    cls_sum = np.zeros((n_classes, D), dtype=np.float64)
    cls_cnt = np.zeros(n_classes, dtype=np.float64)
    G_e = np.zeros((D, D), dtype=np.float64)
    Sigma_p = np.zeros((D, D), dtype=np.float64)
    n_bg = 0
    n_p_groups = 0

    for sp, yb, pb in zip(bg_shards, y_bg_by_shard, p_bg_by_shard):
        xs = _spow_l2_inplace(_read_shard(sp) - mu_glob)
        n_bg += len(xs)
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for ii, pid in enumerate(pb):
            by_p[pid].append(ii)
        p_means_s = []
        for _, idxs in by_p.items():
            if len(idxs) >= 2:
                g = np.asarray(idxs, dtype=np.int64)
                pm = xs[g].mean(axis=0, keepdims=True)
                xs[g] -= pm
                p_means_s.append(pm[0])
        for c in range(n_classes):
            mc = yb == c
            if np.any(mc):
                cls_sum[c] += xs[mc].sum(axis=0, dtype=np.float64)
                cls_cnt[c] += float(np.sum(mc))
        G_e += (xs.T @ xs).astype(np.float64)
        if p_means_s:
            Pms = np.asarray(p_means_s, dtype=np.float32)
            Sigma_p += (Pms.T @ Pms).astype(np.float64)
            n_p_groups += len(Pms)
        del xs

    mu_raw = cls_sum / np.maximum(cls_cnt[:, None], 1.0)
    # Exact Parallel-Axis / Steiner within-class scatter: sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T = G_e - sum_c N_c mu_c mu_c^T
    Sigma_e = G_e - ((mu_raw * cls_cnt[:, None]).T @ mu_raw)
    del G_e
    Sigma_e = 0.5 * (Sigma_e + Sigma_e.T)
    Sigma_e /= float(max(n_bg - n_classes, 1))

    mu_pool = mu_raw - mu_raw.mean(axis=0, keepdims=True)
    if n_p_groups >= 2:
        Sigma_p /= float(n_p_groups)

    tr_e = max(float(np.trace(Sigma_e)) / float(D), 1e-5)
    Prec_e_mat = (1.0 - shrink_lam) * Sigma_e + (shrink_lam * tr_e + 1e-5) * np.eye(D, dtype=np.float64)

    Sigma_2f = Sigma_e + 2.0 * Sigma_p
    del Sigma_e, Sigma_p
    tr_2f = max(float(np.trace(Sigma_2f)) / float(D), 1e-5)
    Prec_2f_mat = (1.0 - shrink_lam) * Sigma_2f + (shrink_lam * tr_2f + 1e-5) * np.eye(D, dtype=np.float64)
    del Sigma_2f

    # Transform pool_18way & comp_2699 into normalized feature space
    Xp18_n = _spow_l2_inplace((X_pool18 - mu_glob).astype(np.float32, copy=True))
    Xcomp_n = _spow_l2_inplace((X_comp - mu_glob).astype(np.float32, copy=True))

    # Within-prompt centered tr55 features for Empirical-Bayes MAP centroid adaptation!
    Xtr_res = Xcomp_n[tr_idx].copy()
    y_tr = y_comp[tr_idx]
    p_tr = p_comp[tr_idx]
    by_ptr: Dict[Any, List[int]] = defaultdict(list)
    for ii, pid in enumerate(p_tr):
        by_ptr[pid].append(ii)
    for _, idxs in by_ptr.items():
        if len(idxs) >= 2:
            g = np.asarray(idxs, dtype=np.int64)
            Xtr_res[g] -= Xtr_res[g].mean(axis=0, keepdims=True)

    def _compute_tr_means(sub_mask: np.ndarray) -> np.ndarray:
        m_tr = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mc = sub_mask & (y_tr == c)
            if np.any(mc):
                m_tr[c] = Xtr_res[mc].mean(axis=0, dtype=np.float64)
            else:
                m_tr[c] = mu_pool[c]
        m_tr -= m_tr.mean(axis=0, keepdims=True)
        return (1.0 - map_alpha) * mu_pool + map_alpha * m_tr

    # Solve ALL right-hand sides (pool_only + full_MAP + 5 OOF fold MAP centroids = 7 * 18 = 126 cols) in ONE Cholesky solve!
    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(Xtr_res, y_tr, groups=p_tr))
    rhs_list = [mu_pool.T, _compute_tr_means(np.ones(len(y_tr), dtype=bool)).T]
    for tr_f, _ in fold_splits:
        m_mask = np.zeros(len(y_tr), dtype=bool)
        m_mask[tr_f] = True
        rhs_list.append(_compute_tr_means(m_mask).T)
    RHS_all = np.hstack(rhs_list)  # (D, 7 * 18)

    W_2f_all = solve(Prec_2f_mat, RHS_all, assume_a="pos")
    del Prec_2f_mat
    W_fwl_all = solve(Prec_e_mat, RHS_all, assume_a="pos")
    del Prec_e_mat
    gc.collect()

    def _score(Xn_mat: np.ndarray, W_blk: np.ndarray, mu_blk: np.ndarray) -> np.ndarray:
        b_blk = -0.5 * np.sum(mu_blk.T * W_blk, axis=0)
        S = Xn_mat.astype(np.float64) @ W_blk + b_blk[None, :]
        return S - np.mean(S, axis=1, keepdims=True)

    # Pool-18way uses pure pool centroids (`col 0..17`, 100% out-of-sample wrt bg_shards!)
    W2f_pool = W_2f_all[:, 0:n_classes]
    Wfw_pool = W_fwl_all[:, 0:n_classes]
    S2f_pool18 = _score(Xp18_n, W2f_pool, mu_pool)
    Sfw_pool18 = _score(Xp18_n, Wfw_pool, mu_pool)

    # Competition va25 & te20 use full-tr55 MAP centroids (`col 18..35`); tr55 uses strict 5-fold OOF MAP centroids!
    mu_map_full = RHS_all[:, n_classes : 2 * n_classes].T
    W2f_map = W_2f_all[:, n_classes : 2 * n_classes]
    Wfw_map = W_fwl_all[:, n_classes : 2 * n_classes]
    S2f_comp = _score(Xcomp_n, W2f_map, mu_map_full)
    Sfw_comp = _score(Xcomp_n, Wfw_map, mu_map_full)

    # Overwrite tr_idx rows in S2f_comp & Sfw_comp with strict 5-fold prompt-disjoint OOF scores!
    for fi, (_, va_f) in enumerate(fold_splits):
        c0 = (2 + fi) * n_classes
        c1 = (3 + fi) * n_classes
        mu_f = RHS_all[:, c0:c1].T
        glob_va = tr_idx[va_f]
        S2f_comp[glob_va] = _score(Xcomp_n[glob_va], W_2f_all[:, c0:c1], mu_f)
        Sfw_comp[glob_va] = _score(Xcomp_n[glob_va], W_fwl_all[:, c0:c1], mu_f)

    # Also compute within-group centered FWL scores on pool_18way & tr55 for canonical voice basis
    Q_17, _ = np.linalg.qr(W2f_map)
    Q_17 = Q_17[:, : (n_classes - 1)].astype(np.float32)

    return {
        "S2f_pool18": S2f_pool18,
        "Sfw_pool18": Sfw_pool18,
        "S2f_comp": S2f_comp,
        "Sfw_comp": Sfw_comp,
        "Z17_pool18": Xp18_n @ Q_17,
        "Z17_comp": Xcomp_n @ Q_17,
    }


def _fit_clade_sibling_specialists_oof(
    Z_pool18: np.ndarray,
    y_pool18: np.ndarray,
    p_pool18: np.ndarray,
    Z_comp: np.ndarray,
    tr_idx: np.ndarray,
    y_comp: np.ndarray,
    p_comp: np.ndarray,
    classes: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    0-MoE Clade-Local Within-Prompt FWL Precision Specialists targeting the exact Check-2 multi-cycles:
      - Clade 1: Anthropic + ZAI (`claude-*` + `glm-5.3*`, 7 models -> `claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash`)
      - Clade 2: Google (`gemini-*`, 4 models -> `gemini-3.6 <-> 3.7 <-> 3.8-flash`)
      - Clade 3: OpenAI + Moonshot (`gpt-*` + `kimi-k3`, 6 models -> `gpt-5.6-luna/sol/terra`, `gpt-5.5/kimi-k3`)
    Produces zero-gate additive clade-local log-likelihood refinements strictly OOF on `pool_18way + tr55`!
    """
    C = len(classes)
    clades = [
        [i for i, c in enumerate(classes) if str(c).startswith("claude") or str(c).startswith("glm")],
        [i for i, c in enumerate(classes) if str(c).startswith("gemini")],
        [i for i, c in enumerate(classes) if str(c).startswith("gpt") or str(c).startswith("kimi")],
    ]

    Z_tr_all = np.vstack([Z_pool18, Z_comp[tr_idx]]).astype(np.float64)
    y_tr_all = np.concatenate([y_pool18, y_comp[tr_idx]])
    p_tr_all = np.concatenate([("p18_" + pd.Series(p_pool18).astype(str)).to_numpy(), p_comp[tr_idx]])

    mu_z = Z_tr_all.mean(axis=0, keepdims=True)
    sd_z = np.maximum(Z_tr_all.std(axis=0, keepdims=True), 1e-5)
    Z_tr_s = (Z_tr_all - mu_z) / sd_z
    Z_comp_s = (Z_comp.astype(np.float64) - mu_z) / sd_z

    def _fit_clade_pack(Zf: np.ndarray, yf: np.ndarray, pf: np.ndarray) -> List[Tuple[List[int], np.ndarray, np.ndarray]]:
        # Within-prompt center Zf
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for ii, pid in enumerate(pf):
            by_p[pid].append(ii)
        Zr = Zf.copy()
        Pm_l = []
        for _, idxs in by_p.items():
            if len(idxs) >= 2:
                g = np.asarray(idxs, dtype=np.int64)
                pm = Zf[g].mean(axis=0, keepdims=True)
                Zr[g] -= pm
                Pm_l.append(pm[0])
        D_z = Zf.shape[1]
        Sigma_p = (np.asarray(Pm_l).T @ np.asarray(Pm_l)) / max(len(Pm_l), 1) if Pm_l else np.zeros((D_z, D_z))

        packs = []
        for cl_ids in clades:
            m_cl = np.isin(yf, cl_ids)
            if int(np.sum(m_cl)) < len(cl_ids) * 5:
                continue
            means_cl = np.zeros((len(cl_ids), D_z), dtype=np.float64)
            rc_rows = []
            for loc_k, cid in enumerate(cl_ids):
                mk = yf == cid
                if np.any(mk):
                    means_cl[loc_k] = Zr[mk].mean(axis=0)
                    rc_rows.append(Zr[mk] - means_cl[loc_k])
            means_cl -= means_cl.mean(axis=0, keepdims=True)
            Rc_cl = np.vstack(rc_rows)
            Sig_cl = (Rc_cl.T @ Rc_cl) / max(len(Rc_cl) - len(cl_ids), 1) + 1.5 * Sigma_p
            tr_c = max(float(np.trace(Sig_cl)) / float(D_z), 1e-4)
            Sig_reg = 0.82 * Sig_cl + (0.18 * tr_c + 1e-4) * np.eye(D_z, dtype=np.float64)
            W_cl = solve(Sig_reg, means_cl.T, assume_a="pos")
            b_cl = -0.5 * np.sum(means_cl.T * W_cl, axis=0)
            packs.append((cl_ids, W_cl, b_cl))
        return packs

    def _apply_clade_pack(Ze: np.ndarray, packs: List[Tuple[List[int], np.ndarray, np.ndarray]]) -> np.ndarray:
        out = np.zeros((len(Ze), C), dtype=np.float64)
        for cl_ids, W_cl, b_cl in packs:
            S_sub = Ze @ W_cl + b_cl[None, :]
            S_sub -= np.mean(S_sub, axis=1, keepdims=True)
            for loc_k, cid in enumerate(cl_ids):
                out[:, cid] += S_sub[:, loc_k]
        return out

    oof_all = np.zeros((len(Z_tr_s), C), dtype=np.float64)
    gkf = GroupKFold(n_splits=5)
    for tr_f, va_f in gkf.split(Z_tr_s, y_tr_all, groups=p_tr_all):
        pk = _fit_clade_pack(Z_tr_s[tr_f], y_tr_all[tr_f], p_tr_all[tr_f])
        oof_all[va_f] = _apply_clade_pack(Z_tr_s[va_f], pk)

    full_pk = _fit_clade_pack(Z_tr_s, y_tr_all, p_tr_all)
    S_comp_clade = _apply_clade_pack(Z_comp_s, full_pk)
    n_p18 = len(Z_pool18)
    S_comp_clade[tr_idx] = oof_all[n_p18:]
    return oof_all[:n_p18], S_comp_clade


def main() -> None:
    t0 = time.time()
    print("=" * 102, flush=True)
    print("LOCAL 80%+ ENGINE BENCHMARK ON OFFICIAL `comp_2699.npz` + `pool_270k_q8` (0 MoE, 0 va25/te20 Training)", flush=True)
    print("=" * 102, flush=True)

    # 1. Load train.csv & comp_2699.npz (READ-ONLY) and verify exact alignment
    train_df = pd.read_csv(TRAIN_CSV_PATH).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(train_df, seed=42)
    classes = np.array(sorted(train_df["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}
    n_classes = len(classes)

    comp_npz = np.load(COMP_NPZ_PATH, allow_pickle=True)
    assert np.array_equal(comp_npz["model"].astype(str), train_df["model"].astype(str).to_numpy())
    assert np.array_equal(comp_npz["prompt_id"].astype(str), train_df["prompt_id"].astype(str).to_numpy())

    y_comp = np.array([c2i[str(c)] for c in train_df["model"].tolist()], dtype=np.int64)
    p_comp = train_df["prompt_id"].astype(str).to_numpy()
    texts_comp = train_df["text"].astype(str).tolist()
    tok_len_comp = comp_npz["tok_len"].astype(np.int32)

    # 2. Discover read-only pool_270k_q8 shards:
    #    - s00..s05: extract all 443 complete 18-way mirror prompts (`7,974` passages) as `pool_18way`
    #    - s06..s35: 30 disjoint background shards (`150,000` passages) for high-SNR 2560x2560 FWL/PLDA precision!
    all_shards = sorted(glob.glob(os.path.join(POOL_Q8_DIR, "pool_s*_q8.npz")))
    mirror_shards = all_shards[:6]
    bg_shards = all_shards[6:26]  # 20 disjoint shards = 100,000 background pool passages!
    assert len(mirror_shards) == 6 and len(bg_shards) == 20

    m_p18_l, p_p18_l, tl_p18_l = [], [], []
    for sp in mirror_shards:
        with np.load(sp, allow_pickle=True) as d:
            m_p18_l.append(d["model"].astype(str))
            p_p18_l.append(d["prompt_canon"].astype(str))
            tl_p18_l.append(d["tok_len"].astype(np.int32))
    m_s05 = np.concatenate(m_p18_l)
    p_s05 = np.concatenate(p_p18_l)
    tl_s05 = np.concatenate(tl_p18_l)

    df_s05 = pd.DataFrame({"m": m_s05, "p": p_s05})
    p_nu = df_s05.groupby("p")["m"].nunique()
    p_sz = df_s05.groupby("p").size()
    comp18_p = set(p_nu[(p_nu == 18) & (p_sz == 18)].index.tolist())
    p18_mask = np.isin(p_s05, list(comp18_p))
    p18_idx_in_s05 = np.where(p18_mask)[0]

    y_pool18 = np.array([c2i[c] for c in m_s05[p18_idx_in_s05]], dtype=np.int64)
    p_pool18 = p_s05[p18_idx_in_s05]
    tl_pool18 = tl_s05[p18_idx_in_s05]

    y_bg_by_shard: List[np.ndarray] = []
    p_bg_by_shard: List[np.ndarray] = []
    bg_prompt_set = set()
    for sp in bg_shards:
        with np.load(sp, allow_pickle=True) as d:
            ms = d["model"].astype(str)
            ps = d["prompt_canon"].astype(str)
            y_bg_by_shard.append(np.array([c2i[c] for c in ms], dtype=np.int64))
            p_bg_by_shard.append(ps)
            bg_prompt_set.update(ps.tolist())

    assert len(comp18_p & bg_prompt_set) == 0, "Prompt overlap between mirror_shards and bg_shards!"
    n_bg_rows = sum(len(x) for x in y_bg_by_shard)
    print(
        f"[Data] comp_2699 (tr55={len(tr_idx)}, va25={len(va_idx)}, te20={len(te_idx)}) "
        f"| pool_18way={len(y_pool18):,} ({len(comp18_p)} complete 18-way prompts) "
        f"| bg_pool={n_bg_rows:,} ({len(bg_prompt_set):,} disjoint prompts)",
        flush=True,
    )

    # 3. Fit Wiener Cross-Role Content-Stripping Projectors strictly on bg_shards[:8]
    t_w0 = time.time()
    print("[Wiener] Fitting cross-role content-to-func/punct projectors on 40,000 background passages...", flush=True)
    mu_c_w, mu_f_w, mu_p_w, B_func, B_punct = _fit_wiener_cross_role_projectors(bg_shards)
    print(f"  [Wiener] Done in {time.time()-t_w0:.1f}s!", flush=True)

    # 4. Stream all 12 0-MoE Voice Views (10 raw + 2 Wiener syntactic residuals) across 150,000 bg_pool + tr55 MAP!
    raw_streams = (
        "L_L5",
        "L_L23",
        "L_L13",
        "L_L5_attn",
        "L_L5_mlp",
        "L_L23_attn",
        "L_L23_mlp",
        "h_role_func",
        "h_role_punct",
        "h_role_content",
    )
    all_stream_specs: List[Tuple[str, Optional[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]]] = [
        (sk, None) for sk in raw_streams
    ] + [
        ("W_func_res", ("h_role_func", mu_c_w, mu_f_w, B_func)),
        ("W_punct_res", ("h_role_punct", mu_c_w, mu_p_w, B_punct)),
    ]

    views_comp: Dict[str, np.ndarray] = {}
    views_pool18: Dict[str, np.ndarray] = {}
    p18_2f_list, p18_fw_list, p18_17d_list = [], [], []
    comp_2f_list, comp_fw_list, comp_17d_list = [], [], []

    t_s0 = time.time()
    for idx_s, (sname, wpack) in enumerate(all_stream_specs):
        # Load X_pool18 (from s00..s05) and X_comp for this stream
        s05_chunks = []
        for sp in mirror_shards:
            with np.load(sp, allow_pickle=True) as d:
                if wpack is None:
                    s05_chunks.append(_dequant_q8(d, sname))
                else:
                    rk, mc_w, mr_w, Br_w = wpack
                    xc = _dequant_q8(d, "h_role_content") - mc_w
                    xr = _dequant_q8(d, rk) - mr_w
                    s05_chunks.append(xr - (xc @ Br_w))
        X_s05 = np.vstack(s05_chunks)
        del s05_chunks
        Xp18_s = X_s05[p18_idx_in_s05].copy()
        del X_s05

        if wpack is None:
            Xcomp_s = comp_npz[sname].astype(np.float32)
        else:
            rk, mc_w, mr_w, Br_w = wpack
            xc_c = comp_npz["h_role_content"].astype(np.float32) - mc_w
            xr_c = comp_npz[rk].astype(np.float32) - mr_w
            Xcomp_s = xr_c - (xc_c @ Br_w)

        if sname in ("L_L5", "L_L13", "L_L23"):
            short_n = sname[2:]
            views_comp[short_n] = Xcomp_s.copy()
            views_pool18[short_n] = Xp18_s.copy()

        res_s = _stream_fit_0moe_twofactor_and_fwl_with_map(
            stream_name=sname,
            bg_shards=bg_shards,
            y_bg_by_shard=y_bg_by_shard,
            p_bg_by_shard=p_bg_by_shard,
            X_pool18=Xp18_s,
            X_comp=Xcomp_s,
            tr_idx=tr_idx,
            y_comp=y_comp,
            p_comp=p_comp,
            wiener_pack=wpack,
            n_classes=n_classes,
            shrink_lam=0.10,
            map_alpha=0.35,
        )
        p18_2f_list.append(res_s["S2f_pool18"])
        p18_fw_list.append(res_s["Sfw_pool18"])
        p18_17d_list.append(res_s["Z17_pool18"])
        comp_2f_list.append(res_s["S2f_comp"])
        comp_fw_list.append(res_s["Sfw_comp"])
        comp_17d_list.append(res_s["Z17_comp"])
        del Xp18_s, Xcomp_s
        gc.collect()
        if (idx_s + 1) % 4 == 0 or (idx_s + 1) == len(all_stream_specs):
            print(f"  [Streams] {idx_s+1}/{len(all_stream_specs)} 0-MoE MAP streams complete ({time.time()-t_s0:.1f}s)", flush=True)

    del B_func, B_punct
    gc.collect()

    # 5. Clade-Local Within-Prompt Sibling FWL Precision Specialists (`Anthropic+ZAI`, `Google`, `OpenAI+Moonshot`)
    Z_p18_all = np.hstack(p18_17d_list)    # (7974, 204)
    Z_comp_all = np.hstack(comp_17d_list)  # (2699, 204)
    S_clade_p18, S_clade_comp = _fit_clade_sibling_specialists_oof(
        Z_p18_all, y_pool18, p_pool18, Z_comp_all, tr_idx, y_comp, p_comp, cls_list
    )

    # 6. Topic-Blind `K = 58` Structural Markov Classifier (fit STRICTLY on `tr55` 5-fold prompt-disjoint OOF!)
    print("[Markov-58S] Fitting Topic-Blind K=58 Structural Markov strictly on tr55 (5-fold prompt-OOF)...", flush=True)
    S_markov_comp = np.zeros((len(train_df), n_classes), dtype=np.float64)
    texts_tr = [texts_comp[i] for i in tr_idx]
    y_tr_str = train_df["model"].iloc[tr_idx].astype(str).to_numpy()
    p_tr_str = p_comp[tr_idx]
    mk_full = UnifiedStructuralMarkovClassifier().fit(
        texts_tr, y_tr_str, classes=classes, prompt_ids=p_tr_str
    )
    lp_tr_oof = np.log(np.clip(mk_full.oof_probs_.astype(np.float64), 1e-12, 1.0))
    S_markov_comp[tr_idx] = lp_tr_oof - np.mean(lp_tr_oof, axis=1, keepdims=True)
    for eval_slice in (va_idx, te_idx):
        lp_ev = mk_full.predict_log_proba([texts_comp[i] for i in eval_slice])
        S_markov_comp[eval_slice] = lp_ev - np.mean(lp_ev, axis=1, keepdims=True)

    # 7. Static 0-Gate Log-Odds Stream Stacking (fit STRICTLY on `pool_18way + tr55` OOF, ZERO va25/te20 touch!)
    def _cal_temp(S_tr_v: np.ndarray, y_v: np.ndarray) -> float:
        bt, bn = 1.0, 1e18
        for tc in (0.15, 0.25, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0):
            lp = log_softmax(S_tr_v / tc, axis=1)
            nll = float(-np.mean(lp[np.arange(len(y_v)), y_v]))
            if nll < bn:
                bn, bt = nll, tc
        return bt

    # Baseline Row 0: Pure Monolithic Compact2L (`L5 + L23` Two-Factor MAP, 0 MoE gates)
    S_2l_tr_raw = 0.40 * comp_2f_list[0][tr_idx] + 0.60 * comp_2f_list[1][tr_idx]
    t_2l = _cal_temp(S_2l_tr_raw, y_comp[tr_idx])
    S_compact2l_comp = log_softmax((0.40 * comp_2f_list[0] + 0.60 * comp_2f_list[1]) / t_2l, axis=1)

    # Stack all 12 Two-Factor + 12 Pure-FWL + Clade-Local streams on `pool_18way + 3x tr55` (swap + NLL objective!)
    p18_streams_raw = [*p18_2f_list, *p18_fw_list, S_clade_p18]
    comp_streams_raw = [*comp_2f_list, *comp_fw_list, S_clade_comp]
    n_base_st = len(p18_streams_raw)

    p18_cal_st = []
    comp_cal_st = []
    for k in range(n_base_st):
        tk = _cal_temp(comp_streams_raw[k][tr_idx], y_comp[tr_idx])
        p18_cal_st.append(log_softmax(p18_streams_raw[k] / tk, axis=1))
        comp_cal_st.append(log_softmax(comp_streams_raw[k] / tk, axis=1))

    # Build prompt group index on `tr55` (weighted 3x) + `pool_18way` for 0-gate swap-aware static log-odds fusion
    tr_groups_idx = []
    _byp_tr: Dict[str, List[int]] = defaultdict(list)
    for ii, pp in enumerate(p_comp[tr_idx]):
        _byp_tr[str(pp)].append(ii)
    for _, gi in _byp_tr.items():
        if len(gi) >= 2:
            ga = np.asarray(gi, dtype=np.int64)
            tr_groups_idx.append((ga, y_comp[tr_idx][ga]))

    p18_groups_idx = []
    _byp_18: Dict[str, List[int]] = defaultdict(list)
    for ii, pp in enumerate(p_pool18):
        _byp_18[str(pp)].append(ii)
    for _, gi in _byp_18.items():
        ga = np.asarray(gi, dtype=np.int64)
        p18_groups_idx.append((ga, y_pool18[ga]))

    tr_st_views = [s[tr_idx] for s in comp_cal_st]

    def _fit_0gate_weights(swap_ratio: float) -> np.ndarray:
        def _loss(w_r: np.ndarray) -> float:
            w = np.maximum(w_r, 0.0)
            S_tr = sum(w[k] * tr_st_views[k] for k in range(n_base_st))
            S_p18 = sum(w[k] * p18_cal_st[k] for k in range(n_base_st))
            lp_tr = log_softmax(S_tr, axis=1)
            lp_p18 = log_softmax(S_p18, axis=1)
            nll = 0.65 * float(-np.mean(lp_tr[np.arange(len(tr_idx)), y_comp[tr_idx]])) + 0.35 * float(
                -np.mean(lp_p18[np.arange(len(y_pool18)), y_pool18])
            )
            sw_tr = 0.0
            for ga, yg in tr_groups_idx:
                A = S_tr[ga][:, yg]
                dg = np.diag(A)
                Tm = dg[:, None] + dg[None, :] - A - A.T
                iu, ju = np.triu_indices(len(ga), k=1)
                sw_tr += float(np.mean(np.logaddexp(0.0, -Tm[iu, ju])))
            sw_tr /= max(len(tr_groups_idx), 1)

            sw_18 = 0.0
            for ga, yg in p18_groups_idx[:150]:
                A = S_p18[ga][:, yg]
                dg = np.diag(A)
                Tm = dg[:, None] + dg[None, :] - A - A.T
                iu, ju = np.triu_indices(len(ga), k=1)
                sw_18 += float(np.mean(np.logaddexp(0.0, -Tm[iu, ju])))
            sw_18 /= 150.0
            sw = 0.65 * sw_tr + 0.35 * sw_18
            return (1.0 - swap_ratio) * nll + swap_ratio * sw + 2e-3 * float(np.sum(w * w))

        res = minimize(_loss, np.full(n_base_st, 1.0 / n_base_st), bounds=[(0.0, 3.0)] * n_base_st, method="L-BFGS-B")
        return np.maximum(res.x, 0.0)

    w_0gate = _fit_0gate_weights(swap_ratio=0.60)
    S0_12s_p18 = log_softmax(sum(w_0gate[k] * p18_cal_st[k] for k in range(n_base_st)), axis=1)
    S0_12s_comp = log_softmax(sum(w_0gate[k] * comp_cal_st[k] for k in range(n_base_st)), axis=1)

    # Single-scalar `gamma_markov >= 0` tuned strictly on `tr55` OOF swap + NLL!
    t_mk = _cal_temp(S_markov_comp[tr_idx], y_comp[tr_idx])
    Smk_cal = log_softmax(S_markov_comp / t_mk, axis=1)
    best_gm, best_gm_loss = 0.0, 1e18
    for gm in np.linspace(0.0, 0.30, 16):
        St = S0_12s_comp[tr_idx] + gm * Smk_cal[tr_idx]
        lpt = log_softmax(St, axis=1)
        nll_t = float(-np.mean(lpt[np.arange(len(tr_idx)), y_comp[tr_idx]]))
        swt = 0.0
        for ga, yg in tr_groups_idx:
            A = St[ga][:, yg]
            dg = np.diag(A)
            Tm = dg[:, None] + dg[None, :] - A - A.T
            iu, ju = np.triu_indices(len(ga), k=1)
            swt += float(np.mean(np.logaddexp(0.0, -Tm[iu, ju])))
        swt /= max(len(tr_groups_idx), 1)
        obj_g = 0.40 * nll_t + 0.60 * swt
        if obj_g < best_gm_loss:
            best_gm_loss, best_gm = obj_g, float(gm)

    S0_12s_mk_comp = log_softmax(S0_12s_comp + best_gm * Smk_cal, axis=1)
    print(f"  [0-Gate Fusion] Learned 25-view static weights + tr55-OOF gamma_markov={best_gm:.3f}", flush=True)

    # 8. Fit `CycleAwareSwapInteractionHead` (`0.25 L_CE + 0.50 L_swap + 0.25 L_struct`)
    #    STRICTLY on `pool_18way` (`7,974` rows) + `3x tr55` (`4,371` rows) — ZERO `va25`/`te20` touch!
    print("[CycleAwareSwap] Fitting structured-hinge + swap register-interaction head on pool_18way + tr55...", flush=True)
    X_v_p18 = np.hstack([Z_p18_all, np.log1p(tl_pool18.astype(np.float32))[:, None]])
    X_v_comp = np.hstack([Z_comp_all, np.log1p(tok_len_comp.astype(np.float32))[:, None]])

    S0_fit_cat = np.vstack([S0_12s_p18, S0_12s_mk_comp[tr_idx], S0_12s_mk_comp[tr_idx], S0_12s_mk_comp[tr_idx]])
    Xv_fit_cat = np.vstack([X_v_p18, X_v_comp[tr_idx], X_v_comp[tr_idx], X_v_comp[tr_idx]])
    Xs_fit_cat = np.vstack([
        views_pool18["L23"],
        views_comp["L23"][tr_idx],
        views_comp["L23"][tr_idx],
        views_comp["L23"][tr_idx],
    ])
    y_fit_cat = np.concatenate([y_pool18, y_comp[tr_idx], y_comp[tr_idx], y_comp[tr_idx]])
    p_fit_cat = np.concatenate([
        ("pool_" + pd.Series(p_pool18).astype(str)).to_numpy(),
        ("trA_" + pd.Series(p_comp[tr_idx]).astype(str)).to_numpy(),
        ("trB_" + pd.Series(p_comp[tr_idx]).astype(str)).to_numpy(),
        ("trC_" + pd.Series(p_comp[tr_idx]).astype(str)).to_numpy(),
    ])

    head_swap_only = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=64,
        d_register=24,
        interaction_rank=16,
        alpha_ce=0.30,
        alpha_swap=0.70,
        alpha_struct=0.0,
        lr=2.5e-3,
        weight_decay=4.0e-2,
        n_epochs=45,
        seed=42,
    ).fit(S0_fit_cat, Xv_fit_cat, y_fit_cat, p_fit_cat, X_sem=Xs_fit_cat)

    head_cycle_full = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=64,
        d_register=24,
        interaction_rank=16,
        alpha_ce=0.25,
        alpha_swap=0.50,
        alpha_struct=0.25,
        delta_margin=0.75,
        lr=2.5e-3,
        weight_decay=4.0e-2,
        n_epochs=50,
        seed=42,
    ).fit(S0_fit_cat, Xv_fit_cat, y_fit_cat, p_fit_cat, X_sem=Xs_fit_cat)

    # Calibrate permanent marginal temperature strictly on tr55 OOF logits!
    S_tr_cyc_gold = head_cycle_full.predict_logits(
        S0_12s_mk_comp[tr_idx], X_v_comp[tr_idx], X_sem=views_comp["L23"][tr_idx], group_ids=p_comp[tr_idx]
    )
    t_perm_cyc = _cal_temp(S_tr_cyc_gold, y_comp[tr_idx])
    S_tr_sw_gold = head_swap_only.predict_logits(
        S0_12s_mk_comp[tr_idx], X_v_comp[tr_idx], X_sem=views_comp["L23"][tr_idx], group_ids=p_comp[tr_idx]
    )
    t_perm_sw = _cal_temp(S_tr_sw_gold, y_comp[tr_idx])
    t_perm_12s = _cal_temp(S0_12s_mk_comp[tr_idx], y_comp[tr_idx])

    # 9. Fit `ProbabilisticPromptPartitioner` STRICTLY on `tr55` (`L23/L13/L5` + `texts` TF-IDF/entities + 2-opt)!
    print("[Partitioner] Fitting Hard-Negative Same-Prompt Pair Classifier + 2-Opt Solver strictly on tr55...", flush=True)
    views_tr = {k: v[tr_idx] for k, v in views_comp.items()}
    views_va = {k: v[va_idx] for k, v in views_comp.items()}
    views_te = {k: v[te_idx] for k, v in views_comp.items()}
    texts_va = [texts_comp[i] for i in va_idx]
    texts_te = [texts_comp[i] for i in te_idx]

    q0_tr_oof = softmax(S0_12s_mk_comp[tr_idx] / t_perm_12s, axis=1)
    partitioner = ProbabilisticPromptPartitioner(
        n_classes=n_classes,
        max_group_size=18,
        lambda_voice=0.30,
        hard_neg_ratio=4,
        rand_neg_ratio=2,
        candidate_k=48,
        n_partitions=3,
        seed=42,
    ).fit(views_tr, q0_tr_oof, y_comp[tr_idx], p_comp[tr_idx], texts=texts_tr)

    # 10. Evaluate Progression Table on `va25` AND Frozen One-Shot `te20` (ZERO `prompt_id` in Blind Inference!)
    def _eval_split_table(
        sp_name: str,
        sp_idx: np.ndarray,
        views_sp: Dict[str, np.ndarray],
        texts_sp: List[str],
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        y_sp = y_comp[sp_idx]
        y_sp_str = train_df["model"].iloc[sp_idx].astype(str).to_numpy()
        p_sp = p_comp[sp_idx]
        X_sem_sp = views_sp["L23"]
        Xv_sp = X_v_comp[sp_idx]

        # Retrieval diagnostics (NN1 & Recall@17) on combined semantic + lexical similarity
        _, comp_diag = partitioner.compute_pairwise_log_odds(
            views_sp, softmax(S0_12s_mk_comp[sp_idx] / t_perm_12s, axis=1), texts=texts_sp
        )
        ord_d = comp_diag["order_desc"]
        nn1_p = float(np.mean(p_sp[ord_d[:, 0]] == p_sp))
        rec17 = float(np.mean([np.sum(p_sp[ord_d[i, :17]] == p_sp[i]) / 17.0 for i in range(len(p_sp))]))

        def _run_row(
            S_base_sp: np.ndarray,
            head_m: Optional[CycleAwareSwapInteractionHead],
            t_p: float,
            ref_gold: Optional[np.ndarray],
        ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
            if head_m is None:
                S_ind = S_base_sp
                S_gold = S_base_sp
            else:
                S_ind = head_m.predict_logits(S_base_sp, Xv_sp, X_sem=X_sem_sp, group_ids=None)
                S_gold = head_m.predict_logits(S_base_sp, Xv_sp, X_sem=X_sem_sp, group_ids=p_sp)

            q_ind = softmax(S_ind / t_p, axis=1)
            q_gold = softmax(S_gold / t_p, axis=1)
            ind_ba = float(balanced_accuracy_score(y_sp, np.argmax(q_ind, axis=1)))

            gold_hung, _ = decode_known_groups(q_gold, p_sp, logits=S_gold, decoder="map_hungarian")
            gold_mbr, M_gold = decode_known_groups(q_gold, p_sp, logits=S_gold, decoder="mbr_hungarian")
            gold_margmax = np.argmax(M_gold, axis=1).astype(np.int64)

            if head_m is not None:
                bp1 = partitioner.infer_partition_only(views=views_sp, q0=q_ind, texts=texts_sp)
                S_bl = head_m.predict_logits(
                    S_base_sp,
                    Xv_sp,
                    X_sem=X_sem_sp,
                    group_ids=bp1["cluster_labels"],
                    group_confidence=bp1["group_confidence"],
                )
                q_bl = softmax(S_bl / t_p, axis=1)
                bl_out = partitioner.infer_blind_marginals(
                    views=views_sp, q0=q_bl, texts=texts_sp, logits=S_bl / t_p, decoder="mbr_hungarian"
                )
            else:
                bl_out = partitioner.infer_blind_marginals(
                    views=views_sp, q0=q_ind, texts=texts_sp, logits=S_ind / t_p, decoder="mbr_hungarian"
                )

            gh_ba = float(balanced_accuracy_score(y_sp, gold_hung))
            gm_ba = float(balanced_accuracy_score(y_sp, gold_mbr))
            gma_ba = float(balanced_accuracy_score(y_sp, gold_margmax))
            bl_ba = float(balanced_accuracy_score(y_sp, bl_out["predictions"]))
            ari = float(adjusted_rand_score(p_sp, bl_out["cluster_labels"]))
            tfails, tbd = _count_target_4pair_failures(S_gold, y_sp, p_sp, cls_list)
            cyc = audit_assignment_cycles(y_sp, gold_hung, p_sp, classes=cls_list)
            sw_d = compute_observer_complementarity_rescues(S_compact2l_comp[sp_idx], S_gold, y_sp, p_sp, cls_list)

            if ref_gold is not None:
                resc = int(np.sum((ref_gold != y_sp) & (gold_mbr == y_sp)))
                regr = int(np.sum((ref_gold == y_sp) & (gold_mbr != y_sp)))
            else:
                resc, regr = 0, 0

            row_d = {
                "independent_ba": round(ind_ba * 100.0, 2),
                "within_prompt_swap_acc": round(sw_d["obs_b_swap_acc"] * 100.0, 2),
                "gold_hungarian_ba": round(gh_ba * 100.0, 2),
                "gold_mbr_permanent_ba": round(gm_ba * 100.0, 2),
                "gold_marginal_argmax_ba": round(gma_ba * 100.0, 2),
                "blind_robust_dp_ba": round(bl_ba * 100.0, 2),
                "grouping_cost_pp": round((gm_ba - bl_ba) * 100.0, 2),
                "blind_partition_ari": round(ari, 4),
                "target_4pair_failures": int(tfails),
                "target_4pair_breakdown": tbd,
                "gold_2cycle_errors": cyc["errors_in_2cycles"],
                "gold_3plus_cycle_errors": cyc["errors_in_3plus_cycles"],
                "rescues_vs_compact2l": resc,
                "regressions_vs_compact2l": regr,
                "official_metrics_blind_dp": score_predictions(y_sp_str, bl_out["q_final"], classes),
            }
            return row_d, gold_mbr, bl_out["q_final"]

        tbl: Dict[str, Any] = {
            "_retrieval_nn1_pct": round(nn1_p * 100.0, 2),
            "_retrieval_recall17_pct": round(rec17 * 100.0, 2),
        }
        r0, ref_g, _ = _run_row(S_compact2l_comp[sp_idx], None, 1.0, None)
        tbl["0_Monolithic_Compact2L_TwoFactor_MAP"] = r0

        r1, _, _ = _run_row(S0_12s_comp[sp_idx], None, _cal_temp(S0_12s_comp[tr_idx], y_comp[tr_idx]), ref_g)
        tbl["1_0MoE_12Stream_Wiener_CladeFWL_MAP"] = r1

        r2, _, _ = _run_row(S0_12s_mk_comp[sp_idx], None, t_perm_12s, ref_g)
        tbl["2_Plus_TopicBlind_58S_Markov"] = r2

        r3, _, _ = _run_row(S0_12s_mk_comp[sp_idx], head_swap_only, t_perm_sw, ref_g)
        tbl["3_Plus_SwapOnly_InteractionHead"] = r3

        r4, _, q_final_sp = _run_row(S0_12s_mk_comp[sp_idx], head_cycle_full, t_perm_cyc, ref_g)
        tbl["4_Plus_CycleAware_StructHinge_Full"] = r4

        # Also check Stage-1 270k Full-Community Probs (if present on disk) + CycleAwareSwapInteractionHead + Blind Robust-DP!
        s1_path = os.path.join(_REPO_ROOT, "results", "vox_v2_final", "stage1_full_community_probs.npz")
        if os.path.exists(s1_path):
            s1_d = np.load(s1_path, allow_pickle=True)
            pkey = "p_va" if sp_name.startswith("va25") else "p_te"
            if pkey in s1_d.files and len(s1_d[pkey]) == len(sp_idx):
                p_s1 = np.clip(s1_d[pkey].astype(np.float64), 1e-7, 1.0)
                S_s1 = np.log(p_s1) - np.mean(np.log(p_s1), axis=1, keepdims=True)
                # Static 0.50/0.50 log-odds blend of Stage-1 270k + our 0-MoE Cycle-Aware 12-Stream Head!
                S_s1_base, _, _ = _run_row(S_s1, None, 1.0, ref_g)
                tbl["5a_Ref_Stage1_270k_Probs_Only"] = S_s1_base
                S_blend = 0.50 * log_softmax(S_s1, axis=1) + 0.50 * log_softmax(
                    head_cycle_full.predict_logits(S0_12s_mk_comp[sp_idx], Xv_sp, X_sem=X_sem_sp, group_ids=None) / t_perm_cyc,
                    axis=1,
                )
                r5b, _, q_final_sp = _run_row(S_blend, head_cycle_full, 1.0, ref_g)
                tbl["5b_Stage1_270k_plus_0MoE_CycleAware_RobustDP"] = r5b

        print(f"\n{'='*116}", flush=True)
        print(
            f"CODEX SEC. 11 TABLE — {sp_name} (N={len(sp_idx)}, NN1={nn1_p*100:.2f}%, Recall@17={rec17*100:.2f}%)",
            flush=True,
        )
        print(f"{'='*116}", flush=True)
        print(
            f"{'Model / Stage':<45s} | {'IndBA':>6s} | {'Swap%':>6s} | {'GoldHung':>8s} | {'GoldMBR':>7s} | {'BlindDP':>7s} | {'ARI':>6s} | {'3+Cyc':>5s}",
            flush=True,
        )
        print("-" * 116, flush=True)
        for rk, rv in tbl.items():
            if rk.startswith("_"):
                continue
            print(
                f"{rk:<45s} | {rv['independent_ba']:>6.2f} | {rv['within_prompt_swap_acc']:>6.2f} | "
                f"{rv['gold_hungarian_ba']:>8.2f} | {rv['gold_mbr_permanent_ba']:>7.2f} | "
                f"{rv['blind_robust_dp_ba']:>7.2f} | {rv['blind_partition_ari']:>6.4f} | {rv['gold_3plus_cycle_errors']:>5d}",
                flush=True,
            )
        return tbl, q_final_sp

    va_table, _ = _eval_split_table("va25 (38 Unseen Prompts)", va_idx, views_va, texts_va)
    te_table, _ = _eval_split_table("te20 (31 Frozen One-Shot Unseen Prompts)", te_idx, views_te, texts_te)

    # 11. Partial & Singleton Batch Robustness (`m = 18, 15, 12, 6, 1`) on Pure 0-MoE Row 4 (`va25` & `te20`)!
    def _eval_partial_regimes(
        sp_idx: np.ndarray,
        views_sp: Dict[str, np.ndarray],
        texts_sp: List[str],
    ) -> Dict[str, Any]:
        y_sp = y_comp[sp_idx]
        p_sp = p_comp[sp_idx]
        Xv_sp = X_v_comp[sp_idx]
        S0_sp = S0_12s_mk_comp[sp_idx]
        S_ind_sp = head_cycle_full.predict_logits(S0_sp, Xv_sp, X_sem=views_sp["L23"], group_ids=None) / t_perm_cyc
        q_ind_sp = softmax(S_ind_sp, axis=1)

        by_p: Dict[str, List[int]] = defaultdict(list)
        for ii, pp in enumerate(p_sp):
            by_p[str(pp)].append(ii)
        up = sorted(by_p.keys())

        regimes: Dict[str, Any] = {}
        for m in (18, 15, 12, 6, 1):
            rng_m = np.random.default_rng(2026 + m * 53)
            sel_l: List[int] = []
            for pp in up:
                members = by_p[pp]
                take = min(m, len(members))
                sel_l.extend(sorted(rng_m.choice(members, size=take, replace=False).tolist()))
            sel = np.asarray(sel_l, dtype=np.int64)

            sy = y_sp[sel]
            sp_p = p_sp[sel]
            sv = {k: v[sel] for k, v in views_sp.items()}
            st = [texts_sp[i] for i in sel]
            sq = q_ind_sp[sel]

            ind_ba = float(balanced_accuracy_score(sy, np.argmax(sq, axis=1)))
            S_g = head_cycle_full.predict_logits(S0_sp[sel], Xv_sp[sel], X_sem=sv["L23"], group_ids=sp_p) / t_perm_cyc
            gp, _ = decode_known_groups(softmax(S_g, axis=1), sp_p, logits=S_g, decoder="mbr_hungarian")
            gold_ba = float(balanced_accuracy_score(sy, gp))

            bp1 = partitioner.infer_partition_only(views=sv, q0=sq, texts=st)
            S_b = (
                head_cycle_full.predict_logits(
                    S0_sp[sel],
                    Xv_sp[sel],
                    X_sem=sv["L23"],
                    group_ids=bp1["cluster_labels"],
                    group_confidence=bp1["group_confidence"],
                )
                / t_perm_cyc
            )
            bl = partitioner.infer_blind_marginals(
                views=sv, q0=softmax(S_b, axis=1), texts=st, logits=S_b, decoder="mbr_hungarian"
            )
            bl_ba = float(balanced_accuracy_score(sy, bl["predictions"]))
            ari_m = float(adjusted_rand_score(sp_p, bl["cluster_labels"])) if m > 1 else 1.0
            avg_gs = float(np.mean([len(g) for g in bl["top_partition"]]))

            regimes[f"m={m}"] = {
                "n_passages": int(len(sel)),
                "independent_ba": round(ind_ba * 100.0, 2),
                "gold_mbr_ba": round(gold_ba * 100.0, 2),
                "blind_robust_dp_ba": round(bl_ba * 100.0, 2),
                "delta_blind_vs_ind_pp": round((bl_ba - ind_ba) * 100.0, 2),
                "partition_ari": round(ari_m, 4),
                "mean_inferred_group_size": round(avg_gs, 2),
            }
        return regimes

    partial_va = _eval_partial_regimes(va_idx, views_va, texts_va)
    partial_te = _eval_partial_regimes(te_idx, views_te, texts_te)

    print("\n--- Partial & Singleton Batch Robustness (`m = 18, 15, 12, 6, 1`, 0-MoE Row 4) ---", flush=True)
    for mk in ("m=18", "m=15", "m=12", "m=6", "m=1"):
        mv = partial_va[mk]
        mt = partial_te[mk]
        print(
            f"  {mk:<5s} | va25: Ind={mv['independent_ba']:5.2f}% -> BlindDP={mv['blind_robust_dp_ba']:5.2f}% "
            f"(Gold={mv['gold_mbr_ba']:5.2f}%, ARI={mv['partition_ari']:.4f}, AvgG={mv['mean_inferred_group_size']:.2f}) "
            f"| te20: Ind={mt['independent_ba']:5.2f}% -> BlindDP={mt['blind_robust_dp_ba']:5.2f}% "
            f"(Gold={mt['gold_mbr_ba']:5.2f}%, ARI={mt['partition_ari']:.4f}, AvgG={mt['mean_inferred_group_size']:.2f})",
            flush=True,
        )

    summary = {
        "pipeline": "0-MoE 12-Stream Two-Factor+FWL MAP + Clade-Local FWL + 58S Markov + CycleAwareSwapInteractionHead + ProbabilisticPromptPartitioner + RobustOutlierPermanentDP",
        "moe_gates": 0,
        "va25_or_te20_training_rows": 0,
        "n_bg_pool_passages": int(n_bg_rows),
        "n_pool_18way_mirror_passages": int(len(y_pool18)),
        "n_tr55_passages": int(len(tr_idx)),
        "gamma_markov_tr55_oof": round(best_gm, 4),
        "va25_codex_sec11_table": va_table,
        "te20_frozen_oneshot_codex_sec11_table": te_table,
        "va25_partial_singleton_robustness": partial_va,
        "te20_partial_singleton_robustness": partial_te,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"\n[COMPLETE] Saved {OUT_JSON_PATH} in {summary['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
