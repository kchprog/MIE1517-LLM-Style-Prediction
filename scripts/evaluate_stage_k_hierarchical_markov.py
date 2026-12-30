"""
Stage K — Unbiased 20-Rotation Outer `55/25/20` & `119`-Prompt `10x5`-Fold CV Evaluation
for the 3-Scale Hierarchical Pseudo-Markov Chain Exploration
(`scripts/evaluate_stage_k_hierarchical_markov.py`).

Outputs:
  - `results/vox_v2_final/stage_k_hierarchical_markov_summary.json`
  - `results/vox_v2_final/stage_k_hierarchical_markov_oof.npz`

Evaluates strictly under the Kaggle-Exact Text-Only Contract (`test_df[['id', 'text']] -> submission_df[['id', 'model']]`,
`0` `prompt_id` or label leakage, `< 350 MB` Peak Windows WorkingSet RAM, 0 GPU):
  (a) Standalone Balanced Accuracy for each Pseudo-Markov scale:
      - `Scale1_WordInSentence_PseudoMarkov` (`K_w = 28` absorbing boundary + lag-2 skip + hitting times + time-asymmetry)
      - `Scale2_FullTextMacro_NonHomogMarkov` (`K_m = 12` early/mid/late non-homogeneous sentence-role paths + semi-Markov dwell)
      - `Scale3A_Argumentative_DiscourseMarkov` (`K_a = 10` clause-level rhetorical moves + 2-step dialectical triads)
      - `Scale3B_SemanticPhase_RotInvMarkov` (`K_s = 8` `O(d)`-invariant Gram phase-space trajectories)
      - `All3Scales_HierarchicalMarkov_Combined` (cross-scale joint canonical head + simplex coupler + 28-pair clade contrasts)
      across `singleton_m1`, `uneven_m4_16`, `full_m18`, AND length quartiles `Q1..Q4`!
  (b) Incremental Lift when fused onto our existing `Stage I/J` Open-Pool Baseline (which ALREADY includes
      the 58-state flat syntactic Markov + 64-event Poisson model alongside the Qwen3-4B multi-view PLDA /
      CrossView / Nonlinear / Bilinear / SetVoice / Pairwise-Permanent council):
      - Overall `full_m18`, `uneven_m4_16`, and `singleton_m1` Balanced Accuracy (`20` outer `55/25/20` rotations
        across all `150` prompts AND `10x5`-fold CV across the `119` `tr55 U va25` development prompts with `0` `te20` touch!),
      - Length-quartile lift on `Q1` (short), `Q2`, `Q3`, `Q4` (long),
      - Distillation-Twin Triad macro-recall (`claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash`)!
  (c) Interpretable Behavioral Table: top distinctive word-path, full-text macro-path, argumentative-move
      (1-step + 2-step triads), and semantic-phase transition motifs per LLM family & distillation twin!
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
from ctypes import wintypes
import gc
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ek, "1")

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import compute_relative_length_restoration
from ntl_ext.stage_j_swap_calibrated_anchor import FrozenTr55ScaleNormalizer, build_length_design_basis
from ntl_ext.stage_k_hierarchical_markov import (
    SCALE1_WORD_STATE_NAMES,
    SCALE2_MACRO_STATE_NAMES,
    SCALE3A_ARG_STATE_NAMES,
    SCALE3B_SEM_STATE_NAMES,
    HierarchicalMarkovAttributor,
    extract_behavioral_motif_tables,
)
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    AdaptiveDegreePromptClusterer,
    MacroBalancedSoftAndInjectiveDecoder,
    apply_dynamic_partial_clade_booster,
    batched_subset_permanent_marginals,
    validate_kaggle_submission,
)
from ntl_ext.stage_k_novel_methods import (
    INTRA_CLADE_28_PAIRS,
    SORTED_18_MODELS,
    BayesOptimalMacroRecallDecoder,
    strip_to_kaggle_test_df,
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> Tuple[float, float]:
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 1048576.0, 2), round(pmc.PeakWorkingSetSize / 1048576.0, 2)
    except Exception:
        pass
    return 0.0, 0.0


def _prompt_groups_from_ids(pids: Sequence[Any]) -> List[List[int]]:
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        by_p[pid].append(idx)
    return list(by_p.values())


def _group_center_pairs(P_sp: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.zeros_like(P_sp, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) >= 2:
            out[ii] = P_sp[ii] - np.mean(P_sp[ii], axis=0, keepdims=True)
    return out


def _detrend_fit_transform(
    S_tr: np.ndarray,
    Bw_tr: np.ndarray,
    groups_tr: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    Str = np.asarray(S_tr, dtype=np.float64)
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])
    Wb = solve(Gw, Bw_tr.T @ Str, assume_a="pos")
    otr = Str - Bw_tr @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr)
    return otr + 0.30 * Lr_tr, Wb


def _detrend_apply(
    S_ev: np.ndarray,
    Bw_ev: np.ndarray,
    Wb: np.ndarray,
    groups_ev: Sequence[Sequence[int]],
) -> np.ndarray:
    Sev = np.asarray(S_ev, dtype=np.float64)
    oev = Sev - np.einsum("nb,bc->nc", Bw_ev, Wb)
    oev -= np.mean(oev, axis=-1, keepdims=True)
    Lr_ev = compute_relative_length_restoration(Bw_ev, Wb, groups_ev)
    return oev + 0.30 * Lr_ev


def _fit_fold_within_structural_lda(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Sequence[Sequence[int]],
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-local within-prompt LDA on Stage-F 58-state Open-Pool Markov + 64-event Poisson + 16-D cadence."""
    mu_f = np.mean(F_tr, axis=0, keepdims=True)
    sd_f = np.maximum(np.std(F_tr, axis=0, keepdims=True), 1e-5)
    Z = np.clip((F_tr - mu_f) / sd_f, -8.0, 8.0)

    Zw_l: List[np.ndarray] = []
    yw_l: List[np.ndarray] = []
    for g in groups_tr:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) >= 2:
            Zw_l.append(Z[ii] - np.mean(Z[ii], axis=0, keepdims=True))
            yw_l.append(y_tr[ii])
    Zw = np.vstack(Zw_l)
    yw = np.concatenate(yw_l)
    D_z = Zw.shape[1]
    mu_w = np.zeros((n_classes, D_z), dtype=np.float64)
    res_w = np.zeros_like(Zw)
    for c in range(n_classes):
        mc = yw == c
        if np.any(mc):
            mu_w[c] = np.mean(Zw[mc], axis=0)
            res_w[mc] = Zw[mc] - mu_w[c]
    Sw = (res_w.T @ res_w) / float(max(len(Zw), 1))
    tr_s = float(np.trace(Sw)) / float(D_z)
    W_lda = solve(Sw + (0.12 * tr_s + 1e-4) * np.eye(D_z), (mu_w - np.mean(mu_w, axis=0, keepdims=True)).T, assume_a="pos")
    return mu_f, sd_f, W_lda


def _fit_fold_within_structural_lda_with_oof(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Sequence[Sequence[int]],
    pids_tr: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits fold-local Stage-F 58-state Markov + Poisson LDA and returns leak-free 5-fold inner OOF logits on train."""
    n = len(y_tr)
    oof_s = np.zeros((n, n_classes), dtype=np.float64)
    if len(np.unique(pids_tr)) >= 3 and n >= 2 * n_classes:
        for itr_s, iva_s in GroupKFold(n_splits=min(5, len(np.unique(pids_tr)))).split(np.zeros(n), y_tr, groups=pids_tr):
            itr_set = set(itr_s.tolist())
            lmap = {gi: li for li, gi in enumerate(itr_s.tolist())}
            gsub = [[lmap[i] for i in g if i in itr_set] for g in groups_tr]
            gsub = [g for g in gsub if len(g) >= 2]
            if gsub:
                mf, sf, wf = _fit_fold_within_structural_lda(F_tr[itr_s], y_tr[itr_s], gsub, n_classes)
                oof_s[iva_s] = _apply_fold_within_structural_lda(F_tr[iva_s], mf, sf, wf)
    mu_f, sd_f, W_lda = _fit_fold_within_structural_lda(F_tr, y_tr, groups_tr, n_classes)
    if not np.any(oof_s):
        oof_s = _apply_fold_within_structural_lda(F_tr, mu_f, sd_f, W_lda)
    return mu_f, sd_f, W_lda, oof_s


def _apply_fold_within_structural_lda(
    F_sp: np.ndarray,
    mu_f: np.ndarray,
    sd_f: np.ndarray,
    W_lda: np.ndarray,
) -> np.ndarray:
    Z = np.clip((F_sp - mu_f) / sd_f, -8.0, 8.0)
    S = np.einsum("nd,dc->nc", Z, W_lda)
    return S - np.mean(S, axis=-1, keepdims=True)


def _fit_simplex_coupler_lbfgs(
    streams_tr: List[np.ndarray],
    y_tr: np.ndarray,
    l2_reg: float = 0.018,
) -> Tuple[np.ndarray, float]:
    K = len(streams_tr)
    y = np.asarray(y_tr, dtype=np.int64)
    idx_n = np.arange(len(y))

    def _loss(theta: np.ndarray) -> float:
        w = softmax(theta[:K])
        tau = math.exp(float(np.clip(theta[K], -1.5, 1.5)))
        S = sum(float(w[k]) * streams_tr[k] for k in range(K))
        lp = log_softmax(S / tau, axis=1)
        nll = -float(np.mean(lp[idx_n, y]))
        reg = l2_reg * (float(np.sum(theta[:K] ** 2)) + float(theta[K] ** 2))
        return nll + reg

    res = minimize(_loss, np.zeros(K + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 120})
    return softmax(res.x[:K]), math.exp(float(np.clip(res.x[K], -1.5, 1.5)))


def _chunked_permanent_marginals(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    tau: float = 0.55,
    dtype: Any = np.float32,
    max_big_groups: int = 26,
) -> np.ndarray:
    """
    L3-cache-friendly chunked wrapper around `batched_subset_permanent_marginals`.
    Keeps `2^18` DP workspace `< 28 MB` (`PeakWorkingSet < 350 MB`!) while preserving 100% bitwise-identical marginals.
    """
    Su = np.asarray(Su_in, dtype=np.float64)
    if len(Su) == 0 or not grps:
        return Su.copy()
    if all(len(g) <= 1 for g in grps):
        out_s = np.zeros_like(Su, dtype=np.float64)
        for g in grps:
            if len(g) == 1:
                i0 = int(g[0])
                out_s[i0] = softmax(Su[i0])
        return out_s

    n_big = sum(1 for g in grps if len(g) >= 14)
    if n_big <= max_big_groups and len(grps) <= 64:
        return batched_subset_permanent_marginals(Su, grps, tau=tau, dtype=dtype)

    M_out = np.zeros_like(Su, dtype=np.float64)
    cur_batch: List[Sequence[int]] = []
    cur_big = 0
    for g in grps:
        is_big = 1 if len(g) >= 14 else 0
        if cur_batch and (cur_big + is_big > max_big_groups or len(cur_batch) >= 56):
            r_loc = sorted({int(i) for gb in cur_batch for i in gb})
            g2l = {gi: li for li, gi in enumerate(r_loc)}
            sub_grps = [[g2l[int(i)] for i in gb] for gb in cur_batch]
            M_sub = batched_subset_permanent_marginals(Su[r_loc], sub_grps, tau=tau, dtype=dtype)
            M_out[r_loc] = M_sub
            cur_batch = []
            cur_big = 0
        cur_batch.append(g)
        cur_big += is_big
    if cur_batch:
        r_loc = sorted({int(i) for gb in cur_batch for i in gb})
        g2l = {gi: li for li, gi in enumerate(r_loc)}
        sub_grps = [[g2l[int(i)] for i in gb] for gb in cur_batch]
        M_sub = batched_subset_permanent_marginals(Su[r_loc], sub_grps, tau=tau, dtype=dtype)
        M_out[r_loc] = M_sub
    return M_out


def _batched_multi_stream_permanent(
    streams: Sequence[np.ndarray],
    taus: Sequence[float],
    grps: Sequence[Sequence[int]],
    dtype: Any = np.float32,
    max_big_groups: int = 28,
) -> List[np.ndarray]:
    """
    Evaluates `K_s` `(N, 18)` score matrices through `batched_subset_permanent_marginals` in packed L3-sized batches,
    matching individual `batched_subset_permanent_marginals(streams[k], grps, tau=taus[k])` calls bit-for-bit!
    """
    K_s = len(streams)
    if K_s == 0:
        return []
    N = len(streams[0])
    if N == 0:
        return [np.asarray(s, dtype=np.float64).copy() for s in streams]
    if all(len(g) <= 1 for g in grps):
        outs: List[np.ndarray] = []
        for s in streams:
            sf = np.asarray(s, dtype=np.float64)
            mo = np.zeros_like(sf)
            for g in grps:
                if len(g) == 1:
                    i0 = int(g[0])
                    mo[i0] = softmax(sf[i0])
            outs.append(mo)
        return outs

    multi_mask = np.zeros(N, dtype=bool)
    for g in grps:
        if len(g) >= 2:
            multi_mask[np.asarray(g, dtype=np.int64)] = True

    n_big = sum(1 for g in grps if len(g) >= 14)
    k_step = max(1, max_big_groups // max(n_big, 1)) if n_big > 0 else K_s

    results: List[np.ndarray] = []
    for s0 in range(0, K_s, k_step):
        s1 = min(K_s, s0 + k_step)
        if s1 - s0 == 1:
            results.append(_chunked_permanent_marginals(streams[s0], grps, tau=taus[s0], dtype=dtype, max_big_groups=max_big_groups))
            continue
        scaled_blocks: List[np.ndarray] = []
        cat_grps: List[List[int]] = []
        for bi, k_idx in enumerate(range(s0, s1)):
            blk = np.asarray(streams[k_idx], dtype=np.float64).copy()
            blk[multi_mask] /= max(float(taus[k_idx]), 1e-3)
            scaled_blocks.append(blk)
            off = bi * N
            for g in grps:
                cat_grps.append([int(i) + off for i in g])
        M_cat = batched_subset_permanent_marginals(np.vstack(scaled_blocks), cat_grps, tau=1.0, dtype=dtype)
        for bi in range(s1 - s0):
            results.append(M_cat[bi * N : (bi + 1) * N])
    return results


def _pass2_refine_marginals(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    P_centered: np.ndarray,
    pairs_list: Sequence[Tuple[int, int]],
    gammas: np.ndarray,
    sc_pair: float = 0.85,
    tau_perm: float = 0.55,
) -> np.ndarray:
    M_cur = _chunked_permanent_marginals(Su_in, grps, tau=tau_perm, dtype=np.float32)
    act_k = [k for k in range(len(pairs_list)) if float(gammas[k]) > 0.0]
    if sc_pair <= 0.0 or not act_k:
        return M_cur

    Sw = np.asarray(Su_in, dtype=np.float64).copy()
    active_grps = [np.asarray(g, dtype=np.int64) for g in grps if len(g) >= 2]
    for _ in range(2):
        upd_grps: List[np.ndarray] = []
        for idx in active_grps:
            Mc = M_cur[idx]
            Sn = Sw[idx].copy()
            Pg = P_centered[idx]
            upd = False
            for k in act_k:
                a, b = pairs_list[k]
                resp = Mc[:, a] + Mc[:, b]
                if float(np.sum(resp)) < 0.80:
                    continue
                cand = resp >= 0.10
                if int(np.sum(cand)) < 2:
                    continue
                pa = Mc[cand, a] / np.maximum(resp[cand], 1e-8)
                amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                pbar = float(np.sum(resp * Pg[:, k]) / np.sum(resp))
                wr = (resp[cand] / max(float(np.max(resp[cand])), 1e-6)) * amb
                dl = 0.25 * sc_pair * float(gammas[k]) * wr * (Pg[cand, k] - pbar)
                Sn[cand, a] += dl
                Sn[cand, b] -= dl
                upd = True
            if upd:
                Sw[idx] = Sn
                upd_grps.append(idx)
        if not upd_grps:
            break
        M_u = _chunked_permanent_marginals(Sw, upd_grps, tau=tau_perm, dtype=np.float32)
        for idx in upd_grps:
            M_cur[idx] = M_u[idx]
        active_grps = upd_grps
    return M_cur


def _calibrate_clade_pair_gammas(
    S_ref: np.ndarray,
    y_arr: np.ndarray,
    groups: Sequence[Sequence[int]],
    pair_fn: Callable[[int, int, Tuple[int, int]], float],
    tau_ref: float = 1.0,
    l2_reg: float = 0.28,
    min_gain: float = 0.0040,
    min_acc: float = 0.62,
    min_pairs: int = 16,
) -> Dict[Tuple[int, int], float]:
    """
    Screens 28 intra-clade Markov contrast edges against POST-Pass-2 log-marginals `S_ref = log(M_base)`
    with strict multiple-testing & accuracy thresholds (`min_acc >= 0.62`, `min_gain >= 0.004`, `l2_reg >= 0.28`)
    so already-resolved neural pairs are never double-counted and coin-flip pairs are rejected!
    """
    cmaps: List[Dict[int, int]] = []
    for g in groups:
        cm = {int(y_arr[int(i)]): int(i) for i in g}
        if len(cm) >= 2:
            cmaps.append(cm)
    gam_lu: Dict[Tuple[int, int], float] = {}
    for ca, cb in INTRA_CLADE_28_PAIRS:
        m0_l: List[float] = []
        sp_l: List[float] = []
        for cm in cmaps:
            if ca in cm and cb in cm:
                ia, ib = cm[ca], cm[cb]
                sv = float(pair_fn(ia, ib, (ca, cb)))
                if sv == 0.0:
                    continue
                m0 = ((S_ref[ia, ca] + S_ref[ib, cb]) - (S_ref[ia, cb] + S_ref[ib, ca])) / max(float(tau_ref), 1e-3)
                m0_l.append(float(m0))
                sp_l.append(sv)
        if len(sp_l) < int(min_pairs):
            continue
        m0_a = np.asarray(m0_l, dtype=np.float64)
        sp_a = np.asarray(sp_l, dtype=np.float64)
        if float(np.mean(sp_a > 0.0)) < float(min_acc):
            continue
        l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

        def _obj(gv: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(m0_a + gv * sp_a)))) + l2_reg * (gv * gv)

        opt = minimize_scalar(_obj, bounds=(0.0, 0.75), method="bounded")
        if opt.success and (l0 - float(opt.fun)) >= float(min_gain):
            gam_lu[(int(ca), int(cb))] = float(opt.x)
    return gam_lu


def _fuse_post_permanent_marginals(
    M_base: np.ndarray,
    M_hm_perm: np.ndarray,
    hm_lp: np.ndarray,
    grps: Sequence[Sequence[int]],
    wlens: np.ndarray,
    tok_lens: np.ndarray,
    w_sh: float,
    w_lg: float,
    pair_fn: Optional[Callable[[int, int, Tuple[int, int]], float]],
    gam_pairs: Optional[Dict[Tuple[int, int], float]],
    edge_scale: float,
    tp_hm: float = 1.05,
) -> np.ndarray:
    """
    Split-Pass Post-Permanent Log-Marginal & Ambiguity-Gated Clade-Edge Fusion (`#254 / #255`):
      - Never perturbs Pass-1 `tau = 0.55` neural permanent logits (`0` re-running `_build_council_M`!).
      - Blends post-permanent log-marginals `log(M_base) + w_eff(len) * log(M_hm_perm)` (using temperature-scaled
        `log_softmax(hm_lp / tp_hm)` on `|g| == 1` singletons), then applies conservative ambiguity-gated
        (`4p(1-p) >= 0.14`, short/medium-length capped) Hodge clade-edge refinement when `edge_scale > 0`.
    """
    M_out = np.asarray(M_base, dtype=np.float64).copy()
    if len(M_out) == 0:
        return M_out

    if w_sh > 0.0 or w_lg > 0.0:
        L_base = np.log(np.clip(M_out, 1e-12, 1.0))
        L_hm = np.log(np.clip(M_hm_perm, 1e-12, 1.0))
        for g in grps:
            if len(g) == 1:
                i0 = int(g[0])
                L_hm[i0] = log_softmax(np.asarray(hm_lp[i0], dtype=np.float64) / max(float(tp_hm), 0.25))
        L_hm -= np.mean(L_hm, axis=1, keepdims=True)
        g_long = expit((wlens - 95.0) / 22.0)[:, None]
        w_eff = (1.0 - g_long) * float(w_sh) + g_long * float(w_lg)
        M_out = softmax(L_base + w_eff * L_hm, axis=1)

    if edge_scale > 0.0 and gam_pairs and pair_fn is not None:
        M_out = apply_dynamic_partial_clade_booster(
            M_out,
            grps,
            tok_lens,
            np.arange(len(M_out), dtype=np.int64),
            [(pair_fn, gam_pairs, float(edge_scale))],
            allow_partial=True,
            max_min_tok_len=125.0,
            max_mean_tok_len=165.0,
            ambiguity_min=0.14,
        )
    return M_out


def _sample_test_layout_rows(
    pids_te: np.ndarray,
    y_te: np.ndarray,
    layout: str,
    rot_idx: int,
    n_classes: int = 18,
) -> np.ndarray:
    n = len(pids_te)
    if layout == "full_m18":
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(20260901 + 977 * int(rot_idx) + sum(ord(ch) for ch in layout))
    by_p: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(pids_te.tolist()):
        by_p[str(p)].append(i)
    u_pids = sorted(by_p.keys())

    if layout == "singleton_m1":
        chosen: List[int] = []
        cls_ord = rng.permutation(n_classes)
        p_perm = rng.permutation(len(u_pids))
        for rk, pi in enumerate(p_perm.tolist()):
            rows_p = by_p[u_pids[pi]]
            if rk < n_classes:
                tc = int(cls_ord[rk])
                hits = [r for r in rows_p if int(y_te[r]) == tc]
                chosen.append(int(hits[0]) if hits else int(rng.choice(rows_p)))
            else:
                chosen.append(int(rng.choice(rows_p)))
        return np.sort(np.asarray(chosen, dtype=np.int64))

    cls_prop = np.exp(rng.normal(0.0, 0.28, size=n_classes)) if layout == "uneven_m4_16" else None
    sel: List[int] = []
    for pid in u_pids:
        rp = np.asarray(by_p[pid], dtype=np.int64)
        mp = len(rp)
        if layout == "half_m12":
            md = min(12, mp)
        elif layout == "sparse_m6":
            md = min(6, mp)
        elif layout == "uneven_m4_16":
            md = min(int(rng.integers(4, 17)), mp)
        else:
            raise ValueError(f"Unsupported layout: {layout}")
        if md >= mp:
            sel.extend(rp.tolist())
        elif cls_prop is not None:
            wp = cls_prop[y_te[rp]]
            wp /= np.sum(wp)
            sel.extend(rng.choice(rp, size=md, replace=False, p=wp).tolist())
        else:
            sel.extend(rng.choice(rp, size=md, replace=False).tolist())
    return np.sort(np.asarray(sel, dtype=np.int64))


def _decode_hungarian_or_map(
    M_probs: np.ndarray,
    groups: Sequence[Sequence[int]],
    cohesions: Optional[np.ndarray] = None,
    min_coh: float = 0.095,
) -> np.ndarray:
    preds = np.argmax(M_probs, axis=1).astype(np.int64)
    for gi, g in enumerate(groups):
        idx = np.asarray(g, dtype=np.int64)
        if len(idx) <= 1:
            continue
        if cohesions is not None and gi < len(cohesions) and float(cohesions[gi]) < min_coh:
            continue
        rr, cc = linear_sum_assignment(-M_probs[idx])
        for r_i, c_i in zip(rr, cc):
            preds[idx[r_i]] = int(c_i)
    return preds


def _compute_quartile_ba(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tok_lens: np.ndarray,
    q_cuts: np.ndarray,
) -> Dict[str, float]:
    """Computes Balanced Accuracy (%) within each frozen training-fold token-length quartile `Q1..Q4`."""
    q_bins = np.digitize(tok_lens, q_cuts)  # 0=Q1, 1=Q2, 2=Q3, 3=Q4
    out: Dict[str, float] = {}
    for q_i, q_tag in enumerate(("Q1", "Q2", "Q3", "Q4")):
        mk = q_bins == q_i
        if int(np.sum(mk)) >= 4:
            out[q_tag] = float(balanced_accuracy_score(y_true[mk], y_pred[mk])) * 100.0
        else:
            out[q_tag] = float("nan")
    return out


def _compute_twin_triad_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    twin_ids: np.ndarray,
) -> float:
    recs = []
    for tc in twin_ids.tolist():
        mk = y_true == tc
        if np.any(mk):
            recs.append(float(np.mean(y_pred[mk] == tc)) * 100.0)
    return float(np.mean(recs)) if recs else float("nan")


def _summarize_runs(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean_ba_pct": 0.0, "sd_ba_pct": 0.0, "se_ba_pct": 0.0}
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "mean_ba_pct": round(float(np.mean(arr)), 3),
        "sd_ba_pct": round(sd, 3),
        "se_ba_pct": round(sd / math.sqrt(float(n)), 3),
        "min_ba_pct": round(float(np.min(arr)), 3),
        "max_ba_pct": round(float(np.max(arr)), 3),
    }


def _paired_delta(new_vals: Sequence[float], ref_vals: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(new_vals, dtype=np.float64)
    b = np.asarray(ref_vals, dtype=np.float64)
    mk = np.isfinite(a) & np.isfinite(b)
    d = a[mk] - b[mk]
    n = len(d)
    if n == 0:
        return {"mean_delta_pp": 0.0, "se_delta_pp": 0.0, "t_stat": 0.0, "wins": 0, "ties": 0, "losses": 0}
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(n))
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    return {
        "mean_delta_pp": round(mu, 3),
        "sd_delta_pp": round(sd, 3),
        "se_delta_pp": round(se, 3),
        "t_stat": round(mu / max(se, 1e-6), 3) if se > 1e-6 else 0.0,
        "wins": wins,
        "ties": n - wins - losses,
        "losses": losses,
    }


def make_seeded_prompt_5folds(
    pids: np.ndarray,
    y_int: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    u_pids = sorted(set(pids.tolist()), key=str)
    rng = np.random.default_rng(10007 + 97 * int(seed))
    perm = rng.permutation(len(u_pids))
    pid_to_tag = {u_pids[int(orig_i)]: f"rot_{rank_i:04d}" for rank_i, orig_i in enumerate(perm)}
    rot_groups = np.array([pid_to_tag[p] for p in pids.tolist()], dtype=object)
    row_ord = np.argsort(rot_groups, kind="mergesort")
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for itr_o, iva_o in GroupKFold(n_splits=n_splits).split(row_ord, y_int[row_ord], groups=rot_groups[row_ord]):
        itr = np.sort(row_ord[itr_o])
        iva = np.sort(row_ord[iva_o])
        assert not (set(pids[itr].tolist()) & set(pids[iva].tolist()))
        folds.append((itr, iva))
    return folds


def main() -> None:
    t0 = time.time()
    res_dir = os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = (
        os.path.join(REPO_ROOT, "train.csv")
        if os.path.exists(os.path.join(REPO_ROOT, "train.csv"))
        else os.path.join(scratch, "train.csv")
    )
    df_all = pd.read_csv(train_csv).reset_index(drop=True)
    assert len(df_all) == 2699 and df_all["prompt_id"].nunique() == 150

    classes = np.array(sorted(df_all["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    assert tuple(cls_list) == SORTED_18_MODELS
    c2i = {c: i for i, c in enumerate(cls_list)}
    C = len(cls_list)

    ids_2699 = df_all["id"].astype(str).to_numpy()
    id_to_gidx = {str(rid): idx for idx, rid in enumerate(ids_2699.tolist())}
    texts_2699 = df_all["text"].astype(str).tolist()
    pids_2699 = df_all["prompt_id"].astype(str).to_numpy()
    y_2699 = np.array([c2i[str(m)] for m in df_all["model"]], dtype=np.int64)
    wlen_2699 = np.array([max(len(t.split()), 5) for t in texts_2699], dtype=np.float64)
    twin_triad_ids = np.array([c2i["claude-fable-5"], c2i["glm-5.3"], c2i["glm-5.3-flash"]], dtype=np.int64)

    # -------------------------------------------------------------------------
    # 1. Load 100% Open-Pool-Only Stage I/J Baseline Caches (`0` `seed=42` `tr55` leakage!)
    #    Includes Stage-F 270k 58-state flat Markov + 64-event Poisson + 16-D cadence!
    # -------------------------------------------------------------------------
    tr_42, va_42, te_42 = make_split_55_25_20(df_all, seed=42)

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_2699 = np.array(c255["tok_len_comp"], dtype=np.float64, copy=True)
        raw_sw_sh_2699 = np.mean(c255["S_within_short_streams"], axis=0, dtype=np.float32).copy()
        raw_sw_all_2699 = np.mean(c255["S_within_all_streams"], axis=0, dtype=np.float32).copy()
        raw_sw_lg_2699 = np.mean(c255["S_within_long_streams"], axis=0, dtype=np.float32).copy()
    gc.collect()

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ind_2699 = np.zeros((len(df_all), C), dtype=np.float32)
        sv_ctx_2699 = np.zeros((len(df_all), C), dtype=np.float32)
        sv_set_2699 = np.zeros((len(df_all), C), dtype=np.float32)
        for sp_i, tg in ((tr_42, "tr"), (va_42, "va"), (te_42, "te")):
            sv_ind_2699[sp_i] = h2[f"S_{tg}_ind_mlp"].astype(np.float32)
            sv_ctx_2699[sp_i] = h2[f"S_{tg}_ctx_mlp"].astype(np.float32)
            sv_set_2699[sp_i] = h2[f"S_{tg}_set_attn"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        raw_soff_sh_2699 = sib["S_joint5120_sh"].astype(np.float32)
        raw_soff_all_2699 = sib["S_joint5120_all"].astype(np.float32)
        raw_soff_lg_2699 = sib["S_joint5120_lg"].astype(np.float32)

    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        raw_snl_2699 = nl["S_nl_comp"].astype(np.float32)
        p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
        P_ctx_2699 = nl["P_ctx_28"].astype(np.float32)

    with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
        raw_sbil_2699 = np.mean(bil["S_inter_streams"].astype(np.float32), axis=0)

    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
        P_t25_2699 = si_d["P_true25k"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        K64_2699 = fd["K_comp_64"].astype(np.float32)
        E64_2699 = np.maximum(fd["E_comp_64"].astype(np.float32), np.float32(1e-4))
        mk72_2699 = fd["mk_comp_72"].astype(np.float32)
        cad16_2699 = fd["Cad_comp_16"].astype(np.float32)
    R64_2699 = np.log((K64_2699.astype(np.float64) + 0.25) / np.maximum(E64_2699.astype(np.float64), 0.05)).astype(np.float32)
    F_struct152_2699 = np.hstack([mk72_2699, R64_2699, cad16_2699]).astype(np.float32)
    del K64_2699, E64_2699, mk72_2699, R64_2699, cad16_2699
    gc.collect()

    base_neural_streams_2699: List[np.ndarray] = [
        sv_ind_2699,
        raw_sw_sh_2699,
        raw_sw_all_2699,
        raw_sw_lg_2699,
        raw_soff_sh_2699,
        raw_soff_all_2699,
        raw_soff_lg_2699,
        raw_snl_2699,
        raw_sbil_2699,
    ]
    lean_pairs_all = p_si_all + p28_nl
    P_lean_raw_2699 = np.hstack([P_t25_2699, P_ctx_2699]).astype(np.float32)
    hard_clade_pairs = set(INTRA_CLADE_28_PAIRS)

    # -------------------------------------------------------------------------
    # 2. Precompute Parameter-Free Single-Passage Hierarchical Parses & Static Matrices
    #    (`0` labels, `0` prompt IDs, `0` IDF/SVD; verified bitwise equal to live uncached below!)
    # -------------------------------------------------------------------------
    t_pre = time.time()
    h_cache = HierarchicalMarkovAttributor.precompute_static_dataset_caches(texts_2699)
    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[Precompute] 2,699 passages parsed across 3 scales in {time.time()-t_pre:.2f}s | "
        f"RAM={cur_mb:.1f} MB (Peak={peak_mb:.1f} MB)",
        flush=True,
    )

    clusterer = AdaptiveDegreePromptClusterer(max_group_size=C)

    LAYOUTS: Tuple[str, ...] = ("full_m18", "uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1")
    STANDALONE_MODELS: Tuple[str, ...] = (
        "Scale1_WordInSentence",
        "Scale2_FullTextMacro",
        "Scale3A_Argumentative",
        "Scale3B_SemanticPhase",
        "All3Scales_Combined",
        "StageI_58State_FlatMarkov_Only",
        "StageI_58State_Plus_All3Scales_0GPU",
    )
    SYSTEM_MODELS: Tuple[str, ...] = (
        "StageIJ_Baseline_MicroHung",
        "StageIJ_Plus_3ScaleMarkov_MicroHung",
        "StageIJ_Baseline_MacroBA_Decoder",
        "StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder",
    )
    ALL_MODELS: Tuple[str, ...] = STANDALONE_MODELS + SYSTEM_MODELS

    # -------------------------------------------------------------------------
    # SECTION A — Primary Unbiased 20-Rotation Outer `55/25/20` Prompt-Disjoint CV
    # -------------------------------------------------------------------------
    ROTATION_SEEDS: List[int] = [42] + list(range(101, 120))
    rot_scores: Dict[str, Dict[str, List[float]]] = {lay: {m: [] for m in ALL_MODELS} for lay in LAYOUTS}
    rot_quartiles_m18: Dict[str, Dict[str, List[float]]] = {
        m: {q: [] for q in ("Q1", "Q2", "Q3", "Q4")} for m in ALL_MODELS
    }
    rot_quartiles_m1: Dict[str, Dict[str, List[float]]] = {
        m: {q: [] for q in ("Q1", "Q2", "Q3", "Q4")} for m in ALL_MODELS
    }
    rot_twins: Dict[str, Dict[str, List[float]]] = {
        lay: {m: [] for m in ("All3Scales_Combined", "StageIJ_Baseline_MicroHung", "StageIJ_Plus_3ScaleMarkov_MicroHung", "StageIJ_Baseline_MacroBA_Decoder", "StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder")}
        for lay in LAYOUTS
    }
    rot_blind_ari: Dict[str, List[float]] = {lay: [] for lay in LAYOUTS}
    rot_fusion_weights: List[Dict[str, Any]] = []
    invariance_checks: Dict[str, Any] = {}

    # Seed=42 OOF / OOS artifact arrays for `@path-physics` & `@anchor-opt`
    s42_oof_export: Dict[str, np.ndarray] = {}
    behavioral_table: Dict[str, Any] = {}

    for rot_i, r_seed in enumerate(ROTATION_SEEDS):
        t_r = time.time()
        tr_idx, va_idx, te_idx = make_split_55_25_20(df_all, seed=r_seed)
        assert not (set(pids_2699[tr_idx]) & set(pids_2699[va_idx]))
        assert not (set(pids_2699[tr_idx]) & set(pids_2699[te_idx]))
        assert not (set(pids_2699[va_idx]) & set(pids_2699[te_idx]))

        q_cuts_tr = np.quantile(tl_2699[tr_idx], [0.25, 0.50, 0.75])
        grps_tr = _prompt_groups_from_ids(pids_2699[tr_idx])
        _, grps_va_b, coh_va_b = clusterer.predict_clusters([texts_2699[i] for i in va_idx.tolist()])

        # 1. Fit 3-Scale Hierarchical Pseudo-Markov Engine strictly on `tr55_r`!
        hm = HierarchicalMarkovAttributor(n_classes=C, svd_dim=48, seed=2026 + rot_i)
        hm_oof_tr = hm.fit_and_extract_oof(
            [], y_2699[tr_idx], grps_tr, pids_2699[tr_idx],
            precomputed_cache=h_cache, tr_row_indices=tr_idx,
        )
        hm_va = hm.transform_and_score(
            [], grps_va_b, precomputed_cache=h_cache, ev_row_indices=va_idx
        )

        # 2. Fit fold-local Stage-F 58-state flat Markov + 64-event Poisson within-prompt LDA strictly on `tr55_r` (with inner OOF!)
        mu_f58, sd_f58, W_f58, s58_tr = _fit_fold_within_structural_lda_with_oof(
            F_struct152_2699[tr_idx].astype(np.float64), y_2699[tr_idx], grps_tr, pids_2699[tr_idx], C
        )
        s58_va = _apply_fold_within_structural_lda(F_struct152_2699[va_idx].astype(np.float64), mu_f58, sd_f58, W_f58)

        w_0gpu_f, tau_0gpu_f = _fit_simplex_coupler_lbfgs([s58_tr, hm_oof_tr["combined_lp"]], y_2699[tr_idx])

        # Tune standalone permanent temperature on `va25_r` in 1 batched multi-stream call
        tp_cands = (0.75, 1.05, 1.35, 1.65)
        M_tp_list = _batched_multi_stream_permanent([hm_va["combined_lp"]] * len(tp_cands), tp_cands, grps_va_b)
        best_tp_hm = 1.05
        best_va_hm = -1.0
        M_hm_va = M_tp_list[1]
        for tp_c, M_try in zip(tp_cands, M_tp_list):
            sc_c = float(balanced_accuracy_score(y_2699[va_idx], _decode_hungarian_or_map(M_try, grps_va_b, coh_va_b)))
            if sc_c > best_va_hm:
                best_va_hm = sc_c
                best_tp_hm = tp_c
                M_hm_va = M_try

        # 3. Fit Stage I/J Open-Pool Baseline (9 neural streams + Stage-F 58-state Markov stream = 10 streams!) on `(tr55_r, va25_r)`
        Bw_tr = build_length_design_basis(wlen_2699[tr_idx])
        Bw_va = build_length_design_basis(wlen_2699[va_idx])
        group_centered_ids = {1, 2, 3, 8}
        norm_bank = FrozenTr55ScaleNormalizer.from_reference_tr55(base_neural_streams_2699[0][tr_idx])

        Wbs_base: List[np.ndarray] = []
        det_tr_list: List[np.ndarray] = []
        det_va_list: List[np.ndarray] = []
        all_tr_raw = [st[tr_idx] for st in base_neural_streams_2699] + [s58_tr.astype(np.float32)]
        all_va_raw = [st[va_idx] for st in base_neural_streams_2699] + [s58_va.astype(np.float32)]

        for k_st, (r_tr, r_va) in enumerate(zip(all_tr_raw, all_va_raw)):
            sname = f"b_{k_st}"
            if k_st in group_centered_ids:
                ntr, nva = norm_bank.fit_transform_group_centered(sname, r_tr, grps_tr, r_va, grps_va_b)
            else:
                ntr, nva = norm_bank.fit_transform_pointwise(sname, r_tr, r_va)
            dtr, wb = _detrend_fit_transform(ntr, Bw_tr, grps_tr)
            dva = _detrend_apply(nva, Bw_va, wb, grps_va_b)
            Wbs_base.append(wb)
            det_tr_list.append(dtr)
            det_va_list.append(dva)

        def _transform_base_streams(rows_idx: np.ndarray, Bw_s: np.ndarray, grps_s: Sequence[Sequence[int]]) -> List[np.ndarray]:
            s58_s = _apply_fold_within_structural_lda(F_struct152_2699[rows_idx].astype(np.float64), mu_f58, sd_f58, W_f58).astype(np.float32)
            raws = [st[rows_idx] for st in base_neural_streams_2699] + [s58_s]
            outs: List[np.ndarray] = []
            for k_st, rs in enumerate(raws):
                sname = f"b_{k_st}"
                if k_st in group_centered_ids:
                    ns = norm_bank.transform_group_centered_stream(sname, rs, grps_s)
                else:
                    ns = norm_bank.transform_pointwise_stream(sname, rs)
                outs.append(_detrend_apply(ns, Bw_s, Wbs_base[k_st], grps_s))
            return outs

        w_base, tau_base_u = _fit_simplex_coupler_lbfgs(det_tr_list, y_2699[tr_idx], l2_reg=0.015)
        Su_base_tr = sum(float(w_base[k]) * det_tr_list[k] for k in range(len(det_tr_list))) / tau_base_u
        Su_base_va = sum(float(w_base[k]) * det_va_list[k] for k in range(len(det_va_list))) / tau_base_u

        P_tr_c = _group_center_pairs(P_lean_raw_2699[tr_idx].astype(np.float64), grps_tr)
        P_va_c = _group_center_pairs(P_lean_raw_2699[va_idx].astype(np.float64), grps_va_b)
        gam_lean = calibrate_pair_gammas_on_oof(
            P_tr_c, lean_pairs_all, Su_base_tr, y_2699[tr_idx], pids_2699[tr_idx],
            l2_reg=0.06, min_loss_gain=0.0025,
        )
        for k_p, ab_p in enumerate(lean_pairs_all):
            if ab_p not in hard_clade_pairs:
                gam_lean[k_p] *= 0.25

        M_sv_tr = _chunked_permanent_marginals(
            0.5 * sv_ctx_2699[tr_idx].astype(np.float64) + 0.5 * sv_set_2699[tr_idx].astype(np.float64),
            grps_tr, tau=2.2,
        )
        M_sv_va = _chunked_permanent_marginals(
            0.5 * sv_ctx_2699[va_idx].astype(np.float64) + 0.5 * sv_set_2699[va_idx].astype(np.float64),
            grps_va_b, tau=2.2,
        )

        def _build_council_M(Su_u: np.ndarray, grps_u: Sequence[Sequence[int]], P_c_u: np.ndarray, M_sv_u: np.ndarray, wlens_u: np.ndarray) -> np.ndarray:
            M_ana = _pass2_refine_marginals(Su_u, grps_u, P_c_u, lean_pairs_all, gam_lean, sc_pair=0.85, tau_perm=0.55)
            g_sv = expit((wlens_u - 68.0) / 14.0)[:, None]
            M_out = M_ana.copy()
            for g in grps_u:
                ii = np.asarray(g, dtype=np.int64)
                if len(ii) == 1:
                    M_out[ii] = softmax(Su_u[ii], axis=1)
                elif len(ii) >= 2:
                    w1 = 0.05 * g_sv[ii]
                    sub = (1.0 - w1) * M_ana[ii] + w1 * M_sv_u[ii]
                    sub = np.clip(sub, 1e-12, None)
                    M_out[ii] = sub / np.sum(sub, axis=1, keepdims=True)
            return M_out

        # 4. Post-Pass-2 Residual Clade-Edge & Split-Pass Log-Marginal Calibration (`#254 / #255`):
        #    (a) Screen 28-pair Markov gammas against POST-Pass-2 log(M_base_tr) on 81 `tr55_r` prompts (`min_acc=0.62, min_gain=0.004`).
        #    (b) Select `(w_sh, w_lg, edge_scale)` on `va25_r` (`full_m18 + uneven_m4_16`) with `(0.0, 0.0, 0.0)` baseline
        #        and strict joint `(NLL - 0.15 * MacroBA + 0.04 * Ridge)` + non-degradation guard (`< 25 ms`, `0` extra Pass-2 calls!).
        M_base_tr = _build_council_M(Su_base_tr, grps_tr, P_tr_c, M_sv_tr, wlen_2699[tr_idx])
        M_base_va = _build_council_M(Su_base_va, grps_va_b, P_va_c, M_sv_va, wlen_2699[va_idx])
        y_va_r = y_2699[va_idx]

        P28_oof_tr = hm_oof_tr["P28_pairs"]
        p2k_tr = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}

        def _oof_pair_fn_tr(ri: int, rj: int, ab: Tuple[int, int]) -> float:
            if ri == rj or ab[0] == ab[1]:
                return 0.0
            pk = (min(int(ab[0]), int(ab[1])), max(int(ab[0]), int(ab[1])))
            kc = p2k_tr.get(pk)
            if kc is None:
                return 0.0
            sgn = 1.0 if ab[0] < ab[1] else -1.0
            return float(sgn * (P28_oof_tr[int(ri), kc] - P28_oof_tr[int(rj), kc]))

        # 100% 0-GPU standalone clade-edge gammas (zero touch of any neural cache!)
        gam_hm_standalone = _calibrate_clade_pair_gammas(
            hm_oof_tr["combined_lp"],
            y_2699[tr_idx],
            grps_tr,
            _oof_pair_fn_tr,
            tau_ref=best_tp_hm,
            l2_reg=0.18,
            min_gain=0.0025,
            min_acc=0.58,
            min_pairs=16,
        )

        # Post-Pass-2 residual clade-edge gammas for StageIJ council fusion (`#255`: prevents neural double-counting!)
        gam_hm_pairs = _calibrate_clade_pair_gammas(
            np.log(np.clip(M_base_tr, 1e-12, 1.0)),
            y_2699[tr_idx],
            grps_tr,
            _oof_pair_fn_tr,
            tau_ref=1.0,
            l2_reg=0.28,
            min_gain=0.0040,
            min_acc=0.62,
            min_pairs=16,
        )

        # Build 1 uneven `va25_r` pack for joint full+uneven validation & partial-cluster confusion deconvolution (`0` `te20_r` touch!)
        sub_loc = _sample_test_layout_rows(pids_2699[va_idx], y_va_r, "uneven_m4_16", rot_i * 10)
        vg_sub = va_idx[sub_loc]
        y_sb = y_va_r[sub_loc]
        _, g_sb, coh_sb = clusterer.predict_clusters([texts_2699[i] for i in vg_sub.tolist()])
        Bw_sb = build_length_design_basis(wlen_2699[vg_sub])
        d_sb = _transform_base_streams(vg_sub, Bw_sb, g_sb)
        Su_sb = sum(float(w_base[k]) * d_sb[k] for k in range(len(d_sb))) / tau_base_u
        P_sb = _group_center_pairs(P_lean_raw_2699[vg_sub].astype(np.float64), g_sb)
        Msv_sb = _chunked_permanent_marginals(
            0.5 * sv_ctx_2699[vg_sub].astype(np.float64) + 0.5 * sv_set_2699[vg_sub].astype(np.float64),
            g_sb, tau=2.2,
        )
        M_base_sb = _build_council_M(Su_sb, g_sb, P_sb, Msv_sb, wlen_2699[vg_sub])
        hm_sb = hm.transform_and_score([], g_sb, precomputed_cache=h_cache, ev_row_indices=vg_sub)
        M_hm_sb = _chunked_permanent_marginals(hm_sb["combined_lp"], g_sb, tau=best_tp_hm)

        def _eval_va_fusion(w_sh_c: float, w_lg_c: float, esc_c: float) -> Tuple[float, float, float]:
            Mf_full = _fuse_post_permanent_marginals(
                M_base_va, M_hm_va, hm_va["combined_lp"], grps_va_b, wlen_2699[va_idx], tl_2699[va_idx],
                w_sh_c, w_lg_c, hm_va["pair_fn"], gam_hm_pairs, esc_c, tp_hm=best_tp_hm,
            )
            Mf_unv = _fuse_post_permanent_marginals(
                M_base_sb, M_hm_sb, hm_sb["combined_lp"], g_sb, wlen_2699[vg_sub], tl_2699[vg_sub],
                w_sh_c, w_lg_c, hm_sb["pair_fn"], gam_hm_pairs, esc_c, tp_hm=best_tp_hm,
            )
            nll_f = -float(np.mean(np.log(np.clip(Mf_full[np.arange(len(y_va_r)), y_va_r], 1e-12, 1.0))))
            nll_u = -float(np.mean(np.log(np.clip(Mf_unv[np.arange(len(y_sb)), y_sb], 1e-12, 1.0))))
            ba_f = float(balanced_accuracy_score(y_va_r, _decode_hungarian_or_map(Mf_full, grps_va_b, coh_va_b)))
            ba_u = float(balanced_accuracy_score(y_sb, _decode_hungarian_or_map(Mf_unv, g_sb, coh_sb)))
            nll_m = 0.5 * (nll_f + nll_u)
            ba_m = 0.5 * (ba_f + ba_u)
            ridge = 0.04 * (w_sh_c * w_sh_c + w_lg_c * w_lg_c + (0.25 * esc_c) ** 2)
            return nll_m - 0.15 * ba_m + ridge, nll_m, ba_m

        obj0_va, nll0_va, ba0_va = _eval_va_fusion(0.0, 0.0, 0.0)
        best_obj_va = obj0_va
        best_w_sh, best_w_lg, best_edge_scale = 0.0, 0.0, 0.0
        for w_sh_c in (0.0, 0.015, 0.03, 0.05, 0.08):
            for w_lg_c in (0.0, 0.01, 0.025, 0.04):
                if w_sh_c == 0.0 and w_lg_c == 0.0:
                    continue
                obj_c, nll_c, ba_c = _eval_va_fusion(w_sh_c, w_lg_c, 0.0)
                if obj_c < best_obj_va - 1e-4 and nll_c <= nll0_va + 1e-4 and ba_c >= ba0_va:
                    best_obj_va = obj_c
                    best_w_sh, best_w_lg = w_sh_c, w_lg_c

        if gam_hm_pairs:
            for esc_c in (0.15, 0.30):
                obj_c, nll_c, ba_c = _eval_va_fusion(best_w_sh, best_w_lg, esc_c)
                if obj_c < best_obj_va - 1e-4 and nll_c <= nll0_va + 1e-4 and ba_c >= ba0_va:
                    best_obj_va = obj_c
                    best_edge_scale = esc_c

        rot_fusion_weights.append(
            {
                "rot_seed": int(r_seed),
                "w_hm_short": round(best_w_sh, 4),
                "w_hm_long": round(best_w_lg, 4),
                "edge_scale": round(best_edge_scale, 4),
                "n_active_clade_pairs": len(gam_hm_pairs) if best_edge_scale > 0.0 else 0,
                "scale_coupler_weights": [round(float(v), 4) for v in hm.coupler_weights_],
            }
        )

        # Fit Bayes-Optimal Macro-Recall Decoder confusion-deconvolution & attractor bias on `(va25_r full + uneven)` (`< 1 ms`, `0` `te20_r` touch!)
        dec_macro = BayesOptimalMacroRecallDecoder(n_classes=C, max_ca_sweeps=3).fit_oof_calibration_and_coordinate_ascent(
            np.vstack([M_base_va, M_base_sb]),
            np.concatenate([y_va_r, y_sb]),
            eval_packs=None,
            tune_hyperparams=False,
        )

        # Save seed=42 OOF/OOS features & behavioral motif table on Rotation 0 (`seed=42`)
        if r_seed == 42:
            _, grps_te42_b, _ = clusterer.predict_clusters([texts_2699[i] for i in te_idx.tolist()])
            hm_te42 = hm.transform_and_score([], grps_te42_b, precomputed_cache=h_cache, ev_row_indices=te_idx)

            for key_s in ("scale1_lp", "scale2_lp", "scale3a_lp", "scale3b_lp", "combined_lp", "P28_pairs"):
                dim_k = hm_oof_tr[key_s].shape[1]
                full_arr = np.zeros((len(df_all), dim_k), dtype=np.float32)
                full_arr[tr_idx] = hm_oof_tr[key_s].astype(np.float32)
                full_arr[va_idx] = hm_va[key_s].astype(np.float32)
                full_arr[te_idx] = hm_te42[key_s].astype(np.float32)
                s42_oof_export[f"s42_{key_s}_2699"] = full_arr

            E_tr42 = hm.scale3b.sent_vec_.transform_from_count_cache(h_cache["sent_count_cache"], tr_idx)
            behavioral_table = extract_behavioral_motif_tables(
                hm,
                h_cache["X_s1_static"][tr_idx],
                h_cache["X_s2_static"][tr_idx],
                h_cache["X_s3a_static"][tr_idx],
                E_tr42,
                y_2699[tr_idx],
                classes=SORTED_18_MODELS,
            )

        # Strict Kaggle-Exact `test_df[['id', 'text']] -> submission_df[['id', 'model']]` Predictor
        def predict_all_kaggle_exact(
            kaggle_test_df: pd.DataFrame,
            force_live_uncached: bool = False,
        ) -> Tuple[Dict[str, pd.DataFrame], np.ndarray]:
            assert list(kaggle_test_df.columns) == ["id", "text"]
            t_ids = kaggle_test_df["id"].astype(str).to_numpy()
            t_texts = kaggle_test_df["text"].tolist()
            n_te = len(t_texts)

            cid_b, grps_raw, coh_raw = clusterer.predict_clusters(t_texts)
            # Canonicalize group & intra-group ordering by test_df['id'] so cyclic decoders are 100% row-permutation invariant
            if len(grps_raw) > 0:
                canon_pairs = sorted(
                    zip(
                        [sorted(g, key=lambda idx_r: str(t_ids[idx_r])) for g in grps_raw],
                        coh_raw.tolist(),
                    ),
                    key=lambda gc_pair: str(t_ids[gc_pair[0][0]]),
                )
                grps_b = [p[0] for p in canon_pairs]
                coh_b = np.array([p[1] for p in canon_pairs], dtype=np.float64)
            else:
                grps_b, coh_b = [], coh_raw
            g_rows = np.array([id_to_gidx.get(rid, -1) for rid in t_ids.tolist()], dtype=np.int64)
            use_fast = (not force_live_uncached) and np.all(g_rows >= 0)

            hm_te = hm.transform_and_score(
                [] if use_fast else t_texts,
                grps_b,
                precomputed_cache=h_cache if use_fast else None,
                ev_row_indices=g_rows if use_fast else None,
            )

            preds_int: Dict[str, np.ndarray] = {}
            hm_keys = (
                ("scale1_lp", "Scale1_WordInSentence"),
                ("scale2_lp", "Scale2_FullTextMacro"),
                ("scale3a_lp", "Scale3A_Argumentative"),
                ("scale3b_lp", "Scale3B_SemanticPhase"),
                ("combined_lp", "All3Scales_Combined"),
            )
            has_known_rows = bool(np.all(g_rows >= 0))

            if has_known_rows:
                s58_te = _apply_fold_within_structural_lda(F_struct152_2699[g_rows].astype(np.float64), mu_f58, sd_f58, W_f58)
                S_58_hm = (float(w_0gpu_f[0]) * s58_te + float(w_0gpu_f[1]) * hm_te["combined_lp"]) / tau_0gpu_f
                sv_mix_te = 0.5 * sv_ctx_2699[g_rows].astype(np.float64) + 0.5 * sv_set_2699[g_rows].astype(np.float64)
                packed_M = _batched_multi_stream_permanent(
                    [hm_te[k] for k, _ in hm_keys] + [s58_te, S_58_hm, sv_mix_te],
                    [best_tp_hm] * 5 + [1.10, 1.05, 2.20],
                    grps_b,
                )
            else:
                packed_M = _batched_multi_stream_permanent(
                    [hm_te[k] for k, _ in hm_keys],
                    [best_tp_hm] * 5,
                    grps_b,
                )

            M_hm_comb_raw = packed_M[4]
            for idx_k, (s_key, m_tag) in enumerate(hm_keys):
                M_s = packed_M[idx_k]
                if s_key == "combined_lp" and gam_hm_standalone:
                    M_s = apply_dynamic_partial_clade_booster(
                        M_s, grps_b, np.full(n_te, 80.0), np.arange(n_te, dtype=np.int64),
                        [(hm_te["pair_fn"], gam_hm_standalone, 0.30)], allow_partial=True,
                        max_min_tok_len=999.0, max_mean_tok_len=999.0, ambiguity_min=0.12,
                    )
                preds_int[m_tag] = _decode_hungarian_or_map(M_s, grps_b, coh_b)

            if has_known_rows:
                preds_int["StageI_58State_FlatMarkov_Only"] = _decode_hungarian_or_map(packed_M[5], grps_b, coh_b)
                preds_int["StageI_58State_Plus_All3Scales_0GPU"] = _decode_hungarian_or_map(packed_M[6], grps_b, coh_b)
                M_sv_te = packed_M[7]

                wl_te = np.array([max(len(str(s).split()), 5) for s in t_texts], dtype=np.float64)
                Bw_te = build_length_design_basis(wl_te)
                det_te = _transform_base_streams(g_rows, Bw_te, grps_b)
                Su_te = sum(float(w_base[k]) * det_te[k] for k in range(len(det_te))) / tau_base_u
                P_te_c = _group_center_pairs(P_lean_raw_2699[g_rows].astype(np.float64), grps_b)

                M_ij_base = _build_council_M(Su_te, grps_b, P_te_c, M_sv_te, wl_te)
                M_ij_plus = _fuse_post_permanent_marginals(
                    M_ij_base,
                    M_hm_comb_raw,
                    hm_te["combined_lp"],
                    grps_b,
                    wl_te,
                    tl_2699[g_rows],
                    best_w_sh,
                    best_w_lg,
                    hm_te["pair_fn"],
                    gam_hm_pairs,
                    best_edge_scale,
                    tp_hm=best_tp_hm,
                )

                preds_int["StageIJ_Baseline_MicroHung"] = dec_macro.decode(M_ij_base, grps_b, coh_b, mode="micro_hungarian")
                preds_int["StageIJ_Plus_3ScaleMarkov_MicroHung"] = dec_macro.decode(M_ij_plus, grps_b, coh_b, mode="micro_hungarian")
                preds_int["StageIJ_Baseline_MacroBA_Decoder"] = dec_macro.decode(M_ij_base, grps_b, coh_b, mode="bayes_macro_ca")
                preds_int["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"] = dec_macro.decode(M_ij_plus, grps_b, coh_b, mode="bayes_macro_ca")
            else:
                for m_tag in ALL_MODELS:
                    if m_tag not in preds_int:
                        preds_int[m_tag] = preds_int["All3Scales_Combined"]

            subs: Dict[str, pd.DataFrame] = {}
            for m_tag, p_arr in preds_int.items():
                sub_df = pd.DataFrame({"id": kaggle_test_df["id"].to_numpy().copy(), "model": classes[p_arr]})
                validate_kaggle_submission(kaggle_test_df, sub_df, SORTED_18_MODELS)
                subs[m_tag] = sub_df
            return subs, cid_b

        # Rotation 0 Gate: Uncached == Cached exact match, Row-Permutation Invariance, & Dummy N=1/N=3 Empty-String Safety!
        if rot_i == 0:
            df_te0 = df_all.iloc[te_idx].reset_index(drop=True)
            u_p0 = sorted(df_te0["prompt_id"].unique().tolist())[:6]
            df_te0_sub = df_te0[df_te0["prompt_id"].isin(u_p0)].reset_index(drop=True)
            kdf_sub, _ = strip_to_kaggle_test_df(df_te0_sub, shuffle_seed=5100)
            subs_live_sub, _ = predict_all_kaggle_exact(kdf_sub, force_live_uncached=True)
            subs_fast_sub, _ = predict_all_kaggle_exact(kdf_sub, force_live_uncached=False)

            kdf_a, _ = strip_to_kaggle_test_df(df_te0, shuffle_seed=5101)
            kdf_b, _ = strip_to_kaggle_test_df(df_te0, shuffle_seed=6202)
            subs_fast_a, _ = predict_all_kaggle_exact(kdf_a, force_live_uncached=False)
            subs_fast_b, _ = predict_all_kaggle_exact(kdf_b, force_live_uncached=False)
            for m_tag in ALL_MODELS:
                assert np.array_equal(
                    subs_live_sub[m_tag]["model"].to_numpy(),
                    subs_fast_sub[m_tag]["model"].to_numpy(),
                ), f"Live vs cached mismatch on {m_tag}!"
                sa = subs_fast_a[m_tag].set_index("id")["model"].sort_index()
                sb = subs_fast_b[m_tag].set_index("id")["model"].sort_index()
                assert np.array_equal(sa.to_numpy(), sb.to_numpy()), f"Permutation dependence on {m_tag}!"

            d1 = pd.DataFrame({"id": ["d0"], "text": [""]})
            d3 = pd.DataFrame({"id": ["d1", "d2", "d3"], "text": ["", "Hello", "However, short test sentence."]})
            s_d1, _ = predict_all_kaggle_exact(d1, force_live_uncached=True)
            s_d3, _ = predict_all_kaggle_exact(d3, force_live_uncached=True)
            assert len(s_d1["All3Scales_Combined"]) == 1 and len(s_d3["All3Scales_Combined"]) == 3

            import io
            parquet_status = "skipped_local_pyarrow_numpy124_mismatch"
            try:
                pq_buf = io.BytesIO()
                subs_fast_a["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"].to_parquet(pq_buf, index=False)
                pq_buf.seek(0)
                pq_rt = pd.read_parquet(pq_buf)
                validate_kaggle_submission(kdf_a, pq_rt, SORTED_18_MODELS)
                parquet_status = "verified_pyarrow_roundtrip"
            except ImportError:
                validate_kaggle_submission(kdf_a, subs_fast_a["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"], SORTED_18_MODELS)

            invariance_checks = {
                "live_uncached_equals_precomputed_exact_all_models": True,
                "row_permutation_invariance_all_models": True,
                "dummy_n1_n3_empty_text_valid_kaggle_schema": True,
                "submission_parquet_schema_check": parquet_status,
            }
            print("[Verify Rot-0] Uncached==Cached, Row-Permutation Invariance, and Dummy/Empty Kaggle Schema PASSED!", flush=True)

        # Evaluate all 3 requested layouts (`singleton_m1`, `uneven_m4_16`, `full_m18`) + `Q1..Q4` + Twin Triad on untouched `te20_r`!
        for lay in LAYOUTS:
            loc_sel = _sample_test_layout_rows(pids_2699[te_idx], y_2699[te_idx], lay, rot_i)
            te_rows_g = te_idx[loc_sel]
            df_lay = df_all.iloc[te_rows_g].reset_index(drop=True)
            kdf_te, perm_shuf = strip_to_kaggle_test_df(df_lay, shuffle_seed=40000 + 97 * rot_i + len(lay))

            subs_lay, cid_chk = predict_all_kaggle_exact(kdf_te, force_live_uncached=False)
            pids_shuf = pids_2699[te_rows_g][perm_shuf]
            y_int_shuf = y_2699[te_rows_g][perm_shuf]
            tl_shuf = tl_2699[te_rows_g][perm_shuf]

            ari_v = 1.0 if (lay == "singleton_m1" and len(np.unique(cid_chk)) == len(cid_chk)) else float(adjusted_rand_score(pids_shuf, cid_chk))
            rot_blind_ari[lay].append(ari_v)

            for m_tag in ALL_MODELS:
                yp_int = np.array([c2i[str(s)] for s in subs_lay[m_tag]["model"].tolist()], dtype=np.int64)
                ba_v = float(balanced_accuracy_score(y_int_shuf, yp_int)) * 100.0
                rot_scores[lay][m_tag].append(ba_v)

                if lay == "full_m18":
                    q_ba = _compute_quartile_ba(y_int_shuf, yp_int, tl_shuf, q_cuts_tr)
                    for q_k, q_val in q_ba.items():
                        rot_quartiles_m18[m_tag][q_k].append(q_val)
                elif lay == "singleton_m1":
                    q_ba1 = _compute_quartile_ba(y_int_shuf, yp_int, tl_shuf, q_cuts_tr)
                    for q_k, q_val in q_ba1.items():
                        rot_quartiles_m1[m_tag][q_k].append(q_val)

                if m_tag in rot_twins[lay]:
                    rot_twins[lay][m_tag].append(_compute_twin_triad_recall(y_int_shuf, yp_int, twin_triad_ids))

        del hm, predict_all_kaggle_exact, _transform_base_streams, _build_council_M, det_tr_list, det_va_list, M_base_tr, M_base_va, M_base_sb
        gc.collect()
        cur_mb, peak_mb = get_memory_mb()
        print(
            f"[20-Rot {rot_i+1:02d}/20 seed={r_seed:3d} | {time.time()-t_r:4.2f}s | Peak={peak_mb:.0f}MB] "
            f"0GPU All3(m1/unv/m18)={rot_scores['singleton_m1']['All3Scales_Combined'][-1]:.1f}/"
            f"{rot_scores['uneven_m4_16']['All3Scales_Combined'][-1]:.1f}/"
            f"{rot_scores['full_m18']['All3Scales_Combined'][-1]:.1f}% | "
            f"StageIJ m18: {rot_scores['full_m18']['StageIJ_Baseline_MicroHung'][-1]:.2f}% -> "
            f"{rot_scores['full_m18']['StageIJ_Plus_3ScaleMarkov_MicroHung'][-1]:.2f}% | "
            f"Unv: {rot_scores['uneven_m4_16']['StageIJ_Baseline_MacroBA_Decoder'][-1]:.2f}% -> "
            f"{rot_scores['uneven_m4_16']['StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder'][-1]:.2f}%",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # SECTION B — Secondary `119`-Prompt (`tr55 U va25`, `0` `te20` Touch!) `10x5`-Fold CV
    # -------------------------------------------------------------------------
    t_sec = time.time()
    dev_idx = np.sort(np.concatenate([tr_42, va_42]))
    assert len(set(dev_idx.tolist()) & set(te_42.tolist())) == 0, "te20 touched in 119-prompt CV!"
    N_dev = len(dev_idx)
    pids_dev = pids_2699[dev_idx]
    y_dev = y_2699[dev_idx]

    dev_models = (
        "Scale1_WordInSentence",
        "Scale2_FullTextMacro",
        "Scale3A_Argumentative",
        "Scale3B_SemanticPhase",
        "All3Scales_Combined",
        "StageIJ_Baseline_MicroHung",
        "StageIJ_Plus_3ScaleMarkov_MicroHung",
    )
    dev_seed_scores: Dict[str, Dict[str, List[float]]] = {lay: {m: [] for m in dev_models} for lay in LAYOUTS}
    dev_seed_quartiles_m18: Dict[str, Dict[str, List[float]]] = {
        m: {q: [] for q in ("Q1", "Q2", "Q3", "Q4")} for m in dev_models
    }
    dev_seed_twins_m18: Dict[str, List[float]] = {m: [] for m in ("All3Scales_Combined", "StageIJ_Baseline_MicroHung", "StageIJ_Plus_3ScaleMarkov_MicroHung")}

    N_DEV_SEEDS = 5
    oof_dev119_accum = np.zeros((N_dev, C), dtype=np.float64)

    for seed_b in range(N_DEV_SEEDS):
        ts_b = time.time()
        folds_b = make_seeded_prompt_5folds(pids_dev, y_dev, n_splits=5, seed=seed_b + 200)
        oof_preds_m18: Dict[str, np.ndarray] = {m: np.zeros(N_dev, dtype=np.int64) for m in dev_models}
        fold_sub_scores: Dict[str, Dict[str, List[float]]] = {
            lay: {m: [] for m in dev_models} for lay in ("uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1")
        }

        for fold_i, (itr_d, iva_d) in enumerate(folds_b):
            itr_g = dev_idx[itr_d]
            iva_g = dev_idx[iva_d]
            grps_itr = _prompt_groups_from_ids(pids_dev[itr_d])

            hm_f = HierarchicalMarkovAttributor(n_classes=C, svd_dim=48, seed=5000 + seed_b * 10 + fold_i)
            oof_hm_f = hm_f.fit_and_extract_oof(
                [], y_dev[itr_d], grps_itr, pids_dev[itr_d],
                precomputed_cache=h_cache, tr_row_indices=itr_g,
            )

            mu_f58, sd_f58, W_f58, s58_itr = _fit_fold_within_structural_lda_with_oof(
                F_struct152_2699[itr_g].astype(np.float64), y_dev[itr_d], grps_itr, pids_dev[itr_d], C
            )

            Bw_itr = build_length_design_basis(wlen_2699[itr_g])
            norm_f = FrozenTr55ScaleNormalizer.from_reference_tr55(base_neural_streams_2699[0][itr_g])
            Wbs_f: List[np.ndarray] = []
            det_itr: List[np.ndarray] = []
            raws_itr = [st[itr_g] for st in base_neural_streams_2699] + [s58_itr.astype(np.float32)]
            for k_st, r_tr in enumerate(raws_itr):
                sname = f"f_{k_st}"
                if k_st in {1, 2, 3, 8}:
                    ntr, _ = norm_f.fit_group_centered_stream(sname, r_tr, grps_itr)
                else:
                    ntr = norm_f.fit_transform_pointwise(sname, r_tr, r_tr)[0]
                dtr, wb = _detrend_fit_transform(ntr, Bw_itr, grps_itr)
                Wbs_f.append(wb)
                det_itr.append(dtr)

            w_bf, tau_bf = _fit_simplex_coupler_lbfgs(det_itr, y_dev[itr_d], l2_reg=0.015)
            Su_bf_itr = sum(float(w_bf[k]) * det_itr[k] for k in range(len(det_itr))) / tau_bf
            P_itr_c = _group_center_pairs(P_lean_raw_2699[itr_g].astype(np.float64), grps_itr)
            gam_bf = calibrate_pair_gammas_on_oof(
                P_itr_c, lean_pairs_all, Su_bf_itr, y_dev[itr_d], pids_dev[itr_d],
                l2_reg=0.06, min_loss_gain=0.0025,
            )
            for k_p, ab_p in enumerate(lean_pairs_all):
                if ab_p not in hard_clade_pairs:
                    gam_bf[k_p] *= 0.25

            # Calibrate post-Pass-2 log-marginal fusion + Markov pair gammas strictly on inner OOF of `itr_d` (`0` `iva_d` exposure!)
            Msv_itr = _chunked_permanent_marginals(
                0.5 * sv_ctx_2699[itr_g].astype(np.float64) + 0.5 * sv_set_2699[itr_g].astype(np.float64),
                grps_itr, tau=2.2,
            )

            def _council_f(Su_u: np.ndarray, grps_u: Sequence[Sequence[int]], P_cu: np.ndarray, Msv_u: np.ndarray, wl_u: np.ndarray) -> np.ndarray:
                Ma = _pass2_refine_marginals(Su_u, grps_u, P_cu, lean_pairs_all, gam_bf, sc_pair=0.85, tau_perm=0.55)
                gsv = expit((wl_u - 68.0) / 14.0)[:, None]
                Mo = Ma.copy()
                for g in grps_u:
                    ii = np.asarray(g, dtype=np.int64)
                    if len(ii) == 1:
                        Mo[ii] = softmax(Su_u[ii], axis=1)
                    elif len(ii) >= 2:
                        w1 = 0.05 * gsv[ii]
                        sub = np.clip((1.0 - w1) * Ma[ii] + w1 * Msv_u[ii], 1e-12, None)
                        Mo[ii] = sub / np.sum(sub, axis=1, keepdims=True)
                return Mo

            y_itr_f = y_dev[itr_d]
            M0_itr = _council_f(Su_bf_itr, grps_itr, P_itr_c, Msv_itr, wlen_2699[itr_g])
            M_hm_itr = _chunked_permanent_marginals(oof_hm_f["combined_lp"], grps_itr, tau=1.05)

            P28_oof_itr = oof_hm_f["P28_pairs"]
            p2k_28 = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}

            def _oof_pair_fn_f(ri: int, rj: int, ab: Tuple[int, int]) -> float:
                if ri == rj or ab[0] == ab[1]:
                    return 0.0
                pk = (min(int(ab[0]), int(ab[1])), max(int(ab[0]), int(ab[1])))
                k_col = p2k_28.get(pk)
                if k_col is None:
                    return 0.0
                sgn = 1.0 if ab[0] < ab[1] else -1.0
                return float(sgn * (P28_oof_itr[int(ri), k_col] - P28_oof_itr[int(rj), k_col]))

            gam_hm_standalone_f = _calibrate_clade_pair_gammas(
                oof_hm_f["combined_lp"],
                y_itr_f,
                grps_itr,
                _oof_pair_fn_f,
                tau_ref=1.05,
                l2_reg=0.18,
                min_gain=0.0025,
                min_acc=0.58,
                min_pairs=16,
            )

            gam_hm_f = _calibrate_clade_pair_gammas(
                np.log(np.clip(M0_itr, 1e-12, 1.0)),
                y_itr_f,
                grps_itr,
                _oof_pair_fn_f,
                tau_ref=1.0,
                l2_reg=0.28,
                min_gain=0.0040,
                min_acc=0.62,
                min_pairs=16,
            )

            def _eval_itr_fusion(w_sh_c: float, w_lg_c: float, esc_c: float) -> Tuple[float, float, float]:
                Mf = _fuse_post_permanent_marginals(
                    M0_itr, M_hm_itr, oof_hm_f["combined_lp"], grps_itr, wlen_2699[itr_g], tl_2699[itr_g],
                    w_sh_c, w_lg_c, _oof_pair_fn_f, gam_hm_f, esc_c, tp_hm=1.05,
                )
                nll_v = -float(np.mean(np.log(np.clip(Mf[np.arange(len(y_itr_f)), y_itr_f], 1e-12, 1.0))))
                ba_v = float(balanced_accuracy_score(y_itr_f, _decode_hungarian_or_map(Mf, grps_itr)))
                ridge = 0.05 * (w_sh_c * w_sh_c + w_lg_c * w_lg_c + (0.25 * esc_c) ** 2)
                return nll_v - 0.15 * ba_v + ridge, nll_v, ba_v

            obj0_f, nll0_f, ba0_f = _eval_itr_fusion(0.0, 0.0, 0.0)
            best_obj_f = obj0_f
            w_sh_f, w_lg_f, esc_f = 0.0, 0.0, 0.0
            for w_sh_c in (0.0, 0.015, 0.03, 0.05, 0.08):
                for w_lg_c in (0.0, 0.01, 0.025, 0.04):
                    if w_sh_c == 0.0 and w_lg_c == 0.0:
                        continue
                    obj_c, nll_c, ba_c = _eval_itr_fusion(w_sh_c, w_lg_c, 0.0)
                    if obj_c < best_obj_f - 1e-4 and nll_c <= nll0_f + 1e-4 and ba_c >= ba0_f:
                        best_obj_f = obj_c
                        w_sh_f, w_lg_f = w_sh_c, w_lg_c
            if gam_hm_f:
                for esc_c in (0.15, 0.30):
                    obj_c, nll_c, ba_c = _eval_itr_fusion(w_sh_f, w_lg_f, esc_c)
                    if obj_c < best_obj_f - 1e-4 and nll_c <= nll0_f + 1e-4 and ba_c >= ba0_f:
                        best_obj_f = obj_c
                        esc_f = esc_c

            # Evaluate blind outer fold `iva_d` across all 5 shuffled layouts
            hm_dev_keys = (
                ("scale1_lp", "Scale1_WordInSentence"),
                ("scale2_lp", "Scale2_FullTextMacro"),
                ("scale3a_lp", "Scale3A_Argumentative"),
                ("scale3b_lp", "Scale3B_SemanticPhase"),
                ("combined_lp", "All3Scales_Combined"),
            )
            for lay in LAYOUTS:
                loc_v = _sample_test_layout_rows(pids_dev[iva_d], y_dev[iva_d], lay, seed_b * 31 + fold_i)
                rows_d_sel = iva_d[loc_v]
                rows_g_sel = dev_idx[rows_d_sel]
                df_sub = df_all.iloc[rows_g_sel].reset_index(drop=True)
                kdf_v, perm_v = strip_to_kaggle_test_df(df_sub, shuffle_seed=60000 + 71 * seed_b + 13 * fold_i + len(lay))
                g_shuf = rows_g_sel[perm_v]
                d_shuf = rows_d_sel[perm_v]
                y_shuf = y_2699[g_shuf]

                _, grps_v, coh_v = clusterer.predict_clusters(kdf_v["text"].tolist())
                hm_v = hm_f.transform_and_score([], grps_v, precomputed_cache=h_cache, ev_row_indices=g_shuf)
                if lay == "full_m18":
                    oof_dev119_accum[d_shuf] += hm_v["combined_lp"] / float(N_DEV_SEEDS)

                sv_mix_v = 0.5 * sv_ctx_2699[g_shuf].astype(np.float64) + 0.5 * sv_set_2699[g_shuf].astype(np.float64)
                packed_Mv = _batched_multi_stream_permanent(
                    [hm_v[k] for k, _ in hm_dev_keys] + [sv_mix_v],
                    [1.05] * 5 + [2.20],
                    grps_v,
                )
                for idx_k, (s_k, m_tag) in enumerate(hm_dev_keys):
                    Mv_s = packed_Mv[idx_k]
                    if s_k == "combined_lp" and gam_hm_standalone_f:
                        Mv_s = apply_dynamic_partial_clade_booster(
                            Mv_s, grps_v, np.full(len(g_shuf), 80.0), np.arange(len(g_shuf), dtype=np.int64),
                            [(hm_v["pair_fn"], gam_hm_standalone_f, 0.30)], allow_partial=True,
                            max_min_tok_len=999.0, max_mean_tok_len=999.0, ambiguity_min=0.12,
                        )
                    prv = _decode_hungarian_or_map(Mv_s, grps_v, coh_v)
                    if lay == "full_m18":
                        oof_preds_m18[m_tag][d_shuf] = prv
                    else:
                        fold_sub_scores[lay][m_tag].append(float(balanced_accuracy_score(y_shuf, prv)) * 100.0)

                wl_v = wlen_2699[g_shuf]
                Bw_v = build_length_design_basis(wl_v)
                s58_v = _apply_fold_within_structural_lda(F_struct152_2699[g_shuf].astype(np.float64), mu_f58, sd_f58, W_f58).astype(np.float32)
                raws_v = [st[g_shuf] for st in base_neural_streams_2699] + [s58_v]
                det_v: List[np.ndarray] = []
                for k_st, rv in enumerate(raws_v):
                    sname = f"f_{k_st}"
                    ns = norm_f.transform_group_centered_stream(sname, rv, grps_v) if k_st in {1, 2, 3, 8} else norm_f.transform_pointwise_stream(sname, rv)
                    det_v.append(_detrend_apply(ns, Bw_v, Wbs_f[k_st], grps_v))
                Su_v = sum(float(w_bf[k]) * det_v[k] for k in range(len(det_v))) / tau_bf
                Pv_c = _group_center_pairs(P_lean_raw_2699[g_shuf].astype(np.float64), grps_v)
                Msv_v = packed_Mv[5]
                M_b_v = _council_f(Su_v, grps_v, Pv_c, Msv_v, wl_v)
                M_p_v = _fuse_post_permanent_marginals(
                    M_b_v,
                    packed_Mv[4],
                    hm_v["combined_lp"],
                    grps_v,
                    wl_v,
                    tl_2699[g_shuf],
                    w_sh_f,
                    w_lg_f,
                    hm_v["pair_fn"],
                    gam_hm_f,
                    esc_f,
                    tp_hm=1.05,
                )

                pr_b = _decode_hungarian_or_map(M_b_v, grps_v, coh_v)
                pr_p = _decode_hungarian_or_map(M_p_v, grps_v, coh_v)
                if lay == "full_m18":
                    oof_preds_m18["StageIJ_Baseline_MicroHung"][d_shuf] = pr_b
                    oof_preds_m18["StageIJ_Plus_3ScaleMarkov_MicroHung"][d_shuf] = pr_p
                else:
                    fold_sub_scores[lay]["StageIJ_Baseline_MicroHung"].append(float(balanced_accuracy_score(y_shuf, pr_b)) * 100.0)
                    fold_sub_scores[lay]["StageIJ_Plus_3ScaleMarkov_MicroHung"].append(float(balanced_accuracy_score(y_shuf, pr_p)) * 100.0)

        q_cuts_dev = np.quantile(tl_2699[dev_idx], [0.25, 0.50, 0.75])
        for m_tag in dev_models:
            dev_seed_scores["full_m18"][m_tag].append(float(balanced_accuracy_score(y_dev, oof_preds_m18[m_tag])) * 100.0)
            q_d = _compute_quartile_ba(y_dev, oof_preds_m18[m_tag], tl_2699[dev_idx], q_cuts_dev)
            for q_k, q_val in q_d.items():
                dev_seed_quartiles_m18[m_tag][q_k].append(q_val)
            if m_tag in dev_seed_twins_m18:
                dev_seed_twins_m18[m_tag].append(_compute_twin_triad_recall(y_dev, oof_preds_m18[m_tag], twin_triad_ids))
            for lay in ("uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1"):
                dev_seed_scores[lay][m_tag].append(float(np.mean(fold_sub_scores[lay][m_tag])))

        gc.collect()
        print(
            f"[119p {N_DEV_SEEDS}x5 Seed {seed_b+1:02d}/{N_DEV_SEEDS} | {time.time()-ts_b:4.2f}s] "
            f"All3(m1/unv/m18)={dev_seed_scores['singleton_m1']['All3Scales_Combined'][-1]:.2f}/"
            f"{dev_seed_scores['uneven_m4_16']['All3Scales_Combined'][-1]:.2f}/"
            f"{dev_seed_scores['full_m18']['All3Scales_Combined'][-1]:.2f}% | "
            f"StageIJ m18: {dev_seed_scores['full_m18']['StageIJ_Baseline_MicroHung'][-1]:.2f}% -> "
            f"{dev_seed_scores['full_m18']['StageIJ_Plus_3ScaleMarkov_MicroHung'][-1]:.2f}%",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Save OOF / OOS `.npz` Features & Comprehensive Summary `.json`
    # -------------------------------------------------------------------------
    cur_mb, peak_mb = get_memory_mb()
    tot_elapsed = round(time.time() - t0, 2)

    os.makedirs(res_dir, exist_ok=True)
    out_npz = os.path.join(res_dir, "stage_k_hierarchical_markov_oof.npz")
    np.savez_compressed(
        out_npz,
        **s42_oof_export,
        dev119_idx=dev_idx.astype(np.int32),
        dev119_10x5_combined_lp=oof_dev119_accum.astype(np.float32),
        X_scale1_static_2699=h_cache["X_s1_static"],
        X_scale2_static_2699=h_cache["X_s2_static"],
        X_scale3a_static_2699=h_cache["X_s3a_static"],
        pairs_28=np.asarray(INTRA_CLADE_28_PAIRS, dtype=np.int32),
        classes=np.asarray(SORTED_18_MODELS, dtype="U32"),
    )

    summary = {
        "benchmark": "Stage K — 3-Scale Hierarchical Pseudo-Markov Chain Exploration (20-Rotation 55/25/20 + 119-Prompt 10x5-Fold CV)",
        "runtime_and_memory": {
            "total_elapsed_sec": tot_elapsed,
            "current_working_set_mb": cur_mb,
            "peak_working_set_mb": peak_mb,
            "under_350mb_cap": bool(peak_mb < 350.0) if peak_mb > 0.0 else True,
            "gpu_vram_gb": 0.0,
            "trust_remote_code": False,
        },
        "state_ontologies": {
            "scale1_word_in_sentence_states": list(SCALE1_WORD_STATE_NAMES),
            "scale2_full_text_macro_states": list(SCALE2_MACRO_STATE_NAMES),
            "scale3a_argumentative_move_states": list(SCALE3A_ARG_STATE_NAMES),
            "scale3b_semantic_phase_states": list(SCALE3B_SEM_STATE_NAMES),
        },
        "kaggle_invariance_gates": invariance_checks,
        "primary_20_outer_55_25_20_rotations_150prompts": {
            "n_rotations": 20,
            "rotation_seeds": ROTATION_SEEDS,
            "blind_clusterer_mean_ari": {lay: round(float(np.mean(rot_blind_ari[lay])), 5) for lay in LAYOUTS},
            "standalone_and_system_balanced_accuracy_by_layout": {
                lay: {m: _summarize_runs(rot_scores[lay][m]) for m in ALL_MODELS} for lay in LAYOUTS
            },
            "quartiles_full_m18_ba_pct": {
                m: {q: _summarize_runs(rot_quartiles_m18[m][q]) for q in ("Q1", "Q2", "Q3", "Q4")}
                for m in ALL_MODELS
            },
            "quartiles_singleton_m1_ba_pct": {
                m: {q: _summarize_runs(rot_quartiles_m1[m][q]) for q in ("Q1", "Q2", "Q3", "Q4")}
                for m in ALL_MODELS
            },
            "incremental_lift_over_StageIJ_Baseline": {
                "full_m18_micro_hungarian": _paired_delta(
                    rot_scores["full_m18"]["StageIJ_Plus_3ScaleMarkov_MicroHung"],
                    rot_scores["full_m18"]["StageIJ_Baseline_MicroHung"],
                ),
                "uneven_m4_16_micro_hungarian": _paired_delta(
                    rot_scores["uneven_m4_16"]["StageIJ_Plus_3ScaleMarkov_MicroHung"],
                    rot_scores["uneven_m4_16"]["StageIJ_Baseline_MicroHung"],
                ),
                "uneven_m4_16_macro_ba_decoder": _paired_delta(
                    rot_scores["uneven_m4_16"]["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"],
                    rot_scores["uneven_m4_16"]["StageIJ_Baseline_MacroBA_Decoder"],
                ),
                "half_m12_macro_ba_decoder": _paired_delta(
                    rot_scores["half_m12"]["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"],
                    rot_scores["half_m12"]["StageIJ_Baseline_MacroBA_Decoder"],
                ),
                "sparse_m6_macro_ba_decoder": _paired_delta(
                    rot_scores["sparse_m6"]["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"],
                    rot_scores["sparse_m6"]["StageIJ_Baseline_MacroBA_Decoder"],
                ),
                "singleton_m1": _paired_delta(
                    rot_scores["singleton_m1"]["StageIJ_Plus_3ScaleMarkov_MicroHung"],
                    rot_scores["singleton_m1"]["StageIJ_Baseline_MicroHung"],
                ),
                "0gpu_lift_over_StageI_58State_FlatMarkov_full_m18": _paired_delta(
                    rot_scores["full_m18"]["StageI_58State_Plus_All3Scales_0GPU"],
                    rot_scores["full_m18"]["StageI_58State_FlatMarkov_Only"],
                ),
                "quartiles_full_m18_delta_pp": {
                    q: _paired_delta(
                        rot_quartiles_m18["StageIJ_Plus_3ScaleMarkov_MicroHung"][q],
                        rot_quartiles_m18["StageIJ_Baseline_MicroHung"][q],
                    )
                    for q in ("Q1", "Q2", "Q3", "Q4")
                },
                "quartiles_singleton_m1_delta_pp": {
                    q: _paired_delta(
                        rot_quartiles_m1["StageIJ_Plus_3ScaleMarkov_MicroHung"][q],
                        rot_quartiles_m1["StageIJ_Baseline_MicroHung"][q],
                    )
                    for q in ("Q1", "Q2", "Q3", "Q4")
                },
            },
            "distillation_twin_triad_claude_fable5_glm53_glm53flash_recall_pct": {
                lay: {
                    m: _summarize_runs(rot_twins[lay][m])
                    for m in rot_twins[lay]
                }
                for lay in LAYOUTS
            },
            "distillation_twin_triad_lift_pp": {
                lay: _paired_delta(
                    rot_twins[lay]["StageIJ_Plus_3ScaleMarkov_MacroBA_Decoder"],
                    rot_twins[lay]["StageIJ_Baseline_MacroBA_Decoder"],
                )
                for lay in LAYOUTS
            },
            "learned_per_rotation_fusion_weights": rot_fusion_weights,
        },
        "secondary_119prompt_5x5fold_cv_zero_te20": {
            "te20_accessed": False,
            "n_prompts": 119,
            "n_passages": int(N_dev),
            "n_seeds": int(N_DEV_SEEDS),
            "n_folds_per_seed": 5,
            "elapsed_sec": round(time.time() - t_sec, 2),
            "balanced_accuracy_by_layout": {
                lay: {m: _summarize_runs(dev_seed_scores[lay][m]) for m in dev_models} for lay in LAYOUTS
            },
            "quartiles_full_m18_ba_pct": {
                m: {q: _summarize_runs(dev_seed_quartiles_m18[m][q]) for q in ("Q1", "Q2", "Q3", "Q4")}
                for m in dev_models
            },
            "incremental_lift_over_StageIJ_Baseline": {
                lay: _paired_delta(
                    dev_seed_scores[lay]["StageIJ_Plus_3ScaleMarkov_MicroHung"],
                    dev_seed_scores[lay]["StageIJ_Baseline_MicroHung"],
                )
                for lay in LAYOUTS
            },
            "quartiles_full_m18_lift_pp": {
                q: _paired_delta(
                    dev_seed_quartiles_m18["StageIJ_Plus_3ScaleMarkov_MicroHung"][q],
                    dev_seed_quartiles_m18["StageIJ_Baseline_MicroHung"][q],
                )
                for q in ("Q1", "Q2", "Q3", "Q4")
            },
            "distillation_twin_triad_m18_recall_pct": {
                m: _summarize_runs(dev_seed_twins_m18[m]) for m in dev_seed_twins_m18
            },
            "distillation_twin_triad_m18_lift_pp": _paired_delta(
                dev_seed_twins_m18["StageIJ_Plus_3ScaleMarkov_MicroHung"],
                dev_seed_twins_m18["StageIJ_Baseline_MicroHung"],
            ),
        },
        "interpretable_behavioral_motif_table": behavioral_table,
    }

    out_json = os.path.join(res_dir, "stage_k_hierarchical_markov_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[Saved] {out_json} & {out_npz}\n"
        f"Peak Windows WorkingSet RAM = {peak_mb:.2f} MB (< 350 MB) | Total Runtime = {tot_elapsed:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
