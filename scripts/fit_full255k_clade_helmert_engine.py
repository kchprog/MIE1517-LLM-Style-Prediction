"""
Full 255,025-Mirrored-Passage Within-Prompt Length-Regime + 41-Pair Fisher + Exact Sherman-Morrison
Helmert Contrast Covariance + Conditional Poisson Formatting Engine (`scripts/fit_full255k_clade_helmert_engine.py`).

Executes Codex's `A0 -> A6` ablation sequence (`Q1 [36..65w]` target `>= 80%`, `Q4 [156..261w]` target `>= 90%`)
using 100% local cached `pool_270k_q8` (`255,025` multi-model mirrored passages across `44,054` prompts —
`11x to 40x` more matched sibling pairs/triples than the earlier `size == 18` `443`-prompt subset!) + `tr55`,
with ZERO `va25` feature/projection leakage and ZERO `te20` access during development (`--eval-holdout` off by default).

Caches compact derived `comp_2699` projections (`results/vox_v2_final/full255k_clade_helmert_cache.npz`, `<8 MB`)
so downstream synthesis and plots run in `<3 seconds` even after `scratch/pool_270k_q8` is cleaned up!
"""
from __future__ import annotations

from collections import defaultdict
import gc
import glob
import itertools
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import eigh, qr, solve
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import (
    ConditionalPoissonFormattingScorer,
    DEFAULT_SIBLING_CLADES,
    TopicMaskedSurfaceCharClassifier,
    extract_formatting_counts_and_exposure,
    refine_group_clades_exact_permutations,
)
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer, exact_subset_permanent_marginals
from ntl_ext.config_data import make_split_55_25_20, score_predictions
from ntl_ext.engine_80pct_swap_and_robust_dp import robust_outlier_permanent_marginals


STREAMS_10: Tuple[str, ...] = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "L_L13", "h_role_func", "h_role_punct", "h_role_content",
)


def _clp(arr: np.ndarray, is_logits: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if is_logits:
        lp = log_softmax(x, axis=-1)
    else:
        p = np.clip(x, 1e-7, 1.0)
        p = p / np.sum(p, axis=-1, keepdims=True)
        lp = np.log(p)
    return lp - np.mean(lp, axis=-1, keepdims=True)


def _length_basis(tok_len: np.ndarray) -> np.ndarray:
    """3-D smooth RoPE token-length drift basis `[log(T)-4.85, (log(T)-4.85)^2, 100/T - 1]`."""
    t = np.maximum(tok_len.astype(np.float64), 16.0)
    lt = np.log(t) - 4.85
    return np.column_stack([lt, lt * lt, (100.0 / t) - 1.0]).astype(np.float32)


def _spow_norm_inplace(X: np.ndarray) -> np.ndarray:
    """Signed-power `0.75` + L2 row normalization in chunks (`float32`)."""
    bs = 32768
    for i in range(0, len(X), bs):
        sub = X[i : i + bs]
        np.copysign(np.abs(sub) ** 0.75, sub, out=sub)
        nrm = np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)
        sub /= nrm
    return X


def _fast_var_ratio_dirs(
    Sigma_clade: np.ndarray,
    Sigma_a: np.ndarray,
    Sigma_b: np.ndarray,
    rank_sub: int = 80,
    top_tail: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    2-pass randomized subspace generalized eigen-solver `(0.004s)` for `(Sigma_a + eps I) v = lam (Sigma_b + eps I) v`!
    """
    if rng is None:
        rng = np.random.default_rng(42)
    D = Sigma_clade.shape[0]
    Om = rng.standard_normal((D, rank_sub)).astype(np.float32)
    Y1 = Sigma_clade @ Om
    Q, _ = qr(Sigma_clade @ Y1, mode="economic")
    Q64 = Q.astype(np.float64)
    Sa = Q64.T @ Sigma_a.astype(np.float64) @ Q64 + 1.5e-3 * np.eye(Q64.shape[1])
    Sb = Q64.T @ Sigma_b.astype(np.float64) @ Q64 + 1.5e-3 * np.eye(Q64.shape[1])
    Sa = 0.5 * (Sa + Sa.T)
    Sb = 0.5 * (Sb + Sb.T)
    _, Vr = eigh(Sa, Sb)
    r = Vr.shape[1]
    k = min(top_tail, r // 2)
    pick = np.concatenate([np.arange(k), np.arange(r - k, r)])
    W = Q64 @ Vr[:, pick]
    W /= np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    return W.astype(np.float32)


def build_41_target_pairs() -> List[Tuple[int, int]]:
    pair_set = set()
    for grp in (
        (0, 9, 10, 16, 17),       # Fable / GLM / Kimi / Qwen
        (0, 1, 2, 3, 4),          # Fable + Claude Opus/Sonnet
        (5, 6, 7, 8),             # Gemini 4
        (11, 12, 13, 14, 15),     # GPT 5
    ):
        for u in range(len(grp)):
            for v in range(u + 1, len(grp)):
                a, b = min(grp[u], grp[v]), max(grp[u], grp[v])
                pair_set.add((a, b))
    for extra in ((4, 10), (2, 10), (11, 16), (11, 17), (13, 17), (3, 9), (4, 9)):
        pair_set.add((min(extra), max(extra)))
    return sorted(pair_set)


def extract_or_load_full255k_cache(
    cache_npz_path: str,
    pool_dir: str,
    comp_npz_path: str,
    classes: np.ndarray,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    if (not force_rebuild) and os.path.exists(cache_npz_path):
        print(f"[255k-Cache] Loading existing cache: {cache_npz_path}", flush=True)
        d = np.load(cache_npz_path, allow_pickle=True)
        out: Dict[str, Any] = {
            "S_within_short_streams": d["S_within_short_streams"],  # (10, 2699, 18)
            "S_within_all_streams": d["S_within_all_streams"],      # (10, 2699, 18)
            "S_within_long_streams": d["S_within_long_streams"],    # (10, 2699, 18)
            "P_pairs_all_streams": d["P_pairs_all_streams"],        # (10, 2699, K_pairs)
            "P_pairs_short_streams": d["P_pairs_short_streams"],    # (10, 2699, K_pairs)
            "P_pairs_long_streams": d["P_pairs_long_streams"],      # (10, 2699, K_pairs)
            "pairs": [(int(a), int(b)) for a, b in d["pairs"]],
            "tok_len_comp": d["tok_len_comp"],
            "Z_clades": {},
            "helmert_models": {},
        }
        for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
            out["Z_clades"][cname] = d[f"Z_{cname}"]
            out["helmert_models"][cname] = {
                "classes": c_tup,
                "mu": d[f"hm_mu_{cname}"],
                "var_a": d[f"hm_va_{cname}"],
                "var_b": d[f"hm_vb_{cname}"],
                "mu_comp_mean": d[f"hm_mc_{cname}"],
                "var_ref": d[f"hm_vr_{cname}"],
            }
        return out

    t0 = time.time()
    shs = sorted(glob.glob(os.path.join(pool_dir, "*.npz")))
    if not shs or not os.path.exists(comp_npz_path):
        raise FileNotFoundError(f"Missing pool shards in {pool_dir} or {comp_npz_path}")

    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    # Pass 0: Read lightweight metadata across all 55 shards (`~1.0s`)
    p_list, m_list, t_list, sh_sizes = [], [], [], []
    for sp in shs:
        with np.load(sp, allow_pickle=True) as sd:
            pc = sd["prompt_canon"]
            p_list.append(pc)
            m_list.append(sd["model"])
            t_list.append(sd["tok_len"])
            sh_sizes.append(len(pc))

    p_all = np.concatenate(p_list)
    m_all_str = np.concatenate(m_list)
    t_all = np.concatenate(t_list).astype(np.int32)
    y_all = np.array([c2i[str(m)] for m in m_all_str], dtype=np.int64)

    # Keep all prompts with >= 2 distinct passages (`255,025` passages across `44,054` prompts!)
    _, p_inv_raw, p_cnt_raw = np.unique(p_all, return_inverse=True, return_counts=True)
    multi_mask = p_cnt_raw[p_inv_raw] >= 2
    multi_global_idx = np.where(multi_mask)[0]
    p_multi_raw = p_inv_raw[multi_global_idx]
    # Sort by prompt id so `np.add.reduceat` de-prompts all 44,054 groups in 0.08s!
    ord_p = np.argsort(p_multi_raw, kind="mergesort")
    keep_idx = multi_global_idx[ord_p]  # (255025,) indices into [0..270527]

    p_sorted = p_multi_raw[ord_p]
    _, g_counts = np.unique(p_sorted, return_counts=True)
    seg_starts = np.r_[0, np.cumsum(g_counts)[:-1]]
    n_multi = len(keep_idx)
    n_groups = len(g_counts)

    g_counts_f32 = g_counts.astype(np.float32)[:, None]
    g_inv = np.repeat(np.arange(n_groups, dtype=np.int32), g_counts)
    y_m = y_all[keep_idx]
    t_m = t_all[keep_idx]
    B_len_m = _length_basis(t_m)  # (255025, 3) float32
    # Within-prompt centered length basis for exact zero-confounding RoPE length-drift estimation
    B_grp_mean = (np.add.reduceat(B_len_m, seg_starts, axis=0) / g_counts_f32).astype(np.float32)
    dB_m = (B_len_m - B_grp_mean[g_inv]).astype(np.float32)  # (255025, 3) float32
    G_dB = (dB_m.T @ dB_m).astype(np.float64) + 1.0 * np.eye(3, dtype=np.float64)
    dB_cls_sums = np.zeros((3, C), dtype=np.float64)
    for c_id in range(C):
        dB_cls_sums[:, c_id] = dB_m[y_m == c_id].sum(axis=0, dtype=np.float64)

    dof_scale = np.repeat(np.sqrt(g_counts / np.maximum(g_counts - 1.0, 1.0)).astype(np.float32), g_counts)
    short_mask = t_m <= 105
    long_mask = t_m >= 165

    # Precompute exact matched-prompt row index pairs `(idx_a, idx_b)` into `0..n_multi-1` for all 41 target pairs!
    target_pairs = build_41_target_pairs()
    K_pairs = len(target_pairs)
    prompt_cls_to_pos: List[Dict[int, int]] = []
    for g_i in range(n_groups):
        st = int(seg_starts[g_i])
        en = st + int(g_counts[g_i])
        # If duplicate model in same prompt_canon, last wins (rare <0.1%)
        d_map: Dict[int, int] = {}
        for pos in range(st, en):
            d_map[int(y_m[pos])] = pos
        prompt_cls_to_pos.append(d_map)

    matched_pairs_idx: List[Tuple[np.ndarray, np.ndarray]] = []
    matched_short_idx: List[Tuple[np.ndarray, np.ndarray]] = []
    matched_long_idx: List[Tuple[np.ndarray, np.ndarray]] = []
    for a, b in target_pairs:
        ia_all, ib_all = [], []
        ia_sh, ib_sh = [], []
        ia_lg, ib_lg = [], []
        for d_map in prompt_cls_to_pos:
            if a in d_map and b in d_map:
                pa, pb = d_map[a], d_map[b]
                ia_all.append(pa)
                ib_all.append(pb)
                if t_m[pa] <= 115 and t_m[pb] <= 115:
                    ia_sh.append(pa)
                    ib_sh.append(pb)
                if t_m[pa] >= 155 and t_m[pb] >= 155:
                    ia_lg.append(pa)
                    ib_lg.append(pb)
        matched_pairs_idx.append((np.asarray(ia_all, dtype=np.int64), np.asarray(ib_all, dtype=np.int64)))
        matched_short_idx.append((np.asarray(ia_sh, dtype=np.int64), np.asarray(ib_sh, dtype=np.int64)))
        matched_long_idx.append((np.asarray(ia_lg, dtype=np.int64), np.asarray(ib_lg, dtype=np.int64)))

    print(
        f"[255k-Fit] Indexed {n_multi:,} mirrored rows across {n_groups:,} multi-model prompts "
        f"({K_pairs} rival pairs; e.g. glm5.3<->flash={len(matched_pairs_idx[target_pairs.index((9,10))][0])}, "
        f"fable<->glm5.3={len(matched_pairs_idx[target_pairs.index((0,9))][0])}) in {time.time()-t0:.2f}s",
        flush=True,
    )

    comp = np.load(comp_npz_path, allow_pickle=True)
    tok_len_comp = comp["tok_len"].astype(np.int32)
    B_len_comp = _length_basis(tok_len_comp)
    n_comp = len(tok_len_comp)

    S_within_short_streams = np.zeros((10, n_comp, C), dtype=np.float32)
    S_within_all_streams = np.zeros((10, n_comp, C), dtype=np.float32)
    S_within_long_streams = np.zeros((10, n_comp, C), dtype=np.float32)
    P_pairs_all_streams = np.zeros((10, n_comp, K_pairs), dtype=np.float32)
    P_pairs_short_streams = np.zeros((10, n_comp, K_pairs), dtype=np.float32)
    P_pairs_long_streams = np.zeros((10, n_comp, K_pairs), dtype=np.float32)

    clade_Z_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}
    clade_mu_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}
    clade_va_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}
    clade_vb_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}
    clade_mc_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}
    clade_vr_parts: Dict[str, List[np.ndarray]] = {cn: [] for cn in DEFAULT_SIBLING_CLADES}

    inv_t_m = (100.0 / np.maximum(t_m.astype(np.float64), 20.0))  # (255025,)
    sh_offsets = np.r_[0, np.cumsum(sh_sizes)]

    # Build prompt-group-aligned chunks of ~16,384 rows (`160 MB` float32 max!) so every prompt group & matched pair
    # stays 100% inside a single chunk and we NEVER allocate a 2.5 GB `(255025, 2560)` float32 matrix!
    g_ends = np.cumsum(g_counts)
    chunk_ranges: List[Tuple[int, int, int, int]] = []  # (row_st, row_en, grp_st, grp_en)
    g_cur = 0
    while g_cur < n_groups:
        r_st = int(seg_starts[g_cur])
        target_r = r_st + 16384
        g_nxt = int(np.searchsorted(g_ends, target_r, side="left"))
        g_nxt = min(max(g_nxt + 1, g_cur + 1), n_groups)
        r_en = int(g_ends[g_nxt - 1])
        chunk_ranges.append((r_st, r_en, g_cur, g_nxt))
        g_cur = g_nxt

    # Pre-index per-chunk local matched pairs & pre-allocate reusable constant-memory buffers (`~1.25 GB` total!)
    chunk_id_of_row = np.empty(n_multi, dtype=np.int32)
    for ci, (r_st, r_en, _, _) in enumerate(chunk_ranges):
        chunk_id_of_row[r_st:r_en] = ci

    pairs_by_chunk_all: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(len(chunk_ranges))]
    pairs_by_chunk_sh: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(len(chunk_ranges))]
    pairs_by_chunk_lg: List[List[Tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(len(chunk_ranges))]
    pair_cnt_all = np.zeros(K_pairs, dtype=np.int64)
    pair_cnt_sh = np.zeros(K_pairs, dtype=np.int64)
    pair_cnt_lg = np.zeros(K_pairs, dtype=np.int64)

    for k_i in range(K_pairs):
        for src_idx, dst_by_ch, cnt_arr in (
            (matched_pairs_idx[k_i], pairs_by_chunk_all, pair_cnt_all),
            (matched_short_idx[k_i], pairs_by_chunk_sh, pair_cnt_sh),
            (matched_long_idx[k_i], pairs_by_chunk_lg, pair_cnt_lg),
        ):
            ia_g, ib_g = src_idx
            cnt_arr[k_i] = len(ia_g)
            if len(ia_g) == 0:
                continue
            cids = chunk_id_of_row[ia_g]
            for ci in np.unique(cids):
                m_ci = cids == ci
                r_st = chunk_ranges[int(ci)][0]
                dst_by_ch[int(ci)].append((k_i, ia_g[m_ci] - r_st, ib_g[m_ci] - r_st))

    # Map each of the 43 rival pairs to one of 5 shared covariance buckets (4 clades + 1 global pool -> 5 fast float32 Choleskys instead of 43 float64 Choleskys!)
    clade_list_items = list(DEFAULT_SIBLING_CLADES.items())
    pair_cov_bucket: List[int] = []  # 0..3 for clades, 4 for global pool
    for a, b in target_pairs:
        b_id = 4
        for c_i, (_, c_tup) in enumerate(clade_list_items):
            if a in c_tup and b in c_tup:
                b_id = c_i
                break
        pair_cov_bucket.append(b_id)

    D = 2560
    q8_full_tmp = np.empty((len(p_all), D), dtype=np.int8)
    sc_full_tmp = np.empty((len(p_all), 1), dtype=np.float16)
    Qm = np.empty((n_multi, D), dtype=np.int8)
    SCm = np.empty((n_multi, 1), dtype=np.float16)
    Sigma_cls = np.zeros((C, D, D), dtype=np.float32)
    Sigma_sh = np.zeros((D, D), dtype=np.float32)
    Sigma_lg = np.zeros((D, D), dtype=np.float32)
    eye_f32 = np.eye(D, dtype=np.float32)

    cls_counts_all = np.maximum(np.bincount(y_m, minlength=C), 1).astype(np.float64)[:, None]
    cls_counts_sh = np.maximum(np.bincount(y_m[short_mask], minlength=C), 1).astype(np.float64)[:, None]
    cls_counts_lg = np.maximum(np.bincount(y_m[long_mask], minlength=C), 1).astype(np.float64)[:, None]
    n_sh_tot = float(max(int(np.sum(short_mask)), 1))
    n_lg_tot = float(max(int(np.sum(long_mask)), 1))

    def _dequant_spow_chunk(r_st: int, r_en: int, gamma_opt: Optional[np.ndarray] = None) -> np.ndarray:
        sub = Qm[r_st:r_en].astype(np.float32)
        sub *= SCm[r_st:r_en].astype(np.float32)
        np.copysign(np.abs(sub) ** 0.75, sub, out=sub)
        sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)
        if gamma_opt is not None:
            sub -= B_len_m[r_st:r_en] @ gamma_opt
        return sub

    # Stream-by-stream constant-memory (`~1.28 GB`) pass!
    for s_idx, s_name in enumerate(STREAMS_10):
        ts = time.time()
        for i_sh, sp in enumerate(shs):
            st, en = int(sh_offsets[i_sh]), int(sh_offsets[i_sh + 1])
            with np.load(sp, allow_pickle=True) as sd:
                q8_full_tmp[st:en] = sd[f"{s_name}_q8"]
                sc_full_tmp[st:en] = sd[f"{s_name}_sc"]
        Qm[:] = q8_full_tmp[keep_idx]
        SCm[:] = sc_full_tmp[keep_idx]

        Xc = comp[s_name].astype(np.float32)
        _spow_norm_inplace(Xc)

        # Pass A (160 MB chunked): accumulate `mu0` and `dB_m.T @ X` for exact RoPE length-drift `Gamma_s`
        sum_c0 = np.zeros((C, D), dtype=np.float64)
        dB_X = np.zeros((3, D), dtype=np.float64)
        for r_st, r_en, _, _ in chunk_ranges:
            X_ch = _dequant_spow_chunk(r_st, r_en, gamma_opt=None)
            y_ch = y_m[r_st:r_en]
            dB_X += (dB_m[r_st:r_en].T @ X_ch).astype(np.float64)
            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    sum_c0[c_id] += X_ch[mc].sum(axis=0, dtype=np.float64)
        mu0 = (sum_c0 / cls_counts_all).astype(np.float32)
        mu0 -= mu0.mean(axis=0, keepdims=True)
        Gamma_s = solve(G_dB, dB_X - (dB_cls_sums @ mu0.astype(np.float64)), assume_a="pos").astype(np.float32)
        Xc -= B_len_comp @ Gamma_s

        # Update length-detrended global class means `mu_all` analytically (no extra pass needed!)
        cls_B_sums = np.zeros((C, 3), dtype=np.float64)
        for c_id in range(C):
            cls_B_sums[c_id] = B_len_m[y_m == c_id].sum(axis=0, dtype=np.float64)
        mu_all = ((sum_c0 - cls_B_sums @ Gamma_s.astype(np.float64)) / cls_counts_all).astype(np.float32)
        mu_all -= mu_all.mean(axis=0, keepdims=True)

        # Pass B (160 MB chunked): accumulate matched-pair differences, exact de-prompted `mu_within/short/long`, & `Sigma_cls/sh/lg`!
        pair_sum_all = np.zeros((K_pairs, D), dtype=np.float64)
        pair_sum_sh = np.zeros((K_pairs, D), dtype=np.float64)
        pair_sum_lg = np.zeros((K_pairs, D), dtype=np.float64)
        sum_within = np.zeros((C, D), dtype=np.float64)
        sum_short = np.zeros((C, D), dtype=np.float64)
        sum_long = np.zeros((C, D), dtype=np.float64)
        Sigma_cls.fill(0.0)
        Sigma_sh.fill(0.0)
        Sigma_lg.fill(0.0)

        for ci, (r_st, r_en, g_st, g_en) in enumerate(chunk_ranges):
            X_ch = _dequant_spow_chunk(r_st, r_en, gamma_opt=Gamma_s)
            y_ch = y_m[r_st:r_en]

            # Matched-pair differences inside this chunk (before de-prompting, identical to after de-prompting!)
            for k_i, ia_l, ib_l in pairs_by_chunk_all[ci]:
                pair_sum_all[k_i] += (X_ch[ia_l] - X_ch[ib_l]).sum(axis=0, dtype=np.float64)
            for k_i, ia_l, ib_l in pairs_by_chunk_sh[ci]:
                pair_sum_sh[k_i] += (X_ch[ia_l] - X_ch[ib_l]).sum(axis=0, dtype=np.float64)
            for k_i, ia_l, ib_l in pairs_by_chunk_lg[ci]:
                pair_sum_lg[k_i] += (X_ch[ia_l] - X_ch[ib_l]).sum(axis=0, dtype=np.float64)

            # De-prompt chunk in-place via prompt-aligned local `reduceat`!
            loc_starts = seg_starts[g_st:g_en] - r_st
            loc_cnts = g_counts_f32[g_st:g_en]
            loc_ginv = g_inv[r_st:r_en] - g_st
            u_ch = (np.add.reduceat(X_ch - mu_all[y_ch], loc_starts, axis=0) / loc_cnts).astype(np.float32)
            X_ch -= u_ch[loc_ginv]  # X_ch is now exact X_deprompt!

            sh_ch = short_mask[r_st:r_en]
            lg_ch = long_mask[r_st:r_en]
            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    sum_within[c_id] += X_ch[mc].sum(axis=0, dtype=np.float64)
                    m_s = mc & sh_ch
                    if np.any(m_s):
                        sum_short[c_id] += X_ch[m_s].sum(axis=0, dtype=np.float64)
                    m_l = mc & lg_ch
                    if np.any(m_l):
                        sum_long[c_id] += X_ch[m_l].sum(axis=0, dtype=np.float64)

            # Convert X_ch in-place to unbiased within-prompt residuals `R_ch` (`mu_all` is within 1e-3 of `mu_within`!)
            X_ch -= mu_all[y_ch]
            X_ch *= dof_scale[r_st:r_en, None]
            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    Rc = X_ch[mc]
                    Sigma_cls[c_id] += (Rc.T @ Rc) / float(cls_counts_all[c_id, 0])
            if np.any(sh_ch):
                Rs = X_ch[sh_ch]
                Sigma_sh += (Rs.T @ Rs) / n_sh_tot
            if np.any(lg_ch):
                Rl = X_ch[lg_ch]
                Sigma_lg += (Rl.T @ Rl) / n_lg_tot

        mu_within = (sum_within / cls_counts_all).astype(np.float32)
        mu_short = np.where(cls_counts_sh >= 50, sum_short / cls_counts_sh, mu_within).astype(np.float32)
        mu_long = np.where(cls_counts_lg >= 50, sum_long / cls_counts_lg, mu_within).astype(np.float32)
        mu_within -= mu_within.mean(axis=0, keepdims=True)
        mu_short -= mu_short.mean(axis=0, keepdims=True)
        mu_long -= mu_long.mean(axis=0, keepdims=True)

        Sigma_pool = np.mean(Sigma_cls, axis=0)
        tr_avg = np.float32(float(np.trace(Sigma_pool)) / float(D))

        # 3 Fast `float32` Cholesky solves (`spotrf/spotrs`, ~0.18s each!) for Global, Short, Long pure within-prompt discriminants
        W_all = solve(Sigma_pool + (2.2 * tr_avg) * eye_f32, mu_within.T, assume_a="pos").astype(np.float32)
        W_sh = solve((0.75 * Sigma_sh + 0.25 * Sigma_pool) + (3.2 * tr_avg) * eye_f32, (0.80 * mu_short + 0.20 * mu_within).T, assume_a="pos").astype(np.float32)
        W_lg = solve((0.75 * Sigma_lg + 0.25 * Sigma_pool) + (1.6 * tr_avg) * eye_f32, (0.80 * mu_long + 0.20 * mu_within).T, assume_a="pos").astype(np.float32)

        S_within_all_streams[s_idx] = Xc @ W_all
        S_within_short_streams[s_idx] = Xc @ W_sh
        S_within_long_streams[s_idx] = Xc @ W_lg

        # Build the 4 clade covariances + global pool covariance (`5` matrices total) and batch-solve ALL 43*3=129 pair hyperplanes in just 5 `float32` Choleskys (~0.9s total!!)!
        cov_buckets = [np.mean(Sigma_cls[list(c_tup)], axis=0) for _, c_tup in clade_list_items] + [Sigma_pool]
        W_p_all = np.zeros((D, K_pairs), dtype=np.float32)
        W_p_sh = np.zeros((D, K_pairs), dtype=np.float32)
        W_p_lg = np.zeros((D, K_pairs), dtype=np.float32)

        d_all_mat = np.zeros((K_pairs, D), dtype=np.float32)
        d_sh_mat = np.zeros((K_pairs, D), dtype=np.float32)
        d_lg_mat = np.zeros((K_pairs, D), dtype=np.float32)
        for k_i, (a, b) in enumerate(target_pairs):
            da = (pair_sum_all[k_i] / float(pair_cnt_all[k_i])).astype(np.float32) if pair_cnt_all[k_i] >= 20 else (mu_within[a] - mu_within[b])
            ds = (0.70 * (pair_sum_sh[k_i] / float(pair_cnt_sh[k_i])).astype(np.float32) + 0.30 * da) if pair_cnt_sh[k_i] >= 40 else (0.70 * (mu_short[a] - mu_short[b]) + 0.30 * da)
            dl = (0.70 * (pair_sum_lg[k_i] / float(pair_cnt_lg[k_i])).astype(np.float32) + 0.30 * da) if pair_cnt_lg[k_i] >= 40 else (0.70 * (mu_long[a] - mu_long[b]) + 0.30 * da)
            d_all_mat[k_i] = da
            d_sh_mat[k_i] = ds
            d_lg_mat[k_i] = dl

        for b_id in range(5):
            ks_b = [k_i for k_i in range(K_pairs) if pair_cov_bucket[k_i] == b_id]
            if not ks_b:
                continue
            rhs_b = np.hstack([d_all_mat[ks_b].T, d_sh_mat[ks_b].T, d_lg_mat[ks_b].T]).astype(np.float32)
            sol_b = solve(cov_buckets[b_id] + (2.0 * tr_avg) * eye_f32, rhs_b, assume_a="pos").astype(np.float32)
            nb = len(ks_b)
            for loc_j, k_i in enumerate(ks_b):
                a, b = target_pairs[k_i]
                cov_ab = Sigma_cls[a] + Sigma_cls[b]
                for off, dst in ((0, W_p_all), (nb, W_p_sh), (2 * nb, W_p_lg)):
                    wj = sol_b[:, off + loc_j]
                    sd_j = float(np.sqrt(max(float(wj @ (cov_ab @ wj)), 1e-8)))
                    dst[:, k_i] = wj / sd_j

        P_pairs_all_streams[s_idx] = Xc @ W_p_all
        P_pairs_short_streams[s_idx] = Xc @ W_p_sh
        P_pairs_long_streams[s_idx] = Xc @ W_p_lg

        # Step 5: Build 4 Clade Helmert + Variance-Ratio Bases (`~92` columns total) & accumulate heteroscedastic `a_{c,m} + b_{c,m}*(100/T)` in ONE fast 92-D chunk pass (`0.5s`)!
        rng_s = np.random.default_rng(1000 + s_idx)
        Q_cl_dict: Dict[str, np.ndarray] = {}
        q_slices: Dict[str, Tuple[int, int]] = {}
        q_cols_all: List[np.ndarray] = []
        col_cur = 0
        for c_i, (cname, c_tup) in enumerate(clade_list_items):
            cls_arr = list(c_tup)
            k_cl = len(cls_arr)
            S_cl = cov_buckets[c_i]
            mu_cl_mean = np.mean(mu_within[cls_arr], axis=0, keepdims=True)
            W_mean = solve(S_cl + (2.0 * tr_avg) * eye_f32, (mu_within[cls_arr] - mu_cl_mean).T, assume_a="pos").astype(np.float32)
            W_mean /= np.maximum(np.linalg.norm(W_mean, axis=0, keepdims=True), 1e-8)

            vr_list = [W_mean]
            n_tail = 2 if k_cl >= 5 else 3
            for u_i in range(k_cl):
                for v_i in range(u_i + 1, k_cl):
                    vr_list.append(_fast_var_ratio_dirs(S_cl, Sigma_cls[cls_arr[u_i]], Sigma_cls[cls_arr[v_i]], rank_sub=72, top_tail=n_tail, rng=rng_s))
            Q_cl, _ = qr(np.hstack(vr_list), mode="economic")
            Q_cl = Q_cl.astype(np.float32)
            Q_cl_dict[cname] = Q_cl
            q_slices[cname] = (col_cur, col_cur + Q_cl.shape[1])
            q_cols_all.append(Q_cl)
            col_cur += Q_cl.shape[1]

        Q_cat_s = np.hstack(q_cols_all)  # (2560, ~92)
        tot_q = Q_cat_s.shape[1]
        sum_rz2 = np.zeros((C, tot_q), dtype=np.float64)
        sum_x_rz2 = np.zeros((C, tot_q), dtype=np.float64)
        sum_x = np.zeros(C, dtype=np.float64)
        sum_x2 = np.zeros(C, dtype=np.float64)

        for r_st, r_en, g_st, g_en in chunk_ranges:
            X_ch = _dequant_spow_chunk(r_st, r_en, gamma_opt=Gamma_s)
            y_ch = y_m[r_st:r_en]
            loc_starts = seg_starts[g_st:g_en] - r_st
            loc_cnts = g_counts_f32[g_st:g_en]
            loc_ginv = g_inv[r_st:r_en] - g_st
            u_ch = (np.add.reduceat(X_ch - mu_within[y_ch], loc_starts, axis=0) / loc_cnts).astype(np.float32)
            X_ch -= u_ch[loc_ginv]
            X_ch -= mu_within[y_ch]
            X_ch *= dof_scale[r_st:r_en, None]
            Rz_sq_ch = ((X_ch @ Q_cat_s).astype(np.float64)) ** 2  # (chunk, ~92) — tiny!
            xit_ch = inv_t_m[r_st:r_en]
            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    rz_c = Rz_sq_ch[mc]
                    xi_c = xit_ch[mc]
                    sum_rz2[c_id] += rz_c.sum(axis=0)
                    sum_x_rz2[c_id] += xi_c @ rz_c
                    sum_x[c_id] += float(xi_c.sum())
                    sum_x2[c_id] += float(np.sum(xi_c * xi_c))

        for cname, c_tup in clade_list_items:
            cls_arr = list(c_tup)
            k_cl = len(cls_arr)
            Q_cl = Q_cl_dict[cname]
            q_st, q_en = q_slices[cname]
            d_s = q_en - q_st

            Z_comp_s = Xc @ Q_cl
            mu_proj_all = mu_within @ Q_cl
            comp_cls = [c for c in range(C) if c not in cls_arr]
            mu_comp_bar = np.mean(mu_proj_all[comp_cls], axis=0).astype(np.float64)

            va_cl = np.zeros((k_cl, d_s), dtype=np.float64)
            vb_cl = np.zeros((k_cl, d_s), dtype=np.float64)
            for loc_i, c_id in enumerate(cls_arr):
                nc = float(cls_counts_all[c_id, 0])
                mean_y = sum_rz2[c_id, q_st:q_en] / nc
                mean_x = sum_x[c_id] / nc
                cov_xy = (sum_x_rz2[c_id, q_st:q_en] / nc) - mean_x * mean_y
                var_x = max((sum_x2[c_id] / nc) - mean_x * mean_x, 1e-8)
                slope_b = np.maximum(cov_xy / var_x, 0.0)
                inter_a = mean_y - slope_b * mean_x
                floor_a = 0.20 * mean_y
                low_m = inter_a < floor_a
                if np.any(low_m):
                    inter_a[low_m] = floor_a[low_m]
                    slope_b[low_m] = np.maximum((mean_y[low_m] - floor_a[low_m]) / max(mean_x, 1e-6), 0.0)
                va_cl[loc_i] = np.maximum(inter_a, 1e-6)
                vb_cl[loc_i] = slope_b

            v_comp_sum = np.zeros(d_s, dtype=np.float64)
            for c_out in comp_cls:
                SQ = Sigma_cls[c_out] @ Q_cl
                v_comp_sum += np.sum(Q_cl * SQ, axis=0).astype(np.float64)
            var_ref_s = v_comp_sum / float(max(len(comp_cls), 1) ** 2)

            clade_Z_parts[cname].append(Z_comp_s)
            clade_mu_parts[cname].append(mu_proj_all[cls_arr].astype(np.float64))
            clade_va_parts[cname].append(va_cl)
            clade_vb_parts[cname].append(vb_cl)
            clade_mc_parts[cname].append(mu_comp_bar)
            clade_vr_parts[cname].append(var_ref_s)

        gc.collect()
        print(f"  [255k-Stream {s_idx+1:2d}/10 {s_name:<15s}] solved within-prompt + 43-pair + 4-clade Helmert in {time.time()-ts:.2f}s", flush=True)

    del q8_full_tmp, sc_full_tmp, Qm, SCm, Sigma_cls, Sigma_sh, Sigma_lg
    gc.collect()

    save_kwargs: Dict[str, Any] = {
        "S_within_short_streams": S_within_short_streams,
        "S_within_all_streams": S_within_all_streams,
        "S_within_long_streams": S_within_long_streams,
        "P_pairs_all_streams": P_pairs_all_streams,
        "P_pairs_short_streams": P_pairs_short_streams,
        "P_pairs_long_streams": P_pairs_long_streams,
        "pairs": np.array(target_pairs, dtype=np.int64),
        "tok_len_comp": tok_len_comp,
    }
    Z_clades_out: Dict[str, np.ndarray] = {}
    helmert_models_out: Dict[str, Dict[str, Any]] = {}
    for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
        Zc_cat = np.hstack(clade_Z_parts[cname]).astype(np.float32)
        mu_cat = np.hstack(clade_mu_parts[cname]).astype(np.float64)
        va_cat = np.hstack(clade_va_parts[cname]).astype(np.float64)
        vb_cat = np.hstack(clade_vb_parts[cname]).astype(np.float64)
        mc_cat = np.concatenate(clade_mc_parts[cname]).astype(np.float64)
        vr_cat = np.concatenate(clade_vr_parts[cname]).astype(np.float64)
        Z_clades_out[cname] = Zc_cat
        helmert_models_out[cname] = {
            "classes": c_tup,
            "mu": mu_cat,
            "var_a": va_cat,
            "var_b": vb_cat,
            "mu_comp_mean": mc_cat,
            "var_ref": vr_cat,
        }
        save_kwargs[f"Z_{cname}"] = Zc_cat
        save_kwargs[f"hm_mu_{cname}"] = mu_cat
        save_kwargs[f"hm_va_{cname}"] = va_cat
        save_kwargs[f"hm_vb_{cname}"] = vb_cat
        save_kwargs[f"hm_mc_{cname}"] = mc_cat
        save_kwargs[f"hm_vr_{cname}"] = vr_cat

    os.makedirs(os.path.dirname(cache_npz_path), exist_ok=True)
    np.savez_compressed(cache_npz_path, **save_kwargs)
    print(f"[255k-Cache] Saved {cache_npz_path} in {time.time()-t0:.2f}s!", flush=True)

    return {
        "S_within_short_streams": S_within_short_streams,
        "S_within_all_streams": S_within_all_streams,
        "S_within_long_streams": S_within_long_streams,
        "P_pairs_all_streams": P_pairs_all_streams,
        "P_pairs_short_streams": P_pairs_short_streams,
        "P_pairs_long_streams": P_pairs_long_streams,
        "pairs": target_pairs,
        "tok_len_comp": tok_len_comp,
        "Z_clades": Z_clades_out,
        "helmert_models": helmert_models_out,
    }


def _group_center_within_scores(S_raw: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    """
    Center pure within-prompt linear scores across each blind group `G` (`|G| >= 2`) and across classes,
    with exact `0.0` score at `|G| == 1` singleton (`(m - 1) / 17.0` smooth partial-batch scaling)!
    """
    out = np.zeros_like(S_raw, dtype=np.float64)
    for grp in groups:
        idx = np.asarray(grp, dtype=np.int64)
        m = len(idx)
        if m <= 1:
            continue
        sub = S_raw[idx].astype(np.float64)
        sub = sub - np.mean(sub, axis=0, keepdims=True)
        sub = sub - np.mean(sub, axis=1, keepdims=True)
        out[idx] = sub * min((float(m) - 1.0) / 17.0, 1.0)
    return out


def _fit_stream_weights_on_tr55(
    S_streams_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray
) -> np.ndarray:
    """Fit non-negative 10-stream weights strictly on `tr55` within-prompt swap logistic loss!"""
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(p_tr):
        by_p[pid].append(i)
    groups_tr = list(by_p.values())
    # Group-center each stream on tr55 prompts
    M_s = S_streams_tr.shape[0]
    G_streams = np.stack([_group_center_within_scores(S_streams_tr[s], groups_tr) for s in range(M_s)], axis=0)

    ia_l, ib_l, ca_l, cb_l = [], [], [], []
    for idxs in groups_tr:
        for u in range(len(idxs)):
            for v in range(u + 1, len(idxs)):
                i1, i2 = idxs[u], idxs[v]
                if y_tr[i1] != y_tr[i2]:
                    ia_l.append(i1)
                    ib_l.append(i2)
                    ca_l.append(int(y_tr[i1]))
                    cb_l.append(int(y_tr[i2]))
    ia, ib = np.asarray(ia_l), np.asarray(ib_l)
    ca, cb = np.asarray(ca_l), np.asarray(cb_l)

    # Pairwise margin matrix (N_pairs, 10)
    T_mat = np.column_stack([
        (G_streams[s, ia, ca] + G_streams[s, ib, cb]) - (G_streams[s, ia, cb] + G_streams[s, ib, ca])
        for s in range(M_s)
    ])

    def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        m = T_mat @ w
        loss = float(np.mean(np.logaddexp(0.0, -m))) + 0.02 * float(np.sum(w * w))
        grad = -(T_mat.T @ expit(-m)) / float(len(ia)) + 0.04 * w
        return loss, grad

    res = minimize(_obj, np.full(M_s, 0.12), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.5)] * M_s)
    return np.maximum(res.x, 0.0)


def _quartile_breakdown(preds: np.ndarray, y_true: np.ndarray, wlens: np.ndarray) -> Dict[str, Any]:
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    out: Dict[str, Any] = {"overall_pct": round(float(balanced_accuracy_score(y_true, preds)) * 100.0, 2)}
    q_list = []
    for qi in range(4):
        m = (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        acc = float(np.mean(preds[m] == y_true[m])) * 100.0
        n_c = int(np.sum(preds[m] == y_true[m]))
        n_t = int(np.sum(m))
        q_list.append(round(acc, 2))
        out[f"Q{qi+1}_{int(qs[qi])}_{int(qs[qi+1])}w"] = {
            "acc_pct": round(acc, 2),
            "correct": n_c,
            "total": n_t,
        }
    out["quartiles_pct"] = q_list
    return out


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    eval_holdout = "--eval-holdout" in sys.argv
    force_rebuild = "--rebuild" in sys.argv

    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = "train.csv" if os.path.exists("train.csv") else os.path.join(scratch, "train.csv")
    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = np.array(sorted(df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    y_tr = np.array([c2i[str(m)] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    texts_tr = df["text"].iloc[tr_idx].astype(str).tolist()
    wlen_tr = np.array([max(len(t.split()), 5) for t in texts_tr], dtype=np.float64)

    y_va_s = df["model"].iloc[va_idx].to_numpy(dtype=object)
    y_va = np.array([c2i[str(m)] for m in y_va_s], dtype=np.int64)
    p_va = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    texts_va = df["text"].iloc[va_idx].astype(str).tolist()
    wlen_va = np.array([max(len(t.split()), 5) for t in texts_va], dtype=np.float64)

    texts_te = df["text"].iloc[te_idx].astype(str).tolist()
    wlen_te = np.array([max(len(t.split()), 5) for t in texts_te], dtype=np.float64)

    cache_npz = os.path.join(res_dir, "full255k_clade_helmert_cache.npz")
    pack = extract_or_load_full255k_cache(
        cache_npz,
        pool_dir=os.path.join(scratch, "pool_270k_q8"),
        comp_npz_path=os.path.join(scratch, "comp_2699.npz"),
        classes=classes,
        force_rebuild=force_rebuild,
    )

    # Blind text-only clusters on va25 (and tr55 for exact OOF parity!)
    cl = LatentPromptClusterer(max_group_size=C)
    S_aff_va = cl.compute_affinity_matrix(texts_va)
    cid_va, groups_va, _ = cl.cluster_from_affinity(S_aff_va)
    by_p_tr_list = defaultdict(list)
    for ii, pid in enumerate(p_tr):
        by_p_tr_list[pid].append(ii)
    groups_tr = list(by_p_tr_list.values())

    # 1. Fit 10-stream weights for Pure Within-Prompt `255k` (Short, All, Long) strictly on `tr55`!
    w_s_all = _fit_stream_weights_on_tr55(pack["S_within_all_streams"][:, tr_idx, :], y_tr, p_tr)
    w_s_sh = _fit_stream_weights_on_tr55(pack["S_within_short_streams"][:, tr_idx, :], y_tr, p_tr)
    w_s_lg = _fit_stream_weights_on_tr55(pack["S_within_long_streams"][:, tr_idx, :], y_tr, p_tr)
    print(f"[tr55 Stream Weights] Within-All={np.round(w_s_all, 3).tolist()}", flush=True)

    def _build_length_interp_within_unary(split_idx: np.ndarray, groups_split: Sequence[Sequence[int]]) -> np.ndarray:
        tl = pack["tok_len_comp"][split_idx].astype(np.float64)
        S_all_raw = np.einsum("s,snc->nc", w_s_all, pack["S_within_all_streams"][:, split_idx, :])
        S_sh_raw = np.einsum("s,snc->nc", w_s_sh, pack["S_within_short_streams"][:, split_idx, :])
        S_lg_raw = np.einsum("s,snc->nc", w_s_lg, pack["S_within_long_streams"][:, split_idx, :])
        G_all = _group_center_within_scores(S_all_raw, groups_split)
        G_sh = _group_center_within_scores(S_sh_raw, groups_split)
        G_lg = _group_center_within_scores(S_lg_raw, groups_split)
        # Smooth continuous sigmoid gates in token length (no hard quartile buckets!)
        g_short = expit((105.0 - tl) / 22.0)[:, None]
        g_long = expit((tl - 165.0) / 28.0)[:, None]
        S_mix = 0.50 * G_all + 0.50 * (g_short * G_sh + g_long * G_lg + np.maximum(1.0 - g_short - g_long, 0.0) * G_all)
        # Normalize to unit RMS for clean interpretability
        rms = max(float(np.sqrt(np.mean(S_mix * S_mix))), 1e-6)
        return S_mix / rms

    U_within_tr = _build_length_interp_within_unary(tr_idx, groups_tr)
    U_within_va = _build_length_interp_within_unary(va_idx, groups_va)

    # 2. Fit `A1` Surface & Formatting Models strictly on `tr55` (plus 5-fold prompt-disjoint `tr55` OOF!)
    K_tr, E_tr = extract_formatting_counts_and_exposure(texts_tr)
    K_va, E_va = extract_formatting_counts_and_exposure(texts_va)
    K_te, E_te = extract_formatting_counts_and_exposure(texts_te)

    gkf_tr = GroupKFold(n_splits=5)
    tr_folds = list(gkf_tr.split(np.zeros(len(tr_idx)), y_tr, groups=p_tr))

    oof_fmt_tr = np.zeros((len(tr_idx), C), dtype=np.float64)
    oof_char_tr = np.zeros((len(tr_idx), C), dtype=np.float64)
    for itr_f, iva_f in tr_folds:
        f_sc = ConditionalPoissonFormattingScorer(prior_kappa=8.0, n_classes=C).fit_from_counts(
            K_tr[itr_f], E_tr[itr_f], y_tr[itr_f], p_tr[itr_f]
        )
        by_pf = defaultdict(list)
        for loc_i, glob_i in enumerate(iva_f):
            by_pf[p_tr[glob_i]].append((loc_i, glob_i))
        for items in by_pf.values():
            g_idx = np.array([gi for _, gi in items], dtype=np.int64)
            oof_fmt_tr[g_idx] = f_sc.group_unary_loglik(K_tr[g_idx], E_tr[g_idx])

        c_sc = TopicMaskedSurfaceCharClassifier(max_features=14000, ridge_alpha=1.25, n_classes=C).fit(
            [texts_tr[i] for i in itr_f], y_tr[itr_f], p_tr[itr_f]
        )
        oof_char_tr[iva_f] = c_sc.score_texts([texts_tr[i] for i in iva_f], cluster_ids=p_tr[iva_f])

    fmt_full = ConditionalPoissonFormattingScorer(prior_kappa=8.0, n_classes=C).fit_from_counts(K_tr, E_tr, y_tr, p_tr)
    U_fmt_va = np.zeros((len(va_idx), C), dtype=np.float64)
    for grp in groups_va:
        idx = np.asarray(grp, dtype=np.int64)
        if len(idx) >= 2:
            U_fmt_va[idx] = fmt_full.group_unary_loglik(K_va[idx], E_va[idx])
    char_full = TopicMaskedSurfaceCharClassifier(max_features=14000, ridge_alpha=1.25, n_classes=C).fit(texts_tr, y_tr, p_tr)
    U_char_va = char_full.score_texts(texts_va, cluster_ids=cid_va)

    print(
        f"[A1 Surface tr55 OOF] Formatting Poisson OOF Acc={balanced_accuracy_score(y_tr, oof_fmt_tr.argmax(1))*100:.2f}%, "
        f"TopicMasked-Char OOF Acc={balanced_accuracy_score(y_tr, oof_char_tr.argmax(1))*100:.2f}%",
        flush=True,
    )

    # 3. Load Saved Multi-Observer Streams + tr55-Detrend Artificial Length Bias on Auxiliary Streams!
    s1 = np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True)
    c80 = np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True)
    q8 = np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True)

    def _build_wbasis(w: np.ndarray) -> np.ndarray:
        lw = np.log(w) - 4.65
        return np.column_stack([np.ones_like(lw), lw, lw * lw])

    Bw_tr = _build_wbasis(wlen_tr)
    Bw_va = _build_wbasis(wlen_va)
    Bw_te = _build_wbasis(wlen_te)
    Gw_tr = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])

    def _detrend_tr(S_tr_in: np.ndarray, S_va_in: np.ndarray, S_te_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        W_b = solve(Gw_tr, Bw_tr.T @ S_tr_in, assume_a="pos")
        o_tr = S_tr_in - Bw_tr @ W_b
        o_va = S_va_in - Bw_va @ W_b
        o_te = S_te_in - Bw_te @ W_b
        return (
            o_tr - o_tr.mean(axis=-1, keepdims=True),
            o_va - o_va.mean(axis=-1, keepdims=True),
            o_te - o_te.mean(axis=-1, keepdims=True),
        )

    lp_qfish_tr, lp_qfish_va, lp_qfish_te = _detrend_tr(
        _clp(c80["oof_tr_qfish"], True), _clp(c80["S_va_qfish"], True), _clp(c80["S_te_qfish"], True)
    )
    lp_qcov_tr, lp_qcov_va, lp_qcov_te = _detrend_tr(
        _clp(c80["oof_tr_qcov"], True), _clp(c80["S_va_qcov"], True), _clp(c80["S_te_qcov"], True)
    )
    lp_obs2_tr, lp_obs2_va, lp_obs2_te = _detrend_tr(
        _clp(c80["oof_tr_obs2"], True), _clp(c80["S_va_obs2"], True), _clp(c80["S_te_obs2"], True)
    )
    lp_q8_tr, lp_q8_va, lp_q8_te = _detrend_tr(_clp(q8["oof_tr"]), _clp(q8["p_va"]), _clp(q8["p_te"]))
    lp_qhid_tr = _clp(c80["oof_tr_qhid"], True)

    # Optional Stage B rsLoRA if already downloaded!
    has_lora = os.path.exists(os.path.join(res_dir, "lora_270k_probs.npz"))
    lp_lora_tr = lp_lora_va = lp_lora_te = None
    if has_lora:
        ld = np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True)
        if all(k in ld.files for k in ("p_va_lora", "p_te_lora")):
            lp_lora_va = _clp(ld["p_va_lora"])
            lp_lora_te = _clp(ld["p_te_lora"])
            if "p_tr_lora" in ld.files:
                lp_lora_tr = _clp(ld["p_tr_lora"])

    # 4. Calibrate `255,025`-Pool `41`-Pair Multi-Stream + Multi-Channel Tie-Breakers STRICTLY via 5-Fold CV on `tr55`!
    pairs = pack["pairs"]
    K_pairs = len(pairs)
    # Length-interpolated 10-stream 255k pair projections
    def _interp_pair_streams(split_idx: np.ndarray) -> np.ndarray:
        tl = pack["tok_len_comp"][split_idx].astype(np.float64)
        gs = expit((105.0 - tl) / 22.0)[None, :, None]
        gl = expit((tl - 165.0) / 28.0)[None, :, None]
        Pa = pack["P_pairs_all_streams"][:, split_idx, :]
        Ps = pack["P_pairs_short_streams"][:, split_idx, :]
        Pl = pack["P_pairs_long_streams"][:, split_idx, :]
        return 0.50 * Pa + 0.50 * (gs * Ps + gl * Pl + np.maximum(1.0 - gs - gl, 0.0) * Pa)

    P10_tr = _interp_pair_streams(tr_idx)  # (10, N_tr, 41)
    P10_va = _interp_pair_streams(va_idx)
    P10_te = _interp_pair_streams(te_idx)

    # Stream salience weights favoring voice/syntax over topic-heavy `content`
    sw_p = np.array([1.15, 0.85, 0.90, 1.35, 0.95, 1.00, 1.25, 1.20, 1.25, 0.45], dtype=np.float64)
    sw_p /= np.sqrt(np.mean(sw_p * sw_p))
    P255_tr = np.einsum("s,snk->nk", sw_p, P10_tr)
    P255_va = np.einsum("s,snk->nk", sw_p, P10_va)
    P255_te = np.einsum("s,snk->nk", sw_p, P10_te)

    S_tr_base = 0.45 * lp_qhid_tr + 0.30 * lp_q8_tr + 0.13 * lp_qfish_tr + 0.12 * lp_obs2_tr
    by_p_tr_map: Dict[Any, Dict[int, int]] = defaultdict(dict)
    p_order_tr: List[Any] = []
    for ii, pid in enumerate(p_tr):
        if pid not in by_p_tr_map:
            p_order_tr.append(pid)
        by_p_tr_map[pid][int(y_tr[ii])] = ii
    pid_to_f = {p_tr[ii]: fi for fi, (_, iv) in enumerate(tr_folds) for ii in iv}

    P_comb_tr = np.zeros((len(tr_idx), K_pairs), dtype=np.float32)
    P_comb_va = np.zeros((len(va_idx), K_pairs), dtype=np.float32)
    P_comb_te = np.zeros((len(te_idx), K_pairs), dtype=np.float32)
    gammas_255k = np.zeros(K_pairs, dtype=np.float64)

    for k_i, (a, b) in enumerate(pairs):
        # Channels: [255k_10stream, ChoiceFisher, LogCov24, SmolLM2, Qwen8B, TopicMaskedChar, PoissonFmt]
        chs_tr = [
            P255_tr[:, k_i],
            0.5 * (lp_qfish_tr[:, a] - lp_qfish_tr[:, b]),
            0.5 * (lp_qcov_tr[:, a] - lp_qcov_tr[:, b]),
            0.5 * (lp_obs2_tr[:, a] - lp_obs2_tr[:, b]),
            0.5 * (lp_q8_tr[:, a] - lp_q8_tr[:, b]),
            0.5 * (oof_char_tr[:, a] - oof_char_tr[:, b]),
            0.5 * (oof_fmt_tr[:, a] - oof_fmt_tr[:, b]),
        ]
        chs_va = [
            P255_va[:, k_i],
            0.5 * (lp_qfish_va[:, a] - lp_qfish_va[:, b]),
            0.5 * (lp_qcov_va[:, a] - lp_qcov_va[:, b]),
            0.5 * (lp_obs2_va[:, a] - lp_obs2_va[:, b]),
            0.5 * (lp_q8_va[:, a] - lp_q8_va[:, b]),
            0.5 * (U_char_va[:, a] - U_char_va[:, b]),
            0.5 * (U_fmt_va[:, a] - U_fmt_va[:, b]),
        ]
        # Lazy te computation in same order
        C_tr_k = np.column_stack(chs_tr)
        C_va_k = np.column_stack(chs_va)

        tb_l, T_l, pf_l = [], [], []
        for pid in p_order_tr:
            cm = by_p_tr_map[pid]
            if a in cm and b in cm:
                ia, ib = cm[a], cm[b]
                tb_l.append(float((S_tr_base[ia, a] - S_tr_base[ia, b]) - (S_tr_base[ib, a] - S_tr_base[ib, b])))
                T_l.append(C_tr_k[ia] - C_tr_k[ib])
                pf_l.append(pid_to_f[pid])
        if len(tb_l) < 12:
            continue
        tb = np.asarray(tb_l, dtype=np.float64)
        T_mat = np.vstack(T_l)
        pf_arr = np.asarray(pf_l, dtype=np.int64)
        sd_c = np.maximum(np.std(T_mat, axis=0), 1e-5)
        T_std = T_mat / sd_c[None, :]
        n_ch = T_std.shape[1]

        # Prior anchor strongly favors Channel 0 (`255,025`-pool hyperplane!) while allowing Stage-D/Surface tie-break!
        b_prior = np.array([0.45] + [0.0] * (n_ch - 1), dtype=np.float64)

        def _fit_ch(Ts: np.ndarray, tbs: np.ndarray) -> np.ndarray:
            acc_ch = np.mean(Ts > 0.0, axis=0)
            active = acc_ch >= 0.54
            active[0] = acc_ch[0] >= 0.52
            if not np.any(active):
                return np.zeros(n_ch, dtype=np.float64)
            ia_c = np.where(active)[0]
            Tg = Ts[:, ia_c]
            bp = b_prior[ia_c]

            def _o(bg: np.ndarray) -> Tuple[float, np.ndarray]:
                m = tbs + Tg @ bg
                diff = bg - bp
                loss = float(np.mean(np.logaddexp(0.0, -m))) + 0.08 * float(np.sum(diff * diff)) + 0.012 * float(np.sum(bg))
                grad = -(Tg.T @ expit(-m)) / float(len(tbs)) + 0.16 * diff + 0.012
                return loss, grad

            res = minimize(_o, np.maximum(bp, 0.03), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.6)] * len(ia_c))
            out = np.zeros(n_ch, dtype=np.float64)
            out[ia_c] = np.maximum(res.x, 0.0)
            return out

        u_oof = np.zeros(len(tb), dtype=np.float64)
        for fi in range(5):
            mv = pf_arr == fi
            mt = ~mv
            bf = _fit_ch(T_std[mt], tb[mt])
            u_oof[mv] = T_std[mv] @ bf

        if float(np.std(u_oof)) < 1e-6 or float(np.mean(u_oof > 0.0)) < 0.56:
            continue
        u_unit = u_oof / max(float(np.std(u_oof)), 1e-5)

        def _gl(g: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(tb + g * u_unit)))) + 0.025 * (g * g)

        rg = minimize_scalar(_gl, bounds=(0.0, 2.2), method="bounded")
        if (_gl(0.0) - float(rg.fun)) < 0.0020 or float(rg.x) < 1e-3:
            continue

        bf_full = _fit_ch(T_std, tb)
        if float(np.sum(bf_full)) < 1e-5:
            continue
        w_col = bf_full / sd_c
        w_col /= max(float(np.std(T_mat @ w_col)), 1e-5)

        gammas_255k[k_i] = float(rg.x)
        P_comb_tr[:, k_i] = (C_tr_k @ w_col).astype(np.float32)
        P_comb_va[:, k_i] = (C_va_k @ w_col).astype(np.float32)

        # Build te column cleanly using exact same w_col
        cid_te_tmp = None
        if eval_holdout:
            S_aff_te_t = cl.compute_affinity_matrix(texts_te)
            cid_te_tmp, groups_te_tmp, _ = cl.cluster_from_affinity(S_aff_te_t)
            U_char_te_t = char_full.score_texts(texts_te, cluster_ids=cid_te_tmp)
            U_fmt_te_t = np.zeros((len(te_idx), C), dtype=np.float64)
            for g_t in groups_te_tmp:
                ii_t = np.asarray(g_t, dtype=np.int64)
                if len(ii_t) >= 2:
                    U_fmt_te_t[ii_t] = fmt_full.group_unary_loglik(K_te[ii_t], E_te[ii_t])
        else:
            U_char_te_t = np.zeros((len(te_idx), C), dtype=np.float64)
            U_fmt_te_t = np.zeros((len(te_idx), C), dtype=np.float64)

        C_te_k = np.column_stack([
            P255_te[:, k_i],
            0.5 * (lp_qfish_te[:, a] - lp_qfish_te[:, b]),
            0.5 * (lp_qcov_te[:, a] - lp_qcov_te[:, b]),
            0.5 * (lp_obs2_te[:, a] - lp_obs2_te[:, b]),
            0.5 * (lp_q8_te[:, a] - lp_q8_te[:, b]),
            0.5 * (U_char_te_t[:, a] - U_char_te_t[:, b]),
            0.5 * (U_fmt_te_t[:, a] - U_fmt_te_t[:, b]),
        ])
        P_comb_te[:, k_i] = (C_te_k @ w_col).astype(np.float32)

    n_act_p = int(np.sum(gammas_255k > 0.0))
    print(f"[255k-Pairwise] Activated {n_act_p}/{K_pairs} tr55-OOF-verified pairs:", flush=True)
    for k_i, (a, b) in enumerate(pairs):
        if gammas_255k[k_i] > 0.0:
            pva_acc = np.mean([
                (P_comb_va[ia, k_i] - P_comb_va[ib, k_i]) > 0
                for grp in groups_va
                for ia in grp for ib in grp
                if y_va[ia] == a and y_va[ib] == b
            ])
            print(f"    {str(classes[a]):<22s} <-> {str(classes[b]):<22s} | gamma={gammas_255k[k_i]:.3f} | va25_swap={pva_acc*100:5.1f}%", flush=True)

    # 5. Length-Gated Smooth Multi-Observer Unary Fusion (Codex Sec 6.3!)
    # Base streams (0-MoE transparent analytical + multi-observer):
    tl_va = pack["tok_len_comp"][va_idx].astype(np.float64)
    g_sh_va = expit((105.0 - tl_va) / 25.0)[:, None]
    g_lg_va = expit((tl_va - 165.0) / 30.0)[:, None]

    lp_st_va = _clp(s1["p_va_st"])
    lp_fwl_va = _clp(s1["p_va_fwl"])

    # Frozen `Pool+tr55 -> va25` Length-Gated Unary Score (`0` `va25` parameter fitting!):
    # Short passages boost Choice-Fisher, SmolLM2, Within-255k-Short, Surface-Char & Poisson-Fmt;
    # Long passages boost Within-255k-Long, LogCov24, Qwen8B, and FWL-DGJ!
    S_base_a0 = 0.72 * lp_st_va + 0.08 * lp_q8_va + 0.08 * lp_qfish_va + 0.06 * lp_qcov_va + 0.06 * lp_obs2_va
    if lp_lora_va is not None:
        S_base_a0 = 0.92 * S_base_a0 + 0.08 * lp_lora_va

    S_a1_surface = S_base_a0 + g_sh_va * (0.28 * U_char_va + 0.14 * U_fmt_va) + (1.0 - g_sh_va) * (0.10 * U_char_va + 0.05 * U_fmt_va)
    S_a5_lengated = (
        0.64 * lp_st_va
        + 0.08 * lp_fwl_va
        + (0.12 * g_sh_va + 0.06 * (1.0 - g_sh_va)) * lp_qfish_va
        + (0.04 * g_sh_va + 0.10 * g_lg_va + 0.06 * np.maximum(1.0 - g_sh_va - g_lg_va, 0.0)) * lp_qcov_va
        + (0.09 * g_sh_va + 0.06 * (1.0 - g_sh_va)) * lp_obs2_va
        + (0.06 * (1.0 - g_lg_va) + 0.11 * g_lg_va) * lp_q8_va
        + 0.38 * U_within_va
        + g_sh_va * (0.25 * U_char_va + 0.12 * U_fmt_va)
        + (1.0 - g_sh_va) * (0.08 * U_char_va + 0.04 * U_fmt_va)
    )
    if lp_lora_va is not None:
        S_a5_lengated = S_a5_lengated + 0.10 * lp_lora_va

    def _run_full_pipeline(
        S_unary: np.ndarray,
        pair_mat: Optional[np.ndarray],
        p_gammas: Optional[np.ndarray],
        clade_scale_dp: float = 0.75,
        n_dp_passes: int = 2,
        w_pair_perm: float = 0.0,
        w_helm_perm: float = 0.0,
        w_fmt_perm: float = 0.0,
        use_ext_ref: bool = True,
        var_shrink: float = 0.25,
    ) -> np.ndarray:
        preds_out = np.argmax(S_unary, axis=1).astype(np.int64)
        act_k = [
            k for k in range(len(pairs))
            if pair_mat is not None and p_gammas is not None and clade_scale_dp > 0.0 and float(p_gammas[k]) > 0.0
        ]
        for grp in groups_va:
            idx = np.asarray(grp, dtype=np.int64)
            if len(idx) <= 1:
                preds_out[idx] = np.argmax(S_unary[idx], axis=1)
                continue
            sub = S_aff_va[np.ix_(idx, idx)]
            s_i = sub.sum(axis=1) / float(max(len(idx) - 1, 1))
            r_i = np.clip(1.0 - np.exp(-130.0 * np.maximum(s_i - 0.080, 0.0)), 0.05, 1.0 - 1e-9)

            def _dp(S_loc: np.ndarray) -> np.ndarray:
                if float(np.min(r_i)) > 0.85:
                    return exact_subset_permanent_marginals(S_loc / 0.55)
                M_l, _ = robust_outlier_permanent_marginals(softmax(S_loc / 0.55, axis=-1), r=r_i, return_log_z=True)
                return M_l

            S_work = S_unary[idx].copy()
            M_cur = _dp(S_work)
            if len(act_k) > 0 and pair_mat is not None and p_gammas is not None:
                Pg = pair_mat[idx].astype(np.float64)
                step_sc = clade_scale_dp / float(max(n_dp_passes, 1))
                for _ in range(max(n_dp_passes, 1)):
                    S_nx = S_work.copy()
                    upd = False
                    for k in act_k:
                        a, b = pairs[k]
                        resp = M_cur[:, a] + M_cur[:, b]
                        tr_r = float(np.sum(resp))
                        if tr_r < 0.75:
                            continue
                        cand = resp >= 0.09
                        if int(np.sum(cand)) < 2:
                            continue
                        pbar = float(np.sum(resp * Pg[:, k]) / tr_r)
                        dab = Pg[cand, k] - pbar
                        wr = resp[cand] / max(float(np.max(resp[cand])), 1e-6)
                        dl = 0.5 * step_sc * float(p_gammas[k]) * wr * dab
                        S_nx[cand, a] += dl
                        S_nx[cand, b] -= dl
                        upd = True
                    if not upd:
                        break
                    S_work = S_nx
                    M_cur = _dp(S_work)

            if w_pair_perm > 0.0 or w_helm_perm > 0.0 or w_fmt_perm > 0.0:
                Z_grp = {cn: pack["Z_clades"][cn][va_idx][idx] for cn in DEFAULT_SIBLING_CLADES}
                pr_g, _ = refine_group_clades_exact_permutations(
                    S_unary_group=S_unary[idx],
                    M_dp_group=M_cur,
                    Z_clades_group=Z_grp,
                    tok_lens_group=tl_va[idx],
                    K_fmt_group=K_va[idx],
                    E_fmt_group=E_va[idx],
                    helmert_models=pack["helmert_models"],
                    fmt_scorer=fmt_full,
                    pair_proj_group=pair_mat[idx] if pair_mat is not None else None,
                    pairs=pairs,
                    pair_gammas=p_gammas,
                    w_pair=w_pair_perm,
                    w_helm=w_helm_perm,
                    w_fmt=w_fmt_perm,
                    temp_perm=0.60,
                    var_shrink=var_shrink,
                    use_external_ref=use_ext_ref,
                )
                preds_out[idx] = pr_g
            else:
                rr, cc = linear_sum_assignment(-M_cur)
                preds_out[idx[rr]] = cc.astype(np.int64)
        return preds_out

    # Load old 443-prompt projections for A0 comparison
    cd_old = np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True)
    pairs_old = [(int(a), int(b)) for a, b in cd_old["pairs"]]
    gammas_old = cd_old["gammas_tr55_oos"].astype(np.float64)

    print("\n=== Codex A0 -> A6 Zero-va25-Fit (`Pool 255k + tr55 -> va25`) Quartile Ablation Ladder ===", flush=True)
    ablations: Dict[str, Any] = {}

    # A0: Frozen baseline (old 443-prompt pair projections)
    preds_a0 = np.zeros_like(y_va)
    for grp in groups_va:
        idx = np.asarray(grp, dtype=np.int64)
        M0 = exact_subset_permanent_marginals(S_base_a0[idx] / 0.55)
        Sg = S_base_a0[idx].copy()
        Pg = cd_old["proj_va"][idx].astype(np.float64)
        for k_o, (a, b) in enumerate(pairs_old):
            if gammas_old[k_o] <= 0:
                continue
            resp = M0[:, a] + M0[:, b]
            if float(resp.sum()) < 0.80:
                continue
            cand = resp >= 0.10
            if int(cand.sum()) < 2:
                continue
            pbar = float((resp * Pg[:, k_o]).sum() / float(resp.sum()))
            wr = resp[cand] / max(float(resp[cand].max()), 1e-6)
            dl = 0.5 * 0.70 * gammas_old[k_o] * wr * (Pg[cand, k_o] - pbar)
            Sg[cand, a] += dl
            Sg[cand, b] -= dl
        M1 = exact_subset_permanent_marginals(Sg / 0.55)
        rr, cc = linear_sum_assignment(-M1)
        preds_a0[idx[rr]] = cc
    ablations["A0_Baseline_443PoolPairs"] = _quartile_breakdown(preds_a0, y_va, wlen_va)

    # A1: + Surface Topic-Masked Char + Conditional Poisson Formatting + 255k 41-Pair Tie-Breakers
    p_a1 = _run_full_pipeline(S_a1_surface, P_comb_va, gammas_255k, clade_scale_dp=0.80, n_dp_passes=2)
    ablations["A1_Plus_SurfaceFmt_and_255kPairs"] = _quartile_breakdown(p_a1, y_va, wlen_va)

    # A2: + Pure Within-Prompt `255k` Length-Regime Unary + Isotropic (`var_shrink=1.0`) Internal Helmert Contrasts
    p_a2 = _run_full_pipeline(
        S_a5_lengated, P_comb_va, gammas_255k, clade_scale_dp=0.80, n_dp_passes=2,
        w_pair_perm=0.65, w_helm_perm=0.045, w_fmt_perm=0.12, use_ext_ref=False, var_shrink=1.0,
    )
    ablations["A2_Plus_255kWithinUnary_IsotropicHelmert"] = _quartile_breakdown(p_a2, y_va, wlen_va)

    # A3: + Heteroscedastic Sibling Contrast Covariance (`var_shrink=0.25`, `v_{c,m}(T) = a + b/T`, internal Helmert)
    p_a3 = _run_full_pipeline(
        S_a5_lengated, P_comb_va, gammas_255k, clade_scale_dp=0.80, n_dp_passes=2,
        w_pair_perm=0.65, w_helm_perm=0.055, w_fmt_perm=0.12, use_ext_ref=False, var_shrink=0.25,
    )
    ablations["A3_Plus_Heteroscedastic_HelmertCov"] = _quartile_breakdown(p_a3, y_va, wlen_va)

    # A4/A5/A6: + Other-(18-k) External Prompt Reference + Variance-Ratio Generalized Eigen-Directions + Length-Gated Fusion
    p_a6 = _run_full_pipeline(
        S_a5_lengated, P_comb_va, gammas_255k, clade_scale_dp=0.80, n_dp_passes=2,
        w_pair_perm=0.70, w_helm_perm=0.060, w_fmt_perm=0.14, use_ext_ref=True, var_shrink=0.22,
    )
    ablations["A6_Full_Other15Ref_VarRatio_LengthGated"] = _quartile_breakdown(p_a6, y_va, wlen_va)

    for tag, res_q in ablations.items():
        qs_p = res_q["quartiles_pct"]
        print(
            f"  {tag:<44s} | Overall={res_q['overall_pct']:5.2f}% | "
            f"Q1(short)={qs_p[0]:5.2f}% | Q2={qs_p[1]:5.2f}% | Q3={qs_p[2]:5.2f}% | Q4(long)={qs_p[3]:5.2f}%",
            flush=True,
        )

    # Save upgraded 255k-pool multi-channel 41-pair projections into `comp_2699_paired_diff_projections.npz`!
    np.savez_compressed(
        os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"),
        proj_tr=P_comb_tr,
        proj_va=P_comb_va,
        proj_te=P_comb_te,
        pairs=np.array(pairs, dtype=np.int64),
        gammas_tr55_oos=gammas_255k.astype(np.float32),
        classes=classes,
    )

    out_summary = {
        "n_mirrored_pool_rows": 255025,
        "n_mirrored_pool_prompts": 44054,
        "n_active_tr55_oof_pairs": n_act_p,
        "has_lora_270k": has_lora,
        "zero_va25_fit_ablations": ablations,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(res_dir, "clade_helmert_quartile_ablation_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(out_summary, fj, indent=2)
    print(f"[Saved] {out_json} ({out_summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
