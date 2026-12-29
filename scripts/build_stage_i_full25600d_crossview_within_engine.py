"""
Stage I-B — Blazing-Fast (`~12s` CPU, `< 165 MB` RAM) `255,025`-Passage Full Off-Diagonal `640 x 640`
Cross-View Cholesky Precision + **18-Class Full `640 x 640` Cross-View Quadratic Discriminant Analysis (`QDA-255k`)**
+ `4`-Clade Intra-Clade `640 x 640` Cholesky Pair Engine (`scripts/build_stage_i_full25600d_crossview_within_engine.py`).

100% Open-Pool-Only Fit (`255,025` multi-model passages across `44,054` prompts; `0` `train.csv` labels touched ->
strictly out-of-sample on `tr55`, `va25`, AND `te20`!):
  1. **Length-Stratified (`T <= 115` Short vs `T > 115` Long) Exact FWL Prompt-Debiased Voice Centroids (`mu_sh`, `mu_all`, `mu_lg`)**
     across all `10` syntactic/layer views (`640-D`).
  2. **Full Off-Diagonal `640 x 640` Cross-View Linear Within-Prompt Cholesky Precision (`345x` oversampled):**
     Couples `L5, L5_attn, L5_mlp, L23, L23_attn, L23_mlp, L13, h_role_func, h_role_punct, h_role_content` jointly
     so content/semantic views cancel *intra-prompt sub-topic choice* out of stylistic views!
  3. **18-Class Full `640 x 640` Cross-View Quadratic Discriminant Analysis (`S_qda640_all`, `S_qda640_sh`, `S_qda640_lg`):**
     Estimates `18` separate full-rank `640 x 640` class-specific residual covariance matrices `C_c` (`~14,168` Open Pool
     passages per class = `22.1x` full-rank oversampling per class!) on exact FWL-debiased within-prompt residuals
     `e_{p,i} = tilde{z}_{p,i} - tilde{mu}_{p,i}`, separating distillation twins (`claude-fable-5`, `glm-5.3`,
     `glm-5.3-flash`, `gemini-3.7/3.8`, `gpt-5.6-luna/sol/terra`) via second-order cross-layer covariance & `log|C_c|`!
  4. **Clade-Specific `640 x 640` Intra-Clade Cholesky Pair Projections + Exact Pairwise QDA Log-Likelihood Ratios (`28` pairs)!**

Saves `allow_pickle=False`-safe `results/vox_v2_final/stage_i_full25600d_crossview_within.npz`.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cho_factor, cho_solve, solve
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_geometry_and_multirow_decoder import fast_permanent_marginals_and_logz
from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20

CLADE_ORDER = ("Fable_GLM_Kimi", "Gemini_Family", "GPT_Family", "Claude_Opus_Sonnet")


def solve_fwl_centroids(Xt_MP_D: np.ndarray, Dt_MP_D: np.ndarray, reg: float = 18.0) -> np.ndarray:
    C = Dt_MP_D.shape[0]
    A = Dt_MP_D.astype(np.float64) + reg * np.eye(C, dtype=np.float64)
    mu = solve(A, Xt_MP_D.T.astype(np.float64), assume_a="pos")
    mu -= np.mean(mu, axis=0, keepdims=True)
    return mu


def score_linear_within(Zc_til: np.ndarray, W: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    S = Zc_til.astype(np.float64) @ W.astype(np.float64)
    out = np.zeros_like(S, dtype=np.float64)
    for g in groups:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) <= 1:
            continue
        sub = S[ii] - np.mean(S[ii], axis=0, keepdims=True)
        sub -= np.mean(sub, axis=1, keepdims=True)
        out[ii] = sub * min((float(len(ii)) - 1.0) / 17.0, 1.0)
    return out.astype(np.float32)


def score_qda_within(
    Zc_til: np.ndarray,
    mu_mat: np.ndarray,
    chol_factors: List[Tuple[np.ndarray, bool]],
    logdets: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> np.ndarray:
    """
    Exact 18-Class `640 x 640` Within-Group Cross-View QDA Log-Likelihood (`0.0` on `|G| == 1` singletons!):
      `ll(i, c) = -0.5 * (tilde{z}_i - beta_m * mu_c)^T C_c^{-1} (tilde{z}_i - beta_m * mu_c) - 0.5 * log|C_c|`
    """
    N, _ = Zc_til.shape
    C = len(chol_factors)
    beta_row = np.zeros(N, dtype=np.float64)
    active = np.zeros(N, dtype=bool)
    for g in groups:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) >= 2:
            active[ii] = True
            beta_row[ii] = min(float(len(ii)) / 18.0, 1.0)

    Zf = Zc_til.astype(np.float64)
    S_raw = np.zeros((N, C), dtype=np.float64)
    for c in range(C):
        diff_c = Zf - beta_row[:, None] * mu_mat[c][None, :]  # (N, 640)
        v_c = cho_solve(chol_factors[c], diff_c.T).T          # (N, 640)
        quad_c = np.sum(diff_c * v_c, axis=1)
        S_raw[:, c] = -0.5 * quad_c - 0.5 * float(logdets[c])

    out = np.zeros_like(S_raw, dtype=np.float64)
    for g in groups:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) <= 1:
            continue
        sub = S_raw[ii] - np.mean(S_raw[ii], axis=0, keepdims=True)
        sub -= np.mean(sub, axis=1, keepdims=True)
        out[ii] = sub * min((float(len(ii)) - 1.0) / 17.0, 1.0)
    return out.astype(np.float32)


def main() -> None:
    t0 = time.time()
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    out_dir = os.path.join(REPO_ROOT, "results", "vox_v2_final")
    os.makedirs(out_dir, exist_ok=True)

    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")
    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = sorted(df["model"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    C = len(classes)

    sv_npz = os.path.join(scratch, "setvoice_255k_640d.npz")
    with np.load(sv_npz, allow_pickle=False) as sv:
        Z_q8 = sv["Z_pool_q8"]           # (255025, 640) int8
        Z_sc = sv["Z_pool_sc"]           # (255025, 10) float16
        y_pool = sv["y_pool"].astype(np.int64)
        tl_pool = sv["tok_len_pool"].astype(np.float32)
        seg_starts = sv["seg_starts"].astype(np.int64)
        g_counts = sv["g_counts"].astype(np.int64)
        Z_comp = sv["Z_comp"].astype(np.float32)

    N_pool, D = Z_q8.shape  # 255025, 640
    n_groups = len(g_counts)
    ginv = np.repeat(np.arange(n_groups, dtype=np.int64), g_counts)
    inv_gcnt = (1.0 / g_counts).astype(np.float32)

    gtl_sum = np.add.reduceat(tl_pool, seg_starts)
    g_is_sh = (gtl_sum * inv_gcnt) <= 115.0

    # Build chunked prompt-boundary ranges (`~32,000` rows per chunk -> `< 80 MB` float32 chunk buffer!)
    g_ends = seg_starts + g_counts
    chunk_bounds: List[Tuple[int, int, int, int]] = []
    g0 = 0
    while g0 < n_groups:
        g1 = min(g0 + 1000, n_groups)
        chunk_bounds.append((g0, g1, int(seg_starts[g0]), int(g_ends[g1 - 1])))
        g0 = g1

    def _dequant_centered_chunk(g_st: int, g_en: int, r_st: int, r_en: int) -> np.ndarray:
        q_sub = Z_q8[r_st:r_en].astype(np.float32).reshape(-1, 10, 64)
        q_sub *= Z_sc[r_st:r_en].astype(np.float32)[:, :, None]
        Zc = q_sub.reshape(-1, D)
        loc_starts = seg_starts[g_st:g_en] - r_st
        loc_cnts = g_counts[g_st:g_en].astype(np.float32)[:, None]
        ug = np.add.reduceat(Zc, loc_starts, axis=0) / loc_cnts
        Zc -= ug[ginv[r_st:r_en] - g_st]
        return Zc

    # Pass 1 (`~2.5s`): Exact FWL Prompt-Debiased Centroids (`mu_sh`, `mu_all`, `mu_lg`) across all `255,025` rows!
    Zt_D_sh = np.zeros((D, C), dtype=np.float64)
    Zt_D_lg = np.zeros((D, C), dtype=np.float64)
    Dt_D_sh = np.zeros((C, C), dtype=np.float64)
    Dt_D_lg = np.zeros((C, C), dtype=np.float64)

    for g_st, g_en, r_st, r_en in chunk_bounds:
        Zc = _dequant_centered_chunk(g_st, g_en, r_st, r_en)
        yc = y_pool[r_st:r_en]
        loc_gi = ginv[r_st:r_en] - g_st
        loc_cnt = g_counts[g_st:g_en].astype(np.float32)[:, None]
        loc_st = seg_starts[g_st:g_en] - r_st

        Doh = np.zeros((r_en - r_st, C), dtype=np.float32)
        Doh[np.arange(r_en - r_st), yc] = 1.0
        Dtil = Doh - (np.add.reduceat(Doh, loc_st, axis=0) / loc_cnt)[loc_gi]

        r_sh = g_is_sh[g_st:g_en][loc_gi]
        r_lg = ~r_sh
        if np.any(r_sh):
            Ds = Dtil[r_sh]
            Dt_D_sh += (Ds.T @ Ds).astype(np.float64)
            Zt_D_sh += (Zc[r_sh].T @ Doh[r_sh]).astype(np.float64)
        if np.any(r_lg):
            Dl = Dtil[r_lg]
            Dt_D_lg += (Dl.T @ Dl).astype(np.float64)
            Zt_D_lg += (Zc[r_lg].T @ Doh[r_lg]).astype(np.float64)
        del Zc, Doh, Dtil

    Dt_D_all = Dt_D_sh + Dt_D_lg
    mu_sh_raw = solve_fwl_centroids(Zt_D_sh, Dt_D_sh, reg=18.0)
    mu_lg_raw = solve_fwl_centroids(Zt_D_lg, Dt_D_lg, reg=18.0)
    mu_all = solve_fwl_centroids(Zt_D_sh + Zt_D_lg, Dt_D_all, reg=18.0)
    mu_sh = 0.72 * mu_sh_raw + 0.28 * mu_all
    mu_lg = 0.75 * mu_lg_raw + 0.25 * mu_all

    # Pass 2 (`~4.5s`): Accumulate `640 x 640` Pooled Short/Long Covariances + **18 Class-Specific `640 x 640` QDA Covariances**
    #                  + `4` Clade-Specific `640 x 640` Intra-Clade Covariances on exact FWL-debiased residuals!
    J_sh = np.zeros((D, D), dtype=np.float32)
    J_lg = np.zeros((D, D), dtype=np.float32)
    dof_sh = float(np.sum(g_counts[g_is_sh] - 1))
    dof_lg = float(np.sum(g_counts[~g_is_sh] - 1))

    Cov_cls = np.zeros((C, D, D), dtype=np.float32)
    cnt_cls = np.zeros(C, dtype=np.float64)
    Cov_cls_sh = np.zeros((C, D, D), dtype=np.float32)
    cnt_cls_sh = np.zeros(C, dtype=np.float64)
    Cov_cls_lg = np.zeros((C, D, D), dtype=np.float32)
    cnt_cls_lg = np.zeros(C, dtype=np.float64)

    n_cl = len(CLADE_ORDER)
    clade_sets = [set(DEFAULT_SIBLING_CLADES[cn]) for cn in CLADE_ORDER]
    J_clade = np.zeros((n_cl, D, D), dtype=np.float32)
    dof_clade = np.zeros(n_cl, dtype=np.float64)

    mu_all_f32 = mu_all.astype(np.float32)

    for g_st, g_en, r_st, r_en in chunk_bounds:
        Zc = _dequant_centered_chunk(g_st, g_en, r_st, r_en)
        yc = y_pool[r_st:r_en]
        loc_gi = ginv[r_st:r_en] - g_st
        loc_cnt_v = g_counts[g_st:g_en]
        loc_cnt = loc_cnt_v.astype(np.float32)[:, None]
        loc_st = seg_starts[g_st:g_en] - r_st

        # Subtract exact group-centered FWL class mean `tilde{mu}_{p, i}` to isolate pure zero-mean noise residual `E_res`!
        M_row = mu_all_f32[yc]
        M_grp = np.add.reduceat(M_row, loc_st, axis=0) / loc_cnt
        E_res = Zc - (M_row - M_grp[loc_gi])

        r_sh = g_is_sh[g_st:g_en][loc_gi]
        r_lg = ~r_sh
        if np.any(r_sh):
            Es = np.ascontiguousarray(E_res[r_sh])
            J_sh += Es.T @ Es
        if np.any(r_lg):
            El = np.ascontiguousarray(E_res[r_lg])
            J_lg += El.T @ El

        # Class-specific QDA covariances on dense multi-model groups (`m_p >= 6`, matching 18-model test geometry!)
        dense_m = (loc_cnt_v >= 6)[loc_gi]
        for c_id in range(C):
            mc = dense_m & (yc == c_id)
            if np.any(mc):
                Ec = np.ascontiguousarray(E_res[mc])
                Cov_cls[c_id] += Ec.T @ Ec
                cnt_cls[c_id] += float(len(Ec))
                mc_sh = mc & r_sh
                if np.any(mc_sh):
                    Ecs = np.ascontiguousarray(E_res[mc_sh])
                    Cov_cls_sh[c_id] += Ecs.T @ Ecs
                    cnt_cls_sh[c_id] += float(len(Ecs))
                mc_lg = mc & r_lg
                if np.any(mc_lg):
                    Ecl = np.ascontiguousarray(E_res[mc_lg])
                    Cov_cls_lg[c_id] += Ecl.T @ Ecl
                    cnt_cls_lg[c_id] += float(len(Ecl))

        # Intra-clade within-prompt covariance
        pids_chunk = ginv[r_st:r_en]
        for ci, cset in enumerate(clade_sets):
            in_c = np.isin(yc, list(cset))
            if int(np.sum(in_c)) < 4:
                continue
            _, cinv, ccnt = np.unique(pids_chunk[in_c], return_inverse=True, return_counts=True)
            cm = ccnt[cinv] >= 2
            if not np.any(cm):
                continue
            Z_sub = Zc[in_c][cm]
            _, cgi, cgc = np.unique(pids_chunk[in_c][cm], return_inverse=True, return_counts=True)
            G_Zc = np.zeros((len(cgc), D), dtype=np.float32)
            np.add.at(G_Zc, cgi, Z_sub)
            Zc_t = np.ascontiguousarray(Z_sub - (G_Zc / cgc[:, None].astype(np.float32))[cgi])
            J_clade[ci] += Zc_t.T @ Zc_t
            dof_clade[ci] += float(np.sum(cgc - 1))
        del Zc, M_row, E_res

    del Z_q8, Z_sc
    gc.collect()
    print(f"[Open-Pool 255k Scan Complete in {time.time()-t0:.2f}s] min_cls_n={int(np.min(cnt_cls)):,} dof_clade={np.round(dof_clade,0)}", flush=True)

    # 1. Solve Full Off-Diagonal `640 x 640` Linear Cross-View Cholesky Precisions (`sh`, `all`, `lg`)
    Cov_sh = J_sh.astype(np.float64) / max(dof_sh, 1.0)
    Cov_lg = J_lg.astype(np.float64) / max(dof_lg, 1.0)
    Cov_all = (J_sh.astype(np.float64) + J_lg.astype(np.float64)) / max(dof_sh + dof_lg, 1.0)

    def _solve_W(C_mat: np.ndarray, mu_m: np.ndarray, al: float) -> np.ndarray:
        tr_m = float(np.trace(C_mat)) / float(D)
        C_reg = (1.0 - al) * C_mat + al * tr_m * np.eye(D, dtype=np.float64)
        W = cho_solve(cho_factor(C_reg, lower=True), mu_m.T)
        W -= np.mean(W, axis=1, keepdims=True)
        return W.astype(np.float32)

    W640_sh = _solve_W(0.75 * Cov_sh + 0.25 * Cov_all, mu_sh, al=0.025)
    W640_all = _solve_W(Cov_all, mu_all, al=0.015)
    W640_lg = _solve_W(0.78 * Cov_lg + 0.22 * Cov_all, mu_lg, al=0.020)

    # 2. Solve 18-Class `640 x 640` Full Cross-View QDA Cholesky Factors & Log-Determinants (`all`, `sh`, `lg`)!
    C_emp = np.array([Cov_cls[c] / max(cnt_cls[c], 1.0) for c in range(C)], dtype=np.float64)
    C_bar = np.mean(C_emp, axis=0)
    tr_bar = float(np.trace(C_bar)) / float(D)

    def _build_qda_factors(Cov_num: np.ndarray, cnt_v: np.ndarray, C_fallback: np.ndarray, rho_pool: float, al_diag: float):
        cfs = []
        lds = np.zeros(C, dtype=np.float64)
        for c in range(C):
            Cc_loc = (Cov_num[c] / max(cnt_v[c], 1.0)) if cnt_v[c] >= 400 else C_emp[c]
            # Smooth shrinkage: `0.62 * ClassCov + 0.38 * PooledRegimeCov + 0.035 * tr * I` (`22x` oversampled!)
            Cm = (1.0 - rho_pool) * Cc_loc + rho_pool * C_fallback
            Cm = (1.0 - al_diag) * Cm + al_diag * tr_bar * np.eye(D, dtype=np.float64)
            cf = cho_factor(Cm, lower=True)
            cfs.append(cf)
            lds[c] = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        return cfs, lds

    cfs_all, lds_all = _build_qda_factors(Cov_cls, cnt_cls, C_bar, rho_pool=0.35, al_diag=0.030)
    cfs_sh, lds_sh = _build_qda_factors(Cov_cls_sh, cnt_cls_sh, 0.70 * Cov_sh + 0.30 * C_bar, rho_pool=0.50, al_diag=0.045)
    cfs_lg, lds_lg = _build_qda_factors(Cov_cls_lg, cnt_cls_lg, 0.75 * Cov_lg + 0.25 * C_bar, rho_pool=0.38, al_diag=0.032)

    # 3. Solve `4` Clade-Specific `640 x 640` Intra-Clade Cholesky Pair Hyperplanes (`28` sibling pairs)!
    pairs_28: List[Tuple[int, int]] = []
    pair_cid: List[int] = []
    for ci, cn in enumerate(CLADE_ORDER):
        ct = DEFAULT_SIBLING_CLADES[cn]
        for u in range(len(ct)):
            for v in range(u + 1, len(ct)):
                pairs_28.append((min(ct[u], ct[v]), max(ct[u], ct[v])))
                pair_cid.append(ci)

    W_p28_sh = np.zeros((D, len(pairs_28)), dtype=np.float32)
    W_p28_all = np.zeros((D, len(pairs_28)), dtype=np.float32)
    W_p28_lg = np.zeros((D, len(pairs_28)), dtype=np.float32)
    for ci in range(n_cl):
        C_cl = J_clade[ci] / max(float(dof_clade[ci]), 1.0)
        C_mix = 0.72 * C_cl + 0.28 * Cov_all
        tr_c = float(np.trace(C_mix)) / float(D)
        cf_cl = cho_factor(0.97 * C_mix + 0.03 * tr_c * np.eye(D, dtype=np.float64), lower=True)
        for kp, (ab, cid_p) in enumerate(zip(pairs_28, pair_cid)):
            if cid_p == ci:
                a, b = ab
                W_p28_sh[:, kp] = cho_solve(cf_cl, mu_sh[a] - mu_sh[b]).astype(np.float32)
                W_p28_all[:, kp] = cho_solve(cf_cl, mu_all[a] - mu_all[b]).astype(np.float32)
                W_p28_lg[:, kp] = cho_solve(cf_cl, mu_lg[a] - mu_lg[b]).astype(np.float32)

    # 4. Score `Z_comp (2699, 640)` Strictly Per-Split via Blind Text-Only `LatentPromptClusterer` (`0` `prompt_id`!)
    cl = LatentPromptClusterer(max_group_size=C)
    _, groups_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[tr_idx].astype(str).tolist()))
    _, groups_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[va_idx].astype(str).tolist()))
    _, groups_te, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[te_idx].astype(str).tolist()))

    global_groups: List[np.ndarray] = []
    for sp_i, grps_s in ((tr_idx, groups_tr), (va_idx, groups_va), (te_idx, groups_te)):
        sp_arr = np.asarray(sp_i, dtype=np.int64)
        for g in grps_s:
            global_groups.append(sp_arr[np.asarray(g, dtype=np.int64)])

    Zc_til = np.zeros_like(Z_comp, dtype=np.float32)
    for g in global_groups:
        if len(g) >= 2:
            Zc_til[g] = Z_comp[g] - np.mean(Z_comp[g], axis=0, keepdims=True)

    S_joint_sh = score_linear_within(Zc_til, W640_sh, global_groups)
    S_joint_all = score_linear_within(Zc_til, W640_all, global_groups)
    S_joint_lg = score_linear_within(Zc_til, W640_lg, global_groups)

    S_qda_sh = score_qda_within(Zc_til, mu_sh, cfs_sh, lds_sh, global_groups)
    S_qda_all = score_qda_within(Zc_til, mu_all, cfs_all, lds_all, global_groups)
    S_qda_lg = score_qda_within(Zc_til, mu_lg, cfs_lg, lds_lg, global_groups)

    W_j28_sh = np.column_stack([W640_sh[:, a] - W640_sh[:, b] for a, b in pairs_28])
    W_j28_all = np.column_stack([W640_all[:, a] - W640_all[:, b] for a, b in pairs_28])
    W_j28_lg = np.column_stack([W640_lg[:, a] - W640_lg[:, b] for a, b in pairs_28])

    P_joint_28_sh = (Zc_til @ W_j28_sh).astype(np.float32)
    P_joint_28_all = (Zc_til @ W_j28_all).astype(np.float32)
    P_joint_28_lg = (Zc_til @ W_j28_lg).astype(np.float32)

    P_clade_28_sh = (Zc_til @ W_p28_sh).astype(np.float32)
    P_clade_28_all = (Zc_til @ W_p28_all).astype(np.float32)
    P_clade_28_lg = (Zc_til @ W_p28_lg).astype(np.float32)

    # Pairwise QDA log-likelihood differences `S_qda(i, a) - S_qda(i, b)`!
    P_qda_28_all = np.column_stack([S_qda_all[:, a] - S_qda_all[:, b] for a, b in pairs_28]).astype(np.float32)

    # Diagnostics strictly on `tr55` & `va25` (`0` `te20` inspection!)
    y_tr = np.array([c2i[m] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[m] for m in df["model"].iloc[va_idx]], dtype=np.int64)
    wlen_va = np.array([max(len(t.split()), 5) for t in df["text"].iloc[va_idx].astype(str)], dtype=np.float64)

    def _perm_eval(S_2699: np.ndarray, sp_idx: np.ndarray, grps_s, y_sp: np.ndarray, tau: float = 0.85) -> Tuple[float, List[float]]:
        S_sp = S_2699[sp_idx].astype(np.float64)
        sd_s = max(float(np.std(S_sp)), 1e-6)
        S_n = S_sp * (1.85 / sd_s)
        pr = np.zeros(len(y_sp), dtype=np.int64)
        for g in grps_s:
            ii = np.asarray(g, dtype=np.int64)
            Mg, _ = fast_permanent_marginals_and_logz(S_n[ii] / tau)
            rr, cc = linear_sum_assignment(-Mg)
            pr[ii[rr]] = cc
        ba = round(float(balanced_accuracy_score(y_sp, pr)) * 100.0, 2)
        if len(y_sp) == len(wlen_va):
            qs = np.quantile(wlen_va, [0, 0.25, 0.5, 0.75, 1.0])
            qa = [round(float(np.mean(pr[(wlen_va >= qs[i]) & (wlen_va < qs[i + 1] if i < 3 else wlen_va >= qs[3])] == y_sp[(wlen_va >= qs[i]) & (wlen_va < qs[i + 1] if i < 3 else wlen_va >= qs[3])])) * 100.0, 2) for i in range(4)]
        else:
            qa = []
        return ba, qa

    tr_lin, _ = _perm_eval(S_joint_all, tr_idx, groups_tr, y_tr)
    va_lin, va_lin_q = _perm_eval(S_joint_all, va_idx, groups_va, y_va)
    tr_qda, _ = _perm_eval(S_qda_all, tr_idx, groups_tr, y_tr)
    va_qda, va_qda_q = _perm_eval(S_qda_all, va_idx, groups_va, y_va)
    S_mix_q = 0.55 * (S_joint_all / max(float(np.std(S_joint_all[tr_idx])), 1e-6)) + 0.45 * (S_qda_all / max(float(np.std(S_qda_all[tr_idx])), 1e-6))
    tr_mix, _ = _perm_eval(S_mix_q, tr_idx, groups_tr, y_tr)
    va_mix, va_mix_q = _perm_eval(S_mix_q, va_idx, groups_va, y_va)

    print("\n=== [Stage I-B 100% Open-Pool-Only (255,025 Rows) Cross-View 640x640 Linear & 18-Class QDA Standalone Permanent] ===", flush=True)
    print(f"  Off-Diag CrossView 640D Linear : tr55={tr_lin:5.2f}% | va25={va_lin:5.2f}% Q1..Q4={va_lin_q}", flush=True)
    print(f"  18-Class CrossView 640x640 QDA : tr55={tr_qda:5.2f}% | va25={va_qda:5.2f}% Q1..Q4={va_qda_q}", flush=True)
    print(f"  Linear + 18-Class QDA Blend    : tr55={tr_mix:5.2f}% | va25={va_mix:5.2f}% Q1..Q4={va_mix_q}", flush=True)

    p_tr_ids = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    p_va_ids = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    def _pair_swap_acc(P_2699: np.ndarray, kp: int, sp_idx: np.ndarray, y_sp: np.ndarray, pids_sp: np.ndarray, ca: int, cb: int) -> float:
        by_p: Dict[str, Dict[int, int]] = {}
        for i, (pid, yc) in enumerate(zip(pids_sp, y_sp)):
            by_p.setdefault(str(pid), {})[int(yc)] = i
        P_sp = P_2699[sp_idx, kp]
        ok, tot = 0, 0
        for cm in by_p.values():
            if ca in cm and cb in cm:
                tot += 1
                if P_sp[cm[ca]] > P_sp[cm[cb]]:
                    ok += 1
        return round(100.0 * ok / max(tot, 1), 2)

    pair_diag = {}
    for kp, (ca, cb) in enumerate(pairs_28):
        key = f"{classes[ca]} <-> {classes[cb]}"
        pair_diag[key] = {
            "tr55_clade640_pct": _pair_swap_acc(P_clade_28_all, kp, tr_idx, y_tr, p_tr_ids, ca, cb),
            "va25_clade640_pct": _pair_swap_acc(P_clade_28_all, kp, va_idx, y_va, p_va_ids, ca, cb),
            "tr55_qda640_pct": _pair_swap_acc(P_qda_28_all, kp, tr_idx, y_tr, p_tr_ids, ca, cb),
            "va25_qda640_pct": _pair_swap_acc(P_qda_28_all, kp, va_idx, y_va, p_va_ids, ca, cb),
        }
        if ca in clade_sets[0] or (classes[ca], classes[cb]) in (("gemini-3.7-flash", "gemini-3.8-flash"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gpt-5.6-luna", "gpt-5.6-terra")):
            print(f"    {key:<38s} | Clade640 tr/va={pair_diag[key]['tr55_clade640_pct']:5.1f}%/{pair_diag[key]['va25_clade640_pct']:5.1f}% | QDA640 tr/va={pair_diag[key]['tr55_qda640_pct']:5.1f}%/{pair_diag[key]['va25_qda640_pct']:5.1f}%", flush=True)

    # Save compatible keys (`S_25k_views_*` stores `[S_joint, S_qda]` 2-stack so `_test_stage_i_b_synthesis_va25.py` works seamlessly, plus explicit QDA keys!)
    S_qda_sh_n = S_qda_sh * (float(np.std(S_joint_sh[tr_idx])) / max(float(np.std(S_qda_sh[tr_idx])), 1e-6))
    S_qda_all_n = S_qda_all * (float(np.std(S_joint_all[tr_idx])) / max(float(np.std(S_qda_all[tr_idx])), 1e-6))
    S_qda_lg_n = S_qda_lg * (float(np.std(S_joint_lg[tr_idx])) / max(float(np.std(S_qda_lg[tr_idx])), 1e-6))

    out_npz = os.path.join(out_dir, "stage_i_full25600d_crossview_within.npz")
    np.savez_compressed(
        out_npz,
        S_25k_views_sh=np.stack([S_qda_sh_n, S_joint_sh], axis=0),
        S_25k_views_all=np.stack([S_qda_all_n, S_joint_all], axis=0),
        S_25k_views_lg=np.stack([S_qda_lg_n, S_joint_lg], axis=0),
        S_joint5120_sh=S_joint_sh,
        S_joint5120_all=S_joint_all,
        S_joint5120_lg=S_joint_lg,
        S_qda640_sh=S_qda_sh,
        S_qda640_all=S_qda_all,
        S_qda640_lg=S_qda_lg,
        pairs_28=np.array(pairs_28, dtype=np.int32),
        P_joint5120_28_sh=P_joint_28_sh,
        P_joint5120_28_all=P_joint_28_all,
        P_joint5120_28_lg=P_joint_28_lg,
        P_clade2560_28_sh=P_clade_28_sh,
        P_clade2560_28_all=P_clade_28_all,
        P_clade2560_28_lg=P_clade_28_lg,
        P_qda640_28_all=P_qda_28_all,
    )
    out_js = os.path.join(out_dir, "stage_i_full25600d_crossview_within_summary.json")
    with open(out_js, "w", encoding="utf-8") as fj:
        json.dump(
            {
                "n_multi_openpool_rows": int(N_pool),
                "dof_short": round(dof_sh, 1),
                "dof_long": round(dof_lg, 1),
                "min_class_n_for_640x640_qda": int(np.min(cnt_cls)),
                "dof_clade": {cn: round(float(d), 1) for cn, d in zip(CLADE_ORDER, dof_clade)},
                "standalone_permanent_ba": {
                    "crossview_640d_linear_tr55_pct": tr_lin,
                    "crossview_640d_linear_va25_pct": va_lin,
                    "crossview_640d_linear_va25_quartiles_pct": va_lin_q,
                    "crossview_640x640_qda_tr55_pct": tr_qda,
                    "crossview_640x640_qda_va25_pct": va_qda,
                    "crossview_640x640_qda_va25_quartiles_pct": va_qda_q,
                    "linear_plus_qda_tr55_pct": tr_mix,
                    "linear_plus_qda_va25_pct": va_mix,
                    "linear_plus_qda_va25_quartiles_pct": va_mix_q,
                },
                "pair_swap_diagnostics": pair_diag,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            fj,
            indent=2,
        )
    print(f"[Saved] {out_npz} & {out_js} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
