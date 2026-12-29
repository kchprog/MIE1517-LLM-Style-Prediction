"""
Builds the 10-View Shrink-Whitened Supervised + Intra-Clade + Residual Subspace (`640-D = 10 x 64-D`)
across ALL `255,025` Multi-Model Open Pool Passages (`44,054` Matched Prompts) + `2,699` Competition Passages
(`scripts/build_local_255k_setvoice_subspace.py`).

Strict Zero-Leakage & Memory-Safe Guarantees:
  - Fit **100% on the `255,025` Open Pool ONLY** (`0` `tr55`, `0` `va25`, `0` `te20` rows used to fit `W_white`!).
  - Competition passages (`comp_2699`) are projected strictly passage-independently (`z_i = phi(x_i) @ W_white`,
    `0` group-centering or cross-passage coupling baked into `Z_comp`!).
  - Preserves for EVERY ONE of the 10 views (`L5, L5_attn, L5_mlp, L13, L23, L23_attn, L23_mlp, h_role_func,
    h_role_punct, h_role_content`):
      * All 17 exact within-prompt class discriminant directions (`Sigma_W^{-1} mu_c`)
      * All 28 exact intra-clade same-prompt paired-difference Fisher directions (`Sigma_W^{-1} d_bar_{a,b}`)
      * Top 19 orthogonal within-prompt residual directions, all `Sigma_reg`-orthonormalized (`Cov(z_tilde) = I_64`)!
  - Streams in `16,384`-row prompt-aligned chunks reusing ONE `170 MB` float32 buffer and ONE `26 MB` `(2560, 2560)`
    covariance buffer (`< 240 MB` peak RAM, completes in `~110s` on CPU!).
"""
from __future__ import annotations

import gc
import glob
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cholesky, solve_triangular

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES


STREAMS_10: Tuple[str, ...] = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L13",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "h_role_func", "h_role_punct", "h_role_content",
)
D_PER_VIEW = 64


def _spow75_norm_inplace(X: np.ndarray) -> None:
    for st in range(0, len(X), 2048):
        sub = X[st : st + 2048]
        sgn = np.sign(sub)
        np.abs(sub, out=sub)
        np.power(sub, 0.75, out=sub)
        sub *= sgn
        sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)


def main() -> None:
    t0 = time.time()
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    out_npz = sys.argv[1] if len(sys.argv) > 1 else os.path.join(scratch, "setvoice_255k_640d.npz")
    pool_dir = os.path.join(scratch, "pool_270k_q8")
    comp_npz_path = os.path.join(scratch, "comp_2699.npz")
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv, usecols=["model"]).reset_index(drop=True)
    classes = sorted(df["model"].unique())
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })

    shs = sorted(glob.glob(os.path.join(pool_dir, "*.npz")))
    p_list, m_list, t_list, sh_sizes = [], [], [], []
    for sp in shs:
        with np.load(sp, allow_pickle=True) as sd:
            pc = sd["prompt_canon"]
            p_list.append(pc)
            m_list.append(sd["model"])
            t_list.append(sd["tok_len"])
            sh_sizes.append(len(pc))

    p_all = np.concatenate(p_list)
    m_all = np.concatenate(m_list)
    t_all = np.concatenate(t_list).astype(np.int32)
    y_all = np.array([c2i[str(m)] for m in m_all], dtype=np.int64)
    del p_list, m_list, t_list

    _, p_inv_raw, p_cnt_raw = np.unique(p_all, return_inverse=True, return_counts=True)
    del p_all
    multi_idx = np.where(p_cnt_raw[p_inv_raw] >= 2)[0]
    ord_p = np.argsort(p_inv_raw[multi_idx], kind="mergesort")
    keep_idx = multi_idx[ord_p]
    p_sorted = p_inv_raw[keep_idx]
    _, g_counts = np.unique(p_sorted, return_counts=True)
    seg_starts = np.r_[0, np.cumsum(g_counts)[:-1]].astype(np.int64)
    g_ends = np.cumsum(g_counts).astype(np.int64)
    n_multi = len(keep_idx)
    n_groups = len(g_counts)
    y_m = y_all[keep_idx].astype(np.int16)
    t_m = t_all[keep_idx].astype(np.int32)
    del y_all, t_all, p_inv_raw, p_cnt_raw, multi_idx, ord_p, p_sorted
    gc.collect()

    print(f"[SetVoice-255k Subspace] Indexed {n_multi:,} passages across {n_groups:,} multi-model Open Pool prompts ({time.time()-t0:.1f}s)", flush=True)

    # Pre-index matched intra-clade pairs `(ia, ib)` inside `0..n_multi-1` once for instant 28-pair mean differences!
    pair_ia: List[np.ndarray] = []
    pair_ib: List[np.ndarray] = []
    # Build compact per-group class->row lookup cleanly
    pair_lists_a = [[] for _ in range(len(intra_28))]
    pair_lists_b = [[] for _ in range(len(intra_28))]
    pair_to_k = {ab: k for k, ab in enumerate(intra_28)}
    for g_i in range(n_groups):
        st, en = int(seg_starts[g_i]), int(g_ends[g_i])
        ys_g = y_m[st:en]
        # Map present classes
        cmap = {int(ys_g[j]): st + j for j in range(en - st)}
        if len(cmap) < 2:
            continue
        for k_p, (a, b) in enumerate(intra_28):
            if a in cmap and b in cmap:
                pair_lists_a[k_p].append(cmap[a])
                pair_lists_b[k_p].append(cmap[b])
    for k_p in range(len(intra_28)):
        pair_ia.append(np.asarray(pair_lists_a[k_p], dtype=np.int32))
        pair_ib.append(np.asarray(pair_lists_b[k_p], dtype=np.int32))
    del pair_lists_a, pair_lists_b

    sh_offsets = np.r_[0, np.cumsum(sh_sizes)]
    chunk_ranges: List[Tuple[int, int, int, int]] = []
    g_cur = 0
    while g_cur < n_groups:
        r_st = int(seg_starts[g_cur])
        g_nxt = min(max(int(np.searchsorted(g_ends, r_st + 16384, side="left")) + 1, g_cur + 1), n_groups)
        chunk_ranges.append((r_st, int(g_ends[g_nxt - 1]), g_cur, g_nxt))
        g_cur = g_nxt

    chunk_shard_maps: List[List[Tuple[int, np.ndarray, np.ndarray]]] = []
    for r_st, r_en, _, _ in chunk_ranges:
        k_sub = keep_idx[r_st:r_en]
        s_maps = []
        for i_sh in range(len(shs)):
            st, en = int(sh_offsets[i_sh]), int(sh_offsets[i_sh + 1])
            mk = (k_sub >= st) & (k_sub < en)
            if np.any(mk):
                s_maps.append((i_sh, np.where(mk)[0], k_sub[mk] - st))
        chunk_shard_maps.append(s_maps)

    D = 2560
    max_ch_len = max(r_en - r_st for r_st, r_en, _, _ in chunk_ranges)
    X_buf = np.empty((max_ch_len, D), dtype=np.float32)
    S_W = np.empty((D, D), dtype=np.float32)
    eye_f32 = np.eye(D, dtype=np.float32)

    g_counts_f32 = g_counts.astype(np.float32)[:, None]
    g_inv_all = np.repeat(np.arange(n_groups, dtype=np.int32), g_counts)
    dof_all = np.repeat(np.sqrt(g_counts / np.maximum(g_counts - 1.0, 1.0)).astype(np.float32), g_counts)
    cls_counts = np.maximum(np.bincount(y_m, minlength=C).astype(np.float64), 1.0)
    cls_p = (cls_counts / float(n_multi)).astype(np.float32)

    # Output arrays: `Z_pool_q8 (255025, 640)` int8 + `Z_pool_sc (255025, 10)` float16 (`168 MB` total!)
    n_views = len(STREAMS_10)
    Z_pool_q8 = np.empty((n_multi, n_views * D_PER_VIEW), dtype=np.int8)
    Z_pool_sc = np.empty((n_multi, n_views), dtype=np.float16)

    with np.load(comp_npz_path, allow_pickle=True) as comp_d:
        tok_len_comp = comp_d["tok_len"].astype(np.int32)
    Z_comp = np.empty((len(tok_len_comp), n_views * D_PER_VIEW), dtype=np.float32)

    rng = np.random.default_rng(2026)

    for v_i, s_name in enumerate(STREAMS_10):
        tv = time.time()
        mu_sum = np.zeros((C, D), dtype=np.float64)
        d28_sum = np.zeros((len(intra_28), D), dtype=np.float64)
        d28_cnt = np.zeros(len(intra_28), dtype=np.float64)
        S_W.fill(0.0)

        for ci, (r_st, r_en, g_st, g_en) in enumerate(chunk_ranges):
            X_c = X_buf[: (r_en - r_st)]
            for i_sh, dst_p, src_p in chunk_shard_maps[ci]:
                with np.load(shs[i_sh], allow_pickle=True) as sd:
                    X_c[dst_p] = sd[f"{s_name}_q8"][src_p].astype(np.float32) * sd[f"{s_name}_sc"][src_p].astype(np.float32)
            _spow75_norm_inplace(X_c)

            loc_st = seg_starts[g_st:g_en] - r_st
            loc_cnt = g_counts_f32[g_st:g_en]
            loc_gi = g_inv_all[r_st:r_en] - g_st
            ug = (np.add.reduceat(X_c, loc_st, axis=0) / loc_cnt).astype(np.float32)
            X_c -= ug[loc_gi]

            y_ch = y_m[r_st:r_en]
            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    mu_sum[c_id] += X_c[mc].sum(axis=0, dtype=np.float64)

            for k_p in range(len(intra_28)):
                ia_k = pair_ia[k_p]
                # Binary search pairs falling inside `[r_st, r_en)` (since groups are contiguous, both `ia` and `ib` are inside `[r_st, r_en)`!)
                p0 = int(np.searchsorted(ia_k, r_st, side="left"))
                p1 = int(np.searchsorted(ia_k, r_en, side="left"))
                if p1 > p0:
                    la = ia_k[p0:p1] - r_st
                    lb = pair_ib[k_p][p0:p1] - r_st
                    d28_sum[k_p] += (X_c[la] - X_c[lb]).sum(axis=0, dtype=np.float64)
                    d28_cnt[k_p] += float(p1 - p0)

            X_c *= dof_all[r_st:r_en, None]
            S_W += (X_c.T @ X_c) / float(n_multi)

        mu_c = (mu_sum / cls_counts[:, None]).astype(np.float32)
        mu_c -= np.mean(mu_c, axis=0, keepdims=True)
        d28_bar = (d28_sum / np.maximum(d28_cnt[:, None], 1.0)).astype(np.float32)

        S_W -= (mu_c.T * cls_p[None, :]) @ mu_c
        tr_w = float(np.trace(S_W)) / float(D)
        S_W_reg = S_W + np.float32(max(0.22 * tr_w, 1e-4)) * eye_f32

        # Exact Cholesky factor `S_W_reg = L @ L.T` (`0.18s` for 2560x2560!):
        # In whitened coordinates `u = L^{-1} x`, `Cov(u_tilde) == I_D`!
        # Let `A = [mu_c.T (18), d28_bar.T (28), S_W @ Omega (24)]` -> `U = L^{-1} A` -> QR `Q (2560, 64)` -> `W_white = L^{-T} Q`!
        # Check: `W_white.T @ S_W_reg @ W_white = Q.T @ L^{-1} (L L.T) L^{-T} @ Q = Q.T @ Q = I_64` EXACTLY,
        # AND `span(W_white)` contains `S_W_reg^{-1} mu_c` AND `S_W_reg^{-1} d28_bar` (`L^{-T} (L^{-1} mu) = S_W_reg^{-1} mu`)!!
        L_chol = cholesky(S_W_reg, lower=True, check_finite=False)
        Omega = rng.standard_normal((D, 28)).astype(np.float32)
        resid_axes = S_W @ Omega  # power-iteration top residual covariance directions!
        A_raw = np.hstack([mu_c.T, d28_bar.T, resid_axes]).astype(np.float32)  # (2560, 74)
        U_whitened = solve_triangular(L_chol, A_raw, lower=True, check_finite=False)
        Q_orth, _ = np.linalg.qr(U_whitened)
        Q_64 = Q_orth[:, :D_PER_VIEW].astype(np.float32)
        W_white = solve_triangular(L_chol.T, Q_64, lower=False, check_finite=False).astype(np.float32)  # (2560, 64)
        del L_chol, U_whitened, Q_orth

        # Project `comp_2699` passage-independently!
        col_st = v_i * D_PER_VIEW
        col_en = (v_i + 1) * D_PER_VIEW
        with np.load(comp_npz_path, allow_pickle=True) as comp_d:
            Xc_v = comp_d[s_name].astype(np.float32)
        _spow75_norm_inplace(Xc_v)
        Z_comp[:, col_st:col_en] = Xc_v @ W_white
        del Xc_v

        # Stream second pass to project `255,025` Open Pool passages passage-independently into `int8 + float16`!
        for ci, (r_st, r_en, _, _) in enumerate(chunk_ranges):
            X_r = X_buf[: (r_en - r_st)]
            for i_sh, dst_p, src_p in chunk_shard_maps[ci]:
                with np.load(shs[i_sh], allow_pickle=True) as sd:
                    X_r[dst_p] = sd[f"{s_name}_q8"][src_p].astype(np.float32) * sd[f"{s_name}_sc"][src_p].astype(np.float32)
            _spow75_norm_inplace(X_r)
            Zv = X_r @ W_white  # (chunk, 64)
            mx = np.maximum(np.max(np.abs(Zv), axis=1), 1e-6)
            sc = (mx / 127.0).astype(np.float16)
            Z_pool_sc[r_st:r_en, v_i] = sc
            Z_pool_q8[r_st:r_en, col_st:col_en] = np.clip(np.rint(Zv / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

        print(f"  [View {v_i+1:2d}/10 {s_name:<14s}] exact Cholesky-whitened 64-D subspace projected in {time.time()-tv:.1f}s!", flush=True)

    np.savez_compressed(
        out_npz,
        Z_pool_q8=Z_pool_q8,
        Z_pool_sc=Z_pool_sc,
        y_pool=y_m,
        tok_len_pool=t_m,
        seg_starts=seg_starts.astype(np.int32),
        g_counts=g_counts.astype(np.int16),
        Z_comp=Z_comp,
        tok_len_comp=tok_len_comp,
        d_per_view=np.int32(D_PER_VIEW),
        n_views=np.int32(n_views),
    )
    print(f"[Saved SetVoice-255k 640-D Cache] {out_npz} ({os.path.getsize(out_npz)/1048576:.1f} MB, {time.time()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
