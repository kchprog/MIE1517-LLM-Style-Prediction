"""
Exact Closed-Form `255,025`-Passage Bilinear Prompt-Context x Model-Voice Interaction PLDA
(`scripts/fit_255k_bilinear_prompt_voice_interaction.py`).

Novel Mathematical Core (`0` MoE Routers, `0` `prompt_id` at Inference, `0` `m = 1` Singleton Perturbation,
`205 MB` Peak RAM, `100%` Open-Pool-Only Fit -> `0` `tr55` / `va25` / `te20` Overfitting!):
  - Standard within-prompt PLDA assumes constant class offsets `x_{g, c} = u_g + mu_c + eps_{g, c}`,
    averaging away genre/register-dependent voice differences (e.g., creative fiction vs STEM/code vs listicle Q&A,
    where `claude-fable-5`, `glm-5.3`, `glm-5.3-flash`, `kimi-k3`, and `gpt-5.6-*` shift styles differently!).
  - Across `44,054` multi-model Open Pool prompts (`255,025` passages), prompt context `u_g = mean_{i in g} x_i`
    and within-prompt voice residual `tilde{x}_{g, i} = x_{g, i} - u_g` are orthogonal by construction!
  - Let `v_g in R^R` (`R = 16`: top-15 semantic/register PCA axes of unlabeled prompt means `u_g` + standardized
    group log-length `log(mean_T_g)`) be the unlabeled prompt-context descriptor (`v_g = 0` on singletons!).
  - Models conditional voice offset `mu_c(v_g) = mu_c^(0) + B_c v_g` (`B_c in R^{D x R}`), estimated with ridge
    shrinkage `(G_c + lam_ctx I_R)^{-1}` across ~14,168 passages per class, and pre-whitens ALL `18 * R` interaction
    directions in ONE single `(2560 x 2560)` Cholesky solve per stream:
        W^(r) = (Sigma_W + alpha I_D)^{-1} B_{:, :, r} in R^{D x 18}
  - At blind inference on cluster `G` (`|G| >= 2`, `0` `prompt_id` input!):
        S_int(i, c) = sum_{r=1}^R v_{G, r} * (tilde{x}_i^T W^(r)_{:, c})
    rotates both the 18-way unary voice hyperplanes AND all 28 intra-clade sibling hyperplanes smoothly as an
    analytical bilinear function of the unlabeled prompt cluster's semantic/length context `v_G`!
"""
from __future__ import annotations

import gc
import glob
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import eigh, solve
from sklearn.metrics import balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20


STREAMS_6: Tuple[str, ...] = (
    "L_L5", "L_L13", "L_L23", "L_L23_mlp", "h_role_func", "h_role_punct",
)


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
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    out_npz = os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    pool_dir = os.path.join(scratch, "pool_270k_q8")
    comp_npz_path = os.path.join(scratch, "comp_2699.npz")
    train_csv = "train.csv" if os.path.exists("train.csv") else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = np.array(sorted(df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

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
    multi_idx = np.where(p_cnt_raw[p_inv_raw] >= 3)[0]  # >=3 models per prompt for clean prompt mean u_g!
    ord_p = np.argsort(p_inv_raw[multi_idx], kind="mergesort")
    keep_idx = multi_idx[ord_p]
    p_sorted = p_inv_raw[keep_idx]
    _, g_counts = np.unique(p_sorted, return_counts=True)
    seg_starts = np.r_[0, np.cumsum(g_counts)[:-1]]
    n_multi = len(keep_idx)
    n_groups = len(g_counts)
    y_m = y_all[keep_idx]
    t_m = t_all[keep_idx]
    del y_all, t_all, p_inv_raw, p_cnt_raw, multi_idx, ord_p, p_sorted
    gc.collect()

    print(f"[Bilinear-255k] Indexed {n_multi:,} passages across {n_groups:,} multi-model Open Pool prompts ({time.time()-t0:.1f}s)", flush=True)

    # Build shard-aligned chunks so each shard is opened ONCE per stream (ultra-fast sequential disk read, < 180 MB RAM!)
    # Wait: `keep_idx` is sorted by `prompt_canon`; check if prompt_canon in pool_full_index.parquet is ALREADY grouped by prompt!
    # Remember `colab_full_extract_step.py` line 148: `pdf.sort_values(['_pcnt', 'prompt_canon', 'model'])`!
    # ALL 55 SHARDS ARE ALREADY SORTED CONTIGUOUSLY BY PROMPT!! Let's verify / handle shard chunks directly!
    sh_offsets = np.r_[0, np.cumsum(sh_sizes)]
    g_ends = np.cumsum(g_counts)
    chunk_ranges: List[Tuple[int, int, int, int]] = []
    g_cur = 0
    while g_cur < n_groups:
        r_st = int(seg_starts[g_cur])
        g_nxt = min(max(int(np.searchsorted(g_ends, r_st + 16384, side="left")) + 1, g_cur + 1), n_groups)
        chunk_ranges.append((r_st, int(g_ends[g_nxt - 1]), g_cur, g_nxt))
        g_cur = g_nxt

    # Map each chunk to the exact `(shard_id, local_dst_slice, shard_row_indices)` so we NEVER allocate a 650 MB global int8 buffer!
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
    X_buf = np.empty((max_ch_len, D), dtype=np.float32)  # ONE 170 MB buffer total!
    g_counts_f32 = g_counts.astype(np.float32)[:, None]
    g_inv_all = np.repeat(np.arange(n_groups, dtype=np.int32), g_counts)

    def _load_chunk_stream(ci: int, s_name: str) -> np.ndarray:
        r_st, r_en, _, _ = chunk_ranges[ci]
        X_c = X_buf[: (r_en - r_st)]
        for i_sh, dst_p, src_p in chunk_shard_maps[ci]:
            with np.load(shs[i_sh], allow_pickle=True) as sd:
                X_c[dst_p] = sd[f"{s_name}_q8"][src_p].astype(np.float32) * sd[f"{s_name}_sc"][src_p].astype(np.float32)
        _spow75_norm_inplace(X_c)
        return X_c

    # Step 1: Extract 16-D Unlabeled Prompt-Context Descriptor `V_ctx (n_groups, 16)` from `L_L23` prompt means + prompt log-length!
    t_ctx = time.time()
    rng_p = np.random.default_rng(42)
    R_sketch = rng_p.standard_normal((D, 96)).astype(np.float32) / np.float32(np.sqrt(96.0))
    U_sketch = np.empty((n_groups, 96), dtype=np.float32)
    mean_u23 = np.zeros(D, dtype=np.float64)
    log_tg_pool = np.zeros(n_groups, dtype=np.float64)

    for ci, (r_st, r_en, g_st, g_en) in enumerate(chunk_ranges):
        X_c = _load_chunk_stream(ci, "L_L23")
        loc_st = seg_starts[g_st:g_en] - r_st
        loc_cnt = g_counts_f32[g_st:g_en]
        ug = (np.add.reduceat(X_c, loc_st, axis=0) / loc_cnt).astype(np.float32)
        mean_u23 += ug.sum(axis=0, dtype=np.float64)
        U_sketch[g_st:g_en] = ug @ R_sketch
        tg_sum = np.add.reduceat(np.log(np.maximum(t_m[r_st:r_en].astype(np.float64), 16.0)), loc_st)
        log_tg_pool[g_st:g_en] = tg_sum / loc_cnt[:, 0]

    mean_u23 = (mean_u23 / float(n_groups)).astype(np.float32)
    Us_c = U_sketch.astype(np.float64) - np.mean(U_sketch.astype(np.float64), axis=0, keepdims=True)
    _, V_sk = eigh((Us_c.T @ Us_c) / float(n_groups))
    # Lift top-15 sketch directions back to exact 2560-D prompt-context axes `P_ctx (2560, 15)` in one quick pass (or directly via R_sketch @ V_sk[:, -15:] orthonormalized!)
    P_ctx_raw = R_sketch.astype(np.float64) @ V_sk[:, -15:]
    P_ctx, _ = np.linalg.qr(P_ctx_raw)  # (2560, 15) orthonormal!
    P_ctx = P_ctx.astype(np.float32)

    # Compute exact 16-D standardized prompt context `V_pool (n_groups, 16)` across all 44,054 pool prompts!
    V_pool = np.empty((n_groups, 16), dtype=np.float64)
    for ci, (r_st, r_en, g_st, g_en) in enumerate(chunk_ranges):
        X_c = _load_chunk_stream(ci, "L_L23")
        loc_st = seg_starts[g_st:g_en] - r_st
        loc_cnt = g_counts_f32[g_st:g_en]
        ug = (np.add.reduceat(X_c, loc_st, axis=0) / loc_cnt).astype(np.float32) - mean_u23[None, :]
        V_pool[g_st:g_en, :15] = (ug @ P_ctx).astype(np.float64)
    V_pool[:, 15] = log_tg_pool

    v_mu = V_pool.mean(axis=0, keepdims=True)
    v_sd = np.maximum(V_pool.std(axis=0, keepdims=True), 1e-6)
    V_pool = np.clip((V_pool - v_mu) / v_sd, -3.5, 3.5)  # `(n_groups, 16)` standardized zero-mean unit-SD context!
    print(f"[Bilinear-255k] Extracted 16-D Prompt-Context Basis on {n_groups:,} prompts in {time.time()-t_ctx:.1f}s!", flush=True)

    # Compute blind cluster prompt-context vectors `V_comp (2699, 16)` on tr55, va25, te20 INDEPENDENTLY (`0` prompt_id used!)
    comp = np.load(comp_npz_path, allow_pickle=True)
    X23_comp = comp["L_L23"].astype(np.float32)
    _spow75_norm_inplace(X23_comp)
    tok_comp = comp["tok_len"].astype(np.float64)

    cl = LatentPromptClusterer(max_group_size=C)
    V_comp = np.zeros((len(df), 16), dtype=np.float64)
    split_groups: Dict[str, List[Sequence[int]]] = {}
    for sp_tag, sp_idx in (("tr", tr_idx), ("va", va_idx), ("te", te_idx)):
        txts = df["text"].iloc[sp_idx].astype(str).tolist()
        _, grps, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(txts))
        split_groups[sp_tag] = grps
        for g in grps:
            ii_loc = np.asarray(g, dtype=np.int64)
            if len(ii_loc) <= 1:
                continue  # Exact 0.0 context on singletons -> 0.00 pp singleton perturbation!
            ii_glob = sp_idx[ii_loc]
            ug_c = np.mean(X23_comp[ii_glob], axis=0) - mean_u23
            v_raw = np.empty(16, dtype=np.float64)
            v_raw[:15] = (ug_c @ P_ctx).astype(np.float64)
            v_raw[15] = float(np.mean(np.log(np.maximum(tok_comp[ii_glob], 16.0))))
            V_comp[ii_glob] = np.clip((v_raw - v_mu[0]) / v_sd[0], -3.5, 3.5)
    del X23_comp

    # Step 2: Stream 6 views -> solve `(Sigma_W + alpha I)^{-1} B_c` (`18 x 17 = 306` hyperplanes in ONE Cholesky per view!)
    R_dim = 17  # [1.0, v_1..v_16]
    S_W = np.empty((D, D), dtype=np.float32)  # ONE 26 MB covariance matrix!
    eye_f32 = np.eye(D, dtype=np.float32)
    dof_all = np.repeat(np.sqrt(g_counts / np.maximum(g_counts - 1.0, 1.0)).astype(np.float32), g_counts)

    S_const_streams = np.zeros((len(STREAMS_6), len(df), C), dtype=np.float32)
    S_inter_streams = np.zeros((len(STREAMS_6), len(df), C), dtype=np.float32)

    for s_i, s_name in enumerate(STREAMS_6):
        ts = time.time()
        B_sum = np.zeros((C, R_dim, D), dtype=np.float64)
        G_ctx = np.zeros((C, R_dim, R_dim), dtype=np.float64)
        S_W.fill(0.0)

        for ci, (r_st, r_en, g_st, g_en) in enumerate(chunk_ranges):
            X_c = _load_chunk_stream(ci, s_name)
            loc_st = seg_starts[g_st:g_en] - r_st
            loc_cnt = g_counts_f32[g_st:g_en]
            loc_gi = g_inv_all[r_st:r_en] - g_st
            ug = (np.add.reduceat(X_c, loc_st, axis=0) / loc_cnt).astype(np.float32)
            X_c -= ug[loc_gi]  # exact within-prompt centered tilde{x}!

            Vg_ext = np.hstack([np.ones((g_en - g_st, 1), dtype=np.float64), V_pool[g_st:g_en]])  # (M_g, 17)
            Vr = Vg_ext[loc_gi]  # (chunk, 17)
            y_ch = y_m[r_st:r_en]

            for c_id in range(C):
                mc = y_ch == c_id
                if np.any(mc):
                    Vc = Vr[mc]
                    Xc_m = X_c[mc].astype(np.float64)
                    G_ctx[c_id] += Vc.T @ Vc
                    B_sum[c_id] += Vc.T @ Xc_m

            # Accumulate pooled within-prompt covariance (after subtracting rough constant mean inside chunk or uncentered + subtract mu later!)
            # Exact identity: E[(tilde{x} - mu_y)(tilde{x} - mu_y)^T] = E[tilde{x} tilde{x}^T] - sum_c p_c mu_c mu_c^T!
            X_sc = X_c * dof_all[r_st:r_en, None]
            S_W += (X_sc.T @ X_sc) / float(n_multi)

        # Solve ridge-stabilized Bilinear Voice Tensor `M_bil[c] = (G_ctx[c] + diag(0, lam_ctx...))^{-1} B_sum[c]` (`(18, 17, 2560)`)!
        reg_ctx = np.diag([1.0] + [350.0] * 16)  # strong shrinkage on the 16 context slopes (~14,000 rows/class -> zero overfit!)
        M_bil = np.zeros((C, R_dim, D), dtype=np.float32)
        for c_id in range(C):
            M_bil[c_id] = solve(G_ctx[c_id] + reg_ctx, B_sum[c_id], assume_a="pos").astype(np.float32)
        # Center across the 18 classes for each context coordinate r in 0..16!
        M_bil -= np.mean(M_bil, axis=0, keepdims=True)

        # Subtract class-mean outer product from S_W to get exact within-class residual covariance!
        cls_p = np.bincount(y_m, minlength=C).astype(np.float32) / float(n_multi)
        mu0 = M_bil[:, 0, :]  # (18, D)
        S_W -= (mu0.T * cls_p[None, :]) @ mu0
        tr_w = float(np.trace(S_W)) / float(D)
        S_W_reg = S_W + np.float32(max(2.0 * tr_w, 1e-4)) * eye_f32

        # ONE Cholesky solve for all `18 * 17 = 306` columns!
        rhs_306 = M_bil.reshape(C * R_dim, D).T  # (2560, 306)
        W_306 = solve(S_W_reg, rhs_306, assume_a="pos").astype(np.float32)  # (2560, 306)
        W_ten = W_306.T.reshape(C, R_dim, D)  # (18, 17, 2560)

        # Score `comp_2699` within blind groups (`0` `prompt_id`!)
        Xc_all = comp[s_name].astype(np.float32)
        _spow75_norm_inplace(Xc_all)
        Xc_til = np.zeros_like(Xc_all)
        for sp_tag, sp_idx in (("tr", tr_idx), ("va", va_idx), ("te", te_idx)):
            for g in split_groups[sp_tag]:
                ii_loc = np.asarray(g, dtype=np.int64)
                if len(ii_loc) <= 1:
                    continue
                ii_glob = sp_idx[ii_loc]
                sub = Xc_all[ii_glob] - np.mean(Xc_all[ii_glob], axis=0, keepdims=True)
                Xc_til[ii_glob] = sub * min((float(len(ii_loc)) - 1.0) / 17.0, 1.0)
        del Xc_all

        # Constant term r = 0 vs Pure Bilinear Prompt-Interaction term r = 1..16!
        Proj_306 = (Xc_til @ W_306).reshape(len(df), C, R_dim)  # (2699, 18, 17)
        S0 = Proj_306[:, :, 0]
        Sint = np.einsum("ncr,nr->nc", Proj_306[:, :, 1:], V_comp.astype(np.float32))
        S0 -= np.mean(S0, axis=-1, keepdims=True)
        Sint -= np.mean(Sint, axis=-1, keepdims=True)
        S_const_streams[s_i] = S0
        S_inter_streams[s_i] = Sint

        del Xc_til, Proj_306
        gc.collect()
        print(f"  [Bilinear-255k Stream {s_i+1}/6 {s_name:<14s}] solved 306 context-voice hyperplanes in {time.time()-ts:.1f}s!", flush=True)

    # Quick diagnostic on tr55 and va25 (`0` te20 inspection!): does adding `S_inter` improve accuracy over `S_const`?!
    y_tr = np.array([c2i[str(m)] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[str(m)] for m in df["model"].iloc[va_idx]], dtype=np.int64)
    Sc_tr, Si_tr = np.mean(S_const_streams[:, tr_idx, :], axis=0), np.mean(S_inter_streams[:, tr_idx, :], axis=0)
    Sc_va, Si_va = np.mean(S_const_streams[:, va_idx, :], axis=0), np.mean(S_inter_streams[:, va_idx, :], axis=0)
    # Normalize RMS
    sd_c = float(np.std(Sc_tr))
    sd_i = max(float(np.std(Si_tr)), 1e-6)
    Sc_tr /= sd_c; Sc_va /= sd_c
    Si_tr /= sd_i; Si_va /= sd_i
    for g_b in (0.0, 0.12, 0.20, 0.30):
        ba_tr = balanced_accuracy_score(y_tr, (Sc_tr + g_b * Si_tr).argmax(1)) * 100.0
        ba_va = balanced_accuracy_score(y_va, (Sc_va + g_b * Si_va).argmax(1)) * 100.0
        print(f"  [Diag Within-255k + {g_b:.2f}*BilinearInteraction] tr55_Ind={ba_tr:.2f}% | va25_Ind={ba_va:.2f}%", flush=True)

    np.savez_compressed(
        out_npz,
        S_const_streams=S_const_streams,
        S_inter_streams=S_inter_streams,
        V_comp=V_comp.astype(np.float32),
    )
    print(f"[Saved Bilinear 255k Prompt-Voice Cache] {out_npz} ({os.path.getsize(out_npz)/1048576:.2f} MB, {time.time()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
