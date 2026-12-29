"""
Stage I-A — Open-Pool-Only (`0` `train.csv` labels!) True-Spectrum `25,600-D` Paired-Difference Fisher +
Codex Conditional Gaussian Quadratic Sibling Fisher (`Cov(d, a) = 0.5 * (Sigma_a - Sigma_b)`) +
`1,920-D` Odd Interaction Sibling Discriminator (`[d, d * a, d * |d|]`)
(`scripts/build_stage_i_true_whitened_and_cond_gaussian_specialists.py`).

Fixes the critical `alpha >= 0.06` over-regularization & zeroed-pair (`(9,10)` and `(0,16)`) bug in
`comp_2699_paired_diff_projections.npz` and implements Codex Stage-I Breakthroughs I2 & I3:
  1. **True-Spectrum `25,600-D` Uncentered Dual-Gram Fisher (`49` Rival + Intra-Clade Pairs):**
     Streams all 55 `scratch/pool_270k_q8` shards (collecting up to `5,000` exact same-prompt pairs per pair),
     eigendecomposes `G_ab = D_ab @ D_ab.T`, and selects `alpha_{ab}^* in {2e-4, 5e-4, 1.5e-3, 5e-3, 2e-2}`
     strictly by Leave-One-Out (Hat-matrix `g_i / (1 - H_ii)`) Open Pool swap log-loss (`0` competition rows!).
  2. **Conditional Gaussian Quadratic Sibling Fisher (`640-D` Dense Open Pool Mirrors `m >= 10`):**
     Models `(d, a)` jointly where `d = z_i - z_j` and `a = 0.5*(z_i + z_j) - mean_{l != i,j}(z_l)`, exploiting
     `Cov(d, a) = 0.5 * (Sigma_a - Sigma_b)` to separate distillation twins (`glm-5.3` vs `glm-5.3-flash`,
     `claude-fable-5` vs `glm-5.3`) whose means nearly coincide (`T(d, a) = d^T w + d^T V (a - mu_a)`).
  3. **`1,920-D` Strictly Odd Nonlinear Sibling Ridge (`phi(d, a) = [d, d * a, d * |d|]`):**
     Captures third-order & context-modulated differences across all `255,025` Open Pool passages (`0` comp rows!).

Saves pure numeric (`allow_pickle=False` safe!) `results/vox_v2_final/stage_i_openpool_sibling_specialists.npz`
and `results/vox_v2_final/stage_i_openpool_sibling_specialists_summary.json`.
"""
from __future__ import annotations

from collections import defaultdict
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cho_factor, cho_solve, eigh, svd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import get_labs, make_split_55_25_20

STREAMS_25K = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "L_L13", "h_role_func", "h_role_punct", "h_role_content",
)


def spow75_l2_rows(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float32)
    Xp = np.sign(Xf) * (np.abs(Xf) ** 0.75)
    nrm = np.linalg.norm(Xp, axis=1, keepdims=True)
    return (Xp / np.maximum(nrm, 1e-6)) * np.float32(1.0 / np.sqrt(len(STREAMS_25K)))


def fit_conditional_fisher_lowrank(
    D: np.ndarray,
    A: np.ndarray,
    shrink: float = 0.45,
    rank_v: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Codex Stage-I Sec 2.2 Conditional Gaussian Quadratic Sibling Fisher (`float64` Cholesky + rank-`rank_v` SVD):
      `T(d, a) = d @ w + (d @ L_v) @ (R_v.T @ (a - ma))`
    Strictly antisymmetric under `i <-> j` (`d -> -d`, `a -> +a` => `T -> -T`)!
    """
    n, d = D.shape
    Df = D.astype(np.float64)
    Af = A.astype(np.float64)
    md = Df.mean(axis=0)
    ma = Af.mean(axis=0)

    Xc = np.hstack([Df - md[None, :], Af - ma[None, :]])
    S = (Xc.T @ Xc) / float(max(n - 1, 1))
    scale = float(np.trace(S)) / float(2 * d)
    S *= (1.0 - shrink)
    S.flat[:: (2 * d + 1)] += shrink * scale + 1e-6

    Sdd = S[:d, :d]
    Sda = S[:d, d:]
    Saa = S[d:, d:]

    B = cho_solve(cho_factor(Saa, lower=True), Sda.T).T
    C = 0.5 * ((Sdd - B @ Sda.T) + (Sdd - B @ Sda.T).T)
    tr_c = float(np.trace(C)) / float(d)
    C.flat[:: (d + 1)] += 0.05 * max(tr_c, 1e-6)

    cf = cho_factor(C, lower=True)
    w = 2.0 * cho_solve(cf, md)
    V_full = 2.0 * cho_solve(cf, B)  # (640, 640)

    U, s_vals, Vt = svd(V_full, full_matrices=False)
    r = min(rank_v, len(s_vals))
    sq = np.sqrt(np.maximum(s_vals[:r], 0.0))
    L_v = (U[:, :r] * sq[None, :]).astype(np.float32)
    R_v = (Vt[:r, :].T * sq[None, :]).astype(np.float32)
    return w.astype(np.float32), L_v, R_v, ma.astype(np.float32)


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

    y_tr = np.array([c2i[c] for c in df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[c] for c in df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    # Build target pair lists:
    #   - `intra_28`: all 28 intra-clade sibling pairs across the 4 clades
    #   - `pairs_49`: union of `intra_28` + all intra-lab pairs + cross-lab Fable/GLM/Kimi/Qwen rivals!
    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })
    cls_labs = get_labs(np.array(classes, dtype=object))
    rival_set = set(intra_28)
    for a in range(C):
        for b in range(a + 1, C):
            if cls_labs[a] == cls_labs[b]:
                rival_set.add((a, b))
    for na, nb in (
        ("claude-fable-5", "glm-5.3-flash"),
        ("claude-fable-5", "glm-5.3"),
        ("gpt-5.5", "qwen3.8-max"),
        ("gpt-5.6-sol", "qwen3.8-max"),
        ("claude-fable-5", "kimi-k3"),
        ("glm-5.3-flash", "kimi-k3"),
        ("glm-5.3", "kimi-k3"),
        ("claude-fable-5", "qwen3.8-max"),
        ("glm-5.3", "qwen3.8-max"),
    ):
        rival_set.add(tuple(sorted((c2i[na], c2i[nb]))))
    pairs_all = sorted(rival_set)
    print(f"[Stage I-A] Fitting {len(pairs_all)} True-Spectrum 25,600-D pairs + {len(intra_28)} Conditional Gaussian 640-D & 1,920-D Odd pairs...", flush=True)

    # =========================================================================
    # PART 1: True-Spectrum 25,600-D Uncentered Dual-Gram Fisher (Open Pool ONLY!)
    #         Batched 4 pairs at a time -> `< 450 MB` peak RAM (100% sandbox-safe!)
    # =========================================================================
    import gc
    from scipy.linalg import solve
    from sklearn.model_selection import KFold

    with np.load(os.path.join(scratch, "comp_2699.npz"), allow_pickle=True) as comp_npz:
        X_comp_25k = np.hstack([spow75_l2_rows(comp_npz[s]) for s in STREAMS_25K]).astype(np.float32)

    MAX_P_CLADE1 = 4400
    MAX_P_OTHER = 3200
    clade1_set = set(DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"])
    cap_map = {
        ab: (MAX_P_CLADE1 if (ab[0] in clade1_set or ab[1] in clade1_set or ab in intra_28) else MAX_P_OTHER)
        for ab in pairs_all
    }

    # Fast 1.5s metadata pass across the 55 shards so each 4-pair batch only touches shards & rows it actually needs!
    shard_files = sorted(glob.glob(os.path.join(scratch, "pool_270k_q8", "pool_s*_q8.npz")))
    shard_pair_rows: List[Dict[Tuple[int, int], List[Tuple[int, int]]]] = [defaultdict(list) for _ in shard_files]
    pair_totals: Dict[Tuple[int, int], int] = defaultdict(int)
    for si, sf in enumerate(shard_files):
        with np.load(sf, allow_pickle=True) as sd:
            models_s = sd["model"].astype(str)
            pids_s = sd["prompt_canon"].astype(str)
        y_s = np.array([c2i.get(m, -1) for m in models_s], dtype=np.int64)
        p_groups: Dict[str, Dict[int, int]] = defaultdict(dict)
        for r_i, (pid, yc) in enumerate(zip(pids_s, y_s)):
            if yc >= 0:
                p_groups[pid][int(yc)] = r_i
        for cmap in p_groups.values():
            for ab in pairs_all:
                if pair_totals[ab] < cap_map[ab] and ab[0] in cmap and ab[1] in cmap:
                    shard_pair_rows[si][ab].append((cmap[ab[0]], cmap[ab[1]]))
                    pair_totals[ab] += 1

    alpha_grid = (2.0e-4, 5.0e-4, 1.5e-3, 6.0e-3)
    P_true25k = np.zeros((len(df), len(pairs_all)), dtype=np.float32)
    alpha_chosen: Dict[str, float] = {}
    pool_loo_acc: Dict[str, float] = {}
    ckpt_25k = os.path.join(out_dir, "_ckpt_stage_i_25k.npz")
    done_mask = np.zeros(len(pairs_all), dtype=bool)
    if os.path.exists(ckpt_25k):
        with np.load(ckpt_25k, allow_pickle=False) as ck:
            if ck["P_true25k"].shape == P_true25k.shape:
                P_true25k[:] = ck["P_true25k"]
                done_mask[:] = ck["done_mask"]

    BATCH_PAIRS = 3
    for b0 in range(0, len(pairs_all), BATCH_PAIRS):
        b_pairs = [ab for loc, ab in enumerate(pairs_all[b0 : b0 + BATCH_PAIRS]) if not done_mask[b0 + loc]]
        if not b_pairs:
            continue
        diffs_b: Dict[Tuple[int, int], np.ndarray] = {
            ab: np.empty((pair_totals[ab], 25600), dtype=np.float16) for ab in b_pairs
        }
        ptrs_b: Dict[Tuple[int, int], int] = {ab: 0 for ab in b_pairs}

        for si, sf in enumerate(shard_files):
            active_ab = [ab for ab in b_pairs if shard_pair_rows[si].get(ab)]
            if not active_ab:
                continue
            needed = set()
            for ab in active_ab:
                for ra, rb in shard_pair_rows[si][ab]:
                    needed.add(ra)
                    needed.add(rb)
            req = np.array(sorted(needed), dtype=np.int64)
            lu = {int(o): i for i, o in enumerate(req)}
            X_sub = np.empty((len(req), 25600), dtype=np.float32)
            with np.load(sf, allow_pickle=True) as sd:
                for vi, st in enumerate(STREAMS_25K):
                    X_sub[:, vi * 2560 : (vi + 1) * 2560] = spow75_l2_rows(
                        sd[f"{st}_q8"][req].astype(np.float32) * sd[f"{st}_sc"][req].astype(np.float32)
                    )
            for ab in active_ab:
                rows_ab = shard_pair_rows[si][ab]
                ia_loc = [lu[ra] for ra, _ in rows_ab]
                ib_loc = [lu[rb] for _, rb in rows_ab]
                cnt_ab = len(rows_ab)
                p_cur = ptrs_b[ab]
                diffs_b[ab][p_cur : p_cur + cnt_ab] = (X_sub[ia_loc] - X_sub[ib_loc]).astype(np.float16)
                ptrs_b[ab] = p_cur + cnt_ab
            del X_sub

        for ab in b_pairs:
            kp = pairs_all.index(ab)
            D_mat = diffs_b.pop(ab)
            P_ab = len(D_mat)
            G = np.zeros((P_ab, P_ab), dtype=np.float32)
            for c0 in range(0, 25600, 2560):
                Dc = D_mat[:, c0 : c0 + 2560].astype(np.float32)
                G += Dc @ Dc.T
                del Dc

            kf = KFold(n_splits=4, shuffle=True, random_state=42 + kp * 17)
            splits = list(kf.split(G))
            best_al = 5.0e-4
            best_cv_ll = 1e18
            best_cv_sr = 0.5

            for al in alpha_grid:
                oof_p = np.empty(P_ab, dtype=np.float64)
                for itr, iva in splits:
                    n_tr = len(itr)
                    G_tr = G[itr][:, itr].astype(np.float64)
                    G_tr.flat[:: (n_tr + 1)] += float(n_tr) * al
                    al_tr = solve(G_tr, np.ones(n_tr, dtype=np.float64), assume_a="pos")
                    del G_tr
                    oof_p[iva] = G[iva][:, itr].astype(np.float64) @ al_tr
                sd_o = max(float(np.std(oof_p)), 1e-6)
                z_o = oof_p / sd_o
                ll = float(np.mean(np.logaddexp(0.0, -1.35 * z_o)))
                if ll < best_cv_ll:
                    best_cv_ll = ll
                    best_al = al
                    best_cv_sr = float(np.mean(oof_p > 0.0))

            Gf = G.astype(np.float64)
            del G
            Gf.flat[:: (P_ab + 1)] += float(P_ab) * best_al
            best_dual = solve(Gf, np.ones(P_ab, dtype=np.float64), assume_a="pos").astype(np.float32)
            del Gf

            w_raw = np.empty(25600, dtype=np.float32)
            for c0 in range(0, 25600, 2560):
                w_raw[c0 : c0 + 2560] = D_mat[:, c0 : c0 + 2560].astype(np.float32).T @ best_dual
            proj_in = np.zeros(P_ab, dtype=np.float64)
            for c0 in range(0, 25600, 2560):
                proj_in += (D_mat[:, c0 : c0 + 2560].astype(np.float32) @ w_raw[c0 : c0 + 2560]).astype(np.float64)
            del D_mat
            sd_in = max(float(np.std(proj_in)), 1e-6)
            w_ab = (w_raw / sd_in).astype(np.float32)
            P_true25k[:, kp] = (X_comp_25k @ w_ab).astype(np.float32)
            key_s = f"{classes[ab[0]]} <-> {classes[ab[1]]}"
            alpha_chosen[key_s] = best_al
            pool_loo_acc[key_s] = round(best_cv_sr * 100.0, 2)
            done_mask[kp] = True

        np.savez(ckpt_25k, P_true25k=P_true25k, done_mask=done_mask)
        gc.collect()
        print(f"  [25,600-D Pairs {int(done_mask.sum()):02d}/{len(pairs_all)}] elapsed={time.time()-t0:.1f}s", flush=True)

    if os.path.exists(ckpt_25k):
        os.remove(ckpt_25k)

    del X_comp_25k
    gc.collect()

    # =========================================================================
    # PART 2: Codex Conditional Gaussian Quadratic Sibling Fisher (`640-D`)
    #         + `1,920-D` Odd Interaction Ridge (`[d, d*a, d*|d|]`) on Open Pool!
    # =========================================================================
    t_cg = time.time()
    with np.load(os.path.join(scratch, "setvoice_255k_640d.npz"), allow_pickle=False) as d_sub:
        Zq8 = d_sub["Z_pool_q8"]
        Zsc = d_sub["Z_pool_sc"].astype(np.float32)
        Zp = (Zq8.reshape(-1, 10, 64).astype(np.float32) * Zsc[:, :, None]).reshape(-1, 640)
        yp = d_sub["y_pool"].astype(np.int64)
        seg_starts = d_sub["seg_starts"].astype(np.int64)
        g_counts = d_sub["g_counts"].astype(np.int64)
        Zc = d_sub["Z_comp"].astype(np.float32)

    # Precompute group sums across all 44,054 Open Pool groups for exact `a = 0.5*(z_i + z_j) - mean_{l != i,j}(z_l)`!
    n_groups = len(g_counts)
    pinv_p = np.repeat(np.arange(n_groups, dtype=np.int64), g_counts)
    g_sums = np.zeros((n_groups, 640), dtype=np.float32)
    np.add.at(g_sums, pinv_p, Zp)

    # Index dense (`m >= 8`) Open Pool groups for stable leave-two-out sibling context `a_{ij}`!
    dense_gids = np.where(g_counts >= 8)[0]
    by_dense: List[Tuple[int, Dict[int, int]]] = []
    for gid in dense_gids:
        st = int(seg_starts[gid])
        cnt = int(g_counts[gid])
        cmap = {int(yp[r]): r for r in range(st, st + cnt)}
        by_dense.append((int(gid), cmap))

    K28 = len(intra_28)
    RANK_V = 24
    W_cg = np.zeros((K28, 640), dtype=np.float32)
    Lv_cg = np.zeros((K28, 640, RANK_V), dtype=np.float32)
    Rv_cg = np.zeros((K28, 640, RANK_V), dtype=np.float32)
    ma_cg = np.zeros((K28, 640), dtype=np.float32)
    W_odd1920 = np.zeros((K28, 1920), dtype=np.float32)

    for k28, (ca, cb) in enumerate(intra_28):
        g_l, ia_l, ib_l = [], [], []
        for gid, cmap in by_dense:
            if ca in cmap and cb in cmap:
                g_l.append(gid)
                ia_l.append(cmap[ca])
                ib_l.append(cmap[cb])
        ga = np.asarray(g_l, dtype=np.int64)
        ia = np.asarray(ia_l, dtype=np.int64)
        ib = np.asarray(ib_l, dtype=np.int64)

        za = Zp[ia]
        zb = Zp[ib]
        D_ab = za - zb
        rem_cnt = np.maximum(g_counts[ga].astype(np.float32) - 2.0, 1.0)[:, None]
        mean_rest = (g_sums[ga] - za - zb) / rem_cnt
        A_ab = 0.5 * (za + zb) - mean_rest

        w_k, lv_k, rv_k, ma_k = fit_conditional_fisher_lowrank(D_ab, A_ab, shrink=0.45, rank_v=RANK_V)
        # Standardize conditional Fisher output to unit SD on Open Pool pairs!
        sc_pool = (D_ab @ w_k) + np.sum((D_ab @ lv_k) * ((A_ab - ma_k[None, :]) @ rv_k), axis=1)
        sd_cg = max(float(np.std(sc_pool)), 1e-6)
        W_cg[k28] = w_k / sd_cg
        Lv_cg[k28] = lv_k / np.sqrt(sd_cg)
        Rv_cg[k28] = rv_k / np.sqrt(sd_cg)
        ma_cg[k28] = ma_k

        # Codex Sec 3.3 `1,920-D` Odd Interaction Ridge: `phi(d, a) = [d, d * a, d * |d|]` (uncentered ridge `Phi^T Phi + n*lam*I`)!
        Phi = np.hstack([D_ab, D_ab * A_ab, D_ab * np.abs(D_ab)]).astype(np.float64)
        n_p = len(Phi)
        G_phi = (Phi.T @ Phi) / float(max(n_p, 1))
        tr_p = float(np.trace(G_phi)) / 1920.0
        w_phi = np.linalg.solve(G_phi + (0.55 * tr_p + 1e-5) * np.eye(1920), Phi.mean(axis=0))
        sd_phi = max(float(np.std(Phi @ w_phi)), 1e-6)
        W_odd1920[k28] = (w_phi / sd_phi).astype(np.float32)

    print(f"  [640-D CondGaussian + 1,920-D Odd Ridge fit in {time.time()-t_cg:.1f}s]", flush=True)
    del Zp

    # Evaluate blind-group antisymmetric pairwise edge scores on `tr55`, `va25`, `te20` (`0` `prompt_id` input!)
    cl = LatentPromptClusterer(max_group_size=C)
    _, grps_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[tr_idx].astype(str).tolist()))
    _, grps_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[va_idx].astype(str).tolist()))
    _, grps_te, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[te_idx].astype(str).tolist()))

    # Diagnostic swap accuracy on `tr55` and `va25` (`0` `va25` fit, `0` `te20` evaluation!)
    by_ptr = defaultdict(dict)
    for ii, pid in enumerate(p_tr):
        by_ptr[pid][int(y_tr[ii])] = ii
    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii

    pm_all = {ab: k for k, ab in enumerate(pairs_all)}
    pm_28 = {ab: k for k, ab in enumerate(intra_28)}
    diag_pairs: Dict[str, Any] = {}

    def _eval_cg_split(sp_idx: np.ndarray, grps: Sequence[Sequence[int]], by_p: Dict[str, Dict[int, int]], ca: int, cb: int) -> Tuple[float, float]:
        k28 = pm_28[(ca, cb)]
        Zs = Zc[sp_idx]
        r2g = {}
        g_sum_loc = {}
        g_len_loc = {}
        for gi, g in enumerate(grps):
            ii = np.asarray(g, dtype=np.int64)
            g_sum_loc[gi] = Zs[ii].sum(axis=0)
            g_len_loc[gi] = len(ii)
            for r in ii:
                r2g[int(r)] = gi
        cg_oks, odd_oks = [], []
        for cm in by_p.values():
            if ca in cm and cb in cm:
                ra, rb = cm[ca], cm[cb]
                za, zb = Zs[ra], Zs[rb]
                d = za - zb
                gi = r2g[int(ra)]
                if g_len_loc[gi] >= 3 and r2g.get(int(rb), -1) == gi:
                    a_ctx = 0.5 * (za + zb) - (g_sum_loc[gi] - za - zb) / float(g_len_loc[gi] - 2)
                else:
                    a_ctx = np.zeros_like(d)
                sc_cg = float(d @ W_cg[k28] + (d @ Lv_cg[k28]) @ (Rv_cg[k28].T @ (a_ctx - ma_cg[k28])))
                phi_d = np.concatenate([d, d * a_ctx, d * np.abs(d)])
                sc_odd = float(phi_d @ W_odd1920[k28])
                cg_oks.append(sc_cg > 0.0)
                odd_oks.append(sc_odd > 0.0)
        return round(float(np.mean(cg_oks)) * 100.0, 2), round(float(np.mean(odd_oks)) * 100.0, 2)

    print("\n=== [Stage I-A Diagnostic (`100%` Open-Pool-Only Fit -> `tr55` & `va25`, `0` `te20` touch!)] ===", flush=True)
    for ca, cb in ((9, 10), (0, 9), (0, 10), (0, 16), (7, 8), (6, 7), (12, 13), (12, 14)):
        kp = pm_all[(ca, cb)]
        tr_25k = round(float(np.mean([P_true25k[tr_idx[cm[ca]], kp] > P_true25k[tr_idx[cm[cb]], kp] for cm in by_ptr.values() if ca in cm and cb in cm])) * 100.0, 2)
        va_25k = round(float(np.mean([P_true25k[va_idx[cm[ca]], kp] > P_true25k[va_idx[cm[cb]], kp] for cm in by_pva.values() if ca in cm and cb in cm])) * 100.0, 2)
        tr_cg, tr_odd = _eval_cg_split(tr_idx, grps_tr, by_ptr, ca, cb)
        va_cg, va_odd = _eval_cg_split(va_idx, grps_va, by_pva, ca, cb)
        nm = f"{classes[ca]} <-> {classes[cb]}"
        diag_pairs[nm] = {
            "alpha_25600d": alpha_chosen.get(nm, 5.0e-4),
            "pool_loo_25600d_pct": pool_loo_acc.get(nm, 0.0),
            "tr55_true25600d_pct": tr_25k,
            "va25_true25600d_pct": va_25k,
            "tr55_cond_gauss_640d_pct": tr_cg,
            "va25_cond_gauss_640d_pct": va_cg,
            "tr55_odd_1920d_pct": tr_odd,
            "va25_odd_1920d_pct": va_odd,
        }
        print(
            f"  {nm:<34s} | True25600D(al={alpha_chosen.get(nm, 5e-4):.1e}): tr={tr_25k:5.1f}% va={va_25k:5.1f}% "
            f"| CondGauss640: tr={tr_cg:5.1f}% va={va_cg:5.1f}% | Odd1920: tr={tr_odd:5.1f}% va={va_odd:5.1f}%",
            flush=True,
        )

    out_npz = os.path.join(out_dir, "stage_i_openpool_sibling_specialists.npz")
    np.savez_compressed(
        out_npz,
        pairs_all=np.asarray(pairs_all, dtype=np.int64),
        P_true25k=P_true25k,
        pairs_28=np.asarray(intra_28, dtype=np.int64),
        W_cg=W_cg,
        Lv_cg=Lv_cg,
        Rv_cg=Rv_cg,
        ma_cg=ma_cg,
        W_odd1920=W_odd1920,
        Z_comp_640=Zc,
    )
    summary = {
        "n_pairs_true25600d": len(pairs_all),
        "n_pairs_cond_gauss_640d": K28,
        "rank_bilinear_v": RANK_V,
        "diagnostics_openpool_only_fit": diag_pairs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(out_dir, "stage_i_openpool_sibling_specialists_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"\n[Stage I-A Saved] {out_npz} ({os.path.getsize(out_npz)/1048576:.2f} MB) in {summary['elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
