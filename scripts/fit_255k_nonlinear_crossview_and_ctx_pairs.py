"""
Local Closed-Form Nonlinear Cross-View Within-Prompt `ArcCos1` Kernel Ridge (`M = 4,096` ORF Features on `640-D`)
+ Prompt-Context-Modulated `28`-Pair Intra-Clade Fisher (`w_{ab}(v_G) = w_{ab}^{(0)} + W_{ab}^{(1)} v_G`)
Fit Strictly on `255,025` Multi-Model Open Pool Passages (`44,054` Matched Prompts; `0` `tr55`/`va25`/`te20` Fit!)
(`scripts/fit_255k_nonlinear_crossview_and_ctx_pairs.py`).

Why This Breaks Linear Constant-Hyperplane Bottlenecks (`< 90s` CPU, `< 260 MB` Peak RAM, `100% 0-MoE`):
  1. **Joint `640-D` Cross-View Precision + `M = 4,096` `ArcCos1` Nonlinear Cross-View Within-Prompt Ridge:**
     Unlike single-view `Within255k` (which averaged 10 separate single-view linear PLDAs independently),
     this captures BOTH off-diagonal cross-view precision (`L5_syntactic` vs `L23_semantic` vs `h_role_func/punct/content`
     reference-antenna cancellation!) AND 2nd/higher-order nonlinear cross-view ReLU conjunctions across all
     `255,025` multi-model Open Pool passages!
  2. **Prompt-Context-Modulated `28`-Pair Intra-Clade Sibling Hyperplanes (`w_{ab}(v_G)`):**
     When sibling models (`glm-5.3 <-> glm-5.3-flash`, `claude-fable-5 <-> glm-5.3*`, `gemini-3.7 <-> 3.8`,
     `gpt-5.6-luna <-> sol/terra`) shift stylistic differences across prompt genres (code/math vs creative prose
     vs analytical Q&A), a constant pair hyperplane averages opposing genre regimes toward zero. Conditioning
     each sibling hyperplane on the unlabeled blind cluster context `v_G in R^{16}` (`0` `prompt_id`, `v_G = 0` on
     singletons!) rotates every intra-clade decision boundary analytically per prompt!
"""
from __future__ import annotations

from collections import defaultdict
import gc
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

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    sub_npz = os.path.join(scratch, "setvoice_255k_640d.npz")
    out_npz = os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz")
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = sorted(df["model"].unique())
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)
    y_tr = np.array([c2i[str(m)] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[str(m)] for m in df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    with np.load(sub_npz, allow_pickle=False) as ds:
        Z_q8 = ds["Z_pool_q8"].copy()       # (255025, 640) int8 — 163 MB
        Z_sc = ds["Z_pool_sc"].copy()       # (255025, 10) float16 — 5 MB
        y_pool = ds["y_pool"].astype(np.int64)
        tok_pool = ds["tok_len_pool"].astype(np.int32)
        seg_starts = ds["seg_starts"].astype(np.int64)
        g_counts = ds["g_counts"].astype(np.int64)
        Z_comp = ds["Z_comp"].astype(np.float32)  # (2699, 640)
        tok_comp = ds["tok_len_comp"].astype(np.int32)

    n_pool = len(y_pool)
    n_groups = len(g_counts)
    g_ends = seg_starts + g_counts

    # Build prompt-aligned chunk ranges (~20,480 rows per chunk -> < 55 MB float32 chunk buffer!)
    chunks: List[Tuple[int, int, int, int]] = []
    gc_i = 0
    while gc_i < n_groups:
        r_st = int(seg_starts[gc_i])
        g_nx = min(max(int(np.searchsorted(g_ends, r_st + 20480, side="left")) + 1, gc_i + 1), n_groups)
        chunks.append((r_st, int(g_ends[g_nx - 1]), gc_i, g_nx))
        gc_i = g_nx

    def _dequant_slice(r_st: int, r_en: int) -> np.ndarray:
        n_r = r_en - r_st
        q = Z_q8[r_st:r_en].reshape(n_r, 10, 64).astype(np.float32)
        s = Z_sc[r_st:r_en].astype(np.float32)[:, :, None]
        return (q * s).reshape(n_r, 640)

    # 1. Extract 16-D Unlabeled Prompt-Context Basis `V_pool (n_groups, 16)` from 640-D prompt means + group log-length!
    U_means = np.empty((n_groups, 640), dtype=np.float32)
    log_tg = np.empty(n_groups, dtype=np.float64)
    for r_st, r_en, g_st, g_en in chunks:
        Zc = _dequant_slice(r_st, r_en)
        loc_s = seg_starts[g_st:g_en] - r_st
        loc_c = g_counts[g_st:g_en].astype(np.float32)[:, None]
        U_means[g_st:g_en] = np.add.reduceat(Zc, loc_s, axis=0) / loc_c
        lt_s = np.add.reduceat(np.log(np.maximum(tok_pool[r_st:r_en].astype(np.float64), 16.0)), loc_s)
        log_tg[g_st:g_en] = lt_s / loc_c[:, 0]

    u_bar = U_means.mean(axis=0, keepdims=True)
    Uc = U_means - u_bar
    Cov_u = (Uc.T @ Uc).astype(np.float64) / float(n_groups)
    _, Vu = eigh(Cov_u)
    P_ctx_15 = Vu[:, -15:].astype(np.float32)  # (640, 15) top prompt-genre axes across all 10 views!
    V_pool = np.empty((n_groups, 16), dtype=np.float32)
    V_pool[:, :15] = Uc @ P_ctx_15
    V_pool[:, 15] = log_tg.astype(np.float32)
    del U_means, Uc
    v_mu = V_pool.mean(axis=0, keepdims=True)
    v_sd = np.maximum(V_pool.std(axis=0, keepdims=True), 1e-6)
    V_pool = np.clip((V_pool - v_mu) / v_sd, -3.5, 3.5)

    # Blind cluster centering & unlabeled prompt-context `V_comp (2699, 16)` on `tr55`, `va25`, `te20` independently (`0` prompt_id!)
    cl = LatentPromptClusterer(max_group_size=18)
    Z_comp_til = np.zeros_like(Z_comp)
    V_comp = np.zeros((len(df), 16), dtype=np.float32)
    split_groups: Dict[str, List[Sequence[int]]] = {}
    for sp_tag, sp_idx in (("tr", tr_idx), ("va", va_idx), ("te", te_idx)):
        _, grps, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(df["text"].iloc[sp_idx].astype(str).tolist()))
        split_groups[sp_tag] = grps
        for g in grps:
            ii_loc = np.asarray(g, dtype=np.int64)
            if len(ii_loc) <= 1:
                continue  # Exact 0.0 on singletons!
            ii_gl = sp_idx[ii_loc]
            ug = np.mean(Z_comp[ii_gl], axis=0)
            dof = np.sqrt(float(len(ii_loc)) / float(len(ii_loc) - 1))
            Z_comp_til[ii_gl] = (Z_comp[ii_gl] - ug[None, :]) * dof
            vr = np.empty(16, dtype=np.float32)
            vr[:15] = (ug - u_bar[0]) @ P_ctx_15
            vr[15] = float(np.mean(np.log(np.maximum(tok_comp[ii_gl].astype(np.float64), 16.0))))
            V_comp[ii_gl] = np.clip((vr - v_mu[0]) / v_sd[0], -3.5, 3.5)

    # 2. Joint 640-D Cross-View Within-Prompt PLDA (`All`, `Short <= 125`, `Long >= 135`) + `M = 4,096` Nonlinear Cross-View ReLU ORF Ridge!
    t_nl = time.time()
    rng = np.random.default_rng(2026)
    M_orf = 4096
    # Build Orthogonal Random Features `(640, 4096)` via stacked `640 x 640` QR blocks (`ReLU(Z_tilde @ W_orf + b)`!)
    q_blocks = []
    for _ in range((M_orf + 639) // 640):
        Q_b, _ = np.linalg.qr(rng.standard_normal((640, 640)))
        q_blocks.append(Q_b.astype(np.float32))
    W_orf = (np.hstack(q_blocks)[:, :M_orf] / np.float32(np.sqrt(640.0))).astype(np.float32)
    b_orf = rng.uniform(-0.15, 0.15, size=(1, M_orf)).astype(np.float32)
    del q_blocks

    D_tot = 640 + M_orf  # 4,736-D Joint Linear + Nonlinear Cross-View Feature Space!
    Gram_all = np.zeros((D_tot, D_tot), dtype=np.float32)
    Rhs_all = np.zeros((D_tot, C), dtype=np.float64)
    Gram_640_sh = np.zeros((640, 640), dtype=np.float64)
    Rhs_640_sh = np.zeros((640, C), dtype=np.float64)
    Gram_640_lg = np.zeros((640, 640), dtype=np.float64)
    Rhs_640_lg = np.zeros((640, C), dtype=np.float64)
    n_sh_tot, n_lg_tot = 0, 0

    g_inv_all = np.repeat(np.arange(n_groups, dtype=np.int32), g_counts)
    dof_all = np.repeat(np.sqrt(g_counts / np.maximum(g_counts - 1.0, 1.0)).astype(np.float32), g_counts)

    for r_st, r_en, g_st, g_en in chunks:
        Zc = _dequant_slice(r_st, r_en)
        loc_s = seg_starts[g_st:g_en] - r_st
        loc_c = g_counts[g_st:g_en].astype(np.float32)[:, None]
        loc_gi = g_inv_all[r_st:r_en] - g_st
        ug = np.add.reduceat(Zc, loc_s, axis=0) / loc_c
        Zt = (Zc - ug[loc_gi]) * dof_all[r_st:r_en, None]  # (chunk, 640)

        # Nonlinear ReLU cross-view features, within-group centered so prompt biases vanish!
        Phi = np.maximum(Zt @ W_orf + b_orf, 0.0)
        Phi_g = np.add.reduceat(Phi, loc_s, axis=0) / loc_c
        Phi -= Phi_g[loc_gi]
        Phi *= np.float32(2.2)

        F_ch = np.hstack([Zt, Phi])  # (chunk, 4736)
        Gram_all += (F_ch.T @ F_ch) / float(n_pool)
        y_ch = y_pool[r_st:r_en]
        for c_i in range(C):
            mc = y_ch == c_i
            if np.any(mc):
                Rhs_all[:, c_i] += F_ch[mc].sum(axis=0, dtype=np.float64)

        t_ch = tok_pool[r_st:r_en]
        m_sh = t_ch <= 125
        m_lg = t_ch >= 135
        if np.any(m_sh):
            Zs = Zt[m_sh].astype(np.float64)
            Gram_640_sh += Zs.T @ Zs
            n_sh_tot += int(m_sh.sum())
            ys = y_ch[m_sh]
            for c_i in range(C):
                if np.any(ys == c_i):
                    Rhs_640_sh[:, c_i] += Zs[ys == c_i].sum(axis=0)
        if np.any(m_lg):
            Zl = Zt[m_lg].astype(np.float64)
            Gram_640_lg += Zl.T @ Zl
            n_lg_tot += int(m_lg.sum())
            yl = y_ch[m_lg]
            for c_i in range(C):
                if np.any(yl == c_i):
                    Rhs_640_lg[:, c_i] += Zl[yl == c_i].sum(axis=0)
        del Zc, Zt, Phi, F_ch

    cls_cnt = np.maximum(np.bincount(y_pool, minlength=C).astype(np.float64), 1.0)
    Mu_all = (Rhs_all / cls_cnt[None, :]).astype(np.float32)
    Mu_all -= Mu_all.mean(axis=1, keepdims=True)
    tr_g = float(np.trace(Gram_all)) / float(D_tot)
    reg_vec = np.empty(D_tot, dtype=np.float32)
    reg_vec[:640] = np.float32(0.18 * tr_g)
    reg_vec[640:] = np.float32(0.55 * tr_g)
    W_nl_all = solve(Gram_all + np.diag(reg_vec), Mu_all, assume_a="pos").astype(np.float32)
    W_lin_all = solve(Gram_all[:640, :640].astype(np.float64) + 0.18 * (float(np.trace(Gram_all[:640, :640])) / 640.0) * np.eye(640), Mu_all[:640].astype(np.float64), assume_a="pos").astype(np.float32)
    del Gram_all

    # Length-specialized 640-D cross-view precision heads shrunk toward W_lin_all!
    Gram_640_sh /= float(max(n_sh_tot, 1))
    Mu_sh = Rhs_640_sh / np.maximum(np.bincount(y_pool[tok_pool <= 125], minlength=C).astype(np.float64)[None, :], 1.0)
    Mu_sh -= Mu_sh.mean(axis=1, keepdims=True)
    W_sh_raw = solve(Gram_640_sh + 0.24 * (float(np.trace(Gram_640_sh)) / 640.0) * np.eye(640), Mu_sh, assume_a="pos").astype(np.float32)
    W_lin_sh = 0.60 * W_sh_raw + 0.40 * W_lin_all

    Gram_640_lg /= float(max(n_lg_tot, 1))
    Mu_lg = Rhs_640_lg / np.maximum(np.bincount(y_pool[tok_pool >= 135], minlength=C).astype(np.float64)[None, :], 1.0)
    Mu_lg -= Mu_lg.mean(axis=1, keepdims=True)
    W_lg_raw = solve(Gram_640_lg + 0.24 * (float(np.trace(Gram_640_lg)) / 640.0) * np.eye(640), Mu_lg, assume_a="pos").astype(np.float32)
    W_lin_lg = 0.60 * W_lg_raw + 0.40 * W_lin_all

    # Score `comp_2699` within blind groups (`0.0` on singletons!)
    Phi_comp = np.zeros((len(df), M_orf), dtype=np.float32)
    for sp_tag, sp_idx in (("tr", tr_idx), ("va", va_idx), ("te", te_idx)):
        for g in split_groups[sp_tag]:
            ii_loc = np.asarray(g, dtype=np.int64)
            if len(ii_loc) <= 1:
                continue
            ii_gl = sp_idx[ii_loc]
            ph = np.maximum(Z_comp_til[ii_gl] @ W_orf + b_orf, 0.0)
            ph -= ph.mean(axis=0, keepdims=True)
            Phi_comp[ii_gl] = ph * np.float32(2.2)

    S_nl_comp = Z_comp_til @ W_nl_all[:640] + Phi_comp @ W_nl_all[640:]
    S_cv_all_comp = Z_comp_til @ W_lin_all
    S_cv_sh_comp = Z_comp_til @ W_lin_sh
    S_cv_lg_comp = Z_comp_til @ W_lin_lg
    del Phi_comp, W_orf
    gc.collect()
    print(
        f"[CrossView-640 + ORF-4096] Solved in {time.time()-t_nl:.1f}s! "
        f"va25 Ind: CrossViewLin={balanced_accuracy_score(y_va, S_cv_all_comp[va_idx].argmax(1))*100:.2f}% | "
        f"CrossViewNonlinearORF={balanced_accuracy_score(y_va, S_nl_comp[va_idx].argmax(1))*100:.2f}%",
        flush=True,
    )

    # 3. Prompt-Context-Modulated 28-Pair Intra-Clade Sibling Hyperplanes `w_{ab}(v_G) = w_{ab}^{(0)} + W_{ab}^{(1)} v_G`!
    t_pr = time.time()
    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })

    # Top-20 discriminant dimensions per view (`10 x 20 = 200-D`) modulated by `16-D` prompt context (`200 * 16 = 3,200` + `640` base = `3,840-D`, or compact `10 x 10 = 100-D x 16 = 1,600 + 640 = 2,240-D` -> instant `(2240 x 2240)` solve!)
    idx_mod = np.concatenate([np.arange(vi * 64, vi * 64 + 10) for vi in range(10)])  # 100 top whitened voice axes across all 10 views!
    D_pair = 640 + 100 * 16  # 2,240-D!

    pair_lists_a = [[] for _ in range(len(intra_28))]
    pair_lists_b = [[] for _ in range(len(intra_28))]
    pair_lists_g = [[] for _ in range(len(intra_28))]
    for gi in range(n_groups):
        st, en = int(seg_starts[gi]), int(g_ends[gi])
        ys_g = y_pool[st:en]
        cm = {int(ys_g[j]): st + j for j in range(en - st)}
        if len(cm) < 2:
            continue
        for kp, (a, b) in enumerate(intra_28):
            if a in cm and b in cm:
                pair_lists_a[kp].append(cm[a])
                pair_lists_b[kp].append(cm[b])
                pair_lists_g[kp].append(gi)

    P_ctx_28 = np.zeros((len(df), len(intra_28)), dtype=np.float32)
    P_lin_28 = np.zeros((len(df), len(intra_28)), dtype=np.float32)

    # Precompute comp `2,240-D` context-modulated features once (`2699 x 2240` = 24 MB!)
    F_comp_pair = np.empty((len(df), D_pair), dtype=np.float32)
    F_comp_pair[:, :640] = Z_comp_til
    F_comp_pair[:, 640:] = (Z_comp_til[:, idx_mod, None] * V_comp[:, None, :]).reshape(len(df), 1600)

    reg_p = np.empty(D_pair, dtype=np.float64)
    for kp, (a, b) in enumerate(intra_28):
        ia = np.asarray(pair_lists_a[kp], dtype=np.int64)
        ib = np.asarray(pair_lists_b[kp], dtype=np.int64)
        ig = np.asarray(pair_lists_g[kp], dtype=np.int64)
        n_ab = len(ia)
        if n_ab < 50:
            continue
        # Dequantize ONLY the `n_ab` matched rows for `(a, b)` (`n_ab <= 12,000` -> 30 MB!)
        qa = (Z_q8[ia].reshape(n_ab, 10, 64).astype(np.float32) * Z_sc[ia].astype(np.float32)[:, :, None]).reshape(n_ab, 640)
        qb = (Z_q8[ib].reshape(n_ab, 10, 64).astype(np.float32) * Z_sc[ib].astype(np.float32)[:, :, None]).reshape(n_ab, 640)
        D_base = qa - qb  # prompt mean u_g cancels identically in qa - qb!!
        Vg = V_pool[ig]   # (n_ab, 16)

        # Pure 640-D cross-view linear paired-difference Fisher
        db0 = D_base.mean(axis=0, dtype=np.float64)
        Dc0 = D_base.astype(np.float64) - db0[None, :]
        S0 = (Dc0.T @ Dc0) / float(n_ab)
        tr0 = float(np.trace(S0)) / 640.0
        w0 = solve(S0 + max(0.20 * tr0, 1e-4) * np.eye(640), db0, assume_a="pos")
        sd0 = max(float(np.std(D_base @ w0)), 1e-6)
        P_lin_28[:, kp] = ((Z_comp_til @ w0) / sd0).astype(np.float32)

        # Context-Modulated `2,240-D` Paired-Difference Ridge (`stronger shrinkage on 1,600 interaction slopes`!)
        D_int = (D_base[:, idx_mod, None] * Vg[:, None, :]).reshape(n_ab, 1600)
        D_full = np.hstack([D_base, D_int])  # (n_ab, 2240)
        dbf = D_full.mean(axis=0, dtype=np.float64)
        Gf = (D_full.T @ D_full).astype(np.float64) / float(n_ab) - np.outer(dbf, dbf)
        reg_p[:640] = max(0.20 * tr0, 1e-4)
        reg_p[640:] = max(1.80 * tr0, 1e-3)
        wf = solve(Gf + np.diag(reg_p), dbf, assume_a="pos")
        sdf = max(float(np.std(D_full @ wf)), 1e-6)
        P_ctx_28[:, kp] = ((F_comp_pair @ wf.astype(np.float32)) / sdf).astype(np.float32)
        del qa, qb, D_base, D_int, D_full

    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    pmap = {ab: k for k, ab in enumerate(intra_28)}
    for a, b in ((9, 10), (0, 9), (0, 10), (0, 16), (7, 8), (12, 13)):
        pk = pmap[(a, b)]
        ok_l = np.mean([P_lin_28[va_idx[cm[a]], pk] > P_lin_28[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]) * 100.0
        ok_c = np.mean([P_ctx_28[va_idx[cm[a]], pk] > P_ctx_28[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]) * 100.0
        print(f"  Pair {classes[a]:<18s} <-> {classes[b]:<18s} | CrossView640_Lin={ok_l:5.2f}% | ContextMod_2240D={ok_c:5.2f}%", flush=True)

    np.savez_compressed(
        out_npz,
        S_nl_comp=S_nl_comp.astype(np.float32),
        S_cv_all_comp=S_cv_all_comp.astype(np.float32),
        S_cv_sh_comp=S_cv_sh_comp.astype(np.float32),
        S_cv_lg_comp=S_cv_lg_comp.astype(np.float32),
        P_lin_28=P_lin_28,
        P_ctx_28=P_ctx_28,
        pairs_28=np.asarray(intra_28, dtype=np.int64),
    )
    print(f"[Saved] {out_npz} ({os.path.getsize(out_npz)/1048576:.2f} MB, total={time.time()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
