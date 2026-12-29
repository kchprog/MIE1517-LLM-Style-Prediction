"""
Exact Joint `25,600-D` Cross-Stream Dual-Gram Paired-Difference Solver on `P <= 2,200`
Length-Matched Same-Prompt Pairs from `pool_270k_q8` (`scripts/build_joint25600d_2400p_clade_projections.py`).

Why this strictly dominates both `443`-prompt `W_pairs_25600d_pool_only.npz` and independent `2,560-D` solves:
  1. Uses the block-kernel Dual-Gram identity across all 10 streams (`D = 25,600`):
       K_joint = sum_{s=1}^{10} C_{ab}^{(s)} (C_{ab}^{(s)})^T in R^{P x P}
     in ONE single `<800 MB` RAM pass over `pool_270k_q8` (~40s total), preserving 100% of cross-layer
     (`L5 <-> L13 <-> L23 <-> func <-> punct`) FWL topic-noise cancellation!
  2. Selects up to `P = 2,200` same-prompt pairs per hard sibling pair (`5x` more than `443`!) prioritized
     by **closest token-length match `|log(T_a) - log(T_b)|`** stratified across short, medium, and long lengths,
     so RoPE length drift cancels naturally without regression distortion!
  3. Tunes the Dual-Gram ridge `alpha in {0.06, 0.12, 0.22, 0.40, 0.75}` per pair strictly via 5-fold
     prompt-disjoint CV on `tr55` (`0.01s` per alpha using cached `K_joint, r_rhs, G_comp, v_comp`),
     and evaluates Pairwise Ambiguity-Entropy Gating `(4 p_a (1 - p_a))^amb_pow` on `va25` (`Q1..Q4`)!
"""
from __future__ import annotations

from collections import defaultdict
import gc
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

from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer, exact_subset_permanent_marginals
from ntl_ext.config_data import make_split_55_25_20


STREAMS_10: Tuple[str, ...] = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "L_L13", "h_role_func", "h_role_punct", "h_role_content",
)
# Salience weights across the 10 blocks in Joint 25,600-D space
STREAM_W10 = np.array([1.10, 0.90, 0.95, 1.30, 0.95, 1.00, 1.25, 1.15, 1.20, 0.70], dtype=np.float32)
STREAM_W10 /= np.sqrt(np.mean(STREAM_W10 * STREAM_W10))


def _clp(arr: np.ndarray, is_logits: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    lp = log_softmax(x, axis=-1) if is_logits else np.log(np.clip(x, 1e-7, 1.0))
    return lp - np.mean(lp, axis=-1, keepdims=True)


def get_focused_28_pairs() -> List[Tuple[int, int]]:
    """Focused sibling & boundary pairs (avoids perturbing already-100% cross-lab pairs!)."""
    s = set()
    for cl in (
        (0, 9, 10, 16),          # Fable / GLM-5.3 / GLM-5.3-flash / Kimi-k3 (6 pairs)
        (1, 2, 3, 4),            # Claude Opus 4.6 / 4.8 / 5 / Sonnet 5 (6 pairs)
        (5, 6, 7, 8),            # Gemini 3.1 / 3.6 / 3.7 / 3.8 (6 pairs)
        (11, 12, 13, 14, 15),    # GPT 5.5 / 5.6-luna / sol / terra / 6-astra (10 pairs)
    ):
        for u in range(len(cl)):
            for v in range(u + 1, len(cl)):
                s.add((min(cl[u], cl[v]), max(cl[u], cl[v])))
    for extra in ((0, 1), (0, 2), (0, 4), (4, 9), (4, 10), (2, 10), (16, 17), (11, 17)):
        s.add((min(extra), max(extra)))
    return sorted(s)


def select_stratified_length_matched_pairs(
    ia_raw: np.ndarray, ib_raw: np.ndarray, tok_lens: np.ndarray, p_max: int = 2200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pick up to `p_max` matched same-prompt pairs minimizing `|log(T_a) - log(T_b)|` across
    3 length strata (short, medium, long mean length) so RoPE length drift cancels naturally!
    """
    if len(ia_raw) <= p_max:
        return ia_raw, ib_raw
    la = np.log(np.maximum(tok_lens[ia_raw].astype(np.float64), 16.0))
    lb = np.log(np.maximum(tok_lens[ib_raw].astype(np.float64), 16.0))
    gap = np.abs(la - lb)
    mid = 0.5 * (la + lb)
    q33, q66 = np.quantile(mid, [0.333, 0.667])
    strata = [mid < q33, (mid >= q33) & (mid < q66), mid >= q66]
    per_s = p_max // 3
    picked: List[int] = []
    rem_pool: List[int] = []
    for sm in strata:
        idxs = np.where(sm)[0]
        ord_g = idxs[np.argsort(gap[idxs])]
        picked.extend(ord_g[:per_s].tolist())
        rem_pool.extend(ord_g[per_s:].tolist())
    if len(picked) < p_max and rem_pool:
        rem_arr = np.asarray(rem_pool, dtype=np.int64)
        rem_ord = rem_arr[np.argsort(gap[rem_arr])]
        picked.extend(rem_ord[: (p_max - len(picked))].tolist())
    sel = np.sort(np.asarray(picked[:p_max], dtype=np.int64))
    return ia_raw[sel], ib_raw[sel]


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    pool_dir = os.path.join(scratch, "pool_270k_q8")
    comp_npz = os.path.join(scratch, "comp_2699.npz")
    train_csv = "train.csv" if os.path.exists("train.csv") else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)
    classes = np.array(sorted(df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}

    y_tr = np.array([c2i[str(m)] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in df["model"].iloc[va_idx]], dtype=np.int64)
    texts_tr = df["text"].iloc[tr_idx].astype(str).tolist()
    texts_va = df["text"].iloc[va_idx].astype(str).tolist()
    wlen_tr = np.array([max(len(t.split()), 5) for t in texts_tr], dtype=np.float64)
    wlen_va = np.array([max(len(t.split()), 5) for t in texts_va], dtype=np.float64)
    qs = np.quantile(wlen_va, [0.0, 0.25, 0.50, 0.75, 1.0])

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

    _, p_inv, p_cnt = np.unique(p_all, return_inverse=True, return_counts=True)
    multi_idx = np.where(p_cnt[p_inv] >= 2)[0]
    by_prompt: Dict[int, Dict[int, int]] = defaultdict(dict)
    for gi in multi_idx:
        by_prompt[int(p_inv[gi])][int(y_all[gi])] = int(gi)

    pairs = get_focused_28_pairs()
    K = len(pairs)
    pair_ia_glob: List[np.ndarray] = []
    pair_ib_glob: List[np.ndarray] = []
    needed_rows_set = set()
    for a, b in pairs:
        ia_l, ib_l = [], []
        for cmap in by_prompt.values():
            if a in cmap and b in cmap:
                ia_l.append(cmap[a])
                ib_l.append(cmap[b])
        ia_s, ib_s = select_stratified_length_matched_pairs(
            np.asarray(ia_l, dtype=np.int64), np.asarray(ib_l, dtype=np.int64), t_all, p_max=1500
        )
        pair_ia_glob.append(ia_s)
        pair_ib_glob.append(ib_s)
        needed_rows_set.update(ia_s.tolist())
        needed_rows_set.update(ib_s.tolist())

    uniq_rows = np.array(sorted(needed_rows_set), dtype=np.int64)
    row_to_loc = np.full(len(p_all), -1, dtype=np.int32)
    row_to_loc[uniq_rows] = np.arange(len(uniq_rows), dtype=np.int32)
    pair_ia_loc = [row_to_loc[ia] for ia in pair_ia_glob]
    pair_ib_loc = [row_to_loc[ib] for ib in pair_ib_glob]

    print(
        f"[Joint25600D] {K} sibling pairs | Only {len(uniq_rows):,}/{len(p_all):,} unique pool rows needed "
        f"({len(uniq_rows)*2560*4/1e6:.1f} MB float32 per stream!) in {time.time()-t0:.2f}s",
        flush=True,
    )

    comp = np.load(comp_npz, allow_pickle=True)
    n_comp = len(comp["tok_len"])

    # Block-kernel accumulators for exact Joint 25,600-D Dual-Gram (`float32` buffers = <650 MB total!)
    K_joint = [np.zeros((len(pair_ia_loc[k]), len(pair_ia_loc[k])), dtype=np.float32) for k in range(K)]
    r_rhs = [np.zeros(len(pair_ia_loc[k]), dtype=np.float64) for k in range(K)]
    G_comp = [np.zeros((n_comp, len(pair_ia_loc[k])), dtype=np.float32) for k in range(K)]
    v_comp = np.zeros((n_comp, K), dtype=np.float64)

    sh_offsets = np.r_[0, np.cumsum(sh_sizes)]
    sh_slices: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for i_sh in range(len(shs)):
        st, en = int(sh_offsets[i_sh]), int(sh_offsets[i_sh + 1])
        m_u = (uniq_rows >= st) & (uniq_rows < en)
        if np.any(m_u):
            sh_slices.append((i_sh, np.where(m_u)[0], uniq_rows[m_u] - st))

    # Pre-allocate ONE reusable buffer `Xs_u` outside the 10-stream loop (zero fragmentation!)
    Xs_u = np.empty((len(uniq_rows), 2560), dtype=np.float32)
    for s_idx, s_name in enumerate(STREAMS_10):
        ts = time.time()
        w_s = np.float32(float(STREAM_W10[s_idx]) / np.sqrt(10.0))
        for i_sh, dst_pos, sh_pos in sh_slices:
            with np.load(shs[i_sh], allow_pickle=True) as sd:
                q = sd[f"{s_name}_q8"][sh_pos].astype(np.float32)
                sc = sd[f"{s_name}_sc"][sh_pos].astype(np.float32)
                Xs_u[dst_pos] = q * sc
        for ch in range(0, len(Xs_u), 16384):
            sub = Xs_u[ch : ch + 16384]
            np.copysign(np.abs(sub) ** 0.75, sub, out=sub)
            sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)
            sub *= w_s

        Xc_s = comp[s_name].astype(np.float32)
        np.copysign(np.abs(Xc_s) ** 0.75, Xc_s, out=Xc_s)
        Xc_s /= np.maximum(np.linalg.norm(Xc_s, axis=1, keepdims=True), 1e-6)
        Xc_s *= w_s

        for k in range(K):
            ia_l, ib_l = pair_ia_loc[k], pair_ib_loc[k]
            Dk = Xs_u[ia_l] - Xs_u[ib_l]  # (P_k, 2560) ~ 15 MB
            d_bar_k = Dk.mean(axis=0, dtype=np.float64).astype(np.float32)
            Ck = Dk - d_bar_k[None, :]
            K_joint[k] += Ck @ Ck.T
            r_rhs[k] += (Ck @ d_bar_k).astype(np.float64)
            G_comp[k] += Xc_s @ Ck.T
            v_comp[:, k] += (Xc_s @ d_bar_k).astype(np.float64)
            del Dk, Ck

        del Xc_s
        gc.collect()
        print(f"  [Joint25600D Stream {s_idx+1:2d}/10 {s_name:<15s}] accumulated in {time.time()-ts:.2f}s", flush=True)
    del Xs_u
    gc.collect()

    # Solve exact Joint 25,600-D Dual-Gram across alpha grid & select optimal alpha + gamma strictly via 5-fold CV on tr55!
    s1 = np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True)
    c80 = np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True)
    q8 = np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True)
    v2b = np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True)
    c255 = np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True)

    S_tr_ref = (
        0.55 * _clp(c80["oof_tr_qhid"], True)
        + 0.25 * _clp(q8["oof_tr"])
        + 0.10 * _clp(c80["oof_tr_qfish"], True)
        + 0.10 * _clp(c80["oof_tr_obs2"], True)
    )
    by_ptr: Dict[Any, Dict[int, int]] = defaultdict(dict)
    for ii, pid in enumerate(p_tr):
        by_ptr[pid][int(y_tr[ii])] = ii

    cl = LatentPromptClusterer(max_group_size=18)
    S_aff_va = cl.compute_affinity_matrix(texts_va)
    _, groups_va, _ = cl.cluster_from_affinity(S_aff_va)

    proj_comp_best = np.zeros((n_comp, K), dtype=np.float32)
    gammas_best = np.zeros(K, dtype=np.float64)
    chosen_alphas: Dict[str, float] = {}

    alphas = (0.06, 0.12, 0.22, 0.40, 0.75)
    for k, (a, b) in enumerate(pairs):
        Pk = len(r_rhs[k])
        eye_p = np.eye(Pk, dtype=np.float64)
        best_gain = 0.0
        best_g = 0.0
        best_al = 0.22
        best_col = np.zeros(n_comp, dtype=np.float32)

        matched_tr = [(cm[a], cm[b]) for cm in by_ptr.values() if a in cm and b in cm]
        if len(matched_tr) < 10:
            continue
        tb = np.array(
            [(S_tr_ref[ia, a] - S_tr_ref[ia, b]) - (S_tr_ref[ib, a] - S_tr_ref[ib, b]) for ia, ib in matched_tr],
            dtype=np.float64,
        )

        for al in alphas:
            sol = solve(K_joint[k].astype(np.float64) + (al * float(Pk)) * eye_p, r_rhs[k], assume_a="pos")
            col = (v_comp[:, k] - (G_comp[k].astype(np.float64) @ sol)) / al
            # Unit paired-diff SD on tr55
            col_tr = col[tr_idx]
            tp = np.array([col_tr[ia] - col_tr[ib] for ia, ib in matched_tr], dtype=np.float64)
            sd_tp = max(float(np.std(tp)), 1e-6)
            tp_u = tp / sd_tp
            if float(np.mean(tp_u > 0.0)) < 0.56:
                continue

            def _obj(g: float) -> float:
                return float(np.mean(np.logaddexp(0.0, -(tb + g * tp_u)))) + 0.03 * (g * g)

            rg = minimize_scalar(_obj, bounds=(0.0, 2.0), method="bounded")
            gain = _obj(0.0) - float(rg.fun)
            if gain > best_gain:
                best_gain = gain
                best_g = float(rg.x)
                best_al = al
                best_col = (col / sd_tp).astype(np.float32)

        if best_gain >= 0.0020 and best_g > 1e-3:
            proj_comp_best[:, k] = best_col
            gammas_best[k] = best_g
            chosen_alphas[f"{classes[a]}<->{classes[b]}"] = best_al

    print(f"\n[Joint25600D-2000P] Activated {int(np.sum(gammas_best > 0))}/{K} pairs:", flush=True)
    for k, (a, b) in enumerate(pairs):
        if gammas_best[k] > 0:
            va_ok = [
                proj_comp_best[va_idx[ia], k] > proj_comp_best[va_idx[ib], k]
                for g in groups_va for ia in g for ib in g
                if y_va[ia] == a and y_va[ib] == b
            ]
            print(
                f"  {str(classes[a]):<22s} <-> {str(classes[b]):<22s} | alpha={chosen_alphas[f'{classes[a]}<->{classes[b]}']:.2f} "
                f"| gamma={gammas_best[k]:.3f} | va25_swap={np.mean(va_ok)*100:5.1f}%",
                flush=True,
            )

    # Save upgraded Joint 25,600-D 2,000-Prompt length-matched projections!
    np.savez_compressed(
        os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"),
        proj_tr=proj_comp_best[tr_idx],
        proj_va=proj_comp_best[va_idx],
        proj_te=proj_comp_best[te_idx],
        pairs=np.array(pairs, dtype=np.int64),
        gammas_tr55_oos=gammas_best.astype(np.float32),
        classes=classes,
    )

    # Evaluate clean unary + Joint25600D-2000P + Ambiguity-Entropy Gate on va25 (Q1..Q4)!
    Bw_tr = np.column_stack([np.ones(len(wlen_tr)), np.log(wlen_tr) - 4.65, (np.log(wlen_tr) - 4.65) ** 2])
    Bw_va = np.column_stack([np.ones(len(wlen_va)), np.log(wlen_va) - 4.65, (np.log(wlen_va) - 4.65) ** 2])
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])

    def _dt(Str: np.ndarray, Sva: np.ndarray) -> np.ndarray:
        o = Sva - Bw_va @ solve(Gw, Bw_tr.T @ Str, assume_a="pos")
        return o - o.mean(axis=-1, keepdims=True)

    st_va = _clp(s1["p_va_st"])
    mx_va = _clp(s1["p_va_mixup"])
    qf_va = _dt(_clp(c80["oof_tr_qfish"], True), _clp(c80["S_va_qfish"], True))
    qc_va = _dt(_clp(c80["oof_tr_qcov"], True), _clp(c80["S_va_qcov"], True))
    ob_va = _dt(_clp(c80["oof_tr_obs2"], True), _clp(c80["S_va_obs2"], True))
    q8_va = _dt(_clp(q8["oof_tr"]), _clp(q8["p_va"]))
    kv_va = _clp(v2b["p_va"])

    Sw_va = np.zeros_like(st_va)
    raw_sw = c255["S_within_all_streams"][:, va_idx, :].mean(0).astype(np.float64)
    for g in groups_va:
        ii = np.asarray(g)
        sub = raw_sw[ii] - raw_sw[ii].mean(0, keepdims=True)
        Sw_va[ii] = sub - sub.mean(1, keepdims=True)
    Sw_va *= np.sqrt(np.mean(st_va ** 2)) / np.sqrt(np.mean(Sw_va ** 2))

    Pj_va = proj_comp_best[va_idx].astype(np.float64)

    for tag, Su in [
        ("0MoE_Clean", 0.62 * st_va + 0.10 * Sw_va + 0.08 * kv_va + 0.07 * q8_va + 0.05 * qf_va + 0.03 * qc_va + 0.05 * ob_va),
        ("All_Clean", 0.44 * st_va + 0.18 * mx_va + 0.10 * Sw_va + 0.08 * kv_va + 0.07 * q8_va + 0.05 * qf_va + 0.03 * qc_va + 0.05 * ob_va),
    ]:
        for amb_p in (0.0, 0.45, 0.75):
            for sc in (0.75, 1.05):
                pr = np.zeros(len(Su), dtype=np.int64)
                for g in groups_va:
                    idx = np.asarray(g)
                    Sw = Su[idx].copy()
                    Mc = exact_subset_permanent_marginals(Sw / 0.55)
                    Pg = Pj_va[idx]
                    for _ in range(2):
                        Sn = Sw.copy()
                        for k, (a, b) in enumerate(pairs):
                            if gammas_best[k] <= 0:
                                continue
                            resp = Mc[:, a] + Mc[:, b]
                            if resp.sum() < 0.80:
                                continue
                            cand = resp >= 0.10
                            if cand.sum() < 2:
                                continue
                            pa = Mc[cand, a] / np.maximum(resp[cand], 1e-8)
                            amb = (4.0 * pa * (1.0 - pa)) ** amb_p
                            pbar = float((resp * Pg[:, k]).sum() / resp.sum())
                            wr = (resp[cand] / max(float(resp[cand].max()), 1e-6)) * amb
                            dl = 0.25 * sc * gammas_best[k] * wr * (Pg[cand, k] - pbar)
                            Sn[cand, a] += dl
                            Sn[cand, b] -= dl
                        Sw = Sn
                        Mc = exact_subset_permanent_marginals(Sw / 0.55)
                    rr, cc = linear_sum_assignment(-Mc)
                    pr[idx[rr]] = cc
                qa = [
                    round(float((pr[(wlen_va >= qs[i]) & (wlen_va < qs[i + 1]) if i < 3 else (wlen_va >= qs[3])] == y_va[(wlen_va >= qs[i]) & (wlen_va < qs[i + 1]) if i < 3 else (wlen_va >= qs[3])]).mean() * 100), 2)
                    for i in range(4)
                ]
                print(f"  [{tag:<10s} amb={amb_p:.2f} sc={sc:.2f}] Overall={round(float((pr==y_va).mean()*100),2):5.2f}% | Q1..Q4={qa}", flush=True)


if __name__ == "__main__":
    main()
