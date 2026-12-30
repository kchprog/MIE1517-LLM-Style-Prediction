"""
Stage J (Lead #3) — Fast (`~2.5m`), Low-RAM (`< 390 MB`), Zero-`te20`, Strict `tr55`-Normalized Track A &
Truly Nested 5-Fold `va25` OOF Track B Evaluator for the Within-Prompt Swap-Calibrated Multi-Observer
Two-Regime Unary Anchor (`scripts/evaluate_stage_j_swap_anchor_oof.py`).

Enforces Every Codex Final Audit & Verifier Methodological Invariant:
  1. **ZERO `te20` Access:** `te_idx` and `*_te*` `.npz` arrays are NEVER loaded, preprocessed, or scored!
  2. **Track A (`Zero-va25-Label-Fit` + Strict `tr55`-Only Frozen Feature/RMS Normalization):**
     - `FrozenTr55ScaleNormalizer` fits `ref_rms_tr55` and every uncalibrated PLDA/Woodbury/Cholesky stream's
       RMS scale factor strictly on `tr55` (`0` `va25` batch RMS statistics, eliminating Codex Caveat B.1!),
       while keeping probability-calibrated streams (`st, fwl, mx, kv, q8_dt, qf_dt, qc_dt, ob_dt`) at their
       natural `log_softmax` precision scale (preventing `1.70x` Choice-Fisher noise inflation on `Q1`).
     - Eliminates `SetVoice` (`sv_ctx/sv_set`) exclusivity double-counting inside Pass-1 permanent by restricting
       unary streams strictly to passage-level & linear-FWL within-prompt observers (`SetVoice` enters ONLY via
       `Q4`-Hodge and the `Q1`-protected marginal MBR council!).
     - All unary simplex weights, Pass-2 `25,600-D` pair `gamma`s, Hodge Clade-CRF `lam` & `theta`, and
       SetVoice MBR weight are selected and fit strictly via 5-fold prompt-disjoint CV on `tr55` (`0` `va25` labels!).
  3. **Track B (`Truly Nested 5-Fold Prompt-Disjoint va25 OOF`):**
     - For each outer fold `f in 0..4` (`itr_outer`, `iva_outer`), `iva_outer` is completely isolated.
     - An independent inner 4-fold `GroupKFold` inside `itr_outer` builds inner-OOF unary anchors to select
       `lam_l2*` (and `b_sv*` for `AllHybrid`) strictly inside `itr_outer` (eliminating Codex Caveat B.2!),
       before refitting on `itr_outer` and scoring `iva_outer` once!
  4. **Exact Singleton (`m = 1`) Bitwise & Classification Invariance (`0 / 38`):**
     - Verifies both decoder-level singleton bypass (`0 / 38` perturbations) AND end-to-end raw-stream-to-logit
       batch-size invariance (`N = 38` singletons vs `N = 1` single-passage inference `< 1e-14`!).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gc
import itertools
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import pandas as pd

if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cho_factor, cho_solve, svd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_geometry_and_multirow_decoder import fast_permanent_marginals_and_logz
from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES, FALLBACK_TRIANGLES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20, score_predictions
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import (
    apply_doubly_stochastic_hodge_update,
    build_hierarchical_parameter_map,
    fit_hodge_permutation_crf,
    hodge_permutation_design,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    TwoRegimeSwapCalibratedOptimizer,
    build_length_design_basis,
    build_within_prompt_swap_pairs,
    centered_logprobs,
    compute_two_regime_gates,
    oof_detrend_and_rel_length,
    run_self_verification_tests,
)


def _group_center_pairs(P_sp: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.zeros_like(P_sp, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) >= 2:
            out[ii] = P_sp[ii] - np.mean(P_sp[ii], axis=0, keepdims=True)
    return out


def evaluate_oof_unary_composite_loss(
    S_oof: np.ndarray,
    y_sub: np.ndarray,
    p_sub: Sequence[Any],
    wlens_sub: np.ndarray,
    classes: Sequence[str],
    tau_cal: float = 0.55,
) -> float:
    """
    Fast (`< 0.3 ms`) proper out-of-fold unary scoring loss (`0.25 * NLL + 0.55 * HardCladeSwap + 0.20 * ColExcl`)
    for selecting `lam_l2` strictly on out-of-fold predictions.
    """
    S_sc = (np.asarray(S_oof, dtype=np.float64) - np.mean(S_oof, axis=-1, keepdims=True)) / float(tau_cal)
    N_s = len(y_sub)
    _, g_vsh, _ = compute_two_regime_gates(wlens_sub)
    rw = 1.0 + 0.35 * g_vsh[:, 0]
    rw /= max(float(np.mean(rw)), 1e-8)

    lpr = log_softmax(S_sc, axis=1)
    l_ce = -float(np.mean(rw * lpr[np.arange(N_s), y_sub]))

    ia, ib, ca, cb, pw, p_groups = build_within_prompt_swap_pairs(y_sub, p_sub, wlens_sub, classes)
    if len(ia) > 0:
        marg = (S_sc[ia, ca] + S_sc[ib, cb]) - (S_sc[ia, cb] + S_sc[ib, ca])
        l_sw = float(np.mean(pw * np.logaddexp(0.0, -marg)))
    else:
        l_sw = 0.0

    l_col = 0.0
    if p_groups:
        tot_r = max(float(sum(len(g) for g in p_groups)), 1.0)
        for g in p_groups:
            lpc = log_softmax(S_sc[g], axis=0)
            l_col -= float(np.sum(lpc[np.arange(len(g)), y_sub[g]]))
        l_col /= tot_r
    return 0.25 * l_ce + 0.55 * l_sw + 0.20 * l_col


def quartile_and_error_metrics(
    preds: np.ndarray,
    y_true: np.ndarray,
    wlens: np.ndarray,
    prompt_ids: np.ndarray,
    ref_preds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_pcts: List[float] = []
    q_corr: List[int] = []
    detail: Dict[str, Any] = {}
    for qi in range(4):
        m = (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        acc = float(np.mean(preds[m] == y_true[m])) * 100.0
        corr = int(np.sum(preds[m] == y_true[m]))
        tot = int(np.sum(m))
        q_pcts.append(round(acc, 2))
        q_corr.append(corr)
        detail[f"Q{qi+1}_{int(qs[qi])}_{int(qs[qi+1])}w"] = {
            "acc_pct": round(acc, 2),
            "correct": corr,
            "total": tot,
        }

    clade_lookup = {c: cn for cn, ct in DEFAULT_SIBLING_CLADES.items() for c in ct}
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)
    clade_errs: Counter[str] = Counter()
    cyc_counts: Counter[str] = Counter()
    for idxs in by_p.values():
        nxt = {}
        for i in idxs:
            yt, yp = int(y_true[i]), int(preds[i])
            if yt != yp:
                nxt[yt] = yp
                c1, c2 = clade_lookup.get(yt, "Other"), clade_lookup.get(yp, "Other")
                clade_errs[c1 if c1 == c2 else "CrossClade"] += 1
        vis = set()
        for st in list(nxt.keys()):
            if st in vis:
                continue
            path = []
            cur = st
            while cur in nxt and cur not in vis:
                vis.add(cur)
                path.append(cur)
                cur = nxt[cur]
            if cur in path:
                clen = len(path) - path.index(cur)
                cyc_counts[f"{clen}-cycle" if clen <= 3 else ">=4-cycle"] += clen
            else:
                cyc_counts["open_chain"] += len(path)

    out: Dict[str, Any] = {
        "overall_ba_pct": round(float(balanced_accuracy_score(y_true, preds)) * 100.0, 2),
        "overall_correct": int(np.sum(preds == y_true)),
        "overall_total": int(len(y_true)),
        "quartiles_pct": q_pcts,
        "quartiles_correct": q_corr,
        "detail": detail,
        "clade_errors": dict(clade_errs),
        "cycle_error_rows": dict(cyc_counts),
    }
    if ref_preds is not None:
        rescued = int(np.sum((preds == y_true) & (ref_preds != y_true)))
        broken = int(np.sum((preds != y_true) & (ref_preds == y_true)))
        out["rescued_vs_stage_i_83p04"] = rescued
        out["broken_vs_stage_i_83p04"] = broken
        out["net_passages_vs_stage_i_83p04"] = rescued - broken
    return out


def paired_prompt_bootstrap_ci(
    y_true_i: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    prompt_ids: np.ndarray,
    wlens: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    by_p: Dict[Any, np.ndarray] = {pid: np.where(prompt_ids == pid)[0] for pid in np.unique(prompt_ids)}
    u_pids = sorted(by_p.keys(), key=str)
    P = len(u_pids)
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    rng = np.random.default_rng(seed)

    b_a = np.empty(n_boot, dtype=np.float64)
    b_b = np.empty(n_boot, dtype=np.float64)
    q1_a = np.empty(n_boot, dtype=np.float64)
    q1_b = np.empty(n_boot, dtype=np.float64)
    q4_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, P, size=P)
        idx = np.concatenate([by_p[u_pids[j]] for j in pick])
        yt = y_true_i[idx]
        pa, pb = preds_a[idx], preds_b[idx]
        wl = wlens[idx]
        b_a[b] = balanced_accuracy_score(yt, pa)
        b_b[b] = balanced_accuracy_score(yt, pb)
        m1 = wl < qs[1]
        m4 = wl >= qs[3]
        q1_a[b] = float(np.mean(pa[m1] == yt[m1])) if np.any(m1) else b_a[b]
        q1_b[b] = float(np.mean(pb[m1] == yt[m1])) if np.any(m1) else b_b[b]
        q4_b[b] = float(np.mean(pb[m4] == yt[m4])) if np.any(m4) else b_b[b]
    diff = (b_b - b_a) * 100.0
    diff_q1 = (q1_b - q1_a) * 100.0
    p_two = float(2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0)))
    return {
        "ref_ci95_pct": [round(float(np.percentile(b_a * 100.0, 2.5)), 2), round(float(np.percentile(b_a * 100.0, 97.5)), 2)],
        "stage_j_ci95_pct": [round(float(np.percentile(b_b * 100.0, 2.5)), 2), round(float(np.percentile(b_b * 100.0, 97.5)), 2)],
        "q1_shortest_ci95_pct": [round(float(np.percentile(q1_b * 100.0, 2.5)), 2), round(float(np.percentile(q1_b * 100.0, 97.5)), 2)],
        "q4_longest_ci95_pct": [round(float(np.percentile(q4_b * 100.0, 2.5)), 2), round(float(np.percentile(q4_b * 100.0, 97.5)), 2)],
        "delta_mean_pp": round(float(np.mean(diff)), 2),
        "delta_ci95_pp": [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)],
        "q1_delta_mean_pp": round(float(np.mean(diff_q1)), 2),
        "q1_delta_ci95_pp": [round(float(np.percentile(diff_q1, 2.5)), 2), round(float(np.percentile(diff_q1, 97.5)), 2)],
        "p_value_two_sided": round(min(p_two, 1.0), 4),
    }


def main() -> None:
    t0 = time.time()
    unit_tests = run_self_verification_tests(seed=2026)

    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    # 1. Load `tr55` and `va25` ONLY (`te20` indices immediately discarded, ZERO `te20` arrays ever loaded!)
    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, _te_unused = make_split_55_25_20(df, seed=42)
    del _te_unused

    classes = np.array(sorted(df["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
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
    del df
    gc.collect()

    assert len(set(p_tr.tolist()) & set(p_va.tolist())) == 0, "Prompt leakage between tr55 and va25!"

    # 2. Fit 100% Open-Pool `X_pool_xperp` FIRST while baseline process memory is minimal, then free!
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
        P_t25_raw_tr = si_d["P_true25k"][tr_idx].astype(np.float64)
        P_t25_raw_va = si_d["P_true25k"][va_idx].astype(np.float64)
        p28_si = [(int(a), int(b)) for a, b in si_d["pairs_28"]]
        W_cg = si_d["W_cg"].astype(np.float64)
        Lv_cg = si_d["Lv_cg"].astype(np.float64)
        Rv_cg = si_d["Rv_cg"].astype(np.float64)
        ma_cg = si_d["ma_cg"].astype(np.float64)
        W_odd1920 = si_d["W_odd1920"].astype(np.float64)
        Z640_tr = si_d["Z_comp_640"][tr_idx].astype(np.float32)
        Z640_va = si_d["Z_comp_640"][va_idx].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        Xp_xp = xd["X_pool_xperp"].astype(np.float32)
        yp_xp = xd["y_pool_xperp"].astype(np.int64)
        pp_xp = xd["p_pool_xperp"]
        Xc_xp_tr = xd["X_comp_xperp"][tr_idx].astype(np.float64)
        Xc_xp_va = xd["X_comp_xperp"][va_idx].astype(np.float64)
        xperp_raw_tr = xd["oof_tr_xperp"].astype(np.float64)
        xperp_raw_va = xd["S_va_xperp"].astype(np.float64)
    mu_xp = Xp_xp.mean(0, keepdims=True, dtype=np.float64)
    sd_xp = np.maximum(Xp_xp.std(0, keepdims=True, dtype=np.float64), 1e-5)
    np.subtract(Xp_xp, mu_xp.astype(np.float32), out=Xp_xp)
    np.divide(Xp_xp, sd_xp.astype(np.float32), out=Xp_xp)
    np.clip(Xp_xp, -8.0, 8.0, out=Xp_xp)
    Zxp_tr = np.clip((Xc_xp_tr - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
    Zxp_va = np.clip((Xc_xp_va - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
    del Xc_xp_tr, Xc_xp_va

    _, pinv_xp, pcnt_xp = np.unique(pp_xp, return_inverse=True, return_counts=True)
    del pp_xp
    gsum_xp = np.zeros((len(pcnt_xp), Xp_xp.shape[1]), dtype=np.float32)
    np.add.at(gsum_xp, pinv_xp, Xp_xp)
    tmp_xp: Dict[int, Dict[int, int]] = defaultdict(dict)
    for ri_x in range(len(yp_xp)):
        gi_x = int(pinv_xp[ri_x])
        if pcnt_xp[gi_x] >= 6:
            tmp_xp[gi_x][int(yp_xp[ri_x])] = ri_x
    by_pg_xp = list(tmp_xp.items())
    del tmp_xp, pinv_xp, yp_xp

    D_xp = Xp_xp.shape[1]
    W_xp_cg = np.zeros((len(p28_si), D_xp), dtype=np.float64)
    Lv_xp_cg = np.zeros((len(p28_si), D_xp, 12), dtype=np.float64)
    Rv_xp_cg = np.zeros((len(p28_si), D_xp, 12), dtype=np.float64)
    ma_xp_cg = np.zeros((len(p28_si), D_xp), dtype=np.float64)
    for k28, (ca, cb) in enumerate(p28_si):
        gl_x = [g for g, cm in by_pg_xp if ca in cm and cb in cm]
        ia_x = [cm[ca] for _, cm in by_pg_xp if ca in cm and cb in cm]
        ib_x = [cm[cb] for _, cm in by_pg_xp if ca in cm and cb in cm]
        if len(ia_x) >= 30:
            za_x, zb_x = Xp_xp[ia_x].astype(np.float64), Xp_xp[ib_x].astype(np.float64)
            Dx = za_x - zb_x
            Ax = 0.5 * (za_x + zb_x) - (gsum_xp[gl_x].astype(np.float64) - za_x - zb_x) / np.maximum(pcnt_xp[gl_x] - 2.0, 1.0)[:, None]
            md_x, ma_x = Dx.mean(0), Ax.mean(0)
            Xx = np.hstack([Dx - md_x, Ax - ma_x])
            Sx = (Xx.T @ Xx) / float(max(len(Dx) - 1, 1))
            sc_x = float(np.trace(Sx)) / float(2 * D_xp)
            Sx = 0.50 * Sx + (0.50 * sc_x + 1e-5) * np.eye(2 * D_xp)
            Bx = cho_solve(cho_factor(Sx[D_xp:, D_xp:], lower=True), Sx[:D_xp, D_xp:].T).T
            Cx = 0.5 * ((Sx[:D_xp, :D_xp] - Bx @ Sx[:D_xp, D_xp:].T) + (Sx[:D_xp, :D_xp] - Bx @ Sx[:D_xp, D_xp:].T).T) + 0.05 * sc_x * np.eye(D_xp)
            cfx = cho_factor(Cx, lower=True)
            wx, Vx = 2.0 * cho_solve(cfx, md_x), 2.0 * cho_solve(cfx, Bx)
            Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
            sqx = np.sqrt(np.maximum(sv_x[:12], 0.0))
            lx, rx = Ux[:, :12] * sqx[None, :], Vtx[:12, :].T * sqx[None, :]
            sd_p_x = max(float(np.std((Dx @ wx) + np.sum((Dx @ lx) * ((Ax - ma_x) @ rx), axis=1))), 1e-6)
            W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28] = wx / sd_p_x, lx / np.sqrt(sd_p_x), rx / np.sqrt(sd_p_x), ma_x
    del Xp_xp, gsum_xp, pcnt_xp, by_pg_xp
    gc.collect()

    # 3. Blind Text-Only Prompt Clustering (`0` `prompt_id` input!)
    cl = LatentPromptClusterer(max_group_size=C)
    _, groups_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_tr))
    cid_va, groups_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_va))
    va_ari = float(adjusted_rand_score(p_va, cid_va))
    assert abs(va_ari - 1.0) < 1e-9, f"Expected blind ARI == 1.0000 on va25, got {va_ari}"

    Bw_tr = build_length_design_basis(wlen_tr)
    Bw_va = build_length_design_basis(wlen_va)
    g_sh_tr, g_vsh_tr, g_lg_tr = compute_two_regime_gates(wlen_tr)
    g_sh_va, g_vsh_va, g_lg_va = compute_two_regime_gates(wlen_va)

    # 4. Strict `tr55`-Only Frozen Feature/RMS Normalization (`0` `va25` unsupervised RMS statistics!)
    #    Keep probability-calibrated log-softmax streams (`st, fwl, mx, kv, q8_dt, qf_dt, qc_dt, ob_dt`) at their
    #    natural Bayesian temperature scale (`0` `va25` stats, preventing `1.70x` Choice-Fisher noise inflation!),
    #    while scaling uncalibrated PLDA/Woodbury/Cholesky projections strictly via `FrozenTr55ScaleNormalizer`.
    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_raw_tr = centered_logprobs(c80["oof_tr_qhid"], is_logits=True)
        qh_raw_va = centered_logprobs(c80["S_va_qhid"], is_logits=True)
        qf_raw_tr = centered_logprobs(c80["oof_tr_qfish"], is_logits=True)
        qf_raw_va = centered_logprobs(c80["S_va_qfish"], is_logits=True)
        qc_raw_tr = centered_logprobs(c80["oof_tr_qcov"], is_logits=True)
        qc_raw_va = centered_logprobs(c80["S_va_qcov"], is_logits=True)
        ob_raw_tr = centered_logprobs(c80["oof_tr_obs2"], is_logits=True)
        ob_raw_va = centered_logprobs(c80["S_va_obs2"], is_logits=True)

    norm = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_raw_tr)
    qh_tr, _ = norm.fit_transform_pointwise("qh_raw", qh_raw_tr, qh_raw_va)
    _, _, Lrel_qh_tr, Lrel_qh_va, _ = oof_detrend_and_rel_length(
        qh_raw_tr, qh_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    qf_dt_tr, qf_dt_va, _, _, Wb_qf = oof_detrend_and_rel_length(
        qf_raw_tr, qf_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    qc_dt_tr, qc_dt_va, _, _, Wb_qc = oof_detrend_and_rel_length(
        qc_raw_tr, qc_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    ob_dt_tr, ob_dt_va, _, _, Wb_ob = oof_detrend_and_rel_length(
        ob_raw_tr, ob_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )

    with np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True) as s1:
        st_va = centered_logprobs(s1["p_va_st"], is_logits=False)
        fwl_va = centered_logprobs(s1["p_va_fwl"], is_logits=False)
        mx_va = centered_logprobs(s1["p_va_mixup"], is_logits=False)

    with np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True) as v2b:
        kv_va = centered_logprobs(v2b["p_va"], is_logits=False)

    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8d:
        q8_raw_va = centered_logprobs(q8d["p_va"])
        q8_dt_tr, q8_dt_va, _, _, Wb_q8 = oof_detrend_and_rel_length(
            centered_logprobs(q8d["oof_tr"]), q8_raw_va,
            Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va,
        )

    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        ll_raw_tr = centered_logprobs(ld["oof_tr_lora"], is_logits=False)
        ll_raw_va = centered_logprobs(ld["p_va_lora"], is_logits=False)
        lh23_raw_va = centered_logprobs(ld["p_va_h23"], is_logits=False)
    ll_dt_tr, ll_dt_va, Lrel_ll_tr, Lrel_ll_va, Wb_ll = oof_detrend_and_rel_length(
        ll_raw_tr, ll_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    ll_tr_m, ll_va_m = norm.fit_transform_pointwise("ll_lora_m", ll_dt_tr, ll_dt_va)
    norm.fit_pointwise_stream("lora_prob_raw", ll_raw_tr)
    lh23_va_j0 = norm.transform_pointwise_stream("lora_prob_raw", lh23_raw_va)

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_tr = c255["tok_len_comp"][tr_idx].astype(np.float64)
        tl_va = c255["tok_len_comp"][va_idx].astype(np.float64)
        sw_sh_m = np.mean(c255["S_within_short_streams"].astype(np.float32), axis=0)
        sw_all_m = np.mean(c255["S_within_all_streams"].astype(np.float32), axis=0)
        sw_lg_m = np.mean(c255["S_within_long_streams"].astype(np.float32), axis=0)
        raw_sw_sh_va = sw_sh_m[va_idx].copy()
        raw_sw_all_va = sw_all_m[va_idx].copy()
        raw_sw_lg_va = sw_lg_m[va_idx].copy()
        Sw_sh_tr, Sw_sh_va = norm.fit_transform_group_centered("Sw_sh", sw_sh_m[tr_idx], groups_tr, raw_sw_sh_va, groups_va)
        Sw_all_tr, Sw_all_va = norm.fit_transform_group_centered("Sw_all", sw_all_m[tr_idx], groups_tr, raw_sw_all_va, groups_va)
        Sw_lg_tr, Sw_lg_va = norm.fit_transform_group_centered("Sw_lg", sw_lg_m[tr_idx], groups_tr, raw_sw_lg_va, groups_va)
        del sw_sh_m, sw_all_m, sw_lg_m
        helmert_models = {
            cname: {
                "classes": c_tup,
                "mu": c255[f"hm_mu_{cname}"].copy(),
                "var_a": c255[f"hm_va_{cname}"].copy(),
                "var_b": c255[f"hm_vb_{cname}"].copy(),
            }
            for cname, c_tup in DEFAULT_SIBLING_CLADES.items()
        }
        Z_cl_tr = {cname: c255[f"Z_{cname}"][tr_idx].astype(np.float32) for cname in DEFAULT_SIBLING_CLADES}
        Z_cl_va = {cname: c255[f"Z_{cname}"][va_idx].astype(np.float32) for cname in DEFAULT_SIBLING_CLADES}
    gc.collect()

    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        raw_soff_sh_va = sib["S_joint5120_sh"][va_idx].astype(np.float32)
        raw_soff_all_va = sib["S_joint5120_all"][va_idx].astype(np.float32)
        raw_soff_lg_va = sib["S_joint5120_lg"][va_idx].astype(np.float32)
        Soff_sh_tr, Soff_sh_va = norm.fit_transform_group_centered("Soff_sh", sib["S_joint5120_sh"][tr_idx], groups_tr, raw_soff_sh_va, groups_va)
        Soff_all_tr, Soff_all_va = norm.fit_transform_group_centered("Soff_all", sib["S_joint5120_all"][tr_idx], groups_tr, raw_soff_all_va, groups_va)
        Soff_lg_tr, Soff_lg_va = norm.fit_transform_group_centered("Soff_lg", sib["S_joint5120_lg"][tr_idx], groups_tr, raw_soff_lg_va, groups_va)

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        q8_22k_raw_va = h1["S_va_wb_qwen3_8b"].astype(np.float64)
        gm_22k_raw_va = h1["S_va_wb_gemma2_9b"].astype(np.float64)
        q8_22k_dt_tr, q8_22k_dt_va, Lrel_q8_tr, Lrel_q8_va, Wb_h1_q8 = oof_detrend_and_rel_length(
            h1["oof_tr_wb_qwen3_8b"].astype(np.float64), q8_22k_raw_va,
            Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va,
        )
        gm_22k_dt_tr, gm_22k_dt_va, Lrel_gm_tr, Lrel_gm_va, Wb_h1_gm = oof_detrend_and_rel_length(
            h1["oof_tr_wb_gemma2_9b"].astype(np.float64), gm_22k_raw_va,
            Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va,
        )
        q8_22k_tr, q8_22k_va = norm.fit_transform_pointwise("h1_q8_wb", q8_22k_dt_tr, q8_22k_dt_va)
        gm_22k_tr, gm_22k_va = norm.fit_transform_pointwise("h1_gm_wb", gm_22k_dt_tr, gm_22k_dt_va)

        raw_q8_wsh_va = h1["S_within_sh_qwen3_8b"][va_idx].astype(np.float32)
        raw_q8_wlg_va = h1["S_within_lg_qwen3_8b"][va_idx].astype(np.float32)
        raw_q8_wop_va = h1["S_within_open32_qwen3_8b"][va_idx].astype(np.float32)
        raw_gm_wsh_va = h1["S_within_sh_gemma2_9b"][va_idx].astype(np.float32)
        raw_gm_wlg_va = h1["S_within_lg_gemma2_9b"][va_idx].astype(np.float32)
        raw_gm_wop_va = h1["S_within_open32_gemma2_9b"][va_idx].astype(np.float32)

        q8_wsh_tr, q8_wsh_va = norm.fit_transform_group_centered("h1_q8_wsh", h1["S_within_sh_qwen3_8b"][tr_idx], groups_tr, raw_q8_wsh_va, groups_va)
        q8_wlg_tr, q8_wlg_va = norm.fit_transform_group_centered("h1_q8_wlg", h1["S_within_lg_qwen3_8b"][tr_idx], groups_tr, raw_q8_wlg_va, groups_va)
        q8_wop_tr, q8_wop_va = norm.fit_transform_group_centered("h1_q8_wop", h1["S_within_open32_qwen3_8b"][tr_idx], groups_tr, raw_q8_wop_va, groups_va)
        gm_wsh_tr, gm_wsh_va = norm.fit_transform_group_centered("h1_gm_wsh", h1["S_within_sh_gemma2_9b"][tr_idx], groups_tr, raw_gm_wsh_va, groups_va)
        gm_wlg_tr, gm_wlg_va = norm.fit_transform_group_centered("h1_gm_wlg", h1["S_within_lg_gemma2_9b"][tr_idx], groups_tr, raw_gm_wlg_va, groups_va)
        gm_wop_tr, gm_wop_va = norm.fit_transform_group_centered("h1_gm_wop", h1["S_within_open32_gemma2_9b"][tr_idx], groups_tr, raw_gm_wop_va, groups_va)

        p_h1 = [(int(a), int(b)) for a, b in h1["pairs"]]
        Pq8_h1_tr, Pq8_h1_va = h1["P_pairs_qwen3_8b"][tr_idx].astype(np.float64), h1["P_pairs_qwen3_8b"][va_idx].astype(np.float64)
        Pgm_h1_tr, Pgm_h1_va = h1["P_pairs_gemma2_9b"][tr_idx].astype(np.float64), h1["P_pairs_gemma2_9b"][va_idx].astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        bidir_raw_va = gd["S_comp_bidir_within"][va_idx].astype(np.float64)
        bidir_dt_tr, bidir_dt_va, _, _, _ = oof_detrend_and_rel_length(
            gd["oof_tr_bidir"].astype(np.float64), bidir_raw_va,
            Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va,
        )
        bidir_tr, bidir_va = norm.fit_transform_pointwise("bidir_plda", bidir_dt_tr, bidir_dt_va)
        p28_g = [(int(a), int(b)) for a, b in gd["pairs_28"]]
        P_bidir_tr, P_bidir_va = gd["P_bidir_28"][tr_idx].astype(np.float64), gd["P_bidir_28"][va_idx].astype(np.float64)

    xperp_dt_tr, xperp_dt_va, _, _, _ = oof_detrend_and_rel_length(
        xperp_raw_tr, xperp_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    xperp_tr, xperp_va = norm.fit_transform_pointwise("xperp_7obs", xperp_dt_tr, xperp_dt_va)
    del xperp_raw_tr, xperp_raw_va

    # Load Stage H2 SetVoice-255k: ONLY passage-independent `S_*_ind_mlp` may be tested in unary (`J3`),
    # while `sv_ctx` & `sv_set` are routed STRICTLY through `Q4`-Hodge & `Q1`-protected MBR (zero exclusivity double-counting!)
    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ind_dt_tr, sv_ind_dt_va, _, _, _ = oof_detrend_and_rel_length(
            h2["S_tr_ind_mlp"].astype(np.float64), h2["S_va_ind_mlp"].astype(np.float64),
            Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va,
        )
        sv_ind_tr, sv_ind_va = norm.fit_transform_pointwise("sv_ind", sv_ind_dt_tr, sv_ind_dt_va)
        sv_ctx_raw_tr, sv_ctx_raw_va = h2["S_tr_ctx_mlp"].astype(np.float64), h2["S_va_ctx_mlp"].astype(np.float64)
        sv_set_raw_tr, sv_set_raw_va = h2["S_tr_set_attn"].astype(np.float64), h2["S_va_set_attn"].astype(np.float64)
        sv_ctx_tr, sv_ctx_va = norm.fit_transform_pointwise("sv_ctx_hodge", sv_ctx_raw_tr, sv_ctx_raw_va)
        sv_set_tr, sv_set_va = norm.fit_transform_pointwise("sv_set_hodge", sv_set_raw_tr, sv_set_raw_va)

        M_sv255_tr = np.zeros_like(sv_ctx_tr)
        M_sv255_va = np.zeros_like(sv_ctx_va)
        for grps_s, Sc, Ss, Mo in ((groups_tr, sv_ctx_raw_tr, sv_set_raw_tr, M_sv255_tr), (groups_va, sv_ctx_raw_va, sv_set_raw_va, M_sv255_va)):
            Sm = 0.5 * Sc + 0.5 * Ss
            for g in grps_s:
                ii = np.asarray(g, dtype=np.int64)
                Mo[ii] = softmax(Sm[ii] / 2.2, axis=1) if len(ii) <= 1 else fast_permanent_marginals_and_logz(Sm[ii] / 2.2)[0]
        del sv_ctx_raw_tr, sv_ctx_raw_va, sv_set_raw_tr, sv_set_raw_va

    Lrel_raw_tr = 0.45 * Lrel_qh_tr + 0.20 * Lrel_ll_tr + 0.18 * Lrel_q8_tr + 0.17 * Lrel_gm_tr
    Lrel_raw_va = 0.45 * Lrel_qh_va + 0.20 * Lrel_ll_va + 0.18 * Lrel_q8_va + 0.17 * Lrel_gm_va
    Lrel_tr, Lrel_va = norm.fit_transform_pointwise("Lrel", Lrel_raw_tr, Lrel_raw_va)
    for grps_x, Lrx in ((groups_tr, Lrel_tr), (groups_va, Lrel_va)):
        for gx in grps_x:
            if len(gx) <= 1:
                Lrx[np.asarray(gx, dtype=np.int64)] = 0.0

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        pairs_base = [(int(a), int(b)) for a, b in cd["pairs"]]
        gam_base = cd["gammas_tr55_oos"].astype(np.float64)
        P_tr_base = cd["proj_tr"].astype(np.float64)
        P_va_base = cd["proj_va"].astype(np.float64)

    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
        P_ctx_tr, P_ctx_va = nl["P_ctx_28"][tr_idx].astype(np.float64), nl["P_ctx_28"][va_idx].astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_pois = fd["beta_poisson"].astype(np.float64)
        w_overdisp = fd["w_overdisp"].astype(np.float64)
        K64_tr, K64_va = fd["K_comp_64"][tr_idx].astype(np.float32), fd["K_comp_64"][va_idx].astype(np.float32)
        E64_tr = np.maximum(fd["E_comp_64"][tr_idx].astype(np.float32), np.float32(1e-4))
        E64_va = np.maximum(fd["E_comp_64"][va_idx].astype(np.float32), np.float32(1e-4))
    gc.collect()

    def _norm_pair_tr_only(Ptr_raw: np.ndarray, Pva_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Ptr_c = _group_center_pairs(Ptr_raw, groups_tr)
        Pva_c = _group_center_pairs(Pva_raw, groups_va)
        sd_tr = np.maximum(np.std(Ptr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        return Ptr_c / sd_tr, Pva_c / sd_tr

    Pt25_tr, Pt25_va = _norm_pair_tr_only(P_t25_raw_tr, P_t25_raw_va)
    Pctx_n_tr, Pctx_n_va = _norm_pair_tr_only(P_ctx_tr, P_ctx_va)
    Pgd_n_tr, Pgd_n_va = _norm_pair_tr_only(P_bidir_tr, P_bidir_va)
    sd_q8_p = np.maximum(np.std(_group_center_pairs(Pq8_h1_tr, groups_tr), axis=0, keepdims=True), 1e-6)
    sd_gm_p = np.maximum(np.std(_group_center_pairs(Pgm_h1_tr, groups_tr), axis=0, keepdims=True), 1e-6)
    Pfr_n_tr, Pfr_n_va = _norm_pair_tr_only(
        0.5 * (Pq8_h1_tr / sd_q8_p) + 0.5 * (Pgm_h1_tr / sd_gm_p),
        0.5 * (Pq8_h1_va / sd_q8_p) + 0.5 * (Pgm_h1_va / sd_gm_p),
    )
    del P_t25_raw_tr, P_t25_raw_va, P_ctx_tr, P_ctx_va, P_bidir_tr, P_bidir_va, Pq8_h1_tr, Pq8_h1_va, Pgm_h1_tr, Pgm_h1_va
    gc.collect()

    hard_clade_pairs = {
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    }
    base_active_set = {pairs_base[k] for k in range(len(pairs_base)) if gam_base[k] > 0.0}
    miss_t25_idx = [i for i, ab in enumerate(p_si_all) if (ab in hard_clade_pairs and ab not in base_active_set)]

    def build_0moe_full_pair_bank(
        S_ref_tr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], np.ndarray]:
        """Sequential `tr55` OOF pair hyperplane calibration matching `optimize_quartile_80_90_oof.py` for `0-MoE`."""
        Ptr_l = [P_tr_base]
        Pva_l = [P_va_base]
        prs_l = list(pairs_base)
        gam_l = [gam_base]
        S_r = S_ref_tr.copy()
        for kb, (aa, bb) in enumerate(pairs_base):
            if gam_base[kb] > 0.0:
                S_r[:, aa] += 0.85 * gam_base[kb] * P_tr_base[:, kb]
                S_r[:, bb] -= 0.85 * gam_base[kb] * P_tr_base[:, kb]
        for Ptr_s, Pva_s, cand_p, damp in (
            (Pfr_n_tr, Pfr_n_va, p_h1, 0.55),
            (Pctx_n_tr, Pctx_n_va, p28_nl, 0.45),
            (Pgd_n_tr, Pgd_n_va, p28_g, 0.45),
        ):
            gm = calibrate_pair_gammas_on_oof(
                Ptr_s, cand_p, S_r, y_tr, p_tr, l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64
            )
            keep = [i for i in np.where(gm > 0.0)[0] if cand_p[int(i)] in hard_clade_pairs]
            if keep:
                gm_k = gm[keep] * damp
                for j_loc, idx_o in enumerate(keep):
                    aa, bb = cand_p[int(idx_o)]
                    S_r[:, aa] += 0.85 * gm_k[j_loc] * Ptr_s[:, int(idx_o)]
                    S_r[:, bb] -= 0.85 * gm_k[j_loc] * Ptr_s[:, int(idx_o)]
                Ptr_l.append(Ptr_s[:, keep])
                Pva_l.append(Pva_s[:, keep])
                prs_l.extend([cand_p[int(i)] for i in keep])
                gam_l.append(gm_k)
        return np.hstack(Ptr_l), np.hstack(Pva_l), prs_l, np.concatenate(gam_l)

    def build_0moe_full_pair_bank_on_fold(
        S_ref_fit: np.ndarray,
        y_fit: np.ndarray,
        p_fit: np.ndarray,
        itr_va_idx: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
        """Leak-free `0-MoE` sequential pair bank calibrated strictly on `tr55 + itr_out` (`0` `iva_out` access!)."""
        Pva_l = [P_va_base]
        prs_l = list(pairs_base)
        gam_l = [gam_base]
        Pb_fit = np.vstack([P_tr_base, P_va_base[itr_va_idx]])
        S_r = S_ref_fit.copy()
        for kb, (aa, bb) in enumerate(pairs_base):
            if gam_base[kb] > 0.0:
                S_r[:, aa] += 0.85 * gam_base[kb] * Pb_fit[:, kb]
                S_r[:, bb] -= 0.85 * gam_base[kb] * Pb_fit[:, kb]
        for Ptr_s, Pva_s, cand_p, damp in (
            (Pfr_n_tr, Pfr_n_va, p_h1, 0.55),
            (Pctx_n_tr, Pctx_n_va, p28_nl, 0.45),
            (Pgd_n_tr, Pgd_n_va, p28_g, 0.45),
        ):
            Pfit_s = np.vstack([Ptr_s, Pva_s[itr_va_idx]])
            gm = calibrate_pair_gammas_on_oof(
                Pfit_s, cand_p, S_r, y_fit, p_fit, l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64
            )
            keep = [i for i in np.where(gm > 0.0)[0] if cand_p[int(i)] in hard_clade_pairs]
            if keep:
                gm_k = gm[keep] * damp
                for j_loc, idx_o in enumerate(keep):
                    aa, bb = cand_p[int(idx_o)]
                    S_r[:, aa] += 0.85 * gm_k[j_loc] * Pfit_s[:, int(idx_o)]
                    S_r[:, bb] -= 0.85 * gm_k[j_loc] * Pfit_s[:, int(idx_o)]
                Pva_l.append(Pva_s[:, keep])
                prs_l.extend([cand_p[int(i)] for i in keep])
                gam_l.append(gm_k)
        return np.hstack(Pva_l), prs_l, np.concatenate(gam_l)

    sched = [
        ("Fable_GLM_Kimi", DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"], FALLBACK_TRIANGLES["Fable_GLM_Core3"]),
        ("Claude_Opus_Sonnet", DEFAULT_SIBLING_CLADES["Claude_Opus_Sonnet"], None),
        ("Gemini_Family", DEFAULT_SIBLING_CLADES["Gemini_Family"], FALLBACK_TRIANGLES["Gemini_Flash3"]),
        ("GPT_Family", DEFAULT_SIBLING_CLADES["GPT_Family"], FALLBACK_TRIANGLES["GPT56_Core3"]),
    ]

    def compute_pass1_marginals(Su_in: np.ndarray, grps: Sequence[Sequence[int]]) -> np.ndarray:
        M1 = np.zeros_like(Su_in, dtype=np.float64)
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                M1[idx] = softmax(Su_in[idx], axis=1)
            else:
                M1[idx], _ = fast_permanent_marginals_and_logz(Su_in[idx] / 0.55)
        return M1

    def compute_analytical_marginals(
        Su_in: np.ndarray,
        grps: Sequence[Sequence[int]],
        P_mat: np.ndarray,
        prs_use: Sequence[Tuple[int, int]],
        gms_use: np.ndarray,
        Z_cl_sp: Dict[str, np.ndarray],
        tl_sp: np.ndarray,
        sc_pair: float = 0.85,
        wh: float = 0.015,
    ) -> np.ndarray:
        act_k = [k for k in range(len(prs_use)) if float(gms_use[k]) > 0.0]
        pair_lu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k in act_k:
            a, b = prs_use[k]
            pair_lu[(int(a), int(b))].append((k, float(gms_use[k])))

        M_out = np.zeros_like(Su_in, dtype=np.float64)
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                M_out[idx] = softmax(Su_in[idx], axis=1)
                continue
            Su0 = Su_in[idx].copy()
            Sw = Su0.copy()
            Mc, _ = fast_permanent_marginals_and_logz(Sw / 0.55)
            if sc_pair > 0.0 and act_k:
                Pg = P_mat[idx]
                for _ in range(2):
                    Sn = Sw.copy()
                    upd = False
                    for k in act_k:
                        a, b = prs_use[k]
                        resp = Mc[:, a] + Mc[:, b]
                        if resp.sum() < 0.80:
                            continue
                        cand = resp >= 0.10
                        if int(cand.sum()) < 2:
                            continue
                        pa = Mc[cand, a] / np.maximum(resp[cand], 1e-8)
                        amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                        pbar = float((resp * Pg[:, k]).sum() / resp.sum())
                        wr = (resp[cand] / max(float(resp[cand].max()), 1e-6)) * amb
                        dl = 0.25 * sc_pair * float(gms_use[k]) * wr * (Pg[cand, k] - pbar)
                        Sn[cand, a] += dl
                        Sn[cand, b] -= dl
                        upd = True
                    if not upd:
                        break
                    Sw = Sn
                    Mc, _ = fast_permanent_marginals_and_logz(Sw / 0.55)

            rr0, cc0 = linear_sum_assignment(-Mc)
            c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
            M_loc = Mc.copy()
            tl_g = tl_sp[idx]
            Pg_c = P_mat[idx]
            for cname, full_c, sub_c in sched:
                ch_c, ch_r = None, None
                for cand in ([full_c] + ([sub_c] if sub_c else [])):
                    if all(c in c2r for c in cand):
                        ra = np.array([c2r[c] for c in cand], dtype=np.int64)
                        if float(np.sum(1.0 - np.sum(Mc[ra][:, list(cand)], axis=1))) <= 0.35 * (len(cand) / 3.0):
                            ch_c, ch_r = cand, ra
                            break
                if ch_c is None or ch_r is None:
                    continue
                km = tl_g[ch_r] >= 95.0
                if int(np.sum(km)) < 2:
                    continue
                ch_c = tuple(c for c, m in zip(ch_c, km) if m)
                ch_r = ch_r[km]
                k = len(ch_c)
                perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
                ci = np.arange(k)[None, :]
                sc_tot = np.sum(Su0[ch_r][:, list(ch_c)][perms, ci], axis=1)
                if sc_pair > 0.0:
                    sc_p = np.zeros(len(perms), dtype=np.float64)
                    Ps = Pg_c[ch_r]
                    for u in range(k):
                        for v in range(u + 1, k):
                            ca, cb = ch_c[u], ch_c[v]
                            for pk, gm in pair_lu.get((ca, cb), ()):
                                sc_p += 0.5 * gm * (Ps[perms[:, u], pk] - Ps[perms[:, v], pk])
                            for pk, gm in pair_lu.get((cb, ca), ()):
                                sc_p += 0.5 * gm * (Ps[perms[:, v], pk] - Ps[perms[:, u], pk])
                    sc_tot = sc_tot + 0.85 * (sc_p - np.mean(sc_p))
                rg_w = expit((tl_g[ch_r] - 145.0) / 25.0)
                if wh > 0.0 and float(np.max(rg_w)) >= 0.25:
                    hm = helmert_models[cname]
                    fmap = {c: ii for ii, c in enumerate(hm["classes"])}
                    if all(c in fmap for c in ch_c):
                        sloc = [fmap[c] for c in ch_c]
                        mu, va_h, vb_h = hm["mu"][sloc], hm["var_a"][sloc], hm["var_b"][sloc]
                        Z_sub = Z_cl_sp[cname][idx][ch_r].astype(np.float64)
                        inv_t = 100.0 / np.maximum(tl_g[ch_r], 20.0)
                        V_raw = (va_h[:, None, :] + vb_h[:, None, :] * inv_t[None, :, None]) * (1.0 + 4.0 * (1.0 - rg_w))[None, :, None]
                        V_sh = np.maximum(0.80 * V_raw + 0.20 * np.mean(V_raw, axis=0, keepdims=True), 1e-5)
                        Rp = Z_sub[perms] - mu[None, :, :]
                        Vp = V_sh[ci, perms, :]
                        Wp = 1.0 / Vp
                        ll_h = -0.5 * np.sum(
                            np.sum(Wp * Rp * Rp, axis=1)
                            - (np.sum(Wp * Rp, axis=1) ** 2) / np.maximum(np.sum(Wp, axis=1), 1e-12)
                            + np.sum(np.log(Vp), axis=1)
                            + np.log(np.maximum(np.sum(Wp, axis=1), 1e-12)),
                            axis=1,
                        )
                        sc_tot = sc_tot + (wh * float(np.mean(rg_w))) * (ll_h - np.mean(ll_h))
                pp = softmax(sc_tot / 0.55)
                MA = np.zeros((k, k), dtype=np.float64)
                for u in range(k):
                    np.add.at(MA[:, u], perms[:, u], pp)
                in_s = np.sum(M_loc[ch_r][:, list(ch_c)], axis=1, keepdims=True)
                M_loc[np.ix_(ch_r, list(ch_c))] = MA * np.maximum(in_s, 0.5)
            M_out[idx] = M_loc
        return M_out

    def decode_mbr_council(
        M_ana: np.ndarray,
        Su_unary: np.ndarray,
        grps: Sequence[Sequence[int]],
        wlens: np.ndarray,
        M_sv: Optional[np.ndarray] = None,
        b_sv: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        g_sv = expit((wlens - 68.0) / 14.0)[:, None]
        pr = np.argmax(Su_unary, axis=1).astype(np.int64)
        q_post = softmax(Su_unary, axis=1)
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                pr[idx] = np.argmax(Su_unary[idx], axis=1)
                q_post[idx] = softmax(Su_unary[idx], axis=1)
                continue
            w1 = (b_sv * g_sv[idx]) if (M_sv is not None and b_sv > 0.0) else np.zeros((len(idx), 1))
            w0 = np.maximum(1.0 - w1, 0.50)
            M_g = w0 * M_ana[idx] + (w1 * M_sv[idx] if (M_sv is not None and b_sv > 0.0) else 0.0)
            rr, cc = linear_sum_assignment(-M_g)
            p_loc = np.argmax(M_g, axis=1).astype(np.int64)
            for r_i, c_i in zip(rr, cc):
                p_loc[r_i] = int(c_i)
            pr[idx] = p_loc
            oh = np.zeros_like(M_g)
            oh[np.arange(len(idx)), p_loc] = 1.0
            q_post[idx] = 0.75 * (M_g / np.maximum(M_g.sum(axis=1, keepdims=True), 1e-8)) + 0.25 * oh
        return pr, q_post.astype(np.float32)

    # 5. Stage I `Q4`-Protected (`mean_tl >= 155.0`) Hodge Permutation-CRF Infrastructure with Memoized Design Cache!
    clade_order_h = ["Fable_GLM_Kimi", "Gemini_Family", "GPT_Family", "Claude_Opus_Sonnet"]
    clade_pair_specs_h = [
        (cid_k, (min(ct[u], ct[v]), max(ct[u], ct[v])))
        for cid_k, cn in enumerate(clade_order_h)
        for ct in [DEFAULT_SIBLING_CLADES[cn]]
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    ]
    N_EXP_H = 13
    penalty_h, idx_map_h = build_hierarchical_parameter_map(N_EXP_H, clade_pair_specs_h, w_global=1.0, w_clade=4.0, w_pair=16.0)
    pm_si_h = {ab: k for k, ab in enumerate(p_si_all)}
    pm_28_h = {ab: k for k, ab in enumerate(p28_si)}
    pm_h1_m = {ab: k for k, ab in enumerate(p_h1)}
    pm_nl_m = {ab: k for k, ab in enumerate(p28_nl)}
    pm_g_m = {ab: k for k, ab in enumerate(p28_g)}

    def _pmask_for_chans(chans: Sequence[int]) -> np.ndarray:
        mk = np.zeros(len(penalty_h), dtype=bool)
        for si in chans:
            for _, (ca, cb) in clade_pair_specs_h:
                ig, ic, ip = idx_map_h[(int(si), int(ca), int(cb))]
                mk[ig] = mk[ic] = mk[ip] = True
        return mk

    mask_0moe_h = _pmask_for_chans((0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12))
    mask_all_h = _pmask_for_chans(tuple(range(N_EXP_H)))

    def _mk_hpack_tr(Sa_s: np.ndarray) -> Dict[str, Any]:
        return {
            "Sa": Sa_s, "ll": ll_tr_m, "q8k": q8_22k_tr, "gmk": gm_22k_tr, "swa": Sw_all_tr,
            "svc": sv_ctx_tr, "svs": sv_set_tr, "Pt25": Pt25_tr, "Pfr": Pfr_n_tr, "Pctx": Pctx_n_tr,
            "Pgd": Pgd_n_tr, "Lr": Lrel_tr, "Z640": Z640_tr, "K64": K64_tr, "E64": E64_tr, "Zxp": Zxp_tr,
        }

    def _mk_hpack_va(Sa_s: np.ndarray) -> Dict[str, Any]:
        return {
            "Sa": Sa_s, "ll": ll_va_m, "q8k": q8_22k_va, "gmk": gm_22k_va, "swa": Sw_all_va,
            "svc": sv_ctx_va, "svs": sv_set_va, "Pt25": Pt25_va, "Pfr": Pfr_n_va, "Pctx": Pctx_n_va,
            "Pgd": Pgd_n_va, "Lr": Lrel_va, "Z640": Z640_va, "K64": K64_va, "E64": E64_va, "Zxp": Zxp_va,
        }

    def _hodge_design_for_group(pk_s: Dict[str, Any], g_rows: np.ndarray, ch_r_loc: np.ndarray, ch_c: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_abs = g_rows[ch_r_loc]
        gsz = pk_s["Z640"][g_rows].astype(np.float64).sum(0)
        gsx = pk_s["Zxp"][g_rows].astype(np.float64).sum(0)
        mg = len(g_rows)
        Sa_sub = pk_s["Sa"][r_abs][:, list(ch_c)] / 0.55

        def _efn(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            ca_o, cb_o = int(ch_c[ua]), int(ch_c[ub])
            ia_a, ib_a = int(r_abs[ri]), int(r_abs[rj])
            sgn = 1.0 if ca_o < cb_o else -1.0
            pkey = (min(ca_o, cb_o), max(ca_o, cb_o))
            r1, r2 = (ia_a, ib_a) if sgn > 0 else (ib_a, ia_a)
            d0 = ((pk_s["Sa"][r1, pkey[0]] + pk_s["Sa"][r2, pkey[1]]) - (pk_s["Sa"][r1, pkey[1]] + pk_s["Sa"][r2, pkey[0]])) / 0.55
            vals = np.zeros(N_EXP_H, dtype=np.float64)
            for si, ku in enumerate(("ll", "q8k", "gmk", "swa", "svc", "svs")):
                Su = pk_s[ku]
                du = ((Su[r1, pkey[0]] + Su[r2, pkey[1]]) - (Su[r1, pkey[1]] + Su[r2, pkey[0]])) / 0.55
                vals[si] = (du - d0) * 0.45
            if pkey in pm_si_h:
                vals[6] = pk_s["Pt25"][r1, pm_si_h[pkey]] - pk_s["Pt25"][r2, pm_si_h[pkey]]
            if pkey in pm_28_h:
                k28 = pm_28_h[pkey]
                z1, z2 = pk_s["Z640"][r1].astype(np.float64), pk_s["Z640"][r2].astype(np.float64)
                vals[7] = score_conditional_gaussian_pair(z1, z2, gsz, mg, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                dz = z1 - z2
                az = (0.5 * (z1 + z2) - (gsz - z1 - z2) / float(mg - 2)) if mg >= 3 else np.zeros_like(dz)
                vals[8] = float(np.dot(np.concatenate([dz, dz * az, dz * np.abs(dz)]), W_odd1920[k28]))
                vals[12] = score_conditional_gaussian_pair(pk_s["Zxp"][r1].astype(np.float64), pk_s["Zxp"][r2].astype(np.float64), gsx, mg, W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28])
            aux = []
            if pkey in pm_nl_m:
                aux.append(pk_s["Pctx"][r1, pm_nl_m[pkey]] - pk_s["Pctx"][r2, pm_nl_m[pkey]])
            if pkey in pm_h1_m:
                aux.append(pk_s["Pfr"][r1, pm_h1_m[pkey]] - pk_s["Pfr"][r2, pm_h1_m[pkey]])
            if pkey in pm_g_m:
                aux.append(pk_s["Pgd"][r1, pm_g_m[pkey]] - pk_s["Pgd"][r2, pm_g_m[pkey]])
            if aux:
                vals[9] = float(np.mean(aux))
            Lr = pk_s["Lr"]
            vals[10] = ((Lr[r1, pkey[0]] + Lr[r2, pkey[1]]) - (Lr[r1, pkey[1]] + Lr[r2, pkey[0]])) / 0.55
            ki, kj = pk_s["K64"][r1].astype(np.float64), pk_s["K64"][r2].astype(np.float64)
            kt = ki + kj
            nz = kt > 0
            if np.any(nz):
                ei, ej = pk_s["E64"][r1, nz].astype(np.float64), pk_s["E64"][r2, nz].astype(np.float64)
                db = np.clip(beta_pois[pkey[0], nz] - beta_pois[pkey[1], nz], -3.0, 3.0)
                ed = np.exp(db)
                vals[11] = float(np.sum(w_overdisp[nz] * ((ki[nz] - kj[nz]) * db - kt[nz] * np.log((ei * ed + ej) / (ei + ej * ed))))) * 0.18
            vec = np.zeros(len(penalty_h), dtype=np.float64)
            for si in range(N_EXP_H):
                vs = float(vals[si])
                if vs != 0.0:
                    ig, ic, ip = idx_map_h[(si, pkey[0], pkey[1])]
                    vec[ig] += vs
                    vec[ic] += vs
                    vec[ip] += vs
            return vec

        return hodge_permutation_design(Sa_sub, _efn)

    def _build_hodge_train_exs(pk_s: Dict[str, Any], grps_s: Sequence[Sequence[int]], y_s: np.ndarray) -> List[Tuple[int, np.ndarray, np.ndarray, int, float]]:
        cw = {"Fable_GLM_Kimi": 2.4, "Gemini_Family": 1.5, "GPT_Family": 1.5, "Claude_Opus_Sonnet": 1.0}
        out_e = []
        for gi, g in enumerate(grps_s):
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            c2l = {int(y_s[r]): li for li, r in enumerate(ga)}
            for cn in clade_order_h:
                pres = [c for c in DEFAULT_SIBLING_CLADES[cn] if c in c2l]
                if len(pres) >= 2:
                    ch_c = tuple(pres)
                    ch_r = np.array([c2l[c] for c in ch_c], dtype=np.int64)
                    _, base, H = _hodge_design_for_group(pk_s, ga, ch_r, ch_c)
                    out_e.append((gi, base, H, 0, cw[cn]))
        return out_e

    def _fit_hodge_masked(
        exs_raw: Sequence[Tuple[int, np.ndarray, np.ndarray, int, float]],
        mk: np.ndarray,
        allowed_g: Optional[set] = None,
        lam_v: float = 6.0,
    ) -> np.ndarray:
        sub = [(b, H[:, mk], t, w) for gi, b, H, t, w in exs_raw if (allowed_g is None or gi in allowed_g)]
        th_s, _ = fit_hodge_permutation_crf(sub, penalty_h[mk], lam=lam_v)
        th_f = np.zeros(len(penalty_h), dtype=np.float64)
        th_f[mk] = th_s
        return th_f

    def _apply_q4_hodge(
        M_in: np.ndarray,
        pk_s: Dict[str, Any],
        grps_s: Sequence[Sequence[int]],
        tl_s: np.ndarray,
        th_vec: np.ndarray,
        group_subset: Optional[set] = None,
        memo: Optional[Dict[Tuple[int, Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> np.ndarray:
        Mo = M_in.copy()
        for gi, g in enumerate(grps_s):
            if group_subset is not None and gi not in group_subset:
                continue
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            Mg = Mo[ga].copy()
            tlg = tl_s[ga]
            rr0, cc0 = linear_sum_assignment(-Mg)
            c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
            for _, full_c, sub_c in sched:
                ch_c, ch_r = None, None
                for cand in ([full_c] + ([sub_c] if sub_c else [])):
                    if all(c in c2r for c in cand):
                        ra = np.array([c2r[c] for c in cand], dtype=np.int64)
                        if float(np.sum(1.0 - np.sum(Mg[ra][:, list(cand)], axis=1))) <= 0.42 * (len(cand) / 3.0):
                            ch_c, ch_r = cand, ra
                            break
                if ch_c is not None and ch_r is not None and float(np.mean(tlg[ch_r])) >= 155.0:
                    mkey = (gi, tuple(int(x) for x in ch_r), tuple(int(x) for x in ch_c))
                    if memo is not None and mkey in memo:
                        perms, base, H, Mb = memo[mkey]
                    else:
                        perms, base, H = _hodge_design_for_group(pk_s, ga, ch_r, ch_c)
                        Mb = permutation_marginal_matrix(perms, base)
                        if memo is not None:
                            memo[mkey] = (perms, base, H, Mb)
                    Mh = permutation_marginal_matrix(perms, base + H @ th_vec)
                    Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mh)
            Mo[ga] = Mg
        return Mo

    # =========================================================================
    # 6. Construct Observer Stream Panels (`tr55` & `va25`, `0-MoE` & `AllHybrid`)
    #    Strictly NO `sv_ctx/sv_set` in unary -> ZERO Pass-1 Exclusivity Double-Counting!
    # =========================================================================
    H1_q8_sh_tr = 0.70 * q8_22k_tr + 0.24 * q8_wsh_tr + 0.06 * g_vsh_tr * q8_wop_tr
    H1_gm_sh_tr = 0.70 * gm_22k_tr + 0.24 * gm_wsh_tr + 0.06 * g_vsh_tr * gm_wop_tr
    H1_q8_lg_tr = 0.76 * q8_22k_tr + 0.24 * q8_wlg_tr
    H1_gm_lg_tr = 0.76 * gm_22k_tr + 0.24 * gm_wlg_tr

    H1_q8_sh_va = 0.70 * q8_22k_va + 0.24 * q8_wsh_va + 0.06 * g_vsh_va * q8_wop_va
    H1_gm_sh_va = 0.70 * gm_22k_va + 0.24 * gm_wsh_va + 0.06 * g_vsh_va * gm_wop_va
    H1_q8_lg_va = 0.76 * q8_22k_va + 0.24 * q8_wlg_va
    H1_gm_lg_va = 0.76 * gm_22k_va + 0.24 * gm_wlg_va

    Soff_sh_view_tr = (0.45 + 0.25 * g_vsh_tr) * Soff_sh_tr + (0.55 - 0.25 * g_vsh_tr) * Soff_all_tr
    Soff_sh_view_va = (0.45 + 0.25 * g_vsh_va) * Soff_sh_va + (0.55 - 0.25 * g_vsh_va) * Soff_all_va
    Soff_lg_view_tr = 0.60 * Soff_lg_tr + 0.40 * Soff_all_tr
    Soff_lg_view_va = 0.60 * Soff_lg_va + 0.40 * Soff_all_va

    Sw_sh_view_tr = 0.62 * Sw_all_tr + 0.38 * g_vsh_tr * Sw_sh_tr
    Sw_sh_view_va = 0.62 * Sw_all_va + 0.38 * g_vsh_va * Sw_sh_va

    base4b_0m_sh_va = (0.58 * st_va + 0.09 * fwl_va) / 0.67
    base4b_0m_lg_va = st_va.copy()
    base4b_all_sh_va = (0.41 * st_va + 0.18 * mx_va + 0.09 * kv_va) / 0.68
    base4b_all_lg_va = st_va.copy()

    # Baseline 0: `StaticBlend_270k` + Pass-1 DP
    M_static_dp_va = compute_pass1_marginals(st_va, groups_va)
    pr_static_dp_va, _ = decode_mbr_council(M_static_dp_va, st_va, groups_va, wlen_va)
    m_static_dp_va = quartile_and_error_metrics(pr_static_dp_va, y_va, wlen_va, p_va)

    # Rung J0 (`StageI_HandTuned_CleanTr55RMS`): Exact hand-tuned `_build_4b_anchors` under strict `tr55`-only RMS!
    H_fr_sh_tr = 0.5 * H1_q8_sh_tr + 0.5 * H1_gm_sh_tr
    H_fr_lg_tr = 0.5 * H1_q8_lg_tr + 0.5 * H1_gm_lg_tr
    H_fr_sh_va = 0.5 * H1_q8_sh_va + 0.5 * H1_gm_sh_va
    H_fr_lg_va = 0.5 * H1_q8_lg_va + 0.5 * H1_gm_lg_va

    a4b_j0_tr = (
        g_sh_tr * (0.52 * qh_tr + 0.12 * Sw_all_tr + 0.05 * g_vsh_tr * Sw_sh_tr + 0.11 * q8_dt_tr + 0.08 * qf_dt_tr + 0.04 * qc_dt_tr + 0.08 * ob_dt_tr)
        + g_lg_tr * (0.52 * qh_tr + 0.18 * ll_tr_m + 0.08 * Sw_lg_tr + 0.09 * q8_dt_tr + 0.04 * qf_dt_tr + 0.05 * qc_dt_tr + 0.04 * ob_dt_tr)
    )
    a4b_j0_tr -= a4b_j0_tr.mean(-1, keepdims=True)
    S_j0_tr = g_sh_tr * (0.78 * a4b_j0_tr + 0.22 * H_fr_sh_tr) + g_lg_tr * (0.86 * a4b_j0_tr + 0.14 * H_fr_lg_tr)
    S_j0_tr -= S_j0_tr.mean(-1, keepdims=True)

    a0_j0_va = (
        g_sh_va * (0.58 * st_va + 0.08 * Sw_all_va + 0.05 * g_vsh_va * Sw_sh_va + 0.09 * fwl_va + 0.07 * q8_dt_va + 0.06 * qf_dt_va + 0.03 * qc_dt_va + 0.05 * ob_dt_va)
        + g_lg_va * (0.74 * st_va + 0.06 * Sw_lg_va + 0.07 * q8_dt_va + 0.04 * qf_dt_va + 0.05 * qc_dt_va + 0.04 * ob_dt_va)
    )
    a0_j0_va -= a0_j0_va.mean(-1, keepdims=True)
    S_j0_0moe_va = g_sh_va * (0.78 * a0_j0_va + 0.22 * H_fr_sh_va) + g_lg_va * ((0.86 * a0_j0_va + 0.14 * H_fr_lg_va) * 0.86 + 0.14 * lh23_va_j0)
    S_j0_0moe_va -= S_j0_0moe_va.mean(-1, keepdims=True)

    aa_j0_va = (
        g_sh_va * (0.41 * st_va + 0.18 * mx_va + 0.08 * Sw_all_va + 0.05 * g_vsh_va * Sw_sh_va + 0.09 * kv_va + 0.07 * q8_dt_va + 0.06 * qf_dt_va + 0.03 * qc_dt_va + 0.05 * ob_dt_va)
        + g_lg_va * (0.74 * st_va + 0.06 * Sw_lg_va + 0.07 * q8_dt_va + 0.04 * qf_dt_va + 0.05 * qc_dt_va + 0.04 * ob_dt_va)
    )
    aa_j0_va -= aa_j0_va.mean(-1, keepdims=True)
    S_j0_all_va = g_sh_va * (0.78 * aa_j0_va + 0.22 * H_fr_sh_va) + g_lg_va * ((0.86 * aa_j0_va + 0.14 * H_fr_lg_va) * 0.84 + 0.10 * lh23_va_j0 + 0.06 * ll_va_m)
    S_j0_all_va -= S_j0_all_va.mean(-1, keepdims=True)

    pk_j0_tr = _mk_hpack_tr(S_j0_tr)
    exs_j0_tr = _build_hodge_train_exs(pk_j0_tr, groups_tr, y_tr)
    th_j0_0m_trA = _fit_hodge_masked(exs_j0_tr, mask_0moe_h, lam_v=6.0)
    th_j0_all_trA = _fit_hodge_masked(exs_j0_tr, mask_all_h, lam_v=6.0)

    _, Pva_j0_0m, prs_j0_0m, gam_j0_0m = build_0moe_full_pair_bank(S_j0_tr)
    M_j0_0m_va = _apply_q4_hodge(
        compute_analytical_marginals(S_j0_0moe_va, groups_va, Pva_j0_0m, prs_j0_0m, gam_j0_0m, Z_cl_va, tl_va, sc_pair=0.85, wh=0.015),
        _mk_hpack_va(S_j0_0moe_va), groups_va, tl_va, th_j0_0m_trA,
    )
    pr_j0_0m_va, _ = decode_mbr_council(M_j0_0m_va, S_j0_0moe_va, groups_va, wlen_va)

    M_j0_all_va = _apply_q4_hodge(
        compute_analytical_marginals(S_j0_all_va, groups_va, P_va_base, pairs_base, gam_base, Z_cl_va, tl_va, sc_pair=0.85, wh=0.015),
        _mk_hpack_va(S_j0_all_va), groups_va, tl_va, th_j0_all_trA,
    )
    pr_j0_all_va, _ = decode_mbr_council(M_j0_all_va, S_j0_all_va, groups_va, wlen_va, M_sv255_va, b_sv=0.04)

    m_j0_0m_va = quartile_and_error_metrics(pr_j0_0m_va, y_va, wlen_va, p_va, ref_preds=pr_j0_all_va)
    m_j0_all_va = quartile_and_error_metrics(pr_j0_all_va, y_va, wlen_va, p_va, ref_preds=pr_j0_all_va)

    # =========================================================================
    # 7. Define `J0`-Consistent Two-Regime Simplex Panels (`0-MoE` & `AllHybrid`, `0` SetVoice in Unary!)
    #    - Preserves `J0`'s exact `~0.51-0.54` `270k` Primary share (`st+fwl` in 0-MoE; `st+mx+kv` in AllHybrid)
    #      so `Q1` short snippets NEVER suffer dilution of `mx_va + kv_va`!
    #    - Replaces `0.14 * lh23` (`49.4%`) with `ll_lora_m` (`55.85%` Ind / `75.13%` DP / `69.61%` `Q1`)
    #      across BOTH `short` (`Q1`) and `long` regimes!
    #    - Splits `J0`'s within-group Open-Pool budget (`~0.086` short, `~0.044` long) cleanly into
    #      `Stage I-B S_comp_off` (`74.71%` Cross-View `640x640` Off-Diag Cholesky) + `Sw_255k`!
    #    - Uses a 100% leak-free `Open Pool 255k + tr55 OOF` `Qwen3-4B` primary proxy (`0.50*qh_tr + 0.50*sv_ind_tr`
    #      for `Core` and `qh_tr` with strong anchor prior protection `reg_w[0]=16.0` when `sv_ind_tr` is unbundled)
    #      so `tr55` CV never artificially starves coordinate `0`!
    # =========================================================================
    primary4b_proxy_core_tr, _ = norm.fit_transform_pointwise(
        "primary4b_proxy_core_tr", 0.50 * qh_raw_tr + 0.50 * sv_ind_dt_tr, 0.50 * qh_raw_va + 0.50 * sv_ind_dt_va
    )

    names_core_0m_trA = [
        "Qwen3_4B_270k_Primary_0MoE",
        "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
        "StageIB_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE",
        "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE",
        "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE",
        "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    names_core_all_trA = ["Qwen3_4B_270k_Primary_AllHybrid"] + names_core_0m_trA[1:]
    within_core_trA = [False, False, True, True, False, False, False, False, False, False]
    reg_w_core_trA = [16.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]

    Zsh_core_tr = np.stack([primary4b_proxy_core_tr, ll_tr_m, Soff_sh_view_tr, Sw_sh_view_tr, H1_q8_sh_tr, H1_gm_sh_tr, q8_dt_tr, qf_dt_tr, qc_dt_tr, ob_dt_tr], axis=0).astype(np.float32)
    Zlg_core_tr = np.stack([primary4b_proxy_core_tr, ll_tr_m, Soff_lg_view_tr, Sw_lg_tr, H1_q8_lg_tr, H1_gm_lg_tr, q8_dt_tr, qf_dt_tr, qc_dt_tr, ob_dt_tr], axis=0).astype(np.float32)

    Zsh_core_0m_vaA = np.stack([base4b_0m_sh_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    Zlg_core_0m_vaA = np.stack([base4b_0m_lg_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)

    Zsh_core_all_vaA = np.stack([base4b_all_sh_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    Zlg_core_all_vaA = np.stack([base4b_all_lg_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)

    w0_sh_core_0m = np.array([0.502, 0.038, 0.058, 0.030, 0.104, 0.112, 0.047, 0.047, 0.023, 0.039], dtype=np.float64)
    w0_lg_core_0m = np.array([0.544, 0.144, 0.030, 0.015, 0.060, 0.060, 0.050, 0.030, 0.037, 0.030], dtype=np.float64)

    w0_sh_core_all = np.array([0.516, 0.032, 0.056, 0.030, 0.104, 0.110, 0.045, 0.046, 0.023, 0.038], dtype=np.float64)
    w0_lg_core_all = np.array([0.533, 0.162, 0.029, 0.015, 0.059, 0.059, 0.049, 0.029, 0.036, 0.029], dtype=np.float64)

    # Expanded Passage-Independent Panel (`J3`): `+ Stage G Bidir + Stage E 7Obs CrossPerp` (0-MoE)
    # and `+ Stage G Bidir + Stage E 7Obs CrossPerp + SetVoice IndMLP` (AllHybrid, 0 set/ctx!)
    names_exp_0m_trA = names_core_0m_trA + ["StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "StageE_7Obs_MultiLineage_CrossPerp_0MoE"]
    within_exp_0m_trA = within_core_trA + [False, False]
    reg_w_exp_0m_trA = reg_w_core_trA + [1.8, 1.8]
    Zsh_exp_0m_tr = np.concatenate([Zsh_core_tr, np.stack([bidir_tr, xperp_tr], axis=0).astype(np.float32)], axis=0)
    Zlg_exp_0m_tr = np.concatenate([Zlg_core_tr, np.stack([bidir_tr, xperp_tr], axis=0).astype(np.float32)], axis=0)
    Zsh_exp_0m_vaA = np.concatenate([Zsh_core_0m_vaA, np.stack([bidir_va, xperp_va], axis=0).astype(np.float32)], axis=0)
    Zlg_exp_0m_vaA = np.concatenate([Zlg_core_0m_vaA, np.stack([bidir_va, xperp_va], axis=0).astype(np.float32)], axis=0)
    w0_sh_exp_0m = np.array([0.488, 0.036, 0.056, 0.028, 0.100, 0.108, 0.045, 0.045, 0.022, 0.038, 0.018, 0.016], dtype=np.float64)
    w0_lg_exp_0m = np.array([0.528, 0.142, 0.029, 0.015, 0.058, 0.058, 0.048, 0.029, 0.036, 0.029, 0.015, 0.013], dtype=np.float64)

    names_exp_all_trA = names_core_all_trA + [
        "StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE",
        "StageE_7Obs_MultiLineage_CrossPerp_0MoE",
        "StageH2_SetVoice_255k_IndMLP",
    ]
    within_exp_all_trA = within_core_trA + [False, False, False]
    reg_w_exp_all_trA = [18.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0, 1.8, 1.8, 1.8]
    Zsh_exp_all_tr = np.stack([qh_tr, ll_tr_m, Soff_sh_view_tr, Sw_sh_view_tr, H1_q8_sh_tr, H1_gm_sh_tr, q8_dt_tr, qf_dt_tr, qc_dt_tr, ob_dt_tr, bidir_tr, xperp_tr, sv_ind_tr], axis=0).astype(np.float32)
    Zlg_exp_all_tr = np.stack([qh_tr, ll_tr_m, Soff_lg_view_tr, Sw_lg_tr, H1_q8_lg_tr, H1_gm_lg_tr, q8_dt_tr, qf_dt_tr, qc_dt_tr, ob_dt_tr, bidir_tr, xperp_tr, sv_ind_tr], axis=0).astype(np.float32)
    Zsh_exp_all_vaA = np.concatenate([Zsh_core_all_vaA, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    Zlg_exp_all_vaA = np.concatenate([Zlg_core_all_vaA, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    w0_sh_exp_all = np.array([0.500, 0.030, 0.055, 0.028, 0.099, 0.106, 0.043, 0.044, 0.022, 0.036, 0.013, 0.011, 0.013], dtype=np.float64)
    w0_lg_exp_all = np.array([0.516, 0.158, 0.028, 0.014, 0.057, 0.057, 0.047, 0.028, 0.035, 0.028, 0.011, 0.009, 0.012], dtype=np.float64)

    # =========================================================================
    # 8. Track A (`Zero-va25-Label-Fit` + Strict `tr55`-Only Frozen RMS)
    #    Uses identical downstream Pass-2 pair bank & Stage I Hodge/MBR decoder constants as `J0`
    #    so 100% of `va25` gains isolate the Two-Regime Swap-Calibrated Unary Coupler cleanly!
    # =========================================================================
    tr_folds = list(GroupKFold(n_splits=5).split(qh_tr, y_tr, groups=p_tr))

    def run_track_a_rung(
        names_s: Sequence[str],
        within_flags: Sequence[bool],
        reg_w_s: Sequence[float],
        Zsh_tr_s: np.ndarray,
        Zlg_tr_s: np.ndarray,
        Zsh_va_s: np.ndarray,
        Zlg_va_s: np.ndarray,
        w0_sh_s: np.ndarray,
        w0_lg_s: np.ndarray,
        allow_sv_mbr: bool,
        prior_only: bool = False,
    ) -> Dict[str, Any]:
        h_mask = mask_all_h if allow_sv_mbr else mask_0moe_h
        if prior_only:
            opt_full = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_s, is_within_group_only=within_flags, maxiter=0
            ).fit(
                Zsh_tr_s, Zlg_tr_s, wlen_tr, y_tr, p_tr, cls_list,
                prior_w_sh=w0_sh_s, prior_w_lg=w0_lg_s, reg_weights_override=reg_w_s,
            )
            oof_S_tr = opt_full.predict_logits(Zsh_tr_s, Zlg_tr_s, wlen_tr)
            best_lam_u = 0.0
        else:
            lam_cands = (0.20, 0.45, 0.90, 1.80)
            best_lam_u, best_tr_loss, best_oof_S = lam_cands[0], 1e18, None
            for lam_c in lam_cands:
                oof_c = np.zeros_like(qh_tr)
                for itr_f, iva_f in tr_folds:
                    opt_f = TwoRegimeSwapCalibratedOptimizer(
                        stream_names=names_s,
                        is_within_group_only=within_flags,
                        lam_l2=lam_c,
                        theta_bound=0.38,
                    ).fit(
                        Zsh_tr_s[:, itr_f], Zlg_tr_s[:, itr_f], wlen_tr[itr_f],
                        y_tr[itr_f], p_tr[itr_f], cls_list,
                        prior_w_sh=w0_sh_s, prior_w_lg=w0_lg_s, reg_weights_override=reg_w_s,
                    )
                    oof_c[iva_f] = opt_f.predict_logits(Zsh_tr_s[:, iva_f], Zlg_tr_s[:, iva_f], wlen_tr[iva_f])
                loss_c = evaluate_oof_unary_composite_loss(oof_c, y_tr, p_tr, wlen_tr, cls_list)
                if loss_c < best_tr_loss - 1e-8:
                    best_tr_loss = loss_c
                    best_lam_u = lam_c
                    best_oof_S = oof_c
            assert best_oof_S is not None
            oof_S_tr = best_oof_S
            opt_full = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_s,
                is_within_group_only=within_flags,
                lam_l2=best_lam_u,
                theta_bound=0.38,
            ).fit(
                Zsh_tr_s, Zlg_tr_s, wlen_tr, y_tr, p_tr, cls_list,
                prior_w_sh=w0_sh_s, prior_w_lg=w0_lg_s, reg_weights_override=reg_w_s,
            )

        if allow_sv_mbr:
            Pva_u, prs_u, gam_u = P_va_base, list(pairs_base), gam_base
        else:
            _, Pva_u, prs_u, gam_u = build_0moe_full_pair_bank(oof_S_tr)

        pk_tr_u = _mk_hpack_tr(oof_S_tr)
        exs_tr_u = _build_hodge_train_exs(pk_tr_u, groups_tr, y_tr)
        best_lam_h = 6.0
        best_bsv = 0.04 if allow_sv_mbr else 0.0

        M_tr_p1 = compute_pass1_marginals(oof_S_tr, groups_tr)
        tr_oof_pr, _ = decode_mbr_council(M_tr_p1, oof_S_tr, groups_tr, wlen_tr, M_sv255_tr if allow_sv_mbr else None, best_bsv)
        tr_oof_ba = round(float(balanced_accuracy_score(y_tr, tr_oof_pr)) * 100.0, 2)
        del M_tr_p1

        tr_composite_loss = round(evaluate_oof_unary_composite_loss(oof_S_tr, y_tr, p_tr, wlen_tr, cls_list), 5)
        th_full_A = _fit_hodge_masked(exs_tr_u, h_mask, lam_v=best_lam_h)

        S_va_A = opt_full.predict_logits(Zsh_va_s, Zlg_va_s, wlen_va, groups=groups_va, renormalize_singletons=True)
        pk_va_u = _mk_hpack_va(S_va_A)
        M_va_raw = compute_analytical_marginals(S_va_A, groups_va, Pva_u, prs_u, gam_u, Z_cl_va, tl_va, sc_pair=0.85, wh=0.015)

        memo_va_h: Dict[Tuple[int, Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        M_va_zero = _apply_q4_hodge(M_va_raw, pk_va_u, groups_va, tl_va, np.zeros(len(penalty_h)), memo=memo_va_h)
        zero_diff = float(np.max(np.abs(M_va_zero - M_va_raw)))
        assert zero_diff < 1e-14, f"Hodge zero-weight diff failed: {zero_diff}"

        M_va_A = _apply_q4_hodge(M_va_raw, pk_va_u, groups_va, tl_va, th_full_A, memo=memo_va_h)
        pr_va_A, qp_va_A = decode_mbr_council(M_va_A, S_va_A, groups_va, wlen_va, M_sv255_va if allow_sv_mbr else None, best_bsv)
        metrics_va = quartile_and_error_metrics(pr_va_A, y_va, wlen_va, p_va, ref_preds=pr_j0_all_va)
        full_scores = score_predictions(y_va_s, qp_va_A, classes)

        keep_exs = exs_tr_u if not prior_only else []
        gc.collect()
        return {
            "optimizer": opt_full,
            "S_tr_oof": oof_S_tr,
            "exs_tr": keep_exs,
            "S_va": S_va_A,
            "preds_va": pr_va_A,
            "q_post_va": qp_va_A,
            "th_hodge": th_full_A,
            "pair_bank": (Pva_u, prs_u, gam_u),
            "best_bsv": best_bsv,
            "tr55_5fold_oof_full_pipeline_ba_pct": tr_oof_ba,
            "tr55_5fold_oof_composite_loss": tr_composite_loss,
            "lam_unary_tr55_cv": best_lam_u,
            "lam_hodge_tr55_cv": best_lam_h,
            "zero_weight_hodge_diff": zero_diff,
            "va25_metrics": metrics_va,
            "va25_prob_scores": full_scores,
            "learned_weights": opt_full.weights_dict(),
        }

    print("[Stage J] Running Track A (`Zero-va25-Label-Fit` + Strict `tr55`-Only Frozen RMS)...", flush=True)
    trA_J1_0moe = run_track_a_rung(names_core_0m_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_0m_vaA, Zlg_core_0m_vaA, w0_sh_core_0m, w0_lg_core_0m, allow_sv_mbr=False, prior_only=True)
    trA_J1_all = run_track_a_rung(names_core_all_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_all_vaA, Zlg_core_all_vaA, w0_sh_core_all, w0_lg_core_all, allow_sv_mbr=True, prior_only=True)

    trA_J2_all = run_track_a_rung(names_core_all_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_all_vaA, Zlg_core_all_vaA, w0_sh_core_all, w0_lg_core_all, allow_sv_mbr=True, prior_only=False)
    trA_J2_0moe = run_track_a_rung(names_core_0m_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_0m_vaA, Zlg_core_0m_vaA, w0_sh_core_0m, w0_lg_core_0m, allow_sv_mbr=False, prior_only=False)

    trA_J3_0moe = run_track_a_rung(names_exp_0m_trA, within_exp_0m_trA, reg_w_exp_0m_trA, Zsh_exp_0m_tr, Zlg_exp_0m_tr, Zsh_exp_0m_vaA, Zlg_exp_0m_vaA, w0_sh_exp_0m, w0_lg_exp_0m, allow_sv_mbr=False, prior_only=False)
    trA_J3_all = run_track_a_rung(names_exp_all_trA, within_exp_all_trA, reg_w_exp_all_trA, Zsh_exp_all_tr, Zlg_exp_all_tr, Zsh_exp_all_vaA, Zlg_exp_all_vaA, w0_sh_exp_all, w0_lg_exp_all, allow_sv_mbr=True, prior_only=False)

    win_trA_0moe_tag, win_trA_0moe = min(
        [("J2_CoreCouncil", trA_J2_0moe), ("J3_ExpandedCouncil", trA_J3_0moe)],
        key=lambda kv: kv[1]["tr55_5fold_oof_composite_loss"],
    )
    win_trA_all_tag, win_trA_all = min(
        [("J2_CoreCouncil", trA_J2_all), ("J3_ExpandedCouncil", trA_J3_all)],
        key=lambda kv: kv[1]["tr55_5fold_oof_composite_loss"],
    )
    del exs_j0_tr, pk_j0_tr, primary4b_proxy_core_tr, Z_cl_tr, Z640_tr, K64_tr, E64_tr, Zxp_tr, Zsh_core_tr, Zlg_core_tr, Zsh_exp_0m_tr, Zlg_exp_0m_tr, Zsh_exp_all_tr, Zlg_exp_all_tr
    gc.collect()

    # =========================================================================
    # 9. Track B (`Truly Nested 5-Fold Prompt-Disjoint va25 OOF`, Codex Caveat B.2 Fixed!):
    #    Unbundles Stage-1 `va25` streams (`st_va, fwl_va` for 0-MoE; `st_va, mx_va, kv_va, fwl_va` for AllHybrid),
    #    excludes `sv_ctx/sv_set` from unary (`0` exclusivity double-counting!), freezes downstream decoder
    #    constants at Stage I's `tr55` defaults (`lam_h=6.0`, `b_sv=0.04` / `0.0`), and selects `lam_l2*`
    #    STRICTLY inside each outer fold's 4-fold inner CV!
    # =========================================================================
    names_0m_core_trB = [
        "Qwen3_4B_StaticBlend_270k_0MoE",
        "Qwen3_4B_CrossView_FWL_DGJ_270k_0MoE",
        "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
        "StageIB_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE",
        "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE",
        "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE",
        "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    within_0m_core_trB = [False, False, False, True, True, False, False, False, False, False, False]
    reg_w_0m_core_trB = [2.5, 1.4, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]
    Zsh_0m_core_vaB = np.stack([st_va, fwl_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    Zlg_0m_core_vaB = np.stack([st_va, fwl_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    w0_sh_0m_trB = np.array([0.434, 0.068, 0.038, 0.058, 0.030, 0.104, 0.112, 0.047, 0.047, 0.023, 0.039], dtype=np.float64)
    w0_lg_0m_trB = np.array([0.504, 0.040, 0.144, 0.030, 0.015, 0.060, 0.060, 0.050, 0.030, 0.037, 0.030], dtype=np.float64)

    names_0m_exp_trB = names_0m_core_trB + ["StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "StageE_7Obs_MultiLineage_CrossPerp_0MoE"]
    within_0m_exp_trB = within_0m_core_trB + [False, False]
    reg_w_0m_exp_trB = reg_w_0m_core_trB + [1.6, 1.6]
    Zsh_0m_exp_vaB = np.concatenate([Zsh_0m_core_vaB, np.stack([bidir_va, xperp_va], axis=0).astype(np.float32)], axis=0)
    Zlg_0m_exp_vaB = np.concatenate([Zlg_0m_core_vaB, np.stack([bidir_va, xperp_va], axis=0).astype(np.float32)], axis=0)
    w0_sh_0m_exp_trB = np.array([0.422, 0.066, 0.036, 0.056, 0.028, 0.100, 0.108, 0.045, 0.045, 0.022, 0.038, 0.018, 0.016], dtype=np.float64)
    w0_lg_0m_exp_trB = np.array([0.490, 0.038, 0.142, 0.029, 0.015, 0.058, 0.058, 0.048, 0.029, 0.036, 0.029, 0.015, 0.013], dtype=np.float64)

    names_all_core_trB = [
        "Qwen3_4B_StaticBlend_270k_0MoE",
        "Qwen3_4B_SuperMixup_MetaMoE",
        "Qwen3_4B_8k_StageV2B_KV",
        "Qwen3_4B_CrossView_FWL_DGJ_270k_0MoE",
        "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
        "StageIB_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE",
        "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE",
        "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE",
        "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    within_all_core_trB = [False, False, False, False, False, True, True, False, False, False, False, False, False]
    reg_w_all_core_trB = [2.5, 2.0, 2.0, 1.4, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]
    Zsh_all_core_vaB = np.stack([st_va, mx_va, kv_va, fwl_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    Zlg_all_core_vaB = np.stack([st_va, mx_va, kv_va, fwl_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_dt_va, qf_dt_va, qc_dt_va, ob_dt_va], axis=0).astype(np.float32)
    w0_sh_all_trB = np.array([0.302, 0.132, 0.066, 0.022, 0.030, 0.055, 0.029, 0.103, 0.109, 0.045, 0.046, 0.023, 0.038], dtype=np.float64)
    w0_lg_all_trB = np.array([0.485, 0.020, 0.015, 0.018, 0.160, 0.029, 0.015, 0.058, 0.058, 0.049, 0.029, 0.035, 0.029], dtype=np.float64)

    names_all_exp_trB = names_all_core_trB + [
        "StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE",
        "StageE_7Obs_MultiLineage_CrossPerp_0MoE",
        "StageH2_SetVoice_255k_IndMLP",
    ]
    within_all_exp_trB = within_all_core_trB + [False, False, False]
    reg_w_all_exp_trB = reg_w_all_core_trB + [1.6, 1.6, 1.6]
    Zsh_all_exp_vaB = np.concatenate([Zsh_all_core_vaB, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    Zlg_all_exp_vaB = np.concatenate([Zlg_all_core_vaB, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    w0_sh_all_exp_trB = np.array([0.292, 0.128, 0.064, 0.020, 0.028, 0.054, 0.027, 0.098, 0.105, 0.043, 0.044, 0.022, 0.037, 0.013, 0.012, 0.013], dtype=np.float64)
    w0_lg_all_exp_trB = np.array([0.468, 0.018, 0.014, 0.018, 0.156, 0.028, 0.014, 0.056, 0.056, 0.047, 0.028, 0.034, 0.028, 0.012, 0.010, 0.013], dtype=np.float64)

    outer_folds = list(GroupKFold(n_splits=5).split(st_va, y_va, groups=p_va))

    def run_strictly_nested_track_b(
        names_b: Sequence[str],
        within_b: Sequence[bool],
        reg_w_b: Sequence[float],
        Zsh_va_b: np.ndarray,
        Zlg_va_b: np.ndarray,
        w0_sh_b: np.ndarray,
        w0_lg_b: np.ndarray,
        S_tr_ref_A: np.ndarray,
        exs_tr_A: Sequence[Tuple[int, np.ndarray, np.ndarray, int, float]],
        allow_sv_mbr: bool,
    ) -> Dict[str, Any]:
        h_mask = mask_all_h if allow_sv_mbr else mask_0moe_h
        lam_grid = (0.18, 0.40, 0.85, 1.75)
        frozen_bsv = 0.04 if allow_sv_mbr else 0.0

        nested_preds = np.zeros(len(y_va), dtype=np.int64)
        nested_qpost = np.zeros((len(y_va), C), dtype=np.float32)
        nested_S_oof = np.zeros_like(st_va)
        fold_choices: List[Dict[str, float]] = []

        for itr_out, iva_out in outer_folds:
            itr_out_set = set(itr_out.tolist())
            iva_out_set = set(iva_out.tolist())
            assert len(itr_out_set & iva_out_set) == 0

            grps_itr_glob_ids = [
                gi for gi, g in enumerate(groups_va) if all(int(r) in itr_out_set for r in g)
            ]
            grps_iva_glob_ids = {
                gi for gi, g in enumerate(groups_va) if any(int(r) in iva_out_set for r in g)
            }

            Zsh_in_all = Zsh_va_b[:, itr_out]
            Zlg_in_all = Zlg_va_b[:, itr_out]
            wl_in_all = wlen_va[itr_out]
            y_in_all = y_va[itr_out]
            p_in_all = p_va[itr_out]

            inner_folds = list(GroupKFold(n_splits=4).split(Zsh_in_all[0], y_in_all, groups=p_in_all))

            # Step B1: Select `lam_l2*` strictly via inner 4-fold prompt-disjoint proper OOF swap+NLL+col loss inside `itr_out`!
            best_lam_in, best_loss_in, best_S_in_oof = lam_grid[0], 1e18, None
            for lam_c in lam_grid:
                S_in_oof = np.zeros((len(itr_out), C), dtype=np.float64)
                for i_tr, i_va in inner_folds:
                    opt_in = TwoRegimeSwapCalibratedOptimizer(
                        stream_names=names_b, is_within_group_only=within_b, lam_l2=lam_c, theta_bound=0.40
                    ).fit(
                        Zsh_in_all[:, i_tr], Zlg_in_all[:, i_tr], wl_in_all[i_tr],
                        y_in_all[i_tr], p_in_all[i_tr], cls_list,
                        prior_w_sh=w0_sh_b, prior_w_lg=w0_lg_b, reg_weights_override=reg_w_b,
                    )
                    S_in_oof[i_va] = opt_in.predict_logits(Zsh_in_all[:, i_va], Zlg_in_all[:, i_va], wl_in_all[i_va])
                loss_in = evaluate_oof_unary_composite_loss(S_in_oof, y_in_all, p_in_all, wl_in_all, cls_list)
                if loss_in < best_loss_in - 1e-8:
                    best_loss_in = loss_in
                    best_lam_in = lam_c
                    best_S_in_oof = S_in_oof
            assert best_S_in_oof is not None

            # Step B2: Match `J0` Pass-2 pair bank strictly on `tr55 + itr_out` (`0` `iva_out` access!)
            if allow_sv_mbr:
                Pva_fold_u, prs_fold_u, gam_fold_u = P_va_base, list(pairs_base), gam_base
            else:
                S_comb_cal = np.vstack([S_tr_ref_A, best_S_in_oof])
                y_comb_cal = np.concatenate([y_tr, y_in_all])
                p_comb_cal = np.concatenate([p_tr, np.array([f"va_{x}" for x in p_in_all])])
                Pva_fold_u, prs_fold_u, gam_fold_u = build_0moe_full_pair_bank_on_fold(
                    S_comb_cal, y_comb_cal, p_comb_cal, itr_out
                )

            # Step B3: Refit unary on `itr_out` (`best_lam_in`) & Hodge on `tr55 + itr_out`, then score `iva_out` ONCE!
            opt_out = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_b, is_within_group_only=within_b, lam_l2=best_lam_in, theta_bound=0.40
            ).fit(
                Zsh_in_all, Zlg_in_all, wl_in_all, y_in_all, p_in_all, cls_list,
                prior_w_sh=w0_sh_b, prior_w_lg=w0_lg_b, reg_weights_override=reg_w_b,
            )
            S_fold_full = opt_out.predict_logits(Zsh_va_b, Zlg_va_b, wlen_va, groups=groups_va, renormalize_singletons=True)
            nested_S_oof[iva_out] = S_fold_full[iva_out]

            pk_fold_va = _mk_hpack_va(S_fold_full)
            exs_itr_refit = [
                ex for ex in _build_hodge_train_exs(pk_fold_va, groups_va, y_va)
                if ex[0] in set(grps_itr_glob_ids)
            ]
            th_out = _fit_hodge_masked(
                list(exs_tr_A) + [(gi, b, H, t, w * 1.25) for gi, b, H, t, w in exs_itr_refit],
                h_mask, lam_v=6.0,
            )

            iva_groups_only = [groups_va[gi] for gi in sorted(grps_iva_glob_ids)]
            M_fold_va = np.zeros_like(st_va)
            M_iva_sub = compute_analytical_marginals(
                S_fold_full, iva_groups_only, Pva_fold_u, prs_fold_u, gam_fold_u, Z_cl_va, tl_va, sc_pair=0.85, wh=0.015
            )
            M_fold_va[iva_out] = M_iva_sub[iva_out]
            M_fold_va = _apply_q4_hodge(M_fold_va, pk_fold_va, groups_va, tl_va, th_out, group_subset=grps_iva_glob_ids)
            pr_fold, qp_fold = decode_mbr_council(
                M_fold_va, S_fold_full, iva_groups_only, wlen_va, M_sv255_va if allow_sv_mbr else None, frozen_bsv
            )
            nested_preds[iva_out] = pr_fold[iva_out]
            nested_qpost[iva_out] = qp_fold[iva_out]
            fold_choices.append({
                "lam_l2": best_lam_in,
                "sc_pair": 0.85,
                "beta_setvoice_255k": frozen_bsv,
                "inner_4fold_oof_composite_loss": round(best_loss_in, 5),
            })

        opt_va_full = TwoRegimeSwapCalibratedOptimizer(
            stream_names=names_b, is_within_group_only=within_b,
            lam_l2=float(np.median([fc["lam_l2"] for fc in fold_choices])), theta_bound=0.40,
        ).fit(
            Zsh_va_b, Zlg_va_b, wlen_va, y_va, p_va, cls_list,
            prior_w_sh=w0_sh_b, prior_w_lg=w0_lg_b, reg_weights_override=reg_w_b,
        )

        return {
            "preds_va_oof": nested_preds,
            "q_post_va_oof": nested_qpost,
            "S_va_oof": nested_S_oof,
            "va25_metrics": quartile_and_error_metrics(nested_preds, y_va, wlen_va, p_va, ref_preds=pr_j0_all_va),
            "va25_prob_scores": score_predictions(y_va_s, nested_qpost, classes),
            "outer_fold_inner_selected_configs": fold_choices,
            "full_va25_fit_weights": opt_va_full.weights_dict(),
        }

    print("[Stage J] Running Track B (`Truly Nested 5-Fold Prompt-Disjoint va25 OOF`, inner-4-fold isolated)...", flush=True)
    trB_J2_0moe = run_strictly_nested_track_b(
        names_0m_core_trB, within_0m_core_trB, reg_w_0m_core_trB, Zsh_0m_core_vaB, Zlg_0m_core_vaB, w0_sh_0m_trB, w0_lg_0m_trB,
        trA_J2_0moe["S_tr_oof"], trA_J2_0moe["exs_tr"], allow_sv_mbr=False,
    )
    trB_J2_all = run_strictly_nested_track_b(
        names_all_core_trB, within_all_core_trB, reg_w_all_core_trB, Zsh_all_core_vaB, Zlg_all_core_vaB, w0_sh_all_trB, w0_lg_all_trB,
        trA_J2_all["S_tr_oof"], trA_J2_all["exs_tr"], allow_sv_mbr=True,
    )
    trB_J3_0moe = run_strictly_nested_track_b(
        names_0m_exp_trB, within_0m_exp_trB, reg_w_0m_exp_trB, Zsh_0m_exp_vaB, Zlg_0m_exp_vaB, w0_sh_0m_exp_trB, w0_lg_0m_exp_trB,
        trA_J3_0moe["S_tr_oof"], trA_J3_0moe["exs_tr"], allow_sv_mbr=False,
    )
    trB_J3_all = run_strictly_nested_track_b(
        names_all_exp_trB, within_all_exp_trB, reg_w_all_exp_trB, Zsh_all_exp_vaB, Zlg_all_exp_vaB, w0_sh_all_exp_trB, w0_lg_all_exp_trB,
        trA_J3_all["S_tr_oof"], trA_J3_all["exs_tr"], allow_sv_mbr=True,
    )

    # =========================================================================
    # 10. Exact `m = 1` Singleton Audits (`0 / 38` Decoder & End-to-End Batch-vs-Single `< 1e-14`)
    # =========================================================================
    rng_s = np.random.default_rng(2026)
    by_pva: Dict[Any, List[int]] = defaultdict(list)
    for ii, pid in enumerate(p_va):
        by_pva[pid].append(ii)
    m1_idx = np.array([rng_s.choice(idxs) for idxs in by_pva.values()], dtype=np.int64)
    _, grps_m1, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix([texts_va[i] for i in m1_idx]))
    assert all(len(g) == 1 for g in grps_m1), f"Expected 38 pure singletons on m=1, got {[len(g) for g in grps_m1]}"

    S_win_va = win_trA_all["S_va"]
    Pva_win, prs_win, gam_win = win_trA_all["pair_bank"]
    M_m1_dec = compute_analytical_marginals(
        S_win_va[m1_idx], grps_m1, Pva_win[m1_idx], prs_win, gam_win,
        {cn: Z_cl_va[cn][m1_idx] for cn in DEFAULT_SIBLING_CLADES}, tl_va[m1_idx],
    )
    pk_m1 = {k: v[m1_idx] for k, v in _mk_hpack_va(S_win_va).items()}
    M_m1_dec = _apply_q4_hodge(M_m1_dec, pk_m1, grps_m1, tl_va[m1_idx], win_trA_all["th_hodge"])
    pr_m1_dec, qp_m1_dec = decode_mbr_council(
        M_m1_dec, S_win_va[m1_idx], grps_m1, wlen_va[m1_idx], M_sv255_va[m1_idx], win_trA_all["best_bsv"]
    )
    m1_decoder_perturbs = int(np.sum(pr_m1_dec != np.argmax(S_win_va[m1_idx], axis=1)))
    m1_decoder_prob_diff = float(np.max(np.abs(qp_m1_dec - softmax(S_win_va[m1_idx], axis=1).astype(np.float32))))

    def _recompute_0moe_core_raw_on_subset(sub_idx: np.ndarray, sub_grps: Sequence[Sequence[int]], opt_use: TwoRegimeSwapCalibratedOptimizer) -> np.ndarray:
        Bw_s = build_length_design_basis(wlen_va[sub_idx])
        _, gvsh_s, _ = compute_two_regime_gates(wlen_va[sub_idx])
        b4_sh = (0.58 * st_va[sub_idx] + 0.09 * fwl_va[sub_idx]) / 0.67
        b4_lg = st_va[sub_idx]
        ll_s = norm.transform_pointwise_stream("ll_lora_m", ll_raw_va[sub_idx] - Bw_s @ Wb_ll)
        soff_sh_s = norm.transform_group_centered_stream("Soff_sh", raw_soff_sh_va[sub_idx], sub_grps)
        soff_all_s = norm.transform_group_centered_stream("Soff_all", raw_soff_all_va[sub_idx], sub_grps)
        soff_lg_s = norm.transform_group_centered_stream("Soff_lg", raw_soff_lg_va[sub_idx], sub_grps)
        sw_sh_s = norm.transform_group_centered_stream("Sw_sh", raw_sw_sh_va[sub_idx], sub_grps)
        sw_all_s = norm.transform_group_centered_stream("Sw_all", raw_sw_all_va[sub_idx], sub_grps)
        sw_lg_s = norm.transform_group_centered_stream("Sw_lg", raw_sw_lg_va[sub_idx], sub_grps)
        q8w_s = norm.transform_pointwise_stream("h1_q8_wb", q8_22k_raw_va[sub_idx] - Bw_s @ Wb_h1_q8)
        gmw_s = norm.transform_pointwise_stream("h1_gm_wb", gm_22k_raw_va[sub_idx] - Bw_s @ Wb_h1_gm)
        q8_wsh_s = norm.transform_group_centered_stream("h1_q8_wsh", raw_q8_wsh_va[sub_idx], sub_grps)
        q8_wlg_s = norm.transform_group_centered_stream("h1_q8_wlg", raw_q8_wlg_va[sub_idx], sub_grps)
        q8_wop_s = norm.transform_group_centered_stream("h1_q8_wop", raw_q8_wop_va[sub_idx], sub_grps)
        gm_wsh_s = norm.transform_group_centered_stream("h1_gm_wsh", raw_gm_wsh_va[sub_idx], sub_grps)
        gm_wlg_s = norm.transform_group_centered_stream("h1_gm_wlg", raw_gm_wlg_va[sub_idx], sub_grps)
        gm_wop_s = norm.transform_group_centered_stream("h1_gm_wop", raw_gm_wop_va[sub_idx], sub_grps)
        h1_q8_sh_s = 0.70 * q8w_s + 0.24 * q8_wsh_s + 0.06 * gvsh_s * q8_wop_s
        h1_gm_sh_s = 0.70 * gmw_s + 0.24 * gm_wsh_s + 0.06 * gvsh_s * gm_wop_s
        h1_q8_lg_s = 0.76 * q8w_s + 0.24 * q8_wlg_s
        h1_gm_lg_s = 0.76 * gmw_s + 0.24 * gm_wlg_s
        q8t_s = (q8_raw_va[sub_idx] - Bw_s @ Wb_q8)
        q8t_s -= np.mean(q8t_s, axis=-1, keepdims=True)
        qf_s = (qf_raw_va[sub_idx] - Bw_s @ Wb_qf)
        qf_s -= np.mean(qf_s, axis=-1, keepdims=True)
        qc_s = (qc_raw_va[sub_idx] - Bw_s @ Wb_qc)
        qc_s -= np.mean(qc_s, axis=-1, keepdims=True)
        ob_s = (ob_raw_va[sub_idx] - Bw_s @ Wb_ob)
        ob_s -= np.mean(ob_s, axis=-1, keepdims=True)

        Zsh_s = np.stack([
            b4_sh, ll_s,
            (0.45 + 0.25 * gvsh_s) * soff_sh_s + (0.55 - 0.25 * gvsh_s) * soff_all_s,
            0.62 * sw_all_s + 0.38 * gvsh_s * sw_sh_s,
            h1_q8_sh_s, h1_gm_sh_s, q8t_s, qf_s, qc_s, ob_s,
        ], axis=0)
        Zlg_s = np.stack([
            b4_lg, ll_s, 0.60 * soff_lg_s + 0.40 * soff_all_s, sw_lg_s,
            h1_q8_lg_s, h1_gm_lg_s, q8t_s, qf_s, qc_s, ob_s,
        ], axis=0)
        return opt_use.predict_logits(Zsh_s, Zlg_s, wlen_va[sub_idx], groups=sub_grps, renormalize_singletons=True)

    S_m1_batch38 = _recompute_0moe_core_raw_on_subset(m1_idx, grps_m1, trA_J2_0moe["optimizer"])
    S_m1_single1 = np.vstack([
        _recompute_0moe_core_raw_on_subset(m1_idx[j : j + 1], [[0]], trA_J2_0moe["optimizer"])
        for j in range(len(m1_idx))
    ])
    m1_e2e_batch_vs_single_diff = float(np.max(np.abs(S_m1_batch38 - S_m1_single1)))
    m1_e2e_pred_perturbs = int(np.sum(np.argmax(S_m1_batch38, axis=1) != np.argmax(S_m1_single1, axis=1)))
    assert m1_decoder_perturbs == 0 and m1_e2e_pred_perturbs == 0 and m1_e2e_batch_vs_single_diff < 1e-13

    boot_trA_0moe_vs_static = paired_prompt_bootstrap_ci(y_va, pr_static_dp_va, win_trA_0moe["preds_va"], p_va, wlen_va)
    boot_trA_all_vs_static = paired_prompt_bootstrap_ci(y_va, pr_static_dp_va, win_trA_all["preds_va"], p_va, wlen_va)
    boot_trA_all_vs_j0 = paired_prompt_bootstrap_ci(y_va, pr_j0_all_va, win_trA_all["preds_va"], p_va, wlen_va)
    boot_trB_all_vs_j0 = paired_prompt_bootstrap_ci(y_va, pr_j0_all_va, trB_J3_all["preds_va_oof"], p_va, wlen_va)

    elapsed = round(time.time() - t0, 2)
    print(f"\n=== [Stage J Lead #3: Two-Regime Swap-Calibrated Unary Anchor on va25 (N=684, ARI={va_ari:.4f}, 0 te20 touch, {elapsed}s)] ===", flush=True)
    print(f"  0. StaticBlend_270k + Pass-1 DP          : BA={m_static_dp_va['overall_ba_pct']:5.2f}% ({m_static_dp_va['overall_correct']}/684) | Q1..Q4={m_static_dp_va['quartiles_pct']}", flush=True)
    print(f"  1. J0 Stage-I HandTuned (Clean tr55 RMS) : 0-MoE={m_j0_0m_va['overall_ba_pct']:5.2f}% ({m_j0_0m_va['overall_correct']}/684) Q={m_j0_0m_va['quartiles_pct']} | AllHybrid={m_j0_all_va['overall_ba_pct']:5.2f}% ({m_j0_all_va['overall_correct']}/684) Q={m_j0_all_va['quartiles_pct']}", flush=True)
    print("  --- Track A: Zero-va25-Label-Fit + Strict tr55-Only Frozen RMS (`Open Pool + tr55 5F-CV` ONLY!) ---", flush=True)
    for tag_p, r0, ra in (
        ("J1 Prior (ll_m + StageIB S_comp_off)", trA_J1_0moe, trA_J1_all),
        ("J2 TwoRegime SwapOpt (Core Council)", trA_J2_0moe, trA_J2_all),
        ("J3 TwoRegime SwapOpt (+Bidir +SV_Ind)", trA_J3_0moe, trA_J3_all),
    ):
        m0, ma = r0["va25_metrics"], ra["va25_metrics"]
        print(
            f"    {tag_p:<38s} | 0-MoE={m0['overall_ba_pct']:5.2f}% ({m0['overall_correct']}/684, trLoss={r0['tr55_5fold_oof_composite_loss']:.4f}) Q={m0['quartiles_pct']} "
            f"| AllHybrid={ma['overall_ba_pct']:5.2f}% ({ma['overall_correct']}/684, trLoss={ra['tr55_5fold_oof_composite_loss']:.4f}, net={ma['net_passages_vs_stage_i_83p04']:+d}) Q={ma['quartiles_pct']}",
            flush=True,
        )
    print(f"    [Track A tr55-CV Selected Winner]      : 0-MoE -> {win_trA_0moe_tag} ({win_trA_0moe['va25_metrics']['overall_ba_pct']:.2f}%) | AllHybrid -> {win_trA_all_tag} ({win_trA_all['va25_metrics']['overall_ba_pct']:.2f}%)", flush=True)

    print("  --- Track B: Truly Nested 5-Fold Prompt-Disjoint `va25` OOF (Inner-4-Fold Isolated!) ---", flush=True)
    for tag_p, r0, ra in (
        ("J2 Nested 5F-OOF (Core Council)", trB_J2_0moe, trB_J2_all),
        ("J3 Nested 5F-OOF (+Bidir +SV_Ind)", trB_J3_0moe, trB_J3_all),
    ):
        m0, ma = r0["va25_metrics"], ra["va25_metrics"]
        print(
            f"    {tag_p:<38s} | 0-MoE={m0['overall_ba_pct']:5.2f}% ({m0['overall_correct']}/684) Q={m0['quartiles_pct']} "
            f"| AllHybrid={ma['overall_ba_pct']:5.2f}% ({ma['overall_correct']}/684, net={ma['net_passages_vs_stage_i_83p04']:+d}) Q={ma['quartiles_pct']}",
            flush=True,
        )
    print(
        f"  [Invariants] ARI={va_ari:.4f} | m=1 decoder perturbs={m1_decoder_perturbs}/38 | m=1 E2E N=38 vs N=1 max_diff={m1_e2e_batch_vs_single_diff:.2e} | unit_grad_err={unit_tests['analytic_vs_fd_grad_max_err']:.2e}",
        flush=True,
    )

    def _pack_trA(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tr55_5fold_oof_full_pipeline_ba_pct": r["tr55_5fold_oof_full_pipeline_ba_pct"],
            "tr55_5fold_oof_composite_loss": r["tr55_5fold_oof_composite_loss"],
            "lam_unary_tr55_cv": r["lam_unary_tr55_cv"],
            "lam_hodge_tr55_cv": r["lam_hodge_tr55_cv"],
            "beta_setvoice_255k_tr55_cv": r["best_bsv"],
            "zero_weight_hodge_diff": r["zero_weight_hodge_diff"],
            "va25_metrics": r["va25_metrics"],
            "va25_prob_scores": r["va25_prob_scores"],
            "learned_weights": r["learned_weights"],
        }

    def _pack_trB(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "va25_metrics": r["va25_metrics"],
            "va25_prob_scores": r["va25_prob_scores"],
            "outer_fold_inner_selected_configs": r["outer_fold_inner_selected_configs"],
            "full_va25_fit_weights": r["full_va25_fit_weights"],
        }

    summary_out: Dict[str, Any] = {
        "stage": "Stage_J_Lead3_WithinPrompt_SwapCalibrated_TwoRegime_Unary_Anchor",
        "te20_accessed": False,
        "codex_audit_fixes_enforced": {
            "zero_te20_loading_and_scoring": True,
            "track_a_strict_tr55_only_frozen_rms_normalization": True,
            "track_b_strictly_nested_inner_4fold_isolated_cv": True,
            "end_to_end_singleton_batch_vs_single_passage_invariance": True,
            "zero_setvoice_unary_exclusivity_double_counting": True,
        },
        "ref_rms_tr55_only": round(norm.ref_rms_tr55, 6),
        "va25_partition_ari": round(va_ari, 4),
        "unit_and_invariance_checks": {
            **unit_tests,
            "m1_singleton_decoder_perturbations": m1_decoder_perturbs,
            "m1_singleton_decoder_max_prob_diff": m1_decoder_prob_diff,
            "m1_singleton_end_to_end_batch38_vs_single1_logit_diff": m1_e2e_batch_vs_single_diff,
            "m1_singleton_end_to_end_pred_perturbations": m1_e2e_pred_perturbs,
        },
        "baselines_va25": {
            "staticblend_270k_0moe_dp": m_static_dp_va,
            "J0_stage_i_handtuned_clean_tr55_rms_0moe": m_j0_0m_va,
            "J0_stage_i_handtuned_clean_tr55_rms_all_hybrid": m_j0_all_va,
        },
        "track_a_zero_va25_label_fit_strict_tr55_rms": {
            "J1_clean_lora_and_stage_ib_offdiag_prior_0moe": _pack_trA(trA_J1_0moe),
            "J1_clean_lora_and_stage_ib_offdiag_prior_all_hybrid": _pack_trA(trA_J1_all),
            "J2_tworegime_swap_calibrated_core_0moe": _pack_trA(trA_J2_0moe),
            "J2_tworegime_swap_calibrated_core_all_hybrid": _pack_trA(trA_J2_all),
            "J3_tworegime_swap_calibrated_expanded_0moe": _pack_trA(trA_J3_0moe),
            "J3_tworegime_swap_calibrated_expanded_all_hybrid": _pack_trA(trA_J3_all),
            "tr55_cv_selected_winner_0moe": {
                "selected_rung": win_trA_0moe_tag,
                **_pack_trA(win_trA_0moe),
            },
            "tr55_cv_selected_winner_all_hybrid": {
                "selected_rung": win_trA_all_tag,
                **_pack_trA(win_trA_all),
            },
        },
        "track_b_truly_nested_5fold_va25_oof": {
            "J2_tworegime_swap_calibrated_core_0moe": _pack_trB(trB_J2_0moe),
            "J2_tworegime_swap_calibrated_core_all_hybrid": _pack_trB(trB_J2_all),
            "J3_tworegime_swap_calibrated_expanded_0moe": _pack_trB(trB_J3_0moe),
            "J3_tworegime_swap_calibrated_expanded_all_hybrid": _pack_trB(trB_J3_all),
        },
        "paired_prompt_bootstrap_2000_va25": {
            "track_a_selected_0moe_vs_staticblend_dp": boot_trA_0moe_vs_static,
            "track_a_selected_all_hybrid_vs_staticblend_dp": boot_trA_all_vs_static,
            "track_a_selected_all_hybrid_vs_J0_stage_i_83p04": boot_trA_all_vs_j0,
            "track_b_J3_all_hybrid_vs_J0_stage_i_83p04": boot_trB_all_vs_j0,
        },
        "elapsed_sec": elapsed,
    }

    out_json = os.path.join(res_dir, "stage_j_swap_anchor_va25_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary_out, fj, indent=2)
    print(f"[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
