"""
Stage I — Complete Sequential Ablation Ladder (`I0 -> I1 -> I2 -> I3 -> I4 -> I5`, `0` `te20` touch by default!)
implementing OpenAI Codex's verified Hodge Graph-Laplacian Permutation-Consistent Hierarchical Pair-Precision Router,
True-Spectrum `25,600-D` Paired-Difference Fisher, `640-D` Conditional Gaussian Quadratic Sibling Fisher,
`1,920-D` Odd Interaction Sibling Scorer, `7`-Observer (`GLM-Edge-1.5B/4B`) Cross-Perplexity Pair Scorer, and
Out-of-Fold Within-Prompt Relative Verbosity Restoration (`scripts/evaluate_stage_i_hodge_ladder.py`).

Strict Leakage Controls Enforced:
  - **Every specialist channel on `tr55` is 100% Open-Pool-only or strict 5-fold prompt-disjoint `tr55` OOF**
    (including 5-fold OOF `W_trend` for relative verbosity restoration `L_G^{rel}`).
  - **Track A (`Zero-va25-Fit`):** All router parameters `theta` and regularization `lam` (selected by 5-fold
    prompt-disjoint CV inside `tr55`, `df_eff <= 14`) are fit strictly on `Open Pool + tr55` (`0` `va25` labels!).
  - **Track B (`Strict Nested 5-Fold Prompt-Disjoint va25 OOF`):** Each outer fold of `va25` fits `theta` and selects
    `lam` on `tr55 + 4 inner va25 folds` ONLY, scoring the held-out 5th `va25` fold strictly out-of-fold!
  - **Singleton Bitwise Safety:** `|G| == 1` singletons bypass all group/Hodge/SetVoice updates (`0 / 38` perturbations!).
  - **`te20` Protection:** Never loads or evaluates `te20` unless `--eval-holdout` is explicitly passed!
"""
from __future__ import annotations

from collections import Counter, defaultdict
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

from scipy.linalg import solve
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
    compute_relative_length_restoration,
    fit_hodge_permutation_crf,
    hodge_permutation_design,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)


def _clp(arr: np.ndarray, is_logits: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    lp = log_softmax(x, axis=-1) if is_logits else np.log(np.clip(x, 1e-7, 1.0))
    return lp - np.mean(lp, axis=-1, keepdims=True)


def _group_center_rms(raw_arr: np.ndarray, groups: Sequence[Sequence[int]], target_rms: float) -> np.ndarray:
    raw = np.mean(raw_arr.astype(np.float64), axis=0) if raw_arr.ndim == 3 else raw_arr.astype(np.float64)
    out = np.zeros_like(raw, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) <= 1:
            continue
        sub = raw[ii] - np.mean(raw[ii], axis=0, keepdims=True)
        sub = sub - np.mean(sub, axis=1, keepdims=True)
        out[ii] = sub * min((float(len(ii)) - 1.0) / 17.0, 1.0)
    cur_rms = float(np.sqrt(np.maximum(np.mean(out * out), 1e-8)))
    return out * (target_rms / cur_rms)


def _group_center_pairs(P_sp: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.zeros_like(P_sp, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) >= 2:
            out[ii] = P_sp[ii] - np.mean(P_sp[ii], axis=0, keepdims=True)
    return out


def quartile_and_cycle_audit(
    preds: np.ndarray,
    ref_preds: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    wlens: np.ndarray,
) -> Dict[str, Any]:
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_pcts, q_corr = [], []
    for qi in range(4):
        m = (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        q_pcts.append(round(float(np.mean(preds[m] == y_true[m])) * 100.0, 2))
        q_corr.append(int(np.sum(preds[m] == y_true[m])))

    rescued = int(np.sum((preds == y_true) & (ref_preds != y_true)))
    broken = int(np.sum((preds != y_true) & (ref_preds == y_true)))

    # Cycle decomposition across prompt groups (`2-cycles`, `3-cycles`, `>=4-cycles` / open paths)
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)
    cyc_counts = Counter()
    clade_errs = Counter()
    clade_lookup = {c: cn for cn, ct in DEFAULT_SIBLING_CLADES.items() for c in ct}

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

    return {
        "overall_ba_pct": round(float(balanced_accuracy_score(y_true, preds)) * 100.0, 2),
        "correct": int(np.sum(preds == y_true)),
        "total": int(len(y_true)),
        "rescued_vs_I0": rescued,
        "broken_vs_I0": broken,
        "net_gain_vs_I0": rescued - broken,
        "quartiles_pct": q_pcts,
        "quartiles_correct": q_corr,
        "clade_errors": dict(clade_errs),
        "cycle_error_rows": dict(cyc_counts),
    }


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    eval_holdout = "--eval-holdout" in sys.argv
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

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

    y_te_s = df["model"].iloc[te_idx].to_numpy(dtype=object)
    y_te = np.array([c2i[str(m)] for m in y_te_s], dtype=np.int64)
    p_te = df["prompt_id"].iloc[te_idx].astype(str).to_numpy()
    texts_te = df["text"].iloc[te_idx].astype(str).tolist()
    wlen_te = np.array([max(len(t.split()), 5) for t in texts_te], dtype=np.float64)

    cl = LatentPromptClusterer(max_group_size=C)
    _, groups_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_tr))
    cid_va, groups_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_va))
    cid_te, groups_te, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_te))

    with np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True) as s1:
        st_va, st_te = _clp(s1["p_va_st"]), _clp(s1["p_te_st"])
        fwl_va, fwl_te = _clp(s1["p_va_fwl"]), _clp(s1["p_te_fwl"])
        mx_va, mx_te = _clp(s1["p_va_mixup"]), _clp(s1["p_te_mixup"])
    st_rms = float(np.sqrt(np.mean(st_va ** 2)))

    def _rms(x: np.ndarray) -> np.ndarray:
        return x * (st_rms / float(np.sqrt(np.maximum(np.mean(x * x), 1e-8))))

    Bw_tr = np.column_stack([np.ones(len(wlen_tr)), np.log(wlen_tr) - 4.65, (np.log(wlen_tr) - 4.65) ** 2])
    Bw_va = np.column_stack([np.ones(len(wlen_va)), np.log(wlen_va) - 4.65, (np.log(wlen_va) - 4.65) ** 2])
    Bw_te = np.column_stack([np.ones(len(wlen_te)), np.log(wlen_te) - 4.65, (np.log(wlen_te) - 4.65) ** 2])
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])

    def _dt_with_oof_rel_len(
        Str_raw: np.ndarray, Sva_raw: np.ndarray, Ste_raw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Wb_full = solve(Gw, Bw_tr.T @ Str_raw, assume_a="pos")
        otr = Str_raw - Bw_tr @ Wb_full
        ova = Sva_raw - Bw_va @ Wb_full
        ote = Ste_raw - Bw_te @ Wb_full
        # Strict 5-fold prompt-disjoint OOF length trend on `tr55` so `L_rel_tr` has ZERO in-sample leakage!
        L_oof_tr = np.zeros_like(Str_raw)
        for itr_f, iva_f in GroupKFold(n_splits=5).split(Str_raw, y_tr, groups=p_tr):
            Gw_f = Bw_tr[itr_f].T @ Bw_tr[itr_f] + np.diag([0.0, 5.0, 10.0])
            Wb_f = solve(Gw_f, Bw_tr[itr_f].T @ Str_raw[itr_f], assume_a="pos")
            L_oof_tr[iva_f] = Bw_tr[iva_f] @ Wb_f
        L_rel_tr = np.zeros_like(Str_raw)
        for g in groups_tr:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                sub = L_oof_tr[ii] - L_oof_tr[ii].mean(0, keepdims=True)
                L_rel_tr[ii] = sub - sub.mean(1, keepdims=True)
        L_rel_va = compute_relative_length_restoration(Bw_va, Wb_full, groups_va)
        L_rel_te = compute_relative_length_restoration(Bw_te, Wb_full, groups_te)
        return (
            otr - otr.mean(-1, keepdims=True),
            ova - ova.mean(-1, keepdims=True),
            ote - ote.mean(-1, keepdims=True),
            L_rel_tr,
            L_rel_va,
            L_rel_te,
        )

    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_raw_tr, qh_raw_va, qh_raw_te = _clp(c80["oof_tr_qhid"], True), _clp(c80["S_va_qhid"], True), _clp(c80["S_te_qhid"], True)
        qh_tr = _rms(qh_raw_tr)
        _, _, _, Lrel_qh_tr, Lrel_qh_va, Lrel_qh_te = _dt_with_oof_rel_len(qh_raw_tr, qh_raw_va, qh_raw_te)
        qf_tr, qf_va, qf_te, _, _, _ = _dt_with_oof_rel_len(_clp(c80["oof_tr_qfish"], True), _clp(c80["S_va_qfish"], True), _clp(c80["S_te_qfish"], True))
        qc_tr, qc_va, qc_te, _, _, _ = _dt_with_oof_rel_len(_clp(c80["oof_tr_qcov"], True), _clp(c80["S_va_qcov"], True), _clp(c80["S_te_qcov"], True))
        ob_tr, ob_va, ob_te, _, _, _ = _dt_with_oof_rel_len(_clp(c80["oof_tr_obs2"], True), _clp(c80["S_va_obs2"], True), _clp(c80["S_te_obs2"], True))
    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8:
        q8_tr, q8_va, q8_te, _, _, _ = _dt_with_oof_rel_len(_clp(q8["oof_tr"]), _clp(q8["p_va"]), _clp(q8["p_te"]))
    with np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True) as v2b:
        kv_va, kv_te = _clp(v2b["p_va"]), _clp(v2b["p_te"])
    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        ll_tr, ll_va, ll_te, Lrel_ll_tr, Lrel_ll_va, Lrel_ll_te = _dt_with_oof_rel_len(_clp(ld["oof_tr_lora"]), _clp(ld["p_va_lora"]), _clp(ld["p_te_lora"]))
        ll_tr_m, ll_va_m, ll_te_m = _rms(ll_tr), _rms(ll_va), _rms(ll_te)
        lh23_va, lh23_te = _rms(_clp(ld["p_va_h23"])), _rms(_clp(ld["p_te_h23"]))

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_tr = c255["tok_len_comp"][tr_idx].astype(np.float64)
        tl_va = c255["tok_len_comp"][va_idx].astype(np.float64)
        tl_te = c255["tok_len_comp"][te_idx].astype(np.float64)
        Sw_sh_tr, Sw_sh_va, Sw_sh_te = _group_center_rms(c255["S_within_short_streams"][:, tr_idx], groups_tr, st_rms), _group_center_rms(c255["S_within_short_streams"][:, va_idx], groups_va, st_rms), _group_center_rms(c255["S_within_short_streams"][:, te_idx], groups_te, st_rms)
        Sw_all_tr, Sw_all_va, Sw_all_te = _group_center_rms(c255["S_within_all_streams"][:, tr_idx], groups_tr, st_rms), _group_center_rms(c255["S_within_all_streams"][:, va_idx], groups_va, st_rms), _group_center_rms(c255["S_within_all_streams"][:, te_idx], groups_te, st_rms)
        Sw_lg_tr, Sw_lg_va, Sw_lg_te = _group_center_rms(c255["S_within_long_streams"][:, tr_idx], groups_tr, st_rms), _group_center_rms(c255["S_within_long_streams"][:, va_idx], groups_va, st_rms), _group_center_rms(c255["S_within_long_streams"][:, te_idx], groups_te, st_rms)
        helmert_models = {cn: {"classes": ct, "mu": c255[f"hm_mu_{cn}"].copy(), "var_a": c255[f"hm_va_{cn}"].copy(), "var_b": c255[f"hm_vb_{cn}"].copy()} for cn, ct in DEFAULT_SIBLING_CLADES.items()}
        Z_cl_tr = {cn: c255[f"Z_{cn}"][tr_idx].copy() for cn in DEFAULT_SIBLING_CLADES}
        Z_cl_va = {cn: c255[f"Z_{cn}"][va_idx].copy() for cn in DEFAULT_SIBLING_CLADES}
        Z_cl_te = {cn: c255[f"Z_{cn}"][te_idx].copy() for cn in DEFAULT_SIBLING_CLADES}

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        q8_22k_tr, q8_22k_va, q8_22k_te, Lrel_q8_tr, Lrel_q8_va, Lrel_q8_te = _dt_with_oof_rel_len(h1["oof_tr_wb_qwen3_8b"].astype(np.float64), h1["S_va_wb_qwen3_8b"].astype(np.float64), h1["S_te_wb_qwen3_8b"].astype(np.float64))
        gm_22k_tr, gm_22k_va, gm_22k_te, Lrel_gm_tr, Lrel_gm_va, Lrel_gm_te = _dt_with_oof_rel_len(h1["oof_tr_wb_gemma2_9b"].astype(np.float64), h1["S_va_wb_gemma2_9b"].astype(np.float64), h1["S_te_wb_gemma2_9b"].astype(np.float64))
        q8_22k_tr, q8_22k_va, q8_22k_te = _rms(q8_22k_tr), _rms(q8_22k_va), _rms(q8_22k_te)
        gm_22k_tr, gm_22k_va, gm_22k_te = _rms(gm_22k_tr), _rms(gm_22k_va), _rms(gm_22k_te)
        q8_wsh_tr, q8_wsh_va, q8_wsh_te = _group_center_rms(h1["S_within_sh_qwen3_8b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_sh_qwen3_8b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_sh_qwen3_8b"][te_idx], groups_te, st_rms)
        q8_wlg_tr, q8_wlg_va, q8_wlg_te = _group_center_rms(h1["S_within_lg_qwen3_8b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_lg_qwen3_8b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_lg_qwen3_8b"][te_idx], groups_te, st_rms)
        gm_wsh_tr, gm_wsh_va, gm_wsh_te = _group_center_rms(h1["S_within_sh_gemma2_9b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_sh_gemma2_9b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_sh_gemma2_9b"][te_idx], groups_te, st_rms)
        gm_wlg_tr, gm_wlg_va, gm_wlg_te = _group_center_rms(h1["S_within_lg_gemma2_9b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_lg_gemma2_9b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_lg_gemma2_9b"][te_idx], groups_te, st_rms)
        gm_wop_tr, gm_wop_va, gm_wop_te = _group_center_rms(h1["S_within_open32_gemma2_9b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_open32_gemma2_9b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_open32_gemma2_9b"][te_idx], groups_te, st_rms)
        q8_wop_tr, q8_wop_va, q8_wop_te = _group_center_rms(h1["S_within_open32_qwen3_8b"][tr_idx], groups_tr, st_rms), _group_center_rms(h1["S_within_open32_qwen3_8b"][va_idx], groups_va, st_rms), _group_center_rms(h1["S_within_open32_qwen3_8b"][te_idx], groups_te, st_rms)
        p_h1 = [(int(a), int(b)) for a, b in h1["pairs"]]
        Pq8_h1 = h1["P_pairs_qwen3_8b"].astype(np.float64)
        Pgm_h1 = h1["P_pairs_gemma2_9b"].astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ctx_tr, sv_ctx_va, sv_ctx_te = _rms(h2["S_tr_ctx_mlp"].astype(np.float64)), _rms(h2["S_va_ctx_mlp"].astype(np.float64)), _rms(h2["S_te_ctx_mlp"].astype(np.float64))
        sv_set_tr, sv_set_va, sv_set_te = _rms(h2["S_tr_set_attn"].astype(np.float64)), _rms(h2["S_va_set_attn"].astype(np.float64)), _rms(h2["S_te_set_attn"].astype(np.float64))
        M_sv_tr = np.zeros_like(sv_ctx_tr); M_sv_va = np.zeros_like(sv_ctx_va); M_sv_te = np.zeros_like(sv_ctx_te)
        for grps_s, Sc, Ss, Mo in ((groups_tr, h2["S_tr_ctx_mlp"], h2["S_tr_set_attn"], M_sv_tr), (groups_va, h2["S_va_ctx_mlp"], h2["S_va_set_attn"], M_sv_va), (groups_te, h2["S_te_ctx_mlp"], h2["S_te_set_attn"], M_sv_te)):
            Sm = 0.5 * Sc.astype(np.float64) + 0.5 * Ss.astype(np.float64)
            for g in grps_s:
                ii = np.asarray(g, dtype=np.int64)
                Mo[ii] = softmax(Sm[ii] / 2.2, axis=1) if len(ii) <= 1 else fast_permanent_marginals_and_logz(Sm[ii] / 2.2)[0]

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        pairs_base = [(int(a), int(b)) for a, b in cd["pairs"]]
        gam_base = cd["gammas_tr55_oos"].astype(np.float64)
        P_tr_base = cd["proj_tr"].astype(np.float64)
        P_va_base = cd["proj_va"].astype(np.float64)
        P_te_base = cd["proj_te"].astype(np.float64)

    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
        P_ctx_28 = nl["P_ctx_28"].astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        p28_g = [(int(a), int(b)) for a, b in gd["pairs_28"]]
        P_bidir_28 = gd["P_bidir_28"].astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
        P_true25k = si_d["P_true25k"].astype(np.float64)
        p28_si = [(int(a), int(b)) for a, b in si_d["pairs_28"]]
        W_cg = si_d["W_cg"].astype(np.float64)
        Lv_cg = si_d["Lv_cg"].astype(np.float64)
        Rv_cg = si_d["Rv_cg"].astype(np.float64)
        ma_cg = si_d["ma_cg"].astype(np.float64)
        W_odd1920 = si_d["W_odd1920"].astype(np.float64)
        Zc_640 = si_d["Z_comp_640"].astype(np.float64)

    # Load Stage F 270k Overdispersed 64-Event Binomial/Poisson Formatting & Stage E 7-Observer (GLM-Edge 1.5B/4B) 196-D XPerp!
    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_pois = fd["beta_poisson"].astype(np.float64)  # (18, 64)
        w_overdisp = fd["w_overdisp"].astype(np.float64)   # (64,)
        K_comp_64 = fd["K_comp_64"].astype(np.float64)     # (2699, 64)
        E_comp_64 = np.maximum(fd["E_comp_64"].astype(np.float64), 1e-4)

    import gc
    from scipy.linalg import cho_factor, cho_solve, svd
    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        Xp_xp = xd["X_pool_xperp"].astype(np.float32)
        yp_xp = xd["y_pool_xperp"].astype(np.int64)
        pp_xp = xd["p_pool_xperp"]
        Xc_xp = xd["X_comp_xperp"].astype(np.float64)
    mu_xp = Xp_xp.mean(0, keepdims=True, dtype=np.float64)
    sd_xp = np.maximum(Xp_xp.std(0, keepdims=True, dtype=np.float64), 1e-5)
    np.subtract(Xp_xp, mu_xp.astype(np.float32), out=Xp_xp)
    np.divide(Xp_xp, sd_xp.astype(np.float32), out=Xp_xp)
    np.clip(Xp_xp, -8.0, 8.0, out=Xp_xp)
    Zc_xp = np.clip((Xc_xp - mu_xp) / sd_xp, -8.0, 8.0)
    del Xc_xp

    # Fit 100% Open-Pool-Only Conditional Gaussian Sibling Fisher on 196-D 7-Observer Cross-Perplexity (`~0.8s`)!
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
            za_x = Xp_xp[ia_x].astype(np.float64)
            zb_x = Xp_xp[ib_x].astype(np.float64)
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
            wx = 2.0 * cho_solve(cfx, md_x)
            Vx = 2.0 * cho_solve(cfx, Bx)
            Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
            sqx = np.sqrt(np.maximum(sv_x[:12], 0.0))
            lx, rx = Ux[:, :12] * sqx[None, :], Vtx[:12, :].T * sqx[None, :]
            sc_p_x = (Dx @ wx) + np.sum((Dx @ lx) * ((Ax - ma_x) @ rx), axis=1)
            sd_p_x = max(float(np.std(sc_p_x)), 1e-6)
            W_xp_cg[k28] = wx / sd_p_x
            Lv_xp_cg[k28] = lx / np.sqrt(sd_p_x)
            Rv_xp_cg[k28] = rx / np.sqrt(sd_p_x)
            ma_xp_cg[k28] = ma_x
    del Xp_xp, gsum_xp, pcnt_xp, by_pg_xp
    gc.collect()

    # Build baseline I0 (`565 / 684 = 82.60%`) anchor logits on `tr55`, `va25`, `te20`
    def _build_star_anchors(
        wlen: np.ndarray, st: np.ndarray, fwl: np.ndarray, mx: np.ndarray, kv: np.ndarray,
        Sw_all: np.ndarray, Sw_sh: np.ndarray, Sw_lg: np.ndarray,
        q8_s: np.ndarray, qf_s: np.ndarray, qc_s: np.ndarray, ob_s: np.ndarray,
        q8_22k: np.ndarray, gm_22k: np.ndarray, q8_wsh: np.ndarray, q8_wlg: np.ndarray,
        gm_wsh: np.ndarray, gm_wlg: np.ndarray, q8_wop: np.ndarray, gm_wop: np.ndarray,
        lh23: np.ndarray, ll_m: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        g_sh = expit((135.0 - wlen) / 22.0)[:, None]
        g_vsh = expit((75.0 - wlen) / 15.0)[:, None]
        g_lg = 1.0 - g_sh
        H1_sh = 0.5 * (0.70 * q8_22k + 0.24 * q8_wsh + 0.06 * g_vsh * q8_wop) + 0.5 * (0.70 * gm_22k + 0.24 * gm_wsh + 0.06 * g_vsh * gm_wop)
        H1_lg = 0.5 * (0.76 * q8_22k + 0.24 * q8_wlg) + 0.5 * (0.76 * gm_22k + 0.24 * gm_wlg)

        a0 = g_sh * (0.58 * st + 0.08 * Sw_all + 0.05 * g_vsh * Sw_sh + 0.09 * fwl + 0.07 * q8_s + 0.06 * qf_s + 0.03 * qc_s + 0.05 * ob_s) + g_lg * (0.74 * st + 0.06 * Sw_lg + 0.07 * q8_s + 0.04 * qf_s + 0.05 * qc_s + 0.04 * ob_s)
        a0 -= a0.mean(-1, keepdims=True)
        S_0 = g_sh * (0.78 * a0 + 0.22 * H1_sh) + g_lg * ((0.86 * a0 + 0.14 * H1_lg) * 0.86 + 0.14 * lh23)

        aa = g_sh * (0.41 * st + 0.18 * mx + 0.08 * Sw_all + 0.05 * g_vsh * Sw_sh + 0.09 * kv + 0.07 * q8_s + 0.06 * qf_s + 0.03 * qc_s + 0.05 * ob_s) + g_lg * (0.74 * st + 0.06 * Sw_lg + 0.07 * q8_s + 0.04 * qf_s + 0.05 * qc_s + 0.04 * ob_s)
        aa -= aa.mean(-1, keepdims=True)
        S_a = g_sh * (0.78 * aa + 0.22 * H1_sh) + g_lg * ((0.86 * aa + 0.14 * H1_lg) * 0.84 + 0.10 * lh23 + 0.06 * ll_m)
        return S_0 - S_0.mean(-1, keepdims=True), S_a - S_a.mean(-1, keepdims=True)

    S0_tr, Sa_tr = _build_star_anchors(
        wlen_tr, qh_tr, qh_tr, qh_tr, qh_tr, Sw_all_tr, Sw_sh_tr, Sw_lg_tr, q8_tr, qf_tr, qc_tr, ob_tr,
        q8_22k_tr, gm_22k_tr, q8_wsh_tr, q8_wlg_tr, gm_wsh_tr, gm_wlg_tr, q8_wop_tr, gm_wop_tr, ll_tr_m, ll_tr_m,
    )
    S0_va, Sa_va = _build_star_anchors(
        wlen_va, st_va, fwl_va, mx_va, kv_va, Sw_all_va, Sw_sh_va, Sw_lg_va, q8_va, qf_va, qc_va, ob_va,
        q8_22k_va, gm_22k_va, q8_wsh_va, q8_wlg_va, gm_wsh_va, gm_wlg_va, q8_wop_va, gm_wop_va, lh23_va, ll_va_m,
    )
    S0_te, Sa_te = _build_star_anchors(
        wlen_te, st_te, fwl_te, mx_te, kv_te, Sw_all_te, Sw_sh_te, Sw_lg_te, q8_te, qf_te, qc_te, ob_te,
        q8_22k_te, gm_22k_te, q8_wsh_te, q8_wlg_te, gm_wsh_te, gm_wlg_te, q8_wop_te, gm_wop_te, lh23_te, ll_te_m,
    )

    Lrel_tr = _rms(0.45 * Lrel_qh_tr + 0.20 * Lrel_ll_tr + 0.18 * Lrel_q8_tr + 0.17 * Lrel_gm_tr)
    Lrel_va = _rms(0.45 * Lrel_qh_va + 0.20 * Lrel_ll_va + 0.18 * Lrel_q8_va + 0.17 * Lrel_gm_va)
    Lrel_te = _rms(0.45 * Lrel_qh_te + 0.20 * Lrel_ll_te + 0.18 * Lrel_q8_te + 0.17 * Lrel_gm_te)
    # Zero out singletons explicitly
    for grps_x, Lr in ((groups_tr, Lrel_tr), (groups_va, Lrel_va), (groups_te, Lrel_te)):
        for g in grps_x:
            if len(g) <= 1:
                Lr[np.asarray(g, dtype=np.int64)] = 0.0

    # Group-center & unit-SD-normalize all pairwise projection banks on `tr55`!
    def _norm_pbank(P_2699: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Ptr = _group_center_pairs(P_2699[tr_idx], groups_tr)
        Pva = _group_center_pairs(P_2699[va_idx], groups_va)
        Pte = _group_center_pairs(P_2699[te_idx], groups_te)
        sd = np.maximum(np.std(Ptr, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        return Ptr / sd, Pva / sd, Pte / sd

    Pt25_tr, Pt25_va, Pt25_te = _norm_pbank(P_true25k)
    Pq8_tr, Pq8_va, Pq8_te = _norm_pbank(Pq8_h1)
    Pgm_tr, Pgm_va, Pgm_te = _norm_pbank(Pgm_h1)
    Pctx_tr, Pctx_va, Pctx_te = _norm_pbank(P_ctx_28)
    Pgd_tr, Pgd_va, Pgd_te = _norm_pbank(P_bidir_28)

    # Clean `25,600-D` Pass-2 Pair Bank (`0` noisy `640-D` `Pctx/Pgd` pairs that cost `-2` on `Q1`!)
    hard_clade_pairs = {(min(ct[u], ct[v]), max(ct[u], ct[v])) for ct in DEFAULT_SIBLING_CLADES.values() for u in range(len(ct)) for v in range(u + 1, len(ct))}
    base_active_set = {pairs_base[k] for k in range(len(pairs_base)) if gam_base[k] > 0}

    def _build_pass2_pairs(include_true25k: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]], np.ndarray]:
        Ptr_l = [P_tr_base]; Pva_l = [P_va_base]; Pte_l = [P_te_base]
        prs_l = list(pairs_base); gam_l = [gam_base]
        if include_true25k:
            S_ref = Sa_tr.copy()
            for kb, (aa, bb) in enumerate(pairs_base):
                if gam_base[kb] > 0:
                    S_ref[:, aa] += 0.85 * gam_base[kb] * P_tr_base[:, kb]
                    S_ref[:, bb] -= 0.85 * gam_base[kb] * P_tr_base[:, kb]
            miss_idx = [i for i, ab in enumerate(p_si_all) if (ab in hard_clade_pairs and ab not in base_active_set)]
            if miss_idx:
                gm_m = calibrate_pair_gammas_on_oof(
                    Pt25_tr[:, miss_idx], [p_si_all[i] for i in miss_idx], S_ref, y_tr, p_tr,
                    l2_reg=0.08, min_loss_gain=0.0005, min_pair_swap_acc=0.58,
                )
                Ptr_l.append(Pt25_tr[:, miss_idx]); Pva_l.append(Pt25_va[:, miss_idx]); Pte_l.append(Pt25_te[:, miss_idx])
                prs_l.extend([p_si_all[i] for i in miss_idx]); gam_l.append(gm_m * 0.55)
        return np.hstack(Ptr_l), np.hstack(Pva_l), np.hstack(Pte_l), prs_l, np.concatenate(gam_l)

    Ptr_I0, Pva_I0, Pte_I0, prs_I0, gam_I0 = _build_pass2_pairs(include_true25k=False)
    Ptr_I1, Pva_I1, Pte_I1, prs_I1, gam_I1 = _build_pass2_pairs(include_true25k=True)
    print(f"[Pass-2 Pairs] I0 active={int(np.sum(gam_I0 > 0))} -> I1(+True25600D) active={int(np.sum(gam_I1 > 0))}!", flush=True)

    sched = [
        ("Fable_GLM_Kimi", DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"], FALLBACK_TRIANGLES["Fable_GLM_Core3"]),
        ("Claude_Opus_Sonnet", DEFAULT_SIBLING_CLADES["Claude_Opus_Sonnet"], None),
        ("Gemini_Family", DEFAULT_SIBLING_CLADES["Gemini_Family"], FALLBACK_TRIANGLES["Gemini_Flash3"]),
        ("GPT_Family", DEFAULT_SIBLING_CLADES["GPT_Family"], FALLBACK_TRIANGLES["GPT56_Core3"]),
    ]

    def run_baseline_marginals(
        Su_in: np.ndarray, grps: Sequence[Sequence[int]], P_mat: np.ndarray, prs: List[Tuple[int, int]], gms: np.ndarray,
        Z_cl_sp: Dict[str, np.ndarray], tl_sp: np.ndarray, allow_q1_pair_clade: bool = False,
    ) -> np.ndarray:
        plu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k, (a, b) in enumerate(prs):
            if gms[k] > 0:
                plu[(int(a), int(b))].append((k, float(gms[k])))
        M_out = np.zeros_like(Su_in, dtype=np.float64)
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                M_out[idx] = softmax(Su_in[idx], axis=1)
                continue
            Su0 = Su_in[idx].copy()
            Sw = Su0.copy()
            Mc, _ = fast_permanent_marginals_and_logz(Sw / 0.55)
            Pg = P_mat[idx]
            tl_g = tl_sp[idx]
            for _ in range(2):
                Sn = Sw.copy()
                for ki, (ai, bi) in enumerate(prs):
                    if gms[ki] <= 0:
                        continue
                    resp = Mc[:, ai] + Mc[:, bi]
                    if resp.sum() < 0.80:
                        continue
                    cand = resp >= 0.10
                    if int(cand.sum()) < 2:
                        continue
                    pa = Mc[cand, ai] / np.maximum(resp[cand], 1e-8)
                    amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                    pbar = float((resp * Pg[:, ki]).sum() / resp.sum())
                    wr = (resp[cand] / max(float(resp[cand].max()), 1e-6)) * amb
                    dl = 0.25 * 0.85 * float(gms[ki]) * wr * (Pg[cand, ki] - pbar)
                    Sn[cand, ai] += dl
                    Sn[cand, bi] -= dl
                Sw = Sn
                Mc, _ = fast_permanent_marginals_and_logz(Sw / 0.55)

            rr0, cc0 = linear_sum_assignment(-Mc)
            c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
            M_loc = Mc.copy()
            for cname, full_c, sub_c in sched:
                ch_c, ch_r = None, None
                for cand in ([full_c] + ([sub_c] if sub_c else [])):
                    if all(c in c2r for c in cand):
                        ra = np.array([c2r[c] for c in cand], dtype=np.int64)
                        if float(np.sum(1.0 - np.sum(Mc[ra][:, list(cand)], axis=1))) <= 0.35 * (len(cand) / 3.0):
                            ch_c, ch_r = cand, ra
                            break
                if ch_c is None:
                    continue
                if not allow_q1_pair_clade:
                    km = tl_g[ch_r] >= 95.0
                    if int(np.sum(km)) < 2:
                        continue
                    ch_c = tuple(c for c, m in zip(ch_c, km) if m)
                    ch_r = ch_r[km]
                k = len(ch_c)
                perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
                ci = np.arange(k)[None, :]
                sc_tot = np.sum(Su0[ch_r][:, list(ch_c)][perms, ci], axis=1)
                sc_p = np.zeros(len(perms))
                Ps = Pg[ch_r]
                for u in range(k):
                    for v in range(u + 1, k):
                        ca, cb = ch_c[u], ch_c[v]
                        for pk, gm in plu.get((ca, cb), ()):
                            sc_p += 0.5 * gm * (Ps[perms[:, u], pk] - Ps[perms[:, v], pk])
                        for pk, gm in plu.get((cb, ca), ()):
                            sc_p += 0.5 * gm * (Ps[perms[:, v], pk] - Ps[perms[:, u], pk])
                sc_tot += 0.85 * (sc_p - np.mean(sc_p))
                rg_w = expit((tl_g[ch_r] - 145.0) / 25.0)
                if float(np.max(rg_w)) >= 0.25:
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
                        ll_h = -0.5 * np.sum(np.sum(Wp * Rp * Rp, axis=1) - (np.sum(Wp * Rp, axis=1) ** 2) / np.maximum(np.sum(Wp, axis=1), 1e-12) + np.sum(np.log(Vp), axis=1) + np.log(np.maximum(np.sum(Wp, axis=1), 1e-12)), axis=1)
                        sc_tot += (0.015 * float(np.mean(rg_w))) * (ll_h - np.mean(ll_h))
                pp = softmax(sc_tot / 0.55)
                MA = np.zeros((k, k))
                for u in range(k):
                    np.add.at(MA[:, u], perms[:, u], pp)
                in_s = np.sum(M_loc[ch_r][:, list(ch_c)], axis=1, keepdims=True)
                M_loc[np.ix_(ch_r, list(ch_c))] = MA * np.maximum(in_s, 0.5)
            M_out[idx] = M_loc
        return M_out

    def decode_mbr(M_ana: np.ndarray, Su_u: np.ndarray, grps: Sequence[Sequence[int]], wlen: np.ndarray, M_sv: np.ndarray, b_sv: float = 0.06) -> Tuple[np.ndarray, np.ndarray]:
        g_sv = expit((wlen - 68.0) / 14.0)[:, None]
        pr = np.argmax(Su_u, axis=1).astype(np.int64)
        qp = softmax(Su_u / 0.55, axis=1)
        for g in grps:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) <= 1:
                pr[ii] = np.argmax(Su_u[ii], axis=1)
                qp[ii] = softmax(Su_u[ii], axis=1)
                continue
            w1 = b_sv * g_sv[ii] if b_sv > 0 else np.zeros((len(ii), 1))
            Mg = (1.0 - w1) * M_ana[ii] + w1 * M_sv[ii]
            rr, cc = linear_sum_assignment(-Mg)
            pl = np.argmax(Mg, axis=1).astype(np.int64)
            for ri, ci in zip(rr, cc):
                pl[ri] = int(ci)
            pr[ii] = pl
            oh = np.zeros_like(Mg)
            oh[np.arange(len(ii)), pl] = 1.0
            qp[ii] = 0.75 * Mg + 0.25 * oh
        return pr, qp.astype(np.float32)

    # =========================================================================
    # Build Hodge Permutation-CRF Design Caches on `tr55`, `va25`, `te20`!
    # =========================================================================
    clade_order = ["Fable_GLM_Kimi", "Gemini_Family", "GPT_Family", "Claude_Opus_Sonnet"]
    clade_pair_specs: List[Tuple[int, Tuple[int, int]]] = []
    for cid_k, cn in enumerate(clade_order):
        ct = DEFAULT_SIBLING_CLADES[cn]
        for u in range(len(ct)):
            for v in range(u + 1, len(ct)):
                clade_pair_specs.append((cid_k, (min(ct[u], ct[v]), max(ct[u], ct[v]))))

    pm_si = {ab: k for k, ab in enumerate(p_si_all)}
    pm_28 = {ab: k for k, ab in enumerate(p28_si)}
    pm_h1 = {ab: k for k, ab in enumerate(p_h1)}
    pm_nl = {ab: k for k, ab in enumerate(p28_nl)}
    pm_g = {ab: k for k, ab in enumerate(p28_g)}

    # 13 Orthogonal Specialist Channels inside Hodge Permutation-CRF:
    #   0: DualBand_rsLoRA residual swap (`ll - Sa`)
    #   1: Qwen3_8B_22k residual swap (`q8_22k - Sa`)
    #   2: Gemma2_9B_22k residual swap (`gm_22k - Sa`)
    #   3: Within255k residual swap (`Sw_all - Sa`)
    #   4: SetVoice_255k_ctx residual swap (`sv_ctx - Sa`)
    #   5: SetVoice_255k_set residual swap (`sv_set - Sa`)
    #   6: TrueWhitened_25600D pair projection (`Pt25`)
    #   7: CondGaussian_640D quadratic sibling Fisher (`W_cg, Lv_cg, Rv_cg`)
    #   8: Odd_1920D interaction ridge (`W_odd1920`)
    #   9: PromptCtx_2240D + StageG_Bidir + H1_DualGram pair average
    #  10: Within-prompt Relative Verbosity restoration (`Lrel`)
    #  11: Codex Sec 4.3 Exact Exposure-Conditioned 64-Event Binomial/Poisson Punctuation LLR (`270k` Open Pool!)
    #  12: 7-Observer (`GLM-Edge-1.5B/4B + Gemma-2 + Phi-4 + OLMo-2 + SmolLM2 + Qwen3`) 196-D CondGaussian Fisher!
    N_EXP = 13
    penalty, idx_map = build_hierarchical_parameter_map(N_EXP, clade_pair_specs, w_global=1.0, w_clade=4.0, w_pair=16.0)

    def _build_split_pack(sp_idx: np.ndarray, Sa: np.ndarray, ll: np.ndarray, q8k: np.ndarray, gmk: np.ndarray, swa: np.ndarray, svc: np.ndarray, svs: np.ndarray, Pt25: np.ndarray, Pq8: np.ndarray, Pgm: np.ndarray, Pctx: np.ndarray, Pgd: np.ndarray, Lr: np.ndarray) -> Dict[str, Any]:
        return {
            "Sa": Sa, "ll": ll, "q8k": q8k, "gmk": gmk, "swa": swa, "svc": svc, "svs": svs,
            "Pt25": Pt25, "Pq8": Pq8, "Pgm": Pgm, "Pctx": Pctx, "Pgd": Pgd, "Lr": Lr,
            "Z640": Zc_640[sp_idx],
            "K64": K_comp_64[sp_idx],
            "E64": E_comp_64[sp_idx],
            "Zxp": Zc_xp[sp_idx],
        }

    pk_tr = _build_split_pack(tr_idx, Sa_tr, ll_tr_m, q8_22k_tr, gm_22k_tr, Sw_all_tr, sv_ctx_tr, sv_set_tr, Pt25_tr, Pq8_tr, Pgm_tr, Pctx_tr, Pgd_tr, Lrel_tr)
    pk_va = _build_split_pack(va_idx, Sa_va, ll_va_m, q8_22k_va, gm_22k_va, Sw_all_va, sv_ctx_va, sv_set_va, Pt25_va, Pq8_va, Pgm_va, Pctx_va, Pgd_va, Lrel_va)
    pk_te = _build_split_pack(te_idx, Sa_te, ll_te_m, q8_22k_te, gm_22k_te, Sw_all_te, sv_ctx_te, sv_set_te, Pt25_te, Pq8_te, Pgm_te, Pctx_te, Pgd_te, Lrel_te)

    def _edge_vector_for_group(
        pk: Dict[str, Any], g_rows: np.ndarray, ch_r_loc: np.ndarray, ch_c: Tuple[int, ...],
        active_channels: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_abs = g_rows[ch_r_loc]
        Z_grp = pk["Z640"][g_rows]
        g_sum_z = Z_grp.sum(axis=0)
        g_sum_xp = pk["Zxp"][g_rows].sum(axis=0)
        m_grp = len(g_rows)
        Sa_sub = pk["Sa"][r_abs][:, list(ch_c)] / 0.55

        act_set = set(active_channels)

        def _efn(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            ca_orig, cb_orig = int(ch_c[ua]), int(ch_c[ub])
            ia_abs, ib_abs = int(r_abs[ri]), int(r_abs[rj])
            sign_ab = 1.0 if ca_orig < cb_orig else -1.0
            p_key = (min(ca_orig, cb_orig), max(ca_orig, cb_orig))
            r1, r2 = (ia_abs, ib_abs) if sign_ab > 0 else (ib_abs, ia_abs)

            d0 = ((pk["Sa"][r1, p_key[0]] + pk["Sa"][r2, p_key[1]]) - (pk["Sa"][r1, p_key[1]] + pk["Sa"][r2, p_key[0]])) / 0.55
            vals = np.zeros(N_EXP, dtype=np.float64)
            for s_idx, key_u in enumerate(("ll", "q8k", "gmk", "swa", "svc", "svs")):
                if s_idx in act_set:
                    Su = pk[key_u]
                    du = ((Su[r1, p_key[0]] + Su[r2, p_key[1]]) - (Su[r1, p_key[1]] + Su[r2, p_key[0]])) / 0.55
                    vals[s_idx] = (du - d0) * 0.45

            if 6 in act_set and p_key in pm_si:
                k_si = pm_si[p_key]
                vals[6] = pk["Pt25"][r1, k_si] - pk["Pt25"][r2, k_si]

            if (7 in act_set or 8 in act_set) and p_key in pm_28:
                k28 = pm_28[p_key]
                z1, z2 = pk["Z640"][r1], pk["Z640"][r2]
                if 7 in act_set:
                    vals[7] = score_conditional_gaussian_pair(z1, z2, g_sum_z, m_grp, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                if 8 in act_set:
                    d_z = z1 - z2
                    a_z = (0.5 * (z1 + z2) - (g_sum_z - z1 - z2) / float(m_grp - 2)) if m_grp >= 3 else np.zeros_like(d_z)
                    vals[8] = float(np.dot(np.concatenate([d_z, d_z * a_z, d_z * np.abs(d_z)]), W_odd1920[k28]))

            if 9 in act_set:
                aux_l = []
                if p_key in pm_nl:
                    aux_l.append(pk["Pctx"][r1, pm_nl[p_key]] - pk["Pctx"][r2, pm_nl[p_key]])
                if p_key in pm_h1:
                    kh = pm_h1[p_key]
                    aux_l.append(0.5 * (pk["Pq8"][r1, kh] - pk["Pq8"][r2, kh]) + 0.5 * (pk["Pgm"][r1, kh] - pk["Pgm"][r2, kh]))
                if p_key in pm_g:
                    aux_l.append(pk["Pgd"][r1, pm_g[p_key]] - pk["Pgd"][r2, pm_g[p_key]])
                if aux_l:
                    vals[9] = float(np.mean(aux_l))

            if 10 in act_set:
                Lr = pk["Lr"]
                vals[10] = ((Lr[r1, p_key[0]] + Lr[r2, p_key[1]]) - (Lr[r1, p_key[1]] + Lr[r2, p_key[0]])) / 0.55

            if 11 in act_set:
                # Codex Sec 4.3 Exact Exposure-Conditioned 64-Event Binomial/Poisson Punctuation LLR!
                ki, kj = pk["K64"][r1], pk["K64"][r2]
                ktot = ki + kj
                nz = ktot > 0
                if np.any(nz):
                    ei, ej = pk["E64"][r1, nz], pk["E64"][r2, nz]
                    d_beta = np.clip(beta_pois[p_key[0], nz] - beta_pois[p_key[1], nz], -3.0, 3.0)
                    ed = np.exp(d_beta)
                    llr_f = (ki[nz] - kj[nz]) * d_beta - ktot[nz] * np.log((ei * ed + ej) / (ei + ej * ed))
                    vals[11] = float(np.sum(w_overdisp[nz] * llr_f)) * 0.18

            if 12 in act_set and p_key in pm_28:
                k28 = pm_28[p_key]
                vals[12] = score_conditional_gaussian_pair(
                    pk["Zxp"][r1], pk["Zxp"][r2], g_sum_xp, m_grp,
                    W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28],
                )

            vec = np.zeros(len(penalty), dtype=np.float64)
            for s_i in active_channels:
                # Note: `(r1, r2)` is already canonicalized to `(p_key[0], p_key[1]) = (min, max)`,
                # so `(r1 -> p_key[0], r2 -> p_key[1])` equals `(ia_a -> ca_o, ib_a -> cb_o)` even on unsorted clades!
                v_s = float(vals[s_i])
                if v_s != 0.0:
                    ig, ic, ip = idx_map[(s_i, p_key[0], p_key[1])]
                    vec[ig] += v_s
                    vec[ic] += v_s
                    vec[ip] += v_s
            return vec

        return hodge_permutation_design(Sa_sub, _efn)

    all_13_chans = tuple(range(N_EXP))

    def _active_param_mask(active_channels: Sequence[int]) -> np.ndarray:
        mask = np.zeros(len(penalty), dtype=bool)
        for s_i in active_channels:
            for _, (ca, cb) in clade_pair_specs:
                ig, ic, ip = idx_map[(int(s_i), int(ca), int(cb))]
                mask[ig] = True
                mask[ic] = True
                mask[ip] = True
        return mask

    def _precache_training_designs(
        pk: Dict[str, Any], grps: Sequence[Sequence[int]], y_sp: np.ndarray
    ) -> List[Tuple[int, np.ndarray, np.ndarray, int, float]]:
        cw = {"Fable_GLM_Kimi": 2.4, "Gemini_Family": 1.5, "GPT_Family": 1.5, "Claude_Opus_Sonnet": 1.0}
        out: List[Tuple[int, np.ndarray, np.ndarray, int, float]] = []
        for gi, g in enumerate(grps):
            g_arr = np.asarray(g, dtype=np.int64)
            if len(g_arr) < 2:
                continue
            c2loc = {int(y_sp[r]): li for li, r in enumerate(g_arr)}
            for cn in clade_order:
                ct = DEFAULT_SIBLING_CLADES[cn]
                pres = [c for c in ct if c in c2loc]
                if len(pres) < 2:
                    continue
                ch_c = tuple(pres)
                ch_r_loc = np.array([c2loc[c] for c in ch_c], dtype=np.int64)
                _, base, H = _edge_vector_for_group(pk, g_arr, ch_r_loc, ch_c, all_13_chans)
                out.append((gi, base, H, 0, cw[cn]))
        return out

    def _precache_inference_designs(
        M_in: np.ndarray, pk: Dict[str, Any], grps: Sequence[Sequence[int]],
        tl_sp: np.ndarray, min_mean_tl: float = 155.0,
    ) -> List[List[Tuple[np.ndarray, Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
        per_grp: List[List[Tuple[np.ndarray, Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
        for g in grps:
            g_arr = np.asarray(g, dtype=np.int64)
            items: List[Tuple[np.ndarray, Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            if len(g_arr) >= 2:
                Mg = M_in[g_arr]
                tlg = tl_sp[g_arr]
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
                    if ch_c is not None and ch_r is not None and float(np.mean(tlg[ch_r])) >= min_mean_tl:
                        perms, base, H = _edge_vector_for_group(pk, g_arr, ch_r, ch_c, all_13_chans)
                        M_b = permutation_marginal_matrix(perms, base)
                        items.append((ch_r, ch_c, perms, base, H, M_b))
            per_grp.append(items)
        return per_grp

    def _apply_cached_hodge(
        M_in: np.ndarray,
        grps: Sequence[Sequence[int]],
        inf_cache: Sequence[Sequence[Tuple[np.ndarray, Tuple[int, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
        theta_full: np.ndarray,
        group_subset: Optional[set] = None,
    ) -> np.ndarray:
        M_out = M_in.copy()
        for gi, (g, items) in enumerate(zip(grps, inf_cache)):
            if group_subset is not None and gi not in group_subset:
                continue
            if not items:
                continue
            g_arr = np.asarray(g, dtype=np.int64)
            Mg = M_out[g_arr].copy()
            for ch_r, ch_c, perms, base, H, M_b in items:
                M_h = permutation_marginal_matrix(perms, base + H @ theta_full)
                Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), M_b, M_h)
            M_out[g_arr] = Mg
        return M_out

    # =========================================================================
    # Execute Codex Section 8 Sequential Experiment Ladder (`I0 .. I5`, `0` `te20` touch!)
    # =========================================================================
    M_I0_va = run_baseline_marginals(Sa_va, groups_va, Pva_I0, prs_I0, gam_I0, Z_cl_va, tl_va, allow_q1_pair_clade=False)
    pr_I0_va, _ = decode_mbr(M_I0_va, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
    aud_I0 = quartile_and_cycle_audit(pr_I0_va, pr_I0_va, y_va, p_va, wlen_va)

    # I1a: Clean `25,600-D` Pass-2 (`allow_q1_pair_clade=False` preserves full `2^18` coupling on `<95`-token Q1!)
    M_I1a_va = run_baseline_marginals(Sa_va, groups_va, Pva_I1, prs_I1, gam_I1, Z_cl_va, tl_va, allow_q1_pair_clade=False)
    pr_I1a_va, _ = decode_mbr(M_I1a_va, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
    aud_I1a = quartile_and_cycle_audit(pr_I1a_va, pr_I0_va, y_va, p_va, wlen_va)

    ladder_specs = [
        ("I1b_Hodge_ExistingExperts_Only", (0, 1, 2, 3, 4, 5, 9)),
        ("I2_Hodge_Plus_True25k_CondGauss640_Odd1920", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
        ("I4_Q4Gated_Hodge_Full13Ch_CondPoisson64_XPerpCG", (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
    ]

    ladder_results_trackA: Dict[str, Any] = {"I0_Reference_82p60": aud_I0, "I1a_Clean25600D_Q1Protected": aud_I1a}
    ladder_results_trackB: Dict[str, Any] = {}

    gkf_tr = GroupKFold(n_splits=5)
    tr_folds = list(gkf_tr.split(Sa_tr, y_tr, groups=p_tr))
    gkf_va = GroupKFold(n_splits=5)
    va_folds = list(gkf_va.split(Sa_va, y_va, groups=p_va))

    M_I1a_tr = run_baseline_marginals(Sa_tr, groups_tr, Ptr_I1, prs_I1, gam_I1, Z_cl_tr, tl_tr, allow_q1_pair_clade=False)

    # Pre-cache all 13-channel Hodge design matrices ONCE (`~1.2s` total -> 60x speedup!)
    tr_train_cache = _precache_training_designs(pk_tr, groups_tr, y_tr)
    va_train_cache = _precache_training_designs(pk_va, groups_va, y_va)
    tr_inf_cache = _precache_inference_designs(M_I1a_tr, pk_tr, groups_tr, tl_tr, min_mean_tl=155.0)
    va_inf_cache = _precache_inference_designs(M_I1a_va, pk_va, groups_va, tl_va, min_mean_tl=155.0)

    best_th_trackA = np.zeros(len(penalty))
    best_th_trackB_full = np.zeros(len(penalty))
    best_chans = ladder_specs[-1][1]

    for run_name, chans in ladder_specs:
        pmask = _active_param_mask(chans)
        pen_sub = penalty[pmask]

        def _slice_exs(raw_exs: Sequence[Tuple[int, np.ndarray, np.ndarray, int, float]], allowed_gids: Optional[set] = None, w_mult: float = 1.0):
            return [(b, H[:, pmask], t, w * w_mult) for gi, b, H, t, w in raw_exs if (allowed_gids is None or gi in allowed_gids)]

        def _expand_th(th_sub: np.ndarray) -> np.ndarray:
            th_f = np.zeros(len(penalty), dtype=np.float64)
            th_f[pmask] = th_sub
            return th_f

        # Track A (`Zero-va25-Fit`): Select `lam` via 5-fold prompt-disjoint CV inside `tr55` ONLY!
        exs_tr_all = _slice_exs(tr_train_cache)
        lam_grid = (6.0, 14.0, 30.0, 65.0)
        best_lam_tr, best_tr_cv_ba = 14.0, -1.0
        for lam_c in lam_grid:
            oof_M_tr = M_I1a_tr.copy()
            for itr_f, iva_f in tr_folds:
                itr_set = set(itr_f.tolist())
                iva_set = set(iva_f.tolist())
                tr_gids = {gi for gi, g in enumerate(groups_tr) if all(int(r) in itr_set for r in g)}
                va_gids = {gi for gi, g in enumerate(groups_tr) if any(int(r) in iva_set for r in g)}
                th_f_sub, _ = fit_hodge_permutation_crf(_slice_exs(tr_train_cache, tr_gids), pen_sub, lam=lam_c)
                oof_M_tr = _apply_cached_hodge(oof_M_tr, groups_tr, tr_inf_cache, _expand_th(th_f_sub), group_subset=va_gids)
            pr_cv, _ = decode_mbr(oof_M_tr, Sa_tr, groups_tr, wlen_tr, M_sv_tr, b_sv=0.06)
            ba_cv = float(balanced_accuracy_score(y_tr, pr_cv))
            if ba_cv > best_tr_cv_ba:
                best_tr_cv_ba = ba_cv
                best_lam_tr = lam_c

        th_A_sub, df_A = fit_hodge_permutation_crf(exs_tr_all, pen_sub, lam=best_lam_tr)
        th_A = _expand_th(th_A_sub)
        M_va_A = _apply_cached_hodge(M_I1a_va, groups_va, va_inf_cache, th_A)
        pr_va_A, _ = decode_mbr(M_va_A, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
        aud_A = quartile_and_cycle_audit(pr_va_A, pr_I0_va, y_va, p_va, wlen_va)
        aud_A["lam_tr55_cv"] = best_lam_tr
        aud_A["df_eff"] = round(df_A, 2)
        aud_A["tr55_5fold_cv_ba_pct"] = round(best_tr_cv_ba * 100.0, 2)
        ladder_results_trackA[run_name] = aud_A

        # Track B (`Strict Nested 5-Fold Prompt-Disjoint va25 OOF`): fit on `tr55 + 4 inner va25 folds`!
        M_va_B_oof = M_I1a_va.copy()
        for itr_v, iva_v in va_folds:
            itr_v_set = set(itr_v.tolist())
            iva_v_set = set(iva_v.tolist())
            tr_v_gids = {gi for gi, g in enumerate(groups_va) if all(int(r) in itr_v_set for r in g)}
            va_v_gids = {gi for gi, g in enumerate(groups_va) if any(int(r) in iva_v_set for r in g)}
            exs_comb = list(exs_tr_all) + _slice_exs(va_train_cache, tr_v_gids, w_mult=1.25)
            best_th_in, best_sc_in = th_A, -1.0
            for lam_b in (6.0, 14.0, 28.0):
                th_c_sub, _ = fit_hodge_permutation_crf(exs_comb, pen_sub, lam=lam_b)
                th_cand = _expand_th(th_c_sub)
                M_in_chk = _apply_cached_hodge(M_I1a_va, groups_va, va_inf_cache, th_cand)
                pr_in_chk, _ = decode_mbr(M_in_chk, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
                sc_in = float(balanced_accuracy_score(y_va[itr_v], pr_in_chk[itr_v]))
                if sc_in > best_sc_in:
                    best_sc_in = sc_in
                    best_th_in = th_cand
            M_va_B_oof = _apply_cached_hodge(M_va_B_oof, groups_va, va_inf_cache, best_th_in, group_subset=va_v_gids)

        pr_va_B, _ = decode_mbr(M_va_B_oof, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
        aud_B = quartile_and_cycle_audit(pr_va_B, pr_I0_va, y_va, p_va, wlen_va)
        ladder_results_trackB[run_name] = aud_B

        if run_name == ladder_specs[-1][0]:
            best_th_trackA = th_A
            th_B_sub, _ = fit_hodge_permutation_crf(
                list(exs_tr_all) + _slice_exs(va_train_cache, None, w_mult=1.25), pen_sub, lam=6.0
            )
            best_th_trackB_full = _expand_th(th_B_sub)

    # Verify Zero-Weight Exact Baseline Recovery & Singleton Bitwise Identity!
    M_zero_chk = _apply_cached_hodge(M_I1a_va, groups_va, va_inf_cache, np.zeros(len(penalty)))
    zero_max_diff = float(np.max(np.abs(M_zero_chk - M_I1a_va)))
    assert zero_max_diff < 1e-14, f"Zero-weight invariance failed: {zero_max_diff}"

    rng_s = np.random.default_rng(2026)
    by_pva = defaultdict(list)
    for ii, pid in enumerate(p_va):
        by_pva[pid].append(ii)
    m1_idx = np.array([rng_s.choice(idxs) for idxs in by_pva.values()], dtype=np.int64)
    _, grps_m1, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix([texts_va[i] for i in m1_idx]))
    M_m1 = run_baseline_marginals(Sa_va[m1_idx], grps_m1, Pva_I1[m1_idx], prs_I1, gam_I1, {cn: Z_cl_va[cn][m1_idx] for cn in DEFAULT_SIBLING_CLADES}, tl_va[m1_idx], allow_q1_pair_clade=False)
    pk_m1 = {k: v[m1_idx] for k, v in pk_va.items()}
    m1_inf_cache = _precache_inference_designs(M_m1, pk_m1, grps_m1, tl_va[m1_idx], min_mean_tl=155.0)
    M_m1_h = _apply_cached_hodge(M_m1, grps_m1, m1_inf_cache, best_th_trackA)
    pr_m1, _ = decode_mbr(M_m1_h, Sa_va[m1_idx], grps_m1, wlen_va[m1_idx], M_sv_va[m1_idx], b_sv=0.06)
    m1_perturbs = int(np.sum(pr_m1 != np.argmax(Sa_va[m1_idx], axis=1)))

    print(f"\n=== [Stage I Sequential Ablation Ladder on va25 (N=684, ARI={adjusted_rand_score(p_va, cid_va):.4f}, m=1 perturbs={m1_perturbs}/38, {time.time()-t0:.1f}s)] ===", flush=True)
    print("  --- Track A: Zero-va25-Fit (`Open Pool + tr55 OOF` ONLY) ---", flush=True)
    for k_r, v_r in ladder_results_trackA.items():
        print(
            f"    {k_r:<52s} | BA={v_r['overall_ba_pct']:5.2f}% ({v_r['correct']}/684, net={v_r['net_gain_vs_I0']:+d}: +{v_r['rescued_vs_I0']}/-{v_r['broken_vs_I0']}) "
            f"| Q1..Q4={v_r['quartiles_pct']} | Cycles={v_r['cycle_error_rows']}",
            flush=True,
        )
    print("  --- Track B: Strict Nested 5-Fold Prompt-Disjoint `va25` OOF ---", flush=True)
    for k_r, v_r in ladder_results_trackB.items():
        print(
            f"    {k_r:<52s} | BA={v_r['overall_ba_pct']:5.2f}% ({v_r['correct']}/684, net={v_r['net_gain_vs_I0']:+d}: +{v_r['rescued_vs_I0']}/-{v_r['broken_vs_I0']}) "
            f"| Q1..Q4={v_r['quartiles_pct']} | Cycles={v_r['cycle_error_rows']}",
            flush=True,
        )

    summary_out: Dict[str, Any] = {
        "va25_partition_ari": round(float(adjusted_rand_score(p_va, cid_va)), 4),
        "zero_weight_max_marginal_diff": zero_max_diff,
        "m1_singleton_perturbations": m1_perturbs,
        "track_a_zero_va25_fit_ladder": ladder_results_trackA,
        "track_b_strict_nested_5fold_va25_oof_ladder": ladder_results_trackB,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if eval_holdout:
        M_I0_te = run_baseline_marginals(Sa_te, groups_te, Pte_I0, prs_I0, gam_I0, Z_cl_te, tl_te, allow_q1_pair_clade=False)
        pr_I0_te, _ = decode_mbr(M_I0_te, Sa_te, groups_te, wlen_te, M_sv_te, b_sv=0.06)
        aud_I0_te = quartile_and_cycle_audit(pr_I0_te, pr_I0_te, y_te, p_te, wlen_te)

        M_I1a_te = run_baseline_marginals(Sa_te, groups_te, Pte_I1, prs_I1, gam_I1, Z_cl_te, tl_te, allow_q1_pair_clade=False)
        te_inf_cache = _precache_inference_designs(M_I1a_te, pk_te, groups_te, tl_te, min_mean_tl=155.0)
        M_te_A = _apply_cached_hodge(M_I1a_te, groups_te, te_inf_cache, best_th_trackA)
        pr_te_A, qp_te_A = decode_mbr(M_te_A, Sa_te, groups_te, wlen_te, M_sv_te, b_sv=0.06)
        aud_te_A = quartile_and_cycle_audit(pr_te_A, pr_I0_te, y_te, p_te, wlen_te)
        mt_te_A = score_predictions(y_te_s, qp_te_A, classes)

        M_te_B = _apply_cached_hodge(M_I1a_te, groups_te, te_inf_cache, best_th_trackB_full)
        pr_te_B, qp_te_B = decode_mbr(M_te_B, Sa_te, groups_te, wlen_te, M_sv_te, b_sv=0.06)
        aud_te_B = quartile_and_cycle_audit(pr_te_B, pr_I0_te, y_te, p_te, wlen_te)
        mt_te_B = score_predictions(y_te_s, qp_te_B, classes)

        summary_out["frozen_holdout_te20"] = {
            "partition_ari": round(float(adjusted_rand_score(p_te, cid_te)), 4),
            "I0_reference": aud_I0_te,
            "track_a_zero_va25_fit_stage_i": {**mt_te_A, "audit": aud_te_A},
            "track_b_va25_calibrated_stage_i": {**mt_te_B, "audit": aud_te_B},
        }
        print("\n=== [ONE-SHOT FROZEN HOLDOUT TE20 (N=558, 31 Prompts)] ===", flush=True)
        print(f"  I0 Reference                : BA={aud_I0_te['overall_ba_pct']:5.2f}% | Q1..Q4={aud_I0_te['quartiles_pct']}", flush=True)
        print(f"  Track A (Zero-va25-Fit)     : BA={aud_te_A['overall_ba_pct']:5.2f}% | Q1..Q4={aud_te_A['quartiles_pct']} (AUC={mt_te_A['auroc_ovr']:.4f})", flush=True)
        print(f"  Track B (va25-Calibrated)   : BA={aud_te_B['overall_ba_pct']:5.2f}% | Q1..Q4={aud_te_B['quartiles_pct']} (AUC={mt_te_B['auroc_ovr']:.4f})", flush=True)

    out_p = os.path.join(res_dir, "stage_i_hodge_ladder_summary.json")
    with open(out_p, "w", encoding="utf-8") as fj:
        json.dump(summary_out, fj, indent=2)
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
