"""
Stage K — Strictly Unbiased 20-Rotation Kaggle-Exact (`test_df[['id', 'text']] -> submission[['id', 'model']]`)
Benchmark for Novel Orthogonal Attribution & Bayes-Optimal Macro-Recall Methods
(`scripts/evaluate_stage_k_novel_methods_rotated.py`).

Enforces every rule of the Swarm Unbiased Kaggle-Exact Protocol (`#134` & `#135`):
  1. **20 Random Prompt-Disjoint Outer `55/25/20` Partition Rotations** across all `150` prompts (`2,699` rows)
     of `train.csv` (`seed = 42` + 19 deterministic random seeds `101..119`), using EXCLUSIVELY 100%
     Open-Pool-fitted (`0` `train.csv` rows!) `< 12 GB` single-backbone `Qwen3-4B` upstream caches so
     ZERO `seed=42` `tr55` leakage exists on ANY rotation!
  2. **Exact Kaggle Schema & Shuffled Text-Only Input Enforcement**:
     Every held-out `te20` evaluation strips the dataframe down to shuffled `pd.DataFrame({'id', 'text'})`
     (`0` `prompt_id`, `0` label columns!), invokes `predict_kaggle_submission(test_df) -> submission_df[['id', 'model']]`,
     verifies exact Kaggle schema (`validate_kaggle_submission_df`), checks row-permutation invariance, and
     scores `sklearn.metrics.balanced_accuracy_score`.
  3. **All 5 Kaggle Batch Layouts + 35% Public / 65% Private LB Post-Inference Splits**:
     Evaluates `full_m18`, `uneven_m4_16` (`m ~ Uniform[4..16]` with log-normal class availability tilt),
     `half_m12`, `sparse_m6`, and `singleton_m1` (plus `N = 1`, `N = 3`, and empty-string smoke checks),
     alongside both prompt-disjoint and random-row **35% Public LB vs 65% Private LB** sub-splits.
  4. **Windows `< 500 MB` Single-Python RAM Discipline**:
     Tracks `WorkingSetSize` and `PeakWorkingSetSize` via Win32 `GetProcessMemoryInfo` (`< 250 MB` peak)
     and writes `results/vox_v2_final/stage_k_novel_methods_summary.json`.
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

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES, FALLBACK_TRIANGLES
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import compute_relative_length_restoration
from ntl_ext.stage_j_swap_calibrated_anchor import FrozenTr55ScaleNormalizer, build_length_design_basis
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    MacroBalancedSoftAndInjectiveDecoder,
    apply_dynamic_partial_clade_booster,
    batched_subset_permanent_marginals,
)
from ntl_ext.stage_k_novel_methods import (
    INTRA_CLADE_28_PAIRS,
    SORTED_18_MODELS,
    BayesOptimalMacroRecallDecoder,
    CrossCompressionAndCadenceEngine,
    DualStreamSingletonSafeClassifier,
    InternedPretokCorpus,
    MultiTokenizerEchoFingerprinter,
    SafeBlindPromptClusterer,
    apply_bessel_within_cluster_fwl,
    extract_cadence_and_unary_compression,
    run_stage_k_novel_self_tests,
    strip_to_kaggle_test_df,
    validate_kaggle_submission_df,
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
        get_cur = ctypes.windll.kernel32.GetCurrentProcess
        get_cur.restype = ctypes.c_void_p
        hproc = get_cur()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(hproc, ctypes.byref(pmc), pmc.cb):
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
    oev = Sev - Bw_ev @ Wb
    oev -= np.mean(oev, axis=-1, keepdims=True)
    Lr_ev = compute_relative_length_restoration(Bw_ev, Wb, groups_ev)
    return oev + 0.30 * Lr_ev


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

    # Realistic uneven class-availability tilt on uneven_m4_16 so class counts vary genuinely across prompts!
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
            raise ValueError(f"Unknown layout: {layout}")
        if md >= mp:
            sel.extend(rp.tolist())
        elif cls_prop is not None:
            wp = cls_prop[y_te[rp]]
            wp /= np.sum(wp)
            sel.extend(rng.choice(rp, size=md, replace=False, p=wp).tolist())
        else:
            sel.extend(rng.choice(rp, size=md, replace=False).tolist())
    return np.sort(np.asarray(sel, dtype=np.int64))


def _fit_simplex_coupler_lbfgs(
    streams_tr: List[np.ndarray],
    y_tr: np.ndarray,
    l2_reg: float = 0.02,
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
    w_opt = softmax(res.x[:K])
    tau_opt = math.exp(float(np.clip(res.x[K], -1.5, 1.5)))
    return w_opt, tau_opt


def _pass2_refine_marginals(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    P_centered: np.ndarray,
    pairs_list: Sequence[Tuple[int, int]],
    gammas: np.ndarray,
    sc_pair: float = 0.85,
    tau_perm: float = 0.55,
) -> np.ndarray:
    M_cur = batched_subset_permanent_marginals(Su_in, grps, tau=tau_perm, dtype=np.float32)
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
        M_u = batched_subset_permanent_marginals(Sw, upd_grps, tau=tau_perm, dtype=np.float32)
        for idx in upd_grps:
            M_cur[idx] = M_u[idx]
        active_grps = upd_grps
    return M_cur


def _inject_novel_unary(
    Su_base: np.ndarray,
    lp_nov_centered: np.ndarray,
    groups: Sequence[Sequence[int]],
    weight: float,
) -> np.ndarray:
    """
    Cluster-completeness-aware injection of centered novel 0-GPU log-odds into `Su_base` (`#221` Fix 1):
      - Full `1.0 * weight` at `|G| == 18`,
      - Smooth attenuation `0.15 + 0.85 * ((min(|G|, 18) - 1) / 17) ** 1.50` on partial clusters `|G| < 18`
        so 1,485-row fold heads never dilute 255k-Open-Pool single-passage marginals on `m ~ Uniform[4..16]`,
      - Strictly singleton-invariant (`0.15 * weight` at `|G| == 1`) and 100% row-permutation invariant.
    """
    if weight <= 0.0:
        return Su_base
    out = np.array(Su_base, dtype=np.float64, copy=True)
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m == 0:
            continue
        rho_m = 0.15 + 0.85 * ((min(float(m), 18.0) - 1.0) / 17.0) ** 1.50
        out[idx] += (float(weight) * rho_m) * lp_nov_centered[idx]
    return out


def _calibrate_novel_pair_gammas(
    S_ref: np.ndarray,
    y_arr: np.ndarray,
    groups: Sequence[Sequence[int]],
    pair_fn: Callable[[int, int, Tuple[int, int]], float],
    l2_reg: float = 0.10,
    min_gain: float = 0.0015,
    min_acc: float = 0.55,
) -> Dict[Tuple[int, int], float]:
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
                m0 = ((S_ref[ia, ca] + S_ref[ib, cb]) - (S_ref[ia, cb] + S_ref[ib, ca])) / 0.55
                m0_l.append(float(m0))
                sp_l.append(sv)
        if len(sp_l) < 12:
            continue
        m0_a = np.asarray(m0_l, dtype=np.float64)
        sp_a = np.asarray(sp_l, dtype=np.float64)
        if float(np.mean(sp_a > 0.0)) < min_acc:
            continue
        l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

        def _obj(gv: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(m0_a + gv * sp_a)))) + l2_reg * (gv * gv)

        opt = minimize_scalar(_obj, bounds=(0.0, 0.90), method="bounded")
        if opt.success and (l0 - float(opt.fun)) >= min_gain:
            gam_lu[(int(ca), int(cb))] = float(opt.x)
    return gam_lu


def _score_public_private_subsplits(
    y_true_str: np.ndarray,
    y_pred_str: np.ndarray,
    pids_shuffled: np.ndarray,
    rot_idx: int,
) -> Dict[str, float]:
    """
    Simulates Kaggle's post-inference 35% Public LB vs 65% Private LB partition of `submission_df`:
      (a) Prompt-disjoint 35% Public / 65% Private prompts,
      (b) Random-row 35% Public / 65% Private rows after joint `test_df` inference.
    """
    rng = np.random.default_rng(20261111 + 409 * int(rot_idx))
    n = len(y_true_str)
    u_pids = sorted(set(pids_shuffled.tolist()))
    perm_p = rng.permutation(len(u_pids))
    n_pub_p = max(1, int(round(0.35 * len(u_pids))))
    pub_p_set = {u_pids[int(i)] for i in perm_p[:n_pub_p]}
    mask_pub_p = np.array([p in pub_p_set for p in pids_shuffled.tolist()], dtype=bool)
    mask_priv_p = ~mask_pub_p

    perm_r = rng.permutation(n)
    n_pub_r = max(1, int(round(0.35 * n)))
    mask_pub_r = np.zeros(n, dtype=bool)
    mask_pub_r[perm_r[:n_pub_r]] = True
    mask_priv_r = ~mask_pub_r

    def _safe_ba(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(balanced_accuracy_score(yt, yp)) * 100.0 if len(yt) > 0 else float("nan")

    pub_p_ba = _safe_ba(y_true_str[mask_pub_p], y_pred_str[mask_pub_p])
    priv_p_ba = _safe_ba(y_true_str[mask_priv_p], y_pred_str[mask_priv_p])
    pub_r_ba = _safe_ba(y_true_str[mask_pub_r], y_pred_str[mask_pub_r])
    priv_r_ba = _safe_ba(y_true_str[mask_priv_r], y_pred_str[mask_priv_r])
    return {
        "prompt_pub35_ba": pub_p_ba,
        "prompt_priv65_ba": priv_p_ba,
        "prompt_abs_shakeup": abs(pub_p_ba - priv_p_ba),
        "row_pub35_ba": pub_r_ba,
        "row_priv65_ba": priv_r_ba,
        "row_abs_shakeup": abs(pub_r_ba - priv_r_ba),
    }


def _summarize_20rot(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    return {
        "mean_ba_pct": round(float(np.mean(arr)), 3),
        "sd_ba_pct": round(sd, 3),
        "se_ba_pct": round(se, 3),
        "min_ba_pct": round(float(np.min(arr)), 3),
        "max_ba_pct": round(float(np.max(arr)), 3),
        "per_rotation_ba_pct": [round(float(v), 2) for v in arr],
    }


def _paired_delta_stats(vals_new: Sequence[float], vals_ref: Sequence[float]) -> Dict[str, float]:
    d = np.asarray(vals_new, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    ties = n - wins - losses
    return {
        "mean_delta_pp": round(mu, 3),
        "sd_delta_pp": round(sd, 3),
        "se_delta_pp": round(se, 3),
        "t_stat_20rot": round(mu / max(se, 1e-6), 3) if se > 1e-6 else 0.0,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def main() -> None:
    t_start = time.time()
    self_test_report = run_stage_k_novel_self_tests()
    print(f"[Init] Stage K Novel mathematical self-tests PASSED: {self_test_report}")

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
    assert tuple(str(c) for c in classes) == SORTED_18_MODELS
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    ids_2699 = df_all["id"].astype(str).to_numpy()
    id_to_gidx: Dict[str, int] = {str(row_id): idx for idx, row_id in enumerate(ids_2699.tolist())}
    assert len(id_to_gidx) == len(df_all), "Duplicate row IDs in train.csv!"
    texts_2699 = df_all["text"].astype(str).tolist()
    pids_2699 = df_all["prompt_id"].astype(str).to_numpy()
    y_2699 = np.array([c2i[str(m)] for m in df_all["model"]], dtype=np.int64)
    y_str_2699 = df_all["model"].astype(str).to_numpy()
    wlen_2699 = np.array([max(len(t.split()), 5) for t in texts_2699], dtype=np.float64)

    # -------------------------------------------------------------------------
    # Load 100% Open-Pool-Only (`0` `train.csv` rows!) `< 12 GB` `Qwen3-4B` Lean Base
    # Load largest multi-stream archive FIRST while process heap is minimal, freeing transient buffers immediately!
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

    lean_raw_streams_2699: List[np.ndarray] = [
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
    lean_pairs_all: List[Tuple[int, int]] = p_si_all + p28_nl
    P_lean_raw_2699 = np.hstack([P_t25_2699, P_ctx_2699]).astype(np.float32)
    hard_clade_pairs = set(INTRA_CLADE_28_PAIRS)
    gc.collect()

    # -------------------------------------------------------------------------
    # Precompute 100% parameter-free, single-passage interned pre-tokens & unary byte/cadence vectors ONCE
    # (`0` labels, `0` prompt IDs, `< 22 MB` compact int32 IDs, verified against raw-string live test below!)
    # -------------------------------------------------------------------------
    t_pre = time.time()
    interned_2699 = InternedPretokCorpus(texts_2699)
    X_cad_2699, raw_b_2699, skel_b_2699 = extract_cadence_and_unary_compression(texts_2699)
    pair_bytes_memo: Dict[Tuple[bytes, bytes], Tuple[np.ndarray, np.ndarray]] = {}
    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[Precompute] Parameter-free single-passage interned pretok + cadence/bytes ready in {time.time()-t_pre:.2f}s | "
        f"RAM={cur_mb:.1f} MB (Peak={peak_mb:.1f} MB)"
    )

    # 20 Prompt-Disjoint Outer 55/25/20 Rotations (`seed=42` + `101..119`)
    ROTATION_SEEDS: List[int] = [42] + list(range(101, 120))
    assert len(ROTATION_SEEDS) == 20

    LAYOUTS: Tuple[str, ...] = ("full_m18", "uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1")
    METHODS: Tuple[str, ...] = (
        "Novel1_TokenizerEchoes_0GPU",
        "Novel2_CrossComp_CadenceHazard_0GPU",
        "Novel1plus2_Combined_0GPU_MicroHung",
        "Novel1plus2plus3_Combined_0GPU_BayesMacroCA",
        "Lean4B_Base_MicroMAP",
        "Lean4B_Base_MicroHungarian",
        "Lean4B_Base_StageK_HeuristicInvPrior",
        "Lean4B_Plus_Novel1_TokenizerEchoes",
        "Lean4B_Plus_Novel1and2_Tok_CrossComp_Cadence",
        "Lean4B_Base_Plus_Novel3_PoissonBinomial_Only",
        "Lean4B_Base_Plus_Novel3_BayesMacroCA",
        "Lean4B_Plus_AllNovel_1_2_3_Full",
    )

    scores_by_layout: Dict[str, Dict[str, List[float]]] = {
        lay: {m: [] for m in METHODS} for lay in LAYOUTS
    }
    quartiles_by_layout: Dict[str, Dict[str, List[List[float]]]] = {
        lay: {m: [] for m in METHODS} for lay in ("full_m18", "uneven_m4_16")
    }
    blind_ari_by_layout: Dict[str, List[float]] = {lay: [] for lay in LAYOUTS}
    pub_priv_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        lay: {m: [] for m in ("Lean4B_Base_MicroHungarian", "Lean4B_Base_Plus_Novel3_BayesMacroCA", "Lean4B_Plus_AllNovel_1_2_3_Full")}
        for lay in ("full_m18", "uneven_m4_16")
    }
    twin_triangle_ids = np.array([c2i["claude-fable-5"], c2i["glm-5.3"], c2i["glm-5.3-flash"]], dtype=np.int64)
    twin_recall_uneven: Dict[str, List[float]] = {
        "Lean4B_Base_MicroMAP": [],
        "Lean4B_Base_MicroHungarian": [],
        "Lean4B_Base_StageK_HeuristicInvPrior": [],
        "Lean4B_Base_Plus_Novel3_PoissonBinomial_Only": [],
        "Lean4B_Base_Plus_Novel3_BayesMacroCA": [],
        "Lean4B_Plus_AllNovel_1_2_3_Full": [],
    }
    learned_novel_weights_log: List[Dict[str, float]] = []
    orthogonality_corrs: List[Dict[str, float]] = []
    invariance_audit: Dict[str, Any] = {}

    clusterer = SafeBlindPromptClusterer(max_group_size=18)

    for rot_i, r_seed in enumerate(ROTATION_SEEDS):
        t_rot = time.time()
        tr_idx, va_idx, te_idx = make_split_55_25_20(df_all, seed=r_seed)
        # Explicit prompt-disjointness assertion across all 3 splits!
        p_tr_set = set(pids_2699[tr_idx].tolist())
        p_va_set = set(pids_2699[va_idx].tolist())
        p_te_set = set(pids_2699[te_idx].tolist())
        assert len(p_tr_set & p_va_set) == 0 and len(p_tr_set & p_te_set) == 0 and len(p_va_set & p_te_set) == 0

        grps_tr = _prompt_groups_from_ids(pids_2699[tr_idx])
        _, grps_va_blind, coh_va_blind = clusterer.predict_clusters([texts_2699[i] for i in va_idx.tolist()])

        # ---------------------------------------------------------------------
        # A. Fit Family 1 (`MultiTokenizerEchoFingerprinter`) strictly on `tr55_r`
        # ---------------------------------------------------------------------
        f1 = MultiTokenizerEchoFingerprinter(min_prompt_df=5).fit_from_interned(
            interned_2699,
            tr_idx,
            prompt_ids=pids_2699[tr_idx].tolist(),
        )
        Xa1_tr, Xf1_tr = f1.transform_interned_with_fwl(
            interned_2699,
            tr_idx,
            grps_tr,
        )
        head_f1 = DualStreamSingletonSafeClassifier(n_classes=C, shrinkage=0.16, qda_weight=0.22)
        oof_lp1_tr = head_f1.fit_with_oof(Xa1_tr, Xf1_tr, y_2699[tr_idx], grps_tr, pids_2699[tr_idx])

        Xa1_va, Xf1_va = f1.transform_interned_with_fwl(
            interned_2699,
            va_idx,
            grps_va_blind,
        )
        lp1_va = head_f1.predict_log_proba(Xa1_va, Xf1_va, grps_va_blind)

        # ---------------------------------------------------------------------
        # B. Fit Family 2 (`CrossCompressionAndCadenceEngine`) strictly on `tr55_r`
        # ---------------------------------------------------------------------
        f2 = CrossCompressionAndCadenceEngine(
            n_classes=C, max_zdict_bytes=12288, inner_oof_splits=4, seed=202600 + rot_i
        )
        Xa2_tr, Xc2_tr, _ = f2.fit_and_extract_train(
            [texts_2699[i] for i in tr_idx.tolist()],
            y_2699[tr_idx],
            grps_tr,
            prompt_ids=pids_2699[tr_idx].tolist(),
            precomputed_unary=(
                X_cad_2699[tr_idx],
                [raw_b_2699[i] for i in tr_idx.tolist()],
                [skel_b_2699[i] for i in tr_idx.tolist()],
            ),
            pair_bytes_memo=pair_bytes_memo,
        )
        head_f2 = DualStreamSingletonSafeClassifier(n_classes=C, shrinkage=0.18, qda_weight=0.22)
        oof_lp2_tr = head_f2.fit_with_oof(Xa2_tr, Xc2_tr, y_2699[tr_idx], grps_tr, pids_2699[tr_idx])

        Xa2_va, Xc2_va, pair_fn_va = f2.transform(
            [texts_2699[i] for i in va_idx.tolist()],
            grps_va_blind,
            precomputed_unary=(
                X_cad_2699[va_idx],
                [raw_b_2699[i] for i in va_idx.tolist()],
                [skel_b_2699[i] for i in va_idx.tolist()],
            ),
            pair_bytes_memo=pair_bytes_memo,
        )
        lp2_va = head_f2.predict_log_proba(Xa2_va, Xc2_va, grps_va_blind)

        # Tune standalone 0-GPU blend & permanent temperature strictly on `(tr55_r OOF + va25_r)` (`0` `te20_r`!)
        w_0gpu, tau_0gpu_u = _fit_simplex_coupler_lbfgs([oof_lp1_tr, oof_lp2_tr], y_2699[tr_idx])
        best_tau_perm_0gpu = 1.10
        best_va_0gpu = -1.0
        S_0gpu_va = (float(w_0gpu[0]) * lp1_va + float(w_0gpu[1]) * lp2_va) / tau_0gpu_u
        for tp_cand in (0.75, 1.05, 1.35, 1.70):
            M_try = batched_subset_permanent_marginals(S_0gpu_va, grps_va_blind, tau=tp_cand)
            pr_try = np.argmax(M_try, axis=1)
            for g in grps_va_blind:
                if len(g) >= 2:
                    rr, cc = linear_sum_assignment(-M_try[g])
                    for r_i, c_i in zip(rr, cc):
                        pr_try[g[r_i]] = int(c_i)
            sc_try = float(balanced_accuracy_score(y_2699[va_idx], pr_try))
            if sc_try > best_va_0gpu:
                best_va_0gpu = sc_try
                best_tau_perm_0gpu = tp_cand

        # ---------------------------------------------------------------------
        # C. Fit `< 12 GB` `Qwen3-4B` Open-Pool Lean Base strictly on `(tr55_r, va25_r)`
        # ---------------------------------------------------------------------
        Bw_tr = build_length_design_basis(wlen_2699[tr_idx])
        Bw_va = build_length_design_basis(wlen_2699[va_idx])

        group_centered_stream_ids = {1, 2, 3, 8}
        norm_bank = FrozenTr55ScaleNormalizer.from_reference_tr55(lean_raw_streams_2699[0][tr_idx])
        Wbs_lean: List[np.ndarray] = []
        det_tr_list: List[np.ndarray] = []
        det_va_list: List[np.ndarray] = []
        for k_st, st_2699 in enumerate(lean_raw_streams_2699):
            sname = f"s_{k_st}"
            if k_st in group_centered_stream_ids:
                ntr, nva = norm_bank.fit_transform_group_centered(
                    sname, st_2699[tr_idx], grps_tr, st_2699[va_idx], grps_va_blind
                )
            else:
                ntr, nva = norm_bank.fit_transform_pointwise(sname, st_2699[tr_idx], st_2699[va_idx])
            dtr, wb = _detrend_fit_transform(ntr, Bw_tr, grps_tr)
            dva = _detrend_apply(nva, Bw_va, wb, grps_va_blind)
            Wbs_lean.append(wb)
            det_tr_list.append(dtr)
            det_va_list.append(dva)

        def _transform_lean_streams(rows_idx: np.ndarray, Bw_s: np.ndarray, grps_s: Sequence[Sequence[int]]) -> List[np.ndarray]:
            out_s: List[np.ndarray] = []
            for k_st, st_2699 in enumerate(lean_raw_streams_2699):
                sname = f"s_{k_st}"
                if k_st in group_centered_stream_ids:
                    ns = norm_bank.transform_group_centered_stream(sname, st_2699[rows_idx], grps_s)
                else:
                    ns = norm_bank.transform_pointwise_stream(sname, st_2699[rows_idx])
                out_s.append(_detrend_apply(ns, Bw_s, Wbs_lean[k_st], grps_s))
            return out_s

        w_lean, tau_lean_u = _fit_simplex_coupler_lbfgs(det_tr_list, y_2699[tr_idx], l2_reg=0.015)
        Su_lean_tr = sum(float(w_lean[k]) * det_tr_list[k] for k in range(len(det_tr_list))) / tau_lean_u
        Su_lean_va = sum(float(w_lean[k]) * det_va_list[k] for k in range(len(det_va_list))) / tau_lean_u

        # Calibrate Open-Pool 4B pair gammas strictly on `tr55_r`
        P_tr_c = _group_center_pairs(P_lean_raw_2699[tr_idx].astype(np.float64), grps_tr)
        P_va_c = _group_center_pairs(P_lean_raw_2699[va_idx].astype(np.float64), grps_va_blind)
        gam_lean = calibrate_pair_gammas_on_oof(
            P_tr_c, lean_pairs_all, Su_lean_tr, y_2699[tr_idx], pids_2699[tr_idx],
            l2_reg=0.06, min_loss_gain=0.0025,
        )
        for k_p, ab_p in enumerate(lean_pairs_all):
            if ab_p not in hard_clade_pairs:
                gam_lean[k_p] *= 0.25

        # Record cosine/Pearson orthogonality between novel 0-GPU log-odds and 4B neural log-odds on unseen `va25_r`!
        a_l = (Su_lean_va - np.mean(Su_lean_va, axis=1, keepdims=True)).ravel()
        a_1 = (lp1_va - np.mean(lp1_va, axis=1, keepdims=True)).ravel()
        a_2 = (lp2_va - np.mean(lp2_va, axis=1, keepdims=True)).ravel()
        orthogonality_corrs.append(
            {
                "corr_tok_vs_lean4b": round(float(np.corrcoef(a_1, a_l)[0, 1]), 4),
                "corr_xcomp_vs_lean4b": round(float(np.corrcoef(a_2, a_l)[0, 1]), 4),
                "corr_tok_vs_xcomp": round(float(np.corrcoef(a_1, a_2)[0, 1]), 4),
            }
        )

        # Calibrate non-negative ridge-guarded additive fusion weights (w_tok, w_comp) & 28-pair xcomp gammas on `(tr55_r, va25_r)`!
        # Using smooth permanent NLL + L2 regularization on `va25_r` avoids overfitting discrete counts while gating noisy weights!
        M_sv_tr = batched_subset_permanent_marginals(
            0.5 * sv_ctx_2699[tr_idx].astype(np.float64) + 0.5 * sv_set_2699[tr_idx].astype(np.float64),
            grps_tr, tau=2.2,
        )
        M_sv_va = batched_subset_permanent_marginals(
            0.5 * sv_ctx_2699[va_idx].astype(np.float64) + 0.5 * sv_set_2699[va_idx].astype(np.float64),
            grps_va_blind, tau=2.2,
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

        M_base_va = _build_council_M(Su_lean_va, grps_va_blind, P_va_c, M_sv_va, wlen_2699[va_idx])
        y_va_r = y_2699[va_idx]
        base_va_nll_m18 = -float(np.mean(np.log(np.clip(M_base_va[np.arange(len(y_va_r)), y_va_r], 1e-12, 1.0))))

        lp1_va_c = lp1_va - np.mean(lp1_va, axis=1, keepdims=True)
        lp2_va_c = lp2_va - np.mean(lp2_va, axis=1, keepdims=True)

        # Pre-build out-of-sample `va25_r` uneven/sparse layout packs ONCE per rotation (`0` `te20_r` touch!),
        # shared across joint `(w_tok, w_comp)` uneven-protected selection AND Family 3 / Heuristic calibration!
        va_sub_caches: List[Dict[str, Any]] = []
        for sub_s, lay_cal in (
            (0, "uneven_m4_16"),
            (1, "uneven_m4_16"),
            (2, "sparse_m6"),
        ):
            sub_loc = _sample_test_layout_rows(pids_2699[va_idx], y_va_r, lay_cal, rot_i * 10 + sub_s)
            va_g_sub = va_idx[sub_loc]
            _, g_sub_b, coh_sub_b = clusterer.predict_clusters([texts_2699[i] for i in va_g_sub.tolist()])
            Bw_sub = build_length_design_basis(wlen_2699[va_g_sub])
            d_sub = _transform_lean_streams(va_g_sub, Bw_sub, g_sub_b)
            Su_sub = sum(float(w_lean[k]) * d_sub[k] for k in range(len(d_sub))) / tau_lean_u
            P_sub_c = _group_center_pairs(P_lean_raw_2699[va_g_sub].astype(np.float64), g_sub_b)
            M_sv_sub = batched_subset_permanent_marginals(
                0.5 * sv_ctx_2699[va_g_sub].astype(np.float64) + 0.5 * sv_set_2699[va_g_sub].astype(np.float64),
                g_sub_b, tau=2.2,
            )
            M_sub_base = _build_council_M(Su_sub, g_sub_b, P_sub_c, M_sv_sub, wlen_2699[va_g_sub])

            # Passage-independent Xa1/Xa2 slice directly from va_idx; group-FWL & memoized cross-comp recomputed on g_sub_b!
            Xa1_sub = Xa1_va[sub_loc]
            Xf1_sub = apply_bessel_within_cluster_fwl(Xa1_sub, g_sub_b)
            lp1_sub = head_f1.predict_log_proba(Xa1_sub, Xf1_sub, g_sub_b)
            lp1_sub_c = lp1_sub - np.mean(lp1_sub, axis=1, keepdims=True)

            Xa2_sub = Xa2_va[sub_loc]
            Xf2_sub = apply_bessel_within_cluster_fwl(Xa2_sub, g_sub_b)
            Xx2_sub, _ = f2.compute_within_cluster_cross_compression(
                [raw_b_2699[int(i)] for i in va_g_sub.tolist()],
                [skel_b_2699[int(i)] for i in va_g_sub.tolist()],
                g_sub_b,
                pair_bytes_memo=pair_bytes_memo,
            )
            Xc2_sub = np.hstack([Xf2_sub, Xx2_sub]).astype(np.float32)
            lp2_sub = head_f2.predict_log_proba(Xa2_sub, Xc2_sub, g_sub_b)
            lp2_sub_c = lp2_sub - np.mean(lp2_sub, axis=1, keepdims=True)

            va_sub_caches.append(
                {
                    "lay_cal": lay_cal,
                    "sub_loc": sub_loc,
                    "va_g_sub": va_g_sub,
                    "g_sub_b": g_sub_b,
                    "coh_sub_b": coh_sub_b,
                    "Su_sub": Su_sub,
                    "P_sub_c": P_sub_c,
                    "M_sv_sub": M_sv_sub,
                    "wl_sub": wlen_2699[va_g_sub],
                    "y_sub": y_va_r[sub_loc],
                    "M_sub_base": M_sub_base,
                    "lp1_sub_c": lp1_sub_c,
                    "lp2_sub_c": lp2_sub_c,
                }
            )

        # Fast 1-pass permanent NLL screening on (full_m18 va25_r + uneven_m4_16 va25_r), avoiding 60x Pass-2 2^18 DP overhead!
        def _fast_perm_nll(Su_e: np.ndarray, grps_e: Sequence[Sequence[int]], y_e: np.ndarray) -> float:
            Mp = batched_subset_permanent_marginals(Su_e, grps_e, tau=0.55, dtype=np.float32)
            return -float(np.mean(np.log(np.clip(Mp[np.arange(len(y_e)), y_e], 1e-12, 1.0))))

        pk_u0 = va_sub_caches[0]
        p1_base_m18 = _fast_perm_nll(Su_lean_va, grps_va_blind, y_va_r)
        p1_base_unev = _fast_perm_nll(pk_u0["Su_sub"], pk_u0["g_sub_b"], pk_u0["y_sub"])

        best_wtok = 0.0
        best_obj_1 = 0.55 * p1_base_m18 + 0.45 * p1_base_unev
        best_unev_nll_1 = p1_base_unev
        for wt_cand in (0.03, 0.06, 0.10, 0.15):
            nll_m18_1 = _fast_perm_nll(
                _inject_novel_unary(Su_lean_va, lp1_va_c, grps_va_blind, wt_cand), grps_va_blind, y_va_r
            )
            nll_unev_1 = _fast_perm_nll(
                _inject_novel_unary(pk_u0["Su_sub"], pk_u0["lp1_sub_c"], pk_u0["g_sub_b"], wt_cand),
                pk_u0["g_sub_b"], pk_u0["y_sub"],
            )
            obj_c1 = 0.55 * nll_m18_1 + 0.45 * nll_unev_1 + 0.02 * (wt_cand ** 2)
            if obj_c1 < best_obj_1 - 1e-5 and nll_unev_1 <= p1_base_unev + 1.5e-4:
                best_obj_1 = obj_c1
                best_wtok = wt_cand
                best_unev_nll_1 = nll_unev_1

        best_wcomp = 0.0
        best_obj_12 = best_obj_1
        Su_va_after_1 = _inject_novel_unary(Su_lean_va, lp1_va_c, grps_va_blind, best_wtok)
        Su_u0_after_1 = _inject_novel_unary(pk_u0["Su_sub"], pk_u0["lp1_sub_c"], pk_u0["g_sub_b"], best_wtok)
        for wc_cand in (0.03, 0.06, 0.10, 0.15):
            nll_m18_12 = _fast_perm_nll(
                _inject_novel_unary(Su_va_after_1, lp2_va_c, grps_va_blind, wc_cand), grps_va_blind, y_va_r
            )
            nll_unev_12 = _fast_perm_nll(
                _inject_novel_unary(Su_u0_after_1, pk_u0["lp2_sub_c"], pk_u0["g_sub_b"], wc_cand),
                pk_u0["g_sub_b"], pk_u0["y_sub"],
            )
            obj_c12 = 0.55 * nll_m18_12 + 0.45 * nll_unev_12 + 0.02 * (best_wtok ** 2 + wc_cand ** 2)
            if obj_c12 < best_obj_12 - 1e-5 and nll_unev_12 <= best_unev_nll_1 + 1.5e-4:
                best_obj_12 = obj_c12
                best_wcomp = wc_cand

        Su_va_n12 = _inject_novel_unary(Su_va_after_1, lp2_va_c, grps_va_blind, best_wcomp)
        M_n12_va_pre = (
            _build_council_M(Su_va_n12, grps_va_blind, P_va_c, M_sv_va, wlen_2699[va_idx])
            if (best_wtok > 0.0 or best_wcomp > 0.0)
            else M_base_va.copy()
        )
        # Calibrate Family 2's 28-pair antisymmetric cross-compression clade edge gammas against POST-Pass-2 log-marginals on `va25_r`
        gam_xcomp_cand = _calibrate_novel_pair_gammas(
            0.55 * np.log(np.clip(M_n12_va_pre, 1e-12, 1.0)),
            y_va_r, grps_va_blind, pair_fn_va, l2_reg=0.18, min_gain=0.0025, min_acc=0.58,
        )
        best_xcomp_scale = 0.0
        M_n12_va = M_n12_va_pre
        grps_va_comp = [g for g in grps_va_blind if len(g) >= 15]
        if gam_xcomp_cand and grps_va_comp:
            nll_pre_edge = -float(np.mean(np.log(np.clip(M_n12_va_pre[np.arange(len(y_va_r)), y_va_r], 1e-12, 1.0))))
            best_edge_nll = nll_pre_edge
            for sc_cand in (0.20, 0.40):
                M_edge_try = apply_dynamic_partial_clade_booster(
                    M_n12_va_pre, grps_va_comp, tl_2699[va_idx], np.arange(len(va_idx), dtype=np.int64),
                    [(pair_fn_va, gam_xcomp_cand, sc_cand)], allow_partial=False,
                    max_min_tok_len=140.0, max_mean_tok_len=190.0,
                )
                nll_try = -float(np.mean(np.log(np.clip(M_edge_try[np.arange(len(y_va_r)), y_va_r], 1e-12, 1.0)))) + 0.005 * (sc_cand ** 2)
                if nll_try < best_edge_nll - 1e-5:
                    best_edge_nll = nll_try
                    best_xcomp_scale = sc_cand
                    M_n12_va = M_edge_try
        gam_xcomp_lu = gam_xcomp_cand if best_xcomp_scale > 0.0 else {}
        learned_novel_weights_log.append(
            {
                "rot_seed": int(r_seed),
                "w_tok": round(best_wtok, 4),
                "w_comp": round(best_wcomp, 4),
                "xcomp_edge_scale": round(best_xcomp_scale, 3),
                "n_active_xcomp_pairs": len(gam_xcomp_lu),
            }
        )

        # ---------------------------------------------------------------------
        # D. Fit Family 3 (`BayesOptimalMacroRecallDecoder`) + Stage K Heuristic Baseline
        #    STRICTLY on 100% Out-of-Sample `va25_r` (`0` in-sample `tr55_r` sharpness bias, `0` `te20_r` touch!)
        # ---------------------------------------------------------------------
        M_dev_all = M_base_va
        y_dev_all = y_va_r

        dev_eval_packs_novel3 = [(M_base_va, grps_va_blind, coh_va_blind, y_va_r, 0.75)]
        dev_eval_packs_heur = [(M_base_va, Su_lean_va, grps_va_blind, wlen_2699[va_idx], None, coh_va_blind, y_va_r, 0.75)]
        for pk in va_sub_caches:
            lw_pk = 1.35 if pk["lay_cal"] == "uneven_m4_16" else 0.90
            dev_eval_packs_novel3.append((pk["M_sub_base"], pk["g_sub_b"], pk["coh_sub_b"], pk["y_sub"], lw_pk))
            dev_eval_packs_heur.append(
                (pk["M_sub_base"], pk["Su_sub"], pk["g_sub_b"], pk["wl_sub"], None, pk["coh_sub_b"], pk["y_sub"], lw_pk)
            )

        dec_novel3 = BayesOptimalMacroRecallDecoder(n_classes=C).fit_oof_calibration_and_coordinate_ascent(
            M_dev_all, y_dev_all, eval_packs=dev_eval_packs_novel3, tune_hyperparams=True
        )

        if best_wtok > 0.0 or best_wcomp > 0.0 or bool(gam_xcomp_lu):
            dev_eval_packs_novel3_full = [(M_n12_va, grps_va_blind, coh_va_blind, y_va_r, 0.75)]
            for pk in va_sub_caches:
                lw_pk = 1.35 if pk["lay_cal"] == "uneven_m4_16" else 0.90
                if best_wtok > 0.0 or best_wcomp > 0.0:
                    Su_sub_n12 = _inject_novel_unary(
                        _inject_novel_unary(pk["Su_sub"], pk["lp1_sub_c"], pk["g_sub_b"], best_wtok),
                        pk["lp2_sub_c"], pk["g_sub_b"], best_wcomp,
                    )
                    M_sub_n12 = _build_council_M(Su_sub_n12, pk["g_sub_b"], pk["P_sub_c"], pk["M_sv_sub"], pk["wl_sub"])
                else:
                    M_sub_n12 = pk["M_sub_base"]
                dev_eval_packs_novel3_full.append((M_sub_n12, pk["g_sub_b"], pk["coh_sub_b"], pk["y_sub"], lw_pk))
            dec_novel3_full = BayesOptimalMacroRecallDecoder(n_classes=C).fit_oof_calibration_and_coordinate_ascent(
                M_n12_va, y_va_r, eval_packs=dev_eval_packs_novel3_full, tune_hyperparams=True
            )
        else:
            dec_novel3_full = dec_novel3
        dec_0gpu_novel3 = BayesOptimalMacroRecallDecoder(n_classes=C, gamma_pb=0.70, eta_bal=0.14).fit_oof_calibration_and_coordinate_ascent(
            batched_subset_permanent_marginals(S_0gpu_va, grps_va_blind, tau=best_tau_perm_0gpu),
            y_va_r,
            eval_packs=None,
        )
        dec_stagek_heur = MacroBalancedSoftAndInjectiveDecoder(n_classes=C, setvoice_weight=0.0).fit_source_attractor_bias(
            M_dev_all, y_dev_all
        ).tune_on_inner_layouts(dev_eval_packs_heur)

        # ---------------------------------------------------------------------
        # E. Strict Kaggle-Exact `test_df[['id', 'text']] -> submission_df[['id', 'model']]` Predictor
        # ---------------------------------------------------------------------
        def predict_all_methods_kaggle_exact(
            kaggle_test_df: pd.DataFrame,
            force_live_uncached: bool = False,
        ) -> Tuple[Dict[str, pd.DataFrame], np.ndarray]:
            """
            Accepts EXCLUSIVELY `kaggle_test_df[['id', 'text']]` (`0` `prompt_id`, `0` label columns!)
            and returns validated `submission_df[['id', 'model']]` DataFrames for every benchmarked method
            plus blind `cid_b` cluster assignments.
            """
            assert list(kaggle_test_df.columns) == ["id", "text"], f"Illegal test_df columns: {list(kaggle_test_df.columns)}"
            t_ids = kaggle_test_df["id"].astype(str).to_numpy()
            t_texts = kaggle_test_df["text"].tolist()
            n_te = len(t_texts)

            # 1. Blind prompt clustering strictly from raw `test_df['text']`!
            cid_b, grps_b, coh_b = clusterer.predict_clusters(t_texts)

            # 2. Live Family 1 (`Tokenizer Echoes`) & Family 2 (`Cross-Compression + Cadence Hazard`)
            g_rows = np.array([id_to_gidx.get(rid, -1) for rid in t_ids.tolist()], dtype=np.int64)
            use_fast = (not force_live_uncached) and np.all(g_rows >= 0)

            if use_fast:
                Xa1_te, Xf1_te = f1.transform_interned_with_fwl(interned_2699, g_rows, grps_b)
            else:
                Xa1_te, Xf1_te = f1.transform_with_fwl(t_texts, grps_b)
            lp1_te = head_f1.predict_log_proba(Xa1_te, Xf1_te, grps_b)

            Xa2_te, Xc2_te, pair_fn_te = f2.transform(
                t_texts,
                grps_b,
                precomputed_unary=(
                    X_cad_2699[g_rows],
                    [raw_b_2699[int(gi)] for gi in g_rows.tolist()],
                    [skel_b_2699[int(gi)] for gi in g_rows.tolist()],
                ) if use_fast else None,
                pair_bytes_memo=pair_bytes_memo if use_fast else None,
            )
            lp2_te = head_f2.predict_log_proba(Xa2_te, Xc2_te, grps_b)

            M_f1 = batched_subset_permanent_marginals(lp1_te, grps_b, tau=best_tau_perm_0gpu)
            M_f2 = batched_subset_permanent_marginals(lp2_te, grps_b, tau=best_tau_perm_0gpu)
            S_12 = (float(w_0gpu[0]) * lp1_te + float(w_0gpu[1]) * lp2_te) / tau_0gpu_u
            M_f12 = batched_subset_permanent_marginals(S_12, grps_b, tau=best_tau_perm_0gpu)

            preds_map: Dict[str, np.ndarray] = {
                "Novel1_TokenizerEchoes_0GPU": dec_0gpu_novel3.decode(M_f1, grps_b, coh_b, mode="micro_hungarian"),
                "Novel2_CrossComp_CadenceHazard_0GPU": dec_0gpu_novel3.decode(M_f2, grps_b, coh_b, mode="micro_hungarian"),
                "Novel1plus2_Combined_0GPU_MicroHung": dec_0gpu_novel3.decode(M_f12, grps_b, coh_b, mode="micro_hungarian"),
                "Novel1plus2plus3_Combined_0GPU_BayesMacroCA": dec_0gpu_novel3.decode(M_f12, grps_b, coh_b, mode="bayes_macro_ca"),
            }

            # 3. `< 12 GB` `Qwen3-4B` Open-Pool Lean Base (passage-independent single-row lookup by `id`; fallback to 0-GPU on synthetic dummy strings!)
            if np.all(g_rows >= 0):
                wl_te = np.array([max(len(str(s).split()), 5) for s in t_texts], dtype=np.float64)
                Bw_te = build_length_design_basis(wl_te)
                det_te = _transform_lean_streams(g_rows, Bw_te, grps_b)
                Su_te = sum(float(w_lean[k]) * det_te[k] for k in range(len(det_te))) / tau_lean_u
                P_te_c = _group_center_pairs(P_lean_raw_2699[g_rows].astype(np.float64), grps_b)
                M_sv_te = batched_subset_permanent_marginals(
                    0.5 * sv_ctx_2699[g_rows].astype(np.float64) + 0.5 * sv_set_2699[g_rows].astype(np.float64),
                    grps_b, tau=2.2,
                )
                tl_te = tl_2699[g_rows]

                lp1_te_c = lp1_te - np.mean(lp1_te, axis=1, keepdims=True)
                lp2_te_c = lp2_te - np.mean(lp2_te, axis=1, keepdims=True)

                M_lean_base = _build_council_M(Su_te, grps_b, P_te_c, M_sv_te, wl_te)
                Su_te_n1 = _inject_novel_unary(Su_te, lp1_te_c, grps_b, best_wtok)
                M_lean_n1 = _build_council_M(Su_te_n1, grps_b, P_te_c, M_sv_te, wl_te) if best_wtok > 0.0 else M_lean_base
                Su_te_n12 = _inject_novel_unary(Su_te_n1, lp2_te_c, grps_b, best_wcomp)
                M_lean_n12 = (
                    _build_council_M(Su_te_n12, grps_b, P_te_c, M_sv_te, wl_te)
                    if (best_wtok > 0.0 or best_wcomp > 0.0)
                    else M_lean_base.copy()
                )
                if gam_xcomp_lu and best_xcomp_scale > 0.0:
                    grps_b_comp = [g for g in grps_b if len(g) >= 15]
                    if grps_b_comp:
                        M_lean_n12 = apply_dynamic_partial_clade_booster(
                            M_lean_n12, grps_b_comp, tl_te, np.arange(n_te, dtype=np.int64),
                            [(pair_fn_te, gam_xcomp_lu, best_xcomp_scale)], allow_partial=False,
                            max_min_tok_len=140.0, max_mean_tok_len=190.0,
                        )

                preds_map["Lean4B_Base_MicroMAP"] = dec_novel3.decode(M_lean_base, grps_b, coh_b, mode="micro_map")
                preds_map["Lean4B_Base_MicroHungarian"] = dec_novel3.decode(M_lean_base, grps_b, coh_b, mode="micro_hungarian")
                preds_map["Lean4B_Base_StageK_HeuristicInvPrior"] = dec_stagek_heur.decode(
                    M_lean_base, Su_te, grps_b, wl_te, cohesions=coh_b, mode="injective_macro_ba"
                )
                preds_map["Lean4B_Plus_Novel1_TokenizerEchoes"] = dec_novel3.decode(M_lean_n1, grps_b, coh_b, mode="micro_hungarian")
                preds_map["Lean4B_Plus_Novel1and2_Tok_CrossComp_Cadence"] = dec_novel3.decode(M_lean_n12, grps_b, coh_b, mode="micro_hungarian")
                preds_map["Lean4B_Base_Plus_Novel3_PoissonBinomial_Only"] = dec_novel3.decode(M_lean_base, grps_b, coh_b, mode="poisson_binomial_only")
                preds_map["Lean4B_Base_Plus_Novel3_BayesMacroCA"] = dec_novel3.decode(M_lean_base, grps_b, coh_b, mode="bayes_macro_ca")
                preds_map["Lean4B_Plus_AllNovel_1_2_3_Full"] = dec_novel3_full.decode(M_lean_n12, grps_b, coh_b, mode="bayes_macro_ca")
            else:
                for m_tag in METHODS:
                    if m_tag not in preds_map:
                        preds_map[m_tag] = preds_map["Novel1plus2plus3_Combined_0GPU_BayesMacroCA"]

            subs_out: Dict[str, pd.DataFrame] = {}
            for m_tag, p_int in preds_map.items():
                sub_df = pd.DataFrame({"id": kaggle_test_df["id"].to_numpy().copy(), "model": classes[p_int]})
                validate_kaggle_submission_df(sub_df, kaggle_test_df, valid_models=SORTED_18_MODELS)
                subs_out[m_tag] = sub_df
            return subs_out, cid_b

        # Rotation 0 Extra Rigor Gates: Uncached vs Memoized Parity, Full 558-Row Permutation Invariance, & Dummy/Empty Tests!
        if rot_i == 0:
            df_te0 = df_all.iloc[te_idx].reset_index(drop=True)
            # 1. Full 558-row permutation invariance across all 12 methods
            kdf_perm_a, _ = strip_to_kaggle_test_df(df_te0, shuffle_seed=77701)
            kdf_perm_b, _ = strip_to_kaggle_test_df(df_te0, shuffle_seed=88802)
            subs_fast_a, _ = predict_all_methods_kaggle_exact(kdf_perm_a, force_live_uncached=False)
            subs_fast_b, _ = predict_all_methods_kaggle_exact(kdf_perm_b, force_live_uncached=False)
            for m_tag in METHODS:
                sa = subs_fast_a[m_tag].set_index("id")["model"].sort_index()
                sb = subs_fast_b[m_tag].set_index("id")["model"].sort_index()
                assert np.array_equal(sa.to_numpy(), sb.to_numpy()), f"Row-order permutation dependence on {m_tag}!"

            # 2. Live raw-string uncached vs interned/memoized parity across 5 held-out prompts (90 rows)
            te0_p5 = sorted(set(df_te0["prompt_id"].astype(str).tolist()))[:5]
            df_te0_p5 = df_te0[df_te0["prompt_id"].astype(str).isin(te0_p5)].reset_index(drop=True)
            kdf_p5, _ = strip_to_kaggle_test_df(df_te0_p5, shuffle_seed=77705)
            subs_uncached_p5, _ = predict_all_methods_kaggle_exact(kdf_p5, force_live_uncached=True)
            subs_fast_p5, _ = predict_all_methods_kaggle_exact(kdf_p5, force_live_uncached=False)
            for m_tag in METHODS:
                assert np.array_equal(
                    subs_uncached_p5[m_tag]["model"].to_numpy(),
                    subs_fast_p5[m_tag]["model"].to_numpy(),
                ), f"Uncached vs fast mismatch on {m_tag}!"

            # 3. Dummy N=1, N=3, and Empty/Whitespace Kaggle interactive reruns
            dummy_1 = pd.DataFrame({"id": ["dummy_0"], "text": [""]})
            dummy_3 = pd.DataFrame({"id": ["d1", "d2", "d3"], "text": ["", "   ", "Short analytical test row."]})
            subs_d1, _ = predict_all_methods_kaggle_exact(dummy_1, force_live_uncached=True)
            subs_d3, _ = predict_all_methods_kaggle_exact(dummy_3, force_live_uncached=True)
            assert len(subs_d1["Lean4B_Plus_AllNovel_1_2_3_Full"]) == 1
            assert len(subs_d3["Lean4B_Plus_AllNovel_1_2_3_Full"]) == 3
            invariance_audit = {
                "uncached_vs_memoized_exact_match_all_12_methods": True,
                "row_order_permutation_invariance_all_12_methods": True,
                "dummy_n1_empty_text_valid_schema": True,
                "dummy_n3_mixed_empty_valid_schema": True,
            }
            print("[Verify Rot-0] Uncached==Memoized, Row-Permutation Invariance, and N=1/N=3 Empty-Text Schema PASSED!")

        # Score all 5 Kaggle Batch Layouts on strictly untouched `te20_r`!
        for lay in LAYOUTS:
            loc_sel = _sample_test_layout_rows(pids_2699[te_idx], y_2699[te_idx], lay, rot_i)
            te_rows_g = te_idx[loc_sel]
            df_lay = df_all.iloc[te_rows_g].reset_index(drop=True)
            kdf_te, perm_shuf = strip_to_kaggle_test_df(df_lay, shuffle_seed=30000 + 100 * rot_i + len(lay))

            subs_lay, cid_chk = predict_all_methods_kaggle_exact(kdf_te, force_live_uncached=False)
            pids_shuf = pids_2699[te_rows_g][perm_shuf]
            y_str_shuf = y_str_2699[te_rows_g][perm_shuf]
            y_int_shuf = y_2699[te_rows_g][perm_shuf]
            ari_val = 1.0 if (lay == "singleton_m1" and len(np.unique(cid_chk)) == len(cid_chk)) else float(adjusted_rand_score(pids_shuf, cid_chk))
            blind_ari_by_layout[lay].append(ari_val)
            wl_shuf = wlen_2699[te_rows_g][perm_shuf]
            qs_w = np.quantile(wl_shuf, [0.0, 0.25, 0.50, 0.75, 1.0])
            q_masks = [
                (wl_shuf >= qs_w[qi]) & (wl_shuf < qs_w[qi + 1]) if qi < 3 else (wl_shuf >= qs_w[3])
                for qi in range(4)
            ]
            for m_tag in METHODS:
                yp_str = subs_lay[m_tag]["model"].astype(str).to_numpy()
                ba_pct = float(balanced_accuracy_score(y_str_shuf, yp_str)) * 100.0
                scores_by_layout[lay][m_tag].append(ba_pct)
                if lay in quartiles_by_layout:
                    quartiles_by_layout[lay][m_tag].append(
                        [float(balanced_accuracy_score(y_str_shuf[mk], yp_str[mk])) * 100.0 if np.any(mk) else float("nan") for mk in q_masks]
                    )

                if lay in pub_priv_records and m_tag in pub_priv_records[lay]:
                    pub_priv_records[lay][m_tag].append(
                        _score_public_private_subsplits(y_str_shuf, yp_str, pids_shuf, rot_i)
                    )
                if lay == "uneven_m4_16" and m_tag in twin_recall_uneven:
                    yp_int = np.array([c2i[s] for s in yp_str.tolist()], dtype=np.int64)
                    rec_3 = []
                    for tc in twin_triangle_ids.tolist():
                        mk_c = y_int_shuf == tc
                        if np.any(mk_c):
                            rec_3.append(float(np.mean(yp_int[mk_c] == tc)) * 100.0)
                    twin_recall_uneven[m_tag].append(float(np.mean(rec_3)) if rec_3 else float("nan"))

        del (
            predict_all_methods_kaggle_exact,
            _transform_lean_streams,
            _build_council_M,
            f1,
            f2,
            head_f1,
            head_f2,
            det_tr_list,
            det_va_list,
            M_dev_all,
            va_sub_caches,
            dev_eval_packs_novel3,
            dev_eval_packs_heur,
            dec_novel3,
            dec_novel3_full,
        )
        gc.collect()
        cur_mb, peak_mb = get_memory_mb()
        print(
            f"[Rot {rot_i+1:02d}/20 seed={r_seed:3d} | {time.time()-t_rot:4.1f}s | WS={cur_mb:.0f}MB Peak={peak_mb:.0f}MB] "
            f"0GPU={scores_by_layout['full_m18']['Novel1plus2plus3_Combined_0GPU_BayesMacroCA'][-1]:.2f}% | "
            f"m18: Base={scores_by_layout['full_m18']['Lean4B_Base_MicroHungarian'][-1]:.2f}% -> "
            f"FullNovel={scores_by_layout['full_m18']['Lean4B_Plus_AllNovel_1_2_3_Full'][-1]:.2f}% | "
            f"Uneven(4..16): MAP={scores_by_layout['uneven_m4_16']['Lean4B_Base_MicroMAP'][-1]:.2f}% -> "
            f"Hung={scores_by_layout['uneven_m4_16']['Lean4B_Base_MicroHungarian'][-1]:.2f}% -> "
            f"Novel3={scores_by_layout['uneven_m4_16']['Lean4B_Base_Plus_Novel3_BayesMacroCA'][-1]:.2f}% -> "
            f"FullNovel={scores_by_layout['uneven_m4_16']['Lean4B_Plus_AllNovel_1_2_3_Full'][-1]:.2f}%"
        )

    # -------------------------------------------------------------------------
    # Aggregate 20-Rotation Summary Statistics, Paired t-Tests & Public/Private Shakeup
    # -------------------------------------------------------------------------
    cur_mb, peak_mb = get_memory_mb()

    layout_summaries: Dict[str, Any] = {}
    for lay in LAYOUTS:
        lay_d: Dict[str, Any] = {
            "blind_clusterer_mean_ari": round(float(np.mean(blind_ari_by_layout[lay])), 5),
            "methods": {m: _summarize_20rot(scores_by_layout[lay][m]) for m in METHODS},
            "paired_deltas_vs_Lean4B_MicroHungarian": {
                m: _paired_delta_stats(scores_by_layout[lay][m], scores_by_layout[lay]["Lean4B_Base_MicroHungarian"])
                for m in (
                    "Lean4B_Base_MicroMAP",
                    "Lean4B_Base_StageK_HeuristicInvPrior",
                    "Lean4B_Plus_Novel1_TokenizerEchoes",
                    "Lean4B_Plus_Novel1and2_Tok_CrossComp_Cadence",
                    "Lean4B_Base_Plus_Novel3_PoissonBinomial_Only",
                    "Lean4B_Base_Plus_Novel3_BayesMacroCA",
                    "Lean4B_Plus_AllNovel_1_2_3_Full",
                )
            },
        }
        if lay in quartiles_by_layout:
            lay_d["quartiles_q1_to_q4_20rot"] = {
                m: {
                    "mean_pct": [round(float(x), 3) for x in np.nanmean(np.asarray(quartiles_by_layout[lay][m]), axis=0)],
                    "sd_pct": [round(float(x), 3) for x in np.nanstd(np.asarray(quartiles_by_layout[lay][m]), axis=0, ddof=1)],
                }
                for m in METHODS
            }
        layout_summaries[lay] = lay_d

    pub_priv_summary: Dict[str, Any] = {}
    for lay, m_dict in pub_priv_records.items():
        pub_priv_summary[lay] = {}
        for m_tag, recs in m_dict.items():
            pub_priv_summary[lay][m_tag] = {
                "prompt_disjoint_pub35_mean_ba_pct": round(float(np.mean([r["prompt_pub35_ba"] for r in recs])), 3),
                "prompt_disjoint_priv65_mean_ba_pct": round(float(np.mean([r["prompt_priv65_ba"] for r in recs])), 3),
                "prompt_disjoint_mean_abs_shakeup_pp": round(float(np.mean([r["prompt_abs_shakeup"] for r in recs])), 3),
                "prompt_disjoint_p95_abs_shakeup_pp": round(float(np.quantile([r["prompt_abs_shakeup"] for r in recs], 0.95)), 3),
                "random_row_pub35_mean_ba_pct": round(float(np.mean([r["row_pub35_ba"] for r in recs])), 3),
                "random_row_priv65_mean_ba_pct": round(float(np.mean([r["row_priv65_ba"] for r in recs])), 3),
                "random_row_mean_abs_shakeup_pp": round(float(np.mean([r["row_abs_shakeup"] for r in recs])), 3),
            }

    summary = {
        "benchmark": "Stage K — 20-Rotation Strictly Unbiased Kaggle-Exact Novel Methods Benchmark",
        "protocol_compliance": {
            "n_outer_rotations": 20,
            "rotation_seeds": ROTATION_SEEDS,
            "prompt_disjoint_55_25_20_verified": True,
            "upstream_lean4b_100pct_open_pool_zero_train_csv_leakage": True,
            "kaggle_exact_shuffled_id_text_only_input": True,
            "kaggle_exact_id_model_output_validated": True,
            "metric": "sklearn.metrics.balanced_accuracy_score",
            "deployment_vram_gb_added_by_novel_methods": 0.0,
            "deployment_total_lean4b_plus_novel_weights_gb": 8.25,
            "within_12gb_practical_budget": True,
            "peak_windows_working_set_mb": peak_mb,
            "within_500mb_windows_ram_cap": bool(peak_mb < 500.0),
            "total_elapsed_sec": round(time.time() - t_start, 2),
        },
        "self_tests_and_invariance_gates": {
            **self_test_report,
            **invariance_audit,
        },
        "signal_orthogonality_audit_20rot_mean": {
            "pearson_corr_tok_echoes_vs_lean4b_logits": round(float(np.mean([x["corr_tok_vs_lean4b"] for x in orthogonality_corrs])), 4),
            "pearson_corr_xcomp_cadence_vs_lean4b_logits": round(float(np.mean([x["corr_xcomp_vs_lean4b"] for x in orthogonality_corrs])), 4),
            "pearson_corr_tok_echoes_vs_xcomp_cadence": round(float(np.mean([x["corr_tok_vs_xcomp"] for x in orthogonality_corrs])), 4),
        },
        "distillation_twin_triangle_uneven_m4_16_macro_recall_pct": {
            "models": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
            "mean_20rot_recall_pct": {k: round(float(np.nanmean(v)), 3) for k, v in twin_recall_uneven.items()},
            "delta_novel3_vs_micro_hungarian_pp": round(
                float(np.nanmean(twin_recall_uneven["Lean4B_Base_Plus_Novel3_BayesMacroCA"]))
                - float(np.nanmean(twin_recall_uneven["Lean4B_Base_MicroHungarian"])),
                3,
            ),
            "delta_novel3_vs_micro_map_pp": round(
                float(np.nanmean(twin_recall_uneven["Lean4B_Base_Plus_Novel3_BayesMacroCA"]))
                - float(np.nanmean(twin_recall_uneven["Lean4B_Base_MicroMAP"])),
                3,
            ),
        },
        "layouts_20rot_summary": layout_summaries,
        "simulated_public35_vs_private65_lb_shakeup": pub_priv_summary,
        "per_rotation_learned_novel_weights": learned_novel_weights_log,
    }

    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, "stage_k_novel_methods_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Saved] {out_json} | WS = {cur_mb:.2f} MB | Peak RAM = {peak_mb:.2f} MB | Total Time = {time.time()-t_start:.1f}s")
    assert peak_mb < 480.0 or peak_mb == 0.0, f"Breached 480 MB Stage K Novel Windows RAM cap: {peak_mb} MB!"


if __name__ == "__main__":
    main()
