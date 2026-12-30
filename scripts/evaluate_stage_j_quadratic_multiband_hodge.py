"""
Stage J Unified 4-Lead Synthesis & Complete Sequential Ablation Evaluator
(`scripts/evaluate_stage_j_quadratic_multiband_hodge.py`).

Strictly Phase-Isolated `< 380 MB` Peak WorkingSet Architecture (`< 480 MB` Cap, `0` PyTorch DLL Bloat, `0` `te20` Touch!):
  - **Phase A**: Evaluates Family 1 (`Stage I Hand-Tuned AllHybrid Anchor` + Lead #1A `QDA/Cholesky/Bilinear`
    + Lead #2 `CrossEncoder Twins` + Lead #4 `Value-Free QK^T Attention Topology` + `@verifier` `#117` Undiluted-`Q4`
    Short-`Q1` 3-Expert Clade Booster) across `va25` Track A, `va25` True Nested `5x4`-Fold Track B, and
    Protocol 1 `119`-Prompt (`tr55 U va25`, `N = 2,141`, `0` `te20` touch!) `10-Seed x 5-Fold` Rotated CV,
    then completely frees all Phase A Hodge caches and scratch arenas (`release_hodge_scratch_buffer() + gc.collect()`).
  - **Phase B**: Loads Lead #3 (`FrozenTr55ScaleNormalizer` + `TwoRegimeSwapCalibratedOptimizer` for `0-MoE` and
    `AllHybrid`) streams cleanly without stacking on Phase A, evaluates Family 2 (`SwapOpt 0-MoE` & `SwapOpt AllHybrid`
    + Unified `20Ch/22Ch` Hodge + Short-`Q1` 3-Expert `[CE + VFree_QKT_Single + VFree_QKT_Cross]`) on `va25` Track A
    and True Nested `5x4`-Fold Track B, frees `va25`-only stacks, and runs Protocol 2 Homogeneous Refitted `SwapOpt`
    `119`-Prompt (`tr55 U va25`, `N = 2,141`, `0` `te20` touch!) `10-Seed x 5-Fold` Rotated Prompt-Disjoint CV!
"""
from __future__ import annotations

import os
import sys

# Force single-threaded BLAS/OpenMP BEFORE importing numpy/scipy to eliminate ~160 MB thread-arena bloat!
for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thr_var] = "1"

from collections import Counter, defaultdict
import ctypes
from ctypes import wintypes
import gc
import itertools
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve, svd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_geometry_and_multirow_decoder import fast_permanent_marginals_and_logz
from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import (
    compute_relative_length_restoration,
    permutation_marginal_matrix,
)
from ntl_ext.stage_j_multilayer_attention_topology import AttentionTopologyHodgeEdgeLookup
from ntl_ext.stage_j_quadratic_hodge_crf import (
    ALL_NEW_9_SPECIALIST_CHANNELS,
    CE_AND_ATTN_4_CHANNELS,
    CLADE_ORDER,
    CLADE_SCHEDULE,
    CORE_11_0MOE_CHANNELS,
    CORE_13_CHANNELS,
    CORE_15_WITH_CROSS_ENCODER,
    MIDBAND_CORE_CHANNELS,
    MIDBAND_WITH_CROSS_ENCODER,
    NEW_OPENPOOL_5_CHANNELS,
    STAGE_J_CHANNEL_NAMES,
    _pack_hodge_buckets,
    _solve_hodge_theta_on_buckets,
    active_channel_param_mask,
    apply_multiband_softclade_hodge,
    apply_multichannel_short_clade_booster,
    build_pair_only_candidate_columns,
    build_stage_j_parameter_maps,
    fit_apply_tr_rms_scale,
    fit_multichannel_short_clade_gammas,
    fit_predict_nested_track_b_multiband,
    fit_select_track_a_multiband,
    group_center_pair_projections,
    group_center_with_tr_rms,
    normalize_pair_bank_tr_only,
    precache_stage_j_inference_bundles,
    precache_stage_j_training_designs,
    precompute_openpool_fixed4_edges,
    release_hodge_scratch_buffer,
    screen_and_fit_residual_pair_boost,
    verify_stage_j_mathematical_invariants,
)
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    TwoRegimeSwapCalibratedOptimizer,
    build_length_design_basis,
    build_within_prompt_swap_pairs,
    centered_logprobs,
    compute_two_regime_gates,
    oof_detrend_and_rel_length,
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
    """Returns `(current_working_set_mb, peak_working_set_mb)` on 64-bit Windows."""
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


def evaluate_oof_unary_composite_loss(
    S_oof: np.ndarray,
    y_sub: np.ndarray,
    p_sub: Sequence[Any],
    wlens_sub: np.ndarray,
    classes: Sequence[str],
    tau_cal: float = 0.55,
) -> float:
    """Proper OOF unary scoring loss (`0.25 * NLL + 0.55 * HardCladeSwap + 0.20 * ColExcl`) for `lam_l2` CV."""
    S_sc = (np.asarray(S_oof, dtype=np.float64) - np.mean(S_oof, axis=-1, keepdims=True)) / float(tau_cal)
    N_s = len(y_sub)
    _, g_vsh, _ = compute_two_regime_gates(wlens_sub)
    rw = 1.0 + 0.35 * g_vsh[:, 0]
    rw /= max(float(np.mean(rw)), 1e-8)
    lpr = log_softmax(S_sc, axis=1)
    l_ce = -float(np.mean(rw * lpr[np.arange(N_s), y_sub]))
    ia, ib, ca, cb, pw, p_groups = build_within_prompt_swap_pairs(y_sub, p_sub, wlens_sub, classes)
    l_sw = float(np.mean(pw * np.logaddexp(0.0, -((S_sc[ia, ca] + S_sc[ib, cb]) - (S_sc[ia, cb] + S_sc[ib, ca]))))) if len(ia) > 0 else 0.0
    l_col = 0.0
    if p_groups:
        tot_r = max(float(sum(len(g) for g in p_groups)), 1.0)
        for g in p_groups:
            lpc = log_softmax(S_sc[g], axis=0)
            l_col -= float(np.sum(lpc[np.arange(len(g)), y_sub[g]]))
        l_col /= tot_r
    return 0.25 * l_ce + 0.55 * l_sw + 0.20 * l_col


class PureNumpyCrossEncoderHodgeEdgeLookup:
    """
    Pure-NumPy (`0` PyTorch DLL import -> saves `~180 MB` WorkingSet!) exact implementation of
    `CrossEncoderHodgeEdgeLookup` on `stage_j_cross_encoder_twins_edges.npz` (`allow_pickle=False`).
    """

    def __init__(self, npz_path: str) -> None:
        with np.load(npz_path, allow_pickle=False) as d:
            assert not any(k.startswith("te_") for k in d.files), "Forbidden te_* key in Cross-Encoder pack!"
            self.pairs_28: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in d["pairs_28"]]
            self.primary_6_pairs = {(int(a), int(b)) for a, b in d["primary_6_pairs"]}
            self.pair_to_col: Dict[Tuple[int, int], int] = {ab: i for i, ab in enumerate(self.pairs_28)}
            self.splits: Dict[str, Dict[str, Any]] = {}
            for sp in ("tr", "va"):
                eu = d[f"{sp}_edge_u"].astype(np.int32)
                ev = d[f"{sp}_edge_v"].astype(np.int32)
                edge_index: Dict[Tuple[int, int], int] = {
                    (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))
                }
                self.splits[sp] = {
                    "idx": d[f"{sp}_idx"].copy(),
                    "scores": d[f"{sp}_edge_scores_28"].astype(np.float32),
                    "P_within_28": d[f"{sp}_P_within_28"].astype(np.float32),
                    "edge_index": edge_index,
                }

    def score_pair(self, split: str, row_1: int, row_2: int, pair_ab: Tuple[int, int]) -> float:
        r1, r2 = int(row_1), int(row_2)
        if r1 == r2:
            return 0.0
        ca, cb = int(pair_ab[0]), int(pair_ab[1])
        if ca == cb:
            return 0.0
        p_key = (min(ca, cb), max(ca, cb))
        col = self.pair_to_col.get(p_key)
        if col is None:
            return 0.0
        sign_cls = 1.0 if ca < cb else -1.0
        sp_d = self.splits[split]
        u, v = (r1, r2) if r1 < r2 else (r2, r1)
        sign_row = 1.0 if r1 < r2 else -1.0
        e_idx = sp_d["edge_index"].get((u, v))
        if e_idx is None:
            return 0.0
        return float(sign_cls * sign_row * float(sp_d["scores"][e_idx, col]))


def quartile_cycle_and_twin_audit(
    preds: np.ndarray,
    ref_preds: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    wlens: np.ndarray,
    classes: Sequence[str],
) -> Dict[str, Any]:
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_pcts: List[float] = []
    q_corr: List[int] = []
    for qi in range(4):
        m = (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        q_pcts.append(round(float(np.mean(preds[m] == y_true[m])) * 100.0, 2))
        q_corr.append(int(np.sum(preds[m] == y_true[m])))

    rescued = int(np.sum((preds == y_true) & (ref_preds != y_true)))
    broken = int(np.sum((preds != y_true) & (ref_preds == y_true)))

    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)
    cyc_counts: Counter = Counter()
    clade_errs: Counter = Counter()
    pair_errs: Counter = Counter()
    clade_lookup = {c: cn for cn, ct in DEFAULT_SIBLING_CLADES.items() for c in ct}

    c2i = {str(nm): idx for idx, nm in enumerate(classes)}
    twin_tri_set = {c2i["claude-fable-5"], c2i["glm-5.3"], c2i["glm-5.3-flash"]}
    twin_tri_errors = 0

    for idxs in by_p.values():
        nxt: Dict[int, int] = {}
        for i in idxs:
            yt, yp = int(y_true[i]), int(preds[i])
            if yt != yp:
                nxt[yt] = yp
                c1, c2 = clade_lookup.get(yt, "Other"), clade_lookup.get(yp, "Other")
                clade_errs[c1 if c1 == c2 else "CrossClade"] += 1
                p_lbl = f"{classes[min(yt, yp)]} <-> {classes[max(yt, yp)]}"
                pair_errs[p_lbl] += 1
                if yt in twin_tri_set and yp in twin_tri_set:
                    twin_tri_errors += 1
        vis = set()
        for st in list(nxt.keys()):
            if st in vis:
                continue
            path: List[int] = []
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
        "rescued_vs_ref": rescued,
        "broken_vs_ref": broken,
        "net_gain_vs_ref": rescued - broken,
        "quartiles_pct": q_pcts,
        "quartiles_correct": q_corr,
        "clade_errors": dict(clade_errs),
        "fable_glm_triangle_errors": twin_tri_errors,
        "top_pair_confusions": dict(pair_errs.most_common(8)),
        "cycle_error_rows": dict(cyc_counts),
    }


def detrend_fit_predict(
    Str_raw: np.ndarray,
    Sva_raw: np.ndarray,
    Bw_tr: np.ndarray,
    Bw_va: np.ndarray,
    groups_tr: Optional[Sequence[Sequence[int]]] = None,
    groups_va: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reg = np.diag([0.0, 5.0, 10.0])
    Wb = solve(Bw_tr.T @ Bw_tr + reg, Bw_tr.T @ Str_raw, assume_a="pos")
    otr = Str_raw - Bw_tr @ Wb
    ova = Sva_raw - Bw_va @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    ova -= np.mean(ova, axis=-1, keepdims=True)
    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr) if groups_tr is not None else np.zeros_like(otr)
    Lr_va = compute_relative_length_restoration(Bw_va, Wb, groups_va) if groups_va is not None else np.zeros_like(ova)
    return otr, ova, Lr_tr, Lr_va


def build_fast_clade_reference_marginals(
    Su_tr: np.ndarray,
    groups_tr: Sequence[Sequence[int]],
    y_tr: np.ndarray,
    tau_dp: float = 0.55,
) -> np.ndarray:
    perms_by_k = {k: np.asarray(list(itertools.permutations(range(k))), dtype=np.int64) for k in (2, 3, 4)}
    M_ref = softmax(Su_tr / tau_dp, axis=1)
    for g in groups_tr:
        ga = np.asarray(g, dtype=np.int64)
        if len(ga) < 2:
            continue
        c2r = {int(y_tr[int(r)]): int(r) for r in ga}
        for cn in CLADE_ORDER:
            pres = [c for c in DEFAULT_SIBLING_CLADES[cn] if c in c2r]
            k = len(pres)
            if 2 <= k <= 4:
                rows_c = np.asarray([c2r[c] for c in pres], dtype=np.int64)
                perms = perms_by_k[k]
                ci = np.arange(k, dtype=np.int64)[None, :]
                sub_s = Su_tr[rows_c][:, pres] / tau_dp
                en = np.sum(sub_s[perms, ci], axis=1)
                M_ref[np.ix_(rows_c, pres)] = permutation_marginal_matrix(perms, en)
    return M_ref


def make_seeded_prompt_5folds(
    pids: np.ndarray,
    y_int: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    u_pids = sorted(set(pids.tolist()), key=str)
    rng = np.random.default_rng(10007 + 97 * int(seed))
    perm = rng.permutation(len(u_pids))
    pid_to_tag = {u_pids[int(orig_i)]: f"rot_{rank_i:04d}" for rank_i, orig_i in enumerate(perm)}
    rot_groups = np.array([pid_to_tag[p] for p in pids.tolist()], dtype=object)
    row_ord = np.argsort(rot_groups, kind="mergesort")
    inv_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for itr_o, iva_o in GroupKFold(n_splits=n_splits).split(row_ord, y_int[row_ord], groups=rot_groups[row_ord]):
        itr = np.sort(row_ord[itr_o])
        iva = np.sort(row_ord[iva_o])
        assert len(set(pids[itr].tolist()) & set(pids[iva].tolist())) == 0, "Prompt overlap in rotated fold!"
        inv_folds.append((itr, iva))
    return inv_folds


def summarize_rotated_runs(
    runs: Sequence[Dict[str, Any]],
    ref_correct: int,
) -> Dict[str, Any]:
    bas = np.array([r["overall_ba_pct"] for r in runs], dtype=np.float64)
    corrs = np.array([r["correct"] for r in runs], dtype=np.float64)
    q_mat = np.array([r["quartiles_pct"] for r in runs], dtype=np.float64)
    tw_errs = np.array([r["fable_glm_triangle_errors"] for r in runs], dtype=np.float64)
    return {
        "n_seeds": len(runs),
        "mean_ba_pct": round(float(np.mean(bas)), 2),
        "sd_ba_pct": round(float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0, 3),
        "min_ba_pct": round(float(np.min(bas)), 2),
        "max_ba_pct": round(float(np.max(bas)), 2),
        "per_seed_ba_pct": [round(float(x), 2) for x in bas],
        "mean_correct_of_2141": round(float(np.mean(corrs)), 1),
        "mean_net_gain_vs_ref": round(float(np.mean(corrs) - float(ref_correct)), 1),
        "mean_quartiles_pct": [round(float(x), 2) for x in np.mean(q_mat, axis=0)],
        "quartiles_sd_pct": [round(float(x), 2) for x in (np.std(q_mat, axis=0, ddof=1) if len(bas) > 1 else np.zeros(4))],
        "mean_fable_glm_triangle_errors": round(float(np.mean(tw_errs)), 1),
    }


def main() -> None:
    t0 = time.time()
    mem_checkpoints: Dict[str, Dict[str, float]] = {}

    def _log_mem(tag: str) -> None:
        cur_mb, pk_mb = get_memory_mb()
        mem_checkpoints[tag] = {"working_set_mb": cur_mb, "peak_working_set_mb": pk_mb}
        print(f"  [RAM `{tag}`] WorkingSet={cur_mb:.1f} MB | PeakWorkingSet={pk_mb:.1f} MB", flush=True)
        assert pk_mb < 480.0, f"Peak WorkingSet exceeded 480 MB cap at {tag}: {pk_mb} MB"

    inv_stats = verify_stage_j_mathematical_invariants()
    print(f"[Invariants Verified < 1e-13 (22 Channels + 3-Expert Short-Q1 + Fixed4 Cache)] {inv_stats}", flush=True)
    _log_mem("00_startup_and_invariants")

    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv).reset_index(drop=True)
    # STRICT ZERO-te20 ACCESS: discard `te_idx` immediately!
    tr_idx, va_idx, _ = make_split_55_25_20(df, seed=42)
    assert set(df["prompt_id"].iloc[tr_idx]).isdisjoint(set(df["prompt_id"].iloc[va_idx]))

    classes = [str(c) for c in sorted(df["model"].unique())]
    c2i = {c: i for i, c in enumerate(classes)}
    C = len(classes)

    y_tr = np.array([c2i[str(m)] for m in df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    texts_tr = df["text"].iloc[tr_idx].astype(str).tolist()
    wlen_tr = np.array([max(len(t.split()), 5) for t in texts_tr], dtype=np.float64)

    y_va = np.array([c2i[str(m)] for m in df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    texts_va = df["text"].iloc[va_idx].astype(str).tolist()
    wlen_va = np.array([max(len(t.split()), 5) for t in texts_va], dtype=np.float64)
    del df
    gc.collect()

    cl = LatentPromptClusterer(max_group_size=C)
    cid_tr, groups_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_tr))
    cid_va, groups_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(texts_va))
    ari_tr = float(adjusted_rand_score(p_tr, cid_tr))
    ari_va = float(adjusted_rand_score(p_va, cid_va))
    assert abs(ari_va - 1.0) < 1e-9, f"Expected va25 blind ARI == 1.0, got {ari_va}"
    print(f"[Blind Clustering] tr55 ARI={ari_tr:.4f} ({len(groups_tr)} groups) | va25 ARI={ari_va:.4f} ({len(groups_va)} groups)", flush=True)

    # =========================================================================
    # 1. Precompute 100%-Open-Pool Fixed4 Edge Cache (`CG640, Odd1920, Pois64, XPerpCG`) FIRST
    #    and Free `X_pool_xperp` Immediately (`< 335 MB` Peak, `20x` Faster Hodge Design Caching!)
    # =========================================================================
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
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

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_pois = fd["beta_poisson"].astype(np.float64)
        w_overdisp = fd["w_overdisp"].astype(np.float64)
        K64_tr = fd["K_comp_64"][tr_idx].astype(np.float32)
        K64_va = fd["K_comp_64"][va_idx].astype(np.float32)
        E64_tr = np.maximum(fd["E_comp_64"][tr_idx].astype(np.float32), np.float32(1e-4))
        E64_va = np.maximum(fd["E_comp_64"][va_idx].astype(np.float32), np.float32(1e-4))

    spec_models = {
        "W_cg": W_cg, "Lv_cg": Lv_cg, "Rv_cg": Rv_cg, "ma_cg": ma_cg,
        "W_odd1920": W_odd1920,
        "W_xp_cg": W_xp_cg, "Lv_xp_cg": Lv_xp_cg, "Rv_xp_cg": Rv_xp_cg, "ma_xp_cg": ma_xp_cg,
        "beta_pois": beta_pois, "w_overdisp": w_overdisp,
    }
    f4_eidx_tr, f4_esc_tr = precompute_openpool_fixed4_edges(Z640_tr, Zxp_tr, K64_tr, E64_tr, groups_tr, spec_models, p28_si)
    f4_eidx_va, f4_esc_va = precompute_openpool_fixed4_edges(Z640_va, Zxp_va, K64_va, E64_va, groups_va, spec_models, p28_si)
    # Free raw 640-D/64-D representation matrices during Phase A (`f4_*` handles 100% of Phase A edges; reload compactly in Phase B!)
    del Z640_tr, Z640_va, Zxp_tr, Zxp_va, K64_tr, K64_va, E64_tr, E64_va
    gc.collect()
    _log_mem("01_after_openpool_xperp_and_fixed4_edges")

    # =========================================================================
    # 2. Load & Verify Lead #2 (`CrossEncoder`) & Lead #4 (`AttentionTopologyHodgeEdgeLookup`)
    # =========================================================================
    ce_npz_path = os.path.join(res_dir, "stage_j_cross_encoder_twins_edges.npz")
    at_npz_path = os.path.join(res_dir, "stage_j_multilayer_attention_topology_edges.npz")

    ce_lookup = PureNumpyCrossEncoderHodgeEdgeLookup(ce_npz_path)
    at_lookup = AttentionTopologyHodgeEdgeLookup(at_npz_path)
    assert "te" not in ce_lookup.splits and "te" not in at_lookup.splits, "Forbidden te split in edge packs!"
    assert ce_lookup.pairs_28 == at_lookup.pairs_28
    p28_ce = list(ce_lookup.pairs_28)

    adapter_edge_check_max_err = 0.0
    for sp_chk in ("tr", "va"):
        (u0_c, v0_c) = next(iter(ce_lookup.splits[sp_chk]["edge_index"].keys()))
        for ab_c in p28_ce[:4]:
            ba_c = (ab_c[1], ab_c[0])
            adapter_edge_check_max_err = max(
                adapter_edge_check_max_err,
                abs(ce_lookup.score_pair(sp_chk, u0_c, u0_c, ab_c)),
                abs(ce_lookup.score_pair(sp_chk, u0_c, v0_c, ab_c) + ce_lookup.score_pair(sp_chk, v0_c, u0_c, ab_c)),
                abs(ce_lookup.score_pair(sp_chk, u0_c, v0_c, ab_c) + ce_lookup.score_pair(sp_chk, u0_c, v0_c, ba_c)),
            )
            for st_nm in ("single", "cross", "combined"):
                adapter_edge_check_max_err = max(
                    adapter_edge_check_max_err,
                    abs(at_lookup.score_pair(sp_chk, u0_c, u0_c, ab_c, stream=st_nm)),
                    abs(at_lookup.score_pair(sp_chk, u0_c, v0_c, ab_c, stream=st_nm) + at_lookup.score_pair(sp_chk, v0_c, u0_c, ab_c, stream=st_nm)),
                    abs(at_lookup.score_pair(sp_chk, u0_c, v0_c, ab_c, stream=st_nm) + at_lookup.score_pair(sp_chk, u0_c, v0_c, ba_c, stream=st_nm)),
                )
    assert adapter_edge_check_max_err == 0.0
    assert np.array_equal(ce_lookup.splits["tr"]["idx"], tr_idx) and np.array_equal(ce_lookup.splits["va"]["idx"], va_idx)
    assert np.array_equal(at_lookup.splits["tr"]["idx"], tr_idx) and np.array_equal(at_lookup.splits["va"]["idx"], va_idx)

    ce_eidx_tr = dict(ce_lookup.splits["tr"]["edge_index"])
    ce_eidx_va = dict(ce_lookup.splits["va"]["edge_index"])
    at_eidx_tr = dict(at_lookup.splits["tr"]["edge_index"])
    at_eidx_va = dict(at_lookup.splits["va"]["edge_index"])

    ce_tr_sc_raw = ce_lookup.splits["tr"]["scores"].astype(np.float32, copy=True)
    ce_va_sc_raw = ce_lookup.splits["va"]["scores"].astype(np.float32, copy=True)
    ce_tr_pw_raw = ce_lookup.splits["tr"]["P_within_28"].astype(np.float32, copy=True)
    ce_va_pw_raw = ce_lookup.splits["va"]["P_within_28"].astype(np.float32, copy=True)

    at_s_tr_sc_raw = at_lookup.splits["tr"]["scores_single"].astype(np.float32, copy=True)
    at_s_va_sc_raw = at_lookup.splits["va"]["scores_single"].astype(np.float32, copy=True)
    at_c_tr_sc_raw = at_lookup.splits["tr"]["scores_cross"].astype(np.float32, copy=True)
    at_c_va_sc_raw = at_lookup.splits["va"]["scores_cross"].astype(np.float32, copy=True)
    del ce_lookup, at_lookup

    with np.load(at_npz_path, allow_pickle=False) as at_d:
        assert not any(k.startswith("te_") for k in at_d.files)
        at_s_tr_pw_raw = at_d["tr_P_within_single_28"].astype(np.float32)
        at_s_va_pw_raw = at_d["va_P_within_single_28"].astype(np.float32)
        at_c_tr_pw_raw = at_d["tr_P_within_cross_28"].astype(np.float32)
        at_c_va_pw_raw = at_d["va_P_within_cross_28"].astype(np.float32)

    def _norm_edge_and_pw_tr_only(
        tr_sc: np.ndarray, va_sc: np.ndarray, tr_pw: np.ndarray, va_pw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sd_e = np.maximum(np.std(tr_sc.astype(np.float64), axis=0, keepdims=True), 1e-6)
        tr_sc_n = (tr_sc.astype(np.float64) / sd_e).astype(np.float32)
        va_sc_n = (va_sc.astype(np.float64) / sd_e).astype(np.float32)
        pw_tr_c = group_center_pair_projections(tr_pw.astype(np.float64), groups_tr)
        pw_va_c = group_center_pair_projections(va_pw.astype(np.float64), groups_va)
        sd_pw = np.maximum(np.std(pw_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        return tr_sc_n, va_sc_n, pw_tr_c / sd_pw, pw_va_c / sd_pw

    ce_tr_sc_norm, ce_va_sc_norm, Pce_pw_tr, Pce_pw_va = _norm_edge_and_pw_tr_only(
        ce_tr_sc_raw, ce_va_sc_raw, ce_tr_pw_raw, ce_va_pw_raw
    )
    at_s_tr_sc_norm, at_s_va_sc_norm, Pat_s_pw_tr, Pat_s_pw_va = _norm_edge_and_pw_tr_only(
        at_s_tr_sc_raw, at_s_va_sc_raw, at_s_tr_pw_raw, at_s_va_pw_raw
    )
    at_c_tr_sc_norm, at_c_va_sc_norm, Pat_c_pw_tr, Pat_c_pw_va = _norm_edge_and_pw_tr_only(
        at_c_tr_sc_raw, at_c_va_sc_raw, at_c_tr_pw_raw, at_c_va_pw_raw
    )
    gc.collect()

    # =========================================================================
    # PHASE A: Family 1 (`Stage I Hand-Tuned Anchor` + 22-Ch Hodge + 3-Expert Short-Q1)
    #          Load ONLY Phase A Streams -> Run `va25` Track A/B & Protocol 1 -> Free 100%!
    # =========================================================================
    Bw_tr = build_length_design_basis(wlen_tr)
    Bw_va = build_length_design_basis(wlen_va)

    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_raw_tr = centered_logprobs(c80["oof_tr_qhid"], True)
        qh_raw_va = centered_logprobs(c80["S_va_qhid"], True)
        qf_raw_tr = centered_logprobs(c80["oof_tr_qfish"], True)
        qf_raw_va = centered_logprobs(c80["S_va_qfish"], True)
        qc_raw_tr = centered_logprobs(c80["oof_tr_qcov"], True)
        qc_raw_va = centered_logprobs(c80["S_va_qcov"], True)
        ob_raw_tr = centered_logprobs(c80["oof_tr_obs2"], True)
        ob_raw_va = centered_logprobs(c80["S_va_obs2"], True)

    target_tr_rms = float(np.sqrt(np.mean(qh_raw_tr ** 2)))
    qh_tr = qh_raw_tr.copy()
    _, _, Lrel_qh_tr, Lrel_qh_va, _ = oof_detrend_and_rel_length(qh_raw_tr, qh_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    qf_tr, qf_va, _, _, _ = oof_detrend_and_rel_length(qf_raw_tr, qf_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    qc_tr, qc_va, _, _, _ = oof_detrend_and_rel_length(qc_raw_tr, qc_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    ob_tr, ob_va, _, _, _ = oof_detrend_and_rel_length(ob_raw_tr, ob_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    del qh_raw_tr, qh_raw_va, qf_raw_tr, qf_raw_va, qc_raw_tr, qc_raw_va, ob_raw_tr, ob_raw_va

    with np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True) as s1:
        st_va = centered_logprobs(s1["p_va_st"])
        mx_va = centered_logprobs(s1["p_va_mixup"])
    with np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True) as v2b:
        kv_va = centered_logprobs(v2b["p_va"])
    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8:
        q8_tr, q8_va, _, _, _ = oof_detrend_and_rel_length(
            centered_logprobs(q8["oof_tr"]), centered_logprobs(q8["p_va"]), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        lora_tr_clp = centered_logprobs(ld["oof_tr_lora"])
        ll_tr, ll_va, Lrel_ll_tr, Lrel_ll_va, _ = oof_detrend_and_rel_length(
            lora_tr_clp, centered_logprobs(ld["p_va_lora"]), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
        ll_tr_m, ll_va_m, _ = fit_apply_tr_rms_scale(ll_tr, ll_va, target_tr_rms)
        lora_tr_scale = target_tr_rms / float(np.sqrt(np.maximum(np.mean(lora_tr_clp * lora_tr_clp), 1e-8)))
        lh23_va = centered_logprobs(ld["p_va_h23"]) * lora_tr_scale
        del lora_tr_clp, ll_tr, ll_va

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_comp = c255["tok_len_comp"].astype(np.float64)
        tl_tr = tl_comp[tr_idx].copy()
        tl_va = tl_comp[va_idx].copy()
        Sw_sh_tr, Sw_sh_va = group_center_with_tr_rms(
            c255["S_within_short_streams"][:, tr_idx], groups_tr, c255["S_within_short_streams"][:, va_idx], groups_va, target_tr_rms
        )
        Sw_all_tr, Sw_all_va = group_center_with_tr_rms(
            c255["S_within_all_streams"][:, tr_idx], groups_tr, c255["S_within_all_streams"][:, va_idx], groups_va, target_tr_rms
        )
        Sw_lg_tr, Sw_lg_va = group_center_with_tr_rms(
            c255["S_within_long_streams"][:, tr_idx], groups_tr, c255["S_within_long_streams"][:, va_idx], groups_va, target_tr_rms
        )
        helmert_models = {
            cn: {
                "classes": ct,
                "mu": c255[f"hm_mu_{cn}"].copy(),
                "var_a": c255[f"hm_va_{cn}"].copy(),
                "var_b": c255[f"hm_vb_{cn}"].copy(),
            }
            for cn, ct in DEFAULT_SIBLING_CLADES.items()
        }
        Z_cl_tr = {cn: c255[f"Z_{cn}"][tr_idx].astype(np.float32) for cn in DEFAULT_SIBLING_CLADES}
        Z_cl_va = {cn: c255[f"Z_{cn}"][va_idx].astype(np.float32) for cn in DEFAULT_SIBLING_CLADES}

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        q8_22k_tr, q8_22k_va, Lrel_q8_tr, Lrel_q8_va, _ = oof_detrend_and_rel_length(
            h1["oof_tr_wb_qwen3_8b"].astype(np.float64), h1["S_va_wb_qwen3_8b"].astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
        gm_22k_tr, gm_22k_va, Lrel_gm_tr, Lrel_gm_va, _ = oof_detrend_and_rel_length(
            h1["oof_tr_wb_gemma2_9b"].astype(np.float64), h1["S_va_wb_gemma2_9b"].astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
        q8_22k_tr, q8_22k_va, _ = fit_apply_tr_rms_scale(q8_22k_tr, q8_22k_va, target_tr_rms)
        gm_22k_tr, gm_22k_va, _ = fit_apply_tr_rms_scale(gm_22k_tr, gm_22k_va, target_tr_rms)
        q8_wsh_tr, q8_wsh_va = group_center_with_tr_rms(h1["S_within_sh_qwen3_8b"][tr_idx], groups_tr, h1["S_within_sh_qwen3_8b"][va_idx], groups_va, target_tr_rms)
        q8_wlg_tr, q8_wlg_va = group_center_with_tr_rms(h1["S_within_lg_qwen3_8b"][tr_idx], groups_tr, h1["S_within_lg_qwen3_8b"][va_idx], groups_va, target_tr_rms)
        gm_wsh_tr, gm_wsh_va = group_center_with_tr_rms(h1["S_within_sh_gemma2_9b"][tr_idx], groups_tr, h1["S_within_sh_gemma2_9b"][va_idx], groups_va, target_tr_rms)
        gm_wlg_tr, gm_wlg_va = group_center_with_tr_rms(h1["S_within_lg_gemma2_9b"][tr_idx], groups_tr, h1["S_within_lg_gemma2_9b"][va_idx], groups_va, target_tr_rms)
        gm_wop_tr, gm_wop_va = group_center_with_tr_rms(h1["S_within_open32_gemma2_9b"][tr_idx], groups_tr, h1["S_within_open32_gemma2_9b"][va_idx], groups_va, target_tr_rms)
        q8_wop_tr, q8_wop_va = group_center_with_tr_rms(h1["S_within_open32_qwen3_8b"][tr_idx], groups_tr, h1["S_within_open32_qwen3_8b"][va_idx], groups_va, target_tr_rms)
        p_h1 = [(int(a), int(b)) for a, b in h1["pairs"]]
        Pq8_tr, Pq8_va, _ = normalize_pair_bank_tr_only(h1["P_pairs_qwen3_8b"], tr_idx, groups_tr, va_idx, groups_va)
        Pgm_tr, Pgm_va, _ = normalize_pair_bank_tr_only(h1["P_pairs_gemma2_9b"], tr_idx, groups_tr, va_idx, groups_va)

    def _build_star_anchor(
        wlen: np.ndarray, st: np.ndarray, mx: np.ndarray, kv: np.ndarray,
        Sw_all: np.ndarray, Sw_sh: np.ndarray, Sw_lg: np.ndarray,
        q8_s: np.ndarray, qf_s: np.ndarray, qc_s: np.ndarray, ob_s: np.ndarray,
        q8_22k: np.ndarray, gm_22k: np.ndarray, q8_wsh: np.ndarray, q8_wlg: np.ndarray,
        gm_wsh: np.ndarray, gm_wlg: np.ndarray, q8_wop: np.ndarray, gm_wop: np.ndarray,
        lh23: np.ndarray, ll_m: np.ndarray,
    ) -> np.ndarray:
        g_sh = expit((135.0 - wlen) / 22.0)[:, None]
        g_vsh = expit((75.0 - wlen) / 15.0)[:, None]
        g_lg = 1.0 - g_sh
        H1_sh = 0.5 * (0.70 * q8_22k + 0.24 * q8_wsh + 0.06 * g_vsh * q8_wop) + 0.5 * (0.70 * gm_22k + 0.24 * gm_wsh + 0.06 * g_vsh * gm_wop)
        H1_lg = 0.5 * (0.76 * q8_22k + 0.24 * q8_wlg) + 0.5 * (0.76 * gm_22k + 0.24 * gm_wlg)
        aa = g_sh * (0.41 * st + 0.18 * mx + 0.08 * Sw_all + 0.05 * g_vsh * Sw_sh + 0.09 * kv + 0.07 * q8_s + 0.06 * qf_s + 0.03 * qc_s + 0.05 * ob_s) + g_lg * (0.74 * st + 0.06 * Sw_lg + 0.07 * q8_s + 0.04 * qf_s + 0.05 * qc_s + 0.04 * ob_s)
        aa -= aa.mean(-1, keepdims=True)
        S_a = g_sh * (0.78 * aa + 0.22 * H1_sh) + g_lg * ((0.86 * aa + 0.14 * H1_lg) * 0.84 + 0.10 * lh23 + 0.06 * ll_m)
        return S_a - S_a.mean(-1, keepdims=True)

    Sa_tr = _build_star_anchor(
        wlen_tr, qh_tr, qh_tr, qh_tr, Sw_all_tr, Sw_sh_tr, Sw_lg_tr, q8_tr, qf_tr, qc_tr, ob_tr,
        q8_22k_tr, gm_22k_tr, q8_wsh_tr, q8_wlg_tr, gm_wsh_tr, gm_wlg_tr, q8_wop_tr, gm_wop_tr, ll_tr_m, ll_tr_m,
    )
    Sa_va = _build_star_anchor(
        wlen_va, st_va, mx_va, kv_va, Sw_all_va, Sw_sh_va, Sw_lg_va, q8_va, qf_va, qc_va, ob_va,
        q8_22k_va, gm_22k_va, q8_wsh_va, q8_wlg_va, gm_wsh_va, gm_wlg_va, q8_wop_va, gm_wop_va, lh23_va, ll_va_m,
    )
    del (
        qh_tr, st_va, mx_va, kv_va, Sw_sh_tr, Sw_sh_va, Sw_lg_tr, Sw_lg_va,
        q8_tr, q8_va, qf_tr, qf_va, qc_tr, qc_va, ob_tr, ob_va,
        q8_wsh_tr, q8_wsh_va, q8_wlg_tr, q8_wlg_va, gm_wsh_tr, gm_wsh_va, gm_wlg_tr, gm_wlg_va,
        q8_wop_tr, q8_wop_va, gm_wop_tr, gm_wop_va, lh23_va,
    )
    gc.collect()

    Lrel_tr, Lrel_va, _ = fit_apply_tr_rms_scale(
        0.45 * Lrel_qh_tr + 0.20 * Lrel_ll_tr + 0.18 * Lrel_q8_tr + 0.17 * Lrel_gm_tr,
        0.45 * Lrel_qh_va + 0.20 * Lrel_ll_va + 0.18 * Lrel_q8_va + 0.17 * Lrel_gm_va,
        target_tr_rms,
    )
    for grps_x, Lr in ((groups_tr, Lrel_tr), (groups_va, Lrel_va)):
        for g in grps_x:
            if len(g) <= 1:
                Lr[np.asarray(g, dtype=np.int64)] = 0.0
    del Lrel_qh_tr, Lrel_qh_va, Lrel_ll_tr, Lrel_ll_va, Lrel_q8_tr, Lrel_q8_va, Lrel_gm_tr, Lrel_gm_va

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ctx_tr, sv_ctx_va, _ = fit_apply_tr_rms_scale(h2["S_tr_ctx_mlp"].astype(np.float64), h2["S_va_ctx_mlp"].astype(np.float64), target_tr_rms)
        sv_set_tr, sv_set_va, _ = fit_apply_tr_rms_scale(h2["S_tr_set_attn"].astype(np.float64), h2["S_va_set_attn"].astype(np.float64), target_tr_rms)
        M_sv_tr = np.zeros_like(sv_ctx_tr)
        M_sv_va = np.zeros_like(sv_ctx_va)
        for grps_s, Sc, Ss, Mo in ((groups_tr, h2["S_tr_ctx_mlp"], h2["S_tr_set_attn"], M_sv_tr), (groups_va, h2["S_va_ctx_mlp"], h2["S_va_set_attn"], M_sv_va)):
            Sm = 0.5 * Sc.astype(np.float64) + 0.5 * Ss.astype(np.float64)
            for g in grps_s:
                ii = np.asarray(g, dtype=np.int64)
                Mo[ii] = softmax(Sm[ii] / 2.2, axis=1) if len(ii) <= 1 else fast_permanent_marginals_and_logz(Sm[ii] / 2.2)[0]

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        pairs_base = [(int(a), int(b)) for a, b in cd["pairs"]]
        gam_base = cd["gammas_tr55_oos"].astype(np.float64)
        P_tr_base = cd["proj_tr"].astype(np.float64)
        P_va_base = cd["proj_va"].astype(np.float64)

    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
        Pctx_tr, Pctx_va, _ = normalize_pair_bank_tr_only(nl["P_ctx_28"], tr_idx, groups_tr, va_idx, groups_va)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        p28_g = [(int(a), int(b)) for a, b in gd["pairs_28"]]
        Pgd_tr, Pgd_va, _ = normalize_pair_bank_tr_only(gd["P_bidir_28"], tr_idx, groups_tr, va_idx, groups_va)

    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        Pt25_tr, Pt25_va, _ = normalize_pair_bank_tr_only(si_d["P_true25k"], tr_idx, groups_tr, va_idx, groups_va)

    g_sh_comp = expit((125.0 - tl_comp) / 25.0)[:, None]
    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        p28_ib = [(int(a), int(b)) for a, b in sib["pairs_28"]]
        P_qda_comp = sib["P_qda640_28_all"].astype(np.float64)
        P_off_comp = 0.70 * sib["P_joint5120_28_all"].astype(np.float64) + 0.30 * (
            g_sh_comp * sib["P_joint5120_28_sh"].astype(np.float64)
            + (1.0 - g_sh_comp) * sib["P_joint5120_28_lg"].astype(np.float64)
        )
        P_cl_comp = 0.70 * sib["P_clade2560_28_all"].astype(np.float64) + 0.30 * (
            g_sh_comp * sib["P_clade2560_28_sh"].astype(np.float64)
            + (1.0 - g_sh_comp) * sib["P_clade2560_28_lg"].astype(np.float64)
        )
    Pqda_tr, Pqda_va, _ = normalize_pair_bank_tr_only(P_qda_comp, tr_idx, groups_tr, va_idx, groups_va)
    Poff_tr, Poff_va, _ = normalize_pair_bank_tr_only(P_off_comp, tr_idx, groups_tr, va_idx, groups_va)
    Pcl_tr, Pcl_va, _ = normalize_pair_bank_tr_only(P_cl_comp, tr_idx, groups_tr, va_idx, groups_va)
    del P_qda_comp, P_off_comp, P_cl_comp

    with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
        S_bil_const = np.mean(bil["S_const_streams"].astype(np.float64), axis=0)
        S_bil_inter = np.mean(bil["S_inter_streams"].astype(np.float64), axis=0)
    P_bil_const_comp = np.column_stack([S_bil_const[:, a] - S_bil_const[:, b] for a, b in p28_ib])
    P_bil_inter_comp = np.column_stack([S_bil_inter[:, a] - S_bil_inter[:, b] for a, b in p28_ib])
    Pbilc_tr, Pbilc_va, _ = normalize_pair_bank_tr_only(P_bil_const_comp, tr_idx, groups_tr, va_idx, groups_va)
    Pbili_tr, Pbili_va, _ = normalize_pair_bank_tr_only(P_bil_inter_comp, tr_idx, groups_tr, va_idx, groups_va)
    del S_bil_const, S_bil_inter, P_bil_const_comp, P_bil_inter_comp, tl_comp, g_sh_comp
    gc.collect()
    _log_mem("02_phaseA_streams_ready")

    hard_clade_pairs = {
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    }
    base_active_set = {pairs_base[k] for k in range(len(pairs_base)) if gam_base[k] > 0}
    miss_idx = [i for i, ab in enumerate(p_si_all) if (ab in hard_clade_pairs and ab not in base_active_set)]

    S_ref_tr = Sa_tr.copy()
    for kb, (aa_i, bb_i) in enumerate(pairs_base):
        if gam_base[kb] > 0:
            S_ref_tr[:, aa_i] += 0.85 * gam_base[kb] * P_tr_base[:, kb]
            S_ref_tr[:, bb_i] -= 0.85 * gam_base[kb] * P_tr_base[:, kb]
    gm_m = calibrate_pair_gammas_on_oof(
        Pt25_tr[:, miss_idx], [p_si_all[i] for i in miss_idx], S_ref_tr, y_tr, p_tr,
        l2_reg=0.08, min_loss_gain=0.0005, min_pair_swap_acc=0.58,
    )
    del S_ref_tr
    Ptr_I1 = np.hstack([P_tr_base, Pt25_tr[:, miss_idx]])
    Pva_I1 = np.hstack([P_va_base, Pt25_va[:, miss_idx]])
    prs_I1 = list(pairs_base) + [p_si_all[i] for i in miss_idx]
    gam_I1 = np.concatenate([gam_base, gm_m * 0.55])

    def run_baseline_marginals_and_pass2_potentials(
        Su_in: np.ndarray,
        grps: Sequence[Sequence[int]],
        P_mat: np.ndarray,
        prs: List[Tuple[int, int]],
        gms: np.ndarray,
        Z_cl_sp: Dict[str, np.ndarray],
        tl_sp: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        plu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k_i, (a, b) in enumerate(prs):
            if gms[k_i] > 0:
                plu[(int(a), int(b))].append((k_i, float(gms[k_i])))
        M_out = np.zeros_like(Su_in, dtype=np.float64)
        Sw_out = Su_in.copy()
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
            Sw_out[idx] = Sw

            rr0, cc0 = linear_sum_assignment(-Mc)
            c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
            M_loc = Mc.copy()
            for cname, full_c, sub_c in CLADE_SCHEDULE:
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
                sc_p = np.zeros(len(perms))
                Ps = Pg[ch_r]
                for u in range(k):
                    for v in range(u + 1, k):
                        ca, cb = ch_c[u], ch_c[v]
                        for pk_i, gm in plu.get((ca, cb), ()):
                            sc_p += 0.5 * gm * (Ps[perms[:, u], pk_i] - Ps[perms[:, v], pk_i])
                        for pk_i, gm in plu.get((cb, ca), ()):
                            sc_p += 0.5 * gm * (Ps[perms[:, v], pk_i] - Ps[perms[:, u], pk_i])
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
                        ll_h = -0.5 * np.sum(
                            np.sum(Wp * Rp * Rp, axis=1)
                            - (np.sum(Wp * Rp, axis=1) ** 2) / np.maximum(np.sum(Wp, axis=1), 1e-12)
                            + np.sum(np.log(Vp), axis=1)
                            + np.log(np.maximum(np.sum(Wp, axis=1), 1e-12)),
                            axis=1,
                        )
                        sc_tot += (0.015 * float(np.mean(rg_w))) * (ll_h - np.mean(ll_h))
                pp = softmax(sc_tot / 0.55)
                MA = np.zeros((k, k))
                for u in range(k):
                    np.add.at(MA[:, u], perms[:, u], pp)
                in_s = np.sum(M_loc[ch_r][:, list(ch_c)], axis=1, keepdims=True)
                M_loc[np.ix_(ch_r, list(ch_c))] = MA * np.maximum(in_s, 0.5)
            M_out[idx] = M_loc
        return M_out, Sw_out

    def decode_mbr(
        M_ana: np.ndarray,
        Su_u: np.ndarray,
        grps: Sequence[Sequence[int]],
        wlen: np.ndarray,
        M_sv: Optional[np.ndarray] = None,
        b_sv: float = 0.06,
    ) -> np.ndarray:
        g_sv = expit((wlen - 68.0) / 14.0)[:, None]
        pr = np.argmax(Su_u, axis=1).astype(np.int64)
        for g in grps:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) <= 1:
                pr[ii] = np.argmax(Su_u[ii], axis=1)
                continue
            w1 = (b_sv * g_sv[ii]) if (M_sv is not None and b_sv > 0.0) else np.zeros((len(ii), 1))
            Mg = (1.0 - w1) * M_ana[ii] + (w1 * M_sv[ii] if (M_sv is not None and b_sv > 0.0) else 0.0)
            rr, cc = linear_sum_assignment(-Mg)
            pl = np.argmax(Mg, axis=1).astype(np.int64)
            for ri, ci in zip(rr, cc):
                pl[ri] = int(ci)
            pr[ii] = pl
        return pr

    M_I0_va, _ = run_baseline_marginals_and_pass2_potentials(Sa_va, groups_va, P_va_base, pairs_base, gam_base, Z_cl_va, tl_va)
    pr_I0_va = decode_mbr(M_I0_va, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
    aud_I0 = quartile_cycle_and_twin_audit(pr_I0_va, pr_I0_va, y_va, p_va, wlen_va, classes)
    del M_I0_va

    M_I1a_tr, Sw_p2_tr = run_baseline_marginals_and_pass2_potentials(Sa_tr, groups_tr, Ptr_I1, prs_I1, gam_I1, Z_cl_tr, tl_tr)
    M_I1a_va, Sw_p2_va = run_baseline_marginals_and_pass2_potentials(Sa_va, groups_va, Pva_I1, prs_I1, gam_I1, Z_cl_va, tl_va)
    pr_I1a_va = decode_mbr(M_I1a_va, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)
    aud_I1a = quartile_cycle_and_twin_audit(pr_I1a_va, pr_I0_va, y_va, p_va, wlen_va, classes)

    clade_pair_specs, penalty_long, penalty_mid, idx_map = build_stage_j_parameter_maps()
    n_tot_params = len(penalty_long)
    pair_maps = {
        "pm_si": {ab: k for k, ab in enumerate(p_si_all)},
        "pm_28": {ab: k for k, ab in enumerate(p28_si)},
        "pm_ib": {ab: k for k, ab in enumerate(p28_ib)},
        "pm_h1": {ab: k for k, ab in enumerate(p_h1)},
        "pm_nl": {ab: k for k, ab in enumerate(p28_nl)},
        "pm_g": {ab: k for k, ab in enumerate(p28_g)},
        "pm_ce": {ab: k for k, ab in enumerate(p28_ce)},
        "pm_at": {ab: k for k, ab in enumerate(p28_ce)},
    }

    pk_tr_A = {
        "Sa": Sa_tr, "ll": ll_tr_m, "q8k": q8_22k_tr, "gmk": gm_22k_tr, "swa": Sw_all_tr, "svc": sv_ctx_tr, "svs": sv_set_tr,
        "Pt25": Pt25_tr, "Pq8": Pq8_tr, "Pgm": Pgm_tr, "Pctx": Pctx_tr, "Pgd": Pgd_tr, "Lr": Lrel_tr,
        "fixed4_edge_index": f4_eidx_tr, "fixed4_edge_scores": f4_esc_tr,
        "Pqda": Pqda_tr, "Poff": Poff_tr, "Pcl": Pcl_tr, "Pbilc": Pbilc_tr, "Pbili": Pbili_tr,
        "ce_edge_index": ce_eidx_tr, "ce_edge_scores": ce_tr_sc_norm, "Pce_pw": Pce_pw_tr,
        "at_edge_index": at_eidx_tr, "at_single_scores": at_s_tr_sc_norm, "at_cross_scores": at_c_tr_sc_norm,
        "Pat_single_pw": Pat_s_pw_tr, "Pat_cross_pw": Pat_c_pw_tr,
    }
    pk_va_A = {
        "Sa": Sa_va, "ll": ll_va_m, "q8k": q8_22k_va, "gmk": gm_22k_va, "swa": Sw_all_va, "svc": sv_ctx_va, "svs": sv_set_va,
        "Pt25": Pt25_va, "Pq8": Pq8_va, "Pgm": Pgm_va, "Pctx": Pctx_va, "Pgd": Pgd_va, "Lr": Lrel_va,
        "fixed4_edge_index": f4_eidx_va, "fixed4_edge_scores": f4_esc_va,
        "Pqda": Pqda_va, "Poff": Poff_va, "Pcl": Pcl_va, "Pbilc": Pbilc_va, "Pbili": Pbili_va,
        "ce_edge_index": ce_eidx_va, "ce_edge_scores": ce_va_sc_norm, "Pce_pw": Pce_pw_va,
        "at_edge_index": at_eidx_va, "at_single_scores": at_s_va_sc_norm, "at_cross_scores": at_c_va_sc_norm,
        "Pat_single_pw": Pat_s_pw_va, "Pat_cross_pw": Pat_c_pw_va,
    }

    rng_s = np.random.default_rng(2026)
    by_pva: Dict[str, List[int]] = defaultdict(list)
    for ii, pid in enumerate(p_va):
        by_pva[str(pid)].append(ii)
    m1_idx = np.array([rng_s.choice(idxs) for idxs in by_pva.values()], dtype=np.int64)
    _, grps_m1, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix([texts_va[i] for i in m1_idx]))
    assert all(len(g) == 1 for g in grps_m1)
    M_m1, Sw_m1 = run_baseline_marginals_and_pass2_potentials(
        Sa_va[m1_idx], grps_m1, Pva_I1[m1_idx], prs_I1, gam_I1,
        {cn: Z_cl_va[cn][m1_idx] for cn in DEFAULT_SIBLING_CLADES}, tl_va[m1_idx],
    )
    pk_m1: Dict[str, Any] = {"Sa": Sa_va[m1_idx]}
    m1_bundles = precache_stage_j_inference_bundles(
        M_m1, Sw_m1, pk_m1, spec_models, pair_maps, idx_map, n_tot_params, grps_m1, tl_va[m1_idx], wlen_va[m1_idx], enable_soft_clade=True
    )
    del pk_m1, Sw_m1, Z_cl_tr, Z_cl_va, Ptr_I1, Pva_I1, P_tr_base, P_va_base
    helmert_models.clear()
    gc.collect()

    t_cache = time.time()
    tr_train_cache = precache_stage_j_training_designs(pk_tr_A, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, y_tr, tl_tr)
    tr_inf_soft = precache_stage_j_inference_bundles(
        M_I1a_tr, Sw_p2_tr, pk_tr_A, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, tl_tr, wlen_tr, enable_soft_clade=True
    )
    tr_inf_hard = [[b for b in g_b if len(b) == 1 and b[0].is_hard_locked] for g_b in tr_inf_soft]
    del pk_tr_A, Sw_p2_tr

    va_train_cache = precache_stage_j_training_designs(pk_va_A, spec_models, pair_maps, idx_map, n_tot_params, groups_va, y_va, tl_va)
    va_inf_soft = precache_stage_j_inference_bundles(
        M_I1a_va, Sw_p2_va, pk_va_A, spec_models, pair_maps, idx_map, n_tot_params, groups_va, tl_va, wlen_va, enable_soft_clade=True
    )
    va_inf_hard = [[b for b in g_b if len(b) == 1 and b[0].is_hard_locked] for g_b in va_inf_soft]
    del (
        pk_va_A, Sw_p2_va,
        ll_tr_m, ll_va_m, q8_22k_tr, q8_22k_va, gm_22k_tr, gm_22k_va,
        Sw_all_tr, Sw_all_va, sv_ctx_tr, sv_ctx_va, sv_set_tr, sv_set_va,
        Pt25_tr, Pt25_va, Pq8_tr, Pq8_va, Pgm_tr, Pgm_va, Pctx_tr, Pctx_va, Pgd_tr, Pgd_va, Lrel_tr, Lrel_va,
        Pqda_tr, Pqda_va, Poff_tr, Poff_va, Pcl_tr, Pcl_va, Pbilc_tr, Pbilc_va, Pbili_tr, Pbili_va,
    )
    gc.collect()
    _log_mem("03_phaseA_22ch_hodge_designs_cached")

    n_va_mid = sum(1 for g_b in va_inf_hard for b in g_b if len(b) == 1 and 95.0 <= b[0].mean_tok_len < 155.0)
    n_va_long = sum(1 for g_b in va_inf_hard for b in g_b if len(b) == 1 and b[0].mean_tok_len >= 155.0)
    n_va_soft = sum(1 for g_b in va_inf_soft for b in g_b if not b[0].is_hard_locked)
    print(f"[Pre-Cached 22-Ch Hodge Designs in {time.time()-t_cache:.2f}s] va25 clades: mid(95..155)={n_va_mid}, long(>=155)={n_va_long}, soft={n_va_soft}", flush=True)

    decode_tr_fn = lambda M_c: decode_mbr(M_c, Sa_tr, groups_tr, wlen_tr, M_sv_tr, b_sv=0.06)
    decode_va_fn = lambda M_c: decode_mbr(M_c, Sa_va, groups_va, wlen_va, M_sv_va, b_sv=0.06)

    pmask_core13 = active_channel_param_mask(CORE_13_CHANNELS, n_tot_params, clade_pair_specs, idx_map)
    pmask_core11_0m = active_channel_param_mask(CORE_11_0MOE_CHANNELS, n_tot_params, clade_pair_specs, idx_map)
    pmask_mid12 = active_channel_param_mask(MIDBAND_CORE_CHANNELS, n_tot_params, clade_pair_specs, idx_map)
    pmask_core15_ce = active_channel_param_mask(CORE_15_WITH_CROSS_ENCODER, n_tot_params, clade_pair_specs, idx_map)
    pmask_mid14_ce = active_channel_param_mask(MIDBAND_WITH_CROSS_ENCODER, n_tot_params, clade_pair_specs, idx_map)

    specs_5_qda = build_pair_only_candidate_columns(NEW_OPENPOOL_5_CHANNELS, clade_pair_specs, idx_map)
    specs_4_ce_at = build_pair_only_candidate_columns(CE_AND_ATTN_4_CHANNELS, clade_pair_specs, idx_map)
    specs_9_all = build_pair_only_candidate_columns(ALL_NEW_9_SPECIALIST_CHANNELS, clade_pair_specs, idx_map)
    cols_5_qda = [ip for ip, _, _, _ in specs_5_qda]
    cols_4_ce_at = [ip for ip, _, _, _ in specs_4_ce_at]
    cols_9_all = [ip for ip, _, _, _ in specs_9_all]
    ip_to_label = {ip: f"{STAGE_J_CHANNEL_NAMES[s_i]}[{classes[ca]} <-> {classes[cb]}]" for ip, s_i, ca, cb in specs_9_all}

    ladder_specs = [
        ("I4_Baseline_13Ch_Q4Hodge_Tr55RMS", pmask_core13, pmask_mid12, (), False, False, False),
        ("J1_Plus_TScreened_QDA_OffDiag_IntraClade_Bilinear_Q4Hodge", pmask_core13, pmask_mid12, cols_5_qda, True, False, False),
        ("J2_Plus_TwoBand_Q2Q3_Q4_Hodge", pmask_core13, pmask_mid12, cols_5_qda, True, True, False),
        ("J3_Plus_SoftClade_LaplaceMarginalizer", pmask_core13, pmask_mid12, cols_5_qda, True, True, True),
        ("J4_Diagnostic_Unscreened15Ch_CrossEncoder_Q4Hodge", pmask_core15_ce, pmask_mid14_ce, cols_5_qda, True, False, False),
        ("J7a_Core13_Plus_TScreened_CE_And_VFreeQKT_Q4Hodge", pmask_core13, pmask_mid12, cols_4_ce_at, True, False, False),
        ("J7b_Core13_Plus_TScreened_All9Specialists_22Ch_Q4Hodge", pmask_core13, pmask_mid12, cols_9_all, True, False, False),
    ]

    track_a_results: Dict[str, Any] = {
        "I0_Reference_Tr55RMS": aud_I0,
        "I1a_Clean25600D_Pass2_Tr55RMS": aud_I1a,
    }
    track_b_results: Dict[str, Any] = {}

    core_cache_a: Dict[bytes, Any] = {}
    nested_cache_b: Dict[Tuple[int, bytes], Any] = {}
    saved_M_va_A: Dict[str, np.ndarray] = {}
    saved_M_va_B: Dict[str, np.ndarray] = {}
    saved_M_tr_oof_A: Dict[str, np.ndarray] = {}
    final_th_long_A = np.zeros(n_tot_params, dtype=np.float64)

    for run_name, pm_c, pm_m, cand_cols, use_res_boost, use_twoband, use_softclade in ladder_specs:
        fit_A = fit_select_track_a_multiband(
            M_I1a_tr, groups_tr, y_tr, p_tr, tr_train_cache, tr_inf_hard, tr_inf_soft,
            pm_c, pm_m, penalty_long, penalty_mid, decode_tr_fn,
            cand_new_pair_cols=cand_cols,
            enable_residual_boost=use_res_boost,
            enable_twoband=use_twoband,
            enable_softclade=use_softclade,
            core_cache=core_cache_a,
        )
        va_bundles_A = va_inf_soft if (use_softclade and fit_A["eta_soft"] > 0.0) else va_inf_hard
        M_va_A = apply_multiband_softclade_hodge(
            M_I1a_va, groups_va, va_bundles_A, fit_A["theta_long"], fit_A["theta_mid"],
            eta_mid=fit_A["eta_mid"], eta_soft=fit_A["eta_soft"],
        )
        aud_A = quartile_cycle_and_twin_audit(decode_va_fn(M_va_A), pr_I0_va, y_va, p_va, wlen_va, classes)
        aud_A.update({
            "lam_long_tr55_cv": fit_A["lam_long"],
            "residual_boost_cfg_tr55_cv": fit_A["residual_boost_cfg"],
            "n_screened_new_pair_coords": fit_A["n_screened_new_pair_coords"],
            "screened_new_pair_coords": [ip_to_label[ip] for ip in fit_A["screened_new_pair_param_ids"][:16]],
            "lam_mid_tr55_cv": fit_A["lam_mid"],
            "eta_mid_tr55_cv": fit_A["eta_mid"],
            "eta_soft_tr55_cv": fit_A["eta_soft"],
            "df_eff_long": fit_A["df_eff_long"],
            "tr55_5fold_cv_ba_pct": fit_A["tr55_5fold_cv_ba_pct"],
        })
        track_a_results[run_name] = aud_A

        M_va_B_oof, fold_logs_B = fit_predict_nested_track_b_multiband(
            M_I1a_va, groups_va, y_va, p_va, tr_train_cache, va_train_cache,
            va_inf_hard, va_inf_soft, pm_c, pm_m, penalty_long, penalty_mid, decode_va_fn,
            oof_core_by_gid_tr=fit_A["oof_core_by_gid_tr"],
            cand_new_pair_cols=cand_cols,
            enable_residual_boost=use_res_boost,
            enable_twoband=use_twoband,
            enable_softclade=use_softclade,
            nested_core_cache=nested_cache_b,
        )
        aud_B = quartile_cycle_and_twin_audit(decode_va_fn(M_va_B_oof), pr_I0_va, y_va, p_va, wlen_va, classes)
        aud_B["nested_outer_fold_selections"] = fold_logs_B
        track_b_results[run_name] = aud_B

        if run_name in (
            "I4_Baseline_13Ch_Q4Hodge_Tr55RMS",
            "J7a_Core13_Plus_TScreened_CE_And_VFreeQKT_Q4Hodge",
            "J7b_Core13_Plus_TScreened_All9Specialists_22Ch_Q4Hodge",
        ):
            saved_M_va_A[run_name] = M_va_A.copy()
            saved_M_va_B[run_name] = M_va_B_oof.copy()
            if run_name == "I4_Baseline_13Ch_Q4Hodge_Tr55RMS":
                final_th_long_A = fit_A["theta_long"].copy()
                M_i4_tr_oof = M_I1a_tr.copy()
                for gi_t, th_t in fit_A["oof_core_by_gid_tr"].items():
                    M_i4_tr_oof = apply_multiband_softclade_hodge(
                        M_i4_tr_oof, groups_tr, tr_inf_hard, th_t, None, 0.0, 0.0, group_subset={gi_t}
                    )
                saved_M_tr_oof_A["I4"] = M_i4_tr_oof
        if run_name == "J3_Plus_SoftClade_LaplaceMarginalizer":
            z_p_chk = np.zeros(n_tot_params, dtype=np.float64)
            M_zero_soft = apply_multiband_softclade_hodge(M_I1a_va, groups_va, va_inf_soft, z_p_chk, z_p_chk, eta_mid=1.0, eta_soft=1.0)
            zero_soft_diff = float(np.max(np.abs(M_zero_soft - M_I1a_va)))
            del M_zero_soft, z_p_chk
            tr_inf_soft = None
            va_inf_soft = None
            gc.collect()

    _log_mem("04_phaseA_va25_hodge_ladder_done")

    # `@verifier` `#117` Undiluted `M_I4` + `< 95`-Token `Q1` Short-Band Multi-Expert Boosters:
    banks_ce_tr = [(ce_eidx_tr, ce_tr_sc_norm, Pce_pw_tr)]
    banks_ce_va = [(ce_eidx_va, ce_va_sc_norm, Pce_pw_va)]
    banks_at_tr = [(at_eidx_tr, at_s_tr_sc_norm, Pat_s_pw_tr), (at_eidx_tr, at_c_tr_sc_norm, Pat_c_pw_tr)]
    banks_at_va = [(at_eidx_va, at_s_va_sc_norm, Pat_s_pw_va), (at_eidx_va, at_c_va_sc_norm, Pat_c_pw_va)]
    banks_3_tr = banks_ce_tr + banks_at_tr
    banks_3_va = banks_ce_va + banks_at_va
    expert_3_names = ("CrossEncoder_Twins", "VFree_QKT_Single", "VFree_QKT_Cross")

    M_ref_q1_tr = saved_M_tr_oof_A["I4"]
    G_ce_tr = fit_multichannel_short_clade_gammas(M_ref_q1_tr, groups_tr, y_tr, p28_ce, banks_ce_tr)
    G_at_tr = fit_multichannel_short_clade_gammas(M_ref_q1_tr, groups_tr, y_tr, p28_ce, banks_at_tr)
    G_3_tr = fit_multichannel_short_clade_gammas(M_ref_q1_tr, groups_tr, y_tr, p28_ce, banks_3_tr)

    outer_va_splits = list(GroupKFold(n_splits=5).split(Sa_va, y_va, groups=p_va))
    short_q1_specs = [
        ("J5a_CleanI4_Plus_ShortQ1_CrossEncoder_Only", "I4_Baseline_13Ch_Q4Hodge_Tr55RMS", G_ce_tr, banks_ce_va, ("CrossEncoder_Twins",)),
        ("J5b_CleanI4_Plus_ShortQ1_VFree_QKT_AttnTopo_Only", "I4_Baseline_13Ch_Q4Hodge_Tr55RMS", G_at_tr, banks_at_va, ("VFree_QKT_Single", "VFree_QKT_Cross")),
        ("J5c_CleanI4_Plus_ShortQ1_CrossEncoder_And_VFree_QKT_AttnTopo", "I4_Baseline_13Ch_Q4Hodge_Tr55RMS", G_3_tr, banks_3_va, expert_3_names),
        ("J8a_TScreened_CE_VFreeQKT_Q4Hodge_Plus_ShortQ1_3Expert", "J7a_Core13_Plus_TScreened_CE_And_VFreeQKT_Q4Hodge", G_3_tr, banks_3_va, expert_3_names),
        ("J8b_Unified22Ch_TScreened_All9_Q4Hodge_Plus_ShortQ1_3Expert", "J7b_Core13_Plus_TScreened_All9Specialists_22Ch_Q4Hodge", G_3_tr, banks_3_va, expert_3_names),
    ]

    for q1_name, base_key, G_tr_use, b_va_use, exp_lbls in short_q1_specs:
        M_q1_A = apply_multichannel_short_clade_booster(
            saved_M_va_A[base_key], groups_va, tl_va, p28_ce, G_tr_use, b_va_use, max_tl_gate=95.0, step_scale=0.45
        )
        aud_q1_A = quartile_cycle_and_twin_audit(decode_va_fn(M_q1_A), pr_I0_va, y_va, p_va, wlen_va, classes)
        aud_q1_A["active_tr55_short_q1_pair_gammas"] = {
            f"{classes[a]} <-> {classes[b]}": {
                exp_lbls[e_i]: round(float(G_tr_use[k, e_i]), 4)
                for e_i in range(G_tr_use.shape[1]) if G_tr_use[k, e_i] > 0.0
            }
            for k, (a, b) in enumerate(p28_ce) if np.any(G_tr_use[k] > 0.0)
        }
        track_a_results[q1_name] = aud_q1_A

        M_q1_B = saved_M_va_B[base_key].copy()
        for itr_v, iva_v in outer_va_splits:
            itr_s, iva_s = set(itr_v.tolist()), set(iva_v.tolist())
            ot_g = {gi for gi, g in enumerate(groups_va) if all(int(r) in itr_s for r in g)}
            ov_g = {gi for gi, g in enumerate(groups_va) if any(int(r) in iva_s for r in g)}
            G_va_ot = fit_multichannel_short_clade_gammas(
                saved_M_va_B[base_key], groups_va, y_va, p28_ce, b_va_use, active_group_ids=ot_g
            )
            G_fold = (81.0 * G_tr_use + float(len(ot_g)) * G_va_ot) / float(81 + max(len(ot_g), 1))
            M_q1_B = apply_multichannel_short_clade_booster(
                M_q1_B, groups_va, tl_va, p28_ce, G_fold, b_va_use, max_tl_gate=95.0, step_scale=0.45, group_subset=ov_g
            )
        track_b_results[q1_name] = quartile_cycle_and_twin_audit(decode_va_fn(M_q1_B), pr_I0_va, y_va, p_va, wlen_va, classes)

    z_param = np.zeros(n_tot_params, dtype=np.float64)
    M_zero_hard = apply_multiband_softclade_hodge(M_I1a_va, groups_va, va_inf_hard, z_param, z_param, eta_mid=1.0, eta_soft=1.0)
    M_zero_mc = apply_multichannel_short_clade_booster(
        M_I1a_va, groups_va, tl_va, p28_ce, np.zeros((len(p28_ce), 3)), banks_3_va, max_tl_gate=155.0
    )
    zero_max_diff = float(max(
        zero_soft_diff,
        np.max(np.abs(M_zero_hard - M_I1a_va)),
        np.max(np.abs(M_zero_mc - M_I1a_va)),
    ))
    assert zero_max_diff == 0.0

    M_m1_h = apply_multiband_softclade_hodge(M_m1, grps_m1, m1_bundles, final_th_long_A, None, eta_mid=0.5, eta_soft=0.5)
    banks_3_m1 = [
        ({}, np.zeros((0, len(p28_ce)), dtype=np.float32), group_center_pair_projections(Pce_pw_va[m1_idx], grps_m1)),
        ({}, np.zeros((0, len(p28_ce)), dtype=np.float32), group_center_pair_projections(Pat_s_pw_va[m1_idx], grps_m1)),
        ({}, np.zeros((0, len(p28_ce)), dtype=np.float32), group_center_pair_projections(Pat_c_pw_va[m1_idx], grps_m1)),
    ]
    M_m1_h = apply_multichannel_short_clade_booster(
        M_m1_h, grps_m1, tl_va[m1_idx], p28_ce, G_3_tr, banks_3_m1, max_tl_gate=155.0, step_scale=0.50
    )
    pr_m1 = decode_mbr(M_m1_h, Sa_va[m1_idx], grps_m1, wlen_va[m1_idx], M_sv_va[m1_idx], b_sv=0.06)
    m1_perturbs = int(np.sum(pr_m1 != np.argmax(Sa_va[m1_idx], axis=1)))
    assert m1_perturbs == 0

    del M_zero_hard, M_zero_mc, m1_bundles, M_m1, M_m1_h, core_cache_a, nested_cache_b, saved_M_va_A, saved_M_va_B, saved_M_tr_oof_A, decode_tr_fn, decode_va_fn
    gc.collect()

    # Protocol 1: Fixed-Anchor `119`-Prompt (`tr55 U va25`, `N = 2,141`, `0` `te20` Touch!) `10x5`-Fold Rotated CV
    t_rot1 = time.time()
    n_tr = len(y_tr)
    n_g_tr = len(groups_tr)
    y_dev = np.concatenate([y_tr, y_va])
    p_dev = np.concatenate([p_tr, p_va])
    tl_dev = np.concatenate([tl_tr, tl_va])
    wlen_dev = np.concatenate([wlen_tr, wlen_va])
    Sa_dev = np.vstack([Sa_tr, Sa_va])
    M_I1a_dev = np.vstack([M_I1a_tr, M_I1a_va])
    M_sv_dev = np.vstack([M_sv_tr, M_sv_va])

    groups_dev: List[List[int]] = [list(g) for g in groups_tr] + [[int(r) + n_tr for r in g] for g in groups_va]
    inf_hard_dev = list(tr_inf_hard) + list(va_inf_hard)
    train_cache_dev = list(tr_train_cache) + [(gi + n_g_tr, mtl, b, H, t, w) for gi, mtl, b, H, t, w in va_train_cache]
    del tr_train_cache, va_train_cache, tr_inf_hard, va_inf_hard, M_I1a_tr, M_I1a_va, Sa_tr, Sa_va
    gc.collect()

    def _merge_dev_edge_index_and_raw(
        eidx_t: Dict[Tuple[int, int], int], eidx_v: Dict[Tuple[int, int], int], sc_t: np.ndarray, sc_v: np.ndarray
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray]:
        nt_e = len(sc_t)
        sc_d = np.vstack([sc_t, sc_v]).astype(np.float32)
        eidx_d = dict(eidx_t)
        e_owner_gid = np.zeros(len(sc_d), dtype=np.int32)
        r2gid = np.zeros(len(y_dev), dtype=np.int32)
        for gi_d, grp_d in enumerate(groups_dev):
            for r_d in grp_d:
                r2gid[int(r_d)] = int(gi_d)
        for (u_t, _), ei_t in eidx_t.items():
            e_owner_gid[int(ei_t)] = r2gid[int(u_t)]
        for (u_v, v_v), ei_v in eidx_v.items():
            eidx_d[(int(u_v) + n_tr, int(v_v) + n_tr)] = int(ei_v) + nt_e
            e_owner_gid[int(ei_v) + nt_e] = r2gid[int(u_v) + n_tr]
        return eidx_d, sc_d, e_owner_gid

    ce_eidx_dev, ce_sc_raw_dev, ce_edge_gid_dev = _merge_dev_edge_index_and_raw(ce_eidx_tr, ce_eidx_va, ce_tr_sc_raw, ce_va_sc_raw)
    at_eidx_dev, at_s_sc_raw_dev, at_edge_gid_dev = _merge_dev_edge_index_and_raw(at_eidx_tr, at_eidx_va, at_s_tr_sc_raw, at_s_va_sc_raw)
    _, at_c_sc_raw_dev, _ = _merge_dev_edge_index_and_raw(at_eidx_tr, at_eidx_va, at_c_tr_sc_raw, at_c_va_sc_raw)
    ce_pw_raw_dev = np.vstack([ce_tr_pw_raw, ce_va_pw_raw]).astype(np.float32)
    at_s_pw_raw_dev = np.vstack([at_s_tr_pw_raw, at_s_va_pw_raw]).astype(np.float32)
    at_c_pw_raw_dev = np.vstack([at_c_tr_pw_raw, at_c_va_pw_raw]).astype(np.float32)
    del ce_tr_sc_raw, ce_va_sc_raw, at_s_tr_sc_raw, at_s_va_sc_raw, at_c_tr_sc_raw, at_c_va_sc_raw
    del ce_tr_pw_raw, ce_va_pw_raw, at_s_tr_pw_raw, at_s_va_pw_raw, at_c_tr_pw_raw, at_c_va_pw_raw

    def _build_fold_3banks_dev(tr_gids_set: set) -> List[Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray]]:
        tr_rows_b = np.array([int(r) for gi in tr_gids_set for r in groups_dev[gi]], dtype=np.int64)
        tr_garr = np.fromiter(tr_gids_set, dtype=np.int32)
        tr_mask_ce = np.isin(ce_edge_gid_dev, tr_garr)
        tr_mask_at = np.isin(at_edge_gid_dev, tr_garr)
        out_b: List[Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray]] = []
        for eidx_d, sc_raw_d, m_tr_e, pw_raw_d in (
            (ce_eidx_dev, ce_sc_raw_dev, tr_mask_ce, ce_pw_raw_dev),
            (at_eidx_dev, at_s_sc_raw_dev, tr_mask_at, at_s_pw_raw_dev),
            (at_eidx_dev, at_c_sc_raw_dev, tr_mask_at, at_c_pw_raw_dev),
        ):
            sd_e = np.maximum(np.std(sc_raw_d[m_tr_e].astype(np.float64), axis=0, keepdims=True), 1e-6)
            sc_n = (sc_raw_d.astype(np.float64) / sd_e).astype(np.float32)
            pw_c = group_center_pair_projections(pw_raw_d.astype(np.float64), groups_dev)
            sd_pw = np.maximum(np.std(pw_c[tr_rows_b], axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            out_b.append((eidx_d, sc_n, pw_c / sd_pw))
        return out_b

    decode_dev_fn = lambda M_c: decode_mbr(M_c, Sa_dev, groups_dev, wlen_dev, M_sv_dev, b_sv=0.06)
    pr_I1a_dev = decode_dev_fn(M_I1a_dev)
    aud_I1a_dev = quartile_cycle_and_twin_audit(pr_I1a_dev, pr_I1a_dev, y_dev, p_dev, wlen_dev, classes)

    rot1_models = (
        "I1a_Pass2_CladeHelmert",
        "I4_Clean13Ch_Q4Hodge",
        "J1_Plus_TScreened_QDA_Bilinear_Q4Hodge",
        "J5a_CleanI4_Plus_ShortQ1_CrossEncoder_Only",
        "J5b_CleanI4_Plus_ShortQ1_VFree_QKT_AttnTopo_Only",
        "J5c_CleanI4_Plus_ShortQ1_CrossEncoder_And_VFree_QKT",
        "J8a_TScreened_CE_VFreeQKT_Q4Hodge_Plus_ShortQ1_3Expert",
        "J8b_Unified22Ch_TScreened_All9_Q4Hodge_Plus_ShortQ1_3Expert",
    )
    rot1_per_seed: Dict[str, List[Dict[str, Any]]] = {m_nm: [] for m_nm in rot1_models}
    pen_l_13 = penalty_long[pmask_core13]
    pen_l_11_0m = penalty_long[pmask_core11_0m]
    n_groups_dev = len(groups_dev)
    unique_pids_dev = sorted({str(pid) for pid in p_dev})
    assert len(unique_pids_dev) == 119
    group_maj_pid = [Counter(str(p_dev[int(r)]) for r in grp).most_common(1)[0][0] for grp in groups_dev]

    for rot_seed in range(100, 110):
        rng_rot = np.random.default_rng(rot_seed)
        perm_pids = [unique_pids_dev[int(i)] for i in rng_rot.permutation(len(unique_pids_dev))]
        pid_fold_bins = [set(arr.tolist()) for arr in np.array_split(np.asarray(perm_pids, dtype=object), 5)]

        M_oof = {m_nm: M_I1a_dev.copy() for m_nm in rot1_models if m_nm != "I1a_Pass2_CladeHelmert"}
        for f_idx in range(5):
            val_pid_set = pid_fold_bins[f_idx]
            val_gids = {gi for gi in range(n_groups_dev) if group_maj_pid[gi] in val_pid_set}
            tr_gids = {gi for gi in range(n_groups_dev) if all(str(p_dev[int(r)]) not in val_pid_set for r in groups_dev[gi])}
            val_pids = {str(p_dev[r]) for gi in val_gids for r in groups_dev[gi]}
            tr_pids = {str(p_dev[r]) for gi in tr_gids for r in groups_dev[gi]}
            assert tr_pids.isdisjoint(val_pids)

            exs_13 = [(b, H, t, w) for gi, _, b, H, t, w in train_cache_dev if gi in tr_gids]
            bk_13, sc_13 = _pack_hodge_buckets(exs_13, col_mask=pmask_core13)
            del exs_13
            th13 = np.zeros(n_tot_params, dtype=np.float64)
            th13[pmask_core13] = _solve_hodge_theta_on_buckets(bk_13, sc_13, pen_l_13, lam=14.0)
            del bk_13

            tr_pids_sorted = sorted(tr_pids)
            in_pid_bins = [
                set(arr.tolist())
                for arr in np.array_split(
                    np.asarray([tr_pids_sorted[int(i)] for i in rng_rot.permutation(len(tr_pids_sorted))], dtype=object), 4
                )
            ]
            oof13_in: Dict[int, np.ndarray] = {}
            for ib_pids in in_pid_bins:
                ib = {gi for gi in tr_gids if group_maj_pid[gi] in ib_pids}
                it_in = {gi for gi in tr_gids if all(str(p_dev[int(r)]) not in ib_pids for r in groups_dev[gi])}
                e_i = [(b, H, t, w) for gi, _, b, H, t, w in train_cache_dev if gi in it_in]
                b13_i, s13_i = _pack_hodge_buckets(e_i, col_mask=pmask_core13)
                del e_i
                t13_i = np.zeros(n_tot_params, dtype=np.float64)
                t13_i[pmask_core13] = _solve_hodge_theta_on_buckets(b13_i, s13_i, pen_l_13, lam=14.0)
                del b13_i
                for gi_v in ib:
                    oof13_in[gi_v] = t13_i

            sub_recs_rot = [rec for rec in train_cache_dev if rec[0] in tr_gids]
            th_J1_f, _ = screen_and_fit_residual_pair_boost(sub_recs_rot, oof13_in, th13, cols_5_qda, min_t_stat=1.25, lam_residual=6.0)
            th_J7a_f, _ = screen_and_fit_residual_pair_boost(sub_recs_rot, oof13_in, th13, cols_4_ce_at, min_t_stat=1.25, lam_residual=6.0)
            th_J7b_f, _ = screen_and_fit_residual_pair_boost(sub_recs_rot, oof13_in, th13, cols_9_all, min_t_stat=1.25, lam_residual=6.0)
            del sub_recs_rot, oof13_in

            M_oof["I4_Clean13Ch_Q4Hodge"] = apply_multiband_softclade_hodge(
                M_oof["I4_Clean13Ch_Q4Hodge"], groups_dev, inf_hard_dev, th13, None, 0.0, 0.0, group_subset=val_gids
            )
            M_oof["J1_Plus_TScreened_QDA_Bilinear_Q4Hodge"] = apply_multiband_softclade_hodge(
                M_oof["J1_Plus_TScreened_QDA_Bilinear_Q4Hodge"], groups_dev, inf_hard_dev, th_J1_f, None, 0.0, 0.0, group_subset=val_gids
            )
            M_j7a_val = apply_multiband_softclade_hodge(M_I1a_dev, groups_dev, inf_hard_dev, th_J7a_f, None, 0.0, 0.0, group_subset=val_gids)
            M_j7b_val = apply_multiband_softclade_hodge(M_I1a_dev, groups_dev, inf_hard_dev, th_J7b_f, None, 0.0, 0.0, group_subset=val_gids)

            banks_f = _build_fold_3banks_dev(tr_gids)
            G_ce_f = fit_multichannel_short_clade_gammas(M_I1a_dev, groups_dev, y_dev, p28_ce, banks_f[:1], active_group_ids=tr_gids)
            G_at_f = fit_multichannel_short_clade_gammas(M_I1a_dev, groups_dev, y_dev, p28_ce, banks_f[1:], active_group_ids=tr_gids)
            G_3_f = fit_multichannel_short_clade_gammas(M_I1a_dev, groups_dev, y_dev, p28_ce, banks_f, active_group_ids=tr_gids)

            M_i4_cur = M_oof["I4_Clean13Ch_Q4Hodge"]
            for m_key, M_src, G_u, b_u in (
                ("J5a_CleanI4_Plus_ShortQ1_CrossEncoder_Only", M_i4_cur, G_ce_f, banks_f[:1]),
                ("J5b_CleanI4_Plus_ShortQ1_VFree_QKT_AttnTopo_Only", M_i4_cur, G_at_f, banks_f[1:]),
                ("J5c_CleanI4_Plus_ShortQ1_CrossEncoder_And_VFree_QKT", M_i4_cur, G_3_f, banks_f),
                ("J8a_TScreened_CE_VFreeQKT_Q4Hodge_Plus_ShortQ1_3Expert", M_j7a_val, G_3_f, banks_f),
                ("J8b_Unified22Ch_TScreened_All9_Q4Hodge_Plus_ShortQ1_3Expert", M_j7b_val, G_3_f, banks_f),
            ):
                M_upd_f = apply_multichannel_short_clade_booster(
                    M_src, groups_dev, tl_dev, p28_ce, G_u, b_u, max_tl_gate=95.0, step_scale=0.45, group_subset=val_gids
                )
                for gi_v in val_gids:
                    rr_v = np.asarray(groups_dev[gi_v], dtype=np.int64)
                    M_oof[m_key][rr_v] = M_upd_f[rr_v]
            del M_j7a_val, M_j7b_val, banks_f

        rot1_per_seed["I1a_Pass2_CladeHelmert"].append(aud_I1a_dev)
        for m_nm in rot1_models:
            if m_nm != "I1a_Pass2_CladeHelmert":
                rot1_per_seed[m_nm].append(
                    quartile_cycle_and_twin_audit(decode_dev_fn(M_oof[m_nm]), pr_I1a_dev, y_dev, p_dev, wlen_dev, classes)
                )
        del M_oof
        gc.collect()

    rot1_summary = {m_nm: summarize_rotated_runs(rot1_per_seed[m_nm], aud_I1a_dev["correct"]) for m_nm in rot1_models}
    rot1_elapsed = round(time.time() - t_rot1, 2)
    print(f"[Protocol 1 119-Prompt Rotated CV Complete in {rot1_elapsed}s]", flush=True)

    # Completely release ALL Phase A Hodge caches before starting Phase B!
    del train_cache_dev, inf_hard_dev, M_I1a_dev, Sa_dev, M_sv_dev, decode_dev_fn, M_sv_tr
    release_hodge_scratch_buffer()
    _log_mem("05_phaseA_completely_freed")

    # =========================================================================
    # PHASE B: Family 2 (`Lead #3 SwapOpt 0-MoE & AllHybrid` + Unified 22-Ch Hodge + Short-Q1)
    #          on `va25` Track A + Nested Track B, then Protocol 2 `119`-Prompt `10x5`-Fold CV!
    # =========================================================================
    g_sh_tr, g_vsh_tr, g_lg_tr = compute_two_regime_gates(wlen_tr)
    g_sh_va, g_vsh_va, g_lg_va = compute_two_regime_gates(wlen_va)

    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_raw_tr = centered_logprobs(c80["oof_tr_qhid"], True)
        qh_raw_va = centered_logprobs(c80["S_va_qhid"], True)
        qf_raw_tr = centered_logprobs(c80["oof_tr_qfish"], True)
        qf_raw_va = centered_logprobs(c80["S_va_qfish"], True)
        qc_raw_tr = centered_logprobs(c80["oof_tr_qcov"], True)
        qc_raw_va = centered_logprobs(c80["S_va_qcov"], True)
        ob_raw_tr = centered_logprobs(c80["oof_tr_obs2"], True)
        ob_raw_va = centered_logprobs(c80["S_va_obs2"], True)

    norm_tr55 = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_raw_tr)
    qh_tr, _ = norm_tr55.fit_transform_pointwise("qh_raw", qh_raw_tr, qh_raw_va)
    _, _, Lrel_qh_tr, Lrel_qh_va, _ = oof_detrend_and_rel_length(qh_raw_tr, qh_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    qf_tr, qf_va, _, _, _ = oof_detrend_and_rel_length(qf_raw_tr, qf_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    qc_tr, qc_va, _, _, _ = oof_detrend_and_rel_length(qc_raw_tr, qc_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    ob_tr, ob_va, _, _, _ = oof_detrend_and_rel_length(ob_raw_tr, ob_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)

    with np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True) as s1:
        st_va = centered_logprobs(s1["p_va_st"])
        fwl_va = centered_logprobs(s1["p_va_fwl"])
        mx_va = centered_logprobs(s1["p_va_mixup"])
    with np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True) as v2b:
        kv_va = centered_logprobs(v2b["p_va"])
    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8d:
        q8_raw_tr = centered_logprobs(q8d["oof_tr"])
        q8_raw_va = centered_logprobs(q8d["p_va"])
        q8_tr, q8_va, _, _, _ = oof_detrend_and_rel_length(q8_raw_tr, q8_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        ll_raw_tr = centered_logprobs(ld["oof_tr_lora"])
        ll_raw_va = centered_logprobs(ld["p_va_lora"])
        ll_dt_tr, ll_dt_va, Lrel_ll_tr, Lrel_ll_va, _ = oof_detrend_and_rel_length(ll_raw_tr, ll_raw_va, Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va)
        ll_tr_m, ll_va_m = norm_tr55.fit_transform_pointwise("lora_plda_dt", ll_dt_tr, ll_dt_va)
        del ll_dt_tr, ll_dt_va
        norm_tr55.fit_pointwise_stream("lora_prob_raw", ll_raw_tr)
        lh23_va = norm_tr55.transform_pointwise_stream("lora_prob_raw", centered_logprobs(ld["p_va_h23"]))

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        raw_sw_sh_tr = np.mean(c255["S_within_short_streams"][:, tr_idx].astype(np.float32), axis=0)
        raw_sw_sh_va = np.mean(c255["S_within_short_streams"][:, va_idx].astype(np.float32), axis=0)
        raw_sw_all_tr = np.mean(c255["S_within_all_streams"][:, tr_idx].astype(np.float32), axis=0)
        raw_sw_all_va = np.mean(c255["S_within_all_streams"][:, va_idx].astype(np.float32), axis=0)
        raw_sw_lg_tr = np.mean(c255["S_within_long_streams"][:, tr_idx].astype(np.float32), axis=0)
        raw_sw_lg_va = np.mean(c255["S_within_long_streams"][:, va_idx].astype(np.float32), axis=0)
    Sw_sh_tr, Sw_sh_va = norm_tr55.fit_transform_group_centered("Sw_sh", raw_sw_sh_tr, groups_tr, raw_sw_sh_va, groups_va)
    Sw_all_tr, Sw_all_va = norm_tr55.fit_transform_group_centered("Sw_all", raw_sw_all_tr, groups_tr, raw_sw_all_va, groups_va)
    Sw_lg_tr, Sw_lg_va = norm_tr55.fit_transform_group_centered("Sw_lg", raw_sw_lg_tr, groups_tr, raw_sw_lg_va, groups_va)

    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        raw_soff_sh_tr, raw_soff_sh_va = sib["S_joint5120_sh"][tr_idx].astype(np.float32), sib["S_joint5120_sh"][va_idx].astype(np.float32)
        raw_soff_all_tr, raw_soff_all_va = sib["S_joint5120_all"][tr_idx].astype(np.float32), sib["S_joint5120_all"][va_idx].astype(np.float32)
        raw_soff_lg_tr, raw_soff_lg_va = sib["S_joint5120_lg"][tr_idx].astype(np.float32), sib["S_joint5120_lg"][va_idx].astype(np.float32)
    Soff_sh_tr, Soff_sh_va = norm_tr55.fit_transform_group_centered("Soff_sh", raw_soff_sh_tr, groups_tr, raw_soff_sh_va, groups_va)
    Soff_all_tr, Soff_all_va = norm_tr55.fit_transform_group_centered("Soff_all", raw_soff_all_tr, groups_tr, raw_soff_all_va, groups_va)
    Soff_lg_tr, Soff_lg_va = norm_tr55.fit_transform_group_centered("Soff_lg", raw_soff_lg_tr, groups_tr, raw_soff_lg_va, groups_va)

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        q8_22k_raw_tr, q8_22k_raw_va = h1["oof_tr_wb_qwen3_8b"].astype(np.float32), h1["S_va_wb_qwen3_8b"].astype(np.float32)
        gm_22k_raw_tr, gm_22k_raw_va = h1["oof_tr_wb_gemma2_9b"].astype(np.float32), h1["S_va_wb_gemma2_9b"].astype(np.float32)
        q8_22k_dt_tr, q8_22k_dt_va, Lrel_q8_tr, Lrel_q8_va, _ = oof_detrend_and_rel_length(
            q8_22k_raw_tr.astype(np.float64), q8_22k_raw_va.astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
        gm_22k_dt_tr, gm_22k_dt_va, Lrel_gm_tr, Lrel_gm_va, _ = oof_detrend_and_rel_length(
            gm_22k_raw_tr.astype(np.float64), gm_22k_raw_va.astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
        )
        q8_22k_tr, q8_22k_va = norm_tr55.fit_transform_pointwise("q8_22k", q8_22k_dt_tr, q8_22k_dt_va)
        gm_22k_tr, gm_22k_va = norm_tr55.fit_transform_pointwise("gm_22k", gm_22k_dt_tr, gm_22k_dt_va)
        del q8_22k_dt_tr, q8_22k_dt_va, gm_22k_dt_tr, gm_22k_dt_va
        raw_q8_wsh_tr, raw_q8_wsh_va = h1["S_within_sh_qwen3_8b"][tr_idx].astype(np.float32), h1["S_within_sh_qwen3_8b"][va_idx].astype(np.float32)
        raw_q8_wlg_tr, raw_q8_wlg_va = h1["S_within_lg_qwen3_8b"][tr_idx].astype(np.float32), h1["S_within_lg_qwen3_8b"][va_idx].astype(np.float32)
        raw_q8_wop_tr, raw_q8_wop_va = h1["S_within_open32_qwen3_8b"][tr_idx].astype(np.float32), h1["S_within_open32_qwen3_8b"][va_idx].astype(np.float32)
        raw_gm_wsh_tr, raw_gm_wsh_va = h1["S_within_sh_gemma2_9b"][tr_idx].astype(np.float32), h1["S_within_sh_gemma2_9b"][va_idx].astype(np.float32)
        raw_gm_wlg_tr, raw_gm_wlg_va = h1["S_within_lg_gemma2_9b"][tr_idx].astype(np.float32), h1["S_within_lg_gemma2_9b"][va_idx].astype(np.float32)
        raw_gm_wop_tr, raw_gm_wop_va = h1["S_within_open32_gemma2_9b"][tr_idx].astype(np.float32), h1["S_within_open32_gemma2_9b"][va_idx].astype(np.float32)
        Pq8_raw_tr, Pq8_raw_va = h1["P_pairs_qwen3_8b"][tr_idx].astype(np.float32), h1["P_pairs_qwen3_8b"][va_idx].astype(np.float32)
        Pgm_raw_tr, Pgm_raw_va = h1["P_pairs_gemma2_9b"][tr_idx].astype(np.float32), h1["P_pairs_gemma2_9b"][va_idx].astype(np.float32)
        Pq8_tr, Pq8_va, _ = normalize_pair_bank_tr_only(h1["P_pairs_qwen3_8b"], tr_idx, groups_tr, va_idx, groups_va)
        Pgm_tr, Pgm_va, _ = normalize_pair_bank_tr_only(h1["P_pairs_gemma2_9b"], tr_idx, groups_tr, va_idx, groups_va)

    Lrel_tr, Lrel_va = norm_tr55.fit_transform_pointwise(
        "Lrel_phaseB",
        0.45 * Lrel_qh_tr + 0.20 * Lrel_ll_tr + 0.18 * Lrel_q8_tr + 0.17 * Lrel_gm_tr,
        0.45 * Lrel_qh_va + 0.20 * Lrel_ll_va + 0.18 * Lrel_q8_va + 0.17 * Lrel_gm_va,
    )
    for grps_x, Lr in ((groups_tr, Lrel_tr), (groups_va, Lrel_va)):
        for g in grps_x:
            if len(g) <= 1:
                Lr[np.asarray(g, dtype=np.int64)] = 0.0
    del Lrel_qh_tr, Lrel_qh_va, Lrel_ll_tr, Lrel_ll_va, Lrel_q8_tr, Lrel_q8_va, Lrel_gm_tr, Lrel_gm_va

    q8_wsh_tr, q8_wsh_va = norm_tr55.fit_transform_group_centered("h1_q8_wsh", raw_q8_wsh_tr, groups_tr, raw_q8_wsh_va, groups_va)
    q8_wlg_tr, q8_wlg_va = norm_tr55.fit_transform_group_centered("h1_q8_wlg", raw_q8_wlg_tr, groups_tr, raw_q8_wlg_va, groups_va)
    q8_wop_tr, q8_wop_va = norm_tr55.fit_transform_group_centered("h1_q8_wop", raw_q8_wop_tr, groups_tr, raw_q8_wop_va, groups_va)
    gm_wsh_tr, gm_wsh_va = norm_tr55.fit_transform_group_centered("h1_gm_wsh", raw_gm_wsh_tr, groups_tr, raw_gm_wsh_va, groups_va)
    gm_wlg_tr, gm_wlg_va = norm_tr55.fit_transform_group_centered("h1_gm_wlg", raw_gm_wlg_tr, groups_tr, raw_gm_wlg_va, groups_va)
    gm_wop_tr, gm_wop_va = norm_tr55.fit_transform_group_centered("h1_gm_wop", raw_gm_wop_tr, groups_tr, raw_gm_wop_va, groups_va)

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ind_raw_tr, sv_ind_raw_va = h2["S_tr_ind_mlp"].astype(np.float32), h2["S_va_ind_mlp"].astype(np.float32)
        sv_ctx_raw_tr, sv_ctx_raw_va = h2["S_tr_ctx_mlp"].astype(np.float32), h2["S_va_ctx_mlp"].astype(np.float32)
        sv_set_raw_tr, sv_set_raw_va = h2["S_tr_set_attn"].astype(np.float32), h2["S_va_set_attn"].astype(np.float32)
    sv_ind_dt_tr, sv_ind_dt_va, _, _, _ = oof_detrend_and_rel_length(
        sv_ind_raw_tr.astype(np.float64), sv_ind_raw_va.astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    sv_ind_tr, sv_ind_va = norm_tr55.fit_transform_pointwise("sv_ind", sv_ind_dt_tr, sv_ind_dt_va)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        bidir_raw_tr = gd["oof_tr_bidir"].astype(np.float32)
        bidir_raw_va = gd["S_comp_bidir_within"][va_idx].astype(np.float32)
        P_gd_raw_tr, P_gd_raw_va = gd["P_bidir_28"][tr_idx].astype(np.float32), gd["P_bidir_28"][va_idx].astype(np.float32)
    bidir_dt_tr, bidir_dt_va, _, _, _ = oof_detrend_and_rel_length(
        bidir_raw_tr.astype(np.float64), bidir_raw_va.astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    bidir_tr, bidir_va = norm_tr55.fit_transform_pointwise("bidir_plda", bidir_dt_tr, bidir_dt_va)
    del bidir_dt_tr, bidir_dt_va

    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        xperp_raw_tr, xperp_raw_va = xd["oof_tr_xperp"].astype(np.float32), xd["S_va_xperp"].astype(np.float32)
    xperp_dt_tr, xperp_dt_va, _, _, _ = oof_detrend_and_rel_length(
        xperp_raw_tr.astype(np.float64), xperp_raw_va.astype(np.float64), Bw_tr, Bw_va, y_tr, p_tr, groups_tr, groups_va
    )
    xperp_tr, xperp_va = norm_tr55.fit_transform_pointwise("xperp_7obs", xperp_dt_tr, xperp_dt_va)
    del xperp_dt_tr, xperp_dt_va

    H1_q8_sh_tr = 0.70 * q8_22k_tr + 0.24 * q8_wsh_tr + 0.06 * g_vsh_tr * q8_wop_tr
    H1_gm_sh_tr = 0.70 * gm_22k_tr + 0.24 * gm_wsh_tr + 0.06 * g_vsh_tr * gm_wop_tr
    H1_q8_lg_tr = 0.76 * q8_22k_tr + 0.24 * q8_wlg_tr
    H1_gm_lg_tr = 0.76 * gm_22k_tr + 0.24 * gm_wlg_tr
    H1_q8_sh_va = 0.70 * q8_22k_va + 0.24 * q8_wsh_va + 0.06 * g_vsh_va * q8_wop_va
    H1_gm_sh_va = 0.70 * gm_22k_va + 0.24 * gm_wsh_va + 0.06 * g_vsh_va * gm_wop_va
    H1_q8_lg_va = 0.76 * q8_22k_va + 0.24 * q8_wlg_va
    H1_gm_lg_va = 0.76 * gm_22k_va + 0.24 * gm_wlg_va

    a4b_j0_tr = (
        g_sh_tr * (0.52 * qh_tr + 0.12 * Sw_all_tr + 0.05 * g_vsh_tr * Sw_sh_tr + 0.11 * q8_tr + 0.08 * qf_tr + 0.04 * qc_tr + 0.08 * ob_tr)
        + g_lg_tr * (0.52 * qh_tr + 0.18 * ll_tr_m + 0.08 * Sw_lg_tr + 0.09 * q8_tr + 0.04 * qf_tr + 0.05 * qc_tr + 0.04 * ob_tr)
    )
    a4b_j0_tr -= a4b_j0_tr.mean(-1, keepdims=True)
    S_j0_tr = g_sh_tr * (0.78 * a4b_j0_tr + 0.22 * (0.5 * H1_q8_sh_tr + 0.5 * H1_gm_sh_tr)) + g_lg_tr * (0.86 * a4b_j0_tr + 0.14 * (0.5 * H1_q8_lg_tr + 0.5 * H1_gm_lg_tr))
    S_j0_tr -= S_j0_tr.mean(-1, keepdims=True)

    a0_j0_va = (
        g_sh_va * (0.58 * st_va + 0.08 * Sw_all_va + 0.05 * g_vsh_va * Sw_sh_va + 0.09 * fwl_va + 0.07 * q8_va + 0.06 * qf_va + 0.03 * qc_va + 0.05 * ob_va)
        + g_lg_va * (0.74 * st_va + 0.06 * Sw_lg_va + 0.07 * q8_va + 0.04 * qf_va + 0.05 * qc_va + 0.04 * ob_va)
    )
    a0_j0_va -= a0_j0_va.mean(-1, keepdims=True)
    S_j0_0moe_va = g_sh_va * (0.78 * a0_j0_va + 0.22 * (0.5 * H1_q8_sh_va + 0.5 * H1_gm_sh_va)) + g_lg_va * ((0.86 * a0_j0_va + 0.14 * (0.5 * H1_q8_lg_va + 0.5 * H1_gm_lg_va)) * 0.86 + 0.14 * lh23_va)
    S_j0_0moe_va -= S_j0_0moe_va.mean(-1, keepdims=True)
    del a4b_j0_tr, a0_j0_va, lh23_va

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
    primary4b_proxy_core_tr, _ = norm_tr55.fit_transform_pointwise(
        "primary4b_proxy_core_tr", 0.50 * qh_raw_tr + 0.50 * sv_ind_dt_tr, 0.50 * qh_raw_va + 0.50 * sv_ind_dt_va
    )
    del sv_ind_dt_tr, sv_ind_dt_va

    names_core_0m_trA = [
        "Qwen3_4B_270k_Primary_0MoE", "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
        "StageIB_CrossView640_OffDiag_0MoE", "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE", "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE", "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE", "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    names_core_all_trA = ["Qwen3_4B_270k_Primary_AllHybrid"] + names_core_0m_trA[1:]
    within_core_trA = [False, False, True, True, False, False, False, False, False, False]
    reg_w_core_trA = [16.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]

    Zsh_core_tr = np.stack([primary4b_proxy_core_tr, ll_tr_m, Soff_sh_view_tr, Sw_sh_view_tr, H1_q8_sh_tr, H1_gm_sh_tr, q8_tr, qf_tr, qc_tr, ob_tr], axis=0).astype(np.float32)
    Zlg_core_tr = np.stack([primary4b_proxy_core_tr, ll_tr_m, Soff_lg_view_tr, Sw_lg_tr, H1_q8_lg_tr, H1_gm_lg_tr, q8_tr, qf_tr, qc_tr, ob_tr], axis=0).astype(np.float32)
    Zsh_core_0m_vaA = np.stack([base4b_0m_sh_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)
    Zlg_core_0m_vaA = np.stack([base4b_0m_lg_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)
    Zsh_core_all_vaA = np.stack([base4b_all_sh_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)
    Zlg_core_all_vaA = np.stack([base4b_all_lg_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)

    w0_sh_core_0m = np.array([0.502, 0.038, 0.058, 0.030, 0.104, 0.112, 0.047, 0.047, 0.023, 0.039], dtype=np.float64)
    w0_lg_core_0m = np.array([0.544, 0.144, 0.030, 0.015, 0.060, 0.060, 0.050, 0.030, 0.037, 0.030], dtype=np.float64)
    w0_sh_core_all = np.array([0.516, 0.032, 0.056, 0.030, 0.104, 0.110, 0.045, 0.046, 0.023, 0.038], dtype=np.float64)
    w0_lg_core_all = np.array([0.533, 0.162, 0.029, 0.015, 0.059, 0.059, 0.049, 0.029, 0.036, 0.029], dtype=np.float64)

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
        "StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "StageE_7Obs_MultiLineage_CrossPerp_0MoE", "StageH2_SetVoice_255k_IndMLP",
    ]
    within_exp_all_trA = within_core_trA + [False, False, False]
    reg_w_exp_all_trA = [18.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0, 1.8, 1.8, 1.8]
    Zsh_exp_all_tr = np.stack([qh_tr, ll_tr_m, Soff_sh_view_tr, Sw_sh_view_tr, H1_q8_sh_tr, H1_gm_sh_tr, q8_tr, qf_tr, qc_tr, ob_tr, bidir_tr, xperp_tr, sv_ind_tr], axis=0).astype(np.float32)
    Zlg_exp_all_tr = np.stack([qh_tr, ll_tr_m, Soff_lg_view_tr, Sw_lg_tr, H1_q8_lg_tr, H1_gm_lg_tr, q8_tr, qf_tr, qc_tr, ob_tr, bidir_tr, xperp_tr, sv_ind_tr], axis=0).astype(np.float32)
    Zsh_exp_all_vaA = np.concatenate([Zsh_core_all_vaA, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    Zlg_exp_all_vaA = np.concatenate([Zlg_core_all_vaA, np.stack([bidir_va, xperp_va, sv_ind_va], axis=0).astype(np.float32)], axis=0)
    w0_sh_exp_all = np.array([0.500, 0.030, 0.055, 0.028, 0.099, 0.106, 0.043, 0.044, 0.022, 0.036, 0.013, 0.011, 0.013], dtype=np.float64)
    w0_lg_exp_all = np.array([0.516, 0.158, 0.028, 0.014, 0.057, 0.057, 0.047, 0.028, 0.035, 0.028, 0.011, 0.009, 0.012], dtype=np.float64)

    tr_folds_5 = list(GroupKFold(n_splits=5).split(ll_tr_m, y_tr, groups=p_tr))

    def _fit_swapopt_track_a(
        names_s: Sequence[str], within_s: Sequence[bool], reg_w_s: Sequence[float],
        Zsh_tr_s: np.ndarray, Zlg_tr_s: np.ndarray, Zsh_va_s: np.ndarray, Zlg_va_s: np.ndarray,
        w0_sh_s: np.ndarray, w0_lg_s: np.ndarray,
    ) -> Dict[str, Any]:
        lam_cands = (0.20, 0.45, 0.90, 1.80)
        best_lam_u, best_loss, best_oof_S = lam_cands[0], 1e18, None
        for lam_c in lam_cands:
            oof_c = np.zeros_like(ll_tr_m)
            for itr_f, iva_f in tr_folds_5:
                opt_f = TwoRegimeSwapCalibratedOptimizer(
                    stream_names=names_s, is_within_group_only=within_s, lam_l2=lam_c, theta_bound=0.38
                ).fit(
                    Zsh_tr_s[:, itr_f], Zlg_tr_s[:, itr_f], wlen_tr[itr_f], y_tr[itr_f], p_tr[itr_f], classes,
                    prior_w_sh=w0_sh_s, prior_w_lg=w0_lg_s, reg_weights_override=reg_w_s,
                )
                oof_c[iva_f] = opt_f.predict_logits(Zsh_tr_s[:, iva_f], Zlg_tr_s[:, iva_f], wlen_tr[iva_f])
            loss_c = evaluate_oof_unary_composite_loss(oof_c, y_tr, p_tr, wlen_tr, classes)
            if loss_c < best_loss - 1e-8:
                best_loss, best_lam_u, best_oof_S = loss_c, lam_c, oof_c
        assert best_oof_S is not None
        opt_full = TwoRegimeSwapCalibratedOptimizer(
            stream_names=names_s, is_within_group_only=within_s, lam_l2=best_lam_u, theta_bound=0.38
        ).fit(
            Zsh_tr_s, Zlg_tr_s, wlen_tr, y_tr, p_tr, classes,
            prior_w_sh=w0_sh_s, prior_w_lg=w0_lg_s, reg_weights_override=reg_w_s,
        )
        return {
            "lam_l2_tr55_cv": best_lam_u,
            "tr55_oof_composite_loss": round(float(best_loss), 5),
            "S_tr_oof": best_oof_S,
            "S_va": opt_full.predict_logits(Zsh_va_s, Zlg_va_s, wlen_va, groups=groups_va, renormalize_singletons=True),
        }

    swA_c_0m = _fit_swapopt_track_a(names_core_0m_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_0m_vaA, Zlg_core_0m_vaA, w0_sh_core_0m, w0_lg_core_0m)
    swA_e_0m = _fit_swapopt_track_a(names_exp_0m_trA, within_exp_0m_trA, reg_w_exp_0m_trA, Zsh_exp_0m_tr, Zlg_exp_0m_tr, Zsh_exp_0m_vaA, Zlg_exp_0m_vaA, w0_sh_exp_0m, w0_lg_exp_0m)
    swA_c_all = _fit_swapopt_track_a(names_core_all_trA, within_core_trA, reg_w_core_trA, Zsh_core_tr, Zlg_core_tr, Zsh_core_all_vaA, Zlg_core_all_vaA, w0_sh_core_all, w0_lg_core_all)
    swA_e_all = _fit_swapopt_track_a(names_exp_all_trA, within_exp_all_trA, reg_w_exp_all_trA, Zsh_exp_all_tr, Zlg_exp_all_tr, Zsh_exp_all_vaA, Zlg_exp_all_vaA, w0_sh_exp_all, w0_lg_exp_all)

    win_swA_0m_tag, win_swA_0m = min([("CoreCouncil", swA_c_0m), ("ExpandedCouncil", swA_e_0m)], key=lambda kv: kv[1]["tr55_oof_composite_loss"])
    win_swA_all_tag, win_swA_all = min([("CoreCouncil", swA_c_all), ("ExpandedCouncil", swA_e_all)], key=lambda kv: kv[1]["tr55_oof_composite_loss"])
    del Zsh_core_tr, Zlg_core_tr, Zsh_core_0m_vaA, Zlg_core_0m_vaA, Zsh_core_all_vaA, Zlg_core_all_vaA
    del Zsh_exp_0m_tr, Zlg_exp_0m_tr, Zsh_exp_0m_vaA, Zlg_exp_0m_vaA, Zsh_exp_all_tr, Zlg_exp_all_tr, Zsh_exp_all_vaA, Zlg_exp_all_vaA
    gc.collect()

    names_0m_core_trB = [
        "Qwen3_4B_StaticBlend_270k_0MoE", "Qwen3_4B_CrossView_FWL_DGJ_270k_0MoE",
        "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE", "StageIB_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE", "StageH1_Qwen3_8B_22k_0MoE", "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE", "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE", "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    within_0m_core_trB = [False, False, False, True, True, False, False, False, False, False, False]
    reg_w_0m_core_trB = [2.5, 1.4, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]
    names_0m_exp_trB = names_0m_core_trB + ["StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "StageE_7Obs_MultiLineage_CrossPerp_0MoE"]
    within_0m_exp_trB = within_0m_core_trB + [False, False]
    reg_w_0m_exp_trB = reg_w_0m_core_trB + [1.6, 1.6]
    Zsh_0m_exp_vaB = np.stack([st_va, fwl_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_va, qf_va, qc_va, ob_va, bidir_va, xperp_va], axis=0).astype(np.float32)
    Zlg_0m_exp_vaB = np.stack([st_va, fwl_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_va, qf_va, qc_va, ob_va, bidir_va, xperp_va], axis=0).astype(np.float32)
    w0_sh_0m_exp_trB = np.array([0.422, 0.066, 0.036, 0.056, 0.028, 0.100, 0.108, 0.045, 0.045, 0.022, 0.038, 0.018, 0.016], dtype=np.float64)
    w0_lg_0m_exp_trB = np.array([0.490, 0.038, 0.142, 0.029, 0.015, 0.058, 0.058, 0.048, 0.029, 0.036, 0.029, 0.015, 0.013], dtype=np.float64)
    w0_sh_0m_trB = np.array([0.434, 0.068, 0.038, 0.058, 0.030, 0.104, 0.112, 0.047, 0.047, 0.023, 0.039], dtype=np.float64)
    w0_lg_0m_trB = np.array([0.504, 0.040, 0.144, 0.030, 0.015, 0.060, 0.060, 0.050, 0.030, 0.037, 0.030], dtype=np.float64)

    names_all_core_trB = [
        "Qwen3_4B_StaticBlend_270k_0MoE", "Qwen3_4B_SuperMixup_MetaMoE", "Qwen3_4B_8k_StageV2B_KV",
        "Qwen3_4B_CrossView_FWL_DGJ_270k_0MoE", "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
        "StageIB_CrossView640_OffDiag_0MoE", "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE", "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE", "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE", "SmolLM2_1p7B_SecondObserver_0MoE",
    ]
    within_all_core_trB = [False, False, False, False, False, True, True, False, False, False, False, False, False]
    reg_w_all_core_trB = [2.5, 2.0, 2.0, 1.4, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0]
    Zsh_all_core_vaB = np.stack([st_va, mx_va, kv_va, fwl_va, ll_va_m, Soff_sh_view_va, Sw_sh_view_va, H1_q8_sh_va, H1_gm_sh_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)
    Zlg_all_core_vaB = np.stack([st_va, mx_va, kv_va, fwl_va, ll_va_m, Soff_lg_view_va, Sw_lg_va, H1_q8_lg_va, H1_gm_lg_va, q8_va, qf_va, qc_va, ob_va], axis=0).astype(np.float32)
    w0_sh_all_trB = np.array([0.302, 0.132, 0.066, 0.022, 0.030, 0.055, 0.029, 0.103, 0.109, 0.045, 0.046, 0.023, 0.038], dtype=np.float64)
    w0_lg_all_trB = np.array([0.485, 0.020, 0.015, 0.018, 0.160, 0.029, 0.015, 0.058, 0.058, 0.049, 0.029, 0.035, 0.029], dtype=np.float64)

    def _fit_swapopt_nested_track_b_unary(
        names_b: Sequence[str], within_b: Sequence[bool], reg_w_b: Sequence[float],
        Zsh_va_b: np.ndarray, Zlg_va_b: np.ndarray, w0_sh_b: np.ndarray, w0_lg_b: np.ndarray,
    ) -> List[Dict[str, Any]]:
        lam_grid = (0.18, 0.40, 0.85, 1.75)
        fold_bundles: List[Dict[str, Any]] = []
        for itr_out, _ in outer_va_splits:
            Zsh_in, Zlg_in = Zsh_va_b[:, itr_out], Zlg_va_b[:, itr_out]
            wl_in, y_in, p_in = wlen_va[itr_out], y_va[itr_out], p_va[itr_out]
            inner_folds = list(GroupKFold(n_splits=4).split(Zsh_in[0], y_in, groups=p_in))
            best_lam_in, best_loss_in, best_S_in_oof = lam_grid[0], 1e18, None
            for lam_c in lam_grid:
                S_in_oof = np.zeros((len(itr_out), C), dtype=np.float64)
                for i_tr, i_va in inner_folds:
                    opt_in = TwoRegimeSwapCalibratedOptimizer(
                        stream_names=names_b, is_within_group_only=within_b, lam_l2=lam_c, theta_bound=0.40
                    ).fit(
                        Zsh_in[:, i_tr], Zlg_in[:, i_tr], wl_in[i_tr], y_in[i_tr], p_in[i_tr], classes,
                        prior_w_sh=w0_sh_b, prior_w_lg=w0_lg_b, reg_weights_override=reg_w_b,
                    )
                    S_in_oof[i_va] = opt_in.predict_logits(Zsh_in[:, i_va], Zlg_in[:, i_va], wl_in[i_va])
                loss_in = evaluate_oof_unary_composite_loss(S_in_oof, y_in, p_in, wl_in, classes)
                if loss_in < best_loss_in - 1e-8:
                    best_loss_in, best_lam_in, best_S_in_oof = loss_in, lam_c, S_in_oof
            assert best_S_in_oof is not None
            opt_out = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_b, is_within_group_only=within_b, lam_l2=best_lam_in, theta_bound=0.40
            ).fit(
                Zsh_in, Zlg_in, wl_in, y_in, p_in, classes,
                prior_w_sh=w0_sh_b, prior_w_lg=w0_lg_b, reg_weights_override=reg_w_b,
            )
            fold_bundles.append({
                "lam_l2": best_lam_in,
                "S_in_oof": best_S_in_oof,
                "S_fold_full": opt_out.predict_logits(Zsh_va_b, Zlg_va_b, wlen_va, groups=groups_va, renormalize_singletons=True),
            })
        return fold_bundles

    use_exp_0m = win_swA_0m_tag == "ExpandedCouncil"
    swB_0m_folds = _fit_swapopt_nested_track_b_unary(
        names_0m_exp_trB if use_exp_0m else names_0m_core_trB,
        within_0m_exp_trB if use_exp_0m else within_0m_core_trB,
        reg_w_0m_exp_trB if use_exp_0m else reg_w_0m_core_trB,
        Zsh_0m_exp_vaB if use_exp_0m else Zsh_0m_exp_vaB[:11],
        Zlg_0m_exp_vaB if use_exp_0m else Zlg_0m_exp_vaB[:11],
        w0_sh_0m_exp_trB if use_exp_0m else w0_sh_0m_trB,
        w0_lg_0m_exp_trB if use_exp_0m else w0_lg_0m_trB,
    )
    swB_all_folds = _fit_swapopt_nested_track_b_unary(
        names_all_core_trB, within_all_core_trB, reg_w_all_core_trB,
        Zsh_all_core_vaB, Zlg_all_core_vaB, w0_sh_all_trB, w0_lg_all_trB,
    )

    del (
        qh_tr, st_va, fwl_va, mx_va, kv_va, primary4b_proxy_core_tr,
        Sw_sh_tr, Sw_sh_va, Sw_lg_tr, Sw_lg_va, Soff_sh_tr, Soff_sh_va, Soff_lg_tr, Soff_lg_va,
        q8_tr, q8_va, qf_tr, qf_va, qc_tr, qc_va, ob_tr, ob_va,
        q8_wsh_tr, q8_wsh_va, q8_wlg_tr, q8_wlg_va, q8_wop_tr, q8_wop_va,
        gm_wsh_tr, gm_wsh_va, gm_wlg_tr, gm_wlg_va, gm_wop_tr, gm_wop_va,
        H1_q8_sh_tr, H1_gm_sh_tr, H1_q8_lg_tr, H1_gm_lg_tr, H1_q8_sh_va, H1_gm_sh_va, H1_q8_lg_va, H1_gm_lg_va,
        Soff_sh_view_tr, Soff_sh_view_va, Soff_lg_view_tr, Soff_lg_view_va, Sw_sh_view_tr, Sw_sh_view_va,
        base4b_0m_sh_va, base4b_0m_lg_va, base4b_all_sh_va, base4b_all_lg_va,
        Zsh_0m_exp_vaB, Zlg_0m_exp_vaB, Zsh_all_core_vaB, Zlg_all_core_vaB,
        bidir_tr, bidir_va, xperp_tr, xperp_va, sv_ind_tr, sv_ind_va, Bw_tr, Bw_va,
    )
    gc.collect()
    _log_mem("06_phaseB_swapopt_unary_ready")

    # Reload compact representations & pair projections for Phase B (`Zsh/Zlg` unary stacks are now freed!):
    sv_ctx_tr, sv_ctx_va = norm_tr55.fit_transform_pointwise("sv_ctx_b", sv_ctx_raw_tr.astype(np.float64), sv_ctx_raw_va.astype(np.float64))
    sv_set_tr, sv_set_va = norm_tr55.fit_transform_pointwise("sv_set_b", sv_set_raw_tr.astype(np.float64), sv_set_raw_va.astype(np.float64))

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        P_tr_base = cd["proj_tr"].astype(np.float64)
        P_va_base = cd["proj_va"].astype(np.float64)
    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        Pctx_tr, Pctx_va, _ = normalize_pair_bank_tr_only(nl["P_ctx_28"], tr_idx, groups_tr, va_idx, groups_va)
    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        Pgd_tr, Pgd_va, _ = normalize_pair_bank_tr_only(gd["P_bidir_28"], tr_idx, groups_tr, va_idx, groups_va)
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        Pt25_tr, Pt25_va, _ = normalize_pair_bank_tr_only(si_d["P_true25k"], tr_idx, groups_tr, va_idx, groups_va)
        Z640_tr = si_d["Z_comp_640"][tr_idx].astype(np.float32)
        Z640_va = si_d["Z_comp_640"][va_idx].astype(np.float32)
    Pva_I1 = np.hstack([P_va_base, Pt25_va[:, miss_idx]])

    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        Zxp_tr = np.clip((xd["X_comp_xperp"][tr_idx].astype(np.float64) - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
        Zxp_va = np.clip((xd["X_comp_xperp"][va_idx].astype(np.float64) - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        K64_tr = fd["K_comp_64"][tr_idx].astype(np.float32)
        K64_va = fd["K_comp_64"][va_idx].astype(np.float32)
        E64_tr = np.maximum(fd["E_comp_64"][tr_idx].astype(np.float32), np.float32(1e-4))
        E64_va = np.maximum(fd["E_comp_64"][va_idx].astype(np.float32), np.float32(1e-4))
    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_comp_b = c255["tok_len_comp"].astype(np.float64)
        helmert_models.update({
            cn: {
                "classes": ct,
                "mu": c255[f"hm_mu_{cn}"].copy(),
                "var_a": c255[f"hm_va_{cn}"].copy(),
                "var_b": c255[f"hm_vb_{cn}"].copy(),
            }
            for cn, ct in DEFAULT_SIBLING_CLADES.items()
        })
        Z_cl_tr = {cn: c255[f"Z_{cn}"][tr_idx].astype(np.float32) for cn in DEFAULT_SIBLING_CLADES}
        Z_cl_va = {cn: c255[f"Z_{cn}"][va_idx].astype(np.float32) for cn in DEFAULT_SIBLING_CLADES}

    g_sh_comp_b = expit((125.0 - tl_comp_b) / 25.0)[:, None]
    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        P_qda_cb = sib["P_qda640_28_all"].astype(np.float64)
        P_off_cb = 0.70 * sib["P_joint5120_28_all"].astype(np.float64) + 0.30 * (
            g_sh_comp_b * sib["P_joint5120_28_sh"].astype(np.float64)
            + (1.0 - g_sh_comp_b) * sib["P_joint5120_28_lg"].astype(np.float64)
        )
        P_cl_cb = 0.70 * sib["P_clade2560_28_all"].astype(np.float64) + 0.30 * (
            g_sh_comp_b * sib["P_clade2560_28_sh"].astype(np.float64)
            + (1.0 - g_sh_comp_b) * sib["P_clade2560_28_lg"].astype(np.float64)
        )
    Pqda_tr, Pqda_va, _ = normalize_pair_bank_tr_only(P_qda_cb, tr_idx, groups_tr, va_idx, groups_va)
    Poff_tr, Poff_va, _ = normalize_pair_bank_tr_only(P_off_cb, tr_idx, groups_tr, va_idx, groups_va)
    Pcl_tr, Pcl_va, _ = normalize_pair_bank_tr_only(P_cl_cb, tr_idx, groups_tr, va_idx, groups_va)
    del P_qda_cb, P_off_cb, P_cl_cb, tl_comp_b, g_sh_comp_b

    with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
        S_bc_b = np.mean(bil["S_const_streams"].astype(np.float64), axis=0)
        S_bi_b = np.mean(bil["S_inter_streams"].astype(np.float64), axis=0)
    P_bc_cb = np.column_stack([S_bc_b[:, a] - S_bc_b[:, b] for a, b in p28_ib])
    P_bi_cb = np.column_stack([S_bi_b[:, a] - S_bi_b[:, b] for a, b in p28_ib])
    Pbilc_tr, Pbilc_va, _ = normalize_pair_bank_tr_only(P_bc_cb, tr_idx, groups_tr, va_idx, groups_va)
    Pbili_tr, Pbili_va, _ = normalize_pair_bank_tr_only(P_bi_cb, tr_idx, groups_tr, va_idx, groups_va)
    del S_bc_b, S_bi_b, P_bc_cb, P_bi_cb
    gc.collect()

    sd_q8_p_tr = np.maximum(np.std(group_center_pair_projections(Pq8_raw_tr.astype(np.float64), groups_tr), axis=0, keepdims=True), 1e-6)
    sd_gm_p_tr = np.maximum(np.std(group_center_pair_projections(Pgm_raw_tr.astype(np.float64), groups_tr), axis=0, keepdims=True), 1e-6)
    Pfr_c_tr = group_center_pair_projections(0.5 * (Pq8_raw_tr.astype(np.float64) / sd_q8_p_tr) + 0.5 * (Pgm_raw_tr.astype(np.float64) / sd_gm_p_tr), groups_tr)
    Pfr_c_va = group_center_pair_projections(0.5 * (Pq8_raw_va.astype(np.float64) / sd_q8_p_tr) + 0.5 * (Pgm_raw_va.astype(np.float64) / sd_gm_p_tr), groups_va)
    sd_pfr_tr = np.maximum(np.std(Pfr_c_tr, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
    Pfr_n_tr, Pfr_n_va = Pfr_c_tr / sd_pfr_tr, Pfr_c_va / sd_pfr_tr
    del Pfr_c_tr, Pfr_c_va

    def build_0moe_full_pair_bank_tr(S_ref_0m_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], np.ndarray]:
        Ptr_l, Pva_l, prs_l, gam_l = [P_tr_base], [P_va_base], list(pairs_base), [gam_base]
        S_r = S_ref_0m_tr.copy()
        for kb, (aa, bb) in enumerate(pairs_base):
            if gam_base[kb] > 0.0:
                S_r[:, aa] += 0.85 * gam_base[kb] * P_tr_base[:, kb]
                S_r[:, bb] -= 0.85 * gam_base[kb] * P_tr_base[:, kb]
        for Ptr_s, Pva_s, cand_p, damp in ((Pfr_n_tr, Pfr_n_va, p_h1, 0.55), (Pctx_tr, Pctx_va, p28_nl, 0.45), (Pgd_tr, Pgd_va, p28_g, 0.45)):
            gm = calibrate_pair_gammas_on_oof(Ptr_s, cand_p, S_r, y_tr, p_tr, l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64)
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

    def build_0moe_full_pair_bank_on_fold(S_ref_fit: np.ndarray, y_fit: np.ndarray, p_fit: np.ndarray, itr_va_idx: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
        Pva_l, prs_l, gam_l = [P_va_base], list(pairs_base), [gam_base]
        Pb_fit = np.vstack([P_tr_base, P_va_base[itr_va_idx]])
        S_r = S_ref_fit.copy()
        for kb, (aa, bb) in enumerate(pairs_base):
            if gam_base[kb] > 0.0:
                S_r[:, aa] += 0.85 * gam_base[kb] * Pb_fit[:, kb]
                S_r[:, bb] -= 0.85 * gam_base[kb] * Pb_fit[:, kb]
        for Ptr_s, Pva_s, cand_p, damp in ((Pfr_n_tr, Pfr_n_va, p_h1, 0.55), (Pctx_tr, Pctx_va, p28_nl, 0.45), (Pgd_tr, Pgd_va, p28_g, 0.45)):
            Pfit_s = np.vstack([Ptr_s, Pva_s[itr_va_idx]])
            gm = calibrate_pair_gammas_on_oof(Pfit_s, cand_p, S_r, y_fit, p_fit, l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64)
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

    pk_tr_base = {
        "ll": ll_tr_m, "q8k": q8_22k_tr, "gmk": gm_22k_tr, "swa": Sw_all_tr, "svc": sv_ctx_tr, "svs": sv_set_tr,
        "Pt25": Pt25_tr, "Pq8": Pq8_tr, "Pgm": Pgm_tr, "Pctx": Pctx_tr, "Pgd": Pgd_tr, "Lr": Lrel_tr,
        "Z640": Z640_tr, "K64": K64_tr, "E64": E64_tr, "Zxp": Zxp_tr,
        "fixed4_edge_index": f4_eidx_tr, "fixed4_edge_scores": f4_esc_tr,
        "Pqda": Pqda_tr, "Poff": Poff_tr, "Pcl": Pcl_tr, "Pbilc": Pbilc_tr, "Pbili": Pbili_tr,
        "ce_edge_index": ce_eidx_tr, "ce_edge_scores": ce_tr_sc_norm, "Pce_pw": Pce_pw_tr,
        "at_edge_index": at_eidx_tr, "at_single_scores": at_s_tr_sc_norm, "at_cross_scores": at_c_tr_sc_norm,
        "Pat_single_pw": Pat_s_pw_tr, "Pat_cross_pw": Pat_c_pw_tr,
    }
    pk_va_base = {
        "ll": ll_va_m, "q8k": q8_22k_va, "gmk": gm_22k_va, "swa": Sw_all_va, "svc": sv_ctx_va, "svs": sv_set_va,
        "Pt25": Pt25_va, "Pq8": Pq8_va, "Pgm": Pgm_va, "Pctx": Pctx_va, "Pgd": Pgd_va, "Lr": Lrel_va,
        "Z640": Z640_va, "K64": K64_va, "E64": E64_va, "Zxp": Zxp_va,
        "fixed4_edge_index": f4_eidx_va, "fixed4_edge_scores": f4_esc_va,
        "Pqda": Pqda_va, "Poff": Poff_va, "Pcl": Pcl_va, "Pbilc": Pbilc_va, "Pbili": Pbili_va,
        "ce_edge_index": ce_eidx_va, "ce_edge_scores": ce_va_sc_norm, "Pce_pw": Pce_pw_va,
        "at_edge_index": at_eidx_va, "at_single_scores": at_s_va_sc_norm, "at_cross_scores": at_c_va_sc_norm,
        "Pat_single_pw": Pat_s_pw_va, "Pat_cross_pw": Pat_c_pw_va,
    }

    def _fit_core_and_tscreened_q4_hodge(
        train_recs: Sequence[Tuple[int, float, np.ndarray, np.ndarray, int, float]],
        rec_pids: Sequence[str],
        pm_core: np.ndarray,
        pen_sub: np.ndarray,
        cand_cols_s: Sequence[int],
        lam_core: float = 6.0,
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        assert len(rec_pids) == len(train_recs)
        exs_all = [(b, H, t, w) for _, _, b, H, t, w in train_recs]
        bk_c, sc_c = _pack_hodge_buckets(exs_all, col_mask=pm_core)
        del exs_all
        th_c = np.zeros(n_tot_params, dtype=np.float64)
        th_c[pm_core] = _solve_hodge_theta_on_buckets(bk_c, sc_c, pen_sub, lam=lam_core)
        del bk_c
        if not cand_cols_s:
            return th_c, th_c.copy(), []

        idx_recs = [(i_r, mtl, b, H, t, w) for i_r, (_, mtl, b, H, t, w) in enumerate(train_recs)]
        u_pids_s = sorted(set(rec_pids))
        rng_in = np.random.default_rng(202604)
        p_bins = [
            set(arr.tolist())
            for arr in np.array_split(
                np.asarray([u_pids_s[int(i)] for i in rng_in.permutation(len(u_pids_s))], dtype=object), 4
            )
        ]
        oof_in: Dict[int, np.ndarray] = {}
        for bp in p_bins:
            val_r = {i_r for i_r, gp in enumerate(rec_pids) if gp in bp}
            tr_r = {i_r for i_r, gp in enumerate(rec_pids) if gp not in bp}
            e_in = [(b, H, t, w) for i_r, _, b, H, t, w in idx_recs if i_r in tr_r]
            b_in, s_in = _pack_hodge_buckets(e_in, col_mask=pm_core)
            del e_in
            t_in = np.zeros(n_tot_params, dtype=np.float64)
            t_in[pm_core] = _solve_hodge_theta_on_buckets(b_in, s_in, pen_sub, lam=lam_core)
            del b_in
            for i_rv in val_r:
                oof_in[i_rv] = t_in

        th_scr, kept_c = screen_and_fit_residual_pair_boost(
            idx_recs, oof_in, th_c, cand_cols_s, min_t_stat=1.20, lam_residual=6.0
        )
        return th_c, th_scr, kept_c

    swap_va25_track_a: Dict[str, Any] = {}
    swap_va25_track_b: Dict[str, Any] = {}
    tr_grp_pids = [Counter(str(p_tr[int(r)]) for r in grp).most_common(1)[0][0] for grp in groups_tr]
    va_grp_pids = [Counter(str(p_va[int(r)]) for r in grp).most_common(1)[0][0] for grp in groups_va]

    # `J0` 0-MoE Reference:
    _, Pva_j0_0m, prs_j0_0m, gam_j0_0m = build_0moe_full_pair_bank_tr(S_j0_tr)
    M_j0_0m_p2_va, Sw_j0_0m_va = run_baseline_marginals_and_pass2_potentials(
        S_j0_0moe_va, groups_va, Pva_j0_0m, prs_j0_0m, gam_j0_0m, Z_cl_va, tl_va
    )
    tr_j0_recs = precache_stage_j_training_designs({"Sa": S_j0_tr, **pk_tr_base}, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, y_tr, tl_tr)
    va_j0_inf = precache_stage_j_inference_bundles(
        M_j0_0m_p2_va, Sw_j0_0m_va, {"Sa": S_j0_0moe_va, **pk_va_base}, spec_models, pair_maps, idx_map,
        n_tot_params, groups_va, tl_va, wlen_va, min_mid_tl=155.0, enable_soft_clade=False,
    )
    th_j0_0m, _, _ = _fit_core_and_tscreened_q4_hodge(
        tr_j0_recs, [tr_grp_pids[rec[0]] for rec in tr_j0_recs], pmask_core11_0m, pen_l_11_0m, (), lam_core=6.0
    )
    M_j0_0m_va = apply_multiband_softclade_hodge(M_j0_0m_p2_va, groups_va, va_j0_inf, th_j0_0m, None, 0.0, 0.0)
    swap_va25_track_a["J0_HandTuned_0MoE_11Ch_Q4Hodge"] = quartile_cycle_and_twin_audit(
        decode_mbr(M_j0_0m_va, S_j0_0moe_va, groups_va, wlen_va, None, b_sv=0.0), pr_I0_va, y_va, p_va, wlen_va, classes
    )
    del tr_j0_recs, va_j0_inf, M_j0_0m_p2_va, Sw_j0_0m_va, M_j0_0m_va, S_j0_tr, S_j0_0moe_va
    gc.collect()

    # `SwapOpt 0-MoE` Track A + True Nested `5x4`-Fold Track B:
    S_sw0_tr_A, S_sw0_va_A = win_swA_0m["S_tr_oof"], win_swA_0m["S_va"]
    _, Pva_sw0_A, prs_sw0_A, gam_sw0_A = build_0moe_full_pair_bank_tr(S_sw0_tr_A)
    M_sw0_p2_va_A, Sw_sw0_va_A = run_baseline_marginals_and_pass2_potentials(
        S_sw0_va_A, groups_va, Pva_sw0_A, prs_sw0_A, gam_sw0_A, Z_cl_va, tl_va
    )
    tr_sw0_recs = precache_stage_j_training_designs({"Sa": S_sw0_tr_A, **pk_tr_base, "swa": Soff_all_tr}, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, y_tr, tl_tr) if False else precache_stage_j_training_designs({"Sa": S_sw0_tr_A, **pk_tr_base}, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, y_tr, tl_tr)
    va_sw0_inf = precache_stage_j_inference_bundles(
        M_sw0_p2_va_A, Sw_sw0_va_A, {"Sa": S_sw0_va_A, **pk_va_base}, spec_models, pair_maps, idx_map,
        n_tot_params, groups_va, tl_va, wlen_va, min_mid_tl=155.0, enable_soft_clade=False,
    )
    tr_sw0_rec_pids = [tr_grp_pids[rec[0]] for rec in tr_sw0_recs]
    th_sw0_11, th_sw0_20, kept_sw0_A = _fit_core_and_tscreened_q4_hodge(
        tr_sw0_recs, tr_sw0_rec_pids, pmask_core11_0m, pen_l_11_0m, cols_9_all, lam_core=6.0
    )
    G_3_sw0_tr = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_sw0_tr_A, groups_tr, y_tr), groups_tr, y_tr, p28_ce, banks_3_tr)

    M_sw0_clean_va_A = apply_multiband_softclade_hodge(M_sw0_p2_va_A, groups_va, va_sw0_inf, th_sw0_11, None, 0.0, 0.0)
    M_sw0_q1_va_A = apply_multichannel_short_clade_booster(M_sw0_clean_va_A, groups_va, tl_va, p28_ce, G_3_sw0_tr, banks_3_va, max_tl_gate=95.0, step_scale=0.45)
    M_sw0_20_va_A = apply_multichannel_short_clade_booster(
        apply_multiband_softclade_hodge(M_sw0_p2_va_A, groups_va, va_sw0_inf, th_sw0_20, None, 0.0, 0.0),
        groups_va, tl_va, p28_ce, G_3_sw0_tr, banks_3_va, max_tl_gate=95.0, step_scale=0.45,
    )
    dec_sw0_A = lambda Mc: decode_mbr(Mc, S_sw0_va_A, groups_va, wlen_va, None, b_sv=0.0)
    swap_va25_track_a["SwapOpt_0MoE_Base_11Ch_Q4Hodge"] = {
        **quartile_cycle_and_twin_audit(dec_sw0_A(M_sw0_clean_va_A), pr_I0_va, y_va, p_va, wlen_va, classes),
        "selected_tr55_council": win_swA_0m_tag,
        "lam_unary_tr55_cv": win_swA_0m["lam_l2_tr55_cv"],
    }
    swap_va25_track_a["SwapOpt_0MoE_Clean11ChQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(dec_sw0_A(M_sw0_q1_va_A), pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_a["SwapOpt_0MoE_Unified20Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = {
        **quartile_cycle_and_twin_audit(dec_sw0_A(M_sw0_20_va_A), pr_I0_va, y_va, p_va, wlen_va, classes),
        "n_screened_q4_pair_coords": len(kept_sw0_A),
        "screened_q4_pair_coords": [ip_to_label[ip] for ip in kept_sw0_A[:16]],
    }
    del va_sw0_inf, M_sw0_p2_va_A, Sw_sw0_va_A, M_sw0_clean_va_A, M_sw0_q1_va_A, M_sw0_20_va_A

    pr_sw0_B_base = np.zeros(len(y_va), dtype=np.int64)
    pr_sw0_B_q1 = np.zeros(len(y_va), dtype=np.int64)
    pr_sw0_B_20 = np.zeros(len(y_va), dtype=np.int64)
    for (itr_out, iva_out), fb in zip(outer_va_splits, swB_0m_folds):
        itr_s, iva_s = set(itr_out.tolist()), set(iva_out.tolist())
        ot_g = {gi for gi, g in enumerate(groups_va) if all(int(r) in itr_s for r in g)}
        ov_g = {gi for gi, g in enumerate(groups_va) if any(int(r) in iva_s for r in g)}
        Pva_f, prs_f, gam_f = build_0moe_full_pair_bank_on_fold(
            np.vstack([S_sw0_tr_A, fb["S_in_oof"]]),
            np.concatenate([y_tr, y_va[itr_out]]),
            np.concatenate([p_tr, np.array([f"va_{x}" for x in p_va[itr_out]])]),
            itr_out,
        )
        S_ff = fb["S_fold_full"]
        va_f_recs = [
            (gi, mtl, b, H, t, w * 1.25)
            for gi, mtl, b, H, t, w in precache_stage_j_training_designs(
                {"Sa": S_ff, **pk_va_base}, spec_models, pair_maps, idx_map, n_tot_params, groups_va, y_va, tl_va
            )
            if gi in ot_g
        ]
        th11_f, th20_f, _ = _fit_core_and_tscreened_q4_hodge(
            list(tr_sw0_recs) + va_f_recs,
            list(tr_sw0_rec_pids) + [f"va_{va_grp_pids[rec[0]]}" for rec in va_f_recs],
            pmask_core11_0m, pen_l_11_0m, cols_9_all, lam_core=6.0,
        )
        del va_f_recs

        ov_groups_list = [groups_va[gi] for gi in sorted(ov_g)]
        M_f_p2, Sw_f_p2 = run_baseline_marginals_and_pass2_potentials(S_ff, ov_groups_list, Pva_f, prs_f, gam_f, Z_cl_va, tl_va)
        inf_f = precache_stage_j_inference_bundles(
            M_f_p2, Sw_f_p2, {"Sa": S_ff, **pk_va_base}, spec_models, pair_maps, idx_map,
            n_tot_params, ov_groups_list, tl_va, wlen_va, min_mid_tl=155.0, enable_soft_clade=False,
        )
        M_f_base = apply_multiband_softclade_hodge(M_f_p2, ov_groups_list, inf_f, th11_f, None, 0.0, 0.0)
        M_f_scr = apply_multiband_softclade_hodge(M_f_p2, ov_groups_list, inf_f, th20_f, None, 0.0, 0.0)
        del inf_f, M_f_p2, Sw_f_p2

        G_ot = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_ff, groups_va, y_va), groups_va, y_va, p28_ce, banks_3_va, active_group_ids=ot_g)
        G_f = (81.0 * G_3_sw0_tr + float(len(ot_g)) * G_ot) / float(81 + max(len(ot_g), 1))
        M_f_q1 = apply_multichannel_short_clade_booster(M_f_base, ov_groups_list, tl_va, p28_ce, G_f, banks_3_va, max_tl_gate=95.0, step_scale=0.45)
        M_f_20 = apply_multichannel_short_clade_booster(M_f_scr, ov_groups_list, tl_va, p28_ce, G_f, banks_3_va, max_tl_gate=95.0, step_scale=0.45)

        pr_sw0_B_base[iva_out] = decode_mbr(M_f_base, S_ff, ov_groups_list, wlen_va, None, b_sv=0.0)[iva_out]
        pr_sw0_B_q1[iva_out] = decode_mbr(M_f_q1, S_ff, ov_groups_list, wlen_va, None, b_sv=0.0)[iva_out]
        pr_sw0_B_20[iva_out] = decode_mbr(M_f_20, S_ff, ov_groups_list, wlen_va, None, b_sv=0.0)[iva_out]

    swap_va25_track_b["SwapOpt_0MoE_Base_11Ch_Q4Hodge"] = quartile_cycle_and_twin_audit(pr_sw0_B_base, pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_b["SwapOpt_0MoE_Clean11ChQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(pr_sw0_B_q1, pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_b["SwapOpt_0MoE_Unified20Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(pr_sw0_B_20, pr_I0_va, y_va, p_va, wlen_va, classes)
    del tr_sw0_recs, swB_0m_folds
    gc.collect()

    # `SwapOpt AllHybrid` Track A + True Nested `5x4`-Fold Track B:
    S_swa_tr_A, S_swa_va_A = win_swA_all["S_tr_oof"], win_swA_all["S_va"]
    M_swa_p2_va_A, Sw_swa_va_A = run_baseline_marginals_and_pass2_potentials(
        S_swa_va_A, groups_va, Pva_I1, prs_I1, gam_I1, Z_cl_va, tl_va
    )
    tr_swa_recs = precache_stage_j_training_designs({"Sa": S_swa_tr_A, **pk_tr_base}, spec_models, pair_maps, idx_map, n_tot_params, groups_tr, y_tr, tl_tr)
    va_swa_inf = precache_stage_j_inference_bundles(
        M_swa_p2_va_A, Sw_swa_va_A, {"Sa": S_swa_va_A, **pk_va_base}, spec_models, pair_maps, idx_map,
        n_tot_params, groups_va, tl_va, wlen_va, min_mid_tl=155.0, enable_soft_clade=False,
    )
    tr_swa_rec_pids = [tr_grp_pids[rec[0]] for rec in tr_swa_recs]
    th_swa_13, th_swa_22, kept_swa_A = _fit_core_and_tscreened_q4_hodge(
        tr_swa_recs, tr_swa_rec_pids, pmask_core13, pen_l_13, cols_9_all, lam_core=6.0
    )
    G_3_swa_tr = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_swa_tr_A, groups_tr, y_tr), groups_tr, y_tr, p28_ce, banks_3_tr)

    M_swa_clean_va_A = apply_multiband_softclade_hodge(M_swa_p2_va_A, groups_va, va_swa_inf, th_swa_13, None, 0.0, 0.0)
    M_swa_q1_va_A = apply_multichannel_short_clade_booster(M_swa_clean_va_A, groups_va, tl_va, p28_ce, G_3_swa_tr, banks_3_va, max_tl_gate=95.0, step_scale=0.45)
    M_swa_22_va_A = apply_multichannel_short_clade_booster(
        apply_multiband_softclade_hodge(M_swa_p2_va_A, groups_va, va_swa_inf, th_swa_22, None, 0.0, 0.0),
        groups_va, tl_va, p28_ce, G_3_swa_tr, banks_3_va, max_tl_gate=95.0, step_scale=0.45,
    )
    dec_swa_A = lambda Mc: decode_mbr(Mc, S_swa_va_A, groups_va, wlen_va, M_sv_va, b_sv=0.04)
    swap_va25_track_a["SwapOpt_AllHybrid_Base_13Ch_Q4Hodge"] = {
        **quartile_cycle_and_twin_audit(dec_swa_A(M_swa_clean_va_A), pr_I0_va, y_va, p_va, wlen_va, classes),
        "selected_tr55_council": win_swA_all_tag,
        "lam_unary_tr55_cv": win_swA_all["lam_l2_tr55_cv"],
    }
    swap_va25_track_a["SwapOpt_AllHybrid_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(dec_swa_A(M_swa_q1_va_A), pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_a["SwapOpt_AllHybrid_Unified22Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = {
        **quartile_cycle_and_twin_audit(dec_swa_A(M_swa_22_va_A), pr_I0_va, y_va, p_va, wlen_va, classes),
        "n_screened_q4_pair_coords": len(kept_swa_A),
        "screened_q4_pair_coords": [ip_to_label[ip] for ip in kept_swa_A[:16]],
    }
    del va_swa_inf, M_swa_p2_va_A, Sw_swa_va_A, M_swa_clean_va_A, M_swa_q1_va_A, M_swa_22_va_A

    pr_swa_B_base = np.zeros(len(y_va), dtype=np.int64)
    pr_swa_B_q1 = np.zeros(len(y_va), dtype=np.int64)
    pr_swa_B_22 = np.zeros(len(y_va), dtype=np.int64)
    for (itr_out, iva_out), fb in zip(outer_va_splits, swB_all_folds):
        itr_s, iva_s = set(itr_out.tolist()), set(iva_out.tolist())
        ot_g = {gi for gi, g in enumerate(groups_va) if all(int(r) in itr_s for r in g)}
        ov_g = {gi for gi, g in enumerate(groups_va) if any(int(r) in iva_s for r in g)}
        S_ff = fb["S_fold_full"]

        S_comb = np.vstack([S_swa_tr_A, fb["S_in_oof"]])
        Pb_comb = np.vstack([P_tr_base, P_va_base[itr_out]])
        for kb, (aa_i, bb_i) in enumerate(pairs_base):
            if gam_base[kb] > 0:
                S_comb[:, aa_i] += 0.85 * gam_base[kb] * Pb_comb[:, kb]
                S_comb[:, bb_i] -= 0.85 * gam_base[kb] * Pb_comb[:, kb]
        gm_m_f = calibrate_pair_gammas_on_oof(
            np.vstack([Pt25_tr[:, miss_idx], Pt25_va[itr_out][:, miss_idx]]),
            [p_si_all[i] for i in miss_idx],
            S_comb,
            np.concatenate([y_tr, y_va[itr_out]]),
            np.concatenate([p_tr, np.array([f"va_{x}" for x in p_va[itr_out]])]),
            l2_reg=0.08, min_loss_gain=0.0005, min_pair_swap_acc=0.58,
        )
        gam_I1_f = np.concatenate([gam_base, gm_m_f * 0.55])

        va_f_recs = [
            (gi, mtl, b, H, t, w * 1.25)
            for gi, mtl, b, H, t, w in precache_stage_j_training_designs(
                {"Sa": S_ff, **pk_va_base}, spec_models, pair_maps, idx_map, n_tot_params, groups_va, y_va, tl_va
            )
            if gi in ot_g
        ]
        th13_f, th22_f, _ = _fit_core_and_tscreened_q4_hodge(
            list(tr_swa_recs) + va_f_recs,
            list(tr_swa_rec_pids) + [f"va_{va_grp_pids[rec[0]]}" for rec in va_f_recs],
            pmask_core13, pen_l_13, cols_9_all, lam_core=6.0,
        )
        del va_f_recs

        ov_groups_list = [groups_va[gi] for gi in sorted(ov_g)]
        M_f_p2, Sw_f_p2 = run_baseline_marginals_and_pass2_potentials(S_ff, ov_groups_list, Pva_I1, prs_I1, gam_I1_f, Z_cl_va, tl_va)
        inf_f = precache_stage_j_inference_bundles(
            M_f_p2, Sw_f_p2, {"Sa": S_ff, **pk_va_base}, spec_models, pair_maps, idx_map,
            n_tot_params, ov_groups_list, tl_va, wlen_va, min_mid_tl=155.0, enable_soft_clade=False,
        )
        M_f_base = apply_multiband_softclade_hodge(M_f_p2, ov_groups_list, inf_f, th13_f, None, 0.0, 0.0)
        M_f_scr = apply_multiband_softclade_hodge(M_f_p2, ov_groups_list, inf_f, th22_f, None, 0.0, 0.0)
        del inf_f, M_f_p2, Sw_f_p2

        G_ot = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_ff, groups_va, y_va), groups_va, y_va, p28_ce, banks_3_va, active_group_ids=ot_g)
        G_f = (81.0 * G_3_swa_tr + float(len(ot_g)) * G_ot) / float(81 + max(len(ot_g), 1))
        M_f_q1 = apply_multichannel_short_clade_booster(M_f_base, ov_groups_list, tl_va, p28_ce, G_f, banks_3_va, max_tl_gate=95.0, step_scale=0.45)
        M_f_22 = apply_multichannel_short_clade_booster(M_f_scr, ov_groups_list, tl_va, p28_ce, G_f, banks_3_va, max_tl_gate=95.0, step_scale=0.45)

        pr_swa_B_base[iva_out] = decode_mbr(M_f_base, S_ff, ov_groups_list, wlen_va, M_sv_va, b_sv=0.04)[iva_out]
        pr_swa_B_q1[iva_out] = decode_mbr(M_f_q1, S_ff, ov_groups_list, wlen_va, M_sv_va, b_sv=0.04)[iva_out]
        pr_swa_B_22[iva_out] = decode_mbr(M_f_22, S_ff, ov_groups_list, wlen_va, M_sv_va, b_sv=0.04)[iva_out]

    swap_va25_track_b["SwapOpt_AllHybrid_Base_13Ch_Q4Hodge"] = quartile_cycle_and_twin_audit(pr_swa_B_base, pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_b["SwapOpt_AllHybrid_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(pr_swa_B_q1, pr_I0_va, y_va, p_va, wlen_va, classes)
    swap_va25_track_b["SwapOpt_AllHybrid_Unified22Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT"] = quartile_cycle_and_twin_audit(pr_swa_B_22, pr_I0_va, y_va, p_va, wlen_va, classes)

    del (
        tr_swa_recs, swB_all_folds, pk_tr_base, pk_va_base, Pva_I1,
        Pt25_tr, Pt25_va, Pq8_tr, Pq8_va, Pgm_tr, Pgm_va, Pctx_tr, Pctx_va, Pgd_tr, Pgd_va,
        Pqda_tr, Pqda_va, Poff_tr, Poff_va, Pcl_tr, Pcl_va, Pbilc_tr, Pbilc_va, Pbili_tr, Pbili_va,
        Pfr_n_tr, Pfr_n_va, M_sv_va,
        ll_tr_m, ll_va_m, q8_22k_tr, q8_22k_va, gm_22k_tr, gm_22k_va, Sw_all_tr, Sw_all_va, Soff_all_tr, Soff_all_va,
        sv_ctx_tr, sv_ctx_va, sv_set_tr, sv_set_va, Lrel_tr, Lrel_va,
    )
    release_hodge_scratch_buffer()
    _log_mem("07_phaseB_va25_swapopt_done")

    # =========================================================================
    # Protocol 2: Homogeneous Per-Fold Refitted `SwapOpt` (`0-MoE` & `AllHybrid`) + Unified `22Ch` Hodge
    #             + `< 95`-Token `Q1` `[CE + VFree_QKT]` `119`-Prompt (`N = 2,141`, `0` `te20`) `10x5`-Fold CV!
    # =========================================================================
    t_rot2 = time.time()
    N_dev = len(y_dev)
    texts_dev = texts_tr + texts_va
    Bw_dev = build_length_design_basis(wlen_dev)
    g_sh_dev, g_vsh_dev, g_lg_dev = compute_two_regime_gates(wlen_dev)

    # Load compact `float32` raw pair projections on `dev` (`2141 x 28 x 4B = 0.24 MB` each):
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        P_t25_raw_dev = np.vstack([si_d["P_true25k"][tr_idx].astype(np.float32), si_d["P_true25k"][va_idx].astype(np.float32)])
    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        P_ctx_raw_dev = np.vstack([nl["P_ctx_28"][tr_idx].astype(np.float32), nl["P_ctx_28"][va_idx].astype(np.float32)])
    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_comp_2 = c255["tok_len_comp"].astype(np.float64)
    g_sh_c2 = expit((125.0 - tl_comp_2) / 25.0)[:, None]
    with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
        P_qda_c2 = sib["P_qda640_28_all"].astype(np.float32)
        P_off_c2 = (0.70 * sib["P_joint5120_28_all"] + 0.30 * (g_sh_c2 * sib["P_joint5120_28_sh"] + (1.0 - g_sh_c2) * sib["P_joint5120_28_lg"])).astype(np.float32)
        P_cl_c2 = (0.70 * sib["P_clade2560_28_all"] + 0.30 * (g_sh_c2 * sib["P_clade2560_28_sh"] + (1.0 - g_sh_c2) * sib["P_clade2560_28_lg"])).astype(np.float32)
        P_qda_raw_dev = np.vstack([P_qda_c2[tr_idx], P_qda_c2[va_idx]])
        P_off_raw_dev = np.vstack([P_off_c2[tr_idx], P_off_c2[va_idx]])
        P_cl_raw_dev = np.vstack([P_cl_c2[tr_idx], P_cl_c2[va_idx]])
        del P_qda_c2, P_off_c2, P_cl_c2
    del tl_comp_2, g_sh_c2
    with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
        S_bc = np.mean(bil["S_const_streams"].astype(np.float32), axis=0)
        S_bi = np.mean(bil["S_inter_streams"].astype(np.float32), axis=0)
    P_bc_all = np.column_stack([S_bc[:, a] - S_bc[:, b] for a, b in p28_ib]).astype(np.float32)
    P_bi_all = np.column_stack([S_bi[:, a] - S_bi[:, b] for a, b in p28_ib]).astype(np.float32)
    P_bilc_raw_dev = np.vstack([P_bc_all[tr_idx], P_bc_all[va_idx]])
    P_bili_raw_dev = np.vstack([P_bi_all[tr_idx], P_bi_all[va_idx]])
    del S_bc, S_bi, P_bc_all, P_bi_all

    qh_raw_dev = np.vstack([qh_raw_tr, qh_raw_va]).astype(np.float32)
    qf_raw_dev = np.vstack([qf_raw_tr, qf_raw_va]).astype(np.float32)
    qc_raw_dev = np.vstack([qc_raw_tr, qc_raw_va]).astype(np.float32)
    ob_raw_dev = np.vstack([ob_raw_tr, ob_raw_va]).astype(np.float32)
    q8_raw_dev = np.vstack([q8_raw_tr, q8_raw_va]).astype(np.float32)
    ll_raw_dev = np.vstack([ll_raw_tr, ll_raw_va]).astype(np.float32)
    q8_22k_raw_dev = np.vstack([q8_22k_raw_tr, q8_22k_raw_va])
    gm_22k_raw_dev = np.vstack([gm_22k_raw_tr, gm_22k_raw_va])
    sv_ind_raw_dev = np.vstack([sv_ind_raw_tr, sv_ind_raw_va])
    sv_ctx_raw_dev = np.vstack([sv_ctx_raw_tr, sv_ctx_raw_va])
    sv_set_raw_dev = np.vstack([sv_set_raw_tr, sv_set_raw_va])
    bidir_raw_dev = np.vstack([bidir_raw_tr, bidir_raw_va])
    xperp_raw_dev = np.vstack([xperp_raw_tr, xperp_raw_va])

    raw_sw_sh_dev = np.vstack([raw_sw_sh_tr, raw_sw_sh_va])
    raw_sw_all_dev = np.vstack([raw_sw_all_tr, raw_sw_all_va])
    raw_sw_lg_dev = np.vstack([raw_sw_lg_tr, raw_sw_lg_va])
    raw_soff_sh_dev = np.vstack([raw_soff_sh_tr, raw_soff_sh_va])
    raw_soff_all_dev = np.vstack([raw_soff_all_tr, raw_soff_all_va])
    raw_soff_lg_dev = np.vstack([raw_soff_lg_tr, raw_soff_lg_va])
    raw_q8_wsh_dev = np.vstack([raw_q8_wsh_tr, raw_q8_wsh_va])
    raw_q8_wlg_dev = np.vstack([raw_q8_wlg_tr, raw_q8_wlg_va])
    raw_q8_wop_dev = np.vstack([raw_q8_wop_tr, raw_q8_wop_va])
    raw_gm_wsh_dev = np.vstack([raw_gm_wsh_tr, raw_gm_wsh_va])
    raw_gm_wlg_dev = np.vstack([raw_gm_wlg_tr, raw_gm_wlg_va])
    raw_gm_wop_dev = np.vstack([raw_gm_wop_tr, raw_gm_wop_va])

    P_base_dev = np.vstack([P_tr_base, P_va_base]).astype(np.float32)
    Pq8_raw_dev = np.vstack([Pq8_raw_tr, Pq8_raw_va])
    Pgm_raw_dev = np.vstack([Pgm_raw_tr, Pgm_raw_va])
    P_gd_raw_dev = np.vstack([P_gd_raw_tr, P_gd_raw_va])

    Z640_dev = np.vstack([Z640_tr, Z640_va])
    Zxp_dev = np.vstack([Zxp_tr, Zxp_va])
    K64_dev = np.vstack([K64_tr, K64_va])
    E64_dev = np.vstack([E64_tr, E64_va])
    Z_cl_dev = {cn: np.vstack([Z_cl_tr[cn], Z_cl_va[cn]]) for cn in DEFAULT_SIBLING_CLADES}

    # Precompute 100%-Open-Pool Fixed4 edges across true prompt groups on `dev` (`0.25s`, `8.1 MB`):
    by_p_dev_true: Dict[str, List[int]] = defaultdict(list)
    for idx_d, pid_d in enumerate(p_dev):
        by_p_dev_true[str(pid_d)].append(idx_d)
    f4_eidx_dev, f4_esc_dev = precompute_openpool_fixed4_edges(
        Z640_dev, Zxp_dev, K64_dev, E64_dev, list(by_p_dev_true.values()), spec_models, p28_si
    )

    del (
        qh_raw_tr, qh_raw_va, qf_raw_tr, qf_raw_va, qc_raw_tr, qc_raw_va, ob_raw_tr, ob_raw_va,
        q8_raw_tr, q8_raw_va, ll_raw_tr, ll_raw_va, q8_22k_raw_tr, q8_22k_raw_va, gm_22k_raw_tr, gm_22k_raw_va,
        sv_ind_raw_tr, sv_ind_raw_va, sv_ctx_raw_tr, sv_ctx_raw_va, sv_set_raw_tr, sv_set_raw_va,
        bidir_raw_tr, bidir_raw_va, xperp_raw_tr, xperp_raw_va,
        raw_sw_sh_tr, raw_sw_sh_va, raw_sw_all_tr, raw_sw_all_va, raw_sw_lg_tr, raw_sw_lg_va,
        raw_soff_sh_tr, raw_soff_sh_va, raw_soff_all_tr, raw_soff_all_va, raw_soff_lg_tr, raw_soff_lg_va,
        raw_q8_wsh_tr, raw_q8_wsh_va, raw_q8_wlg_tr, raw_q8_wlg_va, raw_q8_wop_tr, raw_q8_wop_va,
        raw_gm_wsh_tr, raw_gm_wsh_va, raw_gm_wlg_tr, raw_gm_wlg_va, raw_gm_wop_tr, raw_gm_wop_va,
        P_tr_base, P_va_base, Pq8_raw_tr, Pq8_raw_va, Pgm_raw_tr, Pgm_raw_va, P_gd_raw_tr, P_gd_raw_va,
        Z640_tr, Z640_va, Zxp_tr, Zxp_va, K64_tr, K64_va, E64_tr, E64_va, Z_cl_tr, Z_cl_va,
        f4_eidx_tr, f4_esc_tr, f4_eidx_va, f4_esc_va,
    )
    gc.collect()
    _log_mem("08_protocol2_dev_compact_ready")

    names_pb = [
        "StageH2_SetVoice255k_Qwen3_4B_IndMLP", "Qwen3_4B_270k_DualBand_rsLoRA_PLDA_0MoE",
        "Qwen3_4B_25600D_Hidden_PLDA_0MoE", "StageIB_255k_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE", "StageH1_Qwen3_8B_22k_0MoE", "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE", "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE", "SmolLM2_1p7B_SecondObserver_0MoE",
        "StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "StageE_7Obs_MultiLineage_CrossPerp_0MoE",
    ]
    within_pb = [False, False, False, True, True, False, False, False, False, False, False, False, False]
    reg_w_pb = [1.4, 1.0, 1.4, 2.2, 2.2, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0, 1.4, 1.4]
    w0_sh_pb = np.array([0.195, 0.125, 0.155, 0.056, 0.030, 0.102, 0.114, 0.048, 0.048, 0.024, 0.041, 0.034, 0.028], dtype=np.float64)
    w0_lg_pb = np.array([0.180, 0.175, 0.190, 0.032, 0.018, 0.068, 0.068, 0.052, 0.034, 0.042, 0.035, 0.058, 0.048], dtype=np.float64)
    w0_sh_pb_0m = np.array([0.165, 0.285, 0.065, 0.035, 0.112, 0.125, 0.052, 0.052, 0.026, 0.044, 0.022, 0.017], dtype=np.float64)
    w0_lg_pb_0m = np.array([0.215, 0.295, 0.038, 0.020, 0.075, 0.075, 0.058, 0.036, 0.046, 0.038, 0.062, 0.042], dtype=np.float64)

    rot2_models = (
        "B1_StageI_HandTuned_11Ch_Q4Hodge_0MoE",
        "B1_StageI_HandTuned_13Ch_Q4Hodge_AllHybrid",
        "B1c_StageI_HandTuned_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid",
        "B2_SwapOpt_Base_11Ch_Q4Hodge_0MoE",
        "B3a_SwapOpt_Clean11ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_0MoE",
        "B3b_SwapOpt_Unified20Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_0MoE",
        "B2_SwapOpt_Base_13Ch_Q4Hodge_AllHybrid",
        "B3a_SwapOpt_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid",
        "B3b_SwapOpt_Unified22Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid",
    )
    rot2_per_seed: Dict[str, List[Dict[str, Any]]] = {m_nm: [] for m_nm in rot2_models}
    rot2_blind_aris: List[float] = []
    sv_memo_dev: Dict[Tuple[int, ...], np.ndarray] = {}

    def _get_sv_marginals_fold(iva_d: np.ndarray, grps_iva: Sequence[Sequence[int]]) -> np.ndarray:
        M_sv_f = np.zeros((len(iva_d), C), dtype=np.float64)
        for g in grps_iva:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) == 0:
                continue
            d_rows = iva_d[ii]
            if len(ii) == 1:
                r0 = int(d_rows[0])
                sm0 = 0.5 * sv_ctx_raw_dev[r0 : r0 + 1].astype(np.float64) + 0.5 * sv_set_raw_dev[r0 : r0 + 1].astype(np.float64)
                M_sv_f[ii] = softmax(sm0 / 2.2, axis=1)
                continue
            ord_g = np.argsort(d_rows)
            key = tuple(int(x) for x in d_rows[ord_g])
            cached = sv_memo_dev.get(key)
            if cached is None:
                sm_g = 0.5 * sv_ctx_raw_dev[d_rows[ord_g]].astype(np.float64) + 0.5 * sv_set_raw_dev[d_rows[ord_g]].astype(np.float64)
                cached, _ = fast_permanent_marginals_and_logz(sm_g / 2.2)
                sv_memo_dev[key] = cached
            inv_o = np.empty_like(ord_g)
            inv_o[ord_g] = np.arange(len(ord_g))
            M_sv_f[ii] = cached[inv_o]
        return M_sv_f

    def _slice_fixed4_for_subsplit(
        sub_dev_idx: np.ndarray, grps_sub: Sequence[Sequence[int]]
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray]:
        eidx_s: Dict[Tuple[int, int], int] = {}
        e_rows: List[Tuple[int, float]] = []
        for g in grps_sub:
            rs = sorted(int(r) for r in g)
            for ia in range(len(rs)):
                for ib in range(ia + 1, len(rs)):
                    u_l, v_l = rs[ia], rs[ib]
                    d_u, d_v = int(sub_dev_idx[u_l]), int(sub_dev_idx[v_l])
                    kf = (d_u, d_v) if d_u < d_v else (d_v, d_u)
                    ei = f4_eidx_dev.get(kf)
                    if ei is not None:
                        eidx_s[(u_l, v_l)] = len(e_rows)
                        e_rows.append((ei, 1.0 if d_u < d_v else -1.0))
        if not e_rows:
            return eidx_s, np.zeros((0, len(p28_si), 4), dtype=np.float32)
        idxs_f = np.array([x[0] for x in e_rows], dtype=np.int64)
        sgns_f = np.array([x[1] for x in e_rows], dtype=np.float32)[:, None, None]
        return eidx_s, f4_esc_dev[idxs_f] * sgns_f

    def _slice_edge_bank_for_subsplit(
        sub_dev_idx: np.ndarray,
        grps_sub: Sequence[Sequence[int]],
        eidx_full: Dict[Tuple[int, int], int],
        sc_raw_full: np.ndarray,
        pw_raw_full: np.ndarray,
        sd_e_ref: Optional[np.ndarray] = None,
        sd_pw_ref: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eidx_sub: Dict[Tuple[int, int], int] = {}
        e_rows_full: List[Tuple[int, float]] = []
        for g in grps_sub:
            rs = sorted(int(r) for r in g)
            for ia in range(len(rs)):
                for ib in range(ia + 1, len(rs)):
                    u_l, v_l = rs[ia], rs[ib]
                    d_u, d_v = int(sub_dev_idx[u_l]), int(sub_dev_idx[v_l])
                    key_f = (d_u, d_v) if d_u < d_v else (d_v, d_u)
                    ei_f = eidx_full.get(key_f)
                    if ei_f is not None:
                        eidx_sub[(u_l, v_l)] = len(e_rows_full)
                        e_rows_full.append((ei_f, 1.0 if d_u < d_v else -1.0))
        if e_rows_full:
            idxs_f = np.array([x[0] for x in e_rows_full], dtype=np.int64)
            sgns_f = np.array([x[1] for x in e_rows_full], dtype=np.float64)[:, None]
            sc_sub_raw = sc_raw_full[idxs_f].astype(np.float64) * sgns_f
        else:
            sc_sub_raw = np.zeros((0, len(p28_ce)), dtype=np.float64)
        sd_e = np.maximum(np.std(sc_sub_raw, axis=0, keepdims=True), 1e-6) if sd_e_ref is None else sd_e_ref
        sc_sub_n = (sc_sub_raw / sd_e).astype(np.float32)

        pw_c = group_center_pair_projections(pw_raw_full[sub_dev_idx].astype(np.float64), grps_sub)
        sd_pw = np.maximum(np.std(pw_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6) if sd_pw_ref is None else sd_pw_ref
        return eidx_sub, sc_sub_n, pw_c / sd_pw, sd_e, sd_pw

    for seed_b in range(10):
        ts_b = time.time()
        folds_b = make_seeded_prompt_5folds(p_dev, y_dev, n_splits=5, seed=seed_b + 100)
        oof_b = {m_nm: np.zeros(N_dev, dtype=np.int64) for m_nm in rot2_models}

        for itr_d, iva_d in folds_b:
            by_p_itr: Dict[str, List[int]] = defaultdict(list)
            for li, r_d in enumerate(itr_d):
                by_p_itr[str(p_dev[int(r_d)])].append(li)
            grps_itr = list(by_p_itr.values())
            itr_grp_pids = list(by_p_itr.keys())

            cid_iva, grps_iva, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix([texts_dev[int(i)] for i in iva_d]))
            rot2_blind_aris.append(float(adjusted_rand_score(p_dev[iva_d], cid_iva)))

            Bw_itr, Bw_iva = Bw_dev[itr_d], Bw_dev[iva_d]
            gsh_itr, gvsh_itr, glg_itr = g_sh_dev[itr_d], g_vsh_dev[itr_d], g_lg_dev[itr_d]
            gsh_iva, gvsh_iva, glg_iva = g_sh_dev[iva_d], g_vsh_dev[iva_d], g_lg_dev[iva_d]

            norm_b = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_raw_dev[itr_d].astype(np.float64))
            qh_tr_b, qh_va_b = norm_b.fit_transform_pointwise("qh", qh_raw_dev[itr_d].astype(np.float64), qh_raw_dev[iva_d].astype(np.float64))
            _, _, Lr_qh_tr, Lr_qh_va = detrend_fit_predict(qh_raw_dev[itr_d].astype(np.float64), qh_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva, grps_itr, grps_iva)
            qf_tr_b, qf_va_b, _, _ = detrend_fit_predict(qf_raw_dev[itr_d].astype(np.float64), qf_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            qc_tr_b, qc_va_b, _, _ = detrend_fit_predict(qc_raw_dev[itr_d].astype(np.float64), qc_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            ob_tr_b, ob_va_b, _, _ = detrend_fit_predict(ob_raw_dev[itr_d].astype(np.float64), ob_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            q8_tr_b, q8_va_b, _, _ = detrend_fit_predict(q8_raw_dev[itr_d].astype(np.float64), q8_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)

            ll_dt_tr_b, ll_dt_va_b, Lr_ll_tr, Lr_ll_va = detrend_fit_predict(ll_raw_dev[itr_d].astype(np.float64), ll_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva, grps_itr, grps_iva)
            ll_tr_b, ll_va_b = norm_b.fit_transform_pointwise("ll", ll_dt_tr_b, ll_dt_va_b)
            q8k_dt_tr, q8k_dt_va, Lr_q8_tr, Lr_q8_va = detrend_fit_predict(q8_22k_raw_dev[itr_d].astype(np.float64), q8_22k_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva, grps_itr, grps_iva)
            gmk_dt_tr, gmk_dt_va, Lr_gm_tr, Lr_gm_va = detrend_fit_predict(gm_22k_raw_dev[itr_d].astype(np.float64), gm_22k_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva, grps_itr, grps_iva)
            q8k_tr_b, q8k_va_b = norm_b.fit_transform_pointwise("q8k", q8k_dt_tr, q8k_dt_va)
            gmk_tr_b, gmk_va_b = norm_b.fit_transform_pointwise("gmk", gmk_dt_tr, gmk_dt_va)

            svi_dt_tr, svi_dt_va, _, _ = detrend_fit_predict(sv_ind_raw_dev[itr_d].astype(np.float64), sv_ind_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            svi_tr_b, svi_va_b = norm_b.fit_transform_pointwise("svi", svi_dt_tr, svi_dt_va)
            bd_dt_tr, bd_dt_va, _, _ = detrend_fit_predict(bidir_raw_dev[itr_d].astype(np.float64), bidir_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            bd_tr_b, bd_va_b = norm_b.fit_transform_pointwise("bd", bd_dt_tr, bd_dt_va)
            xp_dt_tr, xp_dt_va, _, _ = detrend_fit_predict(xperp_raw_dev[itr_d].astype(np.float64), xperp_raw_dev[iva_d].astype(np.float64), Bw_itr, Bw_iva)
            xp_tr_b, xp_va_b = norm_b.fit_transform_pointwise("xp", xp_dt_tr, xp_dt_va)

            sw_sh_tr_b, sw_sh_va_b = norm_b.fit_transform_group_centered("sw_sh", raw_sw_sh_dev[itr_d], grps_itr, raw_sw_sh_dev[iva_d], grps_iva)
            sw_all_tr_b, sw_all_va_b = norm_b.fit_transform_group_centered("sw_all", raw_sw_all_dev[itr_d], grps_itr, raw_sw_all_dev[iva_d], grps_iva)
            sw_lg_tr_b, sw_lg_va_b = norm_b.fit_transform_group_centered("sw_lg", raw_sw_lg_dev[itr_d], grps_itr, raw_sw_lg_dev[iva_d], grps_iva)
            soff_sh_tr_b, soff_sh_va_b = norm_b.fit_transform_group_centered("soff_sh", raw_soff_sh_dev[itr_d], grps_itr, raw_soff_sh_dev[iva_d], grps_iva)
            soff_all_tr_b, soff_all_va_b = norm_b.fit_transform_group_centered("soff_all", raw_soff_all_dev[itr_d], grps_itr, raw_soff_all_dev[iva_d], grps_iva)
            soff_lg_tr_b, soff_lg_va_b = norm_b.fit_transform_group_centered("soff_lg", raw_soff_lg_dev[itr_d], grps_itr, raw_soff_lg_dev[iva_d], grps_iva)

            q8_ws_tr, q8_ws_va = norm_b.fit_transform_group_centered("q8_ws", raw_q8_wsh_dev[itr_d], grps_itr, raw_q8_wsh_dev[iva_d], grps_iva)
            q8_wl_tr, q8_wl_va = norm_b.fit_transform_group_centered("q8_wl", raw_q8_wlg_dev[itr_d], grps_itr, raw_q8_wlg_dev[iva_d], grps_iva)
            q8_wo_tr, q8_wo_va = norm_b.fit_transform_group_centered("q8_wo", raw_q8_wop_dev[itr_d], grps_itr, raw_q8_wop_dev[iva_d], grps_iva)
            gm_ws_tr, gm_ws_va = norm_b.fit_transform_group_centered("gm_ws", raw_gm_wsh_dev[itr_d], grps_itr, raw_gm_wsh_dev[iva_d], grps_iva)
            gm_wl_tr, gm_wl_va = norm_b.fit_transform_group_centered("gm_wl", raw_gm_wlg_dev[itr_d], grps_itr, raw_gm_wlg_dev[iva_d], grps_iva)
            gm_wo_tr, gm_wo_va = norm_b.fit_transform_group_centered("gm_wo", raw_gm_wop_dev[itr_d], grps_itr, raw_gm_wop_dev[iva_d], grps_iva)

            svc_tr_b, svc_va_b = norm_b.fit_transform_pointwise("svc", sv_ctx_raw_dev[itr_d].astype(np.float64), sv_ctx_raw_dev[iva_d].astype(np.float64))
            svs_tr_b, svs_va_b = norm_b.fit_transform_pointwise("svs", sv_set_raw_dev[itr_d].astype(np.float64), sv_set_raw_dev[iva_d].astype(np.float64))
            Lr_tr_b, Lr_va_b = norm_b.fit_transform_pointwise(
                "Lr",
                0.45 * Lr_qh_tr + 0.20 * Lr_ll_tr + 0.18 * Lr_q8_tr + 0.17 * Lr_gm_tr,
                0.45 * Lr_qh_va + 0.20 * Lr_ll_va + 0.18 * Lr_q8_va + 0.17 * Lr_gm_va,
            )
            for g_s in grps_iva:
                if len(g_s) <= 1:
                    Lr_va_b[np.asarray(g_s, dtype=np.int64)] = 0.0

            h1_q8_sh_tr = 0.70 * q8k_tr_b + 0.24 * q8_ws_tr + 0.06 * gvsh_itr * q8_wo_tr
            h1_gm_sh_tr = 0.70 * gmk_tr_b + 0.24 * gm_ws_tr + 0.06 * gvsh_itr * gm_wo_tr
            h1_q8_lg_tr = 0.76 * q8k_tr_b + 0.24 * q8_wl_tr
            h1_gm_lg_tr = 0.76 * gmk_tr_b + 0.24 * gm_wl_tr
            h1_q8_sh_va = 0.70 * q8k_va_b + 0.24 * q8_ws_va + 0.06 * gvsh_iva * q8_wo_va
            h1_gm_sh_va = 0.70 * gmk_va_b + 0.24 * gm_ws_va + 0.06 * gvsh_iva * gm_wo_va
            h1_q8_lg_va = 0.76 * q8k_va_b + 0.24 * q8_wl_va
            h1_gm_lg_va = 0.76 * gmk_va_b + 0.24 * gm_wl_va

            M_sv_iva = _get_sv_marginals_fold(iva_d, grps_iva)

            def _norm_p_fold_dev(P_dev_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                Ptr_c = group_center_pair_projections(P_dev_s[itr_d].astype(np.float64), grps_itr)
                Pva_c = group_center_pair_projections(P_dev_s[iva_d].astype(np.float64), grps_iva)
                sd_p = np.maximum(np.std(Ptr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                return Ptr_c / sd_p, Pva_c / sd_p

            Pt25_itr, Pt25_iva = _norm_p_fold_dev(P_t25_raw_dev)
            Pq8_itr, Pq8_iva = _norm_p_fold_dev(Pq8_raw_dev)
            Pgm_itr, Pgm_iva = _norm_p_fold_dev(Pgm_raw_dev)
            Pctx_itr, Pctx_iva = _norm_p_fold_dev(P_ctx_raw_dev)
            Pgd_itr, Pgd_iva = _norm_p_fold_dev(P_gd_raw_dev)
            Pqda_itr, Pqda_iva = _norm_p_fold_dev(P_qda_raw_dev)
            Poff_itr, Poff_iva = _norm_p_fold_dev(P_off_raw_dev)
            Pcl_itr, Pcl_iva = _norm_p_fold_dev(P_cl_raw_dev)
            Pbilc_itr, Pbilc_iva = _norm_p_fold_dev(P_bilc_raw_dev)
            Pbili_itr, Pbili_iva = _norm_p_fold_dev(P_bili_raw_dev)

            Pfr_itr_c = group_center_pair_projections(0.5 * Pq8_itr + 0.5 * Pgm_itr, grps_itr)
            Pfr_iva_c = group_center_pair_projections(0.5 * Pq8_iva + 0.5 * Pgm_iva, grps_iva)
            sd_pfr_f = np.maximum(np.std(Pfr_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Pfr_itr, Pfr_iva = Pfr_itr_c / sd_pfr_f, Pfr_iva_c / sd_pfr_f

            f4_ei_tr_f, f4_sc_tr_f = _slice_fixed4_for_subsplit(itr_d, grps_itr)
            f4_ei_va_f, f4_sc_va_f = _slice_fixed4_for_subsplit(iva_d, grps_iva)

            ce_ei_tr_f, ce_sc_tr_f, pce_tr_f, sd_ce_e, sd_ce_pw = _slice_edge_bank_for_subsplit(itr_d, grps_itr, ce_eidx_dev, ce_sc_raw_dev, ce_pw_raw_dev)
            ce_ei_va_f, ce_sc_va_f, pce_va_f, _, _ = _slice_edge_bank_for_subsplit(iva_d, grps_iva, ce_eidx_dev, ce_sc_raw_dev, ce_pw_raw_dev, sd_ce_e, sd_ce_pw)
            at_ei_tr_f, ats_sc_tr_f, pats_tr_f, sd_ats_e, sd_ats_pw = _slice_edge_bank_for_subsplit(itr_d, grps_itr, at_eidx_dev, at_s_sc_raw_dev, at_s_pw_raw_dev)
            at_ei_va_f, ats_sc_va_f, pats_va_f, _, _ = _slice_edge_bank_for_subsplit(iva_d, grps_iva, at_eidx_dev, at_s_sc_raw_dev, at_s_pw_raw_dev, sd_ats_e, sd_ats_pw)
            _, atc_sc_tr_f, patc_tr_f, sd_atc_e, sd_atc_pw = _slice_edge_bank_for_subsplit(itr_d, grps_itr, at_eidx_dev, at_c_sc_raw_dev, at_c_pw_raw_dev)
            _, atc_sc_va_f, patc_va_f, _, _ = _slice_edge_bank_for_subsplit(iva_d, grps_iva, at_eidx_dev, at_c_sc_raw_dev, at_c_pw_raw_dev, sd_atc_e, sd_atc_pw)

            banks_3_itr = [(ce_ei_tr_f, ce_sc_tr_f, pce_tr_f), (at_ei_tr_f, ats_sc_tr_f, pats_tr_f), (at_ei_tr_f, atc_sc_tr_f, patc_tr_f)]
            banks_3_iva = [(ce_ei_va_f, ce_sc_va_f, pce_va_f), (at_ei_va_f, ats_sc_va_f, pats_va_f), (at_ei_va_f, atc_sc_va_f, patc_va_f)]

            Pb_itr, Pb_iva = P_base_dev[itr_d].astype(np.float64), P_base_dev[iva_d].astype(np.float64)
            Z_cl_iva = {cn: Z_cl_dev[cn][iva_d] for cn in DEFAULT_SIBLING_CLADES}

            def _cal_0moe_bank_fold(S_ref_b: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
                Pva_l, prs_l, gam_l = [Pb_iva], list(pairs_base), [gam_base]
                S_r = S_ref_b.copy()
                for kb, (aa, bb) in enumerate(pairs_base):
                    if gam_base[kb] > 0.0:
                        S_r[:, aa] += 0.85 * gam_base[kb] * Pb_itr[:, kb]
                        S_r[:, bb] -= 0.85 * gam_base[kb] * Pb_itr[:, kb]
                for Ptr_s, Pva_s, cand_p, damp in ((Pfr_itr, Pfr_iva, p_h1, 0.55), (Pctx_itr, Pctx_iva, p28_nl, 0.45), (Pgd_itr, Pgd_iva, p28_g, 0.45)):
                    gm = calibrate_pair_gammas_on_oof(Ptr_s, cand_p, S_r, y_dev[itr_d], p_dev[itr_d], l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64)
                    keep = [i for i in np.where(gm > 0.0)[0] if cand_p[int(i)] in hard_clade_pairs]
                    if keep:
                        gm_k = gm[keep] * damp
                        for j_loc, idx_o in enumerate(keep):
                            aa, bb = cand_p[int(idx_o)]
                            S_r[:, aa] += 0.85 * gm_k[j_loc] * Ptr_s[:, int(idx_o)]
                            S_r[:, bb] -= 0.85 * gm_k[j_loc] * Ptr_s[:, int(idx_o)]
                        Pva_l.append(Pva_s[:, keep])
                        prs_l.extend([cand_p[int(i)] for i in keep])
                        gam_l.append(gm_k)
                return np.hstack(Pva_l), prs_l, np.concatenate(gam_l)

            pk_itr_common = {
                "ll": ll_tr_b, "q8k": q8k_tr_b, "gmk": gmk_tr_b, "swa": sw_all_tr_b, "svc": svc_tr_b, "svs": svs_tr_b,
                "Pt25": Pt25_itr, "Pq8": Pq8_itr, "Pgm": Pgm_itr, "Pctx": Pctx_itr, "Pgd": Pgd_itr, "Lr": Lr_tr_b,
                "Z640": Z640_dev[itr_d], "K64": K64_dev[itr_d], "E64": E64_dev[itr_d], "Zxp": Zxp_dev[itr_d],
                "fixed4_edge_index": f4_ei_tr_f, "fixed4_edge_scores": f4_sc_tr_f,
                "Pqda": Pqda_itr, "Poff": Poff_itr, "Pcl": Pcl_itr, "Pbilc": Pbilc_itr, "Pbili": Pbili_itr,
                "ce_edge_index": ce_ei_tr_f, "ce_edge_scores": ce_sc_tr_f, "Pce_pw": pce_tr_f,
                "at_edge_index": at_ei_tr_f, "at_single_scores": ats_sc_tr_f, "at_cross_scores": atc_sc_tr_f,
                "Pat_single_pw": pats_tr_f, "Pat_cross_pw": patc_tr_f,
            }
            pk_iva_common = {
                "ll": ll_va_b, "q8k": q8k_va_b, "gmk": gmk_va_b, "swa": sw_all_va_b, "svc": svc_va_b, "svs": svs_va_b,
                "Pt25": Pt25_iva, "Pq8": Pq8_iva, "Pgm": Pgm_iva, "Pctx": Pctx_iva, "Pgd": Pgd_iva, "Lr": Lr_va_b,
                "Z640": Z640_dev[iva_d], "K64": K64_dev[iva_d], "E64": E64_dev[iva_d], "Zxp": Zxp_dev[iva_d],
                "fixed4_edge_index": f4_ei_va_f, "fixed4_edge_scores": f4_sc_va_f,
                "Pqda": Pqda_iva, "Poff": Poff_iva, "Pcl": Pcl_iva, "Pbilc": Pbilc_iva, "Pbili": Pbili_iva,
                "ce_edge_index": ce_ei_va_f, "ce_edge_scores": ce_sc_va_f, "Pce_pw": pce_va_f,
                "at_edge_index": at_ei_va_f, "at_single_scores": ats_sc_va_f, "at_cross_scores": atc_sc_va_f,
                "Pat_single_pw": pats_va_f, "Pat_cross_pw": patc_va_f,
            }

            # (A) Homogeneous Stage I Hand-Tuned Anchor (`B1` & `B1c`):
            a4_tr = (
                gsh_itr * (0.52 * qh_tr_b + 0.12 * sw_all_tr_b + 0.05 * gvsh_itr * sw_sh_tr_b + 0.11 * q8_tr_b + 0.08 * qf_tr_b + 0.04 * qc_tr_b + 0.08 * ob_tr_b)
                + glg_itr * (0.52 * qh_tr_b + 0.18 * ll_tr_b + 0.08 * sw_lg_tr_b + 0.09 * q8_tr_b + 0.04 * qf_tr_b + 0.05 * qc_tr_b + 0.04 * ob_tr_b)
            )
            a4_tr -= a4_tr.mean(-1, keepdims=True)
            S_i0_tr = gsh_itr * (0.78 * a4_tr + 0.22 * (0.5 * h1_q8_sh_tr + 0.5 * h1_gm_sh_tr)) + glg_itr * (0.86 * a4_tr + 0.14 * (0.5 * h1_q8_lg_tr + 0.5 * h1_gm_lg_tr))
            S_i0_tr -= S_i0_tr.mean(-1, keepdims=True)

            a4_va = (
                gsh_iva * (0.52 * qh_va_b + 0.12 * sw_all_va_b + 0.05 * gvsh_iva * sw_sh_va_b + 0.11 * q8_va_b + 0.08 * qf_va_b + 0.04 * qc_va_b + 0.08 * ob_va_b)
                + glg_iva * (0.52 * qh_va_b + 0.18 * ll_va_b + 0.08 * sw_lg_va_b + 0.09 * q8_va_b + 0.04 * qf_va_b + 0.05 * qc_va_b + 0.04 * ob_va_b)
            )
            a4_va -= a4_va.mean(-1, keepdims=True)
            S_i0_va = gsh_iva * (0.78 * a4_va + 0.22 * (0.5 * h1_q8_sh_va + 0.5 * h1_gm_sh_va)) + glg_iva * (0.86 * a4_va + 0.14 * (0.5 * h1_q8_lg_va + 0.5 * h1_gm_lg_va))
            S_i0_va -= S_i0_va.mean(-1, keepdims=True)

            recs_i0 = precache_stage_j_training_designs(
                {"Sa": S_i0_tr, **pk_itr_common}, spec_models, pair_maps, idx_map, n_tot_params,
                grps_itr, y_dev[itr_d], tl_dev[itr_d], active_channels=CORE_13_CHANNELS,
            )
            exs_i0 = [(b, H, t, w) for _, _, b, H, t, w in recs_i0]
            bk_i0_0m, sc_i0_0m = _pack_hodge_buckets(exs_i0, col_mask=pmask_core11_0m)
            th_i4_0m = np.zeros(n_tot_params, dtype=np.float64)
            th_i4_0m[pmask_core11_0m] = _solve_hodge_theta_on_buckets(bk_i0_0m, sc_i0_0m, pen_l_11_0m, lam=6.0)
            del bk_i0_0m

            bk_i0_all, sc_i0_all = _pack_hodge_buckets(exs_i0, col_mask=pmask_core13)
            th_i4_all = np.zeros(n_tot_params, dtype=np.float64)
            th_i4_all[pmask_core13] = _solve_hodge_theta_on_buckets(bk_i0_all, sc_i0_all, pen_l_13, lam=6.0)
            del bk_i0_all, exs_i0, recs_i0

            Pva_i0_0m, prs_i0_0m, gam_i0_0m = _cal_0moe_bank_fold(S_i0_tr)
            M_i0_0m_p2, Sw_i0_0m_p2 = run_baseline_marginals_and_pass2_potentials(S_i0_va, grps_iva, Pva_i0_0m, prs_i0_0m, gam_i0_0m, Z_cl_iva, tl_dev[iva_d])
            inf_i0_0m = precache_stage_j_inference_bundles(
                M_i0_0m_p2, Sw_i0_0m_p2, {"Sa": S_i0_va, **pk_iva_common}, spec_models, pair_maps, idx_map,
                n_tot_params, grps_iva, tl_dev[iva_d], wlen_dev[iva_d], min_mid_tl=155.0, enable_soft_clade=False,
            )
            M_i4_0m = apply_multiband_softclade_hodge(M_i0_0m_p2, grps_iva, inf_i0_0m, th_i4_0m, None, 0.0, 0.0)
            oof_b["B1_StageI_HandTuned_11Ch_Q4Hodge_0MoE"][iva_d] = decode_mbr(M_i4_0m, S_i0_va, grps_iva, wlen_dev[iva_d], None, b_sv=0.0)
            del inf_i0_0m, M_i0_0m_p2, Sw_i0_0m_p2, M_i4_0m

            M_i0_all_p2, Sw_i0_all_p2 = run_baseline_marginals_and_pass2_potentials(S_i0_va, grps_iva, Pb_iva, pairs_base, gam_base, Z_cl_iva, tl_dev[iva_d])
            inf_i0_all = precache_stage_j_inference_bundles(
                M_i0_all_p2, Sw_i0_all_p2, {"Sa": S_i0_va, **pk_iva_common}, spec_models, pair_maps, idx_map,
                n_tot_params, grps_iva, tl_dev[iva_d], wlen_dev[iva_d], min_mid_tl=155.0, enable_soft_clade=False,
            )
            M_i4_all = apply_multiband_softclade_hodge(M_i0_all_p2, grps_iva, inf_i0_all, th_i4_all, None, 0.0, 0.0)
            oof_b["B1_StageI_HandTuned_13Ch_Q4Hodge_AllHybrid"][iva_d] = decode_mbr(M_i4_all, S_i0_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)

            G_i0_3 = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_i0_tr, grps_itr, y_dev[itr_d]), grps_itr, y_dev[itr_d], p28_ce, banks_3_itr)
            M_i4_q1 = apply_multichannel_short_clade_booster(M_i4_all, grps_iva, tl_dev[iva_d], p28_ce, G_i0_3, banks_3_iva, max_tl_gate=95.0, step_scale=0.45)
            oof_b["B1c_StageI_HandTuned_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid"][iva_d] = decode_mbr(M_i4_q1, S_i0_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)
            del inf_i0_all, M_i0_all_p2, Sw_i0_all_p2, M_i4_all, M_i4_q1

            # (B) Homogeneous Refitted `SwapOpt` (`0-MoE` & `AllHybrid`):
            Zsh_tr_b = np.stack([
                svi_tr_b, ll_tr_b, qh_tr_b,
                (0.45 + 0.25 * gvsh_itr) * soff_sh_tr_b + (0.55 - 0.25 * gvsh_itr) * soff_all_tr_b,
                0.62 * sw_all_tr_b + 0.38 * gvsh_itr * sw_sh_tr_b,
                h1_q8_sh_tr, h1_gm_sh_tr, q8_tr_b, qf_tr_b, qc_tr_b, ob_tr_b, bd_tr_b, xp_tr_b,
            ], axis=0).astype(np.float32)
            Zlg_tr_b = np.stack([
                svi_tr_b, ll_tr_b, qh_tr_b,
                0.60 * soff_lg_tr_b + 0.40 * soff_all_tr_b,
                sw_lg_tr_b,
                h1_q8_lg_tr, h1_gm_lg_tr, q8_tr_b, qf_tr_b, qc_tr_b, ob_tr_b, bd_tr_b, xp_tr_b,
            ], axis=0).astype(np.float32)
            Zsh_va_b = np.stack([
                svi_va_b, ll_va_b, qh_va_b,
                (0.45 + 0.25 * gvsh_iva) * soff_sh_va_b + (0.55 - 0.25 * gvsh_iva) * soff_all_va_b,
                0.62 * sw_all_va_b + 0.38 * gvsh_iva * sw_sh_va_b,
                h1_q8_sh_va, h1_gm_sh_va, q8_va_b, qf_va_b, qc_va_b, ob_va_b, bd_va_b, xp_va_b,
            ], axis=0).astype(np.float32)
            Zlg_va_b = np.stack([
                svi_va_b, ll_va_b, qh_va_b,
                0.60 * soff_lg_va_b + 0.40 * soff_all_va_b,
                sw_lg_va_b,
                h1_q8_lg_va, h1_gm_lg_va, q8_va_b, qf_va_b, qc_va_b, ob_va_b, bd_va_b, xp_va_b,
            ], axis=0).astype(np.float32)

            opt_b_0m = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_pb[1:], is_within_group_only=within_pb[1:], lam_l2=0.22, theta_bound=0.45
            ).fit(
                Zsh_tr_b[1:], Zlg_tr_b[1:], wlen_dev[itr_d], y_dev[itr_d], p_dev[itr_d], classes,
                prior_w_sh=w0_sh_pb_0m, prior_w_lg=w0_lg_pb_0m, reg_weights_override=reg_w_pb[1:],
            )
            S_sw0_tr_b = opt_b_0m.predict_logits(Zsh_tr_b[1:], Zlg_tr_b[1:], wlen_dev[itr_d])
            S_sw0_va_b = opt_b_0m.predict_logits(Zsh_va_b[1:], Zlg_va_b[1:], wlen_dev[iva_d], groups=grps_iva, renormalize_singletons=True)

            Pva_sw0_b, prs_sw0_b, gam_sw0_b = _cal_0moe_bank_fold(S_sw0_tr_b)
            pk_sw0_tr_b = {**pk_itr_common, "Sa": S_sw0_tr_b, "swa": soff_all_tr_b}
            pk_sw0_va_b = {**pk_iva_common, "Sa": S_sw0_va_b, "swa": soff_all_va_b}
            recs_sw0_b = precache_stage_j_training_designs(pk_sw0_tr_b, spec_models, pair_maps, idx_map, n_tot_params, grps_itr, y_dev[itr_d], tl_dev[itr_d])
            th_sw0_11_b, th_sw0_20_b, _ = _fit_core_and_tscreened_q4_hodge(
                recs_sw0_b, [itr_grp_pids[rec[0]] for rec in recs_sw0_b], pmask_core11_0m, pen_l_11_0m, cols_9_all, lam_core=6.0
            )
            del recs_sw0_b

            M_sw0_p2_b, Sw_sw0_p2_b = run_baseline_marginals_and_pass2_potentials(S_sw0_va_b, grps_iva, Pva_sw0_b, prs_sw0_b, gam_sw0_b, Z_cl_iva, tl_dev[iva_d])
            inf_sw0_b = precache_stage_j_inference_bundles(
                M_sw0_p2_b, Sw_sw0_p2_b, pk_sw0_va_b, spec_models, pair_maps, idx_map,
                n_tot_params, grps_iva, tl_dev[iva_d], wlen_dev[iva_d], min_mid_tl=155.0, enable_soft_clade=False,
            )
            M_sw0_base_b = apply_multiband_softclade_hodge(M_sw0_p2_b, grps_iva, inf_sw0_b, th_sw0_11_b, None, 0.0, 0.0)
            M_sw0_scr_b = apply_multiband_softclade_hodge(M_sw0_p2_b, grps_iva, inf_sw0_b, th_sw0_20_b, None, 0.0, 0.0)
            del inf_sw0_b, M_sw0_p2_b, Sw_sw0_p2_b

            G_sw0_3 = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_sw0_tr_b, grps_itr, y_dev[itr_d]), grps_itr, y_dev[itr_d], p28_ce, banks_3_itr)
            M_sw0_q1_b = apply_multichannel_short_clade_booster(M_sw0_base_b, grps_iva, tl_dev[iva_d], p28_ce, G_sw0_3, banks_3_iva, max_tl_gate=95.0, step_scale=0.45)
            M_sw0_u20_b = apply_multichannel_short_clade_booster(M_sw0_scr_b, grps_iva, tl_dev[iva_d], p28_ce, G_sw0_3, banks_3_iva, max_tl_gate=95.0, step_scale=0.45)

            oof_b["B2_SwapOpt_Base_11Ch_Q4Hodge_0MoE"][iva_d] = decode_mbr(M_sw0_base_b, S_sw0_va_b, grps_iva, wlen_dev[iva_d], None, b_sv=0.0)
            oof_b["B3a_SwapOpt_Clean11ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_0MoE"][iva_d] = decode_mbr(M_sw0_q1_b, S_sw0_va_b, grps_iva, wlen_dev[iva_d], None, b_sv=0.0)
            oof_b["B3b_SwapOpt_Unified20Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_0MoE"][iva_d] = decode_mbr(M_sw0_u20_b, S_sw0_va_b, grps_iva, wlen_dev[iva_d], None, b_sv=0.0)
            del M_sw0_base_b, M_sw0_scr_b, M_sw0_q1_b, M_sw0_u20_b

            opt_b_all = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_pb, is_within_group_only=within_pb, lam_l2=0.22, theta_bound=0.45
            ).fit(
                Zsh_tr_b, Zlg_tr_b, wlen_dev[itr_d], y_dev[itr_d], p_dev[itr_d], classes,
                prior_w_sh=w0_sh_pb, prior_w_lg=w0_lg_pb, reg_weights_override=reg_w_pb,
            )
            S_swa_tr_b = opt_b_all.predict_logits(Zsh_tr_b, Zlg_tr_b, wlen_dev[itr_d])
            S_swa_va_b = opt_b_all.predict_logits(Zsh_va_b, Zlg_va_b, wlen_dev[iva_d], groups=grps_iva, renormalize_singletons=True)
            del Zsh_tr_b, Zlg_tr_b, Zsh_va_b, Zlg_va_b

            pk_swa_tr_b = {**pk_itr_common, "Sa": S_swa_tr_b, "swa": soff_all_tr_b}
            pk_swa_va_b = {**pk_iva_common, "Sa": S_swa_va_b, "swa": soff_all_va_b}
            recs_swa_b = precache_stage_j_training_designs(pk_swa_tr_b, spec_models, pair_maps, idx_map, n_tot_params, grps_itr, y_dev[itr_d], tl_dev[itr_d])
            th_swa_13_b, th_swa_22_b, _ = _fit_core_and_tscreened_q4_hodge(
                recs_swa_b, [itr_grp_pids[rec[0]] for rec in recs_swa_b], pmask_core13, pen_l_13, cols_9_all, lam_core=6.0
            )
            del recs_swa_b

            M_swa_p2_b, Sw_swa_p2_b = run_baseline_marginals_and_pass2_potentials(S_swa_va_b, grps_iva, Pb_iva, pairs_base, gam_base, Z_cl_iva, tl_dev[iva_d])
            inf_swa_b = precache_stage_j_inference_bundles(
                M_swa_p2_b, Sw_swa_p2_b, pk_swa_va_b, spec_models, pair_maps, idx_map,
                n_tot_params, grps_iva, tl_dev[iva_d], wlen_dev[iva_d], min_mid_tl=155.0, enable_soft_clade=False,
            )
            M_swa_base_b = apply_multiband_softclade_hodge(M_swa_p2_b, grps_iva, inf_swa_b, th_swa_13_b, None, 0.0, 0.0)
            M_swa_scr_b = apply_multiband_softclade_hodge(M_swa_p2_b, grps_iva, inf_swa_b, th_swa_22_b, None, 0.0, 0.0)
            del inf_swa_b, M_swa_p2_b, Sw_swa_p2_b

            G_swa_3 = fit_multichannel_short_clade_gammas(build_fast_clade_reference_marginals(S_swa_tr_b, grps_itr, y_dev[itr_d]), grps_itr, y_dev[itr_d], p28_ce, banks_3_itr)
            M_swa_q1_b = apply_multichannel_short_clade_booster(M_swa_base_b, grps_iva, tl_dev[iva_d], p28_ce, G_swa_3, banks_3_iva, max_tl_gate=95.0, step_scale=0.45)
            M_swa_u22_b = apply_multichannel_short_clade_booster(M_swa_scr_b, grps_iva, tl_dev[iva_d], p28_ce, G_swa_3, banks_3_iva, max_tl_gate=95.0, step_scale=0.45)

            oof_b["B2_SwapOpt_Base_13Ch_Q4Hodge_AllHybrid"][iva_d] = decode_mbr(M_swa_base_b, S_swa_va_b, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)
            oof_b["B3a_SwapOpt_Clean13ChQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid"][iva_d] = decode_mbr(M_swa_q1_b, S_swa_va_b, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)
            oof_b["B3b_SwapOpt_Unified22Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid"][iva_d] = decode_mbr(M_swa_u22_b, S_swa_va_b, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)
            del M_swa_base_b, M_swa_scr_b, M_swa_q1_b, M_swa_u22_b, pk_itr_common, pk_iva_common, banks_3_itr, banks_3_iva

        ref_b1_all = oof_b["B1_StageI_HandTuned_13Ch_Q4Hodge_AllHybrid"]
        for m_nm in rot2_models:
            rot2_per_seed[m_nm].append(quartile_cycle_and_twin_audit(oof_b[m_nm], ref_b1_all, y_dev, p_dev, wlen_dev, classes))
        cur_ws_s, pk_ws_s = get_memory_mb()
        print(
            f"  [Protocol 2 Seed {seed_b:2d}/10 ({time.time()-ts_b:4.1f}s, WS={cur_ws_s:.1f}MB/Peak={pk_ws_s:.1f}MB)] "
            f"I4_0MoE={rot2_per_seed['B1_StageI_HandTuned_11Ch_Q4Hodge_0MoE'][-1]['overall_ba_pct']:5.2f}% | "
            f"Swap_0MoE={rot2_per_seed['B2_SwapOpt_Base_11Ch_Q4Hodge_0MoE'][-1]['overall_ba_pct']:5.2f}% -> "
            f"Unif_0MoE={rot2_per_seed['B3b_SwapOpt_Unified20Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_0MoE'][-1]['overall_ba_pct']:5.2f}% | "
            f"I4_All={rot2_per_seed['B1_StageI_HandTuned_13Ch_Q4Hodge_AllHybrid'][-1]['overall_ba_pct']:5.2f}% | "
            f"Swap_All={rot2_per_seed['B2_SwapOpt_Base_13Ch_Q4Hodge_AllHybrid'][-1]['overall_ba_pct']:5.2f}% -> "
            f"Unif_All={rot2_per_seed['B3b_SwapOpt_Unified22Ch_TScreenedQ4_Plus_ShortQ1_CE_And_VFreeQKT_AllHybrid'][-1]['overall_ba_pct']:5.2f}%",
            flush=True,
        )
        del oof_b
        gc.collect()

    release_hodge_scratch_buffer()
    ref_b1_mean_corr = int(round(float(np.mean([r["correct"] for r in rot2_per_seed["B1_StageI_HandTuned_13Ch_Q4Hodge_AllHybrid"]]))))
    rot2_summary = {m_nm: summarize_rotated_runs(rot2_per_seed[m_nm], ref_b1_mean_corr) for m_nm in rot2_models}
    rot2_elapsed = round(time.time() - t_rot2, 2)
    _log_mem("09_final_complete")

    final_cur_mb, final_peak_mb = get_memory_mb()
    total_elapsed = round(time.time() - t0, 2)

    print(
        f"\n=== [Stage J Unified 4-Lead Synthesis Complete (ARI={ari_va:.4f}, zero_diff={zero_max_diff:.1e}, "
        f"m=1 perturbs={m1_perturbs}/38, PeakWS={final_peak_mb:.1f} MB < 480 MB, {total_elapsed:.1f}s)] ===",
        flush=True,
    )
    print("  --- Family 1 (Stage I Hand-Tuned Anchor) `va25` Track A (`Strict tr55-Only RMS + Zero-va25-Fit`) ---", flush=True)
    for k_r, v_r in track_a_results.items():
        print(
            f"    {k_r:<62s} | BA={v_r['overall_ba_pct']:5.2f}% ({v_r['correct']}/684, net={v_r['net_gain_vs_ref']:+d}) | "
            f"Q1..Q4={v_r['quartiles_pct']} | TwinTriErr={v_r['fable_glm_triangle_errors']}",
            flush=True,
        )
    print("  --- Family 1 (Stage I Hand-Tuned Anchor) `va25` Track B (`True Nested 5x4-Fold OOF`) ---", flush=True)
    for k_r, v_r in track_b_results.items():
        print(
            f"    {k_r:<62s} | BA={v_r['overall_ba_pct']:5.2f}% ({v_r['correct']}/684, net={v_r['net_gain_vs_ref']:+d}) | "
            f"Q1..Q4={v_r['quartiles_pct']} | TwinTriErr={v_r['fable_glm_triangle_errors']}",
            flush=True,
        )
    print("  --- Family 2 (Lead #3 SwapOpt 0-MoE & AllHybrid Unified) `va25` Track A & Nested Track B ---", flush=True)
    for lbl_t, d_t in (("TrackA", swap_va25_track_a), ("TrackB", swap_va25_track_b)):
        for k_r, v_r in d_t.items():
            print(
                f"    [{lbl_t}] {k_r:<62s} | BA={v_r['overall_ba_pct']:5.2f}% ({v_r['correct']}/684, net={v_r['net_gain_vs_ref']:+d}) | "
                f"Q1..Q4={v_r['quartiles_pct']} | TwinTriErr={v_r['fable_glm_triangle_errors']}",
                flush=True,
            )
    print(f"  --- Protocol 1: Fixed-Anchor `119`-Prompt (`N=2,141`, `0` `te20`) `10x5`-Fold Rotated CV ({rot1_elapsed}s) ---", flush=True)
    for k_r, v_r in rot1_summary.items():
        print(
            f"    {k_r:<62s} | Mean BA={v_r['mean_ba_pct']:5.2f}% ± {v_r['sd_ba_pct']:.3f}% "
            f"({v_r['mean_correct_of_2141']:6.1f}/2141, net={v_r['mean_net_gain_vs_ref']:+.1f}) | "
            f"Q1..Q4={v_r['mean_quartiles_pct']} | TwinTriErr={v_r['mean_fable_glm_triangle_errors']}",
            flush=True,
        )
    print(f"  --- Protocol 2: Homogeneous Refitted SwapOpt + Unified 22-Ch `119`-Prompt (`N=2,141`, `0` `te20`) `10x5`-Fold CV ({rot2_elapsed}s) ---", flush=True)
    for k_r, v_r in rot2_summary.items():
        print(
            f"    {k_r:<74s} | Mean BA={v_r['mean_ba_pct']:5.2f}% ± {v_r['sd_ba_pct']:.3f}% "
            f"({v_r['mean_correct_of_2141']:6.1f}/2141, net={v_r['mean_net_gain_vs_ref']:+.1f}) | "
            f"Q1..Q4={v_r['mean_quartiles_pct']} | TwinTriErr={v_r['mean_fable_glm_triangle_errors']}",
            flush=True,
        )

    unified_summary: Dict[str, Any] = {
        "stage": "Stage_J_Unified_4Lead_Synthesis",
        "leads_integrated": {
            "lead_1a_quadratic_hodge_crf": "Open-Pool (255,025 rows, 0 train.csv labels) 640x640 Cross-View QDA, Off-Diagonal 640x640 Cholesky, 4-Clade Intra-Clade 640x640 Cholesky, 255k Bilinear Prompt-Context x Voice (channels 13..17), Two-Band Q1-Protected Hodge, SoftClade Laplace Marginalizer",
            "lead_2_cross_encoder_twins": "results/vox_v2_final/stage_j_cross_encoder_twins_edges.npz (ModernBERT-base + RoBERTa-base Same-Prompt Cross-Passage Twin-Attention, 270,528 Open Pool rows with 40% Q1 crops, 0 train.csv in SGD; channels 18..19 + Short-Q1 expert 0)",
            "lead_3_swap_calibrated_anchor": "ntl_ext.stage_j_swap_calibrated_anchor (FrozenTr55ScaleNormalizer + TwoRegimeSwapCalibratedOptimizer for 0-MoE and AllHybrid; zero SetVoice unary double-counting)",
            "lead_4_multilayer_vfree_qkt_attention_topology": "results/vox_v2_final/stage_j_multilayer_attention_topology_edges.npz (Operator A Qwen3-4B-Base 3-Band L1..6/10..16/20..28 V-Free QK^T Single-Passage Routing Topology + Operator B ModernBERT-base + roberta-base V-Free QK^T Cross-Passage Alignment Coverage Asymmetry; channels 20..21 + Short-Q1 experts 1..2)",
        },
        "verifier_117_undiluted_q4_architecture_enforced": True,
        "te20_touched": False,
        "tr55_only_rms_normalization": True,
        "zero_pytorch_dll_import": True,
        "memory_audit": {
            "final_working_set_mb": final_cur_mb,
            "peak_working_set_mb": final_peak_mb,
            "under_480mb_cap": bool(final_peak_mb < 480.0),
            "checkpoints": mem_checkpoints,
        },
        "invariants_and_safety_checks": {
            "synthetic_22ch_and_3expert_q1_invariants": inv_stats,
            "real_downloaded_edge_adapters_skew_sym_max_err": adapter_edge_check_max_err,
            "va25_zero_weight_max_marginal_diff": zero_max_diff,
            "va25_m1_singleton_perturbations_of_38": m1_perturbs,
            "tr55_blind_partition_ari": round(ari_tr, 4),
            "va25_blind_partition_ari": round(ari_va, 4),
        },
        "channel_names_22": list(STAGE_J_CHANNEL_NAMES),
        "va25_clade_band_counts": {
            "mid_95_to_155_locked": n_va_mid,
            "long_ge_155_locked": n_va_long,
            "soft_rescued_boundary_clades": n_va_soft,
        },
        "va25_family1_stage_i_anchor_22ch_ablation": {
            "track_a_strict_tr55_rms_zero_va25_fit": track_a_results,
            "track_b_true_nested_5x4fold_va25_oof": track_b_results,
        },
        "va25_family2_swapopt_0moe_and_allhybrid_unified": {
            "track_a_strict_tr55_rms_zero_va25_fit": swap_va25_track_a,
            "track_b_true_nested_5x4fold_va25_oof": swap_va25_track_b,
        },
        "rotated_119prompt_tr55_u_va25_10seed_5fold_cv_zero_te20": {
            "n_prompts": 119,
            "n_passages": 2141,
            "n_seeds": 10,
            "n_folds_per_seed": 5,
            "te20_touched": False,
            "protocol_1_fixed_anchor_22ch_and_short_q1_ablation": {
                "elapsed_sec": rot1_elapsed,
                "models": rot1_summary,
            },
            "protocol_2_homogeneous_refitted_swapopt_0moe_and_allhybrid_unified": {
                "elapsed_sec": rot2_elapsed,
                "blind_val_fold_ari_mean": round(float(np.mean(rot2_blind_aris)), 5),
                "blind_val_fold_ari_min": round(float(np.min(rot2_blind_aris)), 5),
                "models": rot2_summary,
            },
        },
        "elapsed_sec": total_elapsed,
    }

    out_unified = os.path.join(res_dir, "stage_j_unified_synthesis_summary.json")
    with open(out_unified, "w", encoding="utf-8") as fj:
        json.dump(unified_summary, fj, indent=2)
    print(f"[Saved Unified Summary] {out_unified}", flush=True)

    out_compat = os.path.join(res_dir, "stage_j_quadratic_hodge_va25_summary.json")
    with open(out_compat, "w", encoding="utf-8") as fj:
        json.dump(unified_summary, fj, indent=2)
    print(f"[Saved Updated Stage J Hodge Summary] {out_compat}", flush=True)


if __name__ == "__main__":
    main()
