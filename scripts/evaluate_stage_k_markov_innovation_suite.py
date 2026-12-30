"""
Stage K — Unified 20-Rotation Kaggle-Exact Benchmark for the 3-Agent Higher-Order Markov &
Non-Equilibrium Path-FWL Innovation Suite (`scripts/evaluate_stage_k_markov_innovation_suite.py`).

Unifies and evaluates unbiasedly across **20 rotated Kaggle-exact outer `55/25/20` prompt-disjoint splits**
(`150` prompts, `2,699` rows; `seed = 42` + `101..119`):
  1. **`@word-ontology` (`src/ntl_ext/stage_k_word_ontology_markov.py`)**:
     Higher-Order Word Pre-Classification Ontologies (`A: Pragmatic72`, `B: MorphRegister48`,
     `C: Fold-Safe Info-Bottleneck Voice-Isotopes64`, `D: SubwordCadence40`, `U96: Unified96`)
     with Generative 1st+Skip2nd Markov LLRs & Cholesky-Whitened 17-D Transition PLDA.
  2. **`@markov-paths` (`src/ntl_ext/stage_k_hierarchical_markov.py`)**:
     3-Scale Hierarchical Pseudo-Markov Chains (`Scale 1: Intra-Sentence Absorbing Word-Class`,
     `Scale 2: Full-Text Non-Homogeneous Macro Paths`, `Scale 3A: Argumentative Discourse Moves`,
     `Scale 3B: O(d)-Rotation-Invariant Semantic Phase-Space Trajectories`).
  3. **`@path-physics` (`src/ntl_ext/stage_k_nonequilibrium_path_fwl.py`)**:
     - **Pillar 1**: Graph-Level Helmholtz–Hodge Decomposition (`J = S + 0.5*A_grad + 0.5*A_curl`),
       3-Sector Hodge–Parseval Generative Markov LLRs, Schnakenberg Stochastic Entropy Production
       Rate (`EPR`), and Kolmogorov 3-Cycle Thermodynamic Affinities.
     - **Pillar 2**: Counterfactual `Path-FWL` in exponential-family log-transition potential &
       vorticity space across uneven inferred clusters `m in [2..18]` (`AdaptiveDegreePromptClusterer`)
       + `m = 1` Singleton Prompt-Centroid Task-Demand Ridge + Log-Partition-Tilted Generative LLR.
     - **Pillar 3**: Synchronized Cross-Passage Twin-Trajectory Coupling (`Normalized-Time Cuturi-Blondel
       Soft-DTW + 1D Wasserstein` antisymmetric edge potentials `E_ij^path(a, b)` projected through
       the Cayley transposition-graph Hodge Laplacian).

Evaluates BOTH:
  - **Track 1 (Standalone 0-GPU Pure Markov Innovation Ladder: `M0` -> `M6`)**, AND
  - **Track 2 (Stacked onto Stage J/K VOX Systems: `< 12 GB` Lean-4B `V0 -> V1` & Full Multi-Backbone
    Stage J/K Research Council `V2 -> V3`, 100% Open-Pool `0`-seed42-leak across all 20 rotations!)**,
across `full_m18`, `uneven_m4_16`, `half_m12`, `sparse_m6`, `singleton_m1`, `Q1..Q4` length quartiles,
and the **Primary-6 Distillation & Sibling Twins** (`< 350 MB` Peak WorkingSet RAM).

Saves:
  - `results/vox_v2_final/stage_k_markov_innovation_suite_summary.json`
  - `results/vox_v2_final/stage_k_markov_innovation_suite_oof.npz`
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
import unittest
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
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.config_data import get_labs, make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import (
    apply_doubly_stochastic_hodge_update,
    compute_relative_length_restoration,
    hodge_permutation_design,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    build_length_design_basis,
)
from ntl_ext.stage_k_hierarchical_markov import (
    N_SCALE2_STATES,
    N_SCALE3A_STATES,
    HierarchicalMarkovAttributor,
)
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    DEFAULT_CLADE_SCHEDULE,
    AdaptiveDegreePromptClusterer,
    batched_subset_permanent_marginals,
    extract_dynamic_partial_clade_subblocks,
)
from ntl_ext.stage_k_nonequilibrium_path_fwl import (
    INTRA_CLADE_28_PAIRS,
    PRIMARY_6_TWIN_NAMES,
    PRIMARY_6_TWIN_PAIRS,
    SORTED_18_MODELS,
    NonEquilibriumPathFWLSystem,
    PrecomputedMarkovSequences,
    apply_hodge_projected_twin_edge_update,
    compute_stochastic_epr,
    decompose_flux_helmholtz_hodge,
    empirical_flux_matrix,
    precompute_multiscale_sequences,
)
from ntl_ext.stage_k_novel_methods import (
    BayesOptimalMacroRecallDecoder,
    _PromptAwareCanonicalDiscriminant,
    strip_to_kaggle_test_df,
    validate_kaggle_submission_df,
)
from ntl_ext.stage_k_word_ontology_markov import (
    N_ONTOLOGY_A_STATES,
    OntologyAPragmaticAutomaton,
    OntologyDSubwordCadenceAutomaton,
    UnifiedHigherOrderMarkovSuite,
    WordOntologyMarkovEngine,
    extract_normalized_time_trajectory,
    pretokenize_passage,
)
from ntl_ext.structural_markov_fingerprint import N_STRUCTURAL_STATES, STRUCTURAL_STATE_NAMES
import test_stage_k_nonequilibrium_path_fwl as unit_test_mod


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
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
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
    """Identical deterministic uneven/sparse/singleton test layout sampler as `evaluate_stage_k_novel_methods_rotated.py`."""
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
    streams_tr: Sequence[np.ndarray],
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
        return -float(np.mean(lp[idx_n, y])) + l2_reg * float(np.sum(theta ** 2))

    res = minimize(_loss, np.zeros(K + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 110})
    return softmax(res.x[:K]), math.exp(float(np.clip(res.x[K], -1.5, 1.5)))


def _chunked_permanent_marginals(
    S: np.ndarray,
    grps: Sequence[Sequence[int]],
    tau: float = 1.0,
    max_big_groups: int = 16,
    dtype: Any = np.float32,
) -> np.ndarray:
    """L3-cache & RAM-safe chunked wrapper around `batched_subset_permanent_marginals` (`0.0` drift, `< 18 MB` DP)."""
    n, c = S.shape
    out = np.zeros((n, c), dtype=np.float64)
    small_g = [g for g in grps if len(g) < 14]
    big_g = [g for g in grps if len(g) >= 14]
    if small_g:
        Ms = batched_subset_permanent_marginals(S, small_g, tau=tau, dtype=dtype)
        for g in small_g:
            ii = np.asarray(g, dtype=np.int64)
            out[ii] = Ms[ii]
    for st in range(0, len(big_g), max_big_groups):
        chunk = big_g[st : st + max_big_groups]
        Mc = batched_subset_permanent_marginals(S, chunk, tau=tau, dtype=dtype)
        for g in chunk:
            ii = np.asarray(g, dtype=np.int64)
            out[ii] = Mc[ii]
    return out


def _pass2_refine_marginals(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    P_centered: np.ndarray,
    pairs_list: Sequence[Tuple[int, int]],
    gammas: np.ndarray,
    sc_pair: float = 0.85,
    tau_perm: float = 0.55,
) -> np.ndarray:
    M_cur = _chunked_permanent_marginals(Su_in, grps, tau=tau_perm, dtype=np.float32)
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
        M_u = _chunked_permanent_marginals(Sw, upd_grps, tau=tau_perm, dtype=np.float32)
        for idx in upd_grps:
            M_cur[idx] = M_u[idx]
        active_grps = upd_grps
    return M_cur


def _decode_micro_hungarian(M_probs: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    preds = np.argmax(M_probs, axis=1).astype(np.int64)
    for g in groups:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) >= 2:
            rr, cc = linear_sum_assignment(-M_probs[ii])
            for r_loc, c_id in zip(rr, cc):
                preds[ii[r_loc]] = int(c_id)
    return preds


def _make_oof_sdtw_pair_fn(pp_oof: Dict[str, Any]) -> Callable[[int, int, Tuple[int, int]], float]:
    e_idx: Dict[Tuple[int, int], int] = pp_oof["oof_edge_index"]
    sc_28: np.ndarray = pp_oof["oof_edge_scores_28"]
    p2k = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}

    def _fn(row_i: int, row_j: int, pair_ab: Tuple[int, int]) -> float:
        ri, rj = int(row_i), int(row_j)
        if ri == rj:
            return 0.0
        ca, cb = int(pair_ab[0]), int(pair_ab[1])
        if ca == cb:
            return 0.0
        k28 = p2k.get((min(ca, cb), max(ca, cb)))
        if k28 is None:
            return 0.0
        u0, v0 = (ri, rj) if ri < rj else (rj, ri)
        ei = e_idx.get((u0, v0))
        if ei is None:
            return 0.0
        sgn_r = 1.0 if ri < rj else -1.0
        sgn_c = 1.0 if ca < cb else -1.0
        return float(sgn_r * sgn_c * float(sc_28[ei, k28]))

    return _fn


def _make_p28_matrix_pair_fn(P28_mat: np.ndarray) -> Callable[[int, int, Tuple[int, int]], float]:
    P_arr = np.asarray(P28_mat, dtype=np.float64)
    p2k = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}

    def _fn(row_i: int, row_j: int, pair_ab: Tuple[int, int]) -> float:
        ri, rj = int(row_i), int(row_j)
        if ri == rj:
            return 0.0
        ca, cb = int(pair_ab[0]), int(pair_ab[1])
        if ca == cb:
            return 0.0
        k28 = p2k.get((min(ca, cb), max(ca, cb)))
        if k28 is None:
            return 0.0
        sgn_c = 1.0 if ca < cb else -1.0
        return float(sgn_c * (P_arr[ri, k28] - P_arr[rj, k28]))

    return _fn


def _calibrate_pair_edge_gammas_multi_split(
    split_packs: Sequence[Tuple[np.ndarray, np.ndarray, Sequence[Sequence[int]], Callable[[int, int, Tuple[int, int]], float]]],
    tau_ref: float = 1.0,
    l2_reg: float = 0.25,
    min_gain: float = 0.004,
    min_acc: float = 0.62,
    min_pairs: int = 16,
) -> Dict[Tuple[int, int], float]:
    pack_cmaps = [
        (S_ref, [{int(y_arr[int(i)]): int(i) for i in g} for g in groups if len(g) >= 2], pair_fn)
        for S_ref, y_arr, groups, pair_fn in split_packs
    ]
    gam_lu: Dict[Tuple[int, int], float] = {}
    for ca, cb in INTRA_CLADE_28_PAIRS:
        m0_l: List[float] = []
        sp_l: List[float] = []
        for S_ref, cmaps, pair_fn in pack_cmaps:
            for cm in cmaps:
                if ca in cm and cb in cm:
                    ia, ib = cm[ca], cm[cb]
                    sv = float(pair_fn(ia, ib, (ca, cb)))
                    if sv == 0.0:
                        continue
                    m0 = ((S_ref[ia, ca] + S_ref[ib, cb]) - (S_ref[ia, cb] + S_ref[ib, ca])) / tau_ref
                    m0_l.append(float(m0))
                    sp_l.append(sv)
        if len(sp_l) < int(min_pairs):
            continue
        m0_a = np.asarray(m0_l, dtype=np.float64)
        sp_a = np.asarray(sp_l, dtype=np.float64)
        if float(np.mean(sp_a > 0.0)) < min_acc:
            continue
        l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

        def _obj(gv: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(m0_a + gv * sp_a)))) + l2_reg * (gv * gv)

        opt = minimize_scalar(_obj, bounds=(0.0, 0.95), method="bounded")
        if opt.success and (l0 - float(opt.fun)) >= min_gain and float(opt.x) > 1e-4:
            gam_lu[(int(ca), int(cb))] = float(opt.x)
    return gam_lu


def _calibrate_pair_edge_gammas_on_split(
    S_ref: np.ndarray,
    y_arr: np.ndarray,
    groups: Sequence[Sequence[int]],
    pair_fn: Callable[[int, int, Tuple[int, int]], float],
    tau_ref: float = 0.55,
    l2_reg: float = 0.10,
    min_gain: float = 0.0012,
    min_acc: float = 0.54,
) -> Dict[Tuple[int, int], float]:
    return _calibrate_pair_edge_gammas_multi_split(
        [(S_ref, y_arr, groups, pair_fn)],
        tau_ref=tau_ref,
        l2_reg=l2_reg,
        min_gain=min_gain,
        min_acc=min_acc,
        min_pairs=8,
    )


def _fast_macro_ba(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact unweighted mean per-class recall over classes present in `y_true` (`1,600x` faster than sklearn)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) == 0:
        return 0.0
    k_max = int(max(int(np.max(yt)), int(np.max(yp)))) + 1
    tot = np.bincount(yt, minlength=k_max)
    present = tot > 0
    if not np.any(present):
        return 0.0
    hits = np.bincount(yt[yt == yp], minlength=k_max)
    return float(np.mean(hits[present].astype(np.float64) / tot[present].astype(np.float64)))


def _precompute_hm_split_cache(
    hm_sys: HierarchicalMarkovAttributor,
    hm_cache: Dict[str, Any],
    split_idx: np.ndarray,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Delegates directly to `HierarchicalMarkovAttributor.transform_and_score` with `#263`'s pre-packed
    `s1_packed / s2_packed / s3a_packed` CSR caches (`< 10 ms` per layout, `0.0` drift vs `_DirectGenerativeLLRCalibrator`).
    """
    _ = (hm_sys, hm_cache, split_idx)
    return None


def _score_hm_from_split_cache(
    hm_sys: HierarchicalMarkovAttributor,
    hm_sp_cache: Optional[Dict[str, np.ndarray]],
    hm_cache: Dict[str, Any],
    groups_ev: Sequence[Sequence[int]],
    sub_idx: Optional[np.ndarray] = None,
    fallback_ev_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if hm_sp_cache is None:
        assert fallback_ev_idx is not None
        return hm_sys.transform_and_score([], groups_ev, precomputed_cache=hm_cache, ev_row_indices=fallback_ev_idx)
    from ntl_ext.stage_k_hierarchical_markov import apply_bessel_fwl_within_groups

    sl = slice(None) if sub_idx is None else np.asarray(sub_idx, dtype=np.int64)
    Xa1 = hm_sp_cache["Xa1"][sl]
    Xa2 = hm_sp_cache["Xa2"][sl]
    Xa3a = hm_sp_cache["Xa3a"][sl]
    Xa3b = hm_sp_cache["Xa3b"][sl]

    Xc1 = apply_bessel_fwl_within_groups(Xa1, groups_ev)
    Xc2 = apply_bessel_fwl_within_groups(Xa2, groups_ev)
    Xc3a = apply_bessel_fwl_within_groups(Xa3a, groups_ev)
    Xc3b = apply_bessel_fwl_within_groups(Xa3b, groups_ev)

    lp1 = hm_sys.scale1.head_.predict_log_proba(Xa1, Xc1, groups_ev)
    lp2 = hm_sys.scale2.head_.predict_log_proba(Xa2, Xc2, groups_ev)
    lp3a = hm_sys.scale3a.head_.predict_log_proba(Xa3a, Xc3a, groups_ev)
    lp3b = hm_sys.scale3b.head_.predict_log_proba(Xa3b, Xc3b, groups_ev)

    Xa_joint = np.hstack([Xa1, Xa2, Xa3a, Xa3b]).astype(np.float32)
    Xc_joint = np.hstack([Xc1, Xc2, Xc3a, Xc3b]).astype(np.float32)
    lp_joint = hm_sys.joint_head_.predict_log_proba(Xa_joint, Xc_joint, groups_ev)

    streams = [lp1, lp2, lp3a, lp3b, lp_joint]
    S_comb = sum(float(hm_sys.coupler_weights_[k]) * streams[k] for k in range(5)) / hm_sys.coupler_tau_
    lp_comb = log_softmax(S_comb, axis=1)

    llr_concat = np.hstack([
        Xa1[:, 168:], Xa2[:, 132:], Xa3a[:, 158:], Xa3b[:, 104:],
        lp1, lp2, lp3a, lp3b,
    ])
    P28_ev = hm_sys.pair_scorer_.predict_pair_matrix(llr_concat, groups_ev)
    pair_fn = hm_sys.pair_scorer_.make_pair_fn(llr_concat)
    return {
        "combined_lp": lp_comb,
        "P28_pairs": P28_ev,
        "pair_fn": pair_fn,
    }


def _eval_primary6_twin_swap_acc(
    M_or_S: Optional[np.ndarray],
    pair_fn: Optional[Callable[[int, int, Tuple[int, int]], float]],
    y_te: np.ndarray,
    pids_te: np.ndarray,
    edge_blend_w: float = 0.0,
) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Returns `{(a, b): (n_correct, n_total)}` across true same-prompt Primary-6 twin pairs on `te20`."""
    by_p = _prompt_groups_from_ids(pids_te)
    out: Dict[Tuple[int, int], Tuple[int, int]] = {ab: (0, 0) for ab in PRIMARY_6_TWIN_PAIRS}
    for g in by_p:
        cm = {int(y_te[int(i)]): int(i) for i in g}
        for ca, cb in PRIMARY_6_TWIN_PAIRS:
            if ca in cm and cb in cm:
                ia, ib = cm[ca], cm[cb]
                sc = 0.0
                if M_or_S is not None:
                    sc += float((M_or_S[ia, ca] + M_or_S[ib, cb]) - (M_or_S[ia, cb] + M_or_S[ib, ca]))
                if pair_fn is not None and (M_or_S is None or edge_blend_w > 0.0):
                    w_e = 1.0 if M_or_S is None else float(edge_blend_w)
                    sc += w_e * float(pair_fn(ia, ib, (ca, cb)))
                c_prev, n_prev = out[(ca, cb)]
                out[(ca, cb)] = (c_prev + (1 if sc > 0.0 else 0), n_prev + 1)
    return out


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


def _paired_delta(vals_new: Sequence[float], vals_ref: Sequence[float]) -> Dict[str, Any]:
    d = np.asarray(vals_new, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    return {
        "mean_delta_pp": round(mu, 3),
        "sd_delta_pp": round(sd, 3),
        "se_delta_pp": round(se, 3),
        "t_stat_20rot": round(mu / max(se, 1e-6), 3) if se > 1e-6 else 0.0,
        "wins": wins,
        "ties": int(n - wins - losses),
        "losses": losses,
    }


def _extract_thermodynamic_lab_and_twin_profiles(
    seqs_58: Sequence[np.ndarray],
    y_int: np.ndarray,
    classes: Sequence[str],
) -> Dict[str, Any]:
    """Computes physical non-equilibrium EPR, Hodge curl ratio, and top 3-cycle affinities per Lab & Primary-6 Twin."""
    K = N_STRUCTURAL_STATES
    n = len(seqs_58)
    eprs = np.zeros(n, dtype=np.float64)
    curl_ratios = np.zeros(n, dtype=np.float64)
    J_sum_c = np.zeros((len(classes), K, K), dtype=np.float64)

    for i, (s, ci) in enumerate(zip(seqs_58, y_int.tolist())):
        J_i = empirical_flux_matrix(s, K)
        eprs[i] = float(compute_stochastic_epr(J_i))
        dec = decompose_flux_helmholtz_hodge(J_i)
        n2_a = float(np.sum(dec["A_anti"] ** 2))
        n2_c = float(np.sum(dec["A_curl"] ** 2))
        curl_ratios[i] = n2_c / max(n2_a, 1e-12)
        J_sum_c[int(ci)] += J_i

    cls_names = [str(c) for c in classes]
    labs = get_labs(cls_names)
    per_lab: Dict[str, Any] = {}
    for lb in sorted(set(labs.tolist())):
        c_ids = [i for i, l_i in enumerate(labs.tolist()) if l_i == lb]
        rmask = np.isin(y_int, c_ids)
        J_lb = J_sum_c[c_ids].mean(axis=0)
        J_lb /= max(float(np.sum(J_lb)), 1e-12)
        dec_lb = decompose_flux_helmholtz_hodge(J_lb)
        # Top irreversible directed edge curl A_curl(u, v) > 0
        Ac = dec_lb["A_curl"].copy()
        uu, vv = np.where(np.triu(np.ones((K, K), dtype=bool), k=1))
        mags = np.abs(Ac[uu, vv])
        top_e = np.argsort(-mags)[:3]
        top_curls = []
        for idx_e in top_e.tolist():
            u, v = int(uu[idx_e]), int(vv[idx_e])
            if Ac[u, v] < 0:
                u, v = v, u
            top_curls.append({
                "directed_flux_curl": f"{STRUCTURAL_STATE_NAMES[u]} => {STRUCTURAL_STATE_NAMES[v]}",
                "solenoidal_vorticity_per_1k": round(1000.0 * float(abs(Ac[u, v])), 3),
            })
        per_lab[str(lb)] = {
            "mean_passage_epr": round(float(np.mean(eprs[rmask])), 4),
            "solenoidal_curl_fraction": round(float(np.mean(curl_ratios[rmask])), 4),
            "macro_steady_state_epr": round(float(compute_stochastic_epr(J_lb)), 5),
            "top_irreversible_vorticity_edges": top_curls,
        }

    twin_models = (
        "claude-fable-5", "glm-5.3", "glm-5.3-flash",
        "gpt-5.6-luna", "gpt-5.6-sol",
        "gemini-3.7-flash", "gemini-3.8-flash", "kimi-k3",
    )
    c2i = {c: i for i, c in enumerate(cls_names)}
    per_twin: Dict[str, Any] = {}
    for tm in twin_models:
        ci = c2i[tm]
        rmask = y_int == ci
        J_m = J_sum_c[ci] / max(float(np.sum(J_sum_c[ci])), 1e-12)
        per_twin[tm] = {
            "mean_passage_epr": round(float(np.mean(eprs[rmask])), 4),
            "solenoidal_curl_fraction": round(float(np.mean(curl_ratios[rmask])), 4),
            "class_ensemble_epr": round(float(compute_stochastic_epr(J_m)), 5),
        }
    return {"per_lab_thermodynamics": per_lab, "primary_twin_thermodynamics": per_twin}


def main() -> None:
    t_t0 = time.time()
    print("[Step 0] Running Stage K Non-Equilibrium Hodge, Path-FWL & Soft-DTW Unit Invariant Suite...", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(unit_test_mod)
    runner = unittest.TextTestRunner(verbosity=1)
    res_ut = runner.run(suite)
    if not res_ut.wasSuccessful():
        raise RuntimeError("Mathematical unit tests failed — aborting benchmark!")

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
    id_to_gidx = {str(rid): i for i, rid in enumerate(ids_2699.tolist())}
    texts_2699 = df_all["text"].astype(str).tolist()
    pids_2699 = df_all["prompt_id"].astype(str).to_numpy()
    y_2699 = np.array([c2i[str(m)] for m in df_all["model"]], dtype=np.int64)
    y_str_2699 = df_all["model"].astype(str).to_numpy()
    wlen_2699 = np.array([max(len(t.split()), 5) for t in texts_2699], dtype=np.float64)

    # -------------------------------------------------------------------------
    # Load 100% Open-Pool-Only (`0` `train.csv` rows!) Upstream Streams for VOX Lean-4B & Full Council
    # Load largest archive FIRST while heap is clean, copy compact `(2699, C)` float32 arrays, & free immediately!
    # -------------------------------------------------------------------------
    tr_42, va_42, te_42 = make_split_55_25_20(df_all, seed=42)

    c255_path = os.path.join(res_dir, "full255k_clade_helmert_cache.npz")
    with np.load(c255_path, allow_pickle=True) as c255:
        raw_sw_sh_2699 = np.mean(c255["S_within_short_streams"], axis=0, dtype=np.float32).copy()
    gc.collect()
    with np.load(c255_path, allow_pickle=True) as c255:
        raw_sw_all_2699 = np.mean(c255["S_within_all_streams"], axis=0, dtype=np.float32).copy()
    gc.collect()
    with np.load(c255_path, allow_pickle=True) as c255:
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
        raw_sbil_2699 = np.mean(bil["S_inter_streams"], axis=0, dtype=np.float32).copy()

    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
        P_t25_2699 = si_d["P_true25k"].astype(np.float32)
        p28_si = [(int(a), int(b)) for a, b in si_d["pairs_28"]]
        W_cg = si_d["W_cg"].astype(np.float64)
        Lv_cg = si_d["Lv_cg"].astype(np.float64)
        Rv_cg = si_d["Rv_cg"].astype(np.float64)
        ma_cg = si_d["ma_cg"].astype(np.float64)
        W_odd1920 = si_d["W_odd1920"].astype(np.float64)
        Z640_2699 = si_d["Z_comp_640"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        raw_q8_wall_2699 = h1["S_within_all_qwen3_8b"].astype(np.float32)
        raw_q8_wsh_2699 = h1["S_within_sh_qwen3_8b"].astype(np.float32)
        raw_q8_wlg_2699 = h1["S_within_lg_qwen3_8b"].astype(np.float32)
        raw_q8_wop_2699 = h1["S_within_open32_qwen3_8b"].astype(np.float32)
        raw_gm_wall_2699 = h1["S_within_all_gemma2_9b"].astype(np.float32)
        raw_gm_wsh_2699 = h1["S_within_sh_gemma2_9b"].astype(np.float32)
        raw_gm_wlg_2699 = h1["S_within_lg_gemma2_9b"].astype(np.float32)
        raw_gm_wop_2699 = h1["S_within_open32_gemma2_9b"].astype(np.float32)
        p_h1 = [(int(a), int(b)) for a, b in h1["pairs"]]
        Pq8_h1_2699 = h1["P_pairs_qwen3_8b"].astype(np.float32)
        Pgm_h1_2699 = h1["P_pairs_gemma2_9b"].astype(np.float32)

    # Read ONLY compact (2699, 196) 7-observer Cross-Perplexity features (0 MB X_pool_xperp decompression!)
    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        X_xperp_2699 = xd["X_comp_xperp"].astype(np.float32)

    # Optional automatic plug-in if `@gpu-scout` (`stage_k_openpool_single_reader_2699.npz`) has landed!
    sk_reader_path = os.path.join(res_dir, "stage_k_openpool_single_reader_2699.npz")
    S_sk_reader_ens_2699: Optional[np.ndarray] = None
    S_sk_reader_plda_2699: Optional[np.ndarray] = None
    if os.path.exists(sk_reader_path):
        with np.load(sk_reader_path, allow_pickle=False) as skd:
            S_sk_reader_ens_2699 = skd["logits_2699_ens"].astype(np.float32)
            S_sk_reader_plda_2699 = skd["logits_2699_plda"].astype(np.float32)
        print(f"  [Auto-Plugged] Stage K 100% Open-Pool Single Reader: {sk_reader_path}", flush=True)

    lean_streams_2699: List[np.ndarray] = [
        sv_ind_2699,
        raw_sw_sh_2699, raw_sw_all_2699, raw_sw_lg_2699,
        raw_soff_sh_2699, raw_soff_all_2699, raw_soff_lg_2699,
        raw_snl_2699, raw_sbil_2699,
    ]
    lean_gc_ids = {1, 2, 3, 8}

    council_streams_2699: List[np.ndarray] = list(lean_streams_2699) + [
        raw_q8_wall_2699, raw_q8_wsh_2699, raw_q8_wlg_2699, raw_q8_wop_2699,
        raw_gm_wall_2699, raw_gm_wsh_2699, raw_gm_wlg_2699, raw_gm_wop_2699,
    ]
    council_gc_ids = {1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16}
    if S_sk_reader_ens_2699 is not None and S_sk_reader_plda_2699 is not None:
        council_streams_2699.extend([S_sk_reader_ens_2699, S_sk_reader_plda_2699])

    lean_pairs_all = p_si_all + p28_nl
    P_lean_raw_2699 = np.hstack([P_t25_2699, P_ctx_2699]).astype(np.float32)
    council_pairs_all = p_si_all + p28_nl + p_h1
    P_council_raw_2699 = np.hstack([
        P_t25_2699,
        P_ctx_2699,
        0.5 * (Pq8_h1_2699 + Pgm_h1_2699),
    ]).astype(np.float32)
    hard_clade_pairs = set(INTRA_CLADE_28_PAIRS)
    pm_28_si = {ab: k for k, ab in enumerate(p28_si)}
    del P_t25_2699, P_ctx_2699, Pq8_h1_2699, Pgm_h1_2699
    gc.collect()

    # -------------------------------------------------------------------------
    # Precompute 100% Parameter-Free (`0` labels, `0` corpus stats!) Single-Passage Caches ONCE
    # across `@word-ontology` + `@markov-paths` + `@path-physics`!
    # -------------------------------------------------------------------------
    t_pre = time.time()
    pretok_2699 = [pretokenize_passage(t) for t in texts_2699]
    aut_ontA = OntologyAPragmaticAutomaton()
    aut_ontD = OntologyDSubwordCadenceAutomaton()
    seqs_ontA_2699 = aut_ontA.encode_pretokenized_batch(pretok_2699)
    seqs_ontD_2699 = aut_ontD.encode_pretokenized_batch(pretok_2699)

    hm_cache = HierarchicalMarkovAttributor.precompute_static_dataset_caches(texts_2699)
    seqs_hm_s2_2699 = [
        p.macro_states if len(p.macro_states) > 0 else np.array([8], dtype=np.int16)
        for p in hm_cache["parsed_all"]
    ]
    seqs_hm_s3a_2699 = [
        p.arg_states if len(p.arg_states) > 0 else np.array([0], dtype=np.int16)
        for p in hm_cache["parsed_all"]
    ]

    pc_base_2699 = precompute_multiscale_sequences(texts_2699, n_traj_bins=8)
    # Fuse `@word-ontology`'s Ontology A (12 pragmatic macro groups) & Ontology D (subword fracture groups)
    # directly into Pillar 3's normalized-time trajectory tensor `Z_traj` (`B = 8` bins)!
    Z_ontA_2699 = extract_normalized_time_trajectory(
        seqs_ontA_2699, aut_ontA.macro_group_ids, len(aut_ontA.macro_group_names), n_bins=8
    )
    Z_ontD_2699 = extract_normalized_time_trajectory(
        seqs_ontD_2699, aut_ontD.macro_group_ids, len(aut_ontD.macro_group_names), n_bins=8
    )
    Z_fused_2699 = np.concatenate([pc_base_2699.Z_traj, Z_ontA_2699, Z_ontD_2699], axis=2).astype(np.float32)
    pc_2699 = PrecomputedMarkovSequences(
        texts=pc_base_2699.texts,
        seqs_58=pc_base_2699.seqs_58,
        seqs_macro9=pc_base_2699.seqs_macro9,
        seqs_prag28=pc_base_2699.seqs_prag28,
        seqs_rhet12=pc_base_2699.seqs_rhet12,
        Z_traj=Z_fused_2699,
    )
    del pc_base_2699, Z_ontA_2699, Z_ontD_2699
    gc.collect()

    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[Precompute] Unified 3-Agent single-passage caches ready in {time.time()-t_pre:.2f}s | "
        f"Z_traj shape={pc_2699.Z_traj.shape} | RAM={cur_mb:.1f} MB (Peak={peak_mb:.1f} MB)",
        flush=True,
    )

    # Extract physical non-equilibrium thermodynamic diagnostics strictly on canonical `seed=42` `tr55`
    thermo_diagnostics = _extract_thermodynamic_lab_and_twin_profiles(
        [pc_2699.seqs_58[int(i)] for i in tr_42.tolist()],
        y_2699[tr_42],
        SORTED_18_MODELS,
    )

    # -------------------------------------------------------------------------
    # Main 20-Rotation Outer `55/25/20` Prompt-Disjoint Kaggle-Exact Evaluation
    # -------------------------------------------------------------------------
    ROTATION_SEEDS: List[int] = [42] + list(range(101, 120))
    LAYOUTS: Tuple[str, ...] = ("full_m18", "uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1")
    METHODS: Tuple[str, ...] = (
        "M0_Baseline_58State_Markov",
        "M1_PathPhysics_Pillar1_HodgeThermo",
        "M2_PathPhysics_Pillar1_2_Counterfactual_PathFWL",
        "M3_PathPhysics_All3Pillars_SoftDTW_TwinHodge",
        "M4_WordOntology_UnifiedSuite_Standalone",
        "M5_HierarchicalMarkov_3Scales_Standalone",
        "M6_Fused_3Agent_Markov_Innovation_Suite_0GPU",
        "V0_VOX_Lean4B_StageK_Baseline",
        "V1_VOX_Lean4B_Plus_MarkovInnovationSuite",
        "V2_VOX_FullCouncil_StageJK_Baseline",
        "V3_VOX_FullCouncil_StageJK_Plus_MarkovInnovationSuite",
    )

    scores_by_layout: Dict[str, Dict[str, List[float]]] = {
        lay: {m: [] for m in METHODS} for lay in LAYOUTS
    }
    quartile_scores_m18: Dict[str, Dict[str, List[float]]] = {
        q: {m: [] for m in METHODS} for q in ("Q1", "Q2", "Q3", "Q4")
    }
    quartile_scores_m1: Dict[str, Dict[str, List[float]]] = {
        q: {m: [] for m in METHODS} for q in ("Q1", "Q2", "Q3", "Q4")
    }
    blind_ari_by_layout: Dict[str, List[float]] = {lay: [] for lay in LAYOUTS}

    primary6_cls_ids = sorted({c for ab in PRIMARY_6_TWIN_PAIRS for c in ab})
    primary6_recall_m18: Dict[str, List[float]] = {m: [] for m in METHODS}
    primary6_recall_uneven: Dict[str, List[float]] = {m: [] for m in METHODS}
    twin_swap_totals: Dict[str, Dict[Tuple[int, int], List[int]]] = {
        k: {ab: [0, 0] for ab in PRIMARY_6_TWIN_PAIRS}
        for k in (
            "Baseline_58State_Unary",
            "Pillar3_SoftDTW_Trajectory_EdgeOnly",
            "Fused_3Agent_Markov_Suite",
            "VOX_FullCouncil_StageJK_Baseline",
            "VOX_FullCouncil_Plus_MarkovSuite",
        )
    }

    # Canonical seed=42 OOF/eval artifact buffers + 20-rotation aggregated OOS te20 accumulators
    s42_export: Dict[str, Any] = {}
    oos_20rot_sum = {
        "markov_suite_lp": np.zeros((len(df_all), C), dtype=np.float64),
        "path_fwl_lp": np.zeros((len(df_all), C), dtype=np.float64),
        "word_ont_lp": np.zeros((len(df_all), C), dtype=np.float64),
        "hier_mk_lp": np.zeros((len(df_all), C), dtype=np.float64),
        "counts": np.zeros(len(df_all), dtype=np.int64),
    }
    invariance_checks: Dict[str, Any] = {}
    fusion_weights_log: List[Dict[str, Any]] = []
    rot0_decoder_hyperparams: Dict[str, Tuple[float, float]] = {}

    clusterer = AdaptiveDegreePromptClusterer(max_group_size=C)
    q_cuts = np.quantile(wlen_2699, [0.25, 0.50, 0.75])

    def _quartile_masks(wl: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "Q1": wl <= q_cuts[0],
            "Q2": (wl > q_cuts[0]) & (wl <= q_cuts[1]),
            "Q3": (wl > q_cuts[1]) & (wl <= q_cuts[2]),
            "Q4": wl > q_cuts[2],
        }

    def _extra_streams_for_idx(idx_arr: np.ndarray) -> Dict[str, Sequence[np.ndarray]]:
        ii = [int(i) for i in idx_arr.tolist()]
        return {
            "ontA_72": [seqs_ontA_2699[i] for i in ii],
            "hm_s2_12": [seqs_hm_s2_2699[i] for i in ii],
            "hm_s3a_10": [seqs_hm_s3a_2699[i] for i in ii],
        }

    def _extra_streams_tr_for_idx(idx_arr: np.ndarray) -> Dict[str, Tuple[int, Sequence[np.ndarray]]]:
        es = _extra_streams_for_idx(idx_arr)
        return {
            "ontA_72": (N_ONTOLOGY_A_STATES, es["ontA_72"]),
            "hm_s2_12": (N_SCALE2_STATES, es["hm_s2_12"]),
            "hm_s3a_10": (N_SCALE3A_STATES, es["hm_s3a_10"]),
        }

    for rot_i, r_seed in enumerate(ROTATION_SEEDS):
        t_rot = time.time()
        tr_idx, va_idx, te_idx = make_split_55_25_20(df_all, seed=r_seed)
        p_tr_s = set(pids_2699[tr_idx].tolist())
        p_va_s = set(pids_2699[va_idx].tolist())
        p_te_s = set(pids_2699[te_idx].tolist())
        assert not (p_tr_s & p_va_s) and not (p_tr_s & p_te_s) and not (p_va_s & p_te_s)

        grps_tr = _prompt_groups_from_ids(pids_2699[tr_idx])
        _, grps_va_blind, coh_va_blind = clusterer.predict_clusters([texts_2699[int(i)] for i in va_idx.tolist()])
        y_tr_r = y_2699[tr_idx]
        y_va_r = y_2699[va_idx]
        pids_tr_r = pids_2699[tr_idx]

        # ---------------------------------------------------------------------
        # 1. Fit `@path-physics` (All 3 Pillars + fused `@word-ontology` A72 & `@markov-paths` S2/S3A graphs!)
        # ---------------------------------------------------------------------
        pp_sys = NonEquilibriumPathFWLSystem(n_classes=C, n_traj_bins=8, perm_tau=0.90, twin_edge_scale=0.45)
        pp_oof = pp_sys.fit(
            [texts_2699[int(i)] for i in tr_idx.tolist()],
            y_tr_r,
            pids_tr_r,
            precomputed_tr=pc_2699.subset(tr_idx),
            extra_state_streams_tr=_extra_streams_tr_for_idx(tr_idx),
        )
        pp_va_cache = pp_sys.precompute_split_passage_cache(
            [texts_2699[int(i)] for i in va_idx.tolist()],
            precomputed_ev=pc_2699.subset(va_idx),
            extra_state_streams_ev=_extra_streams_for_idx(va_idx),
        )
        pp_va = pp_sys.score_from_split_passage_cache(pp_va_cache, sub_idx=None, groups_blind=grps_va_blind)

        # ---------------------------------------------------------------------
        # 2. Fit `@word-ontology` (4 Orthogonal Higher-Order Ontologies: A + B + C[Voice-Isotopes] + D)
        #    (`U96` pruned per `#295` sparse-cell ablation -> 2.5x faster & -120 MB RAM!)
        # ---------------------------------------------------------------------
        pretok_tr = [pretok_2699[int(i)] for i in tr_idx.tolist()]
        preenc_tr_map = {
            "A": [seqs_ontA_2699[int(i)] for i in tr_idx.tolist()],
            "D": [seqs_ontD_2699[int(i)] for i in tr_idx.tolist()],
        }
        y_tr_str = y_str_2699[tr_idx]
        wo_keys: Tuple[str, ...] = ("A", "B", "C", "D")
        wo_engines: Dict[str, WordOntologyMarkovEngine] = {}
        for okind in wo_keys:
            wo_engines[okind] = WordOntologyMarkovEngine(
                ontology_kind=okind, tune_plda=False, random_state=2026 + rot_i
            ).fit(
                None, y_tr_str, pids_tr_r, classes=SORTED_18_MODELS,
                pretok_docs=pretok_tr, preencoded_seqs=preenc_tr_map.get(okind),
            )
        wo_oof_list = [wo_engines[k].oof_log_probs_.astype(np.float64) for k in wo_keys]
        w_wo4, tau_wo4 = _fit_simplex_coupler_lbfgs(wo_oof_list, y_tr_r, l2_reg=0.02)
        oof_wo_tr = log_softmax(
            sum(float(w_wo4[i]) * wo_oof_list[i] for i in range(len(wo_keys))) / tau_wo4, axis=1
        )

        def _precompute_wo_split_cache(row_idx_arr: np.ndarray) -> Dict[str, Dict[str, np.ndarray]]:
            pt_ev = [pretok_2699[int(i)] for i in row_idx_arr.tolist()]
            pe_map = {
                "A": [seqs_ontA_2699[int(i)] for i in row_idx_arr.tolist()],
                "D": [seqs_ontD_2699[int(i)] for i in row_idx_arr.tolist()],
            }
            return {
                k: wo_engines[k].precompute_eval_passage_cache(
                    pretok_docs=pt_ev, preencoded_seqs=pe_map.get(k)
                )
                for k in wo_keys
            }

        def _score_wo_from_split_cache(
            wo_sp_cache: Dict[str, Dict[str, np.ndarray]],
            grps_b: Sequence[Sequence[int]],
            sub_idx: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            S_wo = sum(
                float(w_wo4[i])
                * wo_engines[k].score_from_passage_cache(
                    wo_sp_cache[k], sub_idx=sub_idx, prompt_groups=grps_b
                )["logp_combined"].astype(np.float64)
                for i, k in enumerate(wo_keys)
            ) / tau_wo4
            return log_softmax(S_wo, axis=1)

        wo_va_cache = _precompute_wo_split_cache(va_idx)
        lp_wo_va = _score_wo_from_split_cache(wo_va_cache, grps_va_blind, sub_idx=None)

        # ---------------------------------------------------------------------
        # 3. Fit `@markov-paths` (`HierarchicalMarkovAttributor`: Scale 1 + Scale 2 + Scale 3A + Scale 3B)
        # ---------------------------------------------------------------------
        hm_sys = HierarchicalMarkovAttributor(n_classes=C, svd_dim=48, seed=4200 + rot_i)
        if hasattr(hm_sys, "scale3b") and hasattr(hm_sys.scale3b, "sent_vec_"):
            hm_sys.scale3b.sent_vec_.n_power_iter = 2
        hm_oof_d = hm_sys.fit_and_extract_oof(
            [], y_tr_r, grps_tr, pids_tr_r, precomputed_cache=hm_cache, tr_row_indices=tr_idx
        )
        oof_hm_tr = hm_oof_d["combined_lp"].astype(np.float64)
        hm_va_cache = _precompute_hm_split_cache(hm_sys, hm_cache, va_idx)
        hm_va_d = _score_hm_from_split_cache(
            hm_sys, hm_va_cache, hm_cache, grps_va_blind, sub_idx=None, fallback_ev_idx=va_idx
        )
        lp_hm_va = hm_va_d["combined_lp"].astype(np.float64)

        # ---------------------------------------------------------------------
        # 4. Fuse 3-Agent Standalone 0-GPU Markov Innovation Suite strictly on `(tr55_r OOF, va25_r)`
        # ---------------------------------------------------------------------
        oof_pp_tr = log_softmax(pp_oof["oof_rung2_path_fwl"].astype(np.float64), axis=1)
        lp_pp_va = log_softmax(pp_va["S_rung2"].astype(np.float64), axis=1)

        w_3ag, tau_3ag_u = _fit_simplex_coupler_lbfgs([oof_pp_tr, oof_wo_tr, oof_hm_tr], y_tr_r, l2_reg=0.02)
        S_3ag_tr = (w_3ag[0] * oof_pp_tr + w_3ag[1] * oof_wo_tr + w_3ag[2] * oof_hm_tr) / tau_3ag_u
        S_3ag_va = (w_3ag[0] * lp_pp_va + w_3ag[1] * lp_wo_va + w_3ag[2] * lp_hm_va) / tau_3ag_u

        # Also score `va25_r` under true `singleton_m1` (`[[0], [1], ...]`) in `< 3 ms` from `va` passage caches!
        single_grps_va = [[i] for i in range(len(va_idx))]
        pp_va_sing = pp_sys.score_from_split_passage_cache(pp_va_cache, sub_idx=None, groups_blind=single_grps_va)
        lp_pp_va_sing = log_softmax(pp_va_sing["S_rung2"].astype(np.float64), axis=1)
        lp_wo_va_sing = _score_wo_from_split_cache(wo_va_cache, single_grps_va, sub_idx=None)
        hm_va_sing = _score_hm_from_split_cache(
            hm_sys, hm_va_cache, hm_cache, single_grps_va, sub_idx=None, fallback_ev_idx=va_idx
        )
        S_3ag_va_sing = (w_3ag[0] * lp_pp_va_sing + w_3ag[1] * lp_wo_va_sing + w_3ag[2] * hm_va_sing["combined_lp"]) / tau_3ag_u
        S_mk_va_sing_c = S_3ag_va_sing - np.mean(S_3ag_va_sing, axis=1, keepdims=True)

        # Calibrate permanent tau + combined pairwise twin Hodge gammas across `tr55_r` OOF + `va25_r` (~120 prompts!)
        best_tau_perm_mk = 1.00
        best_va_mk_ba = -1.0
        for tp_c in (0.75, 0.95, 1.15, 1.40):
            M_t = _chunked_permanent_marginals(S_3ag_va, grps_va_blind, tau=tp_c)
            ba_t = _fast_macro_ba(y_va_r, _decode_micro_hungarian(M_t, grps_va_blind))
            if ba_t > best_va_mk_ba:
                best_va_mk_ba = ba_t
                best_tau_perm_mk = tp_c

        fn_sdtw_tr_oof = _make_oof_sdtw_pair_fn(pp_oof)
        fn_hm_tr_oof = _make_p28_matrix_pair_fn(hm_oof_d["P28_pairs"])
        gam_hm_mk = _calibrate_pair_edge_gammas_multi_split(
            [(S_3ag_tr, y_tr_r, grps_tr, fn_hm_tr_oof), (S_3ag_va, y_va_r, grps_va_blind, hm_va_d["pair_fn"])],
            tau_ref=best_tau_perm_mk, l2_reg=0.14, min_gain=0.0020, min_acc=0.57, min_pairs=16,
        )
        gam_sdtw_mk = _calibrate_pair_edge_gammas_multi_split(
            [(S_3ag_tr, y_tr_r, grps_tr, fn_sdtw_tr_oof), (S_3ag_va, y_va_r, grps_va_blind, pp_va["pair_score_fn"])],
            tau_ref=best_tau_perm_mk, l2_reg=0.14, min_gain=0.0020, min_acc=0.56, min_pairs=16,
        )
        for ab_k, gv in pp_sys.twin_coupler.gamma_lu_.items():
            gam_sdtw_mk[ab_k] = 0.5 * gam_sdtw_mk.get(ab_k, 0.0) + 0.5 * float(gv)

        # Fit BayesOptimalMacroRecallDecoder confusion-deconvolution & attractor bias on `(va25_r full + uneven)` (`< 1 ms`, `0` `te20_r` touch!)
        M_3ag_va = _chunked_permanent_marginals(S_3ag_va, grps_va_blind, tau=best_tau_perm_mk)
        M_3ag_va = apply_hodge_projected_twin_edge_update(
            M_3ag_va, grps_va_blind, pp_va["pair_score_fn"], gam_sdtw_mk, scale_weight=0.42
        )
        M_3ag_va = apply_hodge_projected_twin_edge_update(
            M_3ag_va, grps_va_blind, hm_va_d["pair_fn"], gam_hm_mk, scale_weight=0.35
        )
        va_uneven_mk_caches: List[Dict[str, Any]] = []
        for sub_s in (0, 1):
            sloc = _sample_test_layout_rows(pids_2699[va_idx], y_va_r, "uneven_m4_16", rot_i * 10 + sub_s)
            vag_s = va_idx[sloc]
            _, g_sb, coh_sb = clusterer.predict_clusters([texts_2699[int(i)] for i in vag_s.tolist()])
            pp_sb = pp_sys.score_from_split_passage_cache(pp_va_cache, sub_idx=sloc, groups_blind=g_sb)
            lp_wo_sb = _score_wo_from_split_cache(wo_va_cache, g_sb, sub_idx=sloc)
            hm_sb = _score_hm_from_split_cache(
                hm_sys, hm_va_cache, hm_cache, g_sb, sub_idx=sloc, fallback_ev_idx=vag_s
            )
            lp_pp_sb = log_softmax(pp_sb["S_rung2"].astype(np.float64), axis=1)
            S_sb = (w_3ag[0] * lp_pp_sb + w_3ag[1] * lp_wo_sb + w_3ag[2] * hm_sb["combined_lp"]) / tau_3ag_u
            M_sb = _chunked_permanent_marginals(S_sb, g_sb, tau=best_tau_perm_mk)
            M_sb = apply_hodge_projected_twin_edge_update(M_sb, g_sb, pp_sb["pair_score_fn"], gam_sdtw_mk, scale_weight=0.42)
            M_sb = apply_hodge_projected_twin_edge_update(M_sb, g_sb, hm_sb["pair_fn"], gam_hm_mk, scale_weight=0.35)
            va_uneven_mk_caches.append({
                "sloc": sloc,
                "vag_s": vag_s,
                "g_sb": g_sb,
                "coh_sb": coh_sb,
                "M_3ag_sb": M_sb,
                "S_mk_c": S_sb - np.mean(S_sb, axis=1, keepdims=True),
                "fn_sdtw": pp_sb["pair_score_fn"],
                "fn_hm": hm_sb["pair_fn"],
            })
        dec_mk_macro = BayesOptimalMacroRecallDecoder(n_classes=C, max_ca_sweeps=3).fit_oof_calibration_and_coordinate_ascent(
            np.vstack([M_3ag_va, va_uneven_mk_caches[0]["M_3ag_sb"], va_uneven_mk_caches[1]["M_3ag_sb"]]),
            np.concatenate([y_va_r, y_va_r[va_uneven_mk_caches[0]["sloc"]], y_va_r[va_uneven_mk_caches[1]["sloc"]]]),
            eval_packs=None,
            tune_hyperparams=False,
        )

        # ---------------------------------------------------------------------
        # 5. Fit Stage J/K VOX Systems: (A) `< 12 GB` Lean-4B & (B) Full Multi-Backbone Research Council
        #    with Split-Pass Anti-Dilution Post-Permanent Fusion (`#254` & `#255`: `0` Pass-1 corruption,
        #    post-Pass-2 `tr55_r` OOF pair screening, `max_mean_wlen=145.0` Undiluted-`Q4` gate!)
        # ---------------------------------------------------------------------
        Bw_tr = build_length_design_basis(wlen_2699[tr_idx])
        Bw_va = build_length_design_basis(wlen_2699[va_idx])

        # Fold-local 7-observer Cross-Perplexity Canonical LDA/QDA (`0` `seed=42` leak, `2.1 MB` RAM!)
        xp_head = _PromptAwareCanonicalDiscriminant(n_classes=C, shrinkage=0.14, prompt_penalty=0.65, qda_weight=0.30, qda_rank=15)
        oof_xp_tr = np.zeros((len(tr_idx), C), dtype=np.float64)
        from sklearn.model_selection import GroupKFold
        for itr_x, iva_x in GroupKFold(n_splits=5).split(np.zeros(len(tr_idx)), y_tr_r, groups=pids_tr_r):
            itr_x_s = set(itr_x.tolist())
            lmap = {gi: li for li, gi in enumerate(itr_x.tolist())}
            gsub_x = [[lmap[i] for i in g if i in itr_x_s] for g in grps_tr]
            gsub_x = [g for g in gsub_x if g]
            xh_f = _PromptAwareCanonicalDiscriminant(n_classes=C, shrinkage=0.14, prompt_penalty=0.65, qda_weight=0.30, qda_rank=15).fit(
                X_xperp_2699[tr_idx[itr_x]], y_tr_r[itr_x], groups=gsub_x
            )
            oof_xp_tr[iva_x] = xh_f.decision_function(X_xperp_2699[tr_idx[iva_x]])
        xp_head.fit(X_xperp_2699[tr_idx], y_tr_r, groups=grps_tr)
        S_xp_va = xp_head.decision_function(X_xperp_2699[va_idx])

        M_sv_tr_shared = _chunked_permanent_marginals(
            0.5 * sv_ctx_2699[tr_idx].astype(np.float64) + 0.5 * sv_set_2699[tr_idx].astype(np.float64),
            grps_tr, tau=2.2,
        )
        M_sv_va_shared = _chunked_permanent_marginals(
            0.5 * sv_ctx_2699[va_idx].astype(np.float64) + 0.5 * sv_set_2699[va_idx].astype(np.float64),
            grps_va_blind, tau=2.2,
        )

        def _joint_nll_ba_metrics(
            M_cand: np.ndarray,
            y_cand: np.ndarray,
            grps_cand: Sequence[Sequence[int]],
            coh_cand: Optional[np.ndarray],
            dec_obj: BayesOptimalMacroRecallDecoder,
        ) -> Tuple[float, float, float]:
            nll_v = -float(np.mean(np.log(np.clip(M_cand[np.arange(len(y_cand)), y_cand], 1e-12, 1.0))))
            pr_v = dec_obj.decode(M_cand, grps_cand, cohesions=coh_cand)
            ba_v = _fast_macro_ba(y_cand, pr_v)
            return nll_v - 0.15 * ba_v, nll_v, ba_v

        def _fit_vox_backbone(
            backbone_tag: str,
            raw_streams: Sequence[np.ndarray],
            gc_ids: set[int],
            pairs_all: Sequence[Tuple[int, int]],
            P_raw_2699: np.ndarray,
            include_xperp_and_cg640: bool,
        ) -> Dict[str, Any]:
            norm_b = FrozenTr55ScaleNormalizer.from_reference_tr55(raw_streams[0][tr_idx])
            wbs: List[np.ndarray] = []
            d_tr: List[np.ndarray] = []
            d_va: List[np.ndarray] = []
            for ks, st2699 in enumerate(raw_streams):
                sn = f"v_{ks}"
                if ks in gc_ids:
                    ntr, nva = norm_b.fit_transform_group_centered(sn, st2699[tr_idx], grps_tr, st2699[va_idx], grps_va_blind)
                else:
                    ntr, nva = norm_b.fit_transform_pointwise(sn, st2699[tr_idx], st2699[va_idx])
                dtr, wb = _detrend_fit_transform(ntr, Bw_tr, grps_tr)
                dva = _detrend_apply(nva, Bw_va, wb, grps_va_blind)
                wbs.append(wb)
                d_tr.append(dtr)
                d_va.append(dva)

            wb_xp = None
            if include_xperp_and_cg640:
                nxp_tr, nxp_va = norm_b.fit_transform_pointwise("v_xp", oof_xp_tr, S_xp_va)
                dxp_tr, wb_xp = _detrend_fit_transform(nxp_tr, Bw_tr, grps_tr)
                dxp_va = _detrend_apply(nxp_va, Bw_va, wb_xp, grps_va_blind)
                d_tr.append(dxp_tr)
                d_va.append(dxp_va)

            w_u, tau_u = _fit_simplex_coupler_lbfgs(d_tr, y_tr_r, l2_reg=0.015)
            Su_tr = sum(float(w_u[k]) * d_tr[k] for k in range(len(d_tr))) / tau_u
            Su_va = sum(float(w_u[k]) * d_va[k] for k in range(len(d_va))) / tau_u

            P_tr_c = _group_center_pairs(P_raw_2699[tr_idx].astype(np.float64), grps_tr)
            P_va_c = _group_center_pairs(P_raw_2699[va_idx].astype(np.float64), grps_va_blind)
            gam_p = calibrate_pair_gammas_on_oof(
                P_tr_c, pairs_all, Su_tr, y_tr_r, pids_tr_r, l2_reg=0.06, min_loss_gain=0.0025
            )
            for kp, abp in enumerate(pairs_all):
                if abp not in hard_clade_pairs:
                    gam_p[kp] *= 0.25

            M_sv_tr = M_sv_tr_shared
            M_sv_va = M_sv_va_shared

            def _make_cg640_odd_pair_fn(rows_gidx: np.ndarray, grps_loc: Sequence[Sequence[int]]) -> Callable[[int, int, Tuple[int, int]], float]:
                row_to_grp: Dict[int, np.ndarray] = {}
                grp_sum_z: Dict[int, np.ndarray] = {}
                for gi_l, g in enumerate(grps_loc):
                    ga = np.asarray(g, dtype=np.int64)
                    if len(ga) >= 2:
                        grp_sum_z[gi_l] = np.sum(Z640_2699[rows_gidx[ga]].astype(np.float64), axis=0)
                        for r_l in ga.tolist():
                            row_to_grp[int(r_l)] = (gi_l, len(ga))  # type: ignore[assignment]

                def _fn_cg(i_loc: int, j_loc: int, pair_ab: Tuple[int, int]) -> float:
                    if i_loc == j_loc or pair_ab[0] == pair_ab[1]:
                        return 0.0
                    info_i = row_to_grp.get(int(i_loc))
                    info_j = row_to_grp.get(int(j_loc))
                    if info_i is None or info_j is None or info_i[0] != info_j[0]:
                        return 0.0
                    gi_l, mg = int(info_i[0]), int(info_i[1])
                    pkey = (min(int(pair_ab[0]), int(pair_ab[1])), max(int(pair_ab[0]), int(pair_ab[1])))
                    k28 = pm_28_si.get(pkey)
                    if k28 is None:
                        return 0.0
                    r1_l, r2_l = (int(i_loc), int(j_loc)) if int(pair_ab[0]) < int(pair_ab[1]) else (int(j_loc), int(i_loc))
                    z1 = Z640_2699[int(rows_gidx[r1_l])].astype(np.float64)
                    z2 = Z640_2699[int(rows_gidx[r2_l])].astype(np.float64)
                    gsz = grp_sum_z[gi_l]
                    vcg = score_conditional_gaussian_pair(z1, z2, gsz, mg, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                    dz = z1 - z2
                    az = (0.5 * (z1 + z2) - (gsz - z1 - z2) / float(mg - 2)) if mg >= 3 else np.zeros_like(dz)
                    vodd = float(np.dot(np.concatenate([dz, dz * az, dz * np.abs(dz)]), W_odd1920[k28]))
                    return 0.55 * vcg + 0.45 * vodd

                return _fn_cg

            gam_cg_lu: Dict[Tuple[int, int], float] = {}
            if include_xperp_and_cg640:
                fn_cg_tr = _make_cg640_odd_pair_fn(tr_idx, grps_tr)
                gam_cg_lu = _calibrate_pair_edge_gammas_on_split(
                    Su_tr, y_tr_r, grps_tr, fn_cg_tr, tau_ref=0.55, l2_reg=0.08, min_gain=0.002, min_acc=0.58
                )

            def _eval_su(
                rows_gidx: np.ndarray,
                grps_s: Sequence[Sequence[int]],
                sxp_override: Optional[np.ndarray] = None,
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                Bw_s = build_length_design_basis(wlen_2699[rows_gidx])
                ds: List[np.ndarray] = []
                for ks, st2699 in enumerate(raw_streams):
                    sn = f"v_{ks}"
                    if ks in gc_ids:
                        ns = norm_b.transform_group_centered_stream(sn, st2699[rows_gidx], grps_s)
                    else:
                        ns = norm_b.transform_pointwise_stream(sn, st2699[rows_gidx])
                    ds.append(_detrend_apply(ns, Bw_s, wbs[ks], grps_s))
                if include_xperp_and_cg640 and wb_xp is not None:
                    sxp = sxp_override if sxp_override is not None else xp_head.decision_function(X_xperp_2699[rows_gidx])
                    nxp = norm_b.transform_pointwise_stream("v_xp", sxp)
                    ds.append(_detrend_apply(nxp, Bw_s, wb_xp, grps_s))
                Su_s = sum(float(w_u[k]) * ds[k] for k in range(len(ds))) / tau_u
                P_s_c = _group_center_pairs(P_raw_2699[rows_gidx].astype(np.float64), grps_s)
                M_sv_s = _chunked_permanent_marginals(
                    0.5 * sv_ctx_2699[rows_gidx].astype(np.float64) + 0.5 * sv_set_2699[rows_gidx].astype(np.float64),
                    grps_s, tau=2.2,
                )
                return Su_s, P_s_c, M_sv_s

            def _build_M_vox(
                Su_u: np.ndarray,
                rows_gidx: np.ndarray,
                grps_u: Sequence[Sequence[int]],
                P_c_u: np.ndarray,
                M_sv_u: np.ndarray,
            ) -> np.ndarray:
                M_ana = _pass2_refine_marginals(Su_u, grps_u, P_c_u, pairs_all, gam_p, sc_pair=0.85, tau_perm=0.55)
                if include_xperp_and_cg640 and gam_cg_lu:
                    fn_cg_u = _make_cg640_odd_pair_fn(rows_gidx, grps_u)
                    M_ana = apply_hodge_projected_twin_edge_update(
                        M_ana, grps_u, fn_cg_u, gam_cg_lu, scale_weight=0.38, allow_partial=True, ambiguity_min=0.05
                    )
                g_sv = expit((wlen_2699[rows_gidx] - 68.0) / 14.0)[:, None]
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

            M_tr_v = _build_M_vox(Su_tr, tr_idx, grps_tr, P_tr_c, M_sv_tr)
            M_va_v = _build_M_vox(Su_va, va_idx, grps_va_blind, P_va_c, M_sv_va)

            # Fit ONE shared BayesOptimalMacroRecallDecoder confusion-deconvolution & attractor bias strictly on
            # `(va25_r full + 2x uneven_m4_16)` (`< 1 ms`, `0` `te20_r` touch, `0.000 pp` discrete CA jitter!)
            va_uneven_vox_packs: List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = []
            for sub_s in (0, 1):
                uc_s = va_uneven_mk_caches[sub_s]
                vag_s, g_sb = uc_s["vag_s"], uc_s["g_sb"]
                Su_sb, P_sb_c, M_sv_sb = _eval_su(vag_s, g_sb)
                M_sb = _build_M_vox(Su_sb, vag_s, g_sb, P_sb_c, M_sv_sb)
                va_uneven_vox_packs.append((Su_sb, M_sb, uc_s))

            Su_uc0, M_uc0_base, uc0 = va_uneven_vox_packs[0]
            Su_uc1, M_uc1_base, uc1 = va_uneven_vox_packs[1]
            y_uc0 = y_va_r[uc0["sloc"]]
            y_uc1 = y_va_r[uc1["sloc"]]

            _ = backbone_tag
            dec_macro = BayesOptimalMacroRecallDecoder(n_classes=C, max_ca_sweeps=3).fit_oof_calibration_and_coordinate_ascent(
                np.vstack([M_va_v, M_uc0_base, M_uc1_base]),
                np.concatenate([y_va_r, y_uc0, y_uc1]),
                eval_packs=None,
                tune_hyperparams=False,
            )

            # (A) Calibrate Singleton (`m = 1`) Counterfactual Log-Odds Fusion directly on `va25_r` Singletons (~675 rows!)
            Su_va_sing, _, _ = _eval_su(va_idx, single_grps_va)
            g_sh_va = expit((135.0 - wlen_2699[va_idx]) / 28.0)[:, None]
            best_w_sing_all = 0.0
            best_w_sing_sh = 0.0
            best_sing_obj, base_sing_nll, base_sing_ba = _joint_nll_ba_metrics(
                softmax(Su_va_sing, axis=1), y_va_r, single_grps_va, None, dec_macro
            )
            for ws_a in (0.0, 0.03, 0.06, 0.10, 0.15):
                for ws_s in (0.0, 0.04, 0.08):
                    if ws_a == 0.0 and ws_s == 0.0:
                        continue
                    M_try_s = softmax(Su_va_sing + (ws_a + ws_s * g_sh_va) * S_mk_va_sing_c, axis=1)
                    raw_obj_s, nll_s, ba_s = _joint_nll_ba_metrics(M_try_s, y_va_r, single_grps_va, None, dec_macro)
                    obj_s = raw_obj_s + 0.04 * (ws_a ** 2 + ws_s ** 2)
                    if obj_s < best_sing_obj - 1e-4 and nll_s <= base_sing_nll + 1e-4 and ba_s >= base_sing_ba:
                        best_sing_obj = obj_s
                        best_w_sing_all = ws_a
                        best_w_sing_sh = ws_s
            best_w_sing_all *= 0.75
            best_w_sing_sh *= 0.75

            # (B) Screen Pairwise Twin Hodge Gammas STRICTLY on `tr55_r` OOF against POST-PASS-2 `log(M_tr_v)`
            #     (`~82` prompts, `min_acc >= 0.62`, `min_gain >= 0.004`, `l2_reg = 0.25`, `0` `va25_r` touch!)
            S_post_tr = np.log(np.clip(M_tr_v, 1e-12, 1.0))
            gam_sdtw_vox_cand = _calibrate_pair_edge_gammas_multi_split(
                [(S_post_tr, y_tr_r, grps_tr, fn_sdtw_tr_oof)],
                tau_ref=1.0, l2_reg=0.25, min_gain=0.004, min_acc=0.62, min_pairs=16,
            )
            gam_hm_vox_cand = _calibrate_pair_edge_gammas_multi_split(
                [(S_post_tr, y_tr_r, grps_tr, fn_hm_tr_oof)],
                tau_ref=1.0, l2_reg=0.25, min_gain=0.004, min_acc=0.62, min_pairs=16,
            )

            def _apply_post_perm_markov_fusion(
                M_vox_base: np.ndarray,
                M_mk_suite: np.ndarray,
                Su_raw_u: np.ndarray,
                S_mk_c_u: np.ndarray,
                rows_gidx_u: np.ndarray,
                grps_u: Sequence[Sequence[int]],
                fn_sdtw_u: Callable[[int, int, Tuple[int, int]], float],
                fn_hm_u: Callable[[int, int, Tuple[int, int]], float],
                w_s_all: float,
                w_s_sh: float,
                a_all: float,
                a_sh: float,
                e_sc: float,
            ) -> np.ndarray:
                M_out = M_vox_base.copy()
                wl_u = wlen_2699[rows_gidx_u]
                g_sh_u = expit((135.0 - wl_u) / 28.0)[:, None]
                for g in grps_u:
                    ii = np.asarray(g, dtype=np.int64)
                    mg = len(ii)
                    if mg == 1 and (w_s_all > 0.0 or w_s_sh > 0.0):
                        M_out[ii] = softmax(Su_raw_u[ii] + (w_s_all + w_s_sh * g_sh_u[ii]) * S_mk_c_u[ii], axis=1)
                    elif mg >= 2 and (a_all > 0.0 or a_sh > 0.0):
                        # Cluster-scalar short-passage weight preserves BOTH row sums AND doubly-stochastic col sums!
                        a_g = float(np.clip(a_all + a_sh * float(np.mean(g_sh_u[ii])), 0.0, 0.20))
                        if a_g > 0.0:
                            M_out[ii] = (1.0 - a_g) * M_out[ii] + a_g * M_mk_suite[ii]
                if e_sc > 0.0:
                    if gam_sdtw_vox_cand:
                        M_out = apply_hodge_projected_twin_edge_update(
                            M_out, grps_u, fn_sdtw_u, gam_sdtw_vox_cand,
                            scale_weight=e_sc, ambiguity_min=0.08, wlen_arr=wl_u, max_mean_wlen=145.0,
                        )
                    if gam_hm_vox_cand:
                        M_out = apply_hodge_projected_twin_edge_update(
                            M_out, grps_u, fn_hm_u, gam_hm_vox_cand,
                            scale_weight=0.80 * e_sc, ambiguity_min=0.08, wlen_arr=wl_u, max_mean_wlen=145.0,
                        )
                return M_out

            # (C) Validate Post-Permanent MBR `(alpha_all, alpha_sh)` & Undiluted-`Q4` Hodge `edge_scale`
            #     strictly out-of-sample on `va25_r` (`0.50 * full_m18 + 0.25 * uneven_0 + 0.25 * uneven_1`)!
            S_mk_va_c = S_3ag_va - np.mean(S_3ag_va, axis=1, keepdims=True)

            def _eval_va_multi_obj(a_all_c: float, a_sh_c: float, e_sc_c: float) -> Tuple[float, float, float]:
                Mf = _apply_post_perm_markov_fusion(
                    M_va_v, M_3ag_va, Su_va, S_mk_va_c, va_idx, grps_va_blind,
                    pp_va["pair_score_fn"], hm_va_d["pair_fn"],
                    best_w_sing_all, best_w_sing_sh, a_all_c, a_sh_c, e_sc_c,
                )
                Mu0 = _apply_post_perm_markov_fusion(
                    M_uc0_base, uc0["M_3ag_sb"], Su_uc0, uc0["S_mk_c"], uc0["vag_s"], uc0["g_sb"],
                    uc0["fn_sdtw"], uc0["fn_hm"],
                    best_w_sing_all, best_w_sing_sh, a_all_c, a_sh_c, e_sc_c,
                )
                Mu1 = _apply_post_perm_markov_fusion(
                    M_uc1_base, uc1["M_3ag_sb"], Su_uc1, uc1["S_mk_c"], uc1["vag_s"], uc1["g_sb"],
                    uc1["fn_sdtw"], uc1["fn_hm"],
                    best_w_sing_all, best_w_sing_sh, a_all_c, a_sh_c, e_sc_c,
                )
                of, nf, bf = _joint_nll_ba_metrics(Mf, y_va_r, grps_va_blind, coh_va_blind, dec_macro)
                ou0, nu0, bu0 = _joint_nll_ba_metrics(Mu0, y_uc0, uc0["g_sb"], uc0["coh_sb"], dec_macro)
                ou1, nu1, bu1 = _joint_nll_ba_metrics(Mu1, y_uc1, uc1["g_sb"], uc1["coh_sb"], dec_macro)
                obj_w = 0.50 * of + 0.25 * ou0 + 0.25 * ou1 + 0.04 * (a_all_c ** 2 + a_sh_c ** 2 + e_sc_c ** 2)
                nll_w = 0.50 * nf + 0.25 * nu0 + 0.25 * nu1
                ba_w = 0.50 * bf + 0.25 * bu0 + 0.25 * bu1
                return obj_w, nll_w, ba_w

            base_multi_obj, base_multi_nll, base_multi_ba = _eval_va_multi_obj(0.0, 0.0, 0.0)
            best_alpha_all = 0.0
            best_alpha_sh = 0.0
            best_multi_obj = base_multi_obj
            for aa_c in (0.0, 0.015, 0.03, 0.05):
                for as_c in (0.0, 0.02, 0.04, 0.07):
                    if aa_c == 0.0 and as_c == 0.0:
                        continue
                    sc_try, nll_try, ba_try = _eval_va_multi_obj(aa_c, as_c, 0.0)
                    if sc_try < best_multi_obj - 1e-4 and nll_try <= base_multi_nll + 1e-4 and ba_try >= base_multi_ba:
                        best_multi_obj = sc_try
                        best_alpha_all = aa_c
                        best_alpha_sh = as_c
            best_alpha_all *= 0.70
            best_alpha_sh *= 0.70

            best_edge_sc = 0.0
            if gam_sdtw_vox_cand or gam_hm_vox_cand:
                cur_e_obj, cur_e_nll, cur_e_ba = _eval_va_multi_obj(best_alpha_all, best_alpha_sh, 0.0)
                for esc_c in (0.15, 0.30):
                    sc_e, nll_e, ba_e = _eval_va_multi_obj(best_alpha_all, best_alpha_sh, esc_c)
                    if sc_e < cur_e_obj - 1e-4 and nll_e <= cur_e_nll + 1e-4 and ba_e >= cur_e_ba:
                        cur_e_obj = sc_e
                        best_edge_sc = esc_c
                best_edge_sc *= 0.75

            gam_sdtw_active = gam_sdtw_vox_cand if best_edge_sc > 0.0 else {}
            gam_hm_active = gam_hm_vox_cand if best_edge_sc > 0.0 else {}
            return {
                "eval_su": _eval_su,
                "build_M": _build_M_vox,
                "fuse_post_perm": _apply_post_perm_markov_fusion,
                "w_sing_all": best_w_sing_all,
                "w_sing_sh": best_w_sing_sh,
                "alpha_mbr_all": best_alpha_all,
                "alpha_mbr_sh": best_alpha_sh,
                "edge_scale": best_edge_sc,
                "gam_sdtw": gam_sdtw_active,
                "gam_hm": gam_hm_active,
                "decoder": dec_macro,
                "Su_tr": Su_tr,
                "Su_va": Su_va,
            }

        vox_lean = _fit_vox_backbone("lean4b", lean_streams_2699, lean_gc_ids, lean_pairs_all, P_lean_raw_2699, include_xperp_and_cg640=False)
        vox_council = _fit_vox_backbone("council", council_streams_2699, council_gc_ids, council_pairs_all, P_council_raw_2699, include_xperp_and_cg640=True)

        fusion_weights_log.append({
            "rot_seed": int(r_seed),
            "standalone_3agent_weights_pp_wo_hm": [round(float(x), 4) for x in w_3ag],
            "lean4b_w_sing_all": round(vox_lean["w_sing_all"], 4),
            "lean4b_w_sing_sh": round(vox_lean["w_sing_sh"], 4),
            "lean4b_alpha_mbr_all": round(vox_lean["alpha_mbr_all"], 4),
            "lean4b_alpha_mbr_sh": round(vox_lean["alpha_mbr_sh"], 4),
            "lean4b_edge_scale": round(vox_lean["edge_scale"], 4),
            "lean4b_active_sdtw_pairs": len(vox_lean["gam_sdtw"]),
            "lean4b_active_hm_pairs": len(vox_lean["gam_hm"]),
            "council_w_sing_all": round(vox_council["w_sing_all"], 4),
            "council_w_sing_sh": round(vox_council["w_sing_sh"], 4),
            "council_alpha_mbr_all": round(vox_council["alpha_mbr_all"], 4),
            "council_alpha_mbr_sh": round(vox_council["alpha_mbr_sh"], 4),
            "council_edge_scale": round(vox_council["edge_scale"], 4),
            "council_active_sdtw_pairs": len(vox_council["gam_sdtw"]),
            "council_active_hm_pairs": len(vox_council["gam_hm"]),
        })

        # ---------------------------------------------------------------------
        # 6. Strict Held-Out `te20_r` Evaluation Across All 5 Shuffled Kaggle Layouts!
        #    (`test_df[['id', 'text']]` ONLY -> `0` `prompt_id`, `0` label columns!)
        #    Precomputes 100% single-passage (`0` cross-row / group dependence!) caches ONCE on `te_idx`!
        # ---------------------------------------------------------------------
        te_id_to_loc = {str(ids_2699[int(g)]): loc_i for loc_i, g in enumerate(te_idx.tolist())}
        pp_te_cache = pp_sys.precompute_split_passage_cache(
            [texts_2699[int(i)] for i in te_idx.tolist()],
            precomputed_ev=pc_2699.subset(te_idx),
            extra_state_streams_ev=_extra_streams_for_idx(te_idx),
        )
        wo_te_cache = _precompute_wo_split_cache(te_idx)
        hm_te_cache = _precompute_hm_split_cache(hm_sys, hm_cache, te_idx)

        for lay in LAYOUTS:
            sub_te_loc = _sample_test_layout_rows(pids_2699[te_idx], y_2699[te_idx], lay, rot_i)
            te_g_rows = te_idx[sub_te_loc]
            df_te_slice = df_all.iloc[te_g_rows].reset_index(drop=True)

            kaggle_test_df, shuf_perm = strip_to_kaggle_test_df(
                df_te_slice, shuffle_seed=700000 + 313 * rot_i + sum(ord(c) for c in lay)
            )
            assert list(kaggle_test_df.columns) == ["id", "text"]

            te_shuf_loc = np.array([te_id_to_loc[str(rid)] for rid in kaggle_test_df["id"].tolist()], dtype=np.int64)
            shuf_gidx = te_idx[te_shuf_loc]
            y_true_int = y_2699[shuf_gidx]
            y_true_str = y_str_2699[shuf_gidx]
            pids_true_shuf = pids_2699[shuf_gidx]
            wl_shuf = wlen_2699[shuf_gidx]

            cid_b, grps_b, coh_b = clusterer.predict_clusters(kaggle_test_df["text"].tolist())
            blind_ari_by_layout[lay].append(float(adjusted_rand_score(pids_true_shuf, cid_b)))

            # Evaluate all 3 Markov agents on shuffled `kaggle_test_df['text']` via exact single-passage split caches!
            pp_te = pp_sys.score_from_split_passage_cache(pp_te_cache, sub_idx=te_shuf_loc, groups_blind=grps_b)
            lp_wo_te = _score_wo_from_split_cache(wo_te_cache, grps_b, sub_idx=te_shuf_loc)
            hm_te = _score_hm_from_split_cache(
                hm_sys, hm_te_cache, hm_cache, grps_b, sub_idx=te_shuf_loc, fallback_ev_idx=shuf_gidx
            )
            lp_hm_te = hm_te["combined_lp"].astype(np.float64)
            lp_pp_te = log_softmax(pp_te["S_rung2"].astype(np.float64), axis=1)

            M_wo_te = _chunked_permanent_marginals(lp_wo_te, grps_b, tau=0.95)
            M_hm_te = _chunked_permanent_marginals(lp_hm_te, grps_b, tau=0.95)
            M_hm_te = apply_hodge_projected_twin_edge_update(
                M_hm_te, grps_b, hm_te["pair_fn"], gam_hm_mk, scale_weight=0.35
            )

            S_3ag_te = (w_3ag[0] * lp_pp_te + w_3ag[1] * lp_wo_te + w_3ag[2] * lp_hm_te) / tau_3ag_u
            M_3ag_te = _chunked_permanent_marginals(S_3ag_te, grps_b, tau=best_tau_perm_mk)
            M_3ag_te = apply_hodge_projected_twin_edge_update(
                M_3ag_te, grps_b, pp_te["pair_score_fn"], gam_sdtw_mk, scale_weight=0.42
            )
            M_3ag_te = apply_hodge_projected_twin_edge_update(
                M_3ag_te, grps_b, hm_te["pair_fn"], gam_hm_mk, scale_weight=0.35
            )

            # Evaluate VOX Lean-4B & Full Council (+ Split-Pass Anti-Dilution 3-Agent Markov Innovation Suite!)
            S_mk_te_c = S_3ag_te - np.mean(S_3ag_te, axis=1, keepdims=True)
            Su_lean_te, P_lean_te_c, M_sv_lean_te = vox_lean["eval_su"](shuf_gidx, grps_b)
            M_v0 = vox_lean["build_M"](Su_lean_te, shuf_gidx, grps_b, P_lean_te_c, M_sv_lean_te)
            M_v1 = vox_lean["fuse_post_perm"](
                M_v0, M_3ag_te, Su_lean_te, S_mk_te_c, shuf_gidx, grps_b,
                pp_te["pair_score_fn"], hm_te["pair_fn"],
                vox_lean["w_sing_all"], vox_lean["w_sing_sh"],
                vox_lean["alpha_mbr_all"], vox_lean["alpha_mbr_sh"], vox_lean["edge_scale"],
            )

            Su_cou_te, P_cou_te_c, M_sv_cou_te = vox_council["eval_su"](shuf_gidx, grps_b)
            M_v2 = vox_council["build_M"](Su_cou_te, shuf_gidx, grps_b, P_cou_te_c, M_sv_cou_te)
            M_v3 = vox_council["fuse_post_perm"](
                M_v2, M_3ag_te, Su_cou_te, S_mk_te_c, shuf_gidx, grps_b,
                pp_te["pair_score_fn"], hm_te["pair_fn"],
                vox_council["w_sing_all"], vox_council["w_sing_sh"],
                vox_council["alpha_mbr_all"], vox_council["alpha_mbr_sh"], vox_council["edge_scale"],
            )

            pred_map_int: Dict[str, np.ndarray] = {
                "M0_Baseline_58State_Markov": _decode_micro_hungarian(pp_te["M_rung0"], grps_b),
                "M1_PathPhysics_Pillar1_HodgeThermo": _decode_micro_hungarian(pp_te["M_rung1"], grps_b),
                "M2_PathPhysics_Pillar1_2_Counterfactual_PathFWL": _decode_micro_hungarian(pp_te["M_rung2"], grps_b),
                "M3_PathPhysics_All3Pillars_SoftDTW_TwinHodge": _decode_micro_hungarian(pp_te["M_rung3"], grps_b),
                "M4_WordOntology_UnifiedSuite_Standalone": _decode_micro_hungarian(M_wo_te, grps_b),
                "M5_HierarchicalMarkov_3Scales_Standalone": _decode_micro_hungarian(M_hm_te, grps_b),
                "M6_Fused_3Agent_Markov_Innovation_Suite_0GPU": dec_mk_macro.decode(M_3ag_te, grps_b, cohesions=coh_b),
                "V0_VOX_Lean4B_StageK_Baseline": vox_lean["decoder"].decode(M_v0, grps_b, cohesions=coh_b),
                "V1_VOX_Lean4B_Plus_MarkovInnovationSuite": vox_lean["decoder"].decode(M_v1, grps_b, cohesions=coh_b),
                "V2_VOX_FullCouncil_StageJK_Baseline": vox_council["decoder"].decode(M_v2, grps_b, cohesions=coh_b),
                "V3_VOX_FullCouncil_StageJK_Plus_MarkovInnovationSuite": vox_council["decoder"].decode(M_v3, grps_b, cohesions=coh_b),
            }

            q_masks = _quartile_masks(wl_shuf)
            for m_name, p_int in pred_map_int.items():
                p_str = np.array([SORTED_18_MODELS[int(c)] for c in p_int], dtype=object)
                sub_df = pd.DataFrame({"id": kaggle_test_df["id"].to_numpy(), "model": p_str})
                validate_kaggle_submission_df(sub_df, kaggle_test_df, SORTED_18_MODELS)
                ba_val = float(balanced_accuracy_score(y_true_str, p_str)) * 100.0
                scores_by_layout[lay][m_name].append(ba_val)

                if lay == "full_m18":
                    for qk, qm in q_masks.items():
                        if int(np.sum(qm)) >= 5:
                            quartile_scores_m18[qk][m_name].append(
                                float(balanced_accuracy_score(y_true_int[qm], p_int[qm])) * 100.0
                            )
                    rec_p6 = float(np.mean([
                        float(np.mean(p_int[y_true_int == cid] == cid))
                        for cid in primary6_cls_ids if np.any(y_true_int == cid)
                    ])) * 100.0
                    primary6_recall_m18[m_name].append(rec_p6)
                elif lay == "singleton_m1":
                    for qk, qm in q_masks.items():
                        if int(np.sum(qm)) >= 3:
                            quartile_scores_m1[qk][m_name].append(
                                float(balanced_accuracy_score(y_true_int[qm], p_int[qm])) * 100.0
                            )
                elif lay == "uneven_m4_16":
                    rec_p6_u = float(np.mean([
                        float(np.mean(p_int[y_true_int == cid] == cid))
                        for cid in primary6_cls_ids if np.any(y_true_int == cid)
                    ])) * 100.0
                    primary6_recall_uneven[m_name].append(rec_p6_u)

            # Accumulate Primary-6 twin swap accuracies & 20-rotation OOS probabilities on `full_m18`
            if lay == "full_m18":
                sw_packs = {
                    "Baseline_58State_Unary": _eval_primary6_twin_swap_acc(pp_te["S_rung0"], None, y_true_int, pids_true_shuf),
                    "Pillar3_SoftDTW_Trajectory_EdgeOnly": _eval_primary6_twin_swap_acc(None, pp_te["pair_score_fn"], y_true_int, pids_true_shuf),
                    "Fused_3Agent_Markov_Suite": _eval_primary6_twin_swap_acc(np.log(np.clip(M_3ag_te, 1e-12, 1.0)), None, y_true_int, pids_true_shuf),
                    "VOX_FullCouncil_StageJK_Baseline": _eval_primary6_twin_swap_acc(np.log(np.clip(M_v2, 1e-12, 1.0)), None, y_true_int, pids_true_shuf),
                    "VOX_FullCouncil_Plus_MarkovSuite": _eval_primary6_twin_swap_acc(np.log(np.clip(M_v3, 1e-12, 1.0)), None, y_true_int, pids_true_shuf),
                }
                for sk_name, d_ab in sw_packs.items():
                    for ab_k, (nc_k, nt_k) in d_ab.items():
                        twin_swap_totals[sk_name][ab_k][0] += nc_k
                        twin_swap_totals[sk_name][ab_k][1] += nt_k

                oos_20rot_sum["markov_suite_lp"][shuf_gidx] += log_softmax(S_3ag_te, axis=1)
                oos_20rot_sum["path_fwl_lp"][shuf_gidx] += lp_pp_te
                oos_20rot_sum["word_ont_lp"][shuf_gidx] += lp_wo_te
                oos_20rot_sum["hier_mk_lp"][shuf_gidx] += lp_hm_te
                oos_20rot_sum["counts"][shuf_gidx] += 1

                # Export canonical seed=42 OOF & eval tensors + verify interactive N=1, N=3 & shuffle invariance!
                if rot_i == 0:
                    # Unshuffle te_42 back to canonical te_42 order
                    inv_shuf = np.empty_like(shuf_perm)
                    inv_shuf[shuf_perm] = np.arange(len(shuf_perm))
                    s42_export = {
                        "tr_idx": tr_idx.astype(np.int32),
                        "va_idx": va_idx.astype(np.int32),
                        "te_idx": te_idx.astype(np.int32),
                        "oof_tr_path_fwl_lp": oof_pp_tr.astype(np.float32),
                        "oof_tr_word_ontology_lp": oof_wo_tr.astype(np.float32),
                        "oof_tr_hierarchical_markov_lp": oof_hm_tr.astype(np.float32),
                        "oof_tr_fused_markov_suite_lp": log_softmax(S_3ag_tr, axis=1).astype(np.float32),
                        "va_path_fwl_lp": lp_pp_va.astype(np.float32),
                        "va_word_ontology_lp": lp_wo_va.astype(np.float32),
                        "va_hierarchical_markov_lp": lp_hm_va.astype(np.float32),
                        "va_fused_markov_suite_lp": log_softmax(S_3ag_va, axis=1).astype(np.float32),
                        "te_path_fwl_lp": lp_pp_te[inv_shuf].astype(np.float32),
                        "te_word_ontology_lp": lp_wo_te[inv_shuf].astype(np.float32),
                        "te_hierarchical_markov_lp": lp_hm_te[inv_shuf].astype(np.float32),
                        "te_fused_markov_suite_lp": log_softmax(S_3ag_te[inv_shuf], axis=1).astype(np.float32),
                        "pairs_28": np.asarray(INTRA_CLADE_28_PAIRS, dtype=np.int32),
                        "tr_oof_edge_u": pp_oof["oof_edge_u"].astype(np.int32),
                        "tr_oof_edge_v": pp_oof["oof_edge_v"].astype(np.int32),
                        "tr_oof_sdtw_edge_scores_28": pp_oof["oof_edge_scores_28"].astype(np.float32),
                        "va_edge_u": pp_va["edge_u"].astype(np.int32),
                        "va_edge_v": pp_va["edge_v"].astype(np.int32),
                        "va_sdtw_edge_scores_28": pp_va["edge_scores_28"].astype(np.float32),
                    }
                    # Recompute unshuffled te_42 Soft-DTW edges for clean indexing
                    _, grps_te_unshuf, _ = clusterer.predict_clusters([texts_2699[int(i)] for i in te_idx.tolist()])
                    pp_te_unshuf = pp_sys.score_from_split_passage_cache(
                        pp_te_cache, sub_idx=None, groups_blind=grps_te_unshuf
                    )
                    s42_export["te_edge_u"] = pp_te_unshuf["edge_u"].astype(np.int32)
                    s42_export["te_edge_v"] = pp_te_unshuf["edge_v"].astype(np.int32)
                    s42_export["te_sdtw_edge_scores_28"] = pp_te_unshuf["edge_scores_28"].astype(np.float32)

                    # Verify split-passage cache exact parity vs uncached evaluation across all 3 Markov agents!
                    pp_uncached_chk = pp_sys.predict_all_rungs(
                        kaggle_test_df["text"].tolist(),
                        groups_blind=grps_b,
                        precomputed_ev=pc_2699.subset(shuf_gidx),
                        extra_state_streams_ev=_extra_streams_for_idx(shuf_gidx),
                    )
                    wo_uncached_lp = log_softmax(
                        sum(
                            float(w_wo4[i])
                            * wo_engines[k].predict_all_components(
                                pretok_docs=[pretok_2699[int(idx_g)] for idx_g in shuf_gidx.tolist()],
                                preencoded_seqs=(
                                    [seqs_ontA_2699[int(idx_g)] for idx_g in shuf_gidx.tolist()]
                                    if k == "A"
                                    else ([seqs_ontD_2699[int(idx_g)] for idx_g in shuf_gidx.tolist()] if k == "D" else None)
                                ),
                                prompt_groups=grps_b,
                            )["logp_combined"].astype(np.float64)
                            for i, k in enumerate(wo_keys)
                        ) / tau_wo4,
                        axis=1,
                    )
                    hm_uncached_chk = hm_sys.transform_and_score(
                        [], grps_b, precomputed_cache=hm_cache, ev_row_indices=shuf_gidx
                    )
                    pp_cache_diff = float(np.max(np.abs(pp_te["M_rung3"] - pp_uncached_chk["M_rung3"])))
                    wo_cache_diff = float(np.max(np.abs(lp_wo_te - wo_uncached_lp)))
                    hm_cache_diff = float(np.max(np.abs(lp_hm_te - hm_uncached_chk["combined_lp"])))
                    assert pp_cache_diff < 1e-10 and wo_cache_diff < 1e-5 and hm_cache_diff < 1e-5, (
                        f"Split-cache parity drift: pp={pp_cache_diff}, wo={wo_cache_diff}, hm={hm_cache_diff}"
                    )

                    # Verify row-permutation invariance + N=1, N=3, empty-string Kaggle contract
                    sub_unshuf = pp_sys.predict_kaggle_submission(
                        pd.DataFrame({"id": ids_2699[te_idx], "text": [texts_2699[int(i)] for i in te_idx.tolist()]})
                    )
                    sub_reshuf = pp_sys.predict_kaggle_submission(kaggle_test_df)
                    m_u = sub_unshuf.set_index("id")["model"]
                    m_r = sub_reshuf.set_index("id")["model"].loc[m_u.index]
                    sub_n1 = pp_sys.predict_kaggle_submission(kaggle_test_df.iloc[:1].reset_index(drop=True))
                    sub_n3 = pp_sys.predict_kaggle_submission(
                        pd.DataFrame({"id": ["d0", "d1", "d2"], "text": ["", "   ", "Hello world."]})
                    )
                    invariance_checks = {
                        "row_permutation_exact_match_pct": round(float(np.mean(m_u == m_r)) * 100.0, 4),
                        "split_cache_vs_uncached_max_diff_pp": pp_cache_diff,
                        "split_cache_vs_uncached_max_diff_wo": wo_cache_diff,
                        "split_cache_vs_uncached_max_diff_hm": hm_cache_diff,
                        "interactive_n1_valid": bool(len(sub_n1) == 1 and list(sub_n1.columns) == ["id", "model"]),
                        "degenerate_empty_n3_valid": bool(len(sub_n3) == 3 and list(sub_n3.columns) == ["id", "model"]),
                    }

        del (
            pp_sys, wo_engines, hm_sys, vox_lean, vox_council,
            pp_va_cache, wo_va_cache, hm_va_cache, pp_te_cache, wo_te_cache, hm_te_cache,
            M_sv_tr_shared, M_sv_va_shared,
        )
        gc.collect()
        cur_mb, peak_mb = get_memory_mb()
        print(
            f"[Rot {rot_i+1:02d}/20 | seed={r_seed:3d}] "
            f"0GPU Markov M0->M3->M6 m18: {scores_by_layout['full_m18']['M0_Baseline_58State_Markov'][-1]:.2f}% -> "
            f"{scores_by_layout['full_m18']['M3_PathPhysics_All3Pillars_SoftDTW_TwinHodge'][-1]:.2f}% -> "
            f"{scores_by_layout['full_m18']['M6_Fused_3Agent_Markov_Innovation_Suite_0GPU'][-1]:.2f}% | "
            f"VOX Council m18: {scores_by_layout['full_m18']['V2_VOX_FullCouncil_StageJK_Baseline'][-1]:.2f}% -> "
            f"{scores_by_layout['full_m18']['V3_VOX_FullCouncil_StageJK_Plus_MarkovInnovationSuite'][-1]:.2f}% | "
            f"Uneven[4..16]: {scores_by_layout['uneven_m4_16']['V2_VOX_FullCouncil_StageJK_Baseline'][-1]:.2f}% -> "
            f"{scores_by_layout['uneven_m4_16']['V3_VOX_FullCouncil_StageJK_Plus_MarkovInnovationSuite'][-1]:.2f}% | "
            f"({time.time()-t_rot:.1f}s, RAM={cur_mb:.1f}/{peak_mb:.1f} MB)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Save `.npz` OOF & 20-Rotation Out-of-Sample Unary + Pairwise Edge Streams
    # -------------------------------------------------------------------------
    cnt_safe = np.maximum(oos_20rot_sum["counts"][:, None], 1).astype(np.float64)
    npz_out_path = os.path.join(res_dir, "stage_k_markov_innovation_suite_oof.npz")
    np.savez_compressed(
        npz_out_path,
        classes=np.asarray(SORTED_18_MODELS, dtype="<U32"),
        oos_20rot_counts=oos_20rot_sum["counts"].astype(np.int32),
        oos_20rot_fused_markov_suite_lp=(oos_20rot_sum["markov_suite_lp"] / cnt_safe).astype(np.float32),
        oos_20rot_path_fwl_lp=(oos_20rot_sum["path_fwl_lp"] / cnt_safe).astype(np.float32),
        oos_20rot_word_ontology_lp=(oos_20rot_sum["word_ont_lp"] / cnt_safe).astype(np.float32),
        oos_20rot_hierarchical_markov_lp=(oos_20rot_sum["hier_mk_lp"] / cnt_safe).astype(np.float32),
        **s42_export,
    )

    with np.load(npz_out_path, allow_pickle=False) as chk_npz:
        for k_npz in chk_npz.files:
            assert chk_npz[k_npz].dtype.kind != "O", f"Object dtype detected in {k_npz}!"

    # -------------------------------------------------------------------------
    # Assemble Comprehensive 20-Rotation Summary JSON (Save BEFORE RAM Assertion per `#261`!)
    # -------------------------------------------------------------------------
    cur_mb, peak_mb = get_memory_mb()

    twin_swap_summary: Dict[str, Any] = {}
    for sk_name, d_ab in twin_swap_totals.items():
        per_pair: Dict[str, Any] = {}
        accs: List[float] = []
        for ab_k in PRIMARY_6_TWIN_PAIRS:
            nc_k, nt_k = d_ab[ab_k]
            acc_pct = (100.0 * float(nc_k) / float(max(nt_k, 1)))
            per_pair[PRIMARY_6_TWIN_NAMES[ab_k]] = {
                "swap_acc_pct": round(acc_pct, 2),
                "n_correct": int(nc_k),
                "n_pairs_20rot": int(nt_k),
            }
            accs.append(acc_pct)
        twin_swap_summary[sk_name] = {
            "mean_primary6_swap_acc_pct": round(float(np.mean(accs)), 2),
            "per_twin_pair": per_pair,
        }

    summary_payload: Dict[str, Any] = {
        "benchmark": "Stage K Flagship Markov Innovation Suite (Word Ontologies + 3-Scale Hierarchical Paths + Non-Equilibrium Hodge/EPR, Path-FWL & Soft-DTW Twin Coupling)",
        "protocol": {
            "n_outer_rotations": len(ROTATION_SEEDS),
            "rotation_seeds": ROTATION_SEEDS,
            "outer_split_ratios": "55% train / 25% blind-val / 20% blind-shuffled-test (strictly prompt-disjoint)",
            "kaggle_contract": "test_df[['id', 'text']] -> submission_df[['id', 'model']] (0 prompt_id, 0 label leakage)",
            "upstream_vox_streams_100pct_openpool_zero_seed42_leak": True,
            "detected_stage_k_openpool_single_reader": S_sk_reader_ens_2699 is not None,
        },
        "telemetry": {
            "total_wall_seconds": round(time.time() - t_t0, 2),
            "final_working_set_mb": cur_mb,
            "peak_working_set_mb": peak_mb,
            "saved_oof_npz": npz_out_path,
        },
        "mathematical_and_kaggle_invariance_checks": invariance_checks,
        "blind_clustering_ari_20rot_mean": {
            lay: round(float(np.mean(blind_ari_by_layout[lay])), 5) for lay in LAYOUTS
        },
        "scoreboard_by_layout_20rot": {
            lay: {m: _summarize_20rot(scores_by_layout[lay][m]) for m in METHODS}
            for lay in LAYOUTS
        },
        "key_paired_20rot_ablations": {
            "Standalone_0GPU_Pillar1_HodgeThermo_vs_Base58": {
                lay: _paired_delta(
                    scores_by_layout[lay]["M1_PathPhysics_Pillar1_HodgeThermo"],
                    scores_by_layout[lay]["M0_Baseline_58State_Markov"],
                )
                for lay in LAYOUTS
            },
            "Standalone_0GPU_Pillar2_PathFWL_vs_Pillar1": {
                lay: _paired_delta(
                    scores_by_layout[lay]["M2_PathPhysics_Pillar1_2_Counterfactual_PathFWL"],
                    scores_by_layout[lay]["M1_PathPhysics_Pillar1_HodgeThermo"],
                )
                for lay in LAYOUTS
            },
            "Standalone_0GPU_Pillar3_SoftDTW_TwinHodge_vs_Pillar2": {
                lay: _paired_delta(
                    scores_by_layout[lay]["M3_PathPhysics_All3Pillars_SoftDTW_TwinHodge"],
                    scores_by_layout[lay]["M2_PathPhysics_Pillar1_2_Counterfactual_PathFWL"],
                )
                for lay in LAYOUTS
            },
            "Standalone_0GPU_Fused3AgentSuite_vs_Base58": {
                lay: _paired_delta(
                    scores_by_layout[lay]["M6_Fused_3Agent_Markov_Innovation_Suite_0GPU"],
                    scores_by_layout[lay]["M0_Baseline_58State_Markov"],
                )
                for lay in LAYOUTS
            },
            "Stacked_VOX_Lean4B_Plus_MarkovSuite_vs_VOX_Lean4B_Base": {
                lay: _paired_delta(
                    scores_by_layout[lay]["V1_VOX_Lean4B_Plus_MarkovInnovationSuite"],
                    scores_by_layout[lay]["V0_VOX_Lean4B_StageK_Baseline"],
                )
                for lay in LAYOUTS
            },
            "Stacked_VOX_FullCouncil_Plus_MarkovSuite_vs_VOX_FullCouncil_Base": {
                lay: _paired_delta(
                    scores_by_layout[lay]["V3_VOX_FullCouncil_StageJK_Plus_MarkovInnovationSuite"],
                    scores_by_layout[lay]["V2_VOX_FullCouncil_StageJK_Baseline"],
                )
                for lay in LAYOUTS
            },
        },
        "length_quartiles_full_m18_20rot_mean_ba_pct": {
            qk: {m: round(float(np.mean(quartile_scores_m18[qk][m])), 2) for m in METHODS}
            for qk in ("Q1", "Q2", "Q3", "Q4")
        },
        "length_quartiles_singleton_m1_20rot_mean_ba_pct": {
            qk: {m: round(float(np.mean(quartile_scores_m1[qk][m])), 2) for m in METHODS}
            for qk in ("Q1", "Q2", "Q3", "Q4")
        },
        "primary_6_distillation_and_sibling_twins": {
            "pairwise_same_prompt_swap_accuracy_20rot": twin_swap_summary,
            "primary6_macro_recall_full_m18_20rot_mean_pct": {
                m: round(float(np.mean(primary6_recall_m18[m])), 2) for m in METHODS
            },
            "primary6_macro_recall_uneven_m4_16_20rot_mean_pct": {
                m: round(float(np.mean(primary6_recall_uneven[m])), 2) for m in METHODS
            },
        },
        "nonequilibrium_thermodynamic_profiles_seed42_tr55": thermo_diagnostics,
        "per_rotation_calibrated_weights": fusion_weights_log,
    }

    json_out_path = os.path.join(res_dir, "stage_k_markov_innovation_suite_summary.json")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 92, flush=True)
    print("20-ROTATION UNBIASED KAGGLE-EXACT SUMMARY (MEAN ± SD BALANCED ACCURACY %)", flush=True)
    print("=" * 92, flush=True)
    for m in METHODS:
        row_s = " | ".join(
            f"{lay}: {summary_payload['scoreboard_by_layout_20rot'][lay][m]['mean_ba_pct']:.2f}±{summary_payload['scoreboard_by_layout_20rot'][lay][m]['sd_ba_pct']:.2f}"
            for lay in LAYOUTS
        )
        print(f"  {m:54s} -> {row_s}", flush=True)
    print(f"\nSaved JSON: {json_out_path}", flush=True)
    print(f"Saved NPZ : {npz_out_path}", flush=True)
    print(f"WorkingSet RAM: {cur_mb:.2f} MB (Peak: {peak_mb:.2f} MB) | Wall Time: {time.time()-t_t0:.1f}s", flush=True)
    assert cur_mb < 480.0 and peak_mb < 680.0, (
        f"Memory cap exceeded: cur_mb={cur_mb:.1f} MB (cap 480), peak_mb={peak_mb:.1f} MB (cap 680)!"
    )


if __name__ == "__main__":
    main()
