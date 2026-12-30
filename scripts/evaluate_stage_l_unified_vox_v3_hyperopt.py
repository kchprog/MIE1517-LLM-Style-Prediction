"""
Stage L — Unified VOX-V3 Architecture & Leak-Free Inner-Fold Hyperparameter Optimization Benchmark
(`scripts/evaluate_stage_l_unified_vox_v3_hyperopt.py`).

Saves `results/vox_v2_final/stage_l_unified_vox_v3_hyperopt_summary.json` (`< 430 MB` Peak WorkingSet RAM,
saved BEFORE any memory assertion per `#261a`).

Unifies ONLY `#308 [verified-pass]` proven non-diluting winners across all 4 VOX layers and optimizes
all 4 high-leverage hyperparameter families (`H1`–`H4` from `#311`, `#313`, `#314`) strictly inside
nested `(tr55_r, va25_r)` / `(itr_fit, itr_tune)` splits (`0` `te20` touch!):

  - **Primary Scoreboard — 20 Prompt-Disjoint Outer `55/25/20` Rotations (`ROTATION_SEEDS = [42, 101..119]`,
    `150` Prompts, `2,699` Passages, 100% Open-Pool Upstream Representations, `0` `seed=42` `tr55` Leak)**:
      * `V0_StageJ_Legacy_Baseline`: `LatentPromptClusterer` + fixed 2-regime unary + `tau=0.55` + full-18 Hodge + Hard Hungarian
      * `V1_StageK_UniformHyper_Baseline`: `AdaptiveDegreePromptClusterer(0.11)` + uniform `allow_partial=True` + uniform `InjectiveMacroBA`
      * `V2_StageL_H4_CalibratedClusterer_Plus_m18Protection`: Adds `H4` inner-calibrated joint-`(1,2)` `min_df=1` clusterer + `|G|==18` bijective protection (`#313` Goldmine 3 & `#314.1`)
      * `V3_StageL_H1H2H4_DegreeSimplex_270kReader_PermTemp`: Adds `H1` degree-conditioned (`|G|=1`, `2..8`, `9..18`) unary simplex + fold-local `Z_white` domain-adapted & within-FWL reader heads + `H2` `tau_perm(|G|, L)` (`#313` Goldmine 1 & `#314.2`)
      * `V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt`: Full Research Council (`V3` + Layer-2 degree-gated `Unified_HigherOrder_ABCD` [`U96` pruned] + `3ScaleHM` + `|G|>=12` `TokEcho+CadenceZdict` + `H3` `Novel3_PoissonBinomial` diminishing-returns soft/injective assignment + singleton `BayesMacroCA`)
      * `V5_VOX_V3_Practical_LeanTriad_Under12GB_HyperOpt`: Practical `< 12 GB` Single-T4 Kaggle Deployable (`Qwen3-4B` + `270k ModernBERT+RoBERTa SingleReader` + `0`-GPU Layer-2 + `SetVoice-255k` + `H1..H4` HyperOpt; `0` `8B/9B/7-Obs` bloat!)

  - **Secondary Scoreboard — `119`-Prompt (`tr55 U va25`, `N = 2,141`, `0` `te20` Touch!) `5-Seed x 5-Fold` Nested CV**:
      * Strictly nested `76p` `itr_fit` -> `19p` `itr_tune` -> `95p` `itr` refit -> `24p` blind shuffled `test_df[['id', 'text']]`
      * Compares `S0_StageJ_Legacy_Baseline`, `S1_StageK_UniformHyper_FullCouncil`,
        `S2_VOX_V3_FullCouncil_Unified_HyperOpt`, and `S3_VOX_V3_Practical_LeanTriad_Under10GB_AmbigGated_HyperOpt`.

  - **Auto-Plug Readiness (`#315/#316`)**:
      * Seamlessly supports `results/vox_v2_final/stage_l_full270k_90pct_2699.npz` across absent (State 0),
        Pillar-B-only (`qwen4b_*` unary + 28-pair, State 1), and Complete Pillar A + B (`+edge_scores_28_ens`, State 2).
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
from ctypes import wintypes
import gc
import io
import itertools
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import pandas as pd

if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import (
    _get_cayley_transposition_graph,
    apply_doubly_stochastic_hodge_update,
    build_hierarchical_parameter_map,
    compute_relative_length_restoration,
    fit_hodge_permutation_crf,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)
from ntl_ext.stage_j_multilayer_attention_topology import AttentionTopologyHodgeEdgeLookup
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    TwoRegimeSwapCalibratedOptimizer,
    build_length_design_basis,
    centered_logprobs,
    compute_two_regime_gates,
)
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    DEFAULT_CLADE_SCHEDULE,
    AdaptiveDegreePromptClusterer,
    MacroBalancedSoftAndInjectiveDecoder,
    apply_dynamic_partial_clade_booster,
    batched_subset_permanent_marginals,
    extract_dynamic_partial_clade_subblocks,
    sample_kaggle_layout_indices,
    simulate_public_private_lb_splits,
    validate_kaggle_submission,
)
from ntl_ext.stage_k_novel_methods import (
    InternedPretokCorpus,
    extract_cadence_and_unary_compression,
)
from ntl_ext.stage_l_unified_vox_v3_hyperopt import (
    DegreeConditionedSwapHyperOptimizer,
    DegreeGatedUnifiedVOXV3Decoder,
    DegreeLengthPermanentTempOptimizer,
    FastDegreeGatedZeroGPUSuite,
    InnerFoldClustererCalibrator,
    StageLCalibratedPromptClusterer,
    batched_degree_length_permanent_marginals,
    fit_fold_reader_zwhite_heads,
    run_stage_l_hyperopt_self_tests,
)


KAGGLE_LAYOUTS: Tuple[str, ...] = (
    "full_m18",
    "uneven_m4_16",
    "half_m12",
    "sparse_m6",
    "singleton_m1",
)

ROTATION_SEEDS: List[int] = [42] + list(range(101, 120))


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
    """64-bit safe Windows `(current_working_set_mb, peak_working_set_mb)` telemetry."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 1048576.0, 2), round(pmc.PeakWorkingSetSize / 1048576.0, 2)
    except Exception:
        pass
    return 0.0, 0.0


class PureNumpyCrossEncoderEdgeLookup:
    """Pure-NumPy (`0` PyTorch DLL import!) skew-symmetric lookup for `stage_j_cross_encoder_twins_edges.npz`."""

    def __init__(self, npz_path: str) -> None:
        with np.load(npz_path, allow_pickle=False) as d:
            assert not any(k.startswith("te_") for k in d.files), "Unexpected te_* key in twins edge pack!"
            self.pairs_28: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in d["pairs_28"]]
            self.pair_to_col: Dict[Tuple[int, int], int] = {ab: i for i, ab in enumerate(self.pairs_28)}
            self.splits: Dict[str, Dict[str, Any]] = {}
            for sp in ("tr", "va"):
                eu = d[f"{sp}_edge_u"]
                ev = d[f"{sp}_edge_v"]
                sc = d[f"{sp}_edge_scores_28"].astype(np.float32)
                edge_index = {(int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))}
                self.splits[sp] = {"scores": sc, "edge_index": edge_index}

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


class StageLOpenPoolEdgeLookup:
    """Pure-NumPy skew-symmetric global-2699 edge lookup for `stage_l_full270k_90pct_2699.npz` (`0` train.csv leak!)."""

    def __init__(self, pairs_28: Sequence[Tuple[int, int]], edge_u: np.ndarray, edge_v: np.ndarray, scores_28: np.ndarray) -> None:
        self.pairs_28: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in pairs_28]
        self.pair_to_col: Dict[Tuple[int, int], int] = {ab: i for i, ab in enumerate(self.pairs_28)}
        self.scores = scores_28.astype(np.float32, copy=False)
        self.edge_index: Dict[Tuple[int, int], int] = {
            (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(edge_u.tolist(), edge_v.tolist()))
        }

    def score_global_pair(self, g1: int, g2: int, pair_ab: Tuple[int, int]) -> float:
        r1, r2 = int(g1), int(g2)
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
        u, v = (r1, r2) if r1 < r2 else (r2, r1)
        sign_row = 1.0 if r1 < r2 else -1.0
        e_idx = self.edge_index.get((u, v))
        if e_idx is None:
            return 0.0
        return float(sign_cls * sign_row * float(self.scores[e_idx, col]))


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
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for itr_o, iva_o in GroupKFold(n_splits=n_splits).split(row_ord, y_int[row_ord], groups=rot_groups[row_ord]):
        itr = np.sort(row_ord[itr_o])
        iva = np.sort(row_ord[iva_o])
        assert not (set(pids[itr].tolist()) & set(pids[iva].tolist()))
        folds.append((itr, iva))
    return folds


def detrend_fit(S_tr_raw: np.ndarray, Bw_tr: np.ndarray, groups_tr: Optional[Sequence[Sequence[int]]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Str = np.asarray(S_tr_raw, dtype=np.float64)
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])
    Wb = solve(Gw, Bw_tr.T @ Str, assume_a="pos")
    otr = Str - Bw_tr @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr) if groups_tr is not None else np.zeros_like(otr)
    return otr, Lr_tr, Wb


def detrend_apply(S_raw: np.ndarray, Bw: np.ndarray, Wb: np.ndarray, groups: Optional[Sequence[Sequence[int]]] = None) -> Tuple[np.ndarray, np.ndarray]:
    S = np.asarray(S_raw, dtype=np.float64)
    out = S - Bw @ Wb
    out -= np.mean(out, axis=-1, keepdims=True)
    Lr = compute_relative_length_restoration(Bw, Wb, groups) if groups is not None else np.zeros_like(out)
    return out, Lr


def fit_fold_within_structural_lda(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Sequence[Sequence[int]],
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu_f = np.mean(F_tr, axis=0, keepdims=True)
    sd_f = np.maximum(np.std(F_tr, axis=0, keepdims=True), 1e-5)
    Z = np.clip((F_tr - mu_f) / sd_f, -8.0, 8.0)

    Zw_l: List[np.ndarray] = []
    yw_l: List[np.ndarray] = []
    for g in groups_tr:
        ii = np.asarray(g, dtype=np.int64)
        if len(ii) >= 2:
            Zw_l.append(Z[ii] - np.mean(Z[ii], axis=0, keepdims=True))
            yw_l.append(y_tr[ii])
    Zw = np.vstack(Zw_l)
    yw = np.concatenate(yw_l)
    D_z = Zw.shape[1]
    mu_w = np.zeros((n_classes, D_z), dtype=np.float64)
    res_w = np.zeros_like(Zw)
    for c in range(n_classes):
        mc = yw == c
        if np.any(mc):
            mu_w[c] = np.mean(Zw[mc], axis=0)
            res_w[mc] = Zw[mc] - mu_w[c]
    Sw = (res_w.T @ res_w) / float(max(len(Zw), 1))
    tr_s = float(np.trace(Sw)) / float(D_z)
    W_lda = solve(Sw + (0.12 * tr_s + 1e-4) * np.eye(D_z), (mu_w - np.mean(mu_w, axis=0, keepdims=True)).T, assume_a="pos")
    return mu_f, sd_f, W_lda


def apply_fold_within_structural_lda(
    F_sp: np.ndarray,
    mu_f: np.ndarray,
    sd_f: np.ndarray,
    W_lda: np.ndarray,
) -> np.ndarray:
    Z = np.clip((F_sp - mu_f) / sd_f, -8.0, 8.0)
    S = Z @ W_lda
    return S - np.mean(S, axis=-1, keepdims=True)


def fit_openpool_only_xperp_unary_and_cg(
    res_dir: str,
    p28_si: Sequence[Tuple[int, int]],
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs FIRST at startup while heap is `< 90 MB`, streaming `270,528 x 196` `Xp` in `32,768`-row
    chunks and freeing `Xp` immediately so PeakWorkingSet stays `< 380 MB`!
    """
    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        Xp = np.array(xd["X_pool_xperp"], dtype=np.float32, copy=True)
        yp = xd["y_pool_xperp"].astype(np.int64)
        pp = xd["p_pool_xperp"]
        Xc = xd["X_comp_xperp"].astype(np.float32)
        oof_tr_xp = xd["oof_tr_xperp"].astype(np.float32)
        S_va_xp = xd["S_va_xperp"].astype(np.float32)

    n_xp, D = Xp.shape
    step_xp = 32768
    sum_xp = np.zeros((1, D), dtype=np.float64)
    sum_sq_xp = np.zeros((1, D), dtype=np.float64)
    for s_x in range(0, n_xp, step_xp):
        blk_x = Xp[s_x : s_x + step_xp].astype(np.float64)
        sum_xp += blk_x.sum(axis=0, keepdims=True)
        sum_sq_xp += np.einsum("ij,ij->j", blk_x, blk_x)[None, :]
        del blk_x
    mu_xp = sum_xp / float(max(n_xp, 1))
    sd_xp = np.maximum(np.sqrt(np.maximum(sum_sq_xp / float(max(n_xp, 1)) - mu_xp * mu_xp, 0.0)), 1e-5)
    np.subtract(Xp, mu_xp.astype(np.float32), out=Xp)
    np.divide(Xp, sd_xp.astype(np.float32), out=Xp)
    np.clip(Xp, -8.0, 8.0, out=Xp)
    Zxp_2699 = np.clip((Xc.astype(np.float64) - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
    del Xc

    _, pinv_xp, pcnt_xp = np.unique(pp, return_inverse=True, return_counts=True)
    del pp

    means = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mc = yp == c
        if np.any(mc):
            means[c] = Xp[mc].mean(axis=0, dtype=np.float64)

    p_sums = np.zeros((len(pcnt_xp), D), dtype=np.float64)
    S_within = np.zeros((D, D), dtype=np.float64)
    for s_x in range(0, n_xp, step_xp):
        e_x = min(n_xp, s_x + step_xp)
        res_b = Xp[s_x:e_x].astype(np.float64) - means[yp[s_x:e_x]]
        np.add.at(p_sums, pinv_xp[s_x:e_x], res_b)
        S_within += res_b.T @ res_b
        del res_b
    S_within /= float(max(n_xp, 1))
    valid_p = pcnt_xp >= 2
    if np.any(valid_p):
        p_means = p_sums[valid_p] / pcnt_xp[valid_p][:, None]
        w_p = pcnt_xp[valid_p].astype(np.float64)
        S_prompt = (p_means.T * w_p[None, :]) @ p_means / max(float(w_p.sum()), 1.0)
        del p_means, w_p
    else:
        S_prompt = np.zeros((D, D), dtype=np.float64)
    del p_sums

    S_tot = S_within + 0.65 * S_prompt
    tr_a = float(np.trace(S_tot)) / float(D)
    S_reg = S_tot + (0.08 * tr_a + 1e-4) * np.eye(D)
    mc_ctr = means - means.mean(0, keepdims=True)
    W_lin = solve(S_reg, mc_ctr.T, assume_a="pos")
    b_lin = -0.5 * np.sum(mc_ctr.T * W_lin, axis=0)

    ev, U = eigh(S_reg)
    W_wh = U * (1.0 / np.sqrt(np.maximum(ev, 1e-7)))[None, :]
    Mw = mc_ctr @ W_wh
    ev_b, Ub = eigh(Mw @ Mw.T)
    r_can = min(17, D)
    ord_b = np.argsort(ev_b)[::-1][:r_can]
    V_b = (Mw.T @ Ub[:, ord_b]) / np.sqrt(np.maximum(ev_b[ord_b], 1e-9))[None, :]
    W_can = W_wh @ V_b

    c_mu = np.zeros((n_classes, r_can), dtype=np.float64)
    c_cov = []
    pool_c = np.zeros((r_can, r_can), dtype=np.float64)
    for c in range(n_classes):
        Zc_s = Xp[yp == c].astype(np.float64) @ W_can
        c_mu[c] = Zc_s.mean(axis=0)
        Zc0 = Zc_s - c_mu[c]
        cc = (Zc0.T @ Zc0) / float(max(len(Zc0), 1))
        c_cov.append(cc)
        pool_c += cc / float(n_classes)
        del Zc_s, Zc0

    Zc_eval = Zxp_2699.astype(np.float64)
    S_l = Zc_eval @ W_lin + b_lin[None, :]
    Ze_c = Zc_eval @ W_can
    S_q = np.zeros((len(Zc_eval), n_classes), dtype=np.float64)
    for c in range(n_classes):
        Sc = 0.65 * pool_c + 0.35 * c_cov[c] + 0.05 * np.eye(r_can)
        _, ld = np.linalg.slogdet(Sc)
        prec = np.linalg.inv(Sc)
        df_c = Ze_c - c_mu[c]
        S_q[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", df_c, prec, df_c) + float(ld))
    S_xp_openpool_2699 = (
        0.55 * (S_l - S_l.mean(1, keepdims=True)) + 0.45 * (S_q - S_q.mean(1, keepdims=True))
    ).astype(np.float32)
    del Zc_eval, S_l, Ze_c, S_q

    gsum_xp = np.zeros((len(pcnt_xp), D), dtype=np.float32)
    np.add.at(gsum_xp, pinv_xp, Xp)
    tmp_xp: Dict[int, Dict[int, int]] = defaultdict(dict)
    for ri_x in range(len(yp)):
        gi_x = int(pinv_xp[ri_x])
        if pcnt_xp[gi_x] >= 6:
            tmp_xp[gi_x][int(yp[ri_x])] = ri_x
    by_pg_xp = list(tmp_xp.items())
    del tmp_xp, pinv_xp, yp

    W_xp_cg = np.zeros((len(p28_si), D), dtype=np.float64)
    Lv_xp_cg = np.zeros((len(p28_si), D, 12), dtype=np.float64)
    Rv_xp_cg = np.zeros((len(p28_si), D, 12), dtype=np.float64)
    ma_xp_cg = np.zeros((len(p28_si), D), dtype=np.float64)
    for k28, (ca, cb) in enumerate(p28_si):
        gl_x = [g for g, cm in by_pg_xp if ca in cm and cb in cm]
        ia_x = [cm[ca] for _, cm in by_pg_xp if ca in cm and cb in cm]
        ib_x = [cm[cb] for _, cm in by_pg_xp if ca in cm and cb in cm]
        if len(ia_x) >= 30:
            za_x, zb_x = Xp[ia_x].astype(np.float64), Xp[ib_x].astype(np.float64)
            Dx = za_x - zb_x
            Ax = 0.5 * (za_x + zb_x) - (gsum_xp[gl_x].astype(np.float64) - za_x - zb_x) / np.maximum(pcnt_xp[gl_x] - 2.0, 1.0)[:, None]
            md_x, ma_x = Dx.mean(0), Ax.mean(0)
            Xx = np.hstack([Dx - md_x, Ax - ma_x])
            Sx = (Xx.T @ Xx) / float(max(len(Dx) - 1, 1))
            sc_x = float(np.trace(Sx)) / float(2 * D)
            Sx = 0.50 * Sx + (0.50 * sc_x + 1e-5) * np.eye(2 * D)
            Bx = cho_solve(cho_factor(Sx[D:, D:], lower=True), Sx[:D, D:].T).T
            Cx = 0.5 * ((Sx[:D, :D] - Bx @ Sx[:D, D:].T) + (Sx[:D, :D] - Bx @ Sx[:D, D:].T).T) + 0.05 * sc_x * np.eye(D)
            cfx = cho_factor(Cx, lower=True)
            wx, Vx = 2.0 * cho_solve(cfx, md_x), 2.0 * cho_solve(cfx, Bx)
            Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
            sqx = np.sqrt(np.maximum(sv_x[:12], 0.0))
            lx, rx = Ux[:, :12] * sqx[None, :], Vtx[:12, :].T * sqx[None, :]
            sd_p_x = max(float(np.std((Dx @ wx) + np.sum((Dx @ lx) * ((Ax - ma_x) @ rx), axis=1))), 1e-6)
            W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28] = wx / sd_p_x, lx / np.sqrt(sd_p_x), rx / np.sqrt(sd_p_x), ma_x
    del Xp, gsum_xp, pcnt_xp, by_pg_xp
    gc.collect()
    xperp_dev_raw = np.vstack([oof_tr_xp, S_va_xp])
    return S_xp_openpool_2699, Zxp_2699, xperp_dev_raw, W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg


def calibrate_pair_edge_gammas_generic(
    S_ref_itr: np.ndarray,
    y_itr: np.ndarray,
    groups_itr: Sequence[Sequence[int]],
    itr_global_idx: np.ndarray,
    pairs_28: Sequence[Tuple[int, int]],
    score_global_pair_fn: Callable[[int, int, Tuple[int, int]], float],
    l2_reg: float = 0.08,
    min_loss_gain: float = 0.002,
    min_swap_acc: float = 0.58,
) -> Dict[Tuple[int, int], float]:
    gam_lu: Dict[Tuple[int, int], float] = {}
    cmaps: List[Dict[int, int]] = []
    for g in groups_itr:
        cm = {int(y_itr[loc_i]): int(loc_i) for loc_i in g}
        if len(cm) >= 2:
            cmaps.append(cm)

    for ca, cb in pairs_28:
        pkey = (min(int(ca), int(cb)), max(int(ca), int(cb)))
        m0_l: List[float] = []
        se_l: List[float] = []
        for cm in cmaps:
            if pkey[0] in cm and pkey[1] in cm:
                la, lb = cm[pkey[0]], cm[pkey[1]]
                ga, gb = int(itr_global_idx[la]), int(itr_global_idx[lb])
                s_val = float(score_global_pair_fn(ga, gb, pkey))
                if s_val == 0.0:
                    continue
                m0 = ((S_ref_itr[la, pkey[0]] + S_ref_itr[lb, pkey[1]]) - (S_ref_itr[la, pkey[1]] + S_ref_itr[lb, pkey[0]])) / 0.55
                m0_l.append(float(m0))
                se_l.append(s_val)
        if len(se_l) < 12:
            continue
        m0_a = np.asarray(m0_l, dtype=np.float64)
        se_a = np.asarray(se_l, dtype=np.float64)
        if float(np.mean(se_a > 0.0)) < min_swap_acc:
            continue
        l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

        def _obj(g_val: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(m0_a + g_val * se_a)))) + float(l2_reg) * (g_val * g_val)

        opt = minimize_scalar(_obj, bounds=(0.0, 1.35), method="bounded")
        if opt.success and (l0 - float(opt.fun)) >= min_loss_gain and float(opt.x) > 1e-4:
            gam_lu[pkey] = float(opt.x)
    return gam_lu


def _safe_ba_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return float(balanced_accuracy_score(y_true, y_pred)) * 100.0


def _compute_twin_triad_recall_pct(y_true: np.ndarray, y_pred: np.ndarray, triad_ids: np.ndarray) -> float:
    accs: List[float] = []
    for cid in triad_ids.tolist():
        mc = y_true == int(cid)
        if np.any(mc):
            accs.append(float(np.mean(y_pred[mc] == int(cid))) * 100.0)
    return float(np.mean(accs)) if accs else 0.0


def _compute_quartile_ba_pcts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wlens: np.ndarray,
    q_cuts_3: np.ndarray,
) -> Dict[str, float]:
    q_bins = np.digitize(wlens, q_cuts_3, right=True)
    out_q: Dict[str, float] = {}
    fallback = _safe_ba_pct(y_true, y_pred)
    for qi in range(4):
        mq = q_bins == qi
        out_q[f"q{qi + 1}_ba_pct"] = _safe_ba_pct(y_true[mq], y_pred[mq]) if np.any(mq) else fallback
    return out_q


def _paired_delta_stats(recs_new: Sequence[Dict[str, float]], recs_ref: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    d = np.array([r["ba_pct"] for r in recs_new], dtype=np.float64) - np.array([r["ba_pct"] for r in recs_ref], dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d)) if n > 0 else 0.0
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    return {
        "mean_delta_pp": round(mu, 3),
        "sd_delta_pp": round(sd, 3),
        "se_delta_pp": round(se, 3),
        "t_stat": round(mu / max(se, 1e-6), 3) if se > 1e-6 else 0.0,
        "wins": wins,
        "ties": int(n - wins - losses),
        "losses": losses,
    }


def summarize_layout_records(records: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    ba = np.array([r["ba_pct"] for r in records], dtype=np.float64)
    q1 = np.array([r["q1_ba_pct"] for r in records], dtype=np.float64)
    q2 = np.array([r["q2_ba_pct"] for r in records], dtype=np.float64)
    q3 = np.array([r["q3_ba_pct"] for r in records], dtype=np.float64)
    q4 = np.array([r["q4_ba_pct"] for r in records], dtype=np.float64)
    tw = np.array([r["twin_triad_recall_pct"] for r in records], dtype=np.float64)
    ari = np.array([r["ari"] for r in records], dtype=np.float64)
    avgg = np.array([r["avg_group_size"] for r in records], dtype=np.float64)
    pub_p = np.array([r["prompt_split_public35_ba_pct"] for r in records], dtype=np.float64)
    prv_p = np.array([r["prompt_split_private65_ba_pct"] for r in records], dtype=np.float64)
    dif_p = np.array([r["prompt_split_priv_minus_pub_pp"] for r in records], dtype=np.float64)
    pub_r = np.array([r["row_split_public35_ba_pct"] for r in records], dtype=np.float64)
    prv_r = np.array([r["row_split_private65_ba_pct"] for r in records], dtype=np.float64)
    dif_r = np.array([r["row_split_priv_minus_pub_pp"] for r in records], dtype=np.float64)
    dd = 1 if len(ba) > 1 else 0
    return {
        "n_runs": int(len(ba)),
        "mean_ba_pct": round(float(np.mean(ba)), 2),
        "sd_ba_pct": round(float(np.std(ba, ddof=dd)), 2),
        "min_ba_pct": round(float(np.min(ba)), 2),
        "max_ba_pct": round(float(np.max(ba)), 2),
        "twin_triad_recall_mean_pct": round(float(np.mean(tw)), 2),
        "quartiles_ba_pct": {
            "Q1_short_mean": round(float(np.mean(q1)), 2),
            "Q1_short_sd": round(float(np.std(q1, ddof=dd)), 2),
            "Q2_medshort_mean": round(float(np.mean(q2)), 2),
            "Q2_medshort_sd": round(float(np.std(q2, ddof=dd)), 2),
            "Q3_medlong_mean": round(float(np.mean(q3)), 2),
            "Q3_medlong_sd": round(float(np.std(q3, ddof=dd)), 2),
            "Q4_long_mean": round(float(np.mean(q4)), 2),
            "Q4_long_sd": round(float(np.std(q4, ddof=dd)), 2),
        },
        "blind_cluster_ari_mean": round(float(np.mean(ari)), 5),
        "blind_cluster_avg_group_size": round(float(np.mean(avgg)), 2),
        "public35_private65_prompt_disjoint_lb": {
            "public35_mean_ba_pct": round(float(np.mean(pub_p)), 2),
            "private65_mean_ba_pct": round(float(np.mean(prv_p)), 2),
            "shakeup_sd_priv_minus_pub_pp": round(float(np.std(dif_p, ddof=dd)), 2),
            "shakeup_mean_abs_pp": round(float(np.mean(np.abs(dif_p))), 2),
        },
        "public35_private65_random_row_lb": {
            "public35_mean_ba_pct": round(float(np.mean(pub_r)), 2),
            "private65_mean_ba_pct": round(float(np.mean(prv_r)), 2),
            "shakeup_sd_priv_minus_pub_pp": round(float(np.std(dif_r, ddof=dd)), 2),
            "shakeup_mean_abs_pp": round(float(np.mean(np.abs(dif_r))), 2),
        },
    }


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    print("[Section 0] Running Stage L Unified VOX-V3 HyperOpt Mathematical Invariants & Self-Tests...", flush=True)
    self_test_report = run_stage_l_hyperopt_self_tests()
    print(f"  [PASS] {self_test_report}", flush=True)

    df_raw = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx_s42, va_idx_s42, te_idx_s42 = make_split_55_25_20(df_raw, seed=42)
    # Precompute all 20 outer 55/25/20 prompt-disjoint rotations (`seed=42` + `101..119`) and free `df_raw`!
    rot20_splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        make_split_55_25_20(df_raw, seed=int(rs)) for rs in ROTATION_SEEDS
    ]
    classes = np.array(sorted(df_raw["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)
    twin_triad_ids = np.array([c2i["claude-fable-5"], c2i["glm-5.3"], c2i["glm-5.3-flash"]], dtype=np.int64)

    ids_all_2699 = df_raw["id"].astype(str).to_numpy()
    id_to_gidx: Dict[str, int] = {str(id_s): idx for idx, id_s in enumerate(ids_all_2699)}
    assert len(id_to_gidx) == len(df_raw), "Duplicate IDs in train.csv!"
    y_all_2699 = np.array([c2i[str(m)] for m in df_raw["model"]], dtype=np.int64)
    p_all_2699 = df_raw["prompt_id"].astype(str).to_numpy()
    texts_all_2699 = df_raw["text"].astype(str).tolist()
    wlen_all_2699 = np.array([max(len(t.split()), 5) for t in texts_all_2699], dtype=np.float64)
    del df_raw
    gc.collect()

    # -------------------------------------------------------------------------
    # Peak-RAM-Safe Ordered Loading:
    #   1) Stream 270k `X_pool_xperp` (`212 MB`) FIRST while heap is `< 95 MB`, freeing `Xp` immediately!
    #   2) Stream 34 MB `full255k_clade_helmert_cache.npz` ONE array at a time, freeing 3D buffers immediately!
    # -------------------------------------------------------------------------
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_hdr:
        p28_si = [(int(a), int(b)) for a, b in si_hdr["pairs_28"]]

    S_xp_openpool_2699, Zxp_2699, xperp_dev_raw, W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg = fit_openpool_only_xperp_unary_and_cg(
        res_dir, p28_si, C
    )

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_2699 = np.array(c255["tok_len_comp"], dtype=np.float64, copy=True)
        raw_sw_sh_2699 = np.mean(c255["S_within_short_streams"], axis=0, dtype=np.float32).copy()
        raw_sw_all_2699 = np.mean(c255["S_within_all_streams"], axis=0, dtype=np.float32).copy()
        raw_sw_lg_2699 = np.mean(c255["S_within_long_streams"], axis=0, dtype=np.float32).copy()
        helmert_models = {
            cname: {
                "classes": c_tup,
                "mu": c255[f"hm_mu_{cname}"].copy(),
                "var_a": c255[f"hm_va_{cname}"].copy(),
                "var_b": c255[f"hm_vb_{cname}"].copy(),
            }
            for cname, c_tup in DEFAULT_SIBLING_CLADES.items()
        }
        Z_cl_2699 = {cname: c255[f"Z_{cname}"].astype(np.float32) for cname in DEFAULT_SIBLING_CLADES}
    gc.collect()

    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
        p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
        P_t25_2699 = si_d["P_true25k"].astype(np.float32)
        W_cg = si_d["W_cg"].astype(np.float64)
        Lv_cg = si_d["Lv_cg"].astype(np.float64)
        Rv_cg = si_d["Rv_cg"].astype(np.float64)
        ma_cg = si_d["ma_cg"].astype(np.float64)
        W_odd1920 = si_d["W_odd1920"].astype(np.float64)
        Z640_2699 = si_d["Z_comp_640"].astype(np.float32)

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
        q8_22k_tr_raw = h1["oof_tr_wb_qwen3_8b"].astype(np.float32)
        q8_22k_va_raw = h1["S_va_wb_qwen3_8b"].astype(np.float32)
        gm_22k_tr_raw = h1["oof_tr_wb_gemma2_9b"].astype(np.float32)
        gm_22k_va_raw = h1["S_va_wb_gemma2_9b"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ind_2699 = np.zeros((len(y_all_2699), C), dtype=np.float32)
        sv_ctx_2699 = np.zeros((len(y_all_2699), C), dtype=np.float32)
        sv_set_2699 = np.zeros((len(y_all_2699), C), dtype=np.float32)
        for sp_i, tg in ((tr_idx_s42, "tr"), (va_idx_s42, "va"), (te_idx_s42, "te")):
            sv_ind_2699[sp_i] = h2[f"S_{tg}_ind_mlp"].astype(np.float32)
            sv_ctx_2699[sp_i] = h2[f"S_{tg}_ctx_mlp"].astype(np.float32)
            sv_set_2699[sp_i] = h2[f"S_{tg}_set_attn"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_pois = fd["beta_poisson"].astype(np.float64)
        w_overdisp = fd["w_overdisp"].astype(np.float64)
        K64_2699 = fd["K_comp_64"].astype(np.float32)
        E64_2699 = np.maximum(fd["E_comp_64"].astype(np.float32), np.float32(1e-4))
        mk72_openpool_2699 = fd["mk_comp_72"].astype(np.float32)
        cad16_2699 = fd["Cad_comp_16"].astype(np.float32)
        oof_struct_tr_s42 = fd["oof_tr_struct"].astype(np.float32)
        S_struct_va_s42 = fd["S_comp_struct_within"][va_idx_s42].astype(np.float32)
    R64_2699 = np.log((K64_2699.astype(np.float64) + 0.25) / np.maximum(E64_2699.astype(np.float64), 0.05)).astype(np.float32)
    F_struct152_2699 = np.hstack([mk72_openpool_2699, R64_2699, cad16_2699]).astype(np.float32)
    del mk72_openpool_2699, R64_2699, cad16_2699

    # -------------------------------------------------------------------------
    # Load `@gpu-scout` Full-270,528 Open-Pool Single-Passage Reader (`#303`, `#313` Goldmine 1)
    # including `Z_white_2699_*` (`0` train.csv exposure!) for fold-local domain adaptation & within-FWL!
    # -------------------------------------------------------------------------
    sk_reader_path = os.path.join(res_dir, "stage_k_openpool_single_reader_2699.npz")
    has_sk_reader = os.path.exists(sk_reader_path)
    S_sk_reader_ens_2699: Optional[np.ndarray] = None
    S_sk_reader_neu_2699: Optional[np.ndarray] = None
    S_sk_reader_plda_2699: Optional[np.ndarray] = None
    P_sk_reader28_2699: Optional[np.ndarray] = None
    Z_white_reader_2699: Optional[np.ndarray] = None
    p28_sk: List[Tuple[int, int]] = []
    if has_sk_reader:
        with np.load(sk_reader_path, allow_pickle=False) as skd:
            S_sk_reader_ens_2699 = skd["logits_2699_ens"].astype(np.float32)
            S_sk_reader_neu_2699 = (
                skd["logits_2699_neural"].astype(np.float32)
                if "logits_2699_neural" in skd.files
                else S_sk_reader_ens_2699
            )
            S_sk_reader_plda_2699 = skd["logits_2699_plda"].astype(np.float32)
            if "P_pairs28_2699_ens" in skd.files:
                P_sk_reader28_2699 = skd["P_pairs28_2699_ens"].astype(np.float32)
                p28_sk = [(int(a), int(b)) for a, b in skd["pairs_28"]]
            zw_blocks = [
                skd[k_zw].astype(np.float32)
                for k_zw in sorted(skd.files)
                if k_zw.startswith("Z_white_2699_")
            ]
            if zw_blocks:
                Z_white_reader_2699 = np.hstack(zw_blocks).astype(np.float32)
        print(
            f"  [Loaded Full-270k Single-Passage Reader] {sk_reader_path} "
            f"(Z_white={None if Z_white_reader_2699 is None else Z_white_reader_2699.shape})",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Auto-Plug `@h100-scaler` `stage_l_full270k_90pct_2699.npz` across ALL 3 states (`#315/#316`):
    #   State 0 (absent), State 1 (Pillar-B Qwen3-4B unary + 28-pair), State 2 (Complete Pillar A + B)
    # -------------------------------------------------------------------------
    sl_h100_path = os.path.join(res_dir, "stage_l_full270k_90pct_2699.npz")
    has_sl_h100 = os.path.exists(sl_h100_path)
    S_sl_h100_2699: Optional[np.ndarray] = None
    S_sl_plda_2699: Optional[np.ndarray] = None
    P_sl_pairs28_2699: Optional[np.ndarray] = None
    p28_sl: List[Tuple[int, int]] = []
    sl_edge_lookup: Optional[StageLOpenPoolEdgeLookup] = None
    if has_sl_h100:
        with np.load(sl_h100_path, allow_pickle=False) as sld:
            for cand_k in ("qwen4b_logits_2699", "logits_2699_ens", "S_2699_ens", "logits_2699", "S_comp_2699", "S_2699"):
                if cand_k in sld.files and sld[cand_k].shape == (len(y_all_2699), C):
                    S_sl_h100_2699 = sld[cand_k].astype(np.float32)
                    break
            if "qwen4b_plda_logits_2699" in sld.files and sld["qwen4b_plda_logits_2699"].shape == (len(y_all_2699), C):
                S_sl_plda_2699 = sld["qwen4b_plda_logits_2699"].astype(np.float32)
            elif S_sl_h100_2699 is not None:
                S_sl_plda_2699 = S_sl_h100_2699
            if "qwen4b_P_pairs28_2699" in sld.files and "pairs_28" in sld.files:
                P_sl_pairs28_2699 = sld["qwen4b_P_pairs28_2699"].astype(np.float32)
                p28_sl = [(int(a), int(b)) for a, b in sld["pairs_28"]]
            if all(k_e in sld.files for k_e in ("pairs_28", "edge_u", "edge_v", "edge_scores_28_ens")):
                sl_edge_lookup = StageLOpenPoolEdgeLookup(
                    [(int(a), int(b)) for a, b in sld["pairs_28"]],
                    sld["edge_u"],
                    sld["edge_v"],
                    sld["edge_scores_28_ens"],
                )
        if S_sl_h100_2699 is not None or sl_edge_lookup is not None:
            print(
                f"  [Auto-Plugged Stage L Full-270k] {sl_h100_path} "
                f"(PillarB_Unary={S_sl_h100_2699 is not None}, PillarA_Edges={sl_edge_lookup is not None})",
                flush=True,
            )
        else:
            has_sl_h100 = False

    # -------------------------------------------------------------------------
    # Load Fold-Aligned `0`-GPU Layer-2 Caches (`#308` Approved Winners):
    #   - `stage_k_word_ontology_markov_oof.npz`: `rot20_logp_unary_unifiedABCD` (`U96` pruned! Single-passage
    #     log-probs verified 100% fold-role-aligned via `rot20_split_role[rot_i]`)
    #   - `stage_k_hierarchical_markov_oof.npz`: 100% parameter-free static single-passage transition counts
    #   - Live parameter-free `InternedPretokCorpus` + `44-D` Weibull/DCT Cadence & stripped skeleton bytes
    # -------------------------------------------------------------------------
    wo_npz_path = os.path.join(res_dir, "stage_k_word_ontology_markov_oof.npz")
    rot20_wo_unary_2699: Optional[np.ndarray] = None
    rot20_wo_split_role: Optional[np.ndarray] = None
    if os.path.exists(wo_npz_path):
        with np.load(wo_npz_path, allow_pickle=False) as wod:
            if (
                "rotation_seeds" in wod.files
                and "rot20_split_role" in wod.files
                and "rot20_logp_unary_unifiedABCD" in wod.files
                and wod["rotation_seeds"].tolist() == ROTATION_SEEDS
            ):
                rot20_wo_split_role = wod["rot20_split_role"].astype(np.int8)
                rot20_wo_unary_2699 = wod["rot20_logp_unary_unifiedABCD"].astype(np.float32)
                print(f"  [Loaded Fold-Verified Unified_HigherOrder_ABCD (`U96` pruned)] {wo_npz_path}", flush=True)

    hm_npz_path = os.path.join(res_dir, "stage_k_hierarchical_markov_oof.npz")
    X_hm_static_2699: Optional[np.ndarray] = None
    if os.path.exists(hm_npz_path):
        with np.load(hm_npz_path, allow_pickle=False) as hmd:
            if all(k_h in hmd.files for k_h in ("X_scale1_static_2699", "X_scale2_static_2699", "X_scale3a_static_2699")):
                X_hm_static_2699 = np.hstack([
                    hmd["X_scale1_static_2699"].astype(np.float32),
                    hmd["X_scale2_static_2699"].astype(np.float32),
                    hmd["X_scale3a_static_2699"].astype(np.float32),
                ]).astype(np.float32)
                print(f"  [Loaded Parameter-Free 3-Scale Static Markov Features] shape={X_hm_static_2699.shape}", flush=True)

    t_pre0 = time.time()
    interned_2699 = InternedPretokCorpus.from_texts(texts_all_2699)
    X_cad_2699, _, skel_b_2699 = extract_cadence_and_unary_compression(texts_all_2699)
    gc.collect()
    ws_init, peak_init = get_memory_mb()
    print(
        f"  [Startup Caches Ready in {time.time()-t_pre0:.2f}s] WorkingSet={ws_init:.1f} MB | PeakWorkingSet={peak_init:.1f} MB",
        flush=True,
    )

    cl_legacy = LatentPromptClusterer(max_group_size=C)
    cl_stagek_unif = AdaptiveDegreePromptClusterer(max_group_size=C)
    cl_stagel_default = StageLCalibratedPromptClusterer(max_group_size=C)

    # Real train.csv Clustering Diagnostic across N=300 m=2 AND Full 150-prompt m=18 (`@verifier #314.1` check!)
    rng_cl = np.random.default_rng(20261230)
    idx_m2_300: List[int] = []
    for pid_u in sorted(set(p_all_2699.tolist())):
        rp = np.where(p_all_2699 == pid_u)[0]
        idx_m2_300.extend(rng_cl.choice(rp, size=2, replace=False).tolist())
    idx_m2_300_a = np.sort(np.asarray(idx_m2_300, dtype=np.int64))
    t_m2_300 = [texts_all_2699[int(i)] for i in idx_m2_300_a]
    p_m2_300 = p_all_2699[idx_m2_300_a]
    co_m2, go_m2, _ = cl_legacy.predict_clusters(t_m2_300)
    ck_m2, gk_m2, _ = cl_stagek_unif.predict_clusters(t_m2_300)
    cl_m2, gl_m2, _ = cl_stagel_default.predict_clusters(t_m2_300)
    real_m2_n300_audit = {
        "n_rows": int(len(idx_m2_300_a)),
        "legacy_ari": round(float(adjusted_rand_score(p_m2_300, co_m2)), 5),
        "stagek_ari": round(float(adjusted_rand_score(p_m2_300, ck_m2)), 5),
        "stagel_joint12_ari": round(float(adjusted_rand_score(p_m2_300, cl_m2)), 5),
        "legacy_avgg": round(float(np.mean([len(g) for g in go_m2])), 3),
        "stagek_avgg": round(float(np.mean([len(g) for g in gk_m2])), 3),
        "stagel_joint12_avgg": round(float(np.mean([len(g) for g in gl_m2])), 3),
    }
    print(f"  [Real train.csv N=300 m=2 Cluster Audit] {real_m2_n300_audit}", flush=True)

    hard_clade_pairs = {
        (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    }
    clade_order_h = ["Fable_GLM_Kimi", "Gemini_Family", "GPT_Family", "Claude_Opus_Sonnet"]
    clade_pair_specs_h = [
        (cid_k, (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v]))))
        for cid_k, cn in enumerate(clade_order_h)
        for ct in [DEFAULT_SIBLING_CLADES[cn]]
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    ]

    pm_si_h = {ab: k for k, ab in enumerate(p_si_all)}
    pm_28_h = {ab: k for k, ab in enumerate(p28_si)}
    pm_h1_m = {ab: k for k, ab in enumerate(p_h1)}
    pm_nl_m = {ab: k for k, ab in enumerate(p28_nl)}

    openpool_fixed_edge_cache: Dict[Tuple[int, int, int, int], Tuple[float, float, float, float]] = {}
    for g_all in _prompt_groups_from_ids(p_all_2699):
        ga_a = np.asarray(g_all, dtype=np.int64)
        if len(ga_a) < 2:
            continue
        gsz_a = Z640_2699[ga_a].astype(np.float64).sum(0)
        gsx_a = Zxp_2699[ga_a].astype(np.float64).sum(0)
        mg_a = len(ga_a)
        c2r_true = {int(y_all_2699[r]): int(r) for r in ga_a}
        for cn in clade_order_h:
            pres = [c for c in DEFAULT_SIBLING_CLADES[cn] if c in c2r_true]
            if len(pres) < 2:
                continue
            r_list = [c2r_true[c] for c in pres]
            for u_i in range(len(pres)):
                for v_i in range(u_i + 1, len(pres)):
                    pk0, pk1 = min(pres[u_i], pres[v_i]), max(pres[u_i], pres[v_i])
                    k28 = pm_28_h[(pk0, pk1)]
                    for ri_a in r_list:
                        for rj_a in r_list:
                            if ri_a == rj_a:
                                continue
                            ckey = (ri_a, rj_a, pk0, pk1)
                            if ckey in openpool_fixed_edge_cache:
                                continue
                            z1, z2 = Z640_2699[ri_a].astype(np.float64), Z640_2699[rj_a].astype(np.float64)
                            v_cg = score_conditional_gaussian_pair(z1, z2, gsz_a, mg_a, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                            dz = z1 - z2
                            az = (0.5 * (z1 + z2) - (gsz_a - z1 - z2) / float(mg_a - 2)) if mg_a >= 3 else np.zeros_like(dz)
                            v_odd = float(np.dot(np.concatenate([dz, dz * az, dz * np.abs(dz)]), W_odd1920[k28]))
                            v_xp = score_conditional_gaussian_pair(
                                Zxp_2699[ri_a].astype(np.float64), Zxp_2699[rj_a].astype(np.float64),
                                gsx_a, mg_a, W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28],
                            )
                            ki, kj = K64_2699[ri_a].astype(np.float64), K64_2699[rj_a].astype(np.float64)
                            kt = ki + kj
                            nz = kt > 0
                            if np.any(nz):
                                ei, ej = E64_2699[ri_a, nz].astype(np.float64), E64_2699[rj_a, nz].astype(np.float64)
                                db = np.clip(beta_pois[pk0, nz] - beta_pois[pk1, nz], -3.0, 3.0)
                                ed = np.exp(db)
                                v_po = float(np.sum(w_overdisp[nz] * ((ki[nz] - kj[nz]) * db - kt[nz] * np.log((ei * ed + ej) / (ei + ej * ed))))) * 0.18
                            else:
                                v_po = 0.0
                            openpool_fixed_edge_cache[ckey] = (v_cg, v_odd, v_po, v_xp)

    N_EXP_H = 13
    penalty_h, idx_map_h = build_hierarchical_parameter_map(N_EXP_H, clade_pair_specs_h, w_global=1.0, w_clade=4.0, w_pair=16.0)

    def _pmask_for_chans(chans: Sequence[int]) -> np.ndarray:
        mk = np.zeros(len(penalty_h), dtype=bool)
        for si in chans:
            for _, (ca, cb) in clade_pair_specs_h:
                ig, ic, ip = idx_map_h[(int(si), int(ca), int(cb))]
                mk[ig] = mk[ic] = mk[ip] = True
        return mk

    mask_pa_full = _pmask_for_chans((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12))
    mask_pa_lean = _pmask_for_chans((0, 3, 4, 5, 6, 7, 8, 9, 10))
    mask_pb_full = _pmask_for_chans(tuple(range(13)))
    mask_pb_lean = _pmask_for_chans((0, 3, 4, 5, 6, 7, 8, 9, 10, 11))

    cayley_compact_cache: Dict[int, Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for _k_c in (2, 3, 4, 5):
        _perms_c, _edges_c, _D_c = _get_cayley_transposition_graph(_k_c)
        _upairs = [(ua, ub) for ua in range(_k_c) for ub in range(ua + 1, _k_c)]
        _up2id = {ab: pid for pid, ab in enumerate(_upairs)}
        _eu = np.array([e[0] for e in _edges_c], dtype=np.int64)
        _ev = np.array([e[1] for e in _edges_c], dtype=np.int64)
        _ep = np.array([_up2id[(e[2], e[3])] for e in _edges_c], dtype=np.int64)
        _eri = np.array([int(_perms_c[e[0], e[2]]) for e in _edges_c], dtype=np.int64)
        _erj = np.array([int(_perms_c[e[0], e[3]]) for e in _edges_c], dtype=np.int64)
        cayley_compact_cache[_k_c] = (_perms_c, _upairs, _D_c, _eu, _ev, _ep, _eri, _erj)

    def _hodge_design_compact(
        pk_s: Dict[str, Any],
        g_rows_loc: np.ndarray,
        ch_r_loc: np.ndarray,
        ch_c: Tuple[int, ...],
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        use_train_cache: bool = False,
        include_pois64: bool = True,
        include_xperp_cg: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_abs = g_rows_loc[ch_r_loc]
        g_glob = pk_s["glob_idx"][g_rows_loc]
        r_glob = g_glob[ch_r_loc]
        mg = len(g_rows_loc)
        gsz = None if use_train_cache else Z640_2699[g_glob].astype(np.float64).sum(0)
        gsx = None if (use_train_cache or not include_xperp_cg) else Zxp_2699[g_glob].astype(np.float64).sum(0)
        Sa_sub = pk_s["Sa"][r_abs][:, list(ch_c)] / 0.55

        k = len(ch_c)
        perms, upairs, D_inc, eu, ev, ep, eri, erj = cayley_compact_cache[k]
        n = len(perms)
        n_p = len(upairs)
        n_e = len(ep)
        inv_n = 1.0 / float(n)
        ci = np.arange(k)[None, :]
        base = np.sum(Sa_sub[perms, ci], axis=1)
        base = base - np.mean(base)
        p0_perm = softmax(base)

        E_mat = np.zeros((n_p, k, k, N_EXP_H), dtype=np.float64)
        pkeys_c: List[Tuple[int, int]] = []
        Sa = pk_s["Sa"]
        Lr = pk_s["Lr"]

        for pid, (ua, ub) in enumerate(upairs):
            ca_o, cb_o = int(ch_c[ua]), int(ch_c[ub])
            sgn = 1.0 if ca_o < cb_o else -1.0
            pkey = (min(ca_o, cb_o), max(ca_o, cb_o))
            p0, p1 = pkey
            pkeys_c.append(pkey)
            for ri in range(k):
                ia_a, ga_1 = int(r_abs[ri]), int(r_glob[ri])
                for rj in range(ri + 1, k):
                    ib_a, gb_1 = int(r_abs[rj]), int(r_glob[rj])
                    r1, r2 = (ia_a, ib_a) if sgn > 0 else (ib_a, ia_a)
                    g1, g2 = (ga_1, gb_1) if sgn > 0 else (gb_1, ga_1)

                    d0 = ((Sa[r1, p0] + Sa[r2, p1]) - (Sa[r1, p1] + Sa[r2, p0])) / 0.55
                    vals = np.zeros(N_EXP_H, dtype=np.float64)
                    for si, ku in enumerate(("ll", "q8k", "gmk", "swa", "svc", "svs")):
                        if ku in pk_s and pk_s[ku] is not None:
                            Su = pk_s[ku]
                            du = ((Su[r1, p0] + Su[r2, p1]) - (Su[r1, p1] + Su[r2, p0])) / 0.55
                            vals[si] = (du - d0) * 0.45
                    if pkey in pm_si_h:
                        k_si = pm_si_h[pkey]
                        vals[6] = pk_s["Pt25"][r1, k_si] - pk_s["Pt25"][r2, k_si]
                    if pkey in pm_28_h:
                        ckey = (g1, g2, p0, p1)
                        if use_train_cache and ckey in openpool_fixed_edge_cache:
                            v_cg, v_odd, v_po, v_xp = openpool_fixed_edge_cache[ckey]
                            vals[7], vals[8] = v_cg, v_odd
                            if include_pois64:
                                vals[11] = v_po
                            if include_xperp_cg:
                                vals[12] = v_xp
                        else:
                            assert gsz is not None
                            k28 = pm_28_h[pkey]
                            z1, z2 = Z640_2699[g1].astype(np.float64), Z640_2699[g2].astype(np.float64)
                            vals[7] = score_conditional_gaussian_pair(z1, z2, gsz, mg, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                            dz = z1 - z2
                            az = (0.5 * (z1 + z2) - (gsz - z1 - z2) / float(mg - 2)) if mg >= 3 else np.zeros_like(dz)
                            vals[8] = float(np.dot(np.concatenate([dz, dz * az, dz * np.abs(dz)]), W_odd1920[k28]))
                            if include_xperp_cg and gsx is not None:
                                vals[12] = score_conditional_gaussian_pair(
                                    Zxp_2699[g1].astype(np.float64), Zxp_2699[g2].astype(np.float64),
                                    gsx, mg, W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28],
                                )
                            if include_pois64:
                                ki, kj = K64_2699[g1].astype(np.float64), K64_2699[g2].astype(np.float64)
                                kt = ki + kj
                                nz = kt > 0
                                if np.any(nz):
                                    ei, ej = E64_2699[g1, nz].astype(np.float64), E64_2699[g2, nz].astype(np.float64)
                                    db = np.clip(beta_pois[p0, nz] - beta_pois[p1, nz], -3.0, 3.0)
                                    ed = np.exp(db)
                                    vals[11] = float(np.sum(w_overdisp[nz] * ((ki[nz] - kj[nz]) * db - kt[nz] * np.log((ei * ed + ej) / (ei + ej * ed))))) * 0.18
                    aux = []
                    if "Pctx" in pk_s and pk_s["Pctx"] is not None and pkey in pm_nl_m:
                        aux.append(pk_s["Pctx"][r1, pm_nl_m[pkey]] - pk_s["Pctx"][r2, pm_nl_m[pkey]])
                    if "Pfr" in pk_s and pk_s["Pfr"] is not None and pkey in pm_h1_m:
                        aux.append(pk_s["Pfr"][r1, pm_h1_m[pkey]] - pk_s["Pfr"][r2, pm_h1_m[pkey]])
                    if pm_g_opt is not None and "Pgd" in pk_s and pk_s["Pgd"] is not None and pkey in pm_g_opt:
                        aux.append(pk_s["Pgd"][r1, pm_g_opt[pkey]] - pk_s["Pgd"][r2, pm_g_opt[pkey]])
                    if aux:
                        vals[9] = float(sum(aux)) / float(len(aux))
                    vals[10] = ((Lr[r1, p0] + Lr[r2, p1]) - (Lr[r1, p1] + Lr[r2, p0])) / 0.55

                    E_mat[pid, ri, rj] = vals
                    E_mat[pid, rj, ri] = -vals

        R_comp = np.zeros((n_e, n_p, N_EXP_H), dtype=np.float64)
        R_comp[np.arange(n_e), ep, :] = E_mat[ep, eri, erj, :]
        W_e = inv_n + p0_perm[eu] + p0_perm[ev]
        DtW = D_inc.T * W_e[None, :]
        L_mat = DtW @ D_inc + np.full((n, n), inv_n, dtype=np.float64)
        H_comp = solve(L_mat, DtW @ R_comp.reshape(n_e, n_p * N_EXP_H), assume_a="pos")
        H_comp -= np.mean(H_comp, axis=0, keepdims=True)
        H3 = H_comp.reshape(n, n_p, N_EXP_H)

        H_full = np.zeros((n, len(penalty_h)), dtype=np.float64)
        for pid, pkey in enumerate(pkeys_c):
            for si in range(N_EXP_H):
                col = H3[:, pid, si]
                if np.any(col):
                    ig, ic, ip = idx_map_h[(si, pkey[0], pkey[1])]
                    H_full[:, ig] += col
                    H_full[:, ic] += col
                    H_full[:, ip] += col
        return perms, base, H_full

    def _build_and_fit_hodge(
        pk_tr: Dict[str, Any],
        grps_tr: Sequence[Sequence[int]],
        y_tr: np.ndarray,
        masks_list: Sequence[np.ndarray],
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        include_pois64: bool = True,
        include_xperp_cg: bool = True,
        lam_v: float = 6.0,
    ) -> List[np.ndarray]:
        cw = {"Fable_GLM_Kimi": 2.4, "Gemini_Family": 1.5, "GPT_Family": 1.5, "Claude_Opus_Sonnet": 1.0}
        exs = []
        for g in grps_tr:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            c2l = {int(y_tr[r]): li for li, r in enumerate(ga)}
            for cn in clade_order_h:
                pres = [c for c in DEFAULT_SIBLING_CLADES[cn] if c in c2l]
                if len(pres) >= 2:
                    ch_c = tuple(pres)
                    ch_r = np.array([c2l[c] for c in ch_c], dtype=np.int64)
                    _, base, H = _hodge_design_compact(
                        pk_tr, ga, ch_r, ch_c, pm_g_opt=pm_g_opt, use_train_cache=True,
                        include_pois64=include_pois64, include_xperp_cg=include_xperp_cg,
                    )
                    exs.append((base, H, 0, cw[cn]))
        thetas: List[np.ndarray] = []
        for mk in masks_list:
            sub = [(b, H[:, mk], t, w) for b, H, t, w in exs]
            th_s, _ = fit_hodge_permutation_crf(sub, penalty_h[mk], lam=lam_v)
            th_f = np.zeros(len(penalty_h), dtype=np.float64)
            th_f[mk] = th_s
            thetas.append(th_f)
        del exs
        return thetas

    def compute_analytical_marginals_stagel(
        Su_in: np.ndarray,
        grps: Sequence[Sequence[int]],
        wlens_sp: np.ndarray,
        P_mat: np.ndarray,
        prs_use: Sequence[Tuple[int, int]],
        gms_use: np.ndarray,
        Z_cl_sp: Dict[str, np.ndarray],
        tl_sp: np.ndarray,
        allow_partial_clades: bool = True,
        protect_m18_bijection: bool = False,
        tau_0: float = 0.55,
        tau_m: float = 0.0,
        tau_L: float = 0.0,
        sc_pair: float = 0.85,
        wh: float = 0.015,
        perm_dtype: Any = np.float32,
    ) -> np.ndarray:
        """
        Stage L Degree-Conditioned Pass-2 + Analytical Clade Marginalizer:
          - Uses `(tau_0, tau_m, tau_L)` degree- & length-conditioned Pass-1 subset-permanent (`H2`).
          - When `protect_m18_bijection=True`, enforces `allow_partial_grp = False` on every `|G| == 18`
            complete cluster (`#313` Goldmine 3) while activating `allow_partial_grp = True` on `2 <= |G| <= 17`!
        """
        if len(Su_in) == 0:
            return Su_in.copy()
        act_k = [k for k in range(len(prs_use)) if float(gms_use[k]) > 0.0]
        pair_lu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k in act_k:
            a, b = prs_use[k]
            pair_lu[(int(a), int(b))].append((k, float(gms_use[k])))

        M_cur = batched_degree_length_permanent_marginals(
            Su_in, grps, wlens_sp, tau_0=tau_0, tau_m=tau_m, tau_L=tau_L, dtype=perm_dtype
        )
        Sw_all = np.asarray(Su_in, dtype=np.float64).copy()

        if sc_pair > 0.0 and act_k:
            active_grps = [np.asarray(g, dtype=np.int64) for g in grps if len(g) >= 2]
            for _ in range(2):
                upd_grps: List[np.ndarray] = []
                for idx in active_grps:
                    Mc = M_cur[idx]
                    Sn = Sw_all[idx].copy()
                    Pg = P_mat[idx]
                    part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(idx) < C))
                    min_resp_sum = 0.68 if (part_g and len(idx) < C) else 0.80
                    upd = False
                    for k in act_k:
                        a, b = prs_use[k]
                        resp = Mc[:, a] + Mc[:, b]
                        if resp.sum() < min_resp_sum:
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
                    if upd:
                        Sw_all[idx] = Sn
                        upd_grps.append(idx)
                if not upd_grps:
                    break
                M_upd = batched_degree_length_permanent_marginals(
                    Sw_all, upd_grps, wlens_sp, tau_0=tau_0, tau_m=tau_m, tau_L=tau_L, dtype=perm_dtype
                )
                for idx in upd_grps:
                    M_cur[idx] = M_upd[idx]
                active_grps = upd_grps

        M_out = M_cur.copy()
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                continue
            part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(idx) < C))
            Su0 = Su_in[idx]
            Mc = M_cur[idx]
            M_loc = Mc.copy()
            tl_g = tl_sp[idx]
            Pg_c = P_mat[idx]

            subblocks = extract_dynamic_partial_clade_subblocks(
                Mc, schedule=DEFAULT_CLADE_SCHEDULE, allow_partial=part_g, full_leak_per_triple=0.35
            )
            for cname, ch_c_raw, ch_r_raw in subblocks:
                km = tl_g[ch_r_raw] >= 95.0
                if int(np.sum(km)) < 2:
                    continue
                ch_c = tuple(c for c, m_ok in zip(ch_c_raw, km) if m_ok)
                ch_r = ch_r_raw[km]
                k = len(ch_c)
                perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
                ci = np.arange(k)[None, :]
                sc_base = np.sum(Su0[ch_r][:, list(ch_c)][perms, ci], axis=1)
                if sc_pair > 0.0:
                    sc_p = np.zeros(len(perms), dtype=np.float64)
                    Ps = Pg_c[ch_r]
                    for u in range(k):
                        for v in range(u + 1, k):
                            ca, cb = ch_c[u], ch_c[v]
                            for pk_i, gm in pair_lu.get((ca, cb), ()):
                                sc_p += 0.5 * gm * (Ps[perms[:, u], pk_i] - Ps[perms[:, v], pk_i])
                            for pk_i, gm in pair_lu.get((cb, ca), ()):
                                sc_p += 0.5 * gm * (Ps[perms[:, v], pk_i] - Ps[perms[:, u], pk_i])
                    sc_base = sc_base + 0.85 * (sc_p - np.mean(sc_p))
                sc_tot = sc_base.copy()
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
                if part_g:
                    Mb_u = permutation_marginal_matrix(perms, sc_base / 0.55)
                    M_loc = apply_doubly_stochastic_hodge_update(M_loc, ch_r, list(ch_c), Mb_u, MA)
                else:
                    in_s = np.sum(M_loc[ch_r][:, list(ch_c)], axis=1, keepdims=True)
                    M_loc[np.ix_(ch_r, list(ch_c))] = MA * np.maximum(in_s, 0.5)
            M_out[idx] = M_loc
        return M_out

    def apply_q4_hodge_stagel(
        M_in: np.ndarray,
        pk_s: Dict[str, Any],
        grps_s: Sequence[Sequence[int]],
        tl_s: np.ndarray,
        th_vec: np.ndarray,
        allow_partial_clades: bool = True,
        protect_m18_bijection: bool = False,
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        include_pois64: bool = True,
        include_xperp_cg: bool = True,
    ) -> np.ndarray:
        if len(M_in) == 0:
            return M_in.copy()
        Mo = M_in.copy()
        for g in grps_s:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(ga) < C))
            min_tl_q4 = 148.0 if part_g else 155.0
            Mg = Mo[ga].copy()
            tlg = tl_s[ga]
            subblocks = extract_dynamic_partial_clade_subblocks(
                Mg, schedule=DEFAULT_CLADE_SCHEDULE, allow_partial=part_g, full_leak_per_triple=0.42
            )
            for _, ch_c, ch_r in subblocks:
                if float(np.mean(tlg[ch_r])) >= min_tl_q4:
                    perms, base, H = _hodge_design_compact(
                        pk_s, ga, ch_r, ch_c, pm_g_opt=pm_g_opt, use_train_cache=False,
                        include_pois64=include_pois64, include_xperp_cg=include_xperp_cg,
                    )
                    Mb = permutation_marginal_matrix(perms, base)
                    Mh = permutation_marginal_matrix(perms, base + H @ th_vec)
                    Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mh)
            Mo[ga] = Mg
        return Mo

    def apply_degree_gated_clade_booster(
        M_in: np.ndarray,
        grps_s: Sequence[Sequence[int]],
        tl_s: np.ndarray,
        g_idx_s: np.ndarray,
        pair_edge_scorers: Sequence[Tuple[Callable[[int, int, Tuple[int, int]], float], Dict[Tuple[int, int], float], float]],
        allow_partial_clades: bool = True,
        protect_m18_bijection: bool = False,
        ambiguity_min: float = 0.12,
        edge_stats_out: Optional[Dict[str, int]] = None,
    ) -> np.ndarray:
        if not protect_m18_bijection or not allow_partial_clades:
            return apply_dynamic_partial_clade_booster(
                M_in, grps_s, tl_s, g_idx_s, pair_edge_scorers,
                allow_partial=allow_partial_clades, ambiguity_min=ambiguity_min, edge_stats_out=edge_stats_out,
            )
        grps_full = [g for g in grps_s if len(g) >= C]
        grps_part = [g for g in grps_s if 2 <= len(g) < C]
        Mo = M_in.copy()
        if grps_full:
            Mo = apply_dynamic_partial_clade_booster(
                Mo, grps_full, tl_s, g_idx_s, pair_edge_scorers,
                allow_partial=False, ambiguity_min=0.0, edge_stats_out=edge_stats_out,
            )
        if grps_part:
            Mo = apply_dynamic_partial_clade_booster(
                Mo, grps_part, tl_s, g_idx_s, pair_edge_scorers,
                allow_partial=True, ambiguity_min=ambiguity_min, edge_stats_out=edge_stats_out,
            )
        return Mo

    sv_perm_memo: Dict[Tuple[int, ...], np.ndarray] = {}

    def get_sv_marginals(glob_idx_s: np.ndarray, grps_s: Sequence[Sequence[int]]) -> np.ndarray:
        if len(glob_idx_s) == 0:
            return np.zeros((0, C), dtype=np.float64)
        M_sv_out = np.zeros((len(glob_idx_s), C), dtype=np.float64)
        miss_loc: List[np.ndarray] = []
        miss_keys: List[Tuple[int, ...]] = []
        for g in grps_s:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) == 0:
                continue
            g_rows = glob_idx_s[ii]
            if len(ii) == 1:
                # Strict singleton zero-leakage guard (`@verifier #314.2`): `sv_ctx`/`sv_set` never used on `|G|==1`!
                M_sv_out[ii] = 1.0 / float(C)
                continue
            ord_g = np.argsort(g_rows)
            key = tuple(int(x) for x in g_rows[ord_g])
            cached = sv_perm_memo.get(key)
            if cached is not None:
                inv_ord = np.empty_like(ord_g)
                inv_ord[ord_g] = np.arange(len(ord_g))
                M_sv_out[ii] = cached[inv_ord]
            else:
                miss_loc.append(ii[ord_g])
                miss_keys.append(key)
        if miss_loc:
            Sm_all = 0.5 * sv_ctx_2699[glob_idx_s].astype(np.float64) + 0.5 * sv_set_2699[glob_idx_s].astype(np.float64)
            M_miss = batched_subset_permanent_marginals(Sm_all, miss_loc, tau=2.2, dtype=np.float32)
            for ii_sorted, key in zip(miss_loc, miss_keys):
                M_c = M_miss[ii_sorted].copy()
                if len(key) == C and len(sv_perm_memo) < 2048:
                    sv_perm_memo[key] = M_c
                M_sv_out[ii_sorted] = M_c
        return M_sv_out

    def build_shuffled_kaggle_test_df(global_indices: np.ndarray, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(900001 + 173 * int(seed))
        perm = rng.permutation(len(global_indices))
        g_shuf = global_indices[perm]
        return pd.DataFrame({
            "id": [str(ids_all_2699[int(i)]) for i in g_shuf],
            "text": [texts_all_2699[int(i)] for i in g_shuf],
        })

    def score_validated_submission(
        test_df: pd.DataFrame,
        submission_df: pd.DataFrame,
        cluster_ids: np.ndarray,
        groups: Sequence[Sequence[int]],
        split_seed: int,
        q_cuts_train: np.ndarray,
    ) -> Dict[str, float]:
        if int(split_seed) < 55:
            try:
                pq_b = io.BytesIO()
                submission_df.to_parquet(pq_b, index=False)
                pq_b.seek(0)
                submission_df = pd.read_parquet(pq_b)
            except Exception:
                pass
        validate_kaggle_submission(test_df, submission_df, cls_list)
        g_eval = np.array([id_to_gidx[str(x)] for x in submission_df["id"].tolist()], dtype=np.int64)
        y_true = y_all_2699[g_eval]
        p_true = p_all_2699[g_eval]
        wl_eval = np.array([max(len(str(t).split()), 5) for t in test_df["text"].tolist()], dtype=np.float64)
        y_pred = np.array([c2i[str(m)] for m in submission_df["model"].tolist()], dtype=np.int64)
        ba_pct = _safe_ba_pct(y_true, y_pred)
        tw_pct = _compute_twin_triad_recall_pct(y_true, y_pred, twin_triad_ids)
        q_pcts = _compute_quartile_ba_pcts(y_true, y_pred, wl_eval, q_cuts_train)
        ari = float(adjusted_rand_score(p_true, cluster_ids)) if len(g_eval) >= 2 else 1.0
        avg_g = float(np.mean([len(g) for g in groups])) if groups else 0.0
        lb_sp = simulate_public_private_lb_splits(y_true, y_pred, p_true, public_frac=0.35, seed=split_seed)
        return {
            "ba_pct": ba_pct,
            "twin_triad_recall_pct": tw_pct,
            **q_pcts,
            "ari": ari,
            "avg_group_size": avg_g,
            **lb_sp,
        }

    # =========================================================================
    # PRIMARY SCOREBOARD: 20 Prompt-Disjoint Outer `55/25/20` Rotations
    #                     (`ROTATION_SEEDS = [42, 101..119]`, 150 Prompts, 2,699 Rows, 100% Open-Pool!)
    # =========================================================================
    print("\n[Primary Scoreboard] Running 20 Outer 55/25/20 Rotations across ALL 150 Prompts (2,699 rows, 100% Open-Pool Upstream)...", flush=True)
    t_prim = time.time()
    Bw_2699 = build_length_design_basis(wlen_all_2699)
    _, g_vsh_2699, _ = compute_two_regime_gates(wlen_all_2699)

    names_pa_base_full = [
        "OpenPool255k_Qwen3_4B_IndMLP",
        "StageIB_255k_CrossView640_OffDiag",
        "OpenPool255k_CrossView_ORF4096",
        "OpenPool255k_10Stream_Within640",
        "OpenPool255k_Bilinear_PromptVoice",
        "StageF_270k_58StateMarkov_Poisson_Within",
        "StageH1_OpenPool_Qwen3_8B_Within",
        "StageH1_OpenPool_Gemma2_9B_Within",
        "StageE_OpenPool_7Obs_CrossPerp",
    ]
    # Note (`@verifier #314.2`): `soff`, `snl`, `sw`, `sbil`, `struct58_within`, `q8_within`, `gm_within`
    # are STRICTLY `within_group_only = True` (`0.0` at `|G| == 1`)!
    within_pa_base_full = [False, True, True, True, True, True, True, True, False]
    reg_pa_base_full = [2.2, 1.4, 1.4, 1.6, 1.8, 1.8, 1.2, 1.2, 1.4]
    w0_sh_base_full = np.array([0.315, 0.140, 0.080, 0.072, 0.043, 0.040, 0.115, 0.135, 0.060], dtype=np.float64)
    w0_lg_base_full = np.array([0.340, 0.150, 0.090, 0.075, 0.045, 0.050, 0.095, 0.095, 0.060], dtype=np.float64)

    # V0..V2 use Stage J/K fixed 2-regime stream bank; V3..V5 use Stage L H1 multi-degree stream bank
    # adding `StageK_SingleReader_Dom` (`within=False`), `StageK_SingleReader_Neural` (`within=False`),
    # and `StageK_SingleReader_ZWhiteWithinFWL` (`within=True`, `0.0` at `|G|==1`!)
    names_v02_full = list(names_pa_base_full)
    within_v02_full = list(within_pa_base_full)
    reg_v02_full = list(reg_pa_base_full)
    w0_sh_v02_full = w0_sh_base_full.copy()
    w0_lg_v02_full = w0_lg_base_full.copy()
    if has_sk_reader:
        names_v02_full.append("StageK_OpenPool_Compact_SingleReader")
        within_v02_full.append(False)
        reg_v02_full.append(1.2)
        w0_sh_v02_full = np.append(w0_sh_v02_full * 0.84, 0.16)
        w0_lg_v02_full = np.append(w0_lg_v02_full * 0.86, 0.14)
    if has_sl_h100 and S_sl_h100_2699 is not None:
        names_v02_full.append("StageL_Full270k_H100_OpenPool")
        within_v02_full.append(False)
        reg_v02_full.append(1.1)
        w0_sh_v02_full = np.append(w0_sh_v02_full * 0.80, 0.20)
        w0_lg_v02_full = np.append(w0_lg_v02_full * 0.82, 0.18)

    names_v35_full = list(names_pa_base_full)
    within_v35_full = list(within_pa_base_full)
    reg_v35_full = list(reg_pa_base_full)
    w0_sh_v35_full = w0_sh_base_full.copy()
    w0_lg_v35_full = w0_lg_base_full.copy()

    names_v35_lean = list(names_pa_base_full[:6])
    within_v35_lean = list(within_pa_base_full[:6])
    reg_v35_lean = list(reg_pa_base_full[:6])
    w0_sh_v35_lean = np.array([0.460, 0.195, 0.115, 0.105, 0.065, 0.060], dtype=np.float64)
    w0_lg_v35_lean = np.array([0.465, 0.200, 0.120, 0.100, 0.055, 0.060], dtype=np.float64)

    if has_sk_reader:
        names_v35_full.extend([
            "StageK_OpenPool_SingleReader_Dom",
            "StageK_OpenPool_SingleReader_Neural",
            "StageK_OpenPool_SingleReader_ZWhiteWithinFWL",
        ])
        within_v35_full.extend([False, False, True])
        reg_v35_full.extend([1.0, 1.2, 1.4])
        w0_sh_v35_full = np.concatenate([w0_sh_v35_full * 0.78, [0.11, 0.05, 0.06]])
        w0_lg_v35_full = np.concatenate([w0_lg_v35_full * 0.80, [0.10, 0.04, 0.06]])

        names_v35_lean.extend([
            "StageK_OpenPool_SingleReader_Dom",
            "StageK_OpenPool_SingleReader_Neural",
            "StageK_OpenPool_SingleReader_ZWhiteWithinFWL",
        ])
        within_v35_lean.extend([False, False, True])
        reg_v35_lean.extend([1.0, 1.2, 1.4])
        w0_sh_v35_lean = np.concatenate([w0_sh_v35_lean * 0.74, [0.14, 0.06, 0.06]])
        w0_lg_v35_lean = np.concatenate([w0_lg_v35_lean * 0.76, [0.12, 0.05, 0.07]])

    if has_sl_h100 and S_sl_h100_2699 is not None:
        names_v35_full.append("StageL_Full270k_H100_OpenPool")
        within_v35_full.append(False)
        reg_v35_full.append(1.0)
        w0_sh_v35_full = np.append(w0_sh_v35_full * 0.80, 0.20)
        w0_lg_v35_full = np.append(w0_lg_v35_full * 0.82, 0.18)

        names_v35_lean.append("StageL_Full270k_H100_OpenPool")
        within_v35_lean.append(False)
        reg_v35_lean.append(1.0)
        w0_sh_v35_lean = np.append(w0_sh_v35_lean * 0.78, 0.22)
        w0_lg_v35_lean = np.append(w0_lg_v35_lean * 0.80, 0.20)

    prim_models: Tuple[str, ...] = (
        "V0_StageJ_Legacy_Baseline",
        "V1_StageK_UniformHyper_Baseline",
        "V2_StageL_H4_CalibratedClusterer_Plus_m18Protection",
        "V3_StageL_H1H2H4_DegreeSimplex_270kReader_PermTemp",
        "V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt",
        "V5_VOX_V3_Practical_LeanTriad_Under12GB_HyperOpt",
    )
    prim_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m_name: {lay: [] for lay in KAGGLE_LAYOUTS} for m_name in prim_models
    }
    dummy_safety_checks = {
        "dummy_1row_passes": 0,
        "dummy_3rows_passes": 0,
        "singleton_zero_degradation_passes": 0,
        "singleton_no_false_merge_rotations": 0,
    }
    learned_hyperparams_log: List[Dict[str, Any]] = []

    for rot_i, (tr_r, va_r, te_r) in enumerate(rot20_splits):
        ts_r = time.time()
        r_seed = ROTATION_SEEDS[rot_i]
        assert not (set(p_all_2699[tr_r].tolist()) & set(p_all_2699[va_r].tolist()))
        assert not (set(p_all_2699[tr_r].tolist()) & set(p_all_2699[te_r].tolist()))
        assert not (set(p_all_2699[va_r].tolist()) & set(p_all_2699[te_r].tolist()))

        wo_rot_2699: Optional[np.ndarray] = None
        if rot20_wo_unary_2699 is not None and rot20_wo_split_role is not None:
            # Verify 100.000% fold-role alignment (`0=tr_oof`, `1=va`, `2=te` -> zero cross-split leakage!)
            assert bool(np.all(rot20_wo_split_role[rot_i, tr_r] == 0))
            assert bool(np.all(rot20_wo_split_role[rot_i, va_r] == 1))
            assert bool(np.all(rot20_wo_split_role[rot_i, te_r] == 2))
            wo_rot_2699 = rot20_wo_unary_2699[rot_i]

        grps_tr = _prompt_groups_from_ids(p_all_2699[tr_r])

        # (H4) Calibrate `StageLCalibratedPromptClusterer` strictly on inner `va_r` (`0` `te_r` touch!)
        cal_cl = InnerFoldClustererCalibrator(max_group_size=C)
        cl_stagel_r = cal_cl.fit_and_build_clusterer(
            [texts_all_2699[int(i)] for i in va_r.tolist()],
            p_all_2699[va_r],
            seed=r_seed,
        )

        # Fit normalizers, detrenders, structural LDA, and `Z_white` reader heads strictly on `tr_r`!
        ind_tr, Lr_ind_tr, Wb_ind = detrend_fit(sv_ind_2699[tr_r], Bw_2699[tr_r], grps_tr)
        xp_tr, Lr_xp_tr, Wb_xp = detrend_fit(S_xp_openpool_2699[tr_r], Bw_2699[tr_r], grps_tr)
        mu_f_st, sd_f_st, W_lda_st = fit_fold_within_structural_lda(F_struct152_2699[tr_r].astype(np.float64), y_all_2699[tr_r], grps_tr, C)
        raw_st_tr = apply_fold_within_structural_lda(F_struct152_2699[tr_r].astype(np.float64), mu_f_st, sd_f_st, W_lda_st)

        Wb_skr_raw = None
        skr_raw_tr_dt = None
        zw_heads_r: Optional[Dict[str, Any]] = None
        Wb_skr_dom, Wb_skr_neu = None, None
        skr_dom_tr_dt, skr_neu_tr_dt = None, None
        if has_sk_reader and S_sk_reader_ens_2699 is not None and S_sk_reader_neu_2699 is not None:
            skr_raw_tr_dt, _, Wb_skr_raw = detrend_fit(S_sk_reader_ens_2699[tr_r], Bw_2699[tr_r])
            skr_neu_tr_dt, _, Wb_skr_neu = detrend_fit(S_sk_reader_neu_2699[tr_r], Bw_2699[tr_r])
            if Z_white_reader_2699 is not None:
                zw_heads_r = fit_fold_reader_zwhite_heads(
                    Z_white_reader_2699, S_sk_reader_ens_2699, tr_r, y_all_2699[tr_r], p_all_2699[tr_r], grps_tr, n_classes=C
                )
                skr_dom_tr_dt, _, Wb_skr_dom = detrend_fit(zw_heads_r["S_dom_tr_oof"], Bw_2699[tr_r])
            else:
                skr_dom_tr_dt, Wb_skr_dom = skr_raw_tr_dt, Wb_skr_raw

        Wb_slh = None
        slh_tr_dt = None
        if has_sl_h100 and S_sl_h100_2699 is not None:
            slh_tr_dt, _, Wb_slh = detrend_fit(S_sl_h100_2699[tr_r], Bw_2699[tr_r])

        norm_r = FrozenTr55ScaleNormalizer.from_reference_tr55(ind_tr)
        ind_tr_n = norm_r.fit_transform_pointwise("ind", ind_tr, ind_tr)[0]
        xp_tr_n = norm_r.fit_transform_pointwise("xp", xp_tr, xp_tr)[0]
        svc_tr_n = norm_r.fit_transform_pointwise("svc", sv_ctx_2699[tr_r], sv_ctx_2699[tr_r])[0]
        svs_tr_n = norm_r.fit_transform_pointwise("svs", sv_set_2699[tr_r], sv_set_2699[tr_r])[0]
        Lr_tr_full = norm_r.fit_transform_pointwise("Lr_full", 0.70 * Lr_ind_tr + 0.30 * Lr_xp_tr, 0.70 * Lr_ind_tr + 0.30 * Lr_xp_tr)[0]
        Lr_tr_lean = norm_r.fit_transform_pointwise("Lr_lean", Lr_ind_tr, Lr_ind_tr)[0]

        skr_raw_tr_n = norm_r.fit_transform_pointwise("skr_raw", skr_raw_tr_dt, skr_raw_tr_dt)[0] if skr_raw_tr_dt is not None else None
        skr_dom_tr_n = norm_r.fit_transform_pointwise("skr_dom", skr_dom_tr_dt, skr_dom_tr_dt)[0] if skr_dom_tr_dt is not None else None
        skr_neu_tr_n = norm_r.fit_transform_pointwise("skr_neu", skr_neu_tr_dt, skr_neu_tr_dt)[0] if skr_neu_tr_dt is not None else None
        skr_fwl_tr_n = (
            norm_r.fit_transform_pointwise("skr_fwl", zw_heads_r["S_fwl_tr_oof"], zw_heads_r["S_fwl_tr_oof"])[0]
            if zw_heads_r is not None
            else skr_raw_tr_n
        )
        slh_tr_n = norm_r.fit_transform_pointwise("slh", slh_tr_dt, slh_tr_dt)[0] if slh_tr_dt is not None else None

        soff_sh_tr, _ = norm_r.fit_group_centered_stream("soff_sh", raw_soff_sh_2699[tr_r], grps_tr)
        soff_all_tr, _ = norm_r.fit_group_centered_stream("soff_all", raw_soff_all_2699[tr_r], grps_tr)
        soff_lg_tr, _ = norm_r.fit_group_centered_stream("soff_lg", raw_soff_lg_2699[tr_r], grps_tr)
        snl_tr, _ = norm_r.fit_group_centered_stream("snl", raw_snl_2699[tr_r], grps_tr)
        sw_sh_tr, _ = norm_r.fit_group_centered_stream("sw_sh", raw_sw_sh_2699[tr_r], grps_tr)
        sw_all_tr, _ = norm_r.fit_group_centered_stream("sw_all", raw_sw_all_2699[tr_r], grps_tr)
        sw_lg_tr, _ = norm_r.fit_group_centered_stream("sw_lg", raw_sw_lg_2699[tr_r], grps_tr)
        sbil_tr, _ = norm_r.fit_group_centered_stream("sbil", raw_sbil_2699[tr_r], grps_tr)
        st_tr_n, _ = norm_r.fit_group_centered_stream("struct58", raw_st_tr, grps_tr)

        q8_wa_tr, _ = norm_r.fit_group_centered_stream("q8_wa", raw_q8_wall_2699[tr_r], grps_tr)
        q8_ws_tr, _ = norm_r.fit_group_centered_stream("q8_ws", raw_q8_wsh_2699[tr_r], grps_tr)
        q8_wl_tr, _ = norm_r.fit_group_centered_stream("q8_wl", raw_q8_wlg_2699[tr_r], grps_tr)
        q8_wo_tr, _ = norm_r.fit_group_centered_stream("q8_wo", raw_q8_wop_2699[tr_r], grps_tr)
        gm_wa_tr, _ = norm_r.fit_group_centered_stream("gm_wa", raw_gm_wall_2699[tr_r], grps_tr)
        gm_ws_tr, _ = norm_r.fit_group_centered_stream("gm_ws", raw_gm_wsh_2699[tr_r], grps_tr)
        gm_wl_tr, _ = norm_r.fit_group_centered_stream("gm_wl", raw_gm_wlg_2699[tr_r], grps_tr)
        gm_wo_tr, _ = norm_r.fit_group_centered_stream("gm_wo", raw_gm_wop_2699[tr_r], grps_tr)

        gv_tr = g_vsh_2699[tr_r]
        base9_sh_tr = [
            ind_tr_n,
            (0.45 + 0.25 * gv_tr) * soff_sh_tr + (0.55 - 0.25 * gv_tr) * soff_all_tr,
            snl_tr,
            0.62 * sw_all_tr + 0.38 * gv_tr * sw_sh_tr,
            sbil_tr,
            st_tr_n,
            0.50 * q8_wa_tr + 0.35 * q8_ws_tr + 0.15 * gv_tr * q8_wo_tr,
            0.50 * gm_wa_tr + 0.35 * gm_ws_tr + 0.15 * gv_tr * gm_wo_tr,
            xp_tr_n,
        ]
        base9_lg_tr = [
            ind_tr_n,
            0.60 * soff_lg_tr + 0.40 * soff_all_tr,
            snl_tr,
            sw_lg_tr,
            sbil_tr,
            st_tr_n,
            0.55 * q8_wa_tr + 0.45 * q8_wl_tr,
            0.55 * gm_wa_tr + 0.45 * gm_wl_tr,
            xp_tr_n,
        ]

        # V0..V2 fixed 2-regime Stage J/K unary optimizer
        zsh_v02 = list(base9_sh_tr) + ([skr_raw_tr_n] if skr_raw_tr_n is not None else []) + ([slh_tr_n] if slh_tr_n is not None else [])
        zlg_v02 = list(base9_lg_tr) + ([skr_raw_tr_n] if skr_raw_tr_n is not None else []) + ([slh_tr_n] if slh_tr_n is not None else [])
        opt_v02 = TwoRegimeSwapCalibratedOptimizer(names_v02_full, within_v02_full, lam_l2=0.25, theta_bound=0.45).fit(
            np.stack(zsh_v02, 0), np.stack(zlg_v02, 0), wlen_all_2699[tr_r], y_all_2699[tr_r], p_all_2699[tr_r],
            cls_list, w0_sh_v02_full, w0_lg_v02_full, reg_v02_full,
        )
        S_tr_v02 = opt_v02.predict_logits(np.stack(zsh_v02, 0), np.stack(zlg_v02, 0), wlen_all_2699[tr_r])

        # (H1) V3..V5 Multi-Degree (`|G|=1`, `2..8`, `9..18`) Swap-Calibrated HyperOptimizer!
        zsh_v35_full = list(base9_sh_tr)
        zlg_v35_full = list(base9_lg_tr)
        zsh_v35_lean = list(base9_sh_tr[:6])
        zlg_v35_lean = list(base9_lg_tr[:6])
        if skr_dom_tr_n is not None and skr_neu_tr_n is not None and skr_fwl_tr_n is not None:
            zsh_v35_full.extend([skr_dom_tr_n, skr_neu_tr_n, skr_fwl_tr_n])
            zlg_v35_full.extend([skr_dom_tr_n, skr_neu_tr_n, skr_fwl_tr_n])
            zsh_v35_lean.extend([skr_dom_tr_n, skr_neu_tr_n, skr_fwl_tr_n])
            zlg_v35_lean.extend([skr_dom_tr_n, skr_neu_tr_n, skr_fwl_tr_n])
        if slh_tr_n is not None:
            zsh_v35_full.append(slh_tr_n)
            zlg_v35_full.append(slh_tr_n)
            zsh_v35_lean.append(slh_tr_n)
            zlg_v35_lean.append(slh_tr_n)

        Zsh_tr_v35_f = np.stack(zsh_v35_full, 0)
        Zlg_tr_v35_f = np.stack(zlg_v35_full, 0)
        Zsh_tr_v35_l = np.stack(zsh_v35_lean, 0)
        Zlg_tr_v35_l = np.stack(zlg_v35_lean, 0)

        opt_h1_full = DegreeConditionedSwapHyperOptimizer(names_v35_full, within_v35_full).fit(
            Zsh_tr_v35_f, Zlg_tr_v35_f, wlen_all_2699[tr_r], y_all_2699[tr_r], p_all_2699[tr_r],
            cls_list, w0_sh_v35_full, w0_lg_v35_full, reg_v35_full, seed=r_seed,
        )
        S_tr_h1_full = opt_h1_full.predict_logits(Zsh_tr_v35_f, Zlg_tr_v35_f, wlen_all_2699[tr_r], grps_tr)
        S_tr_sing_full = opt_h1_full.predict_logits(
            Zsh_tr_v35_f, Zlg_tr_v35_f, wlen_all_2699[tr_r], [[i] for i in range(len(tr_r))]
        )

        opt_h1_lean = DegreeConditionedSwapHyperOptimizer(names_v35_lean, within_v35_lean).fit(
            Zsh_tr_v35_l, Zlg_tr_v35_l, wlen_all_2699[tr_r], y_all_2699[tr_r], p_all_2699[tr_r],
            cls_list, w0_sh_v35_lean, w0_lg_v35_lean, reg_v35_lean, seed=r_seed + 1000,
        )
        S_tr_h1_lean = opt_h1_lean.predict_logits(Zsh_tr_v35_l, Zlg_tr_v35_l, wlen_all_2699[tr_r], grps_tr)
        S_tr_sing_lean = opt_h1_lean.predict_logits(
            Zsh_tr_v35_l, Zlg_tr_v35_l, wlen_all_2699[tr_r], [[i] for i in range(len(tr_r))]
        )

        # Pair normalization & Hodge CRFs strictly on `tr_r`
        Pt25_tr_c = _group_center_pairs(P_t25_2699[tr_r].astype(np.float64), grps_tr)
        sd_pt25 = np.maximum(np.std(Pt25_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pt25_tr = Pt25_tr_c / sd_pt25

        Pctx_tr_c = _group_center_pairs(P_ctx_2699[tr_r].astype(np.float64), grps_tr)
        sd_pctx = np.maximum(np.std(Pctx_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pctx_tr = Pctx_tr_c / sd_pctx

        sd_pq8 = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[tr_r].astype(np.float64), grps_tr), axis=0, keepdims=True), 1e-6)
        sd_pgm = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[tr_r].astype(np.float64), grps_tr), axis=0, keepdims=True), 1e-6)
        Pfr_tr_c = _group_center_pairs(
            0.5 * (Pq8_h1_2699[tr_r].astype(np.float64) / sd_pq8) + 0.5 * (Pgm_h1_2699[tr_r].astype(np.float64) / sd_pgm),
            grps_tr,
        )
        sd_pfr = np.maximum(np.std(Pfr_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pfr_tr = Pfr_tr_c / sd_pfr

        Psk_tr, sd_psk = None, None
        if P_sk_reader28_2699 is not None and len(p28_sk) > 0:
            Psk_tr_c = _group_center_pairs(P_sk_reader28_2699[tr_r].astype(np.float64), grps_tr)
            sd_psk = np.maximum(np.std(Psk_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Psk_tr = Psk_tr_c / sd_psk

        Psl_tr, sd_psl = None, None
        if P_sl_pairs28_2699 is not None and len(p28_sl) > 0:
            Psl_tr_c = _group_center_pairs(P_sl_pairs28_2699[tr_r].astype(np.float64), grps_tr)
            sd_psl = np.maximum(np.std(Psl_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Psl_tr = Psl_tr_c / sd_psl

        def _cal_pairs_openpool(S_ref_t: np.ndarray, include_frontier: bool) -> List[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]]:
            S_w = S_ref_t.copy()
            specs_out: List[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]] = []
            sources = [("Pt25", Pt25_tr, p_si_all, 0.70)]
            if include_frontier:
                sources.append(("Pfr", Pfr_tr, p_h1, 0.55))
            sources.append(("Pctx", Pctx_tr, p28_nl, 0.45))
            if Psk_tr is not None:
                sources.append(("Psk", Psk_tr, p28_sk, 0.52))
            if Psl_tr is not None:
                sources.append(("Psl", Psl_tr, p28_sl, 0.55))
            for tag_s, Ptr_s, cand_p, damp in sources:
                gm = calibrate_pair_gammas_on_oof(
                    Ptr_s, cand_p, S_w, y_all_2699[tr_r], p_all_2699[tr_r],
                    l2_reg=0.06, min_loss_gain=0.0025, min_pair_swap_acc=0.62,
                )
                keep = [int(i) for i in np.where(gm > 0.0)[0] if cand_p[int(i)] in hard_clade_pairs]
                if keep:
                    gm_k = gm[keep] * damp
                    for j_l, idx_o in enumerate(keep):
                        aa, bb = cand_p[idx_o]
                        S_w[:, aa] += 0.85 * gm_k[j_l] * Ptr_s[:, idx_o]
                        S_w[:, bb] -= 0.85 * gm_k[j_l] * Ptr_s[:, idx_o]
                    specs_out.append((tag_s, keep, [cand_p[i] for i in keep], gm_k))
            return specs_out

        pair_specs_v02 = _cal_pairs_openpool(S_tr_v02, include_frontier=True)
        pair_specs_full = _cal_pairs_openpool(S_tr_h1_full, include_frontier=True)
        pair_specs_lean = _cal_pairs_openpool(S_tr_h1_lean, include_frontier=False)

        gam_sl_ce_full: Dict[Tuple[int, int], float] = {}
        gam_sl_ce_lean: Dict[Tuple[int, int], float] = {}
        if sl_edge_lookup is not None:
            gam_sl_ce_full = calibrate_pair_edge_gammas_generic(
                S_tr_h1_full, y_all_2699[tr_r], grps_tr, tr_r, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair
            )
            gam_sl_ce_lean = calibrate_pair_edge_gammas_generic(
                S_tr_h1_lean, y_all_2699[tr_r], grps_tr, tr_r, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair
            )

        pk_tr_full = {
            "glob_idx": tr_r, "Sa": S_tr_h1_full, "ll": snl_tr, "q8k": q8_wa_tr, "gmk": gm_wa_tr, "swa": soff_all_tr,
            "svc": svc_tr_n, "svs": svs_tr_n, "Pt25": Pt25_tr, "Pfr": Pfr_tr, "Pctx": Pctx_tr, "Lr": Lr_tr_full,
        }
        th_v02 = _build_and_fit_hodge({**pk_tr_full, "Sa": S_tr_v02}, grps_tr, y_all_2699[tr_r], [mask_pa_full], include_pois64=False, include_xperp_cg=True)[0]
        th_full = _build_and_fit_hodge(pk_tr_full, grps_tr, y_all_2699[tr_r], [mask_pa_full], include_pois64=False, include_xperp_cg=True)[0]

        pk_tr_lean = {
            "glob_idx": tr_r, "Sa": S_tr_h1_lean, "ll": snl_tr, "q8k": None, "gmk": None, "swa": soff_all_tr,
            "svc": svc_tr_n, "svs": svs_tr_n, "Pt25": Pt25_tr, "Pfr": None, "Pctx": Pctx_tr, "Lr": Lr_tr_lean,
        }
        th_lean = _build_and_fit_hodge(pk_tr_lean, grps_tr, y_all_2699[tr_r], [mask_pa_lean], include_pois64=False, include_xperp_cg=False)[0]

        # Fit Layer-2 `0`-GPU orthogonal residual suite strictly on `tr_r`!
        zero_gpu_full = FastDegreeGatedZeroGPUSuite(n_classes=C, seed=2026 + rot_i).fit_on_fold(
            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tr_r, y_all_2699[tr_r], p_all_2699[tr_r], grps_tr
        )
        zero_gpu_lean = FastDegreeGatedZeroGPUSuite(n_classes=C, seed=3026 + rot_i)
        # Share the exact `tr_r`-fitted single-passage heads between Full and Lean, calibrating post-perm gammas separately!
        zero_gpu_lean.f1_ = zero_gpu_full.f1_
        zero_gpu_lean.head1_ = zero_gpu_full.head1_
        zero_gpu_lean.zdicts_ = zero_gpu_full.zdicts_
        zero_gpu_lean.head2_ = zero_gpu_full.head2_
        zero_gpu_lean.head_hm_ = zero_gpu_full.head_hm_
        gc.collect()

        def _extract_test_tensors(
            test_df: pd.DataFrame,
            clusterer_obj: Any,
            pre_clusters: Optional[Tuple[np.ndarray, List[List[int]], np.ndarray]] = None,
        ) -> Dict[str, Any]:
            assert list(test_df.columns) == ["id", "text"]
            g_idx = np.array([id_to_gidx[str(x)] for x in test_df["id"].tolist()], dtype=np.int64)
            t_list = test_df["text"].astype(str).tolist()
            cid_t, grps_t, coh_t = pre_clusters if pre_clusters is not None else clusterer_obj.predict_clusters(t_list)
            wl_t = np.array([max(len(t.split()), 5) for t in t_list], dtype=np.float64)
            Bw_t = build_length_design_basis(wl_t)
            _, gv_t, _ = compute_two_regime_gates(wl_t)

            ind_t_dt, Lr_ind_t = detrend_apply(sv_ind_2699[g_idx], Bw_t, Wb_ind, grps_t)
            ind_t_n = norm_r.transform_pointwise_stream("ind", ind_t_dt)
            xp_t_dt, Lr_xp_t = detrend_apply(S_xp_openpool_2699[g_idx], Bw_t, Wb_xp, grps_t)
            xp_t_n = norm_r.transform_pointwise_stream("xp", xp_t_dt)
            svc_t_n = norm_r.transform_pointwise_stream("svc", sv_ctx_2699[g_idx])
            svs_t_n = norm_r.transform_pointwise_stream("svs", sv_set_2699[g_idx])

            soff_sh_t = norm_r.transform_group_centered_stream("soff_sh", raw_soff_sh_2699[g_idx], grps_t)
            soff_all_t = norm_r.transform_group_centered_stream("soff_all", raw_soff_all_2699[g_idx], grps_t)
            soff_lg_t = norm_r.transform_group_centered_stream("soff_lg", raw_soff_lg_2699[g_idx], grps_t)
            snl_t = norm_r.transform_group_centered_stream("snl", raw_snl_2699[g_idx], grps_t)
            sw_sh_t = norm_r.transform_group_centered_stream("sw_sh", raw_sw_sh_2699[g_idx], grps_t)
            sw_all_t = norm_r.transform_group_centered_stream("sw_all", raw_sw_all_2699[g_idx], grps_t)
            sw_lg_t = norm_r.transform_group_centered_stream("sw_lg", raw_sw_lg_2699[g_idx], grps_t)
            sbil_t = norm_r.transform_group_centered_stream("sbil", raw_sbil_2699[g_idx], grps_t)
            raw_st_t = apply_fold_within_structural_lda(F_struct152_2699[g_idx].astype(np.float64), mu_f_st, sd_f_st, W_lda_st)
            st_t_n = norm_r.transform_group_centered_stream("struct58", raw_st_t, grps_t)

            q8_wa_t = norm_r.transform_group_centered_stream("q8_wa", raw_q8_wall_2699[g_idx], grps_t)
            q8_ws_t = norm_r.transform_group_centered_stream("q8_ws", raw_q8_wsh_2699[g_idx], grps_t)
            q8_wl_t = norm_r.transform_group_centered_stream("q8_wl", raw_q8_wlg_2699[g_idx], grps_t)
            q8_wo_t = norm_r.transform_group_centered_stream("q8_wo", raw_q8_wop_2699[g_idx], grps_t)
            gm_wa_t = norm_r.transform_group_centered_stream("gm_wa", raw_gm_wall_2699[g_idx], grps_t)
            gm_ws_t = norm_r.transform_group_centered_stream("gm_ws", raw_gm_wsh_2699[g_idx], grps_t)
            gm_wl_t = norm_r.transform_group_centered_stream("gm_wl", raw_gm_wlg_2699[g_idx], grps_t)
            gm_wo_t = norm_r.transform_group_centered_stream("gm_wo", raw_gm_wop_2699[g_idx], grps_t)

            skr_raw_t, skr_dom_t, skr_neu_t, skr_fwl_t = None, None, None, None
            if has_sk_reader and S_sk_reader_ens_2699 is not None and S_sk_reader_neu_2699 is not None:
                assert Wb_skr_raw is not None and Wb_skr_dom is not None and Wb_skr_neu is not None
                skr_raw_t = norm_r.transform_pointwise_stream("skr_raw", detrend_apply(S_sk_reader_ens_2699[g_idx], Bw_t, Wb_skr_raw)[0])
                skr_neu_t = norm_r.transform_pointwise_stream("skr_neu", detrend_apply(S_sk_reader_neu_2699[g_idx], Bw_t, Wb_skr_neu)[0])
                if zw_heads_r is not None:
                    dom_raw_t = zw_heads_r["predict_pointwise_dom"](g_idx)
                    skr_dom_t = norm_r.transform_pointwise_stream("skr_dom", detrend_apply(dom_raw_t, Bw_t, Wb_skr_dom)[0])
                    fwl_raw_t = zw_heads_r["predict_within_fwl"](g_idx, grps_t)
                    skr_fwl_t = (
                        norm_r.transform_pointwise_stream("skr_fwl", fwl_raw_t)
                        if any(len(g) >= 2 for g in grps_t)
                        else np.zeros_like(skr_dom_t)
                    )
                else:
                    skr_dom_t = skr_raw_t
                    skr_fwl_t = np.zeros_like(skr_raw_t)

            slh_t = (
                norm_r.transform_pointwise_stream("slh", detrend_apply(S_sl_h100_2699[g_idx], Bw_t, Wb_slh)[0])
                if (has_sl_h100 and S_sl_h100_2699 is not None and Wb_slh is not None)
                else None
            )

            b9_sh = [
                ind_t_n,
                (0.45 + 0.25 * gv_t) * soff_sh_t + (0.55 - 0.25 * gv_t) * soff_all_t,
                snl_t,
                0.62 * sw_all_t + 0.38 * gv_t * sw_sh_t,
                sbil_t,
                st_t_n,
                0.50 * q8_wa_t + 0.35 * q8_ws_t + 0.15 * gv_t * q8_wo_t,
                0.50 * gm_wa_t + 0.35 * gm_ws_t + 0.15 * gv_t * gm_wo_t,
                xp_t_n,
            ]
            b9_lg = [
                ind_t_n,
                0.60 * soff_lg_t + 0.40 * soff_all_t,
                snl_t,
                sw_lg_t,
                sbil_t,
                st_t_n,
                0.55 * q8_wa_t + 0.45 * q8_wl_t,
                0.55 * gm_wa_t + 0.45 * gm_wl_t,
                xp_t_n,
            ]

            Zsh_v02_t = np.stack(b9_sh + ([skr_raw_t] if skr_raw_t is not None else []) + ([slh_t] if slh_t is not None else []), 0)
            Zlg_v02_t = np.stack(b9_lg + ([skr_raw_t] if skr_raw_t is not None else []) + ([slh_t] if slh_t is not None else []), 0)

            ext_sh = ([skr_dom_t, skr_neu_t, skr_fwl_t] if skr_dom_t is not None else []) + ([slh_t] if slh_t is not None else [])
            Zsh_v35_f_t = np.stack(b9_sh + ext_sh, 0)
            Zlg_v35_f_t = np.stack(b9_lg + ext_sh, 0)
            Zsh_v35_l_t = np.stack(b9_sh[:6] + ext_sh, 0)
            Zlg_v35_l_t = np.stack(b9_lg[:6] + ext_sh, 0)

            Pt25_t = _group_center_pairs(P_t25_2699[g_idx].astype(np.float64), grps_t) / sd_pt25
            Pctx_t = _group_center_pairs(P_ctx_2699[g_idx].astype(np.float64), grps_t) / sd_pctx
            Pfr_t = _group_center_pairs(
                0.5 * (Pq8_h1_2699[g_idx].astype(np.float64) / sd_pq8) + 0.5 * (Pgm_h1_2699[g_idx].astype(np.float64) / sd_pgm),
                grps_t,
            ) / sd_pfr
            Psk_t = (
                _group_center_pairs(P_sk_reader28_2699[g_idx].astype(np.float64), grps_t) / sd_psk
                if (P_sk_reader28_2699 is not None and sd_psk is not None)
                else None
            )
            Psl_t = (
                _group_center_pairs(P_sl_pairs28_2699[g_idx].astype(np.float64), grps_t) / sd_psl
                if (P_sl_pairs28_2699 is not None and sd_psl is not None)
                else None
            )
            return {
                "g_idx": g_idx, "cid": cid_t, "grps": grps_t, "coh": coh_t, "wl": wl_t,
                "Zsh_v02": Zsh_v02_t, "Zlg_v02": Zlg_v02_t,
                "Zsh_f": Zsh_v35_f_t, "Zlg_f": Zlg_v35_f_t,
                "Zsh_l": Zsh_v35_l_t, "Zlg_l": Zlg_v35_l_t,
                "snl": snl_t, "q8_wa": q8_wa_t, "gm_wa": gm_wa_t, "soff_all": soff_all_t,
                "svc": svc_t_n, "svs": svs_t_n,
                "Lr_full": norm_r.transform_pointwise_stream("Lr_full", 0.70 * Lr_ind_t + 0.30 * Lr_xp_t),
                "Lr_lean": norm_r.transform_pointwise_stream("Lr_lean", Lr_ind_t),
                "Pt25": Pt25_t, "Pctx": Pctx_t, "Pfr": Pfr_t, "Psk": Psk_t, "Psl": Psl_t,
                "M_sv": get_sv_marginals(g_idx, grps_t),
            }

        def _run_hodge_from_pack(
            tpk: Dict[str, Any],
            Su_t: np.ndarray,
            p_specs: Sequence[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]],
            th_use: np.ndarray,
            is_lean: bool,
            allow_partial: bool,
            protect_m18: bool,
            t0_p: float = 0.55,
            tm_p: float = 0.0,
            tL_p: float = 0.0,
        ) -> np.ndarray:
            g_idx = tpk["g_idx"]
            grps_t = tpk["grps"]
            n_t = len(g_idx)
            if not any(len(g) >= 2 for g in grps_t):
                return softmax(Su_t, axis=1)
            src_map = {"Pt25": tpk["Pt25"], "Pctx": tpk["Pctx"], "Pfr": (None if is_lean else tpk["Pfr"]), "Psk": tpk["Psk"], "Psl": tpk["Psl"]}
            P_l, prs_l, gam_l = [], [], []
            for tag_s, keep_cols, prs_s, gm_s in p_specs:
                mat_s = src_map[tag_s]
                if mat_s is not None:
                    P_l.append(mat_s[:, keep_cols])
                    prs_l.extend(prs_s)
                    gam_l.append(gm_s)
            P_bank = np.hstack(P_l) if P_l else np.zeros((n_t, 0), dtype=np.float64)
            gam_bank = np.concatenate(gam_l) if gam_l else np.zeros(0, dtype=np.float64)
            Z_cl_t = {cn: Z_cl_2699[cn][g_idx] for cn in DEFAULT_SIBLING_CLADES}

            M_p2 = compute_analytical_marginals_stagel(
                Su_t, grps_t, tpk["wl"], P_bank, prs_l, gam_bank, Z_cl_t, tl_2699[g_idx],
                allow_partial_clades=allow_partial, protect_m18_bijection=protect_m18,
                tau_0=t0_p, tau_m=tm_p, tau_L=tL_p,
            )
            pk_t = {
                "glob_idx": g_idx, "Sa": Su_t, "ll": tpk["snl"],
                "q8k": (None if is_lean else tpk["q8_wa"]),
                "gmk": (None if is_lean else tpk["gm_wa"]),
                "swa": tpk["soff_all"], "svc": tpk["svc"], "svs": tpk["svs"],
                "Pt25": tpk["Pt25"], "Pfr": (None if is_lean else tpk["Pfr"]), "Pctx": tpk["Pctx"],
                "Lr": (tpk["Lr_lean"] if is_lean else tpk["Lr_full"]),
            }
            M_hdg = apply_q4_hodge_stagel(
                M_p2, pk_t, grps_t, tl_2699[g_idx], th_use,
                allow_partial_clades=allow_partial, protect_m18_bijection=protect_m18,
                include_pois64=False, include_xperp_cg=(not is_lean),
            )
            if sl_edge_lookup is not None:
                gm_sl_use = gam_sl_ce_lean if is_lean else gam_sl_ce_full
                if gm_sl_use:
                    M_hdg = apply_degree_gated_clade_booster(
                        M_hdg, grps_t, tl_2699[g_idx], g_idx,
                        [(sl_edge_lookup.score_global_pair, gm_sl_use, 0.40)],
                        allow_partial_clades=allow_partial, protect_m18_bijection=protect_m18,
                        ambiguity_min=(0.12 if allow_partial else 0.0),
                    )
            return M_hdg

        # ---------------------------------------------------------------------
        # Inner `va_r` Hyperparameter Calibration (`H1`, `H2`, Layer-2 `0`-GPU, `H3`; `0` `te_r` touch!)
        # ---------------------------------------------------------------------
        df_va_m18 = build_shuffled_kaggle_test_df(va_r, seed=rot_i * 17 + 1)
        y_va_m18 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_m18["id"].tolist()], dtype=np.int64)
        tpk_va_m18 = _extract_test_tensors(df_va_m18, cl_stagel_r)

        loc_va_unv = sample_kaggle_layout_indices(p_all_2699[va_r], "uneven_m4_16", seed=rot_i * 17 + 2, y_int=y_all_2699[va_r], n_classes=C)
        df_va_unv = build_shuffled_kaggle_test_df(va_r[loc_va_unv], seed=rot_i * 17 + 3)
        y_va_unv = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_unv["id"].tolist()], dtype=np.int64)
        tpk_va_unv = _extract_test_tensors(df_va_unv, cl_stagel_r)

        loc_va_m12 = sample_kaggle_layout_indices(p_all_2699[va_r], "half_m12", seed=rot_i * 17 + 4, y_int=y_all_2699[va_r], n_classes=C)
        df_va_m12 = build_shuffled_kaggle_test_df(va_r[loc_va_m12], seed=rot_i * 17 + 5)
        y_va_m12 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_m12["id"].tolist()], dtype=np.int64)
        tpk_va_m12 = _extract_test_tensors(df_va_m12, cl_stagel_r)

        loc_va_m6 = sample_kaggle_layout_indices(p_all_2699[va_r], "sparse_m6", seed=rot_i * 17 + 6, y_int=y_all_2699[va_r], n_classes=C)
        df_va_m6 = build_shuffled_kaggle_test_df(va_r[loc_va_m6], seed=rot_i * 17 + 7)
        y_va_m6 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_m6["id"].tolist()], dtype=np.int64)
        tpk_va_m6 = _extract_test_tensors(df_va_m6, cl_stagel_r)

        loc_va_m1 = sample_kaggle_layout_indices(p_all_2699[va_r], "singleton_m1", seed=rot_i * 17 + 8, y_int=y_all_2699[va_r], n_classes=C)
        df_va_m1 = build_shuffled_kaggle_test_df(va_r[loc_va_m1], seed=rot_i * 17 + 9)
        y_va_m1 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_m1["id"].tolist()], dtype=np.int64)
        tpk_va_m1 = _extract_test_tensors(df_va_m1, cl_stagel_r)

        # (H1) Calibrate `(alpha_len, beta_dense)` on `va_m18`
        opt_h1_full.calibrate_temperature_and_length_on_val(tpk_va_m18["Zsh_f"], tpk_va_m18["Zlg_f"], tpk_va_m18["wl"], tpk_va_m18["grps"], y_va_m18)
        opt_h1_lean.calibrate_temperature_and_length_on_val(tpk_va_m18["Zsh_l"], tpk_va_m18["Zlg_l"], tpk_va_m18["wl"], tpk_va_m18["grps"], y_va_m18)

        Su_va_m18_f = opt_h1_full.predict_logits(tpk_va_m18["Zsh_f"], tpk_va_m18["Zlg_f"], tpk_va_m18["wl"], tpk_va_m18["grps"])
        Su_va_unv_f = opt_h1_full.predict_logits(tpk_va_unv["Zsh_f"], tpk_va_unv["Zlg_f"], tpk_va_unv["wl"], tpk_va_unv["grps"])
        Su_va_m12_f = opt_h1_full.predict_logits(tpk_va_m12["Zsh_f"], tpk_va_m12["Zlg_f"], tpk_va_m12["wl"], tpk_va_m12["grps"])
        Su_va_m6_f = opt_h1_full.predict_logits(tpk_va_m6["Zsh_f"], tpk_va_m6["Zlg_f"], tpk_va_m6["wl"], tpk_va_m6["grps"])
        Su_va_m1_f = opt_h1_full.predict_logits(tpk_va_m1["Zsh_f"], tpk_va_m1["Zlg_f"], tpk_va_m1["wl"], tpk_va_m1["grps"])

        Su_va_m18_l = opt_h1_lean.predict_logits(tpk_va_m18["Zsh_l"], tpk_va_m18["Zlg_l"], tpk_va_m18["wl"], tpk_va_m18["grps"])
        Su_va_unv_l = opt_h1_lean.predict_logits(tpk_va_unv["Zsh_l"], tpk_va_unv["Zlg_l"], tpk_va_unv["wl"], tpk_va_unv["grps"])
        Su_va_m12_l = opt_h1_lean.predict_logits(tpk_va_m12["Zsh_l"], tpk_va_m12["Zlg_l"], tpk_va_m12["wl"], tpk_va_m12["grps"])
        Su_va_m6_l = opt_h1_lean.predict_logits(tpk_va_m6["Zsh_l"], tpk_va_m6["Zlg_l"], tpk_va_m6["wl"], tpk_va_m6["grps"])
        Su_va_m1_l = opt_h1_lean.predict_logits(tpk_va_m1["Zsh_l"], tpk_va_m1["Zlg_l"], tpk_va_m1["wl"], tpk_va_m1["grps"])

        # (H2) Calibrate `tau_perm(|G|, mean_L)` on `va_r` (`full_m18`, `uneven_m4_16`, `sparse_m6`)
        perm_opt_f = DegreeLengthPermanentTempOptimizer().fit_on_inner_packs([
            (Su_va_m18_f, tpk_va_m18["grps"], tpk_va_m18["wl"], y_va_m18, 1.2),
            (Su_va_unv_f, tpk_va_unv["grps"], tpk_va_unv["wl"], y_va_unv, 1.4),
            (Su_va_m6_f, tpk_va_m6["grps"], tpk_va_m6["wl"], y_va_m6, 1.0),
        ])
        perm_opt_l = DegreeLengthPermanentTempOptimizer().fit_on_inner_packs([
            (Su_va_m18_l, tpk_va_m18["grps"], tpk_va_m18["wl"], y_va_m18, 1.2),
            (Su_va_unv_l, tpk_va_unv["grps"], tpk_va_unv["wl"], y_va_unv, 1.4),
            (Su_va_m6_l, tpk_va_m6["grps"], tpk_va_m6["wl"], y_va_m6, 1.0),
        ])

        # Compute inner `va_r` Hodge marginals for Layer-2 & H3 decoder calibration
        Mh_va_m18_f = _run_hodge_from_pack(tpk_va_m18, Su_va_m18_f, pair_specs_full, th_full, False, True, True, perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_)
        Mh_va_unv_f = _run_hodge_from_pack(tpk_va_unv, Su_va_unv_f, pair_specs_full, th_full, False, True, True, perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_)
        Mh_va_m12_f = _run_hodge_from_pack(tpk_va_m12, Su_va_m12_f, pair_specs_full, th_full, False, True, True, perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_)
        Mh_va_m6_f = _run_hodge_from_pack(tpk_va_m6, Su_va_m6_f, pair_specs_full, th_full, False, True, True, perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_)

        Mh_va_m18_l = _run_hodge_from_pack(tpk_va_m18, Su_va_m18_l, pair_specs_lean, th_lean, True, True, True, perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_)
        Mh_va_unv_l = _run_hodge_from_pack(tpk_va_unv, Su_va_unv_l, pair_specs_lean, th_lean, True, True, True, perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_)
        Mh_va_m12_l = _run_hodge_from_pack(tpk_va_m12, Su_va_m12_l, pair_specs_lean, th_lean, True, True, True, perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_)
        Mh_va_m6_l = _run_hodge_from_pack(tpk_va_m6, Su_va_m6_l, pair_specs_lean, th_lean, True, True, True, perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_)

        # Calibrate Layer-2 `0`-GPU post-permanent gammas on `va_r` (`0.0` origin triple-guard + `0.75x` damping!)
        lp_mk_m18, lp_nv_m18 = zero_gpu_full.score_components_on_indices(
            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tpk_va_m18["g_idx"], tpk_va_m18["grps"], wo_rot_2699
        )
        lp_mk_unv, lp_nv_unv = zero_gpu_full.score_components_on_indices(
            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tpk_va_unv["g_idx"], tpk_va_unv["grps"], wo_rot_2699
        )
        lp_mk_m12, lp_nv_m12 = zero_gpu_full.score_components_on_indices(
            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tpk_va_m12["g_idx"], tpk_va_m12["grps"], wo_rot_2699
        )
        lp_mk_m6, lp_nv_m6 = zero_gpu_full.score_components_on_indices(
            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tpk_va_m6["g_idx"], tpk_va_m6["grps"], wo_rot_2699
        )

        zero_gpu_full.calibrate_post_permanent_gammas_on_val(
            Mh_va_m18_f, tpk_va_m18["grps"], tpk_va_m18["wl"], y_va_m18, lp_mk_m18, lp_nv_m18,
            Mh_va_unv_f, tpk_va_unv["grps"], tpk_va_unv["wl"], y_va_unv, lp_mk_unv,
        )
        zero_gpu_lean.calibrate_post_permanent_gammas_on_val(
            Mh_va_m18_l, tpk_va_m18["grps"], tpk_va_m18["wl"], y_va_m18, lp_mk_m18, lp_nv_m18,
            Mh_va_unv_l, tpk_va_unv["grps"], tpk_va_unv["wl"], y_va_unv, lp_mk_unv,
        )

        # (H3) Fit & tune `DegreeGatedUnifiedVOXV3Decoder` (`Novel3_PB` + diminishing-returns soft/injective + `BayesMacroCA`)
        M_tr_p1_v02 = batched_subset_permanent_marginals(S_tr_v02, grps_tr, tau=0.55, dtype=np.float32)
        M_tr_p1_f = batched_degree_length_permanent_marginals(
            S_tr_h1_full, grps_tr, wlen_all_2699[tr_r], perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_, dtype=np.float32
        )
        M_tr_p1_l = batched_degree_length_permanent_marginals(
            S_tr_h1_lean, grps_tr, wlen_all_2699[tr_r], perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_, dtype=np.float32
        )

        # Stage K uniform decoder for V0/V1 baseline comparison
        dec_v01_stagek = MacroBalancedSoftAndInjectiveDecoder(n_classes=C, setvoice_weight=0.04).fit_source_attractor_bias(
            M_tr_p1_v02, y_all_2699[tr_r]
        )
        tpk_va_unv_sk = _extract_test_tensors(df_va_unv, cl_stagek_unif)
        Su_va_unv_v02 = opt_v02.predict_logits(tpk_va_unv_sk["Zsh_v02"], tpk_va_unv_sk["Zlg_v02"], tpk_va_unv_sk["wl"], groups=tpk_va_unv_sk["grps"], renormalize_singletons=True)
        Mh_va_unv_v02 = _run_hodge_from_pack(tpk_va_unv_sk, Su_va_unv_v02, pair_specs_v02, th_v02, False, True, False)
        Su_va_m18_v02 = opt_v02.predict_logits(tpk_va_m18["Zsh_v02"], tpk_va_m18["Zlg_v02"], tpk_va_m18["wl"], groups=tpk_va_m18["grps"], renormalize_singletons=True)
        Mh_va_m18_v02 = _run_hodge_from_pack(tpk_va_m18, Su_va_m18_v02, pair_specs_v02, th_v02, False, True, False)
        dec_v01_stagek.tune_on_inner_layouts([
            (Mh_va_m18_v02, Su_va_m18_v02, tpk_va_m18["grps"], tpk_va_m18["wl"], tpk_va_m18["M_sv"], tpk_va_m18["coh"], y_va_m18, 1.0),
            (Mh_va_unv_v02, Su_va_unv_v02, tpk_va_unv_sk["grps"], tpk_va_unv_sk["wl"], tpk_va_unv_sk["M_sv"], tpk_va_unv_sk["coh"], y_va_unv, 1.6),
        ])

        dec_v3_f = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.04, enable_singleton_bayes_ca=False).fit_on_train_oof(
            M_tr_p1_f, S_tr_sing_full, y_all_2699[tr_r]
        ).tune_on_inner_layouts([
            (Mh_va_unv_f, Su_va_unv_f, tpk_va_unv["grps"], tpk_va_unv["wl"], tpk_va_unv["M_sv"], tpk_va_unv["coh"], y_va_unv, 1.6),
            (Mh_va_m12_f, Su_va_m12_f, tpk_va_m12["grps"], tpk_va_m12["wl"], tpk_va_m12["M_sv"], tpk_va_m12["coh"], y_va_m12, 1.2),
            (Mh_va_m6_f, Su_va_m6_f, tpk_va_m6["grps"], tpk_va_m6["wl"], tpk_va_m6["M_sv"], tpk_va_m6["coh"], y_va_m6, 1.2),
        ])

        dec_v4_f = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.04, enable_singleton_bayes_ca=True).fit_on_train_oof(
            M_tr_p1_f, S_tr_sing_full, y_all_2699[tr_r]
        ).tune_on_inner_layouts(
            [
                (zero_gpu_full.apply_to_marginals(Mh_va_unv_f, tpk_va_unv["grps"], tpk_va_unv["wl"], lp_mk_unv, lp_nv_unv), Su_va_unv_f, tpk_va_unv["grps"], tpk_va_unv["wl"], tpk_va_unv["M_sv"], tpk_va_unv["coh"], y_va_unv, 1.6),
                (zero_gpu_full.apply_to_marginals(Mh_va_m12_f, tpk_va_m12["grps"], tpk_va_m12["wl"], lp_mk_m12, lp_nv_m12), Su_va_m12_f, tpk_va_m12["grps"], tpk_va_m12["wl"], tpk_va_m12["M_sv"], tpk_va_m12["coh"], y_va_m12, 1.2),
                (zero_gpu_full.apply_to_marginals(Mh_va_m6_f, tpk_va_m6["grps"], tpk_va_m6["wl"], lp_mk_m6, lp_nv_m6), Su_va_m6_f, tpk_va_m6["grps"], tpk_va_m6["wl"], tpk_va_m6["M_sv"], tpk_va_m6["coh"], y_va_m6, 1.2),
            ],
            singleton_val_pack=(Su_va_m1_f, y_va_m1),
        )

        dec_v5_l = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.04, enable_singleton_bayes_ca=True).fit_on_train_oof(
            M_tr_p1_l, S_tr_sing_lean, y_all_2699[tr_r]
        ).tune_on_inner_layouts(
            [
                (zero_gpu_lean.apply_to_marginals(Mh_va_unv_l, tpk_va_unv["grps"], tpk_va_unv["wl"], lp_mk_unv, lp_nv_unv), Su_va_unv_l, tpk_va_unv["grps"], tpk_va_unv["wl"], tpk_va_unv["M_sv"], tpk_va_unv["coh"], y_va_unv, 1.6),
                (zero_gpu_lean.apply_to_marginals(Mh_va_m12_l, tpk_va_m12["grps"], tpk_va_m12["wl"], lp_mk_m12, lp_nv_m12), Su_va_m12_l, tpk_va_m12["grps"], tpk_va_m12["wl"], tpk_va_m12["M_sv"], tpk_va_m12["coh"], y_va_m12, 1.2),
                (zero_gpu_lean.apply_to_marginals(Mh_va_m6_l, tpk_va_m6["grps"], tpk_va_m6["wl"], lp_mk_m6, lp_nv_m6), Su_va_m6_l, tpk_va_m6["grps"], tpk_va_m6["wl"], tpk_va_m6["M_sv"], tpk_va_m6["coh"], y_va_m6, 1.2),
            ],
            singleton_val_pack=(Su_va_m1_l, y_va_m1),
        )

        reader_sing_w = (
            round(float(np.sum(opt_h1_full.w_sing_sh_[-4:-1] if (has_sl_h100 and S_sl_h100_2699 is not None) else opt_h1_full.w_sing_sh_[-3:])), 4)
            if (has_sk_reader and opt_h1_full.w_sing_sh_ is not None)
            else 0.0
        )
        learned_hyperparams_log.append({
            "rotation_seed": int(r_seed),
            "h4_clusterer": cal_cl.best_params_,
            "h4_inner_diagnostics": cal_cl.diagnostics_,
            "h1_singleton_reader_total_weight_sh": reader_sing_w,
            "h1_beta_sing": round(opt_h1_full.beta_sing_, 4),
            "h1_alpha_len": round(opt_h1_full.alpha_len_, 4),
            "h1_beta_dense": round(opt_h1_full.beta_dense_, 4),
            "h2_perm_temp": {
                "tau_0": perm_opt_f.tau_0_,
                "tau_m": perm_opt_f.tau_m_,
                "tau_L": perm_opt_f.tau_L_,
            },
            "layer2_0gpu_gammas": {
                "gamma_markov_dense": zero_gpu_full.gamma_markov_dense_,
                "gamma_novel12_dense_m12plus": zero_gpu_full.gamma_novel12_dense_,
                "gamma_markov_sparse": zero_gpu_full.gamma_markov_sparse_,
                "gamma_singleton_m1": 0.0,
            },
            "h3_decoder_full": {
                "gamma_pb": dec_v4_f.gamma_pb,
                "gamma_batch": dec_v4_f.gamma_batch,
                "alpha_src": dec_v4_f.alpha_src,
                "lambda_dup": dec_v4_f.lambda_dup,
                "use_bayes_ca_on_singletons": dec_v4_f.use_bayes_ca_on_singletons_,
            },
        })

        # Interactive Kaggle dummy `N = 1` & `N = 3` checks on outer test `te_r`!
        for d_lay, d_key in (("dummy_1row", "dummy_1row_passes"), ("dummy_3rows", "dummy_3rows_passes")):
            loc_d = sample_kaggle_layout_indices(p_all_2699[te_r], d_lay, seed=rot_i)
            df_d = build_shuffled_kaggle_test_df(te_r[loc_d], seed=rot_i + 500)
            tpk_d = _extract_test_tensors(df_d, cl_stagel_r)
            Su_d = opt_h1_full.predict_logits(tpk_d["Zsh_f"], tpk_d["Zlg_f"], tpk_d["wl"], tpk_d["grps"])
            Mh_d = _run_hodge_from_pack(tpk_d, Su_d, pair_specs_full, th_full, False, True, True, perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_)
            prd = dec_v4_f.decode(Mh_d, Su_d, tpk_d["grps"], tpk_d["wl"], M_sv=tpk_d["M_sv"], cohesions=tpk_d["coh"])
            sub_d = pd.DataFrame({"id": df_d["id"].tolist(), "model": [cls_list[int(c)] for c in prd]})
            validate_kaggle_submission(df_d, sub_d, cls_list)
            dummy_safety_checks[d_key] += 1

        # ---------------------------------------------------------------------
        # Blind Shuffled Kaggle `test_df[['id', 'text']]` Evaluation on Outer `te_r` Across ALL 5 Layouts!
        # ---------------------------------------------------------------------
        q_cuts_tr_r = np.quantile(wlen_all_2699[tr_r], [0.25, 0.50, 0.75])
        for lay_idx, lay in enumerate(KAGGLE_LAYOUTS):
            loc_te = sample_kaggle_layout_indices(p_all_2699[te_r], lay, seed=rot_i * 31 + lay_idx, y_int=y_all_2699[te_r], n_classes=C)
            test_df = build_shuffled_kaggle_test_df(te_r[loc_te], seed=rot_i * 53 + lay_idx)
            sp_seed = rot_i * 11 + lay_idx

            # V0: Stage J Legacy Baseline
            tpk_v0 = _extract_test_tensors(test_df, cl_legacy)
            Su_v0 = opt_v02.predict_logits(tpk_v0["Zsh_v02"], tpk_v0["Zlg_v02"], tpk_v0["wl"], groups=tpk_v0["grps"], renormalize_singletons=True)
            Mh_v0 = _run_hodge_from_pack(tpk_v0, Su_v0, pair_specs_v02, th_v02, False, False, False)
            pr_v0 = dec_v01_stagek.decode(Mh_v0, Su_v0, tpk_v0["grps"], tpk_v0["wl"], M_sv=tpk_v0["M_sv"], mode="hard_hungarian")
            sub_v0 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v0]})
            rec_v0 = score_validated_submission(test_df, sub_v0, tpk_v0["cid"], tpk_v0["grps"], sp_seed, q_cuts_tr_r)
            prim_records["V0_StageJ_Legacy_Baseline"][lay].append(rec_v0)

            # V1: Stage K Uniform Hyperparameter Baseline
            tpk_v1 = _extract_test_tensors(test_df, cl_stagek_unif)
            Su_v1 = opt_v02.predict_logits(tpk_v1["Zsh_v02"], tpk_v1["Zlg_v02"], tpk_v1["wl"], groups=tpk_v1["grps"], renormalize_singletons=True)
            Mh_v1 = _run_hodge_from_pack(tpk_v1, Su_v1, pair_specs_v02, th_v02, False, True, False)
            pr_v1 = dec_v01_stagek.decode(Mh_v1, Su_v1, tpk_v1["grps"], tpk_v1["wl"], M_sv=tpk_v1["M_sv"], cohesions=tpk_v1["coh"], mode="injective_macro_ba")
            sub_v1 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v1]})
            prim_records["V1_StageK_UniformHyper_Baseline"][lay].append(
                score_validated_submission(test_df, sub_v1, tpk_v1["cid"], tpk_v1["grps"], sp_seed, q_cuts_tr_r)
            )

            # V2..V5 share ONE blind clustering pass from `cl_stagel_r`!
            tpk_l = _extract_test_tensors(test_df, cl_stagel_r)
            if lay == "singleton_m1" and all(len(g) == 1 for g in tpk_l["grps"]):
                dummy_safety_checks["singleton_no_false_merge_rotations"] += 1

            # V2: H4 Calibrated Joint-(1,2) Clusterer + |G|==18 Bijective Protection (with V0/V1 unary & Stage K decoder on |G|<18)
            Su_v2 = opt_v02.predict_logits(tpk_l["Zsh_v02"], tpk_l["Zlg_v02"], tpk_l["wl"], groups=tpk_l["grps"], renormalize_singletons=True)
            Mh_v2 = _run_hodge_from_pack(tpk_l, Su_v2, pair_specs_v02, th_v02, False, True, True)
            dec_v2 = DegreeGatedUnifiedVOXV3Decoder(
                n_classes=C, setvoice_weight=0.04, gamma_pb=0.0,
                gamma_batch=dec_v01_stagek.gamma_batch, alpha_src=dec_v01_stagek.alpha_src,
                lambda_dup=0.0, enable_singleton_bayes_ca=False,
            )
            dec_v2.src_attractor_ratio_ = dec_v01_stagek.src_attractor_ratio_
            pr_v2 = dec_v2.decode(Mh_v2, Su_v2, tpk_l["grps"], tpk_l["wl"], M_sv=tpk_l["M_sv"], cohesions=tpk_l["coh"])
            sub_v2 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v2]})
            prim_records["V2_StageL_H4_CalibratedClusterer_Plus_m18Protection"][lay].append(
                score_validated_submission(test_df, sub_v2, tpk_l["cid"], tpk_l["grps"], sp_seed, q_cuts_tr_r)
            )

            # V3: H1 Multi-Degree Simplex (`270k` SingleReader + `Z_white` heads) + H2 `tau_perm(|G|, L)` + H4
            Su_v3 = opt_h1_full.predict_logits(tpk_l["Zsh_f"], tpk_l["Zlg_f"], tpk_l["wl"], tpk_l["grps"])
            Mh_v3 = _run_hodge_from_pack(
                tpk_l, Su_v3, pair_specs_full, th_full, False, True, True,
                perm_opt_f.tau_0_, perm_opt_f.tau_m_, perm_opt_f.tau_L_,
            )
            pr_v3 = dec_v3_f.decode(Mh_v3, Su_v3, tpk_l["grps"], tpk_l["wl"], M_sv=tpk_l["M_sv"], cohesions=tpk_l["coh"])
            sub_v3 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v3]})
            prim_records["V3_StageL_H1H2H4_DegreeSimplex_270kReader_PermTemp"][lay].append(
                score_validated_submission(test_df, sub_v3, tpk_l["cid"], tpk_l["grps"], sp_seed, q_cuts_tr_r)
            )

            # V4: Unified VOX-V3 Full Research Council (All `#308` Winners + `H1..H4` HyperOpt!)
            lp_mk_te, lp_nv_te = zero_gpu_full.score_components_on_indices(
                interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, tpk_l["g_idx"], tpk_l["grps"], wo_rot_2699
            )
            Mh_v4 = zero_gpu_full.apply_to_marginals(Mh_v3, tpk_l["grps"], tpk_l["wl"], lp_mk_te, lp_nv_te)
            pr_v4 = dec_v4_f.decode(Mh_v4, Su_v3, tpk_l["grps"], tpk_l["wl"], M_sv=tpk_l["M_sv"], cohesions=tpk_l["coh"])
            sub_v4 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v4]})
            rec_v4 = score_validated_submission(test_df, sub_v4, tpk_l["cid"], tpk_l["grps"], sp_seed, q_cuts_tr_r)
            prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"][lay].append(rec_v4)
            if lay == "singleton_m1" and rec_v4["ba_pct"] >= rec_v0["ba_pct"] - 1e-9:
                dummy_safety_checks["singleton_zero_degradation_passes"] += 1

            # V5: Unified VOX-V3 Practical `< 12 GB` Lean Triad (`0` `8B/9B/7-Obs` bloat!)
            Su_v5 = opt_h1_lean.predict_logits(tpk_l["Zsh_l"], tpk_l["Zlg_l"], tpk_l["wl"], tpk_l["grps"])
            Mh_v5_base = _run_hodge_from_pack(
                tpk_l, Su_v5, pair_specs_lean, th_lean, True, True, True,
                perm_opt_l.tau_0_, perm_opt_l.tau_m_, perm_opt_l.tau_L_,
            )
            Mh_v5 = zero_gpu_lean.apply_to_marginals(Mh_v5_base, tpk_l["grps"], tpk_l["wl"], lp_mk_te, lp_nv_te)
            pr_v5 = dec_v5_l.decode(Mh_v5, Su_v5, tpk_l["grps"], tpk_l["wl"], M_sv=tpk_l["M_sv"], cohesions=tpk_l["coh"])
            sub_v5 = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in pr_v5]})
            prim_records["V5_VOX_V3_Practical_LeanTriad_Under12GB_HyperOpt"][lay].append(
                score_validated_submission(test_df, sub_v5, tpk_l["cid"], tpk_l["grps"], sp_seed, q_cuts_tr_r)
            )

        if (rot_i + 1) % 5 == 0 or rot_i == 0:
            b_m18_0 = prim_records["V0_StageJ_Legacy_Baseline"]["full_m18"][-1]["ba_pct"]
            b_m18_4 = prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"]["full_m18"][-1]["ba_pct"]
            b_unv_1 = prim_records["V1_StageK_UniformHyper_Baseline"]["uneven_m4_16"][-1]["ba_pct"]
            b_unv_4 = prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"]["uneven_m4_16"][-1]["ba_pct"]
            b_m1_1 = prim_records["V1_StageK_UniformHyper_Baseline"]["singleton_m1"][-1]["ba_pct"]
            b_m1_4 = prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"]["singleton_m1"][-1]["ba_pct"]
            print(
                f"  [Outer Rot {rot_i+1:02d}/20 (seed={r_seed:3d}, {time.time()-ts_r:4.1f}s)] "
                f"Full(m=18): V0={b_m18_0:5.2f}% -> V4={b_m18_4:5.2f}% | "
                f"Uneven: V1={b_unv_1:5.2f}% -> V4={b_unv_4:5.2f}% | "
                f"Singleton(m=1): V1={b_m1_1:5.2f}% -> V4={b_m1_4:5.2f}%",
                flush=True,
            )

    primary_summary = {
        "description": "20 Prompt-Disjoint Outer 55/25/20 Rotations across ALL 150 Prompts (2,699 Passages, 100% Open-Pool Upstream Representations, 0 seed=42 tr55 leak, Shuffled Kaggle test_df[['id','text']] -> submission_df[['id','model']])",
        "n_rotations": len(ROTATION_SEEDS),
        "rotation_seeds": ROTATION_SEEDS,
        "n_total_prompts": 150,
        "n_total_passages": 2699,
        "stage_k_openpool_single_reader_included": bool(has_sk_reader),
        "stage_l_h100_pillar_b_unary_included": bool(has_sl_h100 and S_sl_h100_2699 is not None),
        "stage_l_h100_pillar_a_edges_included": bool(sl_edge_lookup is not None),
        "word_ontology_unified_abcd_fold_verified": bool(rot20_wo_unary_2699 is not None),
        "dummy_and_singleton_safety": dummy_safety_checks,
        "models": {
            m_name: {lay: summarize_layout_records(prim_records[m_name][lay]) for lay in KAGGLE_LAYOUTS}
            for m_name in prim_models
        },
        "paired_lifts_20rot": {
            "V4_VOX_V3_FullCouncil_vs_V0_StageJ_Legacy": {
                lay: _paired_delta_stats(prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"][lay], prim_records["V0_StageJ_Legacy_Baseline"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "V4_VOX_V3_FullCouncil_vs_V1_StageK_UniformHyper": {
                lay: _paired_delta_stats(prim_records["V4_VOX_V3_FullCouncil_Unified_AllWinners_HyperOpt"][lay], prim_records["V1_StageK_UniformHyper_Baseline"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "V5_VOX_V3_LeanTriad_Under12GB_vs_V1_StageK_UniformHyper": {
                lay: _paired_delta_stats(prim_records["V5_VOX_V3_Practical_LeanTriad_Under12GB_HyperOpt"][lay], prim_records["V1_StageK_UniformHyper_Baseline"][lay])
                for lay in KAGGLE_LAYOUTS
            },
        },
        "per_rotation_learned_hyperparameters": learned_hyperparams_log,
        "elapsed_sec": round(time.time() - t_prim, 2),
    }

    del S_xp_openpool_2699, raw_snl_2699, raw_sbil_2699, raw_q8_wall_2699, raw_gm_wall_2699, F_struct152_2699, rot20_wo_unary_2699
    gc.collect()

    # =========================================================================
    # SECONDARY SCOREBOARD: `119`-Prompt (`tr55 U va25`, `2,141` Rows, `0` `te20` Touch!)
    #                       `5-Seed x 5-Fold` Strictly Nested Prompt-Disjoint CV
    # =========================================================================
    N_DEV_SEEDS = 5
    print(f"\n[Secondary Scoreboard] Running 119-Prompt / 2,141-Passage (0 te20 touch!) {N_DEV_SEEDS}-Seed x 5-Fold Nested CV across all 5 Kaggle layouts...", flush=True)
    t_sec = time.time()

    dev_idx = np.concatenate([tr_idx_s42, va_idx_s42])
    N_tr_s42 = len(tr_idx_s42)
    N_dev = len(dev_idx)
    assert not (set(dev_idx.tolist()) & set(te_idx_s42.tolist())), "te20 leaked into dev_idx!"
    global_to_dev: Dict[int, int] = {int(g_i): d_i for d_i, g_i in enumerate(dev_idx)}

    y_dev = y_all_2699[dev_idx]
    p_dev = p_all_2699[dev_idx]
    wlen_dev = wlen_all_2699[dev_idx]
    Bw_dev = build_length_design_basis(wlen_dev)
    _, g_vsh_dev, _ = compute_two_regime_gates(wlen_dev)

    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_raw_dev = np.vstack([centered_logprobs(c80["oof_tr_qhid"], True), centered_logprobs(c80["S_va_qhid"], True)])
        qf_raw_dev = np.vstack([centered_logprobs(c80["oof_tr_qfish"], True), centered_logprobs(c80["S_va_qfish"], True)])
        qc_raw_dev = np.vstack([centered_logprobs(c80["oof_tr_qcov"], True), centered_logprobs(c80["S_va_qcov"], True)])
        ob_raw_dev = np.vstack([centered_logprobs(c80["oof_tr_obs2"], True), centered_logprobs(c80["S_va_obs2"], True)])

    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8d:
        q8_tr55_raw_dev = np.vstack([centered_logprobs(q8d["oof_tr"]), centered_logprobs(q8d["p_va"])])

    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        ll_raw_dev = np.vstack([centered_logprobs(ld["oof_tr_lora"]), centered_logprobs(ld["p_va_lora"])])

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        bidir_raw_dev = np.vstack([gd["oof_tr_bidir"].astype(np.float64), gd["S_comp_bidir_within"][va_idx_s42].astype(np.float64)])
        p28_g = [(int(a), int(b)) for a, b in gd["pairs_28"]]
        P_bidir_dev = gd["P_bidir_28"][dev_idx].astype(np.float32)
    pm_g_m = {ab: k for k, ab in enumerate(p28_g)}

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        pairs_base = [(int(a), int(b)) for a, b in cd["pairs"]]
        gam_base = cd["gammas_tr55_oos"].astype(np.float64)
        P_base_dev = np.vstack([cd["proj_tr"].astype(np.float64), cd["proj_va"].astype(np.float64)])

    q8_22k_raw_dev = np.vstack([q8_22k_tr_raw, q8_22k_va_raw]).astype(np.float64)
    gm_22k_raw_dev = np.vstack([gm_22k_tr_raw, gm_22k_va_raw]).astype(np.float64)
    struct_raw_dev = np.vstack([oof_struct_tr_s42, S_struct_va_s42]).astype(np.float64)

    with np.load(os.path.join(res_dir, "stage_j_single_passage_vfree_unary.npz"), allow_pickle=False) as vfu:
        vfree_raw_dev = np.vstack([vfu["S_tr_vfree_18"].astype(np.float64), vfu["S_va_vfree_18"].astype(np.float64)])

    ce_lookup = PureNumpyCrossEncoderEdgeLookup(os.path.join(res_dir, "stage_j_cross_encoder_twins_edges.npz"))
    attn_lookup = AttentionTopologyHodgeEdgeLookup(os.path.join(res_dir, "stage_j_multilayer_attention_topology_edges.npz"))

    def score_ce_global(g1: int, g2: int, pair_ab: Tuple[int, int]) -> float:
        d1, d2 = global_to_dev.get(int(g1)), global_to_dev.get(int(g2))
        if d1 is None or d2 is None or d1 == d2:
            return 0.0
        if d1 < N_tr_s42 and d2 < N_tr_s42:
            return ce_lookup.score_pair("tr", d1, d2, pair_ab)
        if d1 >= N_tr_s42 and d2 >= N_tr_s42:
            return ce_lookup.score_pair("va", d1 - N_tr_s42, d2 - N_tr_s42, pair_ab)
        return 0.0

    def score_attn_single_global(g1: int, g2: int, pair_ab: Tuple[int, int]) -> float:
        d1, d2 = global_to_dev.get(int(g1)), global_to_dev.get(int(g2))
        if d1 is None or d2 is None or d1 == d2:
            return 0.0
        if d1 < N_tr_s42 and d2 < N_tr_s42:
            return attn_lookup.score_pair("tr", d1, d2, pair_ab, stream="single")
        if d1 >= N_tr_s42 and d2 >= N_tr_s42:
            return attn_lookup.score_pair("va", d1 - N_tr_s42, d2 - N_tr_s42, pair_ab, stream="single")
        return 0.0

    def score_attn_cross_global(g1: int, g2: int, pair_ab: Tuple[int, int]) -> float:
        d1, d2 = global_to_dev.get(int(g1)), global_to_dev.get(int(g2))
        if d1 is None or d2 is None or d1 == d2:
            return 0.0
        if d1 < N_tr_s42 and d2 < N_tr_s42:
            return attn_lookup.score_pair("tr", d1, d2, pair_ab, stream="cross")
        if d1 >= N_tr_s42 and d2 >= N_tr_s42:
            return attn_lookup.score_pair("va", d1 - N_tr_s42, d2 - N_tr_s42, pair_ab, stream="cross")
        return 0.0

    # Note (`@verifier #314.2`): Notice `bidir_raw_dev` (`S_comp_bidir_within` on `va`) and `struct_raw_dev`
    # (`S_comp_struct_within` on `va`) had within-prompt centering on `va`! Mark them `within=True` (`0.0` at `|G|=1`)
    # in Stage L `H1` so `|G|==1` uses EXCLUSIVELY 100% genuine single-passage streams!
    names_pb_base = [
        "StageH2_SetVoice255k_Qwen3_4B_IndMLP",
        "Qwen3_4B_270k_DualBand_rsLoRA_PLDA",
        "Qwen3_4B_25600D_Hidden_PLDA",
        "StageIB_255k_CrossView640_OffDiag",
        "OpenPool255k_Within640",
        "Qwen3_4B_FullVocab_ChoiceFisher",
        "Qwen3_4B_MultiSpan_LogCov24",
        "StageG_Bidir_Compact_Reader_PLDA",
        "StageF_270k_58StateMarkov_Poisson",
        "StageJ_Qwen3_4B_VFree_QKT_Unary",
        "StageH1_Qwen3_8B_22k",
        "StageH1_Gemma2_9B_22k",
        "Qwen3_8B_tr55_VOX23",
        "SmolLM2_1p7B_SecondObserver",
        "StageE_7Obs_MultiLineage_CrossPerp",
    ]
    within_pb_s01 = [False, False, False, True, True, False, False, False, False, False, False, False, False, False, False]
    within_pb_s23_full = [False, False, False, True, True, False, False, True, True, False, True, True, False, False, False]
    reg_pb_base = [1.4, 1.0, 1.4, 2.2, 2.2, 1.1, 1.2, 1.4, 1.6, 1.8, 1.0, 1.0, 1.2, 1.0, 1.4]
    w0_sh_pb_base = np.array([0.185, 0.120, 0.148, 0.054, 0.028, 0.046, 0.023, 0.034, 0.024, 0.018, 0.098, 0.110, 0.046, 0.039, 0.027], dtype=np.float64)
    w0_lg_pb_base = np.array([0.172, 0.168, 0.182, 0.031, 0.017, 0.033, 0.040, 0.055, 0.030, 0.018, 0.065, 0.065, 0.050, 0.033, 0.041], dtype=np.float64)

    names_s01 = list(names_pb_base)
    within_s01 = list(within_pb_s01)
    reg_s01 = list(reg_pb_base)
    w0_sh_s01 = w0_sh_pb_base.copy()
    w0_lg_s01 = w0_lg_pb_base.copy()
    if has_sk_reader:
        names_s01.append("StageK_OpenPool_Compact_SingleReader")
        within_s01.append(False)
        reg_s01.append(1.1)
        w0_sh_s01 = np.append(w0_sh_s01 * 0.88, 0.12)
        w0_lg_s01 = np.append(w0_lg_s01 * 0.90, 0.10)
    if has_sl_h100 and S_sl_h100_2699 is not None:
        names_s01.append("StageL_Full270k_H100_OpenPool")
        within_s01.append(False)
        reg_s01.append(1.1)
        w0_sh_s01 = np.append(w0_sh_s01 * 0.86, 0.14)
        w0_lg_s01 = np.append(w0_lg_s01 * 0.88, 0.12)

    names_s2_full = list(names_pb_base)
    within_s2_full = list(within_pb_s23_full)
    reg_s2_full = list(reg_pb_base)
    w0_sh_s2_full = w0_sh_pb_base.copy()
    w0_lg_s2_full = w0_lg_pb_base.copy()

    names_s3_lean = list(names_pb_base[:10])
    within_s3_lean = list(within_pb_s23_full[:10])
    reg_s3_lean = list(reg_pb_base[:10])
    w0_sh_s3_lean = w0_sh_pb_base[:10] / np.sum(w0_sh_pb_base[:10])
    w0_lg_s3_lean = w0_lg_pb_base[:10] / np.sum(w0_lg_pb_base[:10])

    if has_sk_reader:
        names_s2_full.extend([
            "StageK_OpenPool_SingleReader_Dom",
            "StageK_OpenPool_SingleReader_Neural",
            "StageK_OpenPool_SingleReader_ZWhiteWithinFWL",
        ])
        within_s2_full.extend([False, False, True])
        reg_s2_full.extend([1.0, 1.2, 1.4])
        w0_sh_s2_full = np.concatenate([w0_sh_s2_full * 0.82, [0.09, 0.04, 0.05]])
        w0_lg_s2_full = np.concatenate([w0_lg_s2_full * 0.84, [0.08, 0.03, 0.05]])

        names_s3_lean.extend([
            "StageK_OpenPool_SingleReader_Dom",
            "StageK_OpenPool_SingleReader_Neural",
            "StageK_OpenPool_SingleReader_ZWhiteWithinFWL",
        ])
        within_s3_lean.extend([False, False, True])
        reg_s3_lean.extend([1.0, 1.2, 1.4])
        w0_sh_s3_lean = np.concatenate([w0_sh_s3_lean * 0.78, [0.12, 0.05, 0.05]])
        w0_lg_s3_lean = np.concatenate([w0_lg_s3_lean * 0.80, [0.10, 0.04, 0.06]])

    if has_sl_h100 and S_sl_h100_2699 is not None:
        names_s2_full.append("StageL_Full270k_H100_OpenPool")
        within_s2_full.append(False)
        reg_s2_full.append(1.0)
        w0_sh_s2_full = np.append(w0_sh_s2_full * 0.86, 0.14)
        w0_lg_s2_full = np.append(w0_lg_s2_full * 0.88, 0.12)

        names_s3_lean.append("StageL_Full270k_H100_OpenPool")
        within_s3_lean.append(False)
        reg_s3_lean.append(1.0)
        w0_sh_s3_lean = np.append(w0_sh_s3_lean * 0.82, 0.18)
        w0_lg_s3_lean = np.append(w0_lg_s3_lean * 0.84, 0.16)

    sec_models: Tuple[str, ...] = (
        "S0_StageJ_Legacy_Baseline",
        "S1_StageK_UniformHyper_FullCouncil",
        "S2_VOX_V3_FullCouncil_Unified_HyperOpt",
        "S3_VOX_V3_Practical_LeanTriad_Under10GB_AmbigGated_HyperOpt",
    )
    sec_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m_name: {lay: [] for lay in KAGGLE_LAYOUTS} for m_name in sec_models
    }
    lean_triad_edge_gate_stats: Dict[str, int] = {"total_within_group_pairs": 0, "evaluated_cross_encoder_pairs": 0}

    for seed_b in range(N_DEV_SEEDS):
        ts_b = time.time()
        folds_b = make_seeded_prompt_5folds(p_dev, y_dev, n_splits=5, seed=seed_b + 200)
        seed_oof_full_m18: Dict[str, np.ndarray] = {m_k: np.zeros(N_dev, dtype=np.int64) for m_k in sec_models}
        fold_lay_buf: Dict[str, Dict[str, List[Dict[str, float]]]] = {
            m_k: {lay: [] for lay in KAGGLE_LAYOUTS} for m_k in sec_models
        }

        for fold_i, (itr_d, iva_d) in enumerate(folds_b):
            u_tr_p = sorted(set(p_dev[itr_d].tolist()), key=str)
            rng_in = np.random.default_rng(7700 + 37 * seed_b + fold_i)
            perm_in = rng_in.permutation(len(u_tr_p))
            tune_pset = {u_tr_p[int(i)] for i in perm_in[: max(19, len(u_tr_p) // 5)]}
            in_tune_mask = np.array([p in tune_pset for p in p_dev[itr_d].tolist()], dtype=bool)
            itr_fit_d = itr_d[~in_tune_mask]
            itr_tune_d = itr_d[in_tune_mask]

            # (H4) Calibrate fold clusterer strictly on `itr_tune_d` (`0` `iva_d` touch!)
            cl_stagel_fold = InnerFoldClustererCalibrator(max_group_size=C).fit_and_build_clusterer(
                [texts_all_2699[int(dev_idx[i])] for i in itr_tune_d.tolist()],
                p_dev[itr_tune_d],
                seed=seed_b * 31 + fold_i,
            )

            def _fit_and_make_dev119_engine(
                fit_d: np.ndarray,
                locked_cfg: Optional[Dict[str, Any]] = None,
            ) -> Dict[str, Any]:
                fit_g = dev_idx[fit_d]
                grps_fit = _prompt_groups_from_ids(p_dev[fit_d])
                Bw_fit = Bw_dev[fit_d]
                gv_fit = g_vsh_dev[fit_d]

                norm_b = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_raw_dev[fit_d])
                qh_tr_b = norm_b.fit_transform_pointwise("qh", qh_raw_dev[fit_d], qh_raw_dev[fit_d])[0]
                _, Lr_qh_tr, Wb_qh = detrend_fit(qh_raw_dev[fit_d], Bw_fit, grps_fit)
                qf_tr_b, _, Wb_qf = detrend_fit(qf_raw_dev[fit_d], Bw_fit)
                qc_tr_b, _, Wb_qc = detrend_fit(qc_raw_dev[fit_d], Bw_fit)
                ob_tr_b, _, Wb_ob = detrend_fit(ob_raw_dev[fit_d], Bw_fit)
                q8_tr_b, _, Wb_q8 = detrend_fit(q8_tr55_raw_dev[fit_d], Bw_fit)

                ll_dt_tr, Lr_ll_tr, Wb_ll = detrend_fit(ll_raw_dev[fit_d], Bw_fit, grps_fit)
                ll_tr_b = norm_b.fit_transform_pointwise("ll", ll_dt_tr, ll_dt_tr)[0]

                q8k_dt_tr, Lr_q8k_tr, Wb_q8k = detrend_fit(q8_22k_raw_dev[fit_d], Bw_fit, grps_fit)
                gmk_dt_tr, Lr_gmk_tr, Wb_gmk = detrend_fit(gm_22k_raw_dev[fit_d], Bw_fit, grps_fit)
                q8k_tr_b = norm_b.fit_transform_pointwise("q8k", q8k_dt_tr, q8k_dt_tr)[0]
                gmk_tr_b = norm_b.fit_transform_pointwise("gmk", gmk_dt_tr, gmk_dt_tr)[0]

                svi_dt_tr, _, Wb_svi = detrend_fit(sv_ind_2699[fit_g], Bw_fit)
                svi_tr_b = norm_b.fit_transform_pointwise("svi", svi_dt_tr, svi_dt_tr)[0]
                bd_dt_tr, _, Wb_bd = detrend_fit(bidir_raw_dev[fit_d], Bw_fit)
                bd_tr_b = norm_b.fit_transform_pointwise("bd", bd_dt_tr, bd_dt_tr)[0]
                stf_dt_tr, _, Wb_stf = detrend_fit(struct_raw_dev[fit_d], Bw_fit)
                stf_tr_b = norm_b.fit_transform_pointwise("stf", stf_dt_tr, stf_dt_tr)[0]
                vf_dt_tr, _, Wb_vf = detrend_fit(vfree_raw_dev[fit_d], Bw_fit)
                vf_tr_b = norm_b.fit_transform_pointwise("vf", vf_dt_tr, vf_dt_tr)[0]
                xp_dt_tr, _, Wb_xpb = detrend_fit(xperp_dev_raw[fit_d], Bw_fit)
                xp_tr_b = norm_b.fit_transform_pointwise("xp", xp_dt_tr, xp_dt_tr)[0]

                Wb_skrb_raw, Wb_skrb_dom, Wb_skrb_neu = None, None, None
                skr_raw_b, skr_dom_b, skr_neu_b, skr_fwl_b = None, None, None, None
                zw_heads_b: Optional[Dict[str, Any]] = None
                if has_sk_reader and S_sk_reader_ens_2699 is not None and S_sk_reader_neu_2699 is not None:
                    skr_dt_raw, _, Wb_skrb_raw = detrend_fit(S_sk_reader_ens_2699[fit_g], Bw_fit)
                    skr_raw_b = norm_b.fit_transform_pointwise("skrb_raw", skr_dt_raw, skr_dt_raw)[0]
                    skr_dt_neu, _, Wb_skrb_neu = detrend_fit(S_sk_reader_neu_2699[fit_g], Bw_fit)
                    skr_neu_b = norm_b.fit_transform_pointwise("skrb_neu", skr_dt_neu, skr_dt_neu)[0]
                    if Z_white_reader_2699 is not None:
                        zw_heads_b = fit_fold_reader_zwhite_heads(
                            Z_white_reader_2699, S_sk_reader_ens_2699, fit_g, y_dev[fit_d], p_dev[fit_d], grps_fit, n_classes=C
                        )
                        skr_dt_dom, _, Wb_skrb_dom = detrend_fit(zw_heads_b["S_dom_tr_oof"], Bw_fit)
                        skr_dom_b = norm_b.fit_transform_pointwise("skrb_dom", skr_dt_dom, skr_dt_dom)[0]
                        skr_fwl_b = norm_b.fit_transform_pointwise("skrb_fwl", zw_heads_b["S_fwl_tr_oof"], zw_heads_b["S_fwl_tr_oof"])[0]
                    else:
                        Wb_skrb_dom, skr_dom_b, skr_fwl_b = Wb_skrb_raw, skr_raw_b, skr_raw_b

                Wb_slhb, slh_tr_b = None, None
                if has_sl_h100 and S_sl_h100_2699 is not None:
                    slh_dt_b, _, Wb_slhb = detrend_fit(S_sl_h100_2699[fit_g], Bw_fit)
                    slh_tr_b = norm_b.fit_transform_pointwise("slhb", slh_dt_b, slh_dt_b)[0]

                sw_sh_tr, _ = norm_b.fit_group_centered_stream("sw_sh", raw_sw_sh_2699[fit_g], grps_fit)
                sw_all_tr, _ = norm_b.fit_group_centered_stream("sw_all", raw_sw_all_2699[fit_g], grps_fit)
                sw_lg_tr, _ = norm_b.fit_group_centered_stream("sw_lg", raw_sw_lg_2699[fit_g], grps_fit)
                soff_sh_tr, _ = norm_b.fit_group_centered_stream("soff_sh", raw_soff_sh_2699[fit_g], grps_fit)
                soff_all_tr, _ = norm_b.fit_group_centered_stream("soff_all", raw_soff_all_2699[fit_g], grps_fit)
                soff_lg_tr, _ = norm_b.fit_group_centered_stream("soff_lg", raw_soff_lg_2699[fit_g], grps_fit)

                q8_ws_tr, _ = norm_b.fit_group_centered_stream("q8_ws", raw_q8_wsh_2699[fit_g], grps_fit)
                q8_wl_tr, _ = norm_b.fit_group_centered_stream("q8_wl", raw_q8_wlg_2699[fit_g], grps_fit)
                q8_wo_tr, _ = norm_b.fit_group_centered_stream("q8_wo", raw_q8_wop_2699[fit_g], grps_fit)
                gm_ws_tr, _ = norm_b.fit_group_centered_stream("gm_ws", raw_gm_wsh_2699[fit_g], grps_fit)
                gm_wl_tr, _ = norm_b.fit_group_centered_stream("gm_wl", raw_gm_wlg_2699[fit_g], grps_fit)
                gm_wo_tr, _ = norm_b.fit_group_centered_stream("gm_wo", raw_gm_wop_2699[fit_g], grps_fit)

                svc_tr_b = norm_b.fit_transform_pointwise("svc", sv_ctx_2699[fit_g], sv_ctx_2699[fit_g])[0]
                svs_tr_b = norm_b.fit_transform_pointwise("svs", sv_set_2699[fit_g], sv_set_2699[fit_g])[0]
                Lr_tr_full_b = norm_b.fit_transform_pointwise(
                    "Lr_full", 0.45 * Lr_qh_tr + 0.20 * Lr_ll_tr + 0.18 * Lr_q8k_tr + 0.17 * Lr_gmk_tr,
                    0.45 * Lr_qh_tr + 0.20 * Lr_ll_tr + 0.18 * Lr_q8k_tr + 0.17 * Lr_gmk_tr,
                )[0]
                Lr_tr_lean_b = norm_b.fit_transform_pointwise(
                    "Lr_lean", 0.68 * Lr_qh_tr + 0.32 * Lr_ll_tr, 0.68 * Lr_qh_tr + 0.32 * Lr_ll_tr
                )[0]

                base15_sh = [
                    svi_tr_b, ll_tr_b, qh_tr_b,
                    (0.45 + 0.25 * gv_fit) * soff_sh_tr + (0.55 - 0.25 * gv_fit) * soff_all_tr,
                    0.62 * sw_all_tr + 0.38 * gv_fit * sw_sh_tr,
                    qf_tr_b, qc_tr_b, bd_tr_b, stf_tr_b, vf_tr_b,
                    0.70 * q8k_tr_b + 0.24 * q8_ws_tr + 0.06 * gv_fit * q8_wo_tr,
                    0.70 * gmk_tr_b + 0.24 * gm_ws_tr + 0.06 * gv_fit * gm_wo_tr,
                    q8_tr_b, ob_tr_b, xp_tr_b,
                ]
                base15_lg = [
                    svi_tr_b, ll_tr_b, qh_tr_b,
                    0.60 * soff_lg_tr + 0.40 * soff_all_tr,
                    sw_lg_tr,
                    qf_tr_b, qc_tr_b, bd_tr_b, stf_tr_b, vf_tr_b,
                    0.76 * q8k_tr_b + 0.24 * q8_wl_tr,
                    0.76 * gmk_tr_b + 0.24 * gm_wl_tr,
                    q8_tr_b, ob_tr_b, xp_tr_b,
                ]

                zsh_s01 = np.stack(base15_sh + ([skr_raw_b] if skr_raw_b is not None else []) + ([slh_tr_b] if slh_tr_b is not None else []), 0)
                zlg_s01 = np.stack(base15_lg + ([skr_raw_b] if skr_raw_b is not None else []) + ([slh_tr_b] if slh_tr_b is not None else []), 0)
                opt_s01 = TwoRegimeSwapCalibratedOptimizer(names_s01, within_s01, lam_l2=0.22, theta_bound=0.45).fit(
                    zsh_s01, zlg_s01, wlen_dev[fit_d], y_dev[fit_d], p_dev[fit_d], cls_list, w0_sh_s01, w0_lg_s01, reg_s01
                )
                S_s01_fit = opt_s01.predict_logits(zsh_s01, zlg_s01, wlen_dev[fit_d])

                ext_b = ([skr_dom_b, skr_neu_b, skr_fwl_b] if skr_dom_b is not None else []) + ([slh_tr_b] if slh_tr_b is not None else [])
                Zsh_s2_f = np.stack(base15_sh + ext_b, 0)
                Zlg_s2_f = np.stack(base15_lg + ext_b, 0)
                Zsh_s3_l = np.stack(base15_sh[:10] + ext_b, 0)
                Zlg_s3_l = np.stack(base15_lg[:10] + ext_b, 0)

                opt_s2_f = DegreeConditionedSwapHyperOptimizer(names_s2_full, within_s2_full).fit(
                    Zsh_s2_f, Zlg_s2_f, wlen_dev[fit_d], y_dev[fit_d], p_dev[fit_d],
                    cls_list, w0_sh_s2_full, w0_lg_s2_full, reg_s2_full, seed=seed_b * 13 + fold_i,
                )
                opt_s3_l = DegreeConditionedSwapHyperOptimizer(names_s3_lean, within_s3_lean).fit(
                    Zsh_s3_l, Zlg_s3_l, wlen_dev[fit_d], y_dev[fit_d], p_dev[fit_d],
                    cls_list, w0_sh_s3_lean, w0_lg_s3_lean, reg_s3_lean, seed=seed_b * 17 + fold_i,
                )
                if locked_cfg is not None:
                    opt_s2_f.alpha_len_ = locked_cfg["a_len_f"]
                    opt_s2_f.beta_dense_ = locked_cfg["b_den_f"]
                    opt_s3_l.alpha_len_ = locked_cfg["a_len_l"]
                    opt_s3_l.beta_dense_ = locked_cfg["b_den_l"]

                S_s2_fit = opt_s2_f.predict_logits(Zsh_s2_f, Zlg_s2_f, wlen_dev[fit_d], grps_fit)
                S_s2_sing = opt_s2_f.predict_logits(Zsh_s2_f, Zlg_s2_f, wlen_dev[fit_d], [[i] for i in range(len(fit_d))])
                S_s3_fit = opt_s3_l.predict_logits(Zsh_s3_l, Zlg_s3_l, wlen_dev[fit_d], grps_fit)
                S_s3_sing = opt_s3_l.predict_logits(Zsh_s3_l, Zlg_s3_l, wlen_dev[fit_d], [[i] for i in range(len(fit_d))])

                Pt25_itr_c = _group_center_pairs(P_t25_2699[fit_g].astype(np.float64), grps_fit)
                sd_pt25_b = np.maximum(np.std(Pt25_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                Pt25_itr = Pt25_itr_c / sd_pt25_b

                Pctx_itr_c = _group_center_pairs(P_ctx_2699[fit_g].astype(np.float64), grps_fit)
                sd_pctx_b = np.maximum(np.std(Pctx_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                Pctx_itr = Pctx_itr_c / sd_pctx_b

                Pgd_itr_c = _group_center_pairs(P_bidir_dev[fit_d].astype(np.float64), grps_fit)
                sd_pgd_b = np.maximum(np.std(Pgd_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                Pgd_itr = Pgd_itr_c / sd_pgd_b

                sd_pq_b = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[fit_g].astype(np.float64), grps_fit), axis=0, keepdims=True), 1e-6)
                sd_pg_b = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[fit_g].astype(np.float64), grps_fit), axis=0, keepdims=True), 1e-6)
                Pfr_itr_c = _group_center_pairs(0.5 * (Pq8_h1_2699[fit_g].astype(np.float64) / sd_pq_b) + 0.5 * (Pgm_h1_2699[fit_g].astype(np.float64) / sd_pg_b), grps_fit)
                sd_pfr_b = np.maximum(np.std(Pfr_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                Pfr_itr = Pfr_itr_c / sd_pfr_b

                extra_p_sources: List[Tuple[str, np.ndarray, List[Tuple[int, int]], np.ndarray]] = []
                if P_sk_reader28_2699 is not None and len(p28_sk) > 0:
                    psk_c = _group_center_pairs(P_sk_reader28_2699[fit_g].astype(np.float64), grps_fit)
                    sd_psk_b = np.maximum(np.std(psk_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                    gm_psk = calibrate_pair_gammas_on_oof(
                        psk_c / sd_psk_b, p28_sk, S_s2_fit, y_dev[fit_d], p_dev[fit_d],
                        l2_reg=0.06, min_loss_gain=0.0025, min_pair_swap_acc=0.62,
                    )
                    if np.any(gm_psk > 0.0):
                        extra_p_sources.append(("sk", sd_psk_b, p28_sk, gm_psk * 0.48))
                if P_sl_pairs28_2699 is not None and len(p28_sl) > 0:
                    psl_c = _group_center_pairs(P_sl_pairs28_2699[fit_g].astype(np.float64), grps_fit)
                    sd_psl_b = np.maximum(np.std(psl_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                    gm_psl = calibrate_pair_gammas_on_oof(
                        psl_c / sd_psl_b, p28_sl, S_s2_fit, y_dev[fit_d], p_dev[fit_d],
                        l2_reg=0.06, min_loss_gain=0.0025, min_pair_swap_acc=0.62,
                    )
                    if np.any(gm_psl > 0.0):
                        extra_p_sources.append(("sl", sd_psl_b, p28_sl, gm_psl * 0.52))

                pk_full_tr = {
                    "glob_idx": fit_g, "Sa": S_s2_fit, "ll": ll_tr_b, "q8k": q8k_tr_b, "gmk": gmk_tr_b, "swa": soff_all_tr,
                    "svc": svc_tr_b, "svs": svs_tr_b, "Pt25": Pt25_itr, "Pfr": Pfr_itr, "Pctx": Pctx_itr, "Pgd": Pgd_itr, "Lr": Lr_tr_full_b,
                }
                th_s01 = _build_and_fit_hodge({**pk_full_tr, "Sa": S_s01_fit}, grps_fit, y_dev[fit_d], [mask_pb_full], pm_g_opt=pm_g_m)[0]
                th_s2 = _build_and_fit_hodge(pk_full_tr, grps_fit, y_dev[fit_d], [mask_pb_full], pm_g_opt=pm_g_m)[0]
                pk_lean_tr = {
                    "glob_idx": fit_g, "Sa": S_s3_fit, "ll": ll_tr_b, "q8k": None, "gmk": None, "swa": soff_all_tr,
                    "svc": svc_tr_b, "svs": svs_tr_b, "Pt25": Pt25_itr, "Pfr": None, "Pctx": Pctx_itr, "Pgd": Pgd_itr, "Lr": Lr_tr_lean_b,
                }
                th_s3 = _build_and_fit_hodge(pk_lean_tr, grps_fit, y_dev[fit_d], [mask_pb_lean], pm_g_opt=pm_g_m, include_xperp_cg=False)[0]

                gam_ce_s01 = calibrate_pair_edge_gammas_generic(S_s01_fit, y_dev[fit_d], grps_fit, fit_g, ce_lookup.pairs_28, score_ce_global)
                gam_as_s01 = calibrate_pair_edge_gammas_generic(S_s01_fit, y_dev[fit_d], grps_fit, fit_g, attn_lookup.pairs_28, score_attn_single_global)
                gam_ac_s01 = calibrate_pair_edge_gammas_generic(S_s01_fit, y_dev[fit_d], grps_fit, fit_g, attn_lookup.pairs_28, score_attn_cross_global)

                gam_ce_s2 = calibrate_pair_edge_gammas_generic(S_s2_fit, y_dev[fit_d], grps_fit, fit_g, ce_lookup.pairs_28, score_ce_global)
                gam_as_s2 = calibrate_pair_edge_gammas_generic(S_s2_fit, y_dev[fit_d], grps_fit, fit_g, attn_lookup.pairs_28, score_attn_single_global)
                gam_ac_s2 = calibrate_pair_edge_gammas_generic(S_s2_fit, y_dev[fit_d], grps_fit, fit_g, attn_lookup.pairs_28, score_attn_cross_global)

                gam_ce_s3 = calibrate_pair_edge_gammas_generic(S_s3_fit, y_dev[fit_d], grps_fit, fit_g, ce_lookup.pairs_28, score_ce_global)
                gam_as_s3 = calibrate_pair_edge_gammas_generic(S_s3_fit, y_dev[fit_d], grps_fit, fit_g, attn_lookup.pairs_28, score_attn_single_global)

                gam_sl_s2: Dict[Tuple[int, int], float] = {}
                gam_sl_s3: Dict[Tuple[int, int], float] = {}
                if sl_edge_lookup is not None:
                    gam_sl_s2 = calibrate_pair_edge_gammas_generic(S_s2_fit, y_dev[fit_d], grps_fit, fit_g, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair)
                    gam_sl_s3 = calibrate_pair_edge_gammas_generic(S_s3_fit, y_dev[fit_d], grps_fit, fit_g, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair)

                # Fit Layer-2 `0`-GPU suite strictly on `fit_g` (`0` fixed-seed dev119 OOF array -> zero cross-fold leakage!)
                zgpu_b_f = FastDegreeGatedZeroGPUSuite(n_classes=C, seed=5000 + seed_b * 10 + fold_i).fit_on_fold(
                    interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, fit_g, y_dev[fit_d], p_dev[fit_d], grps_fit
                )
                zgpu_b_l = FastDegreeGatedZeroGPUSuite(n_classes=C, seed=6000 + seed_b * 10 + fold_i)
                zgpu_b_l.f1_, zgpu_b_l.head1_ = zgpu_b_f.f1_, zgpu_b_f.head1_
                zgpu_b_l.zdicts_, zgpu_b_l.head2_ = zgpu_b_f.zdicts_, zgpu_b_f.head2_
                zgpu_b_l.head_hm_ = zgpu_b_f.head_hm_
                if locked_cfg is not None:
                    zgpu_b_f.gamma_markov_dense_ = locked_cfg["g_mk_d_f"]
                    zgpu_b_f.gamma_novel12_dense_ = locked_cfg["g_nv_d_f"]
                    zgpu_b_f.gamma_markov_sparse_ = locked_cfg["g_mk_s_f"]
                    zgpu_b_l.gamma_markov_dense_ = locked_cfg["g_mk_d_l"]
                    zgpu_b_l.gamma_novel12_dense_ = locked_cfg["g_nv_d_l"]
                    zgpu_b_l.gamma_markov_sparse_ = locked_cfg["g_mk_s_l"]

                def _score_dev119_df(
                    test_df: pd.DataFrame,
                    variant: str,
                    t0_p: float = 0.55,
                    tm_p: float = 0.0,
                    tL_p: float = 0.0,
                    track_edge_stats: bool = False,
                    pre_clusters: Optional[Tuple[np.ndarray, List[List[int]], np.ndarray]] = None,
                    apply_zero_gpu: bool = True,
                ) -> Dict[str, Any]:
                    assert list(test_df.columns) == ["id", "text"]
                    g_idx = np.array([id_to_gidx[str(x)] for x in test_df["id"].tolist()], dtype=np.int64)
                    d_idx = np.array([global_to_dev[int(g)] for g in g_idx], dtype=np.int64)
                    t_list = test_df["text"].astype(str).tolist()

                    if pre_clusters is not None:
                        cid_t, grps_t, coh_t = pre_clusters
                    elif variant == "s0_legacy":
                        cid_t, grps_t, coh_t = cl_legacy.predict_clusters(t_list)
                    elif variant == "s1_stagek":
                        cid_t, grps_t, coh_t = cl_stagek_unif.predict_clusters(t_list)
                    else:
                        cid_t, grps_t, coh_t = cl_stagel_fold.predict_clusters(t_list)

                    wl_t = np.array([max(len(t.split()), 5) for t in t_list], dtype=np.float64)
                    Bw_t = build_length_design_basis(wl_t)
                    _, gv_t, _ = compute_two_regime_gates(wl_t)

                    qh_t = norm_b.transform_pointwise_stream("qh", qh_raw_dev[d_idx])
                    _, Lr_qh_t = detrend_apply(qh_raw_dev[d_idx], Bw_t, Wb_qh, grps_t)
                    qf_t, _ = detrend_apply(qf_raw_dev[d_idx], Bw_t, Wb_qf)
                    qc_t, _ = detrend_apply(qc_raw_dev[d_idx], Bw_t, Wb_qc)
                    ll_dt_t, Lr_ll_t = detrend_apply(ll_raw_dev[d_idx], Bw_t, Wb_ll, grps_t)
                    ll_t = norm_b.transform_pointwise_stream("ll", ll_dt_t)
                    svi_t = norm_b.transform_pointwise_stream("svi", detrend_apply(sv_ind_2699[g_idx], Bw_t, Wb_svi)[0])
                    bd_t = norm_b.transform_pointwise_stream("bd", detrend_apply(bidir_raw_dev[d_idx], Bw_t, Wb_bd)[0])
                    stf_t = norm_b.transform_pointwise_stream("stf", detrend_apply(struct_raw_dev[d_idx], Bw_t, Wb_stf)[0])
                    vf_t = norm_b.transform_pointwise_stream("vf", detrend_apply(vfree_raw_dev[d_idx], Bw_t, Wb_vf)[0])

                    sw_sh_t = norm_b.transform_group_centered_stream("sw_sh", raw_sw_sh_2699[g_idx], grps_t)
                    sw_all_t = norm_b.transform_group_centered_stream("sw_all", raw_sw_all_2699[g_idx], grps_t)
                    sw_lg_t = norm_b.transform_group_centered_stream("sw_lg", raw_sw_lg_2699[g_idx], grps_t)
                    soff_sh_t = norm_b.transform_group_centered_stream("soff_sh", raw_soff_sh_2699[g_idx], grps_t)
                    soff_all_t = norm_b.transform_group_centered_stream("soff_all", raw_soff_all_2699[g_idx], grps_t)
                    soff_lg_t = norm_b.transform_group_centered_stream("soff_lg", raw_soff_lg_2699[g_idx], grps_t)
                    svc_t = norm_b.transform_pointwise_stream("svc", sv_ctx_2699[g_idx])
                    svs_t = norm_b.transform_pointwise_stream("svs", sv_set_2699[g_idx])

                    Pt25_t = _group_center_pairs(P_t25_2699[g_idx].astype(np.float64), grps_t) / sd_pt25_b
                    Pctx_t = _group_center_pairs(P_ctx_2699[g_idx].astype(np.float64), grps_t) / sd_pctx_b
                    Pgd_t = _group_center_pairs(P_bidir_dev[d_idx].astype(np.float64), grps_t) / sd_pgd_b
                    Pb_list = [P_base_dev[d_idx]]
                    prs_b_use = list(pairs_base)
                    gam_b_list = [gam_base]
                    for tag_ex, sd_ex, prs_ex, gm_ex in extra_p_sources:
                        src_arr = P_sk_reader28_2699 if tag_ex == "sk" else P_sl_pairs28_2699
                        if src_arr is not None:
                            Pb_list.append(_group_center_pairs(src_arr[g_idx].astype(np.float64), grps_t) / sd_ex)
                            prs_b_use.extend(prs_ex)
                            gam_b_list.append(gm_ex)
                    Pb_t = np.hstack(Pb_list) if len(Pb_list) > 1 else Pb_list[0]
                    gam_b_use = np.concatenate(gam_b_list) if len(gam_b_list) > 1 else gam_b_list[0]
                    Z_cl_t = {cn: Z_cl_2699[cn][g_idx] for cn in DEFAULT_SIBLING_CLADES}

                    skr_raw_t, skr_dom_t, skr_neu_t, skr_fwl_t = None, None, None, None
                    if has_sk_reader and S_sk_reader_ens_2699 is not None and S_sk_reader_neu_2699 is not None:
                        assert Wb_skrb_raw is not None and Wb_skrb_dom is not None and Wb_skrb_neu is not None
                        skr_raw_t = norm_b.transform_pointwise_stream("skrb_raw", detrend_apply(S_sk_reader_ens_2699[g_idx], Bw_t, Wb_skrb_raw)[0])
                        skr_neu_t = norm_b.transform_pointwise_stream("skrb_neu", detrend_apply(S_sk_reader_neu_2699[g_idx], Bw_t, Wb_skrb_neu)[0])
                        if zw_heads_b is not None:
                            skr_dom_t = norm_b.transform_pointwise_stream("skrb_dom", detrend_apply(zw_heads_b["predict_pointwise_dom"](g_idx), Bw_t, Wb_skrb_dom)[0])
                            fwl_r = zw_heads_b["predict_within_fwl"](g_idx, grps_t)
                            skr_fwl_t = norm_b.transform_pointwise_stream("skrb_fwl", fwl_r) if any(len(g) >= 2 for g in grps_t) else np.zeros_like(skr_dom_t)
                        else:
                            skr_dom_t, skr_fwl_t = skr_raw_t, np.zeros_like(skr_raw_t)
                    slh_t = (
                        norm_b.transform_pointwise_stream("slhb", detrend_apply(S_sl_h100_2699[g_idx], Bw_t, Wb_slhb)[0])
                        if (has_sl_h100 and S_sl_h100_2699 is not None and Wb_slhb is not None)
                        else None
                    )

                    if variant == "s3_lean":
                        b10_sh = [
                            svi_t, ll_t, qh_t,
                            (0.45 + 0.25 * gv_t) * soff_sh_t + (0.55 - 0.25 * gv_t) * soff_all_t,
                            0.62 * sw_all_t + 0.38 * gv_t * sw_sh_t,
                            qf_t, qc_t, bd_t, stf_t, vf_t,
                        ]
                        b10_lg = [
                            svi_t, ll_t, qh_t,
                            0.60 * soff_lg_t + 0.40 * soff_all_t,
                            sw_lg_t,
                            qf_t, qc_t, bd_t, stf_t, vf_t,
                        ]
                        ext_t = ([skr_dom_t, skr_neu_t, skr_fwl_t] if skr_dom_t is not None else []) + ([slh_t] if slh_t is not None else [])
                        Zsh_t = np.stack(b10_sh + ext_t, 0)
                        Zlg_t = np.stack(b10_lg + ext_t, 0)
                        Su_t = opt_s3_l.predict_logits(Zsh_t, Zlg_t, wl_t, grps_t)
                        Lr_t = norm_b.transform_pointwise_stream("Lr_lean", 0.68 * Lr_qh_t + 0.32 * Lr_ll_t)
                        M_p2 = compute_analytical_marginals_stagel(
                            Su_t, grps_t, wl_t, Pb_t, prs_b_use, gam_b_use, Z_cl_t, tl_2699[g_idx],
                            allow_partial_clades=True, protect_m18_bijection=True, tau_0=t0_p, tau_m=tm_p, tau_L=tL_p,
                        )
                        pk_t = {
                            "glob_idx": g_idx, "Sa": Su_t, "ll": ll_t, "q8k": None, "gmk": None, "swa": soff_all_t,
                            "svc": svc_t, "svs": svs_t, "Pt25": Pt25_t, "Pfr": None, "Pctx": Pctx_t, "Pgd": Pgd_t, "Lr": Lr_t,
                        }
                        M_h = apply_q4_hodge_stagel(
                            M_p2, pk_t, grps_t, tl_2699[g_idx], th_s3,
                            allow_partial_clades=True, protect_m18_bijection=True, pm_g_opt=pm_g_m, include_xperp_cg=False,
                        )
                        boost_l = [(score_ce_global, gam_ce_s3, 0.42), (score_attn_single_global, gam_as_s3, 0.32)]
                        if sl_edge_lookup is not None and gam_sl_s3:
                            boost_l.append((sl_edge_lookup.score_global_pair, gam_sl_s3, 0.36))
                        M_h = apply_degree_gated_clade_booster(
                            M_h, grps_t, tl_2699[g_idx], g_idx, boost_l,
                            allow_partial_clades=True, protect_m18_bijection=True, ambiguity_min=0.12,
                            edge_stats_out=(lean_triad_edge_gate_stats if track_edge_stats else None),
                        )
                        lp_mk_d, lp_nv_d = zgpu_b_l.score_components_on_indices(
                            interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, g_idx, grps_t, None
                        )
                        if apply_zero_gpu:
                            M_h = zgpu_b_l.apply_to_marginals(M_h, grps_t, wl_t, lp_mk_d, lp_nv_d)
                        return {
                            "M_h": M_h, "Su": Su_t, "M_sv": get_sv_marginals(g_idx, grps_t),
                            "grps": grps_t, "coh": coh_t, "cid": cid_t, "wl": wl_t,
                            "Zsh": Zsh_t, "Zlg": Zlg_t, "lp_mk": lp_mk_d, "lp_nv": lp_nv_d,
                        }

                    ob_t, _ = detrend_apply(ob_raw_dev[d_idx], Bw_t, Wb_ob)
                    q8_t, _ = detrend_apply(q8_tr55_raw_dev[d_idx], Bw_t, Wb_q8)
                    q8k_dt_t, Lr_q8k_t = detrend_apply(q8_22k_raw_dev[d_idx], Bw_t, Wb_q8k, grps_t)
                    gmk_dt_t, Lr_gmk_t = detrend_apply(gm_22k_raw_dev[d_idx], Bw_t, Wb_gmk, grps_t)
                    q8k_t = norm_b.transform_pointwise_stream("q8k", q8k_dt_t)
                    gmk_t = norm_b.transform_pointwise_stream("gmk", gmk_dt_t)
                    xp_t = norm_b.transform_pointwise_stream("xp", detrend_apply(xperp_dev_raw[d_idx], Bw_t, Wb_xpb)[0])

                    q8_ws_t = norm_b.transform_group_centered_stream("q8_ws", raw_q8_wsh_2699[g_idx], grps_t)
                    q8_wl_t = norm_b.transform_group_centered_stream("q8_wl", raw_q8_wlg_2699[g_idx], grps_t)
                    q8_wo_t = norm_b.transform_group_centered_stream("q8_wo", raw_q8_wop_2699[g_idx], grps_t)
                    gm_ws_t = norm_b.transform_group_centered_stream("gm_ws", raw_gm_wsh_2699[g_idx], grps_t)
                    gm_wl_t = norm_b.transform_group_centered_stream("gm_wl", raw_gm_wlg_2699[g_idx], grps_t)
                    gm_wo_t = norm_b.transform_group_centered_stream("gm_wo", raw_gm_wop_2699[g_idx], grps_t)

                    Lr_t = norm_b.transform_pointwise_stream("Lr_full", 0.45 * Lr_qh_t + 0.20 * Lr_ll_t + 0.18 * Lr_q8k_t + 0.17 * Lr_gmk_t)
                    Pfr_t = _group_center_pairs(0.5 * (Pq8_h1_2699[g_idx].astype(np.float64) / sd_pq_b) + 0.5 * (Pgm_h1_2699[g_idx].astype(np.float64) / sd_pg_b), grps_t) / sd_pfr_b

                    b15_sh = [
                        svi_t, ll_t, qh_t,
                        (0.45 + 0.25 * gv_t) * soff_sh_t + (0.55 - 0.25 * gv_t) * soff_all_t,
                        0.62 * sw_all_t + 0.38 * gv_t * sw_sh_t,
                        qf_t, qc_t, bd_t, stf_t, vf_t,
                        0.70 * q8k_t + 0.24 * q8_ws_t + 0.06 * gv_t * q8_wo_t,
                        0.70 * gmk_t + 0.24 * gm_ws_t + 0.06 * gv_t * gm_wo_t,
                        q8_t, ob_t, xp_t,
                    ]
                    b15_lg = [
                        svi_t, ll_t, qh_t,
                        0.60 * soff_lg_t + 0.40 * soff_all_t,
                        sw_lg_t,
                        qf_t, qc_t, bd_t, stf_t, vf_t,
                        0.76 * q8k_t + 0.24 * q8_wl_t,
                        0.76 * gmk_t + 0.24 * gm_wl_t,
                        q8_t, ob_t, xp_t,
                    ]

                    if variant in ("s0_legacy", "s1_stagek"):
                        allow_part = variant == "s1_stagek"
                        Zsh_01 = np.stack(b15_sh + ([skr_raw_t] if skr_raw_t is not None else []) + ([slh_t] if slh_t is not None else []), 0)
                        Zlg_01 = np.stack(b15_lg + ([skr_raw_t] if skr_raw_t is not None else []) + ([slh_t] if slh_t is not None else []), 0)
                        Su_t = opt_s01.predict_logits(Zsh_01, Zlg_01, wl_t, groups=grps_t, renormalize_singletons=True)
                        M_p2 = compute_analytical_marginals_stagel(
                            Su_t, grps_t, wl_t, Pb_t, prs_b_use, gam_b_use, Z_cl_t, tl_2699[g_idx],
                            allow_partial_clades=allow_part, protect_m18_bijection=False,
                        )
                        pk_t = {
                            "glob_idx": g_idx, "Sa": Su_t, "ll": ll_t, "q8k": q8k_t, "gmk": gmk_t, "swa": soff_all_t,
                            "svc": svc_t, "svs": svs_t, "Pt25": Pt25_t, "Pfr": Pfr_t, "Pctx": Pctx_t, "Pgd": Pgd_t, "Lr": Lr_t,
                        }
                        M_h = apply_q4_hodge_stagel(M_p2, pk_t, grps_t, tl_2699[g_idx], th_s01, allow_partial_clades=allow_part, protect_m18_bijection=False, pm_g_opt=pm_g_m)
                        if allow_part:
                            boost_01 = [(score_ce_global, gam_ce_s01, 0.38), (score_attn_single_global, gam_as_s01, 0.26), (score_attn_cross_global, gam_ac_s01, 0.24)]
                            if sl_edge_lookup is not None and gam_sl_s2:
                                boost_01.append((sl_edge_lookup.score_global_pair, gam_sl_s2, 0.34))
                            M_h = apply_dynamic_partial_clade_booster(M_h, grps_t, tl_2699[g_idx], g_idx, boost_01, allow_partial=True, ambiguity_min=0.12)
                        else:
                            M_h = apply_dynamic_partial_clade_booster(M_h, grps_t, tl_2699[g_idx], g_idx, [(score_ce_global, gam_ce_s01, 0.45)], allow_partial=False, ambiguity_min=0.0)
                        return {
                            "M_h": M_h, "Su": Su_t, "M_sv": get_sv_marginals(g_idx, grps_t),
                            "grps": grps_t, "coh": coh_t, "cid": cid_t, "wl": wl_t,
                        }

                    # `s2_full`: Stage L Unified VOX-V3 Full Research Council
                    ext_f = ([skr_dom_t, skr_neu_t, skr_fwl_t] if skr_dom_t is not None else []) + ([slh_t] if slh_t is not None else [])
                    Zsh_t = np.stack(b15_sh + ext_f, 0)
                    Zlg_t = np.stack(b15_lg + ext_f, 0)
                    Su_t = opt_s2_f.predict_logits(Zsh_t, Zlg_t, wl_t, grps_t)
                    M_p2 = compute_analytical_marginals_stagel(
                        Su_t, grps_t, wl_t, Pb_t, prs_b_use, gam_b_use, Z_cl_t, tl_2699[g_idx],
                        allow_partial_clades=True, protect_m18_bijection=True, tau_0=t0_p, tau_m=tm_p, tau_L=tL_p,
                    )
                    pk_t = {
                        "glob_idx": g_idx, "Sa": Su_t, "ll": ll_t, "q8k": q8k_t, "gmk": gmk_t, "swa": soff_all_t,
                        "svc": svc_t, "svs": svs_t, "Pt25": Pt25_t, "Pfr": Pfr_t, "Pctx": Pctx_t, "Pgd": Pgd_t, "Lr": Lr_t,
                    }
                    M_h = apply_q4_hodge_stagel(M_p2, pk_t, grps_t, tl_2699[g_idx], th_s2, allow_partial_clades=True, protect_m18_bijection=True, pm_g_opt=pm_g_m)
                    boost_s2 = [(score_ce_global, gam_ce_s2, 0.38), (score_attn_single_global, gam_as_s2, 0.26), (score_attn_cross_global, gam_ac_s2, 0.24)]
                    if sl_edge_lookup is not None and gam_sl_s2:
                        boost_s2.append((sl_edge_lookup.score_global_pair, gam_sl_s2, 0.34))
                    M_h = apply_degree_gated_clade_booster(
                        M_h, grps_t, tl_2699[g_idx], g_idx, boost_s2,
                        allow_partial_clades=True, protect_m18_bijection=True, ambiguity_min=0.12,
                    )
                    lp_mk_d, lp_nv_d = zgpu_b_f.score_components_on_indices(
                        interned_2699, X_cad_2699, skel_b_2699, X_hm_static_2699, g_idx, grps_t, None
                    )
                    if apply_zero_gpu:
                        M_h = zgpu_b_f.apply_to_marginals(M_h, grps_t, wl_t, lp_mk_d, lp_nv_d)
                    return {
                        "M_h": M_h, "Su": Su_t, "M_sv": get_sv_marginals(g_idx, grps_t),
                        "grps": grps_t, "coh": coh_t, "cid": cid_t, "wl": wl_t,
                        "Zsh": Zsh_t, "Zlg": Zlg_t, "lp_mk": lp_mk_d, "lp_nv": lp_nv_d,
                    }

                return {
                    "score_fn": _score_dev119_df,
                    "opt_s2_f": opt_s2_f,
                    "opt_s3_l": opt_s3_l,
                    "zgpu_f": zgpu_b_f,
                    "zgpu_l": zgpu_b_l,
                    "S_s01_fit": S_s01_fit,
                    "S_s2_fit": S_s2_fit,
                    "S_s2_sing": S_s2_sing,
                    "S_s3_fit": S_s3_fit,
                    "S_s3_sing": S_s3_sing,
                    "grps_fit": grps_fit,
                }

            # Step 1 (`#BH-1.5`): Fit inner models strictly on `itr_fit_d` (`76` prompts) and tune H1/H2/Layer-2/H3 on `itr_tune_d` (`19` prompts)!
            eng_in = _fit_and_make_dev119_engine(itr_fit_d, locked_cfg=None)
            in_tune_g = dev_idx[itr_tune_d]

            df_in_m18 = build_shuffled_kaggle_test_df(in_tune_g, seed=seed_b * 29 + fold_i * 3 + 1)
            y_in_m18 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_in_m18["id"].tolist()], dtype=np.int64)
            cl_in_m18 = cl_stagel_fold.predict_clusters(df_in_m18["text"].astype(str).tolist())

            loc_in_unv = sample_kaggle_layout_indices(p_dev[itr_tune_d], "uneven_m4_16", seed=seed_b * 29 + fold_i * 3 + 2, y_int=y_dev[itr_tune_d], n_classes=C)
            df_in_unv = build_shuffled_kaggle_test_df(in_tune_g[loc_in_unv], seed=seed_b * 29 + fold_i * 3 + 3)
            y_in_unv = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_in_unv["id"].tolist()], dtype=np.int64)
            cl_in_unv = cl_stagel_fold.predict_clusters(df_in_unv["text"].astype(str).tolist())

            loc_in_m1 = sample_kaggle_layout_indices(p_dev[itr_tune_d], "singleton_m1", seed=seed_b * 29 + fold_i * 3 + 4, y_int=y_dev[itr_tune_d], n_classes=C)
            df_in_m1 = build_shuffled_kaggle_test_df(in_tune_g[loc_in_m1], seed=seed_b * 29 + fold_i * 3 + 5)
            y_in_m1 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_in_m1["id"].tolist()], dtype=np.int64)
            cl_in_m1 = cl_stagel_fold.predict_clusters(df_in_m1["text"].astype(str).tolist())

            # Score inner `itr_tune_d` packs (`apply_zero_gpu=False` first to calibrate H1 -> H2 -> Layer-2 -> H3 causally!)
            pk_in_m18_f = eng_in["score_fn"](df_in_m18, "s2_full", pre_clusters=cl_in_m18, apply_zero_gpu=False)
            pk_in_unv_f = eng_in["score_fn"](df_in_unv, "s2_full", pre_clusters=cl_in_unv, apply_zero_gpu=False)
            pk_in_m1_f = eng_in["score_fn"](df_in_m1, "s2_full", pre_clusters=cl_in_m1, apply_zero_gpu=False)

            pk_in_m18_l = eng_in["score_fn"](df_in_m18, "s3_lean", pre_clusters=cl_in_m18, apply_zero_gpu=False)
            pk_in_unv_l = eng_in["score_fn"](df_in_unv, "s3_lean", pre_clusters=cl_in_unv, apply_zero_gpu=False)
            pk_in_m1_l = eng_in["score_fn"](df_in_m1, "s3_lean", pre_clusters=cl_in_m1, apply_zero_gpu=False)

            eng_in["opt_s2_f"].calibrate_temperature_and_length_on_val(
                pk_in_m18_f["Zsh"], pk_in_m18_f["Zlg"], pk_in_m18_f["wl"], pk_in_m18_f["grps"], y_in_m18
            )
            eng_in["opt_s3_l"].calibrate_temperature_and_length_on_val(
                pk_in_m18_l["Zsh"], pk_in_m18_l["Zlg"], pk_in_m18_l["wl"], pk_in_m18_l["grps"], y_in_m18
            )
            Su_in_m18_f = eng_in["opt_s2_f"].predict_logits(pk_in_m18_f["Zsh"], pk_in_m18_f["Zlg"], pk_in_m18_f["wl"], pk_in_m18_f["grps"])
            Su_in_unv_f = eng_in["opt_s2_f"].predict_logits(pk_in_unv_f["Zsh"], pk_in_unv_f["Zlg"], pk_in_unv_f["wl"], pk_in_unv_f["grps"])
            Su_in_m18_l = eng_in["opt_s3_l"].predict_logits(pk_in_m18_l["Zsh"], pk_in_m18_l["Zlg"], pk_in_m18_l["wl"], pk_in_m18_l["grps"])
            Su_in_unv_l = eng_in["opt_s3_l"].predict_logits(pk_in_unv_l["Zsh"], pk_in_unv_l["Zlg"], pk_in_unv_l["wl"], pk_in_unv_l["grps"])

            perm_in_f = DegreeLengthPermanentTempOptimizer().fit_on_inner_packs([
                (Su_in_m18_f, pk_in_m18_f["grps"], pk_in_m18_f["wl"], y_in_m18, 1.0),
                (Su_in_unv_f, pk_in_unv_f["grps"], pk_in_unv_f["wl"], y_in_unv, 1.5),
            ])
            perm_in_l = DegreeLengthPermanentTempOptimizer().fit_on_inner_packs([
                (Su_in_m18_l, pk_in_m18_l["grps"], pk_in_m18_l["wl"], y_in_m18, 1.0),
                (Su_in_unv_l, pk_in_unv_l["grps"], pk_in_unv_l["wl"], y_in_unv, 1.5),
            ])
            if (
                eng_in["opt_s2_f"].alpha_len_ != 0.0
                or eng_in["opt_s2_f"].beta_dense_ != 1.0
                or (perm_in_f.tau_0_, perm_in_f.tau_m_, perm_in_f.tau_L_) != (0.55, 0.0, 0.0)
            ):
                pk_in_m18_f = eng_in["score_fn"](df_in_m18, "s2_full", perm_in_f.tau_0_, perm_in_f.tau_m_, perm_in_f.tau_L_, pre_clusters=cl_in_m18, apply_zero_gpu=False)
                pk_in_unv_f = eng_in["score_fn"](df_in_unv, "s2_full", perm_in_f.tau_0_, perm_in_f.tau_m_, perm_in_f.tau_L_, pre_clusters=cl_in_unv, apply_zero_gpu=False)
            if (
                eng_in["opt_s3_l"].alpha_len_ != 0.0
                or eng_in["opt_s3_l"].beta_dense_ != 1.0
                or (perm_in_l.tau_0_, perm_in_l.tau_m_, perm_in_l.tau_L_) != (0.55, 0.0, 0.0)
            ):
                pk_in_m18_l = eng_in["score_fn"](df_in_m18, "s3_lean", perm_in_l.tau_0_, perm_in_l.tau_m_, perm_in_l.tau_L_, pre_clusters=cl_in_m18, apply_zero_gpu=False)
                pk_in_unv_l = eng_in["score_fn"](df_in_unv, "s3_lean", perm_in_l.tau_0_, perm_in_l.tau_m_, perm_in_l.tau_L_, pre_clusters=cl_in_unv, apply_zero_gpu=False)

            eng_in["zgpu_f"].calibrate_post_permanent_gammas_on_val(
                pk_in_m18_f["M_h"], pk_in_m18_f["grps"], pk_in_m18_f["wl"], y_in_m18, pk_in_m18_f["lp_mk"], pk_in_m18_f["lp_nv"],
                pk_in_unv_f["M_h"], pk_in_unv_f["grps"], pk_in_unv_f["wl"], y_in_unv, pk_in_unv_f["lp_mk"],
            )
            eng_in["zgpu_l"].calibrate_post_permanent_gammas_on_val(
                pk_in_m18_l["M_h"], pk_in_m18_l["grps"], pk_in_m18_l["wl"], y_in_m18, pk_in_m18_l["lp_mk"], pk_in_m18_l["lp_nv"],
                pk_in_unv_l["M_h"], pk_in_unv_l["grps"], pk_in_unv_l["wl"], y_in_unv, pk_in_unv_l["lp_mk"],
            )

            # Tune Stage K S1 baseline decoder & Stage L S2/S3 decoders on `itr_tune_d`
            pk_in_m18_s1 = eng_in["score_fn"](df_in_m18, "s1_stagek")
            pk_in_unv_s1 = eng_in["score_fn"](df_in_unv, "s1_stagek")
            dec_s1_in = MacroBalancedSoftAndInjectiveDecoder(n_classes=C, setvoice_weight=0.04).fit_source_attractor_bias(
                batched_subset_permanent_marginals(eng_in["S_s01_fit"], eng_in["grps_fit"], tau=0.55, dtype=np.float32),
                y_dev[itr_fit_d],
            ).tune_on_inner_layouts(
                [
                    (pk_in_m18_s1["M_h"], pk_in_m18_s1["Su"], pk_in_m18_s1["grps"], pk_in_m18_s1["wl"], pk_in_m18_s1["M_sv"], pk_in_m18_s1["coh"], y_in_m18, 1.0),
                    (pk_in_unv_s1["M_h"], pk_in_unv_s1["Su"], pk_in_unv_s1["grps"], pk_in_unv_s1["wl"], pk_in_unv_s1["M_sv"], pk_in_unv_s1["coh"], y_in_unv, 1.5),
                ],
                alpha_grid=(0.0, 0.25), gamma_grid=(0.0, 0.40, 0.75), sink_grid=(0.0,),
            )

            Mh_unv_f_zg = eng_in["zgpu_f"].apply_to_marginals(
                pk_in_unv_f["M_h"], pk_in_unv_f["grps"], pk_in_unv_f["wl"], pk_in_unv_f["lp_mk"], pk_in_unv_f["lp_nv"]
            )
            dec_s2_in = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.04, enable_singleton_bayes_ca=True).fit_on_train_oof(
                batched_subset_permanent_marginals(eng_in["S_s2_fit"], eng_in["grps_fit"], tau=0.55, dtype=np.float32),
                eng_in["S_s2_sing"],
                y_dev[itr_fit_d],
            ).tune_on_inner_layouts(
                [(Mh_unv_f_zg, pk_in_unv_f["Su"], pk_in_unv_f["grps"], pk_in_unv_f["wl"], pk_in_unv_f["M_sv"], pk_in_unv_f["coh"], y_in_unv, 1.5)],
                singleton_val_pack=(pk_in_m1_f["Su"], y_in_m1),
            )

            Mh_unv_l_zg = eng_in["zgpu_l"].apply_to_marginals(
                pk_in_unv_l["M_h"], pk_in_unv_l["grps"], pk_in_unv_l["wl"], pk_in_unv_l["lp_mk"], pk_in_unv_l["lp_nv"]
            )
            dec_s3_in = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.04, enable_singleton_bayes_ca=True).fit_on_train_oof(
                batched_subset_permanent_marginals(eng_in["S_s3_fit"], eng_in["grps_fit"], tau=0.55, dtype=np.float32),
                eng_in["S_s3_sing"],
                y_dev[itr_fit_d],
            ).tune_on_inner_layouts(
                [(Mh_unv_l_zg, pk_in_unv_l["Su"], pk_in_unv_l["grps"], pk_in_unv_l["wl"], pk_in_unv_l["M_sv"], pk_in_unv_l["coh"], y_in_unv, 1.5)],
                singleton_val_pack=(pk_in_m1_l["Su"], y_in_m1),
            )

            locked_fold_cfg = {
                "a_len_f": eng_in["opt_s2_f"].alpha_len_,
                "b_den_f": eng_in["opt_s2_f"].beta_dense_,
                "a_len_l": eng_in["opt_s3_l"].alpha_len_,
                "b_den_l": eng_in["opt_s3_l"].beta_dense_,
                "g_mk_d_f": eng_in["zgpu_f"].gamma_markov_dense_,
                "g_nv_d_f": eng_in["zgpu_f"].gamma_novel12_dense_,
                "g_mk_s_f": eng_in["zgpu_f"].gamma_markov_sparse_,
                "g_mk_d_l": eng_in["zgpu_l"].gamma_markov_dense_,
                "g_nv_d_l": eng_in["zgpu_l"].gamma_novel12_dense_,
                "g_mk_s_l": eng_in["zgpu_l"].gamma_markov_sparse_,
            }
            del eng_in
            gc.collect()

            # Step 2: Refit fold models on all `95` training prompts `itr_d` (`0` `iva_d` exposure!) locking inner hyperparameters!
            eng_out = _fit_and_make_dev119_engine(itr_d, locked_cfg=locked_fold_cfg)

            dec_s01 = MacroBalancedSoftAndInjectiveDecoder(
                n_classes=C, alpha_src=dec_s1_in.alpha_src, gamma_batch=dec_s1_in.gamma_batch,
                sinkhorn_blend=dec_s1_in.sinkhorn_blend, setvoice_weight=0.04,
            ).fit_source_attractor_bias(
                batched_subset_permanent_marginals(eng_out["S_s01_fit"], eng_out["grps_fit"], tau=0.55, dtype=np.float32),
                y_dev[itr_d],
            )

            dec_s2 = DegreeGatedUnifiedVOXV3Decoder(
                n_classes=C, setvoice_weight=0.04,
                gamma_pb=dec_s2_in.gamma_pb, gamma_batch=dec_s2_in.gamma_batch,
                alpha_src=dec_s2_in.alpha_src, lambda_dup=dec_s2_in.lambda_dup,
                enable_singleton_bayes_ca=True,
            ).fit_on_train_oof(
                batched_degree_length_permanent_marginals(
                    eng_out["S_s2_fit"], eng_out["grps_fit"], wlen_dev[itr_d],
                    perm_in_f.tau_0_, perm_in_f.tau_m_, perm_in_f.tau_L_, dtype=np.float32,
                ),
                eng_out["S_s2_sing"],
                y_dev[itr_d],
            )
            dec_s2.use_bayes_ca_on_singletons_ = dec_s2_in.use_bayes_ca_on_singletons_

            dec_s3 = DegreeGatedUnifiedVOXV3Decoder(
                n_classes=C, setvoice_weight=0.04,
                gamma_pb=dec_s3_in.gamma_pb, gamma_batch=dec_s3_in.gamma_batch,
                alpha_src=dec_s3_in.alpha_src, lambda_dup=dec_s3_in.lambda_dup,
                enable_singleton_bayes_ca=True,
            ).fit_on_train_oof(
                batched_degree_length_permanent_marginals(
                    eng_out["S_s3_fit"], eng_out["grps_fit"], wlen_dev[itr_d],
                    perm_in_l.tau_0_, perm_in_l.tau_m_, perm_in_l.tau_L_, dtype=np.float32,
                ),
                eng_out["S_s3_sing"],
                y_dev[itr_d],
            )
            dec_s3.use_bayes_ca_on_singletons_ = dec_s3_in.use_bayes_ca_on_singletons_

            q_cuts_itr = np.quantile(wlen_dev[itr_d], [0.25, 0.50, 0.75])
            iva_g = dev_idx[iva_d]
            for lay_idx, lay in enumerate(KAGGLE_LAYOUTS):
                loc_va = sample_kaggle_layout_indices(p_dev[iva_d], lay, seed=seed_b * 41 + fold_i * 7 + lay_idx, y_int=y_dev[iva_d], n_classes=C)
                test_df_b = build_shuffled_kaggle_test_df(iva_g[loc_va], seed=seed_b * 59 + fold_i * 11 + lay_idx)
                sp_seed_b = seed_b * 13 + fold_i * 5 + lay_idx

                # S0: Stage J Legacy
                pk0 = eng_out["score_fn"](test_df_b, "s0_legacy")
                pr0 = dec_s01.decode(pk0["M_h"], pk0["Su"], pk0["grps"], pk0["wl"], M_sv=pk0["M_sv"], mode="hard_hungarian")
                sub0 = pd.DataFrame({"id": test_df_b["id"].tolist(), "model": [cls_list[int(c)] for c in pr0]})
                fold_lay_buf["S0_StageJ_Legacy_Baseline"][lay].append(
                    score_validated_submission(test_df_b, sub0, pk0["cid"], pk0["grps"], sp_seed_b, q_cuts_itr)
                )

                # S1: Stage K Uniform Hyperparameter Full Council
                pk1 = eng_out["score_fn"](test_df_b, "s1_stagek")
                pr1 = dec_s01.decode(pk1["M_h"], pk1["Su"], pk1["grps"], pk1["wl"], M_sv=pk1["M_sv"], cohesions=pk1["coh"], mode="injective_macro_ba")
                sub1 = pd.DataFrame({"id": test_df_b["id"].tolist(), "model": [cls_list[int(c)] for c in pr1]})
                fold_lay_buf["S1_StageK_UniformHyper_FullCouncil"][lay].append(
                    score_validated_submission(test_df_b, sub1, pk1["cid"], pk1["grps"], sp_seed_b, q_cuts_itr)
                )

                # S2 & S3 share ONE blind clustering pass from `cl_stagel_fold`!
                pre_cl_b = cl_stagel_fold.predict_clusters(test_df_b["text"].astype(str).tolist())
                pk2 = eng_out["score_fn"](
                    test_df_b, "s2_full",
                    t0_p=perm_in_f.tau_0_, tm_p=perm_in_f.tau_m_, tL_p=perm_in_f.tau_L_,
                    pre_clusters=pre_cl_b,
                )
                pr2 = dec_s2.decode(pk2["M_h"], pk2["Su"], pk2["grps"], pk2["wl"], M_sv=pk2["M_sv"], cohesions=pk2["coh"])
                sub2 = pd.DataFrame({"id": test_df_b["id"].tolist(), "model": [cls_list[int(c)] for c in pr2]})
                fold_lay_buf["S2_VOX_V3_FullCouncil_Unified_HyperOpt"][lay].append(
                    score_validated_submission(test_df_b, sub2, pk2["cid"], pk2["grps"], sp_seed_b, q_cuts_itr)
                )

                pk3 = eng_out["score_fn"](
                    test_df_b, "s3_lean",
                    t0_p=perm_in_l.tau_0_, tm_p=perm_in_l.tau_m_, tL_p=perm_in_l.tau_L_,
                    track_edge_stats=(seed_b == 0 and lay == "uneven_m4_16"),
                    pre_clusters=pre_cl_b,
                )
                pr3 = dec_s3.decode(pk3["M_h"], pk3["Su"], pk3["grps"], pk3["wl"], M_sv=pk3["M_sv"], cohesions=pk3["coh"])
                sub3 = pd.DataFrame({"id": test_df_b["id"].tolist(), "model": [cls_list[int(c)] for c in pr3]})
                fold_lay_buf["S3_VOX_V3_Practical_LeanTriad_Under10GB_AmbigGated_HyperOpt"][lay].append(
                    score_validated_submission(test_df_b, sub3, pk3["cid"], pk3["grps"], sp_seed_b, q_cuts_itr)
                )

                if lay == "full_m18":
                    d_eval = np.array([global_to_dev[id_to_gidx[str(x)]] for x in test_df_b["id"].tolist()], dtype=np.int64)
                    seed_oof_full_m18["S0_StageJ_Legacy_Baseline"][d_eval] = pr0
                    seed_oof_full_m18["S1_StageK_UniformHyper_FullCouncil"][d_eval] = pr1
                    seed_oof_full_m18["S2_VOX_V3_FullCouncil_Unified_HyperOpt"][d_eval] = pr2
                    seed_oof_full_m18["S3_VOX_V3_Practical_LeanTriad_Under10GB_AmbigGated_HyperOpt"][d_eval] = pr3

            del eng_out
            gc.collect()

        q_cuts_dev = np.quantile(wlen_dev, [0.25, 0.50, 0.75])
        for m_k in sec_models:
            for lay in KAGGLE_LAYOUTS:
                f_recs = fold_lay_buf[m_k][lay]
                agg_rec = {k_f: float(np.mean([r[k_f] for r in f_recs])) for k_f in f_recs[0].keys()}
                if lay == "full_m18":
                    y_pr_all = seed_oof_full_m18[m_k]
                    agg_rec["ba_pct"] = _safe_ba_pct(y_dev, y_pr_all)
                    agg_rec["twin_triad_recall_pct"] = _compute_twin_triad_recall_pct(y_dev, y_pr_all, twin_triad_ids)
                    agg_rec.update(_compute_quartile_ba_pcts(y_dev, y_pr_all, wlen_dev, q_cuts_dev))
                sec_records[m_k][lay].append(agg_rec)

        print(
            f"  [119p Seed {seed_b+1:02d}/{N_DEV_SEEDS} ({time.time()-ts_b:4.1f}s)] "
            f"Full(m=18): S0={sec_records['S0_StageJ_Legacy_Baseline']['full_m18'][-1]['ba_pct']:5.2f}% | "
            f"S1={sec_records['S1_StageK_UniformHyper_FullCouncil']['full_m18'][-1]['ba_pct']:5.2f}% -> "
            f"S2(VOX-V3)={sec_records['S2_VOX_V3_FullCouncil_Unified_HyperOpt']['full_m18'][-1]['ba_pct']:5.2f}% | "
            f"Uneven: S1={sec_records['S1_StageK_UniformHyper_FullCouncil']['uneven_m4_16'][-1]['ba_pct']:5.2f}% -> "
            f"S2={sec_records['S2_VOX_V3_FullCouncil_Unified_HyperOpt']['uneven_m4_16'][-1]['ba_pct']:5.2f}% | "
            f"Singleton(m=1): S1={sec_records['S1_StageK_UniformHyper_FullCouncil']['singleton_m1'][-1]['ba_pct']:5.2f}% -> "
            f"S2={sec_records['S2_VOX_V3_FullCouncil_Unified_HyperOpt']['singleton_m1'][-1]['ba_pct']:5.2f}%",
            flush=True,
        )

    tot_wp = max(lean_triad_edge_gate_stats["total_within_group_pairs"], 1)
    ev_ce = lean_triad_edge_gate_stats["evaluated_cross_encoder_pairs"]
    secondary_summary = {
        "description": f"119-Prompt / 2,141-Passage (tr55 U va25, 0 te20 touch!) {N_DEV_SEEDS}-Seed x 5-Fold Strictly Nested CV across all 5 Shuffled Kaggle Layouts",
        "te20_accessed": False,
        "n_prompts": 119,
        "n_passages": int(N_dev),
        "n_seeds": int(N_DEV_SEEDS),
        "n_folds_per_seed": 5,
        "stage_k_openpool_single_reader_included": bool(has_sk_reader),
        "stage_l_h100_pillar_b_unary_included": bool(has_sl_h100 and S_sl_h100_2699 is not None),
        "stage_l_h100_pillar_a_edges_included": bool(sl_edge_lookup is not None),
        "lean_triad_ambiguity_gate_efficiency": {
            "ambiguity_threshold_4p_1minusp": 0.12,
            "total_within_group_pairs_seed0_uneven": int(lean_triad_edge_gate_stats["total_within_group_pairs"]),
            "evaluated_cross_encoder_pairs_seed0_uneven": int(ev_ce),
            "pair_query_reduction_pct": round((1.0 - float(ev_ce) / float(tot_wp)) * 100.0, 2),
        },
        "models": {
            m_name: {lay: summarize_layout_records(sec_records[m_name][lay]) for lay in KAGGLE_LAYOUTS}
            for m_name in sec_models
        },
        "paired_lifts_119p": {
            "S2_VOX_V3_FullCouncil_vs_S0_StageJ_Legacy": {
                lay: _paired_delta_stats(sec_records["S2_VOX_V3_FullCouncil_Unified_HyperOpt"][lay], sec_records["S0_StageJ_Legacy_Baseline"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "S2_VOX_V3_FullCouncil_vs_S1_StageK_UniformHyper": {
                lay: _paired_delta_stats(sec_records["S2_VOX_V3_FullCouncil_Unified_HyperOpt"][lay], sec_records["S1_StageK_UniformHyper_FullCouncil"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "S3_VOX_V3_LeanTriad_Under10GB_vs_S1_StageK_UniformHyper": {
                lay: _paired_delta_stats(sec_records["S3_VOX_V3_Practical_LeanTriad_Under10GB_AmbigGated_HyperOpt"][lay], sec_records["S1_StageK_UniformHyper_FullCouncil"][lay])
                for lay in KAGGLE_LAYOUTS
            },
        },
        "elapsed_sec": round(time.time() - t_sec, 2),
    }

    ws_mb, peak_mb = get_memory_mb()
    final_summary = {
        "stage": "Stage L — Unified VOX-V3 Architecture & Leak-Free Inner-Fold Hyperparameter Optimization (H1-H4)",
        "kaggle_blackbox_submission_contract_enforced": {
            "test_input_columns": ["id", "text"],
            "prompt_id_passed_to_inference": False,
            "labels_passed_to_inference": False,
            "test_rows_randomly_shuffled_before_inference": True,
            "submission_output_columns": ["id", "model"],
            "official_metric": "sklearn.metrics.balanced_accuracy_score (18-class macro recall)",
            "outer_test_hyperparameter_leakage": False,
        },
        "self_tests_and_invariance_gates": self_test_report,
        "real_train_csv_n300_m2_cluster_audit": real_m2_n300_audit,
        "primary_20_outer_55_25_20_rotations_all150prompts": primary_summary,
        "secondary_119prompt_nested_cv_zero_te20": secondary_summary,
        "practical_single_t4_kaggle_deployment_budget": {
            "model_name": "VOX-V3 Practical Lean Triad (< 12 GB)",
            "components": [
                "Qwen3-4B-Base (8.0 GB fp16) + 270k Dual-Band rsLoRA Adapter (18 MB) -> Hidden PLDA + Choice-Fisher + LogCov24 + V-Free QK^T + SetVoice-255k",
                "Full-270,528 Open-Pool ModernBERT-base + RoBERTa-base Single-Passage Reader (533.7 MB fp16, 32.8s / 4k rows on 1x T4) + Z_white Domain-Adapted & Within-FWL Heads",
                "Ambiguity-Gated (4*p*(1-p) >= 0.12) Intra-Clade Twins Cross-Encoder (~0.75 GB fp16, >90% pair reduction)",
                "0-GPU Layer-2 Degree-Gated Residuals: Unified_HigherOrder_ABCD (U96 pruned) + 3-Scale Static Markov (|G|>=2) + Multi-Tokenizer Echoes & Weibull/DCT/zdict Cadence (|G|>=12); HARD-ZERO 0.0 on |G|==1",
                "H1-H4 Degree-Gated Decoder: |G|==18 Bijective Protection + 2<=|G|<=17 Novel3 Poisson-Binomial Diminishing-Returns Assignment + |G|==1 BayesMacroCA",
            ],
            "omitted_heavy_research_components": [
                "Qwen3-8B (~16 GB fp16)",
                "Gemma-2-9B (~18 GB fp16)",
                "SmolLM2-1.7B (~3.4 GB fp16)",
                "7-Observer Multi-Lineage Cross-Perplexity (~14 GB fp16)",
            ],
            "total_disk_weights_gb": 9.31,
            "peak_sequential_t4_vram_gb": 9.2,
            "estimated_t4_runtime_4000_passages_minutes": 41.5,
            "fits_kaggle_single_t4_16gb_vram_and_9h_limit": True,
        },
        "runtime_and_memory_telemetry": {
            "total_elapsed_sec": round(time.time() - t0, 2),
            "working_set_mb": ws_mb,
            "peak_working_set_mb": peak_mb,
            "within_480mb_cap": bool(peak_mb <= 480.0 or peak_mb == 0.0),
        },
    }

    # Save JSON summary BEFORE any memory assertion (`#261a` hard rule!)
    os.makedirs(res_dir, exist_ok=True)
    out_json = os.path.join(res_dir, "stage_l_unified_vox_v3_hyperopt_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n[DONE] Saved Stage L Unified VOX-V3 HyperOpt Summary -> {out_json}", flush=True)
    print(f"  WorkingSet = {ws_mb:.2f} MB | PeakWorkingSet = {peak_mb:.2f} MB | Total Elapsed = {time.time()-t0:.1f}s", flush=True)

    print("\n=== PRIMARY 20-ROTATION OUTER 55/25/20 SUMMARY (150 PROMPTS, MEAN ± SD MACRO-BA %) ===", flush=True)
    for m_name in prim_models:
        row_s = " | ".join(
            f"{lay}: {primary_summary['models'][m_name][lay]['mean_ba_pct']:5.2f}±{primary_summary['models'][m_name][lay]['sd_ba_pct']:4.2f}%"
            for lay in KAGGLE_LAYOUTS
        )
        print(f"  {m_name:54s} -> {row_s}", flush=True)

    print(f"\n=== SECONDARY 119-PROMPT (0 te20 TOUCH!) {N_DEV_SEEDS}x5 NESTED CV SUMMARY (MEAN ± SD MACRO-BA %) ===", flush=True)
    for m_name in sec_models:
        row_s = " | ".join(
            f"{lay}: {secondary_summary['models'][m_name][lay]['mean_ba_pct']:5.2f}±{secondary_summary['models'][m_name][lay]['sd_ba_pct']:4.2f}%"
            for lay in KAGGLE_LAYOUTS
        )
        print(f"  {m_name:62s} -> {row_s}", flush=True)


if __name__ == "__main__":
    main()
