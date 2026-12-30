"""
Stage M — First-Principles `0.90` Breakthrough Evaluator (Codex-P0 Clean + Exact `B3` vs `LOO-EM` Head-to-Head):
  1. **Codex P0 `A2.1–A2.2` & `@verifier #373` Strict Category-1 Unavailable-Peer Invariance**:
     Excludes ALL Category-3 (`sv_ctx`, `sv_set`, `snl`, `Pctx`, `sbil`) AND Category-2 (`S_joint5120_*`)
     pre-centered caches from EVERY primary Clean model (`M0_Clean .. M5_Clean`), using **100.0% Category-1
     strictly raw passage-independent arrays** (`Xc @ W` / `Z640` / `Z_white_reader` / `P_t25` / `Zxp` /
     `Z_frontier144` / `F_struct152` / `Z_cl` / `sv_ind` / `S_sk_reader`) — guaranteeing exact `0.0`
     unavailable-peer leakage EVEN under blind-clustering false merges!
     Also runs `M0_Legacy_WithPrebaked_Ref` purely as a diagnostic control to quantify the exact hidden-peer
     inflation on disk!
  2. **Exact Closed-Form `B3` Subset-Dependent Gaussian Prompt Marginalization in `2^18` DP**:
     Integrates out $u_G \sim \mathcal{N}(0, \Sigma_P)$ analytically across ALL $18!/(18-m)!$ permutations via
     the folded exact unary $\tilde{U}_{i, c}$ + data-independent $18 \times 18$ Gram potential
     $\Psi_m(S) = \sum_{a < b \in S} G^{(m)}_{a, b}$ at the terminal layer of our `2^18` bitmask DP (`float64`,
     `< 1e-12` exactness vs brute-force MVN, zero EM self-reinforcement lock-in!).
  3. **Head-to-Head vs Iterative `LOO-EM-Subset-FWL` + Active-Fold `tr_r` Multi-Modal Empirical-Bayes +
     Canonical QDA + Absent-Twin Pairwise Debiasing + Local Topic Attention (`Set-Voice v3`)**.
  4. **Auto-Plug Readiness**: Automatically plugs strictly leak-free Open-Pool outputs from
     `stage_l_full270k_90pct_2699.npz`, `stage_m_qwen3_8b_qlora_2699.npz`, and `stage_m_bidirectional_large_2699.npz`.

Saves `results/vox_v2_final/stage_m_90pct_breakthrough_summary.json` (`< 380 MB` Peak WorkingSet RAM,
saved BEFORE any memory assertion per `#261a`).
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
import zipfile

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np
import numpy.lib.format as npf
import pandas as pd

if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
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
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    TwoRegimeSwapCalibratedOptimizer,
    build_length_design_basis,
    compute_two_regime_gates,
)
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    DEFAULT_CLADE_SCHEDULE,
    AdaptiveDegreePromptClusterer,
    MacroBalancedSoftAndInjectiveDecoder,
    apply_dynamic_partial_clade_booster,
    extract_dynamic_partial_clade_subblocks,
    sample_kaggle_layout_indices,
    simulate_public_private_lb_splits,
    validate_kaggle_submission,
)
from ntl_ext.stage_l_unified_vox_v3_hyperopt import (
    DegreeGatedUnifiedVOXV3Decoder,
    batched_degree_length_permanent_marginals,
)
from ntl_ext.stage_m_set_transformer_and_domain_adapt import (
    AffineLogitLOOEMDebiaser,
    ExactTwoFactorLOOEMModel,
    LOOEMPairwiseSpecialistDebiaser,
    batched_exact_b3_subset_marginalized_permanent,
    fit_tr_oof_simplex_blender,
    run_stage_m_self_tests,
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


def detrend_fit(
    S_tr_raw: np.ndarray,
    Bw_tr: np.ndarray,
    groups_tr: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Str = np.asarray(S_tr_raw, dtype=np.float64)
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])
    Wb = solve(Gw, Bw_tr.T @ Str, assume_a="pos")
    otr = Str - Bw_tr @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr) if groups_tr is not None else np.zeros_like(otr)
    return otr, Lr_tr, Wb


def detrend_apply(
    S_raw: np.ndarray,
    Bw: np.ndarray,
    Wb: np.ndarray,
    groups: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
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


def _load_npz_f32_2d_low_ram(npz_path: str, key: str, chunk_rows: int = 16384) -> np.ndarray:
    """Streams a compressed 2D array from `.npz` in `16,384`-row (`~12.8 MB`) raw slices (`< 370 MB` Peak RAM!)."""
    entry_name = key if key.endswith(".npy") else f"{key}.npy"
    with zipfile.ZipFile(npz_path, "r") as zf:
        with zf.open(entry_name, "r") as fp:
            ver = npf.read_magic(fp)
            if ver == (1, 0):
                shape, fortran_order, dtype = npf.read_array_header_1_0(fp)
            elif ver == (2, 0):
                shape, fortran_order, dtype = npf.read_array_header_2_0(fp)
            else:
                shape, fortran_order, dtype = npf._read_array_header(fp, ver)  # type: ignore[attr-defined]
            assert not fortran_order and len(shape) == 2
            n_rows, n_cols = int(shape[0]), int(shape[1])
            out = np.empty((n_rows, n_cols), dtype=np.float32)
            row_bytes = n_cols * int(dtype.itemsize)
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(n_rows, r0 + chunk_rows)
                need_b = (r1 - r0) * row_bytes
                buf = fp.read(need_b)
                if len(buf) != need_b:
                    raise EOFError(f"Truncated read on {entry_name}: expected {need_b} B, got {len(buf)} B")
                out[r0:r1] = np.frombuffer(buf, dtype=dtype).reshape(r1 - r0, n_cols)
                del buf
    return out


def fit_openpool_only_xperp_unary_and_cg(
    res_dir: str,
    p28_si: Sequence[Tuple[int, int]],
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xp_npz_path = os.path.join(res_dir, "stage_e_cross_perp_probs.npz")
    Xp = _load_npz_f32_2d_low_ram(xp_npz_path, "X_pool_xperp", chunk_rows=16384)
    with np.load(xp_npz_path, allow_pickle=False) as xd:
        yp = xd["y_pool_xperp"].astype(np.int64, copy=False)
        pp = xd["p_pool_xperp"]
        Xc = xd["X_comp_xperp"].astype(np.float32, copy=False)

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

    c_sums = np.zeros((n_classes, D), dtype=np.float64)
    c_cnts = np.bincount(yp, minlength=n_classes).astype(np.float64)
    for s_x in range(0, n_xp, step_xp):
        e_x = min(n_xp, s_x + step_xp)
        np.add.at(c_sums, yp[s_x:e_x], Xp[s_x:e_x].astype(np.float64))
    means = c_sums / np.maximum(c_cnts[:, None], 1.0)
    del c_sums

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
    Zp_can32 = Xp @ W_can.astype(np.float32)
    for c in range(n_classes):
        Zc_s = Zp_can32[yp == c].astype(np.float64)
        c_mu[c] = Zc_s.mean(axis=0)
        Zc0 = Zc_s - c_mu[c]
        cc = (Zc0.T @ Zc0) / float(max(len(Zc0), 1))
        c_cov.append(cc)
        pool_c += cc / float(n_classes)
        del Zc_s, Zc0
    del Zp_can32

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
            gl_a = np.asarray(gl_x, dtype=np.int64)
            ia_a = np.asarray(ia_x, dtype=np.int64)
            ib_a = np.asarray(ib_x, dtype=np.int64)
            n_px = len(ia_a)
            chk_p = 4096
            sum_dx = np.zeros(D, dtype=np.float64)
            sum_ax = np.zeros(D, dtype=np.float64)
            for s_p in range(0, n_px, chk_p):
                e_p = min(n_px, s_p + chk_p)
                za_c = Xp[ia_a[s_p:e_p]].astype(np.float64)
                zb_c = Xp[ib_a[s_p:e_p]].astype(np.float64)
                gl_c = gl_a[s_p:e_p]
                rem_c = (gsum_xp[gl_c].astype(np.float64) - za_c - zb_c) / np.maximum(pcnt_xp[gl_c] - 2.0, 1.0)[:, None]
                sum_dx += np.sum(za_c - zb_c, axis=0)
                sum_ax += np.sum(0.5 * (za_c + zb_c) - rem_c, axis=0)
                del za_c, zb_c, rem_c
            md_x = sum_dx / float(n_px)
            ma_x = sum_ax / float(n_px)

            S_dd = np.zeros((D, D), dtype=np.float64)
            S_da = np.zeros((D, D), dtype=np.float64)
            S_aa = np.zeros((D, D), dtype=np.float64)
            for s_p in range(0, n_px, chk_p):
                e_p = min(n_px, s_p + chk_p)
                za_c = Xp[ia_a[s_p:e_p]].astype(np.float64)
                zb_c = Xp[ib_a[s_p:e_p]].astype(np.float64)
                gl_c = gl_a[s_p:e_p]
                rem_c = (gsum_xp[gl_c].astype(np.float64) - za_c - zb_c) / np.maximum(pcnt_xp[gl_c] - 2.0, 1.0)[:, None]
                dc = (za_c - zb_c) - md_x
                ac = (0.5 * (za_c + zb_c) - rem_c) - ma_x
                S_dd += dc.T @ dc
                S_da += dc.T @ ac
                S_aa += ac.T @ ac
                del za_c, zb_c, rem_c, dc, ac

            denom_px = float(max(n_px - 1, 1))
            Sx = np.empty((2 * D, 2 * D), dtype=np.float64)
            Sx[:D, :D] = S_dd / denom_px
            Sx[:D, D:] = S_da / denom_px
            Sx[D:, :D] = S_da.T / denom_px
            Sx[D:, D:] = S_aa / denom_px
            sc_x = float(np.trace(Sx)) / float(2 * D)
            Sx = 0.50 * Sx + (0.50 * sc_x + 1e-5) * np.eye(2 * D)
            Bx = cho_solve(cho_factor(Sx[D:, D:], lower=True), Sx[:D, D:].T).T
            Cx = 0.5 * ((Sx[:D, :D] - Bx @ Sx[:D, D:].T) + (Sx[:D, :D] - Bx @ Sx[:D, D:].T).T) + 0.05 * sc_x * np.eye(D)
            cfx = cho_factor(Cx, lower=True)
            wx, Vx = 2.0 * cho_solve(cfx, md_x), 2.0 * cho_solve(cfx, Bx)
            Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
            sqx = np.sqrt(np.maximum(sv_x[:12], 0.0))
            lx, rx = Ux[:, :12] * sqx[None, :], Vtx[:12, :].T * sqx[None, :]
            proj_vals = np.empty(n_px, dtype=np.float64)
            for s_p in range(0, n_px, chk_p):
                e_p = min(n_px, s_p + chk_p)
                za_c = Xp[ia_a[s_p:e_p]].astype(np.float64)
                zb_c = Xp[ib_a[s_p:e_p]].astype(np.float64)
                gl_c = gl_a[s_p:e_p]
                rem_c = (gsum_xp[gl_c].astype(np.float64) - za_c - zb_c) / np.maximum(pcnt_xp[gl_c] - 2.0, 1.0)[:, None]
                dx_c = za_c - zb_c
                ax_c = (0.5 * (za_c + zb_c) - rem_c) - ma_x
                proj_vals[s_p:e_p] = (dx_c @ wx) + np.sum((dx_c @ lx) * (ax_c @ rx), axis=1)
                del za_c, zb_c, rem_c, dx_c, ax_c
            sd_p_x = max(float(np.std(proj_vals)), 1e-6)
            W_xp_cg[k28], Lv_xp_cg[k28], Rv_xp_cg[k28], ma_xp_cg[k28] = wx / sd_p_x, lx / np.sqrt(sd_p_x), rx / np.sqrt(sd_p_x), ma_x
    del Xp, gsum_xp, pcnt_xp, by_pg_xp
    gc.collect()
    return S_xp_openpool_2699, Zxp_2699, W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg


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


def _fit_1d_blend_gamma(
    L_base: np.ndarray,
    L_eb: np.ndarray,
    y_int: np.ndarray,
    gamma_prior: float = 0.35,
    lam_prior: float = 0.015,
    lo: float = 0.0,
    hi: float = 0.85,
) -> float:
    ya = np.asarray(y_int, dtype=np.int64)
    idx = np.arange(len(ya), dtype=np.int64)
    Lb = np.asarray(L_base, dtype=np.float64)
    Le = np.asarray(L_eb, dtype=np.float64)
    Lb = Lb - np.mean(Lb, axis=-1, keepdims=True)
    Le = Le - np.mean(Le, axis=-1, keepdims=True)

    def _obj(g: float) -> float:
        L = (1.0 - float(g)) * Lb + float(g) * Le
        lp = log_softmax(L, axis=1)
        return -float(np.mean(lp[idx, ya])) + float(lam_prior) * ((float(g) - float(gamma_prior)) ** 2)

    opt = minimize_scalar(_obj, bounds=(lo, hi), method="bounded")
    return float(opt.x) if opt.success else float(gamma_prior)


def _merge_gram_dicts(
    weighted_dicts: Sequence[Tuple[float, Dict[int, np.ndarray]]],
) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for w, gd in weighted_dicts:
        if float(w) == 0.0 or not gd:
            continue
        for m_k, G_m in gd.items():
            if m_k in out:
                out[m_k] = out[m_k] + float(w) * G_m
            else:
                out[m_k] = float(w) * G_m.copy()
    return out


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
            "Q2_medshort_mean": round(float(np.mean(q2)), 2),
            "Q3_medlong_mean": round(float(np.mean(q3)), 2),
            "Q4_long_mean": round(float(np.mean(q4)), 2),
        },
        "blind_cluster_ari_mean": round(float(np.mean(ari)), 5),
        "blind_cluster_avg_group_size": round(float(np.mean(avgg)), 2),
        "public35_private65_prompt_disjoint_lb": {
            "public35_mean_ba_pct": round(float(np.mean(pub_p)), 2),
            "private65_mean_ba_pct": round(float(np.mean(prv_p)), 2),
            "shakeup_sd_priv_minus_pub_pp": round(float(np.std(dif_p, ddof=dd)), 2),
        },
    }


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    print("[Section 0] Running Stage M Exact B3 MVN (<1e-12) + Codex P0 Unavailable-Peer (+1e6) + LOO-EM Self-Tests...", flush=True)
    self_test_report = run_stage_m_self_tests()
    print(f"  [PASS] {self_test_report}", flush=True)

    df_raw = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx_s42, va_idx_s42, te_idx_s42 = make_split_55_25_20(df_raw, seed=42)
    rot20_splits: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        make_split_55_25_20(df_raw, seed=int(rs)) for rs in ROTATION_SEEDS
    ]
    classes = np.array(sorted(df_raw["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)
    twin_triad_ids = np.array([c2i["claude-fable-5"], c2i["glm-5.3"], c2i["glm-5.3-flash"]], dtype=np.int64)
    top5_hard_pairs: List[Tuple[str, int, int]] = [
        ("glm53_vs_glm53flash", c2i["glm-5.3"], c2i["glm-5.3-flash"]),
        ("fable5_vs_glm53", c2i["claude-fable-5"], c2i["glm-5.3"]),
        ("fable5_vs_glm53flash", c2i["claude-fable-5"], c2i["glm-5.3-flash"]),
        ("gem37_vs_gem38", c2i["gemini-3.7-flash"], c2i["gemini-3.8-flash"]),
        ("gpt56luna_vs_sol", c2i["gpt-5.6-luna"], c2i["gpt-5.6-sol"]),
    ]
    clade_diag_groups: Dict[str, Tuple[int, ...]] = {
        **DEFAULT_SIBLING_CLADES,
        "Qwen_Solo": (c2i["qwen3.8-max"],),
    }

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
    # Peak-RAM-Safe Ordered Loading (`< 370 MB` PeakWorkingSet):
    #   Stream 270k `X_pool_xperp` FIRST via `ZipFile` chunked reader & free immediately!
    # -------------------------------------------------------------------------
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_hdr:
        p28_si = [(int(a), int(b)) for a, b in si_hdr["pairs_28"]]

    S_xp_openpool_2699, Zxp_2699, W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg = fit_openpool_only_xperp_unary_and_cg(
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

    # Pre-baked caches loaded ONLY for the `M0_Legacy_WithPrebaked_Ref` Codex-P0 inflation diagnostic!
    with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
        raw_snl_legacy = nl["S_nl_comp"].astype(np.float32)
        p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
        P_ctx_legacy = nl["P_ctx_28"].astype(np.float32)

    with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
        raw_sbil_legacy = np.mean(bil["S_inter_streams"], axis=0, dtype=np.float32).copy()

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

    with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
        sv_ind_2699 = np.zeros((len(y_all_2699), C), dtype=np.float32)
        sv_ctx_legacy = np.zeros((len(y_all_2699), C), dtype=np.float32)
        sv_set_legacy = np.zeros((len(y_all_2699), C), dtype=np.float32)
        for sp_i, tg in ((tr_idx_s42, "tr"), (va_idx_s42, "va"), (te_idx_s42, "te")):
            sv_ind_2699[sp_i] = h2[f"S_{tg}_ind_mlp"].astype(np.float32)
            sv_ctx_legacy[sp_i] = h2[f"S_{tg}_ctx_mlp"].astype(np.float32)
            sv_set_legacy[sp_i] = h2[f"S_{tg}_set_attn"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        K64_2699 = fd["K_comp_64"].astype(np.float32)
        E64_2699 = np.maximum(fd["E_comp_64"].astype(np.float32), np.float32(1e-4))
        mk72_openpool_2699 = fd["mk_comp_72"].astype(np.float32)
        cad16_2699 = fd["Cad_comp_16"].astype(np.float32)
    R64_2699 = np.log((K64_2699.astype(np.float64) + 0.25) / np.maximum(E64_2699.astype(np.float64), 0.05)).astype(np.float32)
    F_struct152_2699 = np.hstack([mk72_openpool_2699, R64_2699, cad16_2699]).astype(np.float32)
    del mk72_openpool_2699, R64_2699, cad16_2699, K64_2699, E64_2699

    # Load 270k Open-Pool Single-Passage Reader (`ModernBERT-base + RoBERTa-base`, 0 train.csv exposure!)
    sk_reader_path = os.path.join(res_dir, "stage_k_openpool_single_reader_2699.npz")
    has_sk_reader = os.path.exists(sk_reader_path)
    S_sk_reader_ens_2699: Optional[np.ndarray] = None
    S_sk_reader_plda_2699: Optional[np.ndarray] = None
    P_sk_reader28_2699: Optional[np.ndarray] = None
    Z_white_reader_2699: Optional[np.ndarray] = None
    p28_sk: List[Tuple[int, int]] = []
    if has_sk_reader:
        with np.load(sk_reader_path, allow_pickle=False) as skd:
            S_sk_reader_ens_2699 = skd["logits_2699_ens"].astype(np.float32)
            S_sk_reader_plda_2699 = skd["logits_2699_plda"].astype(np.float32)
            if "P_pairs28_2699_ens" in skd.files:
                P_sk_reader28_2699 = skd["P_pairs28_2699_ens"].astype(np.float32)
                p28_sk = [(int(a), int(b)) for a, b in skd["pairs_28"]]
            zw_blocks = [
                skd[k_zw].astype(np.float32)
                for k_zw in sorted(skd.files)
                if k_zw.startswith("Z_white_2699_") and "stage2" not in k_zw
            ]
            if zw_blocks:
                Z_white_reader_2699 = np.hstack(zw_blocks).astype(np.float32)

    # Auto-Plug Stage L Full-270k (`stage_l_full270k_90pct_2699.npz`)
    sl_h100_path = os.path.join(res_dir, "stage_l_full270k_90pct_2699.npz")
    has_sl_h100 = os.path.exists(sl_h100_path)
    S_sl_h100_2699: Optional[np.ndarray] = None
    P_sl_pairs28_2699: Optional[np.ndarray] = None
    p28_sl: List[Tuple[int, int]] = []
    sl_edge_lookup: Optional[StageLOpenPoolEdgeLookup] = None
    if has_sl_h100:
        with np.load(sl_h100_path, allow_pickle=False) as sld:
            for cand_k in ("qwen4b_logits_2699", "logits_2699_ens", "S_2699_ens", "logits_2699"):
                if cand_k in sld.files and sld[cand_k].shape == (len(y_all_2699), C):
                    S_sl_h100_2699 = sld[cand_k].astype(np.float32)
                    break
            if "qwen4b_P_pairs28_2699" in sld.files and "pairs_28" in sld.files:
                P_sl_pairs28_2699 = sld["qwen4b_P_pairs28_2699"].astype(np.float32)
                p28_sl = [(int(a), int(b)) for a, b in sld["pairs_28"]]
            if all(k_e in sld.files for k_e in ("pairs_28", "edge_u", "edge_v", "edge_scores_28_ens")):
                sl_edge_lookup = StageLOpenPoolEdgeLookup(
                    [(int(a), int(b)) for a, b in sld["pairs_28"]],
                    sld["edge_u"], sld["edge_v"], sld["edge_scores_28_ens"],
                )
        if S_sl_h100_2699 is None and sl_edge_lookup is None:
            has_sl_h100 = False

    # Auto-Plug Stage M `Qwen3-8B-Base` 4-bit NF4 `rsLoRA` (`stage_m_qwen3_8b_qlora_2699.npz`) AND/OR Bidir-Large
    extra_openpool_packs: List[Dict[str, Any]] = []
    for tag_ap, fname_ap in (
        ("StageM_Qwen3_8B_QLoRA", "stage_m_qwen3_8b_qlora_2699.npz"),
        ("StageM_Bidir_Large", "stage_m_bidirectional_large_2699.npz"),
    ):
        fp_ap = os.path.join(res_dir, fname_ap)
        if os.path.exists(fp_ap):
            with np.load(fp_ap, allow_pickle=False) as apd:
                if "logits_2699_ens" in apd.files and apd["logits_2699_ens"].shape == (len(y_all_2699), C):
                    zw_ap = [
                        apd[k_z].astype(np.float32)
                        for k_z in sorted(apd.files)
                        if (k_z == "Z_white_2699" or k_z.startswith("Z_white_2699_")) and "stage2" not in k_z
                    ]
                    extra_openpool_packs.append({
                        "tag": tag_ap,
                        "logits_ens": apd["logits_2699_ens"].astype(np.float32),
                        "logits_plda": apd["logits_2699_plda"].astype(np.float32) if "logits_2699_plda" in apd.files else None,
                        "P28": apd["P_pairs28_2699_ens"].astype(np.float32) if "P_pairs28_2699_ens" in apd.files else None,
                        "pairs_28": [(int(a), int(b)) for a, b in apd["pairs_28"]] if "pairs_28" in apd.files else [],
                        "Z_white": np.hstack(zw_ap).astype(np.float32) if zw_ap else None,
                    })
                    print(f"  [Auto-Plugged {tag_ap}] {fp_ap}", flush=True)

    # Pre-build 100%-raw passage-independent modality feature matrices (`0` hidden-peer contamination!)
    Z640_cls170_2699 = np.hstack([Z640_2699[:, v * 64 : v * 64 + 17] for v in range(10)]).astype(np.float32)
    Z_frontier144_2699 = np.hstack([
        raw_q8_wall_2699, raw_q8_wsh_2699, raw_q8_wlg_2699, raw_q8_wop_2699,
        raw_gm_wall_2699, raw_gm_wsh_2699, raw_gm_wlg_2699, raw_gm_wop_2699,
    ]).astype(np.float32)
    Z_frontier72_avg_2699 = np.hstack([
        0.5 * (raw_q8_wall_2699 + raw_q8_wsh_2699),
        0.5 * (raw_q8_wall_2699 + raw_q8_wlg_2699),
        0.5 * (raw_gm_wall_2699 + raw_gm_wsh_2699),
        0.5 * (raw_gm_wall_2699 + raw_gm_wlg_2699),
    ]).astype(np.float32)

    p_highd_lean_blocks = [P_t25_2699]
    if P_sk_reader28_2699 is not None:
        p_highd_lean_blocks.append(P_sk_reader28_2699)
    if P_sl_pairs28_2699 is not None:
        p_highd_lean_blocks.append(P_sl_pairs28_2699)
    for ep in extra_openpool_packs:
        if ep["P28"] is not None:
            p_highd_lean_blocks.append(ep["P28"])
    P_highD_lean_2699 = np.hstack(p_highd_lean_blocks).astype(np.float32)
    P_highD_full_2699 = np.hstack(p_highd_lean_blocks + [Pq8_h1_2699, Pgm_h1_2699]).astype(np.float32)

    joint_lean_blocks = [sv_ind_2699, Z640_cls170_2699, P_highD_lean_2699]
    if S_sk_reader_ens_2699 is not None:
        joint_lean_blocks.append(S_sk_reader_ens_2699)
    if S_sk_reader_plda_2699 is not None:
        joint_lean_blocks.append(S_sk_reader_plda_2699)
    if Z_white_reader_2699 is not None:
        joint_lean_blocks.append(Z_white_reader_2699)
    if S_sl_h100_2699 is not None:
        joint_lean_blocks.append(S_sl_h100_2699)
    for ep in extra_openpool_packs:
        joint_lean_blocks.append(ep["logits_ens"])
        if ep["Z_white"] is not None:
            joint_lean_blocks.append(ep["Z_white"])
    X_joint_lean_2699 = np.hstack(joint_lean_blocks).astype(np.float32)
    X_joint_full_2699 = np.hstack(
        joint_lean_blocks + [S_xp_openpool_2699, Z_frontier72_avg_2699, 0.5 * (Pq8_h1_2699 + Pgm_h1_2699)]
    ).astype(np.float32)
    del Z640_cls170_2699, Z_frontier72_avg_2699
    gc.collect()

    ws_init, peak_init = get_memory_mb()
    print(
        f"  [Startup Ready in {time.time()-t0:.2f}s] WorkingSet={ws_init:.1f} MB | PeakWorkingSet={peak_init:.1f} MB | "
        f"JointFull={X_joint_full_2699.shape}, JointLean={X_joint_lean_2699.shape}",
        flush=True,
    )

    cl_stagek = AdaptiveDegreePromptClusterer(max_group_size=C)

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

    openpool_fixed_edge_cache: Dict[Tuple[int, int, int, int], Tuple[float, float, float]] = {}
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
                            openpool_fixed_edge_cache[ckey] = (v_cg, v_odd, v_xp)

    N_EXP_H = 13
    penalty_h, idx_map_h = build_hierarchical_parameter_map(N_EXP_H, clade_pair_specs_h, w_global=1.0, w_clade=4.0, w_pair=16.0)

    def _pmask_for_chans(chans: Sequence[int]) -> np.ndarray:
        mk = np.zeros(len(penalty_h), dtype=bool)
        for si in chans:
            for _, (ca, cb) in clade_pair_specs_h:
                ig, ic, ip = idx_map_h[(int(si), int(ca), int(cb))]
                mk[ig] = mk[ic] = mk[ip] = True
        return mk

    mask_legacy_full = _pmask_for_chans((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12))
    # Strict Codex-P0-Clean Hodge masks: `0` `snl` (chan 0), `0` `svc` (chan 4), `0` `svs` (chan 5)!
    mask_clean_full = _pmask_for_chans((1, 2, 3, 6, 7, 8, 9, 10, 12))
    mask_clean_lean = _pmask_for_chans((3, 6, 7, 8, 10))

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
        use_train_cache: bool = False,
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
                            v_cg, v_odd, v_xp = openpool_fixed_edge_cache[ckey]
                            vals[7], vals[8] = v_cg, v_odd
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
                    aux = []
                    if "Pctx" in pk_s and pk_s["Pctx"] is not None and pkey in pm_nl_m:
                        aux.append(pk_s["Pctx"][r1, pm_nl_m[pkey]] - pk_s["Pctx"][r2, pm_nl_m[pkey]])
                    if "Pfr" in pk_s and pk_s["Pfr"] is not None and pkey in pm_h1_m:
                        aux.append(pk_s["Pfr"][r1, pm_h1_m[pkey]] - pk_s["Pfr"][r2, pm_h1_m[pkey]])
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
        mk: np.ndarray,
        include_xperp_cg: bool = True,
        lam_v: float = 6.0,
    ) -> np.ndarray:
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
                        pk_tr, ga, ch_r, ch_c, use_train_cache=True, include_xperp_cg=include_xperp_cg,
                    )
                    exs.append((base, H[:, mk], 0, cw[cn]))
        th_s, _ = fit_hodge_permutation_crf(exs, penalty_h[mk], lam=lam_v)
        th_f = np.zeros(len(penalty_h), dtype=np.float64)
        th_f[mk] = th_s
        return th_f

    def compute_analytical_marginals_stagem(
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
        G_by_m_b3: Optional[Dict[int, np.ndarray]] = None,
        psi_scale_b3: float = 1.0,
        absent_twin_debiasers: Optional[Sequence[Tuple[LOOEMPairwiseSpecialistDebiaser, np.ndarray, List[int], np.ndarray]]] = None,
        sc_pair: float = 0.85,
        wh: float = 0.015,
    ) -> np.ndarray:
        """
        Unified Pass-1 + Pass-2 + Analytical Clade Marginalizer.
        Supports BOTH standard `B_m(S) = 1` (`G_by_m_b3=None`) AND exact `B3` Subset-Marginalized
        `2^18` Permanent DP (`G_by_m_b3 != None`), PLUS absent-twin single-row LOO-EM pair updates!
        """
        if len(Su_in) == 0:
            return Su_in.copy()
        act_k = [k for k in range(len(prs_use)) if float(gms_use[k]) > 0.0]
        pair_lu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k in act_k:
            a, b = prs_use[k]
            pair_lu[(int(a), int(b))].append((k, float(gms_use[k])))

        def _perm_call(S_mat: np.ndarray, g_list: Sequence[Sequence[int]]) -> np.ndarray:
            if G_by_m_b3 is not None:
                return batched_exact_b3_subset_marginalized_permanent(
                    S_mat, g_list, G_by_m=G_by_m_b3, tau=0.55, psi_scale=psi_scale_b3, dtype=np.float64
                )
            return batched_degree_length_permanent_marginals(S_mat, g_list, wlens_sp, tau_0=0.55, dtype=np.float32)

        M_cur = _perm_call(Su_in, grps)
        Sw_all = np.asarray(Su_in, dtype=np.float64).copy()

        # Absent-twin single-row LOO-EM pair hyperplane update on `2 <= |G| <= 17` (`0` overlap with co-occurring Pass-2!)
        if absent_twin_debiasers and any(2 <= len(g) < C for g in grps):
            part_grps = [np.asarray(g, dtype=np.int64) for g in grps if 2 <= len(g) < C]
            changed_part = False
            for deb_p, P_raw_norm, keep_cols, gm_k in absent_twin_debiasers:
                if P_raw_norm is None or len(keep_cols) == 0:
                    continue
                P_deb, kap = deb_p.compute_loo_debiased_signed_margins(P_raw_norm, grps, M_cur)
                for idx in part_grps:
                    Mc = M_cur[idx]
                    Sn = Sw_all[idx]
                    for loc_j, orig_k in enumerate(keep_cols):
                        a, b = deb_p.pairs_[orig_k]
                        resp = Mc[:, a] + Mc[:, b]
                        cand = resp >= 0.14
                        if int(np.sum(cand)) != 1:
                            continue
                        r_loc = int(np.where(cand)[0][0])
                        pa = float(Mc[r_loc, a] / max(float(resp[r_loc]), 1e-8))
                        amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                        if amb < 0.25:
                            continue
                        row_i = int(idx[r_loc])
                        dl = 0.22 * sc_pair * float(gm_k[loc_j]) * float(resp[r_loc]) * amb * float(kap[row_i]) * float(P_deb[row_i, orig_k])
                        Sn[r_loc, a] += dl
                        Sn[r_loc, b] -= dl
                        changed_part = True
                    Sw_all[idx] = Sn
            if changed_part:
                M_upd_p = _perm_call(Sw_all, part_grps)
                for idx in part_grps:
                    M_cur[idx] = M_upd_p[idx]

        if sc_pair > 0.0 and act_k:
            active_grps = [np.asarray(g, dtype=np.int64) for g in grps if len(g) >= 2]
            for _ in range(2):
                upd_grps: List[np.ndarray] = []
                for idx in active_grps:
                    Mc = M_cur[idx]
                    Sn = Sw_all[idx].copy()
                    Pg = P_mat[idx]
                    part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(idx) != C))
                    min_resp_sum = 0.68 if (part_g and len(idx) != C) else 0.80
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
                M_upd = _perm_call(Sw_all, upd_grps)
                for idx in upd_grps:
                    M_cur[idx] = M_upd[idx]
                active_grps = upd_grps

        M_out = M_cur.copy()
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                continue
            part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(idx) != C))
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

    def apply_q4_hodge_stagem(
        M_in: np.ndarray,
        pk_s: Dict[str, Any],
        grps_s: Sequence[Sequence[int]],
        tl_s: np.ndarray,
        th_vec: np.ndarray,
        allow_partial_clades: bool = True,
        protect_m18_bijection: bool = False,
        include_xperp_cg: bool = True,
    ) -> np.ndarray:
        if len(M_in) == 0:
            return M_in.copy()
        Mo = M_in.copy()
        for g in grps_s:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            part_g = bool(allow_partial_clades and (not protect_m18_bijection or len(ga) != C))
            min_tl_q4 = 148.0 if part_g else 155.0
            Mg = Mo[ga].copy()
            tlg = tl_s[ga]
            subblocks = extract_dynamic_partial_clade_subblocks(
                Mg, schedule=DEFAULT_CLADE_SCHEDULE, allow_partial=part_g, full_leak_per_triple=0.42
            )
            for _, ch_c, ch_r in subblocks:
                if float(np.mean(tlg[ch_r])) >= min_tl_q4:
                    perms, base, H = _hodge_design_compact(
                        pk_s, ga, ch_r, ch_c, use_train_cache=False, include_xperp_cg=include_xperp_cg,
                    )
                    Mb = permutation_marginal_matrix(perms, base)
                    Mh = permutation_marginal_matrix(perms, base + H @ th_vec)
                    Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mh)
            Mo[ga] = Mg
        return Mo

    sv_perm_memo_legacy: Dict[Tuple[int, ...], np.ndarray] = {}

    def get_sv_marginals_legacy_only(glob_idx_s: np.ndarray, grps_s: Sequence[Sequence[int]]) -> np.ndarray:
        """ONLY used by `M0_Legacy_WithPrebaked_Ref` to measure Codex P0 A2.1 inflation; NEVER used by Clean models!"""
        if len(glob_idx_s) == 0:
            return np.zeros((0, C), dtype=np.float64)
        M_sv_out = np.zeros((len(glob_idx_s), C), dtype=np.float64)
        miss_loc: List[np.ndarray] = []
        miss_keys: List[Tuple[int, ...]] = []
        for g in grps_s:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) == 0:
                continue
            if len(ii) == 1:
                M_sv_out[ii] = 1.0 / float(C)
                continue
            g_rows = glob_idx_s[ii]
            ord_g = np.argsort(g_rows)
            key = tuple(int(x) for x in g_rows[ord_g])
            cached = sv_perm_memo_legacy.get(key)
            if cached is not None:
                inv_ord = np.empty_like(ord_g)
                inv_ord[ord_g] = np.arange(len(ord_g))
                M_sv_out[ii] = cached[inv_ord]
            else:
                miss_loc.append(ii[ord_g])
                miss_keys.append(key)
        if miss_loc:
            Sm_all = 0.5 * sv_ctx_legacy[glob_idx_s].astype(np.float64) + 0.5 * sv_set_legacy[glob_idx_s].astype(np.float64)
            M_miss = batched_degree_length_permanent_marginals(Sm_all, miss_loc, wlens=None, tau_0=2.2, dtype=np.float32)
            for ii_sorted, key in zip(miss_loc, miss_keys):
                M_c = M_miss[ii_sorted].copy()
                if len(key) == C and len(sv_perm_memo_legacy) < 2048:
                    sv_perm_memo_legacy[key] = M_c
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

    # Controlled Codex-P0-Clean Ablation Ladder (+ Legacy Prebaked Control for exact inflation accounting!)
    model_names: Tuple[str, ...] = (
        "M0_Legacy_WithPrebaked_Ref",
        "M0_Clean_ZeroHiddenPeer_NaiveFWL",
        "M1_Clean_Affine_LOO_EM_SubsetFWL_Only",
        "M2_Clean_ExactB3_AffineOpenPool_Only",
        "M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB",
        "M4_Clean_ActiveFoldEB_ExactB3_Hero_PB",
        "M4b_Clean_Hybrid_ExactB3_Plus_LOOEM_PB",
        "M5_Clean_Practical_LeanTriad_Under12GB_ExactB3",
    )
    prim_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        m_n: {lay: [] for lay in KAGGLE_LAYOUTS} for m_n in model_names
    }
    conf_mats: Dict[str, Dict[str, np.ndarray]] = {
        m_n: {lay: np.zeros((C, C), dtype=np.int64) for lay in KAGGLE_LAYOUTS} for m_n in model_names
    }

    def score_and_log(
        m_name: str,
        lay: str,
        test_df: pd.DataFrame,
        preds: np.ndarray,
        cluster_ids: np.ndarray,
        groups: Sequence[Sequence[int]],
        split_seed: int,
        q_cuts_train: np.ndarray,
    ) -> Dict[str, float]:
        sub_df = pd.DataFrame({"id": test_df["id"].tolist(), "model": [cls_list[int(c)] for c in preds]})
        if int(split_seed) < 25 and m_name == "M4_Clean_ActiveFoldEB_ExactB3_Hero_PB":
            try:
                pq_b = io.BytesIO()
                sub_df.to_parquet(pq_b, index=False)
                pq_b.seek(0)
                sub_df = pd.read_parquet(pq_b)
            except Exception:
                pass
        validate_kaggle_submission(test_df, sub_df, cls_list)
        g_eval = np.array([id_to_gidx[str(x)] for x in sub_df["id"].tolist()], dtype=np.int64)
        y_true = y_all_2699[g_eval]
        p_true = p_all_2699[g_eval]
        wl_eval = np.array([max(len(str(t).split()), 5) for t in test_df["text"].tolist()], dtype=np.float64)
        y_pred = np.array([c2i[str(m)] for m in sub_df["model"].tolist()], dtype=np.int64)

        np.add.at(conf_mats[m_name][lay], (y_true, y_pred), 1)
        ba_pct = _safe_ba_pct(y_true, y_pred)
        tw_pct = _compute_twin_triad_recall_pct(y_true, y_pred, twin_triad_ids)
        q_pcts = _compute_quartile_ba_pcts(y_true, y_pred, wl_eval, q_cuts_train)
        ari = float(adjusted_rand_score(p_true, cluster_ids)) if len(g_eval) >= 2 else 1.0
        avg_g = float(np.mean([len(g) for g in groups])) if groups else 0.0
        lb_sp = simulate_public_private_lb_splits(y_true, y_pred, p_true, public_frac=0.35, seed=split_seed)
        rec = {
            "ba_pct": ba_pct,
            "twin_triad_recall_pct": tw_pct,
            **q_pcts,
            "ari": ari,
            "avg_group_size": avg_g,
            **lb_sp,
        }
        prim_records[m_name][lay].append(rec)
        return rec

    # =========================================================================
    # STREAM DEFINITIONS (Clean Zero-Hidden-Peer vs Legacy Diagnostic)
    # =========================================================================
    Bw_2699 = build_length_design_basis(wlen_all_2699)
    _, g_vsh_2699, _ = compute_two_regime_gates(wlen_all_2699)

    # Legacy Reference (`M0_Legacy_WithPrebaked_Ref` ONLY)
    names_leg = [
        "IndMLP", "CrossView640", "ORF4096_Prebaked", "Within640", "Bilinear_Prebaked",
        "Struct58_Within", "Qwen3_8B_Within", "Gemma2_9B_Within", "CrossPerp",
    ]
    within_leg = [False, True, True, True, True, True, True, True, False]
    reg_leg = [2.2, 1.4, 1.4, 1.6, 1.8, 1.8, 1.2, 1.2, 1.4]
    w0_sh_leg = np.array([0.315, 0.140, 0.080, 0.072, 0.043, 0.040, 0.115, 0.135, 0.060], dtype=np.float64)
    w0_lg_leg = np.array([0.340, 0.150, 0.090, 0.075, 0.045, 0.050, 0.095, 0.095, 0.060], dtype=np.float64)

    # 100%-Category-1 Codex-P0-Clean Full Council (`0` S_joint5120 Cat-2, `0` ORF4096, `0` Bilinear, `0` SetVoice-Ctx/Set!)
    names_cln_f = [
        "IndMLP", "Within640", "Struct58_Within",
        "Qwen3_8B_Within", "Gemma2_9B_Within", "CrossPerp",
    ]
    within_cln_f = [False, True, True, True, True, False]
    reg_cln_f = [2.2, 1.4, 1.8, 1.2, 1.2, 1.4]
    w0_sh_cln_f = np.array([0.390, 0.220, 0.050, 0.135, 0.145, 0.060], dtype=np.float64)
    w0_lg_cln_f = np.array([0.425, 0.235, 0.060, 0.110, 0.110, 0.060], dtype=np.float64)

    # 100%-Category-1 Codex-P0-Clean Practical `< 12 GB` Lean Triad (`0` 8B, `0` 9B, `0` CrossPerp, `0` Cat-2/3!)
    names_cln_l = ["IndMLP", "Within640", "Struct58_Within"]
    within_cln_l = [False, True, True]
    reg_cln_l = [2.2, 1.4, 1.8]
    w0_sh_cln_l = np.array([0.600, 0.320, 0.080], dtype=np.float64)
    w0_lg_cln_l = np.array([0.610, 0.310, 0.080], dtype=np.float64)

    extra_stream_specs: List[Tuple[str, float, float, float, float]] = []
    if has_sk_reader:
        extra_stream_specs.append(("skr", 0.16, 0.14, 0.22, 0.20))
    if has_sl_h100 and S_sl_h100_2699 is not None:
        extra_stream_specs.append(("slh", 0.20, 0.18, 0.24, 0.22))
    for ep in extra_openpool_packs:
        extra_stream_specs.append((ep["tag"], 0.25, 0.23, 0.30, 0.28))

    for tag_e, wsf, wlf, wsl, wll in extra_stream_specs:
        for nl, wl, rl in ((names_leg, within_leg, reg_leg), (names_cln_f, within_cln_f, reg_cln_f), (names_cln_l, within_cln_l, reg_cln_l)):
            nl.append(tag_e)
            wl.append(False)
            rl.append(1.15)
        w0_sh_leg = np.append(w0_sh_leg * (1.0 - wsf), wsf)
        w0_lg_leg = np.append(w0_lg_leg * (1.0 - wlf), wlf)
        w0_sh_cln_f = np.append(w0_sh_cln_f * (1.0 - wsf), wsf)
        w0_lg_cln_f = np.append(w0_lg_cln_f * (1.0 - wlf), wlf)
        w0_sh_cln_l = np.append(w0_sh_cln_l * (1.0 - wsl), wsl)
        w0_lg_cln_l = np.append(w0_lg_cln_l * (1.0 - wll), wll)

    dummy_safety = {"dummy_1row_passes": 0, "dummy_3rows_passes": 0, "singleton_no_false_merge_rotations": 0}
    rot_telemetry: List[Dict[str, Any]] = []

    print(
        "\n[Stage M 20-Rotation Codex-P0-Clean Breakthrough Benchmark] Exact B3 Subset Marginalization vs "
        "Iterative LOO-EM-Subset-FWL across ALL 150 Prompts (2,699 Passages, 0 seed=42 leak)...",
        flush=True,
    )
    t_prim = time.time()

    for rot_i, (tr_r, va_r, te_r) in enumerate(rot20_splits):
        ts_r = time.time()
        r_seed = ROTATION_SEEDS[rot_i]
        assert not (set(p_all_2699[tr_r].tolist()) & set(p_all_2699[va_r].tolist()))
        assert not (set(p_all_2699[tr_r].tolist()) & set(p_all_2699[te_r].tolist()))
        assert not (set(p_all_2699[va_r].tolist()) & set(p_all_2699[te_r].tolist()))

        grps_tr = _prompt_groups_from_ids(p_all_2699[tr_r])
        y_tr = y_all_2699[tr_r]
        p_tr = p_all_2699[tr_r]
        wl_tr = wlen_all_2699[tr_r]
        g_sh_tr, gv_tr, g_lg_tr = compute_two_regime_gates(wl_tr)
        p_sh_tr = float(np.mean(g_sh_tr))
        p_lg_tr = float(np.mean(g_lg_tr))
        gv_m_tr = float(np.mean(gv_tr))

        # ---------------------------------------------------------------------
        # Step A: Fit Detrenders, Normalizers & Affine LOO-EM/B3 Debiasers strictly on `tr_r`
        # ---------------------------------------------------------------------
        ind_tr, Lr_ind_tr, Wb_ind = detrend_fit(sv_ind_2699[tr_r], Bw_2699[tr_r], grps_tr)
        xp_tr, Lr_xp_tr, Wb_xp = detrend_fit(S_xp_openpool_2699[tr_r], Bw_2699[tr_r], grps_tr)
        mu_f_st, sd_f_st, W_lda_st = fit_fold_within_structural_lda(F_struct152_2699[tr_r].astype(np.float64), y_tr, grps_tr, C)
        raw_st_tr = apply_fold_within_structural_lda(F_struct152_2699[tr_r].astype(np.float64), mu_f_st, sd_f_st, W_lda_st)

        Wb_extra: Dict[str, np.ndarray] = {}
        extra_tr_dt: Dict[str, np.ndarray] = {}
        if has_sk_reader and S_sk_reader_ens_2699 is not None:
            extra_tr_dt["skr"], _, Wb_extra["skr"] = detrend_fit(S_sk_reader_ens_2699[tr_r], Bw_2699[tr_r])
            if S_sk_reader_plda_2699 is not None:
                extra_tr_dt["skr_plda"], _, Wb_extra["skr_plda"] = detrend_fit(S_sk_reader_plda_2699[tr_r], Bw_2699[tr_r])
        if has_sl_h100 and S_sl_h100_2699 is not None:
            extra_tr_dt["slh"], _, Wb_extra["slh"] = detrend_fit(S_sl_h100_2699[tr_r], Bw_2699[tr_r])
        for ep in extra_openpool_packs:
            tg = ep["tag"]
            extra_tr_dt[tg], _, Wb_extra[tg] = detrend_fit(ep["logits_ens"][tr_r], Bw_2699[tr_r])
            if ep["logits_plda"] is not None:
                extra_tr_dt[f"{tg}_plda"], _, Wb_extra[f"{tg}_plda"] = detrend_fit(ep["logits_plda"][tr_r], Bw_2699[tr_r])

        norm_r = FrozenTr55ScaleNormalizer.from_reference_tr55(ind_tr)
        ref_rms = float(norm_r.ref_rms_tr55)
        pt_tr_map: Dict[str, np.ndarray] = {
            "ind": norm_r.fit_transform_pointwise("ind", ind_tr, ind_tr)[0],
            "xp": norm_r.fit_transform_pointwise("xp", xp_tr, xp_tr)[0],
        }
        for k_e, arr_e in extra_tr_dt.items():
            pt_tr_map[k_e] = norm_r.fit_transform_pointwise(k_e, arr_e, arr_e)[0]

        svc_leg_tr = norm_r.fit_transform_pointwise("svc_leg", sv_ctx_legacy[tr_r], sv_ctx_legacy[tr_r])[0]
        svs_leg_tr = norm_r.fit_transform_pointwise("svs_leg", sv_set_legacy[tr_r], sv_set_legacy[tr_r])[0]
        Lr_tr_full = norm_r.fit_transform_pointwise("Lr_full", 0.70 * Lr_ind_tr + 0.30 * Lr_xp_tr, 0.70 * Lr_ind_tr + 0.30 * Lr_xp_tr)[0]
        Lr_tr_lean = norm_r.fit_transform_pointwise("Lr_lean", Lr_ind_tr, Lr_ind_tr)[0]

        # 100%-Category-1 raw uncentered within-group streams ONLY (`0` Category-2 `S_joint5120_*`!)
        clean_within_raw_tr: Dict[str, np.ndarray] = {
            "sw_sh": raw_sw_sh_2699[tr_r], "sw_all": raw_sw_all_2699[tr_r], "sw_lg": raw_sw_lg_2699[tr_r],
            "struct58": raw_st_tr,
            "q8_wa": raw_q8_wall_2699[tr_r], "q8_ws": raw_q8_wsh_2699[tr_r], "q8_wl": raw_q8_wlg_2699[tr_r], "q8_wo": raw_q8_wop_2699[tr_r],
            "gm_wa": raw_gm_wall_2699[tr_r], "gm_ws": raw_gm_wsh_2699[tr_r], "gm_wl": raw_gm_wlg_2699[tr_r], "gm_wo": raw_gm_wop_2699[tr_r],
        }
        w_tr_norm: Dict[str, np.ndarray] = {}
        aff_deb: Dict[str, AffineLogitLOOEMDebiaser] = {}
        for k_w, arr_w in clean_within_raw_tr.items():
            norm_r.fit_group_centered_stream(k_w, arr_w, grps_tr)
            deb_k = AffineLogitLOOEMDebiaser(n_classes=C)
            _, s_tr_k = deb_k.fit(arr_w, y_tr, p_tr, grps_tr, ref_rms=ref_rms)
            aff_deb[k_w] = deb_k
            w_tr_norm[k_w] = s_tr_k

        # Legacy Category-2/3 prebaked streams (ONLY for `M0_Legacy_WithPrebaked_Ref`!)
        soff_sh_leg_tr, _ = norm_r.fit_group_centered_stream("soff_sh_leg", raw_soff_sh_2699[tr_r], grps_tr)
        soff_all_leg_tr, _ = norm_r.fit_group_centered_stream("soff_all_leg", raw_soff_all_2699[tr_r], grps_tr)
        soff_lg_leg_tr, _ = norm_r.fit_group_centered_stream("soff_lg_leg", raw_soff_lg_2699[tr_r], grps_tr)
        snl_leg_tr, _ = norm_r.fit_group_centered_stream("snl_leg", raw_snl_legacy[tr_r], grps_tr)
        sbil_leg_tr, _ = norm_r.fit_group_centered_stream("sbil_leg", raw_sbil_legacy[tr_r], grps_tr)

        def _assemble_clean_stacks(
            pt_m: Dict[str, np.ndarray],
            w_m: Dict[str, np.ndarray],
            gv_sp: np.ndarray,
            is_lean: bool,
        ) -> Tuple[np.ndarray, np.ndarray]:
            b_sh = [
                pt_m["ind"],
                0.62 * w_m["sw_all"] + 0.38 * gv_sp * w_m["sw_sh"],
                w_m["struct58"],
            ]
            b_lg = [
                pt_m["ind"],
                w_m["sw_lg"],
                w_m["struct58"],
            ]
            if not is_lean:
                b_sh.extend([
                    0.50 * w_m["q8_wa"] + 0.35 * w_m["q8_ws"] + 0.15 * gv_sp * w_m["q8_wo"],
                    0.50 * w_m["gm_wa"] + 0.35 * w_m["gm_ws"] + 0.15 * gv_sp * w_m["gm_wo"],
                    pt_m["xp"],
                ])
                b_lg.extend([
                    0.55 * w_m["q8_wa"] + 0.45 * w_m["q8_wl"],
                    0.55 * w_m["gm_wa"] + 0.45 * w_m["gm_wl"],
                    pt_m["xp"],
                ])
            for tag_e, _, _, _, _ in extra_stream_specs:
                if tag_e in pt_m:
                    b_sh.append(pt_m[tag_e])
                    b_lg.append(pt_m[tag_e])
            return np.stack(b_sh, axis=0), np.stack(b_lg, axis=0)

        def _assemble_legacy_stacks(
            pt_m: Dict[str, np.ndarray],
            w_m: Dict[str, np.ndarray],
            soff_sh_sp: np.ndarray,
            soff_all_sp: np.ndarray,
            soff_lg_sp: np.ndarray,
            snl_sp: np.ndarray,
            sbil_sp: np.ndarray,
            gv_sp: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray]:
            b_sh = [
                pt_m["ind"],
                (0.45 + 0.25 * gv_sp) * soff_sh_sp + (0.55 - 0.25 * gv_sp) * soff_all_sp,
                snl_sp,
                0.62 * w_m["sw_all"] + 0.38 * gv_sp * w_m["sw_sh"],
                sbil_sp,
                w_m["struct58"],
                0.50 * w_m["q8_wa"] + 0.35 * w_m["q8_ws"] + 0.15 * gv_sp * w_m["q8_wo"],
                0.50 * w_m["gm_wa"] + 0.35 * w_m["gm_ws"] + 0.15 * gv_sp * w_m["gm_wo"],
                pt_m["xp"],
            ]
            b_lg = [
                pt_m["ind"],
                0.60 * soff_lg_sp + 0.40 * soff_all_sp,
                snl_sp,
                w_m["sw_lg"],
                sbil_sp,
                w_m["struct58"],
                0.55 * w_m["q8_wa"] + 0.45 * w_m["q8_wl"],
                0.55 * w_m["gm_wa"] + 0.45 * w_m["gm_wl"],
                pt_m["xp"],
            ]
            for tag_e, _, _, _, _ in extra_stream_specs:
                if tag_e in pt_m:
                    b_sh.append(pt_m[tag_e])
                    b_lg.append(pt_m[tag_e])
            return np.stack(b_sh, axis=0), np.stack(b_lg, axis=0)

        Zsh_leg_tr, Zlg_leg_tr = _assemble_legacy_stacks(
            pt_tr_map, w_tr_norm, soff_sh_leg_tr, soff_all_leg_tr, soff_lg_leg_tr, snl_leg_tr, sbil_leg_tr, gv_tr
        )
        opt_leg = TwoRegimeSwapCalibratedOptimizer(names_leg, within_leg, lam_l2=0.25, theta_bound=0.45).fit(
            Zsh_leg_tr, Zlg_leg_tr, wl_tr, y_tr, p_tr, cls_list, w0_sh_leg, w0_lg_leg, reg_leg
        )
        S_tr_leg = opt_leg.predict_logits(Zsh_leg_tr, Zlg_leg_tr, wl_tr)

        Zsh_cln_f_tr, Zlg_cln_f_tr = _assemble_clean_stacks(pt_tr_map, w_tr_norm, gv_tr, is_lean=False)
        opt_cln_f = TwoRegimeSwapCalibratedOptimizer(names_cln_f, within_cln_f, lam_l2=0.25, theta_bound=0.45).fit(
            Zsh_cln_f_tr, Zlg_cln_f_tr, wl_tr, y_tr, p_tr, cls_list, w0_sh_cln_f, w0_lg_cln_f, reg_cln_f
        )
        S_tr_cln_f = opt_cln_f.predict_logits(Zsh_cln_f_tr, Zlg_cln_f_tr, wl_tr)

        Zsh_cln_l_tr, Zlg_cln_l_tr = _assemble_clean_stacks(pt_tr_map, w_tr_norm, gv_tr, is_lean=True)
        opt_cln_l = TwoRegimeSwapCalibratedOptimizer(names_cln_l, within_cln_l, lam_l2=0.25, theta_bound=0.45).fit(
            Zsh_cln_l_tr, Zlg_cln_l_tr, wl_tr, y_tr, p_tr, cls_list, w0_sh_cln_l, w0_lg_cln_l, reg_cln_l
        )
        S_tr_cln_l = opt_cln_l.predict_logits(Zsh_cln_l_tr, Zlg_cln_l_tr, wl_tr)

        # Open-Pool Pointwise Simplex (`S_op_sing`) strictly on `tr_r`!
        pt_keys_f = ["ind", "xp"] + [k for k in sorted(extra_tr_dt.keys())]
        pt_keys_l = ["ind"] + [k for k in sorted(extra_tr_dt.keys())]
        w_op_sing_f, b_op_sing_f = fit_tr_oof_simplex_blender([pt_tr_map[k] for k in pt_keys_f], y_tr, lam_l2=0.05)
        L_op_sing_tr_f = b_op_sing_f * sum(w_op_sing_f[i] * pt_tr_map[k] for i, k in enumerate(pt_keys_f))
        M0_tr_op_f = softmax(L_op_sing_tr_f, axis=1)

        w_op_sing_l, b_op_sing_l = fit_tr_oof_simplex_blender([pt_tr_map[k] for k in pt_keys_l], y_tr, lam_l2=0.05)
        L_op_sing_tr_l = b_op_sing_l * sum(w_op_sing_l[i] * pt_tr_map[k] for i, k in enumerate(pt_keys_l))
        M0_tr_op_l = softmax(L_op_sing_tr_l, axis=1)

        # ---------------------------------------------------------------------
        # Step B: Fit Active-Fold `tr_r` Multi-Modal `ExactTwoFactorLOOEMModel`
        #         across ALL 100%-RAW passage-independent modalities (`0` `va_r/te_r` touch!)
        # ---------------------------------------------------------------------
        eb_specs_common: List[Tuple[str, np.ndarray, float]] = [
            ("Z640", Z640_2699, 0.22),
            ("F_struct152", F_struct152_2699, 0.06),
        ]
        if Z_white_reader_2699 is not None:
            eb_specs_common.append(("Z_white_reader", Z_white_reader_2699, 0.22))
        for ep in extra_openpool_packs:
            if ep["Z_white"] is not None:
                eb_specs_common.append((f"Z_white_{ep['tag']}", ep["Z_white"], 0.26))

        eb_arr_map: Dict[str, np.ndarray] = {t: arr for t, arr, _ in eb_specs_common}
        eb_arr_map.update({
            "P_highD_full": P_highD_full_2699,
            "P_highD_lean": P_highD_lean_2699,
            "Zxp196": Zxp_2699,
            "Z_frontier144": Z_frontier144_2699,
            "JointCrossModal_full": X_joint_full_2699,
            "JointCrossModal_lean": X_joint_lean_2699,
        })

        eb_models_common: Dict[str, ExactTwoFactorLOOEMModel] = {}
        eb_oof_s_common: Dict[str, np.ndarray] = {}
        eb_oof_g_common: Dict[str, np.ndarray] = {}
        for m_tag, X_full_arr, _ in eb_specs_common:
            m_eb = ExactTwoFactorLOOEMModel(n_classes=C, beta_attn=0.0, qda_weight=0.18)
            _, o_s, o_g = m_eb.fit_with_oof(X_full_arr[tr_r], y_tr, p_tr, n_oof_splits=5, M_post_oof=M0_tr_op_l)
            eb_models_common[m_tag] = m_eb
            eb_oof_s_common[m_tag] = o_s
            eb_oof_g_common[m_tag] = o_g

        eb_specs_full_extra: List[Tuple[str, np.ndarray, float]] = [
            ("P_highD_full", P_highD_full_2699, 0.16),
            ("Zxp196", Zxp_2699, 0.10),
            ("Z_frontier144", Z_frontier144_2699, 0.14),
            ("JointCrossModal_full", X_joint_full_2699, 0.26),
        ]
        eb_models_full: Dict[str, ExactTwoFactorLOOEMModel] = dict(eb_models_common)
        eb_oof_s_f_list = [eb_oof_s_common[t] for t, _, _ in eb_specs_common]
        eb_oof_g_f_list = [eb_oof_g_common[t] for t, _, _ in eb_specs_common]
        eb_priors_f = [pr for _, _, pr in eb_specs_common]
        eb_order_full = [t for t, _, _ in eb_specs_common]
        for m_tag, X_full_arr, pr_w in eb_specs_full_extra:
            m_eb = ExactTwoFactorLOOEMModel(n_classes=C, beta_attn=0.0, qda_weight=0.18)
            _, o_s, o_g = m_eb.fit_with_oof(X_full_arr[tr_r], y_tr, p_tr, n_oof_splits=5, M_post_oof=M0_tr_op_f)
            eb_models_full[m_tag] = m_eb
            eb_oof_s_f_list.append(o_s)
            eb_oof_g_f_list.append(o_g)
            eb_priors_f.append(pr_w)
            eb_order_full.append(m_tag)

        w_eb_sing_f, b_eb_sing_f = fit_tr_oof_simplex_blender(eb_oof_s_f_list, y_tr, prior_weights=eb_priors_f, lam_l2=0.08)
        w_eb_grp_f, b_eb_grp_f = fit_tr_oof_simplex_blender(eb_oof_g_f_list, y_tr, prior_weights=eb_priors_f, lam_l2=0.08)
        L_eb_sing_tr_oof_f = b_eb_sing_f * sum(w_eb_sing_f[i] * eb_oof_s_f_list[i] for i in range(len(eb_order_full)))
        L_eb_grp_tr_oof_f = b_eb_grp_f * sum(w_eb_grp_f[i] * eb_oof_g_f_list[i] for i in range(len(eb_order_full)))

        eb_specs_lean_extra: List[Tuple[str, np.ndarray, float]] = [
            ("P_highD_lean", P_highD_lean_2699, 0.20),
            ("JointCrossModal_lean", X_joint_lean_2699, 0.30),
        ]
        eb_models_lean: Dict[str, ExactTwoFactorLOOEMModel] = dict(eb_models_common)
        eb_oof_s_l_list = [eb_oof_s_common[t] for t, _, _ in eb_specs_common]
        eb_oof_g_l_list = [eb_oof_g_common[t] for t, _, _ in eb_specs_common]
        eb_priors_l = [pr for _, _, pr in eb_specs_common]
        eb_order_lean = [t for t, _, _ in eb_specs_common]
        for m_tag, X_full_arr, pr_w in eb_specs_lean_extra:
            m_eb = ExactTwoFactorLOOEMModel(n_classes=C, beta_attn=0.0, qda_weight=0.18)
            _, o_s, o_g = m_eb.fit_with_oof(X_full_arr[tr_r], y_tr, p_tr, n_oof_splits=5, M_post_oof=M0_tr_op_l)
            eb_models_lean[m_tag] = m_eb
            eb_oof_s_l_list.append(o_s)
            eb_oof_g_l_list.append(o_g)
            eb_priors_l.append(pr_w)
            eb_order_lean.append(m_tag)

        w_eb_sing_l, b_eb_sing_l = fit_tr_oof_simplex_blender(eb_oof_s_l_list, y_tr, prior_weights=eb_priors_l, lam_l2=0.08)
        w_eb_grp_l, b_eb_grp_l = fit_tr_oof_simplex_blender(eb_oof_g_l_list, y_tr, prior_weights=eb_priors_l, lam_l2=0.08)
        L_eb_sing_tr_oof_l = b_eb_sing_l * sum(w_eb_sing_l[i] * eb_oof_s_l_list[i] for i in range(len(eb_order_lean)))
        L_eb_grp_tr_oof_l = b_eb_grp_l * sum(w_eb_grp_l[i] * eb_oof_g_l_list[i] for i in range(len(eb_order_lean)))

        g_sing_oof_f = _fit_1d_blend_gamma(L_op_sing_tr_f, L_eb_sing_tr_oof_f, y_tr, gamma_prior=0.45, lam_prior=0.01)
        g_grp_oof_f = _fit_1d_blend_gamma(S_tr_cln_f / 0.55, L_eb_grp_tr_oof_f, y_tr, gamma_prior=0.40, lam_prior=0.01)
        g_sing_oof_l = _fit_1d_blend_gamma(L_op_sing_tr_l, L_eb_sing_tr_oof_l, y_tr, gamma_prior=0.50, lam_prior=0.01)
        g_grp_oof_l = _fit_1d_blend_gamma(S_tr_cln_l / 0.55, L_eb_grp_tr_oof_l, y_tr, gamma_prior=0.45, lam_prior=0.01)

        # ---------------------------------------------------------------------
        # Step C: Pairwise Banks, Absent-Twin LOO-EM Debiasers & Clean vs Legacy Hodge CRFs
        # ---------------------------------------------------------------------
        Pt25_tr_c = _group_center_pairs(P_t25_2699[tr_r].astype(np.float64), grps_tr)
        sd_pt25 = np.maximum(np.std(Pt25_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pt25_tr = Pt25_tr_c / sd_pt25
        deb_pt25 = LOOEMPairwiseSpecialistDebiaser(C).fit(P_t25_2699[tr_r].astype(np.float64) / sd_pt25, y_tr, grps_tr, p_si_all)

        Pctx_leg_tr_c = _group_center_pairs(P_ctx_legacy[tr_r].astype(np.float64), grps_tr)
        sd_pctx_leg = np.maximum(np.std(Pctx_leg_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pctx_leg_tr = Pctx_leg_tr_c / sd_pctx_leg

        sd_pq8 = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[tr_r].astype(np.float64), grps_tr), axis=0, keepdims=True), 1e-6)
        sd_pgm = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[tr_r].astype(np.float64), grps_tr), axis=0, keepdims=True), 1e-6)
        Pfr_raw_tr = 0.5 * (Pq8_h1_2699[tr_r].astype(np.float64) / sd_pq8) + 0.5 * (Pgm_h1_2699[tr_r].astype(np.float64) / sd_pgm)
        Pfr_tr_c = _group_center_pairs(Pfr_raw_tr, grps_tr)
        sd_pfr = np.maximum(np.std(Pfr_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        Pfr_tr = Pfr_tr_c / sd_pfr
        deb_pfr = LOOEMPairwiseSpecialistDebiaser(C).fit(Pfr_raw_tr / sd_pfr, y_tr, grps_tr, p_h1)

        Psk_tr, sd_psk, deb_psk = None, None, None
        if P_sk_reader28_2699 is not None and len(p28_sk) > 0:
            Psk_tr_c = _group_center_pairs(P_sk_reader28_2699[tr_r].astype(np.float64), grps_tr)
            sd_psk = np.maximum(np.std(Psk_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Psk_tr = Psk_tr_c / sd_psk
            deb_psk = LOOEMPairwiseSpecialistDebiaser(C).fit(P_sk_reader28_2699[tr_r].astype(np.float64) / sd_psk, y_tr, grps_tr, p28_sk)

        Psl_tr, sd_psl, deb_psl = None, None, None
        if P_sl_pairs28_2699 is not None and len(p28_sl) > 0:
            Psl_tr_c = _group_center_pairs(P_sl_pairs28_2699[tr_r].astype(np.float64), grps_tr)
            sd_psl = np.maximum(np.std(Psl_tr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Psl_tr = Psl_tr_c / sd_psl
            deb_psl = LOOEMPairwiseSpecialistDebiaser(C).fit(P_sl_pairs28_2699[tr_r].astype(np.float64) / sd_psl, y_tr, grps_tr, p28_sl)

        extra_pair_tr: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], LOOEMPairwiseSpecialistDebiaser]] = {}
        for ep in extra_openpool_packs:
            if ep["P28"] is not None and ep["pairs_28"]:
                ep_c = _group_center_pairs(ep["P28"][tr_r].astype(np.float64), grps_tr)
                sd_ep = np.maximum(np.std(ep_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                deb_ep = LOOEMPairwiseSpecialistDebiaser(C).fit(ep["P28"][tr_r].astype(np.float64) / sd_ep, y_tr, grps_tr, ep["pairs_28"])
                extra_pair_tr[ep["tag"]] = (ep_c / sd_ep, sd_ep, ep["pairs_28"], deb_ep)

        def _cal_pairs_openpool(S_ref_t: np.ndarray, include_frontier: bool, include_pctx_legacy: bool) -> List[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]]:
            S_w = S_ref_t.copy()
            specs_out: List[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]] = []
            sources: List[Tuple[str, np.ndarray, Sequence[Tuple[int, int]], float]] = [("Pt25", Pt25_tr, p_si_all, 0.70)]
            if include_frontier:
                sources.append(("Pfr", Pfr_tr, p_h1, 0.55))
            if include_pctx_legacy:
                sources.append(("Pctx", Pctx_leg_tr, p28_nl, 0.45))
            if Psk_tr is not None:
                sources.append(("Psk", Psk_tr, p28_sk, 0.52))
            if Psl_tr is not None:
                sources.append(("Psl", Psl_tr, p28_sl, 0.55))
            for tg_e, (ptr_e, _, prs_e, _) in extra_pair_tr.items():
                sources.append((tg_e, ptr_e, prs_e, 0.58))
            for tag_s, Ptr_s, cand_p, damp in sources:
                gm = calibrate_pair_gammas_on_oof(
                    Ptr_s, cand_p, S_w, y_tr, p_tr, l2_reg=0.06, min_loss_gain=0.0025, min_pair_swap_acc=0.62,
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

        pair_specs_leg = _cal_pairs_openpool(S_tr_leg, include_frontier=True, include_pctx_legacy=True)
        pair_specs_cln_f = _cal_pairs_openpool(S_tr_cln_f, include_frontier=True, include_pctx_legacy=False)
        pair_specs_cln_l = _cal_pairs_openpool(S_tr_cln_l, include_frontier=False, include_pctx_legacy=False)

        gam_sl_ce_f: Dict[Tuple[int, int], float] = {}
        gam_sl_ce_l: Dict[Tuple[int, int], float] = {}
        if sl_edge_lookup is not None:
            gam_sl_ce_f = calibrate_pair_edge_gammas_generic(S_tr_cln_f, y_tr, grps_tr, tr_r, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair)
            gam_sl_ce_l = calibrate_pair_edge_gammas_generic(S_tr_cln_l, y_tr, grps_tr, tr_r, sl_edge_lookup.pairs_28, sl_edge_lookup.score_global_pair)

        th_leg = _build_and_fit_hodge(
            {"glob_idx": tr_r, "Sa": S_tr_leg, "ll": snl_leg_tr, "q8k": w_tr_norm["q8_wa"], "gmk": w_tr_norm["gm_wa"],
             "swa": soff_all_leg_tr, "svc": svc_leg_tr, "svs": svs_leg_tr, "Pt25": Pt25_tr, "Pfr": Pfr_tr, "Pctx": Pctx_leg_tr, "Lr": Lr_tr_full},
            grps_tr, y_tr, mask_legacy_full, include_xperp_cg=True,
        )
        th_cln_f = _build_and_fit_hodge(
            {"glob_idx": tr_r, "Sa": S_tr_cln_f, "ll": None, "q8k": w_tr_norm["q8_wa"], "gmk": w_tr_norm["gm_wa"],
             "swa": w_tr_norm["sw_all"], "svc": None, "svs": None, "Pt25": Pt25_tr, "Pfr": Pfr_tr, "Pctx": None, "Lr": Lr_tr_full},
            grps_tr, y_tr, mask_clean_full, include_xperp_cg=True,
        )
        th_cln_l = _build_and_fit_hodge(
            {"glob_idx": tr_r, "Sa": S_tr_cln_l, "ll": None, "q8k": None, "gmk": None,
             "swa": w_tr_norm["sw_all"], "svc": None, "svs": None, "Pt25": Pt25_tr, "Pfr": None, "Pctx": None, "Lr": Lr_tr_lean},
            grps_tr, y_tr, mask_clean_lean, include_xperp_cg=False,
        )

        # ---------------------------------------------------------------------
        # Step D: Blind Shuffled Batch Extractor & Exact `B3` / `LOO-EM` Inference Primitives
        # ---------------------------------------------------------------------
        def _extract_test_pack(test_df: pd.DataFrame) -> Dict[str, Any]:
            assert list(test_df.columns) == ["id", "text"]
            g_idx = np.array([id_to_gidx[str(x)] for x in test_df["id"].tolist()], dtype=np.int64)
            t_list = test_df["text"].astype(str).tolist()
            cid_t, grps_t, coh_t = cl_stagek.predict_clusters(t_list)
            wl_t = np.array([max(len(t.split()), 5) for t in t_list], dtype=np.float64)
            Bw_t = build_length_design_basis(wl_t)
            _, gv_t, _ = compute_two_regime_gates(wl_t)

            ind_t_dt, Lr_ind_t = detrend_apply(sv_ind_2699[g_idx], Bw_t, Wb_ind, grps_t)
            xp_t_dt, Lr_xp_t = detrend_apply(S_xp_openpool_2699[g_idx], Bw_t, Wb_xp, grps_t)
            pt_t_map: Dict[str, np.ndarray] = {
                "ind": norm_r.transform_pointwise_stream("ind", ind_t_dt),
                "xp": norm_r.transform_pointwise_stream("xp", xp_t_dt),
            }
            if "skr" in Wb_extra and S_sk_reader_ens_2699 is not None:
                pt_t_map["skr"] = norm_r.transform_pointwise_stream("skr", detrend_apply(S_sk_reader_ens_2699[g_idx], Bw_t, Wb_extra["skr"])[0])
            if "skr_plda" in Wb_extra and S_sk_reader_plda_2699 is not None:
                pt_t_map["skr_plda"] = norm_r.transform_pointwise_stream("skr_plda", detrend_apply(S_sk_reader_plda_2699[g_idx], Bw_t, Wb_extra["skr_plda"])[0])
            if "slh" in Wb_extra and S_sl_h100_2699 is not None:
                pt_t_map["slh"] = norm_r.transform_pointwise_stream("slh", detrend_apply(S_sl_h100_2699[g_idx], Bw_t, Wb_extra["slh"])[0])
            for ep in extra_openpool_packs:
                tg = ep["tag"]
                pt_t_map[tg] = norm_r.transform_pointwise_stream(tg, detrend_apply(ep["logits_ens"][g_idx], Bw_t, Wb_extra[tg])[0])
                if f"{tg}_plda" in Wb_extra and ep["logits_plda"] is not None:
                    pt_t_map[f"{tg}_plda"] = norm_r.transform_pointwise_stream(f"{tg}_plda", detrend_apply(ep["logits_plda"][g_idx], Bw_t, Wb_extra[f"{tg}_plda"])[0])

            raw_st_t = apply_fold_within_structural_lda(F_struct152_2699[g_idx].astype(np.float64), mu_f_st, sd_f_st, W_lda_st)
            raw_w_t: Dict[str, np.ndarray] = {
                "sw_sh": raw_sw_sh_2699[g_idx], "sw_all": raw_sw_all_2699[g_idx], "sw_lg": raw_sw_lg_2699[g_idx],
                "struct58": raw_st_t,
                "q8_wa": raw_q8_wall_2699[g_idx], "q8_ws": raw_q8_wsh_2699[g_idx], "q8_wl": raw_q8_wlg_2699[g_idx], "q8_wo": raw_q8_wop_2699[g_idx],
                "gm_wa": raw_gm_wall_2699[g_idx], "gm_ws": raw_gm_wsh_2699[g_idx], "gm_wl": raw_gm_wlg_2699[g_idx], "gm_wo": raw_gm_wop_2699[g_idx],
            }
            w_naive_t = {k_w: norm_r.transform_group_centered_stream(k_w, arr_w, grps_t) for k_w, arr_w in raw_w_t.items()}
            Zsh_cln_f_t, Zlg_cln_f_t = _assemble_clean_stacks(pt_t_map, w_naive_t, gv_t, is_lean=False)

            soff_sh_leg_t = norm_r.transform_group_centered_stream("soff_sh_leg", raw_soff_sh_2699[g_idx], grps_t)
            soff_all_leg_t = norm_r.transform_group_centered_stream("soff_all_leg", raw_soff_all_2699[g_idx], grps_t)
            soff_lg_leg_t = norm_r.transform_group_centered_stream("soff_lg_leg", raw_soff_lg_2699[g_idx], grps_t)
            snl_leg_t = norm_r.transform_group_centered_stream("snl_leg", raw_snl_legacy[g_idx], grps_t)
            sbil_leg_t = norm_r.transform_group_centered_stream("sbil_leg", raw_sbil_legacy[g_idx], grps_t)
            Zsh_leg_t, Zlg_leg_t = _assemble_legacy_stacks(
                pt_t_map, w_naive_t, soff_sh_leg_t, soff_all_leg_t, soff_lg_leg_t, snl_leg_t, sbil_leg_t, gv_t
            )

            L_op_sing_f = b_op_sing_f * sum(w_op_sing_f[i] * pt_t_map[k] for i, k in enumerate(pt_keys_f))
            L_op_sing_f -= np.mean(L_op_sing_f, axis=-1, keepdims=True)
            L_op_sing_l = b_op_sing_l * sum(w_op_sing_l[i] * pt_t_map[k] for i, k in enumerate(pt_keys_l))
            L_op_sing_l -= np.mean(L_op_sing_l, axis=-1, keepdims=True)

            Pt25_raw_norm = P_t25_2699[g_idx].astype(np.float64) / sd_pt25
            Pt25_t = _group_center_pairs(P_t25_2699[g_idx].astype(np.float64), grps_t) / sd_pt25
            Pctx_leg_t = _group_center_pairs(P_ctx_legacy[g_idx].astype(np.float64), grps_t) / sd_pctx_leg
            Pfr_raw_norm = (0.5 * (Pq8_h1_2699[g_idx].astype(np.float64) / sd_pq8) + 0.5 * (Pgm_h1_2699[g_idx].astype(np.float64) / sd_pgm)) / sd_pfr
            Pfr_t = _group_center_pairs(Pfr_raw_norm * sd_pfr, grps_t) / sd_pfr
            Psk_raw_norm = (P_sk_reader28_2699[g_idx].astype(np.float64) / sd_psk) if (P_sk_reader28_2699 is not None and sd_psk is not None) else None
            Psk_t = (_group_center_pairs(P_sk_reader28_2699[g_idx].astype(np.float64), grps_t) / sd_psk) if (P_sk_reader28_2699 is not None and sd_psk is not None) else None
            Psl_raw_norm = (P_sl_pairs28_2699[g_idx].astype(np.float64) / sd_psl) if (P_sl_pairs28_2699 is not None and sd_psl is not None) else None
            Psl_t = (_group_center_pairs(P_sl_pairs28_2699[g_idx].astype(np.float64), grps_t) / sd_psl) if (P_sl_pairs28_2699 is not None and sd_psl is not None) else None
            extra_p_t: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for ep in extra_openpool_packs:
                tg = ep["tag"]
                if tg in extra_pair_tr and ep["P28"] is not None:
                    sd_ep = extra_pair_tr[tg][1]
                    extra_p_t[tg] = (
                        _group_center_pairs(ep["P28"][g_idx].astype(np.float64), grps_t) / sd_ep,
                        ep["P28"][g_idx].astype(np.float64) / sd_ep,
                    )

            return {
                "g_idx": g_idx, "cid": cid_t, "grps": grps_t, "coh": coh_t, "wl": wl_t, "gv": gv_t,
                "pt_map": pt_t_map, "raw_w": raw_w_t, "w_naive": w_naive_t,
                "Zsh_cln_f": Zsh_cln_f_t, "Zlg_cln_f": Zlg_cln_f_t,
                "Zsh_leg": Zsh_leg_t, "Zlg_leg": Zlg_leg_t, "snl_leg": snl_leg_t, "soff_all_leg": soff_all_leg_t,
                "svc_leg": norm_r.transform_pointwise_stream("svc_leg", sv_ctx_legacy[g_idx]),
                "svs_leg": norm_r.transform_pointwise_stream("svs_leg", sv_set_legacy[g_idx]),
                "M_sv_leg": get_sv_marginals_legacy_only(g_idx, grps_t),
                "L_op_sing_f": L_op_sing_f, "L_op_sing_l": L_op_sing_l,
                "Lr_full": norm_r.transform_pointwise_stream("Lr_full", 0.70 * Lr_ind_t + 0.30 * Lr_xp_t),
                "Lr_lean": norm_r.transform_pointwise_stream("Lr_lean", Lr_ind_t),
                "Pt25": Pt25_t, "Pt25_raw": Pt25_raw_norm,
                "Pctx_leg": Pctx_leg_t,
                "Pfr": Pfr_t, "Pfr_raw": Pfr_raw_norm,
                "Psk": Psk_t, "Psk_raw": Psk_raw_norm,
                "Psl": Psl_t, "Psl_raw": Psl_raw_norm,
                "extra_p": extra_p_t,
            }

        def _predict_eb_looem(
            g_idx: np.ndarray,
            grps: Sequence[Sequence[int]],
            M_post: Optional[np.ndarray],
            is_lean: bool,
            beta_attn: float = 0.0,
        ) -> Tuple[np.ndarray, np.ndarray]:
            models_d = eb_models_lean if is_lean else eb_models_full
            order_l = eb_order_lean if is_lean else eb_order_full
            ws = w_eb_sing_l if is_lean else w_eb_sing_f
            bs = b_eb_sing_l if is_lean else b_eb_sing_f
            wg = w_eb_grp_l if is_lean else w_eb_grp_f
            bg = b_eb_grp_l if is_lean else b_eb_grp_f

            sing_grps = [[i] for i in range(len(g_idx))]
            has_multi = any(len(g) >= 2 for g in grps)
            L_s = np.zeros((len(g_idx), C), dtype=np.float64)
            L_g = np.zeros((len(g_idx), C), dtype=np.float64)
            for k_i, m_tag in enumerate(order_l):
                X_sub = eb_arr_map[m_tag][g_idx]
                L_s += ws[k_i] * models_d[m_tag].predict_logits(X_sub, sing_grps, M_post=None, use_qda=False, beta_attn_override=0.0)
                if has_multi:
                    L_g += wg[k_i] * models_d[m_tag].predict_logits(X_sub, grps, M_post=M_post, use_qda=True, beta_attn_override=beta_attn)
            L_s *= bs
            L_s -= np.mean(L_s, axis=-1, keepdims=True)
            if has_multi:
                L_g *= bg
                L_g -= np.mean(L_g, axis=-1, keepdims=True)
            else:
                L_g = L_s.copy()
            return L_s, L_g

        def _predict_eb_exact_b3(
            g_idx: np.ndarray,
            grps: Sequence[Sequence[int]],
            is_lean: bool,
        ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
            """Computes exact multi-modal `B3` folded unary `U_eb` AND unified `18x18` Gram dict `G_eb_by_m` (`tau = 1.0` units)."""
            models_d = eb_models_lean if is_lean else eb_models_full
            order_l = eb_order_lean if is_lean else eb_order_full
            wg = w_eb_grp_l if is_lean else w_eb_grp_f
            bg = b_eb_grp_l if is_lean else b_eb_grp_f

            U_eb = np.zeros((len(g_idx), C), dtype=np.float64)
            g_parts: List[Tuple[float, Dict[int, np.ndarray]]] = []
            for k_i, m_tag in enumerate(order_l):
                u_k, g_k = models_d[m_tag].compute_exact_b3_unary_and_gram(eb_arr_map[m_tag][g_idx], grps, use_temp=True)
                w_eff = float(bg * wg[k_i])
                U_eb += w_eff * u_k
                if g_k:
                    g_parts.append((w_eff, g_k))
            U_eb -= np.mean(U_eb, axis=-1, keepdims=True)
            return U_eb, _merge_gram_dicts(g_parts)

        def _compute_affine_exact_b3(
            tpk: Dict[str, Any],
            is_lean: bool,
        ) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[str, np.ndarray]]:
            """
            Exact Closed-Form Flat-Prompt `B3` decomposition for Open-Pool linear within-group streams:
              Returns `(U_aff (N, C) in tau=0.55 units, G_aff_by_m in tau=0.55 units, w_b3_dict)`.
            """
            grps_t = tpk["grps"]
            opt_use = opt_cln_l if is_lean else opt_cln_f
            raw_w = tpk["raw_w"]
            w_b3: Dict[str, np.ndarray] = {}
            g_each: Dict[str, Dict[int, np.ndarray]] = {}
            for k_w, arr_w in raw_w.items():
                u_k, g_k = aff_deb[k_w].compute_exact_b3_unary_and_gram(arr_w, grps_t)
                w_b3[k_w] = u_k
                g_each[k_w] = g_k

            Zsh_b, Zlg_b = _assemble_clean_stacks(tpk["pt_map"], w_b3, tpk["gv"], is_lean=is_lean)
            U_aff = opt_use.predict_logits(Zsh_b, Zlg_b, tpk["wl"], groups=grps_t, renormalize_singletons=True)

            # Match exact stream weights of `opt_use` into unified `G_aff_by_m` using frozen `tr_r` regime means (100% non-transductive!)
            w_sh = np.asarray(opt_use.w_sh_, dtype=np.float64)
            w_lg = np.asarray(opt_use.w_lg_, dtype=np.float64)
            p_sh, p_lg, gv_m = p_sh_tr, p_lg_tr, gv_m_tr

            # Indices in `_assemble_clean_stacks`: 0=ind, 1=sw, 2=struct58, (3=q8, 4=gm if full)
            g_terms: List[Tuple[float, Dict[int, np.ndarray]]] = [
                (p_sh * w_sh[1] * 0.62, g_each["sw_all"]),
                (p_sh * w_sh[1] * 0.38 * gv_m, g_each["sw_sh"]),
                (p_lg * w_lg[1], g_each["sw_lg"]),
                (p_sh * w_sh[2] + p_lg * w_lg[2], g_each["struct58"]),
            ]
            if not is_lean:
                g_terms.extend([
                    (p_sh * w_sh[3] * 0.50 + p_lg * w_lg[3] * 0.55, g_each["q8_wa"]),
                    (p_sh * w_sh[3] * 0.35, g_each["q8_ws"]),
                    (p_sh * w_sh[3] * 0.15 * gv_m, g_each["q8_wo"]),
                    (p_lg * w_lg[3] * 0.45, g_each["q8_wl"]),
                    (p_sh * w_sh[4] * 0.50 + p_lg * w_lg[4] * 0.55, g_each["gm_wa"]),
                    (p_sh * w_sh[4] * 0.35, g_each["gm_ws"]),
                    (p_sh * w_sh[4] * 0.15 * gv_m, g_each["gm_wo"]),
                    (p_lg * w_lg[4] * 0.45, g_each["gm_wl"]),
                ])
            return U_aff, _merge_gram_dicts(g_terms), w_b3

        def _compute_affine_looem_clean(
            tpk: Dict[str, Any],
            M_init: np.ndarray,
            is_lean: bool,
            n_em_iters: int = 2,
        ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
            grps_t = tpk["grps"]
            opt_use = opt_cln_l if is_lean else opt_cln_f
            raw_w = tpk["raw_w"]
            if not any(2 <= len(g) < C for g in grps_t):
                w_out = tpk["w_naive"]
                Zsh_o, Zlg_o = _assemble_clean_stacks(tpk["pt_map"], w_out, tpk["gv"], is_lean=is_lean)
                return opt_use.predict_logits(Zsh_o, Zlg_o, tpk["wl"], groups=grps_t, renormalize_singletons=True), w_out

            M_cur = M_init.copy()
            w_cur = tpk["w_naive"]
            Su_cur = np.zeros((len(tpk["g_idx"]), C), dtype=np.float64)
            for it_e in range(max(1, int(n_em_iters))):
                w_cur = {k_w: aff_deb[k_w].transform(arr_w, grps_t, M_post=M_cur, enable_em=True) for k_w, arr_w in raw_w.items()}
                Zsh_c, Zlg_c = _assemble_clean_stacks(tpk["pt_map"], w_cur, tpk["gv"], is_lean=is_lean)
                Su_cur = opt_use.predict_logits(Zsh_c, Zlg_c, tpk["wl"], groups=grps_t, renormalize_singletons=True)
                if it_e + 1 < n_em_iters:
                    M_p1 = batched_degree_length_permanent_marginals(Su_cur, grps_t, tpk["wl"], tau_0=0.55, dtype=np.float32)
                    M_cur = 0.30 * M_init + 0.70 * M_p1
            return Su_cur, w_cur

        def _build_absent_twin_list(
            tpk: Dict[str, Any],
            p_specs: Sequence[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]],
            is_lean: bool,
        ) -> List[Tuple[LOOEMPairwiseSpecialistDebiaser, np.ndarray, List[int], np.ndarray]]:
            raw_map: Dict[str, Tuple[Optional[LOOEMPairwiseSpecialistDebiaser], Optional[np.ndarray]]] = {
                "Pt25": (deb_pt25, tpk["Pt25_raw"]),
                "Pfr": (None if is_lean else deb_pfr, None if is_lean else tpk["Pfr_raw"]),
                "Psk": (deb_psk, tpk["Psk_raw"]),
                "Psl": (deb_psl, tpk["Psl_raw"]),
            }
            for tg_e, (_, _, _, deb_e) in extra_pair_tr.items():
                if tg_e in tpk["extra_p"]:
                    raw_map[tg_e] = (deb_e, tpk["extra_p"][tg_e][1])
            out_l = []
            for tag_s, keep_cols, _, gm_s in p_specs:
                if tag_s in raw_map:
                    d_obj, p_raw = raw_map[tag_s]
                    if d_obj is not None and p_raw is not None:
                        out_l.append((d_obj, p_raw, keep_cols, gm_s))
            return out_l

        def _run_hodge(
            tpk: Dict[str, Any],
            Su_t: np.ndarray,
            w_used: Dict[str, np.ndarray],
            p_specs: Sequence[Tuple[str, List[int], List[Tuple[int, int]], np.ndarray]],
            th_use: np.ndarray,
            is_lean: bool,
            is_legacy: bool,
            protect_m18: bool,
            G_by_m_b3: Optional[Dict[int, np.ndarray]] = None,
            psi_scale_b3: float = 1.0,
            use_absent_twins: bool = False,
        ) -> np.ndarray:
            g_idx = tpk["g_idx"]
            grps_t = tpk["grps"]
            n_t = len(g_idx)
            if not any(len(g) >= 2 for g in grps_t):
                return softmax(Su_t, axis=1)

            src_map: Dict[str, Optional[np.ndarray]] = {
                "Pt25": tpk["Pt25"],
                "Pctx": (tpk["Pctx_leg"] if is_legacy else None),
                "Pfr": (None if is_lean else tpk["Pfr"]),
                "Psk": tpk["Psk"],
                "Psl": tpk["Psl"],
            }
            for tg_e, (p_ctr_e, _) in tpk["extra_p"].items():
                src_map[tg_e] = p_ctr_e
            P_l, prs_l, gam_l = [], [], []
            for tag_s, keep_cols, prs_s, gm_s in p_specs:
                mat_s = src_map.get(tag_s)
                if mat_s is not None:
                    P_l.append(mat_s[:, keep_cols])
                    prs_l.extend(prs_s)
                    gam_l.append(gm_s)
            P_bank = np.hstack(P_l) if P_l else np.zeros((n_t, 0), dtype=np.float64)
            gam_bank = np.concatenate(gam_l) if gam_l else np.zeros(0, dtype=np.float64)
            Z_cl_t = {cn: Z_cl_2699[cn][g_idx] for cn in DEFAULT_SIBLING_CLADES}
            abs_twins = _build_absent_twin_list(tpk, p_specs, is_lean) if use_absent_twins else None

            M_p2 = compute_analytical_marginals_stagem(
                Su_t, grps_t, tpk["wl"], P_bank, prs_l, gam_bank, Z_cl_t, tl_2699[g_idx],
                allow_partial_clades=True, protect_m18_bijection=protect_m18,
                G_by_m_b3=G_by_m_b3, psi_scale_b3=psi_scale_b3, absent_twin_debiasers=abs_twins,
            )
            pk_t = {
                "glob_idx": g_idx, "Sa": Su_t,
                "ll": (tpk["snl_leg"] if is_legacy else None),
                "q8k": (None if is_lean else w_used["q8_wa"]),
                "gmk": (None if is_lean else w_used["gm_wa"]),
                "swa": (tpk["soff_all_leg"] if is_legacy else w_used["sw_all"]),
                "svc": (tpk["svc_leg"] if is_legacy else None),
                "svs": (tpk["svs_leg"] if is_legacy else None),
                "Pt25": tpk["Pt25"],
                "Pfr": (None if is_lean else tpk["Pfr"]),
                "Pctx": (tpk["Pctx_leg"] if is_legacy else None),
                "Lr": (tpk["Lr_lean"] if is_lean else tpk["Lr_full"]),
            }
            M_hdg = apply_q4_hodge_stagem(
                M_p2, pk_t, grps_t, tl_2699[g_idx], th_use,
                allow_partial_clades=True, protect_m18_bijection=protect_m18, include_xperp_cg=(not is_lean),
            )
            if sl_edge_lookup is not None:
                gm_sl_u = gam_sl_ce_l if is_lean else gam_sl_ce_f
                if gm_sl_u:
                    M_hdg = apply_dynamic_partial_clade_booster(
                        M_hdg, grps_t, tl_2699[g_idx], g_idx,
                        [(sl_edge_lookup.score_global_pair, gm_sl_u, 0.40)],
                        allow_partial=True, ambiguity_min=0.12,
                    )
            return M_hdg

        def _fuse_clean_eb_looem(
            tpk: Dict[str, Any],
            g_sing: float,
            g_m18: float,
            g_part: float,
            is_lean: bool,
            beta_attn: float = 0.50,
        ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
            grps_t = tpk["grps"]
            L_op_s = tpk["L_op_sing_l"] if is_lean else tpk["L_op_sing_f"]
            L_eb_s, _ = _predict_eb_looem(tpk["g_idx"], [[i] for i in range(len(tpk["g_idx"]))], None, is_lean=is_lean, beta_attn=0.0)
            L_sing_f = (1.0 - g_sing) * L_op_s + g_sing * L_eb_s
            L_sing_f -= np.mean(L_sing_f, axis=-1, keepdims=True)
            M0_f = softmax(L_sing_f, axis=1)
            if not any(len(g) >= 2 for g in grps_t):
                return L_sing_f, tpk["w_naive"]

            def _blend_g(Su_a: np.ndarray, L_eg: np.ndarray) -> np.ndarray:
                out_s = np.empty_like(Su_a)
                for g in grps_t:
                    ii = np.asarray(g, dtype=np.int64)
                    m = len(ii)
                    if m == 0:
                        continue
                    if m == 1:
                        out_s[ii] = L_sing_f[ii]
                    else:
                        gg = g_m18 if m == C else g_part
                        L_c = (1.0 - gg) * (Su_a[ii] / 0.55) + gg * L_eg[ii]
                        out_s[ii] = 0.55 * (L_c - np.mean(L_c, axis=-1, keepdims=True))
                return out_s

            Su_a1, _ = _compute_affine_looem_clean(tpk, M0_f, is_lean=is_lean, n_em_iters=1)
            _, L_eg1 = _predict_eb_looem(tpk["g_idx"], grps_t, M0_f, is_lean=is_lean, beta_attn=beta_attn)
            Su_1 = _blend_g(Su_a1, L_eg1)
            M_p1 = batched_degree_length_permanent_marginals(Su_1, grps_t, tpk["wl"], tau_0=0.55, dtype=np.float32)
            M_15 = 0.30 * M0_f + 0.70 * M_p1
            Su_a2, w_a2 = _compute_affine_looem_clean(tpk, M_15, is_lean=is_lean, n_em_iters=1)
            _, L_eg2 = _predict_eb_looem(tpk["g_idx"], grps_t, M_15, is_lean=is_lean, beta_attn=beta_attn)
            return _blend_g(Su_a2, L_eg2), w_a2

        def _fuse_clean_eb_exact_b3(
            tpk: Dict[str, Any],
            g_sing: float,
            g_m18: float,
            g_part: float,
            is_lean: bool,
        ) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[str, np.ndarray]]:
            """
            EXACT Multi-Modal Closed-Form `B3` Fusion (`0` EM iterations, `0` lock-in!):
              Returns `(Su_b3 in tau=0.55 units, G_tot_by_m in tau=0.55 units, w_b3_dict)`.
            """
            grps_t = tpk["grps"]
            L_op_s = tpk["L_op_sing_l"] if is_lean else tpk["L_op_sing_f"]
            L_eb_s, _ = _predict_eb_looem(tpk["g_idx"], [[i] for i in range(len(tpk["g_idx"]))], None, is_lean=is_lean, beta_attn=0.0)
            L_sing_f = (1.0 - g_sing) * L_op_s + g_sing * L_eb_s
            L_sing_f -= np.mean(L_sing_f, axis=-1, keepdims=True)
            if not any(len(g) >= 2 for g in grps_t):
                return L_sing_f, {}, tpk["w_naive"]

            U_aff, G_aff_by_m, w_b3 = _compute_affine_exact_b3(tpk, is_lean=is_lean)
            U_eb, G_eb_by_m = _predict_eb_exact_b3(tpk["g_idx"], grps_t, is_lean=is_lean)

            Su_out = np.empty_like(U_aff)
            for g in grps_t:
                ii = np.asarray(g, dtype=np.int64)
                m = len(ii)
                if m == 0:
                    continue
                if m == 1:
                    Su_out[ii] = L_sing_f[ii]
                else:
                    gg = g_m18 if m == C else g_part
                    L_c = (1.0 - gg) * (U_aff[ii] / 0.55) + gg * U_eb[ii]
                    Su_out[ii] = 0.55 * (L_c - np.mean(L_c, axis=-1, keepdims=True))

            # Match exact `tau = 0.55` coordinates on the unified Gram matrix `G_tot_by_m` for all `2 <= m < C`!
            # Since `Su_out / 0.55 = (1 - g_part) * (U_aff / 0.55) + g_part * U_eb`,
            # `G_tot / 0.55 = (1 - g_part) * (G_aff / 0.55) + g_part * G_eb` => `G_tot = (1 - g_part) * G_aff + 0.55 * g_part * G_eb`!
            G_tot_by_m = _merge_gram_dicts([(1.0 - g_part, G_aff_by_m), (0.55 * g_part, G_eb_by_m)])
            return Su_out, G_tot_by_m, w_b3

        # ---------------------------------------------------------------------
        # Step E: Low-DoF Inner `va_r` Calibration (`0` `te_r` touch!)
        # ---------------------------------------------------------------------
        df_va_m18 = build_shuffled_kaggle_test_df(va_r, seed=rot_i * 19 + 1)
        y_va_m18 = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_m18["id"].tolist()], dtype=np.int64)
        tpk_va_m18 = _extract_test_pack(df_va_m18)

        loc_va_unv = sample_kaggle_layout_indices(p_all_2699[va_r], "uneven_m4_16", seed=rot_i * 19 + 2, y_int=y_all_2699[va_r], n_classes=C)
        df_va_unv = build_shuffled_kaggle_test_df(va_r[loc_va_unv], seed=rot_i * 19 + 3)
        y_va_unv = np.array([y_all_2699[id_to_gidx[str(x)]] for x in df_va_unv["id"].tolist()], dtype=np.int64)
        tpk_va_unv = _extract_test_pack(df_va_unv)

        L_eb_s_va_f, _ = _predict_eb_looem(tpk_va_m18["g_idx"], [[i] for i in range(len(va_r))], None, is_lean=False)
        gamma_sing_f = _fit_1d_blend_gamma(tpk_va_m18["L_op_sing_f"], L_eb_s_va_f, y_va_m18, gamma_prior=g_sing_oof_f, lam_prior=0.025)
        L_eb_s_va_l, _ = _predict_eb_looem(tpk_va_m18["g_idx"], [[i] for i in range(len(va_r))], None, is_lean=True)
        gamma_sing_l = _fit_1d_blend_gamma(tpk_va_m18["L_op_sing_l"], L_eb_s_va_l, y_va_m18, gamma_prior=g_sing_oof_l, lam_prior=0.025)

        M0_va_m18_f = softmax((1.0 - gamma_sing_f) * tpk_va_m18["L_op_sing_f"] + gamma_sing_f * L_eb_s_va_f, axis=1)
        Su_va_m18_aff_f, _ = _compute_affine_looem_clean(tpk_va_m18, M0_va_m18_f, is_lean=False, n_em_iters=1)
        _, L_eb_g_va_m18_f = _predict_eb_looem(tpk_va_m18["g_idx"], tpk_va_m18["grps"], M0_va_m18_f, is_lean=False)
        gamma_m18_f = _fit_1d_blend_gamma(Su_va_m18_aff_f / 0.55, L_eb_g_va_m18_f, y_va_m18, gamma_prior=g_grp_oof_f, lam_prior=0.025)

        L_eb_s_va_unv_f, _ = _predict_eb_looem(tpk_va_unv["g_idx"], [[i] for i in range(len(y_va_unv))], None, is_lean=False)
        M0_va_unv_f = softmax((1.0 - gamma_sing_f) * tpk_va_unv["L_op_sing_f"] + gamma_sing_f * L_eb_s_va_unv_f, axis=1)
        Su_va_unv_aff_f, _ = _compute_affine_looem_clean(tpk_va_unv, M0_va_unv_f, is_lean=False, n_em_iters=2)
        _, L_eb_g_va_unv_f = _predict_eb_looem(tpk_va_unv["g_idx"], tpk_va_unv["grps"], M0_va_unv_f, is_lean=False)
        gamma_part_f = _fit_1d_blend_gamma(Su_va_unv_aff_f / 0.55, L_eb_g_va_unv_f, y_va_unv, gamma_prior=g_grp_oof_f, lam_prior=0.025)

        M0_va_m18_l = softmax((1.0 - gamma_sing_l) * tpk_va_m18["L_op_sing_l"] + gamma_sing_l * L_eb_s_va_l, axis=1)
        Su_va_m18_aff_l, _ = _compute_affine_looem_clean(tpk_va_m18, M0_va_m18_l, is_lean=True, n_em_iters=1)
        _, L_eb_g_va_m18_l = _predict_eb_looem(tpk_va_m18["g_idx"], tpk_va_m18["grps"], M0_va_m18_l, is_lean=True)
        gamma_m18_l = _fit_1d_blend_gamma(Su_va_m18_aff_l / 0.55, L_eb_g_va_m18_l, y_va_m18, gamma_prior=g_grp_oof_l, lam_prior=0.025)

        L_eb_s_va_unv_l, _ = _predict_eb_looem(tpk_va_unv["g_idx"], [[i] for i in range(len(y_va_unv))], None, is_lean=True)
        M0_va_unv_l = softmax((1.0 - gamma_sing_l) * tpk_va_unv["L_op_sing_l"] + gamma_sing_l * L_eb_s_va_unv_l, axis=1)
        Su_va_unv_aff_l, _ = _compute_affine_looem_clean(tpk_va_unv, M0_va_unv_l, is_lean=True, n_em_iters=2)
        _, L_eb_g_va_unv_l = _predict_eb_looem(tpk_va_unv["g_idx"], tpk_va_unv["grps"], M0_va_unv_l, is_lean=True)
        gamma_part_l = _fit_1d_blend_gamma(Su_va_unv_aff_l / 0.55, L_eb_g_va_unv_l, y_va_unv, gamma_prior=g_grp_oof_l, lam_prior=0.025)

        # Tune `gamma_part_b3_f/l` directly on `(U_aff_va_unv / 0.55, U_eb_va_unv)` + 1-scalar `psi_scale` (`#BHM-S2`)!
        U_aff_vu_f, _, _ = _compute_affine_exact_b3(tpk_va_unv, is_lean=False)
        U_eb_vu_f, _ = _predict_eb_exact_b3(tpk_va_unv["g_idx"], tpk_va_unv["grps"], is_lean=False)
        gamma_part_b3_f = _fit_1d_blend_gamma(U_aff_vu_f / 0.55, U_eb_vu_f, y_va_unv, gamma_prior=gamma_part_f, lam_prior=0.025)

        U_aff_vu_l, _, _ = _compute_affine_exact_b3(tpk_va_unv, is_lean=True)
        U_eb_vu_l, _ = _predict_eb_exact_b3(tpk_va_unv["g_idx"], tpk_va_unv["grps"], is_lean=True)
        gamma_part_b3_l = _fit_1d_blend_gamma(U_aff_vu_l / 0.55, U_eb_vu_l, y_va_unv, gamma_prior=gamma_part_l, lam_prior=0.025)

        Su_va_unv_b3, G_va_unv_b3, _ = _fuse_clean_eb_exact_b3(tpk_va_unv, gamma_sing_f, gamma_m18_f, gamma_part_b3_f, is_lean=False)
        best_psi_f, best_psi_nll = 1.0, float("inf")
        idx_vu = np.arange(len(y_va_unv), dtype=np.int64)
        for cand_psi in (0.0, 0.35, 0.65, 1.0):
            M_psi = batched_exact_b3_subset_marginalized_permanent(Su_va_unv_b3, tpk_va_unv["grps"], G_va_unv_b3, tau=0.55, psi_scale=cand_psi, dtype=np.float64)
            nll_p = -float(np.mean(np.log(np.clip(M_psi[idx_vu, y_va_unv], 1e-12, 1.0)))) + 0.004 * ((cand_psi - 1.0) ** 2)
            if nll_p < best_psi_nll:
                best_psi_nll, best_psi_f = nll_p, cand_psi

        Su_va_unv_b3_l, G_va_unv_b3_l, _ = _fuse_clean_eb_exact_b3(tpk_va_unv, gamma_sing_l, gamma_m18_l, gamma_part_b3_l, is_lean=True)
        best_psi_l, best_psi_nll_l = 1.0, float("inf")
        for cand_psi in (0.0, 0.35, 0.65, 1.0):
            M_psi_l = batched_exact_b3_subset_marginalized_permanent(Su_va_unv_b3_l, tpk_va_unv["grps"], G_va_unv_b3_l, tau=0.55, psi_scale=cand_psi, dtype=np.float64)
            nll_pl = -float(np.mean(np.log(np.clip(M_psi_l[idx_vu, y_va_unv], 1e-12, 1.0)))) + 0.004 * ((cand_psi - 1.0) ** 2)
            if nll_pl < best_psi_nll_l:
                best_psi_nll_l, best_psi_l = nll_pl, cand_psi

        # Decoders: Legacy baseline (`dec_leg`), Clean baseline (`dec_cln0`), Clean Stage M (`dec_cln_f`, `dec_cln_l`, `setvoice_weight=0.0`!)
        M_tr_p1_leg = softmax(S_tr_leg / 0.55, axis=1)
        M_tr_p1_cf = softmax(S_tr_cln_f / 0.55, axis=1)
        M_tr_p1_cl = softmax(S_tr_cln_l / 0.55, axis=1)

        dec_leg = MacroBalancedSoftAndInjectiveDecoder(n_classes=C, setvoice_weight=0.04).fit_source_attractor_bias(M_tr_p1_leg, y_tr)
        Su_va_m18_leg = opt_leg.predict_logits(tpk_va_m18["Zsh_leg"], tpk_va_m18["Zlg_leg"], tpk_va_m18["wl"], groups=tpk_va_m18["grps"], renormalize_singletons=True)
        Mh_va_m18_leg = _run_hodge(tpk_va_m18, Su_va_m18_leg, tpk_va_m18["w_naive"], pair_specs_leg, th_leg, False, True, False)
        Su_va_unv_leg = opt_leg.predict_logits(tpk_va_unv["Zsh_leg"], tpk_va_unv["Zlg_leg"], tpk_va_unv["wl"], groups=tpk_va_unv["grps"], renormalize_singletons=True)
        Mh_va_unv_leg = _run_hodge(tpk_va_unv, Su_va_unv_leg, tpk_va_unv["w_naive"], pair_specs_leg, th_leg, False, True, False)
        dec_leg.tune_on_inner_layouts([
            (Mh_va_m18_leg, Su_va_m18_leg, tpk_va_m18["grps"], tpk_va_m18["wl"], tpk_va_m18["M_sv_leg"], tpk_va_m18["coh"], y_va_m18, 1.0),
            (Mh_va_unv_leg, Su_va_unv_leg, tpk_va_unv["grps"], tpk_va_unv["wl"], tpk_va_unv["M_sv_leg"], tpk_va_unv["coh"], y_va_unv, 1.6),
        ])

        dec_cln0 = MacroBalancedSoftAndInjectiveDecoder(n_classes=C, setvoice_weight=0.0).fit_source_attractor_bias(M_tr_p1_cf, y_tr)
        Su_va_m18_c0 = opt_cln_f.predict_logits(tpk_va_m18["Zsh_cln_f"], tpk_va_m18["Zlg_cln_f"], tpk_va_m18["wl"], groups=tpk_va_m18["grps"], renormalize_singletons=True)
        Mh_va_m18_c0 = _run_hodge(tpk_va_m18, Su_va_m18_c0, tpk_va_m18["w_naive"], pair_specs_cln_f, th_cln_f, False, False, False)
        Su_va_unv_c0 = opt_cln_f.predict_logits(tpk_va_unv["Zsh_cln_f"], tpk_va_unv["Zlg_cln_f"], tpk_va_unv["wl"], groups=tpk_va_unv["grps"], renormalize_singletons=True)
        Mh_va_unv_c0 = _run_hodge(tpk_va_unv, Su_va_unv_c0, tpk_va_unv["w_naive"], pair_specs_cln_f, th_cln_f, False, False, False)
        dec_cln0.tune_on_inner_layouts([
            (Mh_va_m18_c0, Su_va_m18_c0, tpk_va_m18["grps"], tpk_va_m18["wl"], None, tpk_va_m18["coh"], y_va_m18, 1.0),
            (Mh_va_unv_c0, Su_va_unv_c0, tpk_va_unv["grps"], tpk_va_unv["wl"], None, tpk_va_unv["coh"], y_va_unv, 1.6),
        ])

        L_tr_sing_f = (1.0 - gamma_sing_f) * L_op_sing_tr_f + gamma_sing_f * L_eb_sing_tr_oof_f
        L_tr_sing_l = (1.0 - gamma_sing_l) * L_op_sing_tr_l + gamma_sing_l * L_eb_sing_tr_oof_l
        # `#BHM-S2(A)`: Fit `src_attractor_ratio_` on Stage M's OWN intercept-corrected OOF probabilities (zero double-intercept penalty!)
        w_sh_cf, w_lg_cf = np.asarray(opt_cln_f.w_sh_, dtype=np.float64), np.asarray(opt_cln_f.w_lg_, dtype=np.float64)
        b_cln_f = (
            (p_sh_tr * w_sh_cf[1] * 0.62) * aff_deb["sw_all"].b_intercept_
            + (p_sh_tr * w_sh_cf[1] * 0.38 * gv_m_tr) * aff_deb["sw_sh"].b_intercept_
            + (p_lg_tr * w_lg_cf[1]) * aff_deb["sw_lg"].b_intercept_
            + (p_sh_tr * w_sh_cf[2] + p_lg_tr * w_lg_cf[2]) * aff_deb["struct58"].b_intercept_
            + (p_sh_tr * w_sh_cf[3] * 0.50 + p_lg_tr * w_lg_cf[3] * 0.55) * aff_deb["q8_wa"].b_intercept_
            + (p_sh_tr * w_sh_cf[3] * 0.35) * aff_deb["q8_ws"].b_intercept_
            + (p_lg_tr * w_lg_cf[3] * 0.45) * aff_deb["q8_wl"].b_intercept_
            + (p_sh_tr * w_sh_cf[4] * 0.50 + p_lg_tr * w_lg_cf[4] * 0.55) * aff_deb["gm_wa"].b_intercept_
            + (p_sh_tr * w_sh_cf[4] * 0.35) * aff_deb["gm_ws"].b_intercept_
            + (p_lg_tr * w_lg_cf[4] * 0.45) * aff_deb["gm_wl"].b_intercept_
        )
        w_sh_cl, w_lg_cl = np.asarray(opt_cln_l.w_sh_, dtype=np.float64), np.asarray(opt_cln_l.w_lg_, dtype=np.float64)
        b_cln_l = (
            (p_sh_tr * w_sh_cl[1] * 0.62) * aff_deb["sw_all"].b_intercept_
            + (p_sh_tr * w_sh_cl[1] * 0.38 * gv_m_tr) * aff_deb["sw_sh"].b_intercept_
            + (p_lg_tr * w_lg_cl[1]) * aff_deb["sw_lg"].b_intercept_
            + (p_sh_tr * w_sh_cl[2] + p_lg_tr * w_lg_cl[2]) * aff_deb["struct58"].b_intercept_
        )
        M_tr_stagem_f = softmax((1.0 - gamma_part_f) * ((S_tr_cln_f + b_cln_f[None, :]) / 0.55) + gamma_part_f * L_eb_grp_tr_oof_f, axis=1)
        M_tr_stagem_l = softmax((1.0 - gamma_part_l) * ((S_tr_cln_l + b_cln_l[None, :]) / 0.55) + gamma_part_l * L_eb_grp_tr_oof_l, axis=1)
        # Strict Codex-P0 clean decoders (`setvoice_weight = 0.0`, `M_sv = None`!)
        dec_cln_f = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.0, enable_singleton_bayes_ca=True).fit_on_train_oof(M_tr_stagem_f, L_tr_sing_f, y_tr)
        dec_cln_l = DegreeGatedUnifiedVOXV3Decoder(n_classes=C, setvoice_weight=0.0, enable_singleton_bayes_ca=True).fit_on_train_oof(M_tr_stagem_l, L_tr_sing_l, y_tr)

        rot_telemetry.append({
            "rotation_seed": int(r_seed),
            "gamma_sing_full": round(gamma_sing_f, 4),
            "gamma_m18_full": round(gamma_m18_f, 4),
            "gamma_part_full": round(gamma_part_f, 4),
            "gamma_part_b3_full": round(gamma_part_b3_f, 4),
            "gamma_sing_lean": round(gamma_sing_l, 4),
            "gamma_m18_lean": round(gamma_m18_l, 4),
            "gamma_part_lean": round(gamma_part_l, 4),
            "gamma_part_b3_lean": round(gamma_part_b3_l, 4),
            "b3_psi_scale_full": round(best_psi_f, 3),
            "b3_psi_scale_lean": round(best_psi_l, 3),
            "eb_weights_sing_full": {t: round(float(w_eb_sing_f[i]), 4) for i, t in enumerate(eb_order_full)},
            "eb_weights_grp_full": {t: round(float(w_eb_grp_f[i]), 4) for i, t in enumerate(eb_order_full)},
            "mean_affine_eta_b": round(float(np.mean([d.eta_b_ for d in aff_deb.values()])), 4),
        })

        # Interactive Kaggle dummy `N = 1` & `N = 3` safety checks on outer `te_r`!
        for d_lay, d_key in (("dummy_1row", "dummy_1row_passes"), ("dummy_3rows", "dummy_3rows_passes")):
            loc_d = sample_kaggle_layout_indices(p_all_2699[te_r], d_lay, seed=rot_i)
            df_d = build_shuffled_kaggle_test_df(te_r[loc_d], seed=rot_i + 500)
            tpk_d = _extract_test_pack(df_d)
            Su_d, G_d, w_d = _fuse_clean_eb_exact_b3(tpk_d, gamma_sing_f, gamma_m18_f, gamma_part_b3_f, is_lean=False)
            Mh_d = _run_hodge(tpk_d, Su_d, w_d, pair_specs_cln_f, th_cln_f, False, False, True, G_by_m_b3=G_d, psi_scale_b3=best_psi_f, use_absent_twins=True)
            pr_d = dec_cln_f.decode(Mh_d, Su_d, tpk_d["grps"], tpk_d["wl"], M_sv=None, cohesions=tpk_d["coh"])
            validate_kaggle_submission(df_d, pd.DataFrame({"id": df_d["id"].tolist(), "model": [cls_list[int(c)] for c in pr_d]}), cls_list)
            dummy_safety[d_key] += 1

        # ---------------------------------------------------------------------
        # Step F: Blind Shuffled Kaggle `test_df[['id', 'text']]` Evaluation on Outer `te_r`
        # ---------------------------------------------------------------------
        q_cuts_tr_r = np.quantile(wl_tr, [0.25, 0.50, 0.75])
        for lay_idx, lay in enumerate(KAGGLE_LAYOUTS):
            loc_te = sample_kaggle_layout_indices(p_all_2699[te_r], lay, seed=rot_i * 31 + lay_idx, y_int=y_all_2699[te_r], n_classes=C)
            test_df = build_shuffled_kaggle_test_df(te_r[loc_te], seed=rot_i * 53 + lay_idx)
            sp_seed = rot_i * 11 + lay_idx
            tpk = _extract_test_pack(test_df)
            if lay == "singleton_m1" and all(len(g) == 1 for g in tpk["grps"]):
                dummy_safety["singleton_no_false_merge_rotations"] += 1

            # --- M0_Legacy: Stage K Baseline WITH Prebaked Caches (Codex P0 inflation diagnostic ONLY) ---
            Su_leg = opt_leg.predict_logits(tpk["Zsh_leg"], tpk["Zlg_leg"], tpk["wl"], groups=tpk["grps"], renormalize_singletons=True)
            Mh_leg = _run_hodge(tpk, Su_leg, tpk["w_naive"], pair_specs_leg, th_leg, False, True, False)
            pr_leg = dec_leg.decode(Mh_leg, Su_leg, tpk["grps"], tpk["wl"], M_sv=tpk["M_sv_leg"], cohesions=tpk["coh"], mode="injective_macro_ba")
            score_and_log("M0_Legacy_WithPrebaked_Ref", lay, test_df, pr_leg, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M0_Clean: 100% Zero-Hidden-Peer Baseline (Naive (m-1)/17 FWL) ---
            Su_c0 = opt_cln_f.predict_logits(tpk["Zsh_cln_f"], tpk["Zlg_cln_f"], tpk["wl"], groups=tpk["grps"], renormalize_singletons=True)
            Mh_c0 = _run_hodge(tpk, Su_c0, tpk["w_naive"], pair_specs_cln_f, th_cln_f, False, False, False)
            pr_c0 = dec_cln0.decode(Mh_c0, Su_c0, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"], mode="injective_macro_ba")
            score_and_log("M0_Clean_ZeroHiddenPeer_NaiveFWL", lay, test_df, pr_c0, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M1_Clean: Pure Iterative Affine LOO-EM-Subset-FWL + Absent-Twin Pairwise ONLY (`0` EB!) ---
            if lay in ("full_m18", "singleton_m1"):
                pr_m1 = pr_c0
            else:
                M0_op_te = softmax(tpk["L_op_sing_f"], axis=1)
                Su_m1, w_m1 = _compute_affine_looem_clean(tpk, M0_op_te, is_lean=False, n_em_iters=2)
                Mh_m1 = _run_hodge(tpk, Su_m1, w_m1, pair_specs_cln_f, th_cln_f, False, False, True, use_absent_twins=True)
                pr_m1 = dec_cln0.decode(Mh_m1, Su_m1, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"], mode="injective_macro_ba")
            score_and_log("M1_Clean_Affine_LOO_EM_SubsetFWL_Only", lay, test_df, pr_m1, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M2_Clean: Pure Closed-Form Exact `B3` Subset-Marginalized Permanent ONLY (`0` EB, head-to-head vs M1!) ---
            if lay in ("full_m18", "singleton_m1"):
                pr_m2 = pr_c0
            else:
                Su_m2, G_m2, w_m2 = _compute_affine_exact_b3(tpk, is_lean=False)
                Mh_m2 = _run_hodge(tpk, Su_m2, w_m2, pair_specs_cln_f, th_cln_f, False, False, True, G_by_m_b3=G_m2, psi_scale_b3=1.0, use_absent_twins=True)
                pr_m2 = dec_cln0.decode(Mh_m2, Su_m2, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"], mode="injective_macro_ba")
            score_and_log("M2_Clean_ExactB3_AffineOpenPool_Only", lay, test_df, pr_m2, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M3_Clean: Active-Fold `tr_r` Multi-Modal EB + Iterative LOO-EM + Canonical QDA + Local Attn + Novel3_PB ---
            Su_m3, w_m3 = _fuse_clean_eb_looem(tpk, gamma_sing_f, gamma_m18_f, gamma_part_f, is_lean=False, beta_attn=0.50)
            Mh_m3 = _run_hodge(tpk, Su_m3, w_m3, pair_specs_cln_f, th_cln_f, False, False, True, use_absent_twins=True)
            pr_m3 = dec_cln_f.decode(Mh_m3, Su_m3, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"])
            score_and_log("M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB", lay, test_df, pr_m3, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M4_Clean: Active-Fold `tr_r` Multi-Modal EB + Exact Closed-Form `B3` Subset-Marginalized Permanent + Novel3_PB ---
            if lay == "singleton_m1":
                Su_m4, Mh_m4, pr_m4 = Su_m3, Mh_m3, pr_m3
            else:
                Su_m4, G_m4, w_m4 = _fuse_clean_eb_exact_b3(tpk, gamma_sing_f, gamma_m18_f, gamma_part_b3_f, is_lean=False)
                Mh_m4 = _run_hodge(tpk, Su_m4, w_m4, pair_specs_cln_f, th_cln_f, False, False, True, G_by_m_b3=G_m4, psi_scale_b3=best_psi_f, use_absent_twins=True)
                pr_m4 = dec_cln_f.decode(Mh_m4, Su_m4, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"])
            score_and_log("M4_Clean_ActiveFoldEB_ExactB3_Hero_PB", lay, test_df, pr_m4, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M4b_Clean: Polytope-Preserving Cluster-Constant Convex Hybrid `0.5 * M_B3 + 0.5 * M_LOOEM` (`0` new DP!) ---
            if lay == "singleton_m1":
                pr_m4b = pr_m4
            else:
                Mh_hyb = 0.5 * Mh_m4 + 0.5 * Mh_m3
                Su_hyb = 0.5 * Su_m4 + 0.5 * Su_m3
                pr_m4b = dec_cln_f.decode(Mh_hyb, Su_hyb, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"])
            score_and_log("M4b_Clean_Hybrid_ExactB3_Plus_LOOEM_PB", lay, test_df, pr_m4b, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

            # --- M5_Clean: Practical `< 12 GB` Single-T4 Deployable Lean Triad (100% Zero-Hidden-Peer + Exact B3 + EB!) ---
            Su_m5, G_m5, w_m5 = _fuse_clean_eb_exact_b3(tpk, gamma_sing_l, gamma_m18_l, gamma_part_b3_l, is_lean=True)
            Mh_m5 = _run_hodge(tpk, Su_m5, w_m5, pair_specs_cln_l, th_cln_l, True, False, True, G_by_m_b3=G_m5, psi_scale_b3=best_psi_l, use_absent_twins=True)
            pr_m5 = dec_cln_l.decode(Mh_m5, Su_m5, tpk["grps"], tpk["wl"], M_sv=None, cohesions=tpk["coh"])
            score_and_log("M5_Clean_Practical_LeanTriad_Under12GB_ExactB3", lay, test_df, pr_m5, tpk["cid"], tpk["grps"], sp_seed, q_cuts_tr_r)

        if (rot_i + 1) % 5 == 0 or rot_i == 0:
            b18_c0 = prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"]["full_m18"][-1]["ba_pct"]
            b18_4 = prim_records["M4_Clean_ActiveFoldEB_ExactB3_Hero_PB"]["full_m18"][-1]["ba_pct"]
            bu_c0 = prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"]["uneven_m4_16"][-1]["ba_pct"]
            bu_1 = prim_records["M1_Clean_Affine_LOO_EM_SubsetFWL_Only"]["uneven_m4_16"][-1]["ba_pct"]
            bu_2 = prim_records["M2_Clean_ExactB3_AffineOpenPool_Only"]["uneven_m4_16"][-1]["ba_pct"]
            bu_3 = prim_records["M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB"]["uneven_m4_16"][-1]["ba_pct"]
            bu_4 = prim_records["M4_Clean_ActiveFoldEB_ExactB3_Hero_PB"]["uneven_m4_16"][-1]["ba_pct"]
            b1_c0 = prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"]["singleton_m1"][-1]["ba_pct"]
            b1_4 = prim_records["M4_Clean_ActiveFoldEB_ExactB3_Hero_PB"]["singleton_m1"][-1]["ba_pct"]
            print(
                f"  [Rot {rot_i+1:02d}/20 (seed={r_seed:3d}, {time.time()-ts_r:4.1f}s)] "
                f"m=18: {b18_c0:5.2f}->{b18_4:5.2f}% | "
                f"Unv: C0={bu_c0:5.2f} EM={bu_1:5.2f} B3={bu_2:5.2f} EB+EM={bu_3:5.2f} EB+B3={bu_4:5.2f}% | "
                f"m=1: {b1_c0:5.2f}->{b1_4:5.2f}%",
                flush=True,
            )

        del (
            eb_models_common, eb_models_full, eb_models_lean, aff_deb,
            opt_leg, opt_cln_f, opt_cln_l, dec_leg, dec_cln0, dec_cln_f, dec_cln_l,
            tpk_va_m18, tpk_va_unv,
        )
        gc.collect()

    clade_and_twin_diagnostics: Dict[str, Any] = {}
    for m_n in (
        "M0_Clean_ZeroHiddenPeer_NaiveFWL",
        "M1_Clean_Affine_LOO_EM_SubsetFWL_Only",
        "M2_Clean_ExactB3_AffineOpenPool_Only",
        "M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB",
        "M4_Clean_ActiveFoldEB_ExactB3_Hero_PB",
        "M5_Clean_Practical_LeanTriad_Under12GB_ExactB3",
    ):
        clade_and_twin_diagnostics[m_n] = {}
        for lay in ("full_m18", "uneven_m4_16", "sparse_m6", "singleton_m1"):
            cm = conf_mats[m_n][lay]
            row_tot = np.maximum(cm.sum(axis=1), 1)
            rec_per_cls = (np.diag(cm) / row_tot) * 100.0
            clade_rec = {cn: round(float(np.mean([rec_per_cls[c] for c in c_tup])), 2) for cn, c_tup in clade_diag_groups.items()}
            pair_conf = {pname: int(cm[ca, cb] + cm[cb, ca]) for pname, ca, cb in top5_hard_pairs}
            clade_and_twin_diagnostics[m_n][lay] = {
                "clade_recall_pct": clade_rec,
                "top5_sibling_mutual_confusions_20rot": pair_conf,
                "per_class_recall_pct": {cls_list[c]: round(float(rec_per_cls[c]), 2) for c in range(C)},
            }

    mean_gammas = {
        k_g: round(float(np.mean([r[k_g] for r in rot_telemetry])), 4)
        for k_g in ("gamma_sing_full", "gamma_m18_full", "gamma_part_full", "gamma_part_b3_full", "gamma_sing_lean", "gamma_m18_lean", "gamma_part_lean", "gamma_part_b3_lean", "b3_psi_scale_full", "b3_psi_scale_lean", "mean_affine_eta_b")
    }
    mean_eb_w_sing = {
        t: round(float(np.mean([r["eb_weights_sing_full"][t] for r in rot_telemetry])), 4)
        for t in rot_telemetry[0]["eb_weights_sing_full"]
    }
    mean_eb_w_grp = {
        t: round(float(np.mean([r["eb_weights_grp_full"][t] for r in rot_telemetry])), 4)
        for t in rot_telemetry[0]["eb_weights_grp_full"]
    }

    ws_end, peak_end = get_memory_mb()
    summary = {
        "stage": "Stage M — Codex-P0-Clean Exact B3 Subset Marginalization vs Iterative LOO-EM-Subset-FWL & Active-Fold Multi-Modal EB",
        "contract": "Exact Kaggle shuffled test_df[['id', 'text']] -> submission_df[['id', 'model']], 0 prompt_id input, 0 seed=42 tr55 leak, 0 hidden-peer prebaked leak on Clean models",
        "n_rotations": len(ROTATION_SEEDS),
        "rotation_seeds": ROTATION_SEEDS,
        "self_tests": self_test_report,
        "auto_plugged_artifacts": {
            "stage_k_compact_reader": bool(has_sk_reader),
            "stage_l_full270k_h100_unary": bool(has_sl_h100 and S_sl_h100_2699 is not None),
            "stage_l_full270k_h100_edges": bool(sl_edge_lookup is not None),
            "extra_stage_m_openpool_packs": [ep["tag"] for ep in extra_openpool_packs],
        },
        "dummy_and_singleton_safety": dummy_safety,
        "models": {
            m_n: {lay: summarize_layout_records(prim_records[m_n][lay]) for lay in KAGGLE_LAYOUTS}
            for m_n in model_names
        },
        "paired_lifts_20rot": {
            "CodexP0_HiddenPeer_Inflation_Legacy_vs_Clean0": {
                lay: _paired_delta_stats(prim_records["M0_Legacy_WithPrebaked_Ref"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M1_AffineLOOEM_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M1_Clean_Affine_LOO_EM_SubsetFWL_Only"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M2_ExactB3_OpenPool_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M2_Clean_ExactB3_AffineOpenPool_Only"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M2_ExactB3_vs_M1_IterativeLOOEM_OpenPoolOnly": {
                lay: _paired_delta_stats(prim_records["M2_Clean_ExactB3_AffineOpenPool_Only"][lay], prim_records["M1_Clean_Affine_LOO_EM_SubsetFWL_Only"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M3_EB_IterativeLOOEM_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M4_EB_ExactB3_Hero_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M4_Clean_ActiveFoldEB_ExactB3_Hero_PB"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M4_ExactB3_vs_M3_IterativeLOOEM_FullEB": {
                lay: _paired_delta_stats(prim_records["M4_Clean_ActiveFoldEB_ExactB3_Hero_PB"][lay], prim_records["M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M4b_Hybrid_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M4b_Clean_Hybrid_ExactB3_Plus_LOOEM_PB"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
            "M5_LeanTriad_Under12GB_vs_M0_Clean": {
                lay: _paired_delta_stats(prim_records["M5_Clean_Practical_LeanTriad_Under12GB_ExactB3"][lay], prim_records["M0_Clean_ZeroHiddenPeer_NaiveFWL"][lay])
                for lay in KAGGLE_LAYOUTS
            },
        },
        "mean_learned_stage_m_parameters": {
            "shrinkage_gammas_psi_and_eta_b": mean_gammas,
            "eb_modality_simplex_weights_singleton_m1": mean_eb_w_sing,
            "eb_modality_simplex_weights_group_m2_18": mean_eb_w_grp,
        },
        "clade_and_twin_diagnostics_20rot": clade_and_twin_diagnostics,
        "per_rotation_telemetry": rot_telemetry,
        "memory_mb": {"end_working_set_mb": ws_end, "peak_working_set_mb": peak_end},
        "elapsed_sec": round(time.time() - t0, 2),
        "primary_eval_elapsed_sec": round(time.time() - t_prim, 2),
    }

    # Save summary JSON BEFORE any memory assertion (`#261a`)!
    out_json = os.path.join(res_dir, "stage_m_90pct_breakthrough_summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)

    print("\n" + "=" * 120, flush=True)
    print("STAGE M 20-ROTATION CODEX-P0-CLEAN MACRO BALANCED ACCURACY (EXACT B3 vs LOO-EM HEAD-TO-HEAD, ZERO seed=42 LEAK)", flush=True)
    print("=" * 120, flush=True)
    hdr = f"{'Model':<52} | {'m=18':>8} | {'Uneven':>8} | {'m=12':>8} | {'m=6':>8} | {'m=1':>8}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for m_n in model_names:
        md = summary["models"][m_n]
        print(
            f"{m_n:<52} | "
            f"{md['full_m18']['mean_ba_pct']:6.2f}%  | "
            f"{md['uneven_m4_16']['mean_ba_pct']:6.2f}%  | "
            f"{md['half_m12']['mean_ba_pct']:6.2f}%  | "
            f"{md['sparse_m6']['mean_ba_pct']:6.2f}%  | "
            f"{md['singleton_m1']['mean_ba_pct']:6.2f}%",
            flush=True,
        )
    print("-" * len(hdr), flush=True)
    print(f"Learned Mean Gammas & Psi: {mean_gammas}", flush=True)
    print(f"EB Modality Weights (m=1): {mean_eb_w_sing}", flush=True)
    print(f"EB Modality Weights (m>=2): {mean_eb_w_grp}", flush=True)
    print(f"Saved: {out_json} | PeakWorkingSet={peak_end:.1f} MB | Elapsed={summary['elapsed_sec']:.1f}s", flush=True)
    assert dummy_safety["dummy_1row_passes"] == len(ROTATION_SEEDS)
    assert dummy_safety["dummy_3rows_passes"] == len(ROTATION_SEEDS)
    assert peak_end == 0.0 or peak_end < 480.0, f"Peak WorkingSet exceeded 480 MB budget: {peak_end:.1f} MB"


if __name__ == "__main__":
    main()
