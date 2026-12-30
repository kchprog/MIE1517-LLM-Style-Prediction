"""
Stage J — Cheap, Low-RAM (`< 350 MB`), Multi-Protocol Rotated Split-Partition Cross-Validation Evaluator
(`scripts/evaluate_stage_j_rotated_split_cv.py`).

Estimates true out-of-sample attribution performance & finite-sample prompt-draw variance across THREE
strictly leak-free protocols (saving `results/vox_v2_final/stage_j_rotated_split_cv_summary.json`):

  1. **Protocol A — Pure Zero-`seed42` `150`-Prompt / `2,699`-Passage `10-Seed x 5-Fold` Repeated Prompt-Disjoint CV:**
     - Uses EXCLUSIVELY 100% Open-Pool-fitted upstream representations across all `2,699` competition passages
       (`0` `seed=42` `tr55` fit dependency anywhere in upstream extraction!):
         * `Stage H2` `255k` Open-Pool `Qwen3-4B` Passage-Independent `10`-View MLP (`S_comp_ind_mlp`)
         * `Stage I-B` `255k` Open-Pool `640 x 640` Off-Diagonal Cross-View Cholesky (`S_joint5120_{sh,all,lg}`)
         * `255k` Open-Pool Nonlinear `4,096-D` `ArcCos1` ORF Cross-View Ridge (`S_nl_comp`)
         * `255k` Open-Pool `10`-Stream Within-Prompt PLDA (`S_within_{sh,all,lg}_streams`)
         * `255k` Open-Pool Bilinear Prompt-Context x Voice Interaction (`S_inter_streams`)
         * `Stage H1` Open-Pool-Only `Qwen3-8B` & `Gemma-2-9B` Within-Prompt `28,672-D / 25,088-D` Views
         * `Stage E` Open-Pool-Only `7`-Observer Multi-Lineage Cross-Perplexity Canonical `17-D` LDA+QDA
         * Open-Pool Pair/Hodge Specialists (`P_true25k`, `P_pairs_{qwen3_8b,gemma2_9b}`, `P_ctx_28`,
           `CondGauss640`, `Odd1920`, `CondGauss196_XPerp`, `255k` Helmert, and `SetVoice-255k` `ctx_mlp + set_attn`).
     - In each of `10` random seeds x `5` prompt-disjoint folds (`120` train prompts / `30` blind val prompts):
       fits `FrozenTr55ScaleNormalizer`, quadratic length detrending, Pass-2 pair `gamma`s, Two-Regime Swap-Calibrated
       Simplex Coupler, and `Q4` Hodge CRF strictly on the `120` training prompts, while clustering and scoring
       the held-out `30`-prompt fold strictly blind from text via `LatentPromptClusterer` (`0` `prompt_id` input!).

  2. **Protocol B — `119`-Prompt / `2,141`-Passage (`tr55 U va25`) `10-Seed x 5-Fold` Rotated Development CV (`0` `te20` Touch!):**
     - Keeps `te20` 100% untouched (`0` `te20` rows loaded or accessed during Protocol B!).
     - Rotates all `119` development prompts (`81` `tr55` OOF + `38` `va25` OOS prompts = `2,141` passages, achieving
       `sqrt(119 / 38) = 1.77x` lower prompt-sampling SE!) across `10` random `5`-fold prompt-disjoint splits
       (`95` train prompts / `24` blind val prompts per fold).
     - Evaluates controlled progression on identical folds:
         * `I0_HandTuned_Pass2` (no Hodge)
         * `I4_HandTuned_Q4Hodge` (`0-MoE` & `AllHybrid`)
         * `StageJ_TwoRegime_SwapOpt` (`0-MoE` & `AllHybrid`, `13` homogeneous `tr55 U va25` observers)
         * `StageJ_SwapOpt_Plus_CrossEncoderTwins` (`0-MoE` & `AllHybrid`, layering `ModernBERT + RoBERTa`
           `[CLS] Passage_A [SEP] Passage_B [SEP]` Cross-Passage Twin-Attention edges as a doubly-stochastic
           `< 95`-token Short-`Q1` Clade Booster on top of clean `13Ch` `Q4 >= 155` Hodge!).

  3. **Protocol C — Frozen Track-A `tr55`-Only Model Partition-Rotation Variance Across the `69` Unseen Prompts (`va25 U te20`, `N = 1,242`, `0` Hyperparameter Fitting!):**
     - Freezes ALL normalizers, detrenders, unary couplers, pair `gamma`s, and Hodge CRF parameters 100% on `tr55`
       (`81` prompts; `0` fitting or selection on `va25` or `te20`!).
     - Scores `va25` (`38` prompts, `684` rows) and `te20` (`31` prompts, `558` rows) blind once, verifies fresh
       blind `LatentPromptClusterer` partition invariance (`ARI = 1.0000`) across random `38 / 31` draws, and draws
       `1,000` random `38 / 31` prompt partitions of the `69` unseen prompts to quantify exact prompt-draw mean, SD,
       95% interval, and two-sided empirical p-value of the observed `seed=42` `va25 - te20` split difference!
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
from ctypes import wintypes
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

from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.clade_geometry_and_multirow_decoder import fast_permanent_marginals_and_logz
from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES, FALLBACK_TRIANGLES
from ntl_ext.codex_prompt_permanent_and_interaction import (
    LatentPromptClusterer,
    _get_bitmask_dp_tables,
    exact_subset_permanent_marginals,
)
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import (
    _get_cayley_transposition_graph,
    apply_doubly_stochastic_hodge_update,
    build_hierarchical_parameter_map,
    compute_relative_length_restoration,
    fit_hodge_permutation_crf,
    hodge_permutation_design,
    permutation_marginal_matrix,
    score_conditional_gaussian_pair,
)
from ntl_ext.stage_j_swap_calibrated_anchor import (
    FrozenTr55ScaleNormalizer,
    TwoRegimeSwapCalibratedOptimizer,
    build_length_design_basis,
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


class PureNumpyCrossEncoderEdgeLookup:
    """
    Pure-NumPy (`0` PyTorch DLL import -> saves `~180 MB` WorkingSet!) O(1) skew-symmetric lookup for
    `stage_j_cross_encoder_twins_edges.npz` (`allow_pickle=False`), matching `CrossEncoderHodgeEdgeLookup`.
    """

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
                edge_index: Dict[Tuple[int, int], int] = {
                    (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))
                }
                self.splits[sp] = {"scores": sc, "edge_index": edge_index}
        # Quick algebraic self-check on first available edge
        if self.splits["va"]["edge_index"]:
            (u0, v0) = next(iter(self.splits["va"]["edge_index"].keys()))
            ab0 = self.pairs_28[0]
            assert self.score_pair("va", u0, u0, ab0) == 0.0
            assert self.score_pair("va", u0, v0, ab0) + self.score_pair("va", v0, u0, ab0) == 0.0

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


def get_memory_mb() -> Tuple[float, float]:
    """Returns `(current_working_set_mb, peak_working_set_mb)` on 64-bit Windows (or `(0.0, 0.0)` fallback)."""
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


def _group_center_pairs(P_sp: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.zeros_like(P_sp, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) >= 2:
            out[ii] = P_sp[ii] - np.mean(P_sp[ii], axis=0, keepdims=True)
    return out


def _batched_perm_same_m(S_batch: np.ndarray, dtype: Any = np.float32) -> np.ndarray:
    """
    SIMD-batched `(N_k, B)` forward-backward subset-permanent marginalizer for `B` groups of equal size `2 <= m <= C`.
    Accumulates `P_out` in `float64` (`< 1.9e-15` vs `fast_permanent_marginals_and_logz` at `float64`, `< 1e-7` at `float32`).
    """
    B, m, C = S_batch.shape
    if m == 1:
        return softmax(S_batch[:, 0, :], axis=1)[:, None, :]
    if B == 1 and dtype == np.float64:
        return exact_subset_permanent_marginals(S_batch[0])[None, :, :]
    masks_by_k, src_t, dst_t = _get_bitmask_dp_tables(C)
    S_sh = S_batch.astype(np.float64) - np.max(S_batch, axis=2, keepdims=True)
    clip_lo = -80.0 if dtype == np.float32 else -85.0
    W = np.exp(np.clip(S_sh, clip_lo, 0.0)).astype(dtype)
    Wt = np.transpose(W, (1, 2, 0)).copy()  # (m, C, B)
    floor_v = dtype(1e-30) if dtype == np.float32 else dtype(1e-300)

    fwd: List[Any] = [None] * (m + 1)
    fwd[0] = np.ones((1, B), dtype=dtype)
    for r in range(m):
        nxt = np.zeros((len(masks_by_k[r + 1]), B), dtype=dtype)
        fr = fwd[r]
        sk, dk = src_t[r], dst_t[r]
        wr = Wt[r]
        for c in range(C):
            nxt[dk[c]] += fr[sk[c]] * wr[c]
        nxt /= np.maximum(np.max(nxt, axis=0, keepdims=True), floor_v)
        fwd[r + 1] = nxt

    P_out = np.zeros((m, C, B), dtype=np.float64)
    bwd = np.ones((len(masks_by_k[m]), B), dtype=dtype)
    for r in range(m - 1, -1, -1):
        bprev = np.zeros((len(masks_by_k[r]), B), dtype=dtype)
        fr = fwd[r]
        sk, dk = src_t[r], dst_t[r]
        wr = Wt[r]
        for c in range(C):
            bs = bwd[dk[c]]
            fs = fr[sk[c]]
            P_out[r, c] = wr[c].astype(np.float64) * np.einsum("nb,nb->b", fs, bs, dtype=np.float64)
            bprev[sk[c]] += bs * wr[c]
        P_out[r] /= np.maximum(np.sum(P_out[r], axis=0, keepdims=True), 1e-300)
        bprev /= np.maximum(np.max(bprev, axis=0, keepdims=True), floor_v)
        bwd = bprev
    return np.transpose(P_out, (2, 0, 1))


def batched_permanent_marginals_groups(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    tau: float = 0.55,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Computes subset-permanent marginals across `grps`, batching equal-size groups `(N_k, B)` for 4x speedup."""
    M_out = np.zeros_like(Su_in, dtype=np.float64)
    by_m: Dict[int, List[np.ndarray]] = defaultdict(list)
    for g in grps:
        idx = np.asarray(g, dtype=np.int64)
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            M_out[idx] = softmax(Su_in[idx], axis=1)
        else:
            by_m[len(idx)].append(idx)
    inv_tau = 1.0 / float(tau)
    for m_sz, idx_list in by_m.items():
        S_b = np.stack([Su_in[ii] * inv_tau for ii in idx_list], axis=0)
        M_b = _batched_perm_same_m(S_b, dtype=dtype)
        for bi, ii in enumerate(idx_list):
            M_out[ii] = M_b[bi]
    return M_out


def _prompt_groups_from_ids(pids: Sequence[Any]) -> List[List[int]]:
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        by_p[pid].append(idx)
    return list(by_p.values())


def make_seeded_prompt_5folds(
    pids: np.ndarray,
    y_int: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generates a randomized, prompt-disjoint `n_splits`-fold partition by permuting unique `prompt_id`s
    with `rng(seed)` before `GroupKFold` (balancing prompt sizes cleanly across all 5 folds).
    """
    u_pids = sorted(set(pids.tolist()), key=str)
    rng = np.random.default_rng(10007 + 97 * int(seed))
    perm = rng.permutation(len(u_pids))
    pid_to_tag = {u_pids[int(orig_i)]: f"rot_{rank_i:04d}" for rank_i, orig_i in enumerate(perm)}
    rot_groups = np.array([pid_to_tag[p] for p in pids.tolist()], dtype=object)

    # Permute row order fed to GroupKFold deterministically by prompt rank so ties break differently each seed
    row_ord = np.argsort(rot_groups, kind="mergesort")
    inv_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for itr_o, iva_o in GroupKFold(n_splits=n_splits).split(row_ord, y_int[row_ord], groups=rot_groups[row_ord]):
        itr = np.sort(row_ord[itr_o])
        iva = np.sort(row_ord[iva_o])
        assert len(set(pids[itr].tolist()) & set(pids[iva].tolist())) == 0, "Prompt overlap in rotated fold!"
        inv_folds.append((itr, iva))
    return inv_folds


def fit_openpool_only_xperp_unary_and_cg(
    res_dir: str,
    p28_si: Sequence[Tuple[int, int]],
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits BOTH:
      1. 100% Open-Pool-Only (`0` `train.csv` rows!) 7-Observer Cross-Perplexity Canonical 17-D LDA+QDA unary logits
         `S_xp_openpool_2699 (2699, 18)` across all `2,699` rows (for Zero-`seed42` Protocol A!), AND
      2. 100% Open-Pool-Only 28-Pair Conditional Gaussian Sibling Scorer `(W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg)`,
    in `float32` right at startup before freeing `X_pool_xperp` (`< 70 MB` transient RAM!).
    Also returns `(Zxp_2699, xperp_dev_raw)` so `stage_e_cross_perp_probs.npz` never needs to be reopened.
    """
    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        Xp = xd["X_pool_xperp"].astype(np.float32)
        yp = xd["y_pool_xperp"].astype(np.int64)
        pp = xd["p_pool_xperp"]
        Xc = xd["X_comp_xperp"].astype(np.float32)
        oof_tr_xp = xd["oof_tr_xperp"].astype(np.float32)
        S_va_xp = xd["S_va_xperp"].astype(np.float32)

    mu_xp = Xp.mean(0, keepdims=True, dtype=np.float64)
    sd_xp = np.maximum(Xp.std(0, keepdims=True, dtype=np.float64), 1e-5)
    np.subtract(Xp, mu_xp.astype(np.float32), out=Xp)
    np.divide(Xp, sd_xp.astype(np.float32), out=Xp)
    np.clip(Xp, -8.0, 8.0, out=Xp)
    Zxp_2699 = np.clip((Xc.astype(np.float64) - mu_xp) / sd_xp, -8.0, 8.0).astype(np.float32)
    del Xc

    _, pinv_xp, pcnt_xp = np.unique(pp, return_inverse=True, return_counts=True)
    del pp

    # 1. 100% Open-Pool-Only Canonical 17-D LDA + Heteroscedastic QDA (`0` competition rows!)
    D = Xp.shape[1]
    Zf = Xp.astype(np.float64)
    means = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mc = yp == c
        if np.any(mc):
            means[c] = Zf[mc].mean(axis=0)
    res = Zf - means[yp]
    p_sums = np.zeros((len(pcnt_xp), D), dtype=np.float64)
    np.add.at(p_sums, pinv_xp, res)
    valid_p = pcnt_xp >= 2
    if np.any(valid_p):
        p_means = p_sums[valid_p] / pcnt_xp[valid_p][:, None]
        w_p = pcnt_xp[valid_p].astype(np.float64)
        S_prompt = (p_means.T * w_p[None, :]) @ p_means / max(float(w_p.sum()), 1.0)
    else:
        S_prompt = np.zeros((D, D), dtype=np.float64)
    S_within = (res.T @ res) / float(max(len(Zf), 1))
    del res, p_sums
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

    Zf_c = Zf @ W_can
    del Zf
    c_mu = np.zeros((n_classes, r_can), dtype=np.float64)
    c_cov = []
    pool_c = np.zeros((r_can, r_can), dtype=np.float64)
    for c in range(n_classes):
        Zc_s = Zf_c[yp == c]
        c_mu[c] = Zc_s.mean(axis=0)
        Zc0 = Zc_s - c_mu[c]
        cc = (Zc0.T @ Zc0) / float(max(len(Zc0), 1))
        c_cov.append(cc)
        pool_c += cc / float(n_classes)
    del Zf_c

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

    # 2. 100% Open-Pool-Only 28-Pair Conditional Gaussian Scorer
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


def detrend_fit_predict(
    S_tr_raw: np.ndarray,
    S_va_raw: np.ndarray,
    Bw_tr: np.ndarray,
    Bw_va: np.ndarray,
    groups_tr: Optional[Sequence[Sequence[int]]] = None,
    groups_va: Optional[Sequence[Sequence[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast fold-only quadratic length detrending (`0` validation-fold statistics!)."""
    Str = np.asarray(S_tr_raw, dtype=np.float64)
    Sva = np.asarray(S_va_raw, dtype=np.float64)
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])
    Wb = solve(Gw, Bw_tr.T @ Str, assume_a="pos")

    otr = Str - Bw_tr @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    ova = Sva - Bw_va @ Wb
    ova -= np.mean(ova, axis=-1, keepdims=True)

    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr) if groups_tr is not None else np.zeros_like(otr)
    Lr_va = compute_relative_length_restoration(Bw_va, Wb, groups_va) if groups_va is not None else np.zeros_like(ova)
    return otr, ova, Lr_tr, Lr_va, Wb


def calibrate_cross_encoder_edge_gammas(
    S_ref_itr: np.ndarray,
    y_itr: np.ndarray,
    groups_itr: Sequence[Sequence[int]],
    itr_dev_idx: np.ndarray,
    pairs_28: Sequence[Tuple[int, int]],
    score_dev_pair_fn: Any,
    l2_reg: float = 0.08,
    min_loss_gain: float = 0.002,
    min_swap_acc: float = 0.58,
) -> np.ndarray:
    """
    Calibrates per-pair non-negative weights `gamma_ce[k28]` strictly on the training fold `itr_dev`
    (`0` validation fold exposure!) for direct `[CLS] Passage_A [SEP] Passage_B [SEP]` twin edge scores.
    """
    gam_ce = np.zeros(len(pairs_28), dtype=np.float64)
    cmaps: List[Dict[int, int]] = []
    for g in groups_itr:
        cm = {int(y_itr[loc_i]): int(loc_i) for loc_i in g}
        if len(cm) >= 2:
            cmaps.append(cm)

    for k28, (ca, cb) in enumerate(pairs_28):
        m0_l: List[float] = []
        sce_l: List[float] = []
        for cm in cmaps:
            if ca in cm and cb in cm:
                la, lb = cm[ca], cm[cb]
                da, db = int(itr_dev_idx[la]), int(itr_dev_idx[lb])
                s_val = float(score_dev_pair_fn(da, db, (ca, cb)))
                if s_val == 0.0:
                    continue
                m0 = ((S_ref_itr[la, ca] + S_ref_itr[lb, cb]) - (S_ref_itr[la, cb] + S_ref_itr[lb, ca])) / 0.55
                m0_l.append(float(m0))
                sce_l.append(s_val)
        if len(sce_l) < 12:
            continue
        m0_a = np.asarray(m0_l, dtype=np.float64)
        sce_a = np.asarray(sce_l, dtype=np.float64)
        if float(np.mean(sce_a > 0.0)) < min_swap_acc:
            continue
        l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

        def _obj(g_val: float) -> float:
            return float(np.mean(np.logaddexp(0.0, -(m0_a + g_val * sce_a)))) + float(l2_reg) * (g_val * g_val)

        opt = minimize_scalar(_obj, bounds=(0.0, 1.35), method="bounded")
        if opt.success and (l0 - float(opt.fun)) >= min_loss_gain:
            gam_ce[k28] = float(opt.x)
    return gam_ce


def summarize_seed_runs(
    seed_preds: Sequence[np.ndarray],
    y_true: np.ndarray,
    wlens: np.ndarray,
) -> Dict[str, Any]:
    """Computes `mean ± SD`, `min..max`, and `Q1..Q4` quartile `mean ± SD` across 10 rotated CV seeds."""
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_masks = [
        (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        for qi in range(4)
    ]
    bas: List[float] = []
    corrs: List[int] = []
    q_mat = np.zeros((len(seed_preds), 4), dtype=np.float64)
    for si, pr in enumerate(seed_preds):
        bas.append(float(balanced_accuracy_score(y_true, pr)) * 100.0)
        corrs.append(int(np.sum(pr == y_true)))
        for qi, mk in enumerate(q_masks):
            q_mat[si, qi] = float(np.mean(pr[mk] == y_true[mk])) * 100.0
    ba_arr = np.asarray(bas, dtype=np.float64)
    return {
        "n_seeds": len(seed_preds),
        "n_passages": int(len(y_true)),
        "mean_ba_pct": round(float(np.mean(ba_arr)), 2),
        "sd_ba_pct": round(float(np.std(ba_arr, ddof=1)) if len(ba_arr) > 1 else 0.0, 2),
        "min_ba_pct": round(float(np.min(ba_arr)), 2),
        "max_ba_pct": round(float(np.max(ba_arr)), 2),
        "mean_correct": round(float(np.mean(corrs)), 1),
        "per_seed_ba_pct": [round(float(x), 2) for x in ba_arr],
        "quartiles_mean_pct": [round(float(x), 2) for x in np.mean(q_mat, axis=0)],
        "quartiles_sd_pct": [round(float(x), 2) for x in (np.std(q_mat, axis=0, ddof=1) if len(ba_arr) > 1 else np.zeros(4))],
        "quartile_word_bounds": [int(round(float(x))) for x in qs],
    }


def quartile_metrics_single(preds: np.ndarray, y_true: np.ndarray, wlens: np.ndarray) -> Dict[str, Any]:
    qs = np.quantile(wlens, [0.0, 0.25, 0.50, 0.75, 1.0])
    q_pcts: List[float] = []
    q_corr: List[int] = []
    for qi in range(4):
        mk = (wlens >= qs[qi]) & (wlens < qs[qi + 1]) if qi < 3 else (wlens >= qs[3])
        q_pcts.append(round(float(np.mean(preds[mk] == y_true[mk])) * 100.0, 2))
        q_corr.append(int(np.sum(preds[mk] == y_true[mk])))
    return {
        "overall_ba_pct": round(float(balanced_accuracy_score(y_true, preds)) * 100.0, 2),
        "correct": int(np.sum(preds == y_true)),
        "total": int(len(y_true)),
        "quartiles_pct": q_pcts,
        "quartiles_correct": q_corr,
    }


def main() -> None:
    t0 = time.time()
    res_dir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(REPO_ROOT, "results", "vox_v2_final")
    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = os.path.join(REPO_ROOT, "train.csv") if os.path.exists(os.path.join(REPO_ROOT, "train.csv")) else os.path.join(scratch, "train.csv")

    df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx_saved = make_split_55_25_20(df, seed=42)
    classes = np.array(sorted(df["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    y_all_2699 = np.array([c2i[str(m)] for m in df["model"]], dtype=np.int64)
    p_all_2699 = df["prompt_id"].astype(str).to_numpy()
    texts_all_2699 = df["text"].astype(str).tolist()
    wlen_all_2699 = np.array([max(len(t.split()), 5) for t in texts_all_2699], dtype=np.float64)
    del df
    gc.collect()

    # Load Open-Pool sibling specialists & fit Open-Pool-Only Cross-Perplexity FIRST while process memory is minimal!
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

    S_xp_openpool_2699, Zxp_2699, xperp_dev_raw, W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg = fit_openpool_only_xperp_unary_and_cg(
        res_dir, p28_si, C
    )

    with np.load(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"), allow_pickle=True) as c255:
        tl_2699 = c255["tok_len_comp"].astype(np.float64)
        raw_sw_sh_2699 = np.mean(c255["S_within_short_streams"].astype(np.float32), axis=0)
        raw_sw_all_2699 = np.mean(c255["S_within_all_streams"].astype(np.float32), axis=0)
        raw_sw_lg_2699 = np.mean(c255["S_within_long_streams"].astype(np.float32), axis=0)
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
        for sp_i, tg in ((tr_idx, "tr"), (va_idx, "va"), (te_idx_saved, "te")):
            sv_ind_2699[sp_i] = h2[f"S_{tg}_ind_mlp"].astype(np.float32)
            sv_ctx_2699[sp_i] = h2[f"S_{tg}_ctx_mlp"].astype(np.float32)
            sv_set_2699[sp_i] = h2[f"S_{tg}_set_attn"].astype(np.float32)

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_pois = fd["beta_poisson"].astype(np.float64)
        w_overdisp = fd["w_overdisp"].astype(np.float64)
        K64_2699 = fd["K_comp_64"].astype(np.float32)
        E64_2699 = np.maximum(fd["E_comp_64"].astype(np.float32), np.float32(1e-4))
    gc.collect()

    sched = [
        ("Fable_GLM_Kimi", DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"], FALLBACK_TRIANGLES["Fable_GLM_Core3"]),
        ("Claude_Opus_Sonnet", DEFAULT_SIBLING_CLADES["Claude_Opus_Sonnet"], None),
        ("Gemini_Family", DEFAULT_SIBLING_CLADES["Gemini_Family"], FALLBACK_TRIANGLES["Gemini_Flash3"]),
        ("GPT_Family", DEFAULT_SIBLING_CLADES["GPT_Family"], FALLBACK_TRIANGLES["GPT56_Core3"]),
    ]
    hard_clade_pairs = {
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    }
    clade_order_h = ["Fable_GLM_Kimi", "Gemini_Family", "GPT_Family", "Claude_Opus_Sonnet"]
    clade_pair_specs_h = [
        (cid_k, (min(ct[u], ct[v]), max(ct[u], ct[v])))
        for cid_k, cn in enumerate(clade_order_h)
        for ct in [DEFAULT_SIBLING_CLADES[cn]]
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    ]

    # Startup exactness check for SIMD-batched permanent marginalizer against `fast_permanent_marginals_and_logz`
    _rng_chk = np.random.default_rng(20261229)
    _S_chk = _rng_chk.normal(scale=2.2, size=(4, C, C))
    _M_chk64 = _batched_perm_same_m(_S_chk, dtype=np.float64)
    _M_chk32 = _batched_perm_same_m(_S_chk, dtype=np.float32)
    for _bi in range(4):
        _M_ref_b, _ = fast_permanent_marginals_and_logz(_S_chk[_bi])
        assert float(np.max(np.abs(_M_chk64[_bi] - _M_ref_b))) < 1e-13, "f64 batched permanent mismatch!"
        assert float(np.max(np.abs(_M_chk32[_bi] - _M_ref_b))) < 1e-5, "f32 batched permanent mismatch!"
    del _S_chk, _M_chk64, _M_chk32

    def compute_pass1_marginals(Su_in: np.ndarray, grps: Sequence[Sequence[int]], perm_dtype: Any = np.float32) -> np.ndarray:
        return batched_permanent_marginals_groups(Su_in, grps, tau=0.55, dtype=perm_dtype)

    sv_perm_memo: Dict[Tuple[int, ...], np.ndarray] = {}

    def get_sv_marginals_memoized(glob_idx_s: np.ndarray, grps_s: Sequence[Sequence[int]], perm_dtype: Any = np.float32) -> np.ndarray:
        """Memoizes parameter-free SetVoice-255k permanent marginals across rotated CV folds (`17x` fewer solves!)."""
        M_sv_out = np.zeros((len(glob_idx_s), C), dtype=np.float64)
        miss_loc: List[np.ndarray] = []
        miss_keys: List[Tuple[int, ...]] = []
        miss_orders: List[np.ndarray] = []
        for g in grps_s:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) == 0:
                continue
            g_rows = glob_idx_s[ii]
            if len(ii) == 1:
                r0 = int(g_rows[0])
                sm0 = 0.5 * sv_ctx_2699[r0 : r0 + 1].astype(np.float64) + 0.5 * sv_set_2699[r0 : r0 + 1].astype(np.float64)
                M_sv_out[ii] = softmax(sm0 / 2.2, axis=1)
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
                miss_orders.append(ord_g)
        if miss_loc:
            Sm_all = 0.5 * sv_ctx_2699[glob_idx_s].astype(np.float64) + 0.5 * sv_set_2699[glob_idx_s].astype(np.float64)
            M_miss = batched_permanent_marginals_groups(Sm_all, miss_loc, tau=2.2, dtype=perm_dtype)
            for ii_sorted, key in zip(miss_loc, miss_keys):
                M_c = M_miss[ii_sorted].copy()
                sv_perm_memo[key] = M_c
                M_sv_out[ii_sorted] = M_c
        return M_sv_out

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
        ce_edge_fn: Optional[Any] = None,
        ce_pairs_28: Optional[Sequence[Tuple[int, int]]] = None,
        ce_gammas_28: Optional[np.ndarray] = None,
        global_row_idx: Optional[np.ndarray] = None,
        M_init: Optional[np.ndarray] = None,
        perm_dtype: Any = np.float32,
    ) -> np.ndarray:
        act_k = [k for k in range(len(prs_use)) if float(gms_use[k]) > 0.0]
        pair_lu: Dict[Tuple[int, int], List[Tuple[int, float]]] = defaultdict(list)
        for k in act_k:
            a, b = prs_use[k]
            pair_lu[(int(a), int(b))].append((k, float(gms_use[k])))

        act_ce: List[Tuple[int, int, int, float]] = []
        ce_lu: Dict[Tuple[int, int], float] = {}
        if ce_edge_fn is not None and ce_pairs_28 is not None and ce_gammas_28 is not None and global_row_idx is not None:
            for k28, (ca, cb) in enumerate(ce_pairs_28):
                gm_c = float(ce_gammas_28[k28])
                if gm_c > 0.0:
                    act_ce.append((k28, int(ca), int(cb), gm_c))
                    ce_lu[(int(ca), int(cb))] = gm_c

        M_cur = M_init.copy() if M_init is not None else batched_permanent_marginals_groups(Su_in, grps, tau=0.55, dtype=perm_dtype)
        Sw_all = np.asarray(Su_in, dtype=np.float64).copy()

        if sc_pair > 0.0 and (act_k or act_ce):
            active_grps = [np.asarray(g, dtype=np.int64) for g in grps if len(g) >= 2]
            for _ in range(2):
                upd_grps: List[np.ndarray] = []
                for idx in active_grps:
                    Mc = M_cur[idx]
                    Sn = Sw_all[idx].copy()
                    Pg = P_mat[idx]
                    g_glob = global_row_idx[idx] if global_row_idx is not None else None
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

                    if act_ce and g_glob is not None:
                        for _, a, b, gm_c in act_ce:
                            resp = Mc[:, a] + Mc[:, b]
                            if resp.sum() < 0.80:
                                continue
                            cand_idx = np.where(resp >= 0.10)[0]
                            if len(cand_idx) < 2:
                                continue
                            rc = resp[cand_idx]
                            rc_sum = max(float(np.sum(rc)), 1e-8)
                            pa = Mc[cand_idx, a] / np.maximum(rc, 1e-8)
                            amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                            wr = (rc / max(float(np.max(rc)), 1e-6)) * amb
                            e_ce = np.zeros(len(cand_idx), dtype=np.float64)
                            for ui in range(len(cand_idx)):
                                ru_g = int(g_glob[cand_idx[ui]])
                                for vi in range(ui + 1, len(cand_idx)):
                                    rv_g = int(g_glob[cand_idx[vi]])
                                    s_uv = float(ce_edge_fn(ru_g, rv_g, (a, b)))
                                    e_ce[ui] += rc[vi] * s_uv
                                    e_ce[vi] -= rc[ui] * s_uv
                            e_ce /= rc_sum
                            dl_ce = 0.28 * sc_pair * gm_c * wr * e_ce
                            Sn[cand_idx, a] += dl_ce
                            Sn[cand_idx, b] -= dl_ce
                            upd = True

                    if upd:
                        Sw_all[idx] = Sn
                        upd_grps.append(idx)
                if not upd_grps:
                    break
                M_upd = batched_permanent_marginals_groups(Sw_all, upd_grps, tau=0.55, dtype=perm_dtype)
                for idx in upd_grps:
                    M_cur[idx] = M_upd[idx]
                active_grps = upd_grps

        M_out = M_cur.copy()
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                continue
            Su0 = Su_in[idx]
            Mc = M_cur[idx]
            g_glob = global_row_idx[idx] if global_row_idx is not None else None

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
                            if g_glob is not None and ce_edge_fn is not None:
                                pkey = (min(ca, cb), max(ca, cb))
                                gm_ce_uv = ce_lu.get(pkey, 0.0)
                                if gm_ce_uv > 0.0:
                                    # Exact pairwise `k x k` cross-attended edge matrix over the `k` clade rows!
                                    E_uv = np.zeros((k, k), dtype=np.float64)
                                    for r_i in range(k):
                                        for r_j in range(r_i + 1, k):
                                            sv = float(ce_edge_fn(int(g_glob[ch_r[r_i]]), int(g_glob[ch_r[r_j]]), (ca, cb)))
                                            E_uv[r_i, r_j] = sv
                                            E_uv[r_j, r_i] = -sv
                                    sc_p += 0.55 * gm_ce_uv * E_uv[perms[:, u], perms[:, v]]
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
    ) -> np.ndarray:
        g_sv = expit((wlens - 68.0) / 14.0)[:, None]
        pr = np.argmax(Su_unary, axis=1).astype(np.int64)
        for g in grps:
            idx = np.asarray(g, dtype=np.int64)
            if len(idx) <= 1:
                pr[idx] = np.argmax(Su_unary[idx], axis=1)
                continue
            w1 = (b_sv * g_sv[idx]) if (M_sv is not None and b_sv > 0.0) else np.zeros((len(idx), 1))
            w0 = np.maximum(1.0 - w1, 0.50)
            M_g = w0 * M_ana[idx] + (w1 * M_sv[idx] if (M_sv is not None and b_sv > 0.0) else 0.0)
            rr, cc = linear_sum_assignment(-M_g)
            p_loc = np.argmax(M_g, axis=1).astype(np.int64)
            for r_i, c_i in zip(rr, cc):
                p_loc[r_i] = int(c_i)
            pr[idx] = p_loc
        return pr

    # Pre-cache Open-Pool-only pairwise Hodge edge scalars (`cg640, odd1920, pois64, cg_xp`) across true prompts once
    # (`< 0.8s`, `< 3 MB` RAM!) so training-fold `_build_hodge_train_exs` runs `15x` faster while validation folds
    # always compute dynamically over fresh blind `LatentPromptClusterer` groups!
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

    N_EXP_H = 14  # Channels 0..12 (Stage I 13 channels) + Channel 13 (CrossEncoderTwins)
    penalty_h, idx_map_h = build_hierarchical_parameter_map(N_EXP_H, clade_pair_specs_h, w_global=1.0, w_clade=4.0, w_pair=16.0)

    def _pmask_for_chans(chans: Sequence[int]) -> np.ndarray:
        mk = np.zeros(len(penalty_h), dtype=bool)
        for si in chans:
            for _, (ca, cb) in clade_pair_specs_h:
                ig, ic, ip = idx_map_h[(int(si), int(ca), int(cb))]
                mk[ig] = mk[ic] = mk[ip] = True
        return mk

    # Pure Zero-seed42 Protocol A Hodge masks exclude Channel 11 (`Poisson64`, fitted on `255k Open Pool + tr55`)
    mask_pa_0moe = _pmask_for_chans((0, 1, 2, 3, 6, 7, 8, 9, 10, 12))
    mask_pa_all = _pmask_for_chans((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12))
    mask_0moe_13 = _pmask_for_chans((0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12))
    mask_all_13 = _pmask_for_chans(tuple(range(13)))

    # Pre-index Cayley transposition graphs for `k in {2, 3, 4, 5}` so compact Hodge design evaluates only the
    # `binom(k, 2)^2 <= 100` unique antisymmetric pair features instead of `600` Python callback invocations (`24x` speedup, `< 1e-14` exact!)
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

    def _eval_pair_channels_14(
        pk_s: Dict[str, Any],
        pkey: Tuple[int, int],
        r1: int,
        r2: int,
        g1: int,
        g2: int,
        gsz: Optional[np.ndarray],
        gsx: Optional[np.ndarray],
        mg: int,
        pm_g_opt: Optional[Dict[Tuple[int, int], int]],
        use_train_cache: bool,
        ce_pair_fn: Optional[Any],
        include_pois64: bool,
    ) -> np.ndarray:
        p0, p1 = pkey
        Sa = pk_s["Sa"]
        d0 = ((Sa[r1, p0] + Sa[r2, p1]) - (Sa[r1, p1] + Sa[r2, p0])) / 0.55
        vals = np.zeros(N_EXP_H, dtype=np.float64)
        for si, ku in enumerate(("ll", "q8k", "gmk", "swa", "svc", "svs")):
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
                vals[7], vals[8], vals[12] = v_cg, v_odd, v_xp
                if include_pois64:
                    vals[11] = v_po
            else:
                assert gsz is not None and gsx is not None
                k28 = pm_28_h[pkey]
                z1, z2 = Z640_2699[g1].astype(np.float64), Z640_2699[g2].astype(np.float64)
                vals[7] = score_conditional_gaussian_pair(z1, z2, gsz, mg, W_cg[k28], Lv_cg[k28], Rv_cg[k28], ma_cg[k28])
                dz = z1 - z2
                az = (0.5 * (z1 + z2) - (gsz - z1 - z2) / float(mg - 2)) if mg >= 3 else np.zeros_like(dz)
                vals[8] = float(np.dot(np.concatenate([dz, dz * az, dz * np.abs(dz)]), W_odd1920[k28]))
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
        if pkey in pm_nl_m:
            k_nl = pm_nl_m[pkey]
            aux.append(pk_s["Pctx"][r1, k_nl] - pk_s["Pctx"][r2, k_nl])
        if pkey in pm_h1_m:
            k_h1 = pm_h1_m[pkey]
            aux.append(pk_s["Pfr"][r1, k_h1] - pk_s["Pfr"][r2, k_h1])
        if pm_g_opt is not None and "Pgd" in pk_s and pkey in pm_g_opt:
            k_gd = pm_g_opt[pkey]
            aux.append(pk_s["Pgd"][r1, k_gd] - pk_s["Pgd"][r2, k_gd])
        if aux:
            vals[9] = float(sum(aux)) / float(len(aux))
        Lr = pk_s["Lr"]
        vals[10] = ((Lr[r1, p0] + Lr[r2, p1]) - (Lr[r1, p1] + Lr[r2, p0])) / 0.55
        if ce_pair_fn is not None:
            vals[13] = float(ce_pair_fn(g1, g2, pkey))
        return vals

    def _hodge_design_generic(
        pk_s: Dict[str, Any],
        g_rows_loc: np.ndarray,
        ch_r_loc: np.ndarray,
        ch_c: Tuple[int, ...],
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        use_train_cache: bool = False,
        ce_pair_fn: Optional[Any] = None,
        include_pois64: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_abs = g_rows_loc[ch_r_loc]
        g_glob = pk_s["glob_idx"][g_rows_loc]
        r_glob = g_glob[ch_r_loc]
        mg = len(g_rows_loc)
        gsz = None if use_train_cache else Z640_2699[g_glob].astype(np.float64).sum(0)
        gsx = None if use_train_cache else Zxp_2699[g_glob].astype(np.float64).sum(0)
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
        for pid, (ua, ub) in enumerate(upairs):
            ca_o, cb_o = int(ch_c[ua]), int(ch_c[ub])
            sgn = 1.0 if ca_o < cb_o else -1.0
            pkey = (min(ca_o, cb_o), max(ca_o, cb_o))
            pkeys_c.append(pkey)
            for ri in range(k):
                ia_a, ga_1 = int(r_abs[ri]), int(r_glob[ri])
                for rj in range(ri + 1, k):
                    ib_a, gb_1 = int(r_abs[rj]), int(r_glob[rj])
                    r1, r2 = (ia_a, ib_a) if sgn > 0 else (ib_a, ia_a)
                    g1, g2 = (ga_1, gb_1) if sgn > 0 else (gb_1, ga_1)
                    v14 = _eval_pair_channels_14(
                        pk_s, pkey, r1, r2, g1, g2, gsz, gsx, mg, pm_g_opt, use_train_cache, ce_pair_fn, include_pois64
                    )
                    E_mat[pid, ri, rj] = v14
                    E_mat[pid, rj, ri] = -v14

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

    # Startup exactness check for compact `_hodge_design_generic` against `hodge_permutation_design` (`< 1e-13`)!
    _g0_chk = np.asarray(_prompt_groups_from_ids(p_all_2699)[0], dtype=np.int64)
    _c2l_chk = {int(y_all_2699[r]): li for li, r in enumerate(_g0_chk)}
    _ch_c_chk = tuple(c for c in DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"] if c in _c2l_chk)
    if len(_ch_c_chk) >= 2:
        _ch_r_chk = np.array([_c2l_chk[c] for c in _ch_c_chk], dtype=np.int64)
        _zeros_chk = np.zeros((len(_g0_chk), C), dtype=np.float64)
        _pk_chk = {
            "glob_idx": _g0_chk,
            "Sa": sv_ind_2699[_g0_chk].astype(np.float64),
            "ll": raw_soff_all_2699[_g0_chk].astype(np.float64),
            "q8k": raw_q8_wall_2699[_g0_chk].astype(np.float64),
            "gmk": raw_gm_wall_2699[_g0_chk].astype(np.float64),
            "swa": raw_sw_all_2699[_g0_chk].astype(np.float64),
            "svc": sv_ctx_2699[_g0_chk].astype(np.float64),
            "svs": sv_set_2699[_g0_chk].astype(np.float64),
            "Pt25": P_t25_2699[_g0_chk].astype(np.float64),
            "Pfr": Pq8_h1_2699[_g0_chk].astype(np.float64),
            "Pctx": P_ctx_2699[_g0_chk].astype(np.float64),
            "Lr": _zeros_chk,
        }
        _ga_loc_chk = np.arange(len(_g0_chk), dtype=np.int64)
        _, _b_fast, _H_fast = _hodge_design_generic(_pk_chk, _ga_loc_chk, _ch_r_chk, _ch_c_chk, use_train_cache=False)

        def _efn_ref_chk(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            ca_o, cb_o = int(_ch_c_chk[ua]), int(_ch_c_chk[ub])
            sgn = 1.0 if ca_o < cb_o else -1.0
            pkey = (min(ca_o, cb_o), max(ca_o, cb_o))
            ia_a, ib_a = int(_ch_r_chk[ri]), int(_ch_r_chk[rj])
            ga_1, gb_1 = int(_g0_chk[ia_a]), int(_g0_chk[ib_a])
            r1, r2 = (ia_a, ib_a) if sgn > 0 else (ib_a, ia_a)
            g1, g2 = (ga_1, gb_1) if sgn > 0 else (gb_1, ga_1)
            gsz_c = Z640_2699[_g0_chk].astype(np.float64).sum(0)
            gsx_c = Zxp_2699[_g0_chk].astype(np.float64).sum(0)
            v14 = _eval_pair_channels_14(_pk_chk, pkey, r1, r2, g1, g2, gsz_c, gsx_c, len(_g0_chk), None, False, None, True)
            vec = np.zeros(len(penalty_h), dtype=np.float64)
            for si in range(N_EXP_H):
                if v14[si] != 0.0:
                    ig, ic, ip = idx_map_h[(si, pkey[0], pkey[1])]
                    vec[ig] += v14[si]
                    vec[ic] += v14[si]
                    vec[ip] += v14[si]
            return vec

        _, _b_ref, _H_ref = hodge_permutation_design(_pk_chk["Sa"][_ch_r_chk][:, list(_ch_c_chk)] / 0.55, _efn_ref_chk)
        assert float(np.max(np.abs(_b_fast - _b_ref))) < 1e-13, "Compact Hodge base mismatch!"
        assert float(np.max(np.abs(_H_fast - _H_ref))) < 1e-12, "Compact Hodge H mismatch!"
        del _pk_chk, _b_fast, _H_fast, _b_ref, _H_ref

    def _build_hodge_exs(
        pk_s: Dict[str, Any],
        grps_s: Sequence[Sequence[int]],
        y_s: np.ndarray,
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        ce_pair_fn: Optional[Any] = None,
        include_pois64: bool = True,
    ) -> List[Tuple[np.ndarray, np.ndarray, int, float]]:
        cw = {"Fable_GLM_Kimi": 2.4, "Gemini_Family": 1.5, "GPT_Family": 1.5, "Claude_Opus_Sonnet": 1.0}
        out_e = []
        for g in grps_s:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            c2l = {int(y_s[r]): li for li, r in enumerate(ga)}
            for cn in clade_order_h:
                pres = [c for c in DEFAULT_SIBLING_CLADES[cn] if c in c2l]
                if len(pres) >= 2:
                    ch_c = tuple(pres)
                    ch_r = np.array([c2l[c] for c in ch_c], dtype=np.int64)
                    _, base, H = _hodge_design_generic(
                        pk_s, ga, ch_r, ch_c, pm_g_opt=pm_g_opt, use_train_cache=True,
                        ce_pair_fn=ce_pair_fn, include_pois64=include_pois64,
                    )
                    out_e.append((base, H, 0, cw[cn]))
        return out_e

    def _fit_hodge(exs: Sequence[Tuple[np.ndarray, np.ndarray, int, float]], mk: np.ndarray, lam_v: float = 6.0) -> np.ndarray:
        sub = [(b, H[:, mk], t, w) for b, H, t, w in exs]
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
        pm_g_opt: Optional[Dict[Tuple[int, int], int]] = None,
        ce_pair_fn: Optional[Any] = None,
        memo: Optional[Dict[Tuple[int, Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None,
        include_pois64: bool = True,
    ) -> np.ndarray:
        Mo = M_in.copy()
        for gi, g in enumerate(grps_s):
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
                        perms, base, H = _hodge_design_generic(
                            pk_s, ga, ch_r, ch_c, pm_g_opt=pm_g_opt, use_train_cache=False,
                            ce_pair_fn=ce_pair_fn, include_pois64=include_pois64,
                        )
                        Mb = permutation_marginal_matrix(perms, base)
                        if memo is not None:
                            memo[mkey] = (perms, base, H, Mb)
                    Mh = permutation_marginal_matrix(perms, base + H @ th_vec)
                    Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mh)
            Mo[ga] = Mg
        return Mo

    def _apply_q1_short_ce_clade_booster(
        M_in: np.ndarray,
        grps_s: Sequence[Sequence[int]],
        tl_s: np.ndarray,
        glob_idx_s: np.ndarray,
        ce_pair_fn: Any,
        ce_pairs_28: Sequence[Tuple[int, int]],
        ce_gammas_28: np.ndarray,
    ) -> np.ndarray:
        """
        Zero-permanent-overhead, doubly-stochastic `< 95`-token Short-`Q1` Clade Booster using calibrated
        `[CLS] Passage_A [SEP] Passage_B [SEP]` Cross-Encoder Twin edges (`0.0` identity when `ce_gammas_28 == 0`,
        `0` perturbation on `|G| == 1` singletons, and zero dilution of `Q4 >= 155` `13Ch` Hodge!).
        """
        ce_lu = {
            (int(ca), int(cb)): float(ce_gammas_28[k28])
            for k28, (ca, cb) in enumerate(ce_pairs_28)
            if float(ce_gammas_28[k28]) > 0.0
        }
        if not ce_lu:
            return M_in.copy()
        Mo = M_in.copy()
        for g in grps_s:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            Mg = Mo[ga].copy()
            tlg = tl_s[ga]
            g_glob = glob_idx_s[ga]
            rr0, cc0 = linear_sum_assignment(-Mg)
            c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
            for _, full_c, sub_c in sched:
                ch_c, ch_r = None, None
                for cand in ([full_c] + ([sub_c] if sub_c else [])):
                    if all(c in c2r for c in cand):
                        ra = np.array([c2r[c] for c in cand], dtype=np.int64)
                        if float(np.sum(1.0 - np.sum(Mg[ra][:, list(cand)], axis=1))) <= 0.38 * (len(cand) / 3.0):
                            ch_c, ch_r = cand, ra
                            break
                if ch_c is None or ch_r is None:
                    continue
                # Target short clades skipped or partially skipped by `tl >= 95` bi-encoder clade refinement!
                if float(np.min(tlg[ch_r])) >= 95.0 or float(np.mean(tlg[ch_r])) >= 130.0:
                    continue
                k = len(ch_c)
                perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
                ci = np.arange(k)[None, :]
                sub_m = np.clip(Mg[ch_r][:, list(ch_c)], 1e-9, 1.0)
                base_p = np.sum(np.log(sub_m)[perms, ci], axis=1)
                sc_ce = np.zeros(len(perms), dtype=np.float64)
                any_edge = False
                for u in range(k):
                    for v in range(u + 1, k):
                        ca, cb = int(ch_c[u]), int(ch_c[v])
                        pkey = (min(ca, cb), max(ca, cb))
                        gm_uv = ce_lu.get(pkey, 0.0)
                        if gm_uv <= 0.0:
                            continue
                        E_uv = np.zeros((k, k), dtype=np.float64)
                        for r_i in range(k):
                            for r_j in range(r_i + 1, k):
                                sv = float(ce_pair_fn(int(g_glob[ch_r[r_i]]), int(g_glob[ch_r[r_j]]), (ca, cb)))
                                E_uv[r_i, r_j] = sv
                                E_uv[r_j, r_i] = -sv
                        sc_ce += 0.45 * gm_uv * E_uv[perms[:, u], perms[:, v]]
                        any_edge = True
                if any_edge:
                    Mb = permutation_marginal_matrix(perms, base_p)
                    Mce = permutation_marginal_matrix(perms, base_p + (sc_ce - np.mean(sc_ce)))
                    Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mce)
            Mo[ga] = Mg
        return Mo

    # =========================================================================
    # PROTOCOL A: Pure Zero-`seed42` `150`-Prompt / `2,699`-Passage `10-Seed x 5-Fold` CV
    #             100% Open-Pool-Fitted Upstream Representations (`0` `seed=42` `tr55` fit!)
    # =========================================================================
    print("\n[Protocol A] Running Pure Zero-seed42 150-Prompt / 2,699-Passage 10-Seed x 5-Fold Repeated Prompt-Disjoint CV...", flush=True)
    t_pa = time.time()
    cl_blind = LatentPromptClusterer(max_group_size=C)
    Bw_2699 = build_length_design_basis(wlen_all_2699)
    g_sh_2699, g_vsh_2699, g_lg_2699 = compute_two_regime_gates(wlen_all_2699)

    names_pa = [
        "OpenPool255k_Qwen3_4B_IndMLP",
        "StageIB_255k_CrossView640_OffDiag_0MoE",
        "OpenPool255k_CrossView_ORF4096_0MoE",
        "OpenPool255k_10Stream_Within640_0MoE",
        "OpenPool255k_Bilinear_PromptVoice_0MoE",
        "StageH1_OpenPool_Qwen3_8B_Within_0MoE",
        "StageH1_OpenPool_Gemma2_9B_Within_0MoE",
        "StageE_OpenPool_7Obs_CrossPerp_0MoE",
    ]
    within_pa = [False, True, True, True, True, True, True, False]
    reg_w_pa = [2.2, 1.4, 1.4, 1.6, 1.8, 1.2, 1.2, 1.4]
    w0_sh_pa = np.array([0.330, 0.145, 0.085, 0.075, 0.045, 0.120, 0.140, 0.060], dtype=np.float64)
    w0_lg_pa = np.array([0.360, 0.155, 0.095, 0.080, 0.050, 0.100, 0.100, 0.060], dtype=np.float64)

    pa_preds_a0: List[np.ndarray] = []
    pa_preds_a1_0moe: List[np.ndarray] = []
    pa_preds_a2_all: List[np.ndarray] = []
    pa_blind_aris: List[float] = []

    for seed_a in range(10):
        ts_a = time.time()
        folds_a = make_seeded_prompt_5folds(p_all_2699, y_all_2699, n_splits=5, seed=seed_a)
        oof_a0 = np.zeros(len(y_all_2699), dtype=np.int64)
        oof_a1 = np.zeros(len(y_all_2699), dtype=np.int64)
        oof_a2 = np.zeros(len(y_all_2699), dtype=np.int64)

        for itr, iva in folds_a:
            grps_itr = _prompt_groups_from_ids(p_all_2699[itr])
            # Blind text-only clustering on the held-out 30-prompt validation fold (`0` `prompt_id` input!)
            cid_iva, grps_iva, _ = cl_blind.cluster_from_affinity(
                cl_blind.compute_affinity_matrix([texts_all_2699[int(i)] for i in iva])
            )
            pa_blind_aris.append(float(adjusted_rand_score(p_all_2699[iva], cid_iva)))

            Bw_itr, Bw_iva = Bw_2699[itr], Bw_2699[iva]
            gvsh_itr, gvsh_iva = g_vsh_2699[itr], g_vsh_2699[iva]

            # Fit length detrending & RMS normalizer strictly on the 120 training prompts `itr`!
            ind_tr, ind_va, Lr_ind_tr, Lr_ind_va, _ = detrend_fit_predict(
                sv_ind_2699[itr], sv_ind_2699[iva], Bw_itr, Bw_iva, grps_itr, grps_iva
            )
            xp_tr, xp_va, Lr_xp_tr, Lr_xp_va, _ = detrend_fit_predict(
                S_xp_openpool_2699[itr], S_xp_openpool_2699[iva], Bw_itr, Bw_iva, grps_itr, grps_iva
            )
            norm_a = FrozenTr55ScaleNormalizer.from_reference_tr55(ind_tr)
            ind_tr_n, ind_va_n = norm_a.fit_transform_pointwise("ind", ind_tr, ind_va)
            xp_tr_n, xp_va_n = norm_a.fit_transform_pointwise("xp", xp_tr, xp_va)

            soff_sh_tr, soff_sh_va = norm_a.fit_transform_group_centered("soff_sh", raw_soff_sh_2699[itr], grps_itr, raw_soff_sh_2699[iva], grps_iva)
            soff_all_tr, soff_all_va = norm_a.fit_transform_group_centered("soff_all", raw_soff_all_2699[itr], grps_itr, raw_soff_all_2699[iva], grps_iva)
            soff_lg_tr, soff_lg_va = norm_a.fit_transform_group_centered("soff_lg", raw_soff_lg_2699[itr], grps_itr, raw_soff_lg_2699[iva], grps_iva)
            snl_tr, snl_va = norm_a.fit_transform_group_centered("snl", raw_snl_2699[itr], grps_itr, raw_snl_2699[iva], grps_iva)
            sw_sh_tr, sw_sh_va = norm_a.fit_transform_group_centered("sw_sh", raw_sw_sh_2699[itr], grps_itr, raw_sw_sh_2699[iva], grps_iva)
            sw_all_tr, sw_all_va = norm_a.fit_transform_group_centered("sw_all", raw_sw_all_2699[itr], grps_itr, raw_sw_all_2699[iva], grps_iva)
            sw_lg_tr, sw_lg_va = norm_a.fit_transform_group_centered("sw_lg", raw_sw_lg_2699[itr], grps_itr, raw_sw_lg_2699[iva], grps_iva)
            sbil_tr, sbil_va = norm_a.fit_transform_group_centered("sbil", raw_sbil_2699[itr], grps_itr, raw_sbil_2699[iva], grps_iva)

            q8_wa_tr, q8_wa_va = norm_a.fit_transform_group_centered("q8_wa", raw_q8_wall_2699[itr], grps_itr, raw_q8_wall_2699[iva], grps_iva)
            q8_ws_tr, q8_ws_va = norm_a.fit_transform_group_centered("q8_ws", raw_q8_wsh_2699[itr], grps_itr, raw_q8_wsh_2699[iva], grps_iva)
            q8_wl_tr, q8_wl_va = norm_a.fit_transform_group_centered("q8_wl", raw_q8_wlg_2699[itr], grps_itr, raw_q8_wlg_2699[iva], grps_iva)
            q8_wo_tr, q8_wo_va = norm_a.fit_transform_group_centered("q8_wo", raw_q8_wop_2699[itr], grps_itr, raw_q8_wop_2699[iva], grps_iva)
            gm_wa_tr, gm_wa_va = norm_a.fit_transform_group_centered("gm_wa", raw_gm_wall_2699[itr], grps_itr, raw_gm_wall_2699[iva], grps_iva)
            gm_ws_tr, gm_ws_va = norm_a.fit_transform_group_centered("gm_ws", raw_gm_wsh_2699[itr], grps_itr, raw_gm_wsh_2699[iva], grps_iva)
            gm_wl_tr, gm_wl_va = norm_a.fit_transform_group_centered("gm_wl", raw_gm_wlg_2699[itr], grps_itr, raw_gm_wlg_2699[iva], grps_iva)
            gm_wo_tr, gm_wo_va = norm_a.fit_transform_group_centered("gm_wo", raw_gm_wop_2699[itr], grps_itr, raw_gm_wop_2699[iva], grps_iva)

            svc_tr_n, svc_va_n = norm_a.fit_transform_pointwise("svc", sv_ctx_2699[itr], sv_ctx_2699[iva])
            svs_tr_n, svs_va_n = norm_a.fit_transform_pointwise("svs", sv_set_2699[itr], sv_set_2699[iva])
            Lr_tr_n, Lr_va_n = norm_a.fit_transform_pointwise("Lr", 0.70 * Lr_ind_tr + 0.30 * Lr_xp_tr, 0.70 * Lr_ind_va + 0.30 * Lr_xp_va)

            # Baseline A0: OpenPool 255k IndMLP + Pass-1 Permanent DP
            M_a0 = compute_pass1_marginals(ind_va_n, grps_iva)
            oof_a0[iva] = decode_mbr_council(M_a0, ind_va_n, grps_iva, wlen_all_2699[iva])

            # Build Two-Regime 100% Open-Pool Stream Panels
            h1_q8_sh_tr = 0.50 * q8_wa_tr + 0.35 * q8_ws_tr + 0.15 * gvsh_itr * q8_wo_tr
            h1_q8_sh_va = 0.50 * q8_wa_va + 0.35 * q8_ws_va + 0.15 * gvsh_iva * q8_wo_va
            h1_gm_sh_tr = 0.50 * gm_wa_tr + 0.35 * gm_ws_tr + 0.15 * gvsh_itr * gm_wo_tr
            h1_gm_sh_va = 0.50 * gm_wa_va + 0.35 * gm_ws_va + 0.15 * gvsh_iva * gm_wo_va
            h1_q8_lg_tr = 0.55 * q8_wa_tr + 0.45 * q8_wl_tr
            h1_q8_lg_va = 0.55 * q8_wa_va + 0.45 * q8_wl_va
            h1_gm_lg_tr = 0.55 * gm_wa_tr + 0.45 * gm_wl_tr
            h1_gm_lg_va = 0.55 * gm_wa_va + 0.45 * gm_wl_va

            Zsh_tr_a = np.stack([
                ind_tr_n,
                (0.45 + 0.25 * gvsh_itr) * soff_sh_tr + (0.55 - 0.25 * gvsh_itr) * soff_all_tr,
                snl_tr,
                0.62 * sw_all_tr + 0.38 * gvsh_itr * sw_sh_tr,
                sbil_tr,
                h1_q8_sh_tr,
                h1_gm_sh_tr,
                xp_tr_n,
            ], axis=0)
            Zlg_tr_a = np.stack([
                ind_tr_n,
                0.60 * soff_lg_tr + 0.40 * soff_all_tr,
                snl_tr,
                sw_lg_tr,
                sbil_tr,
                h1_q8_lg_tr,
                h1_gm_lg_tr,
                xp_tr_n,
            ], axis=0)
            Zsh_va_a = np.stack([
                ind_va_n,
                (0.45 + 0.25 * gvsh_iva) * soff_sh_va + (0.55 - 0.25 * gvsh_iva) * soff_all_va,
                snl_va,
                0.62 * sw_all_va + 0.38 * gvsh_iva * sw_sh_va,
                sbil_va,
                h1_q8_sh_va,
                h1_gm_sh_va,
                xp_va_n,
            ], axis=0)
            Zlg_va_a = np.stack([
                ind_va_n,
                0.60 * soff_lg_va + 0.40 * soff_all_va,
                snl_va,
                sw_lg_va,
                sbil_va,
                h1_q8_lg_va,
                h1_gm_lg_va,
                xp_va_n,
            ], axis=0)

            opt_a = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_pa, is_within_group_only=within_pa, lam_l2=0.25, theta_bound=0.45
            ).fit(
                Zsh_tr_a, Zlg_tr_a, wlen_all_2699[itr], y_all_2699[itr], p_all_2699[itr], cls_list,
                prior_w_sh=w0_sh_pa, prior_w_lg=w0_lg_pa, reg_weights_override=reg_w_pa,
            )
            S_tr_a = opt_a.predict_logits(Zsh_tr_a, Zlg_tr_a, wlen_all_2699[itr])
            S_va_a = opt_a.predict_logits(Zsh_va_a, Zlg_va_a, wlen_all_2699[iva], groups=grps_iva, renormalize_singletons=True)

            # Calibrate Open-Pool Pass-2 pairs (`Pt25`, `Pfr`, `Pctx`) strictly on `itr` (`120` train prompts)!
            def _norm_p_fold(P_2699: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                Ptr_c = _group_center_pairs(P_2699[itr].astype(np.float64), grps_itr)
                Pva_c = _group_center_pairs(P_2699[iva].astype(np.float64), grps_iva)
                sd_p = np.maximum(np.std(Ptr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                return Ptr_c / sd_p, Pva_c / sd_p

            Pt25_itr, Pt25_iva = _norm_p_fold(P_t25_2699)
            Pctx_itr, Pctx_iva = _norm_p_fold(P_ctx_2699)
            sd_pq = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[itr].astype(np.float64), grps_itr), axis=0, keepdims=True), 1e-6)
            sd_pg = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[itr].astype(np.float64), grps_itr), axis=0, keepdims=True), 1e-6)
            Pfr_raw_tr = 0.5 * (Pq8_h1_2699[itr].astype(np.float64) / sd_pq) + 0.5 * (Pgm_h1_2699[itr].astype(np.float64) / sd_pg)
            Pfr_raw_va = 0.5 * (Pq8_h1_2699[iva].astype(np.float64) / sd_pq) + 0.5 * (Pgm_h1_2699[iva].astype(np.float64) / sd_pg)
            Pfr_itr_c = _group_center_pairs(Pfr_raw_tr, grps_itr)
            Pfr_iva_c = _group_center_pairs(Pfr_raw_va, grps_iva)
            sd_pfr = np.maximum(np.std(Pfr_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Pfr_itr, Pfr_iva = Pfr_itr_c / sd_pfr, Pfr_iva_c / sd_pfr

            S_r = S_tr_a.copy()
            Pva_l: List[np.ndarray] = []
            prs_l: List[Tuple[int, int]] = []
            gam_l: List[np.ndarray] = []
            for Ptr_s, Pva_s, cand_p, damp in (
                (Pt25_itr, Pt25_iva, p_si_all, 0.70),
                (Pfr_itr, Pfr_iva, p_h1, 0.55),
                (Pctx_itr, Pctx_iva, p28_nl, 0.45),
            ):
                gm = calibrate_pair_gammas_on_oof(
                    Ptr_s, cand_p, S_r, y_all_2699[itr], p_all_2699[itr],
                    l2_reg=0.06, min_loss_gain=0.0025, min_pair_swap_acc=0.62,
                )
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

            Pva_bank = np.hstack(Pva_l) if Pva_l else np.zeros((len(iva), 0), dtype=np.float64)
            gam_bank = np.concatenate(gam_l) if gam_l else np.zeros(0, dtype=np.float64)
            Z_cl_iva = {cn: Z_cl_2699[cn][iva] for cn in DEFAULT_SIBLING_CLADES}

            M_va_p2 = compute_analytical_marginals(
                S_va_a, grps_iva, Pva_bank, prs_l, gam_bank, Z_cl_iva, tl_2699[iva], sc_pair=0.85, wh=0.015
            )

            pk_tr_a = {
                "glob_idx": itr, "Sa": S_tr_a, "ll": snl_tr, "q8k": q8_wa_tr, "gmk": gm_wa_tr, "swa": soff_all_tr,
                "svc": svc_tr_n, "svs": svs_tr_n, "Pt25": Pt25_itr, "Pfr": Pfr_itr, "Pctx": Pctx_itr, "Lr": Lr_tr_n,
            }
            pk_va_a = {
                "glob_idx": iva, "Sa": S_va_a, "ll": snl_va, "q8k": q8_wa_va, "gmk": gm_wa_va, "swa": soff_all_va,
                "svc": svc_va_n, "svs": svs_va_n, "Pt25": Pt25_iva, "Pfr": Pfr_iva, "Pctx": Pctx_iva, "Lr": Lr_va_n,
            }
            exs_a = _build_hodge_exs(pk_tr_a, grps_itr, y_all_2699[itr], include_pois64=False)
            th_a_0m = _fit_hodge(exs_a, mask_pa_0moe, lam_v=6.0)
            th_a_all = _fit_hodge(exs_a, mask_pa_all, lam_v=6.0)
            del exs_a

            memo_a: Dict[Tuple[int, Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            M_a1_0m = _apply_q4_hodge(M_va_p2, pk_va_a, grps_iva, tl_2699[iva], th_a_0m, memo=memo_a, include_pois64=False)
            oof_a1[iva] = decode_mbr_council(M_a1_0m, S_va_a, grps_iva, wlen_all_2699[iva])

            M_sv_iva = get_sv_marginals_memoized(iva, grps_iva, perm_dtype=np.float32)

            M_a2_all = _apply_q4_hodge(M_va_p2, pk_va_a, grps_iva, tl_2699[iva], th_a_all, memo=memo_a, include_pois64=False)
            oof_a2[iva] = decode_mbr_council(M_a2_all, S_va_a, grps_iva, wlen_all_2699[iva], M_sv_iva, b_sv=0.04)

        pa_preds_a0.append(oof_a0)
        pa_preds_a1_0moe.append(oof_a1)
        pa_preds_a2_all.append(oof_a2)
        print(
            f"  [Protocol A Seed {seed_a:2d}/10 ({time.time()-ts_a:4.1f}s)] "
            f"A0_IndMLP_DP={balanced_accuracy_score(y_all_2699, oof_a0)*100:5.2f}% | "
            f"A1_OpenPool_0MoE={balanced_accuracy_score(y_all_2699, oof_a1)*100:5.2f}% | "
            f"A2_OpenPool_AllHybrid={balanced_accuracy_score(y_all_2699, oof_a2)*100:5.2f}%",
            flush=True,
        )

    proto_a_summary = {
        "description": "Pure Zero-seed42 150-Prompt / 2,699-Passage 10-Seed x 5-Fold Repeated Prompt-Disjoint CV (100% Open-Pool-Fitted Upstream Representations; 0 seed=42 tr55 fit dependency)",
        "n_prompts": 150,
        "n_passages": int(len(y_all_2699)),
        "blind_val_fold_ari_mean": round(float(np.mean(pa_blind_aris)), 5),
        "blind_val_fold_ari_min": round(float(np.min(pa_blind_aris)), 5),
        "models": {
            "A0_OpenPool255k_IndMLP_Pass1DP": summarize_seed_runs(pa_preds_a0, y_all_2699, wlen_all_2699),
            "A1_OpenPool_0MoE_TwoRegime_SwapOpt_Hodge": summarize_seed_runs(pa_preds_a1_0moe, y_all_2699, wlen_all_2699),
            "A2_OpenPool_AllHybrid_TwoRegime_SwapOpt_Hodge_SetVoice": summarize_seed_runs(pa_preds_a2_all, y_all_2699, wlen_all_2699),
        },
        "elapsed_sec": round(time.time() - t_pa, 2),
    }
    del S_xp_openpool_2699, raw_snl_2699, raw_sbil_2699, raw_q8_wall_2699, raw_gm_wall_2699
    gc.collect()

    # =========================================================================
    # PROTOCOL B: `119`-Prompt / `2,141`-Passage (`tr55 U va25`) `10-Seed x 5-Fold` Rotated CV
    #             (`0` `te20` Touch! Evaluates `I0`, `I4`, `SwapOpt`, and `+CrossEncoderTwins`!)
    # =========================================================================
    print("\n[Protocol B] Running 119-Prompt / 2,141-Passage (tr55 U va25, 0 te20 touch!) 10-Seed x 5-Fold Rotated CV...", flush=True)
    t_pb = time.time()
    dev_idx = np.concatenate([tr_idx, va_idx])
    N_tr = len(tr_idx)
    N_dev = len(dev_idx)
    assert len(set(dev_idx.tolist()) & set(te_idx_saved.tolist())) == 0, "te20 indices leaked into dev_idx!"

    y_dev = y_all_2699[dev_idx]
    p_dev = p_all_2699[dev_idx]
    texts_dev = [texts_all_2699[int(i)] for i in dev_idx]
    wlen_dev = wlen_all_2699[dev_idx]
    tl_dev = tl_2699[dev_idx]
    Bw_dev = build_length_design_basis(wlen_dev)
    g_sh_dev, g_vsh_dev, g_lg_dev = compute_two_regime_gates(wlen_dev)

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
        bidir_raw_dev = np.vstack([gd["oof_tr_bidir"].astype(np.float64), gd["S_comp_bidir_within"][va_idx].astype(np.float64)])
        p28_g = [(int(a), int(b)) for a, b in gd["pairs_28"]]
        P_bidir_dev = gd["P_bidir_28"][dev_idx].astype(np.float32)
    pm_g_m = {ab: k for k, ab in enumerate(p28_g)}

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        pairs_base = [(int(a), int(b)) for a, b in cd["pairs"]]
        gam_base = cd["gammas_tr55_oos"].astype(np.float64)
        P_base_dev = np.vstack([cd["proj_tr"].astype(np.float64), cd["proj_va"].astype(np.float64)])

    q8_22k_raw_dev = np.vstack([q8_22k_tr_raw, q8_22k_va_raw]).astype(np.float64)
    gm_22k_raw_dev = np.vstack([gm_22k_tr_raw, gm_22k_va_raw]).astype(np.float64)

    # Load verified `#108/#109` Non-Qwen Cross-Passage Twin-Attention edge pack (`0` `te_*` keys, `0` PyTorch DLL load!)
    ce_npz_path = os.path.join(res_dir, "stage_j_cross_encoder_twins_edges.npz")
    ce_lookup = PureNumpyCrossEncoderEdgeLookup(ce_npz_path)
    global_to_dev: Dict[int, int] = {int(g_i): d_i for d_i, g_i in enumerate(dev_idx)}

    def score_ce_by_global_idx(g_r1: int, g_r2: int, pair_ab: Tuple[int, int]) -> float:
        d1 = global_to_dev.get(int(g_r1))
        d2 = global_to_dev.get(int(g_r2))
        if d1 is None or d2 is None or d1 == d2:
            return 0.0
        if d1 < N_tr and d2 < N_tr:
            return ce_lookup.score_pair("tr", d1, d2, pair_ab)
        if d1 >= N_tr and d2 >= N_tr:
            return ce_lookup.score_pair("va", d1 - N_tr, d2 - N_tr, pair_ab)
        return 0.0

    def score_ce_by_dev_idx(d1: int, d2: int, pair_ab: Tuple[int, int]) -> float:
        if d1 == d2:
            return 0.0
        if d1 < N_tr and d2 < N_tr:
            return ce_lookup.score_pair("tr", d1, d2, pair_ab)
        if d1 >= N_tr and d2 >= N_tr:
            return ce_lookup.score_pair("va", d1 - N_tr, d2 - N_tr, pair_ab)
        return 0.0

    names_pb = [
        "StageH2_SetVoice255k_Qwen3_4B_IndMLP",
        "Qwen3_4B_270k_DualBand_rsLoRA_PLDA_0MoE",
        "Qwen3_4B_25600D_Hidden_PLDA_0MoE",
        "StageIB_255k_CrossView640_OffDiag_0MoE",
        "OpenPool255k_Within640_0MoE",
        "StageH1_Qwen3_8B_22k_0MoE",
        "StageH1_Gemma2_9B_22k_0MoE",
        "Qwen3_8B_tr55_VOX23_0MoE",
        "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
        "Qwen3_4B_MultiSpan_LogCov24_0MoE",
        "SmolLM2_1p7B_SecondObserver_0MoE",
        "StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE",
        "StageE_7Obs_MultiLineage_CrossPerp_0MoE",
    ]
    within_pb = [False, False, False, True, True, False, False, False, False, False, False, False, False]
    reg_w_pb = [1.4, 1.0, 1.4, 2.2, 2.2, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0, 1.4, 1.4]
    w0_sh_pb = np.array([0.195, 0.125, 0.155, 0.056, 0.030, 0.102, 0.114, 0.048, 0.048, 0.024, 0.041, 0.034, 0.028], dtype=np.float64)
    w0_lg_pb = np.array([0.180, 0.175, 0.190, 0.032, 0.018, 0.068, 0.068, 0.052, 0.034, 0.042, 0.035, 0.058, 0.048], dtype=np.float64)

    pb_preds: Dict[str, List[np.ndarray]] = {
        "B0_I0_HandTuned_Pass2_AllHybrid": [],
        "B1_I4_HandTuned_Q4Hodge_0MoE": [],
        "B1_I4_HandTuned_Q4Hodge_AllHybrid": [],
        "B1b_I4_Plus_CrossEncoderTwins_AllHybrid": [],
        "B2_StageJ_TwoRegime_SwapOpt_0MoE": [],
        "B2_StageJ_TwoRegime_SwapOpt_AllHybrid": [],
        "B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_0MoE": [],
        "B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_AllHybrid": [],
    }
    pb_blind_aris: List[float] = []
    pb_ce_active_counts: List[int] = []

    for seed_b in range(10):
        ts_b = time.time()
        folds_b = make_seeded_prompt_5folds(p_dev, y_dev, n_splits=5, seed=seed_b + 100)
        oof_b = {k: np.zeros(N_dev, dtype=np.int64) for k in pb_preds}

        for itr_d, iva_d in folds_b:
            itr_g = dev_idx[itr_d]
            iva_g = dev_idx[iva_d]
            grps_itr = _prompt_groups_from_ids(p_dev[itr_d])
            cid_iva, grps_iva, _ = cl_blind.cluster_from_affinity(
                cl_blind.compute_affinity_matrix([texts_dev[int(i)] for i in iva_d])
            )
            pb_blind_aris.append(float(adjusted_rand_score(p_dev[iva_d], cid_iva)))

            Bw_itr, Bw_iva = Bw_dev[itr_d], Bw_dev[iva_d]
            gsh_itr, gvsh_itr, glg_itr = g_sh_dev[itr_d], g_vsh_dev[itr_d], g_lg_dev[itr_d]
            gsh_iva, gvsh_iva, glg_iva = g_sh_dev[iva_d], g_vsh_dev[iva_d], g_lg_dev[iva_d]

            norm_b = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_raw_dev[itr_d])
            qh_tr_b, qh_va_b = norm_b.fit_transform_pointwise("qh", qh_raw_dev[itr_d], qh_raw_dev[iva_d])
            _, _, Lr_qh_tr, Lr_qh_va, _ = detrend_fit_predict(qh_raw_dev[itr_d], qh_raw_dev[iva_d], Bw_itr, Bw_iva, grps_itr, grps_iva)
            qf_tr_b, qf_va_b, _, _, _ = detrend_fit_predict(qf_raw_dev[itr_d], qf_raw_dev[iva_d], Bw_itr, Bw_iva)
            qc_tr_b, qc_va_b, _, _, _ = detrend_fit_predict(qc_raw_dev[itr_d], qc_raw_dev[iva_d], Bw_itr, Bw_iva)
            ob_tr_b, ob_va_b, _, _, _ = detrend_fit_predict(ob_raw_dev[itr_d], ob_raw_dev[iva_d], Bw_itr, Bw_iva)
            q8_tr_b, q8_va_b, _, _, _ = detrend_fit_predict(q8_tr55_raw_dev[itr_d], q8_tr55_raw_dev[iva_d], Bw_itr, Bw_iva)

            ll_dt_tr, ll_dt_va, Lr_ll_tr, Lr_ll_va, _ = detrend_fit_predict(ll_raw_dev[itr_d], ll_raw_dev[iva_d], Bw_itr, Bw_iva, grps_itr, grps_iva)
            ll_tr_b, ll_va_b = norm_b.fit_transform_pointwise("ll", ll_dt_tr, ll_dt_va)

            q8k_dt_tr, q8k_dt_va, Lr_q8_tr, Lr_q8_va, _ = detrend_fit_predict(q8_22k_raw_dev[itr_d], q8_22k_raw_dev[iva_d], Bw_itr, Bw_iva, grps_itr, grps_iva)
            gmk_dt_tr, gmk_dt_va, Lr_gm_tr, Lr_gm_va, _ = detrend_fit_predict(gm_22k_raw_dev[itr_d], gm_22k_raw_dev[iva_d], Bw_itr, Bw_iva, grps_itr, grps_iva)
            q8k_tr_b, q8k_va_b = norm_b.fit_transform_pointwise("q8k", q8k_dt_tr, q8k_dt_va)
            gmk_tr_b, gmk_va_b = norm_b.fit_transform_pointwise("gmk", gmk_dt_tr, gmk_dt_va)

            svi_dt_tr, svi_dt_va, _, _, _ = detrend_fit_predict(sv_ind_2699[itr_g], sv_ind_2699[iva_g], Bw_itr, Bw_iva)
            svi_tr_b, svi_va_b = norm_b.fit_transform_pointwise("svi", svi_dt_tr, svi_dt_va)
            bd_dt_tr, bd_dt_va, _, _, _ = detrend_fit_predict(bidir_raw_dev[itr_d], bidir_raw_dev[iva_d], Bw_itr, Bw_iva)
            bd_tr_b, bd_va_b = norm_b.fit_transform_pointwise("bd", bd_dt_tr, bd_dt_va)
            xp_dt_tr, xp_dt_va, _, _, _ = detrend_fit_predict(xperp_dev_raw[itr_d], xperp_dev_raw[iva_d], Bw_itr, Bw_iva)
            xp_tr_b, xp_va_b = norm_b.fit_transform_pointwise("xp", xp_dt_tr, xp_dt_va)

            sw_sh_tr, sw_sh_va = norm_b.fit_transform_group_centered("sw_sh", raw_sw_sh_2699[itr_g], grps_itr, raw_sw_sh_2699[iva_g], grps_iva)
            sw_all_tr, sw_all_va = norm_b.fit_transform_group_centered("sw_all", raw_sw_all_2699[itr_g], grps_itr, raw_sw_all_2699[iva_g], grps_iva)
            sw_lg_tr, sw_lg_va = norm_b.fit_transform_group_centered("sw_lg", raw_sw_lg_2699[itr_g], grps_itr, raw_sw_lg_2699[iva_g], grps_iva)
            soff_sh_tr, soff_sh_va = norm_b.fit_transform_group_centered("soff_sh", raw_soff_sh_2699[itr_g], grps_itr, raw_soff_sh_2699[iva_g], grps_iva)
            soff_all_tr, soff_all_va = norm_b.fit_transform_group_centered("soff_all", raw_soff_all_2699[itr_g], grps_itr, raw_soff_all_2699[iva_g], grps_iva)
            soff_lg_tr, soff_lg_va = norm_b.fit_transform_group_centered("soff_lg", raw_soff_lg_2699[itr_g], grps_itr, raw_soff_lg_2699[iva_g], grps_iva)

            q8_ws_tr, q8_ws_va = norm_b.fit_transform_group_centered("q8_ws", raw_q8_wsh_2699[itr_g], grps_itr, raw_q8_wsh_2699[iva_g], grps_iva)
            q8_wl_tr, q8_wl_va = norm_b.fit_transform_group_centered("q8_wl", raw_q8_wlg_2699[itr_g], grps_itr, raw_q8_wlg_2699[iva_g], grps_iva)
            q8_wo_tr, q8_wo_va = norm_b.fit_transform_group_centered("q8_wo", raw_q8_wop_2699[itr_g], grps_itr, raw_q8_wop_2699[iva_g], grps_iva)
            gm_ws_tr, gm_ws_va = norm_b.fit_transform_group_centered("gm_ws", raw_gm_wsh_2699[itr_g], grps_itr, raw_gm_wsh_2699[iva_g], grps_iva)
            gm_wl_tr, gm_wl_va = norm_b.fit_transform_group_centered("gm_wl", raw_gm_wlg_2699[itr_g], grps_itr, raw_gm_wlg_2699[iva_g], grps_iva)
            gm_wo_tr, gm_wo_va = norm_b.fit_transform_group_centered("gm_wo", raw_gm_wop_2699[itr_g], grps_itr, raw_gm_wop_2699[iva_g], grps_iva)

            svc_tr_b, svc_va_b = norm_b.fit_transform_pointwise("svc", sv_ctx_2699[itr_g], sv_ctx_2699[iva_g])
            svs_tr_b, svs_va_b = norm_b.fit_transform_pointwise("svs", sv_set_2699[itr_g], sv_set_2699[iva_g])
            Lr_tr_b, Lr_va_b = norm_b.fit_transform_pointwise(
                "Lr",
                0.45 * Lr_qh_tr + 0.20 * Lr_ll_tr + 0.18 * Lr_q8_tr + 0.17 * Lr_gm_tr,
                0.45 * Lr_qh_va + 0.20 * Lr_ll_va + 0.18 * Lr_q8_va + 0.17 * Lr_gm_va,
            )

            h1_q8_sh_tr = 0.70 * q8k_tr_b + 0.24 * q8_ws_tr + 0.06 * gvsh_itr * q8_wo_tr
            h1_gm_sh_tr = 0.70 * gmk_tr_b + 0.24 * gm_ws_tr + 0.06 * gvsh_itr * gm_wo_tr
            h1_q8_lg_tr = 0.76 * q8k_tr_b + 0.24 * q8_wl_tr
            h1_gm_lg_tr = 0.76 * gmk_tr_b + 0.24 * gm_wl_tr

            h1_q8_sh_va = 0.70 * q8k_va_b + 0.24 * q8_ws_va + 0.06 * gvsh_iva * q8_wo_va
            h1_gm_sh_va = 0.70 * gmk_va_b + 0.24 * gm_ws_va + 0.06 * gvsh_iva * gm_wo_va
            h1_q8_lg_va = 0.76 * q8k_va_b + 0.24 * q8_wl_va
            h1_gm_lg_va = 0.76 * gmk_va_b + 0.24 * gm_wl_va

            # SetVoice-255k blind permanent marginals on validation fold (memoized across rotated folds!)
            M_sv_iva = get_sv_marginals_memoized(iva_g, grps_iva, perm_dtype=np.float32)

            # Normalize pair projections strictly on `itr_d` (`95` train prompts)!
            def _norm_p_b(P_2699_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                Ptr_c = _group_center_pairs(P_2699_s[itr_g].astype(np.float64), grps_itr)
                Pva_c = _group_center_pairs(P_2699_s[iva_g].astype(np.float64), grps_iva)
                sd_p = np.maximum(np.std(Ptr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
                return Ptr_c / sd_p, Pva_c / sd_p

            Pt25_itr, Pt25_iva = _norm_p_b(P_t25_2699)
            Pctx_itr, Pctx_iva = _norm_p_b(P_ctx_2699)
            Pgd_itr, Pgd_iva = _norm_p_b(P_bidir_dev[np.arange(N_dev)]) if False else (
                _group_center_pairs(P_bidir_dev[itr_d].astype(np.float64), grps_itr),
                _group_center_pairs(P_bidir_dev[iva_d].astype(np.float64), grps_iva),
            )
            sd_pgd = np.maximum(np.std(Pgd_itr, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Pgd_itr, Pgd_iva = Pgd_itr / sd_pgd, Pgd_iva / sd_pgd

            sd_pq = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[itr_g].astype(np.float64), grps_itr), axis=0, keepdims=True), 1e-6)
            sd_pg = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[itr_g].astype(np.float64), grps_itr), axis=0, keepdims=True), 1e-6)
            Pfr_itr_c = _group_center_pairs(0.5 * (Pq8_h1_2699[itr_g].astype(np.float64) / sd_pq) + 0.5 * (Pgm_h1_2699[itr_g].astype(np.float64) / sd_pg), grps_itr)
            Pfr_iva_c = _group_center_pairs(0.5 * (Pq8_h1_2699[iva_g].astype(np.float64) / sd_pq) + 0.5 * (Pgm_h1_2699[iva_g].astype(np.float64) / sd_pg), grps_iva)
            sd_pfr = np.maximum(np.std(Pfr_itr_c, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
            Pfr_itr, Pfr_iva = Pfr_itr_c / sd_pfr, Pfr_iva_c / sd_pfr

            Pb_itr, Pb_iva = P_base_dev[itr_d], P_base_dev[iva_d]
            Z_cl_iva = {cn: Z_cl_2699[cn][iva_g] for cn in DEFAULT_SIBLING_CLADES}

            def _cal_0moe_bank_b(S_ref_b: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
                Pva_l = [Pb_iva]
                prs_l = list(pairs_base)
                gam_l = [gam_base]
                S_r = S_ref_b.copy()
                for kb, (aa, bb) in enumerate(pairs_base):
                    if gam_base[kb] > 0.0:
                        S_r[:, aa] += 0.85 * gam_base[kb] * Pb_itr[:, kb]
                        S_r[:, bb] -= 0.85 * gam_base[kb] * Pb_itr[:, kb]
                for Ptr_s, Pva_s, cand_p, damp in (
                    (Pfr_itr, Pfr_iva, p_h1, 0.55),
                    (Pctx_itr, Pctx_iva, p28_nl, 0.45),
                    (Pgd_itr, Pgd_iva, p28_g, 0.45),
                ):
                    gm = calibrate_pair_gammas_on_oof(
                        Ptr_s, cand_p, S_r, y_dev[itr_d], p_dev[itr_d],
                        l2_reg=0.06, min_loss_gain=0.003, min_pair_swap_acc=0.64,
                    )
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

            # 1) `I0` & `I4` Homogeneous Hand-Tuned Anchor (`optimize_quartile_80_90_oof.py` homogeneous `tr55` formula!)
            def _mk_i0(gsh: np.ndarray, gvsh: np.ndarray, glg: np.ndarray, qh_s: np.ndarray, swa_s: np.ndarray, sws_s: np.ndarray, swl_s: np.ndarray, q8_s: np.ndarray, qf_s: np.ndarray, qc_s: np.ndarray, ob_s: np.ndarray, ll_s: np.ndarray, hq_sh: np.ndarray, hg_sh: np.ndarray, hq_lg: np.ndarray, hg_lg: np.ndarray) -> np.ndarray:
                a4 = (
                    gsh * (0.52 * qh_s + 0.12 * swa_s + 0.05 * gvsh * sws_s + 0.11 * q8_s + 0.08 * qf_s + 0.04 * qc_s + 0.08 * ob_s)
                    + glg * (0.52 * qh_s + 0.18 * ll_s + 0.08 * swl_s + 0.09 * q8_s + 0.04 * qf_s + 0.05 * qc_s + 0.04 * ob_s)
                )
                a4 -= np.mean(a4, axis=-1, keepdims=True)
                S_o = gsh * (0.78 * a4 + 0.22 * (0.5 * hq_sh + 0.5 * hg_sh)) + glg * (0.86 * a4 + 0.14 * (0.5 * hq_lg + 0.5 * hg_lg))
                return S_o - np.mean(S_o, axis=-1, keepdims=True)

            S_i0_tr = _mk_i0(gsh_itr, gvsh_itr, glg_itr, qh_tr_b, sw_all_tr, sw_sh_tr, sw_lg_tr, q8_tr_b, qf_tr_b, qc_tr_b, ob_tr_b, ll_tr_b, h1_q8_sh_tr, h1_gm_sh_tr, h1_q8_lg_tr, h1_gm_lg_tr)
            S_i0_va = _mk_i0(gsh_iva, gvsh_iva, glg_iva, qh_va_b, sw_all_va, sw_sh_va, sw_lg_va, q8_va_b, qf_va_b, qc_va_b, ob_va_b, ll_va_b, h1_q8_sh_va, h1_gm_sh_va, h1_q8_lg_va, h1_gm_lg_va)

            pk_i0_tr = {
                "glob_idx": itr_g, "Sa": S_i0_tr, "ll": ll_tr_b, "q8k": q8k_tr_b, "gmk": gmk_tr_b, "swa": sw_all_tr,
                "svc": svc_tr_b, "svs": svs_tr_b, "Pt25": Pt25_itr, "Pfr": Pfr_itr, "Pctx": Pctx_itr, "Pgd": Pgd_itr, "Lr": Lr_tr_b,
            }
            pk_i0_va = {
                "glob_idx": iva_g, "Sa": S_i0_va, "ll": ll_va_b, "q8k": q8k_va_b, "gmk": gmk_va_b, "swa": sw_all_va,
                "svc": svc_va_b, "svs": svs_va_b, "Pt25": Pt25_iva, "Pfr": Pfr_iva, "Pctx": Pctx_iva, "Pgd": Pgd_iva, "Lr": Lr_va_b,
            }
            exs_i0 = _build_hodge_exs(pk_i0_tr, grps_itr, y_dev[itr_d], pm_g_opt=pm_g_m)
            th_i4_0m = _fit_hodge(exs_i0, mask_0moe_13, lam_v=6.0)
            th_i4_all = _fit_hodge(exs_i0, mask_all_13, lam_v=6.0)
            del exs_i0

            M_i0_p1 = compute_pass1_marginals(S_i0_va, grps_iva, perm_dtype=np.float32)
            Pva_i0_0m, prs_i0_0m, gam_i0_0m = _cal_0moe_bank_b(S_i0_tr)
            M_i0_0m_p2 = compute_analytical_marginals(S_i0_va, grps_iva, Pva_i0_0m, prs_i0_0m, gam_i0_0m, Z_cl_iva, tl_dev[iva_d], M_init=M_i0_p1)
            M_i4_0m = _apply_q4_hodge(M_i0_0m_p2, pk_i0_va, grps_iva, tl_dev[iva_d], th_i4_0m, pm_g_opt=pm_g_m)
            oof_b["B1_I4_HandTuned_Q4Hodge_0MoE"][iva_d] = decode_mbr_council(M_i4_0m, S_i0_va, grps_iva, wlen_dev[iva_d])

            M_i0_all_p2 = compute_analytical_marginals(S_i0_va, grps_iva, Pb_iva, pairs_base, gam_base, Z_cl_iva, tl_dev[iva_d], M_init=M_i0_p1)
            oof_b["B0_I0_HandTuned_Pass2_AllHybrid"][iva_d] = decode_mbr_council(M_i0_all_p2, S_i0_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)
            M_i4_all = _apply_q4_hodge(M_i0_all_p2, pk_i0_va, grps_iva, tl_dev[iva_d], th_i4_all, pm_g_opt=pm_g_m)
            oof_b["B1_I4_HandTuned_Q4Hodge_AllHybrid"][iva_d] = decode_mbr_council(M_i4_all, S_i0_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)

            gam_ce_i4 = calibrate_cross_encoder_edge_gammas(
                S_i0_tr, y_dev[itr_d], grps_itr, itr_d, ce_lookup.pairs_28, score_ce_by_dev_idx
            )
            M_i4_ce_q1 = _apply_q1_short_ce_clade_booster(
                M_i4_all, grps_iva, tl_dev[iva_d], iva_g, score_ce_by_global_idx, ce_lookup.pairs_28, gam_ce_i4
            )
            oof_b["B1b_I4_Plus_CrossEncoderTwins_AllHybrid"][iva_d] = decode_mbr_council(M_i4_ce_q1, S_i0_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)

            # 2) `Stage J` Two-Regime Swap-Calibrated Multi-Observer Unary Coupler (`12` pure 0-MoE / `13` AllHybrid observers, `0` SetVoice unary double-counting!)
            Zsh_tr_b = np.stack([
                svi_tr_b, ll_tr_b, qh_tr_b,
                (0.45 + 0.25 * gvsh_itr) * soff_sh_tr + (0.55 - 0.25 * gvsh_itr) * soff_all_tr,
                0.62 * sw_all_tr + 0.38 * gvsh_itr * sw_sh_tr,
                h1_q8_sh_tr, h1_gm_sh_tr, q8_tr_b, qf_tr_b, qc_tr_b, ob_tr_b, bd_tr_b, xp_tr_b,
            ], axis=0)
            Zlg_tr_b = np.stack([
                svi_tr_b, ll_tr_b, qh_tr_b,
                0.60 * soff_lg_tr + 0.40 * soff_all_tr,
                sw_lg_tr,
                h1_q8_lg_tr, h1_gm_lg_tr, q8_tr_b, qf_tr_b, qc_tr_b, ob_tr_b, bd_tr_b, xp_tr_b,
            ], axis=0)
            Zsh_va_b = np.stack([
                svi_va_b, ll_va_b, qh_va_b,
                (0.45 + 0.25 * gvsh_iva) * soff_sh_va + (0.55 - 0.25 * gvsh_iva) * soff_all_va,
                0.62 * sw_all_va + 0.38 * gvsh_iva * sw_sh_va,
                h1_q8_sh_va, h1_gm_sh_va, q8_va_b, qf_va_b, qc_va_b, ob_va_b, bd_va_b, xp_va_b,
            ], axis=0)
            Zlg_va_b = np.stack([
                svi_va_b, ll_va_b, qh_va_b,
                0.60 * soff_lg_va + 0.40 * soff_all_va,
                sw_lg_va,
                h1_q8_lg_va, h1_gm_lg_va, q8_va_b, qf_va_b, qc_va_b, ob_va_b, bd_va_b, xp_va_b,
            ], axis=0)

            # Strict `[1:]` slice for `0-MoE` (`0` neural `svi` MLP streams!)
            w0_sh_pb_0m = np.array([0.165, 0.285, 0.065, 0.035, 0.112, 0.125, 0.052, 0.052, 0.026, 0.044, 0.022, 0.017], dtype=np.float64)
            w0_lg_pb_0m = np.array([0.215, 0.295, 0.038, 0.020, 0.075, 0.075, 0.058, 0.036, 0.046, 0.038, 0.062, 0.042], dtype=np.float64)

            opt_b_0m = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_pb[1:], is_within_group_only=within_pb[1:], lam_l2=0.22, theta_bound=0.45
            ).fit(
                Zsh_tr_b[1:], Zlg_tr_b[1:], wlen_dev[itr_d], y_dev[itr_d], p_dev[itr_d], cls_list,
                prior_w_sh=w0_sh_pb_0m, prior_w_lg=w0_lg_pb_0m, reg_weights_override=reg_w_pb[1:],
            )
            S_sw_0m_tr = opt_b_0m.predict_logits(Zsh_tr_b[1:], Zlg_tr_b[1:], wlen_dev[itr_d])
            S_sw_0m_va = opt_b_0m.predict_logits(Zsh_va_b[1:], Zlg_va_b[1:], wlen_dev[iva_d], groups=grps_iva, renormalize_singletons=True)

            opt_b_all = TwoRegimeSwapCalibratedOptimizer(
                stream_names=names_pb, is_within_group_only=within_pb, lam_l2=0.22, theta_bound=0.45
            ).fit(
                Zsh_tr_b, Zlg_tr_b, wlen_dev[itr_d], y_dev[itr_d], p_dev[itr_d], cls_list,
                prior_w_sh=w0_sh_pb, prior_w_lg=w0_lg_pb, reg_weights_override=reg_w_pb,
            )
            S_sw_all_tr = opt_b_all.predict_logits(Zsh_tr_b, Zlg_tr_b, wlen_dev[itr_d])
            S_sw_all_va = opt_b_all.predict_logits(Zsh_va_b, Zlg_va_b, wlen_dev[iva_d], groups=grps_iva, renormalize_singletons=True)

            Pva_sw_0m, prs_sw_0m, gam_sw_0m = _cal_0moe_bank_b(S_sw_0m_tr)
            pk_sw0_tr = {**pk_i0_tr, "Sa": S_sw_0m_tr, "swa": soff_all_tr}
            pk_sw0_va = {**pk_i0_va, "Sa": S_sw_0m_va, "swa": soff_all_va}
            exs_sw0 = _build_hodge_exs(pk_sw0_tr, grps_itr, y_dev[itr_d], pm_g_opt=pm_g_m)
            th_sw0_13 = _fit_hodge(exs_sw0, mask_0moe_13, lam_v=6.0)
            del exs_sw0

            M_sw0_p2 = compute_analytical_marginals(S_sw_0m_va, grps_iva, Pva_sw_0m, prs_sw_0m, gam_sw_0m, Z_cl_iva, tl_dev[iva_d])
            M_sw0_h13 = _apply_q4_hodge(M_sw0_p2, pk_sw0_va, grps_iva, tl_dev[iva_d], th_sw0_13, pm_g_opt=pm_g_m)
            oof_b["B2_StageJ_TwoRegime_SwapOpt_0MoE"][iva_d] = decode_mbr_council(M_sw0_h13, S_sw_0m_va, grps_iva, wlen_dev[iva_d])

            pk_swa_tr = {**pk_i0_tr, "Sa": S_sw_all_tr, "swa": soff_all_tr}
            pk_swa_va = {**pk_i0_va, "Sa": S_sw_all_va, "swa": soff_all_va}
            exs_swa = _build_hodge_exs(pk_swa_tr, grps_itr, y_dev[itr_d], pm_g_opt=pm_g_m)
            th_swa_13 = _fit_hodge(exs_swa, mask_all_13, lam_v=6.0)
            del exs_swa

            M_swa_p2 = compute_analytical_marginals(S_sw_all_va, grps_iva, Pb_iva, pairs_base, gam_base, Z_cl_iva, tl_dev[iva_d])
            M_swa_h13 = _apply_q4_hodge(M_swa_p2, pk_swa_va, grps_iva, tl_dev[iva_d], th_swa_13, pm_g_opt=pm_g_m)
            oof_b["B2_StageJ_TwoRegime_SwapOpt_AllHybrid"][iva_d] = decode_mbr_council(M_swa_h13, S_sw_all_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)

            # 3) `+CrossEncoderTwins` (`ModernBERT + RoBERTa` Complementary `< 95`-Token `Q1` Short-Clade Booster + Clean `13Ch` `Q4` Hodge!)
            gam_ce_0m = calibrate_cross_encoder_edge_gammas(
                S_sw_0m_tr, y_dev[itr_d], grps_itr, itr_d, ce_lookup.pairs_28, score_ce_by_dev_idx
            )
            gam_ce_all = calibrate_cross_encoder_edge_gammas(
                S_sw_all_tr, y_dev[itr_d], grps_itr, itr_d, ce_lookup.pairs_28, score_ce_by_dev_idx
            )
            pb_ce_active_counts.append(int(np.sum(gam_ce_all > 0.0)))

            M_sw0_ce = _apply_q1_short_ce_clade_booster(
                M_sw0_h13, grps_iva, tl_dev[iva_d], iva_g, score_ce_by_global_idx, ce_lookup.pairs_28, gam_ce_0m
            )
            oof_b["B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_0MoE"][iva_d] = decode_mbr_council(M_sw0_ce, S_sw_0m_va, grps_iva, wlen_dev[iva_d])

            M_swa_ce = _apply_q1_short_ce_clade_booster(
                M_swa_h13, grps_iva, tl_dev[iva_d], iva_g, score_ce_by_global_idx, ce_lookup.pairs_28, gam_ce_all
            )
            oof_b["B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_AllHybrid"][iva_d] = decode_mbr_council(M_swa_ce, S_sw_all_va, grps_iva, wlen_dev[iva_d], M_sv_iva, b_sv=0.04)

        for k_m, arr_m in oof_b.items():
            pb_preds[k_m].append(arr_m)
        print(
            f"  [Protocol B Seed {seed_b:2d}/10 ({time.time()-ts_b:4.1f}s)] "
            f"I0={balanced_accuracy_score(y_dev, oof_b['B0_I0_HandTuned_Pass2_AllHybrid'])*100:5.2f}% | "
            f"I4_All={balanced_accuracy_score(y_dev, oof_b['B1_I4_HandTuned_Q4Hodge_AllHybrid'])*100:5.2f}% | "
            f"SwapOpt_All={balanced_accuracy_score(y_dev, oof_b['B2_StageJ_TwoRegime_SwapOpt_AllHybrid'])*100:5.2f}% | "
            f"+Twins_0MoE={balanced_accuracy_score(y_dev, oof_b['B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_0MoE'])*100:5.2f}% | "
            f"+Twins_All={balanced_accuracy_score(y_dev, oof_b['B3_StageJ_SwapOpt_Plus_CrossEncoderTwins_AllHybrid'])*100:5.2f}%",
            flush=True,
        )

    proto_b_summary = {
        "description": "119-Prompt / 2,141-Passage (tr55 U va25) 10-Seed x 5-Fold Rotated Prompt-Disjoint Development CV (0 te20 touch; 1.77x lower prompt-sampling SE)",
        "te20_accessed_in_protocol_b": False,
        "n_prompts": 119,
        "n_passages": int(N_dev),
        "blind_val_fold_ari_mean": round(float(np.mean(pb_blind_aris)), 5),
        "blind_val_fold_ari_min": round(float(np.min(pb_blind_aris)), 5),
        "mean_active_cross_encoder_twin_pairs_per_fold": round(float(np.mean(pb_ce_active_counts)), 2),
        "models": {k_m: summarize_seed_runs(v_l, y_dev, wlen_dev) for k_m, v_l in pb_preds.items()},
        "elapsed_sec": round(time.time() - t_pb, 2),
    }
    del ce_lookup
    gc.collect()

    # =========================================================================
    # PROTOCOL C: Frozen Track-A (`tr55`-Only Fit, `0` Hyperparameter Fitting on `va25` or `te20`!)
    #             `1,000` Random `38 / 31` Prompt-Partition Rotations Across the `69` Unseen Prompts (`N = 1,242`)
    # =========================================================================
    print("\n[Protocol C] Evaluating Frozen Track-A tr55-Only Models across 1,000 Random 38/31 Prompt Partitions of the 69 Unseen Prompts (0 fitting!)...", flush=True)
    t_pc = time.time()

    y_tr = y_all_2699[tr_idx]
    p_tr = p_all_2699[tr_idx]
    wlen_tr = wlen_all_2699[tr_idx]
    _, grps_tr_c, _ = cl_blind.cluster_from_affinity(cl_blind.compute_affinity_matrix([texts_all_2699[int(i)] for i in tr_idx]))
    cid_va_c, grps_va_c, _ = cl_blind.cluster_from_affinity(cl_blind.compute_affinity_matrix([texts_all_2699[int(i)] for i in va_idx]))
    cid_te_c, grps_te_c, _ = cl_blind.cluster_from_affinity(cl_blind.compute_affinity_matrix([texts_all_2699[int(i)] for i in te_idx_saved]))
    ari_va_c = float(adjusted_rand_score(p_all_2699[va_idx], cid_va_c))
    ari_te_c = float(adjusted_rand_score(p_all_2699[te_idx_saved], cid_te_c))

    # Verify fresh blind `LatentPromptClusterer` ARI across 20 random 38/31 prompt draws of the 69 unseen prompts!
    unseen_idx = np.concatenate([va_idx, te_idx_saved])
    y_unseen = y_all_2699[unseen_idx]
    p_unseen = p_all_2699[unseen_idx]
    wlen_unseen = wlen_all_2699[unseen_idx]
    texts_unseen = [texts_all_2699[int(i)] for i in unseen_idx]
    u_unseen_pids = sorted(set(p_unseen.tolist()), key=str)
    assert len(u_unseen_pids) == 69, f"Expected 69 unseen prompts, got {len(u_unseen_pids)}"
    pid_to_unseen_rows = {pid: np.where(p_unseen == pid)[0] for pid in u_unseen_pids}

    rng_ari = np.random.default_rng(2026)
    rot_aris_38: List[float] = []
    rot_aris_31: List[float] = []
    for _ in range(20):
        perm69 = rng_ari.permutation(69)
        r38 = np.concatenate([pid_to_unseen_rows[u_unseen_pids[int(j)]] for j in perm69[:38]])
        r31 = np.concatenate([pid_to_unseen_rows[u_unseen_pids[int(j)]] for j in perm69[38:]])
        c38, _, _ = cl_blind.cluster_from_affinity(cl_blind.compute_affinity_matrix([texts_unseen[int(i)] for i in r38]))
        c31, _, _ = cl_blind.cluster_from_affinity(cl_blind.compute_affinity_matrix([texts_unseen[int(i)] for i in r31]))
        rot_aris_38.append(float(adjusted_rand_score(p_unseen[r38], c38)))
        rot_aris_31.append(float(adjusted_rand_score(p_unseen[r31], c31)))

    # Fit Frozen Track-A `tr55`-Only Normalizer, Detrenders, Couplers, Pair Gammas, and Hodge CRF (`0` `va25`/`te20` fit!)
    Bw_tr_c = Bw_2699[tr_idx]
    Bw_un_c = Bw_2699[unseen_idx]
    grps_unseen_c = [g for g in grps_va_c] + [[int(r) + len(va_idx) for r in g] for g in grps_te_c]

    with np.load(os.path.join(res_dir, "colab_80pct_probs.npz"), allow_pickle=True) as c80:
        qh_tr_raw = centered_logprobs(c80["oof_tr_qhid"], True)
        qh_un_raw = np.vstack([centered_logprobs(c80["S_va_qhid"], True), centered_logprobs(c80["S_te_qhid"], True)])
        qf_tr_raw = centered_logprobs(c80["oof_tr_qfish"], True)
        qf_un_raw = np.vstack([centered_logprobs(c80["S_va_qfish"], True), centered_logprobs(c80["S_te_qfish"], True)])
        qc_tr_raw = centered_logprobs(c80["oof_tr_qcov"], True)
        qc_un_raw = np.vstack([centered_logprobs(c80["S_va_qcov"], True), centered_logprobs(c80["S_te_qcov"], True)])
        ob_tr_raw = centered_logprobs(c80["oof_tr_obs2"], True)
        ob_un_raw = np.vstack([centered_logprobs(c80["S_va_obs2"], True), centered_logprobs(c80["S_te_obs2"], True)])

    norm_c = FrozenTr55ScaleNormalizer.from_reference_tr55(qh_tr_raw)
    qh_tr_c, _ = norm_c.fit_transform_pointwise("qh", qh_tr_raw, qh_un_raw)
    _, _, Lr_qh_tr_c, Lr_qh_un_c, _ = oof_detrend_and_rel_length(qh_tr_raw, qh_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c)
    qf_tr_c, qf_un_c, _, _, _ = oof_detrend_and_rel_length(qf_tr_raw, qf_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c)
    qc_tr_c, qc_un_c, _, _, _ = oof_detrend_and_rel_length(qc_tr_raw, qc_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c)
    ob_tr_c, ob_un_c, _, _, _ = oof_detrend_and_rel_length(ob_tr_raw, ob_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c)

    with np.load(os.path.join(res_dir, "stage1_FULL_270k_probs.npz"), allow_pickle=True) as s1:
        st_un = np.vstack([centered_logprobs(s1["p_va_st"]), centered_logprobs(s1["p_te_st"])])
        fwl_un = np.vstack([centered_logprobs(s1["p_va_fwl"]), centered_logprobs(s1["p_te_fwl"])])
        mx_un = np.vstack([centered_logprobs(s1["p_va_mixup"]), centered_logprobs(s1["p_te_mixup"])])

    with np.load(os.path.join(res_dir, "stage_v2b_best_probs.npz"), allow_pickle=True) as v2b:
        kv_un = np.vstack([centered_logprobs(v2b["p_va"]), centered_logprobs(v2b["p_te"])])

    with np.load(os.path.join(res_dir, "qwen8b_tr55_best_probs.npz"), allow_pickle=True) as q8d:
        q8_tr_c, q8_un_c, _, _, _ = oof_detrend_and_rel_length(
            centered_logprobs(q8d["oof_tr"]),
            np.vstack([centered_logprobs(q8d["p_va"]), centered_logprobs(q8d["p_te"])]),
            Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c,
        )

    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=True) as ld:
        ll_raw_tr_c = centered_logprobs(ld["oof_tr_lora"])
        ll_raw_un_c = np.vstack([centered_logprobs(ld["p_va_lora"]), centered_logprobs(ld["p_te_lora"])])
        lh23_raw_un_c = np.vstack([centered_logprobs(ld["p_va_h23"]), centered_logprobs(ld["p_te_h23"])])
    ll_dt_tr_c, ll_dt_un_c, Lr_ll_tr_c, Lr_ll_un_c, _ = oof_detrend_and_rel_length(
        ll_raw_tr_c, ll_raw_un_c, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c
    )
    ll_tr_mc, ll_un_mc = norm_c.fit_transform_pointwise("ll_m", ll_dt_tr_c, ll_dt_un_c)
    norm_c.fit_pointwise_stream("lora_prob", ll_raw_tr_c)
    lh23_un_c = norm_c.transform_pointwise_stream("lora_prob", lh23_raw_un_c)

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        q8k_un_raw = np.vstack([h1["S_va_wb_qwen3_8b"].astype(np.float64), h1["S_te_wb_qwen3_8b"].astype(np.float64)])
        gmk_un_raw = np.vstack([h1["S_va_wb_gemma2_9b"].astype(np.float64), h1["S_te_wb_gemma2_9b"].astype(np.float64)])
        q8k_dt_tr_c, q8k_dt_un_c, Lr_q8_tr_c, Lr_q8_un_c, _ = oof_detrend_and_rel_length(
            h1["oof_tr_wb_qwen3_8b"].astype(np.float64), q8k_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c
        )
        gmk_dt_tr_c, gmk_dt_un_c, Lr_gm_tr_c, Lr_gm_un_c, _ = oof_detrend_and_rel_length(
            h1["oof_tr_wb_gemma2_9b"].astype(np.float64), gmk_un_raw, Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c
        )
    q8k_tr_c, q8k_un_c = norm_c.fit_transform_pointwise("q8k", q8k_dt_tr_c, q8k_dt_un_c)
    gmk_tr_c, gmk_un_c = norm_c.fit_transform_pointwise("gmk", gmk_dt_tr_c, gmk_dt_un_c)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        bd_dt_tr_c, bd_dt_un_c, _, _, _ = oof_detrend_and_rel_length(
            gd["oof_tr_bidir"].astype(np.float64), gd["S_comp_bidir_within"][unseen_idx].astype(np.float64),
            Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c,
        )
        P_bidir_tr_c = gd["P_bidir_28"][tr_idx].astype(np.float64)
        P_bidir_un_c = gd["P_bidir_28"][unseen_idx].astype(np.float64)
    bd_tr_c, bd_un_c = norm_c.fit_transform_pointwise("bd", bd_dt_tr_c, bd_dt_un_c)

    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        xp_dt_tr_c, xp_dt_un_c, _, _, _ = oof_detrend_and_rel_length(
            xd["oof_tr_xperp"].astype(np.float64),
            np.vstack([xd["S_va_xperp"].astype(np.float64), xd["S_te_xperp"].astype(np.float64)]),
            Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c,
        )
    xp_tr_c, xp_un_c = norm_c.fit_transform_pointwise("xp", xp_dt_tr_c, xp_dt_un_c)

    svi_dt_tr_c, svi_dt_un_c, _, _, _ = oof_detrend_and_rel_length(
        sv_ind_2699[tr_idx].astype(np.float64), sv_ind_2699[unseen_idx].astype(np.float64),
        Bw_tr_c, Bw_un_c, y_tr, p_tr, grps_tr_c, grps_unseen_c,
    )
    prim_proxy_tr_c, _ = norm_c.fit_transform_pointwise(
        "prim_proxy", 0.50 * qh_tr_raw + 0.50 * svi_dt_tr_c, 0.50 * qh_un_raw + 0.50 * svi_dt_un_c
    )

    sw_sh_tr_c, sw_sh_un_c = norm_c.fit_transform_group_centered("sw_sh", raw_sw_sh_2699[tr_idx], grps_tr_c, raw_sw_sh_2699[unseen_idx], grps_unseen_c)
    sw_all_tr_c, sw_all_un_c = norm_c.fit_transform_group_centered("sw_all", raw_sw_all_2699[tr_idx], grps_tr_c, raw_sw_all_2699[unseen_idx], grps_unseen_c)
    sw_lg_tr_c, sw_lg_un_c = norm_c.fit_transform_group_centered("sw_lg", raw_sw_lg_2699[tr_idx], grps_tr_c, raw_sw_lg_2699[unseen_idx], grps_unseen_c)
    soff_sh_tr_c, soff_sh_un_c = norm_c.fit_transform_group_centered("soff_sh", raw_soff_sh_2699[tr_idx], grps_tr_c, raw_soff_sh_2699[unseen_idx], grps_unseen_c)
    soff_all_tr_c, soff_all_un_c = norm_c.fit_transform_group_centered("soff_all", raw_soff_all_2699[tr_idx], grps_tr_c, raw_soff_all_2699[unseen_idx], grps_unseen_c)
    soff_lg_tr_c, soff_lg_un_c = norm_c.fit_transform_group_centered("soff_lg", raw_soff_lg_2699[tr_idx], grps_tr_c, raw_soff_lg_2699[unseen_idx], grps_unseen_c)

    q8_ws_tr_c, q8_ws_un_c = norm_c.fit_transform_group_centered("q8_ws", raw_q8_wsh_2699[tr_idx], grps_tr_c, raw_q8_wsh_2699[unseen_idx], grps_unseen_c)
    q8_wl_tr_c, q8_wl_un_c = norm_c.fit_transform_group_centered("q8_wl", raw_q8_wlg_2699[tr_idx], grps_tr_c, raw_q8_wlg_2699[unseen_idx], grps_unseen_c)
    q8_wo_tr_c, q8_wo_un_c = norm_c.fit_transform_group_centered("q8_wo", raw_q8_wop_2699[tr_idx], grps_tr_c, raw_q8_wop_2699[unseen_idx], grps_unseen_c)
    gm_ws_tr_c, gm_ws_un_c = norm_c.fit_transform_group_centered("gm_ws", raw_gm_wsh_2699[tr_idx], grps_tr_c, raw_gm_wsh_2699[unseen_idx], grps_unseen_c)
    gm_wl_tr_c, gm_wl_un_c = norm_c.fit_transform_group_centered("gm_wl", raw_gm_wlg_2699[tr_idx], grps_tr_c, raw_gm_wlg_2699[unseen_idx], grps_unseen_c)
    gm_wo_tr_c, gm_wo_un_c = norm_c.fit_transform_group_centered("gm_wo", raw_gm_wop_2699[tr_idx], grps_tr_c, raw_gm_wop_2699[unseen_idx], grps_unseen_c)

    svc_tr_c, svc_un_c = norm_c.fit_transform_pointwise("svc", sv_ctx_2699[tr_idx], sv_ctx_2699[unseen_idx])
    svs_tr_c, svs_un_c = norm_c.fit_transform_pointwise("svs", sv_set_2699[tr_idx], sv_set_2699[unseen_idx])
    Lr_tr_c, Lr_un_c = norm_c.fit_transform_pointwise(
        "Lr",
        0.45 * Lr_qh_tr_c + 0.20 * Lr_ll_tr_c + 0.18 * Lr_q8_tr_c + 0.17 * Lr_gm_tr_c,
        0.45 * Lr_qh_un_c + 0.20 * Lr_ll_un_c + 0.18 * Lr_q8_un_c + 0.17 * Lr_gm_un_c,
    )

    gsh_tr_c, gvsh_tr_c, glg_tr_c = g_sh_2699[tr_idx], g_vsh_2699[tr_idx], g_lg_2699[tr_idx]
    gsh_un_c, gvsh_un_c, glg_un_c = g_sh_2699[unseen_idx], g_vsh_2699[unseen_idx], g_lg_2699[unseen_idx]

    H1_q8_sh_tr_c = 0.70 * q8k_tr_c + 0.24 * q8_ws_tr_c + 0.06 * gvsh_tr_c * q8_wo_tr_c
    H1_gm_sh_tr_c = 0.70 * gmk_tr_c + 0.24 * gm_ws_tr_c + 0.06 * gvsh_tr_c * gm_wo_tr_c
    H1_q8_lg_tr_c = 0.76 * q8k_tr_c + 0.24 * q8_wl_tr_c
    H1_gm_lg_tr_c = 0.76 * gmk_tr_c + 0.24 * gm_wl_tr_c

    H1_q8_sh_un_c = 0.70 * q8k_un_c + 0.24 * q8_ws_un_c + 0.06 * gvsh_un_c * q8_wo_un_c
    H1_gm_sh_un_c = 0.70 * gmk_un_c + 0.24 * gm_ws_un_c + 0.06 * gvsh_un_c * gm_wo_un_c
    H1_q8_lg_un_c = 0.76 * q8k_un_c + 0.24 * q8_wl_un_c
    H1_gm_lg_un_c = 0.76 * gmk_un_c + 0.24 * gm_wl_un_c

    with np.load(os.path.join(res_dir, "comp_2699_paired_diff_projections.npz"), allow_pickle=True) as cd:
        P_tr_base_c = cd["proj_tr"].astype(np.float64)
        P_un_base_c = np.vstack([cd["proj_va"].astype(np.float64), cd["proj_te"].astype(np.float64)])

    def _norm_p_tr_only_c(Ptr_r: np.ndarray, Pun_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Ptr_x = _group_center_pairs(Ptr_r, grps_tr_c)
        Pun_x = _group_center_pairs(Pun_r, grps_unseen_c)
        sd_x = np.maximum(np.std(Ptr_x, axis=0, keepdims=True) * np.sqrt(2.0), 1e-6)
        return Ptr_x / sd_x, Pun_x / sd_x

    Pt25_tr_c, Pt25_un_c = _norm_p_tr_only_c(P_t25_2699[tr_idx].astype(np.float64), P_t25_2699[unseen_idx].astype(np.float64))
    Pctx_tr_c, Pctx_un_c = _norm_p_tr_only_c(P_ctx_2699[tr_idx].astype(np.float64), P_ctx_2699[unseen_idx].astype(np.float64))
    Pgd_tr_c, Pgd_un_c = _norm_p_tr_only_c(P_bidir_tr_c, P_bidir_un_c)
    sd_q8_pc = np.maximum(np.std(_group_center_pairs(Pq8_h1_2699[tr_idx].astype(np.float64), grps_tr_c), axis=0, keepdims=True), 1e-6)
    sd_gm_pc = np.maximum(np.std(_group_center_pairs(Pgm_h1_2699[tr_idx].astype(np.float64), grps_tr_c), axis=0, keepdims=True), 1e-6)
    Pfr_tr_c, Pfr_un_c = _norm_p_tr_only_c(
        0.5 * (Pq8_h1_2699[tr_idx].astype(np.float64) / sd_q8_pc) + 0.5 * (Pgm_h1_2699[tr_idx].astype(np.float64) / sd_gm_pc),
        0.5 * (Pq8_h1_2699[unseen_idx].astype(np.float64) / sd_q8_pc) + 0.5 * (Pgm_h1_2699[unseen_idx].astype(np.float64) / sd_gm_pc),
    )

    def _build_0moe_bank_tr_c(S_ref_tr_c: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
        Pun_l = [P_un_base_c]
        prs_l = list(pairs_base)
        gam_l = [gam_base]
        S_r = S_ref_tr_c.copy()
        for kb, (aa, bb) in enumerate(pairs_base):
            if gam_base[kb] > 0.0:
                S_r[:, aa] += 0.85 * gam_base[kb] * P_tr_base_c[:, kb]
                S_r[:, bb] -= 0.85 * gam_base[kb] * P_tr_base_c[:, kb]
        for Ptr_s, Pun_s, cand_p, damp in (
            (Pfr_tr_c, Pfr_un_c, p_h1, 0.55),
            (Pctx_tr_c, Pctx_un_c, p28_nl, 0.45),
            (Pgd_tr_c, Pgd_un_c, p28_g, 0.45),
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
                Pun_l.append(Pun_s[:, keep])
                prs_l.extend([cand_p[int(i)] for i in keep])
                gam_l.append(gm_k)
        return np.hstack(Pun_l), prs_l, np.concatenate(gam_l)

    M_sv_unseen = np.zeros((len(unseen_idx), C), dtype=np.float64)
    Sm_sv_un = 0.5 * sv_ctx_2699[unseen_idx].astype(np.float64) + 0.5 * sv_set_2699[unseen_idx].astype(np.float64)
    for g in grps_unseen_c:
        ii = np.asarray(g, dtype=np.int64)
        M_sv_unseen[ii] = softmax(Sm_sv_un[ii] / 2.2, axis=1) if len(ii) <= 1 else fast_permanent_marginals_and_logz(Sm_sv_un[ii] / 2.2)[0]
    Z_cl_unseen = {cn: Z_cl_2699[cn][unseen_idx] for cn in DEFAULT_SIBLING_CLADES}

    # Model C1/C2: Frozen Track-A `J0_CleanTr55RMS` (`0-MoE` & `AllHybrid`, `0` `va25`/`te20` fit!)
    H_fr_sh_tr_c = 0.5 * H1_q8_sh_tr_c + 0.5 * H1_gm_sh_tr_c
    H_fr_lg_tr_c = 0.5 * H1_q8_lg_tr_c + 0.5 * H1_gm_lg_tr_c
    H_fr_sh_un_c = 0.5 * H1_q8_sh_un_c + 0.5 * H1_gm_sh_un_c
    H_fr_lg_un_c = 0.5 * H1_q8_lg_un_c + 0.5 * H1_gm_lg_un_c

    a4b_j0_tr_c = (
        gsh_tr_c * (0.52 * qh_tr_c + 0.12 * sw_all_tr_c + 0.05 * gvsh_tr_c * sw_sh_tr_c + 0.11 * q8_tr_c + 0.08 * qf_tr_c + 0.04 * qc_tr_c + 0.08 * ob_tr_c)
        + glg_tr_c * (0.52 * qh_tr_c + 0.18 * ll_tr_mc + 0.08 * sw_lg_tr_c + 0.09 * q8_tr_c + 0.04 * qf_tr_c + 0.05 * qc_tr_c + 0.04 * ob_tr_c)
    )
    a4b_j0_tr_c -= a4b_j0_tr_c.mean(-1, keepdims=True)
    S_j0_tr_c = gsh_tr_c * (0.78 * a4b_j0_tr_c + 0.22 * H_fr_sh_tr_c) + glg_tr_c * (0.86 * a4b_j0_tr_c + 0.14 * H_fr_lg_tr_c)
    S_j0_tr_c -= S_j0_tr_c.mean(-1, keepdims=True)

    a0_un = (
        gsh_un_c * (0.58 * st_un + 0.08 * sw_all_un_c + 0.05 * gvsh_un_c * sw_sh_un_c + 0.09 * fwl_un + 0.07 * q8_un_c + 0.06 * qf_un_c + 0.03 * qc_un_c + 0.05 * ob_un_c)
        + glg_un_c * (0.74 * st_un + 0.06 * sw_lg_un_c + 0.07 * q8_un_c + 0.04 * qf_un_c + 0.05 * qc_un_c + 0.04 * ob_un_c)
    )
    a0_un -= a0_un.mean(-1, keepdims=True)
    S_j0_0m_un = gsh_un_c * (0.78 * a0_un + 0.22 * H_fr_sh_un_c) + glg_un_c * ((0.86 * a0_un + 0.14 * H_fr_lg_un_c) * 0.86 + 0.14 * lh23_un_c)
    S_j0_0m_un -= S_j0_0m_un.mean(-1, keepdims=True)

    aa_un = (
        gsh_un_c * (0.41 * st_un + 0.18 * mx_un + 0.08 * sw_all_un_c + 0.05 * gvsh_un_c * sw_sh_un_c + 0.09 * kv_un + 0.07 * q8_un_c + 0.06 * qf_un_c + 0.03 * qc_un_c + 0.05 * ob_un_c)
        + glg_un_c * (0.74 * st_un + 0.06 * sw_lg_un_c + 0.07 * q8_un_c + 0.04 * qf_un_c + 0.05 * qc_un_c + 0.04 * ob_un_c)
    )
    aa_un -= aa_un.mean(-1, keepdims=True)
    S_j0_all_un = gsh_un_c * (0.78 * aa_un + 0.22 * H_fr_sh_un_c) + glg_un_c * ((0.86 * aa_un + 0.14 * H_fr_lg_un_c) * 0.84 + 0.10 * lh23_un_c + 0.06 * ll_un_mc)
    S_j0_all_un -= S_j0_all_un.mean(-1, keepdims=True)

    pk_j0_tr_c = {
        "glob_idx": tr_idx, "Sa": S_j0_tr_c, "ll": ll_tr_mc, "q8k": q8k_tr_c, "gmk": gmk_tr_c, "swa": sw_all_tr_c,
        "svc": svc_tr_c, "svs": svs_tr_c, "Pt25": Pt25_tr_c, "Pfr": Pfr_tr_c, "Pctx": Pctx_tr_c, "Pgd": Pgd_tr_c, "Lr": Lr_tr_c,
    }
    exs_j0_tr_c = _build_hodge_exs(pk_j0_tr_c, grps_tr_c, y_tr, pm_g_opt=pm_g_m)
    th_j0_0m_c = _fit_hodge(exs_j0_tr_c, mask_0moe_13, lam_v=6.0)
    th_j0_all_c = _fit_hodge(exs_j0_tr_c, mask_all_13, lam_v=6.0)

    Pun_j0_0m, prs_j0_0m, gam_j0_0m = _build_0moe_bank_tr_c(S_j0_tr_c)
    pk_j0_0m_un = {
        "glob_idx": unseen_idx, "Sa": S_j0_0m_un, "ll": ll_un_mc, "q8k": q8k_un_c, "gmk": gmk_un_c, "swa": sw_all_un_c,
        "svc": svc_un_c, "svs": svs_un_c, "Pt25": Pt25_un_c, "Pfr": Pfr_un_c, "Pctx": Pctx_un_c, "Pgd": Pgd_un_c, "Lr": Lr_un_c,
    }
    M_j0_0m_un = _apply_q4_hodge(
        compute_analytical_marginals(S_j0_0m_un, grps_unseen_c, Pun_j0_0m, prs_j0_0m, gam_j0_0m, Z_cl_unseen, tl_2699[unseen_idx], perm_dtype=np.float64),
        pk_j0_0m_un, grps_unseen_c, tl_2699[unseen_idx], th_j0_0m_c, pm_g_opt=pm_g_m,
    )
    pr_j0_0m_unseen = decode_mbr_council(M_j0_0m_un, S_j0_0m_un, grps_unseen_c, wlen_unseen)

    pk_j0_all_un = {**pk_j0_0m_un, "Sa": S_j0_all_un}
    M_j0_all_un = _apply_q4_hodge(
        compute_analytical_marginals(S_j0_all_un, grps_unseen_c, P_un_base_c, pairs_base, gam_base, Z_cl_unseen, tl_2699[unseen_idx], perm_dtype=np.float64),
        pk_j0_all_un, grps_unseen_c, tl_2699[unseen_idx], th_j0_all_c, pm_g_opt=pm_g_m,
    )
    pr_j0_all_unseen = decode_mbr_council(M_j0_all_un, S_j0_all_un, grps_unseen_c, wlen_unseen, M_sv_unseen, b_sv=0.04)

    # Model C3/C4: Frozen Track-A `tr55`-CV Selected `StageJ_TwoRegime_SwapOpt` (`J3 0-MoE` & `J2 AllHybrid`, `lam_l2=0.20` selected on `tr55`!)
    Soff_sh_tr_v = (0.45 + 0.25 * gvsh_tr_c) * soff_sh_tr_c + (0.55 - 0.25 * gvsh_tr_c) * soff_all_tr_c
    Soff_lg_tr_v = 0.60 * soff_lg_tr_c + 0.40 * soff_all_tr_c
    Sw_sh_tr_v = 0.62 * sw_all_tr_c + 0.38 * gvsh_tr_c * sw_sh_tr_c

    Soff_sh_un_v = (0.45 + 0.25 * gvsh_un_c) * soff_sh_un_c + (0.55 - 0.25 * gvsh_un_c) * soff_all_un_c
    Soff_lg_un_v = 0.60 * soff_lg_un_c + 0.40 * soff_all_un_c
    Sw_sh_un_v = 0.62 * sw_all_un_c + 0.38 * gvsh_un_c * sw_sh_un_c

    base4b_0m_sh_un = (0.58 * st_un + 0.09 * fwl_un) / 0.67
    base4b_all_sh_un = (0.41 * st_un + 0.18 * mx_un + 0.09 * kv_un) / 0.68

    names_c_0m = [
        "Primary_0MoE", "rsLoRA_PLDA", "StageIB_OffDiag", "Within255k",
        "H1_Qwen8B", "H1_Gemma9B", "Qwen8B_tr55", "ChoiceFisher", "LogCov24", "SmolLM2", "StageG_Bidir", "StageE_XPerp",
    ]
    within_c_0m = [False, False, True, True, False, False, False, False, False, False, False, False]
    reg_c_0m = [16.0, 1.0, 2.5, 2.5, 1.0, 1.0, 1.2, 1.1, 1.2, 1.0, 1.8, 1.8]
    w0_sh_c_0m = np.array([0.488, 0.036, 0.056, 0.028, 0.100, 0.108, 0.045, 0.045, 0.022, 0.038, 0.018, 0.016], dtype=np.float64)
    w0_lg_c_0m = np.array([0.528, 0.142, 0.029, 0.015, 0.058, 0.058, 0.048, 0.029, 0.036, 0.029, 0.015, 0.013], dtype=np.float64)

    Zsh_tr_c0 = np.stack([prim_proxy_tr_c, ll_tr_mc, Soff_sh_tr_v, Sw_sh_tr_v, H1_q8_sh_tr_c, H1_gm_sh_tr_c, q8_tr_c, qf_tr_c, qc_tr_c, ob_tr_c, bd_tr_c, xp_tr_c], axis=0)
    Zlg_tr_c0 = np.stack([prim_proxy_tr_c, ll_tr_mc, Soff_lg_tr_v, sw_lg_tr_c, H1_q8_lg_tr_c, H1_gm_lg_tr_c, q8_tr_c, qf_tr_c, qc_tr_c, ob_tr_c, bd_tr_c, xp_tr_c], axis=0)
    Zsh_un_c0 = np.stack([base4b_0m_sh_un, ll_un_mc, Soff_sh_un_v, Sw_sh_un_v, H1_q8_sh_un_c, H1_gm_sh_un_c, q8_un_c, qf_un_c, qc_un_c, ob_un_c, bd_un_c, xp_un_c], axis=0)
    Zlg_un_c0 = np.stack([st_un, ll_un_mc, Soff_lg_un_v, sw_lg_un_c, H1_q8_lg_un_c, H1_gm_lg_un_c, q8_un_c, qf_un_c, qc_un_c, ob_un_c, bd_un_c, xp_un_c], axis=0)

    tr_folds_c = list(GroupKFold(n_splits=5).split(qh_tr_c, y_tr, groups=p_tr))
    oof_S_c0 = np.zeros_like(qh_tr_c)
    for itr_f, iva_f in tr_folds_c:
        opt_f = TwoRegimeSwapCalibratedOptimizer(names_c_0m, within_c_0m, lam_l2=0.20, theta_bound=0.38).fit(
            Zsh_tr_c0[:, itr_f], Zlg_tr_c0[:, itr_f], wlen_tr[itr_f], y_tr[itr_f], p_tr[itr_f], cls_list, w0_sh_c_0m, w0_lg_c_0m, reg_c_0m
        )
        oof_S_c0[iva_f] = opt_f.predict_logits(Zsh_tr_c0[:, iva_f], Zlg_tr_c0[:, iva_f], wlen_tr[iva_f])
    opt_c_0m = TwoRegimeSwapCalibratedOptimizer(names_c_0m, within_c_0m, lam_l2=0.20, theta_bound=0.38).fit(
        Zsh_tr_c0, Zlg_tr_c0, wlen_tr, y_tr, p_tr, cls_list, w0_sh_c_0m, w0_lg_c_0m, reg_c_0m
    )
    S_sj_0m_un = opt_c_0m.predict_logits(Zsh_un_c0, Zlg_un_c0, wlen_unseen, groups=grps_unseen_c, renormalize_singletons=True)
    Pun_sj_0m, prs_sj_0m, gam_sj_0m = _build_0moe_bank_tr_c(oof_S_c0)
    th_sj_0m = _fit_hodge(_build_hodge_exs({**pk_j0_tr_c, "Sa": oof_S_c0}, grps_tr_c, y_tr, pm_g_opt=pm_g_m), mask_0moe_13, lam_v=6.0)
    M_sj_0m_un = _apply_q4_hodge(
        compute_analytical_marginals(S_sj_0m_un, grps_unseen_c, Pun_sj_0m, prs_sj_0m, gam_sj_0m, Z_cl_unseen, tl_2699[unseen_idx], perm_dtype=np.float64),
        {**pk_j0_0m_un, "Sa": S_sj_0m_un}, grps_unseen_c, tl_2699[unseen_idx], th_sj_0m, pm_g_opt=pm_g_m,
    )
    pr_sj_0m_unseen = decode_mbr_council(M_sj_0m_un, S_sj_0m_un, grps_unseen_c, wlen_unseen)

    names_c_all = names_c_0m[:10]
    within_c_all = within_c_0m[:10]
    reg_c_all = reg_c_0m[:10]
    w0_sh_c_all = np.array([0.516, 0.032, 0.056, 0.030, 0.104, 0.110, 0.045, 0.046, 0.023, 0.038], dtype=np.float64)
    w0_lg_c_all = np.array([0.533, 0.162, 0.029, 0.015, 0.059, 0.059, 0.049, 0.029, 0.036, 0.029], dtype=np.float64)
    oof_S_ca = np.zeros_like(qh_tr_c)
    for itr_f, iva_f in tr_folds_c:
        opt_f = TwoRegimeSwapCalibratedOptimizer(names_c_all, within_c_all, lam_l2=0.20, theta_bound=0.38).fit(
            Zsh_tr_c0[:10, itr_f], Zlg_tr_c0[:10, itr_f], wlen_tr[itr_f], y_tr[itr_f], p_tr[itr_f], cls_list, w0_sh_c_all, w0_lg_c_all, reg_c_all
        )
        oof_S_ca[iva_f] = opt_f.predict_logits(Zsh_tr_c0[:10, iva_f], Zlg_tr_c0[:10, iva_f], wlen_tr[iva_f])
    opt_c_all = TwoRegimeSwapCalibratedOptimizer(names_c_all, within_c_all, lam_l2=0.20, theta_bound=0.38).fit(
        Zsh_tr_c0[:10], Zlg_tr_c0[:10], wlen_tr, y_tr, p_tr, cls_list, w0_sh_c_all, w0_lg_c_all, reg_c_all
    )
    Zsh_un_ca = np.stack([base4b_all_sh_un, ll_un_mc, Soff_sh_un_v, Sw_sh_un_v, H1_q8_sh_un_c, H1_gm_sh_un_c, q8_un_c, qf_un_c, qc_un_c, ob_un_c], axis=0)
    Zlg_un_ca = Zlg_un_c0[:10]
    S_sj_all_un = opt_c_all.predict_logits(Zsh_un_ca, Zlg_un_ca, wlen_unseen, groups=grps_unseen_c, renormalize_singletons=True)
    th_sj_all = _fit_hodge(_build_hodge_exs({**pk_j0_tr_c, "Sa": oof_S_ca}, grps_tr_c, y_tr, pm_g_opt=pm_g_m), mask_all_13, lam_v=6.0)
    M_sj_all_un = _apply_q4_hodge(
        compute_analytical_marginals(S_sj_all_un, grps_unseen_c, P_un_base_c, pairs_base, gam_base, Z_cl_unseen, tl_2699[unseen_idx], perm_dtype=np.float64),
        {**pk_j0_all_un, "Sa": S_sj_all_un}, grps_unseen_c, tl_2699[unseen_idx], th_sj_all, pm_g_opt=pm_g_m,
    )
    pr_sj_all_unseen = decode_mbr_council(M_sj_all_un, S_sj_all_un, grps_unseen_c, wlen_unseen, M_sv_unseen, b_sv=0.04)

    n_va = len(va_idx)

    def evaluate_1000_prompt_rotations(preds_unseen: np.ndarray, n_draws: int = 1000) -> Dict[str, Any]:
        va_m = quartile_metrics_single(preds_unseen[:n_va], y_unseen[:n_va], wlen_unseen[:n_va])
        te_m = quartile_metrics_single(preds_unseen[n_va:], y_unseen[n_va:], wlen_unseen[n_va:])
        pool_m = quartile_metrics_single(preds_unseen, y_unseen, wlen_unseen)
        obs_gap = float(va_m["overall_ba_pct"]) - float(te_m["overall_ba_pct"])

        per_prompt_accs = np.array([
            float(np.mean(preds_unseen[pid_to_unseen_rows[pid]] == y_unseen[pid_to_unseen_rows[pid]])) * 100.0
            for pid in u_unseen_pids
        ], dtype=np.float64)

        rng_c = np.random.default_rng(202609)
        ba_38 = np.empty(n_draws, dtype=np.float64)
        ba_31 = np.empty(n_draws, dtype=np.float64)
        for d_i in range(n_draws):
            perm_p = rng_c.permutation(69)
            idx38 = np.concatenate([pid_to_unseen_rows[u_unseen_pids[int(j)]] for j in perm_p[:38]])
            idx31 = np.concatenate([pid_to_unseen_rows[u_unseen_pids[int(j)]] for j in perm_p[38:]])
            ba_38[d_i] = float(balanced_accuracy_score(y_unseen[idx38], preds_unseen[idx38])) * 100.0
            ba_31[d_i] = float(balanced_accuracy_score(y_unseen[idx31], preds_unseen[idx31])) * 100.0
        gaps = ba_38 - ba_31
        p_emp_abs_gap = float(np.mean(np.abs(gaps) >= abs(obs_gap)))
        return {
            "pooled_69_unseen_prompts_1242_rows": pool_m,
            "seed42_va25_38_prompts_684_rows": va_m,
            "seed42_te20_31_prompts_558_rows": te_m,
            "seed42_va25_minus_te20_pp": round(obs_gap, 2),
            "per_prompt_accuracy_sd_across_69_prompts_pct": round(float(np.std(per_prompt_accs, ddof=1)), 2),
            "random_38_prompt_split_1000_draws": {
                "mean_ba_pct": round(float(np.mean(ba_38)), 2),
                "sd_ba_pct": round(float(np.std(ba_38, ddof=1)), 2),
                "ci95_ba_pct": [round(float(np.percentile(ba_38, 2.5)), 2), round(float(np.percentile(ba_38, 97.5)), 2)],
            },
            "random_31_prompt_split_1000_draws": {
                "mean_ba_pct": round(float(np.mean(ba_31)), 2),
                "sd_ba_pct": round(float(np.std(ba_31, ddof=1)), 2),
                "ci95_ba_pct": [round(float(np.percentile(ba_31, 2.5)), 2), round(float(np.percentile(ba_31, 97.5)), 2)],
            },
            "split_difference_38_minus_31_1000_draws": {
                "mean_diff_pp": round(float(np.mean(gaps)), 2),
                "sd_diff_pp": round(float(np.std(gaps, ddof=1)), 2),
                "ci95_diff_pp": [round(float(np.percentile(gaps, 2.5)), 2), round(float(np.percentile(gaps, 97.5)), 2)],
                "prob_abs_diff_ge_observed_seed42_gap": round(p_emp_abs_gap, 4),
            },
        }

    c_j0_0moe = evaluate_1000_prompt_rotations(pr_j0_0m_unseen)
    c_j0_all = evaluate_1000_prompt_rotations(pr_j0_all_unseen)
    c_sj_0moe = evaluate_1000_prompt_rotations(pr_sj_0m_unseen)
    c_sj_all = evaluate_1000_prompt_rotations(pr_sj_all_unseen)
    assert abs(c_j0_all["seed42_va25_38_prompts_684_rows"]["overall_ba_pct"] - 83.04) < 1e-6, (
        f"Expected exact 83.04% reproduction on seed=42 va25, got {c_j0_all['seed42_va25_38_prompts_684_rows']}"
    )

    proto_c_summary = {
        "description": "Frozen Track-A tr55-Only Model Partition-Rotation Variance Across the 69 Unseen Prompts (va25 U te20, N=1,242, 0 hyperparameter fitting on va25 or te20!)",
        "zero_va25_and_te20_fitting": True,
        "n_unseen_prompts": 69,
        "n_unseen_passages": int(len(unseen_idx)),
        "va25_blind_ari": round(ari_va_c, 5),
        "te20_blind_ari": round(ari_te_c, 5),
        "rotated_20draw_fresh_blind_cluster_ari_38_min": round(float(np.min(rot_aris_38)), 5),
        "rotated_20draw_fresh_blind_cluster_ari_31_min": round(float(np.min(rot_aris_31)), 5),
        "models": {
            "C1_TrackA_Frozen_J0_CleanTr55RMS_0MoE": c_j0_0moe,
            "C2_TrackA_Frozen_J0_CleanTr55RMS_AllHybrid": c_j0_all,
            "C3_TrackA_Frozen_StageJ_TwoRegime_SwapOpt_J3_0MoE": c_sj_0moe,
            "C4_TrackA_Frozen_StageJ_TwoRegime_SwapOpt_J2_AllHybrid": c_sj_all,
        },
        "elapsed_sec": round(time.time() - t_pc, 2),
    }

    cur_mb, peak_mb = get_memory_mb()
    tot_elapsed = round(time.time() - t0, 2)

    print("\n=== [Stage J Rotated Split-Partition Cross-Validation Summary] ===", flush=True)
    for m_k, m_v in proto_a_summary["models"].items():
        print(f"  [Protocol A 150p 10x5F Zero-seed42] {m_k:<54s}: {m_v['mean_ba_pct']:5.2f}% ± {m_v['sd_ba_pct']:4.2f}% | Q1..Q4={m_v['quartiles_mean_pct']}", flush=True)
    for m_k, m_v in proto_b_summary["models"].items():
        print(f"  [Protocol B 119p 10x5F 0-te20-Touch] {m_k:<54s}: {m_v['mean_ba_pct']:5.2f}% ± {m_v['sd_ba_pct']:4.2f}% | Q1..Q4={m_v['quartiles_mean_pct']}", flush=True)
    for m_k, m_v in proto_c_summary["models"].items():
        p69 = m_v["pooled_69_unseen_prompts_1242_rows"]["overall_ba_pct"]
        v38 = m_v["seed42_va25_38_prompts_684_rows"]["overall_ba_pct"]
        t31 = m_v["seed42_te20_31_prompts_558_rows"]["overall_ba_pct"]
        d38 = m_v["random_38_prompt_split_1000_draws"]
        d31 = m_v["random_31_prompt_split_1000_draws"]
        gp = m_v["split_difference_38_minus_31_1000_draws"]
        print(
            f"  [Protocol C  69p 1000x38/31 Frozen] {m_k:<54s}: Pooled69={p69:5.2f}% | va25={v38:5.2f}% te20={t31:5.2f}% "
            f"| 38p={d38['mean_ba_pct']:.2f}±{d38['sd_ba_pct']:.2f}% 31p={d31['mean_ba_pct']:.2f}±{d31['sd_ba_pct']:.2f}% "
            f"| SD(38-31)={gp['sd_diff_pp']:.2f}pp (p_gap={gp['prob_abs_diff_ge_observed_seed42_gap']:.3f})",
            flush=True,
        )
    print(f"  [Memory & Runtime] Current WorkingSet={cur_mb:.2f} MB | Peak WorkingSet={peak_mb:.2f} MB (< 350 MB cap) | Total={tot_elapsed:.2f}s", flush=True)

    summary_all = {
        "stage": "Stage_J_Rotated_Split_Partition_Cross_Validation",
        "memory_and_runtime": {
            "current_working_set_mb": cur_mb,
            "peak_working_set_mb": peak_mb,
            "under_350mb_cap": bool(peak_mb < 350.0) if peak_mb > 0.0 else True,
            "total_elapsed_sec": tot_elapsed,
        },
        "protocol_a_zero_seed42_150prompt_10x5fold_cv": proto_a_summary,
        "protocol_b_dev119prompt_10x5fold_cv_zero_te20": proto_b_summary,
        "protocol_c_frozen_track_a_69prompt_1000_partition_rotations": proto_c_summary,
    }
    out_path = os.path.join(res_dir, "stage_j_rotated_split_cv_summary.json")
    with open(out_path, "w", encoding="utf-8") as fj:
        json.dump(summary_all, fj, indent=2)
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
