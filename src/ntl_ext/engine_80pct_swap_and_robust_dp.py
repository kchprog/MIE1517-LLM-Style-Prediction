"""
80%+ 18-Class Balanced Accuracy Engine:
  1. Exact Robust Independent-Outlier Subset-DP Permanent (`robust_outlier_permanent_marginals`)
     with exact reverse-DP adjoint marginals (differentiating through both inlier `W_{i,c}` and
     outlier `b_i = (1/C) sum_c W_{i,c}`), supporting all 3 Codex Sec. 3.4 decoders
     (`map_hungarian`, `marginal_argmax`, `mbr_hungarian`) and Codex Sec. 4.3 deterministic
     singleton-safety risk bound `w_i < delta_i / (1 + delta_i)`.
  2. Hard-Negative Same-Prompt Pair Classifier & Multi-Partition 2-Opt Exchange Solver
     (`ProbabilisticPromptPartitioner`, Codex Sec. 2.2 & 4.2).
  3. Cycle-Aware Within-Prompt Swap + Loss-Augmented Hungarian Structured-Hinge Residual
     Interaction Head (`CycleAwareSwapInteractionHead`, Codex Sec. 7).
  4. Token-Choice Fisher Vocabulary Matrix Builder (`TOKEN_CATEGORY_NAMES_32`,
     `build_token_category_matrix_32`), Compressed Within-Prompt Log-Covariance
     (`WithinPromptLogCovarianceExtractor`, `svec_spd_log_covariance`, Codex Sec. 8-9),
     Cycle Audit (`audit_assignment_cycles`), and Second-Observer Complementarity
     (`compute_observer_complementarity_rescues`, Codex Sec. 10).

Pure NumPy/SciPy implementation with optional PyTorch GPU fast-path when available.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit, log_softmax, logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

try:
    import torch
    import torch.nn.functional as F_torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local pure NumPy/SciPy environment
    torch = None  # type: ignore[assignment]
    F_torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


# =============================================================================
# 1. Exact Robust Independent-Outlier Subset-DP Permanent (Codex Sec. 3.4 & 4.1)
# =============================================================================

_POPCOUNT_CACHE: Dict[int, np.ndarray] = {}
_INV_FALLING_FACTORIAL_CACHE: Dict[int, np.ndarray] = {}


def _get_popcount_and_inv_ff(n_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cached popcount and 1 / (C)_{|S|} tables for bitmasks 0 .. 2^C - 1."""
    if n_classes not in _POPCOUNT_CACHE:
        n_states = 1 << n_classes
        masks = np.arange(n_states, dtype=np.uint32)
        # Parallel SWAR bitcount in uint32 (supports up to C <= 30)
        v = masks - ((masks >> 1) & np.uint32(0x55555555))
        v = (v & np.uint32(0x33333333)) + ((v >> 2) & np.uint32(0x33333333))
        pop = (((v + (v >> 4)) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)
        pop_i = pop.astype(np.int32)

        ff_by_k = np.ones(n_classes + 1, dtype=np.float64)
        acc = 1.0
        for k in range(1, n_classes + 1):
            acc *= float(n_classes - k + 1)
            ff_by_k[k] = acc
        inv_ff = 1.0 / ff_by_k[pop_i]

        _POPCOUNT_CACHE[n_classes] = pop_i
        _INV_FALLING_FACTORIAL_CACHE[n_classes] = inv_ff
    return _POPCOUNT_CACHE[n_classes], _INV_FALLING_FACTORIAL_CACHE[n_classes]


def falling_factorial(c: int, k: int) -> float:
    """Exact falling factorial (c)_k = c! / (c - k)! in float64."""
    if k < 0 or k > c:
        return 0.0
    out = 1.0
    for j in range(k):
        out *= float(c - j)
    return out


def _robust_dp_torch(
    Wt_np: np.ndarray,
    bt_np: np.ndarray,
    r_np: np.ndarray,
    s_vec: np.ndarray,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Optional PyTorch GPU/CPU float64 butterfly fast-path for `robust_outlier_permanent_marginals`."""
    assert _HAS_TORCH and torch is not None
    n, C = Wt_np.shape
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    _, inv_ff_np = _get_popcount_and_inv_ff(C)

    Wt = torch.as_tensor(Wt_np, dtype=torch.float64, device=dev)
    inv_ff = torch.as_tensor(inv_ff_np, dtype=torch.float64, device=dev)
    n_states = 1 << C

    F_hist = torch.zeros((n + 1, n_states), dtype=torch.float64, device=dev)
    F_hist[0, 0] = 1.0
    alphas = np.ones(n, dtype=np.float64)

    for i in range(n):
        ri = float(r_np[i])
        omr = 1.0 - ri
        prev = F_hist[i]
        if omr > 0.0:
            cur = (omr * float(bt_np[i])) * prev
        else:
            cur = torch.zeros_like(prev)

        if ri > 0.0:
            for c in range(C):
                rw = ri * float(Wt_np[i, c])
                if rw == 0.0:
                    continue
                hi = 1 << (C - 1 - c)
                lo = 1 << c
                cur.view(hi, 2, lo)[:, 1, :].add_(prev.view(hi, 2, lo)[:, 0, :], alpha=rw)

        alpha_i = float(cur.max().item())
        if alpha_i <= 0.0:
            alpha_i = 1.0
        alphas[i] = alpha_i
        F_hist[i + 1] = cur / alpha_i

    z_scaled = float(torch.dot(F_hist[n], inv_ff).item())
    log_z = float(
        math.log(max(z_scaled, 1e-300))
        + float(np.sum(np.log(s_vec)))
        + float(np.sum(np.log(alphas)))
    )

    M = torch.zeros((n, C), dtype=torch.float64, device=dev)
    adj = inv_ff / max(z_scaled, 1e-300)

    for i in range(n - 1, -1, -1):
        ri = float(r_np[i])
        omr = 1.0 - ri
        adj_hat = adj / alphas[i]
        prev = F_hist[i]

        if omr > 0.0:
            grad_wt_out = (omr * float(torch.dot(adj_hat, prev).item())) / float(C)
        else:
            grad_wt_out = 0.0

        if i > 0:
            if omr > 0.0:
                prev_adj = (omr * float(bt_np[i])) * adj_hat
            else:
                prev_adj = torch.zeros_like(adj_hat)
        else:
            prev_adj = adj_hat  # unused

        for c in range(C):
            hi = 1 << (C - 1 - c)
            lo = 1 << c
            adj_v1 = adj_hat.view(hi, 2, lo)[:, 1, :]
            prev_v0 = prev.view(hi, 2, lo)[:, 0, :]
            inlier_dot = ri * float(torch.sum(adj_v1 * prev_v0).item()) if ri > 0.0 else 0.0
            M[i, c] = Wt[i, c] * (grad_wt_out + inlier_dot)
            if i > 0 and ri > 0.0:
                rw = ri * float(Wt_np[i, c])
                if rw != 0.0:
                    prev_adj.view(hi, 2, lo)[:, 0, :].add_(adj_v1, alpha=rw)

        if i > 0:
            adj = prev_adj

    return M.detach().cpu().numpy(), log_z


def _robust_dp_dual_rows_numpy(
    Wt: np.ndarray,
    bt: np.ndarray,
    r: np.ndarray,
    s_vec: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Exact O(C * n * 2^{n-1}) dual row-subset DP when n < C (e.g. partial groups m <= 11).
    Produces bit-for-bit identical Z_G^robust and reverse-DP marginals M_{i,c} (to ~1e-14)
    as the 2^C class-subset recurrence, including exact derivative through b_i.
    """
    n, C = Wt.shape
    assert n <= C
    n_row_states = 1 << n
    pop_n, _ = _get_popcount_and_inv_ff(n)

    ff_c = np.array([falling_factorial(C, k) for k in range(n + 1)], dtype=np.float64)
    inv_ff_mask = 1.0 / ff_c[pop_n]

    # Terminal weight omega(T) = (1 / (C)_{|T|}) * prod_{i not in T} ((1 - r_i) * bt[i])
    out_factor = (1.0 - r) * bt
    omega = inv_ff_mask.copy()
    for i in range(n):
        hi = 1 << (n - 1 - i)
        lo = 1 << i
        omega.reshape(hi, 2, lo)[:, 0, :] *= out_factor[i]

    G_hist = np.zeros((C + 1, n_row_states), dtype=np.float64)
    G_hist[0, 0] = 1.0
    alphas = np.ones(C, dtype=np.float64)

    for c in range(C):
        prev = G_hist[c]
        cur = prev.copy()
        for i in range(n):
            rw = float(r[i] * Wt[i, c])
            if rw == 0.0:
                continue
            hi = 1 << (n - 1 - i)
            lo = 1 << i
            cur.reshape(hi, 2, lo)[:, 1, :] += rw * prev.reshape(hi, 2, lo)[:, 0, :]
        alpha_c = float(np.max(cur))
        if alpha_c <= 0.0:
            alpha_c = 1.0
        alphas[c] = alpha_c
        G_hist[c + 1] = cur / alpha_c

    G_final = G_hist[C]
    z_scaled = float(np.dot(omega, G_final))
    log_z = float(
        math.log(max(z_scaled, 1e-300))
        + float(np.sum(np.log(s_vec)))
        + float(np.sum(np.log(alphas)))
    )

    M = np.zeros((n, C), dtype=np.float64)
    # 1. Exact outlier branch derivative wrt bt[i] = (1/C) sum_c Wt[i, c]:
    # For T' with i not in T': d omega(T') / d bt[i] = (1 - r_i) * (C - |T'|) * omega(T' U {i})
    grad_wt_outlier = np.zeros(n, dtype=np.float64)
    for i in range(n):
        omr = 1.0 - float(r[i])
        if omr <= 0.0:
            continue
        hi = 1 << (n - 1 - i)
        lo = 1 << i
        g_v0 = G_final.reshape(hi, 2, lo)[:, 0, :]
        pop_v0 = pop_n.reshape(hi, 2, lo)[:, 0, :]
        om_v1 = omega.reshape(hi, 2, lo)[:, 1, :]
        db_i = omr * float(np.sum((float(C) - pop_v0) * om_v1 * g_v0)) / max(z_scaled, 1e-300)
        grad_wt_outlier[i] = db_i / float(C)

    # 2. Reverse-DP adjoint over classes c = C-1 .. 0 for inlier branch
    adj = omega / max(z_scaled, 1e-300)
    for c in range(C - 1, -1, -1):
        adj_hat = adj / alphas[c]
        prev = G_hist[c]
        prev_adj = adj_hat.copy() if c > 0 else adj_hat
        for i in range(n):
            ri = float(r[i])
            hi = 1 << (n - 1 - i)
            lo = 1 << i
            adj_v1 = adj_hat.reshape(hi, 2, lo)[:, 1, :]
            prev_v0 = prev.reshape(hi, 2, lo)[:, 0, :]
            inlier_dot = ri * float(np.sum(adj_v1 * prev_v0)) if ri > 0.0 else 0.0
            M[i, c] = Wt[i, c] * (grad_wt_outlier[i] + inlier_dot)
            if c > 0 and ri > 0.0:
                rw = ri * float(Wt[i, c])
                if rw != 0.0:
                    prev_adj.reshape(hi, 2, lo)[:, 0, :] += rw * adj_v1
        if c > 0:
            adj = prev_adj

    return M, log_z


def robust_outlier_permanent_marginals(
    q0: np.ndarray,
    r: Optional[np.ndarray] = None,
    return_log_z: bool = True,
    use_torch: bool = False,
    allow_dual_fastpath: bool = False,
    torch_device: Optional[str] = None,
) -> Union[Tuple[np.ndarray, float], np.ndarray]:
    """
    Codex Sec. 4.1 Exact Robust Independent-Outlier Subset-DP Permanent & Reverse-DP Marginals.

    Recurrence over 2^C bitmasks (2^18 = 262,144 for C = 18) in vectorized float64:
        F_0(empty) = 1
        F_i(S) = (1 - r_i) * b_i * F_{i-1}(S) + r_i * sum_{c in S} W_{i,c} * F_{i-1}(S \\ {c})
    with:
        W_{i,c} = C * q_{i,c}^0,
        b_i     = (1 / C) * sum_{c=1}^C W_{i,c},
        Z_G^robust = sum_{S subseteq [C]} F_n(S) / (C)_{|S|}.

    Exact conditional class marginals are computed via reverse-DP differentiation:
        M_{i,c} = d log(Z_G^robust) / d log(W_{i,c}),
    retaining the exact dependence of b_i on W_{i,c} for the (1 - r_i) independent-outlier branch.

    Satisfies all 5 Codex Sec. 4.1 mathematical guarantees:
      1. Exact gradient match: M_{i,c} == d log Z_G^robust / d log W_{i,c} (< 1e-10 vs finite diff).
      2. Complete fallback: r_i = 0 for all i => M_{i,c} == q_{i,c}^0 / sum_{c'} q_{i,c'}^0.
      3. Trusted-group recovery: r_i = 1 for all i => exact rectangular permanent marginals.
      4. Singleton identity: n = 1 => M_{0,c} == q_{0,c}^0 / sum_{c'} q_{0,c'}^0 for ANY r_0 in [0, 1].
      5. Neutral evidence: uniform q_{i,c}^0 = 1 / C (n <= C) => Z_G^robust == 1.0 (log_z == 0.0).
    """
    q0_arr = np.asarray(q0, dtype=np.float64)
    if q0_arr.ndim != 2:
        raise ValueError(f"Expected 2D array q0 of shape (n, C), got shape {q0_arr.shape}")
    n, C = q0_arr.shape
    if C < 1 or C > 24:
        raise ValueError(f"Expected 1 <= C <= 24 for exact subset-DP permanent, got C={C}")
    if n == 0:
        empty_m = np.zeros((0, C), dtype=np.float64)
        return (empty_m, 0.0) if return_log_z else empty_m

    if r is None:
        r_arr = np.ones(n, dtype=np.float64)
    else:
        r_arr = np.clip(np.asarray(r, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if len(r_arr) != n:
            raise ValueError(f"Length of r ({len(r_arr)}) must match rows of q0 ({n})")

    # W_{i,c} = C * q_{i,c}^0 (do NOT row-normalize q0 so d log Z / d log W_{i,c} retains b_i sensitivity!)
    W = float(C) * np.maximum(q0_arr, 1e-300)

    # Detached positive per-row scale s_i keeps DP values O(1) while preserving homogeneity of degree 1
    s_vec = np.maximum(np.mean(W, axis=1), 1e-300)
    Wt = W / s_vec[:, None]
    bt = np.mean(Wt, axis=1)  # equals 1.0 numerically, while explicit dependence on Wt is differentiated below

    if allow_dual_fastpath and n <= min(11, C - 1):
        M, log_z = _robust_dp_dual_rows_numpy(Wt, bt, r_arr, s_vec)
        return (M, log_z) if return_log_z else M

    if use_torch and _HAS_TORCH:
        M, log_z = _robust_dp_torch(Wt, bt, r_arr, s_vec, device=torch_device)
        return (M, log_z) if return_log_z else M

    _, inv_ff = _get_popcount_and_inv_ff(C)
    n_states = 1 << C
    half_states = 1 << max(C - 1, 0)
    scratch = np.empty(half_states, dtype=np.float64)
    F_hist = np.zeros((n + 1, n_states), dtype=np.float64)
    F_hist[0, 0] = 1.0
    alphas = np.ones(n, dtype=np.float64)

    for i in range(n):
        ri = float(r_arr[i])
        omr = 1.0 - ri
        prev = F_hist[i]
        if omr > 0.0:
            cur = (omr * float(bt[i])) * prev
        else:
            cur = np.zeros_like(prev)

        if ri > 0.0:
            w_row = Wt[i]
            for c in range(C):
                rw = ri * float(w_row[c])
                if rw == 0.0:
                    continue
                lo = 1 << c
                if lo <= 8:
                    step = lo << 1
                    seg_len = half_states // lo
                    sc_1d = scratch[:seg_len]
                    for off in range(lo):
                        np.multiply(prev[off::step], rw, out=sc_1d)
                        cur[lo + off :: step] += sc_1d
                else:
                    hi = 1 << (C - 1 - c)
                    sc_2d = scratch.reshape(hi, lo)
                    np.multiply(prev.reshape(hi, 2, lo)[:, 0, :], rw, out=sc_2d)
                    cur.reshape(hi, 2, lo)[:, 1, :] += sc_2d

        alpha_i = float(np.max(cur))
        if alpha_i <= 0.0:
            alpha_i = 1.0
        alphas[i] = alpha_i
        F_hist[i + 1] = cur / alpha_i

    z_scaled = float(np.dot(F_hist[n], inv_ff))
    log_z = float(
        math.log(max(z_scaled, 1e-300))
        + float(np.sum(np.log(s_vec)))
        + float(np.sum(np.log(alphas)))
    )

    # Exact Reverse-DP Adjoint Pass (zero inner-loop heap allocations via preallocated `scratch`)
    M = np.zeros((n, C), dtype=np.float64)
    adj = inv_ff / max(z_scaled, 1e-300)

    for i in range(n - 1, -1, -1):
        ri = float(r_arr[i])
        omr = 1.0 - ri
        adj_hat = adj / alphas[i]
        prev = F_hist[i]

        # Outlier branch derivative through b_i = (1 / C) * sum_{c'=0}^{C-1} W_{i,c'}
        if omr > 0.0:
            grad_wt_outlier = (omr * float(np.dot(adj_hat, prev))) / float(C)
        else:
            grad_wt_outlier = 0.0

        if i > 0:
            if omr > 0.0:
                prev_adj = (omr * float(bt[i])) * adj_hat
            else:
                prev_adj = np.zeros_like(adj_hat)
        else:
            prev_adj = adj_hat  # unused when i == 0

        w_row = Wt[i]
        for c in range(C):
            lo = 1 << c
            if lo <= 8:
                step = lo << 1
                seg_len = half_states // lo
                sc_1d = scratch[:seg_len]
                if ri > 0.0:
                    acc_dot = 0.0
                    for off in range(lo):
                        acc_dot += float(np.dot(adj_hat[lo + off :: step], prev[off::step]))
                    inlier_dot = ri * acc_dot
                else:
                    inlier_dot = 0.0
                M[i, c] = w_row[c] * (grad_wt_outlier + inlier_dot)
                if i > 0 and ri > 0.0:
                    rw = ri * float(w_row[c])
                    if rw != 0.0:
                        for off in range(lo):
                            np.multiply(adj_hat[lo + off :: step], rw, out=sc_1d)
                            prev_adj[off::step] += sc_1d
            else:
                hi = 1 << (C - 1 - c)
                sc_2d = scratch.reshape(hi, lo)
                adj_v1 = adj_hat.reshape(hi, 2, lo)[:, 1, :]
                prev_v0 = prev.reshape(hi, 2, lo)[:, 0, :]
                if ri > 0.0:
                    np.multiply(adj_v1, prev_v0, out=sc_2d)
                    inlier_dot = ri * float(np.sum(sc_2d))
                else:
                    inlier_dot = 0.0
                M[i, c] = w_row[c] * (grad_wt_outlier + inlier_dot)
                if i > 0 and ri > 0.0:
                    rw = ri * float(w_row[c])
                    if rw != 0.0:
                        np.multiply(adj_v1, rw, out=sc_2d)
                        prev_adj.reshape(hi, 2, lo)[:, 0, :] += sc_2d

        if i > 0:
            adj = prev_adj

    return (M, log_z) if return_log_z else M


def compute_top2_margin(probs: np.ndarray) -> np.ndarray:
    """Compute top-1 minus top-2 probability margin delta_i in [0, 1] for each row."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-300)
    if p.shape[1] < 2:
        return np.ones(len(p), dtype=np.float64)
    part = np.partition(p, kth=p.shape[1] - 2, axis=1)
    return np.maximum(part[:, -1] - part[:, -2], 0.0)


def singleton_safety_weight_bound(q0: np.ndarray, safety_factor: float = 0.98) -> np.ndarray:
    """
    Codex Sec. 4.3 deterministic singleton-safety risk bound:
        w_i < delta_i / (1 + delta_i),
    where delta_i = q_{i,(1)}^0 - q_{i,(2)}^0 is the independent posterior's top-2 margin.
    Any convex combination q_i^final = (1 - w_i) q_i^0 + w_i M_i with w_i <= safety_factor * delta_i / (1 + delta_i)
    (0 <= safety_factor < 1) is DETERMINISTICALLY guaranteed to preserve argmax_c q_i^0 for ANY M_i on the simplex.
    """
    if not (0.0 <= safety_factor < 1.0):
        raise ValueError(f"safety_factor must lie in [0, 1), got {safety_factor}")
    delta = compute_top2_margin(q0)
    return safety_factor * (delta / (1.0 + delta))


def apply_singleton_safety_blend(
    q0: np.ndarray,
    M_bar: np.ndarray,
    group_confidence: np.ndarray,
    low_conf_threshold: float = 0.55,
    high_conf_weight: float = 1.0,
    safety_factor: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine unary posterior q0 and partition-averaged marginals M_bar:
        q_i^final = (1 - w_i) * q_i^0 + w_i * M_bar_i.
    Whenever group_confidence[i] < low_conf_threshold, deterministically clamp
        w_i <= safety_factor * delta_i / (1 + delta_i) < delta_i / (1 + delta_i)
    so low-confidence / singleton-like items CANNOT flip away from their independent argmax!

    Returns:
        q_final: (N, C) blended posterior
        w_eff:   (N,) effective combination weight per passage
        is_clamped: (N,) bool mask indicating rows protected by the singleton-safety bound
    """
    q0_n = np.asarray(q0, dtype=np.float64)
    q0_n = q0_n / np.maximum(q0_n.sum(axis=1, keepdims=True), 1e-300)
    M_n = np.asarray(M_bar, dtype=np.float64)
    M_n = M_n / np.maximum(M_n.sum(axis=1, keepdims=True), 1e-300)
    conf = np.clip(np.asarray(group_confidence, dtype=np.float64).reshape(-1), 0.0, 1.0)

    w_safe = singleton_safety_weight_bound(q0_n, safety_factor=safety_factor)
    is_clamped = conf < low_conf_threshold

    # Smooth ramp above low_conf_threshold up to high_conf_weight
    denom = max(1.0 - low_conf_threshold, 1e-6)
    ramp = np.clip((conf - low_conf_threshold) / denom, 0.0, 1.0)
    w_high = w_safe + ramp * (high_conf_weight - w_safe)
    w_eff = np.where(is_clamped, w_safe * (conf / max(low_conf_threshold, 1e-6)), np.clip(w_high, 0.0, 1.0))

    q_final = (1.0 - w_eff[:, None]) * q0_n + w_eff[:, None] * M_n
    q_final = q_final / np.maximum(q_final.sum(axis=1, keepdims=True), 1e-300)
    return q_final, w_eff, is_clamped


def decode_group_assignment(
    q0_group: np.ndarray,
    marginals_group: Optional[np.ndarray] = None,
    logits_group: Optional[np.ndarray] = None,
    r_group: Optional[np.ndarray] = None,
    decoder: str = "mbr_hungarian",
    group_confidence: Optional[np.ndarray] = None,
    low_conf_threshold: float = 0.0,
    safety_factor: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Codex Sec. 3.4 & 4.3 Group Assignment Decoder supporting all 3 decoders:
      - `map_hungarian`:   argmax_{pi injective} sum_i S_{i, pi(i)} (Hungarian on log-scores)
      - `marginal_argmax`: argmax_c q_{i,c}^final (Bayes optimal when duplicates allowed)
      - `mbr_hungarian`:   argmax_{pi injective} sum_i M_{i, pi(i)} (Bayes optimal injective accuracy!)

    When `low_conf_threshold > 0` and `group_confidence` has low-confidence rows, applies Codex's
    deterministic singleton-safety risk bound `w_i < delta_i / (1 + delta_i)`: clamped rows keep their
    guaranteed unary argmax while active high-confidence inliers are decoded injectively.

    Returns:
        pred_idx: (n,) integer class indices in 0 .. C-1
        q_final:  (n, C) effective posterior matrix
    """
    q0_g = np.asarray(q0_group, dtype=np.float64)
    q0_g = q0_g / np.maximum(q0_g.sum(axis=1, keepdims=True), 1e-300)
    n, C = q0_g.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, C), dtype=np.float64)

    if marginals_group is None:
        if decoder == "map_hungarian" and low_conf_threshold <= 0.0:
            M_g = q0_g
        else:
            M_g, _ = robust_outlier_permanent_marginals(
                q0_g, r=r_group, return_log_z=True, allow_dual_fastpath=True
            )
    else:
        M_g = np.asarray(marginals_group, dtype=np.float64)
        M_g = M_g / np.maximum(M_g.sum(axis=1, keepdims=True), 1e-300)

    if group_confidence is not None and low_conf_threshold > 0.0:
        q_final, _, is_clamped = apply_singleton_safety_blend(
            q0_g, M_g, group_confidence, low_conf_threshold=low_conf_threshold, safety_factor=safety_factor
        )
    else:
        q_final = M_g
        is_clamped = np.zeros(n, dtype=bool)

    if decoder == "marginal_argmax" or n == 1:
        return np.argmax(q_final, axis=1).astype(np.int64), q_final

    # Active rows eligible for injective assignment
    active_idx = np.where(~is_clamped)[0]
    preds = np.argmax(q_final, axis=1).astype(np.int64)
    if len(active_idx) <= 1:
        return preds, q_final

    if decoder == "map_hungarian":
        if logits_group is not None:
            S_act = np.asarray(logits_group, dtype=np.float64)[active_idx]
        else:
            S_act = np.log(np.maximum(q0_g[active_idx], 1e-300))
        if len(active_idx) <= C:
            ri, ci = linear_sum_assignment(-S_act)
            preds[active_idx[ri]] = ci.astype(np.int64)
        else:
            # More active rows than classes: assign top C injectively, remaining by argmax
            ri, ci = linear_sum_assignment(-S_act.T)
            preds[active_idx[ci]] = ri.astype(np.int64)
        return preds, q_final

    if decoder == "mbr_hungarian":
        M_act = q_final[active_idx]
        if len(active_idx) <= C:
            ri, ci = linear_sum_assignment(-M_act)
            preds[active_idx[ri]] = ci.astype(np.int64)
        else:
            ri, ci = linear_sum_assignment(-M_act.T)
            preds[active_idx[ci]] = ri.astype(np.int64)
        return preds, q_final

    raise ValueError(f"Unknown decoder={decoder!r}; expected 'map_hungarian', 'marginal_argmax', or 'mbr_hungarian'")


def decode_known_groups(
    q0: np.ndarray,
    prompt_ids: Sequence[Any],
    logits: Optional[np.ndarray] = None,
    decoder: str = "mbr_hungarian",
    temperature: float = 1.0,
    r_inlier: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decode a dataset with known (gold) prompt group IDs using any of the 3 Codex Sec. 3.4 decoders.
    Returns `(pred_indices, exact_marginals)`.
    """
    q0_arr = np.asarray(q0, dtype=np.float64)
    if logits is not None:
        S_arr = np.asarray(logits, dtype=np.float64)
    else:
        S_arr = np.log(np.maximum(q0_arr, 1e-300))

    if abs(temperature - 1.0) > 1e-9:
        q_cal = softmax(S_arr / max(temperature, 1e-4), axis=1)
    else:
        q_cal = q0_arr / np.maximum(q0_arr.sum(axis=1, keepdims=True), 1e-300)

    N, C = q_cal.shape
    preds = np.zeros(N, dtype=np.int64)
    marginals = np.zeros((N, C), dtype=np.float64)

    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid].append(idx)

    for _, idxs in by_p.items():
        g_idx = np.asarray(idxs, dtype=np.int64)
        r_g = np.full(len(g_idx), r_inlier, dtype=np.float64)
        if decoder == "map_hungarian":
            M_g = q_cal[g_idx]
        else:
            M_g, _ = robust_outlier_permanent_marginals(
                q_cal[g_idx], r=r_g, return_log_z=True, allow_dual_fastpath=True
            )
        p_g, q_g = decode_group_assignment(
            q_cal[g_idx],
            marginals_group=M_g,
            logits_group=S_arr[g_idx] / max(temperature, 1e-4),
            r_group=r_g,
            decoder=decoder,
        )
        preds[g_idx] = p_g
        marginals[g_idx] = q_g
    return preds, marginals


# =============================================================================
# 2. Cycle Decomposition & Second-Observer Complementarity Diagnostics
# =============================================================================


def audit_assignment_cycles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prompt_ids: Sequence[Any],
    classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Codex Sec. 1.2 & Sec. 12 Risk 2 Cycle Structure Decomposition.
    For each prompt group where true & predicted classes form a bijection (or injective map),
    decomposes the error mapping `true_class -> pred_class` into disjoint cycles of length 2, 3, 4, >=5
    plus open paths (when a partial group predicts a missing class).
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)

    total_errors = int(np.sum(y_t != y_p))
    errors_in_2cycles = 0
    errors_in_3cycles = 0
    errors_in_4plus_cycles = 0
    errors_in_open_paths = 0
    cycle_counts: Dict[str, int] = defaultdict(int)
    top_triangles: Dict[str, int] = defaultdict(int)
    top_swaps: Dict[str, int] = defaultdict(int)

    for _, idxs in by_p.items():
        mapping: Dict[int, int] = {}
        for i in idxs:
            if y_t[i] != y_p[i]:
                mapping[int(y_t[i])] = int(y_p[i])
        visited = set()
        for start_c in list(mapping.keys()):
            if start_c in visited:
                continue
            chain = []
            cur = start_c
            while cur in mapping and cur not in visited:
                visited.add(cur)
                chain.append(cur)
                cur = mapping[cur]
            if cur in chain:
                cyc_start = chain.index(cur)
                cyc = chain[cyc_start:]
                open_prefix = chain[:cyc_start]
                errors_in_open_paths += len(open_prefix)
                k = len(cyc)
                cycle_counts[f"{k}_cycle"] += 1
                if k == 2:
                    errors_in_2cycles += 2
                    a, b = sorted(cyc)
                    lbl = f"{classes[a]} <-> {classes[b]}" if classes is not None else f"{a}<->{b}"
                    top_swaps[lbl] += 1
                elif k == 3:
                    errors_in_3cycles += 3
                    tri = sorted(cyc)
                    lbl = " <-> ".join(str(classes[c]) if classes is not None else str(c) for c in tri)
                    top_triangles[lbl] += 1
                elif k >= 4:
                    errors_in_4plus_cycles += k
            else:
                errors_in_open_paths += len(chain)

    errors_3plus = errors_in_3cycles + errors_in_4plus_cycles
    return {
        "total_passages": int(len(y_t)),
        "total_correct": int(np.sum(y_t == y_p)),
        "accuracy": float(np.mean(y_t == y_p)),
        "total_errors": total_errors,
        "errors_in_2cycles": int(errors_in_2cycles),
        "errors_in_3cycles": int(errors_in_3cycles),
        "errors_in_4plus_cycles": int(errors_in_4plus_cycles),
        "errors_in_3plus_cycles": int(errors_3plus),
        "errors_in_open_paths": int(errors_in_open_paths),
        "frac_2cycles": float(errors_in_2cycles / max(total_errors, 1)),
        "frac_3plus_cycles": float(errors_3plus / max(total_errors, 1)),
        "cycle_counts": dict(cycle_counts),
        "top_2cycle_pairs": sorted(top_swaps.items(), key=lambda kv: -kv[1])[:10],
        "top_3cycle_triangles": sorted(top_triangles.items(), key=lambda kv: -kv[1])[:10],
    }


def compute_observer_complementarity_rescues(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: Sequence[Any],
    classes: Sequence[str],
    target_pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Codex Sec. 10 Paired Observer Complementarity Audit:
        T_{p,a,b} = S_{pa,a} + S_{pb,b} - S_{pa,b} - S_{pb,a}
        R_B = #{T_A <= 0, T_B > 0}   (Observer B rescues Observer A's swap failures)
        H_B = #{T_A > 0,  T_B <= 0}  (Observer B standalone regressions before fusion)
    """
    Sa = np.asarray(scores_a, dtype=np.float64)
    Sb = np.asarray(scores_b, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    cls_list = [str(c) for c in classes]
    c2i = {c: idx for idx, c in enumerate(cls_list)}

    if target_pairs is None:
        target_pairs = (
            ("claude-fable-5", "glm-5.3"),
            ("claude-fable-5", "glm-5.3-flash"),
            ("glm-5.3", "glm-5.3-flash"),
            ("gemini-3.7-flash", "gemini-3.8-flash"),
        )

    by_p: Dict[Any, Dict[int, int]] = defaultdict(dict)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid][int(yt[idx])] = idx

    tot_pairs = 0
    acc_a, acc_b = 0, 0
    r_b_all, h_b_all = 0, 0
    per_pair: Dict[str, Dict[str, Any]] = {}
    pair_stats: Dict[Tuple[int, int], List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])

    for _, cmap in by_p.items():
        present = sorted(cmap.keys())
        for u_i in range(len(present)):
            ca = present[u_i]
            ia = cmap[ca]
            for v_i in range(u_i + 1, len(present)):
                cb = present[v_i]
                ib = cmap[cb]
                ta = (Sa[ia, ca] + Sa[ib, cb]) - (Sa[ia, cb] + Sa[ib, ca])
                tb = (Sb[ia, ca] + Sb[ib, cb]) - (Sb[ia, cb] + Sb[ib, ca])
                tot_pairs += 1
                ok_a = ta > 0.0
                ok_b = tb > 0.0
                acc_a += int(ok_a)
                acc_b += int(ok_b)
                resc = (not ok_a) and ok_b
                hurt = ok_a and (not ok_b)
                r_b_all += int(resc)
                h_b_all += int(hurt)

                st = pair_stats[(ca, cb)]
                st[0] += 1
                st[1] += int(ok_a)
                st[2] += int(ok_b)
                st[3] += int(resc)
                st[4] += int(hurt)

    for name_a, name_b in target_pairs:
        if name_a in c2i and name_b in c2i:
            ca, cb = sorted((c2i[name_a], c2i[name_b]))
            n_tot, na, nb, rb, hb = pair_stats[(ca, cb)]
            per_pair[f"{cls_list[ca]} <-> {cls_list[cb]}"] = {
                "n_prompts": int(n_tot),
                "obs_a_correct": int(na),
                "obs_b_correct": int(nb),
                "R_B_rescues": int(rb),
                "H_B_hurts": int(hb),
                "oracle_union_correct": int(na + rb),
            }

    return {
        "total_within_prompt_pairs": int(tot_pairs),
        "obs_a_swap_acc": float(acc_a / max(tot_pairs, 1)),
        "obs_b_swap_acc": float(acc_b / max(tot_pairs, 1)),
        "R_B_total_rescues": int(r_b_all),
        "H_B_total_hurts": int(h_b_all),
        "target_pairs": per_pair,
    }


# =============================================================================
# 3. Hard-Negative Same-Prompt Pair Classifier & Multi-Partition 2-Opt Solver
#    (Codex Sec. 2.2 & Sec. 4.2 `ProbabilisticPromptPartitioner`)
# =============================================================================

PAIR_FEATURE_NAMES: Tuple[str, ...] = (
    "cos_L23",
    "cos_L13",
    "cos_L5",
    "cos_L23_voice_deconf",
    "cos_L5_voice_deconf",
    "recip_nn_score",
    "is_mutual_top17",
    "shared_nn_frac",
    "sim_minus_rank18_gap",
    "soft_voice_collision_prob",
    "soft_voice_top1_match",
    "cos_word_tfidf",
    "cos_char_tfidf",
    "rare_entity_overlap",
    "num_equation_overlap",
    "code_identifier_overlap",
)

_RE_MID_ENTITY = re.compile(r"(?<![.?!\n]\s)(?<!^)\b[A-Z][a-zA-Z0-9_-]{2,}\b|\b[A-Z]{2,}[0-9]*\b")
_RE_NUM_EQ = re.compile(r"\b\d+(?:\.\d+)?\b|\\[a-zA-Z]+|[=<>±×÷∑∏∫√^]+")
_RE_CODE_ID = re.compile(
    r"`[^`\n]{1,40}`|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][a-zA-Z0-9]*\b|\b[a-zA-Z_][a-zA-Z0-9_]*\("
)


def _l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    X_f = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X_f, axis=1, keepdims=True)
    return X_f / np.maximum(norms, 1e-8)


def _extract_structured_token_sets(
    texts: Sequence[str],
) -> Tuple[List[frozenset], List[frozenset], List[frozenset], Dict[str, float]]:
    """Extract rare named-entity, number/equation, and code-identifier sets + IDF weights."""
    ent_sets: List[frozenset] = []
    num_sets: List[frozenset] = []
    code_sets: List[frozenset] = []
    df_ent: Dict[str, int] = defaultdict(int)
    n_docs = max(len(texts), 1)

    for raw in texts:
        s = str(raw)
        ents = frozenset(m.group(0) for m in _RE_MID_ENTITY.finditer(s))
        nums = frozenset(m.group(0) for m in _RE_NUM_EQ.finditer(s))
        codes = frozenset(m.group(0).strip("`(").lower() for m in _RE_CODE_ID.finditer(s))
        ent_sets.append(ents)
        num_sets.append(nums)
        code_sets.append(codes)
        for tok in ents:
            df_ent[tok] += 1

    idf_ent = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df_ent.items()}
    return ent_sets, num_sets, code_sets, idf_ent


def _weighted_dice(a: frozenset, b: frozenset, weights: Optional[Dict[str, float]] = None) -> float:
    if not a or not b:
        return 0.0
    inter = a & b
    if not inter:
        return 0.0
    if weights is None:
        return (2.0 * len(inter)) / float(len(a) + len(b))
    w_inter = sum(weights.get(t, 1.0) for t in inter)
    w_tot = sum(weights.get(t, 1.0) for t in a) + sum(weights.get(t, 1.0) for t in b)
    return (2.0 * w_inter) / max(w_tot, 1e-8)


class ProbabilisticPromptPartitioner:
    """
    Codex Sec. 2.2 & Sec. 4.2 Hard-Negative Same-Prompt Pair Classifier + Multi-Partition 2-Opt Solver.

    Key design properties:
      1. Shrunken Voice Deconfounding (`lambda_voice = 0.30`):
             x_tilde_i = x_i - lambda * sum_c q_{i,c}^0 * mu_c
         while keeping raw `L23`, `L13`, `L5` cosines alongside deconfounded cosines.
      2. Lexical & Technical Disambiguation (when `texts` supplied):
         word (1,2)-gram TF-IDF, char_wb (3,5)-gram TF-IDF, rare named-entity IDF-Dice overlap,
         number/equation token overlap, and code-identifier overlap.
      3. Local Graph & Soft Voice-Collision Features:
         reciprocal NN rank, mutual top-17 indicator, shared-NN fraction, rank-18 similarity gap,
         and SOFT (never hard cannot-link!) voice-posterior collision `sum_c q_{i,c}^0 q_{j,c}^0`.
      4. Hard-Negative Pair Training (`1 positive : 4 hard nearby-prompt negatives : 2 random negatives`)
         with prompt-disjoint threshold & group-size prior calibration (`A(G) = b_{|G|} + (tau/(|G|-1)) sum a_{ij}`,
         `A({i}) = b_1`), ensuring clean abstention on `m = 1` singleton batches!
      5. Multi-Partition Generation + 2-Opt Exchange / Fiedler-KL Pair-Bisection / Split / Merge Moves
         + Per-Row Inlier Probability `r_i` + Marginal Averaging across Top Candidate Partitions!
    """

    def __init__(
        self,
        n_classes: int = 18,
        max_group_size: int = 18,
        lambda_voice: float = 0.30,
        hard_neg_ratio: int = 4,
        rand_neg_ratio: int = 2,
        candidate_k: int = 48,
        tau_group: float = 1.0,
        eta_voice_log_z: float = 0.05,
        n_partitions: int = 4,
        logreg_c: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.n_classes = int(n_classes)
        self.max_group_size = int(max_group_size)
        self.lambda_voice = float(lambda_voice)
        self.hard_neg_ratio = int(hard_neg_ratio)
        self.rand_neg_ratio = int(rand_neg_ratio)
        self.candidate_k = int(candidate_k)
        self.tau_group = float(tau_group)
        self.eta_voice_log_z = float(eta_voice_log_z)
        self.n_partitions = int(n_partitions)
        self.logreg_c = float(logreg_c)
        self.seed = int(seed)

        self.global_mean_L23_: Optional[np.ndarray] = None
        self.global_mean_L13_: Optional[np.ndarray] = None
        self.global_mean_L5_: Optional[np.ndarray] = None
        self.mu_voice_L23_: Optional[np.ndarray] = None
        self.mu_voice_L5_: Optional[np.ndarray] = None
        self.word_vec_: Optional[TfidfVectorizer] = None
        self.char_vec_: Optional[TfidfVectorizer] = None

        self.feat_mean_emb_: Optional[np.ndarray] = None
        self.feat_std_emb_: Optional[np.ndarray] = None
        self.clf_emb_: Optional[LogisticRegression] = None

        self.feat_mean_full_: Optional[np.ndarray] = None
        self.feat_std_full_: Optional[np.ndarray] = None
        self.clf_full_: Optional[LogisticRegression] = None

        self.prior_logit_offset_emb_: float = 0.0
        self.prior_logit_offset_full_: float = 0.0
        self.b_size_: np.ndarray = np.zeros(self.max_group_size + 1, dtype=np.float64)
        self.inlier_logit_bias_: float = 0.5
        self.inlier_logit_scale_: float = 1.0
        self.is_fitted_: bool = False

    @staticmethod
    def _unpack_views(views: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        l23 = views.get("L23")
        if l23 is None:
            raise KeyError("views dict must include 'L23' embeddings")
        l5 = views.get("L5", l23)
        l13 = views.get("L13", l23)
        return (
            np.asarray(l23, dtype=np.float32),
            np.asarray(l13, dtype=np.float32),
            np.asarray(l5, dtype=np.float32),
        )

    def _fit_voice_shifts(
        self,
        X: np.ndarray,
        y: np.ndarray,
        prompt_ids: Sequence[Any],
    ) -> np.ndarray:
        """Codex Sec. 2.2 Stage B: estimate centered within-prompt model shifts mu_c."""
        N, D = X.shape
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for i, pid in enumerate(prompt_ids):
            by_p[pid].append(i)

        mu = np.zeros((self.n_classes, D), dtype=np.float64)
        counts = np.zeros(self.n_classes, dtype=np.float64)
        for _, idxs in by_p.items():
            if len(idxs) < 2:
                continue
            g = np.asarray(idxs, dtype=np.int64)
            xg = X[g].astype(np.float64)
            pg_mean = xg.mean(axis=0, keepdims=True)
            res = xg - pg_mean
            for loc_i, glob_i in enumerate(g):
                c = int(y[glob_i])
                if 0 <= c < self.n_classes:
                    mu[c] += res[loc_i]
                    counts[c] += 1.0

        valid = counts > 0
        mu[valid] /= counts[valid, None]
        mu -= mu.mean(axis=0, keepdims=True)
        return mu.astype(np.float32)

    def _build_size_prior(self) -> np.ndarray:
        """
        Codex Sec. 2.2 Stage C & Sec. 3.2 Group-Size Log-Prior b_{|G|}:
          - `b_1 = 0.0, b_2 = 0.0`: two singletons `{i} + {j}` ONLY merge when `a_{ij} > 0`
            (guaranteeing clean abstention on `m = 1` singleton batches!).
          - For `n >= 3`, `b_n = 2.2 * (n - 2)` provides super-additive merge incentive
            (`b_{k1 + k2} - (b_{k1} + b_{k2}) = +2.2 > 0` for `k1, k2 >= 2`) so cohesive sub-cliques
            of the same prompt coalesce cleanly under `1 / (|G| - 1)` normalization across `m = 6..18`!
        """
        C = self.max_group_size
        b = np.zeros(C + 1, dtype=np.float64)
        for n in range(3, C + 1):
            b[n] = 2.2 * float(n - 2)
        return b

    def _compute_dense_similarity_components(
        self,
        views: Dict[str, np.ndarray],
        q0: np.ndarray,
        texts: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Precompute cosine & lexical matrices on an evaluation or mini-world batch of size N."""
        X23, X13, X5 = self._unpack_views(views)
        if self.global_mean_L23_ is not None:
            X23 = X23 - self.global_mean_L23_
        if self.global_mean_L13_ is not None and X13.shape[1] == self.global_mean_L13_.shape[1]:
            X13 = X13 - self.global_mean_L13_
        if self.global_mean_L5_ is not None and X5.shape[1] == self.global_mean_L5_.shape[1]:
            X5 = X5 - self.global_mean_L5_
        N = len(X23)
        q0_f = np.asarray(q0, dtype=np.float32)
        q0_f = q0_f / np.maximum(q0_f.sum(axis=1, keepdims=True), 1e-8)

        U23 = _l2_normalize_rows(X23)
        U13 = _l2_normalize_rows(X13)
        U5 = _l2_normalize_rows(X5)

        if self.mu_voice_L23_ is not None:
            X23_d = X23 - self.lambda_voice * (q0_f @ self.mu_voice_L23_)
            X5_d = X5 - self.lambda_voice * (q0_f @ self.mu_voice_L5_)
        else:
            X23_d, X5_d = X23, X5
        U23_d = _l2_normalize_rows(X23_d)
        U5_d = _l2_normalize_rows(X5_d)

        cos23 = np.clip(U23 @ U23.T, -1.0, 1.0)
        cos13 = np.clip(U13 @ U13.T, -1.0, 1.0)
        cos5 = np.clip(U5 @ U5.T, -1.0, 1.0)
        cos23_d = np.clip(U23_d @ U23_d.T, -1.0, 1.0)
        cos5_d = np.clip(U5_d @ U5_d.T, -1.0, 1.0)

        has_texts = texts is not None and self.word_vec_ is not None and self.char_vec_ is not None
        if has_texts:
            assert texts is not None
            W_tf = self.word_vec_.transform(texts)
            C_tf = self.char_vec_.transform(texts)
            cos_word = np.asarray((W_tf @ W_tf.T).todense(), dtype=np.float32)
            cos_char = np.asarray((C_tf @ C_tf.T).todense(), dtype=np.float32)
            ent_s, num_s, code_s, idf_ent = _extract_structured_token_sets(texts)
            S_base = 0.50 * cos23_d + 0.18 * cos13 + 0.07 * cos5_d + 0.25 * cos_word
        else:
            cos_word = None
            cos_char = None
            ent_s, num_s, code_s, idf_ent = [], [], [], {}
            S_base = 0.70 * cos23_d + 0.22 * cos13 + 0.08 * cos5_d

        # Directed ranks & top-K neighbor structures
        S_work = S_base.copy()
        np.fill_diagonal(S_work, -1e9)
        order_desc = np.argsort(-S_work, axis=1)  # (N, N)
        ranks = np.empty_like(order_desc, dtype=np.int32)
        row_idx = np.arange(N)[:, None]
        ranks[row_idx, order_desc] = np.arange(1, N + 1, dtype=np.int32)[None, :]

        # Multi-scale shared nearest-neighbor fraction across k in {5, 11, 17}
        # (size-invariant across partial m=6, m=12, m=15, and complete m=18 prompt groups!)
        shared_multi = np.zeros((N, N), dtype=np.float32)
        for k_scale in (5, 11, 17):
            k_eff = min(k_scale, max(1, N - 1))
            tk_m = (ranks <= k_eff).astype(np.float32)
            np.fill_diagonal(tk_m, 0.0)
            in_both = tk_m + tk_m.T
            sh_k = ((tk_m @ tk_m.T) + in_both) / float(k_eff + 1)
            shared_multi = np.maximum(shared_multi, sh_k)

        k_nn = min(self.max_group_size - 1, max(1, N - 1))
        top_k_mask = (ranks <= k_nn).astype(np.float32)
        np.fill_diagonal(top_k_mask, 0.0)

        bg_rank_pos = min(max(self.max_group_size, N // 10), max(0, N - 1))
        sim_rank18 = S_work[np.arange(N), order_desc[:, bg_rank_pos]]

        top1_cls = np.argmax(q0_f, axis=1)
        top1_prob = np.max(q0_f, axis=1)

        return {
            "N": N,
            "q0": q0_f,
            "cos23": cos23,
            "cos13": cos13,
            "cos5": cos5,
            "cos23_d": cos23_d,
            "cos5_d": cos5_d,
            "has_texts": has_texts,
            "cos_word": cos_word,
            "cos_char": cos_char,
            "ent_s": ent_s,
            "num_s": num_s,
            "code_s": code_s,
            "idf_ent": idf_ent,
            "S_base": S_base,
            "order_desc": order_desc,
            "ranks": ranks,
            "k_nn": k_nn,
            "top_k_mask": top_k_mask,
            "shared_multi": shared_multi,
            "sim_rank18": sim_rank18,
            "top1_cls": top1_cls,
            "top1_prob": top1_prob,
        }

    def _extract_pair_features(
        self,
        comp: Dict[str, Any],
        idx_i: np.ndarray,
        idx_j: np.ndarray,
    ) -> np.ndarray:
        """Vectorized 16-D pair feature extractor for candidate pairs (idx_i, idx_j)."""
        m = len(idx_i)
        F = np.zeros((m, len(PAIR_FEATURE_NAMES)), dtype=np.float32)
        if m == 0:
            return F

        F[:, 0] = comp["cos23"][idx_i, idx_j]
        F[:, 1] = comp["cos13"][idx_i, idx_j]
        F[:, 2] = comp["cos5"][idx_i, idx_j]
        F[:, 3] = comp["cos23_d"][idx_i, idx_j]
        F[:, 4] = comp["cos5_d"][idx_i, idx_j]

        rij = comp["ranks"][idx_i, idx_j].astype(np.float32)
        rji = comp["ranks"][idx_j, idx_i].astype(np.float32)
        F[:, 5] = 0.5 * (1.0 / (1.0 + rij / 8.0) + 1.0 / (1.0 + rji / 8.0))
        F[:, 6] = ((rij <= 17.0) & (rji <= 17.0)).astype(np.float32)

        F[:, 7] = comp["shared_multi"][idx_i, idx_j]

        s_ij = comp["S_base"][idx_i, idx_j]
        r18 = comp["sim_rank18"]
        F[:, 8] = 0.5 * ((s_ij - r18[idx_i]) + (s_ij - r18[idx_j]))

        q0 = comp["q0"]
        F[:, 9] = np.sum(q0[idx_i] * q0[idx_j], axis=1)
        same_top1 = (comp["top1_cls"][idx_i] == comp["top1_cls"][idx_j]).astype(np.float32)
        F[:, 10] = same_top1 * np.minimum(comp["top1_prob"][idx_i], comp["top1_prob"][idx_j])

        if comp["has_texts"]:
            F[:, 11] = comp["cos_word"][idx_i, idx_j]
            F[:, 12] = comp["cos_char"][idx_i, idx_j]
            ent_s = comp["ent_s"]
            num_s = comp["num_s"]
            code_s = comp["code_s"]
            idf_ent = comp["idf_ent"]
            for k in range(m):
                u = int(idx_i[k])
                v = int(idx_j[k])
                F[k, 13] = _weighted_dice(ent_s[u], ent_s[v], idf_ent)
                F[k, 14] = _weighted_dice(num_s[u], num_s[v], None)
                F[k, 15] = _weighted_dice(code_s[u], code_s[v], None)
        return F

    def _sample_hard_negative_pairs_in_world(
        self,
        comp: Dict[str, Any],
        prompt_ids_world: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Codex Sec. 2.2 Stage A pair sampling inside a realistic prompt mini-world:
            1 positive : 4 hard nearby-prompt negatives : 2 random negatives.
        """
        N = comp["N"]
        order_desc = comp["order_desc"]

        pos_i_l, pos_j_l = [], []
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for idx, pid in enumerate(prompt_ids_world):
            by_p[pid].append(idx)

        for _, idxs in by_p.items():
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    u, v = idxs[a_i], idxs[b_i]
                    pos_i_l.append(min(u, v))
                    pos_j_l.append(max(u, v))

        if not pos_i_l:
            return np.zeros((0, len(PAIR_FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.int64)

        pos_i = np.asarray(pos_i_l, dtype=np.int64)
        pos_j = np.asarray(pos_j_l, dtype=np.int64)
        n_pos = len(pos_i)

        # Collect cross-prompt neighbors from the actual inference candidate graph (ranks <= candidate_k)
        hard_pool_u, hard_pool_v = [], []
        k_hard_graph = min(self.candidate_k, max(1, N - 1))
        for u in range(N):
            pu = prompt_ids_world[u]
            for v in order_desc[u, :k_hard_graph]:
                v_int = int(v)
                if v_int == u or prompt_ids_world[v_int] == pu:
                    continue
                a, b = (u, v_int) if u < v_int else (v_int, u)
                hard_pool_u.append(a)
                hard_pool_v.append(b)

        n_hard_target = self.hard_neg_ratio * n_pos
        if hard_pool_u:
            hp_pairs = np.column_stack([hard_pool_u, hard_pool_v])
            _, uniq_idx = np.unique(hp_pairs[:, 0] * N + hp_pairs[:, 1], return_index=True)
            hp_pairs = hp_pairs[uniq_idx]
            # Uniform sample over candidate-graph cross-prompt neighbors avoids top-tail selection-bias sign inversion!
            replace_h = len(hp_pairs) < n_hard_target
            picked_h = rng.choice(len(hp_pairs), size=n_hard_target, replace=replace_h)
            hard_i = hp_pairs[picked_h, 0]
            hard_j = hp_pairs[picked_h, 1]
        else:
            hard_i = np.zeros(0, dtype=np.int64)
            hard_j = np.zeros(0, dtype=np.int64)

        # Random cross-prompt negatives (2x positives)
        n_rand_target = self.rand_neg_ratio * n_pos
        rand_u = rng.integers(0, N, size=n_rand_target * 2)
        rand_v = rng.integers(0, N, size=n_rand_target * 2)
        diff_mask = (rand_u != rand_v) & (prompt_ids_world[rand_u] != prompt_ids_world[rand_v])
        ru = np.minimum(rand_u[diff_mask], rand_v[diff_mask])[:n_rand_target]
        rv = np.maximum(rand_u[diff_mask], rand_v[diff_mask])[:n_rand_target]

        all_i = np.concatenate([pos_i, hard_i, ru])
        all_j = np.concatenate([pos_j, hard_j, rv])
        y_pair = np.concatenate([
            np.ones(len(pos_i), dtype=np.int64),
            np.zeros(len(hard_i) + len(ru), dtype=np.int64),
        ])
        X_pair = self._extract_pair_features(comp, all_i, all_j)
        return X_pair, y_pair

    def fit(
        self,
        views: Dict[str, np.ndarray],
        q0_oof: np.ndarray,
        y: np.ndarray,
        prompt_ids: Sequence[Any],
        texts: Optional[Sequence[str]] = None,
    ) -> "ProbabilisticPromptPartitioner":
        """
        Fit voice-deconfounding shifts, optional lexical TF-IDF vectorizers, hard-negative logistic
        pair classifier (`1 pos : 4 hard neg : 2 rand neg`), and prompt-disjoint log-odds offset `theta_0`
        strictly on training data.
        """
        rng = np.random.default_rng(self.seed)
        X23, X13, X5 = self._unpack_views(views)
        y_arr = np.asarray(y, dtype=np.int64)
        p_arr = np.asarray(prompt_ids)

        # Center anisotropic transformer representation cone strictly on training corpus!
        self.global_mean_L23_ = X23.mean(axis=0, dtype=np.float64).astype(np.float32, copy=False)[None, :]
        self.global_mean_L13_ = X13.mean(axis=0, dtype=np.float64).astype(np.float32, copy=False)[None, :]
        self.global_mean_L5_ = X5.mean(axis=0, dtype=np.float64).astype(np.float32, copy=False)[None, :]

        # Stage B: Voice deconfounding shifts strictly on centered training data
        self.mu_voice_L23_ = self._fit_voice_shifts(X23 - self.global_mean_L23_, y_arr, p_arr)
        self.mu_voice_L5_ = self._fit_voice_shifts(X5 - self.global_mean_L5_, y_arr, p_arr)
        self.b_size_ = self._build_size_prior()

        if texts is not None:
            text_list = [str(t) for t in texts]
            self.word_vec_ = TfidfVectorizer(
                ngram_range=(1, 2), max_features=25000, min_df=2, sublinear_tf=True
            ).fit(text_list)
            self.char_vec_ = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), max_features=25000, min_df=2, sublinear_tf=True
            ).fit(text_list)
        else:
            text_list = None
            self.word_vec_ = None
            self.char_vec_ = None

        # Partition training prompts into mini-worlds (~38 prompts each, matching evaluation geometry!)
        uniq_p = np.unique(p_arr)
        perm_p = rng.permutation(uniq_p)
        world_size = 38
        n_worlds = max(1, (len(perm_p) + world_size - 1) // world_size)
        p_worlds = np.array_split(perm_p, n_worlds)

        X_pairs_list, y_pairs_list, w_group_list = [], [], []
        for wi, pw in enumerate(p_worlds):
            mask = np.isin(p_arr, pw)
            idx_w = np.where(mask)[0]
            if len(idx_w) < 4:
                continue
            sub_views = {k: np.asarray(v)[idx_w] for k, v in views.items() if v is not None}
            sub_texts = [text_list[i] for i in idx_w] if text_list is not None else None
            comp_w = self._compute_dense_similarity_components(sub_views, q0_oof[idx_w], texts=sub_texts)
            Xp, yp = self._sample_hard_negative_pairs_in_world(comp_w, p_arr[idx_w], rng)
            if len(yp) > 0:
                X_pairs_list.append(Xp)
                y_pairs_list.append(yp)
                w_group_list.append(np.full(len(yp), wi, dtype=np.int64))

            # Also sample a sparse partial-group view (m_sub in {6, 11}) of the same training prompts
            # so pair log-odds remain calibrated across m = 18, 15, 12, 6 partial batches!
            m_sub_train = 6 if (wi % 2 == 0) else 11
            by_pw_loc: Dict[Any, List[int]] = defaultdict(list)
            for g_i in idx_w:
                by_pw_loc[p_arr[g_i]].append(int(g_i))
            sparse_idx_l: List[int] = []
            for _, mems in by_pw_loc.items():
                take_k = min(m_sub_train, len(mems))
                sparse_idx_l.extend(rng.choice(mems, size=take_k, replace=False).tolist())
            idx_sp = np.asarray(sorted(sparse_idx_l), dtype=np.int64)
            if len(idx_sp) >= 8:
                sv_sp = {k: np.asarray(v)[idx_sp] for k, v in views.items() if v is not None}
                st_sp = [text_list[i] for i in idx_sp] if text_list is not None else None
                comp_sp = self._compute_dense_similarity_components(sv_sp, q0_oof[idx_sp], texts=st_sp)
                Xp_s, yp_s = self._sample_hard_negative_pairs_in_world(comp_sp, p_arr[idx_sp], rng)
                if len(yp_s) > 0:
                    X_pairs_list.append(Xp_s)
                    y_pairs_list.append(yp_s)
                    w_group_list.append(np.full(len(yp_s), wi, dtype=np.int64))

        X_all = np.vstack(X_pairs_list).astype(np.float64)
        y_all = np.concatenate(y_pairs_list)
        g_all = np.concatenate(w_group_list)
        if len(y_all) > 45000:
            sub_p_idx = rng.choice(len(y_all), size=45000, replace=False)
            X_all = X_all[sub_p_idx]
            y_all = y_all[sub_p_idx]
            g_all = g_all[sub_p_idx]

        # 1. Fit 11-feature embedding+graph+voice pair classifier (always available even when texts=None)
        emb_cols = np.arange(11, dtype=np.int64)
        Xe = X_all[:, emb_cols]
        self.feat_mean_emb_ = Xe.mean(axis=0)
        self.feat_std_emb_ = np.maximum(Xe.std(axis=0), 1e-5)
        Xe_s = (Xe - self.feat_mean_emb_) / self.feat_std_emb_
        self.clf_emb_ = self._fit_monotone_logreg(Xe_s, y_all)

        # Calibrate prior log-odds threshold theta_0 via prompt-world OOF + mini-world clustering check!
        self.prior_logit_offset_emb_ = self._calibrate_logit_offset_oof(
            Xe, y_all, g_all, views=views, q0_oof=q0_oof, p_arr=p_arr, p_worlds=p_worlds, texts=None
        )

        # 2. Fit full 16-feature (semantic + lexical + graph + voice) classifier when texts are provided
        if text_list is not None:
            self.feat_mean_full_ = X_all.mean(axis=0)
            self.feat_std_full_ = np.maximum(X_all.std(axis=0), 1e-5)
            Xf_s = (X_all - self.feat_mean_full_) / self.feat_std_full_
            self.clf_full_ = self._fit_monotone_logreg(Xf_s, y_all)
            self.prior_logit_offset_full_ = self._calibrate_logit_offset_oof(
                X_all, y_all, g_all, views=views, q0_oof=q0_oof, p_arr=p_arr, p_worlds=p_worlds, texts=text_list
            )

        self.is_fitted_ = True
        return self

    def _fit_monotone_logreg(self, Xs: np.ndarray, y: np.ndarray) -> LogisticRegression:
        """
        Sign-constrained L2-regularized logistic classifier:
          - Similarity, lexical overlap & local neighborhood features (`cols 0..8` and `11..15`) have `w_j >= 0`,
          - Soft voice-posterior collision features (`cols 9, 10`) have `w_j <= 0` (soft negative evidence,
            never `-inf` hard cannot-link!).
        Eliminates hard-negative selection-bias sign inversions and protects arbitrary singleton batches!
        """
        D = Xs.shape[1]
        y_f = y.astype(np.float64)
        l2_pen = 1.0 / max(self.logreg_c, 1e-4)

        bounds = []
        for j in range(D):
            if j in (9, 10):
                bounds.append((-8.0, 0.0))
            else:
                bounds.append((0.0, 12.0))
        bounds.append((-20.0, 20.0))  # intercept

        def _loss_and_grad(wb: np.ndarray) -> Tuple[float, np.ndarray]:
            w = wb[:D]
            b = wb[D]
            z = Xs @ w + b
            loss = float(np.mean(np.logaddexp(0.0, z) - y_f * z)) + 0.5 * (l2_pen / max(len(y_f), 1)) * float(np.dot(w, w))
            diff = (expit(z) - y_f) / float(max(len(y_f), 1))
            gw = (Xs.T @ diff) + (l2_pen / max(len(y_f), 1)) * w
            gb = float(np.sum(diff))
            return loss, np.append(gw, gb)

        w0 = np.zeros(D + 1, dtype=np.float64)
        res = minimize(_loss_and_grad, w0, jac=True, bounds=bounds, method="L-BFGS-B", options={"maxiter": 120})

        clf = LogisticRegression(C=self.logreg_c)
        clf.classes_ = np.array([0, 1], dtype=np.int64)
        clf.coef_ = res.x[:D].reshape(1, D)
        clf.intercept_ = np.array([res.x[D]], dtype=np.float64)
        return clf

    def _calibrate_logit_offset_oof(
        self,
        X_feat: np.ndarray,
        y_pair: np.ndarray,
        world_groups: np.ndarray,
        views: Optional[Dict[str, np.ndarray]] = None,
        q0_oof: Optional[np.ndarray] = None,
        p_arr: Optional[np.ndarray] = None,
        p_worlds: Optional[Sequence[np.ndarray]] = None,
        texts: Optional[Sequence[str]] = None,
    ) -> float:
        """
        Prompt-disjoint OOF threshold calibration for pair log-odds `a_ij = raw_logit - theta_0`:
        First computes prompt-world OOF pair logits (`F_1`-balanced initial range), then directly evaluates
        capacity-capped agglomerative partitioning on a held-out training mini-world (`m = 18`) AND a
        held-out training singleton mini-world (`m = 1`) to maximize `ARI(m=18) - 0.6 * false_merge(m=1)`!
        """
        uniq_g = np.unique(world_groups)
        oof_logits = np.zeros(len(y_pair), dtype=np.float64)
        if len(uniq_g) >= 2:
            n_sp = min(5, len(uniq_g))
            gkf = GroupKFold(n_splits=n_sp)
            for tr_i, va_i in gkf.split(X_feat, y_pair, groups=world_groups):
                if len(np.unique(y_pair[tr_i])) < 2:
                    continue
                mu = X_feat[tr_i].mean(axis=0)
                sd = np.maximum(X_feat[tr_i].std(axis=0), 1e-5)
                clf = self._fit_monotone_logreg((X_feat[tr_i] - mu) / sd, y_pair[tr_i])
                oof_logits[va_i] = clf.decision_function((X_feat[va_i] - mu) / sd)
        else:
            mu = X_feat.mean(axis=0)
            sd = np.maximum(X_feat.std(axis=0), 1e-5)
            clf = self._fit_monotone_logreg((X_feat - mu) / sd, y_pair)
            oof_logits = clf.decision_function((X_feat - mu) / sd)

        neg_logits = oof_logits[y_pair == 0]
        pos_logits = oof_logits[y_pair == 1]
        if len(neg_logits) == 0 or len(pos_logits) == 0:
            return 0.0

        # Class-prior reweighted F1 on OOF pairs (correcting 1:6 sample ratio back to 1:1 local neighborhood ratio!)
        q05_pos = float(np.quantile(pos_logits, 0.03))
        q99_neg = float(np.quantile(neg_logits, 0.99))
        grid = np.linspace(min(q05_pos, -1.5), max(q99_neg, 2.5), 45)
        pos_weight = float(len(neg_logits)) / float(max(len(pos_logits), 1))

        best_th = 0.0
        best_f1 = -1e9
        for th in grid:
            pred = oof_logits > th
            tp = pos_weight * float(np.sum(pred & (y_pair == 1)))
            fn = pos_weight * float(np.sum((~pred) & (y_pair == 1)))
            fp = float(np.sum(pred & (y_pair == 0)))
            f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)

        # Refine theta_0 directly on a training mini-world (`m = 18` ARI + `m = 1` singleton abstention!)
        if views is not None and q0_oof is not None and p_arr is not None and p_worlds is not None and len(p_worlds) >= 2:
            val_pw = p_worlds[-1]
            idx_val = np.where(np.isin(p_arr, val_pw))[0]
            if len(idx_val) >= 18:
                # Fit out-of-fold logistic model excluding val_pw (`world_groups != len(p_worlds) - 1`)
                tr_mask = world_groups != (len(p_worlds) - 1)
                if np.any(tr_mask) and len(np.unique(y_pair[tr_mask])) == 2:
                    mu_w = X_feat[tr_mask].mean(axis=0)
                    sd_w = np.maximum(X_feat[tr_mask].std(axis=0), 1e-5)
                    clf_w = self._fit_monotone_logreg((X_feat[tr_mask] - mu_w) / sd_w, y_pair[tr_mask])
                    sub_views = {k: np.asarray(v)[idx_val] for k, v in views.items() if v is not None}
                    sub_texts = [texts[i] for i in idx_val] if texts is not None else None
                    comp_v = self._compute_dense_similarity_components(sub_views, q0_oof[idx_val], texts=sub_texts)
                    Nv = comp_v["N"]
                    k_c = min(self.candidate_k, Nv - 1)
                    ord_v = comp_v["order_desc"][:, :k_c]
                    ug = np.repeat(np.arange(Nv, dtype=np.int64), k_c)
                    vg = ord_v.reshape(-1).astype(np.int64)
                    au, av = np.minimum(ug, vg), np.maximum(ug, vg)
                    m_neq = au != av
                    au, av = au[m_neq], av[m_neq]
                    _, u_pos = np.unique(au * Nv + av, return_index=True)
                    pi_v, pj_v = au[u_pos], av[u_pos]
                    Fp_v = self._extract_pair_features(comp_v, pi_v, pj_v).astype(np.float64)[:, : X_feat.shape[1]]
                    raw_l_v = clf_w.decision_function((Fp_v - mu_w) / sd_w)

                    # Also build a singleton sub-batch (1 item per prompt in val_pw) from training data!
                    sing_idx = []
                    seen_p = set()
                    for loc_i, pid_v in enumerate(p_arr[idx_val]):
                        if pid_v not in seen_p:
                            seen_p.add(pid_v)
                            sing_idx.append(loc_i)
                    sing_arr = np.asarray(sing_idx, dtype=np.int64)
                    if len(sing_arr) >= 6:
                        sv_sing = {k: np.asarray(v)[idx_val[sing_arr]] for k, v in views.items() if v is not None}
                        st_sing = [texts[idx_val[i]] for i in sing_arr] if texts is not None else None
                        comp_s = self._compute_dense_similarity_components(sv_sing, q0_oof[idx_val[sing_arr]], texts=st_sing)
                        Ns = comp_s["N"]
                        ks = min(self.candidate_k, Ns - 1)
                        ugs = np.repeat(np.arange(Ns, dtype=np.int64), ks)
                        vgs = comp_s["order_desc"][:, :ks].reshape(-1).astype(np.int64)
                        aus, avs = np.minimum(ugs, vgs), np.maximum(ugs, vgs)
                        ms = aus != avs
                        aus, avs = aus[ms], avs[ms]
                        _, ups = np.unique(aus * Ns + avs, return_index=True)
                        pis, pjs = aus[ups], avs[ups]
                        Fp_s = self._extract_pair_features(comp_s, pis, pjs).astype(np.float64)[:, : X_feat.shape[1]]
                        raw_l_s = clf_w.decision_function((Fp_s - mu_w) / sd_w)
                    else:
                        Ns, pis, pjs, raw_l_s = 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)

                    cand_ths = np.linspace(best_th - 1.5, best_th + 2.2, 15)
                    best_world_obj = -1e9
                    for th_c in cand_ths:
                        Am = np.full((Nv, Nv), -8.0, dtype=np.float64)
                        np.fill_diagonal(Am, 0.0)
                        lv = np.clip(raw_l_v - th_c, -12.0, 12.0)
                        Am[pi_v, pj_v] = lv
                        Am[pj_v, pi_v] = lv
                        groups_v = self._agglomerative_seed_partition(Am, tau=self.tau_group, linkage="average")
                        lbl_v = np.zeros(Nv, dtype=np.int64)
                        for cid, g in enumerate(groups_v):
                            lbl_v[g] = cid
                        ari_v = float(adjusted_rand_score(p_arr[idx_val], lbl_v))

                        false_merge_frac = 0.0
                        if Ns >= 6:
                            As = np.full((Ns, Ns), -8.0, dtype=np.float64)
                            np.fill_diagonal(As, 0.0)
                            ls = np.clip(raw_l_s - th_c, -12.0, 12.0)
                            As[pis, pjs] = ls
                            As[pjs, pis] = ls
                            groups_s = self._agglomerative_seed_partition(As, tau=self.tau_group, linkage="average")
                            n_merged_items = sum(len(g) for g in groups_s if len(g) > 1)
                            false_merge_frac = float(n_merged_items) / float(Ns)

                        obj_c = ari_v - 0.65 * false_merge_frac
                        if obj_c > best_world_obj:
                            best_world_obj = obj_c
                            best_th = float(th_c)

        return best_th

    def compute_pairwise_log_odds(
        self,
        views: Dict[str, np.ndarray],
        q0: np.ndarray,
        texts: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Compute calibrated symmetric pairwise same-prompt log-odds matrix `a_ij` of shape `(N, N)`
        over the candidate neighbor graph (non-candidate distant pairs set to conservative negative floor).
        """
        if not self.is_fitted_:
            raise RuntimeError("ProbabilisticPromptPartitioner must be fit before compute_pairwise_log_odds")

        comp = self._compute_dense_similarity_components(views, q0, texts=texts)
        N = comp["N"]
        if N <= 1:
            return np.zeros((N, N), dtype=np.float64), comp

        k_cand = min(self.candidate_k, N - 1)
        order_desc = comp["order_desc"][:, :k_cand]
        u_grid = np.repeat(np.arange(N, dtype=np.int64), k_cand)
        v_grid = order_desc.reshape(-1).astype(np.int64)
        a_u = np.minimum(u_grid, v_grid)
        a_v = np.maximum(u_grid, v_grid)
        mask_neq = a_u != a_v
        a_u, a_v = a_u[mask_neq], a_v[mask_neq]
        keys = a_u * N + a_v
        _, uniq_pos = np.unique(keys, return_index=True)
        pair_i = a_u[uniq_pos]
        pair_j = a_v[uniq_pos]

        F_pair = self._extract_pair_features(comp, pair_i, pair_j).astype(np.float64)
        use_full = comp["has_texts"] and self.clf_full_ is not None
        if use_full:
            assert self.feat_mean_full_ is not None and self.feat_std_full_ is not None and self.clf_full_ is not None
            Fs = (F_pair - self.feat_mean_full_) / self.feat_std_full_
            logits = self.clf_full_.decision_function(Fs) - self.prior_logit_offset_full_
        else:
            assert self.feat_mean_emb_ is not None and self.feat_std_emb_ is not None and self.clf_emb_ is not None
            Fs = (F_pair[:, :11] - self.feat_mean_emb_) / self.feat_std_emb_
            logits = self.clf_emb_.decision_function(Fs) - self.prior_logit_offset_emb_

        logits = np.clip(logits, -12.0, 12.0)
        A_mat = np.full((N, N), -8.0, dtype=np.float64)
        np.fill_diagonal(A_mat, 0.0)
        A_mat[pair_i, pair_j] = logits
        A_mat[pair_j, pair_i] = logits
        return A_mat, comp

    def score_group(self, members: Sequence[int], A_mat: np.ndarray, tau: Optional[float] = None) -> float:
        """
        Codex Sec. 2.2 Stage C group score:
            A({i}) = b_1
            A(G)   = b_{|G|} + (tau / (|G| - 1)) * sum_{i < j in G} a_{ij},   2 <= |G| <= 18.
        """
        k = len(members)
        if k == 0:
            return 0.0
        if k == 1:
            return float(self.b_size_[1])
        tau_v = self.tau_group if tau is None else float(tau)
        idx = np.asarray(members, dtype=np.int64)
        sub = A_mat[np.ix_(idx, idx)]
        pair_sum = 0.5 * (float(np.sum(sub)) - float(np.trace(sub)))
        b_k = float(self.b_size_[min(k, self.max_group_size)])
        return b_k + (tau_v / float(k - 1)) * pair_sum

    def score_partition(self, groups: Sequence[Sequence[int]], A_mat: np.ndarray, tau: Optional[float] = None) -> float:
        return sum(self.score_group(g, A_mat, tau=tau) for g in groups if len(g) > 0)

    def _agglomerative_seed_partition(
        self,
        A_mat: np.ndarray,
        tau: float,
        linkage: str = "average",
        min_merge_gain: float = 0.0,
        jitter_rng: Optional[np.random.Generator] = None,
    ) -> List[List[int]]:
        """Vectorized O(N^2) capacity-capped (`|G| <= 18`) agglomerative partition builder maximizing `Delta A(G)`."""
        N = len(A_mat)
        if N == 0:
            return []
        if N == 1:
            return [[0]]

        clusters: Dict[int, List[int]] = {i: [i] for i in range(N)}
        active = np.ones(N, dtype=bool)
        sizes = np.ones(N, dtype=np.int64)
        internal_sum = np.zeros(N, dtype=np.float64)
        cur_scores = np.full(N, float(self.b_size_[1]), dtype=np.float64)

        sum_cross = A_mat.astype(np.float64).copy()
        np.fill_diagonal(sum_cross, 0.0)
        min_cross = A_mat.astype(np.float64).copy()
        b_arr = self.b_size_

        while int(np.sum(active)) > 1:
            act_idx = np.where(active)[0]
            m_act = len(act_idx)
            sz_a = sizes[act_idx]
            new_sz = sz_a[:, None] + sz_a[None, :]
            valid = np.triu(new_sz <= self.max_group_size, k=1)
            if linkage == "complete":
                valid &= min_cross[np.ix_(act_idx, act_idx)] >= -0.75
            if not np.any(valid):
                break

            sub_sum = sum_cross[np.ix_(act_idx, act_idx)]
            new_int = internal_sum[act_idx][:, None] + internal_sum[act_idx][None, :] + sub_sum
            safe_sz = np.minimum(new_sz, self.max_group_size)
            denom = np.maximum(new_sz - 1, 1).astype(np.float64)
            new_sc = b_arr[safe_sz] + (tau / denom) * new_int
            gains = new_sc - (cur_scores[act_idx][:, None] + cur_scores[act_idx][None, :])
            if jitter_rng is not None:
                gains = gains + jitter_rng.normal(0.0, 0.03, size=gains.shape)
            gains = np.where(valid, gains, -1e18)

            best_flat = int(np.argmax(gains))
            bi, bj = divmod(best_flat, m_act)
            best_gain = float(gains[bi, bj])
            if best_gain <= min_merge_gain:
                break

            ca = int(act_idx[bi])
            cb = int(act_idx[bj])
            clusters[ca] = clusters[ca] + clusters[cb]
            del clusters[cb]

            internal_sum[ca] = internal_sum[ca] + internal_sum[cb] + sum_cross[ca, cb]
            sizes[ca] = sizes[ca] + sizes[cb]
            cur_scores[ca] = float(b_arr[sizes[ca]]) + (tau / float(sizes[ca] - 1)) * internal_sum[ca]

            sum_cross[ca, :] += sum_cross[cb, :]
            sum_cross[:, ca] = sum_cross[ca, :]
            sum_cross[ca, ca] = 0.0
            if linkage == "complete":
                min_cross[ca, :] = np.minimum(min_cross[ca, :], min_cross[cb, :])
                min_cross[:, ca] = min_cross[ca, :]

            active[cb] = False

        return [sorted(clusters[cid]) for cid in sorted(clusters.keys())]

    def _mutual_core_seed_partition(self, A_mat: np.ndarray, comp: Dict[str, Any], tau: float) -> List[List[int]]:
        """Codex Sec. 2.2 Stage C Method 1: Reciprocal nearest-neighbor core seeding + best attachment."""
        N = len(A_mat)
        ranks = comp["ranks"]
        order = np.argsort(-np.max(np.where( np.eye(N, dtype=bool), -1e9, A_mat), axis=1))
        assigned = np.full(N, -1, dtype=np.int64)
        groups: List[List[int]] = []

        for u in order:
            u_i = int(u)
            if assigned[u_i] >= 0:
                continue
            # Try attaching to existing group with highest positive marginal gain
            best_gid = -1
            best_gain = 0.0
            for gid, g in enumerate(groups):
                if len(g) >= self.max_group_size:
                    continue
                gain = self.score_group(g + [u_i], A_mat, tau=tau) - (
                    self.score_group(g, A_mat, tau=tau) + float(self.b_size_[1])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_gid = gid
            if best_gid >= 0:
                groups[best_gid].append(u_i)
                assigned[u_i] = best_gid
            else:
                # Seed new reciprocal core
                gid = len(groups)
                core = [u_i]
                assigned[u_i] = gid
                nbrs = np.argsort(-A_mat[u_i])
                for v in nbrs:
                    v_i = int(v)
                    if v_i == u_i or assigned[v_i] >= 0 or len(core) >= self.max_group_size:
                        continue
                    if A_mat[u_i, v_i] <= 0.25 or ranks[u_i, v_i] > 17 or ranks[v_i, u_i] > 17:
                        continue
                    gain = self.score_group(core + [v_i], A_mat, tau=tau) - (
                        self.score_group(core, A_mat, tau=tau) + float(self.b_size_[1])
                    )
                    if gain > 0.0:
                        core.append(v_i)
                        assigned[v_i] = gid
                groups.append(core)
        return [sorted(g) for g in groups if g]

    def _fiedler_bisect_subset(
        self,
        nodes: Sequence[int],
        A_mat: np.ndarray,
        target_cap: int,
    ) -> Tuple[List[int], List[int]]:
        """
        Spectral Fiedler + Kernighan-Lin 2-way unmixing of `nodes` (`|nodes| <= 36`) into `(G1, G2)`
        with `|G1| <= target_cap, |G2| <= target_cap`. Unmixes symmetric 50/50 merged nearby prompts
        `(9 of P1 + 9 of P2, 9 of P1 + 9 of P2)` into `(18 of P1, 18 of P2)` in one step!
        """
        m = len(nodes)
        if m <= 1:
            return list(nodes), []
        idx = np.asarray(nodes, dtype=np.int64)
        W = np.maximum(A_mat[np.ix_(idx, idx)] - np.min(A_mat[np.ix_(idx, idx)]), 0.0)
        np.fill_diagonal(W, 0.0)
        deg = np.sum(W, axis=1)
        L = np.diag(deg) - W
        _, vecs = eigh(L)
        fiedler = vecs[:, 1] if m >= 2 else np.zeros(m)
        order = np.argsort(fiedler)

        # Evaluate valid split points respecting capacity `|G1| <= target_cap` and `|G2| <= target_cap`
        lo_k = max(1, m - target_cap)
        hi_k = min(target_cap, m - 1)
        best_sc = -1e18
        best_g1: List[int] = [int(idx[i]) for i in order[:lo_k]]
        best_g2: List[int] = [int(idx[i]) for i in order[lo_k:]]
        for k in range(lo_k, hi_k + 1):
            g1 = [int(idx[i]) for i in order[:k]]
            g2 = [int(idx[i]) for i in order[k:]]
            sc = self.score_group(g1, A_mat) + self.score_group(g2, A_mat)
            if sc > best_sc:
                best_sc = sc
                best_g1, best_g2 = g1, g2
        return sorted(best_g1), sorted(best_g2)

    def refine_partition_2opt(
        self,
        groups: Sequence[Sequence[int]],
        A_mat: np.ndarray,
        tau: Optional[float] = None,
        max_rounds: int = 12,
    ) -> List[List[int]]:
        """
        Codex Sec. 2.2 Stage C & Sec. 5 Failure Mode #2 Local Improvement Solver:
          - Pair-Union Spectral Fiedler Bisection + 2-Opt 1-for-1 Exchange between nearby clusters
            (unmixes two mixed 18-item math clusters cleanly!)
          - 1-Opt Node Relocation & Detach-to-Singleton (`A({i}) = b_1`)
          - Group Split (`G -> G1 + G2`) & Group Merge (`G1 + G2 -> G`, `|G| <= 18`).
        Strictly monotonic ascent on `sum_{G in P} A(G)`.
        """
        tau_v = self.tau_group if tau is None else float(tau)
        cur_groups: List[List[int]] = [sorted(int(x) for x in g) for g in groups if len(g) > 0]
        if len(cur_groups) == 0:
            return []

        for _ in range(max_rounds):
            improved = False

            # 1. Pair-Union Fiedler Bisection + 2-Opt 1-for-1 Exchanges on interacting cluster pairs
            n_g = len(cur_groups)
            for u in range(n_g):
                gu = cur_groups[u]
                if len(gu) == 0:
                    continue
                for v in range(u + 1, n_g):
                    gv = cur_groups[v]
                    if len(gv) == 0 or (len(gu) == 1 and len(gv) == 1):
                        continue
                    gu_arr = np.asarray(gu, dtype=np.int64)
                    gv_arr = np.asarray(gv, dtype=np.int64)
                    cross_blk = A_mat[np.ix_(gu_arr, gv_arr)]
                    cross_max = float(np.max(cross_blk))
                    if cross_max < -0.5:
                        continue

                    cur_pair_sc = self.score_group(gu, A_mat, tau=tau_v) + self.score_group(gv, A_mat, tau=tau_v)

                    # (a) Spectral Fiedler unmixing of gu U gv when clusters share positive cross-links!
                    if len(gu) >= 2 and len(gv) >= 2 and int(np.sum(cross_blk > 0.0)) >= 2:
                        b1, b2 = self._fiedler_bisect_subset(gu + gv, A_mat, self.max_group_size)
                        sc_bis = self.score_group(b1, A_mat, tau=tau_v) + self.score_group(b2, A_mat, tau=tau_v)
                        if sc_bis > cur_pair_sc + 1e-7:
                            cur_groups[u], cur_groups[v] = b1, b2
                            gu, gv = b1, b2
                            cur_pair_sc = sc_bis
                            improved = True

                    # (b) Exact 2-Opt 1-for-1 Exchange moves between gu and gv
                    if len(gu) >= 2 or len(gv) >= 2:
                        swapped_any = True
                        while swapped_any:
                            swapped_any = False
                            lu, lv = len(gu), len(gv)
                            if lu == 1 and lv == 1:
                                break
                            gu_a = np.asarray(gu, dtype=np.int64)
                            gv_a = np.asarray(gv, dtype=np.int64)
                            # Internal sums: sum_{k in gu \ {i}} a_{i,k}
                            sub_uu = A_mat[np.ix_(gu_a, gu_a)]
                            in_u = np.sum(sub_uu, axis=1) - np.diag(sub_uu)
                            sub_vv = A_mat[np.ix_(gv_a, gv_a)]
                            in_v = np.sum(sub_vv, axis=1) - np.diag(sub_vv)
                            cross_uv = A_mat[np.ix_(gu_a, gv_a)]  # (lu, lv)
                            # If i in gu swaps with j in gv:
                            # new gu sum changes by: sum_{k in gu\{i}} (a_{j,k} - a_{i,k}) = (sum_{k in gu} a_{j,k} - a_{i,j}) - in_u[i]
                            sum_j_to_gu = np.sum(cross_uv, axis=0)[None, :] - cross_uv  # (lu, lv)
                            sum_i_to_gv = np.sum(cross_uv, axis=1)[:, None] - cross_uv  # (lu, lv)
                            delta_u = (tau_v / float(lu - 1)) * (sum_j_to_gu - in_u[:, None]) if lu > 1 else 0.0
                            delta_v = (tau_v / float(lv - 1)) * (sum_i_to_gv - in_v[None, :]) if lv > 1 else 0.0
                            delta_mat = delta_u + delta_v
                            best_flat = int(np.argmax(delta_mat))
                            bi, bj = divmod(best_flat, lv)
                            if float(delta_mat[bi, bj]) > 1e-7:
                                ni, nj = gu[bi], gv[bj]
                                gu[bi] = nj
                                gv[bj] = ni
                                gu.sort()
                                gv.sort()
                                swapped_any = True
                                improved = True

            # 2. 1-Opt Node Relocation & Detach-to-Singleton
            node_to_g = {}
            for gid, g in enumerate(cur_groups):
                for x in g:
                    node_to_g[x] = gid

            for x in sorted(node_to_g.keys()):
                gid_src = node_to_g[x]
                g_src = cur_groups[gid_src]
                sc_src_orig = self.score_group(g_src, A_mat, tau=tau_v)
                g_rem = [z for z in g_src if z != x]
                sc_rem = self.score_group(g_rem, A_mat, tau=tau_v) if g_rem else 0.0

                best_gain = 1e-7
                best_dst = -2  # -1 = detach to new singleton

                if len(g_src) > 1:
                    gain_sing = (sc_rem + float(self.b_size_[1])) - sc_src_orig
                    if gain_sing > best_gain:
                        best_gain = gain_sing
                        best_dst = -1

                for gid_dst, g_dst in enumerate(cur_groups):
                    if gid_dst == gid_src or len(g_dst) == 0 or len(g_dst) >= self.max_group_size:
                        continue
                    # Quick affinity filter
                    if float(np.max(A_mat[x, np.asarray(g_dst, dtype=np.int64)])) < -0.5:
                        continue
                    sc_dst_orig = self.score_group(g_dst, A_mat, tau=tau_v)
                    sc_dst_new = self.score_group(g_dst + [x], A_mat, tau=tau_v)
                    gain_move = (sc_rem + sc_dst_new) - (sc_src_orig + sc_dst_orig)
                    if gain_move > best_gain:
                        best_gain = gain_move
                        best_dst = gid_dst

                if best_dst == -1:
                    cur_groups[gid_src] = g_rem
                    new_gid = len(cur_groups)
                    cur_groups.append([x])
                    node_to_g[x] = new_gid
                    improved = True
                elif best_dst >= 0:
                    cur_groups[gid_src] = g_rem
                    cur_groups[best_dst] = sorted(cur_groups[best_dst] + [x])
                    node_to_g[x] = best_dst
                    improved = True

            cur_groups = [g for g in cur_groups if len(g) > 0]

            # 3. Group Split Moves (skip already-cohesive groups whose internal links are all positive!)
            split_additions: List[List[int]] = []
            for gid in range(len(cur_groups)):
                g = cur_groups[gid]
                if len(g) < 3:
                    continue
                ga_s = np.asarray(g, dtype=np.int64)
                sub_s = A_mat[np.ix_(ga_s, ga_s)]
                if float(np.min(sub_s + np.eye(len(g)) * 1e9)) > 0.25:
                    continue
                g1, g2 = self._fiedler_bisect_subset(g, A_mat, self.max_group_size)
                if g1 and g2:
                    sc_orig = self.score_group(g, A_mat, tau=tau_v)
                    sc_sp = self.score_group(g1, A_mat, tau=tau_v) + self.score_group(g2, A_mat, tau=tau_v)
                    if sc_sp > sc_orig + 1e-7:
                        cur_groups[gid] = g1
                        split_additions.append(g2)
                        improved = True
            if split_additions:
                cur_groups.extend(split_additions)

            # 4. Group Merge Moves (`|Gu| + |Gv| <= 18`)
            merged_flag = True
            while merged_flag:
                merged_flag = False
                best_mg = 1e-7
                best_mp: Optional[Tuple[int, int]] = None
                for u in range(len(cur_groups)):
                    gu = cur_groups[u]
                    if not gu or len(gu) >= self.max_group_size:
                        continue
                    for v in range(u + 1, len(cur_groups)):
                        gv = cur_groups[v]
                        if not gv or len(gu) + len(gv) > self.max_group_size:
                            continue
                        if float(np.max(A_mat[np.ix_(np.asarray(gu), np.asarray(gv))])) < -0.5:
                            continue
                        gain = self.score_group(gu + gv, A_mat, tau=tau_v) - (
                            self.score_group(gu, A_mat, tau=tau_v) + self.score_group(gv, A_mat, tau=tau_v)
                        )
                        if gain > best_mg:
                            best_mg = gain
                            best_mp = (u, v)
                if best_mp is not None:
                    u, v = best_mp
                    cur_groups[u] = sorted(cur_groups[u] + cur_groups[v])
                    cur_groups[v] = []
                    cur_groups = [g for g in cur_groups if len(g) > 0]
                    merged_flag = True
                    improved = True

            if not improved:
                break

        return sorted([sorted(g) for g in cur_groups if len(g) > 0], key=lambda g: g[0])

    @staticmethod
    def _canonical_partition_key(groups: Sequence[Sequence[int]]) -> Tuple[Tuple[int, ...], ...]:
        return tuple(sorted(tuple(sorted(int(x) for x in g)) for g in groups if len(g) > 0))

    def _estimate_inlier_probabilities(
        self,
        groups: Sequence[Sequence[int]],
        A_mat: np.ndarray,
        co_stability: np.ndarray,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Estimate per-row inlier probability `r_i in [0, 1]` inside each candidate group `G`
        and per-row overall group confidence `conf_i in [0, 1]` (used by singleton-safety bound!).
        """
        N = len(A_mat)
        r_by_group: List[np.ndarray] = []
        conf_vec = np.zeros(N, dtype=np.float64)

        for g in groups:
            k = len(g)
            if k == 1:
                # Singleton group: M_i == q_i^0 identically for any r_i (Guarantee 4), and group_conf = 0
                r_by_group.append(np.ones(1, dtype=np.float64))
                conf_vec[g[0]] = 0.0
                continue
            g_arr = np.asarray(g, dtype=np.int64)
            sub_a = A_mat[np.ix_(g_arr, g_arr)]
            mean_in = (np.sum(sub_a, axis=1) - np.diag(sub_a)) / float(k - 1)

            # Outside rivalry check: best affinity to any node NOT in G
            out_mask = np.ones(N, dtype=bool)
            out_mask[g_arr] = False
            if np.any(out_mask):
                max_out = np.max(A_mat[g_arr][:, out_mask], axis=1)
            else:
                max_out = np.full(k, -8.0, dtype=np.float64)

            sub_stab = co_stability[np.ix_(g_arr, g_arr)]
            mean_stab = (np.sum(sub_stab, axis=1) - np.diag(sub_stab)) / float(k - 1)

            # Combine internal log-odds margin over external rival + multi-partition co-membership stability
            margin_a = mean_in - 0.35 * np.maximum(max_out, 0.0)
            p_aff = expit(self.inlier_logit_bias_ + self.inlier_logit_scale_ * margin_a)
            r_g = np.clip(0.75 * p_aff + 0.25 * mean_stab, 0.05, 0.995)
            r_by_group.append(r_g)
            conf_vec[g_arr] = np.clip(expit(mean_in) * (0.5 + 0.5 * mean_stab), 0.0, 1.0)

        return r_by_group, conf_vec

    def infer_partition_only(
        self,
        views: Dict[str, np.ndarray],
        q0: np.ndarray,
        texts: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Fast multi-partition 2-opt grouping & per-row group-confidence estimator (without running
        2^18 permanent DPs), ideal for pooling `z_G` inside `CycleAwareSwapInteractionHead` before
        running the final multi-partition Robust-DP marginal pass!
        """
        q0_arr = np.asarray(q0, dtype=np.float64)
        q0_arr = q0_arr / np.maximum(q0_arr.sum(axis=1, keepdims=True), 1e-300)
        N = len(q0_arr)
        if N <= 1:
            return {
                "top_partition": [[0]] if N == 1 else [],
                "cluster_labels": np.zeros(N, dtype=np.int64),
                "group_confidence": np.zeros(N, dtype=np.float64),
                "inlier_r": np.ones(N, dtype=np.float64),
            }

        A_mat, comp = self.compute_pairwise_log_odds(views, q0_arr, texts=texts)
        p_avg = self._agglomerative_seed_partition(A_mat, tau=self.tau_group, linkage="average", min_merge_gain=0.0)
        top_part = self.refine_partition_2opt(p_avg, A_mat, tau=self.tau_group)
        co_stab = np.zeros((N, N), dtype=np.float64)
        for g in top_part:
            if len(g) > 1:
                ga = np.asarray(g, dtype=np.int64)
                co_stab[np.ix_(ga, ga)] = 1.0
        r_groups, conf_vec = self._estimate_inlier_probabilities(top_part, A_mat, co_stab)
        cluster_labels = np.zeros(N, dtype=np.int64)
        r_full = np.ones(N, dtype=np.float64)
        for cid, (g, rg) in enumerate(zip(top_part, r_groups)):
            ga = np.asarray(g, dtype=np.int64)
            cluster_labels[ga] = cid
            r_full[ga] = rg
        return {
            "top_partition": top_part,
            "cluster_labels": cluster_labels,
            "group_confidence": conf_vec,
            "inlier_r": r_full,
        }

    def infer_blind_marginals(
        self,
        views: Dict[str, np.ndarray],
        q0: np.ndarray,
        texts: Optional[Sequence[str]] = None,
        logits: Optional[np.ndarray] = None,
        decoder: str = "mbr_hungarian",
        low_conf_threshold: float = 0.45,
        safety_factor: float = 0.95,
        use_torch_dp: bool = False,
    ) -> Dict[str, Any]:
        """
        End-to-end Blind Probabilistic Prompt Recovery + Multi-Partition Robust-DP Marginal Averaging:
          1. Compute calibrated pairwise log-odds `a_ij`.
          2. Generate multiple diverse candidate `|G| <= 18` partitions (average-linkage, reciprocal-core,
             complete-linkage, and temperature-perturbed initializations) and polish every candidate with
             `refine_partition_2opt` (Fiedler bisection + 2-opt exchanges + split/merge/singleton moves).
          3. Estimate per-row inlier probabilities `r_i`, evaluate exact `robust_outlier_permanent_marginals`
             (caching shared groups across partitions!), score partitions via
                 S(P) = sum_{G in P} (A(G) + eta * log Z_G^robust),
             and compute posterior-weighted marginals `M_bar_{i,c} = sum_P P(P | X) M_{i,c}^{(P)}`.
          4. Decode predictions on top MAP partition using `M_bar` + Codex Sec. 4.3 singleton-safety risk bound!
        """
        q0_arr = np.asarray(q0, dtype=np.float64)
        q0_arr = q0_arr / np.maximum(q0_arr.sum(axis=1, keepdims=True), 1e-300)
        N, C = q0_arr.shape
        if logits is not None:
            S_arr = np.asarray(logits, dtype=np.float64)
        else:
            S_arr = np.log(np.maximum(q0_arr, 1e-300))

        if N == 0:
            return {
                "predictions": np.zeros(0, dtype=np.int64),
                "marginals": np.zeros((0, C), dtype=np.float64),
                "q_final": np.zeros((0, C), dtype=np.float64),
                "top_partition": [],
                "cluster_labels": np.zeros(0, dtype=np.int64),
                "n_candidate_partitions": 0,
                "partition_weights": [],
                "inlier_r": np.zeros(0, dtype=np.float64),
                "group_confidence": np.zeros(0, dtype=np.float64),
            }
        if N == 1:
            pred0 = np.argmax(q0_arr, axis=1).astype(np.int64)
            return {
                "predictions": pred0,
                "marginals": q0_arr.copy(),
                "q_final": q0_arr.copy(),
                "top_partition": [[0]],
                "cluster_labels": np.zeros(1, dtype=np.int64),
                "n_candidate_partitions": 1,
                "partition_weights": [1.0],
                "inlier_r": np.ones(1, dtype=np.float64),
                "group_confidence": np.zeros(1, dtype=np.float64),
            }

        A_mat, comp = self.compute_pairwise_log_odds(views, q0_arr, texts=texts)
        rng = np.random.default_rng(self.seed + N)

        # Generate diverse candidate partitions & polish each with 2-opt exchange / bisection / split / merge
        raw_candidates: List[List[List[int]]] = []
        p_avg = self._agglomerative_seed_partition(A_mat, tau=self.tau_group, linkage="average", min_merge_gain=0.0)
        raw_candidates.append(self.refine_partition_2opt(p_avg, A_mat, tau=self.tau_group))

        if self.n_partitions >= 2:
            p_core = self._mutual_core_seed_partition(A_mat, comp, tau=self.tau_group)
            raw_candidates.append(self.refine_partition_2opt(p_core, A_mat, tau=self.tau_group))

        if self.n_partitions >= 3:
            p_comp = self._agglomerative_seed_partition(
                A_mat, tau=self.tau_group * 0.90, linkage="complete", min_merge_gain=0.15
            )
            raw_candidates.append(self.refine_partition_2opt(p_comp, A_mat, tau=self.tau_group * 0.92))

        if self.n_partitions >= 4:
            p_jit = self._agglomerative_seed_partition(
                A_mat, tau=self.tau_group * 1.10, linkage="average", min_merge_gain=-0.05, jitter_rng=rng
            )
            raw_candidates.append(self.refine_partition_2opt(p_jit, A_mat, tau=self.tau_group * 1.08))

        # Deduplicate distinct candidate partitions
        seen_keys = set()
        cand_partitions: List[List[List[int]]] = []
        for part in raw_candidates:
            key = self._canonical_partition_key(part)
            if key not in seen_keys:
                seen_keys.add(key)
                cand_partitions.append(part)
            if len(cand_partitions) >= self.n_partitions:
                break

        # Compute pairwise co-clustering stability across candidate partitions
        co_stab = np.zeros((N, N), dtype=np.float64)
        inv_k = 1.0 / float(len(cand_partitions))
        for part in cand_partitions:
            for g in part:
                if len(g) > 1:
                    ga = np.asarray(g, dtype=np.int64)
                    co_stab[np.ix_(ga, ga)] += inv_k

        # Evaluate exact Robust-DP marginals per unique (group, rounded_r) across candidate partitions
        dp_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Tuple[np.ndarray, float]] = {}
        part_marginals: List[np.ndarray] = []
        part_joint_scores: List[float] = []
        part_r_vecs: List[np.ndarray] = []
        part_conf_vecs: List[np.ndarray] = []

        for part in cand_partitions:
            r_groups, conf_vec = self._estimate_inlier_probabilities(part, A_mat, co_stab)
            M_part = np.zeros((N, C), dtype=np.float64)
            r_full = np.ones(N, dtype=np.float64)
            total_joint = 0.0

            for g, r_g in zip(part, r_groups):
                g_tup = tuple(g)
                r_key = tuple(int(round(float(rv) * 200.0)) for rv in r_g)
                cache_key = (g_tup, r_key)
                if cache_key not in dp_cache:
                    g_arr = np.asarray(g, dtype=np.int64)
                    if len(g) == 1:
                        dp_cache[cache_key] = (q0_arr[g_arr].copy(), 0.0)
                    else:
                        dp_cache[cache_key] = robust_outlier_permanent_marginals(
                            q0_arr[g_arr],
                            r=r_g,
                            return_log_z=True,
                            use_torch=use_torch_dp,
                            allow_dual_fastpath=True,
                        )
                M_g, log_z_g = dp_cache[cache_key]
                g_arr = np.asarray(g, dtype=np.int64)
                M_part[g_arr] = M_g
                r_full[g_arr] = r_g
                total_joint += self.score_group(g, A_mat, tau=self.tau_group) + self.eta_voice_log_z * log_z_g

            part_marginals.append(M_part)
            part_joint_scores.append(total_joint)
            part_r_vecs.append(r_full)
            part_conf_vecs.append(conf_vec)

        # Codex Sec. 4.2 Softmax weighting over candidate partitions (scaled by 1 / sqrt(N) to avoid collapse)
        sc_arr = np.asarray(part_joint_scores, dtype=np.float64)
        beta_p = 1.0 / max(math.sqrt(float(N) / 18.0), 1.0)
        part_weights = softmax(beta_p * (sc_arr - np.max(sc_arr)))

        M_bar = np.zeros((N, C), dtype=np.float64)
        r_bar = np.zeros(N, dtype=np.float64)
        conf_bar = np.zeros(N, dtype=np.float64)
        for w_p, Mp, rp, cp in zip(part_weights, part_marginals, part_r_vecs, part_conf_vecs):
            M_bar += float(w_p) * Mp
            r_bar += float(w_p) * rp
            conf_bar += float(w_p) * cp

        best_p_idx = int(np.argmax(sc_arr))
        top_part = cand_partitions[best_p_idx]

        # Decode on top partition using partition-averaged marginals M_bar + deterministic singleton-safety bound
        preds = np.zeros(N, dtype=np.int64)
        q_final_all = np.zeros((N, C), dtype=np.float64)
        cluster_labels = np.zeros(N, dtype=np.int64)

        for cid, g in enumerate(top_part):
            g_arr = np.asarray(g, dtype=np.int64)
            cluster_labels[g_arr] = cid
            p_g, q_g = decode_group_assignment(
                q0_arr[g_arr],
                marginals_group=M_bar[g_arr],
                logits_group=S_arr[g_arr],
                r_group=r_bar[g_arr],
                decoder=decoder,
                group_confidence=conf_bar[g_arr],
                low_conf_threshold=low_conf_threshold,
                safety_factor=safety_factor,
            )
            preds[g_arr] = p_g
            q_final_all[g_arr] = q_g

        # Nearest-neighbor & Recall@17 retrieval diagnostics on S_base
        ranks = comp["ranks"]
        return {
            "predictions": preds,
            "marginals": M_bar,
            "q_final": q_final_all,
            "top_partition": top_part,
            "cluster_labels": cluster_labels,
            "n_candidate_partitions": len(cand_partitions),
            "partition_weights": [float(w) for w in part_weights],
            "partition_scores": [float(s) for s in part_joint_scores],
            "inlier_r": r_bar,
            "group_confidence": conf_bar,
            "pairwise_log_odds": A_mat,
            "ranks": ranks,
        }


# =============================================================================
# 4. Cycle-Aware Swap + Loss-Augmented Hungarian Structured-Hinge Residual Head
#    (Codex Sec. 7 `CycleAwareSwapInteractionHead`)
# =============================================================================


class CycleAwareSwapInteractionHead:
    """
    Codex Sec. 7 Residual Register-Interaction Classifier:
        S_{i,c} = S^0_{i,c} + w_c^T h_i + b_c + v_c^T [ (A h_i) * (B z_G) ]
    trained end-to-end with:
        L = alpha_ce * L_CE + alpha_swap * L_swap + alpha_struct * L_struct + l2_reg * ||Theta||_F^2
    where default weights are `0.25 * L_CE + 0.50 * L_swap + 0.25 * L_struct`, and:
        L_struct(G) = (1 / |G|) * ( max_{pi injective} [ sum_{i in G} S_{i, pi(i)} + delta * 1{pi(i) != y_i} ]
                                    - sum_{i in G} S_{i, y_i} )
    is solved exactly at every step via `scipy.optimize.linear_sum_assignment` to directly crush
    3/4/5-cycles (such as `claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash` and `gemini-3.6/3.7/3.8-flash`!)
    that pairwise 2-swap losses miss!

    Includes:
      - Automatic training-only FWL canonical + rival-subspace voice compression (`d_voice <= 256`)
        when raw feature dimensionality exceeds `d_voice`,
      - Automatic training-only semantic prompt-register PCA (`d_register = 32`),
      - Training-time random group masking & occasional outlier neighbor injection (Codex Sec. 7.2)
        so `z_G` transfers seamlessly to partial groups, singletons, and inferred partitions,
      - Training-OOF hard-pair swap upweighting capped at `4.0x` (Codex Sec. 7.3),
      - Pure NumPy/SciPy decoupled AdamW + cosine schedule (plus optional PyTorch GPU acceleration).
    """

    def __init__(
        self,
        n_classes: int = 18,
        d_voice: int = 192,
        d_register: int = 32,
        interaction_rank: int = 24,
        alpha_ce: float = 0.25,
        alpha_swap: float = 0.50,
        alpha_struct: float = 0.25,
        tau_swap: float = 1.0,
        delta_margin: float = 0.75,
        max_pair_weight: float = 4.0,
        dropout: float = 0.12,
        lr: float = 3.0e-3,
        weight_decay: float = 1.5e-2,
        n_epochs: int = 45,
        batch_prompts: int = 24,
        group_mask_prob: float = 0.35,
        noise_neighbor_prob: float = 0.10,
        residual_scale_init: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.n_classes = int(n_classes)
        self.d_voice = int(d_voice)
        self.d_register = int(d_register)
        self.interaction_rank = int(interaction_rank)
        self.alpha_ce = float(alpha_ce)
        self.alpha_swap = float(alpha_swap)
        self.alpha_struct = float(alpha_struct)
        self.tau_swap = float(tau_swap)
        self.delta_margin = float(delta_margin)
        self.max_pair_weight = float(max_pair_weight)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.n_epochs = int(n_epochs)
        self.batch_prompts = int(batch_prompts)
        self.group_mask_prob = float(group_mask_prob)
        self.noise_neighbor_prob = float(noise_neighbor_prob)
        self.residual_scale_init = float(residual_scale_init)
        self.seed = int(seed)

        # Learned preprocessing projections (fit strictly on training data)
        self.h_mean_: Optional[np.ndarray] = None
        self.h_std_: Optional[np.ndarray] = None
        self.P_voice_: Optional[np.ndarray] = None  # (D_in, d_h) or None if D_in <= d_voice
        self.h_proj_scale_: Optional[np.ndarray] = None

        self.sem_mean_: Optional[np.ndarray] = None
        self.P_reg_: Optional[np.ndarray] = None  # (D_sem, d_z)
        self.reg_scale_: Optional[np.ndarray] = None

        # Learned residual interaction parameters
        self.W_: Optional[np.ndarray] = None  # (d_h, C)
        self.b_: Optional[np.ndarray] = None  # (C,)
        self.A_: Optional[np.ndarray] = None  # (r_int, d_h)
        self.B_: Optional[np.ndarray] = None  # (r_int, d_z)
        self.V_: Optional[np.ndarray] = None  # (r_int, C)
        self.pair_weights_: Optional[np.ndarray] = None  # (C, C)
        self.loss_history_: List[Dict[str, float]] = []
        self.is_fitted_: bool = False

    @staticmethod
    def _center_logits(S0: np.ndarray) -> np.ndarray:
        S = np.asarray(S0, dtype=np.float64)
        return S - np.mean(S, axis=1, keepdims=True)

    def _fit_voice_projection(
        self,
        X_voice: np.ndarray,
        y: np.ndarray,
        prompt_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Fit leak-free training-only Two-Factor Prompt-Suppressed Voice Compressor to `d_h <= self.d_voice`:
          1. Estimate exact FWL within-prompt class means `mu_c^FWL`,
          2. Whiten by Two-Factor Prompt-Amplified covariance `Sigma_E + 2.0 * Sigma_P + gamma * I`
             so every projected voice axis suppresses the 32.4x prompt-topic variance at single-item test time!
        """
        X = np.asarray(X_voice, dtype=np.float32)
        N, D = X.shape
        self.h_mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.h_std_ = np.maximum(X.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
        Xs = (X - self.h_mean_) / self.h_std_

        if D <= self.d_voice:
            self.P_voice_ = None
            self.h_proj_scale_ = np.ones(D, dtype=np.float64)
            return Xs.astype(np.float64)

        by_p: Dict[Any, List[int]] = defaultdict(list)
        for i, pid in enumerate(prompt_ids):
            by_p[pid].append(i)

        X_res = np.zeros_like(Xs, dtype=np.float32)
        p_means_list = []
        for _, idxs in by_p.items():
            g = np.asarray(idxs, dtype=np.int64)
            if len(g) >= 2:
                pm = Xs[g].mean(axis=0, keepdims=True)
                X_res[g] = Xs[g] - pm
                p_means_list.append(pm[0].astype(np.float64))
            else:
                X_res[g] = Xs[g]

        C = self.n_classes
        cls_means = np.zeros((C, D), dtype=np.float64)
        for c in range(C):
            mc = y == c
            if np.any(mc):
                cls_means[c] = X_res[mc].mean(axis=0, dtype=np.float64)
        cls_means -= cls_means.mean(axis=0, keepdims=True)

        # Estimate Two-Factor covariance Sigma_2F = Sigma_E + 2.0 * Sigma_P on up to 6,000 rows
        rng = np.random.default_rng(self.seed)
        n_sub = min(N, 6000)
        sub_idx = rng.choice(N, size=n_sub, replace=False) if N > n_sub else np.arange(N)
        R_e = X_res[sub_idx].astype(np.float64) - cls_means[y[sub_idx]]
        Sigma_e = (R_e.T @ R_e) / float(max(len(R_e) - C, 1))
        if len(p_means_list) >= 2:
            Pm = np.asarray(p_means_list, dtype=np.float64)
            Pm -= Pm.mean(axis=0, keepdims=True)
            Sigma_p = (Pm.T @ Pm) / float(max(len(Pm) - 1, 1))
        else:
            Sigma_p = np.zeros_like(Sigma_e)

        Sigma_2f = Sigma_e + 2.0 * Sigma_p
        tr_avg = max(float(np.trace(Sigma_2f)) / float(max(D, 1)), 1e-4)
        Sigma_reg = 0.80 * Sigma_2f + (0.20 * tr_avg + 1e-4) * np.eye(D, dtype=np.float64)

        # Top C-1 exact Two-Factor PLDA directions W_plda = Sigma_reg^{-1} cls_means^T
        W_plda = solve(Sigma_reg, cls_means.T, assume_a="pos")  # (D, C)
        _, _, vt_cls = np.linalg.svd(W_plda.T, full_matrices=False)
        k_cls = min(C - 1, len(vt_cls), self.d_voice)
        B_cls = vt_cls[:k_cls].T  # (D, k_cls)

        rem_k = self.d_voice - k_cls
        if rem_k > 0:
            # Prompt-whitened residual directions: solve(Sigma_reg, R_e^T)^T
            R_whitened = solve(Sigma_reg, R_e[: min(len(R_e), 1024)].T, assume_a="pos").T
            R_whitened = R_whitened - (R_whitened @ B_cls) @ B_cls.T
            _, _, vt_r = np.linalg.svd(R_whitened, full_matrices=False)
            top_v = vt_r[:rem_k].T
            P = np.hstack([B_cls, top_v])
        else:
            P = B_cls

        P_orth, _ = np.linalg.qr(P)
        P_orth = P_orth[:, : self.d_voice]
        self.P_voice_ = P_orth.astype(np.float32)

        H_raw = Xs.astype(np.float64) @ P_orth
        self.h_proj_scale_ = np.maximum(np.std(H_raw, axis=0), 1e-4)
        return H_raw / self.h_proj_scale_

    def _transform_voice(self, X_voice: np.ndarray) -> np.ndarray:
        assert self.h_mean_ is not None and self.h_std_ is not None and self.h_proj_scale_ is not None
        Xs = (np.asarray(X_voice, dtype=np.float32) - self.h_mean_) / self.h_std_
        if self.P_voice_ is None:
            return Xs.astype(np.float64) / self.h_proj_scale_
        return (Xs.astype(np.float64) @ self.P_voice_.astype(np.float64)) / self.h_proj_scale_

    def _fit_register_projection(self, X_sem: np.ndarray, prompt_ids: np.ndarray) -> np.ndarray:
        """Fit top `d_register` semantic prompt-topic PCA basis strictly on training prompt centroids."""
        Xs = np.asarray(X_sem, dtype=np.float32)
        N, D = Xs.shape
        self.sem_mean_ = Xs.mean(axis=0, dtype=np.float64).astype(np.float32)
        Xc = Xs - self.sem_mean_

        by_p: Dict[Any, List[int]] = defaultdict(list)
        for i, pid in enumerate(prompt_ids):
            by_p[pid].append(i)

        p_means = np.array([Xc[idxs].mean(axis=0, dtype=np.float64) for idxs in by_p.values() if len(idxs) > 0])
        if len(p_means) < 2:
            p_means = Xc.astype(np.float64)

        k_reg = min(self.d_register, D, max(1, len(p_means)))
        if p_means.shape[0] < p_means.shape[1]:
            _, _, vt = np.linalg.svd(p_means, full_matrices=False)
            P_r = vt[:k_reg].T
        else:
            cov = (p_means.T @ p_means) / max(len(p_means), 1)
            evals, evecs = eigh(cov)
            P_r = evecs[:, np.argsort(-evals)[:k_reg]]

        self.P_reg_ = P_r.astype(np.float32)
        Z_item = Xc.astype(np.float64) @ P_r
        self.reg_scale_ = np.maximum(np.std(Z_item, axis=0), 1e-4)
        return np.tanh((Z_item / self.reg_scale_) * 0.5)

    def _transform_register_items(self, X_sem: np.ndarray) -> np.ndarray:
        assert self.sem_mean_ is not None and self.P_reg_ is not None and self.reg_scale_ is not None
        Xc = (np.asarray(X_sem, dtype=np.float32) - self.sem_mean_).astype(np.float64)
        Z_item = (Xc @ self.P_reg_.astype(np.float64)) / self.reg_scale_
        return np.tanh(Z_item * 0.5)

    def _compute_pair_weights_from_training_oof(
        self,
        S0: np.ndarray,
        y: np.ndarray,
        prompt_ids: np.ndarray,
    ) -> np.ndarray:
        """
        Codex Sec. 7.3: Estimate within-prompt swap failure rates strictly from training-side `S^0`,
        assigning up to `max_pair_weight` (4.0x) emphasis to confused sibling pairs.
        """
        C = self.n_classes
        fails = np.zeros((C, C), dtype=np.float64)
        tots = np.zeros((C, C), dtype=np.float64)

        by_p: Dict[Any, List[int]] = defaultdict(list)
        for i, pid in enumerate(prompt_ids):
            by_p[pid].append(i)

        for _, idxs in by_p.items():
            if len(idxs) < 2:
                continue
            g = np.asarray(idxs, dtype=np.int64)
            yg = y[g]
            Sg = S0[g]
            A = Sg[:, yg]
            diag = np.diag(A)
            T_mat = diag[:, None] + diag[None, :] - A - A.T
            m = len(g)
            for u in range(m):
                cu = int(yg[u])
                for v in range(u + 1, m):
                    cv = int(yg[v])
                    if cu == cv:
                        continue
                    tots[cu, cv] += 1.0
                    tots[cv, cu] += 1.0
                    if T_mat[u, v] <= 0.0:
                        fails[cu, cv] += 1.0
                        fails[cv, cu] += 1.0

        fail_rate = np.where(tots > 0, fails / np.maximum(tots, 1.0), 0.0)
        mean_fr = max(float(np.mean(fail_rate[tots > 0])) if np.any(tots > 0) else 0.02, 0.01)
        weights = 1.0 + 0.75 * (fail_rate / mean_fr)
        weights = np.clip(weights, 1.0, self.max_pair_weight)
        np.fill_diagonal(weights, 0.0)
        return weights

    def _forward_and_grad_batch(
        self,
        S0_b: np.ndarray,
        H_b: np.ndarray,
        Z_group_b: np.ndarray,
        y_b: np.ndarray,
        group_slices: List[Tuple[int, int]],
        rng: np.random.Generator,
        training: bool = True,
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        """
        Exact vectorized forward & analytical backward pass for:
            S_{i,c} = S^0_{i,c} + w_c^T h_i + b_c + v_c^T [ (A h_i) * (B z_{G(i)}) ]
        under `alpha_ce * L_CE + alpha_swap * L_swap + alpha_struct * L_struct`.
        """
        assert self.W_ is not None and self.b_ is not None
        assert self.A_ is not None and self.B_ is not None and self.V_ is not None
        assert self.pair_weights_ is not None

        N_b = len(y_b)
        C = self.n_classes

        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            mask_h = (rng.random(H_b.shape) < keep).astype(np.float64) / keep
            H_eff = H_b * mask_h
        else:
            mask_h = None
            H_eff = H_b

        U = H_eff @ self.A_.T         # (N_b, r_int)
        R = Z_group_b @ self.B_.T     # (N_b, r_int)
        I_raw = U * R                 # (N_b, r_int)

        if training and self.dropout > 0.0:
            keep = 1.0 - self.dropout
            mask_i = (rng.random(I_raw.shape) < keep).astype(np.float64) / keep
            I_eff = I_raw * mask_i
        else:
            mask_i = None
            I_eff = I_raw

        b_centered = self.b_ - np.mean(self.b_)
        S = S0_b + (H_eff @ self.W_) + b_centered[None, :] + (I_eff @ self.V_)  # (N_b, C)

        dS = np.zeros_like(S)
        loss_ce = 0.0
        loss_swap = 0.0
        loss_struct = 0.0

        # 1. Cross-Entropy Loss & Gradient
        log_p = log_softmax(S, axis=1)
        P = np.exp(log_p)
        loss_ce = float(-np.mean(log_p[np.arange(N_b), y_b]))
        if self.alpha_ce > 0.0:
            dS_ce = P.copy()
            dS_ce[np.arange(N_b), y_b] -= 1.0
            dS += (self.alpha_ce / float(N_b)) * dS_ce

        # 2. Vectorized Pairwise Swap Loss & 3. Loss-Augmented Hungarian Structured-Hinge Loss
        swap_num = 0.0
        swap_w_tot = 0.0
        dS_swap_unnorm = np.zeros_like(S)

        struct_sum = 0.0
        n_valid_struct = 0
        dS_struct_unnorm = np.zeros_like(S)

        inv_tau = 1.0 / max(self.tau_swap, 1e-4)

        for s0_idx, s1_idx in group_slices:
            m = s1_idx - s0_idx
            if m < 2:
                continue
            Sg = S[s0_idx:s1_idx]    # (m, C)
            yg = y_b[s0_idx:s1_idx]  # (m,)

            # (a) Swap Loss over all distinct-label pairs inside group
            if self.alpha_swap > 0.0:
                A_sub = Sg[:, yg]  # (m, m) where A_sub[u, v] = Sg[u, yg[v]]
                diag_a = np.diag(A_sub)
                T_mat = diag_a[:, None] + diag_a[None, :] - A_sub - A_sub.T  # symmetric (m, m)
                W_sub = np.triu(self.pair_weights_[np.ix_(yg, yg)], k=1)
                w_sum_g = float(np.sum(W_sub))
                if w_sum_g > 0.0:
                    scaled = -T_mat * inv_tau
                    sp = np.logaddexp(0.0, scaled)
                    swap_num += float(np.sum(W_sub * sp))
                    swap_w_tot += w_sum_g

                    # Gradient wrt T_mat on upper triangle u < v: g_uv = -W_uv / tau * sigmoid(-T_uv / tau)
                    g_uv = -W_sub * inv_tau * expit(scaled)  # upper triangular (m, m)
                    g_sym = g_uv + g_uv.T                    # symmetric
                    row_g = np.sum(g_sym, axis=1)            # sum_{v != u} g_{u,v}
                    # For each u: Sg[u, yg[u]] gets +row_g[u], and for each v: Sg[u, yg[v]] gets -g_sym[u, v]
                    dSg = np.zeros_like(Sg)
                    dSg[np.arange(m), yg] += row_g
                    # Scatter -g_sym[:, v] to columns yg[v]
                    np.add.at(dSg.T, yg, -g_sym.T)
                    dS_swap_unnorm[s0_idx:s1_idx] += dSg

            # (b) Loss-Augmented Hungarian Structured-Hinge Loss (crushes 3/4/5-cycles!)
            if self.alpha_struct > 0.0 and m <= C:
                # Only apply injective Hungarian loss when group has distinct ground-truth labels
                if len(np.unique(yg)) == m:
                    M_aug = Sg + self.delta_margin
                    M_aug[np.arange(m), yg] -= self.delta_margin
                    ri, ci = linear_sum_assignment(-M_aug)
                    # ri is 0 .. m-1 in order
                    true_sc = float(np.sum(Sg[np.arange(m), yg]))
                    aug_sc = float(np.sum(M_aug[ri, ci]))
                    hinge_g = max(0.0, (aug_sc - true_sc) / float(m))
                    struct_sum += hinge_g
                    n_valid_struct += 1
                    if aug_sc > true_sc + 1e-12:
                        wrong = ci != yg
                        if np.any(wrong):
                            scale_g = 1.0 / float(m)
                            u_w = np.where(wrong)[0]
                            dS_struct_unnorm[s0_idx + u_w, ci[u_w]] += scale_g
                            dS_struct_unnorm[s0_idx + u_w, yg[u_w]] -= scale_g

        if self.alpha_swap > 0.0 and swap_w_tot > 0.0:
            loss_swap = swap_num / swap_w_tot
            dS += (self.alpha_swap / swap_w_tot) * dS_swap_unnorm

        if self.alpha_struct > 0.0 and n_valid_struct > 0:
            loss_struct = struct_sum / float(n_valid_struct)
            dS += (self.alpha_struct / float(n_valid_struct)) * dS_struct_unnorm

        # Backpropagate dS -> (W, b, V, A, B)
        dW = H_eff.T @ dS
        db = np.sum(dS, axis=0)
        db = db - np.mean(db)

        dV = I_eff.T @ dS
        dI = dS @ self.V_.T
        if mask_i is not None:
            dI = dI * mask_i

        dU = dI * R
        dR = dI * U
        dA = dU.T @ H_eff
        dB = dR.T @ Z_group_b

        total_loss = (
            self.alpha_ce * loss_ce
            + self.alpha_swap * loss_swap
            + self.alpha_struct * loss_struct
        )
        metrics = {
            "total": float(total_loss),
            "ce": float(loss_ce),
            "swap": float(loss_swap),
            "struct": float(loss_struct),
        }
        grads = {"W": dW, "b": db, "A": dA, "B": dB, "V": dV}
        return metrics, grads

    def fit(
        self,
        S0: np.ndarray,
        X_voice: np.ndarray,
        y: np.ndarray,
        prompt_ids: Sequence[Any],
        X_sem: Optional[np.ndarray] = None,
    ) -> "CycleAwareSwapInteractionHead":
        """
        Fit `CycleAwareSwapInteractionHead` strictly on training mirror groups + unary examples.
        Initializes `W = 0, b = 0, V = 0` so epoch-0 predictions start EXACTLY at `S^0` (zero warm-start shock!).
        """
        rng = np.random.default_rng(self.seed)
        S0_c = self._center_logits(S0)
        y_arr = np.asarray(y, dtype=np.int64)
        p_arr = np.asarray(prompt_ids)
        X_sem_in = X_voice if X_sem is None else X_sem

        H_all = self._fit_voice_projection(X_voice, y_arr, p_arr)
        Z_item_all = self._fit_register_projection(X_sem_in, p_arr)
        self.pair_weights_ = self._compute_pair_weights_from_training_oof(S0_c, y_arr, p_arr)

        d_h = H_all.shape[1]
        d_z = Z_item_all.shape[1]
        r_int = self.interaction_rank
        C = self.n_classes

        # Initialize linear & interaction output heads near zero so residual starts cleanly at S^0!
        self.W_ = rng.normal(0.0, self.residual_scale_init, size=(d_h, C)) if self.residual_scale_init > 0 else np.zeros((d_h, C), dtype=np.float64)
        self.b_ = np.zeros(C, dtype=np.float64)
        self.A_ = rng.normal(0.0, 1.0 / math.sqrt(max(d_h, 1)), size=(r_int, d_h))
        self.B_ = rng.normal(0.0, 1.0 / math.sqrt(max(d_z, 1)), size=(r_int, d_z))
        self.V_ = np.zeros((r_int, C), dtype=np.float64)

        # Organize indices by prompt group (with automatic 85/15 internal prompt validation checkpointing when >= 25 prompts!)
        by_p: Dict[Any, np.ndarray] = {}
        tmp_p: Dict[Any, List[int]] = defaultdict(list)
        for idx, pid in enumerate(p_arr):
            tmp_p[pid].append(idx)
        for pid, idxs in tmp_p.items():
            by_p[pid] = np.asarray(idxs, dtype=np.int64)
        all_p_keys = list(by_p.keys())
        if len(all_p_keys) >= 25:
            perm_sp = rng.permutation(len(all_p_keys))
            n_val_p = max(4, int(0.15 * len(all_p_keys)))
            val_p_keys = [all_p_keys[i] for i in perm_sp[:n_val_p]]
            p_keys = [all_p_keys[i] for i in perm_sp[n_val_p:]]
            val_idx_flat = np.concatenate([by_p[k] for k in val_p_keys])
            val_slices = []
            off_v = 0
            val_z_list = []
            for vk in val_p_keys:
                gi = by_p[vk]
                val_slices.append((off_v, off_v + len(gi)))
                off_v += len(gi)
                val_z_list.append(np.repeat(np.mean(Z_item_all[gi], axis=0, keepdims=True), len(gi), axis=0))
            val_Z_batch = np.vstack(val_z_list)
        else:
            p_keys = all_p_keys
            val_idx_flat = None
            val_slices = []
            val_Z_batch = None
        N_tot = len(y_arr)

        # Decoupled AdamW state
        params: Dict[str, np.ndarray] = {
            "W": self.W_,
            "b": self.b_,
            "A": self.A_,
            "B": self.B_,
            "V": self.V_,
        }
        best_ckpt = {k: v.copy() for k, v in params.items()}
        best_val_loss = 1e18
        if val_idx_flat is not None and val_Z_batch is not None:
            m0, _ = self._forward_and_grad_batch(
                S0_c[val_idx_flat], H_all[val_idx_flat], val_Z_batch, y_arr[val_idx_flat], val_slices, rng=rng, training=False
            )
            best_val_loss = m0["total"]
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        n_batches_per_ep = max(1, (len(p_keys) + self.batch_prompts - 1) // self.batch_prompts)
        total_steps = max(1, self.n_epochs * n_batches_per_ep)
        step_num = 0
        self.loss_history_ = []

        for ep in range(self.n_epochs):
            perm_keys = [p_keys[i] for i in rng.permutation(len(p_keys))]
            ep_metrics = defaultdict(float)
            ep_batches = 0

            for b0 in range(0, len(perm_keys), self.batch_prompts):
                b_keys = perm_keys[b0 : b0 + self.batch_prompts]
                idx_list: List[np.ndarray] = []
                z_list: List[np.ndarray] = []
                slices: List[Tuple[int, int]] = []
                cur_off = 0

                for pk in b_keys:
                    g_idx = by_p[pk]
                    m = len(g_idx)
                    idx_list.append(g_idx)
                    slices.append((cur_off, cur_off + m))
                    cur_off += m

                    # Codex Sec. 7.2: Random group masking + occasional outlier neighbor injection in z_G
                    if m == 1 or rng.random() < 0.12:
                        # Singleton register representation for every member
                        z_g = Z_item_all[g_idx]
                    else:
                        if rng.random() < self.group_mask_prob:
                            keep_n = int(rng.integers(max(1, m // 3), m + 1))
                            sub_g = rng.choice(g_idx, size=keep_n, replace=False)
                        else:
                            sub_g = g_idx
                        if rng.random() < self.noise_neighbor_prob:
                            noise_i = rng.integers(0, N_tot, size=1)
                            sub_g = np.concatenate([sub_g, noise_i])
                        z_mean = np.mean(Z_item_all[sub_g], axis=0, keepdims=True)
                        z_g = np.repeat(z_mean, m, axis=0)
                    z_list.append(z_g)

                flat_idx = np.concatenate(idx_list)
                Z_batch = np.vstack(z_list)
                metrics, grads = self._forward_and_grad_batch(
                    S0_c[flat_idx],
                    H_all[flat_idx],
                    Z_batch,
                    y_arr[flat_idx],
                    slices,
                    rng=rng,
                    training=True,
                )

                step_num += 1
                # Linear warmup (10%) + Cosine Annealing LR schedule
                warmup = max(1, int(0.10 * total_steps))
                if step_num <= warmup:
                    lr_t = self.lr * (float(step_num) / float(warmup))
                else:
                    prog = float(step_num - warmup) / float(max(total_steps - warmup, 1))
                    lr_t = self.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)

                for k, p_arr_w in params.items():
                    g_w = grads[k]
                    # Clip gradient norm defensively
                    gnorm = float(np.linalg.norm(g_w))
                    if gnorm > 5.0:
                        g_w = g_w * (5.0 / gnorm)
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * g_w
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (g_w * g_w)
                    m_hat = m_adam[k] / bc1
                    v_hat = v_adam[k] / bc2
                    wd = 0.0 if k == "b" else self.weight_decay
                    p_arr_w *= (1.0 - lr_t * wd)
                    p_arr_w -= lr_t * (m_hat / (np.sqrt(v_hat) + eps_adam))

                for mk, mv in metrics.items():
                    ep_metrics[mk] += mv
                ep_batches += 1

            self.loss_history_.append({mk: mv / max(ep_batches, 1) for mk, mv in ep_metrics.items()})
            if val_idx_flat is not None and val_Z_batch is not None:
                mv_val, _ = self._forward_and_grad_batch(
                    S0_c[val_idx_flat],
                    H_all[val_idx_flat],
                    val_Z_batch,
                    y_arr[val_idx_flat],
                    val_slices,
                    rng=rng,
                    training=False,
                )
                if mv_val["total"] < best_val_loss - 1e-6:
                    best_val_loss = mv_val["total"]
                    best_ckpt = {k: v.copy() for k, v in params.items()}

        if val_idx_flat is not None:
            for k in params:
                params[k][:] = best_ckpt[k]

        self.is_fitted_ = True
        return self

    def predict_logits(
        self,
        S0: np.ndarray,
        X_voice: np.ndarray,
        X_sem: Optional[np.ndarray] = None,
        group_ids: Optional[Sequence[Any]] = None,
        group_confidence: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute residual interaction logits `S_{i,c}` at inference time.
        If `group_ids` (gold or inferred partition clusters) are provided, pools `z_G` over each group
        (interpolating smoothly toward `z_{i}` when `group_confidence` is low!). If `group_ids=None`,
        uses passage-level register `z_{i}` directly.
        """
        if not self.is_fitted_:
            raise RuntimeError("CycleAwareSwapInteractionHead must be fit before predict_logits")
        assert self.W_ is not None and self.b_ is not None
        assert self.A_ is not None and self.B_ is not None and self.V_ is not None

        S0_c = self._center_logits(S0)
        X_sem_in = X_voice if X_sem is None else X_sem
        H = self._transform_voice(X_voice)
        Z_item = self._transform_register_items(X_sem_in)

        if group_ids is None:
            Z_g = Z_item
        else:
            Z_g = Z_item.copy()
            by_g: Dict[Any, List[int]] = defaultdict(list)
            for idx, gid in enumerate(group_ids):
                by_g[gid].append(idx)
            for _, idxs in by_g.items():
                if len(idxs) >= 2:
                    g_arr = np.asarray(idxs, dtype=np.int64)
                    z_mean = np.mean(Z_item[g_arr], axis=0, keepdims=True)
                    if group_confidence is not None:
                        c_w = np.clip(np.asarray(group_confidence, dtype=np.float64)[g_arr], 0.0, 1.0)[:, None]
                        Z_g[g_arr] = (1.0 - c_w) * Z_item[g_arr] + c_w * z_mean
                    else:
                        Z_g[g_arr] = z_mean

        U = H @ self.A_.T
        R = Z_g @ self.B_.T
        I_vec = U * R
        b_centered = self.b_ - np.mean(self.b_)
        return S0_c + (H @ self.W_) + b_centered[None, :] + (I_vec @ self.V_)

    def predict_proba(
        self,
        S0: np.ndarray,
        X_voice: np.ndarray,
        X_sem: Optional[np.ndarray] = None,
        group_ids: Optional[Sequence[Any]] = None,
        group_confidence: Optional[np.ndarray] = None,
        temperature: float = 1.0,
    ) -> np.ndarray:
        S = self.predict_logits(
            S0, X_voice, X_sem=X_sem, group_ids=group_ids, group_confidence=group_confidence
        )
        return softmax(S / max(temperature, 1e-4), axis=1)


# =============================================================================
# 5. Exact 32-Category Conditional Token-Choice Fisher Vocabulary Matrix &
#    r=24 Within-Prompt Log-Covariance Helpers (Codex Sec. 8 & Sec. 9)
# =============================================================================

TOKEN_CATEGORY_NAMES_32: Tuple[str, ...] = (
    "em_dash",
    "en_dash_hyphen",
    "semicolon",
    "colon",
    "comma",
    "terminal_period",
    "question_exclaim",
    "ellipsis",
    "single_newline",
    "double_newline",
    "curly_apostrophe",
    "straight_apostrophe",
    "curly_double_quote",
    "straight_double_quote",
    "paren_open_close",
    "bracket_brace",
    "markdown_bold_italic",
    "markdown_header_list",
    "markdown_code_backtick",
    "numeral_digit",
    "math_operator_symbol",
    "contraction_suffix",
    "contrastive_pivot",
    "additive_pivot",
    "causal_pivot",
    "epistemic_hedge",
    "exemplification_marker",
    "function_determiner_prep",
    "pronoun_first_second",
    "word_start_space",
    "subword_continuation",
    "capitalized_onset",
)

_SET_CONTRASTIVE = frozenset({
    "however", "but", "yet", "although", "though", "whereas", "instead",
    "nevertheless", "nonetheless", "conversely", "while", "rather",
})
_SET_ADDITIVE = frozenset({
    "moreover", "furthermore", "additionally", "besides", "also",
    "similarly", "likewise", "indeed", "notably",
})
_SET_CAUSAL = frozenset({
    "therefore", "thus", "hence", "consequently", "accordingly",
    "because", "since", "overall", "ultimately",
})
_SET_HEDGE = frozenset({
    "perhaps", "maybe", "likely", "often", "typically", "might", "could",
    "may", "seems", "arguably", "generally", "usually", "possibly", "somewhat", "roughly",
})
_SET_EXEMPLIFY = frozenset({
    "e.g", "i.e", "example", "instance", "specifically", "namely", "particular", "such",
})
_SET_FUNC_DET_PREP = frozenset({
    "the", "a", "an", "of", "in", "to", "for", "with", "on", "at",
    "from", "by", "about", "into", "through", "over", "between", "under", "within",
})
_SET_PRONOUN_12 = frozenset({
    "i", "we", "our", "us", "my", "you", "your", "let",
})
_SET_CONTRACTION_SUFFIX = frozenset({
    "'s", "\u2019s", "n't", "n\u2019t", "'re", "\u2019re", "'ve", "\u2019ve",
    "'ll", "\u2019ll", "'d", "\u2019d", "'m", "\u2019m",
})


def classify_decoded_token_32(tok_str: str) -> np.ndarray:
    """Map a single decoded vocabulary token string to its 32 binary style-category indicators."""
    phi = np.zeros(32, dtype=np.float32)
    if not tok_str:
        return phi

    s = tok_str
    stripped = s.strip()
    low_word = stripped.strip(".,;:?!()[]{}\"'`\u2018\u2019\u201c\u201d").lower()

    if "\u2014" in s or "--" in s:
        phi[0] = 1.0
    elif "\u2013" in s or ("-" in s and stripped != "-"):
        phi[1] = 1.0
    if ";" in s:
        phi[2] = 1.0
    if ":" in s:
        phi[3] = 1.0
    if "," in s:
        phi[4] = 1.0
    if "\u2026" in s or "..." in s:
        phi[7] = 1.0
    elif "." in s:
        phi[5] = 1.0
    if "?" in s or "!" in s:
        phi[6] = 1.0
    if "\n\n" in s:
        phi[9] = 1.0
    elif "\n" in s:
        phi[8] = 1.0
    if "\u2019" in s or "\u2018" in s:
        phi[10] = 1.0
    if "'" in s:
        phi[11] = 1.0
    if "\u201c" in s or "\u201d" in s:
        phi[12] = 1.0
    if '"' in s:
        phi[13] = 1.0
    if "(" in s or ")" in s:
        phi[14] = 1.0
    if any(ch in s for ch in "[]{}"):
        phi[15] = 1.0
    if "**" in s or "__" in s or (stripped == "*" and not s.startswith("\n")):
        phi[16] = 1.0
    if stripped.startswith("#") or s in ("\n- ", "\n* ", "- ", "* ") or re.match(r"^\s*\d+\.\s*$", s):
        phi[17] = 1.0
    if "`" in s:
        phi[18] = 1.0
    if any(ch.isdigit() for ch in s):
        phi[19] = 1.0
    if any(ch in s for ch in "=+<>±×÷^\\$"):
        phi[20] = 1.0

    low_strip = stripped.lower()
    if low_strip in _SET_CONTRACTION_SUFFIX or re.search(r"[a-z]['\u2019][a-z]", low_strip):
        phi[21] = 1.0
    if low_word in _SET_CONTRASTIVE:
        phi[22] = 1.0
    if low_word in _SET_ADDITIVE:
        phi[23] = 1.0
    if low_word in _SET_CAUSAL:
        phi[24] = 1.0
    if low_word in _SET_HEDGE:
        phi[25] = 1.0
    if low_word in _SET_EXEMPLIFY:
        phi[26] = 1.0
    if low_word in _SET_FUNC_DET_PREP:
        phi[27] = 1.0
    if low_word in _SET_PRONOUN_12:
        phi[28] = 1.0
    if s[0] == " ":
        phi[29] = 1.0
    elif stripped.isalnum():
        phi[30] = 1.0
    if len(stripped) >= 2 and stripped[0].isupper() and stripped[1:].islower():
        phi[31] = 1.0
    return phi


def build_token_category_matrix_32(tokenizer: Any, vocab_size: Optional[int] = None) -> np.ndarray:
    """
    Build the `(V, 32)` binary token-category matrix `Phi` for any HuggingFace causal LM tokenizer
    (`Qwen/Qwen3-4B-Base`, `HuggingFaceTB/SmolLM2-1.7B`, etc.) in ~0.8s so full-vocabulary expectations
    `E_{p_t}[phi_k]` and `I_{t,kk} = E_{p_t}[phi_k] * (1 - E_{p_t}[phi_k])` execute as ONE Tensor-Core GEMM!
    """
    n_tok = len(tokenizer)
    V = int(vocab_size if vocab_size is not None else n_tok)
    n_decode = min(V, n_tok)
    Phi = np.zeros((V, 32), dtype=np.float32)
    # Batch decode valid single-token sequences cleanly (leaving any hardware-padded tail rows >= len(tokenizer) as 0)
    chunk = 4096
    for i0 in range(0, n_decode, chunk):
        i1 = min(n_decode, i0 + chunk)
        ids_batch = [[tid] for tid in range(i0, i1)]
        decoded = tokenizer.batch_decode(ids_batch, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        for offset, tok_s in enumerate(decoded):
            Phi[i0 + offset] = classify_decoded_token_32(tok_s)
    return Phi


def svec_spd_log_covariance(
    U_tokens: np.ndarray,
    shrinkage_lambda: float = 0.20,
    eps: float = 1e-4,
    min_tokens: int = 4,
) -> np.ndarray:
    """
    Codex Sec. 9.2 Compressed SPD Log-Covariance Symmetric Vectorization `svec(log C_lambda)`:
      - Given projected token sequence `U_tokens` of shape `(T, r)` (e.g. `r = 24`):
          C        = (1 / (T - 1)) sum_t (u_t - u_bar)(u_t - u_bar)^T
          C_lambda = (1 - lambda) * C + lambda * (tr(C) / r) * I_r + eps * I_r
      - Returns `svec(log C_lambda)` of length `r * (r + 1) // 2` (`300` for `r = 24`),
        multiplying off-diagonal entries by `sqrt(2)` so `||svec(A)||_2 == ||A||_F`.
      - Short passages (`T < min_tokens`) safely return `svec(log((1 + eps) I_r))` (~0 vector).
    """
    U = np.asarray(U_tokens, dtype=np.float64)
    if U.ndim != 2:
        raise ValueError(f"Expected 2D token array (T, r), got {U.shape}")
    T, r = U.shape
    out_dim = (r * (r + 1)) // 2
    if T < min_tokens:
        return np.zeros(out_dim, dtype=np.float32)

    Uc = U - np.mean(U, axis=0, keepdims=True)
    C = (Uc.T @ Uc) / float(T - 1)
    tr_mean = float(np.trace(C)) / float(max(r, 1))
    C_lam = (1.0 - shrinkage_lambda) * C + (shrinkage_lambda * tr_mean + eps) * np.eye(r, dtype=np.float64)

    evals, evecs = eigh(C_lam)
    log_evals = np.log(np.maximum(evals, 1e-8))
    log_C = (evecs * log_evals[None, :]) @ evecs.T

    iu, ju = np.triu_indices(r)
    vals = log_C[iu, ju].copy()
    off_diag = iu != ju
    vals[off_diag] *= math.sqrt(2.0)
    return vals.astype(np.float32)


def fit_within_prompt_residual_projection(
    X_passages: np.ndarray,
    prompt_ids: Sequence[Any],
    rank: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Codex Sec. 9.2 Option 2: Fit `r = 24` projection matrix `P in R^{D x r}` and global mean `mu in R^D`
    strictly on training within-prompt residuals `x_{p,c} - x_bar_p` so token-covariance `svec(log C_lambda)`
    captures within-prompt voice dispersion rather than prompt-topic variance!
    """
    X = np.asarray(X_passages, dtype=np.float32)
    N, D = X.shape
    mu = X.mean(axis=0, dtype=np.float64).astype(np.float32)

    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)

    res_rows = []
    for _, idxs in by_p.items():
        if len(idxs) < 2:
            continue
        g = np.asarray(idxs, dtype=np.int64)
        xg = X[g].astype(np.float64)
        res_rows.append(xg - xg.mean(axis=0, keepdims=True))

    if res_rows:
        R = np.vstack(res_rows)
    else:
        R = (X - mu).astype(np.float64)

    r_eff = min(rank, D, max(1, len(R)))
    if R.shape[0] >= R.shape[1]:
        cov = (R.T @ R) / float(max(len(R), 1))
        evals, evecs = eigh(cov)
        P = evecs[:, np.argsort(-evals)[:r_eff]]
    else:
        _, _, vt = np.linalg.svd(R, full_matrices=False)
        P = vt[:r_eff].T

    return mu, P.astype(np.float32)
