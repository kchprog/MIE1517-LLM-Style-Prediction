"""
Single Monolithic Interpretable Canonical Voice Classifier (`interpretable_monolithic_voice.py`).

Pure NumPy/SciPy, < 1.0 GB peak RAM across 270,528 x 5,120 streaming passages, ZERO MoE gates:
  1. Exact 1-Pass Frisch-Waugh-Lovell (FWL) Prompt-Effect Absorption + Voice-Guarded Oblique
     Prompt De-Biasing + Spiked Predictive Whitening (exact full-space Cholesky solver at d = 5,120
     with zero subspace compression loss on the 17 Fisher canonical axes, or direct DGJ eigendecomposition
     for moderate d <= working_dim).
  2. Low-Dimensional Chernoff-Fisher Canonical Voice Subspace (W in R^{d x r}, default r = 24:
     17 Reduced-Rank Fisher Mean-Canonical Axes + 7 Loog-Duin / Kumar-Andreou Heteroscedastic
     Chernoff Variance-Contrast Axes) with full human-readable lab & sibling attribution (`axis_summary()`).
  3. Exact Full-Rank r x r Length-Heteroscedastic Measurement-Error Bayes Covariance inside R^r:
         Sigma_c(L) = Sigma_c^(voice) + (sigma_tok^2 / L_eff(L)) * Sigma^(within)
     evaluated via Simultaneous Congruence Diagonalization in O(N * C * r) with exact
     `-0.5 * log|Sigma_c(L)|` broad-attractor volume penalty and optional inductive
     Balanced-Marginal Dual Offset `b_c`.
  4. Exact 4-Term & Per-Axis Additive Log-Posterior Attribution (`explain_prediction`) with
     machine-precision (`< 1e-11`) conservation laws and zero black-box routing weights.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

from .config_data import get_labs
from .fwl_spiked_joint_bayes import dgj_spiked_shrinkage_eigenvalues


# ---------------------------------------------------------------------------
# Block Pre-Normalization & Voice-Guarded Oblique Prompt Projector
# ---------------------------------------------------------------------------


def _apply_single_block_prenorm(
    X_blk: np.ndarray,
    g_mean: np.ndarray,
    g_inv_std: np.ndarray,
    pre_norm: str,
) -> np.ndarray:
    """Standardize and apply smooth heavy-tail taming on a single feature block."""
    Xs = (np.asarray(X_blk, dtype=np.float32) - g_mean) * g_inv_std
    mode = str(pre_norm).lower().strip()
    if mode in ("none", "zscore", "standard", ""):
        return Xs
    d = Xs.shape[1]
    scale = np.float32(np.sqrt(max(d, 1)))
    if mode == "tanh4":
        return (np.float32(4.0) * np.tanh(Xs * np.float32(0.25))).astype(np.float32)
    if mode == "tanh4_l2":
        t = (np.float32(4.0) * np.tanh(Xs * np.float32(0.25))).astype(np.float32)
        nrm = np.maximum(np.linalg.norm(t, axis=1, keepdims=True), np.float32(1e-8))
        return (t * (scale / nrm)).astype(np.float32)
    if mode == "spow75":
        return (np.sign(Xs) * (np.abs(Xs) ** np.float32(0.75))).astype(np.float32)
    if mode == "spow75_l2":
        t = (np.sign(Xs) * (np.abs(Xs) ** np.float32(0.75))).astype(np.float32)
        nrm = np.maximum(np.linalg.norm(t, axis=1, keepdims=True), np.float32(1e-8))
        return (t * (scale / nrm)).astype(np.float32)
    raise ValueError(f"Unsupported pre_norm={pre_norm!r}")


def _apply_blockwise_prenorm(
    X: np.ndarray,
    g_mean: np.ndarray,
    g_inv_std: np.ndarray,
    block_slices: Sequence[Tuple[int, int]],
    pre_norm: str,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Apply blockwise standardization + pre-normalization without cross-layer scale distortion."""
    X_arr = np.asarray(X)
    n, d = X_arr.shape
    if len(block_slices) <= 1:
        res = _apply_single_block_prenorm(X_arr, g_mean, g_inv_std, pre_norm)
        return res.astype(dtype, copy=False)
    out = np.empty((n, d), dtype=dtype)
    for b0, b1 in block_slices:
        out[:, b0:b1] = _apply_single_block_prenorm(
            X_arr[:, b0:b1], g_mean[b0:b1], g_inv_std[b0:b1], pre_norm
        ).astype(dtype, copy=False)
    return out


def _infer_block_slices(
    d: int,
    block_dims: Optional[Sequence[int]] = None,
    block_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Tuple[int, int]], List[str]]:
    """Infer natural view blocks (e.g., L5 + L23 = (2560, 2560) or L5 + L23 + role_res = (2560, 2560, 2560))."""
    if block_dims is not None:
        if sum(int(x) for x in block_dims) != int(d):
            raise ValueError(f"sum(block_dims)={sum(block_dims)} != d={d}")
        dims = [int(x) for x in block_dims]
    elif d == 5120:
        dims = [2560, 2560]
    elif d == 7680:
        dims = [2560, 2560, 2560]
    elif d > 2560 and d % 2560 == 0:
        dims = [2560] * (d // 2560)
    else:
        dims = [int(d)]

    slices: List[Tuple[int, int]] = []
    cur = 0
    for dm in dims:
        slices.append((cur, cur + dm))
        cur += dm

    if block_names is not None and len(block_names) == len(slices):
        names = [str(nm) for nm in block_names]
    elif len(slices) == 2 and dims == [2560, 2560]:
        names = ["L5_surface_syntax", "L23_deep_discourse"]
    elif len(slices) == 3 and dims == [2560, 2560, 2560]:
        names = ["L5_surface_syntax", "L23_deep_discourse", "role_syntactic_residual"]
    elif len(slices) == 1:
        names = ["full_representation"]
    else:
        names = [f"view_block_{i}" for i in range(len(slices))]
    return slices, names


class VoiceGuardedObliqueProjector:
    """
    Behrens-Scharf (1994) / Voice-Guarded LEACE (Belrose et al., 2023) Oblique Prompt Eraser.

    Given an author-voice subspace basis `H` (col(H), dim r_H) and a prompt-nuisance subspace
    basis `S` (col(S), dim k) that may overlap obliquely (`cos(theta) != 0`), constructs the
    low-rank factors `(S_eff, R_eff)` of the idempotent oblique operator:
        E = I - S_eff @ R_eff^T,    where R_eff^T = (S_eff^T P_H^perp S_eff)^{-1} S_eff^T P_H^perp.

    Exact Mathematical Invariants:
      1. `E @ H == H` (zero shrinkage or rotation of true voice directions correlated with register).
      2. `E @ S_eff == 0` (exact annihilation of guarded prompt-register directions).
      3. `E @ (E @ X) == E @ X` (idempotence).
    """

    def __init__(self, max_cos_angle: float = 0.92, ridge: float = 1e-10) -> None:
        self.max_cos_angle = float(np.clip(max_cos_angle, 0.1, 0.999))
        self.ridge = float(max(ridge, 0.0))
        self.H_orth_: Optional[np.ndarray] = None
        self.S_eff_: Optional[np.ndarray] = None
        self.R_eff_: Optional[np.ndarray] = None
        self.principal_cosines_: Optional[np.ndarray] = None

    def fit(self, H_voice: np.ndarray, S_prompt: np.ndarray) -> "VoiceGuardedObliqueProjector":
        H = np.asarray(H_voice, dtype=np.float64)
        S = np.asarray(S_prompt, dtype=np.float64)
        if H.ndim != 2 or S.ndim != 2 or H.shape[0] != S.shape[0]:
            raise ValueError(f"Expected 2D bases H (d, r_H) and S (d, k) with matching d; got {H.shape}, {S.shape}")
        d = H.shape[0]

        if H.shape[1] > 0:
            u_h, sv_h, _ = np.linalg.svd(H, full_matrices=False)
            keep_h = sv_h > 1e-9 * max(float(sv_h[0]), 1e-12)
            H_q = u_h[:, keep_h]
        else:
            H_q = np.zeros((d, 0), dtype=np.float64)

        if S.shape[1] > 0:
            u_s, sv_s, _ = np.linalg.svd(S, full_matrices=False)
            keep_s = sv_s > 1e-9 * max(float(sv_s[0]), 1e-12)
            S_q = u_s[:, keep_s]
        else:
            S_q = np.zeros((d, 0), dtype=np.float64)

        self.H_orth_ = H_q
        if S_q.shape[1] == 0:
            self.S_eff_ = np.zeros((d, 0), dtype=np.float64)
            self.R_eff_ = np.zeros((d, 0), dtype=np.float64)
            self.principal_cosines_ = np.zeros(0, dtype=np.float64)
            return self

        if H_q.shape[1] > 0:
            _, cos_vals, vt_s = np.linalg.svd(H_q.T @ S_q, full_matrices=True)
            S_canon = S_q @ vt_s.T
            full_cos = np.zeros(S_canon.shape[1], dtype=np.float64)
            full_cos[: len(cos_vals)] = np.clip(cos_vals, 0.0, 1.0)
            keep_angle = full_cos <= self.max_cos_angle
            S_eff = S_canon[:, keep_angle]
            self.principal_cosines_ = full_cos[keep_angle]
        else:
            S_eff = S_q
            self.principal_cosines_ = np.zeros(S_q.shape[1], dtype=np.float64)

        if S_eff.shape[1] == 0:
            self.S_eff_ = np.zeros((d, 0), dtype=np.float64)
            self.R_eff_ = np.zeros((d, 0), dtype=np.float64)
            return self

        if H_q.shape[1] > 0:
            S_perp = S_eff - H_q @ (H_q.T @ S_eff)
        else:
            S_perp = S_eff.copy()

        gram = S_eff.T @ S_perp
        gram = 0.5 * (gram + gram.T)
        if self.ridge > 0.0:
            gram[np.diag_indices_from(gram)] += self.ridge
        R_eff = np.linalg.solve(gram, S_perp.T).T
        self.S_eff_ = np.ascontiguousarray(S_eff, dtype=np.float64)
        self.R_eff_ = np.ascontiguousarray(R_eff, dtype=np.float64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        if self.S_eff_ is None or self.R_eff_ is None or self.S_eff_.shape[1] == 0:
            return X64.copy()
        return X64 - (X64 @ self.R_eff_) @ self.S_eff_.T

    def apply_left(self, V: np.ndarray) -> np.ndarray:
        V64 = np.asarray(V, dtype=np.float64)
        if self.S_eff_ is None or self.R_eff_ is None or self.S_eff_.shape[1] == 0:
            return V64.copy()
        return V64 - self.S_eff_ @ (self.R_eff_.T @ V64)


def _spd_eig_clip(mat: np.ndarray, min_eig: float = 1e-5, max_eig: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    ev, V = np.linalg.eigh(sym)
    ev = np.maximum(ev, float(min_eig))
    if max_eig is not None:
        ev = np.minimum(ev, float(max_eig))
    return ev, V


def _spd_log_and_inv_sqrt(
    mat: np.ndarray,
    min_eig: float = 1e-4,
    max_eig: Optional[float] = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ev, V = _spd_eig_clip(mat, min_eig=min_eig, max_eig=max_eig)
    mat_reg = (V * ev[None, :]) @ V.T
    log_mat = (V * np.log(ev)[None, :]) @ V.T
    inv_sqrt = (V * (1.0 / np.sqrt(ev))[None, :]) @ V.T
    return 0.5 * (mat_reg + mat_reg.T), 0.5 * (log_mat + log_mat.T), 0.5 * (inv_sqrt + inv_sqrt.T)


# ---------------------------------------------------------------------------
# Main Monolithic Classifier: InterpretableCanonicalVoiceClassifier
# ---------------------------------------------------------------------------


class InterpretableCanonicalVoiceClassifier:
    """
    Single Monolithic Interpretable Canonical Voice Classifier (Zero MoE Gates).
    """

    def __init__(
        self,
        r_canonical: int = 24,
        lambda_prompt: float = 1.0,
        pre_norm: str = "none",
        qda_shrinkage: Optional[float] = None,
        prior_mode: str = "uniform",
        use_balanced_offset: bool = True,
        calibrate_temperature: bool = True,
        use_length_scaling: bool = True,
        oblique_prompt_rank: int = 0,
        mundlak_tau: Optional[float] = 3.0,
        working_dim: int = 768,
        min_tok_len: float = 16.0,
        default_tok_len: float = 115.0,
        default_tok_noise_frac: float = 0.28,
        dgj_loss: str = "fisher_kl",
        chunk_size: int = 8192,
        random_state: int = 42,
    ) -> None:
        self.r_canonical = int(max(r_canonical, 1))
        self.lambda_prompt = float(max(lambda_prompt, 0.0))
        self.pre_norm = str(pre_norm)
        self.qda_shrinkage = None if qda_shrinkage is None else float(np.clip(qda_shrinkage, 0.0, 1.0))
        self.prior_mode = str(prior_mode).lower().strip()
        self.use_balanced_offset = bool(use_balanced_offset)
        self.calibrate_temperature = bool(calibrate_temperature)
        self.use_length_scaling = bool(use_length_scaling)
        self.oblique_prompt_rank = int(max(oblique_prompt_rank, 0))
        self.mundlak_tau = None if mundlak_tau is None else float(max(mundlak_tau, 1e-3))
        self.working_dim = int(max(working_dim, 64))
        self.min_tok_len = float(max(min_tok_len, 1.0))
        self.default_tok_len = float(max(default_tok_len, self.min_tok_len))
        self.default_tok_noise_frac = float(np.clip(default_tok_noise_frac, 0.0, 0.70))
        self.dgj_loss = str(dgj_loss)
        self.chunk_size = int(max(chunk_size, 512))
        self.random_state = int(random_state)

        self.n_classes_: int = 0
        self.d_: int = 0
        self.r_: int = 0
        self.r_fisher_: int = 0
        self.r_chernoff_: int = 0
        self.classes_: np.ndarray = np.array([], dtype=object)
        self.labs_: np.ndarray = np.array([], dtype=object)
        self.block_slices_: List[Tuple[int, int]] = []
        self.block_names_: List[str] = []

        self.g_mean_: Optional[np.ndarray] = None
        self.g_inv_std_: Optional[np.ndarray] = None
        self.oblique_eraser_: Optional[VoiceGuardedObliqueProjector] = None
        self.W_canonical_: Optional[np.ndarray] = None
        self.canonical_means_: Optional[np.ndarray] = None
        self.Sigma_within_r_: Optional[np.ndarray] = None
        self.Sigma_voice_r_: Optional[np.ndarray] = None
        self.Sigma_ref_r_: Optional[np.ndarray] = None

        self._Phi_c_: Optional[np.ndarray] = None
        self._d_c_: Optional[np.ndarray] = None
        self._logdet_within_: float = 0.0

        self.l_ref_: float = 115.0
        self.tok_noise_frac_: float = 0.0
        self.sigma_tok_sq_: float = 0.0
        self.inv_temperature_: float = 1.0
        self.log_priors_: Optional[np.ndarray] = None
        self.balanced_offsets_: Optional[np.ndarray] = None
        self.prior_offset_vec_: Optional[np.ndarray] = None

        self.axis_eigenvalues_: Optional[np.ndarray] = None
        self.axis_types_: List[str] = []
        self.diagnostics_: Dict[str, Any] = {}

    def fit(
        self,
        X: np.ndarray,
        y: Sequence[Any],
        prompt_ids: Optional[Sequence[Any]] = None,
        tok_len: Optional[Sequence[float]] = None,
        class_names: Optional[Sequence[str]] = None,
        block_dims: Optional[Sequence[int]] = None,
        block_names: Optional[Sequence[str]] = None,
    ) -> "InterpretableCanonicalVoiceClassifier":
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array X (N, d), got shape {X_arr.shape}")
        n, d = X_arr.shape
        y_raw = np.asarray(y)
        if y_raw.dtype.kind in ("i", "u"):
            y_int = y_raw.astype(np.int64)
            n_cls = len(class_names) if class_names is not None else int(np.max(y_int) + 1)
            c_names = (
                [str(c) for c in class_names]
                if class_names is not None
                else [f"class_{i:02d}" for i in range(n_cls)]
            )
        else:
            if class_names is not None:
                c_names = [str(c) for c in class_names]
            else:
                c_names = sorted(np.unique(y_raw.astype(str)).tolist())
            c2i = {c: i for i, c in enumerate(c_names)}
            y_int = np.array([c2i[str(v)] for v in y_raw], dtype=np.int64)
            n_cls = len(c_names)

        if prompt_ids is None:
            p_int = np.arange(n, dtype=np.int64)
        else:
            _, p_inv = np.unique(np.asarray(prompt_ids), return_inverse=True)
            p_int = p_inv.astype(np.int64)

        tl_arr = None if tok_len is None else np.asarray(tok_len, dtype=np.float64)

        def _chunk_iter():
            for i0 in range(0, n, self.chunk_size):
                i1 = min(i0 + self.chunk_size, n)
                if tl_arr is not None:
                    yield X_arr[i0:i1], y_int[i0:i1], p_int[i0:i1], tl_arr[i0:i1]
                else:
                    yield X_arr[i0:i1], y_int[i0:i1], p_int[i0:i1]

        return self.fit_streaming(
            chunk_iter_fn=_chunk_iter,
            n_classes=n_cls,
            d=d,
            class_names=c_names,
            block_dims=block_dims,
            block_names=block_names,
        )

    @staticmethod
    def _unpack_chunk(
        item: Tuple[Any, ...]
    ) -> Tuple[np.ndarray, np.ndarray, Any, Optional[np.ndarray]]:
        if len(item) == 4:
            X_ch, y_ch, p_ch, l_ch = item
            tl = None if l_ch is None else np.asarray(l_ch, dtype=np.float64)
            return np.asarray(X_ch), np.asarray(y_ch, dtype=np.int64), np.asarray(p_ch), tl
        if len(item) == 3:
            X_ch, y_ch, p_ch = item
            return np.asarray(X_ch), np.asarray(y_ch, dtype=np.int64), np.asarray(p_ch), None
        raise ValueError(f"Expected 3-tuple or 4-tuple from chunk_iter_fn, got {len(item)}-tuple.")

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[Any, ...]]],
        n_classes: int,
        d: int,
        class_names: Optional[Sequence[str]] = None,
        block_dims: Optional[Sequence[int]] = None,
        block_names: Optional[Sequence[str]] = None,
    ) -> "InterpretableCanonicalVoiceClassifier":
        C = int(n_classes)
        d = int(d)
        self.n_classes_ = C
        self.d_ = d
        self.classes_ = np.asarray(
            [str(c) for c in class_names]
            if class_names is not None
            else [f"class_{i:02d}" for i in range(C)],
            dtype=object,
        )
        self.labs_ = get_labs(self.classes_)
        self.block_slices_, self.block_names_ = _infer_block_slices(d, block_dims=block_dims, block_names=block_names)

        # ── Pass 1: Global Moments, Class Counts, Prompt Multiplicity Table, & Length Stats ──
        n_all = 0
        s1 = np.zeros(d, dtype=np.float64)
        s2 = np.zeros(d, dtype=np.float64)
        cls_counts = np.zeros(C, dtype=np.int64)
        prompt_counts_map: Dict[Any, int] = {}
        inv_len_sum = 0.0
        n_len_obs = 0
        has_var_len = False
        min_l_seen = float("inf")
        max_l_seen = 0.0

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, p_ch, tl_ch = self._unpack_chunk(raw_item)
            X64 = X_ch.astype(np.float64, copy=False)
            n_ch = len(X64)
            if n_ch == 0:
                continue
            n_all += n_ch
            s1 += X64.sum(axis=0)
            s2 += np.einsum("ij,ij->j", X64, X64)
            cls_counts += np.bincount(y_ch, minlength=C)

            up, cp = np.unique(p_ch, return_counts=True)
            for pid, cnt in zip(up.tolist(), cp.tolist()):
                prompt_counts_map[pid] = prompt_counts_map.get(pid, 0) + int(cnt)

            if tl_ch is not None and len(tl_ch) == n_ch:
                le = np.maximum(tl_ch, self.min_tok_len)
                inv_len_sum += float(np.sum(1.0 / le))
                n_len_obs += n_ch
                min_l_seen = min(min_l_seen, float(np.min(le)))
                max_l_seen = max(max_l_seen, float(np.max(le)))

        if n_all == 0:
            raise ValueError("Empty training stream passed to fit_streaming().")

        g_mean64 = s1 / float(n_all)
        g_var64 = np.maximum(s2 / float(n_all) - g_mean64 * g_mean64, 1e-12)
        self.g_mean_ = g_mean64.astype(np.float32)
        self.g_inv_std_ = (1.0 / np.sqrt(g_var64)).astype(np.float32)

        if n_len_obs > 0 and inv_len_sum > 0.0:
            self.l_ref_ = float(n_len_obs / inv_len_sum)
            has_var_len = (max_l_seen - min_l_seen) > 1.0
        else:
            self.l_ref_ = float(self.default_tok_len)

        mirror_pids_list = sorted([pid for pid, cnt in prompt_counts_map.items() if cnt >= 2])
        P_mirror = len(mirror_pids_list)
        has_mirrors = P_mirror > 0
        if has_mirrors:
            mirror_pids_arr = np.asarray(mirror_pids_list)
            mirror_cnts = np.array([prompt_counts_map[pid] for pid in mirror_pids_list], dtype=np.float64)
        else:
            mirror_pids_arr = np.zeros(0, dtype=np.int64)
            mirror_cnts = np.zeros(0, dtype=np.float64)

        def _map_to_mirror_slots(p_arr: np.ndarray) -> np.ndarray:
            if not has_mirrors or len(p_arr) == 0:
                return np.full(len(p_arr), -1, dtype=np.int64)
            pos = np.searchsorted(mirror_pids_arr, p_arr)
            valid = pos < P_mirror
            slots = np.full(len(p_arr), -1, dtype=np.int64)
            if np.any(valid):
                v_idx = np.where(valid)[0]
                matched = mirror_pids_arr[pos[v_idx]] == p_arr[v_idx]
                slots[v_idx[matched]] = pos[v_idx[matched]]
            return slots

        # ── Pass 2: Exact 1-Pass 18 x 18 FWL Two-Way Prompt Absorption ──
        use_fp32_sp = (P_mirror * d) > 20_000_000
        sp_dtype = np.float32 if use_fp32_sp else np.float64
        S_P_mir = np.zeros((max(P_mirror, 1), d), dtype=sp_dtype) if has_mirrors else np.zeros((0, d), dtype=np.float64)
        S_C_mir = np.zeros((C, d), dtype=np.float64)
        S_C_all = np.zeros((C, d), dtype=np.float64)
        N_inc_mir = np.zeros((P_mirror, C), dtype=np.float64)
        cls_mir_counts = np.zeros(C, dtype=np.float64)

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, p_ch, _ = self._unpack_chunk(raw_item)
            if len(X_ch) == 0:
                continue
            Xs = _apply_blockwise_prenorm(
                X_ch, self.g_mean_, self.g_inv_std_, self.block_slices_, self.pre_norm, dtype=sp_dtype
            )
            M_c_all = sparse.csr_matrix(
                (np.ones(len(Xs), dtype=np.float64), (y_ch, np.arange(len(Xs)))),
                shape=(C, len(Xs)),
            )
            S_C_all += M_c_all @ Xs.astype(np.float64, copy=False)

            if has_mirrors:
                slots = _map_to_mirror_slots(p_ch)
                is_m = slots >= 0
                if np.any(is_m):
                    ms = slots[is_m]
                    ym = y_ch[is_m]
                    Xm = Xs[is_m]
                    n_m = len(Xm)
                    u_s, inv_s = np.unique(ms, return_inverse=True)
                    M_p_loc = sparse.csr_matrix(
                        (np.ones(n_m, dtype=sp_dtype), (inv_s, np.arange(n_m))),
                        shape=(len(u_s), n_m),
                    )
                    S_P_mir[u_s] += M_p_loc @ Xm

                    M_c_loc = sparse.csr_matrix(
                        (np.ones(n_m, dtype=np.float64), (ym, np.arange(n_m))),
                        shape=(C, n_m),
                    )
                    S_C_mir += M_c_loc @ Xm.astype(np.float64, copy=False)
                    cls_mir_counts += np.bincount(ym, minlength=C).astype(np.float64)
                    N_inc_mir[u_s] += (M_p_loc.astype(np.float64) @ M_c_loc.T).toarray()

        mu_hat = np.zeros((C, d), dtype=np.float64)
        active = cls_counts > 0
        act_idx = np.where(active)[0]
        rank_fwl = max(len(act_idx) - 1, 0)

        if has_mirrors and len(act_idx) >= 2 and np.sum(cls_mir_counts) > 0:
            if self.mundlak_tau is None or np.isinf(self.mundlak_tau):
                inv_kp = 1.0 / np.maximum(mirror_cnts, 2.0)
                wN = N_inc_mir * inv_kp[:, None]
                A_fwl = np.diag(cls_mir_counts) - (N_inc_mir.T @ wN)
                B_fwl = S_C_mir - (wN.T @ S_P_mir.astype(np.float64, copy=False))
            else:
                # Exact Empirical-Bayes Mundlak / Henderson Mixed-Model FWL Absorption:
                #   theta_p = tau / (1 + k_p * tau)
                # For singletons (k_p = 1), weight is (1 - theta_1) = 1 / (1 + tau);
                # for dense mirrors (k_p = 18), theta_18 -> 1 / k_p (exact fixed-effect absorption!).
                tau_m = float(self.mundlak_tau)
                theta_1 = tau_m / (1.0 + tau_m)
                w_single = 1.0 - theta_1
                cls_single_cnt = np.maximum(cls_counts.astype(np.float64) - cls_mir_counts, 0.0)
                S_C_single = S_C_all - S_C_mir

                theta_mir = tau_m / (1.0 + mirror_cnts * tau_m)
                wN = N_inc_mir * theta_mir[:, None]
                A_fwl = np.diag(cls_mir_counts + w_single * cls_single_cnt) - (N_inc_mir.T @ wN)
                B_fwl = (S_C_mir + w_single * S_C_single) - (wN.T @ S_P_mir.astype(np.float64, copy=False))
            A_fwl = 0.5 * (A_fwl + A_fwl.T)

            A_sub = A_fwl[np.ix_(act_idx, act_idx)]
            B_sub = B_fwl[act_idx]
            ev_a, V_a = np.linalg.eigh(A_sub)
            max_ev = max(float(np.max(ev_a)), 1e-12)
            pos_m = ev_a > 1e-9 * max_ev
            rank_fwl = int(np.sum(pos_m))
            if rank_fwl == len(act_idx) - 1:
                A_pinv = (V_a[:, pos_m] * (1.0 / ev_a[pos_m])[None, :]) @ V_a[:, pos_m].T
                mu_sub = A_pinv @ B_sub
            else:
                A_reg = A_sub + 1e-3 * np.diag(np.maximum(cls_counts[act_idx].astype(np.float64), 1.0))
                B_reg = B_sub + 1e-3 * S_C_all[act_idx]
                ev_r, V_r = np.linalg.eigh(0.5 * (A_reg + A_reg.T))
                keep_r = ev_r > 1e-10 * max(float(np.max(ev_r)), 1e-12)
                mu_sub = ((V_r[:, keep_r] * (1.0 / ev_r[keep_r])[None, :]) @ V_r[:, keep_r].T) @ B_reg
                rank_fwl = max(rank_fwl, 1)
            mu_sub -= mu_sub.mean(axis=0, keepdims=True)
            mu_hat[act_idx] = mu_sub

            mu_sp = mu_hat.astype(sp_dtype, copy=False)
            for c0 in range(0, len(S_P_mir), 4096):
                c1 = min(len(S_P_mir), c0 + 4096)
                S_P_mir[c0:c1] -= N_inc_mir[c0:c1].astype(sp_dtype, copy=False) @ mu_sp
                S_P_mir[c0:c1] /= mirror_cnts[c0:c1, None].astype(sp_dtype, copy=False)
            del N_inc_mir
            u_mir_dtype = np.float16 if use_fp32_sp else np.float64
            u_hat_mirror = S_P_mir.astype(u_mir_dtype, copy=False)
            del S_P_mir
        else:
            if len(act_idx) > 0:
                mu_hat[act_idx] = S_C_all[act_idx] / np.maximum(cls_counts[act_idx, None].astype(np.float64), 1.0)
                mu_hat[act_idx] -= mu_hat[act_idx].mean(axis=0, keepdims=True)
            u_hat_mirror = np.zeros((0, d), dtype=np.float32)

        rng = np.random.default_rng(self.random_state)
        if d > self.working_dim:
            return self._fit_highdim_cholesky_chernoff_streaming(
                chunk_iter_fn=chunk_iter_fn,
                mu_hat=mu_hat,
                u_hat_mirror=u_hat_mirror,
                mirror_cnts=mirror_cnts,
                map_to_mirror_slots=_map_to_mirror_slots,
                cls_counts=cls_counts,
                active=active,
                rank_fwl=rank_fwl,
                n_all=n_all,
                P_mirror=P_mirror,
                has_mirrors=has_mirrors,
                has_var_len=has_var_len,
                rng=rng,
            )

        # ── Direct Full-Matrix DGJ + Loog-Duin Chernoff Path (`d <= working_dim`) ──
        D_work = d
        mu_work = mu_hat.copy()
        u_work = u_hat_mirror.astype(np.float64) if has_mirrors else np.zeros((0, D_work), dtype=np.float64)
        del u_hat_mirror

        SS_E = np.zeros((D_work, D_work), dtype=np.float64)
        SS_E_cls = [np.zeros((D_work, D_work), dtype=np.float64) for _ in range(C)]
        SS_E_het_cls = [np.zeros((D_work, D_work), dtype=np.float64) for _ in range(C)]
        SS_fallback = np.zeros((D_work, D_work), dtype=np.float64)
        SS_fallback_cls = [np.zeros((D_work, D_work), dtype=np.float64) for _ in range(C)]
        cls_mirror_dof = np.zeros(C, dtype=np.float64)
        cls_het_inv_kp = np.zeros(C, dtype=np.float64)
        cls_het_w = np.zeros(C, dtype=np.float64)
        n_mirror_rows = 0
        inv_kp_mir = (1.0 / np.maximum(mirror_cnts, 2.0)) if has_mirrors else np.zeros(0, dtype=np.float64)

        len_wls_xx = 0.0
        len_wls_xy = 0.0
        len_cls_n = np.zeros(C, dtype=np.float64)
        len_cls_x = np.zeros(C, dtype=np.float64)
        len_cls_y = np.zeros(C, dtype=np.float64)
        len_pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, p_ch, tl_ch = self._unpack_chunk(raw_item)
            if len(X_ch) == 0:
                continue
            Zw = _apply_blockwise_prenorm(
                X_ch, self.g_mean_, self.g_inv_std_, self.block_slices_, self.pre_norm, dtype=sp_dtype
            ).astype(np.float64, copy=False)

            if has_mirrors:
                slots = _map_to_mirror_slots(p_ch)
                is_m = slots >= 0
                if np.any(is_m):
                    ms = slots[is_m]
                    ym = y_ch[is_m]
                    Rm = Zw[is_m] - mu_work[ym] - u_work[ms]
                    SS_E += Rm.T @ Rm
                    ik_vec = inv_kp_mir[ms]
                    dof_vec = 1.0 - ik_vec
                    np.add.at(cls_mirror_dof, ym, dof_vec)
                    n_mirror_rows += len(Rm)
                    kp3_m = ik_vec < 0.499
                    for c in np.unique(ym):
                        cm = ym == c
                        Rc = Rm[cm]
                        SS_E_cls[int(c)] += Rc.T @ Rc
                        cm3 = cm & kp3_m
                        if np.any(cm3):
                            Rc3 = Rm[cm3]
                            SS_E_het_cls[int(c)] += Rc3.T @ Rc3
                            cls_het_inv_kp[int(c)] += float(np.sum(ik_vec[cm3]))
                            cls_het_w[int(c)] += float(np.sum(1.0 - 2.0 * ik_vec[cm3]))

                    if tl_ch is not None and has_var_len:
                        le_m = np.maximum(tl_ch[is_m], self.min_tok_len)
                        inv_l = 1.0 / le_m
                        q_raw = np.mean(Rm * Rm, axis=1) / np.maximum(dof_vec, 0.25)
                        len_pairs.append((ym.copy(), inv_l, q_raw))
                        for c in np.unique(ym):
                            cm = ym == c
                            ic = int(c)
                            len_cls_n[ic] += float(np.sum(cm))
                            len_cls_x[ic] += float(np.sum(inv_l[cm]))
                            len_cls_y[ic] += float(np.sum(q_raw[cm]))

            if not has_mirrors or n_mirror_rows == 0:
                Rs = Zw - mu_work[y_ch]
                SS_fallback += Rs.T @ Rs
                for c in np.unique(y_ch):
                    cm = y_ch == c
                    Rc = Rs[cm]
                    SS_fallback_cls[int(c)] += Rc.T @ Rc

        if has_mirrors and n_mirror_rows > P_mirror + rank_fwl:
            df_E = int(n_mirror_rows - P_mirror - rank_fwl)
            Sigma_E = 0.5 * (SS_E + SS_E.T) / float(df_E)
            use_mirror_cov = True
        else:
            df_E = max(int(n_all - np.sum(active)), 1)
            Sigma_E = 0.5 * (SS_fallback + SS_fallback.T) / float(df_E)
            use_mirror_cov = False

        if P_mirror >= 2:
            df_P = P_mirror - 1
            u_bar_w = np.average(u_work, axis=0, weights=mirror_cnts)
            Uw_w = (u_work - u_bar_w[None, :]) * np.sqrt(mirror_cnts[:, None])
            M_P = (Uw_w.T @ Uw_w) / float(df_P)
            M_P = 0.5 * (M_P + M_P.T)
            N_mir_f = float(np.sum(mirror_cnts))
            k_eff = max(float((N_mir_f - float(np.sum(mirror_cnts * mirror_cnts)) / max(N_mir_f, 1.0)) / float(df_P)), 1.0)
            del Uw_w
        else:
            df_P = 1
            M_P = np.zeros((D_work, D_work), dtype=np.float64)
            k_eff = 1.0
        del u_work

        if self.oblique_prompt_rank > 0 and P_mirror >= 2:
            Sigma_P_est = (M_P - Sigma_E) / k_eff
            ev_sp, V_sp = np.linalg.eigh(0.5 * (Sigma_P_est + Sigma_P_est.T))
            pos_sp = ev_sp > 1e-8
            if np.any(pos_sp):
                top_k = min(self.oblique_prompt_rank, int(np.sum(pos_sp)))
                S_top = V_sp[:, ::-1][:, :top_k]
                eraser = VoiceGuardedObliqueProjector(max_cos_angle=0.90).fit(mu_work.T, S_top)
                self.oblique_eraser_ = eraser
                mu_work = eraser.transform(mu_work)
                E_op = eraser.apply_left(np.eye(D_work, dtype=np.float64))
                Sigma_E = 0.5 * (E_op @ Sigma_E @ E_op.T + (E_op @ Sigma_E @ E_op.T).T)
                M_P = 0.5 * (E_op @ M_P @ E_op.T + (E_op @ M_P @ E_op.T).T)
                for c in range(C):
                    if use_mirror_cov:
                        SS_E_cls[c] = E_op @ SS_E_cls[c] @ E_op.T
                        SS_E_het_cls[c] = E_op @ SS_E_het_cls[c] @ E_op.T
                    else:
                        SS_fallback_cls[c] = E_op @ SS_fallback_cls[c] @ E_op.T
            else:
                E_op = None
        else:
            E_op = None

        sd_e = np.sqrt(np.maximum(np.diag(Sigma_E), 1e-12))
        inv_sd_e = 1.0 / sd_e
        R_e = (Sigma_E * inv_sd_e[:, None]) * inv_sd_e[None, :]
        R_e = 0.5 * (R_e + R_e.T)
        ev_e, V_e = np.linalg.eigh(R_e)
        gamma_E = float(D_work / max(df_E, 1))
        ev_e_shrunk, info_e = dgj_spiked_shrinkage_eigenvalues(
            np.maximum(ev_e, 1e-9),
            gamma=gamma_E,
            loss=self.dgj_loss,
            two_sided=True,
            estimate_bulk_scale=True,
        )
        Sigma_E_star = ((V_e * ev_e_shrunk[None, :]) @ V_e.T) * (sd_e[:, None] * sd_e[None, :])
        Sigma_E_star = 0.5 * (Sigma_E_star + Sigma_E_star.T)
        W_eps = ((V_e * (1.0 / np.sqrt(ev_e_shrunk))[None, :]) @ V_e.T) * inv_sd_e[None, :]

        gamma_P = float(D_work / max(df_P, 1))
        n_prompt_spikes = 0
        if P_mirror >= 2 and self.lambda_prompt > 0.0:
            S_P_tilde = W_eps @ M_P @ W_eps.T
            S_P_tilde = 0.5 * (S_P_tilde + S_P_tilde.T)
            nu_p, U_p = np.linalg.eigh(S_P_tilde)
            nu_shrunk, _ = dgj_spiked_shrinkage_eigenvalues(
                np.maximum(nu_p, 1e-9),
                gamma=gamma_P + 0.25 * gamma_E,
                loss=self.dgj_loss,
                two_sided=False,
                estimate_bulk_scale=False,
                known_bulk_scale=1.0,
            )
            psi_p = np.maximum((nu_shrunk - 1.0) / k_eff, 0.0)
            n_prompt_spikes = int(np.sum(psi_p > 1e-6))
            inv_sqrt_pred = 1.0 / np.sqrt(1.0 + self.lambda_prompt * psi_p)
            W_pred = ((U_p * inv_sqrt_pred[None, :]) @ U_p.T) @ W_eps
        else:
            W_pred = W_eps.copy()

        r_eff = min(self.r_canonical, D_work)
        self.r_ = r_eff

        M_whitened = mu_work @ W_pred.T
        w_cls = np.where(active, 1.0, 0.0).astype(np.float64)
        w_cls /= max(float(np.sum(w_cls)), 1.0)
        m_bar_w = np.sum(M_whitened * w_cls[:, None], axis=0, keepdims=True)
        M_cent = (M_whitened - m_bar_w) * np.sqrt(w_cls[:, None])

        U_f_all, sv_f, _ = np.linalg.svd(M_cent.T, full_matrices=False)
        ev_fisher_all = sv_f * sv_f
        max_f_ev = max(float(ev_fisher_all[0]) if len(ev_fisher_all) > 0 else 0.0, 1e-12)
        tol_f = (1e-7 if r_eff > max(int(np.sum(active)) - 1, 1) else 1e-3) * max_f_ev
        n_sig_f = int(np.sum(ev_fisher_all > tol_f))
        r_fisher = min(n_sig_f, max(int(np.sum(active)) - 1, 0), r_eff)
        U_fisher = U_f_all[:, :r_fisher]
        ev_fisher = ev_fisher_all[:r_fisher]

        per_cls_Sigma_E: List[np.ndarray] = []
        per_cls_df: np.ndarray = np.zeros(C, dtype=np.float64)
        for c in range(C):
            if use_mirror_cov and cls_het_w[c] >= 4.0:
                SS_h = 0.5 * (SS_E_het_cls[c] + SS_E_het_cls[c].T)
                Sig_Ec = (SS_h - cls_het_inv_kp[c] * Sigma_E) / cls_het_w[c]
                dfc = float(cls_het_w[c])
            elif use_mirror_cov and cls_mirror_dof[c] >= 4.0:
                dfc = max(float(cls_mirror_dof[c] - 1.0), 1.0)
                Sig_Ec = 0.5 * (SS_E_cls[c] + SS_E_cls[c].T) / dfc
            elif cls_counts[c] >= 3:
                dfc = max(float(cls_counts[c] - 1), 1.0)
                Sig_Ec = 0.5 * (SS_fallback_cls[c] + SS_fallback_cls[c].T) / dfc
            else:
                dfc = 1.0
                Sig_Ec = Sigma_E.copy()
            per_cls_Sigma_E.append(0.5 * (Sig_Ec + Sig_Ec.T))
            per_cls_df[c] = dfc

        r_chernoff = r_eff - r_fisher
        if r_chernoff > 0:
            Omega_list: List[np.ndarray] = []
            log_Omega_list: List[np.ndarray] = []
            Omega_soft_list: List[np.ndarray] = []
            log_Omega_soft_list: List[np.ndarray] = []
            for c in range(C):
                Delta_w_c = W_pred @ (per_cls_Sigma_E[c] - Sigma_E) @ W_pred.T
                Om_raw = np.eye(D_work, dtype=np.float64) + Delta_w_c
                ev_oc, V_oc = np.linalg.eigh(0.5 * (Om_raw + Om_raw.T))
                ev_oc_pos = np.maximum(ev_oc, 0.04)
                gamma_oc = float(D_work / max(per_cls_df[c], 1.0))
                eta_oc, _ = dgj_spiked_shrinkage_eigenvalues(
                    ev_oc_pos,
                    gamma=gamma_oc,
                    loss=self.dgj_loss,
                    two_sided=True,
                    estimate_bulk_scale=False,
                    known_bulk_scale=1.0,
                    min_eig=0.05,
                )
                eta_oc = np.clip(eta_oc, 0.05, 16.0)
                Om_reg = (V_oc * eta_oc[None, :]) @ V_oc.T
                log_Om = (V_oc * np.log(eta_oc)[None, :]) @ V_oc.T
                Omega_list.append(0.5 * (Om_reg + Om_reg.T))
                log_Omega_list.append(0.5 * (log_Om + log_Om.T))

                alpha_soft = float(np.clip(D_work / (D_work + 2.0 * per_cls_df[c]), 0.15, 0.85))
                eta_soft = np.clip(1.0 + (1.0 - alpha_soft) * (ev_oc_pos - 1.0), 0.15, 12.0)
                Om_s = (V_oc * eta_soft[None, :]) @ V_oc.T
                log_Om_s = (V_oc * np.log(eta_soft)[None, :]) @ V_oc.T
                Omega_soft_list.append(0.5 * (Om_s + Om_s.T))
                log_Omega_soft_list.append(0.5 * (log_Om_s + log_Om_s.T))

            Om_bar = sum(w_cls[c] * Omega_list[c] for c in range(C))
            mean_log_Om = sum(w_cls[c] * log_Omega_list[c] for c in range(C))
            Om_soft_bar = sum(w_cls[c] * Omega_soft_list[c] for c in range(C))
            mean_log_Om_soft = sum(w_cls[c] * log_Omega_soft_list[c] for c in range(C))
            _, log_Om_bar, inv_sqrt_bar = _spd_log_and_inv_sqrt(Om_bar, min_eig=0.12, max_eig=12.0)
            J_global = 4.0 * (inv_sqrt_bar @ (log_Om_bar - mean_log_Om) @ inv_sqrt_bar)
            _, log_soft_bar, inv_sqrt_soft = _spd_log_and_inv_sqrt(Om_soft_bar, min_eig=0.12, max_eig=12.0)
            J_soft = 4.0 * (inv_sqrt_soft @ (log_soft_bar - mean_log_Om_soft) @ inv_sqrt_soft)

            sib_pairs: List[Tuple[int, int]] = []
            for lb in np.unique(self.labs_):
                members = np.where((self.labs_ == lb) & active)[0]
                if len(members) >= 2:
                    for i_m in range(len(members)):
                        for j_m in range(i_m + 1, len(members)):
                            sib_pairs.append((int(members[i_m]), int(members[j_m])))

            if sib_pairs:
                J_sib = np.zeros((D_work, D_work), dtype=np.float64)
                for a, b in sib_pairs:
                    Om_ab = 0.5 * (Omega_list[a] + Omega_list[b])
                    _, log_ab, inv_sqrt_ab = _spd_log_and_inv_sqrt(Om_ab, min_eig=0.12, max_eig=12.0)
                    delta_log = log_ab - 0.5 * (log_Omega_list[a] + log_Omega_list[b])
                    J_sib += 4.0 * (inv_sqrt_ab @ delta_log @ inv_sqrt_ab)
                J_sib /= float(len(sib_pairs))
                S_chern_var = 0.5 * (J_global + J_sib) + 0.02 * J_soft
            else:
                S_chern_var = J_global + 0.02 * J_soft

            if r_fisher > 0:
                S_perp = S_chern_var - U_fisher @ (U_fisher.T @ S_chern_var)
                S_perp = S_perp - (S_perp @ U_fisher) @ U_fisher.T
            else:
                S_perp = S_chern_var
            S_perp = 0.5 * (S_perp + S_perp.T)
            ev_c_all, V_c_all = np.linalg.eigh(S_perp)
            order_c = np.argsort(ev_c_all)[::-1]
            ev_c_top = np.maximum(ev_c_all[order_c[:r_chernoff]], 0.0)
            U_chern = V_c_all[:, order_c[:r_chernoff]]
            if r_fisher > 0:
                U_chern = U_chern - U_fisher @ (U_fisher.T @ U_chern)
                U_chern, _ = np.linalg.qr(U_chern, mode="reduced")
                if U_chern.shape[1] < r_chernoff:
                    U_full_q, _ = np.linalg.qr(np.hstack([U_fisher, V_c_all[:, order_c]]), mode="reduced")
                    U_chern = U_full_q[:, r_fisher : r_fisher + r_chernoff]
            U_r = np.hstack([U_fisher, U_chern])
            self.axis_eigenvalues_ = np.concatenate([ev_fisher, ev_c_top])
            self.axis_types_ = (["fisher_mean"] * r_fisher) + (["chernoff_variance"] * r_chernoff)
        else:
            U_r = U_fisher
            self.axis_eigenvalues_ = ev_fisher.copy()
            self.axis_types_ = ["fisher_mean"] * r_fisher

        self.r_fisher_ = int(r_fisher)
        self.r_chernoff_ = int(r_chernoff)

        for k in range(r_eff):
            idx_max = int(np.argmax(np.abs(U_r[:, k])))
            if U_r[idx_max, k] < 0.0:
                U_r[:, k] *= -1.0

        W_work = W_pred.T @ U_r
        W_work_full = (E_op.T @ W_work) if E_op is not None else W_work
        self.W_canonical_ = np.ascontiguousarray(W_work_full, dtype=np.float64)
        self.canonical_means_ = np.ascontiguousarray(mu_work @ W_work, dtype=np.float64)

        Sigma_within_r = W_work.T @ Sigma_E_star @ W_work
        Sigma_within_r = 0.5 * (Sigma_within_r + Sigma_within_r.T)
        ev_w, V_w = _spd_eig_clip(Sigma_within_r, min_eig=1e-4)
        Sigma_within_r = (V_w * ev_w[None, :]) @ V_w.T
        self.Sigma_within_r_ = Sigma_within_r
        self._logdet_within_ = float(np.sum(np.log(ev_w)))
        L_within_inv_sqrt = (V_w * (1.0 / np.sqrt(ev_w))[None, :]) @ V_w.T

        Sigma_ref_all = np.zeros((C, r_eff, r_eff), dtype=np.float64)
        min_ratio_vs_within = float("inf")
        for c in range(C):
            if self.qda_shrinkage is not None:
                shrink_c = self.qda_shrinkage
            else:
                shrink_c = float(np.clip((r_eff + 8.0) / (r_eff + 8.0 + 0.35 * per_cls_df[c]), 0.06, 0.75))
            Delta_c_r = W_work.T @ (per_cls_Sigma_E[c] - Sigma_E) @ W_work
            Sig_c = np.eye(r_eff, dtype=np.float64) + (1.0 - shrink_c) * Delta_c_r
            ev_cr, V_cr = _spd_eig_clip(Sig_c, min_eig=0.08, max_eig=15.0)
            Sig_c_reg = 0.5 * (((V_cr * ev_cr[None, :]) @ V_cr.T) + ((V_cr * ev_cr[None, :]) @ V_cr.T).T)
            Sigma_ref_all[c] = Sig_c_reg
            M_gen = L_within_inv_sqrt @ Sig_c_reg @ L_within_inv_sqrt.T
            min_ratio_vs_within = min(min_ratio_vs_within, float(np.min(np.linalg.eigvalsh(0.5 * (M_gen + M_gen.T)))))

        self.Sigma_ref_r_ = Sigma_ref_all

        if self.use_length_scaling:
            if len_pairs and has_var_len:
                valid_lc = len_cls_n > 1.0
                cls_mx = np.where(valid_lc, len_cls_x / np.maximum(len_cls_n, 1.0), 0.0)
                cls_my = np.where(valid_lc, len_cls_y / np.maximum(len_cls_n, 1.0), 0.0)
                for ym_p, inv_l_p, q_p in len_pairs:
                    dx = inv_l_p - cls_mx[ym_p]
                    dy = q_p - cls_my[ym_p]
                    len_wls_xx += float(np.dot(dx, dx))
                    len_wls_xy += float(np.dot(dx, dy))
                slope_beta = max(len_wls_xy / max(len_wls_xx, 1e-12), 0.0)
                mean_q_tot = float(np.sum(len_cls_y) / max(np.sum(len_cls_n), 1.0))
                raw_frac = (slope_beta / max(self.l_ref_, 1.0)) / max(mean_q_tot, 1e-12)
                f_tok_target = float(np.clip(raw_frac, 0.08, 0.55))
            else:
                f_tok_target = float(self.default_tok_noise_frac)
            max_safe_frac = max(0.82 * min_ratio_vs_within, 0.02)
            self.tok_noise_frac_ = float(min(f_tok_target, max_safe_frac))
            self.sigma_tok_sq_ = float(self.tok_noise_frac_ * self.l_ref_)
        else:
            self.tok_noise_frac_ = 0.0
            self.sigma_tok_sq_ = 0.0

        Sigma_voice_all = np.zeros((C, r_eff, r_eff), dtype=np.float64)
        Phi_all = np.zeros((C, r_eff, r_eff), dtype=np.float64)
        d_all = np.zeros((C, r_eff), dtype=np.float64)
        for c in range(C):
            Sig_v = Sigma_ref_all[c] - self.tok_noise_frac_ * Sigma_within_r
            ev_v, V_v = _spd_eig_clip(Sig_v, min_eig=1e-3)
            Sig_v_reg = 0.5 * (((V_v * ev_v[None, :]) @ V_v.T) + ((V_v * ev_v[None, :]) @ V_v.T).T)
            Sigma_voice_all[c] = Sig_v_reg
            M_sim = L_within_inv_sqrt @ Sig_v_reg @ L_within_inv_sqrt.T
            d_c, U_c = np.linalg.eigh(0.5 * (M_sim + M_sim.T))
            d_c = np.maximum(d_c, 1e-4)
            Phi_all[c] = L_within_inv_sqrt.T @ U_c
            d_all[c] = d_c

        self.Sigma_voice_r_ = Sigma_voice_all
        self._Phi_c_ = Phi_all
        self._d_c_ = d_all

        if self.prior_mode == "empirical":
            pri = np.maximum(cls_counts.astype(np.float64), 1.0)
            pri /= pri.sum()
        else:
            pri = np.where(active, 1.0, 1e-12).astype(np.float64)
            pri /= pri.sum()
        self.log_priors_ = np.log(np.maximum(pri, 1e-12))
        self.inv_temperature_ = 1.0
        self.balanced_offsets_ = np.zeros(C, dtype=np.float64)
        self.prior_offset_vec_ = self.log_priors_.copy()

        if self.calibrate_temperature or self.use_balanced_offset:
            self._fit_temperature_and_balanced_offset_streaming(chunk_iter_fn, cls_counts, active)

        self.diagnostics_ = {
            "n_total": int(n_all),
            "n_mirror_rows": int(n_mirror_rows),
            "n_mirror_prompts": int(P_mirror),
            "d_input": int(d),
            "d_working": int(D_work),
            "r_canonical": int(r_eff),
            "r_fisher_mean": int(r_fisher),
            "r_chernoff_variance": int(r_chernoff),
            "df_E": int(df_E),
            "df_P": int(df_P),
            "k_eff": float(k_eff),
            "gamma_E": float(gamma_E),
            "gamma_P": float(gamma_P),
            "n_eps_spikes": int(info_e["n_spikes_upper"]) + int(info_e["n_spikes_lower"]),
            "n_prompt_spikes": int(n_prompt_spikes),
            "l_ref_harmonic": float(self.l_ref_),
            "tok_noise_frac_at_lref": float(self.tok_noise_frac_),
            "sigma_tok_sq": float(self.sigma_tok_sq_),
            "inv_temperature": float(self.inv_temperature_),
            "n_moe_gates": 0,
        }
        return self

    def _fit_highdim_cholesky_chernoff_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[Any, ...]]],
        mu_hat: np.ndarray,
        u_hat_mirror: np.ndarray,
        mirror_cnts: np.ndarray,
        map_to_mirror_slots: Callable[[np.ndarray], np.ndarray],
        cls_counts: np.ndarray,
        active: np.ndarray,
        rank_fwl: int,
        n_all: int,
        P_mirror: int,
        has_mirrors: bool,
        has_var_len: bool,
        rng: np.random.Generator,
    ) -> "InterpretableCanonicalVoiceClassifier":
        """
        Exact Full-Space (`d = 5,120..7,680`) Cholesky-Fisher + Orthogonal Chernoff Streaming Solver:
          - Computes the 17 EXACT full-dimensional (`d = 5,120`) FWL-PLDA Fisher Canonical Axes via
            1-matrix `float32` Cholesky factorization (`0` subspace compression loss, `0` d x d eigh calls!).
          - Extracts top `k_cand = 96` heteroscedastic variance-contrast candidate directions in the
            exact `Sigma_pred`-orthogonal complement of `W_Fisher` via randomized covariance-contrast sketching.
          - Projects once into the `113-D` (`17 Fisher + 96 Chernoff-candidate`) metric-orthonormal space
            to solve the exact Loog-Duin + Two-Sided DGJ Chernoff Variance Axes and `24 x 24` `Sigma_c(L)`.
        """
        C, d = mu_hat.shape
        r_eff = min(self.r_canonical, d)
        self.r_ = r_eff

        S_E32 = np.zeros((d, d), dtype=np.float32)
        m_sketch = 80
        G_probe = rng.standard_normal((d, m_sketch)).astype(np.float32)
        H_cls_sketch = np.zeros((C, d, m_sketch), dtype=np.float64)
        cls_het_w_sk = np.zeros(C, dtype=np.float64)
        cls_het_ik_sk = np.zeros(C, dtype=np.float64)
        n_mirror_rows = 0

        inv_kp_mir = (1.0 / np.maximum(mirror_cnts, 2.0)) if has_mirrors else np.zeros(0, dtype=np.float64)
        mu32 = mu_hat.astype(np.float32)

        len_cls_n = np.zeros(C, dtype=np.float64)
        len_cls_x = np.zeros(C, dtype=np.float64)
        len_cls_y = np.zeros(C, dtype=np.float64)
        len_pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, p_ch, tl_ch = self._unpack_chunk(raw_item)
            if len(X_ch) == 0:
                continue
            Xs = _apply_blockwise_prenorm(
                X_ch, self.g_mean_, self.g_inv_std_, self.block_slices_, self.pre_norm, dtype=np.float32
            )
            if has_mirrors:
                slots = map_to_mirror_slots(p_ch)
                is_m = slots >= 0
                if not np.any(is_m):
                    continue
                ms = slots[is_m]
                yr = y_ch[is_m]
                Rm = Xs[is_m] - mu32[yr] - u_hat_mirror[ms].astype(np.float32)
                ik_vec = inv_kp_mir[ms]
                dof_vec = 1.0 - ik_vec
            else:
                is_m = np.ones(len(y_ch), dtype=bool)
                yr = y_ch
                Rm = Xs - mu32[yr]
                ik_vec = np.zeros(len(yr), dtype=np.float64)
                dof_vec = np.ones(len(yr), dtype=np.float64)
            del Xs

            S_E32 += Rm.T @ Rm
            n_mirror_rows += len(Rm)
            rsq = np.einsum("ij,ij->i", Rm, Rm, dtype=np.float64)

            Sb = Rm @ G_probe
            kp3_m = ik_vec < 0.499
            for c in np.unique(yr):
                cm3 = (yr == c) & kp3_m
                if np.any(cm3):
                    ic = int(c)
                    H_cls_sketch[ic] += (Rm[cm3].T @ Sb[cm3]).astype(np.float64)
                    cls_het_ik_sk[ic] += float(np.sum(ik_vec[cm3]))
                    cls_het_w_sk[ic] += float(np.sum(1.0 - 2.0 * ik_vec[cm3]))

            if tl_ch is not None and has_var_len:
                tl_sub = tl_ch[is_m] if has_mirrors else tl_ch
                inv_l = 1.0 / np.maximum(tl_sub, self.min_tok_len)
                q_raw = (rsq / float(d)) / np.maximum(dof_vec, 0.25)
                len_pairs.append((yr.copy(), inv_l, q_raw))
                for c in np.unique(yr):
                    cm = yr == c
                    ic = int(c)
                    len_cls_n[ic] += float(np.sum(cm))
                    len_cls_x[ic] += float(np.sum(inv_l[cm]))
                    len_cls_y[ic] += float(np.sum(q_raw[cm]))
            del Rm, Sb

        df_E = max(int(n_mirror_rows - P_mirror - rank_fwl), 1) if has_mirrors else max(int(n_all - np.sum(active)), 1)
        S_E32 /= np.float32(df_E)
        S_E_G_pool = (S_E32 @ G_probe).astype(np.float64)

        if P_mirror >= 2 and self.lambda_prompt > 0.0:
            df_P = P_mirror - 1
            N_mir_f = float(np.sum(mirror_cnts))
            k_eff = max(float((N_mir_f - float(np.sum(mirror_cnts * mirror_cnts)) / max(N_mir_f, 1.0)) / float(df_P)), 1.0)
            c_mp = float(self.lambda_prompt) / k_eff
            c_se = max(1.0 - c_mp, 0.05)
            S_E32 *= np.float32(c_se)

            u_sum64 = np.zeros(d, dtype=np.float64)
            for i0 in range(0, P_mirror, 4096):
                i1 = min(i0 + 4096, P_mirror)
                u_sum64 += mirror_cnts[i0:i1].astype(np.float64) @ u_hat_mirror[i0:i1].astype(np.float32)
            u_bar32 = (u_sum64 / max(N_mir_f, 1.0)).astype(np.float32)
            scale_mp = np.float32(np.sqrt(c_mp / float(df_P)))
            for i0 in range(0, P_mirror, 4096):
                i1 = min(i0 + 4096, P_mirror)
                ub = (u_hat_mirror[i0:i1].astype(np.float32) - u_bar32[None, :]) * (
                    np.sqrt(mirror_cnts[i0:i1, None].astype(np.float32)) * scale_mp
                )
                S_E32 += ub.T @ ub
                del ub
        else:
            df_P = max(P_mirror - 1, 1)
            k_eff = 1.0
        del u_hat_mirror

        diag_pred = np.maximum(np.diag(S_E32).astype(np.float64), 1e-10)
        tr_p = float(np.sum(diag_pred))
        tr_p2 = float(np.sum(S_E32.astype(np.float64) ** 2))
        # Effective sample size of the combined unseen-prompt scatter `(1 - c_mp) Sigma_E + c_mp M_P`:
        # using harmonic effective DoF prevents artificial over-damping at N = 220,528!
        if P_mirror >= 2 and self.lambda_prompt > 0.0:
            c_mp_eff = min(float(self.lambda_prompt) / max(k_eff, 1.0), 0.95)
            var_weight = ((1.0 - c_mp_eff) ** 2) / max(float(df_E), 1.0) + (c_mp_eff ** 2) / max(float(df_P), 1.0)
            n_eff_oas = 1.0 / max(var_weight, 1e-12)
        else:
            n_eff_oas = float(df_E)
        den_oas = (n_eff_oas + 1.0 - 2.0 / float(d)) * max(tr_p2 - (tr_p * tr_p) / float(d), 1e-12)
        num_oas = (1.0 - 2.0 / float(d)) * tr_p2 + tr_p * tr_p
        alpha_pred = float(np.clip(num_oas / den_oas, 8e-4, 0.25))

        S_E32 *= np.float32(1.0 - alpha_pred)
        S_E32[np.diag_indices(d)] += np.float32(alpha_pred) * diag_pred.astype(np.float32) + np.float32(1e-6)
        S_E32 = np.float32(0.5) * (S_E32 + S_E32.T)

        w_cls = np.where(active, 1.0, 0.0).astype(np.float64)
        w_cls /= max(float(np.sum(w_cls)), 1.0)
        mu_bar = np.sum(mu_hat * w_cls[:, None], axis=0, keepdims=True)
        M_cent = (mu_hat - mu_bar) * np.sqrt(w_cls[:, None])

        c_fac = cho_factor(S_E32, lower=True, overwrite_a=True, check_finite=False)
        B_fisher = cho_solve(c_fac, M_cent.T.astype(np.float32), check_finite=False).astype(np.float64)
        G_F = 0.5 * (M_cent @ B_fisher + (M_cent @ B_fisher).T)
        ev_f_all, V_f_all = np.linalg.eigh(G_F)
        ord_f = np.argsort(ev_f_all)[::-1]
        ev_f_sorted = ev_f_all[ord_f]
        V_f_sorted = V_f_all[:, ord_f]

        max_f = max(float(ev_f_sorted[0]) if len(ev_f_sorted) > 0 else 0.0, 1e-12)
        n_sig_f = int(np.sum(ev_f_sorted > 1e-7 * max_f))
        r_fisher = min(n_sig_f, max(int(np.sum(active)) - 1, 0), r_eff)
        ev_fisher = ev_f_sorted[:r_fisher]
        W_fisher = (B_fisher @ V_f_sorted[:, :r_fisher]) * (1.0 / np.sqrt(ev_fisher))[None, :]
        S_pred_W_fisher = (M_cent.T @ V_f_sorted[:, :r_fisher]) * (1.0 / np.sqrt(ev_fisher))[None, :]

        r_chernoff = r_eff - r_fisher
        k_cand = min(max(r_chernoff * 12, 64), 96, d - r_fisher) if r_chernoff > 0 else 0
        if k_cand > 0:
            delta_sketches: List[np.ndarray] = []
            for c in range(C):
                if cls_het_w_sk[c] >= 4.0:
                    hc_unb = (H_cls_sketch[c] - cls_het_ik_sk[c] * S_E_G_pool) / cls_het_w_sk[c]
                    delta_sketches.append(hc_unb - S_E_G_pool)
            del H_cls_sketch
            if delta_sketches:
                U_sk, _, _ = np.linalg.svd(np.hstack(delta_sketches), full_matrices=False)
                C_cand = U_sk[:, :k_cand]
            else:
                C_cand = rng.standard_normal((d, k_cand))

            Y_cand = cho_solve(c_fac, C_cand.astype(np.float32), check_finite=False).astype(np.float64)
            del c_fac, S_E32
            overlap_f = W_fisher.T @ C_cand
            Y_perp = Y_cand - W_fisher @ overlap_f
            del Y_cand
            S_pred_Y_perp = C_cand - S_pred_W_fisher @ overlap_f
            G_perp = 0.5 * (Y_perp.T @ S_pred_Y_perp + (Y_perp.T @ S_pred_Y_perp).T)
            del S_pred_Y_perp, C_cand
            ev_p_c, V_p_c = np.linalg.eigh(G_perp)
            keep_p = ev_p_c > 1e-8 * max(float(np.max(ev_p_c)), 1e-12)
            ev_p_keep = ev_p_c[keep_p]
            W_cand = (Y_perp @ V_p_c[:, keep_p]) * (1.0 / np.sqrt(ev_p_keep))[None, :]
            del Y_perp
            W_sub_all = np.ascontiguousarray(np.hstack([W_fisher, W_cand]), dtype=np.float64)
            del W_cand
        else:
            del c_fac, S_E32, H_cls_sketch
            W_sub_all = np.ascontiguousarray(W_fisher, dtype=np.float64)
        del B_fisher, S_pred_W_fisher, G_probe, S_E_G_pool
        import gc as _gc
        _gc.collect()

        D_sub = W_sub_all.shape[1]
        W_sub32 = W_sub_all.astype(np.float32)

        S_C_sub = np.zeros((C, D_sub), dtype=np.float64)
        S_P_sub = np.zeros((max(P_mirror, 1), D_sub), dtype=np.float64) if has_mirrors else np.zeros((0, D_sub), dtype=np.float64)
        N_inc_sub = np.zeros((P_mirror, C), dtype=np.float64) if has_mirrors else np.zeros((0, C), dtype=np.float64)
        U_rows_list: List[np.ndarray] = []
        y_rows_list: List[np.ndarray] = []
        s_rows_list: List[np.ndarray] = []
        tl_rows_list: List[np.ndarray] = []
        has_all_tl = True

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, p_ch, tl_ch = self._unpack_chunk(raw_item)
            if len(X_ch) == 0:
                continue
            Xs = _apply_blockwise_prenorm(
                X_ch, self.g_mean_, self.g_inv_std_, self.block_slices_, self.pre_norm, dtype=np.float32
            )
            U_ch = Xs @ W_sub32
            del Xs
            U_rows_list.append(U_ch)
            y_rows_list.append(y_ch.copy())
            if tl_ch is not None:
                tl_rows_list.append(tl_ch.copy())
            else:
                has_all_tl = False

            slots = map_to_mirror_slots(p_ch) if has_mirrors else np.full(len(y_ch), -1, dtype=np.int64)
            s_rows_list.append(slots)
            if has_mirrors:
                is_m = slots >= 0
                if np.any(is_m):
                    ms = slots[is_m]
                    ym = y_ch[is_m]
                    Um64 = U_ch[is_m].astype(np.float64)
                    u_s, inv_s = np.unique(ms, return_inverse=True)
                    M_p_l = sparse.csr_matrix((np.ones(len(Um64)), (inv_s, np.arange(len(Um64)))), shape=(len(u_s), len(Um64)))
                    M_c_l = sparse.csr_matrix((np.ones(len(Um64)), (ym, np.arange(len(Um64)))), shape=(C, len(Um64)))
                    S_P_sub[u_s] += M_p_l @ Um64
                    S_C_sub += M_c_l @ Um64
                    N_inc_sub[u_s] += (M_p_l @ M_c_l.T).toarray()

        U_all32 = np.vstack(U_rows_list)
        y_all = np.concatenate(y_rows_list)
        slots_all = np.concatenate(s_rows_list)
        tl_all = np.concatenate(tl_rows_list) if (has_all_tl and len(tl_rows_list) == len(U_rows_list)) else None
        del U_rows_list, y_rows_list, s_rows_list, tl_rows_list

        mu_sub = mu_hat @ W_sub_all
        SS_E_sub = np.zeros((D_sub, D_sub), dtype=np.float64)
        SS_het_sub = [np.zeros((D_sub, D_sub), dtype=np.float64) for _ in range(C)]
        SS_cls_sub = [np.zeros((D_sub, D_sub), dtype=np.float64) for _ in range(C)]
        cls_het_w = np.zeros(C, dtype=np.float64)
        cls_het_ik = np.zeros(C, dtype=np.float64)
        cls_mir_dof = np.zeros(C, dtype=np.float64)

        if has_mirrors:
            u_mir_sub = (S_P_sub - N_inc_sub @ mu_sub) / mirror_cnts[:, None]
            is_m_all = slots_all >= 0
            ms_all = slots_all[is_m_all]
            ym_all = y_all[is_m_all]
            Rm_sub = U_all32[is_m_all].astype(np.float64) - mu_sub[ym_all] - u_mir_sub[ms_all]
            SS_E_sub = Rm_sub.T @ Rm_sub
            ik_all = inv_kp_mir[ms_all]
            np.add.at(cls_mir_dof, ym_all, 1.0 - ik_all)
            kp3_all = ik_all < 0.499
            for c in range(C):
                cm = ym_all == c
                if np.any(cm):
                    SS_cls_sub[c] = Rm_sub[cm].T @ Rm_sub[cm]
                cm3 = cm & kp3_all
                if np.any(cm3):
                    SS_het_sub[c] = Rm_sub[cm3].T @ Rm_sub[cm3]
                    cls_het_ik[c] = float(np.sum(ik_all[cm3]))
                    cls_het_w[c] = float(np.sum(1.0 - 2.0 * ik_all[cm3]))
            del Rm_sub, u_mir_sub
        else:
            Rs_sub = U_all32.astype(np.float64) - mu_sub[y_all]
            SS_E_sub = Rs_sub.T @ Rs_sub
            for c in range(C):
                cm = y_all == c
                if np.any(cm):
                    SS_cls_sub[c] = Rs_sub[cm].T @ Rs_sub[cm]
            del Rs_sub

        Sigma_E_sub = 0.5 * (SS_E_sub + SS_E_sub.T) / float(df_E)
        per_cls_SigE_sub: List[np.ndarray] = []
        per_cls_df = np.zeros(C, dtype=np.float64)
        for c in range(C):
            if has_mirrors and cls_het_w[c] >= 4.0:
                sh = 0.5 * (SS_het_sub[c] + SS_het_sub[c].T)
                Sig_c = (sh - cls_het_ik[c] * Sigma_E_sub) / cls_het_w[c]
                dfc = float(cls_het_w[c])
            elif has_mirrors and cls_mir_dof[c] >= 4.0:
                dfc = max(float(cls_mir_dof[c] - 1.0), 1.0)
                Sig_c = 0.5 * (SS_cls_sub[c] + SS_cls_sub[c].T) / dfc
            else:
                dfc = max(float(cls_counts[c] - 1), 1.0)
                Sig_c = 0.5 * (SS_cls_sub[c] + SS_cls_sub[c].T) / dfc
            per_cls_SigE_sub.append(0.5 * (Sig_c + Sig_c.T))
            per_cls_df[c] = dfc

        if r_chernoff > 0 and D_sub > r_fisher:
            Omega_list: List[np.ndarray] = []
            log_Omega_list: List[np.ndarray] = []
            for c in range(C):
                Om_raw = np.eye(D_sub, dtype=np.float64) + (per_cls_SigE_sub[c] - Sigma_E_sub)
                ev_oc, V_oc = np.linalg.eigh(0.5 * (Om_raw + Om_raw.T))
                ev_oc = np.maximum(ev_oc, 0.05)
                eta_oc, _ = dgj_spiked_shrinkage_eigenvalues(
                    ev_oc,
                    gamma=float(D_sub / max(per_cls_df[c], 1.0)),
                    loss=self.dgj_loss,
                    two_sided=True,
                    estimate_bulk_scale=False,
                    known_bulk_scale=1.0,
                    min_eig=0.08,
                )
                eta_oc = np.clip(eta_oc, 0.08, 12.0)
                Omega_list.append(0.5 * (((V_oc * eta_oc[None, :]) @ V_oc.T) + ((V_oc * eta_oc[None, :]) @ V_oc.T).T))
                log_Omega_list.append(0.5 * (((V_oc * np.log(eta_oc)[None, :]) @ V_oc.T) + ((V_oc * np.log(eta_oc)[None, :]) @ V_oc.T).T))

            Om_bar = sum(w_cls[c] * Omega_list[c] for c in range(C))
            mean_log_Om = sum(w_cls[c] * log_Omega_list[c] for c in range(C))
            _, log_Om_bar, inv_sqrt_bar = _spd_log_and_inv_sqrt(Om_bar, min_eig=0.10, max_eig=12.0)
            J_glob = 4.0 * (inv_sqrt_bar @ (log_Om_bar - mean_log_Om) @ inv_sqrt_bar)

            sib_pairs: List[Tuple[int, int]] = []
            for lb in np.unique(self.labs_):
                members = np.where((self.labs_ == lb) & active)[0]
                if len(members) >= 2:
                    for ia in range(len(members)):
                        for ib in range(ia + 1, len(members)):
                            sib_pairs.append((int(members[ia]), int(members[ib])))
            if sib_pairs:
                J_sib = np.zeros((D_sub, D_sub), dtype=np.float64)
                for a, b in sib_pairs:
                    Om_ab = 0.5 * (Omega_list[a] + Omega_list[b])
                    _, log_ab, inv_sq_ab = _spd_log_and_inv_sqrt(Om_ab, min_eig=0.10, max_eig=12.0)
                    J_sib += 4.0 * (inv_sq_ab @ (log_ab - 0.5 * (log_Omega_list[a] + log_Omega_list[b])) @ inv_sq_ab)
                J_tot = 0.5 * (J_glob + J_sib / float(len(sib_pairs)))
            else:
                J_tot = J_glob

            J_cand_blk = 0.5 * (J_tot[r_fisher:, r_fisher:] + J_tot[r_fisher:, r_fisher:].T)
            ev_ch, V_ch = np.linalg.eigh(J_cand_blk)
            ord_ch = np.argsort(ev_ch)[::-1]
            r_ch_act = min(r_chernoff, J_cand_blk.shape[0])
            U_ch_sel = V_ch[:, ord_ch[:r_ch_act]]
            ev_ch_top = np.maximum(ev_ch[ord_ch[:r_ch_act]], 0.0)

            T_sel = np.zeros((D_sub, r_fisher + r_ch_act), dtype=np.float64)
            T_sel[:r_fisher, :r_fisher] = np.eye(r_fisher)
            T_sel[r_fisher:, r_fisher:] = U_ch_sel
            self.axis_eigenvalues_ = np.concatenate([ev_fisher, ev_ch_top])
            self.axis_types_ = (["fisher_mean"] * r_fisher) + (["chernoff_variance"] * r_ch_act)
            self.r_ = r_fisher + r_ch_act
        else:
            T_sel = np.eye(D_sub, r_fisher, dtype=np.float64)
            self.axis_eigenvalues_ = ev_fisher.copy()
            self.axis_types_ = ["fisher_mean"] * r_fisher
            self.r_ = r_fisher

        r_eff = self.r_
        self.r_fisher_ = int(r_fisher)
        self.r_chernoff_ = int(r_eff - r_fisher)

        W_full = W_sub_all @ T_sel
        for k in range(r_eff):
            idx_max = int(np.argmax(np.abs(W_full[:, k])))
            if W_full[idx_max, k] < 0.0:
                W_full[:, k] *= -1.0
                T_sel[:, k] *= -1.0

        self.W_canonical_ = np.ascontiguousarray(W_full, dtype=np.float64)
        self.canonical_means_ = np.ascontiguousarray(mu_sub @ T_sel, dtype=np.float64)
        Z_all = (U_all32 @ T_sel.astype(np.float32)).astype(np.float64)
        del U_all32

        Sigma_within_r = 0.5 * ((T_sel.T @ Sigma_E_sub @ T_sel) + (T_sel.T @ Sigma_E_sub @ T_sel).T)
        ev_w, V_w = _spd_eig_clip(Sigma_within_r, min_eig=1e-4)
        Sigma_within_r = (V_w * ev_w[None, :]) @ V_w.T
        self.Sigma_within_r_ = Sigma_within_r
        self._logdet_within_ = float(np.sum(np.log(ev_w)))
        L_within_inv_sqrt = (V_w * (1.0 / np.sqrt(ev_w))[None, :]) @ V_w.T

        Delta_cls_r = [
            0.5 * ((T_sel.T @ (per_cls_SigE_sub[c] - Sigma_E_sub) @ T_sel) + (T_sel.T @ (per_cls_SigE_sub[c] - Sigma_E_sub) @ T_sel).T)
            for c in range(C)
        ]

        if self.use_length_scaling:
            if len_pairs and has_var_len:
                valid_lc = len_cls_n > 1.0
                cls_mx = np.where(valid_lc, len_cls_x / np.maximum(len_cls_n, 1.0), 0.0)
                cls_my = np.where(valid_lc, len_cls_y / np.maximum(len_cls_n, 1.0), 0.0)
                wls_xx, wls_xy = 0.0, 0.0
                for ym_p, inv_l_p, q_p in len_pairs:
                    dx = inv_l_p - cls_mx[ym_p]
                    dy = q_p - cls_my[ym_p]
                    wls_xx += float(np.dot(dx, dx))
                    wls_xy += float(np.dot(dx, dy))
                slope_beta = max(wls_xy / max(wls_xx, 1e-12), 0.0)
                mean_q_tot = float(np.sum(len_cls_y) / max(np.sum(len_cls_n), 1.0))
                f_tok_raw = (slope_beta / max(self.l_ref_, 1.0)) / max(mean_q_tot, 1e-12)
                f_tok_target = float(np.clip(f_tok_raw, 0.08, 0.50))
            else:
                f_tok_target = float(self.default_tok_noise_frac)
        else:
            f_tok_target = 0.0

        def _install_qda_shrinkage(shrink_val: float) -> None:
            Sig_ref_arr = np.zeros((C, r_eff, r_eff), dtype=np.float64)
            min_ratio = float("inf")
            for c in range(C):
                sc = np.eye(r_eff, dtype=np.float64) + (1.0 - shrink_val) * Delta_cls_r[c]
                ev_c, V_c = _spd_eig_clip(sc, min_eig=0.15, max_eig=10.0)
                s_reg = 0.5 * (((V_c * ev_c[None, :]) @ V_c.T) + ((V_c * ev_c[None, :]) @ V_c.T).T)
                Sig_ref_arr[c] = s_reg
                mg = L_within_inv_sqrt @ s_reg @ L_within_inv_sqrt.T
                min_ratio = min(min_ratio, float(np.min(np.linalg.eigvalsh(0.5 * (mg + mg.T)))))
            self.Sigma_ref_r_ = Sig_ref_arr
            if self.use_length_scaling and f_tok_target > 0.0:
                self.tok_noise_frac_ = float(min(f_tok_target, max(0.75 * min_ratio, 0.02)))
                self.sigma_tok_sq_ = float(self.tok_noise_frac_ * self.l_ref_)
            else:
                self.tok_noise_frac_ = 0.0
                self.sigma_tok_sq_ = 0.0

            Sig_v_arr = np.zeros((C, r_eff, r_eff), dtype=np.float64)
            Phi_arr = np.zeros((C, r_eff, r_eff), dtype=np.float64)
            d_arr = np.zeros((C, r_eff), dtype=np.float64)
            for c in range(C):
                sv = Sig_ref_arr[c] - self.tok_noise_frac_ * Sigma_within_r
                ev_v, V_v = _spd_eig_clip(sv, min_eig=1e-3)
                sv_reg = 0.5 * (((V_v * ev_v[None, :]) @ V_v.T) + ((V_v * ev_v[None, :]) @ V_v.T).T)
                Sig_v_arr[c] = sv_reg
                msim = L_within_inv_sqrt @ sv_reg @ L_within_inv_sqrt.T
                dc, Uc = np.linalg.eigh(0.5 * (msim + msim.T))
                dc = np.maximum(dc, 1e-4)
                Phi_arr[c] = L_within_inv_sqrt.T @ Uc
                d_arr[c] = dc
            self.Sigma_voice_r_ = Sig_v_arr
            self._Phi_c_ = Phi_arr
            self._d_c_ = d_arr

        if self.prior_mode == "empirical":
            pri = np.maximum(cls_counts.astype(np.float64), 1.0)
            pri /= pri.sum()
        else:
            pri = np.where(active, 1.0, 1e-12).astype(np.float64)
            pri /= pri.sum()
        self.log_priors_ = np.log(np.maximum(pri, 1e-12))

        stride_cal = max(len(Z_all) // 80_000, 1)
        Z_cal = Z_all[::stride_cal]
        y_cal = y_all[::stride_cal]
        tl_cal = tl_all[::stride_cal] if tl_all is not None else None
        del Z_all

        n_act = max(int(np.sum(active)), 1)
        c_cnt_cal = np.bincount(y_cal, minlength=C)
        w_row = np.zeros(len(y_cal), dtype=np.float64)
        for c in range(C):
            if active[c] and c_cnt_cal[c] > 0:
                w_row[y_cal == c] = 1.0 / (float(n_act) * float(c_cnt_cal[c]))
        w_row /= max(float(np.sum(w_row)), 1e-12)

        # Friedman (1989) Regularized Discriminant Analysis shrinkage toward I_r for unseen-prompt robustness
        best_shrink = float(self.qda_shrinkage) if self.qda_shrinkage is not None else 0.72
        _install_qda_shrinkage(best_shrink)
        ll_raw = self._raw_unscaled_log_likelihood_from_z(Z_cal, tok_len=tl_cal)

        self.inv_temperature_ = 1.0
        if self.calibrate_temperature:
            row_idx = np.arange(len(y_cal))

            def _nll_obj(beta_val: float) -> float:
                bf = float(beta_val)
                lg = bf * ll_raw + self.log_priors_[None, :]
                lp = lg - logsumexp(lg, axis=1, keepdims=True)
                return -float(np.dot(w_row, lp[row_idx, y_cal])) + 0.015 * ((np.log(bf)) ** 2)

            res_opt = minimize_scalar(_nll_obj, bounds=(0.18, 2.20), method="bounded", options={"xatol": 1e-11})
            self.inv_temperature_ = float(res_opt.x)

        b_vec = np.zeros(C, dtype=np.float64)
        if self.use_balanced_offset and n_act >= 2:
            target_marg = np.where(active, 1.0 / float(n_act), 0.0)
            base_lg = self.inv_temperature_ * ll_raw + self.log_priors_[None, :]
            kappa = 0.72
            for _ in range(96):
                lg = base_lg + b_vec[None, :]
                pr = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
                pred_marg = w_row @ pr
                delta_b = np.zeros(C, dtype=np.float64)
                delta_b[active] = kappa * (
                    np.log(np.maximum(target_marg[active], 1e-12))
                    - np.log(np.maximum(pred_marg[active], 1e-12))
                )
                delta_b[active] -= float(np.mean(delta_b[active]))
                b_vec = b_vec + 0.55 * delta_b
                b_vec[active] -= float(np.mean(b_vec[active]))
                if float(np.max(np.abs(pred_marg[active] - target_marg[active]))) < 1e-12:
                    break
            b_vec = np.clip(b_vec, -2.5, 2.5)
            b_vec[active] -= float(np.mean(b_vec[active]))

        self.balanced_offsets_ = b_vec
        self.prior_offset_vec_ = self.log_priors_ + self.balanced_offsets_

        self.diagnostics_ = {
            "n_total": int(n_all),
            "n_mirror_rows": int(n_mirror_rows),
            "n_mirror_prompts": int(P_mirror),
            "d_input": int(d),
            "d_working": int(d),
            "r_canonical": int(r_eff),
            "r_fisher_mean": int(self.r_fisher_),
            "r_chernoff_variance": int(self.r_chernoff_),
            "df_E": int(df_E),
            "df_P": int(df_P),
            "k_eff": float(k_eff),
            "alpha_pred_oas": float(alpha_pred),
            "qda_shrinkage_selected": float(best_shrink),
            "l_ref_harmonic": float(self.l_ref_),
            "tok_noise_frac_at_lref": float(self.tok_noise_frac_),
            "sigma_tok_sq": float(self.sigma_tok_sq_),
            "inv_temperature": float(self.inv_temperature_),
            "n_moe_gates": 0,
        }
        return self

    def _raw_unscaled_log_likelihood_from_z(
        self,
        Z: np.ndarray,
        tok_len: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.canonical_means_ is not None and self._Phi_c_ is not None and self._d_c_ is not None
        n = len(Z)
        C = self.n_classes_
        out = np.empty((n, C), dtype=np.float64)
        if tok_len is None or not self.use_length_scaling or self.sigma_tok_sq_ <= 0.0:
            noise_add = (self.sigma_tok_sq_ / self.l_ref_) if self.sigma_tok_sq_ > 0.0 else 0.0
            for c in range(C):
                denom = self._d_c_[c] + noise_add
                proj = (Z - self.canonical_means_[c]) @ self._Phi_c_[c]
                quad = np.sum((proj * proj) / denom[None, :], axis=1)
                ld = self._logdet_within_ + float(np.sum(np.log(denom)))
                out[:, c] = -0.5 * (quad + ld)
        else:
            le = np.maximum(np.asarray(tok_len, dtype=np.float64).ravel(), self.min_tok_len)
            noise_vec = self.sigma_tok_sq_ / le
            for c in range(C):
                denom = self._d_c_[c][None, :] + noise_vec[:, None]
                proj = (Z - self.canonical_means_[c]) @ self._Phi_c_[c]
                quad = np.sum((proj * proj) / denom, axis=1)
                ld = self._logdet_within_ + np.sum(np.log(denom), axis=1)
                out[:, c] = -0.5 * (quad + ld)
        return out

    def _fit_temperature_and_balanced_offset_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[Any, ...]]],
        cls_counts: np.ndarray,
        active: np.ndarray,
    ) -> None:
        z_chunks: List[np.ndarray] = []
        y_chunks: List[np.ndarray] = []
        l_chunks: List[np.ndarray] = []
        has_all_l = True

        n_tot = int(np.sum(cls_counts))
        stride = max(n_tot // 90_000, 1)
        global_cursor = 0

        for raw_item in chunk_iter_fn():
            X_ch, y_ch, _, tl_ch = self._unpack_chunk(raw_item)
            n_ch = len(X_ch)
            if n_ch == 0:
                continue
            if stride > 1:
                offset = (-global_cursor) % stride
                sel = np.arange(offset, n_ch, stride, dtype=np.int64)
                global_cursor += n_ch
                if len(sel) == 0:
                    continue
                z_chunks.append(self.transform_canonical(X_ch[sel]))
                y_chunks.append(y_ch[sel])
                if tl_ch is not None:
                    l_chunks.append(tl_ch[sel])
                else:
                    has_all_l = False
            else:
                global_cursor += n_ch
                z_chunks.append(self.transform_canonical(X_ch))
                y_chunks.append(y_ch)
                if tl_ch is not None:
                    l_chunks.append(tl_ch)
                else:
                    has_all_l = False

        if not z_chunks:
            return
        Z_cal = np.vstack(z_chunks).astype(np.float64, copy=False)
        y_cal = np.concatenate(y_chunks)
        tl_cal = np.concatenate(l_chunks) if (has_all_l and len(l_chunks) == len(z_chunks)) else None
        del z_chunks, y_chunks, l_chunks

        ll_raw = self._raw_unscaled_log_likelihood_from_z(Z_cal, tok_len=tl_cal)
        del Z_cal

        C = self.n_classes_
        n_act = max(int(np.sum(active)), 1)
        c_cnt_cal = np.bincount(y_cal, minlength=C)
        w_row = np.zeros(len(y_cal), dtype=np.float64)
        for c in range(C):
            if active[c] and c_cnt_cal[c] > 0:
                w_row[y_cal == c] = 1.0 / (float(n_act) * float(c_cnt_cal[c]))
        w_sum = float(np.sum(w_row))
        if w_sum <= 0.0:
            return
        w_row /= w_sum

        assert self.log_priors_ is not None
        if self.calibrate_temperature:
            row_idx = np.arange(len(y_cal))

            def _nll_obj(beta_val: float) -> float:
                b_f = float(beta_val)
                lg = b_f * ll_raw + self.log_priors_[None, :]
                log_p = lg - logsumexp(lg, axis=1, keepdims=True)
                return -float(np.dot(w_row, log_p[row_idx, y_cal])) + 0.015 * ((np.log(b_f)) ** 2)

            res_opt = minimize_scalar(_nll_obj, bounds=(0.18, 2.20), method="bounded", options={"xatol": 1e-11})
            self.inv_temperature_ = float(res_opt.x)

        b_vec = np.zeros(C, dtype=np.float64)
        if self.use_balanced_offset and n_act >= 2:
            target_marg = np.where(active, 1.0 / float(n_act), 0.0)
            base_lg = self.inv_temperature_ * ll_raw + self.log_priors_[None, :]
            kappa = 0.72
            for _ in range(96):
                lg = base_lg + b_vec[None, :]
                pr = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
                pred_marg = w_row @ pr
                delta_b = np.zeros(C, dtype=np.float64)
                delta_b[active] = kappa * (
                    np.log(np.maximum(target_marg[active], 1e-12))
                    - np.log(np.maximum(pred_marg[active], 1e-12))
                )
                delta_b[active] -= float(np.mean(delta_b[active]))
                b_vec = b_vec + 0.55 * delta_b
                b_vec[active] -= float(np.mean(b_vec[active]))
                if float(np.max(np.abs(pred_marg[active] - target_marg[active]))) < 1e-12:
                    break
            b_vec = np.clip(b_vec, -2.5, 2.5)
            b_vec[active] -= float(np.mean(b_vec[active]))

        self.balanced_offsets_ = b_vec
        self.prior_offset_vec_ = self.log_priors_ + self.balanced_offsets_

    # -----------------------------------------------------------------------
    # Canonical Coordinates, Exact Covariance, Inference, & Attribution
    # -----------------------------------------------------------------------

    def transform_canonical(self, X: np.ndarray) -> np.ndarray:
        assert self.W_canonical_ is not None and self.g_mean_ is not None and self.g_inv_std_ is not None
        X_arr = np.asarray(X)
        single_1d = X_arr.ndim == 1
        if single_1d:
            X_arr = X_arr[None, :]
        n = len(X_arr)
        out = np.empty((n, self.r_), dtype=np.float64)
        for i0 in range(0, n, self.chunk_size):
            i1 = min(i0 + self.chunk_size, n)
            Xs = _apply_blockwise_prenorm(
                X_arr[i0:i1], self.g_mean_, self.g_inv_std_, self.block_slices_, self.pre_norm, dtype=np.float64
            )
            out[i0:i1] = Xs @ self.W_canonical_
        return out[0] if single_1d else out

    def class_covariance(self, class_idx: int, tok_len: Optional[Union[float, np.ndarray]] = None) -> np.ndarray:
        assert self.Sigma_voice_r_ is not None and self.Sigma_within_r_ is not None
        c = int(class_idx)
        Sv = self.Sigma_voice_r_[c]
        Sw = self.Sigma_within_r_
        if tok_len is None or not self.use_length_scaling or self.sigma_tok_sq_ <= 0.0:
            scale = (self.sigma_tok_sq_ / self.l_ref_) if self.sigma_tok_sq_ > 0.0 else 0.0
            return Sv + scale * Sw
        tl_arr = np.asarray(tok_len, dtype=np.float64)
        if tl_arr.ndim == 0:
            le = max(float(tl_arr), self.min_tok_len)
            return Sv + (self.sigma_tok_sq_ / le) * Sw
        le_vec = np.maximum(tl_arr.ravel(), self.min_tok_len)
        scales = self.sigma_tok_sq_ / le_vec
        return Sv[None, :, :] + scales[:, None, None] * Sw[None, :, :]

    def decision_function(self, X: np.ndarray, tok_len: Optional[Sequence[float]] = None) -> np.ndarray:
        assert self.prior_offset_vec_ is not None
        Z = self.transform_canonical(X)
        single_1d = Z.ndim == 1
        if single_1d:
            Z = Z[None, :]
        tl_arr = None if tok_len is None else np.asarray(tok_len, dtype=np.float64)
        ll = self._raw_unscaled_log_likelihood_from_z(Z, tok_len=tl_arr)
        scores = self.inv_temperature_ * ll + self.prior_offset_vec_[None, :]
        return scores[0] if single_1d else scores

    def predict_log_proba(self, X: np.ndarray, tok_len: Optional[Sequence[float]] = None) -> np.ndarray:
        scores = self.decision_function(X, tok_len=tok_len)
        if scores.ndim == 1:
            return scores - float(logsumexp(scores))
        return scores - logsumexp(scores, axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray, tok_len: Optional[Sequence[float]] = None) -> np.ndarray:
        return np.exp(self.predict_log_proba(X, tok_len=tok_len))

    def predict(self, X: np.ndarray, tok_len: Optional[Sequence[float]] = None) -> np.ndarray:
        scores = self.decision_function(X, tok_len=tok_len)
        return np.argmax(scores, axis=-1).astype(np.int64)

    def explain_prediction(
        self,
        X: np.ndarray,
        tok_len: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        assert (
            self.canonical_means_ is not None
            and self._Phi_c_ is not None
            and self._d_c_ is not None
            and self.prior_offset_vec_ is not None
        )
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        Z = self.transform_canonical(X_arr)
        n, r = Z.shape
        C = self.n_classes_
        beta = float(self.inv_temperature_)

        centroid_term = np.empty((n, C), dtype=np.float64)
        anisotropic_shape_term = np.empty((n, C), dtype=np.float64)
        volume_penalty_term = np.empty((n, C), dtype=np.float64)
        prior_offset_term = np.broadcast_to(self.prior_offset_vec_[None, :], (n, C)).copy()
        per_axis_contributions = np.empty((n, C, r), dtype=np.float64)

        has_var_tl = (
            tok_len is not None
            and self.use_length_scaling
            and self.sigma_tok_sq_ > 0.0
        )
        if has_var_tl:
            le_vec = np.maximum(np.asarray(tok_len, dtype=np.float64).ravel(), self.min_tok_len)
            if len(le_vec) != n:
                raise ValueError(f"tok_len length {len(le_vec)} != len(X)={n}")
            uniq_le = np.unique(le_vec)
        else:
            le_vec = None
            uniq_le = np.zeros(0, dtype=np.float64)

        if not has_var_tl or len(uniq_le) == 1:
            tl_scalar = float(uniq_le[0]) if len(uniq_le) == 1 else None
            for c in range(C):
                Sig_c = self.class_covariance(c, tok_len=tl_scalar)
                ev_s, V_s = np.linalg.eigh(0.5 * (Sig_c + Sig_c.T))
                ev_s = np.maximum(ev_s, 1e-12)
                K_c = (V_s * (1.0 / ev_s)[None, :]) @ V_s.T
                log_diag_c = np.einsum("ij,j,ij->i", V_s, np.log(ev_s), V_s)
                logdet_c = float(np.sum(np.log(ev_s)))

                delta = Z - self.canonical_means_[c][None, :]
                axis_cent = -0.5 * beta * (delta * delta)
                K_minus_I_delta = delta @ (K_c - np.eye(r, dtype=np.float64)).T
                axis_shape = -0.5 * beta * (delta * K_minus_I_delta)
                axis_vol = -0.5 * beta * log_diag_c[None, :]

                centroid_term[:, c] = np.sum(axis_cent, axis=1)
                anisotropic_shape_term[:, c] = np.sum(axis_shape, axis=1)
                volume_penalty_term[:, c] = -0.5 * beta * logdet_c
                per_axis_contributions[:, c, :] = axis_cent + axis_shape + axis_vol
        else:
            assert le_vec is not None
            noise_vec = self.sigma_tok_sq_ / le_vec
            for c in range(C):
                Phi_c = self._Phi_c_[c]
                d_c = self._d_c_[c]
                delta = Z - self.canonical_means_[c][None, :]
                axis_cent = -0.5 * beta * (delta * delta)

                proj = delta @ Phi_c
                denom = d_c[None, :] + noise_vec[:, None]
                K_delta = (proj / denom) @ Phi_c.T
                K_minus_I_delta = K_delta - delta
                axis_shape = -0.5 * beta * (delta * K_minus_I_delta)
                logdet_vec = self._logdet_within_ + np.sum(np.log(denom), axis=1)

                log_diag_batch = np.empty((n, r), dtype=np.float64)
                for lv in uniq_le:
                    m_l = le_vec == lv
                    Sig_l = self.class_covariance(c, tok_len=float(lv))
                    ev_s, V_s = np.linalg.eigh(0.5 * (Sig_l + Sig_l.T))
                    ev_s = np.maximum(ev_s, 1e-12)
                    log_diag_batch[m_l] = np.einsum("ij,j,ij->i", V_s, np.log(ev_s), V_s)[None, :]

                axis_vol = -0.5 * beta * log_diag_batch
                centroid_term[:, c] = np.sum(axis_cent, axis=1)
                anisotropic_shape_term[:, c] = np.sum(axis_shape, axis=1)
                volume_penalty_term[:, c] = -0.5 * beta * logdet_vec
                per_axis_contributions[:, c, :] = axis_cent + axis_shape + axis_vol

        total_logit = centroid_term + anisotropic_shape_term + volume_penalty_term + prior_offset_term
        log_proba = total_logit - logsumexp(total_logit, axis=1, keepdims=True)
        return {
            "centroid_term": centroid_term,
            "anisotropic_shape_term": anisotropic_shape_term,
            "volume_penalty_term": volume_penalty_term,
            "prior_offset_term": prior_offset_term,
            "per_axis_contributions": per_axis_contributions,
            "canonical_coords": Z,
            "total_logit": total_logit,
            "log_proba": log_proba,
        }

    def axis_summary(self) -> List[Dict[str, Any]]:
        assert (
            self.W_canonical_ is not None
            and self.canonical_means_ is not None
            and self.Sigma_ref_r_ is not None
            and self.axis_eigenvalues_ is not None
        )
        C, r = self.canonical_means_.shape
        uniq_labs = sorted(np.unique(self.labs_).tolist())
        summaries: List[Dict[str, Any]] = []

        for k in range(r):
            m_k = self.canonical_means_[:, k]
            grand_m = float(np.mean(m_k))
            ss_tot_mean = float(np.sum((m_k - grand_m) ** 2))
            ss_between_lab = 0.0
            ss_within_lab = 0.0
            best_sib_pair = ("none", "none")
            best_sib_gap = -1.0
            best_sib_var_pair = ("none", "none")
            best_sib_var_logratio = -1.0

            vars_k = np.maximum(self.Sigma_ref_r_[:, k, k], 1e-8)
            log_vars_k = np.log(vars_k)

            for lb in uniq_labs:
                idx_l = np.where(self.labs_ == lb)[0]
                if len(idx_l) == 0:
                    continue
                ml_bar = float(np.mean(m_k[idx_l]))
                ss_between_lab += len(idx_l) * ((ml_bar - grand_m) ** 2)
                ss_within_lab += float(np.sum((m_k[idx_l] - ml_bar) ** 2))
                if len(idx_l) >= 2:
                    for i_a in range(len(idx_l)):
                        for i_b in range(i_a + 1, len(idx_l)):
                            ca, cb = int(idx_l[i_a]), int(idx_l[i_b])
                            gap = abs(float(m_k[ca] - m_k[cb]))
                            if gap > best_sib_gap:
                                best_sib_gap = gap
                                best_sib_pair = (str(self.classes_[ca]), str(self.classes_[cb]))
                            vlog_gap = abs(float(log_vars_k[ca] - log_vars_k[cb]))
                            if vlog_gap > best_sib_var_logratio:
                                best_sib_var_logratio = vlog_gap
                                best_sib_var_pair = (str(self.classes_[ca]), str(self.classes_[cb]))

            if ss_tot_mean > 1e-10:
                between_lab_frac = float(ss_between_lab / ss_tot_mean)
                within_lab_frac = float(ss_within_lab / ss_tot_mean)
            else:
                between_lab_frac = 0.0
                within_lab_frac = 0.0

            v_bar = float(np.mean(vars_k))
            chernoff_var_index = float(np.log(max(v_bar, 1e-12)) - float(np.mean(log_vars_k)))
            var_log_std = float(np.std(log_vars_k))

            w_col = self.W_canonical_[:, k]
            w_norm_sq = max(float(np.dot(w_col, w_col)), 1e-12)
            block_shares: Dict[str, float] = {}
            for (b0, b1), bname in zip(self.block_slices_, self.block_names_):
                block_shares[bname] = float(np.dot(w_col[b0:b1], w_col[b0:b1]) / w_norm_sq)

            ord_m = np.argsort(m_k)
            top_pos = [str(self.classes_[int(i)]) for i in ord_m[::-1][:2]]
            top_neg = [str(self.classes_[int(i)]) for i in ord_m[:2]]
            narrow_idx = int(np.argmin(vars_k))
            broad_idx = int(np.argmax(vars_k))

            ax_type = self.axis_types_[k]
            if ax_type == "fisher_mean":
                role_tag = (
                    "Lab-Clade Mean Axis"
                    if between_lab_frac >= 0.55
                    else "Intra-Lab Sibling Mean Axis"
                )
                desc = (
                    f"Axis {k:02d} ({role_tag}, Fisher SNR={self.axis_eigenvalues_[k]:.2f}): "
                    f"{100.0*between_lab_frac:.1f}% lab-clade / {100.0*within_lab_frac:.1f}% sibling mean variance; "
                    f"separates {top_pos[0]} (+) vs {top_neg[0]} (-), top sibling gap {best_sib_pair[0]} vs {best_sib_pair[1]} ({best_sib_gap:.2f} sigma)."
                )
            else:
                desc = (
                    f"Axis {k:02d} (Chernoff Variance-Contrast Axis, J_Bhat={self.axis_eigenvalues_[k]:.3f}, log-var std={var_log_std:.2f}): "
                    f"contrasts narrow {self.classes_[narrow_idx]} (var={vars_k[narrow_idx]:.2f}) vs broad {self.classes_[broad_idx]} (var={vars_k[broad_idx]:.2f}); "
                    f"top sibling variance contrast {best_sib_var_pair[0]} vs {best_sib_var_pair[1]}."
                )

            summaries.append(
                {
                    "axis_index": int(k),
                    "axis_type": ax_type,
                    "criterion_eigenvalue": float(self.axis_eigenvalues_[k]),
                    "between_lab_mean_var_frac": between_lab_frac,
                    "within_lab_sibling_mean_var_frac": within_lab_frac,
                    "variance_log_std": var_log_std,
                    "bhattacharyya_var_divergence": chernoff_var_index,
                    "block_energy_share": block_shares,
                    "top_positive_models": top_pos,
                    "top_negative_models": top_neg,
                    "top_mean_sibling_pair": list(best_sib_pair),
                    "top_mean_sibling_gap_sigma": float(best_sib_gap),
                    "top_variance_sibling_pair": list(best_sib_var_pair),
                    "top_variance_sibling_logratio": float(best_sib_var_logratio),
                    "narrowest_variance_model": str(self.classes_[narrow_idx]),
                    "narrowest_variance_value": float(vars_k[narrow_idx]),
                    "broadest_variance_model": str(self.classes_[broad_idx]),
                    "broadest_variance_value": float(vars_k[broad_idx]),
                    "interpretation": desc,
                }
            )
        return summaries

    def to_summary_dict(self) -> Dict[str, Any]:
        assert (
            self.canonical_means_ is not None
            and self.Sigma_ref_r_ is not None
            and self.balanced_offsets_ is not None
            and self.log_priors_ is not None
        )
        C = self.n_classes_
        ref_logdets = []
        ref_vol_penalties = []
        ref_traces = []
        for c in range(C):
            Sig_c = self.class_covariance(c, tok_len=None)
            _, ld = np.linalg.slogdet(Sig_c)
            ref_logdets.append(float(ld))
            ref_vol_penalties.append(float(-0.5 * self.inv_temperature_ * ld))
            ref_traces.append(float(np.trace(Sig_c)))

        return {
            "model_type": "InterpretableCanonicalVoiceClassifier",
            "classes": [str(c) for c in self.classes_],
            "labs": [str(lb) for lb in self.labs_],
            "diagnostics": dict(self.diagnostics_),
            "canonical_centroids": self.canonical_means_.tolist(),
            "canonical_covariances_ref": [
                self.class_covariance(c, tok_len=None).tolist() for c in range(C)
            ],
            "class_logdet_ref": ref_logdets,
            "class_volume_penalty_term_ref": ref_vol_penalties,
            "class_trace_variance_ref": ref_traces,
            "log_priors": self.log_priors_.tolist(),
            "balanced_dual_offsets": self.balanced_offsets_.tolist(),
            "axis_summary": self.axis_summary(),
        }

    def save_summary_json(
        self,
        path: str = "results/vox_v2_final/interpretable_monolithic_summary.json",
        extra_payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload = self.to_summary_dict()
        if extra_payload:
            payload.update(extra_payload)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path
