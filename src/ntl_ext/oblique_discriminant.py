"""
Oblique Subspace Projections & Low-Rank Heteroscedastic Discriminant Analysis (`oblique_discriminant.py`):
Designed for the `N_pool = 270,528` (`N_c ~ 15,030 > 5.8 * d`, `d = 2,560..5,120`) frontier-LLM attribution regime
with < 8 GB peak RAM via `16,384`-row chunked streaming, pure NumPy/SciPy core math, and optional CUDA L4 acceleration.

Core Estimators:
  1. `ObliqueSignalAlongTopicProjector` (Behrens & Scharf, IEEE TSP 1994; Belrose et al., NeurIPS 2023 LEACE):
       Separates prompt-nuisance subspace `S` (top-k directions of Two-Way GLS prompt covariance `Sigma_P`)
       and voice-signal subspace `H` (prompt-debiased GLS class centroids + boosted/residual-whitened intra-lab
       sibling contrasts), and applies the exact idempotent oblique projection operator `E`:
         - `variant="signal_along_topic"` (Behrens-Scharf Eq. 2.12):
               E = H (H^T P_S^perp H + delta I)^{-1} H^T P_S^perp
         - `variant="voice_guarded_leace"` (Full-rank Metric-LEACE with M = P_H^perp):
               E = I - S (S^T P_H^perp S)^{-1} S^T P_H^perp = E_{H|S} + P_{(H+S)^perp}
       Guarantees `E S = 0` (exact topic annihilation) and `E H = H` (zero collateral voice distortion even when
       `cos(topic, voice) = 0.45+`), storing only compact `(d, k)` and `(d, r_H)` factors (< 5 MB RAM!).

  2. `LowRankHeteroscedasticPLDA` (Friedman, JASA 1989 RDA; Kumar & Andreou, 1998 HLDA; Tipping & Bishop, 1999):
       Models per-LLM second-order covariance ellipsoids & RLHF variance collapse in the prompt-amplified
       pooled-whitened frame `u = W_pool x_tilde`:
           Omega_c(gamma) = (1 - gamma) * I_d + gamma * (tau_c^2 * I_d + V_c diag(lam_c - tau_c^2) V_c^T)
       Selects top-`rank_c` (`32..64`) two-sided KL-divergent eigenmodes per class (capturing BOTH directional
       variance inflation AND directional/global RLHF variance collapse!), computes exact Woodbury precision and
       Matrix Determinant Lemma log-determinants without `18 x d x d` storage (~12 MB vs ~1 GB!), and calibrates
       norm-cancelled `[RDA quadratic+logdet, spherical cosine, radial log-norm]` scores strictly via leak-free
       prompt-grouped OOF (`inner_prompt_folds` + `fit_calibrated_score_head`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from .config_data import fit_oof_temperature_blend, get_labs, inner_prompt_folds
from .lda_basis import fit_calibrated_score_head
from .topic_alignment import _cuda_gram
from .vox_plda import (
    _scatter_add_rows,
    _std_pre_norm,
    eigh,
    fit_temperature_softmax_calibrator,
    lw_shrinkage_alpha_for_lambda,
    oas_shrinkage_alpha,
)


def _cuda_or_cpu_matmul(A: np.ndarray, B: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Chunked `(N, d) @ (d, m) -> (N, m)` in fp32 with optional CUDA fast-path and low peak RAM."""
    n, d = A.shape
    m = B.shape[1]
    out = np.empty((n, m), dtype=np.float32)
    if n >= 4096 and d >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                blk = min(chunk_size, n)
                need_b = (B.nbytes * 2) + (blk * (d + m) * 8)
                if free_b > need_b + (256 << 20):
                    Bt = torch.from_numpy(np.ascontiguousarray(B, dtype=np.float32)).to("cuda")
                    for i0 in range(0, n, chunk_size):
                        i1 = min(i0 + chunk_size, n)
                        Ab = torch.from_numpy(np.ascontiguousarray(A[i0:i1], dtype=np.float32)).to("cuda")
                        out[i0:i1] = (Ab @ Bt).cpu().numpy()
                        del Ab
                    del Bt
                    return out
        except Exception:
            pass
    B32 = np.asarray(B, dtype=np.float32)
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        out[i0:i1] = (A[i0:i1].astype(np.float32, copy=False) @ B32).astype(np.float32)
    return out


def _make_array_chunk_iter(
    X: np.ndarray,
    y: np.ndarray,
    prompt_ids: Optional[np.ndarray],
    chunk_size: int = 16384,
) -> Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Wrap in-memory arrays into a zero-copy `16,384`-row chunk iterator (avoids full-pool fp64 copies!)."""
    n = len(X)
    y_arr = np.asarray(y, dtype=np.int64)
    if prompt_ids is None:
        p_arr = np.arange(n, dtype=np.int64)
    else:
        _, p_arr = np.unique(np.asarray(prompt_ids), return_inverse=True)
        p_arr = p_arr.astype(np.int64)

    def _iter() -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            yield X[i0:i1], y_arr[i0:i1], p_arr[i0:i1]

    return _iter


@dataclass
class StreamingGLSSummary:
    g_mean: np.ndarray          # (d,) fp32
    g_inv_std: np.ndarray       # (d,) fp32
    g_std: np.ndarray           # (d,) fp32
    s_hat: np.ndarray           # (C, d) fp64 prompt-debiased voice centroids in working space
    priors: np.ndarray          # (C,) fp64
    cls_counts: np.ndarray      # (C,) int64
    pid_to_slot: Dict[int, int]
    mirror_cnts: np.ndarray     # (P_mirror,) fp64
    z_hat: np.ndarray           # (P_mirror, d) fp16 or fp32
    z_mean: np.ndarray          # (d,) fp32
    n_total: int
    n_mirror_prompts: int
    pre_norm: str


def _fit_streaming_gls_summary(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    n_classes: int,
    d: int,
    n_gls_iters: int = 5,
    pre_norm: str = "none",
    gls_tol: float = 1e-5,
) -> StreamingGLSSummary:
    """
    Low-RAM streaming Alternating Two-Way Mirror GLS supporting `pre_norm` (`"none"`, `"spow75_l2"`, `"tanh4_l2"`, `"tanh4"`).
    Identifies prompt-debiased voice centroids `s_hat` and mirror prompt shadows `z_hat` purely from pairing,
    even when prompt-topic and author-voice subspaces are strongly non-orthogonal!
    """
    n_all = 0
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    cls_counts = np.zeros(n_classes, dtype=np.int64)
    prompt_counts: Dict[int, int] = {}

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        X64 = np.asarray(X_ch, dtype=np.float64)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        p_arr = np.asarray(p_ch, dtype=np.int64)
        n_all += len(X64)
        s1 += X64.sum(axis=0)
        s2 += (X64 * X64).sum(axis=0)
        cls_counts += np.bincount(y_arr, minlength=n_classes)
        u_p, c_p = np.unique(p_arr, return_counts=True)
        for pid, cnt in zip(u_p.tolist(), c_p.tolist()):
            prompt_counts[pid] = prompt_counts.get(pid, 0) + cnt

    g_mean = s1 / max(n_all, 1)
    g_var = np.maximum(s2 / max(n_all, 1) - g_mean * g_mean, 1e-12)
    g_std = np.sqrt(g_var).astype(np.float32)
    g_inv_std = (1.0 / np.sqrt(g_var)).astype(np.float32)
    g_mean32 = g_mean.astype(np.float32)

    mirror_pids = sorted(pid for pid, cnt in prompt_counts.items() if cnt >= 2)
    pid_to_slot = {pid: i for i, pid in enumerate(mirror_pids)}
    n_mirror_p = len(mirror_pids)
    mirror_cnts = np.array([prompt_counts[pid] for pid in mirror_pids], dtype=np.float64)

    s_hat = np.zeros((n_classes, d), dtype=np.float64)
    z_dtype = np.float16 if (n_mirror_p * d > 25_000_000) else np.float32
    z_hat = np.zeros((n_mirror_p, d), dtype=z_dtype)

    n_iters_eff = max(int(n_gls_iters), 1) if n_mirror_p > 0 else 1
    for _it in range(n_iters_eff):
        if n_mirror_p > 0:
            z_sum = np.zeros((n_mirror_p, d), dtype=np.float32)
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                Xs = _std_pre_norm(X_ch, g_mean32, g_inv_std, pre_norm)
                y_arr = np.asarray(y_ch, dtype=np.int64)
                p_arr = np.asarray(p_ch, dtype=np.int64)
                slots = np.array([pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                m = slots >= 0
                if m.any():
                    diff = Xs[m] - s_hat[y_arr[m]].astype(np.float32)
                    _scatter_add_rows(z_sum, slots[m], diff)
            z_hat = (z_sum / mirror_cnts[:, None].astype(np.float32)).astype(z_dtype)
            del z_sum

        s_num = np.zeros((n_classes, d), dtype=np.float64)
        s_den = np.zeros(n_classes, dtype=np.float64)
        for X_ch, y_ch, p_ch in chunk_iter_fn():
            Xs = _std_pre_norm(X_ch, g_mean32, g_inv_std, pre_norm)
            y_arr = np.asarray(y_ch, dtype=np.int64)
            p_arr = np.asarray(p_ch, dtype=np.int64)
            if n_mirror_p > 0:
                slots = np.array([pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                m = slots >= 0
                if m.any():
                    Xs[m] -= z_hat[slots[m]].astype(np.float32)
                w_obs = np.where(m, 2.0, 0.5)
            else:
                w_obs = np.ones(len(y_arr), dtype=np.float64)
            for c in np.unique(y_arr):
                cm = y_arr == c
                s_num[c] += (Xs[cm].astype(np.float64) * w_obs[cm, None]).sum(axis=0)
                s_den[c] += float(w_obs[cm].sum())

        s_prev = s_hat.copy()
        vc = s_den > 0
        s_hat[vc] = s_num[vc] / s_den[vc, None]
        if vc.any():
            s_hat[vc] -= s_hat[vc].mean(axis=0, keepdims=True)
        if n_mirror_p == 0 or (_it >= 1 and float(np.max(np.abs(s_hat - s_prev))) < gls_tol):
            break

    if n_mirror_p > 1:
        z_mean = np.average(z_hat.astype(np.float32), axis=0, weights=mirror_cnts).astype(np.float32)
    elif n_mirror_p == 1:
        z_mean = z_hat[0].astype(np.float32)
    else:
        z_mean = np.zeros(d, dtype=np.float32)

    priors = np.maximum(cls_counts, 1).astype(np.float64)
    priors /= priors.sum()

    return StreamingGLSSummary(
        g_mean=g_mean32,
        g_inv_std=g_inv_std,
        g_std=g_std,
        s_hat=s_hat,
        priors=priors,
        cls_counts=cls_counts,
        pid_to_slot=pid_to_slot,
        mirror_cnts=mirror_cnts,
        z_hat=z_hat,
        z_mean=z_mean,
        n_total=max(n_all, 1),
        n_mirror_prompts=n_mirror_p,
        pre_norm=str(pre_norm),
    )


def _top_prompt_subspace(
    z_hat: np.ndarray,
    z_mean: np.ndarray,
    mirror_cnts: np.ndarray,
    n_total: int,
    k_max: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract top-`k_max` orthonormal eigenvectors of between-prompt covariance
    `Sigma_P = (1/N) sum_p |M_p| (z_p - z_mean)(z_p - z_mean)^T`.
    Uses instant dual `(P_m x P_m)` eigendecomposition when `P_m < d` and chunked primal `_cuda_gram` when `P_m >= d`!
    """
    n_p, d = z_hat.shape
    if n_p < 2 or k_max <= 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0

    scale_w = np.sqrt(mirror_cnts / max(float(n_total), 1.0)).astype(np.float32)
    Zw = (z_hat.astype(np.float32) - z_mean[None, :]) * scale_w[:, None]  # (P_m, d)
    tot_var_p = float(np.sum(Zw.astype(np.float64) ** 2))

    if n_p < d:
        G_dual = (Zw @ Zw.T).astype(np.float64)
        G_dual = 0.5 * (G_dual + G_dual.T)
        ev, U = eigh(G_dual)
        order = np.argsort(ev)[::-1]
        ev = ev[order]
        U = U[:, order]
        keep = ev > 1e-10 * max(float(ev[0]), 1e-12)
        k_eff = min(int(k_max), int(keep.sum()))
        if k_eff == 0:
            return np.zeros((d, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), tot_var_p
        ev_k = ev[:k_eff]
        V_k = (Zw.T.astype(np.float64) @ U[:, :k_eff]) / np.sqrt(ev_k)[None, :]
        Q_k, _ = np.linalg.qr(V_k, mode="reduced")
        return Q_k.astype(np.float64), ev_k.astype(np.float64), tot_var_p

    Sigma_P = _cuda_gram(Zw, scale=1.0)
    ev, V = eigh(0.5 * (Sigma_P + Sigma_P.T))
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    V = V[:, order]
    keep = ev > 1e-10 * max(float(ev[0]), 1e-12)
    k_eff = min(int(k_max), int(keep.sum()))
    if k_eff == 0:
        return np.zeros((d, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), tot_var_p
    Q_k, _ = np.linalg.qr(V[:, :k_eff], mode="reduced")
    return Q_k.astype(np.float64), ev[:k_eff].astype(np.float64), tot_var_p


class ObliqueSignalAlongTopicProjector:
    """
    Exact Regularized Behrens-Scharf (1994) / Voice-Guarded LEACE (Belrose et al., 2023) Oblique Subspace Projector:
      - Estimates prompt-nuisance subspace `S` (`d x k`) from Two-Way Mirror GLS prompt shadows `z_hat_p`
      - Estimates voice-signal subspace `H` (`d x r_H`) from prompt-debiased GLS class centroids `s_hat_c`
        plus boosted intra-lab sibling contrasts (and optional anisotropic residual-whitened sibling contrasts)
      - Applies exact idempotent oblique projection `E` satisfying `E S = 0` and `E H = H`:
          * `variant="signal_along_topic"`:  `E = H (H^T P_S^perp H + reg I)^{-1} H^T P_S^perp`
          * `variant="voice_guarded_leace"`: `E = E_{H|S} + P_{(H+S)^perp} = I - S (S^T P_H^perp S)^{-1} S^T P_H^perp`
      - When `pre_norm == "none"`, applies similarity unscaling `E_raw = D E_std D^{-1}` (`D = diag(g_std)`) so
        `transform(X)` preserves raw input-space voice centroids with ZERO coordinate warping while annihilating `S_raw`!
    """

    def __init__(
        self,
        k_topic: int = 128,
        max_k_topic: int = 384,
        sibling_boost: float = 2.5,
        extra_intra_lab_contrasts: int = 6,
        anisotropy_gate: float = 2.5,
        variant: str = "signal_along_topic",
        reg_oblique: float = 1e-8,
        max_cos_overlap: float = 0.98,
        n_gls_iters: int = 5,
        pre_norm: str = "none",
        chunk_size: int = 16384,
    ):
        if variant not in ("signal_along_topic", "voice_guarded_leace"):
            raise ValueError(f"Unknown variant={variant!r}; expected 'signal_along_topic' or 'voice_guarded_leace'.")
        self.k_topic = int(k_topic)
        self.max_k_topic = int(max_k_topic)
        self.sibling_boost = float(sibling_boost)
        self.extra_intra_lab_contrasts = int(extra_intra_lab_contrasts)
        self.anisotropy_gate = float(anisotropy_gate)
        self.variant = str(variant)
        self.reg_oblique = float(reg_oblique)
        self.max_cos_overlap = float(np.clip(max_cos_overlap, 0.5, 0.9999))
        self.n_gls_iters = int(n_gls_iters)
        self.pre_norm = str(pre_norm)
        self.chunk_size = int(chunk_size)

        self.g_mean_: Optional[np.ndarray] = None
        self.g_inv_std_: Optional[np.ndarray] = None
        self.g_std_: Optional[np.ndarray] = None
        self.s_hat_: Optional[np.ndarray] = None
        self.s_hat_raw_: Optional[np.ndarray] = None
        self.S_topic_: Optional[np.ndarray] = None      # (d, k) orthonormal in working space
        self.H_voice_: Optional[np.ndarray] = None      # (d, r_H) orthonormal in working space
        self.S_raw_: Optional[np.ndarray] = None        # (d, k) orthonormal in raw space (when pre_norm=="none")
        self.H_raw_: Optional[np.ndarray] = None        # (d, r_H) orthonormal in raw space (when pre_norm=="none")
        self.B_H_: Optional[np.ndarray] = None          # (d, r_H) = P_S^perp H (H^T P_S^perp H + reg I)^{-1}
        self.Q_H_perp_S_: Optional[np.ndarray] = None   # (d, r_H) = orth(P_S^perp H)
        self.principal_cosines_: Optional[np.ndarray] = None
        self.prompt_evals_: Optional[np.ndarray] = None
        self.k_active_: int = 0
        self.r_voice_: int = 0
        self.diagnostics_: Dict[str, float] = {}

    @property
    def S_(self) -> np.ndarray:
        """Orthonormal basis `(d, k)` of the annihilated prompt-nuisance subspace in the output space."""
        assert self.S_raw_ is not None and self.S_topic_ is not None
        return self.S_raw_ if self.pre_norm == "none" else self.S_topic_

    @property
    def H_(self) -> np.ndarray:
        """Orthonormal basis `(d, r_H)` of the preserved voice-signal subspace in the output space."""
        assert self.H_raw_ is not None and self.H_voice_ is not None
        return self.H_raw_ if self.pre_norm == "none" else self.H_voice_

    def _build_intra_lab_pairs(self, n_classes: int, s_hat: np.ndarray, classes: Optional[Sequence[str]]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if classes is not None and len(classes) == n_classes:
            labs = get_labs(classes)
            for lb in np.unique(labs):
                idx = np.where(labs == lb)[0]
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        pairs.append((int(idx[i]), int(idx[j])))
        elif n_classes >= 6 and n_classes % 3 == 0:
            # Standard 6-lab x 3-sibling structure when string names are omitted
            for g0 in range(0, n_classes, 3):
                pairs.extend([(g0, g0 + 1), (g0, g0 + 2), (g0 + 1, g0 + 2)])
        if not pairs and n_classes >= 2:
            # Nearest-centroid sibling pairs fallback
            d2 = np.sum((s_hat[:, None, :] - s_hat[None, :, :]) ** 2, axis=-1)
            np.fill_diagonal(d2, np.inf)
            for c in range(n_classes):
                nn = int(np.argmin(d2[c]))
                pair = (min(c, nn), max(c, nn))
                if pair not in pairs:
                    pairs.append(pair)
        return pairs

    def fit(
        self,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        p_pool: Optional[np.ndarray] = None,
        n_classes: Optional[int] = None,
        k_topic: Optional[int] = None,
        k_strip: Optional[int] = None,
        pre_norm: Optional[str] = None,
        classes: Optional[Sequence[str]] = None,
        Z_nuisance: Optional[np.ndarray] = None,
    ) -> "ObliqueSignalAlongTopicProjector":
        """Fit oblique projector on in-memory `(X_pool, y_pool, p_pool)` using low-RAM chunked passes."""
        y_arr = np.asarray(y_pool, dtype=np.int64)
        n_c = int(n_classes) if n_classes is not None else int(y_arr.max() + 1)
        d = int(X_pool.shape[1])
        k_req = k_topic if k_topic is not None else (k_strip if k_strip is not None else self.k_topic)
        pn = self.pre_norm if pre_norm is None else str(pre_norm)

        if p_pool is None and Z_nuisance is None:
            raise ValueError("ObliqueSignalAlongTopicProjector.fit requires `p_pool` (mirror prompt IDs) or `Z_nuisance`.")

        chunk_iter_fn = _make_array_chunk_iter(X_pool, y_arr, p_pool, chunk_size=self.chunk_size)
        return self.fit_streaming(
            chunk_iter_fn=chunk_iter_fn,
            n_classes=n_c,
            d=d,
            k_topic=k_req,
            pre_norm=pn,
            classes=classes,
            Z_nuisance=Z_nuisance,
        )

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
        k_topic: Optional[int] = None,
        pre_norm: Optional[str] = None,
        classes: Optional[Sequence[str]] = None,
        Z_nuisance: Optional[np.ndarray] = None,
    ) -> "ObliqueSignalAlongTopicProjector":
        """Pure streaming fit (< 1.8 GB RAM on `270,528 x 2,560`)."""
        if pre_norm is not None:
            self.pre_norm = str(pre_norm)
        k_req = self.k_topic if k_topic is None else int(k_topic)
        self.k_topic = k_req

        gls = _fit_streaming_gls_summary(
            chunk_iter_fn,
            n_classes=n_classes,
            d=d,
            n_gls_iters=self.n_gls_iters,
            pre_norm=self.pre_norm,
        )
        self.g_mean_ = gls.g_mean
        self.g_inv_std_ = gls.g_inv_std
        self.g_std_ = gls.g_std
        self.s_hat_ = gls.s_hat.astype(np.float64)
        self.s_hat_raw_ = (self.s_hat_ * self.g_std_[None, :].astype(np.float64)).astype(np.float64)

        # 1. Construct voice-signal basis H0 from GLS voice centroids + boosted intra-lab contrasts
        sw = self.s_hat_ * np.sqrt(np.maximum(gls.priors, 1e-8))[:, None]
        pairs = self._build_intra_lab_pairs(n_classes, self.s_hat_, classes)
        if pairs and self.sibling_boost > 0.0:
            scale_sib = self.sibling_boost / np.sqrt(max(len(pairs), 1))
            contr = np.array([scale_sib * (self.s_hat_[a] - self.s_hat_[b]) for a, b in pairs], dtype=np.float64)
            voice_stack = np.vstack([sw, contr])
        else:
            voice_stack = sw

        _, sv_h, vt_h = np.linalg.svd(voice_stack, full_matrices=False)
        keep_h = sv_h > (1e-8 * max(float(sv_h[0]), 1e-12) if len(sv_h) else 0.0)
        r_h0 = max(int(keep_h.sum()), 1) if len(sv_h) and sv_h[0] > 1e-12 else 0
        H0 = vt_h[:r_h0].T.astype(np.float64) if r_h0 > 0 else np.zeros((d, 0), dtype=np.float64)

        # 2. Construct prompt-nuisance basis S from Two-Way GLS prompt shadows (or explicit Z_nuisance)
        k_cap = min(max(k_req, 0), self.max_k_topic, max(d - r_h0 - 1, 0))
        if Z_nuisance is not None:
            Z64 = np.asarray(Z_nuisance, dtype=np.float64)
            if Z64.ndim == 1:
                Z64 = Z64[:, None]
            Zc = Z64 - Z64.mean(axis=0, keepdims=True)
            S_xz = np.zeros((d, Zc.shape[1]), dtype=np.float64)
            row_ofs = 0
            for X_ch, _, _ in chunk_iter_fn():
                Xs = _std_pre_norm(X_ch, self.g_mean_, self.g_inv_std_, self.pre_norm)
                nb = len(Xs)
                S_xz += Xs.T.astype(np.float64) @ Zc[row_ofs : row_ofs + nb]
                row_ofs += nb
            S_xz /= max(gls.n_total, 1)
            U_z, sv_z, _ = np.linalg.svd(S_xz, full_matrices=False)
            keep_z = sv_z > 1e-8 * max(float(sv_z[0]), 1e-12)
            kz = min(k_cap, int(keep_z.sum()))
            S_cand = U_z[:, :kz].astype(np.float64)
            ev_p = (sv_z[:kz] ** 2).astype(np.float64)
            tot_var_p = float(np.sum(sv_z ** 2))
        else:
            S_cand, ev_p, tot_var_p = _top_prompt_subspace(
                gls.z_hat, gls.z_mean, gls.mirror_cnts, gls.n_total, k_max=k_cap
            )

        k_eff = min(k_req, S_cand.shape[1], max(d - r_h0 - 1, 0))
        S_work = S_cand[:, :k_eff].copy()

        # Guard against degenerate subspace collision (cos(theta_i) > max_cos_overlap) while keeping genuine oblique overlap!
        if k_eff > 0 and r_h0 > 0:
            _, cos_vals, vt_cs = np.linalg.svd(H0.T @ S_work, full_matrices=True)
            # Rotate S_work into canonical principal-angle coordinates and drop only near-collinear directions (> max_cos_overlap)
            S_canon = S_work @ vt_cs.T
            keep_s = np.ones(k_eff, dtype=bool)
            for idx_c, cv in enumerate(cos_vals):
                if cv > self.max_cos_overlap:
                    keep_s[idx_c] = False
            S_work = S_canon[:, keep_s]
            if S_work.shape[1] > 0:
                S_work, _ = np.linalg.qr(S_work, mode="reduced")

        k_final = S_work.shape[1]

        # 3. Optional residual-whitened intra-lab contrast enrichment (strictly inside S^perp cap H0^perp!)
        # Preserves exact principal angles cos(H, S) == cos(H0, S) while capturing anisotropic lab noise cancellation!
        H_work = H0
        r_extra_added = 0
        if (
            self.extra_intra_lab_contrasts > 0
            and len(pairs) > 0
            and r_h0 > 0
            and (d - k_final - r_h0) > 2
            and d <= 5120
        ):
            # Estimate compact within-prompt residual covariance on up to 16,384 rows to test anisotropy
            gram_e = np.zeros((d, d), dtype=np.float64)
            n_e_sub = 0
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                Xs = _std_pre_norm(X_ch, self.g_mean_, self.g_inv_std_, self.pre_norm)
                y_arr = np.asarray(y_ch, dtype=np.int64)
                p_arr = np.asarray(p_ch, dtype=np.int64)
                R = Xs - self.s_hat_[y_arr].astype(np.float32)
                if gls.n_mirror_prompts > 0:
                    slots = np.array([gls.pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                    m = slots >= 0
                    if m.any():
                        R[m] -= gls.z_hat[slots[m]].astype(np.float32)
                gram_e += (R.T @ R).astype(np.float64)
                n_e_sub += len(R)
                if n_e_sub >= 16384:
                    break
            if n_e_sub >= max(2 * n_classes, 32):
                Sigma_E_sub = gram_e / n_e_sub
                ev_e, V_e = eigh(0.5 * (Sigma_E_sub + Sigma_E_sub.T))
                ev_pos = np.maximum(ev_e, 1e-8)
                aniso_ratio = float(np.percentile(ev_pos, 98) / max(float(np.median(ev_pos)), 1e-8))
                if aniso_ratio >= self.anisotropy_gate:
                    eta_e = 0.25 * float(np.mean(ev_pos))
                    raw_contr = np.column_stack([self.s_hat_[a] - self.s_hat_[b] for a, b in pairs])  # (d, n_pairs)
                    W_contr = V_e @ ((1.0 / (ev_pos + eta_e))[:, None] * (V_e.T @ raw_contr))
                    # Project strictly orthogonal to BOTH S_work AND H0 -> zero increase in oblique angle!
                    if k_final > 0:
                        W_contr -= S_work @ (S_work.T @ W_contr)
                    W_contr -= H0 @ (H0.T @ W_contr)
                    U_ex, sv_ex, _ = np.linalg.svd(W_contr, full_matrices=False)
                    r_cap = min(self.extra_intra_lab_contrasts, d - k_final - r_h0 - 1, len(sv_ex))
                    keep_ex = sv_ex[:r_cap] > 0.15 * max(float(sv_ex[0]), 1e-8)
                    r_extra_added = int(keep_ex.sum())
                    if r_extra_added > 0:
                        H_work = np.hstack([H0, U_ex[:, :r_extra_added]])
                        H_work, _ = np.linalg.qr(H_work, mode="reduced")

        r_h = H_work.shape[1]
        self.S_topic_ = S_work.astype(np.float64)
        self.H_voice_ = H_work.astype(np.float64)
        self.k_active_ = int(k_final)
        self.r_voice_ = int(r_h)
        self.prompt_evals_ = ev_p[:k_final] if len(ev_p) >= k_final else ev_p

        # 4. Precompute low-rank Behrens-Scharf oblique factors:
        #    E_{H|S} = H (H^T P_S^perp H + reg I)^{-1} H^T P_S^perp = H B_H^T P_S^perp
        if r_h > 0:
            H_perp_S = H_work - (S_work @ (S_work.T @ H_work)) if k_final > 0 else H_work.copy()
            gram_hs = H_perp_S.T @ H_perp_S  # == H^T P_S^perp H, shape (r_h, r_h)
            gram_hs_reg = gram_hs.copy()
            gram_hs_reg[np.diag_indices(r_h)] += self.reg_oblique
            G_inv = solve(gram_hs_reg, np.eye(r_h, dtype=np.float64), assume_a="pos")
            self.B_H_ = (H_perp_S @ G_inv).astype(np.float64)  # (d, r_h)
            Q_hps, _ = np.linalg.qr(H_perp_S, mode="reduced")
            self.Q_H_perp_S_ = Q_hps.astype(np.float64)
        else:
            self.B_H_ = np.zeros((d, 0), dtype=np.float64)
            self.Q_H_perp_S_ = np.zeros((d, 0), dtype=np.float64)

        # Raw-space orthonormal bases for `E_raw = D E_std D^{-1}` when `pre_norm == "none"`
        if self.pre_norm == "none":
            D_vec = self.g_std_.astype(np.float64)
            if k_final > 0:
                S_raw_q, _ = np.linalg.qr(D_vec[:, None] * self.S_topic_, mode="reduced")
                self.S_raw_ = S_raw_q.astype(np.float64)
            else:
                self.S_raw_ = np.zeros((d, 0), dtype=np.float64)
            if r_h > 0:
                H_raw_q, _ = np.linalg.qr(D_vec[:, None] * self.H_voice_, mode="reduced")
                self.H_raw_ = H_raw_q.astype(np.float64)
            else:
                self.H_raw_ = np.zeros((d, 0), dtype=np.float64)
        else:
            self.S_raw_ = self.S_topic_
            self.H_raw_ = self.H_voice_

        # 5. Exact Principal-Angle & Invariant Diagnostics (`||E S||`, `||E H - H||`, centroid preservation)
        if k_final > 0 and r_h > 0:
            cos_p = np.clip(np.linalg.svd(self.H_voice_.T @ self.S_topic_, compute_uv=False), 0.0, 1.0)
        else:
            cos_p = np.zeros(0, dtype=np.float64)
        self.principal_cosines_ = cos_p
        max_cos = float(cos_p[0]) if len(cos_p) else 0.0
        oblique_gain = float(1.0 / np.sqrt(max(1.0 - max_cos * max_cos, 1e-12)))

        ES = self.project_linear(self.S_.T) if k_final > 0 else np.zeros((0, d), dtype=np.float64)
        EH = self.project_linear(self.H_.T) if r_h > 0 else np.zeros((0, d), dtype=np.float64)
        c_in = self.s_hat_raw_ if self.pre_norm == "none" else self.s_hat_
        c_out = self.project_linear(c_in)
        norm_es = float(np.linalg.norm(ES)) if k_final > 0 else 0.0
        err_eh = float(np.linalg.norm(EH - self.H_.T)) if r_h > 0 else 0.0
        cent_rel_err = float(np.linalg.norm(c_out - c_in) / max(float(np.linalg.norm(c_in)), 1e-12))
        topic_captured = float(np.sum(ev_p[:k_final]) / max(tot_var_p, 1e-12)) if (k_final > 0 and tot_var_p > 0) else 0.0

        self.diagnostics_ = {
            "k_topic": int(k_final),
            "r_voice": int(r_h),
            "r_extra_intra_lab": int(r_extra_added),
            "max_principal_cos": round(max_cos, 6),
            "oblique_operator_gain": round(oblique_gain, 6),
            "norm_ES": norm_es,
            "norm_EH_minus_H": err_eh,
            "voice_centroid_rel_err": cent_rel_err,
            "topic_var_captured_frac": round(topic_captured, 4),
        }
        return self

    def _apply_working_linear_chunk(self, Xs_chunk: np.ndarray) -> np.ndarray:
        """Apply `E_std` to a batch of row-vectors `(B, d)` in working space (`O(B d (k + r_H))` FLOPs)."""
        assert self.S_topic_ is not None and self.H_voice_ is not None and self.B_H_ is not None and self.Q_H_perp_S_ is not None
        X64 = np.asarray(Xs_chunk, dtype=np.float64)
        if self.k_active_ > 0:
            X_perp_S = X64 - (X64 @ self.S_topic_) @ self.S_topic_.T
        else:
            X_perp_S = X64

        if self.r_voice_ == 0:
            return X_perp_S if self.variant == "voice_guarded_leace" else np.zeros_like(X_perp_S)

        # Signal-along-topic component: (E_{H|S} x)^T = x_{perp S}^T B_H H^T
        sig = (X_perp_S @ self.B_H_) @ self.H_voice_.T
        if self.variant == "signal_along_topic":
            return sig
        # Voice-guarded LEACE adds orthogonal complement P_W x = x_{perp S} - (x_{perp S} Q_{H perp S}) Q_{H perp S}^T
        w_comp = X_perp_S - (X_perp_S @ self.Q_H_perp_S_) @ self.Q_H_perp_S_.T
        return sig + w_comp

    def project_linear(self, V: np.ndarray, space: str = "auto", chunk_size: Optional[int] = None) -> np.ndarray:
        """
        Apply the pure linear oblique operator `E` (zero mean shift) to row-vectors `V` of shape `(m, d)`
        so `project_linear(S^T) == (E S)^T == 0` and `project_linear(H^T) == (E H)^T == H^T`.
        `space`: `"auto"` (`"raw"` when `pre_norm == "none"`, else `"working"`), `"raw"`, or `"working"`.
        """
        assert self.g_inv_std_ is not None and self.g_std_ is not None
        V_arr = np.asarray(V, dtype=np.float64)
        was_1d = V_arr.ndim == 1
        if was_1d:
            V_arr = V_arr[None, :]
        sp = ("raw" if self.pre_norm == "none" else "working") if space == "auto" else space
        cs = self.chunk_size if chunk_size is None else int(chunk_size)
        n, d = V_arr.shape
        out = np.empty((n, d), dtype=np.float64)
        inv_s = self.g_inv_std_.astype(np.float64)
        std_s = self.g_std_.astype(np.float64)

        for i0 in range(0, n, cs):
            i1 = min(i0 + cs, n)
            vb = V_arr[i0:i1]
            if sp == "raw":
                vb_w = vb * inv_s[None, :]
                eb = self._apply_working_linear_chunk(vb_w) * std_s[None, :]
            else:
                eb = self._apply_working_linear_chunk(vb)
            out[i0:i1] = eb
        return out[0] if was_1d else out

    def operator_matrix(self, space: str = "auto") -> np.ndarray:
        """
        Materialize explicit `(d, d)` column-vector oblique projection matrix `E` (`E @ S == 0`, `E @ H == H`, `E @ E == E`).
        Intended for mathematical inspection / verification at moderate `d`; production `transform(X)` streams low-rank factors!
        """
        assert self.S_topic_ is not None
        d = self.S_topic_.shape[0]
        # project_linear(I_d) computes I_d @ E^T == E^T, so its transpose is E!
        return self.project_linear(np.eye(d, dtype=np.float64), space=space).T

    def transform_subspace(self, X: np.ndarray, chunk_size: Optional[int] = None) -> np.ndarray:
        """Return compact `(N, r_H)` oblique voice-subspace coordinates `(H^T P_S^perp H + reg I)^{-1} H^T P_S^perp x`."""
        assert self.g_mean_ is not None and self.g_inv_std_ is not None and self.S_topic_ is not None and self.B_H_ is not None
        cs = self.chunk_size if chunk_size is None else int(chunk_size)
        Xs = _std_pre_norm(X, self.g_mean_, self.g_inv_std_, self.pre_norm)
        if self.r_voice_ == 0:
            return np.zeros((len(Xs), 0), dtype=np.float32)
        # Note P_S^perp B_H == B_H because B_H = (P_S^perp H) G_inv is already orthogonal to S!
        return _cuda_or_cpu_matmul(Xs, self.B_H_.astype(np.float32), chunk_size=cs)

    def transform(self, X: np.ndarray, chunk_size: Optional[int] = None) -> np.ndarray:
        """
        Apply chunked oblique topic annihilation (`16,384` rows/chunk, CUDA-accelerated when available) -> `(N, d)` fp32.
        When `pre_norm == "none"`, unscales by `g_std_` (`E_raw = D E_std D^{-1}`) so voice centroids are preserved
        in the exact input coordinate units without anisotropic topic-variance warping!
        """
        assert (
            self.g_mean_ is not None
            and self.g_inv_std_ is not None
            and self.g_std_ is not None
            and self.S_topic_ is not None
            and self.H_voice_ is not None
            and self.B_H_ is not None
            and self.Q_H_perp_S_ is not None
        )
        cs = self.chunk_size if chunk_size is None else int(chunk_size)
        X_arr = np.asarray(X)
        n, d = X_arr.shape
        out = np.empty((n, d), dtype=np.float32)

        S32 = self.S_topic_.astype(np.float32)
        H32 = self.H_voice_.astype(np.float32)
        BH32 = self.B_H_.astype(np.float32)
        QH32 = self.Q_H_perp_S_.astype(np.float32)
        unscale = (self.pre_norm == "none")
        g_std32 = self.g_std_.astype(np.float32)

        if n >= 4096 and d >= 512:
            try:
                import torch
                if torch.cuda.is_available():
                    free_b, _ = torch.cuda.mem_get_info()
                    blk = min(cs, n)
                    need_b = (blk * d * 16) + ((S32.nbytes + H32.nbytes + BH32.nbytes + QH32.nbytes) * 2)
                    if free_b > need_b + (256 << 20):
                        St = torch.from_numpy(np.ascontiguousarray(S32)).to("cuda") if self.k_active_ > 0 else None
                        Ht = torch.from_numpy(np.ascontiguousarray(H32)).to("cuda") if self.r_voice_ > 0 else None
                        BHt = torch.from_numpy(np.ascontiguousarray(BH32)).to("cuda") if self.r_voice_ > 0 else None
                        QHt = torch.from_numpy(np.ascontiguousarray(QH32)).to("cuda") if (self.r_voice_ > 0 and self.variant == "voice_guarded_leace") else None
                        gs_t = torch.from_numpy(np.ascontiguousarray(g_std32)).to("cuda") if unscale else None

                        for i0 in range(0, n, cs):
                            i1 = min(i0 + cs, n)
                            xs_b = _std_pre_norm(X_arr[i0:i1], self.g_mean_, self.g_inv_std_, self.pre_norm)
                            xt = torch.from_numpy(np.ascontiguousarray(xs_b, dtype=np.float32)).to("cuda")
                            if St is not None:
                                xt = xt - (xt @ St) @ St.T
                            if Ht is not None and BHt is not None:
                                sig_t = (xt @ BHt) @ Ht.T
                                if QHt is not None:
                                    xt = sig_t + (xt - (xt @ QHt) @ QHt.T)
                                else:
                                    xt = sig_t
                            elif self.variant == "signal_along_topic":
                                xt.zero_()
                            if gs_t is not None:
                                xt = xt * gs_t.unsqueeze(0)
                            out[i0:i1] = xt.cpu().numpy()
                            del xt
                        del St, Ht, BHt, QHt, gs_t
                        return out
            except Exception:
                pass

        for i0 in range(0, n, cs):
            i1 = min(i0 + cs, n)
            xs_b = _std_pre_norm(X_arr[i0:i1], self.g_mean_, self.g_inv_std_, self.pre_norm)
            eb = self._apply_working_linear_chunk(xs_b)
            if unscale:
                eb = eb * g_std32[None, :].astype(np.float64)
            out[i0:i1] = eb.astype(np.float32)
        return out


class LowRankHeteroscedasticPLDA:
    """
    Prompt-Whitened Friedman (1989) RDA / Kumar-Andreou (1998) Low-Rank Class-Specific Covariance QDA:
      - Whitens shared prompt+residual covariance via correlation-shrunk `W_pool = Sigma_pool(lambda_prompt)^{-1/2}`
      - Estimates per-class OAS-shrunk whitened covariance `Omega_c` using class-batched streaming (< 2 GB RAM at 270k x 2560!)
        or exact dual Gram when `N_c + P_mirror < d` (zero `d x d` class Grams!)
      - Selects top-`rank_c` two-sided KL-divergent eigenmodes `(V_c, lam_c)` + exact residual bulk variance `tau_c^2`
        (capturing BOTH variance inflation AND per-LLM RLHF variance collapse!)
      - Computes exact Woodbury precision + Matrix Determinant Lemma log-determinants for
          `Omega_c(gamma) = (1 - gamma) I_d + gamma (tau_c^2 I_d + V_c diag(lam_c - tau_c^2) V_c^T)`
      - Selects `gamma*` and calibrates `[RDA quadratic+logdet, spherical cosine, radial log-norm]` scores strictly via
        prompt-grouped OOF (`inner_prompt_folds` + `fit_calibrated_score_head` + `fit_temperature_softmax_calibrator`).
    """

    def __init__(
        self,
        rank_c: int = 48,
        gamma: Optional[float] = None,
        gamma_grid: Tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 0.92),
        lambda_prompt: float = 2.0,
        alpha_pool: Optional[float] = None,
        eig_floor: float = 1e-3,
        n_gls_iters: int = 5,
        pre_norm: str = "none",
        calibrate: bool = True,
        n_folds: int = 5,
        class_batch_size: int = 3,
        chunk_size: int = 16384,
    ):
        self.rank_c = int(rank_c)
        self.gamma = float(gamma) if gamma is not None else None
        self.gamma_grid = tuple(float(g) for g in gamma_grid)
        self.lambda_prompt = float(lambda_prompt)
        self.alpha_pool = float(alpha_pool) if alpha_pool is not None else None
        self.eig_floor = float(eig_floor)
        self.n_gls_iters = int(n_gls_iters)
        self.pre_norm = str(pre_norm)
        self.calibrate = bool(calibrate)
        self.n_folds = int(n_folds)
        self.class_batch_size = max(int(class_batch_size), 1)
        self.chunk_size = int(chunk_size)

        self.n_classes_: int = 0
        self.d_: int = 0
        self.g_mean_: Optional[np.ndarray] = None
        self.g_inv_std_: Optional[np.ndarray] = None
        self.priors_: Optional[np.ndarray] = None
        self.W_pool_: Optional[np.ndarray] = None       # (d, d) fp32 pooled whitener
        self.u_proto_: Optional[np.ndarray] = None      # (C, d) fp32 whitened centroids
        self.proto_sphere_: Optional[np.ndarray] = None # (C, d) fp32 unit-norm whitened centroids
        self.tau2_c_: Optional[np.ndarray] = None       # (C,) fp64 class bulk variances in whitened frame
        self.lam_c_: Optional[np.ndarray] = None        # (C, r_eff) fp64 class subspace eigenvalues
        self.V_c_: Optional[np.ndarray] = None          # (C, d, r_eff) fp32 class orthonormal eigenvectors
        self.alpha_pool_: float = 0.1
        self.class_oas_alphas_: Optional[np.ndarray] = None
        self.best_gamma_: float = 0.5
        self.cal_mode_: str = "raw_rda"
        self.temp_cal_params_: Optional[Tuple[float, np.ndarray]] = None
        self.lr_head_clf_: Optional[object] = None
        self.blend_params_: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.best_C_lr_: float = 1.0
        self.oof_probs_: Optional[np.ndarray] = None
        self.oof_bal_acc_: float = float("nan")

    def _fit_core_from_stream(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
    ) -> None:
        """Fit shared Two-Factor Mirror whitening `W_pool_` and compact per-class low-rank covariance factors."""
        gls = _fit_streaming_gls_summary(
            chunk_iter_fn, n_classes=n_classes, d=d, n_gls_iters=self.n_gls_iters, pre_norm=self.pre_norm
        )
        self.n_classes_ = int(n_classes)
        self.d_ = int(d)
        self.g_mean_ = gls.g_mean
        self.g_inv_std_ = gls.g_inv_std
        self.priors_ = gls.priors

        # Pass A: Pooled exact orthogonal ANOVA scatter emp_P & emp_E + 4th-moment LW polynomial
        gram_P = np.zeros((d, d), dtype=np.float64)
        Zw = np.zeros((0, d), dtype=np.float32)
        if gls.n_mirror_prompts > 1:
            Zw = (gls.z_hat.astype(np.float32) - gls.z_mean[None, :]) * np.sqrt(
                gls.mirror_cnts[:, None].astype(np.float32)
            )
            gram_P = _cuda_gram(Zw, scale=1.0 / max(gls.n_total, 1))

        gram_E = np.zeros((d, d), dtype=np.float64)
        m0 = m1 = m2 = m3 = m4 = 0.0
        z_mean64 = gls.z_mean.astype(np.float64)

        for X_ch, y_ch, p_ch in chunk_iter_fn():
            Xs = _std_pre_norm(X_ch, self.g_mean_, self.g_inv_std_, self.pre_norm)
            y_arr = np.asarray(y_ch, dtype=np.int64)
            p_arr = np.asarray(p_ch, dtype=np.int64)
            R = Xs - gls.s_hat[y_arr].astype(np.float32)
            if gls.n_mirror_prompts > 0:
                slots = np.array([gls.pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                m = slots >= 0
                if m.any():
                    Zp = gls.z_hat[slots[m]].astype(np.float64)
                    Rm64 = R[m].astype(np.float64) - Zp
                    gram_E += _cuda_gram(Rm64.astype(np.float32), scale=1.0)
                    Zc = Zp - z_mean64[None, :]
                    a = np.sum(Rm64 * Rm64, axis=1)
                    b = 2.0 * np.sum(Rm64 * Zc, axis=1)
                    c_sq = np.sum(Zc * Zc, axis=1)
                    m0 += float(np.sum(a * a))
                    m1 += float(2.0 * np.sum(a * b))
                    m2 += float(np.sum(b * b + 2.0 * a * c_sq))
                    m3 += float(2.0 * np.sum(b * c_sq))
                    m4 += float(np.sum(c_sq * c_sq))
                if (~m).any():
                    Rs64 = R[~m].astype(np.float64)
                    gram_E += _cuda_gram(Rs64.astype(np.float32), scale=1.0)
                    a_s = np.sum(Rs64 * Rs64, axis=1)
                    m0 += float(np.sum(a_s * a_s))
            else:
                R64 = R.astype(np.float64)
                gram_E += _cuda_gram(R, scale=1.0)
                a_s = np.sum(R64 * R64, axis=1)
                m0 += float(np.sum(a_s * a_s))

        emp_E = gram_E / max(gls.n_total, 1)
        emp_P = gram_P if gls.n_mirror_prompts > 1 else np.zeros((d, d), dtype=np.float64)
        del gram_E, gram_P

        lam_eff = self.lambda_prompt if gls.n_mirror_prompts > 1 else 0.0
        S_raw = 0.5 * ((emp_E + lam_eff * emp_P) + (emp_E + lam_eff * emp_P).T)
        del emp_E, emp_P

        sd = np.sqrt(np.maximum(np.diag(S_raw), 1e-12))
        inv_sd = 1.0 / sd
        R_pool = (S_raw * inv_sd[:, None]) * inv_sd[None, :]
        R_pool = 0.5 * (R_pool + R_pool.T)

        if self.alpha_pool is not None:
            alpha0 = float(np.clip(self.alpha_pool, 1e-4, 0.999))
        else:
            n_eff = max(gls.n_mirror_prompts, 1) if (lam_eff >= 1.0 and gls.n_mirror_prompts >= 2) else gls.n_total
            alpha_lw = lw_shrinkage_alpha_for_lambda(
                S_raw, (m0, m1, m2, m3, m4), gls.n_total, lam_eff, n_eff=n_eff
            )
            alpha0 = float(np.clip(alpha_lw, 0.02, 0.85))
        del S_raw
        self.alpha_pool_ = alpha0

        R_a = (1.0 - alpha0) * R_pool
        R_a[np.diag_indices(d)] += alpha0 + 1e-6
        del R_pool

        evals_p, evecs_p = eigh(R_a)
        del R_a
        evals_p = np.maximum(evals_p, 1e-6)
        inv_sqrt_p = 1.0 / np.sqrt(evals_p)
        W_pool = (((evecs_p * inv_sqrt_p[None, :]) @ evecs_p.T) * inv_sd[None, :]).astype(np.float32)
        del evecs_p
        self.W_pool_ = W_pool

        u_proto = (gls.s_hat.astype(np.float32) @ W_pool.T).astype(np.float32)
        self.u_proto_ = u_proto
        self.proto_sphere_ = (
            u_proto / np.maximum(np.linalg.norm(u_proto, axis=-1, keepdims=True), 1e-8)
        ).astype(np.float32)

        # Exact test-time unseen-prompt covariance in the pooled-whitened frame: Z_uw^T Z_uw == W_pool (1.0 * Sigma_P) W_pool^T
        if len(Zw) > 0 and lam_eff > 0.0:
            Z_uw = _cuda_or_cpu_matmul(Zw, W_pool.T, chunk_size=self.chunk_size) * np.float32(
                np.sqrt(1.0 / max(gls.n_total, 1))
            )
        else:
            Z_uw = np.zeros((0, d), dtype=np.float32)
        del Zw

        # Pass B: Per-class OAS-shrunk Two-Sided KL Low-Rank + Bulk-Isotropic Factors
        r_eff = min(max(int(self.rank_c), 1), max(d - 2, 1))
        tau2_c = np.ones(n_classes, dtype=np.float64)
        lam_c = np.ones((n_classes, r_eff), dtype=np.float64)
        V_c = np.zeros((n_classes, d, r_eff), dtype=np.float32)
        oas_alphas = np.ones(n_classes, dtype=np.float64)
        class_traces = np.ones(n_classes, dtype=np.float64)

        active_classes = [c for c in range(n_classes) if gls.cls_counts[c] >= 2]
        # Decide dual vs primal per class: if max(N_c) + len(Z_uw) < d, dual collects tiny (N_c, d) matrices in 1 pass!
        max_nc = int(gls.cls_counts.max()) if len(gls.cls_counts) else 0
        use_dual_all = (max_nc + len(Z_uw)) < d

        Omega_P_primal = _cuda_gram(Z_uw, scale=1.0) if (not use_dual_all and len(Z_uw) > 0) else None
        tr_omega_p = float(np.sum(Z_uw.astype(np.float64) ** 2))

        def _extract_kl_modes(ev_all: np.ndarray, vec_fn: Callable[[np.ndarray], np.ndarray], c_idx: int) -> None:
            ev_clamped = np.maximum(ev_all, self.eig_floor)
            tot_tr = float(np.sum(ev_clamped))
            class_traces[c_idx] = tot_tr / max(d, 1)
            ref_scale = max(float(np.median(ev_clamped)), self.eig_floor)
            ratio = ev_clamped / ref_scale
            # Exact 1D Gaussian KL divergence D_KL(lam || ref) = 0.5 * (lam/ref - 1 - log(lam/ref))
            # Selects BOTH variance-inflated modes (lam >> ref) AND RLHF variance-collapsed modes (lam << ref)!
            kl_div = 0.5 * (ratio - 1.0 - np.log(ratio))
            top_idx = np.argsort(kl_div)[::-1][:r_eff]
            lam_sel = ev_clamped[top_idx]
            rem_sum = max(tot_tr - float(np.sum(lam_sel)), self.eig_floor * max(d - r_eff, 1))
            tau2 = rem_sum / max(d - r_eff, 1)
            tau2_c[c_idx] = max(tau2, self.eig_floor)
            lam_c[c_idx] = lam_sel
            V_c[c_idx] = vec_fn(top_idx).astype(np.float32)

        if use_dual_all:
            # 1-pass collection of whitened residuals per class (since sum(N_c) * d is small when max(N_c) < d!)
            res_lists: Dict[int, List[np.ndarray]] = {c: [] for c in active_classes}
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                Xs = _std_pre_norm(X_ch, self.g_mean_, self.g_inv_std_, self.pre_norm)
                y_arr = np.asarray(y_ch, dtype=np.int64)
                p_arr = np.asarray(p_ch, dtype=np.int64)
                R = Xs - gls.s_hat[y_arr].astype(np.float32)
                if gls.n_mirror_prompts > 0:
                    slots = np.array([gls.pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                    m = slots >= 0
                    if m.any():
                        R[m] -= gls.z_hat[slots[m]].astype(np.float32)
                Eu = _cuda_or_cpu_matmul(R, W_pool.T, chunk_size=self.chunk_size)
                for c in np.unique(y_arr):
                    if int(c) in res_lists:
                        res_lists[int(c)].append(Eu[y_arr == c])

            for c in active_classes:
                Ec = np.vstack(res_lists[c]) if len(res_lists[c]) > 1 else res_lists[c][0]
                del res_lists[c]
                nc = len(Ec)
                Ec = Ec - Ec.mean(axis=0, keepdims=True)
                G_ec = (Ec @ Ec.T).astype(np.float64) / max(nc, 1)
                tr_s = float(np.trace(G_ec))
                tr_s2 = float(np.sum(G_ec * G_ec))
                num_oas = (1.0 - 2.0 / d) * tr_s2 + tr_s * tr_s
                den_oas = (nc + 1.0 - 2.0 / d) * (tr_s2 - (tr_s * tr_s) / d)
                ac = 1.0 if den_oas <= 1e-12 else float(np.clip(num_oas / den_oas, 0.0, 1.0))
                oas_alphas[c] = ac
                nu_bar = tr_s / max(d, 1)
                base_shift = ac * nu_bar

                if len(Z_uw) > 0:
                    A_dual = np.vstack([
                        Ec * np.float32(np.sqrt(max(1.0 - ac, 0.0) / max(nc, 1))),
                        Z_uw,
                    ])
                else:
                    A_dual = Ec * np.float32(np.sqrt(max(1.0 - ac, 0.0) / max(nc, 1)))

                Gd = (A_dual @ A_dual.T).astype(np.float64)
                Gd = 0.5 * (Gd + Gd.T)
                ev_d, U_d = eigh(Gd)
                keep_d = ev_d > 1e-10
                ev_nz = ev_d[keep_d]
                U_nz = U_d[:, keep_d]
                m_nz = len(ev_nz)
                # Full d-spectrum of A_dual^T A_dual + base_shift * I_d:
                ev_full = np.full(d, base_shift, dtype=np.float64)
                ev_full[:m_nz] = ev_nz + base_shift

                def _dual_vecs(sel_idx: np.ndarray, _A=A_dual, _U=U_nz, _ev=ev_nz) -> np.ndarray:
                    if len(sel_idx) == 0:
                        return np.zeros((d, 0), dtype=np.float64)
                    return (_A.T.astype(np.float64) @ _U[:, sel_idx]) / np.sqrt(_ev[sel_idx])[None, :]

                # In dual mode (m_nz < d), select strictly among the m_nz observed eigenmodes;
                # any remaining slots r_obs..r_eff-1 are padded with lam == tau2 (zero Woodbury weight, exact log-det!).
                ev_clamped = np.maximum(ev_full, self.eig_floor)
                tot_tr = float(np.sum(ev_clamped))
                class_traces[c] = tot_tr / max(d, 1)
                if m_nz == 0:
                    t2 = max(tot_tr / max(d, 1), self.eig_floor)
                    tau2_c[c] = t2
                    lam_c[c, :] = t2
                else:
                    ref_scale = max(float(np.median(ev_clamped)), self.eig_floor)
                    ev_obs = ev_clamped[:m_nz]
                    ratio_obs = ev_obs / ref_scale
                    kl_obs = 0.5 * (ratio_obs - 1.0 - np.log(ratio_obs))
                    r_obs = min(r_eff, m_nz)
                    top_obs = np.argsort(kl_obs)[::-1][:r_obs]
                    lam_sel = ev_obs[top_obs]
                    rem_sum = max(tot_tr - float(np.sum(lam_sel)), self.eig_floor * max(d - r_obs, 1))
                    t2 = max(rem_sum / max(d - r_obs, 1), self.eig_floor)
                    tau2_c[c] = t2
                    lam_c[c, :r_obs] = lam_sel
                    lam_c[c, r_obs:] = t2
                    V_c[c, :, :r_obs] = _dual_vecs(top_obs).astype(np.float32)
        else:
            # Primal class-batched streaming path for large N_c >= d (e.g. N_c ~ 15,030, d = 2,560 -> < 200 MB!)
            eff_batch = 1 if d >= 4096 else self.class_batch_size
            for b0 in range(0, len(active_classes), eff_batch):
                batch_c = active_classes[b0 : b0 + eff_batch]
                grams_c = {c: np.zeros((d, d), dtype=np.float64) for c in batch_c}

                for X_ch, y_ch, p_ch in chunk_iter_fn():
                    y_arr = np.asarray(y_ch, dtype=np.int64)
                    if not np.isin(y_arr, batch_c).any():
                        continue
                    Xs = _std_pre_norm(X_ch, self.g_mean_, self.g_inv_std_, self.pre_norm)
                    p_arr = np.asarray(p_ch, dtype=np.int64)
                    R = Xs - gls.s_hat[y_arr].astype(np.float32)
                    if gls.n_mirror_prompts > 0:
                        slots = np.array([gls.pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                        m = slots >= 0
                        if m.any():
                            R[m] -= gls.z_hat[slots[m]].astype(np.float32)
                    for c in batch_c:
                        cm = y_arr == c
                        if cm.any():
                            Eu_c = _cuda_or_cpu_matmul(R[cm], W_pool.T, chunk_size=self.chunk_size)
                            grams_c[c] += _cuda_gram(Eu_c, scale=1.0)

                for c in batch_c:
                    nc = int(gls.cls_counts[c])
                    S_ec = grams_c[c] / max(nc, 1)
                    del grams_c[c]
                    ac = oas_shrinkage_alpha(S_ec, nc)
                    oas_alphas[c] = ac
                    nu_bar = float(np.trace(S_ec) / max(d, 1))
                    Om_c = (1.0 - ac) * S_ec
                    Om_c[np.diag_indices(d)] += ac * nu_bar
                    del S_ec
                    if Omega_P_primal is not None:
                        Om_c += Omega_P_primal
                    Om_c = 0.5 * (Om_c + Om_c.T)
                    ev_c, V_full = eigh(Om_c)
                    del Om_c
                    _extract_kl_modes(ev_c, lambda sel_idx, _Vf=V_full: _Vf[:, sel_idx], c)
                    del V_full

        del Omega_P_primal, Z_uw

        # Normalize per-class eigenvalues by pooled trace scale so sum_c pi_c * tr(Omega_c) / d == 1.0 (matches I_d!)
        for c in range(n_classes):
            if gls.cls_counts[c] < 2:
                class_traces[c] = 1.0 + tr_omega_p / max(d, 1)
        s_pool = max(float(np.sum(self.priors_ * class_traces)), 1e-6)
        tau2_c = np.maximum(tau2_c / s_pool, self.eig_floor)
        lam_c = np.maximum(lam_c / s_pool, self.eig_floor)

        self.tau2_c_ = tau2_c
        self.lam_c_ = lam_c
        self.V_c_ = V_c
        self.class_oas_alphas_ = oas_alphas

    def _hoist_eval_terms(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Precompute gamma-independent whitened projections on `X`:
          - `u_sq`: `(N,)` squared norm `||u||_2^2`
          - `base_mahal`: `(N, C)` homoscedastic score `u^T mu_c - 0.5 ||mu_c||^2`
          - `proj_sq`: `(N, C, r_eff)` squared class-subspace projections `(V_c^T (u - mu_c))^2`
          - `s_sphere`: `(N, C)` scaled spherical cosine `sqrt(d) * cos(u, mu_c)`
        Allows evaluating ANY `gamma in [0, 1]` in O(N * C * r_eff) scalar ops with ZERO matmuls!
        """
        assert (
            self.g_mean_ is not None
            and self.g_inv_std_ is not None
            and self.W_pool_ is not None
            and self.u_proto_ is not None
            and self.proto_sphere_ is not None
            and self.V_c_ is not None
        )
        Xs = _std_pre_norm(X, self.g_mean_, self.g_inv_std_, self.pre_norm)
        U = _cuda_or_cpu_matmul(Xs, self.W_pool_.T, chunk_size=self.chunk_size)  # (N, d)
        del Xs
        n = len(U)
        C, d, r_eff = self.V_c_.shape

        u_sq = np.einsum("ij,ij->i", U, U, dtype=np.float64)
        mu_sq = np.sum(self.u_proto_.astype(np.float64) ** 2, axis=1)  # (C,)
        u_dot_mu = (U @ self.u_proto_.T).astype(np.float64)            # (N, C)
        base_mahal = u_dot_mu - 0.5 * mu_sq[None, :]                   # == -0.5*(||u - mu_c||^2 - ||u||^2)

        u_norm = np.maximum(np.sqrt(u_sq), 1e-8)
        s_sphere = ((U @ self.proto_sphere_.T).astype(np.float64) / u_norm[:, None]) * np.sqrt(float(d))

        # Project U onto all C class bases at once: V_flat is (d, C * r_eff) -> 1 fast BLAS/CUDA GEMM!
        V_flat = np.transpose(self.V_c_, (1, 0, 2)).reshape(d, C * r_eff)
        UV = _cuda_or_cpu_matmul(U, V_flat, chunk_size=self.chunk_size).reshape(n, C, r_eff).astype(np.float64)
        muV = np.einsum("cd,cdr->cr", self.u_proto_.astype(np.float64), self.V_c_.astype(np.float64))  # (C, r_eff)
        proj_sq = (UV - muV[None, :, :]) ** 2
        return u_sq, base_mahal, proj_sq, s_sphere.astype(np.float32)

    def _scores_from_hoisted(
        self,
        hoisted: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        gamma: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute exact norm-cancelled Friedman RDA log-posterior scores `g_tilde_c(x; gamma)`:
          `g_tilde_c = -0.5 * (u - mu_c)^T Omega_c(gamma)^{-1} (u - mu_c) + 0.5 * ||u||^2 - 0.5 * log|Omega_c(gamma)| + log pi_c`
        Returns `(s_rda (N, C), s_sphere (N, C), log_rad (N, 1))` in fp32.
        """
        assert self.tau2_c_ is not None and self.lam_c_ is not None and self.priors_ is not None
        u_sq, base_mahal, proj_sq, s_sphere = hoisted
        gam = float(np.clip(gamma, 0.0, 0.999))
        C, r_eff = self.lam_c_.shape
        d = self.d_

        b_c = (1.0 - gam) + gam * self.tau2_c_            # (C,) > 0
        xi_c = (1.0 - gam) + gam * self.lam_c_            # (C, r_eff) > 0
        inv_b = 1.0 / b_c                                 # (C,)
        w_sub = (1.0 / xi_c) - inv_b[:, None]             # (C, r_eff)

        # Exact Matrix Determinant Lemma: log|Omega_c(gamma)| = (d - r_eff) * log(b_c) + sum_k log(xi_{c,k})
        logdet_c = (d - r_eff) * np.log(b_c) + np.sum(np.log(xi_c), axis=1)  # (C,)
        log_priors = np.log(np.maximum(self.priors_, 1e-12))

        # Notice: -0.5 * ||u - mu_c||^2 / b_c + 0.5 * ||u||^2 == 0.5 * (1 - 1/b_c) * ||u||^2 + base_mahal / b_c
        sub_quad = np.einsum("ncr,cr->nc", proj_sq, w_sub)
        s_rda = (
            0.5 * u_sq[:, None] * (1.0 - inv_b[None, :])
            + base_mahal * inv_b[None, :]
            - 0.5 * sub_quad
            - 0.5 * logdet_c[None, :]
            + log_priors[None, :]
        )
        log_rad = (0.5 * np.log(np.maximum(u_sq, 1e-12) / max(float(d), 1.0)))[:, None]
        return s_rda.astype(np.float32), s_sphere, log_rad.astype(np.float32)

    def scores_rda(self, X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        """Exact norm-cancelled RDA quadratic + log-determinant + log-prior score matrix `(N, C)`."""
        gam = self.best_gamma_ if gamma is None else float(gamma)
        s_rda, _, _ = self._scores_from_hoisted(self._hoist_eval_terms(X), gam)
        return s_rda

    def joint_score_features(self, X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        """Compact `(2*C + 1)` score block `[s_rda (C), s_sphere (C), log_rad (1)]` for `fit_calibrated_score_head`."""
        gam = self.best_gamma_ if gamma is None else float(gamma)
        s_rda, s_sph, log_rad = self._scores_from_hoisted(self._hoist_eval_terms(X), gam)
        return np.hstack([s_rda, s_sph, log_rad]).astype(np.float32)

    def _fit_leakfree_calibrator(
        self,
        s_rda_cal: np.ndarray,
        s_sph_cal: np.ndarray,
        log_rad_cal: np.ndarray,
        y_cal: np.ndarray,
        p_cal: np.ndarray,
    ) -> None:
        """
        Compare 4 leak-free calibration heads strictly on inner prompt-grouped OOF (`inner_prompt_folds`):
          1. Exact plug-in Bayes softmax `softmax(s_rda)`
          2. Low-DOF `(1 + C)` temperature+bias calibrator `fit_temperature_softmax_calibrator(s_rda)`
          3. Full `(2*C + 1)` -> `C` calibrated score head `fit_calibrated_score_head([s_rda, s_sph, log_rad])`
          4. Leak-free OOF temperature blend `fit_oof_temperature_blend([oof_temp, oof_lr])`
        Automatically picks highest inner-OOF Balanced Accuracy (zero small-N overfitting, full large-N flexibility!).
        """
        from .lda_basis import make_scaled_logreg

        # 1. Raw Bayes plug-in
        lg_raw = s_rda_cal.astype(np.float64) - s_rda_cal.max(axis=-1, keepdims=True)
        ex_raw = np.exp(lg_raw)
        oof_raw = (ex_raw / ex_raw.sum(axis=-1, keepdims=True)).astype(np.float32)
        bal_raw = float(balanced_accuracy_score(y_cal, oof_raw.argmax(axis=-1)))

        if not self.calibrate or len(y_cal) < max(3 * self.n_classes_, 24) or len(np.unique(p_cal)) < 3:
            self.cal_mode_ = "raw_rda"
            self.oof_probs_ = oof_raw
            self.oof_bal_acc_ = bal_raw
            return

        # 2. Low-DOF (1 + C) temperature+bias softmax on s_rda
        oof_temp, _, sc_t, b_t = fit_temperature_softmax_calibrator(s_rda_cal, y_cal, p_cal, [])
        bal_temp = float(balanced_accuracy_score(y_cal, oof_temp.argmax(axis=-1)))
        self.temp_cal_params_ = (float(sc_t), b_t.astype(np.float64))

        # 3. Full `fit_calibrated_score_head` on compact `[s_rda, s_sph, log_rad]`
        F_cal = np.hstack([s_rda_cal, s_sph_cal, log_rad_cal]).astype(np.float32)
        oof_lr, _, best_c = fit_calibrated_score_head(F_cal, y_cal, p_cal, [])
        bal_lr = float(balanced_accuracy_score(y_cal, oof_lr.argmax(axis=-1)))
        self.best_C_lr_ = float(best_c)
        self.lr_head_clf_ = make_scaled_logreg(C=best_c, max_iter=400, tol=2e-3).fit(F_cal, y_cal)

        # 4. Leak-free OOF temperature blend of low-DOF Bayes + full score head
        w_bl, t_bl, (oof_bl,) = fit_oof_temperature_blend([oof_temp, oof_lr], y_cal, [[oof_temp, oof_lr]], l2_reg=1e-2)
        bal_bl = float(balanced_accuracy_score(y_cal, oof_bl.argmax(axis=-1)))
        self.blend_params_ = (w_bl.astype(np.float64), t_bl.astype(np.float64))

        candidates = [
            (bal_temp, "temp_rda", oof_temp),
            (bal_bl, "blend_temp_lr", oof_bl),
            (bal_lr, "lr_joint", oof_lr),
            (bal_raw, "raw_rda", oof_raw),
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        self.oof_bal_acc_, self.cal_mode_, self.oof_probs_ = candidates[0]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        prompt_ids: Optional[np.ndarray] = None,
        n_classes: Optional[int] = None,
        X_cal: Optional[np.ndarray] = None,
        y_cal: Optional[np.ndarray] = None,
        prompt_ids_cal: Optional[np.ndarray] = None,
        pre_norm: Optional[str] = None,
    ) -> "LowRankHeteroscedasticPLDA":
        """
        Fit `LowRankHeteroscedasticPLDA` on `(X, y, prompt_ids)`.
        - If `X_cal` is supplied (e.g. `X = 270k pool`, `X_cal = tr55`): selects `gamma*` and calibrates on `X_cal`
          strictly via prompt-grouped folds (`inner_prompt_folds`).
        - If `X_cal` is None: selects `gamma*` and generates leak-free OOF calibration scores via prompt-grouped CV
          inside `X` (or `StratifiedKFold` when `prompt_ids` is None/singleton), then refits factors on full `X`.
        """
        if pre_norm is not None:
            self.pre_norm = str(pre_norm)
        y_arr = np.asarray(y, dtype=np.int64)
        n_c = int(n_classes) if n_classes is not None else int(y_arr.max() + 1)
        n, d = X.shape

        gam_candidates = (self.gamma,) if self.gamma is not None else self.gamma_grid

        if X_cal is not None:
            assert y_cal is not None
            y_cal_arr = np.asarray(y_cal, dtype=np.int64)
            p_cal_arr = np.arange(len(y_cal_arr), dtype=np.int64) if prompt_ids_cal is None else np.asarray(prompt_ids_cal)
            stream_fn = _make_array_chunk_iter(X, y_arr, prompt_ids, chunk_size=self.chunk_size)
            self._fit_core_from_stream(stream_fn, n_classes=n_c, d=d)
            hoisted_cal = self._hoist_eval_terms(X_cal)

            best_g, best_bal, best_pack = gam_candidates[0], -1.0, None
            for gam in gam_candidates:
                sr, ss, lr = self._scores_from_hoisted(hoisted_cal, gam)
                bal = float(balanced_accuracy_score(y_cal_arr, sr.argmax(axis=-1)))
                if bal > best_bal:
                    best_bal, best_g, best_pack = bal, float(gam), (sr, ss, lr)
            assert best_pack is not None
            self.best_gamma_ = best_g
            self._fit_leakfree_calibrator(best_pack[0], best_pack[1], best_pack[2], y_cal_arr, p_cal_arr)
            return self

        # Standalone mode (X_cal is None)
        if len(gam_candidates) == 1 and not self.calibrate:
            self.best_gamma_ = float(gam_candidates[0])
            stream_fn = _make_array_chunk_iter(X, y_arr, prompt_ids, chunk_size=self.chunk_size)
            self._fit_core_from_stream(stream_fn, n_classes=n_c, d=d)
            self.cal_mode_ = "raw_rda"
            return self

        # Build prompt-disjoint CV splits (or StratifiedKFold when prompts are absent / 1-per-row)
        has_grouped_prompts = False
        if prompt_ids is not None:
            p_arr = np.asarray(prompt_ids)
            n_uniq_p = len(np.unique(p_arr))
            has_grouped_prompts = (n_uniq_p >= 3) and (n_uniq_p < n)
        else:
            p_arr = np.arange(n, dtype=np.int64)

        if n <= 30_000:
            if has_grouped_prompts:
                folds = inner_prompt_folds(p_arr, n_splits=self.n_folds)
            else:
                k_f = min(self.n_folds, max(2, int(np.bincount(y_arr, minlength=n_c).min())))
                skf = StratifiedKFold(n_splits=k_f, shuffle=True, random_state=42)
                folds = list(skf.split(np.zeros(n, dtype=np.int8), y_arr))

            oof_rda_by_g = {float(g): np.zeros((n, n_c), dtype=np.float32) for g in gam_candidates}
            oof_sph = np.zeros((n, n_c), dtype=np.float32)
            oof_rad = np.zeros((n, 1), dtype=np.float32)

            for itr, iva in folds:
                fold_model = LowRankHeteroscedasticPLDA(
                    rank_c=self.rank_c,
                    gamma=0.5,
                    lambda_prompt=self.lambda_prompt,
                    alpha_pool=self.alpha_pool,
                    eig_floor=self.eig_floor,
                    n_gls_iters=self.n_gls_iters,
                    pre_norm=self.pre_norm,
                    calibrate=False,
                    class_batch_size=self.class_batch_size,
                    chunk_size=self.chunk_size,
                )
                p_itr = p_arr[itr] if has_grouped_prompts else None
                fold_stream = _make_array_chunk_iter(X[itr], y_arr[itr], p_itr, chunk_size=self.chunk_size)
                fold_model._fit_core_from_stream(fold_stream, n_classes=n_c, d=d)
                h_va = fold_model._hoist_eval_terms(X[iva])
                for idx_g, gam in enumerate(gam_candidates):
                    sr_f, ss_f, lr_f = fold_model._scores_from_hoisted(h_va, float(gam))
                    oof_rda_by_g[float(gam)][iva] = sr_f
                    if idx_g == 0:
                        oof_sph[iva] = ss_f
                        oof_rad[iva] = lr_f
                del fold_model

            best_g = float(gam_candidates[0])
            best_bal = -1.0
            for gam in gam_candidates:
                bal = float(balanced_accuracy_score(y_arr, oof_rda_by_g[float(gam)].argmax(axis=-1)))
                if bal > best_bal:
                    best_bal = bal
                    best_g = float(gam)

            # Refit full factors on all of X
            full_stream = _make_array_chunk_iter(X, y_arr, p_arr if has_grouped_prompts else None, chunk_size=self.chunk_size)
            self._fit_core_from_stream(full_stream, n_classes=n_c, d=d)
            self.best_gamma_ = best_g
            self._fit_leakfree_calibrator(oof_rda_by_g[best_g], oof_sph, oof_rad, y_arr, p_arr)
            return self

        # Ultra-large standalone pool (>30k rows with no separate X_cal): 1 prompt-disjoint 80/20 calibration split + full refit
        if has_grouped_prompts:
            folds_big = inner_prompt_folds(p_arr, n_splits=max(self.n_folds, 5))
            itr, iva = folds_big[0]
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            itr, iva = next(skf.split(np.zeros(n, dtype=np.int8), y_arr))

        self.fit(
            X[itr],
            y_arr[itr],
            prompt_ids=p_arr[itr] if has_grouped_prompts else None,
            n_classes=n_c,
            X_cal=X[iva],
            y_cal=y_arr[iva],
            prompt_ids_cal=p_arr[iva],
        )
        chosen_g = self.best_gamma_
        full_stream = _make_array_chunk_iter(X, y_arr, p_arr if has_grouped_prompts else None, chunk_size=self.chunk_size)
        self._fit_core_from_stream(full_stream, n_classes=n_c, d=d)
        self.best_gamma_ = chosen_g
        return self

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
        X_cal: Optional[np.ndarray] = None,
        y_cal: Optional[np.ndarray] = None,
        prompt_ids_cal: Optional[np.ndarray] = None,
        pre_norm: Optional[str] = None,
    ) -> "LowRankHeteroscedasticPLDA":
        """Pure shard-streaming fit for `N = 270,528, d = 2,560..5,120` (< 2.0 GB peak RAM) + prompt-grouped OOF calibration on `X_cal`."""
        if pre_norm is not None:
            self.pre_norm = str(pre_norm)
        self._fit_core_from_stream(chunk_iter_fn, n_classes=int(n_classes), d=int(d))
        gam_candidates = (self.gamma,) if self.gamma is not None else self.gamma_grid

        if X_cal is not None and y_cal is not None:
            y_cal_arr = np.asarray(y_cal, dtype=np.int64)
            p_cal_arr = np.arange(len(y_cal_arr), dtype=np.int64) if prompt_ids_cal is None else np.asarray(prompt_ids_cal)
            hoisted_cal = self._hoist_eval_terms(X_cal)
            best_g, best_bal, best_pack = float(gam_candidates[0]), -1.0, None
            for gam in gam_candidates:
                sr, ss, lr = self._scores_from_hoisted(hoisted_cal, float(gam))
                bal = float(balanced_accuracy_score(y_cal_arr, sr.argmax(axis=-1)))
                if bal > best_bal:
                    best_bal, best_g, best_pack = bal, float(gam), (sr, ss, lr)
            assert best_pack is not None
            self.best_gamma_ = best_g
            self._fit_leakfree_calibrator(best_pack[0], best_pack[1], best_pack[2], y_cal_arr, p_cal_arr)
        else:
            self.best_gamma_ = float(gam_candidates[-1]) if self.gamma is None else float(self.gamma)
            self.cal_mode_ = "raw_rda"
        return self

    def predict_proba(self, X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        """Predict calibrated `C`-class posterior probabilities `(N, C)` in fp32 summing strictly to 1."""
        gam = self.best_gamma_ if gamma is None else float(gamma)
        s_rda, s_sph, log_rad = self._scores_from_hoisted(self._hoist_eval_terms(X), gam)

        def _softmax_rows(lg_in: np.ndarray) -> np.ndarray:
            lg = lg_in.astype(np.float64) - lg_in.max(axis=-1, keepdims=True)
            ex = np.exp(lg)
            return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

        if gamma is not None and abs(gam - self.best_gamma_) > 1e-9:
            return _softmax_rows(s_rda)

        if self.cal_mode_ == "temp_rda" and self.temp_cal_params_ is not None:
            sc, b = self.temp_cal_params_
            return _softmax_rows(sc * s_rda.astype(np.float64) + b[None, :])

        if self.cal_mode_ == "lr_joint" and self.lr_head_clf_ is not None:
            F = np.hstack([s_rda, s_sph, log_rad]).astype(np.float32)
            p_out = np.zeros((len(F), self.n_classes_), dtype=np.float32)
            p_out[:, self.lr_head_clf_.classes_] = self.lr_head_clf_.predict_proba(F)
            return p_out

        if self.cal_mode_ == "blend_temp_lr" and self.temp_cal_params_ is not None and self.lr_head_clf_ is not None and self.blend_params_ is not None:
            sc, b = self.temp_cal_params_
            p_t = _softmax_rows(sc * s_rda.astype(np.float64) + b[None, :])
            F = np.hstack([s_rda, s_sph, log_rad]).astype(np.float32)
            p_lr = np.zeros((len(F), self.n_classes_), dtype=np.float32)
            p_lr[:, self.lr_head_clf_.classes_] = self.lr_head_clf_.predict_proba(F)
            w, T = self.blend_params_
            lg = (float(w[0]) / float(T[0])) * np.log(np.clip(p_t, 1e-7, 1.0)) + (
                float(w[1]) / float(T[1])
            ) * np.log(np.clip(p_lr, 1e-7, 1.0))
            return _softmax_rows(lg)

        return _softmax_rows(s_rda)

    def predict(self, X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        return self.predict_proba(X, gamma=gamma).argmax(axis=-1).astype(np.int64)


def fit_and_eval_oblique_heteroscedastic_layer(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    X_va: Optional[np.ndarray],
    X_te: Optional[np.ndarray],
    n_classes: int,
    k_topic: int = 128,
    rank_c: int = 48,
    lambda_prompt: float = 2.0,
    pre_norm: str = "spow75_l2",
    classes: Optional[Sequence[str]] = None,
) -> Dict:
    """
    Production `270,528`-scale layer pipeline (drop-in companion to `fit_and_eval_vox_plda_layer`):
      1. Fits voice-guarded oblique topic eraser `ObliqueSignalAlongTopicProjector(variant="voice_guarded_leace")`
         on the streaming pool, stripping `k_topic` oblique prompt directions while keeping `E H = H` & full-rank `W`!
      2. Streams oblique-cleaned shards directly into `LowRankHeteroscedasticPLDA` (`rank_c=48`) and calibrates
         strictly via prompt-grouped 5-fold OOF on `X_tr` (`tr55 = 1,457`, ZERO `va25`/`te20` label access!).
    """
    d = int(X_tr.shape[1])
    oblique = ObliqueSignalAlongTopicProjector(
        k_topic=k_topic,
        variant="voice_guarded_leace",
        pre_norm=pre_norm,
    ).fit_streaming(chunk_iter_fn, n_classes=n_classes, d=d, classes=classes)

    def _oblique_stream() -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        for X_ch, y_ch, p_ch in chunk_iter_fn():
            yield oblique.transform(X_ch), y_ch, p_ch

    X_tr_obl = oblique.transform(X_tr)
    het_plda = LowRankHeteroscedasticPLDA(
        rank_c=rank_c,
        lambda_prompt=lambda_prompt,
        pre_norm="none",  # `oblique.transform` already applied `pre_norm`!
        calibrate=True,
    ).fit_streaming(
        _oblique_stream,
        n_classes=n_classes,
        d=d,
        X_cal=X_tr_obl,
        y_cal=y_tr,
        prompt_ids_cal=prompt_ids_tr,
    )

    p_va = het_plda.predict_proba(oblique.transform(X_va)) if X_va is not None else None
    p_te = het_plda.predict_proba(oblique.transform(X_te)) if X_te is not None else None
    return {
        "oblique_projector": oblique,
        "het_plda": het_plda,
        "best_gamma": het_plda.best_gamma_,
        "cal_mode": het_plda.cal_mode_,
        "oof_tr": het_plda.oof_probs_,
        "oof_bal_acc": het_plda.oof_bal_acc_,
        "p_va": p_va,
        "p_te": p_te,
        "oblique_diagnostics": oblique.diagnostics_,
    }


def _run_self_check() -> Dict[str, float]:
    """Local deterministic verification of oblique invariants, synthetic oblique uplift, and heteroscedastic uplift."""
    from .lda_basis import fit_exact_lw_lda, lda_scores
    from .topic_alignment import TopicSubspaceStripper

    rng = np.random.default_rng(42)

    # 1. Oblique overlap benchmark (`cos(topic, voice) = 0.45`, 18 classes across 6 labs):
    #    Verify `||E S|| < 1e-6`, `||E H - H|| < 1e-6`, `||E^2 - E|| < 1e-6`, voice centroid preservation,
    #    AND classification uplift over BOTH Generalized-Rayleigh & PCA orthogonal topic stripping!
    C1, d1, k_top = 18, 128, 16
    Q_all, _ = np.linalg.qr(rng.normal(size=(d1, k_top + C1)))
    S_true = Q_all[:, :k_top]             # (d1, k_top) orthonormal true prompt subspace
    U_perp = Q_all[:, k_top : k_top + C1] # (d1, C1) strictly orthogonal to S_true

    cos_target = 0.45
    sin_target = float(np.sqrt(1.0 - cos_target ** 2))
    H_true = np.hstack([cos_target * S_true, np.zeros((d1, C1 - k_top))]) + sin_target * U_perp
    V_voice = (rng.normal(scale=1.8, size=(C1, C1)) @ H_true.T) / np.sqrt(C1)
    V_voice -= V_voice.mean(axis=0, keepdims=True)

    def _gen_oblique_split(n_prompts: int, p_ofs: int):
        Xs, ys, ps = [], [], []
        for p in range(n_prompts):
            a_p = rng.normal(scale=5.0, size=k_top)
            z_p = a_p @ S_true.T
            for c in range(C1):
                eps = rng.normal(scale=0.45, size=d1)
                Xs.append(z_p + V_voice[c] + eps)
                ys.append(c)
                ps.append(p_ofs + p)
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_pool1, y_pool1, p_pool1 = _gen_oblique_split(180, 0)
    X_tr1, y_tr1, p_tr1 = _gen_oblique_split(16, 1000)
    X_te1, y_te1, _ = _gen_oblique_split(60, 2000)

    obl_proj = ObliqueSignalAlongTopicProjector(
        k_topic=k_top, variant="signal_along_topic", pre_norm="none"
    ).fit(X_pool1, y_pool1, p_pool1, n_classes=C1)

    E_mat = obl_proj.operator_matrix()
    norm_es = float(np.linalg.norm(E_mat @ obl_proj.S_))
    norm_eh = float(np.linalg.norm(E_mat @ obl_proj.H_ - obl_proj.H_))
    norm_idem = float(np.linalg.norm(E_mat @ E_mat - E_mat))
    norm_es_true = float(np.linalg.norm(E_mat @ S_true))

    # Compare voice centroid preservation & classification accuracy vs:
    #   (a) Generalized-Rayleigh orthogonal `TopicSubspaceStripper`
    #   (b) Pure PCA orthogonal projector `I - S S^T`
    orth_rayleigh = TopicSubspaceStripper(voice_reg=0.05, max_k=32).fit(
        X_pool1, y_pool1, p_pool1, n_classes=C1, k_strip=k_top, pre_norm="none"
    )
    P_pca_orth = np.eye(d1) - obl_proj.S_ @ obl_proj.S_.T

    gls_cent_err_obl = float(
        np.linalg.norm(obl_proj.s_hat_raw_ @ E_mat.T - obl_proj.s_hat_raw_) / np.linalg.norm(obl_proj.s_hat_raw_)
    )
    cent_err_obl = float(np.linalg.norm(V_voice @ E_mat.T - V_voice) / np.linalg.norm(V_voice))
    cent_err_orth = float(np.linalg.norm(V_voice @ P_pca_orth.T - V_voice) / np.linalg.norm(V_voice))

    Xtr_obl, Xte_obl = obl_proj.transform(X_tr1), obl_proj.transform(X_te1)
    Xtr_ray, Xte_ray = orth_rayleigh.transform(X_tr1), orth_rayleigh.transform(X_te1)
    Xtr_pca = ((X_tr1 - X_pool1.mean(0)) @ P_pca_orth.T).astype(np.float32)
    Xte_pca = ((X_te1 - X_pool1.mean(0)) @ P_pca_orth.T).astype(np.float32)

    lda_obl = fit_exact_lw_lda(Xtr_obl, y_tr1, C1)
    lda_ray = fit_exact_lw_lda(Xtr_ray, y_tr1, C1)
    lda_pca = fit_exact_lw_lda(Xtr_pca, y_tr1, C1)

    bal_obl = float(balanced_accuracy_score(y_te1, lda_scores(Xte_obl, lda_obl).argmax(-1)))
    bal_ray = float(balanced_accuracy_score(y_te1, lda_scores(Xte_ray, lda_ray).argmax(-1)))
    bal_pca = float(balanced_accuracy_score(y_te1, lda_scores(Xte_pca, lda_pca).argmax(-1)))

    # 2. Heteroscedastic RLHF Variance-Collapse Benchmark:
    #    12 classes across 4 labs where intra-lab siblings have close centroids and distinct
    #    bulk RLHF variance scales & rank-8 collapsed/inflated subspaces!
    from .vox_plda import SphericalMirrorPLDA, fit_two_factor_mirror_model_streaming

    C2, d2, r_sub = 12, 64, 8
    lab_centers = rng.normal(scale=0.60, size=(4, d2))
    mu2 = lab_centers[np.arange(C2) // 3] + rng.normal(scale=0.12, size=(C2, d2))
    bulk_scales = np.array([1.35, 1.00, 0.55] * 4, dtype=np.float64)
    cls_bases = []
    cls_eigs = []
    for c in range(C2):
        Qc, _ = np.linalg.qr(rng.normal(size=(d2, r_sub)))
        cls_bases.append(Qc)
        eigs_c = np.concatenate([
            np.full(r_sub // 2, bulk_scales[c] * 4.5),
            np.full(r_sub - r_sub // 2, bulk_scales[c] * 0.08),
        ])
        cls_eigs.append(eigs_c)

    B_p2, _ = np.linalg.qr(rng.normal(size=(d2, 6)))

    def _gen_het_split(n_prompts: int, p_ofs: int):
        Xs, ys, ps = [], [], []
        for p in range(n_prompts):
            zp = rng.normal(scale=2.8, size=6) @ B_p2.T
            for c in range(C2):
                z_base = rng.normal(scale=np.sqrt(bulk_scales[c]), size=d2)
                Qc = cls_bases[c]
                z_base = z_base - (z_base @ Qc) @ Qc.T + (rng.normal(size=r_sub) * np.sqrt(cls_eigs[c])) @ Qc.T
                Xs.append(zp + mu2[c] + z_base)
                ys.append(c)
                ps.append(p_ofs + p)
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_pool2, y_pool2, p_pool2 = _gen_het_split(160, 0)
    X_cal2, y_cal2, p_cal2 = _gen_het_split(35, 1000)
    X_te2, y_te2, _ = _gen_het_split(50, 2000)

    # Baseline A: Homoscedastic LW-LDA (+ OOF score calibration)
    lda_hom = fit_exact_lw_lda(np.vstack([X_pool2, X_cal2]), np.concatenate([y_pool2, y_cal2]), C2)
    _, (pte_lda,), _ = fit_calibrated_score_head(
        lda_scores(X_cal2, lda_hom), y_cal2, p_cal2, [lda_scores(X_te2, lda_hom)]
    )
    bal_hom_lda = float(balanced_accuracy_score(y_te2, pte_lda.argmax(-1)))

    # Baseline B: Homoscedastic Two-Factor SphericalMirrorPLDA (+ OOF score calibration)
    tf_hom = fit_two_factor_mirror_model_streaming(lambda: [(X_pool2, y_pool2, p_pool2)], n_classes=C2, p=d2)
    hom_plda = SphericalMirrorPLDA(tf_hom, lambda_prompt=3.0)
    _, (pte_hom_plda,), _ = fit_calibrated_score_head(
        hom_plda.joint_score_features(X_cal2), y_cal2, p_cal2, [hom_plda.joint_score_features(X_te2)]
    )
    bal_hom_plda = float(balanced_accuracy_score(y_te2, pte_hom_plda.argmax(-1)))

    # Proposed: LowRankHeteroscedasticPLDA (sweeping gamma via prompt-grouped OOF!)
    het_plda = LowRankHeteroscedasticPLDA(
        rank_c=16, lambda_prompt=3.0, calibrate=True
    ).fit(X_pool2, y_pool2, p_pool2, n_classes=C2, X_cal=X_cal2, y_cal=y_cal2, prompt_ids_cal=p_cal2)
    bal_het_plda = float(balanced_accuracy_score(y_te2, het_plda.predict(X_te2)))

    # Verify exact Woodbury inverse & Matrix Determinant Lemma log-det against explicit dense d x d slogdet/inv!
    gam_chk = float(het_plda.best_gamma_)
    Xs_chk = _std_pre_norm(X_te2[:12], het_plda.g_mean_, het_plda.g_inv_std_, het_plda.pre_norm)
    U_chk = Xs_chk @ het_plda.W_pool_.T
    u_sq_chk = np.sum(U_chk.astype(np.float64) ** 2, axis=1)
    s_dense = np.zeros((len(U_chk), C2), dtype=np.float64)
    for c in range(C2):
        bc = (1.0 - gam_chk) + gam_chk * float(het_plda.tau2_c_[c])
        xic = (1.0 - gam_chk) + gam_chk * het_plda.lam_c_[c]
        Vc64 = het_plda.V_c_[c].astype(np.float64)
        Om_dense = bc * np.eye(d2, dtype=np.float64) + (Vc64 * (xic - bc)[None, :]) @ Vc64.T
        sgn, ld_dense = np.linalg.slogdet(Om_dense)
        assert sgn > 0
        diff_u = U_chk.astype(np.float64) - het_plda.u_proto_[c].astype(np.float64)[None, :]
        quad_dense = np.einsum("ij,jk,ik->i", diff_u, np.linalg.inv(Om_dense), diff_u)
        s_dense[:, c] = -0.5 * quad_dense + 0.5 * u_sq_chk - 0.5 * ld_dense + np.log(het_plda.priors_[c])
    s_woodbury = het_plda.scores_rda(X_te2[:12], gamma=gam_chk).astype(np.float64)
    woodbury_max_err = float(np.max(np.abs(s_woodbury - s_dense)))

    assert norm_es < 1e-6, f"Expected ||E S|| < 1e-6, got {norm_es}"
    assert norm_eh < 1e-5, f"Expected ||E H - H|| < 1e-5, got {norm_eh}"
    assert norm_idem < 1e-5, f"Expected ||E^2 - E|| < 1e-5, got {norm_idem}"
    assert gls_cent_err_obl < 1e-6, f"Expected GLS centroid preservation < 1e-6, got {gls_cent_err_obl}"
    assert cent_err_obl < 0.25 and cent_err_obl < 0.5 * cent_err_orth
    assert bal_obl > bal_ray + 0.10 and bal_obl > bal_pca + 0.04
    assert bal_het_plda > max(bal_hom_lda, bal_hom_plda) + 0.08
    assert woodbury_max_err < 1e-4, f"Woodbury/Matrix-Det mismatch: {woodbury_max_err}"

    return {
        "norm_ES": norm_es,
        "norm_ES_true": norm_es_true,
        "norm_EH_minus_H": norm_eh,
        "norm_E2_minus_E": norm_idem,
        "gls_cent_err_oblique": gls_cent_err_obl,
        "true_cent_err_oblique": cent_err_obl,
        "true_cent_err_orth_pca": cent_err_orth,
        "bal_oblique": bal_obl,
        "bal_orth_rayleigh": bal_ray,
        "bal_orth_pca": bal_pca,
        "bal_hom_lda": bal_hom_lda,
        "bal_hom_plda": bal_hom_plda,
        "bal_het_plda": bal_het_plda,
        "het_best_gamma": het_plda.best_gamma_,
        "het_cal_mode": het_plda.cal_mode_,
        "woodbury_slogdet_max_err": woodbury_max_err,
    }


if __name__ == "__main__":
    import json
    import time

    t0 = time.time()
    metrics = _run_self_check()
    metrics["elapsed_sec"] = round(time.time() - t0, 3)
    print("[oblique_discriminant self-check PASSED]")
    print(json.dumps(metrics, indent=2))
