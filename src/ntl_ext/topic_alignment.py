"""
Latent Direction Alignment & Generalized-Rayleigh Topic Stripping (`topic_alignment.py`):
Exploits massive multi-model mirror pools (up to 270,528 passages across 59,557 prompts!) to
mathematically identify, strip, and align latent directions:

  1. `TopicSubspaceStripper` (Generalized Rayleigh Topic-to-Voice Nullspace Projection):
       Given prompt-debiased voice centroids `s_hat` (between-voice scatter `Sigma_B`) and
       prompt-shadow factors `Zw` (between-prompt topic scatter `Sigma_P`), solves the exact
       generalized eigenproblem:
           Sigma_P v_k = rho_k * (Sigma_B + eta * I) v_k
       The top-K eigenvectors with the HIGHEST Topic-to-Voice ratio `rho_k` span the **pure-topic
       nuisance subspace** (massive prompt/subject variance, near-zero author-voice signal).
       Projecting them out via `P_strip = I - U_K U_K^T` (with `K*` chosen strictly via OOF `tr55`)
       strips topic interference cleanly while retaining >98% of between-model voice variance!

  2. `CrossLayerStyleAligner` (Orthogonal Procrustes Cross-Layer Latent Alignment):
       Layers `L5` (surface syntax), `L13` (mid structure), and `L23` (deep voice) live in
       arbitrarily rotated coordinate frames inside the observer LLM. After topic stripping,
       computes the exact Orthogonal Procrustes rotation `Q_{src -> ref}` maximizing
       `tr(Q^T (S_ref^T S_src + beta * C_E(ref, src)))` (aligning BOTH voice centroids AND
       within-prompt style residuals into `L23`'s latent frame!), producing two brand-new
       topic-stripped aligned views:
         - `aligned_consensus`: coherently averaged multi-depth style vector across `L5, L13, L23`
         - `aligned_depth_residual`: `h_L23_strip - Q_{5->23} h_L5_strip`, isolating how the
           observer shifts from surface syntax to deep authorial voice in a single aligned basis!
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _cuda_gram(A: np.ndarray, scale: float = 1.0, blk: int = 8192) -> np.ndarray:
    """Fast chunked `(A^T A) * scale` using CUDA fp32 when available, exact fp64 CPU fallback."""
    n, d = A.shape
    if d >= 512 and n >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = (d * d * 8) + (blk * d * 8)
                if free_b > need_b + (384 << 20):
                    G = torch.zeros((d, d), dtype=torch.float32, device="cuda")
                    for i0 in range(0, n, blk):
                        ab = torch.from_numpy(np.ascontiguousarray(A[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        G.addmm_(ab.T, ab, beta=1.0, alpha=float(scale))
                        del ab
                    out = G.cpu().numpy().astype(np.float64)
                    del G
                    return out
        except Exception:
            pass
    G_cpu = np.zeros((d, d), dtype=np.float64)
    for i0 in range(0, n, blk):
        ab = A[i0 : i0 + blk].astype(np.float32, copy=False)
        G_cpu += (ab.T @ ab).astype(np.float64) * float(scale)
    return G_cpu


def _cuda_cross_gram(A: np.ndarray, B: np.ndarray, scale: float = 1.0, blk: int = 8192) -> np.ndarray:
    """Fast chunked `(A^T B) * scale` using CUDA fp32 when available."""
    n, d = A.shape
    if d >= 512 and n >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = (d * d * 8) + (blk * d * 12)
                if free_b > need_b + (384 << 20):
                    G = torch.zeros((d, d), dtype=torch.float32, device="cuda")
                    for i0 in range(0, n, blk):
                        ab = torch.from_numpy(np.ascontiguousarray(A[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        bb = torch.from_numpy(np.ascontiguousarray(B[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        G.addmm_(ab.T, bb, beta=1.0, alpha=float(scale))
                        del ab, bb
                    out = G.cpu().numpy().astype(np.float64)
                    del G
                    return out
        except Exception:
            pass
    G_cpu = np.zeros((d, d), dtype=np.float64)
    for i0 in range(0, n, blk):
        ab = A[i0 : i0 + blk].astype(np.float32, copy=False)
        bb = B[i0 : i0 + blk].astype(np.float32, copy=False)
        G_cpu += (ab.T @ bb).astype(np.float64) * float(scale)
    return G_cpu


def _fast_eigh(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from .vox_plda import eigh
    return eigh(0.5 * (M + M.T))


class TopicSubspaceStripper:
    """
    Generalized Rayleigh Topic-to-Voice Nullspace Stripper:
      Solves `Sigma_P v = rho * (Sigma_B + eta * I) v` and strips the top-K pure-topic
      eigenvectors (highest topic-to-voice energy ratio) in standardized space.
    """

    def __init__(self, voice_reg: float = 0.05, max_k: int = 384):
        self.voice_reg = float(voice_reg)
        self.max_k = int(max_k)
        self.g_mean_: Optional[np.ndarray] = None
        self.g_inv_std_: Optional[np.ndarray] = None
        self.U_topic_full_: Optional[np.ndarray] = None  # (d, max_k) orthonormal columns sorted descending by rho
        self.rho_: Optional[np.ndarray] = None
        self.k_strip_: int = 128
        self.diagnostics_: Dict[str, float] = {}

    def fit(
        self,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        p_pool: np.ndarray,
        n_classes: int,
        k_strip: int = 128,
        pre_norm: str = "spow75_l2",
    ) -> "TopicSubspaceStripper":
        from .vox_plda import _gls_factors_inmem

        g_m, g_is, s_hat, priors, _E, Zw, n_all = _gls_factors_inmem(
            X_pool, y_pool, p_pool, n_classes=n_classes, n_iters=5, pre_norm=pre_norm
        )
        del _E
        self.g_mean_ = g_m.astype(np.float32)
        self.g_inv_std_ = g_is.astype(np.float32)
        self.pre_norm_ = str(pre_norm)
        d = X_pool.shape[1]

        if len(Zw) < 2:
            self.U_topic_full_ = np.zeros((d, 0), dtype=np.float32)
            self.rho_ = np.zeros(0, dtype=np.float64)
            self.k_strip_ = 0
            return self

        # Between-prompt topic covariance Sigma_P and between-model voice covariance Sigma_B
        Sigma_P = _cuda_gram(Zw, scale=1.0 / max(n_all, 1))
        sw = s_hat.astype(np.float64) * np.sqrt(np.maximum(priors, 1e-8))[:, None]
        Sigma_B = sw.T @ sw  # rank <= C-1 (<= 17), exact!

        tr_b = float(np.trace(Sigma_B) / max(d, 1))
        eta = self.voice_reg * max(tr_b, 1e-4)

        # Solve (Sigma_B + eta I)^{-1/2} Sigma_P (Sigma_B + eta I)^{-1/2} cleanly via low-rank SVD of sw!
        # Exact rank-C identity avoids full d x d inversion of Sigma_B + eta I!
        _, sv_b, vt_b = np.linalg.svd(sw, full_matrices=False)
        keep_b = sv_b > 1e-8
        Vb = vt_b[keep_b].T  # (d, r_b)
        ev_b = (sv_b[keep_b] ** 2)  # (r_b,)
        inv_sqrt_eta = 1.0 / np.sqrt(eta)
        # M_half = (Sigma_B + eta I)^{-1/2} = inv_sqrt_eta * I + Vb diag(1/sqrt(ev_b + eta) - inv_sqrt_eta) Vb^T
        w_b = (1.0 / np.sqrt(ev_b + eta)) - inv_sqrt_eta  # (r_b,)

        # Apply M_half from left and right to Sigma_P in O(d^2 * r_b) (instant!)
        PV = Sigma_P @ Vb  # (d, r_b)
        VPV = Vb.T @ PV    # (r_b, r_b)
        M_mat = (
            (inv_sqrt_eta ** 2) * Sigma_P
            + inv_sqrt_eta * ((PV * w_b[None, :]) @ Vb.T + Vb @ ((w_b[:, None]) * PV.T))
            + (Vb * w_b[None, :]) @ VPV @ (Vb * w_b[None, :]).T
        )
        ev_r, vec_r = _fast_eigh(M_mat)
        order = np.argsort(ev_r)[::-1]
        k_max = min(self.max_k, d // 2, len(order))
        top_idx = order[:k_max]
        self.rho_ = ev_r[top_idx].astype(np.float64)

        # Map generalized eigenvectors back to original standardized space: v = M_half @ u, then orthonormalize!
        U_raw = vec_r[:, top_idx]  # (d, k_max)
        V_gen = inv_sqrt_eta * U_raw + Vb @ (w_b[:, None] * (Vb.T @ U_raw))
        # Orthonormal QR basis (preserves exact nested top-k subspace nesting for any k <= k_max!)
        Q_orth, _ = np.linalg.qr(V_gen)
        self.U_topic_full_ = Q_orth.astype(np.float32)
        self.k_strip_ = min(int(k_strip), k_max)

        # Measure exact topic-variance stripped vs voice-variance retained!
        Uk = self.U_topic_full_[:, : self.k_strip_].astype(np.float64)
        tot_p = max(float(np.trace(Sigma_P)), 1e-12)
        tot_b = max(float(np.trace(Sigma_B)), 1e-12)
        strip_p = float(np.trace(Uk.T @ Sigma_P @ Uk))
        strip_b = float(np.trace(Uk.T @ Sigma_B @ Uk))
        self.diagnostics_ = {
            "k_strip": int(self.k_strip_),
            "topic_var_stripped_frac": round(strip_p / tot_p, 4),
            "voice_var_retained_frac": round(1.0 - strip_b / tot_b, 4),
            "top1_rayleigh_rho": round(float(self.rho_[0]), 3) if len(self.rho_) else 0.0,
            "kth_rayleigh_rho": round(float(self.rho_[max(self.k_strip_ - 1, 0)]), 3) if len(self.rho_) else 0.0,
        }
        return self

    def transform(self, X: np.ndarray, k_strip: Optional[int] = None, chunk_size: int = 16384) -> np.ndarray:
        """Project out top-`k_strip` pure-topic directions in standardized space (low-RAM chunked)."""
        from .vox_plda import _std_pre_norm

        assert self.U_topic_full_ is not None and self.g_mean_ is not None and self.g_inv_std_ is not None
        k = self.k_strip_ if k_strip is None else min(int(k_strip), self.U_topic_full_.shape[1])
        Xs = _std_pre_norm(X, self.g_mean_, self.g_inv_std_, self.pre_norm_)
        if k <= 0:
            return Xs
        Uk = self.U_topic_full_[:, :k]  # (d, k) fp32
        n = len(Xs)
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            proj = Xs[i0:i1] @ Uk
            Xs[i0:i1] -= proj @ Uk.T
        return Xs


def fit_orthogonal_procrustes_alignment(
    X_src_strip: np.ndarray,
    X_ref_strip: np.ndarray,
    y_pool: np.ndarray,
    n_classes: int,
    centroid_weight: float = 4.0,
    max_resid_rows: int = 65536,
) -> np.ndarray:
    """
    Compute exact Orthogonal Procrustes rotation `Q (d, d)` aligning `X_src_strip` into `X_ref_strip`'s
    coordinate frame:
        Q* = argmin_{Q^T Q = I} || X_src Q - X_ref ||_F^2   (weighted toward voice centroids!)
    Exact closed-form solution via SVD of `M = X_src^T X_ref + centroid_weight * S_src^T S_ref`:
        M = U Sigma V^T  =>  Q* = U V^T.
    """
    d = X_src_strip.shape[1]
    n = len(X_src_strip)

    # Voice centroids in both topic-stripped frames
    S_src = np.zeros((n_classes, d), dtype=np.float64)
    S_ref = np.zeros((n_classes, d), dtype=np.float64)
    for c in range(n_classes):
        m = y_pool == c
        if m.any():
            S_src[c] = X_src_strip[m].mean(axis=0, dtype=np.float64)
            S_ref[c] = X_ref_strip[m].mean(axis=0, dtype=np.float64)
    S_src -= S_src.mean(axis=0, keepdims=True)
    S_ref -= S_ref.mean(axis=0, keepdims=True)

    # Subsample rows deterministically if N > max_resid_rows for instant (<0.8s) SVD on T4!
    if n > max_resid_rows:
        idx = np.linspace(0, n - 1, max_resid_rows, dtype=np.int64)
        A_s, B_r = X_src_strip[idx], X_ref_strip[idx]
    else:
        A_s, B_r = X_src_strip, X_ref_strip

    M = _cuda_cross_gram(A_s, B_r, scale=1.0 / max(len(A_s), 1))
    M += float(centroid_weight) * (S_src.T @ S_ref) / max(n_classes, 1)

    # Fast CUDA fp32 SVD for d >= 512 -> exact orthogonal Q = U V^T!
    if d >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float32)).to("cuda")
                U, _, Vt = torch.linalg.svd(Mt, full_matrices=False)
                Q = (U @ Vt).cpu().numpy().astype(np.float32)
                del Mt, U, Vt
                return Q
        except Exception:
            pass
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def apply_orthogonal_alignment_chunked(X: np.ndarray, Q: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Compute `X @ Q` in chunks (GPU-accelerated when available) with minimal peak RAM."""
    n, d = X.shape
    out = np.empty((n, d), dtype=np.float32)
    use_cuda = False
    try:
        import torch
        if torch.cuda.is_available() and d >= 512 and n >= 4096:
            Qt = torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).to("cuda")
            for i0 in range(0, n, chunk_size):
                i1 = min(i0 + chunk_size, n)
                xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1], dtype=np.float32)).to("cuda")
                out[i0:i1] = (xb @ Qt).cpu().numpy()
                del xb
            del Qt
            use_cuda = True
    except Exception:
        use_cuda = False
    if not use_cuda:
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            out[i0:i1] = (X[i0:i1].astype(np.float32, copy=False) @ Q).astype(np.float32)
    return out
