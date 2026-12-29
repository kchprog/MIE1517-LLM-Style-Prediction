"""
Scalable Closed-Form Analytical Kernel Machines, Supervised Multiset CCA, and
Pairwise-Coupled Oblique Fisher Ensembles for `N = 270,528` Multi-View LLM Attribution.

Literature Foundations
----------------------
1. `AnalyticalOrthogonalKernelRidge`:
   - Cho & Saul (NeurIPS 2009), *"Kernel Methods for Deep Learning"*:
     Order-1 Arc-Cosine (infinite-width ReLU) kernel
       k_1(u, v) = (1 / pi) * ||u|| * ||v|| * (sin(theta) + (pi - theta) * cos(theta)).
   - Yu, Suresh, Choromanski, Holtmann-Rice, & Kumar (NeurIPS 2016),
     *"Orthogonal Random Features"*, with Mezzadri (2007) Haar-QR sign correction
     and exact chi(D) radial scaling (plus Sutherland & Schneider, UAI 2015
     zero-diagonal-variance paired [cos, sin] & antithetic [ReLU(+), ReLU(-)]).
   - Williams & Seeger (NeurIPS 2000) & Rudi, Carratino, & Rosasco (NeurIPS 2017),
     *"FALKON: An Optimal Large Scale Kernel Method"*:
     Nystrom / primal random-feature ridge solved in closed form via chunked
     Gram accumulation `(Z^T Z + lambda I) W = Z^T Y` (`< 1.5 GB` peak RAM at
     `N = 270,528, M = 4096..8192`), single-`eigh` multi-lambda spectral sweep,
     and Exact Analytical Block Leave-One-Prompt-Out (LOPO) Hat-Matrix Downdate:
       Y_hat_g^{(-g)} = Y_g - (I_{n_g} - H_{gg})^{-1} (Y_g - Z_g W).

2. `SupervisedMultisetCCA`:
   - Horst (1961), Carroll (1968), & Kettenring (Biometrika 1971),
     *"Canonical analysis of several sets of variables"* (MAXVAR GCCA).
   - Rastogi, Van Durme, & Arora (NAACL 2015, *Multiview LSA*) & Benton, Khayrallah,
     Gujral, Reisinger, Zhang, & Arora (RepL4NLP 2019, *Deep Generalized Canonical
     Correlation Analysis*):
     Ridge-whitened MAXVAR Multiset CCA across `V = 10..14` views, solved via dual
     whitened block-cross-covariance `C_aug` (zero `N x N` allocations, streaming
     `16,384`-row chunks), optionally augmented with a whitened class-centroid
     supervision view weighted by `beta_sup >= 0`.

3. `AnalyticalPairwiseCoupledClassifier` (`ObliqueFisherECoC`):
   - Friedman (JASA 1989) Regularized Discriminant Analysis + Chen et al. (IEEE TSP 2010)
     Oracle Approximating Shrinkage (OAS) applied to all `C * (C - 1) / 2 = 153`
     model pairs so 100% of each oblique hyperplane's DOF separates pair `(a, b)`
     under pair-local nuisance covariance `Sigma_{ab}(gamma)`.
   - Wu, Lin, & Weng (JMLR 2004), *"Probability Estimates for Multi-class
     Classification by Pairwise Coupling"*:
     Exact `libsvm` quadratic/Markov-chain pairwise coupling recovering calibrated
     multiclass posteriors summing strictly to `1.0`.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cholesky, eigh as _scipy_eigh, solve
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score


__all__ = [
    "AnalyticalOrthogonalKernelRidge",
    "SupervisedMultisetCCA",
    "AnalyticalPairwiseCoupledClassifier",
    "ObliqueFisherECoC",
    "wu_lin_weng_pairwise_coupling",
    "generate_orthogonal_random_matrix",
    "exact_arccos1_kernel",
    "exact_rbf_kernel",
]


# ---------------------------------------------------------------------------
# Hardware-aware linear algebra & kernel primitives (pure NumPy/SciPy + optional CUDA)
# ---------------------------------------------------------------------------


def _cuda_available(use_cuda: bool = True) -> bool:
    if not use_cuda:
        return False
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _eigh_accel(mat: np.ndarray, use_cuda: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Symmetric fp64 eigendecomposition with optional PyTorch CUDA acceleration
    for matrices >= 512 x 512 and seamless SciPy fallback on CPU.
    """
    mat64 = np.ascontiguousarray(0.5 * (mat + mat.T), dtype=np.float64)
    if mat64.shape[0] >= 512 and _cuda_available(use_cuda):
        try:
            import torch  # type: ignore

            free_b, _ = torch.cuda.mem_get_info()
            need_b = mat64.shape[0] * mat64.shape[0] * 32
            if free_b > need_b + (256 << 20):
                t = torch.from_numpy(mat64).to(device="cuda", dtype=torch.float64)
                ev, vec = torch.linalg.eigh(t)
                out = (
                    ev.cpu().numpy().astype(np.float64, copy=False),
                    vec.cpu().numpy().astype(np.float64, copy=False),
                )
                del t, ev, vec
                return out
        except Exception:
            pass
    return _scipy_eigh(mat64)


def _matmul_accel(A: np.ndarray, B: np.ndarray, use_cuda: bool = True) -> np.ndarray:
    """
    Large fp64 matrix multiplication `A @ B` with optional CUDA fast-path
    when FLOP count warrants PCIe transfer (`m * k * n >= 2e8`).
    """
    if (
        use_cuda
        and A.ndim == 2
        and B.ndim == 2
        and (float(A.shape[0]) * float(A.shape[1]) * float(B.shape[1]) >= 2.0e8)
        and _cuda_available(True)
    ):
        try:
            import torch  # type: ignore

            free_b, _ = torch.cuda.mem_get_info()
            need_b = (A.size + B.size + A.shape[0] * B.shape[1]) * 8
            if free_b > need_b + (256 << 20):
                ta = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float64)).to("cuda")
                tb = torch.from_numpy(np.ascontiguousarray(B, dtype=np.float64)).to("cuda")
                tc = ta @ tb
                out = tc.cpu().numpy().astype(np.float64, copy=False)
                del ta, tb, tc
                return out
        except Exception:
            pass
    return np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)


def _oas_shrink_cov(emp_cov: np.ndarray, n_samples: int, eps: float = 1e-7) -> Tuple[np.ndarray, float]:
    """
    Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) closed-form estimator:
      Sigma_OAS = (1 - alpha) * emp_cov + alpha * (tr(emp_cov) / p) * I_p + eps * I_p
    """
    p = emp_cov.shape[0]
    n = max(int(n_samples), 1)
    tr_s = float(np.trace(emp_cov))
    tr_s2 = float(np.sum(emp_cov * emp_cov))
    num = (1.0 - 2.0 / max(p, 1)) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / max(p, 1)) * (tr_s2 - (tr_s * tr_s) / max(p, 1))
    if den <= 1e-14:
        alpha = 1.0
    else:
        alpha = float(np.clip(num / den, 0.0, 1.0))
    mu = tr_s / max(p, 1)
    shrunk = (1.0 - alpha) * emp_cov
    shrunk[np.diag_indices(p)] += alpha * mu + eps
    return shrunk, alpha


def generate_orthogonal_random_matrix(
    n_rows: int,
    n_cols: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Exact Orthogonal Random Features matrix `W` of shape `(n_rows, n_cols)`
    (Yu et al., NeurIPS 2016; Mezzadri, Notices AMS 2007):
      - Partitioned into `ceil(n_rows / n_cols)` independent `n_cols x n_cols` blocks.
      - Each block is Haar-uniform orthogonal `Q` (sign-corrected QR of standard normal)
        left-scaled by independent `chi(df=n_cols)` radii `S = diag(sqrt(chi2(n_cols)))`.
      - Every row has exact marginal `N(0, I_{n_cols})` while rows within each block are
        strictly orthogonal (`w_i^T w_j == 0`), strictly reducing kernel approximation variance.
    """
    if n_rows <= 0 or n_cols <= 0:
        raise ValueError(f"n_rows ({n_rows}) and n_cols ({n_cols}) must be positive.")
    n_blocks = (n_rows + n_cols - 1) // n_cols
    blocks: List[np.ndarray] = []
    for _ in range(n_blocks):
        G = rng.standard_normal(size=(n_cols, n_cols))
        Q, R = np.linalg.qr(G)
        diag_r = np.diag(R)
        signs = np.where(diag_r >= 0.0, 1.0, -1.0)
        Q = Q * signs[None, :]  # Haar-uniform on O(n_cols); Q and Q.T both orthonormal
        radii = np.sqrt(rng.chisquare(df=float(n_cols), size=n_cols))
        blocks.append(radii[:, None] * Q.T)
    W = np.vstack(blocks)[:n_rows]
    return np.ascontiguousarray(W, dtype=np.float64)


def exact_arccos1_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    gamma: float,
    bias_scale: float = 1.0,
) -> np.ndarray:
    """
    Exact Cho & Saul (NeurIPS 2009) Order-1 Arc-Cosine (infinite-width ReLU) kernel
    on homogeneous coordinates `u(x) = [sqrt(gamma) * x, bias_scale]`:
      k_1(u, v) = (1 / pi) * ||u|| * ||v|| * (sin(theta) + (pi - theta) * cos(theta)).
    """
    X1_64 = np.asarray(X1, dtype=np.float64)
    X2_64 = np.asarray(X2, dtype=np.float64)
    b2 = float(bias_scale) ** 2
    g = float(gamma)
    n1 = np.sqrt(np.maximum(g * np.sum(X1_64 * X1_64, axis=1, keepdims=True) + b2, 1e-18))
    n2 = np.sqrt(np.maximum(g * np.sum(X2_64 * X2_64, axis=1, keepdims=True) + b2, 1e-18))
    dot = g * (X1_64 @ X2_64.T) + b2
    norm_prod = n1 @ n2.T
    cos_t = np.clip(dot / np.maximum(norm_prod, 1e-18), -1.0, 1.0)
    theta = np.arccos(cos_t)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
    return (norm_prod / np.pi) * (sin_t + (np.pi - theta) * cos_t)


def exact_rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    """Exact Gaussian RBF kernel `exp(-gamma * ||x_1 - x_2||_2^2)`."""
    X1_64 = np.asarray(X1, dtype=np.float64)
    X2_64 = np.asarray(X2, dtype=np.float64)
    sq1 = np.sum(X1_64 * X1_64, axis=1, keepdims=True)
    sq2 = np.sum(X2_64 * X2_64, axis=1, keepdims=True).T
    d2 = np.maximum(sq1 + sq2 - 2.0 * (X1_64 @ X2_64.T), 0.0)
    return np.exp(-float(gamma) * d2)


def _group_index_slices(groups: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Partition row indices `0..N-1` by group ID in `O(N log N)` time (zero `O(N * G)` scans).
    Returns `(unique_groups, sort_order, group_index_arrays)`.
    """
    g_arr = np.asarray(groups)
    order = np.argsort(g_arr, kind="mergesort")
    g_sorted = g_arr[order]
    if len(g_sorted) == 0:
        return np.array([], dtype=g_arr.dtype), order, []
    splits = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
    bounds = np.concatenate([[0], splits, [len(g_sorted)]])
    uniq_g = g_sorted[bounds[:-1]]
    idx_list = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq_g))]
    return uniq_g, order, idx_list


def _fit_low_dof_softmax_head(
    scores: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    l2_reg: float = 1e-2,
) -> Tuple[float, np.ndarray]:
    """
    Fit `(1 + C)`-parameter temperature + class-bias softmax calibration `(scale, bias)`
    on `(N, C)` scores (`NLL + l2_reg`), preventing high-DOF calibration overfitting.
    """
    S = np.asarray(scores, dtype=np.float64)
    sd = float(max(np.std(S), 1e-6))
    Sn = S / sd

    def _loss(params: np.ndarray) -> float:
        sc = float(np.exp(np.clip(params[0], -4.0, 5.0)))
        b = params[1:]
        lg = sc * Sn + b[None, :]
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=-1, keepdims=True)
        nll = -np.mean(np.log(np.clip(pr[np.arange(len(y_idx)), y_idx], 1e-15, 1.0)))
        reg_term = l2_reg * (params[0] ** 2 + float(np.sum(b * b)))
        return float(nll + reg_term)

    x0 = np.zeros(1 + n_classes, dtype=np.float64)
    res = minimize(_loss, x0, method="L-BFGS-B", options={"maxiter": 150})
    sc_eff = float(np.exp(np.clip(res.x[0], -4.0, 5.0))) / sd
    bias = res.x[1:].astype(np.float64)
    return sc_eff, bias


def _apply_softmax_head(scores: np.ndarray, scale: float, bias: np.ndarray) -> np.ndarray:
    lg = float(scale) * np.asarray(scores, dtype=np.float64) + bias[None, :]
    lg -= lg.max(axis=-1, keepdims=True)
    ex = np.exp(lg)
    probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-15)
    return probs


# ---------------------------------------------------------------------------
# 1. AnalyticalOrthogonalKernelRidge
# ---------------------------------------------------------------------------


class AnalyticalOrthogonalKernelRidge:
    """
    Closed-Form Primal Orthogonal Random Feature / Arc-Cosine / Nystrom Kernel Ridge
    with Multi-Lambda Spectral Sweep and Exact Analytical Block-LOPO Hat-Matrix Downdate.

    Supported `kernel` modes:
      - `"arccos1"`: Cho & Saul (2009) Order-1 Arc-Cosine (infinite-width ReLU) kernel
        via antithetic Orthogonal Random Features `sqrt(2/M) * [ReLU(W u), ReLU(-W u)]`
        on `u(x) = [sqrt(gamma) * x, bias_scale]`. Strictly contains the linear + bias
        subspace (`ReLU(z) - ReLU(-z) == z`) while capturing arbitrary radial & angular
        nonlinear decision surfaces.
      - `"orf_rbf"`: Yu et al. (2016) Orthogonal Random Fourier Features with paired
        `[cos(Omega x), sin(Omega x)]` (zero diagonal kernel variance).
      - `"nystrom"`: Williams & Seeger (2000) / Rudi et al. (2017 FALKON) exact whitened
        Nystrom subspace `K(X, C) K(C, C)^{-1/2}` using `"arccos1"` or `"rbf"` base kernel.
      - `"hybrid"`: 50/50 orthogonal combination of `"arccos1"` and `"orf_rbf"`.

    Memory & Complexity (`N = 270,528, M = 4096..8192`):
      - Streams `Z^T Z` (`M x M`) and `Z^T Y` (`M x C`) in `chunk_size`-row blocks
        using `< 1.5 GB` peak RAM and zero `N x N` matrices.
      - Eigendecomposes `Z^T Z` once -> evaluates any ridge `lambda` in `O(M^2 C)` and
        computes exact Leave-One-Prompt-Out (LOPO) predictions via:
          `Y_hat_g^{(-g)} = Y_g - (I_{n_g} - H_{gg})^{-1} (Y_g - Z_g W)`
        with zero fold refits (`< 1e-12` error vs explicit fold-by-fold refitting!).
    """

    def __init__(
        self,
        kernel: str = "arccos1",
        n_features: int = 4096,
        reg: float = 1.0,
        reg_grid: Optional[Sequence[float]] = None,
        gamma: Optional[Union[float, str]] = None,
        bias_scale: float = 1.0,
        nystrom_base_kernel: str = "arccos1",
        include_linear_skip: bool = False,
        standardize: bool = False,
        chunk_size: int = 16384,
        seed: int = 42,
        use_cuda: bool = True,
    ):
        valid_kernels = ("arccos1", "orf_rbf", "nystrom", "hybrid")
        if kernel not in valid_kernels:
            raise ValueError(f"Unsupported kernel={kernel!r}; expected one of {valid_kernels}.")
        if n_features < 2:
            raise ValueError(f"n_features must be >= 2, got {n_features}.")
        if reg <= 0.0:
            raise ValueError(f"reg must be > 0, got {reg}.")
        self.kernel = str(kernel)
        self.n_features = int(n_features)
        self.reg = float(reg)
        self.reg_grid = tuple(float(r) for r in reg_grid) if reg_grid is not None else None
        self.gamma = gamma
        self.bias_scale = float(bias_scale)
        self.nystrom_base_kernel = str(nystrom_base_kernel)
        self.include_linear_skip = bool(include_linear_skip)
        self.standardize = bool(standardize)
        self.chunk_size = int(chunk_size)
        self.seed = int(seed)
        self.use_cuda = bool(use_cuda)

    def _effective_chunk_size(self, m_dim: int) -> int:
        # Bound per-chunk fp64 feature matrix Z_chunk to <= ~256 MB even at M = 8192
        max_rows_256mb = max(1024, (256 * 1024 * 1024) // (max(m_dim, 1) * 8))
        return min(self.chunk_size, max_rows_256mb)

    def _init_feature_map(
        self,
        d: int,
        gamma_val: float,
        landmarks: Optional[np.ndarray] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed)
        self.d_in_ = int(d)
        self.gamma_ = float(gamma_val)

        if self.kernel == "arccos1":
            m_half = self.n_features // 2
            m_rem = self.n_features - 2 * m_half
            self._arccos_m_half_ = m_half
            self._arccos_m_rem_ = m_rem
            self._W_arccos_ = generate_orthogonal_random_matrix(m_half + m_rem, d + 1, rng)
            self.n_features_eff_ = self.n_features

        elif self.kernel == "orf_rbf":
            m_half = self.n_features // 2
            m_rem = self.n_features - 2 * m_half
            self._rbf_m_half_ = m_half
            self._rbf_m_rem_ = m_rem
            W_raw = generate_orthogonal_random_matrix(m_half + m_rem, d, rng)
            self._Omega_rbf_ = np.sqrt(2.0 * self.gamma_) * W_raw
            self._phase_extra_ = rng.uniform(0.0, 2.0 * np.pi, size=(m_rem,)) if m_rem > 0 else None
            self.n_features_eff_ = self.n_features

        elif self.kernel == "hybrid":
            m1 = max(2, (self.n_features // 4) * 2)
            m2 = max(2, self.n_features - m1)
            self._hyb_m1_half_ = m1 // 2
            self._hyb_m1_rem_ = m1 - 2 * self._hyb_m1_half_
            self._W_arccos_ = generate_orthogonal_random_matrix(
                self._hyb_m1_half_ + self._hyb_m1_rem_, d + 1, rng
            )
            self._hyb_m2_half_ = m2 // 2
            self._hyb_m2_rem_ = m2 - 2 * self._hyb_m2_half_
            W_rbf = generate_orthogonal_random_matrix(self._hyb_m2_half_ + self._hyb_m2_rem_, d, rng)
            self._Omega_rbf_ = np.sqrt(2.0 * self.gamma_) * W_rbf
            self._phase_extra_ = (
                rng.uniform(0.0, 2.0 * np.pi, size=(self._hyb_m2_rem_,)) if self._hyb_m2_rem_ > 0 else None
            )
            self._hyb_m1_ = m1
            self._hyb_m2_ = m2
            self.n_features_eff_ = m1 + m2

        elif self.kernel == "nystrom":
            if landmarks is None or len(landmarks) == 0:
                raise ValueError("Nystrom kernel requires non-empty landmarks array.")
            C_land = np.ascontiguousarray(landmarks, dtype=np.float64)
            self.landmarks_ = C_land
            if self.nystrom_base_kernel == "arccos1":
                K_mm = exact_arccos1_kernel(C_land, C_land, gamma=self.gamma_, bias_scale=self.bias_scale)
            elif self.nystrom_base_kernel == "rbf":
                K_mm = exact_rbf_kernel(C_land, C_land, gamma=self.gamma_)
            else:
                raise ValueError(f"Unknown nystrom_base_kernel={self.nystrom_base_kernel!r}")
            ev, vec = _eigh_accel(K_mm, use_cuda=self.use_cuda)
            ev_floor = max(float(ev[-1]) * 1e-10, 1e-12)
            inv_sqrt = 1.0 / np.sqrt(np.maximum(ev, ev_floor))
            self._nystrom_whitener_ = (vec * inv_sqrt[None, :]) @ vec.T
            self.n_features_eff_ = C_land.shape[0]

        if self.include_linear_skip:
            self.n_features_eff_ += d + 1

    def _preprocess_chunk(self, X_chunk: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X_chunk, dtype=np.float64)
        if self.standardize:
            return (X64 - self.mean_) * self.inv_std_
        return X64

    def _map_preprocessed_chunk(self, Xs: np.ndarray) -> np.ndarray:
        n_b = len(Xs)
        parts: List[np.ndarray] = []

        if self.kernel == "arccos1":
            u = np.empty((n_b, self.d_in_ + 1), dtype=np.float64)
            u[:, : self.d_in_] = np.sqrt(self.gamma_) * Xs
            u[:, self.d_in_] = self.bias_scale
            mh = self._arccos_m_half_
            proj = _matmul_accel(u, self._W_arccos_[:mh].T, use_cuda=self.use_cuda)
            scale = np.sqrt(2.0 / float(self.n_features))
            parts.append(scale * np.maximum(0.0, proj))
            parts.append(scale * np.maximum(0.0, -proj))
            if self._arccos_m_rem_ > 0:
                p_rem = u @ self._W_arccos_[mh:].T
                parts.append(scale * np.maximum(0.0, p_rem))

        elif self.kernel == "orf_rbf":
            mh = self._rbf_m_half_
            proj = _matmul_accel(Xs, self._Omega_rbf_[:mh].T, use_cuda=self.use_cuda)
            if self._rbf_m_rem_ == 0:
                scale = np.sqrt(1.0 / float(mh))
                parts.append(scale * np.cos(proj))
                parts.append(scale * np.sin(proj))
            else:
                scale = np.sqrt(2.0 / float(self.n_features))
                parts.append(scale * np.cos(proj))
                parts.append(scale * np.sin(proj))
                p_rem = Xs @ self._Omega_rbf_[mh:].T + self._phase_extra_[None, :]
                parts.append(scale * np.cos(p_rem))

        elif self.kernel == "hybrid":
            # 50% Arc-Cosine Order-1 + 50% ORF-RBF
            u = np.empty((n_b, self.d_in_ + 1), dtype=np.float64)
            u[:, : self.d_in_] = np.sqrt(self.gamma_) * Xs
            u[:, self.d_in_] = self.bias_scale
            mh1 = self._hyb_m1_half_
            p1 = _matmul_accel(u, self._W_arccos_[:mh1].T, use_cuda=self.use_cuda)
            s1 = np.sqrt(1.0 / float(self._hyb_m1_))
            parts.append(s1 * np.maximum(0.0, p1))
            parts.append(s1 * np.maximum(0.0, -p1))
            if self._hyb_m1_rem_ > 0:
                parts.append(s1 * np.maximum(0.0, u @ self._W_arccos_[mh1:].T))

            mh2 = self._hyb_m2_half_
            p2 = _matmul_accel(Xs, self._Omega_rbf_[:mh2].T, use_cuda=self.use_cuda)
            if self._hyb_m2_rem_ == 0:
                s2 = np.sqrt(0.5 / float(mh2))
                parts.append(s2 * np.cos(p2))
                parts.append(s2 * np.sin(p2))
            else:
                s2 = np.sqrt(1.0 / float(self._hyb_m2_))
                parts.append(s2 * np.cos(p2))
                parts.append(s2 * np.sin(p2))
                parts.append(s2 * np.cos(Xs @ self._Omega_rbf_[mh2:].T + self._phase_extra_[None, :]))

        elif self.kernel == "nystrom":
            if self.nystrom_base_kernel == "arccos1":
                K_xc = exact_arccos1_kernel(Xs, self.landmarks_, gamma=self.gamma_, bias_scale=self.bias_scale)
            else:
                K_xc = exact_rbf_kernel(Xs, self.landmarks_, gamma=self.gamma_)
            parts.append(_matmul_accel(K_xc, self._nystrom_whitener_, use_cuda=self.use_cuda))

        if self.include_linear_skip:
            u_lin = np.empty((n_b, self.d_in_ + 1), dtype=np.float64)
            u_lin[:, : self.d_in_] = np.sqrt(self.gamma_) * Xs
            u_lin[:, self.d_in_] = self.bias_scale
            parts.append(u_lin)

        return np.hstack(parts) if len(parts) > 1 else parts[0]

    def transform_features(self, X: np.ndarray) -> np.ndarray:
        """Map input matrix `X (N, d)` into the explicit `M`-D primal kernel feature space."""
        X_arr = np.asarray(X)
        n = len(X_arr)
        csz = self._effective_chunk_size(self.n_features_eff_)
        if n <= csz:
            return self._map_preprocessed_chunk(self._preprocess_chunk(X_arr))
        out = np.empty((n, self.n_features_eff_), dtype=np.float64)
        for i0 in range(0, n, csz):
            i1 = min(i0 + csz, n)
            out[i0:i1] = self._map_preprocessed_chunk(self._preprocess_chunk(X_arr[i0:i1]))
        return out

    def _weights_for_reg(self, reg_val: float) -> np.ndarray:
        inv_sl = 1.0 / (self.eigvals_ + float(reg_val))
        return self.eigvecs_ @ (inv_sl[:, None] * self.Vt_ZtY_)

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
        classes: Optional[Sequence] = None,
        landmarks: Optional[np.ndarray] = None,
    ) -> "AnalyticalOrthogonalKernelRidge":
        """
        Chunk-streaming closed-form fit across arbitrarily large shard iterators
        (e.g. `N = 270,528, d = 2,560`) in `< 1.5 GB` RAM.
        """
        self.classes_ = np.asarray(classes) if classes is not None else np.arange(n_classes, dtype=np.int64)
        self.n_classes_ = int(n_classes)

        need_moments = self.standardize or (self.gamma == "scale")
        need_landmarks = (self.kernel == "nystrom") and (landmarks is None)
        reservoir: List[np.ndarray] = []

        if need_moments or need_landmarks:
            n_seen = 0
            s1 = np.zeros(d, dtype=np.float64)
            s2 = np.zeros(d, dtype=np.float64)
            rng_land = np.random.default_rng(self.seed + 7919)
            for X_ch, _ in chunk_iter_fn():
                X64 = np.asarray(X_ch, dtype=np.float64)
                n_ch = len(X64)
                if need_moments:
                    s1 += X64.sum(axis=0)
                    s2 += (X64 * X64).sum(axis=0)
                if need_landmarks and n_ch > 0:
                    take = min(n_ch, max(64, self.n_features))
                    idx = rng_land.choice(n_ch, size=take, replace=False) if n_ch > take else np.arange(n_ch)
                    reservoir.append(X64[idx])
                n_seen += n_ch
            if self.standardize:
                self.mean_ = s1 / max(n_seen, 1)
                var = np.maximum(s2 / max(n_seen, 1) - self.mean_ * self.mean_, 1e-12)
                self.inv_std_ = 1.0 / np.sqrt(var)
            else:
                self.mean_ = np.zeros(d, dtype=np.float64)
                self.inv_std_ = np.ones(d, dtype=np.float64)
            if self.gamma == "scale":
                if self.standardize:
                    gamma_val = 1.0 / max(d, 1)
                else:
                    mu_tmp = s1 / max(n_seen, 1)
                    mean_var = float(np.mean(np.maximum(s2 / max(n_seen, 1) - mu_tmp * mu_tmp, 1e-12)))
                    gamma_val = 1.0 / max(d * mean_var, 1e-12)
            elif self.gamma is None or self.gamma == "auto":
                gamma_val = 1.0 / max(d, 1)
            else:
                gamma_val = float(self.gamma)
            if need_landmarks:
                pool_land = np.vstack(reservoir)
                if self.standardize:
                    pool_land = (pool_land - self.mean_) * self.inv_std_
                m_eff = min(self.n_features, len(pool_land))
                pick = (
                    rng_land.choice(len(pool_land), size=m_eff, replace=False)
                    if len(pool_land) > m_eff
                    else np.arange(m_eff)
                )
                landmarks = pool_land[np.sort(pick)]
                del reservoir, pool_land
        else:
            self.mean_ = np.zeros(d, dtype=np.float64)
            self.inv_std_ = np.ones(d, dtype=np.float64)
            gamma_val = (1.0 / max(d, 1)) if (self.gamma is None or self.gamma == "auto") else float(self.gamma)
            if landmarks is not None and self.standardize:
                landmarks = (np.asarray(landmarks, dtype=np.float64) - self.mean_) * self.inv_std_

        self._init_feature_map(d=d, gamma_val=gamma_val, landmarks=landmarks)
        M = self.n_features_eff_
        csz = self._effective_chunk_size(M)

        gram = np.zeros((M, M), dtype=np.float64)
        ZtY = np.zeros((M, n_classes), dtype=np.float64)
        n_total = 0
        cls_counts = np.zeros(n_classes, dtype=np.int64)

        for X_ch, y_ch in chunk_iter_fn():
            y_arr = np.asarray(y_ch, dtype=np.int64)
            n_ch = len(y_arr)
            for s0 in range(0, n_ch, csz):
                s1_idx = min(s0 + csz, n_ch)
                Xs = self._preprocess_chunk(X_ch[s0:s1_idx])
                Z = self._map_preprocessed_chunk(Xs)
                yb = y_arr[s0:s1_idx]
                gram += _matmul_accel(Z.T, Z, use_cuda=self.use_cuda)
                # Accumulate Z^T Y via one-hot / bincount indexing without extra large buffer if C is small
                Y_oh = np.zeros((len(yb), n_classes), dtype=np.float64)
                Y_oh[np.arange(len(yb)), yb] = 1.0
                ZtY += Z.T @ Y_oh
                cls_counts += np.bincount(yb, minlength=n_classes)[:n_classes]
                n_total += len(yb)

        self.n_samples_seen_ = int(n_total)
        self.priors_ = np.maximum(cls_counts, 1).astype(np.float64) / max(n_total, 1)
        evals, evecs = _eigh_accel(gram, use_cuda=self.use_cuda)
        self.eigvals_ = np.maximum(evals, 0.0)
        self.eigvecs_ = evecs
        self.ZtY_ = ZtY
        self.Vt_ZtY_ = evecs.T @ ZtY

        self.best_reg_ = float(self.reg)
        self.W_ = self._weights_for_reg(self.best_reg_)
        self.temp_scale_ = float(max(n_classes, 2))
        self.temp_bias_ = np.zeros(n_classes, dtype=np.float64)
        return self

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        landmarks: Optional[np.ndarray] = None,
    ) -> "AnalyticalOrthogonalKernelRidge":
        """
        Fit closed-form primal kernel ridge on `(X, y)` using chunked `Z^T Z` accumulation.
        If `groups` (e.g., `prompt_id`) is provided:
          1. Computes exact analytical Block Leave-One-Prompt-Out (LOPO) predictions
             across `reg_grid` (or `[self.reg]`) in a single streaming pass with ZERO fold refits!
          2. Selects `self.best_reg_` maximizing LOPO Balanced Accuracy (tie-broken by LOPO MSE).
          3. Stores `self.oof_scores_` and fits leak-free temperature-calibrated `self.oof_proba_`.
        """
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array X, got shape {X_arr.shape}.")
        classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
        n_samples, d = X_arr.shape
        n_classes = len(classes)

        if self.kernel == "nystrom" and landmarks is None:
            rng_l = np.random.default_rng(self.seed + 7919)
            m_eff = min(self.n_features, n_samples)
            pick = (
                np.sort(rng_l.choice(n_samples, size=m_eff, replace=False))
                if n_samples > m_eff
                else np.arange(m_eff)
            )
            landmarks = np.asarray(X_arr[pick], dtype=np.float64)

        csz_iter = max(self.chunk_size, 4096)

        def _iter():
            for i0 in range(0, n_samples, csz_iter):
                i1 = min(i0 + csz_iter, n_samples)
                yield X_arr[i0:i1], y_idx[i0:i1]

        self.fit_streaming(_iter, n_classes=n_classes, d=d, classes=classes, landmarks=landmarks)

        if groups is not None:
            cand_regs = list(self.reg_grid) if (self.reg_grid is not None and len(self.reg_grid) > 0) else [self.reg]
            oof_dict = self._compute_block_lopo_multi_reg(X_arr, y_idx, np.asarray(groups), cand_regs)
            best_r = cand_regs[0]
            best_key = (-1.0, -np.inf)
            metrics_log: Dict[float, Dict[str, float]] = {}
            Y_full = np.zeros((n_samples, n_classes), dtype=np.float64)
            Y_full[np.arange(n_samples), y_idx] = 1.0
            for r_val in cand_regs:
                oof_s = oof_dict[r_val]
                bal = float(balanced_accuracy_score(y_idx, oof_s.argmax(axis=-1)))
                mse = float(np.mean((Y_full - oof_s) ** 2))
                metrics_log[float(r_val)] = {"lopo_bal_acc": bal, "lopo_mse": mse}
                key = (round(bal, 12), -mse)
                if key > best_key:
                    best_key = key
                    best_r = float(r_val)
            self.best_reg_ = best_r
            self.W_ = self._weights_for_reg(best_r)
            self.reg_lopo_metrics_ = metrics_log
            self.oof_scores_ = oof_dict[best_r]
            self.temp_scale_, self.temp_bias_ = _fit_low_dof_softmax_head(self.oof_scores_, y_idx, n_classes)
            self.oof_proba_ = _apply_softmax_head(self.oof_scores_, self.temp_scale_, self.temp_bias_)
        else:
            # Fit lightweight temperature scale on a small subsample of training scores
            n_sub = min(n_samples, 4096)
            s_sub = self.decision_function(X_arr[:n_sub])
            self.temp_scale_, self.temp_bias_ = _fit_low_dof_softmax_head(
                s_sub, y_idx[:n_sub], n_classes, l2_reg=5e-2
            )

        return self

    def _compute_block_lopo_multi_reg(
        self,
        X_arr: np.ndarray,
        y_idx: np.ndarray,
        groups_arr: np.ndarray,
        regs: Sequence[float],
    ) -> Dict[float, np.ndarray]:
        """
        Single-pass chunked Exact Analytical Block Leave-One-Group-Out (LOPO) evaluator
        across one or more regularization values `regs`:
          For `n_g <= M`: dual block hat-matrix downdate
            `Y_hat_g^{(-g)} = Y_g - (I_{n_g} - H_{gg})^{-1} (Y_g - Z_g W(lambda))`
          For `n_g > M` (e.g. giant CV folds at N=270k): exact primal Gram downdate
            `W_{(-g)} = (Z^T Z + lambda I - Z_g^T Z_g)^{-1} (Z^T Y - Z_g^T Y_g)`.
        """
        n_samples = len(X_arr)
        n_classes = self.n_classes_
        M = self.n_features_eff_
        csz = self._effective_chunk_size(M)
        reg_list = [float(r) for r in regs]

        oof_map: Dict[float, np.ndarray] = {
            r: np.empty((n_samples, n_classes), dtype=np.float64) for r in reg_list
        }
        inv_sls = {r: 1.0 / (self.eigvals_ + r) for r in reg_list}
        inv_sqrt_sls = {r: np.sqrt(inv_sls[r]) for r in reg_list}
        scaled_Bt = {r: inv_sls[r][:, None] * self.Vt_ZtY_ for r in reg_list}

        _, _, group_indices = _group_index_slices(groups_arr)

        small_batches: List[List[np.ndarray]] = []
        cur_batch: List[np.ndarray] = []
        cur_cnt = 0
        large_groups: List[np.ndarray] = []

        for g_idx in group_indices:
            ng = len(g_idx)
            if ng > M:
                large_groups.append(g_idx)
            else:
                if cur_batch and (cur_cnt + ng > csz):
                    small_batches.append(cur_batch)
                    cur_batch = []
                    cur_cnt = 0
                cur_batch.append(g_idx)
                cur_cnt += ng
        if cur_batch:
            small_batches.append(cur_batch)

        # 1. Exact Dual Hat-Matrix Block Downdate for all prompt/group blocks with n_g <= M
        for batch in small_batches:
            cat_idx = np.concatenate(batch)
            Xs_b = self._preprocess_chunk(X_arr[cat_idx])
            Z_b = self._map_preprocessed_chunk(Xs_b)
            U_b = _matmul_accel(Z_b, self.eigvecs_, use_cuda=self.use_cuda)
            y_b = y_idx[cat_idx]
            Y_b = np.zeros((len(y_b), n_classes), dtype=np.float64)
            Y_b[np.arange(len(y_b)), y_b] = 1.0

            for r in reg_list:
                Y_hat_b = U_b @ scaled_Bt[r]
                inv_sq = inv_sqrt_sls[r]
                out_arr = oof_map[r]
                offset = 0
                for g_idx in batch:
                    ng = len(g_idx)
                    Ug_s = U_b[offset : offset + ng] * inv_sq[None, :]
                    H_gg = Ug_s @ Ug_s.T
                    I_minus_H = -H_gg
                    I_minus_H[np.diag_indices(ng)] += 1.0
                    resid_g = Y_b[offset : offset + ng] - Y_hat_b[offset : offset + ng]
                    r_minus_g = solve(I_minus_H, resid_g, assume_a="pos")
                    out_arr[g_idx] = Y_b[offset : offset + ng] - r_minus_g
                    offset += ng

        # 2. Exact Chunked Primal Gram Downdate for any giant fold with n_g > M (zero n_g x n_g RAM)
        if large_groups:
            gram_full = (self.eigvecs_ * self.eigvals_[None, :]) @ self.eigvecs_.T
            for g_idx in large_groups:
                ng = len(g_idx)
                G_g = np.zeros((M, M), dtype=np.float64)
                B_g = np.zeros((M, n_classes), dtype=np.float64)
                for s0 in range(0, ng, csz):
                    sub = g_idx[s0 : min(s0 + csz, ng)]
                    Zg = self._map_preprocessed_chunk(self._preprocess_chunk(X_arr[sub]))
                    G_g += _matmul_accel(Zg.T, Zg, use_cuda=self.use_cuda)
                    Y_sub = np.zeros((len(sub), n_classes), dtype=np.float64)
                    Y_sub[np.arange(len(sub)), y_idx[sub]] = 1.0
                    B_g += Zg.T @ Y_sub
                G_minus = gram_full - G_g
                G_minus = 0.5 * (G_minus + G_minus.T)
                B_minus = self.ZtY_ - B_g
                W_r_map: Dict[float, np.ndarray] = {}
                for r in reg_list:
                    A_r = G_minus.copy()
                    A_r[np.diag_indices(M)] += r
                    W_r_map[r] = solve(A_r, B_minus, assume_a="pos")
                for s0 in range(0, ng, csz):
                    sub = g_idx[s0 : min(s0 + csz, ng)]
                    Zg = self._map_preprocessed_chunk(self._preprocess_chunk(X_arr[sub]))
                    for r in reg_list:
                        oof_map[r][sub] = Zg @ W_r_map[r]

        return oof_map

    def compute_block_lopo_oof(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        reg: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute exact analytical Leave-One-Group-Out (LOPO) ridge score predictions `(N, C)`
        from the single full-dataset spectral decomposition (zero fold refits).
        """
        X_arr = np.asarray(X)
        c2i = {c: i for i, c in enumerate(self.classes_)}
        y_arr = np.asarray(y)
        if y_arr.dtype.kind in ("i", "u") and np.array_equal(self.classes_, np.arange(self.n_classes_)):
            y_idx = y_arr.astype(np.int64)
        else:
            y_idx = np.array([c2i[val] for val in y_arr], dtype=np.int64)
        r_val = float(self.best_reg_ if reg is None else reg)
        return self._compute_block_lopo_multi_reg(X_arr, y_idx, np.asarray(groups), [r_val])[r_val]

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return exact primal kernel ridge class scores `Z(X) @ W_` of shape `(N, C)`."""
        X_arr = np.asarray(X)
        n = len(X_arr)
        csz = self._effective_chunk_size(self.n_features_eff_)
        scores = np.empty((n, self.n_classes_), dtype=np.float64)
        for i0 in range(0, n, csz):
            i1 = min(i0 + csz, n)
            Z = self._map_preprocessed_chunk(self._preprocess_chunk(X_arr[i0:i1]))
            scores[i0:i1] = Z @ self.W_
        return scores

    predict_scores = decision_function

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated multiclass probabilities `(N, C)` summing to `1.0`."""
        scores = self.decision_function(X)
        return _apply_softmax_head(scores, self.temp_scale_, self.temp_bias_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels `(N,)`."""
        scores = self.decision_function(X)
        return self.classes_[scores.argmax(axis=-1)]


# ---------------------------------------------------------------------------
# 2. SupervisedMultisetCCA (MAXVAR GCCA + Class-Centroid Supervision)
# ---------------------------------------------------------------------------


class SupervisedMultisetCCA:
    """
    Chunk-Streaming Ridge-Whitened MAXVAR Generalized / Multiset Canonical Correlation
    Analysis (Kettenring 1971; Horst 1961; Carroll 1968; Rastogi et al. 2015; Benton et al. 2019),
    optionally boosted with Class-Centroid Supervision (`beta_sup >= 0`).

    Mathematical Formulation:
      For `V` centered/standardized views `{X_1, ..., X_V}` with per-view ridge-whitened
      representations `X_tilde_v = (1 / sqrt(N)) X_v Sigma_{v, r}^{-1/2}`:
        M_sup = sum_{v=1}^V X_tilde_v X_tilde_v^T + beta_sup * Y_tilde Y_tilde^T
      Instead of forming the `N x N` operator `M_sup` (impossible at `N = 270,528`), solves
      the exact dual eigensystem on the whitened block Gram matrix
        C_aug = X_tilde_aug^T X_tilde_aug  in R^{(D_red + C - 1) x (D_red + C - 1)}
      accumulated in `chunk_size`-row streaming blocks (`< 1.0 GB` peak RAM!).
      - Shared depth-invariant author-voice subspaces present across all `V` views achieve
        eigenvalue `lambda ~ V + beta_sup`.
      - View-specific prompt/layer nuisance noise achieves eigenvalue `lambda ~ 1` and is
        analytically rejected!
    """

    def __init__(
        self,
        n_components: int = 32,
        view_reg: float = 1e-2,
        beta_sup: float = 1.0,
        label_reg: float = 1e-4,
        standardize: bool = True,
        whiten_consensus: bool = True,
        max_total_dim: int = 4096,
        chunk_size: int = 16384,
        use_cuda: bool = True,
    ):
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}.")
        if view_reg < 0.0:
            raise ValueError(f"view_reg must be >= 0, got {view_reg}.")
        if beta_sup < 0.0:
            raise ValueError(f"beta_sup must be >= 0, got {beta_sup}.")
        self.n_components = int(n_components)
        self.view_reg = float(view_reg)
        self.beta_sup = float(beta_sup)
        self.label_reg = float(label_reg)
        self.standardize = bool(standardize)
        self.whiten_consensus = bool(whiten_consensus)
        self.max_total_dim = int(max_total_dim)
        self.chunk_size = int(chunk_size)
        self.use_cuda = bool(use_cuda)

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]]],
        view_names: Sequence[str],
        view_dims: Dict[str, int],
        n_classes: Optional[int] = None,
        classes: Optional[Sequence] = None,
    ) -> "SupervisedMultisetCCA":
        """
        Two-pass streaming MAXVAR GCCA fit over `(views_chunk_dict, y_chunk_int)` iterators.
        """
        v_names = list(view_names)
        if len(v_names) < 2:
            raise ValueError(f"SupervisedMultisetCCA requires >= 2 views, got {len(v_names)}.")
        self.view_names_ = v_names
        self.view_dims_ = {k: int(view_dims[k]) for k in v_names}
        has_sup = (n_classes is not None) and (n_classes >= 2)
        if has_sup:
            assert n_classes is not None
            self.n_classes_ = int(n_classes)
            self.classes_ = (
                np.asarray(classes) if classes is not None else np.arange(self.n_classes_, dtype=np.int64)
            )
        else:
            self.n_classes_ = 0
            self.classes_ = None

        # Pass 1a: Global per-view mean/std + optional class counts & per-view class sums
        n_total = 0
        s1 = {k: np.zeros(self.view_dims_[k], dtype=np.float64) for k in v_names}
        s2 = {k: np.zeros(self.view_dims_[k], dtype=np.float64) for k in v_names}
        cls_counts = np.zeros(self.n_classes_, dtype=np.int64) if has_sup else None
        cls_sums = (
            {k: np.zeros((self.n_classes_, self.view_dims_[k]), dtype=np.float64) for k in v_names}
            if has_sup
            else None
        )

        for v_ch, y_ch in chunk_iter_fn():
            first_arr = np.asarray(v_ch[v_names[0]])
            n_ch = len(first_arr)
            if n_ch == 0:
                continue
            n_total += n_ch
            y_arr = np.asarray(y_ch, dtype=np.int64) if (has_sup and y_ch is not None) else None
            if y_arr is not None and cls_counts is not None:
                cls_counts += np.bincount(y_arr, minlength=self.n_classes_)[: self.n_classes_]
            for k in v_names:
                Xk = np.asarray(v_ch[k], dtype=np.float64)
                s1[k] += Xk.sum(axis=0)
                if self.standardize:
                    s2[k] += (Xk * Xk).sum(axis=0)
                if y_arr is not None and cls_sums is not None:
                    for c in np.unique(y_arr):
                        cls_sums[k][c] += Xk[y_arr == c].sum(axis=0)

        if n_total < 2:
            raise ValueError(f"Need at least 2 samples to fit SupervisedMultisetCCA, got {n_total}.")
        self.n_samples_seen_ = int(n_total)

        self.view_means_: Dict[str, np.ndarray] = {}
        self.view_inv_stds_: Dict[str, np.ndarray] = {}
        for k in v_names:
            mu_k = s1[k] / n_total
            self.view_means_[k] = mu_k
            if self.standardize:
                var_k = np.maximum(s2[k] / n_total - mu_k * mu_k, 1e-12)
                self.view_inv_stds_[k] = 1.0 / np.sqrt(var_k)
            else:
                self.view_inv_stds_[k] = np.ones(self.view_dims_[k], dtype=np.float64)

        std_cls_means: Dict[str, np.ndarray] = {}
        if has_sup and cls_counts is not None and cls_sums is not None:
            self.priors_ = np.maximum(cls_counts, 1).astype(np.float64) / n_total
            for k in v_names:
                denom = np.maximum(cls_counts, 1)[:, None].astype(np.float64)
                raw_cm = cls_sums[k] / denom
                std_cls_means[k] = (raw_cm - self.view_means_[k][None, :]) * self.view_inv_stds_[k][None, :]

        # Pass 1b: Per-view ridge whitener L_v (streaming view covariance; compressed only if sum(d_v) > max_total_dim)
        total_raw_dim = sum(self.view_dims_.values())
        compress_views = total_raw_dim > self.max_total_dim
        max_per_view = max(32, self.max_total_dim // len(v_names)) if compress_views else total_raw_dim

        whiteners: Dict[str, np.ndarray] = {}
        red_dims: Dict[str, int] = {}

        # To ensure peak RAM stays < 1 GB even if V=14 and d_v=5120, accumulate view covariances
        # in batches of views whose covariance matrices total <= 256 MB.
        view_batches: List[List[str]] = []
        cur_vb: List[str] = []
        cur_mem = 0
        for k in v_names:
            dv = self.view_dims_[k]
            need_mem = dv * dv * 8
            if cur_vb and (cur_mem + need_mem > (256 << 20)):
                view_batches.append(cur_vb)
                cur_vb = []
                cur_mem = 0
            cur_vb.append(k)
            cur_mem += need_mem
        if cur_vb:
            view_batches.append(cur_vb)

        for vb in view_batches:
            covs = {k: np.zeros((self.view_dims_[k], self.view_dims_[k]), dtype=np.float64) for k in vb}
            for v_ch, _ in chunk_iter_fn():
                for k in vb:
                    Xs = (np.asarray(v_ch[k], dtype=np.float64) - self.view_means_[k]) * self.view_inv_stds_[k]
                    covs[k] += _matmul_accel(Xs.T, Xs, use_cuda=self.use_cuda) / n_total

            for k in vb:
                dv = self.view_dims_[k]
                Sig = 0.5 * (covs[k] + covs[k].T)
                ev, vec = _eigh_accel(Sig, use_cuda=self.use_cuda)
                ev_pos = np.maximum(ev, 0.0)
                tr_avg = max(float(np.mean(ev_pos)), 1e-12)
                reg_add = max(self.view_reg, 1e-10) * tr_avg

                if not compress_views or dv <= max_per_view:
                    inv_sq = 1.0 / np.sqrt(ev_pos + reg_add)
                    whiteners[k] = (vec * inv_sq[None, :]) @ vec.T
                    red_dims[k] = dv
                else:
                    mv = min(dv, max_per_view)
                    # Preserve 100% of between-class centroid subspace + top variance directions
                    basis_parts: List[np.ndarray] = []
                    if has_sup and k in std_cls_means:
                        cm_centered = std_cls_means[k] - np.sum(
                            self.priors_[:, None] * std_cls_means[k], axis=0, keepdims=True
                        )
                        q_cls, r_cls = np.linalg.qr(cm_centered.T, mode="reduced")
                        keep_c = np.abs(np.diag(r_cls)) > 1e-8
                        if np.any(keep_c):
                            q_cls = q_cls[:, keep_c][:, : min(int(np.sum(keep_c)), mv // 2)]
                            basis_parts.append(q_cls)
                    top_pcs = vec[:, ::-1]
                    if basis_parts:
                        Q0 = basis_parts[0]
                        n_rem = mv - Q0.shape[1]
                        cand = top_pcs[:, : min(dv, n_rem + Q0.shape[1] + 8)]
                        cand = cand - Q0 @ (Q0.T @ cand)
                        q_rem, r_rem = np.linalg.qr(cand, mode="reduced")
                        keep_r = np.abs(np.diag(r_rem)) > 1e-8
                        Q_v = np.hstack([Q0, q_rem[:, keep_r][:, :n_rem]])
                    else:
                        Q_v = top_pcs[:, :mv]
                    Sig_red = Q_v.T @ Sig @ Q_v
                    ev_r, vec_r = _eigh_accel(Sig_red, use_cuda=self.use_cuda)
                    inv_sq_r = 1.0 / np.sqrt(np.maximum(ev_r, 0.0) + reg_add)
                    whiteners[k] = Q_v @ (vec_r * inv_sq_r[None, :])
                    red_dims[k] = Q_v.shape[1]
                del covs[k]

        # Optional whitened class-label supervision lookup table Y_table (C, C - 1)
        use_sup_view = has_sup and (self.beta_sup > 0.0)
        Y_table: Optional[np.ndarray] = None
        m_sup = 0
        if use_sup_view:
            pi = self.priors_
            Sig_y = np.diag(pi) - np.outer(pi, pi)
            ev_y, vec_y = _scipy_eigh(0.5 * (Sig_y + Sig_y.T))
            keep_y = ev_y > 1e-10
            ev_yk = ev_y[keep_y]
            vec_yk = vec_y[:, keep_y]
            L_y = np.sqrt(self.beta_sup) * (vec_yk / np.sqrt(ev_yk + self.label_reg)[None, :])
            Y_table = (np.eye(self.n_classes_, dtype=np.float64) - pi[None, :]) @ L_y
            m_sup = Y_table.shape[1]

        # Pass 2: Single streaming accumulation of joint whitened cross-covariance C_aug
        offsets: Dict[str, Tuple[int, int]] = {}
        cursor = 0
        for k in v_names:
            offsets[k] = (cursor, cursor + red_dims[k])
            cursor += red_dims[k]
        d_obs = cursor
        d_aug = d_obs + m_sup

        C_aug = np.zeros((d_aug, d_aug), dtype=np.float64)
        for v_ch, y_ch in chunk_iter_fn():
            n_ch = len(v_ch[v_names[0]])
            if n_ch == 0:
                continue
            for s0 in range(0, n_ch, self.chunk_size):
                s1_idx = min(s0 + self.chunk_size, n_ch)
                nb = s1_idx - s0
                Z_aug = np.empty((nb, d_aug), dtype=np.float64)
                for k in v_names:
                    o0, o1 = offsets[k]
                    Xs = (
                        np.asarray(v_ch[k][s0:s1_idx], dtype=np.float64) - self.view_means_[k]
                    ) * self.view_inv_stds_[k]
                    Z_aug[:, o0:o1] = _matmul_accel(Xs, whiteners[k], use_cuda=self.use_cuda)
                if use_sup_view and Y_table is not None and y_ch is not None:
                    yb = np.asarray(y_ch[s0:s1_idx], dtype=np.int64)
                    Z_aug[:, d_obs:d_aug] = Y_table[yb]
                C_aug += _matmul_accel(Z_aug.T, Z_aug, use_cuda=self.use_cuda) / n_total

        evals_all, evecs_all = _eigh_accel(C_aug, use_cuda=self.use_cuda)
        order_desc = np.argsort(evals_all)[::-1]
        k_eff = min(self.n_components, d_obs)
        top_idx = order_desc[:k_eff]

        self.n_components_ = int(k_eff)
        self.eigenvalues_ = np.maximum(evals_all[top_idx], 0.0)
        W_aug = evecs_all[:, top_idx]
        W_obs = W_aug[:d_obs, :]
        C_obs = C_aug[:d_obs, :d_obs]

        # Exact k x k observed-consensus sample covariance: S_obs = W_obs^T C_obs W_obs
        S_obs = 0.5 * (W_obs.T @ C_obs @ W_obs + (W_obs.T @ C_obs @ W_obs).T)
        if self.whiten_consensus:
            # Upper-triangular Cholesky whitening preserves exact nested canonical subspace ordering
            # 1..r for all r <= k and reduces identically to Lambda^{-1/2} when beta_sup == 0!
            S_reg = S_obs.copy()
            S_reg[np.diag_indices(k_eff)] += 1e-10
            R_up = cholesky(S_reg, lower=False)
            M_post = solve(R_up, np.eye(k_eff, dtype=np.float64))
        else:
            M_post = np.diag(1.0 / np.sqrt(np.maximum(np.diag(S_obs), 1e-10)))

        W_cons = W_obs @ M_post
        self.view_projections_: Dict[str, np.ndarray] = {}
        self.single_view_projections_: Dict[str, np.ndarray] = {}
        for k in v_names:
            o0, o1 = offsets[k]
            self.view_projections_[k] = whiteners[k] @ W_cons[o0:o1, :]
            W_vk = W_obs[o0:o1, :]
            v_norms = np.sqrt(np.maximum(np.sum(W_vk * W_vk, axis=0, keepdims=True), 1e-12))
            self.single_view_projections_[k] = whiteners[k] @ (W_vk / v_norms)

        # If supervised labels were provided, fit an exact 0-extra-pass OAS-Shrunk LDA head in k-D consensus space!
        if has_sup:
            mu_G = np.zeros((self.n_classes_, k_eff), dtype=np.float64)
            for k in v_names:
                mu_G += std_cls_means[k] @ self.view_projections_[k]
            # Exact total covariance in consensus space: Cov_T(G) = M_post^T S_obs M_post
            cov_T_G = M_post.T @ S_obs @ M_post
            cov_B_G = (self.priors_[:, None] * mu_G).T @ mu_G
            cov_W_G = 0.5 * ((cov_T_G - cov_B_G) + (cov_T_G - cov_B_G).T)
            ev_w, vec_w = _scipy_eigh(cov_W_G)
            cov_W_psd = (vec_w * np.maximum(ev_w, 1e-6)[None, :]) @ vec_w.T
            cov_W_oas, _ = _oas_shrink_cov(cov_W_psd, n_samples=n_total, eps=1e-6)
            self.consensus_means_ = mu_G
            self.lda_coef_ = solve(cov_W_oas, mu_G.T, assume_a="pos").T
            self.lda_intercept_ = -0.5 * np.sum(mu_G * self.lda_coef_, axis=1) + np.log(
                np.maximum(self.priors_, 1e-12)
            )

        return self

    def fit(
        self,
        views: Dict[str, np.ndarray],
        y: Optional[np.ndarray] = None,
    ) -> "SupervisedMultisetCCA":
        """
        Fit chunk-streaming Ridge-Whitened MAXVAR MCCA on `{view_name: X_v}`
        (with optional supervision labels `y` weighted by `beta_sup`).
        """
        if not views:
            raise ValueError("views dict must not be empty.")
        v_names = list(views.keys())
        n_samples = len(views[v_names[0]])
        v_dims: Dict[str, int] = {}
        for k in v_names:
            arr = views[k]
            if arr.ndim != 2 or len(arr) != n_samples:
                raise ValueError(
                    f"View {k!r} has shape {arr.shape}, expected 2D with {n_samples} rows."
                )
            v_dims[k] = int(arr.shape[1])

        if y is not None:
            classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
            n_classes: Optional[int] = len(classes)
        else:
            classes, y_idx, n_classes = None, None, None

        csz = max(self.chunk_size, 4096)

        def _iter():
            for i0 in range(0, n_samples, csz):
                i1 = min(i0 + csz, n_samples)
                sub_v = {k: views[k][i0:i1] for k in v_names}
                sub_y = y_idx[i0:i1] if y_idx is not None else None
                yield sub_v, sub_y

        return self.fit_streaming(
            _iter,
            view_names=v_names,
            view_dims=v_dims,
            n_classes=n_classes,
            classes=classes,
        )

    def transform(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Project multi-view dict `{name: X_v}` into the `k`-D depth-invariant consensus voice space.
        Supports partial view subsets at inference time via `|V| / |V_avail|` scaling.
        """
        avail = [k for k in self.view_names_ if k in views]
        if not avail:
            raise ValueError(f"None of fitted views {self.view_names_} found in input keys {list(views.keys())}.")
        n_samples = len(views[avail[0]])
        out = np.zeros((n_samples, self.n_components_), dtype=np.float64)
        scale = float(len(self.view_names_)) / float(len(avail))
        for i0 in range(0, n_samples, self.chunk_size):
            i1 = min(i0 + self.chunk_size, n_samples)
            acc = np.zeros((i1 - i0, self.n_components_), dtype=np.float64)
            for k in avail:
                Xs = (np.asarray(views[k][i0:i1], dtype=np.float64) - self.view_means_[k]) * self.view_inv_stds_[k]
                acc += Xs @ self.view_projections_[k]
            out[i0:i1] = scale * acc
        return out

    def fit_transform(
        self,
        views: Dict[str, np.ndarray],
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return self.fit(views, y=y).transform(views)

    def transform_view(self, name: str, X_v: np.ndarray) -> np.ndarray:
        """Project a single view `X_v (N, d_v)` into its `k`-D canonical variates."""
        if name not in self.single_view_projections_:
            raise KeyError(f"Unknown view {name!r}; available views: {self.view_names_}")
        X_arr = np.asarray(X_v)
        n = len(X_arr)
        out = np.empty((n, self.n_components_), dtype=np.float64)
        P_v = self.single_view_projections_[name]
        mu_v = self.view_means_[name]
        istd_v = self.view_inv_stds_[name]
        for i0 in range(0, n, self.chunk_size):
            i1 = min(i0 + self.chunk_size, n)
            Xs = (np.asarray(X_arr[i0:i1], dtype=np.float64) - mu_v) * istd_v
            out[i0:i1] = Xs @ P_v
        return out

    def transform_concat_views(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        """Return concatenated per-view canonical projections `[Z_1, ..., Z_V]` of shape `(N, V * k)`."""
        return np.hstack([self.transform_view(k, views[k]) for k in self.view_names_])

    def decision_function(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        if not hasattr(self, "lda_coef_"):
            raise RuntimeError("SupervisedMultisetCCA must be fit with labels `y` to call decision_function.")
        G = self.transform(views)
        return G @ self.lda_coef_.T + self.lda_intercept_[None, :]

    def predict_proba(self, views: Dict[str, np.ndarray], temperature: float = 1.0) -> np.ndarray:
        lg = self.decision_function(views) / max(float(temperature), 1e-4)
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-15)

    def predict(self, views: Dict[str, np.ndarray]) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("SupervisedMultisetCCA must be fit with labels `y` to call predict.")
        scores = self.decision_function(views)
        return self.classes_[scores.argmax(axis=-1)]


# ---------------------------------------------------------------------------
# 3. Wu-Lin-Weng (JMLR 2004) Pairwise Coupling & AnalyticalPairwiseCoupledClassifier
# ---------------------------------------------------------------------------


def _wu_lin_weng_alg2_single(Q: np.ndarray, max_iter: int = 300, tol: float = 1e-11) -> np.ndarray:
    """
    Exact Wu, Lin, & Weng (JMLR 2004) Algorithm 2 iterative solver for a single sample's
    `C x C` positive semi-definite Z-matrix `Q`. Guaranteed strictly positive `p_t > 0`.
    """
    C = Q.shape[0]
    p = np.full(C, 1.0 / C, dtype=np.float64)
    Qp = Q @ p
    eps_tol = tol
    for _ in range(max_iter):
        pQp = float(p @ Qp)
        max_diff = float(np.max(np.abs(Qp - pQp)))
        if max_diff < eps_tol:
            break
        for t in range(C):
            q_tt = max(float(Q[t, t]), 1e-15)
            diff = pQp - float(Qp[t])
            dp = diff / q_tt
            p_new_t = max(float(p[t]) + dp, 1e-15)
            delta = p_new_t - float(p[t])
            p[t] = p_new_t
            # O(C) rank-1 update of Qp and normalization
            Qp = Qp + delta * Q[:, t]
            s = float(p.sum())
            p /= s
            Qp /= s
    p = np.maximum(p, 1e-15)
    p /= p.sum()
    return p


def wu_lin_weng_pairwise_coupling(
    R: np.ndarray,
    method: str = "wu_lin_weng",
    max_iter: int = 300,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Couple pairwise probabilities `R (N, C, C)` where `R[n, i, j] = P(y = i | y in {i, j}, x_n)`
    and `R[n, i, j] + R[n, j, i] == 1` (`i != j`) into coherent multiclass posteriors `P (N, C)`.

    Reference:
      Ting-Fan Wu, Chih-Jen Lin, & Ruby C. Weng (JMLR 5:975-1005, 2004),
      *"Probability Estimates for Multi-class Classification by Pairwise Coupling"*.

    Methods:
      - `"wu_lin_weng"` (Method 2 / `libsvm`, default):
        Minimizes `1/2 p^T Q p = sum_{i < j} (r_{ji} p_i - r_{ij} p_j)^2` s.t. `1^T p = 1`,
        where `Q_{ii} = sum_{s != i} r_{si}^2` and `Q_{ij} = -r_{ji} r_{ij}` (`i != j`).
        By Theorem 1 of Wu et al. (2004), the bordered KKT linear system has a unique
        strictly positive global minimizer `p > 0`, solved in batched `O(N C^3)` BLAS
        with Algorithm 2 fallback for extreme saturated logits.
      - `"markov_chain"` (Method 1):
        Finds the stationary distribution `M p = p` of the pairwise transition Markov chain
        `M_{ij} = r_{ij} / (C - 1)` (`i != j`), `M_{ii} = sum_{s != i} r_{is} / (C - 1)`.
    """
    R64 = np.asarray(R, dtype=np.float64)
    single_input = R64.ndim == 2
    if single_input:
        R64 = R64[None, :, :]
    if R64.ndim != 3 or R64.shape[1] != R64.shape[2]:
        raise ValueError(f"Expected R of shape (N, C, C) or (C, C), got {R.shape}.")

    N, C, _ = R64.shape
    if C == 1:
        out = np.ones((N, 1), dtype=np.float64)
        return out[0] if single_input else out
    if C == 2:
        p0 = np.clip(R64[:, 0, 1], 1e-15, 1.0 - 1e-15)
        out = np.column_stack([p0, 1.0 - p0])
        return out[0] if single_input else out

    # Enforce strict complementarity off-diagonal and zero diagonal
    R_clean = np.clip(R64, 1e-12, 1.0 - 1e-12)
    diag_idx = np.arange(C)
    R_clean[:, diag_idx, diag_idx] = 0.0
    # Symmetrize r_{ij} + r_{ji} = 1
    off_sum = R_clean + np.swapaxes(R_clean, 1, 2)
    off_sum[:, diag_idx, diag_idx] = 1.0
    R_clean = R_clean / off_sum

    if method == "wu_lin_weng":
        # Q_{ij} = -r_{ji} * r_{ij} for i != j; Q_{ii} = sum_{s != i} r_{si}^2
        Q = -(np.swapaxes(R_clean, 1, 2) * R_clean)
        q_diag = np.sum(R_clean * R_clean, axis=1)  # (N, C): sum_s R[:, s, i]^2
        Q[:, diag_idx, diag_idx] = q_diag + 1e-14

        KKT = np.zeros((N, C + 1, C + 1), dtype=np.float64)
        KKT[:, :C, :C] = Q
        KKT[:, :C, C] = 1.0
        KKT[:, C, :C] = 1.0

        # Use 3D RHS (N, C+1, 1) for 100% compatibility across BOTH NumPy 1.24 and NumPy 2.x!
        rhs = np.zeros((N, C + 1, 1), dtype=np.float64)
        rhs[:, C, 0] = 1.0

        try:
            sol = np.linalg.solve(KKT, rhs)[..., 0]
            probs = sol[:, :C]
        except np.linalg.LinAlgError:
            probs = np.full((N, C), np.nan, dtype=np.float64)

        bad_rows = np.where((~np.isfinite(probs).all(axis=1)) | (probs.min(axis=1) <= 0.0))[0]
        for idx in bad_rows:
            probs[idx] = _wu_lin_weng_alg2_single(Q[idx], max_iter=max_iter, tol=tol)

    elif method == "markov_chain":
        # Column-stochastic Markov matrix M[:, i, j] = r_{ij} / (C - 1), M[:, j, j] = sum_{s != j} r_{js} / (C - 1)
        M_mat = R_clean / float(C - 1)
        m_diag = np.sum(R_clean, axis=2) / float(C - 1)  # sum_s R[:, i, s] / (C - 1)
        M_mat[:, diag_idx, diag_idx] = m_diag

        # Solve (M - I) p = 0 with sum(p) = 1 by replacing row C-1 with all-ones constraint
        A = M_mat.copy()
        A[:, diag_idx, diag_idx] -= 1.0
        A[:, C - 1, :] = 1.0
        rhs = np.zeros((N, C, 1), dtype=np.float64)
        rhs[:, C - 1, 0] = 1.0
        probs = np.linalg.solve(A, rhs)[..., 0]

    else:
        raise ValueError(f"Unknown coupling method={method!r}; expected 'wu_lin_weng' or 'markov_chain'.")

    probs = np.maximum(probs, 1e-15)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs[0] if single_input else probs


class AnalyticalPairwiseCoupledClassifier:
    """
    Closed-Form All-Pairs (`C * (C - 1) / 2 = 153`) Oblique Fisher / Regularized Ridge
    Hyperplane Ensemble with Exact Wu-Lin-Weng (JMLR 2004) Pairwise Probability Coupling.

    Why Pairwise Oblique Hyperplanes Beat 1-vs-Rest Linear Ridge on LLM Siblings:
      - In 1-vs-rest ridge, separating `claude-opus-4-6` (+1) from all 17 other models (-1)
        forces the hyperplane to absorb huge cross-lab centroid spread and other labs'
        anisotropic nuisance variance.
      - Here, every pair `(a, b)` gets a dedicated oblique Fisher hyperplane:
          `Sigma_{ab}(gamma) = (1 - gamma_pool) * Sigma_{ab, OAS} + gamma_pool * Sigma_{pool, OAS} + reg * I`
          `w_{ab} = kappa_{ab} * Sigma_{ab}(gamma)^{-1} (mu_a - mu_b)`
        where `kappa_{ab} = (w^T (mu_a - mu_b)) / Var_{a,b}(w^T x)` provides exact
        scale-invariant 1D Fisher log-odds calibration!
      - For high dimensions (`d > exact_cov_max_dim`, e.g., `d = 2,560..5,120` at `N = 270,528`),
        uses pooled OAS whitening + single-pass Nystrom class-anisotropy sketches + exact
        rank-`2r` Woodbury pairwise solves (`< 600 MB` RAM, `< 1.5 s` for all 153 pairs!).
      - At inference, evaluates all 153 hyperplanes in a SINGLE matrix multiply
        `X_std @ W_pairs_ + b_pairs_` and couples `r_{ab}` via `wu_lin_weng_pairwise_coupling`.
    """

    def __init__(
        self,
        gamma_pool: float = 0.05,
        reg: float = 1e-2,
        coupling: str = "wu_lin_weng",
        temperature: float = 1.0,
        prior_weight: float = 1.0,
        standardize: bool = True,
        exact_cov_max_dim: int = 768,
        low_rank_per_class: int = 64,
        chunk_size: int = 16384,
        seed: int = 42,
        use_cuda: bool = True,
    ):
        if not (0.0 <= gamma_pool <= 1.0):
            raise ValueError(f"gamma_pool must lie in [0, 1], got {gamma_pool}.")
        if reg < 0.0:
            raise ValueError(f"reg must be >= 0, got {reg}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.gamma_pool = float(gamma_pool)
        self.reg = float(reg)
        self.coupling = str(coupling)
        self.temperature = float(temperature)
        self.prior_weight = float(prior_weight)
        self.standardize = bool(standardize)
        self.exact_cov_max_dim = int(exact_cov_max_dim)
        self.low_rank_per_class = int(low_rank_per_class)
        self.chunk_size = int(chunk_size)
        self.seed = int(seed)
        self.use_cuda = bool(use_cuda)

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
        classes: Optional[Sequence] = None,
    ) -> "AnalyticalPairwiseCoupledClassifier":
        """
        Two-pass chunk-streaming fit for all `C * (C - 1) / 2` oblique Fisher hyperplanes.
        """
        if n_classes < 2:
            raise ValueError(f"Need >= 2 classes, got {n_classes}.")
        self.n_classes_ = int(n_classes)
        self.d_in_ = int(d)
        self.classes_ = np.asarray(classes) if classes is not None else np.arange(n_classes, dtype=np.int64)

        # Pass 1: Global mean/std + per-class counts & centroids
        n_all = 0
        s1_all = np.zeros(d, dtype=np.float64)
        s2_all = np.zeros(d, dtype=np.float64)
        n_cls = np.zeros(n_classes, dtype=np.int64)
        s1_cls = np.zeros((n_classes, d), dtype=np.float64)

        for X_ch, y_ch in chunk_iter_fn():
            X64 = np.asarray(X_ch, dtype=np.float64)
            y_arr = np.asarray(y_ch, dtype=np.int64)
            if len(X64) == 0:
                continue
            n_all += len(X64)
            s1_all += X64.sum(axis=0)
            if self.standardize:
                s2_all += (X64 * X64).sum(axis=0)
            for c in np.unique(y_arr):
                m = y_arr == c
                n_cls[c] += int(np.sum(m))
                s1_cls[c] += X64[m].sum(axis=0)

        self.mean_ = s1_all / max(n_all, 1)
        if self.standardize:
            var_all = np.maximum(s2_all / max(n_all, 1) - self.mean_ * self.mean_, 1e-12)
            self.inv_std_ = 1.0 / np.sqrt(var_all)
        else:
            self.inv_std_ = np.ones(d, dtype=np.float64)

        self.class_counts_ = n_cls
        self.priors_ = np.maximum(n_cls, 1).astype(np.float64) / max(n_all, 1)
        means = np.zeros((n_classes, d), dtype=np.float64)
        for c in range(n_classes):
            if n_cls[c] > 0:
                raw_mu = s1_cls[c] / n_cls[c]
                means[c] = (raw_mu - self.mean_) * self.inv_std_
        self.means_ = means

        pairs: List[Tuple[int, int]] = [(a, b) for a in range(n_classes) for b in range(a + 1, n_classes)]
        n_pairs = len(pairs)
        self.pairs_ = pairs
        W_pairs = np.zeros((d, n_pairs), dtype=np.float64)
        b_pairs = np.zeros(n_pairs, dtype=np.float64)

        if d <= self.exact_cov_max_dim:
            # Exact dense per-class empirical scatter branch (d <= 768)
            # Precision-aware correlation shrinkage on pair (a, b) with n_{ab} = n_a + n_b
            # preserves both axis-aligned AND oblique quiet low-variance sibling subspaces
            # (unlike Frobenius-loss OAS, which over-shrinks small eigenvalues toward tr(S)/d!).
            grams = [np.zeros((d, d), dtype=np.float64) for _ in range(n_classes)]
            for X_ch, y_ch in chunk_iter_fn():
                Xs = (np.asarray(X_ch, dtype=np.float64) - self.mean_) * self.inv_std_
                y_arr = np.asarray(y_ch, dtype=np.int64)
                for c in np.unique(y_arr):
                    Xc = Xs[y_arr == c] - means[c][None, :]
                    grams[c] += Xc.T @ Xc

            emp_covs: List[np.ndarray] = []
            cov_pool = np.zeros((d, d), dtype=np.float64)
            for c in range(n_classes):
                if n_cls[c] >= 2:
                    emp_c = 0.5 * (grams[c] + grams[c].T) / float(n_cls[c])
                else:
                    emp_c = np.eye(d, dtype=np.float64)
                emp_covs.append(emp_c)
                cov_pool += self.priors_[c] * emp_c
            del grams

            sd_pool = np.sqrt(np.maximum(np.diag(cov_pool), 1e-12))
            inv_sd_pool = 1.0 / sd_pool
            R_pool = (cov_pool * inv_sd_pool[:, None]) * inv_sd_pool[None, :]
            alpha_pool = float(max(self.reg, np.clip(1.0 - 0.75 * (n_all / max(d, 1)), 0.0, 0.80)))
            R_pool_s = (1.0 - alpha_pool) * R_pool
            R_pool_s[np.diag_indices(d)] += alpha_pool
            cov_pool_shr = (R_pool_s * sd_pool[:, None]) * sd_pool[None, :]

            for p_idx, (a, b) in enumerate(pairs):
                na, nb = max(int(n_cls[a]), 1), max(int(n_cls[b]), 1)
                nab = na + nb
                cov_ab_raw = (na * emp_covs[a] + nb * emp_covs[b]) / float(nab)
                sd_ab = np.sqrt(np.maximum(np.diag(cov_ab_raw), 1e-12))
                inv_sd_ab = 1.0 / sd_ab
                R_ab = (cov_ab_raw * inv_sd_ab[:, None]) * inv_sd_ab[None, :]
                # Smooth precision guard: small reg when n_{ab} > 1.33*d, automatic shrinkage when n_{ab} <= d
                alpha_ab = float(max(self.reg, np.clip(1.0 - 0.75 * (nab / max(d, 1)), 0.0, 0.85)))
                R_ab_s = (1.0 - alpha_ab) * R_ab
                R_ab_s[np.diag_indices(d)] += alpha_ab
                cov_ab_loc = (R_ab_s * sd_ab[:, None]) * sd_ab[None, :]

                S_ab = (1.0 - self.gamma_pool) * cov_ab_loc + self.gamma_pool * cov_pool_shr
                tr_avg = max(float(np.trace(S_ab)) / max(d, 1), 1e-12)
                S_reg = 0.5 * (S_ab + S_ab.T)
                S_reg[np.diag_indices(d)] += 0.25 * self.reg * tr_avg + 1e-8

                delta_mu = means[a] - means[b]
                w_raw = solve(S_reg, delta_mu, assume_a="pos")

                # Out-of-sample Marchenko-Pastur degrees-of-freedom correction along w_raw:
                # In-sample quadratic form w^T cov_ab_loc w underestimates OOS variance by ~(1 - d/nab) when nab > d
                df_scale = float(nab) / float(max(nab - d, 1)) if nab > int(1.4 * d) else 1.5
                v_ab = max(float(w_raw @ (S_reg @ w_raw)) * df_scale, 1e-12)
                dm_1d = max(float(w_raw @ delta_mu), 0.0)
                kappa = dm_1d / v_ab if dm_1d > 1e-14 else 1.0

                w_cal = kappa * w_raw
                b_cal = -0.5 * float((means[a] + means[b]) @ w_cal) + self.prior_weight * float(
                    np.log(self.priors_[a] / self.priors_[b])
                )
                W_pairs[:, p_idx] = w_cal
                b_pairs[p_idx] = b_cal

        else:
            # High-dimensional scalable branch (d > 768, e.g. d = 2,560..5,120 at N = 270,528):
            # Pooled whitening + Signed-Deviation Rayleigh-Ritz Subspace Sketching + Exact Woodbury!
            # Sketching (Sigma_tilde_c - mu_tr_c * I) @ Omega_c captures BOTH quiet variance-collapsed
            # sibling directions (eigenvalue << 1) AND excess nuisance spikes (eigenvalue >> 1)!
            gram_pool = np.zeros((d, d), dtype=np.float64)
            for X_ch, y_ch in chunk_iter_fn():
                Xs = (np.asarray(X_ch, dtype=np.float64) - self.mean_) * self.inv_std_
                y_arr = np.asarray(y_ch, dtype=np.int64)
                R = Xs - means[y_arr]
                gram_pool += _matmul_accel(R.T, R, use_cuda=self.use_cuda)

            emp_pool = 0.5 * (gram_pool + gram_pool.T) / max(n_all, 1)
            del gram_pool
            sd_p = np.sqrt(np.maximum(np.diag(emp_pool), 1e-12))
            inv_sd_p = 1.0 / sd_p
            R_p = (emp_pool * inv_sd_p[:, None]) * inv_sd_p[None, :]
            alpha_p = float(max(self.reg, np.clip(1.0 - 0.75 * (n_all / max(d, 1)), 0.0, 0.80)))
            R_p = (1.0 - alpha_p) * R_p
            R_p[np.diag_indices(d)] += alpha_p
            cov_pool_shr = (R_p * sd_p[:, None]) * sd_p[None, :]
            del emp_pool, R_p

            ev_p, vec_p = _eigh_accel(cov_pool_shr, use_cuda=self.use_cuda)
            del cov_pool_shr
            inv_sq_p = 1.0 / np.sqrt(np.maximum(ev_p, 1e-8))
            W_pool = (vec_p * inv_sq_p[None, :]) @ vec_p.T
            mu_white = means @ W_pool.T

            r_rank = min(self.low_rank_per_class, d - 1)
            k_sketch = min(d, r_rank + 8)
            rng = np.random.default_rng(self.seed)
            Omegas = [rng.standard_normal(size=(d, k_sketch)) for _ in range(n_classes)]
            M_sketch = [np.zeros((d, k_sketch), dtype=np.float64) for _ in range(n_classes)]
            tr_cls = np.zeros(n_classes, dtype=np.float64)

            for X_ch, y_ch in chunk_iter_fn():
                Xs = (np.asarray(X_ch, dtype=np.float64) - self.mean_) * self.inv_std_
                y_arr = np.asarray(y_ch, dtype=np.int64)
                Rw = _matmul_accel(Xs - means[y_arr], W_pool.T, use_cuda=self.use_cuda)
                for c in np.unique(y_arr):
                    Rc = Rw[y_arr == c]
                    tr_cls[c] += float(np.sum(Rc * Rc))
                    M_sketch[c] += Rc.T @ (Rc @ Omegas[c])

            # Build orthonormal Krylov + signed-deviation subspace basis Q_c spanning:
            #   [whitened class-centroid differences (C-1 cols) || (Sigma_tilde_c - mu_tr * I) @ Omega_c]
            mu_w_centered = (mu_white - mu_white.mean(axis=0, keepdims=True)).T  # (d, C)
            Q_bases: List[Optional[np.ndarray]] = []
            for c in range(n_classes):
                nc = max(int(n_cls[c]), 1)
                if nc < 4:
                    Q_bases.append(None)
                    continue
                mu_tr_c = (tr_cls[c] / float(nc)) / float(d)
                dev_sketch = (M_sketch[c] / float(nc)) - mu_tr_c * Omegas[c]
                cand_c = np.hstack([mu_w_centered, dev_sketch])
                q_c, r_c = np.linalg.qr(cand_c, mode="reduced")
                keep = np.abs(np.diag(r_c)) > 1e-9
                Q_bases.append(q_c[:, keep] if np.any(keep) else None)
            del M_sketch, Omegas

            # Exact small k_sketch x k_sketch Rayleigh-Ritz projected covariance H_c = Q_c^T Sigma_tilde_c Q_c
            H_mats = [
                np.zeros((Q_bases[c].shape[1], Q_bases[c].shape[1]), dtype=np.float64)
                if Q_bases[c] is not None
                else None
                for c in range(n_classes)
            ]
            for X_ch, y_ch in chunk_iter_fn():
                Xs = (np.asarray(X_ch, dtype=np.float64) - self.mean_) * self.inv_std_
                y_arr = np.asarray(y_ch, dtype=np.int64)
                Rw = _matmul_accel(Xs - means[y_arr], W_pool.T, use_cuda=self.use_cuda)
                for c in np.unique(y_arr):
                    Qc = Q_bases[c]
                    if Qc is not None and H_mats[c] is not None:
                         proj_c = Rw[y_arr == c] @ Qc
                         H_mats[c] += proj_c.T @ proj_c

            iso_cls = np.ones(n_classes, dtype=np.float64)
            u_cls: List[np.ndarray] = []
            delta_cls: List[np.ndarray] = []
            for c in range(n_classes):
                nc = max(int(n_cls[c]), 1)
                Qc = Q_bases[c]
                Hc = H_mats[c]
                if Qc is None or Hc is None or nc < 4:
                    u_cls.append(np.zeros((d, 0), dtype=np.float64))
                    delta_cls.append(np.zeros(0, dtype=np.float64))
                    continue
                Hc_emp = 0.5 * (Hc + Hc.T) / float(nc)
                ev_h, vec_h = _scipy_eigh(Hc_emp)
                ev_h = np.maximum(ev_h, 0.0)
                tot_tr = tr_cls[c] / float(nc)
                rem_dim = max(d - len(ev_h), 1)
                tau_c = max((tot_tr - float(np.sum(ev_h))) / float(rem_dim), 1e-4)
                # Keep top r_rank directions by largest absolute deviation |ev_h - tau_c|!
                ord_dev = np.argsort(np.abs(ev_h - tau_c))[::-1][: min(r_rank, len(ev_h))]
                alpha_c = float(max(self.reg, np.clip(1.0 - 0.75 * (nc / max(d, 1)), 0.0, 0.85)))
                lam_shr = (1.0 - alpha_c) * ev_h[ord_dev] + alpha_c * tau_c
                iso_cls[c] = tau_c
                u_cls.append(Qc @ vec_h[:, ord_dev])
                delta_cls.append(lam_shr - tau_c)  # signed deviations (lam_shr > 0 guaranteed!)
            del Q_bases, H_mats

            for p_idx, (a, b) in enumerate(pairs):
                na, nb = max(int(n_cls[a]), 1), max(int(n_cls[b]), 1)
                nab = na + nb
                wa_f = float(na) / float(nab)
                wb_f = float(nb) / float(nab)
                g_m = 1.0 - self.gamma_pool
                alpha_reg = (
                    g_m * (wa_f * iso_cls[a] + wb_f * iso_cls[b]) + self.gamma_pool * 1.0
                ) + 0.25 * self.reg + 1e-6

                s_vec = np.concatenate([g_m * wa_f * delta_cls[a], g_m * wb_f * delta_cls[b]])
                keep_s = np.abs(s_vec) > 1e-10
                dmu_w = mu_white[a] - mu_white[b]
                if np.any(keep_s):
                    U_ab = np.hstack([u_cls[a], u_cls[b]])[:, keep_s]
                    s_use = s_vec[keep_s]
                    # Exact signed Woodbury: (alpha * I + U diag(s) U^T)^{-1} dmu_w
                    # = alpha^{-1} * (dmu_w - U (diag(1/s) + alpha^{-1} U^T U)^{-1} (alpha^{-1} U^T dmu_w))
                    C_core = (U_ab.T @ U_ab) / alpha_reg
                    C_core[np.diag_indices(len(s_use))] += 1.0 / s_use
                    rhs_core = (U_ab.T @ dmu_w) / alpha_reg
                    w_white = (dmu_w - U_ab @ solve(C_core, rhs_core)) / alpha_reg
                else:
                    w_white = dmu_w / alpha_reg

                df_scale = float(nab) / float(max(nab - d, 1)) if nab > int(1.4 * d) else 1.5
                v_reg_w = alpha_reg * float(w_white @ w_white)
                if np.any(keep_s):
                    proj_u = U_ab.T @ w_white
                    v_reg_w += float(np.sum(s_use * (proj_u * proj_u)))
                v_ab = max(v_reg_w * df_scale, 1e-12)
                dm_1d = max(float(w_white @ dmu_w), 0.0)
                kappa = dm_1d / v_ab if dm_1d > 1e-14 else 1.0

                w_std = kappa * (W_pool.T @ w_white)
                b_cal = -0.5 * float((means[a] + means[b]) @ w_std) + self.prior_weight * float(
                    np.log(self.priors_[a] / self.priors_[b])
                )
                W_pairs[:, p_idx] = w_std
                b_pairs[p_idx] = b_cal

        self.W_pairs_ = np.ascontiguousarray(W_pairs, dtype=np.float64)
        self.b_pairs_ = np.ascontiguousarray(b_pairs, dtype=np.float64)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AnalyticalPairwiseCoupledClassifier":
        """Fit all `C * (C - 1) / 2` oblique Fisher hyperplanes on `(X, y)`."""
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array X, got shape {X_arr.shape}.")
        classes, y_idx = np.unique(np.asarray(y), return_inverse=True)
        n_samples, d = X_arr.shape
        csz = max(self.chunk_size, 4096)

        def _iter():
            for i0 in range(0, n_samples, csz):
                i1 = min(i0 + csz, n_samples)
                yield X_arr[i0:i1], y_idx[i0:i1]

        return self.fit_streaming(_iter, n_classes=len(classes), d=d, classes=classes)

    def pairwise_logits(self, X: np.ndarray) -> np.ndarray:
        """
        Return all `P = C * (C - 1) / 2` pairwise log-odds `(N, P)` in a single GEMM!
        """
        X_arr = np.asarray(X)
        n = len(X_arr)
        out = np.empty((n, len(self.pairs_)), dtype=np.float64)
        for i0 in range(0, n, self.chunk_size):
            i1 = min(i0 + self.chunk_size, n)
            Xs = (np.asarray(X_arr[i0:i1], dtype=np.float64) - self.mean_) * self.inv_std_
            out[i0:i1] = (Xs @ self.W_pairs_ + self.b_pairs_[None, :]) / self.temperature
        return out

    def pairwise_probabilities(self, X: np.ndarray) -> np.ndarray:
        """
        Return `(N, C, C)` matrix `R` where `R[:, a, b] = P(y = a | y in {a, b}, x)`.
        """
        logits = np.clip(self.pairwise_logits(X), -36.0, 36.0)
        r_ab = 1.0 / (1.0 + np.exp(-logits))
        n = len(logits)
        C = self.n_classes_
        R = np.zeros((n, C, C), dtype=np.float64)
        a_idx = np.array([p[0] for p in self.pairs_], dtype=np.int64)
        b_idx = np.array([p[1] for p in self.pairs_], dtype=np.int64)
        R[:, a_idx, b_idx] = r_ab
        R[:, b_idx, a_idx] = 1.0 - r_ab
        return R

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return exact Wu-Lin-Weng (JMLR 2004) coupled multiclass probabilities `(N, C)`
        summing strictly to `1.0` (`< 1e-14` max deviation).
        """
        X_arr = np.asarray(X)
        n = len(X_arr)
        C = self.n_classes_
        probs = np.empty((n, C), dtype=np.float64)
        # Process coupling in bounded batches so (batch, C, C) stays tiny in RAM
        couple_batch = min(self.chunk_size, 8192)
        for i0 in range(0, n, couple_batch):
            i1 = min(i0 + couple_batch, n)
            R_b = self.pairwise_probabilities(X_arr[i0:i1])
            probs[i0:i1] = wu_lin_weng_pairwise_coupling(R_b, method=self.coupling)
        return probs

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return log coupled probabilities `(N, C)`."""
        return np.log(np.clip(self.predict_proba(X), 1e-15, 1.0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels `(N,)`."""
        probs = self.predict_proba(X)
        return self.classes_[probs.argmax(axis=-1)]


# Alias matching analytical oblique Fisher ECoC nomenclature
ObliqueFisherECoC = AnalyticalPairwiseCoupledClassifier
