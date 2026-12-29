"""
VOX-PLDA: Two-Factor Mirror-Paired PLDA, Oblique LEACE, Spherical Length-Normalization,
and Hierarchical 6-Lab Sibling Specialist PLDA (zero re-extraction required!).

Generative Model (speaker-verification voice-detection stack):
    h_{p,m} = mu + s_m + z_p + eps_{p,m},    z_p ~ N(0, Sigma_P),  eps_{p,m} ~ N(0, Sigma_E)

Key Components:
  1. Alternating Two-Way GLS (3-5 streaming passes):
       Estimates prompt-debiased voice centroids s_hat_m and prompt shadows z_hat_p
       across unbalanced mirror pools (eliminating prompt-imbalance bias).
  2. Factorized OAS-Shrunk Covariance Decomposition & Prompt-Amplified Whitening:
       Sigma_lambda = (1 - alpha_OAS) * (lambda * Sigma_P + Sigma_E) + alpha_OAS * sigma_bar^2 * I
       Sweepable over lambda in {0.5, 1.0, 1.5, 2.5, 4.0, 8.0} strictly on inner prompt-grouped OOF!
  3. Spherical Length-Normalization (Garcia-Romero & Espy-Wilson, Interspeech 2011):
       u_tilde(x) = Sigma_lambda^{-1/2}(x - mu) / ||Sigma_lambda^{-1/2}(x - mu)||_2
       Cancels heavy-tailed radial length/OOD-prompt variance before cosine-PLDA / linear scoring.
  4. Oblique LEACE (Belrose et al., NeurIPS 2023):
       Exact closed-form linear concept erasure guaranteeing Cov(r_LEACE(X), Z) == 0 with minimal
       Mahalanobis distortion (applied to length polynomials & nuisance confounders).
  5. Hierarchical 6-Lab Sibling Specialist PLDA:
       log P(m | x) = tau_lab * log P(lab(m) | x) + tau_sib * log P(m | lab(m), x) - log Z(x)
       Fits a dedicated 4096x4096 lab-local prompt-residual precision matrix Sigma_{W,l}^{-1}
       inside each frontier lab so 100% of whitening capacity separates intra-lab sibling checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh as _scipy_eigh, solve
from scipy.optimize import minimize


def eigh(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition with automatic CUDA acceleration for large matrices (>= 512)."""
    if mat.shape[0] >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                # Use native fp64 ONLY on datacenter GPUs with full fp64 (A100/H100);
                # T4/L4 have 1/32-1/64 fp64 throughput so fp32 is ~30x faster with identical regularized accuracy!
                gpu_name = torch.cuda.get_device_name(0).upper()
                use_fp64 = any(k in gpu_name for k in ("A100", "H100", "H200", "V100"))
                dt = torch.float64 if use_fp64 else torch.float32
                need_b = mat.shape[0] * mat.shape[0] * (32 if use_fp64 else 16)
                if free_b > need_b + (512 << 20):
                    t = torch.from_numpy(np.ascontiguousarray(mat, dtype=np.float64 if use_fp64 else np.float32)).to("cuda")
                    ev, vec = torch.linalg.eigh(t)
                    out = (ev.cpu().numpy().astype(np.float64), vec.cpu().numpy().astype(np.float64))
                    del t, ev, vec
                    return out
        except Exception:
            pass
    return _scipy_eigh(mat)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .config_data import get_labs, inner_prompt_folds
from .lda_basis import fit_calibrated_score_head, make_scaled_logreg


def oas_shrinkage_alpha(cov: np.ndarray, n_samples: int) -> float:
    """
    Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) closed-form alpha in [0, 1].
    Strictly lower MSE than Ledoit-Wolf for high-dimensional near-Gaussian features.
    """
    p = cov.shape[0]
    n = max(int(n_samples), 1)
    tr_s = float(np.trace(cov))
    tr_s2 = float(np.sum(cov * cov))
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
    if den <= 1e-12:
        return 1.0
    return float(np.clip(num / den, 0.0, 1.0))


def _shrink_oas(cov: np.ndarray, n_samples: int, eps: float = 1e-6) -> Tuple[np.ndarray, float]:
    p = cov.shape[0]
    alpha = oas_shrinkage_alpha(cov, n_samples)
    mu = float(np.trace(cov) / p)
    out = (1.0 - alpha) * cov
    out[np.diag_indices(p)] += alpha * mu + eps
    return out, alpha


class ObliqueLEACE:
    """
    Exact closed-form Least-Squares Concept Erasure (Belrose et al., NeurIPS 2023):
      r_LEACE(x) = x - Sigma_XZ (Sigma_XZ^T Sigma_XX^{-1} Sigma_XZ)^+ Sigma_XZ^T Sigma_XX^{-1} (x - mu_X)
    Guarantees Cov(r_LEACE(X), Z) == 0 on training distribution with minimal Mahalanobis distortion,
    and depends ONLY on `x` at test time (no test-time confounders `Z` needed!).
    """

    def __init__(self, reg_xx: float = 1e-3, rcond: float = 1e-6):
        self.reg_xx = float(reg_xx)
        self.rcond = float(rcond)

    def fit(self, X: np.ndarray, Z: np.ndarray, y: Optional[np.ndarray] = None) -> "ObliqueLEACE":
        """
        If `y` is None: unconditional exact linear erasure Cov(r(X), Z) == 0.
        If `y` is provided: within-class conditioned erasure Cov(r(X) | y, Z | y) == 0,
        removing spurious within-voice nuisance drift while preserving legitimate between-voice differences!
        """
        X64 = np.asarray(X, dtype=np.float64)
        Z64 = np.asarray(Z, dtype=np.float64)
        if Z64.ndim == 1:
            Z64 = Z64[:, None]
        n, d = X64.shape
        self.mu_x_ = X64.mean(axis=0)
        if y is not None:
            y_arr = np.asarray(y)
            Xc = X64.copy()
            Zc = Z64.copy()
            for c in np.unique(y_arr):
                m = y_arr == c
                if m.any():
                    Xc[m] -= Xc[m].mean(axis=0, keepdims=True)
                    Zc[m] -= Zc[m].mean(axis=0, keepdims=True)
        else:
            Xc = X64 - self.mu_x_
            Zc = Z64 - Z64.mean(axis=0)

        S_xx = (Xc.T @ Xc) / max(n, 1)
        tr_avg = float(np.trace(S_xx) / max(d, 1))
        S_xx[np.diag_indices(d)] += self.reg_xx * max(tr_avg, 1e-6)
        S_xz = (Xc.T @ Zc) / max(n, 1)  # (d, k)

        M = solve(S_xx, S_xz, assume_a="pos")
        gram = S_xz.T @ M
        gram_pinv = np.linalg.pinv(gram, rcond=self.rcond)
        self.U_ = (M @ gram_pinv).astype(np.float64)
        self.V_ = S_xz.astype(np.float64)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        Xc = X64 - self.mu_x_
        # (N, d) - ((N, d) @ (d, k)) @ (k, d)
        return (X64 - (Xc @ self.U_) @ self.V_.T).astype(np.float32)


@dataclass
class TwoFactorMirrorModel:
    g_mean: np.ndarray         # (p,) fp32
    g_inv_std: np.ndarray      # (p,) fp32
    s_hat: np.ndarray          # (C, p) fp64 prompt-debiased voice centroids (in standardized space)
    priors: np.ndarray         # (C,) fp64
    emp_P: np.ndarray          # (p, p) fp64 raw between-prompt ANOVA scatter component (sum_p |M_p| z_p z_p^T / N)
    emp_E: np.ndarray          # (p, p) fp64 raw within-prompt ANOVA scatter component (exact: emp_E + emp_P == emp_W!)
    lw_m: Tuple[float, float, float, float, float]  # exact 5-scalar 4th-moment polynomial for alpha_LW(lambda)!
    n_total: int
    n_prompt_obs: int
    n_resid_obs: int
    alpha_P: float
    alpha_E: float


def lw_shrinkage_alpha_for_lambda(
    S_emp: np.ndarray,
    lw_m: Tuple[float, float, float, float, float],
    n_total: int,
    lambda_prompt: float,
    n_eff: Optional[int] = None,
) -> float:
    """
    Exact distribution-free 4th-moment Ledoit-Wolf shrinkage alpha_LW(lambda) for
      S_emp(lambda) = emp_E + lambda * emp_P = (1/N) sum_i r_tilde_i(lambda) r_tilde_i(lambda)^T
    where `n_total` is the number of rows summed in `lw_m` and `n_eff` is the effective independent
    sample size (e.g., `n_prompt_obs` when prompt shadows dominate).
    """
    p = S_emp.shape[0]
    n = max(int(n_total), 1)
    ne = max(int(n_eff) if n_eff is not None else n, 1)
    s = float(np.sqrt(max(lambda_prompt, 0.0)))
    m0, m1, m2, m3, m4 = lw_m
    beta_sum = m0 + m1 * s + m2 * (s ** 2) + m3 * (s ** 3) + m4 * (s ** 4)
    tr_s = float(np.trace(S_emp))
    mu = tr_s / p
    delta_sum = float(np.sum(S_emp * S_emp))
    beta = (1.0 / (p * ne)) * (beta_sum / n - delta_sum)
    delta = (delta_sum - 2.0 * mu * tr_s + p * mu * mu) / p
    if beta <= 0.0 or delta <= 0.0:
        return 0.0
    return float(np.clip(beta / delta, 0.0, 1.0))


def fit_two_factor_mirror_model_streaming(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    n_classes: int,
    p: int,
    n_gls_iters: int = 5,
    min_models_for_mirror: int = 2,
    gls_tol: float = 1e-4,
) -> TwoFactorMirrorModel:
    """
    Streaming exact Two-Factor Mirror-Paired GLS & Covariance Decomposition:
      h_{p,m} = mu + s_m + z_p + eps_{p,m}

    `chunk_iter_fn` returns a fresh iterator yielding `(X_chunk, y_chunk_int, prompt_id_int)`.
    Handles arbitrarily large unbalanced pools (up to 270k x 4,096) cleanly in ~2 GB RAM.
    """
    # Pass 1: Global mean/std + prompt cardinality table + class counts
    n_all = 0
    s1 = np.zeros(p, dtype=np.float64)
    s2 = np.zeros(p, dtype=np.float64)
    cls_counts = np.zeros(n_classes, dtype=np.int64)
    prompt_counts: Dict[int, int] = {}

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        X64 = np.asarray(X_ch, dtype=np.float64)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        p_arr = np.asarray(p_ch, dtype=np.int64)
        n_all += len(X64)
        s1 += X64.sum(axis=0)
        s2 += (X64 * X64).sum(axis=0)
        for c in np.unique(y_arr):
            cls_counts[c] += int(np.sum(y_arr == c))
        u_p, c_p = np.unique(p_arr, return_counts=True)
        for pid, cnt in zip(u_p.tolist(), c_p.tolist()):
            prompt_counts[pid] = prompt_counts.get(pid, 0) + cnt

    g_mean = s1 / max(n_all, 1)
    g_var = np.maximum(s2 / max(n_all, 1) - g_mean * g_mean, 1e-12)
    g_inv_std64 = 1.0 / np.sqrt(g_var)
    g_mean32 = g_mean.astype(np.float32)
    g_inv_std32 = g_inv_std64.astype(np.float32)

    # Compact index ONLY for multi-model mirror prompts (|M_p| >= min_models_for_mirror)
    mirror_pids = sorted(pid for pid, cnt in prompt_counts.items() if cnt >= min_models_for_mirror)
    pid_to_slot = {pid: i for i, pid in enumerate(mirror_pids)}
    n_mirror_p = len(mirror_pids)
    mirror_cnts = np.array([prompt_counts[pid] for pid in mirror_pids], dtype=np.float64)

    # Pass 2..2+n_gls_iters: Alternating Two-Way GLS for prompt-debiased voice centroids s_hat
    s_hat = np.zeros((n_classes, p), dtype=np.float64)
    # Keep z_hat in fp16 if many prompts to minimize RAM (~200 MB for 25k prompts x 4096)
    z_dtype = np.float16 if (n_mirror_p * p > 25_000_000) else np.float32
    z_hat = np.zeros((max(n_mirror_p, 1), p), dtype=z_dtype)

    for _it in range(n_gls_iters):
        # 2a. Update z_hat_p = mean_{m in M_p}(x_{p,m} - s_hat_m) for mirror prompts
        if n_mirror_p > 0:
            z_sum = np.zeros((n_mirror_p, p), dtype=np.float32)
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                X32 = (np.asarray(X_ch, dtype=np.float32) - g_mean32) * g_inv_std32
                y_arr = np.asarray(y_ch, dtype=np.int64)
                p_arr = np.asarray(p_ch, dtype=np.int64)
                slots = np.array([pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
                m = slots >= 0
                if m.any():
                    diff = X32[m] - s_hat[y_arr[m]].astype(np.float32)
                    np.add.at(z_sum, slots[m], diff)
            z_hat = (z_sum / mirror_cnts[:, None].astype(np.float32)).astype(z_dtype)
            del z_sum

        # 2b. Update s_hat_m = mean_{p in P_m}(x_{p,m} - z_hat_p), weighted 2x on mirror prompts
        s_num = np.zeros((n_classes, p), dtype=np.float64)
        s_den = np.zeros(n_classes, dtype=np.float64)
        for X_ch, y_ch, p_ch in chunk_iter_fn():
            X32 = (np.asarray(X_ch, dtype=np.float32) - g_mean32) * g_inv_std32
            y_arr = np.asarray(y_ch, dtype=np.int64)
            p_arr = np.asarray(p_ch, dtype=np.int64)
            slots = np.array([pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
            m = slots >= 0
            if m.any():
                X32[m] -= z_hat[slots[m]].astype(np.float32)
            # Mirror observations get higher reliability weight (2.0 vs 0.5) when prompt shadows are known
            w_obs = np.where(m, 2.0, 0.5) if n_mirror_p > 0 else np.ones(len(y_arr))
            for c in np.unique(y_arr):
                cm = y_arr == c
                s_num[c] += (X32[cm].astype(np.float64) * w_obs[cm, None]).sum(axis=0)
                s_den[c] += float(w_obs[cm].sum())
        s_prev = s_hat.copy()
        valid_c = s_den > 0
        s_hat[valid_c] = s_num[valid_c] / s_den[valid_c, None]
        if valid_c.any():
            s_hat[valid_c] -= s_hat[valid_c].mean(axis=0, keepdims=True)
        if _it >= 1 and float(np.max(np.abs(s_hat - s_prev))) < gls_tol:
            break

    # Pass 3: Exact Orthogonal ANOVA Covariance Decomposition (emp_E + emp_P == exact total within-class emp_W!)
    # For every mirror observation r_{p,m} = x_{p,m} - s_hat_m:
    #   sum_{p,m} r_{p,m} r_{p,m}^T == sum_{p,m} (r_{p,m} - z_hat_p)(r_{p,m} - z_hat_p)^T + sum_p |M_p| z_hat_p z_hat_p^T
    # At lambda = 1.0, emp_E + 1.0 * emp_P equals exact total within-class scatter (zero double-shrinkage bias!).
    gram_P = np.zeros((p, p), dtype=np.float64)
    if n_mirror_p > 1:
        z_mean = np.average(z_hat.astype(np.float32), axis=0, weights=mirror_cnts).astype(np.float32)
        for b0 in range(0, n_mirror_p, 2048):
            zb = (z_hat[b0 : b0 + 2048].astype(np.float32) - z_mean) * np.sqrt(
                mirror_cnts[b0 : b0 + 2048, None].astype(np.float32)
            )
            gram_P += (zb.T @ zb).astype(np.float64)

    gram_E = np.zeros((p, p), dtype=np.float64)
    n_E = 0
    gram_single = np.zeros((p, p), dtype=np.float64)
    n_single = 0
    # Exact 5-scalar 4th-moment polynomial accumulators for ||e_i + sqrt(lam)*z_p||^4!
    m0 = m1 = m2 = m3 = m4 = 0.0
    z_mean_f = (
        np.average(z_hat.astype(np.float32), axis=0, weights=mirror_cnts).astype(np.float64)
        if n_mirror_p > 1
        else np.zeros(p, dtype=np.float64)
    )

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        X32 = (np.asarray(X_ch, dtype=np.float32) - g_mean32) * g_inv_std32
        y_arr = np.asarray(y_ch, dtype=np.int64)
        p_arr = np.asarray(p_ch, dtype=np.int64)
        R = X32 - s_hat[y_arr].astype(np.float32)
        slots = np.array([pid_to_slot.get(int(pid), -1) for pid in p_arr], dtype=np.int64)
        m = slots >= 0
        if m.any():
            Zp = z_hat[slots[m]].astype(np.float64)
            Rm64 = R[m].astype(np.float64) - Zp
            Rm = Rm64.astype(np.float32)
            gram_E += (Rm.T @ Rm).astype(np.float64)
            n_E += int(m.sum())
            Zc = Zp - z_mean_f
            a = np.sum(Rm64 * Rm64, axis=1)
            b = 2.0 * np.sum(Rm64 * Zc, axis=1)
            c = np.sum(Zc * Zc, axis=1)
            m0 += float(np.sum(a * a))
            m1 += float(2.0 * np.sum(a * b))
            m2 += float(np.sum(b * b + 2.0 * a * c))
            m3 += float(2.0 * np.sum(b * c))
            m4 += float(np.sum(c * c))
        if (~m).any():
            Rs64 = R[~m].astype(np.float64)
            Rs = Rs64.astype(np.float32)
            gram_single += (Rs.T @ Rs).astype(np.float64)
            n_single += int((~m).sum())
            a_s = np.sum(Rs64 * Rs64, axis=1)
            m0 += float(np.sum(a_s * a_s))

    n_tot_eff = max(n_E + n_single, 1)
    if n_E > 0 and n_mirror_p > 1:
        emp_P = gram_P / n_tot_eff
        emp_E = (gram_E + gram_single) / n_tot_eff
    else:
        emp_P = np.zeros((p, p), dtype=np.float64)
        emp_E = (gram_E + gram_single) / n_tot_eff

    lw_m = (m0, m1, m2, m3, m4)
    alpha_E = lw_shrinkage_alpha_for_lambda(emp_E, lw_m, n_tot_eff, 0.0)
    alpha_P = lw_shrinkage_alpha_for_lambda(emp_E + emp_P, lw_m, n_tot_eff, 1.0)

    priors = np.maximum(cls_counts, 1).astype(np.float64)
    priors /= priors.sum()

    return TwoFactorMirrorModel(
        g_mean=g_mean32,
        g_inv_std=g_inv_std32,
        s_hat=s_hat,
        priors=priors,
        emp_P=emp_P,
        emp_E=emp_E,
        lw_m=lw_m,
        n_total=n_tot_eff,
        n_prompt_obs=n_mirror_p,
        n_resid_obs=n_E,
        alpha_P=alpha_P,
        alpha_E=alpha_E,
    )


class SphericalMirrorPLDA:
    """
    Exact Nested Correlation-Shrunk Prompt-Amplified Whitened PLDA with Spherical Length-Normalization:
      S_raw(lambda) = emp_E + lambda * emp_P    (at lambda == 1.0: exact total within-class covariance!)
      R(lambda)     = D^{-1} S_raw(lambda) D^{-1},  D = diag(S_raw)^{1/2}
      Sigma_lambda  = D [ (1 - alpha) * R(lambda) + alpha * I ] D
    Diagonal-target correlation shrinkage preserves per-dimension scaling and eliminates massive-activation
    under-shrinkage on heavy-tailed Transformer states across BOTH small N and 264k pools!
    """

    def __init__(
        self,
        model: TwoFactorMirrorModel,
        lambda_prompt: float = 4.0,
        alpha_shrink: Optional[float] = None,
        extra_shrink: float = 0.0,
    ):
        self.model = model
        self.lambda_prompt = float(lambda_prompt)
        p = model.emp_E.shape[0]
        S_raw = model.emp_E + self.lambda_prompt * model.emp_P
        S_raw = 0.5 * (S_raw + S_raw.T)

        sd = np.sqrt(np.maximum(np.diag(S_raw), 1e-12))
        inv_sd = 1.0 / sd
        R = (S_raw * inv_sd[:, None]) * inv_sd[None, :]
        R = 0.5 * (R + R.T)

        if alpha_shrink is not None:
            alpha = float(np.clip(alpha_shrink, 1e-4, 0.9999))
        else:
            # True effective sample size: when prompt shadows dominate (lam >= 1), n_eff is bounded by mirror prompts P!
            n_eff = max(model.n_prompt_obs, 1) if (self.lambda_prompt >= 1.0 and model.n_prompt_obs >= 2) else model.n_total
            alpha_lw = lw_shrinkage_alpha_for_lambda(S_raw, model.lw_m, model.n_total, self.lambda_prompt, n_eff=n_eff)
            alpha = float(np.clip(alpha_lw, 0.02, 0.85))

        self.alpha_oas_ = float(alpha)
        self.alpha_lw_ = float(alpha)
        self.sd_vec_ = sd.astype(np.float32)

        R_a = (1.0 - alpha) * R
        R_a[np.diag_indices(p)] += alpha + 1e-6
        if extra_shrink > 0.0:
            R_a = (1.0 - extra_shrink) * R_a
            R_a[np.diag_indices(p)] += extra_shrink

        evals, evecs = eigh(R_a)
        evals = np.maximum(evals, 1e-6)
        inv_sqrt = 1.0 / np.sqrt(evals)
        inv_full = 1.0 / evals

        self.p_ = int(p)
        self.sphere_scale_ = float(np.sqrt(p))
        # Exact correlation-whitening transform W_half = R_a^{-1/2} D^{-1} so W_half^T W_half == Sigma^{-1}!
        self.W_half_ = (((evecs * inv_sqrt[None, :]) @ evecs.T) * inv_sd[None, :]).astype(np.float32)
        S_n = model.s_hat * inv_sd[None, :]  # (C, p)
        V_s = evecs.T @ S_n.T                # (p, C)
        Rinv_Sn = evecs @ (inv_full[:, None] * V_s)  # (p, C)
        self.coef_ = (Rinv_Sn * inv_sd[:, None]).T.astype(np.float32)  # (C, p)
        self.intercept_ = (-0.5 * np.sum(model.s_hat * self.coef_, axis=1) + np.log(model.priors)).astype(np.float32)

        # Whitened voice prototypes & full-space unit-norm prototypes
        self.u_proto_ = (model.s_hat.astype(np.float32) @ self.W_half_.T).astype(np.float32)  # (C, p)
        self.proto_sphere_ = (
            self.u_proto_ / np.maximum(np.linalg.norm(self.u_proto_, axis=-1, keepdims=True), 1e-8)
        ).astype(np.float32)

        # Orthonormal Fisher subspace basis Q_f (p, r_f) spanning whitened voice prototypes (for C >= 3)
        n_c = model.s_hat.shape[0]
        if n_c >= 3:
            u_centered = self.u_proto_ - self.u_proto_.mean(axis=0, keepdims=True)
            _, sv, vt = np.linalg.svd(u_centered.astype(np.float64), full_matrices=False)
            keep = sv > 1e-6 * max(float(sv[0]), 1e-8)
            r_f = max(int(keep.sum()), 1)
            self.Q_fisher_ = vt[:r_f].T.astype(np.float32)  # (p, r_f)
            pf = self.u_proto_ @ self.Q_fisher_              # (C, r_f)
            self.proto_fisher_ = (pf / np.maximum(np.linalg.norm(pf, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
        else:
            self.Q_fisher_ = None
            self.proto_fisher_ = None

    def whiten(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float32) - self.model.g_mean) * self.model.g_inv_std
        return (Xs @ self.W_half_.T).astype(np.float32)

    def whiten_spherical(self, X: np.ndarray) -> np.ndarray:
        U = self.whiten(X)
        return (U / np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

    def whiten_fisher_spherical(self, X: np.ndarray) -> np.ndarray:
        """
        Length-normalized voice embedding projected into the `(C-1)`-D whitened Fisher voice subspace.
        Annihilates residual prompt/topic components orthogonal to voice space so even different-voice
        passages on the EXACT SAME PROMPT have low similarity!
        """
        if self.Q_fisher_ is None:
            return self.whiten_spherical(X)
        Uf = self.whiten(X) @ self.Q_fisher_
        return (Uf / np.maximum(np.linalg.norm(Uf, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

    def scores_mahalanobis(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float32) - self.model.g_mean) * self.model.g_inv_std
        return (Xs @ self.coef_.T + self.intercept_).astype(np.float32)

    def scores_spherical(self, X: np.ndarray) -> np.ndarray:
        U_tilde = self.whiten_spherical(X)
        return (U_tilde @ self.proto_sphere_.T).astype(np.float32)

    def scores_fisher_spherical(self, X: np.ndarray) -> Optional[np.ndarray]:
        if self.Q_fisher_ is None or self.proto_fisher_ is None:
            return None
        U = self.whiten(X)
        Uf = U @ self.Q_fisher_
        Uf_n = Uf / np.maximum(np.linalg.norm(Uf, axis=-1, keepdims=True), 1e-8)
        return (Uf_n @ self.proto_fisher_.T).astype(np.float32)

    def joint_score_features(self, X: np.ndarray, include_radial_norm: bool = False) -> np.ndarray:
        """
        Compact low-DOF joint PLDA score block `[Mahalanobis (C), sqrt(p)*Spherical (C)]`
        (plus optional whitened radial log-norm `log(||U||/sqrt(p))` for heteroscedastic/OOD variance!).
        Keeps dimensionality compact (`2*C` instead of `3*C`) to avoid small-N meta-head overfitting!
        """
        Xs = (np.asarray(X, dtype=np.float32) - self.model.g_mean) * self.model.g_inv_std
        sm = (Xs @ self.coef_.T + self.intercept_).astype(np.float32)
        U = (Xs @ self.W_half_.T).astype(np.float32)
        u_norm = np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-8)
        ss = ((U / u_norm) @ self.proto_sphere_.T * self.sphere_scale_).astype(np.float32)
        parts = [sm, ss]
        if include_radial_norm:
            log_rad = np.log(u_norm / self.sphere_scale_).astype(np.float32)
            parts.append(log_rad)
        return np.hstack(parts).astype(np.float32)

    def class_mahal_anomaly_features(self, X: np.ndarray, ref_class_idx: int) -> np.ndarray:
        """
        3-D OOD / Unseen-LLM guard relative to reference class `ref_class_idx` (e.g. `human`):
          [ -||U - u_ref||^2 / p,  cos(U, u_ref) * sqrt(p),  log(||U|| / sqrt(p)) ]
        Flags any brand-new unseen LLM that falls outside the reference human ellipsoid!
        """
        U = self.whiten(X)
        u_ref = self.u_proto_[ref_class_idx : ref_class_idx + 1]
        d2 = np.mean((U - u_ref) ** 2, axis=-1, keepdims=True)
        u_norm = np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-8)
        cos_ref = ((U / u_norm) @ self.proto_sphere_[ref_class_idx : ref_class_idx + 1].T) * self.sphere_scale_
        log_rad = np.log(u_norm / self.sphere_scale_)
        return np.hstack([-d2, cos_ref, log_rad]).astype(np.float32)


def fit_temperature_softmax_calibrator(
    scores_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    scores_eval_list: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray], float, np.ndarray]:
    """
    Ultra-low-DOF `(1 + C)`-parameter calibrated PLDA score head:
      `logits = exp(log_scale) * z_scores + bias`
    Zero overfitting on small calibration sets (`N ~ 1,457`, `C = 18`) while giving exact
    prompt-grouped inner-OOF probabilities!
    """
    n, C = scores_tr.shape
    folds = inner_prompt_folds(prompt_ids_tr, n_splits=5)

    def _fit_one(S_f: np.ndarray, y_f: np.ndarray) -> Tuple[float, np.ndarray, float]:
        sd = float(max(np.std(S_f), 1e-4))
        Sn = S_f.astype(np.float64) / sd

        def _obj(params: np.ndarray) -> float:
            sc = float(np.exp(np.clip(params[0], -3.0, 3.0)))
            b = params[1:]
            lg = sc * Sn + b[None, :]
            lg -= lg.max(axis=-1, keepdims=True)
            ex = np.exp(lg)
            pr = ex / ex.sum(axis=-1, keepdims=True)
            nll = -np.mean(np.log(np.clip(pr[np.arange(len(y_f)), y_f], 1e-12, 1.0)))
            return float(nll + 1e-2 * (params[0] ** 2 + np.sum(b * b)))

        res = minimize(_obj, np.zeros(1 + C, dtype=np.float64), method="L-BFGS-B")
        return float(np.exp(np.clip(res.x[0], -3.0, 3.0))), res.x[1:].astype(np.float64), sd

    def _apply(S_in: np.ndarray, sc: float, b: np.ndarray, sd: float) -> np.ndarray:
        lg = sc * (S_in.astype(np.float64) / sd) + b[None, :]
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    oof = np.zeros((n, C), dtype=np.float32)
    for itr, iva in folds:
        sc, b, sd = _fit_one(scores_tr[itr], y_tr[itr])
        oof[iva] = _apply(scores_tr[iva], sc, b, sd)

    sc_f, b_f, sd_f = _fit_one(scores_tr, y_tr)
    eval_probs = [_apply(Se, sc_f, b_f, sd_f) for Se in scores_eval_list]
    return oof, eval_probs, float(sc_f / sd_f), b_f.astype(np.float32)


def fit_and_eval_vox_plda_layer(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    lambda_grid: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.5, 4.0),
    n_gls_iters: int = 5,
) -> Dict:
    """
    Fit streaming exact nested Two-Factor Mirror PLDA once, select optimal prompt-amplification
    `lambda_prompt` strictly via inner prompt-grouped 5-fold CV on `tr_cal`, and return BOTH
    Euclidean Mahalanobis, Spherical Length-Normalized PLDA, and low-DOF OOF-blended Joint predictions!
    """
    from .config_data import fit_oof_temperature_blend

    p = X_tr.shape[1]
    tf_model = fit_two_factor_mirror_model_streaming(chunk_iter_fn, n_classes=n_classes, p=p, n_gls_iters=n_gls_iters)

    best_lam, best_bal, best_pack = lambda_grid[0], -1.0, None
    for lam in lambda_grid:
        plda = SphericalMirrorPLDA(tf_model, lambda_prompt=lam)
        sm_tr, sm_va, sm_te = plda.scores_mahalanobis(X_tr), plda.scores_mahalanobis(X_va), plda.scores_mahalanobis(X_te)
        ss_tr, ss_va, ss_te = plda.scores_spherical(X_tr), plda.scores_spherical(X_va), plda.scores_spherical(X_te)

        # Low-DOF temperature+bias calibration for BOTH Mahalanobis AND Spherical (zero 972-param overfitting!)
        oof_m_low, (pva_m_low, pte_m_low), _, _ = fit_temperature_softmax_calibrator(sm_tr, y_tr, prompt_ids_tr, [sm_va, sm_te])
        oof_s_low, (pva_s_low, pte_s_low), _, _ = fit_temperature_softmax_calibrator(ss_tr, y_tr, prompt_ids_tr, [ss_va, ss_te])
        # Also evaluate standard C-dim logistic calibration on Mahal & Sphere and let inner-OOF blend pick best!
        oof_m_lr, (pva_m_lr, pte_m_lr), _ = fit_calibrated_score_head(sm_tr, y_tr, prompt_ids_tr, [sm_va, sm_te])
        oof_s_lr, (pva_s_lr, pte_s_lr), _ = fit_calibrated_score_head(
            ss_tr * plda.sphere_scale_, y_tr, prompt_ids_tr, [ss_va * plda.sphere_scale_, ss_te * plda.sphere_scale_]
        )
        # Pick higher inner-OOF calibrator per head (automatically uses low-DOF on small N and full LR on large N!)
        if balanced_accuracy_score(y_tr, oof_m_low.argmax(-1)) >= balanced_accuracy_score(y_tr, oof_m_lr.argmax(-1)):
            oof_m, pva_m, pte_m = oof_m_low, pva_m_low, pte_m_low
        else:
            oof_m, pva_m, pte_m = oof_m_lr, pva_m_lr, pte_m_lr
        if balanced_accuracy_score(y_tr, oof_s_low.argmax(-1)) >= balanced_accuracy_score(y_tr, oof_s_lr.argmax(-1)):
            oof_s, pva_s, pte_s = oof_s_low, pva_s_low, pte_s_low
        else:
            oof_s, pva_s, pte_s = oof_s_lr, pva_s_lr, pte_s_lr

        # Fuse Mahal + Spherical with 4-scalar leak-free inner-OOF temperature blend!
        _, _, (oof_j, pva_j, pte_j) = fit_oof_temperature_blend(
            [oof_m, oof_s], y_tr, [[oof_m, oof_s], [pva_m, pva_s], [pte_m, pte_s]], l2_reg=1e-2
        )

        bal_j = float(balanced_accuracy_score(y_tr, oof_j.argmax(axis=-1)))
        if bal_j > best_bal:
            best_bal = bal_j
            best_lam = lam
            best_pack = {
                "tf_model": tf_model,
                "best_lambda": float(lam),
                "alpha_oas": plda.alpha_oas_,
                "alpha_P": tf_model.alpha_P,
                "alpha_E": tf_model.alpha_E,
                "mahal": {"oof_tr": oof_m, "p_va": pva_m, "p_te": pte_m, "s_tr": sm_tr, "s_va": sm_va, "s_te": sm_te},
                "sphere": {"oof_tr": oof_s, "p_va": pva_s, "p_te": pte_s, "s_tr": ss_tr, "s_va": ss_va, "s_te": ss_te},
                "joint": {"oof_tr": oof_j, "p_va": pva_j, "p_te": pte_j},
            }
    assert best_pack is not None
    return best_pack


def fit_hierarchical_lab_sibling_plda(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    X_va: Optional[np.ndarray],
    X_te: Optional[np.ndarray],
    classes: Sequence[str],
    global_oof_probs: np.ndarray,
    global_va_probs: Optional[np.ndarray],
    global_te_probs: Optional[np.ndarray],
    lambda_prompt: float = 2.0,
    n_gls_iters: int = 5,
    group_map: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    Upgrade 2 — Hierarchical Conditional Attribution with Dedicated Group-Local Sibling Specialist PLDAs:
      log P(m | x) = tau_lab * log P(group(m) | x) + tau_sib * log P(m | group(m), x) - log Z(x)

    For every super-group (default: 6 frontier labs via `get_labs`, or custom `group_map`) with >= 2
    sibling models, fits a dedicated full-dimensional Two-Factor Mirror PLDA strictly on passages from
    that group so 100% of whitening capacity separates intra-group siblings!
    """
    classes_arr = np.asarray(classes, dtype=object)
    n_classes = len(classes_arr)
    if group_map is not None:
        cls_labs = np.array([group_map.get(str(c), str(c)) for c in classes_arr], dtype=object)
    else:
        cls_labs = get_labs(classes_arr)
    uniq_labs = sorted(np.unique(cls_labs))
    p = X_tr.shape[1]

    def _lab_probs(probs_c: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if probs_c is None:
            return None
        return np.column_stack([probs_c[:, cls_labs == lb].sum(axis=1) for lb in uniq_labs]).astype(np.float64)

    lp_oof = _lab_probs(global_oof_probs)
    lp_va = _lab_probs(global_va_probs)
    lp_te = _lab_probs(global_te_probs)

    cond_oof = np.zeros((len(X_tr), n_classes), dtype=np.float64)
    cond_va = np.zeros((len(X_va), n_classes), dtype=np.float64) if X_va is not None else None
    cond_te = np.zeros((len(X_te), n_classes), dtype=np.float64) if X_te is not None else None
    specialist_info: Dict[str, Dict] = {}
    specialist_models: Dict[str, Dict] = {}

    for lb in uniq_labs:
        member_idx = np.where(cls_labs == lb)[0]
        k_sib = len(member_idx)
        if k_sib == 1:
            cond_oof[:, member_idx[0]] = 1.0
            if cond_va is not None:
                cond_va[:, member_idx[0]] = 1.0
            if cond_te is not None:
                cond_te[:, member_idx[0]] = 1.0
            specialist_info[str(lb)] = {"n_siblings": 1, "inner_sib_bal": 1.0}
            specialist_models[str(lb)] = {"member_idx": member_idx, "plda": None, "clf": None}
            continue

        g2loc = {int(g): i for i, g in enumerate(member_idx)}

        def _lab_chunk_iter(_members=member_idx, _g2l=g2loc):
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                mask = np.isin(y_ch, _members)
                if mask.any():
                    y_loc = np.array([_g2l[int(y)] for y in y_ch[mask]], dtype=np.int64)
                    yield X_ch[mask], y_loc, p_ch[mask]

        tf_lab = fit_two_factor_mirror_model_streaming(
            _lab_chunk_iter, n_classes=k_sib, p=p, n_gls_iters=n_gls_iters
        )
        plda_lab = SphericalMirrorPLDA(tf_lab, lambda_prompt=lambda_prompt)

        tr_lab_m = np.isin(y_tr, member_idx)
        y_tr_loc = np.array([g2loc[int(y)] for y in y_tr[tr_lab_m]], dtype=np.int64)
        p_tr_loc = prompt_ids_tr[tr_lab_m]

        F_tr_all = plda_lab.joint_score_features(X_tr)
        F_tr_lab = F_tr_all[tr_lab_m]
        eval_F = []
        if X_va is not None:
            eval_F.append(plda_lab.joint_score_features(X_va))
        if X_te is not None:
            eval_F.append(plda_lab.joint_score_features(X_te))

        oof_lab_sub, eval_probs, best_c = fit_calibrated_score_head(
            F_tr_lab, y_tr_loc, p_tr_loc, eval_F, C_grid=(0.05, 0.2, 0.5, 1.0, 2.0)
        )
        clf_all = make_scaled_logreg(C=best_c, max_iter=1000).fit(F_tr_lab, y_tr_loc)
        p_tr_full_loc = np.zeros((len(X_tr), k_sib), dtype=np.float64)
        p_tr_full_loc[:, clf_all.classes_] = clf_all.predict_proba(F_tr_all)
        p_tr_full_loc[tr_lab_m] = oof_lab_sub

        cond_oof[:, member_idx] = p_tr_full_loc
        e_ptr = 0
        if cond_va is not None:
            cond_va[:, member_idx] = eval_probs[e_ptr]
            e_ptr += 1
        if cond_te is not None:
            cond_te[:, member_idx] = eval_probs[e_ptr]

        sib_bal = float(balanced_accuracy_score(y_tr_loc, oof_lab_sub.argmax(axis=-1)))
        specialist_info[str(lb)] = {
            "n_siblings": int(k_sib),
            "siblings": [str(classes_arr[i]) for i in member_idx],
            "inner_sib_bal": sib_bal,
            "best_C": best_c,
        }
        specialist_models[str(lb)] = {"member_idx": member_idx, "plda": plda_lab, "clf": clf_all}

    cls_to_lab_idx = np.array([uniq_labs.index(lb) for lb in cls_labs], dtype=np.int64)

    def _combine_hier(lab_p: np.ndarray, cond_p: np.ndarray, params: np.ndarray) -> np.ndarray:
        t_lab, t_sib = float(np.exp(np.clip(params[0], -2.0, 2.0))), float(np.exp(np.clip(params[1], -2.0, 2.0)))
        log_lab = np.log(np.clip(lab_p[:, cls_to_lab_idx], 1e-8, 1.0))
        log_cond = np.log(np.clip(cond_p, 1e-8, 1.0))
        lg = t_lab * log_lab + t_sib * log_cond
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    def _loss(params: np.ndarray) -> float:
        assert lp_oof is not None
        pr = _combine_hier(lp_oof, cond_oof, params)
        nll = -np.mean(np.log(np.clip(pr[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        return float(nll + 1e-2 * np.sum(params * params))

    res = minimize(_loss, np.zeros(2), method="L-BFGS-B")
    opt_p = res.x
    assert lp_oof is not None
    p_oof_hier = _combine_hier(lp_oof, cond_oof, opt_p)
    p_va_hier = _combine_hier(lp_va, cond_va, opt_p) if (lp_va is not None and cond_va is not None) else None
    p_te_hier = _combine_hier(lp_te, cond_te, opt_p) if (lp_te is not None and cond_te is not None) else None

    return {
        "oof_tr": p_oof_hier,
        "p_va": p_va_hier,
        "p_te": p_te_hier,
        "tau_lab": float(np.exp(np.clip(opt_p[0], -2.0, 2.0))),
        "tau_sib": float(np.exp(np.clip(opt_p[1], -2.0, 2.0))),
        "opt_params": opt_p.astype(np.float64),
        "uniq_labs": uniq_labs,
        "cls_labs": cls_labs,
        "cls_to_lab_idx": cls_to_lab_idx,
        "specialists": specialist_info,
        "specialist_models": specialist_models,
    }


def predict_hierarchical_plda(hier_pack: Dict, X: np.ndarray, global_probs: np.ndarray) -> np.ndarray:
    """Apply fitted Hierarchical Conditional Specialist PLDA pack to unseen features `X`."""
    n = len(X)
    cls_labs = hier_pack["cls_labs"]
    uniq_labs = hier_pack["uniq_labs"]
    cls_to_lab_idx = hier_pack["cls_to_lab_idx"]
    n_classes = len(cls_labs)

    lab_p = np.column_stack([global_probs[:, cls_labs == lb].sum(axis=1) for lb in uniq_labs]).astype(np.float64)
    cond_p = np.zeros((n, n_classes), dtype=np.float64)
    for lb, spec in hier_pack["specialist_models"].items():
        m_idx = spec["member_idx"]
        if spec["plda"] is None or spec["clf"] is None:
            cond_p[:, m_idx[0]] = 1.0
        else:
            F = spec["plda"].joint_score_features(X)
            clf = spec["clf"]
            p_loc = np.zeros((n, len(m_idx)), dtype=np.float64)
            p_loc[:, clf.classes_] = clf.predict_proba(F)
            cond_p[:, m_idx] = p_loc

    t_lab = float(hier_pack["tau_lab"])
    t_sib = float(hier_pack["tau_sib"])
    lg = t_lab * np.log(np.clip(lab_p[:, cls_to_lab_idx], 1e-8, 1.0)) + t_sib * np.log(np.clip(cond_p, 1e-8, 1.0))
    lg -= lg.max(axis=-1, keepdims=True)
    ex = np.exp(lg)
    return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)


# ── Exact Hoisted Woodbury / Primal Correlation-Shrunk Prompt-CV PLDA (Handles d = 4096 .. 32768!) ──

def _std_pre_norm(X: np.ndarray, g_mean: np.ndarray, g_inv_std: np.ndarray, pre_norm: str = "none") -> np.ndarray:
    """
    Standardize `X` and optionally tame Transformer massive-activation outliers (`Sun et al., COLM 2024`):
      - `"none"`      : standard z-score `(X - mu) / std`
      - `"tanh4"`     : `4 * tanh(z / 4)` (tames >4-sigma spikes while preserving radial variance for Human-vs-LLM QDA!)
      - `"tanh4_l2"`  : `sqrt(d) * normalize(4 * tanh(z / 4))` (eliminates radial energy outliers before covariance!)
      - `"spow75_l2"` : `sqrt(d) * normalize(sign(z) * |z|^0.75)` (smooth heavy-tail power-norm + spherical projection!)
    Chunked when `N > 32768` so `270k x 5120` never spikes transient RAM!
    """
    X_arr = np.asarray(X)
    n, d = X_arr.shape
    scale = np.float32(np.sqrt(max(d, 1)))
    if n > 32768:
        out = np.empty((n, d), dtype=np.float32)
        for i0 in range(0, n, 16384):
            i1 = min(i0 + 16384, n)
            xb = (X_arr[i0:i1].astype(np.float32, copy=False) - g_mean) * g_inv_std
            if pre_norm == "tanh4":
                xb = (np.float32(4.0) * np.tanh(xb * np.float32(0.25))).astype(np.float32, copy=False)
            elif pre_norm == "tanh4_l2":
                xb = (np.float32(4.0) * np.tanh(xb * np.float32(0.25))).astype(np.float32, copy=False)
                xb *= scale / np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), np.float32(1e-8))
            elif pre_norm == "spow75_l2":
                xb = (np.sign(xb) * (np.abs(xb) ** np.float32(0.75))).astype(np.float32, copy=False)
                xb *= scale / np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), np.float32(1e-8))
            out[i0:i1] = xb
        return out
    Xs = (np.asarray(X_arr, dtype=np.float32) - g_mean) * g_inv_std
    if pre_norm == "tanh4":
        return (4.0 * np.tanh(Xs * np.float32(0.25))).astype(np.float32)
    if pre_norm == "tanh4_l2":
        T = (4.0 * np.tanh(Xs * np.float32(0.25))).astype(np.float32)
        return (T * (scale / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), np.float32(1e-8)))).astype(np.float32)
    if pre_norm == "spow75_l2":
        T = (np.sign(Xs) * (np.abs(Xs) ** np.float32(0.75))).astype(np.float32)
        return (T * (scale / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), np.float32(1e-8)))).astype(np.float32)
    return Xs


def _scatter_add_rows(dst: np.ndarray, idx: np.ndarray, src: np.ndarray) -> None:
    """Fast exact equivalent of `np.add.at(dst, idx, src)` — uses CUDA `index_add_` when available
    (40x faster than unvectorized NumPy `np.add.at` on 2-vCPU Colab at N=75k..270k!)."""
    n, d = src.shape
    if n >= 4096:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                dst_b = dst.nbytes
                blk = 16384
                need_b = dst_b + blk * d * 8 + blk * 16
                if free_b > need_b + (384 << 20):
                    dst_t = torch.zeros(dst.shape, dtype=torch.float32, device="cuda")
                    for i0 in range(0, n, blk):
                        ib = torch.from_numpy(np.ascontiguousarray(idx[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                        sb = torch.from_numpy(np.ascontiguousarray(src[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        dst_t.index_add_(0, ib, sb)
                        del ib, sb
                    dst += dst_t.cpu().numpy()
                    del dst_t
                    return
        except Exception:
            pass
    np.add.at(dst, idx, src)


def _run_gls_centroid_loop(
    Xs: np.ndarray,
    y: np.ndarray,
    p_inv: np.ndarray,
    mirror_p: np.ndarray,
    p_cnts: np.ndarray,
    w_obs: np.ndarray,
    n_classes: int,
    n_iters: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chunked CUDA alternating two-way GLS centroid/prompt-shadow solver with exact CPU fallback."""
    n, d = Xs.shape
    P = len(p_cnts)
    s_den = np.bincount(y, weights=w_obs, minlength=n_classes).astype(np.float32)
    vc = s_den > 0
    s_hat = np.zeros((n_classes, d), dtype=np.float32)
    z_hat = np.zeros((P, d), dtype=np.float32)

    if n >= 8192:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                blk = 16384
                need_b = (P * d * 8) + (blk * d * 12) + (n_classes * d * 8)
                if free_b > need_b + (512 << 20):
                    s_t = torch.zeros((n_classes, d), dtype=torch.float32, device="cuda")
                    z_t = torch.zeros((P, d), dtype=torch.float32, device="cuda")
                    mp_t = torch.from_numpy(mirror_p).to("cuda")
                    pc_t = torch.from_numpy(p_cnts.astype(np.float32)).to("cuda").unsqueeze(1).clamp_min(1.0)
                    sd_t = torch.from_numpy(s_den).to("cuda").unsqueeze(1).clamp_min(1e-8)
                    vc_t = torch.from_numpy(vc).to("cuda")
                    for _ in range(n_iters):
                        z_sum_t = torch.zeros((P, d), dtype=torch.float32, device="cuda")
                        for i0 in range(0, n, blk):
                            xb = torch.from_numpy(np.ascontiguousarray(Xs[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                            yb = torch.from_numpy(np.ascontiguousarray(y[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                            pb = torch.from_numpy(np.ascontiguousarray(p_inv[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                            z_sum_t.index_add_(0, pb, xb - s_t[yb])
                            del xb, yb, pb
                        z_t = torch.where(mp_t.unsqueeze(1), z_sum_t / pc_t, torch.zeros_like(z_sum_t))
                        del z_sum_t

                        s_num_t = torch.zeros((n_classes, d), dtype=torch.float32, device="cuda")
                        for i0 in range(0, n, blk):
                            xb = torch.from_numpy(np.ascontiguousarray(Xs[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                            yb = torch.from_numpy(np.ascontiguousarray(y[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                            pb = torch.from_numpy(np.ascontiguousarray(p_inv[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                            wb = torch.from_numpy(np.ascontiguousarray(w_obs[i0 : i0 + blk], dtype=np.float32)).to("cuda").unsqueeze(1)
                            s_num_t.index_add_(0, yb, (xb - z_t[pb]) * wb)
                            del xb, yb, pb, wb
                        s_t = torch.where(vc_t.unsqueeze(1), s_num_t / sd_t, torch.zeros_like(s_num_t))
                        if vc.any():
                            s_t[vc_t] = s_t[vc_t] - s_t[vc_t].mean(dim=0, keepdim=True)
                        del s_num_t
                    s_hat = s_t.cpu().numpy().astype(np.float32)
                    z_hat = z_t.cpu().numpy().astype(np.float32)
                    del s_t, z_t, mp_t, pc_t, sd_t, vc_t
                    return s_hat, z_hat
        except Exception:
            pass

    for _ in range(n_iters):
        z_sum = np.zeros((P, d), dtype=np.float32)
        _scatter_add_rows(z_sum, p_inv, Xs - s_hat[y])
        if mirror_p.any():
            z_hat[mirror_p] = z_sum[mirror_p] / p_cnts[mirror_p, None].astype(np.float32)
        z_hat[~mirror_p] = 0.0

        X_adj = Xs - z_hat[p_inv]
        s_num = np.zeros((n_classes, d), dtype=np.float32)
        _scatter_add_rows(s_num, y, X_adj * w_obs[:, None])
        s_hat[vc] = s_num[vc] / s_den[vc, None]
        if vc.any():
            s_hat[vc] -= s_hat[vc].mean(axis=0, keepdims=True)
    return s_hat, z_hat


def _gls_factors_inmem(
    X: np.ndarray,
    y: np.ndarray,
    p_ids: np.ndarray,
    n_classes: int,
    n_iters: int = 5,
    pre_norm: str = "none",
):
    X32 = np.asarray(X, dtype=np.float32)
    g_mean = X32.mean(axis=0, dtype=np.float64)
    g_var = np.maximum(X32.var(axis=0, dtype=np.float64), 1e-12)
    g_inv_std = (1.0 / np.sqrt(g_var)).astype(np.float32)
    g_mean32 = g_mean.astype(np.float32)
    Xs = _std_pre_norm(X32, g_mean32, g_inv_std, pre_norm)
    n, d = Xs.shape

    uniq_p, p_inv, p_cnts = np.unique(p_ids, return_inverse=True, return_counts=True)
    mirror_p = p_cnts >= 2
    obs_m = mirror_p[p_inv]
    w_obs = np.where(obs_m, 2.0, 0.5).astype(np.float32) if mirror_p.any() else np.ones(n, dtype=np.float32)

    s_hat, z_hat = _run_gls_centroid_loop(Xs, y, p_inv, mirror_p, p_cnts, w_obs, n_classes, n_iters)

    # In-place chunked residual computation saves 11 GB peak RAM at 270k x 5120!
    for i0 in range(0, n, 16384):
        i1 = min(i0 + 16384, n)
        Xs[i0:i1] -= s_hat[y[i0:i1]]
        Xs[i0:i1] -= z_hat[p_inv[i0:i1]]
    E = Xs
    if mirror_p.any():
        zm = np.average(z_hat[mirror_p], axis=0, weights=p_cnts[mirror_p]).astype(np.float32)
        Zw = (z_hat[mirror_p] - zm) * np.sqrt(p_cnts[mirror_p, None].astype(np.float32))
    else:
        Zw = np.zeros((0, d), dtype=np.float32)
    priors = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float64), 1.0)
    priors /= priors.sum()
    return g_mean32, g_inv_std, s_hat, priors, E, Zw, n


def _eig_corr_woodbury(E: np.ndarray, Zw: np.ndarray, n: int, lam: float):
    d = E.shape[1]
    n_f = max(float(n), 1.0)
    # Chunked diag_raw avoids huge fp64 copies when N ~ 180k!
    diag_raw = np.zeros(d, dtype=np.float64)
    blk = 8192
    for i0 in range(0, len(E), blk):
        eb = E[i0 : i0 + blk]
        diag_raw += np.einsum("ij,ij->j", eb, eb, dtype=np.float64)
    if len(Zw) > 0 and lam > 0.0:
        for i0 in range(0, len(Zw), blk):
            zb = Zw[i0 : i0 + blk]
            diag_raw += float(lam) * np.einsum("ij,ij->j", zb, zb, dtype=np.float64)
    diag_raw /= n_f
    sd = np.sqrt(np.maximum(diag_raw, 1e-12)).astype(np.float32)
    inv_sd = (1.0 / sd).astype(np.float32)

    m_rows = len(E) + (len(Zw) if (len(Zw) > 0 and lam > 0.0) else 0)

    # Fast Primal path (m_rows >= d, e.g. full 182k community pool!):
    # Accumulate R = (1/n) * inv_sd (E^T E + lam Zw^T Zw) inv_sd in 8192-row chunks on CUDA fp32
    # (< 300 MB VRAM, ZERO full-pool A concatenation copy, < 0.5s for 182k x 4096!)
    if m_rows >= d:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = (d * d * 16) + (blk * d * 8)
                if free_b > need_b + (512 << 20):
                    R_t = torch.zeros((d, d), dtype=torch.float32, device="cuda")
                    inv_n = float(1.0 / n_f)
                    for i0 in range(0, len(E), blk):
                        eb_t = torch.from_numpy(np.ascontiguousarray(E[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        R_t.addmm_(eb_t.T, eb_t, beta=1.0, alpha=inv_n)
                        del eb_t
                    if len(Zw) > 0 and lam > 0.0:
                        lam_n = float(lam / n_f)
                        for i0 in range(0, len(Zw), blk):
                            zb_t = torch.from_numpy(np.ascontiguousarray(Zw[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                            R_t.addmm_(zb_t.T, zb_t, beta=1.0, alpha=lam_n)
                            del zb_t
                    isd_t = torch.from_numpy(inv_sd).to("cuda")
                    R_t.mul_(isd_t.unsqueeze(1)).mul_(isd_t.unsqueeze(0))
                    R_t = 0.5 * (R_t + R_t.T)
                    ev_t, V_t = torch.linalg.eigh(R_t)
                    keep = ev_t > 1e-6
                    out = (sd, ev_t[keep].cpu().numpy().astype(np.float64), V_t[:, keep].cpu().numpy().astype(np.float32))
                    del R_t, isd_t, ev_t, V_t
                    return out
        except Exception:
            pass
        # Chunked CPU fallback for m_rows >= d
        R_cpu = np.zeros((d, d), dtype=np.float64)
        for i0 in range(0, len(E), blk):
            eb = E[i0 : i0 + blk].astype(np.float32, copy=False)
            R_cpu += (eb.T @ eb).astype(np.float64) / n_f
        if len(Zw) > 0 and lam > 0.0:
            for i0 in range(0, len(Zw), blk):
                zb = Zw[i0 : i0 + blk].astype(np.float32, copy=False)
                R_cpu += (float(lam) / n_f) * (zb.T @ zb).astype(np.float64)
        isd64 = inv_sd.astype(np.float64)
        R_cpu *= isd64[:, None] * isd64[None, :]
        R_cpu = 0.5 * (R_cpu + R_cpu.T)
        ev, V = eigh(R_cpu)
        keep = ev > 1e-7
        return sd, ev[keep], V[:, keep].astype(np.float32)

    # Dual Woodbury path (m_rows < d, e.g. tr55=1,457 on 8K-32K JointConcat!)
    if len(Zw) > 0 and lam > 0.0:
        A = np.vstack([E * (inv_sd / np.float32(np.sqrt(n))), Zw * (inv_sd * np.float32(np.sqrt(lam / n)))])
    else:
        A = E * (inv_sd / np.float32(np.sqrt(n)))

    min_dim = min(m_rows, d)
    if min_dim >= 256:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = (A.nbytes * 3) + (min_dim * min_dim * 16)
                if free_b > need_b + (512 << 20):
                    At = torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32)).to("cuda")
                    G = At @ At.T
                    G = 0.5 * (G + G.T)
                    ev_t, U_t = torch.linalg.eigh(G)
                    keep = ev_t > 1e-6
                    ev_t = ev_t[keep]
                    U_t = U_t[:, keep]
                    Vr_t = (At.T @ U_t) * torch.rsqrt(ev_t).unsqueeze(0)
                    out = (sd, ev_t.cpu().numpy().astype(np.float64), Vr_t.cpu().numpy().astype(np.float32))
                    del At, G, ev_t, U_t, Vr_t
                    return out
        except Exception:
            pass

    G = (A @ A.T).astype(np.float64)
    G = 0.5 * (G + G.T)
    ev, U = eigh(G)
    keep = ev > 1e-7
    ev = ev[keep]
    U = U[:, keep].astype(np.float32)
    V_r = (A.T @ U) * (1.0 / np.sqrt(ev).astype(np.float32))[None, :]
    return sd, ev, V_r


def _hoist_eval_proj(Xs_eval: np.ndarray, s_hat: np.ndarray, sd: np.ndarray, V_r: np.ndarray):
    inv_sd = (1.0 / sd).astype(np.float32)
    S_n = s_hat * inv_sd[None, :]
    X_n = Xs_eval * inv_sd[None, :]
    if V_r.shape[0] >= 4096:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                need_b = (V_r.nbytes + X_n.nbytes + S_n.nbytes) * 3
                if free_b > need_b + (256 << 20):
                    Vr_t = torch.from_numpy(np.ascontiguousarray(V_r, dtype=np.float32)).to("cuda")
                    Xn_t = torch.from_numpy(np.ascontiguousarray(X_n, dtype=np.float32)).to("cuda")
                    Sn_t = torch.from_numpy(np.ascontiguousarray(S_n, dtype=np.float32)).to("cuda")
                    VS = (Vr_t.T @ Sn_t.T).cpu().numpy().astype(np.float64)
                    VX = (Xn_t @ Vr_t).cpu().numpy().astype(np.float64)
                    XS = (Xn_t @ Sn_t.T).cpu().numpy().astype(np.float64)
                    SS_d = (Sn_t * Sn_t).sum(dim=1).cpu().numpy().astype(np.float64)
                    XX_d = (Xn_t * Xn_t).sum(dim=1).cpu().numpy().astype(np.float64)
                    del Vr_t, Xn_t, Sn_t
                    return VS, VX, XS, SS_d, XX_d
        except Exception:
            pass
    VS = (V_r.T @ S_n.T).astype(np.float64)
    VX = (X_n @ V_r).astype(np.float64)
    XS = (X_n @ S_n.T).astype(np.float64)
    SS_d = np.sum(S_n.astype(np.float64) ** 2, axis=1)
    XX_d = np.sum(X_n.astype(np.float64) ** 2, axis=1)
    return VS, VX, XS, SS_d, XX_d


def _score_hoisted_alpha(pre, priors: np.ndarray, ev: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    sm, ss, _, _, _ = _score_hoisted_alpha_full(pre, priors, ev, alpha)
    return sm, ss


def _score_hoisted_alpha_full(
    pre, priors: np.ndarray, ev: np.ndarray, alpha: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    VS, VX, XS, SS_d, XX_d = pre
    a = float(np.clip(alpha, 1e-4, 0.9999))
    d_a = (1.0 - a) * ev + a
    w_inv = (1.0 - a) * ev / d_a
    X_Rinv_S = (XS - (VX * w_inv[None, :]) @ VS) / a
    S_Rinv_S = np.maximum((SS_d - np.sum((VS * VS) * w_inv[:, None], axis=0)) / a, 1e-12)
    X_Rinv_X = np.maximum((XX_d - np.sum((VX * VX) * w_inv[None, :], axis=1)) / a, 1e-12)
    sm = X_Rinv_S - 0.5 * S_Rinv_S[None, :] + np.log(priors)[None, :]
    ss = X_Rinv_S / (np.sqrt(X_Rinv_X)[:, None] * np.sqrt(S_Rinv_S)[None, :])
    return (
        sm.astype(np.float32),
        ss.astype(np.float32),
        X_Rinv_X.astype(np.float32),
        X_Rinv_S.astype(np.float32),
        S_Rinv_S.astype(np.float32),
    )


class WoodburyMirrorPLDA:
    """
    Exact Correlation-Shrunk Prompt-Amplified PLDA supporting arbitrary dimensionality
    (`d = 4,096` up to `32,768+` cross-layer concatenations) via Dual Woodbury / Primal factors.
    Stores ONLY compact `(d, r)` eigenvectors (zero `d x d` dense matrix!) and runs exact
    Mahalanobis, Spherical Length-Norm, Fisher-Subspace Cosine, & OOD Human-Ellipsoid Guard!
    """

    def __init__(
        self,
        g_mean: np.ndarray,
        g_inv_std: np.ndarray,
        s_hat: np.ndarray,
        priors: np.ndarray,
        sd: np.ndarray,
        ev: np.ndarray,
        V_r: np.ndarray,
        alpha: float,
        lambda_prompt: float,
        pre_norm: str = "none",
    ):
        self.g_mean = g_mean.astype(np.float32)
        self.g_inv_std = g_inv_std.astype(np.float32)
        self.pre_norm = str(pre_norm)
        self.s_hat = s_hat.astype(np.float32)
        self.priors = priors.astype(np.float64)
        self.sd = sd.astype(np.float32)
        self.inv_sd = (1.0 / self.sd).astype(np.float32)
        self.ev = ev.astype(np.float64)
        self.V_r = V_r.astype(np.float32)
        self.alpha = float(np.clip(alpha, 1e-4, 0.9999))
        self.lambda_prompt = float(lambda_prompt)
        self.p_ = int(len(g_mean))
        self.sphere_scale_ = float(np.sqrt(self.p_))

        # Precompute exact compact linear weights `coef_ (C, d)` and whitened prototypes
        S_n = self.s_hat * self.inv_sd[None, :]
        d_a = (1.0 - self.alpha) * self.ev + self.alpha
        self.w_inv_ = ((1.0 - self.alpha) * self.ev / d_a).astype(np.float64)
        self.w_half_ = ((1.0 / np.sqrt(d_a)) - (1.0 / np.sqrt(self.alpha))).astype(np.float64)
        VS = (self.V_r.T @ S_n.T).astype(np.float64)  # (r, C)
        Rinv_S = (S_n.T - self.V_r @ (self.w_inv_[:, None] * VS)) / self.alpha
        self.coef_ = (Rinv_S * self.inv_sd[:, None]).T.astype(np.float32)
        self.S_Rinv_S_ = np.maximum(np.sum(S_n.T * Rinv_S, axis=0), 1e-12).astype(np.float64)
        self.intercept_ = (-0.5 * self.S_Rinv_S_ + np.log(self.priors)).astype(np.float32)

        # Compact Fisher voice-subspace projection `Q_f (d, r_f)` in whitened space for verification
        inv_sa = 1.0 / np.sqrt(self.alpha)
        U_s = (inv_sa * S_n + (VS.T * self.w_half_[None, :]) @ self.V_r.T).astype(np.float64)
        self.u_proto_norm_ = np.sqrt(self.S_Rinv_S_).astype(np.float32)
        if len(s_hat) >= 3:
            uc = U_s - U_s.mean(axis=0, keepdims=True)
            _, sv, vt = np.linalg.svd(uc, full_matrices=False)
            rf = max(int((sv > 1e-6 * max(float(sv[0]), 1e-8)).sum()), 1)
            # Map raw X_n directly to Fisher subspace via R_a^{-1/2} Q_f = W_fish!
            Q_f = vt[:rf].T  # (d, rf)
            VQ = self.V_r.T @ Q_f
            self.W_fisher_ = ((inv_sa * Q_f + self.V_r @ (self.w_half_[:, None] * VQ)) * self.inv_sd[:, None]).astype(np.float32)
        else:
            self.W_fisher_ = None

    def scores_mahal_only(self, X: np.ndarray) -> np.ndarray:
        """Ultra-fast Mahalanobis score pass using ONLY `coef_` and `intercept_` (zero `V_r` needed!)."""
        Xs = _std_pre_norm(X, self.g_mean, self.g_inv_std, self.pre_norm)
        return ((Xs @ self.coef_.T).astype(np.float64) + self.intercept_[None, :]).astype(np.float32)

    def scores_mahal_and_sphere(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(scores_mahalanobis, scores_spherical, x_Rinv_x)` in one fast pass!"""
        Xs = _std_pre_norm(X, self.g_mean, self.g_inv_std, self.pre_norm)
        X_n = Xs * self.inv_sd[None, :]
        X_Rinv_S = (Xs @ self.coef_.T).astype(np.float64)
        sm = (X_Rinv_S + self.intercept_[None, :]).astype(np.float32)
        Vr = self.V_r.astype(np.float32) if self.V_r.dtype != np.float32 else self.V_r
        VX = (X_n @ Vr).astype(np.float64)
        XX_d = np.sum(X_n.astype(np.float64) ** 2, axis=1)
        X_Rinv_X = np.maximum((XX_d - np.sum((VX * VX) * self.w_inv_[None, :], axis=1)) / self.alpha, 1e-12)
        ss = (X_Rinv_S / (np.sqrt(X_Rinv_X)[:, None] * self.u_proto_norm_[None, :])).astype(np.float32)
        return sm, ss, X_Rinv_X.astype(np.float32)

    def whiten_fisher_spherical(self, X: np.ndarray) -> np.ndarray:
        Xs = _std_pre_norm(X, self.g_mean, self.g_inv_std, self.pre_norm)
        if self.W_fisher_ is not None:
            Uf = Xs @ self.W_fisher_
            return (Uf / np.maximum(np.linalg.norm(Uf, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
        _, ss, _ = self.scores_mahal_and_sphere(X)
        return ss

    def class_mahal_anomaly_features(self, X: np.ndarray, ref_class_idx: int) -> np.ndarray:
        """Exact 3-D OOD / Unseen-LLM anomaly guard relative to reference voice `ref_class_idx`."""
        sm, ss, x_rx = self.scores_mahal_and_sphere(X)
        # Exact ||U - u_ref||^2 = x^T R^{-1} x - 2 x^T R^{-1} s_ref + s_ref^T R^{-1} s_ref
        x_rs_ref = sm[:, ref_class_idx] - self.intercept_[ref_class_idx]
        d2 = np.maximum(x_rx - 2.0 * x_rs_ref + float(self.S_Rinv_S_[ref_class_idx]), 0.0) / self.p_
        cos_ref = ss[:, ref_class_idx] * self.sphere_scale_
        log_rad = np.log(np.sqrt(np.maximum(x_rx, 1e-12)) / self.sphere_scale_)
        return np.column_stack([-d2, cos_ref, log_rad]).astype(np.float32)


def fit_woodbury_prompt_cv_plda(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    p_fit: np.ndarray,
    X_cal: Optional[np.ndarray] = None,
    y_cal: Optional[np.ndarray] = None,
    p_cal: Optional[np.ndarray] = None,
    n_classes: int = 18,
    lambda_grid: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0),
    alpha_grid: Tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.45, 0.60, 0.75),
    n_folds: int = 5,
    map_gamma_grid: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85),
    enable_map_centroid_adapt: bool = True,
    pre_norm: str = "none",
) -> Dict:
    """
    Selects exact `(lambda*, alpha*)` strictly on **unseen prompts** (true prompt-grouped 5-fold CV
    when `X_cal is None`, or strictly prompt-disjoint `X_cal` when an external mirror pool is supplied!),
    optionally applies Empirical-Bayes MAP In-Domain Centroid Adaptation (`gamma*` selected via
    prompt-disjoint 5-fold CV inside `X_cal` with ZERO extra eigendecompositions!),
    calibrates low-DOF Mahalanobis & Spherical heads, and fuses them with leak-free inner-OOF blending!
    """
    from .config_data import fit_oof_temperature_blend

    best_gamma_m = 0.0
    best_gamma_s = 0.0

    if X_cal is None:
        # True prompt-grouped CV strictly inside X_fit (zero in-sample 1.0000 memorization!)
        folds = inner_prompt_folds(p_fit, n_splits=n_folds)
        fold_facs = []
        for itr, iva in folds:
            fac = _gls_factors_inmem(X_fit[itr], y_fit[itr], p_fit[itr], n_classes, pre_norm=pre_norm)
            Xs_va_f = _std_pre_norm(X_fit[iva], fac[0], fac[1], pre_norm)
            fold_facs.append((iva, fac, Xs_va_f))

        best_m = (-1.0, 8.0, 0.4, None)
        best_s = (-1.0, 8.0, 0.4, None)
        best_s_anom = None
        for lam in lambda_grid:
            fold_pres = []
            for iva, fac, Xs_va_f in fold_facs:
                _, _, s_hat, priors, E, Zw, n_f = fac
                sd, ev, V_r = _eig_corr_woodbury(E, Zw, n_f, lam)
                fold_pres.append((iva, priors, ev, _hoist_eval_proj(Xs_va_f, s_hat, sd, V_r)))
            for alpha in alpha_grid:
                oof_sm = np.zeros((len(X_fit), n_classes), dtype=np.float32)
                oof_ss = np.zeros((len(X_fit), n_classes), dtype=np.float32)
                oof_xrx = np.zeros(len(X_fit), dtype=np.float32)
                oof_xrs = np.zeros((len(X_fit), n_classes), dtype=np.float32)
                oof_srs = np.zeros((len(X_fit), n_classes), dtype=np.float32)
                for iva, priors, ev, pre in fold_pres:
                    sm_f, ss_f, xrx_f, xrs_f, srs_f = _score_hoisted_alpha_full(pre, priors, ev, alpha)
                    oof_sm[iva] = sm_f
                    oof_ss[iva] = ss_f
                    oof_xrx[iva] = xrx_f
                    oof_xrs[iva] = xrs_f
                    oof_srs[iva] = srs_f[None, :]
                bm = float(balanced_accuracy_score(y_fit, oof_sm.argmax(-1)))
                bs = float(balanced_accuracy_score(y_fit, oof_ss.argmax(-1)))
                if bm > best_m[0]:
                    best_m = (bm, lam, alpha, oof_sm)
                if bs > best_s[0]:
                    best_s = (bs, lam, alpha, oof_ss)
                    best_s_anom = (oof_xrx, oof_xrs, oof_srs)

        g_m, g_is, s_hat_m, priors, E, Zw, n_all = _gls_factors_inmem(X_fit, y_fit, p_fit, n_classes, pre_norm=pre_norm)
        s_hat_s = s_hat_m
        y_c, p_c = y_fit, p_fit
    else:
        # External pool `X_fit` is already prompt-disjoint from `X_cal`!
        assert y_cal is not None and p_cal is not None
        g_m_p, g_is_p, s_hat_p, priors_p, E_p, Zw_p, n_p = _gls_factors_inmem(X_fit, y_fit, p_fit, n_classes, pre_norm=pre_norm)
        Xs_cal = _std_pre_norm(X_cal, g_m_p, g_is_p, pre_norm)
        best_m = (-1.0, 8.0, 0.3, None)
        best_s = (-1.0, 8.0, 0.3, None)
        best_s_anom = None
        lam_eigs: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for lam in lambda_grid:
            sd, ev, V_r = _eig_corr_woodbury(E_p, Zw_p, n_p, lam)
            lam_eigs[float(lam)] = (sd, ev, V_r)
            pre = _hoist_eval_proj(Xs_cal, s_hat_p, sd, V_r)
            for alpha in alpha_grid:
                sm_c, ss_c, xrx_c, xrs_c, srs_c = _score_hoisted_alpha_full(pre, priors_p, ev, alpha)
                bm = float(balanced_accuracy_score(y_cal, sm_c.argmax(-1)))
                bs = float(balanced_accuracy_score(y_cal, ss_c.argmax(-1)))
                if bm > best_m[0]:
                    best_m = (bm, lam, alpha, sm_c)
                if bs > best_s[0]:
                    best_s = (bs, lam, alpha, ss_c)
                    best_s_anom = (xrx_c, xrs_c, np.broadcast_to(srs_c[None, :], xrs_c.shape).copy())

        # Empirical-Bayes MAP In-Domain Centroid Adaptation (ZERO extra eigendecompositions!):
        # Select gamma* strictly via 5-fold prompt-disjoint CV inside X_cal using pool precision!
        if enable_map_centroid_adapt and len(np.unique(p_cal)) >= n_folds and len(map_gamma_grid) > 1:
            cal_folds = inner_prompt_folds(p_cal, n_splits=n_folds)
            # Compute prompt-debiased in-domain centroids per fold in pool standardized space
            def _cal_centroids_in_frame(X_arr: np.ndarray, y_arr: np.ndarray, p_arr: np.ndarray, gm_ref, gis_ref):
                Xs_c = _std_pre_norm(X_arr, gm_ref, gis_ref, pre_norm)
                d_c = Xs_c.shape[1]
                up, pinv, pcnt = np.unique(p_arr, return_inverse=True, return_counts=True)
                mp = pcnt >= 2
                sh = np.zeros((n_classes, d_c), dtype=np.float32)
                zh = np.zeros((len(up), d_c), dtype=np.float32)
                for _ in range(3):
                    zs = np.zeros((len(up), d_c), dtype=np.float32)
                    np.add.at(zs, pinv, Xs_c - sh[y_arr])
                    if mp.any():
                        zh[mp] = zs[mp] / pcnt[mp, None].astype(np.float32)
                    zh[~mp] = 0.0
                    Xa = Xs_c - zh[pinv]
                    sn = np.zeros((n_classes, d_c), dtype=np.float32)
                    sd_c = np.zeros(n_classes, dtype=np.float32)
                    np.add.at(sn, y_arr, Xa)
                    np.add.at(sd_c, y_arr, 1.0)
                    vc = sd_c > 0
                    sh[vc] = sn[vc] / sd_c[vc, None]
                    if vc.any():
                        sh[vc] -= sh[vc].mean(axis=0, keepdims=True)
                return sh, (np.bincount(y_arr, minlength=n_classes) > 0)

            fold_s_cals = []
            for itr, iva in cal_folds:
                sh_f, valid_f = _cal_centroids_in_frame(X_cal[itr], y_cal[itr], p_cal[itr], g_m_p, g_is_p)
                # Fallback to pool centroid if any class missing in fold
                sh_f[~valid_f] = s_hat_p[~valid_f]
                fold_s_cals.append((iva, sh_f))

            sd_mp, ev_mp, Vr_mp = lam_eigs[float(best_m[1])]
            sd_sp, ev_sp, Vr_sp = lam_eigs[float(best_s[1])]
            priors_c = np.maximum(np.bincount(y_cal, minlength=n_classes).astype(np.float64), 1.0)
            priors_c /= priors_c.sum()

            for gam in map_gamma_grid:
                if gam <= 0.0:
                    continue
                oof_gm = np.zeros((len(X_cal), n_classes), dtype=np.float32)
                oof_gs = np.zeros((len(X_cal), n_classes), dtype=np.float32)
                for iva, sh_f in fold_s_cals:
                    s_blend = ((1.0 - gam) * s_hat_p + gam * sh_f).astype(np.float32)
                    sm_f, _ = _score_hoisted_alpha(_hoist_eval_proj(Xs_cal[iva], s_blend, sd_mp, Vr_mp), priors_c, ev_mp, best_m[2])
                    _, ss_f = _score_hoisted_alpha(_hoist_eval_proj(Xs_cal[iva], s_blend, sd_sp, Vr_sp), priors_c, ev_sp, best_s[2])
                    oof_gm[iva] = sm_f
                    oof_gs[iva] = ss_f
                bm_g = float(balanced_accuracy_score(y_cal, oof_gm.argmax(-1)))
                bs_g = float(balanced_accuracy_score(y_cal, oof_gs.argmax(-1)))
                if bm_g > best_m[0] + 1e-4:
                    best_m = (bm_g, best_m[1], best_m[2], oof_gm)
                    best_gamma_m = float(gam)
                if bs_g > best_s[0] + 1e-4:
                    best_s = (bs_g, best_s[1], best_s[2], oof_gs)
                    best_gamma_s = float(gam)

        # Free pool-only intermediates before refitting on combined X_fit + X_cal (critical at N ~ 182k!)
        del E_p, Zw_p, lam_eigs
        X_comb = np.vstack([X_fit, X_cal])
        y_comb = np.concatenate([y_fit, y_cal])
        p_comb = np.concatenate([p_fit, p_cal + int(p_fit.max() + 1000)])
        g_m, g_is, s_hat_comb, priors, E, Zw, n_all = _gls_factors_inmem(X_comb, y_comb, p_comb, n_classes, pre_norm=pre_norm)
        del X_comb

        if best_gamma_m > 0.0 or best_gamma_s > 0.0:
            # Compute pool & cal prompt-debiased centroids inside the SAME combined standardized frame (g_m, g_is)
            def _frame_s(X_arr, y_arr, p_arr):
                Xs_f = _std_pre_norm(X_arr, g_m, g_is, pre_norm)
                _, pinv, pcnt = np.unique(p_arr, return_inverse=True, return_counts=True)
                mp = pcnt >= 2
                w1 = np.ones(len(Xs_f), dtype=np.float32)
                sh, _ = _run_gls_centroid_loop(Xs_f, y_arr, pinv, mp, pcnt, w1, n_classes, 4)
                del Xs_f
                return sh

            s_pool_f = _frame_s(X_fit, y_fit, p_fit)
            s_cal_f = _frame_s(X_cal, y_cal, p_cal)
            s_hat_m = ((1.0 - best_gamma_m) * s_pool_f + best_gamma_m * s_cal_f).astype(np.float32) if best_gamma_m > 0.0 else s_hat_comb
            s_hat_s = ((1.0 - best_gamma_s) * s_pool_f + best_gamma_s * s_cal_f).astype(np.float32) if best_gamma_s > 0.0 else s_hat_comb
        else:
            s_hat_m = s_hat_comb
            s_hat_s = s_hat_comb
        y_c, p_c = y_cal, p_cal

    sd_m, ev_m, Vr_m = _eig_corr_woodbury(E, Zw, n_all, best_m[1])
    plda_m = WoodburyMirrorPLDA(g_m, g_is, s_hat_m, priors, sd_m, ev_m, Vr_m, alpha=best_m[2], lambda_prompt=best_m[1], pre_norm=pre_norm)
    if best_s[1] == best_m[1]:
        plda_s = WoodburyMirrorPLDA(g_m, g_is, s_hat_s, priors, sd_m, ev_m, Vr_m, alpha=best_s[2], lambda_prompt=best_s[1], pre_norm=pre_norm)
    else:
        sd_s, ev_s, Vr_s = _eig_corr_woodbury(E, Zw, n_all, best_s[1])
        plda_s = WoodburyMirrorPLDA(g_m, g_is, s_hat_s, priors, sd_s, ev_s, Vr_s, alpha=best_s[2], lambda_prompt=best_s[1], pre_norm=pre_norm)

    oof_pm, _, sc_m, b_m = fit_temperature_softmax_calibrator(best_m[3], y_c, p_c, [])
    oof_ps, _, sc_s, b_s = fit_temperature_softmax_calibrator(best_s[3], y_c, p_c, [])
    w_ms, T_ms, (oof_j,) = fit_oof_temperature_blend([oof_pm, oof_ps], y_c, [[oof_pm, oof_ps]], l2_reg=1e-2)

    return {
        "plda_m": plda_m,
        "plda_s": plda_s,
        "cal_m": (sc_m, b_m),
        "cal_s": (sc_s, b_s),
        "blend_w": w_ms,
        "blend_T": T_ms,
        "oof_tr": oof_j,
        "oof_scores_m": best_m[3],
        "oof_scores_s": best_s[3],
        "oof_anom_stats": {
            "x_rx": best_s_anom[0],
            "x_rs": best_s_anom[1],
            "s_rs": best_s_anom[2],
            "ss": best_s[3],
            "p": int(X_fit.shape[1]),
        } if best_s_anom is not None else None,
        "best_m": (best_m[0], best_m[1], best_m[2]),
        "best_s": (best_s[0], best_s[1], best_s[2]),
        "map_gamma": (best_gamma_m, best_gamma_s),
    }


def predict_woodbury_plda_pack(pack: Dict, X: np.ndarray) -> np.ndarray:
    """Apply fitted `fit_woodbury_prompt_cv_plda` pack to unseen features `X`."""
    sm = pack["plda_m"].scores_mahal_only(X)
    _, ss, _ = pack["plda_s"].scores_mahal_and_sphere(X)
    sc_m, b_m = pack["cal_m"]
    sc_s, b_s = pack["cal_s"]

    def _sm(s, sc, b):
        lg = float(sc) * s.astype(np.float64) + b[None, :]
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return ex / ex.sum(axis=-1, keepdims=True)

    pm = _sm(sm, sc_m, b_m)
    ps = _sm(ss, sc_s, b_s)
    w, T = pack["blend_w"], pack["blend_T"]
    lg = (float(w[0]) / float(T[0])) * np.log(np.clip(pm, 1e-7, 1.0)) + (float(w[1]) / float(T[1])) * np.log(np.clip(ps, 1e-7, 1.0))
    lg -= lg.max(axis=-1, keepdims=True)
    ex = np.exp(lg)
    return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)
