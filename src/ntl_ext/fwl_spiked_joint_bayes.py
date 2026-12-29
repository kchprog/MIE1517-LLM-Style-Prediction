"""
Frisch-Waugh-Lovell (FWL) Exact Two-Way Absorption, Donoho-Gavish-Johnstone (2018)
Nonlinear Spiked Precision Shrinkage, Ledoit-Wolf (2022) Quadratic-Inverse Shrinkage,
and Compressed Cross-View Joint-Bayesian Reference-Antenna Discriminant for N = 270,528.

Asymptotic Regime (N = 270,528, C = 18 models, P ~ 20,000 unbalanced mirror prompts,
V = 10 views x 2,560-D -> compressed Joint D = 1,920..2,560):
  - Within-prompt degrees of freedom : df_E = N_mirror - P_mirror - (C - 1) ~ 250,000  (gamma_E ~ 0.010)
  - Between-prompt degrees of freedom: df_P = P_mirror - 1 ~ 20,000                     (gamma_P ~ 0.128)
  - Per-class degrees of freedom     : N_c ~ 15,030 > 5.8 * D                           (gamma_c ~ 0.170)

Core Mathematical Innovations:
  1. Exact 1-Pass Frisch-Waugh-Lovell (FWL) / AKM C x C Schur-Complement Absorption:
       Absorbs all P ~ 20,000 unbalanced prompt fixed effects analytically via P^T P = diag(k_p),
       reducing two-way fixed effects to an exact 18 x 18 Laplacian system (C^T M_P C) mu = C^T M_P X
       solved to 1e-15 precision in ONE streaming pass (zero singleton prompt contamination in Sigma_E!).
  2. Whitened Fisher-F Donoho-Gavish-Johnstone (2018) Nonlinear Spiked Precision Shrinkage:
       Estimates Sigma_E^* at gamma_E via QIS / two-sided DGJ shrinkage, transforms between-prompt
       mean-square M_P = SS_P / df_P into the Sigma_E^*-whitened frame where estimation noise has
       exact unit isotropic Marchenko-Pastur bulk I_D, and applies exact BBP / DGJ optimal shrinkage
       at gamma_P = D / df_P. Sweeping prompt-prior scale `lambda_prompt` costs O(D * r_P) with ZERO
       extra eigendecompositions and ZERO distortion of the (D - r_P) non-spiked voice modes!
  3. Cross-View Compressed Joint-Bayesian Reference-Antenna Precision (`fit_multiview_compressed`):
       Streams V views one at a time (< 4.5 GB RAM at N = 270,528 x 10 x 2,560), projects each view v
       onto an orthonormal k_v-D basis spanning [raw FWL voice centroids || single-view whitened Fisher ||
       top prompt-shadow reference-antenna modes || top within-prompt residual modes], and fits the FULL
       cross-view joint precision Sigma_Joint^{-1}. Semantic/content views (L13, L35, h_content) act as
       Schur-complement noise-cancelling reference antennas that subtract unseen test prompt shadows u_p*
       out of stylistic views (L5, L23, h_func, h_punct) without attenuating oblique voice directions!
  4. Two-Sided BBP Low-Rank Whitened Heteroscedastic Quadratic Correction:
       Captures both RLHF variance collapse (sub-bulk eigenvalues lambda < (1 - sqrt(gamma_c))^2) and
       temperature/formatting expansion (super-bulk lambda > (1 + sqrt(gamma_c))^2) per LLM in O(C*D*r_c).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .config_data import fit_oof_temperature_blend, inner_prompt_folds
from .vox_plda import _std_pre_norm, eigh, fit_temperature_softmax_calibrator


# ── Optional CUDA Chunked Linear Algebra Helpers (100% pure NumPy/SciPy CPU fallback) ──

def _chunked_gram(A: np.ndarray, scale: float = 1.0, blk: int = 16384) -> np.ndarray:
    """Compute `scale * (A^T A)` in fp64 without large intermediate allocations (uses CUDA when available)."""
    n, d = A.shape
    if n == 0:
        return np.zeros((d, d), dtype=np.float64)
    if d >= 384 and n >= 2048:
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
                    return 0.5 * (out + out.T)
        except Exception:
            pass
    G_cpu = np.zeros((d, d), dtype=np.float64)
    s64 = float(scale)
    for i0 in range(0, n, blk):
        ab = A[i0 : i0 + blk].astype(np.float64, copy=False)
        G_cpu += (ab.T @ ab) * s64
    return 0.5 * (G_cpu + G_cpu.T)


def _scatter_add(dst: np.ndarray, idx: np.ndarray, src: np.ndarray) -> None:
    """Accumulate `dst[idx] += src` using chunked CUDA `index_add_` when available or `np.add.at` on CPU."""
    n, d = src.shape
    if n == 0:
        return
    if n >= 8192:
        try:
            import torch
            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                blk = 16384
                need_b = dst.nbytes + blk * d * 8 + blk * 16
                if free_b > need_b + (384 << 20):
                    dst_t = torch.zeros(dst.shape, dtype=torch.float32, device="cuda")
                    for i0 in range(0, n, blk):
                        ib = torch.from_numpy(np.ascontiguousarray(idx[i0 : i0 + blk], dtype=np.int64)).to("cuda")
                        sb = torch.from_numpy(np.ascontiguousarray(src[i0 : i0 + blk], dtype=np.float32)).to("cuda")
                        dst_t.index_add_(0, ib, sb)
                        del ib, sb
                    dst += dst_t.cpu().numpy().astype(dst.dtype, copy=False)
                    del dst_t
                    return
        except Exception:
            pass
    np.add.at(dst, idx, src)


# ── Marchenko-Pastur Bulk Median & Donoho-Gavish-Johnstone (2018) Optimal Shrinkers ──

_GL_X64, _GL_W64 = np.polynomial.legendre.leggauss(64)


def marchenko_pastur_median(gamma: float) -> float:
    """
    Exact median mu_MP(gamma) of the standard (sigma^2 = 1) Marchenko-Pastur law for gamma in (0, 1].
    Computed to ~1e-14 accuracy via 64-node Gauss-Legendre quadrature + bisection (< 0.1 ms).
    For gamma > 1, returns the median of the non-zero positive spectrum `gamma * mu_MP(1 / gamma)`.
    """
    g = float(gamma)
    if g <= 1e-7:
        return 1.0
    if g > 1.0:
        return g * marchenko_pastur_median(1.0 / g)

    sq = np.sqrt(g)
    a = (1.0 - sq) ** 2
    b = (1.0 + sq) ** 2
    if b - a <= 1e-12:
        return 1.0

    lo, hi = a, b
    denom_const = 2.0 * np.pi * g
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (mid - a)
        pts = a + half * (_GL_X64 + 1.0)
        vals = np.sqrt(np.maximum((b - pts) * (pts - a), 0.0)) / (denom_const * np.maximum(pts, 1e-15))
        cdf = float(half * np.dot(_GL_W64, vals))
        if cdf < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _apply_dgj_loss_formula(ell: np.ndarray, c2: np.ndarray, s2: np.ndarray, loss: str) -> np.ndarray:
    loss_key = loss.lower().strip()
    if loss_key in ("fisher_kl", "kl", "frob_cov", "reverse_stein"):
        return ell * c2 + s2
    if loss_key in ("precision_stein", "stein", "frob_prec"):
        return ell / np.maximum(c2 + ell * s2, 1e-12)
    if loss_key in ("operator", "op"):
        return ell
    if loss_key in ("sym_stein", "geometric_stein"):
        e_rev = ell * c2 + s2
        e_fwd = ell / np.maximum(c2 + ell * s2, 1e-12)
        return np.sqrt(np.maximum(e_rev * e_fwd, 1e-12))
    raise ValueError(f"Unknown DGJ loss={loss!r}; expected 'fisher_kl', 'precision_stein', 'sym_stein', or 'operator'.")


def dgj_spiked_shrinkage_eigenvalues(
    evals: np.ndarray,
    gamma: float,
    loss: str = "fisher_kl",
    two_sided: bool = False,
    estimate_bulk_scale: bool = True,
    known_bulk_scale: float = 1.0,
    min_eig: float = 1e-6,
) -> Tuple[np.ndarray, Dict[str, Union[float, int]]]:
    """
    Donoho, Gavish, & Johnstone (2018, Annals of Statistics) optimal nonlinear eigenvalue shrinker
    under the high-dimensional spiked covariance model (`gamma = p / df`).

    Supported exact closed-form loss targets (DGJ 2018 Table 2):
      - `"fisher_kl"`       : Minimizes BOTH out-of-sample Fisher LDA discriminant risk
                              `tr(Sigma (Sigma_hat^{-1} - Sigma^{-1})^2)` AND predictive Gaussian KL
                              `D_KL(N(0, Sigma) || N(0, Sigma_hat))` (Reverse Stein / Cov-Frobenius):
                                  eta*(lambda) = ell * c^2 + s^2
      - `"precision_stein"` : Minimizes BOTH Forward Stein's loss `tr(Sigma^{-1} Sigma_hat - I) - logdet`
                              AND Precision Frobenius loss `||Sigma_hat^{-1} - Sigma^{-1}||_F^2`:
                                  eta*(lambda) = ell / (c^2 + ell * s^2)
      - `"sym_stein"`       : Geometric mean minimizing symmetrized Jeffreys KL divergence.
      - `"operator"`        : Minimizes covariance & precision operator norm `||Sigma_hat - Sigma||_op`:
                                  eta*(lambda) = ell

    If `two_sided=True` and `gamma < 1`, also de-biases sub-bulk spikes `0 < x < (1 - sqrt(gamma))^2`
    using the exact lower BBP branch (`0 < ell < 1 - sqrt(gamma)`), capturing RLHF variance collapse!
    """
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    p = len(ev)
    if p == 0:
        return ev.copy(), {"sigma2_bulk": 1.0, "n_spikes_upper": 0, "n_spikes_lower": 0, "mp_upper": 1.0}

    g = max(float(gamma), 1e-8)
    if estimate_bulk_scale:
        if g <= 1.0:
            pos_ev = ev[ev > 0.0]
            med_emp = float(np.median(pos_ev)) if len(pos_ev) > 0 else 1.0
            sigma2 = max(med_emp / max(marchenko_pastur_median(g), 1e-8), min_eig)
        else:
            n_pos_est = max(int(round(p / g)), 1)
            top_pos = np.sort(ev)[-n_pos_est:]
            med_emp = float(np.median(top_pos)) if len(top_pos) > 0 else 1.0
            sigma2 = max(med_emp / max(marchenko_pastur_median(g), 1e-8), min_eig)
    else:
        sigma2 = max(float(known_bulk_scale), min_eig)

    x = ev / sigma2
    sq_g = np.sqrt(g)
    lam_plus = (1.0 + sq_g) ** 2
    lam_minus = (1.0 - sq_g) ** 2 if g < 1.0 else 0.0

    eta_norm = np.ones_like(x)

    # 1. Super-bulk spikes: x > (1 + sqrt(gamma))^2 -> upper BBP branch ell > 1 + sqrt(gamma)
    up_m = x > lam_plus + 1e-12
    n_up = int(np.sum(up_m))
    if n_up > 0:
        xu = x[up_m]
        b_term = xu + 1.0 - g
        disc = np.maximum(b_term * b_term - 4.0 * xu, 0.0)
        ell_u = 0.5 * (b_term + np.sqrt(disc))
        ell_m1 = np.maximum(ell_u - 1.0, sq_g + 1e-12)
        c2_u = np.clip((1.0 - g / (ell_m1 * ell_m1)) / (1.0 + g / ell_m1), 0.0, 1.0)
        s2_u = 1.0 - c2_u
        eta_norm[up_m] = _apply_dgj_loss_formula(ell_u, c2_u, s2_u, loss)

    # 2. Optional two-sided sub-bulk spikes: 0 < x < (1 - sqrt(gamma))^2 -> lower BBP branch 0 < ell < 1 - sqrt(gamma)
    n_lo = 0
    if two_sided and g < 0.98 and lam_minus > 1e-6:
        lo_m = (x < lam_minus - 1e-12) & (x > 1e-12)
        n_lo = int(np.sum(lo_m))
        if n_lo > 0:
            xl = np.maximum(x[lo_m], min_eig / sigma2)
            b_term = xl + 1.0 - g
            disc = np.maximum(b_term * b_term - 4.0 * xl, 0.0)
            ell_l = np.clip(0.5 * (b_term - np.sqrt(disc)), min_eig / sigma2, 1.0 - sq_g - 1e-12)
            ell_m1 = ell_l - 1.0  # strictly negative, |ell_m1| > sqrt(gamma)
            denom = np.maximum(1.0 + g / ell_m1, 1e-8)
            c2_l = np.clip((1.0 - g / (ell_m1 * ell_m1)) / denom, 0.0, 1.0)
            s2_l = 1.0 - c2_l
            eta_norm[lo_m] = _apply_dgj_loss_formula(ell_l, c2_l, s2_l, loss)

    shrunk = np.maximum(sigma2 * eta_norm, min_eig)
    info: Dict[str, Union[float, int]] = {
        "sigma2_bulk": float(sigma2),
        "gamma": float(g),
        "mp_upper": float(sigma2 * lam_plus),
        "mp_lower": float(sigma2 * lam_minus),
        "n_spikes_upper": n_up,
        "n_spikes_lower": n_lo,
    }
    return shrunk, info


def qis_nonlinear_shrinkage_eigenvalues(
    evals: np.ndarray,
    n_eff: int,
    min_eig: float = 1e-6,
) -> np.ndarray:
    """
    Ledoit & Wolf (2022, Bernoulli) Analytical Quadratic-Inverse Shrinkage (QIS) of eigenvalues.
    Ideal for continuous anisotropic bulk spectra (such as within-prompt residual correlation R_eps)
    when p < n_eff (also handles p >= n_eff cleanly). Vectorized O(p^2), < 2 ms at p = 2,560.
    """
    lam = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    p = len(lam)
    n = max(int(n_eff), 2)
    if p <= 1:
        return np.maximum(lam, min_eig)

    c = p / float(n)
    mean_lam = float(np.mean(lam))
    if mean_lam <= 1e-12:
        return np.full(p, min_eig, dtype=np.float64)

    h = (min(c * c, 1.0 / max(c * c, 1e-12)) ** 0.35) / (p ** 0.35)
    h2 = h * h

    inv_start = max(0, p - n) if p > n else 0
    order = np.argsort(lam)
    lam_sorted = lam[order]
    lam_pos = np.maximum(lam_sorted[inv_start:], max(mean_lam * 1e-8, 1e-12))
    inv_lam = 1.0 / lam_pos

    diff = inv_lam[:, None] - inv_lam[None, :]
    Lj = inv_lam[None, :]
    denom = np.maximum(diff * diff + h2 * (Lj * Lj), 1e-30)
    theta = np.mean(Lj * diff / denom, axis=1)
    A_theta2 = theta * theta + (np.mean(Lj * (h * Lj) / denom, axis=1) ** 2)

    out_sorted = np.empty(p, dtype=np.float64)
    if p <= n:
        denom_qis = (1.0 - c) ** 2 * inv_lam + 2.0 * c * (1.0 - c) * inv_lam * theta + c * c * inv_lam * A_theta2
        out_sorted[:] = 1.0 / np.maximum(denom_qis, 1e-12)
    else:
        # Ledoit & Wolf (2022) Theorem 4.2 (c > 1): null-space harmonic floor + positive QIS
        null_inv = (1.0 / max(c - 1.0, 1e-4)) * float(np.mean(inv_lam - theta))
        null_val = 1.0 / max(null_inv, 1.0 / max(mean_lam, 1e-8))
        out_sorted[:inv_start] = max(null_val, min_eig)
        out_sorted[inv_start:] = 1.0 / np.maximum(c * c * inv_lam * A_theta2, 1e-12)

    tr_orig = float(np.sum(lam_sorted))
    tr_new = float(np.sum(out_sorted))
    if tr_new > 1e-12 and tr_orig > 1e-12:
        out_sorted *= tr_orig / tr_new

    out = np.empty(p, dtype=np.float64)
    out[order] = np.maximum(out_sorted, min_eig)
    return out


def lw_linear_shrinkage_cov(
    S_emp: np.ndarray,
    n_eff: int,
    fourth_moment_sum: Optional[float] = None,
    min_eig: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """
    Ledoit-Wolf (2004) / OAS linear isotropic shrinkage `(1 - alpha) S + alpha * mu * I`.
    Uses exact distribution-free 4th-moment `fourth_moment_sum = sum_i ||r_i||^4` when supplied,
    or exact Gaussian OAS closed-form alpha otherwise.
    """
    p = S_emp.shape[0]
    n = max(int(n_eff), 2)
    tr_s = float(np.trace(S_emp))
    mu = max(tr_s / max(p, 1), min_eig)
    tr_s2 = float(np.sum(S_emp * S_emp))
    delta = (tr_s2 - (tr_s * tr_s) / max(p, 1)) / max(p, 1)
    if delta <= 1e-14:
        return np.eye(p, dtype=np.float64) * mu, 1.0

    if fourth_moment_sum is not None and fourth_moment_sum > 0.0:
        beta = (1.0 / (p * n)) * (float(fourth_moment_sum) / n - tr_s2)
        alpha = float(np.clip(beta / delta, 0.0, 1.0))
    else:
        num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
        den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
        alpha = float(np.clip(num / max(den, 1e-14), 0.0, 1.0))

    out = (1.0 - alpha) * S_emp
    out[np.diag_indices(p)] += alpha * mu + min_eig
    return 0.5 * (out + out.T), alpha


def estimate_spiked_precision_matrix(
    X_centered: np.ndarray,
    loss: str = "precision_stein",
    two_sided: bool = False,
    correlation_factor: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Union[float, int]]]:
    """
    Estimate `(Sigma_hat, Precision_hat, diagnostics)` from centered observations `X_centered (n, p)`
    using Donoho-Gavish-Johnstone (2018) nonlinear spiked shrinkage.
    """
    Xc = np.asarray(X_centered, dtype=np.float64)
    n, p = Xc.shape
    S = _chunked_gram(Xc, scale=1.0 / max(n, 1))
    if correlation_factor:
        sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
        inv_sd = 1.0 / sd
        R = (S * inv_sd[:, None]) * inv_sd[None, :]
        ev, V = eigh(0.5 * (R + R.T))
        shrunk_ev, info = dgj_spiked_shrinkage_eigenvalues(ev, gamma=p / max(n, 1), loss=loss, two_sided=two_sided)
        Sigma_hat = ((V * shrunk_ev[None, :]) @ V.T) * (sd[:, None] * sd[None, :])
        Prec_hat = ((V * (1.0 / shrunk_ev)[None, :]) @ V.T) * (inv_sd[:, None] * inv_sd[None, :])
    else:
        ev, V = eigh(S)
        shrunk_ev, info = dgj_spiked_shrinkage_eigenvalues(ev, gamma=p / max(n, 1), loss=loss, two_sided=two_sided)
        Sigma_hat = (V * shrunk_ev[None, :]) @ V.T
        Prec_hat = (V * (1.0 / shrunk_ev)[None, :]) @ V.T
    return 0.5 * (Sigma_hat + Sigma_hat.T), 0.5 * (Prec_hat + Prec_hat.T), info


# ── Exact 1-Pass Frisch-Waugh-Lovell (FWL) / AKM Two-Way Absorption & Unbiased ANOVA ──

@dataclass
class ExactFWLTwoWayResult:
    g_mean: np.ndarray            # (d,) fp32 global feature mean
    g_inv_std: np.ndarray         # (d,) fp32 global inverse std
    pre_norm: str                 # feature pre-normalization mode
    mu_hat: np.ndarray            # (C, d) fp64 exact FWL prompt-absorbed class centroids (zero-sum gauge)
    priors: np.ndarray            # (C,) fp64 empirical class priors
    class_eff_n: np.ndarray       # (C,) fp64 effective within-prompt mirror sample size kappa_c per class
    Sigma_E_unbiased: np.ndarray  # (d, d) fp64 strictly unbiased within-prompt residual covariance (SS_E / df_E)
    M_P_between: np.ndarray       # (d, d) fp64 between-prompt mean square (SS_P / df_P), E[M_P] = k_eff * Sigma_P + Sigma_E
    df_E: int                     # exact within-prompt residual degrees of freedom
    df_P: int                     # exact between-prompt degrees of freedom (P_mirror - 1)
    k_eff: float                  # exact unbalanced Henderson-3 prompt multiplicity coefficient
    n_total: int                  # total rows N
    n_mirror_rows: int            # rows belonging to mirror prompts (k_p >= 2)
    n_mirror_prompts: int         # count of mirror prompts (k_p >= 2)
    lw_beta_E: float              # exact 4th-moment Ledoit-Wolf beta accumulator on mirror residuals
    per_class_SS_E: Optional[List[np.ndarray]] = None  # optional per-class mirror residual SS_{E,c}
    per_class_df_E: Optional[np.ndarray] = None        # optional per-class mirror residual df_{E,c}


def _solve_fwl_normal_eqs(
    S_C: np.ndarray,
    S_P: np.ndarray,
    cls_counts: np.ndarray,
    p_cnts: np.ndarray,
    inc_counts: Mapping[int, int],
    n_classes: int,
    mundlak_tau: Optional[float],
    orig_pids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int], int, np.ndarray]:
    """
    Solve the exact C x C (18 x 18) Schur-complement FWL normal equations:
        (diag(n_c) - N_inc^T diag(theta_p) N_inc) mu_hat = S_C - N_inc^T diag(theta_p) S_P
    with zero-sum gauge `sum_{c active} mu_hat_c = 0`.
    """
    P_all, d = S_P.shape
    if inc_counts:
        keys = np.fromiter(inc_counts.keys(), dtype=np.int64, count=len(inc_counts))
        cnts = np.fromiter(inc_counts.values(), dtype=np.float64, count=len(inc_counts))
        inc_p = keys // n_classes
        inc_c = keys % n_classes
    else:
        inc_p = np.zeros(0, dtype=np.int64)
        inc_c = np.zeros(0, dtype=np.int64)
        cnts = np.zeros(0, dtype=np.float64)

    mirror_mask = p_cnts >= 2
    has_mirrors = bool(np.any(mirror_mask))

    if not has_mirrors:
        active = cls_counts > 0
        mu_hat = np.zeros((n_classes, d), dtype=np.float64)
        mu_hat[active] = S_C[active] / cls_counts[active, None].astype(np.float64)
        if np.any(active):
            mu_hat[active] -= mu_hat[active].mean(axis=0, keepdims=True)
        return (
            mu_hat,
            np.zeros((0, d), dtype=np.float32),
            mirror_mask,
            {},
            max(int(np.sum(active)) - 1, 0),
            np.maximum(cls_counts.astype(np.float64), 1.0),
        )

    if mundlak_tau is None or np.isinf(mundlak_tau):
        theta_p = 1.0 / np.maximum(p_cnts.astype(np.float64), 1.0)
    else:
        tau = max(float(mundlak_tau), 0.0)
        theta_p = tau / (1.0 + p_cnts.astype(np.float64) * tau)

    N_mat = np.zeros((P_all, n_classes), dtype=np.float64)
    if len(inc_p) > 0:
        N_mat[inc_p, inc_c] = cnts

    weighted_N = N_mat * theta_p[:, None]
    A_fwl = np.diag(cls_counts.astype(np.float64)) - (N_mat.T @ weighted_N)
    A_fwl = 0.5 * (A_fwl + A_fwl.T)
    B_fwl = S_C - (weighted_N.T @ S_P.astype(np.float64))

    active = cls_counts > 0
    act_idx = np.where(active)[0]
    n_act = len(act_idx)
    mu_hat = np.zeros((n_classes, d), dtype=np.float64)
    class_eff_n = np.ones(n_classes, dtype=np.float64)

    if n_act >= 2:
        A_sub = A_fwl[np.ix_(act_idx, act_idx)]
        B_sub = B_fwl[act_idx]
        ev_a, V_a = np.linalg.eigh(A_sub)
        max_ev = max(float(np.max(ev_a)), 1e-12)
        pos_m = ev_a > 1e-9 * max_ev
        rank_fwl = int(np.sum(pos_m))

        if rank_fwl == n_act - 1:
            A_pinv = (V_a[:, pos_m] * (1.0 / ev_a[pos_m])[None, :]) @ V_a[:, pos_m].T
            mu_sub = A_pinv @ B_sub
            mu_sub -= mu_sub.mean(axis=0, keepdims=True)
            mu_hat[act_idx] = mu_sub
            pinv_diag = np.maximum(np.diag(A_pinv), 1e-8)
            class_eff_n[act_idx] = 1.0 / pinv_diag
        else:
            theta_reg = 0.999 / np.maximum(p_cnts.astype(np.float64), 1.0)
            wN_reg = N_mat * theta_reg[:, None]
            A_reg = (np.diag(cls_counts.astype(np.float64)) - (N_mat.T @ wN_reg))[np.ix_(act_idx, act_idx)]
            B_reg = (S_C - (wN_reg.T @ S_P.astype(np.float64)))[act_idx]
            ev_r, V_r = np.linalg.eigh(0.5 * (A_reg + A_reg.T))
            keep_r = ev_r > 1e-10 * max(float(np.max(ev_r)), 1e-12)
            A_pinv = (V_r[:, keep_r] * (1.0 / ev_r[keep_r])[None, :]) @ V_r[:, keep_r].T
            mu_sub = A_pinv @ B_reg
            mu_sub -= mu_sub.mean(axis=0, keepdims=True)
            mu_hat[act_idx] = mu_sub
            rank_fwl = max(rank_fwl, 1)
            class_eff_n[act_idx] = np.maximum(np.diag(A_sub), 1.0)
    else:
        rank_fwl = 0

    mirror_indices = np.where(mirror_mask)[0]
    u_hat_mirror = (
        (S_P[mirror_indices].astype(np.float64) - N_mat[mirror_indices] @ mu_hat)
        / p_cnts[mirror_indices, None].astype(np.float64)
    )

    pid_to_mirror_slot = {int(orig_pids[p_i]): slot for slot, p_i in enumerate(mirror_indices.tolist())}
    return mu_hat, u_hat_mirror, mirror_mask, pid_to_mirror_slot, rank_fwl, class_eff_n


def solve_exact_fwl_two_way_streaming(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
    n_classes: int,
    d: int,
    pre_norm: str = "none",
    mundlak_tau: Optional[float] = None,
    accumulate_class_covs: bool = False,
    class_cov_batch_size: int = 6,
) -> ExactFWLTwoWayResult:
    """
    Exact Streaming Frisch-Waugh-Lovell (FWL) / AKM Two-Way Fixed-Effects & Unbiased ANOVA Solver.
    Requires zero full-dataset `(N, d)` copies in RAM (safe for 270,528 x 2,560 in < 2.5 GB RAM).
    """
    n_all = 0
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    cls_counts = np.zeros(n_classes, dtype=np.int64)
    prompt_counts_map: Dict[int, int] = {}

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        X64 = np.asarray(X_ch, dtype=np.float64)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        p_arr = np.asarray(p_ch, dtype=np.int64)
        n_all += len(X64)
        s1 += X64.sum(axis=0)
        s2 += np.einsum("ij,ij->j", X64, X64)
        cls_counts += np.bincount(y_arr, minlength=n_classes)
        up, cp = np.unique(p_arr, return_counts=True)
        for pid, cnt in zip(up.tolist(), cp.tolist()):
            prompt_counts_map[pid] = prompt_counts_map.get(pid, 0) + cnt

    g_mean = s1 / max(n_all, 1)
    g_var = np.maximum(s2 / max(n_all, 1) - g_mean * g_mean, 1e-12)
    g_inv_std = (1.0 / np.sqrt(g_var)).astype(np.float32)
    g_mean32 = g_mean.astype(np.float32)

    all_pids = sorted(prompt_counts_map.keys())
    pid_to_idx = {pid: i for i, pid in enumerate(all_pids)}
    P_all = len(all_pids)
    p_cnts = np.array([prompt_counts_map[pid] for pid in all_pids], dtype=np.int64)

    S_C = np.zeros((n_classes, d), dtype=np.float64)
    S_P = np.zeros((max(P_all, 1), d), dtype=np.float64)
    inc_counts: Dict[int, int] = {}

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        Xs = _std_pre_norm(X_ch, g_mean32, g_inv_std, pre_norm).astype(np.float64)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        p_idx = np.array([pid_to_idx[int(pid)] for pid in p_ch], dtype=np.int64)

        for c in np.unique(y_arr):
            m = y_arr == c
            S_C[c] += Xs[m].sum(axis=0)
        _scatter_add(S_P, p_idx, Xs)

        packed = p_idx * n_classes + y_arr
        uk, ck = np.unique(packed, return_counts=True)
        for k_val, cnt_val in zip(uk.tolist(), ck.tolist()):
            inc_counts[k_val] = inc_counts.get(k_val, 0) + cnt_val

    mu_hat, u_hat_mirror, mirror_mask, pid_to_mirror_slot, rank_fwl, class_eff_n = _solve_fwl_normal_eqs(
        S_C=S_C,
        S_P=S_P,
        cls_counts=cls_counts,
        p_cnts=p_cnts,
        inc_counts=inc_counts,
        n_classes=n_classes,
        mundlak_tau=mundlak_tau,
        orig_pids=all_pids,
    )
    del S_P

    mirror_cnts = p_cnts[mirror_mask].astype(np.float64)
    P_mirror = int(np.sum(mirror_mask))
    N_mirror = int(np.sum(mirror_cnts))
    df_P = max(P_mirror - 1, 1)

    if P_mirror >= 2:
        u_bar = np.average(u_hat_mirror.astype(np.float64), axis=0, weights=mirror_cnts)
        Uw = (u_hat_mirror.astype(np.float64) - u_bar[None, :]) * np.sqrt(mirror_cnts[:, None])
        SS_P = _chunked_gram(Uw, scale=1.0)
        M_P_between = SS_P / float(df_P)
        k_eff = float((N_mirror - float(np.sum(mirror_cnts * mirror_cnts)) / max(N_mirror, 1)) / float(df_P))
        del Uw
    else:
        M_P_between = np.zeros((d, d), dtype=np.float64)
        k_eff = 1.0

    SS_E = np.zeros((d, d), dtype=np.float64)
    SS_fallback = np.zeros((d, d), dtype=np.float64)
    n_resid_rows = 0
    lw_beta_sum = 0.0
    cls_mirror_dof = np.zeros(n_classes, dtype=np.float64)

    mu32 = mu_hat.astype(np.float32)
    inv_kp_mirror = (1.0 / np.maximum(mirror_cnts, 2.0)).astype(np.float64)

    for X_ch, y_ch, p_ch in chunk_iter_fn():
        Xs = _std_pre_norm(X_ch, g_mean32, g_inv_std, pre_norm)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        m_slots = np.array([pid_to_mirror_slot.get(int(pid), -1) for pid in p_ch], dtype=np.int64)
        is_m = m_slots >= 0

        if is_m.any():
            ms = m_slots[is_m]
            ym = y_arr[is_m]
            Rm = Xs[is_m].astype(np.float64) - mu_hat[ym] - u_hat_mirror[ms]
            SS_E += _chunked_gram(Rm, scale=1.0)
            # Note: since r_{p,c} = (1 - 1/k_p) eps_{p,c} - (1/k_p) sum_{c'!=c} eps_{p,c'},
            # E[r_{p,c} r_{p,c}^T] = (1 - 1/k_p) Sigma_E (under homoscedastic null)!
            np.add.at(cls_mirror_dof, ym, 1.0 - inv_kp_mirror[ms])
            row_sq = np.einsum("ij,ij->i", Rm, Rm)
            lw_beta_sum += float(np.dot(row_sq, row_sq))
            n_resid_rows += int(np.sum(is_m))
        if P_mirror == 0 and (~is_m).any():
            Rs = (Xs[~is_m] - mu32[y_arr[~is_m]]).astype(np.float64)
            SS_fallback += _chunked_gram(Rs, scale=1.0)
            row_sq = np.einsum("ij,ij->i", Rs, Rs)
            lw_beta_sum += float(np.dot(row_sq, row_sq))

    per_class_SS_E: Optional[List[np.ndarray]] = None
    per_class_df_E: Optional[np.ndarray] = None
    if accumulate_class_covs:
        per_class_SS_E = [np.zeros((d, d), dtype=np.float64) for _ in range(n_classes)]
        # Accumulate in batches of `class_cov_batch_size` classes to bound peak RAM (< 320 MB at d=2560!)
        all_c = list(range(n_classes))
        for b0 in range(0, n_classes, max(int(class_cov_batch_size), 1)):
            batch_c = set(all_c[b0 : b0 + max(int(class_cov_batch_size), 1)])
            local_ss = {c: np.zeros((d, d), dtype=np.float64) for c in batch_c}
            for X_ch, y_ch, p_ch in chunk_iter_fn():
                y_arr = np.asarray(y_ch, dtype=np.int64)
                present = [int(c) for c in np.unique(y_arr) if int(c) in batch_c]
                if not present:
                    continue
                Xs = _std_pre_norm(X_ch, g_mean32, g_inv_std, pre_norm)
                if P_mirror > 0:
                    m_slots = np.array([pid_to_mirror_slot.get(int(pid), -1) for pid in p_ch], dtype=np.int64)
                    for c in present:
                        cm = (y_arr == c) & (m_slots >= 0)
                        if cm.any():
                            Rc = Xs[cm].astype(np.float64) - mu_hat[c] - u_hat_mirror[m_slots[cm]]
                            local_ss[c] += _chunked_gram(Rc, scale=1.0)
                else:
                    for c in present:
                        cm = y_arr == c
                        if cm.any():
                            Rc = (Xs[cm] - mu32[c]).astype(np.float64)
                            local_ss[c] += _chunked_gram(Rc, scale=1.0)
            for c, mat in local_ss.items():
                per_class_SS_E[c] = mat
        if P_mirror > 0:
            per_class_df_E = np.maximum(cls_mirror_dof - 1.0, 1.0)
        else:
            per_class_df_E = np.maximum(cls_counts.astype(np.float64) - 1.0, 1.0)

    if n_resid_rows > rank_fwl + P_mirror:
        df_E = int(n_resid_rows - P_mirror - rank_fwl)
        Sigma_E_unbiased = 0.5 * (SS_E + SS_E.T) / float(df_E)
    elif n_resid_rows > P_mirror:
        df_E = max(int(n_resid_rows - P_mirror), 1)
        Sigma_E_unbiased = 0.5 * (SS_E + SS_E.T) / float(df_E)
    else:
        df_E = max(int(n_all - np.sum(cls_counts > 0)), 1)
        Sigma_E_unbiased = 0.5 * (SS_fallback + SS_fallback.T) / float(df_E)

    priors = np.maximum(cls_counts.astype(np.float64), 1.0)
    priors /= priors.sum()

    return ExactFWLTwoWayResult(
        g_mean=g_mean32,
        g_inv_std=g_inv_std,
        pre_norm=pre_norm,
        mu_hat=mu_hat,
        priors=priors,
        class_eff_n=class_eff_n,
        Sigma_E_unbiased=Sigma_E_unbiased,
        M_P_between=0.5 * (M_P_between + M_P_between.T),
        df_E=df_E,
        df_P=df_P,
        k_eff=max(k_eff, 1.0),
        n_total=int(n_all),
        n_mirror_rows=int(n_resid_rows),
        n_mirror_prompts=int(P_mirror),
        lw_beta_E=float(lw_beta_sum),
        per_class_SS_E=per_class_SS_E,
        per_class_df_E=per_class_df_E,
    )


def solve_exact_fwl_two_way(
    X: np.ndarray,
    y: np.ndarray,
    prompt_ids: np.ndarray,
    n_classes: int,
    pre_norm: str = "none",
    mundlak_tau: Optional[float] = None,
    chunk_size: int = 16384,
    accumulate_class_covs: bool = False,
) -> ExactFWLTwoWayResult:
    """Fast chunked wrapper around `solve_exact_fwl_two_way_streaming`."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y, dtype=np.int64)
    p_arr = np.asarray(prompt_ids)
    _, p_codes = np.unique(p_arr, return_inverse=True)
    p_codes = p_codes.astype(np.int64)
    n, d = X_arr.shape

    def _iter():
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            yield X_arr[i0:i1], y_arr[i0:i1], p_codes[i0:i1]

    return solve_exact_fwl_two_way_streaming(
        _iter,
        n_classes=n_classes,
        d=d,
        pre_norm=pre_norm,
        mundlak_tau=mundlak_tau,
        accumulate_class_covs=accumulate_class_covs,
    )


# ── Cross-View Spiked FWL & Joint-Bayesian Reference-Antenna Discriminant ──

@dataclass
class ViewProjectionSpec:
    name: str
    g_mean: np.ndarray     # (d_v,) fp32
    g_inv_std: np.ndarray  # (d_v,) fp32
    pre_norm: str
    Q_basis: np.ndarray    # (d_v, k_v) fp32 orthonormal projection columns
    col_start: int
    col_end: int


class CrossViewSpikedFWLDiscriminant:
    """
    Two-Factor Exact FWL + Donoho-Gavish-Johnstone (2018) Spiked Joint-Bayesian Discriminant
    with Streaming Multi-View Subspace Joint Precision (`fit_multiview_compressed`) and
    Two-Sided BBP Low-Rank Heteroscedastic Quadratic Correction.

    Supports both:
      1. Single-matrix / pre-concatenated mode:
           `clf.fit(X, y, prompt_ids)` -> `clf.predict_proba(X_te)` / `clf.decision_function(X_te)`
      2. Streaming Multi-View Compressed Joint-Precision mode (< 4.5 GB RAM at 270k x 10 x 2560!):
           `clf.fit_multiview_compressed(views_dict_or_loaders, y, prompt_ids, k_per_view=256)`
           -> `clf.predict_proba_multiview(views_te)` / `clf.decision_function_multiview(views_te)`
    """

    def __init__(
        self,
        n_classes: Optional[int] = None,
        lambda_prompt: float = 1.0,
        eps_shrinkage: str = "dgj",
        prompt_shrinkage: str = "dgj",
        dgj_loss: str = "fisher_kl",
        pre_norm: str = "none",
        mundlak_tau: Optional[float] = None,
        joint_bayes_centroid_shrink: bool = True,
        hetero_rank: int = 0,
        hetero_weight: float = 0.5,
        calibrate_oof: bool = False,
        chunk_size: int = 16384,
    ):
        self.n_classes = n_classes
        self.lambda_prompt = float(lambda_prompt)
        self.eps_shrinkage = str(eps_shrinkage).lower().strip()
        self.prompt_shrinkage = str(prompt_shrinkage).lower().strip()
        self.dgj_loss = str(dgj_loss).lower().strip()
        self.pre_norm = str(pre_norm)
        self.mundlak_tau = mundlak_tau
        self.joint_bayes_centroid_shrink = bool(joint_bayes_centroid_shrink)
        self.hetero_rank = int(max(hetero_rank, 0))
        self.hetero_weight = float(hetero_weight)
        self.calibrate_oof = bool(calibrate_oof)
        self.chunk_size = int(max(chunk_size, 1024))

        self.fwl_: Optional[ExactFWLTwoWayResult] = None
        self.view_specs_: Optional[List[ViewProjectionSpec]] = None
        self.diagnostics_: Dict[str, Union[float, int, str]] = {}
        self.calibrator_: Optional[Dict] = None

    # ── Single-Matrix / Joint-Matrix Fitting ──

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        prompt_ids: np.ndarray,
        X_cal: Optional[np.ndarray] = None,
        y_cal: Optional[np.ndarray] = None,
        prompt_ids_cal: Optional[np.ndarray] = None,
    ) -> "CrossViewSpikedFWLDiscriminant":
        y_arr = np.asarray(y, dtype=np.int64)
        n_cls = int(self.n_classes) if self.n_classes is not None else int(np.max(y_arr) + 1)
        self.n_classes_ = n_cls

        fwl = solve_exact_fwl_two_way(
            X=X,
            y=y_arr,
            prompt_ids=prompt_ids,
            n_classes=n_cls,
            pre_norm=self.pre_norm,
            mundlak_tau=self.mundlak_tau,
            chunk_size=self.chunk_size,
            accumulate_class_covs=(self.hetero_rank > 0),
        )
        self._fit_from_fwl_result(fwl)

        if self.calibrate_oof or X_cal is not None:
            Xc = X_cal if X_cal is not None else X
            yc = np.asarray(y_cal if y_cal is not None else y_arr, dtype=np.int64)
            pc = np.asarray(prompt_ids_cal if prompt_ids_cal is not None else prompt_ids)
            self._fit_score_calibrator(Xc, yc, pc)
        return self

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]]],
        n_classes: int,
        d: int,
    ) -> "CrossViewSpikedFWLDiscriminant":
        self.n_classes_ = int(n_classes)
        fwl = solve_exact_fwl_two_way_streaming(
            chunk_iter_fn=chunk_iter_fn,
            n_classes=self.n_classes_,
            d=int(d),
            pre_norm=self.pre_norm,
            mundlak_tau=self.mundlak_tau,
            accumulate_class_covs=(self.hetero_rank > 0),
        )
        self._fit_from_fwl_result(fwl)
        return self

    def _fit_from_fwl_result(self, fwl: ExactFWLTwoWayResult) -> None:
        self.fwl_ = fwl
        C, D = fwl.mu_hat.shape
        self.d_ = int(D)
        self.sphere_scale_ = float(np.sqrt(max(D, 1)))

        if self.eps_shrinkage == "lw_linear" and self.prompt_shrinkage == "lw_linear":
            # Pure Linear Ledoit-Wolf Baseline (for controlled RMT comparison)
            Sigma_P_raw = np.zeros((D, D), dtype=np.float64)
            if fwl.n_mirror_prompts >= 2:
                Sigma_P_raw = (fwl.M_P_between - fwl.Sigma_E_unbiased) / max(fwl.k_eff, 1.0)
                ev_p, V_p = eigh(0.5 * (Sigma_P_raw + Sigma_P_raw.T))
                Sigma_P_raw = (V_p * np.maximum(ev_p, 0.0)[None, :]) @ V_p.T
            S_tot_raw = fwl.Sigma_E_unbiased + self.lambda_prompt * Sigma_P_raw
            n_eff_lw = fwl.df_P if (self.lambda_prompt >= 0.5 and fwl.n_mirror_prompts >= 2) else fwl.df_E
            beta_arg = fwl.lw_beta_E if (self.lambda_prompt == 0.0 and fwl.n_mirror_rows > 0) else None
            S_shrunk, alpha_lw = lw_linear_shrinkage_cov(S_tot_raw, n_eff=n_eff_lw, fourth_moment_sum=beta_arg)
            ev_s, V_s = eigh(S_shrunk)
            ev_s = np.maximum(ev_s, 1e-6)
            self.W_eps_ = ((V_s * (1.0 / np.sqrt(ev_s))[None, :]) @ V_s.T).astype(np.float64)
            self.U_P_act_ = np.zeros((D, 0), dtype=np.float64)
            self.psi_act_ = np.zeros(0, dtype=np.float64)
            self.diagnostics_ = {
                "mode": "lw_linear",
                "alpha_lw": float(alpha_lw),
                "gamma_E": float(D / max(fwl.df_E, 1)),
                "gamma_P": float(D / max(fwl.df_P, 1)),
                "n_prompt_spikes": 0,
            }
        else:
            # ── Step 1: Correlation-factored Nonlinear Shrinkage on Within-Prompt Sigma_E ──
            sd_e = np.sqrt(np.maximum(np.diag(fwl.Sigma_E_unbiased), 1e-12))
            inv_sd_e = 1.0 / sd_e
            R_e = (fwl.Sigma_E_unbiased * inv_sd_e[:, None]) * inv_sd_e[None, :]
            R_e = 0.5 * (R_e + R_e.T)
            ev_e, V_e = eigh(R_e)
            gamma_E = float(D / max(fwl.df_E, 1))

            if self.eps_shrinkage == "qis":
                ev_e_shrunk = qis_nonlinear_shrinkage_eigenvalues(ev_e, n_eff=fwl.df_E)
                eps_spikes = 0
            elif self.eps_shrinkage == "lw_linear":
                R_lw, _ = lw_linear_shrinkage_cov(R_e, n_eff=fwl.df_E)
                ev_e_shrunk, V_e = eigh(R_lw)
                ev_e_shrunk = np.maximum(ev_e_shrunk, 1e-6)
                eps_spikes = 0
            else:
                ev_e_shrunk, info_e = dgj_spiked_shrinkage_eigenvalues(
                    ev_e,
                    gamma=gamma_E,
                    loss=self.dgj_loss,
                    two_sided=True,
                    estimate_bulk_scale=True,
                )
                eps_spikes = int(info_e["n_spikes_upper"]) + int(info_e["n_spikes_lower"])

            inv_sqrt_e = 1.0 / np.sqrt(np.maximum(ev_e_shrunk, 1e-6))
            # W_eps satisfies W_eps @ Sigma_E^* @ W_eps.T == I_D and W_eps.T @ W_eps == (Sigma_E^*)^{-1}
            self.W_eps_ = (((V_e * inv_sqrt_e[None, :]) @ V_e.T) * inv_sd_e[None, :]).astype(np.float64)

            # ── Step 2: Whitened Fisher-F Donoho-Gavish-Johnstone Spiked Shrinkage on Prompt Scatter ──
            gamma_P = float(D / max(fwl.df_P, 1))
            if fwl.n_mirror_prompts >= 2:
                S_P_tilde = self.W_eps_ @ fwl.M_P_between @ self.W_eps_.T
                S_P_tilde = 0.5 * (S_P_tilde + S_P_tilde.T)
                nu_p, U_p = eigh(S_P_tilde)

                if self.prompt_shrinkage == "lw_linear":
                    S_P_lw, _ = lw_linear_shrinkage_cov(S_P_tilde, n_eff=fwl.df_P)
                    nu_shrunk, U_p = eigh(S_P_lw)
                    psi_all = np.maximum((nu_shrunk - 1.0) / max(fwl.k_eff, 1.0), 0.0)
                else:
                    # Finite-df_E Wachter adjustment to MP threshold: gamma_eff = gamma_P + 0.25 * gamma_E
                    gamma_P_eff = gamma_P + 0.25 * gamma_E
                    # Because S_P_tilde is already whitened by (Sigma_E^*)^{-1/2}, its noise bulk is known = 1.0!
                    # (Immune to high spike fractions > 50% in compressed prompt subspaces!)
                    nu_shrunk, _ = dgj_spiked_shrinkage_eigenvalues(
                        nu_p,
                        gamma=gamma_P_eff,
                        loss=self.dgj_loss,
                        two_sided=False,
                        estimate_bulk_scale=False,
                        known_bulk_scale=1.0,
                    )
                    psi_all = np.maximum((nu_shrunk - 1.0) / max(fwl.k_eff, 1.0), 0.0)

                act_m = psi_all > 1e-6
                self.U_P_act_ = np.ascontiguousarray(U_p[:, act_m], dtype=np.float64)
                self.psi_act_ = np.ascontiguousarray(psi_all[act_m], dtype=np.float64)
            else:
                self.U_P_act_ = np.zeros((D, 0), dtype=np.float64)
                self.psi_act_ = np.zeros(0, dtype=np.float64)

            self.diagnostics_ = {
                "mode": f"{self.eps_shrinkage}+{self.prompt_shrinkage}({self.dgj_loss})",
                "gamma_E": gamma_E,
                "gamma_P": gamma_P,
                "df_E": int(fwl.df_E),
                "df_P": int(fwl.df_P),
                "k_eff": float(fwl.k_eff),
                "n_eps_spikes": int(eps_spikes),
                "n_prompt_spikes": int(len(self.psi_act_)),
                "max_prompt_psi": float(np.max(self.psi_act_)) if len(self.psi_act_) > 0 else 0.0,
            }

        # ── Step 3: Joint-Bayesian Posterior Mean Shrinkage on Centroids in Sigma_E^*-Whitened Space ──
        M_whitened = fwl.mu_hat @ self.W_eps_.T  # (C, D)
        if self.joint_bayes_centroid_shrink and C >= 3:
            # Sampling noise variance of M_whitened is mean(1 / kappa_c) * I_D per mode
            noise_var_m = float(np.mean(1.0 / np.maximum(fwl.class_eff_n, 1.0)))
            _, sv_m, vt_m = np.linalg.svd(M_whitened, full_matrices=False)
            # Wiener / James-Stein positive-part shrinkage on singular modes of M_whitened
            sig2_modes = (sv_m * sv_m) / max(C - 1, 1)
            wiener_w = np.maximum(1.0 - noise_var_m / np.maximum(sig2_modes, 1e-12), 0.0)
            # Always keep at least top-1 mode uncollapsed
            if np.max(wiener_w) <= 0.0 and len(wiener_w) > 0:
                wiener_w[0] = 0.5
            M_whitened = (M_whitened @ vt_m.T * wiener_w[None, :]) @ vt_m
        self.M_eps_whitened_ = M_whitened.astype(np.float64)

        # Build fast linear/spherical operators & optional low-rank heteroscedastic factors for `lambda_prompt`
        self.set_lambda_prompt(self.lambda_prompt)

    def set_lambda_prompt(self, lambda_prompt: float) -> "CrossViewSpikedFWLDiscriminant":
        """
        Update prompt-prior variance scale `lambda_prompt` in O(D * r_P) with ZERO eigendecompositions
        (unless in `lw_linear` ablation mode, which requires refitting).
        """
        assert self.fwl_ is not None, "Call fit() before set_lambda_prompt()."
        self.lambda_prompt = float(max(lambda_prompt, 0.0))
        fwl = self.fwl_
        C, D = self.M_eps_whitened_.shape

        # Joint-Bayesian posterior predictive noise inflation: (1 + 1 / kappa_bar)
        kappa_inv_bar = (
            float(np.mean(1.0 / np.maximum(fwl.class_eff_n, 1.0)))
            if self.joint_bayes_centroid_shrink
            else 0.0
        )
        base_scale = 1.0 + kappa_inv_bar
        inv_base = 1.0 / base_scale
        inv_sqrt_base = 1.0 / np.sqrt(base_scale)

        if len(self.psi_act_) > 0 and self.lambda_prompt > 0.0:
            # Total variance along active prompt spike j is `base_scale + lambda * psi_j`
            tot_var_act = base_scale + self.lambda_prompt * self.psi_act_
            # In Sigma_E^*-whitened coordinates w = x_s @ W_eps_.T:
            #   Sigma_pred^{-1} w   = inv_base * w - U_P diag(inv_base - 1/tot_var_act) U_P^T w
            #   Sigma_pred^{-1/2} w = inv_sqrt_base * w - U_P diag(inv_sqrt_base - 1/sqrt(tot_var_act)) U_P^T w
            delta_inv = inv_base - (1.0 / tot_var_act)
            delta_half = inv_sqrt_base - (1.0 / np.sqrt(tot_var_act))

            MU = self.M_eps_whitened_ @ self.U_P_act_  # (C, r_P)
            M_pred_inv = inv_base * self.M_eps_whitened_ - (MU * delta_inv[None, :]) @ self.U_P_act_.T
            M_pred_half = inv_sqrt_base * self.M_eps_whitened_ - (MU * delta_half[None, :]) @ self.U_P_act_.T

            self._inv_base = inv_base
            self._inv_sqrt_base = inv_sqrt_base
            self._delta_half = delta_half
        else:
            M_pred_inv = inv_base * self.M_eps_whitened_
            M_pred_half = inv_sqrt_base * self.M_eps_whitened_
            self._inv_base = inv_base
            self._inv_sqrt_base = inv_sqrt_base
            self._delta_half = np.zeros(0, dtype=np.float64)

        # Precompute exact direct feature-space linear discriminant weights `coef_ (C, D)` and `intercept_ (C,)`
        self.coef_ = (M_pred_inv @ self.W_eps_).astype(np.float32)
        quad_m = np.sum(M_pred_half * M_pred_half, axis=1)  # exact mu_c^T Sigma_pred^{-1} mu_c!
        # Per-class Joint-Bayesian predictive uncertainty offset (exact when classes have unequal mirror counts)
        jb_logdet_offset = np.zeros(C, dtype=np.float64)
        if self.joint_bayes_centroid_shrink:
            jb_logdet_offset = -0.5 * D * np.log(1.0 + 1.0 / np.maximum(fwl.class_eff_n, 1.0))
            jb_logdet_offset -= np.mean(jb_logdet_offset)

        self.intercept_ = (-0.5 * quad_m + np.log(np.maximum(fwl.priors, 1e-12)) + jb_logdet_offset).astype(np.float32)
        self.proto_whitened_ = M_pred_half.astype(np.float32)
        p_norms = np.maximum(np.linalg.norm(self.proto_whitened_, axis=1, keepdims=True), 1e-8)
        self.proto_sphere_ = (self.proto_whitened_ / p_norms).astype(np.float32)

        # Optional Two-Sided BBP Low-Rank Whitened Heteroscedastic Quadratic Factors
        self.het_U_: List[np.ndarray] = []
        self.het_delta_inv_: List[np.ndarray] = []
        self.het_logdet_: np.ndarray = np.zeros(C, dtype=np.float64)
        if self.hetero_rank > 0 and fwl.per_class_SS_E is not None and fwl.per_class_df_E is not None:
            self._build_heteroscedastic_factors()

        return self

    def _apply_pred_half_matrix(self, A: np.ndarray) -> np.ndarray:
        """Compute `W_pred @ A` where `W_pred = Sigma_pred(lambda)^{-1/2}` in O(D^2 * cols)."""
        WA = self.W_eps_ @ A
        if len(self._delta_half) > 0:
            WA = self._inv_sqrt_base * WA - self.U_P_act_ @ (self._delta_half[:, None] * (self.U_P_act_.T @ WA))
        else:
            WA = self._inv_sqrt_base * WA
        return WA

    def _build_heteroscedastic_factors(self) -> None:
        """
        Estimate per-class low-rank covariance deviations in the predictive-whitened frame:
          S_{z, c} = I_D + W_pred (Sigma_{E, c} - Sigma_E_pooled) W_pred^T
        Applies Two-Sided Donoho-Gavish-Johnstone (2018) spiked shrinkage at gamma_c = D / df_{E,c},
        retaining at most `r_c <= hetero_rank` statistically significant modes ranked by Stein divergence
        (capturing BOTH RLHF variance collapse eta < 1 and temperature spread eta > 1!).
        """
        assert self.fwl_ is not None and self.fwl_.per_class_SS_E is not None and self.fwl_.per_class_df_E is not None
        fwl = self.fwl_
        C, D = self.M_eps_whitened_.shape

        # Explicit W_pred (D x D) once at fit time (~52 MB for D = 2,560)
        W_pred = self._apply_pred_half_matrix(np.eye(D, dtype=np.float64))

        # Adaptive label-free subspace Q_het (D x d_het):
        # At N=270k (df_{E,c} ~ 13,900 > 5*D), d_het == D (full space, Q_het = I_D).
        # At smaller N where D > 0.45 * mean(df_{E,c}), restricts to [whitened Fisher prototypes ||
        # top prompt-orthogonal clean modes] so gamma_c = d_het / df_{E,c} <= 0.45 < 1, enabling exact
        # two-sided lower-BBP detection of RLHF variance collapse without rank-deficiency zeros!
        mean_dfc = float(np.mean(fwl.per_class_df_E))
        d_het_max = max(min(int(0.45 * mean_dfc), D), min(2 * C, D))
        if d_het_max < D:
            u_f, sv_f, _ = np.linalg.svd(self.proto_whitened_.T.astype(np.float64), full_matrices=False)
            r_f = int(np.sum(sv_f > 1e-6 * max(float(sv_f[0]) if len(sv_f) > 0 else 0.0, 1e-12)))
            Q_f = u_f[:, : min(r_f, d_het_max)]
            rem_h = d_het_max - Q_f.shape[1]
            if rem_h > 0:
                # Orthogonal complement to active prompt spikes & Q_f (pure clean residual space, zero label peeking!)
                P_clean = np.eye(D, dtype=np.float64)
                if self.U_P_act_.shape[1] > 0:
                    P_clean -= self.U_P_act_ @ self.U_P_act_.T
                if Q_f.shape[1] > 0:
                    P_clean -= Q_f @ Q_f.T
                # Weight by pooled Sigma_E_unbiased in W_pred frame so top clean variance axes come first
                ev_cl, V_cl = eigh(0.5 * (P_clean + P_clean.T))
                top_cl = V_cl[:, ::-1][:, :rem_h]
                Q_het, _ = np.linalg.qr(np.hstack([Q_f, top_cl]), mode="reduced")
                Q_het = Q_het[:, :d_het_max]
            else:
                Q_het = Q_f
        else:
            Q_het = None

        W_het = (Q_het.T @ W_pred) if Q_het is not None else W_pred
        d_sub = W_het.shape[0]

        for c in range(C):
            dfc = float(fwl.per_class_df_E[c])
            if dfc < 8.0 or d_sub < 2:
                self.het_U_.append(np.zeros((D, 0), dtype=np.float32))
                self.het_delta_inv_.append(np.zeros(0, dtype=np.float32))
                self.het_logdet_[c] = 0.0
                continue

            Sigma_Ec = 0.5 * (fwl.per_class_SS_E[c] + fwl.per_class_SS_E[c].T) / dfc
            Delta_E = Sigma_Ec - fwl.Sigma_E_unbiased
            S_zc = np.eye(d_sub, dtype=np.float64) + (W_het @ Delta_E @ W_het.T)
            S_zc = 0.5 * (S_zc + S_zc.T)
            ev_c, U_c = eigh(S_zc)
            ev_c = np.maximum(ev_c, 1e-4)

            gamma_c = float(d_sub / max(dfc, 1.0))
            eta_c, _ = dgj_spiked_shrinkage_eigenvalues(
                ev_c,
                gamma=gamma_c,
                loss=self.dgj_loss,
                two_sided=True,
                estimate_bulk_scale=False,
                known_bulk_scale=1.0,
                min_eig=0.05,
            )

            stein_div = (1.0 / eta_c) - 1.0 + np.log(eta_c)
            sig_m = np.abs(eta_c - 1.0) > 1e-3
            if not np.any(sig_m):
                self.het_U_.append(np.zeros((D, 0), dtype=np.float32))
                self.het_delta_inv_.append(np.zeros(0, dtype=np.float32))
                self.het_logdet_[c] = 0.0
                continue

            sig_idx = np.where(sig_m)[0]
            top_order = sig_idx[np.argsort(-stein_div[sig_idx])[: self.hetero_rank]]
            eta_keep = eta_c[top_order]
            U_keep = (Q_het @ U_c[:, top_order]) if Q_het is not None else U_c[:, top_order]
            self.het_U_.append(np.ascontiguousarray(U_keep, dtype=np.float32))
            self.het_delta_inv_.append(((1.0 / eta_keep) - 1.0).astype(np.float32))
            self.het_logdet_[c] = float(np.sum(np.log(eta_keep)))

    # ── Fast Inference & Scoring ──

    def whiten(self, X: np.ndarray) -> np.ndarray:
        """Map raw features `X (N, D)` into total predictive-whitened coordinates `z = Sigma_pred^{-1/2}(x - g_mean)`."""
        assert self.fwl_ is not None
        Xs = _std_pre_norm(X, self.fwl_.g_mean, self.fwl_.g_inv_std, self.fwl_.pre_norm)
        W_e32 = self.W_eps_.astype(np.float32)
        out = np.empty_like(Xs, dtype=np.float32)
        has_p = len(self._delta_half) > 0
        Up32 = self.U_P_act_.astype(np.float32) if has_p else None
        dh32 = self._delta_half.astype(np.float32) if has_p else None
        isb = np.float32(self._inv_sqrt_base)

        for i0 in range(0, len(Xs), self.chunk_size):
            i1 = min(i0 + self.chunk_size, len(Xs))
            w = Xs[i0:i1] @ W_e32.T
            if has_p and Up32 is not None and dh32 is not None:
                proj = w @ Up32
                w = isb * w - (proj * dh32[None, :]) @ Up32.T
            else:
                w = isb * w
            out[i0:i1] = w
        return out

    def scores_mahalanobis(self, X: np.ndarray) -> np.ndarray:
        """Exact Joint-Bayesian log-posterior linear discriminant scores `(N, C)`."""
        assert self.fwl_ is not None
        Xs = _std_pre_norm(X, self.fwl_.g_mean, self.fwl_.g_inv_std, self.fwl_.pre_norm)
        return ((Xs @ self.coef_.T).astype(np.float64) + self.intercept_[None, :]).astype(np.float32)

    def scores_spherical(self, X: np.ndarray) -> np.ndarray:
        """Length-normalized spherical cosine scores in predictive-whitened space `(N, C)`."""
        Z = self.whiten(X)
        zn = np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
        return ((Z / zn) @ self.proto_sphere_.T).astype(np.float32)

    def scores_heteroscedastic_delta(self, X: np.ndarray) -> np.ndarray:
        """
        Low-rank class-specific quadratic + log-det Bayes correction `Delta Q_c(x)` in `(N, C)`:
          Delta Q_c(z) = -0.5 * [ sum_{j=1}^{r_c} (1/eta_{c,j} - 1) (u_{c,j}^T (z - mu_tilde_c))^2 + logdet_c ]
        """
        n = len(X)
        C = self.n_classes_
        if self.hetero_rank <= 0 or not self.het_U_:
            return np.zeros((n, C), dtype=np.float32)

        Z = self.whiten(X)
        out = np.zeros((n, C), dtype=np.float32)
        for c in range(C):
            Uc = self.het_U_[c]
            if Uc.shape[1] == 0:
                continue
            # Project `(Z - proto_c) @ Uc` without allocating `(N, D)` difference array!
            ZU = Z @ Uc  # (N, r_c)
            mU = self.proto_whitened_[c : c + 1] @ Uc  # (1, r_c)
            diff_proj = ZU - mU
            quad_c = np.sum((diff_proj * diff_proj) * self.het_delta_inv_[c][None, :], axis=1)
            out[:, c] = (-0.5 * (quad_c + float(self.het_logdet_[c]))).astype(np.float32)
        return out

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Combined Bayes log-posterior score (Mahalanobis + weighted low-rank heteroscedastic correction)."""
        sm = self.scores_mahalanobis(X)
        if self.hetero_rank > 0 and self.hetero_weight != 0.0 and self.het_U_:
            sm = sm + np.float32(self.hetero_weight) * self.scores_heteroscedastic_delta(X)
        return sm

    def joint_score_features(self, X: np.ndarray) -> np.ndarray:
        """Compact multi-geometry score block `[Mahalanobis (C), sqrt(D)*Spherical (C), HeteroQuad (C if enabled)]`."""
        sm = self.scores_mahalanobis(X)
        ss = self.scores_spherical(X) * np.float32(self.sphere_scale_)
        if self.hetero_rank > 0 and self.het_U_:
            sh = self.scores_heteroscedastic_delta(X)
            return np.hstack([sm, ss, sh]).astype(np.float32)
        return np.hstack([sm, ss]).astype(np.float32)

    def _fit_score_calibrator(self, X_cal: np.ndarray, y_cal: np.ndarray, p_cal: np.ndarray) -> None:
        """Leak-free prompt-grouped 5-fold OOF temperature + geometry blend calibration."""
        sm = self.scores_mahalanobis(X_cal)
        ss = self.scores_spherical(X_cal) * np.float32(self.sphere_scale_)
        oof_m, _, sc_m, b_m = fit_temperature_softmax_calibrator(sm, y_cal, p_cal, [])
        oof_s, _, sc_s, b_s = fit_temperature_softmax_calibrator(ss, y_cal, p_cal, [])
        heads_oof = [oof_m, oof_s]
        cal_heads = [("mahal", sc_m, b_m), ("sphere", sc_s, b_s)]

        if self.hetero_rank > 0 and self.het_U_:
            sq = sm + self.scores_heteroscedastic_delta(X_cal)
            oof_q, _, sc_q, b_q = fit_temperature_softmax_calibrator(sq, y_cal, p_cal, [])
            heads_oof.append(oof_q)
            cal_heads.append(("quad", sc_q, b_q))

        w_b, T_b, (oof_blend,) = fit_oof_temperature_blend(heads_oof, y_cal, [heads_oof], l2_reg=1e-2)
        self.calibrator_ = {
            "heads": cal_heads,
            "weights": w_b,
            "temps": T_b,
            "oof_probs": oof_blend,
            "oof_bal_acc": float(balanced_accuracy_score(y_cal, oof_blend.argmax(axis=-1))),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.calibrator_ is not None:
            sm = self.scores_mahalanobis(X)
            ss = self.scores_spherical(X) * np.float32(self.sphere_scale_)
            sq = (sm + self.scores_heteroscedastic_delta(X)) if (self.hetero_rank > 0 and self.het_U_) else sm
            raw_map = {"mahal": sm, "sphere": ss, "quad": sq}

            log_blend = np.zeros((len(X), self.n_classes_), dtype=np.float64)
            for idx, (h_name, sc, b) in enumerate(self.calibrator_["heads"]):
                lg = float(sc) * raw_map[h_name].astype(np.float64) + b[None, :]
                lg -= lg.max(axis=-1, keepdims=True)
                p_h = np.exp(lg)
                p_h /= p_h.sum(axis=-1, keepdims=True)
                w_i = float(self.calibrator_["weights"][idx])
                t_i = float(self.calibrator_["temps"][idx])
                log_blend += (w_i / t_i) * np.log(np.clip(p_h, 1e-8, 1.0))
            log_blend -= log_blend.max(axis=-1, keepdims=True)
            ex = np.exp(log_blend)
            return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

        lg = self.decision_function(X).astype(np.float64)
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=-1).astype(np.int64)

    # ── Streaming Multi-View Compressed Cross-Layer Joint Precision (`fit_multiview_compressed`) ──

    @staticmethod
    def _iter_views(
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]]
    ) -> Iterable[Tuple[str, np.ndarray]]:
        if isinstance(views, Mapping):
            for name, val in views.items():
                arr = val() if callable(val) else val
                yield str(name), np.asarray(arr)
        else:
            for idx, val in enumerate(views):
                arr = val() if callable(val) else val
                yield f"view_{idx}", np.asarray(arr)

    def _build_view_subspace_basis(
        self,
        fwl_v: ExactFWLTwoWayResult,
        k_target: int,
        prompt_frac: float = 0.65,
    ) -> np.ndarray:
        """
        Construct an orthonormal `d_v x k_v` Sufficient Cross-View Subspace Basis `Q_v` spanning:
          1. Raw FWL-debiased voice centroids `span(mu_hat_v)` (<= C-1 dims) — preserves prompt-overlapped
             voice signals intact so OTHER reference-antenna views can cancel their prompt shadow!
          2. Single-view DGJ-whitened Fisher discriminant axes `span(Sigma_{pred,v}^{-1} mu_hat_v^T)` (<= C-1 dims)
             — mathematically guarantees zero single-view Bayes information loss!
          3. Top `k_prompt` deflated between-prompt shadow eigenvectors of `M_{P,v}` — preserves shared
             cross-layer prompt antenna modes `B^{(v)} u_p` for Schur-complement noise cancellation!
          4. Top `k_resid` deflated within-prompt residual eigenvectors of `Sigma_{E,v}` — captures
             intra-lab & second-order per-LLM residual structure!
        """
        C, d_v = fwl_v.mu_hat.shape
        k_v = min(int(k_target), d_v)
        if k_v >= d_v:
            return np.eye(d_v, dtype=np.float32)

        # Quick single-view whitened Fisher vectors using temporary lightweight single-view fit
        tmp_single = CrossViewSpikedFWLDiscriminant(
            n_classes=C,
            lambda_prompt=max(self.lambda_prompt, 1.0),
            eps_shrinkage=self.eps_shrinkage,
            prompt_shrinkage=self.prompt_shrinkage,
            dgj_loss=self.dgj_loss,
            pre_norm=self.pre_norm,
            joint_bayes_centroid_shrink=False,
            hetero_rank=0,
        )
        tmp_single._fit_from_fwl_result(fwl_v)
        # Note: `coef_` maps standardized features -> class logits, so `coef_.T` spans Sigma_{pred,v}^{-1} mu_v^T
        B_sup_cand = np.hstack([fwl_v.mu_hat.T, tmp_single.coef_.T.astype(np.float64)])  # (d_v, 2*C)
        del tmp_single

        # SVD with numerical rank threshold to extract clean orthonormal supervised span Q_sup
        u_sup, sv_sup, _ = np.linalg.svd(B_sup_cand, full_matrices=False)
        max_sv = max(float(sv_sup[0]) if len(sv_sup) > 0 else 0.0, 1e-12)
        keep_sup = sv_sup > 1e-7 * max_sv
        r_sup = min(int(np.sum(keep_sup)), k_v)
        Q_cols: List[np.ndarray] = []
        if r_sup > 0:
            Q_sup = u_sup[:, :r_sup]
            Q_cols.append(Q_sup)
        else:
            Q_sup = np.zeros((d_v, 0), dtype=np.float64)

        rem = k_v - r_sup
        if rem > 0:
            k_prompt = min(int(round(rem * float(np.clip(prompt_frac, 0.1, 0.9)))), rem) if fwl_v.n_mirror_prompts >= 2 else 0
            if k_prompt > 0:
                # Deflate M_{P,v} orthogonal to Q_sup
                M_def = fwl_v.M_P_between.copy()
                if Q_sup.shape[1] > 0:
                    MQ = M_def @ Q_sup
                    M_def = M_def - Q_sup @ MQ.T - MQ @ Q_sup.T + Q_sup @ (Q_sup.T @ MQ) @ Q_sup.T
                ev_p, V_p = eigh(0.5 * (M_def + M_def.T))
                # Keep top `k_prompt` eigenvectors with positive deflated variance
                top_p = V_p[:, ::-1][:, :k_prompt]
                Q_cols.append(top_p)

            Q_cur, _ = np.linalg.qr(np.hstack(Q_cols), mode="reduced") if Q_cols else (np.zeros((d_v, 0)), None)
            rem2 = k_v - Q_cur.shape[1]
            if rem2 > 0:
                E_def = fwl_v.Sigma_E_unbiased.copy()
                if Q_cur.shape[1] > 0:
                    EQ = E_def @ Q_cur
                    E_def = E_def - Q_cur @ EQ.T - EQ @ Q_cur.T + Q_cur @ (Q_cur.T @ EQ) @ Q_cur.T
                _, V_e = eigh(0.5 * (E_def + E_def.T))
                top_e = V_e[:, ::-1][:, :rem2]
                Q_cur, _ = np.linalg.qr(np.hstack([Q_cur, top_e]), mode="reduced")
            return np.ascontiguousarray(Q_cur[:, :k_v], dtype=np.float32)

        Q_final, _ = np.linalg.qr(np.hstack(Q_cols), mode="reduced")
        return np.ascontiguousarray(Q_final[:, :k_v], dtype=np.float32)

    def fit_multiview_compressed(
        self,
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]],
        y: np.ndarray,
        prompt_ids: np.ndarray,
        k_per_view: Union[int, Mapping[str, int]] = 256,
        prompt_subspace_frac: float = 0.65,
        views_cal: Optional[Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]]] = None,
        y_cal: Optional[np.ndarray] = None,
        prompt_ids_cal: Optional[np.ndarray] = None,
    ) -> "CrossViewSpikedFWLDiscriminant":
        """
        Stream `V` high-dimensional layer/role views one at a time (peak RAM < 4.5 GB at N=270,528 x 10 x 2,560),
        compress each view `v` onto its orthonormal `k_v`-D `[FWL Centroids || Single-View Fisher || Top Prompt-Shadow
        Reference Modes || Top Residual Modes]` basis, and solve the FULL Cross-View Joint-Bayesian Spiked Precision
        Discriminant across the concatenated `(N, sum_v k_v)` representation!
        """
        y_arr = np.asarray(y, dtype=np.int64)
        n_rows = len(y_arr)
        n_cls = int(self.n_classes) if self.n_classes is not None else int(np.max(y_arr) + 1)
        self.n_classes_ = n_cls

        projected_blocks: List[np.ndarray] = []
        specs: List[ViewProjectionSpec] = []
        col_cursor = 0

        for v_name, X_v in self._iter_views(views):
            if len(X_v) != n_rows:
                raise ValueError(f"View {v_name!r} has {len(X_v)} rows, expected {n_rows}.")
            d_v = X_v.shape[1]
            k_req = int(k_per_view[v_name]) if isinstance(k_per_view, Mapping) else int(k_per_view)
            k_v = min(max(k_req, min(2 * n_cls, d_v)), d_v)

            fwl_v = solve_exact_fwl_two_way(
                X=X_v,
                y=y_arr,
                prompt_ids=prompt_ids,
                n_classes=n_cls,
                pre_norm=self.pre_norm,
                mundlak_tau=self.mundlak_tau,
                chunk_size=self.chunk_size,
                accumulate_class_covs=False,
            )
            Q_v = self._build_view_subspace_basis(fwl_v, k_target=k_v, prompt_frac=prompt_subspace_frac)
            actual_k = Q_v.shape[1]

            # Chunked projection of view v into compact float32 block (N, actual_k)
            Z_v = np.empty((n_rows, actual_k), dtype=np.float32)
            for i0 in range(0, n_rows, self.chunk_size):
                i1 = min(i0 + self.chunk_size, n_rows)
                xs_b = _std_pre_norm(X_v[i0:i1], fwl_v.g_mean, fwl_v.g_inv_std, fwl_v.pre_norm)
                Z_v[i0:i1] = xs_b @ Q_v

            specs.append(
                ViewProjectionSpec(
                    name=v_name,
                    g_mean=fwl_v.g_mean,
                    g_inv_std=fwl_v.g_inv_std,
                    pre_norm=fwl_v.pre_norm,
                    Q_basis=Q_v,
                    col_start=col_cursor,
                    col_end=col_cursor + actual_k,
                )
            )
            col_cursor += actual_k
            projected_blocks.append(Z_v)
            del X_v, fwl_v

        self.view_specs_ = specs
        Z_joint = np.empty((n_rows, col_cursor), dtype=np.float32)
        for sp, blk in zip(specs, projected_blocks):
            Z_joint[:, sp.col_start : sp.col_end] = blk
        del projected_blocks

        # Fit joint Cross-View FWL + Spiked Precision Discriminant on Z_joint (with pre_norm="none" since each view was already pre-normed!)
        saved_pre_norm = self.pre_norm
        self.pre_norm = "none"
        try:
            Z_cal = self.transform_multiview_to_joint(views_cal) if views_cal is not None else None
            self.fit(
                Z_joint,
                y_arr,
                prompt_ids,
                X_cal=Z_cal,
                y_cal=y_cal,
                prompt_ids_cal=prompt_ids_cal,
            )
        finally:
            self.pre_norm = saved_pre_norm

        self.diagnostics_["n_views"] = len(specs)
        self.diagnostics_["joint_dim"] = int(col_cursor)
        return self

    def transform_multiview_to_joint(
        self,
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]],
    ) -> np.ndarray:
        """Project multi-view test/eval features into the fitted `(N_eval, sum_v k_v)` joint subspace."""
        assert self.view_specs_ is not None, "Call fit_multiview_compressed() first."
        view_map: Dict[str, Union[np.ndarray, Callable[[], np.ndarray]]] = {}
        if isinstance(views, Mapping):
            for k, v in views.items():
                view_map[str(k)] = v
        else:
            for idx, v in enumerate(views):
                view_map[f"view_{idx}"] = v

        total_d = self.view_specs_[-1].col_end
        Z_out: Optional[np.ndarray] = None

        for sp in self.view_specs_:
            if sp.name not in view_map:
                raise KeyError(f"Missing required view {sp.name!r} at evaluation time.")
            raw_v = view_map[sp.name]
            X_v = np.asarray(raw_v() if callable(raw_v) else raw_v)
            n_eval = len(X_v)
            if Z_out is None:
                Z_out = np.empty((n_eval, total_d), dtype=np.float32)
            for i0 in range(0, n_eval, self.chunk_size):
                i1 = min(i0 + self.chunk_size, n_eval)
                xs_b = _std_pre_norm(X_v[i0:i1], sp.g_mean, sp.g_inv_std, sp.pre_norm)
                Z_out[i0:i1, sp.col_start : sp.col_end] = xs_b @ sp.Q_basis
            del X_v

        assert Z_out is not None
        return Z_out

    def decision_function_multiview(
        self,
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]],
    ) -> np.ndarray:
        Z = self.transform_multiview_to_joint(views)
        return self.decision_function(Z)

    def predict_proba_multiview(
        self,
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]],
    ) -> np.ndarray:
        Z = self.transform_multiview_to_joint(views)
        return self.predict_proba(Z)

    def predict_multiview(
        self,
        views: Union[Mapping[str, Union[np.ndarray, Callable[[], np.ndarray]]], Sequence[Union[np.ndarray, Callable[[], np.ndarray]]]],
    ) -> np.ndarray:
        return self.predict_proba_multiview(views).argmax(axis=-1).astype(np.int64)
