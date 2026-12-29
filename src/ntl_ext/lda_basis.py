"""
Exact Ledoit-Wolf Shrinkage LDA (in-memory & low-RAM 2-pass streaming for 182k x 4096),
leak-free style+residual trajectory projection basis, and Regularized Shrinkage QDA.
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np
from scipy.linalg import solve
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def fit_exact_lw_lda(
    X_pool: np.ndarray,
    y_pool_i: np.ndarray,
    n_classes: int,
    X_extra_f32: Optional[np.ndarray] = None,
    y_extra_i: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact streaming StandardScaler + per-class Ledoit-Wolf shrinkage LDA matching
    `name_that_llm.ipynb` Cell 10C to floating-point precision.
    """
    p = X_pool.shape[1]
    has_extra = X_extra_f32 is not None and len(X_extra_f32) > 0
    n_p = len(X_pool)
    n_e = len(X_extra_f32) if has_extra else 0
    n_all = n_p + n_e

    s1 = np.zeros(p, dtype=np.float64)
    s2 = np.zeros(p, dtype=np.float64)
    for i0 in range(0, n_p, 8192):
        blk = X_pool[i0 : i0 + 8192].astype(np.float64)
        s1 += blk.sum(axis=0)
        s2 += (blk * blk).sum(axis=0)
    if has_extra:
        blk = X_extra_f32.astype(np.float64)
        s1 += blk.sum(axis=0)
        s2 += (blk * blk).sum(axis=0)

    g_mean = s1 / n_all
    g_var = np.maximum(s2 / n_all - g_mean * g_mean, 1e-12)
    g_inv_std = (1.0 / np.sqrt(g_var)).astype(np.float32)
    g_mean32 = g_mean.astype(np.float32)

    means = np.zeros((n_classes, p), dtype=np.float64)
    priors = np.zeros(n_classes, dtype=np.float64)
    cov = np.zeros((p, p), dtype=np.float64)
    alphas: List[float] = []

    for c in range(n_classes):
        idx_p = np.where(y_pool_i == c)[0]
        parts = []
        if len(idx_p) > 0:
            parts.append((X_pool[idx_p].astype(np.float32) - g_mean32) * g_inv_std)
        if has_extra:
            idx_e = np.where(y_extra_i == c)[0]
            if len(idx_e) > 0:
                parts.append((X_extra_f32[idx_e].astype(np.float32) - g_mean32) * g_inv_std)
        if not parts:
            continue
        Xg = np.vstack(parts) if len(parts) > 1 else parts[0]
        ng = len(Xg)
        priors[c] = ng / n_all

        mu_g = Xg.mean(axis=0, dtype=np.float64)
        means[c] = mu_g
        Xg = Xg - mu_g.astype(np.float32)

        var_g = np.mean(Xg * Xg, axis=0, dtype=np.float64)
        scale_g = np.sqrt(np.maximum(var_g, 1e-12))
        Xg = Xg * (1.0 / scale_g).astype(np.float32)

        emp_cov = (Xg.T @ Xg).astype(np.float64) / ng
        emp_trace_vec = np.diag(emp_cov)
        mu_lw = float(emp_trace_vec.sum() / p)
        delta_sum = float(np.sum(emp_cov * emp_cov))
        row_sq_norm = np.sum(Xg * Xg, axis=1, dtype=np.float64)
        beta_sum = float(np.sum(row_sq_norm * row_sq_norm))

        beta = (1.0 / (p * ng)) * (beta_sum / ng - delta_sum)
        delta = (delta_sum - 2.0 * mu_lw * float(emp_trace_vec.sum()) + p * mu_lw * mu_lw) / p
        beta = min(beta, delta)
        alpha = 0.0 if (beta <= 0.0 or delta <= 0.0) else float(beta / delta)
        alphas.append(alpha)

        emp_cov *= 1.0 - alpha
        emp_cov[np.diag_indices(p)] += alpha * mu_lw
        emp_cov *= scale_g[:, None]
        emp_cov *= scale_g[None, :]
        cov += priors[c] * emp_cov

    cov[np.diag_indices(p)] += 1e-8
    coef = solve(cov, means.T, assume_a="pos", overwrite_a=True).T
    intercept = -0.5 * np.sum(means * coef, axis=1) + np.log(np.maximum(priors, 1e-12))
    return g_mean32, g_inv_std, coef.astype(np.float32), intercept.astype(np.float32), float(np.mean(alphas))


def fit_exact_lw_lda_streaming(
    chunk_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]],
    n_classes: int,
    p: int,
    class_batch_size: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact 2-pass (or class-batched) streaming StandardScaler + per-class Ledoit-Wolf Shrinkage LDA.
    Mathematically identical to `fit_exact_lw_lda` while keeping peak RAM under ~1.5 GB even for
    N = 183,683 x p = 4,096 shards on Colab T4 (12.7 GB CPU RAM).

    `chunk_iter_fn` must return a fresh iterator yielding `(X_chunk, y_chunk_int)` pairs.
    """
    # Pass 1: exact global & per-class 1st and 2nd moments
    n_all = 0
    s1_all = np.zeros(p, dtype=np.float64)
    s2_all = np.zeros(p, dtype=np.float64)
    n_cls = np.zeros(n_classes, dtype=np.int64)
    s1_cls = np.zeros((n_classes, p), dtype=np.float64)
    s2_cls = np.zeros((n_classes, p), dtype=np.float64)

    for X_ch, y_ch in chunk_iter_fn():
        X64 = np.asarray(X_ch, dtype=np.float64)
        y_arr = np.asarray(y_ch, dtype=np.int64)
        n_all += len(X64)
        s1_all += X64.sum(axis=0)
        s2_all += (X64 * X64).sum(axis=0)
        for c in np.unique(y_arr):
            mask = y_arr == c
            Xc = X64[mask]
            n_cls[c] += len(Xc)
            s1_cls[c] += Xc.sum(axis=0)
            s2_cls[c] += (Xc * Xc).sum(axis=0)

    g_mean = s1_all / max(n_all, 1)
    g_var = np.maximum(s2_all / max(n_all, 1) - g_mean * g_mean, 1e-12)
    g_inv_std64 = 1.0 / np.sqrt(g_var)
    g_mean32 = g_mean.astype(np.float32)
    g_inv_std32 = g_inv_std64.astype(np.float32)

    means = np.zeros((n_classes, p), dtype=np.float64)
    priors = np.zeros(n_classes, dtype=np.float64)
    scale_cls = np.ones((n_classes, p), dtype=np.float64)
    for c in range(n_classes):
        if n_cls[c] == 0:
            continue
        priors[c] = n_cls[c] / n_all
        raw_mu_c = s1_cls[c] / n_cls[c]
        raw_var_c = np.maximum(s2_cls[c] / n_cls[c] - raw_mu_c * raw_mu_c, 0.0)
        means[c] = (raw_mu_c - g_mean) * g_inv_std64
        var_g = raw_var_c * (g_inv_std64 * g_inv_std64)
        scale_cls[c] = np.sqrt(np.maximum(var_g, 1e-12))

    # Pass 2: class-batched exact Gram matrix + exact fourth-moment Ledoit-Wolf beta
    cov = np.zeros((p, p), dtype=np.float64)
    alphas: List[float] = []
    active_classes = [c for c in range(n_classes) if n_cls[c] > 0]

    for b0 in range(0, len(active_classes), class_batch_size):
        batch_c = active_classes[b0 : b0 + class_batch_size]
        grams = {c: np.zeros((p, p), dtype=np.float64) for c in batch_c}
        beta_sums = {c: 0.0 for c in batch_c}
        inv_scales = {c: (1.0 / scale_cls[c]).astype(np.float32) for c in batch_c}
        mu32s = {c: means[c].astype(np.float32) for c in batch_c}

        for X_ch, y_ch in chunk_iter_fn():
            y_arr = np.asarray(y_ch, dtype=np.int64)
            X32 = None
            for c in batch_c:
                idx = np.where(y_arr == c)[0]
                if len(idx) == 0:
                    continue
                if X32 is None:
                    X32 = np.asarray(X_ch, dtype=np.float32)
                Xc = ((X32[idx] - g_mean32) * g_inv_std32 - mu32s[c]) * inv_scales[c]
                grams[c] += (Xc.T @ Xc).astype(np.float64)
                row_sq = np.sum(Xc.astype(np.float64) ** 2, axis=1)
                beta_sums[c] += float(np.sum(row_sq * row_sq))

        for c in batch_c:
            ng = int(n_cls[c])
            emp_cov = grams[c] / ng
            emp_trace_vec = np.diag(emp_cov)
            mu_lw = float(emp_trace_vec.sum() / p)
            delta_sum = float(np.sum(emp_cov * emp_cov))
            beta = (1.0 / (p * ng)) * (beta_sums[c] / ng - delta_sum)
            delta = (delta_sum - 2.0 * mu_lw * float(emp_trace_vec.sum()) + p * mu_lw * mu_lw) / p
            beta = min(beta, delta)
            alpha = 0.0 if (beta <= 0.0 or delta <= 0.0) else float(beta / delta)
            alphas.append(alpha)

            emp_cov *= 1.0 - alpha
            emp_cov[np.diag_indices(p)] += alpha * mu_lw
            emp_cov *= scale_cls[c][:, None]
            emp_cov *= scale_cls[c][None, :]
            cov += priors[c] * emp_cov
            del grams[c]

    cov[np.diag_indices(p)] += 1e-8
    coef = solve(cov, means.T, assume_a="pos", overwrite_a=True).T
    intercept = -0.5 * np.sum(means * coef, axis=1) + np.log(np.maximum(priors, 1e-12))
    return g_mean32, g_inv_std32, coef.astype(np.float32), intercept.astype(np.float32), float(np.mean(alphas))


def lda_scores(
    X_f32: np.ndarray,
    params: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
) -> np.ndarray:
    g_mean, g_inv_std, coef, intercept, _ = params
    Xs = (X_f32.astype(np.float32) - g_mean) * g_inv_std
    return (Xs @ coef.T + intercept).astype(np.float32)


def fit_leakfree_trajectory_basis(
    X_fit: np.ndarray,
    y_fit_i: np.ndarray,
    n_classes: int,
    n_res_dims: int = 30,
    max_svd_rows: int = 20_000,
    seed: int = 42,
) -> dict:
    """
    Construct a strictly leak-free `4096 -> (n_classes + n_res_dims)` style+residual projection basis
    fit ONLY on `tr55` (+ external pool, NEVER touching `va25` or `te20`).

    Coordinates 0..n_classes-1:
      Exact Ledoit-Wolf Shrinkage LDA discriminant coordinates (topic-whitened class axes).
      Applying `z_t = ((h_t - g_mean) * g_inv_std) @ W_lda + b_lda` to every token `t`
      tracks the instantaneous per-token class discriminant trajectory across the passage!
    Coordinates n_classes..n_classes+n_res_dims-1:
      Top orthogonal residual directions in the complement of `span(W_lda)` via TruncatedSVD on
      standardized samples, capturing non-mean/higher-order stylistic variance.
    """
    g_mean, g_inv_std, coef, intercept, alpha = fit_exact_lw_lda(X_fit, y_fit_i, n_classes)

    # Normalize each LDA axis for numerically balanced basis projection (keep exact coef/intercept too)
    W_lda_raw = coef.T.astype(np.float32)  # (p, C)
    lda_norms = np.maximum(np.linalg.norm(W_lda_raw, axis=0, keepdims=True), 1e-8)
    W_lda_unit = W_lda_raw / lda_norms

    # Orthonormal basis Q_lda spanning the LDA subspace for residual deflation
    Q_lda, _ = np.linalg.qr(W_lda_raw.astype(np.float64), mode="reduced")  # (p, C)

    rng = np.random.default_rng(seed)
    n_sub = min(len(X_fit), max_svd_rows)
    sub_idx = rng.choice(len(X_fit), size=n_sub, replace=False) if len(X_fit) > n_sub else np.arange(len(X_fit))
    Xs = ((X_fit[sub_idx].astype(np.float32) - g_mean) * g_inv_std).astype(np.float64)
    # Remove class centroids & LDA subspace so residual SVD focuses on orthogonal structure
    for c in range(n_classes):
        m = y_fit_i[sub_idx] == c
        if m.any():
            Xs[m] -= Xs[m].mean(axis=0, keepdims=True)
    Xs -= (Xs @ Q_lda) @ Q_lda.T

    k_res = min(n_res_dims, Xs.shape[1] - Q_lda.shape[1] - 1, max(1, n_sub - 2))
    svd = TruncatedSVD(n_components=k_res, random_state=seed)
    svd.fit(Xs.astype(np.float32))
    W_res = svd.components_.T.astype(np.float32)  # (p, k_res), unit-norm orthogonal rows

    # Scale LDA coordinates using training std so all R channels have O(1) variance
    proj_lda = ((X_fit[sub_idx].astype(np.float32) - g_mean) * g_inv_std) @ W_lda_raw + intercept
    lda_scale = np.maximum(proj_lda.std(axis=0), 1e-6).astype(np.float32)
    lda_shift = proj_lda.mean(axis=0).astype(np.float32)

    proj_res = ((X_fit[sub_idx].astype(np.float32) - g_mean) * g_inv_std) @ W_res
    res_scale = np.maximum(proj_res.std(axis=0), 1e-6).astype(np.float32)

    return {
        "g_mean": g_mean,
        "g_inv_std": g_inv_std,
        "lda_coef": coef,
        "lda_intercept": intercept,
        "lda_alpha": np.float32(alpha),
        "lda_shift": lda_shift,
        "lda_scale": lda_scale,
        "W_lda_raw": W_lda_raw,
        "W_lda_unit": W_lda_unit,
        "W_res": W_res,
        "res_scale": res_scale,
        "n_lda": np.int32(n_classes),
        "n_res": np.int32(k_res),
    }


def project_tokens_with_basis_np(H: np.ndarray, basis: dict) -> np.ndarray:
    """
    Project hidden states `(..., d)` into standardized `(..., C + k_res)` trajectory coordinates:
      - `[:C]`   = standardized exact Shrinkage LDA discriminant coordinates
      - `[C:]`   = standardized orthogonal residual style coordinates
    """
    Xs = (H.astype(np.float32) - basis["g_mean"]) * basis["g_inv_std"]
    z_lda = (Xs @ basis["W_lda_raw"] + basis["lda_intercept"] - basis["lda_shift"]) / basis["lda_scale"]
    z_res = (Xs @ basis["W_res"]) / basis["res_scale"]
    return np.concatenate([z_lda, z_res], axis=-1).astype(np.float32)


class ShrinkageQDA:
    """
    Regularized Quadratic Discriminant Analysis (Friedman RDA / Ledoit-Wolf per-class covariance).
    Models class-specific covariance ellipsoids `Sigma_m(gamma) = (1 - gamma) * Sigma_m_LW + gamma * Sigma_pool`
    beyond LDA's shared-covariance linear hyperplane assumption.
    """

    def __init__(self, gamma: float = 0.35, reg_eps: float = 1e-4):
        self.gamma = float(gamma)
        self.reg_eps = float(reg_eps)

    @staticmethod
    def _lw_cov(Xc: np.ndarray) -> np.ndarray:
        ng, p = Xc.shape
        emp = (Xc.T @ Xc).astype(np.float64) / max(ng, 1)
        tr = np.diag(emp)
        mu = float(tr.sum() / p)
        delta_sum = float(np.sum(emp * emp))
        row_sq = np.sum(Xc.astype(np.float64) ** 2, axis=1)
        beta_sum = float(np.sum(row_sq * row_sq))
        beta = (1.0 / (p * max(ng, 1))) * (beta_sum / max(ng, 1) - delta_sum)
        delta = (delta_sum - 2.0 * mu * float(tr.sum()) + p * mu * mu) / p
        beta = min(beta, delta)
        alpha = 0.0 if (beta <= 0.0 or delta <= 0.0) else float(beta / delta)
        cov = (1.0 - alpha) * emp
        cov[np.diag_indices(p)] += alpha * mu
        return cov

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "ShrinkageQDA":
        X64 = np.asarray(X, dtype=np.float64)
        y_i = np.asarray(y, dtype=np.int64)
        self.mean_ = X64.mean(axis=0)
        self.inv_std_ = 1.0 / np.sqrt(np.maximum(X64.var(axis=0), 1e-12))
        Xs = (X64 - self.mean_) * self.inv_std_
        p = Xs.shape[1]

        self.n_classes_ = n_classes
        self.means_ = np.zeros((n_classes, p), dtype=np.float64)
        self.priors_ = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
        class_covs = []
        pooled = np.zeros((p, p), dtype=np.float64)

        for c in range(n_classes):
            Xc = Xs[y_i == c]
            if len(Xc) < 2:
                class_covs.append(np.eye(p, dtype=np.float64))
                continue
            self.priors_[c] = len(Xc) / len(Xs)
            self.means_[c] = Xc.mean(axis=0)
            cov_c = self._lw_cov(Xc - self.means_[c])
            class_covs.append(cov_c)
            pooled += self.priors_[c] * cov_c

        self.prec_ = []
        self.logdet_ = np.zeros(n_classes, dtype=np.float64)
        for c in range(n_classes):
            S = (1.0 - self.gamma) * class_covs[c] + self.gamma * pooled
            S[np.diag_indices(p)] += self.reg_eps
            sign, ld = np.linalg.slogdet(S)
            self.logdet_[c] = ld if sign > 0 else 0.0
            self.prec_.append(np.linalg.inv(S))
        return self

    def log_scores(self, X: np.ndarray) -> np.ndarray:
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) * self.inv_std_
        out = np.zeros((len(Xs), self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            diff = Xs - self.means_[c]
            quad = np.einsum("ij,jk,ik->i", diff, self.prec_[c], diff)
            out[:, c] = -0.5 * (quad + self.logdet_[c]) + np.log(np.maximum(self.priors_[c], 1e-12))
        return out.astype(np.float32)

    def predict_proba(self, X: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        lg = self.log_scores(X).astype(np.float64) / max(temperature, 1e-3)
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)


def make_scaled_logreg(C: float, max_iter: int = 250, tol: float = 1e-3):
    """Well-conditioned z-scored LogisticRegression (fast L-BFGS across mixed score scales)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(C), max_iter=max_iter, tol=tol, class_weight="balanced"),
    )


def fit_calibrated_score_head(
    S_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    S_eval_list: List[np.ndarray],
    C_grid: Tuple[float, ...] = (0.05, 0.2, 0.5, 1.0, 2.0),
) -> Tuple[np.ndarray, List[np.ndarray], float]:
    """
    Select regularization `C` strictly via inner prompt-grouped 5-fold CV inside `tr55`,
    with fold-local StandardScaler for crisp L-BFGS conditioning across mixed score scales.
    Returns `(oof_probs_tr, eval_probs_list, best_C)`.
    """
    from .config_data import inner_prompt_folds

    folds = inner_prompt_folds(prompt_ids_tr, n_splits=5)
    n_classes = int(y_tr.max()) + 1
    best_c, best_bal, best_oof = C_grid[0], -1.0, None

    for c_val in C_grid:
        oof = np.zeros((len(y_tr), n_classes), dtype=np.float32)
        for itr, iva in folds:
            clf = make_scaled_logreg(C=c_val, max_iter=400, tol=2e-3)
            clf.fit(S_tr[itr], y_tr[itr])
            oof[np.ix_(iva, clf.classes_)] = clf.predict_proba(S_tr[iva])
        bal = balanced_accuracy_score(y_tr, oof.argmax(axis=-1))
        if bal > best_bal:
            best_bal, best_c, best_oof = bal, c_val, oof

    clf_full = make_scaled_logreg(C=best_c, max_iter=400, tol=2e-3)
    clf_full.fit(S_tr, y_tr)
    eval_probs = []
    for Se in S_eval_list:
        p = np.zeros((len(Se), n_classes), dtype=np.float32)
        p[:, clf_full.classes_] = clf_full.predict_proba(Se)
        eval_probs.append(p)
    return best_oof, eval_probs, float(best_c)
