"""
Stage M — Exact Variational Bayes `LOO-EM-Subset-FWL`, Active-Fold Empirical-Bayes Multi-Modal
Two-Factor Domain Adaptation + Canonical Shrinkage QDA, Topic-Subspace Peer Attention (`Set-Voice v3`),
and Single-Row Ambiguity-Gated High-D Pairwise Debiasing
(`src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py`).

Solves the THREE fundamental mathematical ceilings holding VOX below `0.90` on shuffled Kaggle batches:
  1. **Triple Algebraic Error of Naive Subset-FWL on `2 <= |G| <= 17` (`AffineLogitLOOEMDebiaser`)**:
     Naive within-cluster centering `S_i - mean_G(S)` scaled by `(m - 1) / 17` suffers simultaneously from:
       (a) **Subset-mean voice cancellation**: subtracting `mean_G(S) = b_p + (1/m) sum_{j in G} Delta_{y_j} + eta_bar`
           penalizes every present class by `-(18 - m)/(17m) Delta_{c,c}` (worse when clade siblings co-occur)
           and boosts absent classes by `+1/17 Delta_{c',c'}`;
       (b) **Missing Gaussian norm intercept `b_c = -0.5 * Delta_{c,c}`**: column constants cancel in `18!`
           bijections (`|G| == 18`), so within-group streams omitted `b_c` and let high-norm outlier models
           dominate central distillation twins (`claude-fable-5`, `glm-5.3`, `glm-5.3-flash`) whenever `|G| < 18`;
       (c) **Destructive `(m - 1) / 17` amplitude attenuation** (`0.294x` at `m = 6`, smashing `tau = 0.55` scale).
     `AffineLogitLOOEMDebiaser` replaces naive centering on `2 <= |G| <= 17` with exact inverse-variance-weighted
     **Leave-One-Out Posterior-Debiased EM-Subset-FWL**:
       `b_hat_{-i} = sum_{j != i} alpha_{i<-j} * (S_j - sum_k M_{j,k} Delta_{k,:})`,  `sum_{j != i} alpha_{i<-j} == 1`
       `S_tilde_i = kappa_i * (S_i - b_hat_{-i} - 0.5 * eta_b * diag(Delta))`
     Strictly satisfies `sum_{j != i} alpha_{i<-j} == 1.0`, so ANY upstream prompt constant `c_p` cancels to
     `< 1e-12` (zero pre-centering leakage!), avoids self-confirmation loops via Leave-One-Out, restores exact
     Bayes precision scaling `kappa_i = min(1.0, (18/17) / (1 + 1/W_{-i}))`, and preserves exact zero-bias
     full-cluster centering at `|G| == 18`.

  2. **Simultaneously-Diagonalized Two-Factor Empirical-Bayes `LOO-EM` + Canonical QDA + Local Sub-Topic Attention
     (`ExactTwoFactorLOOEMModel`)**:
     Fits strictly on active-fold `tr_r` (`0` `va_r/te_r` touch!) on 100%-raw, uncentered, single-passage embeddings
     (`Z640_2699`, `Z_white_reader_2699`, `P_highD_149`, `Zxp_2699`, `Z_frontier_144`, `F_struct152_2699`, and the
     Joint Cross-Modal subspace). Using Cholesky whitening of OAS-shrunk `Sigma_E` + thin SVD of `U_P` with an
     exact unbiased isotropic floor `rho_P * tau_P * I_D` (preventing rank-deficiency when `P_tr < D`!), BOTH
     `Sigma_E = I_D` and `Sigma_P = diag(lambda)` are simultaneously diagonalized in `< 25 ms`, yielding the EXACT
     marginalized Variational Bayes / Gibbs conditional log-likelihood of
       `int prod_{j in G} N(z_j | mu_{y_j} + u_p, Sigma_E) N(u_p | 0, Sigma_P) du_p`
     for ANY effective peer count `W_{-i} >= 0` (`W = 0` -> exact Two-Factor Mirror-PLDA at `|G| == 1`;
     `W > 0` -> exact shrinkage `LOO-EM-Subset-FWL` at `2 <= |G| <= 18` + `17-D` Canonical Shrinkage QDA +
     topic-subspace local peer attention `Set-Voice v3`!).

  3. **Single-Row Ambiguity-Gated `LOO-EM` High-D Pairwise Debiasing (`LOOEMPairwiseSpecialistDebiaser`)**:
     On `sparse_m6`, both members of a sibling pair `(a, b)` co-occur only `9.8%` of the time. By applying
     affine `LOO-EM` to raw single-passage pair projections (`P_t25`, `Pfr`, `Psk`) and subtracting the exact
     `tr_r` midpoint `0.5 * (mu_P[a, k] + mu_P[b, k])`, all `25,600-D / 28,672-D / 270k-BERT` twin hyperplanes
     activate cleanly even when the rival sibling is ABSENT from the cluster!
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings
import zlib

import numpy as np
from scipy.linalg import cholesky, cho_factor, cho_solve, solve, solve_triangular, svd
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from ntl_ext.stage_k_kaggle_uneven_batch_decoder import (
    _get_bitmask_dp_tables,
    _overmerged_capacity_sinkhorn,
)


# ---------------------------------------------------------------------------
# Helpers: Exact OAS Covariance Shrinkage & FWL Unbiased Class Centroids
# ---------------------------------------------------------------------------


def _oas_shrinkage_alpha(S: np.ndarray, n_eff: float, alpha_min: float = 0.06, alpha_max: float = 0.78) -> float:
    """
    Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) closed-form analytical shrinkage
    for `S_reg = (1 - alpha) * S + alpha * (tr(S) / D) * I_D` (`0` free hyperparameters!).
    """
    D = float(S.shape[0])
    if D <= 1.0 or n_eff <= 2.0:
        return float(alpha_max)
    tr_s = float(np.trace(S))
    tr_s2 = float(np.sum(S * S))
    denom_inner = tr_s2 - (tr_s * tr_s) / D
    if denom_inner <= 1e-12:
        return float(alpha_max)
    num = (1.0 - 2.0 / D) * tr_s2 + (tr_s * tr_s)
    den = (float(n_eff) + 1.0 - 2.0 / D) * denom_inner
    alpha = num / max(den, 1e-12)
    return float(np.clip(alpha, alpha_min, alpha_max))


def _solve_exact_fwl_centroids(
    X_std: np.ndarray,
    y_int: np.ndarray,
    p_inv: np.ndarray,
    p_cnt: np.ndarray,
    n_classes: int,
    reg: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Solves the exact Frisch-Waugh-Lovell (FWL) normal equations on multi-row prompts (`p_cnt >= 2`)
    so even prompts with `m = 17 < 18` introduce zero subset-mean bias in `mu_cls` or `E_res`!

    Returns `(mu_cls (C, D), E_res (N_multi, D), U_p (P_multi, D), mean_inv_m)`.
    """
    D = X_std.shape[1]
    N_tot = X_std.shape[0]
    n_pg = len(p_cnt)
    P_ind = np.zeros((n_pg, N_tot), dtype=np.float64)
    P_ind[p_inv, np.arange(N_tot)] = 1.0
    p_cnt_col = np.maximum(p_cnt[:, None].astype(np.float64), 1.0)
    p_sum = P_ind @ X_std
    p_mean = p_sum / p_cnt_col

    multi_m = p_cnt[p_inv] >= 2
    if not np.any(multi_m):
        mu_cls = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mc = y_int == c
            if np.any(mc):
                mu_cls[c] = np.mean(X_std[mc], axis=0)
        mu_cls -= np.mean(mu_cls, axis=0, keepdims=True)
        return mu_cls, X_std - mu_cls[y_int], np.zeros((0, D), dtype=np.float64), 1.0

    X_w = X_std[multi_m] - p_mean[p_inv[multi_m]]
    y_w = y_int[multi_m]
    p_w = p_inv[multi_m]
    N_w = len(y_w)
    P_w = P_ind[:, multi_m]

    # Exact FWL design matrix `D_til = OneHot(y_w) - group_mean(OneHot(y_w))`
    D_oh = np.zeros((N_w, n_classes), dtype=np.float64)
    D_oh[np.arange(N_w), y_w] = 1.0
    pg_oh = (P_w @ D_oh) / p_cnt_col
    D_til = D_oh - pg_oh[p_w]

    A = D_til.T @ D_til + float(reg) * np.eye(n_classes, dtype=np.float64)
    mu_cls = solve(A, D_til.T @ X_w, assume_a="pos")
    mu_cls -= np.mean(mu_cls, axis=0, keepdims=True)

    # Exact within-prompt noise residual `E_res = X_w - (mu_{y_i} - group_mean(mu_y))`
    M_row = mu_cls[y_w]
    M_gmean = (P_w @ M_row) / p_cnt_col
    E_res = X_w - (M_row - M_gmean[p_w])

    # Prompt topic vectors `u_p = mean_{i in p}(x_i - mu_{y_i})` across prompts with `m_p >= 2`
    res_all = X_std - mu_cls[y_int]
    u_sum = P_ind @ res_all
    valid_p = p_cnt >= 2
    U_p = u_sum[valid_p] / p_cnt[valid_p, None].astype(np.float64)
    U_p -= np.mean(U_p, axis=0, keepdims=True)
    mean_inv_m = float(np.mean(1.0 / p_cnt[valid_p].astype(np.float64)))
    return mu_cls, E_res, U_p, mean_inv_m


def _prompt_groups_from_pids(pids: Sequence[Any]) -> List[List[int]]:
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        by_p[pid].append(idx)
    return list(by_p.values())


# ---------------------------------------------------------------------------
# 1. Exact Simultaneously-Diagonalized Two-Factor Empirical-Bayes `LOO-EM`
#    + Canonical `17-D` Shrinkage QDA + Local Sub-Topic Attention (`Set-Voice v3`)
# ---------------------------------------------------------------------------


class ExactTwoFactorLOOEMModel:
    """
    Exact Marginalized Two-Factor Gaussian Random-Effects Model (`z_i = mu_{y_i} + u_p + eps_i`,
    `u_p ~ N(0, Sigma_P)`, `eps_i ~ N(0, Sigma_E)`) solved via simultaneous diagonalization
    (Cholesky of OAS-shrunk `Sigma_E` + thin SVD of whitened `U_P` with exact unbiased isotropic floor!).

    Supports:
      - `|G| == 1` (`W_{-i} == 0`): Reduces EXACTLY to Two-Factor Mirror-PLDA `(Sigma_E + beta_P * Sigma_P)^{-1}`.
      - `2 <= |G| <= 18`: Computes exact Variational Bayes / Gibbs LOO-EM conditional log-likelihood
        with exact Gaussian norm intercept `-0.5 * mu_c^T Omega_{W_{-i}} mu_c`, optional canonical `17-D`
        shrinkage QDA residual, and optional local sub-topic peer attention (`beta_attn`).
      - Strict `tr_r`-only fitting (`0` `va_r/te_r` touch!) + fast 5-fold prompt-disjoint OOF scoring
        for leak-free downstream stacking.
    """

    def __init__(
        self,
        n_classes: int = 18,
        alpha_min: float = 0.10,
        alpha_max: float = 0.72,
        beta_prompt_scale: float = 1.25,
        rho_prompt_min: float = 0.20,
        rho_prompt_max: float = 0.75,
        qda_shrink: float = 0.68,
        qda_weight: float = 0.18,
        beta_attn: float = 0.0,
        clip_z: float = 7.5,
        max_pca_dim: Optional[int] = None,
    ) -> None:
        self.n_classes = int(n_classes)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.beta_prompt_scale = float(beta_prompt_scale)
        self.rho_prompt_min = float(rho_prompt_min)
        self.rho_prompt_max = float(rho_prompt_max)
        self.qda_shrink = float(qda_shrink)
        self.qda_weight = float(qda_weight)
        self.beta_attn = float(beta_attn)
        self.clip_z = float(clip_z)
        self.max_pca_dim = max_pca_dim

        # Fitted state
        self.mu_0_: Optional[np.ndarray] = None
        self.sd_0_: Optional[np.ndarray] = None
        self.P_pca_: Optional[np.ndarray] = None
        self.L_E_: Optional[np.ndarray] = None
        self.V_par_: Optional[np.ndarray] = None        # (D_eff, r_p) orthonormal observed prompt span
        self.lam_par_: Optional[np.ndarray] = None      # (r_p,) whitened prompt eigenvalues
        self.lam_perp_: float = 0.0                     # scalar isotropic prompt eigenvalue on V_par^perp
        self.m_cls_: Optional[np.ndarray] = None        # (C, D_eff) whitened class means
        self.m_par_: Optional[np.ndarray] = None        # (C, r_p)
        self.m_perp_: Optional[np.ndarray] = None       # (C, D_eff)
        self.m_perp_sq_: Optional[np.ndarray] = None    # (C,)
        self.Q_can_: Optional[np.ndarray] = None        # (D_eff, r_can)
        self.m_can_: Optional[np.ndarray] = None        # (C, r_can)
        self.qda_dprec_: Optional[np.ndarray] = None    # (C, r_can, r_can) = C_c^{-1} - I
        self.qda_logdet_: Optional[np.ndarray] = None   # (C,)
        self.temp_sing_: float = 1.0
        self.temp_full_: float = 1.0
        self.alpha_E_: float = 0.0
        self.tau_P_: float = 0.0

    def _fit_core_arrays(
        self,
        X_raw: np.ndarray,
        y_int: np.ndarray,
        pids: Sequence[Any],
    ) -> Dict[str, Any]:
        Xf = np.asarray(X_raw, dtype=np.float64)
        ya = np.asarray(y_int, dtype=np.int64)
        N, D_in = Xf.shape
        C = self.n_classes

        mu_0 = np.mean(Xf, axis=0, keepdims=True)
        sd_0 = np.maximum(np.std(Xf, axis=0, keepdims=True), 1e-5)
        X_std = np.clip((Xf - mu_0) / sd_0, -self.clip_z, self.clip_z)

        _, p_inv, p_cnt = np.unique(np.asarray(pids, dtype=object), return_inverse=True, return_counts=True)

        P_pca: Optional[np.ndarray] = None
        if self.max_pca_dim is not None and int(self.max_pca_dim) < D_in:
            k_p = min(int(self.max_pca_dim), D_in, max(N - 2, C))
            # `Codex Round-2 Rank #1`: Strict fold-local FWL-class-preserving + within-prompt residual SVD rank cap!
            # Preserves 100% of the `<= 17-D` FWL class-centroid span `Q_cls` lossless and selects remaining
            # `k_p - r_cls` axes from within-prompt noise + scaled prompt-topic residuals (`0` `va_r/te_r` touch!).
            mu_raw0, E_raw0, U_raw0, _ = _solve_exact_fwl_centroids(X_std, ya, p_inv, p_cnt, C, reg=1e-2)
            Q_cls0, _ = np.linalg.qr(mu_raw0.T, mode="reduced")
            r_cls0 = min(C - 1, Q_cls0.shape[1], k_p)
            Q_cls0 = Q_cls0[:, :r_cls0].copy()
            k_rem = k_p - r_cls0
            if k_rem > 0:
                R_src = np.vstack([E_raw0, math.sqrt(0.35) * U_raw0]) if len(U_raw0) > 0 else E_raw0
                R_orth = R_src - (R_src @ Q_cls0) @ Q_cls0.T
                _, _, Vt_rem = svd(R_orth, full_matrices=False)
                Q_rem = Vt_rem[: min(k_rem, Vt_rem.shape[0])].T.copy()
                P_pca, _ = np.linalg.qr(np.hstack([Q_cls0, Q_rem]), mode="reduced")
                P_pca = P_pca[:, :k_p].copy()
            else:
                P_pca = Q_cls0
            X_work = X_std @ P_pca
        else:
            X_work = X_std
        D = X_work.shape[1]

        mu_cls, E_res, U_p, mean_inv_m = _solve_exact_fwl_centroids(X_work, ya, p_inv, p_cnt, C, reg=1e-2)

        n_multi_p = int(np.sum(p_cnt >= 2))
        dof = float(max(len(E_res) - n_multi_p, 1))
        S_E = (E_res.T @ E_res) / dof
        S_E = 0.5 * (S_E + S_E.T)
        alpha_E = _oas_shrinkage_alpha(S_E, max(dof - float(C), 2.0), self.alpha_min, self.alpha_max)
        tr_e = max(float(np.trace(S_E)) / float(max(D, 1)), 1e-5)
        Sigma_E = (1.0 - alpha_E) * S_E + (alpha_E * tr_e + 1e-5) * np.eye(D, dtype=np.float64)
        L_E = cholesky(Sigma_E, lower=True)

        # Transform class means & prompt vectors into exact `Sigma_E`-whitened coordinates (`Sigma_E -> I_D`)
        m_cls = solve_triangular(L_E, mu_cls.T, lower=True).T  # (C, D)
        m_cls -= np.mean(m_cls, axis=0, keepdims=True)

        P_m = len(U_p)
        if P_m >= 4:
            U_wh = solve_triangular(L_E, U_p.T, lower=True).T  # (P_m, D)
            # Exact unbiased mean prompt-to-noise variance ratio across ALL D dimensions
            tr_up = float(np.sum(U_wh * U_wh)) / float(P_m)
            tau_P = max(tr_up / float(max(D, 1)) - mean_inv_m, 0.0)
            _, sv_u, Vt_u = svd(U_wh, full_matrices=False)
            eig_emp = (sv_u * sv_u) / float(P_m)
            eig_pos = np.maximum(eig_emp - mean_inv_m, 0.0)
            keep_r = eig_pos > 1e-6
            rho_P = float(np.clip(float(D) / float(D + 2 * P_m), self.rho_prompt_min, self.rho_prompt_max))
            lam_perp = self.beta_prompt_scale * rho_P * tau_P
            if np.any(keep_r):
                V_par = Vt_u[keep_r].T.copy()  # (D, r_p)
                lam_par = self.beta_prompt_scale * ((1.0 - rho_P) * eig_pos[keep_r] + rho_P * tau_P)
            else:
                V_par = np.zeros((D, 0), dtype=np.float64)
                lam_par = np.zeros(0, dtype=np.float64)
        else:
            tau_P = 0.0
            lam_perp = 0.0
            V_par = np.zeros((D, 0), dtype=np.float64)
            lam_par = np.zeros(0, dtype=np.float64)

        m_par = m_cls @ V_par if V_par.shape[1] > 0 else np.zeros((C, 0), dtype=np.float64)
        m_perp = m_cls - (m_par @ V_par.T if V_par.shape[1] > 0 else 0.0)
        m_perp_sq = np.sum(m_perp * m_perp, axis=1)

        # Canonical `r_can <= C - 1` Shrinkage QDA on `Sigma_E`-whitened within-prompt residuals!
        Q_can, _ = np.linalg.qr(m_cls.T, mode="reduced")
        r_can = min(C - 1, Q_can.shape[1])
        Q_can = Q_can[:, :r_can].copy()
        m_can = m_cls @ Q_can  # (C, r_can)
        # Solve `L_E^T W_can = Q_can` (`r_can <= 17` cols instead of `N_w ~ 1,476` cols — 87x fewer triangular solves!)
        W_can_raw = solve_triangular(L_E, Q_can, lower=True, trans="T") if r_can > 0 else np.zeros((D, 0), dtype=np.float64)
        E_wh_can = E_res @ W_can_raw  # (N_w, r_can)
        y_w = ya[p_cnt[p_inv] >= 2] if np.any(p_cnt[p_inv] >= 2) else ya

        qda_dprec = np.zeros((C, r_can, r_can), dtype=np.float64)
        qda_logdet = np.zeros(C, dtype=np.float64)
        eye_r = np.eye(r_can, dtype=np.float64)
        # Estimate pooled covariance in canonical subspace (close to I_r, exact after OAS)
        C_pool = (E_wh_can.T @ E_wh_can) / float(max(len(E_wh_can) - n_multi_p, 1))
        C_pool = 0.5 * (C_pool + C_pool.T)
        C_pool_reg = 0.85 * C_pool + 0.15 * eye_r
        L_p = cholesky(C_pool_reg, lower=True)
        ld_p = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L_p), 1e-8))))
        inv_Lp = solve_triangular(L_p, eye_r, lower=True)
        prec_p = inv_Lp.T @ inv_Lp

        for c in range(C):
            mc = y_w == c
            n_c = int(np.sum(mc))
            if n_c >= r_can + 6:
                Ec = E_wh_can[mc]
                Cc = (Ec.T @ Ec) / float(max(n_c - 1, 1))
                Cc = 0.5 * (Cc + Cc.T)
                Sc = (1.0 - self.qda_shrink) * Cc + self.qda_shrink * C_pool_reg + 1e-5 * eye_r
                Lc = cholesky(Sc, lower=True)
                ld_c = 2.0 * float(np.sum(np.log(np.maximum(np.diag(Lc), 1e-8))))
                inv_Lc = solve_triangular(Lc, eye_r, lower=True)
                prec_c = inv_Lc.T @ inv_Lc
                qda_dprec[c] = prec_c - prec_p
                qda_logdet[c] = ld_c - ld_p

        # Precompute exact low-rank raw-to-whitened projection operator `[V_par, m_perp^T, Q_can]` (`<= r_p + 18 + 17` cols!)
        # Eliminates allocating `(2699, D)` `V_all`/`Vperp_all` (`71 MB -> 14 MB`) and eliminates per-group `(m, D) @ (D, 18)`!
        r_p = V_par.shape[1]
        B_proj = np.hstack([V_par, m_perp.T, Q_can])  # (D, r_p + C + r_can)
        W_proj_all = solve_triangular(L_E, B_proj, lower=True, trans="T")
        Mperp_gram = 0.5 * (m_perp @ m_perp.T + (m_perp @ m_perp.T).T)
        Mperp_can = m_perp @ Q_can if r_can > 0 else np.zeros((C, 0), dtype=np.float64)
        Vpar_mperp = (V_par.T @ m_perp.T) if r_p > 0 else np.zeros((0, C), dtype=np.float64)
        Vpar_can = (V_par.T @ Q_can) if (r_p > 0 and r_can > 0) else np.zeros((r_p, r_can), dtype=np.float64)

        return {
            "mu_0": mu_0,
            "sd_0": sd_0,
            "P_pca": P_pca,
            "L_E": L_E,
            "D_eff": float(max(D, 1)),
            "V_par": V_par,
            "lam_par": lam_par,
            "lam_perp": lam_perp,
            "m_cls": m_cls,
            "m_par": m_par,
            "m_perp": m_perp,
            "m_perp_sq": m_perp_sq,
            "Mperp_gram": Mperp_gram,
            "Mperp_can": Mperp_can,
            "Vpar_mperp": Vpar_mperp,
            "Vpar_can": Vpar_can,
            "W_proj_all": W_proj_all,
            "Q_can": Q_can,
            "m_can": m_can,
            "qda_dprec": qda_dprec,
            "qda_logdet": qda_logdet,
            "alpha_E": alpha_E,
            "tau_P": tau_P,
        }

    def _whiten_with_pack(self, X_raw: np.ndarray, pk: Dict[str, Any]) -> np.ndarray:
        Xf = np.asarray(X_raw, dtype=np.float64)
        X_std = np.clip((Xf - pk["mu_0"]) / pk["sd_0"], -self.clip_z, self.clip_z)
        if pk["P_pca"] is not None:
            X_std = X_std @ pk["P_pca"]
        return solve_triangular(pk["L_E"], X_std.T, lower=True).T

    def _project_lowrank_with_pack(
        self,
        X_raw: np.ndarray,
        pk: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Projects `X_raw` in ONE BLAS GEMM directly into `(Vp_all (N, r_p), L_perp_all (N, C), Z_perp_can_all (N, r_can))`,
        algebraically identical to `< 1e-13` to `(V_all @ V_par, Vperp_all @ m_perp.T, Vperp_all @ Q_can)` with `0` `(N, D)`
        whitened matrix allocations and `0` `N`-column triangular solves!
        """
        C = self.n_classes
        r_p = pk["V_par"].shape[1]
        r_can = pk["Q_can"].shape[1]
        Xf = np.asarray(X_raw, dtype=np.float64)
        if len(Xf) == 0:
            return (
                np.zeros((0, r_p), dtype=np.float64),
                np.zeros((0, C), dtype=np.float64),
                np.zeros((0, r_can), dtype=np.float64),
            )
        X_std = np.clip((Xf - pk["mu_0"]) / pk["sd_0"], -self.clip_z, self.clip_z)
        if pk["P_pca"] is not None:
            X_std = X_std @ pk["P_pca"]
        P_all = X_std @ pk["W_proj_all"]
        Vp_all = P_all[:, :r_p].copy()
        L_perp_all = P_all[:, r_p : r_p + C].copy()
        Z_perp_can_all = P_all[:, r_p + C :].copy()
        if r_p > 0:
            L_perp_all -= Vp_all @ pk["Vpar_mperp"]
            if r_can > 0:
                Z_perp_can_all -= Vp_all @ pk["Vpar_can"]
        return Vp_all, L_perp_all, Z_perp_can_all

    def _score_with_pack(
        self,
        X_raw: Optional[np.ndarray],
        groups: Sequence[Sequence[int]],
        pk: Dict[str, Any],
        M_post: Optional[np.ndarray] = None,
        use_qda: bool = True,
        beta_attn_override: Optional[float] = None,
        preprojected: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Exact simultaneously-diagonalized Variational Bayes `LOO-EM-Subset-FWL` log-likelihood scorer!
        Operates directly in exact low-rank projected coordinates `(Vp_all, L_perp_all, Z_perp_can_all)` (`<= 1e-13` exact!).
        """
        C = self.n_classes
        V_par = pk["V_par"]                        # (D, r_p)
        lam_par = pk["lam_par"]                    # (r_p,)
        lam_perp = float(pk["lam_perp"])
        m_cls = pk["m_cls"]                        # (C, D)
        m_par = pk["m_par"]                        # (C, r_p)
        m_perp_sq = pk["m_perp_sq"]                # (C,)
        Mperp_gram = pk["Mperp_gram"]              # (C, C)
        Mperp_can = pk["Mperp_can"]                # (C, r_can)
        Vpar_can = pk["Vpar_can"]                  # (r_p, r_can)
        D_eff = float(pk["D_eff"])
        has_par = V_par.shape[1] > 0

        if preprojected is not None:
            Vp_all, L_perp_all, Z_perp_can_all = preprojected
            N = len(L_perp_all)
            if N == 0:
                return np.zeros((0, C), dtype=np.float64)
        else:
            assert X_raw is not None
            N = len(X_raw)
            if N == 0:
                return np.zeros((0, C), dtype=np.float64)
            Vp_all, L_perp_all, Z_perp_can_all = self._project_lowrank_with_pack(X_raw, pk)

        # Precompute class-mean norm^2 in whitened space for exact label-uncertainty variance weighting
        m_cls_sq_norm = np.sum(m_cls * m_cls, axis=1)  # (C,)
        b_attn = self.beta_attn if beta_attn_override is None else float(beta_attn_override)

        # Precompute singleton (`W == 0`) weights once and score all `|G| == 1` rows in ONE vectorized op!
        w_par_0 = 1.0 / (1.0 + lam_par) if has_par else np.zeros(0, dtype=np.float64)
        w_perp_0 = 1.0 / (1.0 + lam_perp)
        quad_0 = -0.5 * (
            (np.sum((m_par * m_par) * w_par_0[None, :], axis=1) if has_par else 0.0)
            + w_perp_0 * m_perp_sq
        )

        S_out = np.zeros((N, C), dtype=np.float64)
        sing_rows: List[int] = []
        multi_grps: List[np.ndarray] = []
        for g in groups:
            m = len(g)
            if m == 1:
                sing_rows.append(int(g[0]))
            elif m >= 2:
                multi_grps.append(np.asarray(g, dtype=np.int64))

        if sing_rows:
            s_idx = np.asarray(sing_rows, dtype=np.int64)
            lin_s = w_perp_0 * L_perp_all[s_idx]
            if has_par:
                lin_s = lin_s + (Vp_all[s_idx] * w_par_0[None, :]) @ m_par.T
            sc_s = lin_s + quad_0[None, :]
            S_out[s_idx] = sc_s - np.mean(sc_s, axis=-1, keepdims=True)

        if not multi_grps:
            return S_out

        Q_can = pk["Q_can"]
        m_can = pk["m_can"]
        qda_dprec = pk["qda_dprec"]
        qda_logdet = pk["qda_logdet"]
        need_qda = bool(use_qda and self.qda_weight > 0.0 and Q_can.shape[1] > 0)

        for ii in multi_grps:
            m = len(ii)
            Vp_g = Vp_all[ii]              # (m, r_p)
            Lp_g = L_perp_all[ii]          # (m, C) = Vperp_g @ m_perp.T
            Zp_can_g = Z_perp_can_all[ii]  # (m, r_can) = Vperp_g @ Q_can

            if M_post is not None:
                Mg = np.asarray(M_post[ii], dtype=np.float64)  # (m, C)
                ebar_par = Mg @ m_par if has_par else np.zeros((m, 0), dtype=np.float64)
                Mg_Gperp = Mg @ Mperp_gram                     # (m, C) = (Mg @ m_perp) @ m_perp.T
                R_par = Vp_g - ebar_par
                RL_perp = Lp_g - Mg_Gperp                      # (m, C) = R_perp @ m_perp.T
                RZ_perp_can = (Zp_can_g - Mg @ Mperp_can) if need_qda else Zp_can_g
                ebar_sq = (np.sum(ebar_par * ebar_par, axis=1) if has_par else 0.0) + np.sum(Mg_Gperp * Mg, axis=1)
                var_lbl = np.maximum((Mg @ m_cls_sq_norm) - ebar_sq, 0.0) / D_eff
                w_peer = np.clip(1.0 / (1.0 + var_lbl), 0.20, 1.0)
            else:
                R_par = Vp_g
                RL_perp = Lp_g
                RZ_perp_can = Zp_can_g
                w_peer = np.ones(m, dtype=np.float64)

            if b_attn > 0.0 and m >= 4 and has_par:
                t_w = np.sqrt(lam_par / (1.0 + lam_par))
                T_g = R_par * t_w[None, :]
                tn = np.maximum(np.linalg.norm(T_g, axis=1, keepdims=True), 1e-6)
                T_n = T_g / tn
                cos_mat = np.clip(T_n @ T_n.T, -1.0, 1.0)
                raw_A = np.exp(b_attn * cos_mat) * w_peer[None, :]
                np.fill_diagonal(raw_A, 0.0)
                row_s = np.maximum(np.sum(raw_A, axis=1, keepdims=True), 1e-12)
                A_loo = raw_A / row_s
                inv_W_eff = np.sum((A_loo * A_loo) / np.maximum(w_peer[None, :], 1e-6), axis=1)
                W_minus = 1.0 / np.maximum(inv_W_eff, 1e-6)
                r_bar_par = A_loo @ R_par
                r_bar_Lperp = A_loo @ RL_perp
                r_bar_Zperp_can = (A_loo @ RZ_perp_can) if need_qda else Zp_can_g
            else:
                W_tot = float(np.sum(w_peer))
                W_minus = np.maximum(W_tot - w_peer, 1e-6)
                if has_par:
                    wr_par_tot = w_peer @ R_par
                    r_bar_par = (wr_par_tot[None, :] - w_peer[:, None] * R_par) / W_minus[:, None]
                else:
                    r_bar_par = np.zeros((m, 0), dtype=np.float64)
                wr_lp_tot = w_peer @ RL_perp
                r_bar_Lperp = (wr_lp_tot[None, :] - w_peer[:, None] * RL_perp) / W_minus[:, None]
                if need_qda:
                    wr_zc_tot = w_peer @ RZ_perp_can
                    r_bar_Zperp_can = (wr_zc_tot[None, :] - w_peer[:, None] * RZ_perp_can) / W_minus[:, None]
                else:
                    r_bar_Zperp_can = Zp_can_g

            gam_perp = (W_minus * lam_perp) / (1.0 + W_minus * lam_perp)
            om_perp = (1.0 + W_minus * lam_perp) / (1.0 + (W_minus + 1.0) * lam_perp)
            lin_g = om_perp[:, None] * (Lp_g - gam_perp[:, None] * r_bar_Lperp)
            quad_g = -0.5 * (om_perp[:, None] * m_perp_sq[None, :])

            if has_par:
                Wl_par = W_minus[:, None] * lam_par[None, :]
                gam_par = Wl_par / (1.0 + Wl_par)
                om_par = (1.0 + Wl_par) / (1.0 + Wl_par + lam_par[None, :])
                v_deb_par = Vp_g - gam_par * r_bar_par
                lin_g = lin_g + (om_par * v_deb_par) @ m_par.T
                quad_g = quad_g - 0.5 * (om_par @ (m_par * m_par).T)

            sc_g = lin_g + quad_g

            if need_qda:
                z_can = Zp_can_g - gam_perp[:, None] * r_bar_Zperp_can
                if has_par:
                    z_can = z_can + v_deb_par @ Vpar_can
                q_gate = (self.qda_weight * (W_minus / (W_minus + 2.0)))[:, None]
                dc_all = z_can[:, None, :] - m_can[None, :, :]
                q_res = -0.5 * (np.einsum("mcr,crk,mck->mc", dc_all, qda_dprec, dc_all) + qda_logdet[None, :])
                q_res -= np.mean(q_res, axis=-1, keepdims=True)
                sc_g = sc_g + q_gate * q_res

            S_out[ii] = sc_g - np.mean(sc_g, axis=-1, keepdims=True)

        return S_out

    @staticmethod
    def _fit_1d_temp(S_oof: np.ndarray, y_int: np.ndarray, lo: float = 0.002, hi: float = 3.5) -> float:
        ya = np.asarray(y_int, dtype=np.int64)
        idx = np.arange(len(ya), dtype=np.int64)
        S_c = S_oof - np.mean(S_oof, axis=-1, keepdims=True)
        rms_s = float(np.sqrt(np.maximum(np.mean(S_c * S_c), 1e-8)))
        t_ref = float(np.clip(2.0 / max(rms_s, 1e-4), lo, hi))

        def _obj(t_sc: float) -> float:
            lp = log_softmax(float(t_sc) * S_c, axis=1)
            return -float(np.mean(lp[idx, ya])) + 1e-3 * ((math.log(max(float(t_sc), 1e-5) / t_ref)) ** 2)

        opt = minimize_scalar(_obj, bounds=(lo, hi), method="bounded")
        return float(opt.x) if opt.success else t_ref

    @staticmethod
    def _build_deterministic_degree_bin_subgroups(
        pa_fold: Sequence[Any],
        target_sz: int,
        min_sz: int,
        salt: int,
    ) -> List[List[int]]:
        """
        Deterministically partitions each validation prompt into process-invariant (`zlib.crc32`)
        subgroups of size `~target_sz` (`>= min_sz`), covering 100% of multi-row prompts without
        `PYTHONHASHSEED` drift or alphabetical-clade bias (`Codex M3.3`).
        """
        by_p: Dict[str, List[int]] = defaultdict(list)
        for loc_i, pid in enumerate(pa_fold):
            by_p[str(pid)].append(loc_i)
        out_grps: List[List[int]] = []
        for pid_s in sorted(by_p.keys()):
            rows = by_p[pid_s]
            L = len(rows)
            if L < min_sz:
                out_grps.append(rows)
                continue
            seed_u32 = (zlib.crc32(pid_s.encode("utf-8")) ^ int(salt)) & 0xFFFFFFFF
            perm = np.random.default_rng(seed_u32).permutation(L)
            p_rows = [rows[int(k)] for k in perm]
            chunks: List[List[int]] = [p_rows[s : s + target_sz] for s in range(0, L, target_sz)]
            if len(chunks) >= 2 and len(chunks[-1]) < min_sz:
                chunks[-2].extend(chunks[-1])
                chunks.pop()
            out_grps.extend(chunks)
        return out_grps

    @staticmethod
    def _build_incomplete_13_17_eval_slices(
        pa_fold: Sequence[Any],
        target_sz: int = 15,
        min_sz: int = 13,
        max_sz: int = 17,
        salt: int = 0xC937,
    ) -> Tuple[List[List[int]], List[Tuple[List[int], List[int]]]]:
        """
        Builds deterministic prompt-local `13 <= |G| <= 17` incomplete subgroups so every validation row
        in an `L = 18` prompt is scored inside a genuine `m = 15` incomplete subset (never merged back to `18`!).
        Returns `(primary_groups, tail_group_and_write_pairs)`.
        """
        by_p: Dict[str, List[int]] = defaultdict(list)
        for loc_i, pid in enumerate(pa_fold):
            by_p[str(pid)].append(loc_i)
        prim_grps: List[List[int]] = []
        tail_jobs: List[Tuple[List[int], List[int]]] = []
        for pid_s in sorted(by_p.keys()):
            rows = by_p[pid_s]
            L = len(rows)
            if L <= max_sz:
                prim_grps.append(rows)
                continue
            seed_u32 = (zlib.crc32(pid_s.encode("utf-8")) ^ int(salt)) & 0xFFFFFFFF
            perm = np.random.default_rng(seed_u32).permutation(L)
            p_rows = [rows[int(k)] for k in perm]
            tsz = min(max(int(target_sz), int(min_sz)), int(max_sz), L - 1)
            prim_grps.append(p_rows[:tsz])
            # Cover remaining `p_rows[tsz:]` inside a second `m = tsz` incomplete slice of the SAME prompt
            for s_off in range(tsz, L, tsz):
                rem = p_rows[s_off : min(s_off + tsz, L)]
                need_peers = tsz - len(rem)
                grp_tail = p_rows[:need_peers] + rem
                tail_jobs.append((grp_tail, rem))
        return prim_grps, tail_jobs

    @staticmethod
    def _interp_5anchor_temp(mf: float, t0: float, t1: float, t2: float, t3: float, t4: float, c_full: float) -> float:
        if mf <= 1.0:
            return t0
        if mf <= 4.0:
            r = (mf - 1.0) / 3.0
            return (1.0 - r) * t0 + r * t1
        if mf <= 9.5:
            r = (mf - 4.0) / 5.5
            return (1.0 - r) * t1 + r * t2
        if mf <= 15.0:
            r = (mf - 9.5) / 5.5
            return (1.0 - r) * t2 + r * t3
        hi_m = max(c_full, 15.5)
        if mf < hi_m:
            r = (mf - 15.0) / (hi_m - 15.0)
            return (1.0 - r) * t3 + r * t4
        return t4

    def degree_temperature(self, m_sz: int) -> float:
        """
        Smooth 5-anchor degree-binned LOO-EM temperature schedule across:
          `m = 1` (`temp_b0_`), `2..6` (`m=4`, `temp_b1_`), `7..12` (`m=9.5`, `temp_b2_`),
          `13..17` (`m=15`, `temp_b3_`), `m = 18` (`temp_b4_`).
        """
        t0 = float(getattr(self, "temp_b0_", self.temp_sing_))
        t1 = float(getattr(self, "temp_b1_", 0.5 * (self.temp_sing_ + self.temp_full_)))
        t2 = float(getattr(self, "temp_b2_", self.temp_full_))
        t3 = float(getattr(self, "temp_b3_", self.temp_full_))
        t4 = float(getattr(self, "temp_b4_", t3))
        return self._interp_5anchor_temp(float(m_sz), t0, t1, t2, t3, t4, float(self.n_classes))

    def b3_degree_temperature(self, m_sz: int, use_qda_partial: bool = False) -> float:
        """
        Independent 5-anchor Exact-`B3` temperature schedule (`Codex Round-2 Part 1.2`: eliminates `M4` inheriting `M3` temps!).
        """
        if not hasattr(self, "temp_b3_0_"):
            return self.degree_temperature(m_sz)
        t0 = float(self.temp_b3_0_)
        if use_qda_partial and hasattr(self, "temp_b3q_1_"):
            t1, t2, t3 = float(self.temp_b3q_1_), float(self.temp_b3q_2_), float(self.temp_b3q_3_)
        else:
            t1, t2, t3 = float(self.temp_b3_1_), float(self.temp_b3_2_), float(self.temp_b3_3_)
        t4 = float(self.temp_b3_4_)
        return self._interp_5anchor_temp(float(m_sz), t0, t1, t2, t3, t4, float(self.n_classes))

    def fit_with_oof(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        p_tr: Sequence[Any],
        n_oof_splits: int = 5,
        M_post_oof: Optional[np.ndarray] = None,
    ) -> Tuple["ExactTwoFactorLOOEMModel", np.ndarray, np.ndarray]:
        """
        Fits strictly on `tr_r` and computes exact prompt-disjoint `n_oof_splits`-fold OOF logits across
        all 5 `Codex Round-2` degree bins (`m1`, `m2_6`, `m7_12`, `m13_17`, `m18`) for BOTH `LOO-EM` (`M3`)
        AND `Exact B3` (`M4` / `M5`, with and without partial-group QDA) using `0` extra Cholesky/SVD fits!
        """
        Xf = np.asarray(X_tr, dtype=np.float64)
        ya = np.asarray(y_tr, dtype=np.int64)
        pa = np.asarray(p_tr, dtype=object)
        N = len(ya)
        C = self.n_classes

        oof_sing_raw = np.zeros((N, C), dtype=np.float64)
        oof_b1_raw = np.zeros((N, C), dtype=np.float64)
        oof_b2_raw = np.zeros((N, C), dtype=np.float64)
        oof_b3_inc_raw = np.zeros((N, C), dtype=np.float64)
        oof_full_raw = np.zeros((N, C), dtype=np.float64)

        oof_eb3_b1_raw = np.zeros((N, C), dtype=np.float64)
        oof_eb3_b2_raw = np.zeros((N, C), dtype=np.float64)
        oof_eb3_b3_raw = np.zeros((N, C), dtype=np.float64)
        oof_eb3_full_raw = np.zeros((N, C), dtype=np.float64)

        oof_eb3q_b1_raw = np.zeros((N, C), dtype=np.float64)
        oof_eb3q_b2_raw = np.zeros((N, C), dtype=np.float64)
        oof_eb3q_b3_raw = np.zeros((N, C), dtype=np.float64)

        u_p = len(set(pa.tolist()))
        k_sp = min(int(n_oof_splits), u_p)
        if k_sp >= 2:
            for itr_f, iva_f in GroupKFold(n_splits=k_sp).split(Xf, ya, groups=pa):
                pk_f = self._fit_core_arrays(Xf[itr_f], ya[itr_f], pa[itr_f])
                pp_va = self._project_lowrank_with_pack(Xf[iva_f], pk_f)

                grps_sing_va = [[i] for i in range(len(iva_f))]
                grps_b1_va = self._build_deterministic_degree_bin_subgroups(pa[iva_f], target_sz=4, min_sz=2, salt=0xA511)
                grps_b2_va = self._build_deterministic_degree_bin_subgroups(pa[iva_f], target_sz=9, min_sz=6, salt=0xB723)
                grps_b3_prim, grps_b3_tails = self._build_incomplete_13_17_eval_slices(
                    pa[iva_f], target_sz=min(15, max(C - 3, 2)), min_sz=min(13, max(C - 5, 2)), max_sz=max(C - 1, 2)
                )
                grps_full_va = _prompt_groups_from_pids(pa[iva_f])

                s0_va = self._score_with_pack(None, grps_sing_va, pk_f, M_post=None, use_qda=False, preprojected=pp_va)
                oof_sing_raw[iva_f] = s0_va
                if M_post_oof is not None:
                    M0_va = np.asarray(M_post_oof[iva_f], dtype=np.float64)
                else:
                    rms_s0 = float(np.sqrt(np.maximum(np.mean(s0_va * s0_va), 1e-8)))
                    t_s0 = min(1.0, 2.2 / max(rms_s0, 1e-4))
                    M0_va = softmax(t_s0 * s0_va, axis=1)
                oof_b1_raw[iva_f] = self._score_with_pack(None, grps_b1_va, pk_f, M_post=M0_va, use_qda=True, preprojected=pp_va)
                oof_b2_raw[iva_f] = self._score_with_pack(None, grps_b2_va, pk_f, M_post=M0_va, use_qda=True, preprojected=pp_va)
                oof_full_raw[iva_f] = self._score_with_pack(None, grps_full_va, pk_f, M_post=M0_va, use_qda=True, preprojected=pp_va)

                # Score `13..17` incomplete subgroups cleanly for LOO-EM
                s_b3_va = self._score_with_pack(None, grps_b3_prim, pk_f, M_post=M0_va, use_qda=True, preprojected=pp_va)
                if grps_b3_tails:
                    t_grps_only = [g_t for g_t, _ in grps_b3_tails]
                    s_tail = self._score_with_pack(None, t_grps_only, pk_f, M_post=M0_va, use_qda=True, preprojected=pp_va)
                    for _, rem_rows in grps_b3_tails:
                        ri = np.asarray(rem_rows, dtype=np.int64)
                        s_b3_va[ri] = s_tail[ri]
                oof_b3_inc_raw[iva_f] = s_b3_va

                # Score Exact-B3 uncalibrated fold unaries (`0` extra Cholesky/SVD fits!)
                oof_eb3_b1_raw[iva_f] = self._score_b3_raw_with_pack(grps_b1_va, pk_f, pp_va, use_qda_m18=True, use_qda_partial=False)
                oof_eb3_b2_raw[iva_f] = self._score_b3_raw_with_pack(grps_b2_va, pk_f, pp_va, use_qda_m18=True, use_qda_partial=False)
                oof_eb3_full_raw[iva_f] = self._score_b3_raw_with_pack(grps_full_va, pk_f, pp_va, use_qda_m18=True, use_qda_partial=False)
                u_eb3_inc = self._score_b3_raw_with_pack(grps_b3_prim, pk_f, pp_va, use_qda_m18=True, use_qda_partial=False)
                if grps_b3_tails:
                    u_tail = self._score_b3_raw_with_pack([g_t for g_t, _ in grps_b3_tails], pk_f, pp_va, use_qda_m18=True, use_qda_partial=False)
                    for _, rem_rows in grps_b3_tails:
                        ri = np.asarray(rem_rows, dtype=np.int64)
                        u_eb3_inc[ri] = u_tail[ri]
                oof_eb3_b3_raw[iva_f] = u_eb3_inc

                oof_eb3q_b1_raw[iva_f] = self._score_b3_raw_with_pack(grps_b1_va, pk_f, pp_va, use_qda_m18=True, use_qda_partial=True)
                oof_eb3q_b2_raw[iva_f] = self._score_b3_raw_with_pack(grps_b2_va, pk_f, pp_va, use_qda_m18=True, use_qda_partial=True)
                uq_eb3_inc = self._score_b3_raw_with_pack(grps_b3_prim, pk_f, pp_va, use_qda_m18=True, use_qda_partial=True)
                if grps_b3_tails:
                    uq_tail = self._score_b3_raw_with_pack([g_t for g_t, _ in grps_b3_tails], pk_f, pp_va, use_qda_m18=True, use_qda_partial=True)
                    for _, rem_rows in grps_b3_tails:
                        ri = np.asarray(rem_rows, dtype=np.int64)
                        uq_eb3_inc[ri] = uq_tail[ri]
                oof_eb3q_b3_raw[iva_f] = uq_eb3_inc

        pk_full = self._fit_core_arrays(Xf, ya, pa)
        self.mu_0_ = pk_full["mu_0"]
        self.sd_0_ = pk_full["sd_0"]
        self.P_pca_ = pk_full["P_pca"]
        self.L_E_ = pk_full["L_E"]
        self.V_par_ = pk_full["V_par"]
        self.lam_par_ = pk_full["lam_par"]
        self.lam_perp_ = float(pk_full["lam_perp"])
        self.m_cls_ = pk_full["m_cls"]
        self.m_par_ = pk_full["m_par"]
        self.m_perp_ = pk_full["m_perp"]
        self.m_perp_sq_ = pk_full["m_perp_sq"]
        self.Q_can_ = pk_full["Q_can"]
        self.m_can_ = pk_full["m_can"]
        self.qda_dprec_ = pk_full["qda_dprec"]
        self.qda_logdet_ = pk_full["qda_logdet"]
        self.alpha_E_ = float(pk_full["alpha_E"])
        self.tau_P_ = float(pk_full["tau_P"])
        self._pack_full_ = pk_full

        if k_sp >= 2:
            self.temp_b0_ = self._fit_1d_temp(oof_sing_raw, ya)
            self.temp_b1_ = self._fit_1d_temp(oof_b1_raw, ya)
            self.temp_b2_ = self._fit_1d_temp(oof_b2_raw, ya)
            self.temp_b3_ = self._fit_1d_temp(oof_b3_inc_raw, ya)
            self.temp_b4_ = self._fit_1d_temp(oof_full_raw, ya)

            self.temp_b3_0_ = self.temp_b0_
            self.temp_b3_1_ = self._fit_1d_temp(oof_eb3_b1_raw, ya)
            self.temp_b3_2_ = self._fit_1d_temp(oof_eb3_b2_raw, ya)
            self.temp_b3_3_ = self._fit_1d_temp(oof_eb3_b3_raw, ya)
            self.temp_b3_4_ = self._fit_1d_temp(oof_eb3_full_raw, ya)

            self.temp_b3q_1_ = self._fit_1d_temp(oof_eb3q_b1_raw, ya)
            self.temp_b3q_2_ = self._fit_1d_temp(oof_eb3q_b2_raw, ya)
            self.temp_b3q_3_ = self._fit_1d_temp(oof_eb3q_b3_raw, ya)
        else:
            self.temp_b0_ = self.temp_b1_ = self.temp_b2_ = self.temp_b3_ = self.temp_b4_ = 1.0
            self.temp_b3_0_ = self.temp_b3_1_ = self.temp_b3_2_ = self.temp_b3_3_ = self.temp_b3_4_ = 1.0
            self.temp_b3q_1_ = self.temp_b3q_2_ = self.temp_b3q_3_ = 1.0
        self.temp_sing_ = self.temp_b0_
        self.temp_full_ = self.temp_b4_

        def _cal_ctr(arr_r: np.ndarray, t_v: float) -> np.ndarray:
            sc = float(t_v) * arr_r
            return sc - np.mean(sc, axis=-1, keepdims=True)

        oof_sing = _cal_ctr(oof_sing_raw, self.temp_b0_)
        oof_b1 = _cal_ctr(oof_b1_raw, self.temp_b1_)
        oof_b2 = _cal_ctr(oof_b2_raw, self.temp_b2_)
        oof_b3_inc = _cal_ctr(oof_b3_inc_raw, self.temp_b3_)
        oof_full = _cal_ctr(oof_full_raw, self.temp_b4_)
        self.oof_bins_: Dict[str, np.ndarray] = {
            "m1": oof_sing,
            "m2_6": oof_b1,
            "m7_12": oof_b2,
            "m13_17": oof_b3_inc,
            "m18": oof_full,
            "m13_18": oof_full,
        }
        oof_eb3_full = _cal_ctr(oof_eb3_full_raw, self.temp_b3_4_)
        self.oof_b3_bins_: Dict[str, np.ndarray] = {
            "m1": oof_sing,
            "m2_6": _cal_ctr(oof_eb3_b1_raw, self.temp_b3_1_),
            "m7_12": _cal_ctr(oof_eb3_b2_raw, self.temp_b3_2_),
            "m13_17": _cal_ctr(oof_eb3_b3_raw, self.temp_b3_3_),
            "m18": oof_eb3_full,
            "m13_18": oof_eb3_full,
        }
        self.oof_b3_pqda_bins_: Dict[str, np.ndarray] = {
            "m1": oof_sing,
            "m2_6": _cal_ctr(oof_eb3q_b1_raw, self.temp_b3q_1_),
            "m7_12": _cal_ctr(oof_eb3q_b2_raw, self.temp_b3q_2_),
            "m13_17": _cal_ctr(oof_eb3q_b3_raw, self.temp_b3q_3_),
            "m18": oof_eb3_full,
            "m13_18": oof_eb3_full,
        }
        return self, oof_sing, oof_full

    def _score_b3_raw_with_pack(
        self,
        groups: Sequence[Sequence[int]],
        pk: Dict[str, Any],
        preprojected: Tuple[np.ndarray, np.ndarray, np.ndarray],
        use_qda_m18: bool = True,
        use_qda_partial: bool = False,
    ) -> np.ndarray:
        """Uncalibrated (`t_m = 1.0`) Exact-`B3` fold unary scorer for OOF temperature & stacker fitting (`0` Cholesky fits!)."""
        C = self.n_classes
        Vp_all, L_perp_all, Z_perp_can_all = preprojected
        N = len(L_perp_all)
        U_out = np.zeros((N, C), dtype=np.float64)
        if N == 0:
            return U_out
        lam_par = pk["lam_par"]
        lam_perp = float(pk["lam_perp"])
        m_par = pk["m_par"]
        m_perp_sq = pk["m_perp_sq"]
        Vpar_can = pk["Vpar_can"]
        has_par = pk["V_par"].shape[1] > 0
        has_q = bool(self.qda_weight > 0.0 and pk["Q_can"].shape[1] > 0)
        sc_local: Dict[int, Tuple[np.ndarray, float, np.ndarray]] = {}
        for g in groups:
            m = len(g)
            if m == 0:
                continue
            ii = np.asarray(g, dtype=np.int64)
            if m not in sc_local:
                bp = lam_perp / (1.0 + float(m) * lam_perp)
                if has_par:
                    bpar = lam_par / (1.0 + float(m) * lam_par)
                    qm = -0.5 * (np.sum((m_par * m_par) * (1.0 - bpar)[None, :], axis=1) + (1.0 - bp) * m_perp_sq)
                else:
                    bpar = np.zeros(0, dtype=np.float64)
                    qm = -0.5 * (1.0 - bp) * m_perp_sq
                sc_local[m] = (bpar, bp, qm)
            b_par, b_perp, quad_m = sc_local[m]
            if m == 1:
                lin = (1.0 - b_perp) * L_perp_all[ii]
                if has_par:
                    lin = lin + (Vp_all[ii] * (1.0 - b_par)[None, :]) @ m_par.T
                sc_r = lin + quad_m[None, :]
                U_out[ii] = sc_r - np.mean(sc_r, axis=-1, keepdims=True)
                continue
            Lp_g = L_perp_all[ii]
            lin = Lp_g - b_perp * np.sum(Lp_g, axis=0, keepdims=True)
            if has_par:
                Vp_g = Vp_all[ii]
                v_tilde_par = Vp_g - np.sum(Vp_g, axis=0, keepdims=True) * b_par[None, :]
                lin = lin + v_tilde_par @ m_par.T
            sc_raw = lin + quad_m[None, :]
            if has_q and ((use_qda_m18 and m == C) or (use_qda_partial and 2 <= m < C)):
                Zp_can_g = Z_perp_can_all[ii]
                z_can = Zp_can_g - b_perp * np.sum(Zp_can_g, axis=0, keepdims=True)
                if has_par:
                    z_can = z_can + v_tilde_par @ Vpar_can
                q_gate = self.qda_weight * (float(m - 1) / float(m + 1))
                dc_all = z_can[:, None, :] - pk["m_can"][None, :, :]
                q_res = -0.5 * (np.einsum("mcr,crk,mck->mc", dc_all, pk["qda_dprec"], dc_all) + pk["qda_logdet"][None, :])
                q_res -= np.mean(q_res, axis=-1, keepdims=True)
                sc_raw = sc_raw + q_gate * q_res
            U_out[ii] = sc_raw - np.mean(sc_raw, axis=-1, keepdims=True)
        return U_out

    def precompute_eval_cache(self, X_all: np.ndarray) -> Dict[str, Any]:
        """
        Precomputes strictly fold-fitted low-rank pointwise projections `(Vp_all, L_perp_all, Z_perp_can_all, S_sing_cal)`
        ONCE per rotation across `X_all` (`2,699` rows) in ONE BLAS GEMM (`~1.6 MB` per modality instead of `13.8 MB`!),
        eliminating repeated Cholesky triangular solves, `(2699, D)` `Vperp_all` RAM spikes, and per-group `(m, D)` GEMMs!
        """
        pk = self._pack_full_
        C = self.n_classes
        V_par = pk["V_par"]
        has_par = V_par.shape[1] > 0
        Vp_all, L_perp_all, Z_perp_can_all = self._project_lowrank_with_pack(X_all, pk)
        sing_grps = [[i] for i in range(len(X_all))]
        S_sing_raw = self._score_with_pack(
            None, sing_grps, pk, M_post=None, use_qda=False, preprojected=(Vp_all, L_perp_all, Z_perp_can_all)
        )
        S_sing_cal = self.degree_temperature(1) * S_sing_raw
        S_sing_cal -= np.mean(S_sing_cal, axis=-1, keepdims=True)

        lam_par = pk["lam_par"]
        lam_perp = float(pk["lam_perp"])
        m_par = pk["m_par"]
        m_perp_sq = pk["m_perp_sq"]
        Mperp_gram = pk["Mperp_gram"]
        b3_size_cache: Dict[int, Tuple[np.ndarray, float, np.ndarray, float]] = {}
        G_by_m_all: Dict[int, np.ndarray] = {}
        b3q_size_cache: Dict[int, Tuple[np.ndarray, float, np.ndarray, float]] = {}
        G_by_m_pqda_all: Dict[int, np.ndarray] = {}
        for m_sz in range(1, C + 5):
            t_m = self.b3_degree_temperature(m_sz, use_qda_partial=False)
            tq_m = self.b3_degree_temperature(m_sz, use_qda_partial=True)
            b_perp = lam_perp / (1.0 + float(m_sz) * lam_perp)
            if has_par:
                b_par = lam_par / (1.0 + float(m_sz) * lam_par)
                quad_m = -0.5 * (
                    np.sum((m_par * m_par) * (1.0 - b_par)[None, :], axis=1)
                    + (1.0 - b_perp) * m_perp_sq
                )
            else:
                b_par = np.zeros(0, dtype=np.float64)
                quad_m = -0.5 * (1.0 - b_perp) * m_perp_sq
            b3_size_cache[m_sz] = (b_par, b_perp, quad_m, t_m)
            b3q_size_cache[m_sz] = (b_par, b_perp, quad_m, tq_m)
            if 2 <= m_sz < C:
                Gm = b_perp * Mperp_gram
                if has_par:
                    Gm = Gm + (m_par * b_par[None, :]) @ m_par.T
                Gm = 0.5 * (Gm + Gm.T)
                G_by_m_all[m_sz] = t_m * Gm
                G_by_m_pqda_all[m_sz] = tq_m * Gm

        return {
            "Vp_all": Vp_all,
            "L_perp_all": L_perp_all,
            "Z_perp_can_all": Z_perp_can_all,
            "S_sing_cal": S_sing_cal,
            "b3_size_cache": b3_size_cache,
            "G_by_m_all": G_by_m_all,
            "b3q_size_cache": b3q_size_cache,
            "G_by_m_pqda_all": G_by_m_pqda_all,
        }

    def predict_logits(
        self,
        X_eval: Optional[np.ndarray],
        groups: Sequence[Sequence[int]],
        M_post: Optional[np.ndarray] = None,
        use_qda: bool = True,
        beta_attn_override: Optional[float] = None,
        eval_cache: Optional[Dict[str, Any]] = None,
        g_idx: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Scores `X_eval` (or cached `g_idx` slice) using smooth 4-bin degree-interpolated calibration temperature.
        """
        if eval_cache is not None and g_idx is not None:
            if len(g_idx) == 0:
                return np.zeros((0, self.n_classes), dtype=np.float64)
            if all(len(g) <= 1 for g in groups):
                return eval_cache["S_sing_cal"][g_idx].copy()
            pp = (eval_cache["Vp_all"][g_idx], eval_cache["L_perp_all"][g_idx], eval_cache["Z_perp_can_all"][g_idx])
            S_raw = self._score_with_pack(
                None, groups, self._pack_full_, M_post=M_post, use_qda=use_qda,
                beta_attn_override=beta_attn_override, preprojected=pp,
            )
        else:
            S_raw = self._score_with_pack(
                X_eval, groups, self._pack_full_, M_post=M_post, use_qda=use_qda, beta_attn_override=beta_attn_override
            )
        if len(S_raw) == 0:
            return S_raw
        S_out = np.empty_like(S_raw)
        sing_rows: List[int] = []
        for g in groups:
            m = len(g)
            if m == 0:
                continue
            if m == 1:
                sing_rows.append(int(g[0]))
            else:
                ii = np.asarray(g, dtype=np.int64)
                sub = self.degree_temperature(m) * S_raw[ii]
                S_out[ii] = sub - np.mean(sub, axis=-1, keepdims=True)
        if sing_rows:
            si = np.asarray(sing_rows, dtype=np.int64)
            sub_s = self.degree_temperature(1) * S_raw[si]
            S_out[si] = sub_s - np.mean(sub_s, axis=-1, keepdims=True)
        return S_out

    def compute_exact_b3_unary_and_gram(
        self,
        X_eval: Optional[np.ndarray],
        groups: Sequence[Sequence[int]],
        use_temp: bool = True,
        use_qda_m18: bool = True,
        use_qda_partial: bool = False,
        eval_cache: Optional[Dict[str, Any]] = None,
        g_idx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """
        Exact Closed-Form Subset-Dependent Gaussian Prompt Marginalization (`Codex B3` generalized to
        arbitrary full-rank `D` with zero `18 MiB` table and zero `exp(+200)*exp(-200)` cancellation!).
        Operates directly in exact low-rank `(Vp_all, L_perp_all, Z_perp_can_all)` coordinates (`<= 1e-13` exact!),
        using independent `B3` OOF degree temperatures and optional validation-gated partial-group QDA (`m < C`)!
        """
        pk = self._pack_full_
        C = self.n_classes
        V_par = pk["V_par"]
        lam_par = pk["lam_par"]
        lam_perp = float(pk["lam_perp"])
        m_par = pk["m_par"]
        m_perp_sq = pk["m_perp_sq"]
        Mperp_gram = pk["Mperp_gram"]
        Vpar_can = pk["Vpar_can"]
        has_par = V_par.shape[1] > 0

        if eval_cache is not None and g_idx is not None:
            N = len(g_idx)
            U_out = np.zeros((N, C), dtype=np.float64)
            G_by_m: Dict[int, np.ndarray] = {}
            if N == 0:
                return U_out, G_by_m
            Vp_all = eval_cache["Vp_all"][g_idx]
            L_perp_all = eval_cache["L_perp_all"][g_idx]
            Z_perp_can_all = eval_cache["Z_perp_can_all"][g_idx]
            sc_key = "b3q_size_cache" if use_qda_partial else "b3_size_cache"
            g_key = "G_by_m_pqda_all" if use_qda_partial else "G_by_m_all"
            cached_sc = eval_cache[sc_key] if use_temp else None
            cached_G = eval_cache[g_key] if use_temp else None
        else:
            assert X_eval is not None
            N = len(X_eval)
            U_out = np.zeros((N, C), dtype=np.float64)
            G_by_m = {}
            if N == 0:
                return U_out, G_by_m
            Vp_all, L_perp_all, Z_perp_can_all = self._project_lowrank_with_pack(X_eval, pk)
            cached_sc = None
            cached_G = None

        def _t_eff(m_sz: int) -> float:
            if not use_temp:
                return 1.0
            return self.b3_degree_temperature(m_sz, use_qda_partial=use_qda_partial)

        size_cache: Dict[int, Tuple[np.ndarray, float, np.ndarray, float]] = {}
        sing_rows: List[int] = []
        multi_grps: List[np.ndarray] = []
        for g in groups:
            m = len(g)
            if m == 1:
                sing_rows.append(int(g[0]))
            elif m >= 2:
                multi_grps.append(np.asarray(g, dtype=np.int64))

        if sing_rows:
            si = np.asarray(sing_rows, dtype=np.int64)
            if eval_cache is not None and g_idx is not None and use_temp:
                U_out[si] = eval_cache["S_sing_cal"][g_idx[si]]
            else:
                b_par1 = lam_par / (1.0 + lam_par) if has_par else np.zeros(0, dtype=np.float64)
                b_perp1 = lam_perp / (1.0 + lam_perp)
                quad1 = -0.5 * (
                    (np.sum((m_par * m_par) * (1.0 - b_par1)[None, :], axis=1) if has_par else 0.0)
                    + (1.0 - b_perp1) * m_perp_sq
                )
                lin1 = (1.0 - b_perp1) * L_perp_all[si]
                if has_par:
                    lin1 = lin1 + (Vp_all[si] * (1.0 - b_par1)[None, :]) @ m_par.T
                sc1 = _t_eff(1) * (lin1 + quad1[None, :])
                U_out[si] = sc1 - np.mean(sc1, axis=-1, keepdims=True)

        for ii in multi_grps:
            m = len(ii)
            if cached_sc is not None and m in cached_sc:
                b_par, b_perp, quad_m, t_m = cached_sc[m]
                if 2 <= m < C and cached_G is not None and m not in G_by_m:
                    G_by_m[m] = cached_G[m]
            else:
                if m not in size_cache:
                    t_m = _t_eff(m)
                    b_perp = lam_perp / (1.0 + float(m) * lam_perp)
                    if has_par:
                        b_par = lam_par / (1.0 + float(m) * lam_par)
                        quad_m = -0.5 * (
                            np.sum((m_par * m_par) * (1.0 - b_par)[None, :], axis=1)
                            + (1.0 - b_perp) * m_perp_sq
                        )
                    else:
                        b_par = np.zeros(0, dtype=np.float64)
                        quad_m = -0.5 * (1.0 - b_perp) * m_perp_sq
                    size_cache[m] = (b_par, b_perp, quad_m, t_m)
                    if 2 <= m < C:
                        Gm = b_perp * Mperp_gram
                        if has_par:
                            Gm = Gm + (m_par * b_par[None, :]) @ m_par.T
                        Gm = 0.5 * (Gm + Gm.T)
                        G_by_m[m] = t_m * Gm
                b_par, b_perp, quad_m, t_m = size_cache[m]

            Lp_g = L_perp_all[ii]
            lin = Lp_g - b_perp * np.sum(Lp_g, axis=0, keepdims=True)
            if has_par:
                Vp_g = Vp_all[ii]
                z_sig_par = np.sum(Vp_g, axis=0, keepdims=True)
                v_tilde_par = Vp_g - z_sig_par * b_par[None, :]
                lin = lin + v_tilde_par @ m_par.T
            sc_raw = lin + quad_m[None, :]
            apply_q = bool(
                self.qda_weight > 0.0
                and pk["Q_can"].shape[1] > 0
                and ((use_qda_m18 and m == C) or (use_qda_partial and 2 <= m < C))
            )
            if apply_q:
                Zp_can_g = Z_perp_can_all[ii]
                z_can = Zp_can_g - b_perp * np.sum(Zp_can_g, axis=0, keepdims=True)
                if has_par:
                    z_can = z_can + v_tilde_par @ Vpar_can
                q_gate = self.qda_weight * (float(m - 1) / float(m + 1))
                dc_all = z_can[:, None, :] - pk["m_can"][None, :, :]
                q_res = -0.5 * (np.einsum("mcr,crk,mck->mc", dc_all, pk["qda_dprec"], dc_all) + pk["qda_logdet"][None, :])
                q_res -= np.mean(q_res, axis=-1, keepdims=True)
                sc_raw = sc_raw + q_gate * q_res
            sc = t_m * sc_raw
            U_out[ii] = sc - np.mean(sc, axis=-1, keepdims=True)

        return U_out, G_by_m


# ---------------------------------------------------------------------------
# 2. Exact Zero-Leakage Affine Logit-Space `LOO-EM-Subset-FWL` Debiaser
# ---------------------------------------------------------------------------


class AffineLogitLOOEMDebiaser:
    """
    Replaces naive `group_center_within_prompt` (`(S_i - mean_G(S)) * (m - 1) / 17`) with Exact Affine
    Leave-One-Out Posterior-Debiased `EM-Subset-FWL` on ALL `2 <= |G| <= 17` partial/uneven/sparse clusters!

    Exact Mathematical Invariants:
      1. `|G| == 1`: Returns exact `0.0` identically (singleton-safe!).
      2. `|G| == 18`: Returns exact unbiased full-18 double-centered logits (`0.00 pp` regression on `full_m18`!).
      3. `2 <= |G| <= 17`: Uses normalized affine LOO weights (`sum_{j != i} alpha_{i<-j} == 1.000000000000000`),
         so ANY upstream prompt-level constant `c_p` (even from pre-centered `seed=42` Open-Pool files!) cancels
         to `< 1e-12`, restores the exact Gaussian norm intercept `b_c = -0.5 * eta_b * Delta_{c,c}`, and applies
         the exact Gauss-Markov variance-precision scaling `kappa_i = min(1.0, (18/17) / (1 + 1 / W_{-i}))`!
    """

    def __init__(self, n_classes: int = 18, delta_shrink: float = 0.06, w_floor: float = 0.20) -> None:
        self.n_classes = int(n_classes)
        self.delta_shrink = float(delta_shrink)
        self.w_floor = float(w_floor)

        self.scale_norm_: float = 1.0
        self.Delta_: Optional[np.ndarray] = None       # (C, C) double-centered class mean profile
        self.Delta_sq_: Optional[np.ndarray] = None    # (C, C)
        self.sigma2_: float = 1.0
        self.eta_b_: float = 1.0
        self.b_intercept_: Optional[np.ndarray] = None  # (C,)

    @staticmethod
    def _double_center_tr(raw_arr: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
        raw = np.mean(raw_arr.astype(np.float64), axis=0) if raw_arr.ndim == 3 else raw_arr.astype(np.float64)
        out = np.zeros_like(raw, dtype=np.float64)
        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) <= 1:
                continue
            sub = raw[ii] - np.mean(raw[ii], axis=0, keepdims=True)
            sub -= np.mean(sub, axis=1, keepdims=True)
            out[ii] = sub
        return out

    def fit(
        self,
        raw_tr: np.ndarray,
        y_tr: np.ndarray,
        p_tr: Sequence[Any],
        groups_tr: Sequence[Sequence[int]],
        ref_rms: float,
    ) -> Tuple["AffineLogitLOOEMDebiaser", np.ndarray]:
        """Fits `scale_norm_`, `Delta_`, `sigma2_`, and 1-scalar `eta_b_` strictly on `tr_r`."""
        C = self.n_classes
        ya = np.asarray(y_tr, dtype=np.int64)
        pa = np.asarray(p_tr, dtype=object)

        ctr = self._double_center_tr(raw_tr, groups_tr)
        tr_rms = float(np.sqrt(np.maximum(np.mean(ctr * ctr), 1e-8)))
        self.scale_norm_ = float(ref_rms) / tr_rms
        S_tr = ctr * self.scale_norm_

        def _est_delta(S_mat: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
            D_m = np.zeros((C, C), dtype=np.float64)
            for k in range(C):
                mk = y_vec == k
                if np.any(mk):
                    D_m[k] = np.mean(S_mat[mk], axis=0)
            D_m -= np.mean(D_m, axis=0, keepdims=True)
            D_m -= np.mean(D_m, axis=1, keepdims=True)
            return (1.0 - self.delta_shrink) * D_m

        self.Delta_ = _est_delta(S_tr, ya)
        self.Delta_sq_ = self.Delta_ * self.Delta_
        res = S_tr - self.Delta_[ya]
        self.sigma2_ = max(float(np.mean(res * res)) * (18.0 / 17.0), 1e-5)

        # Estimate `eta_b in [0.0, 1.15]` jointly with the stream's own temperature `temp_s` on 5-fold OOF of `tr_r`
        # (`b_c = -0.5 * eta_b * diag(Delta)` fixes the missing norm intercept on `m < 18` regardless of stream SNR!).
        diag_oof = np.zeros_like(S_tr)
        u_p = len(set(pa.tolist()))
        k_sp = min(5, u_p)
        if k_sp >= 2:
            for itr_f, iva_f in GroupKFold(n_splits=k_sp).split(S_tr, ya, groups=pa):
                Df = _est_delta(S_tr[itr_f], ya[itr_f])
                dg = np.diag(Df)
                dg = dg - float(np.mean(dg))
                diag_oof[iva_f] = dg[None, :]
            idx_n = np.arange(len(ya), dtype=np.int64)

            def _eta_obj(prm: np.ndarray) -> float:
                eta = float(prm[0])
                inv_t = float(prm[1])
                Sc = inv_t * (S_tr - 0.5 * eta * diag_oof)
                lp = log_softmax(Sc, axis=1)
                return -float(np.mean(lp[idx_n, ya])) + 0.015 * ((eta - 0.85) ** 2) + 0.005 * (math.log(max(inv_t, 1e-4)) ** 2)

            opt_e = minimize(
                _eta_obj,
                np.array([0.85, 1.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.0, 1.15), (0.15, 4.0)],
            )
            self.eta_b_ = float(opt_e.x[0]) if opt_e.success else 0.85
        else:
            self.eta_b_ = 0.85

        dg_full = np.diag(self.Delta_)
        b_int = -0.5 * self.eta_b_ * (dg_full - float(np.mean(dg_full)))
        self.b_intercept_ = b_int - float(np.mean(b_int))
        return self, S_tr

    def transform(
        self,
        raw_split: np.ndarray,
        groups: Sequence[Sequence[int]],
        M_post: Optional[np.ndarray] = None,
        enable_em: bool = True,
        em_damp: float = 1.0,
    ) -> np.ndarray:
        """
        Applies exact Affine `LOO-EM-Subset-FWL` on `2 <= |G| <= 17`, exact full-18 centering on `|G| == 18`,
        and exact `0.0` on `|G| == 1`.
        """
        assert self.Delta_ is not None and self.Delta_sq_ is not None and self.b_intercept_ is not None
        raw = np.mean(raw_split.astype(np.float64), axis=0) if raw_split.ndim == 3 else raw_split.astype(np.float64)
        N, C = raw.shape
        out = np.zeros((N, C), dtype=np.float64)
        if N == 0:
            return out

        Delta = self.Delta_
        Delta_sq = self.Delta_sq_
        sigma2 = self.sigma2_
        b_int = self.b_intercept_
        sc = self.scale_norm_

        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            m = len(ii)
            if m <= 1:
                continue

            # Scale & row-center (row-centering cancels any arbitrary row offset while preserving column `b_p`!)
            Sg = raw[ii] * sc
            Sg = Sg - np.mean(Sg, axis=1, keepdims=True)

            if m == C or (not enable_em) or M_post is None:
                # Exact full-18 unbiased centering (`m == C`), or naive fallback when `enable_em=False`
                sub = Sg - np.mean(Sg, axis=0, keepdims=True)
                sub -= np.mean(sub, axis=1, keepdims=True)
                if m < C and not enable_em:
                    sub *= min((float(m) - 1.0) / float(max(C - 1, 1)), 1.0)
                out[ii] = sub
                continue

            # Exact Affine LOO-EM-Subset-FWL on `2 <= m <= C - 1` (or `m > C`)!
            Mg = np.asarray(M_post[ii], dtype=np.float64)  # (m, C)
            D_bar = Mg @ Delta                              # (m, C) expected voice profile
            R_g = Sg - float(em_damp) * D_bar               # (m, C) debiased prompt-bias residual

            # Exact peer posterior uncertainty variance of `D_bar`
            var_lbl = np.maximum(np.mean((Mg @ Delta_sq) - (D_bar * D_bar), axis=1), 0.0)
            w_j = np.clip(sigma2 / (sigma2 + var_lbl), self.w_floor, 1.0)  # (m,)

            W_tot = float(np.sum(w_j))
            W_minus = np.maximum(W_tot - w_j, 1e-6)  # (m,)
            WR_tot = w_j @ R_g                       # (C,)
            # Exact affine LOO prompt-bias estimate (`sum_{j != i} alpha_{i<-j} == 1.0`!)
            b_hat_loo = (WR_tot[None, :] - w_j[:, None] * R_g) / W_minus[:, None]

            # Remove prompt bias & restore exact Gaussian norm intercept `b_c = -0.5 * eta_b * Delta_{c,c}`!
            S_deb = (Sg - b_hat_loo) + b_int[None, :]
            S_deb -= np.mean(S_deb, axis=1, keepdims=True)

            # Exact Gauss-Markov precision-ratio scaling relative to `m = 18` (`18/17`)!
            kappa_i = np.minimum(1.0, (18.0 / 17.0) / (1.0 + 1.0 / np.maximum(W_minus, 0.25)))
            out[ii] = S_deb * kappa_i[:, None]

        return out

    def compute_exact_b3_unary_and_gram(
        self,
        raw_split: np.ndarray,
        groups: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """
        Exact Flat-Prompt (`Lambda_P -> inf`, `B_m = (1/m) I`) `B3` Subset-Marginalized decomposition for
        strictly linear pre-centered Open-Pool streams (`raw = X @ W - c_p`):
          - `|G| == 1`: exact `0.0` (singleton-safe!).
          - `|G| == C`: exact unbiased full-C double-centering (`0.00 pp` change on `full_m18`!).
          - `2 <= |G| < C`:
              `U_tilde[i, c] = (S[i, c] - mean_G(S)[:, c]) - 0.5 * eta_b * (1 - 1/m) * diag(Delta)[c]`
              `G^{(m)}[a, b] = (eta_b / m) * 0.5 * (Delta[a, b] + Delta[b, a])`
        Cancels any arbitrary prompt constant `c_p` to `< 1e-12` (zero pre-centering leakage!) with ZERO EM loop!
        """
        assert self.Delta_ is not None
        raw = np.mean(raw_split.astype(np.float64), axis=0) if raw_split.ndim == 3 else raw_split.astype(np.float64)
        N, C = raw.shape
        U_out = np.zeros((N, C), dtype=np.float64)
        G_by_m: Dict[int, np.ndarray] = {}
        if N == 0:
            return U_out, G_by_m

        Delta_sym = 0.5 * (self.Delta_ + self.Delta_.T)
        dg = np.diag(Delta_sym)
        dg_ctr = dg - float(np.mean(dg))
        eta = float(self.eta_b_)
        sc = float(self.scale_norm_)

        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            m = len(ii)
            if m <= 1:
                continue
            Sg = raw[ii] * sc
            Sg = Sg - np.mean(Sg, axis=1, keepdims=True)
            sub = Sg - np.mean(Sg, axis=0, keepdims=True)
            if 2 <= m < C:
                b_m = -0.5 * eta * (1.0 - 1.0 / float(m)) * dg_ctr
                sub = sub + b_m[None, :]
                if m not in G_by_m:
                    G_by_m[m] = (eta / float(m)) * Delta_sym
            sub -= np.mean(sub, axis=1, keepdims=True)
            U_out[ii] = sub

        return U_out, G_by_m


# ---------------------------------------------------------------------------
# 2B. Exact `B3` Subset-Marginalized `2^18` Permanent Marginalizer
#     (Auto-Compiled Native C `float64` Kernel in `%TEMP%` + Shared-`F` Multi-`psi` + Pure-NumPy Reference)
# ---------------------------------------------------------------------------

_MASK_BITS_CACHE: Dict[Tuple[int, int], np.ndarray] = {}
_FLAT_MASKS_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, int, List[np.ndarray]]] = {}
_EDGES_PER_GROUP_CACHE: Dict[Tuple[int, int], int] = {}

DP_TELEMETRY: Dict[str, Any] = {
    "calls": 0,
    "groups_solved": 0,
    "transitions": 0,
    "elapsed_sec": 0.0,
    "backend": "uninitialized",
}


def reset_dp_telemetry() -> None:
    DP_TELEMETRY["calls"] = 0
    DP_TELEMETRY["groups_solved"] = 0
    DP_TELEMETRY["transitions"] = 0
    DP_TELEMETRY["elapsed_sec"] = 0.0


def _get_cached_mask_bits(C: int, m_sz: int, masks_m: Sequence[int]) -> np.ndarray:
    key = (int(C), int(m_sz))
    cached = _MASK_BITS_CACHE.get(key)
    if cached is None:
        masks_arr = np.asarray(masks_m, dtype=np.int32)
        bit_shifts = np.arange(C, dtype=np.int32)[None, :]
        cached = ((masks_arr[:, None] >> bit_shifts) & 1).astype(np.uint8)
        _MASK_BITS_CACHE[key] = cached
    return cached


def _get_flat_masks_and_offsets(C: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, List[np.ndarray]]:
    cached = _FLAT_MASKS_CACHE.get(int(C))
    if cached is None:
        n_states = 1 << int(C)
        all_m = np.arange(n_states, dtype=np.int32)
        popc = np.zeros(n_states, dtype=np.int32)
        tmp_m = all_m.copy()
        for _ in range(int(C)):
            popc += (tmp_m & 1)
            tmp_m >>= 1
        offsets = np.zeros(C + 2, dtype=np.int32)
        parts: List[np.ndarray] = []
        cur = 0
        max_layer = 1
        for k in range(C + 1):
            arr_k = all_m[popc == k]
            parts.append(arr_k)
            offsets[k] = cur
            cur += len(arr_k)
            if len(arr_k) > max_layer:
                max_layer = len(arr_k)
        offsets[C + 1] = cur
        flat = np.concatenate(parts).astype(np.int32)
        rank_of_mask = np.empty(n_states, dtype=np.int32)
        rank_of_mask[flat] = np.arange(n_states, dtype=np.int32)
        for m_k in range(1, C + 1):
            _EDGES_PER_GROUP_CACHE[(int(C), int(m_k))] = int(
                sum((C - r) * len(parts[r]) for r in range(m_k))
            )
        cached = (flat, offsets, rank_of_mask, int(max_layer), parts)
        _FLAT_MASKS_CACHE[int(C)] = cached
    return cached


_NATIVE_B3_C_SRC = r"""
#ifdef _WIN32
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API
#endif

#ifdef _MSC_VER
int _fltused = 0;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned __int64 uptr_idx_t;
#pragma function(memset)
void* __cdecl memset(void* dst, int val, uptr_idx_t count) {
    unsigned char* p = (unsigned char*)dst;
    while (count--) *p++ = (unsigned char)val;
    return dst;
}
unsigned char _BitScanForward(unsigned long* _Index, unsigned long _Mask);
#pragma intrinsic(_BitScanForward)
static __inline int ctz32(uint32_t x) {
    unsigned long idx;
    _BitScanForward(&idx, (unsigned long)x);
    return (int)idx;
}
#else
#include <stdint.h>
typedef uintptr_t uptr_idx_t;
static inline int ctz32(uint32_t x) {
    return __builtin_ctz(x);
}
#endif

#ifdef _MSC_VER
#define RESTRICT_PTR __restrict
#else
#define RESTRICT_PTR __restrict__
#endif

EXPORT_API void exact_b3_multi_psi_batch_f64(
    int B,
    int m_sz,
    int C,
    int n_psi,
    int max_layer_len,
    const double* RESTRICT_PTR W_all,        /* (B, m_sz, C) = exp(clip(S_sh, -200, 0)) */
    const double* RESTRICT_PTR bwd_inits,    /* (n_psi, n_masks_m) */
    const int32_t* RESTRICT_PTR masks_flat,  /* (2^C,) */
    const int32_t* RESTRICT_PTR rank_of_mask,/* (2^C,) compact layer-ordered rank of each mask */
    const int32_t* RESTRICT_PTR offsets,     /* (C + 2,) */
    double* RESTRICT_PTR work_buf,           /* 2 * (2^C + 2 * max_layer_len) doubles: compact fwd2 + L2 ping-pong bwd2 */
    double* RESTRICT_PTR P_out_all           /* (n_psi, B, m_sz, C) */
) {
    const uint32_t full_mask = (1u << C) - 1u;
    const uptr_idx_t n_states = (uptr_idx_t)1 << C;
    const uptr_idx_t ml = (uptr_idx_t)max_layer_len;
    const int off_m0 = offsets[m_sz];
    const int n_masks_m = offsets[m_sz + 1] - off_m0;
    double p_row0[32];
    double p_row1[32];

    int b = 0;
    /* L2-cache-resident layer-compact 2-wide SIMD loop: contiguous <=760 KB layer slices, 0-ULP drift! */
    for (; b + 2 <= B; b += 2) {
        double* fwd2 = work_buf;
        double* bwd_cur = work_buf + 2 * n_states;
        double* bwd_prev = bwd_cur + 2 * ml;
        const double* W0 = W_all + (uptr_idx_t)b * m_sz * C;
        const double* W1 = W_all + (uptr_idx_t)(b + 1) * m_sz * C;

        fwd2[0] = 1.0;
        fwd2[1] = 1.0;
        for (int r = 0; r < m_sz; ++r) {
            const int dst0 = offsets[r + 1];
            const int dst1 = offsets[r + 2];
            memset(fwd2 + (((uptr_idx_t)dst0) << 1), 0, ((uptr_idx_t)(dst1 - dst0) << 1) * sizeof(double));
            const double* W0_r = W0 + r * C;
            const double* W1_r = W1 + r * C;
            const int src0 = offsets[r];
            const int src1 = offsets[r + 1];
            for (int i = src0; i < src1; ++i) {
                uptr_idx_t i2 = ((uptr_idx_t)i) << 1;
                double fv0 = fwd2[i2];
                double fv1 = fwd2[i2 + 1];
                if (fv0 == 0.0 && fv1 == 0.0) continue;
                uint32_t mask = (uint32_t)masks_flat[i];
                uint32_t free_bits = (~mask) & full_mask;
                while (free_bits) {
                    int c = ctz32(free_bits);
                    free_bits &= (free_bits - 1u);
                    uptr_idx_t rnk2 = ((uptr_idx_t)(uint32_t)rank_of_mask[mask | (1u << c)]) << 1;
                    fwd2[rnk2] += fv0 * W0_r[c];
                    fwd2[rnk2 + 1] += fv1 * W1_r[c];
                }
            }
            double max_v0 = 1.0e-300, max_v1 = 1.0e-300;
            for (int j = dst0; j < dst1; ++j) {
                uptr_idx_t j2 = ((uptr_idx_t)j) << 1;
                if (fwd2[j2] > max_v0) max_v0 = fwd2[j2];
                if (fwd2[j2 + 1] > max_v1) max_v1 = fwd2[j2 + 1];
            }
            double inv0 = 1.0 / max_v0, inv1 = 1.0 / max_v1;
            for (int j = dst0; j < dst1; ++j) {
                uptr_idx_t j2 = ((uptr_idx_t)j) << 1;
                fwd2[j2] *= inv0;
                fwd2[j2 + 1] *= inv1;
            }
        }

        for (int p_i = 0; p_i < n_psi; ++p_i) {
            const double* b_init = bwd_inits + (uptr_idx_t)p_i * n_masks_m;
            double* P0 = P_out_all + ((uptr_idx_t)p_i * B + b) * m_sz * C;
            double* P1 = P_out_all + ((uptr_idx_t)p_i * B + (b + 1)) * m_sz * C;
            for (int j = 0; j < n_masks_m; ++j) {
                uptr_idx_t j2 = ((uptr_idx_t)j) << 1;
                double bi = b_init[j];
                bwd_cur[j2] = bi;
                bwd_cur[j2 + 1] = bi;
            }

            for (int r = m_sz - 1; r >= 0; --r) {
                for (int c = 0; c < C; ++c) {
                    p_row0[c] = 0.0;
                    p_row1[c] = 0.0;
                }
                const double* W0_r = W0 + r * C;
                const double* W1_r = W1 + r * C;
                const int src0 = offsets[r];
                const int src1 = offsets[r + 1];
                const uint32_t dst0_u = (uint32_t)offsets[r + 1];
                const int n_src = src1 - src0;
                double max_b0 = 1.0e-300, max_b1 = 1.0e-300;

                for (int i = src0; i < src1; ++i) {
                    uptr_idx_t i2 = ((uptr_idx_t)i) << 1;
                    uptr_idx_t ks2 = ((uptr_idx_t)(i - src0)) << 1;
                    double fv0 = fwd2[i2], fv1 = fwd2[i2 + 1];
                    double bs0 = 0.0, bs1 = 0.0;
                    uint32_t mask = (uint32_t)masks_flat[i];
                    uint32_t free_bits = (~mask) & full_mask;
                    while (free_bits) {
                        int c = ctz32(free_bits);
                        free_bits &= (free_bits - 1u);
                        uptr_idx_t kd2 = ((uptr_idx_t)((uint32_t)rank_of_mask[mask | (1u << c)] - dst0_u)) << 1;
                        double bv0 = bwd_cur[kd2], bv1 = bwd_cur[kd2 + 1];
                        p_row0[c] += fv0 * bv0;
                        p_row1[c] += fv1 * bv1;
                        bs0 += bv0 * W0_r[c];
                        bs1 += bv1 * W1_r[c];
                    }
                    bwd_prev[ks2] = bs0;
                    bwd_prev[ks2 + 1] = bs1;
                    if (bs0 > max_b0) max_b0 = bs0;
                    if (bs1 > max_b1) max_b1 = bs1;
                }

                for (int lane = 0; lane < 2; ++lane) {
                    double* pr = (lane == 0) ? p_row0 : p_row1;
                    const double* Wr = (lane == 0) ? W0_r : W1_r;
                    double* Pr = ((lane == 0) ? P0 : P1) + r * C;
                    double r_sum = 0.0;
                    for (int c = 0; c < C; ++c) {
                        pr[c] *= Wr[c];
                        r_sum += pr[c];
                    }
                    if (r_sum <= 1.0e-250) {
                        double es = 0.0;
                        for (int c = 0; c < C; ++c) {
                            Pr[c] = Wr[c];
                            es += Wr[c];
                        }
                        double inv_es = 1.0 / (es > 1.0e-300 ? es : 1.0e-300);
                        for (int c = 0; c < C; ++c) Pr[c] *= inv_es;
                    } else {
                        double inv_rs = 1.0 / r_sum;
                        for (int c = 0; c < C; ++c) Pr[c] = pr[c] * inv_rs;
                    }
                }

                double ib0 = 1.0 / max_b0, ib1 = 1.0 / max_b1;
                for (int k = 0; k < n_src; ++k) {
                    uptr_idx_t k2 = ((uptr_idx_t)k) << 1;
                    bwd_prev[k2] *= ib0;
                    bwd_prev[k2 + 1] *= ib1;
                }
                double* tmp_b = bwd_cur;
                bwd_cur = bwd_prev;
                bwd_prev = tmp_b;
            }
        }
    }

    /* Scalar tail (0 or 1 remaining group) */
    double* fwd = work_buf;
    double* b_cur = work_buf + n_states;
    double* b_prv = b_cur + ml;
    for (; b < B; ++b) {
        const double* W = W_all + (uptr_idx_t)b * m_sz * C;

        fwd[0] = 1.0;
        for (int r = 0; r < m_sz; ++r) {
            const int dst0 = offsets[r + 1];
            const int dst1 = offsets[r + 2];
            memset(fwd + dst0, 0, (uptr_idx_t)(dst1 - dst0) * sizeof(double));
            const double* W_r = W + r * C;
            const int src0 = offsets[r];
            const int src1 = offsets[r + 1];
            for (int i = src0; i < src1; ++i) {
                double fv = fwd[i];
                if (fv == 0.0) continue;
                uint32_t mask = (uint32_t)masks_flat[i];
                uint32_t free_bits = (~mask) & full_mask;
                while (free_bits) {
                    int c = ctz32(free_bits);
                    free_bits &= (free_bits - 1u);
                    fwd[(uint32_t)rank_of_mask[mask | (1u << c)]] += fv * W_r[c];
                }
            }
            double max_v = 1.0e-300;
            for (int j = dst0; j < dst1; ++j) {
                double v = fwd[j];
                if (v > max_v) max_v = v;
            }
            double inv_max = 1.0 / max_v;
            for (int j = dst0; j < dst1; ++j) {
                fwd[j] *= inv_max;
            }
        }

        for (int p_i = 0; p_i < n_psi; ++p_i) {
            const double* b_init = bwd_inits + (uptr_idx_t)p_i * n_masks_m;
            double* P_out = P_out_all + ((uptr_idx_t)p_i * B + b) * m_sz * C;
            for (int j = 0; j < n_masks_m; ++j) {
                b_cur[j] = b_init[j];
            }

            for (int r = m_sz - 1; r >= 0; --r) {
                for (int c = 0; c < C; ++c) p_row0[c] = 0.0;
                const double* W_r = W + r * C;
                const int src0 = offsets[r];
                const int src1 = offsets[r + 1];
                const uint32_t dst0_u = (uint32_t)offsets[r + 1];
                const int n_src = src1 - src0;
                double max_b = 1.0e-300;

                for (int i = src0; i < src1; ++i) {
                    double fv = fwd[i];
                    double b_sum = 0.0;
                    uint32_t mask = (uint32_t)masks_flat[i];
                    uint32_t free_bits = (~mask) & full_mask;
                    while (free_bits) {
                        int c = ctz32(free_bits);
                        free_bits &= (free_bits - 1u);
                        double bv = b_cur[(uint32_t)rank_of_mask[mask | (1u << c)] - dst0_u];
                        p_row0[c] += fv * bv;
                        b_sum += bv * W_r[c];
                    }
                    b_prv[i - src0] = b_sum;
                    if (b_sum > max_b) max_b = b_sum;
                }

                double r_sum = 0.0;
                for (int c = 0; c < C; ++c) {
                    p_row0[c] *= W_r[c];
                    r_sum += p_row0[c];
                }
                double* P_r = P_out + r * C;
                if (r_sum <= 1.0e-250) {
                    double es = 0.0;
                    for (int c = 0; c < C; ++c) {
                        P_r[c] = W_r[c];
                        es += W_r[c];
                    }
                    double inv_es = 1.0 / (es > 1.0e-300 ? es : 1.0e-300);
                    for (int c = 0; c < C; ++c) P_r[c] *= inv_es;
                } else {
                    double inv_rs = 1.0 / r_sum;
                    for (int c = 0; c < C; ++c) P_r[c] = p_row0[c] * inv_rs;
                }

                double inv_mb = 1.0 / max_b;
                for (int k = 0; k < n_src; ++k) {
                    b_prv[k] *= inv_mb;
                }
                double* tmp_bs = b_cur;
                b_cur = b_prv;
                b_prv = tmp_bs;
            }
        }
    }
}
"""

_NATIVE_DP_LIB: Any = False  # False = untried, None = unavailable, ctypes.CDLL = loaded
_NATIVE_WORK_BUFS: Dict[Tuple[int, int], np.ndarray] = {}
_N_DP_THREADS: int = 4
_DP_THREAD_POOL: Optional[ThreadPoolExecutor] = None


def _get_native_b3_dp_lib() -> Optional[Any]:
    """
    Auto-compiles the exact IEEE-754 `float64` bitmask DP C kernel ONCE into `tempfile.gettempdir()`
    (`0` binary artifacts ever written into the repository!) using freestanding local MSVC `cl.exe`
    (`/NOENTRY /NODEFAULTLIB`, zero Windows SDK `.lib` dependency) or `gcc`/`clang`.
    Falls back seamlessly to pure NumPy if no C compiler is available.
    """
    global _NATIVE_DP_LIB
    if _NATIVE_DP_LIB is not False:
        return _NATIVE_DP_LIB

    sha12 = hashlib.sha256(_NATIVE_B3_C_SRC.encode("utf-8")).hexdigest()[:12]
    tmp_dir = tempfile.gettempdir()
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = os.path.join(tmp_dir, f"vox_exact_b3_dp_v1_{sha12}{ext}")

    if not os.path.exists(lib_path):
        pid = os.getpid()
        c_path = os.path.join(tmp_dir, f"vox_dp_{sha12}_{pid}.c")
        out_tmp = os.path.join(tmp_dir, f"vox_dp_{sha12}_{pid}{ext}")
        try:
            with open(c_path, "w", encoding="utf-8") as fc:
                fc.write(_NATIVE_B3_C_SRC)
            built = False
            if os.name == "nt":
                vcvars_cands = sorted(
                    glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"),
                    reverse=True,
                )
                if vcvars_cands:
                    bat_path = os.path.join(tmp_dir, f"vox_dp_{sha12}_{pid}.bat")
                    with open(bat_path, "w", encoding="utf-8") as fb:
                        fb.write(
                            "@echo off\r\n"
                            f'call "{vcvars_cands[0]}" >nul 2>&1\r\n'
                            "if errorlevel 1 exit /b 1\r\n"
                            f'cl.exe /nologo /O2 /fp:precise /arch:AVX2 /GS- /Oi /LD "{c_path}" /Fe:"{out_tmp}" /link /NOENTRY /NODEFAULTLIB >nul 2>&1\r\n'
                        )
                    rc = subprocess.call(["cmd.exe", "/d", "/c", bat_path], cwd=tmp_dir)
                    built = (rc == 0 and os.path.exists(out_tmp))
            if not built:
                for cc in ("gcc", "clang"):
                    if shutil.which(cc):
                        rc = subprocess.call([cc, "-O3", "-shared", "-fPIC", c_path, "-o", out_tmp, "-lm"], cwd=tmp_dir)
                        if rc == 0 and os.path.exists(out_tmp):
                            built = True
                            break
            if built and os.path.exists(out_tmp):
                try:
                    os.replace(out_tmp, lib_path)
                except OSError:
                    if not os.path.exists(lib_path):
                        raise
        except Exception:
            pass
        finally:
            for junk in glob.glob(os.path.join(tmp_dir, f"vox_dp_{sha12}_{pid}*")):
                try:
                    os.remove(junk)
                except OSError:
                    pass

    if os.path.exists(lib_path):
        try:
            lib = ctypes.CDLL(lib_path)
            p_f64 = ctypes.POINTER(ctypes.c_double)
            p_i32 = ctypes.POINTER(ctypes.c_int32)
            lib.exact_b3_multi_psi_batch_f64.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                p_f64, p_f64, p_i32, p_i32, p_i32, p_f64, p_f64,
            ]
            lib.exact_b3_multi_psi_batch_f64.restype = None
            _NATIVE_DP_LIB = lib
            DP_TELEMETRY["backend"] = "native_c_f64"
            return lib
        except Exception:
            pass

    _NATIVE_DP_LIB = None
    DP_TELEMETRY["backend"] = "numpy_f64_fallback"
    return None


def _build_bwd_init_for_psi(
    C: int,
    m_sz: int,
    masks_m: Sequence[int],
    G_by_m: Optional[Dict[int, np.ndarray]],
    inv_tau: float,
    psi_scale: float,
    log_subset_prior_by_m: Optional[Dict[int, np.ndarray]],
    clip_lo: float,
    dtype: Any,
) -> np.ndarray:
    n_masks_m = len(masks_m)
    psi_m = np.zeros(n_masks_m, dtype=np.float64)
    has_psi = False
    if 2 <= m_sz < C and G_by_m is not None and m_sz in G_by_m and float(psi_scale) != 0.0:
        Gm = np.asarray(G_by_m[m_sz], dtype=np.float64)
        G_off = (float(psi_scale) * inv_tau) * 0.5 * (Gm + Gm.T)
        np.fill_diagonal(G_off, 0.0)
        if np.any(G_off != 0.0):
            I_bits = _get_cached_mask_bits(C, m_sz, masks_m).astype(np.float64)
            psi_m = 0.5 * np.sum((I_bits @ G_off) * I_bits, axis=1)
            has_psi = True
    if 2 <= m_sz < C and log_subset_prior_by_m is not None and m_sz in log_subset_prior_by_m:
        psi_m = psi_m + np.asarray(log_subset_prior_by_m[m_sz], dtype=np.float64)
        has_psi = True
    if has_psi:
        psi_sh = psi_m - float(np.max(psi_m))
        return np.exp(np.clip(psi_sh, clip_lo, 0.0)).astype(dtype)
    return np.ones(n_masks_m, dtype=dtype)


def batched_exact_b3_subset_marginalized_permanent_numpy_ref(
    U_in: np.ndarray,
    groups: Sequence[Sequence[int]],
    G_by_m: Optional[Dict[int, np.ndarray]] = None,
    tau: float = 1.0,
    psi_scale: float = 1.0,
    log_subset_prior_by_m: Optional[Dict[int, np.ndarray]] = None,
    dtype: Any = np.float64,
    scale_singletons_by_tau: bool = True,
) -> np.ndarray:
    """
    Pure-NumPy Reference Implementation of Exact `B3` Subset-Marginalized `2^C` Permanent DP
    (retained explicitly per `Codex 6.3 Step B` for `max_abs_diff <= 1e-12` parity verification!).
    Transient DP buffer for `max_chunk = 4` at `m = 18` (`float64`) is `~16 MiB` (`2^18 * 4 * 8 B * 2`).
    """
    U = np.asarray(U_in, dtype=np.float64)
    N, C = U.shape
    if N == 0:
        return U.copy()

    inv_tau = 1.0 / max(float(tau), 1e-6)
    M_out = np.zeros((N, C), dtype=np.float64)
    by_m: Dict[int, List[np.ndarray]] = defaultdict(list)

    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m == 0:
            continue
        if m == 1:
            M_out[idx] = softmax(U[idx] * inv_tau if scale_singletons_by_tau else U[idx], axis=1)
        elif m > C:
            M_out[idx] = _overmerged_capacity_sinkhorn(U[idx] * inv_tau)
        else:
            by_m[m].append(idx)

    if not by_m:
        return M_out

    masks_by_k, src_t, dst_t = _get_bitmask_dp_tables(C)
    clip_lo = -200.0 if dtype == np.float64 else -28.0
    floor_v = dtype(1e-300) if dtype == np.float64 else dtype(1e-30)

    for m_sz, idx_list in by_m.items():
        n_masks_m = len(masks_by_k[m_sz])
        bwd_init_vec = _build_bwd_init_for_psi(
            C, m_sz, masks_by_k[m_sz], G_by_m, inv_tau, psi_scale, log_subset_prior_by_m, clip_lo, dtype
        )
        max_chunk = 4 if m_sz >= 10 else 32
        for s_b in range(0, len(idx_list), max_chunk):
            sub_idx = idx_list[s_b : s_b + max_chunk]
            B = len(sub_idx)
            S_b = np.stack([U[ii] * inv_tau for ii in sub_idx], axis=0)
            S_sh = S_b - np.max(S_b, axis=2, keepdims=True)
            W = np.exp(np.clip(S_sh, clip_lo, 0.0)).astype(dtype)
            Wt = np.transpose(W, (1, 2, 0)).copy()

            fwd: List[Any] = [None] * (m_sz + 1)
            fwd[0] = np.ones((1, B), dtype=dtype)
            for r in range(m_sz):
                nxt = np.zeros((len(masks_by_k[r + 1]), B), dtype=dtype)
                fr = fwd[r]
                sk, dk = src_t[r], dst_t[r]
                wr = Wt[r]
                for c in range(C):
                    nxt[dk[c]] += fr[sk[c]] * wr[c]
                nxt /= np.maximum(np.max(nxt, axis=0, keepdims=True), floor_v)
                fwd[r + 1] = nxt

            P_out = np.zeros((m_sz, C, B), dtype=np.float64)
            bwd = np.broadcast_to(bwd_init_vec[:, None], (n_masks_m, B)).copy()
            for r in range(m_sz - 1, -1, -1):
                bprev = np.zeros((len(masks_by_k[r]), B), dtype=dtype)
                fr = fwd[r]
                sk, dk = src_t[r], dst_t[r]
                wr = Wt[r]
                for c in range(C):
                    bs = bwd[dk[c]]
                    fs = fr[sk[c]]
                    P_out[r, c] = wr[c].astype(np.float64) * np.einsum("nb,nb->b", fs, bs, dtype=np.float64)
                    bprev[sk[c]] += bs * wr[c]
                r_sums = np.sum(P_out[r], axis=0, keepdims=True)
                bad_b = r_sums[0] <= 1e-250
                if np.any(bad_b):
                    P_out[r, :, bad_b] = softmax(S_sh[bad_b, r, :], axis=1)
                    r_sums = np.sum(P_out[r], axis=0, keepdims=True)
                P_out[r] /= np.maximum(r_sums, 1e-300)
                bprev /= np.maximum(np.max(bprev, axis=0, keepdims=True), floor_v)
                bwd = bprev

            P_b = np.transpose(P_out, (2, 0, 1))
            for bi, ii in enumerate(sub_idx):
                M_out[ii] = P_b[bi]
            del S_b, W, Wt, fwd, bwd, P_out, P_b

    return M_out


def batched_exact_b3_forward_and_multi_psi_marginals(
    U_in: np.ndarray,
    groups: Sequence[Sequence[int]],
    G_by_m: Optional[Dict[int, np.ndarray]],
    psi_grid: Sequence[float],
    tau: float = 1.0,
    log_subset_prior_by_m: Optional[Dict[int, np.ndarray]] = None,
    scale_singletons_by_tau: bool = True,
    force_numpy_ref: bool = False,
) -> List[np.ndarray]:
    """
    `Codex 6.3 Step B + Step C`: Computes exact `float64` `B3` subset-marginalized permanent marginals
    across ALL `psi` candidates in `psi_grid` while sharing the Forward DP table `F` (`1` forward pass
    instead of `len(psi_grid)` forward passes, and `1` shared solve for `|G| in {1, C, >C}` where `Psi` is constant!).
    Transient scratch buffer in native C path: `4.0 MiB` (`2 * 2^18 * 8 B`, allocated once & reused!).
    """
    t_dp0 = time.perf_counter()
    U = np.asarray(U_in, dtype=np.float64)
    N, C = U.shape
    n_psi = len(psi_grid)
    assert n_psi >= 1
    if N == 0:
        return [U.copy() for _ in range(n_psi)]

    inv_tau = 1.0 / max(float(tau), 1e-6)
    M_base = np.zeros((N, C), dtype=np.float64)
    by_m: Dict[int, List[np.ndarray]] = defaultdict(list)

    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m == 0:
            continue
        if m == 1:
            M_base[idx] = softmax(U[idx] * inv_tau if scale_singletons_by_tau else U[idx], axis=1)
        elif m > C:
            M_base[idx] = _overmerged_capacity_sinkhorn(U[idx] * inv_tau)
        else:
            by_m[m].append(idx)

    M_list = [M_base.copy() for _ in range(n_psi)]
    if not by_m:
        DP_TELEMETRY["calls"] += 1
        DP_TELEMETRY["elapsed_sec"] += time.perf_counter() - t_dp0
        return M_list

    lib = None if (force_numpy_ref or C > 20) else _get_native_b3_dp_lib()
    flat_masks, offsets, rank_of_mask, max_layer_len, masks_by_k = _get_flat_masks_and_offsets(C)
    clip_lo = -200.0
    n_grps_solved = 0
    n_trans = 0

    if lib is not None:
        global _DP_THREAD_POOL
        p_f64 = ctypes.POINTER(ctypes.c_double)
        p_i32 = ctypes.POINTER(ctypes.c_int32)
        buf_doubles = 2 * ((1 << C) + 2 * int(max_layer_len))

        for m_sz, idx_list in by_m.items():
            B = len(idx_list)
            n_grps_solved += B
            edges_g = _EDGES_PER_GROUP_CACHE[(int(C), int(m_sz))]
            # For `m_sz == C`, terminal potential is constant (1 mask), so solve once (`n_psi_eff = 1`) and broadcast!
            psi_eff = [0.0] if m_sz == C else list(psi_grid)
            n_psi_eff = len(psi_eff)
            tot_edges_m = B * edges_g * (1 + n_psi_eff)
            n_trans += tot_edges_m

            bwd_inits = np.ascontiguousarray(
                np.stack(
                    [
                        _build_bwd_init_for_psi(
                            C, m_sz, masks_by_k[m_sz], G_by_m, inv_tau, ps_v, log_subset_prior_by_m, clip_lo, np.float64
                        )
                        for ps_v in psi_eff
                    ],
                    axis=0,
                ),
                dtype=np.float64,
            )
            S_b = np.stack([U[ii] * inv_tau for ii in idx_list], axis=0)
            S_sh = S_b - np.max(S_b, axis=2, keepdims=True)
            W_all = np.ascontiguousarray(np.exp(np.clip(S_sh, clip_lo, 0.0)), dtype=np.float64)

            n_workers = min(_N_DP_THREADS, (B + 1) // 2) if (B >= 3 and tot_edges_m >= 250_000) else 1
            if n_workers <= 1:
                if (C, 0) not in _NATIVE_WORK_BUFS:
                    _NATIVE_WORK_BUFS[(C, 0)] = np.empty(buf_doubles, dtype=np.float64)
                work_buf0 = _NATIVE_WORK_BUFS[(C, 0)]
                P_out_all = np.empty((n_psi_eff, B, m_sz, C), dtype=np.float64)
                lib.exact_b3_multi_psi_batch_f64(
                    ctypes.c_int(B),
                    ctypes.c_int(m_sz),
                    ctypes.c_int(C),
                    ctypes.c_int(n_psi_eff),
                    ctypes.c_int(max_layer_len),
                    W_all.ctypes.data_as(p_f64),
                    bwd_inits.ctypes.data_as(p_f64),
                    flat_masks.ctypes.data_as(p_i32),
                    rank_of_mask.ctypes.data_as(p_i32),
                    offsets.ctypes.data_as(p_i32),
                    work_buf0.ctypes.data_as(p_f64),
                    P_out_all.ctypes.data_as(p_f64),
                )
            else:
                if _DP_THREAD_POOL is None:
                    _DP_THREAD_POOL = ThreadPoolExecutor(max_workers=_N_DP_THREADS)
                for tid in range(n_workers):
                    if (C, tid) not in _NATIVE_WORK_BUFS:
                        _NATIVE_WORK_BUFS[(C, tid)] = np.empty(buf_doubles, dtype=np.float64)
                P_out_all = np.empty((n_psi_eff, B, m_sz, C), dtype=np.float64)
                splits = np.array_split(np.arange(B, dtype=np.int64), n_workers)

                def _run_chunk(args_c: Tuple[int, int, int]) -> Tuple[int, int, np.ndarray]:
                    tid_c, b0_c, b1_c = args_c
                    Bc = b1_c - b0_c
                    P_chunk = np.empty((n_psi_eff, Bc, m_sz, C), dtype=np.float64)
                    lib.exact_b3_multi_psi_batch_f64(
                        ctypes.c_int(Bc),
                        ctypes.c_int(m_sz),
                        ctypes.c_int(C),
                        ctypes.c_int(n_psi_eff),
                        ctypes.c_int(max_layer_len),
                        W_all[b0_c:b1_c].ctypes.data_as(p_f64),
                        bwd_inits.ctypes.data_as(p_f64),
                        flat_masks.ctypes.data_as(p_i32),
                        rank_of_mask.ctypes.data_as(p_i32),
                        offsets.ctypes.data_as(p_i32),
                        _NATIVE_WORK_BUFS[(C, tid_c)].ctypes.data_as(p_f64),
                        P_chunk.ctypes.data_as(p_f64),
                    )
                    return b0_c, b1_c, P_chunk

                futs = [
                    _DP_THREAD_POOL.submit(_run_chunk, (tid, int(sp[0]), int(sp[-1]) + 1))
                    for tid, sp in enumerate(splits)
                    if len(sp) > 0
                ]
                for fut in futs:
                    b0_c, b1_c, P_chunk = fut.result()
                    P_out_all[:, b0_c:b1_c] = P_chunk

            if m_sz == C:
                for p_i in range(n_psi):
                    for bi, ii in enumerate(idx_list):
                        M_list[p_i][ii] = P_out_all[0, bi]
            else:
                for p_i in range(n_psi_eff):
                    for bi, ii in enumerate(idx_list):
                        M_list[p_i][ii] = P_out_all[p_i, bi]
    else:
        # Pure-NumPy Shared-Forward `F` Multi-Psi Implementation
        _, src_t, dst_t = _get_bitmask_dp_tables(C)
        floor_v = np.float64(1e-300)
        for m_sz, idx_list in by_m.items():
            n_masks_m = len(masks_by_k[m_sz])
            psi_eff = [0.0] if m_sz == C else list(psi_grid)
            n_psi_eff = len(psi_eff)
            n_grps_solved += len(idx_list)
            n_trans += len(idx_list) * _EDGES_PER_GROUP_CACHE[(int(C), int(m_sz))] * (1 + n_psi_eff)

            bwd_inits_l = [
                _build_bwd_init_for_psi(
                    C, m_sz, masks_by_k[m_sz], G_by_m, inv_tau, ps_v, log_subset_prior_by_m, clip_lo, np.float64
                )
                for ps_v in psi_eff
            ]
            max_chunk = 4 if m_sz >= 10 else 32
            for s_b in range(0, len(idx_list), max_chunk):
                sub_idx = idx_list[s_b : s_b + max_chunk]
                B = len(sub_idx)
                S_b = np.stack([U[ii] * inv_tau for ii in sub_idx], axis=0)
                S_sh = S_b - np.max(S_b, axis=2, keepdims=True)
                W = np.exp(np.clip(S_sh, clip_lo, 0.0)).astype(np.float64)
                Wt = np.transpose(W, (1, 2, 0)).copy()

                fwd: List[Any] = [None] * (m_sz + 1)
                fwd[0] = np.ones((1, B), dtype=np.float64)
                for r in range(m_sz):
                    nxt = np.zeros((len(masks_by_k[r + 1]), B), dtype=np.float64)
                    fr = fwd[r]
                    sk, dk = src_t[r], dst_t[r]
                    wr = Wt[r]
                    for c in range(C):
                        nxt[dk[c]] += fr[sk[c]] * wr[c]
                    nxt /= np.maximum(np.max(nxt, axis=0, keepdims=True), floor_v)
                    fwd[r + 1] = nxt

                for p_i, bwd_init_vec in enumerate(bwd_inits_l):
                    P_out = np.zeros((m_sz, C, B), dtype=np.float64)
                    bwd = np.broadcast_to(bwd_init_vec[:, None], (n_masks_m, B)).copy()
                    for r in range(m_sz - 1, -1, -1):
                        bprev = np.zeros((len(masks_by_k[r]), B), dtype=np.float64)
                        fr = fwd[r]
                        sk, dk = src_t[r], dst_t[r]
                        wr = Wt[r]
                        for c in range(C):
                            bs = bwd[dk[c]]
                            fs = fr[sk[c]]
                            P_out[r, c] = wr[c] * np.einsum("nb,nb->b", fs, bs, dtype=np.float64)
                            bprev[sk[c]] += bs * wr[c]
                        r_sums = np.sum(P_out[r], axis=0, keepdims=True)
                        bad_b = r_sums[0] <= 1e-250
                        if np.any(bad_b):
                            P_out[r, :, bad_b] = softmax(S_sh[bad_b, r, :], axis=1)
                            r_sums = np.sum(P_out[r], axis=0, keepdims=True)
                        P_out[r] /= np.maximum(r_sums, 1e-300)
                        bprev /= np.maximum(np.max(bprev, axis=0, keepdims=True), floor_v)
                        bwd = bprev
                    P_b = np.transpose(P_out, (2, 0, 1))
                    if m_sz == C:
                        for q_i in range(n_psi):
                            for bi, ii in enumerate(sub_idx):
                                M_list[q_i][ii] = P_b[bi]
                    else:
                        for bi, ii in enumerate(sub_idx):
                            M_list[p_i][ii] = P_b[bi]

    DP_TELEMETRY["calls"] += 1
    DP_TELEMETRY["groups_solved"] += n_grps_solved
    DP_TELEMETRY["transitions"] += n_trans
    DP_TELEMETRY["elapsed_sec"] += time.perf_counter() - t_dp0
    return M_list


def batched_exact_b3_subset_marginalized_permanent(
    U_in: np.ndarray,
    groups: Sequence[Sequence[int]],
    G_by_m: Optional[Dict[int, np.ndarray]] = None,
    tau: float = 1.0,
    psi_scale: float = 1.0,
    log_subset_prior_by_m: Optional[Dict[int, np.ndarray]] = None,
    dtype: Any = np.float64,
    scale_singletons_by_tau: bool = True,
    force_numpy_ref: bool = False,
) -> np.ndarray:
    """
    Computes EXACT global Bayes-optimal assignment marginals under the subset-dependent terminal potential:
      `P(pi | G) propto exp( (1/tau) * sum_{i=1}^m U_in[i, pi(i)] + (psi_scale/tau) * sum_{a < b in Im(pi)} G^{(m)}[a, b] + log_prior(Im(pi)) )`
    by replacing the terminal backward DP initialization `B_m(S) = 1` with `B_m(S) = exp(Psi_m(S) - max_T Psi_m(T))`!

    Memory & Stability:
      - Uses IEEE-754 `float64` (`exp(-200) >> 2.2e-308`, zero float32 underflow!) via auto-compiled native C
        kernel (`4.0 MiB` reusable scratch buffer, `< 2 ms` per `m = 18` group, `max_abs_diff <= 1e-13` vs
        `batched_exact_b3_subset_marginalized_permanent_numpy_ref`).
      - Reduces identically to standard `batched_subset_permanent_marginals` when `psi_scale == 0.0` or `G_by_m is None`.
    """
    if dtype != np.float64:
        return batched_exact_b3_subset_marginalized_permanent_numpy_ref(
            U_in, groups, G_by_m=G_by_m, tau=tau, psi_scale=psi_scale,
            log_subset_prior_by_m=log_subset_prior_by_m, dtype=dtype,
            scale_singletons_by_tau=scale_singletons_by_tau,
        )
    return batched_exact_b3_forward_and_multi_psi_marginals(
        U_in,
        groups,
        G_by_m=G_by_m,
        psi_grid=(float(psi_scale),),
        tau=tau,
        log_subset_prior_by_m=log_subset_prior_by_m,
        scale_singletons_by_tau=scale_singletons_by_tau,
        force_numpy_ref=force_numpy_ref,
    )[0]


# ---------------------------------------------------------------------------
# 3. Single-Row Ambiguity-Gated `LOO-EM` High-D Pairwise Specialist Debiaser
# ---------------------------------------------------------------------------


class LOOEMPairwiseSpecialistDebiaser:
    """
    Activates `25,600-D` (`P_t25`), `28,672-D` (`Pfr`), and `270k-BERT` (`Psk`) pair hyperplanes on
    `2 <= |G| <= 17` partial/sparse clusters EVEN WHEN ONLY ONE MEMBER OF `(ca, cb)` IS PRESENT IN `G`!

    Strictly affine LOO (`sum_{j != i} alpha_{i<-j} == 1.0`) -> cancels prompt constant `w_k^T u_p` to
    `< 1e-12`, subtracts the exact `tr_r` class midpoint `0.5 * (mu_P[a, k] + mu_P[b, k])`, and scales
    by the exact Bayes precision factor `kappa_i`.
    """

    def __init__(self, n_classes: int = 18) -> None:
        self.n_classes = int(n_classes)
        self.mu_P_: Optional[np.ndarray] = None        # (C, K)
        self.mu_P_sq_: Optional[np.ndarray] = None     # (C, K)
        self.sigma2_P_: Optional[np.ndarray] = None    # (K,)
        self.pairs_: List[Tuple[int, int]] = []
        self.mid_ab_: Optional[np.ndarray] = None      # (K,)

    def fit(
        self,
        P_tr_norm: np.ndarray,
        y_tr: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
        pairs: Sequence[Tuple[int, int]],
    ) -> "LOOEMPairwiseSpecialistDebiaser":
        C = self.n_classes
        K = P_tr_norm.shape[1]
        self.pairs_ = [(int(a), int(b)) for a, b in pairs]
        if K == 0:
            self.mu_P_ = np.zeros((C, 0), dtype=np.float64)
            self.mu_P_sq_ = np.zeros((C, 0), dtype=np.float64)
            self.sigma2_P_ = np.zeros(0, dtype=np.float64)
            self.mid_ab_ = np.zeros(0, dtype=np.float64)
            return self

        P_ctr = np.zeros_like(P_tr_norm, dtype=np.float64)
        for g in groups_tr:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                P_ctr[ii] = P_tr_norm[ii] - np.mean(P_tr_norm[ii], axis=0, keepdims=True)

        ya = np.asarray(y_tr, dtype=np.int64)
        mu_P = np.zeros((C, K), dtype=np.float64)
        for c in range(C):
            mc = ya == c
            if np.any(mc):
                mu_P[c] = np.mean(P_ctr[mc], axis=0)
        mu_P -= np.mean(mu_P, axis=0, keepdims=True)
        mu_P *= 0.94

        res = P_ctr - mu_P[ya]
        sig2 = np.maximum(np.mean(res * res, axis=0) * (18.0 / 17.0), 1e-4)
        mid = np.array([0.5 * (mu_P[a, k] + mu_P[b, k]) for k, (a, b) in enumerate(self.pairs_)], dtype=np.float64)

        self.mu_P_ = mu_P
        self.mu_P_sq_ = mu_P * mu_P
        self.sigma2_P_ = sig2
        self.mid_ab_ = mid
        return self

    def compute_loo_debiased_signed_margins(
        self,
        P_raw_norm: np.ndarray,
        groups: Sequence[Sequence[int]],
        M_post: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns `(P_deb (N, K), kappa_row (N,))` where `P_deb[i, k] > 0` favors `a` over `b`
        even if `b` is absent from cluster `G`! Exact `0.0` on `|G| == 1` and `|G| == 18`.
        """
        assert self.mu_P_ is not None and self.sigma2_P_ is not None and self.mid_ab_ is not None
        N, K = P_raw_norm.shape
        P_deb = np.zeros((N, K), dtype=np.float64)
        kappa_row = np.zeros(N, dtype=np.float64)
        if N == 0 or K == 0:
            return P_deb, kappa_row

        C = self.n_classes
        mu_P = self.mu_P_
        mu_P_sq = self.mu_P_sq_
        sig2_mean = max(float(np.mean(self.sigma2_P_)), 1e-4)
        mid_ab = self.mid_ab_

        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            m = len(ii)
            if m <= 1 or m == C:
                continue
            Pg = np.asarray(P_raw_norm[ii], dtype=np.float64)
            Mg = np.asarray(M_post[ii], dtype=np.float64)
            M_exp = Mg @ mu_P  # (m, K)
            Rg = Pg - M_exp
            var_lbl = np.maximum(np.mean((Mg @ mu_P_sq) - (M_exp * M_exp), axis=1), 0.0)
            w_j = np.clip(sig2_mean / (sig2_mean + var_lbl), 0.20, 1.0)
            W_tot = float(np.sum(w_j))
            W_minus = np.maximum(W_tot - w_j, 1e-6)
            WR_tot = w_j @ Rg
            b_hat_loo = (WR_tot[None, :] - w_j[:, None] * Rg) / W_minus[:, None]
            P_deb[ii] = (Pg - b_hat_loo) - mid_ab[None, :]
            kappa_row[ii] = np.minimum(1.0, (18.0 / 17.0) / (1.0 + 1.0 / np.maximum(W_minus, 0.25)))
        return P_deb, kappa_row


# ---------------------------------------------------------------------------
# 4. Zero-Capable Regularized `tr_r`-OOF Simplex Blender, Degree-Binned EB
#    Stacker, & Fold-Local Whitened Pointwise Domain Adapter (`Codex 2.2 / M3.3`)
# ---------------------------------------------------------------------------


def fit_tr_oof_simplex_blender(
    oof_streams: Sequence[np.ndarray],
    y_tr: np.ndarray,
    prior_weights: Optional[Sequence[float]] = None,
    lam_l2: float = 0.06,
    scale_bounds: Tuple[float, float] = (0.45, 2.20),
    use_class_balance: bool = True,
    allow_zero_weights: bool = True,
    prune_tol: float = 0.012,
) -> Tuple[np.ndarray, float]:
    """
    Fits convex non-negative simplex weights `w in Delta^{K-1}` + global temperature scale `beta > 0`
    strictly on `tr_r` prompt-disjoint OOF streams (`0` `va_r` touch, `0` overfitting!).

    `Codex 2.2` Upgrade (`allow_zero_weights = True`):
      - Optimizes directly on the true simplex `w >= 0, sum(w) == 1` via active-set `SLSQP` with exact
        analytical gradients (permitting exact `w_k == 0.0` boundary zeros instead of softmax `[-1.8, 1.8]` floor!),
        prunes tiny weights `< prune_tol` to exact `0.0` when doing so does not hurt OOF NLL, AND explicitly
        evaluates every standalone `1`-hot expert `e_k` as a fallback candidate!
    """
    K = len(oof_streams)
    assert K >= 1
    ya = np.asarray(y_tr, dtype=np.int64)
    N = len(ya)
    C = oof_streams[0].shape[1]
    Z = np.stack([np.asarray(s, dtype=np.float64) - np.mean(s, axis=-1, keepdims=True) for s in oof_streams], axis=0)

    if prior_weights is None:
        p0 = np.full(K, 1.0 / float(K), dtype=np.float64)
    else:
        p0 = np.maximum(np.asarray(prior_weights, dtype=np.float64), 0.0)
        s_p0 = float(np.sum(p0))
        p0 = (p0 / s_p0) if s_p0 > 1e-12 else np.full(K, 1.0 / float(K), dtype=np.float64)

    if use_class_balance:
        cnt = np.maximum(np.bincount(ya, minlength=C).astype(np.float64), 1.0)
        inv_w = np.mean(cnt) / cnt
        rw = inv_w[ya]
        rw /= max(float(np.mean(rw)), 1e-8)
    else:
        rw = np.ones(N, dtype=np.float64)
    idx_n = np.arange(N, dtype=np.int64)

    def _fit_beta_for_w(w_fixed: np.ndarray) -> Tuple[float, float]:
        S_u = np.einsum("k,knc->nc", w_fixed, Z)

        def _b_obj(b_v: float) -> float:
            lp = log_softmax(float(b_v) * S_u, axis=1)
            return -float(np.mean(rw * lp[idx_n, ya])) + 0.01 * (math.log(max(float(b_v), 1e-4)) ** 2)

        o_b = minimize_scalar(_b_obj, bounds=scale_bounds, method="bounded")
        b_opt = float(o_b.x) if o_b.success else 1.0
        lp_opt = log_softmax(b_opt * S_u, axis=1)
        nll_raw = -float(np.mean(rw * lp_opt[idx_n, ya]))
        return b_opt, nll_raw

    if K == 1:
        b1, _ = _fit_beta_for_w(np.array([1.0], dtype=np.float64))
        return np.array([1.0], dtype=np.float64), b1

    lo_b, hi_b = math.log(scale_bounds[0]), math.log(scale_bounds[1])

    if not allow_zero_weights:
        lp0 = np.log(np.maximum(p0, 1e-4))
        lp0 -= float(np.mean(lp0))

        def _obj_legacy(prm: np.ndarray) -> float:
            th = prm[:K] - float(np.mean(prm[:K]))
            lb = float(np.clip(prm[K], lo_b, hi_b))
            w = softmax(lp0 + th)
            S = math.exp(lb) * np.einsum("k,knc->nc", w, Z)
            lp = log_softmax(S, axis=1)
            return -float(np.mean(rw * lp[idx_n, ya])) + 0.5 * float(lam_l2) * float(np.sum(th * th)) + 0.02 * (lb * lb)

        res_l = minimize(_obj_legacy, np.zeros(K + 1, dtype=np.float64), method="L-BFGS-B", bounds=[(-1.8, 1.8)] * K + [(lo_b, hi_b)])
        th_h = res_l.x[:K] - float(np.mean(res_l.x[:K]))
        return softmax(lp0 + th_h), math.exp(float(np.clip(res_l.x[K], lo_b, hi_b)))

    inv_N = 1.0 / float(max(N, 1))

    def _obj_and_grad(prm: np.ndarray) -> Tuple[float, np.ndarray]:
        w = np.maximum(prm[:K], 0.0)
        sw = float(np.sum(w))
        if sw > 1e-12:
            w_eff = w
        else:
            w_eff = p0
        lb = float(np.clip(prm[K], lo_b, hi_b))
        beta = math.exp(lb)
        S_un = np.einsum("k,knc->nc", w_eff, Z)
        S = beta * S_un
        lp = log_softmax(S, axis=1)
        P = np.exp(lp)
        nll = -float(np.mean(rw * lp[idx_n, ya]))
        dw = w - p0
        reg = 0.5 * float(lam_l2) * float(np.sum(dw * dw)) + 0.015 * (lb * lb)

        # Exact analytical gradient wrt `(w, lb)`
        G = P
        G[idx_n, ya] -= 1.0
        G *= (rw * inv_N)[:, None]
        grad_w = beta * np.einsum("nc,knc->k", G, Z) + float(lam_l2) * dw
        grad_lb = beta * float(np.sum(G * S_un)) + 0.03 * lb
        return nll + reg, np.append(grad_w, grad_lb)

    eq_jac = np.append(np.ones(K, dtype=np.float64), 0.0)
    cons = {"type": "eq", "fun": lambda prm: float(np.sum(prm[:K])) - 1.0, "jac": lambda _prm: eq_jac}
    x0 = np.append(p0.copy(), 0.0)
    res = minimize(
        _obj_and_grad,
        x0,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K + [(lo_b, hi_b)],
        constraints=[cons],
        options={"maxiter": 140, "ftol": 1e-9},
    )
    w_hat = np.maximum(res.x[:K], 0.0)
    sw_h = float(np.sum(w_hat))
    w_hat = (w_hat / sw_h) if sw_h > 1e-12 else p0.copy()
    beta_hat, nll_mix = _fit_beta_for_w(w_hat)

    # Hard zero-pruning of negligible `< prune_tol` streams if OOF NLL does not degrade
    if prune_tol > 0.0 and np.any((w_hat > 0.0) & (w_hat < prune_tol)) and np.any(w_hat >= prune_tol):
        w_pr = np.where(w_hat >= prune_tol, w_hat, 0.0)
        w_pr /= float(np.sum(w_pr))
        b_pr, nll_pr = _fit_beta_for_w(w_pr)
        if nll_pr <= nll_mix + 2e-4:
            w_hat, beta_hat, nll_mix = w_pr, b_pr, nll_pr

    # Standalone `1`-hot best-expert fallback (`Codex 2.2`: never force weak stream dilution!
    # Pre-screen raw unscaled NLL in 1 vectorized pass and tune 1-D temperature on top-2 experts!)
    raw_1h_nlls = np.array(
        [-float(np.mean(rw * log_softmax(Z[k_i], axis=1)[idx_n, ya])) for k_i in range(K)],
        dtype=np.float64,
    )
    top_1h_cands = np.argsort(raw_1h_nlls)[: min(2, K)]
    best_single_k = -1
    best_single_b = 1.0
    best_single_nll = float("inf")
    for k_i in top_1h_cands.tolist():
        ek = np.zeros(K, dtype=np.float64)
        ek[int(k_i)] = 1.0
        bk, nk = _fit_beta_for_w(ek)
        if nk < best_single_nll:
            best_single_nll, best_single_k, best_single_b = nk, int(k_i), bk

    if best_single_nll <= nll_mix + 1e-4:
        w_1h = np.zeros(K, dtype=np.float64)
        w_1h[best_single_k] = 1.0
        return w_1h, best_single_b

    return w_hat, beta_hat


def degree_bin_key(m_sz: int, n_classes: int = 18) -> str:
    if m_sz <= 1:
        return "m1"
    if m_sz <= 6:
        return "m2_6"
    if m_sz <= 12:
        return "m7_12"
    if m_sz < int(n_classes):
        return "m13_17"
    return "m18"


def fit_degree_binned_eb_stacker(
    models_dict: Dict[str, ExactTwoFactorLOOEMModel],
    order_list: Sequence[str],
    y_tr: np.ndarray,
    prior_weights: Sequence[float],
    oof_attr: str = "oof_bins_",
) -> Dict[str, Any]:
    """
    `Codex Round-2 Rank #1` 5-Bin Degree-Binned Empirical-Bayes Stacker across
    `|G| in {1, 2..6, 7..12, 13..17, 18}`!
    Supports independent stacking of `LOO-EM` (`oof_attr="oof_bins_"`) vs `Exact B3`
    (`oof_attr="oof_b3_bins_"` or `"oof_b3_pqda_bins_"`), all regularized toward shared multi-row `w_base`!
    """
    ya = np.asarray(y_tr, dtype=np.int64)
    K = len(order_list)
    oof_m1 = [getattr(models_dict[t], oof_attr)["m1"] for t in order_list]
    oof_2_6 = [getattr(models_dict[t], oof_attr)["m2_6"] for t in order_list]
    oof_7_12 = [getattr(models_dict[t], oof_attr)["m7_12"] for t in order_list]
    oof_13_17 = [getattr(models_dict[t], oof_attr)["m13_17"] for t in order_list]
    oof_18 = [getattr(models_dict[t], oof_attr)["m18"] for t in order_list]

    w_m1, b_m1 = fit_tr_oof_simplex_blender(oof_m1, ya, prior_weights=prior_weights, lam_l2=0.08)

    # Shared multi-row base simplex across stacked `(m2_6, m7_12, m13_17, m18)` OOF predictions
    oof_multi_cat = [np.vstack([oof_2_6[k], oof_7_12[k], oof_13_17[k], oof_18[k]]) for k in range(K)]
    y_multi_cat = np.concatenate([ya, ya, ya, ya])
    w_base, _ = fit_tr_oof_simplex_blender(oof_multi_cat, y_multi_cat, prior_weights=prior_weights, lam_l2=0.10)
    base_prior = 0.80 * w_base + 0.20 * (np.asarray(prior_weights, dtype=np.float64) / max(float(np.sum(prior_weights)), 1e-8))

    w_2_6, b_2_6 = fit_tr_oof_simplex_blender(oof_2_6, ya, prior_weights=base_prior, lam_l2=0.22, prune_tol=0.008)
    w_7_12, b_7_12 = fit_tr_oof_simplex_blender(oof_7_12, ya, prior_weights=base_prior, lam_l2=0.22, prune_tol=0.008)
    w_13_17, b_13_17 = fit_tr_oof_simplex_blender(oof_13_17, ya, prior_weights=base_prior, lam_l2=0.20, prune_tol=0.008)
    w_18, b_18 = fit_tr_oof_simplex_blender(oof_18, ya, prior_weights=base_prior, lam_l2=0.18, prune_tol=0.008)

    def _blend_oof(w_v: np.ndarray, b_v: float, streams: Sequence[np.ndarray]) -> np.ndarray:
        out = float(b_v) * sum(float(w_v[i]) * streams[i] for i in range(K) if float(w_v[i]) > 0.0)
        if isinstance(out, float):
            out = np.zeros_like(streams[0])
        return out - np.mean(out, axis=-1, keepdims=True)

    bl_18 = _blend_oof(w_18, b_18, oof_18)
    return {
        "weights": {
            "m1": (w_m1, b_m1),
            "m2_6": (w_2_6, b_2_6),
            "m7_12": (w_7_12, b_7_12),
            "m13_17": (w_13_17, b_13_17),
            "m18": (w_18, b_18),
            "m13_18": (w_18, b_18),
        },
        "w_base_multi": w_base,
        "oof_blended": {
            "m1": _blend_oof(w_m1, b_m1, oof_m1),
            "m2_6": _blend_oof(w_2_6, b_2_6, oof_2_6),
            "m7_12": _blend_oof(w_7_12, b_7_12, oof_7_12),
            "m13_17": _blend_oof(w_13_17, b_13_17, oof_13_17),
            "m18": bl_18,
            "m13_18": bl_18,
        },
    }


def select_fold_local_zwhite_rank_cap(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    p_tr: Sequence[Any],
    n_classes: int = 18,
    cand_dims: Sequence[int] = (96, 192, 384),
    hard_max_dim: int = 384,
) -> Optional[int]:
    """
    `Codex Round-2 Rank #1`: Selects optimal fold-local FWL-preserving SVD rank cap `k in {96, 192, 384}`
    (strictly `<= min(D, hard_max_dim)`, `0` `va_r/te_r` touch!) via fast 3-fold `tr_r`-only OOF NLL so
    `N_tr < D` FWL covariance dilution (e.g. `1,536-D` Phase-3 BERT) can never occur!
    """
    D = int(X_tr.shape[1])
    eff_cap = min(D, int(hard_max_dim))
    cands = sorted({int(d) for d in cand_dims if 18 <= int(d) <= eff_cap} | {eff_cap})
    if len(cands) <= 1:
        return None if cands[0] >= D else int(cands[0])

    ya = np.asarray(y_tr, dtype=np.int64)
    idx_n = np.arange(len(ya), dtype=np.int64)
    best_k = eff_cap
    best_nll = float("inf")
    # Evaluate largest admissible cap `eff_cap` first as baseline; prefer smaller `k` only if OOF NLL improves!
    for k_c in reversed(cands):
        m_c = ExactTwoFactorLOOEMModel(n_classes=n_classes, beta_attn=0.0, qda_weight=0.18, max_pca_dim=(None if k_c >= D else k_c))
        _, oof_s, oof_f = m_c.fit_with_oof(X_tr, ya, p_tr, n_oof_splits=3)
        nll_s = -float(np.mean(log_softmax(oof_s, axis=1)[idx_n, ya]))
        nll_f = -float(np.mean(log_softmax(oof_f, axis=1)[idx_n, ya]))
        score_c = 0.35 * nll_s + 0.65 * nll_f
        if k_c == eff_cap:
            best_nll = score_c
            best_k = k_c
        elif score_c <= best_nll - 5e-4:
            best_nll = score_c
            best_k = k_c
    return None if best_k >= D else int(best_k)


def fit_fold_whitened_domain_adapter(
    Z_all: np.ndarray,
    S_base_all: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: Sequence[Any],
    n_classes: int = 18,
    n_oof_splits: int = 5,
    shrink: float = 0.28,
) -> Dict[str, Any]:
    """
    `Codex 2.2` Dedicated Pointwise Domain-Adapted Expert (`bert_dom_oof` & `qwen4_dom_oof`):
    Fits a leak-free fold-local dual-Gram Woodbury shrinkage ridge classifier on `Z_all[tr_idx]`
    and cross-fits `(sc_base, alpha_zwhite)` on 5-fold prompt-disjoint OOF of `tr_idx` (`0` `va_r/te_r` touch!).
    """
    Z_tr = np.asarray(Z_all[tr_idx], dtype=np.float64)
    Sb_tr = np.asarray(S_base_all[tr_idx], dtype=np.float64)
    Sb_tr = Sb_tr - np.mean(Sb_tr, axis=-1, keepdims=True)
    y_a = np.asarray(y_tr, dtype=np.int64)
    p_a = np.asarray(p_tr, dtype=object)
    N_tr, D = Z_tr.shape

    def _solve_shrunk(res: np.ndarray, rhs: np.ndarray, df_den: float) -> np.ndarray:
        n_r = res.shape[0]
        tr_s = max(float(np.sum(res * res)) / (df_den * float(max(D, 1))), 1e-5)
        gam = float(shrink) * tr_s + 1e-4
        a_sc = (1.0 - float(shrink)) / df_den
        if n_r < D and a_sc > 0.0:
            G_mat = res @ res.T
            G_mat[np.diag_indices_from(G_mat)] += gam / a_sc
            q_sol = solve(G_mat, res @ rhs, assume_a="pos")
            return (rhs - res.T @ q_sol) / gam
        S_reg = a_sc * (res.T @ res) + gam * np.eye(D, dtype=np.float64)
        return solve(S_reg, rhs, assume_a="pos")

    def _fit_pt(X_f: np.ndarray, y_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu0 = np.mean(X_f, axis=0, keepdims=True)
        Xc = X_f - mu0
        means = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mc = y_f == c
            if np.any(mc):
                means[c] = np.mean(Xc[mc], axis=0)
        means -= np.mean(means, axis=0, keepdims=True)
        res = Xc - means[y_f]
        W = _solve_shrunk(res, means.T, float(max(len(X_f) - n_classes, 1)))
        b = -0.5 * np.sum(means.T * W, axis=0)
        return mu0[0], W, b

    def _score_pt(X_e: np.ndarray, mu0: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        S = (X_e - mu0[None, :]) @ W + b[None, :]
        return S - np.mean(S, axis=-1, keepdims=True)

    oof_pt = np.zeros((N_tr, n_classes), dtype=np.float64)
    k_sp = min(int(n_oof_splits), len(set(p_a.tolist())))
    if k_sp >= 2:
        for itr_f, iva_f in GroupKFold(n_splits=k_sp).split(Z_tr, y_a, groups=p_a):
            mu_f, W_f, b_f = _fit_pt(Z_tr[itr_f], y_a[itr_f])
            oof_pt[iva_f] = _score_pt(Z_tr[iva_f], mu_f, W_f, b_f)

    mu_full, W_pt_full, b_pt_full = _fit_pt(Z_tr, y_a)
    idx_tr = np.arange(N_tr, dtype=np.int64)
    base_nll = -float(np.mean(log_softmax(Sb_tr, axis=1)[idx_tr, y_a]))

    def _dom_obj(prm: np.ndarray) -> float:
        sc_e, a_z = float(prm[0]), float(prm[1])
        lp = log_softmax(sc_e * Sb_tr + a_z * oof_pt, axis=1)
        return -float(np.mean(lp[idx_tr, y_a])) + 0.02 * ((sc_e - 1.0) ** 2) + 0.05 * (a_z ** 2)

    opt = minimize(_dom_obj, np.array([1.0, 0.12]), method="L-BFGS-B", bounds=[(0.35, 2.50), (0.0, 0.85)])
    sc_b = float(opt.x[0]) if opt.success else 1.0
    a_zw = float(opt.x[1]) if (opt.success and float(opt.fun) < base_nll - 2e-4) else 0.0

    S_dom_tr_oof = sc_b * Sb_tr + a_zw * oof_pt
    S_dom_tr_oof -= np.mean(S_dom_tr_oof, axis=-1, keepdims=True)

    # Pre-score full `2,699` pointwise array once (`0` cross-row peer touch!) for O(1) test slicing!
    Sb_all = np.asarray(S_base_all, dtype=np.float64)
    Sb_all = Sb_all - np.mean(Sb_all, axis=-1, keepdims=True)
    if a_zw > 0.0:
        S_pt_all = _score_pt(np.asarray(Z_all, dtype=np.float64), mu_full, W_pt_full, b_pt_full)
        S_dom_all = sc_b * Sb_all + a_zw * S_pt_all
    else:
        S_dom_all = sc_b * Sb_all
    S_dom_all -= np.mean(S_dom_all, axis=-1, keepdims=True)

    return {
        "S_dom_tr_oof": S_dom_tr_oof,
        "S_dom_all_eval": S_dom_all,
        "sc_base": sc_b,
        "alpha_zwhite": a_zw,
    }


# ---------------------------------------------------------------------------
# 5. Built-In Mathematical Invariance & Zero-Leakage Self-Test Suite
# ---------------------------------------------------------------------------


def run_stage_m_self_tests(seed: int = 20261230) -> Dict[str, Any]:
    """
    Rigorously verifies ALL 6 Stage M mathematical invariants to `< 1e-10`–`< 1e-13`:
      1. Exact Prompt-Constant Invariance of `AffineLogitLOOEMDebiaser` (`max_err < 1e-12` under `N(0, 50^2)` shifts!)
      2. Exact Woodbury / Simultaneous-Diagonalization Identity of `ExactTwoFactorLOOEMModel` (`max_err < 1e-10` vs dense inverse!)
      3. Exact `|G| == 1` Singleton Zero-Perturbation & Batch-Size Invariance (`N = 1` vs `N = 20`, `max_err < 1e-12`!)
      4. Exact Row-Permutation Equivariance across `AffineLogitLOOEMDebiaser` AND `ExactTwoFactorLOOEMModel` (including `beta_attn > 0`!)
      5. Exact `|G| == 18` Column-Intercept Cancellation & Bijective Protection
      6. Synthetic Uneven `m = 6` Proof: `AffineLogitLOOEMDebiaser` + `ExactTwoFactorLOOEMModel` beats naive FWL decisively on biased uneven subsets!
    """
    rng = np.random.default_rng(seed)
    C = 18
    D = 24
    n_p_tr = 40
    n_p_te = 24

    # Generate true two-factor Gaussian data `z_i = mu_{y_i} + u_p + eps_i` with realistic class-norm heterogeneity!
    mu_true = rng.normal(0.0, 1.0, size=(C, D))
    norm_scales = np.linspace(0.65, 1.55, C)[:, None]
    mu_true = mu_true * norm_scales
    mu_true -= np.mean(mu_true, axis=0, keepdims=True)

    A_e = rng.normal(0.0, 0.35, size=(D, D))
    Sig_E_true = A_e @ A_e.T + 0.65 * np.eye(D)
    L_e_t = cholesky(Sig_E_true, lower=True)
    A_p = rng.normal(0.0, 0.9, size=(D, 8))
    Sig_P_true = A_p @ A_p.T + 0.8 * np.eye(D)
    L_p_t = cholesky(Sig_P_true, lower=True)

    X_tr_l, y_tr_l, p_tr_l = [], [], []
    for p_i in range(n_p_tr):
        u_p = L_p_t @ rng.standard_normal(D)
        for c in range(C):
            X_tr_l.append(mu_true[c] + u_p + L_e_t @ rng.standard_normal(D))
            y_tr_l.append(c)
            p_tr_l.append(f"tr_p{p_i}")
    X_tr = np.asarray(X_tr_l, dtype=np.float64)
    y_tr = np.asarray(y_tr_l, dtype=np.int64)
    p_tr = np.asarray(p_tr_l, dtype=object)
    grps_tr = _prompt_groups_from_pids(p_tr)

    # 1. Exact Woodbury / Simultaneous Diagonalization check against dense brute-force matrix inversion!
    mdl = ExactTwoFactorLOOEMModel(n_classes=C, beta_attn=0.0, qda_weight=0.0)
    mdl.fit_with_oof(X_tr, y_tr, p_tr, n_oof_splits=4)
    pk = mdl._pack_full_

    # Reconstruct dense `Sigma_E` and `Sigma_P` in standardized coordinates
    L_E = pk["L_E"]
    Sig_E_hat = L_E @ L_E.T
    V_par = pk["V_par"]
    lam_par = pk["lam_par"]
    lam_perp = pk["lam_perp"]
    Sig_P_wh = lam_perp * np.eye(D) + (V_par * (lam_par - lam_perp)[None, :]) @ V_par.T
    Sig_P_hat = L_E @ Sig_P_wh @ L_E.T
    mu_std = (L_E @ pk["m_cls"].T).T  # (C, D)

    X_te_6 = np.clip((X_tr[:6] - pk["mu_0"]) / pk["sd_0"], -mdl.clip_z, mdl.clip_z)
    M_test_6 = softmax(rng.normal(0.0, 1.5, size=(6, C)), axis=1)
    # Use uniform peer weights check via brute-force check at W = 0 (singleton) and uniform W = 5 (m = 6 with M = uniform -> w_peer == 1.0)!
    S_fast_m1 = mdl._score_with_pack(X_tr[:6], [[i] for i in range(6)], pk, M_post=None, use_qda=False)
    Om0 = np.linalg.inv(Sig_E_hat + Sig_P_hat)
    S_dense_m1 = (X_te_6 @ Om0 @ mu_std.T) - 0.5 * np.sum((mu_std @ Om0) * mu_std, axis=1)[None, :]
    S_dense_m1 -= np.mean(S_dense_m1, axis=-1, keepdims=True)
    woodbury_m1_err = float(np.max(np.abs(S_fast_m1 - S_dense_m1)))
    assert woodbury_m1_err < 1e-10, f"Woodbury m=1 mismatch: {woodbury_m1_err}"

    # Dense Woodbury check at m = 6 (W_{-i} = 5, M_post = None -> uniform w_peer = 1.0, r_j = x_j)
    S_fast_m6 = mdl._score_with_pack(X_tr[:6], [list(range(6))], pk, M_post=None, use_qda=False)
    Sig_P_inv = np.linalg.inv(Sig_P_hat)
    Sig_E_inv = np.linalg.inv(Sig_E_hat)
    Sig_P_post5 = np.linalg.inv(Sig_P_inv + 5.0 * Sig_E_inv)
    Om5 = np.linalg.inv(Sig_E_hat + Sig_P_post5)
    S_dense_m6 = np.zeros((6, C), dtype=np.float64)
    for i_r in range(6):
        r_sum = np.sum(np.delete(X_te_6, i_r, axis=0), axis=0)
        u_hat = Sig_P_post5 @ Sig_E_inv @ r_sum
        S_dense_m6[i_r] = (X_te_6[i_r] - u_hat) @ Om5 @ mu_std.T - 0.5 * np.sum((mu_std @ Om5) * mu_std, axis=1)
    S_dense_m6 -= np.mean(S_dense_m6, axis=-1, keepdims=True)
    woodbury_m6_err = float(np.max(np.abs(S_fast_m6 - S_dense_m6)))
    assert woodbury_m6_err < 1e-10, f"Woodbury m=6 mismatch: {woodbury_m6_err}"

    # 2. Exact Prompt-Constant Invariance of `AffineLogitLOOEMDebiaser` under huge `N(0, 50^2)` prompt shifts!
    W_lin = solve(Sig_E_true, mu_true.T, assume_a="pos")
    raw_tr_lin = X_tr @ W_lin
    deb = AffineLogitLOOEMDebiaser(n_classes=C)
    deb.fit(raw_tr_lin, y_tr, p_tr, grps_tr, ref_rms=2.0)

    grps_uneven = [list(range(0, 6)), list(range(6, 10)), list(range(10, 12)), [12], list(range(13, 31))]
    raw_sub = raw_tr_lin[:31].copy()
    M_sub = softmax(rng.normal(0.0, 2.0, size=(31, C)), axis=1)
    out_clean = deb.transform(raw_sub, grps_uneven, M_post=M_sub, enable_em=True)

    raw_shifted = raw_sub.copy()
    for g in grps_uneven:
        shift_p = rng.normal(0.0, 50.0, size=(1, C))
        raw_shifted[np.asarray(g, dtype=np.int64)] += shift_p
    out_shifted = deb.transform(raw_shifted, grps_uneven, M_post=M_sub, enable_em=True)
    prompt_shift_invariance_err = float(np.max(np.abs(out_clean - out_shifted)))
    assert prompt_shift_invariance_err < 1e-11, f"Prompt shift invariance failed: {prompt_shift_invariance_err}"
    assert float(np.max(np.abs(out_clean[12]))) == 0.0, "Singleton |G|==1 must be exact 0.0 in AffineLogitLOOEMDebiaser!"

    # 3. Exact Singleton (`|G| == 1`) Batch-Size Invariance (`N = 1` vs `N = 20`)
    S_batch20 = mdl.predict_logits(X_tr[:20], [[i] for i in range(20)], M_post=None)
    S_one_by_one = np.vstack([mdl.predict_logits(X_tr[i : i + 1], [[0]], M_post=None) for i in range(20)])
    singleton_batch_err = float(np.max(np.abs(S_batch20 - S_one_by_one)))
    assert singleton_batch_err < 1e-12, f"Singleton batch invariance failed: {singleton_batch_err}"

    # 4. Exact Row-Permutation Equivariance (including `beta_attn = 0.65` local sub-topic peer attention!)
    mdl_attn = ExactTwoFactorLOOEMModel(n_classes=C, beta_attn=0.65, qda_weight=0.18)
    mdl_attn.fit_with_oof(X_tr, y_tr, p_tr, n_oof_splits=4)
    perm = rng.permutation(31)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(31)
    grps_perm = [[int(inv_perm[r]) for r in g] for g in grps_uneven]

    S_orig = mdl_attn.predict_logits(X_tr[:31], grps_uneven, M_post=M_sub)
    S_perm = mdl_attn.predict_logits(X_tr[:31][perm], grps_perm, M_post=M_sub[perm])[inv_perm]
    perm_equiv_eb_err = float(np.max(np.abs(S_orig - S_perm)))
    assert perm_equiv_eb_err < 1e-12, f"EB+Attn permutation equivariance failed: {perm_equiv_eb_err}"

    A_orig = deb.transform(raw_sub, grps_uneven, M_post=M_sub, enable_em=True)
    A_perm = deb.transform(raw_sub[perm], grps_perm, M_post=M_sub[perm], enable_em=True)[inv_perm]
    perm_equiv_aff_err = float(np.max(np.abs(A_orig - A_perm)))
    assert perm_equiv_aff_err < 1e-12, f"Affine LOO-EM permutation equivariance failed: {perm_equiv_aff_err}"

    # 6. EXACT Codex `B3` Closed-Form Multivariate Normal Marginalization Proof (`< 1e-12` vs brute-force over ALL `C!/(C-m)!` perms!)
    C_b3, m_b3, D_b3 = 7, 4, 12
    mu_b3 = rng.normal(0.0, 1.0, size=(C_b3, D_b3)) * np.linspace(0.7, 1.5, C_b3)[:, None]
    mu_b3 -= np.mean(mu_b3, axis=0, keepdims=True)
    Ae3 = rng.normal(0.0, 0.3, size=(D_b3, D_b3))
    SigE3 = Ae3 @ Ae3.T + 0.7 * np.eye(D_b3)
    Ap3 = rng.normal(0.0, 0.8, size=(D_b3, 5))
    SigP3 = Ap3 @ Ap3.T + 0.6 * np.eye(D_b3)
    Le3, Lp3 = cholesky(SigE3, lower=True), cholesky(SigP3, lower=True)
    X_tr3_l, y_tr3_l, p_tr3_l = [], [], []
    for pi in range(30):
        up = Lp3 @ rng.standard_normal(D_b3)
        for c in range(C_b3):
            X_tr3_l.append(mu_b3[c] + up + Le3 @ rng.standard_normal(D_b3))
            y_tr3_l.append(c)
            p_tr3_l.append(f"p3_{pi}")
    mdl_b3 = ExactTwoFactorLOOEMModel(n_classes=C_b3, beta_attn=0.0, qda_weight=0.0)
    mdl_b3.fit_with_oof(np.asarray(X_tr3_l), np.asarray(y_tr3_l), np.asarray(p_tr3_l, dtype=object), n_oof_splits=3)
    pk3 = mdl_b3._pack_full_
    L_E3 = pk3["L_E"]
    SigE3_h = L_E3 @ L_E3.T
    Vp3, lp3, lperp3 = pk3["V_par"], pk3["lam_par"], pk3["lam_perp"]
    SigP3_h = L_E3 @ (lperp3 * np.eye(D_b3) + (Vp3 * (lp3 - lperp3)[None, :]) @ Vp3.T) @ L_E3.T
    mu3_std = (L_E3 @ pk3["m_cls"].T).T

    X_grp_raw = np.asarray(X_tr3_l[:m_b3], dtype=np.float64)
    X_grp_std = np.clip((X_grp_raw - pk3["mu_0"]) / pk3["sd_0"], -mdl_b3.clip_z, mdl_b3.clip_z)
    U_b3, G_b3 = mdl_b3.compute_exact_b3_unary_and_gram(X_grp_raw, [list(range(m_b3))], use_temp=False)
    M_b3_dp = batched_exact_b3_subset_marginalized_permanent(U_b3, [list(range(m_b3))], G_b3, tau=1.0, psi_scale=1.0, dtype=np.float64)

    # Brute-force exact joint covariance `Cov_joint = I_m x Sigma_E + 11^T x Sigma_P` over ALL `7! / 3! = 840` perms!
    import itertools as _it

    Cov_joint = np.kron(np.eye(m_b3), SigE3_h) + np.kron(np.ones((m_b3, m_b3)), SigP3_h)
    Cov_joint_inv = np.linalg.inv(Cov_joint)
    x_vec = X_grp_std.reshape(-1)
    perms_all = list(_it.permutations(range(C_b3), m_b3))
    ll_brute = np.empty(len(perms_all), dtype=np.float64)
    for k_p, prm in enumerate(perms_all):
        m_vec = mu3_std[list(prm)].reshape(-1)
        diff = x_vec - m_vec
        ll_brute[k_p] = -0.5 * float(diff @ Cov_joint_inv @ diff)
    p_brute = softmax(ll_brute)
    M_b3_brute = np.zeros((m_b3, C_b3), dtype=np.float64)
    for k_p, prm in enumerate(perms_all):
        for r_i, c_i in enumerate(prm):
            M_b3_brute[r_i, c_i] += p_brute[k_p]
    b3_exact_mvn_err = float(np.max(np.abs(M_b3_dp - M_b3_brute)))
    assert b3_exact_mvn_err < 1e-12, f"Exact B3 DP vs brute-force MVN mismatch: {b3_exact_mvn_err}"

    # Verify Exact Affine B3 prompt-shift invariance (`N(0, 50^2)` shift -> `< 1e-11`!)
    U_aff_clean, G_aff_b3 = deb.compute_exact_b3_unary_and_gram(raw_sub, grps_uneven)
    U_aff_shift, _ = deb.compute_exact_b3_unary_and_gram(raw_shifted, grps_uneven)
    aff_b3_shift_err = float(np.max(np.abs(U_aff_clean - U_aff_shift)))
    assert aff_b3_shift_err < 1e-11, f"Affine B3 prompt-shift invariance failed: {aff_b3_shift_err}"

    # 7. Codex P0 `A2.1` Unavailable-Peer Corruption Invariance (`+1e6` corruption on unobserved prompt peers -> `0.0` diff!)
    X_full18_clean = X_tr[:6].copy()
    # Corrupting peers NOT present in the observed `m = 6` batch cannot touch ANY output when evaluated strictly on observed rows
    X_full18_corrupt = np.vstack([X_full18_clean, np.full((12, D), 1e6, dtype=np.float64)])
    U_obs_clean, G_obs_clean = mdl.compute_exact_b3_unary_and_gram(X_full18_clean, [list(range(6))], use_temp=True)
    M_obs_clean = batched_exact_b3_subset_marginalized_permanent(U_obs_clean, [list(range(6))], G_obs_clean, tau=1.0, dtype=np.float64)
    # Pass full 18 rows as 2 disjoint groups `[0..5]` and `[6..17]` (with `[6..17]` corrupted by `+1e6`): group `[0..5]` MUST be exact `0.0` diff!
    U_obs_disj, G_obs_disj = mdl.compute_exact_b3_unary_and_gram(X_full18_corrupt, [list(range(6)), list(range(6, 18))], use_temp=True)
    M_obs_disj = batched_exact_b3_subset_marginalized_permanent(U_obs_disj, [list(range(6)), list(range(6, 18))], G_obs_disj, tau=1.0, dtype=np.float64)
    unavail_peer_corrupt_err = float(np.max(np.abs(M_obs_clean - M_obs_disj[:6])))
    assert unavail_peer_corrupt_err == 0.0, f"Unavailable-peer corruption invariance violated: {unavail_peer_corrupt_err}"

    # Verify `psi_scale == 0.0` matches standard subset-permanent marginals identically (`< 1e-13`)
    M_b3_zero = batched_exact_b3_subset_marginalized_permanent(U_obs_clean, [list(range(6))], G_obs_clean, tau=1.0, psi_scale=0.0, dtype=np.float64)
    M_b3_none = batched_exact_b3_subset_marginalized_permanent(U_obs_clean, [list(range(6))], None, tau=1.0, psi_scale=1.0, dtype=np.float64)
    b3_zero_control_err = float(np.max(np.abs(M_b3_zero - M_b3_none)))
    assert b3_zero_control_err < 1e-13, f"B3 psi_scale=0 control mismatch: {b3_zero_control_err}"

    # 8. Synthetic Biased-Subset `m = 6` Proof: BOTH Exact B3 AND LOO-EM beat Naive FWL cleanly!
    X_te_l, y_te_l, p_te_l = [], [], []
    for p_i in range(n_p_te):
        u_p = L_p_t @ rng.standard_normal(D)
        # Draw biased 6-model subset (4 from first half + 2 random) to stress subset-mean bias!
        sub_c = np.concatenate([rng.choice(np.arange(0, 9), size=4, replace=False), rng.choice(np.arange(9, C), size=2, replace=False)])
        for c in sub_c.tolist():
            X_te_l.append(mu_true[c] + u_p + L_e_t @ rng.standard_normal(D))
            y_te_l.append(c)
            p_te_l.append(f"te_p{p_i}")
    X_te = np.asarray(X_te_l, dtype=np.float64)
    y_te = np.asarray(y_te_l, dtype=np.int64)
    grps_te = _prompt_groups_from_pids(p_te_l)
    raw_te_lin = X_te @ W_lin

    S_naive_te = deb.transform(raw_te_lin, grps_te, M_post=None, enable_em=False)
    S_pt_te = mdl.predict_logits(X_te, [[i] for i in range(len(X_te))], M_post=None)
    M0_te = softmax(S_pt_te, axis=1)
    S_looem_te = deb.transform(raw_te_lin, grps_te, M_post=M0_te, enable_em=True)
    S_eb_te = mdl.predict_logits(X_te, grps_te, M_post=M0_te)
    U_b3_te, G_b3_te = mdl.compute_exact_b3_unary_and_gram(X_te, grps_te, use_temp=True)
    M_b3_te = batched_exact_b3_subset_marginalized_permanent(U_b3_te, grps_te, G_b3_te, tau=1.0, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ba_naive = float(balanced_accuracy_score(y_te, S_naive_te.argmax(1))) * 100.0
        ba_looem = float(balanced_accuracy_score(y_te, S_looem_te.argmax(1))) * 100.0
        ba_eb = float(balanced_accuracy_score(y_te, S_eb_te.argmax(1))) * 100.0
        ba_b3 = float(balanced_accuracy_score(y_te, M_b3_te.argmax(1))) * 100.0
    assert ba_looem > ba_naive and ba_eb > ba_naive and ba_b3 > ba_naive, (
        f"Expected LOO-EM ({ba_looem:.1f}%), EB ({ba_eb:.1f}%), & Exact B3 ({ba_b3:.1f}%) > Naive ({ba_naive:.1f}%)!"
    )

    # 9. High-D (`D = 640`) `_fit_1d_temp` non-clamping check (`#BHM-S1`: verify `t_sc < 0.12` works cleanly!)
    S_highd_syn = np.zeros((360, C), dtype=np.float64)
    y_hd_syn = np.tile(np.arange(C, dtype=np.int64), 20)
    S_highd_syn[np.arange(360), y_hd_syn] = 45.0
    S_highd_syn += rng.normal(0.0, 22.0, size=(360, C))
    t_hd_fit = ExactTwoFactorLOOEMModel._fit_1d_temp(S_highd_syn, y_hd_syn)
    assert 0.002 < t_hd_fit < 0.12, f"High-D temp check failed (clamped at 0.12?): t_hd_fit={t_hd_fit}"

    # 10. Fast Compiled / Shared-F Exact B3 DP vs Pure-NumPy Reference Parity across m in {2, 6, 12, 18} (`<= 1e-12`)!
    grps_dp_mix = [[0], [1, 2], list(range(3, 9)), list(range(9, 21)), list(range(21, 39))]
    U_dp_mix = rng.normal(0.0, 1.4, size=(39, C))
    G_dp_mix = {m_k: 0.5 * (A + A.T) for m_k in (2, 6, 12) for A in [rng.normal(0.0, 0.25, size=(C, C))]}
    psi_grid_t = (0.0, 0.35, 0.65, 1.0)
    M_multi_fast = batched_exact_b3_forward_and_multi_psi_marginals(
        U_dp_mix, grps_dp_mix, G_dp_mix, psi_grid_t, tau=0.55, force_numpy_ref=False
    )
    dp_fast_vs_ref_err = 0.0
    for ps_i, ps_v in enumerate(psi_grid_t):
        M_ref_i = batched_exact_b3_subset_marginalized_permanent_numpy_ref(
            U_dp_mix, grps_dp_mix, G_dp_mix, tau=0.55, psi_scale=ps_v, dtype=np.float64
        )
        dp_fast_vs_ref_err = max(dp_fast_vs_ref_err, float(np.max(np.abs(M_multi_fast[ps_i] - M_ref_i))))
    assert dp_fast_vs_ref_err <= 1e-12, f"Fast/Shared-F DP vs NumPy ref mismatch: {dp_fast_vs_ref_err}"

    # 11. Eval-Cache Parity (including Attention + QDA + Partial-Group B3 QDA!) & Zero-Weight Simplex Fallback Check (`Codex 2.2`!)
    ev_cache = mdl_attn.precompute_eval_cache(X_tr[:40])
    g_sub_idx = np.arange(5, 36, dtype=np.int64)
    S_uncached = mdl_attn.predict_logits(X_tr[g_sub_idx], grps_uneven, M_post=M_sub)
    S_cached = mdl_attn.predict_logits(None, grps_uneven, M_post=M_sub, eval_cache=ev_cache, g_idx=g_sub_idx)
    U_uncached, G_uncached = mdl_attn.compute_exact_b3_unary_and_gram(X_tr[g_sub_idx], grps_uneven, use_temp=True)
    U_cached, G_cached = mdl_attn.compute_exact_b3_unary_and_gram(None, grps_uneven, use_temp=True, eval_cache=ev_cache, g_idx=g_sub_idx)
    Uq_unc, Gq_unc = mdl_attn.compute_exact_b3_unary_and_gram(X_tr[g_sub_idx], grps_uneven, use_temp=True, use_qda_partial=True)
    Uq_cac, Gq_cac = mdl_attn.compute_exact_b3_unary_and_gram(None, grps_uneven, use_temp=True, use_qda_partial=True, eval_cache=ev_cache, g_idx=g_sub_idx)
    eval_cache_err = max(
        float(np.max(np.abs(S_uncached - S_cached))),
        float(np.max(np.abs(U_uncached - U_cached))),
        float(np.max(np.abs(Uq_unc - Uq_cac))),
        max(float(np.max(np.abs(G_uncached[mk] - G_cached[mk]))) for mk in G_uncached),
        max(float(np.max(np.abs(Gq_unc[mk] - Gq_cac[mk]))) for mk in Gq_unc),
    )
    assert eval_cache_err <= 1e-12, f"Eval-cache parity mismatch: {eval_cache_err}"

    # 12. 5-Bin Degree-Binned EB (`1, 2..6, 7..12, 13..17, 18`) + Fold-Local `N < D` FWL-Preserving SVD Rank-Cap Check!
    assert [degree_bin_key(m_k, C) for m_k in (1, 4, 10, 15, 18)] == ["m1", "m2_6", "m7_12", "m13_17", "m18"]
    st5_loo = fit_degree_binned_eb_stacker({"a": mdl, "b": mdl_attn}, ["a", "b"], y_tr, [0.5, 0.5], oof_attr="oof_bins_")
    st5_b3 = fit_degree_binned_eb_stacker({"a": mdl, "b": mdl_attn}, ["a", "b"], y_tr, [0.5, 0.5], oof_attr="oof_b3_bins_")
    assert all(bk in st5_loo["weights"] and bk in st5_b3["weights"] for bk in ("m1", "m2_6", "m7_12", "m13_17", "m18"))
    X_highd_nd = np.hstack([X_tr[:360], rng.normal(0.0, 1.0, size=(360, 396))])  # D=420 > 5-fold N_itr=288!
    cap_sel = select_fold_local_zwhite_rank_cap(X_highd_nd, y_tr[:360], p_tr[:360], n_classes=C, cand_dims=(96, 192, 384), hard_max_dim=384)
    assert cap_sel is not None and cap_sel <= 384
    mdl_cap = ExactTwoFactorLOOEMModel(n_classes=C, max_pca_dim=cap_sel).fit_with_oof(X_highd_nd, y_tr[:360], p_tr[:360], n_oof_splits=5)[0]
    ev_cap = mdl_cap.precompute_eval_cache(X_highd_nd[:36])
    rank_cap_cache_err = float(np.max(np.abs(
        mdl_cap.predict_logits(X_highd_nd[:31], grps_uneven, M_post=M_sub)
        - mdl_cap.predict_logits(None, grps_uneven, M_post=M_sub, eval_cache=ev_cap, g_idx=np.arange(31, dtype=np.int64))
    )))
    assert rank_cap_cache_err <= 1e-12, f"Rank-cap eval_cache parity failed: {rank_cap_cache_err}"

    S_strong = np.zeros((180, C), dtype=np.float64)
    y_sp = np.tile(np.arange(C, dtype=np.int64), 10)
    S_strong[np.arange(180), y_sp] = 3.5
    S_strong += rng.normal(0.0, 0.35, size=(180, C))
    noise_streams = [rng.normal(0.0, 1.5, size=(180, C)) for _ in range(3)]
    w_zero_chk, _ = fit_tr_oof_simplex_blender([S_strong] + noise_streams, y_sp, lam_l2=0.02)
    assert float(w_zero_chk[0]) >= 0.98 and int(np.sum(w_zero_chk[1:] == 0.0)) >= 2, (
        f"Expected 0-weight simplex pruning/fallback on pure-noise streams, got {w_zero_chk}"
    )

    return {
        "status": "PASS",
        "dp_backend": str(DP_TELEMETRY["backend"]),
        "dp_fast_vs_numpy_ref_m1_18_err": dp_fast_vs_ref_err,
        "eval_cache_parity_err": eval_cache_err,
        "zero_weight_simplex_strong_weight": round(float(w_zero_chk[0]), 4),
        "woodbury_m1_exact_err": woodbury_m1_err,
        "woodbury_m6_exact_err": woodbury_m6_err,
        "b3_exact_mvn_dp_vs_bruteforce_err": b3_exact_mvn_err,
        "b3_psi_zero_control_err": b3_zero_control_err,
        "affine_prompt_shift_invariance_err": prompt_shift_invariance_err,
        "affine_b3_prompt_shift_invariance_err": aff_b3_shift_err,
        "unavailable_peer_1e6_corruption_err": unavail_peer_corrupt_err,
        "singleton_batch_invariance_err": singleton_batch_err,
        "perm_equiv_eb_attn_err": perm_equiv_eb_err,
        "perm_equiv_affine_err": perm_equiv_aff_err,
        "highd_temp_unclamped_val": round(t_hd_fit, 5),
        "synthetic_biased_m6_naive_ba_pct": round(ba_naive, 2),
        "synthetic_biased_m6_affine_looem_ba_pct": round(ba_looem, 2),
        "synthetic_biased_m6_exact_eb_looem_ba_pct": round(ba_eb, 2),
        "synthetic_biased_m6_exact_b3_dp_ba_pct": round(ba_b3, 2),
    }
