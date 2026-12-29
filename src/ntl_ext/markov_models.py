"""
Markov Chain Modelling & Continuous Transition Models fit on the full dataset (tr55 + 182k pool):
  1. BayesianDiscreteMarkovClassifier (1st-order & interpolated 2nd-order Dirichlet-Categorical)
     - Operates over either topic-blind distributional regimes `u_seq` or whitened latent style
       trajectories `v_seq` / velocities `dv_seq`.
     - Computes exact per-model posterior transition matrices P^(m), stationary distributions pi^(m),
       entropy rates H(P^(m)), spectral mixing gaps 1 - |lambda_2|, and 18x18 pairwise
       stationary-weighted Jensen-Shannon divergence clustering.
  2. BayesianVAR1TrajectoryClassifier (Continuous-State Vector Autoregression VAR(1))
     - Closed-form streaming per-class linear-Gaussian transitions:
         v_t | v_{t-1}, m ~ N(A_m v_{t-1} + b_m, Sigma_m)
       with Ridge regularization on (A_m, b_m) and Ledoit-Wolf shrinkage on innovation Sigma_m.
     - Separates `transition_only` log-likelihood (pure dynamics, dropping v_1) from `full`
       trajectory log-likelihood (initial state + transitions).
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .config_data import get_labs
from .lda_basis import fit_calibrated_score_head


def _stationary_distribution(P: np.ndarray, n_iter: int = 200) -> np.ndarray:
    """Compute stationary distribution pi of a row-stochastic ergodic transition matrix P."""
    K = P.shape[0]
    pi = np.full(K, 1.0 / K, dtype=np.float64)
    for _ in range(n_iter):
        pi_next = pi @ P
        if np.max(np.abs(pi_next - pi)) < 1e-12:
            pi = pi_next
            break
        pi = pi_next
    return pi / np.maximum(pi.sum(), 1e-12)


def _markov_spectral_diagnostics(P: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Return `(stationary_pi, entropy_rate, spectral_mixing_gap)` for transition matrix `P`."""
    P64 = np.asarray(P, dtype=np.float64)
    pi = _stationary_distribution(P64)
    H_rows = -np.sum(P64 * np.log(np.clip(P64, 1e-12, 1.0)), axis=-1)
    entropy_rate = float(np.dot(pi, H_rows))
    eigvals = np.linalg.eigvals(P64)
    mags = np.sort(np.abs(eigvals))[::-1]
    mixing_gap = float(1.0 - mags[1]) if len(mags) > 1 else 1.0
    return pi, entropy_rate, mixing_gap


def pairwise_markov_js_divergence(P_all: np.ndarray, pi_all: np.ndarray) -> np.ndarray:
    """
    Compute `C x C` stationary-weighted Jensen-Shannon divergence between class transition kernels:
      D_JS(P || Q) = 0.5 * sum_i pi_bar_i * [ KL(P_i || M_i) + KL(Q_i || M_i) ]
    where M = 0.5*(P + Q) and pi_bar = 0.5*(pi_P + pi_Q).
    """
    C = P_all.shape[0]
    D = np.zeros((C, C), dtype=np.float64)
    for i in range(C):
        for j in range(i + 1, C):
            P, Q = np.clip(P_all[i], 1e-12, 1.0), np.clip(P_all[j], 1e-12, 1.0)
            M = 0.5 * (P + Q)
            pi_bar = 0.5 * (pi_all[i] + pi_all[j])
            kl_pm = np.sum(P * np.log(P / M), axis=-1)
            kl_qm = np.sum(Q * np.log(Q / M), axis=-1)
            js = 0.5 * float(np.dot(pi_bar, kl_pm + kl_qm))
            D[i, j] = D[j, i] = max(0.0, js)
    return D


class BayesianDiscreteMarkovClassifier:
    """
    Streaming Discrete-State Bayesian Markov Chain (1st-order & interpolated 2nd-order
    Dirichlet-Categorical) over quantized sequence regimes.
    """

    def __init__(
        self,
        n_states: int = 32,
        alpha1: float = 0.5,
        alpha2: float = 0.25,
        order2_weight: float = 0.35,
        seed: int = 42,
    ):
        self.n_states = int(n_states)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)
        self.order2_weight = float(order2_weight)
        self.seed = int(seed)

    def fit_streaming(
        self,
        seq_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]],
        n_classes: int,
        max_kmeans_steps: int = 300_000,
    ) -> "BayesianDiscreteMarkovClassifier":
        """
        Two-pass streaming fit:
          Pass 1: Standardize step vectors + fit MiniBatchKMeans codebook strictly on training stream.
          Pass 2: Accumulate exact initial, 1st-order `N^(m)_{ij}`, and 2nd-order `N^(m)_{hij}`
                  transition counts across ALL training passages.
        """
        self.n_classes_ = n_classes
        K = self.n_states

        # Pass 1a: exact step mean/std
        n_tok = 0
        s1, s2 = None, None
        for seq_b, _ in seq_iter_fn():
            flat = np.asarray(seq_b, dtype=np.float64).reshape(-1, seq_b.shape[-1])
            if s1 is None:
                s1 = np.zeros(flat.shape[1], dtype=np.float64)
                s2 = np.zeros(flat.shape[1], dtype=np.float64)
            n_tok += len(flat)
            s1 += flat.sum(axis=0)
            s2 += (flat * flat).sum(axis=0)
        assert s1 is not None and s2 is not None and n_tok > 0, "Empty sequence stream"
        self.feat_mean_ = (s1 / n_tok).astype(np.float32)
        self.feat_inv_std_ = (1.0 / np.sqrt(np.maximum(s2 / n_tok - (s1 / n_tok) ** 2, 1e-8))).astype(np.float32)

        # Pass 1b: MiniBatchKMeans codebook
        rng = np.random.default_rng(self.seed)
        km = MiniBatchKMeans(
            n_clusters=K,
            batch_size=4096,
            n_init=3,
            max_no_improvement=20,
            random_state=self.seed,
        )
        seen = 0
        for seq_b, _ in seq_iter_fn():
            flat = ((np.asarray(seq_b, dtype=np.float32) - self.feat_mean_) * self.feat_inv_std_).reshape(-1, seq_b.shape[-1])
            if len(flat) > 20_000:
                idx = rng.choice(len(flat), size=20_000, replace=False)
                flat = flat[idx]
            km.partial_fit(flat)
            seen += len(flat)
            if seen >= max_kmeans_steps:
                break
        self.kmeans_ = km

        # Pass 2: exact Dirichlet-Categorical transition counts across FULL set
        init_counts = np.zeros((n_classes, K), dtype=np.float64)
        trans1 = np.zeros((n_classes, K, K), dtype=np.float64)
        trans2 = np.zeros((n_classes, K, K, K), dtype=np.float64)
        cls_counts = np.zeros(n_classes, dtype=np.float64)

        for seq_b, y_b in seq_iter_fn():
            states = self.quantize(seq_b)  # (B, S)
            y_arr = np.asarray(y_b, dtype=np.int64)
            B, S = states.shape
            for c in np.unique(y_arr):
                m = y_arr == c
                st = states[m]
                cls_counts[c] += len(st)
                np.add.at(init_counts[c], st[:, 0], 1.0)
                if S >= 2:
                    np.add.at(trans1[c], (st[:, :-1].ravel(), st[:, 1:].ravel()), 1.0)
                if S >= 3:
                    np.add.at(
                        trans2[c],
                        (st[:, :-2].ravel(), st[:, 1:-1].ravel(), st[:, 2:].ravel()),
                        1.0,
                    )

        self.priors_ = (cls_counts + 1.0) / (cls_counts.sum() + n_classes)
        self.P0_ = (init_counts + self.alpha1) / (init_counts.sum(axis=-1, keepdims=True) + K * self.alpha1)
        self.P1_ = (trans1 + self.alpha1) / (trans1.sum(axis=-1, keepdims=True) + K * self.alpha1)
        P2_raw = (trans2 + self.alpha2) / (trans2.sum(axis=-1, keepdims=True) + K * self.alpha2)
        lam = self.order2_weight
        # Interpolated 2nd-order kernel: P(k | i, j) = (1 - lam) P1(k | j) + lam P2(k | i, j)
        self.P2_ = (1.0 - lam) * self.P1_[:, None, :, :] + lam * P2_raw

        self.log_P0_ = np.log(np.clip(self.P0_, 1e-12, 1.0))
        self.log_P1_ = np.log(np.clip(self.P1_, 1e-12, 1.0))
        self.log_P2_ = np.log(np.clip(self.P2_, 1e-12, 1.0))
        self.log_priors_ = np.log(np.clip(self.priors_, 1e-12, 1.0))

        # Spectral & clustering diagnostics in Markov-chain space
        self.stationary_ = np.zeros((n_classes, K), dtype=np.float64)
        self.entropy_rate_ = np.zeros(n_classes, dtype=np.float64)
        self.mixing_gap_ = np.zeros(n_classes, dtype=np.float64)
        for c in range(n_classes):
            pi, hr, mg = _markov_spectral_diagnostics(self.P1_[c])
            self.stationary_[c] = pi
            self.entropy_rate_[c] = hr
            self.mixing_gap_[c] = mg
        self.js_matrix_ = pairwise_markov_js_divergence(self.P1_, self.stationary_)
        return self

    def quantize(self, seq: np.ndarray) -> np.ndarray:
        """Map `(N, S, F)` continuous trajectories to discrete state indices `(N, S)` in `0..K-1`."""
        arr = np.asarray(seq, dtype=np.float32)
        N, S, F_dim = arr.shape
        flat = ((arr - self.feat_mean_) * self.feat_inv_std_).reshape(-1, F_dim)
        return self.kmeans_.predict(flat).reshape(N, S).astype(np.int64)

    def score_components(self, seq: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Return length-normalized log-likelihood matrices `(N, C)`:
          - `ll_init`:   initial-state log P(s_1 | m)
          - `ll_ord1`:   pure 1st-order transition average log P(s_t | s_{t-1}, m)
          - `ll_ord2`:   pure interpolated 2nd-order transition average log P(s_t | s_{t-2}, s_{t-1}, m)
          - `ll_full1`:  init + 1st-order transitions
          - `ll_full2`:  init + 2nd-order transitions
        """
        st = self.quantize(seq)  # (N, S)
        N, S = st.shape
        C = self.n_classes_

        ll_init = self.log_P0_[:, st[:, 0]].T  # (N, C)
        ll_ord1 = np.zeros((N, C), dtype=np.float64)
        ll_ord2 = np.zeros((N, C), dtype=np.float64)

        if S >= 2:
            a, b = st[:, :-1], st[:, 1:]  # (N, S-1)
            for c in range(C):
                ll_ord1[:, c] = self.log_P1_[c, a, b].mean(axis=1)
        if S >= 3:
            a0, a1, a2 = st[:, :-2], st[:, 1:-1], st[:, 2:]  # (N, S-2)
            for c in range(C):
                ll_ord2[:, c] = (
                    self.log_P1_[c, st[:, 0], st[:, 1]] + self.log_P2_[c, a0, a1, a2].sum(axis=1)
                ) / (S - 1)
        else:
            ll_ord2 = ll_ord1.copy()

        ll_full1 = self.log_priors_[None, :] + (ll_init + (S - 1) * ll_ord1) / max(S, 1)
        ll_full2 = self.log_priors_[None, :] + (ll_init + (S - 1) * ll_ord2) / max(S, 1)
        return {
            "ll_init": ll_init.astype(np.float32),
            "ll_ord1": ll_ord1.astype(np.float32),
            "ll_ord2": ll_ord2.astype(np.float32),
            "ll_full1": ll_full1.astype(np.float32),
            "ll_full2": ll_full2.astype(np.float32),
        }

    def diagnostics_summary(self, classes: Sequence[str]) -> Dict:
        """Compute intra-lab vs inter-lab JS-divergence ratio and per-model Markov metrics."""
        labs = get_labs(classes)
        C = len(classes)
        intra, inter = [], []
        for i in range(C):
            for j in range(i + 1, C):
                if labs[i] == labs[j]:
                    intra.append(self.js_matrix_[i, j])
                else:
                    inter.append(self.js_matrix_[i, j])
        intra_m = float(np.mean(intra)) if intra else float("nan")
        inter_m = float(np.mean(inter)) if inter else float("nan")
        return {
            "intra_lab_js": intra_m,
            "inter_lab_js": inter_m,
            "inter_over_intra_ratio": float(inter_m / max(intra_m, 1e-12)),
            "mean_entropy_rate": float(self.entropy_rate_.mean()),
            "mean_mixing_gap": float(self.mixing_gap_.mean()),
            "per_model": {
                str(classes[c]): {
                    "entropy_rate": float(self.entropy_rate_[c]),
                    "mixing_gap": float(self.mixing_gap_[c]),
                }
                for c in range(C)
            },
        }


class BayesianVAR1TrajectoryClassifier:
    """
    Continuous-State Closed-Form Bayesian VAR(1) in whitened style subspace:
      v_1 | m       ~ N(mu_{0,m}, Sigma_{0,m})
      v_t | v_{t-1}, m ~ N(A_m v_{t-1} + b_m, Sigma_m)

    Fit via exact 1-pass streaming sufficient statistics across ALL 183,683 passages
    (zero gradient descent, zero discretization loss).
    """

    def __init__(self, ridge: float = 1e-1, cov_shrink: float = 0.05, center_per_passage: bool = True):
        self.ridge = float(ridge)
        self.cov_shrink = float(cov_shrink)
        self.center_per_passage = bool(center_per_passage)

    @staticmethod
    def _shrink_cov(S: np.ndarray, alpha: float, eps: float = 1e-5) -> np.ndarray:
        p = S.shape[0]
        mu = float(np.trace(S) / p)
        out = (1.0 - alpha) * S
        out[np.diag_indices(p)] += alpha * mu + eps
        return out

    def fit_streaming(
        self,
        seq_iter_fn: Callable[[], Iterable[Tuple[np.ndarray, np.ndarray]]],
        n_classes: int,
        dim: int,
    ) -> "BayesianVAR1TrajectoryClassifier":
        self.n_classes_ = n_classes
        self.dim_ = dim
        r = dim

        # Sufficient statistics for initial state v_0 and transitions (x = [v_{t-1}, 1] -> y = v_t)
        n0 = np.zeros(n_classes, dtype=np.float64)
        s0 = np.zeros((n_classes, r), dtype=np.float64)
        s00 = np.zeros((n_classes, r, r), dtype=np.float64)

        nt = np.zeros(n_classes, dtype=np.float64)
        Sxx = np.zeros((n_classes, r + 1, r + 1), dtype=np.float64)
        Sxy = np.zeros((n_classes, r + 1, r), dtype=np.float64)
        Syy = np.zeros((n_classes, r, r), dtype=np.float64)

        for seq_b, y_b in seq_iter_fn():
            arr = np.asarray(seq_b, dtype=np.float64)  # (B, S, r)
            if self.center_per_passage:
                arr = arr - arr.mean(axis=1, keepdims=True)
            y_arr = np.asarray(y_b, dtype=np.int64)
            B, S, _ = arr.shape
            for c in np.unique(y_arr):
                m = y_arr == c
                vc = arr[m]  # (nc, S, r)
                v0 = vc[:, 0, :]  # (nc, r)
                n0[c] += len(v0)
                s0[c] += v0.sum(axis=0)
                s00[c] += v0.T @ v0

                if S >= 2:
                    X_prev = vc[:, :-1, :].reshape(-1, r)
                    Y_next = vc[:, 1:, :].reshape(-1, r)
                    ones = np.ones((len(X_prev), 1), dtype=np.float64)
                    Xa = np.hstack([X_prev, ones])  # (M, r+1)
                    nt[c] += len(X_prev)
                    Sxx[c] += Xa.T @ Xa
                    Sxy[c] += Xa.T @ Y_next
                    Syy[c] += Y_next.T @ Y_next

        self.priors_ = (n0 + 1.0) / (n0.sum() + n_classes)
        self.mu0_ = np.zeros((n_classes, r), dtype=np.float64)
        self.prec0_ = np.zeros((n_classes, r, r), dtype=np.float64)
        self.logdet0_ = np.zeros(n_classes, dtype=np.float64)

        self.A_ = np.zeros((n_classes, r, r), dtype=np.float64)
        self.b_ = np.zeros((n_classes, r), dtype=np.float64)
        self.prec_t_ = np.zeros((n_classes, r, r), dtype=np.float64)
        self.logdet_t_ = np.zeros(n_classes, dtype=np.float64)
        self.spectral_radius_ = np.zeros(n_classes, dtype=np.float64)
        self.persistence_ = np.zeros(n_classes, dtype=np.float64)

        # Fixed ridge penalty: lambda * I (unpenalized intercept), avoiding double-ridge lambda^2 * N_c bias!
        reg_mat = np.eye(r + 1, dtype=np.float64)
        reg_mat[r, r] = 1e-6

        for c in range(n_classes):
            nc = max(n0[c], 1.0)
            mu0 = s0[c] / nc
            cov0 = s00[c] / nc - np.outer(mu0, mu0)
            cov0 = self._shrink_cov(cov0, self.cov_shrink)
            self.mu0_[c] = mu0
            _, ld0 = np.linalg.slogdet(cov0)
            self.logdet0_[c] = ld0
            self.prec0_[c] = np.linalg.inv(cov0)

            ntc = max(nt[c], 1.0)
            # Ridge regression: Theta = (Sxx + ridge * I)^(-1) Sxy  [(r+1) x r]
            lhs = Sxx[c] + self.ridge * reg_mat
            Theta = np.linalg.solve(lhs, Sxy[c])
            A_c = Theta[:r, :].T  # (r, r) so v_t ~ A_c v_{t-1} + b_c
            b_c = Theta[r, :]     # (r,)
            self.A_[c] = A_c
            self.b_[c] = b_c

            # Exact residual sum of squares: Syy - Theta^T Sxy - Sxy^T Theta + Theta^T Sxx Theta
            rss = Syy[c] - Theta.T @ Sxy[c] - Sxy[c].T @ Theta + Theta.T @ Sxx[c] @ Theta
            cov_t = 0.5 * (rss + rss.T) / ntc
            cov_t = self._shrink_cov(cov_t, self.cov_shrink)
            _, ldt = np.linalg.slogdet(cov_t)
            self.logdet_t_[c] = ldt
            self.prec_t_[c] = np.linalg.inv(cov_t)

            eigs = np.linalg.eigvals(A_c)
            self.spectral_radius_[c] = float(np.max(np.abs(eigs)))
            self.persistence_[c] = float(np.trace(A_c) / r)

        return self

    def score_components(self, seq: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Return per-step normalized Gaussian log-likelihoods `(N, C)`:
          - `ll_init`:  initial-state log N(v_1; mu_0, Sigma_0)
          - `ll_trans`: pure transition average (1/(S-1)) sum_t log N(v_t; A_m v_{t-1} + b_m, Sigma_m)
          - `ll_full`:  full trajectory log-likelihood (init + transitions) / S
        """
        arr = np.asarray(seq, dtype=np.float64)  # (N, S, r)
        if self.center_per_passage:
            arr = arr - arr.mean(axis=1, keepdims=True)
        N, S, r = arr.shape
        C = self.n_classes_
        const = -0.5 * r * np.log(2.0 * np.pi)

        ll_init = np.zeros((N, C), dtype=np.float64)
        ll_trans = np.zeros((N, C), dtype=np.float64)
        v0 = arr[:, 0, :]  # (N, r)
        v_prev = arr[:, :-1, :]  # (N, S-1, r)
        v_next = arr[:, 1:, :]   # (N, S-1, r)

        for c in range(C):
            d0 = v0 - self.mu0_[c]
            q0 = np.einsum("ni,ij,nj->n", d0, self.prec0_[c], d0)
            ll_init[:, c] = const - 0.5 * (q0 + self.logdet0_[c])

            if S >= 2:
                pred = np.einsum("nsj,ij->nsi", v_prev, self.A_[c]) + self.b_[c]
                res = v_next - pred  # (N, S-1, r)
                qt = np.einsum("nsi,ij,nsj->ns", res, self.prec_t_[c], res)
                ll_trans[:, c] = const - 0.5 * (qt.mean(axis=1) + self.logdet_t_[c])

        ll_full = np.log(np.clip(self.priors_, 1e-12, 1.0))[None, :] + (ll_init + (S - 1) * ll_trans) / max(S, 1)
        return {
            "ll_init": ll_init.astype(np.float32),
            "ll_trans": ll_trans.astype(np.float32),
            "ll_full": ll_full.astype(np.float32),
        }

    def diagnostics_summary(self, classes: Sequence[str]) -> Dict:
        return {
            "mean_spectral_radius": float(self.spectral_radius_.mean()),
            "mean_persistence": float(self.persistence_.mean()),
            "mean_innovation_logdet": float(self.logdet_t_.mean()),
            "per_model": {
                str(classes[c]): {
                    "spectral_radius": float(self.spectral_radius_[c]),
                    "persistence": float(self.persistence_[c]),
                    "innovation_logdet": float(self.logdet_t_[c]),
                }
                for c in range(len(classes))
            },
        }


def calibrate_generative_scores(
    scores_tr: np.ndarray,
    y_tr: np.ndarray,
    prompt_ids_tr: np.ndarray,
    scores_va: np.ndarray,
    scores_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Standardize generative log-likelihood features (fit strictly on `tr55`) and fit an
    inner-CV regularized balanced LogisticRegression calibration head.
    Returns `(oof_tr_probs, val_probs, test_probs, best_C)`.
    """
    mu = scores_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(scores_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = (scores_tr - mu) / sd
    Xva = (scores_va - mu) / sd
    Xte = (scores_te - mu) / sd
    oof_tr, (p_va, p_te), best_c = fit_calibrated_score_head(
        Xtr, y_tr, prompt_ids_tr, [Xva, Xte], C_grid=(0.05, 0.2, 0.5, 1.0, 2.0)
    )
    return oof_tr, p_va, p_te, best_c
