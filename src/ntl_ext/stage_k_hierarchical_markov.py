"""
Stage K — 3-Scale Hierarchical Pseudo-Markov Chain Attribution Engine
(`src/ntl_ext/stage_k_hierarchical_markov.py`).

Implements 4 distinct, 0-GPU, leak-free, interpretable Pseudo-Markov Chain families
spanning all 3 structural/discourse scales of autoregressive LLM generation:

  1. Scale 1 — Intra-Sentence Word-Class & Boundary Pseudo-Markov (`K_w = 28` states):
     - Sentence-bounded chains `<BOS_SENT> -> w_1 -> ... -> w_L -> <EOS_SENT>` with
       exact absorbing `<EOS_SENT>` state over topic-blind closed-class grammatical,
       epistemic/discourse, punctuation/clause, and bound-morphological word classes.
     - Extracts 1st-order `P^(1)`, lag-2 skip `P^(Delta=2)`, exact absorbing fundamental
       matrix `F = (I - Q)^(-1)` hitting/dwell times (tokens to `<EOS_SENT>`, first clause
       break, first hedge, first finite verb), 2-step non-Markovity excess, directional
       time-asymmetry `D_KL(J_fwd || J_rev)`, and Dirichlet-smoothed 18-class generative
       1st + skip-2nd-order Markov log-likelihood ratios (LLRs).

  2. Scale 2 — Full-Text Macro-Path Non-Homogeneous Pseudo-Markov (`K_m = 12` states):
     - Document-level sentence-shape & structural-role trajectories from Opening -> Body ->
       Closing (`HOOK_QUESTION_EXCL`, `HEADER_SIGNPOST`, `LIST_BULLET_STEP`,
       `PIVOT_CONTRAST_SENT`, `TRANSITION_ADD_CAUSAL`, `EXEMPLAR_EVIDENCE_SENT`,
       `PARENTHETICAL_DASH_COLON`, `SUMMARY_CODA_SENT`, `DECL_COMPACT`, `DECL_BALANCED`,
       `DECL_ELABORATED`, `DECL_COMPLEX_LONG`).
     - Captures position-conditioned (non-homogeneous) transition kernels (`P_early`,
       `P_mid`, `P_late`), semi-Markov run-length / holding-time excess over geometric
       Markov dwell, stationary-vs-transient relaxation drift, and non-homogeneous
       18-class generative Dirichlet-Markov LLRs.

  3. Scale 3A — Argumentative & Rhetorical Discourse-Move Pseudo-Markov (`K_a = 10` states):
     - Clause-level rhetorical segmentation mapping each discourse unit to an explicit
       argumentative move (`CLAIM_THESIS`, `ELABORATION_DEFINITION`, `EVIDENCE_EXAMPLE`,
       `HEDGE_CONCESSION`, `CONTRAST_REBUTTAL`, `CAUSAL_INFERENCE`, `ENUMERATION_STEP`,
       `META_SIGNPOST`, `SYNTHESIS_CODA`, `HOOK_QUESTION`).
     - Fits Dirichlet-smoothed argumentative transition kernels `T^arg_{u->v}`, 2-step
       dialectical triad motifs (e.g. `CLAIM -> HEDGE -> CONTRAST`), semi-Markov move
       dwell distributions, and 1st + 2nd-order generative LLRs.

  4. Scale 3B — Topic-Invariant Semantic Phase-Space Trajectory Pseudo-Markov (`K_s = 8` states):
     - Leak-free 0-GPU fold-local sentence TF-IDF + randomized SVD (`d = 48`) embeddings
       `e_1, ..., e_k` projected strictly into `O(d)` rotation-invariant Gram geometry
       `K = E @ E.T`: local coherence `cos(e_t, e_{t-1})`, thesis anchoring `cos(e_t, e_1)`,
       semantic turning curvature `angle(e_t - e_{t-1}, e_{t+1} - e_t)`, ridge-stabilized
       orthogonal subspace novelty rate `nu_t`, centroid convergence, and density shift.
     - Quantizes phase trajectories into an 8-state Semantic-Motion Pseudo-Markov Chain
       (`DEEPEN_LOCAL_DENSE`, `DEEPEN_LOCAL_COMPRESS`, `PIVOT_NEW_SUBTOPIC`, `TANGENT_LEAP`,
       `RETURN_TO_THESIS`, `SEMANTIC_REVERSAL_TURN`, `PARALLEL_SIBLING_STEP`, `CONVERGE_SUMMARY`)
       with `< 1e-13` exact orthogonal-rotation invariance (`E -> E @ Q`), Fill (1991)
       singular-value mixing time, Von Neumann manifold rank, and generative LLRs.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.linalg import solve, svdvals
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import GroupKFold

from .config_data import get_labs, inner_prompt_folds
from .stage_k_novel_methods import (
    INTRA_CLADE_28_PAIRS,
    SORTED_18_MODELS,
)


class _FastCanonicalDiscriminant:
    """
    Exact Cholesky-Dual Prompt-Debiased Canonical Analytical-Ledoit-Wolf LDA + Heteroscedastic QDA.
    Uses the exact dual identity `W_can = S_reg^{-1} M_c^T U_B Lambda_B^{-1/2} = W_lin U_B Lambda_B^{-1/2}`,
    eliminating `O(D^3)` `eigh(S_reg)` while matching full-eigendecomposition canonical coordinates to `< 1e-13`!
    """

    def __init__(
        self,
        n_classes: int = 18,
        shrinkage: float = 0.18,
        prompt_penalty: float = 0.65,
        qda_weight: float = 0.12,
        qda_rank: int = 10,
    ) -> None:
        self.n_classes = int(n_classes)
        self.shrinkage = float(np.clip(shrinkage, 0.02, 0.88))
        self.prompt_penalty = float(max(prompt_penalty, 0.0))
        self.qda_weight = float(np.clip(qda_weight, 0.0, 0.65))
        self.qda_rank = int(max(qda_rank, 2))
        self.alpha_eff_: float = self.shrinkage

    @staticmethod
    def _ledoit_wolf_shrinkage(res: np.ndarray, S_emp: np.ndarray) -> float:
        """Exact O(n*d + d^2) analytical Ledoit-Wolf (2004) optimal linear shrinkage intensity toward mu * I_d."""
        n, d = res.shape
        if n <= 2 or d <= 1:
            return 0.50
        mu = float(np.trace(S_emp)) / float(d)
        s_frob2 = float(np.sum(S_emp * S_emp))
        delta2 = max(s_frob2 - float(d) * (mu * mu), 0.0)
        if delta2 <= 1e-12:
            return 0.85
        r_norm2 = np.sum(res * res, axis=1)
        beta2 = max(0.0, (float(np.mean(r_norm2 * r_norm2)) - s_frob2) / float(n))
        return float(np.clip(beta2 / delta2, 0.06, 0.90))

    def fit(
        self,
        X: np.ndarray,
        y_int: np.ndarray,
        groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> "_FastCanonicalDiscriminant":
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y_int, dtype=np.int64)
        n, d = Xf.shape
        C = self.n_classes

        self.med_ = np.median(Xf, axis=0)
        q25, q75 = np.quantile(Xf, [0.25, 0.75], axis=0)
        iqr = q75 - q25
        sd = np.std(Xf, axis=0)
        self.scale_ = np.where(iqr > 1e-5, iqr / 1.349, np.where(sd > 1e-5, sd, 1.0))
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.5, 6.5)

        means = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            mk = y == c
            if np.any(mk):
                means[c] = np.mean(Z[mk], axis=0)
        res = Z - means[y]
        S_w = (res.T @ res) / float(max(n, 1))

        if groups is not None and self.prompt_penalty > 0.0:
            p_vecs: List[np.ndarray] = []
            p_wts: List[float] = []
            for g in groups:
                ii = np.asarray(g, dtype=np.int64)
                if len(ii) >= 2:
                    p_vecs.append(np.mean(res[ii], axis=0))
                    p_wts.append(float(len(ii)))
            if p_vecs:
                Pm = np.vstack(p_vecs)
                wv = np.asarray(p_wts, dtype=np.float64)
                S_p = ((Pm.T * wv[None, :]) @ Pm) / max(float(np.sum(wv)), 1.0)
                S_tot = S_w + self.prompt_penalty * S_p
            else:
                S_tot = S_w
        else:
            S_tot = S_w

        alpha_lw = self._ledoit_wolf_shrinkage(res, S_w)
        alpha_eff = float(np.clip(max(self.shrinkage, alpha_lw), 0.08, 0.90))
        self.alpha_eff_ = alpha_eff
        tr_avg = max(float(np.trace(S_tot)) / float(max(d, 1)), 1e-4)
        S_reg = (1.0 - alpha_eff) * S_tot + (alpha_eff * tr_avg + 1e-4) * np.eye(d)

        mc = means - np.mean(means, axis=0, keepdims=True)
        self.W_lin_ = solve(S_reg, mc.T, assume_a="pos")
        self.b_lin_ = -0.5 * np.sum(mc.T * self.W_lin_, axis=0)

        if self.qda_weight > 0.0:
            G_F = 0.5 * (mc @ self.W_lin_ + (mc @ self.W_lin_).T)  # (C, C) exact Fisher Gram!
            ev_b, Ub = np.linalg.eigh(G_F)
            r_eff = min(self.qda_rank, C - 1, d)
            ord_b = np.argsort(ev_b)[::-1][:r_eff]
            ev_top = np.maximum(ev_b[ord_b], 1e-8)
            self.W_can_ = (self.W_lin_ @ Ub[:, ord_b]) / np.sqrt(ev_top)[None, :]
            Zc = np.einsum("nd,dr->nr", Z, self.W_can_)

            self.c_mu_ = np.zeros((C, r_eff), dtype=np.float64)
            self.c_prec_ = np.zeros((C, r_eff, r_eff), dtype=np.float64)
            self.c_logdet_ = np.zeros(C, dtype=np.float64)
            pool_c = np.zeros((r_eff, r_eff), dtype=np.float64)
            c_covs: List[np.ndarray] = []
            for c in range(C):
                mk = y == c
                if int(np.sum(mk)) >= 4:
                    Zs = Zc[mk]
                    mu_c = np.mean(Zs, axis=0)
                    self.c_mu_[c] = mu_c
                    Z0 = Zs - mu_c
                    cc = (Z0.T @ Z0) / float(len(Zs))
                else:
                    cc = np.eye(r_eff, dtype=np.float64)
                c_covs.append(cc)
                pool_c += cc / float(C)
            for c in range(C):
                Sc = 0.86 * pool_c + 0.14 * c_covs[c] + 0.10 * np.eye(r_eff)
                _, ld = np.linalg.slogdet(Sc)
                self.c_logdet_[c] = float(ld)
                self.c_prec_[c] = np.linalg.inv(Sc)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.5, 6.5)
        # Use row-independent einsum along axis d so OpenBLAS M-tile blocking never perturbs singletons by ~1e-11
        S_lin = np.einsum("nd,dc->nc", Z, self.W_lin_) + self.b_lin_[None, :]
        S_lin -= np.mean(S_lin, axis=1, keepdims=True)
        if self.qda_weight <= 0.0:
            return S_lin
        Zc = np.einsum("nd,dr->nr", Z, self.W_can_)
        S_qda = np.zeros((len(Z), self.n_classes), dtype=np.float64)
        for c in range(self.n_classes):
            dfc = Zc - self.c_mu_[c][None, :]
            S_qda[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", dfc, self.c_prec_[c], dfc) + self.c_logdet_[c])
        S_qda -= np.mean(S_qda, axis=1, keepdims=True)
        return (1.0 - self.qda_weight) * S_lin + self.qda_weight * S_qda


class _DirectGenerativeLLRCalibrator:
    """
    Calibrates `K_ch` clean 18-class generative Dirichlet-Markov LLR channels directly into an 18-class
    log-posterior via inner-OOF simplex weights + temperature, and blends cleanly with a discriminant
    log-posterior (`0` high-D covariance inversion noise!).
    """

    def __init__(self, n_classes: int = 18) -> None:
        self.n_classes = int(n_classes)
        self.ch_weights_: np.ndarray = np.ones(1, dtype=np.float64)
        self.tau_gen_: float = 1.0
        self.w_disc_: float = 0.72

    def fit_and_blend_oof(
        self,
        oof_llr_concat: np.ndarray,
        oof_disc_lp: np.ndarray,
        y_int: np.ndarray,
    ) -> np.ndarray:
        C = self.n_classes
        y = np.asarray(y_int, dtype=np.int64)
        n = len(y)
        llr = np.asarray(oof_llr_concat, dtype=np.float64)
        k_ch = max(1, llr.shape[1] // C)
        ch_list = [llr[:, j * C : (j + 1) * C] for j in range(k_ch)]
        if n < C:
            self.ch_weights_ = np.full(k_ch, 1.0 / float(k_ch), dtype=np.float64)
            self.tau_gen_ = 1.0
            self.w_disc_ = 0.75
            return oof_disc_lp

        idx_n = np.arange(n)
        if k_ch == 1:
            self.ch_weights_ = np.ones(1, dtype=np.float64)

            def _obj1(lt: float) -> float:
                lp = log_softmax(ch_list[0] / math.exp(lt), axis=1)
                return -float(np.mean(lp[idx_n, y])) + 0.015 * (lt * lt)

            r1 = minimize_scalar(_obj1, bounds=(-2.5, 2.5), method="bounded")
            self.tau_gen_ = math.exp(float(r1.x))
        else:
            def _objk(th: np.ndarray) -> float:
                w = softmax(th[:k_ch])
                tau = math.exp(float(np.clip(th[k_ch], -2.5, 2.5)))
                S = sum(float(w[j]) * ch_list[j] for j in range(k_ch))
                lp = log_softmax(S / tau, axis=1)
                return -float(np.mean(lp[idx_n, y])) + 0.02 * float(np.sum(th * th))

            rk = minimize(_objk, np.zeros(k_ch + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 60})
            self.ch_weights_ = softmax(rk.x[:k_ch])
            self.tau_gen_ = math.exp(float(np.clip(rk.x[k_ch], -2.5, 2.5)))

        S_gen = sum(float(self.ch_weights_[j]) * ch_list[j] for j in range(k_ch))
        lp_gen = log_softmax(S_gen / self.tau_gen_, axis=1)

        def _obj_b(wd: float) -> float:
            mix = log_softmax((1.0 - wd) * lp_gen + wd * oof_disc_lp, axis=1)
            return -float(np.mean(mix[idx_n, y])) + 0.01 * ((wd - 0.70) ** 2)

        rb = minimize_scalar(_obj_b, bounds=(0.15, 0.95), method="bounded")
        self.w_disc_ = float(rb.x)
        return log_softmax((1.0 - self.w_disc_) * lp_gen + self.w_disc_ * oof_disc_lp, axis=1)

    def blend_eval(self, llr_concat: np.ndarray, disc_lp: np.ndarray) -> np.ndarray:
        C = self.n_classes
        llr = np.asarray(llr_concat, dtype=np.float64)
        k_ch = len(self.ch_weights_)
        S_gen = sum(float(self.ch_weights_[j]) * llr[:, j * C : (j + 1) * C] for j in range(k_ch))
        lp_gen = log_softmax(S_gen / self.tau_gen_, axis=1)
        return log_softmax((1.0 - self.w_disc_) * lp_gen + self.w_disc_ * disc_lp, axis=1)


class DualStreamSingletonSafeClassifier:
    """
    Fast Cholesky-Dual Singleton-Safe Dual-Stream Head (`abs_head` active everywhere + `ctx_head`
    active strictly on `|G| >= 2` multi-row clusters with `0.0` singleton perturbation).
    """

    def __init__(self, n_classes: int = 18, shrinkage: float = 0.18, qda_weight: float = 0.20) -> None:
        self.n_classes = int(n_classes)
        self.shrinkage = float(shrinkage)
        self.qda_weight = float(qda_weight)
        self.abs_head_ = _FastCanonicalDiscriminant(
            n_classes=n_classes, shrinkage=shrinkage, prompt_penalty=0.70, qda_weight=qda_weight
        )
        self.ctx_head_ = _FastCanonicalDiscriminant(
            n_classes=n_classes, shrinkage=shrinkage, prompt_penalty=0.0, qda_weight=qda_weight
        )
        self.temp_abs_: float = 1.0
        self.temp_ctx_: float = 1.0
        self.w_ctx_: float = 0.62

    def fit_with_oof(
        self,
        X_abs: np.ndarray,
        X_ctx: np.ndarray,
        y_int: np.ndarray,
        groups: Sequence[Sequence[int]],
        prompt_ids: Sequence[Any],
        n_splits: int = 5,
    ) -> np.ndarray:
        y = np.asarray(y_int, dtype=np.int64)
        n = len(y)
        pids = np.asarray(prompt_ids, dtype=object)
        n_u = len(np.unique(pids))
        k_sp = min(int(n_splits), max(2, n_u))

        oof_abs = np.zeros((n, self.n_classes), dtype=np.float64)
        oof_ctx = np.zeros((n, self.n_classes), dtype=np.float64)
        multi_mask = np.zeros(n, dtype=bool)
        for g in groups:
            if len(g) >= 2:
                multi_mask[np.asarray(g, dtype=np.int64)] = True

        if n_u >= 2 and n >= 2 * self.n_classes:
            for itr, iva in GroupKFold(n_splits=k_sp).split(np.zeros(n), y, groups=pids):
                itr_set = set(itr.tolist())
                loc_map = {glob_i: loc_i for loc_i, glob_i in enumerate(itr.tolist())}
                grps_sub = [[loc_map[i] for i in g if i in itr_set] for g in groups]
                grps_sub = [g for g in grps_sub if g]

                ha = _FastCanonicalDiscriminant(
                    n_classes=self.n_classes, shrinkage=self.shrinkage, prompt_penalty=0.70, qda_weight=self.qda_weight
                ).fit(X_abs[itr], y[itr], groups=grps_sub)
                oof_abs[iva] = ha.decision_function(X_abs[iva])

                itr_m = itr[multi_mask[itr]]
                if len(itr_m) >= 2 * self.n_classes:
                    hc = _FastCanonicalDiscriminant(
                        n_classes=self.n_classes, shrinkage=self.shrinkage, prompt_penalty=0.0, qda_weight=self.qda_weight
                    ).fit(X_ctx[itr_m], y[itr_m], groups=None)
                    oof_ctx[iva] = hc.decision_function(X_ctx[iva])

        def _cal_temp(S_raw: np.ndarray, mask: np.ndarray) -> float:
            if int(np.sum(mask)) < self.n_classes:
                return 1.0
            Sm = S_raw[mask]
            ym = y[mask]

            def _obj(lt: float) -> float:
                lp = log_softmax(Sm / math.exp(lt), axis=1)
                return -float(np.mean(lp[np.arange(len(ym)), ym])) + 0.01 * (lt * lt)

            res = minimize_scalar(_obj, bounds=(-2.5, 2.5), method="bounded")
            return math.exp(float(res.x))

        self.temp_abs_ = _cal_temp(oof_abs, np.ones(n, dtype=bool))
        self.temp_ctx_ = _cal_temp(oof_ctx, multi_mask)

        lp_a = log_softmax(oof_abs / self.temp_abs_, axis=1)
        lp_c = log_softmax(oof_ctx / self.temp_ctx_, axis=1)
        if int(np.sum(multi_mask)) >= 2 * self.n_classes:
            ym = y[multi_mask]
            lpa_m, lpc_m = lp_a[multi_mask], lp_c[multi_mask]

            def _obj_w(w: float) -> float:
                mix = log_softmax((1.0 - w) * lpa_m + w * lpc_m, axis=1)
                return -float(np.mean(mix[np.arange(len(ym)), ym]))

            res_w = minimize_scalar(_obj_w, bounds=(0.0, 0.92), method="bounded")
            self.w_ctx_ = float(res_w.x)
        else:
            self.w_ctx_ = 0.50

        self.abs_head_.fit(X_abs, y, groups=groups)
        if int(np.sum(multi_mask)) >= self.n_classes:
            self.ctx_head_.fit(X_ctx[multi_mask], y[multi_mask], groups=None)
        else:
            self.ctx_head_.fit(X_abs, y, groups=None)

        oof_out = lp_a.copy()
        if np.any(multi_mask):
            oof_out[multi_mask] = log_softmax(
                (1.0 - self.w_ctx_) * lp_a[multi_mask] + self.w_ctx_ * lp_c[multi_mask], axis=1
            )
        return oof_out

    def predict_log_proba(
        self,
        X_abs: np.ndarray,
        X_ctx: np.ndarray,
        groups: Sequence[Sequence[int]],
    ) -> np.ndarray:
        lp_a = log_softmax(self.abs_head_.decision_function(X_abs) / self.temp_abs_, axis=1)
        out = lp_a.copy()
        multi_idx: List[int] = []
        multi_w: List[float] = []
        cm1 = float(max(self.n_classes - 1, 1))
        for g in groups:
            mg = len(g)
            if mg >= 2:
                # Finite-population completeness taper: 1.0 at m=18, smoothly shrunk on partial m in [2..16]
                taper = ((min(float(mg), float(self.n_classes)) - 1.0) / cm1) ** 1.25
                w_g = self.w_ctx_ * taper
                for i in g:
                    multi_idx.append(int(i))
                    multi_w.append(w_g)
        if multi_idx:
            mi = np.asarray(multi_idx, dtype=np.int64)
            wv = np.asarray(multi_w, dtype=np.float64)[:, None]
            lp_c = log_softmax(self.ctx_head_.decision_function(X_ctx[mi]) / self.temp_ctx_, axis=1)
            out[mi] = log_softmax((1.0 - wv) * lp_a[mi] + wv * lp_c, axis=1)
        return out


# ---------------------------------------------------------------------------
# 0. State Ontologies Across All 3 Scales
# ---------------------------------------------------------------------------

SCALE1_WORD_STATE_NAMES: Tuple[str, ...] = (
    "BOS_SENT",                # 0: sentence opening boundary <BOS_SENT>
    "DET_ART",                 # 1: the, a, an
    "PREP_OF_TO",              # 2: of, to
    "PREP_RELATIONAL",         # 3: in, for, with, on, by, from, at, into, through, between, ...
    "PRON_PERS_POSS",          # 4: i, we, you, he, she, they, my, our, your, their, one, ...
    "PRON_DEM_IT_THERE",       # 5: it, its, this, that, these, those, there, here, such
    "REL_WH_SUBORD",           # 6: which, who, where, when, how, whether, if, while, although, because, ...
    "CONJ_COORD",              # 7: and, or, but, nor, yet, so, plus
    "AUX_COPULA_HAVE_DO",      # 8: is, are, was, were, be, been, being, have, has, had, do, does, did
    "MODAL_VERB",              # 9: can, could, would, should, will, shall, must, may, might, ought
    "NEG_QUANT_COMP",          # 10: not, no, never, n't, all, some, many, most, each, more, less, than, as
    "DISCOURSE_CONN",          # 11: however, moreover, therefore, thus, specifically, first, finally, ...
    "EPISTEMIC_HEDGE_FOC",     # 12: perhaps, likely, often, generally, arguably, tends, simply, merely, ...
    "CLAUSE_COMMA",            # 13: ,
    "CLAUSE_DASH_COLON_SEMI",  # 14: —, –, --, :, ;
    "PAREN_QUOTE_BRACKET",     # 15: (, ), [, ], ", ', “, ”, `, **
    "CLITIC_APOS",             # 16: 's, ’s, 're, 've, 'll, 'd, 'm
    "NUM_SYM_ACRONYM",         # 17: numbers/units, symbolic operators, ALLCAPS acronyms
    "PROPER_MID_TITLE",        # 18: mid-sentence TitleCase open-class word
    "MORPH_PART_ING",          # 19: open-class -ing form (len >= 5)
    "MORPH_PAST_ED",           # 20: open-class -ed form (len >= 4)
    "MORPH_ADV_LY",            # 21: open-class -ly form (len >= 5)
    "MORPH_NOMINAL",           # 22: -tion/-sion/-ity/-ment/-ness/-ance/-ence/-ism/-ture/-ship
    "MORPH_ADJECTIVAL",        # 23: -ive/-al/-ous/-ic/-ical/-able/-ible/-ful/-less/-ary/-ory
    "MORPH_VERBAL_PLUR",       # 24: -ize/-ise/-ate/-ify or inflectional plural -s/-es
    "STEM_SHORT_1_5",          # 25: uninflected open-class stem 1..5 chars
    "STEM_LONG_6PLUS",         # 26: uninflected open-class stem 6+ chars
    "EOS_SENT",                # 27: absorbing sentence-closing boundary <EOS_SENT>
)
N_SCALE1_STATES: int = len(SCALE1_WORD_STATE_NAMES)  # 28
S1_BOS: int = 0
S1_EOS: int = 27
S1_ID: Dict[str, int] = {name: i for i, name in enumerate(SCALE1_WORD_STATE_NAMES)}

# 7 macro word-groups for dense passage-level 1st & lag-2 transition matrices
N_S1_MACRO: int = 7
S1_TO_MACRO: np.ndarray = np.array(
    [
        0,              # 0: BOS_SENT -> BOUNDARY
        1, 1, 1,        # 1..3: DET/PREP
        2, 2, 2, 2,     # 4..7: PRON/REL/CONJ
        3, 3, 3,        # 8..10: AUX/MODAL/NEG_QUANT
        4, 4,           # 11..12: DISCOURSE/HEDGE
        5, 5, 5, 5,     # 13..16: CLAUSE_PUNCT/QUOTE/CLITIC
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6,  # 17..26: CONTENT_MORPH_STEM
        0,              # 27: EOS_SENT -> BOUNDARY
    ],
    dtype=np.int64,
)

SCALE2_MACRO_STATE_NAMES: Tuple[str, ...] = (
    "HOOK_QUESTION_EXCL",        # 0: interrogative / exclamatory / short rhetorical hook
    "HEADER_SIGNPOST",           # 1: markdown header, bold section lead, or short colon lead-in
    "LIST_BULLET_STEP",          # 2: bulleted or numbered list item
    "PIVOT_CONTRAST_SENT",       # 3: sentence led by contrastive/concessive pivot
    "TRANSITION_ADD_CAUSAL",     # 4: sentence led by additive/causal/ordinal transition
    "EXEMPLAR_EVIDENCE_SENT",    # 5: sentence framing concrete example, citation, or dense quantitative data
    "PARENTHETICAL_DASH_COLON",  # 6: prose sentence with em-dash, colon, semicolon, or parenthetical aside
    "SUMMARY_CODA_SENT",         # 7: sentence led by integrative summary/closing framing
    "DECL_COMPACT",              # 8: clean declarative sentence (<= 11 words)
    "DECL_BALANCED",             # 9: balanced declarative sentence (12..21 words)
    "DECL_ELABORATED",           # 10: multi-clause declarative sentence (22..32 words)
    "DECL_COMPLEX_LONG",         # 11: complex/periodic long declarative sentence (33+ words)
)
N_SCALE2_STATES: int = len(SCALE2_MACRO_STATE_NAMES)  # 12
S2_ID: Dict[str, int] = {name: i for i, name in enumerate(SCALE2_MACRO_STATE_NAMES)}
S2_TO_SUPER: np.ndarray = np.array(
    [
        1,  # 0: HOOK -> RHET_PIVOT_HOOK
        0,  # 1: HEADER -> STRUCT_FMT
        0,  # 2: LIST -> STRUCT_FMT
        1,  # 3: PIVOT_CONTRAST -> RHET_PIVOT_HOOK
        1,  # 4: TRANS_ADD_CAUSAL -> RHET_PIVOT_HOOK
        2,  # 5: EXEMPLAR -> PUNCT_EVIDENCE_CODA
        2,  # 6: PAREN_DASH_COLON -> PUNCT_EVIDENCE_CODA
        2,  # 7: SUMMARY_CODA -> PUNCT_EVIDENCE_CODA
        3, 3, 3, 3,  # 8..11: PLAIN_DECLARATIVE
    ],
    dtype=np.int64,
)
N_S2_SUPER: int = 4

SCALE3A_ARG_STATE_NAMES: Tuple[str, ...] = (
    "CLAIM_THESIS",            # 0: direct assertive proposition / thesis / normative claim
    "ELABORATION_DEFINITION",  # 1: definitional, appositive, or explanatory unpacking
    "EVIDENCE_EXAMPLE",        # 2: concrete exemplar, case illustration, or quantitative evidence
    "HEDGE_CONCESSION",        # 3: epistemic caveat, conditional boundary, or concession
    "CONTRAST_REBUTTAL",       # 4: antithesis, counter-claim, or boundary contrast
    "CAUSAL_INFERENCE",        # 5: deductive consequence, mechanism, or causal warrant
    "ENUMERATION_STEP",        # 6: sequential, ordinal, additive, or itemized step
    "META_SIGNPOST",           # 7: structural roadmapping / reader-orienting metadiscourse
    "SYNTHESIS_CODA",          # 8: integrative resolution, takeaway, or closing synthesis
    "HOOK_QUESTION",           # 9: Socratic / rhetorical question or exclamatory framing
)
N_SCALE3A_STATES: int = len(SCALE3A_ARG_STATE_NAMES)  # 10
S3A_ID: Dict[str, int] = {name: i for i, name in enumerate(SCALE3A_ARG_STATE_NAMES)}

# 16 canonical 2-step rhetorical triad motifs (h -> u -> v)
CANONICAL_ARG_TRIADS: Tuple[Tuple[int, int, int], ...] = (
    (0, 3, 4),  # CLAIM -> HEDGE -> CONTRAST (classic dialectical concession-rebuttal)
    (3, 4, 5),  # HEDGE -> CONTRAST -> CAUSAL
    (3, 4, 8),  # HEDGE -> CONTRAST -> SYNTHESIS
    (0, 1, 2),  # CLAIM -> ELABORATION -> EVIDENCE (deductive textbook unpacking)
    (0, 2, 5),  # CLAIM -> EVIDENCE -> CAUSAL
    (0, 5, 8),  # CLAIM -> CAUSAL -> SYNTHESIS
    (7, 0, 1),  # META_SIGNPOST -> CLAIM -> ELABORATION
    (7, 6, 6),  # META_SIGNPOST -> ENUMERATION -> ENUMERATION
    (6, 1, 6),  # ENUMERATION -> ELABORATION -> ENUMERATION
    (6, 6, 8),  # ENUMERATION -> ENUMERATION -> SYNTHESIS
    (9, 0, 1),  # HOOK_QUESTION -> CLAIM -> ELABORATION
    (9, 3, 4),  # HOOK_QUESTION -> HEDGE -> CONTRAST
    (4, 1, 2),  # CONTRAST -> ELABORATION -> EVIDENCE
    (1, 3, 4),  # ELABORATION -> HEDGE -> CONTRAST
    (5, 3, 8),  # CAUSAL -> HEDGE -> SYNTHESIS
    (0, 4, 8),  # CLAIM -> CONTRAST -> SYNTHESIS
)

SCALE3B_SEM_STATE_NAMES: Tuple[str, ...] = (
    "DEEPEN_LOCAL_DENSE",     # 0: high local coherence, steady direction, rising info density
    "DEEPEN_LOCAL_COMPRESS",  # 1: high local coherence, simplifying / compressing density
    "PIVOT_NEW_SUBTOPIC",     # 2: moderate coherence, high subspace novelty, controlled turn
    "TANGENT_LEAP",           # 3: low local coherence & low thesis anchor, high novelty leap
    "RETURN_TO_THESIS",       # 4: positive thesis-anchoring surge re-binding to e_1
    "SEMANTIC_REVERSAL_TURN", # 5: sharp obtuse turning angle (cos_turn < 0) in displacement space
    "PARALLEL_SIBLING_STEP",  # 6: spoke-and-hub step (low local coherence, strong thesis/centroid tie)
    "CONVERGE_SUMMARY",       # 7: high passage-centroid affinity with low residual novelty
)
N_SCALE3B_STATES: int = len(SCALE3B_SEM_STATE_NAMES)  # 8
S3B_ID: Dict[str, int] = {name: i for i, name in enumerate(SCALE3B_SEM_STATE_NAMES)}


# ---------------------------------------------------------------------------
# 1. Deterministic Topic-Blind Lexicons & Multi-Scale Passage Parser
# ---------------------------------------------------------------------------

_S1_LEXICON: Dict[str, int] = {}


def _reg_s1(state_name: str, words: Sequence[str]) -> None:
    sid = S1_ID[state_name]
    for w in words:
        _S1_LEXICON[w] = sid


_reg_s1("DET_ART", ("the", "a", "an"))
_reg_s1("PREP_OF_TO", ("of", "to"))
_reg_s1(
    "PREP_RELATIONAL",
    (
        "in", "for", "with", "on", "by", "from", "at", "into", "through", "between",
        "among", "within", "across", "under", "over", "about", "against", "during",
        "before", "after", "around", "toward", "towards", "upon", "beyond", "behind",
        "along", "throughout", "amid", "amidst", "per", "via", "beside", "beneath",
        "above", "below", "despite",
    ),
)
_reg_s1(
    "PRON_PERS_POSS",
    (
        "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
        "you", "your", "yours", "yourself", "yourselves", "one", "oneself",
        "he", "him", "his", "himself", "she", "her", "hers", "herself",
        "they", "them", "their", "theirs", "themselves", "someone", "anyone", "everyone",
    ),
)
_reg_s1(
    "PRON_DEM_IT_THERE",
    (
        "it", "its", "itself", "this", "that", "these", "those",
        "there", "here", "such", "something", "anything", "everything",
        "whereby", "wherein", "thereof", "therein",
    ),
)
_reg_s1(
    "REL_WH_SUBORD",
    (
        "which", "who", "whom", "whose", "where", "when", "what", "why", "how",
        "whether", "if", "unless", "until", "once", "while", "although", "though",
        "whereas", "because", "since", "provided", "assuming", "whatever", "whenever",
    ),
)
_reg_s1("CONJ_COORD", ("and", "or", "but", "nor", "yet", "so", "plus"))
_reg_s1(
    "AUX_COPULA_HAVE_DO",
    (
        "is", "am", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "done",
    ),
)
_reg_s1(
    "MODAL_VERB",
    ("can", "could", "would", "should", "will", "shall", "must", "may", "might", "ought", "need"),
)
_reg_s1(
    "NEG_QUANT_COMP",
    (
        "not", "no", "never", "neither", "none", "nothing", "nobody", "without",
        "hardly", "scarcely", "barely", "all", "some", "many", "most", "each",
        "every", "few", "several", "any", "much", "various", "numerous", "other",
        "others", "another", "same", "both", "either", "more", "less", "least",
        "than", "as", "like", "unlike",
    ),
)
_reg_s1(
    "DISCOURSE_CONN",
    (
        "however", "moreover", "furthermore", "therefore", "thus", "hence",
        "consequently", "accordingly", "additionally", "besides", "likewise",
        "similarly", "conversely", "nevertheless", "nonetheless", "instead",
        "otherwise", "meanwhile", "subsequently", "ultimately", "finally",
        "initially", "eventually", "first", "second", "third", "fourth", "next",
        "then", "overall", "indeed", "actually", "specifically", "namely",
        "essentially", "fundamentally", "altogether", "thereby",
    ),
)
_reg_s1(
    "EPISTEMIC_HEDGE_FOC",
    (
        "perhaps", "maybe", "likely", "unlikely", "often", "sometimes", "rarely",
        "generally", "typically", "usually", "almost", "nearly", "roughly",
        "approximately", "possibly", "probably", "arguably", "seemingly",
        "apparently", "seem", "seems", "seemed", "tend", "tends", "tended",
        "appear", "appears", "appeared", "very", "quite", "rather", "merely",
        "simply", "just", "only", "even", "particularly", "especially", "notably",
        "crucially", "importantly", "significantly", "certainly", "clearly",
    ),
)

_S1_MULTI2: Dict[Tuple[str, str], int] = {
    ("for", "example"): S1_ID["DISCOURSE_CONN"],
    ("for", "instance"): S1_ID["DISCOURSE_CONN"],
    ("such", "as"): S1_ID["DISCOURSE_CONN"],
    ("in", "contrast"): S1_ID["DISCOURSE_CONN"],
    ("by", "contrast"): S1_ID["DISCOURSE_CONN"],
    ("in", "addition"): S1_ID["DISCOURSE_CONN"],
    ("in", "fact"): S1_ID["DISCOURSE_CONN"],
    ("in", "summary"): S1_ID["DISCOURSE_CONN"],
    ("in", "conclusion"): S1_ID["DISCOURSE_CONN"],
    ("in", "short"): S1_ID["DISCOURSE_CONN"],
    ("due", "to"): S1_ID["REL_WH_SUBORD"],
    ("because", "of"): S1_ID["REL_WH_SUBORD"],
    ("even", "though"): S1_ID["REL_WH_SUBORD"],
    ("so", "that"): S1_ID["REL_WH_SUBORD"],
    ("rather", "than"): S1_ID["NEG_QUANT_COMP"],
    ("at", "least"): S1_ID["EPISTEMIC_HEDGE_FOC"],
}

_S1_MULTI3: Dict[Tuple[str, str, str], int] = {
    ("on", "the", "other"): S1_ID["DISCOURSE_CONN"],
    ("as", "a", "result"): S1_ID["DISCOURSE_CONN"],
    ("in", "other", "words"): S1_ID["DISCOURSE_CONN"],
    ("in", "order", "to"): S1_ID["REL_WH_SUBORD"],
    ("as", "well", "as"): S1_ID["CONJ_COORD"],
}

_IRREG_NT: Dict[str, str] = {
    "won": "will", "can": "can", "shan": "shall", "don": "do", "doesn": "does",
    "didn": "did", "isn": "is", "aren": "are", "wasn": "was", "weren": "were",
    "haven": "have", "hasn": "has", "hadn": "had", "wouldn": "would",
    "couldn": "could", "shouldn": "should", "mustn": "must", "mightn": "might",
}

_ABBREV_SET = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
        "fig", "eq", "no", "vol", "al", "inc", "ltd", "co", "corp", "jan",
        "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
)

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•+]\s+|\>\s+)")
_NUM_LINE_RE = re.compile(r"^\s*(?:\d{1,3}[.)]\s+|\([a-zA-Z0-9]{1,3}\)\s+)")
_HEADER_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+|\*\*[^*\n]{2,65}\*\*\s*:?\s*$)")

_WORD_TOKEN_RE = re.compile(
    r"(?P<CODE>```|`|\*\*|__)"
    r"|(?P<ABBR>\b(?:e\.g\.|i\.e\.))"
    r"|(?P<NUM>(?:[$€£¥]\s*)?\d+(?:[.,:/-]\d+)*(?:%|st|nd|rd|th|s|x|k|m|b|km|cm|mm|kg|mg|ms|gb|mb|°[cf]?)?\b)"
    r"|(?P<SPDASH>(?<=\s)(?:—|–|--|-)(?=\s))"
    r"|(?P<WORD>[A-Za-z]+(?:['\u2019][A-Za-z]+)*(?:-[A-Za-z]{2,})*)"
    r"|(?P<EMDASH>—|–|--)"
    r"|(?P<COMMA>,)"
    r"|(?P<SEMI_COLON>[;:])"
    r"|(?P<BRACKET>[\(\)\[\]\{\}\"\'\u201c\u201d\u2018\u2019])"
    r"|(?P<SYM>[/+*=<>~&|%$#@\\^\u2192]+)"
    r"|(?P<END>[.?!…]+)"
)

# Clause split regex for Scale 3A rhetorical moves
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*[;]\s+)"
    r"|(?:\s+—\s+|\s*—\s*|\s+--\s+|\s+–\s+)"
    r"|(?:\s*:\s+(?=[A-Za-z\"'\u201c(]))"
    r"|(?:\s*,\s+(?=(?:however|yet|but|although|though|even\s+though|whereas|while|"
    r"therefore|thus|hence|thereby|consequently|accordingly|so\s+that|because|since|"
    r"for\s+example|for\s+instance|such\s+as|specifically|namely|instead|conversely|"
    r"nevertheless|nonetheless|leading\s+to|resulting\s+in|which\s+means|which\s+allows)\b))",
    flags=re.IGNORECASE,
)

# Scale 2 & Scale 3A cue sets (100% closed-class / topic-blind!)
_CONTRAST_LEAD_RE = re.compile(
    r"^(?:however|yet|although|though|even\s+though|whereas|nevertheless|nonetheless|"
    r"conversely|instead|in\s+contrast|by\s+contrast|on\s+the\s+other\s+hand|but|despite|"
    r"rather\s+than)\b",
    flags=re.IGNORECASE,
)
_SUMMARY_LEAD_RE = re.compile(
    r"^(?:overall|ultimately|in\s+summary|in\s+conclusion|to\s+summarize|to\s+conclude|"
    r"taken\s+together|in\s+short|all\s+in\s+all|in\s+essence|essentially|fundamentally|"
    r"altogether|to\s+sum\s+up)\b",
    flags=re.IGNORECASE,
)
_ENUM_ADD_LEAD_RE = re.compile(
    r"^(?:first|firstly|second|secondly|third|thirdly|fourth|next|finally|lastly|"
    r"moreover|furthermore|additionally|in\s+addition|besides|likewise|similarly|"
    r"step\s+\d+|1\.|2\.|3\.)\b",
    flags=re.IGNORECASE,
)
_CAUSAL_LEAD_RE = re.compile(
    r"^(?:therefore|thus|hence|consequently|accordingly|as\s+a\s+result|for\s+this\s+reason|"
    r"because\s+of\s+this|thereby|it\s+follows\s+that)\b",
    flags=re.IGNORECASE,
)
_CAUSAL_ANY_RE = re.compile(
    r"\b(?:therefore|thus|hence|consequently|accordingly|as\s+a\s+result|because|since|"
    r"due\s+to|owing\s+to|thereby|leading\s+to|results\s+in|resulting\s+in|so\s+that|"
    r"in\s+order\s+to)\b",
    flags=re.IGNORECASE,
)
_EXEMPLAR_ANY_RE = re.compile(
    r"\b(?:for\s+example|for\s+instance|such\s+as|e\.g\.|to\s+illustrate|illustrated\s+by|"
    r"consider\s+the|consider\s+a|take\s+the\s+case|in\s+the\s+case\s+of)\b",
    flags=re.IGNORECASE,
)
_ELAB_DEF_ANY_RE = re.compile(
    r"\b(?:refers\s+to|is\s+defined\s+as|are\s+defined\s+as|means\s+that|consists\s+of|"
    r"comprises|involves|denotes|in\s+other\s+words|that\s+is|i\.e\.|specifically|namely|"
    r"in\s+particular|characterized\s+by)\b",
    flags=re.IGNORECASE,
)
_HEDGE_CONCESS_LEAD_RE = re.compile(
    r"^(?:although|though|even\s+though|while|whilst|granted|admittedly|of\s+course|"
    r"to\s+be\s+sure|if|unless|assuming|provided\s+that|depending\s+on)\b",
    flags=re.IGNORECASE,
)
_HEDGE_ANY_RE = re.compile(
    r"\b(?:perhaps|maybe|arguably|possibly|potentially|plausibly|might|may|could|"
    r"tends?\s+to|seems?\s+to|appears?\s+to|generally|typically|often|usually|"
    r"likely|unlikely|approximately|roughly)\b",
    flags=re.IGNORECASE,
)
_CONTRAST_ANY_RE = re.compile(
    r"\b(?:however|nevertheless|nonetheless|conversely|in\s+contrast|by\s+contrast|"
    r"on\s+the\s+other\s+hand|instead|whereas|rather\s+than|unlike|despite)\b",
    flags=re.IGNORECASE,
)
_META_SIGNPOST_RE = re.compile(
    r"(?:^(?:let\s+us|let's|let\u2019s|we\s+can|we\s+will|we\s+must|to\s+understand|"
    r"to\s+appreciate|to\s+answer|at\s+first\s+glance|from\s+this\s+perspective|"
    r"turning\s+to|looking\s+at|with\s+respect\s+to|in\s+terms\s+of|when\s+examining)\b)"
    r"|(?:\b(?:it\s+is\s+important\s+to\s+note|it\s+is\s+worth\s+noting|worth\s+emphasizing|"
    r"can\s+be\s+broken\s+down|can\s+be\s+understood|key\s+question|following\s+sections?|"
    r"three\s+main|two\s+primary|several\s+factors)\b)",
    flags=re.IGNORECASE,
)


@dataclass
class ParsedPassage:
    is_empty: bool
    raw_sentences: List[str]
    para_indices: np.ndarray          # (M,) int32
    item_kinds: np.ndarray            # (M,) int8: 0=prose, 1=bullet, 2=numbered, 3=header
    sent_word_states: List[np.ndarray]  # list of M int16 arrays [BOS_SENT, ..., EOS_SENT]
    macro_states: np.ndarray          # (M,) int16 in 0..11
    arg_states: np.ndarray            # (R,) int16 in 0..9
    arg_sent_indices: np.ndarray      # (R,) int32 parent sentence index


def _is_missing_text(text: Any) -> bool:
    if text is None:
        return True
    if isinstance(text, (float, np.floating)) and math.isnan(float(text)):
        return True
    s = str(text).strip()
    return s in ("", "<NA>", "nan", "NaN", "None", "null")


def _split_prose_line_into_sentences(line: str) -> List[str]:
    """Deterministic abbreviation-safe sentence splitter on a single non-empty line."""
    s = line.strip()
    if not s:
        return []
    out: List[str] = []
    n = len(s)
    start = 0
    i = 0
    while i < n:
        ch = s[i]
        if ch in ".?!…":
            # Consume consecutive terminal punctuation & closing quotes/parens
            j = i + 1
            while j < n and s[j] in ".?!…":
                j += 1
            # Check decimal like 3.14
            if ch == "." and i > 0 and j < n and s[i - 1].isdigit() and s[j].isdigit():
                i = j
                continue
            # Check e.g. / i.e. / U.S. / abbreviations
            if ch == "." and j - i == 1:
                k = i - 1
                while k >= start and s[k].isalpha():
                    k -= 1
                prev_w = s[k + 1 : i].lower()
                if prev_w in _ABBREV_SET:
                    i = j
                    continue
                if len(prev_w) == 1 and prev_w.isalpha() and j < n and (s[j] == "." or (j + 1 < n and s[j] == " " and s[j + 1].isupper())):
                    if j < n and s[j] == ".":
                        i = j + 1
                        continue
            while j < n and s[j] in "\"'\u201d\u2019)]}":
                j += 1
            if j == n or s[j].isspace():
                seg = s[start:j].strip()
                if seg:
                    out.append(seg)
                while j < n and s[j].isspace():
                    j += 1
                start = j
                i = j
                continue
        i += 1
    if start < n:
        tail = s[start:].strip()
        if tail:
            out.append(tail)
    return out


def _classify_s1_open_word(w_raw: str, w_low: str, is_sent_init: bool) -> int:
    L = len(w_low)
    if L >= 2 and w_raw.isupper():
        return S1_ID["NUM_SYM_ACRONYM"]
    if "-" in w_low and L >= 5:
        return S1_ID["MORPH_ADJECTIVAL"]
    if (not is_sent_init) and w_raw[0].isupper() and any(c.islower() for c in w_raw[1:]):
        return S1_ID["PROPER_MID_TITLE"]
    if L >= 5 and w_low.endswith("ing"):
        return S1_ID["MORPH_PART_ING"]
    if L >= 4 and w_low.endswith("ed"):
        return S1_ID["MORPH_PAST_ED"]
    if L >= 5 and w_low.endswith("ly"):
        return S1_ID["MORPH_ADV_LY"]
    if L >= 5 and w_low.endswith(("tion", "sion", "ity", "ment", "ness", "ance", "ence", "ism", "ship", "ture")):
        return S1_ID["MORPH_NOMINAL"]
    if L >= 5 and w_low.endswith(("ive", "al", "ous", "ic", "ical", "able", "ible", "ful", "less", "ary", "ory")):
        return S1_ID["MORPH_ADJECTIVAL"]
    if (L >= 5 and w_low.endswith(("ize", "ise", "ate", "ify"))) or (
        L >= 4 and w_low.endswith("s") and not w_low.endswith(("ss", "us", "is", "ous"))
    ):
        return S1_ID["MORPH_VERBAL_PLUR"]
    if L <= 5:
        return S1_ID["STEM_SHORT_1_5"]
    return S1_ID["STEM_LONG_6PLUS"]


def _encode_sentence_scale1(sent_str: str) -> Tuple[np.ndarray, int]:
    """
    Encodes a single sentence into `<BOS_SENT> (0) -> w_1 -> ... -> w_L -> <EOS_SENT> (27)`
    and returns `(state_array_int16, word_count)`.
    """
    raw_items: List[Tuple[str, str, Any]] = []
    word_count = 0
    for m in _WORD_TOKEN_RE.finditer(sent_str):
        g = m.lastgroup
        val = m.group()
        if g == "END":
            continue
        if g == "WORD":
            word_count += 1
            w_norm = val.replace("\u2019", "'")
            w_low = w_norm.lower()
            if w_low.endswith("n't") and len(w_low) > 3:
                stem = w_low[:-3]
                base = _IRREG_NT.get(stem, stem)
                base_raw = base.capitalize() if val[0].isupper() else base
                raw_items.append(("W", base_raw, base))
                raw_items.append(("S", "n't", S1_ID["NEG_QUANT_COMP"]))
            elif "'" in w_low and not w_low.startswith("'"):
                base_raw, clitic = w_norm.rsplit("'", 1)
                if base_raw:
                    raw_items.append(("W", base_raw, base_raw.lower()))
                if clitic.lower() in ("s", "re", "ve", "ll", "d", "m"):
                    raw_items.append(("S", "'" + clitic, S1_ID["CLITIC_APOS"]))
                elif clitic.lower() == "t":
                    raw_items.append(("S", "n't", S1_ID["NEG_QUANT_COMP"]))
            else:
                raw_items.append(("W", val, w_low))
        elif g == "ABBR":
            raw_items.append(("S", val, S1_ID["DISCOURSE_CONN"]))
        elif g in ("NUM", "SYM"):
            if g == "NUM":
                word_count += 1
            raw_items.append(("S", val, S1_ID["NUM_SYM_ACRONYM"]))
        elif g == "COMMA":
            raw_items.append(("S", ",", S1_ID["CLAUSE_COMMA"]))
        elif g in ("SPDASH", "EMDASH", "SEMI_COLON"):
            raw_items.append(("S", val, S1_ID["CLAUSE_DASH_COLON_SEMI"]))
        elif g in ("BRACKET", "CODE"):
            raw_items.append(("S", val, S1_ID["PAREN_QUOTE_BRACKET"]))

    states: List[int] = [S1_BOS]
    sent_init = True
    i = 0
    n = len(raw_items)
    while i < n:
        kind, r_str, info = raw_items[i]
        if kind == "S":
            states.append(int(info))
            i += 1
            continue
        if i + 2 < n and raw_items[i + 1][0] == "W" and raw_items[i + 2][0] == "W":
            tri = (info, raw_items[i + 1][2], raw_items[i + 2][2])
            if tri in _S1_MULTI3:
                step = 4 if (tri == ("on", "the", "other") and i + 3 < n and raw_items[i + 3][0] == "W" and raw_items[i + 3][2] == "hand") else 3
                states.append(_S1_MULTI3[tri])
                sent_init = False
                i += step
                continue
        if i + 1 < n and raw_items[i + 1][0] == "W":
            bi = (info, raw_items[i + 1][2])
            if bi in _S1_MULTI2:
                states.append(_S1_MULTI2[bi])
                sent_init = False
                i += 2
                continue
        sid = _S1_LEXICON.get(info)
        if sid is None:
            sid = _classify_s1_open_word(r_str, info, sent_init)
        states.append(sid)
        sent_init = False
        i += 1

    states.append(S1_EOS)
    return np.asarray(states, dtype=np.int16), word_count


def _classify_scale2_macro_sentence(
    sent_str: str,
    item_kind: int,
    w_states: np.ndarray,
    word_count: int,
    sent_idx: int,
    total_sents: int,
) -> int:
    """Maps a single sentence deterministically (100% topic-blind) into `0..11` Scale-2 macro role."""
    s_clean = re.sub(r"^\s*(?:[-*•+]|\d{1,3}[.)]|#{1,6})\s+", "", sent_str).strip()
    if item_kind == 3 or (s_clean.endswith(":") and word_count <= 13):
        return S2_ID["HEADER_SIGNPOST"]
    if item_kind in (1, 2):
        return S2_ID["LIST_BULLET_STEP"]
    if s_clean.endswith("?") or s_clean.endswith("!"):
        return S2_ID["HOOK_QUESTION_EXCL"]
    if sent_idx == 0 and word_count <= 7 and total_sents >= 3:
        return S2_ID["HOOK_QUESTION_EXCL"]

    if _SUMMARY_LEAD_RE.search(s_clean):
        return S2_ID["SUMMARY_CODA_SENT"]
    if _CONTRAST_LEAD_RE.search(s_clean):
        return S2_ID["PIVOT_CONTRAST_SENT"]
    if _ENUM_ADD_LEAD_RE.search(s_clean) or _CAUSAL_LEAD_RE.search(s_clean):
        return S2_ID["TRANSITION_ADD_CAUSAL"]

    n_nums = int(np.sum(w_states == S1_ID["NUM_SYM_ACRONYM"]))
    if _EXEMPLAR_ANY_RE.search(s_clean) or (n_nums >= 3 and word_count >= 8):
        return S2_ID["EXEMPLAR_EVIDENCE_SENT"]

    has_dash_colon = bool(np.any(w_states == S1_ID["CLAUSE_DASH_COLON_SEMI"])) or ("(" in s_clean and ")" in s_clean)
    if has_dash_colon:
        return S2_ID["PARENTHETICAL_DASH_COLON"]

    if word_count <= 11:
        return S2_ID["DECL_COMPACT"]
    if word_count <= 21:
        return S2_ID["DECL_BALANCED"]
    if word_count <= 32:
        return S2_ID["DECL_ELABORATED"]
    return S2_ID["DECL_COMPLEX_LONG"]


def _classify_scale3a_clause_move(
    clause_str: str,
    item_kind: int,
    clause_idx_in_sent: int,
    sent_idx: int,
    total_sents: int,
    preceded_by_colon: bool,
) -> int:
    """Maps a clause/sentence unit deterministically (100% topic-blind) into `0..9` Scale-3A rhetorical move."""
    c_clean = re.sub(r"^\s*(?:[-*•+]|\d{1,3}[.)]|#{1,6})\s+", "", clause_str).strip()
    if not c_clean:
        return S3A_ID["CLAIM_THESIS"]

    if item_kind == 3:
        return S3A_ID["META_SIGNPOST"]
    if c_clean.endswith("?") or c_clean.endswith("!"):
        return S3A_ID["HOOK_QUESTION"]
    if _SUMMARY_LEAD_RE.search(c_clean):
        return S3A_ID["SYNTHESIS_CODA"]
    if _CONTRAST_LEAD_RE.search(c_clean) or (clause_idx_in_sent > 0 and _CONTRAST_ANY_RE.search(c_clean)):
        return S3A_ID["CONTRAST_REBUTTAL"]
    if _HEDGE_CONCESS_LEAD_RE.search(c_clean):
        return S3A_ID["HEDGE_CONCESSION"]
    if _CAUSAL_LEAD_RE.search(c_clean):
        return S3A_ID["CAUSAL_INFERENCE"]
    if item_kind in (1, 2) or _ENUM_ADD_LEAD_RE.search(c_clean):
        return S3A_ID["ENUMERATION_STEP"]
    if _META_SIGNPOST_RE.search(c_clean):
        return S3A_ID["META_SIGNPOST"]
    if _EXEMPLAR_ANY_RE.search(c_clean):
        return S3A_ID["EVIDENCE_EXAMPLE"]
    if preceded_by_colon or _ELAB_DEF_ANY_RE.search(c_clean):
        return S3A_ID["ELABORATION_DEFINITION"]
    if _CAUSAL_ANY_RE.search(c_clean):
        return S3A_ID["CAUSAL_INFERENCE"]
    if _CONTRAST_ANY_RE.search(c_clean):
        return S3A_ID["CONTRAST_REBUTTAL"]
    if len(_HEDGE_ANY_RE.findall(c_clean)) >= 1:
        return S3A_ID["HEDGE_CONCESSION"]
    if len(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", c_clean)) >= 2:
        return S3A_ID["EVIDENCE_EXAMPLE"]

    if sent_idx == total_sents - 1 and total_sents >= 4 and clause_idx_in_sent == 0:
        if re.search(r"\b(?:together|balance|ultimately|both|remains|future|key\s+takeaway)\b", c_clean, flags=re.I):
            return S3A_ID["SYNTHESIS_CODA"]

    if clause_idx_in_sent > 0:
        return S3A_ID["ELABORATION_DEFINITION"]
    return S3A_ID["CLAIM_THESIS"]


def parse_hierarchical_passage(text: Any) -> ParsedPassage:
    """
    Single-pass deterministic multi-scale structural/rhetorical parser (`< 0.4 ms` per passage).
    Handles `None`, `NaN`, `""`, single-word, 1-sentence, and complex markdown inputs safely.
    """
    if _is_missing_text(text):
        return ParsedPassage(
            is_empty=True,
            raw_sentences=[],
            para_indices=np.zeros(0, dtype=np.int32),
            item_kinds=np.zeros(0, dtype=np.int8),
            sent_word_states=[np.array([S1_BOS, S1_EOS], dtype=np.int16)],
            macro_states=np.zeros(0, dtype=np.int16),
            arg_states=np.zeros(0, dtype=np.int16),
            arg_sent_indices=np.zeros(0, dtype=np.int32),
        )

    s_norm = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    raw_paras = [p for p in re.split(r"\n\s*\n+", s_norm) if p.strip()]

    raw_sents: List[str] = []
    para_ids: List[int] = []
    kinds: List[int] = []

    for p_idx, para in enumerate(raw_paras):
        lines = [ln for ln in para.split("\n") if ln.strip()]
        prose_buf: List[str] = []

        def _flush_prose() -> None:
            if not prose_buf:
                return
            joined = " ".join(prose_buf)
            prose_buf.clear()
            for st in _split_prose_line_into_sentences(joined):
                raw_sents.append(st)
                para_ids.append(p_idx)
                kinds.append(0)

        for ln in lines:
            if _HEADER_LINE_RE.match(ln):
                _flush_prose()
                raw_sents.append(ln.strip())
                para_ids.append(p_idx)
                kinds.append(3)
            elif _BULLET_LINE_RE.match(ln):
                _flush_prose()
                for st_i, st in enumerate(_split_prose_line_into_sentences(ln)):
                    raw_sents.append(st)
                    para_ids.append(p_idx)
                    kinds.append(1 if st_i == 0 else 0)
            elif _NUM_LINE_RE.match(ln):
                _flush_prose()
                for st_i, st in enumerate(_split_prose_line_into_sentences(ln)):
                    raw_sents.append(st)
                    para_ids.append(p_idx)
                    kinds.append(2 if st_i == 0 else 0)
            else:
                prose_buf.append(ln.strip())
        _flush_prose()

    if not raw_sents:
        return ParsedPassage(
            is_empty=True,
            raw_sentences=[],
            para_indices=np.zeros(0, dtype=np.int32),
            item_kinds=np.zeros(0, dtype=np.int8),
            sent_word_states=[np.array([S1_BOS, S1_EOS], dtype=np.int16)],
            macro_states=np.zeros(0, dtype=np.int16),
            arg_states=np.zeros(0, dtype=np.int16),
            arg_sent_indices=np.zeros(0, dtype=np.int32),
        )

    M = len(raw_sents)
    sent_w_states: List[np.ndarray] = []
    macro_st = np.empty(M, dtype=np.int16)
    arg_list: List[int] = []
    arg_sidx: List[int] = []

    for s_idx, (s_str, ik) in enumerate(zip(raw_sents, kinds)):
        ws, wcnt = _encode_sentence_scale1(s_str)
        sent_w_states.append(ws)
        macro_st[s_idx] = _classify_scale2_macro_sentence(s_str, ik, ws, wcnt, s_idx, M)

        # Clause-level rhetorical segmentation for Scale 3A
        raw_clauses: List[Tuple[str, bool]] = []
        last_end = 0
        prev_colon = False
        for cm in _CLAUSE_SPLIT_RE.finditer(s_str):
            seg = s_str[last_end : cm.start()].strip()
            has_colon_sep = ":" in cm.group()
            if seg:
                raw_clauses.append((seg, prev_colon))
                prev_colon = has_colon_sep
            last_end = cm.end()
        tail_seg = s_str[last_end:].strip()
        if tail_seg:
            raw_clauses.append((tail_seg, prev_colon))

        # Merge ultra-short (< 3 words) orphan fragments into neighbor so every unit is a full discourse move
        merged_clauses: List[Tuple[str, bool]] = []
        for seg, p_col in raw_clauses:
            n_w_seg = len(re.findall(r"[A-Za-z0-9]+", seg))
            if merged_clauses and n_w_seg < 3 and not seg.endswith(("?", "!")):
                prev_s, prev_c = merged_clauses[-1]
                merged_clauses[-1] = (prev_s + ", " + seg, prev_c)
            else:
                merged_clauses.append((seg, p_col))

        if not merged_clauses:
            merged_clauses = [(s_str, False)]

        for c_loc_i, (c_seg, p_col) in enumerate(merged_clauses):
            mv = _classify_scale3a_clause_move(c_seg, ik if c_loc_i == 0 else 0, c_loc_i, s_idx, M, p_col)
            arg_list.append(mv)
            arg_sidx.append(s_idx)

    return ParsedPassage(
        is_empty=False,
        raw_sentences=raw_sents,
        para_indices=np.asarray(para_ids, dtype=np.int32),
        item_kinds=np.asarray(kinds, dtype=np.int8),
        sent_word_states=sent_w_states,
        macro_states=macro_st,
        arg_states=np.asarray(arg_list, dtype=np.int16),
        arg_sent_indices=np.asarray(arg_sidx, dtype=np.int32),
    )


def parse_passage_batch(texts: Sequence[Any]) -> List[ParsedPassage]:
    return [parse_hierarchical_passage(t) for t in texts]


# ---------------------------------------------------------------------------
# Shared Information-Theoretic, Absorbing & Spectral Helpers
# ---------------------------------------------------------------------------


def _freeman_tukey_rates(counts: np.ndarray, total: float, n_cells: int) -> np.ndarray:
    denom = max(float(total), 0.0) + 0.25 * float(n_cells)
    c = np.asarray(counts, dtype=np.float64)
    return np.sqrt((c + 0.25) / denom) + np.sqrt((c + 0.75) / denom)


def _stationary_dist(P: np.ndarray, n_iter: int = 120) -> np.ndarray:
    K = P.shape[0]
    pi = np.full(K, 1.0 / float(K), dtype=np.float64)
    for _ in range(n_iter):
        nxt = pi @ P
        if float(np.max(np.abs(nxt - pi))) < 1e-11:
            pi = nxt
            break
        pi = nxt
    s = float(np.sum(pi))
    return pi / s if s > 1e-12 else np.full(K, 1.0 / float(K), dtype=np.float64)


def _fill_singular_mixing_gap(P: np.ndarray, pi: np.ndarray) -> float:
    """
    Fill (1991) non-reversible singular-value spectral gap `1 - sigma_2(D_pi^{1/2} P D_pi^{-1/2})`.
    Unlike raw non-symmetric `eigvals`, `svdvals` is 1-Lipschitz everywhere (`< 1e-14` stable!).
    """
    K = P.shape[0]
    if K <= 1:
        return 1.0
    pi_s = np.maximum(np.asarray(pi, dtype=np.float64), 1e-10)
    pi_s = pi_s / np.sum(pi_s)
    M = (np.sqrt(pi_s)[:, None] * P) / np.sqrt(pi_s)[None, :]
    sv = svdvals(M)
    if len(sv) < 2:
        return 1.0
    return float(np.clip(1.0 - float(sv[1]), 0.0, 1.0))


def _js_divergence_1d(p: np.ndarray, q: np.ndarray) -> float:
    p_s = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q_s = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p_s /= np.sum(p_s)
    q_s /= np.sum(q_s)
    m = 0.5 * (p_s + q_s)
    kl_p = float(np.sum(p_s * np.log(p_s / m)))
    kl_q = float(np.sum(q_s * np.log(q_s / m)))
    return max(0.0, 0.5 * (kl_p + kl_q))


def _run_length_stats(seq: np.ndarray, bins: Tuple[int, ...] = (1, 2, 3, 5, 8, 9999)) -> Tuple[float, float, float, float, float]:
    """Returns `(mean_dwell, std_dwell, log1p_max_dwell, fano_var_over_mean, shannon_entropy)`."""
    n = len(seq)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    runs: List[int] = []
    cur = 1
    for i in range(1, n):
        if int(seq[i]) == int(seq[i - 1]):
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    ra = np.asarray(runs, dtype=np.float64)
    mu = float(np.mean(ra))
    sd = float(np.std(ra))
    mx = float(np.log1p(np.max(ra)))
    fano = float((sd * sd) / max(mu, 1e-6))
    hist = np.zeros(len(bins), dtype=np.float64)
    for r_len in runs:
        for bi, bmax in enumerate(bins):
            if r_len <= bmax:
                hist[bi] += 1.0
                break
    p = hist / max(float(np.sum(hist)), 1.0)
    pos = p[p > 0]
    ent = float(-np.sum(pos * np.log(pos)))
    return mu, sd, mx, fano, ent


def apply_bessel_fwl_within_groups(X: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    """
    Bessel-corrected & finite-population completeness-shrunk within-cluster centering:
    `sqrt((m/(m-1)) * ((min(m, 18)-1)/17)) * (X_i - mean_G(X))`, `0.0` on `m=1` singletons.
    """
    Xf = np.asarray(X, dtype=np.float32)
    out = np.zeros_like(Xf, dtype=np.float32)
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m >= 2:
            comp = float(min(m, 18) - 1) / 17.0
            scale = np.float32(math.sqrt((float(m) / float(m - 1)) * comp))
            blk = Xf[idx]
            out[idx] = scale * (blk - np.mean(blk, axis=0, keepdims=True))
    return out


# ---------------------------------------------------------------------------
# 2. Scale 1 — Intra-Sentence Word-Class & Boundary Absorbing Pseudo-Markov
# ---------------------------------------------------------------------------


def extract_scale1_static_features_one(parsed: ParsedPassage) -> np.ndarray:
    """
    Extracts `168-D` deterministic topic-blind Scale-1 Intra-Sentence Word-Class & Absorbing-Boundary
    Pseudo-Markov feature vector for a single passage:
      - `[0..48]`   (49): 7x7 Macro-group 1st-order `P^(1)` Freeman-Tukey transition rates
      - `[49..97]`  (49): 7x7 Macro-group Lag-2 skip `P^(Delta=2)` Freeman-Tukey transition rates
      - `[98..125]` (28): 28 Fine word-state Freeman-Tukey occupancies
      - `[126..137]`(12): `<BOS_SENT>` sentence-opening transition rates into 12 grammatical classes
      - `[138..145]` (8): Pre-`<EOS_SENT>` sentence-closing word-class probabilities
      - `[146..157]`(12): Exact Absorbing Fundamental Matrix `F = (I - Q)^(-1)` hitting & dwell times
      - `[158..167]`(10): Entropy rate, Lag-2 non-Markovity excess, and Directional Time-Asymmetry
                          `D_KL(J_fwd || J_rev)` + net syntactic probability currents.
    """
    out = np.zeros(168, dtype=np.float32)
    if parsed.is_empty or not parsed.sent_word_states:
        return out

    K = N_SCALE1_STATES  # 28
    G = N_S1_MACRO       # 7
    n1_fine = np.zeros((K, K), dtype=np.float64)
    n2_mac = np.zeros((G, G), dtype=np.float64)
    n1_mac = np.zeros((G, G), dtype=np.float64)
    occ_fine = np.zeros(K, dtype=np.float64)

    sent_inner_lens: List[int] = []
    early_hedge_hits = 0
    dash_colon_sents = 0

    for ws in parsed.sent_word_states:
        st = np.asarray(ws, dtype=np.int64)
        T = len(st)
        if T < 2:
            continue
        inner_L = max(T - 2, 0)
        sent_inner_lens.append(inner_L)
        occ_fine += np.bincount(st, minlength=K)
        np.add.at(n1_fine, (st[:-1], st[1:]), 1.0)

        mac = S1_TO_MACRO[st]
        np.add.at(n1_mac, (mac[:-1], mac[1:]), 1.0)
        if T >= 3:
            np.add.at(n2_mac, (mac[:-2], mac[2:]), 1.0)

        if inner_L > 0:
            first_4 = st[1 : min(T - 1, 5)]
            if np.any((first_4 == S1_ID["DISCOURSE_CONN"]) | (first_4 == S1_ID["EPISTEMIC_HEDGE_FOC"])):
                early_hedge_hits += 1
            if np.any(st == S1_ID["CLAUSE_DASH_COLON_SEMI"]):
                dash_colon_sents += 1

    tot_t1 = float(np.sum(n1_fine))
    tot_t2 = float(np.sum(n2_mac))
    tot_occ = float(np.sum(occ_fine))
    if tot_t1 <= 0.0:
        return out

    out[0:49] = _freeman_tukey_rates(n1_mac, tot_t1, G * G).ravel().astype(np.float32)
    out[49:98] = _freeman_tukey_rates(n2_mac, tot_t2, G * G).ravel().astype(np.float32)
    out[98:126] = _freeman_tukey_rates(occ_fine, tot_occ, K).astype(np.float32)

    # Opening <BOS_SENT> -> first token preferences (12 key syntactic openers)
    bos_targets = [
        S1_ID["DET_ART"], S1_ID["PREP_RELATIONAL"], S1_ID["PRON_PERS_POSS"], S1_ID["PRON_DEM_IT_THERE"],
        S1_ID["REL_WH_SUBORD"], S1_ID["CONJ_COORD"], S1_ID["DISCOURSE_CONN"], S1_ID["EPISTEMIC_HEDGE_FOC"],
        S1_ID["MORPH_PART_ING"], S1_ID["MORPH_ADV_LY"], S1_ID["STEM_SHORT_1_5"], S1_ID["STEM_LONG_6PLUS"],
    ]
    bos_row = n1_fine[S1_BOS, bos_targets]
    bos_tot = max(float(np.sum(n1_fine[S1_BOS])), 1.0)
    out[126:138] = ((bos_row + 0.15) / (bos_tot + 0.15 * 12.0)).astype(np.float32)

    # Pre-<EOS_SENT> closing word-class profile (8 key closers)
    eos_sources = [
        S1_ID["MORPH_NOMINAL"], S1_ID["MORPH_ADJECTIVAL"], S1_ID["MORPH_PAST_ED"], S1_ID["MORPH_PART_ING"],
        S1_ID["MORPH_VERBAL_PLUR"], S1_ID["STEM_SHORT_1_5"], S1_ID["STEM_LONG_6PLUS"], S1_ID["PAREN_QUOTE_BRACKET"],
    ]
    eos_col = n1_fine[eos_sources, S1_EOS]
    eos_tot = max(float(np.sum(n1_fine[:, S1_EOS])), 1.0)
    out[138:146] = ((eos_col + 0.15) / (eos_tot + 0.15 * 8.0)).astype(np.float32)

    # Exact Absorbing Fundamental Matrix F = (I - Q)^(-1) over transient states 0..26 (27 = EOS_SENT absorbing)
    # Add tiny Laplace smoothing + absorbing floor so (I - Q) is strictly diagonally dominant!
    n_trans = K - 1  # 27
    sm_counts = n1_fine[:n_trans, :].copy() + 0.04
    sm_counts[:, S1_EOS] += 0.08  # guarantees spectral radius rho(Q) < 1 strictly
    P_abs = sm_counts / np.sum(sm_counts, axis=1, keepdims=True)
    Q_sub = P_abs[:, :n_trans]
    I_minus_Q = np.eye(n_trans, dtype=np.float64) - Q_sub
    tau_eos = np.maximum(solve(I_minus_Q, np.ones(n_trans, dtype=np.float64)), 1.0)
    t_bos = max(float(tau_eos[S1_BOS]), 1.0)

    def _hitting_time_from_bos(abs_set: Sequence[int]) -> float:
        keep = np.array([i for i in range(n_trans) if i not in abs_set], dtype=np.int64)
        Q_k = P_abs[np.ix_(keep, keep)]
        t_k = solve(np.eye(len(keep), dtype=np.float64) - Q_k, np.ones(len(keep), dtype=np.float64))
        return max(float(t_k[0]), 1.0)  # index 0 in keep is always S1_BOS (0)

    hit_clause = _hitting_time_from_bos((S1_ID["CLAUSE_COMMA"], S1_ID["CLAUSE_DASH_COLON_SEMI"]))
    hit_hedge = _hitting_time_from_bos((S1_ID["DISCOURSE_CONN"], S1_ID["EPISTEMIC_HEDGE_FOC"]))
    hit_verb = _hitting_time_from_bos((S1_ID["AUX_COPULA_HAVE_DO"], S1_ID["MODAL_VERB"], S1_ID["MORPH_PAST_ED"]))

    la = np.asarray(sent_inner_lens, dtype=np.float64) if sent_inner_lens else np.zeros(1, dtype=np.float64)
    l_mu = float(np.mean(la))
    l_sd = float(np.std(la))
    n_s = max(len(parsed.sent_word_states), 1)

    out[146] = float(np.log1p(t_bos))
    out[147] = float(tau_eos[S1_ID["CLAUSE_COMMA"]] / t_bos)
    out[148] = float(tau_eos[S1_ID["CLAUSE_DASH_COLON_SEMI"]] / t_bos)
    out[149] = float(tau_eos[S1_ID["EPISTEMIC_HEDGE_FOC"]] / t_bos)
    out[150] = float(tau_eos[S1_ID["REL_WH_SUBORD"]] / t_bos)
    out[151] = float(np.log1p(hit_clause))
    out[152] = float(hit_clause / t_bos)
    out[153] = float(hit_hedge / t_bos)
    out[154] = float(hit_verb / t_bos)
    out[155] = float(l_sd / max(l_mu, 1.0))
    out[156] = float(early_hedge_hits) / float(n_s)
    out[157] = float(dash_colon_sents) / float(n_s)

    # Entropy rate, Lag-2 skip non-Markovity excess, and Directional Time-Asymmetry D_KL(J_fwd || J_rev)
    P1_mac = (n1_mac + 0.15) / (np.sum(n1_mac, axis=1, keepdims=True) + 0.15 * G)
    pi_mac = (np.sum(n1_mac, axis=1) + 0.15) / (tot_t1 + 0.15 * G)
    H1_mac = float(-np.sum(pi_mac[:, None] * P1_mac * np.log(np.clip(P1_mac, 1e-12, 1.0))))

    P2_mac = (n2_mac + 0.15) / (np.sum(n2_mac, axis=1, keepdims=True) + 0.15 * G)
    H2_mac = float(-np.sum(pi_mac[:, None] * P2_mac * np.log(np.clip(P2_mac, 1e-12, 1.0))))
    P1_sq = P1_mac @ P1_mac
    non_markov_frob = float(np.linalg.norm(P2_mac - P1_sq, ord="fro"))
    non_markov_kl = float(
        np.sum(pi_mac[:, None] * P2_mac * np.log(np.clip(P2_mac, 1e-12, 1.0) / np.clip(P1_sq, 1e-12, 1.0)))
    )

    # Time-reversed sentence flux swaps BOS_SENT (0) <-> EOS_SENT (27) and transposes transitions!
    rev_perm = np.arange(K, dtype=np.int64)
    rev_perm[S1_BOS] = S1_EOS
    rev_perm[S1_EOS] = S1_BOS
    n1_rev = n1_fine.T[np.ix_(rev_perm, rev_perm)]

    J_fwd = (n1_fine + 0.03) / (tot_t1 + 0.03 * K * K)
    J_rev = (n1_rev + 0.03) / (tot_t1 + 0.03 * K * K)
    dkl_fine_arrow = float(np.sum(J_fwd * np.log(J_fwd / J_rev)))

    J_mac_f = (n1_mac + 0.08) / (tot_t1 + 0.08 * G * G)
    J_mac_r = (n1_mac.T + 0.08) / (tot_t1 + 0.08 * G * G)
    dkl_mac_arrow = float(np.sum(J_mac_f * np.log(J_mac_f / J_mac_r)))

    out[158] = H1_mac
    out[159] = H2_mac
    out[160] = non_markov_frob
    out[161] = max(0.0, non_markov_kl)
    out[162] = max(0.0, dkl_fine_arrow)
    out[163] = max(0.0, dkl_mac_arrow)
    out[164] = _fill_singular_mixing_gap(P1_mac, pi_mac)
    # Net directional probability currents across major syntactic interfaces
    out[165] = float(J_mac_f[1, 6] - J_mac_f[6, 1])  # DET_PREP -> CONTENT minus CONTENT -> DET_PREP
    out[166] = float(J_mac_f[4, 5] - J_mac_f[5, 4])  # DISCOURSE_HEDGE -> PUNCT minus PUNCT -> DISCOURSE_HEDGE
    out[167] = float(J_mac_f[2, 3] - J_mac_f[3, 2])  # PRON_REL -> AUX_MODAL minus AUX_MODAL -> PRON_REL

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _pack_scale1_counts_batch(parsed_seq: Sequence[ParsedPassage]) -> Dict[str, Any]:
    """Packs parameter-free single-passage Scale-1 transition counts into compact arrays (`0` corpus stats)."""
    N = len(parsed_seq)
    K = N_SCALE1_STATES  # 28
    G = N_S1_MACRO       # 7
    K2 = K * K           # 784
    c1 = np.zeros((N, K2), dtype=np.float32)
    c2 = np.zeros((N, K2), dtype=np.float32)
    occ = np.zeros((N, K), dtype=np.float32)
    nt1 = np.zeros(N, dtype=np.float32)
    nt2 = np.zeros(N, dtype=np.float32)

    rows_m2: List[np.ndarray] = []
    cols_m2: List[np.ndarray] = []
    vals_m2: List[np.ndarray] = []

    for i, parsed in enumerate(parsed_seq):
        m2_idx_list: List[np.ndarray] = []
        for ws in parsed.sent_word_states:
            st = np.asarray(ws, dtype=np.int64)
            T = len(st)
            if T >= 2:
                occ[i] += np.bincount(st, minlength=K)
                idx1 = st[:-1] * K + st[1:]
                c1[i] += np.bincount(idx1, minlength=K2)
                nt1[i] += float(T - 1)
            if T >= 3:
                idx2 = st[:-2] * K + st[2:]
                c2[i] += np.bincount(idx2, minlength=K2)
                nt2[i] += float(T - 2)
                m_prev2 = S1_TO_MACRO[st[:-2]]
                m2_idx_list.append(m_prev2 * K2 + st[1:-1] * K + st[2:])
        if m2_idx_list:
            all_m2 = np.concatenate(m2_idx_list)
            u_cols, u_cnts = np.unique(all_m2, return_counts=True)
            rows_m2.append(np.full(len(u_cols), i, dtype=np.int32))
            cols_m2.append(u_cols.astype(np.int32))
            vals_m2.append(u_cnts.astype(np.float32))

    if rows_m2:
        cmac2 = sparse.csr_matrix(
            (np.concatenate(vals_m2), (np.concatenate(rows_m2), np.concatenate(cols_m2))),
            shape=(N, G * K2),
            dtype=np.float32,
        )
    else:
        cmac2 = sparse.csr_matrix((N, G * K2), dtype=np.float32)
    cmac2.sort_indices()
    return {"c1": c1, "c2": c2, "cmac2": cmac2, "occ": occ, "nt1": nt1, "nt2": nt2}


def _slice_packed_dict(packed: Dict[str, Any], idx: np.ndarray) -> Dict[str, Any]:
    return {k: v[idx] for k, v in packed.items()}


class Scale1IntraSentencePseudoMarkov:
    """
    Scale 1 — Intra-Sentence Word-Class & Absorbing-Boundary Pseudo-Markov Chain (`K_w = 28` states).
    Fits 18 per-class Dirichlet-smoothed 1st-order `P_c^(1)`, Lag-2 skip `P_c^(Delta=2)`, and
    macro-conditioned 2nd-order `P_c^(2)(w_t | macro(w_{t-2}), w_{t-1})` kernels plus a calibrated
    generative-LLR + Ledoit-Wolf dual-stream discriminant (`abs_head` + Bessel-FWL `ctx_head`).
    """

    n_states: int = N_SCALE1_STATES
    state_names: Tuple[str, ...] = SCALE1_WORD_STATE_NAMES

    def __init__(
        self,
        n_classes: int = 18,
        kappa1: float = 16.0,
        kappa2_skip: float = 14.0,
        kappa2_mac: float = 12.0,
        mac2_interp: float = 0.50,
        bg_prior: float = 1.5,
        length_alpha: float = 0.72,
    ) -> None:
        self.n_classes = int(n_classes)
        self.kappa1 = float(kappa1)
        self.kappa2_skip = float(kappa2_skip)
        self.kappa2_mac = float(kappa2_mac)
        self.mac2_interp = float(mac2_interp)
        self.bg_prior = float(bg_prior)
        self.length_alpha = float(length_alpha)
        self.head_ = DualStreamSingletonSafeClassifier(n_classes=n_classes, shrinkage=0.18, qda_weight=0.12)
        self.gen_cal_ = _DirectGenerativeLLRCalibrator(n_classes=n_classes)
        self.is_fitted_: bool = False

    def encode_sentences(self, text: Any) -> List[np.ndarray]:
        return parse_hierarchical_passage(text).sent_word_states

    def encode(self, text: Any) -> np.ndarray:
        sents = self.encode_sentences(text)
        return np.concatenate(sents) if sents else np.array([S1_BOS, S1_EOS], dtype=np.int16)

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def _kernels_from_counts(
        self,
        n1_c: np.ndarray,
        n2_c: np.ndarray,
        nmac2_c: np.ndarray,
        occ_c: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eps = 1e-12
        pi0 = (occ_c.sum(axis=0) + 0.5) / (occ_c.sum() + 0.5 * self.n_states)

        n1_0 = n1_c.sum(axis=0)
        P0_1 = (n1_0 + self.bg_prior * pi0[None, :]) / np.maximum(
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior, eps
        )
        Pc_1 = (n1_c + self.kappa1 * P0_1[None, :, :]) / np.maximum(
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1, eps
        )
        lr1 = np.log(np.clip(Pc_1, eps, 1.0)) - np.log(np.clip(P0_1[None, :, :], eps, 1.0))

        n2_0 = n2_c.sum(axis=0)
        P0_2 = (n2_0 + self.bg_prior * pi0[None, :]) / np.maximum(
            n2_0.sum(axis=-1, keepdims=True) + self.bg_prior, eps
        )
        Pc_2 = (n2_c + self.kappa2_skip * P0_2[None, :, :]) / np.maximum(
            n2_c.sum(axis=-1, keepdims=True) + self.kappa2_skip, eps
        )
        lr2 = np.log(np.clip(Pc_2, eps, 1.0)) - np.log(np.clip(P0_2[None, :, :], eps, 1.0))

        # 2nd-order macro-conditioned transitions P_c(w_t | macro(w_{t-2}), w_{t-1}) with multiplicative tilt backoff
        nm_0 = nmac2_c.sum(axis=0)  # (G, K, K)
        bg_m = 2.0 * self.bg_prior
        P0_m_pure = (nm_0 + bg_m * P0_1[None, :, :]) / np.maximum(
            nm_0.sum(axis=-1, keepdims=True) + bg_m, eps
        )
        tilt_m = np.clip(P0_m_pure, eps, 1.0) / np.clip(P0_1[None, :, :], eps, 1.0)
        lam = self.mac2_interp
        P0_m = (1.0 - lam) * P0_1[None, :, :] + lam * P0_m_pure

        base_cm = Pc_1[:, None, :, :] * tilt_m[None, :, :, :]
        base_cm /= np.maximum(base_cm.sum(axis=-1, keepdims=True), eps)
        Pc_m_pure = (nmac2_c + self.kappa2_mac * base_cm) / np.maximum(
            nmac2_c.sum(axis=-1, keepdims=True) + self.kappa2_mac, eps
        )
        Pc_m = (1.0 - lam) * Pc_1[:, None, :, :] + lam * Pc_m_pure
        lr_mac2 = np.log(np.clip(Pc_m, eps, 1.0)) - np.log(np.clip(P0_m[None, :, :, :], eps, 1.0))
        return lr1, lr2, lr_mac2, Pc_1, P0_1

    def _score_llr_packed(
        self,
        pk: Dict[str, Any],
        lr1: np.ndarray,
        lr2: np.ndarray,
        lr_mac2: np.ndarray,
    ) -> np.ndarray:
        c1 = pk["c1"].astype(np.float64, copy=False)
        c2 = pk["c2"].astype(np.float64, copy=False)
        cmac2: sparse.csr_matrix = pk["cmac2"]
        nt1 = pk["nt1"].astype(np.float64, copy=False)
        nt2 = pk["nt2"].astype(np.float64, copy=False)
        N = len(nt1)
        C = self.n_classes
        out = np.zeros((N, 3 * C), dtype=np.float32)
        if N == 0:
            return out

        s1 = np.einsum("nd,cd->nc", c1, lr1.reshape(C, -1))
        s1 -= np.mean(s1, axis=1, keepdims=True)
        m1 = nt1 > 0.0
        if np.any(m1):
            out[m1, :C] = (s1[m1] / (nt1[m1, None] ** self.length_alpha)).astype(np.float32)

        s2 = np.einsum("nd,cd->nc", c2, lr2.reshape(C, -1))
        s2 -= np.mean(s2, axis=1, keepdims=True)
        sm2 = np.asarray(cmac2 @ lr_mac2.reshape(C, -1).T, dtype=np.float64)
        sm2 -= np.mean(sm2, axis=1, keepdims=True)
        m2 = nt2 > 0.0
        if np.any(m2):
            denom2 = nt2[m2, None] ** self.length_alpha
            out[m2, C : 2 * C] = (s2[m2] / denom2).astype(np.float32)
            out[m2, 2 * C : 3 * C] = (sm2[m2] / denom2).astype(np.float32)
        return out

    @staticmethod
    def _class_totals_from_packed(pk: Dict[str, Any], y: np.ndarray, C: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        K = N_SCALE1_STATES
        G = N_S1_MACRO
        Y_oh = np.zeros((C, len(y)), dtype=np.float64)
        Y_oh[y, np.arange(len(y))] = 1.0
        n1_tot = (Y_oh @ pk["c1"].astype(np.float64, copy=False)).reshape(C, K, K)
        n2_tot = (Y_oh @ pk["c2"].astype(np.float64, copy=False)).reshape(C, K, K)
        Y_sp = sparse.csr_matrix(Y_oh, dtype=np.float32)
        nmac2_tot = (Y_sp @ pk["cmac2"]).toarray().astype(np.float64).reshape(C, G, K, K)
        occ_tot = (Y_oh @ pk["occ"].astype(np.float64, copy=False)).reshape(C, K)
        return n1_tot, n2_tot, nmac2_tot, occ_tot

    def fit_and_extract_oof(
        self,
        parsed_tr: Sequence[ParsedPassage],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        static_tr: Optional[np.ndarray] = None,
        packed_tr: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.asarray(y_tr, dtype=np.int64)
        N = len(y)
        C = self.n_classes

        X_stat = (
            static_tr
            if static_tr is not None
            else np.vstack([extract_scale1_static_features_one(p) for p in parsed_tr])
        )
        pk_tr = packed_tr if packed_tr is not None else _pack_scale1_counts_batch(parsed_tr)
        n1_tot, n2_tot, nmac2_tot, occ_tot = self._class_totals_from_packed(pk_tr, y, C)

        self.trans1_counts_ = n1_tot
        self.trans2_skip_counts_ = n2_tot
        self.trans2_mac_counts_ = nmac2_tot
        self.state_counts_ = occ_tot
        self.lr1_, self.lr2_, self.lr_mac2_, self.Pc_1_, self.P0_1_ = self._kernels_from_counts(
            n1_tot, n2_tot, nmac2_tot, occ_tot
        )

        # Leak-free inner 5-fold prompt-grouped OOF count subtraction for generative LLRs
        pids = np.asarray(prompt_ids_tr, dtype=object)
        oof_llr = np.zeros((N, 3 * C), dtype=np.float32)
        if len(np.unique(pids)) >= 3 and N >= 2 * C:
            for _, iva in inner_prompt_folds(pids, n_splits=5):
                pk_va = _slice_packed_dict(pk_tr, iva)
                f_n1, f_n2, f_nm2, f_occ = self._class_totals_from_packed(pk_va, y[iva], C)
                lr1_f, lr2_f, lrm2_f, _, _ = self._kernels_from_counts(
                    n1_tot - f_n1, n2_tot - f_n2, nmac2_tot - f_nm2, occ_tot - f_occ
                )
                oof_llr[iva] = self._score_llr_packed(pk_va, lr1_f, lr2_f, lrm2_f)
        else:
            oof_llr = self._score_llr_packed(pk_tr, self.lr1_, self.lr2_, self.lr_mac2_)

        X_abs = np.hstack([X_stat, oof_llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_tr)
        oof_disc_lp = self.head_.fit_with_oof(X_abs, X_ctx, y, groups_tr, pids)
        oof_lp = self.gen_cal_.fit_and_blend_oof(oof_llr, oof_disc_lp, y)
        self.is_fitted_ = True
        return oof_lp, X_abs, X_ctx

    def transform_and_score(
        self,
        parsed_ev: Sequence[ParsedPassage],
        groups_ev: Sequence[Sequence[int]],
        static_ev: Optional[np.ndarray] = None,
        packed_ev: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Scale1IntraSentencePseudoMarkov must be fitted before transform_and_score.")
        n_ev = len(static_ev) if static_ev is not None else len(parsed_ev)
        if n_ev == 0:
            return (
                np.zeros((0, self.n_classes), dtype=np.float64),
                np.zeros((0, 168 + 3 * self.n_classes), dtype=np.float32),
                np.zeros((0, 168 + 3 * self.n_classes), dtype=np.float32),
            )
        X_stat = (
            static_ev
            if static_ev is not None
            else np.vstack([extract_scale1_static_features_one(p) for p in parsed_ev])
        )
        pk_ev = packed_ev if packed_ev is not None else _pack_scale1_counts_batch(parsed_ev)
        llr = self._score_llr_packed(pk_ev, self.lr1_, self.lr2_, self.lr_mac2_)
        X_abs = np.hstack([X_stat, llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_ev)
        disc_lp = self.head_.predict_log_proba(X_abs, X_ctx, groups_ev)
        lp = self.gen_cal_.blend_eval(llr, disc_lp)
        return lp, X_abs, X_ctx


# ---------------------------------------------------------------------------
# 3. Scale 2 — Full-Text Macro-Path Non-Homogeneous Pseudo-Markov
# ---------------------------------------------------------------------------


def extract_scale2_static_features_one(parsed: ParsedPassage) -> np.ndarray:
    """
    Extracts `132-D` deterministic topic-blind Scale-2 Full-Text Non-Homogeneous Macro-Path
    & Semi-Markov Dwell feature vector:
      - `[0..11]`   (12): 12 Macro sentence-role Freeman-Tukey occupancies
      - `[12..23]`  (12): Opening sentence role `<BOS_DOC> -> z_1` (decayed over z_1, z_2)
      - `[24..35]`  (12): Closing sentence role `z_M -> <EOS_DOC>` (decayed over z_M, z_{M-1})
      - `[36..51]`  (16): Early-third (`u <= 1/3`) 4x4 Super-Regime transition kernel `P_early`
      - `[52..67]`  (16): Mid-third (`1/3 < u <= 2/3`) 4x4 Super-Regime transition kernel `P_mid`
      - `[68..83]`  (16): Late-third (`u > 2/3`) 4x4 Super-Regime transition kernel `P_late`
      - `[84..99]`  (16): Full-passage homogeneous 4x4 Super-Regime Freeman-Tukey transitions
      - `[100..115]`(16): Non-homogeneous early/mid/late drift & stationary-vs-transient relaxation
      - `[116..131]`(16): Semi-Markov run-length / holding-time excess & paragraph reset cadence
    """
    out = np.zeros(132, dtype=np.float32)
    ms = np.asarray(parsed.macro_states, dtype=np.int64)
    M = len(ms)
    if parsed.is_empty or M == 0:
        return out

    Km = N_SCALE2_STATES  # 12
    Gs = N_S2_SUPER       # 4
    occ = np.bincount(ms, minlength=Km).astype(np.float64)
    out[0:12] = _freeman_tukey_rates(occ, float(M), Km).astype(np.float32)

    # Opening & closing macro states
    out[12 + int(ms[0])] += 1.0
    if M >= 2:
        out[12 + int(ms[1])] += 0.45
    out[24 + int(ms[-1])] += 1.0
    if M >= 2:
        out[24 + int(ms[-2])] += 0.45

    sup = S2_TO_SUPER[ms]
    c_zone = np.zeros((3, Gs, Gs), dtype=np.float64)
    c_hom = np.zeros((Gs, Gs), dtype=np.float64)
    for t in range(1, M):
        u_pos = float(t) / float(max(M - 1, 1))
        z_id = 0 if u_pos <= (1.0 / 3.0 + 1e-9) else (1 if u_pos <= (2.0 / 3.0 + 1e-9) else 2)
        u_s, v_s = int(sup[t - 1]), int(sup[t])
        c_zone[z_id, u_s, v_s] += 1.0
        c_hom[u_s, v_s] += 1.0

    P_zones = np.zeros((3, Gs, Gs), dtype=np.float64)
    for z_id in range(3):
        P_zones[z_id] = (c_zone[z_id] + 0.25) / (np.sum(c_zone[z_id], axis=1, keepdims=True) + 0.25 * Gs)
        out[36 + 16 * z_id : 36 + 16 * (z_id + 1)] = P_zones[z_id].ravel().astype(np.float32)

    out[84:100] = _freeman_tukey_rates(c_hom, float(max(M - 1, 0)), Gs * Gs).ravel().astype(np.float32)

    # Early / Mid / Late occupancy distributions & stationary-vs-transient drift
    b1 = max(1, M // 3)
    b2 = max(b1 + 1, (2 * M) // 3) if M >= 3 else M
    p_early = (np.bincount(sup[:b1], minlength=Gs) + 0.25) / (float(b1) + 0.25 * Gs)
    p_mid = (
        (np.bincount(sup[b1:b2], minlength=Gs) + 0.25) / (float(max(b2 - b1, 1)) + 0.25 * Gs)
        if b2 > b1
        else p_early.copy()
    )
    p_late = (
        (np.bincount(sup[b2:], minlength=Gs) + 0.25) / (float(max(M - b2, 1)) + 0.25 * Gs)
        if M > b2
        else p_mid.copy()
    )

    P_hom = (c_hom + 0.25) / (np.sum(c_hom, axis=1, keepdims=True) + 0.25 * Gs)
    pi_hom = _stationary_dist(P_hom)
    d_early_pi = float(np.linalg.norm(p_early - pi_hom))
    d_late_pi = float(np.linalg.norm(p_late - pi_hom))
    H_hom = float(-np.sum(pi_hom[:, None] * P_hom * np.log(np.clip(P_hom, 1e-12, 1.0))))

    out[100:104] = (p_late - p_early).astype(np.float32)
    out[104:108] = (p_mid - 0.5 * (p_early + p_late)).astype(np.float32)  # Body bulge vs endpoints!
    out[108] = _js_divergence_1d(p_early, p_mid)
    out[109] = _js_divergence_1d(p_mid, p_late)
    out[110] = _js_divergence_1d(p_early, p_late)
    out[111] = float(np.linalg.norm(P_zones[0] - P_zones[2], ord="fro"))
    out[112] = d_early_pi
    out[113] = d_late_pi
    out[114] = d_early_pi - d_late_pi  # Positive => relaxes toward stationary distribution; Negative => diverges to coda!
    out[115] = H_hom

    # Semi-Markov Run-Length / Dwell-Time & Paragraph Reset Dynamics
    mu_r, sd_r, mx_r, fano_r, ent_r = _run_length_stats(ms)
    mu_s, sd_s, _, _, _ = _run_length_stats(sup)

    # Geometric Markov expected dwell on super-states: sum_g pi_g / (1 - P_gg)
    p_occ_s = (np.bincount(sup, minlength=Gs) + 0.2) / (float(M) + 0.2 * Gs)
    geom_pred_dwell = float(np.sum(p_occ_s / np.clip(1.0 - np.diag(P_hom), 0.10, 1.0)))
    semi_markov_excess = mu_s - geom_pred_dwell

    # Per-super-regime empirical mean run length
    sup_dwell = np.zeros(Gs, dtype=np.float64)
    sup_rcnt = np.zeros(Gs, dtype=np.float64)
    cur_l = 1
    for t in range(1, M):
        if int(sup[t]) == int(sup[t - 1]):
            cur_l += 1
        else:
            sup_dwell[int(sup[t - 1])] += cur_l
            sup_rcnt[int(sup[t - 1])] += 1.0
            cur_l = 1
    sup_dwell[int(sup[-1])] += cur_l
    sup_rcnt[int(sup[-1])] += 1.0
    mean_sup_dwell = np.log1p(sup_dwell / np.maximum(sup_rcnt, 1.0))

    pids = parsed.para_indices
    n_paras = int(np.max(pids) + 1) if len(pids) > 0 else 1
    p_sizes = np.bincount(pids, minlength=n_paras).astype(np.float64)
    p_mu = float(np.mean(p_sizes))
    p_cv = float(np.std(p_sizes) / max(p_mu, 1.0))
    alt_rate = float(np.mean(ms[1:] != ms[:-1])) if M >= 2 else 0.0

    out[116] = float(np.log1p(M))
    out[117] = mu_r
    out[118] = sd_r
    out[119] = mx_r
    out[120] = fano_r
    out[121] = ent_r
    out[122] = semi_markov_excess
    out[123] = _fill_singular_mixing_gap(P_hom, pi_hom)
    out[124:128] = mean_sup_dwell.astype(np.float32)
    out[128] = float(np.log1p(n_paras))
    out[129] = float(np.log1p(p_mu))
    out[130] = p_cv
    out[131] = alt_rate

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _pack_scale2_counts_batch(parsed_seq: Sequence[ParsedPassage]) -> Dict[str, Any]:
    """Packs parameter-free single-passage Scale-2 macro counts into compact arrays (`0` corpus stats)."""
    N = len(parsed_seq)
    Km = N_SCALE2_STATES  # 12
    iv = np.zeros((N, Km), dtype=np.float32)
    cv = np.zeros((N, Km), dtype=np.float32)
    hm = np.zeros((N, Km * Km), dtype=np.float32)
    zm = np.zeros((N, 3 * Km * Km), dtype=np.float32)
    M_arr = np.zeros(N, dtype=np.float32)

    for i, parsed in enumerate(parsed_seq):
        ms = np.asarray(parsed.macro_states, dtype=np.int64)
        M = len(ms)
        if M == 0:
            continue
        M_arr[i] = float(M)
        iv[i, int(ms[0])] = 1.0
        cv[i, int(ms[-1])] = 1.0
        if M >= 2:
            t_idx = np.arange(1, M, dtype=np.float64) / float(max(M - 1, 1))
            z_ids = np.where(t_idx <= (1.0 / 3.0 + 1e-9), 0, np.where(t_idx <= (2.0 / 3.0 + 1e-9), 1, 2))
            uv = ms[:-1] * Km + ms[1:]
            hm[i] = np.bincount(uv, minlength=Km * Km)
            z_uv = z_ids * (Km * Km) + uv
            zm[i] = np.bincount(z_uv, minlength=3 * Km * Km)
    return {"iv": iv, "cv": cv, "hm": hm, "zm": zm, "M": M_arr}


class Scale2FullTextMacroPseudoMarkov:
    """
    Scale 2 — Full-Text Macro-Path Non-Homogeneous Pseudo-Markov Chain (`K_m = 12` sentence roles,
    plus `<BOS_DOC>` and `<EOS_DOC>` boundary anchors for generative Opening/Closing transitions).
    """

    n_states: int = N_SCALE2_STATES
    state_names: Tuple[str, ...] = SCALE2_MACRO_STATE_NAMES

    def __init__(
        self,
        n_classes: int = 18,
        kappa_hom: float = 8.0,
        kappa_zone: float = 6.0,
        zone_interp: float = 0.55,
        bg_prior: float = 1.2,
        length_alpha: float = 0.65,
    ) -> None:
        self.n_classes = int(n_classes)
        self.kappa_hom = float(kappa_hom)
        self.kappa_zone = float(kappa_zone)
        self.zone_interp = float(zone_interp)
        self.bg_prior = float(bg_prior)
        self.length_alpha = float(length_alpha)
        self.head_ = DualStreamSingletonSafeClassifier(n_classes=n_classes, shrinkage=0.20, qda_weight=0.12)
        self.gen_cal_ = _DirectGenerativeLLRCalibrator(n_classes=n_classes)
        self.is_fitted_: bool = False

    def encode(self, text: Any) -> np.ndarray:
        return parse_hierarchical_passage(text).macro_states

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def _kernels_from_counts(
        self,
        init_c: np.ndarray,
        close_c: np.ndarray,
        hom_c: np.ndarray,
        zone_c: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eps = 1e-12
        Km = self.n_states

        init_0 = (init_c.sum(axis=0) + 0.5) / (init_c.sum() + 0.5 * Km)
        Pc_init = (init_c + self.kappa_hom * init_0[None, :]) / np.maximum(
            init_c.sum(axis=-1, keepdims=True) + self.kappa_hom, eps
        )
        lr_init = np.log(np.clip(Pc_init, eps, 1.0)) - np.log(np.clip(init_0[None, :], eps, 1.0))

        close_0 = (close_c.sum(axis=0) + 0.5) / (close_c.sum() + 0.5 * Km)
        Pc_close = (close_c + self.kappa_hom * close_0[None, :]) / np.maximum(
            close_c.sum(axis=-1, keepdims=True) + self.kappa_hom, eps
        )
        lr_close = np.log(np.clip(Pc_close, eps, 1.0)) - np.log(np.clip(close_0[None, :], eps, 1.0))

        pi0 = (hom_c.sum(axis=(0, 2)) + init_c.sum(axis=0) + 0.5)
        pi0 /= np.maximum(pi0.sum(), eps)

        hom_0 = hom_c.sum(axis=0)
        P0_hom = (hom_0 + self.bg_prior * pi0[None, :]) / np.maximum(
            hom_0.sum(axis=-1, keepdims=True) + self.bg_prior, eps
        )
        Pc_hom = (hom_c + self.kappa_hom * P0_hom[None, :, :]) / np.maximum(
            hom_c.sum(axis=-1, keepdims=True) + self.kappa_hom, eps
        )
        lr_hom = np.log(np.clip(Pc_hom, eps, 1.0)) - np.log(np.clip(P0_hom[None, :, :], eps, 1.0))

        # Non-homogeneous position-conditioned kernels shrunk toward class homogeneous + zone background
        lam = self.zone_interp
        lr_zone = np.zeros_like(zone_c, dtype=np.float64)
        for z_id in range(3):
            z0 = zone_c[:, z_id].sum(axis=0)
            P0_z_raw = (z0 + 2.0 * self.bg_prior * P0_hom) / np.maximum(
                z0.sum(axis=-1, keepdims=True) + 2.0 * self.bg_prior, eps
            )
            tilt_z = np.clip(P0_z_raw, eps, 1.0) / np.clip(P0_hom, eps, 1.0)
            P0_z = (1.0 - lam) * P0_hom + lam * P0_z_raw

            base_cz = Pc_hom * tilt_z[None, :, :]
            base_cz /= np.maximum(base_cz.sum(axis=-1, keepdims=True), eps)
            Pc_z_raw = (zone_c[:, z_id] + self.kappa_zone * base_cz) / np.maximum(
                zone_c[:, z_id].sum(axis=-1, keepdims=True) + self.kappa_zone, eps
            )
            Pc_z = (1.0 - lam) * Pc_hom + lam * Pc_z_raw
            lr_zone[:, z_id] = np.log(np.clip(Pc_z, eps, 1.0)) - np.log(np.clip(P0_z[None, :, :], eps, 1.0))

        return lr_init, lr_close, lr_hom, lr_zone, Pc_hom, P0_hom

    def _score_llr_packed(
        self,
        pk: Dict[str, Any],
        lr_init: np.ndarray,
        lr_close: np.ndarray,
        lr_hom: np.ndarray,
        lr_zone: np.ndarray,
    ) -> np.ndarray:
        M_arr = pk["M"].astype(np.float64, copy=False)
        N = len(M_arr)
        C = self.n_classes
        out = np.zeros((N, 2 * C), dtype=np.float32)
        if N == 0:
            return out
        base_ic = np.einsum("nd,cd->nc", pk["iv"].astype(np.float64, copy=False), lr_init) + np.einsum(
            "nd,cd->nc", pk["cv"].astype(np.float64, copy=False), lr_close
        )
        s_hom = base_ic + np.einsum("nd,cd->nc", pk["hm"].astype(np.float64, copy=False), lr_hom.reshape(C, -1))
        s_nh = base_ic + np.einsum("nd,cd->nc", pk["zm"].astype(np.float64, copy=False), lr_zone.reshape(C, -1))
        s_hom -= np.mean(s_hom, axis=1, keepdims=True)
        s_nh -= np.mean(s_nh, axis=1, keepdims=True)
        mk = M_arr > 0.0
        if np.any(mk):
            denom = (M_arr[mk, None] + 1.0) ** self.length_alpha
            out[mk, :C] = (s_hom[mk] / denom).astype(np.float32)
            out[mk, C:] = (s_nh[mk] / denom).astype(np.float32)
        return out

    @staticmethod
    def _class_totals_from_packed(pk: Dict[str, Any], y: np.ndarray, C: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Km = N_SCALE2_STATES
        Y_oh = np.zeros((C, len(y)), dtype=np.float64)
        Y_oh[y, np.arange(len(y))] = 1.0
        init_tot = Y_oh @ pk["iv"].astype(np.float64, copy=False)
        close_tot = Y_oh @ pk["cv"].astype(np.float64, copy=False)
        hom_tot = (Y_oh @ pk["hm"].astype(np.float64, copy=False)).reshape(C, Km, Km)
        zone_tot = (Y_oh @ pk["zm"].astype(np.float64, copy=False)).reshape(C, 3, Km, Km)
        return init_tot, close_tot, hom_tot, zone_tot

    def fit_and_extract_oof(
        self,
        parsed_tr: Sequence[ParsedPassage],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        static_tr: Optional[np.ndarray] = None,
        packed_tr: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.asarray(y_tr, dtype=np.int64)
        N = len(y)
        C = self.n_classes

        X_stat = (
            static_tr
            if static_tr is not None
            else np.vstack([extract_scale2_static_features_one(p) for p in parsed_tr])
        )
        pk_tr = packed_tr if packed_tr is not None else _pack_scale2_counts_batch(parsed_tr)
        init_tot, close_tot, hom_tot, zone_tot = self._class_totals_from_packed(pk_tr, y, C)

        self.init_counts_ = init_tot
        self.close_counts_ = close_tot
        self.trans_hom_counts_ = hom_tot
        self.trans_zone_counts_ = zone_tot
        (
            self.lr_init_,
            self.lr_close_,
            self.lr_hom_,
            self.lr_zone_,
            self.Pc_hom_,
            self.P0_hom_,
        ) = self._kernels_from_counts(init_tot, close_tot, hom_tot, zone_tot)

        pids = np.asarray(prompt_ids_tr, dtype=object)
        oof_llr = np.zeros((N, 2 * C), dtype=np.float32)
        if len(np.unique(pids)) >= 3 and N >= 2 * C:
            for _, iva in inner_prompt_folds(pids, n_splits=5):
                pk_va = _slice_packed_dict(pk_tr, iva)
                f_in, f_cl, f_hm, f_zm = self._class_totals_from_packed(pk_va, y[iva], C)
                lri, lrc, lrh, lrz, _, _ = self._kernels_from_counts(
                    init_tot - f_in, close_tot - f_cl, hom_tot - f_hm, zone_tot - f_zm
                )
                oof_llr[iva] = self._score_llr_packed(pk_va, lri, lrc, lrh, lrz)
        else:
            oof_llr = self._score_llr_packed(
                pk_tr, self.lr_init_, self.lr_close_, self.lr_hom_, self.lr_zone_
            )

        X_abs = np.hstack([X_stat, oof_llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_tr)
        oof_disc_lp = self.head_.fit_with_oof(X_abs, X_ctx, y, groups_tr, pids)
        oof_lp = self.gen_cal_.fit_and_blend_oof(oof_llr, oof_disc_lp, y)
        self.is_fitted_ = True
        return oof_lp, X_abs, X_ctx

    def transform_and_score(
        self,
        parsed_ev: Sequence[ParsedPassage],
        groups_ev: Sequence[Sequence[int]],
        static_ev: Optional[np.ndarray] = None,
        packed_ev: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Scale2FullTextMacroPseudoMarkov must be fitted before transform_and_score.")
        n_ev = len(static_ev) if static_ev is not None else len(parsed_ev)
        if n_ev == 0:
            return (
                np.zeros((0, self.n_classes), dtype=np.float64),
                np.zeros((0, 132 + 2 * self.n_classes), dtype=np.float32),
                np.zeros((0, 132 + 2 * self.n_classes), dtype=np.float32),
            )
        X_stat = (
            static_ev
            if static_ev is not None
            else np.vstack([extract_scale2_static_features_one(p) for p in parsed_ev])
        )
        pk_ev = packed_ev if packed_ev is not None else _pack_scale2_counts_batch(parsed_ev)
        llr = self._score_llr_packed(
            pk_ev, self.lr_init_, self.lr_close_, self.lr_hom_, self.lr_zone_
        )
        X_abs = np.hstack([X_stat, llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_ev)
        disc_lp = self.head_.predict_log_proba(X_abs, X_ctx, groups_ev)
        lp = self.gen_cal_.blend_eval(llr, disc_lp)
        return lp, X_abs, X_ctx


# ---------------------------------------------------------------------------
# 4. Scale 3A — Argumentative & Rhetorical Discourse-Move Pseudo-Markov
# ---------------------------------------------------------------------------


def extract_scale3a_static_features_one(parsed: ParsedPassage) -> np.ndarray:
    """
    Extracts `158-D` deterministic topic-blind Scale-3A Clause-Level Argumentative & Rhetorical
    Discourse-Move Pseudo-Markov feature vector:
      - `[0..9]`    (10): 10 Rhetorical move Freeman-Tukey occupancies
      - `[10..19]`  (10): Opening rhetorical move `<BOS_ARG> -> a_1`
      - `[20..29]`  (10): Closing rhetorical move `a_R -> <EOS_ARG>`
      - `[30..129]`(100): Full `10 x 10` Freeman-Tukey Argumentative Transition Matrix `T^arg_{u->v}`
      - `[130..145]`(16): 16 Canonical 2-Step Rhetorical Triad Motif rates (`CLAIM->HEDGE->CONTRAST`, etc.)
      - `[146..157]`(12): Dialectical coupling ratios, deductive-vs-inductive ordering, directional
                          argumentative asymmetry `D_KL(T_fwd || T_rev)`, mixing gap, and semi-Markov dwell.
    """
    out = np.zeros(158, dtype=np.float32)
    ast = np.asarray(parsed.arg_states, dtype=np.int64)
    R = len(ast)
    if parsed.is_empty or R == 0:
        return out

    Ka = N_SCALE3A_STATES  # 10
    occ = np.bincount(ast, minlength=Ka).astype(np.float64)
    out[0:10] = _freeman_tukey_rates(occ, float(R), Ka).astype(np.float32)

    out[10 + int(ast[0])] += 1.0
    if R >= 2:
        out[10 + int(ast[1])] += 0.45
    out[20 + int(ast[-1])] += 1.0
    if R >= 2:
        out[20 + int(ast[-2])] += 0.45

    n1 = np.zeros((Ka, Ka), dtype=np.float64)
    if R >= 2:
        np.add.at(n1, (ast[:-1], ast[1:]), 1.0)
    out[30:130] = _freeman_tukey_rates(n1, float(max(R - 1, 0)), Ka * Ka).ravel().astype(np.float32)

    if R >= 3:
        tri_map = {tri: idx for idx, tri in enumerate(CANONICAL_ARG_TRIADS)}
        tri_cnt = np.zeros(len(CANONICAL_ARG_TRIADS), dtype=np.float64)
        for t in range(R - 2):
            hit = tri_map.get((int(ast[t]), int(ast[t + 1]), int(ast[t + 2])))
            if hit is not None:
                tri_cnt[hit] += 1.0
        out[130:146] = _freeman_tukey_rates(tri_cnt, float(R - 2), len(CANONICAL_ARG_TRIADS)).astype(np.float32)

    T_arg = (n1 + 0.15) / (np.sum(n1, axis=1, keepdims=True) + 0.15 * Ka)
    pi_arg = _stationary_dist(T_arg)
    H_arg = float(-np.sum(pi_arg[:, None] * T_arg * np.log(np.clip(T_arg, 1e-12, 1.0))))

    J_f = (n1 + 0.05) / (float(max(R - 1, 1)) + 0.05 * Ka * Ka)
    J_r = (n1.T + 0.05) / (float(max(R - 1, 1)) + 0.05 * Ka * Ka)
    arg_arrow = float(np.sum(J_f * np.log(J_f / J_r)))

    # Deductive vs Inductive ordering: normalized position of CLAIM_THESIS vs EVIDENCE_EXAMPLE
    pos_grid = np.linspace(0.0, 1.0, R) if R > 1 else np.array([0.5])
    claim_mask = ast == S3A_ID["CLAIM_THESIS"]
    evid_mask = ast == S3A_ID["EVIDENCE_EXAMPLE"]
    pos_claim = float(np.mean(pos_grid[claim_mask])) if np.any(claim_mask) else 0.35
    pos_evid = float(np.mean(pos_grid[evid_mask])) if np.any(evid_mask) else 0.55

    mu_d, sd_d, _, fano_d, ent_d = _run_length_stats(ast)
    p_occ_a = (occ + 0.15) / (float(R) + 0.15 * Ka)
    geom_d = float(np.sum(p_occ_a / np.clip(1.0 - np.diag(T_arg), 0.10, 1.0)))

    M_sents = max(len(parsed.raw_sentences), 1)
    out[146] = float(R) / float(M_sents)  # Clause-move rhetorical density per sentence
    out[147] = float(T_arg[S3A_ID["HEDGE_CONCESSION"], S3A_ID["CONTRAST_REBUTTAL"]])
    out[148] = float((occ[S3A_ID["EVIDENCE_EXAMPLE"]] + 0.5) / (occ[S3A_ID["CLAIM_THESIS"]] + 0.5))
    out[149] = float((occ[S3A_ID["HEDGE_CONCESSION"]] + occ[S3A_ID["CONTRAST_REBUTTAL"]]) / float(R))
    out[150] = pos_evid - pos_claim  # Positive => deductive (claims precede evidence)
    out[151] = H_arg
    out[152] = max(0.0, arg_arrow)
    out[153] = _fill_singular_mixing_gap(T_arg, pi_arg)
    out[154] = mu_d
    out[155] = sd_d
    out[156] = fano_d
    out[157] = mu_d - geom_d  # Semi-Markov dwell excess

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _pack_scale3a_counts_batch(parsed_seq: Sequence[ParsedPassage]) -> Dict[str, Any]:
    """Packs parameter-free single-passage Scale-3A argumentative counts into compact arrays (`0` corpus stats)."""
    N = len(parsed_seq)
    Ka = N_SCALE3A_STATES  # 10
    iv = np.zeros((N, Ka), dtype=np.float32)
    n1 = np.zeros((N, Ka * Ka), dtype=np.float32)
    R_arr = np.zeros(N, dtype=np.float32)
    a0 = np.full(N, -1, dtype=np.int16)
    a1 = np.full(N, -1, dtype=np.int16)

    rows_n2: List[np.ndarray] = []
    cols_n2: List[np.ndarray] = []
    vals_n2: List[np.ndarray] = []

    for i, parsed in enumerate(parsed_seq):
        ast = np.asarray(parsed.arg_states, dtype=np.int64)
        R = len(ast)
        if R == 0:
            continue
        R_arr[i] = float(R)
        iv[i, int(ast[0])] = 1.0
        if R >= 2:
            n1[i] = np.bincount(ast[:-1] * Ka + ast[1:], minlength=Ka * Ka)
        if R >= 3:
            a0[i] = np.int16(ast[0])
            a1[i] = np.int16(ast[1])
            tri = ast[:-2] * (Ka * Ka) + ast[1:-1] * Ka + ast[2:]
            u_cols, u_cnts = np.unique(tri, return_counts=True)
            rows_n2.append(np.full(len(u_cols), i, dtype=np.int32))
            cols_n2.append(u_cols.astype(np.int32))
            vals_n2.append(u_cnts.astype(np.float32))

    if rows_n2:
        n2_csr = sparse.csr_matrix(
            (np.concatenate(vals_n2), (np.concatenate(rows_n2), np.concatenate(cols_n2))),
            shape=(N, Ka * Ka * Ka),
            dtype=np.float32,
        )
    else:
        n2_csr = sparse.csr_matrix((N, Ka * Ka * Ka), dtype=np.float32)
    n2_csr.sort_indices()
    return {"iv": iv, "n1": n1, "n2": n2_csr, "a0": a0, "a1": a1, "R": R_arr}


class Scale3AArgumentativePseudoMarkov:
    """
    Scale 3A — Argumentative & Rhetorical Discourse-Move Pseudo-Markov Chain (`K_a = 10` states).
    Fits 18 per-class Dirichlet-smoothed 1st-order `T^arg_{u->v}` and interpolated 2-step
    Rhetorical-Motif `T^arg,(2)_{h->u->v}` (`18 x 10 x 10 x 10`) generative models + dual-stream head.
    """

    n_states: int = N_SCALE3A_STATES
    state_names: Tuple[str, ...] = SCALE3A_ARG_STATE_NAMES

    def __init__(
        self,
        n_classes: int = 18,
        kappa1: float = 9.0,
        kappa2: float = 7.0,
        order2_weight: float = 0.45,
        bg_prior: float = 1.2,
        length_alpha: float = 0.68,
    ) -> None:
        self.n_classes = int(n_classes)
        self.kappa1 = float(kappa1)
        self.kappa2 = float(kappa2)
        self.order2_weight = float(order2_weight)
        self.bg_prior = float(bg_prior)
        self.length_alpha = float(length_alpha)
        self.head_ = DualStreamSingletonSafeClassifier(n_classes=n_classes, shrinkage=0.20, qda_weight=0.12)
        self.gen_cal_ = _DirectGenerativeLLRCalibrator(n_classes=n_classes)
        self.is_fitted_: bool = False

    def encode(self, text: Any) -> np.ndarray:
        return parse_hierarchical_passage(text).arg_states

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def _kernels_from_counts(
        self,
        init_c: np.ndarray,
        n1_c: np.ndarray,
        n2_c: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eps = 1e-12
        Ka = self.n_states

        init_0 = (init_c.sum(axis=0) + 0.5) / (init_c.sum() + 0.5 * Ka)
        Pc_init = (init_c + self.kappa1 * init_0[None, :]) / np.maximum(
            init_c.sum(axis=-1, keepdims=True) + self.kappa1, eps
        )
        lr_init = np.log(np.clip(Pc_init, eps, 1.0)) - np.log(np.clip(init_0[None, :], eps, 1.0))

        pi0 = init_c.sum(axis=0) + n1_c.sum(axis=(0, 2)) + 0.5
        pi0 /= np.maximum(pi0.sum(), eps)

        n1_0 = n1_c.sum(axis=0)
        T0_1 = (n1_0 + self.bg_prior * pi0[None, :]) / np.maximum(
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior, eps
        )
        Tc_1 = (n1_c + self.kappa1 * T0_1[None, :, :]) / np.maximum(
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1, eps
        )
        lr1 = np.log(np.clip(Tc_1, eps, 1.0)) - np.log(np.clip(T0_1[None, :, :], eps, 1.0))

        # 2-step rhetorical motif kernel T^(2)(v | h, u) with multiplicative tilt backoff
        n2_0 = n2_c.sum(axis=0)
        bg2 = 2.5 * self.bg_prior
        T0_2_pure = (n2_0 + bg2 * T0_1[None, :, :]) / np.maximum(
            n2_0.sum(axis=-1, keepdims=True) + bg2, eps
        )
        tilt_2 = np.clip(T0_2_pure, eps, 1.0) / np.clip(T0_1[None, :, :], eps, 1.0)
        lam = self.order2_weight
        T0_interp = (1.0 - lam) * T0_1[None, :, :] + lam * T0_2_pure

        base_c2 = Tc_1[:, None, :, :] * tilt_2[None, :, :, :]
        base_c2 /= np.maximum(base_c2.sum(axis=-1, keepdims=True), eps)
        Tc_2_pure = (n2_c + self.kappa2 * base_c2) / np.maximum(
            n2_c.sum(axis=-1, keepdims=True) + self.kappa2, eps
        )
        Tc_interp = (1.0 - lam) * Tc_1[:, None, :, :] + lam * Tc_2_pure
        lr2 = np.log(np.clip(Tc_interp, eps, 1.0)) - np.log(np.clip(T0_interp[None, :, :, :], eps, 1.0))
        return lr_init, lr1, lr2, Tc_1, T0_1

    def _score_llr_packed(
        self,
        pk: Dict[str, Any],
        lr_init: np.ndarray,
        lr1: np.ndarray,
        lr2: np.ndarray,
    ) -> np.ndarray:
        R_arr = pk["R"].astype(np.float64, copy=False)
        N = len(R_arr)
        C = self.n_classes
        out = np.zeros((N, 2 * C), dtype=np.float32)
        if N == 0:
            return out
        base_i = np.einsum("nd,cd->nc", pk["iv"].astype(np.float64, copy=False), lr_init)
        s1 = base_i + np.einsum("nd,cd->nc", pk["n1"].astype(np.float64, copy=False), lr1.reshape(C, -1))
        s2 = s1.copy()
        ge3 = R_arr >= 3.0
        if np.any(ge3):
            a0 = pk["a0"][ge3].astype(np.int64)
            a1 = pk["a1"][ge3].astype(np.int64)
            n2_sub: sparse.csr_matrix = pk["n2"][ge3]
            s2_ge3 = base_i[ge3] + lr1[:, a0, a1].T + np.asarray(n2_sub @ lr2.reshape(C, -1).T, dtype=np.float64)
            s2[ge3] = s2_ge3

        s1 -= np.mean(s1, axis=1, keepdims=True)
        s2 -= np.mean(s2, axis=1, keepdims=True)
        mk = R_arr > 0.0
        if np.any(mk):
            denom = R_arr[mk, None] ** self.length_alpha
            out[mk, :C] = (s1[mk] / denom).astype(np.float32)
            out[mk, C:] = (s2[mk] / denom).astype(np.float32)
        return out

    @staticmethod
    def _class_totals_from_packed(pk: Dict[str, Any], y: np.ndarray, C: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Ka = N_SCALE3A_STATES
        Y_oh = np.zeros((C, len(y)), dtype=np.float64)
        Y_oh[y, np.arange(len(y))] = 1.0
        init_tot = Y_oh @ pk["iv"].astype(np.float64, copy=False)
        n1_tot = (Y_oh @ pk["n1"].astype(np.float64, copy=False)).reshape(C, Ka, Ka)
        Y_sp = sparse.csr_matrix(Y_oh, dtype=np.float32)
        n2_tot = (Y_sp @ pk["n2"]).toarray().astype(np.float64).reshape(C, Ka, Ka, Ka)
        return init_tot, n1_tot, n2_tot

    def fit_and_extract_oof(
        self,
        parsed_tr: Sequence[ParsedPassage],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        static_tr: Optional[np.ndarray] = None,
        packed_tr: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.asarray(y_tr, dtype=np.int64)
        N = len(y)
        C = self.n_classes

        X_stat = (
            static_tr
            if static_tr is not None
            else np.vstack([extract_scale3a_static_features_one(p) for p in parsed_tr])
        )
        pk_tr = packed_tr if packed_tr is not None else _pack_scale3a_counts_batch(parsed_tr)
        init_tot, n1_tot, n2_tot = self._class_totals_from_packed(pk_tr, y, C)

        self.init_counts_ = init_tot
        self.trans1_counts_ = n1_tot
        self.trans2_counts_ = n2_tot
        self.lr_init_, self.lr1_, self.lr2_, self.Tc_1_, self.T0_1_ = self._kernels_from_counts(
            init_tot, n1_tot, n2_tot
        )

        pids = np.asarray(prompt_ids_tr, dtype=object)
        oof_llr = np.zeros((N, 2 * C), dtype=np.float32)
        if len(np.unique(pids)) >= 3 and N >= 2 * C:
            for _, iva in inner_prompt_folds(pids, n_splits=5):
                pk_va = _slice_packed_dict(pk_tr, iva)
                f_in, f_n1, f_n2 = self._class_totals_from_packed(pk_va, y[iva], C)
                lri, lr1_f, lr2_f, _, _ = self._kernels_from_counts(
                    init_tot - f_in, n1_tot - f_n1, n2_tot - f_n2
                )
                oof_llr[iva] = self._score_llr_packed(pk_va, lri, lr1_f, lr2_f)
        else:
            oof_llr = self._score_llr_packed(pk_tr, self.lr_init_, self.lr1_, self.lr2_)

        X_abs = np.hstack([X_stat, oof_llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_tr)
        oof_disc_lp = self.head_.fit_with_oof(X_abs, X_ctx, y, groups_tr, pids)
        oof_lp = self.gen_cal_.fit_and_blend_oof(oof_llr, oof_disc_lp, y)
        self.is_fitted_ = True
        return oof_lp, X_abs, X_ctx

    def transform_and_score(
        self,
        parsed_ev: Sequence[ParsedPassage],
        groups_ev: Sequence[Sequence[int]],
        static_ev: Optional[np.ndarray] = None,
        packed_ev: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Scale3AArgumentativePseudoMarkov must be fitted before transform_and_score.")
        n_ev = len(static_ev) if static_ev is not None else len(parsed_ev)
        if n_ev == 0:
            return (
                np.zeros((0, self.n_classes), dtype=np.float64),
                np.zeros((0, 158 + 2 * self.n_classes), dtype=np.float32),
                np.zeros((0, 158 + 2 * self.n_classes), dtype=np.float32),
            )
        X_stat = (
            static_ev
            if static_ev is not None
            else np.vstack([extract_scale3a_static_features_one(p) for p in parsed_ev])
        )
        pk_ev = packed_ev if packed_ev is not None else _pack_scale3a_counts_batch(parsed_ev)
        llr = self._score_llr_packed(pk_ev, self.lr_init_, self.lr1_, self.lr2_)
        X_abs = np.hstack([X_stat, llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_ev)
        disc_lp = self.head_.predict_log_proba(X_abs, X_ctx, groups_ev)
        lp = self.gen_cal_.blend_eval(llr, disc_lp)
        return lp, X_abs, X_ctx


# ---------------------------------------------------------------------------
# 5. Scale 3B — Topic-Invariant Semantic Phase-Space Trajectory Pseudo-Markov
# ---------------------------------------------------------------------------

# Canonical standardized 7-D phase-space prototype anchors for the 8 Semantic-Motion states.
# Coordinates of z_t:
#   [0] c_loc         : local coherence cos(e_t, e_{t-1})
#   [1] c_thesis      : thesis anchoring cos(e_t, e_1)
#   [2] delta_thesis  : thesis surge cos(e_t, e_1) - cos(e_{t-1}, e_1)
#   [3] cos_turn      : turning angle cosine cos(angle(e_t - e_{t-1}, e_{t+1} - e_t))
#   [4] novelty       : orthogonal subspace innovation dist(e_t, span(e_1..e_{t-1}))
#   [5] delta_info    : tanh(log(||e_t|| / ||e_{t-1}||)) density transition
#   [6] c_centroid    : passage centroid convergence cos(e_t, mean(e))
_CANONICAL_PHASE_PROTOTYPES: np.ndarray = np.array(
    [
        # c_loc, c_thes, d_thes, c_turn, novel, d_info, c_cent
        [+1.15, +0.35, +0.00, +0.55, -0.55, +0.95, +0.45],  # 0: DEEPEN_LOCAL_DENSE
        [+1.15, +0.25, -0.10, +0.35, -0.65, -0.95, +0.35],  # 1: DEEPEN_LOCAL_COMPRESS
        [+0.10, +0.05, -0.35, +0.25, +0.95, +0.25, +0.10],  # 2: PIVOT_NEW_SUBTOPIC
        [-1.15, -1.05, -0.80, -0.15, +1.25, +0.10, -1.05],  # 3: TANGENT_LEAP
        [+0.05, +1.15, +1.25, +0.05, -0.35, +0.05, +0.60],  # 4: RETURN_TO_THESIS
        [-0.35, -0.15, -0.05, -1.30, +0.35, +0.00, -0.20],  # 5: SEMANTIC_REVERSAL_TURN
        [-0.75, +0.85, +0.25, -0.20, +0.40, +0.00, +0.65],  # 6: PARALLEL_SIBLING_STEP
        [+0.55, +0.65, +0.35, +0.30, -1.15, -0.25, +1.20],  # 7: CONVERGE_SUMMARY
    ],
    dtype=np.float64,
)


def compute_rotation_invariant_gram_geometry(E_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes purely relational, `O(d)`-rotation-invariant semantic trajectory phase coordinates
    `Z_steps: (max(k-1, 0), 7)` and continuous manifold/curvature invariants `geom_vec: (22,)`
    STRICTLY from the raw sentence Gram matrix `K = E @ E.T` (`0` direct coordinate access!).

    Mathematical guarantee:
      For ANY orthogonal matrix `Q` (`Q.T @ Q == I_d`), `(E @ Q) @ (E @ Q).T == E @ E.T == K`
      to IEEE-754 float64 precision (`~1e-15`), and every operation below is smooth & Lipschitz
      in `K` (`svdvals` / regularized linear solves, zero discontinuous thresholds!), so all outputs
      are invariant to `< 1e-13 < 1e-12`!
    """
    geom = np.zeros(22, dtype=np.float64)
    E = np.asarray(E_in, dtype=np.float64)
    if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0:
        return np.zeros((0, 7), dtype=np.float64), geom

    k = E.shape[0]
    K_raw = E @ E.T  # (k, k) — 100% O(d)-invariant Gram sufficient statistic!
    K_raw = 0.5 * (K_raw + K_raw.T)

    diag_k = np.maximum(np.diag(K_raw), 0.0)
    norms = np.sqrt(diag_k + 1e-16)  # smooth positive norms; if E==0, norms==1e-8
    denom_mat = np.maximum(norms[:, None] * norms[None, :], 1e-14)
    G_cos = np.clip(K_raw / denom_mat, -1.0, 1.0)
    # Smoothly fade diagonal toward 1.0 proportional to actual energy so zero vectors remain continuous
    energy_gate = diag_k / (diag_k + 1e-12)
    for i in range(k):
        G_cos[i, i] = energy_gate[i] + (1.0 - energy_gate[i]) * G_cos[i, i]

    geom[0] = math.log1p(float(k))
    geom[1] = float(np.mean(np.log(norms + 1e-4)))
    geom[2] = float(np.std(np.log(norms + 1e-4))) if k >= 2 else 0.0

    # Von Neumann spectral entropy & effective rank of normalized Gram matrix (1/k) G_cos
    sv_g = svdvals(G_cos / float(k))
    sv_pos = np.maximum(sv_g, 0.0)
    sv_sum = max(float(np.sum(sv_pos)), 1e-12)
    p_eig = sv_pos / sv_sum
    vn_ent = float(-np.sum(p_eig * np.log(p_eig + 1e-12)))
    eff_rank = math.exp(vn_ent) / float(max(k, 1))
    geom[3] = vn_ent
    geom[4] = eff_rank
    geom[5] = float(p_eig[0])  # Dominant first semantic mode concentration

    if k == 1:
        return np.zeros((0, 7), dtype=np.float64), geom

    # Centroid cosine affinity cos(e_t, mean(e)) strictly from G_cos
    row_means = np.mean(G_cos, axis=1)  # (k,)
    cent_norm = math.sqrt(max(float(np.mean(row_means)), 1e-10))
    c_cent = np.clip(row_means / cent_norm, -1.0, 1.0)

    # Exact 1-Cholesky ridge-stabilized orthogonal subspace novelty rate nu_t in Gram space (C^infty smooth & 25x faster!)
    # Since M = G_cos + lam_nov * I_k = L @ L.T, every leading principal minor M[:t, :t] has Cholesky factor L[:t, :t],
    # so g_vec^T M[:t, :t]^(-1) g_vec == ||L[t, :t]||_2^2 == M[t, t] - L[t, t]^2 to IEEE-754 machine precision!
    nu = np.ones(k, dtype=np.float64)
    lam_nov = 0.06
    M_nov = G_cos + lam_nov * np.eye(k, dtype=np.float64)
    L_nov = np.linalg.cholesky(M_nov)
    proj_sq_all = np.clip(np.diag(M_nov)[1:] - (np.diag(L_nov)[1:] ** 2), 0.0, 1.0)
    nu[1:] = np.sqrt(np.maximum(1.0 - proj_sq_all, 0.0) + 1e-12)

    # Semantic turning angle cosines cos(theta_t) = <Delta_t, Delta_{t+1}> / (||Delta_t|| ||Delta_{t+1}||)
    # where Delta_t = e_hat_t - e_hat_{t-1}, computed strictly from G_cos!
    diag_g = np.diag(G_cos)
    adj_g = G_cos[np.arange(1, k), np.arange(k - 1)]
    step_d2 = np.maximum(diag_g[1:] + diag_g[:-1] - 2.0 * adj_g, 0.0)
    step_len = np.sqrt(step_d2 + 1e-8)

    cos_turn_steps = np.zeros(k - 1, dtype=np.float64)
    if k >= 3:
        t_arr = np.arange(1, k - 1)
        ip = G_cos[t_arr, t_arr + 1] - diag_g[t_arr] - G_cos[t_arr - 1, t_arr + 1] + G_cos[t_arr - 1, t_arr]
        ct_arr = np.clip(ip / (step_len[:-1] * step_len[1:] + 1e-8), -0.999999, 0.999999)
        cos_turn_steps[:-1] = ct_arr
        cos_turn_steps[-1] = ct_arr[-1]
        turn_angles_arr = np.arccos(ct_arr)
    else:
        turn_angles_arr = np.zeros(0, dtype=np.float64)

    Z = np.empty((k - 1, 7), dtype=np.float64)
    Z[:, 0] = adj_g                                                            # local coherence
    Z[:, 1] = G_cos[1:, 0]                                                     # thesis anchoring
    Z[:, 2] = G_cos[1:, 0] - G_cos[:-1, 0]                                     # delta thesis anchoring
    Z[:, 3] = cos_turn_steps                                                   # turning angle cosine
    Z[:, 4] = nu[1:]                                                           # orthogonal subspace novelty
    Z[:, 5] = np.tanh(np.log((norms[1:] + 1e-4) / (norms[:-1] + 1e-4)))        # density shift
    Z[:, 6] = c_cent[1:]                                                       # centroid convergence

    c_loc_arr = Z[:, 0]
    c_th_arr = Z[:, 1]
    d_th_arr = Z[:, 2]
    nov_arr = Z[:, 4]
    d_inf_arr = Z[:, 5]

    chord_d2 = max(float(G_cos[k - 1, k - 1] + G_cos[0, 0] - 2.0 * G_cos[k - 1, 0]), 0.0)
    chord_len = math.sqrt(chord_d2 + 1e-6)
    arc_len = float(np.sum(step_len))

    geom[6] = float(np.mean(c_loc_arr))
    geom[7] = float(np.std(c_loc_arr)) if k >= 3 else 0.0
    geom[8] = float(np.mean(c_th_arr))
    geom[9] = float(G_cos[k - 1, 0])  # Thesis closure cos(e_k, e_1)
    geom[10] = float(np.mean(np.maximum(d_th_arr, 0.0)))  # Smooth return-to-thesis surge rate
    geom[11] = float(np.mean(turn_angles_arr)) if len(turn_angles_arr) > 0 else 0.0  # Mean semantic curvature (radians)
    geom[12] = float(np.std(turn_angles_arr)) if len(turn_angles_arr) >= 2 else 0.0
    geom[13] = float(np.mean(Z[:, 3]))  # Mean turning cosine
    geom[14] = math.log1p(arc_len / (chord_len + 0.05))  # Semantic trajectory tortuosity
    geom[15] = float(np.mean(nov_arr))
    geom[16] = float(nov_arr[-1] - nov_arr[0])  # Novelty exhaustion / convergence slope
    geom[17] = float(np.mean(np.abs(d_inf_arr)))  # Information-density volatility
    geom[18] = float(c_cent[-1] - c_cent[0])  # Centroid synthesis progression
    geom[19] = float(np.mean(G_cos[np.arange(2, k), np.arange(k - 2)])) if k >= 3 else float(G_cos[1, 0])  # Lag-2 coherence
    geom[20] = float(np.mean(G_cos[np.arange(2, k), np.arange(k - 2)] - c_loc_arr[1:])) if k >= 3 else 0.0  # Alternating zigzag coherence
    geom[21] = float(c_cent[-1])

    return Z, geom


class FastFoldSentenceVectorizer:
    """
    0-GPU Fold-Local Sentence Char-WB + Word Sublinear-TF-IDF + Randomized SVD (`d = 48`) Engine.

    Exact Mathematical Equivalence & Zero-Leakage Guarantee:
      Because `{v : df_train(v) >= min_df} <= {v : df_all(v) >= min_df}` is an exact set inclusion
      when `max_features=None` during raw tokenization, sorting raw token columns lexicographically
      and performing `(min_df, max_df, top-max_features by train_tf, IDF, SVD)` strictly inside
      `tr_row_indices` yields the EXACT SAME matrix `X_tr` and SVD subspace `V_svd_` bit-for-bit
      as fitting from scratch on `train_parsed` alone (`0.0` held-out vocabulary or tie-break leakage!).
    """

    def __init__(
        self,
        svd_dim: int = 48,
        min_df: int = 2,
        max_df_frac: float = 0.50,
        max_total_features: int = 16000,
        n_power_iter: int = 2,
        seed: int = 42,
    ) -> None:
        self.svd_dim = int(svd_dim)
        self.min_df = int(min_df)
        self.max_df_frac = float(max_df_frac)
        self.max_total_features = int(max_total_features)
        self.n_power_iter = int(n_power_iter)
        self.seed = int(seed)

    @staticmethod
    def _randomized_right_svd(X_csr: sparse.csr_matrix, rank: int, n_iter: int, seed: int) -> np.ndarray:
        """Fast deterministic pure-SciPy/NumPy randomized SVD returning `V: (D_vocab, r)` (`float32`)."""
        n_rows, n_cols = X_csr.shape
        r_eff = min(int(rank), n_rows, n_cols)
        if r_eff == 0:
            return np.zeros((n_cols, 1), dtype=np.float32)
        oversample = min(r_eff + 10, n_cols)
        rng = np.random.default_rng(int(seed))
        Omega = rng.standard_normal((n_cols, oversample)).astype(np.float32)
        Y = (X_csr @ Omega).astype(np.float32, copy=False)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(int(n_iter)):
            Z = (X_csr.T @ Q).astype(np.float32, copy=False)
            Qz, _ = np.linalg.qr(Z, mode="reduced")
            Y = (X_csr @ Qz).astype(np.float32, copy=False)
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = (Q.T @ X_csr).astype(np.float64)
        _, _, Vt = np.linalg.svd(B, full_matrices=False)
        V = Vt[:r_eff].T.copy()
        max_abs_idx = np.argmax(np.abs(V), axis=0)
        signs = np.where(V[max_abs_idx, np.arange(r_eff)] >= 0.0, 1.0, -1.0)
        V *= signs[None, :]
        return V.astype(np.float32)

    @classmethod
    def build_raw_count_cache(
        cls,
        parsed_all: Sequence[ParsedPassage],
        min_df_floor: int = 2,
    ) -> Dict[str, Any]:
        """
        Pre-tokenizes raw un-weighted sublinear term counts (`1 + log(tf)`) with `max_features=None`
        in deterministic lexicographic feature order (`CountVectorizer` sorts vocabulary_ alphabetically!).
        """
        flat_sents: List[str] = []
        offsets = np.zeros(len(parsed_all) + 1, dtype=np.int32)
        for i, p in enumerate(parsed_all):
            flat_sents.extend(p.raw_sentences)
            offsets[i + 1] = len(flat_sents)

        if not flat_sents:
            return {"C_csr": sparse.csr_matrix((0, 1), dtype=np.float32), "offsets": offsets, "cvs": []}

        cw = CountVectorizer(
            ngram_range=(1, 2),
            min_df=min_df_floor,
            max_features=None,
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
            dtype=np.float32,
        )
        cc = CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=min_df_floor,
            max_features=None,
            dtype=np.float32,
        )
        blocks: List[sparse.csr_matrix] = []
        used_cvs: List[CountVectorizer] = []
        for cv in (cw, cc):
            try:
                Xm = cv.fit_transform(flat_sents).tocsr().astype(np.float32, copy=False)
                if Xm.shape[1] > 0:
                    Xm.data = (1.0 + np.log(np.maximum(Xm.data, 1.0))).astype(np.float32)
                    blocks.append(Xm)
                    used_cvs.append(cv)
            except ValueError:
                continue
        C_csr = (
            sparse.hstack(blocks, format="csr", dtype=np.float32)
            if blocks
            else sparse.csr_matrix((len(flat_sents), 1), dtype=np.float32)
        )
        C_csr.sort_indices()
        return {"C_csr": C_csr, "offsets": offsets, "cvs": used_cvs}

    def fit_from_count_cache(self, cache: Dict[str, Any], tr_row_indices: np.ndarray) -> "FastFoldSentenceVectorizer":
        sc = cache["sent_count_cache"] if "sent_count_cache" in cache else cache
        C_csr: sparse.csr_matrix = sc["C_csr"]
        offs: np.ndarray = sc["offsets"]
        cvs: List[CountVectorizer] = sc.get("cvs", [])
        sent_idx_list: List[np.ndarray] = [
            np.arange(int(offs[i]), int(offs[i + 1]), dtype=np.int32)
            for i in np.asarray(tr_row_indices, dtype=np.int64).tolist()
            if int(offs[i + 1]) > int(offs[i])
        ]
        if not sent_idx_list or not cvs:
            self._mode_ = "empty"
            return self

        tr_sidx = np.concatenate(sent_idx_list)
        C_tr = C_csr[tr_sidx]
        n_sents_tr = C_tr.shape[0]
        eff_min_df = min(self.min_df, max(1, n_sents_tr // 4))
        df_tr = np.bincount(C_tr.indices, minlength=C_tr.shape[1])
        max_df_cnt = max(eff_min_df, int(self.max_df_frac * float(n_sents_tr))) if n_sents_tr >= 10 else n_sents_tr
        cand = np.where((df_tr >= eff_min_df) & (df_tr <= max_df_cnt))[0]
        if len(cand) < 4:
            self._mode_ = "empty"
            return self

        # Select top max_total_features strictly by training-fold sublinear TF sum (ties broken lexicographically!)
        if len(cand) > self.max_total_features:
            tf_sum_tr = np.asarray(C_tr[:, cand].sum(axis=0)).ravel().astype(np.float64)
            # Round to 1e-5 before mergesort so float32 accumulation order never alters ties
            order_top = np.lexsort((np.arange(len(cand)), -np.round(tf_sum_tr, 5)))[: self.max_total_features]
            active = np.sort(cand[order_top])
        else:
            active = cand

        self._cvs_ = cvs
        self._active_cols_ = active
        idf_tr = (np.log((1.0 + float(n_sents_tr)) / (1.0 + df_tr[active].astype(np.float64))) + 1.0).astype(np.float32)
        self._idf_tr_ = idf_tr

        X_tr = (C_tr[:, active] @ sparse.diags(idf_tr, format="csr", dtype=np.float32)).tocsr()
        row_nnz = np.diff(X_tr.indptr).astype(np.float32)
        inv_len = np.float32(1.0) / np.sqrt(np.maximum(row_nnz, np.float32(1.0)) + np.float32(2.0))
        X_tr = (sparse.diags(inv_len, format="csr", dtype=np.float32) @ X_tr).tocsr()

        self.V_svd_ = self._randomized_right_svd(X_tr, self.svd_dim, self.n_power_iter, self.seed)
        self._mode_ = "ready"
        return self

    def fit_on_parsed(self, parsed_tr: Sequence[ParsedPassage]) -> "FastFoldSentenceVectorizer":
        n_sents = sum(len(p.raw_sentences) for p in parsed_tr)
        eff_floor = min(self.min_df, max(1, n_sents // 4)) if n_sents > 0 else 1
        local_cache = self.build_raw_count_cache(parsed_tr, min_df_floor=eff_floor)
        return self.fit_from_count_cache(local_cache, np.arange(len(parsed_tr), dtype=np.int64))

    def _project_active_submatrix(self, X_sub: sparse.csr_matrix, lengths: Sequence[int]) -> List[np.ndarray]:
        row_nnz = np.diff(X_sub.indptr).astype(np.float32)
        inv_len = np.float32(1.0) / np.sqrt(np.maximum(row_nnz, np.float32(1.0)) + np.float32(2.0))
        V_weighted = self._idf_tr_[:, None] * self.V_svd_
        E_all = ((X_sub @ V_weighted) * inv_len[:, None]).astype(np.float32, copy=False)
        out: List[np.ndarray] = []
        pos = 0
        for L in lengths:
            out.append(E_all[pos : pos + L])
            pos += L
        return out

    def transform_parsed(self, parsed_seq: Sequence[ParsedPassage]) -> List[np.ndarray]:
        if getattr(self, "_mode_", "empty") != "ready":
            return [np.zeros((len(p.raw_sentences), self.svd_dim), dtype=np.float32) for p in parsed_seq]

        flat_sents: List[str] = []
        lengths: List[int] = []
        for p in parsed_seq:
            flat_sents.extend(p.raw_sentences)
            lengths.append(len(p.raw_sentences))
        if not flat_sents:
            return [np.zeros((0, self.V_svd_.shape[1]), dtype=np.float32) for _ in parsed_seq]

        blocks: List[sparse.csr_matrix] = []
        for cv in self._cvs_:
            Xm = cv.transform(flat_sents).tocsr().astype(np.float32, copy=False)
            Xm.data = (1.0 + np.log(np.maximum(Xm.data, 1.0))).astype(np.float32)
            blocks.append(Xm)
        C_ev = blocks[0] if len(blocks) == 1 else sparse.hstack(blocks, format="csr", dtype=np.float32)
        C_ev.sort_indices()
        X_sub = C_ev[:, self._active_cols_]
        return self._project_active_submatrix(X_sub, lengths)

    def transform_from_count_cache(self, cache: Dict[str, Any], row_indices: np.ndarray) -> List[np.ndarray]:
        sc = cache["sent_count_cache"] if "sent_count_cache" in cache else cache
        r_arr = np.asarray(row_indices, dtype=np.int64)
        offs: np.ndarray = sc["offsets"]
        if getattr(self, "_mode_", "empty") != "ready":
            return [np.zeros((int(offs[i + 1] - offs[i]), self.svd_dim), dtype=np.float32) for i in r_arr.tolist()]

        C_csr: sparse.csr_matrix = sc["C_csr"]
        sent_slices: List[np.ndarray] = []
        lengths: List[int] = []
        for i in r_arr.tolist():
            s0, s1 = int(offs[i]), int(offs[i + 1])
            lengths.append(s1 - s0)
            if s1 > s0:
                sent_slices.append(np.arange(s0, s1, dtype=np.int32))
        if not sent_slices:
            return [np.zeros((0, self.V_svd_.shape[1]), dtype=np.float32) for _ in lengths]

        all_s = np.concatenate(sent_slices)
        X_sub = C_csr[all_s][:, self._active_cols_]
        return self._project_active_submatrix(X_sub, lengths)


class Scale3BSemanticPhasePseudoMarkov:
    """
    Scale 3B — Topic-Invariant Semantic Phase-Space Trajectory Pseudo-Markov Chain (`K_s = 8` states).

    Every feature, state assignment, ergodic metric, and 18-class generative Markov LLR score
    is computed strictly through `compute_rotation_invariant_gram_geometry(E)` (`K = E @ E.T`),
    guaranteeing `< 1e-13 < 1e-12` orthogonal-rotation invariance `E -> E @ Q` for all `Q in O(d)`!
    """

    n_states: int = N_SCALE3B_STATES
    state_names: Tuple[str, ...] = SCALE3B_SEM_STATE_NAMES

    def __init__(
        self,
        n_classes: int = 18,
        svd_dim: int = 48,
        tau_phase: float = 1.35,
        kappa1: float = 7.0,
        bg_prior: float = 1.0,
        length_alpha: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.n_classes = int(n_classes)
        self.svd_dim = int(svd_dim)
        self.tau_phase = float(tau_phase)
        self.kappa1 = float(kappa1)
        self.bg_prior = float(bg_prior)
        self.length_alpha = float(length_alpha)
        self.seed = int(seed)

        self.sent_vec_ = FastFoldSentenceVectorizer(svd_dim=svd_dim, seed=seed)
        self.z_mean_: np.ndarray = np.zeros(7, dtype=np.float64)
        self.z_std_: np.ndarray = np.ones(7, dtype=np.float64)
        self.prototypes_: np.ndarray = _CANONICAL_PHASE_PROTOTYPES.copy()
        self.head_ = DualStreamSingletonSafeClassifier(n_classes=n_classes, shrinkage=0.22, qda_weight=0.12)
        self.gen_cal_ = _DirectGenerativeLLRCalibrator(n_classes=n_classes)
        self.is_fitted_: bool = False

    def _soft_phase_responsibilities(self, Z_steps: np.ndarray) -> np.ndarray:
        """Maps `(S, 7)` raw phase steps to smooth `(S, 8)` soft Voronoi state responsibilities."""
        if len(Z_steps) == 0:
            return np.zeros((0, self.n_states), dtype=np.float64)
        Zs = np.clip((Z_steps - self.z_mean_[None, :]) / self.z_std_[None, :], -5.0, 5.0)
        # Squared Euclidean distance to 8 prototypes
        diff = Zs[:, None, :] - self.prototypes_[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        return softmax(-d2 / self.tau_phase, axis=-1)

    def encode_from_sentence_vectors(self, E: np.ndarray) -> np.ndarray:
        """Returns hard discrete `0..7` Semantic-Motion state sequence from sentence embeddings `E`."""
        Z_steps, _ = compute_rotation_invariant_gram_geometry(E)
        W = self._soft_phase_responsibilities(Z_steps)
        if len(W) == 0:
            return np.zeros(0, dtype=np.int16)
        return np.argmax(W, axis=1).astype(np.int16)

    def encode(self, text: Any) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Fit Scale3BSemanticPhasePseudoMarkov before calling encode(text).")
        p = parse_hierarchical_passage(text)
        E_list = self.sent_vec_.transform_parsed([p])
        return self.encode_from_sentence_vectors(E_list[0])

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Fit Scale3BSemanticPhasePseudoMarkov before calling encode_batch(texts).")
        parsed = parse_passage_batch(texts)
        E_list = self.sent_vec_.transform_parsed(parsed)
        return [self.encode_from_sentence_vectors(E) for E in E_list]

    def _extract_phase_markov_pack_from_geom(
        self,
        Z_steps: np.ndarray,
        geom_22: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Builds `104-D` static+ergodic Semantic-Motion feature vector + soft Markov counts `(w_init, N_soft, S)`
        strictly from `(Z_steps, geom_22)` (`100%` `O(d)`-rotation-invariant to `< 1e-13`!).
          - `[0..63]`  (64): 8x8 Soft Freeman-Tukey Semantic-Motion transition matrix
          - `[64..71]`  (8): 8 Soft state occupancies
          - `[72..79]`  (8): Soft opening motion state `w_1`
          - `[80..101]`(22): Continuous Gram manifold, return-to-thesis, curvature & novelty features
          - `[102..103]`(2): Semantic-Motion entropy rate & Fill (1991) singular-value mixing time
        """
        Ks = self.n_states  # 8
        feat = np.zeros(104, dtype=np.float64)
        feat[80:102] = geom_22

        W = self._soft_phase_responsibilities(Z_steps)
        S = len(W)
        w_init = np.zeros(Ks, dtype=np.float64)
        N_soft = np.zeros((Ks, Ks), dtype=np.float64)
        if S == 0:
            return feat.astype(np.float32), w_init, N_soft, 0

        w_init = W[0].copy()
        occ_s = np.sum(W, axis=0)
        if S >= 2:
            N_soft = W[:-1].T @ W[1:]

        feat[0:64] = _freeman_tukey_rates(N_soft, float(max(S - 1, 0)), Ks * Ks).ravel()
        feat[64:72] = _freeman_tukey_rates(occ_s, float(S), Ks)
        feat[72:80] = w_init

        P_sem = (N_soft + 0.12) / (np.sum(N_soft, axis=1, keepdims=True) + 0.12 * Ks)
        pi_sem = _stationary_dist(P_sem)
        H_sem = float(-np.sum(pi_sem[:, None] * P_sem * np.log(np.clip(P_sem, 1e-12, 1.0))))
        mix_gap = _fill_singular_mixing_gap(P_sem, pi_sem)
        feat[102] = H_sem
        feat[103] = math.log1p(1.0 / max(mix_gap, 0.05))  # Smooth Fill mixing time log(1 + tau_mix)
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0), w_init, N_soft, S

    def _kernels_from_counts(
        self,
        init_c: np.ndarray,
        n1_c: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eps = 1e-12
        Ks = self.n_states

        init_0 = (init_c.sum(axis=0) + 0.5) / (init_c.sum() + 0.5 * Ks)
        Pc_init = (init_c + self.kappa1 * init_0[None, :]) / np.maximum(
            init_c.sum(axis=-1, keepdims=True) + self.kappa1, eps
        )
        lr_init = np.log(np.clip(Pc_init, eps, 1.0)) - np.log(np.clip(init_0[None, :], eps, 1.0))

        pi0 = init_c.sum(axis=0) + n1_c.sum(axis=(0, 2)) + 0.5
        pi0 /= np.maximum(pi0.sum(), eps)

        n1_0 = n1_c.sum(axis=0)
        P0_1 = (n1_0 + self.bg_prior * pi0[None, :]) / np.maximum(
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior, eps
        )
        Pc_1 = (n1_c + self.kappa1 * P0_1[None, :, :]) / np.maximum(
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1, eps
        )
        lr1 = np.log(np.clip(Pc_1, eps, 1.0)) - np.log(np.clip(P0_1[None, :, :], eps, 1.0))
        return lr_init, lr1, Pc_1, P0_1

    def _score_llr(
        self,
        s_counts: Sequence[Tuple[np.ndarray, np.ndarray, int]],
        lr_init: np.ndarray,
        lr1: np.ndarray,
    ) -> np.ndarray:
        N = len(s_counts)
        C = self.n_classes
        out = np.zeros((N, C), dtype=np.float32)
        lr1_flat = lr1.reshape(C, -1)
        for i, (wi, ns, S) in enumerate(s_counts):
            if S <= 0:
                continue
            sc = (lr_init @ wi) + (lr1_flat @ ns.ravel())
            sc -= np.mean(sc)
            out[i] = (sc / (float(S) ** self.length_alpha)).astype(np.float32)
        return out

    def extract_from_sentence_vectors(self, E: np.ndarray) -> np.ndarray:
        """
        Extracts the full `(104 + C) = 122-D` Scale-3B feature + generative LLR vector for a single
        passage's `(k, d)` sentence embedding matrix `E` (`float64` precision for `< 1e-13` `O(d)` invariance!).
        """
        if not self.is_fitted_:
            raise RuntimeError("Fit Scale3BSemanticPhasePseudoMarkov before extract_from_sentence_vectors.")
        Z_steps, geom_22 = compute_rotation_invariant_gram_geometry(E)
        feat104, wi, ns, S = self._extract_phase_markov_pack_from_geom(Z_steps, geom_22)
        llr = np.zeros(self.n_classes, dtype=np.float64)
        if S > 0:
            sc = (self.lr_init_ @ wi) + (self.lr1_.reshape(self.n_classes, -1) @ ns.ravel())
            sc -= np.mean(sc)
            llr = sc / (float(S) ** self.length_alpha)
        return np.concatenate([feat104.astype(np.float64), llr])

    def _fit_phase_quantizer_and_markov(
        self,
        E_list_tr: Sequence[np.ndarray],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.asarray(y_tr, dtype=np.int64)
        N = len(E_list_tr)
        C = self.n_classes
        Ks = self.n_states

        geoms_tr = [compute_rotation_invariant_gram_geometry(E) for E in E_list_tr]
        nonempty_z = [z for z, _ in geoms_tr if len(z) > 0]
        if nonempty_z:
            Z_all = np.vstack(nonempty_z)
            self.z_mean_ = np.mean(Z_all, axis=0)
            self.z_std_ = np.maximum(np.std(Z_all, axis=0), 1e-4)

            # Damped 1-step Empirical-Bayes prototype adaptation strictly on active training fold
            Zs_all = np.clip((Z_all - self.z_mean_[None, :]) / self.z_std_[None, :], -5.0, 5.0)
            d2_0 = np.sum((Zs_all[:, None, :] - _CANONICAL_PHASE_PROTOTYPES[None, :, :]) ** 2, axis=-1)
            W0 = softmax(-d2_0 / self.tau_phase, axis=-1)
            w_sum = np.sum(W0, axis=0)[:, None]
            emp_proto = (W0.T @ Zs_all) / np.maximum(w_sum, 1.0)
            # Keep 65% canonical semantic anchor + 35% fold empirical geometry so state names stay exact!
            self.prototypes_ = 0.65 * _CANONICAL_PHASE_PROTOTYPES + 0.35 * emp_proto
        else:
            self.z_mean_ = np.zeros(7, dtype=np.float64)
            self.z_std_ = np.ones(7, dtype=np.float64)
            self.prototypes_ = _CANONICAL_PHASE_PROTOTYPES.copy()

        X_stat = np.zeros((N, 104), dtype=np.float32)
        s_counts: List[Tuple[np.ndarray, np.ndarray, int]] = []
        init_tot = np.zeros((C, Ks), dtype=np.float64)
        n1_tot = np.zeros((C, Ks, Ks), dtype=np.float64)

        for i, ((z_st, gm), ci) in enumerate(zip(geoms_tr, y.tolist())):
            f104, wi, ns, S = self._extract_phase_markov_pack_from_geom(z_st, gm)
            X_stat[i] = f104.astype(np.float32)
            s_counts.append((wi, ns, S))
            init_tot[ci] += wi
            n1_tot[ci] += ns

        self.init_counts_ = init_tot
        self.trans1_counts_ = n1_tot
        self.lr_init_, self.lr1_, self.Pc_1_, self.P0_1_ = self._kernels_from_counts(init_tot, n1_tot)

        pids = np.asarray(prompt_ids_tr, dtype=object)
        oof_llr = np.zeros((N, C), dtype=np.float32)
        if len(np.unique(pids)) >= 3 and N >= 2 * C:
            for _, iva in inner_prompt_folds(pids, n_splits=5):
                f_in = np.zeros_like(init_tot)
                f_n1 = np.zeros_like(n1_tot)
                for idx in iva.tolist():
                    ci = int(y[idx])
                    wi, ns, _ = s_counts[idx]
                    f_in[ci] += wi
                    f_n1[ci] += ns
                lri, lr1_f, _, _ = self._kernels_from_counts(init_tot - f_in, n1_tot - f_n1)
                oof_llr[iva] = self._score_llr([s_counts[idx] for idx in iva.tolist()], lri, lr1_f)
        else:
            oof_llr = self._score_llr(s_counts, self.lr_init_, self.lr1_)

        X_abs = np.hstack([X_stat, oof_llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_tr)
        oof_disc_lp = self.head_.fit_with_oof(X_abs, X_ctx, y, groups_tr, pids)
        oof_lp = self.gen_cal_.fit_and_blend_oof(oof_llr, oof_disc_lp, y)
        self.is_fitted_ = True
        return oof_lp, X_abs, X_ctx

    def fit_and_extract_oof(
        self,
        parsed_tr: Sequence[ParsedPassage],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        count_cache: Optional[Dict[str, Any]] = None,
        tr_row_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if count_cache is not None and tr_row_indices is not None:
            self.sent_vec_.fit_from_count_cache(count_cache, tr_row_indices)
            E_tr = self.sent_vec_.transform_from_count_cache(count_cache, tr_row_indices)
        else:
            self.sent_vec_.fit_on_parsed(parsed_tr)
            E_tr = self.sent_vec_.transform_parsed(parsed_tr)
        return self._fit_phase_quantizer_and_markov(E_tr, y_tr, groups_tr, prompt_ids_tr)

    def transform_and_score_from_vectors(
        self,
        E_list_ev: Sequence[np.ndarray],
        groups_ev: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Scale3BSemanticPhasePseudoMarkov must be fitted before transform.")
        N = len(E_list_ev)
        if N == 0:
            return (
                np.zeros((0, self.n_classes), dtype=np.float64),
                np.zeros((0, 104 + self.n_classes), dtype=np.float32),
                np.zeros((0, 104 + self.n_classes), dtype=np.float32),
            )
        X_stat = np.zeros((N, 104), dtype=np.float32)
        s_counts: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for i, E in enumerate(E_list_ev):
            z_st, gm = compute_rotation_invariant_gram_geometry(E)
            f104, wi, ns, S = self._extract_phase_markov_pack_from_geom(z_st, gm)
            X_stat[i] = f104.astype(np.float32)
            s_counts.append((wi, ns, S))
        llr = self._score_llr(s_counts, self.lr_init_, self.lr1_)
        X_abs = np.hstack([X_stat, llr]).astype(np.float32)
        X_ctx = apply_bessel_fwl_within_groups(X_abs, groups_ev)
        disc_lp = self.head_.predict_log_proba(X_abs, X_ctx, groups_ev)
        lp = self.gen_cal_.blend_eval(llr, disc_lp)
        return lp, X_abs, X_ctx

    def transform_and_score(
        self,
        parsed_ev: Sequence[ParsedPassage],
        groups_ev: Sequence[Sequence[int]],
        count_cache: Optional[Dict[str, Any]] = None,
        ev_row_indices: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if count_cache is not None and ev_row_indices is not None:
            E_ev = self.sent_vec_.transform_from_count_cache(count_cache, ev_row_indices)
        else:
            E_ev = self.sent_vec_.transform_parsed(parsed_ev)
        return self.transform_and_score_from_vectors(E_ev, groups_ev)


# ---------------------------------------------------------------------------
# 6. Unified All-3-Scales Hierarchical Pseudo-Markov Attributor + Twin Edges
# ---------------------------------------------------------------------------


def _fit_simplex_logprob_coupler(
    streams_tr: Sequence[np.ndarray],
    y_tr: np.ndarray,
    l2_reg: float = 0.025,
) -> Tuple[np.ndarray, float]:
    K = len(streams_tr)
    y = np.asarray(y_tr, dtype=np.int64)
    idx_n = np.arange(len(y))

    def _loss(theta: np.ndarray) -> float:
        w = softmax(theta[:K])
        tau = math.exp(float(np.clip(theta[K], -1.6, 1.6)))
        S = sum(float(w[k]) * streams_tr[k] for k in range(K))
        lp = log_softmax(S / tau, axis=1)
        nll = -float(np.mean(lp[idx_n, y]))
        reg = l2_reg * (float(np.sum(theta[:K] ** 2)) + float(theta[K] ** 2))
        return nll + reg

    res = minimize(_loss, np.zeros(K + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 120})
    return softmax(res.x[:K]), math.exp(float(np.clip(res.x[K], -1.6, 1.6)))


class HierarchicalCladePairScorer:
    """
    Fits 28-pair intra-clade antisymmetric paired-difference projections `w_{ca, cb}^T (z_i - z_j)`
    across 3-scale Markov trajectories strictly on same-prompt pairs inside the active training fold!
    Zero-impact (`0.0`) on `m = 1` singletons; directly targets sibling & distillation-twin clades
    (`claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash`, `Claude`, `Gemini`, `GPT`).
    """

    def __init__(self, ridge_frac: float = 0.42) -> None:
        self.ridge_frac = float(np.clip(ridge_frac, 0.08, 0.85))
        self.med_: np.ndarray = np.zeros(1, dtype=np.float64)
        self.scale_: np.ndarray = np.ones(1, dtype=np.float64)
        self.W_28_: np.ndarray = np.zeros((len(INTRA_CLADE_28_PAIRS), 1), dtype=np.float64)
        self.is_fitted_: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
    ) -> "HierarchicalCladePairScorer":
        Xf = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y_tr, dtype=np.int64)
        d = Xf.shape[1]

        self.med_ = np.median(Xf, axis=0)
        iqr = np.quantile(Xf, 0.75, axis=0) - np.quantile(Xf, 0.25, axis=0)
        sd = np.std(Xf, axis=0)
        self.scale_ = np.where(iqr > 1e-5, iqr / 1.349, np.where(sd > 1e-5, sd, 1.0))
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.0, 6.0)

        cmaps: List[Dict[int, int]] = []
        zw_blocks: List[np.ndarray] = []
        for g in groups_tr:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                zw_blocks.append(Z[ii] - np.mean(Z[ii], axis=0, keepdims=True))
            cm = {int(y[int(i)]): int(i) for i in g}
            if len(cm) >= 2:
                cmaps.append(cm)

        n_pairs = len(INTRA_CLADE_28_PAIRS)
        W = np.zeros((n_pairs, d), dtype=np.float64)
        if not zw_blocks or not cmaps:
            self.W_28_ = W
            self.is_fitted_ = True
            return self

        # Pooled within-prompt paired-difference covariance solved in 1 single batched Cholesky call (50x faster & lower variance!)
        Zw = np.vstack(zw_blocks)
        G_pool = 2.0 * (Zw.T @ Zw) / float(max(len(Zw), 1))
        alpha_lw = _FastCanonicalDiscriminant._ledoit_wolf_shrinkage(math.sqrt(2.0) * Zw, G_pool)
        r_eff = float(np.clip(max(self.ridge_frac, alpha_lw), 0.15, 0.90))
        tr_p = max(float(np.trace(G_pool)) / float(max(d, 1)), 1e-4)
        Reg_pool = (1.0 - r_eff) * G_pool + (r_eff * tr_p + 1e-3) * np.eye(d)

        Mu_mat = np.zeros((d, n_pairs), dtype=np.float64)
        diff_cache: Dict[int, np.ndarray] = {}
        for k28, (ca, cb) in enumerate(INTRA_CLADE_28_PAIRS):
            diffs = [Z[cm[ca]] - Z[cm[cb]] for cm in cmaps if (ca in cm and cb in cm)]
            if len(diffs) >= 10:
                Dk = np.vstack(diffs)
                Mu_mat[:, k28] = np.mean(Dk, axis=0)
                diff_cache[k28] = Dk

        if diff_cache:
            W_raw = solve(Reg_pool, Mu_mat, assume_a="pos").T
            for k28, Dk in diff_cache.items():
                wk = W_raw[k28]
                sd_p = max(float(np.std(np.einsum("nd,d->n", Dk, wk))), 1e-5)
                W[k28] = wk / sd_p

        self.W_28_ = W
        self.is_fitted_ = True
        return self

    def predict_pair_matrix(self, X_ev: np.ndarray, groups_ev: Sequence[Sequence[int]]) -> np.ndarray:
        """Returns group-centered `(N, 28)` pair projection matrix (`0.0` on singletons)."""
        if not self.is_fitted_ or len(X_ev) == 0:
            return np.zeros((len(X_ev), len(INTRA_CLADE_28_PAIRS)), dtype=np.float64)
        Xf = np.nan_to_num(np.asarray(X_ev, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.0, 6.0)
        P_raw = np.einsum("nd,kd->nk", Z, self.W_28_)
        P_c = np.zeros_like(P_raw, dtype=np.float64)
        for g in groups_ev:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                P_c[ii] = P_raw[ii] - np.mean(P_raw[ii], axis=0, keepdims=True)
        return P_c

    def make_pair_fn(self, X_ev: np.ndarray) -> Callable[[int, int, Tuple[int, int]], float]:
        """Returns skew-symmetric `score_pair(i, j, (ca, cb))` compatible with `apply_dynamic_partial_clade_booster`."""
        Xf = np.nan_to_num(np.asarray(X_ev, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.0, 6.0) if len(Xf) > 0 else np.zeros((0, 1))
        P_node = np.einsum("nd,kd->nk", Z, self.W_28_) if len(Xf) > 0 else np.zeros((0, len(INTRA_CLADE_28_PAIRS)))
        p2k = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}

        def _fn(i: int, j: int, pair_ab: Tuple[int, int]) -> float:
            ri, rj = int(i), int(j)
            if ri == rj:
                return 0.0
            ca, cb = int(pair_ab[0]), int(pair_ab[1])
            if ca == cb:
                return 0.0
            pkey = (min(ca, cb), max(ca, cb))
            k28 = p2k.get(pkey)
            if k28 is None:
                return 0.0
            sgn = 1.0 if ca < cb else -1.0
            return float(sgn * (P_node[ri, k28] - P_node[rj, k28]))

        return _fn


class HierarchicalMarkovAttributor:
    """
    Unified 3-Scale (`Scale 1 + Scale 2 + Scale 3A + Scale 3B`) Hierarchical Pseudo-Markov Engine.
    Fits all 4 scale chains + a monolithic cross-scale joint head + leak-free inner-OOF simplex
    coupler + 28-pair intra-clade antisymmetric Markov contrast scorer strictly on the active fold!
    """

    def __init__(self, n_classes: int = 18, svd_dim: int = 48, seed: int = 42) -> None:
        self.n_classes = int(n_classes)
        self.scale1 = Scale1IntraSentencePseudoMarkov(n_classes=n_classes)
        self.scale2 = Scale2FullTextMacroPseudoMarkov(n_classes=n_classes)
        self.scale3a = Scale3AArgumentativePseudoMarkov(n_classes=n_classes)
        self.scale3b = Scale3BSemanticPhasePseudoMarkov(n_classes=n_classes, svd_dim=svd_dim, seed=seed)
        self.compact_joint_head_ = DualStreamSingletonSafeClassifier(n_classes=n_classes, shrinkage=0.25, qda_weight=0.10)
        self.pair_scorer_ = HierarchicalCladePairScorer(ridge_frac=0.45)
        self.coupler_weights_: np.ndarray = np.full(5, 0.20, dtype=np.float64)
        self.coupler_tau_: float = 1.0
        self.is_fitted_: bool = False

    @staticmethod
    def _build_compact_joint_features(
        lp1: np.ndarray,
        lp2: np.ndarray,
        lp3a: np.ndarray,
        lp3b: np.ndarray,
        Xa1: np.ndarray,
        Xa2: np.ndarray,
        Xa3a: np.ndarray,
        Xa3b: np.ndarray,
    ) -> np.ndarray:
        """
        Compact `146-D` cross-scale invariant + inner-OOF log-posterior representation
        (eliminates `688-D` sample-covariance noise and accelerates `joint_head_` Cholesky by `22x`!).
        """
        return np.hstack(
            [
                lp1,
                lp2,
                lp3a,
                lp3b,
                Xa1[:, 146:168],   # 22-D absorbing fundamental hitting times, non-Markovity & time-asymmetry
                Xa2[:, 108:124],   # 16-D early/mid/late JS drift, stationary relaxation & semi-Markov excess
                Xa3a[:, 146:158],  # 12-D dialectical ratios, deductive ordering & rhetorical arrow-of-time
                Xa3b[:, 80:104],   # 24-D O(d)-invariant Gram manifold rank, curvature, thesis surge & Fill mixing
            ]
        ).astype(np.float32)

    @staticmethod
    def precompute_static_dataset_caches(texts_all: Sequence[Any]) -> Dict[str, Any]:
        """
        Precomputes 100% parameter-free, single-passage deterministic parses, static feature arrays,
        and single-passage Markov count matrices (`0` corpus statistics, `0` labels, `0` prompt IDs,
        `0` IDF/SVD!) to accelerate repeated multi-rotation CV.
        """
        parsed_all = parse_passage_batch(texts_all)
        X_s1 = np.vstack([extract_scale1_static_features_one(p) for p in parsed_all]) if parsed_all else np.zeros((0, 168), dtype=np.float32)
        X_s2 = np.vstack([extract_scale2_static_features_one(p) for p in parsed_all]) if parsed_all else np.zeros((0, 132), dtype=np.float32)
        X_s3a = np.vstack([extract_scale3a_static_features_one(p) for p in parsed_all]) if parsed_all else np.zeros((0, 158), dtype=np.float32)
        s1_packed = _pack_scale1_counts_batch(parsed_all)
        s2_packed = _pack_scale2_counts_batch(parsed_all)
        s3a_packed = _pack_scale3a_counts_batch(parsed_all)
        sent_count_cache = FastFoldSentenceVectorizer.build_raw_count_cache(parsed_all)
        return {
            "parsed_all": parsed_all,
            "X_s1_static": X_s1,
            "X_s2_static": X_s2,
            "X_s3a_static": X_s3a,
            "s1_packed": s1_packed,
            "s2_packed": s2_packed,
            "s3a_packed": s3a_packed,
            "sent_count_cache": sent_count_cache,
        }

    def fit_and_extract_oof(
        self,
        texts_or_parsed_tr: Sequence[Any],
        y_tr: Sequence[int],
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        precomputed_cache: Optional[Dict[str, Any]] = None,
        tr_row_indices: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        y = np.asarray(y_tr, dtype=np.int64)
        pids = np.asarray(prompt_ids_tr, dtype=object)

        if precomputed_cache is not None and tr_row_indices is not None:
            r_idx = np.asarray(tr_row_indices, dtype=np.int64)
            parsed_tr = [precomputed_cache["parsed_all"][int(i)] for i in r_idx.tolist()]
            s1_stat = precomputed_cache["X_s1_static"][r_idx]
            s2_stat = precomputed_cache["X_s2_static"][r_idx]
            s3a_stat = precomputed_cache["X_s3a_static"][r_idx]
            s1_pk = _slice_packed_dict(precomputed_cache["s1_packed"], r_idx) if "s1_packed" in precomputed_cache else None
            s2_pk = _slice_packed_dict(precomputed_cache["s2_packed"], r_idx) if "s2_packed" in precomputed_cache else None
            s3a_pk = _slice_packed_dict(precomputed_cache["s3a_packed"], r_idx) if "s3a_packed" in precomputed_cache else None
            c_cache = precomputed_cache["sent_count_cache"]
        else:
            parsed_tr = (
                list(texts_or_parsed_tr)
                if (len(texts_or_parsed_tr) > 0 and isinstance(texts_or_parsed_tr[0], ParsedPassage))
                else parse_passage_batch(texts_or_parsed_tr)
            )
            s1_stat, s2_stat, s3a_stat, s1_pk, s2_pk, s3a_pk, c_cache, r_idx = None, None, None, None, None, None, None, None

        lp1, Xa1, _ = self.scale1.fit_and_extract_oof(parsed_tr, y, groups_tr, pids, static_tr=s1_stat, packed_tr=s1_pk)
        lp2, Xa2, _ = self.scale2.fit_and_extract_oof(parsed_tr, y, groups_tr, pids, static_tr=s2_stat, packed_tr=s2_pk)
        lp3a, Xa3a, _ = self.scale3a.fit_and_extract_oof(parsed_tr, y, groups_tr, pids, static_tr=s3a_stat, packed_tr=s3a_pk)
        lp3b, Xa3b, _ = self.scale3b.fit_and_extract_oof(
            parsed_tr, y, groups_tr, pids, count_cache=c_cache, tr_row_indices=r_idx
        )

        # Compact 146-D cross-scale joint representation
        Xa_joint = self._build_compact_joint_features(lp1, lp2, lp3a, lp3b, Xa1, Xa2, Xa3a, Xa3b)
        Xc_joint = apply_bessel_fwl_within_groups(Xa_joint, groups_tr)
        lp_joint = self.compact_joint_head_.fit_with_oof(Xa_joint, Xc_joint, y, groups_tr, pids)

        streams = [lp1, lp2, lp3a, lp3b, lp_joint]
        self.coupler_weights_, self.coupler_tau_ = _fit_simplex_logprob_coupler(streams, y)
        S_comb = sum(float(self.coupler_weights_[k]) * streams[k] for k in range(5)) / self.coupler_tau_
        lp_comb = log_softmax(S_comb, axis=1)

        # Fit 28-pair intra-clade contrast scorer with leak-free inner 5-fold prompt-grouped OOF on train!
        llr_concat = np.hstack([
            Xa1[:, 168:], Xa2[:, 132:], Xa3a[:, 158:], Xa3b[:, 104:],
            lp1, lp2, lp3a, lp3b,
        ])
        self._llr_slices_ = (168, 132, 158, 104)
        P28_oof = np.zeros((len(y), len(INTRA_CLADE_28_PAIRS)), dtype=np.float64)
        if len(np.unique(pids)) >= 3 and len(y) >= 2 * self.n_classes:
            for itr_p, iva_p in inner_prompt_folds(pids, n_splits=5):
                itr_set = set(itr_p.tolist())
                iva_set = set(iva_p.tolist())
                lmap_tr = {gi: li for li, gi in enumerate(itr_p.tolist())}
                lmap_va = {gi: li for li, gi in enumerate(iva_p.tolist())}
                g_sub_tr = [[lmap_tr[i] for i in g if i in itr_set] for g in groups_tr]
                g_sub_tr = [g for g in g_sub_tr if len(g) >= 2]
                g_sub_va = [[lmap_va[i] for i in g if i in iva_set] for g in groups_tr]
                g_sub_va = [g for g in g_sub_va if g]
                ps_fold = HierarchicalCladePairScorer(ridge_frac=0.45).fit(
                    llr_concat[itr_p], y[itr_p], g_sub_tr
                )
                P28_oof[iva_p] = ps_fold.predict_pair_matrix(llr_concat[iva_p], g_sub_va)
        self.pair_scorer_.fit(llr_concat, y, groups_tr)
        if not np.any(P28_oof):
            P28_oof = self.pair_scorer_.predict_pair_matrix(llr_concat, groups_tr)

        self.is_fitted_ = True
        return {
            "scale1_lp": lp1,
            "scale2_lp": lp2,
            "scale3a_lp": lp3a,
            "scale3b_lp": lp3b,
            "combined_lp": lp_comb,
            "P28_pairs": P28_oof,
        }

    def transform_and_score(
        self,
        texts_or_parsed_ev: Sequence[Any],
        groups_ev: Sequence[Sequence[int]],
        precomputed_cache: Optional[Dict[str, Any]] = None,
        ev_row_indices: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if not self.is_fitted_:
            raise RuntimeError("Fit HierarchicalMarkovAttributor before transform_and_score.")
        if len(texts_or_parsed_ev) == 0 and (ev_row_indices is None or len(ev_row_indices) == 0):
            z0 = np.zeros((0, self.n_classes), dtype=np.float64)
            return {
                "scale1_lp": z0, "scale2_lp": z0, "scale3a_lp": z0, "scale3b_lp": z0,
                "combined_lp": z0, "P28_pairs": np.zeros((0, len(INTRA_CLADE_28_PAIRS))),
                "pair_fn": lambda i, j, ab: 0.0,
            }

        if precomputed_cache is not None and ev_row_indices is not None:
            r_idx = np.asarray(ev_row_indices, dtype=np.int64)
            parsed_ev = [precomputed_cache["parsed_all"][int(i)] for i in r_idx.tolist()]
            s1_stat = precomputed_cache["X_s1_static"][r_idx]
            s2_stat = precomputed_cache["X_s2_static"][r_idx]
            s3a_stat = precomputed_cache["X_s3a_static"][r_idx]
            s1_pk = _slice_packed_dict(precomputed_cache["s1_packed"], r_idx) if "s1_packed" in precomputed_cache else None
            s2_pk = _slice_packed_dict(precomputed_cache["s2_packed"], r_idx) if "s2_packed" in precomputed_cache else None
            s3a_pk = _slice_packed_dict(precomputed_cache["s3a_packed"], r_idx) if "s3a_packed" in precomputed_cache else None
            c_cache = precomputed_cache["sent_count_cache"]
        else:
            parsed_ev = (
                list(texts_or_parsed_ev)
                if (len(texts_or_parsed_ev) > 0 and isinstance(texts_or_parsed_ev[0], ParsedPassage))
                else parse_passage_batch(texts_or_parsed_ev)
            )
            s1_stat, s2_stat, s3a_stat, s1_pk, s2_pk, s3a_pk, c_cache, r_idx = None, None, None, None, None, None, None, None

        lp1, Xa1, _ = self.scale1.transform_and_score(parsed_ev, groups_ev, static_ev=s1_stat, packed_ev=s1_pk)
        lp2, Xa2, _ = self.scale2.transform_and_score(parsed_ev, groups_ev, static_ev=s2_stat, packed_ev=s2_pk)
        lp3a, Xa3a, _ = self.scale3a.transform_and_score(parsed_ev, groups_ev, static_ev=s3a_stat, packed_ev=s3a_pk)
        lp3b, Xa3b, _ = self.scale3b.transform_and_score(
            parsed_ev, groups_ev, count_cache=c_cache, ev_row_indices=r_idx
        )

        Xa_joint = self._build_compact_joint_features(lp1, lp2, lp3a, lp3b, Xa1, Xa2, Xa3a, Xa3b)
        Xc_joint = apply_bessel_fwl_within_groups(Xa_joint, groups_ev)
        lp_joint = self.compact_joint_head_.predict_log_proba(Xa_joint, Xc_joint, groups_ev)

        streams = [lp1, lp2, lp3a, lp3b, lp_joint]
        S_comb = sum(float(self.coupler_weights_[k]) * streams[k] for k in range(5)) / self.coupler_tau_
        lp_comb = log_softmax(S_comb, axis=1)

        llr_concat = np.hstack([
            Xa1[:, 168:], Xa2[:, 132:], Xa3a[:, 158:], Xa3b[:, 104:],
            lp1, lp2, lp3a, lp3b,
        ])
        P28_ev = self.pair_scorer_.predict_pair_matrix(llr_concat, groups_ev)
        pair_fn = self.pair_scorer_.make_pair_fn(llr_concat)

        return {
            "scale1_lp": lp1,
            "scale2_lp": lp2,
            "scale3a_lp": lp3a,
            "scale3b_lp": lp3b,
            "combined_lp": lp_comb,
            "P28_pairs": P28_ev,
            "pair_fn": pair_fn,
        }


# ---------------------------------------------------------------------------
# 7. Interpretable Behavioral Motif Table Extractor Across LLM Families & Twins
# ---------------------------------------------------------------------------


def _top_log_odds_transitions(
    counts_group: np.ndarray,
    counts_bg: np.ndarray,
    state_names: Sequence[str],
    top_k: int = 3,
    min_bg_count: float = 12.0,
    kappa: float = 8.0,
) -> List[Dict[str, Any]]:
    """Extracts top distinctive `u -> v` Markov transitions ranked by empirical-Bayes log-odds * sqrt(support)."""
    K = len(state_names)
    eps = 1e-12
    pi0 = (counts_bg.sum(axis=1) + 0.5) / max(float(counts_bg.sum()) + 0.5 * K, eps)
    P0 = (counts_bg + 1.0 * pi0[None, :]) / np.maximum(counts_bg.sum(axis=1, keepdims=True) + 1.0, eps)
    joint0 = pi0[:, None] * P0

    pi_g = (counts_group.sum(axis=1) + 2.0 * pi0) / max(float(counts_group.sum()) + 2.0, eps)
    Pg = (counts_group + kappa * P0) / np.maximum(counts_group.sum(axis=1, keepdims=True) + kappa, eps)
    joint_g = pi_g[:, None] * Pg

    scored: List[Tuple[float, float, int, int]] = []
    for u in range(K):
        for v in range(K):
            if counts_bg[u, v] < min_bg_count or counts_group[u, v] < 2.0:
                continue
            lo = float(np.log(np.clip(joint_g[u, v], eps, 1.0) / np.clip(joint0[u, v], eps, 1.0)))
            if lo <= 0.02:
                continue
            score = lo * math.sqrt(math.log1p(float(counts_group[u, v])))
            scored.append((score, lo, u, v))
    scored.sort(reverse=True)

    out: List[Dict[str, Any]] = []
    for _, lo, u, v in scored[:top_k]:
        out.append(
            {
                "motif": f"{state_names[u]} -> {state_names[v]}",
                "log_odds_vs_corpus": round(lo, 3),
                "cond_prob": round(float(Pg[u, v]), 4),
                "count": round(float(counts_group[u, v]), 1),
            }
        )
    return out


def _top_2step_arg_motifs(
    n2_group: np.ndarray,
    n2_bg: np.ndarray,
    state_names: Sequence[str],
    top_k: int = 2,
    min_bg_count: float = 10.0,
) -> List[Dict[str, Any]]:
    tot_g = max(float(n2_group.sum()), 1.0)
    tot_0 = max(float(n2_bg.sum()), 1.0)
    K = len(state_names)
    scored: List[Tuple[float, float, int, int, int]] = []
    for h in range(K):
        for u in range(K):
            for v in range(K):
                if n2_bg[h, u, v] < min_bg_count or n2_group[h, u, v] < 2.0:
                    continue
                rg = (n2_group[h, u, v] + 1.0) / (tot_g + 20.0)
                r0 = (n2_bg[h, u, v] + 1.0) / (tot_0 + 20.0)
                lo = float(math.log(rg / r0))
                if lo > 0.05:
                    scored.append((lo * math.sqrt(math.log1p(float(n2_group[h, u, v]))), lo, h, u, v))
    scored.sort(reverse=True)
    return [
        {
            "triad_motif": f"{state_names[h]} -> {state_names[u]} -> {state_names[v]}",
            "log_odds_vs_corpus": round(lo, 3),
            "count": round(float(n2_group[h, u, v]), 1),
        }
        for _, lo, h, u, v in scored[:top_k]
    ]


def extract_behavioral_motif_tables(
    attributor: HierarchicalMarkovAttributor,
    X_s1_static: np.ndarray,
    X_s2_static: np.ndarray,
    X_s3a_static: np.ndarray,
    E_list: Sequence[np.ndarray],
    y_int: np.ndarray,
    classes: Sequence[str] = SORTED_18_MODELS,
) -> Dict[str, Any]:
    """
    Produces human-interpretable behavioral & Markov-motif summary tables per LLM Lab Family
    (`Anthropic`, `Google`, `Moonshot`, `OpenAI`, `Qwen`, `ZAI`) AND per individual model in
    the Distillation-Twin Triad (`claude-fable-5`, `glm-5.3`, `glm-5.3-flash`).
    """
    cls_names = [str(c) for c in classes]
    cls_labs = get_labs(cls_names)
    uniq_labs = sorted(set(cls_labs.tolist()))

    s1_bg = attributor.scale1.trans1_counts_.sum(axis=0)
    s1_skip_bg = attributor.scale1.trans2_skip_counts_.sum(axis=0)
    s2_bg = attributor.scale2.trans_hom_counts_.sum(axis=0)
    s3a_bg = attributor.scale3a.trans1_counts_.sum(axis=0)
    s3a_tri_bg = attributor.scale3a.trans2_counts_.sum(axis=0)
    s3b_bg = attributor.scale3b.trans1_counts_.sum(axis=0)

    # Pre-extract continuous Scale-3B trajectory metrics per row
    geoms = [compute_rotation_invariant_gram_geometry(E)[1] for E in E_list]
    G_arr = np.vstack(geoms) if geoms else np.zeros((len(y_int), 22))

    def _summarize_subset(cls_indices: Sequence[int]) -> Dict[str, Any]:
        c_idx = np.asarray(cls_indices, dtype=np.int64)
        row_mask = np.isin(y_int, c_idx)

        # Average counts per class in the family so multi-model labs are balanced fairly
        s1_c = attributor.scale1.trans1_counts_[c_idx].mean(axis=0) * len(c_idx)
        s1_sk = attributor.scale1.trans2_skip_counts_[c_idx].mean(axis=0) * len(c_idx)
        s2_c = attributor.scale2.trans_hom_counts_[c_idx].mean(axis=0) * len(c_idx)
        s3a_c = attributor.scale3a.trans1_counts_[c_idx].mean(axis=0) * len(c_idx)
        s3a_t = attributor.scale3a.trans2_counts_[c_idx].mean(axis=0) * len(c_idx)
        s3b_c = attributor.scale3b.trans1_counts_[c_idx].mean(axis=0) * len(c_idx)

        n_trans = N_SCALE1_STATES - 1
        sm = s1_c[:n_trans, :].copy() + 0.05
        sm[:, S1_EOS] += 0.05
        P_abs = sm / np.sum(sm, axis=1, keepdims=True)
        tau_eos = solve(np.eye(n_trans) - P_abs[:, :n_trans], np.ones(n_trans))

        return {
            "scale1_word_in_sentence": {
                "top_1st_order_transitions": _top_log_odds_transitions(s1_c, s1_bg, SCALE1_WORD_STATE_NAMES, top_k=3),
                "top_lag2_skip_transitions": _top_log_odds_transitions(s1_sk, s1_skip_bg, SCALE1_WORD_STATE_NAMES, top_k=2),
                "expected_tokens_to_eos": round(float(tau_eos[S1_BOS]), 2),
                "mean_time_asymmetry_dkl": round(float(np.mean(X_s1_static[row_mask, 162])) if np.any(row_mask) else 0.0, 4),
            },
            "scale2_full_text_macro": {
                "top_macro_transitions": _top_log_odds_transitions(s2_c, s2_bg, SCALE2_MACRO_STATE_NAMES, top_k=3, min_bg_count=6.0),
                "mean_early_vs_late_js_drift": round(float(np.mean(X_s2_static[row_mask, 110])) if np.any(row_mask) else 0.0, 4),
                "mean_semi_markov_run_length": round(float(np.mean(X_s2_static[row_mask, 117])) if np.any(row_mask) else 0.0, 3),
                "semi_markov_excess_dwell": round(float(np.mean(X_s2_static[row_mask, 122])) if np.any(row_mask) else 0.0, 4),
            },
            "scale3a_argumentative_moves": {
                "top_1step_move_transitions": _top_log_odds_transitions(s3a_c, s3a_bg, SCALE3A_ARG_STATE_NAMES, top_k=3, min_bg_count=8.0),
                "top_2step_rhetorical_triads": _top_2step_arg_motifs(s3a_t, s3a_tri_bg, SCALE3A_ARG_STATE_NAMES, top_k=2, min_bg_count=6.0),
                "concession_to_rebuttal_prob": round(float(np.mean(X_s3a_static[row_mask, 147])) if np.any(row_mask) else 0.0, 4),
                "clauses_per_sentence": round(float(np.mean(X_s3a_static[row_mask, 146])) if np.any(row_mask) else 0.0, 3),
            },
            "scale3b_semantic_phase_space": {
                "top_phase_motion_transitions": _top_log_odds_transitions(s3b_c, s3b_bg, SCALE3B_SEM_STATE_NAMES, top_k=3, min_bg_count=5.0),
                "mean_local_coherence": round(float(np.mean(G_arr[row_mask, 6])) if np.any(row_mask) else 0.0, 4),
                "mean_thesis_anchoring": round(float(np.mean(G_arr[row_mask, 8])) if np.any(row_mask) else 0.0, 4),
                "return_to_thesis_surge_rate": round(float(np.mean(G_arr[row_mask, 10])) if np.any(row_mask) else 0.0, 4),
                "mean_turning_angle_deg": round(float(np.mean(G_arr[row_mask, 11]) * (180.0 / math.pi)) if np.any(row_mask) else 0.0, 2),
                "von_neumann_effective_rank_ratio": round(float(np.mean(G_arr[row_mask, 4])) if np.any(row_mask) else 0.0, 4),
            },
        }

    per_lab = {
        str(lab): _summarize_subset([i for i, lb in enumerate(cls_labs.tolist()) if lb == lab])
        for lab in uniq_labs
    }
    twin_names = ("claude-fable-5", "glm-5.3", "glm-5.3-flash")
    c2i = {c: i for i, c in enumerate(cls_names)}
    per_twin = {tn: _summarize_subset([c2i[tn]]) for tn in twin_names if tn in c2i}

    return {
        "per_llm_lab_family": per_lab,
        "distillation_twin_triad_profiles": per_twin,
    }
