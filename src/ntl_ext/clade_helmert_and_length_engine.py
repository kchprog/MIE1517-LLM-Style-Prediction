r"""
Exact Clade-Level Sherman-Morrison Helmert Contrast Covariance, Conditional Poisson
Formatting Likelihood, and Pure Within-Prompt Length-Regime Voice Engine
(`src/ntl_ext/clade_helmert_and_length_engine.py`).

Mathematical Architecture (Zero MoE Routers, Exact `m = 1` Singleton Invariance):
  1. **Exact Prompt-Cancelled $k!$-Permutation Helmert + External-Reference Contrast Covariance:**
     For any sibling clade $A = \{c_1, \dots, c_k\}$ ($k \in \{3, 4, 5\}$, $k! \le 120$) assigned to
     cluster rows $A_{\text{rows}} \subset G$ with complement $G \setminus A_{\text{rows}}$, let
     $r_G = \frac{1}{|G \setminus A_{\text{rows}}|}\sum_{j \notin A_{\text{rows}}} z_j$ be the external
     other-models prompt reference. By orthogonal Helmert completion $Q_k = [H_k; k^{-1/2}\mathbf{1}_k^\top] \in O(k)$
     and the Sherman-Morrison identity, the joint Gaussian log-likelihood of the $(k-1)$ internal Helmert
     contrasts $D_{1:k-1}(\pi) = H_k z_{\pi(A)}$ and external contrast $D_k = \bar{z}_{A_{\text{rows}}} - r_G$
     under length-heteroscedastic residual variances $v_{c, m}(T) = a_{c, m} + b_{c, m} / T$ reduces in
     $O(k \cdot d)$ closed-form scalar arithmetic (zero matrix inversions!) to:
       ell_Helm(pi) = -0.5 * sum_{m=1}^d [
           sum_{c in A} w_{c,m} r_{c,m}^2
           - (v_{ref,m} * (sum_{c in A} w_{c,m} r_{c,m})^2) / (1 + v_{ref,m} * sum_{c in A} w_{c,m})
           - sum_{c in A} log(w_{c,m}) + log(1 + v_{ref,m} * sum_{c in A} w_{c,m})
       ]
     where $w_{c,m} = 1 / v_{c,m}(T_{\pi(c)})$ and $r_{c,m} = (z_{\pi(c),m} - \mu_{c,m}) - (r_{G,m} - \bar{\mu}_{comp,m})$.
     When $v_{ref,m} \to \infty$ (pure internal Helmert mode, valid even on partial groups $|G| < 18$), the fraction
     becomes $(\sum w_{c,m} r_{c,m})^2 / (\sum w_{c,m})$, cancelling $u_p$ identically while identifying sibling
     variance asymmetry ($v_a \ne v_b \implies K_{12} = (v_a - v_b)/\sqrt{12} \ne 0$)!
  2. **Exact Conditional Multinomial-Poisson Formatting & Typographic Count Likelihood (`ell_count(pi)`):**
     Models 26 sparse punctuation, quote-typography, layout, and markdown counts via
     $K_{i,f} \sim \text{Poisson}(E_i \exp(\alpha_{p,f} + \beta_{y_i,f}))$. Conditioning on clade/group totals
     cancels prompt formatting demand $\alpha_{p,f}$ analytically while preserving zero-count exposure survival.
  3. **Topic-Masked Closed-Class & Typographic Character `(2, 5)` N-Gram Within-Prompt Ridge Scorer:**
     Masks open-class content stems to morphological/length shapes while keeping closed-class function words,
     discourse pivots, clitics, suffixes, whitespace, and punctuation intact — razor-sharp on `36-65w` passages
     with zero topic memorization.
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer


# Four natural sibling clades covering 17 of the 18 competition models (indices in sorted 18-class order):
#  0: claude-fable-5, 1: claude-opus-4-6, 2: claude-opus-4-8, 3: claude-opus-5, 4: claude-sonnet-5,
#  5: gemini-3.1-pro-preview, 6: gemini-3.6-flash, 7: gemini-3.7-flash, 8: gemini-3.8-flash,
#  9: glm-5.3, 10: glm-5.3-flash, 11: gpt-5.5, 12: gpt-5.6-luna, 13: gpt-5.6-sol, 14: gpt-5.6-terra,
# 15: gpt-6-astra, 16: kimi-k3, 17: qwen3.8-max
DEFAULT_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}

# Core 3-model sub-triangles (used as fallback if only 3 of 4/5 clade members are confidently isolated)
FALLBACK_TRIANGLES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Core3": (0, 9, 10),
    "Gemini_Flash3": (6, 7, 8),
    "GPT56_Core3": (12, 13, 14),
}


_CLOSED_CLASS_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "for", "of", "in", "to", "on", "at", "by",
    "with", "from", "into", "onto", "upon", "about", "above", "below", "under", "over", "after", "before",
    "between", "among", "through", "during", "without", "within", "against", "toward", "towards", "across",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "he", "him", "his", "she", "her", "hers", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "this", "that", "these", "those", "there", "here",
    "which", "who", "whom", "whose", "what", "where", "when", "why", "how", "whether", "while", "whereas",
    "if", "unless", "until", "once", "because", "since", "although", "though", "even", "as", "than",
    "however", "therefore", "thus", "hence", "moreover", "furthermore", "additionally", "consequently",
    "instead", "meanwhile", "nevertheless", "nonetheless", "otherwise", "indeed", "overall", "finally",
    "first", "second", "third", "also", "too", "just", "only", "very", "quite", "rather", "simply",
    "merely", "often", "likely", "perhaps", "maybe", "generally", "typically", "usually", "especially",
    "particularly", "specifically", "namely", "not", "no", "never", "neither", "none", "nothing",
    "all", "some", "any", "many", "much", "most", "more", "less", "few", "several", "each", "every",
    "both", "either", "other", "another", "such", "same", "own",
})

_WORD_RE = re.compile(r"[A-Za-z]+|\d+")


def mask_topic_preserve_syntax_and_typography(text: str) -> str:
    """
    Replaces open-class lexical stems with morphological/orthographic shape placeholders while
    preserving 100% of closed-class words, suffixes (`-ing`, `-tion`, `-ly`, `-ed`, `-ous`, `-ive`, `-al`),
    punctuation, Unicode quotes/dashes, whitespace, newlines, and markdown markers!
    """
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0].isdigit():
            return "0" * min(len(tok), 4)
        low = tok.lower()
        if low in _CLOSED_CLASS_WORDS:
            return tok if len(tok) <= 1 or not tok.isupper() else low
        if len(tok) >= 2 and tok.isupper():
            return "AA"
        cap = "C" if tok[0].isupper() else "w"
        suf = ""
        for cand in ("tion", "sion", "ment", "ness", "ance", "ence", "able", "ible", "ing", "ous", "ive", "ize", "ate", "ify", "ful", "ly", "ed", "al", "ic", "er", "es", "s"):
            if len(low) >= len(cand) + 3 and low.endswith(cand):
                suf = "_" + cand
                break
        ln = "s" if len(tok) <= 4 else ("m" if len(tok) <= 7 else "l")
        return f"{cap}{ln}{suf}"

    return _WORD_RE.sub(_repl, str(text))


FORMATTING_COUNT_NAMES: Tuple[str, ...] = (
    "curly_apos", "straight_apos", "curly_dquote", "straight_dquote",
    "em_dash", "en_dash", "spaced_hyphen", "intra_hyphen",
    "semicolon", "colon", "comma", "period", "question", "exclaim", "ellipsis",
    "paren_open", "bracket_open", "double_newline", "single_newline",
    "bullet_line", "numbered_line", "bold_span", "italic_star", "header_line",
    "code_backtick", "digit_group", "allcaps_tok", "contraction_nt",
)


def extract_formatting_counts_and_exposure(texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract `(N, 28)` non-negative integer formatting/typographic event counts `K`
    and `(N,)` word-count exposures `E >= 5.0`.
    """
    n = len(texts)
    f_dim = len(FORMATTING_COUNT_NAMES)
    K = np.zeros((n, f_dim), dtype=np.float64)
    E = np.zeros(n, dtype=np.float64)

    re_intra_hyph = re.compile(r"[A-Za-z]-[A-Za-z]")
    re_bullet = re.compile(r"(?m)^\s*[-*•]\s+")
    re_numlist = re.compile(r"(?m)^\s*\d+[.)]\s+")
    re_bold = re.compile(r"\*\*[^*\n]+\*\*")
    re_hdr = re.compile(r"(?m)^\s*#{1,6}\s+")
    re_dig = re.compile(r"\d+")
    re_caps = re.compile(r"\b[A-Z]{2,}\b")
    re_nt = re.compile(r"(?i)n['\u2019]t\b")
    re_ell = re.compile(r"\.\.\.|\u2026")
    re_dbl_nl = re.compile(r"\n\s*\n")

    for i, raw in enumerate(texts):
        s = str(raw)
        E[i] = max(float(len(s.split())), 5.0)
        dbl_nl = len(re_dbl_nl.findall(s))
        tot_nl = s.count("\n")
        ell = len(re_ell.findall(s))
        bold_n = len(re_bold.findall(s))

        K[i, 0] = s.count("\u2019") + s.count("\u2018")
        K[i, 1] = s.count("'")
        K[i, 2] = s.count("\u201c") + s.count("\u201d")
        K[i, 3] = s.count('"')
        K[i, 4] = s.count("\u2014") + s.count("--")
        K[i, 5] = s.count("\u2013")
        K[i, 6] = s.count(" - ")
        K[i, 7] = len(re_intra_hyph.findall(s))
        K[i, 8] = s.count(";")
        K[i, 9] = s.count(":")
        K[i, 10] = s.count(",")
        K[i, 11] = max(s.count(".") - 3 * ell, 0)
        K[i, 12] = s.count("?")
        K[i, 13] = s.count("!")
        K[i, 14] = ell
        K[i, 15] = s.count("(")
        K[i, 16] = s.count("[")
        K[i, 17] = dbl_nl
        K[i, 18] = max(tot_nl - 2 * dbl_nl, 0)
        K[i, 19] = len(re_bullet.findall(s))
        K[i, 20] = len(re_numlist.findall(s))
        K[i, 21] = bold_n
        K[i, 22] = max(s.count("*") - 4 * bold_n, 0)
        K[i, 23] = len(re_hdr.findall(s))
        K[i, 24] = s.count("`")
        K[i, 25] = len(re_dig.findall(s))
        K[i, 26] = len(re_caps.findall(s))
        K[i, 27] = len(re_nt.findall(s))

    return K, E


class ConditionalPoissonFormattingScorer:
    """
    Exact Penalized Profile-Poisson / Conditional Multinomial Formatting Count Model (Codex Sec 5.2).
    Cancels prompt-specific formatting demand `alpha_{p, f}` both during training and blind group scoring!
    """

    def __init__(self, prior_kappa: float = 8.0, n_classes: int = 18) -> None:
        self.prior_kappa = float(prior_kappa)
        self.n_classes = int(n_classes)
        self.beta_: np.ndarray = np.zeros((n_classes, len(FORMATTING_COUNT_NAMES)), dtype=np.float64)
        self.feat_weights_: np.ndarray = np.ones(len(FORMATTING_COUNT_NAMES), dtype=np.float64)

    def fit(self, texts: Sequence[str], y_int: np.ndarray, prompt_ids: Sequence[Any]) -> "ConditionalPoissonFormattingScorer":
        K, E = extract_formatting_counts_and_exposure(texts)
        return self.fit_from_counts(K, E, y_int, prompt_ids)

    def fit_from_counts(
        self, K: np.ndarray, E: np.ndarray, y_int: np.ndarray, prompt_ids: Sequence[Any]
    ) -> "ConditionalPoissonFormattingScorer":
        C = self.n_classes
        F = K.shape[1]
        pids = np.asarray(prompt_ids)
        _, p_inv = np.unique(pids, return_inverse=True)
        n_p = int(p_inv.max()) + 1

        p_tot_K = np.zeros((n_p, F), dtype=np.float64)
        np.add.at(p_tot_K, p_inv, K)

        c_tot_K = np.zeros((C, F), dtype=np.float64)
        np.add.at(c_tot_K, y_int, K)

        exp_beta = np.ones((C, F), dtype=np.float64)
        for _ in range(8):
            row_rate = E[:, None] * exp_beta[y_int]  # (N, F)
            p_denom = np.zeros((n_p, F), dtype=np.float64)
            np.add.at(p_denom, p_inv, row_rate)
            lam_p = p_tot_K / np.maximum(p_denom, 1e-12)  # (n_p, F)

            expected_c = np.zeros((C, F), dtype=np.float64)
            np.add.at(expected_c, y_int, E[:, None] * lam_p[p_inv])
            exp_beta = (self.prior_kappa + c_tot_K) / np.maximum(self.prior_kappa + expected_c, 1e-12)
            # Center log-rates across classes
            beta_tmp = np.log(np.maximum(exp_beta, 1e-8))
            beta_tmp -= np.mean(beta_tmp, axis=0, keepdims=True)
            exp_beta = np.exp(np.clip(beta_tmp, -2.5, 2.5))

        self.beta_ = np.log(np.maximum(exp_beta, 1e-8))
        self.beta_ -= np.mean(self.beta_, axis=0, keepdims=True)
        # Mild overdispersion dampening: scale down ultra-bursty count features (`1 / sqrt(1 + var_ratio)`)
        disp = np.maximum(np.var(K / E[:, None], axis=0) / np.maximum(np.mean(K / E[:, None], axis=0), 1e-6), 1.0)
        self.feat_weights_ = 1.0 / np.sqrt(np.clip(disp, 1.0, 9.0))
        return self

    def group_unary_loglik(self, K_g: np.ndarray, E_g: np.ndarray) -> np.ndarray:
        """
        Compute prompt-calibrated unary Poisson log-likelihood `(m, C)` inside blind cluster `G` (`m >= 2`):
            ell_{i, c} = sum_f w_f * [ K_{i, f} * beta_{c, f} - E_i * lam_{G, f} * exp(beta_{c, f}) ]
        where `lam_{G, f} = (sum_{j in G} K_{j, f}) / (sum_{j in G} E_j)` is estimated purely from unlabeled `G`!
        """
        lam_g = np.sum(K_g, axis=0) / max(float(np.sum(E_g)), 1e-8)  # (F,)
        w = self.feat_weights_
        wb = self.beta_ * w[None, :]  # (C, F)
        exp_b = np.exp(self.beta_)  # (C, F)
        # Positive count evidence: K_g @ wb.T -> (m, C)
        pos_term = K_g @ wb.T
        # Zero-count / exposure survival penalty: -E_i * sum_f w_f * lam_{G, f} * exp(beta_{c, f})
        surv_per_c = np.sum((w * lam_g)[None, :] * exp_b, axis=1)  # (C,)
        S = pos_term - E_g[:, None] * surv_per_c[None, :]
        return S - np.mean(S, axis=-1, keepdims=True)

    def score_clade_permutations(
        self, K_rows: np.ndarray, E_rows: np.ndarray, clade_classes: Sequence[int], perms: np.ndarray
    ) -> np.ndarray:
        """
        Exact Conditional Multinomial Log-Likelihood across `P = k!` permutations `perms` (`(P, k)` row indices
        for `clade_classes`):
            ell_count(pi) = sum_f w_f * sum_{u=0}^{k-1} K_{pi(u), f} * log( E_{pi(u)} exp(beta_{c_u, f}) / sum_v E_{pi(v)} exp(beta_{c_v, f}) )
        Handles zero-count features naturally (`K == 0` across clade contributes `0.0`)!
        """
        cls = np.asarray(clade_classes, dtype=np.int64)
        tot_f = np.sum(K_rows, axis=0)  # (F,)
        act = np.where(tot_f > 0.0)[0]
        if len(act) == 0:
            return np.zeros(len(perms), dtype=np.float64)

        Ka = K_rows[:, act]  # (k, Fa)
        ba = self.beta_[cls][:, act]  # (k, Fa)
        exp_ba = np.exp(ba)  # (k, Fa)
        wa = self.feat_weights_[act]  # (Fa,)

        # For each perm p in [0..P-1] and position u in [0..k-1], row r = perms[p, u] gets class cls[u]:
        E_perm = E_rows[perms]  # (P, k)
        K_perm = Ka[perms]      # (P, k, Fa)
        num = E_perm[:, :, None] * exp_ba[None, :, :]  # (P, k, Fa)
        denom = np.maximum(np.sum(num, axis=1, keepdims=True), 1e-15)  # (P, 1, Fa)
        log_p = np.log(np.maximum(num, 1e-15)) - np.log(denom)  # (P, k, Fa)
        scores = np.einsum("pkf,f->p", K_perm * log_p, wa)
        return scores - np.mean(scores)


class TopicMaskedSurfaceCharClassifier:
    """
    Topic-Blind Closed-Class + Typographic Character `(2, 5)` N-Gram Within-Prompt Ridge Classifier.
    Fit strictly on `tr55` prompt-centered TF-IDF vectors so open-class topic words cannot leak or overfit!
    """

    def __init__(self, max_features: int = 14000, ridge_alpha: float = 1.25, n_classes: int = 18) -> None:
        self.max_features = int(max_features)
        self.ridge_alpha = float(ridge_alpha)
        self.n_classes = int(n_classes)
        self.vec_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            sublinear_tf=True,
            min_df=3,
            max_features=self.max_features,
            lowercase=False,
        )
        self.W_: Optional[np.ndarray] = None

    def _center_by_groups(self, X: np.ndarray, groups: Sequence[Any]) -> np.ndarray:
        Xc = X.copy()
        g_arr = np.asarray(groups)
        for g in np.unique(g_arr):
            m = g_arr == g
            if int(np.sum(m)) >= 2:
                Xc[m] -= np.mean(Xc[m], axis=0, keepdims=True)
        return Xc

    def fit(self, texts: Sequence[str], y_int: np.ndarray, prompt_ids: Sequence[Any]) -> "TopicMaskedSurfaceCharClassifier":
        masked = [mask_topic_preserve_syntax_and_typography(t) for t in texts]
        X = self.vec_.fit_transform(masked).toarray().astype(np.float64)
        Xc = self._center_by_groups(X, prompt_ids)
        N, D = Xc.shape
        Y = np.zeros((N, self.n_classes), dtype=np.float64)
        Y[np.arange(N), y_int] = 1.0
        Y -= 1.0 / float(self.n_classes)
        # Dual Gram Ridge `(Xc Xc^T + alpha * N_per_c * I)^{-1} Y` since N = 1457 << D = 14000!
        K_gram = Xc @ Xc.T
        reg = self.ridge_alpha * (float(N) / float(self.n_classes))
        A = solve(K_gram + reg * np.eye(N, dtype=np.float64), Y, assume_a="pos")
        self.W_ = (Xc.T @ A).astype(np.float32)  # (D, C)
        return self

    def score_texts(self, texts: Sequence[str], cluster_ids: Optional[Sequence[Any]] = None) -> np.ndarray:
        assert self.W_ is not None
        masked = [mask_topic_preserve_syntax_and_typography(t) for t in texts]
        X = self.vec_.transform(masked).toarray().astype(np.float64)
        if cluster_ids is not None:
            X = self._center_by_groups(X, cluster_ids)
        S = X @ self.W_.astype(np.float64)
        return S - np.mean(S, axis=-1, keepdims=True)


def compute_variance_ratio_directions(
    Sigma_a: np.ndarray, Sigma_b: np.ndarray, rank_pca: int = 72, top_each_tail: int = 6, eps: float = 1e-3
) -> np.ndarray:
    """
    Codex Sec 7: Solve reduced generalized eigenproblem `(Sigma_a + eps I) v = lam (Sigma_b + eps I) v`
    inside the top `rank_pca` eigenspace of `0.5 * (Sigma_a + Sigma_b)`, returning both extremes of `lam`
    where one sibling is consistently much more variable than the other (`(D, 2 * top_each_tail)`).
    """
    S_pool = 0.5 * (Sigma_a + Sigma_b)
    ev, U = eigh(S_pool)
    r = min(rank_pca, len(ev))
    U_top = U[:, -r:]  # (D, r)
    Sa_r = U_top.T @ Sigma_a @ U_top + eps * np.eye(r, dtype=np.float64)
    Sb_r = U_top.T @ Sigma_b @ U_top + eps * np.eye(r, dtype=np.float64)
    Sa_r = 0.5 * (Sa_r + Sa_r.T)
    Sb_r = 0.5 * (Sb_r + Sb_r.T)
    lam, V_r = eigh(Sa_r, Sb_r)
    k = min(top_each_tail, r // 2)
    pick = np.concatenate([np.arange(k), np.arange(r - k, r)])
    W = U_top @ V_r[:, pick]  # (D, 2k)
    nrm = np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    return (W / nrm).astype(np.float32)


def score_sherman_morrison_helmert_clade(
    Z_group: np.ndarray,
    tok_lens_group: np.ndarray,
    clade_rows: np.ndarray,
    clade_classes: Sequence[int],
    mu_clade: np.ndarray,
    var_a_clade: np.ndarray,
    var_b_clade: np.ndarray,
    mu_comp_mean: np.ndarray,
    var_ref_vec: Optional[np.ndarray],
    perms: np.ndarray,
    var_shrink: float = 0.25,
    short_var_inflate: float = 0.0,
    short_tok_cut: float = 145.0,
) -> np.ndarray:
    r"""
    Closed-form exact `O(P * k * d)` Sherman-Morrison evaluation of Codex's Helmert + Other-(18-k) Reference
    Gaussian contrast log-likelihood across all `P = k!` permutations `perms` (`(P, k)` indices into `0..k-1`):
      - `Z_group`: `(m_G, d)` length-detrended projected coordinates for blind group `G`
      - `clade_rows`: `(k,)` row indices in `0..m_G-1` assigned to `clade_classes`
      - `mu_clade`, `var_a_clade`, `var_b_clade`: `(k, d)` pool-estimated class means & heteroscedastic
        variance coefficients `v_{c, m}(T) = a_{c, m} + b_{c, m} * (100.0 / T)`
      - `var_ref_vec`: `(d,)` variance of external other-models reference `r_G` (`None` => pure internal
        Helmert mode $v_{ref} \to \infty$, valid for any group size!).
    """
    k, d = mu_clade.shape
    Z_sub = Z_group[clade_rows].astype(np.float64)  # (k, d)
    T_sub = np.maximum(tok_lens_group[clade_rows].astype(np.float64), 20.0)  # (k,)

    # Heteroscedastic variance matrix V[u, r_pos, m] = v_{c_u, m}(T_{row_{r_pos}})
    inv_t = 100.0 / T_sub  # (k,)
    # Raw variance for class u (0..k-1) placed on clade_row q (0..k-1): (k_cls, k_row, d)
    V_raw = var_a_clade[:, None, :] + var_b_clade[:, None, :] * inv_t[None, :, None]
    v_bar = np.mean(V_raw, axis=0, keepdims=True)  # shrinkage toward isotropic across the k siblings
    V_shrunk = np.maximum((1.0 - var_shrink) * V_raw + var_shrink * v_bar, 1e-5)
    if short_var_inflate > 0.0:
        sh_mult = 1.0 + float(short_var_inflate) * (1.0 - expit((T_sub - float(short_tok_cut)) / 25.0))
        V_shrunk = V_shrunk * sh_mult[None, :, None]

    # Check if external complement reference exists (`|G \ clade_rows| >= 8`)
    all_mask = np.ones(len(Z_group), dtype=bool)
    all_mask[clade_rows] = False
    use_ext_ref = (var_ref_vec is not None) and (int(np.sum(all_mask)) >= 8)
    if use_ext_ref:
        r_G = np.mean(Z_group[all_mask].astype(np.float64), axis=0)  # (d,)
        shift = r_G - mu_comp_mean  # (d,) estimates prompt vector u_p!
        Z_tilde = Z_sub - shift[None, :]  # (k, d)
        scale_ref = (18.0 - float(k)) / float(np.sum(all_mask))
        v_ref = np.maximum(np.asarray(var_ref_vec, dtype=np.float64) * scale_ref, 1e-5)  # (d,)
    else:
        Z_tilde = Z_sub
        v_ref = None

    # Evaluate all P = k! permutations simultaneously in vectorized `(P, k, d)` tensor ops (`k<=5, P<=120, d<=256` -> <0.4ms!)
    P = len(perms)
    cls_idx = np.arange(k)[None, :]  # (1, k)
    Z_p = Z_tilde[perms]  # (P, k, d): row perms[p, u] matched to class u
    R_p = Z_p - mu_clade[None, :, :]  # (P, k, d)
    V_p = V_shrunk[cls_idx, perms, :]  # (P, k, d)
    W_p = 1.0 / V_p  # (P, k, d)

    sum_w_r2 = np.sum(W_p * (R_p * R_p), axis=1)  # (P, d)
    sum_w_r = np.sum(W_p * R_p, axis=1)           # (P, d)
    sum_w = np.sum(W_p, axis=1)                   # (P, d)
    sum_log_v = np.sum(np.log(V_p), axis=1)       # (P, d) == -sum log w

    if use_ext_ref and v_ref is not None:
        denom = 1.0 + v_ref[None, :] * sum_w  # (P, d)
        quad = sum_w_r2 - (v_ref[None, :] * (sum_w_r * sum_w_r)) / denom
        logdet = sum_log_v + np.log(denom)
    else:
        # Exact limit v_ref -> inf: pure (k-1)x(k-1) orthonormal Helmert contrast likelihood!
        quad = sum_w_r2 - (sum_w_r * sum_w_r) / np.maximum(sum_w, 1e-12)
        logdet = sum_log_v + np.log(np.maximum(sum_w, 1e-12))

    ll = -0.5 * np.sum(quad + logdet, axis=1)  # (P,)
    return ll - np.mean(ll)


def refine_group_clades_exact_permutations(
    S_unary_group: np.ndarray,
    M_dp_group: np.ndarray,
    Z_clades_group: Dict[str, np.ndarray],
    tok_lens_group: np.ndarray,
    K_fmt_group: np.ndarray,
    E_fmt_group: np.ndarray,
    helmert_models: Dict[str, Dict[str, Any]],
    fmt_scorer: Optional[ConditionalPoissonFormattingScorer],
    pair_proj_group: Optional[np.ndarray] = None,
    pairs: Sequence[Tuple[int, int]] = (),
    pair_gammas: Optional[np.ndarray] = None,
    w_pair: float = 0.70,
    w_helm: float = 0.06,
    w_fmt: float = 0.15,
    temp_perm: float = 0.65,
    max_clade_Leak_error: float = 0.42,
    var_shrink: float = 0.25,
    use_external_ref: bool = True,
    short_var_inflate: float = 0.0,
    short_tok_cut: float = 145.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Codex Sec 8 Integration:
      1. Starts from `Robust-DP` assignment `preds_0 = hungarian(M_dp_group)` (`|G| >= 2`).
      2. For each trusted sibling clade `A` (or its 3-model core triangle fallback if the 4/5-clade has
         boundary uncertainty `e_A > max_clade_Leak_error`), evaluates ALL `k! <= 120` permutations combining:
           - Pre-DP unary log-odds `S_unary_group` (no double-counting of DP constraints!)
           - `255k`-pool pairwise difference projections
           - Exact Sherman-Morrison Helmert + Other-(18-k) Reference heteroscedastic contrast covariance
           - Exact Conditional Multinomial-Poisson formatting count likelihood
         and updates `preds` & `M_post` on `A_rows` via exact `k!`-permutation MBR (`linear_sum_assignment(-M_A)`).
    """
    m_g, _ = S_unary_group.shape
    rr0, cc0 = linear_sum_assignment(-M_dp_group)
    row_to_cls = {int(r): int(c) for r, c in zip(rr0, cc0)}
    cls_to_row = {int(c): int(r) for r, c in zip(rr0, cc0)}

    preds = np.argmax(S_unary_group, axis=1).astype(np.int64)
    for r, c in row_to_cls.items():
        preds[r] = c
    M_out = M_dp_group.copy()

    if m_g <= 1:
        return preds, M_out

    pair_lookup: Dict[Tuple[int, int], Tuple[int, float]] = {}
    if pair_proj_group is not None and pair_gammas is not None:
        for idx_k, (a, b) in enumerate(pairs):
            if float(pair_gammas[idx_k]) > 0.0:
                pair_lookup[(int(a), int(b))] = (idx_k, float(pair_gammas[idx_k]))

    # Check each primary clade; if 4/5-clade is not cleanly isolated, check its 3-model core triangle!
    clade_schedule: List[Tuple[str, Tuple[int, ...], Optional[Tuple[int, ...]]]] = [
        ("Fable_GLM_Kimi", DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"], FALLBACK_TRIANGLES["Fable_GLM_Core3"]),
        ("Claude_Opus_Sonnet", DEFAULT_SIBLING_CLADES["Claude_Opus_Sonnet"], None),
        ("Gemini_Family", DEFAULT_SIBLING_CLADES["Gemini_Family"], FALLBACK_TRIANGLES["Gemini_Flash3"]),
        ("GPT_Family", DEFAULT_SIBLING_CLADES["GPT_Family"], FALLBACK_TRIANGLES["GPT56_Core3"]),
    ]

    for cname, full_cls, sub3_cls in clade_schedule:
        chosen_cls: Optional[Tuple[int, ...]] = None
        chosen_rows: Optional[np.ndarray] = None
        for cand_cls in ([full_cls] + ([sub3_cls] if sub3_cls is not None else [])):
            if not all(c in cls_to_row for c in cand_cls):
                continue
            r_arr = np.array([cls_to_row[c] for c in cand_cls], dtype=np.int64)
            in_mass = np.sum(M_dp_group[r_arr][:, list(cand_cls)], axis=1)
            e_A = float(np.sum(1.0 - in_mass))
            # Scale allowable boundary leak gently by clade size k (`~0.11 * k`)
            if e_A <= max_clade_Leak_error * (len(cand_cls) / 3.0):
                chosen_cls = cand_cls
                chosen_rows = r_arr
                break

        if chosen_cls is None or chosen_rows is None:
            continue

        k = len(chosen_cls)
        perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)  # (k!, k)
        P = len(perms)

        # 1. Pre-DP unary assignment score
        S_sub_u = S_unary_group[chosen_rows][:, list(chosen_cls)]  # (k_row, k_cls)
        cls_pos = np.arange(k)[None, :]
        sc_total = np.sum(S_sub_u[perms, cls_pos], axis=1)  # (P,)

        # 2. 255k-pool pairwise difference score inside clade
        if w_pair > 0.0 and pair_proj_group is not None and len(pair_lookup) > 0:
            sc_pair = np.zeros(P, dtype=np.float64)
            P_sub = pair_proj_group[chosen_rows]  # (k_row, K_pairs)
            for u in range(k):
                for v in range(u + 1, k):
                    ca, cb = chosen_cls[u], chosen_cls[v]
                    if (ca, cb) in pair_lookup:
                        pk, gm = pair_lookup[(ca, cb)]
                        sc_pair += 0.5 * gm * (P_sub[perms[:, u], pk] - P_sub[perms[:, v], pk])
                    elif (cb, ca) in pair_lookup:
                        pk, gm = pair_lookup[(cb, ca)]
                        sc_pair += 0.5 * gm * (P_sub[perms[:, v], pk] - P_sub[perms[:, u], pk])
            sc_total = sc_total + w_pair * (sc_pair - np.mean(sc_pair))

        # 3. Exact Sherman-Morrison Helmert + External Reference contrast covariance score
        if w_helm > 0.0 and cname in helmert_models and cname in Z_clades_group:
            hm = helmert_models[cname]
            full_map = {c: idx_loc for idx_loc, c in enumerate(hm["classes"])}
            if all(c in full_map for c in chosen_cls):
                sub_loc = [full_map[c] for c in chosen_cls]
                sc_h = score_sherman_morrison_helmert_clade(
                    Z_clades_group[cname],
                    tok_lens_group,
                    chosen_rows,
                    chosen_cls,
                    mu_clade=hm["mu"][sub_loc],
                    var_a_clade=hm["var_a"][sub_loc],
                    var_b_clade=hm["var_b"][sub_loc],
                    mu_comp_mean=hm["mu_comp_mean"],
                    var_ref_vec=hm["var_ref"] if use_external_ref else None,
                    perms=perms,
                    var_shrink=var_shrink,
                    short_var_inflate=short_var_inflate,
                    short_tok_cut=short_tok_cut,
                )
                sc_total = sc_total + w_helm * sc_h

        # 4. Conditional Multinomial-Poisson formatting count likelihood
        if w_fmt > 0.0 and fmt_scorer is not None:
            sc_f = fmt_scorer.score_clade_permutations(
                K_fmt_group[chosen_rows], E_fmt_group[chosen_rows], chosen_cls, perms
            )
            sc_total = sc_total + w_fmt * sc_f

        prob_p = softmax(sc_total / max(temp_perm, 0.08))  # (P,)
        # Exact permutation marginals M_A[row_pos, cls_pos] = sum_{pi: pi(cls_pos)==row_pos} prob(pi)
        M_A = np.zeros((k, k), dtype=np.float64)
        for u in range(k):
            np.add.at(M_A[:, u], perms[:, u], prob_p)

        r_loc, c_loc = linear_sum_assignment(-M_A)
        for rl, cl_i in zip(r_loc, c_loc):
            preds[chosen_rows[rl]] = int(chosen_cls[cl_i])
        # Update clade block of M_out while preserving outside-clade residual probability scale
        in_row_sums = np.sum(M_out[chosen_rows][:, list(chosen_cls)], axis=1, keepdims=True)
        M_out[np.ix_(chosen_rows, list(chosen_cls))] = M_A * np.maximum(in_row_sums, 0.5)

    return preds, M_out
