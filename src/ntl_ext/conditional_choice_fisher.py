"""
Conditional Token-Choice Fisher Scores & Standardized Surprisal Innovation Dynamics
(Zero MoE Gates, Exact Second-Order Exponential-Tilt Generative Log-Likelihood Ratio).

Mathematical Formulation (Codex Peer-Review Ideas #2 & #3):
  1. Opportunity-Conditioned Continuation Model:
     Given causal observer next-token distributions `q_t(v) = P_obs(v | y_{<t})` over
     vocabulary `v in {0, ..., V-1}` along sequence `y_{0:T-1}`, posit for each generator
     class `c in {0, ..., C-1}` a local exponential tilt of the observer policy:
         p_c(v | y_{<t}) = q_t(v) * exp(theta_c^T f_t(v)) / Z_c(y_{<t}),
     where `f_t(v) in R^{D_choice}` (`D_choice = 26`) measures interpretable continuation
     properties (surprisal, dispersion, tail/nucleus rank, entropy- & boundary-stratified
     predictability, punctuation/dash/colon/semicolon choice, contraction/quote orthography,
     discourse-pivot onsets, function-word preference, and BPE subword continuation).

  2. Passage-Level Fisher Score & Local Information Matrix:
     Expanding `log Z_c(y_{<t})` to second order around `theta = 0` yields the passage
     excess-choice score `U_choice(x)` and accumulated opportunity covariance `I_choice(x)`:
         U_choice(x) = sum_{t=0}^{T-1} ( f_t(y_t) - E_{q_t}[f_t(v)] ),
         I_choice(x) = sum_{t=0}^{T-1} Cov_{q_t}[f_t(v)].

  3. Standardized Surprisal Innovation Temporal Organization (Idea #3, `D_temp = 10`):
     Define the standardized martingale-difference surprisal innovation:
         r_t = ( -log q_t(y_t) - H(q_t) ) / sqrt( Var_{q_t}[-log q_t(v)] + eps ).
     Under `y_t ~ q_t`, `E[r_t] = 0` and `Var(r_t) = 1`. We extract 10 zero-mean temporal
     organization statistics with analytical null Fisher information `I_temp(x)`:
       - Hypergeometric-centered burstiness `B = sum_{t=0}^{T-2} b_t b_{t+1} - K(K-1)/T`
         (exact `E_shuffle[B] = 0` conditional on burst count `K = sum_t b_t`),
       - Word-boundary burstiness `B_word` (separating lexical bursts from BPE subwords),
       - Lag-{1, 2, 4, 8} innovation autocorrelations,
       - Orthogonal Legendre trajectory projections `P_1, P_2, P_3`,
       - Sentence-boundary reset innovation jump.

  4. Exact Second-Order Exponential-Tilt Log-Likelihood Ratio (`D = 36`, `0` MoE Gates):
         Delta s_c(x) = theta_c^T U(x) - 0.5 * theta_c^T I(x) theta_c,
     estimated via Hierarchical Empirical-Bayes Fisher-information ridge shrinkage selected
     strictly on prompt-disjoint cross-validation folds.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold


# ---------------------------------------------------------------------------
# 36 Interpretable Feature Names (26 Opportunity-Choice + 10 Temporal-Innovation)
# ---------------------------------------------------------------------------

STATIC_VOCAB_FEATURE_NAMES: Tuple[str, ...] = (
    "punct_comma",
    "punct_em_en_dash",
    "punct_colon",
    "punct_semicolon",
    "punct_terminal",
    "punct_paren_bracket",
    "ortho_contraction",
    "ortho_quote",
    "ortho_capitalized",
    "ortho_newline_bullet",
    "disc_contrast_pivot",
    "disc_epistemic_hedge",
    "disc_additive_causal",
    "lex_function_word",
    "tok_subword_continuation",
)

CHOICE_FEATURE_NAMES: Tuple[str, ...] = (
    "surprisal_excess",
    "surprisal_dispersion_sq",
    "tail_choice_lt0p05",
    "top1_greedy_choice",
    "top5_nucleus_choice",
    "surprisal_high_entropy",
    "surprisal_low_entropy",
    "surprisal_sent_opening",
    "surprisal_sent_interior",
    "surprisal_early_half",
    "surprisal_late_half",
    *STATIC_VOCAB_FEATURE_NAMES,
)

TEMPORAL_FEATURE_NAMES: Tuple[str, ...] = (
    "innov_burstiness_B",
    "innov_burstiness_word_B",
    "innov_autocorr_lag1",
    "innov_autocorr_lag2",
    "innov_autocorr_lag4",
    "innov_autocorr_lag8",
    "innov_legendre_P1",
    "innov_legendre_P2",
    "innov_legendre_P3",
    "innov_sentence_reset_jump",
)

FISHER_CHOICE_FEATURE_NAMES: Tuple[str, ...] = CHOICE_FEATURE_NAMES + TEMPORAL_FEATURE_NAMES
N_CHOICE_FEATURES: int = len(CHOICE_FEATURE_NAMES)       # 26
N_TEMPORAL_FEATURES: int = len(TEMPORAL_FEATURE_NAMES)   # 10
N_TOTAL_FISHER_FEATURES: int = len(FISHER_CHOICE_FEATURE_NAMES)  # 36


# Closed-class lexicons for automatic vocabulary categorization (topic-blind!)
_CONTRAST_PIVOTS = frozenset({
    "however", "but", "yet", "although", "though", "whereas", "instead",
    "nevertheless", "nonetheless", "while", "conversely", "still", "rather",
})
_EPISTEMIC_HEDGES = frozenset({
    "perhaps", "maybe", "likely", "unlikely", "often", "typically", "might",
    "could", "may", "seem", "seems", "appeared", "appears", "arguably",
    "generally", "usually", "possibly", "roughly", "subtle", "somewhat",
})
_ADDITIVE_CAUSAL = frozenset({
    "moreover", "furthermore", "additionally", "besides", "therefore", "thus",
    "hence", "consequently", "accordingly", "because", "since", "indeed", "notably",
})
_FUNCTION_WORDS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "our",
    "their", "his", "her", "its", "i", "you", "we", "they", "he", "she", "it",
    "me", "us", "them", "who", "whom", "whose", "which", "what", "where", "when",
    "in", "on", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "of", "off", "over", "under", "and", "or", "nor", "so", "if", "than",
    "as", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "must", "not",
})
_CONTRACTION_RE = re.compile(
    r"(^['\u2019](?:s|t|re|ve|ll|d|m)$)|(?:n['\u2019]t$)|(?:[a-z]+['\u2019](?:s|re|ve|ll|d|m)$)",
    re.IGNORECASE,
)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-15)


def build_vocab_category_matrix(vocab_tokens: Sequence[str]) -> np.ndarray:
    """
    Classify each token string `v in {0, ..., V-1}` into the 15 interpretable
    topic-blind punctuation, orthographic, discourse, lexical-role, and BPE
    subword-continuation indicators (`shape = (V, 15)`, `float64`).

    Handles standard HuggingFace BPE conventions (`Ġ` / `▁` leading-space markers
    as well as raw decoded strings with leading whitespace).
    """
    V = len(vocab_tokens)
    Phi = np.zeros((V, len(STATIC_VOCAB_FEATURE_NAMES)), dtype=np.float64)

    for v, raw_tok in enumerate(vocab_tokens):
        s = str(raw_tok)
        if not s:
            continue
        # Normalize GPT-2 / Qwen `Ġ` (\u0120), SentencePiece `▁` (\u2581), and `Ċ` (\u010a)
        has_leading_space = s[0] in (" ", "\t", "\u0120", "\u2581")
        s_norm = (
            s.replace("\u0120", " ")
            .replace("\u2581", " ")
            .replace("\u010a", "\n")
        )
        stripped = s_norm.strip()
        alpha_low = re.sub(r"^[^A-Za-z]+|[^A-Za-z'\u2019]+$", "", stripped).lower()

        # 0: punct_comma
        if stripped == "," or (len(stripped) <= 2 and "," in stripped and not alpha_low):
            Phi[v, 0] = 1.0
        # 1: punct_em_en_dash (em dash, en dash, double hyphen, spaced hyphen)
        if (
            "\u2014" in s_norm
            or "\u2013" in s_norm
            or "--" in s_norm
            or s_norm in (" -", " - ")
        ):
            Phi[v, 1] = 1.0
        # 2: punct_colon
        if stripped == ":":
            Phi[v, 2] = 1.0
        # 3: punct_semicolon
        if stripped == ";":
            Phi[v, 3] = 1.0
        # 4: punct_terminal (. ? ! ...)
        if stripped in (".", "?", "!", "...", "?!", "!!", ".\n"):
            Phi[v, 4] = 1.0
        # 5: punct_paren_bracket
        if any(ch in s_norm for ch in ("(", ")", "[", "]")) and not alpha_low:
            Phi[v, 5] = 1.0
        # 6: ortho_contraction
        if _CONTRACTION_RE.search(stripped):
            Phi[v, 6] = 1.0
        # 7: ortho_quote (exclude apostrophe clitics already marked as contractions)
        if any(ch in s_norm for ch in ('"', "\u201c", "\u201d", "\u2018", "``", "''")) or (
            stripped in ("'", "\u2019") and Phi[v, 6] == 0.0
        ):
            Phi[v, 7] = 1.0
        # 8: ortho_capitalized
        if stripped and stripped[0].isupper():
            Phi[v, 8] = 1.0
        # 9: ortho_newline_bullet
        if "\n" in s_norm or s_norm in ("- ", " - ", "* ", " * ", "# ", "## "):
            Phi[v, 9] = 1.0
        # 10..13: closed-class discourse & function words
        if alpha_low in _CONTRAST_PIVOTS:
            Phi[v, 10] = 1.0
        if alpha_low in _EPISTEMIC_HEDGES:
            Phi[v, 11] = 1.0
        if alpha_low in _ADDITIVE_CAUSAL:
            Phi[v, 12] = 1.0
        if alpha_low in _FUNCTION_WORDS:
            Phi[v, 13] = 1.0
        # 14: tok_subword_continuation (alphanumeric piece with no leading space/newline)
        if (
            not has_leading_space
            and "\n" not in s_norm
            and len(stripped) > 0
            and stripped[0].isalnum()
            and Phi[v, 6] == 0.0
        ):
            Phi[v, 14] = 1.0

    return Phi


def build_synthetic_vocab(vocab_size: int = 96) -> List[str]:
    """
    Construct a deterministic, representative BPE vocabulary covering all 15 static
    continuation categories plus open-class content stems & subword pieces for CPU testing.
    """
    core_tokens = [
        ",", " \u2014", " -", ":", ";", ".", "?", "!", " (", ")",
        "'s", "n't", "'re", "'ve", ' "', '\u201c', "\u201d",
        "\n", "\n\n", "- ",
        " However", " but", " yet", " although", " whereas",
        " perhaps", " likely", " often", " might", " arguably",
        " Moreover", " Therefore", " thus", " because", " furthermore",
        " the", " a", " of", " in", " to", " and", " is", " that", " with", " for",
        " The", " In", " It", " This", " We",
        "ing", "tion", "ed", "ly", "ment", "ness", "able", "ive",
        " model", " system", " analysis", " structure", " theorem", " memory",
        " light", " garden", " river", " clear", " precise", " gentle",
    ]
    out = list(core_tokens[:vocab_size])
    idx = 0
    while len(out) < vocab_size:
        if idx % 4 == 0:
            out.append(f" word{idx}")
        elif idx % 4 == 1:
            out.append(f"Stem{idx}")
        elif idx % 4 == 2:
            out.append(f"sub{idx}")
        else:
            out.append(f" concept_{idx}")
        idx += 1
    return out


# ---------------------------------------------------------------------------
# 1. Opportunity-Conditioned Fisher Score & Innovation Dynamics Extractor
# ---------------------------------------------------------------------------


class ConditionalTokenChoiceFisherExtractor:
    """
    Extracts exact opportunity-conditioned Fisher scores `U(x) in R^{36}` and local
    Fisher information matrices `I(x) in S_+^{36}` from causal observer next-token
    distributions `q_t(v)` over realized token sequences `y_{0:T-1}`.

    Complexity:
      Uses an exact linear basis factorization `f_t(v) = A_t B_t(v)` (`20` base features
      mapped to `26` context-gated choice features) so `E_{q_t}[f_t(v)]` and
      `Cov_{q_t}[f_t(v)]` are computed in `O(T * V)` time and `O(T * V)` memory with
      ZERO `(T, V, D)` 3D tensor allocations, matching explicit brute-force covariance
      summation to `< 1e-12`!
    """

    def __init__(
        self,
        vocab_tokens: Optional[Sequence[str]] = None,
        token_feature_matrix: Optional[np.ndarray] = None,
        entropy_threshold: float = 1.85,
        tail_prob_threshold: float = 0.05,
        burst_z_threshold: float = 1.0,
        sent_open_window: int = 3,
        include_temporal_innovations: bool = True,
        eps: float = 1e-12,
    ) -> None:
        if token_feature_matrix is not None:
            Phi = np.asarray(token_feature_matrix, dtype=np.float64)
            if Phi.ndim != 2 or Phi.shape[1] != len(STATIC_VOCAB_FEATURE_NAMES):
                raise ValueError(
                    f"token_feature_matrix must have shape (V, {len(STATIC_VOCAB_FEATURE_NAMES)}), got {Phi.shape}"
                )
            self.Phi_: Optional[np.ndarray] = Phi
        elif vocab_tokens is not None:
            self.Phi_ = build_vocab_category_matrix(vocab_tokens)
        else:
            self.Phi_ = None

        self.entropy_threshold = float(entropy_threshold)
        self.tail_prob_threshold = float(tail_prob_threshold)
        self.burst_z_threshold = float(burst_z_threshold)
        self.sent_open_window = int(sent_open_window)
        self.include_temporal_innovations = bool(include_temporal_innovations)
        self.eps = float(eps)

    @property
    def feature_names(self) -> Tuple[str, ...]:
        if self.include_temporal_innovations:
            return FISHER_CHOICE_FEATURE_NAMES
        return CHOICE_FEATURE_NAMES

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def _ensure_phi(self, vocab_size: int) -> np.ndarray:
        if self.Phi_ is None:
            self.Phi_ = build_vocab_category_matrix(build_synthetic_vocab(vocab_size))
        if self.Phi_.shape[0] != vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch: q_t has V={vocab_size}, extractor Phi has V={self.Phi_.shape[0]}"
            )
        return self.Phi_

    @staticmethod
    def _normalize_distributions(
        probs_or_logits: np.ndarray,
        input_is_logits: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(Q, neg_log_Q)` of shape `(T, V)` in `float64` with safe `0 * log(0) = 0`."""
        arr = np.asarray(probs_or_logits, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (T, V) distributions, got shape {arr.shape}")
        if input_is_logits:
            log_q = arr - logsumexp(arr, axis=1, keepdims=True)
            Q = np.exp(log_q)
            neg_log_q = -log_q
        else:
            Q = np.clip(arr, 0.0, None)
            row_sums = Q.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0.0):
                raise ValueError("Probability rows must have positive total mass.")
            Q = Q / row_sums
            neg_log_q = -np.log(np.clip(Q, 1e-300, 1.0))
        return Q, neg_log_q

    def _compute_context_gates(self, y_ids: np.ndarray, H_t: np.ndarray, Phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute per-position binary context gates `G_t` of shape `(T, 6)` for indices `5..10`:
          [high_entropy, low_entropy, sent_opening, sent_interior, early_half, late_half]
        plus `is_sent_reset_pos` boolean mask (`t >= 1` immediately following terminal/newline).
        """
        T = len(y_ids)
        hi_H = (H_t > self.entropy_threshold).astype(np.float64)
        lo_H = 1.0 - hi_H

        # Sentence boundary tracking strictly from preceding realized context y_{<t} (causal!)
        is_boundary_tok = (Phi[y_ids, 4] > 0.5) | (Phi[y_ids, 9] > 0.5)  # terminal or newline
        sent_open = np.zeros(T, dtype=np.float64)
        is_reset = np.zeros(T, dtype=bool)
        dist_since_boundary = 0
        for t in range(T):
            if dist_since_boundary < self.sent_open_window:
                sent_open[t] = 1.0
            if t >= 1 and dist_since_boundary == 0:
                is_reset[t] = True
            if is_boundary_tok[t]:
                dist_since_boundary = 0
            else:
                dist_since_boundary += 1
        sent_int = 1.0 - sent_open

        half = max(T // 2, 1)
        early = (np.arange(T) < half).astype(np.float64)
        late = 1.0 - early

        G = np.column_stack([hi_H, lo_H, sent_open, sent_int, early, late])
        return G, is_reset

    def extract_sequence(
        self,
        token_ids: Sequence[int],
        probs_or_logits: np.ndarray,
        input_is_logits: bool = False,
    ) -> Dict[str, Any]:
        """
        Compute `U(x)`, `I(x)`, standardized innovations `r_t`, and normalized summary
        diagnostics for one passage `(y_{0:T-1}, q_{0:T-1})`.
        """
        y_ids = np.asarray(token_ids, dtype=np.int64).ravel()
        Q, neg_log_Q = self._normalize_distributions(probs_or_logits, input_is_logits=input_is_logits)
        T, V = Q.shape
        if len(y_ids) != T:
            raise ValueError(f"token_ids length {len(y_ids)} != distributions length T={T}")
        if T == 0:
            D = self.n_features
            return {
                "U": np.zeros(D, dtype=np.float64),
                "I": np.zeros((D, D), dtype=np.float64),
                "innovations": np.zeros(0, dtype=np.float64),
                "normalized_features": np.zeros(D, dtype=np.float64),
                "n_tokens": 0,
            }
        if np.any((y_ids < 0) | (y_ids >= V)):
            raise ValueError(f"token_ids out of range [0, {V - 1}]")

        Phi = self._ensure_phi(V)  # (V, 15)
        t_idx = np.arange(T)

        # ── 1. Exact Per-Step Predictive Moments of Base Dynamic Features (0..4) ──
        # d0(t, v) = -log q_t(v)
        # d1(t, v) = (-log q_t(v) - H_t)^2
        # d2(t, v) = 1[q_t(v) < tail_prob_threshold]
        # d3(t, v) = 1[v == top1_t]
        # d4(t, v) = 1[v in top5_t]
        Q_log = Q * neg_log_Q  # safe because Q>=0 and neg_log_Q bounded at 300*ln(10)
        H_t = Q_log.sum(axis=1)  # E_{q_t}[d0]
        centered_surp = neg_log_Q - H_t[:, None]
        centered_sq = centered_surp * centered_surp
        Q_csq = Q * centered_sq
        var_surp_t = Q_csq.sum(axis=1)  # E_{q_t}[d1] = Var_{q_t}[-log q_t]

        tail_mask = (Q < self.tail_prob_threshold) & (Q > 0.0)
        Q_tail = np.where(tail_mask, Q, 0.0)
        p_tail_t = Q_tail.sum(axis=1)  # E_{q_t}[d2]

        # Deterministic tie-safe top-k ranking per row: argsort(-Q, kind="mergesort")
        k_top = min(5, V)
        if V <= 64:
            top_order = np.argsort(-Q, axis=1, kind="mergesort")[:, :k_top]
        else:
            # Fast argpartition + exact tie-break sort among top candidates
            cand_k = min(k_top + 8, V)
            part_idx = np.argpartition(-Q, kth=cand_k - 1, axis=1)[:, :cand_k]
            part_q = np.take_along_axis(Q, part_idx, axis=1)
            # Sort descending by Q, ascending by vocab id on ties
            lex_ord = np.lexsort((part_idx, -part_q), axis=1)[:, :k_top]
            top_order = np.take_along_axis(part_idx, lex_ord, axis=1)

        top1_idx = top_order[:, 0]
        p_top1_t = Q[t_idx, top1_idx]  # E_{q_t}[d3]
        Q_top5 = np.take_along_axis(Q, top_order, axis=1)  # (T, k_top)
        p_top5_t = Q_top5.sum(axis=1)  # E_{q_t}[d4]

        # Static expectations E_{q_t}[Phi]: (T, 15)
        E_phi = Q @ Phi

        # Base expectation matrix mu_B: (T, 20)
        mu_B = np.empty((T, 20), dtype=np.float64)
        mu_B[:, 0] = H_t
        mu_B[:, 1] = var_surp_t
        mu_B[:, 2] = p_tail_t
        mu_B[:, 3] = p_top1_t
        mu_B[:, 4] = p_top5_t
        mu_B[:, 5:] = E_phi

        # Realized base features B_t(y_t): (T, 20)
        surp_y = neg_log_Q[t_idx, y_ids]
        csq_y = (surp_y - H_t) ** 2
        tail_y = (Q[t_idx, y_ids] < self.tail_prob_threshold).astype(np.float64)
        top1_y = (y_ids == top1_idx).astype(np.float64)
        top5_y = np.any(top_order == y_ids[:, None], axis=1).astype(np.float64)

        B_real = np.empty((T, 20), dtype=np.float64)
        B_real[:, 0] = surp_y
        B_real[:, 1] = csq_y
        B_real[:, 2] = tail_y
        B_real[:, 3] = top1_y
        B_real[:, 4] = top5_y
        B_real[:, 5:] = Phi[y_ids]

        diff_B = B_real - mu_B  # (T, 20)
        G_t, is_reset = self._compute_context_gates(y_ids, H_t, Phi)  # (T, 6)

        # Map 20-D diff_B -> 26-D U_choice(x)
        U_choice = np.empty(N_CHOICE_FEATURES, dtype=np.float64)
        U_choice[:5] = diff_B[:, :5].sum(axis=0)
        U_choice[5:11] = (G_t * diff_B[:, 0:1]).sum(axis=0)
        U_choice[11:] = diff_B[:, 5:].sum(axis=0)

        # ── 2. Exact Per-Step Base Second Moments E_{q_t}[B_t B_t^T] -> Cov_{q_t}[f_t] ──
        # Compute per-step second moments for the (5 x 5) dynamic block and (5 x 15) cross block,
        # because rows 5..10 of f_t weight step t by g_{t,m}!
        E_d0_d0 = (Q_log * neg_log_Q).sum(axis=1)
        E_d0_d1 = (Q_csq * neg_log_Q).sum(axis=1)
        E_d1_d1 = (Q_csq * centered_sq).sum(axis=1)

        E_d0_d2 = (Q_tail * neg_log_Q).sum(axis=1)
        E_d1_d2 = (Q_tail * centered_sq).sum(axis=1)
        E_d2_d2 = p_tail_t  # binary indicator: d2^2 == d2

        # Top-1 indicator d3 has support size 1 at top1_idx[t]
        d0_top1 = neg_log_Q[t_idx, top1_idx]
        d1_top1 = centered_sq[t_idx, top1_idx]
        d2_top1 = tail_mask[t_idx, top1_idx].astype(np.float64)
        E_d0_d3 = p_top1_t * d0_top1
        E_d1_d3 = p_top1_t * d1_top1
        E_d2_d3 = p_top1_t * d2_top1
        E_d3_d3 = p_top1_t  # binary indicator, and d3*d4 == d3 since top1 in top5!

        # Top-5 indicator d4 has support size k_top at top_order[t]
        d0_top5 = np.take_along_axis(neg_log_Q, top_order, axis=1)
        d1_top5 = np.take_along_axis(centered_sq, top_order, axis=1)
        d2_top5 = np.take_along_axis(tail_mask, top_order, axis=1).astype(np.float64)
        E_d0_d4 = (Q_top5 * d0_top5).sum(axis=1)
        E_d1_d4 = (Q_top5 * d1_top5).sum(axis=1)
        E_d2_d4 = (Q_top5 * d2_top5).sum(axis=1)
        E_d3_d4 = p_top1_t
        E_d4_d4 = p_top5_t

        # Assemble per-step Cov_{q_t}[d_{0..4}]: shape (T, 5, 5)
        E_dd = np.zeros((T, 5, 5), dtype=np.float64)
        E_dd[:, 0, 0] = E_d0_d0
        E_dd[:, 0, 1] = E_dd[:, 1, 0] = E_d0_d1
        E_dd[:, 0, 2] = E_dd[:, 2, 0] = E_d0_d2
        E_dd[:, 0, 3] = E_dd[:, 3, 0] = E_d0_d3
        E_dd[:, 0, 4] = E_dd[:, 4, 0] = E_d0_d4
        E_dd[:, 1, 1] = E_d1_d1
        E_dd[:, 1, 2] = E_dd[:, 2, 1] = E_d1_d2
        E_dd[:, 1, 3] = E_dd[:, 3, 1] = E_d1_d3
        E_dd[:, 1, 4] = E_dd[:, 4, 1] = E_d1_d4
        E_dd[:, 2, 2] = E_d2_d2
        E_dd[:, 2, 3] = E_dd[:, 3, 2] = E_d2_d3
        E_dd[:, 2, 4] = E_dd[:, 4, 2] = E_d2_d4
        E_dd[:, 3, 3] = E_d3_d3
        E_dd[:, 3, 4] = E_dd[:, 4, 3] = E_d3_d4
        E_dd[:, 4, 4] = E_d4_d4

        mu_d = mu_B[:, :5]  # (T, 5)
        Cov_dd = E_dd - mu_d[:, :, None] * mu_d[:, None, :]  # (T, 5, 5)

        # Cross covariance Cov_{q_t}[d_{0..4}, Phi_{0..14}]: shape (T, 5, 15)
        E_d_phi = np.empty((T, 5, 15), dtype=np.float64)
        E_d_phi[:, 0, :] = Q_log @ Phi
        E_d_phi[:, 1, :] = Q_csq @ Phi
        E_d_phi[:, 2, :] = Q_tail @ Phi
        E_d_phi[:, 3, :] = p_top1_t[:, None] * Phi[top1_idx]
        E_d_phi[:, 4, :] = np.einsum("tr,trk->tk", Q_top5, Phi[top_order])
        Cov_d_phi = E_d_phi - mu_d[:, :, None] * E_phi[:, None, :]  # (T, 5, 15)

        # Static covariance sum_{t=0}^{T-1} Cov_{q_t}[Phi]: shape (15, 15)
        q_sum_v = Q.sum(axis=0)  # (V,)
        Cov_phi_sum = (Phi * q_sum_v[:, None]).T @ Phi - (E_phi.T @ E_phi)

        # Assemble full 26 x 26 Fisher Information I_choice(x) = sum_t Cov_{q_t}[f_t(v)]
        I_choice = np.zeros((N_CHOICE_FEATURES, N_CHOICE_FEATURES), dtype=np.float64)
        # Block (0..4, 0..4)
        I_choice[:5, :5] = Cov_dd.sum(axis=0)
        # Block (0..4, 5..10): Cov(d_i, g_m * d_0) = g_m * Cov(d_i, d_0)
        cov_d_d0 = Cov_dd[:, :, 0]  # (T, 5)
        I_05 = cov_d_d0.T @ G_t     # (5, 6)
        I_choice[:5, 5:11] = I_05
        I_choice[5:11, :5] = I_05.T
        # Block (5..10, 5..10): Cov(g_m * d_0, g_{m'} * d_0) = g_m * g_{m'} * Cov(d_0, d_0)
        cov_d0_d0 = Cov_dd[:, 0, 0]  # (T,)
        I_choice[5:11, 5:11] = (G_t * cov_d0_d0[:, None]).T @ G_t
        # Block (0..4, 11..25)
        I_0_phi = Cov_d_phi.sum(axis=0)  # (5, 15)
        I_choice[:5, 11:] = I_0_phi
        I_choice[11:, :5] = I_0_phi.T
        # Block (5..10, 11..25): g_m * Cov(d_0, Phi)
        I_g_phi = G_t.T @ Cov_d_phi[:, 0, :]  # (6, 15)
        I_choice[5:11, 11:] = I_g_phi
        I_choice[11:, 5:11] = I_g_phi.T
        # Block (11..25, 11..25)
        I_choice[11:, 11:] = Cov_phi_sum
        I_choice = 0.5 * (I_choice + I_choice.T)

        # ── 3. Standardized Innovation Sequence r_t & Idea #3 Temporal Organization ──
        r_t = (surp_y - H_t) / np.sqrt(np.maximum(var_surp_t, 0.0) + 1e-6)

        if not self.include_temporal_innovations:
            norm_choice = U_choice / float(max(T, 1))
            return {
                "U": U_choice,
                "I": I_choice,
                "innovations": r_t,
                "normalized_features": norm_choice,
                "n_tokens": int(T),
            }

        U_temp, I_temp, norm_temp = self._compute_temporal_innovation_block(r_t, y_ids, Phi, is_reset)

        U_full = np.concatenate([U_choice, U_temp])
        I_full = np.zeros((N_TOTAL_FISHER_FEATURES, N_TOTAL_FISHER_FEATURES), dtype=np.float64)
        I_full[:N_CHOICE_FEATURES, :N_CHOICE_FEATURES] = I_choice
        I_full[N_CHOICE_FEATURES:, N_CHOICE_FEATURES:] = I_temp

        norm_full = np.concatenate([U_choice / float(max(T, 1)), norm_temp])
        return {
            "U": U_full,
            "I": I_full,
            "innovations": r_t,
            "normalized_features": norm_full,
            "n_tokens": int(T),
        }

    def _compute_temporal_innovation_block(
        self,
        r_t: np.ndarray,
        y_ids: np.ndarray,
        Phi: np.ndarray,
        is_reset: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Codex Idea #3 zero-mean temporal organization scores `U_temp in R^{10}`,
        their exact martingale-null local Fisher information `I_temp in S_+^{10}`,
        and human-readable rate-normalized temporal statistics `norm_temp in R^{10}`.
        """
        T = len(r_t)
        U_temp = np.zeros(N_TEMPORAL_FEATURES, dtype=np.float64)
        I_diag = np.zeros(N_TEMPORAL_FEATURES, dtype=np.float64)
        norm_temp = np.zeros(N_TEMPORAL_FEATURES, dtype=np.float64)

        # (A1) Hypergeometric-centered burstiness across all tokens: B = sum b_t b_{t+1} - K(K-1)/T
        b_t = (r_t > self.burst_z_threshold).astype(np.float64)
        K = float(b_t.sum())
        if T >= 2:
            adj = float(np.dot(b_t[:-1], b_t[1:]))
            B_val = adj - (K * (K - 1.0)) / float(T)
            # Exact permutation variance of adjacent pairs in binary string with K ones of length T >= 3
            if T >= 3 and 2.0 <= K <= float(T - 1):
                var_B = (
                    K * (K - 1.0) * (T - K) * (T - K - 1.0)
                    / (float(T) * float(T) * float(T - 1))
                )
            else:
                var_B = 0.25 * float(T - 1) * 0.05
            U_temp[0] = B_val
            I_diag[0] = max(var_B, 0.25)
            norm_temp[0] = B_val

        # (A2) Word-boundary burstiness (excluding BPE subword continuations Phi[:, 14] == 1)
        word_pos = np.where(Phi[y_ids, 14] < 0.5)[0]
        if len(word_pos) == 0:
            word_pos = np.arange(T)
        W = len(word_pos)
        if W >= 2:
            bw = b_t[word_pos]
            Kw = float(bw.sum())
            adj_w = float(np.dot(bw[:-1], bw[1:]))
            Bw_val = adj_w - (Kw * (Kw - 1.0)) / float(W)
            if W >= 3 and 2.0 <= Kw <= float(W - 1):
                var_Bw = (
                    Kw * (Kw - 1.0) * (W - Kw) * (W - Kw - 1.0)
                    / (float(W) * float(W) * float(W - 1))
                )
            else:
                var_Bw = 0.25 * float(W - 1) * 0.05
            U_temp[1] = Bw_val
            I_diag[1] = max(var_Bw, 0.25)
            norm_temp[1] = Bw_val

        # (B) Lag-{1, 2, 4, 8} surprise autocorrelations: U_{C_k} = sum_{t=0}^{T-1-k} r_t r_{t+k}
        for idx_k, lag in enumerate((1, 2, 4, 8), start=2):
            if T > lag:
                n_pairs = T - lag
                s_lag = float(np.dot(r_t[:-lag], r_t[lag:]))
                U_temp[idx_k] = s_lag
                I_diag[idx_k] = float(n_pairs)  # Var_q(sum r_t r_{t+k}) = T - k under MDS unit variance
                norm_temp[idx_k] = s_lag / float(n_pairs)
            else:
                I_diag[idx_k] = 1.0

        # (C) Orthogonal Legendre trajectory projections P_1, P_2, P_3 on u_t in [-1, 1]
        u = (2.0 * (np.arange(T, dtype=np.float64) + 0.5) / float(max(T, 1))) - 1.0
        P1 = u
        P2 = 0.5 * (3.0 * u * u - 1.0)
        P3 = 0.5 * (5.0 * u * u * u - 3.0 * u)
        for j_off, Pj in enumerate((P1, P2, P3), start=6):
            proj_sum = float(np.dot(Pj, r_t))
            U_temp[j_off] = proj_sum
            I_diag[j_off] = max(float(np.dot(Pj, Pj)), 1e-3)
            norm_temp[j_off] = proj_sum / float(max(T, 1))

        # (D) Sentence-boundary reset innovation jump: sum_{t in reset} (r_t - r_{t-1})
        reset_idx = np.where(is_reset)[0]
        if len(reset_idx) > 0:
            jumps = r_t[reset_idx] - r_t[reset_idx - 1]
            U_temp[9] = float(jumps.sum())
            I_diag[9] = 2.0 * float(len(reset_idx))
            norm_temp[9] = float(jumps.mean())
        else:
            I_diag[9] = 1.0

        return U_temp, np.diag(I_diag), norm_temp

    def extract_batch(
        self,
        sequences: Sequence[Tuple[Sequence[int], np.ndarray]],
        input_is_logits: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract `(U_batch, I_batch, norm_features_batch)` across `N` passages:
          - `U_batch`: `(N, D)` first-order Fisher scores
          - `I_batch`: `(N, D, D)` local Fisher information matrices
          - `norm_features_batch`: `(N, D)` per-token / normalized summary matrix
        """
        N = len(sequences)
        D = self.n_features
        U_all = np.zeros((N, D), dtype=np.float64)
        I_all = np.zeros((N, D, D), dtype=np.float64)
        F_all = np.zeros((N, D), dtype=np.float64)
        for i, (tok_ids, dists) in enumerate(sequences):
            pack = self.extract_sequence(tok_ids, dists, input_is_logits=input_is_logits)
            U_all[i] = pack["U"]
            I_all[i] = pack["I"]
            F_all[i] = pack["normalized_features"]
        return U_all, I_all, F_all


# ---------------------------------------------------------------------------
# 2. Exact Second-Order Exponential-Tilt Fisher Discriminant (0 MoE Gates!)
# ---------------------------------------------------------------------------


class ExponentialTiltFisherDiscriminant:
    """
    Monolithic Analytical Second-Order Exponential-Tilt Generative Classifier (`0` MoE Gates):

        Delta s_c(x) = theta_c^T U(x) - 0.5 * theta_c^T I(x) theta_c

    Estimation & Zero-Leakage Shrinkage:
      - Estimates `theta_c in R^D` for each generator class `c = 0, ..., C-1` via
        Hierarchical Empirical-Bayes Fisher-Scoring with information-scaled shrinkage
        toward the corpus baseline tilt `theta_pool`:
            theta_c = ( sum_{i in D_c} I(x_i) + kappa_I * I_bar + ridge * diag(I_bar) )^{-1}
                      * ( sum_{i in D_c} U_tilde(x_i) + kappa_I * I_bar * theta_pool ),
        optionally absorbing shared prompt fixed effects on multi-response mirror prompts!
      - Selects `(kappa_I, ridge)` and global calibration scale `temperature_` (plus
        single-scalar residual weight `alpha_` when `base_log_probs` are supplied)
        strictly via prompt-disjoint cross-validation (`GroupKFold` on `prompt_ids`).
    """

    def __init__(
        self,
        kappa_grid: Sequence[float] = (1.0, 4.0, 12.0, 36.0),
        ridge_grid: Sequence[float] = (0.25, 1.0, 4.0, 16.0),
        prompt_center_scores: bool = True,
        use_balanced_intercept: bool = True,
        n_cv_splits: int = 5,
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.kappa_grid = tuple(float(x) for x in kappa_grid)
        self.ridge_grid = tuple(float(x) for x in ridge_grid)
        self.prompt_center_scores = bool(prompt_center_scores)
        self.use_balanced_intercept = bool(use_balanced_intercept)
        self.n_cv_splits = int(n_cv_splits)
        self.feature_names_ = (
            tuple(feature_names) if feature_names is not None else FISHER_CHOICE_FEATURE_NAMES
        )

        self.classes_: Optional[np.ndarray] = None
        self.theta_: Optional[np.ndarray] = None         # (C, D)
        self.theta_pool_: Optional[np.ndarray] = None    # (D,)
        self.best_kappa_: float = 4.0
        self.best_ridge_: float = 1.0
        self.temperature_: float = 1.0
        self.alpha_fusion_: float = 1.0
        self.class_intercept_: Optional[np.ndarray] = None
        self.oof_delta_scores_: Optional[np.ndarray] = None
        self.oof_probs_: Optional[np.ndarray] = None
        self.cv_bal_acc_: float = float("nan")

    @staticmethod
    def _prompt_residualize_U(
        U: np.ndarray,
        y_int: np.ndarray,
        n_classes: int,
        prompt_ids: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        Remove additive prompt-induced observer offsets `u_p` on mirrored prompts (`m_p >= 2`)
        while preserving exact class means via Fixed-Effects FWL reconstruction:
            U_adj[i] = U[i] - u_hat_{p(i)}
        where `u_hat_p = mean_{j in p}(U_j - M_hat[y_j])` for `m_p >= 2` (and `0` for `m_p == 1`).
        """
        if prompt_ids is None:
            return U.copy()
        N, D = U.shape
        _, p_inv, p_cnt = np.unique(prompt_ids, return_inverse=True, return_counts=True)
        if not np.any(p_cnt >= 2):
            return U.copy()

        # Estimate fixed-effects class means from within-prompt demeaned equations
        P = len(p_cnt)
        # Prompt means
        p_sums = np.zeros((P, D), dtype=np.float64)
        np.add.at(p_sums, p_inv, U)
        p_means = p_sums / np.maximum(p_cnt[:, None], 1)

        multi = p_cnt[p_inv] >= 2
        if int(np.sum(multi)) < n_classes * 2:
            return U.copy()

        # Class co-occurrence normal matrix (sum_{p: m_p>=2} D_p^T H_p D_p)
        G_cc = np.zeros((n_classes, n_classes), dtype=np.float64)
        rhs = np.zeros((n_classes, D), dtype=np.float64)
        for p_id in np.where(p_cnt >= 2)[0]:
            rows = np.where(p_inv == p_id)[0]
            m_p = float(len(rows))
            yc = y_int[rows]
            cnt_c = np.bincount(yc, minlength=n_classes).astype(np.float64)
            G_cc += np.diag(cnt_c) - np.outer(cnt_c, cnt_c) / m_p
            rhs_p = U[rows] - p_means[p_id]
            np.add.at(rhs, yc, rhs_p)

        # Zero-sum gauge ridge solve for M_hat (average pool offset preserved separately)
        grand_mean = U.mean(axis=0, keepdims=True)
        M_centered = solve(
            G_cc + 1.0 * np.eye(n_classes) + (1.0 / n_classes) * np.ones((n_classes, n_classes)),
            rhs,
            assume_a="pos",
        )
        M_centered -= M_centered.mean(axis=0, keepdims=True)
        M_hat = grand_mean + M_centered

        # Estimate prompt offset u_hat_p = (m_p / (m_p + 1)) * mean_{j in p}(U_j - M_hat[y_j]) for m_p >= 2
        resid_from_cls = U - M_hat[y_int]
        u_sums = np.zeros((P, D), dtype=np.float64)
        np.add.at(u_sums, p_inv, resid_from_cls)
        shrink_p = np.where(p_cnt >= 2, p_cnt / (p_cnt + 1.0), 0.0)[:, None]
        u_hat = shrink_p * (u_sums / np.maximum(p_cnt[:, None], 1))
        u_hat -= u_hat[p_inv].mean(axis=0, keepdims=True)
        return U - u_hat[p_inv]

    @staticmethod
    def _estimate_theta_closed_form(
        U_fit: np.ndarray,
        I_fit: np.ndarray,
        y_int: np.ndarray,
        n_classes: int,
        kappa_I: float,
        ridge: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Closed-form Hierarchical Empirical-Bayes Fisher-Scoring estimator for `theta_c in R^D`.
        """
        N, D = U_fit.shape
        I_sum_all = I_fit.sum(axis=0)  # (D, D)
        I_bar = I_sum_all / float(max(N, 1))
        I_bar = 0.5 * (I_bar + I_bar.T)
        diag_scale = np.maximum(np.diag(I_bar), 1e-4)
        R_diag = np.diag(float(ridge) * diag_scale + 1e-6)

        # Corpus baseline exponential tilt relative to observer q
        theta_pool = solve(
            I_sum_all + float(max(N, 1)) * R_diag,
            U_fit.sum(axis=0),
            assume_a="pos",
        )

        prior_prec = float(kappa_I) * I_bar + R_diag
        prior_rhs = (float(kappa_I) * I_bar) @ theta_pool

        theta_cls = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mask_c = y_int == c
            if np.any(mask_c):
                I_c = I_fit[mask_c].sum(axis=0)
                U_c = U_fit[mask_c].sum(axis=0)
                A_c = 0.5 * (I_c + I_c.T) + prior_prec
                theta_cls[c] = solve(A_c, U_c + prior_rhs, assume_a="pos")
            else:
                theta_cls[c] = theta_pool
        return theta_cls, theta_pool

    @staticmethod
    def _eval_second_order_llr(
        U: np.ndarray,
        I: np.ndarray,
        theta: np.ndarray,
    ) -> np.ndarray:
        """
        Exact second-order exponential-tilt log-likelihood ratio:
            Delta s_c(x_i) = theta_c^T U(x_i) - 0.5 * theta_c^T I(x_i) theta_c.
        """
        lin = U @ theta.T  # (N, C)
        # quad[i, c] = sum_{d, e} theta[c, d] * I[i, d, e] * theta[c, e]
        quad = np.einsum("cd,nde,ce->nc", theta, I, theta, optimize=True)
        return lin - 0.5 * quad

    def _make_splits(
        self,
        n_rows: int,
        y_int: np.ndarray,
        prompt_ids: Optional[np.ndarray],
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if prompt_ids is not None and len(np.unique(prompt_ids)) >= 3:
            k = min(self.n_cv_splits, len(np.unique(prompt_ids)))
            gkf = GroupKFold(n_splits=k)
            return list(gkf.split(np.zeros(n_rows), y_int, groups=prompt_ids))
        min_cls = int(np.min(np.bincount(y_int)))
        k = min(self.n_cv_splits, max(2, min_cls))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        return list(skf.split(np.zeros(n_rows), y_int))

    def fit(
        self,
        U: np.ndarray,
        I: np.ndarray,
        y: Sequence[Any],
        prompt_ids: Optional[Sequence[Any]] = None,
        classes: Optional[Sequence[Any]] = None,
        base_log_probs: Optional[np.ndarray] = None,
    ) -> "ExponentialTiltFisherDiscriminant":
        """
        Fit exact second-order exponential-tilt parameters `theta_c` with ridge shrinkage
        selected strictly on prompt-disjoint CV folds (`0` MoE gates).
        """
        U_arr = np.asarray(U, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        y_raw = np.asarray(y)
        N, D = U_arr.shape
        if I_arr.shape != (N, D, D):
            raise ValueError(f"Expected I shape {(N, D, D)}, got {I_arr.shape}")

        if classes is None:
            self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object)
        else:
            self.classes_ = np.asarray(classes, dtype=object)
        C = len(self.classes_)
        c2i = {c: idx for idx, c in enumerate(self.classes_)}
        y_int = np.array(
            [c2i[v] if v in c2i else c2i[str(v)] for v in y_raw],
            dtype=np.int64,
        )
        pids = None if prompt_ids is None else np.asarray(prompt_ids)
        splits = self._make_splits(N, y_int, pids)

        # Verify zero prompt overlap across CV folds when prompt_ids are provided
        if pids is not None:
            for itr, iva in splits:
                if len(set(pids[itr].tolist()) & set(pids[iva].tolist())) != 0:
                    raise RuntimeError("Prompt leakage detected inside CV folds!")

        # Precompute prompt-residualized U inside each training fold once
        fold_U_tr: List[np.ndarray] = []
        for itr, _ in splits:
            if self.prompt_center_scores and pids is not None:
                fold_U_tr.append(self._prompt_residualize_U(U_arr[itr], y_int[itr], C, pids[itr]))
            else:
                fold_U_tr.append(U_arr[itr])

        best_obj = -1e12
        best_pair = (self.kappa_grid[0], self.ridge_grid[0])
        best_oof_scores = np.zeros((N, C), dtype=np.float64)

        base_lp = None if base_log_probs is None else np.asarray(base_log_probs, dtype=np.float64)

        for kap in self.kappa_grid:
            for rdg in self.ridge_grid:
                oof_sc = np.zeros((N, C), dtype=np.float64)
                for (itr, iva), U_tr_adj in zip(splits, fold_U_tr):
                    th_f, _ = self._estimate_theta_closed_form(
                        U_tr_adj, I_arr[itr], y_int[itr], C, kappa_I=kap, ridge=rdg
                    )
                    oof_sc[iva] = self._eval_second_order_llr(U_arr[iva], I_arr[iva], th_f)

                if base_lp is not None:
                    # Tune single global scalar alpha >= 0 against base_lp on OOF
                    def _nll_alpha(alpha: float) -> float:
                        p = _softmax_rows(base_lp + alpha * oof_sc)
                        return float(-np.mean(np.log(np.clip(p[np.arange(N), y_int], 1e-12, 1.0))))

                    res_a = minimize_scalar(_nll_alpha, bounds=(0.0, 2.5), method="bounded")
                    p_eval = _softmax_rows(base_lp + float(res_a.x) * oof_sc)
                else:
                    def _nll_tau(log_tau: float) -> float:
                        p = _softmax_rows(oof_sc / float(np.exp(log_tau)))
                        return float(-np.mean(np.log(np.clip(p[np.arange(N), y_int], 1e-12, 1.0))))

                    res_t = minimize_scalar(_nll_tau, bounds=(-3.0, 3.5), method="bounded")
                    p_eval = _softmax_rows(oof_sc / float(np.exp(res_t.x)))

                bal = float(balanced_accuracy_score(y_int, p_eval.argmax(axis=1)))
                nll = float(-np.mean(np.log(np.clip(p_eval[np.arange(N), y_int], 1e-12, 1.0))))
                obj = bal - 0.02 * nll
                if obj > best_obj:
                    best_obj = obj
                    best_pair = (kap, rdg)
                    best_oof_scores = oof_sc

        self.best_kappa_, self.best_ridge_ = best_pair
        self.oof_delta_scores_ = best_oof_scores

        # Calibrate single scalar temperature / fusion weight + balanced marginal offset on OOF
        if base_lp is not None:
            def _obj_alpha(alpha: float) -> float:
                p = _softmax_rows(base_lp + alpha * best_oof_scores)
                return float(-np.mean(np.log(np.clip(p[np.arange(N), y_int], 1e-12, 1.0))))

            res_a = minimize_scalar(_obj_alpha, bounds=(0.0, 2.5), method="bounded")
            self.alpha_fusion_ = float(res_a.x)
            self.temperature_ = 1.0
            oof_logits = base_lp + self.alpha_fusion_ * best_oof_scores
        else:
            def _obj_tau(log_tau: float) -> float:
                p = _softmax_rows(best_oof_scores / float(np.exp(log_tau)))
                return float(-np.mean(np.log(np.clip(p[np.arange(N), y_int], 1e-12, 1.0))))

            res_t = minimize_scalar(_obj_tau, bounds=(-3.0, 3.5), method="bounded")
            self.temperature_ = float(np.exp(res_t.x))
            self.alpha_fusion_ = 1.0 / max(self.temperature_, 1e-6)
            oof_logits = best_oof_scores / max(self.temperature_, 1e-6)

        b_vec = np.zeros(C, dtype=np.float64)
        if self.use_balanced_intercept and base_lp is None:
            target_m = np.full(C, 1.0 / float(C), dtype=np.float64)
            for _ in range(35):
                p_cur = _softmax_rows(oof_logits + b_vec[None, :])
                m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
                b_vec += 0.75 * (np.log(target_m) - np.log(m_cur))
                b_vec -= b_vec.mean()
        self.class_intercept_ = b_vec
        self.oof_probs_ = _softmax_rows(oof_logits + b_vec[None, :]).astype(np.float32)
        self.cv_bal_acc_ = float(balanced_accuracy_score(y_int, self.oof_probs_.argmax(axis=1)))

        # Refit final closed-form parameters on all supplied training data at CV-selected shrinkage
        U_full_adj = (
            self._prompt_residualize_U(U_arr, y_int, C, pids)
            if (self.prompt_center_scores and pids is not None)
            else U_arr
        )
        self.theta_, self.theta_pool_ = self._estimate_theta_closed_form(
            U_full_adj,
            I_arr,
            y_int,
            C,
            kappa_I=self.best_kappa_,
            ridge=self.best_ridge_,
        )
        return self

    def log_likelihood_ratios(self, U: np.ndarray, I: np.ndarray) -> np.ndarray:
        """
        Evaluate exact second-order exponential-tilt log-likelihood ratios `(N, C)`:
            Delta s_c(x) = theta_c^T U(x) - 0.5 * theta_c^T I(x) theta_c.
        """
        if self.theta_ is None:
            raise RuntimeError("Call fit() before log_likelihood_ratios().")
        U_arr = np.asarray(U, dtype=np.float64)
        I_arr = np.asarray(I, dtype=np.float64)
        single = U_arr.ndim == 1
        if single:
            U_arr = U_arr[None, :]
            I_arr = I_arr[None, :, :]
        scores = self._eval_second_order_llr(U_arr, I_arr, self.theta_)
        return scores[0] if single else scores

    def predict_log_proba(
        self,
        U: np.ndarray,
        I: np.ndarray,
        base_log_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        delta_s = self.log_likelihood_ratios(U, I)
        single = delta_s.ndim == 1
        if single:
            delta_s = delta_s[None, :]
        assert self.class_intercept_ is not None
        if base_log_probs is not None:
            base_lp = np.asarray(base_log_probs, dtype=np.float64)
            if base_lp.ndim == 1:
                base_lp = base_lp[None, :]
            logits = base_lp + self.alpha_fusion_ * delta_s
        else:
            logits = delta_s / max(self.temperature_, 1e-6) + self.class_intercept_[None, :]
        log_p = logits - logsumexp(logits, axis=1, keepdims=True)
        return log_p[0] if single else log_p

    def predict_proba(
        self,
        U: np.ndarray,
        I: np.ndarray,
        base_log_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return np.exp(self.predict_log_proba(U, I, base_log_probs=base_log_probs)).astype(np.float32)

    def predict(
        self,
        U: np.ndarray,
        I: np.ndarray,
        base_log_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.classes_ is not None
        probs = self.predict_proba(U, I, base_log_probs=base_log_probs)
        if probs.ndim == 1:
            return self.classes_[int(np.argmax(probs))]
        return self.classes_[np.argmax(probs, axis=1)]

    def explain_passage(
        self,
        U_single: np.ndarray,
        I_single: np.ndarray,
        class_a: Union[str, int],
        class_b: Optional[Union[str, int]] = None,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Exact additive decomposition of `Delta s_a(x)` (or pairwise log-odds
        `Delta s_a(x) - Delta s_b(x)`) into 36 linear excess-choice contributions
        plus the quadratic opportunity-information penalty.
        """
        if self.theta_ is None or self.classes_ is None:
            raise RuntimeError("Call fit() before explain_passage().")
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        ia = c2i[str(class_a)] if not isinstance(class_a, (int, np.integer)) else int(class_a)
        ib = (
            None
            if class_b is None
            else (c2i[str(class_b)] if not isinstance(class_b, (int, np.integer)) else int(class_b))
        )

        u = np.asarray(U_single, dtype=np.float64).ravel()
        info = np.asarray(I_single, dtype=np.float64)
        th_a = self.theta_[ia]
        lin_a = th_a * u
        quad_a = -0.5 * float(th_a @ info @ th_a)

        if ib is None:
            lin_contribs = lin_a
            quad_term = quad_a
            exact_total = float(self.log_likelihood_ratios(u, info)[ia])
        else:
            th_b = self.theta_[ib]
            lin_contribs = (th_a - th_b) * u
            quad_term = quad_a - (-0.5 * float(th_b @ info @ th_b))
            llrs = self.log_likelihood_ratios(u, info)
            exact_total = float(llrs[ia] - llrs[ib])

        order = np.argsort(-np.abs(lin_contribs))[:top_k]
        top_drivers = [
            {
                "feature": (
                    self.feature_names_[int(j)]
                    if int(j) < len(self.feature_names_)
                    else f"feat_{int(j)}"
                ),
                "excess_U": float(u[int(j)]),
                "opportunity_I_diag": float(info[int(j), int(j)]),
                "linear_llr_contribution": float(lin_contribs[int(j)]),
            }
            for j in order
        ]
        return {
            "total_llr": exact_total,
            "linear_excess_sum": float(lin_contribs.sum()),
            "quadratic_information_term": float(quad_term),
            "decomposition_error": abs(float(lin_contribs.sum() + quad_term) - exact_total),
            "linear_contributions": lin_contribs,
            "top_drivers": top_drivers,
        }


# ---------------------------------------------------------------------------
# 3. Built-In Mathematical Invariant & Synthetic Benchmark Unit-Test Suite
# ---------------------------------------------------------------------------


def _brute_force_choice_U_and_I(
    ext: ConditionalTokenChoiceFisherExtractor,
    y_ids: np.ndarray,
    Q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Explicit `O(T * V * 26^2)` brute-force summation of `E_{q_t}[f_t(v)]` and
    `Cov_{q_t}[f_t(v)]` over all `(t, v)` pairs to verify exact equivalence of
    the fast `O(T * V)` factored implementation.
    """
    T, V = Q.shape
    Phi = ext._ensure_phi(V)
    neg_log_Q = -np.log(np.clip(Q, 1e-300, 1.0))
    H_t = (Q * neg_log_Q).sum(axis=1)
    G_t, _ = ext._compute_context_gates(y_ids, H_t, Phi)

    U_bf = np.zeros(N_CHOICE_FEATURES, dtype=np.float64)
    I_bf = np.zeros((N_CHOICE_FEATURES, N_CHOICE_FEATURES), dtype=np.float64)

    for t in range(T):
        qt = Q[t]
        nlq = neg_log_Q[t]
        ht = H_t[t]
        # Deterministic top-5 matching extractor
        ord_v = np.lexsort((np.arange(V), -qt))
        top1_v = ord_v[0]
        top5_set = set(ord_v[: min(5, V)].tolist())

        F_tv = np.zeros((V, N_CHOICE_FEATURES), dtype=np.float64)
        F_tv[:, 0] = nlq
        F_tv[:, 1] = (nlq - ht) ** 2
        F_tv[:, 2] = ((qt < ext.tail_prob_threshold) & (qt > 0.0)).astype(np.float64)
        F_tv[top1_v, 3] = 1.0
        for v5 in top5_set:
            F_tv[v5, 4] = 1.0
        for m in range(6):
            F_tv[:, 5 + m] = G_t[t, m] * nlq
        F_tv[:, 11:] = Phi

        mu_t = qt @ F_tv
        U_bf += F_tv[y_ids[t]] - mu_t
        diff_tv = F_tv - mu_t[None, :]
        I_bf += (diff_tv * qt[:, None]).T @ diff_tv

    return U_bf, I_bf


def run_conditional_choice_fisher_unit_tests(verbose: bool = True) -> Dict[str, Any]:
    """
    Comprehensive CPU unit-test suite verifying all mathematical & statistical invariants
    of `ConditionalTokenChoiceFisherExtractor` and `ExponentialTiltFisherDiscriminant`.
    """
    rng = np.random.default_rng(20261226)
    vocab = build_synthetic_vocab(64)
    ext = ConditionalTokenChoiceFisherExtractor(vocab_tokens=vocab)
    assert ext.n_features == 36, f"Expected 36 interpretable features, got {ext.n_features}"

    # ── Test 1: Exact Factored vs Brute-Force Expectation & Covariance Equivalence ──
    T_test, V_test = 42, len(vocab)
    raw_logits = rng.normal(0.0, 1.8, size=(T_test, V_test))
    y_seq = rng.integers(0, V_test, size=T_test)
    pack = ext.extract_sequence(y_seq, raw_logits, input_is_logits=True)
    Q_norm, _ = ext._normalize_distributions(raw_logits, input_is_logits=True)
    U_bf, I_bf = _brute_force_choice_U_and_I(ext, y_seq, Q_norm)

    err_U = float(np.max(np.abs(pack["U"][:N_CHOICE_FEATURES] - U_bf)))
    err_I = float(np.max(np.abs(pack["I"][:N_CHOICE_FEATURES, :N_CHOICE_FEATURES] - I_bf)))
    min_eig_I = float(np.min(np.linalg.eigvalsh(pack["I"])))
    assert err_U < 1e-11, f"Factored U mismatch vs brute force: {err_U}"
    assert err_I < 1e-11, f"Factored I mismatch vs brute force: {err_I}"
    assert min_eig_I >= -1e-11, f"Fisher information matrix not PSD: min_eig={min_eig_I}"

    # ── Test 2: Exact Hypergeometric Null Identity E_shuffle[B] == 0 & Temporal Shuffle Ablation ──
    # Check exact combinatorial zero-mean over all cyclic/random permutations of binary burst vector
    b_fixed = np.array([1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0], dtype=np.float64)
    T_b = len(b_fixed)
    K_b = float(b_fixed.sum())
    n_perm = 4000
    perm_B_vals = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        bp = rng.permutation(b_fixed)
        perm_B_vals[pi] = float(np.dot(bp[:-1], bp[1:])) - (K_b * (K_b - 1.0)) / float(T_b)
    mean_perm_B = float(np.mean(perm_B_vals))
    assert abs(mean_perm_B) < 0.03, f"Expected E_perm[B] == 0, got {mean_perm_B}"

    # ── Test 2b: Temporal Organization Shuffle Ablation (Codex Idea #3 Decisive Test) ──
    # Two synthetic processes with IDENTICAL marginal innovation values per passage
    # (exact permutation of the same multiset of tokens/innovations!), differing ONLY
    # in temporal clustering (clustered bursts vs alternating/dispersed placement):
    T_shuf = 64
    base_q_unif = np.linspace(0.40, 0.002, V_test)
    base_q_unif /= base_q_unif.sum()
    Q_const = np.tile(base_q_unif[None, :], (T_shuf, 1))
    # Pick 16 rare tokens (high surprise) and 48 common tokens (low surprise)
    rare_id = V_test - 2
    common_id = 1

    def _make_temporal_pair_split(n_p: int, p_off: int):
        u_orig, i_orig, u_shuf, i_shuf, ys_t, ps_t = [], [], [], [], [], []
        for p in range(n_p):
            # Bursty class: 4 contiguous clumps of 4 rare tokens
            y_bursty = np.full(T_shuf, common_id, dtype=np.int64)
            for start in (4, 20, 36, 52):
                y_bursty[start : start + 4] = rare_id
            # Dispersed class: exact same 16 rare tokens (8 in early half, 8 in late half, 0 in t<3) spaced every 4 tokens!
            y_disp = np.full(T_shuf, common_id, dtype=np.int64)
            y_disp[np.arange(3, T_shuf, 4)] = rare_id

            for lbl, y_vec in (("bursty_policy", y_bursty), ("dispersed_policy", y_disp)):
                pk_o = ext.extract_sequence(y_vec, Q_const, input_is_logits=False)
                pk_s = ext.extract_sequence(rng.permutation(y_vec), Q_const, input_is_logits=False)
                u_orig.append(pk_o["U"])
                i_orig.append(pk_o["I"])
                u_shuf.append(pk_s["U"])
                i_shuf.append(pk_s["I"])
                ys_t.append(lbl)
                ps_t.append(f"tp_{p_off + p}")
        return (
            np.asarray(u_orig),
            np.asarray(i_orig),
            np.asarray(u_shuf),
            np.asarray(i_shuf),
            np.asarray(ys_t, dtype=object),
            np.asarray(ps_t, dtype=object),
        )

    Uo_tr, Io_tr, Us_tr, Is_tr, yt_tr, pt_tr = _make_temporal_pair_split(24, 0)
    Uo_ho, Io_ho, Us_ho, Is_ho, yt_ho, _ = _make_temporal_pair_split(20, 500)
    # Note: marginal choice counts (0..25) are IDENTICAL between bursty_policy and dispersed_policy!
    assert float(np.max(np.abs(Uo_tr[0, :N_CHOICE_FEATURES] - Uo_tr[1, :N_CHOICE_FEATURES]))) < 1e-9
    clf_temp_orig = ExponentialTiltFisherDiscriminant().fit(Uo_tr, Io_tr, yt_tr, prompt_ids=pt_tr)
    clf_temp_shuf = ExponentialTiltFisherDiscriminant().fit(Us_tr, Is_tr, yt_tr, prompt_ids=pt_tr)
    acc_temp_orig = float(balanced_accuracy_score(yt_ho, clf_temp_orig.predict(Uo_ho, Io_ho)))
    acc_temp_shuf = float(balanced_accuracy_score(yt_ho, clf_temp_shuf.predict(Us_ho, Is_ho)))
    assert acc_temp_orig == 1.0 and acc_temp_shuf < 0.70, (
        f"Temporal shuffle ablation unexpected: unshuffled={acc_temp_orig}, shuffled={acc_temp_shuf}"
    )

    # ── Test 3: Opportunity vs Realized Frequency Disentanglement (Codex Em-Dash Scenario) ──
    # Construct 4 synthetic generator policies sharing identical prompts (strong prompt drift),
    # differing strictly in conditional token-choice exponential tilts (dash, contraction,
    # high-entropy temperature/surprisal, and contrast pivot) + burstiness!
    Phi = ext._ensure_phi(V_test)
    all_dash_mask = Phi[:, 1] > 0.5
    non_dash_count = float(np.sum(~all_dash_mask))
    dash_idx = int(np.where(all_dash_mask)[0][0])
    non_dash_tok = int(np.where(~all_dash_mask)[0][3])

    # Direct Codex Sec. 2A verification: two passages with IDENTICAL realized dash count (3 dashes),
    # Passage A had only 4 high-opportunity dash contexts (p=0.60, 0 elsewhere -> expected 2.4 -> U=+0.6),
    # Passage B had 20 medium-opportunity dash contexts (p=0.40 -> expected 8.0 -> U=-5.0)!
    q_opp_a = np.where(all_dash_mask[None, :], 0.0, 1.0 / non_dash_count) * np.ones((24, 1))
    q_opp_a[:4, :] = np.where(all_dash_mask[None, :], 0.0, (1.0 - 0.60) / non_dash_count)
    q_opp_a[:4, dash_idx] = 0.60
    y_opp_a = np.full(24, non_dash_tok, dtype=np.int64)
    y_opp_a[:3] = dash_idx  # 3 realized dashes

    q_opp_b = np.where(all_dash_mask[None, :], 0.0, 1.0 / non_dash_count) * np.ones((24, 1))
    q_opp_b[:20, :] = np.where(all_dash_mask[None, :], 0.0, (1.0 - 0.40) / non_dash_count)
    q_opp_b[:20, dash_idx] = 0.40
    y_opp_b = y_opp_a.copy()  # IDENTICAL 3 realized dashes at identical positions!

    pa_dash = ext.extract_sequence(y_opp_a, q_opp_a, input_is_logits=False)
    pb_dash = ext.extract_sequence(y_opp_b, q_opp_b, input_is_logits=False)
    dash_feat_col = CHOICE_FEATURE_NAMES.index("punct_em_en_dash")
    assert pa_dash["U"][dash_feat_col] > 0.5 and pb_dash["U"][dash_feat_col] < -4.5, (
        "Opportunity-conditioned dash score failed to separate identical realized dash counts!"
    )

    # ── Test 4: Prompt-Disjoint ExponentialTiltFisherDiscriminant Recovery & Exact LLR Audit ──
    C_sim = 4
    true_tilts = np.zeros((C_sim, N_CHOICE_FEATURES), dtype=np.float64)
    true_tilts[0, CHOICE_FEATURE_NAMES.index("punct_em_en_dash")] = +1.35
    true_tilts[0, CHOICE_FEATURE_NAMES.index("surprisal_high_entropy")] = +0.30
    true_tilts[1, CHOICE_FEATURE_NAMES.index("ortho_contraction")] = +1.30
    true_tilts[1, CHOICE_FEATURE_NAMES.index("surprisal_high_entropy")] = -0.35
    true_tilts[2, CHOICE_FEATURE_NAMES.index("disc_contrast_pivot")] = +1.35
    true_tilts[2, CHOICE_FEATURE_NAMES.index("punct_semicolon")] = +1.25
    true_tilts[3, CHOICE_FEATURE_NAMES.index("disc_epistemic_hedge")] = +1.30
    true_tilts[3, CHOICE_FEATURE_NAMES.index("punct_colon")] = +1.25

    def _simulate_dataset(n_prompts: int, p_offset: int, T_seq: int = 56):
        seqs = []
        ys = []
        pids = []
        for p in range(n_prompts):
            # Shared prompt observer context (varies strongly across prompts!)
            base_p_logits = rng.normal(0.0, 1.35, size=(T_seq, V_test))
            prompt_vocab_shift = rng.normal(0.0, 0.9, size=(1, V_test))
            obs_logits = base_p_logits + prompt_vocab_shift
            Q_obs, neg_lq_obs = ext._normalize_distributions(obs_logits, input_is_logits=True)
            H_obs = (Q_obs * neg_lq_obs).sum(axis=1)
            hi_gate = (H_obs > ext.entropy_threshold).astype(np.float64)

            for c in range(C_sim):
                # Sample y_t from true exponential-tilted policy p_c(v | h_t) propto q_t(v) exp(theta_c^T f_t(v))
                y_gen = np.empty(T_seq, dtype=np.int64)
                for t in range(T_seq):
                    tilt_v = (
                        true_tilts[c, CHOICE_FEATURE_NAMES.index("surprisal_high_entropy")] * hi_gate[t] * neg_lq_obs[t]
                        + Phi @ true_tilts[c, 11:]
                    )
                    log_pc = np.log(np.clip(Q_obs[t], 1e-300, 1.0)) + tilt_v
                    pc = np.exp(log_pc - logsumexp(log_pc))
                    y_gen[t] = int(rng.choice(V_test, p=pc))
                seqs.append((y_gen, obs_logits))
                ys.append(f"gen_model_{c}")
                pids.append(f"prompt_{p_offset + p:04d}")
        return seqs, np.array(ys, dtype=object), np.array(pids, dtype=object)

    tr_seqs, y_tr, p_tr = _simulate_dataset(n_prompts=45, p_offset=0)
    ho_seqs, y_ho, p_ho = _simulate_dataset(n_prompts=25, p_offset=1000)
    assert len(set(p_tr.tolist()) & set(p_ho.tolist())) == 0

    U_tr, I_tr, _ = ext.extract_batch(tr_seqs, input_is_logits=True)
    U_ho, I_ho, _ = ext.extract_batch(ho_seqs, input_is_logits=True)

    clf = ExponentialTiltFisherDiscriminant().fit(U_tr, I_tr, y_tr, prompt_ids=p_tr)
    llrs_ho = clf.log_likelihood_ratios(U_ho, I_ho)
    probs_ho = clf.predict_proba(U_ho, I_ho)
    preds_ho = clf.predict(U_ho, I_ho)
    ho_bal_acc = float(balanced_accuracy_score(y_ho, preds_ho))

    # Verify exact second-order LLR formula bit-for-bit: theta_c^T U - 0.5 * theta_c^T I theta_c
    assert clf.theta_ is not None
    manual_llr_0 = np.array([
        float(clf.theta_[c] @ U_ho[0] - 0.5 * (clf.theta_[c] @ I_ho[0] @ clf.theta_[c]))
        for c in range(C_sim)
    ])
    err_llr_formula = float(np.max(np.abs(llrs_ho[0] - manual_llr_0)))
    exp_0 = clf.explain_passage(U_ho[0], I_ho[0], "gen_model_0", "gen_model_1")

    assert err_llr_formula < 1e-12, f"Second-order LLR formula mismatch: {err_llr_formula}"
    assert exp_0["decomposition_error"] < 1e-12, f"Explain decomposition mismatch: {exp_0['decomposition_error']}"
    assert ho_bal_acc >= 0.80, f"Expected strong unseen-prompt tilt recovery (>=0.80), got {ho_bal_acc:.4f}"

    summary = {
        "n_total_features": ext.n_features,
        "n_choice_features": N_CHOICE_FEATURES,
        "n_temporal_features": N_TEMPORAL_FEATURES,
        "factored_vs_bruteforce_max_err_U": err_U,
        "factored_vs_bruteforce_max_err_I": err_I,
        "min_eig_fisher_I": min_eig_I,
        "perm_null_burstiness_mean": round(mean_perm_B, 5),
        "temporal_unshuffled_vs_shuffled_bal_acc": [round(acc_temp_orig, 4), round(acc_temp_shuf, 4)],
        "em_dash_equal_count_U_high_vs_low_opp": [
            round(float(pa_dash["U"][dash_feat_col]), 4),
            round(float(pb_dash["U"][dash_feat_col]), 4),
        ],
        "second_order_llr_formula_max_err": err_llr_formula,
        "explain_decomposition_err": float(exp_0["decomposition_error"]),
        "synthetic_tr_cv_bal_acc": round(clf.cv_bal_acc_, 4),
        "synthetic_unseen_prompt_bal_acc": round(ho_bal_acc, 4),
        "selected_kappa_I": clf.best_kappa_,
        "selected_ridge": clf.best_ridge_,
        "zero_moe_gates": True,
    }
    if verbose:
        print("[ConditionalChoiceFisher] All 4 mathematical & zero-leakage unit tests PASSED:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
    return summary


__all__ = [
    "STATIC_VOCAB_FEATURE_NAMES",
    "CHOICE_FEATURE_NAMES",
    "TEMPORAL_FEATURE_NAMES",
    "FISHER_CHOICE_FEATURE_NAMES",
    "N_CHOICE_FEATURES",
    "N_TEMPORAL_FEATURES",
    "N_TOTAL_FISHER_FEATURES",
    "build_vocab_category_matrix",
    "build_synthetic_vocab",
    "ConditionalTokenChoiceFisherExtractor",
    "ExponentialTiltFisherDiscriminant",
    "run_conditional_choice_fisher_unit_tests",
]


if __name__ == "__main__":
    run_conditional_choice_fisher_unit_tests(verbose=True)
