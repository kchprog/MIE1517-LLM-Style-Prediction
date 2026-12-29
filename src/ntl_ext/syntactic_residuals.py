"""
Syntactic Event-Conditioned & Temporal-Depth Residual Fingerprinting (`DRIFT-SynRes`).

Key scientific mechanisms:
  1. Depth-Residual Innovations:
       Delta_depth h^(l) = h^(l) - h^(l-1)  at L5 (early syntax/cadence block) & L23 (discourse block)
     Removes accumulated residual-stream collinearity to isolate each block's marginal computation.
  2. Causal Running Innovation Residual (Temporal Topic-Detrending):
       r_t^(l) = h_t^(l) - mean(h_{1:t-1}^(l))
     As the observer reads tokens 1..T, prefix mean absorbs static prompt shadow mu_p; the running
     innovation r_t captures purely how the passage departs from its own evolving baseline.
  3. Syntactic Event-Conditioned Hidden-State Residuals (Topic-Cancelled Contextual Syntax):
     Every Qwen token piece is classified into 5 universal syntactic roles (zero external parser):
       0: SENT_START   (sentence/paragraph opening tokens & discourse markers)
       1: FUNC_WORD    (closed-class syntactic glue: prepositions, auxiliaries, conjunctions, determiners)
       2: CONTENT      (open-class topical/lexical tokens)
       3: CLAUSE_PUNCT (clause pivots & formatting: `, ; : — – - ( ) " \n * #`)
       4: SENT_END     (sentence-closing tokens immediately preceding `. ? ! \n`)
     From these masks we compute, in full 4,096-D space:
       - h_func:          mean hidden state on function/glue words
       - h_punct:         mean hidden state on clause/rhetorical punctuation pivots
       - h_syn_contrast:  mean(h_{FUNC+PUNCT}) - mean(h_{CONTENT})   [topic mu_p cancels inside 1 passage!]
       - h_cadence:       mean(h_{SENT_END}) - mean(h_{SENT_START})   [opening-to-closing syntactic arc!]
       - h_punct_jump:    mean_{t in PUNCT}(h_t - h_{t-1})            [hidden impulse entering a clause pivot!]
       - h_post_jump:     mean_{t in PUNCT}(h_{t+1} - h_t)            [hidden impulse exiting a clause pivot!]
  4. Pure 5-State Syntactic Role Markov Fingerprint (Vocabulary- & Topic-Free):
     Exact per-passage 5x5 empirical transition probabilities (25 dims), stationary role fractions (5 dims),
     entropy rate & mixing gap (2 dims), plus clause/sentence/content-run length progression stats (16 dims)
     = 48-D pure syntactic transition & rhythm vector.
"""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

import numpy as np

# Universal closed-class English function / syntactic-glue lexicon (classic forensic stylometry)
FUNCTION_WORDS = frozenset(
    {
        "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into",
        "through", "during", "before", "after", "above", "below", "between", "under", "over",
        "about", "against", "without", "within", "along", "across", "behind", "beyond", "upon",
        "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "and", "or", "but", "nor", "yet", "so", "if", "then", "than", "that", "which", "who", "whom",
        "whose", "what", "when", "where", "why", "how", "while", "whereas", "whereby", "wherein",
        "although", "though", "even", "because", "since", "unless", "until", "whether", "however",
        "moreover", "furthermore", "therefore", "thus", "hence", "consequently", "nevertheless",
        "nonetheless", "instead", "rather", "meanwhile", "similarly", "conversely", "ultimately",
        "not", "no", "never", "only", "just", "also", "too", "very", "more", "most", "less", "least",
        "much", "many", "such", "each", "every", "both", "either", "neither", "all", "any", "some",
        "other", "another", "same", "own", "its", "it", "they", "them", "their", "theirs", "we", "us",
        "our", "ours", "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "i", "me", "my",
        "this", "these", "those", "there", "here", "one", "ones", "often", "still", "already", "merely",
    }
)

# Role IDs
ROLE_SENT_START = 0
ROLE_FUNC_WORD = 1
ROLE_CONTENT = 2
ROLE_CLAUSE_PUNCT = 3
ROLE_SENT_END = 4
N_SYNTACTIC_ROLES = 5

# 8 full-4096-D residual & syntactic-event views extracted per hooked layer
RESIDUAL_VIEW_NAMES: Tuple[str, ...] = (
    "mean",            # 0: static global mean (Champion M4 anchor)
    "depth_res",       # 1: mean(h^(l) - h^(l-1)) exact block residual update
    "causal_innov",    # 2: mean(h_t - mean(h_{1:t-1})) causal running innovation residual
    "syn_func",        # 3: mean hidden state on function/glue words
    "syn_punct",       # 4: mean hidden state on clause/rhetorical punctuation pivots
    "syn_contrast",    # 5: mean(h_{FUNC+PUNCT}) - mean(h_{CONTENT}) [topic-cancelled syntax!]
    "cadence_res",     # 6: mean(h_{SENT_END}) - mean(h_{SENT_START}) [sentence cadence arc!]
    "punct_impulse",   # 7: 0.5 * (mean_{p}(h_p - h_{p-1}) - mean_{p}(h_{p+1} - h_p)) [clause boundary curvature]
)
N_RESIDUAL_VIEWS = len(RESIDUAL_VIEW_NAMES)
N_SYNTACTIC_MARKOV_FEATS = 48

_SENT_TERM_RE = re.compile(r"[.!?]+[\"'”’)\]]*$")
_CLAUSE_PUNCT_RE = re.compile(r"[,;:—–\-\(\)\[\]\"'“”‘’\*#`\n]")
_ALPHA_RE = re.compile(r"[a-zA-Z]+")


def classify_token_syntactic_roles(token_pieces: Sequence[str]) -> np.ndarray:
    """
    Classify each decoded BPE token piece `t = 0..T-1` into one of 5 universal syntactic roles:
      0=SENT_START, 1=FUNC_WORD, 2=CONTENT, 3=CLAUSE_PUNCT, 4=SENT_END.
    Fast, deterministic, zero external NLP dependencies, works directly on Qwen tokenizer output.
    """
    T = len(token_pieces)
    roles = np.full(T, ROLE_CONTENT, dtype=np.int8)
    if T == 0:
        return roles

    sent_boundary_next = True
    open_countdown = 0

    for t, raw in enumerate(token_pieces):
        s = raw.replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ")
        st = s.strip()
        has_nl = "\n" in s

        # Pure punctuation / formatting / newline token
        alpha_match = _ALPHA_RE.findall(st)
        is_sent_term = bool(st and _SENT_TERM_RE.search(st))
        is_clause_punct = (not alpha_match) and (bool(_CLAUSE_PUNCT_RE.search(s)) or has_nl)

        if is_sent_term and not alpha_match:
            roles[t] = ROLE_SENT_END
            if t > 0 and roles[t - 1] in (ROLE_CONTENT, ROLE_FUNC_WORD):
                roles[t - 1] = ROLE_SENT_END
            sent_boundary_next = True
            open_countdown = 0
            continue

        if is_clause_punct:
            roles[t] = ROLE_CLAUSE_PUNCT
            if has_nl:
                sent_boundary_next = True
                open_countdown = 0
            continue

        word = alpha_match[0].lower() if alpha_match else ""
        if sent_boundary_next:
            roles[t] = ROLE_SENT_START
            sent_boundary_next = False
            open_countdown = 1  # tag first 1-2 tokens of sentence opening
        elif open_countdown > 0 and word in FUNCTION_WORDS:
            roles[t] = ROLE_SENT_START
            open_countdown -= 1
        elif word in FUNCTION_WORDS:
            roles[t] = ROLE_FUNC_WORD
            open_countdown = 0
        else:
            roles[t] = ROLE_CONTENT
            open_countdown = 0

        if is_sent_term:
            roles[t] = ROLE_SENT_END
            sent_boundary_next = True
            open_countdown = 0

    return roles


def compute_syntactic_markov_features(roles: np.ndarray) -> np.ndarray:
    """
    Compute 48-D topic- and vocabulary-free syntactic Markov & rhythm progression vector from `roles: (T,)`:
      - [0..24]:  smoothed 5x5 syntactic role transition probability matrix P_hat(j | i) (25 dims)
      - [25..29]: empirical role occupancy fractions pi_hat (5 dims)
      - [30..31]: syntactic Markov entropy rate & spectral mixing gap 1 - |lambda_2| (2 dims)
      - [32..39]: early-half vs late-half role-fraction shifts (5 dims) + punctuation/function-word
                  density ratio & opening/closing punctuation shift (3 dims)
      - [40..47]: run-length rhythm moments (mean/std/max content-token run length, clause-span length
                  mean/std, sentence-span length mean/std, sentence-length linear progression slope) (8 dims)
    """
    out = np.zeros(N_SYNTACTIC_MARKOV_FEATS, dtype=np.float32)
    T = len(roles)
    if T < 4:
        return out

    K = N_SYNTACTIC_ROLES
    counts = np.zeros((K, K), dtype=np.float64)
    np.add.at(counts, (roles[:-1], roles[1:]), 1.0)
    alpha = 0.25
    P = (counts + alpha) / (counts.sum(axis=-1, keepdims=True) + K * alpha)
    occ = np.bincount(roles, minlength=K).astype(np.float64) / T

    out[0:25] = P.ravel().astype(np.float32)
    out[25:30] = occ.astype(np.float32)

    # Entropy rate & mixing gap
    H_rows = -np.sum(P * np.log(np.clip(P, 1e-12, 1.0)), axis=-1)
    out[30] = float(np.dot(occ, H_rows))
    eigs = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    out[31] = float(1.0 - eigs[1]) if len(eigs) > 1 else 1.0

    # Early-half vs late-half syntactic drift across the passage
    mid = T // 2
    occ_early = np.bincount(roles[:mid], minlength=K).astype(np.float64) / max(mid, 1)
    occ_late = np.bincount(roles[mid:], minlength=K).astype(np.float64) / max(T - mid, 1)
    out[32:37] = (occ_late - occ_early).astype(np.float32)

    out[37] = float(occ[ROLE_FUNC_WORD] / max(occ[ROLE_CONTENT], 1e-4))
    out[38] = float(occ[ROLE_CLAUSE_PUNCT] / max(occ[ROLE_SENT_END], 1e-4))
    # First-quarter vs last-quarter clause punctuation density shift
    q = max(1, T // 4)
    out[39] = float(np.mean(roles[-q:] == ROLE_CLAUSE_PUNCT) - np.mean(roles[:q] == ROLE_CLAUSE_PUNCT))

    # Content-run lengths (consecutive CONTENT tokens between syntactic anchors)
    content_runs: List[int] = []
    cur = 0
    for r in roles:
        if r == ROLE_CONTENT:
            cur += 1
        elif cur > 0:
            content_runs.append(cur)
            cur = 0
    if cur > 0:
        content_runs.append(cur)
    if content_runs:
        cr = np.asarray(content_runs, dtype=np.float64)
        out[40] = float(cr.mean())
        out[41] = float(cr.std())
        out[42] = float(np.log1p(cr.max()))

    # Clause spans (distance between CLAUSE_PUNCT or SENT_END boundaries)
    clause_pos = np.where((roles == ROLE_CLAUSE_PUNCT) | (roles == ROLE_SENT_END))[0]
    if len(clause_pos) >= 2:
        csp = np.diff(clause_pos).astype(np.float64)
        out[43] = float(csp.mean())
        out[44] = float(csp.std())

    # Sentence spans & linear sentence-length progression slope (does the LLM write longer/shorter sentences toward the end?)
    sent_pos = np.where(roles == ROLE_SENT_END)[0]
    if len(sent_pos) >= 2:
        ssp = np.diff(sent_pos).astype(np.float64)
        out[45] = float(ssp.mean())
        out[46] = float(ssp.std())
        if len(ssp) >= 3:
            t_idx = np.linspace(-1.0, 1.0, len(ssp))
            out[47] = float(np.dot(t_idx, ssp - ssp.mean()) / max(np.dot(t_idx, t_idx), 1e-6))

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_residual_views_torch(
    h_tok,
    h_prev_layer_tok,
    roles_np: np.ndarray,
):
    """
    Given single-passage real-token hidden states at layer `l` (`h_tok: (T, d)` fp32) and
    layer `l-1` (`h_prev_layer_tok: (T, d)` fp32) plus `roles_np: (T,)` int8:
    Returns `(8, d)` fp32 tensor corresponding to `RESIDUAL_VIEW_NAMES`.
    """
    import torch

    T, d = h_tok.shape
    out = torch.zeros((N_RESIDUAL_VIEWS, d), dtype=torch.float32, device=h_tok.device)
    if T == 0:
        return out

    # 0: Global mean
    h_mean = h_tok.mean(dim=0)
    out[0] = h_mean

    # 1: Depth-residual block innovation mean(h^(l) - h^(l-1))
    dh_depth = h_tok - h_prev_layer_tok
    out[1] = dh_depth.mean(dim=0)

    # 2: Causal running innovation residual mean_{t>=1}(h_t - mean(h_{0..t-1}))
    if T >= 2:
        csum = torch.cumsum(h_tok[:-1], dim=0)
        denom = torch.arange(1, T, dtype=torch.float32, device=h_tok.device).unsqueeze(-1)
        prefix_mean = csum / denom
        innov = h_tok[1:] - prefix_mean
        out[2] = innov.mean(dim=0)
    else:
        out[2] = torch.zeros_like(h_mean)

    # Syntactic role masks
    roles_t = torch.tensor(roles_np, dtype=torch.int8, device=h_tok.device)
    m_start = roles_t == ROLE_SENT_START
    m_func = roles_t == ROLE_FUNC_WORD
    m_cont = roles_t == ROLE_CONTENT
    m_punct = roles_t == ROLE_CLAUSE_PUNCT
    m_end = roles_t == ROLE_SENT_END
    m_syn = m_func | m_punct

    def _safe_mean(mask, fallback):
        return h_tok[mask].mean(dim=0) if bool(mask.any()) else fallback

    h_func = _safe_mean(m_func, h_mean)
    h_punct = _safe_mean(m_punct, h_mean)
    h_syn = _safe_mean(m_syn, h_mean)
    h_cont = _safe_mean(m_cont, h_mean)
    h_start = _safe_mean(m_start, h_tok[: max(1, T // 8)].mean(dim=0))
    h_end = _safe_mean(m_end, h_tok[-max(1, T // 8) :].mean(dim=0))

    def _ortho_residual(target, carrier):
        """Exact Gram-Schmidt orthogonal residual: target - proj_{carrier}(target), so <out, carrier> == 0 identically."""
        denom = torch.dot(carrier, carrier).clamp_min(1e-8)
        return target - (torch.dot(target, carrier) / denom) * carrier

    # 3: Function-word residual orthogonal to global passage mean (strips shared residual-stream carrier!)
    out[3] = _ortho_residual(h_func, h_mean)
    # 4: Clause-punctuation residual orthogonal to global passage mean
    out[4] = _ortho_residual(h_punct, h_mean)
    # 5: Gram-Schmidt orthogonal syntactic contrast: h_{FUNC+PUNCT} _|_ h_{CONTENT} (0% parallel topic carrier!)
    out[5] = _ortho_residual(h_syn, h_cont)
    # 6: Gram-Schmidt orthogonal sentence cadence: h_{SENT_END} _|_ h_{SENT_START}
    out[6] = _ortho_residual(h_end, h_start)

    # 7: Clause-boundary hidden impulse curvature across punctuation transitions
    if T >= 3:
        p_idx = torch.where(m_punct)[0]
        p_in = p_idx[p_idx > 0]
        p_out = p_idx[p_idx < T - 1]
        j_in = (h_tok[p_in] - h_tok[p_in - 1]).mean(dim=0) if len(p_in) > 0 else (h_tok[1:] - h_tok[:-1]).mean(dim=0)
        j_out = (h_tok[p_out + 1] - h_tok[p_out]).mean(dim=0) if len(p_out) > 0 else (h_tok[1:] - h_tok[:-1]).mean(dim=0)
        # Second-difference impulse across clause boundary: (h_p - h_{p-1}) - (h_{p+1} - h_p)
        out[7] = 0.5 * (j_in - j_out)
    else:
        out[7] = torch.zeros_like(h_mean)

    return out
