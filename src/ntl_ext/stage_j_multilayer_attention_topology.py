"""
Stage J — Multi-Layer Value-Free (`QK^T`) Attention-Matrix Topology & Cross-Passage
Alignment Asymmetry Probing (`src/ntl_ext/stage_j_multilayer_attention_topology.py`).

Why Value-Free (`V`-free) `O(T^2)` Stochastic Attention Routing Avoids Collinear Hidden-State Bloat:
  - Across Stages A-I (22 modules), every transformer feature extracted hidden states `H^{(l)}` or
    `attn_output = A^{(l)} V^{(l)} W_O^{(l)}`, whose `>0.92` inter-layer residual cosine and `4096-D`
    `V`-matrix semantic topic vectors inflate effective degrees of freedom without breaking intra-clade
    distillation twins (`{claude-fable-5, glm-5.3, glm-5.3-flash}`).
  - By contrast, the raw stochastic routing matrix
        A^{(l, h)} = softmax(Q^{(l, h)} (K^{(l, h)})^T / sqrt(d_h) + M)  in [0, 1]^{T x T}
    contains ZERO `V`-matrix semantic vectors (`0` `OV`-circuit topic write bloat!), isolating pure
    syntactic/discourse wiring topology and RLHF/distillation cross-passage coverage asymmetry.

Implements Two Compact, Non-Redundant Streaming Operators (reduced inside layer-wise forward hooks
so peak attention-map memory is strictly `O(1 * B * H * T^2)` for ONE layer at a time, NEVER `L_layers`!):

  (A) Single-Passage Multi-Layer Per-Head `V`-Free Routing Topology
      Across 3 canonical mechanistic bands (`early_syntactic` L1..6, `mid_induction` L10..16,
      `deep_discourse` L20..28), reduces each head `(l, h)` in-hook to 8 pure topological scalars:
        0. `row_shannon_entropy_norm`: length-normalized query Shannon entropy
        1. `attention_sink_mass_s01`:  idle probability mass parked on sink tokens `s in {0, 1}`
        2. `punct_anchor_incoming_mass`: incoming routing onto punctuation/formatting pivots
        3. `func_word_incoming_mass`:    incoming routing onto closed-class function words
        4. `dist_local_le4_mass`:        non-sink local routing (`|i - j| <= 4`)
        5. `dist_clause_5_32_mass`:      non-sink clause-range routing (`5 <= |i - j| <= 32`)
        6. `dist_long_gt32_mass`:        non-sink long-range discourse routing (`|i - j| > 32`)
        7. `prev_occ_induction_echo_mass`: Olsson `[A][B]...[A]->[B]` induction + lexical self-echo mass
      Followed by training-only `ObliqueLEACE` length-confounder erasure and Within-Prompt Two-Factor
      Mirror-PLDA + Conditional Gaussian Quadratic 28-pair sibling scoring (`e(j,i) == -e(i,j)`).

  (B) Cross-Passage `[CLS] Passage_A [SEP] Passage_B [SEP]` Multi-Layer Alignment Asymmetry
      Across ALL layers `l` and heads `h` of a `trust_remote_code=False` bidirectional transformer,
      reduces each head `(l, h)` in-hook to 8 cross-segment alignment asymmetry scalars:
        0. `novelty_max_coverage_asym`:
             (1/|A|) sum_{i in A} max_{j in B} A_{i,j} - (1/|B|) sum_{j in B} max_{i in A} A_{j,i}
           (tests whether one passage is a smooth distilled summary covered by the rival while the
           rival contains unaligned idiosyncratic rhetorical spikes!)
        1. `cond_peak_alignment_asym`:  conditional row-normalized 1-to-1 peak alignment asymmetry
        2. `cross_segment_mass_asym`:   total `A -> B` minus `B -> A` cross-segment routing mass
        3. `cross_attention_entropy_asym`: length-normalized cross-segment Shannon entropy asymmetry
        4. `alignment_spike_std_asym`:  SD_{i in A}(max_{j in B} A_{i,j}) - SD_{j in B}(max_{i in A} A_{j,i})
        5. `opening_anchor_cross_asym`: cross-routing into rival opening-32 framing window
        6. `cls_sep_to_segment_asym`:   `[CLS]`/`[SEP]` delimiter readout asymmetry (`A` vs `B`)
        7. `segment_to_sep_sink_asym`:  segment-to-`[SEP]` delimiter sink parking asymmetry (`A` vs `B`)
      Explicitly skew-symmetrized over `(A, B)` and `(B, A)` passes:
        psi(x_i, x_j) = 0.5 * (f(x_i, x_j) - f(x_j, x_i))
      scored via bias-free L2-regularized 28-pair readouts, and exported as a pure-numeric
      (`allow_pickle=False`) Stage I/J Hodge-ready 28-pair edge pack (`0` `te20` touch!).

Note: Top-level imports use ONLY `numpy` and `scipy` (lazy `torch`/`transformers` inside GPU extractors)
so local CPU invariant verification runs in `< 90 MB` WorkingSet RAM without heavy DLL bloat.
"""
from __future__ import annotations

from collections import defaultdict
import inspect
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.optimize import minimize
from scipy.special import expit


# =============================================================================
# 1. Canonical 18-Model, 4-Clade, 28-Intra-Clade Pair & Feature Definitions
# =============================================================================

DEFAULT_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}

SORTED_18_MODELS: Tuple[str, ...] = (
    "claude-fable-5",          # 0
    "claude-opus-4-6",         # 1
    "claude-opus-4-8",         # 2
    "claude-opus-5",           # 3
    "claude-sonnet-5",         # 4
    "gemini-3.1-pro-preview",  # 5
    "gemini-3.6-flash",        # 6
    "gemini-3.7-flash",        # 7
    "gemini-3.8-flash",        # 8
    "glm-5.3",                 # 9
    "glm-5.3-flash",           # 10
    "gpt-5.5",                 # 11
    "gpt-5.6-luna",            # 12
    "gpt-5.6-sol",             # 13
    "gpt-5.6-terra",           # 14
    "gpt-6-astra",             # 15
    "kimi-k3",                 # 16
    "qwen3.8-max",             # 17
)

INTRA_28_PAIRS: List[Tuple[int, int]] = sorted({
    (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
    for ct in DEFAULT_SIBLING_CLADES.values()
    for u in range(len(ct))
    for v in range(u + 1, len(ct))
})
PAIR_TO_K28: Dict[Tuple[int, int], int] = {ab: idx for idx, ab in enumerate(INTRA_28_PAIRS)}

PRIMARY_6_BOTTLENECK_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 9),    # claude-fable-5 <-> glm-5.3
    (0, 10),   # claude-fable-5 <-> glm-5.3-flash
    (0, 16),   # claude-fable-5 <-> kimi-k3
    (7, 8),    # gemini-3.7-flash <-> gemini-3.8-flash
    (9, 10),   # glm-5.3 <-> glm-5.3-flash
    (12, 13),  # gpt-5.6-luna <-> gpt-5.6-sol
)

TWIN_FOCUS_10_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 9),
    (0, 10),
    (0, 16),
    (7, 8),
    (9, 10),
    (9, 16),
    (10, 16),
    (12, 13),
    (12, 14),
    (13, 14),
)

SINGLE_HEAD_TOPO_FEATURE_NAMES: Tuple[str, ...] = (
    "row_shannon_entropy_norm",
    "attention_sink_mass_s01",
    "punct_anchor_incoming_mass",
    "func_word_incoming_mass",
    "dist_local_le4_mass",
    "dist_clause_5_32_mass",
    "dist_long_gt32_mass",
    "prev_occ_induction_echo_mass",
)
N_SINGLE_HEAD_FEATS: int = len(SINGLE_HEAD_TOPO_FEATURE_NAMES)  # 8

CROSS_HEAD_ASYM_FEATURE_NAMES: Tuple[str, ...] = (
    "novelty_max_coverage_asym",
    "cond_peak_alignment_asym",
    "cross_segment_mass_asym",
    "cross_attention_entropy_asym",
    "alignment_spike_std_asym",
    "opening_anchor_cross_asym",
    "cls_sep_to_segment_asym",
    "segment_to_sep_sink_asym",
)
N_CROSS_HEAD_FEATS: int = len(CROSS_HEAD_ASYM_FEATURE_NAMES)  # 8


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


# =============================================================================
# 2. Lean BPE Word-Boundary 8-Role Syntactic Classifier & 3-Band Layer Resolver
# =============================================================================

ROLE8_SENT_START = 0
ROLE8_FUNC_WORD = 1
ROLE8_CONTENT = 2
ROLE8_COMMA = 3
ROLE8_RHET_PUNCT = 4
ROLE8_STRUCT_FMT = 5
ROLE8_QUOTE_PAREN = 6
ROLE8_SENT_END = 7

FUNCTION_WORDS_LEXICON = frozenset({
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
})

_ALPHA_RE = re.compile(r"[a-zA-Z]+")
_SENT_TERM_RE = re.compile(r"[.!?]+[\"'”’)\]]*$")
_RHET_PUNCT_RE = re.compile(r"[;:—–]|--")
_QUOTE_PAREN_RE = re.compile(r"[\"'“”‘’\(\)\[\]]")
_STRUCT_FMT_RE = re.compile(r"[\n\*#`]")


def classify_bpe_tokens_8roles_lean(token_pieces: Sequence[str]) -> np.ndarray:
    """
    Self-contained word-boundary-aware 8-role BPE syntactic classifier matching
    `vox_extractor_v2.classify_bpe_tokens_8roles` identically without eager package imports.
    """
    T = len(token_pieces)
    roles = np.full(T, ROLE8_CONTENT, dtype=np.int8)
    if T == 0:
        return roles

    decoded = [str(p).replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n") for p in token_pieces]
    spans: List[Tuple[int, int, str]] = []
    t = 0
    while t < T:
        s = decoded[t]
        if not _ALPHA_RE.search(s):
            spans.append((t, t + 1, s))
            t += 1
            continue
        t_end = t + 1
        acc = [s]
        while t_end < T:
            nxt = decoded[t_end]
            if (nxt and nxt[0] in " \t\n\r") or not _ALPHA_RE.search(nxt):
                break
            if acc[-1].rstrip() and not acc[-1].rstrip()[-1].isalnum():
                break
            acc.append(nxt)
            t_end += 1
        spans.append((t, t_end, "".join(acc)))
        t = t_end

    sent_start_next = True
    for a, b, raw_span in spans:
        st = raw_span.strip()
        alpha = _ALPHA_RE.findall(st)
        has_nl = "\n" in raw_span
        if not alpha:
            if st and _SENT_TERM_RE.search(st):
                roles[a:b] = ROLE8_SENT_END
                sent_start_next = True
            elif _RHET_PUNCT_RE.search(raw_span):
                roles[a:b] = ROLE8_RHET_PUNCT
            elif "," in raw_span:
                roles[a:b] = ROLE8_COMMA
            elif has_nl or _STRUCT_FMT_RE.search(raw_span):
                roles[a:b] = ROLE8_STRUCT_FMT
                if has_nl:
                    sent_start_next = True
            elif _QUOTE_PAREN_RE.search(raw_span):
                roles[a:b] = ROLE8_QUOTE_PAREN
            else:
                roles[a:b] = ROLE8_STRUCT_FMT
            continue

        word = alpha[0].lower()
        if sent_start_next:
            roles[a:b] = ROLE8_SENT_START
            sent_start_next = False
        elif word in FUNCTION_WORDS_LEXICON:
            roles[a:b] = ROLE8_FUNC_WORD
        else:
            roles[a:b] = ROLE8_CONTENT

        if _SENT_TERM_RE.search(st):
            roles[b - 1] = ROLE8_SENT_END
            sent_start_next = True

    return roles


def resolve_three_attention_bands(
    n_layers: int,
    custom_bands: Optional[Dict[str, Sequence[int]]] = None,
) -> Dict[str, Tuple[int, ...]]:
    """
    Resolves the 3 canonical mechanistic `V`-free routing bands (`early_syntactic`, `mid_induction`,
    `deep_discourse`) for any backbone depth `n_layers >= 3`:
      - `n_layers >= 29` (e.g. 36-layer Qwen3-4B/8B, 32-layer Llama): exact 0-based `L1..6`, `L10..16`, `L20..28`.
      - `n_layers == 28` (e.g. 28-layer Qwen2.5/Qwen3-1.7B): exact 1-based `L1..6` (`0..5`), `L10..16` (`9..15`), `L20..28` (`19..27`).
      - `n_layers < 28` (e.g. 24-layer RoBERTa-large, 22-layer ModernBERT, 12-layer DeBERTa-v3/RoBERTa-base,
        or compact CPU unit-test stacks): disjoint proportional early / mid / deep layer ranges.
    """
    L = int(n_layers)
    if L < 3:
        raise ValueError(f"resolve_three_attention_bands requires n_layers >= 3, got {L}")

    if custom_bands is not None:
        out: Dict[str, Tuple[int, ...]] = {}
        for k in ("early_syntactic", "mid_induction", "deep_discourse"):
            vals = tuple(sorted({int(x) for x in custom_bands[k] if 0 <= int(x) < L}))
            if not vals:
                raise ValueError(f"Custom attention band `{k}` has no valid layer indices for n_layers={L}")
            out[k] = vals
        return out

    if L >= 29:
        return {
            "early_syntactic": (1, 2, 3, 4, 5, 6),
            "mid_induction": (10, 11, 12, 13, 14, 15, 16),
            "deep_discourse": (20, 21, 22, 23, 24, 25, 26, 27, 28),
        }
    if L == 28:
        return {
            "early_syntactic": (0, 1, 2, 3, 4, 5),
            "mid_induction": (9, 10, 11, 12, 13, 14, 15),
            "deep_discourse": (19, 20, 21, 22, 23, 24, 25, 26, 27),
        }

    e_hi = max(1, int(round(6.0 * L / 28.0)))
    m_lo = max(e_hi, int(round(9.0 * L / 28.0)))
    m_hi = max(m_lo + 1, int(round(16.0 * L / 28.0)))
    d_lo = max(m_hi, int(round(19.0 * L / 28.0)))
    d_lo = min(d_lo, L - 1)
    m_hi = min(m_hi, d_lo) if d_lo > m_lo else m_lo + 1
    return {
        "early_syntactic": tuple(range(0, min(e_hi, L - 2))),
        "mid_induction": tuple(range(min(m_lo, L - 2), min(max(m_hi, m_lo + 1), L - 1))),
        "deep_discourse": tuple(range(min(d_lo, L - 1), L)),
    }


# =============================================================================
# 3. Operator (A): Single-Passage `V`-Free Routing Masks & In-Hook Reduction
# =============================================================================

def build_single_passage_routing_masks_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    token_pieces_batch: Sequence[Sequence[str]],
    is_causal: bool = True,
    trim_sink: int = 2,
) -> Dict[str, np.ndarray]:
    """
    Precomputes pure token- & syntax-level masks once per batch so every hooked layer `l` reduces
    `A^{(l, h)}` in `O(B * H * T^2)` inside its forward hook with zero `V`-matrix dependence!

    Note on Partition of Unity:
      For every non-sink query row `i >= 2` whose attended keys all satisfy `attention_mask == 1`,
      non-sink keys `j not in {0, 1}` partition disjointly into `|i - j| <= 4`, `5 <= |i - j| <= 32`,
      and `|i - j| > 32`, so:
          `sink_mass + dist_local_le4 + dist_clause_5_32 + dist_long_gt32 == 1.0`
      identically, preventing `BOS`/`CLS` sink parking (`j in {0, 1}`) from contaminating long-range
      (`> 32` tok) discourse lookback!
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    msk = (np.asarray(attention_mask) > 0).astype(np.float64)
    B, T = ids.shape

    query_mask = np.zeros((B, T), dtype=np.float64)
    sink_key = np.zeros((B, T), dtype=np.float64)
    punct_key = np.zeros((B, T), dtype=np.float64)
    func_key = np.zeros((B, T), dtype=np.float64)
    log_avail_keys = np.ones((B, T), dtype=np.float64) * math.log(2.0)

    punct_set = (ROLE8_COMMA, ROLE8_RHET_PUNCT, ROLE8_STRUCT_FMT, ROLE8_QUOTE_PAREN, ROLE8_SENT_END)

    for bi in range(B):
        valid_idx = np.where(msk[bi] > 0.5)[0]
        Lb = len(valid_idx)
        if Lb == 0:
            continue
        # Handle both right-padded and left-padded tokenizers cleanly via relative valid positions
        s_eff = int(trim_sink) if Lb > (int(trim_sink) + 2) else (1 if Lb > 2 else 0)
        sink_pos = valid_idx[: min(2, Lb)]
        sink_key[bi, sink_pos] = 1.0

        q_pos = valid_idx[s_eff:]
        if len(q_pos) == 0:
            q_pos = valid_idx
        query_mask[bi, q_pos] = 1.0

        pieces = list(token_pieces_batch[bi])
        if len(pieces) == Lb:
            roles_valid = classify_bpe_tokens_8roles_lean(pieces)
        else:
            sub_pieces = [pieces[int(p)] if int(p) < len(pieces) else "" for p in valid_idx]
            roles_valid = classify_bpe_tokens_8roles_lean(sub_pieces)

        for loc_k, abs_j in enumerate(valid_idx):
            if loc_k >= 2:
                rj = int(roles_valid[loc_k])
                if rj in punct_set:
                    punct_key[bi, abs_j] = 1.0
                elif rj == ROLE8_FUNC_WORD:
                    func_key[bi, abs_j] = 1.0
            n_keys_i = (loc_k + 1) if is_causal else Lb
            log_avail_keys[bi, abs_j] = math.log(float(max(n_keys_i, 2)))

    pos = np.arange(T, dtype=np.int64)
    dist = np.abs(pos[:, None] - pos[None, :])  # (T, T)
    if is_causal:
        allowed_dir = (pos[None, :] <= pos[:, None]).astype(np.float64)[None, :, :]
    else:
        allowed_dir = np.ones((1, T, T), dtype=np.float64)

    valid_pair = (msk[:, :, None] * msk[:, None, :]) * allowed_dir  # (B, T, T)
    non_sink_pair = valid_pair * (1.0 - sink_key[:, None, :])

    local_pair = non_sink_pair * (dist[None, :, :] <= 4).astype(np.float64)
    clause_pair = non_sink_pair * ((dist[None, :, :] >= 5) & (dist[None, :, :] <= 32)).astype(np.float64)
    long_pair = non_sink_pair * (dist[None, :, :] > 32).astype(np.float64)

    # Previous-occurrence lexical self-echo (id_i == id_j, j != i) + Olsson induction ([A][B]...[A] -> [B]: id_i == id_{j-1})
    neq = (pos[:, None] != pos[None, :])[None, :, :]
    same_tok = (ids[:, :, None] == ids[:, None, :]) & neq
    prev_ids = np.full_like(ids, -999999)
    if T > 1:
        prev_ids[:, 1:] = np.where(msk[:, :-1] > 0.5, ids[:, :-1], -999999)
    not_adj_prev = (pos[:, None] != (pos[None, :] - 1))[None, :, :]
    olsson_ind = (ids[:, :, None] == prev_ids[:, None, :]) & neq & not_adj_prev
    induction_pair = non_sink_pair * (same_tok | olsson_ind).astype(np.float64)

    return {
        "query_mask": query_mask,
        "key_valid": msk,
        "sink_key": sink_key,
        "punct_key": punct_key,
        "func_key": func_key,
        "local_pair": local_pair,
        "clause_pair": clause_pair,
        "long_pair": long_pair,
        "induction_pair": induction_pair,
        "log_avail_keys": log_avail_keys,
    }


def reduce_single_passage_attention_layer_np(
    attn_probs: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Reduces one layer's `V`-free attention tensor `A^{(l)} in [0, 1]^{B x H x T x T}` immediately
    inside the forward hook to `(B, H, 8)` `float64` topological descriptors.
    """
    A = np.asarray(attn_probs, dtype=np.float64)
    q_msk = masks["query_mask"]  # (B, T)
    q_den = np.maximum(q_msk.sum(axis=1, keepdims=True), 1.0)  # (B, 1)
    q_w = (q_msk / q_den)[:, None, :]  # (B, 1, T)

    # 0. Length-normalized query row Shannon entropy (1 single scratch (B,H,T,T) buffer via in-place ops!)
    kv = masks["key_valid"][:, None, None, :]
    buf = np.maximum(A, 1e-12)
    np.log(buf, out=buf)
    buf *= A
    buf *= kv
    row_H = -np.sum(buf, axis=-1) / masks["log_avail_keys"][:, None, :]
    del buf
    ent_norm = np.sum(row_H * q_w, axis=-1)  # (B, H)

    # 1..3. 1-D key anchor incoming masses via single batched contraction (B, H, T, T) @ (B, 1, T, 3)
    k3 = np.stack([masks["sink_key"], masks["punct_key"], masks["func_key"]], axis=-1)  # (B, T, 3)
    m3_rows = np.einsum("bhij,bjc->bhic", A, k3)
    m3 = np.sum(m3_rows * q_w[:, :, :, None], axis=2)  # (B, H, 3)

    # 4..7. Distance profile (local <=4, clause 5..32, long >32) & Olsson/self-echo induction mass
    loc_m = np.sum(np.einsum("bhij,bij->bhi", A, masks["local_pair"]) * q_w, axis=-1)
    cls_m = np.sum(np.einsum("bhij,bij->bhi", A, masks["clause_pair"]) * q_w, axis=-1)
    lng_m = np.sum(np.einsum("bhij,bij->bhi", A, masks["long_pair"]) * q_w, axis=-1)
    ind_m = np.sum(np.einsum("bhij,bij->bhi", A, masks["induction_pair"]) * q_w, axis=-1)

    out = np.stack(
        [ent_norm, m3[:, :, 0], m3[:, :, 1], m3[:, :, 2], loc_m, cls_m, lng_m, ind_m],
        axis=-1,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def reduce_single_passage_attention_layer_torch(
    attn_probs: Any,
    masks_t: Dict[str, Any],
) -> np.ndarray:
    """
    GPU-vectorized in-hook reduction of `A^{(l)} in [0, 1]^{B x H x T x T}` -> `(B, H, 8)` NumPy array,
    allocating at most ONE temporary `(B, H, T, T)` tensor for `A * log(A)` before `A^{(l)}` is freed!
    """
    import torch

    A = attn_probs.float()
    q_w = masks_t["q_w"]  # (B, 1, T)
    buf = A.clamp(min=1e-12).log_()
    buf.mul_(A).mul_(masks_t["key_valid_4d"])
    row_H = -buf.sum(dim=-1) / masks_t["log_avail_3d"]
    del buf
    ent_norm = (row_H * q_w).sum(dim=-1)

    m3_rows = torch.matmul(A, masks_t["k3_4d"])  # (B, H, T, 3)
    m3 = (m3_rows * q_w.unsqueeze(-1)).sum(dim=2)

    B_a, H_a, T_a, _ = A.shape
    m4 = torch.bmm(A.reshape(B_a, H_a, T_a * T_a), masks_t["w_pairs_flat"])  # (B, H, 4)

    out = torch.cat([ent_norm.unsqueeze(-1), m3, m4], dim=-1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).detach()


# =============================================================================
# 4. Operator (B): Cross-Passage `[CLS] A [SEP] B [SEP]` Alignment Asymmetry
# =============================================================================

def build_cross_passage_masks_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    seq_ids_batch: Optional[Sequence[Optional[Sequence[Optional[int]]]]] = None,
    sep_token_id: Optional[int] = None,
    open_window: int = 32,
) -> Dict[str, np.ndarray]:
    """
    Builds exact `(seg_a, seg_b, open_a, open_b, sep_mask, cls_sep_mask)` masks of shape `(B, T)`
    for `[CLS] Passage_A [SEP] Passage_B [SEP]` (including RoBERTa `<s> A </s></s> B </s>` double-SEP!).
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    msk = (np.asarray(attention_mask) > 0).astype(np.float64)
    B, T = ids.shape

    seg_a = np.zeros((B, T), dtype=np.float64)
    seg_b = np.zeros((B, T), dtype=np.float64)
    open_a = np.zeros((B, T), dtype=np.float64)
    open_b = np.zeros((B, T), dtype=np.float64)
    sep_mask = np.zeros((B, T), dtype=np.float64)
    cls_sep_mask = np.zeros((B, T), dtype=np.float64)

    for bi in range(B):
        sids = seq_ids_batch[bi] if (seq_ids_batch is not None and bi < len(seq_ids_batch)) else None
        if sids is not None:
            cnt_a, cnt_b = 0, 0
            for ti, sid in enumerate(sids):
                if ti >= T or msk[bi, ti] <= 0.5:
                    continue
                if sid == 0:
                    seg_a[bi, ti] = 1.0
                    if cnt_a < open_window:
                        open_a[bi, ti] = 1.0
                        cnt_a += 1
                elif sid == 1:
                    seg_b[bi, ti] = 1.0
                    if cnt_b < open_window:
                        open_b[bi, ti] = 1.0
                        cnt_b += 1
                else:
                    cls_sep_mask[bi, ti] = 1.0
                    if ti > 0:
                        sep_mask[bi, ti] = 1.0
        else:
            valid_pos = np.where(msk[bi] > 0.5)[0]
            if len(valid_pos) >= 4:
                cls_sep_mask[bi, valid_pos[0]] = 1.0
                row_ids = ids[bi, valid_pos]
                sep_locs = (
                    np.where(row_ids == sep_token_id)[0]
                    if sep_token_id is not None
                    else np.zeros(0, dtype=np.int64)
                )
                if len(sep_locs) >= 1:
                    first_sep = int(sep_locs[0])
                    a_pos = valid_pos[1:first_sep]
                    b_start = first_sep + 1
                    while (
                        b_start < len(valid_pos) - 1
                        and sep_token_id is not None
                        and row_ids[b_start] == sep_token_id
                    ):
                        b_start += 1
                    b_end = (
                        int(sep_locs[-1])
                        if len(sep_locs) >= 2 and int(sep_locs[-1]) > b_start
                        else len(valid_pos) - 1
                    )
                    b_pos = valid_pos[b_start:b_end]
                    for sl in sep_locs:
                        if int(sl) > 0:
                            sep_mask[bi, valid_pos[int(sl)]] = 1.0
                            cls_sep_mask[bi, valid_pos[int(sl)]] = 1.0
                else:
                    mid = max(2, len(valid_pos) // 2)
                    a_pos = valid_pos[1:mid]
                    b_pos = valid_pos[mid:-1]
                    sep_mask[bi, valid_pos[-1]] = 1.0
                    cls_sep_mask[bi, valid_pos[-1]] = 1.0

                if len(a_pos) > 0:
                    seg_a[bi, a_pos] = 1.0
                    open_a[bi, a_pos[:open_window]] = 1.0
                if len(b_pos) > 0:
                    seg_b[bi, b_pos] = 1.0
                    open_b[bi, b_pos[:open_window]] = 1.0

        if seg_a[bi].sum() == 0.0 and T > 1:
            ia_fb = min(1, T - 1)
            seg_a[bi, ia_fb] = 1.0
            open_a[bi, ia_fb] = 1.0
        if seg_b[bi].sum() == 0.0 and T > 2:
            ib_fb = min(2, T - 1)
            seg_b[bi, ib_fb] = 1.0
            open_b[bi, ib_fb] = 1.0
        if sep_mask[bi].sum() == 0.0 and T > 0:
            is_fb = int(np.max(np.where(msk[bi] > 0.5)[0])) if np.any(msk[bi] > 0.5) else (T - 1)
            sep_mask[bi, is_fb] = 1.0
            cls_sep_mask[bi, 0] = 1.0
            cls_sep_mask[bi, is_fb] = 1.0

    return {
        "seg_a": seg_a,
        "seg_b": seg_b,
        "open_a": open_a,
        "open_b": open_b,
        "sep_mask": sep_mask,
        "cls_sep_mask": cls_sep_mask,
    }


def tokenize_cross_passage_pairs_lean(
    tok: Any,
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    max_length: int = 384,
    open_window: int = 32,
) -> Dict[str, np.ndarray]:
    """Tokenizes `[CLS] Passage_A [SEP] Passage_B [SEP]` into NumPy arrays + cross-alignment masks."""
    enc = tok(
        [str(x) for x in texts_a],
        [str(y) for y in texts_b],
        padding=True,
        truncation="longest_first",
        max_length=int(max_length),
        return_tensors="np",
    )
    input_ids = np.asarray(enc["input_ids"], dtype=np.int64)
    attention_mask = np.asarray(enc["attention_mask"], dtype=np.int64)
    token_type_ids = (
        np.asarray(enc["token_type_ids"], dtype=np.int64)
        if "token_type_ids" in enc
        else np.zeros_like(input_ids, dtype=np.int64)
    )
    seq_ids_batch: Optional[List[Optional[Sequence[Optional[int]]]]] = None
    if hasattr(enc, "sequence_ids"):
        try:
            seq_ids_batch = [enc.sequence_ids(i) for i in range(len(texts_a))]
        except Exception:
            seq_ids_batch = None

    sep_id = getattr(tok, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tok, "eos_token_id", None)
    m_dict = build_cross_passage_masks_np(
        input_ids,
        attention_mask,
        seq_ids_batch=seq_ids_batch,
        sep_token_id=sep_id,
        open_window=open_window,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        **m_dict,
    }


def reduce_cross_passage_attention_layer_np(
    attn_probs: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> np.ndarray:
    """
    Reduces one layer's `V`-free cross-passage attention matrix `A^{(l)} in [0, 1]^{B x H x T x T}`
    on `[CLS] Passage_A [SEP] Passage_B [SEP]` immediately inside the forward hook to `(B, H, 8)`
    alignment asymmetry scalars (`0` `V`-matrix dependence!).
    """
    A = np.asarray(attn_probs, dtype=np.float64)
    sa = masks["seg_a"]         # (B, T)
    sb = masks["seg_b"]         # (B, T)
    oa = masks["open_a"]        # (B, T)
    ob = masks["open_b"]        # (B, T)
    m_sep = masks["sep_mask"]   # (B, T)
    m_anc = masks["cls_sep_mask"]

    len_a = np.maximum(sa.sum(axis=1, keepdims=True), 1.0)    # (B, 1)
    len_b = np.maximum(sb.sum(axis=1, keepdims=True), 1.0)    # (B, 1)
    len_anc = np.maximum(m_anc.sum(axis=1, keepdims=True), 1.0)
    log_lb = np.log(np.maximum(len_b, 2.0))[:, None, :]       # (B, 1, 1)
    log_la = np.log(np.maximum(len_a, 2.0))[:, None, :]       # (B, 1, 1)

    sa_q = sa[:, None, :]  # (B, 1, T)
    sb_q = sb[:, None, :]  # (B, 1, T)

    # --- Direction A -> B (in-place scratch buffers to cap peak memory) ---
    # A >= 0 everywhere and seg_b has >= 1 active column, so masking non-B keys to 0.0 gives exact max_{j in B}!
    P_ab = A * sb[:, None, None, :]                           # (B, H, T, T)
    max_ab_row = np.max(P_ab, axis=-1)                        # (B, H, T)
    mass_ab_row = np.sum(P_ab, axis=-1)                       # (B, H, T)
    P_ab /= np.maximum(mass_ab_row[:, :, :, None], 1e-12)
    lp_ab = np.maximum(P_ab, 1e-12)
    np.log(lp_ab, out=lp_ab)
    lp_ab *= P_ab
    H_ab_row = -np.sum(lp_ab, axis=-1) / log_lb
    del P_ab, lp_ab

    cov_ab = np.sum(max_ab_row * sa_q, axis=-1) / len_a       # (B, H)
    cond_pk_ab = np.sum((max_ab_row / np.maximum(mass_ab_row, 1e-12)) * (mass_ab_row > 1e-10) * sa_q, axis=-1) / len_a
    mass_ab = np.sum(mass_ab_row * sa_q, axis=-1) / len_a
    ent_ab = np.sum(H_ab_row * sa_q, axis=-1) / len_a
    var_ab = np.sum(((max_ab_row - cov_ab[:, :, None]) ** 2) * sa_q, axis=-1) / len_a
    std_ab = np.sqrt(np.maximum(var_ab, 0.0))

    # --- Direction B -> A (in-place scratch buffers) ---
    P_ba = A * sa[:, None, None, :]
    max_ba_row = np.max(P_ba, axis=-1)
    mass_ba_row = np.sum(P_ba, axis=-1)
    P_ba /= np.maximum(mass_ba_row[:, :, :, None], 1e-12)
    lp_ba = np.maximum(P_ba, 1e-12)
    np.log(lp_ba, out=lp_ba)
    lp_ba *= P_ba
    H_ba_row = -np.sum(lp_ba, axis=-1) / log_la
    del P_ba, lp_ba

    cov_ba = np.sum(max_ba_row * sb_q, axis=-1) / len_b
    cond_pk_ba = np.sum((max_ba_row / np.maximum(mass_ba_row, 1e-12)) * (mass_ba_row > 1e-10) * sb_q, axis=-1) / len_b
    mass_ba = np.sum(mass_ba_row * sb_q, axis=-1) / len_b
    ent_ba = np.sum(H_ba_row * sb_q, axis=-1) / len_b
    var_ba = np.sum(((max_ba_row - cov_ba[:, :, None]) ** 2) * sb_q, axis=-1) / len_b
    std_ba = np.sqrt(np.maximum(var_ba, 0.0))

    # --- Opening-Anchor & [CLS]/[SEP] Boundary Cross-Routing via single 5-column contraction ---
    k5 = np.stack([ob, oa, sa, sb, m_sep], axis=-1)  # (B, T, 5)
    r5 = np.einsum("bhij,bjc->bhic", A, k5)          # (B, H, T, 5)
    open_ab = np.sum(r5[:, :, :, 0] * sa_q, axis=-1) / len_a
    open_ba = np.sum(r5[:, :, :, 1] * sb_q, axis=-1) / len_b
    anc_q = m_anc[:, None, :]
    anc_to_a = np.sum(r5[:, :, :, 2] * anc_q, axis=-1) / len_anc
    anc_to_b = np.sum(r5[:, :, :, 3] * anc_q, axis=-1) / len_anc
    a_to_sep = np.sum(r5[:, :, :, 4] * sa_q, axis=-1) / len_a
    b_to_sep = np.sum(r5[:, :, :, 4] * sb_q, axis=-1) / len_b

    out = np.stack(
        [
            cov_ab - cov_ba,
            cond_pk_ab - cond_pk_ba,
            mass_ab - mass_ba,
            ent_ab - ent_ba,
            std_ab - std_ba,
            open_ab - open_ba,
            anc_to_a - anc_to_b,
            a_to_sep - b_to_sep,
        ],
        axis=-1,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def reduce_cross_passage_attention_layer_torch(
    attn_probs: Any,
    masks_t: Dict[str, Any],
) -> np.ndarray:
    """
    GPU-vectorized in-hook reduction of cross-passage `A^{(l)} in [0, 1]^{B x H x T x T}` -> `(B, H, 8)`.
    """
    import torch

    A = attn_probs.float()
    sa_q = masks_t["sa_q"]        # (B, 1, T)
    sb_q = masks_t["sb_q"]        # (B, 1, T)
    anc_q = masks_t["anc_q"]      # (B, 1, T)
    len_a = masks_t["len_a"]      # (B, 1)
    len_b = masks_t["len_b"]      # (B, 1)
    len_anc = masks_t["len_anc"]  # (B, 1)

    # A -> B (in-place normalization & log to minimize GPU peak memory)
    P_ab = A * masks_t["sb_key_4d"]
    max_ab_row = P_ab.max(dim=-1).values
    mass_ab_row = P_ab.sum(dim=-1)
    P_ab.div_(torch.clamp(mass_ab_row.unsqueeze(-1), min=1e-12))
    lp_ab = P_ab.clamp(min=1e-12).log_()
    lp_ab.mul_(P_ab)
    H_ab_row = -lp_ab.sum(dim=-1) / masks_t["log_lb_3d"]
    del P_ab, lp_ab

    cov_ab = (max_ab_row * sa_q).sum(dim=-1) / len_a
    has_ab = (mass_ab_row > 1e-10).float()
    cond_pk_ab = ((max_ab_row / torch.clamp(mass_ab_row, min=1e-12)) * has_ab * sa_q).sum(dim=-1) / len_a
    mass_ab = (mass_ab_row * sa_q).sum(dim=-1) / len_a
    ent_ab = (H_ab_row * sa_q).sum(dim=-1) / len_a
    var_ab = (((max_ab_row - cov_ab.unsqueeze(-1)) ** 2) * sa_q).sum(dim=-1) / len_a
    std_ab = torch.clamp(var_ab, min=0.0).sqrt()

    # B -> A (in-place normalization & log)
    P_ba = A * masks_t["sa_key_4d"]
    max_ba_row = P_ba.max(dim=-1).values
    mass_ba_row = P_ba.sum(dim=-1)
    P_ba.div_(torch.clamp(mass_ba_row.unsqueeze(-1), min=1e-12))
    lp_ba = P_ba.clamp(min=1e-12).log_()
    lp_ba.mul_(P_ba)
    H_ba_row = -lp_ba.sum(dim=-1) / masks_t["log_la_3d"]
    del P_ba, lp_ba

    cov_ba = (max_ba_row * sb_q).sum(dim=-1) / len_b
    has_ba = (mass_ba_row > 1e-10).float()
    cond_pk_ba = ((max_ba_row / torch.clamp(mass_ba_row, min=1e-12)) * has_ba * sb_q).sum(dim=-1) / len_b
    mass_ba = (mass_ba_row * sb_q).sum(dim=-1) / len_b
    ent_ba = (H_ba_row * sb_q).sum(dim=-1) / len_b
    var_ba = (((max_ba_row - cov_ba.unsqueeze(-1)) ** 2) * sb_q).sum(dim=-1) / len_b
    std_ba = torch.clamp(var_ba, min=0.0).sqrt()

    # Opening & [CLS]/[SEP] boundary routing
    r5 = torch.matmul(A, masks_t["k5_4d"])  # (B, H, T, 5)
    open_ab = (r5[:, :, :, 0] * sa_q).sum(dim=-1) / len_a
    open_ba = (r5[:, :, :, 1] * sb_q).sum(dim=-1) / len_b
    anc_to_a = (r5[:, :, :, 2] * anc_q).sum(dim=-1) / len_anc
    anc_to_b = (r5[:, :, :, 3] * anc_q).sum(dim=-1) / len_anc
    a_to_sep = (r5[:, :, :, 4] * sa_q).sum(dim=-1) / len_a
    b_to_sep = (r5[:, :, :, 4] * sb_q).sum(dim=-1) / len_b

    out = torch.stack(
        [
            cov_ab - cov_ba,
            cond_pk_ab - cond_pk_ba,
            mass_ab - mass_ba,
            ent_ab - ent_ba,
            std_ab - std_ba,
            open_ab - open_ba,
            anc_to_a - anc_to_b,
            a_to_sep - b_to_sep,
        ],
        dim=-1,
    )
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).detach()


# =============================================================================
# 5. Layer-by-Layer Streaming Forward Hook Engine (`O(1 * B * H * T^2)` Peak!)
# =============================================================================

class _EarlyExitAfterDeepestHook(Exception):
    """Raised immediately after the deepest hooked target layer completes to skip trailing layers + lm_head."""


def get_block_attention_submodule(block: Any) -> Any:
    """Finds the self-attention submodule across Qwen/Llama/Gemma/RoBERTa/BERT/DeBERTa-v3/ModernBERT/NumPy blocks."""
    for attr in ("self_attn", "attention", "attn"):
        mod = getattr(block, attr, None)
        if mod is not None and hasattr(mod, "register_forward_hook"):
            return mod
    if hasattr(block, "register_forward_hook"):
        return block
    raise RuntimeError(f"Cannot locate hookable attention submodule on block {type(block).__name__}")


def get_backbone_transformer_blocks(model: Any) -> Sequence[Any]:
    """Resolves the ordered sequence of transformer layer blocks across HuggingFace & analytical models."""
    if hasattr(model, "layers") and isinstance(getattr(model, "layers"), (list, tuple)) or (
        hasattr(model, "layers") and hasattr(model.layers, "__len__") and hasattr(model.layers, "__getitem__")
    ):
        return model.layers
    for outer_attr in ("model", "roberta", "deberta", "bert", "modernbert", "encoder", "transformer"):
        sub = getattr(model, outer_attr, None)
        if sub is None:
            continue
        for layer_attr in ("layers", "layer", "h"):
            seq = getattr(sub, layer_attr, None)
            if seq is not None and hasattr(seq, "__len__"):
                return seq
        enc = getattr(sub, "encoder", None)
        if enc is not None:
            for layer_attr in ("layer", "layers"):
                seq = getattr(enc, layer_attr, None)
                if seq is not None and hasattr(seq, "__len__"):
                    return seq
    raise RuntimeError(f"Unsupported transformer block container on {type(model).__name__}")


class StreamingAttentionHookSession:
    """
    Registers layer-wise forward hooks on every transformer block's attention submodule so that:
      1. Whenever target layer `l` finishes computing `(attn_output, A^{(l)}, ...)`, `A^{(l)}` of shape
         `(B, H, T, T)` is immediately reduced inside the hook via `reduce_layer_fn(l, A^{(l)})` into a
         compact `(B, H, F)` NumPy buffer (`F = 8`).
      2. For EVERY layer `l = 0 .. L_layers - 1`, `out[1]` (`A^{(l)}`) is stripped and replaced with `None`
         before `self_attn` returns to the parent block! Consequently, `all_self_attentions` never holds
         more than **1** layer's `(B, H, T, T)` matrix at any instant (`peak_simultaneous_attn_layers == 1`),
         cutting attention memory from `O(L_layers * B * H * T^2)` to `O(1 * B * H * T^2)`!
    """

    def __init__(
        self,
        blocks: Sequence[Any],
        target_layers: Sequence[int],
        reduce_layer_fn: Callable[[int, Any], np.ndarray],
        early_exit_after_max_target: bool = False,
    ) -> None:
        self.blocks = blocks
        self.n_total_layers = len(blocks)
        self.target_layers = tuple(sorted({int(l) for l in target_layers}))
        self.target_set = set(self.target_layers)
        self.reduce_layer_fn = reduce_layer_fn
        self.early_exit_after_max_target = bool(early_exit_after_max_target) and bool(self.target_layers)
        self.max_target_layer = max(self.target_layers) if self.target_layers else -1

        self.reduced_by_layer: Dict[int, np.ndarray] = {}
        self.current_live_attn_layers: int = 0
        self.peak_simultaneous_attn_layers: int = 0
        self.max_single_layer_attn_bytes: int = 0
        self.layers_reduced_count: int = 0
        self._handles: List[Any] = []

    def __enter__(self) -> "StreamingAttentionHookSession":
        for lidx in range(self.n_total_layers):
            blk = self.blocks[lidx]
            attn_mod = get_block_attention_submodule(blk)
            self._handles.append(attn_mod.register_forward_hook(self._make_attn_hook(lidx)))

        if self.early_exit_after_max_target and 0 <= self.max_target_layer < (self.n_total_layers - 1):
            def _abort_after_deepest(_mod: Any, _inp: Any, _out: Any) -> None:
                raise _EarlyExitAfterDeepestHook()

            self._handles.append(self.blocks[self.max_target_layer].register_forward_hook(_abort_after_deepest))
        return self

    def _make_attn_hook(self, lidx: int) -> Callable[[Any, Any, Any], Any]:
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                return out

            attn_mat = out[1]
            self.current_live_attn_layers += 1
            if self.current_live_attn_layers > self.peak_simultaneous_attn_layers:
                self.peak_simultaneous_attn_layers = self.current_live_attn_layers

            try:
                if hasattr(attn_mat, "nbytes"):
                    n_bytes = int(attn_mat.nbytes)
                elif hasattr(attn_mat, "numel") and hasattr(attn_mat, "element_size"):
                    n_bytes = int(attn_mat.numel()) * int(attn_mat.element_size())
                else:
                    n_bytes = 0
                if n_bytes > self.max_single_layer_attn_bytes:
                    self.max_single_layer_attn_bytes = n_bytes

                if lidx in self.target_set:
                    self.reduced_by_layer[lidx] = self.reduce_layer_fn(lidx, attn_mat)
                    self.layers_reduced_count += 1
            finally:
                self.current_live_attn_layers -= 1

            # Immediately drop `out[1]` reference so `A^{(l)}` is freed before MLP / Layer l+1 executes!
            stripped = (out[0], None) + tuple(out[2:])
            del attn_mat
            return stripped

        return _hook

    def clear_batch(self) -> None:
        self.reduced_by_layer.clear()

    def stack_target_layers(self) -> np.ndarray:
        """Returns `(B, len(target_layers), H, F)` stacked strictly in `self.target_layers` order."""
        missing = [l for l in self.target_layers if l not in self.reduced_by_layer]
        if missing:
            raise RuntimeError(
                f"Streaming hooks did not receive attention weights for layers {missing}. "
                "Ensure `output_attentions=True` and `attn_implementation='eager'`!"
            )
        items = [self.reduced_by_layer[l] for l in self.target_layers]
        if items and hasattr(items[0], "detach") and hasattr(items[0], "cpu"):
            import torch

            return torch.stack(items, dim=1).detach().cpu().numpy().astype(np.float64)
        return np.stack(items, axis=1)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.reduced_by_layer.clear()


# =============================================================================
# 6. Analytical Multi-Layer `QK`- vs `OV`-Circuit NumPy Reference Transformer
# =============================================================================

def _softmax_last_inplace(x: np.ndarray) -> np.ndarray:
    x -= np.max(x, axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= np.maximum(np.sum(x, axis=-1, keepdims=True), 1e-15)
    return x


class _RemoveableHookHandle:
    def __init__(self, registry: List[Callable], fn: Callable) -> None:
        self._reg = registry
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._reg:
            self._reg.remove(self._fn)


class NumpyHookableMultiHeadAttention:
    """
    Exact multi-head scaled dot-product attention module implementing PyTorch's
    `register_forward_hook` contract so `StreamingAttentionHookSession` operates identically on CPU & GPU!

    Supports clean `QK`-circuit vs `OV`-circuit decomposition (`qk_dim <= d_model`):
      - `W_Q, W_K` read from the syntactic/positional `QK` subspace `X[..., :qk_dim]` (or full `d_model`
        when `qk_dim == d_model`), while `W_V, W_O` read/write across the semantic value subspace, allowing
        exact verification of both single-layer and multi-layer `V`-matrix semantic topic perturbations!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        is_causal: bool,
        rng: np.random.Generator,
        qk_subspace_dim: Optional[int] = None,
    ) -> None:
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads
        self.is_causal = bool(is_causal)
        self.qk_dim = int(qk_subspace_dim) if qk_subspace_dim is not None else int(d_model)
        sc_qk = 1.0 / math.sqrt(float(self.qk_dim))
        sc_ov = 1.0 / math.sqrt(float(d_model))

        self.W_Q = np.zeros((d_model, n_heads, self.d_head), dtype=np.float64)
        self.W_K = np.zeros((d_model, n_heads, self.d_head), dtype=np.float64)
        self.W_Q[: self.qk_dim] = rng.normal(0.0, sc_qk, size=(self.qk_dim, n_heads, self.d_head))
        self.W_K[: self.qk_dim] = rng.normal(0.0, sc_qk, size=(self.qk_dim, n_heads, self.d_head))

        self.W_V = rng.normal(0.0, sc_ov, size=(d_model, n_heads, self.d_head)).astype(np.float64)
        self.W_O = rng.normal(0.0, sc_ov, size=(n_heads, self.d_head, d_model)).astype(np.float64)
        # Relative positional bias per head `(n_heads,)` for local vs long-range & order-sensitive testing
        self.rel_pos_slope = rng.uniform(0.01, 0.18, size=(n_heads,)).astype(np.float64)
        self._forward_hooks: List[Callable] = []

    def register_forward_hook(self, fn: Callable) -> _RemoveableHookHandle:
        self._forward_hooks.append(fn)
        return _RemoveableHookHandle(self._forward_hooks, fn)

    def forward(
        self,
        X: np.ndarray,
        attention_mask: np.ndarray,
        output_attentions: bool = False,
        value_topic_perturbation: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        B, T, _ = X.shape
        Q = np.einsum("btd,dhk->bhtk", X, self.W_Q)
        K = np.einsum("btd,dhk->bhtk", X, self.W_K)
        V = np.einsum("btd,dhk->bhtk", X, self.W_V)
        if value_topic_perturbation is not None:
            V = V + value_topic_perturbation

        inv_sq = 1.0 / math.sqrt(float(self.d_head))
        scores = np.einsum("bhik,bhjk->bhij", Q, K) * inv_sq

        pos = np.arange(T, dtype=np.float64)
        signed_d = pos[:, None] - pos[None, :]
        dist_pen = np.abs(signed_d) * 0.15 + (signed_d < 0).astype(np.float64) * 0.04
        # In-place bias & mask addition so zero extra (B, H, T, T) copies are materialized!
        scores -= self.rel_pos_slope[None, :, None, None] * dist_pen[None, None, :, :]

        key_pad = (1.0 - (attention_mask > 0).astype(np.float64))[:, None, None, :] * (-1.0e9)
        scores += key_pad
        if self.is_causal:
            causal_m = np.triu(np.ones((T, T), dtype=np.float64), k=1)[None, None, :, :] * (-1.0e9)
            scores += causal_m

        A = _softmax_last_inplace(scores)
        del scores
        AV = np.einsum("bhij,bhjk->bhik", A, V)
        attn_out = np.einsum("bhik,hkd->bid", AV, self.W_O) * (attention_mask > 0).astype(np.float64)[:, :, None]

        out: Any = (attn_out, A if output_attentions else None)
        del A
        for h_fn in list(self._forward_hooks):
            mod_out = h_fn(self, (X, attention_mask), out)
            if mod_out is not None:
                out = mod_out
        return out


class NumpyHookableTransformerBlock:
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        is_causal: bool,
        rng: np.random.Generator,
        qk_subspace_dim: Optional[int] = None,
    ) -> None:
        self.d_model = int(d_model)
        self.qk_dim = int(qk_subspace_dim) if qk_subspace_dim is not None else int(d_model)
        self.self_attn = NumpyHookableMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            is_causal=is_causal,
            rng=rng,
            qk_subspace_dim=qk_subspace_dim,
        )
        sc = 0.35 / math.sqrt(float(d_model))
        self.W_mlp1 = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        self.W_mlp2 = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        if self.qk_dim < d_model:
            # Keep semantic value subspace [qk_dim:] decoupled from QK routing subspace [:qk_dim] when requested
            self.W_mlp1[self.qk_dim :, : self.qk_dim] = 0.0
            self.W_mlp2[: self.qk_dim, : self.qk_dim] *= 1.0
            self.W_mlp2[self.qk_dim :, : self.qk_dim] = 0.0
        self._forward_hooks: List[Callable] = []

    def register_forward_hook(self, fn: Callable) -> _RemoveableHookHandle:
        self._forward_hooks.append(fn)
        return _RemoveableHookHandle(self._forward_hooks, fn)

    def forward(
        self,
        X: np.ndarray,
        attention_mask: np.ndarray,
        output_attentions: bool = False,
        value_topic_perturbation: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        attn_out, attn_probs = self.self_attn.forward(
            X,
            attention_mask,
            output_attentions=output_attentions,
            value_topic_perturbation=value_topic_perturbation,
        )
        H_mid = X + attn_out
        mlp_out = np.tanh(H_mid @ self.W_mlp1) @ self.W_mlp2
        H_out = (H_mid + mlp_out) * (attention_mask > 0).astype(np.float64)[:, :, None]
        out: Any = (H_out, attn_probs, attn_out)
        for h_fn in list(self._forward_hooks):
            mod_out = h_fn(self, (X, attention_mask), out)
            if mod_out is not None:
                out = mod_out
        return out


class NumpyMultiLayerAttentionTransformer:
    """
    Lightweight `float64` multi-layer transformer supporting BOTH causal single-passage routing (Operator A)
    and bidirectional `[CLS] A [SEP] B [SEP]` cross-passage routing (Operator B), with exact PyTorch-style
    streaming hook support (`StreamingAttentionHookSession`).
    """

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 24,
        n_layers: int = 8,
        n_heads: int = 4,
        max_pos: int = 256,
        is_causal: bool = True,
        qk_subspace_dim: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads
        self.max_pos = int(max_pos)
        self.is_causal = bool(is_causal)
        self.qk_dim = int(qk_subspace_dim) if qk_subspace_dim is not None else int(d_model)

        sc = 1.0 / math.sqrt(float(d_model))
        self.E_tok = rng.normal(0.0, sc, size=(vocab_size, d_model)).astype(np.float64)
        self.E_pos = rng.normal(0.0, sc * 0.5, size=(max_pos, d_model)).astype(np.float64)
        self.E_seg = rng.normal(0.0, sc * 0.5, size=(3, d_model)).astype(np.float64)
        self.layers = [
            NumpyHookableTransformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                is_causal=is_causal,
                rng=rng,
                qk_subspace_dim=qk_subspace_dim,
            )
            for _ in range(n_layers)
        ]

    def forward(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: Optional[np.ndarray] = None,
        output_attentions: bool = False,
        per_layer_value_perturbations: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        ids = np.clip(np.asarray(input_ids, dtype=np.int64), 0, self.vocab_size - 1)
        msk = (np.asarray(attention_mask) > 0).astype(np.float64)
        B, T = ids.shape
        pos_idx = np.minimum(np.arange(T, dtype=np.int64), self.max_pos - 1)
        X = self.E_tok[ids] + self.E_pos[pos_idx][None, :, :]
        if token_type_ids is not None:
            seg = np.clip(np.asarray(token_type_ids, dtype=np.int64), 0, 2)
            X = X + self.E_seg[seg]
        X = X * msk[:, :, None]

        all_attentions: List[Optional[np.ndarray]] = []
        last_attn_out = np.zeros_like(X)
        try:
            for lidx, blk in enumerate(self.layers):
                vp = per_layer_value_perturbations.get(lidx) if per_layer_value_perturbations else None
                X, attn_p, last_attn_out = blk.forward(
                    X,
                    msk,
                    output_attentions=output_attentions,
                    value_topic_perturbation=vp,
                )
                if output_attentions:
                    all_attentions.append(attn_p)
        except _EarlyExitAfterDeepestHook:
            pass

        return {
            "last_hidden_state": X,
            "last_attn_output": last_attn_out,
            "attentions": tuple(all_attentions) if output_attentions else None,
        }

    def extract_single_passage_topology_streaming(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_pieces_batch: Sequence[Sequence[str]],
        target_layers: Optional[Sequence[int]] = None,
        trim_sink: int = 2,
        per_layer_value_perturbations: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Extracts Operator (A) single-passage multi-layer per-head `V`-free routing topology `(B, L_sel, H, 8)`
        via `StreamingAttentionHookSession` (`O(1 * B * H * T^2)` peak memory!).
        """
        if target_layers is None:
            bands = resolve_three_attention_bands(self.n_layers)
            t_layers: Tuple[int, ...] = bands["early_syntactic"] + bands["mid_induction"] + bands["deep_discourse"]
        else:
            t_layers = tuple(sorted({int(l) for l in target_layers}))

        masks = build_single_passage_routing_masks_np(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_pieces_batch=token_pieces_batch,
            is_causal=self.is_causal,
            trim_sink=trim_sink,
        )
        with StreamingAttentionHookSession(
            blocks=self.layers,
            target_layers=t_layers,
            reduce_layer_fn=lambda _l, A_l: reduce_single_passage_attention_layer_np(A_l, masks),
            early_exit_after_max_target=(per_layer_value_perturbations is None),
        ) as sess:
            self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                per_layer_value_perturbations=per_layer_value_perturbations,
            )
            stacked = sess.stack_target_layers()
            stats = {
                "peak_simultaneous_attn_layers": sess.peak_simultaneous_attn_layers,
                "max_single_layer_attn_bytes": sess.max_single_layer_attn_bytes,
                "layers_reduced_count": sess.layers_reduced_count,
            }
        return stacked, stats

    def extract_cross_passage_asymmetry_streaming(
        self,
        tok: Any,
        texts_i: Sequence[str],
        texts_j: Sequence[str],
        max_length: int = 192,
        per_layer_value_perturbations: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Extracts Operator (B) explicitly skew-symmetrized cross-passage alignment asymmetry
        `Psi(x_i, x_j) = 0.5 * (F(x_i, x_j) - F(x_j, x_i))` of shape `(B, L_all, H, 8)` across ALL layers
        via `StreamingAttentionHookSession` (`O(1 * B * H * T^2)` peak memory!).
        """
        all_layers = tuple(range(self.n_layers))
        b_ij = tokenize_cross_passage_pairs_lean(tok, texts_i, texts_j, max_length=max_length)
        b_ji = tokenize_cross_passage_pairs_lean(tok, texts_j, texts_i, max_length=max_length)

        def _run_dir(batch: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, int]]:
            with StreamingAttentionHookSession(
                blocks=self.layers,
                target_layers=all_layers,
                reduce_layer_fn=lambda _l, A_l: reduce_cross_passage_attention_layer_np(A_l, batch),
                early_exit_after_max_target=False,
            ) as sess:
                self.forward(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch["token_type_ids"],
                    output_attentions=True,
                    per_layer_value_perturbations=per_layer_value_perturbations,
                )
                st = sess.stack_target_layers()
                info = {
                    "peak_simultaneous_attn_layers": sess.peak_simultaneous_attn_layers,
                    "max_single_layer_attn_bytes": sess.max_single_layer_attn_bytes,
                    "layers_reduced_count": sess.layers_reduced_count,
                }
            return st, info

        f_ij, info_ij = _run_dir(b_ij)
        f_ji, info_ji = _run_dir(b_ji)
        psi = 0.5 * (f_ij - f_ji)
        merged_stats = {
            "peak_simultaneous_attn_layers": max(
                info_ij["peak_simultaneous_attn_layers"], info_ji["peak_simultaneous_attn_layers"]
            ),
            "max_single_layer_attn_bytes": max(
                info_ij["max_single_layer_attn_bytes"], info_ji["max_single_layer_attn_bytes"]
            ),
            "layers_reduced_count": info_ij["layers_reduced_count"] + info_ji["layers_reduced_count"],
        }
        return psi, merged_stats


# =============================================================================
# 7. Training-Only Length LEACE + Within-Prompt Mirror PLDA / Conditional Gaussian
#    (Operator A) & Bias-Free Skew-Symmetric Pair Readout (Operator B)
# =============================================================================

def _oas_shrink_cov(cov: np.ndarray, n_samples: int, eps: float = 1e-5) -> np.ndarray:
    """Closed-form Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010)."""
    p = cov.shape[0]
    n = max(int(n_samples), 1)
    tr_s = float(np.trace(cov))
    tr_s2 = float(np.sum(cov * cov))
    den = (n + 1.0 - 2.0 / max(p, 1)) * (tr_s2 - (tr_s * tr_s) / max(p, 1))
    if den <= 1e-12:
        alpha = 1.0
    else:
        num = (1.0 - 2.0 / max(p, 1)) * tr_s2 + tr_s * tr_s
        alpha = float(np.clip(num / den, 0.0, 1.0))
    mu = tr_s / max(p, 1)
    out = (1.0 - alpha) * cov
    out[np.diag_indices(p)] += alpha * mu + eps
    return out


class LeanLengthLEACE:
    """
    Exact closed-form within-class Oblique LEACE (Belrose et al., NeurIPS 2023) erasing residual
    token-length confounders `Z_len = [log(1 + T), (log(1 + T))^2]` strictly on training data so
    long-range (`> 32` tok) distance routing fractions carry zero spurious length bias!
    """

    def __init__(self, reg_xx: float = 1e-2, rcond: float = 1e-6) -> None:
        self.reg_xx = float(reg_xx)
        self.rcond = float(rcond)
        self.mu_x_: Optional[np.ndarray] = None
        self.U_: Optional[np.ndarray] = None
        self.V_: Optional[np.ndarray] = None

    @staticmethod
    def _len_basis(tok_len: np.ndarray) -> np.ndarray:
        lt = np.log1p(np.maximum(np.asarray(tok_len, dtype=np.float64), 1.0)) - 4.8
        return np.column_stack([lt, lt * lt])

    def fit(self, X: np.ndarray, tok_len: np.ndarray, y: Optional[np.ndarray] = None) -> "LeanLengthLEACE":
        X64 = np.asarray(X, dtype=np.float64)
        Z64 = self._len_basis(tok_len)
        n, d = X64.shape
        self.mu_x_ = X64.mean(axis=0)

        if y is not None:
            ya = np.asarray(y, dtype=np.int64)
            Xc = X64.copy()
            Zc = Z64.copy()
            for c in np.unique(ya):
                m = ya == c
                if np.any(m):
                    Xc[m] -= Xc[m].mean(axis=0, keepdims=True)
                    Zc[m] -= Zc[m].mean(axis=0, keepdims=True)
        else:
            Xc = X64 - self.mu_x_
            Zc = Z64 - Z64.mean(axis=0, keepdims=True)

        S_xz = (Xc.T @ Zc) / float(max(n, 1))  # (d, 2)
        if float(np.linalg.norm(S_xz)) < 1e-11:
            self.U_ = np.zeros((d, 2), dtype=np.float64)
            self.V_ = np.zeros((d, 2), dtype=np.float64)
            return self

        S_xx = (Xc.T @ Xc) / float(max(n, 1))
        tr_avg = max(float(np.trace(S_xx) / float(max(d, 1))), 1e-6)
        S_xx[np.diag_indices(d)] += self.reg_xx * tr_avg
        M = solve(S_xx, S_xz, assume_a="pos")
        gram_pinv = np.linalg.pinv(S_xz.T @ M, rcond=self.rcond)
        self.U_ = M @ gram_pinv
        self.V_ = S_xz
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mu_x_ is not None and self.U_ is not None and self.V_ is not None
        X64 = np.asarray(X, dtype=np.float64)
        Xc = X64 - self.mu_x_
        return X64 - (Xc @ self.U_) @ self.V_.T


def score_conditional_gaussian_pair_lean(
    z_i: np.ndarray,
    z_j: np.ndarray,
    group_sum_z: np.ndarray,
    group_size: int,
    w_cg: np.ndarray,
    Lv_cg: np.ndarray,
    Rv_cg: np.ndarray,
    ma_cg: np.ndarray,
) -> float:
    """
    Exact Stage I/J Conditional Gaussian Quadratic Sibling Scorer (matches
    `stage_i_hodge_permutation_router.score_conditional_gaussian_pair` to `< 1e-15`):
      `T(d, a) = d @ w_cg + (d @ Lv_cg) @ (Rv_cg.T @ (a - ma_cg))`
    Strictly skew-symmetric under `i <-> j` (`d_{ji} = -d_{ij}`, `a_{ji} = +a_{ij}`).
    """
    d = np.asarray(z_i, dtype=np.float64) - np.asarray(z_j, dtype=np.float64)
    if int(group_size) >= 3:
        a = 0.5 * (z_i + z_j) - (group_sum_z - z_i - z_j) / float(int(group_size) - 2)
    else:
        a = np.zeros_like(d)
    lin = float(np.dot(d, w_cg))
    bilin = float(np.dot(d @ Lv_cg, Rv_cg.T @ (a - ma_cg)))
    return lin + bilin


class SinglePassageTopologyMirrorCondGaussianScorer:
    """
    Operator (A) Within-Prompt Two-Factor Mirror-PLDA + Conditional Gaussian Pair Scorer:
      1. Flattens `(N, L_sel, H, 8)` `V`-free topology descriptors -> `(N, D_topo)`, applies training-only
         standardization + `LeanLengthLEACE` length-confounder erasure (`0` `va25`/`te20` stats!).
      2. Fits Two-Factor Mirror-Paired GLS (`h_{p, m} = mu + s_m + z_p + eps_{p, m}`), separating prompt
         routing shadow `Sigma_P` from within-prompt residual covariance `Sigma_E`, and extracts an
         orthonormal prompt-whitened Mirror-PLDA subspace `W_sub in R^{D_topo x r}` spanning the 18 voice
         centroids + 28 intra-clade Dual-Gram paired-difference Fisher directions.
      3. Fits all 28 canonical intra-clade Conditional Gaussian Quadratic Pair Specialists
         `(W_cg, Lv_cg, Rv_cg, ma_cg)` on matched training prompt pairs `(z_{p, a}, z_{p, b})`.
      4. Scores all unordered edges `(u < v)` inside blind `LatentPromptClusterer` groups with exact
         skew-symmetry (`s(v, u) == -s(u, v)`), `0.0` diagonal, and `0` singleton perturbations!
    """

    def __init__(
        self,
        subspace_rank: int = 40,
        bilin_rank: int = 8,
        lambda_prompt: float = 1.5,
        pair_fisher_alpha: float = 0.30,
        n_gls_iters: int = 4,
    ) -> None:
        self.subspace_rank = int(subspace_rank)
        self.bilin_rank = int(bilin_rank)
        self.lambda_prompt = float(lambda_prompt)
        self.pair_fisher_alpha = float(pair_fisher_alpha)
        self.n_gls_iters = int(n_gls_iters)

        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.leace_: Optional[LeanLengthLEACE] = None
        self.W_sub_: Optional[np.ndarray] = None
        self.s_sub_: Optional[np.ndarray] = None
        self.W_cg_: Optional[np.ndarray] = None
        self.Lv_cg_: Optional[np.ndarray] = None
        self.Rv_cg_: Optional[np.ndarray] = None
        self.ma_cg_: Optional[np.ndarray] = None
        self.pair_rms_28_: np.ndarray = np.ones(len(INTRA_28_PAIRS), dtype=np.float64)

    @staticmethod
    def _flatten_topo(X_topo: np.ndarray) -> np.ndarray:
        arr = np.asarray(X_topo, dtype=np.float64)
        return arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr

    def _preprocess(self, X_topo: np.ndarray, tok_len: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None and self.leace_ is not None
        Xf = self._flatten_topo(X_topo)
        Xs = np.clip((Xf - self.mu_) / self.sd_, -8.0, 8.0)
        return self.leace_.transform(Xs)

    def transform_subspace(self, X_topo: np.ndarray, tok_len: np.ndarray) -> np.ndarray:
        assert self.W_sub_ is not None
        return self._preprocess(X_topo, tok_len) @ self.W_sub_

    def fit(
        self,
        X_topo_train: np.ndarray,
        tok_len_train: np.ndarray,
        y_train: Sequence[int],
        prompts_train: Sequence[Any],
        n_classes: int = 18,
    ) -> "SinglePassageTopologyMirrorCondGaussianScorer":
        Xf = self._flatten_topo(X_topo_train)
        y_arr = np.asarray(y_train, dtype=np.int64)
        p_arr = np.asarray([str(p) for p in prompts_train], dtype=object)
        N, D = Xf.shape

        self.mu_ = Xf.mean(axis=0, keepdims=True)
        self.sd_ = np.maximum(Xf.std(axis=0, keepdims=True), 1e-5)
        Xs = np.clip((Xf - self.mu_) / self.sd_, -8.0, 8.0)
        self.leace_ = LeanLengthLEACE().fit(Xs, tok_len_train, y=y_arr)
        Xc = self.leace_.transform(Xs)
        Xc -= Xc.mean(axis=0, keepdims=True)

        # Group training rows by prompt for Two-Factor Mirror GLS & matched sibling pairs
        by_p: Dict[str, List[int]] = defaultdict(list)
        by_p_cls: Dict[str, Dict[int, int]] = defaultdict(dict)
        for i in range(N):
            pid = str(p_arr[i])
            by_p[pid].append(i)
            by_p_cls[pid][int(y_arr[i])] = i

        mirror_groups = [idxs for idxs in by_p.values() if len(idxs) >= 2]

        # Alternating Two-Way Mirror GLS: X_{p, m} = s_m + z_p + eps_{p, m}
        s_hat = np.zeros((n_classes, D), dtype=np.float64)
        z_p_map: Dict[int, np.ndarray] = {}
        for _ in range(self.n_gls_iters):
            for gid, idxs in enumerate(mirror_groups):
                ii = np.asarray(idxs, dtype=np.int64)
                z_p_map[gid] = np.mean(Xc[ii] - s_hat[y_arr[ii]], axis=0)
            z_row = np.zeros_like(Xc)
            for gid, idxs in enumerate(mirror_groups):
                z_row[np.asarray(idxs, dtype=np.int64)] = z_p_map[gid]
            for c in range(n_classes):
                mc = y_arr == c
                if np.any(mc):
                    s_hat[c] = np.mean(Xc[mc] - z_row[mc], axis=0)
            s_hat -= s_hat.mean(axis=0, keepdims=True)

        # Estimate between-prompt scatter Sigma_P and within-prompt residual scatter Sigma_E
        if D <= 1024:
            emp_P = np.zeros((D, D), dtype=np.float64)
            emp_E = np.zeros((D, D), dtype=np.float64)
            n_e = 0
            for gid, idxs in enumerate(mirror_groups):
                ii = np.asarray(idxs, dtype=np.int64)
                zp = z_p_map[gid]
                emp_P += float(len(ii)) * np.outer(zp, zp)
                res = Xc[ii] - s_hat[y_arr[ii]] - zp[None, :]
                emp_E += res.T @ res
                n_e += max(len(ii) - 1, 1)
            emp_P /= float(max(N, 1))
            emp_E /= float(max(n_e, 1))
            S_tot = _oas_shrink_cov(emp_E + self.lambda_prompt * emp_P, n_samples=max(n_e, 1), eps=1e-4)
            evals, evecs = eigh(S_tot)
            inv_sqrt = evecs @ ((1.0 / np.sqrt(np.maximum(evals, 1e-6)))[:, None] * evecs.T)
        else:
            # Memory-lean diagonal + Dual-Gram whitening when D > 1024
            var_tot = np.maximum(np.var(Xc, axis=0), 1e-5)
            inv_sqrt = np.diag(1.0 / np.sqrt(var_tot))

        # Build prompt-whitened basis combining 18 voice centroids + 28 Dual-Gram sibling Fisher directions
        cand_dirs: List[np.ndarray] = [inv_sqrt @ s_hat.T]
        for ca, cb in INTRA_28_PAIRS:
            ia_l = [cm[ca] for cm in by_p_cls.values() if ca in cm and cb in cm]
            ib_l = [cm[cb] for cm in by_p_cls.values() if ca in cm and cb in cm]
            if len(ia_l) >= 2:
                Df = (Xc[ia_l] - Xc[ib_l]) @ inv_sqrt
                P_ab = len(Df)
                d_bar = Df.mean(axis=0)
                C_m = Df - d_bar[None, :]
                K_g = C_m @ C_m.T
                reg = max(self.pair_fisher_alpha, 1e-4) * float(P_ab)
                sol = solve(K_g + reg * np.eye(P_ab, dtype=np.float64), C_m @ d_bar, assume_a="pos")
                w_ab = (d_bar - C_m.T @ sol) / max(self.pair_fisher_alpha, 1e-4)
                nrm = float(np.linalg.norm(w_ab))
                if nrm > 1e-9:
                    cand_dirs.append((w_ab / nrm)[:, None])

        B_all = np.hstack(cand_dirs)
        U_b, sv_b, _ = svd(B_all, full_matrices=False)
        r_eff = max(1, min(self.subspace_rank, D, int(np.sum(sv_b > 1e-8))))
        self.W_sub_ = inv_sqrt @ U_b[:, :r_eff]  # (D, r_eff)
        self.s_sub_ = s_hat @ self.W_sub_        # (C, r_eff)

        # Fit all 28 intra-clade Conditional Gaussian Quadratic Pair Specialists in the r_eff subspace
        Z_tr = Xc @ self.W_sub_  # (N, r_eff)
        gsum_map: Dict[str, Tuple[np.ndarray, int]] = {}
        for pid, idxs in by_p.items():
            ii = np.asarray(idxs, dtype=np.int64)
            gsum_map[pid] = (Z_tr[ii].sum(axis=0), len(ii))

        b_rk = min(self.bilin_rank, r_eff)
        self.W_cg_ = np.zeros((len(INTRA_28_PAIRS), r_eff), dtype=np.float64)
        self.Lv_cg_ = np.zeros((len(INTRA_28_PAIRS), r_eff, b_rk), dtype=np.float64)
        self.Rv_cg_ = np.zeros((len(INTRA_28_PAIRS), r_eff, b_rk), dtype=np.float64)
        self.ma_cg_ = np.zeros((len(INTRA_28_PAIRS), r_eff), dtype=np.float64)

        for k28, (ca, cb) in enumerate(INTRA_28_PAIRS):
            pids_ab = [pid for pid, cm in by_p_cls.items() if ca in cm and cb in cm]
            if len(pids_ab) < 2:
                w_fb = self.s_sub_[ca] - self.s_sub_[cb]
                self.W_cg_[k28] = w_fb / max(float(np.linalg.norm(w_fb)), 1e-6)
                continue

            za = np.vstack([Z_tr[by_p_cls[pid][ca]] for pid in pids_ab])
            zb = np.vstack([Z_tr[by_p_cls[pid][cb]] for pid in pids_ab])
            Dx = za - zb
            md = Dx.mean(axis=0)

            has_ctx = [gsum_map[pid][1] >= 3 for pid in pids_ab]
            if len(pids_ab) >= 8 and all(has_ctx):
                Ax = np.vstack([
                    0.5 * (Z_tr[by_p_cls[pid][ca]] + Z_tr[by_p_cls[pid][cb]])
                    - (
                        gsum_map[pid][0]
                        - Z_tr[by_p_cls[pid][ca]]
                        - Z_tr[by_p_cls[pid][cb]]
                    )
                    / float(max(gsum_map[pid][1] - 2, 1))
                    for pid in pids_ab
                ])
                ma = Ax.mean(axis=0)
                Xx = np.hstack([Dx - md[None, :], Ax - ma[None, :]])
                Sx = (Xx.T @ Xx) / float(max(len(Dx) - 1, 1))
                sc_x = max(float(np.trace(Sx)) / float(2 * r_eff), 1e-5)
                Sx = 0.50 * Sx + (0.50 * sc_x + 1e-5) * np.eye(2 * r_eff)
                Bx = cho_solve(cho_factor(Sx[r_eff:, r_eff:], lower=True), Sx[:r_eff, r_eff:].T).T
                schur = Sx[:r_eff, :r_eff] - Bx @ Sx[:r_eff, r_eff:].T
                Cx = 0.5 * (schur + schur.T) + 0.08 * sc_x * np.eye(r_eff)
                cfx = cho_factor(Cx, lower=True)
                wx = 2.0 * cho_solve(cfx, md)
                Vx = 2.0 * cho_solve(cfx, Bx)
                Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
                sqx = np.sqrt(np.maximum(sv_x[:b_rk], 0.0))
                lx = Ux[:, :b_rk] * sqx[None, :]
                rx = Vtx[:b_rk, :].T * sqx[None, :]
                sc_p = (Dx @ wx) + np.sum((Dx @ lx) * ((Ax - ma[None, :]) @ rx), axis=1)
                sd_p = max(float(np.std(sc_p)), 1e-5)
                self.W_cg_[k28] = wx / sd_p
                self.Lv_cg_[k28] = lx / math.sqrt(sd_p)
                self.Rv_cg_[k28] = rx / math.sqrt(sd_p)
                self.ma_cg_[k28] = ma
            else:
                Cd = ((Dx - md[None, :]).T @ (Dx - md[None, :])) / float(max(len(Dx) - 1, 1))
                sc_d = max(float(np.trace(Cd)) / float(r_eff), 1e-5)
                Cd = 0.55 * Cd + (0.45 * sc_d + 1e-5) * np.eye(r_eff)
                wx = solve(Cd, md, assume_a="pos")
                sd_p = max(float(np.std(Dx @ wx)), 1e-5)
                self.W_cg_[k28] = wx / sd_p

        return self

    def predict_unary_log_odds(self, X_topo: np.ndarray, tok_len: np.ndarray) -> np.ndarray:
        """18-class zero-mean Mirror-PLDA unary log-odds `(N, 18)`."""
        assert self.s_sub_ is not None
        Z = self.transform_subspace(X_topo, tok_len)
        quad = 0.5 * np.sum(self.s_sub_ * self.s_sub_, axis=1)[None, :]
        S = Z @ self.s_sub_.T - quad
        return S - S.mean(axis=1, keepdims=True)

    def score_pair_in_group(
        self,
        Z_split: np.ndarray,
        row_i: int,
        row_j: int,
        group_rows: Sequence[int],
        k28: Optional[int] = None,
    ) -> np.ndarray:
        """
        Scores `(row_i, row_j)` inside `group_rows` across all 28 (or single `k28`) canonical pairs.
        Guarantees exact `score(j, i) == -score(i, j)` (`< 1e-15`) and `score(i, i) == 0.0`!
        """
        assert self.W_cg_ is not None and self.Lv_cg_ is not None and self.Rv_cg_ is not None and self.ma_cg_ is not None
        if int(row_i) == int(row_j):
            return np.zeros(1 if k28 is not None else len(INTRA_28_PAIRS), dtype=np.float64)
        g_arr = np.asarray(group_rows, dtype=np.int64)
        g_sum = Z_split[g_arr].sum(axis=0)
        m_g = len(g_arr)
        zi, zj = Z_split[int(row_i)], Z_split[int(row_j)]

        if k28 is not None:
            val = score_conditional_gaussian_pair_lean(
                zi, zj, g_sum, m_g, self.W_cg_[k28], self.Lv_cg_[k28], self.Rv_cg_[k28], self.ma_cg_[k28]
            )
            return np.array([val], dtype=np.float64)

        d = zi - zj
        if m_g >= 3:
            a = 0.5 * (zi + zj) - (g_sum - zi - zj) / float(m_g - 2)
        else:
            a = np.zeros_like(d)
        lin = self.W_cg_ @ d  # (28,)
        dL = np.einsum("r,krc->kc", d, self.Lv_cg_)
        aR = np.einsum("kr,krc->kc", a[None, :] - self.ma_cg_, self.Rv_cg_)
        return lin + np.sum(dL * aR, axis=1)


class CrossPassageAlignmentPairScorer:
    """
    Operator (B) Bias-Free Skew-Symmetric Cross-Passage Alignment Asymmetry 28-Pair Readout:
      Given skew-symmetrized multi-layer per-head features `Psi(x_i, x_j) = 0.5 * (F(x_i, x_j) - F(x_j, x_i))`
      of shape `(M_pairs, L_all, H, 8)` (`D_cross = L_all * H * 8`), fits strictly bias-free (`intercept == 0`)
      L2-regularized Swap Logistic / Dual-Gram Paired-Fisher hyperplanes `W_cross in R^{D_cross x 28}`
      on matched Open Pool pairs (`0` `train.csv` rows in fit!).

      Because `Psi(x_j, x_i) == -Psi(x_i, x_j)` and `Psi(x_i, x_i) == 0.0`, zero-intercept linear scoring
      `s_{ab}(x_i, x_j) = (Psi(x_i, x_j) / sd_feat) @ w_{ab}` preserves exact `< 1e-15` skew-symmetry
      and exact `0.0` diagonal!
    """

    def __init__(self, l2_reg: float = 1.5) -> None:
        self.l2_reg = float(l2_reg)
        self.feat_sd_: Optional[np.ndarray] = None
        self.W_28_: Optional[np.ndarray] = None

    @staticmethod
    def _flatten_psi(Psi: np.ndarray) -> np.ndarray:
        arr = np.asarray(Psi, dtype=np.float64)
        return arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr

    def fit(
        self,
        Psi_oriented_ab: np.ndarray,
        pair_k28: Sequence[int],
    ) -> "CrossPassageAlignmentPairScorer":
        """
        `Psi_oriented_ab[m]` is `Psi(x_{p, a}, x_{p, b})` for canonical pair `k28 = pair_k28[m]` (`a < b`),
        so the positive target sign for every row is `+1.0` (and by skew-symmetry `-Psi[m]` has sign `-1.0`,
        automatically enforcing zero intercept!).
        """
        X = self._flatten_psi(Psi_oriented_ab)
        k_arr = np.asarray(pair_k28, dtype=np.int64)
        M, D = X.shape
        # Symmetric RMS scale (mean is identically 0 under `(A,B)` + `(B,A)` mirror symmetry!)
        self.feat_sd_ = np.maximum(np.sqrt(np.mean(X * X, axis=0, keepdims=True)), 1e-5)
        Xn = np.clip(X / self.feat_sd_, -8.0, 8.0)

        # Shared global distillation/smoothness direction across all pairs as warm hierarchical prior
        w_glob = Xn.mean(axis=0)
        gn = float(np.linalg.norm(w_glob))
        if gn > 1e-8:
            w_glob = w_glob / gn

        self.W_28_ = np.zeros((D, len(INTRA_28_PAIRS)), dtype=np.float64)
        for k28 in range(len(INTRA_28_PAIRS)):
            mk = k_arr == k28
            Xk = Xn[mk]
            nk = len(Xk)
            if nk == 0:
                self.W_28_[:, k28] = w_glob
                continue
            if nk < 4:
                wk = Xk.mean(axis=0) + 0.25 * w_glob
                self.W_28_[:, k28] = wk / max(float(np.linalg.norm(wk)), 1e-6)
                continue

            # Dual-Gram / L-BFGS-B zero-intercept swap logistic solve in R^nk (fast even when D = 2,112 >> nk!)
            K_mat = Xk @ Xk.T  # (nk, nk)
            reg = max(self.l2_reg, 1e-3)

            def _dual_obj(alpha_u: np.ndarray) -> Tuple[float, np.ndarray]:
                Ka = K_mat @ alpha_u
                # w = Xk^T alpha_u => margin_i = (Xk w)_i = Ka_i, L(w) = mean(softplus(-Ka)) + 0.5 * reg * alpha^T K alpha
                loss = float(np.mean(np.logaddexp(0.0, -Ka))) + 0.5 * reg * float(np.dot(alpha_u, Ka))
                prob_err = -expit(-Ka) / float(nk)
                grad = K_mat @ (prob_err + reg * alpha_u)
                return loss, grad

            res = minimize(
                _dual_obj,
                np.full(nk, 1.0 / float(nk * max(reg, 1.0)), dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 80, "ftol": 1e-10},
            )
            wk = Xk.T @ res.x
            sc_k = max(float(np.sqrt(np.mean((Xk @ wk) ** 2))), 1e-5)
            self.W_28_[:, k28] = wk / sc_k

        return self

    def score_psi(self, Psi_ij: np.ndarray) -> np.ndarray:
        """Scores `(M, L_all, H, 8)` or `(M, D_cross)` skew-symmetric cross-alignment tensors -> `(M, 28)`."""
        assert self.feat_sd_ is not None and self.W_28_ is not None
        X = self._flatten_psi(Psi_ij)
        # Note: Linear without clipping so exact `-Psi_ij` produces exact `-score_psi(Psi_ij)` (< 1e-15)!
        Xn = X / self.feat_sd_
        return Xn @ self.W_28_


# =============================================================================
# 8. Hodge-Ready 28-Pair `.npz` Edge Pack Builder & `AttentionTopologyHodgeEdgeLookup`
# =============================================================================

def build_attention_topology_blind_group_pack(
    groups: Sequence[Sequence[int]],
    n_rows: int,
    single_edge_scorer_fn: Optional[Callable[[int, int, Sequence[int]], np.ndarray]],
    cross_pair_Batch_scorer_fn: Optional[Callable[[List[int], List[int]], np.ndarray]],
    rms_single_28: np.ndarray,
    rms_cross_28: np.ndarray,
    blend_weight_cross_28: Optional[np.ndarray] = None,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Evaluates Operator (A) single-passage Conditional Gaussian edges and Operator (B) cross-passage
    alignment asymmetry edges across all unordered pairs `(u < v)` inside every blind `LatentPromptClusterer`
    group `G` (`0` `prompt_id` input; `|G| == 1` singletons emit `0` edges and exact `0.0` `P_within_28`!).
    """
    n_pairs = len(INTRA_28_PAIRS)
    group_ids = np.full(n_rows, -1, dtype=np.int64)
    u_list: List[int] = []
    v_list: List[int] = []
    e_grp_list: List[Sequence[int]] = []

    for gid, grp in enumerate(groups):
        rows_sorted = sorted(int(r) for r in grp)
        for r in rows_sorted:
            group_ids[r] = int(gid)
        if len(rows_sorted) <= 1:
            continue
        for ia in range(len(rows_sorted)):
            for ib in range(ia + 1, len(rows_sorted)):
                u_list.append(rows_sorted[ia])
                v_list.append(rows_sorted[ib])
                e_grp_list.append(rows_sorted)

    edge_u = np.asarray(u_list, dtype=np.int32)
    edge_v = np.asarray(v_list, dtype=np.int32)
    n_edges = len(edge_u)

    sc_s = np.maximum(np.asarray(rms_single_28, dtype=np.float64), 1e-6)
    sc_c = np.maximum(np.asarray(rms_cross_28, dtype=np.float64), 1e-6)

    norm_single = np.zeros((n_edges, n_pairs), dtype=np.float64)
    if single_edge_scorer_fn is not None and n_edges > 0:
        for ei in range(n_edges):
            norm_single[ei] = single_edge_scorer_fn(int(edge_u[ei]), int(edge_v[ei]), e_grp_list[ei]) / sc_s

    norm_cross = np.zeros((n_edges, n_pairs), dtype=np.float64)
    if cross_pair_Batch_scorer_fn is not None and n_edges > 0:
        for st in range(0, n_edges, batch_size):
            ru = [int(x) for x in edge_u[st : st + batch_size]]
            rv = [int(y) for y in edge_v[st : st + batch_size]]
            norm_cross[st : st + batch_size] = np.asarray(cross_pair_Batch_scorer_fn(ru, rv), dtype=np.float64) / sc_c[None, :]

    if single_edge_scorer_fn is not None and cross_pair_Batch_scorer_fn is not None:
        w_c = (
            np.clip(np.asarray(blend_weight_cross_28, dtype=np.float64), 0.0, 1.0)
            if blend_weight_cross_28 is not None
            else np.full(n_pairs, 0.60, dtype=np.float64)
        )
        w_s = 1.0 - w_c
        denom = np.sqrt(np.maximum(w_s * w_s + w_c * w_c, 1e-8))
        norm_comb = (norm_single * w_s[None, :] + norm_cross * w_c[None, :]) / denom[None, :]
    elif cross_pair_Batch_scorer_fn is not None:
        norm_comb = norm_cross.copy()
    else:
        norm_comb = norm_single.copy()

    g_sizes = np.ones(n_rows, dtype=np.float64)
    for grp in groups:
        if len(grp) >= 2:
            for r in grp:
                g_sizes[int(r)] = float(len(grp))

    def _project_within(edge_mat32: np.ndarray) -> np.ndarray:
        P_w = np.zeros((n_rows, n_pairs), dtype=np.float64)
        if n_edges > 0:
            em64 = edge_mat32.astype(np.float64)
            np.add.at(P_w, edge_u, em64)
            np.add.at(P_w, edge_v, -em64)
            P_w /= g_sizes[:, None]
        return P_w.astype(np.float32)

    s32 = norm_single.astype(np.float32)
    c32 = norm_cross.astype(np.float32)
    m32 = norm_comb.astype(np.float32)

    return {
        "group_ids": group_ids,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "edge_scores_single_28": s32,
        "edge_scores_cross_28": c32,
        "edge_scores_28": m32,
        "P_within_single_28": _project_within(s32),
        "P_within_cross_28": _project_within(c32),
        "P_within_28": _project_within(m32),
    }


def export_attention_topology_edge_pack_npz(
    out_npz_path: str,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    tr_pack: Dict[str, np.ndarray],
    va_pack: Dict[str, np.ndarray],
    pool_calib_rms_single_28: np.ndarray,
    pool_calib_rms_cross_28: np.ndarray,
    pool_calib_rms_28: np.ndarray,
    blend_weight_cross_28: Optional[np.ndarray] = None,
) -> None:
    """
    Writes pure numeric (`allow_pickle=False`!) Stage I/J Hodge-ready 28-pair `.npz` edge pack.
    Strictly touches ONLY `tr55` and `va25` (`0` `te20` arrays exported!).
    """
    w_c = (
        np.asarray(blend_weight_cross_28, dtype=np.float32)
        if blend_weight_cross_28 is not None
        else np.full(len(INTRA_28_PAIRS), 0.60, dtype=np.float32)
    )
    payload: Dict[str, np.ndarray] = {
        "pairs_28": np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        "primary_6_pairs": np.asarray(PRIMARY_6_BOTTLENECK_PAIRS, dtype=np.int64),
        "twin_focus_10_pairs": np.asarray(TWIN_FOCUS_10_PAIRS, dtype=np.int64),
        "pool_calib_rms_single_28": np.asarray(pool_calib_rms_single_28, dtype=np.float32),
        "pool_calib_rms_cross_28": np.asarray(pool_calib_rms_cross_28, dtype=np.float32),
        "pool_calib_rms_28": np.asarray(pool_calib_rms_28, dtype=np.float32),
        "blend_weight_cross_28": w_c,
    }
    for sp, idx_arr, pk in (("tr", tr_idx, tr_pack), ("va", va_idx, va_pack)):
        payload[f"{sp}_idx"] = np.asarray(idx_arr, dtype=np.int64)
        for k_sub in (
            "group_ids",
            "edge_u",
            "edge_v",
            "edge_scores_single_28",
            "edge_scores_cross_28",
            "edge_scores_28",
            "P_within_single_28",
            "P_within_cross_28",
            "P_within_28",
        ):
            payload[f"{sp}_{k_sub}"] = pk[k_sub]

    os.makedirs(os.path.dirname(os.path.abspath(out_npz_path)), exist_ok=True)
    np.savez_compressed(out_npz_path, **payload)


class AttentionTopologyHodgeEdgeLookup:
    """
    O(1) skew-symmetric lookup & `stage_i_hodge_permutation_router.hodge_permutation_design` adapter
    for `stage_j_multilayer_attention_topology_edges.npz` (`allow_pickle=False`).

    Supports routing Operator (A) (`stream="single"`), Operator (B) (`stream="cross"`), their OOS-calibrated
    fusion (`stream="combined"`), OR routing BOTH simultaneously as two distinct specialist channels via
    `make_dual_channel_hodge_edge_fn`!
    """

    def __init__(self, npz_path: str, default_stream: str = "combined") -> None:
        if default_stream not in ("combined", "single", "cross"):
            raise ValueError(f"Unsupported default_stream={default_stream}")
        self.default_stream = default_stream
        with np.load(npz_path, allow_pickle=False) as d:
            self.pairs_28: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in d["pairs_28"]]
            self.pair_to_col: Dict[Tuple[int, int], int] = {ab: i for i, ab in enumerate(self.pairs_28)}
            self.pool_calib_rms_28 = d["pool_calib_rms_28"].astype(np.float64)
            self.splits: Dict[str, Dict[str, Any]] = {}
            for sp in ("tr", "va"):
                if f"{sp}_edge_u" not in d.files:
                    continue
                eu = d[f"{sp}_edge_u"]
                ev = d[f"{sp}_edge_v"]
                edge_index: Dict[Tuple[int, int], int] = {
                    (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))
                }
                self.splits[sp] = {
                    "idx": d[f"{sp}_idx"].copy(),
                    "group_ids": d[f"{sp}_group_ids"].copy(),
                    "scores_combined": d[f"{sp}_edge_scores_28"].copy(),
                    "scores_single": (
                        d[f"{sp}_edge_scores_single_28"].copy()
                        if f"{sp}_edge_scores_single_28" in d.files
                        else d[f"{sp}_edge_scores_28"].copy()
                    ),
                    "scores_cross": (
                        d[f"{sp}_edge_scores_cross_28"].copy()
                        if f"{sp}_edge_scores_cross_28" in d.files
                        else d[f"{sp}_edge_scores_28"].copy()
                    ),
                    "P_within_28": d[f"{sp}_P_within_28"].copy(),
                    "edge_index": edge_index,
                }

    def score_pair(
        self,
        split: str,
        row_1: int,
        row_2: int,
        pair_ab: Tuple[int, int],
        stream: Optional[str] = None,
    ) -> float:
        r1, r2 = int(row_1), int(row_2)
        if r1 == r2:
            return 0.0
        ca, cb = int(pair_ab[0]), int(pair_ab[1])
        if ca == cb:
            return 0.0
        p_key = (min(ca, cb), max(ca, cb))
        col = self.pair_to_col.get(p_key)
        if col is None:
            return 0.0
        sign_cls = 1.0 if ca < cb else -1.0
        sp_d = self.splits[split]
        u, v = (r1, r2) if r1 < r2 else (r2, r1)
        sign_row = 1.0 if r1 < r2 else -1.0
        e_idx = sp_d["edge_index"].get((u, v))
        if e_idx is None:
            return 0.0
        st_name = stream or self.default_stream
        mat = sp_d[f"scores_{st_name}"]
        return float(sign_cls * sign_row * float(mat[e_idx, col]))

    def make_hodge_edge_fn(
        self,
        split: str,
        g_rows: np.ndarray,
        ch_r_loc: np.ndarray,
        ch_c: Sequence[int],
        idx_map: Dict[Tuple[int, int, int], Tuple[int, int, int]],
        channel_id: int,
        n_params: int,
        stream: Optional[str] = None,
        base_edge_fn: Optional[Callable[[int, int, int, int], np.ndarray]] = None,
    ) -> Callable[[int, int, int, int], np.ndarray]:
        r_abs = np.asarray(g_rows, dtype=np.int64)[np.asarray(ch_r_loc, dtype=np.int64)]
        ch_c_tup = tuple(int(c) for c in ch_c)
        st_use = stream or self.default_stream

        def _efn(ua: int, ub: int, ri: int, rj: int) -> np.ndarray:
            vec = (
                np.array(base_edge_fn(ua, ub, ri, rj), dtype=np.float64, copy=True)
                if base_edge_fn is not None
                else np.zeros(n_params, dtype=np.float64)
            )
            ca_o, cb_o = ch_c_tup[int(ua)], ch_c_tup[int(ub)]
            ia_a, ib_a = int(r_abs[int(ri)]), int(r_abs[int(rj)])
            p_key = (min(ca_o, cb_o), max(ca_o, cb_o))
            r1, r2 = (ia_a, ib_a) if ca_o < cb_o else (ib_a, ia_a)
            val = self.score_pair(split, r1, r2, p_key, stream=st_use)
            if val != 0.0 and (int(channel_id), p_key[0], p_key[1]) in idx_map:
                ig, ic, ip = idx_map[(int(channel_id), p_key[0], p_key[1])]
                vec[ig] += val
                vec[ic] += val
                vec[ip] += val
            return vec

        return _efn

    def make_dual_channel_hodge_edge_fn(
        self,
        split: str,
        g_rows: np.ndarray,
        ch_r_loc: np.ndarray,
        ch_c: Sequence[int],
        idx_map: Dict[Tuple[int, int, int], Tuple[int, int, int]],
        channel_single: int,
        channel_cross: int,
        n_params: int,
        base_edge_fn: Optional[Callable[[int, int, int, int], np.ndarray]] = None,
    ) -> Callable[[int, int, int, int], np.ndarray]:
        """Routes Operator (A) single-passage topology and Operator (B) cross-passage asymmetry simultaneously."""
        efn_1 = self.make_hodge_edge_fn(
            split, g_rows, ch_r_loc, ch_c, idx_map, channel_single, n_params, stream="single", base_edge_fn=base_edge_fn
        )
        return self.make_hodge_edge_fn(
            split, g_rows, ch_r_loc, ch_c, idx_map, channel_cross, n_params, stream="cross", base_edge_fn=efn_1
        )


# =============================================================================
# 9. HuggingFace GPU Streaming Extractors (`trust_remote_code=False` Everywhere!)
# =============================================================================

def _load_hf_backbone_eager_safe(model_name: str, is_causal_lm: bool, dtype: Any, device: str) -> Tuple[Any, Any]:
    """
    Loads HuggingFace tokenizer & backbone with STRICT `trust_remote_code=False` and `attn_implementation='eager'`
    so exact `O(T^2)` `V`-free attention routing matrices are emitted one layer at a time to our streaming hooks.
    """
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cls_loader = AutoModelForCausalLM if is_causal_lm else AutoModel
    try:
        model = cls_loader.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation="eager",
            trust_remote_code=False,
        )
    except TypeError:
        model = cls_loader.from_pretrained(
            model_name,
            torch_dtype=dtype,
            trust_remote_code=False,
        )
        if hasattr(model, "config"):
            setattr(model.config, "_attn_implementation", "eager")

    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            pass

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


class HFSinglePassageAttentionTopologyExtractor:
    """
    Colab GPU Operator (A) Extractor (`trust_remote_code=False`!):
      Streams 3-band multi-layer `V`-free routing matrices (`early_syntactic` L1..6, `mid_induction` L10..16,
      `deep_discourse` L20..28) one layer at a time (`peak_simultaneous_attn_layers == 1`), early-exiting
      immediately after the deepest hooked layer (`L28`) to skip trailing layers and `lm_head`!
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-Base",
        is_causal_lm: bool = True,
        custom_bands: Optional[Dict[str, Sequence[int]]] = None,
        trim_sink: int = 2,
        max_len: int = 384,
        batch_size: int = 12,
        device: Optional[str] = None,
    ) -> None:
        import torch

        self.model_name = str(model_name)
        self.is_causal_lm = bool(is_causal_lm)
        self.trim_sink = int(trim_sink)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        has_bf16 = bool(
            self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
        )
        dt = torch.bfloat16 if has_bf16 else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        if "deberta" in self.model_name.lower() and not has_bf16:
            dt = torch.float32

        self.tok, self.model = _load_hf_backbone_eager_safe(self.model_name, self.is_causal_lm, dt, self.device)
        self.backbone = getattr(self.model, "model", self.model) if self.is_causal_lm else self.model
        self.blocks = get_backbone_transformer_blocks(self.backbone)
        self.n_layers = len(self.blocks)
        self.n_heads = int(getattr(self.model.config, "num_attention_heads"))
        self.bands = resolve_three_attention_bands(self.n_layers, custom_bands=custom_bands)
        self.target_layers: Tuple[int, ...] = (
            self.bands["early_syntactic"] + self.bands["mid_induction"] + self.bands["deep_discourse"]
        )

    def extract(self, texts: Sequence[str]) -> Dict[str, Any]:
        import torch

        n = len(texts)
        L_sel = len(self.target_layers)
        X_topo = np.zeros((n, L_sel, self.n_heads, N_SINGLE_HEAD_FEATS), dtype=np.float32)
        tok_len = np.zeros(n, dtype=np.int32)

        order = np.argsort([len(str(s)) for s in texts])
        batches = [order[i : i + self.batch_size] for i in range(0, n, self.batch_size)]
        peak_live = 0
        max_bytes = 0

        sig_params = set(inspect.signature(self.backbone.forward).parameters.keys())
        pass_use_cache = "use_cache" in sig_params
        import time as _time
        t_st0 = _time.time()
        done_n = 0

        with torch.inference_mode():
            for step_b, b_idx in enumerate(batches, start=1):
                b_texts = [str(texts[int(i)]) for i in b_idx]
                enc = self.tok(
                    b_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                )
                ids_np = enc["input_ids"].numpy()
                msk_np = enc["attention_mask"].numpy()
                tok_len[b_idx] = msk_np.sum(axis=1).astype(np.int32)

                pieces_batch: List[List[str]] = []
                for bi in range(len(b_idx)):
                    valid_ids = ids_np[bi][msk_np[bi] > 0].tolist()
                    pieces_batch.append(self.tok.convert_ids_to_tokens(valid_ids))

                m_np = build_single_passage_routing_masks_np(
                    ids_np, msk_np, pieces_batch, is_causal=self.is_causal_lm, trim_sink=self.trim_sink
                )
                q_msk_np = m_np["query_mask"]
                q_den_np = np.maximum(q_msk_np.sum(axis=1, keepdims=True), 1.0)
                qw_np = q_msk_np / q_den_np
                k3_np = np.stack([m_np["sink_key"], m_np["punct_key"], m_np["func_key"]], axis=-1)
                p4_np = (
                    np.stack(
                        [m_np["local_pair"], m_np["clause_pair"], m_np["long_pair"], m_np["induction_pair"]],
                        axis=-1,
                    )
                    * qw_np[:, :, None, None]
                )
                B_cur, T_cur = ids_np.shape
                masks_t = {
                    "q_w": torch.from_numpy(qw_np).to(self.device, dtype=torch.float32).unsqueeze(1),
                    "key_valid_4d": torch.from_numpy(m_np["key_valid"]).to(self.device, dtype=torch.float32)[:, None, None, :],
                    "log_avail_3d": torch.from_numpy(m_np["log_avail_keys"]).to(self.device, dtype=torch.float32).unsqueeze(1),
                    "k3_4d": torch.from_numpy(k3_np).to(self.device, dtype=torch.float32).unsqueeze(1),
                    "w_pairs_flat": torch.from_numpy(p4_np.reshape(B_cur, T_cur * T_cur, 4)).to(
                        self.device, dtype=torch.float32
                    ),
                }

                input_ids = enc["input_ids"].to(self.device)
                attn_mask = enc["attention_mask"].to(self.device)
                kw: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "output_attentions": True,
                    "output_hidden_states": False,
                }
                if pass_use_cache:
                    kw["use_cache"] = False

                with StreamingAttentionHookSession(
                    blocks=self.blocks,
                    target_layers=self.target_layers,
                    reduce_layer_fn=lambda _l, A_l: reduce_single_passage_attention_layer_torch(A_l, masks_t),
                    early_exit_after_max_target=True,
                ) as sess:
                    try:
                        self.backbone(**kw)
                    except _EarlyExitAfterDeepestHook:
                        pass
                    X_topo[b_idx] = sess.stack_target_layers().astype(np.float32)
                    peak_live = max(peak_live, sess.peak_simultaneous_attn_layers)
                    max_bytes = max(max_bytes, sess.max_single_layer_attn_bytes)

                del masks_t, input_ids, attn_mask
                done_n += len(b_idx)
                if step_b % 40 == 0 or done_n == n:
                    print(f"    [OpA extract] {done_n}/{n} ({_time.time()-t_st0:.1f}s)", flush=True)

        return {
            "X_topo": X_topo,
            "tok_len": tok_len,
            "bands": self.bands,
            "target_layers": self.target_layers,
            "peak_simultaneous_attn_layers": peak_live,
            "max_single_layer_attn_bytes": max_bytes,
        }


class HFCrossPassageAlignmentTopologyExtractor:
    """
    Colab GPU Operator (B) Extractor (`trust_remote_code=False`!):
      Streams ALL layers `l = 0 .. L_layers - 1` of a bidirectional transformer on `[CLS] A [SEP] B [SEP]`
      and `[CLS] B [SEP] A [SEP]`, immediately reducing `A^{(l, h)}` in-hook (`peak_simultaneous_attn_layers == 1`)
      and returning exact skew-symmetrized `Psi(x_i, x_j) = 0.5 * (F(x_i, x_j) - F(x_j, x_i))`!
    """

    def __init__(
        self,
        model_name: str = "FacebookAI/roberta-base",
        max_len: int = 352,
        batch_size: int = 24,
        device: Optional[str] = None,
    ) -> None:
        import torch

        self.model_name = str(model_name)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        has_bf16 = bool(
            self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
        )
        dt = torch.bfloat16 if has_bf16 else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        if "deberta" in self.model_name.lower() and not has_bf16:
            dt = torch.float32

        self.tok, self.model = _load_hf_backbone_eager_safe(self.model_name, False, dt, self.device)
        self.blocks = get_backbone_transformer_blocks(self.model)
        self.n_layers = len(self.blocks)
        self.n_heads = int(getattr(self.model.config, "num_attention_heads"))
        self.all_layers = tuple(range(self.n_layers))

        sig_params = set(inspect.signature(self.model.forward).parameters.keys())
        type_vsz = int(getattr(getattr(self.model, "config", None), "type_vocab_size", 0) or 0)
        self.use_token_type_ids = ("token_type_ids" in sig_params) and (type_vsz >= 2)

    def _extract_directed_batch(self, batch_np: Dict[str, np.ndarray]) -> Tuple[np.ndarray, int, int]:
        import torch

        sa_t = torch.from_numpy(batch_np["seg_a"]).to(self.device, dtype=torch.float32)
        sb_t = torch.from_numpy(batch_np["seg_b"]).to(self.device, dtype=torch.float32)
        anc_t = torch.from_numpy(batch_np["cls_sep_mask"]).to(self.device, dtype=torch.float32)
        len_a = sa_t.sum(dim=1, keepdim=True).clamp_min(1.0)
        len_b = sb_t.sum(dim=1, keepdim=True).clamp_min(1.0)
        len_anc = anc_t.sum(dim=1, keepdim=True).clamp_min(1.0)
        k5_np = np.stack(
            [batch_np["open_b"], batch_np["open_a"], batch_np["seg_a"], batch_np["seg_b"], batch_np["sep_mask"]],
            axis=-1,
        )
        masks_t = {
            "sa_q": sa_t.unsqueeze(1),
            "sb_q": sb_t.unsqueeze(1),
            "anc_q": anc_t.unsqueeze(1),
            "len_a": len_a,
            "len_b": len_b,
            "len_anc": len_anc,
            "sa_key_4d": sa_t[:, None, None, :],
            "sb_key_4d": sb_t[:, None, None, :],
            "log_la_3d": torch.clamp(len_a, min=2.0).log().unsqueeze(1),
            "log_lb_3d": torch.clamp(len_b, min=2.0).log().unsqueeze(1),
            "k5_4d": torch.from_numpy(k5_np).to(self.device, dtype=torch.float32).unsqueeze(1),
        }

        kw: Dict[str, Any] = {
            "input_ids": torch.from_numpy(batch_np["input_ids"]).to(self.device),
            "attention_mask": torch.from_numpy(batch_np["attention_mask"]).to(self.device),
            "output_attentions": True,
            "output_hidden_states": False,
        }
        if self.use_token_type_ids:
            kw["token_type_ids"] = torch.from_numpy(batch_np["token_type_ids"]).to(self.device)

        with StreamingAttentionHookSession(
            blocks=self.blocks,
            target_layers=self.all_layers,
            reduce_layer_fn=lambda _l, A_l: reduce_cross_passage_attention_layer_torch(A_l, masks_t),
            early_exit_after_max_target=False,
        ) as sess:
            self.model(**kw)
            arr = sess.stack_target_layers()
            pk = sess.peak_simultaneous_attn_layers
            mb = sess.max_single_layer_attn_bytes

        del masks_t, kw
        return arr, pk, mb

    def extract_skew_symmetric_pairs(
        self,
        texts_i: Sequence[str],
        texts_j: Sequence[str],
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        import torch

        assert len(texts_i) == len(texts_j)
        m_tot = len(texts_i)
        out = np.zeros((m_tot, self.n_layers, self.n_heads, N_CROSS_HEAD_FEATS), dtype=np.float32)
        peak_live = 0
        max_bytes = 0

        import time as _time
        t_st0 = _time.time()
        order = np.argsort([len(str(texts_i[k])) + len(str(texts_j[k])) for k in range(m_tot)])
        batches = [order[i : i + self.batch_size] for i in range(0, m_tot, self.batch_size)]
        done_c = 0
        with torch.inference_mode():
            for step_c, b_idx in enumerate(batches, start=1):
                ti = [str(texts_i[int(k)]) for k in b_idx]
                tj = [str(texts_j[int(k)]) for k in b_idx]
                b_ij = tokenize_cross_passage_pairs_lean(self.tok, ti, tj, max_length=self.max_len)
                b_ji = tokenize_cross_passage_pairs_lean(self.tok, tj, ti, max_length=self.max_len)
                f_ij, pk1, mb1 = self._extract_directed_batch(b_ij)
                f_ji, pk2, mb2 = self._extract_directed_batch(b_ji)
                out[b_idx] = (0.5 * (f_ij - f_ji)).astype(np.float32)
                peak_live = max(peak_live, pk1, pk2)
                max_bytes = max(max_bytes, mb1, mb2)
                done_c += len(b_idx)
                if step_c % 50 == 0 or done_c == m_tot:
                    print(f"    [OpB cross-extract] {done_c}/{m_tot} ({_time.time()-t_st0:.1f}s)", flush=True)

        return out, {
            "peak_simultaneous_attn_layers": peak_live,
            "max_single_layer_attn_bytes": max_bytes,
        }
