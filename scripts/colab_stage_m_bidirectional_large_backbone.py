"""
Stage M — BERT-First `-Large` Multi-Layer Bidirectional Role-Pooled Backbone + Two-Stage Competition-Domain
Adaptation (`scripts/colab_stage_m_bidirectional_large_backbone.py`).

Architecture & Methodology (`#350`, `#352`):
  1. **3 Orthogonal Bidirectional `-Large` Encoders (`< 2.4 GB` fp16 total, `< 3 min` for `4,000` rows on `1x T4`)**:
       - `microsoft/deberta-v3-large` (`435M`, 24L, `d=1024`, disentangled content-to-position & position-to-content
         bidirectional attention; `.float()` FP32 master weights, FP32-safe on `sm_75`, `token_type_ids` filtered).
       - `answerdotai/ModernBERT-large` (`395M`, 28L, `d=1024`, alternating global/local RoPE + GeGLU;
         `reference_compile = False`, `.float()` FP32 master weights).
       - `FacebookAI/roberta-large` (`355M`, 24L, `d=1024`, byte-level BPE preserving `\\n\\n`, quotes, dashes;
         `.float()` FP32 master weights).
     Every `from_pretrained` call uses literal `trust_remote_code=False`.
  2. **Multi-Layer Bidirectional Role-Pooled Representation (`[L_{1/3}, L_{2/3}, L_{final}]` x 4 Syntactic Roles)**:
       - Precomputes `O(1)` GPU vocabulary lookup tables (`is_func_lut`, `is_punct_lut`) per tokenizer.
       - Extracts 4 role-pooled multi-layer views (`v_cls_open`, `v_func_multi`, `v_punct_multi`, `v_content_multi`)
         -> `4,096-D` per `-Large` encoder, plus `v_close32` & `z_norm (768-D)` (`100%` row-independent `|G|==1`!),
         fed into a `5x` Multi-Sample Dropout (`p=0.15`) Cosine-Arc + Linear Head.
  3. **Stage 1 (`100.0%` Full `270,528` Open-Pool Salami-Sliced Training + 2-Round Hard-Negative Mining + High-D Geometry)**:
       - Sweeps `100.0%` of all `270,528` clean Open Pool rows (`open_pool_coverage_pct == 100.0` hard assertion!)
         in `~18,000`-row prompt-grouped Salami Slices with Auto-Halving OOM Micro-Batch Backoff (`#BH-4.1a` FP32
         retry + `if did_bwd:` `GradScaler` guard; `#BH-4.2` `calib_gids` excluded from Rounds 2 & 3 mining).
       - Fits 6-View Two-Factor Oblique-FWL Mirror-PLDA + `r=24` Heteroscedastic Chernoff-Fisher QDA + 28-Pair
         Dual-Gram Clade Fisher strictly on Open Pool (`0` `train.csv` rows!) -> `logits_2699_ens`, `logits_2699_plda`,
         `logits_2699_chernoff_qda`, `P_pairs28_2699_ens`, `Z_white_2699_*`.
  4. **Stage 2 (Competition-Domain Closing Move — `LLRD = 0.90`, `5x` Multi-Sample Dropout, R-Drop KL)**:
       - Prompt-disjoint OOF Stage-2 fine-tuning on active `train.csv` folds (`tr55` -> OOS `va25`, and 5-fold
         `dev119 = tr55 U va25` OOF -> `te20` with **0 `te20` label access**!), exporting `logits_2699_stage2_tr55`
         and `logits_2699_stage2_dev119_oof` alongside the 100% pure Open-Pool-Only streams.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import gc
import glob
import hashlib
import json
import math
import os
import re
import sys
import tarfile
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
from scipy.linalg import cholesky, eigh, solve
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

if os.path.exists("/content/ntl_vox_v2.tar.gz") and not os.path.exists("/content/NameThatLLM/src"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as _tf:
        _tf.extractall("/content/NameThatLLM")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _src_cand in (os.path.join(REPO_ROOT, "src"), "/content/NameThatLLM/src"):
    if os.path.isdir(_src_cand) and _src_cand not in sys.path:
        sys.path.insert(0, _src_cand)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight local CPU unit-test environments without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# 1. Canonical 18-Model, Clade & Syntactic Role Lexicon Constants
# =============================================================================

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

DEFAULT_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}

INTRA_28_PAIRS: List[Tuple[int, int]] = sorted({
    (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
    for ct in DEFAULT_SIBLING_CLADES.values()
    for u in range(len(ct))
    for v in range(u + 1, len(ct))
})

CLADE1_SET = frozenset(DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"])

# Canonical Stage-M Bidirectional Backbone Catalog:
#   tag -> (repo_candidates, lr_top, lr_head, default_seed)
BACKBONE_CATALOG: Dict[str, Tuple[Tuple[str, ...], float, float, int]] = {
    "deberta_v3_large": (("microsoft/deberta-v3-large", "microsoft/deberta-v3-base"), 1.4e-5, 8.4e-5, 42),
    "modernbert_large": (("answerdotai/ModernBERT-large", "answerdotai/ModernBERT-base"), 1.8e-5, 1.08e-4, 137),
    "roberta_large": (("FacebookAI/roberta-large", "roberta-large"), 1.6e-5, 9.6e-5, 251),
    "modernbert_base": (("answerdotai/ModernBERT-base",), 2.8e-5, 1.68e-4, 137),
    "roberta_base": (("FacebookAI/roberta-base", "roberta-base"), 2.6e-5, 1.56e-4, 251),
}

FUNCTION_AND_DISCOURSE_WORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "nor", "so", "yet", "for", "of", "in", "on", "at", "to", "from",
    "by", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above",
    "below", "under", "over", "without", "within", "along", "across", "beyond", "upon", "toward", "towards",
    "is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "ought",
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "they", "them", "their", "theirs", "one", "ones", "this", "that",
    "these", "those", "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
    "not", "no", "never", "none", "neither", "either", "both", "all", "any", "some", "many", "much",
    "few", "several", "most", "more", "less", "least", "each", "every", "other", "another", "such",
    "if", "unless", "until", "while", "whereas", "although", "though", "even", "because", "since", "as",
    "than", "whether", "however", "therefore", "thus", "hence", "consequently", "moreover", "furthermore",
    "additionally", "meanwhile", "instead", "otherwise", "nevertheless", "nonetheless", "nonetheless",
    "conversely", "similarly", "likewise", "specifically", "namely", "essentially", "fundamentally",
    "crucially", "notably", "importantly", "arguably", "likely", "probably", "possibly", "perhaps",
    "generally", "typically", "usually", "often", "sometimes", "rarely", "always", "actually", "indeed",
    "certainly", "clearly", "simply", "just", "only", "also", "still", "already", "very", "quite",
    "rather", "somewhat", "almost", "nearly", "especially", "particularly", "overall", "ultimately",
    "finally", "first", "second", "third", "next", "then", "here", "there", "now",
})

PUNCT_AND_FORMAT_CHARS = frozenset(".,;:!?—–-()[]{}\"'`*/#<>|~\\\n\r\t")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def classify_vocab_token_role(tok_str: str) -> Tuple[bool, bool]:
    """
    Classifies a single decoded subword token string into `(is_func_word, is_punct_or_format)`.
    Strips common BPE/SentencePiece leading whitespace markers (`Ġ`, `▁`, `##`).
    """
    s = str(tok_str)
    if not s:
        return False, False
    if "\n" in s or "\r" in s or "\t" in s or "Ċ" in s:
        return False, True
    cleaned = s.replace("Ġ", "").replace("▁", "").replace("##", "").strip()
    if not cleaned:
        return False, True
    if all(ch in PUNCT_AND_FORMAT_CHARS for ch in cleaned):
        return False, True
    low = cleaned.lower()
    if low in FUNCTION_AND_DISCOURSE_WORDS:
        return True, False
    return False, False


def build_vocab_role_luts_numpy(vocab_tokens: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Builds `(is_func_lut, is_punct_lut)` boolean arrays of length `len(vocab_tokens)`."""
    n_v = len(vocab_tokens)
    is_func = np.zeros(n_v, dtype=bool)
    is_punct = np.zeros(n_v, dtype=bool)
    for tid, tstr in enumerate(vocab_tokens):
        f_b, p_b = classify_vocab_token_role(tstr)
        is_func[tid] = f_b
        is_punct[tid] = p_b
    return is_func, is_punct


def build_tokenizer_role_luts_numpy(tok: Any, vocab_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts `(is_func_lut, is_punct_lut)` from any HuggingFace tokenizer (`O(V)`, `< 0.25s`, Byte-BPE safe)."""
    v_sz = max(int(vocab_size), int(getattr(tok, "vocab_size", 0) or 0), len(tok))
    is_func = np.zeros(v_sz, dtype=bool)
    is_punct = np.zeros(v_sz, dtype=bool)
    vocab_map = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    has_decode = callable(getattr(tok, "decode", None))
    for tstr, tid in vocab_map.items():
        ti = int(tid)
        if 0 <= ti < v_sz:
            dec_s = tstr
            if has_decode:
                try:
                    dec_s = tok.decode([ti], clean_up_tokenization_spaces=False)
                except Exception:
                    dec_s = tstr
            f_b, p_b = classify_vocab_token_role(dec_s)
            is_func[ti] = f_b
            is_punct[ti] = p_b
    for sid in getattr(tok, "all_special_ids", ()) or ():
        si = int(sid)
        if 0 <= si < v_sz:
            is_func[si] = False
            is_punct[si] = False
    return is_func, is_punct


def pool_multilayer_four_roles_numpy(
    h_early: np.ndarray,
    h_mid: np.ndarray,
    h_last: np.ndarray,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    is_func_lut: np.ndarray,
    is_punct_lut: np.ndarray,
    open_k: int = 32,
    close_k: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy exact reference for Multi-Layer Bidirectional 4-Role Pooling (`[L_{1/3}, L_{2/3}, L_{final}]`
    x `[CLS+open32, function_words, punctuation/format, content]` + `close32`).
    100% row-independent -> bitwise identical whether `B = 1` or `B = 128`!
    """
    B, T, _ = h_last.shape
    pos = np.arange(T, dtype=np.int64)[None, :]
    lens = np.sum(attention_mask > 0, axis=1, keepdims=True)
    has_inner = lens >= 4
    content_all = np.where(has_inner, (attention_mask > 0) & (pos >= 1) & (pos < lens - 1), attention_mask > 0)
    ca_f = content_all[:, :, None].astype(np.float64)
    den_all = np.maximum(np.sum(ca_f, axis=1), 1.0)

    def _masked_mean(H: np.ndarray, m: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        mf = m[:, :, None].astype(np.float64)
        cnt = np.sum(mf, axis=1)
        has_m = cnt > 0.5
        raw = np.sum(H.astype(np.float64) * mf, axis=1) / np.maximum(cnt, 1.0)
        return np.where(has_m, raw, fallback)

    base_e = np.sum(h_early.astype(np.float64) * ca_f, axis=1) / den_all
    base_m = np.sum(h_mid.astype(np.float64) * ca_f, axis=1) / den_all
    base_l = np.sum(h_last.astype(np.float64) * ca_f, axis=1) / den_all

    ids_safe = np.clip(input_ids.astype(np.int64), 0, len(is_func_lut) - 1)
    func_m = content_all & is_func_lut[ids_safe]
    punct_m = content_all & is_punct_lut[ids_safe]
    lex_m = content_all & (~func_m) & (~punct_m)

    # Role 0: [CLS] + open32
    open_m = np.where(has_inner, content_all & (pos <= open_k), attention_mask > 0)
    v_open = _masked_mean(h_last, open_m, base_l)
    v_cls_open = 0.5 * h_last[:, 0, :].astype(np.float64) + 0.5 * v_open

    # Role 1: Function / discourse-pivot tokens across [L_{1/3}, L_{2/3}, L_{final}]
    v_func = (
        0.35 * _masked_mean(h_early, func_m, base_e)
        + 0.35 * _masked_mean(h_mid, func_m, base_m)
        + 0.30 * _masked_mean(h_last, func_m, base_l)
    )

    # Role 2: Punctuation & formatting tokens across [L_{1/3}, L_{2/3}, L_{final}]
    v_punct = (
        0.35 * _masked_mean(h_early, punct_m, base_e)
        + 0.35 * _masked_mean(h_mid, punct_m, base_m)
        + 0.30 * _masked_mean(h_last, punct_m, base_l)
    )

    # Role 3: Lexical content tokens across [L_{1/3}, L_{2/3}, L_{final}]
    v_content = (
        0.25 * _masked_mean(h_early, lex_m, base_e)
        + 0.35 * _masked_mean(h_mid, lex_m, base_m)
        + 0.40 * _masked_mean(h_last, lex_m, base_l)
    )

    # Auxiliary closing-32 cadence view
    close_st = np.maximum(1, lens - 1 - close_k)
    close_m = np.where(has_inner, content_all & (pos >= close_st), attention_mask > 0)
    v_close32 = _masked_mean(h_last, close_m, base_l)

    return (
        v_cls_open.astype(np.float32),
        v_func.astype(np.float32),
        v_punct.astype(np.float32),
        v_content.astype(np.float32),
        v_close32.astype(np.float32),
    )


def pool_multilayer_15_roles_numpy(
    h_early: np.ndarray,
    h_mid: np.ndarray,
    h_last: np.ndarray,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    is_func_lut: np.ndarray,
    is_punct_lut: np.ndarray,
    open_k: int = 32,
    close_k: int = 32,
) -> Tuple[np.ndarray, ...]:
    """
    Pure-NumPy reference for `--pool-mode multilayer_roles`:
    5 role pools (`open32, close32, func, punct, lex`) across 3 layers (`L/3, 2L/3, L_final`) = 15 views.
    Combined with `z_norm (768-D)` this yields `16 x 48 = 768-D` whitened coordinates per reader.
    """
    B, T, _ = h_last.shape
    pos = np.arange(T, dtype=np.int64)[None, :]
    lens = np.sum(attention_mask > 0, axis=1, keepdims=True)
    has_inner = lens >= 4
    content_all = np.where(has_inner, (attention_mask > 0) & (pos >= 1) & (pos < lens - 1), attention_mask > 0)
    ca_f = content_all[:, :, None].astype(np.float64)
    den_all = np.maximum(np.sum(ca_f, axis=1), 1.0)

    def _masked_mean(H: np.ndarray, m: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        mf = m[:, :, None].astype(np.float64)
        cnt = np.sum(mf, axis=1)
        has_m = cnt > 0.5
        raw = np.sum(H.astype(np.float64) * mf, axis=1) / np.maximum(cnt, 1.0)
        return np.where(has_m, raw, fallback)

    ids_safe = np.clip(input_ids.astype(np.int64), 0, len(is_func_lut) - 1)
    func_m = content_all & is_func_lut[ids_safe]
    punct_m = content_all & is_punct_lut[ids_safe]
    lex_m = content_all & (~func_m) & (~punct_m)
    open_m = np.where(has_inner, content_all & (pos <= open_k), attention_mask > 0)
    close_st = np.maximum(1, lens - 1 - close_k)
    close_m = np.where(has_inner, content_all & (pos >= close_st), attention_mask > 0)

    views_15: List[np.ndarray] = []
    for H_l in (h_early, h_mid, h_last):
        base_l = np.sum(H_l.astype(np.float64) * ca_f, axis=1) / den_all
        views_15.append(_masked_mean(H_l, open_m, base_l).astype(np.float32))
        views_15.append(_masked_mean(H_l, close_m, base_l).astype(np.float32))
        views_15.append(_masked_mean(H_l, func_m, base_l).astype(np.float32))
        views_15.append(_masked_mean(H_l, punct_m, base_l).astype(np.float32))
        views_15.append(_masked_mean(H_l, lex_m, base_l).astype(np.float32))
    return tuple(views_15)


def build_base_pair_prior_matrix(n_classes: int = 18) -> np.ndarray:
    W = np.ones((n_classes, n_classes), dtype=np.float64)
    np.fill_diagonal(W, 0.0)
    for ca, cb in INTRA_28_PAIRS:
        w_v = 2.8 if (ca in CLADE1_SET and cb in CLADE1_SET) else 1.8
        W[ca, cb] = w_v
        W[cb, ca] = w_v
    return W


def compute_confusion_pair_weights(C_live: np.ndarray, power: float = 1.25) -> np.ndarray:
    C = np.maximum(np.asarray(C_live, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(C, 0.0)
    tot_off = max(float(np.sum(C)), 1e-8)
    sym_mass = (C + C.T) / tot_off
    W_emp = np.power(np.maximum(sym_mass, 1e-6), float(power))
    np.fill_diagonal(W_emp, 0.0)
    mean_off = float(np.sum(W_emp)) / float(max(C.shape[0] * (C.shape[0] - 1), 1))
    W_norm = W_emp / max(mean_off, 1e-8)
    W_prior = build_base_pair_prior_matrix(C.shape[0])
    W_comb = 0.18 * W_prior + 0.82 * W_norm
    np.fill_diagonal(W_comb, 0.0)
    return np.clip(W_comb, 0.15, 16.0)


def spow75_l2_rows(X: np.ndarray) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float32)
    out = np.empty_like(Xf, dtype=np.float32)
    for st in range(0, len(Xf), 2048):
        sub = Xf[st : st + 2048]
        p = np.sign(sub) * (np.abs(sub) ** 0.75)
        nrm = np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
        out[st : st + 2048] = p / nrm
    return out


# =============================================================================
# 2. Full `270,528` Open-Pool Salami-Slice Partition + Hard-Negative Re-Miner
# =============================================================================

def maybe_q1_short_crop_passage(
    text: str,
    rng: np.random.Generator,
    crop_prob: float = 0.35,
    min_words: int = 36,
    max_words: int = 65,
) -> Tuple[str, bool]:
    """Byte-preserving Q1 crop using raw character spans (`\\n\\n` and markdown indentation preserved)."""
    s = str(text)
    if float(crop_prob) <= 0.0 or rng.random() >= float(crop_prob):
        return s, False
    lo, hi = int(min_words), int(max_words)
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", s)]
    target_w = int(rng.integers(lo, hi + 1))
    if len(spans) <= target_w:
        return s, len(spans) <= hi
    if rng.random() < 0.70:
        return s[: spans[target_w - 1][1]], True
    st_w = int(rng.integers(0, len(spans) - target_w + 1))
    return s[spans[st_w][0] : spans[st_w + target_w - 1][1]], True


def make_prompt_disjoint_kfolds(
    p_ids: Sequence[Any],
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    by_p: Dict[str, List[int]] = defaultdict(list)
    for idx, pid in enumerate(p_ids):
        by_p[str(pid)].append(idx)
    groups_sorted = sorted(by_p.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    k_eff = min(max(2, int(n_splits)), len(groups_sorted))
    fold_bins: List[List[int]] = [[] for _ in range(k_eff)]
    fold_sizes = np.zeros(k_eff, dtype=np.int64)
    for _, rows in groups_sorted:
        f_min = int(np.argmin(fold_sizes))
        fold_bins[f_min].extend(rows)
        fold_sizes[f_min] += len(rows)

    n_tot = len(p_ids)
    all_idx = np.arange(n_tot, dtype=np.int64)
    p_arr = np.asarray([str(p) for p in p_ids], dtype=object)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for fi in range(k_eff):
        iva = np.sort(np.asarray(fold_bins[fi], dtype=np.int64))
        val_mask = np.zeros(n_tot, dtype=bool)
        val_mask[iva] = True
        itr = all_idx[~val_mask]
        assert len(set(p_arr[itr].tolist()) & set(p_arr[iva].tolist())) == 0, "Prompt leakage in K-Fold!"
        folds.append((itr, iva))
    return folds


def partition_open_pool_100pct(
    pool_texts: Sequence[str],
    pool_models: Sequence[int],
    pool_prompts: Sequence[str],
    comp_texts_all_2699: Sequence[str],
    n_calib_prompts: int = 1800,
    seed: int = 202606,
) -> Dict[str, Any]:
    """
    Purges any passage matching `train.csv` and retains **100.0% of all `270,528` clean Open Pool rows**
    in `train_texts` (`open_pool_coverage_pct == 100.0`), scheduling `n_calib_prompts` (`1,100`) as the
    final Pass-1 Salami Slice (and excluding them from Rounds 2 & 3 mining per `#BH-4.2`).
    """
    comp_norms = {normalize_text(t) for t in comp_texts_all_2699}
    seen_norms = set()
    by_prompt: Dict[str, Dict[int, int]] = defaultdict(dict)
    clean_texts: List[str] = []

    for txt, yc_raw, pid_raw in zip(pool_texts, pool_models, pool_prompts):
        yc = int(yc_raw)
        if yc < 0 or yc >= len(SORTED_18_MODELS):
            continue
        tn = normalize_text(txt)
        if not tn or tn in comp_norms or tn in seen_norms:
            continue
        pid = str(pid_raw)
        if yc in by_prompt[pid]:
            continue
        idx = len(clean_texts)
        clean_texts.append(str(txt))
        seen_norms.add(tn)
        by_prompt[pid][yc] = idx

    ranked_prompts = sorted(
        [(len(cmap), sum(1 for c in CLADE1_SET if c in cmap), pid, cmap) for pid, cmap in by_prompt.items()],
        key=lambda t: (-t[0], -t[1], t[2]),
    )

    rng = np.random.default_rng(seed)
    multi_cnt = sum(1 for t in ranked_prompts if t[0] >= 2)
    n_cal_eff = min(int(n_calib_prompts), max(1, multi_cnt // 4)) if multi_cnt >= 4 else 0
    cal_mask = np.zeros(len(ranked_prompts), dtype=bool)
    if n_cal_eff > 0:
        pool_window = min(multi_cnt, max(n_cal_eff * 3, n_cal_eff))
        cal_mask[rng.choice(np.arange(pool_window, dtype=np.int64), size=n_cal_eff, replace=False)] = True

    ordered_indices = [i for i in range(len(ranked_prompts)) if not cal_mask[i]] + [
        i for i in range(len(ranked_prompts)) if cal_mask[i]
    ]

    train_texts: List[str] = []
    train_y_l: List[int] = []
    train_gid_l: List[int] = []
    train_group_rows: List[np.ndarray] = []
    non_calib_gids: List[int] = []
    calib_gids: List[int] = []
    calib_rows_l: List[int] = []
    calib_texts: List[str] = []
    calib_y: List[int] = []
    calib_p: List[str] = []

    for pi in ordered_indices:
        _, _, pid, cmap = ranked_prompts[pi]
        gid = len(train_group_rows)
        is_cal = bool(cal_mask[pi])
        g_rows: List[int] = []
        for yc in sorted(cmap.keys()):
            t_idx = len(train_texts)
            txt_v = clean_texts[cmap[yc]]
            train_texts.append(txt_v)
            train_y_l.append(int(yc))
            train_gid_l.append(gid)
            g_rows.append(t_idx)
            if is_cal:
                calib_rows_l.append(t_idx)
                calib_texts.append(txt_v)
                calib_y.append(int(yc))
                calib_p.append(pid)
        train_group_rows.append(np.asarray(g_rows, dtype=np.int64))
        if is_cal:
            calib_gids.append(gid)
        else:
            non_calib_gids.append(gid)

    assert len(train_texts) == len(clean_texts)
    train_y = np.asarray(train_y_l, dtype=np.int64)
    return {
        "n_total_clean": len(clean_texts),
        "n_total_prompts": len(train_group_rows),
        "train_texts": train_texts,
        "train_y": train_y,
        "train_gid": np.asarray(train_gid_l, dtype=np.int64),
        "train_group_rows": train_group_rows,
        "non_calib_gids": np.asarray(non_calib_gids, dtype=np.int64),
        "calib_gids": np.asarray(calib_gids, dtype=np.int64),
        "calib_rows": np.asarray(calib_rows_l, dtype=np.int64),
        "by_class_train_rows": [np.where(train_y == c)[0].astype(np.int64) for c in range(len(SORTED_18_MODELS))],
        "calib_texts": calib_texts,
        "calib_y": np.asarray(calib_y, dtype=np.int64),
        "calib_p": np.asarray(calib_p, dtype=object),
        "n_train_prompts": len(train_group_rows),
        "n_calib_prompts": len(calib_gids),
        "partition_mode": "legacy_100pct",
    }


def partition_open_pool_3way(
    pool_texts: Sequence[str],
    pool_models: Sequence[int],
    pool_prompts: Sequence[str],
    comp_texts_all_2699: Sequence[str],
    train_frac: float = 0.90,
    head_fit_frac: float = 0.07,
    val_frac: float = 0.03,
    seed: int = 202607,
) -> Dict[str, Any]:
    """
    Leak-free prompt-disjoint 3-way Open Pool partition (`disjoint90_7_3`, seed `202607`),
    matching `colab_stage_m_qwen3_8b_qlora_270k.py:232-285` bit-for-bit so Qwen3-8B and compact BERT
    share the EXACT same `(train, head_fit, val)` prompt sets (zero cross-reader leakage!).
    """
    _ = train_frac  # train is exact complement of val U head_fit
    comp_norms = {normalize_text(t) for t in comp_texts_all_2699}
    seen_norms = set()
    by_prompt: Dict[str, Dict[int, int]] = defaultdict(dict)
    clean_texts: List[str] = []

    for txt, yc_raw, pid_raw in zip(pool_texts, pool_models, pool_prompts):
        yc = int(yc_raw)
        if yc < 0 or yc >= len(SORTED_18_MODELS):
            continue
        tn = normalize_text(txt)
        if not tn or tn in comp_norms or tn in seen_norms:
            continue
        pid = str(pid_raw)
        if yc in by_prompt[pid]:
            continue
        idx = len(clean_texts)
        clean_texts.append(str(txt))
        seen_norms.add(tn)
        by_prompt[pid][yc] = idx

    ranked_prompts = sorted(
        [(len(cmap), pid, cmap) for pid, cmap in by_prompt.items()],
        key=lambda t: (-t[0], t[1]),
    )
    n_p = len(ranked_prompts)
    if n_p < 3:
        raise ValueError(f"partition_open_pool_3way requires >= 3 unique prompts, got {n_p}")

    rng = np.random.default_rng(int(seed))
    perm_p = rng.permutation(n_p)
    n_val_p = max(1, int(round(n_p * float(val_frac)))) if n_p >= 10 else max(1, n_p // 10)
    n_hf_p = max(1, int(round(n_p * float(head_fit_frac)))) if n_p >= 10 else max(1, n_p // 5)
    if n_val_p + n_hf_p >= n_p:
        n_val_p = 1
        n_hf_p = 1
    val_set = set(perm_p[:n_val_p].tolist())
    hf_set = set(perm_p[n_val_p : n_val_p + n_hf_p].tolist())
    tr_indices = [i for i in range(n_p) if i not in val_set and i not in hf_set]

    def _collect(idx_list: Sequence[int]) -> Tuple[List[str], np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
        txs: List[str] = []
        ys: List[int] = []
        gids: List[int] = []
        pids: List[str] = []
        g_rows: List[np.ndarray] = []
        for gid, orig_i in enumerate(idx_list):
            _, pid_c, cmap_c = ranked_prompts[orig_i]
            cur_r: List[int] = []
            for yc_c in sorted(cmap_c.keys()):
                cur_r.append(len(txs))
                txs.append(clean_texts[cmap_c[yc_c]])
                ys.append(int(yc_c))
                gids.append(gid)
                pids.append(pid_c)
            g_rows.append(np.asarray(cur_r, dtype=np.int64))
        return txs, np.asarray(ys, dtype=np.int64), np.asarray(gids, dtype=np.int64), g_rows, np.asarray(pids, dtype=object)

    train_texts, train_y, train_gid, train_group_rows, tr_p = _collect(tr_indices)
    calib_texts, calib_y, _, _, calib_p = _collect(sorted(hf_set))
    val_texts, val_y, _, _, val_p = _collect(sorted(val_set))

    tr_pids_s = set(tr_p.tolist())
    hf_pids_s = set(calib_p.tolist())
    va_pids_s = set(val_p.tolist())
    assert len(tr_pids_s & hf_pids_s) == 0, "Prompt leakage between train and head_fit!"
    assert len(tr_pids_s & va_pids_s) == 0, "Prompt leakage between train and val!"
    assert len(hf_pids_s & va_pids_s) == 0, "Prompt leakage between head_fit and val!"

    def _hash_pids(ps: Sequence[str]) -> str:
        return hashlib.sha256("\n".join(sorted(ps)).encode("utf-8")).hexdigest()[:16]

    split_hashes = {
        "train": _hash_pids(list(tr_pids_s)),
        "head_fit": _hash_pids(list(hf_pids_s)),
        "val": _hash_pids(list(va_pids_s)),
    }
    part_fp = hashlib.sha256(
        f"disjoint90_7_3|seed={seed}|{split_hashes['train']}|{split_hashes['head_fit']}|{split_hashes['val']}".encode("utf-8")
    ).hexdigest()[:16]

    return {
        "partition_mode": "disjoint90_7_3",
        "partition_seed": int(seed),
        "partition_fingerprint": part_fp,
        "split_membership_hashes": split_hashes,
        "n_total_clean": len(clean_texts),
        "n_total_prompts": n_p,
        "train_texts": train_texts,
        "train_y": train_y,
        "train_gid": train_gid,
        "train_group_rows": train_group_rows,
        "non_calib_gids": np.arange(len(train_group_rows), dtype=np.int64),
        "calib_gids": np.zeros(0, dtype=np.int64),
        "calib_rows": np.zeros(0, dtype=np.int64),
        "by_class_train_rows": [np.where(train_y == c)[0].astype(np.int64) for c in range(len(SORTED_18_MODELS))],
        "calib_texts": calib_texts,
        "calib_y": calib_y,
        "calib_p": calib_p,
        "val_texts": val_texts,
        "val_y": val_y,
        "val_p": val_p,
        "n_train_prompts": len(tr_pids_s),
        "n_calib_prompts": len(hf_pids_s),
        "n_val_prompts": len(va_pids_s),
    }


def _pack_gids_into_batches(group_rows: Sequence[np.ndarray], gids: np.ndarray, batch_size: int) -> List[np.ndarray]:
    batches: List[np.ndarray] = []
    cur: List[np.ndarray] = []
    cur_n = 0
    bs = max(int(batch_size), 18)
    for gi in gids:
        gr = group_rows[int(gi)]
        if cur_n > 0 and (cur_n + len(gr) > bs):
            batches.append(np.concatenate(cur))
            cur, cur_n = [], 0
        cur.append(gr)
        cur_n += len(gr)
        if cur_n >= bs:
            batches.append(np.concatenate(cur))
            cur, cur_n = [], 0
    if cur:
        batches.append(np.concatenate(cur))
    return batches


def group_batches_into_salami_slices(
    batches: Sequence[np.ndarray], slice_target_rows: int = 18000
) -> List[List[np.ndarray]]:
    slices: List[List[np.ndarray]] = []
    cur_s: List[np.ndarray] = []
    cur_rows = 0
    cap = max(int(slice_target_rows), 64)
    for b in batches:
        if cur_rows > 0 and (cur_rows + len(b) > cap):
            slices.append(cur_s)
            cur_s, cur_rows = [], 0
        cur_s.append(b)
        cur_rows += len(b)
    if cur_s:
        slices.append(cur_s)
    return slices


def build_full_pool_salami_slices(
    pool_pack: Dict[str, Any],
    batch_size: int,
    rng: np.random.Generator,
    slice_target_rows: int = 18000,
) -> Tuple[List[List[np.ndarray]], int]:
    group_rows: List[np.ndarray] = pool_pack["train_group_rows"]
    non_cal = np.asarray(pool_pack["non_calib_gids"], dtype=np.int64)
    cal_g = np.asarray(pool_pack["calib_gids"], dtype=np.int64)
    train_texts_ref = pool_pack["train_texts"]

    def _bucketed_slices(gids_arr: np.ndarray) -> List[List[np.ndarray]]:
        if len(gids_arr) == 0:
            return []
        perm = gids_arr[rng.permutation(len(gids_arr))]
        raw_slices = group_batches_into_salami_slices(
            _pack_gids_into_batches(group_rows, perm, batch_size=batch_size), slice_target_rows=slice_target_rows
        )
        opt_slices: List[List[np.ndarray]] = []
        for sl in raw_slices:
            sl_rows = np.concatenate(sl)
            sl_gids = np.unique(pool_pack["train_gid"][sl_rows])
            if sum(len(group_rows[int(g)]) for g in sl_gids) == len(sl_rows):
                g_sc = np.array(
                    [
                        float(np.mean([len(train_texts_ref[int(r)].split()) for r in group_rows[int(g)]]))
                        + float(rng.uniform(-12.0, 12.0))
                        for g in sl_gids
                    ],
                    dtype=np.float64,
                )
                opt_slices.append(_pack_gids_into_batches(group_rows, sl_gids[np.argsort(g_sc, kind="mergesort")], batch_size))
            else:
                opt_slices.append(list(sl))
        return opt_slices

    main_slices = _bucketed_slices(non_cal)
    cal_slices = _bucketed_slices(cal_g)
    return main_slices + cal_slices, len(main_slices)


def build_confusion_mined_hard_negative_batches(
    pool_pack: Dict[str, Any],
    row_margins: np.ndarray,
    row_rivals: np.ndarray,
    C_live: np.ndarray,
    impostor_ring: Sequence[Sequence[Deque[int]]],
    batch_size: int,
    target_rows: int,
    margin_quantile: float,
    margin_floor: float,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Rounds 2 & 3 Hard-Negative Re-Miner (`#BH-4.2`: strictly excludes `calib_gids` / `calib_rows`!)."""
    train_y = pool_pack["train_y"]
    train_gid = pool_pack["train_gid"]
    group_rows = pool_pack["train_group_rows"]
    by_cls_rows = pool_pack["by_class_train_rows"]
    n_cls = len(SORTED_18_MODELS)

    calib_gid_set = {int(g) for g in pool_pack.get("calib_gids", [])}
    is_calib_row = np.zeros(len(train_y), dtype=bool)
    cal_r_arr = np.asarray(pool_pack.get("calib_rows", np.zeros(0, dtype=np.int64)), dtype=np.int64)
    if len(cal_r_arr) > 0:
        is_calib_row[cal_r_arr] = True
    eligible_mask = (~is_calib_row) if bool(np.any(~is_calib_row)) else np.ones(len(train_y), dtype=bool)

    W_pair = compute_confusion_pair_weights(C_live, power=1.25)
    q_thr = float(np.quantile(row_margins[eligible_mask], np.clip(margin_quantile, 0.05, 0.90)))
    tau = max(float(margin_floor), q_thr)
    hard_mask = eligible_mask & (row_margins <= tau)
    n_hard = int(np.sum(hard_mask))

    cand_gids: List[int] = []
    cand_g_weights: List[float] = []
    clipped_m = np.clip(row_margins, -2.5, 3.0)
    for gid, gr in enumerate(group_rows):
        if gid in calib_gid_set or len(gr) < 2 or not np.any(hard_mask[gr]):
            continue
        w_rows = W_pair[train_y[gr], np.clip(row_rivals[gr], 0, n_cls - 1)] * np.exp(-0.85 * clipped_m[gr])
        sc_g = float(np.sum(w_rows[hard_mask[gr]]))
        if sc_g > 0.0:
            cand_gids.append(gid)
            cand_g_weights.append(sc_g)

    if not cand_gids:
        cand_gids = [gid for gid, gr in enumerate(group_rows) if gid not in calib_gid_set and len(gr) >= 2]
        if not cand_gids:
            cand_gids = [gid for gid, gr in enumerate(group_rows) if len(gr) >= 2]
        cand_g_weights = [1.0] * len(cand_gids)

    gw_arr = np.asarray(cand_g_weights, dtype=np.float64)
    gw_arr /= max(float(np.sum(gw_arr)), 1e-12)
    cg_arr = np.asarray(cand_gids, dtype=np.int64)

    hard_by_cls: List[np.ndarray] = []
    hard_by_cls_p: List[np.ndarray] = []
    cls_hard_frac = np.zeros(n_cls, dtype=np.float64)
    for c in range(n_cls):
        rc = by_cls_rows[c][eligible_mask[by_cls_rows[c]]]
        if len(rc) == 0:
            hard_by_cls.append(rc)
            hard_by_cls_p.append(np.zeros(0, dtype=np.float64))
            continue
        hc = rc[hard_mask[rc]]
        cls_hard_frac[c] = float(len(hc)) / float(len(rc))
        use_c = hc if len(hc) >= 2 else rc
        wc = np.exp(-1.1 * np.clip(row_margins[use_c], -2.5, 2.5))
        wc /= max(float(np.sum(wc)), 1e-12)
        hard_by_cls.append(use_c)
        hard_by_cls_p.append(wc)

    C_clean = np.maximum(np.asarray(C_live, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(C_clean, 0.0)
    sym_raw = C_clean + C_clean.T
    W_prior = build_base_pair_prior_matrix(n_cls)
    ab_pairs: List[Tuple[int, int]] = []
    ab_probs_l: List[float] = []
    for a in range(n_cls):
        for b in range(a + 1, n_cls):
            if len(hard_by_cls[a]) > 0 and len(hard_by_cls[b]) > 0:
                ab_pairs.append((a, b))
                emp_ab = (max(float(sym_raw[a, b]), 1e-6) ** 1.25) * (0.5 + 0.5 * float(W_prior[a, b]))
                ab_probs_l.append(emp_ab * (0.02 + 0.5 * (cls_hard_frac[a] + cls_hard_frac[b])))
    ab_probs = np.asarray(ab_probs_l, dtype=np.float64)
    ab_probs /= max(float(np.sum(ab_probs)), 1e-12)

    bs = max(int(batch_size), 24)
    n_batches = max(1, (int(target_rows) + bs - 1) // bs)
    sib_quota = int(round(0.65 * bs))
    batches: List[np.ndarray] = []

    for _ in range(n_batches):
        chosen: List[int] = []
        seen_r = set()
        used_gids = set()
        safety = 0
        while len(chosen) < sib_quota and len(used_gids) < len(cg_arr) and safety < 48:
            safety += 1
            gid = int(rng.choice(cg_arr, p=gw_arr))
            if gid in used_gids:
                continue
            used_gids.add(gid)
            gr = group_rows[gid]
            ys_g = train_y[gr]
            hard_loc = np.where(hard_mask[gr])[0]
            if len(hard_loc) == 0:
                continue
            wanted_c = set(int(ys_g[i]) for i in hard_loc) | set(int(row_rivals[gr[i]]) for i in hard_loc)
            keep = [int(r) for r, yc in zip(gr, ys_g) if int(yc) in wanted_c and int(r) not in seen_r]
            if len(keep) == 1 and len(gr) >= 2:
                r_only = keep[0]
                y_only = int(train_y[r_only])
                others = [int(r) for r in gr if int(r) != r_only and int(r) not in seen_r]
                if others:
                    keep.append(max(others, key=lambda ro: float(W_pair[y_only, int(train_y[ro])]) - 0.5 * float(row_margins[ro])))
            for r in keep[: max(2, sib_quota - len(chosen))]:
                chosen.append(r)
                seen_r.add(r)

        safety = 0
        while len(chosen) < bs and len(ab_pairs) > 0 and safety < 64:
            safety += 1
            ca, cb = ab_pairs[int(rng.choice(len(ab_pairs), p=ab_probs))]
            ra = int(rng.choice(hard_by_cls[ca], p=hard_by_cls_p[ca]))
            pa = int(train_gid[ra])
            rb = -1
            for cand_b in reversed(list(impostor_ring[ca][cb])[-16:]):
                cb_i = int(cand_b)
                if eligible_mask[cb_i] and int(train_gid[cb_i]) != pa and cb_i not in seen_r:
                    rb = cb_i
                    break
            if rb < 0:
                for _ in range(4):
                    cb_i = int(rng.choice(hard_by_cls[cb], p=hard_by_cls_p[cb]))
                    if int(train_gid[cb_i]) != pa and cb_i not in seen_r:
                        rb = cb_i
                        break
            for r_add in (ra, rb):
                if r_add >= 0 and r_add not in seen_r and len(chosen) < bs:
                    chosen.append(r_add)
                    seen_r.add(r_add)
        if chosen:
            batches.append(np.asarray(chosen, dtype=np.int64))

    top_idx = np.argsort(-np.array([W_pair[a, b] for a, b in ab_pairs]))[:6]
    return batches, {
        "margin_threshold": round(tau, 4),
        "n_hard_rows_pool": n_hard,
        "pct_hard_rows_pool": round(100.0 * n_hard / float(max(int(np.sum(eligible_mask)), 1)), 2),
        "n_mined_batches": len(batches),
        "top6_confusion_weighted_pairs": {
            f"{SORTED_18_MODELS[ab_pairs[i][0]]} <-> {SORTED_18_MODELS[ab_pairs[i][1]]}": round(
                float(W_pair[ab_pairs[i][0], ab_pairs[i][1]]), 3
            )
            for i in top_idx
        },
    }


# =============================================================================
# 3. High-D Multi-Layer Oblique-FWL Mirror-PLDA + `r=24` Chernoff QDA + 28-Pair
# =============================================================================

def fit_openpool_two_factor_mirror_plda_view(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    p_inv_pool: np.ndarray,
    n_classes: int = 18,
    alpha_shrink: float = 0.14,
    beta_prompt: float = 2.4,
    d_white: int = 48,
) -> Dict[str, np.ndarray]:
    Xp = spow75_l2_rows(X_pool).astype(np.float64)
    _, D = Xp.shape
    mu_0 = np.mean(Xp, axis=0, keepdims=True)
    Xc = Xp - mu_0

    p_cnt = np.bincount(p_inv_pool)
    n_pg = len(p_cnt)
    p_sum = np.zeros((n_pg, D), dtype=np.float64)
    np.add.at(p_sum, p_inv_pool, Xc)
    p_mean = p_sum / np.maximum(p_cnt[:, None], 1.0)

    multi_m = p_cnt[p_inv_pool] >= 2
    p_inv_w = p_inv_pool[multi_m]
    Xw = Xc[multi_m] - p_mean[p_inv_w]
    yw = y_pool[multi_m]

    mu_cls = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mc = yw == c
        if np.any(mc):
            mu_cls[c] = np.mean(Xw[mc], axis=0)
    mu_cls -= np.mean(mu_cls, axis=0, keepdims=True)

    # Exact within-subset FWL residual: E_i = (X_i - X_bar_g) - (mu_{y_i} - mu_bar_{S_g})
    mu_sum_p = np.zeros((n_pg, D), dtype=np.float64)
    np.add.at(mu_sum_p, p_inv_pool, mu_cls[y_pool])
    mu_bar_p = mu_sum_p / np.maximum(p_cnt[:, None], 1.0)
    res_e = Xw - (mu_cls[yw] - mu_bar_p[p_inv_w])
    dof_scale = float(len(Xw)) / float(max(len(Xw) - int(np.sum(p_cnt >= 2)), 1))
    S_E = ((res_e.T @ res_e) / float(max(len(Xw), 1))) * dof_scale
    tr_e = max(float(np.trace(S_E)) / float(D), 1e-5)
    Sigma_E = (1.0 - float(alpha_shrink)) * S_E + (float(alpha_shrink) * tr_e + 1e-5) * np.eye(D, dtype=np.float64)

    res_all = Xc - mu_cls[y_pool]
    u_sum = np.zeros((n_pg, D), dtype=np.float64)
    np.add.at(u_sum, p_inv_pool, res_all)
    dense_p = p_cnt >= 4
    if int(np.sum(dense_p)) >= 16:
        U_p = u_sum[dense_p] / p_cnt[dense_p, None]
        mean_inv_m = float(np.mean(1.0 / p_cnt[dense_p]))
        S_P_raw = (U_p.T @ U_p) / float(len(U_p)) - mean_inv_m * S_E
        evals, evecs = eigh(0.5 * (S_P_raw + S_P_raw.T))
        Sigma_P = (evecs * np.maximum(evals, 0.0)[None, :]) @ evecs.T
    else:
        Sigma_P = np.zeros((D, D), dtype=np.float64)

    Sigma_marg = Sigma_E + float(beta_prompt) * Sigma_P + (0.02 * tr_e) * np.eye(D, dtype=np.float64)
    W = solve(Sigma_marg, mu_cls.T, assume_a="pos")
    b = -0.5 * np.sum(mu_cls.T * W, axis=0)

    # Sequential rank-revealing SVD orthogonalization (`#BHM-G5`): 0 nullspace noise!
    # 1. Exact rank-17 `Sigma_marg^{-1} mu_cls` axes
    w_nrm = np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
    U1, s1, _ = np.linalg.svd(W / w_nrm, full_matrices=False)
    k1 = int(np.sum(s1 > 1e-5 * max(float(s1[0]), 1e-12)))
    Q_parts: List[np.ndarray] = [U1[:, :k1]] if k1 > 0 else []
    Q_cur = Q_parts[0] if Q_parts else np.zeros((D, 0), dtype=np.float64)

    # 2. Exact oblique `Sigma_E^{-1}` intra-clade pair axes orthogonal to Q_cur
    if n_classes >= 18 and D > 18:
        pair_diffs = np.column_stack([mu_cls[ca] - mu_cls[cb] for ca, cb in INTRA_28_PAIRS])
        W_pairs28 = solve(Sigma_E, pair_diffs, assume_a="pos")
        Wp = W_pairs28 - Q_cur @ (Q_cur.T @ W_pairs28) if Q_cur.shape[1] > 0 else W_pairs28
        wp_nrm = np.linalg.norm(Wp, axis=0)
        keep_p = wp_nrm > 1e-6
        if np.any(keep_p):
            U2, s2, _ = np.linalg.svd(Wp[:, keep_p] / wp_nrm[keep_p][None, :], full_matrices=False)
            k2 = int(np.sum(s2 > 1e-5 * max(float(s2[0]), 1e-12)))
            if k2 > 0:
                Q_cur = np.hstack([Q_cur, U2[:, :k2]]) if Q_cur.shape[1] > 0 else U2[:, :k2]

    # 3. Top residual eigenvectors of `S_E` orthogonal to Q_cur up to `min(d_white, D)`
    k_target = min(int(d_white), D)
    need_r = max(0, k_target - Q_cur.shape[1])
    if need_r > 0:
        k_resid = min(max(int(d_white), 28), D)
        _, e_res = eigh(0.5 * (S_E + S_E.T))
        E_top = e_res[:, -k_resid:][:, ::-1]
        Ep = E_top - Q_cur @ (Q_cur.T @ E_top) if Q_cur.shape[1] > 0 else E_top
        ep_nrm = np.linalg.norm(Ep, axis=0)
        keep_e = ep_nrm > 1e-6
        if np.any(keep_e):
            U3, s3, _ = np.linalg.svd(Ep[:, keep_e] / ep_nrm[keep_e][None, :], full_matrices=False)
            k3 = min(need_r, int(np.sum(s3 > 1e-5 * max(float(s3[0]), 1e-12))))
            if k3 > 0:
                Q_cur = np.hstack([Q_cur, U3[:, :k3]]) if Q_cur.shape[1] > 0 else U3[:, :k3]

    Q_b = Q_cur[:, :k_target]
    k_w = Q_b.shape[1]
    C_sub = Q_b.T @ Sigma_marg @ Q_b + 1e-6 * np.eye(k_w)
    L_c = cholesky(C_sub, lower=True)
    P_white = solve(L_c, Q_b.T, lower=True).T

    return {
        "mu_0": mu_0.astype(np.float32),
        "W": W.astype(np.float32),
        "b": b.astype(np.float32),
        "P_white": P_white.astype(np.float32),
    }


def predict_openpool_two_factor_view(pack: Dict[str, np.ndarray], X_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Xe = spow75_l2_rows(X_eval).astype(np.float64)
    Xc = Xe - pack["mu_0"].astype(np.float64)
    logits = Xc @ pack["W"].astype(np.float64) + pack["b"].astype(np.float64)[None, :]
    logits -= np.mean(logits, axis=-1, keepdims=True)
    z_w = Xc @ pack["P_white"].astype(np.float64)
    return logits.astype(np.float32), z_w.astype(np.float16)


def fit_r24_heteroscedastic_chernoff_qda(
    Z_pool: np.ndarray,
    y_pool: np.ndarray,
    r_dim: int = 24,
    shrink_cls: float = 0.28,
    n_classes: int = 18,
) -> Dict[str, np.ndarray]:
    """
    Fits an `r=24` Heteroscedastic Chernoff-Fisher QDA model on whitened multi-layer bidirectional
    role-pooled embeddings `Z_pool` (`0` `train.csv` rows! `|G| == 1` exact row-independent scoring!).
    """
    Zp = np.asarray(Z_pool, dtype=np.float64)
    mu_g = np.mean(Zp, axis=0, keepdims=True)
    Zc = Zp - mu_g
    D = Zc.shape[1]

    # Top-r discriminative Fisher subspace
    mu_c_full = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mc = y_pool == c
        if np.any(mc):
            mu_c_full[c] = np.mean(Zc[mc], axis=0)
    S_B = (mu_c_full.T @ mu_c_full) / float(n_classes)
    S_W = ((Zc - mu_c_full[y_pool]).T @ (Zc - mu_c_full[y_pool])) / float(max(len(Zc), 1))
    tr_w = max(float(np.trace(S_W)) / float(D), 1e-5)
    S_W_reg = 0.90 * S_W + (0.10 * tr_w + 1e-5) * np.eye(D, dtype=np.float64)

    evals, evecs = eigh(S_B, S_W_reg)
    r_eff = min(int(r_dim), D)
    P_r = evecs[:, -r_eff:][:, ::-1]  # (D, r_eff)
    Zr = Zc @ P_r

    Sigma_pool_r = (Zr.T @ Zr) / float(max(len(Zr), 1))
    tr_r = max(float(np.trace(Sigma_pool_r)) / float(r_eff), 1e-5)
    Sigma_pool_r = 0.92 * Sigma_pool_r + (0.08 * tr_r + 1e-5) * np.eye(r_eff, dtype=np.float64)

    mu_r = np.zeros((n_classes, r_eff), dtype=np.float64)
    prec_r = np.zeros((n_classes, r_eff, r_eff), dtype=np.float64)
    logdet_r = np.zeros(n_classes, dtype=np.float64)

    for c in range(n_classes):
        mc = y_pool == c
        if int(np.sum(mc)) >= r_eff + 4:
            mu_r[c] = np.mean(Zr[mc], axis=0)
            rc_mat = Zr[mc] - mu_r[c]
            Sc = (rc_mat.T @ rc_mat) / float(len(rc_mat))
            S_reg = (1.0 - shrink_cls) * Sc + shrink_cls * Sigma_pool_r + 1e-5 * np.eye(r_eff)
        else:
            if np.any(mc):
                mu_r[c] = np.mean(Zr[mc], axis=0)
            S_reg = Sigma_pool_r
        L_c = cholesky(S_reg, lower=True)
        logdet_r[c] = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L_c), 1e-8))))
        L_inv = solve(L_c, np.eye(r_eff, dtype=np.float64), lower=True)
        prec_r[c] = L_inv.T @ L_inv

    return {
        "mu_g": mu_g.astype(np.float32),
        "P_r": P_r.astype(np.float32),
        "mu_r": mu_r.astype(np.float32),
        "prec_r": prec_r.astype(np.float32),
        "logdet_r": logdet_r.astype(np.float32),
    }


def predict_r24_chernoff_qda(qda_pack: Dict[str, np.ndarray], Z_eval: np.ndarray) -> np.ndarray:
    Zr = (np.asarray(Z_eval, dtype=np.float64) - qda_pack["mu_g"].astype(np.float64)) @ qda_pack["P_r"].astype(np.float64)
    mu_r = qda_pack["mu_r"].astype(np.float64)
    prec_r = qda_pack["prec_r"].astype(np.float64)
    logdet_r = qda_pack["logdet_r"].astype(np.float64)
    n_cls = mu_r.shape[0]
    out = np.empty((len(Zr), n_cls), dtype=np.float64)
    for c in range(n_cls):
        diff = Zr - mu_r[c][None, :]
        maha = np.sum((diff @ prec_r[c]) * diff, axis=1)
        out[:, c] = -0.5 * (maha + logdet_r[c])
    out -= np.mean(out, axis=-1, keepdims=True)
    return out.astype(np.float32)


def fit_openpool_multiview_chernoff_and_28pairs(
    views_pool: Sequence[np.ndarray],
    S_neural_pool: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    views_comp: Sequence[np.ndarray],
    S_neural_comp: np.ndarray,
    S_neural_pool_pregrad: Optional[np.ndarray] = None,
    n_classes: int = 18,
) -> Dict[str, Any]:
    """
    Fits 6-view Two-Factor Oblique-FWL Mirror-PLDA + `r=24` Heteroscedastic Chernoff QDA +
    Post-Round-3 `#BH-4.2`-Clean Neural Calibration + 28-Pair Dual-Gram Clade Fisher (`0` `train.csv`!).
    """
    _, p_inv, p_cnt = np.unique(np.asarray(p_pool, dtype=object), return_inverse=True, return_counts=True)
    n_views = len(views_pool)
    n_pool = len(y_pool)
    n_comp = len(S_neural_comp)

    folds = make_prompt_disjoint_kfolds(p_inv, n_splits=min(5, max(2, len(p_cnt))))
    oof_views = np.zeros((n_views, n_pool, n_classes), dtype=np.float64)
    oof_neu_debiased = np.zeros((n_pool, n_classes), dtype=np.float64)
    oof_chernoff = np.zeros((n_pool, n_classes), dtype=np.float64)
    oof_crossview = np.zeros((n_pool, n_classes), dtype=np.float64)

    S_neu_p_raw = S_neural_pool.astype(np.float64) - np.mean(S_neural_pool.astype(np.float64), axis=-1, keepdims=True)
    S_neu_c_raw = S_neural_comp.astype(np.float64) - np.mean(S_neural_comp.astype(np.float64), axis=-1, keepdims=True)

    def _fit_temp_and_bias(S_tr: np.ndarray, y_tr_f: np.ndarray) -> Tuple[float, np.ndarray]:
        def _obj(prm: np.ndarray) -> float:
            sc = float(prm[0])
            bi = prm[1:] - np.mean(prm[1:])
            lp = log_softmax(sc * S_tr + bi[None, :], axis=-1)
            return -float(np.mean(lp[np.arange(len(y_tr_f)), y_tr_f])) + 2e-3 * float(np.sum(bi * bi))

        p0 = np.zeros(1 + n_classes, dtype=np.float64)
        p0[0] = 1.0
        r_b = minimize(_obj, p0, method="L-BFGS-B", bounds=[(0.15, 6.0)] + [(-2.0, 2.0)] * n_classes, options={"maxiter": 120})
        return float(r_b.x[0]), (r_b.x[1:] - np.mean(r_b.x[1:])).astype(np.float64)

    sc_cap = 6.0
    if S_neural_pool_pregrad is not None and len(S_neural_pool_pregrad) == n_pool:
        S_pre_raw = S_neural_pool_pregrad.astype(np.float64) - np.mean(
            S_neural_pool_pregrad.astype(np.float64), axis=-1, keepdims=True
        )
        sc_pre, _ = _fit_temp_and_bias(S_pre_raw, y_pool)
        rms_pre = max(float(np.sqrt(np.mean(S_pre_raw * S_pre_raw))), 1e-4)
        rms_post = max(float(np.sqrt(np.mean(S_neu_p_raw * S_neu_p_raw))), 1e-4)
        sc_cap = max(0.25, min(6.0, 1.15 * sc_pre * (rms_pre / rms_post)))

    def _fit_bias_given_scale(S_tr: np.ndarray, y_tr_f: np.ndarray, sc_fixed: float) -> np.ndarray:
        def _b_obj(bi_raw: np.ndarray) -> float:
            bi_c = bi_raw - np.mean(bi_raw)
            lp = log_softmax(sc_fixed * S_tr + bi_c[None, :], axis=-1)
            return -float(np.mean(lp[np.arange(len(y_tr_f)), y_tr_f])) + 2e-3 * float(np.sum(bi_c * bi_c))

        rb = minimize(_b_obj, np.zeros(n_classes, dtype=np.float64), method="L-BFGS-B", bounds=[(-2.0, 2.0)] * n_classes)
        return (rb.x - np.mean(rb.x)).astype(np.float64)

    for itr, iva in folds:
        _, p_inv_tr = np.unique(p_inv[itr], return_inverse=True)
        sc_f, bi_f = _fit_temp_and_bias(S_neu_p_raw[itr], y_pool[itr])
        if sc_f > sc_cap:
            sc_f = sc_cap
            bi_f = _fit_bias_given_scale(S_neu_p_raw[itr], y_pool[itr], sc_f)
        oof_neu_debiased[iva] = sc_f * S_neu_p_raw[iva] + bi_f[None, :]
        zw_tr_l, zw_va_l = [], []
        for vi in range(n_views):
            pk_f = fit_openpool_two_factor_mirror_plda_view(views_pool[vi][itr], y_pool[itr], p_inv_tr, n_classes=n_classes)
            _, zw_t = predict_openpool_two_factor_view(pk_f, views_pool[vi][itr])
            lv_v, zw_v = predict_openpool_two_factor_view(pk_f, views_pool[vi][iva])
            oof_views[vi, iva] = lv_v.astype(np.float64)
            zw_tr_l.append(zw_t.astype(np.float32))
            zw_va_l.append(zw_v.astype(np.float32))
        Z_tr_cat = np.hstack(zw_tr_l)
        Z_va_cat = np.hstack(zw_va_l)
        qda_f = fit_r24_heteroscedastic_chernoff_qda(Z_tr_cat, y_pool[itr], r_dim=24, n_classes=n_classes)
        oof_chernoff[iva] = predict_r24_chernoff_qda(qda_f, Z_va_cat).astype(np.float64)
        cv_f = fit_openpool_two_factor_mirror_plda_view(Z_tr_cat, y_pool[itr], p_inv_tr, n_classes=n_classes, d_white=48)
        lv_cv_f, _ = predict_openpool_two_factor_view(cv_f, Z_va_cat)
        oof_crossview[iva] = lv_cv_f.astype(np.float64)

    sc_full, bi_full = _fit_temp_and_bias(S_neu_p_raw, y_pool)
    if sc_full > sc_cap:
        sc_full = sc_cap
        bi_full = _fit_bias_given_scale(S_neu_p_raw, y_pool, sc_full)
    S_neu_c_cal = sc_full * S_neu_c_raw + bi_full[None, :]

    comp_views_logits = np.zeros((n_views, n_comp, n_classes), dtype=np.float64)
    z_white_pool_parts: List[np.ndarray] = []
    z_white_comp_parts: List[np.ndarray] = []
    pk_full_list: List[Dict[str, np.ndarray]] = []
    for vi in range(n_views):
        pk_full = fit_openpool_two_factor_mirror_plda_view(views_pool[vi], y_pool, p_inv, n_classes=n_classes)
        pk_full_list.append(pk_full)
        _, zw_p = predict_openpool_two_factor_view(pk_full, views_pool[vi])
        lv_c, zw_c = predict_openpool_two_factor_view(pk_full, views_comp[vi])
        comp_views_logits[vi] = lv_c.astype(np.float64)
        z_white_pool_parts.append(zw_p)
        z_white_comp_parts.append(zw_c)
    Z_white_pool = np.hstack(z_white_pool_parts)
    Z_white_comp = np.hstack(z_white_comp_parts)

    qda_full = fit_r24_heteroscedastic_chernoff_qda(Z_white_pool.astype(np.float32), y_pool, r_dim=24, n_classes=n_classes)
    S_chernoff_comp = predict_r24_chernoff_qda(qda_full, Z_white_comp.astype(np.float32)).astype(np.float64)
    cv_full = fit_openpool_two_factor_mirror_plda_view(
        Z_white_pool.astype(np.float32), y_pool, p_inv, n_classes=n_classes, d_white=48
    )
    S_crossview_comp_f32, _ = predict_openpool_two_factor_view(cv_full, Z_white_comp.astype(np.float32))
    S_crossview_comp = S_crossview_comp_f32.astype(np.float64)

    # Fuse Neural + Joint Cross-View Mirror-PLDA + r=24 Chernoff QDA + all Mirror-PLDA views
    # A5.2 FIX: Normalize BOTH OOF and competition/eval streams strictly by frozen head_fit-only `rms_oof`!
    stack_oof = [oof_neu_debiased, oof_crossview, oof_chernoff] + [oof_views[vi] for vi in range(n_views)]
    stack_comp = [S_neu_c_cal, S_crossview_comp, S_chernoff_comp] + [comp_views_logits[vi] for vi in range(n_views)]
    M_streams = len(stack_oof)

    rms_oof = np.array([max(float(np.sqrt(np.mean(s * s))), 1e-4) for s in stack_oof], dtype=np.float64)
    norm_oof = [s / r for s, r in zip(stack_oof, rms_oof)]
    norm_comp = [s / r for s, r in zip(stack_comp, rms_oof)]

    def _nll_obj(w_pos: np.ndarray) -> float:
        comb = sum(w_pos[m] * norm_oof[m] for m in range(M_streams))
        lp = log_softmax(comb, axis=-1)
        return -float(np.mean(lp[np.arange(n_pool), y_pool])) + 1e-3 * float(np.sum((w_pos - 0.35) ** 2))

    res = minimize(
        _nll_obj,
        np.array([1.4, 0.7, 0.5] + [0.35] * n_views, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 8.0)] * M_streams,
        options={"maxiter": 160},
    )
    w_hat = res.x.astype(np.float64)

    w_plda = np.maximum(w_hat[3:], 1e-3)
    oof_plda = sum(w_plda[vi] * norm_oof[3 + vi] for vi in range(n_views))
    comp_plda = sum(w_plda[vi] * norm_comp[3 + vi] for vi in range(n_views))
    oof_fused = sum(w_hat[m] * norm_oof[m] for m in range(M_streams))
    comp_fused = sum(w_hat[m] * norm_comp[m] for m in range(M_streams))
    oof_fused -= np.mean(oof_fused, axis=-1, keepdims=True)
    comp_fused -= np.mean(comp_fused, axis=-1, keepdims=True)

    # 28-Pair Open-Pool Uncentered Dual-Gram Paired-Difference Fisher (with primal export for offline replay!)
    by_pg: List[Dict[int, int]] = [dict() for _ in range(len(p_cnt))]
    for ri in range(n_pool):
        by_pg[int(p_inv[ri])][int(y_pool[ri])] = ri
    norm_vp = [spow75_l2_rows(v) for v in views_pool]
    norm_vc = [spow75_l2_rows(v) for v in views_comp]
    n_p28 = len(INTRA_28_PAIRS)
    P_comp_28 = np.zeros((n_comp, n_p28), dtype=np.float32)
    W_pair28_views = [np.zeros((norm_vp[vi].shape[1], n_p28), dtype=np.float32) for vi in range(n_views)]
    rms_pair28 = np.ones(n_p28, dtype=np.float32)
    pair28_fallback_std = np.zeros(n_p28, dtype=np.float32)

    for kp, (ca, cb) in enumerate(INTRA_28_PAIRS):
        ia_l = [cm[ca] for cm in by_pg if ca in cm and cb in cm]
        ib_l = [cm[cb] for cm in by_pg if ca in cm and cb in cm]
        n_ab = len(ia_l)
        if n_ab < 24:
            fb_std = max(float(np.std(oof_fused[:, ca] - oof_fused[:, cb])), 1e-4)
            pair28_fallback_std[kp] = np.float32(fb_std)
            df_u = comp_fused[:, ca] - comp_fused[:, cb]
            P_comp_28[:, kp] = (df_u / fb_std).astype(np.float32)
            continue
        ia_a, ib_a = np.asarray(ia_l, dtype=np.int64), np.asarray(ib_l, dtype=np.int64)
        G_ab = np.zeros((n_ab, n_ab), dtype=np.float64)
        for vi in range(n_views):
            Dv = norm_vp[vi][ia_a] - norm_vp[vi][ib_a]
            G_ab += (Dv @ Dv.T).astype(np.float64)
        tr_g = max(float(np.trace(G_ab)) / float(n_ab), 1e-5)
        alpha_d = solve(G_ab + (float(n_ab) * 0.24 * tr_g) * np.eye(n_ab), np.ones(n_ab), assume_a="pos")
        rms_ab = max(float(np.sqrt(np.mean((G_ab @ alpha_d) ** 2))), 1e-6)
        rms_pair28[kp] = np.float32(rms_ab)
        al32 = alpha_d.astype(np.float32)
        proj_c = np.zeros(n_comp, dtype=np.float64)
        for vi in range(n_views):
            wv = (norm_vp[vi][ia_a] - norm_vp[vi][ib_a]).T @ al32
            W_pair28_views[vi][:, kp] = wv.astype(np.float32)
            proj_c += (norm_vc[vi] @ wv).astype(np.float64)
        P_comp_28[:, kp] = (proj_c / rms_ab).astype(np.float32)

    offline_head_pack: Dict[str, np.ndarray] = {
        "n_views": np.asarray(n_views, dtype=np.int64),
        "n_classes": np.asarray(n_classes, dtype=np.int64),
        "sc_full": np.asarray(sc_full, dtype=np.float64),
        "bi_full": bi_full.astype(np.float64),
        "rms_oof": rms_oof.astype(np.float64),
        "w_hat": w_hat.astype(np.float64),
        "rms_pair28": rms_pair28.astype(np.float32),
        "pair28_fallback_std": pair28_fallback_std.astype(np.float32),
        "cv_mu_0": cv_full["mu_0"],
        "cv_W": cv_full["W"],
        "cv_b": cv_full["b"],
        "cv_P_white": cv_full["P_white"],
        "qda_mu_g": qda_full["mu_g"],
        "qda_P_r": qda_full["P_r"],
        "qda_mu_r": qda_full["mu_r"],
        "qda_prec_r": qda_full["prec_r"],
        "qda_logdet_r": qda_full["logdet_r"],
    }
    for vi in range(n_views):
        offline_head_pack[f"v{vi}_mu_0"] = pk_full_list[vi]["mu_0"]
        offline_head_pack[f"v{vi}_W"] = pk_full_list[vi]["W"]
        offline_head_pack[f"v{vi}_b"] = pk_full_list[vi]["b"]
        offline_head_pack[f"v{vi}_P_white"] = pk_full_list[vi]["P_white"]
        offline_head_pack[f"W_pair28_v{vi}"] = W_pair28_views[vi]

    return {
        "oof_pool_fused": oof_fused.astype(np.float32),
        "comp_logits_fused": comp_fused.astype(np.float32),
        "comp_logits_neural": (S_neu_c_cal - np.mean(S_neu_c_cal, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_plda": (comp_plda - np.mean(comp_plda, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_crossview": (S_crossview_comp - np.mean(S_crossview_comp, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_chernoff_qda": (S_chernoff_comp - np.mean(S_chernoff_comp, axis=-1, keepdims=True)).astype(np.float32),
        "P_comp_28": P_comp_28,
        "Z_white_pool": Z_white_pool,
        "Z_white_comp": Z_white_comp,
        "offline_head_pack": offline_head_pack,
        "rms_oof": rms_oof.astype(np.float64),
        "stream_weights": [round(float(x), 4) for x in w_hat],
        "openpool_oof_fused_acc_pct": round(float(np.mean(oof_fused.argmax(axis=1) == y_pool)) * 100.0, 2),
        "openpool_oof_neural_acc_pct": round(float(np.mean(oof_neu_debiased.argmax(axis=1) == y_pool)) * 100.0, 2),
        "openpool_oof_crossview_acc_pct": round(float(np.mean(oof_crossview.argmax(axis=1) == y_pool)) * 100.0, 2),
        "openpool_oof_plda_acc_pct": round(float(np.mean(oof_plda.argmax(axis=1) == y_pool)) * 100.0, 2),
        "openpool_oof_chernoff_acc_pct": round(float(np.mean(oof_chernoff.argmax(axis=1) == y_pool)) * 100.0, 2),
    }


def predict_openpool_multiview_from_pack(
    pack: Dict[str, np.ndarray],
    views_eval: Sequence[np.ndarray],
    S_neural_eval: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Pure-NumPy offline inference replay from `openpool_multiview_head.npz` (`0` Open Pool rows required,
    strictly `head_fit`-frozen `rms_oof` -> 100% `A5.2`-free and `|G|==1` row-independent!).
    """
    n_views = int(np.asarray(pack["n_views"]).reshape(-1)[0])
    n_classes = int(np.asarray(pack["n_classes"]).reshape(-1)[0])
    assert len(views_eval) == n_views, f"Expected {n_views} views, got {len(views_eval)}"
    n_eval = len(S_neural_eval)

    sc_full = float(np.asarray(pack["sc_full"]).reshape(-1)[0])
    bi_full = np.asarray(pack["bi_full"], dtype=np.float64)
    rms_oof = np.asarray(pack["rms_oof"], dtype=np.float64)
    w_hat = np.asarray(pack["w_hat"], dtype=np.float64)

    S_neu_raw = S_neural_eval.astype(np.float64) - np.mean(S_neural_eval.astype(np.float64), axis=-1, keepdims=True)
    S_neu_cal = sc_full * S_neu_raw + bi_full[None, :]

    eval_views_logits = np.zeros((n_views, n_eval, n_classes), dtype=np.float64)
    z_parts: List[np.ndarray] = []
    for vi in range(n_views):
        pk_v = {
            "mu_0": pack[f"v{vi}_mu_0"],
            "W": pack[f"v{vi}_W"],
            "b": pack[f"v{vi}_b"],
            "P_white": pack[f"v{vi}_P_white"],
        }
        lv, zw = predict_openpool_two_factor_view(pk_v, views_eval[vi])
        eval_views_logits[vi] = lv.astype(np.float64)
        z_parts.append(zw)
    Z_white = np.hstack(z_parts)

    qda_pk = {
        "mu_g": pack["qda_mu_g"],
        "P_r": pack["qda_P_r"],
        "mu_r": pack["qda_mu_r"],
        "prec_r": pack["qda_prec_r"],
        "logdet_r": pack["qda_logdet_r"],
    }
    S_chernoff = predict_r24_chernoff_qda(qda_pk, Z_white.astype(np.float32)).astype(np.float64)
    cv_pk = {
        "mu_0": pack["cv_mu_0"],
        "W": pack["cv_W"],
        "b": pack["cv_b"],
        "P_white": pack["cv_P_white"],
    }
    S_crossview_f32, _ = predict_openpool_two_factor_view(cv_pk, Z_white.astype(np.float32))
    S_crossview = S_crossview_f32.astype(np.float64)

    stack_ev = [S_neu_cal, S_crossview, S_chernoff] + [eval_views_logits[vi] for vi in range(n_views)]
    norm_ev = [s / r for s, r in zip(stack_ev, rms_oof)]
    M_streams = len(stack_ev)
    w_plda = np.maximum(w_hat[3:], 1e-3)
    ev_plda = sum(w_plda[vi] * norm_ev[3 + vi] for vi in range(n_views))
    ev_fused = sum(w_hat[m] * norm_ev[m] for m in range(M_streams))
    ev_fused -= np.mean(ev_fused, axis=-1, keepdims=True)

    norm_ve = [spow75_l2_rows(v) for v in views_eval]
    rms_pair28 = np.asarray(pack["rms_pair28"], dtype=np.float64)
    fb_std = np.asarray(pack["pair28_fallback_std"], dtype=np.float64)
    n_p28 = len(INTRA_28_PAIRS)
    P_28 = np.zeros((n_eval, n_p28), dtype=np.float32)
    for kp, (ca, cb) in enumerate(INTRA_28_PAIRS):
        if fb_std[kp] > 0.0:
            P_28[:, kp] = ((ev_fused[:, ca] - ev_fused[:, cb]) / fb_std[kp]).astype(np.float32)
        else:
            proj = np.zeros(n_eval, dtype=np.float64)
            for vi in range(n_views):
                wv = np.asarray(pack[f"W_pair28_v{vi}"][:, kp], dtype=np.float32)
                proj += (norm_ve[vi] @ wv).astype(np.float64)
            P_28[:, kp] = (proj / max(rms_pair28[kp], 1e-6)).astype(np.float32)

    return {
        "comp_logits_fused": ev_fused.astype(np.float32),
        "comp_logits_neural": (S_neu_cal - np.mean(S_neu_cal, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_plda": (ev_plda - np.mean(ev_plda, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_crossview": (S_crossview - np.mean(S_crossview, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_chernoff_qda": (S_chernoff - np.mean(S_chernoff, axis=-1, keepdims=True)).astype(np.float32),
        "P_comp_28": P_28,
        "Z_white_comp": Z_white,
    }


def compute_reload_parity_metrics(
    ref_logits: np.ndarray,
    rel_logits: np.ndarray,
    ref_z: Optional[np.ndarray] = None,
    rel_z: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes strict reload parity metrics (`max_abs_diff < 1e-4` AND `min_row_cosine > 0.999`)."""
    a = np.asarray(ref_logits, dtype=np.float64)
    b = np.asarray(rel_logits, dtype=np.float64)
    max_diff = float(np.max(np.abs(a - b)))
    na = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    nb = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
    cos_rows = np.sum(a * b, axis=1) / (na * nb)
    min_cos = float(np.min(cos_rows))
    out = {
        "reload_parity_max_abs_diff": max_diff,
        "reload_parity_min_row_cosine": min_cos,
    }
    if ref_z is not None and rel_z is not None:
        za = np.asarray(ref_z, dtype=np.float64)
        zb = np.asarray(rel_z, dtype=np.float64)
        out["reload_z_max_abs_diff"] = float(np.max(np.abs(za - zb)))
        nza = np.maximum(np.linalg.norm(za, axis=1), 1e-12)
        nzb = np.maximum(np.linalg.norm(zb, axis=1), 1e-12)
        out["reload_z_min_row_cosine"] = float(np.min(np.sum(za * zb, axis=1) / (nza * nzb)))
    return out


# =============================================================================
# 4. PyTorch Multi-Layer Role-Pooled `-Large` Reader, LLRD & R-Drop Stage 2
# =============================================================================

if HAS_TORCH:

    class CrossBatchHardNegativeQueue:
        def __init__(self, d_emb: int, device: torch.device, capacity: int = 4096, n_classes: int = 18) -> None:
            self.capacity = int(capacity)
            self.Z_buf = torch.zeros((capacity, d_emb), dtype=torch.float32, device=device)
            self.Y_buf = torch.full((capacity,), -1, dtype=torch.long, device=device)
            self.P_buf = torch.full((capacity,), -1, dtype=torch.long, device=device)
            self.R_buf = torch.full((capacity,), -1, dtype=torch.long, device=device)
            self.ptr = 0
            self.filled = 0
            self.impostor_ring: List[List[Deque[int]]] = [
                [deque(maxlen=64) for _ in range(n_classes)] for _ in range(n_classes)
            ]

        @torch.no_grad()
        def enqueue_and_mine_impostors(
            self, z_det: torch.Tensor, y_t: torch.Tensor, p_t: torch.Tensor, r_t: torch.Tensor
        ) -> None:
            B = z_det.shape[0]
            if self.filled >= 64:
                Z_act = self.Z_buf[: self.filled]
                Y_act = self.Y_buf[: self.filled]
                P_act = self.P_buf[: self.filled]
                R_act = self.R_buf[: self.filled]
                sim = z_det.float() @ Z_act.transpose(0, 1)
                wrong_xp = (Y_act.unsqueeze(0) != y_t.unsqueeze(1)) & (P_act.unsqueeze(0) != p_t.unsqueeze(1))
                best_vals, best_j = sim.masked_fill(~wrong_xp, -2.0).max(dim=1)
                vals_np, y_np = best_vals.cpu().numpy(), y_t.cpu().numpy()
                yj_np, rj_np = Y_act[best_j].cpu().numpy(), R_act[best_j].cpu().numpy()
                for bi in range(B):
                    if vals_np[bi] > 0.25 and rj_np[bi] >= 0:
                        self.impostor_ring[int(y_np[bi])][int(yj_np[bi])].append(int(rj_np[bi]))

            if B >= self.capacity:
                self.Z_buf[:], self.Y_buf[:], self.P_buf[:], self.R_buf[:] = (
                    z_det[-self.capacity :].float(), y_t[-self.capacity :], p_t[-self.capacity :], r_t[-self.capacity :]
                )
                self.ptr, self.filled = 0, self.capacity
                return
            end = self.ptr + B
            if end <= self.capacity:
                self.Z_buf[self.ptr : end] = z_det.float()
                self.Y_buf[self.ptr : end] = y_t
                self.P_buf[self.ptr : end] = p_t
                self.R_buf[self.ptr : end] = r_t
            else:
                first = self.capacity - self.ptr
                self.Z_buf[self.ptr :] = z_det[:first].float()
                self.Y_buf[self.ptr :] = y_t[:first]
                self.P_buf[self.ptr :] = p_t[:first]
                self.R_buf[self.ptr :] = r_t[:first]
                rem = B - first
                self.Z_buf[:rem] = z_det[first:].float()
                self.Y_buf[:rem] = y_t[first:]
                self.P_buf[:rem] = p_t[first:]
                self.R_buf[:rem] = r_t[first:]
            self.ptr = end % self.capacity
            self.filled = min(self.capacity, self.filled + B)

        def xbm_hard_supcon_loss(
            self, z_norm: torch.Tensor, y_t: torch.Tensor, p_t: torch.Tensor, k_hard_neg: int = 24, temp_scale: float = 14.0
        ) -> Optional[torch.Tensor]:
            if self.filled < 64:
                return None
            Z_act, Y_act, P_act = self.Z_buf[: self.filled], self.Y_buf[: self.filled], self.P_buf[: self.filled]
            sim_q = float(temp_scale) * (z_norm.float() @ Z_act.transpose(0, 1))
            diff_p = P_act.unsqueeze(0) != p_t.unsqueeze(1)
            pos_m = (Y_act.unsqueeze(0) == y_t.unsqueeze(1)) & diff_p
            neg_m = (Y_act.unsqueeze(0) != y_t.unsqueeze(1)) & diff_p
            has_pos = pos_m.any(dim=1) & neg_m.any(dim=1)
            if not bool(has_pos.any()):
                return None
            k_eff = min(int(k_hard_neg), int(self.filled))
            hard_neg_top, _ = torch.topk(sim_q.masked_fill(~neg_m, -1.0e4), k=k_eff, dim=1)
            lse_hard_neg = torch.logsumexp(hard_neg_top, dim=1, keepdim=True)
            pos_f = pos_m.float()
            pos_mean = (sim_q.masked_fill(~pos_m, 0.0) * pos_f).sum(dim=1, keepdim=True) / torch.clamp(pos_f.sum(dim=1, keepdim=True), min=1.0)
            return (torch.logaddexp(pos_mean, lse_hard_neg) - pos_mean).squeeze(-1)[has_pos].mean()


    class MultiLayerRolePooledBidirectionalReader(nn.Module):
        """
        BERT-First `-Large` Multi-Layer (`L_{1/3}, L_{2/3}, L_{final}`) x 4-Role (`CLS+open32`, `func`, `punct`,
        `content`) Bidirectional Voice Reader with `5x` Multi-Sample Dropout (`p=0.15`) Cosine+Linear Head.
        100% row-independent forward pass (`|G| == 1` exact!).
        """

        def __init__(
            self,
            base_model: nn.Module,
            d_hidden: int,
            is_func_lut: np.ndarray,
            is_punct_lut: np.ndarray,
            n_classes: int = 18,
            d_emb: int = 768,
            n_msd: int = 5,
            pool_mode: str = "legacy_6view",
        ) -> None:
            super().__init__()
            self.base = base_model
            self.d_hidden = int(d_hidden)
            self.n_classes = int(n_classes)
            self.d_emb = int(d_emb)
            self.pool_mode = str(pool_mode)
            self.n_views = 16 if self.pool_mode == "multilayer_roles" else 6
            self.register_buffer("is_func_lut", torch.as_tensor(is_func_lut, dtype=torch.bool))
            self.register_buffer("is_punct_lut", torch.as_tensor(is_punct_lut, dtype=torch.bool))

            self.attn_gate = nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Linear(d_hidden, 128),
                nn.Tanh(),
                nn.Linear(128, 1),
            )
            in_dim = 4 * d_hidden  # 4,096-D for -Large!
            self.proj = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(0.15),
                nn.Linear(in_dim, d_emb),
                nn.GELU(),
                nn.LayerNorm(d_emb),
            )
            self.msd_drops = nn.ModuleList([nn.Dropout(0.15) for _ in range(int(n_msd))])
            self.head_cos = nn.Linear(d_emb, n_classes, bias=False)
            self.head_lin = nn.Linear(d_emb, n_classes, bias=True)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

        def _masked_mean(self, H: torch.Tensor, m: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
            mf = m.unsqueeze(-1).float()
            cnt = mf.sum(dim=1)
            raw = (H * mf).sum(dim=1) / torch.clamp(cnt, min=1.0)
            return torch.where(cnt > 0.5, raw, fallback)

        def extract_views_and_logits(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
            out = self.base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            hs = out.hidden_states
            n_l = len(hs) - 1
            h_early = hs[max(1, n_l // 3)].float()
            h_mid = hs[max(2, (2 * n_l) // 3)].float()
            h_last = hs[-1].float()

            _, T, _ = h_last.shape
            pos = torch.arange(T, device=h_last.device).unsqueeze(0)
            lens = attention_mask.sum(dim=1, keepdim=True)
            has_inner = lens >= 4
            content_all = torch.where(has_inner, (attention_mask == 1) & (pos >= 1) & (pos < lens - 1), attention_mask == 1)
            ca_f = content_all.unsqueeze(-1).float()
            den_all = torch.clamp(ca_f.sum(dim=1), min=1.0)

            base_e = (h_early * ca_f).sum(dim=1) / den_all
            base_m = (h_mid * ca_f).sum(dim=1) / den_all
            base_l = (h_last * ca_f).sum(dim=1) / den_all

            ids_safe = torch.clamp(input_ids, 0, self.is_func_lut.shape[0] - 1)
            func_m = content_all & self.is_func_lut[ids_safe]
            punct_m = content_all & self.is_punct_lut[ids_safe]
            lex_m = content_all & (~func_m) & (~punct_m)

            open_m = torch.where(has_inner, content_all & (pos <= 32), attention_mask == 1)
            v_cls_open = 0.5 * h_last[:, 0, :] + 0.5 * self._masked_mean(h_last, open_m, base_l)

            v_func = (
                0.35 * self._masked_mean(h_early, func_m, base_e)
                + 0.35 * self._masked_mean(h_mid, func_m, base_m)
                + 0.30 * self._masked_mean(h_last, func_m, base_l)
            )
            v_punct = (
                0.35 * self._masked_mean(h_early, punct_m, base_e)
                + 0.35 * self._masked_mean(h_mid, punct_m, base_m)
                + 0.30 * self._masked_mean(h_last, punct_m, base_l)
            )

            sal_logits = self.attn_gate(h_last.to(self.head_cos.weight.dtype)).float().squeeze(-1)
            sal_m = torch.where(lex_m.any(dim=1, keepdim=True), lex_m, content_all)
            sal_w = torch.softmax(sal_logits.masked_fill(~sal_m, -1.0e4), dim=-1).unsqueeze(-1)
            attn_lex = (h_last * sal_w).sum(dim=1)
            v_content = (
                0.25 * self._masked_mean(h_early, lex_m, base_e)
                + 0.35 * self._masked_mean(h_mid, lex_m, base_m)
                + 0.40 * attn_lex
            )

            close_st = torch.clamp(lens - 1 - 32, min=1)
            close_m = torch.where(has_inner, content_all & (pos >= close_st), attention_mask == 1)
            v_close32 = self._masked_mean(h_last, close_m, base_l)

            cat_4 = torch.cat([v_cls_open, v_func, v_punct, v_content], dim=-1).to(self.head_cos.weight.dtype)
            h_proj = self.proj(cat_4)
            z_norm = F.normalize(h_proj.float(), p=2, dim=-1)
            scale = torch.clamp(self.logit_scale.exp(), min=3.0, max=32.0)
            w_cos = F.normalize(self.head_cos.weight.float(), p=2, dim=-1)

            # 5x Multi-Sample Dropout head averaging
            s_accum = torch.zeros((input_ids.shape[0], self.n_classes), dtype=torch.float32, device=input_ids.device)
            for dp in self.msd_drops:
                hd = dp(h_proj)
                zd = F.normalize(hd.float(), p=2, dim=-1)
                s_accum = s_accum + scale * F.linear(zd, w_cos) + 0.35 * self.head_lin(hd).float()
            s_unary = s_accum / float(len(self.msd_drops))
            s_unary = s_unary - s_unary.mean(dim=-1, keepdim=True)
            if self.pool_mode == "multilayer_roles":
                views_16: List[torch.Tensor] = []
                for H_l, b_l in ((h_early, base_e), (h_mid, base_m), (h_last, base_l)):
                    views_16.append(self._masked_mean(H_l, open_m, b_l))
                    views_16.append(self._masked_mean(H_l, close_m, b_l))
                    views_16.append(self._masked_mean(H_l, func_m, b_l))
                    views_16.append(self._masked_mean(H_l, punct_m, b_l))
                    views_16.append(self._masked_mean(H_l, lex_m, b_l))
                views_16.append(z_norm)
                return s_unary, z_norm, tuple(views_16)
            return s_unary, z_norm, (v_cls_open, v_func, v_punct, v_content, v_close32, z_norm)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            s_unary, z_norm, _ = self.extract_views_and_logits(input_ids, attention_mask)
            return s_unary, z_norm


    def build_llrd_param_groups(
        model: nn.Module,
        lr_top: float,
        llrd: float = 0.90,
        weight_decay: float = 0.02,
        head_lr_mult: float = 5.0,
    ) -> List[Dict[str, Any]]:
        """
        Builds Layer-Wise Learning Rate Decay (`LLRD = 0.90`) parameter groups across DeBERTa-v3-large,
        ModernBERT-large, and RoBERTa-large (`lr(l) = lr_top * llrd^(n_layers - 1 - l)`).
        """
        layer_re = re.compile(r"\.(?:layer|layers)\.(\d+)\.")
        max_l = 0
        for nm, _ in model.named_parameters():
            m = layer_re.search(nm)
            if m:
                max_l = max(max_l, int(m.group(1)))
        n_layers = max_l + 1

        buckets: Dict[Tuple[float, float], List[torch.nn.Parameter]] = defaultdict(list)
        for nm, prm in model.named_parameters():
            if not prm.requires_grad:
                continue
            nm_low = nm.lower()
            if "pooler." in nm_low:
                prm.requires_grad_(False)
                continue
            is_nd = any(nd in nm_low for nd in ("bias", "layernorm", "layer_norm", "norm"))
            wd = 0.0 if is_nd else float(weight_decay)
            if not nm.startswith("base."):
                lr_p = float(lr_top) * float(head_lr_mult)
            else:
                m = layer_re.search(nm)
                if m:
                    depth = (n_layers - 1) - int(m.group(1))
                    lr_p = float(lr_top) * (float(llrd) ** depth)
                elif "final_norm" in nm_low or "encoder.layernorm" in nm_low or "encoder.layer_norm" in nm_low:
                    lr_p = float(lr_top)
                elif "rel_embeddings" in nm_low:
                    lr_p = float(lr_top) * (float(llrd) ** (n_layers // 2))
                else:
                    lr_p = float(lr_top) * (float(llrd) ** n_layers)
            buckets[(round(lr_p, 10), wd)].append(prm)

        return [{"params": ps, "lr": lr_v, "weight_decay": wd_v} for (lr_v, wd_v), ps in buckets.items()]


    def compute_rdrop_kl_loss(s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Symmetric R-Drop KL divergence `0.5 * (KL(p1 || p2) + KL(p2 || p1))`."""
        lp1 = F.log_softmax(s1.float(), dim=-1)
        lp2 = F.log_softmax(s2.float(), dim=-1)
        p1 = lp1.exp()
        p2 = lp2.exp()
        kl12 = F.kl_div(lp2, p1, reduction="batchmean")
        kl21 = F.kl_div(lp1, p2, reduction="batchmean")
        return 0.5 * (kl12 + kl21)


    def compute_vectorized_voice_and_hardneg_loss(
        s_unary: torch.Tensor,
        z_norm: torch.Tensor,
        y_batch: torch.Tensor,
        p_batch: torch.Tensor,
        q1_mask: torch.Tensor,
        W_pair_gpu: torch.Tensor,
        prior_ema: torch.Tensor,
        xbm_queue: Optional[CrossBatchHardNegativeQueue] = None,
        focal_gamma: float = 0.0,
        prior_adj_tau: float = 0.0,
        label_smoothing: float = 0.015,
        loss_mode: str = "hybrid",
    ) -> torch.Tensor:
        B = y_batch.shape[0]
        rows = torch.arange(B, device=s_unary.device)
        if str(loss_mode) == "ce":
            return F.cross_entropy(s_unary, y_batch, label_smoothing=float(label_smoothing))
        w_row = torch.where(q1_mask, 1.25, 1.00)

        if prior_adj_tau > 0.0:
            log_pi = torch.log(torch.clamp(prior_ema, min=1e-4))
            log_pi = log_pi - log_pi.mean()
            s_for_ce = s_unary + float(prior_adj_tau) * log_pi.unsqueeze(0)
        else:
            s_for_ce = s_unary

        ce_vec = F.cross_entropy(
            s_for_ce, y_batch, reduction="none", label_smoothing=float(label_smoothing if focal_gamma <= 0.0 else 0.02)
        )
        if focal_gamma > 0.0:
            p_true = torch.softmax(s_for_ce.detach(), dim=-1)[rows, y_batch]
            w_eff = w_row * torch.pow(torch.clamp(1.0 - p_true, min=0.05), float(focal_gamma))
        else:
            w_eff = w_row
        l_ce = (ce_vec * w_eff).sum() / torch.clamp(w_eff.sum(), min=1e-6)

        s_true = s_unary[rows, y_batch]
        d_mat = s_true.unsqueeze(1) - s_unary[:, y_batch]
        M_swap = 0.5 * (d_mat + d_mat.transpose(0, 1))
        triu_m = torch.triu(torch.ones((B, B), dtype=torch.bool, device=s_unary.device), diagonal=1)
        valid_pairs = triu_m & (p_batch.unsqueeze(1) == p_batch.unsqueeze(0)) & (y_batch.unsqueeze(1) != y_batch.unsqueeze(0))

        if bool(valid_pairs.any()):
            m_vals = M_swap[valid_pairs]
            w_pairs = W_pair_gpu[y_batch.unsqueeze(1), y_batch.unsqueeze(0)][valid_pairs]
            raw_sp = F.softplus(-m_vals + 0.35)
            if focal_gamma > 0.0:
                w_pairs = w_pairs * torch.pow(torch.sigmoid(-m_vals.detach() + 0.35), 0.75 * float(focal_gamma))
            l_swap = (raw_sp * w_pairs).sum() / torch.clamp(w_pairs.sum(), min=1e-6)
        else:
            l_swap = l_ce

        sim_in = 13.0 * (z_norm.float() @ z_norm.float().transpose(0, 1))
        eye_b = torch.eye(B, dtype=torch.bool, device=s_unary.device)
        sim_in_m = sim_in.masked_fill(eye_b, -1.0e4)
        pos_in = (y_batch.unsqueeze(0) == y_batch.unsqueeze(1)) & (~eye_b) & (p_batch.unsqueeze(0) != p_batch.unsqueeze(1))
        has_in = pos_in.any(dim=1)
        if bool(has_in.any()):
            lp_in = sim_in_m - torch.logsumexp(sim_in_m, dim=1, keepdim=True)
            pf = pos_in.float()
            l_sup_in = (-(lp_in * pf).sum(dim=1) / torch.clamp(pf.sum(dim=1), min=1.0))[has_in].mean()
        else:
            l_sup_in = None

        l_xbm = xbm_queue.xbm_hard_supcon_loss(z_norm, y_batch, p_batch) if xbm_queue is not None else None
        if l_sup_in is not None and l_xbm is not None:
            l_sup = 0.45 * l_sup_in + 0.55 * l_xbm
        elif l_xbm is not None:
            l_sup = l_xbm
        elif l_sup_in is not None:
            l_sup = l_sup_in
        else:
            l_sup = l_ce

        return 0.45 * l_ce + 0.35 * l_swap + 0.20 * l_sup


# =============================================================================
# 5. Top-Level Salami-Slice Streamer (`0` Closure Bugs, `#BH-4.1a` Clean!)
# =============================================================================

@dataclass
class SalamiStageState:
    tag: str
    model: Any
    tok: Any
    opt: Any
    sched: Any
    scaler: Any
    device: Any
    use_cuda: bool
    use_amp: bool
    amp_dtype: Any
    pad_id: int
    max_train_len: int
    max_eval_len: int
    eff_batch_sz: int
    eval_bs: int
    cur_micro_bs: int
    oom_halving_events: int
    pool_pack: Dict[str, Any]
    rng: np.random.Generator
    row_margins: np.ndarray
    row_rivals: np.ndarray
    visited_mask: np.ndarray
    C_live: np.ndarray
    W_pair_gpu: Any
    prior_ema: Any
    xbm_q: Any
    S_neu_pool_pregrad: Optional[np.ndarray]
    loss_fn: Callable[..., Any]
    extract_fn: Callable[..., Any]
    torch_mod: Any
    fp16_nan_streak: int = 0
    loss_mode: str = "hybrid"
    ckpt_dir: Optional[str] = None
    ckpt_minutes: float = 20.0
    ckpt_gen: int = 0
    partition_fingerprint: str = ""
    stop_after_batches: Optional[int] = None  # optional hook for deterministic interruption/resume tests


def execute_salami_sliced_stage(
    st: SalamiStageState,
    stage_label: str,
    salami_slices: Sequence[Sequence[np.ndarray]],
    crop_p: float,
    crop_max_w: int,
    focal_gamma: float,
    prior_adj_tau: float,
    pregrad_calib_hook_slice: Optional[int] = None,
) -> float:
    tm = st.torch_mod
    oom_cls = getattr(getattr(tm, "cuda", None), "OutOfMemoryError", RuntimeError)
    train_texts = st.pool_pack["train_texts"]
    train_y = st.pool_pack["train_y"]
    train_gid = st.pool_pack["train_gid"]

    t_p = time.time()
    t_last_ckpt = t_p
    correct_seen = 0
    total_seen = 0
    tot_batches = sum(len(sl) for sl in salami_slices)
    global_b_idx = 0
    resume_s_idx = 0
    resume_b_idx = 0
    cls_id = getattr(st.tok, "cls_token_id", None)
    if cls_id is None:
        cls_id = getattr(st.tok, "bos_token_id", None)

    def _save_atomic_ckpt(next_s: int, next_b: int) -> None:
        if not st.ckpt_dir:
            return
        os.makedirs(st.ckpt_dir, exist_ok=True)
        gen_idx = int(st.ckpt_gen) % 2
        ckpt_path = os.path.join(st.ckpt_dir, f"{st.tag}_{stage_label}_gen{gen_idx}.pt")
        tmp_path = ckpt_path + ".tmp"
        payload_ck = {
            "manifest_revision": 2,
            "tag": st.tag,
            "stage_label": stage_label,
            "partition_fingerprint": str(st.partition_fingerprint),
            "next_s_idx": int(next_s),
            "next_b_idx": int(next_b),
            "global_b_idx": int(global_b_idx),
            "correct_seen": int(correct_seen),
            "total_seen": int(total_seen),
            "fp16_nan_streak": int(st.fp16_nan_streak),
            "rng_state": st.rng.bit_generator.state,
            "visited_mask": st.visited_mask.copy(),
            "row_margins": st.row_margins.copy(),
            "row_rivals": st.row_rivals.copy(),
            "C_live": st.C_live.copy(),
            "prior_ema": st.prior_ema.detach().cpu().numpy() if hasattr(st.prior_ema, "detach") else np.asarray(st.prior_ema),
            "model_sd": st.model.state_dict() if hasattr(st.model, "state_dict") else None,
            "opt_sd": st.opt.state_dict() if hasattr(st.opt, "state_dict") else None,
            "sched_sd": st.sched.state_dict() if hasattr(st.sched, "state_dict") else None,
            "scaler_sd": st.scaler.state_dict() if hasattr(st.scaler, "state_dict") else None,
        }
        if hasattr(tm, "save"):
            tm.save(payload_ck, tmp_path)
        else:
            import pickle as pickle_s
            with open(tmp_path, "wb") as fp_ck_s:
                pickle_s.dump(payload_ck, fp_ck_s)
        os.replace(tmp_path, ckpt_path)
        meta_p_s = os.path.join(st.ckpt_dir, f"{st.tag}_{stage_label}_latest.json")
        meta_tmp = meta_p_s + ".tmp"
        with open(meta_tmp, "w", encoding="utf-8") as fm_s:
            json.dump(
                {
                    "manifest_revision": 2,
                    "latest_ckpt": ckpt_path,
                    "gen": gen_idx,
                    "next_s_idx": int(next_s),
                    "next_b_idx": int(next_b),
                    "partition_fingerprint": str(st.partition_fingerprint),
                },
                fm_s,
            )
        os.replace(meta_tmp, meta_p_s)
        st.ckpt_gen += 1

    # Attempt 2-generation atomic checkpoint resume if `st.ckpt_dir` has an existing checkpoint
    if st.ckpt_dir and os.path.isdir(st.ckpt_dir):
        meta_p = os.path.join(st.ckpt_dir, f"{st.tag}_{stage_label}_latest.json")
        cand_paths: List[str] = []
        if os.path.exists(meta_p):
            try:
                with open(meta_p, "r", encoding="utf-8") as fm:
                    m_ck = json.load(fm)
                if m_ck.get("latest_ckpt"):
                    cand_paths.append(str(m_ck["latest_ckpt"]))
                prev_g = (int(m_ck.get("gen", 0)) - 1) % 2
                cand_paths.append(os.path.join(st.ckpt_dir, f"{st.tag}_{stage_label}_gen{prev_g}.pt"))
            except Exception:
                pass
        for g_fallback in (0, 1):
            p_fb = os.path.join(st.ckpt_dir, f"{st.tag}_{stage_label}_gen{g_fallback}.pt")
            if p_fb not in cand_paths and os.path.exists(p_fb):
                cand_paths.append(p_fb)
        loaded_ck = None
        for cp in cand_paths:
            if not os.path.exists(cp):
                continue
            try:
                if hasattr(tm, "load"):
                    loaded_ck = tm.load(cp, map_location="cpu", weights_only=False)
                else:
                    import pickle
                    with open(cp, "rb") as fp_ck:
                        loaded_ck = pickle.load(fp_ck)
                break
            except Exception:
                loaded_ck = None
        if loaded_ck is not None:
            ck_fp = str(loaded_ck.get("partition_fingerprint", ""))
            if st.partition_fingerprint and ck_fp != str(st.partition_fingerprint):
                raise RuntimeError(
                    f"Checkpoint partition_fingerprint mismatch: ckpt={ck_fp!r} vs current={st.partition_fingerprint!r}"
                )
            resume_s_idx = int(loaded_ck.get("next_s_idx", 0))
            resume_b_idx = int(loaded_ck.get("next_b_idx", 0))
            global_b_idx = int(loaded_ck.get("global_b_idx", 0))
            correct_seen = int(loaded_ck.get("correct_seen", 0))
            total_seen = int(loaded_ck.get("total_seen", 0))
            st.fp16_nan_streak = int(loaded_ck.get("fp16_nan_streak", 0))
            if loaded_ck.get("rng_state") is not None:
                st.rng.bit_generator.state = loaded_ck["rng_state"]
            if loaded_ck.get("visited_mask") is not None:
                st.visited_mask[:] = loaded_ck["visited_mask"]
            if loaded_ck.get("row_margins") is not None:
                st.row_margins[:] = loaded_ck["row_margins"]
            if loaded_ck.get("row_rivals") is not None:
                st.row_rivals[:] = loaded_ck["row_rivals"]
            if loaded_ck.get("C_live") is not None:
                st.C_live[:] = loaded_ck["C_live"]
            if loaded_ck.get("prior_ema") is not None:
                st.prior_ema = tm.as_tensor(loaded_ck["prior_ema"], dtype=tm.float32, device=st.device)
            if loaded_ck.get("model_sd") is not None and hasattr(st.model, "load_state_dict"):
                st.model.load_state_dict(loaded_ck["model_sd"])
            if loaded_ck.get("opt_sd") is not None and hasattr(st.opt, "load_state_dict"):
                st.opt.load_state_dict(loaded_ck["opt_sd"])
            if loaded_ck.get("sched_sd") is not None and hasattr(st.sched, "load_state_dict"):
                st.sched.load_state_dict(loaded_ck["sched_sd"])
            if loaded_ck.get("scaler_sd") is not None and hasattr(st.scaler, "load_state_dict"):
                st.scaler.load_state_dict(loaded_ck["scaler_sd"])
            print(
                f"  [`{st.tag}` {stage_label} Resume] Restored (s_idx={resume_s_idx}, b_idx={resume_b_idx}, "
                f"visited={int(np.sum(st.visited_mask)):,})",
                flush=True,
            )

    sess_batches_done = 0
    for s_idx, slice_batches in enumerate(salami_slices):
        if s_idx < resume_s_idx:
            continue
        if (
            pregrad_calib_hook_slice is not None
            and s_idx == pregrad_calib_hook_slice
            and st.S_neu_pool_pregrad is None
            and len(st.pool_pack["calib_texts"]) > 0
        ):
            S_pre, v_pre_tmp, _ = st.extract_fn(
                st.model, st.tok, st.pool_pack["calib_texts"], st.device, st.amp_dtype, st.use_amp,
                batch_size=st.eval_bs, max_len=st.max_eval_len,
            )
            st.S_neu_pool_pregrad = S_pre
            del v_pre_tmp
            gc.collect()
            if st.use_cuda:
                tm.cuda.empty_cache()

        st.model.train()
        slice_tok_batches: List[Tuple[np.ndarray, List[np.ndarray], np.ndarray]] = []
        slice_rows_cnt = 0
        for row_arr in slice_batches:
            r_ids = np.asarray(row_arr, dtype=np.int64)
            slice_rows_cnt += len(r_ids)
            txts_b: List[str] = []
            q1_np = np.zeros(len(r_ids), dtype=bool)
            for li, r_i in enumerate(r_ids):
                tc, wc = maybe_q1_short_crop_passage(
                    train_texts[int(r_i)], st.rng, crop_prob=crop_p, min_words=36, max_words=crop_max_w
                )
                txts_b.append(tc if tc.strip() else ".")
                q1_np[li] = wc
            enc_b = st.tok(txts_b, padding=False, truncation=False)
            seqs_b: List[np.ndarray] = []
            for sq in enc_b["input_ids"]:
                arr_sq = np.asarray(sq, dtype=np.int32) if len(sq) > 0 else np.array([st.pad_id], dtype=np.int32)
                if len(arr_sq) > st.max_train_len:
                    if st.rng.random() < 0.35:
                        keep_t = st.max_train_len - (1 if cls_id is not None else 0)
                        tail_sq = arr_sq[-keep_t:]
                        if cls_id is not None and (len(tail_sq) == 0 or tail_sq[0] != cls_id):
                            tail_sq = np.insert(tail_sq, 0, np.int32(cls_id))
                        arr_sq = tail_sq[: st.max_train_len]
                    else:
                        arr_sq = arr_sq[: st.max_train_len]
                seqs_b.append(arr_sq)
            slice_tok_batches.append((r_ids, seqs_b, q1_np))

        run_l = 0.0
        run_cnt = 0
        for b_idx, (r_ids, seqs_b, q1_np) in enumerate(slice_tok_batches):
            if s_idx == resume_s_idx and b_idx < resume_b_idx:
                continue
            global_b_idx += 1
            sess_batches_done += 1
            B_cur = len(r_ids)
            y_np = train_y[r_ids]
            p_np = train_gid[r_ids]

            step_done = False
            did_bwd = False
            step_loss_val = 0.0
            staged_updates: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any, Any, Any]] = []
            while not step_done:
                st.opt.zero_grad(set_to_none=True)
                m_bs = min(st.cur_micro_bs, B_cur)
                if m_bs < B_cur:
                    lens_loc = np.array([len(seqs_b[i]) for i in range(B_cur)], dtype=np.int32)
                    ord_loc = np.lexsort((lens_loc, p_np))
                else:
                    ord_loc = np.arange(B_cur, dtype=np.int64)
                micro_chunks = [ord_loc[k : min(k + m_bs, B_cur)] for k in range(0, B_cur, m_bs)]
                step_loss_val = 0.0
                did_bwd = False
                staged_updates = []
                try:
                    for ch_loc in micro_chunks:
                        c_len = len(ch_loc)
                        max_t = min(st.max_train_len, ((max(max(len(seqs_b[int(i)]) for i in ch_loc), 4) + 7) // 8) * 8)
                        inp_np = np.full((c_len, max_t), st.pad_id, dtype=np.int64)
                        msk_np = np.zeros((c_len, max_t), dtype=np.int64)
                        for bi, loc_i in enumerate(ch_loc):
                            sq = seqs_b[int(loc_i)][:max_t]
                            inp_np[bi, : len(sq)] = sq
                            msk_np[bi, : len(sq)] = 1

                        ids_t = tm.from_numpy(inp_np).to(st.device)
                        msk_t = tm.from_numpy(msk_np).to(st.device)
                        y_t = tm.as_tensor(y_np[ch_loc], dtype=tm.long, device=st.device)
                        p_t = tm.as_tensor(p_np[ch_loc], dtype=tm.long, device=st.device)
                        r_t = tm.as_tensor(r_ids[ch_loc], dtype=tm.long, device=st.device)
                        q1_t = tm.as_tensor(q1_np[ch_loc], dtype=tm.bool, device=st.device) | (msk_t.sum(dim=1) <= 95)

                        w_micro = float(c_len) / float(max(B_cur, 1))
                        ctx = (
                            tm.amp.autocast("cuda", dtype=st.amp_dtype, enabled=st.use_amp)
                            if st.use_cuda
                            else tm.amp.autocast("cpu", enabled=False)
                        )
                        with ctx:
                            s_u, z_n = st.model(ids_t, msk_t)
                            loss_raw = st.loss_fn(
                                s_u, z_n, y_t, p_t, q1_t,
                                W_pair_gpu=st.W_pair_gpu, prior_ema=st.prior_ema, xbm_queue=st.xbm_q,
                                focal_gamma=focal_gamma, prior_adj_tau=prior_adj_tau,
                                loss_mode=st.loss_mode,
                            )
                            loss = loss_raw * w_micro

                        if st.use_amp and not bool(tm.isfinite(loss)):
                            st.fp16_nan_streak += 1
                            if st.fp16_nan_streak >= 8:
                                st.use_amp = False
                                print(f"    [`{st.tag}` AMP Guard] >=8 consecutive non-finite AMP microbatches -> auto-flipped use_amp=False!", flush=True)
                            fp32_ctx = (
                                tm.amp.autocast("cuda", enabled=False)
                                if st.use_cuda
                                else tm.amp.autocast("cpu", enabled=False)
                            )
                            with fp32_ctx:
                                s_u, z_n = st.model(ids_t, msk_t)
                                loss_raw = st.loss_fn(
                                    s_u, z_n, y_t, p_t, q1_t,
                                    W_pair_gpu=st.W_pair_gpu, prior_ema=st.prior_ema, xbm_queue=st.xbm_q,
                                    focal_gamma=focal_gamma, prior_adj_tau=prior_adj_tau,
                                    loss_mode=st.loss_mode,
                                )
                                loss = loss_raw * w_micro
                        else:
                            st.fp16_nan_streak = 0

                        if bool(tm.isfinite(loss)):
                            st.scaler.scale(loss).backward()
                            did_bwd = True
                            step_loss_val += float(loss_raw.detach().item()) * w_micro

                        with tm.no_grad():
                            s_det = s_u.detach().float()
                            pr_b = tm.softmax(s_det, dim=-1).cpu().numpy()
                            s_np = s_det.cpu().numpy()
                            staged_updates.append((r_ids[ch_loc], y_np[ch_loc], s_np, pr_b, z_n.detach(), y_t, p_t, r_t))
                    step_done = True
                except (oom_cls, RuntimeError) as exc:
                    if not isinstance(exc, oom_cls) and "out of memory" not in str(exc).lower():
                        raise
                    staged_updates.clear()
                    st.opt.zero_grad(set_to_none=True)
                    gc.collect()
                    if st.use_cuda:
                        tm.cuda.empty_cache()
                    base_m = getattr(st.model, "base", None)
                    if base_m is not None and hasattr(base_m, "gradient_checkpointing_enable"):
                        base_m.gradient_checkpointing_enable()
                    if st.cur_micro_bs <= 1:
                        raise
                    st.cur_micro_bs = max(1, st.cur_micro_bs // 2)
                    st.oom_halving_events += 1
                    print(f"    [`{st.tag}` Auto-OOM Guard] Halved micro_bs -> {st.cur_micro_bs} (0 rows skipped!)", flush=True)

            with tm.no_grad():
                cnt_b = tm.bincount(tm.as_tensor(y_np, dtype=tm.long, device=st.device), minlength=18).float()
                st.prior_ema = 0.98 * st.prior_ema + 0.02 * (cnt_b / float(max(B_cur, 1)))
                for rc_sub, yc_sub, s_np, pr_b, zn_d, yt_d, pt_d, rt_d in staged_updates:
                    st.visited_mask[rc_sub] = True
                    correct_seen += int(np.sum(s_np.argmax(axis=1) == yc_sub))
                    total_seen += len(yc_sub)
                    ar = np.arange(len(yc_sub))
                    s_true_v = s_np[ar, yc_sub]
                    s_masked = s_np.copy()
                    s_masked[ar, yc_sub] = -1.0e9
                    riv_v = s_masked.argmax(axis=1)
                    st.row_margins[rc_sub] = (s_true_v - s_masked[ar, riv_v]).astype(np.float32)
                    st.row_rivals[rc_sub] = riv_v.astype(np.int16)
                    st.C_live[:] *= 0.996
                    pr_off = pr_b.astype(np.float64, copy=True)
                    pr_off[ar, yc_sub] = 0.0
                    np.add.at(st.C_live, yc_sub, pr_off)
                    if st.xbm_q is not None:
                        st.xbm_q.enqueue_and_mine_impostors(zn_d, yt_d, pt_d, rt_d)
                staged_updates.clear()

            run_l += step_loss_val
            run_cnt += 1
            if global_b_idx % 50 == 0:
                st.W_pair_gpu = tm.as_tensor(compute_confusion_pair_weights(st.C_live), dtype=tm.float32, device=st.device)

            if did_bwd:
                prev_sc = st.scaler.get_scale() if st.scaler.is_enabled() else 1.0
                st.scaler.unscale_(st.opt)
                grad_norm = tm.nn.utils.clip_grad_norm_(st.model.parameters(), 1.2)
                grad_ok = True if grad_norm is None else bool(tm.isfinite(grad_norm))
                if grad_ok:
                    st.scaler.step(st.opt)
                    st.scaler.update()
                    st.opt.zero_grad(set_to_none=True)
                    if (not st.scaler.is_enabled()) or (st.scaler.get_scale() >= prev_sc):
                        st.sched.step()
                else:
                    st.scaler.update()
                    st.opt.zero_grad(set_to_none=True)
            else:
                st.opt.zero_grad(set_to_none=True)

            if st.ckpt_dir and float(st.ckpt_minutes) > 0.0 and (time.time() - t_last_ckpt) >= float(st.ckpt_minutes) * 60.0:
                _save_atomic_ckpt(s_idx, b_idx + 1)
                t_last_ckpt = time.time()

            if st.stop_after_batches is not None and sess_batches_done >= int(st.stop_after_batches):
                _save_atomic_ckpt(s_idx, b_idx + 1)
                return round(100.0 * correct_seen / float(max(total_seen, 1)), 2)

            if global_b_idx % 120 == 0:
                el_hb = max(time.time() - t_p, 1e-3)
                print(
                    f"    [`{st.tag}` {stage_label} hb step {global_b_idx}/{tot_batches}] "
                    f"loss={run_l/max(run_cnt,1):.4f} live_acc={100.0*correct_seen/max(total_seen,1):.2f}% "
                    f"rows={total_seen:,} ({total_seen/el_hb:.0f} rows/s) micro_bs={st.cur_micro_bs}",
                    flush=True,
                )

        print(
            f"  [`{st.tag}` {stage_label} Slice {s_idx+1:2d}/{len(salami_slices)} ({slice_rows_cnt:,} rows, "
            f"step {global_b_idx}/{tot_batches})] loss={run_l/max(run_cnt,1):.4f} "
            f"live_acc={100.0*correct_seen/max(total_seen,1):.2f}% cum_rows={total_seen:,} elapsed={time.time()-t_p:.1f}s",
            flush=True,
        )
        if st.ckpt_dir:
            _save_atomic_ckpt(s_idx + 1, 0)
            t_last_ckpt = time.time()
        del slice_tok_batches
        gc.collect()
        if st.use_cuda:
            tm.cuda.empty_cache()

    st.W_pair_gpu = tm.as_tensor(compute_confusion_pair_weights(st.C_live), dtype=tm.float32, device=st.device)
    return round(100.0 * correct_seen / float(max(total_seen, 1)), 2)


# =============================================================================
# 6. Colab GPU Stage 1 + Stage 2 (LLRD + 5x MSD + R-Drop) Trainer & Exporter
# =============================================================================

def load_or_bootstrap_open_pool_270k(
    comp_df: Any, cache_dir: str = "/content/vox_full_cache", offline_only: bool = False
) -> Any:
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    pool_idx_path = os.path.join(cache_dir, "pool_stage_m_purified_270k.parquet")
    if not os.path.exists(pool_idx_path):
        stage_l_fallback = os.path.join(cache_dir, "pool_stage_l_purified_270k.parquet")
        if os.path.exists(stage_l_fallback):
            pool_idx_path = stage_l_fallback
    manifest_path = os.path.join(cache_dir, "data_manifest.json")
    valid_models = set(comp_df["model"].astype(str).unique())

    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _write_or_verify_manifest(pq_path: str, df_clean: Any) -> None:
        pq_sha = _sha256_file(pq_path)
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as fm:
                dm = json.load(fm)
            if dm.get("purified_parquet_sha256") and dm["purified_parquet_sha256"] != pq_sha:
                raise RuntimeError(
                    f"data_manifest.json sha256 mismatch: expected {dm['purified_parquet_sha256']}, got {pq_sha}"
                )
            if dm.get("clean_row_count") and int(dm["clean_row_count"]) != len(df_clean):
                raise RuntimeError(
                    f"data_manifest.json row_count mismatch: expected {dm['clean_row_count']}, got {len(df_clean)}"
                )
        else:
            pc = df_clean.groupby("prompt_canon")["model"].nunique()
            dm = {
                "purified_parquet_sha256": pq_sha,
                "clean_row_count": int(len(df_clean)),
                "singleton_prompts": int((pc == 1).sum()),
                "multi_model_prompts": int((pc > 1).sum()),
                "per_class_counts": {str(k): int(v) for k, v in df_clean["model"].value_counts().sort_index().items()},
            }
            with open(manifest_path, "w", encoding="utf-8") as fm:
                json.dump(dm, fm, indent=2)

    if os.path.exists(pool_idx_path):
        df = pd.read_parquet(pool_idx_path)
        forbidden_cols = {"flag_near_train_prompt", "flag_train_prompt_regen"}
        if (
            {"text", "model", "prompt_canon"}.issubset(df.columns)
            and len(forbidden_cols & set(df.columns)) == 0
            and len(df) >= 200000
        ):
            df = df[df["model"].isin(valid_models)].reset_index(drop=True)
            _write_or_verify_manifest(pool_idx_path, df)
            print(f"[Stage M] Loaded purified cached Open Pool index: {pool_idx_path} ({len(df):,} rows)", flush=True)
            return df

    import subprocess
    import pyarrow.parquet as pq_mod

    hits = sorted(
        glob.glob("/root/.cache/kagglehub/**/ntl_open_pool.parquet", recursive=True)
        + glob.glob("/content/**/ntl_open_pool.parquet", recursive=True)
    )
    if not hits:
        if offline_only:
            raise RuntimeError(
                f"--offline-only enabled and purified Open Pool not found at {pool_idx_path} or local cache!"
            )
        try:
            import kagglehub  # type: ignore[import-not-found]
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
            import kagglehub  # type: ignore[import-not-found]
        pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        hits = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)
    if not hits:
        raise FileNotFoundError("ntl_open_pool.parquet not found!")
    raw_pq = hits[0]
    avail = set(pq_mod.ParquetFile(raw_pq).schema.names)
    cols = [
        c for c in ("id", "text", "model", "prompt_canon", "match_weight", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen")
        if c in avail
    ]
    pdf = pd.read_parquet(raw_pq, columns=cols)
    pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(valid_models)].copy()
    if "flag_near_train_prompt" in pdf.columns:
        pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in pdf.columns:
        pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in pdf.columns:
        pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
    if "match_weight" in pdf.columns:
        pdf = pdf.sort_values("match_weight", ascending=False)
    pdf = pdf.drop_duplicates(["prompt_canon", "model"])
    comp_norms = {normalize_text(t) for t in comp_df["text"].astype(str).tolist()}
    pdf["_norm"] = [normalize_text(t) for t in pdf["text"].astype(str).tolist()]
    pdf = pdf[~pdf["_norm"].isin(comp_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
    pdf["_pcnt"] = pdf.groupby("prompt_canon")["model"].transform("nunique")
    pdf = pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    pdf[["text", "model", "prompt_canon", "_pcnt"]].to_parquet(pool_idx_path, index=False)
    _write_or_verify_manifest(pool_idx_path, pdf)
    return pdf


def extract_single_passage_corpus_gpu(
    model: Any,
    tok: Any,
    texts: Sequence[str],
    device: Any,
    amp_dtype: Any,
    use_amp: bool,
    batch_size: int = 128,
    max_len: int = 384,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    model.eval()
    N = len(texts)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    cls_id = tok.cls_token_id if getattr(tok, "cls_token_id", None) is not None else getattr(tok, "bos_token_id", None)
    sep_id = tok.sep_token_id if getattr(tok, "sep_token_id", None) is not None else getattr(tok, "eos_token_id", None)

    raw_seqs: List[np.ndarray] = []
    full_lens = np.empty(N, dtype=np.int32)
    for st in range(0, N, 4096):
        enc = tok([str(t) if str(t).strip() else "." for t in texts[st : st + 4096]], truncation=False, padding=False)
        for bi, s in enumerate(enc["input_ids"]):
            arr = np.asarray(s, dtype=np.int32)
            if len(arr) == 0:
                arr = np.array([pad_id], dtype=np.int32)
            full_lens[st + bi] = len(arr)
            if len(arr) > max_len:
                head_s = arr[: max_len - 1]
                if sep_id is not None:
                    head_s = np.append(head_s, np.int32(sep_id))
                raw_seqs.append(head_s)
            else:
                raw_seqs.append(arr)

    order = np.argsort([len(s) for s in raw_seqs], kind="mergesort")
    d_hid, d_emb = model.d_hidden, model.d_emb
    n_views = int(getattr(model, "n_views", 6))

    def _run_seq_list(seqs: Sequence[np.ndarray], ord_idx: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        M = len(seqs)
        S_loc = np.empty((M, model.n_classes), dtype=np.float32)
        v_loc = [np.empty((M, d_hid if v_k < (n_views - 1) else d_emb), dtype=np.float16) for v_k in range(n_views)]
        cur_bs = batch_size
        ptr = 0
        with torch.inference_mode():
            while ptr < M:
                sl = ord_idx[ptr : min(ptr + cur_bs, M)]
                B = len(sl)
                max_t = min(max_len, ((max(max(len(seqs[int(i)]) for i in sl), 4) + 7) // 8) * 8)
                inp_np = np.full((B, max_t), pad_id, dtype=np.int64)
                msk_np = np.zeros((B, max_t), dtype=np.int64)
                for b_j, orig_i in enumerate(sl):
                    sq = seqs[int(orig_i)][:max_t]
                    inp_np[b_j, : len(sq)] = sq
                    msk_np[b_j, : len(sq)] = 1
                try:
                    inp_t = torch.from_numpy(inp_np).to(device)
                    msk_t = torch.from_numpy(msk_np).to(device)
                    ctx = (
                        torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
                        if device.type == "cuda"
                        else torch.amp.autocast("cpu", enabled=False)
                    )
                    with ctx:
                        s_u, _, all_v = model.extract_views_and_logits(inp_t, msk_t)
                    S_loc[sl] = s_u.float().cpu().numpy()
                    for v_j in range(n_views):
                        v_loc[v_j][sl] = all_v[v_j].float().cpu().numpy().astype(np.float16)
                    ptr += B
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                        raise
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
        return S_loc, v_loc

    S_out, views_out = _run_seq_list(raw_seqs, order)
    long_idx = np.where(full_lens > max_len + 24)[0]
    if len(long_idx) > 0:
        tail_seqs: List[np.ndarray] = []
        enc_long = tok([str(texts[int(i)]) if str(texts[int(i)]).strip() else "." for i in long_idx], truncation=False, padding=False)
        keep_tail = max_len - (1 if cls_id is not None else 0)
        for s in enc_long["input_ids"]:
            arr = np.asarray(s[-keep_tail:], dtype=np.int32)
            if cls_id is not None and (len(arr) == 0 or arr[0] != cls_id):
                arr = np.insert(arr, 0, np.int32(cls_id))
            tail_seqs.append(arr[:max_len])
        S_tail, v_tail = _run_seq_list(tail_seqs, np.argsort([len(s) for s in tail_seqs], kind="mergesort"))
        S_out[long_idx] = 0.65 * S_out[long_idx] + 0.35 * S_tail
        for vi in range(n_views):
            views_out[vi][long_idx] = (
                0.65 * views_out[vi][long_idx].astype(np.float32) + 0.35 * v_tail[vi].astype(np.float32)
            ).astype(np.float16)
    return S_out, views_out, full_lens


def run_stage2_competition_domain_finetune_oof(
    stage1_state_dict: Dict[str, Any],
    model: Any,
    tok: Any,
    comp_texts_2699: Sequence[str],
    comp_pids_2699: np.ndarray,
    active_idx: np.ndarray,
    y_active: np.ndarray,
    device: Any,
    amp_dtype: Any,
    use_amp: bool,
    lr_top: float = 1.2e-5,
    llrd: float = 0.90,
    rdrop_alpha: float = 0.60,
    swap_alpha: float = 0.40,
    l2sp_alpha: float = 5e-3,
    n_epochs: int = 2,
    n_splits: int = 5,
    micro_bs: int = 6,
    max_len: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stage-2 Competition-Domain Closing Move (`#352`, `#355`):
      - Prompt-disjoint `n_splits`-fold OOF fine-tuning on `active_idx` (`tr55` or `dev119 = tr55 U va25`,
        `0` `te20` label access!) using prompt-grouped batches (`1` prompt = `~18` rows) with dynamic
        micro-batching/grad-accum + Auto-OOM guard + `did_bwd` guard before `scaler.unscale_`.
      - Joint objective: `L_CE(label_smooth=0.04) + 0.60 * L_RDrop + 0.40 * L_swap(same_prompt) + 5e-3 * L2-SP`.
      - Returns `(S_out (2699, 18), Z_s2_out (2699, d_emb) fp16)` for direct plug into `LOO-EM-Subset-FWL`.
    """
    import copy

    act_idx = np.asarray(active_idx, dtype=np.int64)
    y_act = np.asarray(y_active, dtype=np.int64)
    p_act = comp_pids_2699[act_idx]
    N_comp = len(comp_texts_2699)
    S_out = np.zeros((N_comp, 18), dtype=np.float32)
    Z_out = np.zeros((N_comp, int(model.d_emb)), dtype=np.float16)
    rng = np.random.default_rng(seed)
    use_cuda = device.type == "cuda"

    def _fit_and_predict_fold(
        tr_glob: np.ndarray, y_tr_f: np.ndarray, p_tr_f: np.ndarray, ev_glob: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        model.load_state_dict(copy.deepcopy(stage1_state_dict), strict=True)
        model.train()
        opt_f = torch.optim.AdamW(build_llrd_param_groups(model, lr_top=lr_top, llrd=llrd, weight_decay=0.02))
        scaler_f = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        s1_anchor = {
            k: v.to(device=device, dtype=torch.float16)
            for k, v in stage1_state_dict.items()
            if torch.is_floating_point(v)
        }
        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad and n in s1_anchor]

        # Group training rows by prompt (`1` prompt = `~18` rows) for same-prompt swap + prompt-aligned steps
        by_p: Dict[str, List[int]] = defaultdict(list)
        for li, pid_s in enumerate(p_tr_f):
            by_p[str(pid_s)].append(li)
        p_groups = [np.asarray(v, dtype=np.int64) for v in by_p.values()]
        cur_mbs = max(2, int(micro_bs))

        for _ in range(int(n_epochs)):
            g_ord = rng.permutation(len(p_groups))
            for gi in g_ord:
                loc_rows = p_groups[int(gi)]
                n_g = len(loc_rows)
                opt_f.zero_grad(set_to_none=True)
                did_bwd = False
                ptr = 0
                while ptr < n_g:
                    sl = loc_rows[ptr : min(ptr + cur_mbs, n_g)]
                    sub_tx = [
                        str(comp_texts_2699[int(tr_glob[i])]) if str(comp_texts_2699[int(tr_glob[i])]).strip() else "."
                        for i in sl
                    ]
                    enc = tok(sub_tx, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                    ids_t = enc["input_ids"].to(device)
                    msk_t = enc["attention_mask"].to(device)
                    y_t = torch.as_tensor(y_tr_f[sl], dtype=torch.long, device=device)
                    w_frac = float(len(sl)) / float(max(n_g, 1))
                    try:
                        ctx = (
                            torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)
                            if use_cuda
                            else torch.amp.autocast("cpu", enabled=False)
                        )
                        with ctx:
                            s1, _ = model(ids_t, msk_t)
                            s2, _ = model(ids_t, msk_t)
                            l_ce = 0.5 * (
                                F.cross_entropy(s1, y_t, label_smoothing=0.04)
                                + F.cross_entropy(s2, y_t, label_smoothing=0.04)
                            )
                            l_rd = compute_rdrop_kl_loss(s1, s2)
                            # Same-prompt pairwise swap loss (`0.40 * L_swap`)
                            l_swap = torch.zeros((), dtype=s1.dtype, device=device)
                            if len(sl) >= 2:
                                s_avg = 0.5 * (s1 + s2)
                                s_ii = s_avg.gather(1, y_t.unsqueeze(1))
                                s_ij = s_avg[:, y_t]
                                diff_m = (y_t.unsqueeze(1) != y_t.unsqueeze(0)).float()
                                if float(diff_m.sum().item()) > 0.0:
                                    l_swap = (F.softplus(1.0 - (s_ii - s_ij)) * diff_m).sum() / diff_m.sum().clamp_min(1.0)
                            loss = (l_ce + float(rdrop_alpha) * l_rd + float(swap_alpha) * l_swap) * w_frac
                        if bool(torch.isfinite(loss)):
                            scaler_f.scale(loss).backward()
                            did_bwd = True
                        ptr += len(sl)
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                        if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                            raise
                        opt_f.zero_grad(set_to_none=True)
                        did_bwd = False
                        gc.collect()
                        if use_cuda:
                            torch.cuda.empty_cache()
                        base_m = getattr(model, "base", None)
                        if base_m is not None and hasattr(base_m, "gradient_checkpointing_enable"):
                            base_m.gradient_checkpointing_enable()
                        if cur_mbs <= 1:
                            raise
                        cur_mbs = max(1, cur_mbs // 2)
                        ptr = 0

                if did_bwd:
                    # Standard L2-SP anchor (`0.5 * l2sp_alpha * sum(||theta - theta_s1||^2)`, `#BHM-G6`)
                    if float(l2sp_alpha) > 0.0:
                        l2sp_loss = sum(((p.float() - s1_anchor[n].float()) ** 2).sum() for n, p in named_trainable)
                        l2sp_term = 0.5 * float(l2sp_alpha) * l2sp_loss
                        if bool(torch.isfinite(l2sp_term)):
                            scaler_f.scale(l2sp_term).backward()
                    scaler_f.unscale_(opt_f)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler_f.step(opt_f)
                    scaler_f.update()
                opt_f.zero_grad(set_to_none=True)

        del s1_anchor
        ev_tx = [comp_texts_2699[int(i)] for i in ev_glob]
        S_ev, v_ev, _ = extract_single_passage_corpus_gpu(
            model, tok, ev_tx, device, amp_dtype, use_amp, batch_size=max(cur_mbs * 4, 32), max_len=384
        )
        return S_ev, v_ev[5]

    for itr_loc, iva_loc in make_prompt_disjoint_kfolds(p_act, n_splits=n_splits):
        s_va, z_va = _fit_and_predict_fold(act_idx[itr_loc], y_act[itr_loc], p_act[itr_loc], act_idx[iva_loc])
        S_out[act_idx[iva_loc]] = s_va
        Z_out[act_idx[iva_loc]] = z_va

    act_mask = np.zeros(N_comp, dtype=bool)
    act_mask[act_idx] = True
    rem_glob = np.where(~act_mask)[0]
    if len(rem_glob) > 0:
        s_rem, z_rem = _fit_and_predict_fold(act_idx, y_act, p_act, rem_glob)
        S_out[rem_glob] = s_rem
        Z_out[rem_glob] = z_rem

    model.load_state_dict(copy.deepcopy(stage1_state_dict), strict=True)
    return S_out, Z_out


def train_and_extract_one_large_backbone(
    tag: str,
    repo_candidates: Sequence[str],
    pool_pack: Dict[str, Any],
    comp_texts_2699: Sequence[str],
    comp_pids_2699: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    dev119_idx: np.ndarray,
    y_dev119: np.ndarray,
    device: Any,
    hard_mining_rounds: int = 2,
    salami_slice_rows: int = 18000,
    run_stage2_oof: bool = True,
    lr_backbone: float = 1.6e-5,
    lr_head: Optional[float] = None,
    pool_mode: str = "legacy_6view",
    loss_mode: str = "hybrid",
    offline_only: bool = False,
    save_deployable: bool = False,
    deploy_root: Optional[str] = None,
    ckpt_dir: Optional[str] = None,
    ckpt_minutes: float = 20.0,
    max_tr_l_override: Optional[int] = None,
    eff_bs_override: Optional[int] = None,
    micro_bs_override: Optional[int] = None,
    eval_bs_override: Optional[int] = None,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for GPU training.")
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    tok, base_mod, used_repo = None, None, None
    for cand in repo_candidates:
        try:
            print(f"\n[Stage M `{tag}`] Loading `{cand}` (trust_remote_code=False, offline_only={offline_only})...", flush=True)
            if "deberta" in cand.lower():
                try:
                    import sentencepiece  # noqa: F401
                except ImportError:
                    if offline_only:
                        raise RuntimeError("--offline-only forbids pip install sentencepiece!")
                    import subprocess
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
            try:
                tok = AutoTokenizer.from_pretrained(
                    cand, trust_remote_code=False, use_fast=True, local_files_only=bool(offline_only)
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(
                    cand, trust_remote_code=False, use_fast=False, local_files_only=bool(offline_only)
                )
            base_mod = AutoModel.from_pretrained(
                cand, trust_remote_code=False, local_files_only=bool(offline_only)
            ).float()
            if hasattr(base_mod.config, "reference_compile"):
                base_mod.config.reference_compile = False
            used_repo = cand
            break
        except Exception as exc:
            print(f"  [Skip `{cand}`]: {type(exc).__name__}: {exc}", flush=True)
            tok, base_mod = None, None

    if tok is None or base_mod is None or used_repo is None:
        return None
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if getattr(tok, "eos_token", None) is not None else "[PAD]"

    torch.manual_seed(seed)
    np.random.seed(seed)
    d_hid = int(base_mod.config.hidden_size)
    v_sz = int(getattr(base_mod.config, "vocab_size", len(tok)))
    is_func_lut, is_punct_lut = build_tokenizer_role_luts_numpy(tok, vocab_size=v_sz)
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0

    if d_hid <= 768:
        # Compact `-base` defaults per STAGE_M_MASTER_TRAINING_PLAN.md Sec 4.2
        eff_batch_sz, init_micro_bs, eval_bs = 72, 32, 64
        r2_frac, r3_frac, max_tr_l = 0.18, 0.12, 320
        if vram_gb >= 35.0:
            init_micro_bs, eval_bs = 72, 128
        elif vram_gb >= 20.0:
            init_micro_bs, eval_bs = 36, 96
    elif vram_gb >= 65.0:
        eff_batch_sz, init_micro_bs, eval_bs = 128, 128, 192
        r2_frac, r3_frac, max_tr_l = 0.35, 0.25, 288
    elif vram_gb >= 35.0:
        eff_batch_sz, init_micro_bs, eval_bs = 96, 96, 160
        r2_frac, r3_frac, max_tr_l = 0.30, 0.20, 272
    elif vram_gb >= 20.0:
        eff_batch_sz, init_micro_bs, eval_bs = 64, 64, 128
        r2_frac, r3_frac, max_tr_l = 0.22, 0.14, 256
    else:
        eff_batch_sz, init_micro_bs, eval_bs = 64, 32, 64
        r2_frac, r3_frac, max_tr_l = 0.18, 0.12, 224
    if max_tr_l_override is not None and int(max_tr_l_override) > 0:
        max_tr_l = int(max_tr_l_override)
    if eff_bs_override is not None and int(eff_bs_override) > 0:
        eff_batch_sz = int(eff_bs_override)
    if micro_bs_override is not None and int(micro_bs_override) > 0:
        init_micro_bs = int(micro_bs_override)
    if eval_bs_override is not None and int(eval_bs_override) > 0:
        eval_bs = int(eval_bs_override)

    model = MultiLayerRolePooledBidirectionalReader(
        base_mod, d_hidden=d_hid, is_func_lut=is_func_lut, is_punct_lut=is_punct_lut,
        n_classes=18, d_emb=768, pool_mode=pool_mode,
    ).to(device)
    head_mult = (float(lr_head) / max(float(lr_backbone), 1e-12)) if lr_head is not None else 6.0
    opt = torch.optim.AdamW(build_llrd_param_groups(model, lr_top=lr_backbone, llrd=0.92, weight_decay=0.02, head_lr_mult=head_mult))

    rng = np.random.default_rng(seed)
    n_train_rows = len(pool_pack["train_texts"])
    pass1_slices, calib_start_slice = build_full_pool_salami_slices(
        pool_pack, batch_size=eff_batch_sz, rng=rng, slice_target_rows=salami_slice_rows
    )
    n_p1_b = sum(len(sl) for sl in pass1_slices)
    r2_rows = int(r2_frac * n_train_rows) if hard_mining_rounds >= 1 else 0
    r3_rows = int(r3_frac * n_train_rows) if hard_mining_rounds >= 2 else 0
    n_opt_total = max(1, n_p1_b + (r2_rows + eff_batch_sz - 1) // eff_batch_sz + (r3_rows + eff_batch_sz - 1) // eff_batch_sz)
    warm = max(25, int(0.06 * n_opt_total))

    def _lr_fn(st_o: int) -> float:
        if st_o < warm:
            return float(st_o + 1) / float(warm)
        pr = min(1.0, float(st_o - warm) / float(max(n_opt_total - warm, 1)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    use_cuda = device.type == "cuda"
    has_bf16 = bool(use_cuda and torch.cuda.get_device_capability(device)[0] >= 8)
    # Enable AMP for all 3 models (FP32 master weights + dynamic >=8 NaN-streak auto-flip to FP32!)
    use_amp = bool(use_cuda)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    C_init = np.full((18, 18), 1e-3, dtype=np.float64)
    np.fill_diagonal(C_init, 0.0)
    st_state = SalamiStageState(
        tag=tag, model=model, tok=tok, opt=opt, sched=sched, scaler=scaler, device=device,
        use_cuda=use_cuda, use_amp=use_amp, amp_dtype=amp_dtype, pad_id=pad_id,
        max_train_len=max_tr_l, max_eval_len=384, eff_batch_sz=eff_batch_sz, eval_bs=eval_bs,
        cur_micro_bs=init_micro_bs, oom_halving_events=0, pool_pack=pool_pack, rng=rng,
        row_margins=np.zeros(n_train_rows, dtype=np.float32), row_rivals=np.zeros(n_train_rows, dtype=np.int16),
        visited_mask=np.zeros(n_train_rows, dtype=bool), C_live=C_init,
        W_pair_gpu=torch.as_tensor(build_base_pair_prior_matrix(18), dtype=torch.float32, device=device),
        prior_ema=torch.full((18,), 1.0 / 18.0, dtype=torch.float32, device=device),
        xbm_q=CrossBatchHardNegativeQueue(d_emb=768, device=device, capacity=4096, n_classes=18),
        S_neu_pool_pregrad=None, loss_fn=compute_vectorized_voice_and_hardneg_loss,
        extract_fn=extract_single_passage_corpus_gpu, torch_mod=torch,
        loss_mode=str(loss_mode), ckpt_dir=ckpt_dir, ckpt_minutes=float(ckpt_minutes),
        partition_fingerprint=str(pool_pack.get("partition_fingerprint", "")),
    )

    p1_acc = execute_salami_sliced_stage(
        st=st_state, stage_label="Pass1-Full270k", salami_slices=pass1_slices,
        crop_p=0.35, crop_max_w=65, focal_gamma=0.0, prior_adj_tau=0.0, pregrad_calib_hook_slice=calib_start_slice,
    )
    n_visited = int(np.sum(st_state.visited_mask))
    cov_pct = round(100.0 * n_visited / float(max(n_train_rows, 1)), 4)
    assert n_visited == n_train_rows and cov_pct == 100.0

    mining_reports: List[Dict[str, Any]] = []
    if hard_mining_rounds >= 1:
        r2_b, r2_st = build_confusion_mined_hard_negative_batches(
            pool_pack, st_state.row_margins, st_state.row_rivals, st_state.C_live, st_state.xbm_q.impostor_ring,
            eff_batch_sz, r2_rows, 0.35, 0.65, rng,
        )
        r2_st["live_hard_batch_acc_pct"] = execute_salami_sliced_stage(
            st_state, "Round2-HardNeg", group_batches_into_salami_slices(r2_b, salami_slice_rows), 0.45, 95, 1.5, 0.85
        )
        mining_reports.append(r2_st)
    if hard_mining_rounds >= 2:
        r3_b, r3_st = build_confusion_mined_hard_negative_batches(
            pool_pack, st_state.row_margins, st_state.row_rivals, st_state.C_live, st_state.xbm_q.impostor_ring,
            eff_batch_sz, r3_rows, 0.22, 0.45, rng,
        )
        r3_st["live_hard_batch_acc_pct"] = execute_salami_sliced_stage(
            st_state, "Round3-HardNeg", group_batches_into_salami_slices(r3_b, salami_slice_rows), 0.45, 95, 2.0, 0.90
        )
        mining_reports.append(r3_st)

    # P0-R4: Release optimizer/scheduler/scaler/XBM GPU memory BEFORE extraction & reload!
    S_pre_saved = st_state.S_neu_pool_pregrad
    fin_mbs, oom_ev = st_state.cur_micro_bs, st_state.oom_halving_events
    st_state.opt = None
    st_state.sched = None
    st_state.scaler = None
    st_state.xbm_q = None
    del opt, sched, scaler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    S_neu_pool, views_pool, _ = extract_single_passage_corpus_gpu(
        model, tok, pool_pack["calib_texts"], device, amp_dtype, use_amp, batch_size=eval_bs, max_len=384
    )
    t_c = time.time()
    S_neu_comp, views_comp, tok_len_comp = extract_single_passage_corpus_gpu(
        model, tok, comp_texts_2699, device, amp_dtype, use_amp, batch_size=eval_bs, max_len=384
    )
    comp_ex_sec = time.time() - t_c
    val_texts_arr = pool_pack.get("val_texts", [])
    S_neu_val, views_val = None, None
    if len(val_texts_arr) > 0:
        S_neu_val, views_val, _ = extract_single_passage_corpus_gpu(
            model, tok, val_texts_arr, device, amp_dtype, use_amp, batch_size=eval_bs, max_len=384
        )
    fp16_mb = round(sum(p.numel() for p in model.parameters()) * 2.0 / (1024.0 * 1024.0), 1)

    S_s2_tr55 = np.zeros((len(comp_texts_2699), 18), dtype=np.float32)
    S_s2_dev119 = np.zeros((len(comp_texts_2699), 18), dtype=np.float32)
    Z_s2_tr55 = np.zeros((len(comp_texts_2699), 768), dtype=np.float16)
    Z_s2_dev119 = np.zeros((len(comp_texts_2699), 768), dtype=np.float16)
    if run_stage2_oof:
        s1_cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        s2_mbs = 12 if vram_gb >= 35.0 else (6 if vram_gb >= 20.0 else 4)
        S_s2_tr55, Z_s2_tr55 = run_stage2_competition_domain_finetune_oof(
            s1_cpu_sd, model, tok, comp_texts_2699, comp_pids_2699, tr_idx, y_tr,
            device, amp_dtype, use_amp, lr_top=1.2e-5, llrd=0.90, rdrop_alpha=0.60,
            swap_alpha=0.40, l2sp_alpha=5e-3, n_epochs=2, n_splits=5, micro_bs=s2_mbs, seed=seed,
        )
        S_s2_dev119, Z_s2_dev119 = run_stage2_competition_domain_finetune_oof(
            s1_cpu_sd, model, tok, comp_texts_2699, comp_pids_2699, dev119_idx, y_dev119,
            device, amp_dtype, use_amp, lr_top=1.2e-5, llrd=0.90, rdrop_alpha=0.60,
            swap_alpha=0.40, l2sp_alpha=5e-3, n_epochs=2, n_splits=5, micro_bs=s2_mbs, seed=seed + 7,
        )
        del s1_cpu_sd

    z_norm_comp_fp16 = views_comp[-1].astype(np.float16, copy=True)

    fit_res = fit_openpool_multiview_chernoff_and_28pairs(
        views_pool=[v.astype(np.float32) for v in views_pool],
        S_neural_pool=S_neu_pool, y_pool=pool_pack["calib_y"], p_pool=pool_pack["calib_p"],
        views_comp=[v.astype(np.float32) for v in views_comp], S_neural_comp=S_neu_comp,
        S_neural_pool_pregrad=S_pre_saved, n_classes=18,
    )

    # Verify offline_head_pack exact replay on full competition set
    pack_replay = predict_openpool_multiview_from_pack(
        fit_res["offline_head_pack"], [v.astype(np.float32) for v in views_comp], S_neu_comp
    )
    pack_par = compute_reload_parity_metrics(
        fit_res["comp_logits_fused"], pack_replay["comp_logits_fused"],
        fit_res["Z_white_comp"], pack_replay["Z_white_comp"],
    )
    if pack_par["reload_parity_max_abs_diff"] >= 1e-4 or pack_par["reload_parity_min_row_cosine"] <= 0.999:
        raise RuntimeError(f"Offline head pack replay parity FAILED for `{tag}`: {pack_par}")

    # Score permanently untouched Open-Pool `val` (3%) strictly via frozen `offline_head_pack` (0 fit on val!)
    val_diag: Dict[str, Any] = {}
    if S_neu_val is not None and views_val is not None and len(val_texts_arr) > 0:
        from sklearn.metrics import balanced_accuracy_score as _sk_ba
        y_val_arr = np.asarray(pool_pack["val_y"], dtype=np.int64)
        val_pred_pack = predict_openpool_multiview_from_pack(
            fit_res["offline_head_pack"], [v.astype(np.float32) for v in views_val], S_neu_val
        )
        v_pred_ens = val_pred_pack["comp_logits_fused"].argmax(axis=1)
        v_pred_neu = S_neu_val.argmax(axis=1)
        fgk_m = np.isin(y_val_arr, list(CLADE1_SET))
        q1_m = np.array([len(str(t).split()) <= 63 for t in val_texts_arr], dtype=bool)
        val_diag = {
            "n_val_rows": int(len(y_val_arr)),
            "val_multiview_ens_ba_pct": round(float(_sk_ba(y_val_arr, v_pred_ens)) * 100.0, 2),
            "val_raw_neural_ba_pct": round(float(_sk_ba(y_val_arr, v_pred_neu)) * 100.0, 2),
            "val_fgk_recall_pct": round(float(np.mean(v_pred_ens[fgk_m] == y_val_arr[fgk_m])) * 100.0, 2) if np.any(fgk_m) else 0.0,
            "val_q1_ba_pct": round(float(_sk_ba(y_val_arr[q1_m], v_pred_ens[q1_m])) * 100.0, 2) if int(np.sum(q1_m)) >= 18 else 0.0,
        }
        del views_val, S_neu_val

    deploy_dir: Optional[str] = None
    reload_metrics: Dict[str, float] = {}
    if save_deployable:
        deploy_dir = os.path.join(deploy_root or ".", f"deployable_{tag}")
        hf_dir = os.path.join(deploy_dir, "hf_model")
        os.makedirs(hf_dir, exist_ok=True)
        model.base.save_pretrained(hf_dir)
        tok.save_pretrained(hf_dir)
        head_sd = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if not k.startswith("base.")
        }
        torch.save(
            {
                "head_state_dict": head_sd,
                "d_hidden": int(d_hid),
                "d_emb": 768,
                "n_classes": 18,
                "pool_mode": str(pool_mode),
                "n_views": int(model.n_views),
                "is_func_lut": is_func_lut,
                "is_punct_lut": is_punct_lut,
            },
            os.path.join(deploy_dir, "role_head.pt"),
        )
        np.savez_compressed(os.path.join(deploy_dir, "openpool_multiview_head.npz"), **fit_res["offline_head_pack"])

        # P0-R3: Evaluate live `model` on the EXACT same `par_texts` batch before releasing GPU refs
        n_par = min(16, len(comp_texts_2699))
        par_texts = list(comp_texts_2699[:n_par])
        S_live_par, v_live_par, _ = extract_single_passage_corpus_gpu(
            model, tok, par_texts, device, amp_dtype, use_amp, batch_size=min(eval_bs, n_par), max_len=384
        )
        pred_live_par = predict_openpool_multiview_from_pack(
            fit_res["offline_head_pack"], [v.astype(np.float32) for v in v_live_par], S_live_par
        )

        # P0-R4: Clear model refs completely before fresh reload
        st_state.model = None
        del st_state, model, base_mod, tok
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # Strict fresh-reload raw-text parity on exact matched `par_texts` batch (`< 1e-4` AND `min_cos > 0.999`)
        tok_r = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=False, local_files_only=True)
        base_r = AutoModel.from_pretrained(hf_dir, trust_remote_code=False, local_files_only=True).float()
        if hasattr(base_r.config, "reference_compile"):
            base_r.config.reference_compile = False
        hd_ck = torch.load(os.path.join(deploy_dir, "role_head.pt"), map_location="cpu", weights_only=False)
        mod_r = MultiLayerRolePooledBidirectionalReader(
            base_r, d_hidden=int(hd_ck["d_hidden"]), is_func_lut=hd_ck["is_func_lut"],
            is_punct_lut=hd_ck["is_punct_lut"], n_classes=int(hd_ck["n_classes"]),
            d_emb=int(hd_ck["d_emb"]), pool_mode=str(hd_ck["pool_mode"]),
        )
        missing_k, unexpected_k = mod_r.load_state_dict(hd_ck["head_state_dict"], strict=False)
        non_base_missing = [k for k in missing_k if not k.startswith("base.")]
        if non_base_missing or unexpected_k:
            raise RuntimeError(f"Deployable head key mismatch: missing={non_base_missing}, unexpected={unexpected_k}")
        mod_r = mod_r.to(device).eval()
        S_rel, v_rel, _ = extract_single_passage_corpus_gpu(
            mod_r, tok_r, par_texts, device, amp_dtype, use_amp, batch_size=min(eval_bs, n_par), max_len=384
        )
        with np.load(os.path.join(deploy_dir, "openpool_multiview_head.npz"), allow_pickle=False) as d_pk:
            pk_rel = {k: np.asarray(d_pk[k]) for k in d_pk.files}
        pred_rel = predict_openpool_multiview_from_pack(pk_rel, [v.astype(np.float32) for v in v_rel], S_rel)
        reload_metrics = compute_reload_parity_metrics(
            pred_live_par["comp_logits_fused"], pred_rel["comp_logits_fused"],
            pred_live_par["Z_white_comp"], pred_rel["Z_white_comp"],
        )
        if reload_metrics["reload_parity_max_abs_diff"] >= 1e-4 or reload_metrics["reload_parity_min_row_cosine"] <= 0.999:
            raise RuntimeError(f"Fresh reload parity FAILED for `{tag}`: {reload_metrics}")
        manifest = {
            "schema_version": "stage_m_v1",
            "manifest_revision": 2,
            "tag": tag,
            "repo": used_repo,
            "pool_mode": str(pool_mode),
            "loss_mode": str(loss_mode),
            "partition_mode": str(pool_pack.get("partition_mode", "legacy_100pct")),
            "partition_fingerprint": str(pool_pack.get("partition_fingerprint", "")),
            "n_views": int(hd_ck["n_views"]),
            "d_hidden": int(d_hid),
            "d_emb": 768,
            "z_white_dim": int(fit_res["Z_white_comp"].shape[1]),
            "zero_train_csv_neural_sgd": not bool(run_stage2_oof),
            "rms_oof_frozen_head_fit_only": True,
            **val_diag,
            **reload_metrics,
        }
        with open(os.path.join(deploy_dir, "reader_manifest.json"), "w", encoding="utf-8") as fman:
            json.dump(manifest, fman, indent=2)
        del mod_r, base_r, tok_r
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    else:
        st_state.model = None
        del st_state, model, base_mod, tok
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    del views_pool, views_comp
    gc.collect()

    fit_res.update({
        "tag": tag,
        "repo": used_repo,
        "deployable_dir": deploy_dir,
        "pool_mode": str(pool_mode),
        "loss_mode": str(loss_mode),
        **val_diag,
        **reload_metrics,
        "fp16_weights_mb": fp16_mb,
        "open_pool_coverage_pct": cov_pct,
        "pass1_unique_train_rows_visited": n_visited,
        "effective_batch_size": eff_batch_sz,
        "final_micro_batch_size": fin_mbs,
        "oom_halving_events": oom_ev,
        "pass1_live_acc_pct": p1_acc,
        "hard_negative_mining_rounds": mining_reports,
        "comp_2699_extract_sec": round(comp_ex_sec, 2),
        "est_4000_rows_extract_sec": round(comp_ex_sec * (4000.0 / max(len(comp_texts_2699), 1)), 2),
        "tok_len_comp": tok_len_comp,
        "z_norm_comp": z_norm_comp_fp16,
        "comp_logits_stage2_tr55": S_s2_tr55,
        "comp_logits_stage2_dev119_oof": S_s2_dev119,
        "Z_stage2_tr55": Z_s2_tr55,
        "Z_stage2_dev119_oof": Z_s2_dev119,
        "elapsed_sec": round(time.time() - t0, 2),
    })
    return fit_res


def export_stage_m_bidirectional_large_npz(
    out_npz_path: str,
    results: Sequence[Dict[str, Any]],
    y_pool_cal: np.ndarray,
    stage2_seed42_tr_idx: Optional[np.ndarray] = None,
    stage2_seed42_dev119_idx: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    K = len(results)
    n_pool = len(y_pool_cal)
    if K == 1:
        ens_w, sc_final, oof_ens = np.array([1.0], dtype=np.float64), 1.0, results[0]["oof_pool_fused"].astype(np.float64)
    else:
        oofs = [r["oof_pool_fused"].astype(np.float64) for r in results]

        def _ens_nll(w_v: np.ndarray) -> float:
            cb = sum(w_v[i] * oofs[i] for i in range(K))
            lp = log_softmax(cb, axis=-1)
            return -float(np.mean(lp[np.arange(n_pool), y_pool_cal])) + 1e-3 * float(np.sum((w_v - 1.0 / K) ** 2))

        raw_w = minimize(_ens_nll, np.full(K, 1.0 / K), method="L-BFGS-B", bounds=[(0.05, 4.0)] * K).x.astype(np.float64)
        sc_final = float(np.sum(raw_w))
        ens_w = raw_w / max(sc_final, 1e-8)
        oof_ens = sum(raw_w[i] * oofs[i] for i in range(K))

    logits_ens = sum((ens_w[i] * sc_final) * results[i]["comp_logits_fused"].astype(np.float64) for i in range(K))
    logits_ens -= np.mean(logits_ens, axis=-1, keepdims=True)
    logits_plda = sum(ens_w[i] * results[i]["comp_logits_plda"].astype(np.float64) for i in range(K))
    logits_plda -= np.mean(logits_plda, axis=-1, keepdims=True)
    logits_qda = sum(ens_w[i] * results[i]["comp_logits_chernoff_qda"].astype(np.float64) for i in range(K))
    logits_qda -= np.mean(logits_qda, axis=-1, keepdims=True)
    P28_ens = sum(ens_w[i] * results[i]["P_comp_28"].astype(np.float64) for i in range(K))
    S_s2_tr55 = sum(ens_w[i] * results[i]["comp_logits_stage2_tr55"].astype(np.float64) for i in range(K))
    S_s2_dev119 = sum(ens_w[i] * results[i]["comp_logits_stage2_dev119_oof"].astype(np.float64) for i in range(K))

    payload: Dict[str, np.ndarray] = {
        "logits_2699_ens": logits_ens.astype(np.float32),
        "probs_2699_ens": softmax(logits_ens, axis=-1).astype(np.float32),
        "logits_2699_plda": logits_plda.astype(np.float32),
        "logits_2699_chernoff_qda": logits_qda.astype(np.float32),
        "P_pairs28_2699_ens": P28_ens.astype(np.float32),
        "logits_2699_stage2_tr55": S_s2_tr55.astype(np.float32),
        "probs_2699_stage2_tr55": softmax(S_s2_tr55, axis=-1).astype(np.float32),
        "logits_2699_stage2_dev119_oof": S_s2_dev119.astype(np.float32),
        "probs_2699_stage2_dev119_oof": softmax(S_s2_dev119, axis=-1).astype(np.float32),
        "pairs_28": np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        "tok_len_2699": results[0]["tok_len_comp"].astype(np.int32),
        "backbone_weights": ens_w.astype(np.float32),
    }
    if stage2_seed42_tr_idx is not None:
        payload["stage2_seed42_tr_idx"] = np.asarray(stage2_seed42_tr_idx, dtype=np.int64)
    if stage2_seed42_dev119_idx is not None:
        payload["stage2_seed42_dev119_idx"] = np.asarray(stage2_seed42_dev119_idx, dtype=np.int64)
    for r in results:
        tk = r["tag"]
        payload[f"logits_2699_{tk}"] = r["comp_logits_fused"].astype(np.float32)
        payload[f"logits_2699_plda_{tk}"] = r["comp_logits_plda"].astype(np.float32)
        payload[f"logits_2699_chernoff_{tk}"] = r["comp_logits_chernoff_qda"].astype(np.float32)
        payload[f"P_pairs28_2699_{tk}"] = r["P_comp_28"].astype(np.float32)
        payload[f"Z_white_2699_{tk}"] = r["Z_white_comp"].astype(np.float16)
        if "z_norm_comp" in r:
            payload[f"z_norm_2699_{tk}"] = r["z_norm_comp"].astype(np.float16)
        if "Z_stage2_tr55" in r:
            payload[f"Z_white_2699_stage2_tr55_{tk}"] = r["Z_stage2_tr55"].astype(np.float16)
        if "Z_stage2_dev119_oof" in r:
            payload[f"Z_white_2699_stage2_dev119_oof_{tk}"] = r["Z_stage2_dev119_oof"].astype(np.float16)

    os.makedirs(os.path.dirname(os.path.abspath(out_npz_path)), exist_ok=True)
    np.savez_compressed(out_npz_path, **payload)
    return {
        "ensemble_backbone_weights": [round(float(x), 4) for x in ens_w],
        "ensemble_logit_scale": round(float(sc_final), 4),
        "openpool_oof_ensemble_single_passage_acc_pct": round(float(np.mean(oof_ens.argmax(axis=1) == y_pool_cal)) * 100.0, 2),
        "logits_2699_ens": logits_ens.astype(np.float32),
        "logits_2699_stage2_tr55": S_s2_tr55.astype(np.float32),
        "logits_2699_stage2_dev119_oof": S_s2_dev119.astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="/content/train.csv")
    ap.add_argument("--out-dir", default="/content/vox_full_results")
    ap.add_argument("--cache-dir", default="/content/vox_full_cache")
    ap.add_argument("--backbones", default="modernbert_base,roberta_base")
    ap.add_argument("--partition-mode", choices=("disjoint90_7_3", "legacy_100pct"), default="disjoint90_7_3")
    ap.add_argument("--pool-mode", choices=("multilayer_roles", "legacy_6view"), default="multilayer_roles")
    ap.add_argument("--loss-mode", choices=("ce", "hybrid"), default="ce")
    ap.add_argument("--hard-mining-rounds", type=int, default=0)
    ap.add_argument("--salami-slice-rows", type=int, default=18000)
    ap.add_argument("--n-calib-prompts", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=202607)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--max-tr-l", type=int, default=0)
    ap.add_argument("--eff-bs", type=int, default=0)
    ap.add_argument("--micro-bs", type=int, default=0)
    ap.add_argument("--eval-bs", type=int, default=0)
    ap.add_argument("--offline-only", action="store_true", default=False)
    ap.add_argument("--save-deployable", action="store_true", default=False)
    ap.add_argument("--skip-stage2-oof", action="store_true", default=False)
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("Colab GPU execution requires PyTorch + Transformers.")

    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score
    from ntl_ext.config_data import make_split_55_25_20

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    train_csv_path = args.train_csv
    if not os.path.exists(train_csv_path):
        for alt in ("/content/NameThatLLM/train.csv", os.path.join(REPO_ROOT, "train.csv")):
            if os.path.exists(alt):
                train_csv_path = alt
                break

    comp_df = pd.read_csv(train_csv_path).reset_index(drop=True)
    assert tuple(sorted(comp_df["model"].astype(str).unique())) == SORTED_18_MODELS
    c2i = {m: i for i, m in enumerate(SORTED_18_MODELS)}
    comp_texts_2699 = comp_df["text"].astype(str).tolist()
    comp_pids_2699 = comp_df["prompt_id"].astype(str).to_numpy()
    tr_idx, va_idx, _ = make_split_55_25_20(comp_df, seed=42)
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    dev119_idx = np.concatenate([tr_idx, va_idx]).astype(np.int64)
    y_dev119 = np.concatenate([y_tr, y_va]).astype(np.int64)

    pool_df = load_or_bootstrap_open_pool_270k(comp_df, cache_dir=args.cache_dir, offline_only=bool(args.offline_only))
    pool_y = np.array([c2i[str(m)] for m in pool_df["model"].astype(str)], dtype=np.int64)
    if args.partition_mode == "disjoint90_7_3":
        pool_pack = partition_open_pool_3way(
            pool_df["text"].astype(str).tolist(), pool_y, pool_df["prompt_canon"].astype(str).tolist(),
            comp_texts_2699, seed=int(args.seed),
        )
    else:
        pool_pack = partition_open_pool_100pct(
            pool_df["text"].astype(str).tolist(), pool_y, pool_df["prompt_canon"].astype(str).tolist(),
            comp_texts_2699, n_calib_prompts=args.n_calib_prompts, seed=int(args.seed),
        )
    del pool_df
    gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wanted = [t.strip() for t in args.backbones.split(",") if t.strip()]
    unknown = [t for t in wanted if t not in BACKBONE_CATALOG]
    if unknown:
        raise ValueError(f"Unknown --backbones keys: {unknown}. Allowed: {sorted(BACKBONE_CATALOG.keys())}")

    results: List[Dict[str, Any]] = []
    arr_keys_done = (
        "oof_pool_fused", "comp_logits_fused", "comp_logits_neural", "comp_logits_plda",
        "comp_logits_crossview", "comp_logits_chernoff_qda", "P_comp_28", "Z_white_pool",
        "Z_white_comp", "z_norm_comp", "tok_len_comp", "comp_logits_stage2_tr55",
        "comp_logits_stage2_dev119_oof", "Z_stage2_tr55", "Z_stage2_dev119_oof",
    )
    for tag in wanted:
        done_npz = os.path.join(args.cache_dir, f"stage_m_done_{tag}.npz")
        done_json = os.path.join(args.cache_dir, f"stage_m_done_{tag}.json")
        res = None
        if os.path.exists(done_npz) and os.path.exists(done_json):
            try:
                with open(done_json, "r", encoding="utf-8") as fm:
                    res = json.load(fm)
                with np.load(done_npz, allow_pickle=False) as dz:
                    for ak in arr_keys_done:
                        if ak in dz:
                            res[ak] = np.asarray(dz[ak])
                print(f"[Stage M] Resumed completed backbone `{tag}` from {done_npz} in 0.1s!", flush=True)
            except Exception as exc:
                print(f"[Stage M] Resume load failed for `{tag}` ({exc}); retraining...", flush=True)
                res = None
        if res is None:
            cands, lr_b, lr_h, sd = BACKBONE_CATALOG[tag]
            res = train_and_extract_one_large_backbone(
                tag=tag, repo_candidates=cands, pool_pack=pool_pack,
                comp_texts_2699=comp_texts_2699, comp_pids_2699=comp_pids_2699,
                tr_idx=tr_idx, y_tr=y_tr, dev119_idx=dev119_idx, y_dev119=y_dev119,
                device=device, hard_mining_rounds=int(args.hard_mining_rounds),
                salami_slice_rows=int(args.salami_slice_rows), run_stage2_oof=not args.skip_stage2_oof,
                lr_backbone=lr_b, lr_head=lr_h, pool_mode=str(args.pool_mode),
                loss_mode=str(args.loss_mode), offline_only=bool(args.offline_only),
                save_deployable=bool(args.save_deployable), deploy_root=args.out_dir,
                ckpt_dir=args.ckpt_dir, ckpt_minutes=float(args.ckpt_minutes),
                max_tr_l_override=(args.max_tr_l if args.max_tr_l > 0 else None),
                eff_bs_override=(args.eff_bs if args.eff_bs > 0 else None),
                micro_bs_override=(args.micro_bs if args.micro_bs > 0 else None),
                eval_bs_override=(args.eval_bs if args.eval_bs > 0 else None),
                seed=sd,
            )
            if res is not None:
                os.makedirs(args.cache_dir, exist_ok=True)
                np.savez_compressed(done_npz, **{ak: res[ak] for ak in arr_keys_done if ak in res})
                with open(done_json, "w", encoding="utf-8") as fm:
                    json.dump({k: v for k, v in res.items() if k not in arr_keys_done and k not in ("offline_head_pack", "rms_oof")}, fm, indent=2)
        if res is not None:
            results.append(res)
            # Per-backbone checkpoint so a Colab timeout on backbone #2/#3 never loses #1!
            ckpt_npz = os.path.join(args.out_dir, "stage_m_bidirectional_large_2699_ckpt.npz")
            ckpt_info = export_stage_m_bidirectional_large_npz(
                ckpt_npz, results, pool_pack["calib_y"],
                stage2_seed42_tr_idx=tr_idx, stage2_seed42_dev119_idx=dev119_idx,
            )
            ckpt_info.pop("logits_2699_ens", None)
            ckpt_info.pop("logits_2699_stage2_tr55", None)
            ckpt_info.pop("logits_2699_stage2_dev119_oof", None)
            with open(os.path.join(args.out_dir, "stage_m_bidirectional_large_summary_ckpt.json"), "w", encoding="utf-8") as fck:
                json.dump({"completed_backbones": [r["tag"] for r in results], **ckpt_info}, fck, indent=2)
            print(f"[Stage M] Checkpoint saved after `{tag}` ({len(results)}/{len(wanted)}): {ckpt_npz}", flush=True)

    if not results:
        raise RuntimeError("No Stage M bidirectional-large backbones succeeded!")
    if (args.save_deployable or args.offline_only) and len(results) != len(wanted):
        raise RuntimeError(f"Expected {len(wanted)} backbones ({wanted}), only {len(results)} succeeded!")
    assert min(float(r["open_pool_coverage_pct"]) for r in results) == 100.0

    out_npz = os.path.join(args.out_dir, "stage_m_bidirectional_large_2699.npz")
    ens_info = export_stage_m_bidirectional_large_npz(
        out_npz, results, pool_pack["calib_y"],
        stage2_seed42_tr_idx=tr_idx, stage2_seed42_dev119_idx=dev119_idx,
    )
    logits_ens = ens_info.pop("logits_2699_ens")
    logits_s2_tr55 = ens_info.pop("logits_2699_stage2_tr55")
    logits_s2_dev119 = ens_info.pop("logits_2699_stage2_dev119_oof")

    excl = {
        "oof_pool_fused", "comp_logits_fused", "comp_logits_neural", "comp_logits_plda",
        "comp_logits_crossview", "comp_logits_chernoff_qda", "P_comp_28", "Z_white_pool", "Z_white_comp",
        "z_norm_comp", "tok_len_comp", "comp_logits_stage2_tr55", "comp_logits_stage2_dev119_oof",
        "Z_stage2_tr55", "Z_stage2_dev119_oof", "offline_head_pack", "rms_oof",
    }
    summary = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "partition_mode": str(args.partition_mode),
        "pool_mode": str(args.pool_mode),
        "loss_mode": str(args.loss_mode),
        "zero_train_csv_neural_sgd": bool(args.skip_stage2_oof),
        "open_pool_coverage_pct": 100.0,
        "n_open_pool_clean_rows": pool_pack["n_total_clean"],
        "n_train_rows": len(pool_pack["train_texts"]),
        "n_head_fit_rows": len(pool_pack["calib_texts"]),
        "n_val_rows": len(pool_pack.get("val_texts", [])),
        "n_open_pool_visited_pass1": len(pool_pack["train_texts"]),
        "te20_labels_accessed": False,
        "zero_train_csv_in_openpool_ens_stream": True,
        "encoders": [{k: v for k, v in r.items() if k not in excl} for r in results],
        **ens_info,
        "readonly_dev_diagnostics": {
            "tr55_openpool_only_ba_pct": round(float(balanced_accuracy_score(y_tr, logits_ens[tr_idx].argmax(axis=1))) * 100.0, 2),
            "va25_openpool_only_ba_pct": round(float(balanced_accuracy_score(y_va, logits_ens[va_idx].argmax(axis=1))) * 100.0, 2),
            "va25_stage2_tr55_ba_pct": round(float(balanced_accuracy_score(y_va, logits_s2_tr55[va_idx].argmax(axis=1))) * 100.0, 2),
            "dev119_stage2_5fold_oof_ba_pct": round(float(balanced_accuracy_score(y_dev119, logits_s2_dev119[dev119_idx].argmax(axis=1))) * 100.0, 2),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "stage_m_bidirectional_large_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage M] Saved {out_npz} & {out_json} (open_pool_coverage_pct=100.0%)!", flush=True)


if __name__ == "__main__":
    main()
