"""
Stage J (Lead #2) — Same-Prompt Cross-Passage Pairwise Twin-Attention Specialist
(`scripts/colab_stage_j_cross_encoder_twins.py`).

Why Cross-Passage Twin-Attention breaks the bi-encoder distillation-twin ceiling:
  - Every bi-encoder (`Qwen3-4B/8B`, `Gemma-2-9B`, `Llama-3.1-8B`, `Stage G RoBERTa/DeBERTa`, `SetVoice`)
    compresses each sibling passage independently into a fixed vector `z(x_i)` BEFORE comparing siblings
    `x_i` and `x_j` on the same prompt, losing aligned clause-level syntactic and typographic contrasts.
  - Stage J concatenates same-prompt candidate twins inside a single bidirectional context window:
        `[CLS] Passage_A [SEP] Passage_B [SEP]`
    so token `t in Passage_A` attends directly to its aligned semantic counterpart `t' in Passage_B`
    across all transformer layers (`trust_remote_code=False` everywhere!).
  - Exact Order-Antisymmetric Readout (zero positional-order bias, exact skew-symmetry):
        `s_{ab}(x_i, x_j) = 0.5 * (f_{ab}(x_i, x_j) - f_{ab}(x_j, x_i))`
    guaranteeing algebraically:
        `s_{ab}(x_j, x_i) == -s_{ab}(x_i, x_j)`  and  `s_{ab}(x_i, x_i) == 0.0`.
  - Trained 100% on matched `270,528` Open Pool pairs & twin triplets (`0` `train.csv` rows in gradient
    descent, `0` `tr55` stacking contamination, `0` `va25` labels or unsupervised `va25` RMS statistics,
    and `0` `te20` touch!) with:
      * `40%` random `Q1` (`36-65w`) short-crop augmentation (`crop_prob = 0.40`, `36..65` words)
      * Joint Pairwise Swap Logistic Loss + Exact `3! = 6` Triplet Permutation Cross-Entropy + Cyclic Curl Penalty
      * Heavy focus on our 6 bottleneck pairs (`{claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3}`,
        `gemini-3.7-flash <-> 3.8-flash`, `gpt-5.6-luna <-> sol <-> terra`) while calibrating all 28
        canonical intra-clade pairs.
  - Exports directly into a pure-numeric (`allow_pickle=False`) Stage I/J Hodge-ready `.npz` edge pack
    (`stage_j_cross_encoder_twins_edges.npz`) over blind text-only `LatentPromptClusterer` groups
    (`0` `prompt_id` input at inference, exact `0.0` bypass on `|G| == 1` singletons), with drop-in
    `CrossEncoderHodgeEdgeLookup` for `stage_i_hodge_permutation_router.hodge_permutation_design`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import glob
import inspect
import itertools
import json
import math
import os
import sys
import tarfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np

if os.path.exists("/content/ntl_vox_v2.tar.gz") and not os.path.exists("/content/NameThatLLM/src"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as _tf:
        _tf.extractall("/content/NameThatLLM")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _src_cand in (os.path.join(REPO_ROOT, "src"), "/content/NameThatLLM/src"):
    if os.path.isdir(_src_cand) and _src_cand not in sys.path:
        sys.path.insert(0, _src_cand)

import re

# Canonical 4-clade partition & whitespace normalizer (matches `ntl_ext.clade_helmert_and_length_engine`
# and `ntl_ext.config_data` identically without triggering eager `ntl_ext/__init__.py` pandas/sklearn DLL loads
# during lightweight `< 80 MB` CPU unit tests).
DEFAULT_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU environments without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# 1. Canonical 18-Model, 6-Bottleneck, 10-Twin, and 28-Intra-Clade Definitions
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

INTRA_28_PAIRS: List[Tuple[int, int]] = sorted({
    (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
    for ct in DEFAULT_SIBLING_CLADES.values()
    for u in range(len(ct))
    for v in range(u + 1, len(ct))
})
PAIR_TO_K28: Dict[Tuple[int, int], int] = {ab: idx for idx, ab in enumerate(INTRA_28_PAIRS)}

# Core 6 forensic bottleneck pairs (~59% of remaining Stage I errors)
PRIMARY_6_BOTTLENECK_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 9),    # claude-fable-5 <-> glm-5.3
    (0, 10),   # claude-fable-5 <-> glm-5.3-flash
    (0, 16),   # claude-fable-5 <-> kimi-k3
    (7, 8),    # gemini-3.7-flash <-> gemini-3.8-flash
    (9, 10),   # glm-5.3 <-> glm-5.3-flash
    (12, 13),  # gpt-5.6-luna <-> gpt-5.6-sol
)

# Full 10 twin-clique pairs closing Clade 1 `{0, 9, 10, 16}`, `gemini-3.7 <-> 3.8`, and `gpt-5.6-luna/sol/terra`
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

# Target twin triangles for exact 3! = 6 permutation & cycle-curl training
TWIN_TRIANGLES: Tuple[Tuple[Tuple[int, int, int], float], ...] = (
    ((0, 9, 10), 4.0),   # Fable / GLM-5.3 / GLM-5.3-Flash (#1 error triangle: 37 errors)
    ((0, 9, 16), 3.0),   # Fable / GLM-5.3 / Kimi-K3
    ((0, 10, 16), 3.0),  # Fable / GLM-5.3-Flash / Kimi-K3
    ((9, 10, 16), 2.8),  # GLM-5.3 / GLM-5.3-Flash / Kimi-K3
    ((12, 13, 14), 2.6), # GPT-5.6 Luna / Sol / Terra
    ((6, 7, 8), 2.2),    # Gemini 3.6 / 3.7 / 3.8 Flash
)

PERMS_3: np.ndarray = np.asarray(list(itertools.permutations(range(3))), dtype=np.int64)  # (6, 3)


def get_pair_sampling_weight(pair_ab: Tuple[int, int]) -> float:
    """Sampling priority across the 28 canonical intra-clade pairs."""
    ab = (min(int(pair_ab[0]), int(pair_ab[1])), max(int(pair_ab[0]), int(pair_ab[1])))
    if ab in PRIMARY_6_BOTTLENECK_PAIRS:
        return 4.5
    if ab in TWIN_FOCUS_10_PAIRS:
        return 2.8
    if ab in ((6, 7), (6, 8)):
        return 1.8
    return 1.0


# =============================================================================
# 2. Exact 40% Q1 (36-65w) Short-Crop Augmentation & Open-Pool Pair/Triplet Index
# =============================================================================

def maybe_q1_short_crop_siblings(
    texts: Sequence[str],
    rng: np.random.Generator,
    crop_prob: float = 0.40,
    min_words: int = 36,
    max_words: int = 65,
) -> Tuple[List[str], bool]:
    """
    Applies exact `40%` (`crop_prob = 0.40`) random `Q1` (`36-65w`) short-crop augmentation
    jointly across a matched sibling pair or triplet on the same prompt:
      - `75%` of crops retain the natural opening `words[:target_w]` (opening cadence alignment).
      - `25%` of crops slice an aligned interior discourse fraction `[rel_pos .. rel_pos + target_w]`
        so sibling passages still discuss the corresponding prompt segment.
    """
    out_raw = [str(t) for t in texts]
    if float(crop_prob) <= 0.0 or rng.random() >= float(crop_prob):
        return out_raw, False

    lo = int(min_words)
    hi = int(max_words)
    if hi < lo:
        raise ValueError(f"max_words={hi} must be >= min_words={lo}")
    target_w = int(rng.integers(lo, hi + 1))
    keep_opening = bool(rng.random() < 0.75)
    rel_offset = float(rng.uniform(0.0, 1.0))

    cropped: List[str] = []
    any_shortened = False
    for txt in out_raw:
        ws = txt.split()
        if len(ws) <= target_w:
            cropped.append(txt)
            continue
        any_shortened = True
        if keep_opening:
            cropped.append(" ".join(ws[:target_w]))
        else:
            max_start = len(ws) - target_w
            st = int(round(rel_offset * max_start))
            st = max(0, min(st, max_start))
            cropped.append(" ".join(ws[st : st + target_w]))
    return cropped, (any_shortened or all(len(t.split()) <= hi for t in cropped))


def index_open_pool_pairs_and_triplets(
    pool_texts: Sequence[str],
    pool_models: Sequence[int],
    pool_prompts: Sequence[str],
    comp_texts_for_dedup: Sequence[str],
    n_calib_prompts: int = 800,
    seed: int = 202605,
) -> Dict[str, Any]:
    """
    Builds strictly zero-overlap, prompt-disjoint Open Pool training & held-out calibration
    pair/triplet indices (`0` `train.csv` passages enter either split!).
    """
    comp_norms = {normalize_text(t) for t in comp_texts_for_dedup}
    seen_norms = set()
    by_prompt: Dict[str, Dict[int, int]] = defaultdict(dict)

    clean_texts: List[str] = []
    clean_y: List[int] = []
    clean_p: List[str] = []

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
        idx_new = len(clean_texts)
        clean_texts.append(str(txt))
        clean_y.append(yc)
        clean_p.append(pid)
        seen_norms.add(tn)
        by_prompt[pid][yc] = idx_new

    # Verify zero normalized-text overlap with competition train.csv
    assert all(normalize_text(t) not in comp_norms for t in clean_texts[:256]), "Competition text overlap!"

    # Score prompts by twin-bottleneck richness and partition disjointly by prompt_canon
    clade1_set = {0, 9, 10, 16}
    multi_prompts: List[Tuple[int, str, Dict[int, int]]] = []
    for pid, cmap in by_prompt.items():
        if len(cmap) < 2:
            continue
        c1_cnt = sum(1 for c in clade1_set if c in cmap)
        gem_hit = int(7 in cmap and 8 in cmap)
        gpt_cnt = sum(1 for c in (12, 13, 14) if c in cmap)
        richness = c1_cnt * 50 + gem_hit * 40 + gpt_cnt * 25 + len(cmap)
        multi_prompts.append((richness, pid, cmap))

    multi_prompts.sort(key=lambda item: (-item[0], item[1]))
    rng = np.random.default_rng(seed)

    # Stratified prompt-disjoint split so BOTH calib and train get rich twin prompts
    n_tot_p = len(multi_prompts)
    n_cal_eff = min(max(int(n_calib_prompts), 1), max(1, n_tot_p // 4)) if n_tot_p >= 4 else max(0, n_tot_p - 1)
    cal_mask = np.zeros(n_tot_p, dtype=bool)
    if n_cal_eff > 0:
        stride = max(2, n_tot_p // n_cal_eff)
        cand_pool = np.arange(0, min(n_tot_p, n_cal_eff * stride), dtype=np.int64)
        chosen_cal = rng.choice(cand_pool, size=min(n_cal_eff, len(cand_pool)), replace=False)
        cal_mask[chosen_cal] = True

    train_cmaps: List[Dict[int, int]] = []
    calib_cmaps: List[Dict[int, int]] = []
    train_pids, calib_pids = set(), set()
    for idx_p, (_, pid, cmap) in enumerate(multi_prompts):
        if cal_mask[idx_p]:
            calib_cmaps.append(cmap)
            calib_pids.add(pid)
        else:
            train_cmaps.append(cmap)
            train_pids.add(pid)

    assert len(train_pids & calib_pids) == 0, "Prompt overlap between Open Pool train and calib!"

    def _collect_pairs_and_triplets(
        cmaps: Sequence[Dict[int, int]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pair_list: List[Tuple[int, int, int]] = []
        pair_w: List[float] = []
        trip_list: List[Tuple[int, int, int, int, int, int]] = []
        trip_w: List[float] = []
        for cmap in cmaps:
            for k28, (ca, cb) in enumerate(INTRA_28_PAIRS):
                if ca in cmap and cb in cmap:
                    pair_list.append((cmap[ca], cmap[cb], k28))
                    pair_w.append(get_pair_sampling_weight((ca, cb)))
            for (ca, cb, cc), w_tri in TWIN_TRIANGLES:
                if ca in cmap and cb in cmap and cc in cmap:
                    trip_list.append((
                        cmap[ca],
                        cmap[cb],
                        cmap[cc],
                        PAIR_TO_K28[(ca, cb)],
                        PAIR_TO_K28[(ca, cc)],
                        PAIR_TO_K28[(cb, cc)],
                    ))
                    trip_w.append(float(w_tri))

        pairs_arr = np.asarray(pair_list, dtype=np.int64) if pair_list else np.zeros((0, 3), dtype=np.int64)
        pw_arr = np.asarray(pair_w, dtype=np.float64) if pair_w else np.zeros(0, dtype=np.float64)
        if len(pw_arr) > 0:
            pw_arr = pw_arr / pw_arr.sum()

        trips_arr = np.asarray(trip_list, dtype=np.int64) if trip_list else np.zeros((0, 6), dtype=np.int64)
        tw_arr = np.asarray(trip_w, dtype=np.float64) if trip_w else np.zeros(0, dtype=np.float64)
        if len(tw_arr) > 0:
            tw_arr = tw_arr / tw_arr.sum()
        return pairs_arr, pw_arr, trips_arr, tw_arr

    tr_pairs, tr_pw, tr_trips, tr_tw = _collect_pairs_and_triplets(train_cmaps)
    ca_pairs, _, ca_trips, _ = _collect_pairs_and_triplets(calib_cmaps)

    return {
        "clean_texts": clean_texts,
        "clean_y": np.asarray(clean_y, dtype=np.int64),
        "clean_prompts": np.asarray(clean_p, dtype=object),
        "n_train_prompts": len(train_cmaps),
        "n_calib_prompts": len(calib_cmaps),
        "train_pairs": tr_pairs,       # (N_tp, 3): [row_a, row_b, k28]
        "train_pair_probs": tr_pw,
        "train_triplets": tr_trips,    # (N_tt, 6): [row_a, row_b, row_c, k_ab, k_ac, k_bc]
        "train_triplet_probs": tr_tw,
        "calib_pairs": ca_pairs,
        "calib_triplets": ca_trips,
    }


# =============================================================================
# 3. `[CLS] Passage_A [SEP] Passage_B [SEP]` Pair Tokenizer & Segment Masker
# =============================================================================

def build_segment_and_open32_masks_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    seq_ids_batch: Optional[Sequence[Optional[Sequence[Optional[int]]]]] = None,
    sep_token_id: Optional[int] = None,
    open_window: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts exact content-token masks `(seg_a, seg_b, open32_a, open32_b)` of shape `(B, L)` (`float32`)
    for `[CLS] Passage_A [SEP] Passage_B [SEP]` across all HuggingFace fast tokenizers (DeBERTa-v3,
    RoBERTa `<s> A </s></s> B </s>`, ModernBERT, BERT) and pure-Python synthetic tokenizers.
    """
    B, L = input_ids.shape
    seg_a = np.zeros((B, L), dtype=np.float32)
    seg_b = np.zeros((B, L), dtype=np.float32)
    open_a = np.zeros((B, L), dtype=np.float32)
    open_b = np.zeros((B, L), dtype=np.float32)

    for bi in range(B):
        sids = seq_ids_batch[bi] if (seq_ids_batch is not None and bi < len(seq_ids_batch)) else None
        if sids is not None:
            cnt_a, cnt_b = 0, 0
            for ti, sid in enumerate(sids):
                if ti >= L or attention_mask[bi, ti] == 0:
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
            valid_pos = np.where(attention_mask[bi] > 0)[0]
            if len(valid_pos) >= 4:
                row_ids = input_ids[bi, valid_pos]
                sep_locs = np.where(row_ids == sep_token_id)[0] if sep_token_id is not None else np.zeros(0, dtype=np.int64)
                if len(sep_locs) >= 1:
                    first_sep = int(sep_locs[0])
                    a_pos = valid_pos[1:first_sep]
                    # Skip consecutive SEP tokens (`</s></s>` in RoBERTa)
                    b_start = first_sep + 1
                    while b_start < len(valid_pos) - 1 and sep_token_id is not None and row_ids[b_start] == sep_token_id:
                        b_start += 1
                    b_end = int(sep_locs[-1]) if len(sep_locs) >= 2 and int(sep_locs[-1]) > b_start else len(valid_pos) - 1
                    b_pos = valid_pos[b_start:b_end]
                else:
                    mid = max(2, len(valid_pos) // 2)
                    a_pos = valid_pos[1:mid]
                    b_pos = valid_pos[mid:-1]
                if len(a_pos) > 0:
                    seg_a[bi, a_pos] = 1.0
                    open_a[bi, a_pos[:open_window]] = 1.0
                if len(b_pos) > 0:
                    seg_b[bi, b_pos] = 1.0
                    open_b[bi, b_pos[:open_window]] = 1.0

        # Ensure non-empty fallback if an ultra-short text got truncated to 0 tokens
        if seg_a[bi].sum() == 0.0 and L > 1:
            seg_a[bi, min(1, L - 1)] = 1.0
            open_a[bi, min(1, L - 1)] = 1.0
        if seg_b[bi].sum() == 0.0 and L > 2:
            fb = min(2, L - 1)
            seg_b[bi, fb] = 1.0
            open_b[bi, fb] = 1.0

    return seg_a, seg_b, open_a, open_b


def tokenize_cross_passage_pairs_np(
    tok: Any,
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    max_length: int = 384,
) -> Dict[str, np.ndarray]:
    """
    Tokenizes `[CLS] Passage_A [SEP] Passage_B [SEP]` into pure NumPy arrays + exact segment masks.
    """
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
    seg_a, seg_b, open_a, open_b = build_segment_and_open32_masks_np(
        input_ids, attention_mask, seq_ids_batch=seq_ids_batch, sep_token_id=sep_id
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "open_a": open_a,
        "open_b": open_b,
    }


# =============================================================================
# 4. Exact Analytical NumPy Cross-Passage Twin-Attention Reference (CPU `< 150 MB`)
# =============================================================================

def _softmax_last_axis(x: np.ndarray) -> np.ndarray:
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-15)


class NumpyCrossPassageTwinModel:
    """
    Lightweight exact `float64` Cross-Passage Pairwise Attention reference (`< 20 MB` RAM) implementing:
      - Joint sequence `[CLS] Passage_A [SEP] Passage_B [SEP]` token + segment + positional embeddings
      - Bidirectional scaled dot-product cross-passage self-attention `softmax(Q K^T / sqrt(d) + mask) V`
        (so `Passage_A` tokens attend directly to `Passage_B` tokens prior to segment pooling!)
      - Cross-attended segment contrast readout `[cls, mean_A - mean_B, open32_A - open32_B]` -> `f_{ab}(x_i, x_j)`
      - Exact order-antisymmetric score `s_{ab}(x_i, x_j) = 0.5 * (f_{ab}(x_i, x_j) - f_{ab}(x_j, x_i))`
      - Exact closed-form backpropagation gradients for BOTH pairwise swap logistic loss AND
        triplet `3! = 6` permutation cross-entropy + cyclic curl penalty!
    """

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 16,
        n_pairs: int = 28,
        max_pos: int = 256,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_pairs = int(n_pairs)
        self.max_pos = int(max_pos)
        sc = 1.0 / math.sqrt(float(d_model))
        self.E_tok = rng.normal(0.0, sc, size=(vocab_size, d_model)).astype(np.float64)
        self.E_seg = rng.normal(0.0, sc, size=(3, d_model)).astype(np.float64)  # 0: special/pad, 1: A, 2: B
        self.E_pos = rng.normal(0.0, sc * 0.5, size=(max_pos, d_model)).astype(np.float64)
        self.W_Q = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        self.W_K = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        self.W_V = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        self.W_O = rng.normal(0.0, sc, size=(d_model, d_model)).astype(np.float64)
        # Note: head_pairs has bias=False because any additive constant cancels identically in 0.5*(f(x_i,x_j)-f(x_j,x_i))!
        self.W_head = rng.normal(0.0, sc, size=(3 * d_model, n_pairs)).astype(np.float64)

    def directed_forward_with_cache(self, batch: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any]]:
        ids = np.clip(batch["input_ids"], 0, self.vocab_size - 1)
        msk = batch["attention_mask"].astype(np.float64)
        seg_a = batch["seg_a"].astype(np.float64)
        seg_b = batch["seg_b"].astype(np.float64)
        open_a = batch["open_a"].astype(np.float64)
        open_b = batch["open_b"].astype(np.float64)

        B, L = ids.shape
        pos_idx = np.minimum(np.arange(L, dtype=np.int64), self.max_pos - 1)
        seg_idx = np.where(seg_a > 0.5, 1, np.where(seg_b > 0.5, 2, 0))
        X = (self.E_tok[ids] + self.E_seg[seg_idx] + self.E_pos[pos_idx][None, :, :]) * msk[:, :, None]

        Q = np.einsum("bld,df->blf", X, self.W_Q)
        K = np.einsum("bld,df->blf", X, self.W_K)
        V = np.einsum("bld,df->blf", X, self.W_V)

        inv_sq = 1.0 / math.sqrt(float(self.d_model))
        scores = np.einsum("bid,bjd->bij", Q, K) * inv_sq
        key_pad = (1.0 - msk[:, None, :]) * (-1.0e9)
        A = _softmax_last_axis(scores + key_pad)
        AV = np.einsum("bij,bjd->bid", A, V)
        H_attn = np.einsum("bid,df->bif", AV, self.W_O)
        H = (X + np.tanh(H_attn)) * msk[:, :, None]

        den_a = np.maximum(seg_a.sum(axis=1, keepdims=True), 1.0)
        den_b = np.maximum(seg_b.sum(axis=1, keepdims=True), 1.0)
        den_oa = np.maximum(open_a.sum(axis=1, keepdims=True), 1.0)
        den_ob = np.maximum(open_b.sum(axis=1, keepdims=True), 1.0)

        cls_v = H[:, 0, :]
        mean_a = np.einsum("bld,bl->bd", H, seg_a) / den_a
        mean_b = np.einsum("bld,bl->bd", H, seg_b) / den_b
        op_a = np.einsum("bld,bl->bd", H, open_a) / den_oa
        op_b = np.einsum("bld,bl->bd", H, open_b) / den_ob

        feat = np.hstack([cls_v, mean_a - mean_b, op_a - op_b])  # (B, 3*D)
        logits = feat @ self.W_head
        cache = {
            "ids": ids,
            "seg_idx": seg_idx,
            "pos_idx": pos_idx,
            "msk": msk,
            "seg_a": seg_a,
            "seg_b": seg_b,
            "open_a": open_a,
            "open_b": open_b,
            "den_a": den_a,
            "den_b": den_b,
            "den_oa": den_oa,
            "den_ob": den_ob,
            "X": X,
            "Q": Q,
            "K": K,
            "V": V,
            "A": A,
            "AV": AV,
            "H_attn": H_attn,
            "H": H,
            "feat": feat,
        }
        return logits, cache

    def directed_backward(self, d_logits: np.ndarray, cache: Dict[str, Any]) -> Dict[str, np.ndarray]:
        D = self.d_model
        feat = cache["feat"]
        dW_head = feat.T @ d_logits
        d_feat = d_logits @ self.W_head.T  # (B, 3*D)

        d_cls = d_feat[:, :D]
        d_diff = d_feat[:, D : 2 * D]
        d_op = d_feat[:, 2 * D : 3 * D]

        msk = cache["msk"]
        dH = np.zeros_like(cache["H"])
        dH[:, 0, :] += d_cls
        dH += (cache["seg_a"] / cache["den_a"])[:, :, None] * d_diff[:, None, :]
        dH -= (cache["seg_b"] / cache["den_b"])[:, :, None] * d_diff[:, None, :]
        dH += (cache["open_a"] / cache["den_oa"])[:, :, None] * d_op[:, None, :]
        dH -= (cache["open_b"] / cache["den_ob"])[:, :, None] * d_op[:, None, :]
        dH *= msk[:, :, None]

        dX = dH.copy()
        sech2 = 1.0 - np.tanh(cache["H_attn"]) ** 2
        dH_attn = dH * sech2  # (B, L, D)

        AV = cache["AV"]
        dW_O = np.einsum("bid,bif->df", AV, dH_attn)
        dAV = np.einsum("bif,df->bid", dH_attn, self.W_O)

        A = cache["A"]
        V = cache["V"]
        dA = np.einsum("bid,bjd->bij", dAV, V)
        dV = np.einsum("bij,bid->bjd", A, dAV)

        sum_AdA = np.sum(A * dA, axis=-1, keepdims=True)
        inv_sq = 1.0 / math.sqrt(float(D))
        d_scores = A * (dA - sum_AdA) * inv_sq

        Q = cache["Q"]
        K = cache["K"]
        dQ = np.einsum("bij,bjd->bid", d_scores, K)
        dK = np.einsum("bij,bid->bjd", d_scores, Q)

        X = cache["X"]
        dW_Q = np.einsum("bld,blf->df", X, dQ)
        dW_K = np.einsum("bld,blf->df", X, dK)
        dW_V = np.einsum("bld,blf->df", X, dV)
        dX += (
            np.einsum("blf,df->bld", dQ, self.W_Q)
            + np.einsum("blf,df->bld", dK, self.W_K)
            + np.einsum("blf,df->bld", dV, self.W_V)
        )
        dX *= msk[:, :, None]

        dE_tok = np.zeros_like(self.E_tok)
        np.add.at(dE_tok, cache["ids"], dX)
        dE_seg = np.zeros_like(self.E_seg)
        np.add.at(dE_seg, cache["seg_idx"], dX)
        dE_pos = np.zeros_like(self.E_pos)
        np.add.at(dE_pos, cache["pos_idx"], dX.sum(axis=0))

        return {
            "E_tok": dE_tok,
            "E_seg": dE_seg,
            "E_pos": dE_pos,
            "W_Q": dW_Q,
            "W_K": dW_K,
            "W_V": dW_V,
            "W_O": dW_O,
            "W_head": dW_head,
        }

    def score_antisymmetric_with_cache(
        self,
        tok: Any,
        texts_i: Sequence[str],
        texts_j: Sequence[str],
        max_length: int = 192,
    ) -> Tuple[np.ndarray, Tuple[Dict[str, Any], Dict[str, Any]]]:
        """
        Computes exact order-antisymmetric readout:
          `s_{ab}(x_i, x_j) = 0.5 * (f_{ab}(x_i, x_j) - f_{ab}(x_j, x_i))`
        """
        b_ij = tokenize_cross_passage_pairs_np(tok, texts_i, texts_j, max_length=max_length)
        b_ji = tokenize_cross_passage_pairs_np(tok, texts_j, texts_i, max_length=max_length)
        f_ij, c_ij = self.directed_forward_with_cache(b_ij)
        f_ji, c_ji = self.directed_forward_with_cache(b_ji)
        return 0.5 * (f_ij - f_ji), (c_ij, c_ji)

    def score_antisymmetric(
        self,
        tok: Any,
        texts_i: Sequence[str],
        texts_j: Sequence[str],
        max_length: int = 192,
    ) -> np.ndarray:
        s_ij, _ = self.score_antisymmetric_with_cache(tok, texts_i, texts_j, max_length=max_length)
        return s_ij

    def antisymmetric_backward(
        self,
        d_s_ij: np.ndarray,
        caches: Tuple[Dict[str, Any], Dict[str, Any]],
    ) -> Dict[str, np.ndarray]:
        c_ij, c_ji = caches
        g_ij = self.directed_backward(0.5 * d_s_ij, c_ij)
        g_ji = self.directed_backward(-0.5 * d_s_ij, c_ji)
        return {k: g_ij[k] + g_ji[k] for k in g_ij}

    def pair_and_triplet_loss_and_grad(
        self,
        tok: Any,
        pair_texts_1: Sequence[str],
        pair_texts_2: Sequence[str],
        pair_k28: np.ndarray,
        pair_signs: np.ndarray,
        pair_weights: np.ndarray,
        triplet_items: Sequence[Tuple[str, str, str, Tuple[int, int, int], int]],
        lam_curl: float = 0.05,
        pair_loss_weight: float = 0.55,
        max_length: int = 192,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        Joint loss & exact analytical gradient over matched pairs + twin triplets:
          `L = w_p * L_pair_swap + (1 - w_p) * (L_triplet_3!_perm + lam_curl * L_curl)`
        where each `triplet_item` is `(txt_0, txt_1, txt_2, (k_ab, k_ac, k_bc), true_perm_idx_in_0..5)`.
        """
        grads = {
            k: np.zeros_like(getattr(self, k))
            for k in ("E_tok", "E_seg", "E_pos", "W_Q", "W_K", "W_V", "W_O", "W_head")
        }
        has_pairs = len(pair_texts_1) > 0
        has_trips = len(triplet_items) > 0
        w_p = float(pair_loss_weight) if (has_pairs and has_trips) else (1.0 if has_pairs else 0.0)
        w_t = (1.0 - w_p) if has_trips else 0.0
        total_loss = 0.0

        if has_pairs:
            s_p, c_p = self.score_antisymmetric_with_cache(tok, pair_texts_1, pair_texts_2, max_length=max_length)
            B_p = len(pair_texts_1)
            rows_p = np.arange(B_p, dtype=np.int64)
            margins = pair_signs * s_p[rows_p, pair_k28]
            w_norm = pair_weights / max(float(np.sum(pair_weights)), 1e-12)
            l_p = float(np.sum(w_norm * np.logaddexp(0.0, -margins)))
            total_loss += w_p * l_p

            # d/ds log(1 + exp(-y*s)) = -y * sigmoid(-y*s)
            sig_neg = 1.0 / (1.0 + np.exp(np.clip(margins, -40.0, 40.0)))
            d_sp = np.zeros_like(s_p)
            d_sp[rows_p, pair_k28] = w_p * w_norm * (-pair_signs * sig_neg)
            gp = self.antisymmetric_backward(d_sp, c_p)
            for k in grads:
                grads[k] += gp[k]

        if has_trips:
            # Batch all 3 unordered edges (0,1), (0,2), (1,2) across all M triplets in one pass!
            M_t = len(triplet_items)
            t_i: List[str] = []
            t_j: List[str] = []
            for tx0, tx1, tx2, _, _ in triplet_items:
                t_i.extend([tx0, tx0, tx1])
                t_j.extend([tx1, tx2, tx2])
            s_edges, c_edges = self.score_antisymmetric_with_cache(tok, t_i, t_j, max_length=max_length)
            d_edges = np.zeros_like(s_edges)
            l_t_acc = 0.0

            for m_idx, (_, _, _, (kab, kac, kbc), true_pi) in enumerate(triplet_items):
                e01 = s_edges[3 * m_idx + 0]
                e02 = s_edges[3 * m_idx + 1]
                e12 = s_edges[3 * m_idx + 2]

                # Build 3x3 antisymmetric matrices for (ab, ac, bc)
                def _mat3(v01: float, v02: float, v12: float) -> np.ndarray:
                    return np.array(
                        [[0.0, v01, v02], [-v01, 0.0, v12], [-v02, -v12, 0.0]],
                        dtype=np.float64,
                    )

                Sab = _mat3(float(e01[kab]), float(e02[kab]), float(e12[kab]))
                Sac = _mat3(float(e01[kac]), float(e02[kac]), float(e12[kac]))
                Sbc = _mat3(float(e01[kbc]), float(e02[kbc]), float(e12[kbc]))

                energies = np.array(
                    [Sab[p[0], p[1]] + Sac[p[0], p[2]] + Sbc[p[1], p[2]] for p in PERMS_3],
                    dtype=np.float64,
                )
                e_max = float(np.max(energies))
                lse = e_max + float(np.log(np.sum(np.exp(energies - e_max))))
                probs = np.exp(energies - lse)
                l_perm = (lse - float(energies[int(true_pi)])) / 3.0

                # Cyclic curl across the 3 passages on each active head: S[0,1] + S[1,2] + S[2,0] = e01 + e12 - e02
                curl_loss = 0.0
                for k_h in (kab, kac, kbc):
                    c_u = float(e01[k_h] + e12[k_h] - e02[k_h])
                    curl_loss += (c_u * c_u) / 3.0

                l_t_acc += l_perm + float(lam_curl) * curl_loss

                # Backprop through energies -> (e01, e02, e12)
                scale_m = w_t / float(M_t)
                d_en = probs.copy()
                d_en[int(true_pi)] -= 1.0
                d_en *= scale_m / 3.0

                for pi_i, p in enumerate(PERMS_3):
                    de = float(d_en[pi_i])
                    for (ru, rv), k_h in (((int(p[0]), int(p[1])), kab), ((int(p[0]), int(p[2])), kac), ((int(p[1]), int(p[2])), kbc)):
                        if ru == 0 and rv == 1:
                            d_edges[3 * m_idx + 0, k_h] += de
                        elif ru == 1 and rv == 0:
                            d_edges[3 * m_idx + 0, k_h] -= de
                        elif ru == 0 and rv == 2:
                            d_edges[3 * m_idx + 1, k_h] += de
                        elif ru == 2 and rv == 0:
                            d_edges[3 * m_idx + 1, k_h] -= de
                        elif ru == 1 and rv == 2:
                            d_edges[3 * m_idx + 2, k_h] += de
                        elif ru == 2 and rv == 1:
                            d_edges[3 * m_idx + 2, k_h] -= de

                for k_h in (kab, kac, kbc):
                    c_u = float(e01[k_h] + e12[k_h] - e02[k_h])
                    dc = scale_m * float(lam_curl) * (2.0 * c_u / 3.0)
                    d_edges[3 * m_idx + 0, k_h] += dc
                    d_edges[3 * m_idx + 2, k_h] += dc
                    d_edges[3 * m_idx + 1, k_h] -= dc

            total_loss += w_t * (l_t_acc / float(M_t))
            gt = self.antisymmetric_backward(d_edges, c_edges)
            for k in grads:
                grads[k] += gt[k]

        return total_loss, grads


# =============================================================================
# 5. PyTorch GPU Cross-Passage Twin-Attention Specialist (`trust_remote_code=False`)
# =============================================================================

if HAS_TORCH:

    class CrossPassageTwinEncoder(nn.Module):
        """
        Bidirectional Cross-Passage Twin-Attention Network (`[CLS] Passage_A [SEP] Passage_B [SEP]`)
        with exact order-antisymmetric readout:
          `s_{ab}(x_i, x_j) = 0.5 * (f_{ab}(x_i, x_j) - f_{ab}(x_j, x_i))`
        """

        def __init__(self, base_model: nn.Module, d_hidden: int, n_pairs: int = 28, d_emb: int = 384) -> None:
            super().__init__()
            self.base = base_model
            self.d_hidden = int(d_hidden)
            self.n_pairs = int(n_pairs)

            sig_params = set(inspect.signature(base_model.forward).parameters.keys())
            type_vsz = int(getattr(getattr(base_model, "config", None), "type_vocab_size", 0) or 0)
            self.use_token_type_ids = ("token_type_ids" in sig_params) and (type_vsz >= 2)

            self.attn_vec = nn.Linear(d_hidden, 1, bias=False)
            in_dim = 6 * d_hidden + 1  # [cls, diff_last, diff_open32, diff_attn, diff_mid, prod_last, log_len_ratio]
            self.proj = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(0.10),
                nn.Linear(in_dim, d_emb),
                nn.GELU(),
                nn.LayerNorm(d_emb),
            )
            self.head_pairs = nn.Linear(d_emb, n_pairs, bias=False)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

        def forward_directed(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            seg_a: torch.Tensor,
            seg_b: torch.Tensor,
            open_a: torch.Tensor,
            open_b: torch.Tensor,
            token_type_ids: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            kw: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "output_hidden_states": True,
                "return_dict": True,
            }
            if self.use_token_type_ids and token_type_ids is not None:
                kw["token_type_ids"] = token_type_ids

            out = self.base(**kw)
            hs = out.hidden_states
            h_last = hs[-1].float()
            h_mid = 0.5 * (hs[max(1, len(hs) - 4)].float() + hs[max(1, len(hs) // 2)].float())

            sa = seg_a.unsqueeze(-1).float()
            sb = seg_b.unsqueeze(-1).float()
            oa = open_a.unsqueeze(-1).float()
            ob = open_b.unsqueeze(-1).float()

            len_a = torch.clamp(sa.sum(dim=1), min=1.0)
            len_b = torch.clamp(sb.sum(dim=1), min=1.0)
            mean_a = (h_last * sa).sum(dim=1) / len_a
            mean_b = (h_last * sb).sum(dim=1) / len_b
            mid_a = (h_mid * sa).sum(dim=1) / len_a
            mid_b = (h_mid * sb).sum(dim=1) / len_b
            op32_a = (h_last * oa).sum(dim=1) / torch.clamp(oa.sum(dim=1), min=1.0)
            op32_b = (h_last * ob).sum(dim=1) / torch.clamp(ob.sum(dim=1), min=1.0)

            raw_sal = self.attn_vec(h_last.to(self.attn_vec.weight.dtype)).float().squeeze(-1)
            wa = torch.softmax(raw_sal.masked_fill(seg_a <= 0.5, -1.0e4), dim=-1).unsqueeze(-1)
            wb = torch.softmax(raw_sal.masked_fill(seg_b <= 0.5, -1.0e4), dim=-1).unsqueeze(-1)
            attn_a = (h_last * wa).sum(dim=1)
            attn_b = (h_last * wb).sum(dim=1)

            cls_v = h_last[:, 0, :]
            log_ratio = torch.log((len_a + 4.0) / (len_b + 4.0))
            cat = torch.cat(
                [cls_v, mean_a - mean_b, op32_a - op32_b, attn_a - attn_b, mid_a - mid_b, mean_a * mean_b, log_ratio],
                dim=-1,
            ).to(self.head_pairs.weight.dtype)
            z = self.proj(cat)
            scale = torch.clamp(self.logit_scale.exp().to(z.dtype), min=1.0, max=24.0)
            return scale * self.head_pairs(z)

        def forward_antisymmetric_batches(
            self,
            batch_ij: Dict[str, torch.Tensor],
            batch_ji: Dict[str, torch.Tensor],
        ) -> torch.Tensor:
            """
            Evaluates both `(x_i, x_j)` and `(x_j, x_i)` and returns exact order-antisymmetric score:
              `s_{ab}(x_i, x_j) = 0.5 * (f_{ab}(x_i, x_j) - f_{ab}(x_j, x_i))`
            """
            f_ij = self.forward_directed(
                batch_ij["input_ids"],
                batch_ij["attention_mask"],
                batch_ij["seg_a"],
                batch_ij["seg_b"],
                batch_ij["open_a"],
                batch_ij["open_b"],
                batch_ij.get("token_type_ids"),
            )
            f_ji = self.forward_directed(
                batch_ji["input_ids"],
                batch_ji["attention_mask"],
                batch_ji["seg_a"],
                batch_ji["seg_b"],
                batch_ji["open_a"],
                batch_ji["open_b"],
                batch_ji.get("token_type_ids"),
            )
            return 0.5 * (f_ij - f_ji)

        def score_text_pairs(
            self,
            tok: Any,
            texts_i: Sequence[str],
            texts_j: Sequence[str],
            device: torch.device,
            max_length: int = 384,
        ) -> torch.Tensor:
            b_ij_np = tokenize_cross_passage_pairs_np(tok, texts_i, texts_j, max_length=max_length)
            b_ji_np = tokenize_cross_passage_pairs_np(tok, texts_j, texts_i, max_length=max_length)
            b_ij = {k: torch.as_tensor(v, device=device) for k, v in b_ij_np.items()}
            b_ji = {k: torch.as_tensor(v, device=device) for k, v in b_ji_np.items()}
            if device.type == "cuda":
                has_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
                mod_name = str(getattr(getattr(self.base, "config", None), "_name_or_path", "")).lower()
                if has_bf16 or ("deberta" not in mod_name):
                    amp_dt = torch.bfloat16 if has_bf16 else torch.float16
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        return self.forward_antisymmetric_batches(b_ij, b_ji)
            return self.forward_antisymmetric_batches(b_ij, b_ji)


    def compute_torch_pair_and_triplet_loss(
        s_pairs: Optional[torch.Tensor],
        pair_k28: Optional[torch.Tensor],
        pair_signs: Optional[torch.Tensor],
        pair_weights: Optional[torch.Tensor],
        s_trip_edges: Optional[torch.Tensor],
        trip_k_triples: Optional[Sequence[Tuple[int, int, int]]],
        trip_true_perm: Optional[Sequence[int]],
        lam_curl: float = 0.05,
        pair_loss_weight: float = 0.55,
    ) -> torch.Tensor:
        """
        Differentiable PyTorch objective matching `NumpyCrossPassageTwinModel.pair_and_triplet_loss_and_grad`:
          - Pairwise Swap Logistic Loss on `(x_i, x_j)` (`w_q1 = 1.30` when Q1-short-cropped)
          - Triplet `3! = 6` Exact Permutation Cross-Entropy + Cyclic Curl Penalty eliminating 3-cycles!
        """
        has_p = s_pairs is not None and pair_k28 is not None and len(pair_k28) > 0
        has_t = s_trip_edges is not None and trip_k_triples is not None and len(trip_k_triples) > 0
        w_p = float(pair_loss_weight) if (has_p and has_t) else (1.0 if has_p else 0.0)
        w_t = (1.0 - w_p) if has_t else 0.0

        loss_total = None
        if has_p:
            assert s_pairs is not None and pair_k28 is not None and pair_signs is not None and pair_weights is not None
            rows = torch.arange(s_pairs.shape[0], device=s_pairs.device)
            margins = pair_signs * s_pairs[rows, pair_k28]
            wn = pair_weights / torch.clamp(pair_weights.sum(), min=1e-8)
            lp = (wn * F.softplus(-margins)).sum()
            loss_total = w_p * lp

        if has_t:
            assert s_trip_edges is not None and trip_k_triples is not None and trip_true_perm is not None
            perms_t = torch.as_tensor(PERMS_3, dtype=torch.long, device=s_trip_edges.device)
            lt_list = []
            for m_i, ((kab, kac, kbc), true_pi) in enumerate(zip(trip_k_triples, trip_true_perm)):
                e01 = s_trip_edges[3 * m_i + 0]
                e02 = s_trip_edges[3 * m_i + 1]
                e12 = s_trip_edges[3 * m_i + 2]
                z0 = torch.zeros((), dtype=s_trip_edges.dtype, device=s_trip_edges.device)

                def _m3(v01: torch.Tensor, v02: torch.Tensor, v12: torch.Tensor) -> torch.Tensor:
                    r0 = torch.stack([z0, v01, v02])
                    r1 = torch.stack([-v01, z0, v12])
                    r2 = torch.stack([-v02, -v12, z0])
                    return torch.stack([r0, r1, r2])

                Sab = _m3(e01[kab], e02[kab], e12[kab])
                Sac = _m3(e01[kac], e02[kac], e12[kac])
                Sbc = _m3(e01[kbc], e02[kbc], e12[kbc])

                en = Sab[perms_t[:, 0], perms_t[:, 1]] + Sac[perms_t[:, 0], perms_t[:, 2]] + Sbc[perms_t[:, 1], perms_t[:, 2]]
                l_perm = (torch.logsumexp(en, dim=0) - en[int(true_pi)]) / 3.0
                c_pen = (
                    (e01[kab] + e12[kab] - e02[kab]) ** 2
                    + (e01[kac] + e12[kac] - e02[kac]) ** 2
                    + (e01[kbc] + e12[kbc] - e02[kbc]) ** 2
                ) / 3.0
                lt_list.append(l_perm + float(lam_curl) * c_pen)

            lt = torch.stack(lt_list).mean()
            loss_total = (w_t * lt) if loss_total is None else (loss_total + w_t * lt)

        assert loss_total is not None
        return loss_total


# =============================================================================
# 6. Stage I/J Hodge-Ready `.npz` Edge Pack Builder & `CrossEncoderHodgeEdgeLookup`
# =============================================================================

def build_blind_group_edge_arrays(
    groups: Sequence[Sequence[int]],
    n_rows: int,
    pair_scorer_fn: Callable[[List[str], List[str]], np.ndarray],
    texts: Sequence[str],
    pair_rms_scale_28: np.ndarray,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Scores ALL `(|G| choose 2)` unordered pairs `(u < v)` inside every blind `LatentPromptClusterer`
    group `G` (`0` `prompt_id` input; `|G| == 1` singletons produce `0` edges and exact `0.0` `P_within_28`),
    normalizes strictly by Open-Pool-only `pair_rms_scale_28` (`0` `va25` statistics!), and returns pure
    numeric arrays ready for `np.savez_compressed(..., allow_pickle=False)`.
    """
    group_ids = np.full(n_rows, -1, dtype=np.int64)
    u_list: List[int] = []
    v_list: List[int] = []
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

    edge_u = np.asarray(u_list, dtype=np.int32)
    edge_v = np.asarray(v_list, dtype=np.int32)
    n_edges = len(edge_u)
    n_pairs = len(pair_rms_scale_28)
    scale = np.maximum(np.asarray(pair_rms_scale_28, dtype=np.float64), 1e-6)

    raw_scores = np.zeros((n_edges, n_pairs), dtype=np.float64)
    for st in range(0, n_edges, batch_size):
        sl_u = edge_u[st : st + batch_size]
        sl_v = edge_v[st : st + batch_size]
        tx_u = [str(texts[int(i)]) for i in sl_u]
        tx_v = [str(texts[int(j)]) for j in sl_v]
        raw_scores[st : st + batch_size] = np.asarray(pair_scorer_fn(tx_u, tx_v), dtype=np.float64)

    norm_scores = (raw_scores / scale[None, :]).astype(np.float32)

    # Group-mean antisymmetric row projection: P_within[i] = (1 / |G|) * sum_{j in G} s(x_i, x_j)
    # Algebraically sums to 0 within every group G and equals exact 0.0 on |G| == 1 singletons!
    P_within = np.zeros((n_rows, n_pairs), dtype=np.float64)
    g_sizes = np.ones(n_rows, dtype=np.float64)
    for grp in groups:
        if len(grp) >= 2:
            for r in grp:
                g_sizes[int(r)] = float(len(grp))
    if n_edges > 0:
        f64_scores = norm_scores.astype(np.float64)
        np.add.at(P_within, edge_u, f64_scores)
        np.add.at(P_within, edge_v, -f64_scores)
        P_within /= g_sizes[:, None]

    return {
        "group_ids": group_ids,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "edge_scores_28": norm_scores,
        "P_within_28": P_within.astype(np.float32),
    }


def export_hodge_ready_edge_pack_npz(
    out_npz_path: str,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    tr_pack: Dict[str, np.ndarray],
    va_pack: Dict[str, np.ndarray],
    pool_calib_rms_28: np.ndarray,
    blind_te_pack: Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]] = None,
) -> None:
    """
    Writes pure numeric (`allow_pickle=False` verified!) Stage I/J Hodge-ready `.npz` edge pack.
    By default `blind_te_pack` is `None` (`te20` 100% untouched!).
    """
    payload: Dict[str, np.ndarray] = {
        "pairs_28": np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        "primary_6_pairs": np.asarray(PRIMARY_6_BOTTLENECK_PAIRS, dtype=np.int64),
        "twin_focus_10_pairs": np.asarray(TWIN_FOCUS_10_PAIRS, dtype=np.int64),
        "pool_calib_rms_28": np.asarray(pool_calib_rms_28, dtype=np.float32),
        "tr_idx": np.asarray(tr_idx, dtype=np.int64),
        "tr_group_ids": tr_pack["group_ids"],
        "tr_edge_u": tr_pack["edge_u"],
        "tr_edge_v": tr_pack["edge_v"],
        "tr_edge_scores_28": tr_pack["edge_scores_28"],
        "tr_P_within_28": tr_pack["P_within_28"],
        "va_idx": np.asarray(va_idx, dtype=np.int64),
        "va_group_ids": va_pack["group_ids"],
        "va_edge_u": va_pack["edge_u"],
        "va_edge_v": va_pack["edge_v"],
        "va_edge_scores_28": va_pack["edge_scores_28"],
        "va_P_within_28": va_pack["P_within_28"],
    }
    if blind_te_pack is not None:
        te_idx_arr, te_p = blind_te_pack
        payload["te_idx"] = np.asarray(te_idx_arr, dtype=np.int64)
        payload["te_group_ids"] = te_p["group_ids"]
        payload["te_edge_u"] = te_p["edge_u"]
        payload["te_edge_v"] = te_p["edge_v"]
        payload["te_edge_scores_28"] = te_p["edge_scores_28"]
        payload["te_P_within_28"] = te_p["P_within_28"]

    os.makedirs(os.path.dirname(os.path.abspath(out_npz_path)), exist_ok=True)
    np.savez_compressed(out_npz_path, **payload)


class CrossEncoderHodgeEdgeLookup:
    """
    O(1) skew-symmetric lookup & `stage_i_hodge_permutation_router.hodge_permutation_design` adapter
    for `stage_j_cross_encoder_twins_edges.npz` (`allow_pickle=False`).

    Guarantees:
      - `score_pair(split, r, r, pair_ab) == 0.0` identically
      - `score_pair(split, rj, ri, pair_ab) == -score_pair(split, ri, rj, pair_ab)` identically (`0.0` residual)
      - Exact invariance to unsorted clade ordering `ch_c` inside `hodge_permutation_design`
      - Bitwise singleton (`|G| == 1`) passthrough (`0` edges)
    """

    def __init__(self, npz_path: str) -> None:
        with np.load(npz_path, allow_pickle=False) as d:
            self.pairs_28: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in d["pairs_28"]]
            self.pair_to_col: Dict[Tuple[int, int], int] = {ab: i for i, ab in enumerate(self.pairs_28)}
            self.pool_calib_rms_28: np.ndarray = d["pool_calib_rms_28"].astype(np.float64)
            self.splits: Dict[str, Dict[str, Any]] = {}
            for sp in ("tr", "va", "te"):
                if f"{sp}_edge_u" not in d.files:
                    continue
                eu = d[f"{sp}_edge_u"]
                ev = d[f"{sp}_edge_v"]
                sc = d[f"{sp}_edge_scores_28"]
                edge_index: Dict[Tuple[int, int], int] = {
                    (int(u), int(v)): idx for idx, (u, v) in enumerate(zip(eu, ev))
                }
                self.splits[sp] = {
                    "idx": d[f"{sp}_idx"].copy(),
                    "group_ids": d[f"{sp}_group_ids"].copy(),
                    "scores": sc.copy(),
                    "P_within_28": d[f"{sp}_P_within_28"].copy(),
                    "edge_index": edge_index,
                }

    def score_pair(self, split: str, row_1: int, row_2: int, pair_ab: Tuple[int, int]) -> float:
        """
        Returns signed cross-encoder edge score favoring `(row_1 -> a, row_2 -> b)` over `(row_1 -> b, row_2 -> a)`.
        """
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
        return float(sign_cls * sign_row * float(sp_d["scores"][e_idx, col]))

    def make_hodge_edge_fn(
        self,
        split: str,
        g_rows: np.ndarray,
        ch_r_loc: np.ndarray,
        ch_c: Sequence[int],
        idx_map: Dict[Tuple[int, int, int], Tuple[int, int, int]],
        channel_id: int,
        n_params: int,
        base_edge_fn: Optional[Callable[[int, int, int, int], np.ndarray]] = None,
    ) -> Callable[[int, int, int, int], np.ndarray]:
        """
        Builds an `edge_feature_fn(ua, ub, ri, rj)` directly compatible with
        `stage_i_hodge_permutation_router.hodge_permutation_design(Sa_sub, edge_fn)`.
        """
        r_abs = np.asarray(g_rows, dtype=np.int64)[np.asarray(ch_r_loc, dtype=np.int64)]
        ch_c_tup = tuple(int(c) for c in ch_c)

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
            val = self.score_pair(split, r1, r2, p_key)
            if val != 0.0 and (int(channel_id), p_key[0], p_key[1]) in idx_map:
                ig, ic, ip = idx_map[(int(channel_id), p_key[0], p_key[1])]
                vec[ig] += val
                vec[ic] += val
                vec[ip] += val
            return vec

        return _efn


# =============================================================================
# 7. Colab GPU Self-Bootstrapping Loader, Trainer & Stage I/J `.npz` Exporter
# =============================================================================

def load_or_bootstrap_open_pool_270k(comp_df: Any, cache_dir: str = "/content/vox_full_cache") -> Any:
    """
    Loads `/content/vox_full_cache/pool_full_index.parquet` if present, or self-bootstraps all
    `270,528` clean deduplicated zero-overlap Open Pool passages directly from KaggleHub on a fresh Colab VM.
    """
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    pool_idx_path = os.path.join(cache_dir, "pool_full_index.parquet")
    valid_models = set(comp_df["model"].astype(str).unique())

    cands = [pool_idx_path] + sorted(glob.glob("/content/**/*open*pool*.parquet", recursive=True))
    for pq_path in cands:
        if os.path.exists(pq_path):
            df = pd.read_parquet(pq_path)
            if {"text", "model", "prompt_canon"}.issubset(df.columns) and len(df) >= 20000:
                df = df[df["model"].isin(valid_models)].reset_index(drop=True)
                print(f"[Stage J] Loaded cached Open Pool index: {pq_path} ({len(df):,} rows)", flush=True)
                return df

    import subprocess
    import pyarrow.parquet as pq_mod

    print("[Stage J] Bootstrapping 270,528 Open Pool from KaggleHub (`crtproduction/name-that-llm-open-pool`)...", flush=True)
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
        import kagglehub  # type: ignore[import-not-found]

    pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
    hits = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"ntl_open_pool.parquet not found under {pdir}")
    raw_pq = hits[0]
    avail = set(pq_mod.ParquetFile(raw_pq).schema.names)
    cols = [
        c
        for c in (
            "id", "text", "model", "prompt_canon", "match_weight",
            "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen",
        )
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
    print(f"[Stage J] Cached zero-overlap Open Pool index -> {pool_idx_path} ({len(pdf):,} rows)", flush=True)
    return pdf


def train_one_cross_encoder_gpu(
    tag: str,
    repo_candidates: Sequence[str],
    pool_index: Dict[str, Any],
    device: Any,
    n_steps: int = 1800,
    pair_batch_size: int = 16,
    triplet_batch_size: int = 4,
    lr_backbone: float = 2.4e-5,
    max_pair_len: int = 384,
    crop_prob_q1: float = 0.40,
    seed: int = 42,
) -> Optional[Tuple[str, Any, Any, Dict[str, Any]]]:
    """
    Fine-tunes a bidirectional Cross-Passage Twin-Attention model (`trust_remote_code=False`!)
    strictly on matched Open Pool pairs & twin triplets (`0` `train.csv` rows in gradient descent!).
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for Colab GPU fine-tuning.")
    from transformers import AutoModel, AutoTokenizer

    t_st = time.time()
    tok, base_mod, used_repo = None, None, None
    for cand in repo_candidates:
        try:
            print(f"\n[Stage J `{tag}`] Loading `{cand}` (trust_remote_code=False)...", flush=True)
            tok = AutoTokenizer.from_pretrained(cand, trust_remote_code=False)
            base_mod = AutoModel.from_pretrained(cand, trust_remote_code=False).float()
            used_repo = cand
            break
        except Exception as exc:
            print(f"  [Skip `{cand}`]: {type(exc).__name__}: {exc}", flush=True)
            tok, base_mod = None, None

    if tok is None or base_mod is None or used_repo is None:
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)
    d_hid = int(base_mod.config.hidden_size)
    model = CrossPassageTwinEncoder(base_mod, d_hidden=d_hid, n_pairs=len(INTRA_28_PAIRS), d_emb=384).to(device)
    if d_hid >= 1024 and hasattr(model.base, "gradient_checkpointing_enable"):
        model.base.gradient_checkpointing_enable()

    decay_b, nodecay_b, head_p = [], [], []
    for nm, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        if not nm.startswith("base."):
            head_p.append(prm)
        elif any(nd in nm.lower() for nd in ("bias", "layernorm", "layer_norm")):
            nodecay_b.append(prm)
        else:
            decay_b.append(prm)

    opt = torch.optim.AdamW(
        [
            {"params": decay_b, "lr": lr_backbone, "weight_decay": 0.02},
            {"params": nodecay_b, "lr": lr_backbone, "weight_decay": 0.0},
            {"params": head_p, "lr": lr_backbone * 8.0, "weight_decay": 0.01},
        ]
    )

    grad_accum = 2
    n_opt = max(1, (n_steps + grad_accum - 1) // grad_accum)
    warm = max(15, int(0.08 * n_opt))

    def _lr_fn(st_o: int) -> float:
        if st_o < warm:
            return float(st_o + 1) / float(warm)
        pr = min(1.0, float(st_o - warm) / float(max(n_opt - warm, 1)))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    use_cuda = device.type == "cuda"
    has_bf16 = bool(use_cuda and torch.cuda.get_device_capability(device)[0] >= 8)
    # DeBERTa-v3 pretrained LayerNorm scales can overflow IEEE fp16 (max 65504) on T4 (sm_75);
    # use bf16 on Ampere+ and clean fp32 for DeBERTa-v3 on T4 while keeping fp16 for RoBERTa/ModernBERT!
    use_amp = bool(use_cuda and (has_bf16 or ("deberta" not in used_repo.lower())))
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    clean_texts = pool_index["clean_texts"]
    tr_pairs = pool_index["train_pairs"]
    tr_pw = pool_index["train_pair_probs"]
    tr_trips = pool_index["train_triplets"]
    tr_tw = pool_index["train_triplet_probs"]
    rng = np.random.default_rng(seed)

    model.train()
    opt.zero_grad(set_to_none=True)
    run_loss = 0.0

    for st_i in range(n_steps):
        p_picks = rng.choice(len(tr_pairs), size=min(pair_batch_size, len(tr_pairs)), replace=True, p=tr_pw)
        p_t1: List[str] = []
        p_t2: List[str] = []
        p_k28 = np.empty(len(p_picks), dtype=np.int64)
        p_sgn = np.empty(len(p_picks), dtype=np.float32)
        p_wt = np.empty(len(p_picks), dtype=np.float32)

        for bi, idx_p in enumerate(p_picks):
            ra, rb, k28 = int(tr_pairs[idx_p, 0]), int(tr_pairs[idx_p, 1]), int(tr_pairs[idx_p, 2])
            cropped_ab, was_q1 = maybe_q1_short_crop_siblings(
                (clean_texts[ra], clean_texts[rb]), rng, crop_prob=crop_prob_q1, min_words=36, max_words=65
            )
            if rng.random() < 0.5:
                p_t1.append(cropped_ab[0])
                p_t2.append(cropped_ab[1])
                p_sgn[bi] = 1.0
            else:
                p_t1.append(cropped_ab[1])
                p_t2.append(cropped_ab[0])
                p_sgn[bi] = -1.0
            p_k28[bi] = k28
            p_wt[bi] = 1.30 if was_q1 else 1.00

        t_i_all: List[str] = []
        t_j_all: List[str] = []
        t_ktri: List[Tuple[int, int, int]] = []
        t_true_p: List[int] = []
        if len(tr_trips) > 0 and triplet_batch_size > 0:
            t_picks = rng.choice(len(tr_trips), size=min(triplet_batch_size, len(tr_trips)), replace=True, p=tr_tw)
            for idx_t in t_picks:
                ra, rb, rc, kab, kac, kbc = [int(x) for x in tr_trips[idx_t]]
                cr_abc, _ = maybe_q1_short_crop_siblings(
                    (clean_texts[ra], clean_texts[rb], clean_texts[rc]),
                    rng,
                    crop_prob=crop_prob_q1,
                    min_words=36,
                    max_words=65,
                )
                # Pick random true assignment pi: class (a, b, c) -> passage row (pi[0], pi[1], pi[2])
                pi_idx = int(rng.integers(0, 6))
                pi = PERMS_3[pi_idx]
                slots = ["", "", ""]
                slots[int(pi[0])] = cr_abc[0]
                slots[int(pi[1])] = cr_abc[1]
                slots[int(pi[2])] = cr_abc[2]
                t_i_all.extend([slots[0], slots[0], slots[1]])
                t_j_all.extend([slots[1], slots[2], slots[2]])
                t_ktri.append((kab, kac, kbc))
                t_true_p.append(pi_idx)

        all_1 = p_t1 + t_i_all
        all_2 = p_t2 + t_j_all
        b_ij_np = tokenize_cross_passage_pairs_np(tok, all_1, all_2, max_length=max_pair_len)
        b_ji_np = tokenize_cross_passage_pairs_np(tok, all_2, all_1, max_length=max_pair_len)
        b_ij = {k: torch.as_tensor(v, device=device) for k, v in b_ij_np.items()}
        b_ji = {k: torch.as_tensor(v, device=device) for k, v in b_ji_np.items()}

        ctx = torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp) if use_cuda else torch.amp.autocast("cpu", enabled=False)
        with ctx:
            s_all = model.forward_antisymmetric_batches(b_ij, b_ji)
            n_p = len(p_t1)
            s_p = s_all[:n_p]
            s_t = s_all[n_p:] if len(t_ktri) > 0 else None
            loss = compute_torch_pair_and_triplet_loss(
                s_p,
                torch.as_tensor(p_k28, dtype=torch.long, device=device),
                torch.as_tensor(p_sgn, dtype=torch.float32, device=device),
                torch.as_tensor(p_wt, dtype=torch.float32, device=device),
                s_t,
                t_ktri,
                t_true_p,
            ) / float(grad_accum)

        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            run_loss += float(loss.detach().item()) * float(grad_accum)

        if ((st_i + 1) % grad_accum == 0) or ((st_i + 1) == n_steps):
            prev_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_sc):
                sched.step()

        if (st_i + 1) % 100 == 0 or (st_i + 1) == n_steps:
            denom = 100.0 if (st_i + 1) % 100 == 0 else float((st_i + 1) % 100)
            print(
                f"  [`{tag}` Step {st_i+1:4d}/{n_steps}] loss={run_loss/max(denom,1.0):.4f} elapsed={time.time()-t_st:.1f}s",
                flush=True,
            )
            run_loss = 0.0

    model.eval()
    # Evaluate & compute per-pair RMS scale STRICTLY on disjoint held-out Open Pool `calib_pairs`!
    ca_pairs = pool_index["calib_pairs"]
    rms_sq_sum = np.zeros(len(INTRA_28_PAIRS), dtype=np.float64)
    rms_cnt = np.zeros(len(INTRA_28_PAIRS), dtype=np.int64)
    pair_oks: Dict[int, List[bool]] = defaultdict(list)

    # Cap per-pair calibration evaluations for fast <25s OOS calibration pass
    selected_cal: List[Tuple[int, int, int]] = []
    per_k_seen: Dict[int, int] = defaultdict(int)
    for ra, rb, k28 in ca_pairs:
        ki = int(k28)
        if per_k_seen[ki] < 160:
            selected_cal.append((int(ra), int(rb), ki))
            per_k_seen[ki] += 1

    with torch.inference_mode():
        bs_eval = 64
        for st in range(0, len(selected_cal), bs_eval):
            chunk = selected_cal[st : st + bs_eval]
            tx_a = [clean_texts[c[0]] for c in chunk]
            tx_b = [clean_texts[c[1]] for c in chunk]
            s_mat = model.score_text_pairs(tok, tx_a, tx_b, device=device, max_length=352).float().cpu().numpy()
            if not np.all(np.isfinite(s_mat)):
                raise RuntimeError(f"Non-finite calibration scores detected in `{tag}` ({used_repo})!")
            for bi, (_, _, ki) in enumerate(chunk):
                val = float(s_mat[bi, ki])
                rms_sq_sum[ki] += val * val
                rms_cnt[ki] += 1
                pair_oks[ki].append(val > 0.0)

    global_rms = math.sqrt(float(np.sum(rms_sq_sum)) / float(max(int(np.sum(rms_cnt)), 1)))
    global_rms = max(global_rms, 0.25)
    pair_rms_28 = np.empty(len(INTRA_28_PAIRS), dtype=np.float64)
    for k28 in range(len(INTRA_28_PAIRS)):
        if rms_cnt[k28] >= 12:
            pair_rms_28[k28] = max(math.sqrt(rms_sq_sum[k28] / float(rms_cnt[k28])), 0.20)
        else:
            pair_rms_28[k28] = global_rms

    cal_primary_acc = {}
    for ca, cb in PRIMARY_6_BOTTLENECK_PAIRS:
        k28 = PAIR_TO_K28[(ca, cb)]
        if pair_oks[k28]:
            cal_primary_acc[f"{SORTED_18_MODELS[ca]} <-> {SORTED_18_MODELS[cb]}"] = round(
                float(np.mean(pair_oks[k28])) * 100.0, 2
            )

    info = {
        "tag": tag,
        "repo": used_repo,
        "n_steps": n_steps,
        "open_pool_calib_primary6_swap_pct": cal_primary_acc,
        "pair_rms_28": pair_rms_28,
        "elapsed_sec": round(time.time() - t_st, 2),
    }
    print(f"  [`{tag}` ({used_repo}) OpenPool-OOS Primary6={cal_primary_acc}]", flush=True)
    return used_repo, tok, model, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="/content/train.csv")
    ap.add_argument("--out-dir", default="/content/vox_full_results")
    ap.add_argument("--cache-dir", default="/content/vox_full_cache")
    ap.add_argument("--n-steps", type=int, default=1800)
    ap.add_argument("--n-calib-prompts", type=int, default=900)
    ap.add_argument("--crop-prob-q1", type=float, default=0.40)
    ap.add_argument("--backbones", default="deberta_v3_base,roberta_large")
    ap.add_argument(
        "--report-va25-diagnostics",
        action="store_true",
        help="Optional read-only va25 swap diagnostic print AFTER frozen export (0 va25 fit/selection).",
    )
    ap.add_argument(
        "--export-blind-holdout-edges",
        action="store_true",
        help="Disabled by default (te20 100% untouched during Stage J development!).",
    )
    args = ap.parse_args()

    if not HAS_TORCH:
        raise RuntimeError("Colab GPU execution requires PyTorch + Transformers.")

    import pandas as pd
    from sklearn.metrics import adjusted_rand_score
    from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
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
    tr_idx, va_idx, _te_idx_reserved = make_split_55_25_20(comp_df, seed=42)
    classes = tuple(sorted(comp_df["model"].astype(str).unique()))
    assert classes == SORTED_18_MODELS, f"Unexpected model list: {classes}"
    c2i = {m: i for i, m in enumerate(SORTED_18_MODELS)}

    # Load all 270,528 clean deduplicated Open Pool passages (0 train.csv overlap!)
    pool_df = load_or_bootstrap_open_pool_270k(comp_df, cache_dir=args.cache_dir)
    pool_models = np.array([c2i[str(m)] for m in pool_df["model"].astype(str)], dtype=np.int64)
    pool_index = index_open_pool_pairs_and_triplets(
        pool_texts=pool_df["text"].astype(str).tolist(),
        pool_models=pool_models,
        pool_prompts=pool_df["prompt_canon"].astype(str).tolist(),
        comp_texts_for_dedup=comp_df["text"].astype(str).tolist(),
        n_calib_prompts=args.n_calib_prompts,
        seed=202605,
    )
    print(
        f"[Stage J] Indexed Open Pool (`0` train.csv in SGD): "
        f"clean_rows={len(pool_index['clean_texts']):,} | train_prompts={pool_index['n_train_prompts']:,} "
        f"(pairs={len(pool_index['train_pairs']):,}, triplets={len(pool_index['train_triplets']):,}) | "
        f"calib_prompts={pool_index['n_calib_prompts']:,}",
        flush=True,
    )
    del pool_df
    gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    bs_p = 24 if vram_gb >= 22.0 else 16
    bs_t = 6 if vram_gb >= 22.0 else 4
    max_tr_len = 384 if vram_gb >= 22.0 else 280
    max_inf_len = 416 if vram_gb >= 22.0 else 312
    inf_bs = 160

    backbone_catalog: Dict[str, Tuple[Tuple[str, ...], float, int]] = {
        "deberta_v3_base": (("microsoft/deberta-v3-base", "answerdotai/ModernBERT-base"), 2.6e-5, 42),
        "modernbert_base": (("answerdotai/ModernBERT-base", "FacebookAI/roberta-base"), 3.2e-5, 42),
        "roberta_base": (("FacebookAI/roberta-base", "roberta-base"), 3.0e-5, 137),
        "roberta_large": (("FacebookAI/roberta-large", "roberta-large"), 1.8e-5, 137),
    }
    wanted_tags = [t.strip() for t in args.backbones.split(",") if t.strip() in backbone_catalog]
    if not wanted_tags:
        wanted_tags = ["deberta_v3_base"]

    # Blind text-only prompt recovery on tr55 and va25 (0 prompt_id input at inference, 0 te20 touch!)
    texts_tr = comp_df["text"].iloc[tr_idx].astype(str).tolist()
    texts_va = comp_df["text"].iloc[va_idx].astype(str).tolist()
    p_va_diag = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    clusterer = LatentPromptClusterer(max_group_size=len(SORTED_18_MODELS))
    _, groups_tr, _ = clusterer.cluster_from_affinity(clusterer.compute_affinity_matrix(texts_tr))
    cid_va, groups_va, _ = clusterer.cluster_from_affinity(clusterer.compute_affinity_matrix(texts_va))
    va_ari = float(adjusted_rand_score(p_va_diag, cid_va))
    print(f"[Stage J] Blind LatentPromptClusterer va25 ARI={va_ari:.4f} ({len(groups_va)} groups)", flush=True)

    tr_packs: List[Dict[str, np.ndarray]] = []
    va_packs: List[Dict[str, np.ndarray]] = []
    te_packs: List[Dict[str, np.ndarray]] = []
    rms_list: List[np.ndarray] = []
    enc_summaries: List[Dict[str, Any]] = []

    texts_te_blind: Optional[List[str]] = None
    groups_te_blind: Optional[List[List[int]]] = None
    if args.export_blind_holdout_edges:
        texts_te_blind = comp_df["text"].iloc[_te_idx_reserved].astype(str).tolist()
        _, groups_te_blind, _ = clusterer.cluster_from_affinity(clusterer.compute_affinity_matrix(texts_te_blind))

    for tag in wanted_tags:
        cands, lr_b, sd = backbone_catalog[tag]
        res = train_one_cross_encoder_gpu(
            tag=tag,
            repo_candidates=cands,
            pool_index=pool_index,
            device=device,
            n_steps=args.n_steps,
            pair_batch_size=bs_p,
            triplet_batch_size=bs_t,
            lr_backbone=lr_b,
            max_pair_len=max_tr_len,
            crop_prob_q1=args.crop_prob_q1,
            seed=sd,
        )
        if res is None:
            continue
        _, tok, model, info = res
        pair_rms = info.pop("pair_rms_28")
        rms_list.append(pair_rms)
        enc_summaries.append(info)

        @torch.inference_mode()
        def _gpu_scorer(tx_u: List[str], tx_v: List[str]) -> np.ndarray:
            return model.score_text_pairs(tok, tx_u, tx_v, device=device, max_length=max_inf_len).float().cpu().numpy()

        tr_packs.append(
            build_blind_group_edge_arrays(groups_tr, len(texts_tr), _gpu_scorer, texts_tr, pair_rms, batch_size=inf_bs)
        )
        va_packs.append(
            build_blind_group_edge_arrays(groups_va, len(texts_va), _gpu_scorer, texts_va, pair_rms, batch_size=inf_bs)
        )
        if texts_te_blind is not None and groups_te_blind is not None:
            te_packs.append(
                build_blind_group_edge_arrays(
                    groups_te_blind, len(texts_te_blind), _gpu_scorer, texts_te_blind, pair_rms, batch_size=inf_bs
                )
            )

        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not tr_packs:
        raise RuntimeError("No Cross-Passage Twin-Attention backbones succeeded!")

    def _avg_packs(packs: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        base_p = dict(packs[0])
        if len(packs) > 1:
            base_p["edge_scores_28"] = np.mean([p["edge_scores_28"] for p in packs], axis=0).astype(np.float32)
            base_p["P_within_28"] = np.mean([p["P_within_28"] for p in packs], axis=0).astype(np.float32)
        return base_p

    tr_ens = _avg_packs(tr_packs)
    va_ens = _avg_packs(va_packs)
    rms_ens = np.mean(rms_list, axis=0).astype(np.float32)
    blind_te_out = (_te_idx_reserved, _avg_packs(te_packs)) if te_packs else None

    out_npz = os.path.join(args.out_dir, "stage_j_cross_encoder_twins_edges.npz")
    export_hodge_ready_edge_pack_npz(
        out_npz_path=out_npz,
        tr_idx=tr_idx,
        va_idx=va_idx,
        tr_pack=tr_ens,
        va_pack=va_ens,
        pool_calib_rms_28=rms_ens,
        blind_te_pack=blind_te_out,
    )

    summary: Dict[str, Any] = {
        "encoders": enc_summaries,
        "n_open_pool_clean_rows": len(pool_index["clean_texts"]),
        "n_open_pool_train_prompts": pool_index["n_train_prompts"],
        "n_open_pool_calib_prompts": pool_index["n_calib_prompts"],
        "q1_short_crop_prob": float(args.crop_prob_q1),
        "q1_short_crop_word_range": [36, 65],
        "zero_train_csv_in_sgd": True,
        "zero_va25_rms_normalization": True,
        "te20_touched": bool(args.export_blind_holdout_edges),
        "va25_blind_cluster_ari": round(va_ari, 4),
        "tr_blind_edges": int(len(tr_ens["edge_u"])),
        "va_blind_edges": int(len(va_ens["edge_u"])),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if args.report_va25_diagnostics:
        lookup = CrossEncoderHodgeEdgeLookup(out_npz)
        y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
        by_pva: Dict[str, Dict[int, int]] = defaultdict(dict)
        for loc_i, pid in enumerate(p_va_diag):
            by_pva[str(pid)][int(y_va[loc_i])] = loc_i
        va_diag = {}
        for ca, cb in PRIMARY_6_BOTTLENECK_PAIRS:
            oks = [
                lookup.score_pair("va", cm[ca], cm[cb], (ca, cb)) > 0.0
                for cm in by_pva.values()
                if ca in cm and cb in cm
            ]
            if oks:
                va_diag[f"{SORTED_18_MODELS[ca]} <-> {SORTED_18_MODELS[cb]}"] = round(float(np.mean(oks)) * 100.0, 2)
        summary["va25_readonly_primary6_swap_pct"] = va_diag
        print(f"[Stage J Read-Only va25 Primary6 Swap] {va_diag}", flush=True)

    out_json = os.path.join(args.out_dir, "stage_j_cross_encoder_twins_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage J] Saved {out_npz} & {out_json} ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
