"""
Stage M — `Qwen3-8B-Base` 4-Bit NF4 `rsLoRA` Open-Pool Voice Reader (`#404` + `#425` Phase-0 Hardened)
=======================================================================================================
Implements all `#404` P0 architecture designs AND all `#424`/`#425` (`docs/STAGE_M_MASTER_TRAINING_PLAN.md`)
Phase-0 release-blocker repairs (`P0-R1..P0-R8`):
  1. **`P0-R1` Hard Retry-Exhaustion Guard**: `execute_atomic_salami_stage` saves uncommitted cursor
     `(s_idx, b_idx)` and raises `RuntimeError` immediately if `max_batch_retries` is exhausted (never
     advances to `b_idx + 1` or silently skips uncommitted rows).
  2. **`P0-R2` Zero Untrained Neural `P28` Blend in CE Mode**: Under `--loss-mode ce`, `pair_lin` receives
     zero gradient, so neural `P28` blend weight is strictly `0.0` (`1.0 * fit_res["P_comp_28"]`) both
     online and in `openpool_multiview_head.npz`.
  3. **`P0-R3 / P0-R4 / P0-R7` Strict Reload Parity (`< 1e-4`, `min_cos > 0.999`) & Explicit Key/Ref Hygiene**:
     - Clears `st.opt = st.sched = st.scaler = None` before post-training extraction and `st.model = None; del st`
       before fresh-model reload so `AtomicTrainState` retains zero GPU references (`#424` Precision 1).
     - Casts `prepare_model_for_kbit_training`-upcast non-4bit `fp32` base buffers/weights (`embed_tokens` +
       `Qwen3RMSNorm`) back to `amp_dtype` via `align_causal_reader_inference_dtypes_` before reference/corpus
       extraction (`#424` Precision 2).
     - Verifies exact non-base head & PEFT `lora_` key sets via `verify_and_load_head_and_adapter_keys`
       (no blind `strict=False`) and enforces `max_abs_diff < 1e-4` AND `min_row_cosine > 0.999`.
  4. **`P0-R5` BF16 Grad-Norm Finiteness Gate**: Checks `bool(tm.isfinite(grad_norm))` from `clip_grad_norm_`
     before stepping optimizer (critical on BF16 L4/A100 where `GradScaler` is disabled).
  5. **Exact Within-Subset FWL Residual & Session-Delta Resume `pass/s`**:
     - `_solve_exact_fwl_centroids` computes `res_e = Xt - (mu_cls[yw] - M_gmean[pw])` matching
       `stage_m_set_transformer_and_domain_adapt.py:137-141`.
     - Slice-end telemetry divides session deltas `(st.rows_committed - init_committed)` by session elapsed time.
  6. **`P0-R6 / P0-R8` Immutable `data_manifest.json`, 2-Gen Atomic Checkpoints, `65/35` Long-Window Sampling & CLI**:
     - Pins & verifies `data_manifest.json` (`raw_parquet_sha256`, `purified_parquet_sha256`, `clean_row_count`,
       `class_counts`, all `153` unordered pair co-occurrences, `split_membership_hashes`; fail-closed on mismatch).
     - Retains 2 verified atomic checkpoint generations (`ckpt.pt` + `ckpt.pt.prev`) with `run_id`,
       `dataset_fingerprint`, `partition_fingerprint`, `training_config_hash`, `base_revision`, `tokenizer_revision`
       (`manifest_revision: 2`).
     - Tokenizes training passages without truncation and samples opening (`p=0.65`) / closing (`p=0.35`) windows
       when `len(seq) > max_train_len`, matching `0.65 * head + 0.35 * tail` inference.
     - Supports `--offline-only`, `--eval-bs`, `--micro-bs`, `--max-tr-l`, `--run-id`, `--require-drive`,
       `--data-manifest`, explicit CPU+CUDA RNG seeding, and `qwen3_4b` in `BACKBONE_CATALOG`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import glob
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cholesky, eigh, solve
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
for _p in (os.path.join(REPO_ROOT, "src"), "/content/NameThatLLM/src", "/content/src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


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

CLADE_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (0, 9, 10, 16),            # Fable_GLM_Kimi
    (1, 2, 3, 4),              # Claude_Opus_Sonnet
    (5, 6, 7, 8),              # Gemini_Family
    (11, 12, 13, 14, 15),      # GPT_Family
)
CLADE1_SET = frozenset(CLADE_GROUPS[0])

INTRA_28_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    sorted((cl[i], cl[j]) for cl in CLADE_GROUPS for i in range(len(cl)) for j in range(i + 1, len(cl)))
)
assert len(INTRA_28_PAIRS) == 28

ALL_153_UNORDERED_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (a, b) for a in range(len(SORTED_18_MODELS)) for b in range(a + 1, len(SORTED_18_MODELS))
)
assert len(ALL_153_UNORDERED_PAIRS) == 153

BACKBONE_CATALOG: Dict[str, Dict[str, Any]] = {
    "qwen3_8b": {
        "pinned_repo": "Qwen/Qwen3-8B-Base",
        "fallback_repos": ("Qwen/Qwen3-8B",),
        "out_stem": "stage_m_qwen3_8b_qlora",
        "lora_r": 16,
        "lora_alpha": 24,
        "lr_lora": 6.0e-5,
        "lr_head": 2.0e-4,
    },
    "qwen3_4b": {
        "pinned_repo": "Qwen/Qwen3-4B-Base",
        "fallback_repos": ("Qwen/Qwen3-4B",),
        "out_stem": "stage_m_qwen3_4b_qlora",
        "lora_r": 16,
        "lora_alpha": 24,
        "lr_lora": 7.5e-5,
        "lr_head": 2.2e-4,
    },
    "qwen25_14b": {
        "pinned_repo": "Qwen/Qwen2.5-14B",
        "fallback_repos": ("Qwen/Qwen2.5-14B-Instruct",),
        "out_stem": "stage_m_qwen25_14b_qlora",
        "lora_r": 16,
        "lora_alpha": 24,
        "lr_lora": 5.0e-5,
        "lr_head": 1.8e-4,
    },
    "gemma2_9b": {
        "pinned_repo": "google/gemma-2-9b",
        "fallback_repos": ("google/gemma-2-9b-it",),
        "out_stem": "stage_m_gemma2_9b_qlora",
        "lora_r": 16,
        "lora_alpha": 24,
        "lr_lora": 5.5e-5,
        "lr_head": 1.8e-4,
    },
}


# =============================================================================
# 1. Seeding, Hashing, 70/10/10/10 + 65/35 Cropping, Manifest & 3-Way Partition
# =============================================================================

def seed_everything_deterministic(seed: int, torch_mod: Any = None) -> None:
    """Explicit CPU + NumPy + CUDA RNG seeding (`#425` Item 6e)."""
    s_int = int(seed)
    random.seed(s_int)
    np.random.seed(s_int % (2**32 - 1))
    tm = torch_mod if torch_mod is not None else (torch if HAS_TORCH else None)
    if tm is not None and hasattr(tm, "manual_seed"):
        tm.manual_seed(s_int)
        if hasattr(tm, "cuda") and hasattr(tm.cuda, "is_available") and tm.cuda.is_available():
            if hasattr(tm.cuda, "manual_seed_all"):
                tm.cuda.manual_seed_all(s_int)


def canonical_json_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fb:
        while True:
            chunk = fb.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_training_config_hash(cfg: Dict[str, Any]) -> str:
    return canonical_json_sha256(cfg)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def select_reader_b_layer_indices(num_hidden_layers: int) -> Tuple[int, int, int]:
    """Returns 1-indexed `(L_{2/3}, L_{5/6}, L_{final})`, e.g. `(24, 30, 36)` on 36-layer Qwen3-8B."""
    n_l = max(1, int(num_hidden_layers))
    l1 = max(1, int(round((2.0 * n_l) / 3.0)))
    l2 = max(l1, int(round((5.0 * n_l) / 6.0)))
    return l1, l2, n_l


def select_reader_b_extra_eval_layer_indices(num_hidden_layers: int) -> Tuple[int, int]:
    """
    `#456` `Reader B+`: Returns 1-indexed `(L_{1/6}, L_{5/12})`, e.g. `(6, 15)` on 36-layer Qwen3-8B,
    for zero-extra-forward detached eval-only streaming mean-pooled hooks.
    """
    n_l = max(1, int(num_hidden_layers))
    e1 = max(1, min(n_l, int(round(float(n_l) / 6.0))))
    e2 = max(1, min(n_l, int(round((5.0 * float(n_l)) / 12.0))))
    if e2 == e1 and n_l >= 2:
        e2 = min(n_l, e1 + 1)
    return e1, e2


def build_reader_view_names(
    pool_mode: str,
    main_layers: Sequence[int],
    extra_eval_layers: Sequence[int] = (),
) -> Tuple[str, ...]:
    """
    `#456` `Reader B+`: Canonical analytical view names:
      - `reader_a`: `(L36_last, L36_mean, z_norm)` (3 views).
      - `reader_b`: 9 projected `(last, mean, att)` views across `(L24, L30, L36)` + `z_norm` (10 views)
        + optional detached eval-only streaming mean views `(L6_eval_mean, L15_eval_mean)` (12 views).
    """
    if str(pool_mode) == "reader_a":
        l_fin = int(main_layers[-1])
        return (f"L{l_fin}_last", f"L{l_fin}_mean", "z_norm")
    names: List[str] = []
    for l_i in main_layers:
        li = int(l_i)
        names.extend([f"L{li}_last", f"L{li}_mean", f"L{li}_att"])
    names.append("z_norm")
    for e_i in extra_eval_layers:
        names.append(f"L{int(e_i)}_eval_mean")
    return tuple(names)


def maybe_byte_preserving_crop_70_10_10_10(
    text: str,
    rng: np.random.Generator,
    min_words: int = 36,
    max_words: int = 72,
) -> Tuple[str, str]:
    """
    `#404` Item 4: 70% natural full text + 10% byte-preserving opening crop + 10% interior crop
    + 10% closing crop. Preserves 100% of raw newlines, indentation, markdown, and code formatting!
    """
    s = str(text)
    u = float(rng.random())
    if u < 0.70:
        return s, "natural"
    spans = [m.span() for m in re.finditer(r"\S+", s)]
    target_w = int(rng.integers(int(min_words), int(max_words) + 1))
    if len(spans) <= target_w:
        return s, "natural"
    if u < 0.80:
        return s[: spans[target_w - 1][1]], "open"
    if u < 0.90:
        st_w = int(rng.integers(0, len(spans) - target_w + 1))
        return s[spans[st_w][0] : spans[st_w + target_w - 1][1]], "interior"
    return s[spans[len(spans) - target_w][0] :], "close"


def sample_long_token_window_65_35(
    seq: Sequence[int],
    max_train_len: int,
    rng: np.random.Generator,
) -> Tuple[List[int], str]:
    """
    `#425` Item 6b / Plan Section 3.4: For tokenized passages exceeding `max_train_len`,
    sample the opening window with `p = 0.65` and the closing window with `p = 0.35`,
    aligning training exposure with `0.65 * head(384) + 0.35 * tail(384)` inference.
    """
    m_len = max(1, int(max_train_len))
    s_list = list(seq)
    if len(s_list) <= m_len:
        return s_list, "full"
    if float(rng.random()) < 0.65:
        return s_list[:m_len], "head_65"
    return s_list[-m_len:], "tail_35"


def stage_m_spow75_unit_l2_rows(X: np.ndarray) -> np.ndarray:
    """Renamed from `spow75_l2_rows` per `#404` Item 3 to avoid name collisions."""
    Xf = np.asarray(X, dtype=np.float32)
    out = np.empty_like(Xf, dtype=np.float32)
    for st in range(0, len(Xf), 2048):
        sub = Xf[st : st + 2048]
        p = np.sign(sub) * (np.abs(sub) ** 0.75)
        nrm = np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-6)
        out[st : st + 2048] = p / nrm
    return out


def make_prompt_disjoint_kfolds(p_ids: Sequence[Any], n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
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


def partition_open_pool_3way(
    pool_texts: Sequence[str],
    pool_models: Sequence[int],
    pool_prompts: Sequence[str],
    comp_texts_all_2699: Sequence[str],
    head_fit_frac: float = 0.07,
    val_frac: float = 0.03,
    seed: int = 202607,
) -> Dict[str, Any]:
    """
    `#404` P0 Item 3: Splits clean Open Pool strictly by `prompt_canon` into 3 disjoint partitions:
      - `train` (~90%): SGD only.
      - `head_fit` (~7%): PLDA / QDA / fusion / temperature fitting — NEVER enters SGD!
      - `val` (~3%): Completely untouched model selection & quartile BA telemetry!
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
        [(len(cmap), pid, cmap) for pid, cmap in by_prompt.items()],
        key=lambda t: (-t[0], t[1]),
    )
    n_p = len(ranked_prompts)
    rng = np.random.default_rng(seed)
    perm_p = rng.permutation(n_p)
    n_val_p = max(1, int(round(n_p * float(val_frac)))) if n_p >= 10 else max(1, n_p // 10)
    n_hf_p = max(1, int(round(n_p * float(head_fit_frac)))) if n_p >= 10 else max(1, n_p // 5)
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
            _, pid, cmap = ranked_prompts[orig_i]
            cur_r: List[int] = []
            for yc in sorted(cmap.keys()):
                cur_r.append(len(txs))
                txs.append(clean_texts[cmap[yc]])
                ys.append(int(yc))
                gids.append(gid)
                pids.append(pid)
            g_rows.append(np.asarray(cur_r, dtype=np.int64))
        return txs, np.asarray(ys, dtype=np.int64), np.asarray(gids, dtype=np.int64), g_rows, np.asarray(pids, dtype=object)

    tr_tx, tr_y, tr_gid, tr_grows, tr_p = _collect(tr_indices)
    hf_tx, hf_y, _, _, hf_p = _collect(sorted(hf_set))
    va_tx, va_y, _, _, va_p = _collect(sorted(val_set))

    assert len(set(tr_p.tolist()) & set(hf_p.tolist())) == 0
    assert len(set(tr_p.tolist()) & set(va_p.tolist())) == 0
    assert len(set(hf_p.tolist()) & set(va_p.tolist())) == 0

    return {
        "train_texts": tr_tx,
        "train_y": tr_y,
        "train_gid": tr_gid,
        "train_group_rows": tr_grows,
        "train_p": tr_p,
        "head_fit_texts": hf_tx,
        "head_fit_y": hf_y,
        "head_fit_p": hf_p,
        "val_texts": va_tx,
        "val_y": va_y,
        "val_p": va_p,
        "n_total_clean": len(tr_tx) + len(hf_tx) + len(va_tx),
        "n_train_rows": len(tr_tx),
        "n_head_fit_rows": len(hf_tx),
        "n_val_rows": len(va_tx),
    }


def build_or_verify_data_manifest(
    manifest_path: str,
    pool_pack: Dict[str, Any],
    purified_parquet_path: Optional[str] = None,
    raw_parquet_path: Optional[str] = None,
    partition_seed: int = 202607,
) -> Dict[str, Any]:
    """
    `#425` Item 6a / Plan Section 3.1: Pins & verifies immutable `data_manifest.json`
    (`raw_parquet_sha256`, `purified_parquet_sha256`, `clean_row_count`, singleton vs
    multi-model prompt counts, per-class counts, all `153` unordered pair co-occurrences,
    and `split_membership_hashes`). Fails closed (`RuntimeError`) on any mismatch!
    """
    n_cls = len(SORTED_18_MODELS)
    cls_counts_arr = np.zeros(n_cls, dtype=np.int64)
    prompt_to_classes: Dict[str, List[int]] = defaultdict(list)
    split_membership_hashes: Dict[str, str] = {}
    partition_row_counts: Dict[str, int] = {}

    def _hash_unique_pids(pids_seq: Sequence[str]) -> str:
        uniq_sorted = sorted(set(str(p) for p in pids_seq))
        return hashlib.sha256("\n".join(uniq_sorted).encode("utf-8")).hexdigest()[:16]

    for sp in ("train", "head_fit", "val"):
        sp_y = np.asarray(pool_pack[f"{sp}_y"], dtype=np.int64)
        sp_p = [str(p) for p in pool_pack[f"{sp}_p"]]
        partition_row_counts[sp] = int(len(sp_y))
        if len(sp_y) > 0:
            cls_counts_arr += np.bincount(sp_y, minlength=n_cls)
        members = sorted((pid_s, int(yc)) for pid_s, yc in zip(sp_p, sp_y.tolist()))
        split_membership_hashes[sp] = _hash_unique_pids(sp_p)
        for pid_s, yc in members:
            prompt_to_classes[pid_s].append(yc)

    n_total_prompts = len(prompt_to_classes)
    n_singleton_prompts = 0
    n_multimodel_prompts = 0
    pair_mat = np.zeros((n_cls, n_cls), dtype=np.int64)
    for ms in prompt_to_classes.values():
        uniq_m = sorted(set(ms))
        if len(uniq_m) <= 1:
            n_singleton_prompts += 1
        else:
            n_multimodel_prompts += 1
            for i_a in range(len(uniq_m)):
                ca = uniq_m[i_a]
                for i_b in range(i_a + 1, len(uniq_m)):
                    pair_mat[ca, uniq_m[i_b]] += 1

    class_counts = {SORTED_18_MODELS[c]: int(cls_counts_arr[c]) for c in range(n_cls)}
    pair_cooc_153 = {
        f"{SORTED_18_MODELS[ca]}__{SORTED_18_MODELS[cb]}": int(pair_mat[ca, cb])
        for ca, cb in ALL_153_UNORDERED_PAIRS
    }

    purified_sha = (
        compute_file_sha256(purified_parquet_path)
        if (purified_parquet_path and os.path.exists(purified_parquet_path))
        else None
    )
    raw_sha = (
        compute_file_sha256(raw_parquet_path)
        if (raw_parquet_path and os.path.exists(raw_parquet_path))
        else None
    )

    clean_row_count = int(pool_pack["n_total_clean"])
    dataset_fp = canonical_json_sha256({
        "purified_parquet_sha256": purified_sha,
        "clean_row_count": clean_row_count,
        "class_counts": class_counts,
        "unordered_pair_cooccurrence_153": pair_cooc_153,
    })
    partition_fp = hashlib.sha256(
        (
            f"disjoint90_7_3|seed={int(partition_seed)}|"
            f"{split_membership_hashes['train']}|{split_membership_hashes['head_fit']}|{split_membership_hashes['val']}"
        ).encode("utf-8")
    ).hexdigest()[:16]

    cur_manifest: Dict[str, Any] = {
        "schema_version": "stage_m_data_manifest_v1",
        "manifest_revision": 2,
        "partition_seed": int(partition_seed),
        "raw_parquet_sha256": raw_sha,
        "purified_parquet_sha256": purified_sha,
        "clean_row_count": clean_row_count,
        "singleton_prompts": int(n_singleton_prompts),
        "multi_model_prompts": int(n_multimodel_prompts),
        "per_class_counts": class_counts,
        "partition_row_counts": partition_row_counts,
        "prompt_counts": {
            "total": int(n_total_prompts),
            "singleton": int(n_singleton_prompts),
            "multimodel": int(n_multimodel_prompts),
        },
        "class_counts": class_counts,
        "unordered_pair_cooccurrence_153": pair_cooc_153,
        "split_membership_hashes": split_membership_hashes,
        "dataset_fingerprint": dataset_fp,
        "partition_fingerprint": partition_fp,
    }

    if manifest_path and os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as fm:
            pinned = json.load(fm)
        strict_fields = (
            "clean_row_count",
            "singleton_prompts",
            "multi_model_prompts",
            "per_class_counts",
            "partition_row_counts",
            "prompt_counts",
            "class_counts",
            "unordered_pair_cooccurrence_153",
            "split_membership_hashes",
            "partition_fingerprint",
        )
        needs_upgrade = False
        for fk in strict_fields:
            if fk in pinned and pinned[fk] is not None:
                if pinned[fk] != cur_manifest.get(fk):
                    raise RuntimeError(
                        f"data_manifest.json mismatch on `{fk}`: pinned={pinned.get(fk)!r} vs current={cur_manifest.get(fk)!r}"
                    )
            else:
                needs_upgrade = True
        if pinned.get("purified_parquet_sha256") and purified_sha and pinned["purified_parquet_sha256"] != purified_sha:
            raise RuntimeError(
                f"data_manifest.json mismatch on `purified_parquet_sha256`: "
                f"pinned={pinned['purified_parquet_sha256']} vs current={purified_sha}"
            )
        if pinned.get("raw_parquet_sha256") and raw_sha and pinned["raw_parquet_sha256"] != raw_sha:
            raise RuntimeError(
                f"data_manifest.json mismatch on `raw_parquet_sha256`: "
                f"pinned={pinned['raw_parquet_sha256']} vs current={raw_sha}"
            )
        if not cur_manifest["raw_parquet_sha256"] and pinned.get("raw_parquet_sha256"):
            cur_manifest["raw_parquet_sha256"] = pinned["raw_parquet_sha256"]
        if not cur_manifest["purified_parquet_sha256"] and pinned.get("purified_parquet_sha256"):
            cur_manifest["purified_parquet_sha256"] = pinned["purified_parquet_sha256"]
            cur_manifest["dataset_fingerprint"] = canonical_json_sha256({
                "purified_parquet_sha256": cur_manifest["purified_parquet_sha256"],
                "clean_row_count": clean_row_count,
                "class_counts": class_counts,
                "unordered_pair_cooccurrence_153": pair_cooc_153,
            })
        elif pinned.get("dataset_fingerprint") and purified_sha and pinned["dataset_fingerprint"] != dataset_fp:
            raise RuntimeError(
                f"data_manifest.json mismatch on `dataset_fingerprint`: "
                f"pinned={pinned['dataset_fingerprint']} vs current={dataset_fp}"
            )
        if needs_upgrade:
            tmp_up = f"{manifest_path}.tmp.{os.getpid()}"
            with open(tmp_up, "w", encoding="utf-8") as fm:
                json.dump(cur_manifest, fm, indent=2, sort_keys=True)
            os.replace(tmp_up, manifest_path)
        return cur_manifest

    if manifest_path:
        os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
        tmp_m = f"{manifest_path}.tmp.{os.getpid()}"
        with open(tmp_m, "w", encoding="utf-8") as fm:
            json.dump(cur_manifest, fm, indent=2, sort_keys=True)
        os.replace(tmp_m, manifest_path)
    return cur_manifest


def build_train_salami_slices(
    pool_pack: Dict[str, Any],
    batch_size: int,
    rng: np.random.Generator,
    slice_target_rows: int = 18000,
    pilot_rows: int = 0,
) -> List[List[np.ndarray]]:
    group_rows: List[np.ndarray] = pool_pack["train_group_rows"]
    gids = list(range(len(group_rows)))
    rng.shuffle(gids)
    batches: List[np.ndarray] = []
    cur: List[int] = []
    tot_added = 0
    cap = int(pilot_rows) if int(pilot_rows) > 0 else 10**9
    for g in gids:
        for r in group_rows[g].tolist():
            if tot_added >= cap:
                break
            cur.append(r)
            tot_added += 1
            if len(cur) >= batch_size:
                batches.append(np.asarray(cur, dtype=np.int64))
                cur = []
        if tot_added >= cap:
            break
    if cur:
        batches.append(np.asarray(cur, dtype=np.int64))

    slices: List[List[np.ndarray]] = []
    cur_sl: List[np.ndarray] = []
    cur_r = 0
    for b in batches:
        cur_sl.append(b)
        cur_r += len(b)
        if cur_r >= int(slice_target_rows):
            slices.append(cur_sl)
            cur_sl = []
            cur_r = 0
    if cur_sl:
        slices.append(cur_sl)
    return slices


# =============================================================================
# 2. Exact FWL Mirror-PLDA + Rank-Capped QDA (`r <= 17`) + Offline Replay Pack
# =============================================================================

def _solve_exact_fwl_centroids(
    Xc: np.ndarray, y: np.ndarray, p_inv: np.ndarray, n_classes: int = 18, lam: float = 1e-2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Frisch-Waugh-Lovell normal equations (`#404` Item 3) + repaired within-subset
    noise residual (`#424`/`#425` Item 5):
      Y_tilde = M_P Y, X_tilde = M_P X => B_hat = (Y_tilde^T Y_tilde + lam * I)^{-1} (Y_tilde^T X_tilde),
      res_e   = (X_i - X_bar_g) - (mu_{y_i} - mu_bar_{S_g}).
    """
    N, D = Xc.shape
    p_cnt = np.bincount(p_inv)
    n_pg = len(p_cnt)
    p_sum_x = np.zeros((n_pg, D), dtype=np.float64)
    np.add.at(p_sum_x, p_inv, Xc)
    p_mean_x = p_sum_x / np.maximum(p_cnt[:, None].astype(np.float64), 1.0)
    X_tilde = Xc - p_mean_x[p_inv]

    multi_m = p_cnt[p_inv] >= 2
    if not np.any(multi_m):
        mu_cls = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mc = y == c
            if np.any(mc):
                mu_cls[c] = np.mean(Xc[mc], axis=0)
        mu_cls -= np.mean(mu_cls, axis=0, keepdims=True)
        return mu_cls, Xc, y, Xc - mu_cls[y]

    Y_oh = np.zeros((N, n_classes), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0
    p_sum_y = np.zeros((n_pg, n_classes), dtype=np.float64)
    np.add.at(p_sum_y, p_inv, Y_oh)
    p_mean_y = p_sum_y / np.maximum(p_cnt[:, None].astype(np.float64), 1.0)
    Y_tilde = Y_oh - p_mean_y[p_inv]

    Yt = Y_tilde[multi_m]
    Xt = X_tilde[multi_m]
    yw = y[multi_m]
    pw = p_inv[multi_m]
    G_y = Yt.T @ Yt + float(lam) * np.eye(n_classes, dtype=np.float64)
    mu_cls = solve(G_y, Yt.T @ Xt, assume_a="pos")
    mu_cls -= np.mean(mu_cls, axis=0, keepdims=True)

    M_row = mu_cls[yw]
    M_gsum = np.zeros((n_pg, D), dtype=np.float64)
    np.add.at(M_gsum, pw, M_row)
    M_gmean = M_gsum / np.maximum(p_cnt[:, None].astype(np.float64), 1.0)
    res_e = Xt - (M_row - M_gmean[pw])
    return mu_cls, Xt, yw, res_e


def fit_openpool_two_factor_mirror_plda_view(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    p_inv_pool: np.ndarray,
    n_classes: int = 18,
    alpha_shrink: float = 0.14,
    beta_prompt: float = 2.4,
    d_white: int = 48,
    max_internal_dim: int = 768,
) -> Dict[str, np.ndarray]:
    Xp = stage_m_spow75_unit_l2_rows(X_pool).astype(np.float64)
    _, D_orig = Xp.shape
    mu_0 = np.mean(Xp, axis=0, keepdims=True)
    Xc = Xp - mu_0
    p_cnt = np.bincount(p_inv_pool)
    n_pg = len(p_cnt)

    mu_cls, Xw, _yw, res_e = _solve_exact_fwl_centroids(Xc, y_pool, p_inv_pool, n_classes=n_classes)
    Q_pre: Optional[np.ndarray] = None
    if D_orig > int(max_internal_dim):
        # Losslessly preserve all exact FWL centroid directions + top within-prompt residual SVD axes (<= 512-D)
        k_pre = min(512, int(max_internal_dim), D_orig)
        _, s_m, vt_m = np.linalg.svd(mu_cls, full_matrices=False)
        k_m = int(np.sum(s_m > 1e-8 * max(float(s_m[0]) if len(s_m) else 0.0, 1e-12)))
        Q_m = vt_m[:k_m].T if k_m > 0 else np.zeros((D_orig, 0), dtype=np.float64)
        need_pre = max(0, k_pre - Q_m.shape[1])
        if need_pre > 0 and len(res_e) > 0:
            step_sub = max(1, len(res_e) // 2048)
            res_sub = res_e[::step_sub]
            res_orth = res_sub - (res_sub @ Q_m) @ Q_m.T if Q_m.shape[1] > 0 else res_sub
            _, s_o, vt_o = np.linalg.svd(res_orth, full_matrices=False)
            k_o = min(need_pre, int(np.sum(s_o > 1e-6 * max(float(s_o[0]) if len(s_o) else 0.0, 1e-12))))
            if k_o > 0:
                E_orth = vt_o[:k_o].T
                E_orth = E_orth - Q_m @ (Q_m.T @ E_orth) if Q_m.shape[1] > 0 else E_orth
                Q_e, _ = np.linalg.qr(E_orth, mode="reduced")
                Q_pre = np.hstack([Q_m, Q_e[:, :k_o]]) if Q_m.shape[1] > 0 else Q_e[:, :k_o]
            else:
                Q_pre = Q_m[:, :k_pre]
        else:
            Q_pre = Q_m[:, :k_pre]
        Xc = Xc @ Q_pre
        mu_cls = mu_cls @ Q_pre
        Xw = Xw @ Q_pre
        res_e = res_e @ Q_pre

    D = Xc.shape[1]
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

    w_nrm = np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
    U1, s1, _ = np.linalg.svd(W / w_nrm, full_matrices=False)
    k1 = int(np.sum(s1 > 1e-5 * max(float(s1[0]), 1e-12)))
    Q_cur = U1[:, :k1] if k1 > 0 else np.zeros((D, 0), dtype=np.float64)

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

    k_target = min(int(d_white), D)
    need_r = max(0, k_target - Q_cur.shape[1])
    if need_r > 0 and len(res_e) > 0:
        step_r = max(1, len(res_e) // 2048)
        res_sub_r = res_e[::step_r]
        res_p = res_sub_r - (res_sub_r @ Q_cur) @ Q_cur.T if Q_cur.shape[1] > 0 else res_sub_r
        _, s3, vt3 = np.linalg.svd(res_p, full_matrices=False)
        k3 = min(need_r, int(np.sum(s3 > 1e-5 * max(float(s3[0]) if len(s3) else 0.0, 1e-12))))
        if k3 > 0:
            E_top = vt3[:k3].T
            E_top = E_top - Q_cur @ (Q_cur.T @ E_top) if Q_cur.shape[1] > 0 else E_top
            Q3, _ = np.linalg.qr(E_top, mode="reduced")
            Q_cur = np.hstack([Q_cur, Q3[:, :k3]]) if Q_cur.shape[1] > 0 else Q3[:, :k3]

    Q_b = Q_cur[:, :k_target]
    k_w = Q_b.shape[1]
    C_sub = Q_b.T @ Sigma_marg @ Q_b + 1e-6 * np.eye(k_w)
    L_c = cholesky(C_sub, lower=True)
    P_white = solve(L_c, Q_b.T, lower=True).T
    if Q_pre is not None:
        W = Q_pre @ W
        P_white = Q_pre @ P_white
    return {
        "mu_0": mu_0.astype(np.float32),
        "W": W.astype(np.float32),
        "b": b.astype(np.float32),
        "P_white": P_white.astype(np.float32),
    }


def predict_openpool_two_factor_view(pack: Dict[str, np.ndarray], X_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Xe = stage_m_spow75_unit_l2_rows(X_eval).astype(np.float64)
    Xc = Xe - pack["mu_0"].astype(np.float64)
    logits = Xc @ pack["W"].astype(np.float64) + pack["b"].astype(np.float64)[None, :]
    logits -= np.mean(logits, axis=-1, keepdims=True)
    z_w = Xc @ pack["P_white"].astype(np.float64)
    return logits.astype(np.float32), z_w.astype(np.float32)


def fit_rank_capped_chernoff_qda(
    Z_pool: np.ndarray, y_pool: np.ndarray, r_dim: int = 17, shrink_cls: float = 0.28, n_classes: int = 18
) -> Dict[str, np.ndarray]:
    """Rank-capped (`r <= 17`, `np.linalg.matrix_rank(S_B)` safe per `#404` Item 3) Heteroscedastic QDA."""
    Zp = np.asarray(Z_pool, dtype=np.float64)
    mu_g = np.mean(Zp, axis=0, keepdims=True)
    Zc = Zp - mu_g
    D = Zc.shape[1]
    mu_c_full = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mc = y_pool == c
        if np.any(mc):
            mu_c_full[c] = np.mean(Zc[mc], axis=0)
    S_B = (mu_c_full.T @ mu_c_full) / float(n_classes)
    S_W = ((Zc - mu_c_full[y_pool]).T @ (Zc - mu_c_full[y_pool])) / float(max(len(Zc), 1))
    tr_w = max(float(np.trace(S_W)) / float(D), 1e-5)
    S_W_reg = 0.90 * S_W + (0.10 * tr_w + 1e-5) * np.eye(D, dtype=np.float64)
    _, evecs = eigh(S_B, S_W_reg)
    sb_rank = max(1, int(np.linalg.matrix_rank(S_B)))
    r_eff = min(int(r_dim), n_classes - 1, sb_rank, D)
    P_r = evecs[:, -r_eff:][:, ::-1]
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


def predict_rank_capped_chernoff_qda(qda_pack: Dict[str, np.ndarray], Z_eval: np.ndarray) -> np.ndarray:
    Zr = (np.asarray(Z_eval, dtype=np.float64) - qda_pack["mu_g"].astype(np.float64)) @ qda_pack["P_r"].astype(np.float64)
    mu_r = qda_pack["mu_r"].astype(np.float64)
    prec_r = qda_pack["prec_r"].astype(np.float64)
    logdet_r = qda_pack["logdet_r"].astype(np.float64)
    out = np.empty((len(Zr), mu_r.shape[0]), dtype=np.float64)
    for c in range(mu_r.shape[0]):
        diff = Zr - mu_r[c][None, :]
        out[:, c] = -0.5 * (np.sum((diff @ prec_r[c]) * diff, axis=1) + logdet_r[c])
    out -= np.mean(out, axis=-1, keepdims=True)
    return out.astype(np.float32)


def blend_stage_m_p28_predictions(
    P28_plda: np.ndarray,
    P28_neu: Optional[np.ndarray],
    rms_p28_neu: float,
    loss_mode: str,
) -> Tuple[np.ndarray, float]:
    """
    `P0-R2`: Under `loss_mode == "ce"`, `pair_lin` receives zero gradient, so neural `P28`
    blend weight MUST be `0.0` (`1.0 * P28_plda`). Under `loss_mode == "full"`, uses `0.55 / 0.45`.
    """
    P_plda_f32 = np.asarray(P28_plda, dtype=np.float32)
    if str(loss_mode) == "ce" or P28_neu is None:
        return P_plda_f32, 0.0
    w_neu = 0.55
    rms_safe = max(float(rms_p28_neu), 1e-4)
    blended = (
        w_neu * (np.asarray(P28_neu, dtype=np.float64) / rms_safe)
        + (1.0 - w_neu) * P_plda_f32.astype(np.float64)
    ).astype(np.float32)
    return blended, w_neu


def fit_supervised_zwhite_svd_cap(
    Z_raw: np.ndarray,
    y_pool: np.ndarray,
    p_inv_pool: np.ndarray,
    max_dim: int = 384,
    n_classes: int = 18,
) -> Dict[str, np.ndarray]:
    """
    `#456` / Codex Idea 5: Compresses concatenated multi-view `Z_white` (e.g. `12 x 48 = 576-D`)
    into `<= max_dim` (`384-D`) strictly on `head_fit` (or fold-local `itr`) so downstream
    Stage-M FWL (`N_tr = 1,457 >> 384`) never suffers `N_tr < D` covariance dilution while
    retaining 100% of cross-view FWL class & 28-pair axes + top within-prompt residual SVD axes.
    """
    Zf = np.asarray(Z_raw, dtype=np.float64)
    _, D = Zf.shape
    cap = max(18, int(max_dim))
    if D <= cap:
        return {
            "zwhite_use_cap": np.array([0], dtype=np.int32),
            "zwhite_mu": np.zeros((1, D), dtype=np.float32),
            "zwhite_P": np.eye(D, dtype=np.float32),
        }

    mu_z = np.mean(Zf, axis=0, keepdims=True)
    Zc = Zf - mu_z
    mu_cls, Xw, _yw, res_e = _solve_exact_fwl_centroids(Zc, y_pool, p_inv_pool, n_classes=n_classes)
    p_cnt = np.bincount(p_inv_pool)
    dof_sc = float(len(Xw)) / float(max(len(Xw) - int(np.sum(p_cnt >= 2)), 1))
    S_E = ((res_e.T @ res_e) / float(max(len(Xw), 1))) * dof_sc
    tr_e = max(float(np.trace(S_E)) / float(D), 1e-5)
    Sigma_E = 0.86 * S_E + (0.14 * tr_e + 1e-5) * np.eye(D, dtype=np.float64)

    W_cls = solve(Sigma_E, mu_cls.T, assume_a="pos")
    wc_nrm = np.maximum(np.linalg.norm(W_cls, axis=0, keepdims=True), 1e-12)
    U1, s1, _ = np.linalg.svd(W_cls / wc_nrm, full_matrices=False)
    k1 = int(np.sum(s1 > 1e-5 * max(float(s1[0]) if len(s1) else 0.0, 1e-12)))
    Q_cur = U1[:, :k1] if k1 > 0 else np.zeros((D, 0), dtype=np.float64)

    if n_classes >= 18 and D > 18:
        pair_diffs = np.column_stack([mu_cls[ca] - mu_cls[cb] for ca, cb in INTRA_28_PAIRS])
        W_p28 = solve(Sigma_E, pair_diffs, assume_a="pos")
        Wp = W_p28 - Q_cur @ (Q_cur.T @ W_p28) if Q_cur.shape[1] > 0 else W_p28
        wp_nrm = np.linalg.norm(Wp, axis=0)
        keep_p = wp_nrm > 1e-6
        if np.any(keep_p):
            U2, s2, _ = np.linalg.svd(Wp[:, keep_p] / wp_nrm[keep_p][None, :], full_matrices=False)
            k2 = int(np.sum(s2 > 1e-5 * max(float(s2[0]), 1e-12)))
            if k2 > 0:
                Q_cur = np.hstack([Q_cur, U2[:, :k2]]) if Q_cur.shape[1] > 0 else U2[:, :k2]

    need_r = max(0, cap - Q_cur.shape[1])
    if need_r > 0 and len(res_e) > 0:
        step_z = max(1, len(res_e) // 2048)
        res_sub_z = res_e[::step_z]
        res_pz = res_sub_z - (res_sub_z @ Q_cur) @ Q_cur.T if Q_cur.shape[1] > 0 else res_sub_z
        _, s3, vt3 = np.linalg.svd(res_pz, full_matrices=False)
        k3 = min(need_r, int(np.sum(s3 > 1e-5 * max(float(s3[0]) if len(s3) else 0.0, 1e-12))))
        if k3 > 0:
            Ez = vt3[:k3].T
            Ez = Ez - Q_cur @ (Q_cur.T @ Ez) if Q_cur.shape[1] > 0 else Ez
            Qz, _ = np.linalg.qr(Ez, mode="reduced")
            Q_cur = np.hstack([Q_cur, Qz[:, :k3]]) if Q_cur.shape[1] > 0 else Qz[:, :k3]

    Q_cap = Q_cur[:, :cap]
    Sigma_tot = (Zc.T @ Zc) / float(max(len(Zc), 1))
    tr_t = max(float(np.trace(Sigma_tot)) / float(D), 1e-5)
    C_cap = Q_cap.T @ (0.92 * Sigma_tot + (0.08 * tr_t + 1e-5) * np.eye(D, dtype=np.float64)) @ Q_cap
    L_cap = cholesky(0.5 * (C_cap + C_cap.T), lower=True)
    P_cap = solve(L_cap, Q_cap.T, lower=True).T
    return {
        "zwhite_use_cap": np.array([1], dtype=np.int32),
        "zwhite_mu": mu_z.astype(np.float32),
        "zwhite_P": P_cap.astype(np.float32),
    }


def apply_supervised_zwhite_svd_cap(cap_pack: Dict[str, np.ndarray], Z_raw: np.ndarray) -> np.ndarray:
    if "zwhite_use_cap" not in cap_pack or int(cap_pack["zwhite_use_cap"][0]) == 0:
        return np.asarray(Z_raw, dtype=np.float32)
    Zc = np.asarray(Z_raw, dtype=np.float64) - cap_pack["zwhite_mu"].astype(np.float64)
    return (Zc @ cap_pack["zwhite_P"].astype(np.float64)).astype(np.float32)


def fit_openpool_multiview_head_on_disjoint_partition(
    views_hf: Sequence[np.ndarray],
    S_neural_hf: np.ndarray,
    y_hf: np.ndarray,
    p_hf: np.ndarray,
    views_comp: Sequence[np.ndarray],
    S_neural_comp: np.ndarray,
    n_classes: int = 18,
    max_zwhite_dim: int = 384,
    view_names: Optional[Sequence[str]] = None,
    extra_eval_layers: Sequence[int] = (),
) -> Dict[str, Any]:
    """
    Fits PLDA, Cross-View PLDA, Rank-Capped QDA (`r<=17`), SVD-capped `Z_white` (`<= 384-D`),
    and 28-Pair Dual-Gram Fisher strictly on the **untouched `head_fit` partition**
    (`0` SGD exposure, `0` `val` exposure, `0` `train.csv`!).
    """
    _, p_inv, p_cnt = np.unique(np.asarray(p_hf, dtype=object), return_inverse=True, return_counts=True)
    n_views = len(views_hf)
    n_hf = len(y_hf)
    n_comp = len(S_neural_comp)
    resolved_view_names = tuple(str(v) for v in view_names) if view_names is not None else tuple(f"view_{i}" for i in range(n_views))

    folds = make_prompt_disjoint_kfolds(p_inv, n_splits=min(5, max(2, len(p_cnt))))
    oof_views = np.zeros((n_views, n_hf, n_classes), dtype=np.float64)
    oof_neu = np.zeros((n_hf, n_classes), dtype=np.float64)
    oof_cv = np.zeros((n_hf, n_classes), dtype=np.float64)
    oof_qda = np.zeros((n_hf, n_classes), dtype=np.float64)

    S_neu_hf = S_neural_hf.astype(np.float64) - np.mean(S_neural_hf.astype(np.float64), axis=-1, keepdims=True)
    S_neu_c = S_neural_comp.astype(np.float64) - np.mean(S_neural_comp.astype(np.float64), axis=-1, keepdims=True)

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

    for itr, iva in folds:
        _, p_inv_tr = np.unique(p_inv[itr], return_inverse=True)
        sc_f, bi_f = _fit_temp_and_bias(S_neu_hf[itr], y_hf[itr])
        oof_neu[iva] = sc_f * S_neu_hf[iva] + bi_f[None, :]
        zw_tr_l, zw_va_l = [], []
        for vi in range(n_views):
            pk_f = fit_openpool_two_factor_mirror_plda_view(views_hf[vi][itr], y_hf[itr], p_inv_tr, n_classes=n_classes)
            _, zw_t = predict_openpool_two_factor_view(pk_f, views_hf[vi][itr])
            lv_v, zw_v = predict_openpool_two_factor_view(pk_f, views_hf[vi][iva])
            oof_views[vi, iva] = lv_v.astype(np.float64)
            zw_tr_l.append(zw_t)
            zw_va_l.append(zw_v)
        Z_tr_raw, Z_va_raw = np.hstack(zw_tr_l), np.hstack(zw_va_l)
        cap_f = fit_supervised_zwhite_svd_cap(Z_tr_raw, y_hf[itr], p_inv_tr, max_dim=max_zwhite_dim, n_classes=n_classes)
        Z_tr_cat = apply_supervised_zwhite_svd_cap(cap_f, Z_tr_raw)
        Z_va_cat = apply_supervised_zwhite_svd_cap(cap_f, Z_va_raw)
        qda_f = fit_rank_capped_chernoff_qda(Z_tr_cat, y_hf[itr], r_dim=17, n_classes=n_classes)
        oof_qda[iva] = predict_rank_capped_chernoff_qda(qda_f, Z_va_cat).astype(np.float64)
        cv_f = fit_openpool_two_factor_mirror_plda_view(Z_tr_cat, y_hf[itr], p_inv_tr, n_classes=n_classes, d_white=48)
        lv_cv_f, _ = predict_openpool_two_factor_view(cv_f, Z_va_cat)
        oof_cv[iva] = lv_cv_f.astype(np.float64)

    sc_full, bi_full = _fit_temp_and_bias(S_neu_hf, y_hf)
    S_neu_c_cal = sc_full * S_neu_c + bi_full[None, :]

    comp_views_logits = np.zeros((n_views, n_comp, n_classes), dtype=np.float64)
    z_white_hf_parts: List[np.ndarray] = []
    z_white_comp_parts: List[np.ndarray] = []
    view_packs_full: List[Dict[str, np.ndarray]] = []
    for vi in range(n_views):
        pk_full = fit_openpool_two_factor_mirror_plda_view(views_hf[vi], y_hf, p_inv, n_classes=n_classes)
        view_packs_full.append(pk_full)
        _, zw_p = predict_openpool_two_factor_view(pk_full, views_hf[vi])
        lv_c, zw_c = predict_openpool_two_factor_view(pk_full, views_comp[vi])
        comp_views_logits[vi] = lv_c.astype(np.float64)
        z_white_hf_parts.append(zw_p)
        z_white_comp_parts.append(zw_c)
    Z_white_hf_raw = np.hstack(z_white_hf_parts)
    Z_white_comp_raw = np.hstack(z_white_comp_parts)
    zwhite_cap_full = fit_supervised_zwhite_svd_cap(Z_white_hf_raw, y_hf, p_inv, max_dim=max_zwhite_dim, n_classes=n_classes)
    Z_white_hf = apply_supervised_zwhite_svd_cap(zwhite_cap_full, Z_white_hf_raw)
    Z_white_comp = apply_supervised_zwhite_svd_cap(zwhite_cap_full, Z_white_comp_raw)

    qda_full = fit_rank_capped_chernoff_qda(Z_white_hf, y_hf, r_dim=17, n_classes=n_classes)
    S_qda_c = predict_rank_capped_chernoff_qda(qda_full, Z_white_comp).astype(np.float64)
    cv_full = fit_openpool_two_factor_mirror_plda_view(Z_white_hf, y_hf, p_inv, n_classes=n_classes, d_white=48)
    S_cv_c_f32, _ = predict_openpool_two_factor_view(cv_full, Z_white_comp)
    S_cv_c = S_cv_c_f32.astype(np.float64)

    stack_oof = [oof_neu, oof_cv, oof_qda] + [oof_views[vi] for vi in range(n_views)]
    stack_comp = [S_neu_c_cal, S_cv_c, S_qda_c] + [comp_views_logits[vi] for vi in range(n_views)]
    M_streams = len(stack_oof)
    rms_oof = np.array([max(float(np.sqrt(np.mean(s * s))), 1e-4) for s in stack_oof], dtype=np.float64)
    norm_oof = [s / r for s, r in zip(stack_oof, rms_oof)]
    norm_comp = [s / r for s, r in zip(stack_comp, rms_oof)]

    def _nll_obj(w_pos: np.ndarray) -> float:
        comb = sum(w_pos[m] * norm_oof[m] for m in range(M_streams))
        lp = log_softmax(comb, axis=-1)
        return -float(np.mean(lp[np.arange(n_hf), y_hf])) + 1e-3 * float(np.sum((w_pos - 0.35) ** 2))

    res = minimize(
        _nll_obj,
        np.array([1.8, 0.6, 0.4] + [0.30] * n_views, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 8.0)] * M_streams,
        options={"maxiter": 160},
    )
    w_hat = res.x.astype(np.float64)

    # Codex Round-2 Part 2.1: Independently fit standalone PLDA-only weights so `oof_plda` / `comp_plda`
    # reflect true multi-view PLDA geometry rather than residual weights after cross-view + QDA absorption!
    def _plda_only_nll(w_p: np.ndarray) -> float:
        comb_p = sum(w_p[vi] * norm_oof[3 + vi] for vi in range(n_views))
        lp_p = log_softmax(comb_p, axis=-1)
        return -float(np.mean(lp_p[np.arange(n_hf), y_hf])) + 1e-3 * float(np.sum((w_p - 0.35) ** 2))

    res_plda = minimize(
        _plda_only_nll,
        np.full(n_views, 0.35, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 8.0)] * n_views,
        options={"maxiter": 80},
    )
    w_plda_standalone = np.maximum(res_plda.x.astype(np.float64), 1e-4)
    oof_plda = sum(w_plda_standalone[vi] * norm_oof[3 + vi] for vi in range(n_views))
    comp_plda = sum(w_plda_standalone[vi] * norm_comp[3 + vi] for vi in range(n_views))
    oof_plda_eq = sum(norm_oof[3 + vi] for vi in range(n_views)) / float(max(n_views, 1))
    oof_fused = sum(w_hat[m] * norm_oof[m] for m in range(M_streams))
    comp_fused = sum(w_hat[m] * norm_comp[m] for m in range(M_streams))
    oof_fused -= np.mean(oof_fused, axis=-1, keepdims=True)
    comp_fused -= np.mean(comp_fused, axis=-1, keepdims=True)

    by_pg: List[Dict[int, int]] = [dict() for _ in range(len(p_cnt))]
    for ri in range(n_hf):
        by_pg[int(p_inv[ri])][int(y_hf[ri])] = ri
    norm_vp = [stage_m_spow75_unit_l2_rows(v) for v in views_hf]
    norm_vc = [stage_m_spow75_unit_l2_rows(v) for v in views_comp]
    P_comp_28 = np.zeros((n_comp, len(INTRA_28_PAIRS)), dtype=np.float32)
    W_pair28_views = [np.zeros((views_hf[vi].shape[1], len(INTRA_28_PAIRS)), dtype=np.float32) for vi in range(n_views)]
    pair28_use_fallback = np.zeros(len(INTRA_28_PAIRS), dtype=np.int8)
    pair28_fallback_std = np.ones(len(INTRA_28_PAIRS), dtype=np.float32)
    for kp, (ca, cb) in enumerate(INTRA_28_PAIRS):
        ia_l = [cm[ca] for cm in by_pg if ca in cm and cb in cm]
        ib_l = [cm[cb] for cm in by_pg if ca in cm and cb in cm]
        n_ab = len(ia_l)
        if n_ab < 24:
            std_fb = max(float(np.std(oof_fused[:, ca] - oof_fused[:, cb])), 1e-4)
            pair28_use_fallback[kp] = 1
            pair28_fallback_std[kp] = np.float32(std_fb)
            P_comp_28[:, kp] = ((comp_fused[:, ca] - comp_fused[:, cb]) / std_fb).astype(np.float32)
            continue
        ia_a, ib_a = np.asarray(ia_l, dtype=np.int64), np.asarray(ib_l, dtype=np.int64)
        G_ab = np.zeros((n_ab, n_ab), dtype=np.float64)
        for vi in range(n_views):
            Dv = norm_vp[vi][ia_a] - norm_vp[vi][ib_a]
            G_ab += (Dv @ Dv.T).astype(np.float64)
        tr_g = max(float(np.trace(G_ab)) / float(n_ab), 1e-5)
        alpha_d = solve(G_ab + (float(n_ab) * 0.24 * tr_g) * np.eye(n_ab), np.ones(n_ab), assume_a="pos")
        rms_ab = max(float(np.sqrt(np.mean((G_ab @ alpha_d) ** 2))), 1e-6)
        al32 = alpha_d.astype(np.float32)
        proj_c = np.zeros(n_comp, dtype=np.float64)
        for vi in range(n_views):
            wv = ((norm_vp[vi][ia_a] - norm_vp[vi][ib_a]).T @ al32) / rms_ab
            W_pair28_views[vi][:, kp] = wv.astype(np.float32)
            proj_c += (norm_vc[vi] @ wv.astype(np.float32)).astype(np.float64)
        P_comp_28[:, kp] = proj_c.astype(np.float32)

    offline_head_pack: Dict[str, np.ndarray] = {
        "n_views": np.array([n_views], dtype=np.int32),
        "view_names": np.asarray(resolved_view_names, dtype="<U32"),
        "extra_eval_layers": np.asarray(list(extra_eval_layers), dtype=np.int32),
        "z_white_dim": np.array([Z_white_comp.shape[1]], dtype=np.int32),
        "zwhite_use_cap": zwhite_cap_full["zwhite_use_cap"],
        "zwhite_mu": zwhite_cap_full["zwhite_mu"],
        "zwhite_P": zwhite_cap_full["zwhite_P"],
        "sc_full": np.array([sc_full], dtype=np.float64),
        "bi_full": bi_full.astype(np.float64),
        "rms_oof": rms_oof.astype(np.float64),
        "w_hat": w_hat.astype(np.float64),
        "w_plda_standalone": w_plda_standalone.astype(np.float64),
        "pair28_use_fallback": pair28_use_fallback,
        "pair28_fallback_std": pair28_fallback_std,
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
        offline_head_pack[f"v{vi}_mu_0"] = view_packs_full[vi]["mu_0"]
        offline_head_pack[f"v{vi}_W"] = view_packs_full[vi]["W"]
        offline_head_pack[f"v{vi}_b"] = view_packs_full[vi]["b"]
        offline_head_pack[f"v{vi}_P_white"] = view_packs_full[vi]["P_white"]
        offline_head_pack[f"v{vi}_W_pair28"] = W_pair28_views[vi]

    return {
        "oof_hf_fused": oof_fused.astype(np.float32),
        "comp_logits_fused": comp_fused.astype(np.float32),
        "comp_logits_neural": (S_neu_c_cal - np.mean(S_neu_c_cal, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_plda": (comp_plda - np.mean(comp_plda, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_crossview": (S_cv_c - np.mean(S_cv_c, axis=-1, keepdims=True)).astype(np.float32),
        "comp_logits_chernoff_qda": (S_qda_c - np.mean(S_qda_c, axis=-1, keepdims=True)).astype(np.float32),
        "P_comp_28": P_comp_28,
        "Z_white_comp": Z_white_comp.astype(np.float32),
        "offline_head_pack": offline_head_pack,
        "stream_weights": [round(float(x), 4) for x in w_hat],
        "head_fit_oof_fused_acc_pct": round(float(np.mean(oof_fused.argmax(axis=1) == y_hf)) * 100.0, 2),
        "head_fit_oof_neural_acc_pct": round(float(np.mean(oof_neu.argmax(axis=1) == y_hf)) * 100.0, 2),
        "head_fit_oof_plda_acc_pct": round(float(np.mean(oof_plda.argmax(axis=1) == y_hf)) * 100.0, 2),
        "head_fit_oof_plda_equal_acc_pct": round(float(np.mean(oof_plda_eq.argmax(axis=1) == y_hf)) * 100.0, 2),
        "head_fit_oof_crossview_acc_pct": round(float(np.mean(oof_cv.argmax(axis=1) == y_hf)) * 100.0, 2),
        "head_fit_oof_qda_acc_pct": round(float(np.mean(oof_qda.argmax(axis=1) == y_hf)) * 100.0, 2),
    }


def predict_openpool_multiview_from_pack(
    pack: Dict[str, np.ndarray],
    views_eval: Sequence[np.ndarray],
    S_neu_eval: np.ndarray,
    P28_neu_eval: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    n_views = int(pack["n_views"][0])
    if len(views_eval) != n_views:
        raise RuntimeError(f"Expected {n_views} views for multiview head pack, got {len(views_eval)}!")
    S_raw = S_neu_eval.astype(np.float64) - np.mean(S_neu_eval.astype(np.float64), axis=-1, keepdims=True)
    S_neu_cal = float(pack["sc_full"][0]) * S_raw + pack["bi_full"].astype(np.float64)[None, :]
    view_logits, zw_parts = [], []
    for vi in range(n_views):
        vpk = {k: pack[f"v{vi}_{k}"] for k in ("mu_0", "W", "b", "P_white")}
        lv, zw = predict_openpool_two_factor_view(vpk, views_eval[vi])
        view_logits.append(lv.astype(np.float64))
        zw_parts.append(zw)
    Z_white_raw = np.hstack(zw_parts)
    Z_white = apply_supervised_zwhite_svd_cap(pack, Z_white_raw)
    qda_pk = {k: pack[f"qda_{k}"] for k in ("mu_g", "P_r", "mu_r", "prec_r", "logdet_r")}
    S_qda = predict_rank_capped_chernoff_qda(qda_pk, Z_white).astype(np.float64)
    cv_pk = {k: pack[f"cv_{k}"] for k in ("mu_0", "W", "b", "P_white")}
    S_cv_f32, _ = predict_openpool_two_factor_view(cv_pk, Z_white)
    S_cv = S_cv_f32.astype(np.float64)

    stack_ev = [S_neu_cal, S_cv, S_qda] + view_logits
    rms_oof = pack["rms_oof"].astype(np.float64)
    w_hat = pack["w_hat"].astype(np.float64)
    logits_fused = sum(w_hat[m] * (stack_ev[m] / rms_oof[m]) for m in range(len(stack_ev)))
    logits_fused -= np.mean(logits_fused, axis=-1, keepdims=True)

    norm_ev = [stage_m_spow75_unit_l2_rows(v) for v in views_eval]
    P_28 = np.zeros((len(S_neu_eval), len(INTRA_28_PAIRS)), dtype=np.float64)
    for vi in range(n_views):
        P_28 += (norm_ev[vi] @ pack[f"v{vi}_W_pair28"].astype(np.float32)).astype(np.float64)
    fb_mask = pack["pair28_use_fallback"].astype(bool)
    fb_std = pack["pair28_fallback_std"].astype(np.float64)
    for kp, (ca, cb) in enumerate(INTRA_28_PAIRS):
        if fb_mask[kp]:
            P_28[:, kp] = (logits_fused[:, ca] - logits_fused[:, cb]) / fb_std[kp]
    P_28_f32 = P_28.astype(np.float32)

    w_p28_neu = (
        float(pack["neural_p28_weight"][0])
        if "neural_p28_weight" in pack
        else (0.55 if (P28_neu_eval is not None and "rms_p28_neu" in pack) else 0.0)
    )
    if P28_neu_eval is not None and w_p28_neu > 0.0 and "rms_p28_neu" in pack:
        rms_p28 = max(float(pack["rms_p28_neu"][0]), 1e-4)
        P_28_ens = (
            w_p28_neu * (P28_neu_eval.astype(np.float64) / rms_p28)
            + (1.0 - w_p28_neu) * P_28_f32.astype(np.float64)
        ).astype(np.float32)
    else:
        P_28_ens = P_28_f32
    return {
        "logits_ens": logits_fused.astype(np.float32),
        "P_pairs28_ens": P_28_ens,
        "Z_white": Z_white.astype(np.float32),
    }


# =============================================================================
# 3. `P0-R3 / P0-R4 / P0-R7` Dtype Alignment, Explicit Key Verification & Reload Parity
# =============================================================================

def _is_4bit_quantized_tensor(t: Any) -> bool:
    return hasattr(t, "quant_state") or t.__class__.__name__ == "Params4bit"


def _is_floating_tensor(t: Any) -> bool:
    if hasattr(t, "is_floating_point"):
        return bool(t.is_floating_point())
    dt = getattr(t, "dtype", None)
    if dt is not None and hasattr(np, "issubdtype"):
        try:
            return bool(np.issubdtype(np.dtype(dt), np.floating))
        except TypeError:
            return "float" in str(dt).lower() or "bfloat" in str(dt).lower()
    return False


def align_causal_reader_inference_dtypes_(
    reader_model: Any,
    amp_dtype: Any,
    float32_dtype: Any = None,
) -> int:
    """
    `#424` Precision 2 / `P0-R3 / P0-R7`:
    `prepare_model_for_kbit_training` upcasts non-4bit base *parameters* (`embed_tokens` +
    all `Qwen3RMSNorm` weights) to `fp32` during training, whereas fresh reload loads those
    parameters in `amp_dtype` (`fp16` on T4, `bf16` on L4/A100) while keeping RoPE buffers
    (`rotary_emb.inv_freq`) in `fp32`. Casting live non-4bit, non-LoRA `base.*` floating
    parameters (never buffers!) back to `amp_dtype` while keeping `lora_*` and custom head
    parameters in `fp32` makes live extraction and fresh reload bit-aligned (`< 1e-4`).
    """
    base_obj = getattr(reader_model, "base", None)
    if base_obj is not None and hasattr(base_obj, "gradient_checkpointing_disable"):
        base_obj.gradient_checkpointing_disable()
    f32_dt = float32_dtype if float32_dtype is not None else (torch.float32 if HAS_TORCH else np.float32)
    n_cast = 0
    iters: List[Tuple[str, Any]] = (
        list(reader_model.named_parameters()) if hasattr(reader_model, "named_parameters") else []
    )
    for nm, ten in iters:
        if ten is None or _is_4bit_quantized_tensor(ten) or not _is_floating_tensor(ten):
            continue
        target_dt = f32_dt if ((not nm.startswith("base.")) or ("lora_" in nm)) else amp_dtype
        if target_dt is not None and getattr(ten, "dtype", None) != target_dt:
            if hasattr(ten, "data") and hasattr(ten.data, "to"):
                ten.data = ten.data.to(dtype=target_dt)
            elif hasattr(ten, "to"):
                ten.to(target_dt)
            n_cast += 1
    return n_cast


def _canonical_lora_key_suffix(key: str) -> str:
    s = str(key)
    if s.startswith("base."):
        s = s[len("base.") :]
    s = s.replace(".default.weight", ".weight")
    for pref in ("base_model.model.model.", "base_model.model.", "model.model.", "model."):
        if s.startswith(pref):
            s = s[len(pref) :]
            break
    return s


def extract_non_base_head_state_dict(reader_model: Any) -> Dict[str, Any]:
    return {
        k: (v.detach().cpu() if hasattr(v, "detach") else np.array(v, copy=True))
        for k, v in reader_model.state_dict().items()
        if not k.startswith("base.")
    }


def extract_peft_lora_key_list(reader_model: Any) -> List[str]:
    base_obj = getattr(reader_model, "base", None)
    if base_obj is None or not hasattr(base_obj, "state_dict"):
        return []
    return sorted(k for k in base_obj.state_dict().keys() if "lora_" in k)


def verify_and_load_head_and_adapter_keys(
    reader_model: Any,
    head_sd: Dict[str, Any],
    expected_lora_keys: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """
    `P0-R4 / P0-R7`: Explicit fail-closed verification of ALL non-base custom head keys/shapes
    AND all PEFT `lora_` adapter keys (zero blind `strict=False`!).
    """
    full_sd = reader_model.state_dict()
    expected_head_keys = {k for k in full_sd.keys() if not k.startswith("base.")}
    actual_head_keys = set(head_sd.keys())
    if actual_head_keys != expected_head_keys:
        missing_h = sorted(expected_head_keys - actual_head_keys)
        unexpected_h = sorted(actual_head_keys - expected_head_keys)
        raise RuntimeError(
            f"Custom head state_dict key mismatch! missing={missing_h}, unexpected={unexpected_h}"
        )
    for k in sorted(expected_head_keys):
        src_t = head_sd[k]
        dst_t = full_sd[k]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            raise RuntimeError(f"Custom head tensor `{k}` shape mismatch: saved={src_t.shape} vs model={dst_t.shape}")

    named_p = dict(reader_model.named_parameters()) if hasattr(reader_model, "named_parameters") else {}
    named_b = dict(reader_model.named_buffers()) if hasattr(reader_model, "named_buffers") else {}
    loaded_h = 0
    for k in sorted(expected_head_keys):
        src_t = head_sd[k]
        target = named_p.get(k, named_b.get(k))
        if target is not None and hasattr(target, "data") and hasattr(target.data, "copy_"):
            target.data.copy_(src_t.to(device=target.device, dtype=target.dtype) if hasattr(src_t, "to") else src_t)
            loaded_h += 1
        elif hasattr(dst_t := full_sd[k], "copy_"):
            dst_t.copy_(src_t)
            loaded_h += 1
        elif isinstance(full_sd[k], np.ndarray):
            full_sd[k][...] = np.asarray(src_t)
            loaded_h += 1
    if loaded_h != len(expected_head_keys):
        raise RuntimeError(f"Loaded only {loaded_h}/{len(expected_head_keys)} custom head tensors!")

    live_lora_keys = extract_peft_lora_key_list(reader_model)
    if len(live_lora_keys) == 0:
        raise RuntimeError("Reloaded PEFT base model contains 0 `lora_` adapter tensors!")
    if expected_lora_keys is not None:
        exp_canon = sorted(_canonical_lora_key_suffix(k) for k in expected_lora_keys)
        got_canon = sorted(_canonical_lora_key_suffix(k) for k in live_lora_keys)
        if got_canon != exp_canon:
            miss_l = sorted(set(exp_canon) - set(got_canon))[:10]
            unexp_l = sorted(set(got_canon) - set(exp_canon))[:10]
            raise RuntimeError(
                f"PEFT `lora_` key-set mismatch ({len(got_canon)} vs expected {len(exp_canon)}): "
                f"missing={miss_l}, unexpected={unexp_l}"
            )
    return {"n_head_tensors": loaded_h, "n_lora_tensors": len(live_lora_keys)}


def compute_strict_reload_parity_metrics(
    reloaded_logits: np.ndarray,
    ref_logits: np.ndarray,
    max_diff_tol: float = 1.0e-4,
    min_cos_tol: float = 0.999,
) -> Dict[str, Any]:
    """`P0-R3`: Enforces `max_abs_diff < 1e-4` AND `min_row_cosine > 0.999` (NOT `8e-2` / `mean`)."""
    A = np.asarray(reloaded_logits, dtype=np.float64)
    B = np.asarray(ref_logits, dtype=np.float64)
    if A.shape != B.shape or A.ndim != 2 or len(A) == 0:
        raise ValueError(f"Invalid reload logit shapes: {A.shape} vs {B.shape}")
    max_diff = float(np.max(np.abs(A - B)))
    nrm_a = np.maximum(np.linalg.norm(A, axis=1), 1.0e-8)
    nrm_b = np.maximum(np.linalg.norm(B, axis=1), 1.0e-8)
    row_cos = np.sum(A * B, axis=1) / (nrm_a * nrm_b)
    min_cos = float(np.min(row_cos))
    mean_cos = float(np.mean(row_cos))
    passed = bool(max_diff < float(max_diff_tol) and min_cos > float(min_cos_tol))
    return {
        "max_abs_diff": max_diff,
        "min_row_cosine": min_cos,
        "mean_row_cosine": mean_cos,
        "passed": passed,
    }


def verify_all_reader_b_plus_reload_parities(
    S_pr: np.ndarray,
    views_pr: Sequence[np.ndarray],
    rep_pr: Dict[str, np.ndarray],
    S_ref: np.ndarray,
    views_ref: Sequence[np.ndarray],
    rep_ref: Dict[str, np.ndarray],
    view_names: Sequence[str],
    max_diff_tol: float = 1.0e-4,
    min_cos_tol: float = 0.999,
) -> Dict[str, Any]:
    """
    `#456` Item 2: Enforces strict fresh-reload parity (`max_abs_diff < 1e-4` AND `min_row_cosine > 0.999`)
    across ALL extracted analytical views (all 12 `Reader B+` views), raw neural logits `S_pr`,
    multiview `logits_ens`, `P_pairs28_ens`, AND SVD-capped `Z_white`.
    """
    if len(views_pr) != len(views_ref) or len(views_pr) != len(view_names):
        raise RuntimeError(
            f"Reload view count mismatch: got {len(views_pr)} vs ref {len(views_ref)} (names={len(view_names)})"
        )
    raw_par = compute_strict_reload_parity_metrics(S_pr, S_ref, max_diff_tol=max_diff_tol, min_cos_tol=min_cos_tol)
    ens_par = compute_strict_reload_parity_metrics(
        rep_pr["logits_ens"], rep_ref["logits_ens"], max_diff_tol=max_diff_tol, min_cos_tol=min_cos_tol
    )
    p28_par = compute_strict_reload_parity_metrics(
        rep_pr["P_pairs28_ens"], rep_ref["P_pairs28_ens"], max_diff_tol=max_diff_tol, min_cos_tol=min_cos_tol
    )
    zw_par = compute_strict_reload_parity_metrics(
        rep_pr["Z_white"], rep_ref["Z_white"], max_diff_tol=max_diff_tol, min_cos_tol=min_cos_tol
    )
    per_view_par: Dict[str, Dict[str, Any]] = {}
    views_max_diff = 0.0
    views_min_cos = 1.0
    all_views_ok = True
    for v_nm, vp_a, vr_a in zip(view_names, views_pr, views_ref):
        vp_m = compute_strict_reload_parity_metrics(
            np.asarray(vp_a, dtype=np.float32),
            np.asarray(vr_a, dtype=np.float32),
            max_diff_tol=max_diff_tol,
            min_cos_tol=min_cos_tol,
        )
        per_view_par[str(v_nm)] = vp_m
        views_max_diff = max(views_max_diff, vp_m["max_abs_diff"])
        views_min_cos = min(views_min_cos, vp_m["min_row_cosine"])
        if not vp_m["passed"]:
            all_views_ok = False

    overall_max_diff = max(
        raw_par["max_abs_diff"], ens_par["max_abs_diff"], p28_par["max_abs_diff"], zw_par["max_abs_diff"], views_max_diff
    )
    overall_min_cos = min(
        raw_par["min_row_cosine"], ens_par["min_row_cosine"], p28_par["min_row_cosine"], zw_par["min_row_cosine"], views_min_cos
    )
    passed = bool(
        raw_par["passed"] and ens_par["passed"] and p28_par["passed"] and zw_par["passed"] and all_views_ok
    )
    return {
        "passed": passed,
        "max_abs_diff": overall_max_diff,
        "min_row_cosine": overall_min_cos,
        "mean_row_cosine": ens_par["mean_row_cosine"],
        "views_max_abs_diff": views_max_diff,
        "views_min_row_cosine": views_min_cos,
        "z_white_max_abs_diff": zw_par["max_abs_diff"],
        "z_white_min_row_cosine": zw_par["min_row_cosine"],
        "p28_max_abs_diff": p28_par["max_abs_diff"],
        "p28_min_row_cosine": p28_par["min_row_cosine"],
        "per_view": per_view_par,
    }


# =============================================================================
# 4. PyTorch `Reader A` / `Reader B` (Selective Forward Hooks, `output_hidden_states=False`!)
# =============================================================================

if HAS_TORCH:

    def _find_transformer_layers(base_model: nn.Module) -> Optional[nn.ModuleList]:
        for path in (
            "base_model.model.model.layers",
            "base_model.model.layers",
            "model.model.layers",
            "model.layers",
            "layers",
            "base_model.layers",
        ):
            cur: Any = base_model
            ok = True
            for part in path.split("."):
                if hasattr(cur, part):
                    cur = getattr(cur, part)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList):
                return cur
        return None


    class CausalSelectiveHookReader(nn.Module):
        """
        `#404` Item 4 + `#456` `Reader B+`:
          - `--pool-mode reader_a`: `z = LN(h_final_last) -> Linear(d_hidden, 18)` (reference baseline).
          - `--pool-mode reader_b` (`Reader B+`, default): selective forward hooks on `[L_{2/3}, L_{5/6}]` +
            `out.last_hidden_state` (`output_hidden_states=False`, saving `2.6–5.2 GiB` VRAM!),
            independently projected normalized `[v_last; v_mean; v_att] -> LN -> Linear` + learned
            regularized cosine residual. During `extract_views_and_logits`, exports ALL 9 computed
            `[v_last, v_mean, v_att]` vectors + `z_norm` (10 views) PLUS optional zero-extra-forward
            detached eval-only streaming mean-pooled hooks on `(L_{1/6}, L_{5/12})` (`L6`, `L15` -> 12 views,
            `0` extra trainable params, `0` training VRAM/FLOPs!).
        """

        def __init__(
            self,
            base_model: nn.Module,
            d_hidden: int,
            pool_mode: str = "reader_b",
            n_classes: int = 18,
            d_proj: int = 512,
            d_emb: int = 768,
            include_extra_eval_layers: bool = True,
        ) -> None:
            super().__init__()
            self.base = base_model
            self.d_hidden = int(d_hidden)
            self.pool_mode = str(pool_mode)
            self.n_classes = int(n_classes)
            self.d_proj = int(d_proj)
            self.d_emb = int(d_emb)
            self.include_extra_eval_layers = bool(include_extra_eval_layers) and (self.pool_mode == "reader_b")
            n_layers = int(getattr(base_model.config, "num_hidden_layers", 36))
            self.l1_idx, self.l2_idx, self.l3_idx = select_reader_b_layer_indices(n_layers)
            self.extra_eval_layers: Tuple[int, ...] = (
                select_reader_b_extra_eval_layer_indices(n_layers) if self.include_extra_eval_layers else ()
            )
            self.view_names: Tuple[str, ...] = build_reader_view_names(
                self.pool_mode, (self.l1_idx, self.l2_idx, self.l3_idx), self.extra_eval_layers
            )

            self._hook_cache: Dict[int, torch.Tensor] = {}
            self._eval_stream_means: Dict[int, torch.Tensor] = {}
            self._collect_extra_eval_views: bool = False
            self._active_valid_mask: Optional[torch.Tensor] = None
            self._active_valid_lens: Optional[torch.Tensor] = None
            self._hooks: List[Any] = []
            if self.pool_mode == "reader_b":
                layers_mod = _find_transformer_layers(base_model)
                if layers_mod is None:
                    raise RuntimeError("`reader_b` selective hooks failed: could not locate transformer `layers` ModuleList!")
                for l_1idx in (self.l1_idx, self.l2_idx):
                    blk_i = max(0, min(len(layers_mod) - 1, l_1idx - 1))

                    def _mk_hook(key: int) -> Callable[..., None]:
                        def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                            self._hook_cache[key] = out[0] if isinstance(out, tuple) else out
                        return _hk

                    self._hooks.append(layers_mod[blk_i].register_forward_hook(_mk_hook(l_1idx)))

                for slot_i, e_1idx in enumerate(self.extra_eval_layers):
                    blk_e = max(0, min(len(layers_mod) - 1, e_1idx - 1))

                    def _mk_eval_stream_hook(slot_key: int) -> Callable[..., None]:
                        def _ehk(_mod: Any, _inp: Any, out: Any) -> None:
                            if not self._collect_extra_eval_views or self._active_valid_mask is None or self._active_valid_lens is None:
                                return
                            h_tok = (out[0] if isinstance(out, tuple) else out).detach()
                            vf_e = self._active_valid_mask.to(device=h_tok.device).float().unsqueeze(-1)
                            lns_e = self._active_valid_lens.to(device=h_tok.device)
                            self._eval_stream_means[slot_key] = (h_tok.float() * vf_e).sum(dim=1) / lns_e
                        return _ehk

                    self._hooks.append(layers_mod[blk_e].register_forward_hook(_mk_eval_stream_hook(slot_i)))

            if self.pool_mode == "reader_a":
                self.ln_a = nn.LayerNorm(self.d_hidden)
                self.proj_a = nn.Linear(self.d_hidden, self.d_emb)
                self.cls_lin = nn.Linear(self.d_hidden, self.n_classes)
                self.pair_lin = nn.Linear(self.d_hidden, len(INTRA_28_PAIRS))
                self.fam_lin = nn.Linear(self.d_hidden, len(CLADE_GROUPS))
            else:
                self.l_norms = nn.ModuleList([nn.LayerNorm(self.d_hidden) for _ in range(3)])
                self.l_projs = nn.ModuleList([nn.Linear(self.d_hidden, self.d_proj) for _ in range(3)])
                self.att_q = nn.Parameter(torch.randn(3, self.d_proj) * 0.02)
                self.out_proj = nn.Linear(3 * 3 * self.d_proj, self.d_emb)
                self.out_ln = nn.LayerNorm(self.d_emb)
                self.cls_lin = nn.Linear(self.d_emb, self.n_classes)
                self.pair_lin = nn.Linear(self.d_emb, len(INTRA_28_PAIRS))
                self.fam_lin = nn.Linear(self.d_emb, len(CLADE_GROUPS))
                self.prototypes = nn.Parameter(torch.randn(self.n_classes, self.d_emb) * 0.04)
                self.cos_alpha = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
                self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

        def move_head_to(self, device: torch.device) -> None:
            for nm, ch in self.named_children():
                if nm != "base":
                    ch.to(device)
            for nm, prm in self.named_parameters(recurse=False):
                prm.data = prm.data.to(device)

        def _extract_features(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            collect_views: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
            self._hook_cache.clear()
            self._eval_stream_means.clear()
            valid_pre = attention_mask > 0
            lens_pre = valid_pre.sum(dim=1).clamp_min(1)
            if collect_views and len(self.extra_eval_layers) > 0:
                self._active_valid_mask = valid_pre
                self._active_valid_lens = lens_pre.float().unsqueeze(-1)
                self._collect_extra_eval_views = True
            else:
                self._active_valid_mask = None
                self._active_valid_lens = None
                self._collect_extra_eval_views = False

            extra_means_collected: List[torch.Tensor] = []
            try:
                out = self.base(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)
                h_last = out.last_hidden_state
                B, T, _ = h_last.shape
                dev = h_last.device
                valid = valid_pre.to(dev)
                lens = lens_pre.to(dev)
                last_idx = (lens - 1).clamp(max=T - 1)
                ar = torch.arange(B, device=dev)

                if self.pool_mode == "reader_a":
                    h_l = h_last[ar, last_idx].float()
                    z_a = self.ln_a(h_l)
                    z_norm = F.normalize(self.proj_a(z_a), dim=-1)
                    s_u = self.cls_lin(z_a)
                    s_p28 = self.pair_lin(z_a)
                    s_fam = self.fam_lin(z_a)
                    if not collect_views:
                        return s_u, s_p28, s_fam, z_norm, ()
                    v_mean = (h_last.float() * valid.float().unsqueeze(-1)).sum(dim=1) / lens.float().unsqueeze(-1)
                    return s_u, s_p28, s_fam, z_norm, (h_l, v_mean, z_norm)

                if self.l1_idx not in self._hook_cache or self.l2_idx not in self._hook_cache:
                    raise RuntimeError(f"`reader_b` selective hooks missed layers ({self.l1_idx}, {self.l2_idx}); got {list(self._hook_cache.keys())}")
                h_l1 = self._hook_cache.pop(self.l1_idx)
                h_l2 = self._hook_cache.pop(self.l2_idx)
                if collect_views and len(self.extra_eval_layers) > 0:
                    for slot_i, e_1idx in enumerate(self.extra_eval_layers):
                        if slot_i not in self._eval_stream_means:
                            raise RuntimeError(f"`reader_b+` streaming eval hook missed layer {e_1idx} (slot={slot_i})!")
                        extra_means_collected.append(self._eval_stream_means.pop(slot_i))
            finally:
                self._hook_cache.clear()
                self._eval_stream_means.clear()
                self._active_valid_mask = None
                self._active_valid_lens = None
                self._collect_extra_eval_views = False

            hs_3 = (h_l1, h_l2, h_last)
            pooled_all: List[torch.Tensor] = []
            views_out: List[torch.Tensor] = []
            vf = valid.float().unsqueeze(-1)
            for li, h_cur in enumerate(hs_3):
                hp = self.l_projs[li](self.l_norms[li](h_cur.float()))  # (B, T, d_proj)
                v_last = hp[ar, last_idx]
                v_mean = (hp * vf).sum(dim=1) / lens.float().unsqueeze(-1)
                att_sc = torch.einsum("btd,d->bt", hp, self.att_q[li]).masked_fill(~valid, -1.0e4)
                att_w = torch.softmax(att_sc, dim=1).unsqueeze(-1)
                v_att = (hp * att_w).sum(dim=1)
                pooled_all.extend([v_last, v_mean, v_att])
                if collect_views:
                    views_out.extend([v_last, v_mean, v_att])
            z = self.out_ln(self.out_proj(torch.cat(pooled_all, dim=-1)))
            z_norm = F.normalize(z, dim=-1)
            s_lin = self.cls_lin(z)
            proto = F.normalize(self.prototypes.float(), dim=-1)
            s_cos = self.logit_scale.float().exp().clamp(2.0, 24.0) * (z_norm @ proto.transpose(0, 1))
            s_u = s_lin + self.cos_alpha.float().clamp(-0.5, 0.5) * s_cos
            s_p28 = self.pair_lin(z)
            s_fam = self.fam_lin(z)
            if collect_views:
                views_out.append(z_norm)
                views_out.extend(extra_means_collected)
            return s_u, s_p28, s_fam, z_norm, tuple(views_out)

        def extract_views_and_logits(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
            return self._extract_features(input_ids, attention_mask, collect_views=True)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            s_u, s_p28, s_fam, z_n, _ = self._extract_features(input_ids, attention_mask, collect_views=False)
            return s_u, s_p28, s_fam, z_n


    def compute_stage_m_loss(
        s_unary: torch.Tensor,
        s_p28: torch.Tensor,
        s_fam: torch.Tensor,
        y_batch: torch.Tensor,
        loss_mode: str = "ce",
        label_smoothing: float = 0.015,
    ) -> torch.Tensor:
        """`#404` Item 4: 100% CE baseline default (`--loss-mode ce`), fixed `fam_lut=-100` for `--loss-mode full`."""
        l_ce = F.cross_entropy(s_unary.float(), y_batch, label_smoothing=float(label_smoothing))
        if loss_mode == "ce":
            return l_ce
        pair_losses: List[torch.Tensor] = []
        for kp, (ca, cb) in enumerate(INTRA_28_PAIRS):
            ma = y_batch == ca
            mb = y_batch == cb
            m_ab = ma | mb
            if bool(m_ab.any()):
                pair_losses.append(F.binary_cross_entropy_with_logits(s_p28[m_ab, kp].float(), ma[m_ab].float()))
        l_p28 = torch.stack(pair_losses).mean() if pair_losses else torch.zeros((), dtype=torch.float32, device=s_unary.device)
        # Fixed `fam_lut = -100` so `qwen3.8-max` (class 17) is NEVER assigned to clade 0!
        fam_lut = torch.full((18,), -100, dtype=torch.long, device=s_unary.device)
        for fi, cl in enumerate(CLADE_GROUPS):
            for c_i in cl:
                fam_lut[c_i] = fi
        y_fam = fam_lut[y_batch]
        l_fam = (
            F.cross_entropy(s_fam.float(), y_fam, ignore_index=-100, label_smoothing=0.02)
            if bool((y_fam != -100).any())
            else torch.zeros((), dtype=torch.float32, device=s_unary.device)
        )
        return 0.85 * l_ce + 0.10 * l_p28 + 0.05 * l_fam


# =============================================================================
# 5. Atomic Salami Engine + 2-Gen Verified Wall-Clock Checkpointing (`P0-R1, R4, R5, R6`)
# =============================================================================

@dataclass
class AtomicTrainState:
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
    eff_batch_sz: int
    cur_micro_bs: int
    pool_pack: Dict[str, Any]
    rng: np.random.Generator
    visited_mask: np.ndarray
    row_margins: np.ndarray
    row_rivals: np.ndarray
    C_live: np.ndarray
    loss_fn: Callable[..., Any]
    torch_mod: Any
    loss_mode: str = "ce"
    label_smoothing: float = 0.015
    ckpt_path: Optional[str] = None
    ckpt_minutes: float = 20.0
    run_id: str = ""
    pilot_rows: int = 0
    dataset_fingerprint: str = ""
    partition_fingerprint: str = ""
    training_config_hash: str = ""
    base_revision: str = "unknown"
    tokenizer_revision: str = "unknown"
    start_slice_idx: int = 0
    start_batch_idx: int = 0
    steps_done: int = 0
    rows_attempted: int = 0
    rows_committed: int = 0
    non_pad_tokens: int = 0
    nan_skips: int = 0
    overflow_skips: int = 0
    oom_retries: int = 0


def clear_train_state_optimizer_refs_(st: AtomicTrainState) -> None:
    """`#424` Precision 1a / `P0-R4`: Drop live optimizer/scheduler/scaler refs on `AtomicTrainState`."""
    st.opt = None
    st.sched = None
    st.scaler = None


def clear_train_state_model_refs_(st: AtomicTrainState) -> None:
    """`#424` Precision 1b / `P0-R4`: Drop live model/tokenizer refs on `AtomicTrainState`."""
    st.model = None
    st.tok = None


def _verify_checkpoint_payload_integrity(ck: Any, st: AtomicTrainState) -> None:
    if not isinstance(ck, dict) or "trainable_sd" not in ck or "next_slice_idx" not in ck or "next_batch_idx" not in ck:
        raise RuntimeError("Corrupt or incomplete Stage-M checkpoint payload!")
    if int(ck.get("pilot_rows", 0)) != int(st.pilot_rows):
        raise RuntimeError(
            f"Checkpoint `pilot_rows` mismatch: ckpt={ck.get('pilot_rows')} vs current={st.pilot_rows}"
        )
    for fk in ("run_id", "dataset_fingerprint", "partition_fingerprint", "training_config_hash"):
        exp_v = str(getattr(st, fk, "") or "")
        got_v = str(ck.get(fk, "") or "")
        if exp_v and got_v and exp_v != got_v:
            raise RuntimeError(f"Checkpoint `{fk}` mismatch: expected {exp_v!r}, got {got_v!r}")
    if st.model is not None and hasattr(st.model, "named_parameters"):
        exp_keys = {k for k, v in st.model.named_parameters() if getattr(v, "requires_grad", False)}
        got_keys = set(ck["trainable_sd"].keys())
        if got_keys != exp_keys:
            raise RuntimeError(
                f"Checkpoint trainable key-set mismatch: missing={sorted(exp_keys - got_keys)[:5]}, "
                f"unexpected={sorted(got_keys - exp_keys)[:5]}"
            )


def save_atomic_checkpoint(st: AtomicTrainState, next_slice_idx: int, next_batch_idx: int) -> None:
    """
    `P0-R6`: Writes full state to a temp file, verifies readback integrity before rotation,
    rotates existing primary checkpoint to `.prev` (retaining **2 verified checkpoint generations**),
    and atomically promotes `tmp -> st.ckpt_path`.
    """
    if not st.ckpt_path or not hasattr(st.torch_mod, "save"):
        return
    os.makedirs(os.path.dirname(os.path.abspath(st.ckpt_path)), exist_ok=True)
    tmp_p = f"{st.ckpt_path}.tmp.{os.getpid()}"
    prev_p = f"{st.ckpt_path}.prev"
    tm = st.torch_mod
    trainable_sd = {
        k: (v.detach().cpu().clone() if hasattr(v.detach().cpu(), "clone") else v.detach().cpu())
        for k, v in st.model.named_parameters()
        if getattr(v, "requires_grad", False)
    }
    payload = {
        "format_version": 3,
        "manifest_revision": 2,
        "run_id": str(st.run_id),
        "pilot_rows": int(st.pilot_rows),
        "dataset_fingerprint": str(st.dataset_fingerprint),
        "partition_fingerprint": str(st.partition_fingerprint),
        "training_config_hash": str(st.training_config_hash),
        "base_revision": str(st.base_revision),
        "tokenizer_revision": str(st.tokenizer_revision),
        "next_slice_idx": int(next_slice_idx),
        "next_batch_idx": int(next_batch_idx),
        "trainable_sd": trainable_sd,
        "optimizer": st.opt.state_dict() if hasattr(st.opt, "state_dict") else None,
        "scheduler": st.sched.state_dict() if hasattr(st.sched, "state_dict") else None,
        "scaler": st.scaler.state_dict() if hasattr(st.scaler, "state_dict") else None,
        "numpy_rng": pickle.loads(pickle.dumps(st.rng.bit_generator.state)),
        "python_rng": random.getstate(),
        "torch_rng": tm.get_rng_state() if hasattr(tm, "get_rng_state") else None,
        "cuda_rng": tm.cuda.get_rng_state_all() if (st.use_cuda and hasattr(tm.cuda, "get_rng_state_all")) else None,
        "visited_mask": st.visited_mask.copy(),
        "row_margins": st.row_margins.copy(),
        "row_rivals": st.row_rivals.copy(),
        "C_live": st.C_live.copy(),
        "cur_micro_bs": int(st.cur_micro_bs),
        "steps_done": int(st.steps_done),
        "rows_attempted": int(st.rows_attempted),
        "rows_committed": int(st.rows_committed),
        "non_pad_tokens": int(st.non_pad_tokens),
        "nan_skips": int(st.nan_skips),
        "overflow_skips": int(st.overflow_skips),
        "oom_retries": int(st.oom_retries),
    }
    tm.save(payload, tmp_p)
    if os.path.exists(tmp_p):
        with open(tmp_p, "rb+") as f_sync:
            f_sync.flush()
            os.fsync(f_sync.fileno())
    if hasattr(tm, "load"):
        ck_ver = tm.load(tmp_p, map_location="cpu", weights_only=False)
        if not isinstance(ck_ver, dict) or int(ck_ver.get("next_slice_idx", -1)) != int(next_slice_idx) or int(ck_ver.get("next_batch_idx", -1)) != int(next_batch_idx):
            raise RuntimeError(f"Atomic checkpoint readback verification failed on {tmp_p}!")
    if os.path.exists(st.ckpt_path):
        os.replace(st.ckpt_path, prev_p)
    os.replace(tmp_p, st.ckpt_path)


def load_atomic_checkpoint(st: AtomicTrainState) -> bool:
    """
    Loads the newest verified checkpoint generation (`st.ckpt_path`, falling back to
    `st.ckpt_path + ".prev"` ONLY on file corruption/truncation; metadata/fingerprint
    mismatches ALWAYS fail closed with `RuntimeError`).
    """
    if not st.ckpt_path or not hasattr(st.torch_mod, "load"):
        return False
    prev_p = f"{st.ckpt_path}.prev"
    candidates = [p for p in (st.ckpt_path, prev_p) if os.path.exists(p)]
    if not candidates:
        return False

    tm = st.torch_mod
    ck = None
    last_corrupt_err: Optional[Exception] = None
    for idx_c, cand_p in enumerate(candidates):
        try:
            loaded = tm.load(cand_p, map_location="cpu", weights_only=False)
            if not isinstance(loaded, dict) or "trainable_sd" not in loaded or "visited_mask" not in loaded:
                raise EOFError(f"Incomplete checkpoint dictionary in {cand_p}")
        except (EOFError, pickle.UnpicklingError, OSError, RuntimeError, ValueError) as exc:
            last_corrupt_err = exc
            if idx_c + 1 < len(candidates):
                print(f"[Stage M Warning] Primary checkpoint `{cand_p}` unreadable ({type(exc).__name__}); falling back to `{candidates[idx_c+1]}`.", flush=True)
                continue
            raise RuntimeError(f"All checkpoint generations unreadable ({candidates}): {exc}") from exc
        _verify_checkpoint_payload_integrity(loaded, st)
        ck = loaded
        break

    if ck is None:
        raise RuntimeError(f"Failed to load atomic checkpoint: {last_corrupt_err}")

    for nm_p, prm in st.model.named_parameters():
        if nm_p in ck["trainable_sd"]:
            src_v = ck["trainable_sd"][nm_p]
            prm.data.copy_(src_v.to(prm.device) if hasattr(src_v, "to") else src_v)
    if ck.get("optimizer") is not None and hasattr(st.opt, "load_state_dict"):
        st.opt.load_state_dict(ck["optimizer"])
    if ck.get("scheduler") is not None and hasattr(st.sched, "load_state_dict"):
        st.sched.load_state_dict(ck["scheduler"])
    if ck.get("scaler") is not None and hasattr(st.scaler, "load_state_dict"):
        st.scaler.load_state_dict(ck["scaler"])
    if ck.get("numpy_rng") is not None:
        st.rng.bit_generator.state = ck["numpy_rng"]
    if ck.get("python_rng") is not None:
        random.setstate(ck["python_rng"])
    if ck.get("torch_rng") is not None and hasattr(tm, "set_rng_state"):
        tm.set_rng_state(ck["torch_rng"])
    if st.use_cuda and ck.get("cuda_rng") is not None and hasattr(tm.cuda, "set_rng_state_all"):
        tm.cuda.set_rng_state_all(ck["cuda_rng"])
    st.visited_mask[:] = ck["visited_mask"]
    st.row_margins[:] = ck["row_margins"]
    st.row_rivals[:] = ck["row_rivals"]
    st.C_live[:] = ck["C_live"]
    st.cur_micro_bs = int(ck.get("cur_micro_bs", st.cur_micro_bs))
    st.start_slice_idx = int(ck["next_slice_idx"])
    st.start_batch_idx = int(ck["next_batch_idx"])
    st.steps_done = int(ck.get("steps_done", 0))
    st.rows_attempted = int(ck.get("rows_attempted", 0))
    st.rows_committed = int(ck.get("rows_committed", 0))
    st.non_pad_tokens = int(ck.get("non_pad_tokens", 0))
    st.nan_skips = int(ck.get("nan_skips", 0))
    st.overflow_skips = int(ck.get("overflow_skips", 0))
    st.oom_retries = int(ck.get("oom_retries", 0))
    return True


def _is_grad_norm_finite(grad_norm: Any, tm: Any) -> bool:
    if grad_norm is None:
        return True
    if isinstance(grad_norm, (float, int, np.floating, np.integer)):
        return bool(math.isfinite(float(grad_norm)))
    if hasattr(tm, "isfinite"):
        res = tm.isfinite(grad_norm)
        return bool(res.item()) if hasattr(res, "item") else bool(res)
    if hasattr(grad_norm, "item"):
        return bool(math.isfinite(float(grad_norm.item())))
    return True


def execute_atomic_salami_stage(
    st: AtomicTrainState,
    stage_label: str,
    salami_slices: Sequence[Sequence[np.ndarray]],
    max_batch_retries: int = 8,
    max_steps_this_call: int = 0,
) -> Dict[str, Any]:
    tm = st.torch_mod
    oom_cls = getattr(getattr(tm, "cuda", None), "OutOfMemoryError", RuntimeError)
    train_texts = st.pool_pack["train_texts"]
    train_y = st.pool_pack["train_y"]
    t0 = time.time()
    last_ckpt_t = t0
    init_committed = int(st.rows_committed)
    init_tokens = int(st.non_pad_tokens)
    init_steps = int(st.steps_done)
    correct_seen = 0
    total_seen = 0

    for s_idx, slice_batches in enumerate(salami_slices):
        if s_idx < int(st.start_slice_idx):
            continue
        st.model.train()
        slice_loss_sum = 0.0
        slice_batches_committed = 0
        for b_idx, r_ids in enumerate(slice_batches):
            if s_idx == int(st.start_slice_idx) and b_idx < int(st.start_batch_idx):
                continue
            B_cur = len(r_ids)
            if B_cur == 0:
                continue
            st.rows_attempted += B_cur
            b_texts = []
            for r_i in r_ids:
                tx_c, _ = maybe_byte_preserving_crop_70_10_10_10(train_texts[int(r_i)], st.rng)
                b_texts.append(tx_c if tx_c.strip() else ".")

            enc = st.tok(b_texts, truncation=False, padding=False)
            seq_list = [
                sample_long_token_window_65_35(raw_s, st.max_train_len, st.rng)[0]
                for raw_s in enc["input_ids"]
            ]
            len_order = np.argsort([len(s) for s in seq_list], kind="mergesort")
            y_np = train_y[r_ids]

            committed = False
            attempts = 0
            staged_updates: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            step_loss_val = 0.0

            while not committed and attempts < int(max_batch_retries):
                attempts += 1
                staged_updates.clear()
                st.opt.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                all_finite = True
                batch_tokens = 0
                try:
                    for ch_st in range(0, B_cur, st.cur_micro_bs):
                        ch_loc = len_order[ch_st : min(ch_st + st.cur_micro_bs, B_cur)]
                        c_len = len(ch_loc)
                        max_t = min(st.max_train_len, ((max(max(len(seq_list[int(q_i)]) for q_i in ch_loc), 4) + 7) // 8) * 8)
                        inp_np = np.full((c_len, max_t), st.pad_id, dtype=np.int64)
                        msk_np = np.zeros((c_len, max_t), dtype=np.int64)
                        for b_j, loc_i in enumerate(ch_loc):
                            sq = seq_list[int(loc_i)][:max_t]
                            inp_np[b_j, : len(sq)] = sq
                            msk_np[b_j, : len(sq)] = 1
                            batch_tokens += len(sq)

                        ids_t = tm.from_numpy(inp_np).to(st.device)
                        msk_t = tm.from_numpy(msk_np).to(st.device)
                        y_t = tm.as_tensor(y_np[ch_loc], dtype=tm.long, device=st.device)
                        w_micro = float(c_len) / float(max(B_cur, 1))
                        ctx = (
                            tm.amp.autocast("cuda", dtype=st.amp_dtype, enabled=st.use_amp)
                            if st.use_cuda
                            else tm.amp.autocast("cpu", enabled=False)
                        )
                        with ctx:
                            s_u, s_p28, s_fam, _ = st.model(ids_t, msk_t)
                            loss_raw = st.loss_fn(
                                s_u, s_p28, s_fam, y_t, loss_mode=st.loss_mode, label_smoothing=st.label_smoothing
                            )
                            loss = loss_raw * w_micro

                        if not bool(tm.isfinite(loss)):
                            all_finite = False
                            st.nan_skips += 1
                            break

                        st.scaler.scale(loss).backward()
                        step_loss_val += float(loss_raw.detach().item()) * w_micro
                        with tm.no_grad():
                            s_det = s_u.detach().float()
                            pr_b = tm.softmax(s_det, dim=-1).cpu().numpy()
                            staged_updates.append((r_ids[ch_loc], y_np[ch_loc], s_det.cpu().numpy(), pr_b))

                    if not all_finite:
                        st.opt.zero_grad(set_to_none=True)
                        continue

                    prev_sc = float(st.scaler.get_scale()) if hasattr(st.scaler, "get_scale") else 1.0
                    st.scaler.unscale_(st.opt)
                    grad_norm = tm.nn.utils.clip_grad_norm_(st.model.parameters(), 1.0)
                    # `P0-R5`: Verify grad_norm finiteness BEFORE stepping optimizer (critical for BF16)!
                    if not _is_grad_norm_finite(grad_norm, tm):
                        st.nan_skips += 1
                        if hasattr(st.scaler, "is_enabled") and st.scaler.is_enabled():
                            try:
                                st.scaler.update(max(prev_sc * 0.5, 1.0))
                            except TypeError:
                                st.scaler.update()
                        st.opt.zero_grad(set_to_none=True)
                        continue

                    st.scaler.step(st.opt)
                    st.scaler.update()
                    new_sc = float(st.scaler.get_scale()) if hasattr(st.scaler, "get_scale") else prev_sc
                    if hasattr(st.scaler, "is_enabled") and st.scaler.is_enabled() and new_sc < prev_sc:
                        st.overflow_skips += 1
                        st.opt.zero_grad(set_to_none=True)
                        continue

                    # Atomic commit ONLY after finite backward, finite grad_norm, AND successful optimizer step!
                    st.sched.step()
                    st.opt.zero_grad(set_to_none=True)
                    st.steps_done += 1
                    st.rows_committed += B_cur
                    st.non_pad_tokens += batch_tokens
                    for rc_sub, yc_sub, s_np, pr_b in staged_updates:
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
                    slice_loss_sum += step_loss_val
                    slice_batches_committed += 1
                    committed = True
                except (oom_cls, RuntimeError) as exc:
                    if not isinstance(exc, oom_cls) and "out of memory" not in str(exc).lower():
                        raise
                    st.opt.zero_grad(set_to_none=True)
                    gc.collect()
                    if st.use_cuda:
                        tm.cuda.empty_cache()
                    if st.cur_micro_bs <= 1:
                        raise
                    st.cur_micro_bs = max(1, st.cur_micro_bs // 2)
                    st.oom_retries += 1
                    attempts = max(0, attempts - 1)
                    print(f"    [`{st.tag}` Auto-OOM] Halved micro_bs -> {st.cur_micro_bs}", flush=True)

            # `P0-R1`: Hard fail on retry exhaustion — preserve uncommitted `(s_idx, b_idx)`!
            if not committed:
                save_atomic_checkpoint(st, s_idx, b_idx)
                raise RuntimeError(
                    f"[{st.tag}] Batch retry exhaustion ({attempts}/{max_batch_retries}) at "
                    f"uncommitted cursor (slice={s_idx}, batch={b_idx}); "
                    f"nan={st.nan_skips}, ovf={st.overflow_skips}, oom={st.oom_retries}."
                )

            if int(max_steps_this_call) > 0 and (int(st.steps_done) - init_steps) >= int(max_steps_this_call):
                next_s, next_b = (s_idx, b_idx + 1) if (b_idx + 1) < len(slice_batches) else (s_idx + 1, 0)
                save_atomic_checkpoint(st, next_s, next_b)
                el_p = max(time.time() - t0, 1e-3)
                sess_c = max(0, int(st.rows_committed) - init_committed)
                sess_t = max(0, int(st.non_pad_tokens) - init_tokens)
                return {
                    "interrupted_after_steps": int(st.steps_done) - init_steps,
                    "live_acc_pct": round(100.0 * correct_seen / float(max(total_seen, 1)), 2),
                    "rows_attempted": int(st.rows_attempted),
                    "rows_committed": int(st.rows_committed),
                    "session_rows_committed": sess_c,
                    "pass_per_sec": round(float(sess_c) / el_p, 3),
                    "non_pad_tok_per_sec": round(float(sess_t) / el_p, 1),
                    "nan_skips": int(st.nan_skips),
                    "overflow_skips": int(st.overflow_skips),
                    "oom_retries": int(st.oom_retries),
                    "elapsed_sec": round(el_p, 2),
                }

            if (b_idx + 1) < len(slice_batches) and (time.time() - last_ckpt_t) >= float(st.ckpt_minutes) * 60.0:
                save_atomic_checkpoint(st, s_idx, b_idx + 1)
                last_ckpt_t = time.time()

        save_atomic_checkpoint(st, s_idx + 1, 0)
        last_ckpt_t = time.time()
        el = max(time.time() - t0, 1e-3)
        sess_rows_now = max(0, int(st.rows_committed) - init_committed)
        sess_toks_now = max(0, int(st.non_pad_tokens) - init_tokens)
        print(
            f"  [`{st.tag}` {stage_label} Slice {s_idx+1}/{len(salami_slices)}] "
            f"loss={slice_loss_sum/max(slice_batches_committed,1):.4f} acc={100.0*correct_seen/max(total_seen,1):.2f}% "
            f"pass/s={sess_rows_now/el:.2f} tok/s={sess_toks_now/el:.0f} "
            f"nan={st.nan_skips} ovf={st.overflow_skips} oom={st.oom_retries}",
            flush=True,
        )

    el_tot = max(time.time() - t0, 1e-3)
    sess_committed = max(0, int(st.rows_committed) - init_committed)
    sess_tokens = max(0, int(st.non_pad_tokens) - init_tokens)
    return {
        "live_acc_pct": round(100.0 * correct_seen / float(max(total_seen, 1)), 2),
        "rows_attempted": int(st.rows_attempted),
        "rows_committed": int(st.rows_committed),
        "session_rows_committed": sess_committed,
        "pass_per_sec": round(float(sess_committed) / el_tot, 3),
        "non_pad_tok_per_sec": round(float(sess_tokens) / el_tot, 1),
        "nan_skips": int(st.nan_skips),
        "overflow_skips": int(st.overflow_skips),
        "oom_retries": int(st.oom_retries),
        "elapsed_sec": round(el_tot, 2),
    }


# =============================================================================
# 6. Open-Pool Loader (`data_manifest.json` + `--offline-only`), GPU Extraction & Main
# =============================================================================

def load_or_bootstrap_open_pool_270k(
    comp_df: Any,
    cache_dir: str = "/content/vox_full_cache",
    offline_only: bool = False,
    data_manifest_path: Optional[str] = None,
) -> Tuple[Any, str, Optional[str]]:
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    manifest_file = data_manifest_path or os.path.join(cache_dir, "data_manifest.json")
    pinned_manifest: Optional[Dict[str, Any]] = None
    if os.path.exists(manifest_file):
        with open(manifest_file, "r", encoding="utf-8") as fm:
            pinned_manifest = json.load(fm)

    pool_idx_path = os.path.join(cache_dir, "pool_stage_m_purified_270k.parquet")
    valid_models = set(comp_df["model"].astype(str).unique())
    forbidden = {"flag_near_train_prompt", "flag_train_prompt_regen"}
    for cand_pq in (pool_idx_path, os.path.join(cache_dir, "pool_stage_l_purified_270k.parquet")):
        if os.path.exists(cand_pq):
            if pinned_manifest and pinned_manifest.get("purified_parquet_sha256"):
                live_sha = compute_file_sha256(cand_pq)
                if live_sha != pinned_manifest["purified_parquet_sha256"]:
                    if cand_pq == pool_idx_path or not os.path.exists(pool_idx_path):
                        raise RuntimeError(
                            f"Warm purified parquet SHA-256 mismatch on {cand_pq}: "
                            f"expected {pinned_manifest['purified_parquet_sha256']}, got {live_sha}"
                        )
                    continue
            df = pd.read_parquet(cand_pq)
            if {"text", "model", "prompt_canon"}.issubset(df.columns) and len(forbidden & set(df.columns)) == 0 and len(df) >= 200000:
                print(f"[Stage M] Reused warm purified Open Pool parquet: {cand_pq} ({len(df):,} rows)", flush=True)
                return df[df["model"].isin(valid_models)].reset_index(drop=True), cand_pq, None

    import subprocess
    import pyarrow.parquet as pq_mod

    hits = sorted(
        glob.glob("/root/.cache/kagglehub/**/ntl_open_pool.parquet", recursive=True)
        + glob.glob("/content/**/ntl_open_pool.parquet", recursive=True)
        + glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)
    )
    if not hits:
        if offline_only:
            raise RuntimeError(
                "--offline-only is set: network `kagglehub.dataset_download` and `pip install` are forbidden, "
                "and no local Open Pool parquet was found!"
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
    if pinned_manifest and pinned_manifest.get("raw_parquet_sha256"):
        live_raw_sha = compute_file_sha256(raw_pq)
        if live_raw_sha != pinned_manifest["raw_parquet_sha256"]:
            raise RuntimeError(
                f"Raw Open Pool parquet SHA-256 mismatch on {raw_pq}: "
                f"expected {pinned_manifest['raw_parquet_sha256']}, got {live_raw_sha}"
            )
    avail = set(pq_mod.ParquetFile(raw_pq).schema.names)
    cols = [c for c in ("id", "text", "model", "prompt_canon", "match_weight", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen") if c in avail]
    pdf = pd.read_parquet(raw_pq, columns=cols)
    pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(valid_models)].copy()
    if "flag_near_train_prompt" in pdf.columns:
        pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in pdf.columns:
        pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in pdf.columns:
        pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
    if "match_weight" in pdf.columns:
        pdf = pdf.sort_values("match_weight", ascending=False, kind="mergesort")
    pdf = pdf.drop_duplicates(["prompt_canon", "model"])
    comp_norms = {normalize_text(t) for t in comp_df["text"].astype(str).tolist()}
    pdf["_norm"] = [normalize_text(t) for t in pdf["text"].astype(str).tolist()]
    pdf = pdf[~pdf["_norm"].isin(comp_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
    pdf[["text", "model", "prompt_canon"]].to_parquet(pool_idx_path, index=False)
    return pdf.reset_index(drop=True), pool_idx_path, raw_pq


def extract_causal_corpus_gpu(
    model: Any,
    tok: Any,
    texts: Sequence[str],
    device: Any,
    amp_dtype: Any,
    use_amp: bool,
    batch_size: int = 4,
    max_len: int = 384,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    model.eval()
    N = len(texts)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    raw_seqs: List[np.ndarray] = []
    full_lens = np.empty(N, dtype=np.int32)
    for st in range(0, N, 4096):
        enc = tok([str(t) if str(t).strip() else "." for t in texts[st : st + 4096]], truncation=False, padding=False)
        for bi, s in enumerate(enc["input_ids"]):
            arr = np.asarray(s, dtype=np.int32)
            if len(arr) == 0:
                arr = np.array([pad_id], dtype=np.int32)
            full_lens[st + bi] = len(arr)
            raw_seqs.append(arr[:max_len])

    order = np.argsort([len(s) for s in raw_seqs], kind="mergesort")

    def _run_seq_list(seqs: Sequence[np.ndarray], ord_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        M = len(seqs)
        S_loc = np.empty((M, model.n_classes), dtype=np.float32)
        P28_loc = np.empty((M, len(INTRA_28_PAIRS)), dtype=np.float32)
        v_loc: Optional[List[np.ndarray]] = None
        cur_bs = batch_size
        ptr = 0
        with torch.inference_mode():
            while ptr < M:
                sl = ord_idx[ptr : min(ptr + cur_bs, M)]
                B = len(sl)
                max_t = min(max_len, ((max(max(len(seqs[int(q_i)]) for q_i in sl), 4) + 7) // 8) * 8)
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
                        s_u, s_p28, _, _, views_t = model.extract_views_and_logits(inp_t, msk_t)
                    if v_loc is None:
                        v_loc = [np.empty((M, vt.shape[1]), dtype=np.float16) for vt in views_t]
                    S_loc[sl] = s_u.float().cpu().numpy()
                    P28_loc[sl] = s_p28.float().cpu().numpy()
                    for v_j, vt in enumerate(views_t):
                        v_loc[v_j][sl] = vt.float().cpu().numpy().astype(np.float16)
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
        return S_loc, P28_loc, v_loc if v_loc is not None else []

    S_out, P28_out, v_out = _run_seq_list(raw_seqs, order)
    long_idx = np.where(full_lens > max_len + 24)[0]
    if len(long_idx) > 0:
        tail_seqs: List[np.ndarray] = []
        enc_long = tok([str(texts[int(i)]) if str(texts[int(i)]).strip() else "." for i in long_idx], truncation=False, padding=False)
        for s in enc_long["input_ids"]:
            arr = np.asarray(s[-max_len:], dtype=np.int32)
            tail_seqs.append(arr if len(arr) > 0 else np.array([pad_id], dtype=np.int32))
        S_tail, P28_tail, v_tail = _run_seq_list(tail_seqs, np.argsort([len(s) for s in tail_seqs], kind="mergesort"))
        S_out[long_idx] = 0.65 * S_out[long_idx] + 0.35 * S_tail
        P28_out[long_idx] = 0.65 * P28_out[long_idx] + 0.35 * P28_tail
        for vi in range(len(v_out)):
            v_out[vi][long_idx] = (0.65 * v_out[vi][long_idx].astype(np.float32) + 0.35 * v_tail[vi].astype(np.float32)).astype(np.float16)
    return S_out, P28_out, v_out, full_lens


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="qwen3_8b", choices=sorted(BACKBONE_CATALOG.keys()))
    ap.add_argument("--pool-mode", default="reader_b", choices=("reader_a", "reader_b"))
    ap.add_argument("--loss-mode", default="ce", choices=("ce", "full"))
    ap.add_argument("--allow-fallback", action="store_true", default=False)
    ap.add_argument("--pilot-rows", type=int, default=0, help="Bounded pilot row cap (e.g. 6000); 0 = full 90% train partition.")
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--train-csv", default="/content/train.csv")
    ap.add_argument("--out-dir", default="/content/vox_full_results")
    ap.add_argument("--cache-dir", default="/content/vox_full_cache")
    ap.add_argument("--data-manifest", default="", help="Optional explicit path to immutable data_manifest.json.")
    ap.add_argument("--salami-slice-rows", type=int, default=18000)
    ap.add_argument("--seed", type=int, default=202607)
    ap.add_argument("--max-tr-l", type=int, default=0, help="Override max training sequence length (e.g. 320); 0 = hardware tier default.")
    ap.add_argument("--micro-bs", type=int, default=0, help="Override initial training micro-batch size; 0 = hardware tier default.")
    ap.add_argument("--eval-bs", type=int, default=0, help="Override evaluation extraction batch size (e.g. 12); 0 = hardware tier default.")
    ap.add_argument("--max-zwhite-dim", type=int, default=384, help="SVD cap on concatenated Z_white (<= 384 so N_tr=1457 >> D never dilutes FWL).")
    ap.add_argument("--no-extra-eval-layers", dest="extra_eval_layers", action="store_false", default=True, help="Disable optional L6/L15 detached eval-only streaming mean hooks in Reader B+.")
    ap.add_argument("--run-id", default="", help="Explicit run identifier pinned into checkpoints and reader_manifest.json.")
    ap.add_argument("--require-drive", action="store_true", default=False, help="Fail closed unless Google Drive (/content/drive/MyDrive) is mounted.")
    ap.add_argument("--offline-only", action="store_true", default=False, help="Forbid runtime pip installs and network dataset/model fetches.")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    if not HAS_TORCH:
        raise RuntimeError("PyTorch + CUDA required for QLoRA GPU training.")

    seed_everything_deterministic(args.seed, torch_mod=torch)

    import subprocess
    for pkg in ("bitsandbytes", "peft", "accelerate"):
        try:
            __import__(pkg)
        except ImportError as exc_pkg:
            if args.offline_only:
                raise RuntimeError(f"--offline-only forbids runtime pip install for missing package `{pkg}`!") from exc_pkg
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    if args.require_drive:
        drive_mounted = os.path.isdir("/content/drive/MyDrive")
        ckpt_on_drive = os.path.abspath(args.ckpt_dir).startswith("/content/drive/") if args.ckpt_dir else drive_mounted
        if not (drive_mounted and ckpt_on_drive):
            raise RuntimeError(
                f"--require-drive is set, but Google Drive (/content/drive/MyDrive) is not mounted "
                f"(drive_mounted={drive_mounted}, ckpt_dir={args.ckpt_dir!r})!"
            )

    import pandas as pd
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    from ntl_ext.config_data import make_split_55_25_20

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    ckpt_dir = args.ckpt_dir or (
        "/content/drive/MyDrive/vox_stage_m_ckpts"
        if os.path.isdir("/content/drive/MyDrive")
        else args.cache_dir
    )
    os.makedirs(ckpt_dir, exist_ok=True)

    spec = BACKBONE_CATALOG[args.backbone]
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
    tr_idx, va_idx, _ = make_split_55_25_20(comp_df, seed=42)
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    tr_word_cuts = np.quantile([len(comp_texts_2699[int(i)].split()) for i in tr_idx], [0.25, 0.50, 0.75]).tolist()

    manifest_file = args.data_manifest or os.path.join(args.cache_dir, "data_manifest.json")
    pool_df, purified_pq_path, raw_pq_path = load_or_bootstrap_open_pool_270k(
        comp_df,
        cache_dir=args.cache_dir,
        offline_only=bool(args.offline_only),
        data_manifest_path=manifest_file,
    )
    pool_y = np.array([c2i[str(m)] for m in pool_df["model"].astype(str)], dtype=np.int64)
    pool_pack = partition_open_pool_3way(
        pool_df["text"].astype(str).tolist(), pool_y, pool_df["prompt_canon"].astype(str).tolist(),
        comp_texts_2699, head_fit_frac=0.07, val_frac=0.03, seed=args.seed,
    )
    del pool_df
    gc.collect()

    data_manifest = build_or_verify_data_manifest(
        manifest_path=manifest_file,
        pool_pack=pool_pack,
        purified_parquet_path=purified_pq_path,
        raw_parquet_path=raw_pq_path,
        partition_seed=int(args.seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    has_bf16 = bool(use_cuda and torch.cuda.get_device_capability(device)[0] >= 8)
    amp_dtype = torch.bfloat16 if has_bf16 else torch.float16
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) if use_cuda else 0.0

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=amp_dtype,
    )
    local_only = True if args.offline_only else False
    cands = (spec["pinned_repo"],) + (spec["fallback_repos"] if args.allow_fallback else ())
    tok, base_mod, used_repo = None, None, None
    for cand in cands:
        try:
            print(f"[Stage M `{args.backbone}`] Loading 4-bit NF4 `{cand}` (offline={local_only}, trust_remote_code=False)...", flush=True)
            tok = AutoTokenizer.from_pretrained(cand, local_files_only=local_only, trust_remote_code=False)
            base_mod = AutoModel.from_pretrained(
                cand,
                quantization_config=bnb_cfg,
                torch_dtype=amp_dtype,
                device_map={"": 0},
                local_files_only=local_only,
                trust_remote_code=False,
            )
            used_repo = cand
            break
        except Exception as exc:
            print(f"  [Load error `{cand}`]: {type(exc).__name__}: {exc}", flush=True)
            tok, base_mod = None, None
    if tok is None or base_mod is None or used_repo is None:
        raise RuntimeError(f"Pinned repo `{spec['pinned_repo']}` failed to load (use --allow-fallback to permit fallbacks).")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_revision = str(getattr(getattr(base_mod, "config", None), "_commit_hash", None) or "unknown")
    tokenizer_revision = str(getattr(tok, "init_kwargs", {}).get("_commit_hash", None) or base_revision)

    seed_everything_deterministic(args.seed, torch_mod=torch)
    base_mod = prepare_model_for_kbit_training(base_mod, use_gradient_checkpointing=True)
    if hasattr(base_mod, "gradient_checkpointing_enable"):
        base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=int(spec["lora_r"]),
        lora_alpha=int(spec["lora_alpha"]),
        use_rslora=True,
        lora_dropout=0.04,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    base_mod = get_peft_model(base_mod, lora_cfg)
    d_hid = int(base_mod.config.hidden_size)
    model = CausalSelectiveHookReader(
        base_mod,
        d_hidden=d_hid,
        pool_mode=args.pool_mode,
        n_classes=18,
        include_extra_eval_layers=bool(args.extra_eval_layers),
    )
    model.move_head_to(device)

    if vram_gb >= 65.0:
        eff_bs, init_mbs, eval_bs, max_tr_l = 64, 16, 32, 512
    elif vram_gb >= 35.0:
        eff_bs, init_mbs, eval_bs, max_tr_l = 64, 8, 16, 384
    elif vram_gb >= 20.0:
        eff_bs, init_mbs, eval_bs, max_tr_l = 64, 4, 8, 384
    else:
        eff_bs, init_mbs, eval_bs, max_tr_l = 64, 2, 4, 320

    if int(args.max_tr_l) > 0:
        max_tr_l = int(args.max_tr_l)
    if int(args.micro_bs) > 0:
        init_mbs = int(args.micro_bs)
    if int(args.eval_bs) > 0:
        eval_bs = int(args.eval_bs)

    run_stem = f"{spec['out_stem']}_pilot{args.pilot_rows}" if int(args.pilot_rows) > 0 else spec["out_stem"]
    run_id = str(args.run_id).strip() or f"{run_stem}_{args.pool_mode}_s{args.seed}"
    training_config_hash = compute_training_config_hash({
        "backbone": args.backbone,
        "repo": used_repo,
        "pool_mode": args.pool_mode,
        "loss_mode": args.loss_mode,
        "lora_r": int(spec["lora_r"]),
        "lora_alpha": int(spec["lora_alpha"]),
        "lr_lora": float(spec["lr_lora"]),
        "lr_head": float(spec["lr_head"]),
        "eff_bs": int(eff_bs),
        "max_tr_l": int(max_tr_l),
        "salami_slice_rows": int(args.salami_slice_rows),
        "pilot_rows": int(args.pilot_rows),
        "seed": int(args.seed),
    })

    lora_wd, lora_nd, head_wd, head_nd = [], [], [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nd = (p.ndim <= 1) or any(k in nm.lower() for k in ("bias", "norm", "prototypes", "logit_scale", "cos_alpha", "att_q"))
        if nm.startswith("base."):
            (lora_nd if is_nd else lora_wd).append(p)
        else:
            (head_nd if is_nd else head_wd).append(p)
    opt = torch.optim.AdamW([
        {"params": lora_wd, "lr": float(spec["lr_lora"]), "weight_decay": 0.02},
        {"params": lora_nd, "lr": float(spec["lr_lora"]), "weight_decay": 0.0},
        {"params": head_wd, "lr": float(spec["lr_head"]), "weight_decay": 0.02},
        {"params": head_nd, "lr": float(spec["lr_head"]), "weight_decay": 0.0},
    ])

    rng = np.random.default_rng(args.seed)
    slices = build_train_salami_slices(
        pool_pack, batch_size=eff_bs, rng=rng, slice_target_rows=int(args.salami_slice_rows), pilot_rows=int(args.pilot_rows)
    )
    n_opt_total = max(1, sum(len(sl) for sl in slices))
    warm = max(10, int(0.05 * n_opt_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st_o: float(st_o + 1) / float(warm) if st_o < warm else 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(st_o - warm) / float(max(n_opt_total - warm, 1))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16), init_scale=4096.0)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    n_tr = pool_pack["n_train_rows"]
    ckpt_file = os.path.join(ckpt_dir, f"{run_stem}_{args.pool_mode}_atomic_ckpt.pt")

    st = AtomicTrainState(
        tag=f"{args.backbone}_{args.pool_mode}", model=model, tok=tok, opt=opt, sched=sched, scaler=scaler,
        device=device, use_cuda=use_cuda, use_amp=use_cuda, amp_dtype=amp_dtype, pad_id=pad_id,
        max_train_len=max_tr_l, eff_batch_sz=eff_bs, cur_micro_bs=init_mbs, pool_pack=pool_pack, rng=rng,
        visited_mask=np.zeros(n_tr, dtype=bool), row_margins=np.zeros(n_tr, dtype=np.float32),
        row_rivals=np.zeros(n_tr, dtype=np.int16), C_live=np.zeros((18, 18), dtype=np.float64),
        loss_fn=compute_stage_m_loss, torch_mod=torch, loss_mode=args.loss_mode, label_smoothing=0.015,
        ckpt_path=ckpt_file, ckpt_minutes=float(args.ckpt_minutes),
        run_id=run_id, pilot_rows=int(args.pilot_rows),
        dataset_fingerprint=data_manifest["dataset_fingerprint"],
        partition_fingerprint=data_manifest["partition_fingerprint"],
        training_config_hash=training_config_hash,
        base_revision=base_revision, tokenizer_revision=tokenizer_revision,
    )
    if load_atomic_checkpoint(st):
        print(f"[Stage M] Resumed atomically from {ckpt_file} (slice={st.start_slice_idx}, batch={st.start_batch_idx}, committed={st.rows_committed:,})", flush=True)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    train_stats = execute_atomic_salami_stage(st, "Train-Disjoint90", slices)
    n_open_pool_visited_pass1 = int(np.sum(st.visited_mask))
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if use_cuda else 0.0
    peak_res_gb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2) if use_cuda else 0.0

    # Save deployable adapter + tokenizer + head (`#404` Item 3 & `P0-R6` `manifest_revision: 2`)
    adapter_dir = os.path.join(args.out_dir, f"{run_stem}_adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    model.base.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    saved_lora_keys = extract_peft_lora_key_list(model)
    head_sd = extract_non_base_head_state_dict(model)
    head_pt_path = os.path.join(adapter_dir, "role_head.pt")
    torch.save(head_sd, head_pt_path)
    with open(head_pt_path, "rb") as fh_hash:
        ckpt_hash = hashlib.sha256(fh_hash.read()).hexdigest()[:16]

    # `P0-R4` (`#424` Precision 1a): Clear optimizer/scheduler/scaler refs on BOTH `st` and local scope!
    clear_train_state_optimizer_refs_(st)
    del opt, sched, scaler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # `#424` Precision 2 (`P0-R3 / P0-R7`): Align `prepare_model_for_kbit_training`-upcast non-4bit `fp32`
    # base buffers/weights back to `amp_dtype` BEFORE extracting `head_fit`, `val`, `comp_2699`, and `ref16_logits`!
    n_aligned_live = align_causal_reader_inference_dtypes_(model, amp_dtype, float32_dtype=torch.float32)
    print(f"[Stage M] Freed optimizer & aligned {n_aligned_live} non-4bit base tensors to {amp_dtype} for inference parity.", flush=True)

    S_hf, P28_hf, views_hf, lens_hf = extract_causal_corpus_gpu(model, tok, pool_pack["head_fit_texts"], device, amp_dtype, use_cuda, batch_size=eval_bs, max_len=384)
    S_val, P28_val, views_val, lens_val = extract_causal_corpus_gpu(model, tok, pool_pack["val_texts"], device, amp_dtype, use_cuda, batch_size=eval_bs, max_len=384)
    t_c = time.time()
    S_comp, P28_comp, views_comp, tok_len_comp = extract_causal_corpus_gpu(model, tok, comp_texts_2699, device, amp_dtype, use_cuda, batch_size=eval_bs, max_len=384)
    comp_ex_sec = time.time() - t_c

    live_view_names = tuple(model.view_names)
    live_extra_eval_layers = tuple(model.extra_eval_layers)
    fit_res = fit_openpool_multiview_head_on_disjoint_partition(
        [v.astype(np.float32) for v in views_hf], S_hf, pool_pack["head_fit_y"], pool_pack["head_fit_p"],
        [v.astype(np.float32) for v in views_comp], S_comp, n_classes=18,
        max_zwhite_dim=int(args.max_zwhite_dim),
        view_names=live_view_names,
        extra_eval_layers=live_extra_eval_layers,
    )
    assert fit_res["Z_white_comp"].shape[1] <= int(args.max_zwhite_dim), (
        f"Z_white dimension {fit_res['Z_white_comp'].shape[1]} exceeded max_zwhite_dim={args.max_zwhite_dim}!"
    )
    rms_p28_neu = max(float(np.sqrt(np.mean(P28_hf.astype(np.float64) ** 2))), 1e-4)
    # `P0-R2`: Zero neural `P28` weight when `loss_mode == "ce"`!
    P28_ens, w_p28_neu = blend_stage_m_p28_predictions(fit_res["P_comp_28"], P28_comp, rms_p28_neu, args.loss_mode)
    head_pack = dict(fit_res["offline_head_pack"])
    head_pack["rms_p28_neu"] = np.array([rms_p28_neu], dtype=np.float64)
    head_pack["neural_p28_weight"] = np.array([w_p28_neu], dtype=np.float64)
    head_npz_path = os.path.join(adapter_dir, "openpool_multiview_head.npz")
    np.savez_compressed(head_npz_path, **head_pack)

    manifest = {
        "schema_version": "stage_m_v1",
        "manifest_revision": 2,
        "run_id": run_id,
        "backbone": args.backbone,
        "repo": used_repo,
        "base_revision": base_revision,
        "tokenizer_revision": tokenizer_revision,
        "pool_mode": args.pool_mode,
        "loss_mode": args.loss_mode,
        "neural_p28_weight": float(w_p28_neu),
        "layers": [model.l1_idx, model.l2_idx, model.l3_idx],
        "extra_eval_layers": list(live_extra_eval_layers),
        "view_names": list(live_view_names),
        "n_views": len(live_view_names),
        "z_white_dim": int(fit_res["Z_white_comp"].shape[1]),
        "max_zwhite_dim": int(args.max_zwhite_dim),
        "max_train_len": int(max_tr_l),
        "max_eval_len": 384,
        "lora_r": int(spec["lora_r"]),
        "lora_alpha": int(spec["lora_alpha"]),
        "n_lora_tensors": len(saved_lora_keys),
        "n_head_tensors": len(head_sd),
        "ckpt_hash": ckpt_hash,
        "dataset_fingerprint": data_manifest["dataset_fingerprint"],
        "partition_fingerprint": data_manifest["partition_fingerprint"],
        "training_config_hash": training_config_hash,
    }
    manifest_json_path = os.path.join(adapter_dir, "reader_manifest.json")
    with open(manifest_json_path, "w", encoding="utf-8") as fm:
        json.dump(manifest, fm, indent=2)

    # Disk-reload `< 1e-4` parity check on `openpool_multiview_head.npz` (`allow_pickle=False`)!
    with np.load(head_npz_path, allow_pickle=False) as dz:
        disk_pack = {k: np.asarray(dz[k]) for k in dz.files}
    assert tuple(str(x) for x in disk_pack["view_names"].tolist()) == live_view_names
    assert tuple(int(x) for x in disk_pack["extra_eval_layers"].tolist()) == live_extra_eval_layers
    rep_comp = predict_openpool_multiview_from_pack(disk_pack, [v.astype(np.float32) for v in views_comp], S_comp, P28_comp)
    assert float(np.max(np.abs(rep_comp["logits_ens"] - fit_res["comp_logits_fused"]))) < 1e-4
    assert float(np.max(np.abs(rep_comp["P_pairs28_ens"] - P28_ens.astype(np.float32)))) < 1e-4
    assert float(np.max(np.abs(rep_comp["Z_white"] - fit_res["Z_white_comp"]))) < 1e-4

    # Score untouched `val` through disk-reloaded multiview pack
    val_rep = predict_openpool_multiview_from_pack(disk_pack, [v.astype(np.float32) for v in views_val], S_val, P28_val)
    S_val_ens = val_rep["logits_ens"]

    out_npz = os.path.join(args.out_dir, f"{run_stem}_2699.npz")
    logits_ens = fit_res["comp_logits_fused"]
    z_norm_idx = live_view_names.index("z_norm")
    np.savez_compressed(
        out_npz,
        logits_2699_ens=logits_ens.astype(np.float32),
        probs_2699_ens=softmax(logits_ens, axis=-1).astype(np.float32),
        logits_2699_neural=fit_res["comp_logits_neural"].astype(np.float32),
        logits_2699_plda=fit_res["comp_logits_plda"].astype(np.float32),
        logits_2699_crossview=fit_res["comp_logits_crossview"].astype(np.float32),
        logits_2699_chernoff_qda=fit_res["comp_logits_chernoff_qda"].astype(np.float32),
        P_pairs28_2699_ens=P28_ens.astype(np.float32),
        Z_white_2699=fit_res["Z_white_comp"].astype(np.float16),
        z_norm_2699=views_comp[z_norm_idx].astype(np.float16),
        pairs_28=np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        tok_len_2699=tok_len_comp.astype(np.int32),
    )

    # Exact-batching reference extraction before freeing live model, then strict fresh-model reload parity (`P0-R3/R4/R7` + `#456`)!
    long_rows = np.where(tok_len_comp > 408)[0][:6].tolist()
    short_rows = np.where(tok_len_comp <= 408)[0][:10].tolist()
    probe_idx = (long_rows + short_rows)[:16]
    probe_texts = [comp_texts_2699[i] for i in probe_idx]
    S_ref16, P28_ref16, v_ref16, _ = extract_causal_corpus_gpu(
        model, tok, probe_texts, device, amp_dtype, use_cuda, batch_size=eval_bs, max_len=384
    )
    rep_ref16 = predict_openpool_multiview_from_pack(
        disk_pack, [v.astype(np.float32) for v in v_ref16], S_ref16, P28_ref16
    )

    # `P0-R4` (`#424` Precision 1b): Clear `st.model` & `del st` BEFORE freeing `model, base_mod`!
    clear_train_state_model_refs_(st)
    del st, model, base_mod
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    with open(manifest_json_path, "r", encoding="utf-8") as fm_rel:
        rel_manifest = json.load(fm_rel)
    rel_tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True, trust_remote_code=False)
    if rel_tok.pad_token is None:
        rel_tok.pad_token = rel_tok.eos_token
    rel_base = AutoModel.from_pretrained(
        used_repo,
        quantization_config=bnb_cfg,
        torch_dtype=amp_dtype,
        device_map={"": 0},
        local_files_only=local_only,
        trust_remote_code=False,
    )
    rel_peft = PeftModel.from_pretrained(rel_base, adapter_dir, is_trainable=False)
    rel_mod = CausalSelectiveHookReader(
        rel_peft,
        d_hidden=d_hid,
        pool_mode=str(rel_manifest["pool_mode"]),
        n_classes=18,
        include_extra_eval_layers=bool(len(rel_manifest.get("extra_eval_layers", [])) > 0),
    )
    assert tuple(rel_mod.view_names) == live_view_names
    loaded_head_sd = torch.load(head_pt_path, map_location="cpu", weights_only=True)
    key_ver_stats = verify_and_load_head_and_adapter_keys(rel_mod, loaded_head_sd, expected_lora_keys=saved_lora_keys)
    rel_mod.move_head_to(device)
    align_causal_reader_inference_dtypes_(rel_mod, amp_dtype, float32_dtype=torch.float32)

    S_pr, P28_pr, v_pr, _ = extract_causal_corpus_gpu(rel_mod, rel_tok, probe_texts, device, amp_dtype, use_cuda, batch_size=eval_bs, max_len=384)
    rep_pr = predict_openpool_multiview_from_pack(disk_pack, [v.astype(np.float32) for v in v_pr], S_pr, P28_pr)
    full_parity = verify_all_reader_b_plus_reload_parities(
        S_pr=S_pr,
        views_pr=v_pr,
        rep_pr=rep_pr,
        S_ref=S_ref16,
        views_ref=v_ref16,
        rep_ref=rep_ref16,
        view_names=live_view_names,
        max_diff_tol=1.0e-4,
        min_cos_tol=0.999,
    )
    reload_max_diff = full_parity["max_abs_diff"]
    reload_min_cos = full_parity["min_row_cosine"]
    reload_mean_cos = full_parity["mean_row_cosine"]

    del rel_mod, rel_peft, rel_base, rel_tok
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # Validation quartile BA (all 3 definitions per Section 3.4) + monitor/locked split + per-class recall + top-10 confusions
    val_y = pool_pack["val_y"]
    val_p = pool_pack["val_p"]
    val_texts = pool_pack["val_texts"]
    val_wlens = np.array([len(t.split()) for t in val_texts], dtype=np.int32)
    val_pred = S_val_ens.argmax(axis=1)

    def _quartiles_from_bins(bins_arr: np.ndarray) -> Dict[str, float]:
        return {
            f"Q{qi+1}": round(float(balanced_accuracy_score(val_y[bins_arr == qi], val_pred[bins_arr == qi])) * 100.0, 2)
            for qi in range(4) if np.any(bins_arr == qi)
        }

    val_q_ba_tok = _quartiles_from_bins(np.digitize(lens_val, np.quantile(lens_val, [0.25, 0.50, 0.75])))
    val_q_ba_hist_word = _quartiles_from_bins(np.digitize(val_wlens, [64, 120, 190]))
    val_q_ba_tr55_word = _quartiles_from_bins(np.digitize(val_wlens, tr_word_cuts))

    uniq_vp = sorted(set(str(p) for p in val_p.tolist()))
    mon_p_set = set(uniq_vp[::2])
    mon_mask = np.array([str(p) in mon_p_set for p in val_p.tolist()], dtype=bool)
    lck_mask = ~mon_mask

    val_cls_rec = {
        SORTED_18_MODELS[c]: round(float(np.mean(val_pred[val_y == c] == c)) * 100.0, 2)
        for c in range(18) if np.any(val_y == c)
    }
    fgk_recs = [val_cls_rec[SORTED_18_MODELS[c]] for c in (0, 9, 10, 16) if SORTED_18_MODELS[c] in val_cls_rec]
    gem_recs = [val_cls_rec[SORTED_18_MODELS[c]] for c in (7, 8) if SORTED_18_MODELS[c] in val_cls_rec]

    conf_mat = np.zeros((18, 18), dtype=np.int64)
    np.add.at(conf_mat, (val_y, val_pred), 1)
    np.fill_diagonal(conf_mat, 0)
    top_c = sorted([(int(conf_mat[a, b]), a, b) for a in range(18) for b in range(18) if conf_mat[a, b] > 0], reverse=True)[:10]
    val_top10_conf = {f"{SORTED_18_MODELS[a]} -> {SORTED_18_MODELS[b]}": cnt for cnt, a, b in top_c}

    summary = {
        "schema_version": "stage_m_v1",
        "manifest_revision": 2,
        "run_id": run_id,
        "backbone": args.backbone,
        "repo": used_repo,
        "base_revision": base_revision,
        "tokenizer_revision": tokenizer_revision,
        "pool_mode": args.pool_mode,
        "loss_mode": args.loss_mode,
        "neural_p28_weight": float(w_p28_neu),
        "n_views": len(live_view_names),
        "view_names": list(live_view_names),
        "extra_eval_layers": list(live_extra_eval_layers),
        "z_white_dim": int(fit_res["Z_white_comp"].shape[1]),
        "pilot_rows": int(args.pilot_rows),
        "offline_only": bool(args.offline_only),
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "peak_vram_allocated_gb": peak_alloc_gb,
        "peak_vram_reserved_gb": peak_res_gb,
        "reload_key_verification": key_ver_stats,
        "reload_raw_text_max_diff": round(reload_max_diff, 8),
        "reload_raw_text_min_cos_sim": round(reload_min_cos, 8),
        "reload_raw_text_cos_sim": round(reload_mean_cos, 8),
        "reload_views_max_diff": round(full_parity["views_max_abs_diff"], 8),
        "reload_views_min_cos_sim": round(full_parity["views_min_row_cosine"], 8),
        "reload_z_white_max_diff": round(full_parity["z_white_max_abs_diff"], 8),
        "reload_z_white_min_cos_sim": round(full_parity["z_white_min_row_cosine"], 8),
        "reload_p28_max_diff": round(full_parity["p28_max_abs_diff"], 8),
        "reload_p28_min_cos_sim": round(full_parity["p28_min_row_cosine"], 8),
        "dataset_fingerprint": data_manifest["dataset_fingerprint"],
        "partition_fingerprint": data_manifest["partition_fingerprint"],
        "training_config_hash": training_config_hash,
        "te20_labels_accessed": False,
        "zero_train_csv_in_gradient_descent": True,
        "partition_counts": {"train": pool_pack["n_train_rows"], "head_fit": pool_pack["n_head_fit_rows"], "val": pool_pack["n_val_rows"]},
        "n_open_pool_visited_pass1": n_open_pool_visited_pass1,
        "prompt_counts": data_manifest["prompt_counts"],
        "train_telemetry": train_stats,
        "val_raw_neural_ba_pct": round(float(balanced_accuracy_score(val_y, S_val.argmax(axis=1))) * 100.0, 2),
        "val_multiview_ens_ba_pct": round(float(balanced_accuracy_score(val_y, val_pred)) * 100.0, 2),
        "val_monitor_ba_pct": round(float(balanced_accuracy_score(val_y[mon_mask], val_pred[mon_mask])) * 100.0, 2) if np.any(mon_mask) else 0.0,
        "val_locked_ba_pct": round(float(balanced_accuracy_score(val_y[lck_mask], val_pred[lck_mask])) * 100.0, 2) if np.any(lck_mask) else 0.0,
        "val_fable_glm_kimi_macro_recall_pct": round(float(np.mean(fgk_recs)), 2) if fgk_recs else 0.0,
        "val_gemini_37_38_macro_recall_pct": round(float(np.mean(gem_recs)), 2) if gem_recs else 0.0,
        "val_quartile_ba_pct": val_q_ba_tok,
        "val_historical_word_quartile_ba_pct": val_q_ba_hist_word,
        "val_tr55_word_quartile_ba_pct": val_q_ba_tr55_word,
        "val_per_class_recall_pct": val_cls_rec,
        "val_top10_confusions": val_top10_conf,
        "head_fit_tok_len_percentiles": {f"p{p}": int(np.percentile(lens_hf, p)) for p in (25, 50, 75, 90, 95)},
        "head_fit_oof_fused_acc_pct": fit_res["head_fit_oof_fused_acc_pct"],
        "head_fit_oof_neural_acc_pct": fit_res["head_fit_oof_neural_acc_pct"],
        "head_fit_oof_standalone_plda_acc_pct": fit_res["head_fit_oof_plda_acc_pct"],
        "head_fit_oof_equal_plda_acc_pct": fit_res["head_fit_oof_plda_equal_acc_pct"],
        "head_fit_oof_crossview_acc_pct": fit_res["head_fit_oof_crossview_acc_pct"],
        "head_fit_oof_qda_acc_pct": fit_res["head_fit_oof_qda_acc_pct"],
        "stream_weights": fit_res["stream_weights"],
        "comp_2699_extract_sec": round(comp_ex_sec, 2),
        "readonly_dev_diagnostics": {
            "tr55_openpool_only_ba_pct": round(float(balanced_accuracy_score(y_tr, logits_ens[tr_idx].argmax(axis=1))) * 100.0, 2),
            "va25_openpool_only_ba_pct": round(float(balanced_accuracy_score(y_va, logits_ens[va_idx].argmax(axis=1))) * 100.0, 2),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, f"{run_stem}_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(
        f"[Stage M] Saved {out_npz} & {out_json} "
        f"(reload_max_diff={reload_max_diff:.6f}, min_cos={reload_min_cos:.6f})!",
        flush=True,
    )
    assert full_parity["passed"], (
        f"Strict fresh-model reload parity failed (`P0-R3` / `#456` 12-view `Reader B+`): "
        f"max_abs_diff={reload_max_diff} (req < 1e-4), min_row_cosine={reload_min_cos} (req > 0.999)"
    )


if __name__ == "__main__":
    main()
