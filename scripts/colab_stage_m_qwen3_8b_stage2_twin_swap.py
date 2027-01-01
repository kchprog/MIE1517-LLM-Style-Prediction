#!/usr/bin/env python3
"""
Stage M Qwen3-8B Reader B+ Stage-2 same-prompt swap continuation.

Example
-------
python scripts/colab_stage_m_qwen3_8b_stage2_twin_swap.py \
    --stage1-adapter /content/vox_full_results/stage_m_qwen3_8b_qlora_adapter \
    --cache-dir /content/vox_full_cache \
    --data-manifest /content/vox_full_cache/data_manifest.json \
    --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/q8b_stage2 \
    --out-dir /content/vox_full_results \
    --stage2-steps 761 --pilot-steps 0 --offline-only

Design
------
* Only the immutable, previously purified Open Pool parquet is accepted.
* Stage-1 supplies the reader architecture, crop policy, partitioning,
  analytical head, inference implementation and strict parity checks.
* Mining uses frozen Stage-1 predictions on the SGD partition exclusively.
* Each optimizer step contains 48 natural rows and eight intact pairs.
* CE is normalized over 64 rows. Both pair losses are normalized over eight
  pairs, independently of microbatch size.
* P28 combines the signed pair margin with the mean of the two correctly
  oriented unary binary cross-entropies.
* A positive neural blend weight is calibrated using prompt-disjoint
  head-fit predictions from the paired Fisher regressors.
* The pilot is a separate, bounded run with the full-run learning-rate
  schedule. Its checkpoint and output names are distinct.
* A fresh spawned Python process must pass strict raw-text reload parity
  before the deployment directory is published.

The input adapter must use the Stage-M revision-2 schema, the Reader B+
architecture and the full CE Stage-1 recipe. All model resources must
already be locally available.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import os
import random
import re
import tempfile
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import softmax

if __package__:
    from . import colab_stage_m_qwen3_8b_qlora_270k as stage1
else:
    import colab_stage_m_qwen3_8b_qlora_270k as stage1


HAS_TORCH = stage1.HAS_TORCH
torch = stage1.torch

SORTED_18_MODELS = stage1.SORTED_18_MODELS
INTRA_28_PAIRS = stage1.INTRA_28_PAIRS
CLADE1_SET = stage1.CLADE1_SET

EXPECTED_PARTITION_FINGERPRINT = "5a96f3ef77b1ee78"
N_CLASSES = len(SORTED_18_MODELS)
N_PAIRS = len(INTRA_28_PAIRS)

NATURAL_ROWS = 48
PAIRS_PER_STEP = 8
EFFECTIVE_BATCH_SIZE = 64
UNIFORM_PAIRS = 4
WEIGHTED_PAIRS = 4

LABEL_SMOOTHING = 0.015
PAIR_MARGIN = 0.5
CE_WEIGHT = 0.80
SWAP_WEIGHT = 0.10
P28_WEIGHT = 0.10

LR_LORA = 1.5e-5
LR_HEAD = 5.0e-5
WEIGHT_DECAY = 0.02
MAX_TRAIN_LEN = 320
MAX_EVAL_LEN = 384
MAX_ZWHITE_DIM = 384
DEFAULT_STEPS = 761
DEFAULT_SEED = 202607

MAIN_LAYERS = (24, 30, 36)
EXTRA_LAYERS = (6, 15)
VIEW_NAMES = stage1.build_reader_view_names(
    "reader_b", MAIN_LAYERS, EXTRA_LAYERS
)

PAIR_INDEX = np.full((N_CLASSES, N_CLASSES), -1, dtype=np.int64)
for _slot, (_ca, _cb) in enumerate(INTRA_28_PAIRS):
    PAIR_INDEX[_ca, _cb] = _slot
    PAIR_INDEX[_cb, _ca] = _slot

if N_CLASSES != 18 or N_PAIRS != 28 or len(VIEW_NAMES) != 12:
    raise RuntimeError("Unexpected Stage-1 class, pair or Reader B+ contract.")


# ---------------------------------------------------------------------------
# Immutable input verification
# ---------------------------------------------------------------------------

def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            obj = json.load(stream)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read JSON file {path}: {exc}") from exc
    require(isinstance(obj, dict), f"Expected a JSON object in {path}")
    return obj


def check_partition_fingerprint(
    record: Dict[str, Any],
    expected: str = EXPECTED_PARTITION_FINGERPRINT,
    source: str = "manifest",
) -> None:
    require(
        isinstance(expected, str)
        and re.fullmatch(r"[0-9a-f]{16}", expected) is not None,
        f"Invalid expected partition fingerprint {expected!r}",
    )
    actual = record.get("partition_fingerprint")
    require(
        actual == expected,
        f"{source} partition_fingerprint mismatch: "
        f"expected {expected!r}, got {actual!r}",
    )


def require_sha256(value: Any, field: str) -> None:
    require(
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        f"Missing or invalid SHA-256 for {field}",
    )


def validate_reader_manifest(
    manifest: Dict[str, Any],
    expected: str,
    *,
    continuation_source: bool,
) -> None:
    check_partition_fingerprint(manifest, expected, "reader_manifest.json")

    expected_fields = {
        "schema_version": "stage_m_v1",
        "manifest_revision": 2,
        "backbone": "qwen3_8b",
        "repo": stage1.BACKBONE_CATALOG["qwen3_8b"]["pinned_repo"],
        "pool_mode": "reader_b",
        "layers": list(MAIN_LAYERS),
        "extra_eval_layers": list(EXTRA_LAYERS),
        "view_names": list(VIEW_NAMES),
        "n_views": 12,
        "lora_r": 16,
        "lora_alpha": 24,
        "max_eval_len": MAX_EVAL_LEN,
    }
    for field, wanted in expected_fields.items():
        require(
            manifest.get(field) == wanted,
            f"Reader manifest mismatch for {field}: "
            f"expected {wanted!r}, got {manifest.get(field)!r}",
        )

    require_sha256(manifest.get("dataset_fingerprint"), "dataset_fingerprint")
    require_sha256(
        manifest.get("training_config_hash"), "training_config_hash"
    )

    for field in ("run_id", "base_revision", "tokenizer_revision"):
        require(
            isinstance(manifest.get(field), str) and bool(manifest[field]),
            f"Missing reader manifest field {field}",
        )

    require(
        re.fullmatch(r"[0-9a-f]{16}", str(manifest.get("ckpt_hash", "")))
        is not None,
        "Missing or invalid role-head checksum.",
    )
    require(
        int(manifest.get("n_lora_tensors", 0)) > 0
        and int(manifest.get("n_head_tensors", 0)) > 0,
        "Missing adapter or head tensor counts.",
    )

    if continuation_source:
        require(
            manifest.get("loss_mode") == "ce"
            and manifest.get("neural_p28_weight") == 0.0,
            "Stage-2 requires a CE-only Stage-1 adapter.",
        )
        require(
            not manifest.get("pilot_rows", 0)
            and "pilot" not in manifest["run_id"].lower(),
            "A pilot adapter cannot be used as the full Stage-1 source.",
        )
    else:
        require(
            manifest.get("loss_mode") == "twin_swap"
            and 0.0 < float(manifest.get("neural_p28_weight", 0.0)) < 1.0,
            "Invalid Stage-2 neural P28 blend.",
        )


def validate_data_manifest(
    pinned: Dict[str, Any],
    recomputed: Dict[str, Any],
    reader: Dict[str, Any],
    expected: str,
) -> None:
    check_partition_fingerprint(pinned, expected, "data_manifest.json")
    check_partition_fingerprint(recomputed, expected, "recomputed partition")
    check_partition_fingerprint(reader, expected, "reader_manifest.json")

    require(
        pinned.get("schema_version") == "stage_m_data_manifest_v1"
        and pinned.get("manifest_revision") == 2,
        "Expected a Stage-M revision-2 data manifest.",
    )

    fields = (
        "schema_version",
        "manifest_revision",
        "partition_seed",
        "purified_parquet_sha256",
        "clean_row_count",
        "singleton_prompts",
        "multi_model_prompts",
        "per_class_counts",
        "partition_row_counts",
        "prompt_counts",
        "class_counts",
        "unordered_pair_cooccurrence_153",
        "split_membership_hashes",
        "dataset_fingerprint",
        "partition_fingerprint",
    )
    for field in fields:
        require(
            field in pinned
            and pinned[field] is not None
            and field in recomputed
            and pinned[field] == recomputed[field],
            f"Immutable data manifest mismatch on {field}",
        )

    require_sha256(pinned["purified_parquet_sha256"], "purified parquet")
    require_sha256(pinned["dataset_fingerprint"], "dataset fingerprint")
    if pinned.get("raw_parquet_sha256") is not None:
        require_sha256(pinned["raw_parquet_sha256"], "raw parquet")

    require(
        pinned["dataset_fingerprint"] == reader.get("dataset_fingerprint"),
        "Stage-1 adapter and Open Pool dataset fingerprints differ.",
    )
    require(
        len(pinned["unordered_pair_cooccurrence_153"]) == 153,
        "Incomplete pair co-occurrence manifest.",
    )
    require(
        set(pinned["class_counts"]) == set(SORTED_18_MODELS),
        "Unexpected class mapping in data manifest.",
    )


def resolve_purified_parquet(
    cache_dir: Path,
    explicit_path: Optional[Path],
    expected_sha: str,
) -> Path:
    require_sha256(expected_sha, "purified parquet")

    candidates = (
        [explicit_path]
        if explicit_path is not None
        else [
            cache_dir / "pool_stage_m_purified_270k.parquet",
            cache_dir / "pool_stage_l_purified_270k.parquet",
        ]
    )
    for candidate in candidates:
        if candidate is None or not candidate.is_file():
            continue
        require(
            candidate.suffix.lower() == ".parquet",
            "Only a local purified parquet file is accepted.",
        )
        actual_sha = stage1.compute_file_sha256(str(candidate))
        if actual_sha == expected_sha:
            return candidate.resolve()

    raise RuntimeError(
        "No local purified Open Pool parquet matches the pinned SHA-256."
    )


def verify_prompt_disjointness(pool: Dict[str, Any]) -> None:
    seen = set()
    for split in ("train", "head_fit", "val"):
        labels = np.asarray(pool[f"{split}_y"])
        prompts = np.asarray(pool[f"{split}_p"], dtype=object)
        texts = pool[f"{split}_texts"]
        require(
            len(labels) == len(prompts) == len(texts) > 0,
            f"Invalid {split} partition lengths.",
        )
        require(
            bool(np.all((labels >= 0) & (labels < N_CLASSES))),
            f"Invalid class index in {split}.",
        )
        current = set(map(str, prompts))
        require(
            not seen.intersection(current),
            f"Prompt overlap detected in {split}.",
        )
        seen.update(current)


def load_verified_open_pool(
    cache_dir: Path,
    manifest_path: Path,
    parquet_path: Optional[Path],
    reader: Dict[str, Any],
    expected: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import pandas as pd

    pinned = read_json(manifest_path)
    check_partition_fingerprint(pinned, expected, "data_manifest.json")
    require(
        pinned.get("schema_version") == "stage_m_data_manifest_v1"
        and pinned.get("manifest_revision") == 2,
        "Unsupported data manifest schema.",
    )
    require(
        type(pinned.get("partition_seed")) is int,
        "Missing partition seed.",
    )

    parquet = resolve_purified_parquet(
        cache_dir,
        parquet_path,
        pinned.get("purified_parquet_sha256"),
    )

    # Stage-1's bootstrap helper requires competition data and can regenerate
    # a missing parquet. Stage-2 accepts only its already-purified output.
    frame = pd.read_parquet(parquet)
    columns = {"text", "model", "prompt_canon"}
    forbidden = {"flag_near_train_prompt", "flag_train_prompt_regen"}
    require(
        columns.issubset(frame.columns)
        and not forbidden.intersection(frame.columns),
        "The local parquet does not have the purified Open Pool schema.",
    )
    require(
        not bool(frame[list(columns)].isna().any().any()),
        "Null text, model or prompt in the purified Open Pool.",
    )

    class_index = {
        model_name: index
        for index, model_name in enumerate(SORTED_18_MODELS)
    }
    labels = frame["model"].astype(str).map(class_index)
    require(
        not bool(labels.isna().any()),
        "Unknown model in the purified Open Pool.",
    )

    pool = stage1.partition_open_pool_3way(
        frame["text"].astype(str).tolist(),
        labels.to_numpy(dtype=np.int64),
        frame["prompt_canon"].astype(str).tolist(),
        comp_texts_all_2699=(),
        head_fit_frac=0.07,
        val_frac=0.03,
        seed=pinned["partition_seed"],
    )
    del frame, labels
    gc.collect()

    verify_prompt_disjointness(pool)

    # An empty manifest path disables the Stage-1 helper's write/upgrade path.
    recomputed = stage1.build_or_verify_data_manifest(
        manifest_path="",
        pool_pack=pool,
        purified_parquet_path=str(parquet),
        raw_parquet_path=None,
        partition_seed=pinned["partition_seed"],
    )
    validate_data_manifest(pinned, recomputed, reader, expected)

    return pool, pinned


# ---------------------------------------------------------------------------
# Training-only sampling and intact microbatches
# ---------------------------------------------------------------------------

def index_same_prompt_pairs(
    labels: np.ndarray,
    prompts: Sequence[Any],
) -> Tuple[np.ndarray, ...]:
    labels = np.asarray(labels, dtype=np.int64)
    require(
        labels.ndim == 1 and len(labels) == len(prompts),
        "Invalid labels or prompts for pair indexing.",
    )

    grouped: Dict[str, Dict[int, int]] = {}
    for row, (label, prompt) in enumerate(zip(labels, prompts)):
        class_id = int(label)
        require(0 <= class_id < N_CLASSES, "Invalid pair-index label.")
        group = grouped.setdefault(str(prompt), {})
        require(
            class_id not in group,
            "Duplicate model within a canonical prompt.",
        )
        group[class_id] = row

    buckets: List[List[Tuple[int, int]]] = [
        [] for _ in range(N_PAIRS)
    ]
    for group_map in grouped.values():
        for kp, (left, right) in enumerate(INTRA_28_PAIRS):
            if left in group_map and right in group_map:
                buckets[kp].append((group_map[left], group_map[right]))

    return tuple(
        np.asarray(bucket, dtype=np.int64).reshape(-1, 2)
        for bucket in buckets
    )


@dataclass(frozen=True)
class TrainingRows:
    texts: Sequence[str]
    labels: np.ndarray
    prompts: np.ndarray
    buckets: Tuple[np.ndarray, ...]

    @classmethod
    def from_pool(cls, pool: Dict[str, Any]) -> "TrainingRows":
        texts = pool["train_texts"]
        labels = np.asarray(pool["train_y"], dtype=np.int64)
        prompts = np.asarray(pool["train_p"], dtype=object)
        require(
            len(texts) == len(labels) == len(prompts) >= EFFECTIVE_BATCH_SIZE,
            "Insufficient SGD rows.",
        )
        buckets = index_same_prompt_pairs(labels, prompts)
        missing = [
            INTRA_28_PAIRS[index]
            for index, bucket in enumerate(buckets)
            if len(bucket) == 0
        ]
        require(
            not missing,
            f"Cannot sample all 28 intra-clade pairs. Missing {missing}",
        )
        return cls(texts, labels, prompts, buckets)


def soft_confusion_matrix(
    labels: np.ndarray,
    logits: np.ndarray,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    require(
        labels.ndim == 1
        and len(labels) > 0
        and logits.shape == (len(labels), N_CLASSES)
        and bool(np.isfinite(logits).all())
        and bool(np.all((labels >= 0) & (labels < N_CLASSES))),
        "Invalid mining logits or labels.",
    )

    probabilities = softmax(logits, axis=1)
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.float64)
    np.add.at(matrix, labels, probabilities)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def capped_confusion_probabilities(confusion: np.ndarray) -> np.ndarray:
    """
    Allocate probability proportional to (C_ab + C_ba)^1.25.

    Iterative redistribution preserves the 4/28 cap after normalization.
    If fewer than seven slots have positive mass, remaining mass is
    distributed uniformly over the unsaturated zero-mass slots.
    """
    matrix = np.asarray(confusion, dtype=np.float64)
    require(
        matrix.shape == (N_CLASSES, N_CLASSES)
        and bool(np.isfinite(matrix).all())
        and bool(np.all(matrix >= 0.0)),
        "Confusion must be a finite nonnegative 18-by-18 matrix.",
    )

    symmetric = np.asarray(
        [matrix[a, b] + matrix[b, a] for a, b in INTRA_28_PAIRS],
        dtype=np.float64,
    )
    require(bool(np.isfinite(symmetric).all()), "Confusion sum overflow.")
    maximum = float(symmetric.max())
    if maximum == 0.0:
        return np.full(N_PAIRS, 1.0 / N_PAIRS, dtype=np.float64)

    weights = np.power(symmetric / maximum, 1.25)
    result = np.zeros(N_PAIRS, dtype=np.float64)
    active = np.ones(N_PAIRS, dtype=bool)
    cap = 4.0 / N_PAIRS

    while bool(active.any()):
        remaining = max(0.0, 1.0 - float(result.sum()))
        indices = np.flatnonzero(active)
        local = weights[indices]
        mass = float(local.sum())

        if mass == 0.0:
            proposal = np.full(len(indices), remaining / len(indices))
        else:
            proposal = remaining * local / mass

        saturated = proposal > cap
        if not bool(saturated.any()):
            result[indices] = proposal
            break

        fixed = indices[saturated]
        result[fixed] = cap
        active[fixed] = False

    require(
        abs(float(result.sum()) - 1.0) < 1e-12
        and float(result.max()) <= cap + 1e-14
        and float(result.min()) >= 0.0,
        "Invalid capped pair distribution.",
    )
    return result


def draw_pair_slots(
    rng: np.random.Generator,
    probabilities: np.ndarray,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    require(
        probabilities.shape == (N_PAIRS,)
        and bool(np.isfinite(probabilities).all())
        and bool(np.all(probabilities >= 0.0))
        and float(probabilities.max()) <= 4.0 / N_PAIRS + 1e-12
        and abs(float(probabilities.sum()) - 1.0) < 1e-10,
        "Invalid weighted pair probabilities.",
    )
    uniform = rng.integers(0, N_PAIRS, size=UNIFORM_PAIRS)
    weighted = rng.choice(
        N_PAIRS,
        size=WEIGHTED_PAIRS,
        replace=True,
        p=probabilities,
    )
    return np.concatenate((uniform, weighted)).astype(np.int64)


def build_stage2_batch(
    train: TrainingRows,
    rng: np.random.Generator,
    probabilities: np.ndarray,
) -> np.ndarray:
    """
    Return 48 natural indices followed by eight adjacent same-prompt pairs.

    Natural sampling is without replacement. Pair types are sampled with
    replacement. Repeated pair draws preferentially use unused exemplars.
    """
    natural = rng.choice(len(train.labels), NATURAL_ROWS, replace=False)
    result = np.empty(EFFECTIVE_BATCH_SIZE, dtype=np.int64)
    result[:NATURAL_ROWS] = natural
    occupied = set(map(int, natural))

    slots = draw_pair_slots(rng, probabilities)
    for pair_number, slot_id in enumerate(slots):
        bucket = train.buckets[int(slot_id)]
        choice = int(rng.integers(len(bucket)))

        # Preserve the requested pair-type distribution even for sparse
        # buckets. Reuse is allowed when no unused exemplar remains.
        for offset in range(len(bucket)):
            candidate = bucket[(choice + offset) % len(bucket)]
            if (
                int(candidate[0]) not in occupied
                and int(candidate[1]) not in occupied
            ):
                choice = (choice + offset) % len(bucket)
                break

        left, right = map(int, bucket[choice])
        if int(rng.integers(2)):
            left, right = right, left

        require(
            train.prompts[left] == train.prompts[right]
            and PAIR_INDEX[train.labels[left], train.labels[right]] == slot_id,
            "Malformed same-prompt training pair.",
        )
        position = NATURAL_ROWS + 2 * pair_number
        result[position:position + 2] = (left, right)
        occupied.update((left, right))

    return result


def require_pair_micro_bs(micro_bs: int) -> None:
    require(
        isinstance(micro_bs, (int, np.integer))
        and micro_bs >= 2
        and micro_bs % 2 == 0,
        f"Intact pairs require an even micro_bs >= 2, got {micro_bs}.",
    )


def halve_pair_micro_bs(micro_bs: int) -> int:
    require_pair_micro_bs(micro_bs)
    reduced = 2 * (int(micro_bs) // 4)
    require_pair_micro_bs(reduced)
    return reduced


def build_microbatches(
    lengths: Sequence[int],
    micro_bs: int,
) -> List[Tuple[np.ndarray, bool]]:
    """
    Return positions in the logical 64-row batch.

    Natural examples are sorted individually. Explicit pairs are sorted
    as indivisible units by their maximum token length.
    """
    require_pair_micro_bs(micro_bs)
    sizes = np.asarray(lengths, dtype=np.int64)
    require(
        sizes.shape == (EFFECTIVE_BATCH_SIZE,)
        and bool(np.all(sizes > 0)),
        "Expected 64 positive token lengths.",
    )

    chunks: List[Tuple[np.ndarray, bool]] = []
    natural_order = np.argsort(sizes[:NATURAL_ROWS], kind="mergesort")
    for start in range(0, NATURAL_ROWS, micro_bs):
        chunks.append((natural_order[start:start + micro_bs], False))

    pairs = np.arange(NATURAL_ROWS, EFFECTIVE_BATCH_SIZE).reshape(-1, 2)
    pair_order = np.argsort(sizes[pairs].max(axis=1), kind="mergesort")
    ordered_pairs = pairs[pair_order]
    pairs_per_micro = micro_bs // 2

    for pair_start in range(0, PAIRS_PER_STEP, pairs_per_micro):
        positions = ordered_pairs[
            pair_start:pair_start + pairs_per_micro
        ].reshape(-1)
        require(
            len(positions) >= 2
            and len(positions) % 2 == 0
            and bool(np.all(positions[1::2] == positions[::2] + 1)),
            "Pair alignment failure.",
        )
        chunks.append((positions, True))

    return chunks


# ---------------------------------------------------------------------------
# Shared NumPy and PyTorch loss algebra
# ---------------------------------------------------------------------------

def pair_slots_and_signs(
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64)
    require(
        labels.ndim == 1
        and len(labels) >= 2
        and len(labels) % 2 == 0
        and bool(np.all((labels >= 0) & (labels < N_CLASSES))),
        "Invalid intact-pair label vector.",
    )
    left = labels[::2]
    right = labels[1::2]
    slots = PAIR_INDEX[left, right]
    require(
        bool(np.all(slots >= 0)),
        "Pair loss received a non-intra-clade or identical-label pair.",
    )
    signs = np.where(left < right, 1.0, -1.0)
    return slots, signs


def signed_pair_terms(
    score_left_true: Any,
    score_left_other: Any,
    score_right_true: Any,
    score_right_other: Any,
    pair_left: Any,
    pair_right: Any,
    signs: Any,
    softplus_fn: Callable[[Any], Any],
) -> Tuple[Any, Any]:
    difference = 0.5 * (
        (score_left_true - score_left_other)
        + (score_right_true - score_right_other)
    )
    swap = softplus_fn(PAIR_MARGIN - difference)

    signed_left = signs * pair_left
    signed_right = signs * pair_right
    margin = softplus_fn(PAIR_MARGIN - (signed_left - signed_right))
    unary_bce = 0.5 * (
        softplus_fn(-signed_left) + softplus_fn(signed_right)
    )

    return swap, margin + unary_bce


def numpy_softplus(values: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, values)


def numpy_loss_sums(
    unary: np.ndarray,
    pair_logits: np.ndarray,
    labels: np.ndarray,
    paired: bool,
) -> Tuple[float, float, float]:
    """Unnormalized loss sums for one forward graph."""
    unary = np.asarray(unary, dtype=np.float64)
    pair_logits = np.asarray(pair_logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    require(
        labels.ndim == 1
        and len(labels) > 0
        and unary.shape == (len(labels), N_CLASSES)
        and pair_logits.shape == (len(labels), N_PAIRS)
        and bool(np.all((labels >= 0) & (labels < N_CLASSES))),
        "Invalid NumPy loss inputs.",
    )

    rows = np.arange(len(labels))
    log_partition = np.logaddexp.reduce(unary, axis=1)
    ce = log_partition - (
        (1.0 - LABEL_SMOOTHING) * unary[rows, labels]
        + LABEL_SMOOTHING * unary.mean(axis=1)
    )

    if not paired:
        return float(ce.sum()), 0.0, 0.0

    slots, signs = pair_slots_and_signs(labels)
    left_rows = rows[::2]
    right_rows = rows[1::2]
    left_labels = labels[::2]
    right_labels = labels[1::2]

    swap, pair = signed_pair_terms(
        unary[left_rows, left_labels],
        unary[left_rows, right_labels],
        unary[right_rows, right_labels],
        unary[right_rows, left_labels],
        pair_logits[left_rows, slots],
        pair_logits[right_rows, slots],
        signs,
        numpy_softplus,
    )
    return float(ce.sum()), float(swap.sum()), float(pair.sum())


def weighted_loss(
    ce_sum: Any,
    swap_sum: Any,
    p28_sum: Any,
    row_count: int = EFFECTIVE_BATCH_SIZE,
    pair_count: int = PAIRS_PER_STEP,
) -> Any:
    require(row_count > 0 and pair_count > 0, "Invalid loss denominators.")
    return (
        CE_WEIGHT * ce_sum / row_count
        + SWAP_WEIGHT * swap_sum / pair_count
        + P28_WEIGHT * p28_sum / pair_count
    )


def torch_microbatch_loss(
    unary: Any,
    pair_logits: Any,
    labels_np: np.ndarray,
    paired: bool,
) -> Any:
    require(HAS_TORCH, "PyTorch is required for GPU training.")
    functional = torch.nn.functional
    scores = unary.float()
    labels = torch.as_tensor(
        labels_np, device=scores.device, dtype=torch.long
    )
    ce_sum = functional.cross_entropy(
        scores,
        labels,
        reduction="sum",
        label_smoothing=LABEL_SMOOTHING,
    )

    if not paired:
        return weighted_loss(ce_sum, 0.0, 0.0)

    slots_np, signs_np = pair_slots_and_signs(labels_np)
    slots = torch.as_tensor(
        slots_np, device=scores.device, dtype=torch.long
    )
    signs = torch.as_tensor(
        signs_np, device=scores.device, dtype=torch.float32
    )

    left_rows = torch.arange(
        0, labels.numel(), 2, device=scores.device
    )
    right_rows = left_rows + 1
    left_labels = labels[::2]
    right_labels = labels[1::2]
    pair_scores = pair_logits.float()

    swap, pair = signed_pair_terms(
        scores[left_rows, left_labels],
        scores[left_rows, right_labels],
        scores[right_rows, right_labels],
        scores[right_rows, left_labels],
        pair_scores[left_rows, slots],
        pair_scores[right_rows, slots],
        signs,
        functional.softplus,
    )
    return weighted_loss(ce_sum, swap.sum(), pair.sum())


# ---------------------------------------------------------------------------
# Two-generation verified atomic checkpoints
# ---------------------------------------------------------------------------

def sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    import errno

    try:
        descriptor = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EROFS):
            raise


def atomic_json(path: Path, obj: Dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def torch_dump(payload: Dict[str, Any], stream: Any) -> None:
    require(HAS_TORCH, "PyTorch unavailable.")
    torch.save(payload, stream)


def torch_read(stream: Any) -> Dict[str, Any]:
    require(HAS_TORCH, "PyTorch unavailable.")
    return torch.load(stream, map_location="cpu", weights_only=True)


class AtomicCheckpoints:
    """
    The latest.json replacement is the commit point.

    Only the inactive generation is overwritten. A failed write never
    invalidates the previous committed generation. Identity mismatches
    are fatal. A damaged generation can fall back to the preceding one.
    """

    REQUIRED = {
        "step",
        "micro_bs",
        "rng_state",
        "model",
        "opt",
        "sched",
        "scaler",
        "pair_probabilities",
    }

    def __init__(
        self,
        directory: Path,
        identity: Dict[str, Any],
        dump_fn: Callable[[Dict[str, Any], Any], None] = torch_dump,
        read_fn: Callable[[Any], Dict[str, Any]] = torch_read,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = dict(identity)
        check_partition_fingerprint(
            self.identity,
            self.identity.get("partition_fingerprint"),
            "checkpoint identity",
        )
        self.dump_fn = dump_fn
        self.read_fn = read_fn
        self.latest = self.directory / "latest.json"
        self.current: Optional[Dict[str, Any]] = None
        self.opened = False

    def _path(self, generation: int) -> Path:
        require(generation in (0, 1), "Invalid checkpoint generation.")
        return self.directory / f"gen{generation}.pt"

    def _check_identity(self, payload: Dict[str, Any]) -> None:
        check_partition_fingerprint(
            payload,
            self.identity["partition_fingerprint"],
            "checkpoint",
        )
        for field, expected in self.identity.items():
            require(
                field in payload and payload[field] == expected,
                f"Checkpoint identity mismatch on {field}.",
            )

    def _validate_payload(self, payload: Dict[str, Any]) -> None:
        require(isinstance(payload, dict), "Invalid checkpoint payload.")
        self._check_identity(payload)
        require(
            self.REQUIRED.issubset(payload),
            "Incomplete checkpoint payload.",
        )
        require(
            type(payload["step"]) is int and payload["step"] >= 0,
            "Invalid checkpoint step.",
        )
        require_pair_micro_bs(payload["micro_bs"])
        for field in ("model", "opt", "sched", "scaler", "rng_state"):
            require(
                isinstance(payload[field], dict),
                f"Invalid checkpoint {field} state.",
            )
        probabilities = np.asarray(
            payload["pair_probabilities"], dtype=np.float64
        )
        require(
            probabilities.shape == (N_PAIRS,)
            and bool(np.isfinite(probabilities).all())
            and bool(np.all(probabilities >= 0.0))
            and abs(float(probabilities.sum()) - 1.0) < 1e-10
            and float(probabilities.max()) <= 4.0 / N_PAIRS + 1e-12,
            "Invalid checkpoint sampling distribution.",
        )

    def restore(self) -> Optional[Dict[str, Any]]:
        self.current = None
        self.opened = False

        if not self.latest.exists():
            # An orphaned generation from the first interrupted write
            # has never been committed. No optimizer steps can be skipped.
            self.opened = True
            return None

        pointer = read_json(self.latest)
        self._check_identity(pointer)
        require(
            pointer.get("format_version") == 1,
            "Unsupported checkpoint pointer format.",
        )

        records = pointer.get("generations")
        require(
            isinstance(records, list) and 1 <= len(records) <= 2,
            "Invalid generation list in latest.json.",
        )

        seen = set()
        for record in records:
            require(isinstance(record, dict), "Invalid checkpoint record.")
            generation = record.get("generation")
            require(
                type(generation) is int
                and generation in (0, 1)
                and generation not in seen,
                "Invalid or repeated checkpoint generation.",
            )
            seen.add(generation)
            require_sha256(record.get("sha256"), "checkpoint generation")
            require(
                type(record.get("step")) is int and record["step"] >= 0,
                "Invalid step in checkpoint pointer.",
            )

            source = self._path(generation)
            if not source.is_file():
                continue
            if stage1.compute_file_sha256(str(source)) != record["sha256"]:
                continue

            # A verified file with incompatible metadata must never trigger
            # a fallback to an older experiment.
            with source.open("rb") as stream:
                payload = self.read_fn(stream)
            self._validate_payload(payload)
            require(
                payload["step"] == record["step"],
                "Checkpoint step does not match its committed receipt.",
            )

            self.current = dict(record)
            self.opened = True
            return payload

        raise RuntimeError("No intact committed checkpoint generation remains.")

    def save(self, state: Dict[str, Any]) -> None:
        require(self.opened, "Call restore() before saving a checkpoint.")
        require(
            not set(self.identity).intersection(state),
            "State attempted to overwrite checkpoint identity.",
        )
        payload = {**self.identity, **state}
        self._validate_payload(payload)

        if self.current is not None:
            require(
                payload["step"] >= self.current["step"],
                "Checkpoint cursor cannot move backward.",
            )

        generation = (
            0 if self.current is None else 1 - self.current["generation"]
        )
        target = self._path(generation)
        temporary = target.with_name(target.name + ".tmp")

        with temporary.open("wb") as stream:
            self.dump_fn(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

        with temporary.open("rb") as stream:
            verified = self.read_fn(stream)
        self._validate_payload(verified)
        require(
            verified["step"] == payload["step"]
            and verified["micro_bs"] == payload["micro_bs"],
            "Checkpoint readback verification failed.",
        )
        del verified

        record = {
            "generation": generation,
            "step": payload["step"],
            "sha256": stage1.compute_file_sha256(str(temporary)),
        }
        os.replace(temporary, target)
        sync_directory(self.directory)

        records = [record]
        if self.current is not None:
            records.append(self.current)

        atomic_json(
            self.latest,
            {
                **self.identity,
                "format_version": 1,
                "generations": records,
            },
        )
        self.current = record


def run_committed_steps(
    worker: Any,
    checkpoints: AtomicCheckpoints,
    target_steps: int,
    checkpoint_minutes: float,
    max_batch_retries: int,
) -> int:
    """
    Shared transactional step loop used by GPU training and CPU tests.

    A worker returns None only after a successful optimizer update.
    Retryable failures must leave model and optimizer parameters unchanged.
    """
    require(target_steps > 0, "Training requires a positive step target.")
    require(
        checkpoint_minutes >= 0.0 and math.isfinite(checkpoint_minutes),
        "Invalid checkpoint interval.",
    )
    require(max_batch_retries >= 0, "Invalid retry limit.")

    restored = checkpoints.restore()
    if restored is None:
        worker.initialize()
        checkpoints.save(worker.state_dict())
    else:
        worker.load_state_dict(restored)
        del restored
        print(f"[Stage-2] Resumed at committed step {worker.step}.", flush=True)

    require(
        0 <= worker.step <= target_steps,
        "Checkpoint cursor exceeds the requested training target.",
    )
    last_checkpoint = time.monotonic()

    while worker.step < target_steps:
        before = worker.capture_rng()
        failure = ""
        committed = False

        for attempt in range(max_batch_retries + 1):
            worker.restore_rng(before)
            failure = worker.try_step()

            if failure is None:
                worker.step += 1
                committed = True
                break

            require(
                failure in ("oom", "nonfinite", "overflow"),
                f"Unknown retry condition {failure!r}",
            )

            if failure == "oom":
                if worker.micro_bs <= 2:
                    break
                worker.micro_bs = halve_pair_micro_bs(worker.micro_bs)

            print(
                f"[Stage-2] Retrying uncommitted step {worker.step + 1} "
                f"after {failure}, micro_bs={worker.micro_bs}, "
                f"attempt={attempt + 1}.",
                flush=True,
            )

        if not committed:
            worker.restore_rng(before)
            checkpoints.save(worker.state_dict())
            raise RuntimeError(
                f"Stage-2 retry exhaustion at uncommitted step "
                f"{worker.step + 1}, last failure={failure}, "
                f"micro_bs={worker.micro_bs}. "
                f"Committed cursor preserved at {worker.step}."
            )

        now = time.monotonic()
        if (
            worker.step == target_steps
            or now - last_checkpoint >= checkpoint_minutes * 60.0
        ):
            checkpoints.save(worker.state_dict())
            last_checkpoint = time.monotonic()

        if worker.step == 1 or worker.step % 10 == 0:
            print(
                f"[Stage-2] Committed {worker.step}/{target_steps}, "
                f"micro_bs={worker.micro_bs}.",
                flush=True,
            )

    return int(worker.step)


# ---------------------------------------------------------------------------
# Offline Reader B+ loading
# ---------------------------------------------------------------------------

def enable_offline_mode() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def release_cuda() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_adapter_files(
    directory: Path,
    manifest: Dict[str, Any],
) -> Dict[str, str]:
    required_files = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "role_head.pt",
        "tokenizer_config.json",
        "reader_manifest.json",
    )
    hashes: Dict[str, str] = {}
    for filename in required_files:
        source = directory / filename
        require(source.is_file(), f"Missing adapter file {source}")
        hashes[filename] = stage1.compute_file_sha256(str(source))

    require(
        hashes["role_head.pt"][:16] == manifest["ckpt_hash"],
        "Stage-M role-head checksum mismatch.",
    )

    adapter_config = read_json(directory / "adapter_config.json")
    require(
        adapter_config.get("peft_type") == "LORA"
        and adapter_config.get("r") == 16
        and adapter_config.get("lora_alpha") == 24
        and adapter_config.get("use_rslora") is True
        and abs(float(adapter_config.get("lora_dropout", -1)) - 0.04)
        < 1e-10,
        "Unexpected Stage-M LoRA configuration.",
    )
    target_modules = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }
    require(
        set(adapter_config.get("target_modules", ())) == target_modules,
        "Unexpected Stage-M LoRA target modules.",
    )

    for tokenizer_file in sorted(directory.iterdir()):
        if (
            tokenizer_file.is_file()
            and tokenizer_file.name not in hashes
            and (
                tokenizer_file.name.startswith("tokenizer")
                or tokenizer_file.name in {
                    "vocab.json", "merges.txt", "special_tokens_map.json",
                    "added_tokens.json",
                }
            )
        ):
            hashes[tokenizer_file.name] = stage1.compute_file_sha256(
                str(tokenizer_file)
            )
    return hashes


def load_reader(
    directory: Path,
    manifest: Dict[str, Any],
    device: Any,
    amp_dtype: Any,
    training: bool,
) -> Tuple[Any, Any, Dict[str, int]]:
    require(HAS_TORCH, "PyTorch is required for Reader B+.")
    enable_offline_mode()

    from peft import (
        PeftModel,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    verify_adapter_files(directory, manifest)

    tokenizer = AutoTokenizer.from_pretrained(
        str(directory),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    require(tokenizer.pad_token_id is not None, "Missing tokenizer pad ID.")
    tokenizer.padding_side = "right"

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=amp_dtype,
    )
    revision = manifest["base_revision"]
    require(
        re.fullmatch(r"[0-9a-fA-F]{40}", revision) is not None,
        "A concrete Stage-1 base commit is required for offline continuation.",
    )
    base = AutoModel.from_pretrained(
        manifest["repo"],
        revision=revision,
        quantization_config=quantization,
        torch_dtype=amp_dtype,
        device_map={"": int(device.index or 0)},
        local_files_only=True,
        trust_remote_code=False,
    )

    require(
        int(base.config.num_hidden_layers) == 36
        and int(base.config.hidden_size) == 4096,
        "Unexpected Qwen3-8B architecture.",
    )
    actual_revision = getattr(base.config, "_commit_hash", None)
    require(
        actual_revision is None or str(actual_revision) == revision,
        "Resolved base model commit differs from the saved revision.",
    )
    base.config.use_cache = False

    if training:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=False
        )
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    adapted = PeftModel.from_pretrained(
        base,
        str(directory),
        is_trainable=training,
        local_files_only=True,
        trust_remote_code=False,
    )
    reader_model = stage1.CausalSelectiveHookReader(
        adapted,
        d_hidden=int(adapted.config.hidden_size),
        pool_mode="reader_b",
        n_classes=N_CLASSES,
        include_extra_eval_layers=True,
    )
    require(
        tuple(reader_model.view_names) == VIEW_NAMES
        and tuple(reader_model.extra_eval_layers) == EXTRA_LAYERS,
        "Reader B+ layer or view mismatch.",
    )

    saved_adapter = load_file(
        str(directory / "adapter_model.safetensors"), device="cpu"
    )
    saved_keys = sorted(saved_adapter)
    require(
        len(saved_keys) == int(manifest["n_lora_tensors"])
        and all("lora_" in item for item in saved_keys),
        "Unexpected saved LoRA tensor set.",
    )

    live_adapter = get_peft_model_state_dict(
        adapted, save_embedding_layers=False
    )
    require(
        set(live_adapter) == set(saved_adapter),
        "Saved and loaded PEFT adapter keys differ.",
    )
    for name, tensor in live_adapter.items():
        saved_tensor = saved_adapter[name]
        require(
            tuple(saved_tensor.shape) == tuple(tensor.shape)
            and torch.equal(
                tensor.detach().cpu(),
                saved_tensor.to(dtype=tensor.dtype),
            ),
            f"PEFT tensor verification failed for {name}",
        )

    head = torch.load(
        directory / "role_head.pt",
        map_location="cpu",
        weights_only=True,
    )
    require(
        isinstance(head, dict)
        and len(head) == int(manifest["n_head_tensors"]),
        "Unexpected role-head tensor count.",
    )
    key_stats = stage1.verify_and_load_head_and_adapter_keys(
        reader_model,
        head,
        expected_lora_keys=saved_keys,
    )
    del saved_adapter, live_adapter, head

    reader_model.move_head_to(device)

    if training:
        # The family classifier is unused by L2.
        reader_model.fam_lin.requires_grad_(False)
        require(
            reader_model.pair_lin.weight.requires_grad,
            "The neural P28 head is frozen.",
        )
        trainable_lora = [
            param_name
            for param_name, parameter in reader_model.named_parameters()
            if parameter.requires_grad and "lora_" in param_name
        ]
        require(
            len(trainable_lora) == int(manifest["n_lora_tensors"]),
            "The full LoRA adapter was not made trainable.",
        )
        for parameter_name, parameter_value in reader_model.named_parameters():
            if parameter_name.startswith("base.") and parameter_value.requires_grad:
                require(
                    "lora_" in parameter_name,
                    f"Unexpected unfrozen base parameter {parameter_name}",
                )
    else:
        stage1.align_causal_reader_inference_dtypes_(
            reader_model, amp_dtype, float32_dtype=torch.float32
        )
        reader_model.eval()

    return reader_model, tokenizer, key_stats


def extract_reader(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    device: Any,
    amp_dtype: Any,
    eval_bs: int,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    require(len(texts) > 0, "Cannot extract an empty corpus.")
    unary, pair, views, lengths = stage1.extract_causal_corpus_gpu(
        model,
        tokenizer,
        texts,
        device,
        amp_dtype,
        True,
        batch_size=eval_bs,
        max_len=MAX_EVAL_LEN,
    )
    require(
        unary.shape == (len(texts), N_CLASSES)
        and pair.shape == (len(texts), N_PAIRS)
        and len(views) == len(VIEW_NAMES)
        and bool(np.isfinite(unary).all())
        and bool(np.isfinite(pair).all()),
        "Invalid Reader B+ neural extraction.",
    )
    for view in views:
        require(
            view.ndim == 2
            and len(view) == len(texts)
            and bool(np.isfinite(view).all()),
            "Invalid Reader B+ analytical view.",
        )
    return unary, pair, views, lengths


def estimate_training_confusion(
    train: TrainingRows,
    model: Any,
    tokenizer: Any,
    device: Any,
    amp_dtype: Any,
    eval_bs: int,
    mine_rows: int,
    seed: int,
) -> np.ndarray:
    """Estimate soft off-diagonal counts exclusively from SGD rows."""
    mining_rng = np.random.default_rng(
        np.random.SeedSequence([seed, 0xC0FFEE])
    )
    count = min(mine_rows, len(train.labels))
    require(count > 0, "Mining requires a positive sample size.")
    selected = mining_rng.choice(len(train.labels), count, replace=False)
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.float64)

    model.eval()
    for start in range(0, count, 512):
        indices = selected[start:start + 512]
        raw = [train.texts[int(row_id)] for row_id in indices]
        logits, pair_scores, views, lengths = extract_reader(
            model, tokenizer, raw, device, amp_dtype, eval_bs
        )
        matrix += soft_confusion_matrix(train.labels[indices], logits)
        del logits, pair_scores, views, lengths

    model.train()
    release_cuda()
    return matrix


# ---------------------------------------------------------------------------
# Transactional GPU training
# ---------------------------------------------------------------------------

def learning_rate_multiplier(step: int, total: int) -> float:
    warmup = max(1, int(0.05 * total))
    if step < warmup:
        return float(step + 1) / warmup
    fraction = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.10 + 0.45 * (1.0 + math.cos(math.pi * fraction))


def build_optimizer(model: Any) -> Any:
    groups: Dict[Tuple[bool, bool], List[Any]] = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_lora = name.startswith("base.")
        no_decay = parameter.ndim <= 1 or any(
            token in name.lower()
            for token in (
                "bias", "norm", "prototypes", "logit_scale",
                "cos_alpha", "att_q",
            )
        )
        groups[(is_lora, no_decay)].append(parameter)

    optimizer_groups = []
    for (adapter_group, excluded), parameters in groups.items():
        if parameters:
            optimizer_groups.append(
                {
                    "params": parameters,
                    "lr": LR_LORA if adapter_group else LR_HEAD,
                    "weight_decay": 0.0 if excluded else WEIGHT_DECAY,
                }
            )

    require(bool(optimizer_groups), "No trainable parameters.")
    return torch.optim.AdamW(optimizer_groups, foreach=False)


def capture_all_rng(rng: np.random.Generator) -> Dict[str, Any]:
    legacy = np.random.get_state()
    return {
        "generator": copy.deepcopy(rng.bit_generator.state),
        "python": random.getstate(),
        "numpy": (
            legacy[0],
            legacy[1].tolist(),
            int(legacy[2]),
            int(legacy[3]),
            float(legacy[4]),
        ),
        "torch": torch.get_rng_state().clone(),
        "cuda": [
            value.clone() for value in torch.cuda.get_rng_state_all()
        ],
    }


def restore_all_rng(
    rng: np.random.Generator,
    state: Dict[str, Any],
) -> None:
    rng.bit_generator.state = copy.deepcopy(state["generator"])
    random.setstate(state["python"])
    legacy = state["numpy"]
    np.random.set_state(
        (
            legacy[0],
            np.asarray(legacy[1], dtype=np.uint32),
            legacy[2],
            legacy[3],
            legacy[4],
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    require(
        len(state["cuda"]) == torch.cuda.device_count(),
        "CUDA device count differs from checkpoint.",
    )
    torch.cuda.set_rng_state_all(
        [value.cpu() for value in state["cuda"]]
    )


def tokenize_training_batch(
    train: TrainingRows,
    batch: np.ndarray,
    tokenizer: Any,
    rng: np.random.Generator,
) -> List[List[int]]:
    cropped = []
    for row in batch:
        text, _ = stage1.maybe_byte_preserving_crop_70_10_10_10(
            train.texts[int(row)], rng
        )
        cropped.append(text if text.strip() else ".")

    encoded = tokenizer(cropped, truncation=False, padding=False)
    require(
        len(encoded["input_ids"]) == EFFECTIVE_BATCH_SIZE,
        "Unexpected tokenizer batch size.",
    )

    sequences: List[List[int]] = []
    for raw in encoded["input_ids"]:
        sequence, _ = stage1.sample_long_token_window_65_35(
            raw, MAX_TRAIN_LEN, rng
        )
        sequences.append(sequence or [int(tokenizer.pad_token_id)])
    return sequences


def padded_microbatch(
    sequences: Sequence[Sequence[int]],
    positions: np.ndarray,
    pad_id: int,
    device: Any,
) -> Tuple[Any, Any]:
    max_length = max(len(sequences[int(pos)]) for pos in positions)
    width = min(MAX_TRAIN_LEN, ((max_length + 7) // 8) * 8)
    input_ids = np.full((len(positions), width), pad_id, dtype=np.int64)
    mask = np.zeros_like(input_ids)

    for batch_row, position in enumerate(positions):
        tokens = sequences[int(position)]
        input_ids[batch_row, :len(tokens)] = tokens
        mask[batch_row, :len(tokens)] = 1

    return (
        torch.from_numpy(input_ids).to(device),
        torch.from_numpy(mask).to(device),
    )


class GPUWorker:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        train: TrainingRows,
        device: Any,
        amp_dtype: Any,
        micro_bs: int,
        eval_bs: int,
        total_steps: int,
        mine_rows: int,
        seed: int,
    ) -> None:
        require_pair_micro_bs(micro_bs)
        self.model = model
        self.tokenizer = tokenizer
        self.train = train
        self.device = device
        self.amp_dtype = amp_dtype
        self.micro_bs = micro_bs
        self.eval_bs = eval_bs
        self.mine_rows = mine_rows
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.probabilities = np.full(N_PAIRS, 1.0 / N_PAIRS)
        self.opt = build_optimizer(model)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt,
            partial(learning_rate_multiplier, total=total_steps),
        )
        self.scaler = self._new_scaler()
        self.stats = {"oom": 0, "nonfinite": 0, "overflow": 0}

    def _new_scaler(self) -> Any:
        return torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_dtype == torch.float16,
            init_scale=4096.0,
        )

    def initialize(self) -> None:
        confusion = estimate_training_confusion(
            self.train,
            self.model,
            self.tokenizer,
            self.device,
            self.amp_dtype,
            self.eval_bs,
            self.mine_rows,
            self.seed,
        )
        self.probabilities = capped_confusion_probabilities(confusion)
        self.model.train()
        print(
            f"[Stage-2] Training-only mining complete. "
            f"Maximum weighted pair probability "
            f"{self.probabilities.max():.6f}.",
            flush=True,
        )

    def capture_rng(self) -> Dict[str, Any]:
        return capture_all_rng(self.rng)

    def restore_rng(self, state: Dict[str, Any]) -> None:
        restore_all_rng(self.rng, state)

    def state_dict(self) -> Dict[str, Any]:
        trainable = {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        return {
            "step": self.step,
            "micro_bs": self.micro_bs,
            "rng_state": self.capture_rng(),
            "model": trainable,
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "scaler": self.scaler.state_dict(),
            "pair_probabilities": self.probabilities.tolist(),
            "stats": dict(self.stats),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        parameters = {
            name: parameter
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        require(
            list(parameters) == list(state["model"]),
            "Checkpoint trainable parameter names or ordering changed.",
        )

        with torch.no_grad():
            for name, destination in parameters.items():
                source = state["model"][name]
                require(
                    tuple(source.shape) == tuple(destination.shape)
                    and source.dtype == destination.dtype,
                    f"Checkpoint tensor mismatch for {name}",
                )
                destination.copy_(source.to(destination.device))

        self.opt.load_state_dict(state["opt"])
        self.sched.load_state_dict(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = int(state["step"])
        self.micro_bs = int(state["micro_bs"])
        require_pair_micro_bs(self.micro_bs)
        require(
            int(self.sched.last_epoch) == self.step,
            "Checkpoint scheduler cursor mismatch.",
        )
        self.probabilities = np.asarray(
            state["pair_probabilities"], dtype=np.float64
        )
        self.stats = dict(state["stats"])
        self.model.train()
        self.restore_rng(state["rng_state"])

    def _backward(self) -> bool:
        batch = build_stage2_batch(
            self.train, self.rng, self.probabilities
        )
        sequences = tokenize_training_batch(
            self.train, batch, self.tokenizer, self.rng
        )
        chunks = build_microbatches(
            [len(sequence) for sequence in sequences],
            self.micro_bs,
        )
        batch_labels = self.train.labels[batch]

        for positions, paired in chunks:
            if paired:
                require_pair_micro_bs(len(positions))
                pair_rows = batch[positions].reshape(-1, 2)
                require(
                    bool(np.all(
                        self.train.prompts[pair_rows[:, 0]]
                        == self.train.prompts[pair_rows[:, 1]]
                    )),
                    "An explicit pair crossed a prompt boundary.",
                )

            input_ids, attention_mask = padded_microbatch(
                sequences,
                positions,
                int(self.tokenizer.pad_token_id),
                self.device,
            )

            with torch.amp.autocast(
                "cuda", dtype=self.amp_dtype, enabled=True
            ):
                unary, pair_logits, family_logits, embeddings = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            # Both members of every explicit pair are still attached to
            # this exact forward graph when the two pair terms are built.
            loss = torch_microbatch_loss(
                unary,
                pair_logits,
                batch_labels[positions],
                paired,
            )

            if not bool(torch.isfinite(loss)):
                return False

            self.scaler.scale(loss).backward()
            del (
                input_ids, attention_mask, unary, pair_logits,
                family_logits, embeddings, loss,
            )

        self.scaler.unscale_(self.opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=1.0
        )

        # Required even when BF16 disables GradScaler.
        if not bool(torch.isfinite(grad_norm)):
            return False

        return True

    def _discard_attempt(
        self,
        scaler_state: Dict[str, Any],
        failure: str,
    ) -> None:
        self.opt.zero_grad(set_to_none=True)
        self.model._hook_cache.clear()
        self.model._eval_stream_means.clear()

        # Recreate the scaler to discard any partially completed unscale
        # bookkeeping before the same logical batch is retried.
        if failure == "nonfinite" and scaler_state:
            scaler_state["scale"] = float(scaler_state["scale"]) * 0.5
            scaler_state["_growth_tracker"] = 0

        self.scaler = self._new_scaler()
        self.scaler.load_state_dict(scaler_state)
        self.stats[failure] += 1
        release_cuda()

    def try_step(self) -> Optional[str]:
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        previous_scaler = copy.deepcopy(self.scaler.state_dict())
        failure = None

        try:
            if not self._backward():
                failure = "nonfinite"
        except RuntimeError as exc:
            if (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "out of memory" in str(exc).lower()
            ):
                failure = "oom"
            else:
                raise

        if failure is not None:
            self._discard_attempt(previous_scaler, failure)
            return failure

        old_scale = float(self.scaler.get_scale())

        # Never retry an exception thrown inside optimizer.step in place.
        # An optimizer may have partially mutated its parameters. The last
        # committed on-disk generation remains the recovery point.
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)

        if (
            self.scaler.is_enabled()
            and float(self.scaler.get_scale()) < old_scale
        ):
            self.stats["overflow"] += 1
            return "overflow"

        self.sched.step()
        return None

    def release_training_state(self) -> None:
        if self.opt is not None:
            self.opt.zero_grad(set_to_none=True)
        self.opt = None
        self.sched = None
        self.scaler = None
        self.model = None
        self.tokenizer = None
        self.train = None


# ---------------------------------------------------------------------------
# Head-fit-only neural pair calibration
# ---------------------------------------------------------------------------

def calibrate_neural_p28(
    views_hf: Sequence[np.ndarray],
    neural_hf: np.ndarray,
    labels_hf: np.ndarray,
    prompts_hf: np.ndarray,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Fit a scalar neural/analytical blend using prompt-disjoint Fisher OOF.

    The Fisher ridge and RMS convention match Stage-1's analytical pair
    regressors. Each held-out prompt is excluded from its Fisher fit and
    its neural RMS estimate. The deployed RMS uses the complete head-fit
    partition after calibration.

    A bounded positive blend keeps the trained neural P28 channel active.
    """
    neural = np.asarray(neural_hf, dtype=np.float64)
    labels = np.asarray(labels_hf, dtype=np.int64)
    prompts = np.asarray(prompts_hf, dtype=object)
    require(
        neural.shape == (len(labels), N_PAIRS)
        and len(prompts) == len(labels)
        and bool(np.isfinite(neural).all())
        and len(views_hf) == 12,
        "Invalid head-fit calibration inputs.",
    )

    folds = stage1.make_prompt_disjoint_kfolds(prompts, n_splits=5)
    require(len(folds) == 5, "P28 calibration requires five prompt folds.")

    fold_id = np.full(len(labels), -1, dtype=np.int64)
    fold_rms = np.empty(len(folds), dtype=np.float64)

    for fold_number, (fit_rows, held_rows) in enumerate(folds):
        fold_id[held_rows] = fold_number
        fold_rms[fold_number] = max(
            float(np.sqrt(np.mean(neural[fit_rows] ** 2))),
            1e-4,
        )

    require(bool(np.all(fold_id >= 0)), "Incomplete head-fit folds.")
    buckets = index_same_prompt_pairs(labels, prompts)
    normalized = [
        stage1.stage_m_spow75_unit_l2_rows(view)
        for view in views_hf
    ]

    analytical_examples = []
    neural_examples = []
    contributing_slots = 0

    for kp, bucket in enumerate(buckets):
        if len(bucket) < 25:
            continue

        ia = bucket[:, 0]
        ib = bucket[:, 1]
        require(
            bool(np.all(fold_id[ia] == fold_id[ib])),
            "Calibration split an intact prompt pair.",
        )
        count = len(bucket)
        gram_left = np.zeros((count, count), dtype=np.float64)
        gram_right = np.zeros_like(gram_left)

        for features in normalized:
            left_features = features[ia]
            right_features = features[ib]
            differences = left_features - right_features
            gram_left += (left_features @ differences.T).astype(np.float64)
            gram_right += (right_features @ differences.T).astype(np.float64)

        gram = gram_left - gram_right
        gram = 0.5 * (gram + gram.T)
        used_slot = False

        for fold in range(len(folds)):
            fit_indices = np.flatnonzero(fold_id[ia] != fold)
            held_indices = np.flatnonzero(fold_id[ia] == fold)
            n_fit = len(fit_indices)

            # Stage-1 switches to unary fallback below this support.
            # Exclude those folds from Fisher-weight calibration.
            if n_fit < 24 or len(held_indices) == 0:
                continue

            fit_gram = gram[np.ix_(fit_indices, fit_indices)]
            trace_scale = max(float(np.trace(fit_gram)) / n_fit, 1e-5)
            alpha = solve(
                fit_gram + n_fit * 0.24 * trace_scale * np.eye(n_fit),
                np.ones(n_fit, dtype=np.float64),
                assume_a="pos",
                check_finite=True,
            )
            fisher_rms = max(
                float(np.sqrt(np.mean((fit_gram @ alpha) ** 2))),
                1e-6,
            )
            cross = np.ix_(held_indices, fit_indices)
            analytical_examples.append(
                np.column_stack((
                    gram_left[cross] @ alpha / fisher_rms,
                    gram_right[cross] @ alpha / fisher_rms,
                ))
            )
            neural_examples.append(
                np.column_stack((
                    neural[ia[held_indices], kp],
                    neural[ib[held_indices], kp],
                )) / fold_rms[fold]
            )
            used_slot = True

        contributing_slots += int(used_slot)

    require(
        bool(analytical_examples),
        "Insufficient head-fit pair support to calibrate the neural blend.",
    )
    analytical = np.vstack(analytical_examples)
    neural_oof = np.vstack(neural_examples)

    objective = partial(
        p28_calibration_objective,
        analytical=analytical,
        neural=neural_oof,
    )
    fitted = minimize_scalar(
        objective,
        bounds=(0.01, 0.99),
        method="bounded",
        options={"xatol": 1e-6, "maxiter": 100},
    )
    require(
        bool(fitted.success) and math.isfinite(float(fitted.fun)),
        "P28 blend calibration failed.",
    )

    weight = float(fitted.x)
    rms = max(float(np.sqrt(np.mean(neural ** 2))), 1e-4)
    require(
        math.isfinite(rms) and 0.0 < weight < 1.0,
        "Invalid calibrated neural blend.",
    )

    return rms, weight, {
        "method": "five_fold_prompt_disjoint_fisher",
        "n_oof_pairs": int(len(analytical)),
        "n_pair_slots": int(contributing_slots),
        "oof_objective": float(fitted.fun),
        "reference_weight": 0.55,
        "neural_p28_weight": weight,
        "rms_p28_neu": rms,
    }


def p28_calibration_objective(
    weight: float,
    analytical: np.ndarray,
    neural: np.ndarray,
) -> float:
    blended = (1.0 - weight) * analytical + weight * neural
    left = blended[:, 0]
    right = blended[:, 1]
    unary = 0.5 * (
        np.logaddexp(0.0, -left) + np.logaddexp(0.0, right)
    )
    margin = np.logaddexp(0.0, PAIR_MARGIN - (left - right))
    return float(
        np.mean(unary + margin) + 0.01 * (weight - 0.55) ** 2
    )


def float_views(views: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.asarray(view, dtype=np.float32) for view in views]


def predict_pack(
    pack: Dict[str, np.ndarray],
    extraction: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
) -> Dict[str, np.ndarray]:
    unary, pair, views, _ = extraction
    output = stage1.predict_openpool_multiview_from_pack(
        pack, float_views(views), unary, pair
    )

    expected_shapes = {
        "logits_ens": (len(unary), N_CLASSES),
        "P_pairs28_ens": (len(unary), N_PAIRS),
        "Z_white": (len(unary), MAX_ZWHITE_DIM),
    }
    for key, shape in expected_shapes.items():
        require(
            key in output
            and output[key].shape == shape
            and bool(np.isfinite(output[key]).all()),
            f"Invalid analytical prediction {key}.",
        )
    return output


def fit_deployment_head(
    extraction: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    labels: np.ndarray,
    prompts: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    unary, pair, views, _ = extraction
    features = float_views(views)
    require(len(features) == 12, "All Reader B+ views are required.")

    # The shared fitter requires an evaluation matrix. A small head-fit
    # probe satisfies that interface without exposing validation examples.
    probe_count = min(16, len(labels))
    result = stage1.fit_openpool_multiview_head_on_disjoint_partition(
        features,
        unary,
        labels,
        prompts,
        [feature[:probe_count] for feature in features],
        unary[:probe_count],
        n_classes=N_CLASSES,
        max_zwhite_dim=MAX_ZWHITE_DIM,
        view_names=VIEW_NAMES,
        extra_eval_layers=EXTRA_LAYERS,
    )
    pack = dict(result["offline_head_pack"])
    require(
        int(pack["n_views"][0]) == 12
        and int(pack["z_white_dim"][0]) == MAX_ZWHITE_DIM
        and int(pack["zwhite_use_cap"][0]) == 1,
        "The fitted head does not contain the 384-D Reader B+ SVD cap.",
    )

    rms, weight, calibration = calibrate_neural_p28(
        features, pair, labels, prompts
    )
    pack["rms_p28_neu"] = np.asarray([rms], dtype=np.float64)
    pack["neural_p28_weight"] = np.asarray([weight], dtype=np.float64)

    for key, value in pack.items():
        array = np.asarray(value)
        require(
            array.dtype.kind != "O",
            f"Object array forbidden in deployment head {key}.",
        )
        if array.dtype.kind in "fc":
            require(
                bool(np.isfinite(array).all()),
                f"Nonfinite analytical coefficient in {key}.",
            )

    diagnostics = {
        "head_fit_oof_fused_acc_pct": result["head_fit_oof_fused_acc_pct"],
        "head_fit_oof_neural_acc_pct": result["head_fit_oof_neural_acc_pct"],
        "head_fit_oof_plda_acc_pct": result["head_fit_oof_plda_acc_pct"],
        "head_fit_oof_qda_acc_pct": result["head_fit_oof_qda_acc_pct"],
        "stream_weights": result["stream_weights"],
        "p28_calibration": calibration,
    }
    return pack, diagnostics


def read_head_pack(directory: Path) -> Dict[str, np.ndarray]:
    source = directory / "openpool_multiview_head.npz"
    with np.load(source, allow_pickle=False) as archive:
        pack = {key: np.asarray(archive[key]) for key in archive.files}

    require(
        tuple(pack["view_names"].tolist()) == VIEW_NAMES
        and tuple(map(int, pack["extra_eval_layers"])) == EXTRA_LAYERS
        and int(pack["n_views"][0]) == 12
        and int(pack["z_white_dim"][0]) == MAX_ZWHITE_DIM
        and int(pack["zwhite_use_cap"][0]) == 1
        and 0.0 < float(pack["neural_p28_weight"][0]) < 1.0
        and float(pack["rms_p28_neu"][0]) >= 1e-4,
        "Invalid serialized Reader B+ multiview head.",
    )
    return pack


# ---------------------------------------------------------------------------
# Deployment, untouched validation and fresh-process parity
# ---------------------------------------------------------------------------

def validation_metrics(
    labels: np.ndarray,
    unary: np.ndarray,
    predictions: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    neural_pred = unary.argmax(axis=1)
    fused_pred = predictions["logits_ens"].argmax(axis=1)

    recalls = {}
    raw_recalls = []
    fgk_recalls = []
    gemini_recalls = []

    for class_id, class_name in enumerate(SORTED_18_MODELS):
        mask = labels == class_id
        require(bool(mask.any()), f"No validation rows for {class_name}.")
        recall = float(np.mean(fused_pred[mask] == class_id)) * 100.0
        recalls[class_name] = recall
        raw_recalls.append(float(np.mean(neural_pred[mask] == class_id)) * 100.0)
        if class_id in CLADE1_SET:
            fgk_recalls.append(recall)
        if class_id in (7, 8):
            gemini_recalls.append(recall)

    return {
        "n_val_rows": int(len(labels)),
        "val_raw_neural_ba_pct": float(np.mean(raw_recalls)),
        "val_multiview_ens_ba_pct": float(np.mean(list(recalls.values()))),
        "val_fable_glm_kimi_macro_recall_pct": float(np.mean(fgk_recalls)),
        "val_gemini_37_38_macro_recall_pct": float(np.mean(gemini_recalls)),
        "val_per_class_recall_pct": recalls,
    }


def select_probe_rows(lengths: np.ndarray) -> np.ndarray:
    lengths = np.asarray(lengths)
    require(len(lengths) >= 16, "At least 16 head-fit probes are required.")
    long_rows = np.flatnonzero(lengths > MAX_EVAL_LEN + 24)[:6].tolist()
    short_rows = np.flatnonzero(lengths <= MAX_EVAL_LEN + 24)[:10].tolist()
    selected = long_rows + short_rows
    used = set(selected)
    for index in range(len(lengths)):
        if len(selected) == 16:
            break
        if index not in used:
            selected.append(index)
            used.add(index)
    return np.asarray(selected, dtype=np.int64)


def verify_reload_outputs(
    reloaded: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    reloaded_predictions: Dict[str, np.ndarray],
    reference: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    reference_predictions: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    current_unary, current_pair, current_views, current_lengths = reloaded
    ref_unary, ref_pair, ref_views, ref_lengths = reference

    require(
        len(current_views) == len(ref_views) == 12,
        "Reload did not reproduce all twelve views.",
    )
    require(
        np.array_equal(current_lengths, ref_lengths),
        "Reloaded tokenizer sequence lengths changed.",
    )

    parity = stage1.verify_all_reader_b_plus_reload_parities(
        S_pr=current_unary,
        views_pr=current_views,
        rep_pr=reloaded_predictions,
        S_ref=ref_unary,
        views_ref=ref_views,
        rep_ref=reference_predictions,
        view_names=VIEW_NAMES,
        max_diff_tol=1.0e-4,
        min_cos_tol=0.999,
    )
    raw_pair_parity = stage1.compute_strict_reload_parity_metrics(
        current_pair,
        ref_pair,
        max_diff_tol=1.0e-4,
        min_cos_tol=0.999,
    )

    parity["raw_pair"] = raw_pair_parity
    parity["max_abs_diff"] = max(
        float(parity["max_abs_diff"]),
        float(raw_pair_parity["max_abs_diff"]),
    )
    parity["min_row_cosine"] = min(
        float(parity["min_row_cosine"]),
        float(raw_pair_parity["min_row_cosine"]),
    )
    parity["passed"] = bool(
        parity["passed"]
        and raw_pair_parity["passed"]
        and parity["max_abs_diff"] < 1.0e-4
        and parity["min_row_cosine"] > 0.999
    )

    require(
        parity["passed"],
        f"Strict reload parity failed: max_abs_diff="
        f"{parity['max_abs_diff']}, min_row_cosine="
        f"{parity['min_row_cosine']}",
    )
    return parity


def fresh_reload_child(
    directory_name: str,
    expected: str,
    probe_texts: List[str],
    reference: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    reference_predictions: Dict[str, np.ndarray],
    eval_bs: int,
    use_bf16: bool,
    seed: int,
) -> None:
    enable_offline_mode()
    require(HAS_TORCH and torch.cuda.is_available(), "CUDA unavailable.")
    stage1.seed_everything_deterministic(seed, torch_mod=torch)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    directory = Path(directory_name)

    manifest = read_json(directory / "reader_manifest.json")
    validate_reader_manifest(
        manifest, expected, continuation_source=False
    )
    data_manifest = read_json(directory / "data_manifest.json")
    check_partition_fingerprint(data_manifest, expected, "deployment data")
    require(
        data_manifest.get("dataset_fingerprint")
        == manifest["dataset_fingerprint"],
        "Deployment dataset fingerprint mismatch.",
    )

    pack = read_head_pack(directory)
    require(
        float(pack["neural_p28_weight"][0])
        == float(manifest["neural_p28_weight"]),
        "Manifest and serialized pair blend differ.",
    )

    model, tokenizer, key_stats = load_reader(
        directory, manifest, device, dtype, training=False
    )
    extracted = extract_reader(
        model, tokenizer, probe_texts, device, dtype, eval_bs
    )
    predicted = predict_pack(pack, extracted)
    parity = verify_reload_outputs(
        extracted, predicted, reference, reference_predictions
    )
    parity["reload_key_verification"] = key_stats
    parity["fresh_process"] = True
    atomic_json(directory / "reload_parity.json", parity)


def run_fresh_reload(
    directory: Path,
    expected: str,
    probe_texts: List[str],
    reference: Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    reference_predictions: Dict[str, np.ndarray],
    eval_bs: int,
    use_bf16: bool,
    seed: int,
) -> Dict[str, Any]:
    context = mp.get_context("spawn")
    process = context.Process(
        target=fresh_reload_child,
        args=(
            str(directory.resolve()),
            expected,
            probe_texts,
            reference,
            reference_predictions,
            eval_bs,
            use_bf16,
            seed,
        ),
    )
    process.start()
    process.join()
    require(
        process.exitcode == 0,
        f"Fresh reload process failed with exit code {process.exitcode}.",
    )
    parity = read_json(directory / "reload_parity.json")
    require(
        parity.get("passed") is True
        and parity.get("fresh_process") is True
        and len(parity.get("per_view", {})) == 12
        and float(parity["max_abs_diff"]) < 1e-4
        and float(parity["min_row_cosine"]) > 0.999,
        "Fresh-process parity report failed verification.",
    )
    return parity


def prepare_deployment(
    directory: Path,
    model: Any,
    tokenizer: Any,
    source_manifest: Dict[str, Any],
    data_manifest: Dict[str, Any],
    identity: Dict[str, Any],
    pool: Dict[str, Any],
    device: Any,
    amp_dtype: Any,
    eval_bs: int,
    committed_steps: int,
    pilot_steps: int,
    training_stats: Dict[str, Any],
) -> Tuple[
    List[str],
    Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, Any],
]:
    directory.mkdir(parents=True, exist_ok=False)

    model.eval()
    model.base.save_pretrained(
        str(directory),
        safe_serialization=True,
        save_embedding_layers=False,
    )
    tokenizer.save_pretrained(str(directory))

    head_state = stage1.extract_non_base_head_state_dict(model)
    lora_keys = stage1.extract_peft_lora_key_list(model)
    head_path = directory / "role_head.pt"
    torch.save(head_state, head_path)
    head_hash = stage1.compute_file_sha256(str(head_path))[:16]
    head_count = len(head_state)
    del head_state

    stage1.align_causal_reader_inference_dtypes_(
        model, amp_dtype, float32_dtype=torch.float32
    )
    release_cuda()

    print("[Stage-2] Extracting twelve head-fit views.", flush=True)
    head_fit = extract_reader(
        model,
        tokenizer,
        pool["head_fit_texts"],
        device,
        amp_dtype,
        eval_bs,
    )

    pack, fit_diagnostics = fit_deployment_head(
        head_fit,
        pool["head_fit_y"],
        pool["head_fit_p"],
    )

    np.savez_compressed(
        directory / "openpool_multiview_head.npz", **pack
    )
    disk_pack = read_head_pack(directory)
    require(
        set(pack) == set(disk_pack),
        "Serialized head keys differ from the fitted head.",
    )
    for key, values in pack.items():
        require(
            np.array_equal(values, disk_pack[key]),
            f"Serialized analytical tensor changed for {key}.",
        )

    probe_indices = select_probe_rows(head_fit[3])
    probe_texts = [
        pool["head_fit_texts"][int(index)] for index in probe_indices
    ]
    del head_fit, pack
    gc.collect()

    manifest = {
        "schema_version": "stage_m_v1",
        "manifest_revision": 2,
        "run_id": identity["run_id"],
        "backbone": "qwen3_8b",
        "repo": source_manifest["repo"],
        "base_revision": source_manifest["base_revision"],
        "tokenizer_revision": source_manifest["tokenizer_revision"],
        "pool_mode": "reader_b",
        "loss_mode": "twin_swap",
        "stage": 2,
        "parent_run_id": source_manifest["run_id"],
        "parent_ckpt_hash": source_manifest["ckpt_hash"],
        "neural_p28_weight": float(disk_pack["neural_p28_weight"][0]),
        "rms_p28_neu": float(disk_pack["rms_p28_neu"][0]),
        "layers": list(MAIN_LAYERS),
        "extra_eval_layers": list(EXTRA_LAYERS),
        "view_names": list(VIEW_NAMES),
        "n_views": 12,
        "z_white_dim": MAX_ZWHITE_DIM,
        "max_zwhite_dim": MAX_ZWHITE_DIM,
        "max_train_len": MAX_TRAIN_LEN,
        "max_eval_len": MAX_EVAL_LEN,
        "lora_r": 16,
        "lora_alpha": 24,
        "n_lora_tensors": len(lora_keys),
        "n_head_tensors": head_count,
        "ckpt_hash": head_hash,
        "dataset_fingerprint": data_manifest["dataset_fingerprint"],
        "partition_fingerprint": data_manifest["partition_fingerprint"],
        "training_config_hash": identity["training_config_hash"],
        "stage2_steps_completed": committed_steps,
        "pilot_steps": pilot_steps,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "natural_rows_per_step": NATURAL_ROWS,
        "pairs_per_step": PAIRS_PER_STEP,
        "lr_lora": LR_LORA,
        "lr_head": LR_HEAD,
        "label_smoothing": LABEL_SMOOTHING,
        "loss_weights": [CE_WEIGHT, SWAP_WEIGHT, P28_WEIGHT],
        "offline_only": True,
    }
    atomic_json(directory / "reader_manifest.json", manifest)
    atomic_json(directory / "data_manifest.json", data_manifest)

    # Validation is accessed for scoring only after every analytical
    # coefficient and the neural pair blend have been frozen.
    print("[Stage-2] Scoring untouched Open Pool validation.", flush=True)
    validation = extract_reader(
        model,
        tokenizer,
        pool["val_texts"],
        device,
        amp_dtype,
        eval_bs,
    )
    predictions = predict_pack(disk_pack, validation)
    metrics = validation_metrics(
        pool["val_y"], validation[0], predictions
    )

    exported_views = {
        view_name: view_array
        for view_name, view_array in zip(VIEW_NAMES, validation[2])
    }
    np.savez_compressed(
        directory / "openpool_val_reader_b_plus.npz",
        S_pr=validation[0],
        P28_neural=validation[1],
        logits_ens=predictions["logits_ens"],
        P_pairs28_ens=predictions["P_pairs28_ens"],
        Z_white=predictions["Z_white"],
        token_lengths=validation[3],
        pairs_28=np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        view_names=np.asarray(VIEW_NAMES, dtype="<U32"),
        **exported_views,
    )
    del validation, predictions, exported_views
    gc.collect()

    # Re-extract the reference probe at exactly the batch boundaries used
    # by the fresh process, including the long-passage tail path.
    reference = extract_reader(
        model, tokenizer, probe_texts, device, amp_dtype, eval_bs
    )
    reference_predictions = predict_pack(disk_pack, reference)

    summary = {
        **manifest,
        **fit_diagnostics,
        **metrics,
        "training_stats": training_stats,
        "rows_committed": committed_steps * EFFECTIVE_BATCH_SIZE,
        "partition_counts": data_manifest["partition_row_counts"],
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_allocated_gb": (
            float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3)
        ),
    }
    return probe_texts, reference, reference_predictions, summary


# ---------------------------------------------------------------------------
# CLI and orchestration
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Stage-M Qwen3-8B Stage-2 twin-swap continuation."
    )
    parser.add_argument(
        "--stage1-adapter",
        type=Path,
        default=Path(
            "/content/vox_full_results/stage_m_qwen3_8b_qlora_adapter"
        ),
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("/content/vox_full_cache")
    )
    parser.add_argument("--data-manifest", type=Path, default=None)
    parser.add_argument("--purified-parquet", type=Path, default=None)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("/content/vox_full_results")
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/content/vox_full_cache/stage_m_qwen3_8b_stage2"),
    )
    parser.add_argument("--ckpt-minutes", type=float, default=20.0)
    parser.add_argument(
        "--expected-partition-fingerprint",
        default=EXPECTED_PARTITION_FINGERPRINT,
    )
    parser.add_argument("--stage2-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--pilot-steps", type=int, default=0)
    parser.add_argument("--micro-bs", type=int, default=0)
    parser.add_argument("--eval-bs", type=int, default=0)
    parser.add_argument("--mine-rows", type=int, default=4096)
    parser.add_argument("--max-batch-retries", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--offline-only",
        action="store_true",
        default=True,
        help="Always enabled. Only local model and data resources are accepted.",
    )
    return parser


def training_identity(
    args: argparse.Namespace,
    source: Dict[str, Any],
    source_hashes: Dict[str, str],
    data: Dict[str, Any],
    run_id: str,
    micro_bs: int,
    eval_bs: int,
    use_bf16: bool,
) -> Dict[str, Any]:
    config = {
        "implementation_version": 1,
        "parent_training_config_hash": source["training_config_hash"],
        "parent_files": source_hashes,
        "partition_seed": data["partition_seed"],
        "training_seed": args.seed,
        "stage2_steps": args.stage2_steps,
        "pilot_steps": args.pilot_steps,
        "mine_rows": args.mine_rows,
        "loss_weights": [CE_WEIGHT, SWAP_WEIGHT, P28_WEIGHT],
        "label_smoothing": LABEL_SMOOTHING,
        "pair_margin": PAIR_MARGIN,
        "pair_exponent": 1.25,
        "pair_cap": 4.0,
        "lr_lora": LR_LORA,
        "lr_head": LR_HEAD,
        "weight_decay": WEIGHT_DECAY,
        "micro_bs": micro_bs,
        "eval_bs": eval_bs,
        "use_bf16": use_bf16,
        "max_train_len": MAX_TRAIN_LEN,
        "max_eval_len": MAX_EVAL_LEN,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "natural_rows": NATURAL_ROWS,
        "pairs_per_step": PAIRS_PER_STEP,
        "views": list(VIEW_NAMES),
        "z_white_cap": MAX_ZWHITE_DIM,
        "torch_version": str(torch.__version__),
    }
    return {
        "run_id": run_id,
        "dataset_fingerprint": data["dataset_fingerprint"],
        "partition_fingerprint": data["partition_fingerprint"],
        "training_config_hash": stage1.compute_training_config_hash(config),
        "base_revision": source["base_revision"],
        "tokenizer_revision": source["tokenizer_revision"],
        "parent_run_id": source["run_id"],
        "parent_ckpt_hash": source["ckpt_hash"],
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    enable_offline_mode()

    require(args.stage2_steps > 0, "--stage2-steps must be positive.")
    require(
        0 <= args.pilot_steps <= args.stage2_steps,
        "--pilot-steps must be between zero and --stage2-steps.",
    )
    require(
        args.mine_rows > 0
        and args.max_batch_retries >= 0
        and args.eval_bs >= 0
        and args.micro_bs >= 0
        and args.seed >= 0,
        "Invalid training, mining or retry configuration.",
    )
    require(
        args.ckpt_minutes >= 0.0 and math.isfinite(args.ckpt_minutes),
        "Invalid checkpoint interval.",
    )
    if args.micro_bs:
        require_pair_micro_bs(args.micro_bs)

    source_directory = args.stage1_adapter.resolve()
    source_manifest = read_json(source_directory / "reader_manifest.json")
    validate_reader_manifest(
        source_manifest,
        args.expected_partition_fingerprint,
        continuation_source=True,
    )
    source_hashes = verify_adapter_files(
        source_directory, source_manifest
    )

    manifest_path = (
        args.data_manifest
        if args.data_manifest is not None
        else args.cache_dir / "data_manifest.json"
    )
    pool, data_manifest = load_verified_open_pool(
        args.cache_dir,
        manifest_path,
        args.purified_parquet,
        source_manifest,
        args.expected_partition_fingerprint,
    )
    train = TrainingRows.from_pool(pool)

    require(
        HAS_TORCH and torch.cuda.is_available(),
        "Stage-2 training requires locally installed PyTorch and CUDA.",
    )
    device = torch.device("cuda:0")
    stage1.seed_everything_deterministic(args.seed, torch_mod=torch)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
    automatic_micro = 8 if vram >= 35 else (4 if vram >= 20 else 2)
    micro_bs = args.micro_bs or automatic_micro
    eval_bs = args.eval_bs or (2 * automatic_micro)
    require_pair_micro_bs(micro_bs)

    target_steps = args.pilot_steps or args.stage2_steps
    stem = "stage_m_qwen3_8b_stage2_twin_swap"
    if args.pilot_steps:
        stem += f"_pilot{args.pilot_steps}"
    run_id = args.run_id.strip() or f"{stem}_s{args.seed}"

    identity = training_identity(
        args,
        source_manifest,
        source_hashes,
        data_manifest,
        run_id,
        micro_bs,
        eval_bs,
        use_bf16,
    )

    checkpoint_directory = args.ckpt_dir.resolve()
    if args.pilot_steps:
        checkpoint_directory = (
            checkpoint_directory / f"pilot_{args.pilot_steps}"
        )
    output_root = args.out_dir.resolve()
    final_directory = output_root / f"{stem}_adapter"

    require(
        final_directory != source_directory
        and source_directory not in final_directory.parents
        and source_directory != checkpoint_directory
        and source_directory not in checkpoint_directory.parents,
        "Stage-2 output and checkpoints must be separate from Stage-1.",
    )
    require(
        not final_directory.exists(),
        f"Deployment already exists at {final_directory}.",
    )
    output_root.mkdir(parents=True, exist_ok=True)

    checkpoints = AtomicCheckpoints(checkpoint_directory, identity)
    print(
        f"[Stage-2] Verified partition "
        f"{data_manifest['partition_fingerprint']}, "
        f"train={len(train.labels):,}, "
        f"target={target_steps}, micro_bs={micro_bs}.",
        flush=True,
    )

    model, tokenizer, initial_key_stats = load_reader(
        source_directory,
        source_manifest,
        device,
        amp_dtype,
        training=True,
    )

    stage1.seed_everything_deterministic(args.seed, torch_mod=torch)
    torch.cuda.reset_peak_memory_stats(device)

    worker = GPUWorker(
        model,
        tokenizer,
        train,
        device,
        amp_dtype,
        micro_bs,
        eval_bs,
        args.stage2_steps,
        args.mine_rows,
        args.seed,
    )
    try:
        completed = run_committed_steps(
            worker,
            checkpoints,
            target_steps,
            args.ckpt_minutes,
            args.max_batch_retries,
        )
        stats = {
            **worker.stats,
            "final_micro_bs": int(worker.micro_bs),
            "pair_probabilities": worker.probabilities.tolist(),
            "stage1_key_verification": initial_key_stats,
        }
    finally:
        # P0-R4. Release all optimizer, scheduler and scaler references
        # before starting feature extraction.
        worker.release_training_state()
        del worker
        release_cuda()

    del train
    del pool["train_texts"]
    del pool["train_y"]
    del pool["train_p"]
    pool.pop("train_gid", None)
    pool.pop("train_group_rows", None)
    gc.collect()

    with tempfile.TemporaryDirectory(
        prefix=f".{stem}_",
        dir=output_root,
    ) as temporary:
        staging = Path(temporary) / "adapter"

        probe_texts, reference, reference_predictions, summary = (
            prepare_deployment(
                staging,
                model,
                tokenizer,
                source_manifest,
                data_manifest,
                identity,
                pool,
                device,
                amp_dtype,
                eval_bs,
                completed,
                args.pilot_steps,
                stats,
            )
        )

        # P0-R4. The training model and every optimizer owner have left
        # scope before the fresh interpreter constructs the reload model.
        del model, tokenizer, pool
        release_cuda()

        parity = run_fresh_reload(
            staging,
            args.expected_partition_fingerprint,
            probe_texts,
            reference,
            reference_predictions,
            eval_bs,
            use_bf16,
            args.seed,
        )
        summary["reload_parity"] = parity
        summary["reload_raw_text_max_diff"] = parity["max_abs_diff"]
        summary["reload_raw_text_min_cos_sim"] = parity["min_row_cosine"]
        atomic_json(staging / "training_summary.json", summary)

        require(
            not final_directory.exists(),
            "Deployment destination appeared during training.",
        )
        os.replace(staging, final_directory)
        sync_directory(output_root)

    print(
        f"[Stage-2] Published {final_directory}\n"
        f"Committed steps={completed}, "
        f"validation BA={summary['val_multiview_ens_ba_pct']:.3f}%, "
        f"neural P28 weight={summary['neural_p28_weight']:.6f}, "
        f"reload max_abs_diff={parity['max_abs_diff']:.8g}, "
        f"min_row_cosine={parity['min_row_cosine']:.8f}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
