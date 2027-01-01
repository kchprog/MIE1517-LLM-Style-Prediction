#!/usr/bin/env python3
"""
Fast CPU-only regression tests for Stage-M Stage-2 twin-swap continuation.

Run with
    python3 -B scripts/test_stage_m_qwen3_8b_stage2_twin_swap.py

Dependencies are Python, NumPy and SciPy, matching the shared Stage-1
module. The standalone test entry point suppresses the optional PyTorch
import so that installed GPU libraries do not add startup latency.

Verification note
-----------------
The repository and shared interfaces were inspected read-only. Independent
numerical checks covered probability capping, pair alignment and gradient
directions. Local PowerShell execution was blocked by an approval-request
failure, so this Python suite, its five-second runtime target and the CUDA
training/reload path have not been executed in the originating session.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import math
import pickle
import symtable
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_FILE = SCRIPT_DIR / "colab_stage_m_qwen3_8b_stage2_twin_swap.py"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Avoid importing a large optional framework for the CPU regression suite.
# Leave any already-loaded framework and repository modules undisturbed.
if "torch" not in sys.modules:
    with mock.patch.dict(sys.modules, {"torch": None}):
        import colab_stage_m_qwen3_8b_stage2_twin_swap as twin
else:
    import colab_stage_m_qwen3_8b_stage2_twin_swap as twin


FP = "5a96f3ef77b1ee78"
OTHER_FP = "0123456789abcdef"


def make_training_pool(n_prompts: int = 32) -> Dict[str, Any]:
    labels = np.tile(np.arange(18, dtype=np.int64), n_prompts)
    prompts = np.repeat(
        np.asarray(
            [f"sgd-prompt-{index}" for index in range(n_prompts)],
            dtype=object,
        ),
        18,
    )
    return {
        "train_texts": [
            f"natural training passage {row}" for row in range(len(labels))
        ],
        "train_y": labels,
        "train_p": prompts,
        "head_fit_texts": ["calibration-only"],
        "head_fit_y": np.asarray([3], dtype=np.int64),
        "head_fit_p": np.asarray(["held-calibration"], dtype=object),
        "val_texts": ["validation-only"],
        "val_y": np.asarray([12], dtype=np.int64),
        "val_p": np.asarray(["held-validation"], dtype=object),
    }


class GuardedTrainingPool(dict):
    """Fail immediately if the training sampler reads a held-out field."""

    def __init__(self, source: Dict[str, Any]) -> None:
        super().__init__(source)
        self.accesses: List[str] = []

    def __getitem__(self, key: str) -> Any:
        if key not in {"train_texts", "train_y", "train_p"}:
            raise AssertionError(f"Forbidden training input {key}")
        self.accesses.append(key)
        return super().__getitem__(key)


class RecordingRNG:
    """Capture the exact two branches of the pair-type mixture."""

    def __init__(self) -> None:
        self.calls: List[Any] = []

    def integers(self, low: int, high: int, size: int) -> np.ndarray:
        self.calls.append(("uniform", low, high, size))
        return np.asarray([0, 1, 2, 3], dtype=np.int64)

    def choice(
        self,
        count: int,
        size: int,
        replace: bool,
        p: np.ndarray,
    ) -> np.ndarray:
        self.calls.append(("weighted", count, size, replace, p.copy()))
        return np.asarray([24, 25, 26, 27], dtype=np.int64)


def independent_softplus(value: float) -> float:
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def independent_objective(
    unary: np.ndarray,
    pair_logits: np.ndarray,
    labels: np.ndarray,
    natural_count: int,
) -> float:
    """Scalar reference independent of the vectorized production algebra."""
    ce_terms = []
    swap_terms = []
    pair_terms = []

    for row_number, label_value in enumerate(labels):
        logits = unary[row_number]
        maximum = float(max(logits))
        log_partition = maximum + math.log(
            sum(math.exp(float(element) - maximum) for element in logits)
        )
        target_logit = (
            0.985 * float(logits[int(label_value)])
            + 0.015 * sum(map(float, logits)) / 18.0
        )
        ce_terms.append(log_partition - target_logit)

    for left in range(natural_count, len(labels), 2):
        right = left + 1
        a = int(labels[left])
        b = int(labels[right])
        kp = twin.INTRA_28_PAIRS.index((min(a, b), max(a, b)))
        sign = 1.0 if a < b else -1.0

        gap = 0.5 * (
            float(unary[left, a] - unary[left, b])
            + float(unary[right, b] - unary[right, a])
        )
        swap_terms.append(independent_softplus(0.5 - gap))

        first = float(pair_logits[left, kp])
        second = float(pair_logits[right, kp])
        signed_margin = independent_softplus(
            0.5 - sign * (first - second)
        )
        unary_bce = 0.5 * (
            independent_softplus(-sign * first)
            + independent_softplus(sign * second)
        )
        pair_terms.append(signed_margin + unary_bce)

    return (
        0.80 * sum(ce_terms) / len(ce_terms)
        + 0.10 * sum(swap_terms) / len(swap_terms)
        + 0.10 * sum(pair_terms) / len(pair_terms)
    )


def two_row_objective(
    unary: np.ndarray,
    pair_logits: np.ndarray,
    labels: np.ndarray,
) -> float:
    losses = twin.numpy_loss_sums(
        unary, pair_logits, labels, paired=True
    )
    return float(twin.weighted_loss(*losses, row_count=2, pair_count=1))


def numeric_derivative(
    unary: np.ndarray,
    pair_logits: np.ndarray,
    labels: np.ndarray,
    target: str,
    row: int,
    column: int,
) -> float:
    table = unary if target == "unary" else pair_logits
    original = float(table[row, column])
    eps = 1e-6
    try:
        table[row, column] = original + eps
        positive = two_row_objective(unary, pair_logits, labels)
        table[row, column] = original - eps
        negative = two_row_objective(unary, pair_logits, labels)
    finally:
        table[row, column] = original
    return (positive - negative) / (2.0 * eps)


def checkpoint_identity(fingerprint: str = FP) -> Dict[str, Any]:
    return {
        "run_id": "cpu-transaction-test",
        "dataset_fingerprint": "a" * 64,
        "partition_fingerprint": fingerprint,
        "training_config_hash": "b" * 64,
        "base_revision": "c" * 40,
        "tokenizer_revision": "d" * 40,
        "parent_run_id": "stage1-ce",
        "parent_ckpt_hash": "e" * 16,
    }


def cpu_dump(payload: Dict[str, Any], stream: Any) -> None:
    # The codec is used only with ephemeral data created by these tests.
    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)


def cpu_read(stream: Any) -> Dict[str, Any]:
    return pickle.load(stream)


def make_journal(
    directory: Path,
    fingerprint: str = FP,
) -> Any:
    return twin.AtomicCheckpoints(
        directory,
        checkpoint_identity(fingerprint),
        dump_fn=cpu_dump,
        read_fn=cpu_read,
    )


class ForcedInterruption(Exception):
    pass


class CPUWorker:
    """
    Deterministic transactional worker with nontrivial momentum, RNG,
    scheduler and scaler state. Uses the production sampler and step loop.
    """

    def __init__(
        self,
        seed: int = 12345,
        interrupt_at: Optional[int] = None,
        failures: Optional[Dict[int, List[str]]] = None,
        micro_bs: int = 8,
    ) -> None:
        self.train = twin.TrainingRows.from_pool(make_training_pool())
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.micro_bs = micro_bs
        self.interrupt_at = interrupt_at
        self.failures = copy.deepcopy(failures or {})
        self.parameters = np.asarray([0.125, -0.375], dtype=np.float64)
        self.momentum = np.zeros(2, dtype=np.float64)
        self.scheduler_step = 0
        self.scale = 4096.0
        self.history: List[int] = []
        self.presentations: List[Any] = []
        self.attempts: List[Any] = []
        self.probabilities = np.full(28, 1.0 / 28)
        self.initialized = False

    def initialize(self) -> None:
        confusion = np.zeros((18, 18), dtype=np.float64)
        for index, (left, right) in enumerate(twin.INTRA_28_PAIRS):
            confusion[left, right] = index + 1.0
            confusion[right, left] = (index % 5) + 0.25
        self.probabilities = twin.capped_confusion_probabilities(confusion)
        self.initialized = True

    def capture_rng(self) -> Dict[str, Any]:
        return {"generator": copy.deepcopy(self.rng.bit_generator.state)}

    def restore_rng(self, state: Dict[str, Any]) -> None:
        self.rng.bit_generator.state = copy.deepcopy(state["generator"])

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "micro_bs": self.micro_bs,
            "rng_state": self.capture_rng(),
            "model": {
                "parameters": self.parameters.copy(),
                "history": list(self.history),
                "presentations": copy.deepcopy(self.presentations),
            },
            "opt": {"momentum": self.momentum.copy()},
            "sched": {"last_epoch": self.scheduler_step},
            "scaler": {"scale": self.scale},
            "pair_probabilities": self.probabilities.tolist(),
        }

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        self.step = int(payload["step"])
        self.micro_bs = int(payload["micro_bs"])
        self.parameters = payload["model"]["parameters"].copy()
        self.momentum = payload["opt"]["momentum"].copy()
        self.scheduler_step = int(payload["sched"]["last_epoch"])
        self.scale = float(payload["scaler"]["scale"])
        self.history = list(payload["model"]["history"])
        self.presentations = copy.deepcopy(
            payload["model"]["presentations"]
        )
        self.probabilities = np.asarray(
            payload["pair_probabilities"], dtype=np.float64
        )
        self.restore_rng(payload["rng_state"])
        self.initialized = True

    def try_step(self) -> Optional[str]:
        if not self.initialized:
            raise AssertionError("Worker was not initialized.")

        batch = twin.build_stage2_batch(
            self.train, self.rng, self.probabilities
        )
        lengths = self.rng.integers(1, 321, size=64)
        chunks = twin.build_microbatches(lengths, self.micro_bs)
        noise = self.rng.normal(size=2)

        self.attempts.append((
            self.step,
            self.micro_bs,
            tuple(map(int, batch)),
            tuple(map(int, lengths)),
        ))

        if self.interrupt_at == self.step:
            raise ForcedInterruption("Forced interruption before commit.")

        current_failures = self.failures.get(self.step, [])
        if current_failures:
            failure = current_failures.pop(0)
            if failure in ("overflow", "nonfinite"):
                self.scale *= 0.5
            return failure

        logical_count = sum(len(positions) for positions, _ in chunks)
        if logical_count != 64:
            raise AssertionError("Incorrect effective batch size.")

        gradient = np.asarray(
            [
                float(np.mean(batch)) / 1000.0,
                float(np.mean(lengths)) / 1000.0,
            ],
            dtype=np.float64,
        )
        gradient += 0.01 * noise
        self.momentum = 0.90 * self.momentum + gradient
        lr = 0.01 / (1.0 + 0.1 * self.scheduler_step)
        self.parameters -= lr * self.momentum
        self.scheduler_step += 1
        self.history.append(self.step)
        self.presentations.append((
            tuple(map(int, batch)),
            tuple(map(int, lengths)),
        ))
        return None


def execute_cpu_worker(
    worker: CPUWorker,
    journal: Any,
    steps: int,
    retries: int = 4,
) -> int:
    with redirect_stdout(io.StringIO()):
        return twin.run_committed_steps(
            worker,
            journal,
            target_steps=steps,
            checkpoint_minutes=0.0,
            max_batch_retries=retries,
        )


def nested_shadowing_hazards(source: str) -> List[str]:
    """
    Inspect closure scopes and comprehension scopes.

    Reject local bindings that shadow an enclosing function's locals.
    Module namespace imports and class attribute namespaces are excluded.
    """
    root = symtable.symtable(source, str(SOURCE_FILE), "exec")
    problems: List[str] = []
    pending = [(root, frozenset())]

    while pending:
        table, ancestors = pending.pop()
        is_function = table.get_type() == "function"
        local_names = set()

        if is_function:
            for symbol in table.get_symbols():
                name = symbol.get_name()
                if symbol.is_local() and symbol.is_free():
                    problems.append(f"{table.get_name()}:{name}:local/free")
                if symbol.is_local() and not name.startswith("."):
                    local_names.add(name)

            for name in sorted(local_names.intersection(ancestors)):
                problems.append(f"{table.get_name()}:{name}:shadow")

        inherited = ancestors.union(local_names)
        for child in table.get_children():
            pending.append((child, inherited))

    return sorted(problems)


class SamplingTests(unittest.TestCase):
    def test_default_recipe_and_shared_contract(self) -> None:
        args = twin.build_arg_parser().parse_args([])
        self.assertEqual(args.stage2_steps, 761)
        self.assertEqual(args.pilot_steps, 0)
        self.assertEqual(args.ckpt_minutes, 20.0)
        self.assertTrue(args.offline_only)
        self.assertEqual(args.expected_partition_fingerprint, FP)
        self.assertEqual(twin.LR_LORA, 1.5e-5)
        self.assertEqual(twin.LR_HEAD, 5e-5)
        self.assertEqual(twin.MAX_TRAIN_LEN, 320)
        self.assertEqual(twin.MAX_EVAL_LEN, 384)
        self.assertEqual(twin.MAX_ZWHITE_DIM, 384)
        self.assertEqual(twin.NATURAL_ROWS, 48)
        self.assertEqual(twin.PAIRS_PER_STEP, 8)
        self.assertEqual(twin.EFFECTIVE_BATCH_SIZE, 64)
        self.assertEqual(len(twin.VIEW_NAMES), 12)
        self.assertEqual(len(twin.INTRA_28_PAIRS), 28)
        self.assertEqual(twin.CLADE1_SET, frozenset((0, 9, 10, 16)))
        self.assertEqual(
            twin.INTRA_28_PAIRS,
            twin.stage1.INTRA_28_PAIRS,
        )
        self.assertTrue(
            all(a < b and 17 not in (a, b) for a, b in twin.INTRA_28_PAIRS)
        )

    def test_exact_symmetric_confusion_exponent(self) -> None:
        confusion = np.zeros((18, 18), dtype=np.float64)
        expected = []
        for index, (a, b) in enumerate(twin.INTRA_28_PAIRS):
            forward = 1.0 + index % 4
            reverse = 1.0 + index % 3
            confusion[a, b] = forward
            confusion[b, a] = reverse
            expected.append((forward + reverse) ** 1.25)

        expected = np.asarray(expected, dtype=np.float64)
        expected /= expected.sum()
        self.assertLess(float(expected.max()), 4.0 / 28)

        actual = twin.capped_confusion_probabilities(confusion)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(
            actual,
            twin.capped_confusion_probabilities(confusion.T),
            rtol=1e-13,
            atol=1e-15,
        )

    def test_cap_redistribution_and_sparse_confusion(self) -> None:
        confusion = np.zeros((18, 18), dtype=np.float64)
        a, b = twin.INTRA_28_PAIRS[0]
        confusion[a, b] = 1e12

        probabilities = twin.capped_confusion_probabilities(confusion)
        self.assertAlmostEqual(float(probabilities[0]), 4.0 / 28, places=14)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=14)
        self.assertLessEqual(float(probabilities.max()), 4.0 / 28 + 1e-14)
        np.testing.assert_allclose(
            probabilities[1:],
            np.full(27, (1.0 - 4.0 / 28) / 27),
            atol=1e-15,
        )

        for index, (left, right) in enumerate(twin.INTRA_28_PAIRS):
            confusion[left, right] = 1e10 if index < 3 else index + 1
        clipped = twin.capped_confusion_probabilities(confusion)
        self.assertAlmostEqual(float(clipped.sum()), 1.0, places=14)
        self.assertLessEqual(float(clipped.max()), 4.0 / 28 + 1e-14)
        np.testing.assert_allclose(
            clipped[:3], np.full(3, 4.0 / 28), atol=1e-14
        )

        zeros = twin.capped_confusion_probabilities(np.zeros((18, 18)))
        np.testing.assert_allclose(zeros, np.full(28, 1.0 / 28))

        for invalid in (-1.0, np.nan, np.inf):
            bad = confusion.copy()
            bad[a, b] = invalid
            with self.assertRaises(RuntimeError):
                twin.capped_confusion_probabilities(bad)

    def test_exact_four_uniform_four_weighted_draws(self) -> None:
        recorder = RecordingRNG()
        probabilities = np.arange(1, 29, dtype=np.float64)
        probabilities /= probabilities.sum()

        slots = twin.draw_pair_slots(recorder, probabilities)
        np.testing.assert_array_equal(
            slots, np.asarray([0, 1, 2, 3, 24, 25, 26, 27])
        )
        self.assertEqual(len(recorder.calls), 2)
        self.assertEqual(recorder.calls[0], ("uniform", 0, 28, 4))
        self.assertEqual(recorder.calls[1][:4], ("weighted", 28, 4, True))
        np.testing.assert_array_equal(recorder.calls[1][4], probabilities)

    def test_training_only_data_boundary_and_mining(self) -> None:
        guarded = GuardedTrainingPool(make_training_pool())
        train = twin.TrainingRows.from_pool(guarded)
        self.assertEqual(
            set(guarded.accesses), {"train_texts", "train_y", "train_p"}
        )
        self.assertTrue(all(len(bucket) == 32 for bucket in train.buckets))

        class FakeModel:
            def eval(self) -> None:
                pass

            def train(self) -> None:
                pass

        observed = []

        def fake_extract(
            unused_model: Any,
            unused_tokenizer: Any,
            texts: List[str],
            unused_device: Any,
            unused_dtype: Any,
            unused_batch_size: int,
        ) -> Any:
            observed.extend(texts)
            count = len(texts)
            logits = np.zeros((count, 18), dtype=np.float32)
            logits[:, 9] = 2.0
            return (
                logits,
                np.zeros((count, 28), dtype=np.float32),
                [],
                np.ones(count, dtype=np.int32),
            )

        with mock.patch.object(twin, "extract_reader", side_effect=fake_extract):
            with mock.patch.object(twin, "release_cuda"):
                confusion = twin.estimate_training_confusion(
                    train, FakeModel(), None, None, None, 4, 128, 123
                )

        self.assertEqual(len(observed), 128)
        self.assertEqual(len(set(observed)), 128)
        self.assertTrue(set(observed).issubset(set(train.texts)))
        self.assertTrue(
            all(text.startswith("natural training passage") for text in observed)
        )
        self.assertEqual(confusion.shape, (18, 18))
        np.testing.assert_array_equal(np.diag(confusion), np.zeros(18))
        self.assertGreater(confusion.sum(), 0.0)

    def test_soft_confusion_reference(self) -> None:
        labels = np.asarray([0, 0, 1, 9], dtype=np.int64)
        logits = np.zeros((4, 18), dtype=np.float64)
        logits[0, 9] = math.log(3.0)
        actual = twin.soft_confusion_matrix(labels, logits)

        self.assertAlmostEqual(actual[0, 9], 3.0 / 20.0 + 1.0 / 18.0)
        self.assertAlmostEqual(actual[0, 1], 1.0 / 20.0 + 1.0 / 18.0)
        self.assertAlmostEqual(actual[1, 9], 1.0 / 18.0)
        self.assertEqual(actual[0, 0], 0.0)

    def test_duplicate_prompt_model_rejected(self) -> None:
        bad = make_training_pool()
        bad["train_y"][1] = bad["train_y"][0]
        with self.assertRaises(RuntimeError):
            twin.TrainingRows.from_pool(bad)


class MicrobatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = twin.TrainingRows.from_pool(make_training_pool())
        self.probabilities = np.full(28, 1.0 / 28)
        self.rng = np.random.default_rng(9931)

    def test_48_natural_8_intact_pairs(self) -> None:
        for _ in range(20):
            batch = twin.build_stage2_batch(
                self.train, self.rng, self.probabilities
            )
            self.assertEqual(batch.shape, (64,))
            self.assertEqual(len(np.unique(batch[:48])), 48)
            self.assertTrue(np.all(batch >= 0))
            self.assertTrue(np.all(batch < len(self.train.labels)))

            for left, right in batch[48:].reshape(8, 2):
                self.assertNotEqual(left, right)
                self.assertEqual(
                    self.train.prompts[left], self.train.prompts[right]
                )
                a = int(self.train.labels[left])
                b = int(self.train.labels[right])
                self.assertIn((min(a, b), max(a, b)), twin.INTRA_28_PAIRS)

    def test_no_split_pairs_with_adversarial_lengths(self) -> None:
        batch = twin.build_stage2_batch(
            self.train, self.rng, self.probabilities
        )
        lengths = self.rng.integers(1, 321, size=64)
        lengths[48::2] = np.asarray([1, 2, 3, 4, 5, 6, 7, 8])
        lengths[49::2] = np.asarray(
            [320, 260, 310, 240, 305, 250, 299, 220]
        )

        for micro_bs in (2, 4, 6, 8, 10, 16):
            with self.subTest(micro_bs=micro_bs):
                chunks = twin.build_microbatches(lengths, micro_bs)
                seen = []
                pair_numbers = []
                pair_maximums = []
                natural_seen = 0

                for positions, paired in chunks:
                    self.assertLessEqual(len(positions), micro_bs)
                    self.assertGreater(len(positions), 0)
                    seen.extend(positions.tolist())

                    if not paired:
                        self.assertTrue(np.all(positions < 48))
                        natural_seen += len(positions)
                        continue

                    self.assertEqual(len(positions) % 2, 0)
                    self.assertTrue(np.all(positions >= 48))

                    for first, second in positions.reshape(-1, 2):
                        self.assertEqual((first - 48) % 2, 0)
                        self.assertEqual(second, first + 1)
                        pair_numbers.append(int((first - 48) // 2))
                        pair_maximums.append(
                            int(max(lengths[first], lengths[second]))
                        )
                        self.assertEqual(
                            self.train.prompts[batch[first]],
                            self.train.prompts[batch[second]],
                        )

                self.assertEqual(sorted(seen), list(range(64)))
                self.assertEqual(natural_seen, 48)
                self.assertEqual(sorted(pair_numbers), list(range(8)))
                self.assertEqual(pair_maximums, sorted(pair_maximums))

    def test_even_oom_halving_and_minimum(self) -> None:
        self.assertEqual(twin.halve_pair_micro_bs(16), 8)
        self.assertEqual(twin.halve_pair_micro_bs(8), 4)
        self.assertEqual(twin.halve_pair_micro_bs(6), 2)
        self.assertEqual(twin.halve_pair_micro_bs(4), 2)

        with self.assertRaises(RuntimeError):
            twin.halve_pair_micro_bs(2)

        for invalid in (0, 1, 3, 5, -2):
            with self.subTest(invalid=invalid):
                with self.assertRaises(RuntimeError):
                    twin.build_microbatches(np.ones(64), invalid)


class LossTests(unittest.TestCase):
    def test_exact_loss_and_microbatch_invariance(self) -> None:
        rng = np.random.default_rng(202607)
        train = twin.TrainingRows.from_pool(make_training_pool())
        batch = twin.build_stage2_batch(
            train, rng, np.full(28, 1.0 / 28)
        )
        labels = train.labels[batch]
        unary = rng.normal(size=(64, 18))
        pair_logits = rng.normal(size=(64, 28))
        lengths = rng.integers(1, 321, size=64)

        reference = independent_objective(
            unary, pair_logits, labels, natural_count=48
        )

        for micro_bs in (2, 4, 6, 8, 16):
            with self.subTest(micro_bs=micro_bs):
                total = 0.0
                for positions, paired in twin.build_microbatches(
                    lengths, micro_bs
                ):
                    terms = twin.numpy_loss_sums(
                        unary[positions],
                        pair_logits[positions],
                        labels[positions],
                        paired=paired,
                    )
                    total += twin.weighted_loss(*terms)

                self.assertAlmostEqual(total, reference, places=12)

    def test_known_two_row_numeric_reference(self) -> None:
        a, b = twin.INTRA_28_PAIRS[0]
        labels = np.asarray([a, b], dtype=np.int64)
        unary = np.zeros((2, 18), dtype=np.float64)
        pair = np.zeros((2, 28), dtype=np.float64)
        unary[0, a], unary[0, b] = 0.1, 0.5
        unary[1, a], unary[1, b] = 0.7, -0.1
        pair[0, 0], pair[1, 0] = -0.4, 0.9

        actual = two_row_objective(unary, pair, labels)
        self.assertAlmostEqual(actual, 2.7899582928980045, places=12)
        self.assertAlmostEqual(
            actual, independent_objective(unary, pair, labels, 0), places=12
        )

    def test_forward_and_reverse_pair_gradient_signs(self) -> None:
        for kp in (0, 5, 12, 19, 27):
            a, b = twin.INTRA_28_PAIRS[kp]
            for first, second in ((a, b), (b, a)):
                with self.subTest(kp=kp, orientation=(first, second)):
                    labels = np.asarray([first, second], dtype=np.int64)
                    unary = np.zeros((2, 18), dtype=np.float64)
                    pair = np.zeros((2, 28), dtype=np.float64)

                    gradient_true_left = numeric_derivative(
                        unary, pair, labels, "unary", 0, first
                    )
                    gradient_other_left = numeric_derivative(
                        unary, pair, labels, "unary", 0, second
                    )
                    gradient_true_right = numeric_derivative(
                        unary, pair, labels, "unary", 1, second
                    )
                    gradient_other_right = numeric_derivative(
                        unary, pair, labels, "unary", 1, first
                    )
                    gradient_pair_left = numeric_derivative(
                        unary, pair, labels, "pair", 0, kp
                    )
                    gradient_pair_right = numeric_derivative(
                        unary, pair, labels, "pair", 1, kp
                    )

                    self.assertLess(gradient_true_left, 0.0)
                    self.assertLess(gradient_true_right, 0.0)
                    self.assertGreater(gradient_other_left, 0.0)
                    self.assertGreater(gradient_other_right, 0.0)

                    sign = 1.0 if first < second else -1.0
                    self.assertLess(sign * gradient_pair_left, 0.0)
                    self.assertGreater(sign * gradient_pair_right, 0.0)

                    expected_pair_gradient = (
                        -0.10
                        * sign
                        * (1.0 / (1.0 + math.exp(-0.5)) + 0.25)
                    )
                    self.assertAlmostEqual(
                        gradient_pair_left, expected_pair_gradient, places=8
                    )
                    self.assertAlmostEqual(
                        gradient_pair_left, -gradient_pair_right, places=8
                    )

                    unrelated = (kp + 1) % 28
                    self.assertAlmostEqual(
                        numeric_derivative(
                            unary, pair, labels, "pair", 0, unrelated
                        ),
                        0.0,
                        places=12,
                    )

                    before = two_row_objective(unary, pair, labels)
                    pair[0, kp] -= 0.1 * gradient_pair_left
                    pair[1, kp] -= 0.1 * gradient_pair_right
                    after = two_row_objective(unary, pair, labels)
                    self.assertLess(after, before)

    def test_swap_and_pair_orientation_invariance(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.asarray([0, 9, 7, 8, 13, 11], dtype=np.int64)
        unary = rng.normal(size=(6, 18))
        pair = rng.normal(size=(6, 28))
        reversed_rows = np.asarray([1, 0, 3, 2, 5, 4])

        original = twin.numpy_loss_sums(unary, pair, labels, True)
        reversed_terms = twin.numpy_loss_sums(
            unary[reversed_rows],
            pair[reversed_rows],
            labels[reversed_rows],
            True,
        )
        np.testing.assert_allclose(original, reversed_terms, atol=1e-14)

    def test_natural_rows_receive_ce_only(self) -> None:
        labels = np.asarray([0, 9, 17], dtype=np.int64)
        unary = np.zeros((3, 18))
        pair = np.full((3, 28), 1e6)
        ce, swap, p28 = twin.numpy_loss_sums(
            unary, pair, labels, paired=False
        )
        self.assertAlmostEqual(ce, 3.0 * math.log(18.0), places=13)
        self.assertEqual(swap, 0.0)
        self.assertEqual(p28, 0.0)

        with self.assertRaises(RuntimeError):
            twin.pair_slots_and_signs(np.asarray([0, 17]))
        with self.assertRaises(RuntimeError):
            twin.pair_slots_and_signs(np.asarray([0, 0]))
        with self.assertRaises(RuntimeError):
            twin.pair_slots_and_signs(np.asarray([0, 9, 10]))

    def test_extreme_logits_remain_finite(self) -> None:
        labels = np.asarray([0, 9])
        unary = np.full((2, 18), -1000.0)
        unary[0, 9] = 1000.0
        unary[1, 0] = 1000.0
        pair = np.zeros((2, 28))
        pair[0, 0], pair[1, 0] = -1000.0, 1000.0
        value = two_row_objective(unary, pair, labels)
        self.assertTrue(math.isfinite(value))
        self.assertGreater(value, 0.0)


class ManifestTests(unittest.TestCase):
    def test_partition_fingerprint_fail_closed(self) -> None:
        twin.check_partition_fingerprint({"partition_fingerprint": FP})
        twin.check_partition_fingerprint(
            {"partition_fingerprint": OTHER_FP}, OTHER_FP
        )

        for record in (
            {},
            {"partition_fingerprint": None},
            {"partition_fingerprint": ""},
            {"partition_fingerprint": OTHER_FP},
            {"partition_fingerprint": FP.upper()},
        ):
            with self.subTest(record=record):
                with self.assertRaisesRegex(
                    RuntimeError, "partition_fingerprint"
                ):
                    twin.check_partition_fingerprint(record)

        with self.assertRaises(RuntimeError):
            twin.check_partition_fingerprint(
                {"partition_fingerprint": ""}, ""
            )

    def test_recomputed_membership_and_dataset_are_pinned(self) -> None:
        source = make_training_pool()
        raw_texts = source["train_texts"]
        raw_labels = source["train_y"]
        raw_prompts = source["train_p"]

        partitions = twin.stage1.partition_open_pool_3way(
            raw_texts,
            raw_labels,
            raw_prompts,
            comp_texts_all_2699=(),
            seed=202607,
        )
        twin.verify_prompt_disjointness(partitions)

        with tempfile.TemporaryDirectory() as temporary:
            local_file = Path(temporary) / "purified.parquet"
            local_file.write_bytes(b"local immutable fixture")
            recomputed = twin.stage1.build_or_verify_data_manifest(
                manifest_path="",
                pool_pack=partitions,
                purified_parquet_path=str(local_file),
                partition_seed=202607,
            )
            pinned = copy.deepcopy(recomputed)
            reader = {
                "partition_fingerprint": pinned["partition_fingerprint"],
                "dataset_fingerprint": pinned["dataset_fingerprint"],
            }
            expected = pinned["partition_fingerprint"]

            twin.validate_data_manifest(
                pinned, recomputed, reader, expected
            )

            for field in (
                "dataset_fingerprint",
                "purified_parquet_sha256",
                "split_membership_hashes",
                "partition_row_counts",
                "class_counts",
                "unordered_pair_cooccurrence_153",
            ):
                with self.subTest(field=field):
                    damaged = copy.deepcopy(pinned)
                    damaged.pop(field)
                    with self.assertRaises(RuntimeError):
                        twin.validate_data_manifest(
                            damaged, recomputed, reader, expected
                        )

            changed = copy.deepcopy(recomputed)
            changed["split_membership_hashes"]["train"] = "0" * 16
            with self.assertRaises(RuntimeError):
                twin.validate_data_manifest(
                    pinned, changed, reader, expected
                )

            wrong_reader = dict(reader)
            wrong_reader["dataset_fingerprint"] = "f" * 64
            with self.assertRaises(RuntimeError):
                twin.validate_data_manifest(
                    pinned, recomputed, wrong_reader, expected
                )

            local_file.write_bytes(b"modified fixture")
            with self.assertRaises(RuntimeError):
                twin.resolve_purified_parquet(
                    Path(temporary),
                    local_file,
                    pinned["purified_parquet_sha256"],
                )

    def test_prompt_overlap_is_fatal(self) -> None:
        pool = make_training_pool()
        twin.verify_prompt_disjointness(pool)
        pool["val_p"][0] = pool["train_p"][0]
        with self.assertRaisesRegex(RuntimeError, "Prompt overlap"):
            twin.verify_prompt_disjointness(pool)


class CheckpointTests(unittest.TestCase):
    def assert_workers_equal(
        self, uninterrupted: CPUWorker, resumed: CPUWorker
    ) -> None:
        self.assertEqual(uninterrupted.step, resumed.step)
        self.assertEqual(uninterrupted.history, resumed.history)
        self.assertEqual(uninterrupted.presentations, resumed.presentations)
        self.assertEqual(uninterrupted.scheduler_step, resumed.scheduler_step)
        self.assertEqual(uninterrupted.scale, resumed.scale)
        self.assertEqual(uninterrupted.micro_bs, resumed.micro_bs)
        self.assertEqual(uninterrupted.capture_rng(), resumed.capture_rng())
        np.testing.assert_array_equal(
            uninterrupted.parameters, resumed.parameters
        )
        np.testing.assert_array_equal(
            uninterrupted.momentum, resumed.momentum
        )
        np.testing.assert_array_equal(
            uninterrupted.probabilities, resumed.probabilities
        )

    def test_two_generations_forced_interruption_resume_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = CPUWorker(seed=929)
            execute_cpu_worker(baseline, make_journal(root / "baseline"), 7)

            interrupted = CPUWorker(seed=929, interrupt_at=3)
            recovery = root / "recovery"
            with self.assertRaises(ForcedInterruption):
                execute_cpu_worker(interrupted, make_journal(recovery), 7)

            self.assertTrue((recovery / "gen0.pt").is_file())
            self.assertTrue((recovery / "gen1.pt").is_file())
            self.assertTrue((recovery / "latest.json").is_file())
            self.assertFalse(list(recovery.glob("*.tmp")))

            pointer = json.loads(
                (recovery / "latest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [entry["step"] for entry in pointer["generations"]],
                [3, 2],
            )

            resumed = CPUWorker(seed=111111)
            completed = execute_cpu_worker(
                resumed, make_journal(recovery), 7
            )
            self.assertEqual(completed, 7)
            self.assertEqual(resumed.history, list(range(7)))
            self.assertEqual(resumed.scheduler_step, 7)
            self.assert_workers_equal(baseline, resumed)

    def test_corrupt_active_generation_falls_back_without_skips(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = CPUWorker(seed=881)
            execute_cpu_worker(baseline, make_journal(root / "baseline"), 6)

            recovery = root / "recovery"
            first = CPUWorker(seed=881)
            execute_cpu_worker(first, make_journal(recovery), 4)

            pointer = twin.read_json(recovery / "latest.json")
            active = pointer["generations"][0]["generation"]
            (recovery / f"gen{active}.pt").write_bytes(b"truncated")

            restored = make_journal(recovery).restore()
            self.assertEqual(restored["step"], 3)

            resumed = CPUWorker(seed=0)
            execute_cpu_worker(resumed, make_journal(recovery), 6)
            self.assert_workers_equal(baseline, resumed)
            self.assertEqual(resumed.history, list(range(6)))

    def test_mismatch_never_falls_back_to_another_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = CPUWorker()
            execute_cpu_worker(worker, make_journal(root), 3)

            with self.assertRaisesRegex(
                RuntimeError, "partition_fingerprint"
            ):
                make_journal(root, OTHER_FP).restore()

            other_identity = checkpoint_identity()
            other_identity["training_config_hash"] = "9" * 64
            incompatible = twin.AtomicCheckpoints(
                root,
                other_identity,
                dump_fn=cpu_dump,
                read_fn=cpu_read,
            )
            with self.assertRaisesRegex(
                RuntimeError, "training_config_hash"
            ):
                incompatible.restore()

            # Simulate an internally valid but incompatible generation.
            # An older compatible generation must not hide this mismatch.
            pointer = twin.read_json(root / "latest.json")
            active = pointer["generations"][0]
            path = root / f"gen{active['generation']}.pt"
            with path.open("rb") as stream:
                payload = cpu_read(stream)
            payload["partition_fingerprint"] = OTHER_FP
            with path.open("wb") as stream:
                cpu_dump(payload, stream)
            active["sha256"] = twin.stage1.compute_file_sha256(str(path))
            twin.atomic_json(root / "latest.json", pointer)

            with self.assertRaisesRegex(
                RuntimeError, "partition_fingerprint"
            ):
                make_journal(root).restore()

    def test_interruption_before_pointer_commit_preserves_old_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = make_journal(root)
            worker = CPUWorker(seed=94)
            execute_cpu_worker(worker, journal, 2)

            self.assertIsNone(worker.try_step())
            worker.step += 1

            with mock.patch.object(
                twin,
                "atomic_json",
                side_effect=ForcedInterruption("pointer write interrupted"),
            ):
                with self.assertRaises(ForcedInterruption):
                    journal.save(worker.state_dict())

            previous = make_journal(root).restore()
            self.assertEqual(previous["step"], 2)
            self.assertEqual(previous["model"]["history"], [0, 1])

    def test_oom_halves_replays_and_commits_exactly_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = CPUWorker(
                seed=771,
                failures={0: ["oom", "oom"]},
                micro_bs=8,
            )
            execute_cpu_worker(worker, make_journal(root / "retry"), 3)
            self.assertEqual(worker.history, [0, 1, 2])
            self.assertEqual(worker.scheduler_step, 3)
            self.assertEqual(worker.micro_bs, 2)
            self.assertEqual(
                [entry[1] for entry in worker.attempts[:3]], [8, 4, 2]
            )
            self.assertEqual(
                worker.attempts[0][2:], worker.attempts[1][2:]
            )
            self.assertEqual(
                worker.attempts[1][2:], worker.attempts[2][2:]
            )

            baseline = CPUWorker(seed=771, micro_bs=2)
            execute_cpu_worker(
                baseline, make_journal(root / "baseline"), 3
            )
            self.assert_workers_equal(baseline, worker)

    def test_oom_at_two_is_a_hard_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = CPUWorker(
                failures={1: ["oom"]},
                micro_bs=2,
            )
            with self.assertRaisesRegex(
                RuntimeError, "uncommitted step 2"
            ):
                execute_cpu_worker(worker, make_journal(root), 3)

            payload = make_journal(root).restore()
            self.assertEqual(payload["step"], 1)
            self.assertEqual(payload["micro_bs"], 2)
            self.assertEqual(payload["model"]["history"], [0])
            self.assertEqual(payload["sched"]["last_epoch"], 1)

            resumed = CPUWorker(seed=999, micro_bs=2)
            execute_cpu_worker(resumed, make_journal(root), 3)
            self.assertEqual(resumed.history, [0, 1, 2])
            self.assertEqual(
                worker.attempts[-1][2:], resumed.attempts[0][2:]
            )

    def test_nonfinite_retry_exhaustion_preserves_pending_step(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = CPUWorker(
                failures={1: ["nonfinite", "overflow", "nonfinite"]},
            )

            with self.assertRaisesRegex(RuntimeError, "retry exhaustion"):
                execute_cpu_worker(
                    worker, make_journal(root), 4, retries=2
                )

            self.assertEqual(worker.history, [0])
            self.assertEqual(worker.scheduler_step, 1)
            payload = make_journal(root).restore()
            self.assertEqual(payload["step"], 1)
            self.assertEqual(payload["sched"]["last_epoch"], 1)
            self.assertEqual(payload["scaler"]["scale"], 512.0)

            resumed = CPUWorker(seed=1337)
            execute_cpu_worker(resumed, make_journal(root), 4)
            self.assertEqual(resumed.history, [0, 1, 2, 3])
            self.assertEqual(
                worker.attempts[-1][2:], resumed.attempts[0][2:]
            )

    def test_all_corrupt_generations_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            execute_cpu_worker(CPUWorker(), make_journal(root), 2)
            (root / "gen0.pt").write_bytes(b"damaged-0")
            (root / "gen1.pt").write_bytes(b"damaged-1")
            with self.assertRaisesRegex(
                RuntimeError, "No intact committed"
            ):
                make_journal(root).restore()


class ReloadParityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.reference = (
            rng.normal(size=(4, 18)).astype(np.float32),
            rng.normal(size=(4, 28)).astype(np.float32),
            [
                rng.normal(size=(4, 12)).astype(np.float32)
                for _ in range(12)
            ],
            np.asarray([30, 90, 350, 500]),
        )
        self.predictions = {
            "logits_ens": rng.normal(size=(4, 18)).astype(np.float32),
            "P_pairs28_ens": rng.normal(size=(4, 28)).astype(np.float32),
            "Z_white": rng.normal(size=(4, 384)).astype(np.float32),
        }

    def test_all_twelve_views_and_outputs_are_verified(self) -> None:
        report = twin.verify_reload_outputs(
            copy.deepcopy(self.reference),
            copy.deepcopy(self.predictions),
            self.reference,
            self.predictions,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["per_view"]), 12)
        self.assertEqual(report["max_abs_diff"], 0.0)
        self.assertGreater(report["min_row_cosine"], 0.999)

        for view_index in range(12):
            with self.subTest(view=view_index):
                damaged = copy.deepcopy(self.reference)
                damaged[2][view_index][0, 0] += 0.001
                with self.assertRaises(RuntimeError):
                    twin.verify_reload_outputs(
                        damaged,
                        self.predictions,
                        self.reference,
                        self.predictions,
                    )

        for key in ("logits_ens", "P_pairs28_ens", "Z_white"):
            with self.subTest(output=key):
                damaged_predictions = copy.deepcopy(self.predictions)
                damaged_predictions[key][1, 0] += 0.001
                with self.assertRaises(RuntimeError):
                    twin.verify_reload_outputs(
                        self.reference,
                        damaged_predictions,
                        self.reference,
                        self.predictions,
                    )

        for raw_index in (0, 1):
            damaged_raw = copy.deepcopy(self.reference)
            damaged_raw[raw_index][0, 0] += 0.001
            with self.assertRaises(RuntimeError):
                twin.verify_reload_outputs(
                    damaged_raw,
                    self.predictions,
                    self.reference,
                    self.predictions,
                )

    def test_minimum_cosine_gate_is_independent_of_absolute_error(self) -> None:
        reference = np.full((4, 12), 1e-6, dtype=np.float64)
        altered = reference.copy()
        altered[2] *= -1.0
        report = twin.stage1.compute_strict_reload_parity_metrics(
            altered, reference
        )
        self.assertLess(report["max_abs_diff"], 1e-4)
        self.assertLess(report["min_row_cosine"], 0.999)
        self.assertFalse(report["passed"])

    def test_neural_blend_objective_rewards_correct_orientation(self) -> None:
        analytical = np.zeros((40, 2), dtype=np.float64)
        correct = np.tile(np.asarray([2.0, -2.0]), (40, 1))
        reversed_scores = -correct
        good = twin.p28_calibration_objective(
            0.55, analytical, correct
        )
        bad = twin.p28_calibration_objective(
            0.55, analytical, reversed_scores
        )
        self.assertLess(good, bad)


class StaticAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SOURCE_FILE.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(SOURCE_FILE))

    def test_literal_offline_flags_on_every_pretrained_call(self) -> None:
        calls = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
        ]
        self.assertGreaterEqual(len(calls), 3)

        for call in calls:
            with self.subTest(line=call.lineno):
                keywords = {
                    keyword.arg: keyword.value
                    for keyword in call.keywords
                }
                self.assertIn("trust_remote_code", keywords)
                self.assertIn("local_files_only", keywords)

                trust = keywords["trust_remote_code"]
                local = keywords["local_files_only"]
                self.assertIsInstance(trust, ast.Constant)
                self.assertIsInstance(local, ast.Constant)
                self.assertIs(trust.value, False)
                self.assertIs(local.value, True)

    def test_no_forbidden_identifiers_or_network_bootstrap(self) -> None:
        forbidden_identifier = "te" + "20"
        identifiers = []

        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name):
                identifiers.append(node.id)
            elif isinstance(node, ast.arg):
                identifiers.append(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                identifiers.append(node.name)
            elif isinstance(node, ast.ClassDef):
                identifiers.append(node.name)
            elif isinstance(node, ast.Attribute):
                identifiers.append(node.attr)
            elif isinstance(node, ast.alias):
                identifiers.append(node.name)
                if node.asname:
                    identifiers.append(node.asname)

            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        {
                            "read_csv",
                            "dataset_download",
                            "snapshot_download",
                            "hf_hub_download",
                            "load_or_bootstrap_open_pool_270k",
                            "check_call",
                        },
                    )
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                lowered = node.value.lower()
                self.assertNotIn("train.csv", lowered)
                self.assertNotIn("pip install", lowered)

        self.assertFalse(
            [name for name in identifiers if forbidden_identifier in name.lower()]
        )
        self.assertNotIn("kagglehub", identifiers)

    def test_no_nested_function_shadowing(self) -> None:
        hazards = nested_shadowing_hazards(self.source)
        self.assertEqual(hazards, [], msg="\n".join(hazards))

    def test_shadowing_audit_detects_actual_hazard(self) -> None:
        broken = (
            "def outer(value):\n"
            "    counter = value\n"
            "    def inner():\n"
            "        counter = 3\n"
            "        return counter\n"
            "    return inner()\n"
        )
        hazards = nested_shadowing_hazards(broken)
        self.assertTrue(
            any("counter:shadow" in problem for problem in hazards)
        )

    def test_gradient_finiteness_and_optimizer_commit_order(self) -> None:
        source = self.source
        self.assertIn("torch.isfinite(grad_norm)", source)
        self.assertIn("self.scaler.unscale_(self.opt)", source)
        self.assertIn("self.scaler.step(self.opt)", source)
        self.assertIn("self.sched.step()", source)

        self.assertLess(
            source.index("self.scaler.unscale_(self.opt)"),
            source.index("torch.isfinite(grad_norm)"),
        )
        self.assertLess(
            source.index("torch.isfinite(grad_norm)"),
            source.index("self.scaler.step(self.opt)"),
        )
        self.assertLess(
            source.index("self.scaler.step(self.opt)"),
            source.index("self.sched.step()"),
        )

    def test_shared_helpers_and_reload_contract(self) -> None:
        attributes = {
            node.attr
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "stage1"
        }
        required = {
            "SORTED_18_MODELS",
            "INTRA_28_PAIRS",
            "CLADE1_SET",
            "partition_open_pool_3way",
            "build_or_verify_data_manifest",
            "CausalSelectiveHookReader",
            "maybe_byte_preserving_crop_70_10_10_10",
            "sample_long_token_window_65_35",
            "extract_causal_corpus_gpu",
            "fit_openpool_multiview_head_on_disjoint_partition",
            "predict_openpool_multiview_from_pack",
            "verify_and_load_head_and_adapter_keys",
            "align_causal_reader_inference_dtypes_",
            "compute_strict_reload_parity_metrics",
            "verify_all_reader_b_plus_reload_parities",
        }
        self.assertTrue(
            required.issubset(attributes),
            f"Missing shared helpers {sorted(required - attributes)}",
        )
        self.assertIn('mp.get_context("spawn")', self.source)
        self.assertIn("worker.release_training_state()", self.source)
        self.assertIn("del model, tokenizer, pool", self.source)
        self.assertIn("allow_pickle=False", self.source)
        self.assertIn("os.replace(", self.source)
        self.assertIn("weights_only=True", self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
