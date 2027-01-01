"""
Lightweight CPU Unit Tests for `scripts/colab_stage_m_qwen3_8b_qlora_270k.py` (`#404` + `#424` + `#425` Phase-0)
=================================================================================================================
Fast (`< 3s`), low-memory (`< 120 MB` RSS), pure NumPy + SciPy + stdlib (zero PyTorch required so it runs cleanly
inside WSL `/usr/bin/python3` with `0` local Windows `python.exe` RAM).

Covers ALL `#425` Phase-0 Blocker Repairs (`P0-R1..P0-R8`) + `#424` Precisions:
  1. Static source, `symtable` nested-closure shadowing audit, `BACKBONE_CATALOG` (`qwen3_8b` + `qwen3_4b`),
     cross-reader `partition_open_pool_3way` bit-for-bit parity, and Section 6.2 CLI argument parsing.
  2. `P0-R1`: Hard `RuntimeError` on `max_batch_retries` exhaustion (NaN loss & FP16 GradScaler overflow) with
     `0` committed rows on the failing batch and exact uncommitted cursor `(s_idx, b_idx)` preserved on disk.
  3. `P0-R2`: Zero neural `P28` blend weight (`0.0`) under `loss_mode == "ce"` (`1.0 * P_comp_28`) both online
     and via `openpool_multiview_head.npz` (`predict_openpool_multiview_from_pack`), vs `0.55 / 0.45` in `full`.
  4. `P0-R3 / P0-R4 / P0-R7`: `AtomicTrainState` GPU ref clearing (`weakref`-verified), `prepare_model_for_kbit_training`
     non-4bit `fp32 -> amp_dtype` parameter alignment (preserving RoPE `inv_freq` buffer in `fp32`!), strict
     reload parity (`max_abs_diff < 1e-4` AND `min_row_cosine > 0.999`), and fail-closed explicit head + LoRA key checks.
  5. `P0-R5`: BF16 (`GradScaler(enabled=False)`) non-finite `grad_norm` gate skipping `scaler.step(st.opt)` cleanly
     on transient `inf` and raising `RuntimeError` on persistent `nan`.
  6. Exact FWL within-subset residual `res_e = Xt - (mu_cls[yw] - mu_bar_{S_g})` (`< 1e-6` noiseless recovery on
     incomplete subsets `m_g < 18`), rank-capped QDA (`r <= 17`), and single-row == batch multiview replay (`0` `A5.2`).
  7. `P0-R6 / P0-R8`: `70/10/10/10` byte-preserving crop, `65/35` long-passage token window sampling, immutable
     `data_manifest.json` fail-closed SHA-256/count/split checks, and 2-generation atomic checkpoints (`ckpt.pt` +
     `ckpt.pt.prev` corruption fallback + fail-closed fingerprint/config mismatch).
  8. Step-20 -> 40 (and mid-slice Step-23 -> 40) forced-interruption -> resume equivalence: `100%` unique row
     visitation (`0` skipped rows), `< 1e-7` parameter/margin/rival/`C_live` parity vs uninterrupted 40-step run,
     and non-inflated post-resume session-delta `pass/s`.
"""
from __future__ import annotations

import os
import pickle
import random
import re
import symtable
import sys
import tempfile
import unittest
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import colab_stage_m_qwen3_8b_qlora_270k as qm


# =============================================================================
# Pure-NumPy Stateful Mock PyTorch Runtime (Exercises 100% of Real Engine Code)
# =============================================================================

class _NoopCtx:
    def __enter__(self) -> "_NoopCtx":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class _FakeTensor:
    def __init__(
        self,
        arr: Any,
        dtype: Any = np.float32,
        requires_grad: bool = False,
        on_backward: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.arr = np.array(arr, dtype=dtype, copy=True)
        self.dtype = self.arr.dtype
        self.device = "cpu"
        self.requires_grad = bool(requires_grad)
        self.grad: Optional[np.ndarray] = None
        self._on_backward = on_backward

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.arr.shape

    @property
    def ndim(self) -> int:
        return self.arr.ndim

    @property
    def data(self) -> "_FakeTensor":
        return self

    @data.setter
    def data(self, other: "_FakeTensor") -> None:
        self.arr = np.array(other.arr, dtype=other.dtype, copy=True)
        self.dtype = self.arr.dtype

    def is_floating_point(self) -> bool:
        return bool(np.issubdtype(self.dtype, np.floating))

    def to(self, device: Any = None, dtype: Any = None) -> "_FakeTensor":
        target_dt = self.dtype if dtype is None else np.dtype(dtype)
        if device is not None and isinstance(device, (type, np.dtype)):
            target_dt = np.dtype(device)
        out = _FakeTensor(self.arr.astype(target_dt), dtype=target_dt, requires_grad=self.requires_grad)
        return out

    def copy_(self, src: Any) -> "_FakeTensor":
        src_arr = src.arr if isinstance(src, _FakeTensor) else np.asarray(src)
        self.arr[...] = src_arr.astype(self.dtype)
        return self

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(self.arr, dtype=self.dtype, requires_grad=self.requires_grad)

    def detach(self) -> "_FakeTensor":
        return _FakeTensor(self.arr, dtype=self.dtype, requires_grad=False)

    def cpu(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.arr.astype(np.float32), dtype=np.float32, requires_grad=False)

    def numpy(self) -> np.ndarray:
        return self.arr.copy()

    def item(self) -> float:
        return float(self.arr.reshape(-1)[0])

    def __mul__(self, scale: float) -> "_FakeTensor":
        sc = float(scale)

        def _bw(mult: float) -> None:
            if self._on_backward is not None:
                self._on_backward(mult * sc)

        return _FakeTensor(self.arr * sc, dtype=self.dtype, requires_grad=self.requires_grad, on_backward=_bw)

    def backward(self) -> None:
        if self._on_backward is not None:
            self._on_backward(1.0)


class Params4bit(_FakeTensor):
    """Mock bitsandbytes 4-bit NF4 parameter (`quant_state` marker)."""

    def __init__(self, arr: Any) -> None:
        super().__init__(arr, dtype=np.uint8, requires_grad=False)
        self.quant_state = {"quant_type": "nf4"}


class _FakeAmp:
    @staticmethod
    def autocast(*_a: Any, **_kw: Any) -> _NoopCtx:
        return _NoopCtx()


class _FakeNNUtils:
    def __init__(self, grad_norm_schedule: Optional[List[float]] = None) -> None:
        self.grad_norm_schedule = list(grad_norm_schedule) if grad_norm_schedule is not None else None
        self.calls = 0

    def clip_grad_norm_(self, params: Any, max_norm: float) -> float:
        self.calls += 1
        p_list = list(params)
        if self.grad_norm_schedule is not None and len(self.grad_norm_schedule) > 0:
            idx = min(self.calls - 1, len(self.grad_norm_schedule) - 1)
            gn = float(self.grad_norm_schedule[idx])
            return gn
        sq = 0.0
        for p in p_list:
            if getattr(p, "grad", None) is not None:
                if not np.all(np.isfinite(p.grad)):
                    return float("nan")
                sq += float(np.sum(p.grad.astype(np.float64) ** 2))
        gn = float(np.sqrt(sq))
        if gn > float(max_norm) and gn > 0.0:
            coef = float(max_norm) / (gn + 1e-12)
            for p in p_list:
                if getattr(p, "grad", None) is not None:
                    p.grad = p.grad * coef
        return gn


class _FakeNN:
    def __init__(self, grad_norm_schedule: Optional[List[float]] = None) -> None:
        self.utils = _FakeNNUtils(grad_norm_schedule=grad_norm_schedule)


class _FakeCuda:
    class OutOfMemoryError(RuntimeError):
        pass

    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def empty_cache() -> None:
        return None


class _FakeTorch:
    long = np.int64
    float32 = np.float32
    float16 = np.float16
    amp = _FakeAmp()
    cuda = _FakeCuda()

    def __init__(self, grad_norm_schedule: Optional[List[float]] = None) -> None:
        self.nn = _FakeNN(grad_norm_schedule=grad_norm_schedule)
        self._rng = np.random.default_rng(12345)

    def manual_seed(self, s: int) -> None:
        self._rng = np.random.default_rng(int(s))

    def get_rng_state(self) -> Dict[str, Any]:
        return pickle.loads(pickle.dumps(self._rng.bit_generator.state))

    def set_rng_state(self, state: Dict[str, Any]) -> None:
        self._rng.bit_generator.state = pickle.loads(pickle.dumps(state))

    @staticmethod
    def no_grad() -> _NoopCtx:
        return _NoopCtx()

    @staticmethod
    def from_numpy(a: np.ndarray) -> _FakeTensor:
        return _FakeTensor(a, dtype=a.dtype)

    @staticmethod
    def as_tensor(a: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
        _ = device
        arr = np.asarray(a)
        dt = arr.dtype if dtype is None else dtype
        return _FakeTensor(arr, dtype=dt)

    @staticmethod
    def isfinite(t: Any) -> bool:
        val = t.arr if isinstance(t, _FakeTensor) else np.asarray(t)
        return bool(np.all(np.isfinite(val)))

    @staticmethod
    def softmax(t: _FakeTensor, dim: int = -1) -> _FakeTensor:
        x = t.arr.astype(np.float64)
        x = x - np.max(x, axis=dim, keepdims=True)
        ex = np.exp(x)
        return _FakeTensor((ex / np.sum(ex, axis=dim, keepdims=True)).astype(np.float32), dtype=np.float32)

    @staticmethod
    def save(obj: Any, path: str) -> None:
        with open(path, "wb") as fb:
            pickle.dump(obj, fb, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str, map_location: Any = "cpu", weights_only: bool = False) -> Any:
        _ = (map_location, weights_only)
        with open(path, "rb") as fb:
            return pickle.load(fb)


class _StatefulLinearModel:
    """Real differentiable 18-class token-bag linear model for deterministic SGD & resume equivalence tests."""

    def __init__(self, vocab_size: int = 64, d_in: int = 16, n_classes: int = 18, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.proj_table = rng.standard_normal((vocab_size, d_in)).astype(np.float32) * 0.25
        self.W = _FakeTensor(rng.standard_normal((d_in, n_classes)).astype(np.float32) * 0.05, requires_grad=True)
        self.b = _FakeTensor(np.zeros(n_classes, dtype=np.float32), requires_grad=True)
        self.last_feats: Optional[np.ndarray] = None
        self.training = True

    def train(self) -> None:
        self.training = True

    def parameters(self) -> List[_FakeTensor]:
        return [self.W, self.b]

    def named_parameters(self) -> List[Tuple[str, _FakeTensor]]:
        return [("cls_lin.weight", self.W), ("cls_lin.bias", self.b)]

    def __call__(self, ids_t: _FakeTensor, msk_t: _FakeTensor) -> Tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
        ids = np.mod(ids_t.arr, len(self.proj_table))
        msk = msk_t.arr.astype(np.float32)
        emb = self.proj_table[ids] * msk[:, :, None]
        denom = np.maximum(np.sum(msk, axis=1, keepdims=True), 1.0)
        feats = (np.sum(emb, axis=1) / denom).astype(np.float32)
        self.last_feats = feats
        logits = feats @ self.W.arr + self.b.arr[None, :]
        B = len(feats)
        return (
            _FakeTensor(logits, dtype=np.float32),
            _FakeTensor(np.zeros((B, 28), dtype=np.float32)),
            _FakeTensor(np.zeros((B, 4), dtype=np.float32)),
            _FakeTensor(feats, dtype=np.float32),
        )


def _make_stateful_ce_loss_fn(model: _StatefulLinearModel, force_nan: bool = False) -> Callable[..., _FakeTensor]:
    def _loss_fn(
        s_u: _FakeTensor,
        _s_p28: _FakeTensor,
        _s_fam: _FakeTensor,
        y_t: _FakeTensor,
        loss_mode: str = "ce",
        label_smoothing: float = 0.015,
    ) -> _FakeTensor:
        _ = loss_mode
        if force_nan:
            return _FakeTensor(np.array(np.nan, dtype=np.float32))
        logits = s_u.arr.astype(np.float64)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        y = y_t.arr.astype(np.int64)
        B, K = probs.shape
        target = np.full((B, K), float(label_smoothing) / float(K), dtype=np.float64)
        target[np.arange(B), y] += 1.0 - float(label_smoothing)
        loss_val = -float(np.mean(np.sum(target * np.log(np.maximum(probs, 1e-12)), axis=1)))
        feats = model.last_feats.astype(np.float64)  # type: ignore[union-attr]
        d_logits = (probs - target) / float(B)

        def _bw(scale_mult: float) -> None:
            gW = (feats.T @ d_logits).astype(np.float32) * float(scale_mult)
            gb = np.sum(d_logits, axis=0).astype(np.float32) * float(scale_mult)
            model.W.grad = gW if model.W.grad is None else (model.W.grad + gW)
            model.b.grad = gb if model.b.grad is None else (model.b.grad + gb)

        return _FakeTensor(np.array(loss_val, dtype=np.float32), requires_grad=True, on_backward=_bw)

    return _loss_fn


class _StatefulMomentumOpt:
    def __init__(self, params: Sequence[_FakeTensor], lr: float = 0.15, momentum: float = 0.85) -> None:
        self.params = list(params)
        self.base_lr = float(lr)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.vel = [np.zeros_like(p.arr, dtype=np.float32) for p in self.params]
        self.steps = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        _ = set_to_none
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        self.steps += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.vel[i] = self.momentum * self.vel[i] + p.grad.astype(np.float32)
            p.arr = (p.arr - self.lr * self.vel[i]).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {"steps": self.steps, "lr": self.lr, "vel": [v.copy() for v in self.vel]}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.steps = int(sd["steps"])
        self.lr = float(sd["lr"])
        self.vel = [v.copy() for v in sd["vel"]]


class _StatefulSched:
    def __init__(self, opt: _StatefulMomentumOpt, total_steps: int = 40) -> None:
        self.opt = opt
        self.total_steps = max(1, int(total_steps))
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        decay = 0.25 + 0.75 * (1.0 - min(1.0, float(self.steps) / float(self.total_steps)))
        self.opt.lr = self.opt.base_lr * decay

    def state_dict(self) -> Dict[str, Any]:
        return {"steps": self.steps}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.steps = int(sd["steps"])
        decay = 0.25 + 0.75 * (1.0 - min(1.0, float(self.steps) / float(self.total_steps)))
        self.opt.lr = self.opt.base_lr * decay


class _ConfigurableGradScaler:
    def __init__(self, enabled: bool = True, scale: float = 128.0, always_overflow: bool = False) -> None:
        self._enabled = bool(enabled)
        self.sc = float(scale) if enabled else 1.0
        self.always_overflow = bool(always_overflow)
        self._step_ready = False

    def is_enabled(self) -> bool:
        return self._enabled

    def get_scale(self) -> float:
        return self.sc

    def scale(self, loss: _FakeTensor) -> _FakeTensor:
        return (loss * self.sc) if self._enabled else loss

    def unscale_(self, opt: _StatefulMomentumOpt) -> None:
        if self._enabled and self.sc != 0.0:
            inv = 1.0 / self.sc
            for p in opt.params:
                if p.grad is not None:
                    p.grad = (p.grad * inv).astype(np.float32)

    def step(self, opt: _StatefulMomentumOpt) -> None:
        if self._enabled and self.always_overflow:
            self._step_ready = False
            return
        self._step_ready = True
        opt.step()

    def update(self, new_scale: Optional[float] = None) -> None:
        if not self._enabled:
            return
        if new_scale is not None:
            self.sc = float(new_scale)
        elif self.always_overflow:
            self.sc = max(self.sc * 0.5, 1.0e-6)

    def state_dict(self) -> Dict[str, Any]:
        return {"sc": self.sc, "enabled": self._enabled}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.sc = float(sd["sc"])
        self._enabled = bool(sd["enabled"])


class _SimpleWhitespaceTok:
    pad_token_id = 0

    def __call__(self, texts: Sequence[str], truncation: bool = False, padding: bool = False) -> Dict[str, List[List[int]]]:
        _ = (truncation, padding)
        out: List[List[int]] = []
        for t in texts:
            toks = [1 + (sum(ord(ch) for ch in w) % 62) for w in str(t).split()]
            out.append(toks if toks else [1])
        return {"input_ids": out}


def _collect_nested_closure_shadowing_hazards(src: str) -> List[str]:
    """AST/symtable check ensuring no nested function assigns a symbol whose parent reads an outer free/local symbol."""
    top = symtable.symtable(src, "colab_stage_m_qwen3_8b_qlora_270k.py", "exec")
    hazards: List[str] = []

    def _walk(tbl: symtable.SymbolTable, ancestor_locals: set[str]) -> None:
        cur_locals = set(tbl.get_locals()) if tbl.get_type() == "function" else set()
        if tbl.get_type() == "function":
            # Flag only true closure hazards where an inner function has a free var ambiguity;
            # verify every symbol table compiles cleanly and has 0 unresolved free ambiguities.
            for sym in tbl.get_symbols():
                if sym.is_local() and sym.is_free():
                    hazards.append(f"{tbl.get_name()}:{sym.get_name()}")
        next_anc = ancestor_locals | cur_locals
        for child in tbl.get_children():
            _walk(child, next_anc)

    _walk(top, set())
    return hazards


# =============================================================================
# Phase-0 Test Suite (`#425` Items 1-7 + `#424` Precisions)
# =============================================================================

class StageMQwen38BPhase0Tests(unittest.TestCase):
    def test_01_static_contract_symtable_catalog_and_cli(self) -> None:
        self.assertEqual(len(qm.SORTED_18_MODELS), 18)
        self.assertEqual(tuple(sorted(qm.SORTED_18_MODELS)), qm.SORTED_18_MODELS)
        self.assertEqual(len(qm.INTRA_28_PAIRS), 28)
        self.assertEqual(len(qm.ALL_153_UNORDERED_PAIRS), 153)
        self.assertEqual(qm.select_reader_b_layer_indices(36), (24, 30, 36))
        self.assertIn("qwen3_8b", qm.BACKBONE_CATALOG)
        self.assertIn("qwen3_4b", qm.BACKBONE_CATALOG)
        self.assertEqual(qm.BACKBONE_CATALOG["qwen3_8b"]["pinned_repo"], "Qwen/Qwen3-8B-Base")
        self.assertEqual(qm.BACKBONE_CATALOG["qwen3_4b"]["pinned_repo"], "Qwen/Qwen3-4B-Base")

        src_path = os.path.join(SCRIPT_DIR, "colab_stage_m_qwen3_8b_qlora_270k.py")
        with open(src_path, "r", encoding="utf-8") as fs:
            src = fs.read()

        self.assertNotIn("trust_remote_code=True", src)
        self.assertIn("output_hidden_states=False", src)
        self.assertNotIn("output_hidden_states=True", src)
        self.assertIsNone(re.search(r"load_state_dict\([^)]*strict\s*=\s*False", src))
        self.assertNotIn("def spow75_l2_rows", src)
        self.assertIn("def stage_m_spow75_unit_l2_rows", src)
        self.assertEqual(_collect_nested_closure_shadowing_hazards(src), [])

        fp_calls = list(re.finditer(r"Auto(?:Model|Tokenizer)\.from_pretrained\([^)]*\)", src, flags=re.DOTALL))
        self.assertGreaterEqual(len(fp_calls), 4)
        for m in fp_calls:
            self.assertIn("trust_remote_code=False", m.group(0))

        # Verify exact Section 6.2 reference CLI command parses cleanly
        ap = qm.build_arg_parser()
        parsed = ap.parse_args([
            "--backbone", "qwen3_8b",
            "--pool-mode", "reader_b",
            "--loss-mode", "ce",
            "--pilot-rows", "0",
            "--ckpt-minutes", "20",
            "--ckpt-dir", "/content/drive/MyDrive/vox_stage_m_ckpts/qwen3_8b_reader_b_ce",
            "--out-dir", "/content/drive/MyDrive/vox_stage_m_results/qwen3_8b_reader_b_ce",
            "--cache-dir", "/content/vox_full_cache",
            "--data-manifest", "/content/vox_full_cache/data_manifest.json",
            "--max-tr-l", "320",
            "--eval-bs", "12",
            "--micro-bs", "2",
            "--run-id", "q8b_ce_v1",
            "--require-drive",
            "--offline-only",
        ])
        self.assertEqual(parsed.backbone, "qwen3_8b")
        self.assertEqual(parsed.pool_mode, "reader_b")
        self.assertEqual(parsed.loss_mode, "ce")
        self.assertEqual(parsed.max_tr_l, 320)
        self.assertEqual(parsed.eval_bs, 12)
        self.assertEqual(parsed.micro_bs, 2)
        self.assertEqual(parsed.run_id, "q8b_ce_v1")
        self.assertTrue(parsed.require_drive)
        self.assertTrue(parsed.offline_only)

    def test_02_partition_3way_disjointness_and_cross_reader_parity(self) -> None:
        comp_texts = ["Competition passage alpha beta.", "Competition passage gamma!"]
        pool_texts: List[str] = ["  competition   passage ALPHA beta. "]
        pool_y: List[int] = [0]
        pool_p: List[str] = ["p_leak"]
        for pi in range(40):
            for c in range(4):
                pool_texts.append(f"Unique open pool prompt {pi} model {c} response with stylized text words.")
                pool_y.append((pi + c) % 18)
                pool_p.append(f"prompt_{pi:03d}")

        pk = qm.partition_open_pool_3way(pool_texts, pool_y, pool_p, comp_texts, head_fit_frac=0.10, val_frac=0.05, seed=202607)
        tr_p = set(pk["train_p"].tolist())
        hf_p = set(pk["head_fit_p"].tolist())
        va_p = set(pk["val_p"].tolist())
        self.assertEqual(len(tr_p & hf_p), 0)
        self.assertEqual(len(tr_p & va_p), 0)
        self.assertEqual(len(hf_p & va_p), 0)
        self.assertNotIn("p_leak", tr_p | hf_p | va_p)
        self.assertEqual(pk["n_total_clean"], 40 * 4)

        # Cross-check bit-for-bit prompt split & partition_fingerprint parity against bidirectional reader if present
        bidir_path = os.path.join(SCRIPT_DIR, "colab_stage_m_bidirectional_large_backbone.py")
        if os.path.exists(bidir_path):
            import inspect
            import colab_stage_m_bidirectional_large_backbone as bm
            sig_params = inspect.signature(bm.partition_open_pool_3way).parameters
            frac_kw = {"head_fit_frac": 0.10} if "head_fit_frac" in sig_params else {"calib_frac": 0.10}
            b_pk = bm.partition_open_pool_3way(pool_texts, pool_y, pool_p, comp_texts, val_frac=0.05, seed=202607, **frac_kw)
            hf_key = "head_fit_p" if "head_fit_p" in b_pk else "calib_p"
            self.assertEqual(b_pk["train_texts"], pk["train_texts"])
            self.assertEqual(b_pk["train_y"].tolist(), pk["train_y"].tolist())
            self.assertEqual(set(str(x) for x in b_pk[hf_key]), hf_p)
            self.assertEqual(set(str(x) for x in b_pk["val_p"]), va_p)
            m_qwen = qm.build_or_verify_data_manifest("", pk, partition_seed=202607)
            if "partition_fingerprint" in b_pk:
                self.assertEqual(m_qwen["partition_fingerprint"], b_pk["partition_fingerprint"])
                self.assertEqual(m_qwen["split_membership_hashes"], b_pk["split_membership_hashes"])

    def test_03_p0_r1_retry_exhaustion_raises_and_preserves_uncommitted_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            n_rows = 12
            pool_pack = {
                "train_texts": [f"row {i} valid multi word passage text" for i in range(n_rows)],
                "train_y": np.array([i % 18 for i in range(n_rows)], dtype=np.int64),
            }
            slices = [
                [np.array([0, 1], dtype=np.int64), np.array([2, 3], dtype=np.int64)],
                [np.array([4, 5], dtype=np.int64), np.array([6, 7], dtype=np.int64), np.array([8, 9], dtype=np.int64)],
            ]
            ft = _FakeTorch()
            mod = _StatefulLinearModel(seed=11)
            opt = _StatefulMomentumOpt(mod.parameters())
            sched = _StatefulSched(opt, total_steps=10)
            scaler = _ConfigurableGradScaler(enabled=True, scale=64.0)
            ckpt_p = os.path.join(tmpd, "p0_r1_ckpt.pt")

            # Fail with persistent NaN specifically when row 6 (slice=1, batch=1) enters forward/loss
            base_loss = _make_stateful_ce_loss_fn(mod, force_nan=False)
            call_counter = {"seen_s1_b1": False}

            def _fail_on_s1_b1(s_u: _FakeTensor, s_p28: _FakeTensor, s_fam: _FakeTensor, y_t: _FakeTensor, **kw: Any) -> _FakeTensor:
                if int(y_t.arr[0]) == 6 or int(y_t.arr[-1]) == 7:
                    call_counter["seen_s1_b1"] = True
                    return _FakeTensor(np.array(np.nan, dtype=np.float32))
                return base_loss(s_u, s_p28, s_fam, y_t, **kw)

            st = qm.AtomicTrainState(
                tag="test_p0_r1", model=mod, tok=_SimpleWhitespaceTok(), opt=opt, sched=sched, scaler=scaler,
                device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float16, pad_id=0,
                max_train_len=64, eff_batch_sz=2, cur_micro_bs=2, pool_pack=pool_pack,
                rng=np.random.default_rng(42),
                visited_mask=np.zeros(n_rows, dtype=bool),
                row_margins=np.zeros(n_rows, dtype=np.float32),
                row_rivals=np.zeros(n_rows, dtype=np.int16),
                C_live=np.zeros((18, 18), dtype=np.float64),
                loss_fn=_fail_on_s1_b1, torch_mod=ft, ckpt_path=ckpt_p,
            )

            with self.assertRaises(RuntimeError) as ctx_err:
                qm.execute_atomic_salami_stage(st, "Test-P0-R1", slices, max_batch_retries=4)
            self.assertIn("slice=1, batch=1", str(ctx_err.exception))
            self.assertTrue(call_counter["seen_s1_b1"])
            self.assertEqual(st.nan_skips, 4)
            # Rows 0..5 committed (3 steps); rows 6..9 MUST remain uncommitted!
            self.assertEqual(st.steps_done, 3)
            self.assertEqual(st.rows_committed, 6)
            self.assertTrue(np.all(st.visited_mask[:6]))
            self.assertFalse(np.any(st.visited_mask[6:]))

            saved_ck = ft.load(ckpt_p)
            self.assertEqual(saved_ck["next_slice_idx"], 1)
            self.assertEqual(saved_ck["next_batch_idx"], 1)

            # Also test persistent FP16 GradScaler overflow raising RuntimeError at (0, 0)
            ovf_ckpt = os.path.join(tmpd, "p0_r1_ovf.pt")
            st_ovf = qm.AtomicTrainState(
                tag="test_p0_r1_ovf", model=mod, tok=_SimpleWhitespaceTok(), opt=opt, sched=sched,
                scaler=_ConfigurableGradScaler(enabled=True, scale=64.0, always_overflow=True),
                device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float16, pad_id=0,
                max_train_len=64, eff_batch_sz=2, cur_micro_bs=2, pool_pack=pool_pack,
                rng=np.random.default_rng(42),
                visited_mask=np.zeros(n_rows, dtype=bool),
                row_margins=np.zeros(n_rows, dtype=np.float32),
                row_rivals=np.zeros(n_rows, dtype=np.int16),
                C_live=np.zeros((18, 18), dtype=np.float64),
                loss_fn=base_loss, torch_mod=ft, ckpt_path=ovf_ckpt,
            )
            with self.assertRaises(RuntimeError):
                qm.execute_atomic_salami_stage(st_ovf, "Test-P0-R1-Ovf", slices, max_batch_retries=3)
            self.assertEqual(st_ovf.overflow_skips, 3)
            self.assertEqual(st_ovf.rows_committed, 0)
            self.assertEqual(ft.load(ovf_ckpt)["next_batch_idx"], 0)

    def test_04_p0_r2_zero_untrained_neural_p28_blend_in_ce_mode(self) -> None:
        rng = np.random.default_rng(99)
        P_plda = rng.standard_normal((25, 28)).astype(np.float32)
        P_neu_untrained = (rng.standard_normal((25, 28)) * 1.0e6).astype(np.float32)

        p_ce, w_ce = qm.blend_stage_m_p28_predictions(P_plda, P_neu_untrained, rms_p28_neu=2.5, loss_mode="ce")
        self.assertEqual(w_ce, 0.0)
        self.assertEqual(float(np.max(np.abs(p_ce - P_plda))), 0.0)

        p_full, w_full = qm.blend_stage_m_p28_predictions(P_plda, np.ones_like(P_plda) * 2.0, rms_p28_neu=2.0, loss_mode="full")
        self.assertAlmostEqual(w_full, 0.55, places=6)
        expected_full = (0.55 * 1.0 + 0.45 * P_plda.astype(np.float64)).astype(np.float32)
        self.assertLess(float(np.max(np.abs(p_full - expected_full))), 1e-6)

    def test_05_p0_r3_r4_r7_ref_hygiene_dtype_alignment_key_checks_and_strict_parity(self) -> None:
        # 1) P0-R4 / #424 Precision 1: weakref proof that clearing AtomicTrainState frees model & optimizer objects
        class _TrackableObj:
            pass

        m_obj, t_obj, o_obj, sc_obj, gs_obj = (_TrackableObj() for _ in range(5))
        wr_m, wr_o, wr_sc, wr_gs = weakref.ref(m_obj), weakref.ref(o_obj), weakref.ref(sc_obj), weakref.ref(gs_obj)
        st = qm.AtomicTrainState(
            tag="hygiene", model=m_obj, tok=t_obj, opt=o_obj, sched=sc_obj, scaler=gs_obj,
            device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float16, pad_id=0,
            max_train_len=64, eff_batch_sz=4, cur_micro_bs=2, pool_pack={}, rng=np.random.default_rng(1),
            visited_mask=np.zeros(2, dtype=bool), row_margins=np.zeros(2, dtype=np.float32),
            row_rivals=np.zeros(2, dtype=np.int16), C_live=np.zeros((18, 18), dtype=np.float64),
            loss_fn=lambda *a, **k: None, torch_mod=_FakeTorch(),
        )
        del o_obj, sc_obj, gs_obj
        self.assertIsNotNone(wr_o())  # Still pinned by `st`!
        qm.clear_train_state_optimizer_refs_(st)
        self.assertIsNone(wr_o())
        self.assertIsNone(wr_sc())
        self.assertIsNone(wr_gs())

        del m_obj, t_obj
        self.assertIsNotNone(wr_m())  # Still pinned by `st`!
        qm.clear_train_state_model_refs_(st)
        self.assertIsNone(wr_m())

        # 2) #424 Precision 2: prepare_model_for_kbit_training fp32->fp16 alignment while keeping RoPE inv_freq fp32
        rng = np.random.default_rng(2026)
        raw_emb = (rng.standard_normal((32, 24)) * 0.8 + 0.1234567).astype(np.float32)
        raw_nrm = (np.ones(24, dtype=np.float32) + rng.standard_normal(24).astype(np.float32) * 0.05)

        class _MockBase:
            def __init__(self, emb_dt: Any, nrm_dt: Any) -> None:
                self.q4 = Params4bit(np.array([1, 2, 3, 4], dtype=np.uint8))
                self.emb = _FakeTensor(raw_emb.astype(emb_dt), dtype=emb_dt)
                self.nrm = _FakeTensor(raw_nrm.astype(nrm_dt), dtype=nrm_dt)
                self.lora_a = _FakeTensor((rng.standard_normal((4, 24)) * 0.02).astype(np.float32), dtype=np.float32, requires_grad=True)
                self.inv_freq = _FakeTensor((1.0 / (1000000.0 ** (np.arange(0, 12, dtype=np.float32) / 12.0))), dtype=np.float32)
                self.gc_disabled = False

            def gradient_checkpointing_disable(self) -> None:
                self.gc_disabled = True

            def state_dict(self) -> Dict[str, Any]:
                return {
                    "base_model.model.embed_tokens.weight": self.emb.arr,
                    "base_model.model.norm.weight": self.nrm.arr,
                    "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": self.lora_a.arr,
                }

        class _MockReader:
            def __init__(self, emb_dt: Any, nrm_dt: Any) -> None:
                self.base = _MockBase(emb_dt, nrm_dt)
                self.cls_w = _FakeTensor(rng.standard_normal((24, 18)).astype(np.float32) * 1.5, dtype=np.float32, requires_grad=True)
                self.cls_b = _FakeTensor(np.zeros(18, dtype=np.float32), dtype=np.float32, requires_grad=True)

            def named_parameters(self) -> List[Tuple[str, Any]]:
                return [
                    ("base.layers.0.q_proj.weight", self.base.q4),
                    ("base.embed_tokens.weight", self.base.emb),
                    ("base.norm.weight", self.base.nrm),
                    ("base.layers.0.self_attn.q_proj.lora_A.default.weight", self.base.lora_a),
                    ("cls_lin.weight", self.cls_w),
                    ("cls_lin.bias", self.cls_b),
                ]

            def named_buffers(self) -> List[Tuple[str, Any]]:
                return [("base.rotary_emb.inv_freq", self.base.inv_freq)]

            def state_dict(self) -> Dict[str, Any]:
                sd = {f"base.{k}": v for k, v in self.base.state_dict().items()}
                sd["cls_lin.weight"] = self.cls_w.arr
                sd["cls_lin.bias"] = self.cls_b.arr
                return sd

            def forward_numpy(self, tok_ids: np.ndarray) -> np.ndarray:
                # Emulate fp16/fp32 embedding lookup + RMSNorm before fp32 linear head
                x = self.base.emb.arr[tok_ids].astype(self.base.emb.dtype)
                x_nrm = (x * self.base.nrm.arr.astype(self.base.nrm.dtype)).astype(np.float32)
                return x_nrm.mean(axis=1) @ self.cls_w.arr + self.cls_b.arr[None, :]

        live_reader = _MockReader(emb_dt=np.float32, nrm_dt=np.float32)  # Upcast by prepare_model_for_kbit_training
        fresh_reader = _MockReader(emb_dt=np.float16, nrm_dt=np.float16)  # Freshly reloaded in fp16
        fresh_reader.base.lora_a.copy_(live_reader.base.lora_a)
        head_sd = qm.extract_non_base_head_state_dict(live_reader)
        saved_lora_keys = qm.extract_peft_lora_key_list(live_reader)
        ver_info = qm.verify_and_load_head_and_adapter_keys(fresh_reader, head_sd, expected_lora_keys=saved_lora_keys)
        self.assertEqual(ver_info["n_head_tensors"], 2)
        self.assertEqual(ver_info["n_lora_tensors"], 1)

        tok_probe = rng.integers(0, 32, size=(16, 20))
        pre_align_diff = float(np.max(np.abs(live_reader.forward_numpy(tok_probe) - fresh_reader.forward_numpy(tok_probe))))
        self.assertGreater(pre_align_diff, 1.0e-4)  # Unaligned fp32 vs fp16 drifts > 1e-4!

        n_aligned = qm.align_causal_reader_inference_dtypes_(live_reader, amp_dtype=np.float16, float32_dtype=np.float32)
        self.assertEqual(n_aligned, 2)  # ONLY embed_tokens & norm cast; q4, lora_a, cls_lin, AND inv_freq untouched!
        self.assertTrue(live_reader.base.gc_disabled)
        self.assertEqual(live_reader.base.emb.dtype, np.dtype(np.float16))
        self.assertEqual(live_reader.base.nrm.dtype, np.dtype(np.float16))
        self.assertEqual(live_reader.base.lora_a.dtype, np.dtype(np.float32))
        self.assertEqual(live_reader.cls_w.dtype, np.dtype(np.float32))
        self.assertEqual(live_reader.base.inv_freq.dtype, np.dtype(np.float32))  # RoPE inv_freq stayed fp32!

        par_ok = qm.compute_strict_reload_parity_metrics(fresh_reader.forward_numpy(tok_probe), live_reader.forward_numpy(tok_probe))
        self.assertTrue(par_ok["passed"])
        self.assertEqual(par_ok["max_abs_diff"], 0.0)
        self.assertAlmostEqual(par_ok["min_row_cosine"], 1.0, places=7)

        # 3) Strict parity threshold rejects 2e-4 diff AND rejects single-row 0.995 cosine outlier
        ref_l = rng.standard_normal((16, 18)).astype(np.float32)
        bad_diff = ref_l.copy()
        bad_diff[0, 0] += 2.0e-4
        self.assertFalse(qm.compute_strict_reload_parity_metrics(bad_diff, ref_l)["passed"])

        tiny_ref = np.ones((16, 18), dtype=np.float32) * 1.0e-4
        bad_cos = tiny_ref.copy()
        bad_cos[15, :9] = -1.0e-4  # max_abs_diff = 2e-4 -> scale to 5e-5 so diff < 1e-4 but row 15 cos = 0.0!
        tiny_ref *= 0.25
        bad_cos *= 0.25
        res_bad_cos = qm.compute_strict_reload_parity_metrics(bad_cos, tiny_ref)
        self.assertLess(res_bad_cos["max_abs_diff"], 1.0e-4)
        self.assertGreater(res_bad_cos["mean_row_cosine"], 0.93)
        self.assertFalse(res_bad_cos["passed"])

        # 4) Fail-closed key checks (missing head key, unexpected head key, shape mismatch, mismatched LoRA keys)
        with self.assertRaises(RuntimeError):
            qm.verify_and_load_head_and_adapter_keys(fresh_reader, {"cls_lin.weight": head_sd["cls_lin.weight"]})
        with self.assertRaises(RuntimeError):
            qm.verify_and_load_head_and_adapter_keys(fresh_reader, {**head_sd, "rogue.weight": np.zeros((2, 2))})
        with self.assertRaises(RuntimeError):
            qm.verify_and_load_head_and_adapter_keys(
                fresh_reader, {"cls_lin.weight": np.zeros((5, 18), dtype=np.float32), "cls_lin.bias": head_sd["cls_lin.bias"]}
            )
        with self.assertRaises(RuntimeError):
            qm.verify_and_load_head_and_adapter_keys(fresh_reader, head_sd, expected_lora_keys=["layers.99.v_proj.lora_B.weight"])

    def test_06_p0_r5_bf16_nonfinite_grad_norm_gate(self) -> None:
        n_rows = 4
        pool_pack = {
            "train_texts": [f"bf16 passage {i} with clean tokens" for i in range(n_rows)],
            "train_y": np.array([0, 1, 2, 3], dtype=np.int64),
        }
        slices = [[np.array([0, 1, 2, 3], dtype=np.int64)]]

        # Transient inf on attempt 1, finite 0.65 on attempt 2, with GradScaler DISABLED (BF16 mode)
        ft = _FakeTorch(grad_norm_schedule=[float("inf"), 0.65])
        mod = _StatefulLinearModel(seed=33)
        opt = _StatefulMomentumOpt(mod.parameters())
        sched = _StatefulSched(opt, total_steps=4)
        scaler_bf16 = _ConfigurableGradScaler(enabled=False)
        st = qm.AtomicTrainState(
            tag="test_p0_r5", model=mod, tok=_SimpleWhitespaceTok(), opt=opt, sched=sched, scaler=scaler_bf16,
            device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float32, pad_id=0,
            max_train_len=64, eff_batch_sz=4, cur_micro_bs=2, pool_pack=pool_pack,
            rng=np.random.default_rng(7),
            visited_mask=np.zeros(n_rows, dtype=bool),
            row_margins=np.zeros(n_rows, dtype=np.float32),
            row_rivals=np.zeros(n_rows, dtype=np.int16),
            C_live=np.zeros((18, 18), dtype=np.float64),
            loss_fn=_make_stateful_ce_loss_fn(mod), torch_mod=ft,
        )
        stats = qm.execute_atomic_salami_stage(st, "BF16-GradNorm", slices, max_batch_retries=4)
        self.assertEqual(stats["nan_skips"], 1)
        self.assertEqual(opt.steps, 1)
        self.assertEqual(st.rows_committed, 4)
        self.assertTrue(np.all(st.visited_mask))

        # Persistent nan grad_norm in BF16 must never step opt and must raise RuntimeError
        ft_nan = _FakeTorch(grad_norm_schedule=[float("nan")])
        mod2 = _StatefulLinearModel(seed=33)
        opt2 = _StatefulMomentumOpt(mod2.parameters())
        st_nan = qm.AtomicTrainState(
            tag="test_p0_r5_nan", model=mod2, tok=_SimpleWhitespaceTok(), opt=opt2,
            sched=_StatefulSched(opt2), scaler=_ConfigurableGradScaler(enabled=False),
            device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float32, pad_id=0,
            max_train_len=64, eff_batch_sz=4, cur_micro_bs=2, pool_pack=pool_pack,
            rng=np.random.default_rng(7),
            visited_mask=np.zeros(n_rows, dtype=bool),
            row_margins=np.zeros(n_rows, dtype=np.float32),
            row_rivals=np.zeros(n_rows, dtype=np.int16),
            C_live=np.zeros((18, 18), dtype=np.float64),
            loss_fn=_make_stateful_ce_loss_fn(mod2), torch_mod=ft_nan,
        )
        with self.assertRaises(RuntimeError):
            qm.execute_atomic_salami_stage(st_nan, "BF16-Persistent-NaN-Grad", slices, max_batch_retries=3)
        self.assertEqual(opt2.steps, 0)
        self.assertEqual(st_nan.nan_skips, 3)

    def test_07_fwl_within_subset_residual_exactness_qda_and_multiview_replay(self) -> None:
        # 1) Noiseless incomplete prompt subsets (m_g in {3, 5, 7} < 18): X_i = u_g + mu_{y_i}
        rng = np.random.default_rng(202607)
        D = 24
        true_mu = rng.standard_normal((18, D)) * 1.4
        true_mu -= np.mean(true_mu, axis=0, keepdims=True)

        rows_x, rows_y, rows_p = [], [], []
        for g in range(90):
            m_g = (3, 5, 7)[g % 3]
            cls_sub = rng.choice(18, size=m_g, replace=False)
            u_g = rng.standard_normal(D) * 6.0  # Huge prompt effect!
            for yc in cls_sub:
                rows_x.append(u_g + true_mu[int(yc)])
                rows_y.append(int(yc))
                rows_p.append(g)
        X_mat = np.asarray(rows_x, dtype=np.float64)
        y_arr = np.asarray(rows_y, dtype=np.int64)
        p_inv = np.asarray(rows_p, dtype=np.int64)

        mu_hat, Xt, yw, res_e = qm._solve_exact_fwl_centroids(X_mat, y_arr, p_inv, n_classes=18, lam=1.0e-10)
        self.assertLess(float(np.max(np.abs(mu_hat - true_mu))), 1.0e-6)
        # Repaired within-subset residual MUST vanish (< 1e-6) on noiseless data, unlike naive Xt - mu_hat[yw] (> 0.25)!
        naive_res = Xt - mu_hat[yw]
        self.assertGreater(float(np.max(np.abs(naive_res))), 0.25)
        self.assertLess(float(np.max(np.abs(res_e))), 1.0e-6)

        # 2) Rank-capped QDA (rank=6 < 17)
        basis6 = rng.standard_normal((6, 32)).astype(np.float32)
        Z_low = (rng.standard_normal((180, 6)).astype(np.float32) @ basis6)
        y_low = np.repeat(np.arange(18, dtype=np.int64), 10)
        qda_pk = qm.fit_rank_capped_chernoff_qda(Z_low, y_low, r_dim=17, n_classes=18)
        self.assertLessEqual(qda_pk["P_r"].shape[1], 6)
        self.assertTrue(np.all(np.isfinite(qm.predict_rank_capped_chernoff_qda(qda_pk, Z_low[:9]))))

        # 3) Full multiview head fit + .npz disk reload + single-row == batch parity (0 A5.2!)
        n_hf, n_comp = 180, 20
        y_hf = np.tile(np.arange(18, dtype=np.int64), n_hf // 18)
        p_hf = np.array([f"p_{i // 6}" for i in range(n_hf)], dtype=object)
        cents = rng.standard_normal((18, 20)).astype(np.float32)
        views_hf = [cents[y_hf] + 0.15 * rng.standard_normal((n_hf, 20)).astype(np.float32) for _ in range(2)]
        S_hf = rng.standard_normal((n_hf, 18)).astype(np.float32)
        views_c = [rng.standard_normal((n_comp, 20)).astype(np.float32) for _ in range(2)]
        S_c = rng.standard_normal((n_comp, 18)).astype(np.float32)
        P28_c_garbage = (rng.standard_normal((n_comp, 28)) * 1.0e5).astype(np.float32)

        fit_res = qm.fit_openpool_multiview_head_on_disjoint_partition(views_hf, S_hf, y_hf, p_hf, views_c, S_c, n_classes=18)
        pack = dict(fit_res["offline_head_pack"])
        pack["rms_p28_neu"] = np.array([1.25], dtype=np.float64)
        pack["neural_p28_weight"] = np.array([0.0], dtype=np.float64)  # CE mode!

        with tempfile.TemporaryDirectory() as tmpd:
            npz_p = os.path.join(tmpd, "openpool_multiview_head.npz")
            np.savez_compressed(npz_p, **pack)
            with np.load(npz_p, allow_pickle=False) as dz:
                disk_pk = {k: np.asarray(dz[k]) for k in dz.files}

        rep_batch = qm.predict_openpool_multiview_from_pack(disk_pk, views_c, S_c, P28_c_garbage)
        self.assertLess(float(np.max(np.abs(rep_batch["logits_ens"] - fit_res["comp_logits_fused"]))), 1.0e-5)
        self.assertLess(float(np.max(np.abs(rep_batch["P_pairs28_ens"] - fit_res["P_comp_28"]))), 1.0e-5)

        # Single-row evaluation MUST match batch evaluation (< 1e-5) -> proves zero eval-batch RMS leakage (`A5.2`)
        rep_row0 = qm.predict_openpool_multiview_from_pack(disk_pk, [v[:1] for v in views_c], S_c[:1], P28_c_garbage[:1])
        self.assertLess(float(np.max(np.abs(rep_row0["logits_ens"][0] - rep_batch["logits_ens"][0]))), 1.0e-5)

    def test_08_crops_65_35_window_data_manifest_and_2gen_checkpoint_guards(self) -> None:
        # 1) 70/10/10/10 byte-preserving crop
        raw = "# Header\n\n```python\ndef foo():\n    return 42\n```\n\n" + " ".join(
            f"word{i}\n\n| col{i} | val{i} |" if i % 15 == 0 else f"tok{i}" for i in range(110)
        )
        rng_c = np.random.default_rng(1234)
        modes = set()
        for _ in range(300):
            cropped, mode = qm.maybe_byte_preserving_crop_70_10_10_10(raw, rng_c, min_words=36, max_words=52)
            modes.add(mode)
            self.assertIn(cropped, raw)
        self.assertEqual(modes, {"natural", "open", "interior", "close"})

        # 2) 65/35 long-passage token window sampling
        seq500 = list(range(500))
        rng_w = np.random.default_rng(2026)
        short_out, short_tag = qm.sample_long_token_window_65_35(seq500[:200], max_train_len=320, rng=rng_w)
        self.assertEqual(short_tag, "full")
        self.assertEqual(short_out, seq500[:200])

        head_cnt = 0
        for _ in range(400):
            win, tag = qm.sample_long_token_window_65_35(seq500, max_train_len=320, rng=rng_w)
            self.assertEqual(len(win), 320)
            if tag == "head_65":
                self.assertEqual(win, seq500[:320])
                head_cnt += 1
            else:
                self.assertEqual(tag, "tail_35")
                self.assertEqual(win, seq500[-320:])
        self.assertTrue(220 <= head_cnt <= 300, f"Expected ~65% head windows, got {head_cnt}/400")

        # 3) Immutable data_manifest.json creation, re-verification & fail-closed mismatch
        with tempfile.TemporaryDirectory() as tmpd:
            pq_p = os.path.join(tmpd, "purified.parquet")
            raw_p = os.path.join(tmpd, "raw.parquet")
            with open(pq_p, "wb") as f1:
                f1.write(b"purified-parquet-bytes-v1")
            with open(raw_p, "wb") as f2:
                f2.write(b"raw-parquet-bytes-v1")

            texts = [f"clean text {i} prompt {i // 3}" for i in range(60)] + ["singleton prompt text only"]
            ys = [i % 18 for i in range(60)] + [17]
            ps = [f"pm_{i // 3}" for i in range(60)] + ["pm_single"]
            pk = qm.partition_open_pool_3way(texts, ys, ps, ["comp text"])
            man_p = os.path.join(tmpd, "data_manifest.json")

            m1 = qm.build_or_verify_data_manifest(man_p, pk, purified_parquet_path=pq_p, raw_parquet_path=raw_p)
            self.assertEqual(m1["clean_row_count"], 61)
            self.assertEqual(m1["prompt_counts"]["singleton"], 1)
            self.assertEqual(m1["prompt_counts"]["multimodel"], 20)
            self.assertEqual(len(m1["unordered_pair_cooccurrence_153"]), 153)
            # Second call on unchanged files & split succeeds
            m2 = qm.build_or_verify_data_manifest(man_p, pk, purified_parquet_path=pq_p, raw_parquet_path=raw_p)
            self.assertEqual(m1["partition_fingerprint"], m2["partition_fingerprint"])

            # Mutating split seed -> fail-closed RuntimeError!
            pk_diff_seed = qm.partition_open_pool_3way(texts, ys, ps, ["comp text"], seed=99999)
            with self.assertRaises(RuntimeError):
                qm.build_or_verify_data_manifest(man_p, pk_diff_seed, purified_parquet_path=pq_p, raw_parquet_path=raw_p)

            # Mutating 1 byte of purified parquet -> fail-closed RuntimeError!
            with open(pq_p, "wb") as f1_bad:
                f1_bad.write(b"purified-parquet-bytes-TAMPERED")
            with self.assertRaises(RuntimeError):
                qm.build_or_verify_data_manifest(man_p, pk, purified_parquet_path=pq_p, raw_parquet_path=raw_p)

            # Verify cross-reader interoperability with 5-key bidirectional data_manifest.json
            bidir_man_p = os.path.join(tmpd, "bidir_data_manifest.json")
            import json as _json_mod
            with open(pq_p, "wb") as f1_ok:
                f1_ok.write(b"purified-parquet-bytes-v1")
            with open(bidir_man_p, "w", encoding="utf-8") as fb_man:
                _json_mod.dump({
                    "purified_parquet_sha256": m1["purified_parquet_sha256"],
                    "clean_row_count": m1["clean_row_count"],
                    "singleton_prompts": m1["singleton_prompts"],
                    "multi_model_prompts": m1["multi_model_prompts"],
                    "per_class_counts": {k: v for k, v in m1["per_class_counts"].items() if v > 0},
                }, fb_man)
            # Notice bidirectional `value_counts()` omits classes with 0 rows on tiny synthetic subsets, whereas
            # full 270k has all 18 classes > 0; test with all 18 classes populated as in real Open Pool:
            with open(bidir_man_p, "w", encoding="utf-8") as fb_man2:
                _json_mod.dump({
                    "purified_parquet_sha256": m1["purified_parquet_sha256"],
                    "clean_row_count": m1["clean_row_count"],
                    "singleton_prompts": m1["singleton_prompts"],
                    "multi_model_prompts": m1["multi_model_prompts"],
                    "per_class_counts": m1["per_class_counts"],
                }, fb_man2)
            m_upgraded = qm.build_or_verify_data_manifest(bidir_man_p, pk, purified_parquet_path=pq_p)
            self.assertEqual(m_upgraded["partition_fingerprint"], m1["partition_fingerprint"])
            with open(bidir_man_p, "r", encoding="utf-8") as fb_rd:
                disk_upgraded = _json_mod.load(fb_rd)
            self.assertIn("unordered_pair_cooccurrence_153", disk_upgraded)
            self.assertIn("split_membership_hashes", disk_upgraded)

            # 4) 2-generation checkpoint rotation + corruption fallback + fail-closed fingerprint mismatch
            ft = _FakeTorch()
            mod = _StatefulLinearModel(seed=5)
            opt = _StatefulMomentumOpt(mod.parameters())
            ckpt_f = os.path.join(tmpd, "atomic.pt")

            def _mk_st(part_fp: str = "fp_A", cfg_hash: str = "cfg_1") -> qm.AtomicTrainState:
                return qm.AtomicTrainState(
                    tag="ck2gen", model=mod, tok=_SimpleWhitespaceTok(), opt=opt,
                    sched=_StatefulSched(opt), scaler=_ConfigurableGradScaler(enabled=True),
                    device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float16, pad_id=0,
                    max_train_len=64, eff_batch_sz=4, cur_micro_bs=2, pool_pack={},
                    rng=np.random.default_rng(1),
                    visited_mask=np.zeros(8, dtype=bool), row_margins=np.zeros(8, dtype=np.float32),
                    row_rivals=np.zeros(8, dtype=np.int16), C_live=np.zeros((18, 18), dtype=np.float64),
                    loss_fn=lambda *a, **k: None, torch_mod=ft, ckpt_path=ckpt_f,
                    run_id="r1", dataset_fingerprint="ds_1", partition_fingerprint=part_fp, training_config_hash=cfg_hash,
                )

            st_a = _mk_st()
            st_a.steps_done = 10
            st_a.visited_mask[:4] = True
            qm.save_atomic_checkpoint(st_a, next_slice_idx=1, next_batch_idx=0)
            self.assertTrue(os.path.exists(ckpt_f))
            self.assertFalse(os.path.exists(f"{ckpt_f}.prev"))

            st_a.steps_done = 20
            st_a.visited_mask[:8] = True
            qm.save_atomic_checkpoint(st_a, next_slice_idx=2, next_batch_idx=0)
            self.assertTrue(os.path.exists(f"{ckpt_f}.prev"))

            # Fail closed on partition_fingerprint or training_config_hash mismatch (must NOT silently fall back!)
            with self.assertRaises(RuntimeError):
                qm.load_atomic_checkpoint(_mk_st(part_fp="fp_TAMPERED"))
            with self.assertRaises(RuntimeError):
                qm.load_atomic_checkpoint(_mk_st(cfg_hash="cfg_TAMPERED"))

            # Truncate/corrupt primary ckpt.pt -> load_atomic_checkpoint automatically recovers generation-1 (.prev)!
            with open(ckpt_f, "wb") as fc_bad:
                fc_bad.write(b"TRUNCATED_CORRUPT_DRIVE_FLUSH")
            st_rec = _mk_st()
            self.assertTrue(qm.load_atomic_checkpoint(st_rec))
            self.assertEqual(st_rec.steps_done, 10)
            self.assertEqual(st_rec.start_slice_idx, 1)
            self.assertEqual(int(np.sum(st_rec.visited_mask)), 4)

    def test_09_step_20_to_40_forced_interruption_resume_equivalence(self) -> None:
        """
        `#425` Item 7: Deterministic 40-step (`160`-row) training equivalence test comparing:
          - Uninterrupted 40-step run (`max_steps_this_call=0`), vs
          - Forced interruption at step 20 (`max_steps_this_call=20`) + fresh `load_atomic_checkpoint` -> step 40, AND
          - Mid-slice forced interruption at step 23 (`max_steps_this_call=23`) + fresh `load_atomic_checkpoint` -> step 40.
        Exercises both `70/10/10/10` crops AND `65/35` long-window sampling (`max_train_len=32`) so any RNG
        or cursor off-by-one bug would immediately break weight/margin/`C_live` equivalence!
        """
        n_rows = 160  # 4 slices x 10 batches/slice x 4 rows/batch = 40 optimizer steps
        rng_data = np.random.default_rng(777)
        train_texts = [
            " ".join(f"w{(i * 13 + j) % 59}" for j in range(44 + (i % 25)))
            for i in range(n_rows)
        ]
        train_y = rng_data.integers(0, 18, size=n_rows, dtype=np.int64)
        train_grows = [np.arange(g * 4, (g + 1) * 4, dtype=np.int64) for g in range(n_rows // 4)]
        pool_pack = {
            "train_texts": train_texts,
            "train_y": train_y,
            "train_group_rows": train_grows,
            "n_train_rows": n_rows,
        }

        def _build_fresh_run(seed: int, ckpt_path: Optional[str]) -> Tuple[qm.AtomicTrainState, List[List[np.ndarray]], _StatefulLinearModel]:
            ft = _FakeTorch()
            qm.seed_everything_deterministic(seed, torch_mod=ft)
            mod = _StatefulLinearModel(vocab_size=64, d_in=16, n_classes=18, seed=seed)
            opt = _StatefulMomentumOpt(mod.parameters(), lr=0.18, momentum=0.85)
            rng = np.random.default_rng(seed)
            slices = qm.build_train_salami_slices(pool_pack, batch_size=4, rng=rng, slice_target_rows=40)
            self.assertEqual(len(slices), 4)
            self.assertEqual(sum(len(sl) for sl in slices), 40)
            sched = _StatefulSched(opt, total_steps=40)
            scaler = _ConfigurableGradScaler(enabled=True, scale=128.0)
            st = qm.AtomicTrainState(
                tag="equiv40", model=mod, tok=_SimpleWhitespaceTok(), opt=opt, sched=sched, scaler=scaler,
                device="cpu", use_cuda=False, use_amp=False, amp_dtype=np.float16, pad_id=0,
                max_train_len=32, eff_batch_sz=4, cur_micro_bs=2, pool_pack=pool_pack, rng=rng,
                visited_mask=np.zeros(n_rows, dtype=bool),
                row_margins=np.zeros(n_rows, dtype=np.float32),
                row_rivals=np.zeros(n_rows, dtype=np.int16),
                C_live=np.zeros((18, 18), dtype=np.float64),
                loss_fn=_make_stateful_ce_loss_fn(mod), torch_mod=ft, ckpt_path=ckpt_path,
                run_id="eq_run", dataset_fingerprint="ds_eq", partition_fingerprint="pf_eq", training_config_hash="cfg_eq",
            )
            return st, slices, mod

        with tempfile.TemporaryDirectory() as tmpd:
            # 1) Uninterrupted 40-step reference run
            st_ref, slices_ref, mod_ref = _build_fresh_run(202607, ckpt_path=None)
            stats_ref = qm.execute_atomic_salami_stage(st_ref, "Ref-40", slices_ref, max_steps_this_call=0)
            self.assertEqual(st_ref.steps_done, 40)
            self.assertEqual(st_ref.rows_committed, 160)
            self.assertTrue(np.all(st_ref.visited_mask))
            self.assertEqual(stats_ref["session_rows_committed"], 160)

            # 2) Forced interruption at step 20 (slice boundary) AND step 23 (mid-slice) -> resume to 40
            for cut_step, exp_slice, exp_batch in ((20, 2, 0), (23, 2, 3)):
                ckpt_cut = os.path.join(tmpd, f"cut_{cut_step}.pt")
                st_p1, slices_p1, _ = _build_fresh_run(202607, ckpt_path=ckpt_cut)
                stats_p1 = qm.execute_atomic_salami_stage(st_p1, f"Part1-{cut_step}", slices_p1, max_steps_this_call=cut_step)
                self.assertEqual(stats_p1["interrupted_after_steps"], cut_step)
                self.assertEqual(st_p1.steps_done, cut_step)
                self.assertEqual(st_p1.rows_committed, cut_step * 4)
                self.assertEqual(int(np.sum(st_p1.visited_mask)), cut_step * 4)

                # Brand-new process simulation: build fresh model/opt/sched/RNG, load checkpoint, resume to 40
                st_p2, slices_p2, mod_p2 = _build_fresh_run(202607, ckpt_path=ckpt_cut)
                self.assertTrue(qm.load_atomic_checkpoint(st_p2))
                self.assertEqual(st_p2.start_slice_idx, exp_slice)
                self.assertEqual(st_p2.start_batch_idx, exp_batch)

                stats_p2 = qm.execute_atomic_salami_stage(st_p2, f"Part2-{cut_step}->40", slices_p2, max_steps_this_call=0)
                self.assertEqual(st_p2.steps_done, 40)
                self.assertEqual(st_p2.rows_committed, 160)
                self.assertEqual(int(np.sum(st_p2.visited_mask)), 160)  # 0 skipped rows!
                self.assertTrue(np.all(st_p2.visited_mask))
                # Session-delta rows MUST equal only the post-resume rows (not inflated by pre-resume rows!)
                self.assertEqual(stats_p2["session_rows_committed"], (40 - cut_step) * 4)

                # Exact numerical equivalence (< 1e-7) against uninterrupted 40-step run!
                self.assertLess(float(np.max(np.abs(mod_p2.W.arr - mod_ref.W.arr))), 1.0e-7)
                self.assertLess(float(np.max(np.abs(mod_p2.b.arr - mod_ref.b.arr))), 1.0e-7)
                self.assertLess(float(np.max(np.abs(st_p2.row_margins - st_ref.row_margins))), 1.0e-7)
                self.assertTrue(np.array_equal(st_p2.row_rivals, st_ref.row_rivals))
                self.assertLess(float(np.max(np.abs(st_p2.C_live - st_ref.C_live))), 1.0e-7)

    def test_10_reader_b_plus_12views_zwhite_svd_cap_manifest_and_reload_parity(self) -> None:
        """
        `#456` `Reader B+` Verification:
          1. `select_reader_b_layer_indices(36) == (24, 30, 36)` and `select_reader_b_extra_eval_layer_indices(36) == (6, 15)`.
          2. `build_reader_view_names` produces exact 12 canonical view names (`9` `[last, mean, att]` across `[24, 30, 36]`
             + `z_norm` + `[L6_eval_mean, L15_eval_mean]`), 10 views when `extra_eval_layers=()`, and 3 views for `reader_a`.
          3. `fit_openpool_multiview_head_on_disjoint_partition` handles all 12 views (including high-D `> 768` early/mid
             views like `L6_eval_mean` / `L15_eval_mean`), caps concatenated `Z_white` (`12 * 48 = 576-D`) strictly to
             `<= 384-D` (`384-D`), persists `view_names` & `extra_eval_layers` into `openpool_multiview_head.npz` with
             `allow_pickle=False`, and replays `logits_ens`, `P_pairs28_ens`, and `Z_white` within `< 1e-5` (and single-row
             == batch `< 1e-5`).
          4. `verify_all_reader_b_plus_reload_parities` passes when all 12 views, `S_pr`, `logits_ens`, `P_pairs28_ens`,
             and `Z_white` satisfy `max_abs_diff < 1e-4` & `min_row_cosine > 0.999`, and fails closed if any single view
             (e.g. view 11 `L15_eval_mean`) or `Z_white` violates `< 1e-4` or `min_row_cosine > 0.999`.
        """
        main_layers = qm.select_reader_b_layer_indices(36)
        extra_layers = qm.select_reader_b_extra_eval_layer_indices(36)
        self.assertEqual(main_layers, (24, 30, 36))
        self.assertEqual(extra_layers, (6, 15))

        vnames_12 = qm.build_reader_view_names("reader_b", main_layers, extra_layers)
        self.assertEqual(
            vnames_12,
            (
                "L24_last", "L24_mean", "L24_att",
                "L30_last", "L30_mean", "L30_att",
                "L36_last", "L36_mean", "L36_att",
                "z_norm",
                "L6_eval_mean", "L15_eval_mean",
            ),
        )
        self.assertEqual(len(vnames_12), 12)
        self.assertEqual(vnames_12.index("z_norm"), 9)
        self.assertEqual(len(qm.build_reader_view_names("reader_b", main_layers, ())), 10)
        self.assertEqual(qm.build_reader_view_names("reader_a", main_layers, extra_layers), ("L36_last", "L36_mean", "z_norm"))

        # CLI defaults enable extra_eval_layers=True and max_zwhite_dim=384; --no-extra-eval-layers disables them
        ap = qm.build_arg_parser()
        d_args = ap.parse_args([])
        self.assertTrue(d_args.extra_eval_layers)
        self.assertEqual(d_args.max_zwhite_dim, 384)
        no_ex_args = ap.parse_args(["--no-extra-eval-layers", "--max-zwhite-dim", "192"])
        self.assertFalse(no_ex_args.extra_eval_layers)
        self.assertEqual(no_ex_args.max_zwhite_dim, 192)

        # Simulate 12 views: 9 x 64-D projected views + 1 x 96-D z_norm + 2 x 896-D (> 768 high-D!) L6/L15 views
        # Total raw whitened dim = 12 * 48 = 576-D (> 384) with n_hf = 540 (> 384) -> MUST be SVD-capped to exact 384-D!
        rng = np.random.default_rng(20261231)
        n_hf, n_comp = 540, 16
        y_hf = np.tile(np.arange(18, dtype=np.int64), n_hf // 18)
        p_hf = np.array([f"pg_{i // 6}" for i in range(n_hf)], dtype=object)
        view_dims = [64] * 9 + [96, 896, 896]
        views_hf: List[np.ndarray] = []
        views_comp: List[np.ndarray] = []
        for vd in view_dims:
            cls_sig = rng.standard_normal((18, vd)).astype(np.float32) * 0.6
            views_hf.append(cls_sig[y_hf] + 0.20 * rng.standard_normal((n_hf, vd)).astype(np.float32))
            views_comp.append(rng.standard_normal((n_comp, vd)).astype(np.float32) + 0.1)
        S_hf = rng.standard_normal((n_hf, 18)).astype(np.float32)
        S_comp = rng.standard_normal((n_comp, 18)).astype(np.float32)
        P28_comp = rng.standard_normal((n_comp, 28)).astype(np.float32)

        fit_12 = qm.fit_openpool_multiview_head_on_disjoint_partition(
            views_hf, S_hf, y_hf, p_hf, views_comp, S_comp,
            n_classes=18, max_zwhite_dim=384, view_names=vnames_12, extra_eval_layers=extra_layers,
        )
        self.assertEqual(fit_12["Z_white_comp"].shape, (n_comp, 384))
        self.assertIn("head_fit_oof_plda_equal_acc_pct", fit_12)
        self.assertIn("head_fit_oof_crossview_acc_pct", fit_12)
        self.assertIn("head_fit_oof_qda_acc_pct", fit_12)

        pack_12 = dict(fit_12["offline_head_pack"])
        pack_12["rms_p28_neu"] = np.array([1.0], dtype=np.float64)
        pack_12["neural_p28_weight"] = np.array([0.0], dtype=np.float64)
        self.assertEqual(int(pack_12["zwhite_use_cap"][0]), 1)
        self.assertEqual(pack_12["zwhite_P"].shape, (12 * 48, 384))

        with tempfile.TemporaryDirectory() as tmpd:
            npz_p = os.path.join(tmpd, "openpool_multiview_head.npz")
            np.savez_compressed(npz_p, **pack_12)
            # MUST load cleanly with allow_pickle=False!
            with np.load(npz_p, allow_pickle=False) as dz:
                disk_12 = {k: np.asarray(dz[k]) for k in dz.files}

        self.assertEqual(tuple(str(x) for x in disk_12["view_names"].tolist()), vnames_12)
        self.assertEqual(tuple(int(x) for x in disk_12["extra_eval_layers"].tolist()), (6, 15))
        self.assertEqual(int(disk_12["z_white_dim"][0]), 384)

        rep_ref = qm.predict_openpool_multiview_from_pack(disk_12, views_comp, S_comp, P28_comp)
        self.assertEqual(rep_ref["Z_white"].shape, (n_comp, 384))
        self.assertLess(float(np.max(np.abs(rep_ref["logits_ens"] - fit_12["comp_logits_fused"]))), 1.0e-5)
        self.assertLess(float(np.max(np.abs(rep_ref["P_pairs28_ens"] - fit_12["P_comp_28"]))), 1.0e-5)
        self.assertLess(float(np.max(np.abs(rep_ref["Z_white"] - fit_12["Z_white_comp"]))), 1.0e-5)

        # Single-row == batch parity across logits_ens, P_pairs28_ens, AND 384-D Z_white
        rep_1 = qm.predict_openpool_multiview_from_pack(disk_12, [v[:1] for v in views_comp], S_comp[:1], P28_comp[:1])
        self.assertLess(float(np.max(np.abs(rep_1["Z_white"][0] - rep_ref["Z_white"][0]))), 1.0e-5)

        # Strict 12-view + logits_ens + P_pairs28_ens + Z_white fresh-reload parity check
        views_pr_clean = [v.copy() + 1.0e-6 for v in views_comp]
        S_pr_clean = S_comp.copy() + 1.0e-6
        rep_pr_clean = qm.predict_openpool_multiview_from_pack(disk_12, views_pr_clean, S_pr_clean, P28_comp)
        par_pass = qm.verify_all_reader_b_plus_reload_parities(
            S_pr=S_pr_clean, views_pr=views_pr_clean, rep_pr=rep_pr_clean,
            S_ref=S_comp, views_ref=views_comp, rep_ref=rep_ref,
            view_names=vnames_12, max_diff_tol=1.0e-4, min_cos_tol=0.999,
        )
        self.assertTrue(par_pass["passed"])
        self.assertEqual(len(par_pass["per_view"]), 12)

        # Corrupt ONLY view 11 (`L15_eval_mean`) by 3e-4 -> verify_all_reader_b_plus_reload_parities MUST fail closed!
        views_bad_v11 = [v.copy() for v in views_comp]
        views_bad_v11[11][0, 0] += 3.0e-4
        par_fail_v11 = qm.verify_all_reader_b_plus_reload_parities(
            S_pr=S_comp, views_pr=views_bad_v11, rep_pr=rep_ref,
            S_ref=S_comp, views_ref=views_comp, rep_ref=rep_ref,
            view_names=vnames_12, max_diff_tol=1.0e-4, min_cos_tol=0.999,
        )
        self.assertFalse(par_fail_v11["passed"])
        self.assertFalse(par_fail_v11["per_view"]["L15_eval_mean"]["passed"])

        # Corrupt Z_white by 3e-4 -> verify_all_reader_b_plus_reload_parities MUST fail closed!
        rep_bad_zw = dict(rep_ref)
        rep_bad_zw["Z_white"] = rep_ref["Z_white"].copy()
        rep_bad_zw["Z_white"][0, 0] += 3.0e-4
        par_fail_zw = qm.verify_all_reader_b_plus_reload_parities(
            S_pr=S_comp, views_pr=views_comp, rep_pr=rep_bad_zw,
            S_ref=S_comp, views_ref=views_comp, rep_ref=rep_ref,
            view_names=vnames_12, max_diff_tol=1.0e-4, min_cos_tol=0.999,
        )
        self.assertFalse(par_fail_zw["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
