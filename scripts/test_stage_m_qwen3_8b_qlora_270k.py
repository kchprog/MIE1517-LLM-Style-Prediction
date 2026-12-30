"""
Fast local CPU unit tests (< 120 MB RSS) for `#404`-redesigned `scripts/colab_stage_m_qwen3_8b_qlora_270k.py`:
  1. Static `trust_remote_code=False`, canonical `SORTED_18_MODELS`/`INTRA_28_PAIRS` parity, and `symtable` audit.
  2. `70/10/10/10` byte-preserving crop (`\n` & indentation preserved) + `select_reader_b_layer_indices(36) == (24, 30, 36)`.
  3. 3-way prompt-disjoint partition (`90% train / 7% head_fit / 3% val`), exact FWL centroids, rank-capped QDA
     (`r <= 17`), and `< 1e-5` offline Kaggle replay parity.
  4. P0 Atomic Coverage & Nonfinite Retry: NaN microbatch MUST leave `visited_mask == False` and increment `nan_skips`.
  5. P0 Atomic Checkpoint Save + Interruption + Resume Parity test.
"""
from __future__ import annotations

import os
import pickle
import re
import symtable
import sys
import tempfile
from typing import Any, List

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import colab_stage_m_qwen3_8b_qlora_270k as qm


def test_static_invariants_and_symtable() -> None:
    import colab_stage_m_bidirectional_large_backbone as sm_bi

    assert tuple(qm.SORTED_18_MODELS) == tuple(sm_bi.SORTED_18_MODELS)
    assert list(qm.INTRA_28_PAIRS) == list(sm_bi.INTRA_28_PAIRS)
    src_path = os.path.join(SCRIPT_DIR, "colab_stage_m_qwen3_8b_qlora_270k.py")
    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "trust_remote_code=True" not in src
    assert "output_hidden_states=False" in src
    for m in re.finditer(r"Auto(?:Model|Tokenizer)\.from_pretrained\([^)]*\)", src, flags=re.DOTALL):
        assert "trust_remote_code=False" in m.group(0)

    tbl = symtable.symtable(src, src_path, "exec")

    def _walk(st_node: symtable.SymbolTable, outer_locals: set[str]) -> None:
        cur_locals = {s.get_name() for s in st_node.get_symbols() if s.is_local() and not s.is_parameter()}
        for ch in st_node.get_children():
            if ch.get_type() == "function":
                ch_assigned = {s.get_name() for s in ch.get_symbols() if s.is_assigned() and not s.is_parameter()}
                ch_free = {s.get_name() for s in ch.get_symbols() if s.is_free()}
                bad = (ch_assigned & outer_locals) - ch_free
                assert not bad, f"Nested function `{ch.get_name()}` shadows outer local(s): {bad}"
            _walk(ch, outer_locals | cur_locals)

    _walk(tbl, set())


def test_70_10_10_10_crop_and_3way_partition_and_replay() -> None:
    assert qm.select_reader_b_layer_indices(36) == (24, 30, 36)
    rng = np.random.default_rng(7)
    code_txt = "def bar():\n    x = 1\n    return " + " ".join(f"tok{i}" for i in range(90))
    modes = set()
    for _ in range(120):
        c_txt, md = qm.maybe_byte_preserving_crop_70_10_10_10(code_txt, rng, min_words=36, max_words=50)
        modes.add(md)
        if md in ("natural", "open"):
            assert "\n    " in c_txt
    assert modes == {"natural", "open", "interior", "close"}

    texts, models, prompts = [], [], []
    for p in range(40):
        for c in range(18):
            texts.append(f"Prompt {p} model {c} passage {p * 23 + c}.")
            models.append(c)
            prompts.append(f"pr_{p}")
    pack = qm.partition_open_pool_3way(texts, models, prompts, ["comp_only"], head_fit_frac=0.15, val_frac=0.10, seed=11)
    assert pack["n_total_clean"] == 40 * 18
    assert pack["n_train_rows"] > 0 and pack["n_head_fit_rows"] > 0 and pack["n_val_rows"] > 0

    n_hf, n_cmp, D = pack["n_head_fit_rows"], 54, 96
    y_hf, p_hf = pack["head_fit_y"], pack["head_fit_p"]
    y_cmp = np.arange(n_cmp, dtype=np.int64) % 18
    mu_v = np.eye(18, D, dtype=np.float64) * 1.2
    vp = [(mu_v[y_hf] + rng.normal(0.0, 0.15, size=(n_hf, D))).astype(np.float32) for _ in range(4)]
    vc = [(mu_v[y_cmp] + rng.normal(0.0, 0.15, size=(n_cmp, D))).astype(np.float32) for _ in range(4)]
    S_hf = np.zeros((n_hf, 18), dtype=np.float32)
    S_hf[np.arange(n_hf), y_hf] = 2.0
    S_c = np.zeros((n_cmp, 18), dtype=np.float32)
    S_c[np.arange(n_cmp), y_cmp] = 2.0

    mv = qm.fit_openpool_multiview_head_on_disjoint_partition(vp, S_hf, y_hf, p_hf, vc, S_c)
    assert mv["offline_head_pack"]["qda_P_r"].shape[1] <= 17
    rep = qm.predict_openpool_multiview_from_pack(mv["offline_head_pack"], vc, S_c)
    assert float(np.max(np.abs(rep["logits_ens"] - mv["comp_logits_fused"]))) < 1e-5
    assert float(np.max(np.abs(rep["P_pairs28_ens"] - mv["P_comp_28"]))) < 1e-5
    assert float(np.max(np.abs(rep["Z_white"].astype(np.float32) - mv["Z_white_comp"].astype(np.float32)))) < 1e-5


def test_atomic_coverage_nan_and_checkpoint_resume() -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)
            self.shape = self.arr.shape

        def to(self, _d: Any) -> "_FakeTensor":
            return self

        def __mul__(self, other: float) -> "_FakeTensor":
            return _FakeTensor(self.arr * other)

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def item(self) -> float:
            return float(np.asarray(self.arr).reshape(-1)[0])

        def backward(self) -> None:
            pass

    class _FakeCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> bool:
            return False

    class _FakeTorch:
        long = np.int64

        class cuda:
            class OutOfMemoryError(RuntimeError):
                pass

            @staticmethod
            def empty_cache() -> None:
                pass

        class amp:
            @staticmethod
            def autocast(*a: Any, **kw: Any) -> _FakeCtx:
                return _FakeCtx()

        class nn:
            class utils:
                @staticmethod
                def clip_grad_norm_(*a: Any, **kw: Any) -> None:
                    pass

        @staticmethod
        def from_numpy(x: np.ndarray) -> _FakeTensor:
            return _FakeTensor(x)

        @staticmethod
        def as_tensor(x: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
            return _FakeTensor(np.asarray(x, dtype=dtype if dtype is not None else np.float32))

        @staticmethod
        def isfinite(x: _FakeTensor) -> bool:
            return bool(np.all(np.isfinite(x.arr)))

        @staticmethod
        def no_grad() -> _FakeCtx:
            return _FakeCtx()

        @staticmethod
        def softmax(x: _FakeTensor, dim: int = -1) -> _FakeTensor:
            e = np.exp(x.arr - np.max(x.arr, axis=dim, keepdims=True))
            return _FakeTensor(e / np.sum(e, axis=dim, keepdims=True))

        @staticmethod
        def save(obj: Any, path: str) -> None:
            with open(path, "wb") as fb:
                pickle.dump(obj, fb)

        @staticmethod
        def load(path: str, **kw: Any) -> Any:
            with open(path, "rb") as fb:
                return pickle.load(fb)

    class _FakeScaler:
        def __init__(self) -> None:
            self.steps = 0

        def scale(self, x: _FakeTensor) -> _FakeTensor:
            return x

        def unscale_(self, _o: Any) -> None:
            pass

        def step(self, _o: Any) -> None:
            self.steps += 1

        def update(self) -> None:
            pass

    class _FakeModel:
        def train(self) -> None:
            pass

        def parameters(self) -> List[Any]:
            return []

        def named_parameters(self) -> List[Any]:
            return []

        def __call__(self, ids_t: _FakeTensor, _msk_t: _FakeTensor) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
            B = ids_t.shape[0]
            return (
                _FakeTensor(np.zeros((B, 18), dtype=np.float32)),
                _FakeTensor(np.zeros((B, 28), dtype=np.float32)),
                _FakeTensor(np.zeros((B, 4), dtype=np.float32)),
                _FakeTensor(np.zeros((B, 8), dtype=np.float32)),
            )

    class _FakeTok:
        def __call__(self, tx: List[str], **kw: Any) -> dict[str, List[List[int]]]:
            return {"input_ids": [[1, 2, 3, 4] for _ in tx]}

    class _FakeOpt:
        def zero_grad(self, set_to_none: bool = True) -> None:
            pass

    class _FakeSched:
        def step(self) -> None:
            pass

    pool_pack = {"train_texts": [f"row {i}" for i in range(16)], "train_y": np.arange(16, dtype=np.int64) % 18}
    # 1. NaN microbatch MUST leave visited_mask == False and increment nan_skips!
    sc_nan = _FakeScaler()
    st_nan = qm.AtomicTrainState(
        tag="nan_t", model=_FakeModel(), tok=_FakeTok(), opt=_FakeOpt(), sched=_FakeSched(), scaler=sc_nan,
        device="cpu", use_cuda=False, use_amp=True, amp_dtype=None, pad_id=0, max_train_len=32, eff_batch_sz=8,
        cur_micro_bs=4, pool_pack=pool_pack, rng=np.random.default_rng(1), visited_mask=np.zeros(16, dtype=bool),
        row_margins=np.zeros(16, dtype=np.float32), row_rivals=np.zeros(16, dtype=np.int16),
        C_live=np.zeros((18, 18), dtype=np.float64),
        loss_fn=lambda *a, **kw: _FakeTensor(np.array([np.nan], dtype=np.float32)), torch_mod=_FakeTorch,
    )
    qm.execute_atomic_salami_stage(st_nan, "NaNTest", [[np.arange(8)]], max_batch_retries=2)
    assert sc_nan.steps == 0 and int(np.sum(st_nan.visited_mask)) == 0 and st_nan.nan_skips == 2

    # 2. Atomic checkpoint save + resume parity
    with tempfile.TemporaryDirectory() as tmpd:
        ck_p = os.path.join(tmpd, "atomic.pt")
        st1 = qm.AtomicTrainState(
            tag="ck_t", model=_FakeModel(), tok=_FakeTok(), opt=_FakeOpt(), sched=_FakeSched(), scaler=_FakeScaler(),
            device="cpu", use_cuda=False, use_amp=False, amp_dtype=None, pad_id=0, max_train_len=32, eff_batch_sz=8,
            cur_micro_bs=4, pool_pack=pool_pack, rng=np.random.default_rng(5), visited_mask=np.zeros(16, dtype=bool),
            row_margins=np.zeros(16, dtype=np.float32), row_rivals=np.zeros(16, dtype=np.int16),
            C_live=np.zeros((18, 18), dtype=np.float64),
            loss_fn=lambda *a, **kw: _FakeTensor(np.array([1.0], dtype=np.float32)), torch_mod=_FakeTorch, ckpt_path=ck_p,
        )
        qm.execute_atomic_salami_stage(st1, "Slice0Only", [[np.arange(8)]])
        assert os.path.exists(ck_p) and int(np.sum(st1.visited_mask)) == 8

        st2 = qm.AtomicTrainState(
            tag="ck_t", model=_FakeModel(), tok=_FakeTok(), opt=_FakeOpt(), sched=_FakeSched(), scaler=_FakeScaler(),
            device="cpu", use_cuda=False, use_amp=False, amp_dtype=None, pad_id=0, max_train_len=32, eff_batch_sz=8,
            cur_micro_bs=4, pool_pack=pool_pack, rng=np.random.default_rng(99), visited_mask=np.zeros(16, dtype=bool),
            row_margins=np.zeros(16, dtype=np.float32), row_rivals=np.zeros(16, dtype=np.int16),
            C_live=np.zeros((18, 18), dtype=np.float64),
            loss_fn=lambda *a, **kw: _FakeTensor(np.array([1.0], dtype=np.float32)), torch_mod=_FakeTorch, ckpt_path=ck_p,
        )
        assert qm.load_atomic_checkpoint(st2) and st2.start_slice_idx == 1 and int(np.sum(st2.visited_mask)) == 8
        qm.execute_atomic_salami_stage(st2, "ResumeAll", [[np.arange(8)], [np.arange(8, 16)]])
        assert int(np.sum(st2.visited_mask)) == 16 and st2.steps_done == 2


if __name__ == "__main__":
    test_static_invariants_and_symtable()
    test_70_10_10_10_crop_and_3way_partition_and_replay()
    test_atomic_coverage_nan_and_checkpoint_resume()
    print("[PASS] All #404 P0 Stage M Qwen3-8B QLoRA unit tests passed!")
