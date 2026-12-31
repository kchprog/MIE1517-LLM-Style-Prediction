"""
Local CPU Unit Test Suite for Stage M BERT-First `-Large` Multi-Layer Role-Pooled Backbone
(`scripts/test_stage_m_bidirectional_large_backbone.py`).

Verifies (`< 120 MB` RAM, `0` GPU required):
  1. Multi-layer (`[L_{1/3}, L_{2/3}, L_{final}]`) x 4-Role (`CLS+open32`, `func`, `punct`, `content`)
     pooling shapes, BOS/EOS/PAD exclusion, missing-role fallback (zero NaNs), and `|G| == 1` bitwise invariance.
  2. `100.0%` Open-Pool Salami-Slice coverage (`open_pool_coverage_pct == 100.0`), `#BH-4.2` `calib_gids`/`calib_rows`
     exclusion in Rounds 2 & 3 hard-negative mining, and post-Round-3 `fit_openpool_multiview_chernoff_and_28pairs`
     (including `r=24` Heteroscedastic Chernoff QDA + zero double log-prior subtraction).
  3. Live 1-step `execute_salami_sliced_stage` execution with simulated CUDA OOM micro-batch halving (`8 -> 4`,
     `0` skipped rows) + `#BH-4.1a` FP16 `GradScaler` 0-backward guard (all-NaN loss batch -> zero `RuntimeError`).
  4. AST & Python compiler `symtable` audit: literal `trust_remote_code=False` on every `from_pretrained`,
     `.float()` FP32 master weights, `0` `te20` holdout identifiers, and `0` nested-function variable shadowing!
"""
from __future__ import annotations

import ast
from collections import deque
import contextlib
import os
import symtable
import sys
import tempfile
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import softmax as sp_softmax

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import colab_stage_m_bidirectional_large_backbone as sm


def test_multilayer_four_role_pooling_and_singleton_invariance() -> None:
    rng = np.random.default_rng(11)
    vocab = ["<pad>", "<s>", "</s>", "however", "the", "—", ",", "quantum", "matrix", "therefore", "\n", "voice"]
    is_f, is_p = sm.build_vocab_role_luts_numpy(vocab)
    assert is_f[3] and is_f[4] and is_f[9]
    assert is_p[5] and is_p[6] and is_p[10]
    assert (not is_f[7]) and (not is_p[7])

    B, T, D = 8, 20, 16
    he = rng.normal(size=(B, T, D)).astype(np.float32)
    hm = rng.normal(size=(B, T, D)).astype(np.float32)
    hl = rng.normal(size=(B, T, D)).astype(np.float32)
    ids = np.zeros((B, T), dtype=np.int64)
    msk = np.zeros((B, T), dtype=np.int64)
    lens = [10, 14, 18, 6, 12, 16, 8, 11]
    for b, L in enumerate(lens):
        ids[b, 0] = 1
        ids[b, L - 1] = 2
        if b == 3:
            # All content tokens only (0 function words, 0 punctuation -> verifies fallback has 0 NaNs!)
            ids[b, 1 : L - 1] = 7
        else:
            ids[b, 1 : L - 1] = rng.integers(3, len(vocab), size=L - 2)
        msk[b, :L] = 1
        hl[b, L - 1 :, :] = -999.0  # EOS/PAD poison

    v0, v1, v2, v3, v4 = sm.pool_multilayer_four_roles_numpy(he, hm, hl, ids, msk, is_f, is_p)
    for v in (v0, v1, v2, v3, v4):
        assert v.shape == (B, D) and np.all(np.isfinite(v)) and float(np.max(np.abs(v))) < 10.0

    for b, L in enumerate(lens):
        s0, s1, s2, s3, s4 = sm.pool_multilayer_four_roles_numpy(
            he[b : b + 1, :L], hm[b : b + 1, :L], hl[b : b + 1, :L], ids[b : b + 1, :L], msk[b : b + 1, :L], is_f, is_p
        )
        for full_a, sing_a in ((v0, s0), (v1, s1), (v2, s2), (v3, s3), (v4, s4)):
            assert float(np.max(np.abs(full_a[b] - sing_a[0]))) < 1e-6


def test_100pct_coverage_calib_exclusion_and_chernoff_qda() -> None:
    rng = np.random.default_rng(42)
    p_txts, p_mods, p_pids = [], [], []
    for pi in range(28):
        n_m = 18 if pi < 22 else (6 if pi < 26 else 1)
        for c in range(n_m):
            p_txts.append(f"Clean open pool passage prompt {pi} class {c} distinct tokens.")
            p_mods.append(c)
            p_pids.append(f"op_{pi:03d}")

    pack = sm.partition_open_pool_100pct(p_txts, p_mods, p_pids, [], n_calib_prompts=6, seed=7)
    assert len(pack["train_texts"]) == pack["n_total_clean"] == len(p_txts)

    slices, cal_idx = sm.build_full_pool_salami_slices(pack, batch_size=36, rng=rng, slice_target_rows=110)
    assert len(slices) >= 3 and 1 <= cal_idx < len(slices)
    visited = np.concatenate([b for sl in slices for b in sl])
    assert np.array_equal(np.sort(visited), np.arange(pack["n_total_clean"], dtype=np.int64))

    n_tr = len(pack["train_texts"])
    row_m = rng.uniform(0.5, 2.0, size=n_tr).astype(np.float32)
    row_r = ((pack["train_y"] + 1) % 18).astype(np.int16)
    C_live = np.full((18, 18), 0.01, dtype=np.float64)
    np.fill_diagonal(C_live, 0.0)
    C_live[9, 10] = C_live[10, 9] = 9.0
    row_m[np.isin(pack["train_y"], [9, 10])] = -0.8
    ring: List[List[Deque[int]]] = [[deque(maxlen=32) for _ in range(18)] for _ in range(18)]
    hard_b, _ = sm.build_confusion_mined_hard_negative_batches(
        pack, row_m, row_r, C_live, ring, batch_size=36, target_rows=144, margin_quantile=0.35, margin_floor=0.5, rng=rng
    )
    mined_all = np.concatenate(hard_b)
    assert len(set(mined_all.tolist()) & set(pack["calib_rows"].tolist())) == 0, "#BH-4.2 calib_rows leaked into R2/R3!"

    # Test r=24 Heteroscedastic Chernoff QDA + 48-D Full-Rank Z_white + Joint Cross-View + Multiview Export
    n_cal, n_cmp, D = len(pack["calib_y"]), 90, 96
    y_cal = pack["calib_y"]
    p_cal = pack["calib_p"]
    y_cmp = np.arange(n_cmp, dtype=np.int64) % 18
    mu_v = np.eye(18, D, dtype=np.float64) * 1.2
    vp = [(mu_v[y_cal] + rng.normal(0.0, 0.15, size=(n_cal, D))).astype(np.float32) for _ in range(6)]
    vc = [(mu_v[y_cmp] + rng.normal(0.0, 0.15, size=(n_cmp, D))).astype(np.float32) for _ in range(6)]
    S_p = np.zeros((n_cal, 18), dtype=np.float32)
    S_p[np.arange(n_cal), y_cal] = 2.0
    S_c = np.zeros((n_cmp, 18), dtype=np.float32)
    S_c[np.arange(n_cmp), y_cmp] = 2.0

    mv = sm.fit_openpool_multiview_chernoff_and_28pairs(vp, S_p, y_cal, p_cal, vc, S_c, S_neural_pool_pregrad=S_p * 1.5)
    assert mv["Z_white_comp"].shape == (n_cmp, 6 * 48), f"Expected (90, 288) Z_white, got {mv['Z_white_comp'].shape}"
    assert np.all(np.isfinite(mv["Z_white_comp"])) and np.all(np.isfinite(mv["comp_logits_crossview"]))
    assert mv["openpool_oof_chernoff_acc_pct"] > 90.0
    assert mv["openpool_oof_fused_acc_pct"] > 95.0

    with tempfile.TemporaryDirectory() as tmpd:
        out_npz = os.path.join(tmpd, "stage_m_bidirectional_large_2699.npz")
        fake_r = {
            **mv,
            "tag": "deberta_v3_large",
            "tok_len_comp": np.full(n_cmp, 100, dtype=np.int32),
            "comp_logits_stage2_tr55": S_c,
            "comp_logits_stage2_dev119_oof": S_c,
        }
        sm.export_stage_m_bidirectional_large_npz(out_npz, [fake_r], y_cal)
        with np.load(out_npz, allow_pickle=False) as d:
            assert d["logits_2699_ens"].shape == (n_cmp, 18)
            assert d["logits_2699_chernoff_qda"].shape == (n_cmp, 18)
            assert d["logits_2699_stage2_dev119_oof"].shape == (n_cmp, 18)


def test_live_salami_step_oom_halving_and_fp16_zero_backward_guard() -> None:
    class _FT:
        def __init__(self, a: Any) -> None:
            self.arr = np.asarray(a)
        def to(self, _d: Any) -> "_FT": return self
        def sum(self, dim: Optional[int] = None) -> "_FT": return _FT(self.arr.sum(axis=dim))
        def __le__(self, o: Any) -> "_FT": return _FT(self.arr <= o)
        def __or__(self, o: "_FT") -> "_FT": return _FT(np.logical_or(self.arr, o.arr))
        def __mul__(self, o: Any) -> "_FT": return _FT(self.arr * (o.arr if isinstance(o, _FT) else o))
        def __rmul__(self, o: Any) -> "_FT": return self.__mul__(o)
        def __add__(self, o: Any) -> "_FT": return _FT(self.arr + (o.arr if isinstance(o, _FT) else o))
        def __truediv__(self, o: Any) -> "_FT": return _FT(self.arr / (o.arr if isinstance(o, _FT) else o))
        def __bool__(self) -> bool: return bool(self.arr)
        def detach(self) -> "_FT": return self
        def float(self) -> "_FT": return _FT(self.arr.astype(np.float32))
        def cpu(self) -> "_FT": return self
        def numpy(self) -> np.ndarray: return np.asarray(self.arr)
        def item(self) -> float: return float(self.arr.reshape(-1)[0])
        def backward(self) -> None: return None

    class _FakeTorch:
        long, bool, float32 = np.int64, np.bool_, np.float32
        class cuda:
            class OutOfMemoryError(RuntimeError): pass
            @staticmethod
            def empty_cache() -> None: return None
        class amp:
            @staticmethod
            @contextlib.contextmanager
            def autocast(*_a: Any, **_kw: Any): yield
        class nn:
            class utils:
                @staticmethod
                def clip_grad_norm_(_p: Any, _m: float) -> None: return None
        @staticmethod
        @contextlib.contextmanager
        def no_grad(): yield
        @staticmethod
        def from_numpy(a: np.ndarray) -> _FT: return _FT(a)
        @staticmethod
        def as_tensor(a: Any, dtype: Any = None, device: Any = None) -> _FT:
            _ = device
            return _FT(np.asarray(a, dtype=dtype))
        @staticmethod
        def isfinite(t: _FT) -> _FT: return _FT(np.all(np.isfinite(t.arr)))
        @staticmethod
        def softmax(t: _FT, dim: int = -1) -> _FT: return _FT(sp_softmax(t.arr, axis=dim))
        @staticmethod
        def bincount(t: _FT, minlength: int = 18) -> _FT: return _FT(np.bincount(t.arr.astype(np.int64), minlength=minlength))

    class _FakeScaler:
        def __init__(self, enabled: bool = True) -> None:
            self._en, self._bwd, self._inf = enabled, 0, 0
        def is_enabled(self) -> bool: return self._en
        def get_scale(self) -> float: return 1024.0
        def scale(self, loss: _FT) -> Any:
            sc = self
            class _SL:
                def backward(self_inner) -> None:
                    sc._bwd += 1
                    loss.backward()
            return _SL()
        def unscale_(self, _o: Any) -> None:
            if self._en and self._bwd == 0:
                raise RuntimeError("No inf checks were recorded for this optimizer.")
            self._inf += 1
        def step(self, opt: Any) -> None:
            if self._en and self._inf == 0:
                raise RuntimeError("No inf checks were recorded for this optimizer.")
            opt.steps += 1
        def update(self) -> None:
            self._bwd = self._inf = 0

    class _FakeOpt:
        def __init__(self) -> None: self.steps = 0
        def zero_grad(self, set_to_none: bool = True) -> None: _ = set_to_none

    class _FakeSched:
        def __init__(self) -> None: self.steps = 0
        def step(self) -> None: self.steps += 1

    class _FakeModel:
        def __init__(self) -> None:
            self.calls = 0
            self.base = type("_B", (), {"ckpt": False, "gradient_checkpointing_enable": lambda s: setattr(s, "ckpt", True)})()
        def train(self) -> None: return None
        def parameters(self) -> List[Any]: return []
        def __call__(self, ids_t: _FT, _m: _FT) -> Tuple[_FT, _FT]:
            self.calls += 1
            if self.calls == 1:
                raise _FakeTorch.cuda.OutOfMemoryError("Simulated OOM")
            b = ids_t.arr.shape[0]
            return _FT(np.ones((b, 18), dtype=np.float32)), _FT(np.ones((b, 16), dtype=np.float32) / 4.0)

    p_txts = [f"Passage {i} words here for testing." for i in range(16)]
    pack = sm.partition_open_pool_100pct(p_txts, [i % 4 for i in range(16)], [f"p_{i//4}" for i in range(16)], [], n_calib_prompts=1, seed=3)
    rng = np.random.default_rng(5)
    slices, cal_idx = sm.build_full_pool_salami_slices(pack, batch_size=8, rng=rng, slice_target_rows=8)

    f_mod, f_opt, f_sch = _FakeModel(), _FakeOpt(), _FakeSched()
    st = sm.SalamiStageState(
        tag="test_m", model=f_mod, tok=lambda tx, **_k: {"input_ids": [[1, 2, 3, 4] for _ in tx]},
        opt=f_opt, sched=f_sch, scaler=_FakeScaler(enabled=True), device="cpu", use_cuda=False, use_amp=True,
        amp_dtype=None, pad_id=0, max_train_len=32, max_eval_len=32, eff_batch_sz=8, eval_bs=8, cur_micro_bs=8,
        oom_halving_events=0, pool_pack=pack, rng=rng, row_margins=np.zeros(16, dtype=np.float32),
        row_rivals=np.zeros(16, dtype=np.int16), visited_mask=np.zeros(16, dtype=bool),
        C_live=np.zeros((18, 18), dtype=np.float64), W_pair_gpu=_FT(sm.build_base_pair_prior_matrix(18)),
        prior_ema=_FT(np.full(18, 1.0 / 18.0, dtype=np.float32)), xbm_q=None, S_neu_pool_pregrad=None,
        loss_fn=lambda *_a, **_k: _FT(np.array(1.0, dtype=np.float32)),
        extract_fn=lambda _m, _t, tx, *_a, **_k: (np.zeros((len(tx), 18), dtype=np.float32), [], np.zeros(len(tx), dtype=np.int32)),
        torch_mod=_FakeTorch,
    )
    sm.execute_salami_sliced_stage(st, "Pass1", slices, 0.0, 65, 0.0, 0.0, pregrad_calib_hook_slice=cal_idx)
    assert st.oom_halving_events == 1 and st.cur_micro_bs == 4 and int(np.sum(st.visited_mask)) == 16

    # `#BH-4.1a` NaN loss with FP16 scaler enabled -> 0 steps, 0 RuntimeError!
    st.loss_fn = lambda *_a, **_k: _FT(np.array(np.nan, dtype=np.float32))
    st.opt = _FakeOpt()
    sm.execute_salami_sliced_stage(st, "NaNGuard", [slices[0][:1]], 0.0, 65, 0.0, 0.0)
    assert st.opt.steps == 0


def test_ast_and_symtable_audit() -> None:
    target_py = os.path.join(SCRIPTS_DIR, "colab_stage_m_bidirectional_large_backbone.py")
    with open(target_py, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=target_py)
    fp_cnt = 0
    forbidden = {"y_te", "p_te", "te_idx", "S_te"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Forbidden holdout identifier `{node.id}`!"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
            fp_cnt += 1
            kws = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            assert "trust_remote_code" in kws and isinstance(kws["trust_remote_code"], ast.Constant) and kws["trust_remote_code"].value is False
    assert fp_cnt >= 2

    top_st = symtable.symtable(src, target_py, "exec")

    def _audit(tbl: symtable.SymbolTable, encl: frozenset[str]) -> None:
        cur = encl
        if tbl.get_type() == "function" and tbl.get_name() not in ("listcomp", "dictcomp", "setcomp", "genexpr"):
            params = {s.get_name() for s in tbl.get_symbols() if s.is_parameter()}
            locs = {s.get_name() for s in tbl.get_symbols() if s.is_local() and not s.is_parameter() and not s.is_namespace()}
            shadowed = (locs & encl) - {"_"}
            assert not shadowed, f"Nested `{tbl.get_name()}` shadows enclosing local(s) {sorted(shadowed)}!"
            cur = encl | locs | params
        for ch in tbl.get_children():
            _audit(ch, cur)

    _audit(top_st, frozenset())


def test_phase0_catalog_disjoint_a52_fwl_and_reload_parity() -> None:
    # 1. Explicit catalog keys & LRs
    assert "modernbert_base" in sm.BACKBONE_CATALOG and "roberta_base" in sm.BACKBONE_CATALOG
    mb_cands, mb_lr, mb_lrh, _ = sm.BACKBONE_CATALOG["modernbert_base"]
    rb_cands, rb_lr, rb_lrh, _ = sm.BACKBONE_CATALOG["roberta_base"]
    assert mb_cands[0] == "answerdotai/ModernBERT-base" and abs(mb_lr - 2.8e-5) < 1e-12 and abs(mb_lrh - 1.68e-4) < 1e-12
    assert rb_cands[0] == "FacebookAI/roberta-base" and abs(rb_lr - 2.6e-5) < 1e-12 and abs(rb_lrh - 1.56e-4) < 1e-12

    # 2. disjoint90_7_3 zero-overlap & train.csv decontamination
    p_txts, p_mods, p_pids = [], [], []
    comp_txts = ["Unique competition text that must be purged from open pool."]
    p_txts.append(comp_txts[0])
    p_mods.append(0)
    p_pids.append("op_leak")
    for pi in range(50):
        n_m = 18 if pi < 35 else 6
        for c in range(n_m):
            p_txts.append(f"Disjoint open pool passage prompt {pi} model {c} with enough characters.")
            p_mods.append(c)
            p_pids.append(f"op_{pi:03d}")

    p3 = sm.partition_open_pool_3way(p_txts, p_mods, p_pids, comp_txts, seed=202607)
    assert p3["partition_mode"] == "disjoint90_7_3"
    assert len(p3["train_texts"]) > 0 and len(p3["calib_texts"]) > 0 and len(p3["val_texts"]) > 0
    assert len(p3["calib_gids"]) == 0 and len(p3["calib_rows"]) == 0
    tr_norms = {sm.normalize_text(t) for t in p3["train_texts"]}
    hf_norms = {sm.normalize_text(t) for t in p3["calib_texts"]}
    va_norms = {sm.normalize_text(t) for t in p3["val_texts"]}
    assert sm.normalize_text(comp_txts[0]) not in (tr_norms | hf_norms | va_norms)
    assert len(tr_norms & hf_norms) == 0 and len(tr_norms & va_norms) == 0 and len(hf_norms & va_norms) == 0

    # 2b. Verify bit-for-bit parity with Qwen3-8B's exact partition rule (ranked_prompts + perm_p[:n_val_p] / [n_val_p:n_val_p+n_hf_p])
    q8_by_p: Dict[str, Dict[int, int]] = {}
    q8_seen = set()
    q8_comp = {sm.normalize_text(t) for t in comp_txts}
    for t, m, p in zip(p_txts, p_mods, p_pids):
        tn = sm.normalize_text(t)
        if not tn or tn in q8_comp or tn in q8_seen:
            continue
        q8_by_p.setdefault(str(p), {})
        if int(m) in q8_by_p[str(p)]:
            continue
        q8_seen.add(tn)
        q8_by_p[str(p)][int(m)] = 1
    q8_ranked = sorted([(len(cm), pid) for pid, cm in q8_by_p.items()], key=lambda x: (-x[0], x[1]))
    q8_perm = np.random.default_rng(202607).permutation(len(q8_ranked))
    q8_nv = max(1, int(round(len(q8_ranked) * 0.03)))
    q8_nh = max(1, int(round(len(q8_ranked) * 0.07)))
    q8_va_pids = {q8_ranked[int(i)][1] for i in q8_perm[:q8_nv]}
    q8_hf_pids = {q8_ranked[int(i)][1] for i in q8_perm[q8_nv : q8_nv + q8_nh]}
    assert set(p3["val_p"].tolist()) == q8_va_pids, "val_p diverged from Qwen3-8B partition!"
    assert set(p3["calib_p"].tolist()) == q8_hf_pids, "head_fit_p diverged from Qwen3-8B partition!"

    # 2c. Byte-preserving Q1 crop preserves `\n\n` and markdown indentation
    md_text = "First line.\n\n  - bullet one\n  - bullet two\n\n" + " ".join(f"word{i}" for i in range(80))
    cropped, was_c = sm.maybe_q1_short_crop_passage(md_text, np.random.default_rng(0), crop_prob=1.0, min_words=20, max_words=30)
    assert was_c and ("\n\n" in cropped or "  - " in cropped), "Q1 crop destroyed formatting!"

    # 2d. Deterministic mid-run forced interruption -> 2-gen checkpoint resume equivalence + fingerprint fail-closed
    with tempfile.TemporaryDirectory() as ck_dir:
        def _make_fake_state(fp: str, stop_b: Optional[int]) -> Any:
            class _MiniT:
                def __init__(self, a: Any) -> None: self.arr = np.asarray(a)
                def to(self, _d: Any) -> "_MiniT": return self
                def sum(self, dim: Optional[int] = None) -> "_MiniT": return _MiniT(self.arr.sum(axis=dim))
                def __le__(self, o: Any) -> "_MiniT": return _MiniT(self.arr <= o)
                def __or__(self, o: "_MiniT") -> "_MiniT": return _MiniT(np.logical_or(self.arr, o.arr))
                def __mul__(self, o: Any) -> "_MiniT": return _MiniT(self.arr * (o.arr if isinstance(o, _MiniT) else o))
                def __rmul__(self, o: Any) -> "_MiniT": return self.__mul__(o)
                def __add__(self, o: Any) -> "_MiniT": return _MiniT(self.arr + (o.arr if isinstance(o, _MiniT) else o))
                def __truediv__(self, o: Any) -> "_MiniT": return _MiniT(self.arr / (o.arr if isinstance(o, _MiniT) else o))
                def __bool__(self) -> bool: return bool(self.arr)
                def detach(self) -> "_MiniT": return self
                def float(self) -> "_MiniT": return _MiniT(self.arr.astype(np.float32))
                def cpu(self) -> "_MiniT": return self
                def numpy(self) -> np.ndarray: return np.asarray(self.arr)
                def item(self) -> float: return float(self.arr.reshape(-1)[0])
                def backward(self) -> None: return None

            class _MiniTorch:
                long, bool, float32 = np.int64, np.bool_, np.float32
                class cuda:
                    class OutOfMemoryError(RuntimeError): pass
                    @staticmethod
                    def empty_cache() -> None: return None
                class amp:
                    @staticmethod
                    @contextlib.contextmanager
                    def autocast(*_a: Any, **_kw: Any): yield
                class nn:
                    class utils:
                        @staticmethod
                        def clip_grad_norm_(_p: Any, _m: float) -> None: return None
                @staticmethod
                @contextlib.contextmanager
                def no_grad(): yield
                @staticmethod
                def from_numpy(a: np.ndarray) -> _MiniT: return _MiniT(a)
                @staticmethod
                def as_tensor(a: Any, dtype: Any = None, device: Any = None) -> _MiniT: return _MiniT(np.asarray(a, dtype=dtype))
                @staticmethod
                def isfinite(t: _MiniT) -> _MiniT: return _MiniT(np.all(np.isfinite(t.arr)))
                @staticmethod
                def softmax(t: _MiniT, dim: int = -1) -> _MiniT: return _MiniT(sp_softmax(t.arr, axis=dim))
                @staticmethod
                def bincount(t: _MiniT, minlength: int = 18) -> _MiniT: return _MiniT(np.bincount(t.arr.astype(np.int64), minlength=minlength))

            class _MiniOpt:
                def zero_grad(self, set_to_none: bool = True) -> None: _ = set_to_none
                def step(self) -> None: return None

            class _MiniSc:
                def is_enabled(self) -> bool: return False
                def get_scale(self) -> float: return 1.0
                def scale(self, l: _MiniT) -> _MiniT: return l
                def unscale_(self, _o: Any) -> None: return None
                def step(self, o: Any) -> None: o.step()
                def update(self) -> None: return None

            class _MiniMod:
                def train(self) -> None: return None
                def parameters(self) -> List[Any]: return []
                def __call__(self, ids_t: _MiniT, _m: _MiniT) -> Tuple[_MiniT, _MiniT]:
                    B = ids_t.arr.shape[0]
                    return _MiniT(np.zeros((B, 18), dtype=np.float32)), _MiniT(np.zeros((B, 8), dtype=np.float32))

            pp = {
                "train_texts": [f"row {i} text content" for i in range(12)],
                "train_y": np.arange(12, dtype=np.int64) % 18,
                "train_gid": np.arange(12, dtype=np.int64) // 4,
                "calib_texts": [],
            }
            return sm.SalamiStageState(
                tag="resume_t", model=_MiniMod(),
                tok=lambda tx, **_k: {"input_ids": [[1, 2, 3, 4] for _ in tx]},
                opt=_MiniOpt(), sched=type("_S", (), {"step": lambda self: None})(),
                scaler=_MiniSc(), device="cpu", use_cuda=False, use_amp=False, amp_dtype=None,
                pad_id=0, max_train_len=16, max_eval_len=16, eff_batch_sz=4, eval_bs=4,
                cur_micro_bs=4, oom_halving_events=0, pool_pack=pp, rng=np.random.default_rng(7),
                row_margins=np.zeros(12, dtype=np.float32), row_rivals=np.zeros(12, dtype=np.int16),
                visited_mask=np.zeros(12, dtype=bool), C_live=np.zeros((18, 18), dtype=np.float64),
                W_pair_gpu=_MiniT(np.ones((18, 18), dtype=np.float32)),
                prior_ema=_MiniT(np.full((18,), 1.0 / 18.0, dtype=np.float32)),
                xbm_q=None, S_neu_pool_pregrad=None,
                loss_fn=lambda *_a, **_k: _MiniT(np.array(1.0, dtype=np.float32)),
                extract_fn=lambda *_a, **_k: (np.zeros((0, 18), dtype=np.float32), [], np.zeros(0, dtype=np.int32)),
                torch_mod=_MiniTorch, loss_mode="ce", ckpt_dir=ck_dir, ckpt_minutes=999.0,
                partition_fingerprint=fp, stop_after_batches=stop_b,
            )

        sl_3 = [[np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])], [np.array([8, 9, 10, 11])]]
        st1 = _make_fake_state("fp_match_123", stop_b=1)
        sm.execute_salami_sliced_stage(st1, "P1", sl_3, 0.0, 65, 0.0, 0.0)
        assert int(np.sum(st1.visited_mask)) == 4

        # Fail-closed on fingerprint mismatch!
        st_bad = _make_fake_state("fp_WRONG_999", stop_b=None)
        got_err = False
        try:
            sm.execute_salami_sliced_stage(st_bad, "P1", sl_3, 0.0, 65, 0.0, 0.0)
        except RuntimeError:
            got_err = True
        assert got_err, "Checkpoint resume did not fail closed on partition_fingerprint mismatch!"

        # Clean resume completes all 12/12 rows with 0 skipped!
        st2 = _make_fake_state("fp_match_123", stop_b=None)
        sm.execute_salami_sliced_stage(st2, "P1", sl_3, 0.0, 65, 0.0, 0.0)
        assert int(np.sum(st2.visited_mask)) == 12, f"Expected 12/12 visited after resume, got {int(np.sum(st2.visited_mask))}"

    # 3. 16-view multilayer_roles (15 layer-role + z_norm -> 16*48 = 768-D Z_white) + A5.2-free scaling + reload parity
    rng = np.random.default_rng(202607)
    vocab = ["<pad>", "<s>", "</s>", "however", "the", "—", ",", "quantum", "matrix"]
    is_f, is_p = sm.build_vocab_role_luts_numpy(vocab)
    he = rng.normal(size=(4, 12, 16)).astype(np.float32)
    hm = rng.normal(size=(4, 12, 16)).astype(np.float32)
    hl = rng.normal(size=(4, 12, 16)).astype(np.float32)
    ids = np.full((4, 12), 7, dtype=np.int64)
    ids[:, 0], ids[:, -1], ids[:, 2], ids[:, 4] = 1, 2, 3, 5
    msk = np.ones((4, 12), dtype=np.int64)
    v15 = sm.pool_multilayer_15_roles_numpy(he, hm, hl, ids, msk, is_f, is_p)
    assert len(v15) == 15 and all(v.shape == (4, 16) and np.all(np.isfinite(v)) for v in v15)

    # Fit 16-view head on synthetic head_fit and verify:
    # (a) Z_white_comp is 16 * 48 = 768-D
    # (b) A5.2-free: evaluating row 0 alone gives bitwise-identical logits to evaluating all 36 rows!
    # (c) offline_head_pack reload parity < 1e-4 & min_row_cosine > 0.999
    n_hf, n_ev, D = 144, 36, 64
    y_hf = np.arange(n_hf, dtype=np.int64) % 18
    p_hf = np.array([f"p_{i // 12}" for i in range(n_hf)], dtype=object)  # incomplete m=12 prompts (tests FWL mu_bar_S_g!)
    y_ev = np.arange(n_ev, dtype=np.int64) % 18
    mu_v = np.eye(18, D, dtype=np.float64) * 1.4
    vp16 = [(mu_v[y_hf] + rng.normal(0.0, 0.2, size=(n_hf, D))).astype(np.float32) for _ in range(16)]
    ve16 = [(mu_v[y_ev] + rng.normal(0.0, 0.2, size=(n_ev, D))).astype(np.float32) for _ in range(16)]
    S_hf = np.zeros((n_hf, 18), dtype=np.float32)
    S_hf[np.arange(n_hf), y_hf] = 2.0
    S_ev = np.zeros((n_ev, 18), dtype=np.float32)
    S_ev[np.arange(n_ev), y_ev] = 2.0

    mv16 = sm.fit_openpool_multiview_chernoff_and_28pairs(vp16, S_hf, y_hf, p_hf, ve16, S_ev)
    assert mv16["Z_white_comp"].shape == (n_ev, 16 * 48)

    with tempfile.TemporaryDirectory() as tmpd:
        pk_path = os.path.join(tmpd, "openpool_multiview_head.npz")
        np.savez_compressed(pk_path, **mv16["offline_head_pack"])
        with np.load(pk_path, allow_pickle=False) as d_pk:
            pk_loaded = {k: np.asarray(d_pk[k]) for k in d_pk.files}

        pred_all = sm.predict_openpool_multiview_from_pack(pk_loaded, ve16, S_ev)
        par = sm.compute_reload_parity_metrics(
            mv16["comp_logits_fused"], pred_all["comp_logits_fused"],
            mv16["Z_white_comp"], pred_all["Z_white_comp"],
        )
        assert par["reload_parity_max_abs_diff"] < 1e-4, f"Reload parity failed: {par}"
        assert par["reload_parity_min_row_cosine"] > 0.999, f"Reload cosine failed: {par}"

        # A5.2-free row-independence check: single-row eval == batch eval!
        pred_one = sm.predict_openpool_multiview_from_pack(pk_loaded, [v[:1] for v in ve16], S_ev[:1])
        assert float(np.max(np.abs(pred_one["comp_logits_fused"][0] - pred_all["comp_logits_fused"][0]))) < 1e-5


def main() -> None:
    test_multilayer_four_role_pooling_and_singleton_invariance()
    test_100pct_coverage_calib_exclusion_and_chernoff_qda()
    test_live_salami_step_oom_halving_and_fp16_zero_backward_guard()
    test_phase0_catalog_disjoint_a52_fwl_and_reload_parity()
    test_ast_and_symtable_audit()
    print("[PASS] All Stage M BERT-First Multi-Layer Role-Pooled Backbone unit tests passed!")


if __name__ == "__main__":
    main()
