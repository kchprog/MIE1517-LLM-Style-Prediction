"""
Local CPU Synthetic Mathematical, Full-270k 100%-Sweep, Live Confusion + XBM Hard-Negative Mining,
Topic-Cancellation PLDA, and AST Zero-Leakage Unit Test Suite for `scripts/colab_stage_k_single_passage_reader.py`
(`scripts/test_stage_k_single_passage_reader.py`).

Runs under `< 110 MB` WorkingSet RAM on local CPU and verifies:
  1. Exact `[early, mid, last, open32, close32]` single-passage pooling & `|G| == 1` bitwise
     row-independence (`N = 12` batch vs `N = 1` single-row inference diff `< 1e-6`).
  2. 100% Full-Pool Sweep (`build_full_pool_epoch_batches` visits 100.0% of all `train_pool` rows
     with 0 drops, including single-row prompts!) + Live Confusion-Weighted `(C_{a,b} + C_{b,a})^{1.25}`
     & Cross-Prompt XBM Impostor Hard-Negative Re-Mining (`build_confusion_mined_hard_negative_batches`)!
  3. Two-Factor Open-Pool Mirror-PLDA (`(Sigma_E + beta_P * Sigma_P)^{-1} mu_c`) prompt-topic
     annihilation on `N = 1, 3, 38, 2699` singletons + `allow_pickle=False` `2,699 x 18` `.npz` export.
  4. Exact `35%` (`crop_prob = 0.35`) `Q1` (`36-65w`) crop rate & bounds, zero-overlap `train.csv`
     purge, and AST Security Audit (`trust_remote_code=False` on every `from_pretrained` & `0` `te20` leaks).
"""
from __future__ import annotations

import ast
from collections import deque
import contextlib
import ctypes
import ctypes.wintypes as wt
import os
import symtable
import sys
import tempfile
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import colab_stage_k_single_passage_reader as sk


def get_process_working_set_mb() -> Tuple[float, float]:
    if os.name != "nt":
        return 0.0, 0.0

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wt.HANDLE
    get_mem = getattr(k32, "K32GetProcessMemoryInfo", ctypes.windll.psapi.GetProcessMemoryInfo)
    get_mem.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
    get_mem.restype = wt.BOOL

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    assert bool(get_mem(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb))
    mb = 1024.0 * 1024.0
    return float(pmc.WorkingSetSize) / mb, float(pmc.PeakWorkingSetSize) / mb


def test_five_window_pooling_and_singleton_invariance() -> None:
    rng = np.random.default_rng(101)
    B, T, D = 12, 80, 16
    he = rng.normal(size=(B, T, D)).astype(np.float32)
    hm = rng.normal(size=(B, T, D)).astype(np.float32)
    hl = rng.normal(size=(B, T, D)).astype(np.float32)
    msk = np.zeros((B, T), dtype=np.int64)
    lens = rng.integers(10, T + 1, size=B)
    for b in range(B):
        msk[b, : int(lens[b])] = 1
        hl[b, 0, :] = 999.0
        hl[b, int(lens[b]) - 1 :, :] = -999.0

    ve, vm, vl, vo, vc = sk.pool_five_windows_numpy(he, hm, hl, msk, open_k=32, close_k=32)
    assert all(np.max(np.abs(arr)) < 10.0 for arr in (ve, vm, vl, vo, vc)), "BOS/EOS or PAD leaked into content pool!"

    for b in range(B):
        L_b = int(lens[b])
        ve1, vm1, vl1, vo1, vc1 = sk.pool_five_windows_numpy(
            he[b : b + 1, :L_b], hm[b : b + 1, :L_b], hl[b : b + 1, :L_b], msk[b : b + 1, :L_b]
        )
        for full_a, sing_a in ((ve, ve1), (vm, vm1), (vl, vl1), (vo, vo1), (vc, vc1)):
            assert float(np.max(np.abs(full_a[b] - sing_a[0]))) < 1e-6


def test_full_pool_100pct_sweep_and_confusion_xbm_hard_negative_miner() -> None:
    rng = np.random.default_rng(404)
    leak_txt = "Competition train.csv passage across all 2699 rows that must be 100% purged!"
    p_txts = [leak_txt]
    p_mods = [0]
    p_pids = ["leak_p"]

    # Include multi-model prompts AND singleton Open-Pool prompts to prove 0 Open-Pool rows are dropped!
    for pi in range(28):
        n_m = 18 if pi < 22 else (6 if pi < 26 else 1)
        for c in range(n_m):
            p_txts.append(f"Open pool clean passage prompt {pi} class {c} distinct content words.")
            p_mods.append(c)
            p_pids.append(f"op_{pi:03d}")

    pack = sk.partition_open_pool_zero_overlap(p_txts, p_mods, p_pids, [leak_txt], n_calib_prompts=6, seed=7)
    assert all("100% purged" not in t for t in pack["train_texts"] + pack["calib_texts"])
    assert len(pack["train_texts"]) == pack["n_total_clean"] == len(p_txts) - 1  # 100.0% of ALL clean rows retained!

    # 1. Verify Pass 1 Salami-Slice Streamer visits 100.0% of ALL clean Open-Pool rows (`0` dropped rows!)
    salami_slices, cal_slice_idx = sk.build_full_pool_salami_slices(pack, batch_size=36, rng=rng, slice_target_rows=110)
    assert len(salami_slices) >= 3 and 1 <= cal_slice_idx < len(salami_slices)
    visited = np.concatenate([b for sl in salami_slices for b in sl])
    assert len(visited) == pack["n_total_clean"]
    assert np.array_equal(np.sort(visited), np.arange(pack["n_total_clean"], dtype=np.int64))
    cov_pct = round(100.0 * len(np.unique(visited)) / float(pack["n_total_clean"]), 4)
    assert cov_pct == 100.0

    # 2. Verify Live Confusion-Weighted `(C_{a,b} + C_{b,a})^{1.25}` + Cross-Prompt XBM Impostor Hard-Negative Miner!
    n_tr = len(pack["train_texts"])
    row_margins = rng.uniform(0.8, 2.5, size=n_tr).astype(np.float32)
    row_rivals = np.zeros(n_tr, dtype=np.int16)

    # Inject severe mistakes specifically on bottleneck pair (9: glm-5.3 <-> 10: glm-5.3-flash) & (0: fable <-> 9: glm-5.3)!
    C_live = np.full((18, 18), 0.01, dtype=np.float64)
    np.fill_diagonal(C_live, 0.0)
    C_live[9, 10] = 8.5
    C_live[10, 9] = 8.0
    C_live[0, 9] = 6.0
    C_live[9, 0] = 5.5

    for idx_r, yc in enumerate(pack["train_y"]):
        if yc in (0, 9, 10):
            row_margins[idx_r] = -0.65
            row_rivals[idx_r] = 10 if yc == 9 else 9
        else:
            row_rivals[idx_r] = (int(yc) + 1) % 18

    impostor_ring: List[List[Deque[int]]] = [[deque(maxlen=32) for _ in range(18)] for _ in range(18)]
    cls10_rows = pack["by_class_train_rows"][10]
    for r10 in cls10_rows[:5]:
        impostor_ring[9][10].append(int(r10))

    W_pair = sk.compute_confusion_pair_weights(C_live, power=1.25)
    assert W_pair[9, 10] > 3.0 * W_pair[1, 15], "Confusion pair weights failed to amplify (9, 10) bottleneck!"

    hard_batches, h_stats = sk.build_confusion_mined_hard_negative_batches(
        pool_pack=pack,
        row_margins=row_margins,
        row_rivals=row_rivals,
        C_live=C_live,
        impostor_ring=impostor_ring,
        batch_size=36,
        target_rows=180,
        margin_quantile=0.30,
        margin_floor=0.50,
        rng=rng,
    )
    assert len(hard_batches) >= 4
    mined_all = np.concatenate(hard_batches)
    # `#BH-4.2(a)`: Verify 0 `calib_rows` / `calib_gids` ever leak into Round-2/3 hard-negative re-mining!
    assert len(set(mined_all.tolist()) & set(pack["calib_rows"].tolist())) == 0, (
        "calib_rows leaked into Round-2/3 hard-negative mining!"
    )
    mined_classes = pack["train_y"][mined_all]
    frac_twin = float(np.mean(np.isin(mined_classes, [0, 9, 10])))
    assert frac_twin > 0.50, f"Hard-negative miner failed to concentrate on confused twin classes (frac={frac_twin:.3f})!"
    assert "glm-5.3 <-> glm-5.3-flash" in h_stats["top6_confusion_weighted_pairs"]

    # `#BH-4.2(b)`: Verify `fit_openpool_multiview_and_28pairs` does NOT double-subtract `log_pi` or mis-scale RMS
    # when Pass-1 `S_neural_pool_pregrad` carries `+1.0 * log_pi` while post-Round-3 `S_neural_pool` & `S_neural_comp`
    # were trained with `prior_adj_tau=0.90` and compressed focal RMS!
    n_cal_t = len(pack["calib_y"])
    n_cmp_t = 90
    y_cal_t = pack["calib_y"]
    p_cal_t = pack["calib_p"]
    pi_skew = np.linspace(0.5, 2.5, 18, dtype=np.float64)
    pi_skew /= np.sum(pi_skew)
    log_pi_skew = np.log(pi_skew) - np.mean(np.log(pi_skew))

    views_p_t = [rng.normal(0.0, 0.2, size=(n_cal_t, 12)).astype(np.float32) for _ in range(6)]
    views_c_t = [rng.normal(0.0, 0.2, size=(n_cmp_t, 12)).astype(np.float32) for _ in range(6)]
    y_cmp_t = np.arange(n_cmp_t, dtype=np.int64) % 18

    S_post_p = np.zeros((n_cal_t, 18), dtype=np.float32)
    S_pre_p = np.zeros((n_cal_t, 18), dtype=np.float32)
    for ri_t, yc_t in enumerate(y_cal_t):
        S_post_p[ri_t, int(yc_t)] = 1.6  # post-Round-3 prior-adjusted & compressed RMS
        S_pre_p[ri_t] = (2.8 * log_pi_skew).astype(np.float32)  # Pass-1 skewed prior & large RMS
        S_pre_p[ri_t, int(yc_t)] += 3.2

    S_post_c = np.zeros((n_cmp_t, 18), dtype=np.float32)
    for ri_t, yc_t in enumerate(y_cmp_t):
        S_post_c[ri_t, int(yc_t)] = 1.6

    mv_res = sk.fit_openpool_multiview_and_28pairs(
        views_pool=views_p_t,
        S_neural_pool=S_post_p,
        y_pool=y_cal_t,
        p_pool=p_cal_t,
        views_comp=views_c_t,
        S_neural_comp=S_post_c,
        S_neural_pool_pregrad=S_pre_p,
        n_classes=18,
    )
    neu_cal_acc = float(np.mean(mv_res["comp_logits_neural"].argmax(axis=1) == y_cmp_t))
    assert neu_cal_acc > 0.98, f"#BH-4.2 double log-prior subtraction corrupted comp_logits_neural (acc={neu_cal_acc})!"


def test_two_factor_openpool_mirror_plda_topic_annihilation_and_export() -> None:
    rng = np.random.default_rng(202)
    n_cls = 18
    D = 32
    voice_mu = np.zeros((n_cls, D), dtype=np.float64)
    for c in range(n_cls):
        voice_mu[c, c] = 0.55
    voice_mu -= voice_mu.mean(axis=0, keepdims=True)

    topic_basis = np.zeros((6, D), dtype=np.float64)
    for k in range(6):
        topic_basis[k, 18 + k] = 4.5

    Xp_list: List[np.ndarray] = []
    yp_list: List[int] = []
    pp_list: List[int] = []
    for p in range(90):
        u_p = rng.normal(size=6) @ topic_basis
        for c in range(n_cls):
            Xp_list.append(voice_mu[c] + u_p + rng.normal(0.0, 0.08, size=D))
            yp_list.append(c)
            pp_list.append(p)
    Xp = np.vstack(Xp_list).astype(np.float32)
    yp = np.asarray(yp_list, dtype=np.int64)
    pp = np.asarray(pp_list, dtype=np.int64)

    pk = sk.fit_openpool_two_factor_mirror_plda_view(Xp, yp, pp, n_classes=n_cls, alpha_shrink=0.10, beta_prompt=4.0)

    Xc_list: List[np.ndarray] = []
    yc_list: List[int] = []
    for i in range(2699):
        c = i % n_cls
        u_unseen = rng.normal(0.0, 1.5, size=6) @ topic_basis
        Xc_list.append(voice_mu[c] + u_unseen + rng.normal(0.0, 0.08, size=D))
        yc_list.append(c)
    Xc = np.vstack(Xc_list).astype(np.float32)
    yc = np.asarray(yc_list, dtype=np.int64)

    logits_batch, zw_batch = sk.predict_openpool_two_factor_view(pk, Xc)
    acc = float(np.mean(logits_batch.argmax(axis=1) == yc))
    assert acc > 0.96, f"Two-Factor Mirror-PLDA failed topic annihilation (acc={acc:.3f})!"

    for n_edge in (1, 3, 38):
        logits_n, zw_n = sk.predict_openpool_two_factor_view(pk, Xc[:n_edge])
        assert logits_n.shape == (n_edge, n_cls) and zw_n.shape[0] == n_edge
        assert np.all(np.isfinite(logits_n)) and np.all(np.isfinite(zw_n))
        for i in range(n_edge):
            l1, _ = sk.predict_openpool_two_factor_view(pk, Xc[i : i + 1])
            assert float(np.max(np.abs(logits_n[i] - l1[0]))) < 1e-6

    l_zero, zw_zero = sk.predict_openpool_two_factor_view(pk, np.zeros((1, D), dtype=np.float32))
    assert np.all(np.isfinite(l_zero)) and np.all(np.isfinite(zw_zero))

    # Test Active-Fold `train.csv` Domain-Adapted 10-Fold Prompt-Disjoint OOF Calibration (`#141`, `0` holdout leakage!)
    p_comp = np.array([f"cp_{i // 18:03d}" for i in range(2699)], dtype=object)
    act_idx = np.arange(1800, dtype=np.int64)
    dom_res = sk.fit_active_fold_domain_adapted_stream(
        Z_white_pool=sk.predict_openpool_two_factor_view(pk, Xp)[1],
        y_pool=yp,
        p_pool=[f"pp_{p:03d}" for p in pp],
        Z_white_comp=zw_batch,
        S_openpool_comp=logits_batch,
        P28_openpool_comp=np.zeros((2699, 28), dtype=np.float32),
        active_idx=act_idx,
        y_active=yc[act_idx],
        p_active=p_comp[act_idx],
        n_splits=10,
    )
    assert dom_res["active_10fold_oof_acc_pct"] > 96.0
    assert float(np.mean(dom_res["logits_2699"][1800:].argmax(axis=1) == yc[1800:])) > 0.96

    fake_res = {
        "tag": "modernbert_large",
        "repo": "answerdotai/ModernBERT-large",
        "oof_pool_fused": sk.predict_openpool_two_factor_view(pk, Xp)[0],
        "comp_logits_fused": logits_batch,
        "comp_logits_neural": logits_batch * 0.9,
        "comp_logits_plda": logits_batch,
        "P_comp_28": np.zeros((2699, 28), dtype=np.float32),
        "Z_white_comp": zw_batch,
        "tok_len_comp": np.full(2699, 120, dtype=np.int32),
    }
    with tempfile.TemporaryDirectory() as tmpd:
        out_npz = os.path.join(tmpd, "stage_k_openpool_single_reader_2699.npz")
        info = sk.export_stage_k_single_reader_npz(
            out_npz,
            [fake_res, {**fake_res, "tag": "roberta_large"}],
            yp,
            extra_arrays={"logits_2699_dom_tr55": dom_res["logits_2699"]},
        )
        assert info["openpool_oof_ensemble_single_passage_acc_pct"] > 96.0
        with np.load(out_npz, allow_pickle=False) as d:
            assert d["logits_2699_ens"].shape == (2699, 18)
            assert d["logits_2699_dom_tr55"].shape == (2699, 18)
            assert d["probs_2699_ens"].shape == (2699, 18)
            assert float(np.max(np.abs(d["probs_2699_ens"].sum(axis=1) - 1.0))) < 1e-5


def test_execute_salami_sliced_stage_live_step_and_oom_backoff() -> None:
    """
    1-Step Live Synthetic Execution Test of `execute_salami_sliced_stage` (`#149` Items 2 & 3):
      - Executes the REAL `execute_salami_sliced_stage` loop across 2 salami slices (including
        `pregrad_calib_hook_slice = 1`) using a lightweight pure-NumPy mock `torch_mod`.
      - Injects a simulated `CUDA out of memory` exception on the first forward pass to verify:
          1. Auto-halving OOM backoff halves `cur_micro_bs` (`8 -> 4`), increments `oom_halving_events == 1`,
             enables gradient checkpointing, and skips **0** rows (`100.0%` coverage!).
          2. `st.C_live[:] *= 0.996` + `np.add.at(st.C_live, ...)` mutates cleanly with zero `UnboundLocalError`!
          3. `st.S_neu_pool_pregrad`, `st.visited_mask`, `st.row_margins`, `st.row_rivals`, `st.prior_ema`,
             `st.W_pair_gpu`, `st.xbm_q`, `st.scaler.step`, and `st.sched.step` all execute end-to-end!
    """
    from scipy.special import softmax as sp_softmax

    class _FakeTensor:
        def __init__(self, arr: Any) -> None:
            self.arr = np.asarray(arr)

        def to(self, _dev: Any) -> "_FakeTensor":
            return self

        def sum(self, dim: Optional[int] = None) -> "_FakeTensor":
            return _FakeTensor(self.arr.sum(axis=dim))

        def __le__(self, other: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr <= other)

        def __or__(self, other: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(np.logical_or(self.arr, other.arr))

        def __mul__(self, other: Any) -> "_FakeTensor":
            o = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr * o)

        def __rmul__(self, other: Any) -> "_FakeTensor":
            return self.__mul__(other)

        def __add__(self, other: Any) -> "_FakeTensor":
            o = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr + o)

        def __truediv__(self, other: Any) -> "_FakeTensor":
            o = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr / o)

        def __bool__(self) -> bool:
            return bool(self.arr)

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.arr)

        def item(self) -> float:
            return float(self.arr.reshape(-1)[0])

        def backward(self) -> None:
            return None

    class _FakeTorch:
        long = np.int64
        bool = np.bool_
        float32 = np.float32

        class cuda:
            class OutOfMemoryError(RuntimeError):
                pass

            @staticmethod
            def empty_cache() -> None:
                return None

        class amp:
            @staticmethod
            @contextlib.contextmanager
            def autocast(*_a: Any, **_kw: Any):
                yield

        class nn:
            class utils:
                @staticmethod
                def clip_grad_norm_(_p: Any, _m: float) -> None:
                    return None

        @staticmethod
        @contextlib.contextmanager
        def no_grad():
            yield

        @staticmethod
        def from_numpy(a: np.ndarray) -> _FakeTensor:
            return _FakeTensor(a)

        @staticmethod
        def as_tensor(a: Any, dtype: Any = None, device: Any = None) -> _FakeTensor:
            _ = device
            return _FakeTensor(np.asarray(a, dtype=dtype))

        @staticmethod
        def isfinite(t: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.all(np.isfinite(t.arr)))

        @staticmethod
        def softmax(t: _FakeTensor, dim: int = -1) -> _FakeTensor:
            return _FakeTensor(sp_softmax(t.arr, axis=dim))

        @staticmethod
        def bincount(t: _FakeTensor, minlength: int = 18) -> _FakeTensor:
            return _FakeTensor(np.bincount(t.arr.astype(np.int64), minlength=minlength))

    class _FakeBase:
        def __init__(self) -> None:
            self.ckpt_enabled = False

        def gradient_checkpointing_enable(self) -> None:
            self.ckpt_enabled = True

    class _FakeModel:
        def __init__(self) -> None:
            self.base = _FakeBase()
            self.calls = 0
            self.trained = False

        def train(self) -> None:
            self.trained = True

        def parameters(self) -> List[Any]:
            return []

        def __call__(self, ids_t: _FakeTensor, _msk_t: _FakeTensor) -> Tuple[_FakeTensor, _FakeTensor]:
            self.calls += 1
            if self.calls == 1:
                raise _FakeTorch.cuda.OutOfMemoryError("CUDA out of memory simulated on step 1")
            b_sz = ids_t.arr.shape[0]
            logits = np.zeros((b_sz, 18), dtype=np.float32)
            for bi in range(b_sz):
                logits[bi, int(ids_t.arr[bi, 0]) % 18] = 3.0
            z = np.ones((b_sz, 16), dtype=np.float32) / 4.0
            return _FakeTensor(logits), _FakeTensor(z)

    class _FakeOpt:
        def __init__(self) -> None:
            self.steps = 0

        def zero_grad(self, set_to_none: bool = True) -> None:
            _ = set_to_none

    class _FakeSched:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    class _FakeScaler:
        def __init__(self, enabled: bool = True) -> None:
            self._enabled = enabled
            self._inf_checks = 0
            self._bwd_recorded = 0

        def is_enabled(self) -> bool:
            return self._enabled

        def get_scale(self) -> float:
            return 1024.0

        def scale(self, loss: _FakeTensor) -> "_FakeScaledLoss":
            return _FakeScaledLoss(loss, self)

        def unscale_(self, _opt: Any) -> None:
            if self._enabled and self._bwd_recorded == 0:
                raise RuntimeError("No inf checks were recorded for this optimizer.")
            self._inf_checks += 1

        def step(self, opt: _FakeOpt) -> None:
            if self._enabled and self._inf_checks == 0:
                raise RuntimeError("No inf checks were recorded for this optimizer.")
            opt.steps += 1

        def update(self) -> None:
            self._inf_checks = 0
            self._bwd_recorded = 0

    class _FakeScaledLoss:
        def __init__(self, loss: _FakeTensor, scaler: _FakeScaler) -> None:
            self._loss = loss
            self._scaler = scaler

        def backward(self) -> None:
            self._scaler._bwd_recorded += 1
            self._loss.backward()

    class _FakeXBM:
        def __init__(self) -> None:
            self.enqueued = 0

        def enqueue_and_mine_impostors(self, zn: _FakeTensor, *_a: Any) -> None:
            self.enqueued += int(zn.arr.shape[0])

    def _fake_tok(txts: Sequence[str], **_kw: Any) -> Dict[str, List[List[int]]]:
        return {"input_ids": [[len(t.split()) + i + 1, 5, 6, 7] for i, t in enumerate(txts)]}

    def _fake_loss_fn(s_u: _FakeTensor, *_a: Any, **_kw: Any) -> _FakeTensor:
        return _FakeTensor(np.array(float(np.mean(s_u.arr ** 2)) + 0.5, dtype=np.float32))

    def _fake_extract_fn(_m: Any, _t: Any, texts: Sequence[str], *_a: Any, **_kw: Any) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        n = len(texts)
        return np.zeros((n, 18), dtype=np.float32), [], np.full(n, 12, dtype=np.int32)

    p_txts, p_mods, p_pids = [], [], []
    for pi in range(6):
        for c in range(4):
            p_txts.append(" ".join([f"w_{pi}_{c}_{k}" for k in range(50)]))
            p_mods.append(c)
            p_pids.append(f"sp_{pi}")
    pack = sk.partition_open_pool_zero_overlap(p_txts, p_mods, p_pids, [], n_calib_prompts=1, seed=11)
    rng = np.random.default_rng(19)
    slices, cal_idx = sk.build_full_pool_salami_slices(pack, batch_size=8, rng=rng, slice_target_rows=12)

    n_rows = len(pack["train_texts"])
    C_init = np.full((18, 18), 1e-3, dtype=np.float64)
    np.fill_diagonal(C_init, 0.0)
    f_mod = _FakeModel()
    f_opt = _FakeOpt()
    f_sch = _FakeSched()
    f_xbm = _FakeXBM()

    st = sk.SalamiStageState(
        tag="synthetic_test",
        model=f_mod,
        tok=_fake_tok,
        opt=f_opt,
        sched=f_sch,
        scaler=_FakeScaler(),
        device="cpu",
        use_cuda=False,
        use_amp=False,
        amp_dtype=None,
        pad_id=0,
        max_train_len=64,
        max_eval_len=64,
        eff_batch_sz=8,
        eval_bs=8,
        cur_micro_bs=8,
        oom_halving_events=0,
        pool_pack=pack,
        rng=rng,
        row_margins=np.zeros(n_rows, dtype=np.float32),
        row_rivals=np.zeros(n_rows, dtype=np.int16),
        visited_mask=np.zeros(n_rows, dtype=bool),
        C_live=C_init,
        W_pair_gpu=_FakeTensor(sk.build_base_pair_prior_matrix(18)),
        prior_ema=_FakeTensor(np.full(18, 1.0 / 18.0, dtype=np.float32)),
        xbm_q=f_xbm,
        S_neu_pool_pregrad=None,
        loss_fn=_fake_loss_fn,
        extract_fn=_fake_extract_fn,
        torch_mod=_FakeTorch,
    )

    live_acc = sk.execute_salami_sliced_stage(
        st=st,
        stage_label="UnitTest-Pass1",
        salami_slices=slices,
        crop_p=0.35,
        crop_max_w=65,
        focal_gamma=1.5,
        prior_adj_tau=0.85,
        pregrad_calib_hook_slice=cal_idx,
    )
    assert 0.0 <= live_acc <= 100.0
    assert st.oom_halving_events == 1 and st.cur_micro_bs == 4, "Auto-OOM micro-batch halving failed!"
    assert f_mod.base.ckpt_enabled, "Auto-OOM guard did not enable gradient checkpointing!"
    assert int(np.sum(st.visited_mask)) == n_rows, "Salami-slice streamer failed 100.0% row coverage!"
    assert f_xbm.enqueued == n_rows, "XBM queue missed rows after OOM recovery!"
    assert st.S_neu_pool_pregrad is not None and len(st.S_neu_pool_pregrad) == len(pack["calib_texts"])
    assert float(np.sum(st.C_live)) > 0.5 and float(np.trace(st.C_live)) == 0.0
    assert f_opt.steps == sum(len(sl) for sl in slices) and f_sch.steps == f_opt.steps

    # `#BH-4.1a` Regression Check: Non-finite FP16 loss on every micro-chunk with `scaler.is_enabled() == True`
    # must NOT call `scaler.unscale_` / `scaler.step` with 0 backward calls (zero `RuntimeError`!)
    def _nan_loss_fn(*_a: Any, **_kw: Any) -> _FakeTensor:
        return _FakeTensor(np.array(np.nan, dtype=np.float32))

    st_nan = sk.SalamiStageState(
        tag="bh_4_1a_fp16_nan_guard",
        model=f_mod,
        tok=_fake_tok,
        opt=_FakeOpt(),
        sched=_FakeSched(),
        scaler=_FakeScaler(enabled=True),
        device="cpu",
        use_cuda=False,
        use_amp=True,
        amp_dtype=None,
        pad_id=0,
        max_train_len=64,
        max_eval_len=64,
        eff_batch_sz=8,
        eval_bs=8,
        cur_micro_bs=4,
        oom_halving_events=0,
        pool_pack=pack,
        rng=rng,
        row_margins=np.zeros(n_rows, dtype=np.float32),
        row_rivals=np.zeros(n_rows, dtype=np.int16),
        visited_mask=np.zeros(n_rows, dtype=bool),
        C_live=C_init.copy(),
        W_pair_gpu=_FakeTensor(sk.build_base_pair_prior_matrix(18)),
        prior_ema=_FakeTensor(np.full(18, 1.0 / 18.0, dtype=np.float32)),
        xbm_q=_FakeXBM(),
        S_neu_pool_pregrad=None,
        loss_fn=_nan_loss_fn,
        extract_fn=_fake_extract_fn,
        torch_mod=_FakeTorch,
    )
    _ = sk.execute_salami_sliced_stage(
        st=st_nan,
        stage_label="UnitTest-FP16-NaNGuard",
        salami_slices=[slices[0][:1]],
        crop_p=0.0,
        crop_max_w=65,
        focal_gamma=0.0,
        prior_adj_tau=0.0,
    )
    assert st_nan.opt.steps == 0 and st_nan.sched.steps == 0


def test_q1_35pct_crop_and_ast_and_symtable_audit() -> None:
    rng = np.random.default_rng(303)
    long_txt = " ".join(f"tok_{i}" for i in range(150))
    n_trials = 2400
    hits = 0
    for _ in range(n_trials):
        cr, flag = sk.maybe_q1_short_crop_passage(long_txt, rng, crop_prob=0.35, min_words=36, max_words=65)
        if flag:
            hits += 1
            nw = len(cr.split())
            assert 36 <= nw <= 65, f"Out-of-bounds Q1 crop word count: {nw}"
    rate = hits / float(n_trials)
    assert 0.315 <= rate <= 0.385, f"Expected ~35% Q1 crop rate, got {rate:.4f}"

    target_py = os.path.join(SCRIPTS_DIR, "colab_stage_k_single_passage_reader.py")
    with open(target_py, "r", encoding="utf-8") as fh:
        src_text = fh.read()
    tree = ast.parse(src_text, filename=target_py)

    fp_cnt = 0
    forbidden = {"y_te", "p_te", "te_idx", "S_te"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Forbidden holdout identifier `{node.id}` in Stage K!"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
            fp_cnt += 1
            kws = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            assert "trust_remote_code" in kws
            v = kws["trust_remote_code"]
            assert isinstance(v, ast.Constant) and v.value is False

    assert fp_cnt >= 2

    # Recursive Python compiler symtable audit: catch ANY nested function local/AugAssign variable
    # shadowing an enclosing function's local variable (which causes `UnboundLocalError` like `C_live *= 0.996`)!
    top_st = symtable.symtable(src_text, target_py, "exec")

    def _audit_scope(tbl: symtable.SymbolTable, enclosing_fn_locals: frozenset[str]) -> None:
        cur_enclosing = enclosing_fn_locals
        if tbl.get_type() == "function" and tbl.get_name() not in ("listcomp", "dictcomp", "setcomp", "genexpr"):
            own_params = {s.get_name() for s in tbl.get_symbols() if s.is_parameter()}
            own_assigned_locals = {
                s.get_name()
                for s in tbl.get_symbols()
                if s.is_local() and not s.is_parameter() and not s.is_namespace()
            }
            shadowed = (own_assigned_locals & enclosing_fn_locals) - {"_"}
            assert not shadowed, (
                f"Nested function `{tbl.get_name()}` assigns local(s) {sorted(shadowed)} shadowing enclosing scope "
                f"(potential UnboundLocalError)!"
            )
            cur_enclosing = enclosing_fn_locals | own_assigned_locals | own_params
        for child in tbl.get_children():
            _audit_scope(child, cur_enclosing)

    _audit_scope(top_st, frozenset())


def main() -> None:
    test_five_window_pooling_and_singleton_invariance()
    test_full_pool_100pct_sweep_and_confusion_xbm_hard_negative_miner()
    test_two_factor_openpool_mirror_plda_topic_annihilation_and_export()
    test_execute_salami_sliced_stage_live_step_and_oom_backoff()
    test_q1_35pct_crop_and_ast_and_symtable_audit()

    cur_mb, peak_mb = get_process_working_set_mb()
    print(f"[RAM Check] Current WorkingSet = {cur_mb:.1f} MB | Peak WorkingSet = {peak_mb:.1f} MB (budget < 120.0 MB)")
    if os.name == "nt":
        assert 1.0 < peak_mb < 120.0, f"Peak WorkingSet {peak_mb:.1f} MB out of (1, 120) MB!"
    print(
        "[PASS] All Stage K Full-270k 100%-Sweep + 2-Round Confusion/XBM Hard-Negative Single-Passage Reader "
        "tests passed (100% pool coverage, live confusion/XBM mining, Two-Factor Mirror-PLDA, |G|==1 invariance, AST clean)!"
    )


if __name__ == "__main__":
    main()
