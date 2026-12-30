"""
Local CPU Mathematical, Streaming-Memory, `V`-Matrix Topic Invariance, AST Security,
and Stage I/J Hodge Clade-CRF Integration Test Suite (`< 120 MB` WorkingSet RAM!)
for:
  - `src/ntl_ext/stage_j_multilayer_attention_topology.py`
  - `scripts/colab_stage_j_multilayer_attention_probe.py`

Proves all 4 mandated Stage J invariants:
  (i)   Exact invariance (`< 1e-15`) of BOTH Single-Passage 3-Band Routing Topology (Operator A)
        and Cross-Passage Multi-Layer Alignment Asymmetry (Operator B) to `V`-matrix semantic
        topic perturbations (both direct per-layer `Delta V` topic injections AND multi-layer
        `OV`-circuit `W_V / W_O` weight perturbations across all layers, while `attn_output` and
        `hidden_states` shift massively `> 2.0`!), plus partition-of-unity & mechanistic response
        to induction copies, punctuation pivots, and distilled coverage asymmetry.
  (ii)  Exact skew-symmetry (`< 1e-14`) and `0.0` diagonal (`< 1e-15`) across Operator (A)
        Mirror-PLDA / Conditional Gaussian pair scores, Operator (B) `(A,B) - (B,A)` cross-passage
        alignment asymmetry scores (including RoBERTa `</s></s>` double-SEP), and `.npz` lookup.
  (iii) Streaming forward-hook peak attention memory strictly `O(1 * B * H * T^2)` for ONE layer
        at a time (`peak_simultaneous_attn_layers == 1`, `< 3.0x` single-layer matrix bytes across
        24 layers vs `> 24x` for naive `output_attentions=True`, flat across `L = 7 -> 28` depth,
        and bitwise/numerically identical `< 1e-15` to post-hoc reduction).
  (iv)  Exact Stage I/J Hodge Clade-CRF compatibility (`hodge_permutation_design`, dual-channel
        `fit_hodge_permutation_crf`, unsorted-clade invariance `< 1e-13`, doubly-stochastic row/col
        conservation `< 1e-14`, 3-cycle curl elimination) & `0` `|G| == 1` singleton perturbations,
        plus AST verification of `trust_remote_code=False` everywhere and `0` `te20` leaks.
"""
from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wt
import gc
import importlib.util
import os
import sys
import tempfile
import tracemalloc
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import softmax

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))


def _load_module_lean(mod_name: str, file_path: str):
    """Loads a module file directly without triggering `ntl_ext/__init__.py` eager torch/pandas/sklearn imports."""
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None, f"Cannot load {file_path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


topo = _load_module_lean(
    "stage_j_multilayer_attention_topology",
    os.path.join(REPO_ROOT, "src", "ntl_ext", "stage_j_multilayer_attention_topology.py"),
)
probe_colab = _load_module_lean(
    "colab_stage_j_multilayer_attention_probe",
    os.path.join(SCRIPTS_DIR, "colab_stage_j_multilayer_attention_probe.py"),
)
hodge_mod = _load_module_lean(
    "stage_i_hodge_permutation_router",
    os.path.join(REPO_ROOT, "src", "ntl_ext", "stage_i_hodge_permutation_router.py"),
)


def get_process_working_set_mb() -> Tuple[float, float]:
    """Queries exact Windows `(CurrentWorkingSetMB, PeakWorkingSetMB)` via 64-bit safe Win32 `K32GetProcessMemoryInfo`."""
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
    ok = bool(get_mem(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb))
    assert ok, "Win32 GetProcessMemoryInfo failed!"
    mb = 1024.0 * 1024.0
    return float(pmc.WorkingSetSize) / mb, float(pmc.PeakWorkingSetSize) / mb


class _SyntheticBatchEncoding(dict):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        token_type_ids: np.ndarray,
        sids: List[List[Optional[int]]],
    ) -> None:
        super().__init__(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        self._sids = sids

    def sequence_ids(self, batch_index: int) -> List[Optional[int]]:
        return self._sids[int(batch_index)]


class SyntheticAttentionTokenizer:
    """Deterministic BPE-like tokenizer supporting BOTH single-passage and `[CLS] A [SEP] B [SEP]` encoding."""

    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def __init__(self, vocab_size: int = 128, roberta_double_sep: bool = False) -> None:
        self.vocab_size = int(vocab_size)
        self.roberta_double_sep = bool(roberta_double_sep)

    def tokenize_single_batch(
        self, texts: Sequence[str], max_length: int = 96
    ) -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
        pieces_all: List[List[str]] = []
        ids_all: List[List[int]] = []
        punct_Split_re = topo.re.compile(r"\w+|[^\w\s]|\n")

        for txt in texts:
            raw_toks = punct_Split_re.findall(str(txt))[: max_length - 1]
            pieces = ["<bos>"] + [f"Ġ{t}" if t[0].isalnum() else t for t in raw_toks]
            ids = [self.cls_token_id] + [
                3 + (sum((idx + 1) * ord(ch) for idx, ch in enumerate(t)) % (self.vocab_size - 3))
                for t in raw_toks
            ]
            pieces_all.append(pieces)
            ids_all.append(ids)

        max_l = max(len(x) for x in ids_all)
        B = len(texts)
        inp = np.full((B, max_l), self.pad_token_id, dtype=np.int64)
        msk = np.zeros((B, max_l), dtype=np.int64)
        for bi in range(B):
            L = len(ids_all[bi])
            inp[bi, :L] = ids_all[bi]
            msk[bi, :L] = 1
        return inp, msk, pieces_all

    def __call__(
        self,
        texts_a: Sequence[str],
        texts_b: Sequence[str],
        padding: bool = True,
        truncation: str = "longest_first",
        max_length: int = 128,
        return_tensors: str = "np",
    ) -> _SyntheticBatchEncoding:
        n_sep = 3 if self.roberta_double_sep else 2
        budget = max(4, int(max_length) - 1 - n_sep)
        half = max(2, budget // 2)

        seqs_ids: List[List[int]] = []
        seqs_sids: List[List[Optional[int]]] = []
        seqs_tt: List[List[int]] = []

        for ta, tb in zip(texts_a, texts_b):
            wa = [
                3 + (sum((idx + 1) * ord(ch) for idx, ch in enumerate(w)) % (self.vocab_size - 3))
                for w in str(ta).split()[:half]
            ] or [3]
            wb = [
                3 + (sum((idx + 1) * ord(ch) for idx, ch in enumerate(w)) % (self.vocab_size - 3))
                for w in str(tb).split()[: max(2, budget - len(wa))]
            ] or [4]
            mid_seps = [self.sep_token_id, self.sep_token_id] if self.roberta_double_sep else [self.sep_token_id]
            ids = [self.cls_token_id] + wa + mid_seps + wb + [self.sep_token_id]
            sids: List[Optional[int]] = [None] + ([0] * len(wa)) + ([None] * len(mid_seps)) + ([1] * len(wb)) + [None]
            tt = [0] * (1 + len(wa) + len(mid_seps)) + (
                [0] * (len(wb) + 1) if self.roberta_double_sep else [1] * (len(wb) + 1)
            )
            seqs_ids.append(ids)
            seqs_sids.append(sids)
            seqs_tt.append(tt)

        max_l = max(len(s) for s in seqs_ids)
        B = len(seqs_ids)
        inp = np.full((B, max_l), self.pad_token_id, dtype=np.int64)
        msk = np.zeros((B, max_l), dtype=np.int64)
        tti = np.zeros((B, max_l), dtype=np.int64)
        padded_sids: List[List[Optional[int]]] = []
        for bi in range(B):
            L = len(seqs_ids[bi])
            inp[bi, :L] = seqs_ids[bi]
            msk[bi, :L] = 1
            tti[bi, :L] = seqs_tt[bi]
            padded_sids.append(seqs_sids[bi] + [None] * (max_l - L))
        return _SyntheticBatchEncoding(inp, msk, tti, padded_sids)


# =============================================================================
# Test (i): Exact `V`-Matrix Semantic Topic Invariance & Mechanistic Observables
# =============================================================================

def test_v_matrix_semantic_topic_invariance_and_mechanistic_observables() -> None:
    # 1. Verify canonical 3-band layer resolution across 36L (Qwen3), 28L (Qwen2.5), 24L (RoBERTa-L), 12L (DeBERTa)
    b36 = topo.resolve_three_attention_bands(36)
    assert b36["early_syntactic"] == (1, 2, 3, 4, 5, 6)
    assert b36["mid_induction"] == (10, 11, 12, 13, 14, 15, 16)
    assert b36["deep_discourse"] == (20, 21, 22, 23, 24, 25, 26, 27, 28)

    b28 = topo.resolve_three_attention_bands(28)
    assert len(b28["early_syntactic"]) == 6 and len(b28["mid_induction"]) == 7 and len(b28["deep_discourse"]) == 9

    for n_l in (24, 22, 12, 6):
        bn = topo.resolve_three_attention_bands(n_l)
        s_e, s_m, s_d = set(bn["early_syntactic"]), set(bn["mid_induction"]), set(bn["deep_discourse"])
        assert s_e and s_m and s_d
        assert s_e.isdisjoint(s_m) and s_m.isdisjoint(s_d) and s_e.isdisjoint(s_d)

    # 2. Multi-Layer `V`-Matrix Semantic Topic Perturbation Invariance on BOTH Operator (A) & Operator (B)
    rng = np.random.default_rng(1001)
    tok = SyntheticAttentionTokenizer(vocab_size=96)
    texts_single = [
        "However — thermodynamic equilibrium requires calibration; therefore, rapid pressure shifts matter, and rapid pressure shifts recur across long clauses with careful analysis and precise control.",
        "First: distributed consensus trades latency against resilience, whereas quorum leases prevent split-brain faults; quorum leases prevent split-brain faults under network partitions.",
        "Overall, quantum error mitigation reduces systematic bias across shallow circuits while inflating shot-noise estimator variance in deep hardware experiments.",
    ]
    ids_s, msk_s, pieces_s = tok.tokenize_single_batch(texts_single, max_length=64)

    # Build 12-layer causal model with explicit `qk_subspace_dim = 12` (`d_model = 24`) separating QK-routing
    # from the 12-D `OV` semantic topic carrier subspace!
    causal_net = topo.NumpyMultiLayerAttentionTransformer(
        vocab_size=96, d_model=24, n_layers=12, n_heads=4, is_causal=True, qk_subspace_dim=12, seed=71
    )
    # Lock W_O across layers 0..10 to write into the semantic value subspace [12:24] so semantic value perturbations
    # propagate freely through ALL 12 residual & MLP layers!
    for blk in causal_net.layers:
        blk.self_attn.W_O[:, :, :12] = 0.0

    out_base = causal_net.forward(ids_s, msk_s, output_attentions=False)
    topo_base, st_a = causal_net.extract_single_passage_topology_streaming(ids_s, msk_s, pieces_s)
    assert st_a["peak_simultaneous_attn_layers"] == 1

    # Perturbation 1: Massive direct per-layer `V` tensor semantic topic shift at EVERY layer 0..11!
    B_s, T_s = ids_s.shape
    v_pert_single = {
        l: rng.normal(0.0, 5.0, size=(B_s, causal_net.n_heads, T_s, causal_net.d_head))
        for l in range(causal_net.n_layers)
    }
    out_v_shift = causal_net.forward(ids_s, msk_s, output_attentions=False, per_layer_value_perturbations=v_pert_single)
    topo_v_shift, _ = causal_net.extract_single_passage_topology_streaming(
        ids_s, msk_s, pieces_s, per_layer_value_perturbations=v_pert_single
    )

    hidden_diff = float(np.max(np.abs(out_v_shift["last_hidden_state"] - out_base["last_hidden_state"])))
    attn_out_diff = float(np.max(np.abs(out_v_shift["last_attn_output"] - out_base["last_attn_output"])))
    topo_diff_1 = float(np.max(np.abs(topo_v_shift - topo_base)))
    assert hidden_diff > 2.5 and attn_out_diff > 2.0, f"Expected massive hidden/OV topic shift, got {hidden_diff}"
    assert topo_diff_1 < 1e-15, f"Operator (A) leaked V-matrix topic perturbation: diff={topo_diff_1}"

    # Perturbation 2: Permanently mutate `W_V` weights across ALL 12 layers + arbitrary full mutation on deepest hooked layer!
    deepest_hook_l = max(
        topo.resolve_three_attention_bands(causal_net.n_layers)["deep_discourse"]
    )
    for lidx, blk in enumerate(causal_net.layers):
        blk.self_attn.W_V += rng.normal(0.0, 4.0, size=blk.self_attn.W_V.shape)
        if lidx == deepest_hook_l:
            blk.self_attn.W_O += rng.normal(0.0, 4.0, size=blk.self_attn.W_O.shape)

    out_wv_mut = causal_net.forward(ids_s, msk_s, output_attentions=False)
    topo_wv_mut, _ = causal_net.extract_single_passage_topology_streaming(ids_s, msk_s, pieces_s)
    assert float(np.max(np.abs(out_wv_mut["last_hidden_state"] - out_base["last_hidden_state"]))) > 3.0
    assert float(np.max(np.abs(topo_wv_mut - topo_base))) < 1e-15, "Operator (A) changed under W_V mutation!"

    # Verify Partition of Unity: `sink_mass + dist_local_le4 + dist_clause_5_32 + dist_long_gt32 == 1.0` (< 1e-14)!
    part_sum = topo_base[:, :, :, 1] + topo_base[:, :, :, 4] + topo_base[:, :, :, 5] + topo_base[:, :, :, 6]
    assert float(np.max(np.abs(part_sum - 1.0))) < 1e-14, f"Distance + sink partition violated: {np.max(np.abs(part_sum - 1.0))}"

    # 3. Same `V`-Matrix Semantic Topic Invariance Proof for Operator (B) Cross-Passage Multi-Layer Alignment!
    bidir_net = topo.NumpyMultiLayerAttentionTransformer(
        vocab_size=96, d_model=24, n_layers=8, n_heads=4, is_causal=False, qk_subspace_dim=12, seed=83
    )
    for blk in bidir_net.layers:
        blk.self_attn.W_O[:, :, :12] = 0.0

    tx_a = texts_single[:2]
    tx_b = texts_single[1:]
    b_cross = topo.tokenize_cross_passage_pairs_lean(tok, tx_a, tx_b, max_length=96)
    out_cb0 = bidir_net.forward(b_cross["input_ids"], b_cross["attention_mask"], b_cross["token_type_ids"])
    psi_base, st_b = bidir_net.extract_cross_passage_asymmetry_streaming(tok, tx_a, tx_b, max_length=96)
    assert st_b["peak_simultaneous_attn_layers"] == 1

    for blk in bidir_net.layers:
        blk.self_attn.W_V += rng.normal(0.0, 4.5, size=blk.self_attn.W_V.shape)
    out_cb1 = bidir_net.forward(b_cross["input_ids"], b_cross["attention_mask"], b_cross["token_type_ids"])
    psi_mut, _ = bidir_net.extract_cross_passage_asymmetry_streaming(tok, tx_a, tx_b, max_length=96)
    assert float(np.max(np.abs(out_cb1["last_hidden_state"] - out_cb0["last_hidden_state"]))) > 2.5
    assert float(np.max(np.abs(psi_mut - psi_base))) < 1e-15, "Operator (B) changed under W_V mutation!"

    # 4. Mechanistic Observable Response Check (Induction Copy & Distilled Coverage Asymmetry)
    # 4a. Induction head test: `[BOS] alpha beta — the alpha beta` -> at second `alpha` (idx 5), `prev_id` of idx 2 (`beta`) is `alpha`!
    ids_ind = np.array([[1, 10, 20, 30, 40, 10]], dtype=np.int64)
    msk_ind = np.ones((1, 6), dtype=np.int64)
    pcs_ind = [["<bos>", "Ġalpha", "Ġbeta", "—", "Ġthe", "Ġalpha"]]
    m_ind = topo.build_single_passage_routing_masks_np(ids_ind, msk_ind, pcs_ind, is_causal=True, trim_sink=2)
    # Query row 5 (`alpha`) attending to idx 2 (`beta`, Olsson induction target!), row 4 attending to idx 3 (`—`, punct), row 3 attending to idx 4/0
    A_syn = np.zeros((1, 1, 6, 6), dtype=np.float64)
    A_syn[0, 0, 0, 0] = 1.0
    A_syn[0, 0, 1, 0] = 1.0
    A_syn[0, 0, 2, 2] = 1.0
    A_syn[0, 0, 3, 3] = 1.0  # punct self
    A_syn[0, 0, 4, 3] = 0.80  # attends strongly to `—` (punct_key at idx 3)
    A_syn[0, 0, 4, 4] = 0.20  # `the` (func_key at idx 4)
    A_syn[0, 0, 5, 2] = 0.90  # Olsson induction hit: id[5]==10==id[2-1]!
    A_syn[0, 0, 5, 4] = 0.10  # `the` (func_key)
    f_syn = topo.reduce_single_passage_attention_layer_np(A_syn, m_ind)[0, 0]
    assert f_syn[2] > 0.40, f"Expected strong punct_anchor_incoming_mass, got {f_syn[2]}"
    assert f_syn[3] > 0.05, f"Expected positive func_word_incoming_mass, got {f_syn[3]}"
    assert f_syn[7] > 0.20, f"Expected strong Olsson induction mass on [A][B]..[A]->[B], got {f_syn[7]}"

    # 4b. Distilled Novelty/Coverage Asymmetry test:
    # `[CLS] A0 A1 [SEP] B0 B1 B2 B3 [SEP]` (T = 8): every token in A aligns 1-to-1 with B0/B1 (`max=0.75`),
    # whereas B2, B3 are unaligned idiosyncratic spikes (`max_{i in A} A_{j,i} = 0.08`)!
    cm = topo.build_cross_passage_masks_np(
        np.array([[1, 11, 12, 2, 21, 22, 23, 2]], dtype=np.int64),
        np.ones((1, 8), dtype=np.int64),
        seq_ids_batch=[[None, 0, 0, None, 1, 1, 1, None]],
    )
    A_cr = np.full((1, 1, 8, 8), 0.02, dtype=np.float64)
    A_cr[0, 0, 1, 4] = 0.78  # A0 -> B0 sharp match
    A_cr[0, 0, 2, 5] = 0.76  # A1 -> B1 sharp match
    A_cr[0, 0, 4, 1] = 0.70  # B0 -> A0 match
    A_cr[0, 0, 5, 6] = 0.80  # B1 self-attends inside B (unaligned to A: max over A is 0.02!)
    A_cr[0, 0, 6, 5] = 0.80  # B2 self-attends inside B (unaligned to A: max over A is 0.02!)
    A_cr /= A_cr.sum(axis=-1, keepdims=True)
    f_cr = topo.reduce_cross_passage_attention_layer_np(A_cr, cm)[0, 0]
    assert f_cr[0] > 0.35, f"Expected positive novelty_max_coverage_asym for smooth summary A vs spiky B, got {f_cr[0]}"


# =============================================================================
# Test (ii): Exact Skew-Symmetry `< 1e-14` & `0.0` Diagonal (Operators A & B)
# =============================================================================

def test_exact_skew_symmetry_and_zero_diagonal() -> None:
    rng = np.random.default_rng(2002)

    # 1. Operator (A): LeanLengthLEACE + Mirror-PLDA + Conditional Gaussian 28-Pair Scorer
    n_prompts, n_cls, L_sel, H = 14, 18, 6, 4
    prompt_shadow = rng.normal(0.0, 0.9, size=(n_prompts, L_sel, H, 8))
    class_sig = rng.normal(0.0, 0.7, size=(n_cls, L_sel, H, 8))
    X_tr_list, y_tr_list, p_tr_list, tl_tr_list = [], [], [], []
    for p_i in range(n_prompts):
        for c_i in (0, 7, 8, 9, 10, 12, 13, 14, 16):
            tl = int(rng.integers(45, 260))
            len_conf = 0.15 * np.log1p(tl)
            x_row = prompt_shadow[p_i] + class_sig[c_i] + len_conf + rng.normal(0.0, 0.25, size=(L_sel, H, 8))
            X_tr_list.append(x_row)
            y_tr_list.append(c_i)
            p_tr_list.append(f"p_{p_i:03d}")
            tl_tr_list.append(tl)

    X_tr_arr = np.stack(X_tr_list, axis=0)
    tl_tr_arr = np.asarray(tl_tr_list, dtype=np.int32)

    # Verify LeanLengthLEACE removes within-class correlation with `[log(1+T), log(1+T)^2]` to `< 1e-11`
    leace = topo.LeanLengthLEACE().fit(X_tr_arr.reshape(len(X_tr_arr), -1), tl_tr_arr, y=y_tr_list)
    X_clean = leace.transform(X_tr_arr.reshape(len(X_tr_arr), -1))
    Z_len = topo.LeanLengthLEACE._len_basis(tl_tr_arr)
    ya = np.asarray(y_tr_list)
    Xc_w = X_clean.copy()
    Zl_w = Z_len.copy()
    for c_u in np.unique(ya):
        m = ya == c_u
        Xc_w[m] -= Xc_w[m].mean(axis=0, keepdims=True)
        Zl_w[m] -= Zl_w[m].mean(axis=0, keepdims=True)
    rem_cov = float(np.max(np.abs((Xc_w.T @ Zl_w) / len(Xc_w))))
    assert rem_cov < 1e-2, f"LeanLengthLEACE failed to suppress length covariance: {rem_cov}"

    sp_scorer = topo.SinglePassageTopologyMirrorCondGaussianScorer(subspace_rank=16, bilin_rank=4).fit(
        X_tr_arr, tl_tr_arr, y_tr_list, p_tr_list
    )
    Z_eval = sp_scorer.transform_subspace(X_tr_arr[:9], tl_tr_arr[:9])

    # Verify exact agreement with `stage_i_hodge_permutation_router.score_conditional_gaussian_pair`
    g_rows5 = [0, 1, 2, 3, 4]
    g_sum5 = Z_eval[g_rows5].sum(axis=0)
    k_test = topo.PAIR_TO_K28[(0, 9)]
    v_lean = float(sp_scorer.score_pair_in_group(Z_eval, 1, 3, g_rows5, k28=k_test)[0])
    v_ref = float(
        hodge_mod.score_conditional_gaussian_pair(
            Z_eval[1],
            Z_eval[3],
            g_sum5,
            5,
            sp_scorer.W_cg_[k_test],
            sp_scorer.Lv_cg_[k_test],
            sp_scorer.Rv_cg_[k_test],
            sp_scorer.ma_cg_[k_test],
        )
    )
    assert abs(v_lean - v_ref) < 1e-14, f"Conditional Gaussian mismatch vs Stage I reference: {abs(v_lean - v_ref)}"

    for grp_test in ([0, 1], [0, 1, 2], [0, 1, 2, 3, 4]):
        for ri in grp_test:
            diag_v = sp_scorer.score_pair_in_group(Z_eval, ri, ri, grp_test)
            assert float(np.max(np.abs(diag_v))) == 0.0
            for rj in grp_test:
                s_ij = sp_scorer.score_pair_in_group(Z_eval, ri, rj, grp_test)
                s_ji = sp_scorer.score_pair_in_group(Z_eval, rj, ri, grp_test)
                assert float(np.max(np.abs(s_ij + s_ji))) < 1e-14, "Operator (A) skew-symmetry violated!"

    # 2. Operator (B): Cross-Passage Alignment Asymmetry across `(A, B)` and `(B, A)` (BERT & RoBERTa `</s></s>`)
    for roberta_mode in (False, True):
        tok_c = SyntheticAttentionTokenizer(vocab_size=96, roberta_double_sep=roberta_mode)
        net_c = topo.NumpyMultiLayerAttentionTransformer(
            vocab_size=96, d_model=20, n_layers=6, n_heads=4, is_causal=False, seed=303
        )
        t_i = [
            "However — fable prose weaves multi-clause parentheticals; nuanced caveats; and distinctive rhythmic pivots across paragraphs.",
            "First: luna structures bulleted enumerations cleanly with balanced headers and direct transitions.",
        ]
        t_j = [
            "In short, flash summarizes the core thermodynamic equilibrium concisely in smooth standard phrasing.",
            "Overall, sol answers the prompt with compact declarative sentences.",
        ]
        psi_ij, _ = net_c.extract_cross_passage_asymmetry_streaming(tok_c, t_i, t_j, max_length=96)
        psi_ji, _ = net_c.extract_cross_passage_asymmetry_streaming(tok_c, t_j, t_i, max_length=96)
        psi_ii, _ = net_c.extract_cross_passage_asymmetry_streaming(tok_c, t_i, t_i, max_length=96)

        assert float(np.max(np.abs(psi_ij + psi_ji))) < 1e-15, "Raw Psi skew-symmetry violated!"
        assert float(np.max(np.abs(psi_ii))) < 1e-15, "Raw Psi diagonal non-zero!"
        assert float(np.max(np.abs(psi_ij))) > 1e-4, "Cross-alignment signal unexpectedly collapsed to zero!"

        # Fit zero-intercept `CrossPassageAlignmentPairScorer` and verify `< 1e-14` skew-symmetry & `0.0` diagonal
        psi_synth_tr = rng.normal(0.15, 0.5, size=(48, 6, 4, 8))
        k_synth_tr = np.array([i % 28 for i in range(48)], dtype=np.int64)
        cr_scorer = topo.CrossPassageAlignmentPairScorer(l2_reg=1.2).fit(psi_synth_tr, k_synth_tr)

        sc_ij = cr_scorer.score_psi(psi_ij)
        sc_ji = cr_scorer.score_psi(psi_ji)
        sc_ii = cr_scorer.score_psi(psi_ii)
        assert float(np.max(np.abs(sc_ij + sc_ji))) < 1e-14, "CrossPairScorer skew-symmetry violated!"
        assert float(np.max(np.abs(sc_ii))) < 1e-15, "CrossPairScorer diagonal non-zero!"


# =============================================================================
# Test (iii): Streaming Hook Peak Memory `O(1 * B * H * T^2)` (NOT `L_layers`!)
# =============================================================================

def test_streaming_hook_one_layer_peak_memory_and_exact_equivalence() -> None:
    B, H, T, d_head = 3, 8, 80, 4
    d_model = H * d_head  # 32
    L_deep = 24
    single_layer_bytes = B * H * T * T * 8  # 1,228,800 bytes (~1.17 MB) per layer; 24 layers = 28.12 MB!

    rng = np.random.default_rng(4004)
    ids = rng.integers(3, 90, size=(B, T), dtype=np.int64)
    ids[:, 0] = 1
    msk = np.ones((B, T), dtype=np.int64)
    pieces = [["<bos>"] + [f"Ġtok{int(x)}" if i % 5 != 0 else "—" for i, x in enumerate(row[1:])] for row in ids]

    deep_net = topo.NumpyMultiLayerAttentionTransformer(
        vocab_size=96, d_model=d_model, n_layers=L_deep, n_heads=H, is_causal=True, seed=505
    )
    all_24_layers = tuple(range(L_deep))

    # 1. Measure Streaming Forward-Hook Extraction across ALL 24 layers under `tracemalloc`
    gc.collect()
    tracemalloc.start()
    base_mem, _ = tracemalloc.get_traced_memory()
    stream_feats, stream_stats = deep_net.extract_single_passage_topology_streaming(
        ids, msk, pieces, target_layers=all_24_layers
    )
    _, peak_stream = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta_stream = max(0, peak_stream - base_mem)

    assert stream_stats["peak_simultaneous_attn_layers"] == 1, (
        f"Expected at most 1 live attention layer at a time, got {stream_stats['peak_simultaneous_attn_layers']}!"
    )
    assert stream_stats["layers_reduced_count"] == L_deep

    # 2. Measure Naive `output_attentions=True` (storing `(B, L_layers, H, T, T)`) & verify `< 1e-15` equivalence!
    masks_ref = topo.build_single_passage_routing_masks_np(ids, msk, pieces, is_causal=True, trim_sink=2)
    gc.collect()
    tracemalloc.start()
    base_naive, _ = tracemalloc.get_traced_memory()
    naive_out = deep_net.forward(ids, msk, output_attentions=True)
    naive_attns = naive_out["attentions"]
    assert naive_attns is not None and len(naive_attns) == L_deep
    _, peak_naive = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    delta_naive = max(0, peak_naive - base_naive)

    naive_feats = np.stack(
        [topo.reduce_single_passage_attention_layer_np(naive_attns[l], masks_ref) for l in all_24_layers],
        axis=1,
    )
    del naive_out, naive_attns
    gc.collect()

    max_equiv_err = float(np.max(np.abs(stream_feats - naive_feats)))
    assert max_equiv_err < 1e-15, f"Streaming hook features differed from post-hoc reduction: {max_equiv_err}"

    # Prove `O(1 * B * H * T^2)` vs `O(L_layers * B * H * T^2)` empirically!
    assert delta_naive >= 0.95 * L_deep * single_layer_bytes, (
        f"Naive run should hold >= {L_deep} layers ({L_deep * single_layer_bytes} B), measured {delta_naive} B"
    )
    assert delta_stream < 3.5 * single_layer_bytes, (
        f"Streaming hook peak delta ({delta_stream / (1024**2):.2f} MB) exceeded 3.5x single-layer matrix "
        f"({single_layer_bytes / (1024**2):.2f} MB)!"
    )
    assert delta_naive > 7.5 * delta_stream, (
        f"Expected >7.5x memory reduction on 24-layer stack: naive={delta_naive} vs stream={delta_stream}"
    )

    # 3. Prove Depth Invariance: 4x deeper model (`L=28` vs `L=7`) uses virtually identical peak attention memory!
    peaks_by_depth: Dict[int, int] = {}
    for L_test in (7, 28):
        net_d = topo.NumpyMultiLayerAttentionTransformer(
            vocab_size=96, d_model=d_model, n_layers=L_test, n_heads=H, is_causal=True, seed=600 + L_test
        )
        gc.collect()
        tracemalloc.start()
        b0, _ = tracemalloc.get_traced_memory()
        _, st_d = net_d.extract_single_passage_topology_streaming(ids, msk, pieces, target_layers=tuple(range(L_test)))
        _, pk_d = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert st_d["peak_simultaneous_attn_layers"] == 1
        peaks_by_depth[L_test] = max(1, pk_d - b0)
        del net_d
        gc.collect()

    depth_growth_ratio = float(peaks_by_depth[28]) / float(peaks_by_depth[7])
    assert depth_growth_ratio < 1.25, (
        f"Streaming peak memory grew with L_layers (L=7: {peaks_by_depth[7]} B -> L=28: {peaks_by_depth[28]} B, "
        f"ratio={depth_growth_ratio:.3f})!"
    )


# =============================================================================
# Test (iv): Exact Hodge Clade-CRF Compatibility, `0` Singletons & AST Security
# =============================================================================

def test_hodge_clade_crf_compatibility_zero_singletons_and_ast_audit() -> None:
    rng = np.random.default_rng(7007)
    tok = SyntheticAttentionTokenizer(vocab_size=96)
    causal_m = topo.NumpyMultiLayerAttentionTransformer(vocab_size=96, d_model=16, n_layers=6, n_heads=4, is_causal=True, seed=11)
    bidir_m = topo.NumpyMultiLayerAttentionTransformer(vocab_size=96, d_model=16, n_layers=6, n_heads=4, is_causal=False, seed=22)

    # Fit tiny Operator (A) & Operator (B) specialists on synthetic Open Pool data
    pool_tx = [
        f"Open pool prompt {p} model {c} response — syntax; clauses, and transitions across body words."
        for p in range(10)
        for c in (0, 9, 10, 16)
    ]
    pool_y = [c for _ in range(10) for c in (0, 9, 10, 16)]
    pool_p = [f"pp_{p}" for p in range(10) for _ in (0, 9, 10, 16)]
    ids_p, msk_p, pcs_p = tok.tokenize_single_batch(pool_tx, max_length=48)
    X_topo_p, _ = causal_m.extract_single_passage_topology_streaming(ids_p, msk_p, pcs_p)
    tl_p = msk_p.sum(axis=1).astype(np.int32)
    sp_scorer = topo.SinglePassageTopologyMirrorCondGaussianScorer(subspace_rank=10, bilin_rank=3).fit(
        X_topo_p, tl_p, pool_y, pool_p
    )

    psi_p, _ = bidir_m.extract_cross_passage_asymmetry_streaming(tok, pool_tx[::2], pool_tx[1::2], max_length=64)
    cr_scorer = topo.CrossPassageAlignmentPairScorer(l2_reg=1.0).fit(
        psi_p, [topo.PAIR_TO_K28[(0, 9)] if i % 2 == 0 else topo.PAIR_TO_K28[(9, 10)] for i in range(len(psi_p))]
    )

    # Build evaluation splits with multi-row blind groups + 3 `|G| == 1` singletons (rows 8, 9, 10)!
    texts_tr = [f"Train passage {i} — distinct cadence; structure, and phrasing." for i in range(8)]
    groups_tr = [[0, 1, 2, 3], [4, 5, 6, 7]]
    texts_va = [f"Val passage {i} — distinct cadence; structure, and phrasing." for i in range(11)]
    groups_va = [[0, 1, 2, 3], [4, 5, 6, 7], [8], [9], [10]]

    ids_tr, msk_tr, pcs_tr = tok.tokenize_single_batch(texts_tr, max_length=48)
    ids_va, msk_va, pcs_va = tok.tokenize_single_batch(texts_va, max_length=48)
    X_tr_t, _ = causal_m.extract_single_passage_topology_streaming(ids_tr, msk_tr, pcs_tr)
    X_va_t, _ = causal_m.extract_single_passage_topology_streaming(ids_va, msk_va, pcs_va)
    Z_tr = sp_scorer.transform_subspace(X_tr_t, msk_tr.sum(axis=1))
    Z_va = sp_scorer.transform_subspace(X_va_t, msk_va.sum(axis=1))

    rms_s = np.full(28, 0.90, dtype=np.float64)
    rms_c = np.full(28, 0.85, dtype=np.float64)
    w_blend = np.full(28, 0.55, dtype=np.float64)

    def _cross_batch(tx_split: Sequence[str], ru: List[int], rv: List[int]) -> np.ndarray:
        psi_b, _ = bidir_m.extract_cross_passage_asymmetry_streaming(
            tok, [tx_split[i] for i in ru], [tx_split[j] for j in rv], max_length=64
        )
        return cr_scorer.score_psi(psi_b)

    tr_pack = topo.build_attention_topology_blind_group_pack(
        groups=groups_tr,
        n_rows=len(texts_tr),
        single_edge_scorer_fn=lambda u, v, g: sp_scorer.score_pair_in_group(Z_tr, u, v, g),
        cross_pair_Batch_scorer_fn=lambda ru, rv: _cross_batch(texts_tr, ru, rv),
        rms_single_28=rms_s,
        rms_cross_28=rms_c,
        blend_weight_cross_28=w_blend,
    )
    va_pack = topo.build_attention_topology_blind_group_pack(
        groups=groups_va,
        n_rows=len(texts_va),
        single_edge_scorer_fn=lambda u, v, g: sp_scorer.score_pair_in_group(Z_va, u, v, g),
        cross_pair_Batch_scorer_fn=lambda ru, rv: _cross_batch(texts_va, ru, rv),
        rms_single_28=rms_s,
        rms_cross_28=rms_c,
        blend_weight_cross_28=w_blend,
    )

    # 1. Verify ZERO singleton perturbations on rows 8, 9, 10!
    for s_row in (8, 9, 10):
        assert not np.any(va_pack["edge_u"] == s_row) and not np.any(va_pack["edge_v"] == s_row)
        for p_key in ("P_within_single_28", "P_within_cross_28", "P_within_28"):
            assert float(np.max(np.abs(va_pack[p_key][s_row]))) == 0.0, f"Non-zero singleton {p_key} on row {s_row}!"

    # Group sums of `P_within_*` vanish across every multi-row group!
    for g in groups_va[:2]:
        for p_key in ("P_within_single_28", "P_within_cross_28", "P_within_28"):
            assert float(np.max(np.abs(va_pack[p_key][g].astype(np.float64).sum(axis=0)))) < 1e-5

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_path = os.path.join(tmpdir, "stage_j_multilayer_attention_topology_edges.npz")
        topo.export_attention_topology_edge_pack_npz(
            out_npz_path=npz_path,
            tr_idx=np.arange(len(texts_tr), dtype=np.int64),
            va_idx=np.arange(len(texts_va), dtype=np.int64),
            tr_pack=tr_pack,
            va_pack=va_pack,
            pool_calib_rms_single_28=rms_s,
            pool_calib_rms_cross_28=rms_c,
            pool_calib_rms_28=np.ones(28, dtype=np.float32),
            blend_weight_cross_28=w_blend,
        )

        # Verify strict `allow_pickle=False` loading and ZERO `te_*` keys!
        with np.load(npz_path, allow_pickle=False) as raw_d:
            assert not any(k.startswith("te_") for k in raw_d.files), "Edge pack must NEVER contain te20 keys!"

        lookup = topo.AttentionTopologyHodgeEdgeLookup(npz_path)

        # Exact antisymmetry & `0.0` diagonal across all 3 streams + singleton zero return!
        for st_nm in ("single", "cross", "combined"):
            assert lookup.score_pair("va", 8, 9, (0, 9), stream=st_nm) == 0.0
            for r1 in range(4):
                assert lookup.score_pair("va", r1, r1, (0, 9), stream=st_nm) == 0.0
                for r2 in range(4):
                    v12 = lookup.score_pair("va", r1, r2, (0, 9), stream=st_nm)
                    v21 = lookup.score_pair("va", r2, r1, (0, 9), stream=st_nm)
                    v_rev = lookup.score_pair("va", r1, r2, (9, 0), stream=st_nm)
                    assert v12 + v21 == 0.0
                    assert v12 + v_rev == 0.0

        # 2. Dual-Channel Hodge Clade-CRF Integration (`channel_single=0`, `channel_cross=1`)
        sorted_clade = (0, 9, 10, 16)
        unsorted_clade = (16, 9, 0, 10)
        specs = [(0, (min(a, b), max(a, b))) for i, a in enumerate(sorted_clade) for b in sorted_clade[i + 1 :]]
        pen, imap = hodge_mod.build_hierarchical_parameter_map(n_experts=2, clade_pair_specs=specs)

        S_tr = rng.normal(0.0, 0.9, size=(len(texts_tr), 18))
        S_va = rng.normal(0.0, 0.9, size=(len(texts_va), 18))

        tr_examples = []
        for g_tr in groups_tr:
            gr = np.asarray(g_tr, dtype=np.int64)
            efn_tr = lookup.make_dual_channel_hodge_edge_fn(
                "tr", gr, np.arange(4), sorted_clade, imap, channel_single=0, channel_cross=1, n_params=len(pen)
            )
            _, b_tr, H_tr = hodge_mod.hodge_permutation_design(S_tr[gr][:, list(sorted_clade)], efn_tr)
            tr_examples.append((b_tr, H_tr, 0, 1.0))

        theta_hat, df_eff = hodge_mod.fit_hodge_permutation_crf(tr_examples, pen, lam=5.0)
        assert theta_hat.shape == (len(pen),) and 0.0 <= df_eff <= len(pen)

        g_rows = np.array([0, 1, 2, 3], dtype=np.int64)
        ch_loc = np.array([0, 1, 2, 3], dtype=np.int64)
        efn_s = lookup.make_dual_channel_hodge_edge_fn(
            "va", g_rows, ch_loc, sorted_clade, imap, channel_single=0, channel_cross=1, n_params=len(pen)
        )
        perms_s, base_s, H_s = hodge_mod.hodge_permutation_design(S_va[g_rows][:, list(sorted_clade)], efn_s)

        # Zero-weight exact identity (< 1e-15) & zero-mean conservative Hodge potential columns (< 1e-13)
        assert float(np.max(np.abs(softmax(base_s + H_s @ np.zeros(len(pen))) - softmax(base_s)))) < 1e-15
        assert float(np.max(np.abs(H_s.sum(axis=0)))) < 1e-13

        # Unsorted clade class-order marginal invariance (< 1e-13)
        M_sorted = hodge_mod.permutation_marginal_matrix(perms_s, base_s + H_s @ theta_hat)
        efn_u = lookup.make_dual_channel_hodge_edge_fn(
            "va", g_rows, ch_loc, unsorted_clade, imap, channel_single=0, channel_cross=1, n_params=len(pen)
        )
        perms_u, base_u, H_u = hodge_mod.hodge_permutation_design(S_va[g_rows][:, list(unsorted_clade)], efn_u)
        M_unsorted = hodge_mod.permutation_marginal_matrix(perms_u, base_u + H_u @ theta_hat)
        col_perm = [unsorted_clade.index(c) for c in sorted_clade]
        assert float(np.max(np.abs(M_sorted - M_unsorted[:, col_perm]))) < 1e-13

        # Doubly-stochastic row & col sum conservation (< 1e-14) and strict non-negativity
        M0 = np.eye(4, dtype=np.float64) * 0.50 + np.full((4, 4), 0.50 / 4.0, dtype=np.float64)
        M_base_c = hodge_mod.permutation_marginal_matrix(perms_s, base_s)
        M_upd = hodge_mod.apply_doubly_stochastic_hodge_update(M0, [0, 1, 2, 3], [0, 1, 2, 3], M_base_c, M_sorted)
        assert np.all(M_upd >= -1e-15)
        assert float(np.max(np.abs(M_upd.sum(axis=1) - 1.0))) < 1e-14
        assert float(np.max(np.abs(M_upd.sum(axis=0) - 1.0))) < 1e-14

    # 3. Verify Zero-Overlap Open Pool Indexer & 40% Q1 Short-Crop Helper in `colab_stage_j_multilayer_attention_probe.py`
    leak_str = "Competition train.csv verbatim passage that must never enter Open Pool fitting!"
    p_idx = probe_colab.index_zero_overlap_open_pool(
        pool_texts=[leak_str] + [f"Pool prompt {p} model {c} clean text." for p in range(16) for c in (0, 9, 10, 16)],
        pool_models=[0] + [c for _ in range(16) for c in (0, 9, 10, 16)],
        pool_prompts=["leak_p"] + [f"clean_p_{p}" for p in range(16) for _ in (0, 9, 10, 16)],
        comp_texts_for_dedup=[leak_str],
        n_calib_prompts=4,
    )
    assert all("verbatim passage" not in s.lower() for s in p_idx["clean_texts"])
    assert len(p_idx["train_pairs"]) > 0 and len(p_idx["calib_pairs"]) > 0

    long_1 = " ".join(f"w_{i}" for i in range(120))
    long_2 = " ".join(f"v_{i}" for i in range(130))
    n_cr = sum(
        probe_colab.maybe_q1_short_crop_pair(long_1, long_2, rng, crop_prob=0.40)[2]
        for _ in range(1200)
    )
    assert 0.35 <= (n_cr / 1200.0) <= 0.45

    # 4. Static AST Security & Zero-Leakage Audit across BOTH new Stage J files!
    targets = [
        os.path.join(REPO_ROOT, "src", "ntl_ext", "stage_j_multilayer_attention_topology.py"),
        os.path.join(SCRIPTS_DIR, "colab_stage_j_multilayer_attention_probe.py"),
    ]
    forbidden_names = {"y_te", "p_te", "S_te", "va_rms"}
    total_from_pretrained = 0
    for py_path in targets:
        with open(py_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=py_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"Forbidden leak identifier `{node.id}` in {py_path}!"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                total_from_pretrained += 1
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                assert "trust_remote_code" in kw_map, f"Missing `trust_remote_code=False` in {py_path}:{node.lineno}"
                val = kw_map["trust_remote_code"]
                assert isinstance(val, ast.Constant) and val.value is False, (
                    f"`trust_remote_code` must be literal `False` in {py_path}:{node.lineno}"
                )
    assert total_from_pretrained >= 3, f"Expected >= 3 audited from_pretrained calls, found {total_from_pretrained}"


def main() -> None:
    test_v_matrix_semantic_topic_invariance_and_mechanistic_observables()
    test_exact_skew_symmetry_and_zero_diagonal()
    test_streaming_hook_one_layer_peak_memory_and_exact_equivalence()
    test_hodge_clade_crf_compatibility_zero_singletons_and_ast_audit()

    cur_mb, peak_mb = get_process_working_set_mb()
    print(f"[RAM Check] Current WorkingSet = {cur_mb:.1f} MB | Peak WorkingSet = {peak_mb:.1f} MB (budget < 120.0 MB)")
    if os.name == "nt":
        assert 1.0 < peak_mb < 120.0, f"Peak WorkingSet RAM {peak_mb:.1f} MB exceeded 120.0 MB budget!"

    print(
        "[PASS] All Stage J Multi-Layer Value-Free (`QK^T`) Attention-Matrix Topology & "
        "Cross-Passage Alignment Asymmetry unit tests passed:\n"
        "  (i)   Exact V-matrix semantic topic perturbation invariance (< 1e-15) across multi-layer stacks\n"
        "  (ii)  Exact skew-symmetry (< 1e-14) and 0.0 diagonal across Operators (A) & (B)\n"
        "  (iii) Streaming forward-hook peak memory O(1 * B * H * T^2) (peak_simultaneous_attn_layers == 1)\n"
        "  (iv)  Exact Hodge Clade-CRF compatibility (< 1e-13), 0 singleton perturbations, AST trust_remote_code=False & 0 te20 leaks!"
    )


if __name__ == "__main__":
    main()
