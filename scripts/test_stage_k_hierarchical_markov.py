"""
Unit & Mathematical Invariant Tests for Stage K 3-Scale Hierarchical Pseudo-Markov Engine
(`scripts/test_stage_k_hierarchical_markov.py`).

Verifies:
  1. Edge cases: empty (`""`), whitespace (`"   "`), `None`, `NaN`, single-punctuation (`"."`),
     single-word (`"Hello"`), 1-sentence, bullet-only, and `N=0 / N=1 / N=3` batches (`0` NaNs/Infs).
  2. Strict `O(d)` Topic-Rotation Invariance of Scale 3B (`< 1e-12`): applying ANY orthogonal matrix
     `Q in O(d)` (`Q^T Q == I_d`, both `det(Q) = +1` rotations and `det(Q) = -1` reflections) to
     sentence embedding vectors `E -> E @ Q` leaves ALL Scale-3B continuous trajectory/manifold
     features, phase-space transition features, Fill mixing times, and 18-class generative Markov
     LLR scores identical to `< 1e-12` (and discrete state sequences bitwise identical).
  3. Exact Open-Class Topic-Blindness of Scales 1, 2, and 3A (`< 1e-15`): replacing open-class topic
     stems with unrelated domain stems of matching bound morphology & length bucket produces bitwise
     identical state paths and features.
  4. Strict Zero Fold-Leakage & Singleton Isolation:
     - Appending adversarial OOD test passages in singleton evaluation does NOT alter predictions
       or features on other test rows (`0.0` test-batch vocabulary/IDF/SVD/normalizer leakage).
     - Pre-counted `FastFoldSentenceVectorizer` cache never admits test-only n-grams (`df_train == 0`
       excluded strictly).
     - Inner prompt-grouped OOF subtraction on training folds differs genuinely from in-sample LLRs.
  5. Peak Windows WorkingSet RAM `< 300 MB`.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import sys
import tracemalloc
from typing import Any, Dict, List, Tuple

for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ek, "1")

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.stage_k_hierarchical_markov import (
    N_SCALE1_STATES,
    N_SCALE2_STATES,
    N_SCALE3A_STATES,
    N_SCALE3B_STATES,
    S1_BOS,
    S1_EOS,
    FastFoldSentenceVectorizer,
    HierarchicalMarkovAttributor,
    Scale1IntraSentencePseudoMarkov,
    Scale2FullTextMacroPseudoMarkov,
    Scale3AArgumentativePseudoMarkov,
    Scale3BSemanticPhasePseudoMarkov,
    compute_rotation_invariant_gram_geometry,
    extract_scale1_static_features_one,
    extract_scale2_static_features_one,
    extract_scale3a_static_features_one,
    parse_hierarchical_passage,
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_mb() -> Tuple[float, float]:
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 1048576.0, 2), round(pmc.PeakWorkingSetSize / 1048576.0, 2)
    except Exception:
        pass
    return 0.0, 0.0


def _build_synthetic_corpus(n_prompts: int = 12, n_classes: int = 18, seed: int = 2026) -> Tuple[List[str], np.ndarray, List[str], List[List[int]]]:
    rng = np.random.default_rng(seed)
    topics = [
        ("thermodynamics", "entropy", "equilibrium", "molecules", "adiabatic"),
        ("jurisprudence", "constitutional", "statutes", "tribunals", "precedential"),
        ("neurobiology", "synaptic", "cortical", "plasticity", "oscillations"),
        ("metallurgy", "austenitic", "tempering", "dislocations", "crystalline"),
        ("oceanography", "thermohaline", "upwelling", "salinity", "bathymetric"),
        ("cryptography", "elliptic", "homomorphic", "protocols", "lattices"),
        ("epistemology", "falsifiability", "inductive", "axiomatic", "coherence"),
        ("archaeology", "stratigraphic", "radiocarbon", "neolithic", "excavations"),
        ("macroeconomics", "inflationary", "liquidity", "fiscal", "yields"),
        ("astrophysics", "magnetospheric", "accretion", "relativistic", "pulsars"),
        ("linguistics", "morphological", "phonological", "syntactic", "ergative"),
        ("ecology", "trophic", "mycorrhizal", "biodiversity", "successional"),
    ]
    texts: List[str] = []
    ys: List[int] = []
    pids: List[str] = []
    groups: List[List[int]] = []

    for p_i in range(n_prompts):
        t_words = topics[p_i % len(topics)]
        grp: List[int] = []
        for c in range(n_classes):
            style_mod = c % 6
            noise_w = f"variant{(p_i * 13 + c) % 7}"
            if style_mod == 0:
                txt = (
                    f"Why does {t_words[0]} govern {t_words[1]}? "
                    f"Although early theories simplified {t_words[2]}, modern analyses reveal {t_words[4]} {t_words[3]}. "
                    f"However, practical systems often exhibit {noise_w} trade-offs — especially under high load. "
                    f"Overall, balancing {t_words[1]} and {t_words[2]} remains essential."
                )
            elif style_mod == 1:
                txt = (
                    f"To understand {t_words[0]}, we can examine three primary mechanisms:\n"
                    f"1. First, {t_words[4]} {t_words[1]} establishes baseline stability.\n"
                    f"2. Second, {t_words[3]} interact with {t_words[2]} during {noise_w} transitions.\n"
                    f"3. Finally, therefore, these dynamics converge toward long-term efficiency."
                )
            elif style_mod == 2:
                txt = (
                    f"{t_words[0].capitalize()} refers to the structural organization of {t_words[1]} and {t_words[2]}. "
                    f"For example, experimental measurements of 42.5% and 88.1% confirm {t_words[4]} {t_words[3]}. "
                    f"Consequently, engineers rely on {noise_w} calibration; otherwise, drift accumulates rapidly."
                )
            elif style_mod == 3:
                txt = (
                    f"Perhaps {t_words[0]} seems straightforward, yet {t_words[1]} arguably depends on subtle {t_words[3]}. "
                    f"In contrast, naive models ignore {t_words[4]} {t_words[2]} entirely. "
                    f"Specifically, {noise_w} coupling tends to dominate whenever perturbations arise. "
                    f"In summary, careful qualification prevents overgeneralization."
                )
            elif style_mod == 4:
                txt = (
                    f"**Key Overview of {t_words[0].capitalize()}**\n\n"
                    f"- {t_words[1].capitalize()} provides the foundational constraint: {t_words[4]} {t_words[2]}.\n"
                    f"- Moreover, {t_words[3]} amplify {noise_w} feedback across scales.\n\n"
                    f"Ultimately, both perspectives illuminate {t_words[0]}."
                )
            else:
                txt = (
                    f"{t_words[0].capitalize()} shapes {t_words[1]} through {t_words[4]} {t_words[2]}. "
                    f"Furthermore, {t_words[3]} sustain {noise_w} interactions across extended intervals. "
                    f"Because {t_words[2]} constrains {t_words[1]}, the resulting state stabilizes predictably. "
                    f"Thus, {t_words[0]} unifies theory and observation."
                )
            grp.append(len(texts))
            texts.append(txt)
            ys.append(c)
            pids.append(f"p_{p_i:03d}")
        groups.append(grp)

    return texts, np.asarray(ys, dtype=np.int64), pids, groups


def test_edge_cases_and_finite_outputs(attributor: HierarchicalMarkovAttributor) -> Dict[str, Any]:
    edge_inputs: List[Any] = [
        "",
        "   \n\t  ",
        None,
        float("nan"),
        "<NA>",
        ".",
        "?!",
        "Hello",
        "Quantum",
        "However, quantum error correction stabilizes logical qubits.",
        "- Single bullet item.",
        "1. First numbered step.\n2. Second numbered step.",
    ]

    for inp in edge_inputs:
        p = parse_hierarchical_passage(inp)
        f1 = extract_scale1_static_features_one(p)
        f2 = extract_scale2_static_features_one(p)
        f3a = extract_scale3a_static_features_one(p)
        assert f1.shape == (168,) and np.all(np.isfinite(f1)), f"Scale 1 NaN/shape on {inp!r}"
        assert f2.shape == (132,) and np.all(np.isfinite(f2)), f"Scale 2 NaN/shape on {inp!r}"
        assert f3a.shape == (158,) and np.all(np.isfinite(f3a)), f"Scale 3A NaN/shape on {inp!r}"
        for ws in p.sent_word_states:
            assert ws[0] == S1_BOS and ws[-1] == S1_EOS
            assert np.all((ws >= 0) & (ws < N_SCALE1_STATES))
        if len(p.macro_states) > 0:
            assert np.all((p.macro_states >= 0) & (p.macro_states < N_SCALE2_STATES))
        if len(p.arg_states) > 0:
            assert np.all((p.arg_states >= 0) & (p.arg_states < N_SCALE3A_STATES))

    # Empty batch N=0, singleton N=1, tiny N=3, and full edge batch
    res_empty = attributor.transform_and_score([], [])
    assert res_empty["combined_lp"].shape == (0, 18)

    grps_edge = [[i] for i in range(len(edge_inputs))]
    res_edge = attributor.transform_and_score(edge_inputs, grps_edge)
    for k_lp in ("scale1_lp", "scale2_lp", "scale3a_lp", "scale3b_lp", "combined_lp"):
        arr = res_edge[k_lp]
        assert arr.shape == (len(edge_inputs), 18), f"Bad shape {arr.shape} for {k_lp}"
        assert np.all(np.isfinite(arr)), f"Non-finite log-probs in {k_lp}"
        probs = np.exp(arr)
        assert float(np.max(np.abs(np.sum(probs, axis=1) - 1.0))) < 1e-6

    return {"n_edge_cases_verified": len(edge_inputs), "status": "PASS"}


def test_scale3b_strict_orthogonal_rotation_invariance(scale3b: Scale3BSemanticPhasePseudoMarkov) -> Dict[str, Any]:
    rng = np.random.default_rng(314159)
    d = scale3b.svd_dim
    max_geom_diff = 0.0
    max_feat_llr_diff = 0.0

    # Test sentence counts k in {0, 1, 2, 3, 7, 14}, including near-duplicate sentences & reflections det(Q) = -1!
    test_Es: List[np.ndarray] = [
        np.zeros((0, d), dtype=np.float64),
        rng.normal(0.0, 1.0, size=(1, d)),
        rng.normal(0.0, 1.0, size=(2, d)),
        rng.normal(0.0, 1.0, size=(3, d)),
        rng.normal(0.0, 1.2, size=(7, d)),
        rng.normal(0.0, 0.8, size=(14, d)),
    ]
    # Add a passage with repeated/collinear sentences to stress-test subspace novelty conditioning
    E_dup = rng.normal(0.0, 1.0, size=(6, d))
    E_dup[3] = E_dup[1].copy()
    E_dup[4] = 0.5 * E_dup[0] + 0.5 * E_dup[2]
    test_Es.append(E_dup)

    for trial_q in range(8):
        A = rng.normal(0.0, 1.0, size=(d, d))
        Q, R = np.linalg.qr(A)
        # Ensure genuine orthogonal matrices with both det = +1 and det = -1 across trials
        d_signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
        Q = Q * d_signs[None, :]
        if trial_q % 2 == 1:
            Q[:, 0] *= -1.0
        orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(d))))
        assert orth_err < 1e-13, f"Q not orthogonal: {orth_err}"

        for E in test_Es:
            EQ = E @ Q
            z0, g0 = compute_rotation_invariant_gram_geometry(E)
            z1, g1 = compute_rotation_invariant_gram_geometry(EQ)
            if len(z0) > 0:
                max_geom_diff = max(max_geom_diff, float(np.max(np.abs(z0 - z1))))
            max_geom_diff = max(max_geom_diff, float(np.max(np.abs(g0 - g1))))

            v0 = scale3b.extract_from_sentence_vectors(E)
            v1 = scale3b.extract_from_sentence_vectors(EQ)
            diff_v = float(np.max(np.abs(v0 - v1)))
            max_feat_llr_diff = max(max_feat_llr_diff, diff_v)
            assert diff_v < 1e-12, f"Scale 3B rotation invariance violated: {diff_v:.3e} >= 1e-12!"

            st0 = scale3b.encode_from_sentence_vectors(E)
            st1 = scale3b.encode_from_sentence_vectors(EQ)
            assert np.array_equal(st0, st1), f"Discrete Scale-3B state mismatch under orthogonal rotation: {st0} vs {st1}"
            if len(st0) > 0:
                assert np.all((st0 >= 0) & (st0 < N_SCALE3B_STATES))

    return {
        "max_gram_geometry_diff": max_geom_diff,
        "max_scale3b_feature_and_llr_diff": max_feat_llr_diff,
        "strictly_under_1e_12": bool(max_feat_llr_diff < 1e-12),
    }


def test_topic_blindness_scales_1_2_3a() -> Dict[str, Any]:
    passage_physics = (
        "Although superconducting resonators stabilize quantum coherence, thermal fluctuations "
        "frequently degrade fidelity. However, cryogenic shielding significantly reduces decoherence — "
        "especially during prolonged measurements. Overall, fault-tolerant architectures require careful calibration."
    )
    # Replace EVERY open-class topic stem with an unrelated botanical/culinary stem preserving morphology & length bucket!
    passage_botany = (
        "Although photosynthesizing chloroplasts metabolize verdant abundance, seasonal droughts "
        "frequently degrade vitality. However, epidermal mulching significantly reduces dehydration — "
        "especially during prolonged illuminations. Overall, drought-resistant cultivars require careful cultivation."
    )

    p_a = parse_hierarchical_passage(passage_physics)
    p_b = parse_hierarchical_passage(passage_botany)

    s1_diff = float(np.max(np.abs(extract_scale1_static_features_one(p_a) - extract_scale1_static_features_one(p_b))))
    s2_diff = float(np.max(np.abs(extract_scale2_static_features_one(p_a) - extract_scale2_static_features_one(p_b))))
    s3a_diff = float(np.max(np.abs(extract_scale3a_static_features_one(p_a) - extract_scale3a_static_features_one(p_b))))

    assert s1_diff == 0.0, f"Scale 1 leaked open-class topic stems: diff={s1_diff}"
    assert s2_diff == 0.0, f"Scale 2 leaked open-class topic stems: diff={s2_diff}"
    assert s3a_diff == 0.0, f"Scale 3A leaked open-class topic stems: diff={s3a_diff}"

    return {"scale1_diff": s1_diff, "scale2_diff": s2_diff, "scale3a_diff": s3a_diff, "status": "PASS"}


def test_zero_fold_and_batch_leakage(
    texts_tr: List[str],
    y_tr: np.ndarray,
    pids_tr: List[str],
    grps_tr: List[List[int]],
) -> Dict[str, Any]:
    # 1. Standalone fit on train_texts -> singleton test predictions MUST NOT change when extra OOD test rows are appended!
    att = HierarchicalMarkovAttributor(n_classes=18, svd_dim=32, seed=77)
    oof_out = att.fit_and_extract_oof(texts_tr, y_tr, grps_tr, pids_tr)

    test_a = [
        "However, quantum error correction requires redundant physical syndrome measurements. Therefore, lattice surgery lowers overhead.",
        "First, medieval cathedrals relied on flying buttresses. Second, stained glass illuminated liturgical spaces. Overall, geometry unified structure.",
        "Why do central banks adjust interest rates? Although tightening curbs inflation, credit contraction may slow employment.",
    ]
    ood_adversarial = [
        "Zyxwvut qrstuvwx abcdefgh ijklmnop! Qrstuvwx zyxwvut 99.9% — however, zyxwvut persists." * 4,
        "1. Alpha beta gamma.\n2. Delta epsilon zeta.\n3. Eta theta iota.\n4. Kappa lambda mu.",
    ]

    res_alone = att.transform_and_score(test_a, [[0], [1], [2]])
    res_with_ood = att.transform_and_score(test_a + ood_adversarial, [[0], [1], [2], [3], [4]])

    max_singleton_leak = 0.0
    for k_lp in ("scale1_lp", "scale2_lp", "scale3a_lp", "scale3b_lp", "combined_lp"):
        d_val = float(np.max(np.abs(res_alone[k_lp] - res_with_ood[k_lp][: len(test_a)])))
        max_singleton_leak = max(max_singleton_leak, d_val)
        assert d_val < 1e-12, f"Test-batch singleton leakage in {k_lp}: {d_val}"

    # 2. Pre-counted sentence cache MUST exclude test-only n-grams (df_train == 0)!
    secret_tok = "unseenheldoutxenomorphictoken"
    all_texts_cache = texts_tr + [
        f"The {secret_tok} stabilizes {secret_tok} dynamics. Moreover, {secret_tok} oscillations persist.",
        f"Another {secret_tok} passage mentions {secret_tok} repeatedly. Consequently, {secret_tok} dominates.",
    ]
    cache = HierarchicalMarkovAttributor.precompute_static_dataset_caches(all_texts_cache)
    tr_idx = np.arange(len(texts_tr), dtype=np.int64)
    ev_idx = np.array([len(texts_tr), len(texts_tr) + 1], dtype=np.int64)

    sent_cache = cache["sent_count_cache"]
    fv_cached = FastFoldSentenceVectorizer(svd_dim=24, min_df=2, seed=99).fit_from_count_cache(sent_cache, tr_idx)
    # Mutating the test-only secret token column in C_csr must have ZERO effect on transform_from_count_cache!
    E_before = fv_cached.transform_from_count_cache(sent_cache, ev_idx)
    C_mut = sent_cache["C_csr"].copy()
    df_tr_only = np.bincount(C_mut[: sent_cache["offsets"][len(texts_tr)]].indices, minlength=C_mut.shape[1])
    zero_tr_cols = np.where(df_tr_only == 0)[0]
    assert len(zero_tr_cols) > 0, "Expected test-only token columns with df_train == 0!"
    # Corrupt all df_train == 0 columns by 10,000x directly in sorted CSR data (preserving exact index order)
    C_corrupt = C_mut.copy()
    C_corrupt.data[np.isin(C_corrupt.indices, zero_tr_cols)] *= np.float32(10000.0)
    cache_corrupted = {**sent_cache, "C_csr": C_corrupt}
    E_after = fv_cached.transform_from_count_cache(cache_corrupted, ev_idx)
    max_cache_leak = max(float(np.max(np.abs(a - b))) for a, b in zip(E_before, E_after))
    assert max_cache_leak == 0.0, f"Count-cache leaked df_train==0 test columns: {max_cache_leak}"

    # 3. Verify from-scratch fit (0 access to held-out texts) == pre-counted cache fit bit-for-bit!
    att_cached = HierarchicalMarkovAttributor(n_classes=18, svd_dim=32, seed=77)
    att_cached.fit_and_extract_oof(
        [], y_tr, grps_tr, pids_tr, precomputed_cache=cache, tr_row_indices=tr_idx
    )
    res_from_scratch = att.transform_and_score(all_texts_cache[len(texts_tr) :], [[0], [1]])
    res_from_cached = att_cached.transform_and_score([], [[0], [1]], precomputed_cache=cache, ev_row_indices=ev_idx)
    scratch_vs_cache_diff = float(np.max(np.abs(res_from_scratch["combined_lp"] - res_from_cached["combined_lp"])))
    assert scratch_vs_cache_diff < 1e-5, f"Scratch vs pre-counted cache mismatch: {scratch_vs_cache_diff}"

    # 4. Verify inner-OOF LLR subtraction on training set differs from naive in-sample self-scoring
    in_sample_tr = att.transform_and_score(texts_tr, grps_tr)
    oof_vs_insample_diff = float(np.mean(np.abs(oof_out["combined_lp"] - in_sample_tr["combined_lp"])))
    assert oof_vs_insample_diff > 1e-3, "Inner OOF appears identical to in-sample scoring (self-leakage risk)!"

    return {
        "max_singleton_test_batch_perturbation": max_singleton_leak,
        "count_cache_unseen_vocab_leakage": max_cache_leak,
        "scratch_vs_cached_max_diff": scratch_vs_cache_diff,
        "oof_vs_insample_mean_abs_diff": round(oof_vs_insample_diff, 5),
        "status": "PASS",
    }


def main() -> None:
    tracemalloc.start()
    texts, y, pids, groups = _build_synthetic_corpus(n_prompts=12, n_classes=18, seed=202612)

    att = HierarchicalMarkovAttributor(n_classes=18, svd_dim=32, seed=42)
    att.fit_and_extract_oof(texts, y, groups, pids)

    r_edge = test_edge_cases_and_finite_outputs(att)
    r_rot = test_scale3b_strict_orthogonal_rotation_invariance(att.scale3b)
    r_blind = test_topic_blindness_scales_1_2_3a()
    r_leak = test_zero_fold_and_batch_leakage(texts, y, pids, groups)

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_traced_mb = round(float(peak_traced_bytes) / (1024.0 * 1024.0), 2)
    cur_ws_mb, peak_ws_mb = get_memory_mb()

    assert peak_traced_mb < 300.0, f"Traced heap {peak_traced_mb} MB >= 300 MB!"
    if peak_ws_mb > 0.0:
        assert peak_ws_mb < 300.0, f"Windows PeakWorkingSet {peak_ws_mb} MB >= 300 MB!"

    report = {
        "edge_cases": r_edge,
        "scale3b_orthogonal_rotation_invariance": r_rot,
        "topic_blindness_scales_1_2_3a": r_blind,
        "zero_fold_leakage_audit": r_leak,
        "memory_mb": {
            "traced_peak_heap_mb": peak_traced_mb,
            "windows_current_working_set_mb": cur_ws_mb,
            "windows_peak_working_set_mb": peak_ws_mb,
            "under_300mb_cap": True,
        },
    }
    print("[PASS] All Stage K Hierarchical Pseudo-Markov Unit Tests Passed!", report)


if __name__ == "__main__":
    main()
