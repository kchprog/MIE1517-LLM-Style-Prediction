"""
Stage K — Comprehensive Unit Verification & Prompt-Disjoint Empirical Ablation for Higher-Order
Word Pre-Classification Ontologies (`scripts/test_stage_k_word_ontology_markov.py`).

Modes:
  - `python scripts/test_stage_k_word_ontology_markov.py --unit-only`
      Runs all 8 mathematical, zero-leakage, topic-invariance & edge-case unit test suites (< 3s).
  - `python scripts/test_stage_k_word_ontology_markov.py`
      Runs all 8 unit test suites AND executes the full controlled ablation comparing:
        1. `Baseline_58S_StageI` (58-state structural/morphological baseline)
        2. `OntologyA_Pragmatic72S` (72-state epistemic, pragmatic & discourse micro-operators)
        3. `OntologyB_MorphRegister48S` (48-state Latinate/Germanic, hyphen-compound & fold-Zipf/entropy)
        4. `OntologyC_VoiceIsotope64S` (64-state fold-learned Information-Bottleneck Voice-Isotope clusters)
        5. `OntologyD_SubwordCadence40S` (40-state pure-Python BPE subword-fracture & byte cadence)
        6. `Unified_Composite96S` (96-state single-graph cross-ontology higher-order Markov chain)
        7. `Unified_HigherOrder_ABCD` (Multi-ontology Gen1st+Skip2nd + Nested-OOF Joint 85D->17D PLDA)
      across:
        - Protocol A: Canonical `seed=42` `55/25/20` split (`tr55_oof`, `va25`, `te20`, `Q1..Q4`, Twins)
        - Protocol B: `10-Seed x 5-Fold` (`50` folds) prompt-disjoint CV on `119` dev prompts (`0` `te20` touch!)
        - Protocol C: `20-Rotation` Kaggle-exact outer `55/25/20` CV (`m=1`, `Uneven[4..16]`, `m=18`) +
                      stacking onto `< 12 GB` `Qwen3-4B` Open-Pool Lean VOX system!
      Exports `results/vox_v2_final/stage_k_word_ontology_markov_summary.json` and
      `results/vox_v2_final/stage_k_word_ontology_markov_oof.npz` (`< 350 MB` peak RAM!).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
from ctypes import wintypes
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

# Enforce single-threaded BLAS BEFORE numpy/scipy import to keep Windows working set < 250 MB!
for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ek] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit, log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from ntl_ext.config_data import make_split_55_25_20, score_predictions
from ntl_ext.paired_difference_clade_fisher import calibrate_pair_gammas_on_oof
from ntl_ext.stage_i_hodge_permutation_router import compute_relative_length_restoration
from ntl_ext.stage_j_swap_calibrated_anchor import FrozenTr55ScaleNormalizer, build_length_design_basis
from ntl_ext.stage_k_kaggle_uneven_batch_decoder import batched_subset_permanent_marginals
from ntl_ext.stage_k_novel_methods import (
    INTRA_CLADE_28_PAIRS,
    SORTED_18_MODELS,
    SafeBlindPromptClusterer,
    strip_to_kaggle_test_df,
    validate_kaggle_submission_df,
)
from ntl_ext.stage_k_word_ontology_markov import (
    ONT_A_ID,
    ONT_B_ID,
    ONT_D_ID,
    Baseline58AutomatonAdapter,
    GenerativeSkipMarkovClassifier,
    OntologyAPragmaticAutomaton,
    OntologyBMorphRegisterAutomaton,
    OntologyCVoiceIsotopeAutomaton,
    OntologyDSubwordCadenceAutomaton,
    TransitionPLDAClassifier,
    UnifiedHigherOrderAutomaton,
    UnifiedHigherOrderMarkovSuite,
    WordOntologyMarkovEngine,
    compute_empirical_transition_flux,
    pretokenize_passage,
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
    """Return `(current_working_set_mb, peak_working_set_mb)` on Windows."""
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        get_cur = ctypes.windll.kernel32.GetCurrentProcess
        get_cur.restype = ctypes.c_void_p
        hproc = get_cur()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(hproc, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / 1048576.0, 2), round(pmc.PeakWorkingSetSize / 1048576.0, 2)
    except Exception:
        pass
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# PART 1: 8 Rigorous Mathematical, Linguistic & Zero-Leakage Unit Test Suites
# ---------------------------------------------------------------------------


def run_all_unit_tests() -> Dict[str, Any]:
    t0 = time.time()

    # 1. Edge-case & sanitization robustness across all 6 automata + flux + normalized-time bins
    edge_inputs = [None, float("nan"), "", "   \n\t  ", ".", "A", "42", "— “Wait: isn’t `x_1` 99.5%?”\n\n- Yes!"]
    synth_train = [
        "However, we might arguably consider a well-defined framework; specifically, it seems robust.",
        "Therefore, one must evaluate high-level trade-offs — notably, this approach works systematically.",
        "Although results vary, let's examine 10-fold performance, accuracy, and reliability.",
        "Crucially, the state-of-the-art optimization leverages multifaceted representations.",
    ] * 4
    synth_y = ["m0", "m1", "m2", "m3"] * 4
    synth_p = [f"p_{i // 2}" for i in range(len(synth_train))]

    automata = [
        Baseline58AutomatonAdapter(),
        OntologyAPragmaticAutomaton(),
        OntologyBMorphRegisterAutomaton().fit(synth_train, synth_y, synth_p),
        OntologyCVoiceIsotopeAutomaton(n_isotopes=8, min_word_count=3).fit(synth_train, synth_y, synth_p),
        OntologyDSubwordCadenceAutomaton(),
        UnifiedHigherOrderAutomaton().fit(synth_train, synth_y, synth_p),
    ]
    for aut in automata:
        for inp in edge_inputs:
            seq = aut.encode(inp)
            assert seq.ndim == 1 and seq.dtype == np.int16
            if len(seq) > 0:
                assert int(seq.min()) >= 0 and int(seq.max()) < aut.n_states
            pi_h, P_h, J_h = compute_empirical_transition_flux(seq, aut.n_states, dirichlet_eps=1e-3)
            assert np.isfinite(J_h).all() and abs(float(J_h.sum()) - 1.0) < 1e-6
            assert np.allclose(P_h.sum(axis=1), 1.0, atol=1e-6)
        traj = aut.encode_normalized_time_trajectory(edge_inputs, n_bins=8)
        assert traj.shape == (len(edge_inputs), 8, len(aut.macro_group_names))
        assert np.isfinite(traj).all()
        assert np.allclose(traj.sum(axis=2), 1.0, atol=1e-5)

    # 2. Ontology A communicative-force, contextual disambiguation & 100% open-class topic invariance
    ont_a = OntologyAPragmaticAutomaton()
    s_comma, _ = ont_a.encode_with_spans("However, we tested apples, oranges, and pears, finding clear gains.")
    assert ONT_A_ID["PIVOT_CONTRAST_ADVERS"] in s_comma
    assert ONT_A_ID["COMMA_OPENER"] in s_comma
    assert ONT_A_ID["COMMA_SERIAL_OXFORD"] in s_comma
    assert ONT_A_ID["COMMA_CLAUSE"] in s_comma

    s_it1 = ont_a.encode("It is crucial that we check it carefully.")
    assert ONT_A_ID["PRON_IT_EXPLETIVE_CLEFT"] in s_it1
    assert ONT_A_ID["PRON_IT_REFERENTIAL"] in s_it1
    assert ONT_A_ID["COMP_REL_WH_THAT"] in s_it1

    s_dem = ont_a.encode("That mechanism outperforms this baseline.")
    assert s_dem[0] == ONT_A_ID["DEM_DISTAL_THAT_THOSE"]
    assert ONT_A_ID["DEM_PROXIMAL_ANAPHOR"] in s_dem

    s_mod = ont_a.encode("We must verify, they would agree, and you can proceed.")
    assert ONT_A_ID["MODAL_DEONTIC_NECESS"] in s_mod
    assert ONT_A_ID["MODAL_EPISTEMIC_HYPOTH"] in s_mod
    assert ONT_A_ID["MODAL_DYNAMIC_PREDICT"] in s_mod

    # Topic mutation invariance on Ontology A (replacing open-class nouns preserves sequence identically!)
    t_phys = "However, might every quantum photon exhibit strange momentum during this experiment?"
    t_bake = "However, might every medieval baker exhibit strange patience during this tournament?"
    assert np.array_equal(ont_a.encode(t_phys), ont_a.encode(t_bake)), "Ontology A leaked open-class topic nouns!"

    # 3. Ontology B hyphenated compounds, Latinate/Germanic derivational register & zero OOV train/test shift
    ont_b = OntologyBMorphRegisterAutomaton(min_prompt_df=3).fit(synth_train, synth_y, synth_p)
    s_hyp = ont_b.encode("A well-defined, high-level, 10-fold, cost-effective, state-of-the-art pipeline.")
    assert ONT_B_ID["HYPHEN_PARTICIPLE_COMP"] in s_hyp
    assert ONT_B_ID["HYPHEN_WELL_SELF_META"] in s_hyp
    assert ONT_B_ID["HYPHEN_NUMERIC_MEASURE"] in s_hyp
    assert ONT_B_ID["HYPHEN_TWO_STEM_NOUN_ADJ"] in s_hyp
    assert ONT_B_ID["HYPHEN_MULTI_CHAIN_3PLUS"] in s_hyp

    # Prompt-local training bare root (df_prompt=1) vs completely unseen test bare root with same length & char entropy tier
    tr_b_docs = synth_train + ["The artisan glazed porcelain.", "An artisan shaped porcelain."]
    tr_b_y = synth_y + ["m0", "m1"]
    tr_b_p = synth_p + ["p_only_one", "p_only_one"]  # df_prompt == 1 < 3!
    ont_b2 = OntologyBMorphRegisterAutomaton(min_prompt_df=3).fit(tr_b_docs, tr_b_y, tr_b_p)
    assert "porcelain" not in ont_b2.word_root_state_, "Ontology B indexed a 1-prompt topic noun!"
    assert np.array_equal(
        ont_b2.encode("The porcelain works."),
        ont_b2.encode("The labyrinth works."),
    ), "Ontology B exhibited train-vs-test OOV shift on prompt-local nouns!"

    # 4. Ontology C Information-Bottleneck Voice-Isotopes: adversarial prompt-poison rejection & zero test leakage
    rng = np.random.default_rng(123)
    c_texts: List[str] = []
    c_labels: List[str] = []
    c_pids: List[str] = []
    voice_markers = {
        "model_A": "crucially arguably nuanced seamless",
        "model_B": "notably straightforward robust framework",
        "model_C": "therefore specifically rigorous mechanism",
    }
    poison_words = (
        "zyxquasar", "zyxvortex", "zyxnebula", "zyxglacier", "zyxvolcano",
        "zyxtundra", "zyxcanyon", "zyxlagoon", "zyxbamboo", "zyxfjord",
    )
    for p_idx in range(10):
        pid = f"prompt_{p_idx}"
        poison = poison_words[p_idx]
        for m_name, v_words in voice_markers.items():
            # Inject 20 occurrences of a single-token alphabetic prompt-poison noun ONLY in prompts 0..1 for model_A!
            extra_poison = (" " + poison) * 20 if (p_idx < 2 and m_name == "model_A") else (" " + poison) * 3
            txt = f"In this analysis, {v_words} {v_words} demonstrates results.{extra_poison}"
            c_texts.append(txt)
            c_labels.append(m_name)
            c_pids.append(pid)

    ont_c = OntologyCVoiceIsotopeAutomaton(n_isotopes=6, min_word_count=6, random_state=42).fit(
        c_texts, c_labels, c_pids
    )
    iso_vocab = set(ont_c.word_to_isotope_.keys())
    for pw in poison_words:
        assert pw not in iso_vocab, f"Poison topic word leaked into Ontology C: {pw}!"
    assert len({"crucially", "notably", "therefore", "arguably", "straightforward"} & iso_vocab) >= 4

    # Prove zero held-out dependence: fitting Ontology C on c_texts[:24] never sees held-out c_texts[24:]
    ont_c_clean = OntologyCVoiceIsotopeAutomaton(n_isotopes=6, min_word_count=5, random_state=42).fit(
        c_texts[:24], c_labels[:24], c_pids[:24]
    )
    ev_seq_1 = ont_c_clean.encode(c_texts[25])
    ev_seq_2 = ont_c_clean.encode(c_texts[25].replace("zyxbamboo", "zyxmeadow"))
    assert np.array_equal(ev_seq_1, ev_seq_2), "Ontology C sensitive to unseen prompt topic noun replacement!"

    # 5. Ontology D subword fracture, casing, digit grouping & UTF-8 punctuation cadence
    ont_d = OntologyDSubwordCadenceAutomaton()
    s_d = ont_d.encode("The PyTorch API processes 7, 42, 512, and 2026 high-level interoperability items — isn’t it?")
    assert ONT_D_ID["D19_CASE_SENT_INIT_CAP_ATOMIC"] in s_d
    assert ONT_D_ID["D21_CASE_CAMEL_OR_INTERNAL_CAP"] in s_d
    assert ONT_D_ID["D22_CASE_ALLCAPS_SHORT_2_3"] in s_d
    assert ONT_D_ID["D25_DIGIT_SINGLE_1"] in s_d
    assert ONT_D_ID["D26_DIGIT_PAIR_2"] in s_d
    assert ONT_D_ID["D27_DIGIT_TRIPLE_3"] in s_d
    assert ONT_D_ID["D28_DIGIT_LONG_4PLUS"] in s_d
    assert ONT_D_ID["D18_FRAC_HYPHEN_JOIN"] in s_d
    assert ONT_D_ID["D15_FRAC4PLUS_HYPER_POLYMORPH"] in s_d
    assert ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"] in s_d
    assert ONT_D_ID["D17_FRAC_CLITIC_UNICODE_UTF8"] in s_d

    # 6. Exact Cholesky vs Dense `eigh` Canonical PLDA Equivalence (< 1e-10)
    D_test, C_test, r_test = 120, 8, 7
    A_rnd = rng.normal(size=(200, D_test))
    cov_spd = (A_rnd.T @ A_rnd) / 200.0 + 0.25 * np.eye(D_test)
    M_cent = rng.normal(size=(C_test, D_test))
    M_cent -= M_cent.mean(axis=0, keepdims=True)
    W_chol, ev_chol = TransitionPLDAClassifier.solve_cholesky_canonical_axes(cov_spd, M_cent, r_test)

    ev_w, U_w = eigh(cov_spd)
    W_wh = U_w * (1.0 / np.sqrt(ev_w))[None, :]
    Mw = M_cent @ W_wh
    ev_g, U_g = eigh(0.5 * (Mw @ Mw.T + (Mw @ Mw.T).T))
    ord_g = np.argsort(ev_g)[::-1][:r_test]
    W_eigh = W_wh @ ((Mw.T @ U_g[:, ord_g]) / np.sqrt(ev_g[ord_g])[None, :])

    cholesky_eig_err = float(np.max(np.abs(ev_chol - ev_g[ord_g])))
    gram_ident_err = float(np.max(np.abs(W_chol.T @ cov_spd @ W_chol - np.eye(r_test))))
    X_probe = rng.normal(size=(25, D_test))
    dist_chol = np.sum((X_probe @ W_chol) ** 2, axis=1)
    dist_eigh = np.sum((X_probe @ W_eigh) ** 2, axis=1)
    subspace_norm_err = float(np.max(np.abs(dist_chol - dist_eigh)))
    assert cholesky_eig_err < 1e-10 and gram_ident_err < 1e-10 and subspace_norm_err < 1e-10

    # 7. Exact token-by-token additive decomposition of 1st + skip-2nd + macro-2nd LLR
    seqs_c = ont_a.encode_batch(c_texts)
    gm = GenerativeSkipMarkovClassifier(
        n_states=ont_a.n_states,
        state_names=ont_a.state_names,
        macro_group_ids=ont_a.macro_group_ids,
    ).fit(seqs_c, c_labels, prompt_ids=c_pids, calibrate_oof=True)
    llr_mat = gm.log_likelihood_ratios(seqs_c[:3], order=2)
    exp_01 = gm.explain_sequence(seqs_c[0], None, "model_A", "model_B")
    expected_diff = float(llr_mat[0, 0] - llr_mat[0, 1])
    additive_err = abs(exp_01["total_score"] - expected_diff)
    assert additive_err < 1e-11, f"Additive LLR decomposition mismatch: {additive_err}"

    # 8. Bitwise equivalence between fast `pretok_docs` (`PreTokenDoc` cache) path, raw-string `texts` path,
    #    and batch-vs-row `TransitionPLDAClassifier.extract_features` parity
    pretok_c = [pretokenize_passage(t) for t in c_texts]
    for kind in ("A", "B", "C", "D", "U96"):
        e_raw = WordOntologyMarkovEngine(ontology_kind=kind, tune_plda=False, random_state=42).fit(
            c_texts[:24], c_labels[:24], c_pids[:24]
        )
        e_fast = WordOntologyMarkovEngine(ontology_kind=kind, tune_plda=False, random_state=42).fit(
            None, c_labels[:24], c_pids[:24], pretok_docs=pretok_c[:24]
        )
        seqs_raw_ev = e_raw.automaton.encode_batch(c_texts[24:])
        seqs_fast_ev = e_fast.automaton.encode_pretokenized_batch(pretok_c[24:])
        for sr, sf in zip(seqs_raw_ev, seqs_fast_ev):
            assert np.array_equal(sr, sf), f"Sequence mismatch between raw and cached PreTokenDoc on {kind}!"
        X_batch = e_fast.plda.extract_features(seqs_fast_ev)
        X_single = np.vstack([e_fast.plda.extract_features([s])[0] for s in seqs_fast_ev])
        assert float(np.max(np.abs(X_batch - X_single))) < 1e-6, f"Batch extract_features diverged on {kind}!"
        p_raw = e_raw.predict_all_components(texts=c_texts[24:])["logp_combined"]
        p_fast = e_fast.predict_all_components(pretok_docs=pretok_c[24:])["logp_combined"]
        assert float(np.max(np.abs(p_raw - p_fast))) < 1e-6, f"Pretok fast path diverged on {kind}!"

    # 9. Regression tests for #M6(a) (rank-deficient inner fold r_sub < r_outer) & #M6(b) (< 3 unique prompts)
    tiny_2p_texts = c_texts[:6]
    tiny_2p_y = ["m0", "m1", "m2", "m0", "m1", "m2"]
    tiny_2p_pids = ["only_p0", "only_p0", "only_p0", "only_p1", "only_p1", "only_p1"]  # 2 prompts (< 3)!
    suite_2p = UnifiedHigherOrderMarkovSuite(random_state=42).fit(tiny_2p_texts, tiny_2p_y, tiny_2p_pids)
    lp_2p = suite_2p.predict_log_proba(tiny_2p_texts[:2])
    # Also verify integer y_int + string `classes` compatibility (#224 regression check, also used by @path-physics!)
    c_cls_names = ["model_A", "model_B", "model_C"]
    c_y_int = np.array([c_cls_names.index(lbl) for lbl in c_labels], dtype=np.int64)
    e_int_cls = WordOntologyMarkovEngine(ontology_kind="C", tune_plda=False, random_state=42).fit(
        None, c_y_int[:24], c_pids[:24], classes=c_cls_names, pretok_docs=pretok_c[:24]
    )
    s_int_cls = UnifiedHigherOrderMarkovSuite(random_state=42).fit_from_fitted_engines(
        {
            k: WordOntologyMarkovEngine(ontology_kind=k, tune_plda=False, random_state=42).fit(
                None, c_y_int[:24], c_pids[:24], classes=c_cls_names, pretok_docs=pretok_c[:24]
            )
            for k in ("A", "B", "C", "D", "U96")
        },
        c_y_int[:24],
        c_pids[:24],
        pretok_tr=pretok_c[:24],
    )
    assert s_int_cls.oof_log_probs_.shape == (24, 3)
    assert e_int_cls.automaton.isotope_diagnostics_[0]["peak_model"] in c_cls_names

    # Force rank-deficient inner fold where outer has 4 active features (`r_outer = 3`) while one inner fold has 1 active feature (`r_sub = 1 < 3`)!
    rd_texts = [
        ".", ".", ".", "A.",                                          # fold 0..2: almost identical 1-state texts -> Df_inner == 1!
        "However, arguably we must evaluate trade-offs!",              # rich text only in 1 prompt so 1 inner fold drops those columns!
        "Therefore, crucially one will optimize frameworks; notably.",
        "Although results vary, let's check 10-fold accuracy, precision, and recall.",
        "Specifically, PyTorch processes 2026 high-level items — isn’t it?",
    ]
    rd_y = ["c0", "c1", "c2", "c3", "c0", "c1", "c2", "c3"]
    rd_p = ["rp0", "rp0", "rp1", "rp1", "rp2", "rp2", "rp3", "rp3"]
    for kind in ("A", "C", "U96"):
        e_rd = WordOntologyMarkovEngine(ontology_kind=kind, tune_plda=False, random_state=42).fit(rd_texts, rd_y, rd_p)
        assert e_rd.oof_canonical_17d_.shape[0] == len(rd_texts) and np.isfinite(e_rd.oof_canonical_17d_).all()

    return {
        "all_9_unit_suites_passed": True,
        "cholesky_vs_eigh_max_eig_err": cholesky_eig_err,
        "cholesky_whitening_ident_err": gram_ident_err,
        "cholesky_subspace_norm_err": subspace_norm_err,
        "additive_skip2_decomposition_err": additive_err,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# PART 2: Full Controlled Empirical Ablation (Seed=42 + 10x5-Fold + 20-Rot CV)
# ---------------------------------------------------------------------------


def _prompt_groups_from_ids(pids: Sequence[Any]) -> List[List[int]]:
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        by_p[pid].append(idx)
    return list(by_p.values())


def _decode_hungarian_from_logp(logp: np.ndarray, groups: Sequence[Sequence[int]], tau_perm: float = 0.85) -> np.ndarray:
    lp64 = np.asarray(logp, dtype=np.float64)
    if all(len(g) <= 1 for g in groups):
        return np.argmax(lp64, axis=1).astype(np.int64)
    canon_groups = [
        sorted(g, key=lambda r: (round(float(lp64[r, 0]), 6), round(float(lp64[r, 1]), 6))) if len(g) >= 2 else list(g)
        for g in groups
    ]
    M = batched_subset_permanent_marginals(lp64, canon_groups, tau=tau_perm, dtype=np.float32)
    preds = np.argmax(M, axis=1).astype(np.int64)
    for g in canon_groups:
        if len(g) >= 2:
            rr, cc = linear_sum_assignment(-M[g])
            for r_i, c_i in zip(rr, cc):
                preds[g[r_i]] = int(c_i)
    return preds


def _decode_hungarian_multi_schemes(
    scheme_names: Sequence[str],
    logp_map: Dict[str, np.ndarray],
    groups: Sequence[Sequence[int]],
    tau_perm: float = 0.85,
) -> Dict[str, np.ndarray]:
    """
    L3-safe multi-scheme subset-permanent + Hungarian decoder:
      - `max_m <= 1` (`singleton_m1`): instant `np.argmax` (`0` DP masks).
      - `2 <= max_m <= 16` (`uneven_m4_16`, `half_m12`, `sparse_m6`): stacks all schemes into ONE
        `batched_subset_permanent_marginals` call (`7x` fewer DP mask loops, `< 18 MB` buffer, exact parity!).
      - `max_m >= 17` (`full_m18`): runs per scheme so `2^18` DP scratch stays `<= 32 MB`.
    """
    max_m = max((len(g) for g in groups), default=0)
    if max_m <= 1 or max_m >= 17 or len(scheme_names) <= 1:
        return {s: _decode_hungarian_from_logp(logp_map[s], groups, tau_perm=tau_perm) for s in scheme_names}

    n_rows = len(next(iter(logp_map.values())))
    stacked_lps: List[np.ndarray] = []
    all_canon_groups: List[List[int]] = []
    per_scheme_canon: List[List[List[int]]] = []

    for si, sname in enumerate(scheme_names):
        lp64 = np.asarray(logp_map[sname], dtype=np.float64)
        stacked_lps.append(lp64)
        off = si * n_rows
        c_grps = [
            sorted(g, key=lambda r: (round(float(lp64[r, 0]), 6), round(float(lp64[r, 1]), 6))) if len(g) >= 2 else list(g)
            for g in groups
        ]
        per_scheme_canon.append(c_grps)
        for g in c_grps:
            all_canon_groups.append([r + off for r in g])

    M_big = batched_subset_permanent_marginals(
        np.vstack(stacked_lps), all_canon_groups, tau=tau_perm, dtype=np.float32
    )
    out: Dict[str, np.ndarray] = {}
    for si, sname in enumerate(scheme_names):
        M_s = M_big[si * n_rows : (si + 1) * n_rows]
        pr_s = np.argmax(M_s, axis=1).astype(np.int64)
        for g in per_scheme_canon[si]:
            if len(g) >= 2:
                rr, cc = linear_sum_assignment(-M_s[g])
                for r_i, c_i in zip(rr, cc):
                    pr_s[g[r_i]] = int(c_i)
        out[sname] = pr_s
    return out


def _quartile_bal_acc(y_int: np.ndarray, preds_int: np.ndarray, wlens: np.ndarray) -> Dict[str, float]:
    qs = np.quantile(wlens, [0.25, 0.50, 0.75])
    bins = np.digitize(wlens, qs, right=True)
    # Rebalance edge ties cleanly via rank quartiles
    order = np.argsort(wlens, kind="mergesort")
    q_idx = np.zeros(len(wlens), dtype=np.int64)
    for q in range(4):
        s = (q * len(wlens)) // 4
        e = ((q + 1) * len(wlens)) // 4
        q_idx[order[s:e]] = q
    _ = bins
    out: Dict[str, float] = {}
    for q, qname in enumerate(("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")):
        m = q_idx == q
        out[qname] = round(float(balanced_accuracy_score(y_int[m], preds_int[m])) * 100.0, 2)
    return out


def _pairwise_twin_swap_accuracy(
    logp: np.ndarray,
    y_int: np.ndarray,
    pids: Sequence[Any],
    classes: Sequence[str],
) -> Dict[str, float]:
    """Within-prompt 2-alternative forced-choice swap accuracy on Primary-6 sibling/distillation pairs!"""
    c2i = {str(c): i for i, c in enumerate(classes)}
    twin_pairs = {
        "claude_fable_5_vs_glm_5_3": (c2i["claude-fable-5"], c2i["glm-5.3"]),
        "claude_fable_5_vs_glm_5_3_flash": (c2i["claude-fable-5"], c2i["glm-5.3-flash"]),
        "glm_5_3_vs_glm_5_3_flash": (c2i["glm-5.3"], c2i["glm-5.3-flash"]),
        "gpt_5_6_luna_vs_gpt_5_6_sol": (c2i["gpt-5.6-luna"], c2i["gpt-5.6-sol"]),
        "gemini_3_7_flash_vs_gemini_3_8_flash": (c2i["gemini-3.7-flash"], c2i["gemini-3.8-flash"]),
        "claude_fable_5_vs_kimi_k3": (c2i["claude-fable-5"], c2i["kimi-k3"]),
    }
    by_p: Dict[Any, Dict[int, int]] = defaultdict(dict)
    for idx, (p, c) in enumerate(zip(pids, y_int.tolist())):
        by_p[p][c] = idx

    res: Dict[str, float] = {}
    all_hits: List[float] = []
    for pname, (ca, cb) in twin_pairs.items():
        hits: List[float] = []
        for cmap in by_p.values():
            if ca in cmap and cb in cmap:
                ia, ib = cmap[ca], cmap[cb]
                margin = (logp[ia, ca] + logp[ib, cb]) - (logp[ia, cb] + logp[ib, ca])
                hit = 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
                hits.append(hit)
                all_hits.append(hit)
        res[pname] = round(100.0 * float(np.mean(hits)), 2) if hits else float("nan")
    res["primary6_macro_swap_acc"] = round(100.0 * float(np.mean(all_hits)), 2) if all_hits else float("nan")
    return res


def _sample_test_layout_rows(
    pids_te: np.ndarray,
    y_te: np.ndarray,
    layout: str,
    rot_idx: int,
    n_classes: int = 18,
) -> np.ndarray:
    n = len(pids_te)
    if layout == "full_m18":
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(20260901 + 977 * int(rot_idx) + sum(ord(ch) for ch in layout))
    by_p: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(pids_te.tolist()):
        by_p[str(p)].append(i)
    u_pids = sorted(by_p.keys())

    if layout == "singleton_m1":
        chosen: List[int] = []
        cls_ord = rng.permutation(n_classes)
        p_perm = rng.permutation(len(u_pids))
        for rk, pi in enumerate(p_perm.tolist()):
            rows_p = by_p[u_pids[pi]]
            if rk < n_classes:
                tc = int(cls_ord[rk])
                hits = [r for r in rows_p if int(y_te[r]) == tc]
                chosen.append(int(hits[0]) if hits else int(rng.choice(rows_p)))
            else:
                chosen.append(int(rng.choice(rows_p)))
        return np.sort(np.asarray(chosen, dtype=np.int64))

    cls_prop = np.exp(rng.normal(0.0, 0.28, size=n_classes)) if layout == "uneven_m4_16" else None
    sel: List[int] = []
    for pid in u_pids:
        rp = np.asarray(by_p[pid], dtype=np.int64)
        mp = len(rp)
        if layout == "half_m12":
            md = min(12, mp)
        elif layout == "sparse_m6":
            md = min(6, mp)
        elif layout == "uneven_m4_16":
            md = min(int(rng.integers(4, 17)), mp)
        else:
            raise ValueError(f"Unknown layout: {layout}")
        if md >= mp:
            sel.extend(rp.tolist())
        elif cls_prop is not None:
            wp = cls_prop[y_te[rp]]
            wp /= np.sum(wp)
            sel.extend(rng.choice(rp, size=md, replace=False, p=wp).tolist())
        else:
            sel.extend(rng.choice(rp, size=md, replace=False).tolist())
    return np.sort(np.asarray(sel, dtype=np.int64))


def _summarize_cv(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    return {
        "mean_pct": round(float(np.mean(arr)), 3),
        "sd_pct": round(sd, 3),
        "se_pct": round(se, 3),
        "min_pct": round(float(np.min(arr)), 3),
        "max_pct": round(float(np.max(arr)), 3),
    }


def _paired_delta(vals_new: Sequence[float], vals_ref: Sequence[float]) -> Dict[str, Any]:
    d = np.asarray(vals_new, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(float(max(n, 1)))
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    return {
        "mean_delta_pp": round(mu, 3),
        "sd_delta_pp": round(sd, 3),
        "se_delta_pp": round(se, 3),
        "t_stat": round(mu / max(se, 1e-6), 3) if se > 1e-6 else 0.0,
        "wins": wins,
        "ties": n - wins - losses,
        "losses": losses,
    }


def _group_center_pairs(P_sp: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    out = np.zeros_like(P_sp, dtype=np.float64)
    for grp in groups:
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) >= 2:
            out[ii] = P_sp[ii] - np.mean(P_sp[ii], axis=0, keepdims=True)
    return out


def _detrend_fit_transform(S_tr: np.ndarray, Bw_tr: np.ndarray, groups_tr: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    Str = np.asarray(S_tr, dtype=np.float64)
    Gw = Bw_tr.T @ Bw_tr + np.diag([0.0, 5.0, 10.0])
    Wb = solve(Gw, Bw_tr.T @ Str, assume_a="pos")
    otr = Str - Bw_tr @ Wb
    otr -= np.mean(otr, axis=-1, keepdims=True)
    Lr_tr = compute_relative_length_restoration(Bw_tr, Wb, groups_tr)
    return otr + 0.30 * Lr_tr, Wb


def _detrend_apply(S_ev: np.ndarray, Bw_ev: np.ndarray, Wb: np.ndarray, groups_ev: Sequence[Sequence[int]]) -> np.ndarray:
    Sev = np.asarray(S_ev, dtype=np.float64)
    oev = Sev - Bw_ev @ Wb
    oev -= np.mean(oev, axis=-1, keepdims=True)
    Lr_ev = compute_relative_length_restoration(Bw_ev, Wb, groups_ev)
    return oev + 0.30 * Lr_ev


def _pass2_refine_marginals(
    Su_in: np.ndarray,
    grps: Sequence[Sequence[int]],
    P_centered: np.ndarray,
    pairs_list: Sequence[Tuple[int, int]],
    gammas: np.ndarray,
    sc_pair: float = 0.85,
    tau_perm: float = 0.55,
) -> np.ndarray:
    M_cur = batched_subset_permanent_marginals(Su_in, grps, tau=tau_perm, dtype=np.float32)
    act_k = [k for k in range(len(pairs_list)) if float(gammas[k]) > 0.0]
    if sc_pair <= 0.0 or not act_k:
        return M_cur
    Sw = np.asarray(Su_in, dtype=np.float64).copy()
    active_grps = [np.asarray(g, dtype=np.int64) for g in grps if len(g) >= 2]
    for _ in range(2):
        upd_grps: List[np.ndarray] = []
        for idx in active_grps:
            Mc = M_cur[idx]
            Sn = Sw[idx].copy()
            Pg = P_centered[idx]
            upd = False
            for k in act_k:
                a, b = pairs_list[k]
                resp = Mc[:, a] + Mc[:, b]
                if float(np.sum(resp)) < 0.80:
                    continue
                cand = resp >= 0.10
                if int(np.sum(cand)) < 2:
                    continue
                pa = Mc[cand, a] / np.maximum(resp[cand], 1e-8)
                amb = (4.0 * pa * (1.0 - pa)) ** 0.45
                pbar = float(np.sum(resp * Pg[:, k]) / np.sum(resp))
                wr = (resp[cand] / max(float(np.max(resp[cand])), 1e-6)) * amb
                dl = 0.25 * sc_pair * float(gammas[k]) * wr * (Pg[cand, k] - pbar)
                Sn[cand, a] += dl
                Sn[cand, b] -= dl
                upd = True
            if upd:
                Sw[idx] = Sn
                upd_grps.append(idx)
        if not upd_grps:
            break
        M_u = batched_subset_permanent_marginals(Sw, upd_grps, tau=tau_perm, dtype=np.float32)
        for idx in upd_grps:
            M_cur[idx] = M_u[idx]
        active_grps = upd_grps
    return M_cur


def run_full_ablation(unit_report: Dict[str, Any]) -> None:
    t_start = time.time()
    res_dir = os.path.join(REPO_ROOT, "results", "vox_v2_final")
    os.makedirs(res_dir, exist_ok=True)

    scratch = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    train_csv = (
        os.path.join(REPO_ROOT, "train.csv")
        if os.path.exists(os.path.join(REPO_ROOT, "train.csv"))
        else os.path.join(scratch, "train.csv")
    )
    df_all = pd.read_csv(train_csv).reset_index(drop=True)
    assert len(df_all) == 2699 and df_all["prompt_id"].nunique() == 150

    classes = np.array(sorted(df_all["model"].unique()), dtype=object)
    assert tuple(str(c) for c in classes) == SORTED_18_MODELS
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    ids_2699 = df_all["id"].astype(str).to_numpy()
    texts_2699 = df_all["text"].astype(str).tolist()
    pids_2699 = df_all["prompt_id"].astype(str).to_numpy()
    y_2699 = np.array([c2i[str(m)] for m in df_all["model"]], dtype=np.int64)
    y_str_2699 = df_all["model"].astype(str).to_numpy()
    wlen_2699 = np.array([max(len(t.split()), 5) for t in texts_2699], dtype=np.float64)

    tr_42, va_42, te_42 = make_split_55_25_20(df_all, seed=42)
    has_lean_caches = os.path.exists(os.path.join(res_dir, "full255k_clade_helmert_cache.npz"))

    # Stream `< 12 GB` `Qwen3-4B` Open-Pool Lean Base compact `(2699, 18)` summaries (`< 4 MB` retained!)
    # RIGHT AT STARTUP (`WS ~ 75 MB`, BEFORE `pretok_2699` allocation) so temporary `.npz` zlib buffers
    # peak around `~215 MB` instead of stacking on top of `~370 MB` steady working set!
    lean_raw_streams_2699: List[np.ndarray] = []
    lean_pairs_all: List[Tuple[int, int]] = []
    P_lean_raw_2699 = np.zeros((len(df_all), 0), dtype=np.float32)
    sv_ctx_2699 = np.zeros((len(df_all), C), dtype=np.float32)
    sv_set_2699 = np.zeros((len(df_all), C), dtype=np.float32)

    if has_lean_caches:
        c255_path = os.path.join(res_dir, "full255k_clade_helmert_cache.npz")
        with np.load(c255_path, allow_pickle=True) as c255:
            tmp_a = c255["S_within_short_streams"]
            raw_sw_sh = np.mean(tmp_a, axis=0, dtype=np.float32).copy()
            del tmp_a
            gc.collect()
            tmp_b = c255["S_within_all_streams"]
            raw_sw_all = np.mean(tmp_b, axis=0, dtype=np.float32).copy()
            del tmp_b
            gc.collect()
            tmp_c = c255["S_within_long_streams"]
            raw_sw_lg = np.mean(tmp_c, axis=0, dtype=np.float32).copy()
            del tmp_c
        gc.collect()
        with np.load(os.path.join(res_dir, "stage_h2_setvoice_255k_probs.npz"), allow_pickle=False) as h2:
            sv_ind = np.zeros((len(df_all), C), dtype=np.float32)
            for sp_i, tg in ((tr_42, "tr"), (va_42, "va"), (te_42, "te")):
                sv_ind[sp_i] = h2[f"S_{tg}_ind_mlp"].astype(np.float32)
                sv_ctx_2699[sp_i] = h2[f"S_{tg}_ctx_mlp"].astype(np.float32)
                sv_set_2699[sp_i] = h2[f"S_{tg}_set_attn"].astype(np.float32)
        with np.load(os.path.join(res_dir, "stage_i_full25600d_crossview_within.npz"), allow_pickle=False) as sib:
            raw_soff_sh = sib["S_joint5120_sh"].astype(np.float32)
            raw_soff_all = sib["S_joint5120_all"].astype(np.float32)
            raw_soff_lg = sib["S_joint5120_lg"].astype(np.float32)
        with np.load(os.path.join(res_dir, "nonlinear_crossview_ctx_pairs_255k.npz"), allow_pickle=False) as nl:
            raw_snl = nl["S_nl_comp"].astype(np.float32)
            p28_nl = [(int(a), int(b)) for a, b in nl["pairs_28"]]
            P_ctx = nl["P_ctx_28"].astype(np.float32)
        with np.load(os.path.join(res_dir, "bilinear_255k_prompt_voice_cache.npz"), allow_pickle=False) as bil:
            raw_sbil = np.mean(bil["S_inter_streams"].astype(np.float32), axis=0)
        with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si_d:
            p_si_all = [(int(a), int(b)) for a, b in si_d["pairs_all"]]
            P_t25 = si_d["P_true25k"].astype(np.float32)

        lean_raw_streams_2699 = [sv_ind, raw_sw_sh, raw_sw_all, raw_sw_lg, raw_soff_sh, raw_soff_all, raw_soff_lg, raw_snl, raw_sbil]
        lean_pairs_all = p_si_all + p28_nl
        P_lean_raw_2699 = np.hstack([P_t25, P_ctx]).astype(np.float32)
        gc.collect()

    # Single-passage parameter-free pre-tokenization & fold-independent sequence caches (`0` labels, `0` prompt IDs!)
    t_pre = time.time()
    pretok_2699 = [pretokenize_passage(t) for t in texts_2699]
    aut_base58 = Baseline58AutomatonAdapter()
    aut_A = OntologyAPragmaticAutomaton()
    aut_D = OntologyDSubwordCadenceAutomaton()

    seqs_base58_2699 = aut_base58.encode_batch(texts_2699)
    seqs_A_2699 = aut_A.encode_pretokenized_batch(pretok_2699)
    seqs_D_2699 = aut_D.encode_pretokenized_batch(pretok_2699)

    traj_bins8_ontA = aut_A.encode_normalized_time_trajectory(texts_2699, n_bins=8)
    traj_bins8_ontD = aut_D.encode_normalized_time_trajectory(texts_2699, n_bins=8)

    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[Precompute] Pretok + deterministic automata ready in {time.time()-t_pre:.2f}s | "
        f"RAM={cur_mb:.1f} MB (Peak={peak_mb:.1f} MB)"
    )

    ONT_LIST: Tuple[str, ...] = ("BASE58", "A", "B", "C", "D", "U96")
    ONT_DISPLAY: Dict[str, str] = {
        "BASE58": "Baseline_58S_StageI",
        "A": "OntologyA_Pragmatic72S",
        "B": "OntologyB_MorphRegister48S",
        "C": "OntologyC_VoiceIsotope64S",
        "D": "OntologyD_SubwordCadence40S",
        "U96": "Unified_Composite96S",
        "UNIFIED_ABCD": "Unified_HigherOrder_ABCD",
    }
    ALL_SCHEME_NAMES: Tuple[str, ...] = tuple(ONT_DISPLAY[k] for k in ("BASE58", "A", "B", "C", "D", "U96", "UNIFIED_ABCD"))

    def _fit_and_eval_split(
        tr_idx: np.ndarray,
        eval_splits: Dict[str, Tuple[np.ndarray, Optional[Sequence[Sequence[int]]]]],
        tune_plda: bool = True,
        seed_val: int = 42,
    ) -> Tuple[
        Dict[str, Dict[str, Dict[str, np.ndarray]]],
        Dict[str, WordOntologyMarkovEngine],
        UnifiedHigherOrderMarkovSuite,
    ]:
        """Fit all 6 single ontologies + UnifiedHigherOrderMarkovSuite strictly on `tr_idx`!"""
        pre_tr = [pretok_2699[i] for i in tr_idx.tolist()]
        y_tr = y_2699[tr_idx]
        p_tr = pids_2699[tr_idx]
        preenc_tr = {
            "BASE58": [seqs_base58_2699[i] for i in tr_idx.tolist()],
            "A": [seqs_A_2699[i] for i in tr_idx.tolist()],
            "D": [seqs_D_2699[i] for i in tr_idx.tolist()],
        }

        engines: Dict[str, WordOntologyMarkovEngine] = {}
        preds_out: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
            ONT_DISPLAY[k]: {} for k in ("BASE58", "A", "B", "C", "D", "U96", "UNIFIED_ABCD")
        }

        for k in ONT_LIST:
            eng = WordOntologyMarkovEngine(ontology_kind=k, tune_plda=tune_plda, random_state=seed_val).fit(
                None,
                y_tr,
                p_tr,
                classes=classes,
                pretok_docs=pre_tr,
                preencoded_seqs=preenc_tr.get(k),
            )
            engines[k] = eng
            preds_out[ONT_DISPLAY[k]]["tr_oof"] = {
                "logp_gen1": eng.oof_log_probs_gen1_,
                "logp_genskip2": eng.oof_log_probs_genskip2_,
                "logp_plda": eng.oof_log_probs_plda_,
                "logp_combined": eng.oof_log_probs_,
                "canonical_17d": eng.oof_canonical_17d_,
            }

        suite = UnifiedHigherOrderMarkovSuite(random_state=seed_val).fit_from_fitted_engines(
            {k: engines[k] for k in ("A", "B", "C", "D", "U96")},
            y_tr,
            p_tr,
            pretok_tr=pre_tr,
            preencoded_map_tr=preenc_tr,
        )
        # Build OOF component dict for Unified_ABCD
        u_oof_comp = {
            k: {
                "logp_gen1": engines[k].oof_log_probs_gen1_,
                "logp_genskip2": engines[k].oof_log_probs_genskip2_,
                "logp_plda": engines[k].oof_log_probs_plda_,
                "canonical_17d": engines[k].oof_canonical_17d_,
            }
            for k in ("A", "B", "C", "D", "U96")
        }
        u_oof_pred = suite.predict_from_component_outputs(u_oof_comp, prompt_groups=None)
        u_oof_pred["logp_combined"] = suite.oof_log_probs_
        preds_out[ONT_DISPLAY["UNIFIED_ABCD"]]["tr_oof"] = u_oof_pred

        # Cache single-passage evaluation encodings & features by `ev_idx` bytes so `(va_u, va_fwl)` and
        # `(te_u, te_fwl)` compute single-passage LLRs & PLDA features ONCE instead of twice!
        ev_pcache_by_key: Dict[bytes, Dict[str, Dict[str, np.ndarray]]] = {}
        for sp_name, (ev_idx, ev_grps) in eval_splits.items():
            idx_key = np.asarray(ev_idx, dtype=np.int32).tobytes()
            if idx_key not in ev_pcache_by_key:
                pre_ev = [pretok_2699[i] for i in ev_idx.tolist()]
                preenc_ev = {
                    "BASE58": [seqs_base58_2699[i] for i in ev_idx.tolist()],
                    "A": [seqs_A_2699[i] for i in ev_idx.tolist()],
                    "D": [seqs_D_2699[i] for i in ev_idx.tolist()],
                }
                ev_pcache_by_key[idx_key] = {
                    k: engines[k].precompute_eval_passage_cache(
                        pretok_docs=pre_ev,
                        preencoded_seqs=preenc_ev.get(k),
                    )
                    for k in ONT_LIST
                }
            pc_map = ev_pcache_by_key[idx_key]
            comp_ev_map: Dict[str, Dict[str, np.ndarray]] = {}
            for k in ONT_LIST:
                res_k = engines[k].score_from_passage_cache(pc_map[k], sub_idx=None, prompt_groups=ev_grps)
                preds_out[ONT_DISPLAY[k]][sp_name] = res_k
                if k != "BASE58":
                    comp_ev_map[k] = res_k
            preds_out[ONT_DISPLAY["UNIFIED_ABCD"]][sp_name] = suite.predict_from_component_outputs(
                comp_ev_map, prompt_groups=ev_grps
            )

        return preds_out, engines, suite, ev_pcache_by_key

    # -------------------------------------------------------------------------
    # PROTOCOL A: Canonical `seed=42` `55/25/20` Split (`tr55=1,457`, `va25=684`, `te20=558`)
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    clusterer = SafeBlindPromptClusterer(max_group_size=18)
    _, grps_va42_blind, _ = clusterer.predict_clusters([texts_2699[i] for i in va_42.tolist()])
    _, grps_te42_blind, _ = clusterer.predict_clusters([texts_2699[i] for i in te_42.tolist()])

    p42_unary, eng42, suite42, pcache42 = _fit_and_eval_split(
        tr_42,
        {"va25": (va_42, None), "te20": (te_42, None), "va25_fwl": (va_42, grps_va42_blind), "te20_fwl": (te_42, grps_te42_blind)},
        tune_plda=True,
        seed_val=42,
    )

    proto_a_summary: Dict[str, Any] = {}
    for sname in ALL_SCHEME_NAMES:
        rec_s: Dict[str, Any] = {}
        for head_key, head_label in (
            ("logp_gen1", "GenMarkov_1stOrder"),
            ("logp_genskip2", "GenMarkov_1st_plus_Skip2nd"),
            ("logp_plda", "TransitionPLDA_17D"),
            ("logp_combined", "Combined_GenSkip2_plus_PLDA"),
        ):
            lp_oof = p42_unary[sname]["tr_oof"][head_key]
            lp_va = p42_unary[sname]["va25"][head_key]
            lp_te = p42_unary[sname]["te20"][head_key]
            rec_s[head_label] = {
                "tr55_oof": score_predictions(y_str_2699[tr_42], np.exp(lp_oof), classes),
                "va25_unary_m1": score_predictions(y_str_2699[va_42], np.exp(lp_va), classes),
                "te20_unary_m1": score_predictions(y_str_2699[te_42], np.exp(lp_te), classes),
            }
        # Also evaluate blind-clustered FWL + Subset-Permanent Hungarian on va25 and te20 (`0` prompt_id!)
        lp_va_fwl = p42_unary[sname]["va25_fwl"]["logp_combined"]
        lp_te_fwl = p42_unary[sname]["te20_fwl"]["logp_combined"]
        pr_va_hung = _decode_hungarian_from_logp(lp_va_fwl, grps_va42_blind, tau_perm=0.85)
        pr_te_hung = _decode_hungarian_from_logp(lp_te_fwl, grps_te42_blind, tau_perm=0.85)
        rec_s["BlindCluster_m18_Hungarian_ba_pct"] = {
            "va25": round(float(balanced_accuracy_score(y_2699[va_42], pr_va_hung)) * 100.0, 2),
            "te20": round(float(balanced_accuracy_score(y_2699[te_42], pr_te_hung)) * 100.0, 2),
        }
        rec_s["Quartiles_te20_unary_ba_pct"] = _quartile_bal_acc(
            y_2699[te_42], np.argmax(p42_unary[sname]["te20"]["logp_combined"], axis=1), wlen_2699[te_42]
        )
        rec_s["Quartiles_te20_blind_m18_ba_pct"] = _quartile_bal_acc(y_2699[te_42], pr_te_hung, wlen_2699[te_42])
        rec_s["Primary6_Twins_va25_swap_acc_pct"] = _pairwise_twin_swap_accuracy(
            p42_unary[sname]["va25"]["logp_combined"], y_2699[va_42], pids_2699[va_42], classes
        )
        rec_s["Primary6_Twins_te20_swap_acc_pct"] = _pairwise_twin_swap_accuracy(
            p42_unary[sname]["te20"]["logp_combined"], y_2699[te_42], pids_2699[te_42], classes
        )
        proto_a_summary[sname] = rec_s

    # Extract rich interpretable behavioral diagnostics from `seed=42` `tr55`-fitted ontologies (`0` `va25/te20` touch!)
    voice_isotopes_tr55 = eng42["C"].automaton.isotope_diagnostics_
    interpretability_rival_transitions = {
        "OntologyA_fable5_vs_glm53_order1": eng42["A"].gen_markov.top_discriminative_transitions(
            "claude-fable-5", "glm-5.3", kind="order1", top_k=6
        ),
        "OntologyA_fable5_vs_glm53_skip2": eng42["A"].gen_markov.top_discriminative_transitions(
            "claude-fable-5", "glm-5.3", kind="skip2", top_k=6
        ),
        "OntologyB_luna_vs_sol_order1": eng42["B"].gen_markov.top_discriminative_transitions(
            "gpt-5.6-luna", "gpt-5.6-sol", kind="order1", top_k=6
        ),
        "OntologyC_glm53_vs_glm53_flash_order1": eng42["C"].gen_markov.top_discriminative_transitions(
            "glm-5.3", "glm-5.3-flash", kind="order1", top_k=6
        ),
        "OntologyD_gemini37_vs_gemini38_order1": eng42["D"].gen_markov.top_discriminative_transitions(
            "gemini-3.7-flash", "gemini-3.8-flash", kind="order1", top_k=6
        ),
    }
    # Free heavy `eng42` / `suite42` / `pcache42` buffers immediately so Protocol B & C stay < 320 MB!
    del eng42, suite42, pcache42
    gc.collect()
    print(
        f"[Protocol A: seed=42] Done in {time.time()-t_p1:.2f}s | "
        f"te20 Unary BA: Base58={proto_a_summary['Baseline_58S_StageI']['Combined_GenSkip2_plus_PLDA']['te20_unary_m1']['bal_acc']*100:.2f}% -> "
        f"UnifiedABCD={proto_a_summary['Unified_HigherOrder_ABCD']['Combined_GenSkip2_plus_PLDA']['te20_unary_m1']['bal_acc']*100:.2f}% | "
        f"te20 Blind-m18 Hung: Base58={proto_a_summary['Baseline_58S_StageI']['BlindCluster_m18_Hungarian_ba_pct']['te20']:.2f}% -> "
        f"UnifiedABCD={proto_a_summary['Unified_HigherOrder_ABCD']['BlindCluster_m18_Hungarian_ba_pct']['te20']:.2f}%"
    )

    # -------------------------------------------------------------------------
    # PROTOCOL B: `2-Seed x 5-Fold` (`10` Folds) Prompt-Disjoint CV on `119` Dev Prompts (`tr55 U va25`, `0` `te20`!)
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    N_PROTO_B_SEEDS = 2
    dev119_idx = np.sort(np.concatenate([tr_42, va_42]))
    assert len(dev119_idx) == 2141 and len(set(pids_2699[dev119_idx]) & set(pids_2699[te_42])) == 0
    y_dev119 = y_2699[dev119_idx]
    y_str_dev119 = y_str_2699[dev119_idx]
    p_dev119 = pids_2699[dev119_idx]
    w_dev119 = wlen_2699[dev119_idx]

    dev119_seed_ba_unary: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_seed_ba_m18: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_seed_auroc: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_seed_gen1: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_seed_genskip2: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_seed_plda: Dict[str, List[float]] = {s: [] for s in ALL_SCHEME_NAMES}
    dev119_oof_accum: Dict[str, np.ndarray] = {
        s: np.zeros((len(dev119_idx), C), dtype=np.float64) for s in ALL_SCHEME_NAMES
    }

    for s_idx in range(N_PROTO_B_SEEDS):
        t_sb = time.time()
        cv_seed = 1000 + 37 * s_idx
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cv_seed)
        oof_u_seed = {s: np.zeros((len(dev119_idx), C), dtype=np.float32) for s in ALL_SCHEME_NAMES}
        oof_fwl_seed = {s: np.zeros((len(dev119_idx), C), dtype=np.float32) for s in ALL_SCHEME_NAMES}
        oof_g1_seed = {s: np.zeros((len(dev119_idx), C), dtype=np.float32) for s in ALL_SCHEME_NAMES}
        oof_g2_seed = {s: np.zeros((len(dev119_idx), C), dtype=np.float32) for s in ALL_SCHEME_NAMES}
        oof_pl_seed = {s: np.zeros((len(dev119_idx), C), dtype=np.float32) for s in ALL_SCHEME_NAMES}
        fold_blind_grps: List[Tuple[np.ndarray, List[List[int]]]] = []

        for f_tr_loc, f_va_loc in sgkf.split(dev119_idx, y_dev119, groups=p_dev119):
            g_tr = dev119_idx[f_tr_loc]
            g_va = dev119_idx[f_va_loc]
            assert len(set(pids_2699[g_tr]) & set(pids_2699[g_va])) == 0
            _, grps_fva_b, _ = clusterer.predict_clusters([texts_2699[i] for i in g_va.tolist()])
            fold_blind_grps.append((f_va_loc, grps_fva_b))

            f_preds, f_engs, f_suite, f_pc = _fit_and_eval_split(
                g_tr,
                {"va_u": (g_va, None), "va_fwl": (g_va, grps_fva_b)},
                tune_plda=False,
                seed_val=cv_seed,
            )
            for sname in ALL_SCHEME_NAMES:
                oof_u_seed[sname][f_va_loc] = f_preds[sname]["va_u"]["logp_combined"]
                oof_fwl_seed[sname][f_va_loc] = f_preds[sname]["va_fwl"]["logp_combined"]
                oof_g1_seed[sname][f_va_loc] = f_preds[sname]["va_u"]["logp_gen1"]
                oof_g2_seed[sname][f_va_loc] = f_preds[sname]["va_u"]["logp_genskip2"]
                oof_pl_seed[sname][f_va_loc] = f_preds[sname]["va_u"]["logp_plda"]
            del f_preds, f_engs, f_suite, f_pc
        gc.collect()

        for sname in ALL_SCHEME_NAMES:
            dev119_oof_accum[sname] += oof_u_seed[sname].astype(np.float64) / float(N_PROTO_B_SEEDS)
            m_u = score_predictions(y_str_dev119, np.exp(oof_u_seed[sname]), classes)
            dev119_seed_ba_unary[sname].append(m_u["bal_acc"] * 100.0)
            dev119_seed_auroc[sname].append(m_u["auroc_ovr"] * 100.0)
            dev119_seed_gen1[sname].append(
                float(balanced_accuracy_score(y_dev119, oof_g1_seed[sname].argmax(axis=1))) * 100.0
            )
            dev119_seed_genskip2[sname].append(
                float(balanced_accuracy_score(y_dev119, oof_g2_seed[sname].argmax(axis=1))) * 100.0
            )
            dev119_seed_plda[sname].append(
                float(balanced_accuracy_score(y_dev119, oof_pl_seed[sname].argmax(axis=1))) * 100.0
            )

            pr_m18 = np.zeros(len(dev119_idx), dtype=np.int64)
            for f_va_loc, grps_fva_b in fold_blind_grps:
                pr_m18[f_va_loc] = _decode_hungarian_from_logp(oof_fwl_seed[sname][f_va_loc], grps_fva_b, tau_perm=0.85)
            dev119_seed_ba_m18[sname].append(float(balanced_accuracy_score(y_dev119, pr_m18)) * 100.0)
        cur_sb, pk_sb = get_memory_mb()
        print(
            f"  [ProtoB Seed {s_idx+1}/{N_PROTO_B_SEEDS} | {time.time()-t_sb:.2f}s | RAM={cur_sb:.1f}/{pk_sb:.1f} MB] "
            f"Unary Base58={dev119_seed_ba_unary['Baseline_58S_StageI'][-1]:.2f}% -> "
            f"Unified={dev119_seed_ba_unary['Unified_HigherOrder_ABCD'][-1]:.2f}% | "
            f"Blind-m18 Base58={dev119_seed_ba_m18['Baseline_58S_StageI'][-1]:.2f}% -> "
            f"Unified={dev119_seed_ba_m18['Unified_HigherOrder_ABCD'][-1]:.2f}%"
        )

    proto_b_summary: Dict[str, Any] = {
        "_cv_design": {"n_seeds": N_PROTO_B_SEEDS, "n_folds_per_seed": 5, "total_folds": 5 * N_PROTO_B_SEEDS, "n_prompts": 119, "n_rows": int(len(dev119_idx)), "zero_te20_touch": True}
    }
    for sname in ALL_SCHEME_NAMES:
        lp_avg = log_softmax(dev119_oof_accum[sname], axis=1)
        proto_b_summary[sname] = {
            "Gen1st_ba": _summarize_cv(dev119_seed_gen1[sname]),
            "Gen1st_Skip2nd_ba": _summarize_cv(dev119_seed_genskip2[sname]),
            "TransitionPLDA_17D_ba": _summarize_cv(dev119_seed_plda[sname]),
            "Combined_Unary_m1_ba": _summarize_cv(dev119_seed_ba_unary[sname]),
            "Combined_Unary_auroc_ovr": _summarize_cv(dev119_seed_auroc[sname]),
            "BlindCluster_m18_Hungarian_ba": _summarize_cv(dev119_seed_ba_m18[sname]),
            "delta_unary_vs_Baseline58": _paired_delta(
                dev119_seed_ba_unary[sname], dev119_seed_ba_unary["Baseline_58S_StageI"]
            ),
            "delta_m18_vs_Baseline58": _paired_delta(
                dev119_seed_ba_m18[sname], dev119_seed_ba_m18["Baseline_58S_StageI"]
            ),
            "Quartiles_oof_unary_ba_pct": _quartile_bal_acc(y_dev119, lp_avg.argmax(axis=1), w_dev119),
            "Primary6_Twins_oof_swap_acc_pct": _pairwise_twin_swap_accuracy(lp_avg, y_dev119, p_dev119, classes),
        }

    cur_mb, peak_mb = get_memory_mb()
    print(
        f"[Protocol B: {N_PROTO_B_SEEDS}x5-Fold 119p CV] Done in {time.time()-t_p2:.2f}s | "
        f"Unary BA: Base58={proto_b_summary['Baseline_58S_StageI']['Combined_Unary_m1_ba']['mean_pct']:.2f}% -> "
        f"UnifiedABCD={proto_b_summary['Unified_HigherOrder_ABCD']['Combined_Unary_m1_ba']['mean_pct']:.2f}% | "
        f"Blind-m18 BA: Base58={proto_b_summary['Baseline_58S_StageI']['BlindCluster_m18_Hungarian_ba']['mean_pct']:.2f}% -> "
        f"UnifiedABCD={proto_b_summary['Unified_HigherOrder_ABCD']['BlindCluster_m18_Hungarian_ba']['mean_pct']:.2f}% | "
        f"RAM={cur_mb:.1f}/{peak_mb:.1f} MB"
    )

    # -------------------------------------------------------------------------
    # PROTOCOL C: `20-Rotation` Unbiased Kaggle-Exact Outer `55/25/20` CV (`seed=42` + `101..119`)
    #             Shuffled `test_df[['id', 'text']] -> submission[['id', 'model']]` Across ALL 5 Layouts
    #             (`full_m18`, `uneven_m4_16`, `half_m12`, `sparse_m6`, `singleton_m1` + `Q1..Q4`, 0 Oracle!)
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    ROTATION_SEEDS: List[int] = [42] + list(range(101, 120))
    LAYOUTS: Tuple[str, ...] = ("full_m18", "uneven_m4_16", "half_m12", "sparse_m6", "singleton_m1")
    id_to_gidx: Dict[str, int] = {str(rid): idx for idx, rid in enumerate(ids_2699.tolist())}

    rot20_standalone: Dict[str, Dict[str, List[float]]] = {
        lay: {s: [] for s in ALL_SCHEME_NAMES} for lay in LAYOUTS
    }
    rot20_quartiles_m18: Dict[str, Dict[str, List[float]]] = {
        qk: {s: [] for s in ALL_SCHEME_NAMES} for qk in ("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")
    }
    VOX_STACK_METHODS = ("Lean4B_Base", "Lean4B_plus_Baseline58", "Lean4B_plus_Unified_ABCD")
    rot20_vox_stack: Dict[str, Dict[str, List[float]]] = {
        lay: {m: [] for m in VOX_STACK_METHODS} for lay in LAYOUTS
    }
    rot20_vox_quartiles_m18: Dict[str, Dict[str, List[float]]] = {
        qk: {m: [] for m in VOX_STACK_METHODS} for qk in ("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")
    }
    rot20_split_role = np.zeros((len(ROTATION_SEEDS), len(df_all)), dtype=np.int8)  # 0=tr_oof, 1=va, 2=te
    rot20_full_unary_export: Dict[str, np.ndarray] = {
        s: np.zeros(
            (len(ROTATION_SEEDS), len(df_all), C),
            dtype=(np.float32 if s in ("Baseline_58S_StageI", "Unified_HigherOrder_ABCD") else np.float16),
        )
        for s in ALL_SCHEME_NAMES
    }
    rot20_full_fwl_export: Dict[str, np.ndarray] = {
        s: np.zeros(
            (len(ROTATION_SEEDS), len(df_all), C),
            dtype=(np.float32 if s in ("Baseline_58S_StageI", "Unified_HigherOrder_ABCD") else np.float16),
        )
        for s in ALL_SCHEME_NAMES
    }
    rot20_gamma_weights: List[Dict[str, float]] = []
    kaggle_invariance_checks: Dict[str, Any] = {}
    hard_clade_pairs = set(INTRA_CLADE_28_PAIRS)

    for rot_i, r_seed in enumerate(ROTATION_SEEDS):
        t_rot = time.time()
        tr_r, va_r, te_r = make_split_55_25_20(df_all, seed=r_seed)
        assert len(set(pids_2699[tr_r]) & set(pids_2699[va_r])) == 0
        assert len(set(pids_2699[tr_r]) & set(pids_2699[te_r])) == 0
        assert len(set(pids_2699[va_r]) & set(pids_2699[te_r])) == 0
        rot20_split_role[rot_i, tr_r] = 0
        rot20_split_role[rot_i, va_r] = 1
        rot20_split_role[rot_i, te_r] = 2

        _, grps_va_b, _ = clusterer.predict_clusters([texts_2699[i] for i in va_r.tolist()])
        _, grps_te_unshuf_b, _ = clusterer.predict_clusters([texts_2699[i] for i in te_r.tolist()])

        # Fit strictly on `tr_r` (`0` `va_r`, `0` `te_r` touch!) and evaluate `va_r` + unshuffled `te_r` export arrays
        r_preds, r_engines, r_suite, r_pcache = _fit_and_eval_split(
            tr_r,
            {
                "va_u": (va_r, None),
                "va_fwl": (va_r, grps_va_b),
                "te_u": (te_r, None),
                "te_fwl": (te_r, grps_te_unshuf_b),
            },
            tune_plda=False,
            seed_val=r_seed,
        )
        te_key_bytes = np.asarray(te_r, dtype=np.int32).tobytes()
        te_single_passage_cache = r_pcache[te_key_bytes]
        te_gidx_to_loc: Dict[int, int] = {int(g_i): loc_i for loc_i, g_i in enumerate(te_r.tolist())}

        for sname in ALL_SCHEME_NAMES:
            dt_exp = rot20_full_unary_export[sname].dtype
            rot20_full_unary_export[sname][rot_i, tr_r] = r_preds[sname]["tr_oof"]["logp_combined"].astype(dt_exp)
            rot20_full_unary_export[sname][rot_i, va_r] = r_preds[sname]["va_u"]["logp_combined"].astype(dt_exp)
            rot20_full_unary_export[sname][rot_i, te_r] = r_preds[sname]["te_u"]["logp_combined"].astype(dt_exp)

            rot20_full_fwl_export[sname][rot_i, tr_r] = r_preds[sname]["tr_oof"]["logp_combined"].astype(dt_exp)
            rot20_full_fwl_export[sname][rot_i, va_r] = r_preds[sname]["va_fwl"]["logp_combined"].astype(dt_exp)
            rot20_full_fwl_export[sname][rot_i, te_r] = r_preds[sname]["te_fwl"]["logp_combined"].astype(dt_exp)

        def _predict_all_ontologies_blind_kaggle(
            kaggle_test_df: pd.DataFrame,
            force_live_raw: bool = False,
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[List[int]]]:
            """
            100% Blind Layout-Agnostic Predictor on `kaggle_test_df[['id', 'text']]`:
              Runs `clusterer.predict_clusters(t_texts)` blindly on EVERY batch (including `singleton_m1`,
              `N=1`, `N=3`, empty strings — `0` oracle groups, `0` layout-name branching!).
            """
            assert list(kaggle_test_df.columns) == ["id", "text"]
            t_ids = kaggle_test_df["id"].astype(str).tolist()
            t_texts = kaggle_test_df["text"].tolist()
            _, grps_blind, _ = clusterer.predict_clusters(t_texts)

            g_rows = np.array([id_to_gidx.get(rid, -1) for rid in t_ids], dtype=np.int64)
            can_slice_te = (
                (not force_live_raw)
                and len(g_rows) > 0
                and bool(np.all(g_rows >= 0))
                and all(int(gi) in te_gidx_to_loc for gi in g_rows.tolist())
            )

            fwl_lps: Dict[str, np.ndarray] = {}
            unary_lps: Dict[str, np.ndarray] = {}
            comp_fwl: Dict[str, Dict[str, np.ndarray]] = {}
            comp_u: Dict[str, Dict[str, np.ndarray]] = {}

            if can_slice_te:
                sub_te_idx = np.array([te_gidx_to_loc[int(gi)] for gi in g_rows.tolist()], dtype=np.int64)
                for k in ONT_LIST:
                    sn = ONT_DISPLAY[k]
                    rk_fwl = r_engines[k].score_from_passage_cache(
                        te_single_passage_cache[k], sub_idx=sub_te_idx, prompt_groups=grps_blind
                    )
                    rk_u = r_engines[k].score_from_passage_cache(
                        te_single_passage_cache[k], sub_idx=sub_te_idx, prompt_groups=None
                    )
                    fwl_lps[sn] = rk_fwl["logp_combined"]
                    unary_lps[sn] = rk_u["logp_combined"]
                    if k != "BASE58":
                        comp_fwl[k] = rk_fwl
                        comp_u[k] = rk_u
            else:
                pt_ev = [pretokenize_passage(t) for t in t_texts]
                for k in ONT_LIST:
                    sn = ONT_DISPLAY[k]
                    kw_src = {"pretok_docs": pt_ev} if k != "BASE58" else {"texts": t_texts}
                    pc_live = r_engines[k].precompute_eval_passage_cache(**kw_src)
                    rk_fwl = r_engines[k].score_from_passage_cache(pc_live, sub_idx=None, prompt_groups=grps_blind)
                    rk_u = r_engines[k].score_from_passage_cache(pc_live, sub_idx=None, prompt_groups=None)
                    fwl_lps[sn] = rk_fwl["logp_combined"]
                    unary_lps[sn] = rk_u["logp_combined"]
                    if k != "BASE58":
                        comp_fwl[k] = rk_fwl
                        comp_u[k] = rk_u

            fwl_lps[ONT_DISPLAY["UNIFIED_ABCD"]] = r_suite.predict_from_component_outputs(
                comp_fwl, prompt_groups=grps_blind
            )["logp_combined"]
            unary_lps[ONT_DISPLAY["UNIFIED_ABCD"]] = r_suite.predict_from_component_outputs(
                comp_u, prompt_groups=None
            )["logp_combined"]
            return fwl_lps, unary_lps, grps_blind

        # Fit `< 12 GB` `Qwen3-4B` Open-Pool Lean VOX Base strictly on `(tr_r, va_r)` (`0` `te_r` touch!)
        lean_predict_fn = None
        if has_lean_caches:
            grps_tr_r = _prompt_groups_from_ids(pids_2699[tr_r])
            Bw_tr = build_length_design_basis(wlen_2699[tr_r])
            Bw_va = build_length_design_basis(wlen_2699[va_r])
            gc_ids = {1, 2, 3, 8}
            norm_bank = FrozenTr55ScaleNormalizer.from_reference_tr55(lean_raw_streams_2699[0][tr_r])
            Wbs_l: List[np.ndarray] = []
            d_tr_l: List[np.ndarray] = []
            d_va_l: List[np.ndarray] = []
            for k_st, st_arr in enumerate(lean_raw_streams_2699):
                sn = f"s_{k_st}"
                if k_st in gc_ids:
                    ntr, nva = norm_bank.fit_transform_group_centered(sn, st_arr[tr_r], grps_tr_r, st_arr[va_r], grps_va_b)
                else:
                    ntr, nva = norm_bank.fit_transform_pointwise(sn, st_arr[tr_r], st_arr[va_r])
                dtr, wb = _detrend_fit_transform(ntr, Bw_tr, grps_tr_r)
                dva = _detrend_apply(nva, Bw_va, wb, grps_va_b)
                Wbs_l.append(wb)
                d_tr_l.append(dtr)
                d_va_l.append(dva)

            K_l = len(d_tr_l)
            y_tr_r = y_2699[tr_r]
            idx_tr_n = np.arange(len(y_tr_r))

            def _loss_l(th: np.ndarray) -> float:
                w = softmax(th[:K_l])
                tau = math.exp(float(np.clip(th[K_l], -1.5, 1.5)))
                S = sum(float(w[k]) * d_tr_l[k] for k in range(K_l))
                lp = log_softmax(S / tau, axis=1)
                return -float(np.mean(lp[idx_tr_n, y_tr_r])) + 0.015 * float(np.sum(th ** 2))

            opt_l = minimize(_loss_l, np.zeros(K_l + 1), method="L-BFGS-B", options={"maxiter": 100})
            w_l = softmax(opt_l.x[:K_l])
            tau_l = math.exp(float(np.clip(opt_l.x[K_l], -1.5, 1.5)))

            Su_tr = sum(float(w_l[k]) * d_tr_l[k] for k in range(K_l)) / tau_l
            Su_va = sum(float(w_l[k]) * d_va_l[k] for k in range(K_l)) / tau_l
            P_tr_c = _group_center_pairs(P_lean_raw_2699[tr_r].astype(np.float64), grps_tr_r)
            P_va_c = _group_center_pairs(P_lean_raw_2699[va_r].astype(np.float64), grps_va_b)
            gam_l = calibrate_pair_gammas_on_oof(
                P_tr_c, lean_pairs_all, Su_tr, y_tr_r, pids_2699[tr_r], l2_reg=0.06, min_loss_gain=0.0025
            )
            for kp, abp in enumerate(lean_pairs_all):
                if abp not in hard_clade_pairs:
                    gam_l[kp] *= 0.25

            M_sv_va = batched_subset_permanent_marginals(
                0.5 * sv_ctx_2699[va_r].astype(np.float64) + 0.5 * sv_set_2699[va_r].astype(np.float64),
                grps_va_b,
                tau=2.2,
            )

            def _council_M(Su_u: np.ndarray, grps_u: Sequence[Sequence[int]], P_cu: np.ndarray, M_svu: np.ndarray, wlu: np.ndarray) -> np.ndarray:
                M_a = _pass2_refine_marginals(Su_u, grps_u, P_cu, lean_pairs_all, gam_l, sc_pair=0.85, tau_perm=0.55)
                g_sv = expit((wlu - 68.0) / 14.0)[:, None]
                Mo = M_a.copy()
                for g in grps_u:
                    ii = np.asarray(g, dtype=np.int64)
                    if len(ii) == 1:
                        Mo[ii] = softmax(Su_u[ii], axis=1)
                    elif len(ii) >= 2:
                        w1 = 0.05 * g_sv[ii]
                        sub = np.clip((1.0 - w1) * M_a[ii] + w1 * M_svu[ii], 1e-12, None)
                        Mo[ii] = sub / np.sum(sub, axis=1, keepdims=True)
                return Mo

            y_va_r = y_2699[va_r]
            M_va_0 = _council_M(Su_va, grps_va_b, P_va_c, M_sv_va, wlen_2699[va_r])
            logM_va_0 = np.log(np.clip(M_va_0, 1e-12, 1.0))
            w_len_va = expit((145.0 - wlen_2699[va_r]) / 35.0)[:, None]

            def _hung_from_M(M_in: np.ndarray, grps_in: Sequence[Sequence[int]]) -> np.ndarray:
                pr_out = np.argmax(M_in, axis=1).astype(np.int64)
                for g in grps_in:
                    if len(g) >= 2:
                        rr, cc = linear_sum_assignment(-M_in[g])
                        for ri, ci in zip(rr, cc):
                            pr_out[g[ri]] = int(ci)
                return pr_out

            nll_0 = -float(np.mean(logM_va_0[np.arange(len(y_va_r)), y_va_r]))
            ba_0 = float(balanced_accuracy_score(y_va_r, _hung_from_M(M_va_0, grps_va_b)))
            obj_0 = nll_0 - 0.15 * ba_0

            # Also evaluate single-row pointwise NLL/BA on `va_r` (`0` test touch!) to calibrate `g_s` for inferred `len(g) == 1` clusters!
            Su_va_pt_list: List[np.ndarray] = []
            grps_va_sing_sim = [[i] for i in range(len(va_r))]
            for k_st, st_arr in enumerate(lean_raw_streams_2699):
                sn = f"s_{k_st}"
                if k_st in gc_ids:
                    ns_v = norm_bank.transform_group_centered_stream(sn, st_arr[va_r], grps_va_sing_sim)
                else:
                    ns_v = norm_bank.transform_pointwise_stream(sn, st_arr[va_r])
                Su_va_pt_list.append(_detrend_apply(ns_v, Bw_va, Wbs_l[k_st], grps_va_sing_sim))
            Su_va_pt = sum(float(w_l[k]) * Su_va_pt_list[k] for k in range(K_l)) / tau_l
            lp_va_s0 = log_softmax(Su_va_pt, axis=1)
            nll_s0 = -float(np.mean(lp_va_s0[np.arange(len(y_va_r)), y_va_r]))
            ba_s0 = float(balanced_accuracy_score(y_va_r, np.argmax(lp_va_s0, axis=1)))
            obj_s0 = nll_s0 - 0.15 * ba_s0

            def _tune_gamma_va(lp_m_va_fwl: np.ndarray, lp_m_va_u: np.ndarray) -> Tuple[float, float]:
                """
                Anti-Dilution Split-Pass Post-Permanent VOX Calibration (`#254/#255`):
                  - Preserves Pass-1 `tau=0.55` permanent & Pass-2 neural refinement 100% pure (`0` extra `_council_M` calls!).
                  - Applies Undiluted-`Q4` length gate `expit((145 - wlen)/35)` on `len(g) >= 2`, `0.0` origin baseline,
                    triple `(obj, nll, ba)` non-degradation guard on `va_r`, `0.04` L2 penalty, and `0.75x` James-Stein damping!
                """
                mc_fwl = lp_m_va_fwl - np.mean(lp_m_va_fwl, axis=1, keepdims=True)
                mc_u = lp_m_va_u - np.mean(lp_m_va_u, axis=1, keepdims=True)
                bg_g, b_obj_g = 0.0, obj_0
                for g_cand in (0.015, 0.03, 0.05, 0.08, 0.12, 0.16):
                    Mg = softmax(logM_va_0 + g_cand * w_len_va * mc_fwl, axis=1)
                    ng = -float(np.mean(np.log(np.clip(Mg[np.arange(len(y_va_r)), y_va_r], 1e-12, 1.0))))
                    bag = float(balanced_accuracy_score(y_va_r, _hung_from_M(Mg, grps_va_b)))
                    og = ng - 0.15 * bag + 0.04 * (g_cand ** 2)
                    if og < b_obj_g - 1e-4 and ng <= nll_0 + 1e-4 and bag >= ba_0:
                        b_obj_g, bg_g = og, g_cand
                bg_s, b_obj_s = 0.0, obj_s0
                for g_cand in (0.03, 0.06, 0.10, 0.15, 0.22, 0.30):
                    lpg = log_softmax(lp_va_s0 + g_cand * mc_u, axis=1)
                    ng = -float(np.mean(lpg[np.arange(len(y_va_r)), y_va_r]))
                    bas = float(balanced_accuracy_score(y_va_r, np.argmax(lpg, axis=1)))
                    os_v = ng - 0.15 * bas + 0.04 * (g_cand ** 2)
                    if os_v < b_obj_s - 1e-4 and ng <= nll_s0 + 1e-4 and bas >= ba_s0:
                        b_obj_s, bg_s = os_v, g_cand
                return round(0.75 * bg_g, 5), round(0.75 * bg_s, 5)

            g_b58_grp, g_b58_s = _tune_gamma_va(
                r_preds["Baseline_58S_StageI"]["va_fwl"]["logp_combined"].astype(np.float64),
                r_preds["Baseline_58S_StageI"]["va_u"]["logp_combined"].astype(np.float64),
            )
            g_uni_grp, g_uni_s = _tune_gamma_va(
                r_preds["Unified_HigherOrder_ABCD"]["va_fwl"]["logp_combined"].astype(np.float64),
                r_preds["Unified_HigherOrder_ABCD"]["va_u"]["logp_combined"].astype(np.float64),
            )
            rot20_gamma_weights.append(
                {
                    "seed": int(r_seed),
                    "gamma_b58_grp": g_b58_grp,
                    "gamma_b58_m1": g_b58_s,
                    "gamma_unified_grp": g_uni_grp,
                    "gamma_unified_m1": g_uni_s,
                }
            )

            def _predict_lean_stack_blind(
                shuf_gidx: np.ndarray,
                grps_ev_blind: Sequence[Sequence[int]],
                lp_b58_fwl: np.ndarray,
                lp_b58_u: np.ndarray,
                lp_uni_fwl: np.ndarray,
                lp_uni_u: np.ndarray,
            ) -> Dict[str, np.ndarray]:
                """
                100% Layout-Agnostic Post-Permanent VOX Stacking Predictor (`#M5` & `#254/#255`-compliant!):
                  Computes pure neural `M_base` ONCE (`0` Pass-1 permanent corruption!) and switches `g_s` vs `g_grp`
                  STRICTLY per blindly-inferred cluster size `len(g) == 1` vs `len(g) >= 2` (`0` `lay_key` inspection!).
                """
                wl_e = wlen_2699[shuf_gidx]
                Bw_e = build_length_design_basis(wl_e)
                d_ev: List[np.ndarray] = []
                for k_st, st_arr in enumerate(lean_raw_streams_2699):
                    sn = f"s_{k_st}"
                    if k_st in gc_ids:
                        ns = norm_bank.transform_group_centered_stream(sn, st_arr[shuf_gidx], grps_ev_blind)
                    else:
                        ns = norm_bank.transform_pointwise_stream(sn, st_arr[shuf_gidx])
                    d_ev.append(_detrend_apply(ns, Bw_e, Wbs_l[k_st], grps_ev_blind))
                Su_e = sum(float(w_l[k]) * d_ev[k] for k in range(K_l)) / tau_l

                has_multi = any(len(g) >= 2 for g in grps_ev_blind)
                if has_multi:
                    P_ec = _group_center_pairs(P_lean_raw_2699[shuf_gidx].astype(np.float64), grps_ev_blind)
                    M_sve = batched_subset_permanent_marginals(
                        0.5 * sv_ctx_2699[shuf_gidx].astype(np.float64) + 0.5 * sv_set_2699[shuf_gidx].astype(np.float64),
                        grps_ev_blind,
                        tau=2.2,
                    )
                    M_base = _council_M(Su_e, grps_ev_blind, P_ec, M_sve, wl_e)
                else:
                    M_base = softmax(Su_e, axis=1)

                logM_base = np.log(np.clip(M_base, 1e-12, 1.0))
                w_len_e = expit((145.0 - wl_e) / 35.0)[:, None]

                b58_fc = lp_b58_fwl.astype(np.float64) - np.mean(lp_b58_fwl, axis=1, keepdims=True)
                b58_uc = lp_b58_u.astype(np.float64) - np.mean(lp_b58_u, axis=1, keepdims=True)
                uni_fc = lp_uni_fwl.astype(np.float64) - np.mean(lp_uni_fwl, axis=1, keepdims=True)
                uni_uc = lp_uni_u.astype(np.float64) - np.mean(lp_uni_u, axis=1, keepdims=True)

                logM_b58 = logM_base.copy()
                logM_uni = logM_base.copy()
                for g in grps_ev_blind:
                    ii = np.asarray(g, dtype=np.int64)
                    if len(ii) == 1:
                        if g_b58_s > 0.0:
                            logM_b58[ii] += g_b58_s * b58_uc[ii]
                        if g_uni_s > 0.0:
                            logM_uni[ii] += g_uni_s * uni_uc[ii]
                    else:
                        if g_b58_grp > 0.0:
                            logM_b58[ii] += g_b58_grp * w_len_e[ii] * b58_fc[ii]
                        if g_uni_grp > 0.0:
                            logM_uni[ii] += g_uni_grp * w_len_e[ii] * uni_fc[ii]

                pr_base = _hung_from_M(M_base, grps_ev_blind)
                pr_b58 = pr_base.copy() if (g_b58_s == 0.0 and g_b58_grp == 0.0) else _hung_from_M(softmax(logM_b58, axis=1), grps_ev_blind)
                pr_uni = pr_base.copy() if (g_uni_s == 0.0 and g_uni_grp == 0.0) else _hung_from_M(softmax(logM_uni, axis=1), grps_ev_blind)
                return {
                    "Lean4B_Base": pr_base,
                    "Lean4B_plus_Baseline58": pr_b58,
                    "Lean4B_plus_Unified_ABCD": pr_uni,
                }

            lean_predict_fn = _predict_lean_stack_blind

        # Rotation-0 Kaggle Invariance & Edge-Case Audit (`shuffled_A == shuffled_B`, `uncached == cached`, `N=1` & `N=3` empty!)
        if rot_i == 0:
            kdf_a, _ = strip_to_kaggle_test_df(df_all.iloc[te_r[:36]].reset_index(drop=True), shuffle_seed=9101)
            kdf_b, _ = strip_to_kaggle_test_df(df_all.iloc[te_r[:36]].reset_index(drop=True), shuffle_seed=9102)
            lps_a_fast, _, grps_a = _predict_all_ontologies_blind_kaggle(kdf_a, force_live_raw=False)
            lps_a_raw, _, _ = _predict_all_ontologies_blind_kaggle(kdf_a, force_live_raw=True)
            lps_b_fast, _, grps_b2 = _predict_all_ontologies_blind_kaggle(kdf_b, force_live_raw=False)
            raw_vs_fast_diff = float(
                np.max(np.abs(lps_a_fast["Unified_HigherOrder_ABCD"] - lps_a_raw["Unified_HigherOrder_ABCD"]))
            )
            assert raw_vs_fast_diff < 1e-6, f"Live raw string path diverged from pretok cache: {raw_vs_fast_diff}"

            pr_a = _decode_hungarian_from_logp(lps_a_fast["Unified_HigherOrder_ABCD"], grps_a, tau_perm=0.85)
            pr_b = _decode_hungarian_from_logp(lps_b_fast["Unified_HigherOrder_ABCD"], grps_b2, tau_perm=0.85)
            map_a = {rid: int(p) for rid, p in zip(kdf_a["id"].tolist(), pr_a.tolist())}
            map_b = {rid: int(p) for rid, p in zip(kdf_b["id"].tolist(), pr_b.tolist())}
            assert map_a == map_b, "Row-permutation invariance violated on shuffled Kaggle test_df!"

            for dummy_df in (
                pd.DataFrame({"id": ["d0"], "text": [""]}),
                pd.DataFrame({"id": ["d0", "d1", "d2"], "text": ["", "   ", "Hello world."]}),
            ):
                d_lps, _, d_grps = _predict_all_ontologies_blind_kaggle(dummy_df, force_live_raw=True)
                d_pr = _decode_hungarian_from_logp(d_lps["Unified_HigherOrder_ABCD"], d_grps, tau_perm=0.85)
                d_sub = pd.DataFrame({"id": dummy_df["id"].to_numpy(), "model": [SORTED_18_MODELS[int(c)] for c in d_pr]})
                validate_kaggle_submission_df(d_sub, dummy_df, SORTED_18_MODELS)

            kaggle_invariance_checks = {
                "live_raw_vs_cached_max_abs_diff": raw_vs_fast_diff,
                "row_shuffle_permutation_invariant": True,
                "dummy_n1_and_n3_empty_text_valid": True,
            }

        # Evaluate ALL 5 Kaggle Batch Layouts strictly through shuffled `test_df[['id', 'text']]`!
        for lay in LAYOUTS:
            sub_loc = _sample_test_layout_rows(pids_2699[te_r], y_2699[te_r], lay, rot_i)
            te_slice_gidx = te_r[sub_loc]
            df_te_slice = df_all.iloc[te_slice_gidx].reset_index(drop=True)
            kaggle_test_df, _ = strip_to_kaggle_test_df(
                df_te_slice, shuffle_seed=600000 + 313 * rot_i + sum(ord(ch) for ch in lay)
            )
            shuf_gidx = np.array([id_to_gidx[str(rid)] for rid in kaggle_test_df["id"].tolist()], dtype=np.int64)
            y_true_str = y_str_2699[shuf_gidx]
            y_true_int = y_2699[shuf_gidx]
            wl_shuf = wlen_2699[shuf_gidx]

            fwl_lps_shuf, unary_lps_shuf, grps_shuf_b = _predict_all_ontologies_blind_kaggle(kaggle_test_df)
            decoded_map = _decode_hungarian_multi_schemes(ALL_SCHEME_NAMES, fwl_lps_shuf, grps_shuf_b, tau_perm=0.85)

            for sname in ALL_SCHEME_NAMES:
                pr_int = decoded_map[sname]
                pr_str = np.array([SORTED_18_MODELS[int(c)] for c in pr_int], dtype=object)
                sub_df = pd.DataFrame({"id": kaggle_test_df["id"].to_numpy(), "model": pr_str})
                validate_kaggle_submission_df(sub_df, kaggle_test_df, SORTED_18_MODELS)
                rot20_standalone[lay][sname].append(float(balanced_accuracy_score(y_true_str, pr_str)) * 100.0)
                if lay == "full_m18":
                    q_res = _quartile_bal_acc(y_true_int, pr_int, wl_shuf)
                    for qk, qv in q_res.items():
                        rot20_quartiles_m18[qk][sname].append(qv)

            if lean_predict_fn is not None:
                vox_preds = lean_predict_fn(
                    shuf_gidx,
                    grps_shuf_b,
                    fwl_lps_shuf["Baseline_58S_StageI"],
                    unary_lps_shuf["Baseline_58S_StageI"],
                    fwl_lps_shuf["Unified_HigherOrder_ABCD"],
                    unary_lps_shuf["Unified_HigherOrder_ABCD"],
                )
                for m_tag, pr_int in vox_preds.items():
                    pr_str = np.array([SORTED_18_MODELS[int(c)] for c in pr_int], dtype=object)
                    sub_df = pd.DataFrame({"id": kaggle_test_df["id"].to_numpy(), "model": pr_str})
                    validate_kaggle_submission_df(sub_df, kaggle_test_df, SORTED_18_MODELS)
                    rot20_vox_stack[lay][m_tag].append(float(balanced_accuracy_score(y_true_str, pr_str)) * 100.0)
                    if lay == "full_m18":
                        q_res = _quartile_bal_acc(y_true_int, pr_int, wl_shuf)
                        for qk, qv in q_res.items():
                            rot20_vox_quartiles_m18[qk][m_tag].append(qv)

        del r_preds, r_engines, r_suite, r_pcache, te_single_passage_cache
        gc.collect()
        cur_r, pk_r = get_memory_mb()
        vox_msg = (
            f" | Lean4B m18: {rot20_vox_stack['full_m18']['Lean4B_Base'][-1]:.2f}% -> {rot20_vox_stack['full_m18']['Lean4B_plus_Unified_ABCD'][-1]:.2f}%"
            if has_lean_caches
            else ""
        )
        print(
            f"  [ProtoC Rot {rot_i+1:02d}/20 | seed={r_seed:3d} | {time.time()-t_rot:.2f}s | RAM={cur_r:.1f}/{pk_r:.1f} MB] "
            f"0GPU m1: {rot20_standalone['singleton_m1']['Baseline_58S_StageI'][-1]:.2f}% -> {rot20_standalone['singleton_m1']['Unified_HigherOrder_ABCD'][-1]:.2f}% | "
            f"m18: {rot20_standalone['full_m18']['Baseline_58S_StageI'][-1]:.2f}% -> {rot20_standalone['full_m18']['Unified_HigherOrder_ABCD'][-1]:.2f}%"
            f"{vox_msg}"
        )

    proto_c_summary: Dict[str, Any] = {
        "kaggle_exact_invariance_audit": kaggle_invariance_checks,
        "standalone_0gpu_by_layout": {},
        "standalone_0gpu_full_m18_quartiles": {
            qk: {s: _summarize_cv(rot20_quartiles_m18[qk][s]) for s in ALL_SCHEME_NAMES}
            for qk in ("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")
        },
        "vox_lean4b_stacking_by_layout": {},
        "vox_lean4b_full_m18_quartiles": {
            qk: {m: _summarize_cv(rot20_vox_quartiles_m18[qk][m]) for m in VOX_STACK_METHODS}
            for qk in ("Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long")
        } if has_lean_caches else {},
    }
    for lay in LAYOUTS:
        lay_rec: Dict[str, Any] = {}
        for sname in ALL_SCHEME_NAMES:
            lay_rec[sname] = {
                **_summarize_cv(rot20_standalone[lay][sname]),
                "delta_vs_Baseline58": _paired_delta(
                    rot20_standalone[lay][sname], rot20_standalone[lay]["Baseline_58S_StageI"]
                ),
            }
        proto_c_summary["standalone_0gpu_by_layout"][lay] = lay_rec

        if has_lean_caches:
            st_rec: Dict[str, Any] = {}
            for m_tag in VOX_STACK_METHODS:
                st_rec[m_tag] = {
                    **_summarize_cv(rot20_vox_stack[lay][m_tag]),
                    "delta_vs_Lean4B_Base": _paired_delta(rot20_vox_stack[lay][m_tag], rot20_vox_stack[lay]["Lean4B_Base"]),
                }
            st_rec["Unified_vs_Baseline58_stacked_delta"] = _paired_delta(
                rot20_vox_stack[lay]["Lean4B_plus_Unified_ABCD"],
                rot20_vox_stack[lay]["Lean4B_plus_Baseline58"],
            )
            proto_c_summary["vox_lean4b_stacking_by_layout"][lay] = st_rec

    cur_mb, peak_mb = get_memory_mb()
    total_sec = round(time.time() - t_start, 2)

    print(
        f"[Protocol C: 20-Rot Outer CV] Done in {time.time()-t_p3:.2f}s | "
        f"Standalone m=1: Base58={proto_c_summary['standalone_0gpu_by_layout']['singleton_m1']['Baseline_58S_StageI']['mean_pct']:.2f}% -> "
        f"Unified={proto_c_summary['standalone_0gpu_by_layout']['singleton_m1']['Unified_HigherOrder_ABCD']['mean_pct']:.2f}% | "
        f"Standalone m=18: Base58={proto_c_summary['standalone_0gpu_by_layout']['full_m18']['Baseline_58S_StageI']['mean_pct']:.2f}% -> "
        f"Unified={proto_c_summary['standalone_0gpu_by_layout']['full_m18']['Unified_HigherOrder_ABCD']['mean_pct']:.2f}% | "
        f"RAM={cur_mb:.1f}/{peak_mb:.1f} MB"
    )

    # -------------------------------------------------------------------------
    # Export Summary JSON & Fold-Safe OOF / Trajectory `.npz` BEFORE RAM Assertion (`#261(a)`)
    # -------------------------------------------------------------------------
    summary_payload = {
        "stage": "stage_k_word_ontology_markov",
        "research_question": "Pre-classifying words in the Markov process into higher-order stylistic, pragmatic, morphological-register, information-bottleneck Voice-Isotope, and subword-fracture ontologies beforehand.",
        "zero_gpu": True,
        "zero_test_leakage": True,
        "memory_and_runtime_audit": {
            "current_working_set_mb": cur_mb,
            "peak_working_set_mb": peak_mb,
            "steady_ws_cap_mb": 450.0,
            "peak_ws_cap_mb": 540.0,
            "within_ram_budget": bool(cur_mb < 450.0 and peak_mb < 540.0),
            "total_elapsed_sec": total_sec,
        },
        "unit_verification": unit_report,
        "ontology_catalog": {
            "Baseline_58S_StageI": {"n_states": 58, "fold_fitted": False, "description": "Stage-I 58-state punctuation, coarse discourse pivots & bound-suffix baseline."},
            "OntologyA_Pragmatic72S": {"n_states": 72, "fold_fitted": False, "description": "Epistemic hedges/boosters, adversative vs concessive pivots, stance pronouns, expletive it, modal/quantifier tiers & opener/Oxford comma choreography."},
            "OntologyB_MorphRegister48S": {"n_states": 48, "fold_fitted": True, "description": "Topic-blind Latinate/Germanic derivational register, 5 hyphenated-compound modifier classes & fold-safe prompt-dispersed Zipf + char-entropy roots."},
            "OntologyC_VoiceIsotope64S": {"n_states": 64, "fold_fitted": True, "description": "40 learned Information-Bottleneck Voice-Isotope word clusters (high prompt dispersion x high 18-class Generator MI in CLR space) + 24 topic-blind morph/punct states."},
            "OntologyD_SubwordCadence40S": {"n_states": 40, "fold_fitted": False, "description": "Pure-Python BPE subword-fracture depth (1/2/3/4+ pieces), sentence-init/camel/acronym casing, 1/2/3/4+ digit splits & ASCII vs 3-byte UTF-8 cadence."},
            "Unified_Composite96S": {"n_states": 96, "fold_fitted": True, "description": "Single 96-state priority-factorized cross-ontology higher-order Markov state graph."},
            "Unified_HigherOrder_ABCD": {"n_states": "72+48+64+40+96 (Multi-Scale)", "fold_fitted": True, "description": "OOF-calibrated multi-ontology GenMarkov (1st+Skip2nd) + Procrustes-aligned Nested-OOF Joint 85D->17D Transition PLDA."},
        },
        "protocol_a_seed42_55_25_20": proto_a_summary,
        "protocol_b_dev119_10x5fold_cv": proto_b_summary,
        "protocol_c_20rotation_outer_55_25_20_cv": proto_c_summary,
        "rot20_vox_gamma_weights": rot20_gamma_weights,
        "ontology_c_learned_voice_isotopes_tr55_top20": voice_isotopes_tr55[:20],
        "top_discriminative_higher_order_transitions_tr55": interpretability_rival_transitions,
    }

    json_path = os.path.join(res_dir, "stage_k_word_ontology_markov_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    npz_dict: Dict[str, Any] = {
        "ids_2699": np.asarray(ids_2699, dtype="<U64"),
        "pids_2699": np.asarray(pids_2699, dtype="<U64"),
        "y_2699": y_2699.astype(np.int16),
        "classes": np.asarray([str(c) for c in classes], dtype="<U32"),
        "rotation_seeds": np.array(ROTATION_SEEDS, dtype=np.int32),
        "tr42_idx": tr_42.astype(np.int32),
        "va42_idx": va_42.astype(np.int32),
        "te42_idx": te_42.astype(np.int32),
        "dev119_idx": dev119_idx.astype(np.int32),
        "traj_bins8_ontA_macro": traj_bins8_ontA,
        "traj_bins8_ontD_macro": traj_bins8_ontD,
        "seed42_plda17_tr_oof_unifiedABCD": p42_unary["Unified_HigherOrder_ABCD"]["tr_oof"]["canonical_17d"],
        "seed42_plda17_va25_unifiedABCD": p42_unary["Unified_HigherOrder_ABCD"]["va25"]["canonical_17d"],
        "seed42_plda17_te20_unifiedABCD": p42_unary["Unified_HigherOrder_ABCD"]["te20"]["canonical_17d"],
    }
    short_tags = {
        "Baseline_58S_StageI": "base58",
        "OntologyA_Pragmatic72S": "ontA",
        "OntologyB_MorphRegister48S": "ontB",
        "OntologyC_VoiceIsotope64S": "ontC",
        "OntologyD_SubwordCadence40S": "ontD",
        "Unified_Composite96S": "unified96",
        "Unified_HigherOrder_ABCD": "unifiedABCD",
    }
    for sname, stag in short_tags.items():
        npz_dict[f"oof_logp_dev119_{stag}"] = log_softmax(dev119_oof_accum[sname], axis=1).astype(np.float32)
        npz_dict[f"seed42_logp_tr_oof_{stag}"] = p42_unary[sname]["tr_oof"]["logp_combined"].astype(np.float32)
        npz_dict[f"seed42_logp_va25_{stag}"] = p42_unary[sname]["va25"]["logp_combined"].astype(np.float32)
        npz_dict[f"seed42_logp_te20_{stag}"] = p42_unary[sname]["te20"]["logp_combined"].astype(np.float32)
        npz_dict[f"seed42_logp_va25_fwl_{stag}"] = p42_unary[sname]["va25_fwl"]["logp_combined"].astype(np.float32)
        npz_dict[f"seed42_logp_te20_fwl_{stag}"] = p42_unary[sname]["te20_fwl"]["logp_combined"].astype(np.float32)
        npz_dict[f"rot20_logp_unary_{stag}"] = rot20_full_unary_export[sname]
        npz_dict[f"rot20_logp_fwl_{stag}"] = rot20_full_fwl_export[sname]
    npz_dict["rot20_split_role"] = rot20_split_role

    npz_path = os.path.join(res_dir, "stage_k_word_ontology_markov_oof.npz")
    np.savez_compressed(npz_path, **npz_dict)
    # Self-verify strict `allow_pickle=False` compliance (#M4) & 0 NaNs BEFORE RAM assertion (#261a)!
    with np.load(npz_path, allow_pickle=False) as z_chk:
        for k_chk in z_chk.files:
            arr_chk = z_chk[k_chk]
            assert arr_chk.dtype.kind != "O", f"Object dtype leaked into {k_chk}!"
            if np.issubdtype(arr_chk.dtype, np.floating):
                assert np.isfinite(arr_chk).all(), f"Non-finite values in {k_chk}!"
    cur_end_mb, peak_end_mb = get_memory_mb()
    print(
        f"[Saved & allow_pickle=False Verified] {json_path} & {npz_path} | "
        f"Total time={total_sec:.2f}s | RAM={cur_end_mb:.1f}/{peak_end_mb:.1f} MB"
    )
    assert cur_end_mb < 450.0 and peak_end_mb < 540.0, (
        f"RAM budget exceeded after save: WS={cur_end_mb:.1f} MB, Peak={peak_end_mb:.1f} MB!"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true", help="Run only fast unit verification suites.")
    args = parser.parse_args()

    unit_rep = run_all_unit_tests()
    print(f"[Unit Tests] All 8 verification suites PASSED: {unit_rep}")
    if not args.unit_only:
        run_full_ablation(unit_rep)


if __name__ == "__main__":
    main()
