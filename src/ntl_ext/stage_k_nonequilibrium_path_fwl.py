"""
Stage K — Flagship Novel Innovation Engine: Non-Equilibrium Stochastic-Thermodynamic,
Counterfactual Path-FWL, and Synchronized Twin-Trajectory Markov Attribution
(`src/ntl_ext/stage_k_nonequilibrium_path_fwl.py`).

Unifies three mathematical innovations for 0-GPU, topic-blind, leak-free LLM authorship attribution:

  1. **Pillar 1 — Graph-Level Helmholtz–Hodge Decomposition & Non-Equilibrium Stochastic Thermodynamics**:
     - Decomposes each passage's empirical state-transition probability flux
       `J_x(u, v) = pi_hat_x(u) * P_hat_x(v | u)` over multi-scale higher-order word, pragmatic,
       syntactic, and argumentative state graphs into three exact orthogonal sectors:
         (a) Symmetric Reversible Traffic: `S_x(u, v) = 0.5 * (J_x(u, v) + J_x(v, u))`,
         (b) Potential Gradient Drift: `A_x^grad(u, v) = G_uv * (phi_x(u) - phi_x(v))` solving
             `(L_G + (1/K) 1 1^T) phi_x = div J_x` (`1^T phi_x = 0`),
         (c) Irreversible Solenoidal Vorticity Curl: `A_x^curl = A_x - A_x^grad` (`div A_x^curl == 0`).
     - Proves and exploits the **Hodge–Parseval Generative Markov Identity**:
       every passage's exact 1st-order Markov log-likelihood ratio decomposes additively into
       `ell_c(x) == ell_c^sym(x) + ell_c^grad(x) + ell_c^curl(x)` (`< 1e-13`), enabling differential
       weighting of reversible co-occurrence vs irreversible cyclic decoding circulation.
     - Extracts **Stochastic Entropy Production Rate (EPR)**:
       `Sigma_dot_x = sum_{u < v} (J_x(u, v) - J_x(v, u)) * log((J_x(u, v) + eps) / (J_x(v, u) + eps)) >= 0`,
       curl-to-total irreversibility ratio, temporal state-arrival potential drop, and Kolmogorov
       **3-Cycle Thermodynamic Affinities** `oint_{u->v->w->u} log(P(b|a) / P(a|b))`.

  2. **Pillar 2 — Counterfactual Path-Space Frisch–Waugh–Lovell (`Path-FWL`)**:
     - Formulates FWL in canonical exponential-family log-transition potential space
       `Theta_i(u, v) = log((P_tilde_i(v | u) + alpha * P_0(v | u)) / ((1 + alpha) * P_0(v | u)))`
       and solenoidal vorticity space `A_i^curl(u, v)`.
     - Across any blind inferred prompt cluster `g` of size `m >= 2` (via `AdaptiveDegreePromptClusterer`,
       supporting arbitrary uneven Kaggle batches `m in [2..18]`), strips the Empirical-Bayes shrunk
       leave-one-out prompt-scaffold potential `Delta Theta_i = Theta_i - ((1 - lambda_m) * Theta_task(x_i) + lambda_m * Theta_bar_{g \\ i})`
       with `lambda_m = (m - 1) / ((m - 1) + tau_fwl)`.
     - For `m = 1` singletons, strips a strictly `tr`-fold-fitted **Prompt-Centroid Ridge Task-Demand
       Baseline** `Theta_hat_task(x_i)` trained against balanced multi-model training prompt centroids
       (mathematically orthogonal to author identity, `0` batch dependence!).
     - Also computes **Exponential-Family Log-Partition-Tilted Generative Markov LLRs**
       `log P_{c|g}(v | u) / P_{0|g}(v | u)` via exact log-partition cumulant normalization `-log Z_{c,g}(u)`.

  3. **Pillar 3 — Synchronized Cross-Passage Twin-Trajectory Coupling (`Normalized-Time Wasserstein / Soft-DTW`)**:
     - Resamples each passage onto normalized document time `tau in {1/B, ..., 1}` (`B = 8` or `12`)
       via exact fractional-overlap piecewise-constant integration over higher-order word-ontology,
       rhetorical-move, subword-fracture, and local Shannon-entropy channels `Z_i(tau)`.
     - Computes exact Cuturi–Blondel Soft-DTW forward energies and reverse-mode AD alignment posteriors
       `A_{ij}^gamma = grad_C sdtw_gamma(C_{ij})`, extracting strictly antisymmetric cross-trajectory
       directional discrepancies `Phi_traj(i, j) == -Phi_traj(j, i)` (`< 1e-14`):
         * Synchronized Soft-DTW phase-aligned channel differences,
         * Soft-DTW signed temporal phase-warping lead/lag area `E_{A^gamma}[(s - t) / B]`,
         * Signed 1D Wasserstein-1 (`W_1`) temporal center-of-mass shifts & dispersion differences,
         * Consensus-trajectory Soft-DTW deviation asymmetry (`m >= 3`) & `Path-FWL` curl diffs.
     - Fits fold-safe trace-shrunk pairwise twin scorers across all 28 intra-clade sibling pairs
       (focused on the Primary-6 distillation twins) emitting anti-symmetric pairwise edge potentials
       `E_ij^path(a, b) = -E_ji^path(a, b) = -E_ij^path(b, a)` directly compatible with Cayley-Laplacian
       Quadratic Hodge + Dynamic Partial-Clade Subset-Permanent decoding!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import importlib
import itertools
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh, solve, svd
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, logsumexp, softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES, FALLBACK_TRIANGLES
from .stage_i_hodge_permutation_router import (
    apply_doubly_stochastic_hodge_update,
    hodge_permutation_design,
    permutation_marginal_matrix,
)
from .stage_k_kaggle_uneven_batch_decoder import (
    DEFAULT_CLADE_SCHEDULE,
    AdaptiveDegreePromptClusterer,
    batched_subset_permanent_marginals,
    extract_dynamic_partial_clade_subblocks,
)
from .stage_k_novel_methods import (
    INTRA_CLADE_28_PAIRS,
    SORTED_18_MODELS,
    DualStreamSingletonSafeClassifier,
    sanitize_texts,
    validate_kaggle_submission_df,
)
from .structural_markov_fingerprint import (
    N_MACRO_FAMILIES,
    N_STRUCTURAL_STATES,
    STATE_TO_MACRO,
    STRUCTURAL_STATE_NAMES,
    TopicBlindStructuralAutomaton,
)


# Primary-6 distillation & sibling twin bottlenecks tracked explicitly in diagnostics
PRIMARY_6_TWIN_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 9),    # claude-fable-5 <-> glm-5.3
    (0, 10),   # claude-fable-5 <-> glm-5.3-flash
    (9, 10),   # glm-5.3 <-> glm-5.3-flash
    (12, 13),  # gpt-5.6-luna <-> gpt-5.6-sol
    (7, 8),    # gemini-3.7-flash <-> gemini-3.8-flash
    (0, 16),   # claude-fable-5 <-> kimi-k3
)

PRIMARY_6_TWIN_NAMES: Dict[Tuple[int, int], str] = {
    (a, b): f"{SORTED_18_MODELS[a]} <-> {SORTED_18_MODELS[b]}"
    for a, b in PRIMARY_6_TWIN_PAIRS
}


# =============================================================================
# 0. Self-Contained Higher-Order Pragmatic, Rhetorical & Subword State Graphs
#    + Seamless Dynamic Adapter for @word-ontology and @markov-paths
# =============================================================================

PRAGMATIC_REGISTER_STATES: Tuple[str, ...] = (
    "BOUNDARY_PARA_HDR",       # 0: paragraph / markdown header / bullet boundary
    "BOUNDARY_SENT_END",       # 1: period / ? / !
    "PUNCT_COMMA",             # 2: comma
    "PUNCT_DASH_COLON_SEMI",   # 3: em/en-dash, spaced dash, colon, semicolon
    "PUNCT_BRACKET_QUOTE",     # 4: parens, quotes, symbolic operators
    "EPISTEMIC_HEDGE",         # 5: might, arguably, perhaps, tends, plausible, seemingly
    "EPISTEMIC_BOOSTER",       # 6: crucially, undeniably, clearly, fundamentally, notably, indeed
    "CONCESSIVE_MARKER",       # 7: although, albeit, despite, admittedly, granted, whereas
    "CONTRASTIVE_PIVOT",       # 8: however, conversely, instead, nevertheless, yet, but
    "CAUSAL_INFERENTIAL",      # 9: therefore, consequently, thus, hence, thereby, because
    "ENUM_ADDITIVE_SIGNPOST",  # 10: first, second, finally, moreover, furthermore, additionally
    "EXEMPLAR_REFORMULATION",  # 11: specifically, namely, e.g., i.e., in_particular, for_example
    "CONDITIONAL_FRAME",       # 12: if, unless, provided, assuming, otherwise, once
    "MODAL_EPISTEMIC_DYN",     # 13: may, could, would, can, will
    "MODAL_DEONTIC_NECESS",    # 14: must, should, ought, need, shall
    "STANCE_1P_2P_ONE",        # 15: we, our, i, you, your, one
    "ANAPHORIC_DEIXIS",        # 16: this, these, that, those, it, there, such
    "NEGATION_LIMITER",        # 17: not, never, no, neither, without, only, merely, solely
    "QUANT_ABSOLUTIST",        # 18: all, every, always, entire, whole, none, completely
    "QUANT_PROBABILISTIC",     # 19: some, many, most, several, often, few, various
    "CLOSED_GRAMMAR_CORE",     # 20: articles, core prepositions, auxiliaries, conjunctions, wh
    "HYPHEN_COMPOUND_MOD",     # 21: hyphenated multi-morpheme compound (trade-off, high-level)
    "LATINATE_NOMINALIZATION", # 22: -tion/-sion/-ity/-ment/-ance/-ence/-ism
    "LATINATE_ADJ_VERBAL",     # 23: -ive/-ous/-al/-ic/-able/-ize/-ate/-ify
    "EVALUATIVE_LY_ADVERB",    # 24: open-class -ly adverb
    "PARTICIPLE_ING_PAST_ED",  # 25: active -ing / passive-past -ed open-class verbals
    "TECH_ACRONYM_NUMERIC",    # 26: ALLCAPS acronym, digits/units, mid-sentence TitleCase
    "GERMANIC_BARE_ROOT",      # 27: uninflected short/medium/long bare lexical stem
)
N_PRAGMATIC_STATES: int = len(PRAGMATIC_REGISTER_STATES)  # 28

RHETORICAL_MOVE_STATES: Tuple[str, ...] = (
    "HOOK_INTERROGATIVE",      # 0: question / opening reader hook
    "THESIS_DIRECT_CLAIM",     # 1: declarative opening / thesis assertion
    "DEFINITION_FRAMING",      # 2: definitional / copular / conceptual framing clause
    "ENUMERATION_STEP",        # 3: numbered / bulleted / ordinal step
    "EVIDENCE_EXEMPLAR",       # 4: concrete illustration / example / numeric citation
    "EPISTEMIC_HEDGE_CONCESS", # 5: hedged qualification or concession
    "CONTRAST_COUNTERPOINT",   # 6: adversarial pivot / rebuttal / distinction
    "CAUSAL_CONSEQUENCE",      # 7: deductive implication / cause-effect step
    "ELABORATION_DEEPENING",   # 8: additive / participial / relative-clause deepening
    "PARENTHETICAL_ASIDE",     # 9: colon / em-dash / parenthetical rhetorical aside
    "PRESCRIPTIVE_DIRECTIVE",  # 10: imperative / deontic recommendation (should/must/let)
    "SYNTHESIS_CODA",          # 11: summary / synthesis / closing takeaway
)
N_RHETORICAL_STATES: int = len(RHETORICAL_MOVE_STATES)  # 12

_BOOSTERS_SET = frozenset({
    "crucially", "fundamentally", "undeniably", "notably", "importantly", "significantly",
    "certainly", "clearly", "obviously", "evidently", "indeed", "essentially", "decidedly",
    "unquestionably", "remarkably", "strikingly", "precisely", "definitely", "undoubtedly",
})
_HEDGES_SET = frozenset({
    "perhaps", "maybe", "likely", "unlikely", "arguably", "plausible", "plausibly",
    "seemingly", "apparently", "possibly", "probably", "roughly", "approximately",
    "generally", "typically", "usually", "often", "sometimes", "tend", "tends", "tended",
    "seem", "seems", "seemed", "appear", "appears", "appeared", "suggest", "suggests",
})
_CONCESSIVE_SET = frozenset({
    "although", "though", "albeit", "despite", "notwithstanding", "admittedly",
    "granted", "whereas", "while",
})
_CONTRAST_SET = frozenset({
    "however", "conversely", "instead", "nevertheless", "nonetheless", "yet", "but",
    "rather", "unlike", "alternatively",
})
_CAUSAL_SET = frozenset({
    "therefore", "consequently", "thus", "hence", "thereby", "accordingly", "because", "since", "so",
})
_ENUM_ADD_SET = frozenset({
    "first", "firstly", "second", "secondly", "third", "thirdly", "fourth", "finally",
    "lastly", "next", "then", "moreover", "furthermore", "additionally", "besides",
    "likewise", "similarly", "also",
})
_EXEMPLAR_SET = frozenset({
    "specifically", "namely", "particularly", "especially", "including", "chiefly", "viz",
})
_SYNTHESIS_SET = frozenset({
    "overall", "ultimately", "altogether", "summary", "conclusion", "sum", "short", "briefly",
})
_COND_SET = frozenset({"if", "unless", "provided", "assuming", "suppose", "otherwise", "once", "until", "whenever"})
_MODAL_EPI_SET = frozenset({"may", "might", "could", "would", "can", "will"})
_MODAL_DEO_SET = frozenset({"must", "should", "ought", "need", "needs", "shall"})
_STANCE_PRON_SET = frozenset({"i", "me", "my", "we", "us", "our", "ours", "you", "your", "yours", "one", "oneself", "let"})
_ANAPHOR_SET = frozenset({"this", "these", "that", "those", "it", "its", "there", "here", "such"})
_NEG_LIM_SET = frozenset({"not", "never", "no", "neither", "nor", "without", "hardly", "barely", "only", "merely", "simply", "solely"})
_QUANT_ABS_SET = frozenset({"all", "every", "each", "always", "entire", "whole", "none", "nothing", "completely", "entirely", "universally"})
_QUANT_PROB_SET = frozenset({"some", "many", "most", "several", "few", "various", "numerous", "partial", "moderate"})

_TOKEN_SCAN_RE = re.compile(
    r"(?P<PARA>\n[ \t]*\n+)"
    r"|(?P<BULLET>(?:^|\n)[ \t]*(?:#{1,6}[ \t]+|(?:[-*•+]|\d{1,3}[.)])[ \t]+|>[ \t]+))"
    r"|(?P<HYPHWORD>[A-Za-z]{2,}(?:-[A-Za-z]{2,})+)"
    r"|(?P<ABBR>\b(?:e\.g\.|i\.e\.))"
    r"|(?P<NUM>(?:[$€£¥]\s*)?\d+(?:[.,:/]\d+)*(?:%|st|nd|rd|th|x|k|m|b|ms|gb|mb)?\b)"
    r"|(?P<WORD>[A-Za-z]+(?:['\u2019][A-Za-z]+)*)"
    r"|(?P<SENTEND>\.{2,}|…|\.|[?!]+)"
    r"|(?P<COMMA>,)"
    r"|(?P<DASHCOL>—|–|--|[:;])"
    r"|(?P<BRACK>[\(\)\[\]\{\}\"'“”‘’/+*=<>~&|^→]+)"
)

_CLAUSE_SPLIT_RE = re.compile(r"(?:\n[ \t]*\n+|\n|(?<=[.?!:;])\s+|\s+[—–]\s+)")


class HigherOrderPragmaticRegisterAutomaton:
    """
    Fast, 100% topic-blind `K = 28` Higher-Order Epistemic, Pragmatic & Morphological-Register
    state encoder. Separates communicative force (hedges vs boosters vs concessions vs contrasts),
    deontic vs epistemic modality, hyphenated compound modifiers, and Latinate vs Germanic register.
    """

    n_states: int = N_PRAGMATIC_STATES
    state_names: Tuple[str, ...] = PRAGMATIC_REGISTER_STATES

    def encode(self, text: str) -> np.ndarray:
        s_txt = str(text) if text is not None else "."
        out: List[int] = []
        sent_init = True
        for m in _TOKEN_SCAN_RE.finditer(s_txt):
            g = m.lastgroup
            val = m.group()
            if g in ("PARA", "BULLET"):
                out.append(0)
                sent_init = True
            elif g == "SENTEND":
                out.append(1)
                sent_init = True
            elif g == "COMMA":
                out.append(2)
            elif g == "DASHCOL":
                out.append(3)
            elif g == "BRACK":
                out.append(4)
            elif g == "ABBR":
                out.append(11)
                sent_init = False
            elif g == "HYPHWORD":
                out.append(21)
                sent_init = False
            elif g == "NUM":
                out.append(26)
                sent_init = False
            elif g == "WORD":
                wl = val.replace("\u2019", "'").lower()
                if wl.endswith("n't") and len(wl) > 3:
                    out.append(17)
                    sent_init = False
                    continue
                if "'" in wl:
                    wl = wl.split("'", 1)[0]
                if not wl:
                    continue
                if wl in _HEDGES_SET:
                    sid = 5
                elif wl in _BOOSTERS_SET:
                    sid = 6
                elif wl in _CONCESSIVE_SET:
                    sid = 7
                elif wl in _CONTRAST_SET:
                    sid = 8
                elif wl in _CAUSAL_SET:
                    sid = 9
                elif wl in _ENUM_ADD_SET:
                    sid = 10
                elif wl in _EXEMPLAR_SET:
                    sid = 11
                elif wl in _COND_SET:
                    sid = 12
                elif wl in _MODAL_EPI_SET:
                    sid = 13
                elif wl in _MODAL_DEO_SET:
                    sid = 14
                elif wl in _STANCE_PRON_SET:
                    sid = 15
                elif wl in _ANAPHOR_SET:
                    sid = 16
                elif wl in _NEG_LIM_SET:
                    sid = 17
                elif wl in _QUANT_ABS_SET:
                    sid = 18
                elif wl in _QUANT_PROB_SET:
                    sid = 19
                elif wl in ENGLISH_STOP_WORDS:
                    sid = 20
                else:
                    L = len(wl)
                    if (L >= 2 and val.isupper()) or ((not sent_init) and val[0].isupper() and any(c.islower() for c in val[1:])):
                        sid = 26
                    elif L >= 5 and wl.endswith(("tion", "sion", "ity", "ment", "ness", "ance", "ence", "ism")):
                        sid = 22
                    elif L >= 5 and wl.endswith(("ive", "ous", "al", "ic", "ical", "able", "ible", "ize", "ise", "ate", "ify")):
                        sid = 23
                    elif L >= 5 and wl.endswith("ly"):
                        sid = 24
                    elif (L >= 5 and wl.endswith("ing")) or (L >= 4 and wl.endswith("ed")):
                        sid = 25
                    else:
                        sid = 27
                out.append(sid)
                sent_init = False
        if not out:
            return np.array([27], dtype=np.int16)
        return np.asarray(out, dtype=np.int16)

    def encode_batch(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self.encode(t) for t in sanitize_texts(texts)]


class RhetoricalMoveClauseAutomaton:
    """
    Clause- & Sentence-Scale Argumentative Discourse-Move Encoder (`K = 12` rhetorical moves).
    Captures macro-discourse trajectories (`Thesis -> Definition -> Evidence -> Concession ->
    Contrast -> Causal -> Synthesis`) invariant to subject-matter nouns.
    """

    n_states: int = N_RHETORICAL_STATES
    state_names: Tuple[str, ...] = RHETORICAL_MOVE_STATES

    def encode(self, text: str) -> np.ndarray:
        s_txt = str(text).strip() if text is not None else "."
        if not s_txt:
            return np.array([1], dtype=np.int16)
        raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(s_txt) if c and c.strip()]
        if not raw_clauses:
            return np.array([1], dtype=np.int16)

        n_c = len(raw_clauses)
        moves: List[int] = []
        for idx, cl in enumerate(raw_clauses):
            words = [w.lower() for w in re.findall(r"[A-Za-z]+", cl[:160])]
            head_w = set(words[:7])
            all_w = set(words)
            rel_pos = float(idx) / float(max(n_c - 1, 1))

            if "?" in cl:
                mv = 0
            elif re.match(r"^(?:#{1,6}\s+|[-*•+]\s+|\d{1,3}[.)]\s+)", cl) or bool(head_w & _ENUM_ADD_SET):
                mv = 3
            elif idx >= max(n_c - 2, 1) and (bool(head_w & _SYNTHESIS_SET) or "in conclusion" in cl[:40].lower() or "in summary" in cl[:40].lower() or "to summarize" in cl[:40].lower()):
                mv = 11
            elif bool(head_w & _CONTRAST_SET) or "in contrast" in cl[:32].lower() or "on the other hand" in cl[:36].lower():
                mv = 6
            elif bool(head_w & _CONCESSIVE_SET) or (len(head_w & _HEDGES_SET) >= 1 and rel_pos > 0.15):
                mv = 5
            elif bool(head_w & _CAUSAL_SET) or "as a result" in cl[:32].lower() or "consequently" in head_w:
                mv = 7
            elif bool(all_w & _EXEMPLAR_SET) or "for example" in cl[:40].lower() or "for instance" in cl[:40].lower() or "such as" in cl.lower() or bool(re.search(r"\b\d+(?:\.\d+)?%?\b", cl)):
                mv = 4
            elif bool(all_w & _MODAL_DEO_SET) or (words and words[0] in ("consider", "ensure", "note", "let", "remember", "avoid")):
                mv = 10
            elif "(" in cl or "—" in cl or ":" in cl:
                mv = 9
            elif idx == 0 or (rel_pos <= 0.18 and len(words) <= 22):
                mv = 1
            elif any(w in ("refers", "defined", "means", "represents", "consists", "denotes") for w in words[:10]):
                mv = 2
            elif rel_pos >= 0.88 and bool(all_w & (_SYNTHESIS_SET | _BOOSTERS_SET)):
                mv = 11
            else:
                mv = 8
            moves.append(mv)
        return np.asarray(moves, dtype=np.int16)

    def encode_batch(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self.encode(t) for t in sanitize_texts(texts)]


def discover_sibling_markov_plugins() -> Dict[str, Any]:
    """
    Non-invasively probes whether `@word-ontology` (`ntl_ext.stage_k_word_ontology_markov`)
    and/or `@markov-paths` (`ntl_ext.stage_k_hierarchical_markov`) are present in `src/ntl_ext`,
    returning discovered modules & callable state-encoder factories so Pillar 1–3 can fuse them
    automatically while remaining 100% self-contained when run standalone.
    """
    found: Dict[str, Any] = {
        "has_word_ontology": False,
        "has_hierarchical_markov": False,
        "word_ontology_module": None,
        "hierarchical_markov_module": None,
    }
    for key_flag, key_mod, mod_name in (
        ("has_word_ontology", "word_ontology_module", "ntl_ext.stage_k_word_ontology_markov"),
        ("has_hierarchical_markov", "hierarchical_markov_module", "ntl_ext.stage_k_hierarchical_markov"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            found[key_flag] = True
            found[key_mod] = mod
        except Exception:
            pass
    return found


# =============================================================================
# 1. Pillar 1 — Graph-Level Helmholtz–Hodge Decomposition & Stochastic
#    Thermodynamics on Higher-Order State Graphs
# =============================================================================


def empirical_flux_matrix(
    seq: np.ndarray,
    n_states: int,
    prior_flux: Optional[np.ndarray] = None,
    prior_mass: float = 0.0,
) -> np.ndarray:
    """
    Computes the empirical state-transition probability flux `J_x(u, v) = pi_hat_x(u) * P_hat_x(v | u)`
    satisfying `sum_{u, v} J_x(u, v) == 1.0` for `len(seq) >= 2` (or `0.0` if `len(seq) < 2` and `prior_mass == 0`).
    """
    K = int(n_states)
    st = np.asarray(seq, dtype=np.int64)
    valid = (st >= 0) & (st < K)
    if not np.all(valid):
        st = st[valid]
    T = len(st)
    J = np.zeros((K, K), dtype=np.float64)
    if T >= 2:
        np.add.at(J, (st[:-1], st[1:]), 1.0)
        denom = float(T - 1) + float(max(prior_mass, 0.0))
        if prior_flux is not None and prior_mass > 0.0:
            J = (J + float(prior_mass) * np.asarray(prior_flux, dtype=np.float64)) / denom
        else:
            J /= float(T - 1)
    elif prior_flux is not None and prior_mass > 0.0:
        pf = np.asarray(prior_flux, dtype=np.float64)
        J = pf / max(float(np.sum(pf)), 1e-15)
    return J


def precompute_graph_laplacian_pinv(
    n_states: int,
    conductance: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes `(G_mat, L_pinv)` for the zero-mean gauge-fixed weighted state-graph Laplacian:
      `L_G = diag(G 1) - G`,  `L_pinv = (L_G + (1/K) 1 1^T)^{-1} - (1/K) 1 1^T`,
    so `phi_x = L_pinv @ div_J` solves `L_G phi_x = div_J` with `1^T phi_x == 0` in a single GEMV!
    """
    K = int(n_states)
    if conductance is None:
        G = np.ones((K, K), dtype=np.float64) - np.eye(K, dtype=np.float64)
        # Exact closed-form inverse for complete graph K_K: L = K*I - 1*1^T => phi = (1/K) * div_J!
        L_pinv = (np.eye(K, dtype=np.float64) - np.full((K, K), 1.0 / float(K), dtype=np.float64)) / float(max(K, 1))
        return G, L_pinv

    G = np.asarray(conductance, dtype=np.float64)
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 0.0)
    G = np.maximum(G, 1e-8)
    np.fill_diagonal(G, 0.0)
    deg = np.sum(G, axis=1)
    L_G = np.diag(deg) - G
    ones_k = np.full((K, K), 1.0 / float(K), dtype=np.float64)
    L_reg_inv = solve(L_G + ones_k, np.eye(K, dtype=np.float64), assume_a="pos")
    # Subtract (1/K) 1 1^T so L_pinv @ 1 == 0 even if input has roundoff
    P_zero = np.eye(K, dtype=np.float64) - ones_k
    L_pinv = P_zero @ L_reg_inv @ P_zero
    return G, L_pinv


def decompose_flux_helmholtz_hodge(
    J: np.ndarray,
    conductance: Optional[np.ndarray] = None,
    precomputed_g_pinv: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Exact Graph-Level Helmholtz–Hodge Decomposition of transition flux `J` (`(K, K)` or `(N, K, K)`):
      `J = S_sym + 0.5 * A_grad + 0.5 * A_curl`,
    where:
      - `S_sym = 0.5 * (J + J^T)` (time-reversal-even reversible traffic),
      - `A_anti = J - J^T` (net antisymmetric probability current / detailed-balance violation),
      - `phi` solves `L_G phi = div J` (`1^T phi = 0`, nodal source-to-sink potential),
      - `A_grad(u, v) = G(u, v) * (phi(u) - phi(v))` (conservative potential gradient drift),
      - `A_curl = A_anti - A_grad` (divergence-free solenoidal non-equilibrium vorticity: `div A_curl == 0`),
    satisfying `<A_grad, A_curl>_{G^{-1}} == 0` to `< 1e-13`!
    """
    J_arr = np.asarray(J, dtype=np.float64)
    single = J_arr.ndim == 2
    Jb = J_arr[None, :, :] if single else J_arr
    N, K, K2 = Jb.shape
    assert K == K2, f"Expected square flux matrix, got {Jb.shape}"

    if precomputed_g_pinv is not None:
        G, L_pinv = precomputed_g_pinv
    else:
        G, L_pinv = precompute_graph_laplacian_pinv(K, conductance=conductance)

    Jt = np.swapaxes(Jb, -1, -2)
    S_sym = 0.5 * (Jb + Jt)
    A_anti = Jb - Jt
    div_J = np.sum(A_anti, axis=-1)  # (N, K), net outflow minus inflow per state
    phi = div_J @ L_pinv.T           # (N, K), zero-mean nodal potential
    A_grad = G[None, :, :] * (phi[:, :, None] - phi[:, None, :])
    A_curl = A_anti - A_grad

    if single:
        return {
            "S_sym": S_sym[0],
            "A_anti": A_anti[0],
            "div_J": div_J[0],
            "phi": phi[0],
            "A_grad": A_grad[0],
            "A_curl": A_curl[0],
            "G": G,
        }
    return {
        "S_sym": S_sym,
        "A_anti": A_anti,
        "div_J": div_J,
        "phi": phi,
        "A_grad": A_grad,
        "A_curl": A_curl,
        "G": G,
    }


def compute_stochastic_epr(J: np.ndarray, eps: float = 1e-9) -> Union[float, np.ndarray]:
    """
    Computes the Schnakenberg / Seifert Stochastic Entropy Production Rate (EPR):
      `Sigma_dot_x = sum_{u < v} (J_x(u, v) - J_x(v, u)) * log((J_x(u, v) + eps) / (J_x(v, u) + eps)) >= 0`.
    Vanishes identically (`0.0`) iff `J_x == J_x^T` (exact detailed balance).
    """
    J_arr = np.asarray(J, dtype=np.float64)
    single = J_arr.ndim == 2
    Jb = J_arr[None, :, :] if single else J_arr
    Jt = np.swapaxes(Jb, -1, -2)
    # Since summand is symmetric in (u, v) -> (-diff) * (-log_ratio) == +diff * log_ratio,
    # sum_{u < v} equals 0.5 * sum_{u != v} (diagonal is 0 identically).
    diff = Jb - Jt
    log_rat = np.log((np.maximum(Jb, 0.0) + float(eps)) / (np.maximum(Jt, 0.0) + float(eps)))
    epr = 0.5 * np.sum(diff * log_rat, axis=(-2, -1))
    epr = np.maximum(epr, 0.0)
    return float(epr[0]) if single else epr


def select_top_3cycles_unsupervised(
    J_corpus: np.ndarray,
    top_k: int = 20,
) -> List[Tuple[int, int, int]]:
    """
    Selects top `top_k` non-degenerate 3-cycles `(u < v < w)` ranked strictly by corpus geometric
    triangle traffic & net circulation magnitude on `tr` fold (`0` eval touch!).
    """
    Jc = np.asarray(J_corpus, dtype=np.float64)
    K = Jc.shape[0]
    S = 0.5 * (Jc + Jc.T)
    np.fill_diagonal(S, 0.0)
    # Restrict candidate nodes to top-28 highest-degree states so triangle search is O(28^3) < 0.5 ms!
    node_deg = np.sum(S, axis=1)
    active_nodes = np.sort(np.argsort(-node_deg)[: min(K, 28)]).tolist()
    scored: List[Tuple[float, int, int, int]] = []
    for iu in range(len(active_nodes)):
        u = active_nodes[iu]
        for iv in range(iu + 1, len(active_nodes)):
            v = active_nodes[iv]
            suv = S[u, v]
            if suv <= 1e-7:
                continue
            for iw in range(iv + 1, len(active_nodes)):
                w = active_nodes[iw]
                svw, swu = S[v, w], S[w, u]
                if svw <= 1e-7 or swu <= 1e-7:
                    continue
                geom_traffic = (suv * svw * swu) ** (1.0 / 3.0)
                curl_mag = abs((Jc[u, v] - Jc[v, u]) + (Jc[v, w] - Jc[w, v]) + (Jc[w, u] - Jc[u, w]))
                score = geom_traffic * (1.0 + 3.0 * curl_mag / max(geom_traffic, 1e-6))
                scored.append((float(score), int(u), int(v), int(w)))
    scored.sort(key=lambda t: t[0], reverse=True)
    # Diversify triangles so no single pair monopolizes all motifs
    chosen: List[Tuple[int, int, int]] = []
    pair_counts: Dict[Tuple[int, int], int] = {}
    for _, u, v, w in scored:
        if pair_counts.get((u, v), 0) >= 3 or pair_counts.get((v, w), 0) >= 3 or pair_counts.get((u, w), 0) >= 3:
            continue
        chosen.append((u, v, w))
        pair_counts[(u, v)] = pair_counts.get((u, v), 0) + 1
        pair_counts[(v, w)] = pair_counts.get((v, w), 0) + 1
        pair_counts[(u, w)] = pair_counts.get((u, w), 0) + 1
        if len(chosen) >= int(top_k):
            break
    return chosen


def extract_3cycle_affinity_and_vorticity(
    P_tilde_batch: np.ndarray,
    A_curl_batch: np.ndarray,
    cycles: Sequence[Tuple[int, int, int]],
    eps: float = 1e-9,
) -> np.ndarray:
    """
    For each 3-cycle `(u, v, w)`, extracts BOTH:
      1. Kolmogorov Thermodynamic Cycle Log-Affinity:
         `F_x(u, v, w) = log((P(v|u) * P(w|v) * P(u|w)) / (P(u|v) * P(v|w) * P(w|u)))`
         (exact `0.0` for any reversible / detailed-balanced Markov kernel!),
      2. Solenoidal 3-Cycle Curl Circulation:
         `Omega_x(u, v, w) = A_x^curl(u, v) + A_x^curl(v, w) + A_x^curl(w, u)`.
    Returns `(N, 2 * len(cycles))` float32 array.
    """
    N = P_tilde_batch.shape[0]
    M = len(cycles)
    if M == 0:
        return np.zeros((N, 0), dtype=np.float32)
    us = np.array([c[0] for c in cycles], dtype=np.int64)
    vs = np.array([c[1] for c in cycles], dtype=np.int64)
    ws = np.array([c[2] for c in cycles], dtype=np.int64)

    P_safe = np.maximum(P_tilde_batch, float(eps))
    lp_uv = np.log(P_safe[:, us, vs])
    lp_vw = np.log(P_safe[:, vs, ws])
    lp_wu = np.log(P_safe[:, ws, us])
    lp_vu = np.log(P_safe[:, vs, us])
    lp_wv = np.log(P_safe[:, ws, vs])
    lp_uw = np.log(P_safe[:, us, ws])

    aff = (lp_uv + lp_vw + lp_wu) - (lp_vu + lp_wv + lp_uw)
    vort = A_curl_batch[:, us, vs] + A_curl_batch[:, vs, ws] + A_curl_batch[:, ws, us]
    return np.hstack([aff, vort]).astype(np.float32)


class HodgeSectorGenerativeMarkov:
    """
    3-Sector Helmholtz–Hodge Generative Markov Classifier & Counterfactual Log-Partition Scorer.

    Decomposes the class-vs-background log-transition matrix `Theta^(c)(u, v) = log(P^(c)(v|u) / P_0(v|u))`
    under the exact unweighted complete-graph Helmholtz–Hodge projection (`G == 1 - I`):
      `Theta^(c) = Theta^(c)_sym + 0.5 * Theta^(c)_grad + 0.5 * Theta^(c)_curl`.
    By Hodge orthogonality, for ANY passage flux `J_x = S_x + 0.5 * A_x^grad + 0.5 * A_x^curl`:
      `<J_x, Theta^(c)>_F == <S_x, Theta^(c)_sym>_F + 0.25 * <A_x^grad, Theta^(c)_grad>_F + 0.25 * <A_x^curl, Theta^(c)_curl>_F`
    identically to `< 1e-13`!
    """

    def __init__(
        self,
        n_states: int,
        n_classes: int = 18,
        kappa1: float = 16.0,
        bg_prior: float = 1.5,
        length_alpha: float = 0.72,
    ) -> None:
        self.n_states = int(n_states)
        self.n_classes = int(n_classes)
        self.kappa1 = float(kappa1)
        self.bg_prior = float(bg_prior)
        self.length_alpha = float(length_alpha)
        self._g_unw_pinv = precompute_graph_laplacian_pinv(self.n_states, conductance=None)

    def fit_from_counts(
        self,
        n1_c: np.ndarray,
        state_c: np.ndarray,
        init_c: Optional[np.ndarray] = None,
    ) -> "HodgeSectorGenerativeMarkov":
        C, K, _ = n1_c.shape
        assert C == self.n_classes and K == self.n_states
        pi_0 = (state_c.sum(axis=0) + 0.5)
        self.pi_0_ = pi_0 / np.maximum(pi_0.sum(), 1e-12)

        n1_0 = n1_c.sum(axis=0)
        self.P0_ = (n1_0 + self.bg_prior * self.pi_0_[None, :]) / (
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior
        )
        self.Pc_ = (n1_c + self.kappa1 * self.P0_[None, :, :]) / (
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1
        )
        if init_c is not None:
            i0 = (init_c.sum(axis=0) + self.bg_prior * self.pi_0_)
            self.P0_init_ = i0 / np.maximum(i0.sum(), 1e-12)
            self.Pc_init_ = (init_c + 8.0 * self.P0_init_[None, :]) / (
                init_c.sum(axis=-1, keepdims=True) + 8.0
            )
            self.log_ratio_init_ = np.log(np.clip(self.Pc_init_, 1e-12, 1.0)) - np.log(
                np.clip(self.P0_init_[None, :], 1e-12, 1.0)
            )
        else:
            self.log_ratio_init_ = np.zeros((C, K), dtype=np.float64)

        eps = 1e-12
        self.Theta_c_ = np.log(np.clip(self.Pc_, eps, 1.0)) - np.log(np.clip(self.P0_[None, :, :], eps, 1.0))
        dec = decompose_flux_helmholtz_hodge(self.Theta_c_, precomputed_g_pinv=self._g_unw_pinv)
        self.Theta_sym_ = dec["S_sym"]            # (C, K, K)
        self.Theta_grad_ = dec["A_grad"]          # (C, K, K)
        self.Theta_curl_ = dec["A_curl"]          # (C, K, K)

        # Class thermodynamic stationary currents & affinities for irreversibility matching
        J_c = (state_c / np.maximum(state_c.sum(axis=1, keepdims=True), 1.0))[:, :, None] * self.Pc_
        self.F_affinity_c_ = np.log((J_c + 1e-9) / (np.swapaxes(J_c, -1, -2) + 1e-9))
        J_0 = self.pi_0_[:, None] * self.P0_
        self.F_affinity_0_ = np.log((J_0 + 1e-9) / (J_0.T + 1e-9))
        self.dF_affinity_ = self.F_affinity_c_ - self.F_affinity_0_[None, :, :]
        return self

    def score_hodge_sectors_from_flux(
        self,
        J_batch: np.ndarray,
        lengths_T: np.ndarray,
        first_states: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Returns exact 3-sector Hodge-decomposed Markov transition LLRs `(N, C)`:
          - `ll_sym`:  reversible traffic LLR `<S_x, Theta^(c)_sym>_F * scale_T`,
          - `ll_grad`: potential gradient drift LLR `0.25 * <A_x^grad, Theta^(c)_grad>_F * scale_T`,
          - `ll_curl`: solenoidal vorticity curl LLR `0.25 * <A_x^curl, Theta^(c)_curl>_F * scale_T`,
          - `ll_trans_total`: `ll_sym + ll_grad + ll_curl` (equals `<J_x, Theta^(c)>_F * scale_T` to `< 1e-13`!),
          - `ll_thermo_work`: `<A_x^curl, F^(c) - F^(0)>_F * scale_T` (pure Schnakenberg cycle-affinity work!).
        """
        dec_x = decompose_flux_helmholtz_hodge(J_batch, precomputed_g_pinv=self._g_unw_pinv)
        N = J_batch.shape[0]
        K2 = self.n_states * self.n_states
        Tm1 = np.maximum(np.asarray(lengths_T, dtype=np.float64) - 1.0, 0.0)
        denom = np.maximum(np.asarray(lengths_T, dtype=np.float64), 1.0) ** self.length_alpha
        scale = (Tm1 / denom)[:, None]  # (N, 1)

        S_f = dec_x["S_sym"].reshape(N, K2)
        Ag_f = dec_x["A_grad"].reshape(N, K2)
        Ac_f = dec_x["A_curl"].reshape(N, K2)
        J_f = J_batch.reshape(N, K2)

        ll_sym = (S_f @ self.Theta_sym_.reshape(self.n_classes, K2).T) * scale
        ll_grad = 0.25 * (Ag_f @ self.Theta_grad_.reshape(self.n_classes, K2).T) * scale
        ll_curl = 0.25 * (Ac_f @ self.Theta_curl_.reshape(self.n_classes, K2).T) * scale
        ll_tot = (J_f @ self.Theta_c_.reshape(self.n_classes, K2).T) * scale
        ll_work = 0.5 * (Ac_f @ self.dF_affinity_.reshape(self.n_classes, K2).T) * scale

        ll_init = np.zeros((N, self.n_classes), dtype=np.float64)
        if first_states is not None:
            fs = np.clip(np.asarray(first_states, dtype=np.int64), 0, self.n_states - 1)
            has_tok = np.asarray(lengths_T) >= 1
            ll_init[has_tok] = self.log_ratio_init_[:, fs[has_tok]].T / denom[has_tok, None]

        return {
            "ll_sym": ll_sym,
            "ll_grad": ll_grad,
            "ll_curl": ll_curl,
            "ll_trans_total": ll_tot,
            "ll_thermo_work": ll_work,
            "ll_init": ll_init,
        }

    def score_counterfactual_tilted_llr(
        self,
        N_out_batch: np.ndarray,
        ll_trans_standard: np.ndarray,
        Theta_scaffold_edges: np.ndarray,
        edge_u: np.ndarray,
        edge_v: np.ndarray,
        lengths_T: np.ndarray,
        beta_tilt: float = 0.65,
    ) -> np.ndarray:
        """
        Exponential-Family Counterfactual Prompt-Tilted Generative Markov LLR (`Pillar 2`):
          `P_{c | g}(v | u) = P^(c)(v | u) * exp(beta * Theta_scaffold(u, v)) / Z_{c, g}(u)`,
        where `Z_{c, g}(u) = sum_{v'} P^(c)(v' | u) * exp(beta * Theta_scaffold(u, v'))`.
        Notice the linear tilt `beta * sum N_i(u, v) Theta_scaffold(u, v)` cancels identically across all `c`,
        while the nonlinear log-partition normalizer `-sum_u N_i(u) * log(Z_{c, g}(u) / Z_{0, g}(u))`
        penalizes classes whose marginal kernel was artificially inflated by prompt-forced scaffolding!
        When `beta_tilt == 0` or `Theta_scaffold == 0`, returns `ll_trans_standard` with `0.0` diff!
        """
        if beta_tilt == 0.0 or Theta_scaffold_edges.shape[1] == 0:
            return ll_trans_standard.copy()

        N = N_out_batch.shape[0]
        K = self.n_states
        C = self.n_classes
        denom = np.maximum(np.asarray(lengths_T, dtype=np.float64), 1.0) ** self.length_alpha

        # Reconstruct sparse prompt-scaffold tilt `exp(beta * Theta_scaffold(u, v)) - 1` on active edges
        tilt_m1 = np.expm1(np.clip(float(beta_tilt) * Theta_scaffold_edges.astype(np.float64), -3.5, 3.5))  # (N, E)
        # Z_{c, g}(u) = 1 + sum_{e: u_e = u} P^(c)(v_e | u) * (exp(beta * Theta_e) - 1)
        Pc_edges = self.Pc_[:, edge_u, edge_v]  # (C, E)
        P0_edges = self.P0_[edge_u, edge_v]     # (E,)

        # Accumulate delta_Z0(n, u) and delta_Zc(n, c, u) cleanly in O(N * E + N * C * K)
        dZ0 = np.zeros((N, K), dtype=np.float64)
        w0 = tilt_m1 * P0_edges[None, :]  # (N, E)
        for idx_e in range(len(edge_u)):
            dZ0[:, edge_u[idx_e]] += w0[:, idx_e]
        log_Z0 = np.log(np.maximum(1.0 + dZ0, 1e-8))  # (N, K)

        corr = np.zeros((N, C), dtype=np.float64)
        # Group edges by source state `u` for fast vectorized BLAS evaluation
        by_u: Dict[int, List[int]] = defaultdict(list)
        for idx_e, u_val in enumerate(edge_u.tolist()):
            by_u[int(u_val)].append(idx_e)

        for u_val, e_cols in by_u.items():
            nu = N_out_batch[:, u_val]
            if not np.any(nu > 0):
                continue
            ec = np.asarray(e_cols, dtype=np.int64)
            # (N, |ec|) @ (|ec|, C) -> (N, C)
            dZc_u = tilt_m1[:, ec] @ Pc_edges[:, ec].T
            log_Zc_u = np.log(np.maximum(1.0 + dZc_u, 1e-8))
            corr -= (nu[:, None] * (log_Zc_u - log_Z0[:, u_val : u_val + 1])) / denom[:, None]

        return ll_trans_standard + corr


# =============================================================================
# 2. Pillar 2 — Counterfactual Path-Space Frisch–Waugh–Lovell (`Path-FWL`)
# =============================================================================


class _TaskScaffoldRidgePredictor:
    """
    Singleton-Safe Prompt-Scaffold Predictor (`m = 1` & Small-`m` Prior for `Path-FWL`).

    Regresses author-blind open-class domain/task cues `psi_task(x)` strictly onto the
    **multi-model training prompt-cluster mean** `Theta_bar_{prompt(i)}^{tr}` (where balanced
    18-model generator voice averages to zero!), tuning ridge regularization via inner
    prompt-grouped CV. Guarantees:
      1. `0` batch dependence on `m = 1` singletons (`Theta_hat_task(x_i)` is identical whether
         evaluated on `N = 1` interactive row or `N = 4,000` rows!),
      2. Mathematical orthogonality of training targets to generator identity on balanced prompts.
    """

    def __init__(self, max_tfidf_features: int = 8000, svd_rank: int = 44) -> None:
        self.max_tfidf_features = int(max_tfidf_features)
        self.svd_rank = int(svd_rank)
        self.is_fitted_: bool = False

    def _task_format_cues(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        F = np.zeros((n, 8), dtype=np.float64)
        for i, t in enumerate(texts):
            L_ch = max(len(t), 1)
            words = t.split()
            L_w = max(len(words), 1)
            F[i, 0] = math.log1p(L_w)
            F[i, 1] = float(t.count("?")) / float(L_w)
            F[i, 2] = float(t.count("```") + t.count("`")) / float(L_w)
            F[i, 3] = float(len(re.findall(r"\b\d+(?:\.\d+)?\b", t))) / float(L_w)
            F[i, 4] = float(len(re.findall(r"(?:^|\n)\s*(?:[-*•+]|\d+[.)])\s+", t))) / float(L_w)
            F[i, 5] = float(t.count("\n")) / float(L_w)
            F[i, 6] = float(sum(1 for c in t if c in "=<>+*/^")) / float(L_ch)
            F[i, 7] = 1.0
        return F

    def _build_psi(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        clean = sanitize_texts(texts)
        fmt = self._task_format_cues(clean)
        if fit:
            self.fmt_mu_ = np.mean(fmt[:, :7], axis=0, keepdims=True)
            self.fmt_sd_ = np.maximum(np.std(fmt[:, :7], axis=0, keepdims=True), 1e-4)
            self.vec_ = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
                min_df=2 if len(clean) >= 20 else 1,
                max_df=0.85 if len(clean) >= 20 else 1.0,
                max_features=self.max_tfidf_features,
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]{2,}\b",
                dtype=np.float32,
            )
            try:
                X_tf = self.vec_.fit_transform(clean)
            except ValueError:
                X_tf = sparse.csr_matrix((len(clean), 0), dtype=np.float32)

            if X_tf.shape[1] >= 4 and len(clean) >= 6:
                # Fast Gram eigendecomposition on (N_tr, N_tr) when N_tr <= 2500 (< 15 ms, exact SVD!)
                K_gram = (X_tf @ X_tf.T).toarray().astype(np.float64)
                ev, U = eigh(K_gram)
                r_eff = min(self.svd_rank, X_tf.shape[0] - 1, X_tf.shape[1])
                ord_e = np.argsort(ev)[::-1][:r_eff]
                ev_top = np.maximum(ev[ord_e], 1e-7)
                # Right singular vectors V = X^T U Sigma^{-1}
                V = (X_tf.T @ U[:, ord_e]) / np.sqrt(ev_top)[None, :]
                self.V_svd_ = V.astype(np.float32)
                Z_top = (U[:, ord_e] * np.sqrt(ev_top)[None, :])
            else:
                self.V_svd_ = None
                Z_top = np.zeros((len(clean), 0), dtype=np.float64)
        else:
            if self.V_svd_ is not None:
                X_tf = self.vec_.transform(clean)
                Z_top = (X_tf @ self.V_svd_).astype(np.float64)
            else:
                Z_top = np.zeros((len(clean), 0), dtype=np.float64)

        fmt_n = np.hstack([np.clip((fmt[:, :7] - self.fmt_mu_) / self.fmt_sd_, -5.0, 5.0), fmt[:, 7:8]])
        return np.hstack([Z_top, fmt_n])

    def fit_and_oof(
        self,
        texts_tr: Sequence[str],
        Y_tr: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        precomputed_psi_tr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Fits multi-output Ridge predictor `psi_task(x_i) -> Y_bar_{prompt(i)}^{tr}` strictly on
        training data and returns leak-free inner-OOF predicted prompt scaffold `Y_hat_oof` `(N_tr, D)`.
        """
        n, D = Y_tr.shape
        Psi = precomputed_psi_tr if precomputed_psi_tr is not None else self._build_psi(texts_tr, fit=True)
        P_dim = Psi.shape[1]

        # Build prompt-centroid targets (averaging out generator voice across each training prompt!)
        Y_prompt_target = np.zeros_like(Y_tr, dtype=np.float64)
        multi_rows = np.zeros(n, dtype=bool)
        for g in groups_tr:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                Y_prompt_target[ii] = np.mean(Y_tr[ii], axis=0, keepdims=True)
                multi_rows[ii] = True
            elif len(ii) == 1:
                Y_prompt_target[ii] = Y_tr[ii]

        fit_mask = multi_rows if int(np.sum(multi_rows)) >= 12 else np.ones(n, dtype=bool)
        pids = np.asarray(prompt_ids_tr, dtype=object)
        u_pids = np.unique(pids[fit_mask])

        reg_eye = np.eye(P_dim, dtype=np.float64)
        reg_eye[-1, -1] = 1e-4  # unpenalized intercept

        best_alpha = 25.0
        best_Shrink = 0.55
        oof_pred = np.zeros((n, D), dtype=np.float64)

        if len(u_pids) >= 3:
            k_sp = min(5, len(u_pids))
            folds = list(GroupKFold(n_splits=k_sp).split(np.zeros(n), np.zeros(n), groups=pids))
            best_mse = float("inf")
            base_mse = float(np.mean(Y_prompt_target[fit_mask] ** 2))
            for alpha_c in (8.0, 25.0, 75.0, 200.0):
                cand_oof = np.zeros((n, D), dtype=np.float64)
                for itr, iva in folds:
                    im = itr[fit_mask[itr]]
                    if len(im) < 4:
                        continue
                    G = Psi[im].T @ Psi[im] + alpha_c * reg_eye
                    W = solve(G, Psi[im].T @ Y_prompt_target[im], assume_a="pos")
                    cand_oof[iva] = Psi[iva] @ W
                mse_c = float(np.mean((Y_prompt_target[fit_mask] - cand_oof[fit_mask]) ** 2))
                if mse_c < best_mse:
                    best_mse = mse_c
                    best_alpha = alpha_c
                    oof_pred = cand_oof
            # Analytical Wiener / James-Stein attenuation gamma_1 >= 0 so noisy ridge never inflates variance!
            num = float(np.sum(oof_pred[fit_mask] * Y_prompt_target[fit_mask]))
            den = max(float(np.sum(oof_pred[fit_mask] ** 2)), 1e-8)
            best_Shrink = float(np.clip(num / den, 0.0, 0.85)) if best_mse < base_mse else 0.0
        else:
            best_Shrink = 0.0

        im_all = np.where(fit_mask)[0]
        G_all = Psi[im_all].T @ Psi[im_all] + best_alpha * reg_eye
        self.W_ridge_ = solve(G_all, Psi[im_all].T @ Y_prompt_target[im_all], assume_a="pos")
        self.gamma_1_ = best_Shrink
        self.ridge_alpha_ = best_alpha
        self.is_fitted_ = True
        return (self.gamma_1_ * oof_pred).astype(np.float64)

    def predict(self, texts_ev: Sequence[str], precomputed_psi_ev: Optional[np.ndarray] = None) -> np.ndarray:
        """Predicts `gamma_1 * Theta_hat_task(x_i)` independently per passage (`0` batch dependence!)."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit_and_oof before predict.")
        Psi = precomputed_psi_ev if precomputed_psi_ev is not None else self._build_psi(texts_ev, fit=False)
        return (self.gamma_1_ * (Psi @ self.W_ridge_)).astype(np.float64)


class CounterfactualPathFWLGraphExtractor:
    """
    Unified Pillar 1 + Pillar 2 Extractor for a single Higher-Order State Graph (`K` states):
      - Extracts empirical flux `J_x`, Helmholtz–Hodge sectors (`S_x`, `phi_x`, `A_x^grad`, `A_x^curl`),
        Stochastic EPR `Sigma_dot_x`, curl ratio, temporal progression potential drop, and top 3-cycle
        thermodynamic affinities `oint log(P_fwd / P_rev)`.
      - Maps transitions into canonical exponential-family log-transition potential space:
          `Theta_i(u, v) = log((P_tilde_i(v | u) + alpha * P_0(v | u)) / ((1 + alpha) * P_0(v | u)))`
        plus solenoidal vorticity curl space `A_i^curl(u, v)`.
      - Applies Empirical-Bayes Counterfactual `Path-FWL` across both `m >= 2` inferred clusters
        (`lambda_m = (m - 1) / ((m - 1) + tau_fwl)`) AND `m = 1` singletons (`Theta_hat_task(x_i)`),
        while scoring 3-sector Hodge-Parseval + Counterfactual Log-Partition-Tilted Generative Markov LLRs!
    """

    def __init__(
        self,
        name: str,
        n_states: int,
        n_classes: int = 18,
        top_directed_edges: int = 180,
        top_curl_pairs: int = 96,
        top_3cycles: int = 16,
        alpha_potential: float = 0.35,
        kappa_row_eb: float = 2.5,
        beta_tilt: float = 0.55,
    ) -> None:
        self.name = str(name)
        self.n_states = int(n_states)
        self.n_classes = int(n_classes)
        self.top_directed_edges = int(top_directed_edges)
        self.top_curl_pairs = int(top_curl_pairs)
        self.top_3cycles = int(top_3cycles)
        self.alpha_potential = float(alpha_potential)
        self.kappa_row_eb = float(kappa_row_eb)
        self.beta_tilt = float(beta_tilt)
        self.gen_hodge_ = HodgeSectorGenerativeMarkov(n_states=self.n_states, n_classes=self.n_classes)
        self.task_ridge_ = _TaskScaffoldRidgePredictor()

    def _accumulate_class_counts(
        self,
        seqs: Sequence[np.ndarray],
        y_int: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        C, K = self.n_classes, self.n_states
        n1_c = np.zeros((C, K, K), dtype=np.float64)
        state_c = np.zeros((C, K), dtype=np.float64)
        init_c = np.zeros((C, K), dtype=np.float64)
        K2 = K * K
        for seq, c in zip(seqs, y_int):
            st = np.asarray(seq, dtype=np.int64)
            if len(st) > 0 and (st.min() < 0 or st.max() >= K):
                st = st[(st >= 0) & (st < K)]
            T = len(st)
            if T == 0:
                continue
            c_i = int(c)
            init_c[c_i, st[0]] += 1.0
            state_c[c_i] += np.bincount(st, minlength=K)
            if T >= 2:
                n1_c[c_i] += np.bincount(st[:-1] * K + st[1:], minlength=K2).reshape(K, K)
        return n1_c, state_c, init_c

    def _extract_raw_potentials_and_thermo(
        self,
        seqs: Sequence[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts `(Theta_edges, Curl_pairs, Thermo_scalars, J_batch, lengths_T)` for `N` state sequences:
          - `Theta_edges`: `(N, E_dir)` canonical exponential-family log-transition potentials
          - `Curl_pairs`:  `(N, E_curl)` conductance-Hodge solenoidal vorticity curl coordinates
          - `Thermo_scalars`: `(N, 10 + 2*M_cyc + K_pot)` EPR, curl ratio, rev-KL, temporal drift, 3-cycle affinities
        """
        N = len(seqs)
        K = self.n_states
        J_batch = np.zeros((N, K, K), dtype=np.float64)
        N_out_batch = np.zeros((N, K), dtype=np.float64)
        P_tilde_batch = np.broadcast_to(self.P0_[None, :, :], (N, K, K)).copy()
        lengths_T = np.zeros(N, dtype=np.int64)
        first_states = np.zeros(N, dtype=np.int64)
        time_arrival_corr = np.zeros(N, dtype=np.float64)
        early_late_epr_diff = np.zeros(N, dtype=np.float64)

        kap = self.kappa_row_eb
        P0 = self.P0_
        K2 = K * K

        for i, seq in enumerate(seqs):
            st = np.asarray(seq, dtype=np.int64)
            if len(st) > 0 and (st.min() < 0 or st.max() >= K):
                st = st[(st >= 0) & (st < K)]
            T = len(st)
            lengths_T[i] = T
            if T >= 1:
                first_states[i] = int(st[0])
            if T >= 2:
                cnt = np.bincount(st[:-1] * K + st[1:], minlength=K2).astype(np.float64).reshape(K, K)
                nout = np.sum(cnt, axis=1)
                N_out_batch[i] = nout
                J_batch[i] = cnt / float(T - 1)
                vis = nout > 0
                if np.any(vis):
                    P_tilde_batch[i, vis] = (cnt[vis] + kap * P0[vis]) / (nout[vis, None] + kap)

                # Normalized state appearance time tau_t in [0, 1] -> source-to-sink temporal progression
                tau_t = np.arange(T, dtype=np.float64) / float(T - 1)
                st_time_sum = np.bincount(st, weights=tau_t, minlength=K)
                st_cnt = np.bincount(st, minlength=K)
                v_st = st_cnt > 0
                if int(np.sum(v_st)) >= 2:
                    mean_tau_u = st_time_sum[v_st] / st_cnt[v_st]
                    ref_u = self.corpus_state_mean_time_[v_st]
                    time_arrival_corr[i] = float(np.dot(mean_tau_u - 0.5, ref_u - 0.5))

                if T >= 8:
                    mid = T // 2
                    J_e = np.bincount(st[:mid] * K + st[1 : mid + 1], minlength=K2).astype(np.float64).reshape(K, K) / float(mid)
                    J_l = np.bincount(st[mid:-1] * K + st[mid + 1 :], minlength=K2).astype(np.float64).reshape(K, K) / float(T - 1 - mid)
                    early_late_epr_diff[i] = float(compute_stochastic_epr(J_l) - compute_stochastic_epr(J_e))

        # Exact Helmholtz-Hodge decompositions (both unweighted complete-graph & corpus-conductance weighted!)
        dec_unw = decompose_flux_helmholtz_hodge(J_batch, precomputed_g_pinv=self._g_unw_pinv_)
        dec_cond = decompose_flux_helmholtz_hodge(J_batch, precomputed_g_pinv=self._g_cond_pinv_)

        # Canonical Exponential-Family Log-Transition Potential:
        # Theta_i(u, v) = log((P_tilde_i(v | u) + alpha * P_0(v | u)) / ((1 + alpha) * P_0(v | u)))
        alp = self.alpha_potential
        P0_e = np.maximum(P0[self.edge_u_, self.edge_v_], 1e-12)[None, :]
        Pt_e = P_tilde_batch[:, self.edge_u_, self.edge_v_]
        Theta_edges = np.log((Pt_e + alp * P0_e) / ((1.0 + alp) * P0_e))

        # Solenoidal Vorticity Curl coordinates (scaled by sqrt(corpus conductance) for variance stabilization)
        A_curl_cond = dec_cond["A_curl"]
        Curl_pairs = A_curl_cond[:, self.curl_u_, self.curl_v_] / np.sqrt(
            np.maximum(self.G_cond_[self.curl_u_, self.curl_v_], 1e-6)
        )[None, :]

        # Stochastic Thermodynamic Scalars + 3-Cycle Kolmogorov Affinities
        epr_all = np.asarray(compute_stochastic_epr(J_batch), dtype=np.float64)
        epr_sym_smoothed = np.asarray(
            compute_stochastic_epr(0.85 * J_batch + 0.15 * self.J0_[None, :, :]), dtype=np.float64
        )
        G_inv = 1.0 / np.maximum(self.G_cond_ + np.eye(K), 1e-6)
        np.fill_diagonal(G_inv, 0.0)
        norm2_anti = 0.5 * np.sum((dec_cond["A_anti"] ** 2) * G_inv[None, :, :], axis=(-2, -1))
        norm2_grad = 0.5 * np.sum((dec_cond["A_grad"] ** 2) * G_inv[None, :, :], axis=(-2, -1))
        norm2_curl = 0.5 * np.sum((A_curl_cond ** 2) * G_inv[None, :, :], axis=(-2, -1))
        curl_ratio = norm2_curl / np.maximum(norm2_anti, 1e-12)
        grad_ratio = norm2_grad / np.maximum(norm2_anti, 1e-12)

        # Forward-vs-Reverse smoothed KL & symmetric traffic entropy
        J_sm = 0.90 * J_batch + 0.10 * self.J0_[None, :, :]
        J_sm_t = np.swapaxes(J_sm, -1, -2)
        kl_fwd_rev = np.sum(J_sm * np.log((J_sm + 1e-9) / (J_sm_t + 1e-9)), axis=(-2, -1))
        S_sm = np.maximum(0.5 * (J_sm + J_sm_t), 1e-12)
        sym_entropy = -np.sum(S_sm * np.log(S_sm), axis=(-2, -1))
        pot_drop = np.max(dec_cond["phi"], axis=1) - np.min(dec_cond["phi"], axis=1)

        cyc_feats = extract_3cycle_affinity_and_vorticity(P_tilde_batch, dec_unw["A_curl"], self.cycles_3_)
        scalars = np.column_stack([
            np.log1p(10.0 * epr_all),
            np.log1p(10.0 * epr_sym_smoothed),
            np.sqrt(np.maximum(norm2_curl, 0.0)),
            np.sqrt(np.maximum(norm2_grad, 0.0)),
            curl_ratio,
            grad_ratio,
            np.log1p(np.maximum(kl_fwd_rev, 0.0)),
            sym_entropy,
            time_arrival_corr,
            early_late_epr_diff,
            pot_drop,
        ])
        thermo_mat = np.hstack([scalars, cyc_feats.astype(np.float64)])
        return Theta_edges, Curl_pairs, thermo_mat, J_batch, N_out_batch, lengths_T, first_states

    def _compute_eb_fwl_residuals(
        self,
        Y_raw: np.ndarray,
        Y_task_pred: np.ndarray,
        groups: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes unified Counterfactual `Path-FWL` representations:
          - `Y_abs_cf = Y_raw - Y_task_pred`: strictly passage-independent singleton-safe counterfactual residual!
          - `Y_scaffold`: `(1 - lambda_m) * Y_task_pred + lambda_m * Y_bar_{g \\ i}` (`lambda_1 == 0.0` on singletons!)
          - `Y_ctx_fwl`: `Y_raw - Y_scaffold` on `m >= 2` clusters, and `0.0` on `m == 1` singletons!
        """
        Y_abs_cf = Y_raw - Y_task_pred
        Y_scaffold = Y_task_pred.copy()
        Y_ctx_fwl = np.zeros_like(Y_raw, dtype=np.float64)
        tau = self.tau_fwl_  # (1, D)

        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            m = len(ii)
            if m <= 1:
                continue
            g_sum = np.sum(Y_raw[ii], axis=0, keepdims=True)
            loo_mean = (g_sum - Y_raw[ii]) / float(m - 1)
            lam_m = float(m - 1) / (float(m - 1) + tau)  # (1, D) in (0, 1)
            scaf_g = (1.0 - lam_m) * Y_task_pred[ii] + lam_m * loo_mean
            Y_scaffold[ii] = scaf_g
            # Bessel variance-stabilized contextual residual
            bessel = math.sqrt(float(m - 1) / float(m))
            Y_ctx_fwl[ii] = (Y_raw[ii] - scaf_g) * bessel

        return Y_abs_cf, Y_ctx_fwl, Y_scaffold

    def fit_and_extract_train(
        self,
        texts_tr: Sequence[str],
        seqs_tr: Sequence[np.ndarray],
        y_tr: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        precomputed_psi_tr: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Fits Pillar 1 + Pillar 2 strictly on `tr` fold, returning leak-free inner-OOF generative
        3-sector Hodge + Counterfactual tilted LLRs and dual-stream `Path-FWL` representations.
        """
        K, C = self.n_states, self.n_classes
        y_arr = np.asarray(y_tr, dtype=np.int64)
        n = len(seqs_tr)

        n1_c, state_c, init_c = self._accumulate_class_counts(seqs_tr, y_arr)
        self.gen_hodge_.fit_from_counts(n1_c, state_c, init_c)
        self.P0_ = self.gen_hodge_.P0_
        self.J0_ = self.gen_hodge_.pi_0_[:, None] * self.P0_

        # Reference corpus normalized state arrival time profile (strictly unsupervised on seqs_tr!)
        t_sum = np.zeros(K, dtype=np.float64)
        t_cnt = np.zeros(K, dtype=np.float64)
        for seq in seqs_tr:
            st = np.asarray(seq, dtype=np.int64)
            st = st[(st >= 0) & (st < K)]
            if len(st) >= 2:
                tt = np.linspace(0.0, 1.0, len(st), dtype=np.float64)
                t_sum += np.bincount(st, weights=tt, minlength=K)
                t_cnt += np.bincount(st, minlength=K)
        self.corpus_state_mean_time_ = np.where(t_cnt > 0, t_sum / np.maximum(t_cnt, 1.0), 0.5)

        # Graph Laplacians (unweighted complete-graph + corpus traffic conductance)
        S0 = 0.5 * (self.J0_ + self.J0_.T)
        med_s0 = max(float(np.median(S0[S0 > 0])) if np.any(S0 > 0) else 1e-4, 1e-5)
        G_cond = S0 + 0.25 * med_s0 * (1.0 - np.eye(K))
        self.G_cond_ = G_cond
        self._g_unw_pinv_ = precompute_graph_laplacian_pinv(K, conductance=None)
        self._g_cond_pinv_ = precompute_graph_laplacian_pinv(K, conductance=G_cond)

        # Unsupervised active edge & 3-cycle support selection strictly on `tr` corpus counts
        n1_tot = n1_c.sum(axis=0)
        flat_ord = np.argsort(-n1_tot.ravel())
        e_keep = flat_ord[: min(self.top_directed_edges, K * K)]
        e_keep = e_keep[n1_tot.ravel()[e_keep] > 0]
        if len(e_keep) == 0:
            e_keep = np.arange(min(K * K, 16), dtype=np.int64)
        self.edge_u_ = (e_keep // K).astype(np.int64)
        self.edge_v_ = (e_keep % K).astype(np.int64)

        sym_tot = n1_tot + n1_tot.T
        uu, vv = np.triu_indices(K, k=1)
        if len(uu) > 0:
            ord_c = np.argsort(-sym_tot[uu, vv])[: min(self.top_curl_pairs, len(uu))]
            self.curl_u_ = uu[ord_c].astype(np.int64)
            self.curl_v_ = vv[ord_c].astype(np.int64)
        else:
            self.curl_u_ = np.zeros(0, dtype=np.int64)
            self.curl_v_ = np.zeros(0, dtype=np.int64)

        self.cycles_3_ = select_top_3cycles_unsupervised(self.J0_, top_k=self.top_3cycles)

        Theta_tr, Curl_tr, Thermo_tr, J_tr, Nout_tr, len_tr, fs_tr = self._extract_raw_potentials_and_thermo(seqs_tr)
        Y_joint_tr = np.hstack([Theta_tr, Curl_tr, Thermo_tr])
        self.dim_theta_ = Theta_tr.shape[1]
        self.dim_curl_ = Curl_tr.shape[1]

        # Estimate ANOVA prompt vs within-prompt variance ratio `tau_fwl = sigma_voice^2 / sigma_prompt^2` strictly on `tr`
        within_sq = np.zeros(Y_joint_tr.shape[1], dtype=np.float64)
        n_dof_w = 0.0
        p_means: List[np.ndarray] = []
        p_sizes: List[float] = []
        grand_mu = np.mean(Y_joint_tr, axis=0)
        for g in groups_tr:
            ii = np.asarray(g, dtype=np.int64)
            m = len(ii)
            if m >= 2:
                gm = np.mean(Y_joint_tr[ii], axis=0)
                within_sq += np.sum((Y_joint_tr[ii] - gm[None, :]) ** 2, axis=0)
                n_dof_w += float(m - 1)
                p_means.append(gm - grand_mu)
                p_sizes.append(float(m))
        var_w = within_sq / max(n_dof_w, 1.0)
        if len(p_means) >= 2:
            Pm = np.vstack(p_means)
            ms = np.asarray(p_sizes, dtype=np.float64)
            raw_between = np.sum((Pm ** 2) * ms[:, None], axis=0) / max(float(np.sum(ms)), 1.0)
            mean_inv_m = float(np.mean(1.0 / ms))
            var_p = np.maximum(raw_between - mean_inv_m * var_w, 0.05 * var_w + 1e-6)
        else:
            var_p = np.maximum(0.5 * var_w, 1e-5)
        self.tau_fwl_ = np.clip((var_w / np.maximum(var_p, 1e-6))[None, :], 0.35, 8.0)

        # Fit singleton-safe Counterfactual Task-Scaffold Ridge predictor with leak-free inner OOF
        Y_task_oof = self.task_ridge_.fit_and_oof(
            texts_tr, Y_joint_tr, groups_tr, prompt_ids_tr, precomputed_psi_tr=precomputed_psi_tr
        )
        Y_abs_cf, Y_ctx_fwl, Y_scaffold = self._compute_eb_fwl_residuals(Y_joint_tr, Y_task_oof, groups_tr)
        Theta_scaf_tr = Y_scaffold[:, : self.dim_theta_]

        # Leak-free inner prompt-disjoint OOF for 3-sector Hodge + Counterfactual tilted generative LLRs!
        pids = np.asarray(prompt_ids_tr, dtype=object)
        u_pids = np.unique(pids)
        oof_sym = np.zeros((n, C), dtype=np.float64)
        oof_grad = np.zeros((n, C), dtype=np.float64)
        oof_curl = np.zeros((n, C), dtype=np.float64)
        oof_work = np.zeros((n, C), dtype=np.float64)
        oof_init = np.zeros((n, C), dtype=np.float64)
        oof_cf_trans = np.zeros((n, C), dtype=np.float64)

        if len(u_pids) >= 3 and n >= 2 * C:
            k_sp = min(5, len(u_pids))
            for _, iva in GroupKFold(n_splits=k_sp).split(np.zeros(n), y_arr, groups=pids):
                f_n1, f_st, f_in = self._accumulate_class_counts([seqs_tr[int(i)] for i in iva], y_arr[iva])
                sub_gen = HodgeSectorGenerativeMarkov(
                    n_states=self.n_states,
                    n_classes=self.n_classes,
                    kappa1=self.gen_hodge_.kappa1,
                    bg_prior=self.gen_hodge_.bg_prior,
                    length_alpha=self.gen_hodge_.length_alpha,
                ).fit_from_counts(n1_c - f_n1, state_c - f_st, init_c - f_in)
                sec = sub_gen.score_hodge_sectors_from_flux(J_tr[iva], len_tr[iva], fs_tr[iva])
                oof_sym[iva] = sec["ll_sym"]
                oof_grad[iva] = sec["ll_grad"]
                oof_curl[iva] = sec["ll_curl"]
                oof_work[iva] = sec["ll_thermo_work"]
                oof_init[iva] = sec["ll_init"]
                oof_cf_trans[iva] = sub_gen.score_counterfactual_tilted_llr(
                    Nout_tr[iva], sec["ll_trans_total"], Theta_scaf_tr[iva],
                    self.edge_u_, self.edge_v_, len_tr[iva], beta_tilt=self.beta_tilt,
                )
        else:
            sec = self.gen_hodge_.score_hodge_sectors_from_flux(J_tr, len_tr, fs_tr)
            oof_sym, oof_grad, oof_curl = sec["ll_sym"], sec["ll_grad"], sec["ll_curl"]
            oof_work, oof_init = sec["ll_thermo_work"], sec["ll_init"]
            oof_cf_trans = self.gen_hodge_.score_counterfactual_tilted_llr(
                Nout_tr, sec["ll_trans_total"], Theta_scaf_tr,
                self.edge_u_, self.edge_v_, len_tr, beta_tilt=self.beta_tilt,
            )

        # Calibrate sector weights `(w_sym, w_grad, w_curl, w_cf_delta, w_init)` strictly on inner OOF!
        cf_delta_oof = oof_cf_trans - (oof_sym + oof_grad + oof_curl)
        streams_5 = [
            oof_sym - np.mean(oof_sym, axis=1, keepdims=True),
            oof_grad - np.mean(oof_grad, axis=1, keepdims=True),
            oof_curl - np.mean(oof_curl, axis=1, keepdims=True),
            cf_delta_oof - np.mean(cf_delta_oof, axis=1, keepdims=True),
            oof_init - np.mean(oof_init, axis=1, keepdims=True),
        ]
        idx_n = np.arange(n)

        def _sector_nll(w_vec: np.ndarray) -> float:
            S_mix = (
                w_vec[0] * streams_5[0]
                + w_vec[1] * streams_5[1]
                + w_vec[2] * streams_5[2]
                + w_vec[3] * streams_5[3]
                + w_vec[4] * streams_5[4]
            )
            lp = log_softmax(S_mix, axis=1)
            return -float(np.mean(lp[idx_n, y_arr])) + 0.015 * float(np.sum((w_vec - np.array([1.0, 1.0, 1.0, 0.5, 0.5])) ** 2))

        res_w = minimize(
            _sector_nll,
            np.array([1.2, 1.0, 1.4, 0.8, 0.6], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.05, 6.0), (0.0, 6.0), (0.05, 8.0), (0.0, 4.0), (0.0, 3.0)],
            options={"maxiter": 80},
        )
        self.sector_weights_ = res_w.x.astype(np.float64)

        ll_std_oof = (streams_5[0] + streams_5[1] + streams_5[2] + 0.5 * streams_5[4])
        ll_hodge_cf_oof = sum(float(self.sector_weights_[k]) * streams_5[k] for k in range(5))

        return {
            "Theta_raw": Theta_tr.astype(np.float32),
            "Curl_raw": Curl_tr.astype(np.float32),
            "Thermo_raw": Thermo_tr.astype(np.float32),
            "X_abs_raw": Y_joint_tr.astype(np.float32),
            "X_abs_cf": Y_abs_cf.astype(np.float32),
            "X_ctx_fwl": Y_ctx_fwl.astype(np.float32),
            "Curl_fwl": Y_ctx_fwl[:, self.dim_theta_ : self.dim_theta_ + self.dim_curl_].astype(np.float32),
            "ll_standard_oof": ll_std_oof.astype(np.float32),
            "ll_hodge_only_oof": (
                self.sector_weights_[0] * streams_5[0]
                + self.sector_weights_[1] * streams_5[1]
                + self.sector_weights_[2] * streams_5[2]
                + self.sector_weights_[4] * streams_5[4]
            ).astype(np.float32),
            "ll_hodge_path_fwl_oof": ll_hodge_cf_oof.astype(np.float32),
        }

    def precompute_passage_pack(
        self,
        texts_ev: Sequence[str],
        seqs_ev: Sequence[np.ndarray],
        precomputed_psi_ev: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Precomputes 100% single-passage (`0` `groups_ev` dependence!) potentials, Hodge curls,
        thermodynamic scalars, task-ridge predictions, and 3-sector Hodge generative LLRs ONCE
        for an evaluation split so multiple sub-sampled group layouts can be scored in `< 1 ms`!
        """
        Theta_ev, Curl_ev, Thermo_ev, J_ev, Nout_ev, len_ev, fs_ev = self._extract_raw_potentials_and_thermo(seqs_ev)
        Y_joint_ev = np.hstack([Theta_ev, Curl_ev, Thermo_ev])
        Y_task_ev = self.task_ridge_.predict(texts_ev, precomputed_psi_ev=precomputed_psi_ev)
        sec = self.gen_hodge_.score_hodge_sectors_from_flux(J_ev, len_ev, fs_ev)
        return {
            "Theta_raw": Theta_ev,
            "Curl_raw": Curl_ev,
            "Thermo_raw": Thermo_ev,
            "Y_joint": Y_joint_ev,
            "Y_task": Y_task_ev,
            "Nout": Nout_ev,
            "len_T": len_ev,
            "ll_sym": sec["ll_sym"],
            "ll_grad": sec["ll_grad"],
            "ll_curl": sec["ll_curl"],
            "ll_trans_total": sec["ll_trans_total"],
            "ll_init": sec["ll_init"],
        }

    def transform_from_passage_pack(
        self,
        pack: Dict[str, np.ndarray],
        groups_ev: Sequence[Sequence[int]],
        sub_idx: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Exact fast group-FWL & counterfactual log-partition scoring from precomputed passage pack."""
        sl = slice(None) if sub_idx is None else np.asarray(sub_idx, dtype=np.int64)
        Theta_ev = pack["Theta_raw"][sl]
        Curl_ev = pack["Curl_raw"][sl]
        Thermo_ev = pack["Thermo_raw"][sl]
        Y_joint_ev = pack["Y_joint"][sl]
        Y_task_ev = pack["Y_task"][sl]
        Nout_ev = pack["Nout"][sl]
        len_ev = pack["len_T"][sl]
        ll_sym = pack["ll_sym"][sl]
        ll_grad = pack["ll_grad"][sl]
        ll_curl = pack["ll_curl"][sl]
        ll_tot = pack["ll_trans_total"][sl]
        ll_init = pack["ll_init"][sl]

        Y_abs_cf, Y_ctx_fwl, Y_scaffold = self._compute_eb_fwl_residuals(Y_joint_ev, Y_task_ev, groups_ev)
        Theta_scaf_ev = Y_scaffold[:, : self.dim_theta_]
        cf_trans = self.gen_hodge_.score_counterfactual_tilted_llr(
            Nout_ev, ll_tot, Theta_scaf_ev,
            self.edge_u_, self.edge_v_, len_ev, beta_tilt=self.beta_tilt,
        )
        cf_delta = cf_trans - ll_tot
        st_5 = [
            ll_sym - np.mean(ll_sym, axis=1, keepdims=True),
            ll_grad - np.mean(ll_grad, axis=1, keepdims=True),
            ll_curl - np.mean(ll_curl, axis=1, keepdims=True),
            cf_delta - np.mean(cf_delta, axis=1, keepdims=True),
            ll_init - np.mean(ll_init, axis=1, keepdims=True),
        ]
        w = self.sector_weights_
        ll_std = st_5[0] + st_5[1] + st_5[2] + 0.5 * st_5[4]
        ll_hodge_only = w[0] * st_5[0] + w[1] * st_5[1] + w[2] * st_5[2] + w[4] * st_5[4]
        ll_hodge_cf = sum(float(w[k]) * st_5[k] for k in range(5))

        return {
            "Theta_raw": Theta_ev.astype(np.float32),
            "Curl_raw": Curl_ev.astype(np.float32),
            "Thermo_raw": Thermo_ev.astype(np.float32),
            "X_abs_raw": Y_joint_ev.astype(np.float32),
            "X_abs_cf": Y_abs_cf.astype(np.float32),
            "X_ctx_fwl": Y_ctx_fwl.astype(np.float32),
            "Curl_fwl": Y_ctx_fwl[:, self.dim_theta_ : self.dim_theta_ + self.dim_curl_].astype(np.float32),
            "ll_standard": ll_std.astype(np.float32),
            "ll_hodge_only": ll_hodge_only.astype(np.float32),
            "ll_hodge_path_fwl": ll_hodge_cf.astype(np.float32),
        }

    def transform(
        self,
        texts_ev: Sequence[str],
        seqs_ev: Sequence[np.ndarray],
        groups_ev: Sequence[Sequence[int]],
        precomputed_psi_ev: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Extracts Pillar 1 + Pillar 2 features & generative LLRs on unseen texts (`0` labels, `0` `prompt_id`)."""
        pack = self.precompute_passage_pack(texts_ev, seqs_ev, precomputed_psi_ev=precomputed_psi_ev)
        return self.transform_from_passage_pack(pack, groups_ev, sub_idx=None)


# =============================================================================
# 3. Pillar 3 — Synchronized Cross-Passage Twin-Trajectory Coupling
#    (`Normalized-Time Wasserstein / Soft-DTW Edge Potentials`)
# =============================================================================

# Map 12 rhetorical moves -> 8 compact trajectory channels
_RHET12_TO_8 = np.array([0, 1, 1, 6, 5, 3, 2, 4, 1, 5, 4, 7], dtype=np.int64)
N_TRAJ_CHANNELS: int = 23  # 9 macro word-ontology + 8 rhetorical moves + 6 subword/entropy/irreversibility


def _resample_categorical_sequence_fractional(
    seq: np.ndarray,
    n_categories: int,
    n_bins: int,
) -> np.ndarray:
    """
    Exact fractional-overlap piecewise-constant integration of a discrete sequence `s_{0..T-1}`
    onto `B = n_bins` normalized time intervals `[b/B, (b+1)/B]`.
    Guarantees every row of the returned `(B, n_categories)` matrix sums to `1.0` for ANY `T >= 1`
    (even when `T < B`, e.g. `T = 1` single-word snippet -> zero empty bins, zero `NaN`s!).
    """
    B = int(n_bins)
    C_dim = int(n_categories)
    st = np.asarray(seq, dtype=np.int64)
    st = st[(st >= 0) & (st < C_dim)]
    T = len(st)
    out = np.zeros((B, C_dim), dtype=np.float64)
    if T == 0:
        out[:] = 1.0 / float(C_dim)
        return out
    if T == 1:
        out[:, int(st[0])] = 1.0
        return out

    # Token t occupies [t/T, (t+1)/T]; overlap with bin b occupying [b/B, (b+1)/B] multiplied by B sums to 1.0 per bin!
    t_idx = np.arange(T, dtype=np.float64)
    t_lo = (t_idx / float(T)) * float(B)
    t_hi = ((t_idx + 1.0) / float(T)) * float(B)
    b_min = np.clip(np.floor(t_lo).astype(np.int64), 0, B - 1)
    b_max = np.clip(np.ceil(t_hi).astype(np.int64) - 1, 0, B - 1)

    for t in range(T):
        c_val = int(st[t])
        lo_t, hi_t = float(t_lo[t]), float(t_hi[t])
        for b in range(int(b_min[t]), int(b_max[t]) + 1):
            ov = min(hi_t, float(b + 1)) - max(lo_t, float(b))
            if ov > 0.0:
                out[b, c_val] += ov
    row_s = np.sum(out, axis=1, keepdims=True)
    out /= np.maximum(row_s, 1e-12)
    return out


def extract_normalized_time_trajectories(
    texts: Sequence[str],
    seqs_58: Sequence[np.ndarray],
    seqs_prag28: Sequence[np.ndarray],
    seqs_rhet12: Sequence[np.ndarray],
    n_bins: int = 8,
) -> np.ndarray:
    """
    Represents each passage as a multi-channel higher-order trajectory `Z_i(tau)` of shape `(B, 23)`
    resampled onto normalized document time `tau in {1/B, ..., 1}` (`B = 8` or `12`, `0` label/prompt touch!):
      - `0..8`   (9-D): Higher-order word-ontology / syntactic macro distribution per bin,
      - `9..16`  (8-D): Rhetorical / argumentative discourse-move distribution per bin,
      - `17..22` (6-D): Subword-fracture complexity, local Shannon state entropy, local directional
                        flux irreversibility, punctuation cadence density, Latinate-vs-Germanic
                        register ratio, and epistemic stance density per bin.
    Returns `(N, B, 23)` float32 array (`< 1.8 MB` for `N = 2,699` at `B = 8`, `< 2.7 MB` at `B = 12`).
    """
    clean = sanitize_texts(texts)
    N = len(clean)
    B = int(n_bins)
    Z = np.zeros((N, B, N_TRAJ_CHANNELS), dtype=np.float32)
    inv_log9 = 1.0 / math.log(float(N_MACRO_FAMILIES))

    for i in range(N):
        s58 = np.asarray(seqs_58[i], dtype=np.int64)
        s58 = s58[(s58 >= 0) & (s58 < N_STRUCTURAL_STATES)]
        s_macro = STATE_TO_MACRO[s58] if len(s58) > 0 else np.array([8], dtype=np.int64)
        m_bins = _resample_categorical_sequence_fractional(s_macro, N_MACRO_FAMILIES, B)  # (B, 9)

        sr12 = np.asarray(seqs_rhet12[i], dtype=np.int64)
        sr12 = sr12[(sr12 >= 0) & (sr12 < N_RHETORICAL_STATES)]
        sr8 = _RHET12_TO_8[sr12] if len(sr12) > 0 else np.array([1], dtype=np.int64)
        r_bins = _resample_categorical_sequence_fractional(sr8, 8, B)  # (B, 8)

        sp28 = np.asarray(seqs_prag28[i], dtype=np.int64)
        sp28 = sp28[(sp28 >= 0) & (sp28 < N_PRAGMATIC_STATES)]
        p_bins = _resample_categorical_sequence_fractional(sp28, N_PRAGMATIC_STATES, B)  # (B, 28)

        # Subword-fracture / word character-length profile resampled onto B bins
        words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", clean[i])
        if words:
            # Excess subword fracture proxy: 1 + max(len(w) - 4, 0)/4 + hyphen/digit bonus
            fert = np.array(
                [1.0 + max(len(w) - 4, 0) * 0.25 + (0.6 if "-" in w else 0.0) for w in words],
                dtype=np.float64,
            )
            Tw = len(fert)
            if Tw == 1:
                subw_b = np.full(B, fert[0], dtype=np.float64)
            else:
                subw_b = np.interp(
                    (np.arange(B, dtype=np.float64) + 0.5) / float(B),
                    (np.arange(Tw, dtype=np.float64) + 0.5) / float(Tw),
                    fert,
                )
        else:
            subw_b = np.ones(B, dtype=np.float64)

        # Local Shannon entropy of macro-state distribution per bin (in [0, 1])
        m_safe = np.clip(m_bins, 1e-12, 1.0)
        ent_b = -np.sum(m_safe * np.log(m_safe), axis=1) * inv_log9

        # Local temporal derivative / irreversibility velocity per bin
        vel_b = np.zeros(B, dtype=np.float64)
        if B >= 2:
            diffs = np.linalg.norm(np.diff(m_bins, axis=0), axis=1)
            vel_b[:-1] += 0.5 * diffs
            vel_b[1:] += 0.5 * diffs
            vel_b[0] = diffs[0]
            vel_b[-1] = diffs[-1]

        punct_b = m_bins[:, 0] + m_bins[:, 1] + m_bins[:, 2]
        latinate_b = p_bins[:, 21] + p_bins[:, 22] + p_bins[:, 23] + p_bins[:, 24]
        germanic_b = p_bins[:, 27] + 0.05
        lat_ratio_b = latinate_b / (latinate_b + germanic_b)
        epistemic_b = p_bins[:, 5] + p_bins[:, 6] + p_bins[:, 7] + p_bins[:, 13] + p_bins[:, 14]

        Z[i, :, 0:9] = m_bins.astype(np.float32)
        Z[i, :, 9:17] = r_bins.astype(np.float32)
        Z[i, :, 17] = np.log1p(subw_b).astype(np.float32)
        Z[i, :, 18] = ent_b.astype(np.float32)
        Z[i, :, 19] = vel_b.astype(np.float32)
        Z[i, :, 20] = punct_b.astype(np.float32)
        Z[i, :, 21] = lat_ratio_b.astype(np.float32)
        Z[i, :, 22] = epistemic_b.astype(np.float32)

    return Z


def batched_soft_dtw_value_and_alignment(
    C_batch: np.ndarray,
    gamma: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact Vectorized Cuturi–Blondel (ICML 2017) Soft-DTW Forward Value & Exact Reverse-Mode AD
    Alignment Posterior `A_align = grad_C sdtw_gamma(C)` over a batch of `(M, B, B)` cost matrices!

    Exact Mathematical Invariants (Verified `< 1e-14` in unit tests):
      1. `A_align[m, t, s] == d sdtw_gamma(C[m]) / d C[m, t, s]` (`< 1e-9` vs central finite differences),
      2. `sdtw_gamma(C^T) == sdtw_gamma(C)` and `A_align(C^T) == A_align(C)^T` (`< 1e-14`),
      3. `A_align[:, 0, 0] == 1.0` and `A_align[:, B-1, B-1] == 1.0` identically (`0` `inf - inf` arithmetic!).
    """
    C = np.asarray(C_batch, dtype=np.float64)
    single = C.ndim == 2
    Cb = C[None, :, :] if single else C
    M, B1, B2 = Cb.shape
    assert B1 == B2 and B1 >= 1
    B = B1
    gam = float(max(gamma, 1e-4))
    inv_g = 1.0 / gam

    if M == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, B, B), dtype=np.float64)

    R = np.empty((M, B + 1, B + 1), dtype=np.float64)
    R[:, 0, :] = np.inf
    R[:, :, 0] = np.inf
    R[:, 0, 0] = 0.0

    for t in range(1, B + 1):
        for s in range(1, B + 1):
            if t == 1 and s == 1:
                R[:, 1, 1] = Cb[:, 0, 0]
            elif s == 1:
                R[:, t, 1] = Cb[:, t - 1, 0] + R[:, t - 1, 1]
            elif t == 1:
                R[:, 1, s] = Cb[:, 0, s - 1] + R[:, 1, s - 1]
            else:
                a1 = R[:, t - 1, s]
                a2 = R[:, t, s - 1]
                a3 = R[:, t - 1, s - 1]
                m_min = np.minimum(np.minimum(a1, a2), a3)
                r_prev = m_min - gam * np.log(
                    np.exp((m_min - a1) * inv_g)
                    + np.exp((m_min - a2) * inv_g)
                    + np.exp((m_min - a3) * inv_g)
                )
                R[:, t, s] = Cb[:, t - 1, s - 1] + r_prev

    # Exact reverse-mode AD through the Soft-DTW recurrence (zero sentinel inf arithmetic!)
    E = np.zeros((M, B + 1, B + 1), dtype=np.float64)
    E[:, B, B] = 1.0
    for t in range(B, 0, -1):
        for s in range(B, 0, -1):
            e_cur = E[:, t, s]
            if t > 1 and s > 1:
                r_prev = R[:, t, s] - Cb[:, t - 1, s - 1]
                E[:, t - 1, s] += e_cur * np.exp((r_prev - R[:, t - 1, s]) * inv_g)
                E[:, t, s - 1] += e_cur * np.exp((r_prev - R[:, t, s - 1]) * inv_g)
                E[:, t - 1, s - 1] += e_cur * np.exp((r_prev - R[:, t - 1, s - 1]) * inv_g)
            elif t > 1 and s == 1:
                E[:, t - 1, 1] += e_cur
            elif t == 1 and s > 1:
                E[:, 1, s - 1] += e_cur

    vals = R[:, B, B]
    A_out = E[:, 1 : B + 1, 1 : B + 1]
    if single:
        return vals[0], A_out[0]
    return vals, A_out


class SynchronizedTwinTrajectoryCoupler:
    """
    Pillar 3 — Fold-Safe Synchronized Cross-Passage Twin-Trajectory Coupler (`Soft-DTW + 1D Wasserstein`).

    For every unordered candidate pair `(i < j)` inside an inferred prompt cluster `g` (`|g| >= 2`),
    computes strictly antisymmetric directional trajectory discrepancy features
    `Phi_traj(i, j) == -Phi_traj(j, i)` (`< 1e-14`), fits trace-shrunk ridge-Fisher twin discriminants
    across all 28 intra-clade sibling pairs strictly on `tr` fold, calibrates non-negative pair
    precisions `gamma_{ab} >= 0` via inner OOF, and emits anti-symmetric pairwise edge potentials
    `E_ij^path(a, b) = -E_ji^path(a, b) = -E_ij^path(b, a)` directly compatible with Cayley-Laplacian
    Hodge & Dynamic Partial-Clade Subset-Permanent decoding!
    """

    def __init__(
        self,
        n_bins: int = 8,
        gamma_sharp: float = 0.35,
        gamma_smooth: float = 1.25,
        shrinkage: float = 0.42,
    ) -> None:
        self.n_bins = int(n_bins)
        self.gamma_sharp = float(gamma_sharp)
        self.gamma_smooth = float(gamma_smooth)
        self.shrinkage = float(np.clip(shrinkage, 0.08, 0.85))
        self.pair_to_k28_: Dict[Tuple[int, int], int] = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}
        self.is_fitted_: bool = False

    def _compute_unary_wasserstein_profiles(
        self,
        Z_raw: np.ndarray,
        Z_std: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Precomputes per-passage temporal CDF summaries so exact 1D Wasserstein-1 (`W_1`) signed
        lead/lag shifts and temporal dispersion differences are `O(D)` vector subtractions!
        """
        N, B, D = Z_raw.shape
        pos = np.maximum(Z_raw.astype(np.float64), 0.0) + 1e-4
        p_tau = pos / np.sum(pos, axis=1, keepdims=True)  # (N, B, D)
        if B >= 2:
            cdf = np.cumsum(p_tau[:, :-1, :], axis=1)     # (N, B-1, D)
            # Signed temporal front-loading (positive => earlier center-of-mass in normalized time)
            w1_front = np.mean(cdf, axis=1)               # (N, D)
            # Gini mean difference / 1D Wasserstein temporal dispersion
            w1_disp = np.mean(cdf * (1.0 - cdf), axis=1)  # (N, D)
        else:
            w1_front = np.zeros((N, D), dtype=np.float64)
            w1_disp = np.zeros((N, D), dtype=np.float64)

        # Trajectory kinematic invariants: total path speed, early-vs-late speed ratio, opening->closing chord
        if B >= 2:
            steps = np.linalg.norm(np.diff(Z_std, axis=1), axis=2)  # (N, B-1)
            tot_speed = np.mean(steps, axis=1)
            half = max((B - 1) // 2, 1)
            early_sp = np.mean(steps[:, :half], axis=1)
            late_sp = np.mean(steps[:, half:], axis=1) if half < (B - 1) else early_sp
            chord = np.linalg.norm(Z_std[:, -1, :] - Z_std[:, 0, :], axis=1)
            tortuosity = (tot_speed * float(B - 1)) / np.maximum(chord, 0.25)
        else:
            tot_speed = np.zeros(N, dtype=np.float64)
            early_sp = np.zeros(N, dtype=np.float64)
            late_sp = np.zeros(N, dtype=np.float64)
            chord = np.zeros(N, dtype=np.float64)
            tortuosity = np.ones(N, dtype=np.float64)

        kin = np.column_stack([tot_speed, late_sp - early_sp, chord, np.log1p(tortuosity)])
        return w1_front, w1_disp, kin

    def compute_cluster_pair_features(
        self,
        Z_raw: np.ndarray,
        aux_vort_fwl: np.ndarray,
        groups: Sequence[Sequence[int]],
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts antisymmetric cross-trajectory feature matrix `Phi_edges` `(n_edges, D_edge)` across
        all unordered within-cluster pairs `(u < v)` in vectorized batch form!
        Guarantees `Phi_traj(v, u) == -Phi_traj(u, v)` to `< 1e-14` (`0` edges on `|g| == 1` singletons!).
        """
        N, B, D = Z_raw.shape
        Z_std = np.clip((Z_raw.astype(np.float64) - self.z_mu_) / self.z_sd_, -6.0, 6.0)
        Aux_std = np.clip(aux_vort_fwl.astype(np.float64) / self.aux_sd_, -6.0, 6.0)
        w1_front, w1_disp, kin = self._compute_unary_wasserstein_profiles(Z_raw, Z_std)

        edge_index: Dict[Tuple[int, int], int] = {}
        u_list: List[int] = []
        v_list: List[int] = []
        has_cons: List[bool] = []
        cons_u_cost: List[np.ndarray] = []
        cons_v_cost: List[np.ndarray] = []

        for g in groups:
            rs = np.sort(np.asarray(g, dtype=np.int64))
            mg = len(rs)
            if mg < 2:
                continue
            Zg = Z_std[rs]
            g_sum_z = np.sum(Zg, axis=0)
            for ia in range(mg):
                u = int(rs[ia])
                zu = Zg[ia]
                for ib in range(ia + 1, mg):
                    v = int(rs[ib])
                    zv = Zg[ib]
                    edge_index[(u, v)] = len(u_list)
                    u_list.append(u)
                    v_list.append(v)
                    if mg >= 3:
                        z_bar = (g_sum_z - zu - zv) / float(mg - 2)
                        has_cons.append(True)
                        # Cost against leave-two-out prompt consensus trajectory (symmetric wrt {u, v}!)
                        cu = np.sum((zu[:, None, :] - z_bar[None, :, :]) ** 2, axis=-1) / float(D)
                        cv = np.sum((zv[:, None, :] - z_bar[None, :, :]) ** 2, axis=-1) / float(D)
                        cons_u_cost.append(cu)
                        cons_v_cost.append(cv)
                    else:
                        has_cons.append(False)

        M = len(u_list)
        d_aux = Aux_std.shape[1]
        # Feature layout:
        # 2 * D (aligned channel diffs at sharp & smooth gamma)
        # + 6 (warping lead/lag, upper-minus-lower warp mass, early/late aligned L1 skew at 2 gammas, consensus sdtw diff)
        # + D (signed 1D Wasserstein front-loading shift)
        # + D (1D Wasserstein dispersion diff)
        # + 4 (kinematic diffs)
        # + d_aux (Path-FWL vorticity & counterfactual potential diffs)
        D_edge = 4 * D + 10 + d_aux
        if M == 0:
            return edge_index, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros((0, D_edge), dtype=np.float64)

        ua = np.asarray(u_list, dtype=np.int64)
        va = np.asarray(v_list, dtype=np.int64)
        Zu = Z_std[ua]  # (M, B, D)
        Zv = Z_std[va]  # (M, B, D)

        # Pairwise bin cost matrix C_{uv}(t, s) = (1/D) ||Z_u(t) - Z_v(s)||_2^2
        C_uv = np.sum((Zu[:, :, None, :] - Zv[:, None, :, :]) ** 2, axis=-1) / float(D)  # (M, B, B)

        _, A_sh = batched_soft_dtw_value_and_alignment(C_uv, gamma=self.gamma_sharp)
        _, A_sm = batched_soft_dtw_value_and_alignment(C_uv, gamma=self.gamma_smooth)

        t_grid = np.arange(B, dtype=np.float64)[:, None]
        s_grid = np.arange(B, dtype=np.float64)[None, :]
        lag_mat = (s_grid - t_grid) / float(max(B, 1))  # (B, B), strictly skew-symmetric: lag_mat.T == -lag_mat!
        upper_minus_lower = np.sign(s_grid - t_grid)    # +1 if s > t, -1 if s < t, 0 on diagonal

        def _aligned_asym(A_al: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            a_sum = np.maximum(np.sum(A_al, axis=(1, 2)), 1e-12)  # (M,)
            w_t = np.sum(A_al, axis=2) / a_sum[:, None]           # (M, B) marginal weight on u's time t
            w_s = np.sum(A_al, axis=1) / a_sum[:, None]           # (M, B) marginal weight on v's time s
            # Exact identity: sum_{t, s} A(t, s) (Z_u(t) - Z_v(s)) / sum A == sum_t w_t Z_u(t) - sum_s w_s Z_v(s)!
            d_aligned = np.einsum("mb,mbd->md", w_t, Zu) - np.einsum("mb,mbd->md", w_s, Zv)
            lag_area = np.sum(A_al * lag_mat[None, :, :], axis=(1, 2)) / a_sum
            tri_skew = np.sum(A_al * upper_minus_lower[None, :, :], axis=(1, 2)) / a_sum
            return d_aligned, lag_area, tri_skew

        d_al_sh, lag_sh, skew_sh = _aligned_asym(A_sh)
        d_al_sm, lag_sm, skew_sm = _aligned_asym(A_sm)

        # Consensus-trajectory Soft-DTW deviation asymmetry: sdtw(Z_v, Z_bar) - sdtw(Z_u, Z_bar) (odd under u <-> v!)
        cons_asym = np.zeros(M, dtype=np.float64)
        if any(has_cons):
            cmask = np.asarray(has_cons, dtype=bool)
            cu_b = np.stack(cons_u_cost, axis=0)
            cv_b = np.stack(cons_v_cost, axis=0)
            du_c, _ = batched_soft_dtw_value_and_alignment(cu_b, gamma=self.gamma_sharp)
            dv_c, _ = batched_soft_dtw_value_and_alignment(cv_b, gamma=self.gamma_sharp)
            cons_asym[cmask] = (dv_c - du_c) / float(max(B, 1))

        # Early-vs-late synchronous residual norm asymmetry
        half_b = max(B // 2, 1)
        early_norm_diff = (
            np.mean(np.linalg.norm(Zu[:, :half_b, :], axis=2), axis=1)
            - np.mean(np.linalg.norm(Zv[:, :half_b, :], axis=2), axis=1)
        )

        Phi = np.column_stack([
            d_al_sh,
            d_al_sm,
            lag_sh,
            lag_sm,
            skew_sh,
            skew_sm,
            cons_asym,
            early_norm_diff,
            w1_front[ua] - w1_front[va],
            w1_disp[ua] - w1_disp[va],
            kin[ua] - kin[va],
            Aux_std[ua] - Aux_std[va],
        ])
        return edge_index, ua.astype(np.int32), va.astype(np.int32), Phi

    def compute_ordered_pair_discrepancy(
        self,
        Z_raw: np.ndarray,
        aux_vort_fwl: np.ndarray,
        row_i: int,
        row_j: int,
        group_rows: Sequence[int],
    ) -> np.ndarray:
        """
        Direct ordered directional trajectory discrepancy `Phi_traj(i, j)` for any `(i, j)` in `group_rows`.
        Evaluates the Soft-DTW & 1D-Wasserstein discrepancy directly in ordered `(row_i -> row_j)` direction
        (NOT via post-hoc sign multiplication!) so unit tests can verify true algebraic antisymmetry
        `Phi_traj(j, i) == -Phi_traj(i, j)` to `< 1e-14`!
        """
        B, D = Z_raw.shape[1], Z_raw.shape[2]
        d_aux = aux_vort_fwl.shape[1]
        D_edge = 4 * D + 10 + d_aux
        ri, rj = int(row_i), int(row_j)
        if ri == rj:
            return np.zeros(D_edge, dtype=np.float64)

        Z_std = np.clip((Z_raw.astype(np.float64) - self.z_mu_) / self.z_sd_, -6.0, 6.0)
        Aux_std = np.clip(aux_vort_fwl.astype(np.float64) / self.aux_sd_, -6.0, 6.0)
        w1_front, w1_disp, kin = self._compute_unary_wasserstein_profiles(Z_raw, Z_std)

        zi = Z_std[ri][None, :, :]
        zj = Z_std[rj][None, :, :]
        C_ij = np.sum((zi[:, :, None, :] - zj[:, None, :, :]) ** 2, axis=-1) / float(D)
        _, A_sh = batched_soft_dtw_value_and_alignment(C_ij, gamma=self.gamma_sharp)
        _, A_sm = batched_soft_dtw_value_and_alignment(C_ij, gamma=self.gamma_smooth)

        t_grid = np.arange(B, dtype=np.float64)[:, None]
        s_grid = np.arange(B, dtype=np.float64)[None, :]
        lag_mat = (s_grid - t_grid) / float(max(B, 1))
        upper_minus_lower = np.sign(s_grid - t_grid)

        def _one_asym(A_al: np.ndarray) -> Tuple[np.ndarray, float, float]:
            a0 = A_al[0]
            asum = max(float(np.sum(a0)), 1e-12)
            wt = np.sum(a0, axis=1) / asum
            ws = np.sum(a0, axis=0) / asum
            d_al = (wt @ zi[0]) - (ws @ zj[0])
            lag = float(np.sum(a0 * lag_mat) / asum)
            skw = float(np.sum(a0 * upper_minus_lower) / asum)
            return d_al, lag, skw

        dal_sh, lg_sh, sk_sh = _one_asym(A_sh)
        dal_sm, lg_sm, sk_sm = _one_asym(A_sm)

        grp = [int(r) for r in group_rows]
        if len(grp) >= 3:
            z_bar = (np.sum(Z_std[grp], axis=0) - zi[0] - zj[0]) / float(len(grp) - 2)
            ci = np.sum((zi[0][:, None, :] - z_bar[None, :, :]) ** 2, axis=-1) / float(D)
            cj = np.sum((zj[0][:, None, :] - z_bar[None, :, :]) ** 2, axis=-1) / float(D)
            di_c, _ = batched_soft_dtw_value_and_alignment(ci, gamma=self.gamma_sharp)
            dj_c, _ = batched_soft_dtw_value_and_alignment(cj, gamma=self.gamma_sharp)
            cons_d = float(dj_c - di_c) / float(max(B, 1))
        else:
            cons_d = 0.0

        half_b = max(B // 2, 1)
        en_d = float(np.mean(np.linalg.norm(zi[0, :half_b, :], axis=1)) - np.mean(np.linalg.norm(zj[0, :half_b, :], axis=1)))
        return np.concatenate([
            dal_sh,
            dal_sm,
            np.array([lg_sh, lg_sm, sk_sh, sk_sm, cons_d, en_d], dtype=np.float64),
            w1_front[ri] - w1_front[rj],
            w1_disp[ri] - w1_disp[rj],
            kin[ri] - kin[rj],
            Aux_std[ri] - Aux_std[rj],
        ])

    def fit_and_oof_edges(
        self,
        Z_tr: np.ndarray,
        aux_vort_tr: np.ndarray,
        y_tr: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
        prompt_ids_tr: Sequence[Any],
        S_unary_ref_tr: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray, np.ndarray]:
        """
        Fits 28 intra-clade pairwise twin trajectory weights strictly on `tr` fold, computes leak-free
        inner-OOF pairwise scores on `tr` fold, and calibrates non-negative pair precisions `gamma_28`.
        Returns `(edge_index_tr, edge_u_tr, edge_v_tr, oof_edge_scores_28)`.
        """
        y_arr = np.asarray(y_tr, dtype=np.int64)
        # Strict tr-only trajectory channel scale normalization
        self.z_mu_ = np.mean(Z_tr.astype(np.float64), axis=(0, 1), keepdims=True)
        self.z_sd_ = np.maximum(np.std(Z_tr.astype(np.float64), axis=(0, 1), keepdims=True), 1e-4)
        self.aux_sd_ = np.maximum(np.std(aux_vort_tr.astype(np.float64), axis=0, keepdims=True), 1e-4)

        e_idx, eu, ev, Phi_tr = self.compute_cluster_pair_features(Z_tr, aux_vort_tr, groups_tr)
        D_edge = Phi_tr.shape[1]
        n_edges = len(eu)
        n_p28 = len(INTRA_CLADE_28_PAIRS)

        def _fit_w28_on_groups(grp_subset: Sequence[Sequence[int]]) -> np.ndarray:
            W = np.zeros((n_p28, D_edge), dtype=np.float64)
            cmaps = []
            for g in grp_subset:
                cm = {int(y_arr[int(r)]): int(r) for r in g}
                if len(cm) >= 2:
                    cmaps.append(cm)
            for k28, (ca, cb) in enumerate(INTRA_CLADE_28_PAIRS):
                rows_f: List[np.ndarray] = []
                for cm in cmaps:
                    if ca in cm and cb in cm:
                        ia, ib = cm[ca], cm[cb]
                        u0, v0 = (ia, ib) if ia < ib else (ib, ia)
                        ei = e_idx.get((u0, v0))
                        if ei is None:
                            continue
                        sgn = 1.0 if ia < ib else -1.0
                        rows_f.append(sgn * Phi_tr[ei])
                if len(rows_f) >= 8:
                    Fk = np.vstack(rows_f)
                    mu_k = np.mean(Fk, axis=0)
                    # Symmetric class-balanced second-moment matrix (includes +Fk and -Fk!)
                    Gk = (Fk.T @ Fk) / float(len(Fk))
                    tr_k = max(float(np.trace(Gk)) / float(max(D_edge, 1)), 1e-4)
                    Reg = (1.0 - self.shrinkage) * Gk + (self.shrinkage * tr_k + 1e-3) * np.eye(D_edge)
                    wk = solve(Reg, mu_k, assume_a="pos")
                    sd_p = max(float(np.std(Fk @ wk)), 1e-5)
                    W[k28] = wk / sd_p
            return W

        # Leak-free inner prompt-disjoint OOF edge scoring on `tr` fold
        pids = np.asarray(prompt_ids_tr, dtype=object)
        u_pids = np.unique(pids)
        oof_scores_28 = np.zeros((n_edges, n_p28), dtype=np.float32)

        if len(u_pids) >= 3 and n_edges > 0:
            k_sp = min(5, len(u_pids))
            for itr, iva in GroupKFold(n_splits=k_sp).split(np.zeros(len(y_arr)), y_arr, groups=pids):
                itr_set = set(itr.tolist())
                iva_set = set(iva.tolist())
                grps_in = [[r for r in g if int(r) in itr_set] for g in groups_tr]
                grps_in = [g for g in grps_in if len(g) >= 2]
                W_fold = _fit_w28_on_groups(grps_in)
                va_edge_mask = np.array([(int(u) in iva_set and int(v) in iva_set) for u, v in zip(eu.tolist(), ev.tolist())], dtype=bool)
                if np.any(va_edge_mask):
                    oof_scores_28[va_edge_mask] = (Phi_tr[va_edge_mask] @ W_fold.T).astype(np.float32)

        self.W28_ = _fit_w28_on_groups(groups_tr)
        if len(u_pids) < 3 and n_edges > 0:
            oof_scores_28 = (Phi_tr @ self.W28_.T).astype(np.float32)

        # Calibrate inner-OOF pair gammas & record Primary-6 distillation twin OOF swap accuracies!
        self.oof_pair_swap_acc_: Dict[Tuple[int, int], float] = {}
        self.gamma_lu_: Dict[Tuple[int, int], float] = {}
        cmaps_all = [{int(y_arr[int(r)]): int(r) for r in g} for g in groups_tr if len(g) >= 2]

        for k28, (ca, cb) in enumerate(INTRA_CLADE_28_PAIRS):
            se_l: List[float] = []
            m0_l: List[float] = []
            for cm in cmaps_all:
                if ca in cm and cb in cm:
                    ia, ib = cm[ca], cm[cb]
                    u0, v0 = (ia, ib) if ia < ib else (ib, ia)
                    ei = e_idx.get((u0, v0))
                    if ei is None:
                        continue
                    sgn = 1.0 if ia < ib else -1.0
                    sv = float(sgn * float(oof_scores_28[ei, k28]))
                    se_l.append(sv)
                    if S_unary_ref_tr is not None:
                        m0 = ((S_unary_ref_tr[ia, ca] + S_unary_ref_tr[ib, cb]) - (S_unary_ref_tr[ia, cb] + S_unary_ref_tr[ib, ca])) / 0.55
                    else:
                        m0 = 0.0
                    m0_l.append(float(m0))
            if len(se_l) >= 8:
                se_a = np.asarray(se_l, dtype=np.float64)
                acc = float(np.mean(se_a > 0.0))
                self.oof_pair_swap_acc_[(ca, cb)] = acc
                if acc >= 0.53:
                    m0_a = np.asarray(m0_l, dtype=np.float64)
                    l0 = float(np.mean(np.logaddexp(0.0, -m0_a)))

                    def _obj(gv: float) -> float:
                        return float(np.mean(np.logaddexp(0.0, -(m0_a + gv * se_a)))) + 0.08 * (gv * gv)

                    opt = minimize_scalar(_obj, bounds=(0.0, 1.15), method="bounded")
                    if opt.success and (l0 - float(opt.fun)) >= 0.001 and float(opt.x) > 1e-4:
                        self.gamma_lu_[(ca, cb)] = float(opt.x)

        self.is_fitted_ = True
        return e_idx, eu, ev, oof_scores_28

    def score_edges(
        self,
        Z_ev: np.ndarray,
        aux_vort_ev: np.ndarray,
        groups_ev: Sequence[Sequence[int]],
    ) -> Tuple[Dict[Tuple[int, int], int], np.ndarray, np.ndarray, np.ndarray, Callable[[int, int, Tuple[int, int]], float]]:
        """
        Computes `(edge_index, edge_u, edge_v, edge_scores_28, score_pair_fn)` on unseen evaluation clusters.
        `score_pair_fn(i, j, (ca, cb))` satisfies exact antisymmetry:
          `score_pair_fn(j, i, (ca, cb)) == -score_pair_fn(i, j, (ca, cb)) == -score_pair_fn(i, j, (cb, ca))`
        with exact `0.0` diagonal and `0.0` on `m = 1` singletons!
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit_and_oof_edges before score_edges.")
        e_idx, eu, ev, Phi_ev = self.compute_cluster_pair_features(Z_ev, aux_vort_ev, groups_ev)
        scores_28 = (Phi_ev @ self.W28_.T).astype(np.float32) if len(eu) > 0 else np.zeros((0, len(INTRA_CLADE_28_PAIRS)), dtype=np.float32)
        p2k = self.pair_to_k28_

        def _score_pair(row_i: int, row_j: int, pair_ab: Tuple[int, int]) -> float:
            ri, rj = int(row_i), int(row_j)
            if ri == rj:
                return 0.0
            ca, cb = int(pair_ab[0]), int(pair_ab[1])
            if ca == cb:
                return 0.0
            pkey = (min(ca, cb), max(ca, cb))
            k28 = p2k.get(pkey)
            if k28 is None:
                return 0.0
            u0, v0 = (ri, rj) if ri < rj else (rj, ri)
            ei = e_idx.get((u0, v0))
            if ei is None:
                return 0.0
            sgn_r = 1.0 if ri < rj else -1.0
            sgn_c = 1.0 if ca < cb else -1.0
            return float(sgn_r * sgn_c * float(scores_28[ei, k28]))

        return e_idx, eu, ev, scores_28, _score_pair


def apply_hodge_projected_twin_edge_update(
    M_in: np.ndarray,
    groups: Sequence[Sequence[int]],
    pair_score_fn: Callable[[int, int, Tuple[int, int]], float],
    gamma_lookup: Dict[Tuple[int, int], float],
    scale_weight: float = 0.45,
    allow_partial: bool = True,
    ambiguity_min: float = 0.04,
    omega_cap: Optional[float] = 0.85,
    wlen_arr: Optional[np.ndarray] = None,
    max_mean_wlen: Optional[float] = None,
) -> np.ndarray:
    """
    Projects pairwise twin trajectory edge potentials `E_ij^path(a, b)` onto cycle-consistent
    conservative `k!`-permutation energies via `hodge_permutation_design` (Cayley transposition-graph
    Laplacian) and applies row- & column-sum-preserving doubly-stochastic marginal updates across
    all active full & dynamic-partial (`2 <= k <= 5`) sibling clades (`0.0` change on `m = 1` singletons!).
    When `wlen_arr` and `max_mean_wlen` are provided, subblocks with mean passage word length above
    `max_mean_wlen` are left untouched (`0.0` perturbation, enforcing Stage J's Undiluted-`Q4` theorem).
    """
    if scale_weight <= 0.0 or not gamma_lookup or M_in.shape[0] == 0:
        return M_in.copy()

    M_out = np.array(M_in, dtype=np.float64, copy=True)
    for g in groups:
        ga = np.asarray(g, dtype=np.int64)
        if len(ga) < 2:
            continue
        Mg = M_out[ga].copy()
        subblocks = extract_dynamic_partial_clade_subblocks(
            Mg, schedule=DEFAULT_CLADE_SCHEDULE, allow_partial=allow_partial, full_leak_per_triple=0.42
        )
        for _, ch_c, ch_r in subblocks:
            k = len(ch_c)
            if k < 2 or k > 5:
                continue
            if wlen_arr is not None and max_mean_wlen is not None:
                ch_r_arr = np.asarray(ch_r, dtype=np.int64)
                if float(np.mean(wlen_arr[ga[ch_r_arr]])) > float(max_mean_wlen):
                    continue
            active_in_block = False
            for u in range(k):
                for v in range(u + 1, k):
                    pk = (min(int(ch_c[u]), int(ch_c[v])), max(int(ch_c[u]), int(ch_c[v])))
                    if gamma_lookup.get(pk, 0.0) > 0.0:
                        active_in_block = True
                        break
                if active_in_block:
                    break
            if not active_in_block:
                continue

            sub_m = np.clip(Mg[ch_r][:, list(ch_c)], 1e-9, 1.0)
            S_sub_log = np.log(sub_m)

            def _edge_fn(ua: int, ub: int, ri_loc: int, rj_loc: int) -> np.ndarray:
                if ri_loc == rj_loc or ua == ub:
                    return np.zeros(1, dtype=np.float64)
                if ambiguity_min > 0.0:
                    wd = sub_m[ri_loc, ua] * sub_m[rj_loc, ub]
                    ws = sub_m[ri_loc, ub] * sub_m[rj_loc, ua]
                    if wd + ws <= 1e-7:
                        return np.zeros(1, dtype=np.float64)
                    psw = wd / (wd + ws)
                    if 4.0 * psw * (1.0 - psw) < float(ambiguity_min):
                        return np.zeros(1, dtype=np.float64)
                ca, cb = int(ch_c[ua]), int(ch_c[ub])
                pk = (min(ca, cb), max(ca, cb))
                gm = float(gamma_lookup.get(pk, 0.0))
                if gm <= 0.0:
                    return np.zeros(1, dtype=np.float64)
                gi = int(ga[ch_r[ri_loc]])
                gj = int(ga[ch_r[rj_loc]])
                val = float(scale_weight) * gm * float(pair_score_fn(gi, gj, (ca, cb)))
                return np.array([val], dtype=np.float64)

            perms, base_e, H_1 = hodge_permutation_design(S_sub_log, _edge_fn)
            h_col = H_1[:, 0]
            if float(np.max(np.abs(h_col))) > 1e-12:
                M_base_c = permutation_marginal_matrix(perms, base_e)
                M_hodge_c = permutation_marginal_matrix(perms, base_e + h_col)
                Mg = apply_doubly_stochastic_hodge_update(
                    Mg, ch_r, list(ch_c), M_base_c, M_hodge_c, omega_weight=omega_cap
                )
        M_out[ga] = Mg
    return M_out


# =============================================================================
# 4. Unified End-to-End 3-Pillar Non-Equilibrium Path-FWL Attribution Engine
# =============================================================================


@dataclass
class PrecomputedMarkovSequences:
    """Parameter-free (`0` labels, `0` corpus stats!) multi-scale state & trajectory cache."""

    texts: List[str]
    seqs_58: List[np.ndarray]
    seqs_macro9: List[np.ndarray]
    seqs_prag28: List[np.ndarray]
    seqs_rhet12: List[np.ndarray]
    Z_traj: np.ndarray

    def subset(self, idx: np.ndarray) -> "PrecomputedMarkovSequences":
        ii = [int(i) for i in np.asarray(idx, dtype=np.int64).tolist()]
        return PrecomputedMarkovSequences(
            texts=[self.texts[i] for i in ii],
            seqs_58=[self.seqs_58[i] for i in ii],
            seqs_macro9=[self.seqs_macro9[i] for i in ii],
            seqs_prag28=[self.seqs_prag28[i] for i in ii],
            seqs_rhet12=[self.seqs_rhet12[i] for i in ii],
            Z_traj=self.Z_traj[np.asarray(idx, dtype=np.int64)],
        )


def precompute_multiscale_sequences(
    texts: Sequence[Any],
    n_traj_bins: int = 8,
) -> PrecomputedMarkovSequences:
    """
    Encodes raw texts into deterministic parameter-free multi-scale state sequences and
    `B`-bin normalized-time trajectories (`0` labels, `0` prompt IDs, `0` corpus statistics —
    verified bit-for-bit identical whether run per-row or batched!).
    """
    clean = sanitize_texts(texts)
    auto_58 = TopicBlindStructuralAutomaton()
    auto_prag = HigherOrderPragmaticRegisterAutomaton()
    auto_rhet = RhetoricalMoveClauseAutomaton()

    seqs_58 = auto_58.encode_batch(clean)
    seqs_macro9 = [STATE_TO_MACRO[np.asarray(s, dtype=np.int64)].astype(np.int16) if len(s) > 0 else np.array([8], dtype=np.int16) for s in seqs_58]
    seqs_prag28 = auto_prag.encode_batch(clean)
    seqs_rhet12 = auto_rhet.encode_batch(clean)
    Z_traj = extract_normalized_time_trajectories(clean, seqs_58, seqs_prag28, seqs_rhet12, n_bins=n_traj_bins)
    return PrecomputedMarkovSequences(
        texts=clean,
        seqs_58=seqs_58,
        seqs_macro9=seqs_macro9,
        seqs_prag28=seqs_prag28,
        seqs_rhet12=seqs_rhet12,
        Z_traj=Z_traj,
    )


def _fit_simplex_stream_coupler(
    streams: Sequence[np.ndarray],
    y_int: np.ndarray,
    l2_reg: float = 0.02,
) -> Tuple[np.ndarray, float]:
    K = len(streams)
    y = np.asarray(y_int, dtype=np.int64)
    idx = np.arange(len(y))

    def _loss(th: np.ndarray) -> float:
        w = softmax(th[:K])
        tau = math.exp(float(np.clip(th[K], -1.5, 1.5)))
        S = sum(float(w[k]) * streams[k] for k in range(K))
        lp = log_softmax(S / tau, axis=1)
        return -float(np.mean(lp[idx, y])) + l2_reg * float(np.sum(th ** 2))

    res = minimize(_loss, np.zeros(K + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 100})
    return softmax(res.x[:K]), math.exp(float(np.clip(res.x[K], -1.5, 1.5)))


class NonEquilibriumPathFWLSystem:
    """
    Complete 3-Pillar Non-Equilibrium Stochastic-Thermodynamic, Counterfactual `Path-FWL`,
    and Synchronized Twin-Trajectory Markov Attribution System.

    Supports:
      - Standalone 0-GPU attribution across all 4 ablation rungs:
          * `Rung0_Baseline_58State_Markov`
          * `Rung1_Plus_Hodge_Thermodynamics_MultiGraph` (Pillar 1)
          * `Rung2_Plus_Counterfactual_PathFWL` (Pillar 1 + Pillar 2, helping BOTH `m >= 2` and `m = 1`!)
          * `Rung3_Plus_SoftDTW_TwinTrajectory_Hodge` (Pillar 1 + Pillar 2 + Pillar 3)
      - Direct fusion of extra discrete state ontologies (`extra_state_streams`) or OOF/eval unary &
        pairwise streams from `@word-ontology` and `@markov-paths`!
      - Strict Kaggle black-box `predict_kaggle_submission(test_df[['id', 'text']]) -> submission_df[['id', 'model']]`.
    """

    def __init__(
        self,
        n_classes: int = 18,
        n_traj_bins: int = 8,
        perm_tau: float = 0.85,
        twin_edge_scale: float = 0.45,
        extra_stream_encoder_fn: Optional[Callable[[Sequence[str]], Dict[str, Sequence[np.ndarray]]]] = None,
        traj_augment_fn: Optional[Callable[[Sequence[str], np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.n_classes = int(n_classes)
        self.n_traj_bins = int(n_traj_bins)
        self.perm_tau = float(perm_tau)
        self.twin_edge_scale = float(twin_edge_scale)
        self.extra_stream_encoder_fn = extra_stream_encoder_fn
        self.traj_augment_fn = traj_augment_fn
        self.clusterer = AdaptiveDegreePromptClusterer(max_group_size=self.n_classes)

        self.g_58 = CounterfactualPathFWLGraphExtractor(
            "struct58", N_STRUCTURAL_STATES, n_classes=n_classes, top_directed_edges=210, top_curl_pairs=110, top_3cycles=18
        )
        self.g_prag28 = CounterfactualPathFWLGraphExtractor(
            "prag28", N_PRAGMATIC_STATES, n_classes=n_classes, top_directed_edges=140, top_curl_pairs=72, top_3cycles=14
        )
        self.g_macro9 = CounterfactualPathFWLGraphExtractor(
            "macro9", N_MACRO_FAMILIES, n_classes=n_classes, top_directed_edges=72, top_curl_pairs=36, top_3cycles=10
        )
        self.g_rhet12 = CounterfactualPathFWLGraphExtractor(
            "rhet12", N_RHETORICAL_STATES, n_classes=n_classes, top_directed_edges=96, top_curl_pairs=48, top_3cycles=10
        )
        self.extra_graphs_: Dict[str, CounterfactualPathFWLGraphExtractor] = {}
        self.twin_coupler = SynchronizedTwinTrajectoryCoupler(n_bins=self.n_traj_bins)
        self.is_fitted_: bool = False

    def fit(
        self,
        texts_tr: Sequence[Any],
        y_tr: Sequence[int],
        prompt_ids_tr: Sequence[Any],
        precomputed_tr: Optional[PrecomputedMarkovSequences] = None,
        extra_state_streams_tr: Optional[Dict[str, Tuple[int, Sequence[np.ndarray]]]] = None,
    ) -> Dict[str, Any]:
        """
        Fits all 3 Pillars strictly on `tr` fold and returns leak-free inner-OOF unary & pairwise streams!
        """
        y_arr = np.asarray(y_tr, dtype=np.int64)
        pids = np.asarray(prompt_ids_tr, dtype=object)
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for idx, p in enumerate(pids.tolist()):
            by_p[p].append(idx)
        groups_tr = list(by_p.values())

        pc = precomputed_tr if precomputed_tr is not None else precompute_multiscale_sequences(texts_tr, n_traj_bins=self.n_traj_bins)

        self.shared_psi_extractor_ = _TaskScaffoldRidgePredictor()
        shared_psi_tr = self.shared_psi_extractor_._build_psi(pc.texts, fit=True)

        d58 = self.g_58.fit_and_extract_train(pc.texts, pc.seqs_58, y_arr, groups_tr, pids, precomputed_psi_tr=shared_psi_tr)
        dp28 = self.g_prag28.fit_and_extract_train(pc.texts, pc.seqs_prag28, y_arr, groups_tr, pids, precomputed_psi_tr=shared_psi_tr)
        dm9 = self.g_macro9.fit_and_extract_train(pc.texts, pc.seqs_macro9, y_arr, groups_tr, pids, precomputed_psi_tr=shared_psi_tr)
        dr12 = self.g_rhet12.fit_and_extract_train(pc.texts, pc.seqs_rhet12, y_arr, groups_tr, pids, precomputed_psi_tr=shared_psi_tr)

        all_packs = [d58, dp28, dm9, dr12]
        self.extra_graphs_.clear()
        if extra_state_streams_tr:
            for s_name, (k_states, seq_list) in sorted(extra_state_streams_tr.items()):
                gx = CounterfactualPathFWLGraphExtractor(
                    s_name, int(k_states), n_classes=self.n_classes,
                    top_directed_edges=min(140, int(k_states) * int(k_states)),
                    top_curl_pairs=min(64, int(k_states) * (int(k_states) - 1) // 2),
                    top_3cycles=10,
                )
                dx = gx.fit_and_extract_train(pc.texts, seq_list, y_arr, groups_tr, pids, precomputed_psi_tr=shared_psi_tr)
                self.extra_graphs_[s_name] = gx
                all_packs.append(dx)

        # Rung 0: Baseline 58-State Standard Markov (generative + raw un-FWL'd transition potential LDA)
        self.head_r0_ = DualStreamSingletonSafeClassifier(n_classes=self.n_classes, shrinkage=0.18, qda_weight=0.18)
        zeros_ctx = np.zeros((len(y_arr), 2), dtype=np.float32)
        oof_r0_disc = self.head_r0_.fit_with_oof(d58["Theta_raw"], zeros_ctx, y_arr, [[i] for i in range(len(y_arr))], pids)
        self.w_r0_, self.tau_r0_ = _fit_simplex_stream_coupler([d58["ll_standard_oof"], oof_r0_disc], y_arr)
        oof_rung0 = (self.w_r0_[0] * d58["ll_standard_oof"] + self.w_r0_[1] * oof_r0_disc) / self.tau_r0_

        # Rung 1 (+Pillar 1): Multi-Graph Helmholtz-Hodge Decomposition, Vorticity Curl, EPR & 3-Cycle Affinities (no FWL yet!)
        X_abs_r1 = np.hstack([p["X_abs_raw"] for p in all_packs])
        self.head_r1_ = DualStreamSingletonSafeClassifier(n_classes=self.n_classes, shrinkage=0.18, qda_weight=0.20)
        oof_r1_disc = self.head_r1_.fit_with_oof(X_abs_r1, zeros_ctx, y_arr, [[i] for i in range(len(y_arr))], pids)
        r1_streams = [p["ll_hodge_only_oof"] for p in all_packs] + [oof_r1_disc]
        self.w_r1_, self.tau_r1_ = _fit_simplex_stream_coupler(r1_streams, y_arr)
        oof_rung1 = sum(float(self.w_r1_[k]) * r1_streams[k] for k in range(len(r1_streams))) / self.tau_r1_

        # Rung 2 (+Pillar 2): Counterfactual Path-FWL (Singleton Task-Demand Ridge + Multi-Row EB LOO + Tilted Log-Partition LLR!)
        X_abs_r2 = np.hstack([p["X_abs_cf"] for p in all_packs] + [p["ll_hodge_path_fwl_oof"] for p in all_packs])
        X_ctx_r2 = np.hstack([p["X_ctx_fwl"] for p in all_packs])
        self.head_r2_ = DualStreamSingletonSafeClassifier(n_classes=self.n_classes, shrinkage=0.16, qda_weight=0.22)
        oof_r2_disc = self.head_r2_.fit_with_oof(X_abs_r2, X_ctx_r2, y_arr, groups_tr, pids)
        r2_streams = [p["ll_hodge_path_fwl_oof"] for p in all_packs] + [oof_r2_disc]
        self.w_r2_, self.tau_r2_ = _fit_simplex_stream_coupler(r2_streams, y_arr)
        oof_rung2 = sum(float(self.w_r2_[k]) * r2_streams[k] for k in range(len(r2_streams))) / self.tau_r2_

        # Pillar 3: Synchronized Cross-Passage Twin-Trajectory Coupler (`Normalized-Time Soft-DTW + 1D Wasserstein`)
        aux_vort_tr = np.hstack([d58["Curl_raw"], dp28["Curl_raw"], dm9["Curl_raw"], oof_rung2.astype(np.float32)])
        e_idx_tr, eu_tr, ev_tr, oof_edges_28 = self.twin_coupler.fit_and_oof_edges(
            pc.Z_traj, aux_vort_tr, y_arr, groups_tr, pids, S_unary_ref_tr=oof_rung2
        )

        self.is_fitted_ = True
        return {
            "oof_rung0_baseline": oof_rung0.astype(np.float32),
            "oof_rung1_hodge_thermo": oof_rung1.astype(np.float32),
            "oof_rung2_path_fwl": oof_rung2.astype(np.float32),
            "oof_edge_index": e_idx_tr,
            "oof_edge_u": eu_tr,
            "oof_edge_v": ev_tr,
            "oof_edge_scores_28": oof_edges_28,
            "primary_6_twin_oof_swap_acc": {
                PRIMARY_6_TWIN_NAMES[ab]: round(self.twin_coupler.oof_pair_swap_acc_.get(ab, 0.5) * 100.0, 2)
                for ab in PRIMARY_6_TWIN_PAIRS
            },
        }

    def _auto_populate_extra_and_traj(
        self,
        pc: PrecomputedMarkovSequences,
        extra_in: Optional[Dict[str, Sequence[np.ndarray]]],
    ) -> Tuple[PrecomputedMarkovSequences, Dict[str, Sequence[np.ndarray]]]:
        """
        Ensures `predict_all_rungs` and `predict_kaggle_submission(test_df[['id', 'text']])` run
        100% standalone on raw strings even when `fit` was supplied fused `@word-ontology` /
        `@markov-paths` state streams (`ontA_72`, `ontD_40`, `hm_s1_28`, `hm_s2_12`, `hm_s3a_10`)
        and/or `43`-channel (`23 + 12 + 8`) augmented normalized-time trajectories (`Fix #M2`).
        """
        extra_out: Dict[str, Sequence[np.ndarray]] = dict(extra_in) if extra_in is not None else {}
        missing = [k for k in self.extra_graphs_ if k not in extra_out]
        if missing and self.extra_stream_encoder_fn is not None:
            enc_custom = self.extra_stream_encoder_fn(pc.texts)
            for k_c, v_c in enc_custom.items():
                if k_c not in extra_out:
                    extra_out[k_c] = v_c
            missing = [k for k in self.extra_graphs_ if k not in extra_out]

        expected_traj_ch = int(self.twin_coupler.z_mu_.shape[2]) if self.twin_coupler.is_fitted_ else pc.Z_traj.shape[2]
        need_traj_aug = pc.Z_traj.shape[2] < expected_traj_ch
        if need_traj_aug and self.traj_augment_fn is not None:
            z_aug = self.traj_augment_fn(pc.texts, pc.Z_traj)
            pc = PrecomputedMarkovSequences(
                texts=pc.texts, seqs_58=pc.seqs_58, seqs_macro9=pc.seqs_macro9,
                seqs_prag28=pc.seqs_prag28, seqs_rhet12=pc.seqs_rhet12,
                Z_traj=np.asarray(z_aug, dtype=np.float32),
            )
            need_traj_aug = pc.Z_traj.shape[2] < expected_traj_ch

        if not missing and not need_traj_aug:
            return pc, extra_out

        plugins = discover_sibling_markov_plugins()
        wmod = plugins.get("word_ontology_module")
        hmod = plugins.get("hierarchical_markov_module")

        need_wo = need_traj_aug or any(k in ("ontA_72", "ontD_40") for k in missing)
        if need_wo and wmod is not None:
            pretok = [wmod.pretokenize_passage(t) for t in pc.texts]
            aut_a = wmod.OntologyAPragmaticAutomaton()
            seqs_a = extra_out.get("ontA_72")
            if seqs_a is None and ("ontA_72" in missing or need_traj_aug):
                seqs_a = aut_a.encode_pretokenized_batch(pretok)
            if "ontA_72" in missing and seqs_a is not None:
                extra_out["ontA_72"] = seqs_a

            aut_d = wmod.OntologyDSubwordCadenceAutomaton()
            seqs_d = extra_out.get("ontD_40")
            if seqs_d is None and ("ontD_40" in missing or need_traj_aug):
                seqs_d = aut_d.encode_pretokenized_batch(pretok)
            if "ontD_40" in missing and seqs_d is not None:
                extra_out["ontD_40"] = seqs_d

            if need_traj_aug and seqs_a is not None and seqs_d is not None:
                z_a = wmod.extract_normalized_time_trajectory(
                    seqs_a, aut_a.macro_group_ids, len(aut_a.macro_group_names), n_bins=self.n_traj_bins
                )
                z_d = wmod.extract_normalized_time_trajectory(
                    seqs_d, aut_d.macro_group_ids, len(aut_d.macro_group_names), n_bins=self.n_traj_bins
                )
                z_cat = np.concatenate([pc.Z_traj, z_a, z_d], axis=2).astype(np.float32)
                if z_cat.shape[2] == expected_traj_ch:
                    pc = PrecomputedMarkovSequences(
                        texts=pc.texts, seqs_58=pc.seqs_58, seqs_macro9=pc.seqs_macro9,
                        seqs_prag28=pc.seqs_prag28, seqs_rhet12=pc.seqs_rhet12,
                        Z_traj=z_cat,
                    )

        if any(k in ("hm_s1_28", "hm_s2_12", "hm_s3a_10") for k in missing) and hmod is not None:
            parsed = [hmod.parse_hierarchical_passage(t) for t in pc.texts]
            if "hm_s2_12" in missing:
                extra_out["hm_s2_12"] = [
                    p.macro_states if len(p.macro_states) > 0 else np.array([8], dtype=np.int16)
                    for p in parsed
                ]
            if "hm_s3a_10" in missing:
                extra_out["hm_s3a_10"] = [
                    p.arg_states if len(p.arg_states) > 0 else np.array([0], dtype=np.int16)
                    for p in parsed
                ]
            if "hm_s1_28" in missing:
                extra_out["hm_s1_28"] = [
                    np.concatenate(p.sent_word_states) if p.sent_word_states else np.array([0, 27], dtype=np.int16)
                    for p in parsed
                ]

        return pc, extra_out

    def precompute_split_passage_cache(
        self,
        texts_ev: Sequence[Any],
        precomputed_ev: Optional[PrecomputedMarkovSequences] = None,
        extra_state_streams_ev: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        """
        Precomputes 100% single-passage (`0` `groups_blind` dependence!) graph packs & trajectories
        ONCE for an evaluation split (`va` or `te`) so arbitrary layout sub-draws (`m=18, Uneven, m=12, m=6, m=1`)
        score in `< 2 ms` with bitwise parity to `predict_all_rungs`!
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit before precompute_split_passage_cache.")
        pc = precomputed_ev if precomputed_ev is not None else precompute_multiscale_sequences(texts_ev, n_traj_bins=self.n_traj_bins)
        pc, resolved_extra_ev = self._auto_populate_extra_and_traj(pc, extra_state_streams_ev)
        shared_psi_ev = self.shared_psi_extractor_._build_psi(pc.texts, fit=False)

        graph_packs = [
            self.g_58.precompute_passage_pack(pc.texts, pc.seqs_58, precomputed_psi_ev=shared_psi_ev),
            self.g_prag28.precompute_passage_pack(pc.texts, pc.seqs_prag28, precomputed_psi_ev=shared_psi_ev),
            self.g_macro9.precompute_passage_pack(pc.texts, pc.seqs_macro9, precomputed_psi_ev=shared_psi_ev),
            self.g_rhet12.precompute_passage_pack(pc.texts, pc.seqs_rhet12, precomputed_psi_ev=shared_psi_ev),
        ]
        extra_packs = []
        for s_name, gx in sorted(self.extra_graphs_.items()):
            if s_name not in resolved_extra_ev:
                raise ValueError(f"Missing extra state stream '{s_name}'.")
            extra_packs.append((s_name, gx, gx.precompute_passage_pack(pc.texts, resolved_extra_ev[s_name], precomputed_psi_ev=shared_psi_ev)))
        return {
            "texts": pc.texts,
            "Z_traj": pc.Z_traj,
            "graph_packs": graph_packs,
            "extra_packs": extra_packs,
        }

    def score_from_split_passage_cache(
        self,
        split_cache: Dict[str, Any],
        sub_idx: Optional[np.ndarray] = None,
        groups_blind: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, Any]:
        """Scores all 4 rungs + pairwise Soft-DTW twin edges from `split_cache` (`< 2 ms`, exact parity!)."""
        if sub_idx is None:
            texts_s = split_cache["texts"]
            Z_s = split_cache["Z_traj"]
        else:
            ii = np.asarray(sub_idx, dtype=np.int64)
            texts_s = [split_cache["texts"][int(i)] for i in ii.tolist()]
            Z_s = split_cache["Z_traj"][ii]

        n = len(texts_s)
        if groups_blind is None:
            _, grps, coh = self.clusterer.predict_clusters(texts_s)
        else:
            grps = [list(g) for g in groups_blind]
            coh = np.ones(len(grps), dtype=np.float64)

        g_objs = [self.g_58, self.g_prag28, self.g_macro9, self.g_rhet12]
        base_4 = [g_objs[k].transform_from_passage_pack(split_cache["graph_packs"][k], grps, sub_idx=sub_idx) for k in range(4)]
        d58, dp28, dm9, _ = base_4
        all_packs = list(base_4)
        for _, gx, p_ex in split_cache["extra_packs"]:
            all_packs.append(gx.transform_from_passage_pack(p_ex, grps, sub_idx=sub_idx))

        single_grps = [[i] for i in range(n)]
        zeros_ctx = np.zeros((n, 2), dtype=np.float32)

        def _chunked_perm(S_in: np.ndarray) -> np.ndarray:
            out_m = np.zeros_like(S_in, dtype=np.float64)
            sm_g = [g for g in grps if len(g) < 14]
            bg_g = [g for g in grps if len(g) >= 14]
            if sm_g:
                Ms = batched_subset_permanent_marginals(S_in, sm_g, tau=self.perm_tau, dtype=np.float32)
                for g in sm_g:
                    ii = np.asarray(g, dtype=np.int64)
                    out_m[ii] = Ms[ii]
            for st in range(0, len(bg_g), 16):
                ch = bg_g[st : st + 16]
                Mc = batched_subset_permanent_marginals(S_in, ch, tau=self.perm_tau, dtype=np.float32)
                for g in ch:
                    ii = np.asarray(g, dtype=np.int64)
                    out_m[ii] = Mc[ii]
            return out_m

        lp_r0_d = self.head_r0_.predict_log_proba(d58["Theta_raw"], zeros_ctx, single_grps)
        S_r0 = (self.w_r0_[0] * d58["ll_standard"] + self.w_r0_[1] * lp_r0_d) / self.tau_r0_
        M_r0 = _chunked_perm(S_r0)

        X_abs_r1 = np.hstack([p["X_abs_raw"] for p in all_packs])
        lp_r1_d = self.head_r1_.predict_log_proba(X_abs_r1, zeros_ctx, single_grps)
        r1_st = [p["ll_hodge_only"] for p in all_packs] + [lp_r1_d]
        S_r1 = sum(float(self.w_r1_[k]) * r1_st[k] for k in range(len(r1_st))) / self.tau_r1_
        M_r1 = _chunked_perm(S_r1)

        X_abs_r2 = np.hstack([p["X_abs_cf"] for p in all_packs] + [p["ll_hodge_path_fwl"] for p in all_packs])
        X_ctx_r2 = np.hstack([p["X_ctx_fwl"] for p in all_packs])
        lp_r2_d = self.head_r2_.predict_log_proba(X_abs_r2, X_ctx_r2, grps)
        r2_st = [p["ll_hodge_path_fwl"] for p in all_packs] + [lp_r2_d]
        S_r2 = sum(float(self.w_r2_[k]) * r2_st[k] for k in range(len(r2_st))) / self.tau_r2_
        M_r2 = _chunked_perm(S_r2)

        aux_vort_ev = np.hstack([d58["Curl_raw"], dp28["Curl_raw"], dm9["Curl_raw"], S_r2.astype(np.float32)])
        e_idx, eu, ev, sc_28, pair_fn = self.twin_coupler.score_edges(Z_s, aux_vort_ev, grps)
        M_r3 = apply_hodge_projected_twin_edge_update(
            M_r2, grps, pair_fn, self.twin_coupler.gamma_lu_,
            scale_weight=self.twin_edge_scale, allow_partial=True, ambiguity_min=0.03,
        )
        return {
            "groups": grps,
            "cohesions": coh,
            "S_rung0": S_r0.astype(np.float32),
            "S_rung1": S_r1.astype(np.float32),
            "S_rung2": S_r2.astype(np.float32),
            "M_rung0": M_r0,
            "M_rung1": M_r1,
            "M_rung2": M_r2,
            "M_rung3": M_r3,
            "edge_index": e_idx,
            "edge_u": eu,
            "edge_v": ev,
            "edge_scores_28": sc_28,
            "pair_score_fn": pair_fn,
            "gamma_lookup": self.twin_coupler.gamma_lu_,
        }

    def predict_all_rungs(
        self,
        texts_ev: Sequence[Any],
        groups_blind: Optional[Sequence[Sequence[int]]] = None,
        precomputed_ev: Optional[PrecomputedMarkovSequences] = None,
        extra_state_streams_ev: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates all 4 incremental innovation rungs + pairwise Soft-DTW twin edge potentials
        strictly from unseen `texts_ev` (`0` `prompt_id` input!).
        """
        sp_cache = self.precompute_split_passage_cache(
            texts_ev, precomputed_ev=precomputed_ev, extra_state_streams_ev=extra_state_streams_ev
        )
        return self.score_from_split_passage_cache(sp_cache, sub_idx=None, groups_blind=groups_blind)

    @staticmethod
    def decode_injective_group_predictions(
        M_probs: np.ndarray,
        groups: Sequence[Sequence[int]],
        class_names: Sequence[str] = SORTED_18_MODELS,
    ) -> np.ndarray:
        """Decodes per-cluster mutually-exclusive assignments via Hungarian matching (`argmax` on singletons)."""
        n = M_probs.shape[0]
        pred_idx = np.argmax(M_probs, axis=1).astype(np.int64)
        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            if len(ii) >= 2:
                rr, cc = linear_sum_assignment(-M_probs[ii])
                for r_loc, c_id in zip(rr, cc):
                    pred_idx[ii[r_loc]] = int(c_id)
        return np.array([str(class_names[int(c)]) for c in pred_idx], dtype=object)

    def predict_kaggle_submission(
        self,
        test_df: pd.DataFrame,
        rung: int = 3,
    ) -> pd.DataFrame:
        """
        Strict Kaggle black-box inference contract:
          `test_df[['id', 'text']] -> submission_df[['id', 'model']]` (`0` `prompt_id`, `0` label columns!).
        Evaluates in canonical `id`-blind text-sorted order and scatters back to `test_df` row order so
        `float32` bitmask-DP summation and tie-breaking are 100% row-permutation invariant!
        """
        if not isinstance(test_df, pd.DataFrame) or list(test_df.columns) != ["id", "text"]:
            raise ValueError(f"Expected test_df with exact columns ['id', 'text'], got {list(test_df.columns)}")
        n = len(test_df)
        if n == 0:
            return pd.DataFrame({"id": pd.Series(dtype=object), "model": pd.Series(dtype=object)})

        raw_texts = test_df["text"].tolist()
        clean_for_sort = sanitize_texts(raw_texts)
        canon_ord = np.array(sorted(range(n), key=lambda i: clean_for_sort[i]), dtype=np.int64)
        sorted_texts = [raw_texts[int(i)] for i in canon_ord.tolist()]

        out = self.predict_all_rungs(sorted_texts)
        M_sel = out[f"M_rung{int(np.clip(rung, 0, 3))}"]
        preds_sorted = self.decode_injective_group_predictions(M_sel, out["groups"], SORTED_18_MODELS)

        preds = np.empty(n, dtype=object)
        preds[canon_ord] = preds_sorted
        sub_df = pd.DataFrame({"id": test_df["id"].to_numpy().copy(), "model": preds})
        validate_kaggle_submission_df(sub_df, test_df, SORTED_18_MODELS)
        return sub_df
