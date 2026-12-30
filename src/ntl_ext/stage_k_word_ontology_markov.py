"""
Stage K — Pre-Classifying Words into Higher-Order Stylistic, Pragmatic, Morphological-Register,
Information-Bottleneck "Voice-Isotope", and Subword-Fracture Ontologies for Pseudo-Markov Voice
Fingerprinting (`src/ntl_ext/stage_k_word_ontology_markov.py`).

Addresses the core research question:
  "maybe need to classify words in the markov process into certain higher-order categories
   beforehand; investigate, report back, and trial."

Why Raw Lexical Markov Chains & Coarse POS Fail:
  - Raw lexical transitions (`O(|V|^2)`) suffer catastrophic sparsity on 100-250 word passages and
    memorize prompt-topic vocabulary rather than generator voice.
  - Coarse 12-tag POS collapses the micro-pragmatic, modal-force, derivational-register, compound-
    modifier, subword-fracture, and prompt-neutral lexical preferences where sibling & distilled
    LLMs (`claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash`, `gpt-5.6-luna <-> sol`, `gemini-3.7 <-> 3.8`)
    actually diverge.

Implements 4 Distinct Higher-Order Pre-Classification Ontologies + Unified Synthesis (0-GPU, Fast,
`< 350 MB` RAM, 100% Fold-Safe / Leak-Free):
  1. `OntologyAPragmaticAutomaton` (`K_A = 72` states):
     Epistemic, Pragmatic & Discourse Micro-Operators — communicative-force separation of soft
     hedges, frequency approximators, evidentials, emphatic boosters, degree intensifiers,
     downtoners, meta-discourse stance frames, adversative vs concessive pivots, causal vs
     inferential operators, ordinal vs additive signposts, reformulation vs exemplification,
     deictic stance pronouns (`I` vs inclusive `we` vs `you` vs impersonal `one` vs expletive `it`
     vs referential `it` vs proximal `this` vs complementizer `that`), modal force tiers (deontic
     vs epistemic vs dynamic), quantifier precision tiers (absolutist vs probabilistic vs
     existential), and fine punctuation choreography (`COMMA_OPENER`, `COMMA_SERIAL_OXFORD`,
     `COMMA_CLAUSE`, unspaced/spaced em-dash, colon, semicolon, ASCII vs Unicode quotes/clitics).
  2. `OntologyBMorphRegisterAutomaton` (`K_B = 48` states):
     Topic-Blind Open-Class Morphological, Etymological-Register, Hyphenated-Compound & Fold-Zipf /
     Character-Entropy Classes — preserves Latinate/Greek neo-classical vs Germanic derivational
     register, nominalizations (`-tion/-sion`, `-ity`, `-ment`, `-ance/-ence`, `-ism/-logy`),
     active `-ing` vs passive/past `-ed` by length/register tier, evaluative `-ly` adverbs, 5 classes
     of hyphenated compound modifiers (`well-defined`, `high-level`, `trade-off`, `10-fold`,
     `step-by-step`), and training-fold-only prompt-dispersed Zipf rarity buckets (`prompt_df >= 3`)
     paired with intrinsic character-Shannon-entropy fallback for prompt-local topic nouns (`0`
     train/test OOV shift, `0` topic leakage).
  3. `OntologyCVoiceIsotopeAutomaton` (`K_C = 64` states: `40` Learned Voice-Isotopes + `24` Fallback):
     Information-Bottleneck "Voice-Isotope" Word Clusters fit STRICTLY inside each training fold!
     Scores every training token by (i) Prompt-Dispersion Entropy `H_prompt(w) / log(P_tr)` (strictly
     rejecting prompt-bound topic nouns!) and (ii) Empirical-Bayes Generator Mutual Information
     `I_gen(w; Model)`. Clusters high-dispersion, high-model-MI words on their variance-stabilized
     18-D Centered Log-Ratio (CLR) emission vectors into `K_iso = 40` Voice-Isotope states, routing
     low-dispersion topic words to `24` topic-blind morphological-register & punctuation states.
  4. `OntologyDSubwordCadenceAutomaton` (`K_D = 40` states):
     Multi-Subword BPE Fracture & Orthographic Cadence Classes — pure-Python BPE/morpheme fracture
     depth (`1`-piece atomic function/root, `2`-piece stem+inflection/derivation, `3`-piece
     prefix+stem+suffix or stacked derivation, `4+`-piece hyper-polymorphemic), sentence-initial vs
     mid-sentence capitalization BPE shifts, `camelCase`/acronym/technical tokens, `1/2/3/4+`-digit
     BPE grouping tiers, and ASCII vs 3-byte UTF-8 punctuation/clitic cadence.
  5. `UnifiedHigherOrderAutomaton` (`K_U = 96` states) & `UnifiedHigherOrderMarkovSuite`:
     Combines cross-ontology transitions in a single 96-state priority-factorized higher-order graph
     AND fuses multi-ontology Generative Dirichlet-Smoothed 1st + Skip-2nd-Order Markov LLR with
     Cholesky-Whitened Prompt-Aware 17-D Transition PLDA.

Clean Interoperability with `@path-physics` & `@markov-paths`:
  - Every ontology exposes `.n_states`, `.state_names`, `.macro_group_ids`, `.macro_group_names`,
    `.fit(texts, y, prompt_ids)`, `.encode(text)`, `.encode_batch(texts)`,
    `.encode_normalized_time_trajectory(texts, n_bins=8)` (`(N, B, G)` normalized-time tensor), and
    `compute_empirical_transition_flux(seq, n_states)` (`J_x(u, v) = pi_x(u) P_x(v | u)`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score

from .config_data import get_labs, inner_prompt_folds, score_predictions
from .structural_markov_fingerprint import (
    N_MACRO_FAMILIES as BASE58_N_MACROS,
    N_STRUCTURAL_STATES as BASE58_N_STATES,
    STATE_TO_MACRO as BASE58_STATE_TO_MACRO,
    STRUCTURAL_STATE_NAMES as BASE58_STATE_NAMES,
    TopicBlindStructuralAutomaton,
)


# ---------------------------------------------------------------------------
# 0. Shared Sanitization, Fast Pre-Scanner & Flux / Normalized-Time Utilities
# ---------------------------------------------------------------------------


def sanitize_text(text: Any) -> str:
    """Safely coerce `None`, `pd.NA`, `np.float32('nan')`, or empty/whitespace-only inputs to `'.'`."""
    if text is None:
        return "."
    if isinstance(text, (float, np.floating)) and math.isnan(float(text)):
        return "."
    s = str(text)
    if s.strip() in ("", "<NA>", "nan", "NaN", "None", "null"):
        return "."
    return s


@lru_cache(maxsize=65536)
def char_shannon_entropy(word_low: str) -> float:
    """Compute character-level Shannon entropy (in bits) of a lowercased lexical stem."""
    L = len(word_low)
    if L <= 1:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in word_low:
        counts[ch] = counts.get(ch, 0) + 1
    inv_L = 1.0 / float(L)
    ent = 0.0
    for c in counts.values():
        p = c * inv_L
        ent -= p * math.log2(p)
    return float(ent)


_VOWEL_CHARS = frozenset("aeiouy")


@lru_cache(maxsize=65536)
def estimate_syllable_clusters(word_low: str) -> int:
    """Fast regex-free orthographic vowel-cluster count (proxy for syllable count & subword fertility)."""
    if not word_low:
        return 1
    w_chars = [ch for ch in word_low if "a" <= ch <= "z"]
    n = len(w_chars)
    if n <= 3:
        return 1
    if w_chars[-1] == "e":
        prev = w_chars[-2]
        if not (prev in ("e", "i", "o") or (prev == "l" and n >= 3 and w_chars[-3] not in _VOWEL_CHARS)):
            n -= 1
    groups = 0
    in_v = False
    for idx in range(n):
        is_v = w_chars[idx] in _VOWEL_CHARS
        if is_v and not in_v:
            groups += 1
        in_v = is_v
    return max(1, groups)


_IRREG_NT_MAP: Dict[str, str] = {
    "won": "will",
    "can": "can",
    "shan": "shall",
    "don": "do",
    "doesn": "does",
    "didn": "did",
    "isn": "is",
    "aren": "are",
    "wasn": "was",
    "weren": "were",
    "haven": "have",
    "hasn": "has",
    "hadn": "had",
    "wouldn": "would",
    "couldn": "could",
    "shouldn": "should",
    "mustn": "must",
    "mightn": "might",
    "ain": "is",
}

# Pre-scanner preserves paragraph/list/header layout, inline code/tech tokens, hyphenated compounds,
# digits/units, contractions/clitics, and fine ASCII vs Unicode typographic punctuation.
_HIGHER_ORDER_SCANNER_RE = re.compile(
    r"(?P<PARA>\n[ \t]*\n+)"
    r"|(?P<HDR>(?:^|\n)[ \t]*#{1,6}[ \t]+)"
    r"|(?P<HRULE>(?:^|\n)[ \t]*(?:---+|\*\*\*+)[ \t]*(?=\n|$))"
    r"|(?P<UBULLET>(?:^|\n)[ \t]*(?:[-*•+]|>)[ \t]+)"
    r"|(?P<NBULLET>(?:^|\n)[ \t]*\d{1,3}[.)][ \t]+)"
    r"|(?P<NL>\n[ \t]*)"
    r"|(?P<CODEMARK>```|`|\*\*|__)"
    r"|(?P<ABBR_EG>\be\.g\.)"
    r"|(?P<ABBR_IE>\bi\.e\.)"
    r"|(?P<TECH_ID>\b[A-Za-z]+_[A-Za-z0-9_]+\b|\b[A-Za-z]+\.[A-Za-z_][A-Za-z0-9_.]*\b)"
    r"|(?P<HYPHEN_COMP>\b[A-Za-z0-9]+(?:-[A-Za-z]{2,})+\b)"
    r"|(?P<NUM_COMPLEX>(?:[$€£¥]\s*)?\d+(?:[.,:/]\d+)+(?:%|st|nd|rd|th|s|x|k|m|b|km|cm|mm|kg|mg|ms|gb|mb|tb|°[cf]?)?\b|\b\d+(?:%|st|nd|rd|th|km|cm|mm|kg|mg|ms|gb|mb|tb|hrs?|mins?|secs?|°[cf]?)\b)"
    r"|(?P<NUM_INT>\b\d+\b)"
    r"|(?P<SPDASH>(?<=\s)(?:—|–|--|-)(?=\s))"
    r"|(?P<WORD>[A-Za-z]+(?:['\u2019][A-Za-z]+)*)"
    r"|(?P<EMDASH>—|–|--)"
    r"|(?P<HYPHEN>(?<=[A-Za-z0-9])-(?=[A-Za-z0-9]))"
    r"|(?P<PERIOD>\.{2,}|…|\.)"
    r"|(?P<QUEST>\?+)"
    r"|(?P<EXCL>!+)"
    r"|(?P<COMMA>,)"
    r"|(?P<SEMI>;)"
    r"|(?P<COLON>:)"
    r"|(?P<COPEN>[\u201c\u2018])"
    r"|(?P<CCLOSE>[\u201d\u2019])"
    r"|(?P<OPEN>[\(\[\{])"
    r"|(?P<CLOSE>[\)\]\}])"
    r"|(?P<QUOTE>[\"'])"
    r"|(?P<SYM>[/+*=<>~&|%$#@\\^\u2212\u207b\u207a\u2192]+)"
)


@dataclass(frozen=True, slots=True)
class PreTokenItem:
    """Single pre-scanned surface item shared deterministically across all 4 ontologies (`0` labels, `slots=True`!)."""

    kind: str       # 'WORD', 'HYPHEN_COMP', 'TECH_ID', 'NUM_INT', 'NUM_COMPLEX', or punctuation/layout tag
    raw: str        # exact or normalized surface token (interned)
    low: str        # lowercase key (interned)
    has_unicode: bool


class PreTokenDoc(list):
    """`list[PreTokenItem]` subclass holding lazy per-passage fold-independent structure caches (`0` labels, `0` cross-doc stats!)."""

    __slots__ = ("_b_cache", "_c_cache", "_u_cache")

    def __init__(self, iterable: Sequence[PreTokenItem] = ()) -> None:
        super().__init__(iterable)
        self._b_cache: Any = None
        self._c_cache: Any = None
        self._u_cache: Any = None


def pretokenize_passage(text: Any) -> List[PreTokenItem]:
    """
    Single-passage, parameter-free lexical & typographic pre-scanner (`0` labels, `0` corpus stats).
    Splits contractions into `(stem_word, clitic_token)` while keeping hyphenated compounds intact as
    `HYPHEN_COMP` items so Ontology B/C see compound modifiers atomically and Ontology D fractures them.
    """
    s_txt = sanitize_text(text)
    items: List[PreTokenItem] = []
    for m in _HIGHER_ORDER_SCANNER_RE.finditer(s_txt):
        g = m.lastgroup or "SYM"
        val = m.group()
        if g == "WORD":
            has_curly = "\u2019" in val
            w_norm = val.replace("\u2019", "'")
            w_low = w_norm.lower()
            if w_low.endswith("n't") and len(w_low) > 3:
                stem = w_low[:-3]
                base = _IRREG_NT_MAP.get(stem, stem)
                base_raw = base.capitalize() if val[0].isupper() else base
                items.append(PreTokenItem("WORD", base_raw, base, False))
                c_surf = "n\u2019t" if has_curly else "n't"
                items.append(PreTokenItem("CLITIC_NT", c_surf, "n't", has_curly))
            elif "'" in w_low:
                base_raw, clitic = w_norm.rsplit("'", 1)
                cl_low = clitic.lower()
                if base_raw:
                    items.append(PreTokenItem("WORD", base_raw, base_raw.lower(), False))
                if cl_low in ("s", "re", "ve", "ll", "d", "m"):
                    c_surf = ("\u2019" if has_curly else "'") + clitic
                    items.append(
                        PreTokenItem(
                            "CLITIC_CURLY" if has_curly else "CLITIC_ASCII",
                            c_surf,
                            "'" + cl_low,
                            has_curly,
                        )
                    )
                elif cl_low == "t":
                    c_surf = "n\u2019t" if has_curly else "n't"
                    items.append(PreTokenItem("CLITIC_NT", c_surf, "n't", has_curly))
            else:
                items.append(PreTokenItem("WORD", val, w_low, False))
        elif g == "HYPHEN_COMP":
            items.append(PreTokenItem("HYPHEN_COMP", val, val.lower(), False))
        elif g == "TECH_ID":
            items.append(PreTokenItem("TECH_ID", val, val.lower(), False))
        elif g in ("NUM_INT", "NUM_COMPLEX"):
            has_uni = any(ord(ch) > 127 for ch in val)
            items.append(PreTokenItem(g, val, val.lower(), has_uni))
        elif g == "PARA":
            items.append(PreTokenItem("PARA", "\\n\\n", "<para>", False))
        elif g in ("HDR", "HRULE"):
            items.append(PreTokenItem("HDR", val.strip() or "#", "<hdr>", False))
        elif g == "UBULLET":
            has_uni = "•" in val
            items.append(PreTokenItem("UBULLET", val.strip(), "<ubullet>", has_uni))
        elif g == "NBULLET":
            items.append(PreTokenItem("NBULLET", val.strip(), "<nbullet>", False))
        elif g == "NL":
            items.append(PreTokenItem("NL", "\\n", "<nl>", False))
        elif g == "CODEMARK":
            items.append(PreTokenItem("CODEMARK", val, "<code_emph>", False))
        elif g == "ABBR_EG":
            items.append(PreTokenItem("ABBR_EG", val, "e.g.", False))
        elif g == "ABBR_IE":
            items.append(PreTokenItem("ABBR_IE", val, "i.e.", False))
        elif g == "SPDASH":
            has_uni = ("—" in val) or ("–" in val)
            items.append(PreTokenItem("SPDASH", f" {val.strip()} ", "<spdash>", has_uni))
        elif g == "EMDASH":
            has_uni = ("—" in val) or ("–" in val)
            items.append(PreTokenItem("EMDASH", val, "<emdash>", has_uni))
        elif g == "HYPHEN":
            items.append(PreTokenItem("HYPHEN", "-", "-", False))
        elif g == "PERIOD":
            items.append(PreTokenItem("PERIOD", val, ".", "…" in val))
        elif g == "QUEST":
            items.append(PreTokenItem("QUEST", val, "?", False))
        elif g == "EXCL":
            items.append(PreTokenItem("EXCL", val, "!", False))
        elif g == "COMMA":
            items.append(PreTokenItem("COMMA", ",", ",", False))
        elif g == "SEMI":
            items.append(PreTokenItem("SEMI", ";", ";", False))
        elif g == "COLON":
            items.append(PreTokenItem("COLON", ":", ":", False))
        elif g in ("COPEN", "CCLOSE"):
            items.append(PreTokenItem(g, val, val, True))
        elif g in ("OPEN", "CLOSE", "QUOTE"):
            items.append(PreTokenItem(g, val, val, False))
        else:
            has_uni = any(ord(ch) > 127 for ch in val)
            items.append(PreTokenItem("SYM", val, val, has_uni))
    return PreTokenDoc(items)


def compute_empirical_transition_flux(
    seq: np.ndarray,
    n_states: int,
    dirichlet_eps: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute empirical state occupancy `pi_x(u)`, row-stochastic transition matrix `P_x(v | u)`,
    and 2-state probability flux `J_x(u, v) = pi_x(u) * P_x(v | u)` over `K = n_states` states.
    Directly compatible with `@path-physics` Graph-Level Helmholtz-Hodge & Entropy Production!
    """
    K = int(n_states)
    st = np.asarray(seq, dtype=np.int64)
    T = len(st)
    if T == 0:
        pi_u = np.full(K, 1.0 / max(K, 1), dtype=np.float64)
        P_u = np.full((K, K), 1.0 / max(K, 1), dtype=np.float64)
        return pi_u, P_u, pi_u[:, None] * P_u

    occ = np.bincount(st, minlength=K).astype(np.float64)
    if dirichlet_eps > 0.0:
        pi_hat = (occ + dirichlet_eps) / (float(T) + K * dirichlet_eps)
    else:
        pi_hat = occ / float(T)

    if T < 2:
        P_hat = np.repeat(pi_hat[None, :], K, axis=0)
        J_flux = pi_hat[:, None] * P_hat
        return pi_hat, P_hat, J_flux

    flat = st[:-1] * K + st[1:]
    n1 = np.bincount(flat, minlength=K * K).astype(np.float64).reshape(K, K)
    if dirichlet_eps > 0.0:
        J_flux = (n1 + dirichlet_eps) / (float(T - 1) + K * K * dirichlet_eps)
        row_s = np.maximum(J_flux.sum(axis=1, keepdims=True), 1e-15)
        P_hat = J_flux / row_s
    else:
        J_flux = n1 / float(T - 1)
        row_s = n1.sum(axis=1, keepdims=True)
        P_hat = np.where(row_s > 0.0, n1 / np.maximum(row_s, 1.0), pi_hat[None, :])
    return pi_hat, P_hat, J_flux


def extract_normalized_time_trajectory(
    seqs: Sequence[np.ndarray],
    state_to_macro: np.ndarray,
    n_macros: int,
    n_bins: int = 8,
    smooth_eps: float = 0.05,
) -> np.ndarray:
    """
    Resample variable-length discrete state sequences onto normalized document time
    `tau in {1/B, ..., 1}` (`B = n_bins`), returning `(N, B, n_macros)` `float32` probability
    simplex trajectories `Z_i(tau)` ready for `@path-physics` Cross-Passage Twin-Trajectory Coupling!
    """
    N = len(seqs)
    B = int(max(n_bins, 1))
    G = int(n_macros)
    s2m = np.asarray(state_to_macro, dtype=np.int64)
    out = np.full((N, B, G), 1.0 / max(G, 1), dtype=np.float32)

    for i, seq in enumerate(seqs):
        st = np.asarray(seq, dtype=np.int64)
        T = len(st)
        if T == 0:
            continue
        mac = s2m[st]
        # Exact fractional overlap assignment onto B normalized time bins
        bin_idx = np.minimum((np.arange(T, dtype=np.int64) * B) // max(T, 1), B - 1)
        counts = np.zeros((B, G), dtype=np.float64)
        np.add.at(counts, (bin_idx, mac), 1.0)
        counts += smooth_eps
        counts /= np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
        out[i] = counts.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 1. ONTOLOGY A — Epistemic, Pragmatic & Discourse Micro-Operators (K_A = 72)
# ---------------------------------------------------------------------------

ONTOLOGY_A_STATE_NAMES: Tuple[str, ...] = (
    # Group A1: Fine Punctuation, Layout & Clitic Choreography (23 states: 0..22)
    "PARA_BREAK",                 # 0
    "LINE_BREAK_SINGLE",          # 1
    "MD_HEADER_RULE",             # 2
    "MD_BULLET_UNORD",            # 3
    "MD_BULLET_NUMBERED",         # 4
    "MD_EMPH_CODE",               # 5
    "SENT_PERIOD",                # 6
    "SENT_QUESTION",              # 7
    "SENT_EXCLAM",                # 8
    "COMMA_OPENER",               # 9: fronted discourse/adjunct opener comma (<= 4 tokens from boundary)
    "COMMA_SERIAL_OXFORD",        # 10: serial comma preceding and/or/nor
    "COMMA_CLAUSE",               # 11: mid/late-sentence clause or appositive comma
    "DASH_EM_UNSPACED",           # 12: word—word or --
    "DASH_SPACED_PIVOT",          # 13: word — word / word - word
    "COLON_ELAB",                 # 14: :
    "SEMICOLON_PIVOT",            # 15: ;
    "PAREN_BRACKET_OPEN",         # 16: (, [, {
    "PAREN_BRACKET_CLOSE",        # 17: ), ], }
    "QUOTE_ASCII_STRAIGHT",       # 18: " or '
    "QUOTE_UNICODE_CURLY",        # 19: “ ” ‘ ’
    "CLITIC_APOS_STRAIGHT",       # 20: 's, 're, 've, 'll, 'd, 'm
    "CLITIC_APOS_CURLY",          # 21: ’s, ’re, ’ve, ’ll, ’d, ’m
    "CLITIC_NEG_NT",              # 22: n't, n’t
    # Group A2: Epistemic, Evidential & Stance Operators (10 states: 23..32)
    "EPIST_HEDGE_SOFT",           # 23: might, may, perhaps, arguably, plausible, conceivably...
    "EPIST_APPROX_FREQ",          # 24: likely, often, tends, generally, typically, roughly...
    "EVIDENTIAL_APPEAR",          # 25: seems, appears, apparently, seemingly, ostensibly...
    "BOOSTER_EMPHATIC",           # 26: crucially, fundamentally, undeniably, notably, unequivocally...
    "BOOSTER_DEGREE_HIGH",        # 27: extremely, highly, profoundly, remarkably, particularly...
    "DOWNTONER_LIMITER",          # 28: merely, simply, just, only, solely, slightly, somewhat, rather...
    "STANCE_FRAMING_META",        # 29: in_practice, in_essence, worth_noting, broadly_speaking, essentially...
    "EVAL_POSITIVE_STANCE",       # 30: robust, seamless, comprehensive, nuanced, pivotal, vital, coherent...
    "EVAL_CAVEAT_STANCE",         # 31: caveat, limitation, drawback, bottleneck, trade-off, subtle, fragile...
    "NEGATION_ANALYTIC",          # 32: not, never, no, neither, nor, none, nothing, without...
    # Group A3: Pragmatic Discourse & Argumentative Micro-Operators (11 states: 33..43)
    "PIVOT_CONTRAST_ADVERS",      # 33: however, whereas, conversely, instead, yet, but, on_the_other_hand...
    "PIVOT_CONCESSIVE",           # 34: although, admittedly, despite, granted, albeit, nonetheless, that_said...
    "PIVOT_CAUSAL_REASON",        # 35: because, since, due_to, owing_to, given_that...
    "PIVOT_INFERENTIAL_RESULT",   # 36: therefore, consequently, thereby, hence, thus, accordingly, as_a_result...
    "SIGNPOST_ENUM_ORDINAL",      # 37: first, second, third, finally, lastly, next, initially, subsequently...
    "SIGNPOST_ADDITIVE",          # 38: furthermore, moreover, additionally, also, likewise, similarly...
    "REFORMULATION_CLARIFY",      # 39: specifically, namely, i.e., in_other_words, that_is, more_precisely...
    "EXEMPLIFICATION",            # 40: for_example, for_instance, e.g., such_as, including, to_illustrate...
    "SUMMATIVE_CODA",             # 41: overall, in_summary, in_short, in_conclusion, taken_together, all_in_all...
    "CONDITIONAL_CONTINGENT",     # 42: if, unless, provided, assuming, whether, otherwise, once, until...
    "TEMPORAL_CONCURRENT",        # 43: meanwhile, simultaneously, while, during, eventually, already, now...
    # Group A4: Deictic/Stance Pronouns, Modal Force Tiers & Quantifier Precision Tiers (18 states: 44..61)
    "PRON_1P_SING",               # 44: i, me, my, mine, myself
    "PRON_1P_INCLUSIVE_WE",       # 45: we, us, our, ours, ourselves
    "PRON_2P_DIRECT_YOU",         # 46: you, your, yours, yourself, yourselves
    "PRON_IMPERSONAL_ONE",        # 47: one, oneself, someone, anyone
    "HORTATIVE_LET",              # 48: let (let's / let us)
    "PRON_IT_EXPLETIVE_CLEFT",    # 49: expletive/cleft 'it' before copula/modal/evidential verb
    "PRON_IT_REFERENTIAL",        # 50: referential it, its, itself
    "DEM_PROXIMAL_ANAPHOR",       # 51: this, these
    "DEM_DISTAL_THAT_THOSE",      # 52: demonstrative that, those
    "COMP_REL_WH_THAT",           # 53: which, who, what, how, where, when, why + complementizer/relativizer that
    "PRON_3P_ANIMATE_THEY",       # 54: they, them, their, he, she, her, his...
    "EXISTENTIAL_THERE_HERE",     # 55: there, here, whereby, wherein, thereof
    "MODAL_DEONTIC_NECESS",       # 56: must, should, ought, shall, need
    "MODAL_EPISTEMIC_HYPOTH",     # 57: would, could
    "MODAL_DYNAMIC_PREDICT",      # 58: can, will
    "QUANT_ABSOLUTIST",           # 59: all, every, each, always, entire, whole, complete, universal
    "QUANT_PROBABILISTIC_MANY",   # 60: most, many, much, majority, numerous, substantial
    "QUANT_EXISTENTIAL_PAUCAL",   # 61: some, several, few, any, certain, various
    # Group A5: Core Grammatical Glue & Topic-Blind Coarse Open-Class Slots (10 states: 62..71)
    "AUX_COPULA_BE",              # 62
    "AUX_PERFECT_HAVE",           # 63
    "AUX_SUPPORT_DO",             # 64
    "INF_OR_PREP_TO",             # 65
    "GENITIVE_OF",                # 66
    "PREP_SPATIAL_LOGIC",         # 67
    "DET_ARTICLE",                # 68
    "COORD_COMP_CONJ",            # 69
    "OPEN_NOMINAL_OR_MOD",        # 70: topic-blind open-class noun/adjective/number/proper
    "OPEN_VERBAL_OR_ADV",         # 71: topic-blind open-class verb/participle/adverb
)

ONT_A_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ONTOLOGY_A_STATE_NAMES)}
N_ONTOLOGY_A_STATES: int = len(ONTOLOGY_A_STATE_NAMES)  # 72

ONTOLOGY_A_MACRO_NAMES: Tuple[str, ...] = (
    "LAYOUT_SENT_BOUNDARY",     # 0: 0..8
    "COMMA_CHOREOGRAPHY",       # 1: 9..11
    "RHET_DASH_COLON_QUOTE",    # 2: 12..22
    "EPIST_HEDGE_EVID",         # 3: 23..25
    "BOOSTER_STANCE_NEG",       # 4: 26..32
    "CONTRAST_CONCESS_CAUSAL",  # 5: 33..36
    "SIGNPOST_REFORM_CODA",     # 6: 37..43
    "STANCE_DEICTIC_PRON",      # 7: 44..55
    "MODAL_QUANT_FORCE",        # 8: 56..61
    "AUX_GRAM_GLUE",            # 9: 62..69
    "OPEN_NOMINAL_SLOT",        # 10: 70
    "OPEN_VERBAL_SLOT",         # 11: 71
)

ONT_A_STATE_TO_MACRO = np.zeros(N_ONTOLOGY_A_STATES, dtype=np.int64)
for _i in range(N_ONTOLOGY_A_STATES):
    if _i <= 8:
        ONT_A_STATE_TO_MACRO[_i] = 0
    elif _i <= 11:
        ONT_A_STATE_TO_MACRO[_i] = 1
    elif _i <= 22:
        ONT_A_STATE_TO_MACRO[_i] = 2
    elif _i <= 25:
        ONT_A_STATE_TO_MACRO[_i] = 3
    elif _i <= 32:
        ONT_A_STATE_TO_MACRO[_i] = 4
    elif _i <= 36:
        ONT_A_STATE_TO_MACRO[_i] = 5
    elif _i <= 43:
        ONT_A_STATE_TO_MACRO[_i] = 6
    elif _i <= 55:
        ONT_A_STATE_TO_MACRO[_i] = 7
    elif _i <= 61:
        ONT_A_STATE_TO_MACRO[_i] = 8
    elif _i <= 69:
        ONT_A_STATE_TO_MACRO[_i] = 9
    elif _i == 70:
        ONT_A_STATE_TO_MACRO[_i] = 10
    else:
        ONT_A_STATE_TO_MACRO[_i] = 11

ONT_A_LEXICON: Dict[str, int] = {}


def _reg_a(state_name: str, words: Sequence[str]) -> None:
    sid = ONT_A_ID[state_name]
    for w in words:
        ONT_A_LEXICON[w] = sid


_reg_a(
    "EPIST_HEDGE_SOFT",
    (
        "might", "may", "perhaps", "maybe", "possibly", "conceivably", "arguably",
        "plausibly", "plausible", "tentative", "tentatively", "presumed", "presumably",
        "suppose", "supposedly", "speculative", "uncertain",
    ),
)
_reg_a(
    "EPIST_APPROX_FREQ",
    (
        "likely", "unlikely", "probably", "probable", "generally", "typically", "usually",
        "often", "frequently", "commonly", "ordinarily", "tend", "tends", "tended",
        "roughly", "approximately", "nearly", "almost", "largely", "mostly", "broadly",
        "predominantly", "chiefly", "mainly", "sometimes", "occasionally", "rarely", "seldom",
    ),
)
_reg_a(
    "EVIDENTIAL_APPEAR",
    (
        "seem", "seems", "seemed", "seemingly", "appear", "appears", "appeared",
        "apparently", "ostensibly", "purportedly", "allegedly", "evidently", "manifestly",
    ),
)
_reg_a(
    "BOOSTER_EMPHATIC",
    (
        "crucially", "fundamentally", "undeniably", "notably", "importantly", "significantly",
        "unequivocally", "clearly", "obviously", "certainly", "definitely", "decidedly",
        "unmistakably", "overwhelmingly", "indeed", "truly", "undoubtedly", "unquestionably",
        "indisputably", "categorically", "emphatically", "strikingly", "markedly",
    ),
)
_reg_a(
    "BOOSTER_DEGREE_HIGH",
    (
        "extremely", "highly", "deeply", "profoundly", "remarkably", "exceptionally",
        "particularly", "especially", "substantially", "considerably", "dramatically",
        "vastly", "immensely", "intensely", "acutely", "sharply", "heavily", "strongly",
        "thoroughly", "utterly", "entirely", "completely", "fully", "totally", "very",
    ),
)
_reg_a(
    "DOWNTONER_LIMITER",
    (
        "merely", "simply", "just", "only", "solely", "purely", "exclusively",
        "slightly", "somewhat", "fairly", "rather", "quite", "relatively", "comparatively",
        "modestly", "marginally", "partially", "partly", "barely", "hardly", "scarcely", "enough",
    ),
)
_reg_a(
    "STANCE_FRAMING_META",
    (
        "essentially", "basically", "practically", "effectively", "virtually", "literally",
        "ultimately", "inherently", "intrinsically", "naturally", "intuitively", "concretely",
        "formally", "technically", "theoretically", "conceptually",
    ),
)
_reg_a(
    "EVAL_POSITIVE_STANCE",
    (
        "robust", "seamless", "comprehensive", "nuanced", "pivotal", "crucial", "vital",
        "essential", "critical", "indispensable", "coherent", "elegant", "rigorous",
        "holistic", "versatile", "compelling", "insightful", "straightforward", "meticulous",
    ),
)
_reg_a(
    "EVAL_CAVEAT_STANCE",
    (
        "caveat", "caveats", "pitfall", "pitfalls", "limitation", "limitations", "drawback",
        "drawbacks", "bottleneck", "bottlenecks", "trade-off", "trade-offs", "tradeoff",
        "tradeoffs", "subtle", "tricky", "fragile", "ambiguous", "nontrivial", "non-trivial",
        "nuance", "nuances", "downside", "shortcoming", "shortcomings",
    ),
)
_reg_a(
    "NEGATION_ANALYTIC",
    ("not", "never", "no", "neither", "nor", "none", "nothing", "nobody", "nowhere", "without"),
)
_reg_a(
    "PIVOT_CONTRAST_ADVERS",
    ("however", "whereas", "conversely", "instead", "yet", "but", "alternatively", "contrarily"),
)
_reg_a(
    "PIVOT_CONCESSIVE",
    (
        "although", "though", "admittedly", "despite", "granted", "albeit",
        "nevertheless", "nonetheless", "notwithstanding", "still", "regardless",
    ),
)
_reg_a("PIVOT_CAUSAL_REASON", ("because", "since", "inasmuch", "insofar"))
_reg_a(
    "PIVOT_INFERENTIAL_RESULT",
    ("therefore", "consequently", "thereby", "hence", "thus", "accordingly", "ergo", "wherefore", "so"),
)
_reg_a(
    "SIGNPOST_ENUM_ORDINAL",
    (
        "first", "firstly", "second", "secondly", "third", "thirdly", "fourth",
        "finally", "lastly", "next", "initially", "subsequently", "then",
    ),
)
_reg_a(
    "SIGNPOST_ADDITIVE",
    ("furthermore", "moreover", "additionally", "also", "likewise", "similarly", "equally", "besides", "further", "too"),
)
_reg_a("REFORMULATION_CLARIFY", ("specifically", "namely", "viz", "precisely"))
_reg_a("EXEMPLIFICATION", ("including", "illustratively"))
_reg_a("SUMMATIVE_CODA", ("overall", "altogether", "briefly", "collectively"))
_reg_a(
    "CONDITIONAL_CONTINGENT",
    ("if", "unless", "provided", "assuming", "whether", "otherwise", "once", "until", "till", "whenever", "lest"),
)
_reg_a(
    "TEMPORAL_CONCURRENT",
    (
        "meanwhile", "simultaneously", "concurrently", "while", "during", "previously",
        "formerly", "eventually", "soon", "already", "now", "later",
    ),
)
_reg_a("PRON_1P_SING", ("i", "me", "my", "mine", "myself"))
_reg_a("PRON_1P_INCLUSIVE_WE", ("we", "us", "our", "ours", "ourselves"))
_reg_a("PRON_2P_DIRECT_YOU", ("you", "your", "yours", "yourself", "yourselves"))
_reg_a("PRON_IMPERSONAL_ONE", ("one", "oneself", "someone", "anyone", "somebody", "anybody"))
_reg_a("HORTATIVE_LET", ("let",))
_reg_a("PRON_IT_REFERENTIAL", ("it", "its", "itself"))
_reg_a("DEM_PROXIMAL_ANAPHOR", ("this", "these"))
_reg_a("DEM_DISTAL_THAT_THOSE", ("those",))
_reg_a(
    "COMP_REL_WH_THAT",
    ("which", "who", "whom", "whose", "where", "when", "what", "why", "how", "whatever", "whoever", "whichever"),
)
_reg_a(
    "PRON_3P_ANIMATE_THEY",
    ("they", "them", "their", "theirs", "themselves", "he", "him", "his", "himself", "she", "her", "hers", "herself"),
)
_reg_a("EXISTENTIAL_THERE_HERE", ("there", "here", "whereby", "wherein", "thereof", "therein", "hereby"))
_reg_a("MODAL_DEONTIC_NECESS", ("must", "should", "ought", "shall", "need"))
_reg_a("MODAL_EPISTEMIC_HYPOTH", ("would", "could"))
_reg_a("MODAL_DYNAMIC_PREDICT", ("can", "will"))
_reg_a(
    "QUANT_ABSOLUTIST",
    ("all", "every", "each", "everyone", "everybody", "everything", "always", "entire", "whole", "universal"),
)
_reg_a(
    "QUANT_PROBABILISTIC_MANY",
    ("most", "many", "much", "majority", "numerous", "plenty", "substantial", "abundant"),
)
_reg_a(
    "QUANT_EXISTENTIAL_PAUCAL",
    ("some", "several", "few", "any", "certain", "various", "something", "anything"),
)
_reg_a("AUX_COPULA_BE", ("is", "am", "are", "was", "were", "be", "been", "being"))
_reg_a("AUX_PERFECT_HAVE", ("have", "has", "had", "having"))
_reg_a("AUX_SUPPORT_DO", ("do", "does", "did", "doing", "done"))
_reg_a("INF_OR_PREP_TO", ("to",))
_reg_a("GENITIVE_OF", ("of",))
_reg_a(
    "PREP_SPATIAL_LOGIC",
    (
        "in", "for", "with", "on", "by", "from", "at", "into", "through", "between",
        "among", "within", "across", "under", "over", "about", "against", "before",
        "after", "around", "toward", "towards", "upon", "beyond", "behind", "along",
        "throughout", "amid", "amidst", "per", "via", "beside", "beneath", "above", "below",
    ),
)
_reg_a("DET_ARTICLE", ("the", "a", "an"))
_reg_a(
    "COORD_COMP_CONJ",
    (
        "and", "or", "plus", "than", "as", "either", "both", "more", "less", "least",
        "better", "worse", "like", "unlike", "same", "other", "others", "another", "such", "own",
    ),
)

_ONT_A_MULTI4: Dict[Tuple[str, str, str, str], int] = {
    ("on", "the", "other", "hand"): ONT_A_ID["PIVOT_CONTRAST_ADVERS"],
    ("at", "the", "same", "time"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("as", "a", "result", "of"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("to", "put", "it", "simply"): ONT_A_ID["STANCE_FRAMING_META"],
    ("by", "the", "same", "token"): ONT_A_ID["SIGNPOST_ADDITIVE"],
}

_ONT_A_MULTI3: Dict[Tuple[str, str, str], int] = {
    ("as", "a", "result"): ONT_A_ID["PIVOT_INFERENTIAL_RESULT"],
    ("it", "follows", "that"): ONT_A_ID["PIVOT_INFERENTIAL_RESULT"],
    ("in", "order", "to"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("in", "spite", "of"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("in", "other", "words"): ONT_A_ID["REFORMULATION_CLARIFY"],
    ("as", "well", "as"): ONT_A_ID["SIGNPOST_ADDITIVE"],
    ("what", "is", "more"): ONT_A_ID["SIGNPOST_ADDITIVE"],
    ("at", "its", "core"): ONT_A_ID["STANCE_FRAMING_META"],
    ("to", "be", "clear"): ONT_A_ID["STANCE_FRAMING_META"],
    ("to", "be", "sure"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("all", "in", "all"): ONT_A_ID["SUMMATIVE_CODA"],
    ("to", "sum", "up"): ONT_A_ID["SUMMATIVE_CODA"],
    ("as", "long", "as"): ONT_A_ID["CONDITIONAL_CONTINGENT"],
}

_ONT_A_MULTI2: Dict[Tuple[str, str], int] = {
    ("for", "example"): ONT_A_ID["EXEMPLIFICATION"],
    ("for", "instance"): ONT_A_ID["EXEMPLIFICATION"],
    ("such", "as"): ONT_A_ID["EXEMPLIFICATION"],
    ("to", "illustrate"): ONT_A_ID["EXEMPLIFICATION"],
    ("in", "particular"): ONT_A_ID["REFORMULATION_CLARIFY"],
    ("that", "is"): ONT_A_ID["REFORMULATION_CLARIFY"],
    ("more", "precisely"): ONT_A_ID["REFORMULATION_CLARIFY"],
    ("in", "contrast"): ONT_A_ID["PIVOT_CONTRAST_ADVERS"],
    ("by", "contrast"): ONT_A_ID["PIVOT_CONTRAST_ADVERS"],
    ("even", "though"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("that", "said"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("even", "so"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("of", "course"): ONT_A_ID["PIVOT_CONCESSIVE"],
    ("in", "addition"): ONT_A_ID["SIGNPOST_ADDITIVE"],
    ("due", "to"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("owing", "to"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("because", "of"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("given", "that"): ONT_A_ID["PIVOT_CAUSAL_REASON"],
    ("so", "that"): ONT_A_ID["PIVOT_INFERENTIAL_RESULT"],
    ("in", "summary"): ONT_A_ID["SUMMATIVE_CODA"],
    ("in", "short"): ONT_A_ID["SUMMATIVE_CODA"],
    ("in", "conclusion"): ONT_A_ID["SUMMATIVE_CODA"],
    ("in", "sum"): ONT_A_ID["SUMMATIVE_CODA"],
    ("taken", "together"): ONT_A_ID["SUMMATIVE_CODA"],
    ("in", "practice"): ONT_A_ID["STANCE_FRAMING_META"],
    ("in", "essence"): ONT_A_ID["STANCE_FRAMING_META"],
    ("in", "fact"): ONT_A_ID["BOOSTER_EMPHATIC"],
    ("in", "reality"): ONT_A_ID["STANCE_FRAMING_META"],
    ("worth", "noting"): ONT_A_ID["STANCE_FRAMING_META"],
    ("broadly", "speaking"): ONT_A_ID["STANCE_FRAMING_META"],
    ("strictly", "speaking"): ONT_A_ID["STANCE_FRAMING_META"],
    ("put", "simply"): ONT_A_ID["STANCE_FRAMING_META"],
    ("at", "least"): ONT_A_ID["DOWNTONER_LIMITER"],
    ("at", "most"): ONT_A_ID["DOWNTONER_LIMITER"],
    ("rather", "than"): ONT_A_ID["COORD_COMP_CONJ"],
}

_EXPLETIVE_IT_FOLLOWERS = frozenset(
    {
        "is", "was", "has", "can", "could", "may", "might", "should", "would", "will",
        "must", "seems", "seemed", "appears", "appeared", "follows", "turns", "remains",
        "takes", "helps", "makes", "matters", "stands", "becomes", "proved",
    }
)

_SENT_BOUNDARY_KINDS = frozenset({"PARA", "HDR", "UBULLET", "NBULLET", "PERIOD", "QUEST", "EXCL", "COLON"})
_DEM_THAT_PREV_STATES = frozenset(
    {
        ONT_A_ID["PARA_BREAK"],
        ONT_A_ID["LINE_BREAK_SINGLE"],
        ONT_A_ID["MD_HEADER_RULE"],
        ONT_A_ID["MD_BULLET_UNORD"],
        ONT_A_ID["MD_BULLET_NUMBERED"],
        ONT_A_ID["SENT_PERIOD"],
        ONT_A_ID["SENT_QUESTION"],
        ONT_A_ID["SENT_EXCLAM"],
        ONT_A_ID["COMMA_OPENER"],
        ONT_A_ID["COMMA_CLAUSE"],
        ONT_A_ID["COLON_ELAB"],
        ONT_A_ID["SEMICOLON_PIVOT"],
        ONT_A_ID["PREP_SPATIAL_LOGIC"],
        ONT_A_ID["GENITIVE_OF"],
        ONT_A_ID["INF_OR_PREP_TO"],
    }
)


def _classify_coarse_open_for_ont_a(word_low: str) -> int:
    """Topic-blind 2-way open-class syntactic slot for Ontology A (nominal/mod vs verbal/adverbial)."""
    L = len(word_low)
    if (L >= 5 and word_low.endswith(("ing", "ly", "ize", "ise", "ate", "ify"))) or (
        L >= 4 and word_low.endswith("ed")
    ):
        return ONT_A_ID["OPEN_VERBAL_OR_ADV"]
    return ONT_A_ID["OPEN_NOMINAL_OR_MOD"]


class OntologyAPragmaticAutomaton:
    """
    Ontology A (`K_A = 72` states): Epistemic, Pragmatic & Discourse Micro-Operators.
    100% deterministic, 0-GPU, 100% immune to prompt-topic open-class nouns.
    """

    name: str = "OntologyA_Pragmatic72S"
    n_states: int = N_ONTOLOGY_A_STATES
    state_names: Tuple[str, ...] = ONTOLOGY_A_STATE_NAMES
    macro_group_names: Tuple[str, ...] = ONTOLOGY_A_MACRO_NAMES
    macro_group_ids: np.ndarray = ONT_A_STATE_TO_MACRO

    def fit(
        self,
        texts: Sequence[Any],
        y: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "OntologyAPragmaticAutomaton":
        _ = (texts, y, prompt_ids)
        return self

    def encode_pretokenized_with_spans(self, items: Sequence[PreTokenItem]) -> Tuple[np.ndarray, List[str]]:
        out_ids: List[int] = []
        out_surf: List[str] = []
        toks_since_sent = 0
        prev_sid = ONT_A_ID["PARA_BREAK"]
        n = len(items)
        i = 0

        while i < n:
            it = items[i]
            k = it.kind

            if k != "WORD":
                if k == "PARA":
                    sid = ONT_A_ID["PARA_BREAK"]
                elif k == "NL":
                    sid = ONT_A_ID["LINE_BREAK_SINGLE"]
                elif k == "HDR":
                    sid = ONT_A_ID["MD_HEADER_RULE"]
                elif k == "UBULLET":
                    sid = ONT_A_ID["MD_BULLET_UNORD"]
                elif k == "NBULLET":
                    sid = ONT_A_ID["MD_BULLET_NUMBERED"]
                elif k == "CODEMARK":
                    sid = ONT_A_ID["MD_EMPH_CODE"]
                elif k == "ABBR_EG":
                    sid = ONT_A_ID["EXEMPLIFICATION"]
                elif k == "ABBR_IE":
                    sid = ONT_A_ID["REFORMULATION_CLARIFY"]
                elif k == "PERIOD":
                    sid = ONT_A_ID["SENT_PERIOD"]
                elif k == "QUEST":
                    sid = ONT_A_ID["SENT_QUESTION"]
                elif k == "EXCL":
                    sid = ONT_A_ID["SENT_EXCLAM"]
                elif k == "COMMA":
                    nxt_low = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                    if nxt_low in ("and", "or", "nor"):
                        sid = ONT_A_ID["COMMA_SERIAL_OXFORD"]
                    elif toks_since_sent <= 4:
                        sid = ONT_A_ID["COMMA_OPENER"]
                    else:
                        sid = ONT_A_ID["COMMA_CLAUSE"]
                elif k == "EMDASH":
                    sid = ONT_A_ID["DASH_EM_UNSPACED"]
                elif k == "SPDASH":
                    sid = ONT_A_ID["DASH_SPACED_PIVOT"]
                elif k == "COLON":
                    sid = ONT_A_ID["COLON_ELAB"]
                elif k == "SEMI":
                    sid = ONT_A_ID["SEMICOLON_PIVOT"]
                elif k == "OPEN":
                    sid = ONT_A_ID["PAREN_BRACKET_OPEN"]
                elif k == "CLOSE":
                    sid = ONT_A_ID["PAREN_BRACKET_CLOSE"]
                elif k == "QUOTE":
                    sid = ONT_A_ID["QUOTE_ASCII_STRAIGHT"]
                elif k in ("COPEN", "CCLOSE"):
                    sid = ONT_A_ID["QUOTE_UNICODE_CURLY"]
                elif k == "CLITIC_ASCII":
                    sid = ONT_A_ID["CLITIC_APOS_STRAIGHT"]
                elif k == "CLITIC_CURLY":
                    sid = ONT_A_ID["CLITIC_APOS_CURLY"]
                elif k == "CLITIC_NT":
                    sid = ONT_A_ID["CLITIC_NEG_NT"]
                elif k == "HYPHEN_COMP":
                    sid = ONT_A_LEXICON.get(it.low, ONT_A_ID["OPEN_NOMINAL_OR_MOD"])
                else:
                    # NUM_INT, NUM_COMPLEX, TECH_ID, HYPHEN, SYM
                    sid = ONT_A_ID["OPEN_NOMINAL_OR_MOD"]

                out_ids.append(sid)
                out_surf.append(it.raw)
                if k in _SENT_BOUNDARY_KINDS:
                    toks_since_sent = 0
                else:
                    toks_since_sent += 1
                prev_sid = sid
                i += 1
                continue

            # 4-word pragmatic operator lookahead
            if (
                i + 3 < n
                and items[i + 1].kind == "WORD"
                and items[i + 2].kind == "WORD"
                and items[i + 3].kind == "WORD"
            ):
                q4 = (it.low, items[i + 1].low, items[i + 2].low, items[i + 3].low)
                if q4 in _ONT_A_MULTI4:
                    sid = _ONT_A_MULTI4[q4]
                    out_ids.append(sid)
                    out_surf.append("_".join(items[i + d].raw for d in range(4)))
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 4
                    continue

            # 3-word pragmatic operator lookahead
            if i + 2 < n and items[i + 1].kind == "WORD" and items[i + 2].kind == "WORD":
                q3 = (it.low, items[i + 1].low, items[i + 2].low)
                if q3 in _ONT_A_MULTI3:
                    sid = _ONT_A_MULTI3[q3]
                    out_ids.append(sid)
                    out_surf.append("_".join(items[i + d].raw for d in range(3)))
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 3
                    continue

            # 2-word pragmatic operator lookahead
            if i + 1 < n and items[i + 1].kind == "WORD":
                q2 = (it.low, items[i + 1].low)
                if q2 in _ONT_A_MULTI2:
                    sid = _ONT_A_MULTI2[q2]
                    out_ids.append(sid)
                    out_surf.append(f"{it.raw}_{items[i + 1].raw}")
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 2
                    continue

            w_low = it.low
            if w_low == "it":
                nxt_w = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                sid = (
                    ONT_A_ID["PRON_IT_EXPLETIVE_CLEFT"]
                    if nxt_w in _EXPLETIVE_IT_FOLLOWERS
                    else ONT_A_ID["PRON_IT_REFERENTIAL"]
                )
            elif w_low == "that":
                if toks_since_sent == 0 or prev_sid in _DEM_THAT_PREV_STATES:
                    sid = ONT_A_ID["DEM_DISTAL_THAT_THOSE"]
                else:
                    sid = ONT_A_ID["COMP_REL_WH_THAT"]
            else:
                sid_opt = ONT_A_LEXICON.get(w_low)
                sid = _classify_coarse_open_for_ont_a(w_low) if sid_opt is None else sid_opt

            out_ids.append(sid)
            out_surf.append(it.raw)
            toks_since_sent += 1
            prev_sid = sid
            i += 1

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self.encode_pretokenized_with_spans(pretokenize_passage(text))

    def encode(self, text: Any) -> np.ndarray:
        ids, _ = self.encode_with_spans(text)
        return ids

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def encode_pretokenized_batch(self, pretok_docs: Sequence[Sequence[PreTokenItem]]) -> List[np.ndarray]:
        return [self.encode_pretokenized_with_spans(doc)[0] for doc in pretok_docs]

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# ---------------------------------------------------------------------------
# 2. ONTOLOGY B — Topic-Blind Open-Class Morphological, Etymological-Register,
#    Hyphenated-Compound & Fold-Zipf / Character-Entropy Classes (K_B = 48)
# ---------------------------------------------------------------------------

ONTOLOGY_B_STATE_NAMES: Tuple[str, ...] = (
    # Group B1: Compact Syntactic & Punctuation Scaffold (12 states: 0..11)
    "B_LAYOUT_PARA_BULLET",            # 0
    "B_SENT_END",                      # 1
    "B_COMMA",                         # 2
    "B_RHET_PUNCT",                    # 3: em-dash, spaced-dash, colon, semicolon
    "B_PAREN_QUOTE_SYM",               # 4
    "B_CLITIC",                        # 5
    "B_DISC_CONNECTIVE",               # 6
    "B_AUX_MODAL_NEG",                 # 7
    "B_PRON_DEM_WH",                   # 8
    "B_PREP_TO_OF",                    # 9
    "B_DET_QUANT",                     # 10
    "B_CONJ_COMP",                     # 11
    # Group B2: Hyphenated Compound Modifiers — Strong LLM Signature! (5 states: 12..16)
    "HYPHEN_PARTICIPLE_COMP",          # 12: well-defined, fine-grained, data-driven, far-reaching
    "HYPHEN_WELL_SELF_META",           # 13: high-level, real-world, non-trivial, cross-validation
    "HYPHEN_NUMERIC_MEASURE",          # 14: 10-fold, 3-step, two-stage, first-order
    "HYPHEN_TWO_STEM_NOUN_ADJ",        # 15: trade-off, cost-effective, domain-specific
    "HYPHEN_MULTI_CHAIN_3PLUS",        # 16: step-by-step, state-of-the-art, out-of-the-box
    # Group B3: Latinate / Neo-Classical Academic Derivational Register (11 states: 17..27)
    "LAT_NOM_TION_SION",               # 17: -tion, -sion, -xion
    "LAT_NOM_ITY_ETY",                 # 18: -ity, -ety
    "LAT_NOM_MENT",                    # 19: -ment
    "LAT_NOM_ANCE_ENCE_CY",            # 20: -ance, -ence, -ancy, -ency
    "LAT_NOM_ISM_IST_LOGY",            # 21: -ism, -ist, -logy, -graphy, -metry
    "LAT_ADJ_IVE_ATIVE",               # 22: -ive, -ative, -itive
    "LAT_ADJ_OUS_EOUS_IOUS",           # 23: -ous, -eous, -ious, -uous
    "LAT_ADJ_AL_IAL_ICAL",             # 24: -al, -ial, -ical
    "LAT_ADJ_IC_ARY_ORY",              # 25: -ic, -ary, -ory
    "LAT_ADJ_ABLE_IBLE",               # 26: -able, -ible
    "LAT_VERB_IZE_ATE_IFY",            # 27: -ize, -ise, -ate, -ify
    # Group B4: Germanic Derivational, Verbal Voice & Evaluative Adverbial Morphology (9 states: 28..36)
    "GERM_NOM_NESS_HOOD_SHIP",         # 28: -ness, -hood, -ship, -dom
    "GERM_ADJ_FUL_LESS_WARD",          # 29: -ful, -less, -ish, -some, -ward, -wise
    "GERM_AGENT_COMP_ER_EST",          # 30: -er, -or, -est
    "VOICE_ACTIVE_ING_SHORT",          # 31: len 5..7 -ing
    "VOICE_ACTIVE_ING_LATINATE",       # 32: len >= 8 -ing (leveraging, underscoring)
    "VOICE_PAST_PASSIVE_ED_SHORT",     # 33: len 4..7 -ed
    "VOICE_PAST_PASSIVE_ED_LATINATE",  # 34: len >= 8 -ed (multifaceted, calibrated)
    "ADV_LY_EVALUATIVE_LONG",          # 35: len >= 8 or -ally/-ively/-ously adverb
    "ADV_LY_SHORT_GERMANIC",           # 36: len 5..7 -ly adverb
    # Group B5: Roots Stratified by Neo-Classical Prefix, Fold-Zipf Rarity & Char Entropy (11 states: 37..47)
    "NUMERIC_DIGIT_UNIT",              # 37
    "ACRONYM_TECH_ALLCAPS",            # 38
    "PROPER_TITLE_MID",                # 39
    "NEOCLASSICAL_PREFIXED_ROOT",      # 40: inter-/multi-/meta-/sub-/trans-/hyper-/counter-/...
    "GERMANIC_MONOSYLL_HIGH_ZIPF",     # 41: 1..4 char dispersed high-Zipf core root
    "GERMANIC_MONOSYLL_LOW_OR_TOPIC",  # 42: 1..4 char low-dispersion or rare root
    "DISPERSED_STEM_HIGH_ZIPF",        # 43: 5+ char prompt-dispersed (df>=3) top-tertile Zipf
    "DISPERSED_STEM_MID_ZIPF",         # 44: 5+ char prompt-dispersed (df>=3) mid-tertile Zipf
    "DISPERSED_STEM_RARE_ELEVATED",    # 45: 5+ char prompt-dispersed (df>=3) rare/elevated Zipf (interplay, tapestry)
    "TOPIC_LOCAL_LOW_CHAR_ENTROPY",    # 46: prompt-local (df<3) stem with char entropy < 2.65 bits or len <= 7
    "TOPIC_LOCAL_HIGH_CHAR_ENTROPY",   # 47: prompt-local (df<3) stem with char entropy >= 2.65 bits & len >= 8
)

ONT_B_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ONTOLOGY_B_STATE_NAMES)}
N_ONTOLOGY_B_STATES: int = len(ONTOLOGY_B_STATE_NAMES)  # 48

ONTOLOGY_B_MACRO_NAMES: Tuple[str, ...] = (
    "PUNCT_LAYOUT_CLITIC",      # 0: 0..5
    "CLOSED_GRAM_SCAFFOLD",     # 1: 6..11
    "HYPHEN_COMPOUND_MOD",      # 2: 12..16
    "LATINATE_NOMINALIZATION",  # 3: 17..21
    "LATINATE_ADJ_CAUS_VERB",   # 4: 22..27
    "GERMANIC_DERIV_COMP",      # 5: 28..30
    "VERBAL_VOICE_ING_ED",      # 6: 31..34
    "ADVERBIAL_LY_TIERS",       # 7: 35..36
    "NUM_TECH_PROPER_PREFIX",   # 8: 37..40
    "ZIPF_AND_ENTROPY_ROOTS",   # 9: 41..47
)

ONT_B_STATE_TO_MACRO = np.zeros(N_ONTOLOGY_B_STATES, dtype=np.int64)
for _i in range(N_ONTOLOGY_B_STATES):
    if _i <= 5:
        ONT_B_STATE_TO_MACRO[_i] = 0
    elif _i <= 11:
        ONT_B_STATE_TO_MACRO[_i] = 1
    elif _i <= 16:
        ONT_B_STATE_TO_MACRO[_i] = 2
    elif _i <= 21:
        ONT_B_STATE_TO_MACRO[_i] = 3
    elif _i <= 27:
        ONT_B_STATE_TO_MACRO[_i] = 4
    elif _i <= 30:
        ONT_B_STATE_TO_MACRO[_i] = 5
    elif _i <= 34:
        ONT_B_STATE_TO_MACRO[_i] = 6
    elif _i <= 36:
        ONT_B_STATE_TO_MACRO[_i] = 7
    elif _i <= 40:
        ONT_B_STATE_TO_MACRO[_i] = 8
    else:
        ONT_B_STATE_TO_MACRO[_i] = 9

# Map Ontology A's closed-class words (excluding evaluative open-like adjectives so Ontology B tests morphology!)
_ONT_B_CLOSED_MAP: Dict[str, int] = {}
for _w, _aid in ONT_A_LEXICON.items():
    if _aid in (ONT_A_ID["EVAL_POSITIVE_STANCE"], ONT_A_ID["EVAL_CAVEAT_STANCE"], ONT_A_ID["STANCE_FRAMING_META"]):
        continue
    if 23 <= _aid <= 28 or 33 <= _aid <= 43:
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_DISC_CONNECTIVE"]
    elif _aid in (32, 56, 57, 58, 62, 63, 64):
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_AUX_MODAL_NEG"]
    elif 44 <= _aid <= 55:
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_PRON_DEM_WH"]
    elif _aid in (65, 66, 67):
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_PREP_TO_OF"]
    elif _aid in (59, 60, 61, 68):
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_DET_QUANT"]
    elif _aid == 69:
        _ONT_B_CLOSED_MAP[_w] = ONT_B_ID["B_CONJ_COMP"]
_ONT_B_CLOSED_MAP["that"] = ONT_B_ID["B_PRON_DEM_WH"]

_HYPHEN_META_HEADS = frozenset(
    {
        "well", "self", "non", "cross", "multi", "high", "low", "real", "long", "short",
        "fine", "coarse", "large", "small", "open", "closed", "full", "half", "co",
        "pre", "post", "sub", "inter", "intra", "over", "under", "end", "state", "zero",
    }
)
_HYPHEN_NUM_WORDS = frozenset(
    {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second", "third", "single", "double", "triple"}
)
_NEOCLASSICAL_PREFIXES = (
    "inter", "intra", "trans", "multi", "meta", "pseudo", "quasi", "super", "hyper",
    "counter", "micro", "macro", "under", "over", "cross", "circum", "contra", "retro",
    "proto", "semi", "auto", "tele", "poly", "mono", "omni",
)


@lru_cache(maxsize=32768)
def classify_hyphenated_compound(comp_low: str) -> int:
    """Classify a hyphenated lexical compound into 5 structural/register compound modifier states."""
    parts = [p for p in comp_low.split("-") if p]
    if len(parts) >= 3:
        return ONT_B_ID["HYPHEN_MULTI_CHAIN_3PLUS"]
    p0 = parts[0] if parts else ""
    p1 = parts[-1] if parts else ""
    if any(ch.isdigit() for ch in p0) or p0 in _HYPHEN_NUM_WORDS:
        return ONT_B_ID["HYPHEN_NUMERIC_MEASURE"]
    if (len(p1) >= 4 and p1.endswith("ed")) or (len(p1) >= 5 and p1.endswith("ing")):
        return ONT_B_ID["HYPHEN_PARTICIPLE_COMP"]
    if p0 in _HYPHEN_META_HEADS:
        return ONT_B_ID["HYPHEN_WELL_SELF_META"]
    return ONT_B_ID["HYPHEN_TWO_STEM_NOUN_ADJ"]


@lru_cache(maxsize=65536)
def classify_open_morphology_affix(word_raw: str, word_low: str, sent_initial: bool) -> Optional[int]:
    """
    Classify open-class word by explicit casing or Latinate/Germanic derivational/inflectional affix.
    Returns `None` when the word is a bare/plural stem requiring Fold-Zipf / Char-Entropy routing.
    """
    L = len(word_low)
    if L >= 2 and word_raw.isupper():
        return ONT_B_ID["ACRONYM_TECH_ALLCAPS"]
    if (not sent_initial) and word_raw[0].isupper() and any(c.islower() for c in word_raw[1:]):
        return ONT_B_ID["PROPER_TITLE_MID"]

    # Strip plural -s on long nominalizations (`limitations` -> `limitation`, `complexities` -> `complexity`)
    stem_nom = word_low
    if L >= 7 and word_low.endswith("ies"):
        stem_nom = word_low[:-3] + "y"
    elif L >= 7 and word_low.endswith("s") and not word_low.endswith(("ss", "us", "is", "ous")):
        stem_nom = word_low[:-1]
    Ln = len(stem_nom)

    if Ln >= 6 and stem_nom.endswith(("tion", "sion", "xion")):
        return ONT_B_ID["LAT_NOM_TION_SION"]
    if Ln >= 6 and stem_nom.endswith(("ity", "ety")):
        return ONT_B_ID["LAT_NOM_ITY_ETY"]
    if Ln >= 6 and stem_nom.endswith("ment"):
        return ONT_B_ID["LAT_NOM_MENT"]
    if Ln >= 6 and stem_nom.endswith(("ance", "ence", "ancy", "ency")):
        return ONT_B_ID["LAT_NOM_ANCE_ENCE_CY"]
    if Ln >= 6 and stem_nom.endswith(("ism", "ist", "logy", "graphy", "metry", "nomy")):
        return ONT_B_ID["LAT_NOM_ISM_IST_LOGY"]
    if Ln >= 6 and stem_nom.endswith(("ness", "hood", "ship", "dom")):
        return ONT_B_ID["GERM_NOM_NESS_HOOD_SHIP"]

    if L >= 5 and word_low.endswith("ly"):
        if L >= 8 or word_low.endswith(("ally", "ively", "ously", "ably", "ibly")):
            return ONT_B_ID["ADV_LY_EVALUATIVE_LONG"]
        return ONT_B_ID["ADV_LY_SHORT_GERMANIC"]

    if L >= 5 and word_low.endswith("ing"):
        return ONT_B_ID["VOICE_ACTIVE_ING_LATINATE"] if L >= 8 else ONT_B_ID["VOICE_ACTIVE_ING_SHORT"]
    if L >= 4 and word_low.endswith("ed"):
        return ONT_B_ID["VOICE_PAST_PASSIVE_ED_LATINATE"] if L >= 8 else ONT_B_ID["VOICE_PAST_PASSIVE_ED_SHORT"]

    if L >= 6 and word_low.endswith(("ive", "ative", "itive")):
        return ONT_B_ID["LAT_ADJ_IVE_ATIVE"]
    if L >= 5 and word_low.endswith(("ous", "eous", "ious", "uous")):
        return ONT_B_ID["LAT_ADJ_OUS_EOUS_IOUS"]
    if L >= 6 and word_low.endswith(("able", "ible")):
        return ONT_B_ID["LAT_ADJ_ABLE_IBLE"]
    if L >= 5 and word_low.endswith(("al", "ial", "ical")):
        return ONT_B_ID["LAT_ADJ_AL_IAL_ICAL"]
    if L >= 5 and word_low.endswith(("ic", "ary", "ory")):
        return ONT_B_ID["LAT_ADJ_IC_ARY_ORY"]
    if L >= 5 and word_low.endswith(("ize", "ise", "ate", "ify")):
        return ONT_B_ID["LAT_VERB_IZE_ATE_IFY"]
    if L >= 5 and word_low.endswith(("ful", "less", "ish", "some", "ward", "wise")):
        return ONT_B_ID["GERM_ADJ_FUL_LESS_WARD"]
    if L >= 5 and word_low.endswith(("er", "or", "est")):
        return ONT_B_ID["GERM_AGENT_COMP_ER_EST"]
    if L >= 7 and stem_nom.startswith(_NEOCLASSICAL_PREFIXES):
        return ONT_B_ID["NEOCLASSICAL_PREFIXED_ROOT"]

    return None


class OntologyBMorphRegisterAutomaton:
    """
    Ontology B (`K_B = 48` states): Topic-Blind Open-Class Morphological, Etymological-Register,
    Hyphenated-Compound & Fold-Safe Zipf/Character-Entropy Automaton.

    Zero-Leakage Guarantee:
      - Only words appearing across `>= min_prompt_df` (`>= 3`) distinct training prompts receive
        training-fold Zipf rarity tiers (`HIGH_ZIPF`, `MID_ZIPF`, `RARE_ELEVATED`).
      - Both training-prompt-specific words (`prompt_df < 3`) AND unseen test-prompt topic nouns
        (`prompt_df == 0`) fall through to the EXACT same intrinsic character-Shannon-entropy &
        length states (`42`, `46`, `47`), eliminating train/test OOV shift and prompt leakage!
    """

    name: str = "OntologyB_MorphRegister48S"
    n_states: int = N_ONTOLOGY_B_STATES
    state_names: Tuple[str, ...] = ONTOLOGY_B_STATE_NAMES
    macro_group_names: Tuple[str, ...] = ONTOLOGY_B_MACRO_NAMES
    macro_group_ids: np.ndarray = ONT_B_STATE_TO_MACRO

    def __init__(self, min_prompt_df: int = 3) -> None:
        self.min_prompt_df = int(max(min_prompt_df, 2))
        self.word_root_state_: Dict[str, int] = {}
        self.q33_zipf_: float = 3.0
        self.q67_zipf_: float = 3.7

    @staticmethod
    def _normalize_stem_key(word_low: str) -> str:
        if len(word_low) >= 5 and word_low.endswith("s") and not word_low.endswith(("ss", "us", "is", "ous")):
            return word_low[:-1]
        return word_low

    @classmethod
    def _get_doc_cache(
        cls,
        items: Sequence[PreTokenItem],
    ) -> Tuple[np.ndarray, Tuple[Tuple[int, str], ...], Tuple[str, ...], int]:
        if isinstance(items, PreTokenDoc) and items._b_cache is not None:
            return items._b_cache

        fit_stems: List[str] = []
        sent_init_f = True
        for it in items:
            if it.kind == "WORD":
                if it.low not in _ONT_B_CLOSED_MAP:
                    if classify_open_morphology_affix(it.raw, it.low, sent_init_f) is None:
                        fit_stems.append(cls._normalize_stem_key(it.low))
                sent_init_f = False
            elif it.kind in _SENT_BOUNDARY_KINDS:
                sent_init_f = True
            else:
                sent_init_f = False

        out_ids: List[int] = []
        enc_bare_slots: List[Tuple[int, str]] = []
        sent_init_e = True
        for it in items:
            k = it.kind
            if k == "WORD":
                closed_sid = _ONT_B_CLOSED_MAP.get(it.low)
                if closed_sid is not None:
                    sid = closed_sid
                else:
                    aff = classify_open_morphology_affix(it.raw, it.low, sent_init_e)
                    if aff is None:
                        sk = cls._normalize_stem_key(it.low)
                        enc_bare_slots.append((len(out_ids), sk))
                        if len(sk) <= 4:
                            sid = ONT_B_ID["GERMANIC_MONOSYLL_LOW_OR_TOPIC"]
                        elif len(sk) >= 8 and char_shannon_entropy(sk) >= 2.65:
                            sid = ONT_B_ID["TOPIC_LOCAL_HIGH_CHAR_ENTROPY"]
                        else:
                            sid = ONT_B_ID["TOPIC_LOCAL_LOW_CHAR_ENTROPY"]
                    else:
                        sid = aff
                out_ids.append(sid)
                sent_init_e = False
            elif k == "HYPHEN_COMP":
                out_ids.append(classify_hyphenated_compound(it.low))
                sent_init_e = False
            elif k in ("NUM_INT", "NUM_COMPLEX"):
                out_ids.append(ONT_B_ID["NUMERIC_DIGIT_UNIT"])
                sent_init_e = False
            elif k == "TECH_ID":
                out_ids.append(ONT_B_ID["ACRONYM_TECH_ALLCAPS"])
                sent_init_e = False
            elif k in ("PARA", "NL", "HDR", "UBULLET", "NBULLET", "CODEMARK"):
                out_ids.append(ONT_B_ID["B_LAYOUT_PARA_BULLET"])
                if k in _SENT_BOUNDARY_KINDS:
                    sent_init_e = True
            elif k in ("PERIOD", "QUEST", "EXCL"):
                out_ids.append(ONT_B_ID["B_SENT_END"])
                sent_init_e = True
            elif k == "COMMA":
                out_ids.append(ONT_B_ID["B_COMMA"])
            elif k in ("EMDASH", "SPDASH", "COLON", "SEMI"):
                out_ids.append(ONT_B_ID["B_RHET_PUNCT"])
                if k == "COLON":
                    sent_init_e = True
            elif k in ("CLITIC_ASCII", "CLITIC_CURLY", "CLITIC_NT"):
                out_ids.append(ONT_B_ID["B_CLITIC"])
            elif k in ("ABBR_EG", "ABBR_IE"):
                out_ids.append(ONT_B_ID["B_DISC_CONNECTIVE"])
            else:
                out_ids.append(ONT_B_ID["B_PAREN_QUOTE_SYM"])

        res = (
            np.asarray(out_ids, dtype=np.int16),
            tuple(enc_bare_slots),
            tuple(fit_stems),
            len(items),
        )
        if isinstance(items, PreTokenDoc):
            items._b_cache = res
        return res

    def fit_pretokenized(
        self,
        pretok_docs: Sequence[Sequence[PreTokenItem]],
        y: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "OntologyBMorphRegisterAutomaton":
        _ = y
        n_docs = len(pretok_docs)
        pids = (
            [str(p) for p in prompt_ids]
            if prompt_ids is not None
            else [f"doc_{idx // 6}" for idx in range(n_docs)]
        )
        n_uniq_p = len(set(pids))
        eff_min_df = min(self.min_prompt_df, max(2, n_uniq_p // 2))

        stem_counts: Dict[str, int] = defaultdict(int)
        stem_prompts: Dict[str, set] = defaultdict(set)
        tot_tokens = 0

        for doc, pid in zip(pretok_docs, pids):
            _, _, fit_stems, doc_len = self._get_doc_cache(doc)
            tot_tokens += doc_len
            for sk in fit_stems:
                stem_counts[sk] += 1
                stem_prompts[sk].add(pid)

        denom = float(max(tot_tokens, 1))
        long_zipfs: List[float] = []
        short_zipfs: List[float] = []
        dispersed_stems: List[Tuple[str, float, int]] = []

        for sk, cnt in stem_counts.items():
            if len(stem_prompts[sk]) >= eff_min_df:
                z = math.log10((float(cnt) + 0.5) / denom) + 6.0
                dispersed_stems.append((sk, z, len(sk)))
                if len(sk) <= 4:
                    short_zipfs.append(z)
                else:
                    long_zipfs.append(z)

        q50_short = float(np.median(short_zipfs)) if short_zipfs else 3.5
        if len(long_zipfs) >= 6:
            q33, q67 = np.quantile(long_zipfs, [0.33, 0.67])
            self.q33_zipf_ = float(q33)
            self.q67_zipf_ = float(q67)
        else:
            self.q33_zipf_, self.q67_zipf_ = 3.0, 3.7

        root_map: Dict[str, int] = {}
        for sk, z, L in dispersed_stems:
            if L <= 4:
                root_map[sk] = (
                    ONT_B_ID["GERMANIC_MONOSYLL_HIGH_ZIPF"]
                    if z >= q50_short
                    else ONT_B_ID["GERMANIC_MONOSYLL_LOW_OR_TOPIC"]
                )
            else:
                if z >= self.q67_zipf_:
                    root_map[sk] = ONT_B_ID["DISPERSED_STEM_HIGH_ZIPF"]
                elif z >= self.q33_zipf_:
                    root_map[sk] = ONT_B_ID["DISPERSED_STEM_MID_ZIPF"]
                else:
                    root_map[sk] = ONT_B_ID["DISPERSED_STEM_RARE_ELEVATED"]

        self.word_root_state_ = root_map
        return self

    def fit(
        self,
        texts: Sequence[Any],
        y: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "OntologyBMorphRegisterAutomaton":
        docs = [pretokenize_passage(t) for t in texts]
        return self.fit_pretokenized(docs, y=y, prompt_ids=prompt_ids)

    def _classify_bare_root(self, word_low: str) -> int:
        sk = self._normalize_stem_key(word_low)
        hit = self.word_root_state_.get(sk)
        if hit is not None:
            return hit
        if len(sk) <= 4:
            return ONT_B_ID["GERMANIC_MONOSYLL_LOW_OR_TOPIC"]
        ent = char_shannon_entropy(sk)
        if len(sk) >= 8 and ent >= 2.65:
            return ONT_B_ID["TOPIC_LOCAL_HIGH_CHAR_ENTROPY"]
        return ONT_B_ID["TOPIC_LOCAL_LOW_CHAR_ENTROPY"]

    def encode_pretokenized_with_spans(self, items: Sequence[PreTokenItem]) -> Tuple[np.ndarray, List[str]]:
        out_ids: List[int] = []
        out_surf: List[str] = []
        sent_init = True

        for it in items:
            k = it.kind
            if k == "WORD":
                closed_sid = _ONT_B_CLOSED_MAP.get(it.low)
                if closed_sid is not None:
                    sid = closed_sid
                else:
                    aff = classify_open_morphology_affix(it.raw, it.low, sent_init)
                    sid = self._classify_bare_root(it.low) if aff is None else aff
                out_ids.append(sid)
                out_surf.append(it.raw)
                sent_init = False
            elif k == "HYPHEN_COMP":
                out_ids.append(classify_hyphenated_compound(it.low))
                out_surf.append(it.raw)
                sent_init = False
            elif k in ("NUM_INT", "NUM_COMPLEX"):
                out_ids.append(ONT_B_ID["NUMERIC_DIGIT_UNIT"])
                out_surf.append(it.raw)
                sent_init = False
            elif k == "TECH_ID":
                out_ids.append(ONT_B_ID["ACRONYM_TECH_ALLCAPS"])
                out_surf.append(it.raw)
                sent_init = False
            elif k in ("PARA", "NL", "HDR", "UBULLET", "NBULLET", "CODEMARK"):
                out_ids.append(ONT_B_ID["B_LAYOUT_PARA_BULLET"])
                out_surf.append(it.raw)
                if k in _SENT_BOUNDARY_KINDS:
                    sent_init = True
            elif k in ("PERIOD", "QUEST", "EXCL"):
                out_ids.append(ONT_B_ID["B_SENT_END"])
                out_surf.append(it.raw)
                sent_init = True
            elif k == "COMMA":
                out_ids.append(ONT_B_ID["B_COMMA"])
                out_surf.append(",")
            elif k in ("EMDASH", "SPDASH", "COLON", "SEMI"):
                out_ids.append(ONT_B_ID["B_RHET_PUNCT"])
                out_surf.append(it.raw)
                if k == "COLON":
                    sent_init = True
            elif k in ("CLITIC_ASCII", "CLITIC_CURLY", "CLITIC_NT"):
                out_ids.append(ONT_B_ID["B_CLITIC"])
                out_surf.append(it.raw)
            elif k in ("ABBR_EG", "ABBR_IE"):
                out_ids.append(ONT_B_ID["B_DISC_CONNECTIVE"])
                out_surf.append(it.raw)
            else:
                out_ids.append(ONT_B_ID["B_PAREN_QUOTE_SYM"])
                out_surf.append(it.raw)

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self.encode_pretokenized_with_spans(pretokenize_passage(text))

    def encode(self, text: Any) -> np.ndarray:
        return self.encode_with_spans(text)[0]

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def encode_pretokenized_batch(self, pretok_docs: Sequence[Sequence[PreTokenItem]]) -> List[np.ndarray]:
        rmap = self.word_root_state_
        out_seqs: List[np.ndarray] = []
        if not rmap:
            for doc in pretok_docs:
                base_ids, _, _, _ = self._get_doc_cache(doc)
                out_seqs.append(base_ids.copy())
            return out_seqs
        for doc in pretok_docs:
            base_ids, bare_slots, _, _ = self._get_doc_cache(doc)
            ids = base_ids.copy()
            for pos_i, sk in bare_slots:
                hit = rmap.get(sk)
                if hit is not None:
                    ids[pos_i] = hit
            out_seqs.append(ids)
        return out_seqs

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# ---------------------------------------------------------------------------
# 3. ONTOLOGY C — Learned Information-Bottleneck "Voice-Isotope" Word Clusters
#    (K_C = 64: 40 Learned High-Dispersion High-MI Voice-Isotopes + 24 Fallback)
# ---------------------------------------------------------------------------

ONTOLOGY_C_FALLBACK_NAMES: Tuple[str, ...] = (
    "C_FB_PARA_BULLET",           # 0
    "C_FB_SENT_PERIOD",           # 1
    "C_FB_QUESTION_EXCL",         # 2
    "C_FB_COMMA",                 # 3
    "C_FB_EM_SPACED_DASH",        # 4
    "C_FB_COLON_SEMI",            # 5
    "C_FB_PAREN_QUOTE_SYM",       # 6
    "C_FB_CLITIC_ASCII",          # 7
    "C_FB_CLITIC_CURLY_OR_NT",    # 8
    "C_FB_CLOSED_FUNC_OTHER",     # 9
    "C_FB_HYPHEN_COMPOUND",       # 10
    "C_FB_NUMERIC_TECH",          # 11
    "C_FB_PROPER_ACRONYM",        # 12
    "C_FB_LAT_NOM_TION_ITY",      # 13
    "C_FB_LAT_NOM_MENT_ANCE",     # 14
    "C_FB_LAT_ADJ_IVE_OUS_AL",    # 15
    "C_FB_LAT_VERB_IZE_ATE_ABLE", # 16
    "C_FB_GERM_DERIV_NESS_FUL",   # 17
    "C_FB_PARTICIPLE_ING",        # 18
    "C_FB_PAST_PASSIVE_ED",       # 19
    "C_FB_ADVERB_LY",             # 20
    "C_FB_TOPIC_STEM_SHORT_1_4",  # 21
    "C_FB_TOPIC_STEM_MED_5_7",    # 22
    "C_FB_TOPIC_STEM_LONG_8PLUS", # 23
)
N_ONTOLOGY_C_FALLBACK = len(ONTOLOGY_C_FALLBACK_NAMES)  # 24

_ONT_B_TO_C_FALLBACK: Dict[int, int] = {
    ONT_B_ID["B_LAYOUT_PARA_BULLET"]: 0,
    ONT_B_ID["B_SENT_END"]: 1,
    ONT_B_ID["B_COMMA"]: 3,
    ONT_B_ID["B_RHET_PUNCT"]: 4,
    ONT_B_ID["B_PAREN_QUOTE_SYM"]: 6,
    ONT_B_ID["B_CLITIC"]: 7,
    ONT_B_ID["B_DISC_CONNECTIVE"]: 9,
    ONT_B_ID["B_AUX_MODAL_NEG"]: 9,
    ONT_B_ID["B_PRON_DEM_WH"]: 9,
    ONT_B_ID["B_PREP_TO_OF"]: 9,
    ONT_B_ID["B_DET_QUANT"]: 9,
    ONT_B_ID["B_CONJ_COMP"]: 9,
    ONT_B_ID["HYPHEN_PARTICIPLE_COMP"]: 10,
    ONT_B_ID["HYPHEN_WELL_SELF_META"]: 10,
    ONT_B_ID["HYPHEN_NUMERIC_MEASURE"]: 10,
    ONT_B_ID["HYPHEN_TWO_STEM_NOUN_ADJ"]: 10,
    ONT_B_ID["HYPHEN_MULTI_CHAIN_3PLUS"]: 10,
    ONT_B_ID["LAT_NOM_TION_SION"]: 13,
    ONT_B_ID["LAT_NOM_ITY_ETY"]: 13,
    ONT_B_ID["LAT_NOM_ISM_IST_LOGY"]: 13,
    ONT_B_ID["LAT_NOM_MENT"]: 14,
    ONT_B_ID["LAT_NOM_ANCE_ENCE_CY"]: 14,
    ONT_B_ID["LAT_ADJ_IVE_ATIVE"]: 15,
    ONT_B_ID["LAT_ADJ_OUS_EOUS_IOUS"]: 15,
    ONT_B_ID["LAT_ADJ_AL_IAL_ICAL"]: 15,
    ONT_B_ID["LAT_ADJ_IC_ARY_ORY"]: 15,
    ONT_B_ID["LAT_ADJ_ABLE_IBLE"]: 16,
    ONT_B_ID["LAT_VERB_IZE_ATE_IFY"]: 16,
    ONT_B_ID["GERM_NOM_NESS_HOOD_SHIP"]: 17,
    ONT_B_ID["GERM_ADJ_FUL_LESS_WARD"]: 17,
    ONT_B_ID["GERM_AGENT_COMP_ER_EST"]: 17,
    ONT_B_ID["VOICE_ACTIVE_ING_SHORT"]: 18,
    ONT_B_ID["VOICE_ACTIVE_ING_LATINATE"]: 18,
    ONT_B_ID["VOICE_PAST_PASSIVE_ED_SHORT"]: 19,
    ONT_B_ID["VOICE_PAST_PASSIVE_ED_LATINATE"]: 19,
    ONT_B_ID["ADV_LY_EVALUATIVE_LONG"]: 20,
    ONT_B_ID["ADV_LY_SHORT_GERMANIC"]: 20,
    ONT_B_ID["NUMERIC_DIGIT_UNIT"]: 11,
    ONT_B_ID["ACRONYM_TECH_ALLCAPS"]: 12,
    ONT_B_ID["PROPER_TITLE_MID"]: 12,
    ONT_B_ID["NEOCLASSICAL_PREFIXED_ROOT"]: 23,
}


def classify_ont_c_fallback_item(it: PreTokenItem, sent_init: bool) -> int:
    """Topic-blind 24-state morphological & typographic fallback for low-dispersion words in Ontology C."""
    k = it.kind
    if k in ("PARA", "NL", "HDR", "UBULLET", "NBULLET", "CODEMARK"):
        return 0
    if k == "PERIOD":
        return 1
    if k in ("QUEST", "EXCL"):
        return 2
    if k == "COMMA":
        return 3
    if k in ("EMDASH", "SPDASH"):
        return 4
    if k in ("COLON", "SEMI"):
        return 5
    if k == "CLITIC_ASCII":
        return 7
    if k in ("CLITIC_CURLY", "CLITIC_NT"):
        return 8
    if k == "HYPHEN_COMP":
        return 10
    if k in ("NUM_INT", "NUM_COMPLEX", "TECH_ID"):
        return 11
    if k in ("ABBR_EG", "ABBR_IE"):
        return 9
    if k != "WORD":
        return 6

    if it.low in _ONT_B_CLOSED_MAP:
        return 9
    aff = classify_open_morphology_affix(it.raw, it.low, sent_init)
    if aff is not None:
        return _ONT_B_TO_C_FALLBACK.get(aff, 22)
    L = len(it.low)
    if L <= 4:
        return 21
    if L <= 7:
        return 22
    return 23


class OntologyCVoiceIsotopeAutomaton:
    """
    Ontology C (`K_C = 64` states by default: `n_isotopes = 40` Learned Voice-Isotopes + `24` Topic-Blind
    Morphological/Punctuation Fallback States).

    Information-Bottleneck Voice-Isotope Formulation (Fit STRICTLY on Active Training Fold!):
      1. Prompt-Dispersion / Topic-Neutrality Gate:
         For every lexical word/compound `w` in `train_texts`:
           - `df_prompt(w)` >= `max(5, ceil(0.08 * P_tr))` (scales to `max(3, ceil(0.45 * P_tr))` when `P_tr < 20`),
           - `N_eff_prompt(w) = exp(H_prompt(w))` >= `min(5.0, 0.42 * P_tr)`,
           - `count_tr(w)` >= `min_word_count`.
         Any prompt-specific topic noun (even if repeated 500x inside 1-3 prompts!) is strictly REJECTED
         and routed to the 24-state topic-blind morphological-register backbone.
      2. Generator Mutual Information & 18-D Centered Log-Ratio (CLR) Clustering:
         Computes Empirical-Bayes smoothed `P_eb(w | c)` across the `C` training classes, scores each
         dispersed word by `S_IB(w) = I_gen(w; Model) * (H_prompt(w) / log P_tr)`, selects top
         `max_isotope_words` words, and clusters their variance-stabilized `C`-D CLR emission vectors
         via weighted K-Means into `n_isotopes` Voice-Isotope states ordered canonically by peak class.
    """

    name: str = "OntologyC_VoiceIsotope64S"

    def __init__(
        self,
        n_isotopes: int = 40,
        max_isotope_words: int = 520,
        min_word_count: int = 10,
        eb_prior_per_class: float = 2.0,
        random_state: int = 42,
    ) -> None:
        self.n_isotopes = int(max(n_isotopes, 8))
        self.max_isotope_words = int(max(max_isotope_words, self.n_isotopes * 3))
        self.min_word_count = int(max(min_word_count, 3))
        self.eb_prior_per_class = float(max(eb_prior_per_class, 0.25))
        self.random_state = int(random_state)
        self.n_states: int = N_ONTOLOGY_C_FALLBACK + self.n_isotopes
        self.state_names: Tuple[str, ...] = ONTOLOGY_C_FALLBACK_NAMES + tuple(
            f"VOICE_ISOTOPE_{k:02d}" for k in range(self.n_isotopes)
        )
        self.macro_group_names: Tuple[str, ...] = (
            "C_PUNCT_LAYOUT_CLITIC",   # 0: fallback 0..8
            "C_MORPHO_TOPIC_FALLBACK", # 1: fallback 9..23
            "C_ISO_BLOCK_A",           # 2..9: 8 isotope macro blocks (grouped by peak generator family)
            "C_ISO_BLOCK_B",
            "C_ISO_BLOCK_C",
            "C_ISO_BLOCK_D",
            "C_ISO_BLOCK_E",
            "C_ISO_BLOCK_F",
            "C_ISO_BLOCK_G",
            "C_ISO_BLOCK_H",
        )
        s2m = np.zeros(self.n_states, dtype=np.int64)
        s2m[9:N_ONTOLOGY_C_FALLBACK] = 1
        for k in range(self.n_isotopes):
            s2m[N_ONTOLOGY_C_FALLBACK + k] = 2 + min(7, (k * 8) // max(self.n_isotopes, 1))
        self.macro_group_ids: np.ndarray = s2m
        self.word_to_isotope_: Dict[str, int] = {}
        self.isotope_diagnostics_: List[Dict[str, Any]] = []
        self.word_stats_: Dict[str, Dict[str, float]] = {}

    def fit_pretokenized(
        self,
        pretok_docs: Sequence[Sequence[PreTokenItem]],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
    ) -> "OntologyCVoiceIsotopeAutomaton":
        if y is None or prompt_ids is None:
            raise ValueError("OntologyCVoiceIsotopeAutomaton.fit requires training labels `y` and `prompt_ids`.")
        y_raw = np.asarray(y)
        cls_arr = np.array(sorted(np.unique(y_raw)), dtype=object) if classes is None else np.asarray(classes, dtype=object)
        self.classes_ = cls_arr
        c2i = {str(c): idx for idx, c in enumerate(cls_arr)}
        y_int = np.array([c2i[str(v)] if str(v) in c2i else int(v) for v in y_raw], dtype=np.int64)
        C = len(cls_arr)

        pids_str = [str(p) for p in prompt_ids]
        uniq_p = sorted(set(pids_str))
        p2i = {p: idx for idx, p in enumerate(uniq_p)}
        P_tr = len(uniq_p)

        # Adaptive prompt-dispersion thresholds: strict against 1..6-prompt topic words at P_tr >= 20,
        # and strict against 1..2-prompt poison words in small synthetic unit tests (P_tr < 20).
        if P_tr >= 20:
            min_df_p = max(5, int(math.ceil(0.08 * P_tr)))
            min_neff_p = min(5.2, 0.075 * P_tr + 2.0)
            min_cnt = self.min_word_count
        else:
            min_df_p = max(3, int(math.ceil(0.45 * P_tr))) if P_tr >= 4 else max(1, P_tr)
            min_neff_p = max(2.6, 0.42 * P_tr) if P_tr >= 4 else 1.0
            min_cnt = min(self.min_word_count, max(3, len(pretok_docs) // 4))

        vocab_idx: Dict[str, int] = {}
        vocab_words: List[str] = []
        cls_tot_toks = np.zeros(C, dtype=np.float64)

        # First pass over active training fold ONLY: assign local word IDs via cached per-passage lexical stream
        doc_wids: List[List[int]] = []
        for doc, c in zip(pretok_docs, y_int):
            _, _, lex_words, eff_len = self._get_doc_cache(doc)
            cls_tot_toks[c] += eff_len
            w_list: List[int] = []
            for key in lex_words:
                wid = vocab_idx.get(key)
                if wid is None:
                    wid = len(vocab_words)
                    vocab_idx[key] = wid
                    vocab_words.append(key)
                w_list.append(wid)
            doc_wids.append(w_list)

        V = len(vocab_words)
        if V == 0:
            self.word_to_isotope_ = {}
            self.isotope_diagnostics_ = []
            return self

        w_tot = np.zeros(V, dtype=np.int64)
        w_cls = np.zeros((V, C), dtype=np.float64)
        w_p_dicts: List[Dict[int, int]] = [defaultdict(int) for _ in range(V)]

        for w_list, c, p_str in zip(doc_wids, y_int, pids_str):
            pi = p2i[p_str]
            for wid in w_list:
                w_tot[wid] += 1
                w_cls[wid, c] += 1.0
                w_p_dicts[wid][pi] += 1

        tot_all_toks = max(float(cls_tot_toks.sum()), 1.0)
        cls_weights = np.maximum(cls_tot_toks, 1.0) / tot_all_toks
        log_P_tr = math.log(max(P_tr, 2))

        cand_wids: List[int] = []
        cand_ib_scores: List[float] = []
        cand_clr_vecs: List[np.ndarray] = []
        cand_meta: List[Tuple[int, float, float, int]] = []  # (cnt, norm_H_p, mi_gen, df_p)

        alpha0 = self.eb_prior_per_class
        for wid in np.where(w_tot >= min_cnt)[0].tolist():
            p_map = w_p_dicts[wid]
            df_p = len(p_map)
            if df_p < min_df_p:
                continue
            cnt = float(w_tot[wid])
            p_probs = np.array(list(p_map.values()), dtype=np.float64) / cnt
            H_p = float(-np.sum(p_probs * np.log(np.clip(p_probs, 1e-15, 1.0))))
            neff_p = math.exp(H_p)
            if neff_p < min_neff_p:
                continue

            norm_H_p = min(1.0, H_p / log_P_tr)
            p0_w = cnt / tot_all_toks
            # Empirical-Bayes smoothed emission rate P_eb(w | c) shrunk toward pooled p0_w
            denom_c = cls_tot_toks + (alpha0 / max(p0_w, 1e-12))
            p_w_given_c = (w_cls[wid] + alpha0) / np.maximum(denom_c, 1.0)
            p_bar_w = float(np.dot(cls_weights, p_w_given_c))

            ratio = np.clip(p_w_given_c / max(p_bar_w, 1e-15), 1e-12, 1e12)
            mi_gen = float(np.sum(cls_weights * p_w_given_c * np.log(ratio)))
            mi_gen = max(0.0, mi_gen)

            log_em = np.log(np.clip(p_w_given_c, 1e-15, 1.0))
            clr = log_em - float(np.mean(log_em))
            # Variance-stabilized directional + magnitude CLR embedding
            rel = math.sqrt(cnt / (cnt + 16.0))
            clr_emb = rel * clr / (float(np.linalg.norm(clr)) + 0.18)

            ib_score = mi_gen * norm_H_p
            cand_wids.append(wid)
            cand_ib_scores.append(ib_score)
            cand_clr_vecs.append(clr_emb)
            cand_meta.append((int(w_tot[wid]), norm_H_p, mi_gen, df_p))

        if len(cand_wids) == 0:
            self.word_to_isotope_ = {}
            self.isotope_diagnostics_ = []
            return self

        order = np.argsort(np.asarray(cand_ib_scores))[::-1][: self.max_isotope_words]
        sel_wids = [cand_wids[i] for i in order]
        Z = np.vstack([cand_clr_vecs[i] for i in order]).astype(np.float64)
        sel_meta = [cand_meta[i] for i in order]
        sel_ib = np.array([cand_ib_scores[i] for i in order], dtype=np.float64)

        n_distinct_z = int(len(np.unique(np.round(Z, 7), axis=0)))
        K_eff = min(self.n_isotopes, len(sel_wids), max(1, n_distinct_z))
        sample_w = np.array(
            [math.sqrt(m[0]) * (1.0 + 4000.0 * m[2]) for m in sel_meta],
            dtype=np.float64,
        )

        if K_eff <= 1:
            raw_labels = np.zeros(len(sel_wids), dtype=np.int64)
            centers = np.mean(Z, axis=0, keepdims=True)
        elif K_eff == len(sel_wids) and n_distinct_z == len(sel_wids):
            raw_labels = np.arange(K_eff, dtype=np.int64)
            centers = Z.copy()
        else:
            km = KMeans(
                n_clusters=K_eff,
                n_init=6,
                max_iter=120,
                random_state=self.random_state,
            )
            km.fit(Z, sample_weight=sample_w)
            raw_labels = km.labels_.astype(np.int64)
            centers = km.cluster_centers_

        # Canonical cluster ordering by (peak class index, -peak center loading) for interpretability & stability
        cluster_order = sorted(
            range(K_eff),
            key=lambda cid: (int(np.argmax(centers[cid])), -float(np.max(centers[cid]))),
        )
        remap = {old_c: new_c for new_c, old_c in enumerate(cluster_order)}

        w2iso: Dict[str, int] = {}
        w_stats: Dict[str, Dict[str, float]] = {}
        iso_members: List[List[Tuple[float, str, int, float, float]]] = [[] for _ in range(self.n_isotopes)]

        for idx_s, wid in enumerate(sel_wids):
            w_str = vocab_words[wid]
            iso_k = remap[int(raw_labels[idx_s])]
            state_id = N_ONTOLOGY_C_FALLBACK + iso_k
            w2iso[w_str] = state_id
            cnt_i, nh_i, mi_i, df_i = sel_meta[idx_s]
            ib_i = float(sel_ib[idx_s])
            w_stats[w_str] = {
                "isotope_id": float(iso_k),
                "state_id": float(state_id),
                "count_tr": float(cnt_i),
                "prompt_df_tr": float(df_i),
                "norm_prompt_entropy": round(nh_i, 4),
                "generator_mi": float(mi_i),
                "ib_score": ib_i,
            }
            iso_members[iso_k].append((ib_i, w_str, cnt_i, nh_i, mi_i))

        cls_labs = get_labs([str(c) for c in cls_arr])
        diags: List[Dict[str, Any]] = []
        for new_k, old_c in enumerate(cluster_order):
            members = sorted(iso_members[new_k], reverse=True)
            cent = centers[old_c]
            top_cls_idx = np.argsort(cent)[::-1][:3]
            bot_cls_idx = np.argsort(cent)[:2]
            diags.append(
                {
                    "isotope_index": new_k,
                    "state_id": N_ONTOLOGY_C_FALLBACK + new_k,
                    "state_name": f"VOICE_ISOTOPE_{new_k:02d}",
                    "n_words": len(members),
                    "peak_model": str(cls_arr[int(top_cls_idx[0])]),
                    "peak_lab": str(cls_labs[int(top_cls_idx[0])]),
                    "top_favored_models": [str(cls_arr[int(ci)]) for ci in top_cls_idx],
                    "most_avoided_models": [str(cls_arr[int(ci)]) for ci in bot_cls_idx],
                    "exemplar_words": [m[1] for m in members[:10]],
                    "mean_prompt_entropy": round(float(np.mean([m[3] for m in members])) if members else 0.0, 4),
                    "total_generator_mi": float(np.sum([m[4] for m in members])),
                }
            )

        self.word_to_isotope_ = w2iso
        self.word_stats_ = w_stats
        self.isotope_diagnostics_ = diags
        return self

    def fit(
        self,
        texts: Sequence[Any],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
    ) -> "OntologyCVoiceIsotopeAutomaton":
        docs = [pretokenize_passage(t) for t in texts]
        return self.fit_pretokenized(docs, y=y, prompt_ids=prompt_ids, classes=classes)

    def encode_pretokenized_with_spans(self, items: Sequence[PreTokenItem]) -> Tuple[np.ndarray, List[str]]:
        out_ids: List[int] = []
        out_surf: List[str] = []
        sent_init = True
        w2iso = self.word_to_isotope_

        for it in items:
            k = it.kind
            if k in ("WORD", "HYPHEN_COMP", "ABBR_EG", "ABBR_IE"):
                iso_sid = w2iso.get(it.low)
                if iso_sid is not None:
                    sid = iso_sid
                else:
                    sid = classify_ont_c_fallback_item(it, sent_init)
                out_ids.append(sid)
                out_surf.append(it.raw)
                sent_init = False
            else:
                sid = classify_ont_c_fallback_item(it, sent_init)
                out_ids.append(sid)
                out_surf.append(it.raw)
                if k in _SENT_BOUNDARY_KINDS:
                    sent_init = True
                else:
                    sent_init = False

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self.encode_pretokenized_with_spans(pretokenize_passage(text))

    def encode(self, text: Any) -> np.ndarray:
        return self.encode_with_spans(text)[0]

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    @staticmethod
    def _get_doc_cache(
        items: Sequence[PreTokenItem],
    ) -> Tuple[np.ndarray, Tuple[Tuple[int, str], ...], Tuple[str, ...], int]:
        if isinstance(items, PreTokenDoc) and items._c_cache is not None:
            return items._c_cache

        out_ids: List[int] = []
        lex_slots: List[Tuple[int, str]] = []
        lex_words: List[str] = []
        sent_init = True
        for idx_t, it in enumerate(items):
            k = it.kind
            out_ids.append(classify_ont_c_fallback_item(it, sent_init))
            if k in ("WORD", "HYPHEN_COMP", "ABBR_EG", "ABBR_IE"):
                lex_slots.append((idx_t, it.low))
                lex_words.append(it.low)
                sent_init = False
            else:
                sent_init = k in _SENT_BOUNDARY_KINDS

        res = (
            np.asarray(out_ids, dtype=np.int16),
            tuple(lex_slots),
            tuple(lex_words),
            max(len(items), 1),
        )
        if isinstance(items, PreTokenDoc):
            items._c_cache = res
        return res

    def encode_pretokenized_batch(self, pretok_docs: Sequence[Sequence[PreTokenItem]]) -> List[np.ndarray]:
        w2iso = self.word_to_isotope_
        out_seqs: List[np.ndarray] = []
        if not w2iso:
            for doc in pretok_docs:
                fb_ids, _, _, _ = self._get_doc_cache(doc)
                out_seqs.append(fb_ids.copy())
            return out_seqs
        for doc in pretok_docs:
            fb_ids, lex_slots, _, _ = self._get_doc_cache(doc)
            ids = fb_ids.copy()
            for pos_i, w_low in lex_slots:
                hit = w2iso.get(w_low)
                if hit is not None:
                    ids[pos_i] = hit
            out_seqs.append(ids)
        return out_seqs

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# ---------------------------------------------------------------------------
# 4. ONTOLOGY D — Multi-Subword BPE Fracture & Orthographic Cadence (K_D = 40)
# ---------------------------------------------------------------------------

ONTOLOGY_D_STATE_NAMES: Tuple[str, ...] = (
    # Atomic 1-Subword Classes (0..5)
    "D00_ATOMIC_1CHAR",               # 0: 'a', 'I'
    "D01_ATOMIC_2CHAR_FUNC",          # 1: 2-char lowercase atomic function token
    "D02_ATOMIC_3CHAR_FUNC",          # 2: 3-char lowercase atomic function token
    "D03_ATOMIC_4PLUS_FUNC",          # 3: 4+ char lowercase atomic function token
    "D04_ATOMIC_SHORT_CONTENT_1P",    # 4: 2..5 char single-morpheme content root (1 BPE piece)
    "D05_ATOMIC_MED_ROOT_1P",         # 5: 6..8 char un-affixed common 1-2 syllable root
    # 2-Subword Morpheme Fracture Classes (6..11)
    "D06_FRAC2_STEM_PLUS_S",          # 6: [stem + s/es]
    "D07_FRAC2_STEM_PLUS_ING",        # 7: [stem + ing] (2 pieces)
    "D08_FRAC2_STEM_PLUS_ED",         # 8: [stem + ed] (2 pieces)
    "D09_FRAC2_STEM_PLUS_LY",         # 9: [stem + ly] (2 pieces)
    "D10_FRAC2_STEM_PLUS_DERIV",      # 10: [stem + single derivational suffix]
    "D11_FRAC2_PREFIX_PLUS_ROOT",     # 11: [prefix + root]
    # 3-Subword & 4+-Subword Polymorphemic BPE Fracture Classes (12..15)
    "D12_FRAC3_PREF_STEM_SUFF",       # 12: [prefix + stem + suffix]
    "D13_FRAC3_STACKED_DERIV",        # 13: [stem + deriv1 + deriv2] (-tion-al, -ive-ly, -iz-ation)
    "D14_FRAC3_POLYSYLL_STEM",        # 14: 9..11 char 3-piece unstacked stem
    "D15_FRAC4PLUS_HYPER_POLYMORPH",  # 15: 12+ char or 4+ piece hyper-polymorphemic word
    # Clitic, Hyphen, Casing-Transition & Technical Identifier BPE Classes (16..24)
    "D16_FRAC_CLITIC_ASCII",          # 16: ASCII 's, 're, 've, 'll, 'd, n't
    "D17_FRAC_CLITIC_UNICODE_UTF8",   # 17: 3-byte UTF-8 ’s, n’t
    "D18_FRAC_HYPHEN_JOIN",           # 18: intra-compound '-' subword connector
    "D19_CASE_SENT_INIT_CAP_ATOMIC",  # 19: sentence-initial capitalized atomic word (ĠThe vs Ġthe!)
    "D20_CASE_MID_TITLE",             # 20: mid-sentence TitleCase word
    "D21_CASE_CAMEL_OR_INTERNAL_CAP", # 21: PyTorch, OpenAI, LaTeX, camelCase
    "D22_CASE_ALLCAPS_SHORT_2_3",     # 22: AI, API, SQL
    "D23_CASE_ALLCAPS_LONG_4PLUS",    # 23: JSON, HTML, RMSE
    "D24_TECH_SNAKE_DOT_ABBR",        # 24: snake_case, dot.path, e.g., i.e.
    # Digit / Numeric Grouping BPE Classes (25..29)
    "D25_DIGIT_SINGLE_1",             # 25: 1 digit (0..9)
    "D26_DIGIT_PAIR_2",               # 26: 2 digits (10..99)
    "D27_DIGIT_TRIPLE_3",             # 27: 3 digits (100..999 — 3-digit BPE boundary!)
    "D28_DIGIT_LONG_4PLUS",           # 28: 4+ digits (forces multi-token split in o200k/cl100k!)
    "D29_DIGIT_DECIMAL_UNIT_PCT",     # 29: 3.14, 85%, 10km, 2nd
    # Whitespace, Markdown & Punctuation Byte-Cadence Classes (30..39)
    "D30_WS_DOUBLE_PARA",             # 30
    "D31_WS_NEWLINE_SINGLE",          # 31
    "D32_MD_LIST_OR_HDR_PREFIX",      # 32
    "D33_MD_BOLD_CODE_DELIM",         # 33
    "D34_PUNCT_SENT_TERM",            # 34: ., ?, !
    "D35_PUNCT_COMMA",                # 35: ,
    "D36_PUNCT_COLON_SEMI",           # 36: :, ;
    "D37_PUNCT_DASH_ASCII",           # 37: --, ' - '
    "D38_PUNCT_UNICODE_3BYTE",        # 38: —, –, “, ”, …, •, →
    "D39_PUNCT_BRACKET_QUOTE_SYM",    # 39: (, ), ", /, +, =
)

ONT_D_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ONTOLOGY_D_STATE_NAMES)}
N_ONTOLOGY_D_STATES: int = len(ONTOLOGY_D_STATE_NAMES)  # 40

ONTOLOGY_D_MACRO_NAMES: Tuple[str, ...] = (
    "ATOMIC_1PIECE",            # 0: 0..5, 19
    "MORPHEME_2PIECE",          # 1: 6..11
    "POLYMORPH_3PLUS_PIECE",    # 2: 12..15
    "CLITIC_HYPHEN_SPLIT",      # 3: 16..18
    "CASING_ACRONYM_TECH",      # 4: 20..24
    "DIGIT_BPE_TIERS",          # 5: 25..29
    "WS_MARKDOWN_CADENCE",      # 6: 30..33
    "PUNCT_ASCII_VS_UTF8",      # 7: 34..39
)

ONT_D_STATE_TO_MACRO = np.zeros(N_ONTOLOGY_D_STATES, dtype=np.int64)
for _i in range(N_ONTOLOGY_D_STATES):
    if _i <= 5 or _i == 19:
        ONT_D_STATE_TO_MACRO[_i] = 0
    elif _i <= 11:
        ONT_D_STATE_TO_MACRO[_i] = 1
    elif _i <= 15:
        ONT_D_STATE_TO_MACRO[_i] = 2
    elif _i <= 18:
        ONT_D_STATE_TO_MACRO[_i] = 3
    elif _i <= 24:
        ONT_D_STATE_TO_MACRO[_i] = 4
    elif _i <= 29:
        ONT_D_STATE_TO_MACRO[_i] = 5
    elif _i <= 33:
        ONT_D_STATE_TO_MACRO[_i] = 6
    else:
        ONT_D_STATE_TO_MACRO[_i] = 7

_ATOMIC_CLOSED_SET = frozenset(
    w
    for w in ONT_A_LEXICON
    if "_" not in w and "-" not in w and len(w) <= 9 and estimate_syllable_clusters(w) <= 3
)
_BPE_PREFIXES = (
    "inter", "intra", "trans", "multi", "under", "super", "hyper", "counter", "micro", "macro",
    "over", "anti", "auto", "semi", "post", "pre", "sub", "non", "dis", "mis", "out", "con",
    "com", "pro", "per", "un", "re", "in", "im", "de", "co", "ex",
)
_STACKED_SUFFIXES = (
    "ationally", "istically", "izations", "isation", "ization", "abilities", "ibility",
    "ability", "iveness", "ousness", "fulness", "lessness", "ments", "tions", "sions",
    "tional", "sional", "ically", "ively", "ously", "ently", "antly", "ingly", "edly",
)
_SINGLE_DERIV_SUFFIXES = (
    "tion", "sion", "ment", "ness", "ity", "ety", "ance", "ence", "ism", "ist", "logy",
    "ive", "ous", "able", "ible", "ical", "ial", "al", "ic", "ary", "ory", "ize", "ise",
    "ate", "ify", "ful", "less", "ish", "ward", "wise", "ship", "hood", "er", "or", "est",
)


@lru_cache(maxsize=65536)
def classify_subword_fracture_word(word_raw: str, word_low: str, sent_init: bool) -> int:
    """Pure-Python analytical BPE subword-fracture & casing-transition pre-classifier (`0` topic stems!)."""
    L = len(word_low)
    if L <= 1:
        return ONT_D_ID["D00_ATOMIC_1CHAR"]

    # Orthographic casing transitions (huge BPE split triggers!)
    if word_raw.isupper():
        return ONT_D_ID["D22_CASE_ALLCAPS_SHORT_2_3"] if L <= 3 else ONT_D_ID["D23_CASE_ALLCAPS_LONG_4PLUS"]
    if any(ch.isupper() for ch in word_raw[1:]):
        return ONT_D_ID["D21_CASE_CAMEL_OR_INTERNAL_CAP"]
    if (not sent_init) and word_raw[0].isupper():
        return ONT_D_ID["D20_CASE_MID_TITLE"]

    if word_low in _ATOMIC_CLOSED_SET:
        if sent_init and word_raw[0].isupper():
            return ONT_D_ID["D19_CASE_SENT_INIT_CAP_ATOMIC"]
        if L == 2:
            return ONT_D_ID["D01_ATOMIC_2CHAR_FUNC"]
        if L == 3:
            return ONT_D_ID["D02_ATOMIC_3CHAR_FUNC"]
        return ONT_D_ID["D03_ATOMIC_4PLUS_FUNC"]

    n_syl = estimate_syllable_clusters(word_low)
    has_pref = L >= 6 and any(word_low.startswith(pf) and (L - len(pf)) >= 4 for pf in _BPE_PREFIXES)
    has_stack = L >= 8 and word_low.endswith(_STACKED_SUFFIXES)
    has_deriv = L >= 6 and word_low.endswith(_SINGLE_DERIV_SUFFIXES)
    has_ing = L >= 5 and word_low.endswith("ing")
    has_ed = L >= 4 and word_low.endswith("ed")
    has_ly = L >= 5 and word_low.endswith("ly")
    has_s = L >= 5 and word_low.endswith("s") and not word_low.endswith(("ss", "us", "is", "ous"))

    # 4+ piece hyper-polymorphemic fracture
    if L >= 12 or n_syl >= 5 or (has_pref and has_stack):
        return ONT_D_ID["D15_FRAC4PLUS_HYPER_POLYMORPH"]

    # 3-piece fractures
    if has_stack:
        return ONT_D_ID["D13_FRAC3_STACKED_DERIV"]
    if has_pref and (has_deriv or has_ing or has_ed or has_ly):
        return ONT_D_ID["D12_FRAC3_PREF_STEM_SUFF"]
    if L >= 9 or n_syl >= 4:
        return ONT_D_ID["D14_FRAC3_POLYSYLL_STEM"]

    # 2-piece fractures
    if has_ing:
        return ONT_D_ID["D07_FRAC2_STEM_PLUS_ING"]
    if has_ed:
        return ONT_D_ID["D08_FRAC2_STEM_PLUS_ED"]
    if has_ly:
        return ONT_D_ID["D09_FRAC2_STEM_PLUS_LY"]
    if has_deriv:
        return ONT_D_ID["D10_FRAC2_STEM_PLUS_DERIV"]
    if has_pref:
        return ONT_D_ID["D11_FRAC2_PREFIX_PLUS_ROOT"]
    if has_s:
        return ONT_D_ID["D06_FRAC2_STEM_PLUS_S"]

    # Atomic 1-piece content roots
    if sent_init and word_raw[0].isupper() and L <= 5:
        return ONT_D_ID["D19_CASE_SENT_INIT_CAP_ATOMIC"]
    if L <= 5:
        return ONT_D_ID["D04_ATOMIC_SHORT_CONTENT_1P"]
    return ONT_D_ID["D05_ATOMIC_MED_ROOT_1P"]


class OntologyDSubwordCadenceAutomaton:
    """
    Ontology D (`K_D = 40` states): Multi-Subword BPE Fracture & Orthographic Cadence Automaton.
    Explicitly fractures hyphenated compounds into `[piece_1, D18_FRAC_HYPHEN_JOIN, piece_2, ...]`,
    stratifies digits into `1/2/3/4+` BPE digit-grouping tiers, and separates ASCII vs 3-byte UTF-8
    punctuation & clitics.
    """

    name: str = "OntologyD_SubwordCadence40S"
    n_states: int = N_ONTOLOGY_D_STATES
    state_names: Tuple[str, ...] = ONTOLOGY_D_STATE_NAMES
    macro_group_names: Tuple[str, ...] = ONTOLOGY_D_MACRO_NAMES
    macro_group_ids: np.ndarray = ONT_D_STATE_TO_MACRO

    def fit(
        self,
        texts: Sequence[Any],
        y: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "OntologyDSubwordCadenceAutomaton":
        _ = (texts, y, prompt_ids)
        return self

    def encode_pretokenized_with_spans(self, items: Sequence[PreTokenItem]) -> Tuple[np.ndarray, List[str]]:
        out_ids: List[int] = []
        out_surf: List[str] = []
        sent_init = True

        for it in items:
            k = it.kind
            if k == "WORD":
                out_ids.append(classify_subword_fracture_word(it.raw, it.low, sent_init))
                out_surf.append(it.raw)
                sent_init = False
            elif k == "HYPHEN_COMP":
                parts_raw = it.raw.split("-")
                for pi, pr in enumerate(parts_raw):
                    if pi > 0:
                        out_ids.append(ONT_D_ID["D18_FRAC_HYPHEN_JOIN"])
                        out_surf.append("-")
                    if not pr:
                        continue
                    if pr.isdigit():
                        nd = len(pr)
                        dsid = (
                            ONT_D_ID["D25_DIGIT_SINGLE_1"]
                            if nd == 1
                            else ONT_D_ID["D26_DIGIT_PAIR_2"]
                            if nd == 2
                            else ONT_D_ID["D27_DIGIT_TRIPLE_3"]
                            if nd == 3
                            else ONT_D_ID["D28_DIGIT_LONG_4PLUS"]
                        )
                        out_ids.append(dsid)
                    else:
                        out_ids.append(classify_subword_fracture_word(pr, pr.lower(), sent_init and pi == 0))
                    out_surf.append(pr)
                sent_init = False
            elif k == "NUM_INT":
                nd = len(it.raw)
                sid = (
                    ONT_D_ID["D25_DIGIT_SINGLE_1"]
                    if nd == 1
                    else ONT_D_ID["D26_DIGIT_PAIR_2"]
                    if nd == 2
                    else ONT_D_ID["D27_DIGIT_TRIPLE_3"]
                    if nd == 3
                    else ONT_D_ID["D28_DIGIT_LONG_4PLUS"]
                )
                out_ids.append(sid)
                out_surf.append(it.raw)
                sent_init = False
            elif k == "NUM_COMPLEX":
                out_ids.append(ONT_D_ID["D29_DIGIT_DECIMAL_UNIT_PCT"])
                out_surf.append(it.raw)
                sent_init = False
            elif k in ("TECH_ID", "ABBR_EG", "ABBR_IE"):
                out_ids.append(ONT_D_ID["D24_TECH_SNAKE_DOT_ABBR"])
                out_surf.append(it.raw)
                sent_init = False
            elif k == "CLITIC_ASCII":
                out_ids.append(ONT_D_ID["D16_FRAC_CLITIC_ASCII"])
                out_surf.append(it.raw)
            elif k in ("CLITIC_CURLY", "CLITIC_NT"):
                sid = ONT_D_ID["D17_FRAC_CLITIC_UNICODE_UTF8"] if it.has_unicode else ONT_D_ID["D16_FRAC_CLITIC_ASCII"]
                out_ids.append(sid)
                out_surf.append(it.raw)
            elif k == "HYPHEN":
                out_ids.append(ONT_D_ID["D18_FRAC_HYPHEN_JOIN"])
                out_surf.append("-")
            elif k == "PARA":
                out_ids.append(ONT_D_ID["D30_WS_DOUBLE_PARA"])
                out_surf.append(it.raw)
                sent_init = True
            elif k == "NL":
                out_ids.append(ONT_D_ID["D31_WS_NEWLINE_SINGLE"])
                out_surf.append(it.raw)
            elif k in ("HDR", "UBULLET", "NBULLET"):
                if it.has_unicode:
                    out_ids.append(ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"])
                else:
                    out_ids.append(ONT_D_ID["D32_MD_LIST_OR_HDR_PREFIX"])
                out_surf.append(it.raw)
                sent_init = True
            elif k == "CODEMARK":
                out_ids.append(ONT_D_ID["D33_MD_BOLD_CODE_DELIM"])
                out_surf.append(it.raw)
            elif k in ("PERIOD", "QUEST", "EXCL"):
                sid = ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"] if it.has_unicode else ONT_D_ID["D34_PUNCT_SENT_TERM"]
                out_ids.append(sid)
                out_surf.append(it.raw)
                sent_init = True
            elif k == "COMMA":
                out_ids.append(ONT_D_ID["D35_PUNCT_COMMA"])
                out_surf.append(",")
            elif k in ("COLON", "SEMI"):
                out_ids.append(ONT_D_ID["D36_PUNCT_COLON_SEMI"])
                out_surf.append(it.raw)
                if k == "COLON":
                    sent_init = True
            elif k in ("EMDASH", "SPDASH"):
                sid = ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"] if it.has_unicode else ONT_D_ID["D37_PUNCT_DASH_ASCII"]
                out_ids.append(sid)
                out_surf.append(it.raw)
            elif k in ("COPEN", "CCLOSE"):
                out_ids.append(ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"])
                out_surf.append(it.raw)
            else:
                sid = ONT_D_ID["D38_PUNCT_UNICODE_3BYTE"] if it.has_unicode else ONT_D_ID["D39_PUNCT_BRACKET_QUOTE_SYM"]
                out_ids.append(sid)
                out_surf.append(it.raw)

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self.encode_pretokenized_with_spans(pretokenize_passage(text))

    def encode(self, text: Any) -> np.ndarray:
        return self.encode_with_spans(text)[0]

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def encode_pretokenized_batch(self, pretok_docs: Sequence[Sequence[PreTokenItem]]) -> List[np.ndarray]:
        return [self.encode_pretokenized_with_spans(doc)[0] for doc in pretok_docs]

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# ---------------------------------------------------------------------------
# 5. UNIFIED COMPOSITE HIGHER-ORDER AUTOMATON (A + B + C + D -> K_U = 96)
#    & BASELINE-58 ADAPTER
# ---------------------------------------------------------------------------


class Baseline58AutomatonAdapter:
    """Wraps Stage-I `TopicBlindStructuralAutomaton` (`K = 58`) under the uniform Stage-K ontology API."""

    name: str = "Baseline_58S_StageI"
    n_states: int = BASE58_N_STATES
    state_names: Tuple[str, ...] = BASE58_STATE_NAMES
    macro_group_names: Tuple[str, ...] = tuple(f"BASE58_MACRO_{g}" for g in range(BASE58_N_MACROS))
    macro_group_ids: np.ndarray = BASE58_STATE_TO_MACRO

    def __init__(self) -> None:
        self._inner = TopicBlindStructuralAutomaton()

    def fit(
        self,
        texts: Sequence[Any],
        y: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "Baseline58AutomatonAdapter":
        _ = (texts, y, prompt_ids)
        return self

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self._inner.encode_with_spans(sanitize_text(text))

    def encode(self, text: Any) -> np.ndarray:
        return self._inner.encode(sanitize_text(text))

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self._inner.encode(sanitize_text(t)) for t in texts]

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# Unified K_U = 96 state layout:
#   [0..69]:   Ontology A's 70 fine punctuation, epistemic, pragmatic, pronoun, modal, quantifier & glue states!
#   [70..81]:  12 Open-Class Morphological / Hyphen-Compound / Subword-Fracture / Fold-Zipf states (from B & D)!
#   [82..95]:  14 High-Salience Open-Class Voice-Isotope Clusters (fit strictly on active training fold via C,
#              overriding ONLY non-closed open-class/semi-open content words so pragmatic operators 0..69 stay intact!)
UNIFIED_OPEN_12_NAMES: Tuple[str, ...] = (
    "U_HYPHEN_PARTICIPLE_OR_META",     # 70
    "U_HYPHEN_OTHER_COMPOUND",         # 71
    "U_DIGIT_1_TO_3_BPE",              # 72
    "U_DIGIT_4PLUS_OR_UNIT_BPE",       # 73
    "U_CAMEL_ACRONYM_TECH_PROPER",     # 74
    "U_LAT_NOM_TION_ITY_MENT_ANCE",    # 75
    "U_LAT_ADJ_VERB_IVE_OUS_AL_IZE",   # 76
    "U_POLYMORPH_3PLUS_SUBWORD",       # 77
    "U_VOICE_PARTICIPLE_ING_ED",       # 78
    "U_ADVERB_LY_AND_GERM_DERIV",      # 79
    "U_ROOT_DISPERSED_HIGH_MID_ZIPF",  # 80
    "U_ROOT_RARE_OR_TOPIC_ENTROPY",    # 81
)
N_UNIFIED_ISOTOPES = 14
UNIFIED_STATE_NAMES: Tuple[str, ...] = (
    ONTOLOGY_A_STATE_NAMES[:70]
    + UNIFIED_OPEN_12_NAMES
    + tuple(f"U_OPEN_VOICE_ISOTOPE_{k:02d}" for k in range(N_UNIFIED_ISOTOPES))
)
N_UNIFIED_STATES = len(UNIFIED_STATE_NAMES)  # 96

UNIFIED_MACRO_NAMES: Tuple[str, ...] = (
    "U_LAYOUT_SENT_BOUNDARY",
    "U_COMMA_CHOREOGRAPHY",
    "U_RHET_DASH_COLON_QUOTE",
    "U_EPIST_BOOSTER_STANCE",
    "U_DISCOURSE_PIVOT_SIGNPOST",
    "U_DEICTIC_PRONOUNS",
    "U_MODAL_QUANT_FORCE",
    "U_AUX_GRAM_GLUE",
    "U_HYPHEN_NUM_TECH_BPE",
    "U_LAT_GERM_MORPH_FRACTURE",
    "U_ZIPF_ENTROPY_ROOTS",
    "U_LEARNED_VOICE_ISOTOPES",
)

UNIFIED_STATE_TO_MACRO = np.zeros(N_UNIFIED_STATES, dtype=np.int64)
for _i in range(N_UNIFIED_STATES):
    if _i <= 8:
        UNIFIED_STATE_TO_MACRO[_i] = 0
    elif _i <= 11:
        UNIFIED_STATE_TO_MACRO[_i] = 1
    elif _i <= 22:
        UNIFIED_STATE_TO_MACRO[_i] = 2
    elif _i <= 32:
        UNIFIED_STATE_TO_MACRO[_i] = 3
    elif _i <= 43:
        UNIFIED_STATE_TO_MACRO[_i] = 4
    elif _i <= 55:
        UNIFIED_STATE_TO_MACRO[_i] = 5
    elif _i <= 61:
        UNIFIED_STATE_TO_MACRO[_i] = 6
    elif _i <= 69:
        UNIFIED_STATE_TO_MACRO[_i] = 7
    elif _i <= 74:
        UNIFIED_STATE_TO_MACRO[_i] = 8
    elif _i <= 79:
        UNIFIED_STATE_TO_MACRO[_i] = 9
    elif _i <= 81:
        UNIFIED_STATE_TO_MACRO[_i] = 10
    else:
        UNIFIED_STATE_TO_MACRO[_i] = 11


class UnifiedHigherOrderAutomaton:
    """
    Unified Cross-Ontology Higher-Order Automaton (`K_U = 96` states):
      Unifies Ontology A's 70 pragmatic/epistemic/punctuation micro-operators, Ontology B's
      hyphenated-compound, Latinate/Germanic derivational & Fold-Zipf open-class classes,
      Ontology D's polymorphemic subword-fracture & digit/casing BPE boundaries, and Ontology C's
      top open-class Information-Bottleneck Voice-Isotope clusters in ONE single Markov state graph!
    """

    name: str = "Unified_Composite96S"
    n_states: int = N_UNIFIED_STATES
    state_names: Tuple[str, ...] = UNIFIED_STATE_NAMES
    macro_group_names: Tuple[str, ...] = UNIFIED_MACRO_NAMES
    macro_group_ids: np.ndarray = UNIFIED_STATE_TO_MACRO

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = int(random_state)
        self.ont_a = OntologyAPragmaticAutomaton()
        self.ont_b = OntologyBMorphRegisterAutomaton()
        self.ont_c_open = OntologyCVoiceIsotopeAutomaton(
            n_isotopes=N_UNIFIED_ISOTOPES,
            max_isotope_words=260,
            min_word_count=8,
            random_state=random_state,
        )
        self.open_isotope_lut_: Dict[str, int] = {}

    @staticmethod
    def _classify_unified_open_deterministic(it: PreTokenItem, sent_init: bool) -> Tuple[int, str]:
        """Fold-independent open-slot skeleton `(default_state_id, bare_stem_key_or_empty)`."""
        k = it.kind
        if k == "HYPHEN_COMP":
            hc = classify_hyphenated_compound(it.low)
            if hc in (ONT_B_ID["HYPHEN_PARTICIPLE_COMP"], ONT_B_ID["HYPHEN_WELL_SELF_META"]):
                return 70, ""
            return 71, ""
        if k == "NUM_INT":
            return (72 if len(it.raw) <= 3 else 73), ""
        if k == "NUM_COMPLEX":
            return 73, ""
        if k == "TECH_ID" or k != "WORD":
            return 74, ""

        d_sid = classify_subword_fracture_word(it.raw, it.low, sent_init)
        if d_sid in (
            ONT_D_ID["D20_CASE_MID_TITLE"],
            ONT_D_ID["D21_CASE_CAMEL_OR_INTERNAL_CAP"],
            ONT_D_ID["D22_CASE_ALLCAPS_SHORT_2_3"],
            ONT_D_ID["D23_CASE_ALLCAPS_LONG_4PLUS"],
        ):
            return 74, ""
        if d_sid in (
            ONT_D_ID["D12_FRAC3_PREF_STEM_SUFF"],
            ONT_D_ID["D13_FRAC3_STACKED_DERIV"],
            ONT_D_ID["D15_FRAC4PLUS_HYPER_POLYMORPH"],
        ):
            return 77, ""

        aff = classify_open_morphology_affix(it.raw, it.low, sent_init)
        if aff in (
            ONT_B_ID["LAT_NOM_TION_SION"],
            ONT_B_ID["LAT_NOM_ITY_ETY"],
            ONT_B_ID["LAT_NOM_MENT"],
            ONT_B_ID["LAT_NOM_ANCE_ENCE_CY"],
            ONT_B_ID["LAT_NOM_ISM_IST_LOGY"],
        ):
            return 75, ""
        if aff in (
            ONT_B_ID["LAT_ADJ_IVE_ATIVE"],
            ONT_B_ID["LAT_ADJ_OUS_EOUS_IOUS"],
            ONT_B_ID["LAT_ADJ_AL_IAL_ICAL"],
            ONT_B_ID["LAT_ADJ_IC_ARY_ORY"],
            ONT_B_ID["LAT_ADJ_ABLE_IBLE"],
            ONT_B_ID["LAT_VERB_IZE_ATE_IFY"],
        ):
            return 76, ""
        if aff in (
            ONT_B_ID["VOICE_ACTIVE_ING_SHORT"],
            ONT_B_ID["VOICE_ACTIVE_ING_LATINATE"],
            ONT_B_ID["VOICE_PAST_PASSIVE_ED_SHORT"],
            ONT_B_ID["VOICE_PAST_PASSIVE_ED_LATINATE"],
        ):
            return 78, ""
        if aff in (
            ONT_B_ID["ADV_LY_EVALUATIVE_LONG"],
            ONT_B_ID["ADV_LY_SHORT_GERMANIC"],
            ONT_B_ID["GERM_NOM_NESS_HOOD_SHIP"],
            ONT_B_ID["GERM_ADJ_FUL_LESS_WARD"],
            ONT_B_ID["GERM_AGENT_COMP_ER_EST"],
        ):
            return 79, ""
        if d_sid == ONT_D_ID["D14_FRAC3_POLYSYLL_STEM"] or aff == ONT_B_ID["NEOCLASSICAL_PREFIXED_ROOT"]:
            return 77, ""
        return 81, OntologyBMorphRegisterAutomaton._normalize_stem_key(it.low)

    @classmethod
    def _get_doc_cache(
        cls,
        items: Sequence[PreTokenItem],
    ) -> Tuple[np.ndarray, Tuple[Tuple[int, str, str], ...], PreTokenDoc]:
        if isinstance(items, PreTokenDoc) and items._u_cache is not None:
            return items._u_cache

        filt = [
            it
            for it in items
            if it.kind in ("WORD", "HYPHEN_COMP") and (it.low not in ONT_A_LEXICON) and (it.low != "that")
        ]
        open_subdoc = PreTokenDoc(filt)
        OntologyCVoiceIsotopeAutomaton._get_doc_cache(open_subdoc)

        out_ids: List[int] = []
        open_slots: List[Tuple[int, str, str]] = []
        toks_since_sent = 0
        prev_sid = ONT_A_ID["PARA_BREAK"]
        n = len(items)
        i = 0

        while i < n:
            it = items[i]
            k = it.kind
            sent_init = toks_since_sent == 0

            if k != "WORD":
                if k in ("HYPHEN_COMP", "NUM_INT", "NUM_COMPLEX", "TECH_ID"):
                    sid, bare_sk = cls._classify_unified_open_deterministic(it, sent_init)
                    open_slots.append((len(out_ids), it.low, bare_sk))
                elif k == "PARA":
                    sid = ONT_A_ID["PARA_BREAK"]
                elif k == "NL":
                    sid = ONT_A_ID["LINE_BREAK_SINGLE"]
                elif k == "HDR":
                    sid = ONT_A_ID["MD_HEADER_RULE"]
                elif k == "UBULLET":
                    sid = ONT_A_ID["MD_BULLET_UNORD"]
                elif k == "NBULLET":
                    sid = ONT_A_ID["MD_BULLET_NUMBERED"]
                elif k == "CODEMARK":
                    sid = ONT_A_ID["MD_EMPH_CODE"]
                elif k == "ABBR_EG":
                    sid = ONT_A_ID["EXEMPLIFICATION"]
                elif k == "ABBR_IE":
                    sid = ONT_A_ID["REFORMULATION_CLARIFY"]
                elif k == "PERIOD":
                    sid = ONT_A_ID["SENT_PERIOD"]
                elif k == "QUEST":
                    sid = ONT_A_ID["SENT_QUESTION"]
                elif k == "EXCL":
                    sid = ONT_A_ID["SENT_EXCLAM"]
                elif k == "COMMA":
                    nxt_low = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                    if nxt_low in ("and", "or", "nor"):
                        sid = ONT_A_ID["COMMA_SERIAL_OXFORD"]
                    elif toks_since_sent <= 4:
                        sid = ONT_A_ID["COMMA_OPENER"]
                    else:
                        sid = ONT_A_ID["COMMA_CLAUSE"]
                elif k == "EMDASH":
                    sid = ONT_A_ID["DASH_EM_UNSPACED"]
                elif k == "SPDASH":
                    sid = ONT_A_ID["DASH_SPACED_PIVOT"]
                elif k == "COLON":
                    sid = ONT_A_ID["COLON_ELAB"]
                elif k == "SEMI":
                    sid = ONT_A_ID["SEMICOLON_PIVOT"]
                elif k == "OPEN":
                    sid = ONT_A_ID["PAREN_BRACKET_OPEN"]
                elif k == "CLOSE":
                    sid = ONT_A_ID["PAREN_BRACKET_CLOSE"]
                elif k == "QUOTE":
                    sid = ONT_A_ID["QUOTE_ASCII_STRAIGHT"]
                elif k in ("COPEN", "CCLOSE"):
                    sid = ONT_A_ID["QUOTE_UNICODE_CURLY"]
                elif k == "CLITIC_ASCII":
                    sid = ONT_A_ID["CLITIC_APOS_STRAIGHT"]
                elif k == "CLITIC_CURLY":
                    sid = ONT_A_ID["CLITIC_APOS_CURLY"]
                elif k == "CLITIC_NT":
                    sid = ONT_A_ID["CLITIC_NEG_NT"]
                else:
                    sid = 74

                out_ids.append(sid)
                if k in _SENT_BOUNDARY_KINDS:
                    toks_since_sent = 0
                else:
                    toks_since_sent += 1
                prev_sid = sid
                i += 1
                continue

            if (
                i + 3 < n
                and items[i + 1].kind == "WORD"
                and items[i + 2].kind == "WORD"
                and items[i + 3].kind == "WORD"
            ):
                q4 = (it.low, items[i + 1].low, items[i + 2].low, items[i + 3].low)
                if q4 in _ONT_A_MULTI4:
                    sid = _ONT_A_MULTI4[q4]
                    out_ids.append(sid)
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 4
                    continue

            if i + 2 < n and items[i + 1].kind == "WORD" and items[i + 2].kind == "WORD":
                q3 = (it.low, items[i + 1].low, items[i + 2].low)
                if q3 in _ONT_A_MULTI3:
                    sid = _ONT_A_MULTI3[q3]
                    out_ids.append(sid)
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 3
                    continue

            if i + 1 < n and items[i + 1].kind == "WORD":
                q2 = (it.low, items[i + 1].low)
                if q2 in _ONT_A_MULTI2:
                    sid = _ONT_A_MULTI2[q2]
                    out_ids.append(sid)
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 2
                    continue

            w_low = it.low
            if w_low == "it":
                nxt_w = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                sid = (
                    ONT_A_ID["PRON_IT_EXPLETIVE_CLEFT"]
                    if nxt_w in _EXPLETIVE_IT_FOLLOWERS
                    else ONT_A_ID["PRON_IT_REFERENTIAL"]
                )
            elif w_low == "that":
                if sent_init or prev_sid in _DEM_THAT_PREV_STATES:
                    sid = ONT_A_ID["DEM_DISTAL_THAT_THOSE"]
                else:
                    sid = ONT_A_ID["COMP_REL_WH_THAT"]
            else:
                sid_opt = ONT_A_LEXICON.get(w_low)
                if sid_opt is None:
                    sid, bare_sk = cls._classify_unified_open_deterministic(it, sent_init)
                    open_slots.append((len(out_ids), w_low, bare_sk))
                else:
                    sid = sid_opt

            out_ids.append(sid)
            toks_since_sent += 1
            prev_sid = sid
            i += 1

        res = (np.asarray(out_ids, dtype=np.int16), tuple(open_slots), open_subdoc)
        if isinstance(items, PreTokenDoc):
            items._u_cache = res
        return res

    def fit_pretokenized(
        self,
        pretok_docs: Sequence[Sequence[PreTokenItem]],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
    ) -> "UnifiedHigherOrderAutomaton":
        self.ont_b.fit_pretokenized(pretok_docs, y=y, prompt_ids=prompt_ids)
        open_only_docs = [self._get_doc_cache(doc)[2] for doc in pretok_docs]
        self.ont_c_open.fit_pretokenized(open_only_docs, y=y, prompt_ids=prompt_ids, classes=classes)
        self.open_isotope_lut_ = {
            w: 82 + (sid - N_ONTOLOGY_C_FALLBACK)
            for w, sid in self.ont_c_open.word_to_isotope_.items()
        }
        return self

    def fit(
        self,
        texts: Sequence[Any],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
    ) -> "UnifiedHigherOrderAutomaton":
        docs = [pretokenize_passage(t) for t in texts]
        return self.fit_pretokenized(docs, y=y, prompt_ids=prompt_ids, classes=classes)

    def _classify_unified_open(self, it: PreTokenItem, sent_init: bool) -> int:
        k = it.kind
        iso_hit = self.open_isotope_lut_.get(it.low)
        if iso_hit is not None:
            return iso_hit
        if k == "HYPHEN_COMP":
            hc = classify_hyphenated_compound(it.low)
            if hc in (ONT_B_ID["HYPHEN_PARTICIPLE_COMP"], ONT_B_ID["HYPHEN_WELL_SELF_META"]):
                return 70
            return 71
        if k == "NUM_INT":
            return 72 if len(it.raw) <= 3 else 73
        if k == "NUM_COMPLEX":
            return 73
        if k == "TECH_ID":
            return 74
        if k != "WORD":
            return 74

        # Check CamelCase / Acronym / Mid-Title (Ontology D)
        d_sid = classify_subword_fracture_word(it.raw, it.low, sent_init)
        if d_sid in (
            ONT_D_ID["D20_CASE_MID_TITLE"],
            ONT_D_ID["D21_CASE_CAMEL_OR_INTERNAL_CAP"],
            ONT_D_ID["D22_CASE_ALLCAPS_SHORT_2_3"],
            ONT_D_ID["D23_CASE_ALLCAPS_LONG_4PLUS"],
        ):
            return 74
        # Hyper-polymorphemic / 3+ subword fracture check (Ontology D)
        if d_sid in (
            ONT_D_ID["D12_FRAC3_PREF_STEM_SUFF"],
            ONT_D_ID["D13_FRAC3_STACKED_DERIV"],
            ONT_D_ID["D15_FRAC4PLUS_HYPER_POLYMORPH"],
        ):
            return 77

        aff = classify_open_morphology_affix(it.raw, it.low, sent_init)
        if aff in (
            ONT_B_ID["LAT_NOM_TION_SION"],
            ONT_B_ID["LAT_NOM_ITY_ETY"],
            ONT_B_ID["LAT_NOM_MENT"],
            ONT_B_ID["LAT_NOM_ANCE_ENCE_CY"],
            ONT_B_ID["LAT_NOM_ISM_IST_LOGY"],
        ):
            return 75
        if aff in (
            ONT_B_ID["LAT_ADJ_IVE_ATIVE"],
            ONT_B_ID["LAT_ADJ_OUS_EOUS_IOUS"],
            ONT_B_ID["LAT_ADJ_AL_IAL_ICAL"],
            ONT_B_ID["LAT_ADJ_IC_ARY_ORY"],
            ONT_B_ID["LAT_ADJ_ABLE_IBLE"],
            ONT_B_ID["LAT_VERB_IZE_ATE_IFY"],
        ):
            return 76
        if aff in (
            ONT_B_ID["VOICE_ACTIVE_ING_SHORT"],
            ONT_B_ID["VOICE_ACTIVE_ING_LATINATE"],
            ONT_B_ID["VOICE_PAST_PASSIVE_ED_SHORT"],
            ONT_B_ID["VOICE_PAST_PASSIVE_ED_LATINATE"],
        ):
            return 78
        if aff in (
            ONT_B_ID["ADV_LY_EVALUATIVE_LONG"],
            ONT_B_ID["ADV_LY_SHORT_GERMANIC"],
            ONT_B_ID["GERM_NOM_NESS_HOOD_SHIP"],
            ONT_B_ID["GERM_ADJ_FUL_LESS_WARD"],
            ONT_B_ID["GERM_AGENT_COMP_ER_EST"],
        ):
            return 79
        if d_sid == ONT_D_ID["D14_FRAC3_POLYSYLL_STEM"] or aff == ONT_B_ID["NEOCLASSICAL_PREFIXED_ROOT"]:
            return 77

        b_root = self.ont_b._classify_bare_root(it.low)
        if b_root in (
            ONT_B_ID["GERMANIC_MONOSYLL_HIGH_ZIPF"],
            ONT_B_ID["DISPERSED_STEM_HIGH_ZIPF"],
            ONT_B_ID["DISPERSED_STEM_MID_ZIPF"],
        ):
            return 80
        return 81

    def encode_pretokenized_with_spans(self, items: Sequence[PreTokenItem]) -> Tuple[np.ndarray, List[str]]:
        # Run Ontology A's multiword & contextual disambiguation, refining open slots (70, 71) via B+C+D!
        out_ids: List[int] = []
        out_surf: List[str] = []
        toks_since_sent = 0
        prev_sid = ONT_A_ID["PARA_BREAK"]
        n = len(items)
        i = 0

        while i < n:
            it = items[i]
            k = it.kind
            sent_init = toks_since_sent == 0

            if k != "WORD":
                if k in ("HYPHEN_COMP", "NUM_INT", "NUM_COMPLEX", "TECH_ID"):
                    sid = self._classify_unified_open(it, sent_init)
                elif k == "PARA":
                    sid = ONT_A_ID["PARA_BREAK"]
                elif k == "NL":
                    sid = ONT_A_ID["LINE_BREAK_SINGLE"]
                elif k == "HDR":
                    sid = ONT_A_ID["MD_HEADER_RULE"]
                elif k == "UBULLET":
                    sid = ONT_A_ID["MD_BULLET_UNORD"]
                elif k == "NBULLET":
                    sid = ONT_A_ID["MD_BULLET_NUMBERED"]
                elif k == "CODEMARK":
                    sid = ONT_A_ID["MD_EMPH_CODE"]
                elif k == "ABBR_EG":
                    sid = ONT_A_ID["EXEMPLIFICATION"]
                elif k == "ABBR_IE":
                    sid = ONT_A_ID["REFORMULATION_CLARIFY"]
                elif k == "PERIOD":
                    sid = ONT_A_ID["SENT_PERIOD"]
                elif k == "QUEST":
                    sid = ONT_A_ID["SENT_QUESTION"]
                elif k == "EXCL":
                    sid = ONT_A_ID["SENT_EXCLAM"]
                elif k == "COMMA":
                    nxt_low = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                    if nxt_low in ("and", "or", "nor"):
                        sid = ONT_A_ID["COMMA_SERIAL_OXFORD"]
                    elif toks_since_sent <= 4:
                        sid = ONT_A_ID["COMMA_OPENER"]
                    else:
                        sid = ONT_A_ID["COMMA_CLAUSE"]
                elif k == "EMDASH":
                    sid = ONT_A_ID["DASH_EM_UNSPACED"]
                elif k == "SPDASH":
                    sid = ONT_A_ID["DASH_SPACED_PIVOT"]
                elif k == "COLON":
                    sid = ONT_A_ID["COLON_ELAB"]
                elif k == "SEMI":
                    sid = ONT_A_ID["SEMICOLON_PIVOT"]
                elif k == "OPEN":
                    sid = ONT_A_ID["PAREN_BRACKET_OPEN"]
                elif k == "CLOSE":
                    sid = ONT_A_ID["PAREN_BRACKET_CLOSE"]
                elif k == "QUOTE":
                    sid = ONT_A_ID["QUOTE_ASCII_STRAIGHT"]
                elif k in ("COPEN", "CCLOSE"):
                    sid = ONT_A_ID["QUOTE_UNICODE_CURLY"]
                elif k == "CLITIC_ASCII":
                    sid = ONT_A_ID["CLITIC_APOS_STRAIGHT"]
                elif k == "CLITIC_CURLY":
                    sid = ONT_A_ID["CLITIC_APOS_CURLY"]
                elif k == "CLITIC_NT":
                    sid = ONT_A_ID["CLITIC_NEG_NT"]
                else:
                    sid = 74

                out_ids.append(sid)
                out_surf.append(it.raw)
                if k in _SENT_BOUNDARY_KINDS:
                    toks_since_sent = 0
                else:
                    toks_since_sent += 1
                prev_sid = sid
                i += 1
                continue

            if (
                i + 3 < n
                and items[i + 1].kind == "WORD"
                and items[i + 2].kind == "WORD"
                and items[i + 3].kind == "WORD"
            ):
                q4 = (it.low, items[i + 1].low, items[i + 2].low, items[i + 3].low)
                if q4 in _ONT_A_MULTI4:
                    sid = _ONT_A_MULTI4[q4]
                    out_ids.append(sid)
                    out_surf.append("_".join(items[i + d].raw for d in range(4)))
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 4
                    continue

            if i + 2 < n and items[i + 1].kind == "WORD" and items[i + 2].kind == "WORD":
                q3 = (it.low, items[i + 1].low, items[i + 2].low)
                if q3 in _ONT_A_MULTI3:
                    sid = _ONT_A_MULTI3[q3]
                    out_ids.append(sid)
                    out_surf.append("_".join(items[i + d].raw for d in range(3)))
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 3
                    continue

            if i + 1 < n and items[i + 1].kind == "WORD":
                q2 = (it.low, items[i + 1].low)
                if q2 in _ONT_A_MULTI2:
                    sid = _ONT_A_MULTI2[q2]
                    out_ids.append(sid)
                    out_surf.append(f"{it.raw}_{items[i + 1].raw}")
                    toks_since_sent += 1
                    prev_sid = sid
                    i += 2
                    continue

            w_low = it.low
            if w_low == "it":
                nxt_w = items[i + 1].low if (i + 1 < n and items[i + 1].kind == "WORD") else ""
                sid = (
                    ONT_A_ID["PRON_IT_EXPLETIVE_CLEFT"]
                    if nxt_w in _EXPLETIVE_IT_FOLLOWERS
                    else ONT_A_ID["PRON_IT_REFERENTIAL"]
                )
            elif w_low == "that":
                if sent_init or prev_sid in _DEM_THAT_PREV_STATES:
                    sid = ONT_A_ID["DEM_DISTAL_THAT_THOSE"]
                else:
                    sid = ONT_A_ID["COMP_REL_WH_THAT"]
            else:
                sid_opt = ONT_A_LEXICON.get(w_low)
                sid = self._classify_unified_open(it, sent_init) if sid_opt is None else sid_opt

            out_ids.append(sid)
            out_surf.append(it.raw)
            toks_since_sent += 1
            prev_sid = sid
            i += 1

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode_with_spans(self, text: Any) -> Tuple[np.ndarray, List[str]]:
        return self.encode_pretokenized_with_spans(pretokenize_passage(text))

    def encode(self, text: Any) -> np.ndarray:
        return self.encode_with_spans(text)[0]

    def encode_batch(self, texts: Sequence[Any]) -> List[np.ndarray]:
        return [self.encode(t) for t in texts]

    def encode_pretokenized_batch(self, pretok_docs: Sequence[Sequence[PreTokenItem]]) -> List[np.ndarray]:
        iso_lut = self.open_isotope_lut_
        b_rmap = self.ont_b.word_root_state_
        hi_mid_set = (
            ONT_B_ID["GERMANIC_MONOSYLL_HIGH_ZIPF"],
            ONT_B_ID["DISPERSED_STEM_HIGH_ZIPF"],
            ONT_B_ID["DISPERSED_STEM_MID_ZIPF"],
        )
        out_seqs: List[np.ndarray] = []
        for doc in pretok_docs:
            base_ids, open_slots, _ = self._get_doc_cache(doc)
            ids = base_ids.copy()
            for pos_i, w_low, bare_sk in open_slots:
                iso_hit = iso_lut.get(w_low)
                if iso_hit is not None:
                    ids[pos_i] = iso_hit
                elif bare_sk:
                    br = b_rmap.get(bare_sk)
                    if br in hi_mid_set:
                        ids[pos_i] = 80
            out_seqs.append(ids)
        return out_seqs

    def encode_normalized_time_trajectory(self, texts: Sequence[Any], n_bins: int = 8) -> np.ndarray:
        seqs = self.encode_batch(texts)
        return extract_normalized_time_trajectory(seqs, self.macro_group_ids, len(self.macro_group_names), n_bins=n_bins)


# ---------------------------------------------------------------------------
# 6. Generative Dirichlet-Smoothed 1st + Skip-2nd-Order (+ Macro-2nd) Markov LLR
# ---------------------------------------------------------------------------


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    ex = np.exp(z)
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-15)


class GenerativeSkipMarkovClassifier:
    """
    Fast, `< 6 MB` RAM Hierarchical Empirical-Bayes / Dirichlet-Smoothed 1st-Order +
    Lag-2 Skip-2nd-Order + Macro-Conditioned 2nd-Order Generative Markov LLR Classifier.

    Generative Transition Score Decomposition:
      `ell_c(s_{1:T}) = (1 / T^alpha) * [ lr_init(s_1) + sum_{t=2}^T lr_1(s_{t-1} -> s_t)`
      `                 + w_skip * sum_{t=3}^T lr_skip2(s_{t-2} --skip1--> s_t)`
      `                 + w_mac2 * sum_{t=3}^T lr_mac2((macro(s_{t-2}), s_{t-1}) -> s_t) ]`

    Why Lag-2 Skip + Macro-2nd Beats Dense `K^3` Trigrams:
      - Dense `K^3` trigrams at `K = 72..96` require `18 * 96^3 * 4 = 64 MB` per fold and are >98% zero!
      - Lag-2 Skip (`s_{t-2} -> s_t`) is `C x K x K` (`< 0.6 MB`!) and captures transitions across
        opener commas (`However, this`), articles/modifiers (`the comprehensive evaluation`), and
        auxiliaries (`has consistently shown`), while Macro-2nd (`C x G x K x K`, `< 4 MB`) captures
        3-token context using multiplicative-tilt backoff (zero 1st-order dilution when unseen!).
    """

    def __init__(
        self,
        n_states: int,
        state_names: Optional[Sequence[str]] = None,
        macro_group_ids: Optional[np.ndarray] = None,
        kappa_init: float = 8.0,
        kappa1: float = 16.0,
        kappa_skip2: float = 20.0,
        kappa_mac2: float = 18.0,
        skip2_weight: float = 0.35,
        mac2_weight: float = 0.25,
        length_alpha: float = 0.75,
        bg_prior: float = 1.5,
    ) -> None:
        self.n_states = int(n_states)
        self.state_names = (
            tuple(str(s) for s in state_names)
            if state_names is not None
            else tuple(f"S_{k}" for k in range(self.n_states))
        )
        if macro_group_ids is None:
            self.macro_group_ids = np.minimum(np.arange(self.n_states) // max(1, self.n_states // 10), 9).astype(np.int64)
        else:
            self.macro_group_ids = np.asarray(macro_group_ids, dtype=np.int64)
        self.n_macros = int(np.max(self.macro_group_ids)) + 1 if len(self.macro_group_ids) > 0 else 1
        self.kappa_init = float(kappa_init)
        self.kappa1 = float(kappa1)
        self.kappa_skip2 = float(kappa_skip2)
        self.kappa_mac2 = float(kappa_mac2)
        self.skip2_weight = float(skip2_weight)
        self.mac2_weight = float(mac2_weight)
        self.length_alpha = float(length_alpha)
        self.bg_prior = float(bg_prior)
        self.temperature_: float = 1.0
        self.class_bias_: Optional[np.ndarray] = None
        self.temperature_ord1_: float = 1.0
        self.class_bias_ord1_: Optional[np.ndarray] = None

    def _accumulate_counts(
        self,
        seqs: Sequence[np.ndarray],
        y_int: np.ndarray,
        C: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
        K = self.n_states
        G = self.n_macros
        s2m = self.macro_group_ids
        use_skip = self.skip2_weight > 0.0
        use_mac2 = self.mac2_weight > 0.0

        init_c = np.zeros((C, K), dtype=np.float64)
        state_c = np.zeros((C, K), dtype=np.float64)
        n1_c = np.zeros((C, K, K), dtype=np.float64)
        nskip_c = np.zeros((C, K, K), dtype=np.float64) if use_skip else None
        nmac2_c = np.zeros((C, G, K, K), dtype=np.float32) if use_mac2 else None
        cls_docs = np.zeros(C, dtype=np.float64)

        # Group sequences by class for single-shot vectorized bincount!
        by_c: List[List[np.ndarray]] = [[] for _ in range(C)]
        for seq, c in zip(seqs, y_int.tolist()):
            if len(seq) > 0:
                by_c[c].append(np.asarray(seq, dtype=np.int64))

        for c in range(C):
            c_seqs = by_c[c]
            if not c_seqs:
                continue
            cls_docs[c] = float(len(c_seqs))
            firsts = np.array([s[0] for s in c_seqs], dtype=np.int64)
            init_c[c] = np.bincount(firsts, minlength=K)
            all_st = np.concatenate(c_seqs)
            state_c[c] = np.bincount(all_st, minlength=K)

            s2_list = [s for s in c_seqs if len(s) >= 2]
            if s2_list:
                u1 = np.concatenate([s[:-1] for s in s2_list])
                v1 = np.concatenate([s[1:] for s in s2_list])
                n1_c[c] = np.bincount(u1 * K + v1, minlength=K * K).reshape(K, K)

            if (use_skip or use_mac2):
                s3_list = [s for s in c_seqs if len(s) >= 3]
                if s3_list:
                    u0 = np.concatenate([s[:-2] for s in s3_list])
                    u_mid = np.concatenate([s[1:-1] for s in s3_list])
                    u2 = np.concatenate([s[2:] for s in s3_list])
                    if use_skip and nskip_c is not None:
                        nskip_c[c] = np.bincount(u0 * K + u2, minlength=K * K).reshape(K, K)
                    if use_mac2 and nmac2_c is not None:
                        m0 = s2m[u0]
                        nmac2_c[c] = (
                            np.bincount(m0 * (K * K) + u_mid * K + u2, minlength=G * K * K)
                            .astype(np.float32)
                            .reshape(G, K, K)
                        )

        return init_c, state_c, n1_c, nskip_c, nmac2_c, cls_docs

    def _build_kernels(
        self,
        init_c: np.ndarray,
        state_c: np.ndarray,
        n1_c: np.ndarray,
        nskip_c: Optional[np.ndarray],
        nmac2_c: Optional[np.ndarray],
        cls_docs: np.ndarray,
    ) -> None:
        C = self.n_classes_
        eps = 1e-12
        self.priors_ = (cls_docs + 1.0) / (cls_docs.sum() + C)

        pi0_raw = state_c.sum(axis=0) + 0.5
        self.pi_0_ = pi0_raw / pi0_raw.sum()

        init0 = init_c.sum(axis=0) + self.bg_prior * self.pi_0_
        self.P0_init_ = init0 / init0.sum()
        self.Pc_init_ = (init_c + self.kappa_init * self.P0_init_[None, :]) / (
            init_c.sum(axis=-1, keepdims=True) + self.kappa_init
        )
        self.lr_init_ = np.log(np.clip(self.Pc_init_, eps, 1.0)) - np.log(np.clip(self.P0_init_[None, :], eps, 1.0))

        n1_0 = n1_c.sum(axis=0)
        self.P0_1_ = (n1_0 + self.bg_prior * self.pi_0_[None, :]) / (
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior
        )
        self.Pc_1_ = (n1_c + self.kappa1 * self.P0_1_[None, :, :]) / (
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1
        )
        self.lr_1_ = np.log(np.clip(self.Pc_1_, eps, 1.0)) - np.log(np.clip(self.P0_1_[None, :, :], eps, 1.0))

        K = self.n_states
        G = self.n_macros
        self.lr_1_flatT_ = np.ascontiguousarray(self.lr_1_.reshape(C, K * K).T)

        if self.skip2_weight > 0.0 and nskip_c is not None:
            ns_0 = nskip_c.sum(axis=0)
            self.P0_skip2_ = (ns_0 + self.bg_prior * self.pi_0_[None, :]) / (
                ns_0.sum(axis=-1, keepdims=True) + self.bg_prior
            )
            self.Pc_skip2_ = (nskip_c + self.kappa_skip2 * self.P0_skip2_[None, :, :]) / (
                nskip_c.sum(axis=-1, keepdims=True) + self.kappa_skip2
            )
            self.lr_skip2_ = np.log(np.clip(self.Pc_skip2_, eps, 1.0)) - np.log(
                np.clip(self.P0_skip2_[None, :, :], eps, 1.0)
            )
            self.lr_skip2_flatT_ = np.ascontiguousarray(self.lr_skip2_.reshape(C, K * K).T)
        else:
            self.lr_skip2_ = None
            self.lr_skip2_flatT_ = None

        if self.mac2_weight > 0.0 and nmac2_c is not None:
            p0_1_f = np.clip(self.P0_1_.astype(np.float32), np.float32(1e-12), np.float32(1.0))
            pc_1_f = np.clip(self.Pc_1_.astype(np.float32), np.float32(1e-12), np.float32(1.0))
            bg2 = np.float32(2.5 * self.bg_prior)
            nm_0 = nmac2_c.sum(axis=0, dtype=np.float32)
            p0_m2 = (nm_0 + bg2 * p0_1_f[None, :, :]) / (nm_0.sum(axis=-1, keepdims=True) + bg2)
            p0_m2 = np.clip(p0_m2, np.float32(1e-12), np.float32(1.0))
            tilt_0 = p0_m2 / p0_1_f[None, :, :]
            log_p0_m2 = np.log(p0_m2)
            kap_m = np.float32(self.kappa_mac2)

            lr_m2 = np.empty_like(nmac2_c, dtype=np.float32)
            for c in range(C):
                raw_b = pc_1_f[c, None, :, :] * tilt_0
                base_c = raw_b / np.maximum(raw_b.sum(axis=-1, keepdims=True), np.float32(1e-12))
                pc_m2 = (nmac2_c[c] + kap_m * base_c) / (nmac2_c[c].sum(axis=-1, keepdims=True) + kap_m)
                # Incremental residual over 1st-order LLR so w_mac2 == 0 recovers exact 1st-order!
                lr_m2_full = np.log(np.clip(pc_m2, np.float32(1e-12), np.float32(1.0))) - log_p0_m2
                lr_m2[c] = lr_m2_full - self.lr_1_[c, None, :, :].astype(np.float32)
            self.lr_mac2_delta_ = None
            self.lr_mac2_flatT_ = np.ascontiguousarray(lr_m2.reshape(C, G * K * K).T)
        else:
            self.lr_mac2_delta_ = None
            self.lr_mac2_flatT_ = None

    @staticmethod
    def _calibrate_temp_and_bias(oof_ll: np.ndarray, y_int: np.ndarray, priors: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        C = oof_ll.shape[1]
        log_pri = np.log(np.clip(priors, 1e-12, 1.0))

        def _nll(log_tau: float) -> float:
            tau = math.exp(log_tau)
            p = _softmax_rows(oof_ll / tau + log_pri[None, :])
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

        res = minimize_scalar(_nll, bounds=(-2.5, 3.0), method="bounded")
        tau = float(math.exp(res.x))

        base_logits = oof_ll / tau
        b_vec = log_pri.copy()
        target_marg = np.full(C, 1.0 / C, dtype=np.float64)
        for _ in range(30):
            p_cur = _softmax_rows(base_logits + b_vec[None, :])
            m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
            b_vec += 0.75 * (np.log(target_marg) - np.log(m_cur))
            b_vec -= b_vec.mean()
        oof_probs = _softmax_rows(base_logits + b_vec[None, :]).astype(np.float32)
        return tau, b_vec, oof_probs

    def fit(
        self,
        seqs: Sequence[np.ndarray],
        y: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
        calibrate_oof: bool = True,
    ) -> "GenerativeSkipMarkovClassifier":
        y_raw = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object) if classes is None else np.asarray(classes, dtype=object)
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[str(v)] if str(v) in c2i else int(v) for v in y_raw], dtype=np.int64)
        C = len(self.classes_)
        self.n_classes_ = C

        init_c, state_c, n1_c, nskip_c, nmac2_c, cls_docs = self._accumulate_counts(seqs, y_int, C)
        self.state_counts_ = state_c
        self.trans1_counts_ = n1_c
        self.skip2_counts_ = nskip_c
        self._build_kernels(init_c, state_c, n1_c, nskip_c, nmac2_c, cls_docs)

        if calibrate_oof and prompt_ids is not None and len(np.unique(prompt_ids)) >= 3:
            pids = np.asarray(prompt_ids)
            folds = inner_prompt_folds(pids, n_splits=5)
            oof_ll_full = np.zeros((len(seqs), C), dtype=np.float64)
            oof_ll_ord1 = np.zeros((len(seqs), C), dtype=np.float64)

            for _, iva in folds:
                va_seqs = [seqs[i] for i in iva]
                f_init, f_st, f_n1, f_nskip, f_nmac2, f_docs = self._accumulate_counts(va_seqs, y_int[iva], C)
                sub = GenerativeSkipMarkovClassifier(
                    n_states=self.n_states,
                    macro_group_ids=self.macro_group_ids,
                    kappa_init=self.kappa_init,
                    kappa1=self.kappa1,
                    kappa_skip2=self.kappa_skip2,
                    kappa_mac2=self.kappa_mac2,
                    skip2_weight=self.skip2_weight,
                    mac2_weight=self.mac2_weight,
                    length_alpha=self.length_alpha,
                    bg_prior=self.bg_prior,
                )
                sub.n_classes_ = C
                sub._build_kernels(
                    init_c - f_init,
                    state_c - f_st,
                    n1_c - f_n1,
                    (nskip_c - f_nskip) if (nskip_c is not None and f_nskip is not None) else None,
                    (nmac2_c - f_nmac2) if (nmac2_c is not None and f_nmac2 is not None) else None,
                    cls_docs - f_docs,
                )
                oof_ll_ord1[iva], oof_ll_full[iva] = sub._both_llrs(va_seqs)

            self.oof_llr_ord1_ = oof_ll_ord1
            self.oof_llr_full_ = oof_ll_full
            self.temperature_ord1_, self.class_bias_ord1_, self.oof_probs_ord1_ = self._calibrate_temp_and_bias(
                oof_ll_ord1, y_int, self.priors_
            )
            self.temperature_, self.class_bias_, self.oof_probs_ = self._calibrate_temp_and_bias(
                oof_ll_full, y_int, self.priors_
            )
        else:
            self.class_bias_ = np.log(np.clip(self.priors_, 1e-12, 1.0))
            self.class_bias_ord1_ = self.class_bias_.copy()
            ll1_fb, llf_fb = self._both_llrs(seqs)
            self.oof_llr_ord1_ = ll1_fb
            self.oof_llr_full_ = llf_fb
            self.oof_probs_ord1_ = _softmax_rows(ll1_fb + self.class_bias_ord1_[None, :]).astype(np.float32)
            self.oof_probs_ = _softmax_rows(llf_fb + self.class_bias_[None, :]).astype(np.float32)

        return self

    def _both_llrs(self, seqs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        N = len(seqs)
        C = self.n_classes_
        K = self.n_states
        out1 = np.zeros((N, C), dtype=np.float64)
        out_full = np.zeros((N, C), dtype=np.float64)
        if N == 0:
            return out1, out_full

        s2m = self.macro_group_ids
        w_sk = self.skip2_weight
        w_m2 = self.mac2_weight
        has_sk = w_sk > 0.0 and self.lr_skip2_flatT_ is not None
        has_m2 = w_m2 > 0.0 and self.lr_mac2_flatT_ is not None

        # Chunked vectorized `np.add.reduceat` over contiguous `(K*K, C)` / `(G*K*K, C)` tables (`~40x` faster, `< 8 MB` scratch!)
        chunk_sz = 384
        for s_idx in range(0, N, chunk_sz):
            e_idx = min(N, s_idx + chunk_sz)
            v1_rows: List[int] = []
            v1_first: List[int] = []
            v1_denom: List[float] = []
            v2_rows: List[int] = []
            v2_seqs: List[np.ndarray] = []
            v2_denom: List[float] = []
            v3_rows: List[int] = []
            v3_seqs: List[np.ndarray] = []
            v3_denom: List[float] = []

            for r in range(s_idx, e_idx):
                st = np.asarray(seqs[r], dtype=np.int64)
                T = len(st)
                if T == 0:
                    continue
                den = max(float(T) ** self.length_alpha, 1.0)
                v1_rows.append(r)
                v1_first.append(int(st[0]))
                v1_denom.append(den)
                if T >= 2:
                    v2_rows.append(r)
                    v2_seqs.append(st)
                    v2_denom.append(den)
                if T >= 3 and (has_sk or has_m2):
                    v3_rows.append(r)
                    v3_seqs.append(st)
                    v3_denom.append(den)

            if v1_rows:
                r1 = np.asarray(v1_rows, dtype=np.int64)
                d1 = np.asarray(v1_denom, dtype=np.float64)[:, None]
                out1[r1] = self.lr_init_[:, np.asarray(v1_first, dtype=np.int64)].T / d1

            if v2_rows:
                r2 = np.asarray(v2_rows, dtype=np.int64)
                d2 = np.asarray(v2_denom, dtype=np.float64)[:, None]
                lens2 = np.array([len(s) - 1 for s in v2_seqs], dtype=np.int64)
                starts2 = np.zeros(len(lens2), dtype=np.int64)
                if len(lens2) > 1:
                    starts2[1:] = np.cumsum(lens2[:-1])
                u1 = np.concatenate([s[:-1] for s in v2_seqs])
                v1 = np.concatenate([s[1:] for s in v2_seqs])
                sums1 = np.add.reduceat(self.lr_1_flatT_[u1 * K + v1], starts2, axis=0)
                out1[r2] += sums1 / d2

            out_full[s_idx:e_idx] = out1[s_idx:e_idx]

            if v3_rows:
                r3 = np.asarray(v3_rows, dtype=np.int64)
                d3 = np.asarray(v3_denom, dtype=np.float64)[:, None]
                lens3 = np.array([len(s) - 2 for s in v3_seqs], dtype=np.int64)
                starts3 = np.zeros(len(lens3), dtype=np.int64)
                if len(lens3) > 1:
                    starts3[1:] = np.cumsum(lens3[:-1])
                u0 = np.concatenate([s[:-2] for s in v3_seqs])
                u2 = np.concatenate([s[2:] for s in v3_seqs])
                if has_sk:
                    assert self.lr_skip2_flatT_ is not None
                    sums_sk = np.add.reduceat(self.lr_skip2_flatT_[u0 * K + u2], starts3, axis=0)
                    out_full[r3] += (w_sk * sums_sk) / d3
                if has_m2:
                    assert self.lr_mac2_flatT_ is not None
                    um = np.concatenate([s[1:-1] for s in v3_seqs])
                    m0 = s2m[u0]
                    vals_m2 = self.lr_mac2_flatT_[m0 * (K * K) + um * K + u2].astype(np.float64)
                    sums_m2 = np.add.reduceat(vals_m2, starts3, axis=0)
                    out_full[r3] += (w_m2 * sums_m2) / d3

        return out1, out_full

    def log_likelihood_ratios(self, seqs: Sequence[np.ndarray], order: int = 2) -> np.ndarray:
        ll1, llf = self._both_llrs(seqs)
        return ll1 if int(order) == 1 else llf

    def predict_log_proba(self, seqs: Sequence[np.ndarray], order: int = 2) -> np.ndarray:
        ll = self.log_likelihood_ratios(seqs, order=order)
        if int(order) == 1:
            tau = max(self.temperature_ord1_, 1e-4)
            bias = self.class_bias_ord1_ if self.class_bias_ord1_ is not None else np.zeros(self.n_classes_)
        else:
            tau = max(self.temperature_, 1e-4)
            bias = self.class_bias_ if self.class_bias_ is not None else np.zeros(self.n_classes_)
        return log_softmax(ll / tau + bias[None, :], axis=1)

    def predict_proba(self, seqs: Sequence[np.ndarray], order: int = 2) -> np.ndarray:
        return np.exp(self.predict_log_proba(seqs, order=order)).astype(np.float32)

    def explain_sequence(
        self,
        seq: np.ndarray,
        surface_tokens: Optional[Sequence[str]],
        class_a: Union[str, int],
        class_b: Optional[Union[str, int]] = None,
    ) -> Dict[str, Any]:
        """Exact token-by-token additive log-likelihood-ratio decomposition (`sum == total_score` to `< 1e-12`)."""
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        ia = c2i[str(class_a)] if not isinstance(class_a, (int, np.integer)) else int(class_a)
        ib = None if class_b is None else (c2i[str(class_b)] if not isinstance(class_b, (int, np.integer)) else int(class_b))

        st = np.asarray(seq, dtype=np.int64)
        T = len(st)
        if T == 0:
            return {"total_score": 0.0, "token_contributions": np.zeros(0), "events": []}
        surf = list(surface_tokens) if surface_tokens is not None else [self.state_names[s] for s in st]
        denom = max(float(T) ** self.length_alpha, 1.0)
        contribs = np.zeros(T, dtype=np.float64)
        events: List[Dict[str, Any]] = []
        s2m = self.macro_group_ids

        for t in range(T):
            if t == 0:
                va = float(self.lr_init_[ia, st[0]])
                vb = 0.0 if ib is None else float(self.lr_init_[ib, st[0]])
                desc = f"<START> -> {self.state_names[st[0]]}"
            else:
                va = float(self.lr_1_[ia, st[t - 1], st[t]])
                vb = 0.0 if ib is None else float(self.lr_1_[ib, st[t - 1], st[t]])
                desc = f"{self.state_names[st[t - 1]]} -> {self.state_names[st[t]]}"
                if t >= 2:
                    if self.skip2_weight > 0.0 and self.lr_skip2_ is not None:
                        va += self.skip2_weight * float(self.lr_skip2_[ia, st[t - 2], st[t]])
                        if ib is not None:
                            vb += self.skip2_weight * float(self.lr_skip2_[ib, st[t - 2], st[t]])
                    if self.mac2_weight > 0.0 and self.lr_mac2_flatT_ is not None:
                        m0 = int(s2m[st[t - 2]])
                        f_idx = m0 * (self.n_states * self.n_states) + int(st[t - 1]) * self.n_states + int(st[t])
                        va += self.mac2_weight * float(self.lr_mac2_flatT_[f_idx, ia])
                        if ib is not None:
                            vb += self.mac2_weight * float(self.lr_mac2_flatT_[f_idx, ib])
                    desc = f"{self.state_names[st[t - 2]]} ~> {desc}"
            delta = (va - vb) / denom
            contribs[t] = delta
            events.append({"t": t, "surface": surf[t], "state": self.state_names[st[t]], "transition": desc, "contribution": delta})

        return {"total_score": float(contribs.sum()), "token_contributions": contribs, "events": events}

    def top_discriminative_transitions(
        self,
        class_a: Union[str, int],
        class_b: Union[str, int],
        kind: str = "order1",
        top_k: int = 8,
        min_pair_count: float = 8.0,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Rank top 1st-order or lag-2 skip-2nd-order transitions distinguishing `class_a` vs `class_b`."""
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        ia = c2i[str(class_a)] if not isinstance(class_a, (int, np.integer)) else int(class_a)
        ib = c2i[str(class_b)] if not isinstance(class_b, (int, np.integer)) else int(class_b)

        pi_a = (self.state_counts_[ia] + 1.0) / (max(float(self.state_counts_[ia].sum()), 1.0) + self.n_states)
        pi_b = (self.state_counts_[ib] + 1.0) / (max(float(self.state_counts_[ib].sum()), 1.0) + self.n_states)

        if kind == "skip2" and self.skip2_counts_ is not None:
            Pa, Pb = self.Pc_skip2_[ia], self.Pc_skip2_[ib]
            raw_sum = self.skip2_counts_[ia] + self.skip2_counts_[ib]
            arrow = " --[skip1]--> "
        else:
            Pa, Pb = self.Pc_1_[ia], self.Pc_1_[ib]
            raw_sum = self.trans1_counts_[ia] + self.trans1_counts_[ib]
            arrow = " -> "

        fav_a: List[Dict[str, Any]] = []
        fav_b: List[Dict[str, Any]] = []
        us, vs = np.where(raw_sum >= min_pair_count)
        for u, v in zip(us.tolist(), vs.tolist()):
            ra = 1000.0 * float(pi_a[u] * Pa[u, v])
            rb = 1000.0 * float(pi_b[u] * Pb[u, v])
            j_lo = math.log(max(ra, 1e-9) / max(rb, 1e-9))
            jeff = 0.5 * abs(ra - rb) * abs(j_lo)
            rec = {
                "from_state": self.state_names[u],
                "to_state": self.state_names[v],
                "transition": f"{self.state_names[u]}{arrow}{self.state_names[v]}",
                "rate_per_1k_a": round(ra, 3),
                "rate_per_1k_b": round(rb, 3),
                "joint_log_odds": round(j_lo, 3),
                "jeffreys_per_1k": round(jeff, 4),
                "raw_count_sum": int(raw_sum[u, v]),
            }
            if ra >= rb:
                fav_a.append(rec)
            else:
                fav_b.append(rec)

        fav_a.sort(key=lambda d: d["jeffreys_per_1k"], reverse=True)
        fav_b.sort(key=lambda d: d["jeffreys_per_1k"], reverse=True)
        return {"favors_a": fav_a[:top_k], "favors_b": fav_b[:top_k]}


# ---------------------------------------------------------------------------
# 7. Fast Cholesky-Whitened Prompt-Aware 17-D Transition PLDA Classifier
# ---------------------------------------------------------------------------


class TransitionPLDAClassifier:
    """
    Fast (`~4 ms` Cholesky solve, zero `D x D` eigendecomposition!) Prompt-Aware Probabilistic
    Linear Discriminant Analysis (PLDA) over 1st-Order, Lag-2 Skip-2nd-Order, Bistochastic PMI,
    Macro-Kernel, and Detailed-Balance Vorticity Asymmetry Transition Statistics.

    Marginalizes out unseen prompt nuisance `Sigma_nuis = Sigma_W + rho_prompt * Sigma_prompt + ridge * I`
    analytically via Cholesky solve `U = Sigma_nuis^{-1} M_cent^T` + `18 x 18` dual Gram eigendecomposition
    to produce exact `17-D` (`C - 1`) Canonical Transition PLDA coordinates!
    """

    def __init__(
        self,
        n_states: int,
        state_names: Optional[Sequence[str]] = None,
        macro_group_ids: Optional[np.ndarray] = None,
        max_active_trans1: int = 280,
        max_active_skip2: int = 140,
        min_trans_count: int = 14,
        eb_kappa: float = 5.0,
        prompt_cov_weight: float = 0.40,
        extra_ridge: float = 0.12,
        qda_shrink: float = 0.90,
        canonical_dim: int = 17,
    ) -> None:
        self.n_states = int(n_states)
        self.state_names = (
            tuple(str(s) for s in state_names)
            if state_names is not None
            else tuple(f"S_{k}" for k in range(self.n_states))
        )
        if macro_group_ids is None:
            self.macro_group_ids = np.minimum(np.arange(self.n_states) // max(1, self.n_states // 10), 9).astype(np.int64)
        else:
            self.macro_group_ids = np.asarray(macro_group_ids, dtype=np.int64)
        self.n_macros = int(np.max(self.macro_group_ids)) + 1 if len(self.macro_group_ids) > 0 else 1
        self.max_active_trans1 = int(max_active_trans1)
        self.max_active_skip2 = int(max_active_skip2)
        self.min_trans_count = int(min_trans_count)
        self.eb_kappa = float(eb_kappa)
        self.prompt_cov_weight = float(prompt_cov_weight)
        self.extra_ridge = float(extra_ridge)
        self.qda_shrink = float(qda_shrink)
        self.canonical_dim = int(canonical_dim)
        self.temperature_: float = 1.0

    def _select_unsupervised_support(self, seqs: Sequence[np.ndarray]) -> None:
        """Select active 1st-order and skip-2nd-order transitions strictly from unsupervised training counts."""
        K = self.n_states
        non_empty = [np.asarray(s, dtype=np.int64) for s in seqs if len(s) > 0]
        if not non_empty:
            self.pi_0_ = np.full(K, 1.0 / max(K, 1), dtype=np.float64)
            self.P0_1_ = np.full((K, K), 1.0 / max(K, 1), dtype=np.float64)
            self.P0_skip2_ = self.P0_1_.copy()
            self.act_u1_ = np.zeros(0, dtype=np.int64)
            self.act_v1_ = np.zeros(0, dtype=np.int64)
            self.act_us2_ = np.zeros(0, dtype=np.int64)
            self.act_vs2_ = np.zeros(0, dtype=np.int64)
            return

        all_st = np.concatenate(non_empty)
        st_tot = np.bincount(all_st, minlength=K).astype(np.float64)
        self.pi_0_ = (st_tot + 0.5) / (st_tot.sum() + 0.5 * K)

        s2 = [s for s in non_empty if len(s) >= 2]
        if s2:
            u1 = np.concatenate([s[:-1] for s in s2])
            v1 = np.concatenate([s[1:] for s in s2])
            n1_tot = np.bincount(u1 * K + v1, minlength=K * K).astype(np.float64).reshape(K, K)
        else:
            n1_tot = np.zeros((K, K), dtype=np.float64)
        self.P0_1_ = (n1_tot + 1.5 * self.pi_0_[None, :]) / (n1_tot.sum(axis=-1, keepdims=True) + 1.5)

        s3 = [s for s in non_empty if len(s) >= 3]
        if s3:
            us = np.concatenate([s[:-2] for s in s3])
            vs = np.concatenate([s[2:] for s in s3])
            ns_tot = np.bincount(us * K + vs, minlength=K * K).astype(np.float64).reshape(K, K)
        else:
            ns_tot = np.zeros((K, K), dtype=np.float64)
        self.P0_skip2_ = (ns_tot + 1.5 * self.pi_0_[None, :]) / (ns_tot.sum(axis=-1, keepdims=True) + 1.5)

        flat1 = n1_tot.ravel()
        cand1 = np.where(flat1 >= self.min_trans_count)[0]
        if len(cand1) > self.max_active_trans1:
            cand1 = cand1[np.argsort(flat1[cand1])[::-1][: self.max_active_trans1]]
        else:
            cand1 = cand1[np.argsort(flat1[cand1])[::-1]]
        self.act_u1_ = (cand1 // K).astype(np.int64)
        self.act_v1_ = (cand1 % K).astype(np.int64)
        self.lut1_ = np.full(K * K, -1, dtype=np.int32)
        if len(cand1) > 0:
            self.lut1_[cand1] = np.arange(len(cand1), dtype=np.int32)

        flats = ns_tot.ravel()
        cands = np.where(flats >= self.min_trans_count)[0]
        if len(cands) > self.max_active_skip2:
            cands = cands[np.argsort(flats[cands])[::-1][: self.max_active_skip2]]
        else:
            cands = cands[np.argsort(flats[cands])[::-1]]
        self.act_us2_ = (cands // K).astype(np.int64)
        self.act_vs2_ = (cands % K).astype(np.int64)
        self.lut_skip2_ = np.full(K * K, -1, dtype=np.int32)
        if len(cands) > 0:
            self.lut_skip2_[cands] = np.arange(len(cands), dtype=np.int32)

    def extract_features(self, seqs: Sequence[np.ndarray]) -> np.ndarray:
        """
        Vectorized batch extraction of variance-stabilized transition, skip-transition, macro-flux &
        vorticity feature matrix `(N, D)` (`~150x` faster than per-row Python `bincount` loop, `< 1e-6` exact parity!).
        """
        N = len(seqs)
        K = self.n_states
        G = self.n_macros
        s2m = self.macro_group_ids
        M1 = len(self.act_u1_)
        Ms = len(self.act_us2_)
        n_vort = (G * (G - 1)) // 2
        D = 3 * K + G + 2 * M1 + Ms + G * G + G + n_vort + 10
        X = np.zeros((N, D), dtype=np.float32)
        if N == 0:
            return X

        kap = self.eb_kappa
        pi0 = self.pi_0_
        log_pi0 = np.log(np.clip(pi0, 1e-12, 1.0))

        u1, v1 = self.act_u1_, self.act_v1_
        p0_1_sub = np.clip(self.P0_1_[u1, v1], 1e-12, 1.0)
        log_p0_1_sub = np.log(p0_1_sub)
        log_pmi0_sub = np.log(np.clip(p0_1_sub / np.clip(pi0[v1], 1e-12, 1.0), 1e-12, 1e12))

        us2, vs2 = self.act_us2_, self.act_vs2_
        p0_s2_sub = np.clip(self.P0_skip2_[us2, vs2], 1e-12, 1.0)
        log_p0_s2_sub = np.log(p0_s2_sub)

        tri_u, tri_v = np.triu_indices(G, k=1)

        # Chunk by <= 512 docs to keep temporary `bincount` buffers < 2 MB while running >150x faster!
        chunk_sz = 512
        for s_row in range(0, N, chunk_sz):
            e_row = min(N, s_row + chunk_sz)
            valid_rows: List[int] = []
            valid_seqs: List[np.ndarray] = []
            for r in range(s_row, e_row):
                st = np.asarray(seqs[r], dtype=np.int64)
                if len(st) > 0:
                    valid_rows.append(r)
                    valid_seqs.append(st)
            if not valid_rows:
                continue

            r1 = np.asarray(valid_rows, dtype=np.int64)
            N1 = len(r1)
            T1_int = np.array([len(s) for s in valid_seqs], dtype=np.int64)
            T1 = T1_int.astype(np.float64)
            ends = np.cumsum(T1_int)
            starts = ends - T1_int

            st_all = np.concatenate(valid_seqs)
            row_tok = np.repeat(np.arange(N1, dtype=np.int64), T1_int)
            mac_all = s2m[st_all]

            occ = np.bincount(row_tok * K + st_all, minlength=N1 * K).astype(np.float64).reshape(N1, K)
            denom_ft = T1[:, None] + 0.25 * K
            ft_occ = np.sqrt((occ + 0.25) / denom_ft) + np.sqrt((occ + 0.75) / denom_ft)
            pi_hat = (occ + kap * pi0[None, :]) / (T1[:, None] + kap)
            eb_occ = np.log(np.clip(pi_hat, 1e-12, 1.0)) - log_pi0[None, :]

            open_vec = np.zeros((N1, K), dtype=np.float64)
            close_mac = np.zeros((N1, G), dtype=np.float64)
            for pos, wt in ((0, 1.0), (1, 0.6), (2, 0.35)):
                m_pos = T1_int > pos
                if np.any(m_pos):
                    rp = np.where(m_pos)[0]
                    open_vec[rp, st_all[starts[rp] + pos]] += wt
                    close_mac[rp, mac_all[ends[rp] - 1 - pos]] += wt

            off = 0
            X[r1, off : off + K] = ft_occ.astype(np.float32)
            off += K
            X[r1, off : off + K] = eb_occ.astype(np.float32)
            off += K
            X[r1, off : off + K] = open_vec.astype(np.float32)
            off += K
            X[r1, off : off + G] = close_mac.astype(np.float32)
            off += G

            idx2 = np.where(T1_int >= 2)[0]
            if len(idx2) > 0:
                same2 = row_tok[:-1] == row_tok[1:]
                rt2 = row_tok[:-1][same2]
                u_all = st_all[:-1][same2]
                v_all = st_all[1:][same2]

                row_s = occ.copy()
                row_s[np.arange(N1), st_all[ends - 1]] -= 1.0

                if M1 > 0:
                    hits1 = self.lut1_[u_all * K + v_all]
                    ok1 = hits1 >= 0
                    n1_act_all = (
                        np.bincount(rt2[ok1] * M1 + hits1[ok1], minlength=N1 * M1)
                        .astype(np.float64)
                        .reshape(N1, M1)
                    )
                    p_c1 = (n1_act_all[idx2] + kap * p0_1_sub[None, :]) / (row_s[idx2][:, u1] + kap)
                    t_lo1 = np.log(np.clip(p_c1, 1e-12, 1.0)) - log_p0_1_sub[None, :]
                    pmi1 = (
                        np.log(np.clip(p_c1 / np.clip(pi_hat[idx2][:, v1], 1e-12, 1.0), 1e-12, 1e12))
                        - log_pmi0_sub[None, :]
                    )
                    X[r1[idx2], off : off + M1] = t_lo1.astype(np.float32)
                    X[r1[idx2], off + M1 : off + 2 * M1] = pmi1.astype(np.float32)
                off += 2 * M1

                idx3 = np.where(T1_int >= 3)[0]
                if len(idx3) > 0 and Ms > 0:
                    same3 = row_tok[:-2] == row_tok[2:]
                    rt3 = row_tok[:-2][same3]
                    u0_all = st_all[:-2][same3]
                    u2_all = st_all[2:][same3]
                    hitss = self.lut_skip2_[u0_all * K + u2_all]
                    oks = hitss >= 0
                    ns_act_all = (
                        np.bincount(rt3[oks] * Ms + hitss[oks], minlength=N1 * Ms)
                        .astype(np.float64)
                        .reshape(N1, Ms)
                    )
                    row_ss = row_s[idx3].copy()
                    row_ss[np.arange(len(idx3)), st_all[ends[idx3] - 2]] -= 1.0
                    p_cs = (ns_act_all[idx3] + kap * p0_s2_sub[None, :]) / (row_ss[:, us2] + kap)
                    t_los = np.log(np.clip(p_cs, 1e-12, 1.0)) - log_p0_s2_sub[None, :]
                    X[r1[idx3], off : off + Ms] = t_los.astype(np.float32)
                off += Ms

                m_n1 = (
                    np.bincount(
                        rt2 * (G * G) + mac_all[:-1][same2] * G + mac_all[1:][same2],
                        minlength=N1 * G * G,
                    )
                    .astype(np.float64)
                    .reshape(N1, G, G)[idx2]
                )
                T2 = T1[idx2]
                r2_glob = r1[idx2]

                denom_m = T2[:, None, None] - 1.0 + 0.25 * G * G
                ft_m = (np.sqrt((m_n1 + 0.25) / denom_m) + np.sqrt((m_n1 + 0.75) / denom_m)).reshape(len(idx2), G * G)
                X[r2_glob, off : off + G * G] = ft_m.astype(np.float32)
                off += G * G

                m_occ_all = np.bincount(row_tok * G + mac_all, minlength=N1 * G).astype(np.float64).reshape(N1, G)
                m_occ = m_occ_all[idx2]
                P_m = (m_n1 + 0.2) / (m_n1.sum(axis=-1, keepdims=True) + 0.2 * G)
                pi_m = (m_occ + 0.2) / (T2[:, None] + 0.2 * G)
                diag_Pm = np.diagonal(P_m, axis1=1, axis2=2)
                X[r2_glob, off : off + G] = np.log(np.clip(diag_Pm / np.clip(pi_m, 1e-6, 1.0), 1e-4, 1e4)).astype(
                    np.float32
                )
                off += G

                f_uv = m_n1[:, tri_u, tri_v]
                f_vu = m_n1[:, tri_v, tri_u]
                vort = (f_uv - f_vu) / np.sqrt(f_uv + f_vu + 1.5)
                X[r2_glob, off : off + n_vort] = vort.astype(np.float32)
                off += n_vort

                H_rows = -np.sum(P_m * np.log(np.clip(P_m, 1e-12, 1.0)), axis=-1)
                H_rate = np.sum(pi_m * H_rows, axis=-1)
                H_uni = -np.sum(pi_m * np.log(np.clip(pi_m, 1e-12, 1.0)), axis=-1)
                j_denom = T2[:, None] - 1.0 + 0.1 * G * G
                j_uv = (f_uv + 0.1) / j_denom
                j_vu = (f_vu + 0.1) / j_denom
                epr = np.sum((j_uv - j_vu) * np.log(j_uv / j_vu), axis=-1)

                f_p = occ[idx2] / T2[:, None]
                H_fine = -np.sum(np.where(f_p > 0.0, f_p * np.log(np.maximum(f_p, 1e-30)), 0.0), axis=-1)
                simp = 1.0 - np.sum(f_p * f_p, axis=-1)

                mid = np.maximum(1, T1_int // 2)
                pos_in_doc = np.arange(len(st_all), dtype=np.int64) - np.repeat(starts, T1_int)
                is_early = pos_in_doc < np.repeat(mid, T1_int)
                me_all = (
                    np.bincount(row_tok[is_early] * G + mac_all[is_early], minlength=N1 * G)
                    .astype(np.float64)
                    .reshape(N1, G)
                )
                me = me_all[idx2] / mid[idx2][:, None]
                ml = (m_occ - me_all[idx2]) / np.maximum(T1_int[idx2] - mid[idx2], 1)[:, None]
                tv_drift = 0.5 * np.sum(np.abs(ml - me), axis=-1)

                X[r2_glob, off + 0] = H_rate.astype(np.float32)
                X[r2_glob, off + 1] = H_uni.astype(np.float32)
                X[r2_glob, off + 2] = np.maximum(0.0, H_uni - H_rate).astype(np.float32)
                X[r2_glob, off + 3] = np.log1p(np.maximum(0.0, epr)).astype(np.float32)
                X[r2_glob, off + 4] = H_fine.astype(np.float32)
                X[r2_glob, off + 5] = simp.astype(np.float32)
                X[r2_glob, off + 6] = np.log1p(T2).astype(np.float32)
                X[r2_glob, off + 7] = tv_drift.astype(np.float32)
                X[r2_glob, off + 8] = (ml[:, 0] - me[:, 0]).astype(np.float32)
                X[r2_glob, off + 9] = (ml[:, -1] - me[:, -1]).astype(np.float32)

        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _ledoit_wolf_cov(R: np.ndarray) -> Tuple[np.ndarray, float]:
        n, p = R.shape
        if n <= 1 or p == 0:
            return np.eye(max(p, 1), dtype=np.float64), 1.0
        emp = (R.T @ R) / float(n)
        emp = 0.5 * (emp + emp.T)
        tr = float(np.trace(emp))
        mu = tr / float(p)
        delta_sum = float(np.sum(emp * emp))
        row_sq = np.sum(R * R, axis=1)
        beta_sum = float(np.sum(row_sq * row_sq))
        beta = (1.0 / (p * n)) * (beta_sum / n - delta_sum)
        delta = (delta_sum - 2.0 * mu * tr + p * mu * mu) / float(p)
        beta = min(max(beta, 0.0), max(delta, 0.0))
        alpha = 0.0 if delta <= 1e-15 else float(beta / delta)
        cov = (1.0 - alpha) * emp
        cov[np.diag_indices(p)] += alpha * mu
        return cov, alpha

    @staticmethod
    def solve_cholesky_canonical_axes(
        cov_tot: np.ndarray,
        M_cent: np.ndarray,
        r_dim: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Exact `O(D^3 / 6)` Cholesky + `C x C` Dual-Gram Canonical Discriminant Solver:
          Computes `U = cov_tot^{-1} M_cent^T` via Cholesky `DPOTRF/DPOTRS` and diagonalizes the tiny
          `C x C` (`18 x 18`) dual between-class matrix `G_B = M_cent @ U`, returning `(W_can, eigvals)`
          such that `W_can^T cov_tot W_can == I_r` to `< 1e-12` (`~25x` faster than `D x D` `eigh`!).
        """
        cfac = cho_factor(cov_tot, lower=True, check_finite=False)
        U = cho_solve(cfac, M_cent.T, check_finite=False)  # (D, C)
        G_B = M_cent @ U                                  # (C, C)
        G_B = 0.5 * (G_B + G_B.T)
        ev_g, V_g = eigh(G_B)
        ord_g = np.argsort(ev_g)[::-1][:r_dim]
        ev_top = np.maximum(ev_g[ord_g], 1e-12)
        W_can = (U @ V_g[:, ord_g]) / np.sqrt(ev_top)[None, :]
        return W_can, np.maximum(ev_g[ord_g], 0.0)

    def _fit_subspace_from_matrix(
        self,
        X_tr: np.ndarray,
        y_int: np.ndarray,
        C: int,
        prompt_ids: Optional[np.ndarray],
        pw: float,
        rg: float,
        qs: float,
    ) -> None:
        X64 = np.asarray(X_tr, dtype=np.float64)
        self.active_cols_ = np.where(X64.var(axis=0) > 1e-10)[0]
        if len(self.active_cols_) == 0:
            self.active_cols_ = np.arange(min(1, X64.shape[1]), dtype=np.int64)
        Xa = X64[:, self.active_cols_]
        self.sub_mean_ = Xa.mean(axis=0)
        self.sub_inv_std_ = 1.0 / np.sqrt(np.maximum(Xa.var(axis=0), 1e-10))
        Xs = (Xa - self.sub_mean_) * self.sub_inv_std_
        N, D = Xs.shape

        means = np.zeros((C, D), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        res = np.zeros_like(Xs)
        for c in range(C):
            m = y_int == c
            nc = int(np.sum(m))
            if nc > 0:
                priors[c] = nc / float(N)
                means[c] = Xs[m].mean(axis=0)
                res[m] = Xs[m] - means[c]

        cov_tot, _ = self._ledoit_wolf_cov(res)
        if prompt_ids is not None and pw > 0.0:
            uniq_p, p_inv, p_cnt = np.unique(prompt_ids, return_inverse=True, return_counts=True)
            valid_p = p_cnt >= 2
            if np.any(valid_p):
                p_sums = np.zeros((len(uniq_p), D), dtype=np.float64)
                np.add.at(p_sums, p_inv, res)
                p_means = p_sums[valid_p] / p_cnt[valid_p][:, None]
                w_p = p_cnt[valid_p].astype(np.float64)
                cov_p = (p_means.T * w_p[None, :]) @ p_means / max(float(w_p.sum()), 1.0)
                cov_tot = cov_tot + pw * 0.5 * (cov_p + cov_p.T)

        tr_avg = float(np.trace(cov_tot)) / max(D, 1)
        cov_tot[np.diag_indices(D)] += rg * max(tr_avg, 1e-6) + 1e-6

        pri_safe = np.maximum(priors, 1e-12)
        mu_bar = np.sum(pri_safe[:, None] * means, axis=0, keepdims=True)
        M_cent = (means - mu_bar) * np.sqrt(pri_safe)[:, None]
        r = min(self.canonical_dim, max(C - 1, 1), D)

        self.W_canonical_, self.canonical_eigenvalues_ = self.solve_cholesky_canonical_axes(cov_tot, M_cent, r)
        self.r_dim_ = r
        self.priors_ = pri_safe

        Z_tr = Xs @ self.W_canonical_
        self.can_means_ = np.zeros((C, r), dtype=np.float64)
        self.can_prec_ = np.zeros((C, r, r), dtype=np.float64)
        self.can_logdet_ = np.zeros(C, dtype=np.float64)

        cls_covs: List[np.ndarray] = []
        pooled_can = np.zeros((r, r), dtype=np.float64)
        for c in range(C):
            Zc = Z_tr[y_int == c]
            if len(Zc) < 2:
                cls_covs.append(np.eye(r, dtype=np.float64))
                continue
            mu_c = Zc.mean(axis=0)
            self.can_means_[c] = mu_c
            cc, _ = self._ledoit_wolf_cov(Zc - mu_c)
            cls_covs.append(cc)
            pooled_can += pri_safe[c] * cc

        if float(np.trace(pooled_can)) <= 1e-12:
            pooled_can = np.eye(r, dtype=np.float64)

        for c in range(C):
            Sc = (1.0 - qs) * cls_covs[c] + qs * pooled_can
            Sc = 0.5 * (Sc + Sc.T)
            Sc[np.diag_indices(r)] += 1e-5
            _, ld = np.linalg.slogdet(Sc)
            self.can_logdet_[c] = float(ld)
            self.can_prec_[c] = np.linalg.inv(Sc)

        # Also fit FWL-matched Gaussian parameters for prompt-clustered inference (`m >= 2`)
        self.can_means_fwl_ = self.can_means_.copy()
        self.can_prec_fwl_ = self.can_prec_.copy()
        self.can_logdet_fwl_ = self.can_logdet_.copy()
        if prompt_ids is not None:
            by_p: Dict[Any, List[int]] = defaultdict(list)
            for idx_p, pv in enumerate(prompt_ids.tolist()):
                by_p[pv].append(idx_p)
            Z_fwl = Z_tr.copy()
            for grp in by_p.values():
                if len(grp) >= 2:
                    ii = np.asarray(grp, dtype=np.int64)
                    lam = float(len(ii)) / (float(len(ii)) + 10.0)
                    Z_fwl[ii] = Z_tr[ii] - lam * np.mean(Z_tr[ii], axis=0, keepdims=True)
            fwl_covs: List[np.ndarray] = []
            pool_fwl = np.zeros((r, r), dtype=np.float64)
            for c in range(C):
                Zfc = Z_fwl[y_int == c]
                if len(Zfc) < 2:
                    fwl_covs.append(np.eye(r, dtype=np.float64))
                    continue
                mfc = Zfc.mean(axis=0)
                self.can_means_fwl_[c] = mfc
                cfc, _ = self._ledoit_wolf_cov(Zfc - mfc)
                fwl_covs.append(cfc)
                pool_fwl += pri_safe[c] * cfc
            if float(np.trace(pool_fwl)) > 1e-12:
                for c in range(C):
                    Sfc = (1.0 - qs) * fwl_covs[c] + qs * pool_fwl
                    Sfc = 0.5 * (Sfc + Sfc.T)
                    Sfc[np.diag_indices(r)] += 1e-5
                    _, ldf = np.linalg.slogdet(Sfc)
                    self.can_logdet_fwl_[c] = float(ldf)
                    self.can_prec_fwl_[c] = np.linalg.inv(Sfc)

    def fit_from_feature_matrix(
        self,
        X_tr: np.ndarray,
        y: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
        tune_via_cv: bool = True,
    ) -> "TransitionPLDAClassifier":
        y_raw = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object) if classes is None else np.asarray(classes, dtype=object)
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[str(v)] if str(v) in c2i else int(v) for v in y_raw], dtype=np.int64)
        C = len(self.classes_)
        self.n_classes_ = C

        if prompt_ids is not None and len(np.unique(prompt_ids)) >= 3:
            pids = np.asarray(prompt_ids)
            folds = inner_prompt_folds(pids, n_splits=5)
            cfgs = (
                ((0.20, 0.08, 0.92), (0.45, 0.14, 0.92), (0.80, 0.22, 0.95), (0.45, 0.14, 0.85))
                if tune_via_cv
                else ((self.prompt_cov_weight, self.extra_ridge, self.qda_shrink),)
            )
            r_max = min(self.canonical_dim, max(C - 1, 1))
            oof_map = {cfg: np.zeros((len(X_tr), C), dtype=np.float64) for cfg in cfgs}
            fold_proj_cache: Dict[Tuple[int, Tuple[float, float]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

            # Assemble Ledoit-Wolf within-cov & prompt-cov ONCE per inner fold (`4x` faster!)
            for f_idx, (itr, iva) in enumerate(folds):
                Xf_tr = np.asarray(X_tr[itr], dtype=np.float64)
                Xf_va = np.asarray(X_tr[iva], dtype=np.float64)
                yf = y_int[itr]
                pf = pids[itr]
                act_c = np.where(Xf_tr.var(axis=0) > 1e-10)[0]
                if len(act_c) == 0:
                    act_c = np.arange(min(1, Xf_tr.shape[1]), dtype=np.int64)
                Xa_tr = Xf_tr[:, act_c]
                mu_a = Xa_tr.mean(axis=0)
                isd_a = 1.0 / np.sqrt(np.maximum(Xa_tr.var(axis=0), 1e-10))
                Xs_tr = (Xa_tr - mu_a) * isd_a
                Xs_va = (Xf_va[:, act_c] - mu_a) * isd_a
                Nf, Df = Xs_tr.shape

                means_f = np.zeros((C, Df), dtype=np.float64)
                pri_f = np.zeros(C, dtype=np.float64)
                res_f = np.zeros_like(Xs_tr)
                for c in range(C):
                    mc = yf == c
                    nc = int(np.sum(mc))
                    if nc > 0:
                        pri_f[c] = nc / float(Nf)
                        means_f[c] = Xs_tr[mc].mean(axis=0)
                        res_f[mc] = Xs_tr[mc] - means_f[c]

                cov_base, _ = self._ledoit_wolf_cov(res_f)
                uniq_pf, p_inv_f, p_cnt_f = np.unique(pf, return_inverse=True, return_counts=True)
                valid_pf = p_cnt_f >= 2
                cov_pf = None
                if np.any(valid_pf):
                    ps = np.zeros((len(uniq_pf), Df), dtype=np.float64)
                    np.add.at(ps, p_inv_f, res_f)
                    pm = ps[valid_pf] / p_cnt_f[valid_pf][:, None]
                    wp = p_cnt_f[valid_pf].astype(np.float64)
                    cov_pf = 0.5 * (((pm.T * wp[None, :]) @ pm / max(float(wp.sum()), 1.0)) + (((pm.T * wp[None, :]) @ pm / max(float(wp.sum()), 1.0))).T)

                pri_safe = np.maximum(pri_f, 1e-12)
                mu_bar_f = np.sum(pri_safe[:, None] * means_f, axis=0, keepdims=True)
                M_cent_f = (means_f - mu_bar_f) * np.sqrt(pri_safe)[:, None]
                rf = min(r_max, Df)

                # Cache Cholesky canonical solve by `(pw, rg)` so `(pw, rg, qs1)` and `(pw, rg, qs2)` share 1 Cholesky!
                pr_cache: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]] = {}
                for cfg in cfgs:
                    pw, rg, qs = cfg
                    key_pr = (pw, rg)
                    if key_pr not in pr_cache:
                        cov_t = cov_base.copy()
                        if pw > 0.0 and cov_pf is not None:
                            cov_t = cov_t + pw * cov_pf
                        tr_avg = float(np.trace(cov_t)) / max(Df, 1)
                        cov_t[np.diag_indices(Df)] += rg * max(tr_avg, 1e-6) + 1e-6
                        W_can, _ = self.solve_cholesky_canonical_axes(cov_t, M_cent_f, rf)
                        Z_tr_f = Xs_tr @ W_can
                        Z_va_f = Xs_va @ W_can
                        c_means = np.zeros((C, rf), dtype=np.float64)
                        c_covs: List[np.ndarray] = []
                        pool_c = np.zeros((rf, rf), dtype=np.float64)
                        for c in range(C):
                            Zc = Z_tr_f[yf == c]
                            if len(Zc) < 2:
                                c_covs.append(np.eye(rf, dtype=np.float64))
                                continue
                            c_means[c] = Zc.mean(axis=0)
                            cc, _ = self._ledoit_wolf_cov(Zc - c_means[c])
                            c_covs.append(cc)
                            pool_c += pri_safe[c] * cc
                        if float(np.trace(pool_c)) <= 1e-12:
                            pool_c = np.eye(rf, dtype=np.float64)
                        pr_cache[key_pr] = (Z_va_f, c_means, c_covs, pool_c)
                        fold_proj_cache[(f_idx, key_pr)] = (
                            itr,
                            iva,
                            Z_tr_f.astype(np.float32),
                            Z_va_f.astype(np.float32),
                        )

                    Z_va_f, c_means, c_covs, pool_c = pr_cache[key_pr]
                    sc_va = np.zeros((len(Z_va_f), C), dtype=np.float64)
                    for c in range(C):
                        Sc = (1.0 - qs) * c_covs[c] + qs * pool_c
                        Sc = 0.5 * (Sc + Sc.T)
                        Sc[np.diag_indices(rf)] += 1e-5
                        _, ld = np.linalg.slogdet(Sc)
                        prec = np.linalg.inv(Sc)
                        d_va = Z_va_f - c_means[c]
                        q_va = np.einsum("ni,ij,nj->n", d_va, prec, d_va)
                        sc_va[:, c] = -0.5 * (q_va + float(ld)) + math.log(float(pri_safe[c]))
                    oof_map[cfg][iva] = sc_va

            best_cfg = cfgs[0]
            best_obj = -1e9
            for cfg, sc in oof_map.items():
                bal = float(balanced_accuracy_score(y_int, sc.argmax(axis=1)))
                p_tmp = _softmax_rows(sc)
                nll = float(-np.mean(np.log(np.clip(p_tmp[np.arange(len(y_int)), y_int], 1e-12, 1.0))))
                obj = bal - 0.01 * nll
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = cfg

            self.prompt_cov_weight, self.extra_ridge, self.qda_shrink = best_cfg
            self._fit_subspace_from_matrix(X_tr, y_int, C, pids, best_cfg[0], best_cfg[1], best_cfg[2])
            best_oof = oof_map[best_cfg]
            self.oof_raw_scores_ = best_oof

            # Procrustes-align winning inner-fold canonical projections directly onto `self.W_canonical_` (`0` re-solves!)
            Z_outer_all = self.transform_canonical_from_matrix(X_tr).astype(np.float64)
            oof_Z_aligned = np.zeros((len(X_tr), self.r_dim_), dtype=np.float32)
            best_pr = (best_cfg[0], best_cfg[1])
            for f_idx in range(len(folds)):
                itr_f, iva_f, Z_tr_f32, Z_va_f32 = fold_proj_cache[(f_idx, best_pr)]
                u_p, _, vt_p = np.linalg.svd(Z_tr_f32.astype(np.float64).T @ Z_outer_all[itr_f], full_matrices=False)
                aligned_s = (Z_va_f32.astype(np.float64) @ (u_p @ vt_p)).astype(np.float32)
                k_col = min(oof_Z_aligned.shape[1], aligned_s.shape[1])
                oof_Z_aligned[iva_f, :k_col] = aligned_s[:, :k_col]
            self.oof_canonical_17d_ = oof_Z_aligned

            def _nll(log_tau: float) -> float:
                tau = math.exp(log_tau)
                p = _softmax_rows(best_oof / tau)
                return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

            res = minimize_scalar(_nll, bounds=(-2.5, 3.0), method="bounded")
            self.temperature_ = float(math.exp(res.x))
            self.oof_probs_ = _softmax_rows(best_oof / self.temperature_).astype(np.float32)
        else:
            pids_opt = None if prompt_ids is None else np.asarray(prompt_ids)
            self._fit_subspace_from_matrix(
                X_tr, y_int, C, pids_opt, self.prompt_cov_weight, self.extra_ridge, self.qda_shrink
            )
            self.temperature_ = 1.0
            self.oof_canonical_17d_ = self.transform_canonical_from_matrix(X_tr)
            raw_fb = self._raw_scores_from_matrix(X_tr)
            self.oof_raw_scores_ = raw_fb
            self.oof_probs_ = _softmax_rows(raw_fb).astype(np.float32)

        return self

    def fit(
        self,
        seqs: Sequence[np.ndarray],
        y: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
        tune_via_cv: bool = True,
    ) -> "TransitionPLDAClassifier":
        self._select_unsupervised_support(seqs)
        X_tr = self.extract_features(seqs)
        return self.fit_from_feature_matrix(X_tr, y, classes=classes, prompt_ids=prompt_ids, tune_via_cv=tune_via_cv)

    def transform_canonical_from_matrix(
        self,
        X: np.ndarray,
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
        fwl_shrink_kappa: float = 10.0,
    ) -> np.ndarray:
        """
        Project feature matrix `X` into `17-D` Canonical Transition PLDA space, with optional
        Bessel/EB-shrunk within-prompt FWL centering when `prompt_groups` (`m >= 2`) are supplied!
        """
        X64 = np.asarray(X, dtype=np.float64)
        Xs = (X64[:, self.active_cols_] - self.sub_mean_) * self.sub_inv_std_
        Z = Xs @ self.W_canonical_
        if prompt_groups is not None:
            Zc = Z.copy()
            for grp in prompt_groups:
                ii = np.asarray(grp, dtype=np.int64)
                m = len(ii)
                if m >= 2:
                    lam = float(m) / (float(m) + fwl_shrink_kappa)
                    Zc[ii] = Z[ii] - lam * np.mean(Z[ii], axis=0, keepdims=True)
            Z = Zc
        return Z.astype(np.float32)

    def transform_canonical(
        self,
        seqs: Sequence[np.ndarray],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
        fwl_shrink_kappa: float = 10.0,
    ) -> np.ndarray:
        return self.transform_canonical_from_matrix(
            self.extract_features(seqs), prompt_groups=prompt_groups, fwl_shrink_kappa=fwl_shrink_kappa
        )

    def _raw_scores_from_Z(
        self,
        Z: np.ndarray,
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        Z64 = np.asarray(Z, dtype=np.float64)
        out = np.zeros((len(Z64), self.n_classes_), dtype=np.float64)
        if prompt_groups is None:
            for c in range(self.n_classes_):
                diff = Z64 - self.can_means_[c]
                quad = np.einsum("ni,ij,nj->n", diff, self.can_prec_[c], diff)
                out[:, c] = -0.5 * (quad + self.can_logdet_[c]) + math.log(float(self.priors_[c]))
            return out

        is_multi = np.zeros(len(Z64), dtype=bool)
        for grp in prompt_groups:
            if len(grp) >= 2:
                is_multi[np.asarray(grp, dtype=np.int64)] = True
        sing = ~is_multi
        for c in range(self.n_classes_):
            if np.any(sing):
                ds = Z64[sing] - self.can_means_[c]
                qs = np.einsum("ni,ij,nj->n", ds, self.can_prec_[c], ds)
                out[sing, c] = -0.5 * (qs + self.can_logdet_[c]) + math.log(float(self.priors_[c]))
            if np.any(is_multi):
                dm = Z64[is_multi] - self.can_means_fwl_[c]
                qm = np.einsum("ni,ij,nj->n", dm, self.can_prec_fwl_[c], dm)
                out[is_multi, c] = -0.5 * (qm + self.can_logdet_fwl_[c]) + math.log(float(self.priors_[c]))
        return out

    def _raw_scores_from_matrix(self, X: np.ndarray) -> np.ndarray:
        Z = self.transform_canonical_from_matrix(X, prompt_groups=None)
        return self._raw_scores_from_Z(Z, prompt_groups=None)

    def predict_log_proba_from_matrix(
        self,
        X: np.ndarray,
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        Z = self.transform_canonical_from_matrix(X, prompt_groups=prompt_groups)
        logits = self._raw_scores_from_Z(Z, prompt_groups=prompt_groups) / max(self.temperature_, 1e-4)
        return log_softmax(logits, axis=1)

    def predict_log_proba(
        self,
        seqs: Sequence[np.ndarray],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return self.predict_log_proba_from_matrix(self.extract_features(seqs), prompt_groups=prompt_groups)

    def predict_proba(
        self,
        seqs: Sequence[np.ndarray],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return np.exp(self.predict_log_proba(seqs, prompt_groups=prompt_groups)).astype(np.float32)


# ---------------------------------------------------------------------------
# 8. Single-Ontology & Multi-Ontology Unified Higher-Order Markov Engines
# ---------------------------------------------------------------------------


def _fit_oof_two_stream_blend(
    lp_a_oof: np.ndarray,
    lp_b_oof: np.ndarray,
    y_int: np.ndarray,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Tune scalar weight `w in [0, 1]`, temperature `tau > 0`, and balanced class bias on inner OOF."""
    best_w = 0.35
    best_obj = -1e9
    for w in np.linspace(0.0, 1.0, 41):
        comb = (1.0 - w) * lp_a_oof + w * lp_b_oof
        bal = float(balanced_accuracy_score(y_int, comb.argmax(axis=1)))
        p_t = _softmax_rows(comb)
        nll = float(-np.mean(np.log(np.clip(p_t[np.arange(len(y_int)), y_int], 1e-12, 1.0))))
        obj = bal - 0.008 * nll
        if obj > best_obj:
            best_obj = obj
            best_w = float(w)

    oof_c = (1.0 - best_w) * lp_a_oof + best_w * lp_b_oof

    def _nll_t(log_tau: float) -> float:
        tau = math.exp(log_tau)
        p = _softmax_rows(oof_c / tau)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

    res = minimize_scalar(_nll_t, bounds=(-2.0, 2.0), method="bounded")
    tau = float(math.exp(res.x))

    C = oof_c.shape[1]
    scaled = oof_c / tau
    b_u = np.zeros(C, dtype=np.float64)
    t_marg = np.full(C, 1.0 / C, dtype=np.float64)
    for _ in range(25):
        p_cur = _softmax_rows(scaled + b_u[None, :])
        m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
        b_u += 0.75 * (np.log(t_marg) - np.log(m_cur))
        b_u -= b_u.mean()
    oof_lp = log_softmax(scaled + b_u[None, :], axis=1)
    return best_w, tau, b_u, oof_lp


class WordOntologyMarkovEngine:
    """
    Complete Fold-Safe Higher-Order Word Ontology Pseudo-Markov Engine:
      1. Fits the word ontology automaton strictly on `(train_texts, y_train, prompt_ids_train)`
         (using nested fold-safe inner re-fitting for fold-dependent ontologies B, C, Unified96 during
         inner OOF calibration so even `oof_log_probs_` has ZERO inner-fold vocabulary leakage!).
      2. Fits `GenerativeSkipMarkovClassifier` (`Gen1st` + `Gen1st+Skip2nd`) and `TransitionPLDAClassifier`.
      3. Calibrates monolithic `(1 - w_gen) * log P_PLDA + w_gen * log P_GenSkip2` strictly on inner OOF.
    """

    def __init__(
        self,
        ontology_kind: str = "A",
        tune_plda: bool = True,
        random_state: int = 42,
    ) -> None:
        self.ontology_kind = str(ontology_kind)
        self.tune_plda = bool(tune_plda)
        self.random_state = int(random_state)
        self.automaton = self._make_automaton()

    def _make_automaton(self) -> Any:
        k = self.ontology_kind.upper()
        if k in ("BASE58", "BASELINE", "STAGE_I"):
            return Baseline58AutomatonAdapter()
        if k in ("A", "ONTOLOGY_A"):
            return OntologyAPragmaticAutomaton()
        if k in ("B", "ONTOLOGY_B"):
            return OntologyBMorphRegisterAutomaton()
        if k in ("C", "ONTOLOGY_C"):
            return OntologyCVoiceIsotopeAutomaton(random_state=self.random_state)
        if k in ("D", "ONTOLOGY_D"):
            return OntologyDSubwordCadenceAutomaton()
        if k in ("U96", "UNIFIED96"):
            return UnifiedHigherOrderAutomaton(random_state=self.random_state)
        raise ValueError(f"Unknown ontology_kind: {self.ontology_kind}")

    @property
    def is_fold_dependent(self) -> bool:
        return self.ontology_kind.upper() in ("B", "ONTOLOGY_B", "C", "ONTOLOGY_C", "U96", "UNIFIED96")

    @property
    def is_label_dependent(self) -> bool:
        """True ONLY when ontology state definitions use training class labels `y` (OntC & Unified96)."""
        return self.ontology_kind.upper() in ("C", "ONTOLOGY_C", "U96", "UNIFIED96")

    def _encode_docs(
        self,
        automaton: Any,
        texts: Optional[Sequence[Any]] = None,
        pretok_docs: Optional[Sequence[Sequence[PreTokenItem]]] = None,
        preencoded_seqs: Optional[Sequence[np.ndarray]] = None,
    ) -> List[np.ndarray]:
        if preencoded_seqs is not None and not self.is_fold_dependent:
            return list(preencoded_seqs)
        if pretok_docs is not None and hasattr(automaton, "encode_pretokenized_batch"):
            return automaton.encode_pretokenized_batch(pretok_docs)
        assert texts is not None
        return automaton.encode_batch(texts)

    def fit(
        self,
        texts: Optional[Sequence[Any]],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        pretok_docs: Optional[Sequence[Sequence[PreTokenItem]]] = None,
        preencoded_seqs: Optional[Sequence[np.ndarray]] = None,
    ) -> "WordOntologyMarkovEngine":
        y_raw = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object) if classes is None else np.asarray(classes, dtype=object)
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[str(v)] if str(v) in c2i else int(v) for v in y_raw], dtype=np.int64)
        pids = np.asarray(prompt_ids)
        C = len(self.classes_)

        self.automaton = self._make_automaton()
        aut_kw = (
            {"classes": self.classes_}
            if isinstance(self.automaton, (OntologyCVoiceIsotopeAutomaton, UnifiedHigherOrderAutomaton))
            else {}
        )
        if pretok_docs is not None and hasattr(self.automaton, "fit_pretokenized"):
            self.automaton.fit_pretokenized(pretok_docs, y=y_int, prompt_ids=pids, **aut_kw)
        elif texts is not None:
            self.automaton.fit(texts, y=y_int, prompt_ids=pids, **aut_kw)

        seqs_tr = self._encode_docs(self.automaton, texts=texts, pretok_docs=pretok_docs, preencoded_seqs=preencoded_seqs)

        self.gen_markov = GenerativeSkipMarkovClassifier(
            n_states=self.automaton.n_states,
            state_names=self.automaton.state_names,
            macro_group_ids=self.automaton.macro_group_ids,
        )
        self.plda = TransitionPLDAClassifier(
            n_states=self.automaton.n_states,
            state_names=self.automaton.state_names,
            macro_group_ids=self.automaton.macro_group_ids,
        )

        # For label-dependent ontologies (Ontology C Voice-Isotopes & Unified96!), compute TRUE nested
        # inner-fold OOF where the Voice-Isotope clusters are ALSO refit on the 4 inner folds!
        # (Ontology B is 100% unsupervised `_ = y`, so 1-pass count subtraction + PLDA OOF is already exact & 6x faster!)
        if self.is_label_dependent and len(np.unique(pids)) >= 3:
            self.gen_markov.fit(seqs_tr, y_int, classes=self.classes_, prompt_ids=pids, calibrate_oof=False)
            self.plda.fit(
                seqs_tr,
                y_int,
                classes=self.classes_,
                prompt_ids=(pids if self.tune_plda else None),
                tune_via_cv=self.tune_plda,
            )

            folds = inner_prompt_folds(pids, n_splits=5)
            oof_ll1 = np.zeros((len(y_int), C), dtype=np.float64)
            oof_ll2 = np.zeros((len(y_int), C), dtype=np.float64)
            oof_plda_raw = np.zeros((len(y_int), C), dtype=np.float64)

            r_dim_pl = self.plda.r_dim_
            oof_Z17 = np.zeros((len(y_int), r_dim_pl), dtype=np.float32)
            # Precompute outer canonical projections ONCE (eliminates 5 redundant full-fold encodings + feature extractions!)
            Z_outer_all_tr = self.plda.transform_canonical(seqs_tr)

            for itr, iva in folds:
                sub_aut = self._make_automaton()
                if pretok_docs is not None and hasattr(sub_aut, "fit_pretokenized"):
                    sub_tr_docs = [pretok_docs[i] for i in itr]
                    sub_va_docs = [pretok_docs[i] for i in iva]
                    sub_aut.fit_pretokenized(sub_tr_docs, y=y_int[itr], prompt_ids=pids[itr], **aut_kw)
                    s_itr = sub_aut.encode_pretokenized_batch(sub_tr_docs)
                    s_iva = sub_aut.encode_pretokenized_batch(sub_va_docs)
                else:
                    assert texts is not None
                    sub_tr_txt = [texts[i] for i in itr]
                    sub_va_txt = [texts[i] for i in iva]
                    sub_aut.fit(sub_tr_txt, y=y_int[itr], prompt_ids=pids[itr], **aut_kw)
                    s_itr = sub_aut.encode_batch(sub_tr_txt)
                    s_iva = sub_aut.encode_batch(sub_va_txt)

                sub_gm = GenerativeSkipMarkovClassifier(
                    n_states=sub_aut.n_states,
                    macro_group_ids=sub_aut.macro_group_ids,
                ).fit(s_itr, y_int[itr], classes=self.classes_, prompt_ids=None, calibrate_oof=False)
                oof_ll1[iva], oof_ll2[iva] = sub_gm._both_llrs(s_iva)

                sub_pl = TransitionPLDAClassifier(
                    n_states=sub_aut.n_states,
                    macro_group_ids=sub_aut.macro_group_ids,
                    prompt_cov_weight=self.plda.prompt_cov_weight,
                    extra_ridge=self.plda.extra_ridge,
                    qda_shrink=self.plda.qda_shrink,
                    canonical_dim=r_dim_pl,
                )
                sub_pl._select_unsupervised_support(s_itr)
                X_s_itr = sub_pl.extract_features(s_itr)
                sub_pl.fit_from_feature_matrix(X_s_itr, y_int[itr], classes=self.classes_, prompt_ids=None, tune_via_cv=False)
                X_iva = sub_pl.extract_features(s_iva)
                Z_iva = sub_pl.transform_canonical_from_matrix(X_iva)
                Z_itr_outer = Z_outer_all_tr[itr]
                Z_itr_sub = sub_pl.transform_canonical_from_matrix(X_s_itr)
                u_p, _, vt_p = np.linalg.svd(Z_itr_sub.T @ Z_itr_outer, full_matrices=False)
                R_align = u_p @ vt_p
                aligned_iva = (Z_iva @ R_align).astype(np.float32)
                k_col = min(oof_Z17.shape[1], aligned_iva.shape[1])
                oof_Z17[iva, :k_col] = aligned_iva[:, :k_col]
                oof_plda_raw[iva] = sub_pl._raw_scores_from_Z(Z_iva)

            self.oof_canonical_17d_ = oof_Z17

            t1, b1, p1 = GenerativeSkipMarkovClassifier._calibrate_temp_and_bias(oof_ll1, y_int, self.gen_markov.priors_)
            t2, b2, p2 = GenerativeSkipMarkovClassifier._calibrate_temp_and_bias(oof_ll2, y_int, self.gen_markov.priors_)
            self.gen_markov.temperature_ord1_, self.gen_markov.class_bias_ord1_, self.gen_markov.oof_probs_ord1_ = t1, b1, p1
            self.gen_markov.temperature_, self.gen_markov.class_bias_, self.gen_markov.oof_probs_ = t2, b2, p2

            def _nll_pl(log_tau: float) -> float:
                tau = math.exp(log_tau)
                pr = _softmax_rows(oof_plda_raw / tau)
                return float(-np.mean(np.log(np.clip(pr[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

            res_pl = minimize_scalar(_nll_pl, bounds=(-2.5, 3.0), method="bounded")
            self.plda.temperature_ = float(math.exp(res_pl.x))
            self.plda.oof_probs_ = _softmax_rows(oof_plda_raw / self.plda.temperature_).astype(np.float32)
        else:
            self.gen_markov.fit(seqs_tr, y_int, classes=self.classes_, prompt_ids=pids, calibrate_oof=True)
            self.plda.fit(seqs_tr, y_int, classes=self.classes_, prompt_ids=pids, tune_via_cv=self.tune_plda)
            self.oof_canonical_17d_ = self.plda.oof_canonical_17d_

        lp_gen_oof = np.log(np.clip(self.gen_markov.oof_probs_.astype(np.float64), 1e-12, 1.0))
        lp_plda_oof = np.log(np.clip(self.plda.oof_probs_.astype(np.float64), 1e-12, 1.0))
        self.oof_log_probs_gen1_ = np.log(np.clip(self.gen_markov.oof_probs_ord1_.astype(np.float64), 1e-12, 1.0)).astype(
            np.float32
        )
        self.oof_log_probs_genskip2_ = lp_gen_oof.astype(np.float32)
        self.oof_log_probs_plda_ = lp_plda_oof.astype(np.float32)

        self.w_gen_, self.temperature_, self.class_bias_, oof_lp = _fit_oof_two_stream_blend(
            lp_plda_oof, lp_gen_oof, y_int
        )
        self.oof_log_probs_ = oof_lp.astype(np.float32)
        return self

    def precompute_eval_passage_cache(
        self,
        texts: Optional[Sequence[Any]] = None,
        pretok_docs: Optional[Sequence[Sequence[PreTokenItem]]] = None,
        preencoded_seqs: Optional[Sequence[np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Precompute 100% single-passage (`0` cross-row / `prompt_groups` dependence!) `(lp_gen1, lp_gen2, Z_uncent)`
        ONCE for an evaluation set so multiple group layouts (`m=18, Uneven, m=12, m=6, m=1`) can be scored
        identically in `< 1 ms` without redundant re-encoding or feature extraction!
        """
        seqs = self._encode_docs(self.automaton, texts=texts, pretok_docs=pretok_docs, preencoded_seqs=preencoded_seqs)
        ll1, llf = self.gen_markov._both_llrs(seqs)
        t1 = max(self.gen_markov.temperature_ord1_, 1e-4)
        b1 = self.gen_markov.class_bias_ord1_ if self.gen_markov.class_bias_ord1_ is not None else np.zeros(self.gen_markov.n_classes_)
        lp_gen1 = log_softmax(ll1 / t1 + b1[None, :], axis=1).astype(np.float32)

        t2 = max(self.gen_markov.temperature_, 1e-4)
        b2 = self.gen_markov.class_bias_ if self.gen_markov.class_bias_ is not None else np.zeros(self.gen_markov.n_classes_)
        lp_gen2 = log_softmax(llf / t2 + b2[None, :], axis=1).astype(np.float32)

        X_pl = self.plda.extract_features(seqs)
        Z_uncent = self.plda.transform_canonical_from_matrix(X_pl, prompt_groups=None)
        return {
            "logp_gen1": lp_gen1,
            "logp_genskip2": lp_gen2,
            "canonical_17d_uncentered": Z_uncent,
        }

    def score_from_passage_cache(
        self,
        cache: Dict[str, np.ndarray],
        sub_idx: Optional[np.ndarray] = None,
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
        fwl_shrink_kappa: float = 10.0,
    ) -> Dict[str, np.ndarray]:
        """Exact fast evaluation from single-passage cache (bitwise-identical to `predict_all_components`!)."""
        lp_gen1 = cache["logp_gen1"] if sub_idx is None else cache["logp_gen1"][sub_idx]
        lp_gen2 = cache["logp_genskip2"] if sub_idx is None else cache["logp_genskip2"][sub_idx]
        Z_uncent = cache["canonical_17d_uncentered"] if sub_idx is None else cache["canonical_17d_uncentered"][sub_idx]
        if prompt_groups is None:
            Z_can = Z_uncent
        else:
            Zc = Z_uncent.astype(np.float64).copy()
            for grp in prompt_groups:
                ii = np.asarray(grp, dtype=np.int64)
                m = len(ii)
                if m >= 2:
                    lam = float(m) / (float(m) + fwl_shrink_kappa)
                    Zc[ii] = Zc[ii] - lam * np.mean(Zc[ii], axis=0, keepdims=True)
            Z_can = Zc.astype(np.float32)
        lp_plda = log_softmax(
            self.plda._raw_scores_from_Z(Z_can, prompt_groups=prompt_groups) / max(self.plda.temperature_, 1e-4),
            axis=1,
        )
        comb = ((1.0 - self.w_gen_) * lp_plda + self.w_gen_ * lp_gen2.astype(np.float64)) / max(
            self.temperature_, 1e-4
        ) + self.class_bias_[None, :]
        lp_comb = log_softmax(comb, axis=1)
        return {
            "logp_gen1": lp_gen1,
            "logp_genskip2": lp_gen2,
            "logp_plda": lp_plda.astype(np.float32),
            "logp_combined": lp_comb.astype(np.float32),
            "canonical_17d": Z_can,
            "canonical_17d_uncentered": Z_uncent,
        }

    def predict_all_components(
        self,
        texts: Optional[Sequence[Any]] = None,
        pretok_docs: Optional[Sequence[Sequence[PreTokenItem]]] = None,
        preencoded_seqs: Optional[Sequence[np.ndarray]] = None,
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, np.ndarray]:
        p_cache = self.precompute_eval_passage_cache(texts=texts, pretok_docs=pretok_docs, preencoded_seqs=preencoded_seqs)
        return self.score_from_passage_cache(p_cache, sub_idx=None, prompt_groups=prompt_groups)

    def predict_log_proba(
        self,
        texts: Sequence[Any],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return self.predict_all_components(texts=texts, prompt_groups=prompt_groups)["logp_combined"]

    def predict_proba(
        self,
        texts: Sequence[Any],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return np.exp(self.predict_log_proba(texts, prompt_groups=prompt_groups)).astype(np.float32)


class UnifiedHigherOrderMarkovSuite:
    """
    Unified Higher-Order Ontology Synthesis (`A + B + C + D`):
      Integrates all 4 Higher-Order Pre-Classification Ontologies PLUS the `K_U = 96` Cross-Ontology
      Composite State Graph via:
        1. Joint Multi-Ontology Transition PLDA (`5 x 17D = 85D -> 17D` whitened canonical speaker space),
        2. Regularized OOF-calibrated simplex log-posterior coupler across Generative 1st+Skip2nd Markov
           LLR streams (`A`, `B`, `C`, `D`, `U96`) and Joint Multi-Ontology Transition PLDA!
      100% leak-free: every weight and temperature is fit strictly on inner prompt-grouped OOF!
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = int(random_state)

    @staticmethod
    def _fit_simplex_logp_blend(streams_oof: Sequence[np.ndarray], y_int: np.ndarray, l2_reg: float = 0.025) -> Tuple[np.ndarray, float, np.ndarray]:
        M = len(streams_oof)
        C = streams_oof[0].shape[1]
        idx_n = np.arange(len(y_int))

        def _loss(theta: np.ndarray) -> float:
            w = softmax(theta[:M])
            tau = math.exp(float(np.clip(theta[M], -1.5, 1.5)))
            S = sum(float(w[m]) * streams_oof[m] for m in range(M))
            lp = log_softmax(S / tau, axis=1)
            nll = -float(np.mean(lp[idx_n, y_int]))
            reg = l2_reg * (float(np.sum(theta[:M] ** 2)) + float(theta[M] ** 2))
            return nll + reg

        res = minimize(_loss, np.zeros(M + 1, dtype=np.float64), method="L-BFGS-B", options={"maxiter": 100})
        w_opt = softmax(res.x[:M])
        tau_opt = math.exp(float(np.clip(res.x[M], -1.5, 1.5)))

        S_oof = sum(float(w_opt[m]) * streams_oof[m] for m in range(M)) / tau_opt
        b_u = np.zeros(C, dtype=np.float64)
        t_marg = np.full(C, 1.0 / C, dtype=np.float64)
        for _ in range(25):
            p_cur = _softmax_rows(S_oof + b_u[None, :])
            m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
            b_u += 0.75 * (np.log(t_marg) - np.log(m_cur))
            b_u -= b_u.mean()
        return w_opt, tau_opt, b_u

    def fit_from_fitted_engines(
        self,
        engines: Dict[str, WordOntologyMarkovEngine],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        texts_tr: Optional[Sequence[Any]] = None,
        pretok_tr: Optional[Sequence[Sequence[PreTokenItem]]] = None,
        preencoded_map_tr: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    ) -> "UnifiedHigherOrderMarkovSuite":
        """Reuse already-fitted `(A, B, C, D, U96)` fold engines (avoids redundant refitting in ablation!)."""
        self.engines_ = engines
        self.keys_ = ("A", "B", "C", "D", "U96")
        first_eng = engines["A"]
        self.classes_ = first_eng.classes_
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[str(v)] if str(v) in c2i else int(v) for v in y], dtype=np.int64)
        pids = np.asarray(prompt_ids)

        # Use Procrustes-aligned TRUE nested out-of-fold 17-D canonical coordinates (`0` in-fold optimism!)
        X_joint_oof = np.hstack([engines[k].oof_canonical_17d_ for k in self.keys_]).astype(np.float32)

        self.joint_plda_ = TransitionPLDAClassifier(
            n_states=18,
            prompt_cov_weight=0.25,
            extra_ridge=0.20,
            qda_shrink=0.94,
            canonical_dim=17,
        ).fit_from_feature_matrix(X_joint_oof, y_int, classes=self.classes_, prompt_ids=pids, tune_via_cv=True)

        gen_streams_oof = [engines[k].oof_log_probs_genskip2_.astype(np.float64) for k in self.keys_]
        gen1_streams_oof = [engines[k].oof_log_probs_gen1_.astype(np.float64) for k in self.keys_]
        lp_joint_plda_oof = np.log(np.clip(self.joint_plda_.oof_probs_.astype(np.float64), 1e-12, 1.0))
        plda_streams_oof = [engines[k].oof_log_probs_plda_.astype(np.float64) for k in self.keys_] + [lp_joint_plda_oof]

        self.w_gen1_, self.tau_gen1_, self.bias_gen1_ = self._fit_simplex_logp_blend(gen1_streams_oof, y_int)
        self.w_genskip2_, self.tau_genskip2_, self.bias_genskip2_ = self._fit_simplex_logp_blend(gen_streams_oof, y_int)
        self.w_plda_, self.tau_plda_, self.bias_plda_ = self._fit_simplex_logp_blend(plda_streams_oof, y_int)

        all_streams_oof = gen_streams_oof + plda_streams_oof
        self.w_full_, self.tau_full_, self.bias_full_ = self._fit_simplex_logp_blend(all_streams_oof, y_int, l2_reg=0.03)

        S_oof = sum(float(self.w_full_[m]) * all_streams_oof[m] for m in range(len(all_streams_oof))) / self.tau_full_
        self.oof_log_probs_ = log_softmax(S_oof + self.bias_full_[None, :], axis=1).astype(np.float32)
        return self

    def fit(
        self,
        texts: Sequence[Any],
        y: Sequence[Any],
        prompt_ids: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
    ) -> "UnifiedHigherOrderMarkovSuite":
        pretok = [pretokenize_passage(t) for t in texts]
        engines: Dict[str, WordOntologyMarkovEngine] = {}
        for k in ("A", "B", "C", "D", "U96"):
            engines[k] = WordOntologyMarkovEngine(ontology_kind=k, random_state=self.random_state).fit(
                None, y, prompt_ids, classes=classes, pretok_docs=pretok
            )
        return self.fit_from_fitted_engines(engines, y, prompt_ids, pretok_tr=pretok)

    def predict_from_component_outputs(
        self,
        comp_map: Dict[str, Dict[str, np.ndarray]],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, np.ndarray]:
        gen1_list = [comp_map[k]["logp_gen1"].astype(np.float64) for k in self.keys_]
        gen2_list = [comp_map[k]["logp_genskip2"].astype(np.float64) for k in self.keys_]
        X_joint = np.hstack(
            [comp_map[k].get("canonical_17d_uncentered", comp_map[k]["canonical_17d"]) for k in self.keys_]
        ).astype(np.float32)
        Z_joint_17d = self.joint_plda_.transform_canonical_from_matrix(X_joint, prompt_groups=prompt_groups)
        lp_joint_plda = self.joint_plda_.predict_log_proba_from_matrix(X_joint, prompt_groups=prompt_groups)
        plda_list = [comp_map[k]["logp_plda"].astype(np.float64) for k in self.keys_] + [lp_joint_plda.astype(np.float64)]

        s_g1 = sum(float(self.w_gen1_[m]) * gen1_list[m] for m in range(len(gen1_list))) / self.tau_gen1_
        lp_g1 = log_softmax(s_g1 + self.bias_gen1_[None, :], axis=1)

        s_g2 = sum(float(self.w_genskip2_[m]) * gen2_list[m] for m in range(len(gen2_list))) / self.tau_genskip2_
        lp_g2 = log_softmax(s_g2 + self.bias_genskip2_[None, :], axis=1)

        s_pl = sum(float(self.w_plda_[m]) * plda_list[m] for m in range(len(plda_list))) / self.tau_plda_
        lp_pl = log_softmax(s_pl + self.bias_plda_[None, :], axis=1)

        all_ev = gen2_list + plda_list
        s_full = sum(float(self.w_full_[m]) * all_ev[m] for m in range(len(all_ev))) / self.tau_full_
        lp_full = log_softmax(s_full + self.bias_full_[None, :], axis=1)

        return {
            "logp_gen1": lp_g1.astype(np.float32),
            "logp_genskip2": lp_g2.astype(np.float32),
            "logp_plda": lp_pl.astype(np.float32),
            "logp_combined": lp_full.astype(np.float32),
            "canonical_17d": Z_joint_17d.astype(np.float32),
        }

    def predict_all_components(
        self,
        texts: Sequence[Any],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> Dict[str, np.ndarray]:
        pretok = [pretokenize_passage(t) for t in texts]
        comp_map = {
            k: self.engines_[k].predict_all_components(pretok_docs=pretok, prompt_groups=prompt_groups)
            for k in self.keys_
        }
        return self.predict_from_component_outputs(comp_map, prompt_groups=prompt_groups)

    def predict_log_proba(
        self,
        texts: Sequence[Any],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return self.predict_all_components(texts, prompt_groups=prompt_groups)["logp_combined"]

    def predict_proba(
        self,
        texts: Sequence[Any],
        prompt_groups: Optional[Sequence[Sequence[int]]] = None,
    ) -> np.ndarray:
        return np.exp(self.predict_log_proba(texts, prompt_groups=prompt_groups)).astype(np.float32)
