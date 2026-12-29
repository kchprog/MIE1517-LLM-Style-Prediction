"""
Topic-Blind Fine-Grained Structural/Discourse Markov Fingerprinting (`K = 58` discrete states)
and Monolithic Analytical Markov Classifiers (Zero MoE Hedging, Zero Topic Vocabulary).

Components:
  1. `TopicBlindStructuralAutomaton` (`K = 58` states):
     Maps raw text deterministically into 100% topic-blind punctuation, typographic,
     formatting, closed-class discourse-pivot, closed-class grammatical, and open-class
     bound-morphological/orthographic-shape states. Zero open-class lexical stems are retained.
  2. `GenerativeStructuralMarkovClassifier`:
     Hierarchical Empirical-Bayes / Dirichlet-smoothed 1st-order (`K x K`) and interpolated
     2nd-order (`K x K x K`) generative Markov chain per LLM class `c in {1..18}`, shrunk
     toward the corpus background chain `P_0`:
         ell_c(s_{1:T}) = (1 / T^alpha) * sum_{t=1}^T log [ P_c(s_t | s_{t-1}, s_{t-2}) / P_0(s_t | s_{t-1}, s_{t-2}) ]
     100% decomposable token-by-token into exact human-readable syntactic transitions
     (`explain_sequence`, `top_discriminative_transitions`, `lab_transition_log_odds`).
  3. `CanonicalMarkovLDA`:
     Extracts Freeman-Tukey variance-stabilized & Empirical-Bayes bistochastic transition
     log-odds, stationary state rates, 9x9 macro-family transition kernels, and run-length
     Shannon entropy / sentence-cadence dynamics, whitened via prompt-aware Ledoit-Wolf
     total-covariance shrinkage into exact `17-D` Canonical Markov Coordinates.
  4. `UnifiedStructuralMarkovClassifier` & `SingleScalarGenerativeBayesFuser`:
     Combines generative Markov transition log-likelihoods with `17-D` Canonical Markov LDA
     analytically (zero MoE routing), and fuses topic-blind Markov log-posteriors with
     hidden-state observer log-posteriors via a single scalar `gamma >= 0` tuned strictly
     by 5-fold prompt-grouped CV (never touching `te20`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from .config_data import get_labs, inner_prompt_folds, score_predictions


# ---------------------------------------------------------------------------
# 1. Topic-Blind Fine-Grained Structural, Discourse & Morphological Automaton
# ---------------------------------------------------------------------------

STRUCTURAL_STATE_NAMES: Tuple[str, ...] = (
    # Family I: Punctuation, Formatting & Typographic Cadence (18 states: 0..17)
    "NEWLINE_PARA",                # 0: paragraph boundary (\n\s*\n+)
    "BULLET_HEADER",               # 1: markdown bullet, header, code/bold marker, or single line break
    "SENT_PERIOD",                 # 2: sentence-closing period . or ellipsis ...
    "QUESTION_EXCL",               # 3: question or exclamation mark (? / !)
    "COMMA",                       # 4: clause comma (,)
    "EM_EN_DASH",                  # 5: unspaced em/en-dash pivot (word—word, --)
    "SPACED_DASH",                 # 6: spaced dash pivot (word — word, word - word)
    "HYPHEN_COMPOUND",             # 7: intra-word compound hyphen (state-of-the-art)
    "SEMICOLON",                   # 8: semicolon (;)
    "COLON",                       # 9: colon (:)
    "OPEN_PAREN_QUOTE",            # 10: (, [, {, or ASCII opening quote (" / ')
    "CLOSE_PAREN_QUOTE",           # 11: ), ], }, or ASCII closing quote (" / ')
    "CURLY_OPEN_QUOTE",            # 12: typographic Unicode opening quote (“ / ‘)
    "CURLY_CLOSE_QUOTE",           # 13: typographic Unicode closing quote (” / ’)
    "SYM_OPERATOR",                # 14: math/symbolic operator (/, +, =, &, *, \, ^, →)
    "CLITIC_STRAIGHT_APOS",        # 15: ASCII straight clitic ('s, 're, 've, 'll, 'd, 'm)
    "CLITIC_CURLY_APOS",           # 16: Unicode curly clitic (’s, ’re, ’ve, ’ll, ’d, ’m)
    "CLITIC_NEG_NT",               # 17: clitic negation (n't / n’t)
    # Family II: Closed-Class Discourse Pivots & Grammatical Syntax (27 states: 18..44)
    "CONTRAST_PIVOT",              # 18: however/yet/although/whereas/but/instead/in_contrast/...
    "ADDITIVE_PIVOT",              # 19: moreover/furthermore/also/additionally/similarly/...
    "CAUSAL_PIVOT",                # 20: therefore/thus/because/since/consequently/so/due_to/...
    "EXEMPLAR_PIVOT",              # 21: for_example/such_as/specifically/namely/including/...
    "TEMPORAL_SEQ_PIVOT",          # 22: first/second/finally/ultimately/meanwhile/then/still/...
    "CONDITIONAL_PIVOT",           # 23: if/unless/until/once/while/otherwise/assuming/...
    "REFORMULATION_PIVOT",         # 24: overall/indeed/actually/in_fact/in_other_words/...
    "EPISTEMIC_HEDGE",             # 25: perhaps/likely/often/may/might/generally/typically/...
    "DEGREE_FOCUS",                # 26: very/quite/rather/just/only/even/merely/simply/...
    "NEGATION",                    # 27: not/never/no/neither/nor/none/nothing/without/...
    "CORRELATIVE_COMP",            # 28: than/as/whether/either/both/more/less/like/unlike/...
    "AUX_COPULA",                  # 29: is/am/are/was/were/be/been/being
    "AUX_HAVE",                    # 30: have/has/had/having
    "AUX_DO",                      # 31: do/does/did/doing/done
    "MODAL",                       # 32: can/could/would/should/will/shall/must/ought/need
    "PRON_1P",                     # 33: i/me/my/mine/myself/we/us/our/ours/ourselves
    "PRON_2P_IMP",                 # 34: you/your/yours/yourself/one/oneself/let
    "PRON_3P_ANIM",                # 35: he/him/his/she/her/they/them/their/someone/...
    "PRON_3P_DEM",                 # 36: it/its/this/that/these/those/something/...
    "EXIST_LOC_THERE",             # 37: there/here/whereby/wherein/thereof/therein
    "REL_WH",                      # 38: which/who/whom/whose/where/when/what/why/how
    "INF_TO",                      # 39: to
    "PREP_OF",                     # 40: of
    "PREP_CORE",                   # 41: in/for/with/on/by/from/at/into/through/between/...
    "DET_ART",                     # 42: the/a/an
    "CONJ_COORD",                  # 43: and/or/plus
    "QUANTIFIER",                  # 44: all/some/many/most/each/every/few/several/any/other/...
    # Family III: Topic-Blind Open-Class Morphological / Orthographic Shapes (13 states: 45..57)
    "NUMERIC_UNIT",                # 45: digits, percentages, units, ordinals
    "ACRONYM_ALLCAPS",             # 46: 2+ uppercase letters (DNA, API, II)
    "TITLE_PROPER",                # 47: mid-sentence Title-Case word
    "CONT_PARTICIPLE_ING",         # 48: open-class -ing form (len >= 5)
    "CONT_PAST_ED",                # 49: open-class -ed form (len >= 4)
    "CONT_ADVERB_LY",              # 50: open-class -ly form (len >= 5)
    "CONT_NOMINAL_TION_ITY_MENT",  # 51: -tion/-sion/-ity/-ment/-ness/-ance/-ence/-ism/-ship/-ture
    "CONT_ADJ_IVE_AL_OUS_IC",      # 52: -ive/-al/-ous/-ic/-ical/-able/-ible/-ful/-less/-ary/-ory
    "CONT_VERBAL_IZE_ATE_IFY",     # 53: -ize/-ise/-ate/-ify/-er/-est/-ist
    "CONT_PLURAL_3SG_S",           # 54: inflectional -s/-es open-class word (len >= 4)
    "CONT_SHORT_1_4",              # 55: uninflected open-class stem 1..4 chars
    "CONT_MED_5_7",                # 56: uninflected open-class stem 5..7 chars
    "CONT_LONG_8PLUS",             # 57: uninflected open-class stem 8+ chars
)

STATE_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(STRUCTURAL_STATE_NAMES)}
N_STRUCTURAL_STATES: int = len(STRUCTURAL_STATE_NAMES)  # K = 58

# Short display labels for compact visual diagrams & directed transition graphs
SHORT_STATE_LABELS: Dict[str, str] = {
    "NEWLINE_PARA": "PARA_NL",
    "BULLET_HEADER": "BULLET_HDR",
    "SENT_PERIOD": "PERIOD (.)",
    "QUESTION_EXCL": "QUEST/EXCL",
    "COMMA": "COMMA (,)",
    "EM_EN_DASH": "EM_DASH (—)",
    "SPACED_DASH": "SP_DASH ( — )",
    "HYPHEN_COMPOUND": "HYPHEN (-)",
    "SEMICOLON": "SEMICOLON (;)",
    "COLON": "COLON (:)",
    "OPEN_PAREN_QUOTE": "OPEN_P/Q",
    "CLOSE_PAREN_QUOTE": "CLOSE_P/Q",
    "CURLY_OPEN_QUOTE": "CURLY_OPEN (“)",
    "CURLY_CLOSE_QUOTE": "CURLY_CLOSE (”)",
    "SYM_OPERATOR": "SYM_OP",
    "CLITIC_STRAIGHT_APOS": "APOS_ASCII ('s)",
    "CLITIC_CURLY_APOS": "APOS_CURLY (’s)",
    "CLITIC_NEG_NT": "NEG_NT (n't)",
    "CONTRAST_PIVOT": "CONTRAST_PIV",
    "ADDITIVE_PIVOT": "ADDITIVE_PIV",
    "CAUSAL_PIVOT": "CAUSAL_PIV",
    "EXEMPLAR_PIVOT": "EXEMPLAR_PIV",
    "TEMPORAL_SEQ_PIVOT": "TEMP_SEQ_PIV",
    "CONDITIONAL_PIVOT": "COND_PIVOT",
    "REFORMULATION_PIVOT": "REFORM_PIV",
    "EPISTEMIC_HEDGE": "EPIST_HEDGE",
    "DEGREE_FOCUS": "DEGREE_FOC",
    "NEGATION": "NEGATION",
    "CORRELATIVE_COMP": "CORREL_COMP",
    "AUX_COPULA": "AUX_COPULA",
    "AUX_HAVE": "AUX_HAVE",
    "AUX_DO": "AUX_DO",
    "MODAL": "MODAL",
    "PRON_1P": "PRON_1P",
    "PRON_2P_IMP": "PRON_2P",
    "PRON_3P_ANIM": "PRON_3P_ANIM",
    "PRON_3P_DEM": "PRON_3P_DEM",
    "EXIST_LOC_THERE": "THERE/HERE",
    "REL_WH": "REL_WH",
    "INF_TO": "INF_TO",
    "PREP_OF": "PREP_OF",
    "PREP_CORE": "PREP_CORE",
    "DET_ART": "DET_ART",
    "CONJ_COORD": "CONJ_COORD",
    "QUANTIFIER": "QUANTIFIER",
    "NUMERIC_UNIT": "NUM_UNIT",
    "ACRONYM_ALLCAPS": "ACRONYM",
    "TITLE_PROPER": "TITLE_PROP",
    "CONT_PARTICIPLE_ING": "PART_ING",
    "CONT_PAST_ED": "PAST_ED",
    "CONT_ADVERB_LY": "ADV_LY",
    "CONT_NOMINAL_TION_ITY_MENT": "NOM_TION/ITY",
    "CONT_ADJ_IVE_AL_OUS_IC": "ADJ_IVE/AL",
    "CONT_VERBAL_IZE_ATE_IFY": "VERB/COMP_ER",
    "CONT_PLURAL_3SG_S": "PLURAL_3SG_S",
    "CONT_SHORT_1_4": "STEM_1_4",
    "CONT_MED_5_7": "STEM_5_7",
    "CONT_LONG_8PLUS": "STEM_8+",
}

# 9 deterministic syntactic macro-families for dense passage-level 9x9 bistochastic kernel
N_MACRO_FAMILIES = 9
STATE_TO_MACRO = np.zeros(N_STRUCTURAL_STATES, dtype=np.int64)
for _sid, _sname in enumerate(STRUCTURAL_STATE_NAMES):
    if _sname in ("NEWLINE_PARA", "BULLET_HEADER", "SENT_PERIOD", "QUESTION_EXCL"):
        STATE_TO_MACRO[_sid] = 0  # SENT_FMT_BOUNDARY
    elif _sname in ("COMMA", "EM_EN_DASH", "SPACED_DASH", "HYPHEN_COMPOUND", "SEMICOLON", "COLON"):
        STATE_TO_MACRO[_sid] = 1  # CLAUSE_RHET_PUNCT
    elif _sid <= 17:
        STATE_TO_MACRO[_sid] = 2  # QUOTE_PAREN_CLITIC
    elif _sid <= 26:
        STATE_TO_MACRO[_sid] = 3  # DISCOURSE_PIVOT_HEDGE
    elif _sid <= 32:
        STATE_TO_MACRO[_sid] = 4  # AUX_MODAL_NEG_COMP
    elif _sid <= 38:
        STATE_TO_MACRO[_sid] = 5  # PRONOUN_WH_DEIXIS
    elif _sid <= 44:
        STATE_TO_MACRO[_sid] = 6  # PREP_DET_CONJ_QUANT
    elif _sid in (48, 49, 50, 51, 52, 53, 54):
        STATE_TO_MACRO[_sid] = 7  # CONT_DERIVED_INFLECTED
    else:
        STATE_TO_MACRO[_sid] = 8  # CONT_BARE_STEM_PROPER_NUM

CLOSED_CLASS_LEXICON: Dict[str, int] = {}


def _register_closed(state_name: str, words: Sequence[str]) -> None:
    sid = STATE_TO_ID[state_name]
    for w in words:
        CLOSED_CLASS_LEXICON[w] = sid


_register_closed(
    "CONTRAST_PIVOT",
    (
        "however", "yet", "although", "though", "whereas", "nevertheless", "nonetheless",
        "conversely", "instead", "but", "despite", "albeit", "notwithstanding",
    ),
)
_register_closed(
    "ADDITIVE_PIVOT",
    (
        "moreover", "furthermore", "also", "additionally", "besides", "likewise",
        "similarly", "further", "too",
    ),
)
_register_closed(
    "CAUSAL_PIVOT",
    (
        "therefore", "thus", "hence", "because", "since", "consequently", "accordingly",
        "so", "thereby", "wherefore",
    ),
)
_register_closed(
    "EXEMPLAR_PIVOT",
    (
        "specifically", "namely", "particularly", "especially", "notably", "including",
        "chiefly", "viz",
    ),
)
_register_closed(
    "TEMPORAL_SEQ_PIVOT",
    (
        "first", "second", "third", "fourth", "finally", "ultimately", "meanwhile",
        "subsequently", "initially", "eventually", "then", "next", "now", "still",
        "already", "soon", "later", "previously", "formerly",
    ),
)
_register_closed(
    "CONDITIONAL_PIVOT",
    (
        "if", "unless", "provided", "suppose", "assuming", "otherwise", "once",
        "until", "till", "whenever", "while", "lest",
    ),
)
_register_closed(
    "REFORMULATION_PIVOT",
    (
        "overall", "altogether", "indeed", "actually", "essentially", "fundamentally",
        "basically", "literally", "briefly",
    ),
)
_register_closed(
    "EPISTEMIC_HEDGE",
    (
        "perhaps", "maybe", "likely", "unlikely", "often", "sometimes", "rarely",
        "seldom", "may", "might", "generally", "typically", "usually", "almost",
        "nearly", "roughly", "approximately", "possibly", "probably", "arguably",
        "seemingly", "apparently", "seem", "seems", "seemed", "tend", "tends", "tended",
        "appear", "appears", "appeared",
    ),
)
_register_closed(
    "DEGREE_FOCUS",
    (
        "very", "quite", "rather", "enough", "merely", "simply", "just", "only",
        "even", "truly", "really", "solely", "purely", "exact", "exactly",
    ),
)
_register_closed(
    "NEGATION",
    (
        "not", "never", "no", "neither", "nor", "none", "nothing", "nobody",
        "nowhere", "without", "hardly", "scarcely", "barely",
    ),
)
_register_closed(
    "CORRELATIVE_COMP",
    (
        "than", "as", "whether", "either", "both", "more", "less", "least",
        "better", "worse", "like", "unlike",
    ),
)
_register_closed("AUX_COPULA", ("is", "am", "are", "was", "were", "be", "been", "being"))
_register_closed("AUX_HAVE", ("have", "has", "had", "having"))
_register_closed("AUX_DO", ("do", "does", "did", "doing", "done"))
_register_closed("MODAL", ("can", "could", "would", "should", "will", "shall", "must", "ought", "need"))
_register_closed("PRON_1P", ("i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"))
_register_closed("PRON_2P_IMP", ("you", "your", "yours", "yourself", "yourselves", "one", "oneself", "let"))
_register_closed(
    "PRON_3P_ANIM",
    (
        "he", "him", "his", "himself", "she", "her", "hers", "herself",
        "they", "them", "their", "theirs", "themselves",
        "someone", "anyone", "everyone", "somebody", "anybody", "everybody",
    ),
)
_register_closed(
    "PRON_3P_DEM",
    (
        "it", "its", "itself", "this", "that", "these", "those",
        "something", "anything", "everything",
    ),
)
_register_closed("EXIST_LOC_THERE", ("there", "here", "whereby", "wherein", "thereof", "therein", "hereby"))
_register_closed(
    "REL_WH",
    (
        "which", "who", "whom", "whose", "where", "when", "what", "why", "how",
        "whatever", "whoever", "whichever",
    ),
)
_register_closed("INF_TO", ("to",))
_register_closed("PREP_OF", ("of",))
_register_closed(
    "PREP_CORE",
    (
        "in", "for", "with", "on", "by", "from", "at", "into", "through", "between",
        "among", "within", "across", "under", "over", "about", "against", "during",
        "before", "after", "around", "toward", "towards", "upon", "beyond", "behind",
        "along", "throughout", "amid", "amidst", "per", "via", "beside", "beneath", "above", "below",
    ),
)
_register_closed("DET_ART", ("the", "a", "an"))
_register_closed("CONJ_COORD", ("and", "or", "plus"))
_register_closed(
    "QUANTIFIER",
    (
        "all", "some", "many", "most", "each", "every", "few", "several", "any",
        "much", "plenty", "various", "numerous", "other", "others", "another",
        "same", "own", "such", "certain", "whole", "entire",
    ),
)

_MULTIWORD_3: Dict[Tuple[str, str, str], int] = {
    ("on", "the", "other"): STATE_TO_ID["CONTRAST_PIVOT"],
    ("at", "the", "same"): STATE_TO_ID["CONTRAST_PIVOT"],
    ("as", "a", "result"): STATE_TO_ID["CAUSAL_PIVOT"],
    ("in", "order", "to"): STATE_TO_ID["CAUSAL_PIVOT"],
    ("in", "other", "words"): STATE_TO_ID["REFORMULATION_PIVOT"],
    ("as", "well", "as"): STATE_TO_ID["ADDITIVE_PIVOT"],
}

_MULTIWORD_2: Dict[Tuple[str, str], int] = {
    ("for", "example"): STATE_TO_ID["EXEMPLAR_PIVOT"],
    ("for", "instance"): STATE_TO_ID["EXEMPLAR_PIVOT"],
    ("such", "as"): STATE_TO_ID["EXEMPLAR_PIVOT"],
    ("in", "particular"): STATE_TO_ID["EXEMPLAR_PIVOT"],
    ("in", "contrast"): STATE_TO_ID["CONTRAST_PIVOT"],
    ("by", "contrast"): STATE_TO_ID["CONTRAST_PIVOT"],
    ("even", "though"): STATE_TO_ID["CONTRAST_PIVOT"],
    ("in", "addition"): STATE_TO_ID["ADDITIVE_PIVOT"],
    ("due", "to"): STATE_TO_ID["CAUSAL_PIVOT"],
    ("because", "of"): STATE_TO_ID["CAUSAL_PIVOT"],
    ("so", "that"): STATE_TO_ID["CAUSAL_PIVOT"],
    ("rather", "than"): STATE_TO_ID["CORRELATIVE_COMP"],
    ("in", "fact"): STATE_TO_ID["REFORMULATION_PIVOT"],
    ("in", "short"): STATE_TO_ID["REFORMULATION_PIVOT"],
    ("in", "summary"): STATE_TO_ID["REFORMULATION_PIVOT"],
    ("at", "least"): STATE_TO_ID["DEGREE_FOCUS"],
    ("at", "most"): STATE_TO_ID["DEGREE_FOCUS"],
}

_IRREG_NT_STEMS: Dict[str, str] = {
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

_SCANNER_RE = re.compile(
    r"(?P<PARA>\n[ \t]*\n+)"
    r"|(?P<BULLET>(?:^|\n)[ \t]*(?:#{1,6}[ \t]+|(?:[-*•+]|\d{1,3}[.)])[ \t]+|>[ \t]+))"
    r"|(?P<NL>\n)"
    r"|(?P<CODE>```|`|\*\*|__)"
    r"|(?P<ABBR>\b(?:e\.g\.|i\.e\.))"
    r"|(?P<NUM>(?:[$€£¥]\s*)?\d+(?:[.,:/]\d+)*(?:%|st|nd|rd|th|s|x|k|m|b|km|cm|mm|kg|mg|ms|gb|mb|tb|°[cf]?)?\b)"
    r"|(?P<SPDASH>(?<=\s)(?:—|–|--|-)(?=\s))"
    r"|(?P<WORD>[A-Za-z]+(?:['\u2019][A-Za-z]+)*)"
    r"|(?P<EMDASH>—|–|--)"
    r"|(?P<HYPHEN>(?<=[A-Za-z0-9])-(?=[A-Za-z0-9]))"
    r"|(?P<PERIOD>\.{2,}|…|\.)"
    r"|(?P<QEXCL>[?!]+)"
    r"|(?P<COMMA>,)"
    r"|(?P<SEMI>;)"
    r"|(?P<COLON>:)"
    r"|(?P<COPEN>[\u201c\u2018])"
    r"|(?P<CCLOSE>[\u201d\u2019])"
    r"|(?P<OPEN>[\(\[\{])"
    r"|(?P<CLOSE>[\)\]\}])"
    r"|(?P<QUOTE>[\"'])"
    r"|(?P<SYM>[/+*=<>~&|%$#@\\^\u2212\u207b\u207a\u2192_]+)"
)

_SENT_RESET_STATES = frozenset(
    {
        STATE_TO_ID["NEWLINE_PARA"],
        STATE_TO_ID["BULLET_HEADER"],
        STATE_TO_ID["SENT_PERIOD"],
        STATE_TO_ID["QUESTION_EXCL"],
        STATE_TO_ID["COLON"],
    }
)

_CONTENT_STATES_SET = frozenset(range(STATE_TO_ID["ACRONYM_ALLCAPS"], N_STRUCTURAL_STATES))
_CLAUSE_BOUNDARY_SET = frozenset(
    {
        STATE_TO_ID["SENT_PERIOD"],
        STATE_TO_ID["QUESTION_EXCL"],
        STATE_TO_ID["COMMA"],
        STATE_TO_ID["EM_EN_DASH"],
        STATE_TO_ID["SPACED_DASH"],
        STATE_TO_ID["SEMICOLON"],
        STATE_TO_ID["COLON"],
        STATE_TO_ID["NEWLINE_PARA"],
    }
)
_SENT_END_SET = frozenset(
    {
        STATE_TO_ID["SENT_PERIOD"],
        STATE_TO_ID["QUESTION_EXCL"],
        STATE_TO_ID["NEWLINE_PARA"],
    }
)


def _classify_open_class_shape(word_raw: str, word_low: str, sent_initial: bool) -> int:
    """
    Strictly topic-blind morphological & orthographic shape projection for open-class words.
    Zero lexical stem identity is retained.
    """
    L = len(word_low)
    if L >= 2 and word_raw.isupper():
        return STATE_TO_ID["ACRONYM_ALLCAPS"]
    if (not sent_initial) and word_raw[0].isupper() and any(ch.islower() for ch in word_raw[1:]):
        return STATE_TO_ID["TITLE_PROPER"]
    if L >= 5 and word_low.endswith("ing"):
        return STATE_TO_ID["CONT_PARTICIPLE_ING"]
    if L >= 4 and word_low.endswith("ed"):
        return STATE_TO_ID["CONT_PAST_ED"]
    if L >= 5 and word_low.endswith("ly"):
        return STATE_TO_ID["CONT_ADVERB_LY"]
    if L >= 5 and word_low.endswith(("tion", "sion", "ity", "ment", "ness", "ance", "ence", "ism", "ship", "ture")):
        return STATE_TO_ID["CONT_NOMINAL_TION_ITY_MENT"]
    if L >= 5 and word_low.endswith(("ive", "al", "ous", "ic", "ical", "able", "ible", "ful", "less", "ary", "ory")):
        return STATE_TO_ID["CONT_ADJ_IVE_AL_OUS_IC"]
    if L >= 5 and word_low.endswith(("ize", "ise", "ate", "ify", "er", "est", "ist")):
        return STATE_TO_ID["CONT_VERBAL_IZE_ATE_IFY"]
    if L >= 4 and word_low.endswith("s") and not word_low.endswith(("ss", "us", "is", "ous")):
        return STATE_TO_ID["CONT_PLURAL_3SG_S"]
    if L <= 4:
        return STATE_TO_ID["CONT_SHORT_1_4"]
    if L <= 7:
        return STATE_TO_ID["CONT_MED_5_7"]
    return STATE_TO_ID["CONT_LONG_8PLUS"]


class TopicBlindStructuralAutomaton:
    """
    Deterministic `K = 58` State Topic-Blind Structural, Discourse & Morphological Automaton.

    Guarantees 100% immunity to prompt-topic open-class vocabulary: replacing every open-class
    topic noun/verb/adjective with any unrelated word sharing the same bound suffix, casing,
    and length bucket produces the EXACT same state sequence bit-for-bit.
    """

    n_states: int = N_STRUCTURAL_STATES
    state_names: Tuple[str, ...] = STRUCTURAL_STATE_NAMES

    def encode_with_spans(self, text: str) -> Tuple[np.ndarray, List[str]]:
        """
        Encode raw text into `(state_ids, surface_tokens)` where `state_ids` has shape `(T,)`
        in `0..K-1` and `surface_tokens` aligns 1-to-1 with emitted states for transparent
        token-by-token attribution (`explain_sequence`).
        """
        raw_items: List[Tuple[str, str, Any]] = []
        s_txt = str(text)
        ascii_quote_open = False

        for m in _SCANNER_RE.finditer(s_txt):
            g = m.lastgroup
            val = m.group()
            if g == "WORD":
                has_curly = "\u2019" in val
                w_norm = val.replace("\u2019", "'")
                w_low = w_norm.lower()
                if w_low.endswith("n't") and len(w_low) > 3:
                    stem = w_low[:-3]
                    base = _IRREG_NT_STEMS.get(stem, stem)
                    # Preserve capitalization of first letter if original had it
                    base_raw = base.capitalize() if val[0].isupper() else base
                    raw_items.append(("WORD", base_raw, base))
                    raw_items.append(("STATE", "n\u2019t" if has_curly else "n't", STATE_TO_ID["CLITIC_NEG_NT"]))
                elif "'" in w_low:
                    base_raw, clitic = w_norm.rsplit("'", 1)
                    cl_low = clitic.lower()
                    if base_raw:
                        raw_items.append(("WORD", base_raw, base_raw.lower()))
                    apos_sid = STATE_TO_ID["CLITIC_CURLY_APOS"] if has_curly else STATE_TO_ID["CLITIC_STRAIGHT_APOS"]
                    if cl_low in ("s", "re", "ve", "ll", "d", "m"):
                        surf = ("\u2019" if has_curly else "'") + clitic
                        raw_items.append(("STATE", surf, apos_sid))
                    elif cl_low == "t":
                        raw_items.append(("STATE", "n\u2019t" if has_curly else "n't", STATE_TO_ID["CLITIC_NEG_NT"]))
                else:
                    raw_items.append(("WORD", val, w_low))
            elif g == "PARA":
                raw_items.append(("STATE", "\\n\\n", STATE_TO_ID["NEWLINE_PARA"]))
            elif g in ("BULLET", "NL", "CODE"):
                raw_items.append(("STATE", val.strip() or "\\n", STATE_TO_ID["BULLET_HEADER"]))
            elif g == "ABBR":
                raw_items.append(("STATE", val, STATE_TO_ID["EXEMPLAR_PIVOT"]))
            elif g == "NUM":
                raw_items.append(("STATE", val, STATE_TO_ID["NUMERIC_UNIT"]))
            elif g == "SPDASH":
                raw_items.append(("STATE", f" {val.strip()} ", STATE_TO_ID["SPACED_DASH"]))
            elif g == "EMDASH":
                raw_items.append(("STATE", val, STATE_TO_ID["EM_EN_DASH"]))
            elif g == "HYPHEN":
                raw_items.append(("STATE", "-", STATE_TO_ID["HYPHEN_COMPOUND"]))
            elif g == "PERIOD":
                raw_items.append(("STATE", val, STATE_TO_ID["SENT_PERIOD"]))
            elif g == "QEXCL":
                raw_items.append(("STATE", val, STATE_TO_ID["QUESTION_EXCL"]))
            elif g == "COMMA":
                raw_items.append(("STATE", ",", STATE_TO_ID["COMMA"]))
            elif g == "SEMI":
                raw_items.append(("STATE", ";", STATE_TO_ID["SEMICOLON"]))
            elif g == "COLON":
                raw_items.append(("STATE", ":", STATE_TO_ID["COLON"]))
            elif g == "COPEN":
                raw_items.append(("STATE", val, STATE_TO_ID["CURLY_OPEN_QUOTE"]))
            elif g == "CCLOSE":
                raw_items.append(("STATE", val, STATE_TO_ID["CURLY_CLOSE_QUOTE"]))
            elif g == "OPEN":
                raw_items.append(("STATE", val, STATE_TO_ID["OPEN_PAREN_QUOTE"]))
            elif g == "CLOSE":
                raw_items.append(("STATE", val, STATE_TO_ID["CLOSE_PAREN_QUOTE"]))
            elif g == "QUOTE":
                st_id = STATE_TO_ID["OPEN_PAREN_QUOTE"] if not ascii_quote_open else STATE_TO_ID["CLOSE_PAREN_QUOTE"]
                ascii_quote_open = not ascii_quote_open
                raw_items.append(("STATE", val, st_id))
            elif g == "SYM":
                raw_items.append(("STATE", val, STATE_TO_ID["SYM_OPERATOR"]))

        out_ids: List[int] = []
        out_surf: List[str] = []
        sent_init = True
        i = 0
        n = len(raw_items)

        while i < n:
            kind, r_str, info = raw_items[i]
            if kind == "STATE":
                sid = int(info)
                out_ids.append(sid)
                out_surf.append(r_str)
                if sid in _SENT_RESET_STATES:
                    sent_init = True
                i += 1
                continue

            # Closed-class multi-word discourse connectives (3-4 words)
            if i + 2 < n and raw_items[i + 1][0] == "WORD" and raw_items[i + 2][0] == "WORD":
                tri = (info, raw_items[i + 1][2], raw_items[i + 2][2])
                if tri in _MULTIWORD_3:
                    step = 3
                    if (
                        tri == ("on", "the", "other")
                        and i + 3 < n
                        and raw_items[i + 3][0] == "WORD"
                        and raw_items[i + 3][2] == "hand"
                    ):
                        step = 4
                    elif (
                        tri == ("at", "the", "same")
                        and i + 3 < n
                        and raw_items[i + 3][0] == "WORD"
                        and raw_items[i + 3][2] == "time"
                    ):
                        step = 4
                    out_ids.append(_MULTIWORD_3[tri])
                    out_surf.append("_".join(raw_items[i + k][1] for k in range(step)))
                    sent_init = False
                    i += step
                    continue

            # Closed-class multi-word discourse connectives (2 words)
            if i + 1 < n and raw_items[i + 1][0] == "WORD":
                bi = (info, raw_items[i + 1][2])
                if bi in _MULTIWORD_2:
                    out_ids.append(_MULTIWORD_2[bi])
                    out_surf.append(f"{r_str}_{raw_items[i + 1][1]}")
                    sent_init = False
                    i += 2
                    continue

            sid_opt = CLOSED_CLASS_LEXICON.get(info)
            if sid_opt is None:
                sid = _classify_open_class_shape(r_str, info, sent_init)
            else:
                sid = sid_opt
            out_ids.append(sid)
            out_surf.append(r_str)
            sent_init = False
            i += 1

        return np.asarray(out_ids, dtype=np.int16), out_surf

    def encode(self, text: str) -> np.ndarray:
        """Encode raw text into a 1-D `int16` array of topic-blind structural state IDs."""
        ids, _ = self.encode_with_spans(text)
        return ids

    def encode_batch(self, texts: Sequence[str]) -> List[np.ndarray]:
        """Encode a batch of passages into topic-blind structural state sequences."""
        return [self.encode(t) for t in texts]


# ---------------------------------------------------------------------------
# 2. Exact Jelinek-Mercer / Dirichlet Generative Structural Markov Classifier
# ---------------------------------------------------------------------------


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    ex = np.exp(z)
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-15)


class GenerativeStructuralMarkovClassifier:
    """
    Exact Hierarchical Empirical-Bayes / Dirichlet-Smoothed 1st-Order & Interpolated
    2nd-Order Generative Markov Classifier over `K = 58` topic-blind states.

    Each class `c in {0..C-1}` has explicit `K x K` transition matrix `P_c^(1)(s_t | s_{t-1})`
    and interpolated 2nd-order kernel `P_c(s_t | s_{t-1}, s_{t-2})` shrunk toward the
    corpus background chain `P_0`:
        ell_c(s_{1:T}) = (1 / T^alpha) * sum_{t=1}^T log [ P_c(s_t | s_{t-1}, s_{t-2}) / P_0(s_t | s_{t-1}, s_{t-2}) ]

    Zero black-box weights, zero MoE routing, 100% additive token-by-token decomposition.
    """

    def __init__(
        self,
        n_states: int = N_STRUCTURAL_STATES,
        kappa_init: float = 8.0,
        kappa1: float = 18.0,
        kappa2: float = 12.0,
        order2_weight: float = 0.42,
        backoff_corpus_mix: float = 0.35,
        length_alpha: float = 0.75,
        bg_prior: float = 1.5,
        temperature: float = 1.0,
    ) -> None:
        self.n_states = int(n_states)
        self.kappa_init = float(kappa_init)
        self.kappa1 = float(kappa1)
        self.kappa2 = float(kappa2)
        self.order2_weight = float(order2_weight)
        self.backoff_corpus_mix = float(backoff_corpus_mix)
        self.length_alpha = float(length_alpha)
        self.bg_prior = float(bg_prior)
        self.temperature = float(temperature)
        self.class_bias_: Optional[np.ndarray] = None
        self.automaton = TopicBlindStructuralAutomaton()

    def _coerce_sequences(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> List[np.ndarray]:
        if len(seqs_or_texts) == 0:
            return []
        first = seqs_or_texts[0]
        if isinstance(first, (str, bytes)):
            return self.automaton.encode_batch([str(x) for x in seqs_or_texts])
        return [np.asarray(s, dtype=np.int64) for s in seqs_or_texts]

    def fit(
        self,
        seqs_or_texts: Sequence[Union[str, np.ndarray]],
        y: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
        calibrate_temperature: bool = True,
    ) -> "GenerativeStructuralMarkovClassifier":
        seqs = self._coerce_sequences(seqs_or_texts)
        y_raw = np.asarray(y)
        if classes is None:
            self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object)
        else:
            self.classes_ = np.asarray(classes, dtype=object)
        c2i = {c: idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[val] if val in c2i else int(val) for val in y_raw], dtype=np.int64)

        C = len(self.classes_)
        K = self.n_states
        self.n_classes_ = C

        init_c = np.zeros((C, K), dtype=np.float64)
        n1_c = np.zeros((C, K, K), dtype=np.float64)
        use_ord2 = self.order2_weight > 0.0
        n2_c = np.zeros((C, K, K, K), dtype=np.float32) if use_ord2 else None
        state_c = np.zeros((C, K), dtype=np.float64)
        cls_docs = np.zeros(C, dtype=np.float64)

        for seq, c in zip(seqs, y_int):
            st = np.asarray(seq, dtype=np.int64)
            T = len(st)
            if T == 0:
                continue
            cls_docs[c] += 1.0
            init_c[c, st[0]] += 1.0
            state_c[c] += np.bincount(st, minlength=K)
            if T >= 2:
                np.add.at(n1_c[c], (st[:-1], st[1:]), 1.0)
            if use_ord2 and T >= 3:
                assert n2_c is not None
                np.add.at(n2_c[c], (st[:-2], st[1:-1], st[2:]), 1.0)

        self.class_counts_ = cls_docs
        self.state_counts_ = state_c
        self.trans1_counts_ = n1_c
        self.trans2_counts_ = n2_c
        self._build_kernels_from_counts(init_c, n1_c, n2_c, state_c, cls_docs)

        # Calibrate single scalar temperature tau > 0 strictly via prompt-grouped OOF inside training set
        # using exact additive fold-count subtraction (identical to refitting, 20x faster!)
        if calibrate_temperature and prompt_ids is not None and len(np.unique(prompt_ids)) >= 3:
            pids = np.asarray(prompt_ids)
            folds = inner_prompt_folds(pids, n_splits=5)
            oof_ll = np.zeros((len(seqs), C), dtype=np.float64)
            for _, iva in folds:
                f_init = np.zeros((C, K), dtype=np.float64)
                f_n1 = np.zeros((C, K, K), dtype=np.float64)
                f_n2 = np.zeros((C, K, K, K), dtype=np.float32) if use_ord2 else None
                f_st = np.zeros((C, K), dtype=np.float64)
                f_docs = np.zeros(C, dtype=np.float64)
                for idx in iva:
                    st = np.asarray(seqs[idx], dtype=np.int64)
                    c = int(y_int[idx])
                    T = len(st)
                    if T == 0:
                        continue
                    f_docs[c] += 1.0
                    f_init[c, st[0]] += 1.0
                    f_st[c] += np.bincount(st, minlength=K)
                    if T >= 2:
                        np.add.at(f_n1[c], (st[:-1], st[1:]), 1.0)
                    if use_ord2 and T >= 3:
                        assert f_n2 is not None
                        np.add.at(f_n2[c], (st[:-2], st[1:-1], st[2:]), 1.0)

                sub = GenerativeStructuralMarkovClassifier(
                    n_states=self.n_states,
                    kappa_init=self.kappa_init,
                    kappa1=self.kappa1,
                    kappa2=self.kappa2,
                    order2_weight=self.order2_weight,
                    backoff_corpus_mix=self.backoff_corpus_mix,
                    length_alpha=self.length_alpha,
                    bg_prior=self.bg_prior,
                    temperature=1.0,
                )
                sub.n_classes_ = C
                sub._build_kernels_from_counts(
                    init_c - f_init,
                    n1_c - f_n1,
                    (n2_c - f_n2) if (use_ord2 and n2_c is not None and f_n2 is not None) else None,
                    state_c - f_st,
                    cls_docs - f_docs,
                )
                oof_ll[iva] = sub.log_likelihood_ratios([seqs[idx] for idx in iva])
            self.oof_log_ratios_ = oof_ll

            def _nll(log_tau: float) -> float:
                tau = float(np.exp(log_tau))
                p = _softmax_rows(oof_ll / tau + np.log(np.clip(self.priors_, 1e-12, 1.0))[None, :])
                return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

            res = minimize_scalar(_nll, bounds=(-2.5, 3.0), method="bounded")
            self.temperature = float(np.exp(res.x))

            # Fit exact balanced-marginal class intercept b_c strictly on OOF (cancels -T^{1-alpha} KL(P_0 || P_c) sink bias!)
            base_logits = oof_ll / self.temperature
            b_vec = np.log(np.clip(self.priors_, 1e-12, 1.0)).copy()
            target_marg = np.full(C, 1.0 / C, dtype=np.float64)
            for _ in range(35):
                p_cur = _softmax_rows(base_logits + b_vec[None, :])
                m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
                b_vec += 0.8 * (np.log(target_marg) - np.log(m_cur))
                b_vec -= b_vec.mean()
            self.class_bias_ = b_vec
            self.oof_probs_ = _softmax_rows(base_logits + self.class_bias_[None, :]).astype(np.float32)

        return self

    def _build_kernels_from_counts(
        self,
        init_c: np.ndarray,
        n1_c: np.ndarray,
        n2_c: Optional[np.ndarray],
        state_c: np.ndarray,
        cls_docs: np.ndarray,
    ) -> None:
        C = self.n_classes_
        self.priors_ = (cls_docs + 1.0) / (cls_docs.sum() + C)

        pi_0_raw = state_c.sum(axis=0) + 0.5
        self.pi_0_ = pi_0_raw / pi_0_raw.sum()

        init_0_raw = init_c.sum(axis=0) + self.bg_prior * self.pi_0_
        self.P0_init_ = init_0_raw / init_0_raw.sum()

        n1_0 = n1_c.sum(axis=0)
        self.P0_1_ = (n1_0 + self.bg_prior * self.pi_0_[None, :]) / (
            n1_0.sum(axis=-1, keepdims=True) + self.bg_prior
        )

        self.Pc_init_ = (init_c + self.kappa_init * self.P0_init_[None, :]) / (
            init_c.sum(axis=-1, keepdims=True) + self.kappa_init
        )
        self.Pc_1_ = (n1_c + self.kappa1 * self.P0_1_[None, :, :]) / (
            n1_c.sum(axis=-1, keepdims=True) + self.kappa1
        )

        eps = 1e-12
        self.log_ratio_init_ = np.log(np.clip(self.Pc_init_, eps, 1.0)) - np.log(
            np.clip(self.P0_init_[None, :], eps, 1.0)
        )
        self.log_ratio_1_ = np.log(np.clip(self.Pc_1_, eps, 1.0)) - np.log(
            np.clip(self.P0_1_[None, :, :], eps, 1.0)
        )

        if self.order2_weight > 0.0 and n2_c is not None:
            p0_1_f32 = np.clip(self.P0_1_.astype(np.float32), np.float32(1e-12), np.float32(1.0))
            pc_1_f32 = np.clip(self.Pc_1_.astype(np.float32), np.float32(1e-12), np.float32(1.0))
            bg2 = np.float32(3.0 * self.bg_prior)
            n2_0 = n2_c.sum(axis=0, dtype=np.float32)
            p0_2_pure = (n2_0 + bg2 * p0_1_f32[None, :, :]) / (n2_0.sum(axis=-1, keepdims=True) + bg2)
            p0_2_pure = np.clip(p0_2_pure, np.float32(1e-12), np.float32(1.0))

            # Corpus 2nd-order multiplicative tilt ratio P_0^(2)(k | h, j) / P_0^(1)(k | j)
            # Guarantees B_c(k | h, j) / P_0^(2)(k | h, j) == P_c^(1)(k | j) / P_0^(1)(k | j) when N_c(h, j) == 0 (zero 1st-order dilution!)
            tilt_0 = p0_2_pure / p0_1_f32[None, :, :]
            kap2 = np.float32(self.kappa2)
            lam2 = np.float32(self.order2_weight)
            p0_interp = (np.float32(1.0) - lam2) * p0_1_f32[None, :, :] + lam2 * p0_2_pure
            log_p0_interp = np.log(np.clip(p0_interp, np.float32(1e-12), np.float32(1.0)))

            lr2 = np.empty_like(n2_c, dtype=np.float32)
            for c in range(C):
                raw_base = pc_1_f32[c, None, :, :] * tilt_0
                base_c = raw_base / np.maximum(raw_base.sum(axis=-1, keepdims=True), np.float32(1e-12))
                pc_2 = (n2_c[c] + kap2 * base_c) / (n2_c[c].sum(axis=-1, keepdims=True) + kap2)
                pc_interp = (np.float32(1.0) - lam2) * pc_1_f32[c, None, :, :] + lam2 * pc_2
                lr2[c] = np.log(np.clip(pc_interp, np.float32(1e-12), np.float32(1.0))) - log_p0_interp
            self.log_ratio_interp2_ = lr2
            self.P0_2_pure_ = p0_2_pure
        else:
            self.log_ratio_interp2_ = None
            self.P0_2_pure_ = None

    def log_likelihood_ratios(
        self,
        seqs_or_texts: Sequence[Union[str, np.ndarray]],
        order: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute exact length-scaled generative log-likelihood ratios `(N, C)`:
            ell_c(s_{1:T}) = (1 / T^alpha) * sum_{t=1}^T log [ P_c(s_t | ...) / P_0(s_t | ...) ]
        If `order == 1` (or `self.order2_weight == 0`), uses pure 1st-order `P_c^(1) / P_0^(1)`.
        Otherwise uses the interpolated 1st+2nd-order kernel.
        """
        seqs = self._coerce_sequences(seqs_or_texts)
        N = len(seqs)
        C = self.n_classes_
        out = np.zeros((N, C), dtype=np.float64)
        use_ord2 = ((self.order2_weight > 0.0) if order is None else (int(order) >= 2)) and (
            self.log_ratio_interp2_ is not None
        )

        for i, seq in enumerate(seqs):
            st = np.asarray(seq, dtype=np.int64)
            T = len(st)
            if T == 0:
                continue
            denom = float(T) ** self.length_alpha
            acc = self.log_ratio_init_[:, st[0]].copy()
            if T >= 2:
                if not use_ord2 or T == 2:
                    acc += self.log_ratio_1_[:, st[:-1], st[1:]].sum(axis=1)
                else:
                    acc += self.log_ratio_1_[:, st[0], st[1]]
                    acc += self.log_ratio_interp2_[:, st[:-2], st[1:-1], st[2:]].sum(axis=1, dtype=np.float64)
            out[i] = acc / max(denom, 1.0)
        return out

    def predict_log_proba(
        self,
        seqs_or_texts: Sequence[Union[str, np.ndarray]],
        order: Optional[int] = None,
    ) -> np.ndarray:
        ll = self.log_likelihood_ratios(seqs_or_texts, order=order)
        bias = (
            self.class_bias_
            if self.class_bias_ is not None
            else np.log(np.clip(self.priors_, 1e-12, 1.0))
        )
        logits = ll / max(self.temperature, 1e-4) + bias[None, :]
        m = np.max(logits, axis=-1, keepdims=True)
        return logits - (m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True)))

    def predict_proba(
        self,
        seqs_or_texts: Sequence[Union[str, np.ndarray]],
        order: Optional[int] = None,
    ) -> np.ndarray:
        return np.exp(self.predict_log_proba(seqs_or_texts, order=order)).astype(np.float32)

    def explain_sequence(
        self,
        text_or_seq: Union[str, np.ndarray],
        class_a: Union[str, int],
        class_b: Optional[Union[str, int]] = None,
        order: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Exact token-by-token additive decomposition of `ell_a(s_{1:T})` (or pairwise log-odds
        `ell_a(s_{1:T}) - ell_b(s_{1:T})`). The returned `token_contributions` sum identically
        to `total_score` within floating-point precision (`< 1e-6`).
        """
        if isinstance(text_or_seq, str):
            st_i16, surf = self.automaton.encode_with_spans(text_or_seq)
            st = st_i16.astype(np.int64)
        else:
            st = np.asarray(text_or_seq, dtype=np.int64)
            surf = [STRUCTURAL_STATE_NAMES[idx] for idx in st]

        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        ia = c2i[str(class_a)] if not isinstance(class_a, (int, np.integer)) else int(class_a)
        ib = (
            None
            if class_b is None
            else (c2i[str(class_b)] if not isinstance(class_b, (int, np.integer)) else int(class_b))
        )

        T = len(st)
        if T == 0:
            return {"total_score": 0.0, "token_contributions": [], "events": []}

        use_ord2 = (self.order2_weight > 0.0) if order is None else (int(order) >= 2)
        denom = float(T) ** self.length_alpha
        contribs = np.zeros(T, dtype=np.float64)
        events: List[Dict[str, Any]] = []

        for t in range(T):
            if t == 0:
                va = float(self.log_ratio_init_[ia, st[0]])
                vb = 0.0 if ib is None else float(self.log_ratio_init_[ib, st[0]])
                trans_str = f"<START> -> {STRUCTURAL_STATE_NAMES[st[0]]}"
            elif t == 1 or not use_ord2:
                va = float(self.log_ratio_1_[ia, st[t - 1], st[t]])
                vb = 0.0 if ib is None else float(self.log_ratio_1_[ib, st[t - 1], st[t]])
                trans_str = f"{STRUCTURAL_STATE_NAMES[st[t - 1]]} -> {STRUCTURAL_STATE_NAMES[st[t]]}"
            else:
                va = float(self.log_ratio_interp2_[ia, st[t - 2], st[t - 1], st[t]])
                vb = 0.0 if ib is None else float(self.log_ratio_interp2_[ib, st[t - 2], st[t - 1], st[t]])
                trans_str = (
                    f"{STRUCTURAL_STATE_NAMES[st[t - 2]]} -> "
                    f"{STRUCTURAL_STATE_NAMES[st[t - 1]]} -> {STRUCTURAL_STATE_NAMES[st[t]]}"
                )
            delta = (va - vb) / denom
            contribs[t] = delta
            events.append(
                {
                    "t": t,
                    "surface": surf[t],
                    "state": STRUCTURAL_STATE_NAMES[st[t]],
                    "transition": trans_str,
                    "contribution": float(delta),
                }
            )

        return {
            "total_score": float(contribs.sum()),
            "token_contributions": contribs,
            "events": events,
        }

    def top_discriminative_transitions(
        self,
        class_a: Union[str, int],
        class_b: Union[str, int],
        order: int = 1,
        top_k: int = 12,
        min_pair_count: float = 8.0,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return the top human-readable syntactic transitions distinguishing `class_a` vs `class_b`,
        ranked by expected Jeffreys / KL divergence per 1,000 tokens so frequent, genuine
        syntactic habits rank ahead of 1-token flukes.
        """
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        ia = c2i[str(class_a)] if not isinstance(class_a, (int, np.integer)) else int(class_a)
        ib = c2i[str(class_b)] if not isinstance(class_b, (int, np.integer)) else int(class_b)

        tot_a = max(float(self.state_counts_[ia].sum()), 1.0)
        tot_b = max(float(self.state_counts_[ib].sum()), 1.0)
        pi_a = (self.state_counts_[ia] + 1.0) / (tot_a + self.n_states)
        pi_b = (self.state_counts_[ib] + 1.0) / (tot_b + self.n_states)

        favors_a: List[Dict[str, Any]] = []
        favors_b: List[Dict[str, Any]] = []

        if int(order) == 1:
            Pa = self.Pc_1_[ia]
            Pb = self.Pc_1_[ib]
            raw_pair = self.trans1_counts_[ia] + self.trans1_counts_[ib]
            for i in range(self.n_states):
                for j in range(self.n_states):
                    if raw_pair[i, j] < min_pair_count:
                        continue
                    rate_a = 1000.0 * pi_a[i] * Pa[i, j]
                    rate_b = 1000.0 * pi_b[i] * Pb[i, j]
                    log_odds = float(np.log(np.clip(Pa[i, j], 1e-12, 1.0) / np.clip(Pb[i, j], 1e-12, 1.0)))
                    joint_log_odds = float(np.log(max(rate_a, 1e-9) / max(rate_b, 1e-9)))
                    # Expected Jeffreys divergence contribution per 1,000 tokens
                    jeffreys = 0.5 * abs(rate_a - rate_b) * abs(joint_log_odds)
                    rec = {
                        "from_id": i,
                        "to_id": j,
                        "from_state": STRUCTURAL_STATE_NAMES[i],
                        "to_state": STRUCTURAL_STATE_NAMES[j],
                        "transition": f"{STRUCTURAL_STATE_NAMES[i]} -> {STRUCTURAL_STATE_NAMES[j]}",
                        "short_transition": (
                            f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[i]]} -> "
                            f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[j]]}"
                        ),
                        "cond_prob_a": float(Pa[i, j]),
                        "cond_prob_b": float(Pb[i, j]),
                        "rate_per_1k_a": float(rate_a),
                        "rate_per_1k_b": float(rate_b),
                        "cond_log_odds": log_odds,
                        "joint_log_odds": joint_log_odds,
                        "jeffreys_per_1k": float(jeffreys),
                        "raw_count_sum": float(raw_pair[i, j]),
                    }
                    if rate_a >= rate_b:
                        favors_a.append(rec)
                    else:
                        favors_b.append(rec)
        elif int(order) == 2 and self.trans2_counts_ is not None:
            n2a = self.trans2_counts_[ia].astype(np.float64)
            n2b = self.trans2_counts_[ib].astype(np.float64)
            raw_tri = n2a + n2b
            hs, is_, js = np.where(raw_tri >= min_pair_count)
            for h, i, j in zip(hs.tolist(), is_.tolist(), js.tolist()):
                rate_a = 1000.0 * (n2a[h, i, j] + 0.5) / tot_a
                rate_b = 1000.0 * (n2b[h, i, j] + 0.5) / tot_b
                joint_log_odds = float(np.log(max(rate_a, 1e-9) / max(rate_b, 1e-9)))
                jeffreys = 0.5 * abs(rate_a - rate_b) * abs(joint_log_odds)
                rec = {
                    "h_id": h,
                    "from_id": i,
                    "to_id": j,
                    "transition": (
                        f"{STRUCTURAL_STATE_NAMES[h]} -> {STRUCTURAL_STATE_NAMES[i]} -> {STRUCTURAL_STATE_NAMES[j]}"
                    ),
                    "short_transition": (
                        f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[h]]} -> "
                        f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[i]]} -> "
                        f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[j]]}"
                    ),
                    "rate_per_1k_a": float(rate_a),
                    "rate_per_1k_b": float(rate_b),
                    "joint_log_odds": joint_log_odds,
                    "jeffreys_per_1k": float(jeffreys),
                    "raw_count_sum": float(raw_tri[h, i, j]),
                }
                if rate_a >= rate_b:
                    favors_a.append(rec)
                else:
                    favors_b.append(rec)

        favors_a.sort(key=lambda d: d["jeffreys_per_1k"], reverse=True)
        favors_b.sort(key=lambda d: d["jeffreys_per_1k"], reverse=True)
        return {
            "favors_a": favors_a[:top_k],
            "favors_b": favors_b[:top_k],
        }

    def lab_transition_log_odds(
        self,
        top_k: int = 22,
        min_corpus_count: float = 45.0,
    ) -> Dict[str, Any]:
        """
        Compute the `(6 Labs x top_k Transitions)` structural Markov transition log-odds matrix
        `log [ P_lab(s_t | s_{t-1}) / P_0(s_t | s_{t-1}) ]` (and joint transition rate log-odds)
        selecting transitions with highest cross-lab Jeffreys/ANOVA variance.
        """
        cls_labs = get_labs([str(c) for c in self.classes_])
        uniq_labs = sorted(np.unique(cls_labs).tolist())
        L = len(uniq_labs)
        K = self.n_states

        lab_n1 = np.zeros((L, K, K), dtype=np.float64)
        lab_st = np.zeros((L, K), dtype=np.float64)
        for li, lb in enumerate(uniq_labs):
            mask = cls_labs == lb
            # Average equally across models within each lab so 5-model labs don't outweigh 1-model labs
            lab_n1[li] = self.trans1_counts_[mask].mean(axis=0)
            lab_st[li] = self.state_counts_[mask].mean(axis=0)

        # Empirical-Bayes smoothed lab conditional transition probability & joint rate per 1k tokens
        kappa_lab = 10.0
        P_lab_cond = (lab_n1 + kappa_lab * self.P0_1_[None, :, :]) / (
            lab_n1.sum(axis=-1, keepdims=True) + kappa_lab
        )
        pi_lab = (lab_st + 2.0 * self.pi_0_[None, :]) / (lab_st.sum(axis=-1, keepdims=True) + 2.0)
        joint_lab = pi_lab[:, :, None] * P_lab_cond  # (L, K, K)
        joint_0 = self.pi_0_[:, None] * self.P0_1_   # (K, K)

        log_odds_joint = np.log(np.clip(joint_lab, 1e-12, 1.0) / np.clip(joint_0[None, :, :], 1e-12, 1.0))
        corpus_n1 = self.trans1_counts_.sum(axis=0)

        candidates = []
        for i in range(K):
            for j in range(K):
                if corpus_n1[i, j] < min_corpus_count:
                    continue
                spread = float(np.std(log_odds_joint[:, i, j])) * np.sqrt(np.log1p(corpus_n1[i, j]))
                candidates.append((spread, i, j))
        candidates.sort(key=lambda x: x[0], reverse=True)

        # Diversify so neither source state (>3) nor target state (>4) monopolizes the heatmap
        chosen: List[Tuple[int, int]] = []
        src_used: Dict[int, int] = {}
        dst_used: Dict[int, int] = {}
        for _, i, j in candidates:
            if src_used.get(i, 0) >= 3 or dst_used.get(j, 0) >= 4:
                continue
            chosen.append((i, j))
            src_used[i] = src_used.get(i, 0) + 1
            dst_used[j] = dst_used.get(j, 0) + 1
            if len(chosen) >= top_k:
                break

        # Order chosen transitions by peak lab for crisp block-diagonal visual readability
        peak_labs = [int(np.argmax(log_odds_joint[:, i, j])) for i, j in chosen]
        order_idx = sorted(range(len(chosen)), key=lambda idx: (peak_labs[idx], -log_odds_joint[peak_labs[idx], chosen[idx][0], chosen[idx][1]]))
        chosen = [chosen[idx] for idx in order_idx]

        mat = np.array([[log_odds_joint[li, i, j] for li in range(L)] for i, j in chosen], dtype=np.float64)
        labels = [
            f"{SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[i]]} → {SHORT_STATE_LABELS[STRUCTURAL_STATE_NAMES[j]]}"
            for i, j in chosen
        ]
        counts = [int(corpus_n1[i, j]) for i, j in chosen]
        return {
            "labs": uniq_labs,
            "transition_labels": labels,
            "transition_pairs": [(STRUCTURAL_STATE_NAMES[i], STRUCTURAL_STATE_NAMES[j]) for i, j in chosen],
            "corpus_counts": counts,
            "log_odds_matrix": mat,  # (top_k, 6)
        }


# ---------------------------------------------------------------------------
# 3. Freeman-Tukey / Bistochastic Transition Subspace (`CanonicalMarkovLDA`)
# ---------------------------------------------------------------------------


def _shannon_entropy_counts(lengths: Sequence[int], bins: Tuple[int, ...] = (2, 4, 7, 11, 16, 24, 36, 9999)) -> float:
    if len(lengths) == 0:
        return 0.0
    hist = np.zeros(len(bins), dtype=np.float64)
    for val in lengths:
        for bi, bmax in enumerate(bins):
            if val <= bmax:
                hist[bi] += 1.0
                break
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _passage_rhythm_and_macro_features(seq: np.ndarray) -> np.ndarray:
    """
    Extract 124-D dense passage-level structural Markov macro-kernel, bistochastic PMI,
    and run-length Shannon entropy / cadence features (100% topic-blind):
      - [0..80]:   9x9 Macro-family Freeman-Tukey transition rates (81 dims)
      - [81..89]:  9 Macro-family Freeman-Tukey stationary occupancies (9 dims)
      - [90..98]:  9 Macro-family diagonal persistence log-odds (9 dims)
      - [99..123]: 25-D information-theoretic & run-length rhythm features:
                     * macro Markov entropy rate, unigram entropy, mutual info, mixing gap (4)
                     * fine-state unigram entropy & Simpson diversity (2)
                     * sentence-span mean, std, CV, median, Shannon entropy, progression slope,
                       opening-sentence len, closing-sentence len (8)
                     * clause-span mean, std, CV, Shannon entropy (4)
                     * open-class content-burst run-length mean, std, max-log, Shannon entropy (4)
                     * early-half vs late-half discourse-pivot, punctuation & clitic shifts (3)
    """
    out = np.zeros(124, dtype=np.float32)
    T = len(seq)
    if T < 3:
        return out

    st = np.asarray(seq, dtype=np.int64)
    mac = STATE_TO_MACRO[st]
    G = N_MACRO_FAMILIES

    m_counts = np.zeros((G, G), dtype=np.float64)
    np.add.at(m_counts, (mac[:-1], mac[1:]), 1.0)
    m_occ = np.bincount(mac, minlength=G).astype(np.float64)

    # Freeman-Tukey variance-stabilized macro transition & occupancy coordinates
    ft_trans = np.sqrt((m_counts + 0.25) / (T - 1.0 + 0.25 * G * G)) + np.sqrt(
        (m_counts + 0.75) / (T - 1.0 + 0.25 * G * G)
    )
    ft_occ = np.sqrt((m_occ + 0.25) / (T + 0.25 * G)) + np.sqrt((m_occ + 0.75) / (T + 0.25 * G))
    out[0:81] = ft_trans.ravel().astype(np.float32)
    out[81:90] = ft_occ.astype(np.float32)

    P_mac = (m_counts + 0.20) / (m_counts.sum(axis=-1, keepdims=True) + 0.20 * G)
    pi_mac = (m_occ + 0.20) / (T + 0.20 * G)
    out[90:99] = np.log(np.clip(np.diag(P_mac) / np.clip(pi_mac, 1e-6, 1.0), 1e-4, 1e4)).astype(np.float32)

    # Macro Markov entropy rate, unigram entropy, mutual info, and spectral mixing gap
    H_rows = -np.sum(P_mac * np.log(np.clip(P_mac, 1e-12, 1.0)), axis=-1)
    H_rate = float(np.dot(pi_mac, H_rows))
    H_uni = float(-np.sum(pi_mac * np.log(np.clip(pi_mac, 1e-12, 1.0))))
    eigs = np.sort(np.abs(np.linalg.eigvals(P_mac)))[::-1]
    mix_gap = float(1.0 - eigs[1]) if len(eigs) > 1 else 1.0
    out[99] = H_rate
    out[100] = H_uni
    out[101] = max(0.0, H_uni - H_rate)
    out[102] = mix_gap

    # Fine-state unigram entropy & Simpson diversity
    f_occ = np.bincount(st, minlength=N_STRUCTURAL_STATES).astype(np.float64) / T
    f_pos = f_occ[f_occ > 0]
    out[103] = float(-np.sum(f_pos * np.log(f_pos)))
    out[104] = float(1.0 - np.sum(f_pos * f_pos))

    # Sentence-span dynamics
    sent_idx = [idx for idx, s_id in enumerate(st) if int(s_id) in _SENT_END_SET]
    if len(sent_idx) >= 1:
        bounds = [-1] + sent_idx
        if bounds[-1] < T - 1:
            bounds.append(T - 1)
        s_lens = [bounds[k + 1] - bounds[k] for k in range(len(bounds) - 1) if bounds[k + 1] - bounds[k] > 1]
    else:
        s_lens = [T]
    if s_lens:
        sa = np.asarray(s_lens, dtype=np.float64)
        s_mu = float(sa.mean())
        s_sd = float(sa.std())
        out[105] = np.log1p(s_mu)
        out[106] = np.log1p(s_sd)
        out[107] = float(s_sd / max(s_mu, 1.0))
        out[108] = np.log1p(float(np.median(sa)))
        out[109] = _shannon_entropy_counts(s_lens, bins=(6, 11, 16, 22, 29, 38, 52, 9999))
        if len(sa) >= 3:
            t_lin = np.linspace(-1.0, 1.0, len(sa))
            out[110] = float(np.dot(t_lin, sa - s_mu) / (max(np.dot(t_lin, t_lin), 1e-6) * max(s_mu, 1.0)))
        out[111] = np.log1p(float(sa[0]))
        out[112] = np.log1p(float(sa[-1]))

    # Clause-span dynamics
    cl_idx = [idx for idx, s_id in enumerate(st) if int(s_id) in _CLAUSE_BOUNDARY_SET]
    if len(cl_idx) >= 2:
        c_bounds = [-1] + cl_idx
        c_lens = [c_bounds[k + 1] - c_bounds[k] for k in range(len(c_bounds) - 1) if c_bounds[k + 1] - c_bounds[k] > 0]
        if c_lens:
            ca = np.asarray(c_lens, dtype=np.float64)
            c_mu, c_sd = float(ca.mean()), float(ca.std())
            out[113] = np.log1p(c_mu)
            out[114] = np.log1p(c_sd)
            out[115] = float(c_sd / max(c_mu, 1.0))
            out[116] = _shannon_entropy_counts(c_lens, bins=(3, 5, 8, 12, 17, 25, 9999))

    # Content-burst run lengths & Shannon run-length entropy
    c_runs: List[int] = []
    cur = 0
    for s_id in st:
        if int(s_id) in _CONTENT_STATES_SET:
            cur += 1
        elif cur > 0:
            c_runs.append(cur)
            cur = 0
    if cur > 0:
        c_runs.append(cur)
    if c_runs:
        cra = np.asarray(c_runs, dtype=np.float64)
        out[117] = float(cra.mean())
        out[118] = float(cra.std())
        out[119] = float(np.log1p(cra.max()))
        out[120] = _shannon_entropy_counts(c_runs, bins=(1, 2, 3, 4, 6, 9, 9999))

    # Early-half vs late-half structural drift across passage
    mid = max(1, T // 2)
    mac_e = np.bincount(mac[:mid], minlength=G).astype(np.float64) / mid
    mac_l = np.bincount(mac[mid:], minlength=G).astype(np.float64) / max(T - mid, 1)
    out[121] = float(mac_l[3] - mac_e[3])  # discourse-pivot drift
    out[122] = float(mac_l[1] - mac_e[1])  # clause-punctuation drift
    out[123] = float(mac_l[2] - mac_e[2])  # quote/paren/clitic drift

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class CanonicalMarkovLDA:
    """
    Log-Odds / Freeman-Tukey Bistochastic Transition Subspace whitened via Prompt-Aware
    Ledoit-Wolf Shrinkage LDA into exact `17-D` (`C - 1`) Canonical Markov Coordinates.

    Zero MoE hedging, zero open-class vocabulary, 100% linear/quadratic canonical geometry.
    """

    def __init__(
        self,
        n_states: int = N_STRUCTURAL_STATES,
        max_active_trans1: int = 340,
        max_active_trans2: int = 120,
        min_trans1_count: int = 18,
        min_trans2_count: int = 22,
        eb_kappa: float = 5.0,
        prompt_cov_weight: float = 0.35,
        extra_ridge: float = 0.08,
        qda_shrink: float = 0.85,
        canonical_dim: int = 17,
    ) -> None:
        self.n_states = int(n_states)
        self.max_active_trans1 = int(max_active_trans1)
        self.max_active_trans2 = int(max_active_trans2)
        self.min_trans1_count = int(min_trans1_count)
        self.min_trans2_count = int(min_trans2_count)
        self.eb_kappa = float(eb_kappa)
        self.prompt_cov_weight = float(prompt_cov_weight)
        self.extra_ridge = float(extra_ridge)
        self.qda_shrink = float(qda_shrink)
        self.canonical_dim = int(canonical_dim)
        self.automaton = TopicBlindStructuralAutomaton()

    def _coerce_sequences(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> List[np.ndarray]:
        if len(seqs_or_texts) == 0:
            return []
        if isinstance(seqs_or_texts[0], (str, bytes)):
            return self.automaton.encode_batch([str(x) for x in seqs_or_texts])
        return [np.asarray(s, dtype=np.int64) for s in seqs_or_texts]

    def _select_unsupervised_support(self, seqs: Sequence[np.ndarray]) -> None:
        """Select active 1st- and 2nd-order transitions STRICTLY from unsupervised training corpus frequencies."""
        K = self.n_states
        st_tot = np.zeros(K, dtype=np.float64)
        n1_tot = np.zeros((K, K), dtype=np.float64)
        n2_tot: Dict[Tuple[int, int, int], int] = {}

        for seq in seqs:
            st = np.asarray(seq, dtype=np.int64)
            T = len(st)
            if T == 0:
                continue
            st_tot += np.bincount(st, minlength=K)
            if T >= 2:
                np.add.at(n1_tot, (st[:-1], st[1:]), 1.0)
            if T >= 3:
                for h, i, j in zip(st[:-2].tolist(), st[1:-1].tolist(), st[2:].tolist()):
                    # Anchor 2nd-order features on punctuation, formatting, clitics, or discourse/function states
                    if h < 45 or i < 45:
                        key = (h, i, j)
                        n2_tot[key] = n2_tot.get(key, 0) + 1

        self.pi_0_ = (st_tot + 0.5) / (st_tot.sum() + 0.5 * K)
        self.P0_1_ = (n1_tot + 1.5 * self.pi_0_[None, :]) / (n1_tot.sum(axis=-1, keepdims=True) + 1.5)

        pairs = [
            (float(n1_tot[i, j]), i, j)
            for i in range(K)
            for j in range(K)
            if n1_tot[i, j] >= self.min_trans1_count
        ]
        pairs.sort(reverse=True)
        chosen1 = pairs[: self.max_active_trans1]
        self.active_i1_ = np.array([p[1] for p in chosen1], dtype=np.int64)
        self.active_j1_ = np.array([p[2] for p in chosen1], dtype=np.int64)

        tris = [(cnt, k[0], k[1], k[2]) for k, cnt in n2_tot.items() if cnt >= self.min_trans2_count]
        tris.sort(reverse=True)
        chosen2 = tris[: self.max_active_trans2]
        self.trigram_map_ = {(t[1], t[2], t[3]): idx for idx, t in enumerate(chosen2)}
        self.n_trigrams_ = len(chosen2)
        self.trigram_lut_ = np.full(K * K * K, -1, dtype=np.int32)
        for idx, (_, h, i, j) in enumerate(chosen2):
            self.trigram_lut_[h * K * K + i * K + j] = idx

        # Human-readable feature names for canonical axis interpretation
        names: List[str] = []
        for sname in STRUCTURAL_STATE_NAMES:
            names.append(f"FT_OCC[{sname}]")
        for sname in STRUCTURAL_STATE_NAMES:
            names.append(f"EB_LOGODDS_OCC[{sname}]")
        for s_init in range(K):
            names.append(f"OPEN_STATE[{STRUCTURAL_STATE_NAMES[s_init]}]")
        for i, j in zip(self.active_i1_, self.active_j1_):
            names.append(f"TRANS_LOGODDS[{STRUCTURAL_STATE_NAMES[i]}->{STRUCTURAL_STATE_NAMES[j]}]")
        for i, j in zip(self.active_i1_, self.active_j1_):
            names.append(f"TRANS_BISTOCH_PMI[{STRUCTURAL_STATE_NAMES[i]}->{STRUCTURAL_STATE_NAMES[j]}]")
        for _, h, i, j in chosen2:
            names.append(
                f"TRIGRAM_FT[{STRUCTURAL_STATE_NAMES[h]}->{STRUCTURAL_STATE_NAMES[i]}->{STRUCTURAL_STATE_NAMES[j]}]"
            )
        for m_idx in range(124):
            names.append(f"MACRO_RHYTHM_{m_idx}")
        self.feature_names_ = names

    def extract_features(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        """Extract variance-stabilized Freeman-Tukey & bistochastic Markov feature vectors `(N, D)`."""
        seqs = self._coerce_sequences(seqs_or_texts)
        N = len(seqs)
        K = self.n_states
        M1 = len(self.active_i1_)
        M2 = self.n_trigrams_
        D = 3 * K + 2 * M1 + M2 + 124
        X = np.zeros((N, D), dtype=np.float32)

        kap = self.eb_kappa
        pi0 = self.pi_0_
        log_pi0 = np.log(np.clip(pi0, 1e-12, 1.0))
        ai = self.active_i1_
        aj = self.active_j1_
        p0_cond = np.clip(self.P0_1_[ai, aj], 1e-12, 1.0)
        log_p0_cond = np.log(p0_cond)
        log_pmi0 = np.log(np.clip(p0_cond / np.clip(pi0[aj], 1e-12, 1.0), 1e-12, 1e12))

        for row, seq in enumerate(seqs):
            st = np.asarray(seq, dtype=np.int64)
            T = len(st)
            if T == 0:
                continue

            occ_cnt = np.bincount(st, minlength=K).astype(np.float64)
            # 1. Freeman-Tukey square-root state occupancies (K)
            ft_occ = np.sqrt((occ_cnt + 0.25) / (T + 0.25 * K)) + np.sqrt((occ_cnt + 0.75) / (T + 0.25 * K))
            # 2. Empirical-Bayes shrunk state log-odds (K)
            pi_hat = (occ_cnt + kap * pi0) / (T + kap)
            eb_occ = np.log(np.clip(pi_hat, 1e-12, 1.0)) - log_pi0
            # 3. Opening-token decayed state indicator (first 3 tokens capture LLM opening framing!)
            open_vec = np.zeros(K, dtype=np.float64)
            for pos, w_pos in ((0, 1.0), (1, 0.6), (2, 0.35)):
                if pos < T:
                    open_vec[st[pos]] += w_pos

            off = 0
            X[row, off : off + K] = ft_occ.astype(np.float32)
            off += K
            X[row, off : off + K] = eb_occ.astype(np.float32)
            off += K
            X[row, off : off + K] = open_vec.astype(np.float32)
            off += K

            if T >= 2 and M1 > 0:
                n1 = np.zeros((K, K), dtype=np.float64)
                np.add.at(n1, (st[:-1], st[1:]), 1.0)
                row_tot = n1.sum(axis=-1)

                nij = n1[ai, aj]
                ni = row_tot[ai]
                # 4. Empirical-Bayes shrunk conditional transition log-odds (zero when source state absent!)
                p_cond_hat = (nij + kap * p0_cond) / (ni + kap)
                trans_lo = np.log(np.clip(p_cond_hat, 1e-12, 1.0)) - log_p0_cond

                # 5. Centered Bistochastic / Pointwise-Mutual-Information coupling residual
                pmi_hat = np.log(np.clip(p_cond_hat / np.clip(pi_hat[aj], 1e-12, 1.0), 1e-12, 1e12)) - log_pmi0

                X[row, off : off + M1] = trans_lo.astype(np.float32)
                off += M1
                X[row, off : off + M1] = pmi_hat.astype(np.float32)
                off += M1
            else:
                off += 2 * M1

            if T >= 3 and M2 > 0:
                flat_tri = st[:-2] * (K * K) + st[1:-1] * K + st[2:]
                mapped = self.trigram_lut_[flat_tri]
                valid_m = mapped[mapped >= 0]
                tri_cnt = np.bincount(valid_m, minlength=M2).astype(np.float64)
                ft_tri = np.sqrt((tri_cnt + 0.25) / (T - 2.0 + 0.25)) - np.sqrt(0.25 / (T - 2.0 + 0.25))
                X[row, off : off + M2] = ft_tri.astype(np.float32)
            off += M2

            X[row, off : off + 124] = _passage_rhythm_and_macro_features(st)

        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _ledoit_wolf_cov(R: np.ndarray) -> Tuple[np.ndarray, float]:
        """Exact analytical Ledoit-Wolf (2004) shrinkage covariance on zero-mean residuals `R: (N, D)`."""
        n, p = R.shape
        if n <= 1:
            return np.eye(p, dtype=np.float64), 1.0
        emp = (R.T @ R) / float(n)
        emp = 0.5 * (emp + emp.T)
        tr = float(np.trace(emp))
        mu = tr / max(p, 1)
        delta_sum = float(np.sum(emp * emp))
        row_sq = np.sum(R * R, axis=1)
        beta_sum = float(np.sum(row_sq * row_sq))
        beta = (1.0 / (p * n)) * (beta_sum / n - delta_sum)
        delta = (delta_sum - 2.0 * mu * tr + p * mu * mu) / max(p, 1)
        beta = min(max(beta, 0.0), max(delta, 0.0))
        alpha = 0.0 if delta <= 1e-15 else float(beta / delta)
        cov = (1.0 - alpha) * emp
        cov[np.diag_indices(p)] += alpha * mu
        return cov, alpha

    def _fit_from_features(
        self,
        X_tr: np.ndarray,
        y_int: np.ndarray,
        C: int,
        prompt_ids: Optional[np.ndarray] = None,
    ) -> None:
        X64 = np.asarray(X_tr, dtype=np.float64)
        self.feat_mean_ = X64.mean(axis=0)
        feat_var = X64.var(axis=0)
        self.active_cols_ = np.where(feat_var > 1e-10)[0]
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
            if nc == 0:
                continue
            priors[c] = nc / float(N)
            means[c] = Xs[m].mean(axis=0)
            res[m] = Xs[m] - means[c]

        cov_w, alpha_lw = self._ledoit_wolf_cov(res)
        self.lw_alpha_ = alpha_lw

        # Prompt-register scatter penalization (down-weights prompt-sensitive syntactic fluctuations!)
        if prompt_ids is not None and self.prompt_cov_weight > 0.0:
            pids = np.asarray(prompt_ids)
            uniq_p, p_inv, p_cnt = np.unique(pids, return_inverse=True, return_counts=True)
            valid_p = p_cnt >= 2
            if np.any(valid_p):
                p_sums = np.zeros((len(uniq_p), D), dtype=np.float64)
                np.add.at(p_sums, p_inv, res)
                p_means = p_sums[valid_p] / p_cnt[valid_p][:, None]
                w_p = p_cnt[valid_p].astype(np.float64)
                cov_p = (p_means.T * w_p[None, :]) @ p_means / max(float(w_p.sum()), 1.0)
                cov_p = 0.5 * (cov_p + cov_p.T)
                cov_w = cov_w + self.prompt_cov_weight * cov_p

        tr_avg = float(np.trace(cov_w)) / max(D, 1)
        cov_w[np.diag_indices(D)] += self.extra_ridge * max(tr_avg, 1e-6) + 1e-7

        # Exact whitened Fisher canonical eigendecomposition -> r <= 17 Canonical Markov Axes
        ev_w, U_w = eigh(cov_w)
        ev_w = np.maximum(ev_w, 1e-9)
        W_white = U_w * (1.0 / np.sqrt(ev_w))[None, :]  # (D, D) so W_white^T cov_w W_white == I_D

        mu_bar = np.sum(priors[:, None] * means, axis=0, keepdims=True)
        M_cent = (means - mu_bar) * np.sqrt(np.maximum(priors, 1e-12))[:, None]
        M_white = M_cent @ W_white  # (C, D) — rank <= C - 1!
        # Exact C x C dual Gram eigendecomposition (5,000x faster than D x D eigh, identical to 1e-15!)
        G_B = M_white @ M_white.T
        G_B = 0.5 * (G_B + G_B.T)
        ev_g, U_g = eigh(G_B)
        ord_g = np.argsort(ev_g)[::-1]
        r = min(self.canonical_dim, C - 1, D)
        ev_top = np.maximum(ev_g[ord_g[:r]], 1e-12)
        V_b_top = (M_white.T @ U_g[:, ord_g[:r]]) / np.sqrt(ev_top)[None, :]
        self.canonical_eigenvalues_ = np.maximum(ev_g[ord_g[:r]], 0.0)
        self.W_canonical_ = W_white @ V_b_top  # (D, r), cov_w-orthonormal canonical axes!
        self.r_dim_ = r

        # Project training samples into exact r-D Canonical Markov Subspace
        Z_tr = Xs @ self.W_canonical_  # (N, r)
        self.can_means_ = np.zeros((C, r), dtype=np.float64)
        self.can_prec_ = np.zeros((C, r, r), dtype=np.float64)
        self.can_logdet_ = np.zeros(C, dtype=np.float64)
        self.priors_ = np.maximum(priors, 1e-12)

        # Pooled within-class covariance in canonical coordinates (~ I_r)
        Z_res = np.zeros_like(Z_tr)
        cls_covs = []
        pooled_can = np.zeros((r, r), dtype=np.float64)
        for c in range(C):
            m = y_int == c
            Zc = Z_tr[m]
            if len(Zc) < 2:
                cls_covs.append(np.eye(r, dtype=np.float64))
                continue
            mu_c = Zc.mean(axis=0)
            self.can_means_[c] = mu_c
            Zc_c = Zc - mu_c
            Z_res[m] = Zc_c
            cov_c, _ = self._ledoit_wolf_cov(Zc_c)
            cls_covs.append(cov_c)
            pooled_can += self.priors_[c] * cov_c

        for c in range(C):
            Sc = (1.0 - self.qda_shrink) * cls_covs[c] + self.qda_shrink * pooled_can
            Sc = 0.5 * (Sc + Sc.T)
            Sc[np.diag_indices(r)] += 1e-5
            _, ld = np.linalg.slogdet(Sc)
            self.can_logdet_[c] = float(ld)
            self.can_prec_[c] = np.linalg.inv(Sc)

        self.temperature_ = 1.0

    def fit(
        self,
        seqs_or_texts: Sequence[Union[str, np.ndarray]],
        y: Sequence[Any],
        classes: Optional[Sequence[Any]] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
        tune_via_cv: bool = True,
    ) -> "CanonicalMarkovLDA":
        seqs = self._coerce_sequences(seqs_or_texts)
        y_raw = np.asarray(y)
        if classes is None:
            self.classes_ = np.array(sorted(np.unique(y_raw)), dtype=object)
        else:
            self.classes_ = np.asarray(classes, dtype=object)
        c2i = {c: idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[val] if val in c2i else int(val) for val in y_raw], dtype=np.int64)
        C = len(self.classes_)
        self.n_classes_ = C

        self._select_unsupervised_support(seqs)
        X_tr = self.extract_features(seqs)

        if tune_via_cv and prompt_ids is not None and len(np.unique(prompt_ids)) >= 3:
            pids = np.asarray(prompt_ids)
            folds = inner_prompt_folds(pids, n_splits=5)
            p_grid = (0.0, 0.35, 0.80)
            r_grid = (0.04, 0.12, 0.30)
            q_grid = (1.0, 0.88)

            # Precompute eigendecomposition ONCE per (fold, p_wt) -> 15 eigh calls instead of 90!
            oof_dict = {
                (pw, rg, qs): np.zeros((len(seqs), C), dtype=np.float64)
                for pw in p_grid
                for rg in r_grid
                for qs in q_grid
            }

            for itr, iva in folds:
                X_f_tr = X_tr[itr].astype(np.float64)
                X_f_va = X_tr[iva].astype(np.float64)
                y_f = y_int[itr]
                p_f = pids[itr]

                act_c = np.where(X_f_tr.var(axis=0) > 1e-10)[0]
                Xa_tr = X_f_tr[:, act_c]
                mu_a = Xa_tr.mean(axis=0)
                isd_a = 1.0 / np.sqrt(np.maximum(Xa_tr.var(axis=0), 1e-10))
                Xs_tr = (Xa_tr - mu_a) * isd_a
                Xs_va = (X_f_va[:, act_c] - mu_a) * isd_a
                Nf, Df = Xs_tr.shape

                means_f = np.zeros((C, Df), dtype=np.float64)
                pri_f = np.zeros(C, dtype=np.float64)
                res_f = np.zeros_like(Xs_tr)
                for c in range(C):
                    mc = y_f == c
                    nc = int(np.sum(mc))
                    if nc > 0:
                        pri_f[c] = nc / float(Nf)
                        means_f[c] = Xs_tr[mc].mean(axis=0)
                        res_f[mc] = Xs_tr[mc] - means_f[c]

                cov_base, _ = self._ledoit_wolf_cov(res_f)
                uniq_pf, p_inv_f, p_cnt_f = np.unique(p_f, return_inverse=True, return_counts=True)
                valid_pf = p_cnt_f >= 2
                cov_pf = None
                if np.any(valid_pf):
                    ps = np.zeros((len(uniq_pf), Df), dtype=np.float64)
                    np.add.at(ps, p_inv_f, res_f)
                    pm = ps[valid_pf] / p_cnt_f[valid_pf][:, None]
                    wp = p_cnt_f[valid_pf].astype(np.float64)
                    cov_pf = (pm.T * wp[None, :]) @ pm / max(float(wp.sum()), 1.0)
                    cov_pf = 0.5 * (cov_pf + cov_pf.T)

                mu_bar_f = np.sum(pri_f[:, None] * means_f, axis=0, keepdims=True)
                M_cent_f = (means_f - mu_bar_f) * np.sqrt(np.maximum(pri_f, 1e-12))[:, None]
                r_f = min(self.canonical_dim, C - 1, Df)
                pri_safe = np.maximum(pri_f, 1e-12)

                for pw in p_grid:
                    cov_tot = cov_base.copy()
                    if pw > 0.0 and cov_pf is not None:
                        cov_tot = cov_tot + pw * cov_pf
                    tr_avg_f = float(np.trace(cov_tot)) / max(Df, 1)
                    ev_0, U_0 = eigh(cov_tot)

                    for rg in r_grid:
                        ev_r = np.maximum(ev_0 + rg * max(tr_avg_f, 1e-6) + 1e-7, 1e-9)
                        W_wh = U_0 * (1.0 / np.sqrt(ev_r))[None, :]
                        Mw = M_cent_f @ W_wh  # (C, Df)
                        GB = Mw @ Mw.T        # (C, C) exact dual Gram!
                        GB = 0.5 * (GB + GB.T)
                        ev_g, U_g = eigh(GB)
                        ord_g = np.argsort(ev_g)[::-1][:r_f]
                        ev_top = np.maximum(ev_g[ord_g], 1e-12)
                        V_b_top = (Mw.T @ U_g[:, ord_g]) / np.sqrt(ev_top)[None, :]
                        W_can = W_wh @ V_b_top

                        Z_tr_f = Xs_tr @ W_can
                        Z_va_f = Xs_va @ W_can

                        c_means = np.zeros((C, r_f), dtype=np.float64)
                        c_covs = []
                        pool_c = np.zeros((r_f, r_f), dtype=np.float64)
                        for c in range(C):
                            Zc = Z_tr_f[y_f == c]
                            if len(Zc) < 2:
                                c_covs.append(np.eye(r_f, dtype=np.float64))
                                continue
                            c_means[c] = Zc.mean(axis=0)
                            cc, _ = self._ledoit_wolf_cov(Zc - c_means[c])
                            c_covs.append(cc)
                            pool_c += pri_safe[c] * cc

                        for qs in q_grid:
                            sc_va = np.zeros((len(Z_va_f), C), dtype=np.float64)
                            for c in range(C):
                                Sc = (1.0 - qs) * c_covs[c] + qs * pool_c
                                Sc = 0.5 * (Sc + Sc.T)
                                Sc[np.diag_indices(r_f)] += 1e-5
                                _, ld = np.linalg.slogdet(Sc)
                                prec = np.linalg.inv(Sc)
                                d_va = Z_va_f - c_means[c]
                                q_va = np.einsum("ni,ij,nj->n", d_va, prec, d_va)
                                sc_va[:, c] = -0.5 * (q_va + float(ld)) + np.log(pri_safe[c])
                            oof_dict[(pw, rg, qs)][iva] = sc_va

            best_bal = -1.0
            best_cfg = (self.prompt_cov_weight, self.extra_ridge, self.qda_shrink)
            best_oof_scores = None
            for cfg, oof_sc in oof_dict.items():
                bal = float(balanced_accuracy_score(y_int, oof_sc.argmax(axis=1)))
                if bal > best_bal + 1e-7:
                    best_bal = bal
                    best_cfg = cfg
                    best_oof_scores = oof_sc

            self.prompt_cov_weight, self.extra_ridge, self.qda_shrink = best_cfg
            self._fit_from_features(X_tr, y_int, C, prompt_ids=pids)

            assert best_oof_scores is not None
            self.oof_raw_scores_ = best_oof_scores

            def _nll(log_tau: float) -> float:
                tau = float(np.exp(log_tau))
                p = _softmax_rows(best_oof_scores / tau)
                return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

            res = minimize_scalar(_nll, bounds=(-2.5, 3.0), method="bounded")
            self.temperature_ = float(np.exp(res.x))
            self.oof_probs_ = _softmax_rows(best_oof_scores / self.temperature_).astype(np.float32)
        else:
            pids_opt = None if prompt_ids is None else np.asarray(prompt_ids)
            self._fit_from_features(X_tr, y_int, C, prompt_ids=pids_opt)

        return self

    def transform_canonical(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        """Project passages into exact `17-D` Canonical Markov Coordinates `(N, 17)`."""
        X = self.extract_features(seqs_or_texts).astype(np.float64)
        Xs = (X[:, self.active_cols_] - self.sub_mean_) * self.sub_inv_std_
        return (Xs @ self.W_canonical_).astype(np.float32)

    def _raw_log_scores_from_X(self, X: np.ndarray) -> np.ndarray:
        X64 = np.asarray(X, dtype=np.float64)
        Xs = (X64[:, self.active_cols_] - self.sub_mean_) * self.sub_inv_std_
        Z = Xs @ self.W_canonical_  # (N, r)
        out = np.zeros((len(Z), self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            diff = Z - self.can_means_[c]
            quad = np.einsum("ni,ij,nj->n", diff, self.can_prec_[c], diff)
            out[:, c] = -0.5 * (quad + self.can_logdet_[c]) + np.log(self.priors_[c])
        return out

    def predict_log_proba(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        X = self.extract_features(seqs_or_texts)
        logits = self._raw_log_scores_from_X(X) / max(self.temperature_, 1e-4)
        m = np.max(logits, axis=-1, keepdims=True)
        return logits - (m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True)))

    def predict_proba(self, seqs_or_texts: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        return np.exp(self.predict_log_proba(seqs_or_texts)).astype(np.float32)

    def axis_summary(self, top_features: int = 5) -> List[Dict[str, Any]]:
        """Summarize the top `17` Canonical Markov Axes by Fisher eigenvalue & top transition loadings."""
        active_names = [self.feature_names_[idx] for idx in self.active_cols_]
        out = []
        for k in range(self.r_dim_):
            w = self.W_canonical_[:, k]
            top_idx = np.argsort(np.abs(w))[::-1][:top_features]
            out.append(
                {
                    "axis": k + 1,
                    "fisher_eigenvalue": float(self.canonical_eigenvalues_[k]),
                    "top_loadings": [(active_names[j], float(w[j])) for j in top_idx],
                }
            )
        return out


# ---------------------------------------------------------------------------
# 4. Monolithic Unified Markov + Single-Scalar Generative Bayes Fusion
# ---------------------------------------------------------------------------


class UnifiedStructuralMarkovClassifier:
    """
    Monolithic Analytical Combination of Interpolated 1st+2nd-Order Generative Structural
    Markov Log-Posteriors and `17-D` Canonical Markov LDA Log-Posteriors (ZERO MoE routing!):
        log P_markov(c | s_{1:T}) propto (1 - w_gen) * log P_canonical_lda(c | s_{1:T})
                                         + w_gen * log P_gen_interp2(c | s_{1:T})
    Single scalar `w_gen in [0, 1]` + temperature `tau > 0` fit strictly on 5-fold prompt-CV OOF.
    """

    def __init__(self) -> None:
        self.automaton = TopicBlindStructuralAutomaton()
        self.gen_ord1 = GenerativeStructuralMarkovClassifier(order2_weight=0.0, kappa1=18.0, length_alpha=0.75)
        self.gen_ord2 = GenerativeStructuralMarkovClassifier(
            order2_weight=0.22, kappa1=18.0, kappa2=32.0, length_alpha=0.75
        )
        self.canonical_lda = CanonicalMarkovLDA(canonical_dim=17)
        self.w_gen_: float = 0.35
        self.temperature_: float = 1.0

    def fit(
        self,
        texts_or_seqs: Sequence[Union[str, np.ndarray]],
        y: Sequence[Any],
        classes: Sequence[Any],
        prompt_ids: Sequence[Any],
        tune_lda_via_cv: bool = True,
    ) -> "UnifiedStructuralMarkovClassifier":
        if len(texts_or_seqs) > 0 and isinstance(texts_or_seqs[0], (str, bytes)):
            seqs = self.automaton.encode_batch([str(t) for t in texts_or_seqs])
        else:
            seqs = [np.asarray(s, dtype=np.int64) for s in texts_or_seqs]

        self.classes_ = np.asarray(classes, dtype=object)
        c2i = {str(c): idx for idx, c in enumerate(self.classes_)}
        y_int = np.array([c2i[str(val)] for val in y], dtype=np.int64)
        pids = np.asarray(prompt_ids)

        self.gen_ord1.fit(seqs, y_int, classes=self.classes_, prompt_ids=pids, calibrate_temperature=True)
        self.gen_ord2.fit(seqs, y_int, classes=self.classes_, prompt_ids=pids, calibrate_temperature=True)
        self.canonical_lda.fit(seqs, y_int, classes=self.classes_, prompt_ids=pids, tune_via_cv=tune_lda_via_cv)

        if not hasattr(self.canonical_lda, "oof_probs_"):
            folds = inner_prompt_folds(pids, n_splits=5)
            X_all = self.canonical_lda.extract_features(seqs)
            oof_sc = np.zeros((len(seqs), len(self.classes_)), dtype=np.float64)
            for itr, iva in folds:
                sub_l = CanonicalMarkovLDA(
                    n_states=self.canonical_lda.n_states,
                    prompt_cov_weight=self.canonical_lda.prompt_cov_weight,
                    extra_ridge=self.canonical_lda.extra_ridge,
                    qda_shrink=self.canonical_lda.qda_shrink,
                    canonical_dim=self.canonical_lda.canonical_dim,
                )
                sub_l.n_classes_ = len(self.classes_)
                sub_l._fit_from_features(X_all[itr], y_int[itr], len(self.classes_), prompt_ids=pids[itr])
                oof_sc[iva] = sub_l._raw_log_scores_from_X(X_all[iva])
            self.canonical_lda.oof_probs_ = _softmax_rows(oof_sc).astype(np.float32)

        lp_lda = np.log(np.clip(self.canonical_lda.oof_probs_.astype(np.float64), 1e-12, 1.0))
        lp_gen = np.log(np.clip(self.gen_ord2.oof_probs_.astype(np.float64), 1e-12, 1.0))

        best_score = -1.0
        best_w = 0.30
        for w in np.linspace(0.0, 1.0, 41):
            comb = (1.0 - w) * lp_lda + w * lp_gen
            bal = float(balanced_accuracy_score(y_int, comb.argmax(axis=1)))
            # Tie-break gently by negative log-likelihood
            p_tmp = _softmax_rows(comb)
            nll = float(-np.mean(np.log(np.clip(p_tmp[np.arange(len(y_int)), y_int], 1e-12, 1.0))))
            key = bal - 0.005 * nll
            if key > best_score:
                best_score = key
                best_w = float(w)

        self.w_gen_ = best_w
        oof_comb = (1.0 - self.w_gen_) * lp_lda + self.w_gen_ * lp_gen

        def _nll_t(log_tau: float) -> float:
            tau = float(np.exp(log_tau))
            p = _softmax_rows(oof_comb / tau)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_int)), y_int], 1e-12, 1.0))))

        res = minimize_scalar(_nll_t, bounds=(-2.0, 2.0), method="bounded")
        self.temperature_ = float(np.exp(res.x))

        # Exact balanced-marginal dual intercept fit strictly on training OOF
        C = len(self.classes_)
        scaled_oof = oof_comb / self.temperature_
        b_u = np.zeros(C, dtype=np.float64)
        t_marg = np.full(C, 1.0 / C, dtype=np.float64)
        for _ in range(30):
            p_cur = _softmax_rows(scaled_oof + b_u[None, :])
            m_cur = np.maximum(p_cur.mean(axis=0), 1e-12)
            b_u += 0.75 * (np.log(t_marg) - np.log(m_cur))
            b_u -= b_u.mean()
        self.class_bias_ = b_u
        self.oof_probs_ = _softmax_rows(scaled_oof + self.class_bias_[None, :]).astype(np.float32)
        return self

    def predict_log_proba(self, texts_or_seqs: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        if len(texts_or_seqs) > 0 and isinstance(texts_or_seqs[0], (str, bytes)):
            seqs = self.automaton.encode_batch([str(t) for t in texts_or_seqs])
        else:
            seqs = [np.asarray(s, dtype=np.int64) for s in texts_or_seqs]
        lp_lda = self.canonical_lda.predict_log_proba(seqs)
        lp_gen = self.gen_ord2.predict_log_proba(seqs)
        bias = getattr(self, "class_bias_", np.zeros(len(self.classes_), dtype=np.float64))
        logits = ((1.0 - self.w_gen_) * lp_lda + self.w_gen_ * lp_gen) / max(self.temperature_, 1e-4) + bias[None, :]
        m = np.max(logits, axis=-1, keepdims=True)
        return logits - (m + np.log(np.sum(np.exp(logits - m), axis=-1, keepdims=True)))

    def predict_proba(self, texts_or_seqs: Sequence[Union[str, np.ndarray]]) -> np.ndarray:
        return np.exp(self.predict_log_proba(texts_or_seqs)).astype(np.float32)


class SingleScalarGenerativeBayesFuser:
    """
    Single-Scalar Generative Bayes Fusion (ZERO MoE gating!):
        log P_fused(c | x) = log P_hidden(c | x) + gamma * log P_markov(c | x) - log Z(x)

    Tunes the ONE scalar `gamma >= 0` strictly via 5-fold prompt-grouped CV on `tr55`
    (or prompt-grouped CV on `va25` when `oof_tr` is unavailable for an external pool cache),
    NEVER touching `te20`!
    """

    def __init__(self, eps: float = 1e-9) -> None:
        self.eps = float(eps)
        self.gamma_: float = 0.0
        self.gamma_grid_: np.ndarray = np.linspace(0.0, 1.25, 101)
        self.cv_bal_acc_curve_: np.ndarray = np.zeros(101, dtype=np.float64)
        self.cv_nll_curve_: np.ndarray = np.zeros(101, dtype=np.float64)

    def combine(self, probs_hidden: np.ndarray, probs_markov: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        g = self.gamma_ if gamma is None else float(gamma)
        lp_h = np.log(np.clip(np.asarray(probs_hidden, dtype=np.float64), self.eps, 1.0))
        lp_m = np.log(np.clip(np.asarray(probs_markov, dtype=np.float64), self.eps, 1.0))
        return _softmax_rows(lp_h + g * lp_m).astype(np.float32)

    def fit_prompt_cv(
        self,
        probs_hidden: np.ndarray,
        probs_markov: np.ndarray,
        y_true: Sequence[Any],
        classes: Sequence[Any],
        prompt_ids: Sequence[Any],
        gamma_grid: Optional[np.ndarray] = None,
    ) -> "SingleScalarGenerativeBayesFuser":
        """
        Tune single scalar `gamma >= 0` strictly via 5-fold prompt-grouped CV.
        Evaluates out-of-fold prompt-disjoint balanced accuracy & NLL across `gamma_grid`.
        """
        cls_arr = np.asarray(classes, dtype=object)
        c2i = {str(c): idx for idx, c in enumerate(cls_arr)}
        y_int = np.array([c2i[str(v)] for v in y_true], dtype=np.int64)
        pids = np.asarray(prompt_ids)

        grid = np.linspace(0.0, 1.25, 101) if gamma_grid is None else np.asarray(gamma_grid, dtype=np.float64)
        self.gamma_grid_ = grid

        lp_h = np.log(np.clip(np.asarray(probs_hidden, dtype=np.float64), self.eps, 1.0))
        lp_m = np.log(np.clip(np.asarray(probs_markov, dtype=np.float64), self.eps, 1.0))

        gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
        folds = list(gkf.split(lp_h, y_int, groups=pids))

        # Full grid curve on all provided CV rows (exact since single global scalar has no per-row fit)
        bal_curve = np.zeros(len(grid), dtype=np.float64)
        nll_curve = np.zeros(len(grid), dtype=np.float64)
        for gi, g in enumerate(grid):
            pf = _softmax_rows(lp_h + g * lp_m)
            bal_curve[gi] = float(balanced_accuracy_score(y_int, pf.argmax(axis=1)))
            nll_curve[gi] = float(-np.mean(np.log(np.clip(pf[np.arange(len(y_int)), y_int], 1e-12, 1.0))))
        self.cv_bal_acc_curve_ = bal_curve
        self.cv_nll_curve_ = nll_curve

        # Out-of-fold selection: select gamma_f on 4 prompt folds, evaluate on held-out 5th fold,
        # and choose the mean fold-selected gamma (strictly leak-free even on va25!)
        fold_gammas = []
        oof_fused = np.zeros_like(lp_h)
        for itr, iva in folds:
            best_k = 0
            best_obj = -1e9
            for gi in range(len(grid)):
                p_tr = _softmax_rows(lp_h[itr] + grid[gi] * lp_m[itr])
                b_tr = float(balanced_accuracy_score(y_int[itr], p_tr.argmax(axis=1)))
                nll_tr = float(-np.mean(np.log(np.clip(p_tr[np.arange(len(itr)), y_int[itr]], 1e-12, 1.0))))
                obj = b_tr - 0.015 * nll_tr
                if obj > best_obj:
                    best_obj = obj
                    best_k = gi
            g_fold = float(grid[best_k])
            fold_gammas.append(g_fold)
            oof_fused[iva] = _softmax_rows(lp_h[iva] + g_fold * lp_m[iva])

        self.gamma_ = float(np.mean(fold_gammas))
        self.fold_gammas_ = [float(x) for x in fold_gammas]
        self.oof_fused_probs_ = oof_fused.astype(np.float32)
        self.oof_metrics_ = score_predictions([str(v) for v in y_true], self.oof_fused_probs_, cls_arr)
        return self
