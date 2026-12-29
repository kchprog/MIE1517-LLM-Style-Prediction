"""
Stage F — 270,528-Passage Raw-Text Conditional Structural-Choice, 64-Event Overdispersed Multinomial-Poisson,
Opening/Body/Closing 58-State Hierarchical-Dirichlet Markov (`~45M` Transitions), & Topic-Masked Character `(2, 5)`
Within-Prompt Sparse CG Ridge (`scripts/colab_stage_f_270k_structural_fingerprint.py`).

Implements Codex Breakthrough 2 (`Track A` strict zero-leakage):
  - Fits ALL vocabularies, Poisson log-rates `beta_{c, f}`, overdispersion weights `w_f`, 58-state Opening/Body/Closing
    transition matrices `P_c^{(w)}(b | a)`, and 32,768-D topic-masked sparse within-prompt `18`-way + `36`-pair
    sibling hyperplanes EXCLUSIVELY on `/content/vox_full_cache/pool_full_index.parquet` (`270,528` zero-overlap
    Open Pool passages) + `tr55` (`1,457` training passages, via 5-fold prompt-disjoint OOF).
  - ZERO `va25` or `te20` labels or distributions touch any parameter or normalizer!
  - Pure CPU execution (`multiprocessing` + `scipy.sparse.linalg.cg`, `< 120s` total on Colab High-Mem CPU).
"""
from __future__ import annotations

from collections import defaultdict
import glob
import json
from multiprocessing import Pool, cpu_count
import os
import re
import sys
import tarfile
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import cg
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold


if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES, mask_topic_preserve_syntax_and_typography
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.structural_markov_fingerprint import N_STRUCTURAL_STATES, TopicBlindStructuralAutomaton


EVENT_NAMES_64: Tuple[str, ...] = (
    # 0..10: Typography, Quotes & Dashes
    "curly_apos", "straight_apos", "curly_dquote", "straight_dquote",
    "em_dash_uni", "double_hyphen", "spaced_en_dash", "spaced_hyphen",
    "intra_word_hyphen", "ellipsis_uni", "ellipsis_3dot",
    # 11..20: Clause Punctuation
    "semicolon", "colon_inline", "colon_eol", "comma", "period",
    "question", "exclaim", "paren_open", "bracket_open", "slash_sep",
    # 21..36: Markdown & Layout Structure
    "double_newline", "single_newline", "bullet_dash", "bullet_star", "bullet_dot",
    "numbered_dot", "numbered_paren", "bold_span", "italic_star", "bold_colon_lead",
    "header_h12", "header_h34", "code_fence", "inline_backtick", "blockquote_bar", "horiz_rule",
    # 37..44: Opening / Closing & Paragraph Framing
    "starts_affirm", "starts_hdr_or_bold", "starts_list", "ends_summary_pivot",
    "ends_q_or_excl", "ends_list_line", "short_para_1sent", "long_para_4sent",
    # 45..63: Clitics, Discourse Pivots & Grammatical Framing
    "clitic_nt", "clitic_re_ve_ll", "clitic_s_m_d",
    "sinit_however", "sinit_moreover_further", "sinit_therefore_thus", "sinit_additionally",
    "sinit_for_example", "sinit_summary_overall", "sinit_ordinal", "inline_however",
    "hedge_may_might_could", "certain_clearly_indeed", "pron_1p_i_we", "pron_2p_you",
    "passive_aux_by", "correl_not_only", "exemplar_such_as_eg", "allcaps_acronym",
)

_RE_INTRA_HYPH = re.compile(r"[A-Za-z]-[A-Za-z]")
_RE_COL_EOL = re.compile(r":\s*(?:\n|$)")
_RE_SLASH = re.compile(r"[A-Za-z]+/[A-Za-z]+")
_RE_DBL_NL = re.compile(r"\n\s*\n")
_RE_BUL_DASH = re.compile(r"(?m)^\s*-\s+")
_RE_BUL_STAR = re.compile(r"(?m)^\s*\*\s+")
_RE_BUL_DOT = re.compile(r"(?m)^\s*•\s+")
_RE_NUM_DOT = re.compile(r"(?m)^\s*\d+\.\s+")
_RE_NUM_PAR = re.compile(r"(?m)^\s*\d+\)\s+")
_RE_BOLD = re.compile(r"\*\*[^*\n]{1,80}\*\*")
_RE_BOLD_COL = re.compile(r"\*\*[^*\n]{1,60}:\*\*|\*\*[^*\n]{1,60}\*\*:")
_RE_H12 = re.compile(r"(?m)^\s*#{1,2}\s+")
_RE_H34 = re.compile(r"(?m)^\s*#{3,6}\s+")
_RE_FENCE = re.compile(r"```")
_RE_BQUOTE = re.compile(r"(?m)^\s*>\s+")
_RE_HR = re.compile(r"(?m)^\s*(?:---|___|\*\*\*)\s*$")
_RE_ST_AFF = re.compile(r"^\s*(?:Certainly|Sure|Of course|Absolutely|Here(?:'s|\u2019s| is| are)|Yes\b|No\b)", re.I)
_RE_ST_HDR = re.compile(r"^\s*(?:#{1,6}\s+|\*\*)")
_RE_ST_LST = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_RE_END_SUM = re.compile(r"(?:In summary|Overall|Ultimately|In short|To summarize|In conclusion)[^.!?]{0,180}[.!?]\s*$", re.I)
_RE_NT = re.compile(r"(?i)\b[a-z]+n['\u2019]t\b")
_RE_REVELL = re.compile(r"(?i)\b[a-z]+['\u2019](?:re|ve|ll)\b")
_RE_SMD = re.compile(r"(?i)\b[a-z]+['\u2019](?:s|m|d)\b")
_RE_SI_HOW = re.compile(r"(?:^|[.!?]\s+|\n\s*)However\s*,")
_RE_SI_MOR = re.compile(r"(?:^|[.!?]\s+|\n\s*)(?:Moreover|Furthermore)\s*,")
_RE_SI_THE = re.compile(r"(?:^|[.!?]\s+|\n\s*)(?:Therefore|Thus|Consequently|Hence)\s*,")
_RE_SI_ADD = re.compile(r"(?:^|[.!?]\s+|\n\s*)Additionally\s*,")
_RE_SI_EX = re.compile(r"(?:^|[.!?]\s+|\n\s*)(?:For example|For instance)\s*,")
_RE_SI_SUM = re.compile(r"(?:^|[.!?]\s+|\n\s*)(?:Overall|In summary|Ultimately|In short|In conclusion)\s*,")
_RE_SI_ORD = re.compile(r"(?:^|[.!?]\s+|\n\s*)(?:First|Second|Third|Finally|Lastly)\b")
_RE_IN_HOW = re.compile(r"[,;]\s*however\s*,", re.I)
_RE_HEDGE = re.compile(r"(?i)\b(?:may|might|could|perhaps|arguably|potentially|typically|generally)\b")
_RE_CERT = re.compile(r"(?i)\b(?:clearly|indeed|certainly|undoubtedly|notably|crucially|importantly)\b")
_RE_P1 = re.compile(r"\b(?:I|we|our|us|my)\b")
_RE_P2 = re.compile(r"(?i)\b(?:you|your|yours)\b")
_RE_PASS = re.compile(r"(?i)\b(?:is|are|was|were|be|been|being)\s+[a-z]+ed\s+by\b")
_RE_NOTONLY = re.compile(r"(?i)\bnot\s+only\b")
_RE_SUCHAS = re.compile(r"(?i)\b(?:such\s+as|e\.g\.|i\.e\.)")
_RE_CAPS = re.compile(r"\b[A-Z]{2,6}\b")

_AUTO: TopicBlindStructuralAutomaton | None = None


def _worker_init() -> None:
    global _AUTO
    _AUTO = TopicBlindStructuralAutomaton()


def _process_text_chunk(texts_chunk: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[np.ndarray]]:
    """
    Worker extracting for each passage in `texts_chunk`:
      1. `K_64`: `(M, 64)` non-negative structural event counts (`float32`)
      2. `E_64`: `(M, 64)` matching opportunity exposures (`float32`)
      3. `C_16`: `(M, 16)` continuous verbosity, sentence/paragraph cadence & compression features (`float32`)
      4. `masked`: `List[str]` topic-masked character/closed-class strings
      5. `states`: `List[np.ndarray]` uint8 58-state sequence
    """
    global _AUTO
    if _AUTO is None:
        _AUTO = TopicBlindStructuralAutomaton()
    m = len(texts_chunk)
    K = np.zeros((m, 64), dtype=np.float32)
    E = np.ones((m, 64), dtype=np.float32)
    Cad = np.zeros((m, 16), dtype=np.float32)
    masked: List[str] = []
    states: List[np.ndarray] = []

    for i, raw in enumerate(texts_chunk):
        s = str(raw)
        st_str = s.strip()
        w_cnt = max(float(len(st_str.split())), 5.0)
        dbl_nl = len(_RE_DBL_NL.findall(s))
        tot_nl = s.count("\n")
        sng_nl = max(tot_nl - 2 * dbl_nl, 0)
        ell_3 = s.count("...")
        ell_u = s.count("\u2026")
        prd = max(s.count(".") - 3 * ell_3, 0)
        qst = s.count("?")
        exc = s.count("!")
        sent_cnt = max(float(prd + qst + exc), 1.0)
        para_cnt = max(float(dbl_nl + 1), 1.0)
        line_cnt = max(float(tot_nl + 1), 1.0)
        bold_n = len(_RE_BOLD.findall(s))
        fence_n = len(_RE_FENCE.findall(s))
        col_eol = len(_RE_COL_EOL.findall(s))

        K[i, 0] = s.count("\u2019") + s.count("\u2018")
        K[i, 1] = s.count("'")
        K[i, 2] = s.count("\u201c") + s.count("\u201d")
        K[i, 3] = s.count('"')
        K[i, 4] = s.count("\u2014")
        K[i, 5] = s.count("--")
        K[i, 6] = s.count("\u2013")
        K[i, 7] = s.count(" - ")
        K[i, 8] = len(_RE_INTRA_HYPH.findall(s))
        K[i, 9] = ell_u
        K[i, 10] = ell_3

        K[i, 11] = s.count(";")
        K[i, 12] = max(s.count(":") - col_eol, 0)
        K[i, 13] = col_eol
        K[i, 14] = s.count(",")
        K[i, 15] = prd
        K[i, 16] = qst
        K[i, 17] = exc
        K[i, 18] = s.count("(")
        K[i, 19] = s.count("[")
        K[i, 20] = len(_RE_SLASH.findall(s))

        K[i, 21] = dbl_nl
        K[i, 22] = sng_nl
        K[i, 23] = len(_RE_BUL_DASH.findall(s))
        K[i, 24] = len(_RE_BUL_STAR.findall(s))
        K[i, 25] = len(_RE_BUL_DOT.findall(s))
        K[i, 26] = len(_RE_NUM_DOT.findall(s))
        K[i, 27] = len(_RE_NUM_PAR.findall(s))
        K[i, 28] = bold_n
        K[i, 29] = max(s.count("*") - 4 * bold_n - K[i, 24], 0)
        K[i, 30] = len(_RE_BOLD_COL.findall(s))
        K[i, 31] = len(_RE_H12.findall(s))
        K[i, 32] = len(_RE_H34.findall(s))
        K[i, 33] = fence_n // 2
        K[i, 34] = max(s.count("`") - 3 * fence_n, 0) // 2
        K[i, 35] = len(_RE_BQUOTE.findall(s))
        K[i, 36] = len(_RE_HR.findall(s))

        paras = [p.strip() for p in _RE_DBL_NL.split(st_str) if p.strip()]
        p1_s = sum(1 for p in paras if (p.count(".") + p.count("?") + p.count("!")) <= 1 and len(p.split()) >= 6)
        p4_s = sum(1 for p in paras if (p.count(".") + p.count("?") + p.count("!")) >= 4)
        last_ln = st_str.splitlines()[-1].strip() if st_str else ""

        K[i, 37] = 1.0 if _RE_ST_AFF.search(st_str) else 0.0
        K[i, 38] = 1.0 if _RE_ST_HDR.search(st_str) else 0.0
        K[i, 39] = 1.0 if _RE_ST_LST.search(st_str) else 0.0
        K[i, 40] = 1.0 if _RE_END_SUM.search(st_str) else 0.0
        K[i, 41] = 1.0 if (st_str.endswith("?") or st_str.endswith("!")) else 0.0
        K[i, 42] = 1.0 if bool(_RE_ST_LST.search(last_ln)) else 0.0
        K[i, 43] = float(p1_s)
        K[i, 44] = float(p4_s)

        K[i, 45] = len(_RE_NT.findall(s))
        K[i, 46] = len(_RE_REVELL.findall(s))
        K[i, 47] = len(_RE_SMD.findall(s))
        K[i, 48] = len(_RE_SI_HOW.findall(s))
        K[i, 49] = len(_RE_SI_MOR.findall(s))
        K[i, 50] = len(_RE_SI_THE.findall(s))
        K[i, 51] = len(_RE_SI_ADD.findall(s))
        K[i, 52] = len(_RE_SI_EX.findall(s))
        K[i, 53] = len(_RE_SI_SUM.findall(s))
        K[i, 54] = len(_RE_SI_ORD.findall(s))
        K[i, 55] = len(_RE_IN_HOW.findall(s))
        K[i, 56] = len(_RE_HEDGE.findall(s))
        K[i, 57] = len(_RE_CERT.findall(s))
        K[i, 58] = len(_RE_P1.findall(s))
        K[i, 59] = len(_RE_P2.findall(s))
        K[i, 60] = len(_RE_PASS.findall(s))
        K[i, 61] = len(_RE_NOTONLY.findall(s))
        K[i, 62] = len(_RE_SUCHAS.findall(s))
        K[i, 63] = len(_RE_CAPS.findall(s))

        # Opportunity exposures matched to event domain (Codex Sec 2.2)!
        E[i, 0:21] = w_cnt / 50.0
        E[i, 21:37] = np.maximum(w_cnt / 50.0, line_cnt / 4.0)
        E[i, 37:43] = 1.0  # binary passage-boundary framing opportunities!
        E[i, 43:45] = para_cnt
        E[i, 45:48] = w_cnt / 50.0
        E[i, 48:55] = sent_cnt / 4.0
        E[i, 55:64] = w_cnt / 50.0

        # 16-D Continuous Within-Prompt Verbosity, Cadence & Compression Vector (Codex Sec 2.1)!
        words_raw = st_str.split()
        c_len = max(float(len(st_str)), 1.0)
        sents_rough = [seg.strip() for seg in re.split(r"[.!?]+(?:\s+|$)", st_str) if seg.strip()]
        slens = np.array([max(len(sg.split()), 1) for sg in sents_rough], dtype=np.float64) if sents_rough else np.array([w_cnt])
        s_mean = float(np.mean(slens))
        s_std = float(np.std(slens)) if len(slens) >= 2 else 0.0
        w_lens = np.array([len(w) for w in words_raw], dtype=np.float64) if words_raw else np.array([4.0])
        Cad[i, 0] = np.log(w_cnt)
        Cad[i, 1] = np.log(c_len)
        Cad[i, 2] = c_len / w_cnt
        Cad[i, 3] = float(np.mean(w_lens))
        Cad[i, 4] = float(np.std(w_lens))
        Cad[i, 5] = float(np.mean(w_lens >= 8.0))
        Cad[i, 6] = np.log(sent_cnt)
        Cad[i, 7] = np.log(max(s_mean, 1.0))
        Cad[i, 8] = s_std / max(s_mean, 1.0)
        Cad[i, 9] = np.log(float(slens[0]))
        Cad[i, 10] = np.log(float(slens[-1]))
        Cad[i, 11] = np.log(float(slens[0]) / max(float(slens[-1]), 1.0))
        Cad[i, 12] = np.log(para_cnt)
        Cad[i, 13] = np.log(w_cnt / para_cnt)
        Cad[i, 14] = float(s.count(" ") + s.count("\n")) / c_len
        Cad[i, 15] = float(K[i, 14] + K[i, 11] + K[i, 12] + K[i, 4] + K[i, 5] + K[i, 7]) / sent_cnt

        masked.append(mask_topic_preserve_syntax_and_typography(s))
        seq, _ = _AUTO.encode_with_spans(s)
        states.append(seq.astype(np.uint8))

    return K, E, Cad, masked, states


def get_complete_36_pairs() -> List[Tuple[int, int]]:
    s = set()
    for cl in DEFAULT_SIBLING_CLADES.values():
        for u in range(len(cl)):
            for v in range(u + 1, len(cl)):
                s.add((min(cl[u], cl[v]), max(cl[u], cl[v])))
    for extra in ((0, 1), (0, 2), (0, 4), (4, 9), (4, 10), (2, 9), (13, 17), (11, 17)):
        s.add((min(extra), max(extra)))
    return sorted(s)


def fit_overdispersed_profile_poisson(
    K: np.ndarray, E: np.ndarray, y: np.ndarray, p_inv: np.ndarray, n_p: int, n_cls: int = 18, prior_kappa: float = 15.0
) -> Tuple[np.ndarray, np.ndarray]:
    F = K.shape[1]
    p_tot_K = np.zeros((n_p, F), dtype=np.float64)
    np.add.at(p_tot_K, p_inv, K)
    c_tot_K = np.zeros((n_cls, F), dtype=np.float64)
    np.add.at(c_tot_K, y, K)

    exp_beta = np.ones((n_cls, F), dtype=np.float64)
    lam_p = np.zeros((n_p, F), dtype=np.float64)
    for _ in range(10):
        row_rate = E * exp_beta[y]
        p_den = np.zeros((n_p, F), dtype=np.float64)
        np.add.at(p_den, p_inv, row_rate)
        lam_p = p_tot_K / np.maximum(p_den, 1e-12)
        exp_c = np.zeros((n_cls, F), dtype=np.float64)
        np.add.at(exp_c, y, E * lam_p[p_inv])
        exp_beta = (prior_kappa + c_tot_K) / np.maximum(prior_kappa + exp_c, 1e-12)
        b_tmp = np.log(np.maximum(exp_beta, 1e-8))
        b_tmp -= np.mean(b_tmp, axis=0, keepdims=True)
        exp_beta = np.exp(np.clip(b_tmp, -2.8, 2.8))

    beta = np.log(np.maximum(exp_beta, 1e-8))
    beta -= np.mean(beta, axis=0, keepdims=True)
    # Estimate within-prompt Pearson overdispersion phi_f on active prompts (`p_tot_K > 0`)!
    mu_hat = E * lam_p[p_inv] * np.exp(beta[y])
    active = mu_hat >= 0.05
    pearson_ratio = np.ones(F, dtype=np.float64)
    for f in range(F):
        af = active[:, f]
        if int(np.sum(af)) >= 200:
            r2 = ((K[af, f] - mu_hat[af, f]) ** 2) / np.maximum(mu_hat[af, f], 0.05)
            pearson_ratio[f] = float(np.clip(np.mean(np.minimum(r2, 25.0)), 1.0, 12.0))
    w_overdisp = 1.0 / np.sqrt(pearson_ratio)
    return beta.astype(np.float32), w_overdisp.astype(np.float32)


def fit_and_score_3window_markov(
    states_fit: Sequence[np.ndarray],
    y_fit: np.ndarray,
    states_eval: Sequence[np.ndarray],
    n_cls: int = 18,
    alpha_dir: float = 25.0,
) -> np.ndarray:
    """
    Fits 3 distinct 58x58 Hierarchical-Dirichlet Markov models (`open` first 24 transitions,
    `body` middle transitions, `close` last 20 transitions) + `full` on `states_fit`, and returns
    `(len(states_eval), 4 * n_cls)` variance-normalized log-likelihood ratio features!
    """
    S = N_STRUCTURAL_STATES
    counts = np.zeros((4, n_cls, S * S), dtype=np.float64)
    for seq, yc in zip(states_fit, y_fit):
        L = len(seq)
        if L < 2:
            continue
        idx_tr = seq[:-1].astype(np.int32) * S + seq[1:].astype(np.int32)
        n_tr = len(idx_tr)
        np.add.at(counts[0, int(yc)], idx_tr, 1.0)
        np.add.at(counts[1, int(yc)], idx_tr[: min(24, n_tr)], 1.0)
        if n_tr > 28:
            np.add.at(counts[2, int(yc)], idx_tr[24 : max(24, n_tr - 18)], 1.0)
        np.add.at(counts[3, int(yc)], idx_tr[max(0, n_tr - 20) :], 1.0)

    llr_tables = np.zeros((4, n_cls, S * S), dtype=np.float32)
    for w in range(4):
        C_w = counts[w].reshape(n_cls, S, S)
        P_pool = np.sum(C_w, axis=0) + 0.5  # (S, S)
        P_pool /= np.sum(P_pool, axis=1, keepdims=True)
        for c in range(n_cls):
            num = C_w[c] + alpha_dir * P_pool
            den = np.sum(C_w[c], axis=1, keepdims=True) + alpha_dir
            P_c = num / np.maximum(den, 1e-12)
            llr = np.log(np.maximum(P_c, 1e-9)) - np.log(np.maximum(P_pool, 1e-9))
            llr -= np.mean(llr, axis=0, keepdims=True) * 0.0  # keep exact conditional LLR!
            llr_tables[w, c] = llr.reshape(-1).astype(np.float32)
    # Center across classes per transition cell so common difficulty cancels
    llr_tables -= np.mean(llr_tables, axis=1, keepdims=True)

    M = len(states_eval)
    out = np.zeros((M, 4 * n_cls), dtype=np.float32)
    for i, seq in enumerate(states_eval):
        L = len(seq)
        if L < 2:
            continue
        idx_tr = seq[:-1].astype(np.int32) * S + seq[1:].astype(np.int32)
        n_tr = len(idx_tr)
        slices = (
            idx_tr,
            idx_tr[: min(24, n_tr)],
            idx_tr[24 : max(24, n_tr - 18)] if n_tr > 28 else idx_tr,
            idx_tr[max(0, n_tr - 20) :],
        )
        for w, sl in enumerate(slices):
            if len(sl) == 0:
                continue
            vals = llr_tables[w][:, sl]  # (C, len(sl))
            out[i, w * n_cls : (w + 1) * n_cls] = np.sum(vals, axis=1) / np.sqrt(float(len(sl)) + 2.0)
    return out


def main() -> None:
    t0 = time.time()
    out_dir = "/content/vox_full_results"
    os.makedirs(out_dir, exist_ok=True)
    train_csv = "/content/train.csv" if os.path.exists("/content/train.csv") else "/content/NameThatLLM/train.csv"
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    C = len(classes)

    pool_pq = "/content/vox_full_cache/pool_full_index.parquet"
    pool_df = pd.read_parquet(pool_pq, columns=["text", "model", "prompt_canon"])
    pool_df = pool_df[pool_df["model"].isin(set(c2i.keys()))].reset_index(drop=True)
    print(f"[Stage F] Loaded {len(pool_df):,} zero-overlap Open Pool texts + {len(comp_df):,} comp texts", flush=True)

    n_workers = max(1, min(cpu_count(), 8))
    all_pool_texts = pool_df["text"].astype(str).tolist()
    comp_texts = comp_df["text"].astype(str).tolist()

    chunk_sz = 12000
    pool_chunks = [all_pool_texts[i : i + chunk_sz] for i in range(0, len(all_pool_texts), chunk_sz)]
    with Pool(processes=n_workers, initializer=_worker_init) as mp:
        res_pool = mp.map(_process_text_chunk, pool_chunks)
        res_comp = [_process_text_chunk(comp_texts)]

    K_pool = np.vstack([r[0] for r in res_pool])
    E_pool = np.vstack([r[1] for r in res_pool])
    Cad_pool = np.vstack([r[2] for r in res_pool])
    masked_pool = [s for r in res_pool for s in r[3]]
    states_pool = [st for r in res_pool for st in r[4]]

    K_comp, E_comp, Cad_comp, masked_comp, states_comp = res_comp[0]
    del res_pool, res_comp, all_pool_texts
    print(f"[Stage F] Extracted 64-count + 58-state + masked texts on 273k passages in {time.time()-t0:.1f}s!", flush=True)

    y_pool = np.array([c2i[str(m)] for m in pool_df["model"]], dtype=np.int64)
    p_pool_raw = pool_df["prompt_canon"].astype(str).to_numpy()
    _, p_inv_all, p_cnt_all = np.unique(p_pool_raw, return_inverse=True, return_counts=True)
    multi_m = p_cnt_all[p_inv_all] >= 2
    idx_m = np.where(multi_m)[0]
    _, p_inv_m = np.unique(p_inv_all[idx_m], return_inverse=True)
    n_pm = int(p_inv_m.max()) + 1

    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = comp_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    # 1. Overdispersed Profile-Poisson on 255k Open Pool + tr55 (0 va25/te20 touch!)
    _, p_tr_inv = np.unique(p_tr, return_inverse=True)
    K_fit_p = np.vstack([K_pool[idx_m], K_comp[tr_idx]])
    E_fit_p = np.vstack([E_pool[idx_m], E_comp[tr_idx]])
    y_fit_p = np.concatenate([y_pool[idx_m], y_tr])
    pinv_fit_p = np.concatenate([p_inv_m, p_tr_inv + n_pm])
    beta_pois, w_overdisp = fit_overdispersed_profile_poisson(
        K_fit_p, E_fit_p, y_fit_p, pinv_fit_p, int(pinv_fit_p.max()) + 1, n_cls=C
    )

    # 5-fold OOF Poisson on tr55 (shrunk toward 255k pool prior!)
    gkf = GroupKFold(n_splits=5)
    oof_pois_tr = np.zeros((len(tr_idx), C), dtype=np.float32)
    for itr, iva in gkf.split(tr_idx, y_tr, groups=p_tr):
        _, pi_sub = np.unique(p_tr[itr], return_inverse=True)
        Kf = np.vstack([K_pool[idx_m], K_comp[tr_idx[itr]]])
        Ef = np.vstack([E_pool[idx_m], E_comp[tr_idx[itr]]])
        yf = np.concatenate([y_pool[idx_m], y_tr[itr]])
        pf = np.concatenate([p_inv_m, pi_sub + n_pm])
        bf, wf = fit_overdispersed_profile_poisson(Kf, Ef, yf, pf, int(pf.max()) + 1, n_cls=C)
        for pid in np.unique(p_tr[iva]):
            gm = np.where(p_tr[iva] == pid)[0]
            Kg = K_comp[tr_idx[iva[gm]]]
            Eg = E_comp[tr_idx[iva[gm]]]
            lam_g = np.sum(Kg, axis=0) / np.maximum(np.sum(Eg, axis=0), 1e-8)
            wb = bf * wf[None, :]
            S_g = Kg @ wb.T - Eg @ ((wf * lam_g)[None, :] * np.exp(bf)).T
            oof_pois_tr[iva[gm]] = (S_g - S_g.mean(-1, keepdims=True)).astype(np.float32)

    # 2. 4-Window 58-State Hierarchical-Dirichlet Markov on ALL 270,528 Open Pool (~45M transitions!) -> score comp_2699 & pool subset!
    t_mk = time.time()
    M_pool_sub_idx = idx_m[: min(len(idx_m), 45000)]
    mk_pool_sub = fit_and_score_3window_markov(states_pool, y_pool, [states_pool[i] for i in M_pool_sub_idx], n_cls=C)
    mk_comp = fit_and_score_3window_markov(states_pool, y_pool, states_comp, n_cls=C)
    print(f"[Stage F] Fitted 45M-transition 4-window 58-state Markov in {time.time()-t_mk:.1f}s!", flush=True)

    # 3. 32,768-D Topic-Masked Character (2, 5) Within-Prompt Sparse CG Ridge (`18`-Way + `36`-Pair Sibling Fisher!)
    t_sp = time.time()
    hvec = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=32768, alternate_sign=False, norm="l2", lowercase=False)
    X_sp_m = hvec.transform([masked_pool[i] for i in idx_m]).tocsr().astype(np.float32)
    X_sp_comp = hvec.transform(masked_comp).tocsr().astype(np.float32)
    del masked_pool, masked_comp, states_pool, states_comp

    # Within-prompt center sparse CSR via prompt-incidence operator `P_mean = D_p^{-1} G^T X` (only `44k x 32k`? No! Solve CG operator-free!)
    # Operator-free within-prompt centering: `C(v) = X v - g_mean[p_inv]` where `g_mean` is `(n_pm,)` scalar vector -> ZERO extra memory!
    p_cnt_m = np.bincount(p_inv_m, minlength=n_pm).astype(np.float64)

    def _center_vec(u: np.ndarray, pinv: np.ndarray, pcnt: np.ndarray) -> np.ndarray:
        gs = np.bincount(pinv, weights=u, minlength=len(pcnt))
        return u - (gs / np.maximum(pcnt, 1.0))[pinv]

    # Combine 255k pool + tr55 for full within-prompt sparse CG fit, and 255k pool-only for clean OOS tr55 projections!
    D_h = X_sp_m.shape[1]
    reg_u = 45.0  # ridge regularization on 255k rows

    def _solve_18way_cg(X_csr: sparse.csr_matrix, y_arr: np.ndarray, pinv: np.ndarray, pcnt: np.ndarray) -> np.ndarray:
        W = np.zeros((D_h, C), dtype=np.float32)
        for c in range(C):
            yc = (y_arr == c).astype(np.float64) - (1.0 / float(C))
            yc_c = _center_vec(yc, pinv, pcnt)
            rhs = np.asarray(X_csr.T @ yc_c, dtype=np.float64)

            def _matvec(w_v: np.ndarray) -> np.ndarray:
                xv = np.asarray(X_csr @ w_v, dtype=np.float64)
                xvc = _center_vec(xv, pinv, pcnt)
                return np.asarray(X_csr.T @ xvc, dtype=np.float64) + reg_u * w_v

            linop = sparse.linalg.LinearOperator((D_h, D_h), matvec=_matvec, dtype=np.float64)
            w_c, _ = cg(linop, rhs, rtol=1e-4, maxiter=35)
            W[:, c] = w_c.astype(np.float32)
        W -= np.mean(W, axis=1, keepdims=True)
        return W

    W_char_pool_only = _solve_18way_cg(X_sp_m, y_pool[idx_m], p_inv_m, p_cnt_m)
    X_sp_full = sparse.vstack([X_sp_m, X_sp_comp[tr_idx]], format="csr")
    y_sp_full = np.concatenate([y_pool[idx_m], y_tr])
    pinv_sp_full = np.concatenate([p_inv_m, p_tr_inv + n_pm])
    pcnt_sp_full = np.bincount(pinv_sp_full, minlength=int(pinv_sp_full.max()) + 1).astype(np.float64)
    W_char_full = _solve_18way_cg(X_sp_full, y_sp_full, pinv_sp_full, pcnt_sp_full)

    S_char_tr_oos = (X_sp_comp[tr_idx] @ W_char_pool_only).astype(np.float32)
    S_char_comp = (X_sp_comp @ W_char_full).astype(np.float32)

    # Complete 36-Pair Same-Prompt Paired-Difference Sparse CG Ridge on 255k Open Pool!
    pairs_36 = get_complete_36_pairs()
    by_pm: List[Dict[int, int]] = [dict() for _ in range(n_pm)]
    y_m_sub = y_pool[idx_m]
    for loc_i in range(len(idx_m)):
        by_pm[int(p_inv_m[loc_i])][int(y_m_sub[loc_i])] = loc_i

    W_pairs_36 = np.zeros((D_h, len(pairs_36)), dtype=np.float32)
    for k_p, (a, b) in enumerate(pairs_36):
        ia_l, ib_l = [], []
        for cm in by_pm:
            if a in cm and b in cm:
                ia_l.append(cm[a])
                ib_l.append(cm[b])
        if len(ia_l) < 30:
            continue
        ia_a = np.asarray(ia_l, dtype=np.int64)
        ib_a = np.asarray(ib_l, dtype=np.int64)
        D_ab = (X_sp_m[ia_a] - X_sp_m[ib_a]).tocsr()
        P_ab = D_ab.shape[0]
        d_bar = np.asarray(D_ab.mean(axis=0)).ravel().astype(np.float64)
        reg_p = 0.20

        def _mv_p(v: np.ndarray) -> np.ndarray:
            dv = np.asarray(D_ab @ v, dtype=np.float64)
            dv -= float(np.mean(dv))
            return (np.asarray(D_ab.T @ dv, dtype=np.float64) / float(P_ab)) + reg_p * v

        lop_p = sparse.linalg.LinearOperator((D_h, D_h), matvec=_mv_p, dtype=np.float64)
        w_ab, _ = cg(lop_p, d_bar, rtol=1e-4, maxiter=35)
        sd_ab = max(float(np.std(np.asarray(D_ab @ w_ab))), 1e-6)
        W_pairs_36[:, k_p] = (w_ab / sd_ab).astype(np.float32)

    P_struct_36 = (X_sp_comp @ W_pairs_36).astype(np.float32)
    print(f"[Stage F] Solved 32,768-D 18-way + 36-pair sparse CG on 255k pool in {time.time()-t_sp:.1f}s!", flush=True)

    # Combine 4-window 58-state Markov (`72-D`) + 18-way char ridge (`18-D`) + 64-D log((K+0.5)/E) rates (`154-D`) via within-prompt LDA on pool_sub + tr55!
    R_pool_sub = np.log((K_pool[M_pool_sub_idx] + 0.25) / np.maximum(E_pool[M_pool_sub_idx], 0.05))
    R_comp = np.log((K_comp + 0.25) / np.maximum(E_comp, 0.05))
    S_char_pool_sub = (X_sp_m[: len(M_pool_sub_idx)] @ W_char_pool_only).astype(np.float32)

    F_pool = np.hstack([mk_pool_sub, S_char_pool_sub, R_pool_sub, Cad_pool[M_pool_sub_idx]]).astype(np.float64)
    F_tr_oos = np.hstack([mk_comp[tr_idx], S_char_tr_oos, R_comp[tr_idx], Cad_comp[tr_idx]]).astype(np.float64)
    F_comp_full = np.hstack([mk_comp, S_char_comp, R_comp, Cad_comp]).astype(np.float64)

    mu_f = F_pool.mean(0, keepdims=True)
    sd_f = np.maximum(F_pool.std(0, keepdims=True), 1e-5)
    Zp = np.clip((F_pool - mu_f) / sd_f, -8.0, 8.0)
    Ztr = np.clip((F_tr_oos - mu_f) / sd_f, -8.0, 8.0)
    Zc = np.clip((F_comp_full - mu_f) / sd_f, -8.0, 8.0)

    def _fit_within_lda(Z_in: np.ndarray, y_in: np.ndarray, p_in: np.ndarray) -> np.ndarray:
        _, pinv, pcnt = np.unique(p_in, return_inverse=True, return_counts=True)
        ps = np.zeros((len(pcnt), Z_in.shape[1]), dtype=np.float64)
        np.add.at(ps, pinv, Z_in)
        pm = ps / np.maximum(pcnt[:, None], 1.0)
        vm = pcnt[pinv] >= 2
        Zw = Z_in[vm] - pm[pinv[vm]]
        yw = y_in[vm]
        D_z = Z_in.shape[1]
        mu_w = np.zeros((C, D_z), dtype=np.float64)
        res_w = np.zeros_like(Zw)
        for c in range(C):
            mc = yw == c
            if np.any(mc):
                mu_w[c] = Zw[mc].mean(0)
                res_w[mc] = Zw[mc] - mu_w[c]
        Sw = (res_w.T @ res_w) / float(max(len(Zw), 1))
        tr_s = float(np.trace(Sw)) / float(D_z)
        W_l = solve(Sw + (0.10 * tr_s + 1e-4) * np.eye(D_z), (mu_w - mu_w.mean(0, keepdims=True)).T, assume_a="pos")
        return W_l

    p_sub_str = np.array([f"pm_{x}" for x in p_inv_m[: len(M_pool_sub_idx)]], dtype=object)
    oof_struct_tr = np.zeros((len(tr_idx), C), dtype=np.float32)
    for itr, iva in gkf.split(Ztr, y_tr, groups=p_tr):
        Zf = np.vstack([Zp, Ztr[itr], Ztr[itr]])
        yf = np.concatenate([y_pool[M_pool_sub_idx], y_tr[itr], y_tr[itr]])
        pf = np.concatenate([p_sub_str, np.array([f"t1_{x}" for x in p_tr[itr]], dtype=object), np.array([f"t2_{x}" for x in p_tr[itr]], dtype=object)])
        Wl = _fit_within_lda(Zf, yf, pf)
        oof_struct_tr[iva] = (Ztr[iva] @ Wl).astype(np.float32)

    Zf_all = np.vstack([Zp, Ztr, Ztr])
    yf_all = np.concatenate([y_pool[M_pool_sub_idx], y_tr, y_tr])
    pf_all = np.concatenate([p_sub_str, np.array([f"t1_{x}" for x in p_tr], dtype=object), np.array([f"t2_{x}" for x in p_tr], dtype=object)])
    Wl_full = _fit_within_lda(Zf_all, yf_all, pf_all)
    S_comp_struct_within = (Zc @ Wl_full).astype(np.float32)

    # Diagnostic check on va25 (evaluation only — 0 va25 fit!)
    va_ind_ba = float(balanced_accuracy_score(y_va, S_comp_struct_within[va_idx].argmax(1))) * 100.0
    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    p_map = {(a, b): k for k, (a, b) in enumerate(pairs_36)}
    pair_diag = {}
    for ca_s, cb_s in (
        ("claude-fable-5", "glm-5.3"),
        ("claude-fable-5", "glm-5.3-flash"),
        ("glm-5.3", "glm-5.3-flash"),
        ("claude-fable-5", "kimi-k3"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gpt-5.6-luna", "gpt-5.6-sol"),
    ):
        a, b = sorted((c2i[ca_s], c2i[cb_s]))
        pk = p_map[(a, b)]
        oks = [P_struct_36[va_idx[cm[a]], pk] > P_struct_36[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]
        pair_diag[f"{classes[a]} <-> {classes[b]}"] = round(float(np.mean(oks)) * 100.0, 2)

    print(f"[Stage F 270k Structural] Standalone va25 Ind BA={va_ind_ba:.2f}% | Hard-pair 36-Ridge swap={pair_diag}", flush=True)

    np.savez_compressed(
        os.path.join(out_dir, "stage_f_270k_structural_probs.npz"),
        oof_tr_struct=oof_struct_tr,
        S_comp_struct_within=S_comp_struct_within,
        oof_tr_pois=oof_pois_tr,
        beta_poisson=beta_pois,
        w_overdisp=w_overdisp,
        K_comp_64=K_comp,
        E_comp_64=E_comp,
        Cad_comp_16=Cad_comp,
        mk_comp_72=mk_comp,
        S_char_comp=S_char_comp,
        S_char_tr_oos=S_char_tr_oos,
        P_struct_36=P_struct_36,
        pairs_36=np.asarray(pairs_36, dtype=np.int64),
        classes=classes,
    )
    summary = {
        "n_pool_texts": int(len(pool_df)),
        "n_pool_mirrored": int(len(idx_m)),
        "n_events_poisson": 64,
        "n_markov_states": int(N_STRUCTURAL_STATES),
        "n_char_hash_dim": 32768,
        "standalone_va25_ind_ba_pct": round(va_ind_ba, 2),
        "va25_hard_pair_36ridge_swap_acc_pct": pair_diag,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "stage_f_270k_structural_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage F] Saved stage_f_270k_structural_probs.npz & summary ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
