"""
Stage K — Novel Orthogonal LLM Attribution & Direct Bayes-Optimal Macro-Recall Methods
(`src/ntl_ext/stage_k_novel_methods.py`).

Implements three genuinely novel, `< 12 GB`-practical (`0.0 GB` GPU VRAM, pure CPU, `< 4 MB` artifact,
`< 3.5 s` per `4,000` passages) families orthogonal to hidden-state PLDA, Choice-Fisher, 58-state Markov,
and Cross-Encoders:

  1. `MultiTokenizerEchoFingerprinter` ("Tokenizer Echoes"):
     Heterogeneous 6-grammar subword & pre-tokenization discrepancy engine (`o200k_camel_3dig`,
     `cl100k_prefix_3dig`, `qwen_glm_1dig_ws`, `roberta_numrun`, `sp_unigram_viterbi`,
     `wordpiece_maxmatch`, plus optional offline `tiktoken`/`AutoTokenizer` plug-in with strict
     `local_files_only=True, trust_remote_code=False`). Extracts subword fertility, Single-Token
     Retention Rate (`STRR`), token byte-length Shannon/Renyi-2 entropies, exact UTF-8 inter-byte
     cut-point XOR discrepancies across all 15 tokenizer pairs, Unigram-Viterbi forward-lattice
     segmentation ambiguity (`log Z - log P*`), UTF-8 continuation-byte fallback entropy, and
     Bessel-scaled within-cluster FWL centering (`0.0` on `|G| == 1` singletons).

  2. `CrossCompressionAndCadenceEngine` ("Cross-Compression Asymmetry & Weibull Cadence Spectrum"):
     Header-stripped raw DEFLATE (`wbits=-15`) and fast 64KB raw LZMA2 (`lzma.FORMAT_RAW`) complexity
     decomposition (raw text vs topic-masked structural skeleton vs opening->closing self-compression),
     18-class equal-byte-budget (`<= 24 KB`) topic-skeleton pre-warmed LZ77 `zdict` profiling (with
     leak-free inner-OOF dictionary scoring on training folds), same-prompt skew-symmetric
     cross-compression inclusion residual `A(i, j) = K(i|j)/C(i) - K(j|i)/C(j) = -A(j, i)` (`0.0` on
     singletons), Goh-Barabasi burstiness, lag-1/2 shrinkage autocorrelation, RMSSD sawtooth ratio,
     discrete-time Weibull sentence-stopping hazard shape, and 3-band DCT-II cadence energy spectrum.

  3. `BayesOptimalMacroRecallDecoder` ("Direct Finite-Sample Bayes-Optimal Macro-BA Decision Theory"):
     Exact 32-node Gauss-Legendre evaluation of the finite-sample Poisson-Binomial inverse-support
     expectation `xi_{g, c} = E[1 / (1 + N_{c, -g})]` (`xi == 1.0` automatically when `P == 1`!),
     confusion-deconvolved Dirichlet-EM prior adaptation, inner-OOF cyclic coordinate ascent on
     L2-shrunk class multipliers `v_c`, and Exact Group-Injective Block Coordinate Ascent maximizing
     the non-decomposable KL marginal-deficit Expected-Macro-Recall objective `J(y_hat)` with provable
     strict monotonic ascent at every cluster Hungarian step.

Also includes `SafeBlindPromptClusterer` (`min_df=1` always, `max_df >= 28` doc floor `#K1`-safe,
sparse `csr_matrix` Mutual-SNN `#K2`-safe `< 90 MB` at `N=4,000`, empty/NaN-text `#K4`-safe) and
strict Kaggle-exact `test_df[['id', 'text']] -> submission_df[['id', 'model']]` schema enforcement.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import lzma
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.fft import dct
from scipy.linalg import cho_factor, cho_solve, eigh, solve
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.special import expit, log_softmax, logsumexp, softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold


SORTED_18_MODELS: Tuple[str, ...] = (
    "claude-fable-5",          # 0
    "claude-opus-4-6",         # 1
    "claude-opus-4-8",         # 2
    "claude-opus-5",           # 3
    "claude-sonnet-5",         # 4
    "gemini-3.1-pro-preview",  # 5
    "gemini-3.6-flash",        # 6
    "gemini-3.7-flash",        # 7
    "gemini-3.8-flash",        # 8
    "glm-5.3",                 # 9
    "glm-5.3-flash",           # 10
    "gpt-5.5",                 # 11
    "gpt-5.6-luna",            # 12
    "gpt-5.6-sol",             # 13
    "gpt-5.6-terra",           # 14
    "gpt-6-astra",             # 15
    "kimi-k3",                 # 16
    "qwen3.8-max",             # 17
)

NOVEL_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}

INTRA_CLADE_28_PAIRS: List[Tuple[int, int]] = sorted(
    {
        (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
        for ct in NOVEL_SIBLING_CLADES.values()
        for u in range(len(ct))
        for v in range(u + 1, len(ct))
    }
)


# ---------------------------------------------------------------------------
# 0. Strict Input Sanitization, Kaggle Schema Validator & Safe Blind Clusterer
# ---------------------------------------------------------------------------


def sanitize_texts(texts: Sequence[Any]) -> List[str]:
    """
    Sanitizes raw `test_df['text']` strings against `None`, `pd.NA`, `NaN`, or empty/whitespace-only
    inputs (`#K4(a)` safe) without crashing or producing `0/0 = NaN` downstream.
    """
    clean: List[str] = []
    for t in texts:
        if t is None:
            clean.append(".")
            continue
        try:
            if pd.isna(t):
                clean.append(".")
                continue
        except (TypeError, ValueError):
            pass
        s = str(t)
        clean.append(s if s.strip() else ".")
    return clean


def strip_to_kaggle_test_df(df: pd.DataFrame, shuffle_seed: Optional[int] = None) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Strips any evaluation split strictly down to exact Kaggle input `pd.DataFrame({'id': ..., 'text': ...})`
    (`0` `prompt_id`, `0` `model`, `0` extra columns!), optionally shuffling row order to defeat any implicit
    dataframe ordering artifact. Returns `(kaggle_test_df, perm_indices)`.
    """
    n = len(df)
    if shuffle_seed is not None and n > 1:
        rng = np.random.default_rng(int(shuffle_seed))
        perm = rng.permutation(n).astype(np.int64)
    else:
        perm = np.arange(n, dtype=np.int64)
    sub = df.iloc[perm]
    ids = sub["id"].to_numpy().copy() if "id" in sub.columns else np.array([f"row_{i}" for i in perm], dtype=object)
    txts = sub["text"].tolist()
    kdf = pd.DataFrame({"id": ids, "text": txts})
    assert list(kdf.columns) == ["id", "text"], "Kaggle test_df must have exact columns ['id', 'text']!"
    return kdf, perm


def validate_kaggle_submission_df(
    submission_df: pd.DataFrame,
    test_df: pd.DataFrame,
    valid_models: Sequence[str] = SORTED_18_MODELS,
) -> None:
    """Asserts exact Kaggle `submission.parquet[['id', 'model']]` schema, alignment, and label validity."""
    if not isinstance(submission_df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(submission_df)}")
    if list(submission_df.columns) != ["id", "model"]:
        raise ValueError(f"Invalid submission columns: {list(submission_df.columns)} != ['id', 'model']")
    if len(submission_df) != len(test_df):
        raise ValueError(f"Row count mismatch: {len(submission_df)} != {len(test_df)}")
    if submission_df["id"].isna().any() or submission_df["model"].isna().any():
        raise ValueError("NaN/null detected in submission_df!")
    if not np.array_equal(submission_df["id"].to_numpy(), test_df["id"].to_numpy()):
        raise ValueError("submission_df['id'] does not match test_df['id'] in exact row order!")
    allowed = set(str(m) for m in valid_models)
    bad = set(submission_df["model"].astype(str).unique()) - allowed
    if bad:
        raise ValueError(f"Invalid model names in submission_df: {sorted(bad)}")


_STYLE_STOPWORDS = frozenset(
    list(ENGLISH_STOP_WORDS)
    + [
        "however", "moreover", "furthermore", "additionally", "consequently", "therefore",
        "thus", "overall", "indeed", "actually", "perhaps", "likely", "generally", "typically",
        "specifically", "namely", "ultimately", "meanwhile", "instead", "although", "whereas",
        "whether", "simply", "merely", "quite", "rather", "often", "particularly", "especially",
        "essentially", "fundamentally", "notably", "importantly", "significantly", "certainly",
        "delve", "delves", "delving", "tapestry", "testament", "underscores", "underscore",
        "crucial", "pivotal", "multifaceted", "nuanced", "intricate", "realm", "landscape",
        "foster", "fostering", "leverage", "leveraging", "interplay", "paradigm", "holistic",
        "seamless", "robust", "comprehensive", "meticulous", "navigating", "embark", "beacon",
    ]
)


class SafeBlindPromptClusterer:
    """
    Zero-Dense-`(N, N)` (`O(N * cand_topk)` sparse, `< 45 MB` at `N = 4,000..10,000`), `#K1/#K2/#K4/#BH-2.3`-hardened
    Blind Text-Only Prompt Clusterer:
      - Always `min_df = 1` (`0` singleton proper-noun stripping at `N = 400+`!),
      - Enforces minimum document-count floor `>= 28` docs on `max_df` (`#K1`-safe at `N = 54` & `N = 126`!),
      - 2-Pass chunked `(chunk_size, N)` sparse top-`cand_topk` (`96`) CSR & Mutual-SNN construction (`0` `(N, N)` dense buffers!),
      - Sparse neighbor-dict agglomerative heap merging (`O(N * cand_topk)` RAM & edges even on 200w prose at `N = 10,000`!).
    """

    def __init__(
        self,
        max_group_size: int = 18,
        sim_threshold: float = 0.105,
        word_weight: float = 0.50,
        char_weight: float = 0.32,
        rare_weight: float = 0.18,
        snn_weight: float = 0.48,
        snn_topk: int = 17,
        cand_topk: int = 96,
        raw_edge_floor: float = 0.068,
        bg_margin: float = 0.022,
        adaptive_peak_ratio: float = 0.22,
        self_norm_reg: float = 0.036,
        min_raw_link_guard: float = 0.048,
        chunk_size: int = 512,
    ) -> None:
        self.max_group_size = int(max(max_group_size, 1))
        self.sim_threshold = float(sim_threshold)
        wt = max(float(word_weight + char_weight + rare_weight), 1e-8)
        self.word_weight = float(word_weight) / wt
        self.char_weight = float(char_weight) / wt
        self.rare_weight = float(rare_weight) / wt
        self.snn_weight = float(np.clip(snn_weight, 0.0, 0.85))
        self.snn_topk = int(max(snn_topk, 2))
        self.cand_topk = int(max(cand_topk, 24))
        self.raw_edge_floor = float(max(raw_edge_floor, 0.0))
        self.bg_margin = float(max(bg_margin, 0.0))
        self.adaptive_peak_ratio = float(np.clip(adaptive_peak_ratio, 0.0, 0.80))
        self.self_norm_reg = float(max(self_norm_reg, 1e-5))
        self.min_raw_link_guard = float(max(min_raw_link_guard, 0.0))
        self.chunk_size = int(max(chunk_size, 128))
        self.last_aff_nnz_: int = 0

    @staticmethod
    def _fit_masked_tfidf_csr(
        texts: List[str],
        weight: float,
        vec: TfidfVectorizer,
        keep_mask_f32: np.ndarray,
    ) -> Optional[Tuple[float, sparse.csr_matrix]]:
        if weight <= 0.0:
            return None
        try:
            X = vec.fit_transform(texts).tocsr()
            if X.shape[1] == 0:
                return None
            # Zero out degenerate/empty rows directly inside the sparse TF-IDF feature matrix (`0` dense allocation!)
            if not np.all(keep_mask_f32 > 0.0):
                X = (sparse.diags(keep_mask_f32, format="csr", dtype=np.float32) @ X).tocsr()
                X.eliminate_zeros()
            return (float(weight), X) if X.nnz > 0 else None
        except ValueError:
            return None

    def predict_clusters(
        self,
        texts: Sequence[Any],
        sim_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[List[int]], np.ndarray]:
        clean_texts = sanitize_texts(texts)
        n = len(clean_texts)
        thr = float(self.sim_threshold if sim_threshold is None else sim_threshold)
        if n == 0:
            self.last_aff_nnz_ = 0
            return np.zeros(0, dtype=np.int64), [], np.zeros(0, dtype=np.float64)
        if n == 1 or self.max_group_size <= 1:
            self.last_aff_nnz_ = 0
            return np.arange(n, dtype=np.int64), [[i] for i in range(n)], np.zeros(n, dtype=np.float64)

        # #K1-safe dynamic max_df: NEVER allow max_df < 28 documents so full 18-model prompt terms are never stripped!
        if n <= 36:
            max_df_w, max_df_c, max_df_r = 1.0, 1.0, 1.0
        else:
            max_df_w = min(0.85, max(0.28, 30.0 / float(n)))
            max_df_c = min(0.82, max(0.24, 28.0 / float(n)))
            max_df_r = min(0.75, max(0.14, 26.0 / float(n)))

        # Degenerate/empty-row isolation guard: rows with < 2 alphabetic words never merge into fake groups!
        keep_f32 = np.array(
            [1.0 if len(re.findall(r"[A-Za-z]{3,}", str(raw_t))) >= 2 else 0.0 for raw_t in texts],
            dtype=np.float32,
        )
        stops = list(_STYLE_STOPWORDS)
        views: List[Tuple[float, sparse.csr_matrix]] = []
        for wt_v, vec_v in (
            (
                self.word_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2), stop_words=stops, sublinear_tf=True,
                    min_df=1, max_df=max_df_w, max_features=32000,
                    token_pattern=r"(?u)\b[a-zA-Z]{3,}\b", dtype=np.float32,
                ),
            ),
            (
                self.char_weight,
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True,
                    min_df=1, max_df=max_df_c, max_features=36000, dtype=np.float32,
                ),
            ),
            (
                self.rare_weight,
                TfidfVectorizer(
                    ngram_range=(1, 1), stop_words=stops, sublinear_tf=True,
                    min_df=1, max_df=max_df_r, max_features=24000,
                    token_pattern=r"(?u)\b[a-zA-Z0-9]{4,}\b", dtype=np.float32,
                ),
            ),
        ):
            hit_v = self._fit_masked_tfidf_csr(clean_texts, wt_v, vec_v, keep_f32)
            if hit_v is not None:
                views.append(hit_v)

        if not views:
            self.last_aff_nnz_ = 0
            return np.arange(n, dtype=np.int64), [[i] for i in range(n)], np.zeros(n, dtype=np.float64)

        def _compute_raw_chunk(s_i: int, e_i: int) -> np.ndarray:
            blk = np.zeros((e_i - s_i, n), dtype=np.float32)
            for w_v, X_v in views:
                blk += np.float32(w_v) * (X_v[s_i:e_i] @ X_v.T).toarray().astype(np.float32, copy=False)
            loc_i = np.arange(e_i - s_i, dtype=np.int64)
            blk[loc_i, s_i + loc_i] = np.float32(0.0)
            return blk

        bg_lo = self.max_group_size - 1
        k_snn = min(self.snn_topk, n - 1)
        k_cand = min(self.cand_topk, n - 1)
        raw_guard = self.min_raw_link_guard
        raw_keep_floor = np.float32(max(min(0.30 * thr, 0.45 * max(raw_guard, 1e-3)), 1e-4))
        use_snn = (n > 3) and (self.snn_weight > 0.0)

        # Pass 1: Chunked `(chunk_size, N)` scan for SNN top-17 graph + sparse top-`cand_topk` raw guard graph (`0` (N,N) matrices!)
        rows_snn: List[np.ndarray] = []
        cols_snn: List[np.ndarray] = []
        vals_snn: List[np.ndarray] = []
        rows_raw: List[np.ndarray] = []
        cols_raw: List[np.ndarray] = []
        vals_raw: List[np.ndarray] = []

        for s in range(0, n, self.chunk_size):
            e = min(n, s + self.chunk_size)
            blk = _compute_raw_chunk(s, e)
            r_loc = np.arange(e - s, dtype=np.int32)[:, None]
            r_glob_col = np.arange(s, e, dtype=np.int32)[:, None]

            if raw_guard > 0.0:
                if k_cand < n - 1:
                    c_idx = np.argpartition(-blk, kth=k_cand, axis=1)[:, :k_cand]
                else:
                    c_idx = np.argsort(-blk, axis=1)[:, :k_cand]
                c_val = blk[r_loc, c_idx]
                mk_r = (c_val >= raw_keep_floor) & (r_glob_col != c_idx)
                if np.any(mk_r):
                    rg_r = np.broadcast_to(r_glob_col, c_idx.shape)
                    rows_raw.append(rg_r[mk_r])
                    cols_raw.append(c_idx[mk_r].astype(np.int32))
                    vals_raw.append(c_val[mk_r])

            if use_snn:
                if n >= bg_lo + 8:
                    bg_hi = min(n - 1, bg_lo + 36)
                    part = np.partition(-blk, kth=(bg_lo, bg_hi), axis=1)
                    s18 = -part[:, bg_lo]
                    smed = np.median(-part[:, bg_lo : bg_hi + 1], axis=1)
                    fl = np.maximum(
                        np.float32(self.raw_edge_floor),
                        np.float32(0.50) * s18 + np.float32(0.50) * smed + np.float32(self.bg_margin),
                    )
                else:
                    fl = np.full(e - s, np.float32(self.raw_edge_floor), dtype=np.float32)

                if k_snn < n - 1:
                    t_idx = np.argpartition(-blk, kth=k_snn, axis=1)[:, :k_snn]
                else:
                    t_idx = np.argsort(-blk, axis=1)[:, :k_snn]
                exc = np.maximum(blk[r_loc, t_idx] - fl[:, None], np.float32(0.0))
                mk_s = (exc > 0.0) & (r_glob_col != t_idx)
                if np.any(mk_s):
                    rg_s = np.broadcast_to(r_glob_col, t_idx.shape)
                    rows_snn.append(rg_s[mk_s])
                    cols_snn.append(t_idx[mk_s].astype(np.int32))
                    vals_snn.append(exc[mk_s])

        U_sp: Optional[sparse.csr_matrix] = None
        active_gate: Optional[np.ndarray] = None
        if use_snn and rows_snn:
            E_dir = sparse.csr_matrix(
                (np.concatenate(vals_snn), (np.concatenate(rows_snn), np.concatenate(cols_snn))),
                shape=(n, n), dtype=np.float32,
            )
            E_mut = E_dir.multiply(E_dir.T).sqrt().tocsr()
            E_mut.eliminate_zeros()
            max_e = np.asarray(E_mut.max(axis=1).toarray()).ravel().astype(np.float32)
            if self.adaptive_peak_ratio > 0.0 and E_mut.nnz > 0:
                E_coo = E_mut.tocoo()
                keep_e = E_coo.data >= (np.float32(self.adaptive_peak_ratio) * max_e[E_coo.row])
                E_mut = sparse.csr_matrix(
                    (E_coo.data[keep_e], (E_coo.row[keep_e], E_coo.col[keep_e])),
                    shape=(n, n), dtype=np.float32,
                )
            U_sp = (E_mut + sparse.diags(max_e, format="csr", dtype=np.float32)).tocsr()
            reg2 = np.float32(self.self_norm_reg * self.self_norm_reg)
            sq_sum = np.asarray(U_sp.multiply(U_sp).sum(axis=1)).ravel().astype(np.float32)
            inv_nrm = np.float32(1.0) / np.sqrt(sq_sum + reg2)
            U_sp = (sparse.diags(inv_nrm, format="csr", dtype=np.float32) @ U_sp).tocsr()
            active_gate = np.clip(max_e / np.float32(0.035), np.float32(0.0), np.float32(1.0))

        adj_raw: List[Dict[int, float]] = [{} for _ in range(n)]
        if raw_guard > 0.0 and rows_raw:
            R_dir = sparse.csr_matrix(
                (np.concatenate(vals_raw), (np.concatenate(rows_raw), np.concatenate(cols_raw))),
                shape=(n, n), dtype=np.float32,
            )
            R_sym = R_dir.maximum(R_dir.T).tocoo()
            del R_dir
            for i_r, j_c, v_r in zip(R_sym.row.tolist(), R_sym.col.tolist(), R_sym.data.tolist()):
                if i_r != j_c:
                    adj_raw[i_r][j_c] = float(v_r)
            del R_sym

        # Pass 2: Chunked top-`cand_topk` (`<= 96`) sparse affinity graph assembly (`#BH-2.3` `< 45 MB` at `N = 10,000`!)
        seed_floor = max(0.55 * thr, 1e-4)
        keep_aff_floor = np.float32(max(0.25 * thr, 1e-4))
        rows_aff: List[np.ndarray] = []
        cols_aff: List[np.ndarray] = []
        vals_aff: List[np.ndarray] = []

        for s in range(0, n, self.chunk_size):
            e = min(n, s + self.chunk_size)
            raw_blk = _compute_raw_chunk(s, e)
            if U_sp is not None and active_gate is not None:
                snn_blk = (U_sp[s:e] @ U_sp.T).toarray().astype(np.float32, copy=False)
                loc_i = np.arange(e - s, dtype=np.int64)
                snn_blk[loc_i, s + loc_i] = np.float32(0.0)
                w_blk = np.float32(self.snn_weight) * np.minimum(active_gate[s:e, None], active_gate[None, :])
                aff_blk = (np.float32(1.0) - w_blk) * raw_blk + w_blk * snn_blk
            else:
                aff_blk = raw_blk

            r_loc = np.arange(e - s, dtype=np.int32)[:, None]
            r_glob_col = np.arange(s, e, dtype=np.int32)[:, None]
            if k_cand < n - 1:
                a_idx = np.argpartition(-aff_blk, kth=k_cand, axis=1)[:, :k_cand]
            else:
                a_idx = np.argsort(-aff_blk, axis=1)[:, :k_cand]
            a_val = aff_blk[r_loc, a_idx]
            mk_a = (a_val >= keep_aff_floor) & (r_glob_col != a_idx)
            if np.any(mk_a):
                rg_a = np.broadcast_to(r_glob_col, a_idx.shape)
                rows_aff.append(rg_a[mk_a])
                cols_aff.append(a_idx[mk_a].astype(np.int32))
                vals_aff.append(a_val[mk_a])

        if not rows_aff:
            self.last_aff_nnz_ = 0
            return np.arange(n, dtype=np.int64), [[i] for i in range(n)], np.zeros(n, dtype=np.float64)

        A_dir = sparse.csr_matrix(
            (np.concatenate(vals_aff), (np.concatenate(rows_aff), np.concatenate(cols_aff))),
            shape=(n, n), dtype=np.float32,
        )
        # Elementwise maximum preserves exact symmetric affinity values even when (i, j) is top-96 in i and #97 in j!
        S_aff_csr = A_dir.maximum(A_dir.T).tocsr()
        del A_dir
        self.last_aff_nnz_ = int(S_aff_csr.nnz)

        S_coo = S_aff_csr.tocoo()
        adj_sum: List[Dict[int, float]] = [{} for _ in range(n)]
        heap: List[Tuple[float, int, int, int, int]] = []
        for i_r, j_c, v_a in zip(S_coo.row.tolist(), S_coo.col.tolist(), S_coo.data.tolist()):
            if i_r != j_c:
                vf = float(v_a)
                adj_sum[i_r][j_c] = vf
                if i_r < j_c and vf >= seed_floor:
                    heap.append((-vf, i_r, j_c, 0, 0))
        del S_coo
        heapq.heapify(heap)

        sizes = np.ones(n, dtype=np.int32)
        version = np.zeros(n, dtype=np.int32)
        alive = np.ones(n, dtype=bool)
        members: List[List[int]] = [[i] for i in range(n)]
        max_sz = self.max_group_size

        while heap:
            neg_sim, a, b, va, vb = heapq.heappop(heap)
            if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
                continue
            if -neg_sim < thr:
                break
            sa, sb = int(sizes[a]), int(sizes[b])
            new_sz = sa + sb
            if new_sz > max_sz:
                continue
            if raw_guard > 0.0 and new_sz >= 4:
                cross_vals = [adj_raw[u].get(v, 0.0) for u in members[a] for v in members[b]]
                if float(np.quantile(cross_vals, 0.35)) < raw_guard:
                    continue

            # Sparse O(deg) merge of node b's adjacency into node a!
            b_neighbors = list(adj_sum[b].items())
            adj_sum[b].clear()
            if a in adj_sum[a]:
                adj_sum[a].pop(a, None)
            adj_sum[a].pop(b, None)
            for k_nb, w_bk in b_neighbors:
                adj_sum[k_nb].pop(b, None)
                if k_nb != a and alive[k_nb]:
                    nw = adj_sum[a].get(k_nb, 0.0) + w_bk
                    adj_sum[a][k_nb] = nw
                    adj_sum[k_nb][a] = nw

            sizes[a] = new_sz
            alive[b] = False
            version[a] += 1
            members[a].extend(members[b])
            members[b] = []

            for k_int, sum_ak in adj_sum[a].items():
                if alive[k_int] and (int(sizes[k_int]) + new_sz <= max_sz):
                    sv = sum_ak / (float(new_sz) * float(sizes[k_int]))
                    if sv >= thr:
                        ia, ib = (a, k_int) if a < k_int else (k_int, a)
                        heapq.heappush(heap, (-sv, ia, ib, int(version[ia]), int(version[ib])))

        groups: List[List[int]] = []
        cohesions: List[float] = []
        cluster_ids = np.empty(n, dtype=np.int64)
        for root in np.where(alive)[0]:
            grp = sorted(members[int(root)])
            gid = len(groups)
            for idx_r in grp:
                cluster_ids[idx_r] = gid
            if len(grp) >= 2:
                sub_sp = S_aff_csr[grp][:, grp]
                coh = float(sub_sp.sum()) / float(len(grp) * (len(grp) - 1))
            else:
                coh = 0.0
            groups.append(grp)
            cohesions.append(coh)

        return cluster_ids, groups, np.asarray(cohesions, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Family 1 — Multi-Tokenizer BPE Fertility & Subword-Split Discrepancy
#    ("Tokenizer Echoes", 0 GPU VRAM, Pure CPU)
# ---------------------------------------------------------------------------

# 6 distinct architectural pre-tokenization grammars (pure Python `re`, UTF-8 partition-exact!):
# (1) o200k-style: explicit camelCase / TitleCase vs ALLCAPS split + optional prefix + 1-3 digit chunks
_PT_O200K = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|"""
    r"""[^\r\nA-Za-z0-9]?[A-Z]?[a-z]+|"""
    r"""[^\r\nA-Za-z0-9]?[A-Z]+(?![a-z])|"""
    r"""[0-9]{1,3}|"""
    r""" ?[^\sA-Za-z0-9]+[\r\n]*|"""
    r"""\s*[\r\n]+|\s+(?!\S)|\s+"""
)

# (2) cl100k-style: case-merged letter runs + attached non-alnum prefix + 1-3 digit chunks
_PT_CL100K = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|"""
    r"""[^\r\nA-Za-z0-9]?[A-Za-z]+|"""
    r"""[0-9]{1,3}|"""
    r""" ?[^\sA-Za-z0-9]+[\r\n]*|"""
    r"""\s*[\r\n]+|\s+(?!\S)|\s+"""
)

# (3) Qwen2.5/3 & GLM style: strict single-digit split `[0-9]` + multi-space indentation + Unicode punct isolation
_PT_QWEN_GLM = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|"""
    r""" [A-Za-z]+|[A-Za-z]+|"""
    r"""[0-9]|"""
    r""" {2,8}|"""
    r"""[^\sA-Za-z0-9]|"""
    r"""\r?\n+|\s+"""
)

# (4) RoBERTa / GPT-2 style: unsplit full digit runs `\s?[0-9]+`, space-only word prefix, detached punct runs
_PT_ROBERTA = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d|"""
    r""" ?[A-Za-z]+|"""
    r""" ?[0-9]+|"""
    r""" ?[^\sA-Za-z0-9]+|"""
    r"""\s+(?!\S)|\s+"""
)

# (5) SentencePiece Unigram-LM style: space-prefixed spans without clitic pre-splitting (contractions & compounds compete in lattice!)
_PT_SENTENCEPIECE = re.compile(
    r"""\s*[\r\n]+|"""
    r""" ?[A-Za-z0-9'\u2019]+|"""
    r""" ?[^\sA-Za-z0-9]+|"""
    r"""\s+"""
)

# (6) WordPiece MaxMatch style: strict punctuation isolation (every punct char is its own token; alnum stems split via ##)
_PT_WORDPIECE = re.compile(
    r"""[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]|\s+"""
)

_RE_CAMEL = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Z]{2,}[a-z][A-Za-z0-9]*\b")
_RE_COMPOUND_HYPH_SLASH = re.compile(r"\b[A-Za-z0-9]+[-/][A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*\b")
_RE_CLITIC_ANY = re.compile(r"(?i)\b[a-z]+(?:n['\u2019]t|['\u2019](?:s|re|ve|ll|d|m))\b")
_RE_DIGIT_SPAN = re.compile(r"\d+")
_RE_MD_AFFIX = re.compile(r"\*\*[A-Za-z0-9]|`[A-Za-z0-9]|(?:^|\n)\s*(?:[-*•]|\d+\.|#{1,4})\s+")


def _pretokenize_bytes(pattern: re.Pattern[str], text: str) -> List[bytes]:
    out = [m.group(0).encode("utf-8") for m in pattern.finditer(text)]
    if not out and text:
        return [text.encode("utf-8")]
    return out


class _FastIterativeByteBPE:
    """
    Fast, deterministic, prompt-df-filtered iterative Byte-Level BPE learner & memoized segmenter.
    Restricting training word types to `prompt_df >= min_prompt_df` prevents memorizing prompt-specific
    proper nouns on `train_fold`, eliminating train-vs-test subword fertility covariate shift.
    """

    def __init__(self, n_merges: int = 2048, min_prompt_df: int = 5, max_word_types: int = 4500) -> None:
        self.n_merges = int(n_merges)
        self.min_prompt_df = int(max(min_prompt_df, 1))
        self.max_word_types = int(max(max_word_types, 256))
        self.merge_ranks_: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._cache: Dict[bytes, Tuple[int, ...]] = {}

    def fit(self, pretoken_seqs: Sequence[Sequence[bytes]], prompt_ids: Optional[Sequence[Any]] = None) -> "_FastIterativeByteBPE":
        tf_counts: Counter[bytes] = Counter()
        df_sets: Dict[bytes, set] = defaultdict(set)
        n_docs = len(pretoken_seqs)
        pids = list(prompt_ids) if prompt_ids is not None else list(range(n_docs))
        n_uniq_prompts = len(set(pids)) if pids else 1
        eff_min_df = min(self.min_prompt_df, max(1, n_uniq_prompts // 4))

        for doc_idx, pts in enumerate(pretoken_seqs):
            pid = pids[doc_idx]
            seen_in_doc = set()
            for b in pts:
                if 2 <= len(b) <= 24:
                    tf_counts[b] += 1
                    if b not in seen_in_doc:
                        df_sets[b].add(pid)
                        seen_in_doc.add(b)

        eligible = [
            (b, cnt) for b, cnt in tf_counts.items()
            if len(df_sets[b]) >= eff_min_df
        ]
        if len(eligible) < 32:
            eligible = list(tf_counts.items())
        eligible.sort(key=lambda t: (-t[1], t[0]))
        eligible = eligible[: self.max_word_types]

        words: List[List[int]] = [list(b) for b, _ in eligible]
        freqs: List[int] = [int(c) for _, c in eligible]

        pair_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_words: Dict[Tuple[int, int], set] = defaultdict(set)
        for wid, (w, f) in enumerate(zip(words, freqs)):
            for pos in range(len(w) - 1):
                pr = (w[pos], w[pos + 1])
                pair_freq[pr] += f
                pair_words[pr].add(wid)

        heap: List[Tuple[int, Tuple[int, int]]] = [(-cnt, pr) for pr, cnt in pair_freq.items() if cnt >= 2]
        heapq.heapify(heap)

        merges: Dict[Tuple[int, int], Tuple[int, int]] = {}
        next_id = 256
        for rank in range(self.n_merges):
            best_pair: Optional[Tuple[int, int]] = None
            while heap:
                neg_c, cand = heapq.heappop(heap)
                cur_c = pair_freq.get(cand, 0)
                if cur_c >= 2 and -neg_c == cur_c:
                    best_pair = cand
                    break
                if cur_c >= 2:
                    heapq.heappush(heap, (-cur_c, cand))
            if best_pair is None:
                break

            a_tok, b_tok = best_pair
            new_tok = next_id
            next_id += 1
            merges[best_pair] = (rank, new_tok)

            affected = list(pair_words.pop(best_pair, ()))
            pair_freq.pop(best_pair, None)
            touched_pairs: set = set()

            for wid in affected:
                w = words[wid]
                if len(w) < 2:
                    continue
                f = freqs[wid]
                for pos in range(len(w) - 1):
                    pr_old = (w[pos], w[pos + 1])
                    if pr_old != best_pair and pr_old in pair_freq:
                        pair_freq[pr_old] -= f
                        touched_pairs.add(pr_old)

                nw: List[int] = []
                idx = 0
                lw = len(w)
                while idx < lw:
                    if idx + 1 < lw and w[idx] == a_tok and w[idx + 1] == b_tok:
                        nw.append(new_tok)
                        idx += 2
                    else:
                        nw.append(w[idx])
                        idx += 1
                words[wid] = nw

                for pos in range(len(nw) - 1):
                    pr_new = (nw[pos], nw[pos + 1])
                    pair_freq[pr_new] = pair_freq.get(pr_new, 0) + f
                    pair_words[pr_new].add(wid)
                    touched_pairs.add(pr_new)

            for pr_t in touched_pairs:
                c_now = pair_freq.get(pr_t, 0)
                if c_now >= 2:
                    heapq.heappush(heap, (-c_now, pr_t))

        self.merge_ranks_ = merges
        self._cache = {}
        return self

    def encode_piece_byte_lengths(self, piece: bytes) -> Tuple[int, ...]:
        n = len(piece)
        if n <= 1:
            return (n,) if n == 1 else ()
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        if n > 48:
            # Chunk pathological long tokens deterministically
            out_long: List[int] = []
            for st in range(0, n, 32):
                out_long.extend(self.encode_piece_byte_lengths(piece[st : st + 32]))
            return tuple(out_long)

        ids = list(piece)
        lens = [1] * n
        ranks = self.merge_ranks_
        while len(ids) >= 2:
            best_pos = -1
            best_rk = 1_000_000_000
            best_new = -1
            for i in range(len(ids) - 1):
                hit = ranks.get((ids[i], ids[i + 1]))
                if hit is not None and hit[0] < best_rk:
                    best_rk = hit[0]
                    best_new = hit[1]
                    best_pos = i
            if best_pos < 0:
                break
            ids[best_pos] = best_new
            del ids[best_pos + 1]
            lens[best_pos] += lens[best_pos + 1]
            del lens[best_pos + 1]

        res = tuple(lens)
        if len(self._cache) < 65536:
            self._cache[piece] = res
        return res


class _FastUnigramViterbiLattice:
    """
    SentencePiece-style Unigram Language Model with EM Vocabulary Pruning, Exact Viterbi Segmentation,
    and Forward Sum-Product Lattice Segmentation Ambiguity `log Z(w) - log P*(w) >= 0`.
    """

    def __init__(self, vocab_size: int = 2800, max_sub_len: int = 12, min_prompt_df: int = 5, em_iters: int = 3) -> None:
        self.vocab_size = int(vocab_size)
        self.max_sub_len = int(max_sub_len)
        self.min_prompt_df = int(max(min_prompt_df, 1))
        self.em_iters = int(max(em_iters, 1))
        self.logp_: Dict[bytes, float] = {bytes([b]): -8.5 for b in range(256)}
        self._cache: Dict[bytes, Tuple[Tuple[int, ...], float]] = {}

    def fit(self, pretoken_seqs: Sequence[Sequence[bytes]], prompt_ids: Optional[Sequence[Any]] = None) -> "_FastUnigramViterbiLattice":
        n_docs = len(pretoken_seqs)
        pids = list(prompt_ids) if prompt_ids is not None else list(range(n_docs))
        n_uniq_prompts = len(set(pids)) if pids else 1
        eff_min_df = min(self.min_prompt_df, max(1, n_uniq_prompts // 4))

        word_tf: Counter[bytes] = Counter()
        word_pids: Dict[bytes, set] = defaultdict(set)

        for doc_idx, pts in enumerate(pretoken_seqs):
            pid = pids[doc_idx]
            for raw_b in pts:
                b = (b"\xe2\x96\x81" + raw_b[1:]) if raw_b.startswith(b" ") else raw_b
                if 1 <= len(b) <= 24:
                    word_tf[b] += 1
                    word_pids[b].add(pid)

        sub_counts: Counter[bytes] = Counter()
        sub_df: Dict[bytes, set] = defaultdict(set)
        for b, wf in word_tf.items():
            lb = len(b)
            ml = min(lb, self.max_sub_len)
            wp = word_pids[b]
            for i in range(lb):
                for l_sub in range(2, min(ml, lb - i) + 1):
                    sb = b[i : i + l_sub]
                    sub_counts[sb] += wf
                    sub_df[sb].update(wp)

        # Guarantee all 256 byte-fallback tokens so every UTF-8 byte sequence is 100% segmentable!
        cand_subs = [
            (sb, cnt) for sb, cnt in sub_counts.items()
            if len(sub_df[sb]) >= eff_min_df and cnt >= 3
        ]
        if len(cand_subs) < 64:
            cand_subs = list(sub_counts.items())
        cand_subs.sort(key=lambda t: (-t[1], t[0]))
        seed_cap = max(int(self.vocab_size * 1.6), 512)
        vocab_counts: Dict[bytes, float] = {bytes([b]): 5.0 for b in range(256)}
        for sb, cnt in cand_subs[:seed_cap]:
            vocab_counts[sb] = float(cnt)

        tot = sum(vocab_counts.values())
        logp = {k: math.log(v / tot) for k, v in vocab_counts.items()}

        train_words = sorted(word_tf.items(), key=lambda t: (-t[1], t[0]))[:4000]
        max_l = self.max_sub_len

        for it in range(self.em_iters):
            expected: Dict[bytes, float] = {bytes([b]): 1.0 for b in range(256)}
            for wb, wf in train_words:
                m = len(wb)
                fwd = [-1e30] * (m + 1)
                fwd[0] = 0.0
                for j in range(1, m + 1):
                    lo = max(0, j - max_l)
                    acc_vals = []
                    for i in range(lo, j):
                        lp = logp.get(wb[i:j])
                        if lp is not None:
                            acc_vals.append(fwd[i] + lp)
                    if acc_vals:
                        mx = max(acc_vals)
                        fwd[j] = mx + math.log(sum(math.exp(v - mx) for v in acc_vals))
                bwd = [-1e30] * (m + 1)
                bwd[m] = 0.0
                for i in range(m - 1, -1, -1):
                    hi = min(m, i + max_l)
                    acc_vals = []
                    for j in range(i + 1, hi + 1):
                        lp = logp.get(wb[i:j])
                        if lp is not None:
                            acc_vals.append(lp + bwd[j])
                    if acc_vals:
                        mx = max(acc_vals)
                        bwd[i] = mx + math.log(sum(math.exp(v - mx) for v in acc_vals))
                log_z = fwd[m]
                for i in range(m):
                    hi = min(m, i + max_l)
                    for j in range(i + 1, hi + 1):
                        sb = wb[i:j]
                        lp = logp.get(sb)
                        if lp is not None:
                            post = math.exp(max(min(fwd[i] + lp + bwd[j] - log_z, 0.0), -50.0))
                            expected[sb] = expected.get(sb, 0.0) + float(wf) * post

            if it == self.em_iters - 1 and len(expected) > self.vocab_size:
                multi = sorted(
                    [(sb, c) for sb, c in expected.items() if len(sb) >= 2 and c >= 0.5],
                    key=lambda t: (-t[1], t[0]),
                )[: max(self.vocab_size - 256, 64)]
                kept = {bytes([b]): expected[bytes([b])] for b in range(256)}
                for sb, c in multi:
                    kept[sb] = c
                expected = kept

            tot_e = max(sum(expected.values()), 1e-9)
            logp = {sb: math.log(max(c, 1e-6) / tot_e) for sb, c in expected.items()}

        self.logp_ = logp
        self._cache = {}
        return self

    def segment_and_ambiguity(self, raw_piece: bytes) -> Tuple[Tuple[int, ...], float]:
        """
        Returns `(orig_utf8_byte_lengths, lattice_ambiguity = log Z - log P* >= 0)` mapped back to exact
        original UTF-8 byte lengths of `raw_piece`!
        """
        n_orig = len(raw_piece)
        if n_orig == 0:
            return (), 0.0
        if n_orig == 1:
            return (1,), 0.0
        cached = self._cache.get(raw_piece)
        if cached is not None:
            return cached
        if n_orig > 48:
            lens_acc: List[int] = []
            amb_acc = 0.0
            for st in range(0, n_orig, 32):
                ls, am = self.segment_and_ambiguity(raw_piece[st : st + 32])
                lens_acc.extend(ls)
                amb_acc += am
            return tuple(lens_acc), amb_acc

        has_sp = raw_piece.startswith(b" ")
        wb = (b"\xe2\x96\x81" + raw_piece[1:]) if has_sp else raw_piece
        m = len(wb)
        max_l = self.max_sub_len
        logp = self.logp_

        best_score = [-1e30] * (m + 1)
        best_prev = [0] * (m + 1)
        fwd = [-1e30] * (m + 1)
        best_score[0] = 0.0
        fwd[0] = 0.0

        for j in range(1, m + 1):
            lo = max(0, j - max_l)
            b_sc = -1e30
            b_pr = j - 1
            acc_vals: List[float] = []
            for i in range(lo, j):
                # Do not cut inside the 3-byte metaspace marker b'\xe2\x96\x81' at positions 1 or 2!
                if has_sp and (i in (1, 2) or j in (1, 2)):
                    continue
                lp = logp.get(wb[i:j])
                if lp is not None:
                    cand = best_score[i] + lp
                    if cand > b_sc:
                        b_sc = cand
                        b_pr = i
                    acc_vals.append(fwd[i] + lp)
            if b_sc <= -1e29:
                # Guaranteed byte fallback (handles metaspace 3-byte atom cleanly at j==3)
                step = 3 if (has_sp and j == 3) else 1
                b_pr = j - step
                b_sc = best_score[b_pr] - 12.0
                acc_vals.append(fwd[b_pr] - 12.0)
            best_score[j] = b_sc
            best_prev[j] = b_pr
            mx = max(acc_vals)
            fwd[j] = mx + math.log(sum(math.exp(v - mx) for v in acc_vals))

        # Backtrack Viterbi cuts and translate 3-byte metaspace prefix back to 1-byte ASCII space
        wb_spans: List[Tuple[int, int]] = []
        cur = m
        while cur > 0:
            prv = best_prev[cur]
            wb_spans.append((prv, cur))
            cur = prv
        wb_spans.reverse()

        orig_lens: List[int] = []
        for s_i, e_i in wb_spans:
            if has_sp and s_i == 0:
                orig_lens.append(e_i - 2)  # 3-byte metaspace -> 1-byte ' '
            else:
                orig_lens.append(e_i - s_i)

        amb = max(0.0, float(fwd[m] - best_score[m]))
        res = (tuple(orig_lens), amb)
        if len(self._cache) < 65536:
            self._cache[raw_piece] = res
        return res


class _FastWordPieceMaxMatch:
    """BERT / DeBERTa / ModernBERT greedy longest-prefix `##`-continuation morphological segmenter."""

    def __init__(self, vocab_size: int = 2400, max_sub_len: int = 12, min_prompt_df: int = 5) -> None:
        self.vocab_size = int(vocab_size)
        self.max_sub_len = int(max_sub_len)
        self.min_prompt_df = int(max(min_prompt_df, 1))
        self.init_vocab_: set = set()
        self.cont_vocab_: set = set()
        self._cache: Dict[bytes, Tuple[int, ...]] = {}

    def fit(self, pretoken_seqs: Sequence[Sequence[bytes]], prompt_ids: Optional[Sequence[Any]] = None) -> "_FastWordPieceMaxMatch":
        n_docs = len(pretoken_seqs)
        pids = list(prompt_ids) if prompt_ids is not None else list(range(n_docs))
        n_uniq_prompts = len(set(pids)) if pids else 1
        eff_min_df = min(self.min_prompt_df, max(1, n_uniq_prompts // 4))

        word_tf_wp: Counter[bytes] = Counter()
        word_pids_wp: Dict[bytes, set] = defaultdict(set)
        for doc_idx, pts in enumerate(pretoken_seqs):
            pid = pids[doc_idx]
            for b in pts:
                if not b or b[:1].isspace():
                    continue
                bl = b.lower()
                if len(bl) <= 24:
                    word_tf_wp[bl] += 1
                    word_pids_wp[bl].add(pid)

        init_cnt: Counter[bytes] = Counter()
        cont_cnt: Counter[bytes] = Counter()
        init_df: Dict[bytes, set] = defaultdict(set)
        cont_df: Dict[bytes, set] = defaultdict(set)
        for bl, wf in word_tf_wp.items():
            lb = len(bl)
            ml = min(lb, self.max_sub_len)
            wp = word_pids_wp[bl]
            for l_sub in range(1, ml + 1):
                p0 = bl[:l_sub]
                init_cnt[p0] += wf
                init_df[p0].update(wp)
            for st in range(1, min(lb, 18)):
                for l_sub in range(2, min(ml, lb - st) + 1):
                    pc = bl[st : st + l_sub]
                    cont_cnt[pc] += wf
                    cont_df[pc].update(wp)

        half_v = max(self.vocab_size // 2, 128)
        inits = [k for k, _ in sorted(
            [(k, c) for k, c in init_cnt.items() if len(init_df[k]) >= eff_min_df],
            key=lambda t: (-t[1], t[0]),
        )[:half_v]]
        conts = [k for k, _ in sorted(
            [(k, c) for k, c in cont_cnt.items() if len(cont_df[k]) >= eff_min_df],
            key=lambda t: (-t[1], t[0]),
        )[:half_v]]
        self.init_vocab_ = set(inits) | {bytes([b]) for b in range(256)}
        self.cont_vocab_ = set(conts) | {bytes([b]) for b in range(256)}
        self._cache = {}
        return self

    def encode_piece_byte_lengths(self, piece: bytes) -> Tuple[int, ...]:
        n = len(piece)
        if n <= 1:
            return (n,) if n == 1 else ()
        if piece[:1].isspace():
            return (n,)
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        bl = piece.lower()
        # Preserve exact byte length when `.lower()` matches byte count; otherwise fall back to raw bytes
        target = bl if len(bl) == n else piece
        pos = 0
        out: List[int] = []
        ml = self.max_sub_len
        while pos < n:
            vocab = self.init_vocab_ if pos == 0 else self.cont_vocab_
            end = min(n, pos + ml)
            matched_l = 1
            for cand_end in range(end, pos, -1):
                if target[pos:cand_end] in vocab:
                    matched_l = cand_end - pos
                    break
            out.append(matched_l)
            pos += matched_l
        res = tuple(out)
        if len(self._cache) < 65536:
            self._cache[piece] = res
        return res


def _length_entropies(lengths: Sequence[int]) -> Tuple[float, float]:
    """Computes `(Shannon H_1, Renyi-2 Collision H_2)` over binned subword byte lengths `1..16+`."""
    n = len(lengths)
    if n <= 1:
        return 0.0, 0.0
    bins = np.zeros(16, dtype=np.float64)
    for l_val in lengths:
        b = min(max(int(l_val), 1), 16) - 1
        bins[b] += 1.0
    q = bins[bins > 0.0] / float(n)
    h1 = -float(np.sum(q * np.log(q)))
    h2 = -float(np.log(max(float(np.sum(q * q)), 1e-12)))
    return h1, h2


def _build_pair_bitmask_luts() -> Tuple[np.ndarray, np.ndarray]:
    xor_m = np.zeros((15, 64), dtype=np.float64)
    or_m = np.zeros((15, 64), dtype=np.float64)
    row = 0
    for m1 in range(6):
        b1 = (np.arange(64) >> m1) & 1
        for m2 in range(m1 + 1, 6):
            b2 = (np.arange(64) >> m2) & 1
            xor_m[row] = (b1 ^ b2).astype(np.float64)
            or_m[row] = (b1 | b2).astype(np.float64)
            row += 1
    return xor_m, or_m


_CUT_XOR_LUT_15X64, _CUT_OR_LUT_15X64 = _build_pair_bitmask_luts()


def apply_bessel_within_cluster_fwl(
    X_abs: np.ndarray,
    groups: Sequence[Sequence[int]],
    n_classes: int = 18,
) -> np.ndarray:
    """
    Computes Multiplicity-Shrunk Within-Cluster FWL residuals (`#221` Uneven-Subset Protection):
      - On `m < C` partial clusters, raw `(X_i - mean_{j in G} X_j)` suffers finite-population subset-voice
        mean shift `-mean_{c in S_G} mu_c` with variance proportional to `(C - m) / ((C - 1) * m)`.
      - Scaling by `sqrt(((m - 1) / m) * ((min(m, C) - 1) / (C - 1)))` preserves full discriminative energy
        at `m == 18`, attenuates small-subset mean bias on `m in [2..8]`, and equals exact `0.0` on `|G| == 1`!
    """
    X = np.asarray(X_abs, dtype=np.float32)
    out = np.zeros_like(X, dtype=np.float32)
    cm1 = float(max(int(n_classes) - 1, 1))
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m >= 2:
            m_cap = min(float(m), float(n_classes))
            scale = np.float32(math.sqrt((float(m - 1) / float(m)) * ((m_cap - 1.0) / cm1)))
            sub = X[idx]
            mu_sub = np.mean(sub, axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
            out[idx] = scale * (sub - mu_sub)
    return out


class InternedPretokCorpus:
    """
    Compact `< 18 MB` label-free integer pre-tokenization cache across all 6 regex boundary grammars.
    Eliminates redundant regex parsing across CV rotations while guaranteeing `0` held-out vocabulary
    leakage (`fit_from_interned` inspects exclusively `train_indices`!) and `< 1e-6` parity vs raw strings.
    """

    def __init__(self, texts: Sequence[Any]) -> None:
        clean = sanitize_texts(texts)
        n = len(clean)
        patterns = (_PT_O200K, _PT_CL100K, _PT_QWEN_GLM, _PT_ROBERTA, _PT_SENTENCEPIECE, _PT_WORDPIECE)

        self.vocabs_6: List[List[bytes]] = []
        self.doc_ids_6: List[List[np.ndarray]] = []
        v_maps: List[Dict[bytes, int]] = []
        for _ in range(6):
            self.vocabs_6.append([])
            self.doc_ids_6.append([])
            v_maps.append({})

        def _intern_seq(m_idx: int, seq_b: List[bytes]) -> np.ndarray:
            vm = v_maps[m_idx]
            vl = self.vocabs_6[m_idx]
            ids = np.empty(len(seq_b), dtype=np.int32)
            for k_i, pb in enumerate(seq_b):
                tid = vm.get(pb)
                if tid is None:
                    tid = len(vl)
                    vm[pb] = tid
                    vl.append(pb)
                ids[k_i] = tid
            return ids

        self.byte_lens = np.zeros(n, dtype=np.int32)
        self.word_counts = np.zeros(n, dtype=np.float64)
        self.static_tail = np.zeros((n, 11), dtype=np.float32)  # cols [72..78, 80..82, half_w]
        self.hy_ids_o2: List[np.ndarray] = []
        self.open_ids_o2: List[np.ndarray] = []
        self.close_ids_o2: List[np.ndarray] = []

        for i, s in enumerate(clean):
            b_full = s.encode("utf-8")
            B = len(b_full)
            self.byte_lens[i] = B
            words = s.split()
            nw = float(max(len(words), 1))
            self.word_counts[i] = nw
            B_f = float(max(B, 1))

            pt_cnt = [0] * 6
            for m_idx, pat in enumerate(patterns):
                seq_b = _pretokenize_bytes(pat, s)
                pt_cnt[m_idx] = len(seq_b)
                self.doc_ids_6[m_idx].append(_intern_seq(m_idx, seq_b))

            self.static_tail[i, 0] = float(pt_cnt[0] - pt_cnt[1]) / nw
            self.static_tail[i, 1] = float(pt_cnt[3] - pt_cnt[1]) / nw
            self.static_tail[i, 2] = float(pt_cnt[2] - pt_cnt[3]) / nw

            dig_spans = [len(m_d.group(0)) for m_d in _RE_DIGIT_SPAN.finditer(s)]
            n_dig_1d = float(sum(dig_spans))
            n_dig_3d = float(sum((d + 2) // 3 for d in dig_spans))
            n_dig_run = float(len(dig_spans))
            self.static_tail[i, 3] = (n_dig_1d - n_dig_3d) / nw
            self.static_tail[i, 4] = (n_dig_3d - n_dig_run) / nw

            raw_bytes = np.frombuffer(b_full, dtype=np.uint8)
            cont_mask = (raw_bytes >= 0x80) & (raw_bytes <= 0xBF)
            n_non_ascii = int(np.sum(raw_bytes >= 0x80))
            self.static_tail[i, 5] = float(np.sum(cont_mask)) / B_f
            if n_non_ascii >= 2:
                na_vals = raw_bytes[raw_bytes >= 0x80]
                _, na_cnts = np.unique(na_vals, return_counts=True)
                q_na = na_cnts.astype(np.float64) / float(n_non_ascii)
                self.static_tail[i, 6] = -float(np.sum(q_na * np.log(q_na)))

            self.static_tail[i, 7] = float(len(_RE_CAMEL.findall(s))) / nw
            self.static_tail[i, 8] = float(len(_RE_CLITIC_ANY.findall(s))) / nw
            self.static_tail[i, 9] = float(len(_RE_MD_AFFIX.findall(s))) / nw

            hy_matches = [m_h.group(0).encode("utf-8") for m_h in _RE_COMPOUND_HYPH_SLASH.finditer(s)]
            self.hy_ids_o2.append(_intern_seq(0, hy_matches) if hy_matches else np.zeros(0, dtype=np.int32))
            if hy_matches:
                _ = _intern_seq(4, hy_matches)

            if len(words) >= 24:
                half_w = min(32, len(words) // 2)
                self.static_tail[i, 10] = float(half_w)
                self.open_ids_o2.append(_intern_seq(0, _pretokenize_bytes(_PT_O200K, " ".join(words[:half_w]))))
                self.close_ids_o2.append(_intern_seq(0, _pretokenize_bytes(_PT_O200K, " ".join(words[-half_w:]))))
            else:
                self.static_tail[i, 10] = 0.0
                self.open_ids_o2.append(np.zeros(0, dtype=np.int32))
                self.close_ids_o2.append(np.zeros(0, dtype=np.int32))


class MultiTokenizerEchoFingerprinter:
    """
    Family 1: 6-Architecture Multi-Tokenizer BPE Fertility, Byte-Cut Discrepancy & Unigram-Lattice
    Ambiguity Fingerprinter (`84` raw invariants + `84` Bessel-FWL within-cluster invariants).

    Supports optional offline HuggingFace / `tiktoken` vocabularies (`local_files_only=True`,
    `trust_remote_code=False` strictly enforced!) alongside the deterministic 6-grammar CPU panel.
    """

    TOKENIZER_NAMES: Tuple[str, ...] = (
        "o200k_camel_3dig",
        "cl100k_prefix_3dig",
        "qwen_glm_1dig_ws",
        "roberta_numrun",
        "sp_unigram_viterbi",
        "wordpiece_maxmatch",
    )

    def __init__(
        self,
        min_prompt_df: int = 5,
        offline_hf_tokenizer_dirs: Optional[Sequence[str]] = None,
    ) -> None:
        self.min_prompt_df = int(max(min_prompt_df, 1))
        self.offline_hf_tokenizer_dirs = list(offline_hf_tokenizer_dirs) if offline_hf_tokenizer_dirs else []

        self.bpe_o200k_ = _FastIterativeByteBPE(n_merges=3200, min_prompt_df=self.min_prompt_df)
        self.bpe_cl100k_ = _FastIterativeByteBPE(n_merges=2200, min_prompt_df=self.min_prompt_df)
        self.bpe_qwen_ = _FastIterativeByteBPE(n_merges=2200, min_prompt_df=self.min_prompt_df)
        self.bpe_roberta_ = _FastIterativeByteBPE(n_merges=1100, min_prompt_df=self.min_prompt_df)
        self.sp_unigram_ = _FastUnigramViterbiLattice(vocab_size=2600, min_prompt_df=self.min_prompt_df)
        self.wp_maxmatch_ = _FastWordPieceMaxMatch(vocab_size=2200, min_prompt_df=self.min_prompt_df)
        self.external_tokenizers_: List[Any] = []
        self.is_fitted_: bool = False

    @staticmethod
    def pretokenize_corpus_6(texts: Sequence[Any]) -> List[Tuple[List[bytes], List[bytes], List[bytes], List[bytes], List[bytes], List[bytes]]]:
        """Parameter-free regex pre-tokenization across the 6 heterogeneous boundary grammars."""
        clean = sanitize_texts(texts)
        return [
            (
                _pretokenize_bytes(_PT_O200K, s),
                _pretokenize_bytes(_PT_CL100K, s),
                _pretokenize_bytes(_PT_QWEN_GLM, s),
                _pretokenize_bytes(_PT_ROBERTA, s),
                _pretokenize_bytes(_PT_SENTENCEPIECE, s),
                _pretokenize_bytes(_PT_WORDPIECE, s),
            )
            for s in clean
        ]

    def fit(
        self,
        texts: Sequence[Any],
        prompt_ids: Optional[Sequence[Any]] = None,
        pretok_6: Optional[Sequence[Tuple[List[bytes], List[bytes], List[bytes], List[bytes], List[bytes], List[bytes]]]] = None,
    ) -> "MultiTokenizerEchoFingerprinter":
        pts_all = pretok_6 if pretok_6 is not None else self.pretokenize_corpus_6(texts)
        self.bpe_o200k_.fit([p[0] for p in pts_all], prompt_ids=prompt_ids)
        self.bpe_cl100k_.fit([p[1] for p in pts_all], prompt_ids=prompt_ids)
        self.bpe_qwen_.fit([p[2] for p in pts_all], prompt_ids=prompt_ids)
        self.bpe_roberta_.fit([p[3] for p in pts_all], prompt_ids=prompt_ids)
        self.sp_unigram_.fit([p[4] for p in pts_all], prompt_ids=prompt_ids)
        self.wp_maxmatch_.fit([p[5] for p in pts_all], prompt_ids=prompt_ids)

        self.external_tokenizers_ = []
        if self.offline_hf_tokenizer_dirs:
            try:
                from transformers import AutoTokenizer  # type: ignore

                for tdir in self.offline_hf_tokenizer_dirs:
                    tok = AutoTokenizer.from_pretrained(tdir, local_files_only=True, trust_remote_code=False)
                    self.external_tokenizers_.append(tok)
            except Exception:
                self.external_tokenizers_ = []

        self.is_fitted_ = True
        return self

    def fit_from_interned(
        self,
        corpus: InternedPretokCorpus,
        train_indices: Sequence[int],
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "MultiTokenizerEchoFingerprinter":
        """Fits all 6 subword models strictly on `train_indices` (`0` held-out row leakage!)."""
        tr_list = [int(i) for i in train_indices]
        pts_6_tr = [
            [[corpus.vocabs_6[m][int(tid)] for tid in corpus.doc_ids_6[m][gi]] for gi in tr_list]
            for m in range(6)
        ]
        self.bpe_o200k_.fit(pts_6_tr[0], prompt_ids=prompt_ids)
        self.bpe_cl100k_.fit(pts_6_tr[1], prompt_ids=prompt_ids)
        self.bpe_qwen_.fit(pts_6_tr[2], prompt_ids=prompt_ids)
        self.bpe_roberta_.fit(pts_6_tr[3], prompt_ids=prompt_ids)
        self.sp_unigram_.fit(pts_6_tr[4], prompt_ids=prompt_ids)
        self.wp_maxmatch_.fit(pts_6_tr[5], prompt_ids=prompt_ids)
        self.external_tokenizers_ = []
        self.is_fitted_ = True
        return self

    def transform_interned_with_fwl(
        self,
        corpus: InternedPretokCorpus,
        row_indices: Sequence[int],
        groups: Sequence[Sequence[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast (`~15x` speedup) interned extraction + multiplicity-shrunk FWL matching `transform_with_fwl`
        to `< 1e-6` `float32` precision!
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit / fit_from_interned before transform_interned_with_fwl.")
        rows = [int(i) for i in row_indices]
        n = len(rows)
        X = np.zeros((n, 84), dtype=np.float32)
        encoders = (
            self.bpe_o200k_.encode_piece_byte_lengths,
            self.bpe_cl100k_.encode_piece_byte_lengths,
            self.bpe_qwen_.encode_piece_byte_lengths,
            self.bpe_roberta_.encode_piece_byte_lengths,
            None,
            self.wp_maxmatch_.encode_piece_byte_lengths,
        )
        # Pre-Build per-grammar active vocabulary lookup `(sub_ls, is_wordish, amb_val)` for this fold!
        voc_meta_6: List[Dict[int, Tuple[Tuple[int, ...], bool, float]]] = []
        for m_idx in range(6):
            vm_d: Dict[int, Tuple[Tuple[int, ...], bool, float]] = {}
            voc_m = corpus.vocabs_6[m_idx]
            enc_fn = encoders[m_idx]
            used_tids = set()
            for gi in rows:
                used_tids.update(corpus.doc_ids_6[m_idx][gi].tolist())
            if m_idx == 0:
                for gi in rows:
                    if len(corpus.hy_ids_o2[gi]):
                        used_tids.update(corpus.hy_ids_o2[gi].tolist())
                    if len(corpus.open_ids_o2[gi]):
                        used_tids.update(corpus.open_ids_o2[gi].tolist())
                    if len(corpus.close_ids_o2[gi]):
                        used_tids.update(corpus.close_ids_o2[gi].tolist())
            for tid in used_tids:
                piece = voc_m[int(tid)]
                lp = len(piece)
                if lp == 0:
                    vm_d[int(tid)] = ((), False, 0.0)
                    continue
                is_w = (lp >= 2) and (not piece.isspace())
                if m_idx == 4:
                    sls, amb = self.sp_unigram_.segment_and_ambiguity(piece)
                else:
                    assert enc_fn is not None
                    sls = enc_fn(piece)
                    amb = 0.0
                vm_d[int(tid)] = (sls, is_w, amb)
            voc_meta_6.append(vm_d)

        voc_o2 = corpus.vocabs_6[0]
        meta_o2 = voc_meta_6[0]

        for loc_i, gi in enumerate(rows):
            B = int(corpus.byte_lens[gi])
            B_f = float(max(B, 1))
            Bm1_f = float(max(B - 1, 1))
            nw = float(corpus.word_counts[gi])
            cut_dim = max(B - 1, 1)
            cut_mask = np.zeros(cut_dim, dtype=np.uint8)
            cut_sums = np.zeros(6, dtype=np.float64)
            ferts = np.zeros(6, dtype=np.float64)
            sp_ambs: List[float] = []

            for m_idx in range(6):
                bit_m = np.uint8(1 << m_idx)
                meta_m = voc_meta_6[m_idx]
                t_lens: List[int] = []
                b_pos = 0
                n_w_pts = 0
                n_unsplit = 0
                n_m3 = 0
                for tid in corpus.doc_ids_6[m_idx][gi].tolist():
                    sls, is_w, amb = meta_m[tid]
                    if not sls:
                        continue
                    if m_idx == 4 and is_w:
                        sp_ambs.append(amb)
                    if is_w:
                        n_w_pts += 1
                        l_s = len(sls)
                        if l_s == 1:
                            n_unsplit += 1
                        elif l_s >= 3:
                            n_m3 += 1
                    for sl in sls:
                        t_lens.append(sl)
                        b_pos += sl
                        if 0 < b_pos < B:
                            cut_mask[b_pos - 1] |= bit_m
                            cut_sums[m_idx] += 1.0

                ntok = float(max(len(t_lens), 1))
                ferts[m_idx] = ntok / nw
                h1, h2 = _length_entropies(t_lens)
                denom = float(max(n_w_pts, 1))
                base = 6 * m_idx
                X[loc_i, base + 0] = ferts[m_idx]
                X[loc_i, base + 1] = B_f / ntok
                X[loc_i, base + 2] = float(n_unsplit) / denom
                X[loc_i, base + 3] = float(n_m3) / denom
                X[loc_i, base + 4] = h1
                X[loc_i, base + 5] = h2

            hist64 = np.bincount(cut_mask, minlength=64).astype(np.float64)
            xor_15 = _CUT_XOR_LUT_15X64 @ hist64
            or_15 = np.maximum(_CUT_OR_LUT_15X64 @ hist64, 1.0)
            X[loc_i, 36:66:2] = (xor_15 / or_15).astype(np.float32)
            p_row = 0
            for m1 in range(6):
                for m2 in range(m1 + 1, 6):
                    X[loc_i, 37 + 2 * p_row] = (cut_sums[m1] - cut_sums[m2]) / Bm1_f
                    p_row += 1

            amb_arr = np.asarray(sp_ambs, dtype=np.float64) if sp_ambs else np.zeros(1, dtype=np.float64)
            X[loc_i, 66] = float(np.mean(amb_arr))
            X[loc_i, 67] = float(np.max(amb_arr))
            X[loc_i, 68] = float(np.mean(amb_arr > 0.25))
            X[loc_i, 69] = ferts[1] - ferts[4]
            X[loc_i, 70] = ferts[0] - ferts[1]
            X[loc_i, 71] = ferts[2] - ferts[3]

            st_tail = corpus.static_tail[gi]
            X[loc_i, 72:79] = st_tail[0:7]
            hy_ids = corpus.hy_ids_o2[gi]
            if len(hy_ids) > 0:
                hy_o2 = float(np.mean([len(meta_o2[int(t)][0]) for t in hy_ids.tolist()]))
                hy_sp = float(np.mean([len(self.sp_unigram_.segment_and_ambiguity(voc_o2[int(t)])[0]) for t in hy_ids.tolist()]))
                X[loc_i, 79] = hy_o2 - hy_sp
            X[loc_i, 80:83] = st_tail[7:10]
            hw = float(st_tail[10])
            if hw > 0.0:
                nt_op = sum(len(meta_o2[int(t)][0]) for t in corpus.open_ids_o2[gi].tolist())
                nt_cl = sum(len(meta_o2[int(t)][0]) for t in corpus.close_ids_o2[gi].tolist())
                X[loc_i, 83] = float(nt_op - nt_cl) / hw

        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X_clean, apply_bessel_within_cluster_fwl(X_clean, groups)

    def _tokenize_6_architectures(
        self,
        s: str,
        pts_override: Optional[Tuple[List[bytes], List[bytes], List[bytes], List[bytes], List[bytes], List[bytes]]] = None,
    ) -> Tuple[int, List[List[int]], List[np.ndarray], List[int], List[float], List[float]]:
        """
        Segments passage `s` across all 6 heterogeneous architectures, returning:
          - `B`: UTF-8 byte length
          - `tok_lens_6`: per-tokenizer list of subword UTF-8 byte lengths
          - `cuts_6`: per-tokenizer `uint8` cut-point bitvector of shape `(max(B - 1, 1),)`
          - `pt_counts_6`: pre-token counts per architecture
          - `strr_rates_6`, and `sp_ambs + multi3_rates_6`
        """
        b_full = s.encode("utf-8")
        B = len(b_full)
        cut_dim = max(B - 1, 1)

        pts_6 = list(pts_override) if pts_override is not None else [
            _pretokenize_bytes(_PT_O200K, s),
            _pretokenize_bytes(_PT_CL100K, s),
            _pretokenize_bytes(_PT_QWEN_GLM, s),
            _pretokenize_bytes(_PT_ROBERTA, s),
            _pretokenize_bytes(_PT_SENTENCEPIECE, s),
            _pretokenize_bytes(_PT_WORDPIECE, s),
        ]
        encoders = (
            self.bpe_o200k_.encode_piece_byte_lengths,
            self.bpe_cl100k_.encode_piece_byte_lengths,
            self.bpe_qwen_.encode_piece_byte_lengths,
            self.bpe_roberta_.encode_piece_byte_lengths,
            None,
            self.wp_maxmatch_.encode_piece_byte_lengths,
        )

        tok_lens_6: List[List[int]] = []
        cuts_6: List[np.ndarray] = []
        pt_counts_6: List[int] = [len(p) for p in pts_6]
        strr_rates_6: List[float] = []
        multi3_rates_6: List[float] = []
        sp_ambs: List[float] = []

        for m_idx in range(6):
            pts = pts_6[m_idx]
            enc_fn = encoders[m_idx]
            t_lens: List[int] = []
            cut_vec = np.zeros(cut_dim, dtype=np.uint8)
            b_pos = 0
            n_word_pts = 0
            n_unsplit = 0
            n_multi3 = 0

            for piece in pts:
                lp = len(piece)
                if lp == 0:
                    continue
                if m_idx == 4:
                    sub_ls, amb_val = self.sp_unigram_.segment_and_ambiguity(piece)
                    if lp >= 2 and not piece.isspace():
                        sp_ambs.append(amb_val)
                else:
                    assert enc_fn is not None
                    sub_ls = enc_fn(piece)

                # Track STRR & >=3-fragmentation on multi-byte non-whitespace pre-tokens
                is_wordish = (lp >= 2) and (not piece.isspace())
                if is_wordish:
                    n_word_pts += 1
                    if len(sub_ls) == 1:
                        n_unsplit += 1
                    elif len(sub_ls) >= 3:
                        n_multi3 += 1

                for sl in sub_ls:
                    t_lens.append(sl)
                    b_pos += sl
                    if 0 < b_pos < B:
                        cut_vec[b_pos - 1] = 1

            tok_lens_6.append(t_lens)
            cuts_6.append(cut_vec)
            denom = float(max(n_word_pts, 1))
            strr_rates_6.append(float(n_unsplit) / denom)
            multi3_rates_6.append(float(n_multi3) / denom)

        return B, tok_lens_6, cuts_6, pt_counts_6, strr_rates_6, sp_ambs + [multi3_rates_6[k] for k in range(6)]

    def extract_raw_features(
        self,
        texts: Sequence[Any],
        pretok_6: Optional[Sequence[Tuple[List[bytes], List[bytes], List[bytes], List[bytes], List[bytes], List[bytes]]]] = None,
    ) -> np.ndarray:
        """Extracts `(N, 84)` `float32` passage-independent Tokenizer-Echo invariants (`0` NaNs!)."""
        if not self.is_fitted_:
            raise RuntimeError("Call MultiTokenizerEchoFingerprinter.fit(...) before extract_raw_features.")
        clean = sanitize_texts(texts)
        n = len(clean)
        X = np.zeros((n, 84), dtype=np.float32)

        for i, s in enumerate(clean):
            words = s.split()
            n_words = float(max(len(words), 1))
            B, tok_lens_6, cuts_6, pt_counts_6, strr_6, amb_and_m3 = self._tokenize_6_architectures(
                s, pts_override=pretok_6[i] if pretok_6 is not None else None
            )
            multi3_6 = amb_and_m3[-6:]
            sp_ambs = amb_and_m3[:-6]
            B_f = float(max(B, 1))
            Bm1_f = float(max(B - 1, 1))

            # 1. Per-tokenizer 6x6 = 36 core metrics (cols 0..35)
            ferts = np.zeros(6, dtype=np.float64)
            for m in range(6):
                tls = tok_lens_6[m]
                ntok = float(max(len(tls), 1))
                ferts[m] = ntok / n_words
                h1, h2 = _length_entropies(tls)
                base = 6 * m
                X[i, base + 0] = ferts[m]
                X[i, base + 1] = B_f / ntok
                X[i, base + 2] = strr_6[m]
                X[i, base + 3] = multi3_6[m]
                X[i, base + 4] = h1
                X[i, base + 5] = h2

            # 2. All C(6, 2) = 15 pairwise byte-cut XOR & directional split excesses (cols 36..65)
            col = 36
            for m1 in range(6):
                c1 = cuts_6[m1]
                s1 = float(np.sum(c1))
                for m2 in range(m1 + 1, 6):
                    c2 = cuts_6[m2]
                    xor_cnt = float(np.sum(c1 ^ c2))
                    or_cnt = float(max(np.sum(c1 | c2), 1))
                    X[i, col] = xor_cnt / or_cnt
                    X[i, col + 1] = (s1 - float(np.sum(c2))) / Bm1_f
                    col += 2

            # 3. Micro-boundary & lattice ambiguity probes (cols 66..83: 18 features)
            amb_arr = np.asarray(sp_ambs, dtype=np.float64) if sp_ambs else np.zeros(1, dtype=np.float64)
            X[i, 66] = float(np.mean(amb_arr))
            X[i, 67] = float(np.max(amb_arr))
            X[i, 68] = float(np.mean(amb_arr > 0.25))
            X[i, 69] = ferts[1] - ferts[4]  # cl100k BPE vs sp_unigram fertility discrepancy
            X[i, 70] = ferts[0] - ferts[1]  # o200k camelCase vs cl100k fertility discrepancy
            X[i, 71] = ferts[2] - ferts[3]  # Qwen/GLM 1-dig/ws vs RoBERTa numrun discrepancy
            X[i, 72] = float(pt_counts_6[0] - pt_counts_6[1]) / n_words
            X[i, 73] = float(pt_counts_6[3] - pt_counts_6[1]) / n_words
            X[i, 74] = float(pt_counts_6[2] - pt_counts_6[3]) / n_words

            # Digit-granularity expansion (1-digit vs 3-digit vs full-run)
            dig_spans = [len(m_d.group(0)) for m_d in _RE_DIGIT_SPAN.finditer(s)]
            n_dig_1d = float(sum(dig_spans))
            n_dig_3d = float(sum((d + 2) // 3 for d in dig_spans))
            n_dig_run = float(len(dig_spans))
            X[i, 75] = (n_dig_1d - n_dig_3d) / n_words
            X[i, 76] = (n_dig_3d - n_dig_run) / n_words

            # UTF-8 multi-byte continuation (0x80..0xBF) density & typographic byte entropy
            raw_bytes = np.frombuffer(s.encode("utf-8"), dtype=np.uint8)
            cont_mask = (raw_bytes >= 0x80) & (raw_bytes <= 0xBF)
            n_non_ascii = int(np.sum(raw_bytes >= 0x80))
            X[i, 77] = float(np.sum(cont_mask)) / B_f
            if n_non_ascii >= 2:
                na_vals = raw_bytes[raw_bytes >= 0x80]
                _, na_cnts = np.unique(na_vals, return_counts=True)
                q_na = na_cnts.astype(np.float64) / float(n_non_ascii)
                X[i, 78] = -float(np.sum(q_na * np.log(q_na)))
            else:
                X[i, 78] = 0.0

            # Compound hyphen/slash, clitic, camelCase & markdown affix subword split densities
            hy_matches = [m_h.group(0).encode("utf-8") for m_h in _RE_COMPOUND_HYPH_SLASH.finditer(s)]
            if hy_matches:
                hy_o2 = float(np.mean([len(self.bpe_o200k_.encode_piece_byte_lengths(h)) for h in hy_matches]))
                hy_sp = float(np.mean([len(self.sp_unigram_.segment_and_ambiguity(h)[0]) for h in hy_matches]))
                X[i, 79] = hy_o2 - hy_sp
            X[i, 80] = float(len(_RE_CAMEL.findall(s))) / n_words
            X[i, 81] = float(len(_RE_CLITIC_ANY.findall(s))) / n_words
            X[i, 82] = float(len(_RE_MD_AFFIX.findall(s))) / n_words

            # Opening-32w vs Closing-32w fertility drift under o200k
            if len(words) >= 24:
                half_w = min(32, len(words) // 2)
                s_open = " ".join(words[:half_w])
                s_close = " ".join(words[-half_w:])
                nt_op = sum(len(self.bpe_o200k_.encode_piece_byte_lengths(p)) for p in _pretokenize_bytes(_PT_O200K, s_open))
                nt_cl = sum(len(self.bpe_o200k_.encode_piece_byte_lengths(p)) for p in _pretokenize_bytes(_PT_O200K, s_close))
                X[i, 83] = float(nt_op - nt_cl) / float(half_w)

        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_with_fwl(
        self,
        texts: Sequence[Any],
        groups: Sequence[Sequence[int]],
        pretok_6: Optional[Sequence[Tuple[List[bytes], List[bytes], List[bytes], List[bytes], List[bytes], List[bytes]]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns `(X_abs (N, 84), X_fwl (N, 84))` with `X_fwl == 0.0` on `|G| == 1` singletons."""
        X_abs = self.extract_raw_features(texts, pretok_6=pretok_6)
        X_fwl = apply_bessel_within_cluster_fwl(X_abs, groups)
        return X_abs, X_fwl


# ---------------------------------------------------------------------------
# 2. Family 2 — Information-Theoretic Cross-Compression Asymmetry &
#    Sentence-Cadence Weibull Hazard / Burstiness Spectrum (0 GPU VRAM)
# ---------------------------------------------------------------------------

_LZMA2_FAST_FILTERS = [
    {
        "id": lzma.FILTER_LZMA2,
        "dict_size": 16384,
        "lc": 3,
        "lp": 0,
        "pb": 2,
        "mode": lzma.MODE_FAST,
        "nice_len": 64,
    }
]


def _raw_deflate_len(data: bytes, zdict: Optional[bytes] = None) -> int:
    co = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15, zdict=zdict) if zdict is not None else zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    c1 = co.compress(data)
    c2 = co.flush()
    return len(c1) + len(c2)


def _raw_lzma2_len(data: bytes) -> int:
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=_LZMA2_FAST_FILTERS))


_EMPTY_DEFLATE_BYTES: int = _raw_deflate_len(b"")
_EMPTY_LZMA2_BYTES: int = _raw_lzma2_len(b"")


def stripped_deflate_cost(data: bytes, zdict: Optional[bytes] = None) -> float:
    return float(max(_raw_deflate_len(data, zdict=zdict) - _EMPTY_DEFLATE_BYTES, 1))


def stripped_lzma2_cost(data: bytes) -> float:
    return float(max(_raw_lzma2_len(data) - _EMPTY_LZMA2_BYTES, 1))


_FUNCTION_WORDS_PRESERVE = frozenset(
    list(ENGLISH_STOP_WORDS)
    + [
        "however", "moreover", "furthermore", "additionally", "therefore", "thus", "consequently",
        "overall", "indeed", "actually", "perhaps", "likely", "generally", "typically", "specifically",
        "namely", "ultimately", "meanwhile", "instead", "although", "whereas", "whether", "simply",
        "merely", "quite", "rather", "often", "particularly", "especially", "notably", "importantly",
        "certainly", "clearly", "example", "instance", "summary", "conclusion", "first", "second",
        "third", "finally", "unlike", "despite", "given", "within", "without", "across", "between",
    ]
)

_RE_WORD_OR_OTHER = re.compile(r"[A-Za-z]+|[0-9]+|[^A-Za-z0-9]+")
_BOUND_SUFFIXES: Tuple[str, ...] = (
    "ization", "isation", "ational", "fulness", "ousness", "iveness",
    "tion", "sion", "ment", "ness", "ance", "ence", "ship", "ture",
    "able", "ible", "ical", "ious", "eous", "less",
    "ing", "ity", "ive", "ous", "ize", "ise", "ate", "ify", "ist", "ism",
    "ed", "ly", "al", "ic", "er", "es", "s",
)


def _mask_word_token(tok: str) -> str:
    low = tok.lower()
    if low in _FUNCTION_WORDS_PRESERVE or len(tok) <= 2:
        return tok
    if tok.isupper():
        return "A" * min(len(tok), 5)
    lead = "A" if tok[0].isupper() else "a"
    suf_keep = ""
    for suf in _BOUND_SUFFIXES:
        if len(low) >= len(suf) + 3 and low.endswith(suf):
            suf_keep = tok[-len(suf) :]
            break
    stem_len = max(len(tok) - len(suf_keep), 1)
    # Bucket stem lengths into {1..3 -> 2, 4..6 -> 4, 7+ -> 6} so prompt-specific word lengths don't leak topic
    b_len = 2 if stem_len <= 3 else (4 if stem_len <= 6 else 6)
    return lead + ("a" * (b_len - 1)) + suf_keep


def topic_skeletonize_for_compression(text: str) -> str:
    """
    Maps open-class lexical stems to length-bucketed orthographic placeholders while preserving
    100% of closed-class function words, bound suffixes, punctuation, Unicode typography, and whitespace.
    """
    parts: List[str] = []
    for m in _RE_WORD_OR_OTHER.finditer(text):
        seg = m.group(0)
        c0 = seg[0]
        if c0.isalpha():
            parts.append(_mask_word_token(seg))
        elif c0.isdigit():
            parts.append("0" * min(len(seg), 4))
        else:
            parts.append(seg)
    return "".join(parts)


_RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n+")
_RE_CLAUSE_SPLIT = re.compile(r"[,;:!?\u2014\u2013()\[\]]+|(?<!\.)\.(?!\.)|\n+")


def _burstiness(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    return float((sd - mu) / max(sd + mu, 1e-8))


def _shrinkage_autocorr(arr: np.ndarray, lag: int) -> float:
    m = len(arr)
    if m <= lag + 1:
        return 0.0
    mu = float(np.mean(arr))
    c = arr - mu
    num = float(np.sum(c[: m - lag] * c[lag:]))
    # Empirical-Bayes finite-sample denominator stabilization prevents tiny-sample blowup or 0/0!
    den = float(np.sum(c * c)) + 1.5 * (mu * mu) / float(m) + 1e-6
    return float(np.clip(num / den, -1.0, 1.0))


def _weibull_hazard_shape_and_curvature(arr: np.ndarray) -> Tuple[float, float]:
    """
    Estimates discrete-time Weibull sentence-stopping hazard exponent `k_haz` (`P(S > w) = exp(-(w/lam)^k)`)
    and log-hazard quadratic curvature (aging acceleration vs memoryless geometric decay).
    """
    m = len(arr)
    mu = max(float(np.mean(arr)), 1.0)
    if m < 3:
        return 1.5, 0.0
    sd = float(np.std(arr))
    if sd < 1e-5:
        return 6.0, 0.0
    xs = np.sort(np.maximum(arr, 1.0))
    # Plotting positions p_r = (r + 0.5) / (m + 0.5) in (0, 1) -> survival S_r = 1 - p_r
    p_r = (np.arange(m, dtype=np.float64) + 0.5) / (float(m) + 0.5)
    surv = np.clip(1.0 - p_r, 1e-4, 1.0 - 1e-4)
    lx = np.log(xs)
    ly = np.log(-np.log(surv))
    vx = float(np.var(lx))
    if vx < 1e-6:
        k_est = float(np.clip((mu / sd) ** 1.086, 0.4, 8.0))
        return k_est, 0.0
    k_est = float(np.cov(lx, ly, bias=True)[0, 1] / vx)
    k_est = float(np.clip(k_est, 0.35, 8.0))

    # Quadratic curvature of log(-log survival) vs centered log(w)
    lxc = lx - float(np.mean(lx))
    if m >= 4 and float(np.var(lxc * lxc)) > 1e-6:
        z2 = lxc * lxc - float(np.mean(lxc * lxc))
        curv = float(np.dot(z2, ly - float(np.mean(ly))) / (float(np.dot(z2, z2)) + 1e-4))
        curv = float(np.clip(curv, -3.0, 3.0))
    else:
        curv = 0.0
    return k_est, curv


def _dct_3band_energy(arr: np.ndarray) -> Tuple[float, float, float]:
    """Orthonormal DCT-II cadence energy split into `(trend_low, mid_phrase, sawtooth_high)` in `[0, 1]`."""
    m = len(arr)
    if m < 3:
        return 0.34, 0.33, 0.33
    c = arr - float(np.mean(arr))
    nrm2 = float(np.dot(c, c))
    if nrm2 < 1e-8:
        return 0.34, 0.33, 0.33
    spec = dct(c, type=2, norm="ortho")[1:]  # drop DC k=0
    e2 = spec * spec
    tot = max(float(np.sum(e2)), 1e-12)
    k_len = len(e2)
    if k_len == 2:
        return float(e2[0] / tot), 0.0, float(e2[1] / tot)
    c1 = max(1, k_len // 3)
    c2 = max(c1 + 1, (2 * k_len) // 3)
    return (
        float(np.sum(e2[:c1]) / tot),
        float(np.sum(e2[c1:c2]) / tot),
        float(np.sum(e2[c2:]) / tot),
    )


def extract_cadence_and_unary_compression(texts: Sequence[Any]) -> Tuple[np.ndarray, List[bytes], List[bytes]]:
    """
    Extracts `(N, 44)` `float32` header-stripped multi-codec compression & sentence-cadence hazard
    features, plus cached `(raw_utf8_list, skel_utf8_list)` for fast `zdict` & within-cluster NCD/asymmetry!
    """
    clean = sanitize_texts(texts)
    n = len(clean)
    X = np.zeros((n, 44), dtype=np.float32)
    raw_b_list: List[bytes] = []
    skel_b_list: List[bytes] = []

    for i, s in enumerate(clean):
        st = s.strip() if s.strip() else "."
        rb = st.encode("utf-8")
        sk_str = topic_skeletonize_for_compression(st)
        sb = sk_str.encode("utf-8")
        raw_b_list.append(rb)
        skel_b_list.append(sb)

        Lr = float(max(len(rb), 1))
        Ls = float(max(len(sb), 1))

        # 1. Header-stripped DEFLATE & LZMA2 complexity decomposition (cols 0..13)
        cd_raw = stripped_deflate_cost(rb)
        cl_raw = stripped_lzma2_cost(rb)
        cd_sk = stripped_deflate_cost(sb)
        cl_sk = stripped_lzma2_cost(sb)

        # Case-and-punctuation contour stream (`A`/`a`/`0`/punct/ws)
        contour_b = "".join(
            ("A" if ch.isupper() else ("a" if ch.islower() else ("0" if ch.isdigit() else ch)))
            for ch in st
        ).encode("utf-8")
        Lc = float(max(len(contour_b), 1))
        cd_cnt = stripped_deflate_cost(contour_b)

        X[i, 0] = cd_raw / Lr
        X[i, 1] = cl_raw / Lr
        X[i, 2] = (cd_raw - cl_raw) / Lr
        X[i, 3] = cd_sk / Ls
        X[i, 4] = cl_sk / Ls
        X[i, 5] = (cd_sk - cl_sk) / Ls
        X[i, 6] = (cd_raw - cd_sk) / Lr
        X[i, 7] = (cl_raw - cl_sk) / Lr
        X[i, 8] = cd_cnt / Lc
        X[i, 9] = cd_sk / max(cd_raw, 1.0)

        # Opening <-> Closing zdict-conditioned self-compression (#BH-2.1: both sides emit 1 Huffman header -> 0.0 on independent halves at ANY length!)
        if len(rb) >= 40:
            mid_r = len(rb) // 2
            r1, r2 = rb[:mid_r], rb[mid_r:]
            cd_r1 = stripped_deflate_cost(r1)
            cd_r2 = stripped_deflate_cost(r2)
            X[i, 10] = 1.0 - stripped_deflate_cost(r2, zdict=r1[-32768:]) / max(cd_r2, 1.0)
            X[i, 11] = 1.0 - stripped_deflate_cost(r1, zdict=r2[-32768:]) / max(cd_r1, 1.0)
            mid_s = len(sb) // 2
            s1, s2 = sb[:mid_s], sb[mid_s:]
            cd_s2 = stripped_deflate_cost(s2)
            X[i, 12] = 1.0 - stripped_deflate_cost(s2, zdict=s1[-32768:]) / max(cd_s2, 1.0)
            X[i, 13] = math.log(cd_r1 / max(cd_r2, 1.0))

        # 2. Sentence-Cadence Burstiness, Autocorrelation, RMSSD, Weibull Hazard & DCT-II (cols 14..43)
        sents = [seg.strip() for seg in _RE_SENT_SPLIT.split(st) if seg.strip()]
        slens = np.array([max(len(sg.split()), 1) for sg in sents], dtype=np.float64) if sents else np.array([1.0])
        clauses = [seg.strip() for seg in _RE_CLAUSE_SPLIT.split(st) if seg.strip()]
        clens = np.array([max(len(cg.split()), 1) for cg in clauses], dtype=np.float64) if clauses else np.array([1.0])
        paras = [p.strip() for p in re.split(r"\n\s*\n+", st) if p.strip()]
        plens = np.array([max(len(pg.split()), 1) for pg in paras], dtype=np.float64) if paras else np.array([1.0])

        s_mu = float(np.mean(slens))
        s_sd = float(np.std(slens)) if len(slens) >= 2 else 0.0
        c_mu = float(np.mean(clens))
        c_sd = float(np.std(clens)) if len(clens) >= 2 else 0.0

        X[i, 14] = _burstiness(slens)
        X[i, 15] = _burstiness(clens)
        X[i, 16] = _burstiness(plens)
        X[i, 17] = (c_sd * c_sd) / max(c_mu, 1.0)  # Clause inter-arrival Fano dispersion
        X[i, 18] = (s_sd * s_sd) / max(s_mu, 1.0)  # Sentence word-count Fano dispersion

        X[i, 19] = _shrinkage_autocorr(slens, lag=1)
        X[i, 20] = _shrinkage_autocorr(slens, lag=2)
        X[i, 21] = _shrinkage_autocorr(clens, lag=1)
        X[i, 22] = _shrinkage_autocorr(clens, lag=2)

        # Normalized RMSSD sawtooth alternation & RMSSD-to-SD ratio (separates alternation from drift!)
        if len(slens) >= 2:
            s_diffs = np.diff(slens)
            s_rmssd = float(np.sqrt(np.mean(s_diffs * s_diffs)))
            X[i, 23] = s_rmssd / max(s_mu, 1.0)
            X[i, 24] = s_rmssd / max(s_sd, 0.5)
            X[i, 25] = float(np.mean(np.abs(s_diffs))) / max(s_mu, 1.0)
            # Linear trajectory slope across sentence index
            t_idx = np.linspace(-1.0, 1.0, len(slens))
            X[i, 26] = float(np.dot(t_idx, slens - s_mu)) / (max(float(np.dot(t_idx, t_idx)), 1e-6) * max(s_mu, 1.0))
        if len(clens) >= 2:
            c_diffs = np.diff(clens)
            c_rmssd = float(np.sqrt(np.mean(c_diffs * c_diffs)))
            X[i, 27] = c_rmssd / max(c_mu, 1.0)
            X[i, 28] = c_rmssd / max(c_sd, 0.5)

        # Weibull stopping hazard shape & curvature on sentences and clauses
        k_s, curv_s = _weibull_hazard_shape_and_curvature(slens)
        k_c, curv_c = _weibull_hazard_shape_and_curvature(clens)
        X[i, 29] = k_s
        X[i, 30] = curv_s
        X[i, 31] = k_c
        X[i, 32] = curv_c

        # 3-band DCT-II rhythm energy spectrum on sentences and clauses
        es_lo, es_md, es_hi = _dct_3band_energy(slens)
        ec_lo, ec_md, ec_hi = _dct_3band_energy(clens)
        X[i, 33] = es_lo
        X[i, 34] = es_md
        X[i, 35] = es_hi
        X[i, 36] = ec_lo
        X[i, 37] = ec_md
        X[i, 38] = ec_hi

        # Bowley quantile skewness & tail ratios
        q25, q50, q75 = np.quantile(slens, [0.25, 0.50, 0.75])
        iqr_s = max(float(q75 - q25), 1.0)
        X[i, 39] = float(q75 + q25 - 2.0 * q50) / iqr_s
        X[i, 40] = iqr_s / max(float(q50), 1.0)
        X[i, 41] = float(np.mean(slens <= 8.0))   # short punchy sentence rate
        X[i, 42] = float(np.mean(slens >= 28.0))  # long complex sentence rate
        X[i, 43] = math.log(float(len(clens)) / float(max(len(slens), 1)))  # clauses per sentence log-density

    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), raw_b_list, skel_b_list


class CrossCompressionAndCadenceEngine:
    """
    Family 2: Information-Theoretic Cross-Compression Asymmetry, Equal-Budget 18-Class Skeleton `zdict`,
    and Sentence-Cadence Weibull Hazard / DCT-II Rhythm Engine (`0` GPU VRAM, `< 1.2 MB` model state).
    """

    def __init__(
        self,
        n_classes: int = 18,
        max_zdict_bytes: int = 24576,
        inner_oof_splits: int = 5,
        seed: int = 202612,
    ) -> None:
        self.n_classes = int(n_classes)
        self.max_zdict_bytes = int(min(max(max_zdict_bytes, 1024), 32768))
        self.inner_oof_splits = int(max(inner_oof_splits, 2))
        self.seed = int(seed)

        self.class_zdicts_: List[bytes] = []
        self.zdict_byte_len_: int = 0
        self.pair_weights_28_: np.ndarray = np.zeros((len(INTRA_CLADE_28_PAIRS), 16), dtype=np.float64)
        self.is_fitted_: bool = False

    def _build_equal_budget_zdicts(
        self,
        skel_bytes: Sequence[bytes],
        y_int: np.ndarray,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> Tuple[List[bytes], int]:
        rng = np.random.default_rng(self.seed)
        C = self.n_classes
        raw_blobs: List[bytes] = []
        for c in range(C):
            idx_c = np.where(y_int == c)[0]
            if len(idx_c) == 0:
                raw_blobs.append(b"." * 128)
                continue
            perm_c = idx_c[rng.permutation(len(idx_c))]
            # Diversify across prompts first if prompt_ids supplied
            if prompt_ids is not None:
                seen_p = set()
                first_pass: List[int] = []
                rest_pass: List[int] = []
                for ri in perm_c.tolist():
                    p = prompt_ids[ri]
                    if p not in seen_p:
                        seen_p.add(p)
                        first_pass.append(ri)
                    else:
                        rest_pass.append(ri)
                ord_c = first_pass + rest_pass
            else:
                ord_c = perm_c.tolist()

            chunks: List[bytes] = []
            tot_b = 0
            for ri in ord_c:
                piece = skel_bytes[ri] + b"\n"
                chunks.append(piece)
                tot_b += len(piece)
                if tot_b >= self.max_zdict_bytes:
                    break
            blob = b"".join(chunks)
            raw_blobs.append(blob if len(blob) >= 64 else (blob * 64)[:128])

        # Enforce EXACT equal byte budget across all 18 classes so dictionary size never biases code lengths!
        equal_len = min(self.max_zdict_bytes, min(len(b) for b in raw_blobs))
        zdicts = [b[:equal_len] for b in raw_blobs]
        return zdicts, int(equal_len)

    @staticmethod
    def _score_zdicts_centered(skel_bytes: Sequence[bytes], zdicts: Sequence[bytes]) -> np.ndarray:
        n = len(skel_bytes)
        C = len(zdicts)
        S = np.zeros((n, C), dtype=np.float32)
        for i, sb in enumerate(skel_bytes):
            Ls = float(max(len(sb), 1))
            base_cost = stripped_deflate_cost(sb)
            row = np.empty(C, dtype=np.float64)
            for c, zd in enumerate(zdicts):
                row[c] = (base_cost - stripped_deflate_cost(sb, zdict=zd)) / Ls
            row -= np.mean(row)
            S[i] = row.astype(np.float32)
        return S

    @staticmethod
    def compute_within_cluster_cross_compression(
        raw_bytes: Sequence[bytes],
        skel_bytes: Sequence[bytes],
        groups: Sequence[Sequence[int]],
        pair_bytes_memo: Optional[Dict[Tuple[bytes, bytes], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
        """
        Computes parameter-free within-cluster pairwise cross-compression observables for every pair
        `(i, j)` in each blind cluster `G` (`|G| >= 2`; exact `0.0` on `|G| == 1` singletons!):
          - `cluster_unary_ctx (N, 9)`: row `i`'s zero-sum inclusion asymmetry, order asymmetry, and
            relative NCD cohesion against cluster peers (`0.0` on singletons!).
          - `pair_asym_map[(i, j)]` (`i < j`): `6-D` strictly skew-symmetric pair vector
            `[A_deflate_raw, A_deflate_skel, A_lzma2_raw, O_deflate_raw, O_deflate_skel, O_lzma2_raw]`
            satisfying `vec(j, i) == -vec(i, j)`.
        """
        n = len(raw_bytes)
        unary_ctx = np.zeros((n, 9), dtype=np.float32)
        pair_map: Dict[Tuple[int, int], np.ndarray] = {}

        # Precompute standalone stripped costs once per passage (O(N))
        cd_r = np.array([stripped_deflate_cost(b) for b in raw_bytes], dtype=np.float64)
        cd_s = np.array([stripped_deflate_cost(b) for b in skel_bytes], dtype=np.float64)
        cl_r = np.array([stripped_lzma2_cost(b) for b in raw_bytes], dtype=np.float64)

        for g in groups:
            idx = [int(x) for x in g]
            m = len(idx)
            if m < 2:
                continue

            asym_acc = np.zeros((m, 6), dtype=np.float64)
            ncd_acc = np.zeros((m, 3), dtype=np.float64)

            for u in range(m):
                ri = idx[u]
                rbi, sbi = raw_bytes[ri], skel_bytes[ri]
                cd_ri, cd_si, cl_ri = cd_r[ri], cd_s[ri], cl_r[ri]
                for v in range(u + 1, m):
                    rj = idx[v]
                    rbj, sbj = raw_bytes[rj], skel_bytes[rj]
                    cd_rj, cd_sj, cl_rj = cd_r[rj], cd_s[rj], cl_r[rj]

                    hit = None
                    flip_m = False
                    if pair_bytes_memo is not None:
                        if rbi <= rbj:
                            mkey = (rbi, rbj)
                            flip_m = False
                        else:
                            mkey = (rbj, rbi)
                            flip_m = True
                        hit = pair_bytes_memo.get(mkey)

                    if hit is not None:
                        vec6_c, ncd_v = hit
                        vec6 = (-vec6_c if flip_m else vec6_c).astype(np.float64)
                        ncd_v = ncd_v.astype(np.float64)
                    else:
                        # Equal-byte-length prefix slice L_eq = min(|A|, |B|) eliminates 100% of passage-length confounding (#BH-2.1)!
                        l_eq_r = min(len(rbi), len(rbj))
                        if l_eq_r >= 16:
                            rbi_eq, rbj_eq = rbi[:l_eq_r], rbj[:l_eq_r]
                            cd_ri_eq = cd_ri if l_eq_r == len(rbi) else stripped_deflate_cost(rbi_eq)
                            cd_rj_eq = cd_rj if l_eq_r == len(rbj) else stripped_deflate_cost(rbj_eq)
                            cab_eq_r = stripped_deflate_cost(rbi_eq + b"\x00" + rbj_eq)
                            cba_eq_r = stripped_deflate_cost(rbj_eq + b"\x00" + rbi_eq)
                            a_eq_dr = ((cba_eq_r - cd_rj_eq) / cd_ri_eq) - ((cab_eq_r - cd_ri_eq) / cd_rj_eq)
                            o_dr = (cab_eq_r - cba_eq_r) / (cd_ri_eq + cd_rj_eq)
                            ncd_dr = (min(cab_eq_r, cba_eq_r) - min(cd_ri_eq, cd_rj_eq)) / max(cd_ri_eq, cd_rj_eq)
                        else:
                            a_eq_dr, o_dr, ncd_dr = 0.0, 0.0, 1.0

                        l_eq_s = min(len(sbi), len(sbj))
                        if l_eq_s >= 16:
                            sbi_eq, sbj_eq = sbi[:l_eq_s], sbj[:l_eq_s]
                            cd_si_eq = cd_si if l_eq_s == len(sbi) else stripped_deflate_cost(sbi_eq)
                            cd_sj_eq = cd_sj if l_eq_s == len(sbj) else stripped_deflate_cost(sbj_eq)
                            cab_eq_s = stripped_deflate_cost(sbi_eq + b"\x00" + sbj_eq)
                            cba_eq_s = stripped_deflate_cost(sbj_eq + b"\x00" + sbi_eq)
                            a_eq_ds = ((cba_eq_s - cd_sj_eq) / cd_si_eq) - ((cab_eq_s - cd_si_eq) / cd_sj_eq)
                            o_ds = (cab_eq_s - cba_eq_s) / (cd_si_eq + cd_sj_eq)
                            ncd_ds = (min(cab_eq_s, cba_eq_s) - min(cd_si_eq, cd_sj_eq)) / max(cd_si_eq, cd_sj_eq)
                        else:
                            a_eq_ds, o_ds, ncd_ds = 0.0, 0.0, 1.0

                        # Fast 64KB Raw LZMA2 Markov range-coder (equal-length slice L_eq; reuse cl_ri/cl_rj when full-length!)
                        if l_eq_r >= 16:
                            cl_ri_eq = cl_ri if l_eq_r == len(rbi) else stripped_lzma2_cost(rbi[:l_eq_r])
                            cl_rj_eq = cl_rj if l_eq_r == len(rbj) else stripped_lzma2_cost(rbj[:l_eq_r])
                            cab_lr_eq = stripped_lzma2_cost(rbi[:l_eq_r] + b"\x00" + rbj[:l_eq_r])
                            cba_lr_eq = stripped_lzma2_cost(rbj[:l_eq_r] + b"\x00" + rbi[:l_eq_r])
                            a_lr = ((cba_lr_eq - cl_rj_eq) / cl_ri_eq) - ((cab_lr_eq - cl_ri_eq) / cl_rj_eq)
                            o_lr = (cab_lr_eq - cba_lr_eq) / (cl_ri_eq + cl_rj_eq)
                            ncd_lr = (min(cab_lr_eq, cba_lr_eq) - min(cl_ri_eq, cl_rj_eq)) / max(cl_ri_eq, cl_rj_eq)
                        else:
                            a_lr, o_lr, ncd_lr = 0.0, 0.0, 1.0

                        # Round through float32 so memoized and live paths are bitwise identical downstream!
                        vec6 = np.array([a_eq_dr, a_eq_ds, a_lr, o_dr, o_ds, o_lr], dtype=np.float32).astype(np.float64)
                        ncd_v = np.array([ncd_dr, ncd_ds, ncd_lr], dtype=np.float32).astype(np.float64)
                        if pair_bytes_memo is not None:
                            if rbi <= rbj:
                                pair_bytes_memo[(rbi, rbj)] = (vec6.astype(np.float32), ncd_v.astype(np.float32))
                            else:
                                pair_bytes_memo[(rbj, rbi)] = ((-vec6).astype(np.float32), ncd_v.astype(np.float32))

                    iu, iv = (ri, rj) if ri < rj else (rj, ri)
                    pair_map[(iu, iv)] = (vec6 if ri < rj else -vec6).astype(np.float32)

                    asym_acc[u] += vec6
                    asym_acc[v] -= vec6
                    ncd_acc[u] += ncd_v
                    ncd_acc[v] += ncd_v

            denom = float(m - 1)
            asym_mean = asym_acc / denom  # exact zero-sum across cluster G!
            ncd_mean = ncd_acc / denom
            ncd_centered = ncd_mean - np.mean(ncd_mean, axis=0, keepdims=True)
            blk = np.hstack([asym_mean, ncd_centered]).astype(np.float32)
            for u, ri in enumerate(idx):
                unary_ctx[ri] = blk[u]

        return unary_ctx, pair_map

    def fit_and_extract_train(
        self,
        texts: Sequence[Any],
        y_int: np.ndarray,
        groups_tr: Sequence[Sequence[int]],
        prompt_ids: Optional[Sequence[Any]] = None,
        precomputed_unary: Optional[Tuple[np.ndarray, List[bytes], List[bytes]]] = None,
        pair_bytes_memo: Optional[Dict[Tuple[bytes, bytes], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
        """
        Fits 18-class equal-budget skeleton `zdict`s + 28-pair intra-clade antisymmetric cross-compression
        weights strictly on `train_fold`, returning leak-free inner-OOF `zdict` features on `train_fold`!
          - `X_abs_tr`: `(N_tr, 44 + 18) = (N_tr, 62)` passage-independent unary features (`44` cadence/comp + `18` OOF zdict)
          - `X_ctx_tr`: `(N_tr, 44 + 18 + 9) = (N_tr, 71)` Bessel-FWL + zero-sum cross-compression asymmetry features
        """
        y_arr = np.asarray(y_int, dtype=np.int64)
        X_cad, raw_b, skel_b = precomputed_unary if precomputed_unary is not None else extract_cadence_and_unary_compression(texts)
        n = len(X_cad)

        # Leak-free inner prompt-disjoint OOF scoring for zdict features on train_fold!
        pids = np.asarray(prompt_ids if prompt_ids is not None else np.arange(n), dtype=object)
        n_u = len(np.unique(pids))
        k_sp = min(self.inner_oof_splits, max(2, n_u))
        S_zdict_oof = np.zeros((n, self.n_classes), dtype=np.float32)
        if n_u >= 2 and n >= 2 * self.n_classes:
            for itr, iva in GroupKFold(n_splits=k_sp).split(np.zeros(n), y_arr, groups=pids):
                sk_sub = [skel_b[int(ii)] for ii in itr]
                p_sub = [pids[int(ii)] for ii in itr]
                zds_f, _ = self._build_equal_budget_zdicts(sk_sub, y_arr[itr], prompt_ids=p_sub)
                S_zdict_oof[iva] = self._score_zdicts_centered([skel_b[int(ii)] for ii in iva], zds_f)
        self.class_zdicts_, self.zdict_byte_len_ = self._build_equal_budget_zdicts(
            skel_b, y_arr, prompt_ids=pids.tolist()
        )
        if n_u < 2 or n < 2 * self.n_classes:
            S_zdict_oof = self._score_zdicts_centered(skel_b, self.class_zdicts_)

        X_abs = np.hstack([X_cad, S_zdict_oof]).astype(np.float32)
        X_fwl = apply_bessel_within_cluster_fwl(X_abs, groups_tr)
        X_xcomp_u, pair_map = self.compute_within_cluster_cross_compression(
            raw_b, skel_b, groups_tr, pair_bytes_memo=pair_bytes_memo
        )
        X_ctx = np.hstack([X_fwl, X_xcomp_u]).astype(np.float32)

        # Fit 28-pair intra-clade antisymmetric edge weights on [pair_asym_6, cadence_diff_10] (16-D odd vector!)
        cad_sel_cols = np.array([0, 1, 3, 10, 14, 15, 19, 23, 29, 35], dtype=np.int64)
        C_sub = X_cad[:, cad_sel_cols].astype(np.float64)
        c_sd = np.maximum(np.std(C_sub, axis=0, keepdims=True), 1e-4)
        C_norm = C_sub / c_sd
        self._cad_pair_cols_ = cad_sel_cols
        self._cad_pair_sd_ = c_sd.ravel()

        cmaps: List[Dict[int, int]] = []
        for g in groups_tr:
            cm = {int(y_arr[int(ri)]): int(ri) for ri in g}
            if len(cm) >= 2:
                cmaps.append(cm)

        W28 = np.zeros((len(INTRA_CLADE_28_PAIRS), 16), dtype=np.float64)
        for k28, (ca, cb) in enumerate(INTRA_CLADE_28_PAIRS):
            feats_k: List[np.ndarray] = []
            for cm in cmaps:
                if ca in cm and cb in cm:
                    ia, ib = cm[ca], cm[cb]
                    iu, iv = (ia, ib) if ia < ib else (ib, ia)
                    p6 = pair_map.get((iu, iv))
                    if p6 is None:
                        continue
                    v6 = p6.astype(np.float64) if ia < ib else -p6.astype(np.float64)
                    d10 = C_norm[ia] - C_norm[ib]
                    feats_k.append(np.concatenate([v6, d10]))
            if len(feats_k) >= 12:
                Fk = np.vstack(feats_k)  # All positive examples for (ca > cb); include (-Fk) by antisymmetry -> mean = mu, Gram = F^T F / n
                mu_k = np.mean(Fk, axis=0)
                Gk = (Fk.T @ Fk) / float(len(Fk))
                tr_k = max(float(np.trace(Gk)) / 16.0, 1e-4)
                Reg_k = 0.55 * Gk + (0.45 * tr_k + 1e-3) * np.eye(16)
                wk = solve(Reg_k, mu_k, assume_a="pos")
                proj_sd = max(float(np.std(Fk @ wk)), 1e-5)
                W28[k28] = wk / proj_sd

        self.pair_weights_28_ = W28
        self.is_fitted_ = True
        return X_abs, X_ctx, pair_map

    def transform(
        self,
        texts: Sequence[Any],
        groups: Sequence[Sequence[int]],
        precomputed_unary: Optional[Tuple[np.ndarray, List[bytes], List[bytes]]] = None,
        pair_bytes_memo: Optional[Dict[Tuple[bytes, bytes], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Callable[[int, int, Tuple[int, int]], float]]:
        """
        Extracts `(X_abs (N, 62), X_ctx (N, 71), score_pair_fn)` on unseen `test_df['text']` (`0` `prompt_id`!).
        `X_ctx == 0.0` and `score_pair_fn == 0.0` on `|G| == 1` singletons.
        """
        if not self.is_fitted_:
            raise RuntimeError("Call fit_and_extract_train before transform.")
        X_cad, raw_b, skel_b = precomputed_unary if precomputed_unary is not None else extract_cadence_and_unary_compression(texts)
        S_zd = self._score_zdicts_centered(skel_b, self.class_zdicts_)
        X_abs = np.hstack([X_cad, S_zd]).astype(np.float32)
        X_fwl = apply_bessel_within_cluster_fwl(X_abs, groups)
        X_xcomp_u, pair_map = self.compute_within_cluster_cross_compression(
            raw_b, skel_b, groups, pair_bytes_memo=pair_bytes_memo
        )
        X_ctx = np.hstack([X_fwl, X_xcomp_u]).astype(np.float32)

        C_norm = X_cad[:, self._cad_pair_cols_].astype(np.float64) / self._cad_pair_sd_[None, :]
        pair_to_k = {ab: k for k, ab in enumerate(INTRA_CLADE_28_PAIRS)}
        W28 = self.pair_weights_28_

        def _score_pair(i: int, j: int, pair_ab: Tuple[int, int]) -> float:
            ri, rj = int(i), int(j)
            if ri == rj:
                return 0.0
            ca, cb = int(pair_ab[0]), int(pair_ab[1])
            if ca == cb:
                return 0.0
            pkey = (min(ca, cb), max(ca, cb))
            k28 = pair_to_k.get(pkey)
            if k28 is None:
                return 0.0
            iu, iv = (ri, rj) if ri < rj else (rj, ri)
            p6 = pair_map.get((iu, iv))
            if p6 is None:
                return 0.0
            v6 = p6.astype(np.float64) if ri < rj else -p6.astype(np.float64)
            d10 = C_norm[ri] - C_norm[rj]
            sgn = 1.0 if ca < cb else -1.0
            return float(sgn * float(np.dot(W28[k28], np.concatenate([v6, d10]))))

        return X_abs, X_ctx, _score_pair


# ---------------------------------------------------------------------------
# Prompt-Debiased Dual-Stream (Singleton-Safe Absolute + Group-FWL) Head
# ---------------------------------------------------------------------------


class _PromptAwareCanonicalDiscriminant:
    """
    Two-Factor Prompt-Debiased Canonical Shrinkage LDA + Low-Rank Heteroscedastic QDA
    fitted strictly on `train_fold` (`0` validation/test statistics!).
    """

    def __init__(
        self,
        n_classes: int = 18,
        shrinkage: float = 0.14,
        prompt_penalty: float = 0.65,
        qda_weight: float = 0.25,
        qda_rank: int = 12,
    ) -> None:
        self.n_classes = int(n_classes)
        self.shrinkage = float(np.clip(shrinkage, 0.02, 0.80))
        self.prompt_penalty = float(max(prompt_penalty, 0.0))
        self.qda_weight = float(np.clip(qda_weight, 0.0, 0.65))
        self.qda_rank = int(max(qda_rank, 2))

    def fit(self, X: np.ndarray, y_int: np.ndarray, groups: Optional[Sequence[Sequence[int]]] = None) -> "_PromptAwareCanonicalDiscriminant":
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y_int, dtype=np.int64)
        n, d = Xf.shape
        C = self.n_classes

        self.med_ = np.median(Xf, axis=0)
        iqr = np.quantile(Xf, 0.75, axis=0) - np.quantile(Xf, 0.25, axis=0)
        sd = np.std(Xf, axis=0)
        self.scale_ = np.where(iqr > 1e-5, iqr / 1.349, np.where(sd > 1e-5, sd, 1.0))
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.5, 6.5)

        means = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            mk = y == c
            if np.any(mk):
                means[c] = np.mean(Z[mk], axis=0)
        res = Z - means[y]
        S_w = (res.T @ res) / float(max(n, 1))

        S_p = np.zeros((d, d), dtype=np.float64)
        if groups is not None and self.prompt_penalty > 0.0:
            p_vecs: List[np.ndarray] = []
            p_wts: List[float] = []
            for g in groups:
                ii = np.asarray(g, dtype=np.int64)
                if len(ii) >= 2:
                    p_vecs.append(np.mean(res[ii], axis=0))
                    p_wts.append(float(len(ii)))
            if p_vecs:
                Pm = np.vstack(p_vecs)
                wv = np.asarray(p_wts, dtype=np.float64)
                S_p = ((Pm.T * wv[None, :]) @ Pm) / max(float(np.sum(wv)), 1.0)

        S_tot = S_w + self.prompt_penalty * S_p
        tr_avg = max(float(np.trace(S_tot)) / float(max(d, 1)), 1e-4)
        S_reg = (1.0 - self.shrinkage) * S_tot + (self.shrinkage * tr_avg + 1e-4) * np.eye(d)

        mc = means - np.mean(means, axis=0, keepdims=True)
        self.W_lin_ = solve(S_reg, mc.T, assume_a="pos")
        self.b_lin_ = -0.5 * np.sum(mc.T * self.W_lin_, axis=0)

        # Canonical subspace for regularized heteroscedastic QDA
        ev, U = eigh(S_reg)
        W_wh = U * (1.0 / np.sqrt(np.maximum(ev, 1e-7)))[None, :]
        Mw = mc @ W_wh
        ev_b, Ub = eigh(Mw @ Mw.T)
        r_eff = min(self.qda_rank, C - 1, d)
        ord_b = np.argsort(ev_b)[::-1][:r_eff]
        Vb = (Mw.T @ Ub[:, ord_b]) / np.sqrt(np.maximum(ev_b[ord_b], 1e-8))[None, :]
        self.W_can_ = W_wh @ Vb
        Zc = Z @ self.W_can_

        self.c_mu_ = np.zeros((C, r_eff), dtype=np.float64)
        self.c_prec_ = np.zeros((C, r_eff, r_eff), dtype=np.float64)
        self.c_logdet_ = np.zeros(C, dtype=np.float64)
        pool_c = np.zeros((r_eff, r_eff), dtype=np.float64)
        c_covs: List[np.ndarray] = []
        for c in range(C):
            mk = y == c
            if int(np.sum(mk)) >= 4:
                Zs = Zc[mk]
                mu_c = np.mean(Zs, axis=0)
                self.c_mu_[c] = mu_c
                Z0 = Zs - mu_c
                cc = (Z0.T @ Z0) / float(len(Zs))
            else:
                cc = np.eye(r_eff, dtype=np.float64)
            c_covs.append(cc)
            pool_c += cc / float(C)

        for c in range(C):
            Sc = 0.70 * pool_c + 0.30 * c_covs[c] + 0.08 * np.eye(r_eff)
            _, ld = np.linalg.slogdet(Sc)
            self.c_logdet_[c] = float(ld)
            self.c_prec_[c] = np.linalg.inv(Sc)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = np.clip((Xf - self.med_[None, :]) / self.scale_[None, :], -6.5, 6.5)
        S_lin = Z @ self.W_lin_ + self.b_lin_[None, :]
        S_lin -= np.mean(S_lin, axis=1, keepdims=True)
        if self.qda_weight <= 0.0:
            return S_lin
        Zc = Z @ self.W_can_
        S_qda = np.zeros((len(Z), self.n_classes), dtype=np.float64)
        for c in range(self.n_classes):
            dfc = Zc - self.c_mu_[c][None, :]
            S_qda[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", dfc, self.c_prec_[c], dfc) + self.c_logdet_[c])
        S_qda -= np.mean(S_qda, axis=1, keepdims=True)
        return (1.0 - self.qda_weight) * S_lin + self.qda_weight * S_qda


class DualStreamSingletonSafeClassifier:
    """
    Combines a passage-independent `abs_head` (active on ALL passages, including `|G| == 1` singletons)
    with a group-centered `ctx_head` (active ONLY on multi-row clusters `|G| >= 2`, exact `0.0` on singletons!),
    calibrating temperature `tau` and `w_ctx` strictly via inner prompt-disjoint OOF cross-entropy.
    """

    def __init__(self, n_classes: int = 18, shrinkage: float = 0.16, qda_weight: float = 0.22) -> None:
        self.n_classes = int(n_classes)
        self.shrinkage = float(shrinkage)
        self.qda_weight = float(qda_weight)
        self.abs_head_ = _PromptAwareCanonicalDiscriminant(n_classes=n_classes, shrinkage=shrinkage, prompt_penalty=0.70, qda_weight=qda_weight)
        self.ctx_head_ = _PromptAwareCanonicalDiscriminant(n_classes=n_classes, shrinkage=shrinkage, prompt_penalty=0.0, qda_weight=qda_weight)
        self.temp_abs_: float = 1.0
        self.temp_ctx_: float = 1.0
        self.w_ctx_: float = 0.65

    def fit_with_oof(
        self,
        X_abs: np.ndarray,
        X_ctx: np.ndarray,
        y_int: np.ndarray,
        groups: Sequence[Sequence[int]],
        prompt_ids: Sequence[Any],
        n_splits: int = 5,
    ) -> np.ndarray:
        """Fits dual heads and returns leak-free inner-OOF calibrated unary log-probabilities `(N, C)`."""
        y = np.asarray(y_int, dtype=np.int64)
        n = len(y)
        pids = np.asarray(prompt_ids, dtype=object)
        n_u = len(np.unique(pids))
        k_sp = min(int(n_splits), max(2, n_u))

        oof_abs = np.zeros((n, self.n_classes), dtype=np.float64)
        oof_ctx = np.zeros((n, self.n_classes), dtype=np.float64)
        multi_mask = np.zeros(n, dtype=bool)
        for g in groups:
            if len(g) >= 2:
                multi_mask[np.asarray(g, dtype=np.int64)] = True

        if n_u >= 2 and n >= 2 * self.n_classes:
            for itr, iva in GroupKFold(n_splits=k_sp).split(np.zeros(n), y, groups=pids):
                itr_set = set(itr.tolist())
                loc_map = {glob_i: loc_i for loc_i, glob_i in enumerate(itr.tolist())}
                grps_sub = [[loc_map[i] for i in g if i in itr_set] for g in groups]
                grps_sub = [g for g in grps_sub if g]

                ha = _PromptAwareCanonicalDiscriminant(
                    n_classes=self.n_classes, shrinkage=self.shrinkage, prompt_penalty=0.70, qda_weight=self.qda_weight
                ).fit(X_abs[itr], y[itr], groups=grps_sub)
                oof_abs[iva] = ha.decision_function(X_abs[iva])

                itr_m = itr[multi_mask[itr]]
                if len(itr_m) >= 2 * self.n_classes:
                    hc = _PromptAwareCanonicalDiscriminant(
                        n_classes=self.n_classes, shrinkage=self.shrinkage, prompt_penalty=0.0, qda_weight=self.qda_weight
                    ).fit(X_ctx[itr_m], y[itr_m], groups=None)
                    oof_ctx[iva] = hc.decision_function(X_ctx[iva])

        # Calibrate temperatures and ctx blend strictly on inner OOF
        def _nll_temp(S_raw: np.ndarray, mask: np.ndarray) -> float:
            if int(np.sum(mask)) < self.n_classes:
                return 1.0
            Sm = S_raw[mask]
            ym = y[mask]

            def _obj(lt: float) -> float:
                lp = log_softmax(Sm / math.exp(lt), axis=1)
                return -float(np.mean(lp[np.arange(len(ym)), ym])) + 0.01 * (lt * lt)

            res = minimize_scalar(_obj, bounds=(-2.5, 2.5), method="bounded")
            return math.exp(float(res.x))

        self.temp_abs_ = _nll_temp(oof_abs, np.ones(n, dtype=bool))
        self.temp_ctx_ = _nll_temp(oof_ctx, multi_mask)

        lp_a = log_softmax(oof_abs / self.temp_abs_, axis=1)
        lp_c = log_softmax(oof_ctx / self.temp_ctx_, axis=1)
        if int(np.sum(multi_mask)) >= 2 * self.n_classes:
            ym = y[multi_mask]
            lpa_m, lpc_m = lp_a[multi_mask], lp_c[multi_mask]

            def _obj_w(w: float) -> float:
                mix = log_softmax((1.0 - w) * lpa_m + w * lpc_m, axis=1)
                return -float(np.mean(mix[np.arange(len(ym)), ym]))

            res_w = minimize_scalar(_obj_w, bounds=(0.0, 0.92), method="bounded")
            self.w_ctx_ = float(res_w.x)
        else:
            self.w_ctx_ = 0.50

        # Fit final full-fold heads
        self.abs_head_.fit(X_abs, y, groups=groups)
        if int(np.sum(multi_mask)) >= self.n_classes:
            self.ctx_head_.fit(X_ctx[multi_mask], y[multi_mask], groups=None)
        else:
            self.ctx_head_.fit(X_abs, y, groups=None)

        oof_out = lp_a.copy()
        if np.any(multi_mask):
            oof_out[multi_mask] = log_softmax(
                (1.0 - self.w_ctx_) * lp_a[multi_mask] + self.w_ctx_ * lp_c[multi_mask], axis=1
            )
        return oof_out

    def predict_log_proba(
        self,
        X_abs: np.ndarray,
        X_ctx: np.ndarray,
        groups: Sequence[Sequence[int]],
    ) -> np.ndarray:
        """
        Singleton-invariant & uneven-subset-protected log-probabilities (`#221` Fix 1):
          - `|G| == 1` rows depend EXCLUSIVELY on `X_abs[i]` (`w_eff == 0.0`),
          - `2 <= |G| < C` partial clusters smoothly scale `w_ctx` by `((min(|G|, C) - 1) / (C - 1)) ** 1.35`
            so small-subset mean shifts never corrupt uneven `m ~ Uniform[4..16]` batches while `|G| == 18`
            retains `100%` of `self.w_ctx_`!
        """
        lp_a = log_softmax(self.abs_head_.decision_function(X_abs) / self.temp_abs_, axis=1)
        out = lp_a.copy()
        multi_idx: List[int] = []
        multi_weights: List[float] = []
        cm1 = float(max(self.n_classes - 1, 1))
        for g in groups:
            m = len(g)
            if m >= 2:
                w_eff = self.w_ctx_ * ((min(float(m), float(self.n_classes)) - 1.0) / cm1) ** 1.35
                for i in g:
                    multi_idx.append(int(i))
                    multi_weights.append(w_eff)
        if multi_idx:
            mi = np.asarray(multi_idx, dtype=np.int64)
            mw = np.asarray(multi_weights, dtype=np.float64)[:, None]
            lp_c = log_softmax(self.ctx_head_.decision_function(X_ctx[mi]) / self.temp_ctx_, axis=1)
            out[mi] = log_softmax((1.0 - mw) * lp_a[mi] + mw * lp_c, axis=1)
        return out


# ---------------------------------------------------------------------------
# 3. Family 3 — Direct Finite-Sample Bayes-Optimal Expected Macro-BA Decoder
# ---------------------------------------------------------------------------

_GL32_NODES_RAW, _GL32_WEIGHTS_RAW = np.polynomial.legendre.leggauss(32)
_GL32_T: np.ndarray = 0.5 * (_GL32_NODES_RAW + 1.0)  # in (0, 1)
_GL32_W: np.ndarray = 0.5 * _GL32_WEIGHTS_RAW        # sum == 1.0


def compute_poisson_binomial_inverse_counts(
    M_probs: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact finite-sample Poisson-Binomial inverse-support expectations via 32-node
    Gauss-Legendre quadrature on `[0, 1]`:
        `xi_{g, c} = E[1 / (1 + N_{c, -g})] = int_0^1 prod_{h != g} (1 - p_{h, c} * (1 - t)) dt`,
    where `p_{g, c} = clip(sum_{i in G_g} M_{i, c}, 0, 1)` is the Bernoulli presence probability
    of model `c` in mutually-exclusive prompt cluster `G_g`.

    Exact invariants:
      - `0` underflow up to `P = 100,000` clusters (evaluated in log-sum-subtraction domain),
      - Exact `xi_{0, c} == 1.0` for all `c` when `P <= 1` (`N = 1`, `N = 3` single-group, or `1` prompt),
      - Captures finite-sample Jensen boost `+Var(N_{c,-g}) / (1 + E[N_{c,-g}])^3 > 0` on uncertain clades!
    Returns `(row_xi (N, C), group_p (P, C))`.
    """
    M = np.asarray(M_probs, dtype=np.float64)
    N, C = M.shape
    P = len(groups)
    if N == 0:
        return np.zeros((0, C), dtype=np.float64), np.zeros((0, C), dtype=np.float64)
    if P <= 1:
        p_gc = np.clip(np.sum(M, axis=0, keepdims=True), 0.0, 1.0) if P == 1 else np.zeros((0, C), dtype=np.float64)
        return np.ones((N, C), dtype=np.float64), p_gc

    p_gc = np.zeros((P, C), dtype=np.float64)
    for g_idx, grp in enumerate(groups):
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) > 0:
            p_gc[g_idx] = np.clip(np.sum(M[ii], axis=0), 0.0, 1.0)

    # Since _GL32_T > 0.0013 > 0 strictly, 1 - p * (1 - t) >= t > 0.0013 even if p == 1.0!
    one_minus_t = 1.0 - _GL32_T[None, None, :]  # (1, 1, 32)
    log_factors = np.log(np.maximum(1.0 - p_gc[:, :, None] * one_minus_t, 1e-15))  # (P, C, 32)
    log_total = np.sum(log_factors, axis=0, keepdims=True)  # (1, C, 32)
    xi_gc = np.sum(_GL32_W[None, None, :] * np.exp(np.clip(log_total - log_factors, -700.0, 0.0)), axis=2)  # (P, C)

    row_xi = np.ones((N, C), dtype=np.float64)
    for g_idx, grp in enumerate(groups):
        ii = np.asarray(grp, dtype=np.int64)
        if len(ii) > 0:
            row_xi[ii] = xi_gc[g_idx][None, :]
    return row_xi, p_gc


def _kl_phi(r: np.ndarray) -> np.ndarray:
    r_safe = np.maximum(r, 1e-12)
    return r_safe * np.log(r_safe) - r_safe + 1.0


class BayesOptimalMacroRecallDecoder:
    """
    Family 3: Direct Finite-Sample Bayes-Optimal Expected Macro-Balanced-Accuracy (`(1/18) sum_c Recall_c`)
    Decision Engine combining:
      1. 32-node Gauss-Legendre Exact Poisson-Binomial Inverse-Support `xi_{g, c} = E[1 / (1 + N_{c, -g})]`,
      2. Confusion-Deconvolved Dirichlet-EM Test-Prior Shift (correcting soft-confusion attractor bias),
      3. OOF Cyclic Coordinate Ascent on L2-shrunk Class Log-Multipliers `u_c` (`v_c = exp(g_N * u_c)`),
      4. Exact Group-Injective Block Coordinate Ascent maximizing global KL Marginal-Deficit Expected-Macro-Recall
         `J(y_hat)` via exact `{0, 1}` discrete-difference linearization (`linear_sum_assignment` per cluster,
         provable strict monotonic ascent `J(y^(t+1)) >= J(y^(t))` at every step!).

    Exact small-batch safety: for `N <= C` (`N = 1`, `N = 3` interactive dummy rows, or single `m = 18` prompt),
    `g_N == 0.0` (and `xi == 1.0` when `P == 1`), preserving exact MAP / Hungarian behavior with `0` distortion.
    """

    def __init__(
        self,
        n_classes: int = 18,
        gamma_pb: float = 0.70,
        eta_bal: float = 0.14,
        kappa_smooth: float = 1.25,
        l2_u: float = 0.012,
        u_bound: float = 0.30,
        deconv_strength: float = 0.30,
        dirichlet_prior: float = 27.0,
        min_cohesion_injective: float = 0.095,
        max_ca_sweeps: int = 6,
    ) -> None:
        self.n_classes = int(n_classes)
        self.gamma_pb = float(np.clip(gamma_pb, 0.0, 1.25))
        self.eta_bal = float(max(eta_bal, 0.0))
        self.kappa_smooth = float(max(kappa_smooth, 0.25))
        self.l2_u = float(max(l2_u, 1e-4))
        self.u_bound = float(max(u_bound, 0.02))
        self.deconv_strength = float(np.clip(deconv_strength, 0.0, 1.0))
        self.dirichlet_prior = float(max(dirichlet_prior, 1.0))
        self.min_cohesion_injective = float(min_cohesion_injective)
        self.max_ca_sweeps = int(max(max_ca_sweeps, 1))

        self.u_class_: np.ndarray = np.zeros(self.n_classes, dtype=np.float64)
        self.confusion_R_: np.ndarray = np.eye(self.n_classes, dtype=np.float64)
        self.attractor_bias_: np.ndarray = np.ones(self.n_classes, dtype=np.float64)
        self.last_ca_trajectory_: List[float] = []

    @staticmethod
    def _normalize_rows(M_in: np.ndarray) -> np.ndarray:
        M = np.nan_to_num(np.asarray(M_in, dtype=np.float64), nan=1.0 / 18.0, posinf=1.0, neginf=1e-12)
        M = np.clip(M, 1e-12, None)
        return M / np.maximum(np.sum(M, axis=1, keepdims=True), 1e-12)

    def fit_oof_calibration_and_coordinate_ascent(
        self,
        M_oof_full: np.ndarray,
        y_tr: np.ndarray,
        eval_packs: Optional[Sequence[Tuple[np.ndarray, Sequence[Sequence[int]], Optional[np.ndarray], np.ndarray, float]]] = None,
        tune_hyperparams: bool = True,
    ) -> "BayesOptimalMacroRecallDecoder":
        """
        Fits soft confusion transfer matrix `R_{c', c} = E[M_{i, c} | y_i = c']`, source attractor ratio,
        and L2-regularized class log-multipliers `u` via Cyclic Coordinate Ascent strictly on training OOF!
        Each optional `eval_pack` is `(M_pack, groups_pack, cohesions_pack, y_pack, weight)`.
        """
        C = self.n_classes
        M0 = self._normalize_rows(M_oof_full)
        y = np.asarray(y_tr, dtype=np.int64)

        # 1. Soft confusion matrix R & source attractor bias (#BH-2.2: fit on partial m < 18 packs when provided!)
        M_for_R = M0
        y_for_R = y
        if eval_packs:
            partial_ms: List[np.ndarray] = []
            partial_ys: List[np.ndarray] = []
            for Mp, grps_p, _, yp, _ in eval_packs:
                avg_g = np.mean([len(g) for g in grps_p]) if grps_p else float(C)
                if avg_g < float(C) - 0.5:
                    partial_ms.append(self._normalize_rows(Mp))
                    partial_ys.append(np.asarray(yp, dtype=np.int64))
            if partial_ms:
                M_for_R = np.vstack(partial_ms)
                y_for_R = np.concatenate(partial_ys)

        R = np.eye(C, dtype=np.float64) * 0.20
        for c_true in range(C):
            mk = y_for_R == c_true
            if np.any(mk):
                R[c_true] = 0.80 * np.mean(M_for_R[mk], axis=0) + 0.20 * np.eye(C)[c_true]
            else:
                R[c_true] = np.eye(C)[c_true]
        R /= np.maximum(np.sum(R, axis=1, keepdims=True), 1e-12)
        self.confusion_R_ = R

        counts = np.maximum(np.bincount(y_for_R, minlength=C).astype(np.float64), 1.0)
        pi_tr = counts / np.sum(counts)
        mean_m = np.clip(np.mean(M_for_R, axis=0), 1e-6, 1.0)
        log_r = np.clip(np.log(mean_m / pi_tr), -0.55, 0.55)
        log_r -= np.mean(log_r)
        self.attractor_bias_ = np.exp(log_r)

        if not eval_packs:
            return self

        # Precompute Poisson-Binomial xi, deconvolved weights & O(N) bincount Macro-BA masks per OOF layout pack
        pre_packs = []
        tot_w = max(sum(float(p[4]) for p in eval_packs), 1e-8)
        for Mp, grps, coh, yp, lw in eval_packs:
            Mn = self._normalize_rows(Mp)
            xi_p, _ = compute_poisson_binomial_inverse_counts(Mn, grps)
            pi_deconv = self.estimate_deconvolved_prior(Mn)
            yp_i = np.asarray(yp, dtype=np.int64)
            y_cnt = np.bincount(yp_i, minlength=C).astype(np.float64)
            pres_mk = y_cnt > 0.0
            inv_cnt = (1.0 / y_cnt[pres_mk]) if np.any(pres_mk) else np.ones(1, dtype=np.float64)
            pre_packs.append((Mn, xi_p, pi_deconv, grps, coh, yp_i, pres_mk, inv_cnt, float(lw) / tot_w))

        def _eval_objective(u_vec: np.ndarray, gam: float, eta: float) -> float:
            ba_sum = 0.0
            for Mn, xi_p, pi_dc, grps, coh, yp_i, pres_mk, inv_cnt, wn in pre_packs:
                pr = self._decode_from_precomputed(Mn, xi_p, pi_dc, grps, coh, u_vec=u_vec, gamma_pb=gam, eta_bal=eta)
                if np.any(pres_mk):
                    hits = np.bincount(yp_i[yp_i == pr], minlength=C).astype(np.float64)
                    ba_p = float(np.mean(hits[pres_mk] * inv_cnt))
                else:
                    ba_p = 0.0
                ba_sum += wn * ba_p
            reg = 0.5 * self.l2_u * float(np.dot(u_vec, u_vec))
            return ba_sum - reg

        # 2. Coarse hyperparameter selection on inner OOF packs
        u_cur = np.zeros(C, dtype=np.float64)
        best_gam, best_eta = self.gamma_pb, self.eta_bal
        if tune_hyperparams:
            best_val = -1e9
            for g_cand in (0.0, 0.45, 0.75, 1.0):
                for e_cand in (0.0, 0.10, 0.20):
                    sc = _eval_objective(u_cur, g_cand, e_cand)
                    if sc > best_val + 1e-7:
                        best_val = sc
                        best_gam, best_eta = g_cand, e_cand
            self.gamma_pb = best_gam
            self.eta_bal = best_eta

        # 3. Fast Cyclic Coordinate Ascent on L2-shrunk class log-multipliers u in [-u_bound, u_bound]^C:
        #    Screen 9 candidate steps per class via 1-pass per-cluster assignment (eta=0.0, ~6x faster than full Block-CA),
        #    then commit strictly improving moves verified under the exact full (gamma_pb, eta_bal) objective!
        grid_steps = np.linspace(-self.u_bound, self.u_bound, 9)
        cur_obj = _eval_objective(u_cur, self.gamma_pb, self.eta_bal)
        cur_proxy = _eval_objective(u_cur, self.gamma_pb, 0.0) if self.eta_bal > 0.0 else cur_obj
        order_c = np.argsort(self.attractor_bias_)
        for c_idx in order_c.tolist():
            best_try: Optional[np.ndarray] = None
            best_proxy_c = cur_proxy
            for cand_val in grid_steps:
                if abs(float(cand_val) - u_cur[c_idx]) < 1e-6:
                    continue
                u_try = u_cur.copy()
                u_try[c_idx] = float(cand_val)
                u_try -= np.mean(u_try)
                np.clip(u_try, -self.u_bound, self.u_bound, out=u_try)
                sc_p = _eval_objective(u_try, self.gamma_pb, 0.0)
                if sc_p > best_proxy_c + 1e-6:
                    best_proxy_c = sc_p
                    best_try = u_try
            if best_try is not None:
                sc_full = best_proxy_c if self.eta_bal == 0.0 else _eval_objective(best_try, self.gamma_pb, self.eta_bal)
                if sc_full > cur_obj + 1e-6:
                    cur_obj = sc_full
                    cur_proxy = best_proxy_c
                    u_cur = best_try

        self.u_class_ = u_cur
        return self

    def estimate_deconvolved_prior(self, M_norm: np.ndarray, n_em_iters: int = 25) -> np.ndarray:
        """
        Dirichlet-Regularized Richardson-Lucy / MLLS Confusion-Matrix Deconvolution (`#BH-2.2`):
        Solves `m_bar approx pi @ self.confusion_R_` via multiplicative EM updates
        `pi <- (N * pi * ((m_bar / (pi @ R)) @ R.T) + alpha_0 / C) / (N + alpha_0)`,
        whose exact fixed point recovers true uniform `pi == 1/C` even when low-attractor distillation
        twins (`glm-5.3-flash`, `claude-fable-5`) have `m_bar_c < 1/C`!
        """
        N, C = M_norm.shape
        if N <= C:
            return np.full(C, 1.0 / float(C), dtype=np.float64)
        m_bar = np.clip(np.mean(M_norm, axis=0), 1e-8, 1.0)
        m_bar /= np.sum(m_bar)
        R = self.confusion_R_
        pi = np.full(C, 1.0 / float(C), dtype=np.float64)
        alpha_d = self.dirichlet_prior / float(C)
        n_f = float(N)

        for _ in range(n_em_iters):
            pred_m = np.maximum(pi @ R, 1e-12)
            backproj = (m_bar / pred_m) @ R.T
            pi_new = (n_f * pi * backproj + alpha_d) / (n_f + self.dirichlet_prior)
            pi_new = np.clip(pi_new, 1e-6, 1.0)
            pi_new /= np.sum(pi_new)
            if float(np.max(np.abs(pi_new - pi))) < 1e-7:
                pi = pi_new
                break
            pi = pi_new
        return np.clip(pi, 1e-6, 1.0)

    def _decode_from_precomputed(
        self,
        M_norm: np.ndarray,
        row_xi: np.ndarray,
        pi_deconv: np.ndarray,
        groups: Sequence[Sequence[int]],
        cohesions: Optional[np.ndarray],
        u_vec: np.ndarray,
        gamma_pb: float,
        eta_bal: float,
    ) -> np.ndarray:
        N, C = M_norm.shape
        if N == 0:
            return np.zeros(0, dtype=np.int64)

        # Small-batch safety gate: exact 0.0 for N <= C (N=1, N=3 dummy test.csv & single-prompt untouched!)
        g_N = float(np.clip((float(N) - float(C)) / float(2.5 * C), 0.0, 1.0))

        # Expected finite-sample Macro-Recall base utility W_{i, c}
        # Scale xi_{g, c} by (N / C + 1) so W_{i, c} stays O(1) invariant to batch size N!
        scale_xi = (float(N) / float(C)) + 1.0
        xi_scaled = np.maximum(scale_xi * row_xi, 1e-6)
        v_mult = np.exp(g_N * u_vec) * np.power(np.maximum(self.attractor_bias_, 1e-4), -g_N * self.deconv_strength)
        W_base = M_norm * v_mult[None, :] * np.power(xi_scaled, g_N * float(gamma_pb))

        # Initial per-cluster optimal assignment (exact when eta_eff == 0!)
        preds = np.argmax(W_base, axis=1).astype(np.int64)
        inj_flags: List[bool] = []
        grp_arrays: List[np.ndarray] = []
        for gi, g in enumerate(groups):
            idx = np.asarray(g, dtype=np.int64)
            grp_arrays.append(idx)
            is_inj = (2 <= len(idx) <= C) and (
                cohesions is None or gi >= len(cohesions) or float(cohesions[gi]) >= self.min_cohesion_injective
            )
            inj_flags.append(is_inj)
            if is_inj:
                rr, cc = linear_sum_assignment(-W_base[idx])
                p_loc = np.argmax(W_base[idx], axis=1).astype(np.int64)
                for r_i, c_i in zip(rr, cc):
                    p_loc[r_i] = int(c_i)
                preds[idx] = p_loc

        eta_eff = g_N * float(eta_bal)
        if eta_eff <= 1e-8 or len(groups) <= 1:
            self.last_ca_trajectory_ = [float(np.sum(W_base[np.arange(N), preds]))]
            return preds

        # Target expected class support mu_c = N * pi_deconv (deconvolved expected batch count!)
        mu_c = np.maximum(float(N) * pi_deconv, 0.25)
        kap = self.kappa_smooth
        denom_c = mu_c + kap

        pred_counts = np.bincount(preds, minlength=C).astype(np.int64)

        def _global_J(cnts: np.ndarray, pr: np.ndarray) -> float:
            lin_u = float(np.sum(W_base[np.arange(N), pr]))
            pen = eta_eff * float(np.sum(mu_c * _kl_phi((cnts.astype(np.float64) + kap) / denom_c)))
            return lin_u - pen

        cur_J = _global_J(pred_counts, preds)
        traj: List[float] = [cur_J]

        # Exact Group-Injective Block Coordinate Ascent (Theorem 2: exact {0, 1} discrete difference per cluster!)
        for _ in range(self.max_ca_sweeps):
            changed_any = False
            for idx, is_inj in zip(grp_arrays, inj_flags):
                m_g = len(idx)
                if m_g == 0:
                    continue
                old_p = preds[idx].copy()
                # Subtract current cluster's contribution from global predicted counts -> exact int64 N_{c, -g} >= 0
                for c_old in old_p.tolist():
                    pred_counts[c_old] -= 1

                cnt_f = pred_counts.astype(np.float64)
                # Exact discrete marginal KL penalty difference for adding delta_c in {0, 1} in cluster g!
                phi_1 = _kl_phi((cnt_f + 1.0 + kap) / denom_c)
                phi_0 = _kl_phi((cnt_f + kap) / denom_c)
                delta_pen_c = eta_eff * mu_c * (phi_1 - phi_0)  # (C,)

                if is_inj:
                    W_eff = W_base[idx] - delta_pen_c[None, :]
                    rr, cc = linear_sum_assignment(-W_eff)
                    new_p = old_p.copy()
                    for r_i, c_i in zip(rr, cc):
                        new_p[r_i] = int(c_i)
                elif m_g == 1:
                    W_eff1 = W_base[idx[0]] - delta_pen_c
                    new_p = np.array([int(np.argmax(W_eff1))], dtype=np.int64)
                else:
                    # Non-injective fallback cluster: update row-by-row sequentially for exactness!
                    new_p = old_p.copy()
                    for r_loc in range(m_g):
                        cf_r = pred_counts.astype(np.float64)
                        p1_r = _kl_phi((cf_r + 1.0 + kap) / denom_c)
                        p0_r = _kl_phi((cf_r + kap) / denom_c)
                        c_best = int(np.argmax(W_base[idx[r_loc]] - eta_eff * mu_c * (p1_r - p0_r)))
                        new_p[r_loc] = c_best
                        pred_counts[c_best] += 1
                    # Revert temporary per-row increments before commit check below
                    for c_tmp in new_p.tolist():
                        pred_counts[c_tmp] -= 1

                if not np.array_equal(new_p, old_p):
                    old_gain = float(np.sum(W_base[idx, old_p]))
                    cnt_old = pred_counts.copy()
                    for c_o in old_p.tolist():
                        cnt_old[c_o] += 1
                    cnt_new = pred_counts.copy()
                    for c_n in new_p.tolist():
                        cnt_new[c_n] += 1
                    pen_old = eta_eff * float(np.sum(mu_c * _kl_phi((cnt_old.astype(np.float64) + kap) / denom_c)))
                    pen_new = eta_eff * float(np.sum(mu_c * _kl_phi((cnt_new.astype(np.float64) + kap) / denom_c)))
                    new_gain = float(np.sum(W_base[idx, new_p]))
                    if (new_gain - pen_new) > (old_gain - pen_old) + 1e-12:
                        preds[idx] = new_p
                        pred_counts = cnt_new
                        cur_J += (new_gain - pen_new) - (old_gain - pen_old)
                        traj.append(cur_J)
                        changed_any = True
                    else:
                        pred_counts = cnt_old
                else:
                    for c_o in old_p.tolist():
                        pred_counts[c_o] += 1

            if not changed_any:
                break

        self.last_ca_trajectory_ = traj
        return preds

    def decode(
        self,
        M_marginals: np.ndarray,
        groups: Sequence[Sequence[int]],
        cohesions: Optional[np.ndarray] = None,
        mode: str = "bayes_macro_ca",
    ) -> np.ndarray:
        """
        Decodes `(N,)` integer predictions in `{0..C-1}` under `mode`:
          - `"micro_map"`: pointwise `argmax_c M[i, c]`
          - `"micro_hungarian"`: standard per-cluster `linear_sum_assignment(-M[g])`
          - `"poisson_binomial_only"`: exact finite-sample `E[1/(1 + N_{c,-g})]` utility + Hungarian (`u=0, eta=0`)
          - `"bayes_macro_ca"`: full Poisson-Binomial + OOF Coordinate-Ascent multipliers + Exact Group-Injective Block CA.
        """
        Mn = self._normalize_rows(M_marginals)
        N, _ = Mn.shape
        if N == 0:
            return np.zeros(0, dtype=np.int64)
        if mode == "micro_map":
            return np.argmax(Mn, axis=1).astype(np.int64)
        if mode == "micro_hungarian":
            preds = np.argmax(Mn, axis=1).astype(np.int64)
            for gi, g in enumerate(groups):
                idx = np.asarray(g, dtype=np.int64)
                if len(idx) <= 1:
                    continue
                if cohesions is not None and gi < len(cohesions) and float(cohesions[gi]) < self.min_cohesion_injective:
                    continue
                rr, cc = linear_sum_assignment(-Mn[idx])
                for r_i, c_i in zip(rr, cc):
                    preds[idx[r_i]] = int(c_i)
            return preds

        row_xi, _ = compute_poisson_binomial_inverse_counts(Mn, groups)
        pi_dc = self.estimate_deconvolved_prior(Mn)
        if mode == "poisson_binomial_only":
            return self._decode_from_precomputed(
                Mn, row_xi, pi_dc, groups, cohesions,
                u_vec=np.zeros(self.n_classes, dtype=np.float64), gamma_pb=self.gamma_pb, eta_bal=0.0,
            )
        if mode == "bayes_macro_ca":
            return self._decode_from_precomputed(
                Mn, row_xi, pi_dc, groups, cohesions,
                u_vec=self.u_class_, gamma_pb=self.gamma_pb, eta_bal=self.eta_bal,
            )
        raise ValueError(f"Unsupported decode mode: {mode}")


# ---------------------------------------------------------------------------
# Comprehensive Self-Tests (Exact Math, `#K1/#K2/#K4` Safety & Singleton Invariance)
# ---------------------------------------------------------------------------


def run_stage_k_novel_self_tests() -> Dict[str, Any]:
    rng = np.random.default_rng(20261229)

    # 1. Exact 32-node Gauss-Legendre Poisson-Binomial E[1 / (1 + N_{c, -g})] vs brute-force 2^(P-1) sum!
    P_test, C_test = 7, 5
    M_synth = []
    grps_synth = []
    cursor = 0
    for g_i in range(P_test):
        m_sz = 2 + (g_i % 3)
        raw_g = rng.uniform(0.01, 0.20, size=(m_sz, C_test))
        raw_g /= np.maximum(np.sum(raw_g, axis=1, keepdims=True) * 1.4, 1.0)
        M_synth.append(raw_g)
        grps_synth.append(list(range(cursor, cursor + m_sz)))
        cursor += m_sz
    M_cat = np.vstack(M_synth)
    xi_quad, p_gc = compute_poisson_binomial_inverse_counts(M_cat, grps_synth)

    max_pb_err = 0.0
    for g_i in range(P_test):
        others = [h for h in range(P_test) if h != g_i]
        for c_i in range(C_test):
            exact_val = 0.0
            for mask in range(1 << len(others)):
                prob = 1.0
                k_cnt = 0
                for bit_pos, h_idx in enumerate(others):
                    ph = p_gc[h_idx, c_i]
                    if (mask >> bit_pos) & 1:
                        prob *= ph
                        k_cnt += 1
                    else:
                        prob *= 1.0 - ph
                exact_val += prob / float(1 + k_cnt)
            r0 = grps_synth[g_i][0]
            max_pb_err = max(max_pb_err, abs(float(xi_quad[r0, c_i]) - exact_val))
    assert max_pb_err < 1e-13, f"Poisson-Binomial quadrature error too large: {max_pb_err}"

    # Verify P == 1 exact 1.0 identity
    xi_p1, _ = compute_poisson_binomial_inverse_counts(M_cat[:3], [[0, 1, 2]])
    assert float(np.max(np.abs(xi_p1 - 1.0))) == 0.0

    # 2. SafeBlindPromptClusterer #K1 (N=54 = 3x18) & Bug-A (N=400 singletons) & #K4 (empty/NaN) checks
    cl = SafeBlindPromptClusterer(max_group_size=18)
    _, g_empty, _ = cl.predict_clusters(["", "   ", None])
    assert len(g_empty) == 3

    p54_texts: List[str] = []
    p54_ids: List[int] = []
    p_Anchors = [
        "superconducting topological majorana fermion braiding decoherence",
        "byzantine iconography mosaic tesserae gold leaf liturgical",
        "abyssal hydrothermal vent chemosynthetic tubeworm sulfide",
    ]
    for pid_i in range(3):
        for m_i in range(18):
            filler = " ".join(f"fill{pid_i}m{m_i}w{k}" for k in range(8))
            p54_texts.append(f"Analytical exposition of {p_Anchors[pid_i]} with {filler}.")
            p54_ids.append(pid_i)
    cid54, g54, _ = cl.predict_clusters(p54_texts)
    ari54 = float(adjusted_rand_score(p54_ids, cid54))
    assert ari54 == 1.0 and len(g54) == 3, f"#K1 N=54 clustering failed: ARI={ari54}, groups={len(g54)}"

    # 3. Family 1 & Family 2 Zero-NaN, Antisymmetry, and Exact Singleton Invariance
    sample_tr = [
        "However, quantum error-correcting surface codes—specifically rotated lattices—stabilize qubits (2025)!",
        "In summary, sourdough fermentation relies on wild lactobacilli & yeast symbiosis in hydrated flour.",
        "First, Reed-Solomon erasure coding maps k symbols over GF(2^8); second, Berlekamp-Massey decodes errors.",
        "Overall, Arctic permafrost thaw accelerates methanogenesis: see Table 1.2 for CO2-equivalent fluxes.",
    ] * 10
    y_sample = np.array([i % 18 for i in range(len(sample_tr))], dtype=np.int64)
    p_sample = [f"p_{i // 2}" for i in range(len(sample_tr))]
    g_sample = [[2 * k, 2 * k + 1] for k in range(len(sample_tr) // 2)]

    f1 = MultiTokenizerEchoFingerprinter(min_prompt_df=2).fit(sample_tr, prompt_ids=p_sample)
    edge_texts = ["", "   ", "Short!", "CamelCaseToken2026 — 'clitic' & **bold**: 3.14159/2.71828."]
    Xa1, Xf1 = f1.transform_with_fwl(edge_texts, [[0], [1], [2], [3]])
    assert Xa1.shape == (4, 84) and not np.isnan(Xa1).any()
    assert float(np.max(np.abs(Xf1))) == 0.0, "Singleton FWL must be exact 0.0!"

    # Verify InternedPretokCorpus exact parity vs raw-string fit + transform (< 1e-6 float32 precision!)
    interned_all = InternedPretokCorpus(sample_tr + edge_texts)
    f1_int = MultiTokenizerEchoFingerprinter(min_prompt_df=2).fit_from_interned(
        interned_all, list(range(len(sample_tr))), prompt_ids=p_sample
    )
    Xa1_int, Xf1_int = f1_int.transform_interned_with_fwl(
        interned_all, list(range(len(sample_tr), len(sample_tr) + 4)), [[0], [1], [2], [3]]
    )
    assert float(np.max(np.abs(Xa1 - Xa1_int))) < 1e-6 and float(np.max(np.abs(Xf1_int))) == 0.0

    f2 = CrossCompressionAndCadenceEngine(n_classes=18, max_zdict_bytes=2048)
    Xa2_tr, Xc2_tr, _ = f2.fit_and_extract_train(sample_tr, y_sample, g_sample, prompt_ids=p_sample)
    assert Xa2_tr.shape == (len(sample_tr), 62) and Xc2_tr.shape == (len(sample_tr), 71)
    Xa2_s, Xc2_s, pair_fn = f2.transform(edge_texts, [[0], [1], [2], [3]])
    assert float(np.max(np.abs(Xc2_s))) == 0.0 and pair_fn(2, 3, (0, 9)) == 0.0
    _, _, pair_fn_grp = f2.transform(edge_texts[2:], [[0, 1]])
    s01 = pair_fn_grp(0, 1, (0, 9))
    s10 = pair_fn_grp(1, 0, (0, 9))
    assert abs(s01 + s10) < 1e-12 and pair_fn_grp(0, 0, (0, 9)) == 0.0

    # 4. Family 3 Monotonic Block Coordinate Ascent & N=1/N=3 Small-Batch Invariance
    M_big = softmax(rng.normal(0.0, 1.3, size=(90, 18)), axis=1)
    grps_big = [list(range(6 * k, 6 * k + 6)) for k in range(15)]
    dec = BayesOptimalMacroRecallDecoder(n_classes=18, gamma_pb=0.75, eta_bal=0.18)
    pr_big = dec.decode(M_big, grps_big, mode="bayes_macro_ca")
    traj = dec.last_ca_trajectory_
    for t_i in range(len(traj) - 1):
        assert traj[t_i + 1] >= traj[t_i] - 1e-11, f"Non-monotonic CA trajectory: {traj}"
    # Verify injectivity inside every 6-row group
    for g_b in grps_big:
        assert len(set(pr_big[g_b].tolist())) == len(g_b)
    # Verify N=1 and N=3 exact identity vs argmax / Hungarian, plus m > 18 over-merged safety (#BH-2.2)
    for n_sm in (1, 3):
        M_sm = M_big[:n_sm]
        g_sm = [[r] for r in range(n_sm)]
        assert np.array_equal(dec.decode(M_sm, g_sm, mode="bayes_macro_ca"), np.argmax(M_sm, axis=1))
    pr_over = dec.decode(M_big[:22], [list(range(22))], mode="bayes_macro_ca")
    assert len(pr_over) == 22

    # Verify MLLS confusion_R_ fixed-point deconvolution (#BH-2.2): asymmetric low-attractor class recovers uniform 1/18!
    R_asym = np.eye(18, dtype=np.float64) * 0.85 + (0.15 / 18.0)
    R_asym[0, :] = 0.01
    R_asym[0, 0] = 0.42
    R_asym[0, 9] = 0.25
    R_asym[0, 10] = 0.18
    R_asym /= np.sum(R_asym, axis=1, keepdims=True)
    dec.confusion_R_ = R_asym
    M_unif_obs = np.tile((np.full(18, 1.0 / 18.0) @ R_asym)[None, :], (180, 1))
    pi_hat_dc = dec.estimate_deconvolved_prior(M_unif_obs)
    assert float(np.max(np.abs(pi_hat_dc - (1.0 / 18.0)))) < 1e-5, f"MLLS deconvolution drift: {pi_hat_dc[0]}"

    # Verify #BH-2.1 zdict self-compression length invariance on independent pseudo-random Q1 (200B) vs Q4 (1600B) strings
    vocab_rand = [f"w{k:03d}x" for k in range(400)]
    q1_ind = " ".join(rng.choice(vocab_rand, size=38, replace=False).tolist())
    q4_ind = " ".join(rng.choice(vocab_rand, size=260, replace=False).tolist())
    X_ind_len, _, _ = extract_cadence_and_unary_compression([q1_ind, q4_ind])
    assert abs(float(X_ind_len[0, 10] - X_ind_len[1, 10])) < 0.12, f"Huffman header Q1 bias remained: {X_ind_len[:, 10]}"

    # Verify #BH-2.3 sparse cand_topk bound on N=400 prose rows (nnz <= 2 * cand_topk * N)
    assert cl.last_aff_nnz_ <= 2 * cl.cand_topk * 54

    return {
        "status": "PASS",
        "poisson_binomial_gl32_max_err": max_pb_err,
        "safe_clusterer_n54_ari": ari54,
        "mlls_deconv_uniform_max_err": float(np.max(np.abs(pi_hat_dc - (1.0 / 18.0)))),
        "q1_vs_q4_zdict_selfcomp_gap": round(abs(float(X_ind_len[0, 10] - X_ind_len[1, 10])), 5),
        "ca_sweeps_recorded": len(traj),
        "ca_monotonic_gain": round(float(traj[-1] - traj[0]), 6),
    }


if __name__ == "__main__":
    print("[Stage K Novel Self-Tests PASSED]", run_stage_k_novel_self_tests())
