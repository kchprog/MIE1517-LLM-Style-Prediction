"""
Stage K / Stage M — Development-only offline weights bundler.
All supervised competition fits use the canonical 119 development prompts.

DEPLOYMENT-ONLY BUNDLER (`0` import in any rotated-CV script!):
Eliminates the 12-hour `270,528`-passage Open-Pool re-extraction bottleneck during Kaggle offline scoring
(`Internet Disabled`, `<= 9h` GPU runtime limit) and powers the `< 45 min` (`~22 min`) Single-T4 (`< 12 GB`
total weights) "Lean Triad" deployment by pre-fitting and exporting a compact, pure-numeric
(`allow_pickle=False` verified, `0` orphan weights!) weights bundle:
  - `results/kaggle_offline_bundle/vox_v3_offline_weights_bundle.npz`
  - `results/kaggle_offline_bundle/vox_v3_offline_bundle_manifest.json`

Complete End-to-End Live Projection Contract (`#137` BUG `#K3` Verified):
  1. **Always-Active Raw-Text Structural, 64-Event Overdispersed Poisson, Cadence-16, 8-Role Markov-72
     & `8,192-D` Topic-Masked `char_wb (3, 4)` Engine** (`~3s` CPU for `4,000` test passages; guarantees
     100% offline execution even on `N = 1` / `N = 3` dummy commits or CPU smoke runs!):
       - `beta_poisson (18, 64)`, `w_overdisp (64,)`, `base_rate_64 (64,)` (`270,528` Open Pool + `2,699` `train.csv`)
       - `struct_mu (152,)`, `struct_sd (152,)`, `W_struct_unary (152, 18)`, `b_struct_unary (18,)`,
         `W_struct_within (152, 18)`, `W_struct_pairs_28 (152, 28)`, `gamma_struct_pairs_28 (28,)`
       - `W_char8k_unary_f16 (8192, 18)`, `b_char8k_unary (18,)` (scored both pointwise & cluster-demeaned!)
  2. **Lean-Triad Backbone #1 — Single-Instance `Qwen/Qwen3-4B-Base` (`8.0 GB` fp16, Loaded ONCE in VRAM!)**:
       - **Pass 1 (`rsLoRA` toggled OFF, `L28` early-exit + streaming `V`-free `QK^T` hooks)**:
           * Explicit `25,600-D -> 29-D` Open-Pool Fisher projection basis `W_pairs_25600d_f16 (29, 25600)`
             (`STREAMS_25600D = [L5, L5_attn, L5_mlp, L23, L23_attn, L23_mlp, L13, h_role_func, h_role_punct, h_role_content]`
             with `spow75_l2_rows`!), producing live `Z_29 = X_25600d @ W_pairs_25600d_f16.T` on `test.csv`!
           * Complete `29-D` downstream head suite (`0` orphan `640-D` matrices!): `z29_mu (29,)`, `z29_sd (29,)`,
             `W_z29_unary (29, 18)`, `b_z29_unary (18,)`, `W_z29_within (29, 18)` (cluster-demeaned!),
             `gamma_pairs_25600d (29,)`, `28`-pair Conditional Gaussian (`W_cg_29`, `Lv_cg_29`, `Rv_cg_29`, `ma_cg_29`),
             `87-D` Odd Interaction (`W_odd87`), and 4-Clade heteroscedastic Sherman-Morrison Helmert
             (`hm29_mu_*`, `hm29_va_*`, `hm29_vb_*`)!
           * 3-band (`L1..6`, `L10..16`, `L20..28`) Value-Free `QK^T` routing topology unary & cross-alignment
             calibration (`pool_calib_rms_vfree_28`, `blend_weight_vfree_cross_28`, `gamma_vfree_attn_28`).
       - **Pass 2 (`18 MB` Dual-Band `L2..5 + L20..23` `rsLoRA` toggled ON in-place on the SAME `Qwen3-4B-Base`!)**:
           * Calibrated scale & Two-Regime simplex weights for `qwen4b_rslora` (`0` second `4B` weight load!).
  3. **Lean-Triad Backbone #2 — Compact Single-Passage Bidirectional Voice Readers (`ModernBERT-large` `395M`
     + `roberta-large` `355M`, `< 1.5 GB` fp16, `< 2.5 min` on 1x T4)** + **Lean-Triad Backbone #3 — Pass-1
     Ambiguity-Gated (`4 * p * (1 - p) >= 0.12`) Cross-Encoder Twins (`< 3.0 min` on 1x T4)**:
       - `pool_calib_rms_ce_28`, `gamma_ce_twins_28`, `ce_ambiguity_gate_min = 0.12`
  4. **Optional Multi-Lineage `7`-Observer Cross-Perplexity (`196-D = 7 x 28`) Joint `7,786`-Row Engine**:
       - Auto-gated behind `device_count() >= 2` or remaining wall-clock budget (`mu_xp`, `sd_xp`, `W_xp_lin`,
         `b_xp_lin`, `W_xp_can`, `c_mu_xp`, `prec_xp`, `logdet_xp`, `W_xp_cg`, `Lv_xp_cg`, `Rv_xp_cg`, `ma_xp_cg`).

Memory:
  The legacy path streams numeric archives without importing torch or sklearn.
  Optional Stage-M fitting imports the repository's EB implementation lazily and
  requires additional working memory for fold-local SVD and covariance fits.
"""
from __future__ import annotations

from collections import defaultdict
import ctypes
import ctypes.wintypes as wt
import gc
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Sequence, Tuple

for _thr_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_k, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve, svd
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRATCH_DEFAULT = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"


# =============================================================================
# 1. Canonical 18 Models, 4 Clades, 28 Intra-Clade Pairs & Memory Telemetry
# =============================================================================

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

STREAMS_25600D: Tuple[str, ...] = (
    "L_L5", "L_L5_attn", "L_L5_mlp",
    "L_L23", "L_L23_attn", "L_L23_mlp",
    "L_L13", "h_role_func", "h_role_punct", "h_role_content",
)

DEFAULT_SIBLING_CLADES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Claude_Opus_Sonnet": (1, 2, 3, 4),
    "Gemini_Family": (5, 6, 7, 8),
    "GPT_Family": (11, 12, 13, 14, 15),
}

INTRA_28_PAIRS: List[Tuple[int, int]] = sorted({
    (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
    for ct in DEFAULT_SIBLING_CLADES.values()
    for u in range(len(ct))
    for v in range(u + 1, len(ct))
})

OBSERVER_FAMILY_NAMES: Tuple[str, ...] = (
    "cpu_struct_char",        # 0: Always active (~3s CPU)
    "cpu_poisson64",          # 1: Always active (~0.1s CPU)
    "qwen4b_base_255k",       # 2: Lean-Triad Qwen3-4B-Base Pass 1 (rsLoRA OFF)
    "qwen4b_rslora",          # 3: Lean-Triad Qwen3-4B-Base Pass 2 (18MB rsLoRA toggled ON in-place!)
    "vfree_attn_unary",       # 4: Lean-Triad Qwen3-4B-Base Pass 1 Hook (3-band V-free QK^T)
    "compact_bidir_readers",  # 5: Lean-Triad ModernBERT-large + roberta-large (<2.5m 1x T4)
    "xperp_7obs",             # 6: Optional 7-Observer Cross-Perplexity (gated on 2x T4 / time budget)
    "frontier_8b_9b",         # 7: Optional 8B/9B Auxiliary Stream (0.0 in <12GB Lean-Triad!)
)

# `#373 A3.1/A3.5`: Lean-Triad default includes ONLY the 5 streams computed live in the offline notebook!
LEAN_TRIAD_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 5)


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
    fn = getattr(k32, "K32GetProcessMemoryInfo", ctypes.windll.psapi.GetProcessMemoryInfo)
    fn.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
    fn.restype = wt.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    mb = 1024.0 * 1024.0
    return float(pmc.WorkingSetSize) / mb, float(pmc.PeakWorkingSetSize) / mb


def macro_balanced_accuracy_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 18) -> float:
    recalls: List[float] = []
    for c in range(int(n_classes)):
        mc = y_true == c
        if np.any(mc):
            recalls.append(float(np.mean(y_pred[mc] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


# =============================================================================
# 2. Pure-NumPy Self-Contained Raw-Text Structural, 64-Event Poisson, Cadence-16,
#    8-Role Markov-72 & 8,192-D (`float16`-Stored) Topic-Masked Char-WB Extractor
# =============================================================================

_CLOSED_CLASS_WORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "through", "during", "before", "after", "above", "below", "between", "under", "over", "about",
    "against", "without", "within", "along", "across", "behind", "beyond", "upon", "is", "am",
    "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must", "and",
    "or", "but", "nor", "yet", "so", "if", "then", "than", "that", "which", "who", "whom", "whose",
    "what", "when", "where", "why", "how", "while", "whereas", "although", "though", "even",
    "because", "since", "unless", "until", "whether", "however", "moreover", "furthermore",
    "therefore", "thus", "hence", "consequently", "nevertheless", "nonetheless", "instead",
    "rather", "meanwhile", "similarly", "conversely", "ultimately", "overall", "first", "second",
    "third", "finally", "not", "no", "never", "only", "just", "also", "too", "very", "more",
    "most", "less", "least", "much", "many", "such", "each", "every", "both", "either", "neither",
    "all", "any", "some", "other", "another", "same", "own", "its", "it", "they", "them", "their",
    "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "i", "me", "my", "this",
    "these", "those", "there", "here", "one", "often", "still", "already", "merely", "clearly",
    "indeed", "certainly", "perhaps", "typically", "generally", "specifically", "additionally",
})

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
_RE_WORD_SPLIT = re.compile(r"[A-Za-z]+|\d+|[^\w\s]|\n+")


def sanitize_passage_text(raw: Any) -> str:
    """Guards against `None`, `NaN`/`np.floating` NaN, `pd.NA`, empty string, or pure-whitespace passages (`#BH-3.1`)."""
    if raw is None:
        return "."
    if isinstance(raw, (float, np.floating)) and math.isnan(float(raw)):
        return "."
    s = str(raw)
    if s.strip() in ("", "<NA>", "nan", "NaN", "None", "null"):
        return "."
    return s


def mask_topic_preserve_syntax_lean(text: str) -> str:
    """Replaces open-class lexical stems with morphological shape tags while preserving closed-class words & typography."""
    out: List[str] = []
    for tok in re.findall(r"[A-Za-z]+|\d+|\s+|[^\w\s]", str(text)):
        if tok[0].isalpha():
            lw = tok.lower()
            if lw in _CLOSED_CLASS_WORDS:
                out.append(lw if tok.islower() else tok[0] + lw[1:])
            elif tok.isupper() and len(tok) >= 2:
                out.append("ACR")
            elif lw.endswith("tion") or lw.endswith("ment") or lw.endswith("ity"):
                out.append("NOM")
            elif lw.endswith("ly") and len(lw) >= 5:
                out.append("ADV")
            elif lw.endswith("ing") and len(lw) >= 5:
                out.append("ING")
            elif lw.endswith("ed") and len(lw) >= 4:
                out.append("PST")
            elif len(lw) >= 8:
                out.append("WL")
            elif len(lw) >= 5:
                out.append("WM")
            else:
                out.append("WS")
        elif tok[0].isdigit():
            out.append("9" * min(len(tok), 3))
        else:
            out.append(tok)
    return "".join(out)


def extract_offline_structural_and_char_features(
    texts: Sequence[Any],
    n_char_buckets: int = 2048,
    char_dtype: Any = np.float16,
) -> Dict[str, np.ndarray]:
    """
    Deterministic, zero-dependency raw-text structural & syntactic fingerprinter shared 1-to-1
    between `export_kaggle_offline_weights_bundle.py` and `vox_v3_kaggle_offline_code_submission.ipynb`.
    """
    N = len(texts)
    K = np.zeros((N, 64), dtype=np.float32)
    E = np.ones((N, 64), dtype=np.float32)
    Cad = np.zeros((N, 16), dtype=np.float32)
    Mkv72 = np.zeros((N, 72), dtype=np.float32)
    X_char = np.zeros((N, int(n_char_buckets)), dtype=char_dtype)
    row_scratch = np.zeros(int(n_char_buckets), dtype=np.float32)
    wlens = np.zeros(N, dtype=np.float64)
    mask_mod = int(n_char_buckets) - 1
    assert (int(n_char_buckets) & mask_mod) == 0, "n_char_buckets must be a power of 2"

    for i, raw in enumerate(texts):
        s = sanitize_passage_text(raw)
        st_str = s.strip()
        words_raw = st_str.split()
        w_cnt = max(float(len(words_raw)), 5.0)
        wlens[i] = w_cnt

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

        E[i, 0:21] = w_cnt / 50.0
        E[i, 21:37] = max(w_cnt / 50.0, line_cnt / 4.0)
        E[i, 37:43] = 1.0
        E[i, 43:45] = para_cnt
        E[i, 45:48] = w_cnt / 50.0
        E[i, 48:55] = sent_cnt / 4.0
        E[i, 55:64] = w_cnt / 50.0

        c_len = max(float(len(st_str)), 1.0)
        sents_rough = [seg.strip() for seg in re.split(r"[.!?]+(?:\s+|$)", st_str) if seg.strip()]
        slens = np.array([max(len(sg.split()), 1) for sg in sents_rough], dtype=np.float64) if sents_rough else np.array([w_cnt])
        s_mean = float(np.mean(slens))
        s_std = float(np.std(slens)) if len(slens) >= 2 else 0.0
        w_lens = np.array([len(w) for w in words_raw], dtype=np.float64) if words_raw else np.array([4.0])
        Cad[i, 0] = math.log(w_cnt)
        Cad[i, 1] = math.log(c_len)
        Cad[i, 2] = c_len / w_cnt
        Cad[i, 3] = float(np.mean(w_lens))
        Cad[i, 4] = float(np.std(w_lens))
        Cad[i, 5] = float(np.mean(w_lens >= 8.0))
        Cad[i, 6] = math.log(sent_cnt)
        Cad[i, 7] = math.log(max(s_mean, 1.0))
        Cad[i, 8] = s_std / max(s_mean, 1.0)
        Cad[i, 9] = math.log(float(slens[0]))
        Cad[i, 10] = math.log(float(slens[-1]))
        Cad[i, 11] = math.log(float(slens[0]) / max(float(slens[-1]), 1.0))
        Cad[i, 12] = math.log(para_cnt)
        Cad[i, 13] = math.log(w_cnt / para_cnt)
        Cad[i, 14] = float(s.count(" ") + s.count("\n")) / c_len
        Cad[i, 15] = float(K[i, 14] + K[i, 11] + K[i, 12] + K[i, 4] + K[i, 5] + K[i, 7]) / sent_cnt

        toks = _RE_WORD_SPLIT.findall(s)
        if len(toks) >= 3:
            roles = np.empty(len(toks), dtype=np.int64)
            sent_st = True
            for ti, tk in enumerate(toks):
                if "\n" in tk or tk in ("*", "#", "`", "-"):
                    roles[ti] = 5
                    if "\n" in tk:
                        sent_st = True
                elif tk in (".", "!", "?"):
                    roles[ti] = 7
                    sent_st = True
                elif tk in (";", ":", "\u2014", "\u2013"):
                    roles[ti] = 4
                elif tk == ",":
                    roles[ti] = 3
                elif tk in ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "(", ")", "[", "]"):
                    roles[ti] = 6
                elif tk[0].isalpha():
                    if sent_st:
                        roles[ti] = 0
                        sent_st = False
                    elif tk.lower() in _CLOSED_CLASS_WORDS:
                        roles[ti] = 1
                    else:
                        roles[ti] = 2
                else:
                    roles[ti] = 2
            cnt_m = np.zeros((8, 8), dtype=np.float64)
            np.add.at(cnt_m, (roles[:-1], roles[1:]), 1.0)
            P_m = (cnt_m + 0.20) / (cnt_m.sum(axis=1, keepdims=True) + 1.60)
            occ_m = np.bincount(roles, minlength=8).astype(np.float64) / float(len(roles))
            Mkv72[i, :64] = P_m.ravel().astype(np.float32)
            Mkv72[i, 64:72] = occ_m.astype(np.float32)

        row_scratch.fill(0.0)
        masked_s = " " + mask_topic_preserve_syntax_lean(st_str)[:2400] + " "
        b_arr = masked_s.encode("utf-8", errors="ignore")
        L_b = len(b_arr)
        for ng in (3, 4):
            if L_b >= ng:
                for pos in range(L_b - ng + 1):
                    h = 2166136261
                    for k_off in range(ng):
                        h = ((h ^ b_arr[pos + k_off]) * 16777619) & 0xFFFFFFFF
                    row_scratch[h & mask_mod] += 1.0
        np.sqrt(row_scratch, out=row_scratch)
        nrm_c = float(np.linalg.norm(row_scratch))
        if nrm_c > 1e-8:
            row_scratch /= nrm_c
        X_char[i] = row_scratch.astype(char_dtype)

    rates_log = np.log1p(K / np.maximum(E, 1e-4)).astype(np.float32)
    X_dense_152 = np.hstack([rates_log, Cad, Mkv72]).astype(np.float32)
    return {
        "K_64": K,
        "E_64": E,
        "X_dense_152": X_dense_152,
        "X_char": X_char,
        "wlens": wlens,
    }


def score_poisson_64_unary(
    K_64: np.ndarray,
    E_64: np.ndarray,
    beta_poisson: np.ndarray,
    w_overdisp: np.ndarray,
    base_rate_64: np.ndarray,
) -> np.ndarray:
    K = np.asarray(K_64, dtype=np.float64)
    E = np.asarray(E_64, dtype=np.float64)
    beta = np.asarray(beta_poisson, dtype=np.float64)
    w = np.asarray(w_overdisp, dtype=np.float64)
    lam0 = np.asarray(base_rate_64, dtype=np.float64)
    eb = np.exp(np.clip(beta, -3.0, 3.0))
    term1 = (K * w[None, :]) @ beta.T
    term2 = (E * (w * lam0)[None, :]) @ eb.T
    S = term1 - term2
    return S - np.mean(S, axis=1, keepdims=True)


# =============================================================================
# 3. Lean Prompt-Disjoint 5-Fold Splitter & Memory-Frugal (`< 150 MB`) Fitters
# =============================================================================

def make_prompt_5folds_lean(pids: np.ndarray, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    by_p: Dict[str, List[int]] = defaultdict(list)
    for idx, pid in enumerate(pids):
        by_p[str(pid)].append(idx)
    sorted_p = sorted(by_p.keys(), key=lambda k: (-len(by_p[k]), k))
    fold_bins: List[List[int]] = [[] for _ in range(n_splits)]
    for rank_i, pid in enumerate(sorted_p):
        fold_bins[rank_i % n_splits].extend(by_p[pid])
    all_n = len(pids)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for f_i in range(n_splits):
        va = np.array(sorted(fold_bins[f_i]), dtype=np.int64)
        mask = np.ones(all_n, dtype=bool)
        mask[va] = False
        tr = np.where(mask)[0].astype(np.int64)
        folds.append((tr, va))
    return folds


def demean_by_groups(X: np.ndarray, pids: np.ndarray) -> np.ndarray:
    """Subtracts group centroid on multi-row groups (`|g| >= 2`), leaving singletons untouched."""
    Xo = np.asarray(X, dtype=np.float64).copy()
    by_p: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(pids):
        by_p[str(p)].append(i)
    for g in by_p.values():
        if len(g) >= 2:
            ii = np.asarray(g, dtype=np.int64)
            Xo[ii] -= np.mean(Xo[ii], axis=0, keepdims=True)
    return Xo


def fit_prompt_debiased_linear_head_lowdim(
    X: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    n_classes: int = 18,
    reg_frac: float = 0.14,
    lambda_prompt: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xf = np.asarray(X, dtype=np.float64)
    N, D = Xf.shape
    by_p: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(pids):
        by_p[str(p)].append(i)
    m_grps = [np.asarray(g, dtype=np.int64) for g in by_p.values() if len(g) >= 2]

    s_hat = np.zeros((n_classes, D), dtype=np.float64)
    z_row = np.zeros_like(Xf)
    for _ in range(4):
        z_row.fill(0.0)
        for ii in m_grps:
            zp = np.mean(Xf[ii] - s_hat[y[ii]], axis=0, keepdims=True)
            z_row[ii] = zp
        for c in range(n_classes):
            mc = y == c
            if np.any(mc):
                s_hat[c] = np.mean(Xf[mc] - z_row[mc], axis=0)
        s_hat -= np.mean(s_hat, axis=0, keepdims=True)

    E_res = Xf - s_hat[y] - z_row
    S_E = (E_res.T @ E_res) / float(max(N - len(m_grps), 1))
    S_P = (z_row.T @ z_row) / float(max(N, 1))
    S_tot = S_E + float(lambda_prompt) * S_P
    tr_tot = max(float(np.trace(S_tot)) / float(D), 1e-5)
    tr_e = max(float(np.trace(S_E)) / float(D), 1e-5)
    W_unary = solve(S_tot + float(reg_frac) * tr_tot * np.eye(D), s_hat.T, assume_a="pos")
    b_unary = -0.5 * np.sum(s_hat.T * W_unary, axis=0)
    W_within = solve(S_E + float(reg_frac) * tr_e * np.eye(D), s_hat.T, assume_a="pos")
    return W_unary.astype(np.float32), b_unary.astype(np.float32), W_within.astype(np.float32)


def fit_and_oof_primal_char(
    X_char_f16: np.ndarray,
    y_all: np.ndarray,
    p_all: np.ndarray,
    folds_5: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_classes: int = 18,
    gamma_prompt: float = 0.75,
    reg_oof: float = 0.18,
    reg_full: float = 0.16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ultra-low-RAM (`~26 MB` total!) tiled primal `(D, D)` (`D = 2,048`) prompt-debiased ridge solver:
    eliminates `(2699, 2699)` Gram matrices completely so Windows `PeakWorkingSetSize < 140 MB`!
    """
    N, D = X_char_f16.shape
    cov_buf = np.empty((D, D), dtype=np.float32)

    def _fit_primal_subset(idx_tr: np.ndarray, reg_f: float) -> Tuple[np.ndarray, np.ndarray]:
        n_sub = len(idx_tr)
        by_p: Dict[str, List[int]] = defaultdict(list)
        for glob_i in idx_tr:
            by_p[str(p_all[glob_i])].append(int(glob_i))

        cov_buf.fill(0.0)
        rhs = np.zeros((D, n_classes), dtype=np.float32)
        gf32 = np.float32(gamma_prompt)

        # Accumulate prompt-debiased `X_clean^T X_clean` and `X_clean^T Y_oh` prompt-by-prompt in `< 1 MB` scratch!
        for g_rows in by_p.values():
            ii = np.asarray(g_rows, dtype=np.int64)
            Xg = X_char_f16[ii].astype(np.float32)
            if len(ii) >= 2:
                Xg -= gf32 * np.mean(Xg, axis=0, keepdims=True)
            np.add(cov_buf, Xg.T @ Xg, out=cov_buf)
            Yg = np.full((len(ii), n_classes), -1.0 / float(n_classes), dtype=np.float32)
            Yg[np.arange(len(ii)), y_all[ii]] += np.float32(1.0)
            rhs += Xg.T @ Yg

        tr_c = max(float(np.trace(cov_buf, dtype=np.float64)) / float(D), 1e-5)
        cov_buf[np.diag_indices(D)] += np.float32(float(reg_f) * tr_c)
        cf = cho_factor(cov_buf, lower=True, overwrite_a=True, check_finite=False)
        W_sub = cho_solve(cf, rhs, overwrite_b=True, check_finite=False).astype(np.float32)

        # Compute intercept in 512-row tiles
        mean_sc = np.zeros(n_classes, dtype=np.float64)
        for s0 in range(0, n_sub, 512):
            sub_i = idx_tr[s0 : s0 + 512]
            mean_sc += np.sum((X_char_f16[sub_i].astype(np.float32) @ W_sub).astype(np.float64), axis=0)
        b_sub = (-mean_sc / float(max(n_sub, 1))).astype(np.float32)
        return W_sub, b_sub

    oof_char = np.zeros((N, n_classes), dtype=np.float64)
    for itr, iva in folds_5:
        Wf, bf = _fit_primal_subset(itr, reg_oof)
        sc_u = (X_char_f16[iva].astype(np.float32) @ Wf + bf[None, :]).astype(np.float64)
        sc_u -= sc_u.mean(axis=1, keepdims=True)
        sc_w = demean_by_groups(sc_u, p_all[iva])
        sc_w -= sc_w.mean(axis=1, keepdims=True)
        oof_char[iva] = 0.25 * sc_u + 0.75 * sc_w

    W_full, b_full = _fit_primal_subset(np.arange(N, dtype=np.int64), reg_full)
    del cov_buf
    return oof_char, W_full.astype(np.float16), b_full


def fit_intra28_paired_fisher(
    X: np.ndarray,
    y: np.ndarray,
    pids: np.ndarray,
    alpha: float = 0.25,
) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float64)
    D = Xf.shape[1]
    by_p: Dict[str, Dict[int, int]] = defaultdict(dict)
    for i, p in enumerate(pids):
        by_p[str(p)][int(y[i])] = i

    W28 = np.zeros((D, len(INTRA_28_PAIRS)), dtype=np.float32)
    for k28, (ca, cb) in enumerate(INTRA_28_PAIRS):
        ia = [cm[ca] for cm in by_p.values() if ca in cm and cb in cm]
        ib = [cm[cb] for cm in by_p.values() if ca in cm and cb in cm]
        if len(ia) < 4:
            continue
        Df = Xf[ia] - Xf[ib]
        P_n = len(Df)
        d_bar = np.mean(Df, axis=0)
        C_m = Df - d_bar[None, :]
        K_m = C_m @ C_m.T
        sol = solve(K_m + float(alpha) * float(P_n) * np.eye(P_n), C_m @ d_bar, assume_a="pos")
        w = (d_bar - C_m.T @ sol) / float(alpha)
        sd = max(float(np.std(Df @ w)), 1e-6)
        W28[:, k28] = (w / sd).astype(np.float32)
    return W28


def fit_subspace_cond_gauss_and_odd(
    Z_sub: np.ndarray,
    y_sub: np.ndarray,
    p_sub: np.ndarray,
    rank_v: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits 28-pair Conditional Gaussian Sibling Scorer `(W_cg, Lv_cg, Rv_cg, ma_cg)` AND `3*D` Odd Interaction
    `[d, d*a, d*|d|]` `W_odd` directly in a live-projectable subspace `Z_sub (N, D)`.
    """
    Zf = np.asarray(Z_sub, dtype=np.float64)
    D = Zf.shape[1]
    _, pinv, pcnt = np.unique(p_sub, return_inverse=True, return_counts=True)
    gsum = np.zeros((len(pcnt), D), dtype=np.float64)
    np.add.at(gsum, pinv, Zf)
    by_pg: Dict[int, Dict[int, int]] = defaultdict(dict)
    for ri in range(len(y_sub)):
        gi = int(pinv[ri])
        if pcnt[gi] >= 6:
            by_pg[gi][int(y_sub[ri])] = ri
    pg_items = list(by_pg.items())

    r_eff = min(int(rank_v), D)
    W_cg = np.zeros((len(INTRA_28_PAIRS), D), dtype=np.float32)
    Lv_cg = np.zeros((len(INTRA_28_PAIRS), D, r_eff), dtype=np.float32)
    Rv_cg = np.zeros((len(INTRA_28_PAIRS), D, r_eff), dtype=np.float32)
    ma_cg = np.zeros((len(INTRA_28_PAIRS), D), dtype=np.float32)
    W_odd = np.zeros((len(INTRA_28_PAIRS), 3 * D), dtype=np.float32)

    for k28, (ca, cb) in enumerate(INTRA_28_PAIRS):
        gl = [g for g, cm in pg_items if ca in cm and cb in cm]
        ia = [cm[ca] for _, cm in pg_items if ca in cm and cb in cm]
        ib = [cm[cb] for _, cm in pg_items if ca in cm and cb in cm]
        if len(ia) < 16:
            continue
        za, zb = Zf[ia], Zf[ib]
        Dx = za - zb
        Ax = 0.5 * (za + zb) - (gsum[gl] - za - zb) / np.maximum(pcnt[gl] - 2.0, 1.0)[:, None]
        md, ma = Dx.mean(0), Ax.mean(0)
        Xx = np.hstack([Dx - md, Ax - ma])
        Sx = (Xx.T @ Xx) / float(max(len(Dx) - 1, 1))
        sc_x = max(float(np.trace(Sx)) / float(2 * D), 1e-5)
        Sx = 0.50 * Sx + (0.50 * sc_x + 1e-5) * np.eye(2 * D)
        Bx = cho_solve(cho_factor(Sx[D:, D:], lower=True), Sx[:D, D:].T).T
        sch = Sx[:D, :D] - Bx @ Sx[:D, D:].T
        Cx = 0.5 * (sch + sch.T) + 0.05 * sc_x * np.eye(D)
        cfx = cho_factor(Cx, lower=True)
        wx, Vx = 2.0 * cho_solve(cfx, md), 2.0 * cho_solve(cfx, Bx)
        Ux, sv_x, Vtx = svd(Vx, full_matrices=False)
        sqx = np.sqrt(np.maximum(sv_x[:r_eff], 0.0))
        lx, rx = Ux[:, :r_eff] * sqx[None, :], Vtx[:r_eff, :].T * sqx[None, :]
        sd_px = max(float(np.std((Dx @ wx) + np.sum((Dx @ lx) * ((Ax - ma) @ rx), axis=1))), 1e-6)
        W_cg[k28] = (wx / sd_px).astype(np.float32)
        Lv_cg[k28] = (lx / math.sqrt(sd_px)).astype(np.float32)
        Rv_cg[k28] = (rx / math.sqrt(sd_px)).astype(np.float32)
        ma_cg[k28] = ma.astype(np.float32)

        Phi = np.hstack([Dx, Dx * Ax, Dx * np.abs(Dx)])
        G_phi = (Phi.T @ Phi) / float(max(len(Phi), 1))
        tr_p = max(float(np.trace(G_phi)) / float(3 * D), 1e-5)
        w_phi = solve(G_phi + (0.55 * tr_p + 1e-5) * np.eye(3 * D), Phi.mean(0), assume_a="pos")
        sd_phi = max(float(np.std(Phi @ w_phi)), 1e-6)
        W_odd[k28] = (w_phi / sd_phi).astype(np.float32)

    return W_cg, Lv_cg, Rv_cg, ma_cg, W_odd


def fit_live_z29_clade_helmert(
    Z29_std: np.ndarray,
    y_all: np.ndarray,
    p_all: np.ndarray,
    wlens_all: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Fits 4-Clade heteroscedastic Sherman-Morrison Helmert variance parameters `v_{c,m}(T) = a_{c,m} + b_{c,m}*(100/T)`
    directly in the live-projectable `Z29_std` (`25,600-D -> 29-D`) subspace (`0` orphan `Z_{clade}` bases!).
    """
    Z_dm = demean_by_groups(Z29_std, p_all)
    D = Z_dm.shape[1]
    inv_t = 100.0 / np.maximum(wlens_all * 1.32, 20.0)
    out: Dict[str, np.ndarray] = {}
    for cname, ctup in DEFAULT_SIBLING_CLADES.items():
        k_c = len(ctup)
        mu_c = np.zeros((k_c, D), dtype=np.float32)
        va_c = np.ones((k_c, D), dtype=np.float32)
        vb_c = np.zeros((k_c, D), dtype=np.float32)
        for ui, cid in enumerate(ctup):
            mc = y_all == cid
            if np.sum(mc) >= 8:
                Zc = Z_dm[mc]
                mu_u = Zc.mean(axis=0)
                mu_c[ui] = mu_u.astype(np.float32)
                r2 = (Zc - mu_u[None, :]) ** 2
                x_t = inv_t[mc]
                xm = float(np.mean(x_t))
                xv = max(float(np.var(x_t)), 1e-4)
                rm = r2.mean(axis=0)
                slope = np.maximum(((x_t - xm)[:, None] * (r2 - rm[None, :])).mean(axis=0) / xv, 0.0)
                intercept = np.maximum(rm - slope * xm, 0.08 * np.maximum(rm, 1e-3))
                va_c[ui] = intercept.astype(np.float32)
                vb_c[ui] = slope.astype(np.float32)
        mu_c -= np.mean(mu_c, axis=0, keepdims=True)
        out[f"hm29_mu_{cname}"] = mu_c
        out[f"hm29_va_{cname}"] = va_c
        out[f"hm29_vb_{cname}"] = vb_c
    return out


def read_train_csv_lean(
    csv_path: str,
    selected_idx: np.ndarray,
) -> Tuple[List[str], List[str], List[str]]:
    import csv

    texts, models, prompts = [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        selected = set(map(int, selected_idx))
        n_rows = 0
        for i, row in enumerate(rdr):
            n_rows += 1
            if i not in selected:
                continue
            texts.append(str(row["text"]))
            models.append(str(row["model"]))  # Only selected development rows.
            prompts.append(str(row["prompt_id"]))
    return texts, models, prompts


# =============================================================================
# 4. Main Offline Weights Bundle Builder (`150` Prompts, `2,699` Passages)
# =============================================================================

def _legacy_array(archive: Any, key: str, fallback: np.ndarray) -> np.ndarray:
    """Read numeric or fixed-width string arrays without deserializing objects."""
    import warnings

    try:
        return archive[key]
    except ValueError as exc:
        if "Object arrays cannot be loaded" not in str(exc):
            raise
        warnings.warn(
            f"Skipping pickle-only legacy array {key!r}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return fallback


def _stage_m_bundle(
    res_dir: str,
    dev_idx: np.ndarray,
    tr_local: np.ndarray,
    va_local: np.ndarray,
    y_dev: np.ndarray,
    p_dev: np.ndarray,
    structural: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit Stage-M modalities on tr55 and calibrate Exact B3 on va25."""
    from pathlib import Path
    import sys

    results = Path(res_dir).resolve()
    stem = "stage_m_qwen3_8b_qlora"
    q_path = results / f"{stem}_2699.npz"
    adapter = results / f"{stem}_adapter"
    deploy_root = results.parent / "stage_m_deployable"
    reader_tags = ("modernbert_base", "roberta_base")
    readers = {
        tag: deploy_root / f"deployable_{tag}"
        for tag in reader_tags
        if (deploy_root / f"deployable_{tag}").is_dir()
    }

    def directory_bytes(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    mounts: Dict[str, Any] = {}
    for tag, path in readers.items():
        required = (
            "reader_manifest.json",
            "role_head.pt",
            "openpool_multiview_head.npz",
            "hf_model/config.json",
        )
        if not all((path / name).is_file() for name in required):
            continue
        if not any((path / "hf_model").glob("*.safetensors")):
            continue
        reader_meta = json.loads((path / "reader_manifest.json").read_text(encoding="utf-8"))
        if reader_meta.get("tag", tag) != tag:
            raise ValueError(f"Reader tag mismatch in {path}")
        mounts[tag] = {
            "directory": path.name,
            "bytes": directory_bytes(path),
            "tag": tag,
            "z_white_dim": int(reader_meta.get("z_white_dim", 0)),
            "partition_fingerprint": reader_meta.get("partition_fingerprint"),
        }

    meta: Dict[str, Any] = {
        "enabled": False,
        "full_phase2_present": q_path.is_file(),
        "adapter_present": adapter.is_dir(),
        "available_readers": mounts,
        "mounted_components": {},
        "mounted_component_bytes": 0,
        "fit_rows": int(len(tr_local)),
        "calibration_rows": int(len(va_local)),
        "holdout_labels_accessed": False,
    }

    # Exact filename matching deliberately excludes all pilot packs.
    if not q_path.is_file():
        meta["disabled_reason"] = "Full Phase 2 feature pack absent"
        return {}, meta

    if not adapter.is_dir():
        meta["disabled_reason"] = "Full Phase 2 adapter absent"
        return {}, meta

    required_adapter = (
        "adapter_config.json",
        "reader_manifest.json",
        "role_head.pt",
        "openpool_multiview_head.npz",
    )
    if not all((adapter / name).is_file() for name in required_adapter):
        raise ValueError(f"Incomplete Stage-M adapter directory: {adapter}")
    if not any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ValueError(f"Missing adapter weights in {adapter}")

    adapter_meta = json.loads((adapter / "reader_manifest.json").read_text(encoding="utf-8"))
    if adapter_meta.get("schema_version") != "stage_m_v1":
        raise ValueError(f"Unsupported Stage-M adapter schema in {adapter}")
    if int(adapter_meta.get("manifest_revision", 0)) != 2:
        raise ValueError(f"Unsupported Stage-M adapter revision in {adapter}")

    src = os.path.join(REPO_ROOT, "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    from ntl_ext.stage_m_set_transformer_and_domain_adapt import (
        AffineLogitLOOEMDebiaser,
        ExactTwoFactorLOOEMModel,
        batched_exact_b3_forward_and_multi_psi_marginals,
        degree_bin_key,
        fit_degree_binned_eb_stacker,
        select_fold_local_zwhite_rank_cap,
    )

    C = len(SORTED_18_MODELS)
    bins = ("m1", "m2_6", "m7_12", "m13_17", "m18")
    y_tr, y_va = y_dev[tr_local], y_dev[va_local]
    p_tr, p_va = p_dev[tr_local], p_dev[va_local]
    arrays: Dict[str, np.ndarray] = {
        "stage_m_schema_version": np.asarray("stage_m_v1", dtype="<U16"),
        "stage_m_manifest_revision": np.asarray(2, dtype=np.int32),
        "stage_m_degree_bins": np.asarray(
            [[1, 1], [2, 6], [7, 12], [13, 17], [18, 18]], dtype=np.int16
        ),
        "stage_m_degree_bin_names": np.asarray(bins, dtype="<U12"),
    }

    def read_features(pack: Any, key: str) -> np.ndarray:
        x = np.asarray(pack[key])
        if x.ndim != 2 or x.shape[0] != 2699 or x.shape[1] < 1:
            raise ValueError(f"Invalid Stage-M feature shape for {key}: {x.shape}")
        x = np.asarray(x[dev_idx], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite Stage-M development features in {key}")
        return x

    with np.load(q_path, allow_pickle=False) as q:
        q_logits = read_features(q, "logits_2699_ens")
        q_white = read_features(q, "Z_white_2699")
        if q_logits.shape[1] != C:
            raise ValueError("Stage-M Qwen logits must have 18 columns")
        if "pairs_28" in q.files and not np.array_equal(q["pairs_28"], INTRA_28_PAIRS):
            raise ValueError("Stage-M Qwen canonical pair order mismatch")

    if int(adapter_meta.get("z_white_dim", q_white.shape[1])) != q_white.shape[1]:
        raise ValueError("Stage-M Qwen feature and adapter dimensions disagree")

    features = {
        "struct152": np.asarray(structural, dtype=np.float32),
        "qwen3_8b": q_white,
    }
    priors = {"struct152": 0.06, "qwen3_8b": 0.26}
    sources = {
        "struct152": "X_dense_152",
        "qwen3_8b": "Z_white_2699",
    }
    mounted = {
        "qwen3_8b_adapter": {
            "directory": adapter.name,
            "bytes": directory_bytes(adapter),
            "repo": adapter_meta.get("repo"),
            "base_revision": adapter_meta.get("base_revision"),
        }
    }

    bert_candidates = (
        results / "stage_m_bidirectional_ce_v1_2699.npz",
        results / "stage_m_bidirectional_large_2699.npz",
    )
    for bert_path in bert_candidates:
        if not bert_path.is_file():
            continue
        with np.load(bert_path, allow_pickle=False) as pack:
            for tag in reader_tags:
                key = f"Z_white_2699_{tag}"
                if tag not in mounts or tag in features or key not in pack.files:
                    continue
                x = read_features(pack, key)
                expected = mounts[tag]["z_white_dim"]
                if expected and x.shape[1] != expected:
                    raise ValueError(f"Stage-M reader dimension mismatch for {tag}")
                features[tag] = x
                priors[tag] = 0.22
                sources[tag] = key
                mounted[tag] = mounts[tag]

    def groups_for(pids: np.ndarray) -> List[List[int]]:
        by_prompt: Dict[str, List[int]] = defaultdict(list)
        for i, pid in enumerate(pids):
            by_prompt[str(pid)].append(i)
        return list(by_prompt.values())

    tr_groups = groups_for(p_tr)
    va_groups = groups_for(p_va)
    if set(p_tr.tolist()) & set(p_va.tolist()):
        raise ValueError("Stage-M training and calibration prompts overlap")

    class ExportableEB(ExactTwoFactorLOOEMModel):
        """Capture the actual five OOF projection fits and final training fit."""

        def _fit_core_arrays(self, X_raw, y_int, pids):
            pack = super()._fit_core_arrays(X_raw, y_int, pids)
            projection = pack["P_pca"]
            if projection is not None and projection.shape[1] > 384:
                raise ValueError("Stage-M SVD cap exceeds 384 dimensions")
            if len(y_int) < len(y_tr):
                fold = self.export_fold
                self.export_fold += 1
                prefix = f"stage_m_{self.export_tag}_fold{fold}_"
                held_out = ~np.isin(p_tr, np.unique(np.asarray(pids)))
                arrays[prefix + "validation_idx"] = dev_idx[tr_local[held_out]].astype(np.int32)
                arrays[prefix + "mu_0"] = np.asarray(pack["mu_0"], dtype=np.float32)
                arrays[prefix + "sd_0"] = np.asarray(pack["sd_0"], dtype=np.float32)
                arrays[prefix + "P_pca"] = (
                    np.asarray(projection, dtype=np.float32)
                    if projection is not None
                    else np.eye(X_raw.shape[1], dtype=np.float32)
                )
            return pack

    models: Dict[str, Any] = {}
    order = list(features)
    caps: Dict[str, int] = {}
    for tag, x in features.items():
        x_tr = x[tr_local]
        cap = None
        if tag != "struct152":
            cap = select_fold_local_zwhite_rank_cap(
                x_tr, y_tr, p_tr, n_classes=C,
                cand_dims=(96, 192, 384), hard_max_dim=384,
            )
            cap = min(384, x.shape[1], int(cap or x.shape[1]))
        model = ExportableEB(
            n_classes=C, beta_attn=0.0, qda_weight=0.18, max_pca_dim=cap,
        )
        model.export_tag = tag
        model.export_fold = 0
        model.fit_with_oof(x_tr, y_tr, p_tr, n_oof_splits=5)
        if model.export_fold != 5:
            raise RuntimeError(f"Expected five fold-local Stage-M fits for {tag}")
        models[tag] = model
        prefix = f"stage_m_{tag}_"
        pk = model._pack_full_
        caps[tag] = int(pk["D_eff"])
        for key, value in pk.items():
            if value is None:
                if key == "P_pca":
                    arrays[prefix + key] = np.eye(x.shape[1], dtype=np.float32)
                continue
            arr = np.asarray(value)
            if arr.dtype.kind not in "biuf":
                raise TypeError(f"Non-numeric EB parameter {tag}/{key}")
            arrays[prefix + key] = arr
        arrays[prefix + "clip_z"] = np.asarray(model.clip_z, dtype=np.float64)
        arrays[prefix + "qda_weight"] = np.asarray(model.qda_weight, dtype=np.float64)
        arrays[prefix + "b3_temperature"] = np.asarray(
            [model.b3_degree_temperature(m) for m in range(1, C + 1)],
            dtype=np.float64,
        )
        arrays[prefix + "b3_pqda_temperature"] = np.asarray(
            [model.b3_degree_temperature(m, use_qda_partial=True) for m in range(1, C + 1)],
            dtype=np.float64,
        )
        del x_tr
        gc.collect()

    arrays["stage_m_eb_order"] = np.asarray(order, dtype="<U48")
    arrays["stage_m_eb_rank_caps"] = np.asarray([caps[t] for t in order], dtype=np.int32)
    prior_vector = [priors[t] for t in order]
    stacks: Dict[str, Any] = {}
    for name, attr in (
        ("eb", "oof_bins_"),
        ("b3", "oof_b3_bins_"),
        ("b3_pqda", "oof_b3_pqda_bins_"),
    ):
        stack = fit_degree_binned_eb_stacker(
            models, order, y_tr, prior_weights=prior_vector, oof_attr=attr,
        )
        stacks[name] = stack["weights"]
        arrays[f"stage_m_{name}_weights"] = np.stack(
            [stack["weights"][key][0] for key in bins]
        ).astype(np.float64)
        arrays[f"stage_m_{name}_beta"] = np.asarray(
            [stack["weights"][key][1] for key in bins], dtype=np.float64
        )

    affine = AffineLogitLOOEMDebiaser(n_classes=C)
    affine.fit(q_logits[tr_local], y_tr, p_tr, tr_groups, ref_rms=3.455434)
    for key in ("scale_norm_", "Delta_", "Delta_sq_", "sigma2_", "eta_b_", "b_intercept_"):
        arrays["stage_m_affine_" + key.rstrip("_")] = np.asarray(
            getattr(affine, key), dtype=np.float64
        )

    # Use a deterministic, label-independent collection of uneven validation groups.
    rng = np.random.default_rng(42)
    partial_groups: List[List[int]] = []
    for j, group in enumerate(va_groups):
        shuffled = rng.permutation(group).tolist()
        first = min(2 + j % 16, len(shuffled) - 1)
        partial_groups.append(shuffled[:first])
        partial_groups.append(shuffled[first:])
    partial_groups = [g for g in partial_groups if g]
    single_groups = [[i] for i in range(len(y_va))]
    tau = 0.55

    def predict_eb(groups, pqda):
        weights = stacks["b3_pqda" if pqda else "b3"]
        unary = np.zeros((len(y_va), C), dtype=np.float64)
        grams: Dict[int, np.ndarray] = {}
        rows_by_bin: Dict[str, List[int]] = defaultdict(list)
        for group in groups:
            rows_by_bin[degree_bin_key(len(group), C)].extend(group)
        for k, tag in enumerate(order):
            u, g = models[tag].compute_exact_b3_unary_and_gram(
                features[tag][va_local], groups, use_temp=True,
                use_qda_m18=True, use_qda_partial=pqda,
            )
            for key, rows in rows_by_bin.items():
                w, beta = weights[key]
                unary[rows] += float(beta * w[k]) * u[rows]
            for degree, gram in g.items():
                w, beta = weights[degree_bin_key(degree, C)]
                if degree not in grams:
                    grams[degree] = np.zeros((C, C), dtype=np.float64)
                grams[degree] += float(beta * w[k]) * gram
        return unary, grams

    def fit_gamma(base, eb, rows):
        rows = np.asarray(rows, dtype=np.int64)
        if not len(rows):
            raise ValueError("Empty Stage-M calibration group")
        target = y_va[rows]

        def objective(gamma):
            logits = (1.0 - gamma) * base[rows] + gamma * eb[rows]
            nll = -np.mean(log_softmax(logits, axis=1)[np.arange(len(rows)), target])
            return float(nll + 0.020 * (gamma - 0.35) ** 2)

        opt = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
        if not opt.success:
            raise RuntimeError("Stage-M gamma calibration failed")
        return float(opt.x)

    raw_va = q_logits[va_local].astype(np.float64)
    raw_va -= raw_va.mean(axis=1, keepdims=True)
    singleton_base = raw_va * float(affine.scale_norm_)
    singleton_eb, _ = predict_eb(single_groups, False)
    gamma_single = fit_gamma(singleton_base, singleton_eb, np.arange(len(y_va)))
    full_base, _ = affine.compute_exact_b3_unary_and_gram(raw_va, va_groups)
    full_eb, _ = predict_eb(va_groups, False)
    full_rows = [i for g in va_groups if len(g) == C for i in g]
    gamma_full = fit_gamma(full_base / tau, full_eb, full_rows)

    part_base, part_grams = affine.compute_exact_b3_unary_and_gram(raw_va, partial_groups)
    part_rows = [i for g in partial_groups if 2 <= len(g) < C for i in g]
    psi_grid = (0.0, 0.35, 0.65, 1.0)
    best = None
    for pqda in (False, True):
        eb_u, eb_g = predict_eb(partial_groups, pqda)
        gamma_part = fit_gamma(part_base / tau, eb_u, part_rows)
        fused = (1.0 - gamma_part) * part_base + gamma_part * tau * eb_u
        fused_grams = {
            m: (1.0 - gamma_part) * part_grams.get(m, np.zeros((C, C)))
            + gamma_part * tau * eb_g.get(m, np.zeros((C, C)))
            for m in set(part_grams) | set(eb_g)
        }
        for group in partial_groups:
            if len(group) == 1:
                i = group[0]
                fused[i] = (
                    (1.0 - gamma_single) * singleton_base[i]
                    + gamma_single * singleton_eb[i]
                )
        marginals = batched_exact_b3_forward_and_multi_psi_marginals(
            fused, partial_groups, fused_grams, psi_grid,
            tau=tau, scale_singletons_by_tau=False, force_numpy_ref=True,
        )
        for psi, marginal in zip(psi_grid, marginals):
            score = -float(np.mean(np.log(np.clip(
                marginal[part_rows, y_va[part_rows]], 1e-12, 1.0
            )))) + 0.004 * (psi - 1.0) ** 2
            if best is None or score < best[0] - (0.0003 if pqda and not best[3] else 0.0):
                best = (score, float(psi), gamma_part, pqda)

    if best is None or not np.isfinite(best[0]):
        raise RuntimeError("Stage-M Exact B3 calibration failed")
    _, psi, gamma_part, use_pqda = best
    arrays["stage_m_b3_gamma"] = np.asarray(
        [gamma_single, gamma_part, gamma_full], dtype=np.float64
    )
    arrays["stage_m_b3_psi"] = np.asarray(psi, dtype=np.float64)
    arrays["stage_m_b3_partial_qda"] = np.asarray(use_pqda, dtype=np.uint8)
    arrays["stage_m_b3_tau"] = np.asarray(tau, dtype=np.float64)

    meta.update({
        "enabled": True,
        "schema_version": "stage_m_v1",
        "manifest_revision": 2,
        "phase2_pack": q_path.name,
        "mounted_components": mounted,
        "mounted_component_bytes": sum(int(v["bytes"]) for v in mounted.values()),
        "external_base_model": adapter_meta.get("repo"),
        "external_base_revision": adapter_meta.get("base_revision"),
        "external_base_bytes_included": False,
        "feature_keys": sources,
        "eb_order": order,
        "degree_bins": [[1, 1], [2, 6], [7, 12], [13, 17], [18, 18]],
        "svd_rank_caps": caps,
        "oof_folds": 5,
        "exact_b3": {
            "gamma_singleton": gamma_single,
            "gamma_partial": gamma_part,
            "gamma_full": gamma_full,
            "gamma_bounds": [0.0, 1.0],
            "psi_scale": psi,
            "partial_group_qda": bool(use_pqda),
            "tau": tau,
            "validation_objective": float(best[0]),
            "affine_source": "qwen3_8b/logits_2699_ens",
            "singleton_source": "row_centered_qwen_logits_times_affine_scale",
            "stacker": "b3_pqda" if use_pqda else "b3",
            "grouped_fusion": "(1-gamma)*affine + gamma*tau*eb",
            "singleton_fusion": "(1-gamma)*singleton_base + gamma*eb",
        },
    })
    return arrays, meta


def export_offline_bundle(
    out_dir: str = os.path.join(REPO_ROOT, "results", "kaggle_offline_bundle"),
    res_dir: str = os.path.join(REPO_ROOT, "results", "vox_v2_final"),
    scratch_dir: str = SCRATCH_DEFAULT,
) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)

    train_csv = os.path.join(REPO_ROOT, "train.csv")
    if not os.path.exists(train_csv):
        train_csv = os.path.join(scratch_dir, "train.csv")
    C = len(SORTED_18_MODELS)
    vfree_unary_path = os.path.join(res_dir, "stage_j_single_passage_vfree_unary.npz")
    with np.load(vfree_unary_path, allow_pickle=False) as vf:
        tr_idx = vf["tr_idx"].astype(np.int64)
        va_idx = vf["va_idx"].astype(np.int64)
        dev_idx = np.union1d(tr_idx, va_idx)
        if (
            tr_idx.shape != (1457,) or va_idx.shape != (684,)
            or dev_idx.shape != (2141,)
            or dev_idx[0] < 0 or dev_idx[-1] >= 2699
            or not np.all(np.diff(tr_idx) > 0)
            or not np.all(np.diff(va_idx) > 0)
        ):
            raise ValueError("Invalid canonical tr55/va25 split indices")

        # All subsequent competition arrays use compact development coordinates.
        N_all = len(dev_idx)
        dev119_idx = np.arange(N_all, dtype=np.int64)
        tr55_idx = np.searchsorted(dev_idx, tr_idx)
        va25_idx = np.searchsorted(dev_idx, va_idx)
        global_to_dev = np.full(2699, -1, dtype=np.int64)
        global_to_dev[dev_idx] = dev119_idx
        S_vfree_2699 = np.zeros((N_all, C), dtype=np.float64)
        S_vfree_2699[tr55_idx] = vf["S_tr_vfree_18"].astype(np.float64)
        S_vfree_2699[va25_idx] = vf["S_va_vfree_18"].astype(np.float64)
        S_vfree_2699 -= S_vfree_2699.mean(axis=1, keepdims=True)

    texts_2699, models_str, prompts_list = read_train_csv_lean(train_csv, dev_idx)
    if len(texts_2699) != N_all:
        raise ValueError("Development rows missing from train.csv")
    c2i = {m: i for i, m in enumerate(SORTED_18_MODELS)}
    y_2699 = np.asarray([c2i[m] for m in models_str], dtype=np.int64)
    p_2699 = np.asarray(prompts_list, dtype=str)
    n_unique_prompts = len(set(prompts_list))
    if n_unique_prompts != 119 or np.intersect1d(p_2699[tr55_idx], p_2699[va25_idx]).size:
        raise ValueError("Invalid development prompt partition")
    folds_5 = make_prompt_5folds_lean(p_2699, n_splits=5)

    # -------------------------------------------------------------------------
    # A. Raw-Text CPU Structural (152-D) + Char-8192 + 64-Event Poisson Engine
    # -------------------------------------------------------------------------
    print("[1/5] Fitting development-only structural, Poisson and char heads...", flush=True)
    cpu_feats = extract_offline_structural_and_char_features(texts_2699, n_char_buckets=2048, char_dtype=np.float16)
    K_64 = cpu_feats["K_64"]
    E_64 = cpu_feats["E_64"]
    X_152 = cpu_feats["X_dense_152"]
    X_char_f16 = cpu_feats["X_char"]
    wlens_2699 = cpu_feats["wlens"]
    del cpu_feats

    with np.load(os.path.join(res_dir, "stage_f_270k_structural_probs.npz"), allow_pickle=False) as fd:
        beta_poisson = _legacy_array(
            fd, "beta_poisson", np.zeros((C, 64), dtype=np.float32)
        ).astype(np.float32)
        w_overdisp = _legacy_array(
            fd, "w_overdisp", np.ones(64, dtype=np.float32)
        ).astype(np.float32)
    base_rate_64 = (K_64.sum(axis=0, dtype=np.float64) / np.maximum(E_64.sum(axis=0, dtype=np.float64), 1.0)).astype(np.float32)
    S_pois_2699 = score_poisson_64_unary(K_64, E_64, beta_poisson, w_overdisp, base_rate_64)
    del K_64, E_64

    struct_mu = X_152.mean(axis=0, dtype=np.float64).astype(np.float32)
    struct_sd = np.maximum(X_152.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
    X_152_std = np.clip((X_152 - struct_mu[None, :]) / struct_sd[None, :], -8.0, 8.0)

    oof_char, W_char8k_unary_f16, b_char8k_unary = fit_and_oof_primal_char(
        X_char_f16, y_2699, p_2699, folds_5, n_classes=C, gamma_prompt=0.75, reg_oof=0.18, reg_full=0.16
    )
    del X_char_f16
    gc.collect()

    oof_dense_struct = np.zeros((N_all, C), dtype=np.float64)
    for itr, iva in folds_5:
        mu_f = X_152[itr].mean(axis=0, keepdims=True)
        sd_f = np.maximum(X_152[itr].std(axis=0, keepdims=True), 1e-5)
        Xtr_s = np.clip((X_152[itr] - mu_f) / sd_f, -8.0, 8.0)
        Xva_s = np.clip((X_152[iva] - mu_f) / sd_f, -8.0, 8.0)
        Wu_f, bu_f, Ww_f = fit_prompt_debiased_linear_head_lowdim(Xtr_s, y_2699[itr], p_2699[itr], C, reg_frac=0.16)
        s_u = Xva_s @ Wu_f + bu_f[None, :]
        s_w = demean_by_groups(Xva_s, p_2699[iva]) @ Ww_f
        oof_dense_struct[iva] = 0.25 * (s_u - s_u.mean(1, keepdims=True)) + 0.75 * (s_w - s_w.mean(1, keepdims=True))

    oof_cpu_struct = 0.55 * oof_dense_struct + 0.45 * oof_char
    del oof_dense_struct, oof_char

    W_struct_unary, b_struct_unary, W_struct_within = fit_prompt_debiased_linear_head_lowdim(
        X_152_std, y_2699, p_2699, C, reg_frac=0.15
    )
    W_struct_pairs_28 = fit_intra28_paired_fisher(X_152_std, y_2699, p_2699, alpha=0.30)
    P_struct_28_full = X_152_std @ W_struct_pairs_28
    stage_m_structural = X_152
    del X_152, X_152_std
    gc.collect()

    # -------------------------------------------------------------------------
    # B. Complete Live `25,600-D -> 29-D` `Qwen3-4B-Base` Subspace Suite (`0` Orphan Weights!)
    # -------------------------------------------------------------------------
    print("[2/5] Bundling Live 25,600-D -> 29-D Open-Pool Fisher Basis & Complete 29-D Subspace Suite...", flush=True)
    w25k_path = os.path.join(scratch_dir, "W_pairs_25600d_pool_only.npz")
    assert os.path.exists(w25k_path), f"Missing {w25k_path}"
    pairs_25k_list: List[Tuple[int, int]] = []
    W_25k_rows: List[np.ndarray] = []
    with np.load(w25k_path, allow_pickle=False) as w25:
        w_keys = sorted([k for k in w25.files if k.startswith("w_")], key=lambda s: tuple(int(x) for x in s[2:].split("_")))
        for wk in w_keys:
            pts = wk[2:].split("_")
            pairs_25k_list.append((int(pts[0]), int(pts[1])))
            W_25k_rows.append(w25[wk].astype(np.float16))
    W_pairs_25600d_f16 = np.vstack(W_25k_rows)  # (29, 25600) explicit live 25,600-D -> 29-D basis!
    pairs_25600d_arr = np.asarray(pairs_25k_list, dtype=np.int64)
    del W_25k_rows
    gc.collect()

    # Map exact 2,699-row projections `Z_29_2699` across all 29 pairs of `W_pairs_25600d_f16`
    with np.load(os.path.join(res_dir, "stage_i_openpool_sibling_specialists.npz"), allow_pickle=False) as si:
        p36_lu = {(int(a), int(b)): col_i for col_i, (a, b) in enumerate(si["pairs_all"])}
        assert all(ab in p36_lu for ab in pairs_25k_list), "Missing pair in stage_i_openpool_sibling_specialists P_true25k!"
        cols_29 = np.array([p36_lu[ab] for ab in pairs_25k_list], dtype=np.int64)
        Z29_2699 = si["P_true25k"][np.ix_(dev_idx, cols_29)].astype(np.float32)

    z29_mu = Z29_2699.mean(axis=0, dtype=np.float64).astype(np.float32)
    z29_sd = np.maximum(Z29_2699.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
    Z29_std = (Z29_2699 - z29_mu[None, :]) / z29_sd[None, :]

    oof_z29 = np.zeros((N_all, C), dtype=np.float64)
    for itr, iva in folds_5:
        Wu_z, bu_z, Ww_z = fit_prompt_debiased_linear_head_lowdim(Z29_std[itr], y_2699[itr], p_2699[itr], C, reg_frac=0.12)
        sc_u = Z29_std[iva] @ Wu_z + bu_z[None, :]
        sc_w = demean_by_groups(Z29_std[iva], p_2699[iva]) @ Ww_z
        oof_z29[iva] = 0.25 * (sc_u - sc_u.mean(1, keepdims=True)) + 0.75 * (sc_w - sc_w.mean(1, keepdims=True))

    W_z29_unary, b_z29_unary, W_z29_within = fit_prompt_debiased_linear_head_lowdim(Z29_std, y_2699, p_2699, C, reg_frac=0.12)
    W_cg_29, Lv_cg_29, Rv_cg_29, ma_cg_29, W_odd87 = fit_subspace_cond_gauss_and_odd(Z29_std, y_2699, p_2699, rank_v=12)
    hm29_payload = fit_live_z29_clade_helmert(Z29_std, y_2699, p_2699, wlens_2699)
    del Z29_std
    gc.collect()

    # -------------------------------------------------------------------------
    # C. Open-pool plus development-only cross-perplexity.
    # -------------------------------------------------------------------------
    print("[3/5] Fitting development-only cross-perplexity heads...", flush=True)
    with np.load(os.path.join(res_dir, "stage_e_cross_perp_probs.npz"), allow_pickle=False) as xd:
        empty_x = np.empty((0, 196), dtype=np.float32)
        Xp_pool = _legacy_array(xd, "X_pool_xperp", empty_x).astype(np.float32)
        yp_pool = _legacy_array(
            xd, "y_pool_xperp", np.empty(0, dtype=np.int64)
        ).astype(np.int64)
        pool_ids = _legacy_array(
            xd, "p_pool_xperp", np.arange(len(Xp_pool), dtype=np.int64)
        )
        pp_pool = np.asarray([f"pool_{v}" for v in pool_ids], dtype=str)
        Xc_2699 = _legacy_array(
            xd, "X_comp_xperp", np.zeros((2699, 196), dtype=np.float32)
        )[dev_idx].astype(np.float32)

    if not (len(Xp_pool) == len(yp_pool) == len(pp_pool)):
        Xp_pool = empty_x
        yp_pool = np.empty(0, dtype=np.int64)
        pp_pool = np.empty(0, dtype="<U1")
    if len(Xp_pool):
        mu_xp_pool = Xp_pool.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd_xp_pool = np.maximum(Xp_pool.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
        Zxp_pool = np.clip((Xp_pool - mu_xp_pool[None, :]) / sd_xp_pool[None, :], -8.0, 8.0)
    else:
        Zxp_pool = empty_x
    mu_xp = Xc_2699.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_xp = np.maximum(Xc_2699.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
    Zxp_2699 = np.clip((Xc_2699 - mu_xp[None, :]) / sd_xp[None, :], -8.0, 8.0)
    Xc_raw_2699 = Xc_2699.copy()
    del Xp_pool, Xc_2699

    def _fit_xperp_lda_qda(Z_fit: np.ndarray, y_fit: np.ndarray, p_fit: np.ndarray):
        Zf = Z_fit.astype(np.float64)
        D_x = Zf.shape[1]
        means = np.zeros((C, D_x), dtype=np.float64)
        for c in range(C):
            mc = y_fit == c
            if np.any(mc):
                means[c] = Zf[mc].mean(axis=0)
        _, pinv, pcnt = np.unique(p_fit, return_inverse=True, return_counts=True)
        res = Zf - means[y_fit]
        psums = np.zeros((len(pcnt), D_x), dtype=np.float64)
        np.add.at(psums, pinv, res)
        vp = pcnt >= 2
        if np.any(vp):
            pm = psums[vp] / pcnt[vp][:, None]
            wp = pcnt[vp].astype(np.float64)
            S_pr = (pm.T * wp[None, :]) @ pm / max(float(wp.sum()), 1.0)
        else:
            S_pr = np.zeros((D_x, D_x), dtype=np.float64)
        S_w = (res.T @ res) / float(max(len(Zf), 1))
        S_t = S_w + 0.65 * S_pr
        tr_t = max(float(np.trace(S_t)) / float(D_x), 1e-5)
        S_r = S_t + (0.08 * tr_t + 1e-4) * np.eye(D_x)
        mc_c = means - means.mean(axis=0, keepdims=True)
        W_l = solve(S_r, mc_c.T, assume_a="pos")
        b_l = -0.5 * np.sum(mc_c.T * W_l, axis=0)
        W_w = solve(S_w + (0.10 * max(float(np.trace(S_w)) / float(D_x), 1e-5) + 1e-4) * np.eye(D_x), mc_c.T, assume_a="pos")

        ev, U = eigh(S_r)
        W_wh = U * (1.0 / np.sqrt(np.maximum(ev, 1e-7)))[None, :]
        Mw = mc_c @ W_wh
        ev_b, Ub = eigh(Mw @ Mw.T)
        r_c = min(17, D_x)
        ord_b = np.argsort(ev_b)[::-1][:r_c]
        V_b = (Mw.T @ Ub[:, ord_b]) / np.sqrt(np.maximum(ev_b[ord_b], 1e-9))[None, :]
        W_can = W_wh @ V_b

        Zf_c = Zf @ W_can
        c_mu = np.zeros((C, r_c), dtype=np.float64)
        c_cov = []
        pool_c = np.zeros((r_c, r_c), dtype=np.float64)
        for c in range(C):
            Zcs = Zf_c[y_fit == c]
            c_mu[c] = Zcs.mean(axis=0)
            Zc0 = Zcs - c_mu[c]
            cc = (Zc0.T @ Zc0) / float(max(len(Zc0), 1))
            c_cov.append(cc)
            pool_c += cc / float(C)
        precs = np.zeros((C, r_c, r_c), dtype=np.float64)
        logdets = np.zeros(C, dtype=np.float64)
        for c in range(C):
            Sc = 0.65 * pool_c + 0.35 * c_cov[c] + 0.05 * np.eye(r_c)
            _, ld = np.linalg.slogdet(Sc)
            precs[c] = np.linalg.inv(Sc)
            logdets[c] = float(ld)
        return W_l, b_l, W_w, W_can, c_mu, precs, logdets

    def _score_xperp_lda_qda(Z_ev: np.ndarray, pids_ev: np.ndarray, params_t) -> np.ndarray:
        W_l, b_l, W_w, W_can, c_mu, precs, logdets = params_t
        Ze = Z_ev.astype(np.float64)
        Sl = Ze @ W_l + b_l[None, :]
        Sw = demean_by_groups(Ze, pids_ev) @ W_w
        Zec = Ze @ W_can
        Sq = np.zeros((len(Ze), C), dtype=np.float64)
        for c in range(C):
            dfc = Zec - c_mu[c][None, :]
            Sq[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", dfc, precs[c], dfc) + logdets[c])
        return 0.20 * (Sl - Sl.mean(1, keepdims=True)) + 0.50 * (Sw - Sw.mean(1, keepdims=True)) + 0.30 * (Sq - Sq.mean(1, keepdims=True))

    oof_xperp = np.zeros((N_all, C), dtype=np.float64)
    for itr, iva in folds_5:
        mu_f_xp = Xc_raw_2699[itr].mean(axis=0, keepdims=True)
        sd_f_xp = np.maximum(Xc_raw_2699[itr].std(axis=0, keepdims=True), 1e-5)
        Ztr_xp = np.clip((Xc_raw_2699[itr] - mu_f_xp) / sd_f_xp, -8.0, 8.0)
        Zva_xp = np.clip((Xc_raw_2699[iva] - mu_f_xp) / sd_f_xp, -8.0, 8.0)
        Zj_f = np.vstack([Zxp_pool, Ztr_xp])
        yj_f = np.concatenate([yp_pool, y_2699[itr]])
        pj_f = np.concatenate([pp_pool, p_2699[itr]])
        oof_xperp[iva] = _score_xperp_lda_qda(Zva_xp, p_2699[iva], _fit_xperp_lda_qda(Zj_f, yj_f, pj_f))
    del Xc_raw_2699

    Z_joint_xp = np.vstack([Zxp_pool, Zxp_2699])
    y_joint_xp = np.concatenate([yp_pool, y_2699])
    p_joint_xp = np.concatenate([pp_pool, p_2699])
    W_xp_lin, b_xp_lin, W_xp_within, W_xp_can, c_mu_xp, prec_xp, logdet_xp = _fit_xperp_lda_qda(Z_joint_xp, y_joint_xp, p_joint_xp)
    W_xp_cg, Lv_xp_cg, Rv_xp_cg, ma_xp_cg, _ = fit_subspace_cond_gauss_and_odd(Z_joint_xp, y_joint_xp, p_joint_xp, rank_v=12)

    del Zxp_pool, Zxp_2699, Z_joint_xp
    gc.collect()

    # -------------------------------------------------------------------------
    # D. Assemble All 8 Lean-Triad & Council Streams & Fit Couplers on `dev119_idx`
    #    All competition arrays below contain development rows exclusively.
    # -------------------------------------------------------------------------
    print("[4/5] Fitting Lean-Triad (<12GB, 22m 1xT4) & Full-Council Swap-Calibrated Couplers...", flush=True)
    # `#373 A3.1`: Exact exporter-to-notebook parity — fit Qwen3-4B-Base stream strictly on live-reproducible `oof_z29`!
    oof_qwen4b_base = oof_z29 - oof_z29.mean(axis=1, keepdims=True)
    del oof_z29

    S_rslora_2699 = np.zeros((N_all, C), dtype=np.float64)
    with np.load(os.path.join(res_dir, "lora_270k_probs.npz"), allow_pickle=False) as ld:
        for idx_sp, key_sp, canonical, index_key in (
            (tr55_idx, "oof_tr_lora", tr_idx, "tr_idx"),
            (va25_idx, "p_va_lora", va_idx, "va_idx"),
        ):
            if index_key in ld.files:
                actual = _legacy_array(ld, index_key, canonical)
                if not np.array_equal(actual, canonical):
                    raise ValueError(f"LoRA split alignment mismatch for {index_key}")
            probs = _legacy_array(
                ld, key_sp, np.full((len(idx_sp), C), 1.0 / C, dtype=np.float32)
            ).astype(np.float64)
            if probs.shape != (len(idx_sp), C) or not np.isfinite(probs).all():
                raise ValueError(f"Invalid LoRA development array {key_sp}")
            lp_sp = np.log(np.clip(probs, 1e-7, 1.0))
            S_rslora_2699[idx_sp] = lp_sp - lp_sp.mean(axis=1, keepdims=True)

    with np.load(os.path.join(res_dir, "stage_g_bidir_clade_probs.npz"), allow_pickle=False) as gd:
        S_bidir_2699 = _legacy_array(
            gd, "S_comp_bidir_within", np.zeros((2699, C), dtype=np.float32)
        )[dev_idx].astype(np.float64)
        S_bidir_2699 -= S_bidir_2699.mean(axis=1, keepdims=True)

    with np.load(os.path.join(res_dir, "stage_h1_frontier_8b_9b_probs.npz"), allow_pickle=False) as h1:
        S_8b9b_2699 = (
            0.5 * h1["S_within_all_qwen3_8b"][dev_idx].astype(np.float64)
            + 0.5 * h1["S_within_all_gemma2_9b"][dev_idx].astype(np.float64)
        )
        S_8b9b_2699 -= S_8b9b_2699.mean(axis=1, keepdims=True)

    ref_rms_2699 = 3.455434
    raw_streams_dict = {
        "cpu_struct_char": oof_cpu_struct,
        "cpu_poisson64": S_pois_2699,
        "qwen4b_base_255k": oof_qwen4b_base,
        "qwen4b_rslora": S_rslora_2699,
        "vfree_attn_unary": S_vfree_2699,
        "compact_bidir_readers": S_bidir_2699,
        "xperp_7obs": oof_xperp,
        "frontier_8b_9b": S_8b9b_2699,
    }

    # Measure RMS strictly on `dev119_idx` (zero `te20` touch & `S_vfree_2699` 100% populated!)
    stream_scales = np.ones(len(OBSERVER_FAMILY_NAMES), dtype=np.float64)
    norm_streams: List[np.ndarray] = []
    for idx_m, nm in enumerate(OBSERVER_FAMILY_NAMES):
        Sm = raw_streams_dict[nm]
        Sm_dev = Sm[dev119_idx]
        nz_rows = np.any(np.abs(Sm_dev) > 1e-8, axis=1)
        rms_m = float(np.sqrt(np.maximum(np.mean(Sm_dev[nz_rows] ** 2), 1e-8))) if np.any(nz_rows) else 1.0
        sc_m = ref_rms_2699 / rms_m
        stream_scales[idx_m] = sc_m
        norm_streams.append(Sm * sc_m)

    lw = np.log(np.maximum(wlens_2699, 5.0)) - 4.65
    Bw_2699 = np.column_stack([np.ones(N_all, dtype=np.float64), lw, lw * lw])
    Bw_dev = Bw_2699[dev119_idx]
    Gw_dev = Bw_dev.T @ Bw_dev + np.diag([0.0, 5.0, 10.0])

    M_fam = len(OBSERVER_FAMILY_NAMES)
    g_sh_all = expit((135.0 - wlens_2699) / 22.0)[:, None]
    g_lg_all = 1.0 - g_sh_all
    g_sh_dev = g_sh_all[dev119_idx]
    g_lg_dev = g_lg_all[dev119_idx]
    S_stack_all = np.stack(norm_streams, axis=0)          # (8, 2699, 18)
    S_stack_dev = S_stack_all[:, dev119_idx, :]           # (8, 2141, 18)
    y_dev = y_2699[dev119_idx]

    by_p_2699: Dict[str, Dict[int, int]] = defaultdict(dict)
    for i, p in enumerate(p_2699):
        by_p_2699[str(p)][int(y_2699[i])] = i

    by_p_dev: Dict[str, Dict[int, int]] = defaultdict(dict)
    for loc_i, glob_i in enumerate(dev119_idx):
        by_p_dev[str(p_2699[glob_i])][int(y_2699[glob_i])] = loc_i

    intra_set = set(INTRA_28_PAIRS)
    pa_list, pb_list, ca_list, cb_list, pw_list = [], [], [], [], []
    for cm in by_p_dev.values():
        present = sorted(cm.keys())
        for u in range(len(present)):
            for v in range(u + 1, len(present)):
                ca, cb = present[u], present[v]
                pa_list.append(cm[ca])
                pb_list.append(cm[cb])
                ca_list.append(ca)
                cb_list.append(cb)
                pw_list.append(2.5 if (ca, cb) in intra_set else 0.6)

    pa_idx = np.asarray(pa_list, dtype=np.int64)
    pb_idx = np.asarray(pb_list, dtype=np.int64)
    ca_idx = np.asarray(ca_list, dtype=np.int64)
    cb_idx = np.asarray(cb_list, dtype=np.int64)
    pw_vec = np.asarray(pw_list, dtype=np.float64)
    pw_vec /= np.sum(pw_vec)

    def _blend_with_row_active_renorm(w_s_full: np.ndarray, w_l_full: np.ndarray, active_mask_nm: np.ndarray) -> np.ndarray:
        """Blends `S_stack_all` while renormalizing simplex weights per row over active non-zero streams!"""
        W_raw = (g_sh_all * w_s_full[None, :] + g_lg_all * w_l_full[None, :]) * active_mask_nm
        W_den = np.maximum(np.sum(W_raw, axis=1, keepdims=True), 1e-8)
        W_ren = W_raw / W_den
        return np.einsum("nm,mnc->nc", W_ren, S_stack_all)

    # Disable unavailable legacy streams without accessing any holdout rows.
    row_active_mask = np.column_stack([
        np.any(np.abs(stream) > 1e-8, axis=1) for stream in norm_streams
    ]).astype(np.float64)

    def _fit_two_regime_subset(active_idx: Sequence[int], w0_s_sub: np.ndarray, w0_l_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = np.asarray(active_idx, dtype=np.int64)
        M_sub = len(act)
        S_sub_dev = S_stack_dev[act]
        th_init = np.concatenate([np.log(w0_s_sub), np.log(w0_l_sub)])

        def _loss_sub(th: np.ndarray) -> float:
            ws = softmax(th[:M_sub])
            wl = softmax(th[M_sub:])
            Wr = g_sh_dev * ws[None, :] + g_lg_dev * wl[None, :]
            Sb = np.einsum("nm,mnc->nc", Wr, S_sub_dev)
            lp = log_softmax(Sb / 0.55, axis=1)
            l_nll = -float(np.mean(lp[np.arange(len(y_dev)), y_dev]))
            mrg = ((Sb[pa_idx, ca_idx] + Sb[pb_idx, cb_idx]) - (Sb[pa_idx, cb_idx] + Sb[pb_idx, ca_idx])) / 0.55
            l_sw = float(np.sum(pw_vec * np.logaddexp(0.0, -mrg)))
            tsc = (th[:M_sub] - np.mean(th[:M_sub])) - (np.log(w0_s_sub) - np.mean(np.log(w0_s_sub)))
            tlc = (th[M_sub:] - np.mean(th[M_sub:])) - (np.log(w0_l_sub) - np.mean(np.log(w0_l_sub)))
            return 0.30 * l_nll + 0.70 * l_sw + 0.06 * float(np.sum(tsc ** 2) + np.sum(tlc ** 2))

        opt_r = minimize(_loss_sub, th_init, method="L-BFGS-B", options={"maxiter": 120})
        ws_opt = softmax(opt_r.x[:M_sub])
        wl_opt = softmax(opt_r.x[M_sub:])
        w_s_full = np.zeros(M_fam, dtype=np.float32)
        w_l_full = np.zeros(M_fam, dtype=np.float32)
        w_s_full[act] = ws_opt.astype(np.float32)
        w_l_full[act] = wl_opt.astype(np.float32)

        sub_mask = np.zeros((1, M_fam), dtype=np.float64)
        sub_mask[0, act] = 1.0
        S_raw_all = _blend_with_row_active_renorm(w_s_full, w_l_full, row_active_mask * sub_mask)
        Wb_lt = solve(Gw_dev, Bw_dev.T @ S_raw_all[dev119_idx], assume_a="pos").astype(np.float32)
        S_det_all = S_raw_all - Bw_2699 @ Wb_lt
        S_det_all -= S_det_all.mean(axis=1, keepdims=True)
        return w_s_full, w_l_full, Wb_lt, S_det_all

    # 1) `< 12 GB`, `< 45 min` (`~22 min`) Single-T4 Lean-Triad Default Coupler (5 live-computed streams 0,1,2,3,5 ONLY!)
    w_short_lean_triad, w_long_lean_triad, Wb_length_trend_lean_2699, S_lean_2699 = _fit_two_regime_subset(
        LEAN_TRIAD_INDICES,
        np.array([0.09, 0.05, 0.33, 0.26, 0.27], dtype=np.float64),
        np.array([0.07, 0.06, 0.36, 0.26, 0.25], dtype=np.float64),
    )

    # 2) Full 8-Stream Council Coupler (when optional `xperp_7obs` or `frontier_8b_9b` are also mounted on 2x T4)
    w_short_simplex, w_long_simplex, Wb_length_trend_2699, S_fused_2699 = _fit_two_regime_subset(
        tuple(range(M_fam)),
        np.array([0.07, 0.04, 0.23, 0.18, 0.04, 0.18, 0.13, 0.13], dtype=np.float64),
        np.array([0.06, 0.05, 0.25, 0.18, 0.04, 0.16, 0.12, 0.14], dtype=np.float64),
    )

    # -------------------------------------------------------------------------
    # E. Calibrate Pairwise Gammas on `dev119_idx` & Export Pure-Numeric Bundle
    # -------------------------------------------------------------------------
    print("[5/5] Calibrating Pairwise & Pass-1 Ambiguity-Gated Twin Gammas & Exporting Pure-Numeric Bundle...", flush=True)
    by_p_dev_glob: Dict[str, Dict[int, int]] = defaultdict(dict)
    for glob_i in dev119_idx:
        by_p_dev_glob[str(p_2699[glob_i])][int(y_2699[glob_i])] = int(glob_i)

    def _calibrate_proj_gammas(P_proj: np.ndarray, pairs_seq: Sequence[Tuple[int, int]], S_ref: np.ndarray) -> np.ndarray:
        gms = np.zeros(len(pairs_seq), dtype=np.float32)
        for k_i, (ca, cb) in enumerate(pairs_seq):
            tb_l, tp_l = [], []
            for cm in by_p_dev_glob.values():
                if ca in cm and cb in cm:
                    ia, ib = cm[ca], cm[cb]
                    tb_l.append(float((S_ref[ia, ca] + S_ref[ib, cb]) - (S_ref[ia, cb] + S_ref[ib, ca])) / 0.55)
                    tp_l.append(float(P_proj[ia, k_i] - P_proj[ib, k_i]))
            if len(tp_l) < 10:
                continue
            tb_a = np.asarray(tb_l, dtype=np.float64)
            tp_a = np.asarray(tp_l, dtype=np.float64)
            sd_tp = max(float(np.std(tp_a)), 1e-6)
            tp_n = tp_a / sd_tp
            if float(np.mean(tp_n > 0.0)) < 0.55:
                continue
            l0 = float(np.mean(np.logaddexp(0.0, -tb_a)))
            opt = minimize_scalar(
                lambda g: float(np.mean(np.logaddexp(0.0, -(tb_a + g * tp_n)))) + 0.04 * (g * g),
                bounds=(0.0, 1.8),
                method="bounded",
            )
            if (l0 - float(opt.fun)) >= 0.0015:
                gms[k_i] = float(opt.x / sd_tp)
        return gms

    gamma_pairs_25600d = _calibrate_proj_gammas(Z29_2699, pairs_25k_list, S_lean_2699)
    del Z29_2699

    S_cpu_raw = 0.72 * norm_streams[0] + 0.28 * norm_streams[1]
    Wb_cpu_lt = solve(Gw_dev, Bw_dev.T @ S_cpu_raw[dev119_idx], assume_a="pos")
    S_cpu_ref = S_cpu_raw - Bw_2699 @ Wb_cpu_lt
    gamma_struct_pairs_28 = _calibrate_proj_gammas(P_struct_28_full, INTRA_28_PAIRS, S_cpu_ref)
    del P_struct_28_full

    def _calibrate_edge_pack_gammas(npz_edge_path: str, S_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gms = np.zeros(len(INTRA_28_PAIRS), dtype=np.float32)
        rms_cal = np.ones(len(INTRA_28_PAIRS), dtype=np.float32)
        if not os.path.exists(npz_edge_path):
            return gms, rms_cal
        keys_l, sc_l = [], []
        with np.load(npz_edge_path, allow_pickle=False) as ed:
            assert not any(k.startswith("te_") for k in ed.files)
            if "pool_calib_rms_28" in ed.files:
                rms_cal = ed["pool_calib_rms_28"].astype(np.float32)
            for sp in ("tr", "va"):
                source_idx = ed[f"{sp}_idx"].astype(np.int64)
                expected_idx = tr_idx if sp == "tr" else va_idx
                if not np.array_equal(source_idx, expected_idx):
                    raise ValueError(f"Edge split alignment mismatch for {sp}")
                g_idx = global_to_dev[source_idx]
                ug = g_idx[ed[f"{sp}_edge_u"].astype(np.int64)]
                vg = g_idx[ed[f"{sp}_edge_v"].astype(np.int64)]
                sc = ed[f"{sp}_edge_scores_28"].astype(np.float32).copy()
                flip = ug > vg
                if np.any(flip):
                    sc[flip] = -sc[flip]
                    u_min = np.minimum(ug, vg)
                    v_max = np.maximum(ug, vg)
                else:
                    u_min, v_max = ug, vg
                keys_l.append((u_min << 16) | v_max)
                sc_l.append(sc)
        keys_all = np.concatenate(keys_l)
        sc_all = np.vstack(sc_l)
        ord_k = np.argsort(keys_all)
        keys_sorted = keys_all[ord_k]
        sc_sorted = sc_all[ord_k]
        del keys_l, sc_l, keys_all, sc_all

        for k28, (ca, cb) in enumerate(INTRA_28_PAIRS):
            tb_l, te_l = [], []
            for cm in by_p_dev_glob.values():
                if ca in cm and cb in cm:
                    ia, ib = cm[ca], cm[cb]
                    u_g, v_g = (ia, ib) if ia < ib else (ib, ia)
                    sgn = 1.0 if ia < ib else -1.0
                    qk = (int(u_g) << 16) | int(v_g)
                    pos = int(np.searchsorted(keys_sorted, qk))
                    if pos >= len(keys_sorted) or int(keys_sorted[pos]) != qk:
                        continue
                    tb_l.append(float((S_ref[ia, ca] + S_ref[ib, cb]) - (S_ref[ia, cb] + S_ref[ib, ca])) / 0.55)
                    te_l.append(sgn * float(sc_sorted[pos, k28]))
            if len(te_l) < 8:
                continue
            tb_a = np.asarray(tb_l, dtype=np.float64)
            te_a = np.asarray(te_l, dtype=np.float64)
            sd_e = max(float(np.std(te_a)), 1e-6)
            te_n = te_a / sd_e
            if float(np.mean(te_n > 0.0)) < 0.54:
                continue
            l0 = float(np.mean(np.logaddexp(0.0, -tb_a)))
            opt = minimize_scalar(
                lambda g: float(np.mean(np.logaddexp(0.0, -(tb_a + g * te_n)))) + 0.05 * (g * g),
                bounds=(0.0, 1.5),
                method="bounded",
            )
            if (l0 - float(opt.fun)) >= 0.0010:
                gms[k28] = float(opt.x / sd_e)
        return gms, rms_cal

    gamma_ce_twins_28, pool_calib_rms_ce_28 = _calibrate_edge_pack_gammas(
        os.path.join(res_dir, "stage_j_cross_encoder_twins_edges.npz"), S_lean_2699
    )
    vfree_edge_path = os.path.join(res_dir, "stage_j_multilayer_attention_topology_edges.npz")
    gamma_vfree_attn_28, pool_calib_rms_vfree_28 = _calibrate_edge_pack_gammas(vfree_edge_path, S_lean_2699)
    blend_weight_vfree_cross_28 = np.full(len(INTRA_28_PAIRS), 0.5, dtype=np.float32)
    if os.path.exists(vfree_edge_path):
        with np.load(vfree_edge_path, allow_pickle=False) as vfe:
            if "blend_weight_cross_28" in vfe.files:
                blend_weight_vfree_cross_28 = vfe["blend_weight_cross_28"].astype(np.float32)

    # Subset-permanent log-marginal + Hungarian grouped Macro Balanced Accuracy (`#137 3(b)(iii)` & `#149`)!
    n_masks = 1 << C
    pop_c = np.zeros(n_masks, dtype=np.int8)
    for bit_i in range(C):
        st_b = 1 << bit_i
        pop_c[st_b : 2 * st_b] = pop_c[:st_b] + 1
    masks_by_k = [np.where(pop_c == k)[0].astype(np.int32) for k in range(C + 1)]
    pos_of = np.empty(n_masks, dtype=np.int32)
    for k in range(C + 1):
        pos_of[masks_by_k[k]] = np.arange(len(masks_by_k[k]), dtype=np.int32)
    src_t: List[List[np.ndarray]] = []
    dst_t: List[List[np.ndarray]] = []
    for k in range(C):
        mk_k = masks_by_k[k]
        sk_l, dk_l = [], []
        for c_i in range(C):
            b_m = 1 << c_i
            si_k = np.where((mk_k & b_m) == 0)[0].astype(np.int32)
            sk_l.append(si_k)
            dk_l.append(pos_of[mk_k[si_k] | b_m])
        src_t.append(sk_l)
        dst_t.append(dk_l)
    del pop_c, pos_of

    def _subset_perm_group_f32(L_g: np.ndarray) -> np.ndarray:
        m_g = L_g.shape[0]
        L_sh = L_g - np.max(L_g, axis=1, keepdims=True)
        # `#BH-3.4`: clip_lo = -28.0 prevents float32 underflow (`exp(-28)^2 > 0`) + softmax fallback if degenerate
        W_g = np.exp(np.clip(L_sh, -28.0, 0.0)).astype(np.float32)
        fwd: List[Any] = [None] * (m_g + 1)
        fwd[0] = np.ones(1, dtype=np.float32)
        for r_i in range(m_g):
            nxt = np.zeros(len(masks_by_k[r_i + 1]), dtype=np.float32)
            fr, wr, sk, dk = fwd[r_i], W_g[r_i], src_t[r_i], dst_t[r_i]
            for c_i in range(C):
                nxt[dk[c_i]] += wr[c_i] * fr[sk[c_i]]
            mx = float(np.max(nxt))
            if mx > 1e-30:
                nxt /= np.float32(mx)
            fwd[r_i + 1] = nxt
        P_o = np.zeros((m_g, C), dtype=np.float64)
        bwd = np.ones(len(masks_by_k[m_g]), dtype=np.float32)
        for r_i in range(m_g - 1, -1, -1):
            bp = np.zeros(len(masks_by_k[r_i]), dtype=np.float32)
            fr, wr, sk, dk = fwd[r_i], W_g[r_i], src_t[r_i], dst_t[r_i]
            for c_i in range(C):
                bs = bwd[dk[c_i]]
                P_o[r_i, c_i] = float(wr[c_i]) * float(np.dot(fr[sk[c_i]], bs))
                bp[sk[c_i]] += wr[c_i] * bs
            rs = float(np.sum(P_o[r_i]))
            if rs > 1e-300 and np.all(np.isfinite(P_o[r_i])):
                P_o[r_i] /= rs
            else:
                P_o[r_i] = softmax(L_sh[r_i])
            mxb = float(np.max(bp))
            if mxb > 1e-30:
                bp /= np.float32(mxb)
            bwd = bp
        return P_o

    def _eval_split_logodds(S_mat: np.ndarray, idx_sub: np.ndarray) -> Tuple[float, float]:
        sub_set = set(int(i) for i in idx_sub)
        pred_ind = np.argmax(S_mat[idx_sub], axis=1)
        ind_bacc = macro_balanced_accuracy_np(y_2699[idx_sub], pred_ind, C) * 100.0
        pred_all = np.argmax(S_mat, axis=1)
        for cm in by_p_2699.values():
            rows_g = np.array([r for r in cm.values() if int(r) in sub_set], dtype=np.int64)
            if 2 <= len(rows_g) <= C:
                M_g = _subset_perm_group_f32(S_mat[rows_g] / 0.55)
                rr, cc = linear_sum_assignment(-np.log(np.clip(M_g, 1e-12, 1.0)))
                pred_all[rows_g[rr]] = cc
        grp_bacc = macro_balanced_accuracy_np(y_2699[idx_sub], pred_all[idx_sub], C) * 100.0
        return ind_bacc, grp_bacc

    cpu_dev_ind, cpu_dev_grp = _eval_split_logodds(S_cpu_ref, dev119_idx)
    lean_dev_ind, lean_dev_grp = _eval_split_logodds(S_lean_2699, dev119_idx)
    full_dev_ind, full_dev_grp = _eval_split_logodds(S_fused_2699, dev119_idx)
    del src_t, dst_t, masks_by_k
    gc.collect()

    bundle_npz_path = os.path.join(out_dir, "vox_v3_offline_weights_bundle.npz")
    payload: Dict[str, np.ndarray] = {
        "model_names_u32": np.array(SORTED_18_MODELS, dtype="<U32"),
        "streams_25600d_u32": np.array(STREAMS_25600D, dtype="<U32"),
        "observer_family_names_u32": np.array(OBSERVER_FAMILY_NAMES, dtype="<U32"),
        "lean_triad_indices": np.asarray(LEAN_TRIAD_INDICES, dtype=np.int64),
        "pairs_28": np.asarray(INTRA_28_PAIRS, dtype=np.int64),
        "ref_rms_2699": np.array([ref_rms_2699], dtype=np.float32),
        "stream_rms_scales": stream_scales.astype(np.float32),
        "w_short_lean_triad": w_short_lean_triad,
        "w_long_lean_triad": w_long_lean_triad,
        "Wb_length_trend_lean_2699": Wb_length_trend_lean_2699,
        "w_short_simplex": w_short_simplex,
        "w_long_simplex": w_long_simplex,
        "Wb_length_trend_2699": Wb_length_trend_2699,
        "ce_ambiguity_gate_min": np.array([0.12], dtype=np.float32),
        # Stream 0 & 1: Always-available Raw-Text CPU Structural + Poisson-64 + Char-8192
        "beta_poisson": beta_poisson,
        "w_overdisp": w_overdisp,
        "base_rate_64": base_rate_64,
        "struct_mu": struct_mu,
        "struct_sd": struct_sd,
        "W_struct_unary": W_struct_unary,
        "b_struct_unary": b_struct_unary,
        "W_struct_within": W_struct_within,
        "W_char8k_unary_f16": W_char8k_unary_f16,
        "b_char8k_unary": b_char8k_unary,
        "W_struct_pairs_28": W_struct_pairs_28,
        "gamma_struct_pairs_28": gamma_struct_pairs_28,
        # Stream 2, 3, 4: Complete Live `25,600-D -> 29-D` Open-Pool Fisher Basis & 29-D Subspace Suite (`0` Orphan Weights!)
        "pairs_25600d": pairs_25600d_arr,
        "W_pairs_25600d_f16": W_pairs_25600d_f16,
        "gamma_pairs_25600d": gamma_pairs_25600d,
        "z29_mu": z29_mu,
        "z29_sd": z29_sd,
        "W_z29_unary": W_z29_unary,
        "b_z29_unary": b_z29_unary,
        "W_z29_within": W_z29_within,
        "W_cg_29": W_cg_29,
        "Lv_cg_29": Lv_cg_29,
        "Rv_cg_29": Rv_cg_29,
        "ma_cg_29": ma_cg_29,
        "W_odd87": W_odd87,
        # Pass-1 Ambiguity-Gated Cross-Encoder Twins & Multi-Layer V-Free Cross-Alignment Edge Calibration
        "gamma_ce_twins_28": gamma_ce_twins_28,
        "pool_calib_rms_ce_28": pool_calib_rms_ce_28,
        "gamma_vfree_attn_28": gamma_vfree_attn_28,
        "pool_calib_rms_vfree_28": pool_calib_rms_vfree_28,
        "blend_weight_vfree_cross_28": blend_weight_vfree_cross_28,
        # Stream 6: Optional 7-Observer Multi-Lineage Cross-Perplexity (196-D, Joint 7,786-Row Fit)
        "mu_xp": mu_xp,
        "sd_xp": sd_xp,
        "W_xp_lin": W_xp_lin.astype(np.float32),
        "b_xp_lin": b_xp_lin.astype(np.float32),
        "W_xp_within": W_xp_within.astype(np.float32),
        "W_xp_can": W_xp_can.astype(np.float32),
        "c_mu_xp": c_mu_xp.astype(np.float32),
        "prec_xp": prec_xp.astype(np.float32),
        "logdet_xp": logdet_xp.astype(np.float32),
        "W_xp_cg": W_xp_cg,
        "Lv_xp_cg": Lv_xp_cg,
        "Rv_xp_cg": Rv_xp_cg,
        "ma_xp_cg": ma_xp_cg,
        **hm29_payload,
    }
    stage_m_payload, stage_m_meta = _stage_m_bundle(
        res_dir, dev_idx, tr55_idx, va25_idx, y_2699, p_2699, stage_m_structural,
    )
    if payload.keys() & stage_m_payload.keys():
        raise RuntimeError("Stage-M payload key collision")
    payload.update(stage_m_payload)
    for key, value in payload.items():
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            raise TypeError(f"Object dtype forbidden in bundle: {key}")
        if arr.dtype.kind in "fc" and not np.isfinite(arr).all():
            raise ValueError(f"Non-finite bundle parameter: {key}")
    np.savez_compressed(bundle_npz_path, **payload)

    with np.load(bundle_npz_path, allow_pickle=False) as chk:
        for k_chk in chk.files:
            arr_chk = chk[k_chk]
            if np.issubdtype(arr_chk.dtype, np.number):
                assert np.all(np.isfinite(arr_chk)), f"Non-finite values in bundled `{k_chk}`!"

    with open(bundle_npz_path, "rb") as fb:
        sha256_hex = hashlib.sha256(fb.read()).hexdigest()

    cur_mb, peak_mb = get_process_working_set_mb()
    bundle_bytes = os.path.getsize(bundle_npz_path)
    if not stage_m_meta["enabled"]:
        assert peak_mb == 0.0 or peak_mb < 165.0, f"Peak WorkingSet {peak_mb:.2f} MB exceeded 165.0 MB cap!"

    manifest: Dict[str, Any] = {
        "bundle_file": "vox_v3_offline_weights_bundle.npz",
        "bundle_size_kb": round(os.path.getsize(bundle_npz_path) / 1024.0, 2),
        "sha256": sha256_hex,
        "allow_pickle": False,
        "deployment_only": True,
        "zero_orphan_projection_contract": "Every bundled subspace weight has its live raw-feature projection basis included inside vox_v3_offline_weights_bundle.npz (W_pairs_25600d_f16: 25,600-D -> 29-D -> W_z29_*, W_cg_29, W_odd87, hm29_*; 152-D/8,192-D CPU raw text -> W_struct_*, W_char8k_*; 196-D Cross-Perp -> W_xp_*).",
        "n_train_csv_passages": 2699,
        "n_train_csv_prompts": 150,
        "n_fit_passages": N_all,
        "n_fit_prompts": n_unique_prompts,
        "n_coupler_fit_prompts_zero_te20_touch": n_unique_prompts,
        "n_holdout_diagnostic_prompts_te20": 0,
        "holdout_labels_accessed": False,
        "n_open_pool_poisson_passages": 270528,
        "n_open_pool_setvoice_passages": 255025,
        "n_joint_cross_perplexity_passages": int(len(yp_pool) + N_all),
        "bundle_size_bytes": bundle_bytes,
        "stage_m": stage_m_meta,
        "deployment_architecture": "Lean Triad (<12 GB total weights, 22.0 min < 45 min Single-T4 for N=4,000 test rows)",
        "observer_families": list(OBSERVER_FAMILY_NAMES),
        "w_short_lean_triad": {nm: round(float(v), 4) for nm, v in zip(OBSERVER_FAMILY_NAMES, w_short_lean_triad)},
        "w_long_lean_triad": {nm: round(float(v), 4) for nm, v in zip(OBSERVER_FAMILY_NAMES, w_long_lean_triad)},
        "w_short_simplex": {nm: round(float(v), 4) for nm, v in zip(OBSERVER_FAMILY_NAMES, w_short_simplex)},
        "w_long_simplex": {nm: round(float(v), 4) for nm, v in zip(OBSERVER_FAMILY_NAMES, w_long_simplex)},
        "macro_bal_acc_diagnostics_pct": {
            "cpu_only_dev119p_ind": round(cpu_dev_ind, 2),
            "cpu_only_dev119p_grouped": round(cpu_dev_grp, 2),
            "lean_triad_1xt4_dev119p_ind": round(lean_dev_ind, 2),
            "lean_triad_1xt4_dev119p_grouped": round(lean_dev_grp, 2),
            "full_council_2xt4_dev119p_ind": round(full_dev_ind, 2),
            "full_council_2xt4_dev119p_grouped": round(full_dev_grp, 2),
        },
        "kaggle_4000_row_single_t4_lean_triad_budget_min": {
            "cpu_structural_poisson_char": 0.1,
            "qwen3_4b_single_load_pass1_base_plus_vfree_qkt_1xt4": 9.5,
            "qwen3_4b_inplace_18mb_rslora_toggle_pass2_1xt4": 7.0,
            "compact_bidir_readers_modernbert_roberta_large_1xt4": 2.4,
            "pass1_ambiguity_gated_cross_encoder_twins_1xt4": 2.8,
            "fixed_sparse_prompt_clustering_partial_clade_hodge_dp": 0.2,
            "total_lean_triad_1xt4_min": 22.0,
            "total_lean_triad_2xt4_min": 12.5,
            "target_single_t4_budget_min": 45.0,
            "kaggle_hard_limit_min": 540.0,
        },
        "total_lean_triad_weights_gb": {
            "qwen3_4b_base_fp16_loaded_once": 8.05,
            "qwen3_4b_rslora_dual_band_adapter": 0.018,
            "modernbert_large_plus_roberta_large_readers_fp16": 1.52,
            "cross_encoder_twins_fp16_or_deberta_fp32": 1.85,
            "vox_v3_offline_weights_bundle_npz": 0.004,
            "total_mounted_dataset_gb": 11.44,
            "max_budget_gb": 12.0,
        },
        "working_set_ram_mb": {"current": round(cur_mb, 2), "peak": round(peak_mb, 2)},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if stage_m_meta["enabled"]:
        manifest.update({
            "schema_version": "stage_m_v1",
            "manifest_revision": 2,
            "deployment_architecture": "Stage M Exact B3 with degree-binned EB and legacy fallback",
            "mounted_bytes": {
                "bundle_npz": bundle_bytes,
                "stage_m_components": stage_m_meta["mounted_component_bytes"],
                "total_known_bytes": bundle_bytes + stage_m_meta["mounted_component_bytes"],
                "external_base_model_included": False,
                "legacy_optional_backbones_included": False,
                "manifest_included": False,
            },
        })
        manifest["legacy_lean_triad_weights_gb"] = manifest.pop("total_lean_triad_weights_gb")
    manifest_path = os.path.join(out_dir, "vox_v3_offline_bundle_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fm:
        json.dump(manifest, fm, indent=2)

    print(
        f"[Bundle Exported] {bundle_npz_path} ({manifest['bundle_size_kb']:.1f} KB, allow_pickle=False) | "
        f"Development grouped BalAcc: CPU={cpu_dev_grp:.2f}%, "
        f"LeanTriad={lean_dev_grp:.2f}%, Full={full_dev_grp:.2f}% | "
        f"Stage-M={stage_m_meta['enabled']} | "
        f"Peak RAM={peak_mb:.1f} MB ({manifest['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    export_offline_bundle()
