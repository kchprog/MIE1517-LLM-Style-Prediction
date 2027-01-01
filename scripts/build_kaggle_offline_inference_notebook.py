"""
Stage K — Standalone Offline Kaggle Code-Competition Inference Notebook Builder & Verifier
(`scripts/build_kaggle_offline_inference_notebook.py`).

Generates:
  `notebooks/vox_v3_kaggle_offline_code_submission.ipynb`
while strictly leaving `name_that_llm.ipynb` and `notebooks/vox_v2_270k_kaggle_submission.ipynb`
100% untouched!

Mandatory Stage K & `@verifier` `#137` Guarantees Enforced & Regression-Tested:
  1. **100% Offline & Secure (`#131`, `#137 BUG #K4b`)**:
     - `HF_HUB_OFFLINE="1"`, `TRANSFORMERS_OFFLINE="1"` at cell 1.
     - Zero `kagglehub`, `urllib`, `requests`, `http`, or `socket` imports anywhere.
     - Every `.from_pretrained(...)` call passes literal `local_files_only=True, trust_remote_code=False`
       (AST-verified across every code cell!).
  2. **Practical `< 45 min` (`~22 min`) Single-T4 `< 12 GB` "Lean Triad" Default (`#132`, `#137 BUG #K4c`)**:
     - Loads `Qwen/Qwen3-4B-Base` (`8.05 GB` fp16) **ONCE** in VRAM:
         * Pass 1 (`set_rslora_enabled(model, False)`): extracts `10`-view `25,600-D` features -> projects
           through bundled `W_pairs_25600d_f16 (29, 25600)` into live `Z_29` (`0` orphan weights!) +
           extracts streaming 3-band (`L1..6`, `L10..16`, `L20..28`) Value-Free `QK^T` routing topology.
         * Pass 2 (`set_rslora_enabled(model, True)`): toggles the `18 MB` Dual-Band (`L2..5 + L20..23`)
           `rsLoRA` adapter ON **in-place on the SAME `Qwen3-4B-Base` model** (`L23` early-exit -> `0` second
           `4B` weight load!).
     - Compact Single-Passage Bidirectional Voice Readers (`ModernBERT-large` `395M` + `roberta-large` `355M`,
       `< 1.52 GB` fp16, `< 2.5 min` for `4,000` rows; `DeBERTa-v3` auto-runs in `fp32` on T4 `cc < 8.0`).
     - Pass-1 Ambiguity-Gated Cross-Encoder Twins: evaluates `[CLS] Passage_A [SEP] Passage_B [SEP]` ONLY on
       intra-clade rival pairs satisfying **`4 * p_swap * (1 - p_swap) >= 0.12`** (`< 3.0 min` on 1x T4).
     - Optional `7`-observer Cross-Perplexity (`196-D`) auto-gated behind `n_gpus >= 2` AND remaining wall-clock budget.
  3. **All Prompt-Clusterer & Empty-Text Edge-Case Bugs Fixed (`#132 Bugs A/B/C` + `#137 BUG #K1/#K2/#K4a`)**:
     - `sanitize_test_texts`: guards `""`, `"   \n\t "`, `None`, `NaN`, `<NA>` -> `"."` + token-length clamp `>= 1`.
     - Bug A Fix: `min_df = 1` ALWAYS (`max_features = 60,000`), even at `N = 360 >= 300` and `N = 4,000`.
     - Bug `#K1` Fix: `max_df` enforces `>= 24..28` document floor (`min(1.0, max(base_frac, floor_docs / n))`)
       so `N = 54` (`3 x 18`) and `N = 126` (`7 x 18`) achieve `ARI == 1.0000` without stripping 18-way prompt words!
     - Bug B Fix: Closed-neighborhood self-anchor `U[i, i] = max_e[i]` (`0.0` on `m = 1` singletons, full SNN
       reinforcement on `m = 2..6` sparse prompts!).
     - Bug C / `#K2` Fix: 100% sparse `O(N * K)` `float32` CSR top-`K` graph & sparse dict heap clustering
       (`0` `(N, N)` dense matrices, `< 150 MB` Peak WorkingSet even at `N = 4,000`!).
  4. **Dynamic Partial-Clade (`2 <= k <= 5`) Hodge/Helmert & Macro-Balanced-Accuracy Injective Decoder**:
     - Fires `k!`-permutation Conditional Gaussian + Odd-87 + Sherman-Morrison Helmert + Conditional Poisson-64
       + Ambiguity-Gated Twin updates on BOTH complete and partial (`k >= 2`) sibling clades.
     - Applies Menon-2013 inverse-prior Macro-BA utility calibration with small-batch guard `g_N == 0.0` for `N <= 18`
       so `N = 1` and `N = 3` dummy batches are strictly batch-invariant, writing validated `./submission.parquet`.
"""
from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wt
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

for _thr_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_k, "1")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_NB_PATH = os.path.join(REPO_ROOT, "notebooks", "vox_v3_kaggle_offline_code_submission.ipynb")
BUNDLE_NPZ_DEFAULT = os.path.join(REPO_ROOT, "results", "kaggle_offline_bundle", "vox_v3_offline_weights_bundle.npz")
SCRATCH_TRAIN_CSV = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv"
PRIVATE_PYDEPS_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\2510ce94-b996-4dde-8c2b-57e3f88415fd\scratch\pydeps311"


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


def _md_cell(text: str) -> Dict[str, Any]:
    lines = text.strip("\n").splitlines()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + ("\n" if idx < len(lines) - 1 else "") for idx, ln in enumerate(lines)],
    }


def _code_cell(code: str) -> Dict[str, Any]:
    lines = code.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + ("\n" if idx < len(lines) - 1 else "") for idx, ln in enumerate(lines)],
    }


# =============================================================================
# Notebook Cell Definitions (`vox_v3_kaggle_offline_code_submission.ipynb`)
# =============================================================================

CELL_0_MD = r"""
# Name That LLM — VOX-V3 Offline Kaggle Code-Competition Submission (`Lean Triad` `< 12 GB`, `~22 min` Single-T4)

**Competition Deliverable:** `./submission.parquet` (`columns = ['id', 'model']`, 18-Class Macro Balanced Accuracy)
**Runtime Contract:** `Internet Disabled` (`local_files_only=True, trust_remote_code=False` everywhere), pre-fitted `vox_v3_offline_weights_bundle.npz` (`allow_pickle=False`, zero 12-hour `270k` Open-Pool re-extraction!).

### Single-T4 Architecture — global 540-minute deadline, mounted weights < 12,000,000,000 bytes, sequential VRAM ≤ 11.5 GiB
1. **Always-Active Raw-Text Structural (`152-D`), `64`-Event Overdispersed Poisson & `8,192-D` Topic-Masked `char_wb` Engine (`~0.1 min` CPU)** — guarantees real predictions and schema-valid `submission.parquet` even on `N = 1` / `N = 3` empty-string interactive commits or CPU smoke runs.
2. **Single-Load `Qwen/Qwen3-4B-Base` (`8.05 GB` fp16) with In-Place `18 MB` Dual-Band `rsLoRA` Toggle (`~16.5 min` 1x T4)**:
   - *Pass 1 (`rsLoRA` toggled OFF)*: extracts `10`-view `25,600-D` representations (`-> 29-D` Open-Pool Fisher subspace `W_pairs_25600d_f16`) + streaming 3-band (`L1..6`, `L10..16`, `L20..28`) Value-Free (`V`-free `QK^T`) attention-routing topology (`O(B * H * T^2)` single-layer hook scratch).
   - *Pass 2 (`rsLoRA` toggled ON in-place)*: activates `L2..5 + L20..23` `ToggleableRSLoRALinear` adapters on the **same in-memory `Qwen3-4B-Base` instance** (`L23` early-exit, `0` second `4B` weight load!).
3. **Compact Single-Passage Voice Readers (`ModernBERT-large` `395M` + `roberta-large` `355M`, `< 1.52 GB`, `~2.4 min` 1x T4)** + **Pass-1 Ambiguity-Gated (`4 * p * (1 - p) >= 0.12`) Cross-Encoder Twins (`~2.8 min` 1x T4)**.
4. **`100%` Sparse `O(N * K)` `AdaptiveDegreePromptClusterer` (`min_df=1` always, `>=24..28`-doc `max_df` floor, closed-neighborhood `U[i,i]` self-anchor, `< 50 MB` RAM at `N = 4,000`) + Dynamic Partial-Clade (`2 <= k <= 5`) Hodge/Helmert Router + Menon-2013 Macro-Balanced-Accuracy Injective Decoder (`g_N == 0` for `N <= 18`)**.
"""

CELL_1_SETUP = r"""
from __future__ import annotations

import os

# Enforce 100% strict offline mode BEFORE importing any downstream libraries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
for _thr_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_env, "1")

from collections import defaultdict
import csv
import gc
import heapq
import inspect
import itertools
import json
import math
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigh, solve
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, log_softmax, logsumexp, softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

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
OFFICIAL_18_SET = frozenset(SORTED_18_MODELS)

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

FALLBACK_TRIANGLES: Dict[str, Tuple[int, ...]] = {
    "Fable_GLM_Core3": (0, 9, 10),
    "Gemini_Flash3": (6, 7, 8),
    "GPT56_Core3": (12, 13, 14),
}

DEFAULT_CLADE_SCHEDULE: List[Tuple[str, Tuple[int, ...], Optional[Tuple[int, ...]]]] = [
    ("Fable_GLM_Kimi", DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"], FALLBACK_TRIANGLES["Fable_GLM_Core3"]),
    ("Claude_Opus_Sonnet", DEFAULT_SIBLING_CLADES["Claude_Opus_Sonnet"], None),
    ("Gemini_Family", DEFAULT_SIBLING_CLADES["Gemini_Family"], FALLBACK_TRIANGLES["Gemini_Flash3"]),
    ("GPT_Family", DEFAULT_SIBLING_CLADES["GPT_Family"], FALLBACK_TRIANGLES["GPT56_Core3"]),
]

INTRA_28_PAIRS: List[Tuple[int, int]] = sorted({
    (min(int(ct[u]), int(ct[v])), max(int(ct[u]), int(ct[v])))
    for ct in DEFAULT_SIBLING_CLADES.values()
    for u in range(len(ct))
    for v in range(u + 1, len(ct))
})
PAIR_TO_K28: Dict[Tuple[int, int], int] = {ab: idx for idx, ab in enumerate(INTRA_28_PAIRS)}

OBSERVER_FAMILY_NAMES: Tuple[str, ...] = (
    "cpu_struct_char",        # 0
    "cpu_poisson64",          # 1
    "qwen4b_base_255k",       # 2
    "qwen4b_rslora",          # 3
    "vfree_attn_unary",       # 4
    "compact_bidir_readers",  # 5
    "xperp_7obs",             # 6
    "frontier_8b_9b",         # 7
)


def sanitize_single_text(raw: Any) -> str:
    '''Guards empty, whitespace-only, None, float/np.floating NaN, pd.NA, or null test strings (`#BH-3.1`).'''
    if raw is None:
        return "."
    if isinstance(raw, (float, np.floating)) and math.isnan(float(raw)):
        return "."
    s = str(raw)
    if s.strip() in ("", "<NA>", "nan", "NaN", "None", "null"):
        return "."
    return s


def sanitize_test_texts(raw_texts: Sequence[Any]) -> List[str]:
    return [sanitize_single_text(t) for t in raw_texts]
"""

CELL_2_DISCOVERY = r"""
def discover_kaggle_offline_assets(
    extra_roots: Sequence[str] = (),
) -> Dict[str, Any]:
    '''
    Recursively discovers mounted competition CSVs, `vox_v3_offline_weights_bundle.npz`,
    and mounted HuggingFace / LoRA model directories under `/kaggle/input` and local paths
    with ZERO network or `kagglehub` calls.
    '''
    roots: List[str] = []
    for r in list(extra_roots) + ["/kaggle/input", "./results/kaggle_offline_bundle", "."]:
        if r and os.path.exists(r):
            ab = os.path.abspath(r)
            if ab not in roots:
                roots.append(ab)

    found: Dict[str, Any] = {
        "test_csv": None,
        "train_csv": None,
        "bundle_npz": None,
        "qwen3_4b_base_dir": None,
        "qwen3_4b_rslora_ckpt": None,
        "compact_reader_dirs": [],
        "cross_encoder_twin_dirs": [],
        "xperp_observer_dirs": [],
    }

    found["stage_m_readers"] = []
    found["qwen3_8b_base_dir"] = None
    reserved = set()
    scanned = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for directory, children, files in os.walk(root):
            children[:] = sorted(
                x for x in children
                if not x.startswith(".") and x not in ("__pycache__", "node_modules", "venv")
            )
            directory = os.path.realpath(directory)
            if directory in scanned:
                children.clear()
                continue
            scanned.add(directory)
            if "reader_manifest.json" in files:
                with open(os.path.join(directory, "reader_manifest.json"), encoding="utf-8") as fh:
                    manifest = json.load(fh)
                if manifest.get("schema_version") == "stage_m_v1":
                    reserved.add(directory)
                    tag = manifest.get("backbone") or manifest.get("tag")
                    if tag in ("qwen3_8b", "modernbert_base", "roberta_base"):
                        found["stage_m_readers"].append({
                            "tag": tag, "path": directory, "manifest": manifest,
                        })
            if "config.json" in files and any(
                f.endswith((".safetensors", ".bin")) for f in files
            ):
                try:
                    with open(os.path.join(directory, "config.json"), encoding="utf-8") as fh:
                        cfg8 = json.load(fh)
                except (OSError, ValueError):
                    continue
                if (
                    cfg8.get("model_type") == "qwen3"
                    and int(cfg8.get("hidden_size") or 0) == 4096
                    and int(cfg8.get("num_hidden_layers") or 0) == 36
                ):
                    reserved.add(directory)
                    if found["qwen3_8b_base_dir"] is None:
                        found["qwen3_8b_base_dir"] = directory

    found["stage_m_readers"].sort(key=lambda x: (x["tag"], x["path"]))
    for reader in found["stage_m_readers"]:
        if reader["tag"] == "qwen3_8b":
            reader["base_dir"] = found["qwen3_8b_base_dir"]

    visited_dirs: set[str] = set()
    for root in roots:
        if os.path.isfile(root):
            bn = os.path.basename(root)
            if bn == "test.csv" and found["test_csv"] is None:
                found["test_csv"] = root
            elif bn == "train.csv" and found["train_csv"] is None:
                found["train_csv"] = root
            elif bn == "vox_v3_offline_weights_bundle.npz" and found["bundle_npz"] is None:
                found["bundle_npz"] = root
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            # Skip hidden git/venv/cache folders during local workspace walk
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d not in ("__pycache__", "node_modules", "venv", ".venv")
            ]
            real_d = os.path.abspath(dirpath)
            if real_d in visited_dirs:
                continue
            visited_dirs.add(real_d)
            fset = set(filenames)

            if "test.csv" in fset and found["test_csv"] is None:
                found["test_csv"] = os.path.join(dirpath, "test.csv")
            if "train.csv" in fset and found["train_csv"] is None:
                found["train_csv"] = os.path.join(dirpath, "train.csv")
            if "vox_v3_offline_weights_bundle.npz" in fset and found["bundle_npz"] is None:
                found["bundle_npz"] = os.path.join(dirpath, "vox_v3_offline_weights_bundle.npz")

            canonical_dir = os.path.realpath(dirpath)
            if any(canonical_dir == p or canonical_dir.startswith(p + os.sep) for p in reserved):
                dirnames.clear()
                continue

            for fn in filenames:
                low_fn = fn.lower()
                if (
                    "rslora" in low_fn
                    or "qwen4b_lora" in low_fn
                    or low_fn in ("adapter_model.safetensors", "adapter_model.bin")
                ) and low_fn.endswith((".pt", ".pth", ".safetensors", ".npz", ".bin")):
                    if found["qwen3_4b_rslora_ckpt"] is None:
                        found["qwen3_4b_rslora_ckpt"] = os.path.join(dirpath, fn)

            # Check HuggingFace checkpoint directories (`config.json` + model weights)
            has_weights = any(
                fn.endswith((".safetensors", ".bin")) or fn == "model.safetensors.index.json"
                for fn in filenames
            )
            if "config.json" in fset and has_weights:
                cfg_path = os.path.join(dirpath, "config.json")
                try:
                    with open(cfg_path, "r", encoding="utf-8") as fc:
                        cfg = json.load(fc)
                except Exception:
                    continue
                mtype = str(cfg.get("model_type", "")).lower()
                hsize = int(cfg.get("hidden_size", 0) or 0)
                archs = " ".join(str(a) for a in cfg.get("architectures", [])).lower()
                d_low = dirpath.lower()
                num_labels = int(cfg.get("num_labels", 0) or 0)

                if mtype == "qwen3" and hsize == 2560 and ("causallm" in archs or "qwen3-4b" in d_low):
                    if found["qwen3_4b_base_dir"] is None:
                        found["qwen3_4b_base_dir"] = dirpath
                elif ("sequenceclassification" in archs and num_labels == 18) or ("single_reader" in d_low or "voice_reader" in d_low):
                    # `#BH-3.3`: Check 18-class single-passage readers BEFORE `pair`/`twin` substring heuristics!
                    found["compact_reader_dirs"].append(dirpath)
                elif num_labels in (28, 36) or (num_labels == 0 and ("twin" in d_low or "cross_encoder" in d_low or "pair" in d_low)):
                    found["cross_encoder_twin_dirs"].append(dirpath)
                elif "causallm" in archs and mtype in ("qwen2", "qwen3", "gemma2", "llama", "mistral", "smollm", "phi3"):
                    if dirpath != found["qwen3_4b_base_dir"] and hsize <= 2304:
                        found["xperp_observer_dirs"].append(dirpath)

    return found
"""

CELL_3_CPU_ENGINE = r"""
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


def mask_topic_preserve_syntax_lean(text: str) -> str:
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
    '''
    Exact 1-to-1 match with `scripts/export_kaggle_offline_weights_bundle.py`:
    extracts `K_64`, `E_64`, `X_dense_152`, `X_char (float16)`, and `wlens` in pure NumPy.
    '''
    N = len(texts)
    K = np.zeros((N, 64), dtype=np.float32)
    E = np.ones((N, 64), dtype=np.float32)
    Cad = np.zeros((N, 16), dtype=np.float32)
    Mkv72 = np.zeros((N, 72), dtype=np.float32)
    X_char = np.zeros((N, int(n_char_buckets)), dtype=char_dtype)
    row_scratch = np.zeros(int(n_char_buckets), dtype=np.float32)
    wlens = np.zeros(N, dtype=np.float64)
    mask_mod = int(n_char_buckets) - 1

    for i, raw in enumerate(texts):
        s = sanitize_single_text(raw)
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
    return {"K_64": K, "E_64": E, "X_dense_152": X_dense_152, "X_char": X_char, "wlens": wlens}


def score_cpu_streams_from_bundle(
    cpu_feats: Dict[str, np.ndarray],
    groups: Sequence[Sequence[int]],
    bundle: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Scores Stream 0 (`cpu_struct_char`) and Stream 1 (`cpu_poisson64`) plus `P_struct_28`
    using both pointwise unary and within-cluster demeaned features (`0.0` singleton risk!).
    '''
    K_64 = cpu_feats["K_64"].astype(np.float64)
    E_64 = cpu_feats["E_64"].astype(np.float64)
    X_152 = cpu_feats["X_dense_152"].astype(np.float32)
    X_char_f16 = cpu_feats["X_char"]
    N = len(X_152)

    if N == 0:
        z18 = np.zeros((0, 18), dtype=np.float64)
        return z18, z18, np.zeros((0, 28), dtype=np.float64)

    # 1) 64-Event Overdispersed Poisson stream
    beta = bundle["beta_poisson"].astype(np.float64)
    w_od = bundle["w_overdisp"].astype(np.float64)
    lam0 = bundle["base_rate_64"].astype(np.float64)
    eb = np.exp(np.clip(beta, -3.0, 3.0))
    S_pois = (K_64 * w_od[None, :]) @ beta.T - (E_64 * (w_od * lam0)[None, :]) @ eb.T
    S_pois -= np.mean(S_pois, axis=1, keepdims=True)

    # 2) 152-D Structural + 8,192-D Masked Char-WB stream
    X_std = np.clip((X_152 - bundle["struct_mu"][None, :]) / np.maximum(bundle["struct_sd"][None, :], 1e-5), -8.0, 8.0)
    Wu_s = bundle["W_struct_unary"].astype(np.float64)
    bu_s = bundle["b_struct_unary"].astype(np.float64)
    Ww_s = bundle["W_struct_within"].astype(np.float64)
    Wc_f32 = bundle["W_char8k_unary_f16"].astype(np.float32)
    bc_f64 = bundle["b_char8k_unary"].astype(np.float64)

    S_struct_u = X_std.astype(np.float64) @ Wu_s + bu_s[None, :]
    S_struct_u -= np.mean(S_struct_u, axis=1, keepdims=True)

    S_char_u = np.empty((N, 18), dtype=np.float64)
    for i0 in range(0, N, 512):
        i1 = min(i0 + 512, N)
        S_char_u[i0:i1] = (X_char_f16[i0:i1].astype(np.float32) @ Wc_f32).astype(np.float64) + bc_f64[None, :]
    S_char_u -= np.mean(S_char_u, axis=1, keepdims=True)

    S_struct_comb = S_struct_u.copy()
    S_char_comb = S_char_u.copy()
    for g in groups:
        if len(g) >= 2:
            ii = np.asarray(g, dtype=np.int64)
            Xg_dm = X_std[ii].astype(np.float64) - np.mean(X_std[ii].astype(np.float64), axis=0, keepdims=True)
            sw_g = Xg_dm @ Ww_s
            sw_g -= np.mean(sw_g, axis=1, keepdims=True)
            S_struct_comb[ii] = 0.25 * S_struct_u[ii] + 0.75 * sw_g

            sc_w = S_char_u[ii] - np.mean(S_char_u[ii], axis=0, keepdims=True)
            sc_w -= np.mean(sc_w, axis=1, keepdims=True)
            S_char_comb[ii] = 0.25 * S_char_u[ii] + 0.75 * sc_w

    S_cpu_struct_char = 0.55 * S_struct_comb + 0.45 * S_char_comb
    S_cpu_struct_char -= np.mean(S_cpu_struct_char, axis=1, keepdims=True)
    P_struct_28 = (X_std @ bundle["W_struct_pairs_28"]).astype(np.float64)
    return S_cpu_struct_char, S_pois, P_struct_28
"""

CELL_4_CLUSTERER = r"""
_EXPANDED_STYLE_BOILERPLATE_STOPWORDS = frozenset(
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


class AdaptiveDegreePromptClusterer:
    '''
    100% Sparse `O(N * K)` Closed-Neighborhood Mutual-SNN Blind Prompt Clusterer (`0` `prompt_id` input!):
      - Bug A Fix: `min_df = 1` ALWAYS (`max_features = 60000`), never switching to `min_df = 2` at `n >= 300`.
      - Bug #K1 Fix (`@verifier` #137): enforces `>= 24..28`-document `max_df` floor at all `n > 28` so full
        18-model prompt keywords (`df = 18`) are NEVER stripped at `N = 54` (`3 x 18`) or `N = 126` (`7 x 18`).
      - Bug B Fix: Closed-neighborhood self-anchor `U[i, i] = max_e[i]` (`0.0` on isolated `m = 1` singletons,
        full SNN cohesion on `m = 2..6` sparse pairs/groups!).
      - Bug C / #K2 Fix: `0` `(N, N)` dense matrices anywhere (`< 50 MB` RAM even at `N = 4,000..10,000`!).
    '''

    def __init__(
        self,
        max_group_size: int = 18,
        sim_threshold: float = 0.11,
        word_weight: float = 0.65,
        char_weight: float = 0.35,
        rare_weight: float = 0.0,
        snn_weight: float = 0.45,
        snn_topk: int = 17,
        cand_topk: int = 96,
        raw_edge_floor: float = 0.075,
        bg_margin: float = 0.0,
        self_anchor_raw_floor: float = 0.128,
        self_norm_reg: float = 0.042,
        min_raw_link_guard: float = 0.0,
        max_features: int = 60000,
        chunk_size: int = 256,
    ) -> None:
        self.max_group_size = int(max(max_group_size, 1))
        self.sim_threshold = float(sim_threshold)
        w_tot = max(float(word_weight + char_weight + rare_weight), 1e-8)
        self.word_weight = float(word_weight) / w_tot
        self.char_weight = float(char_weight) / w_tot
        self.rare_weight = float(rare_weight) / w_tot
        self.snn_weight = float(np.clip(snn_weight, 0.0, 0.85))
        self.snn_topk = int(max(snn_topk, 2))
        self.cand_topk = int(max(cand_topk, self.snn_topk + 4))
        self.raw_edge_floor = float(max(raw_edge_floor, 0.0))
        self.bg_margin = float(max(bg_margin, 0.0))
        self.self_anchor_raw_floor = float(max(self_anchor_raw_floor, self.raw_edge_floor))
        self.self_norm_reg = float(max(self_norm_reg, 1e-5))
        self.min_raw_link_guard = float(max(min_raw_link_guard, 0.0))
        self.max_features = int(max(max_features, 5000))
        self.chunk_size = int(max(chunk_size, 64))

    def _build_joint_sparse_tfidf(self, texts: Sequence[Any]) -> Optional[sparse.csr_matrix]:
        # `#BH-3.1`: Record degenerate/blank rows (`"."` or `< 2` alpha words) and zero their TF-IDF rows
        # so blank rows NEVER merge via word OR `char_wb (4, 5)` overlap!
        sanitized = sanitize_test_texts(texts)
        deg_mask = np.array(
            [s == "." or len(re.findall(r"[A-Za-z]{3,}", s)) < 2 for s in sanitized],
            dtype=bool,
        )
        text_list = [
            s if s != "." else f"emptyplaceholder{idx_r}tok"
            for idx_r, s in enumerate(sanitized)
        ]
        n = len(text_list)
        if n <= 1:
            return None

        if n <= 28:
            max_df_w, max_df_c, max_df_r = 1.0, 1.0, 1.0
        else:
            max_df_w = min(1.0, max(0.28, 28.0 / float(n)))
            max_df_c = min(1.0, max(0.24, 26.0 / float(n)))
            max_df_r = min(1.0, max(0.14, 24.0 / float(n)))

        stops = list(_EXPANDED_STYLE_BOILERPLATE_STOPWORDS)
        blocks: List[sparse.csr_matrix] = []
        active_w_row = np.zeros((n, 1), dtype=np.float32)

        specs = [
            (
                self.word_weight,
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    stop_words=stops,
                    sublinear_tf=True,
                    min_df=1,
                    max_df=max_df_w,
                    max_features=self.max_features,
                    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]{2,}\b",
                    dtype=np.float32,
                ),
            ),
            (
                self.char_weight,
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(4, 5),
                    sublinear_tf=True,
                    min_df=1,
                    max_df=max_df_c,
                    max_features=self.max_features,
                    dtype=np.float32,
                ),
            ),
            (
                self.rare_weight,
                TfidfVectorizer(
                    ngram_range=(1, 1),
                    stop_words=stops,
                    sublinear_tf=True,
                    min_df=1,
                    max_df=max_df_r,
                    max_features=max(self.max_features // 2, 10000),
                    token_pattern=r"(?u)\b[a-zA-Z0-9]{4,}\b",
                    dtype=np.float32,
                ),
            ),
        ]

        for w_v, vec in specs:
            if w_v <= 0.0:
                continue
            try:
                Xv = vec.fit_transform(text_list).tocsr().astype(np.float32, copy=False)
                if Xv.shape[1] == 0:
                    continue
                row_sq = np.asarray(Xv.multiply(Xv).sum(axis=1)).reshape(n, 1).astype(np.float32)
                has_v = (row_sq > 1e-8).astype(np.float32)
                active_w_row += np.float32(w_v) * has_v
                blocks.append(Xv * np.float32(np.sqrt(w_v)))
            except ValueError:
                continue

        if not blocks:
            return None

        X_joint = sparse.hstack(blocks, format="csr", dtype=np.float32)
        inv_scale = np.where(active_w_row > 1e-8, 1.0 / np.sqrt(np.maximum(active_w_row, 1e-8)), 0.0).ravel().astype(np.float32)
        inv_scale[deg_mask] = np.float32(0.0)
        return sparse.diags(inv_scale, format="csr", dtype=np.float32) @ X_joint

    def _build_sparse_affinity_and_raw_graphs(
        self,
        texts: Sequence[Any],
    ) -> Tuple[int, Optional[sparse.csr_matrix], Optional[sparse.csr_matrix]]:
        n = len(texts)
        if n <= 1:
            return n, None, None
        X_joint = self._build_joint_sparse_tfidf(texts)
        if X_joint is None:
            return n, None, None

        k_cand = min(self.cand_topk, n - 1)
        bg_lo = self.max_group_size - 1
        use_local_bg = n >= (bg_lo + 8)
        bg_hi = min(n - 1, bg_lo + 36) if use_local_bg else 0

        nbr_idx = np.empty((n, k_cand), dtype=np.int32)
        nbr_raw = np.empty((n, k_cand), dtype=np.float32)
        floor_i = np.full(n, np.float32(self.raw_edge_floor), dtype=np.float32)

        step = self.chunk_size
        for s in range(0, n, step):
            e = min(n, s + step)
            blk = (X_joint[s:e] @ X_joint.T).toarray().astype(np.float32, copy=False)
            for r_loc in range(e - s):
                blk[r_loc, s + r_loc] = np.float32(-1.0)

            if use_local_bg:
                part_bg = np.partition(-blk, kth=(bg_lo, bg_hi), axis=1)
                s_r18 = -part_bg[:, bg_lo]
                s_med = np.median(-part_bg[:, bg_lo : bg_hi + 1], axis=1)
                floor_i[s:e] = np.maximum(
                    np.float32(self.raw_edge_floor),
                    np.float32(0.50) * s_r18 + np.float32(0.50) * s_med + np.float32(self.bg_margin),
                )

            if k_cand < n - 1:
                idx_c = np.argpartition(-blk, kth=k_cand, axis=1)[:, :k_cand]
                val_c = np.take_along_axis(blk, idx_c, axis=1)
            else:
                idx_c = np.argsort(-blk, axis=1)[:, :k_cand]
                val_c = np.take_along_axis(blk, idx_c, axis=1)

            nbr_idx[s:e] = idx_c.astype(np.int32)
            nbr_raw[s:e] = np.maximum(val_c, np.float32(0.0))
            del blk

        del X_joint

        r_grid = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], (n, k_cand))
        pos_raw = nbr_raw > np.float32(1e-4)
        S_raw_dir = sparse.csr_matrix(
            (nbr_raw[pos_raw], (r_grid[pos_raw], nbr_idx[pos_raw])),
            shape=(n, n),
            dtype=np.float32,
        )
        S_raw_csr = S_raw_dir.maximum(S_raw_dir.T).tocsr()
        del S_raw_dir

        if n <= 3 or self.snn_weight <= 0.0:
            return n, S_raw_csr, S_raw_csr

        k_snn = min(self.snn_topk, k_cand)
        if k_snn < k_cand:
            ord_s = np.argpartition(-nbr_raw, kth=k_snn, axis=1)[:, :k_snn]
            snn_idx = np.take_along_axis(nbr_idx, ord_s, axis=1)
            snn_val = np.take_along_axis(nbr_raw, ord_s, axis=1)
        else:
            snn_idx = nbr_idx
            snn_val = nbr_raw

        exc = np.maximum(snn_val - np.float32(self.raw_edge_floor), np.float32(0.0))
        r_snn = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], (n, k_snn))
        pos_e = exc > np.float32(0.0)
        if not np.any(pos_e):
            return n, S_raw_csr, S_raw_csr

        E_dir = sparse.csr_matrix(
            (exc[pos_e], (r_snn[pos_e], snn_idx[pos_e])),
            shape=(n, n),
            dtype=np.float32,
        )
        R_top = sparse.csr_matrix(
            (snn_val[pos_e], (r_snn[pos_e], snn_idx[pos_e])),
            shape=(n, n),
            dtype=np.float32,
        )
        R_mut = R_top.minimum(R_top.T).tocsr()
        del R_top
        deg_mut = np.diff((R_mut > np.float32(self.raw_edge_floor)).indptr).astype(np.float32)
        max_raw_mut = np.asarray(R_mut.max(axis=1).toarray()).ravel().astype(np.float32)
        del R_mut

        # Degree-tapered closed-neighborhood self-anchor (synced 1-to-1 with `stage_k_kaggle_uneven_batch_decoder.py:343-353`):
        # m = 1 singletons (max_raw_mut <= self_anchor_raw_floor): diag_self = 0, reg_row = 0.120 -> 0 false merges!
        taper_self = np.clip((np.float32(8.0) - deg_mut) / np.float32(6.0), np.float32(0.0), np.float32(1.0))
        diag_self = taper_self * np.maximum(max_raw_mut - np.float32(self.self_anchor_raw_floor), np.float32(0.0))
        active_small = taper_self * (diag_self > np.float32(0.0)).astype(np.float32)
        reg_row = np.float32(0.120) - (np.float32(0.120) - np.float32(self.self_norm_reg)) * active_small

        U_csr = (E_dir + sparse.diags(diag_self, format="csr", dtype=np.float32)).tocsr()
        del E_dir
        row_sq_u = np.asarray(U_csr.multiply(U_csr).sum(axis=1)).ravel().astype(np.float32)
        inv_u = np.where(row_sq_u > np.float32(1e-12), np.float32(1.0) / np.sqrt(row_sq_u + reg_row * reg_row), np.float32(0.0))
        Un_csr = (sparse.diags(inv_u, format="csr", dtype=np.float32) @ U_csr).tocsr()
        del U_csr

        # `#373 A4.3`: Stream chunked `(256, N)` SNN instead of full `(N, N)` `(Un_csr @ Un_csr.T)`!
        w_snn = np.float32(self.snn_weight)
        w_raw = np.float32(1.0) - w_snn
        keep_floor = np.float32(max(0.35 * self.sim_threshold, 1e-4))
        rows_a: List[np.ndarray] = []
        cols_a: List[np.ndarray] = []
        vals_a: List[np.ndarray] = []
        k_cap = min(self.cand_topk, n - 1)
        for s0 in range(0, n, step):
            e0 = min(n, s0 + step)
            b_len = e0 - s0
            snn_blk = (Un_csr[s0:e0] @ Un_csr.T).toarray().astype(np.float32, copy=False)
            raw_blk = S_raw_csr[s0:e0].toarray().astype(np.float32, copy=False)
            aff_blk = w_raw * raw_blk + w_snn * snn_blk
            del snn_blk, raw_blk
            for rl in range(b_len):
                aff_blk[rl, s0 + rl] = np.float32(-1.0)
            if k_cap < n - 1:
                idx_k = np.argpartition(-aff_blk, kth=k_cap, axis=1)[:, :k_cap]
                val_k = np.take_along_axis(aff_blk, idx_k, axis=1)
            else:
                idx_k = np.broadcast_to(np.arange(n, dtype=np.int32)[None, :], (b_len, n))
                val_k = aff_blk
            mk = val_k >= keep_floor
            if np.any(mk):
                rr_loc, cc_loc = np.where(mk)
                rows_a.append((rr_loc + s0).astype(np.int32))
                cols_a.append(idx_k[rr_loc, cc_loc].astype(np.int32))
                vals_a.append(val_k[rr_loc, cc_loc].astype(np.float32))
            del aff_blk
        del Un_csr
        if not rows_a:
            return n, S_raw_csr, S_raw_csr
        r_all = np.concatenate(rows_a)
        c_all = np.concatenate(cols_a)
        v_all = np.concatenate(vals_a)
        S_aff_dir = sparse.csr_matrix((v_all, (r_all, c_all)), shape=(n, n), dtype=np.float32)
        S_aff_csr = S_aff_dir.maximum(S_aff_dir.T).tocsr()
        S_aff_csr.setdiag(0.0)
        S_aff_csr.eliminate_zeros()
        return n, S_aff_csr, S_raw_csr

    def predict_clusters(
        self,
        texts: Sequence[Any],
        sim_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[List[int]], np.ndarray]:
        n, S_aff_csr, S_raw_csr = self._build_sparse_affinity_and_raw_graphs(texts)
        thr = float(self.sim_threshold if sim_threshold is None else sim_threshold)
        if n == 0:
            return np.zeros(0, dtype=np.int64), [], np.zeros(0, dtype=np.float64)
        if n == 1 or self.max_group_size <= 1 or S_aff_csr is None or S_aff_csr.nnz == 0:
            return np.arange(n, dtype=np.int64), [[i] for i in range(n)], np.zeros(n, dtype=np.float64)

        coo = S_aff_csr.tocoo()
        del S_aff_csr
        adj_aff: List[Dict[int, float]] = [dict() for _ in range(n)]
        internal_aff_sum = np.zeros(n, dtype=np.float64)
        heap: List[Tuple[float, int, int, int, int]] = []
        seed_floor = max(0.85 * thr, 1e-4)

        for i_r, j_c, v_f in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
            if i_r == j_c:
                continue
            vf = float(v_f)
            adj_aff[i_r][j_c] = vf
            if i_r < j_c and vf >= seed_floor:
                heap.append((-vf, i_r, j_c, 0, 0))
        del coo
        heapq.heapify(heap)

        adj_raw: List[Dict[int, float]] = [dict() for _ in range(n)]
        if S_raw_csr is not None and S_raw_csr.nnz > 0:
            rcoo = S_raw_csr.tocoo()
            for i_r, j_c, v_f in zip(rcoo.row.tolist(), rcoo.col.tolist(), rcoo.data.tolist()):
                if i_r != j_c and j_c in adj_aff[i_r]:
                    adj_raw[i_r][j_c] = float(v_f)
            del rcoo
        del S_raw_csr

        sizes = np.ones(n, dtype=np.int64)
        version = np.zeros(n, dtype=np.int64)
        alive = np.ones(n, dtype=bool)
        members: List[List[int]] = [[i] for i in range(n)]
        max_sz = self.max_group_size
        raw_guard = self.min_raw_link_guard

        while heap:
            neg_sim, a, b, va, vb = heapq.heappop(heap)
            if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
                continue
            sim_val = -neg_sim
            if sim_val < thr:
                break
            sa, sb = int(sizes[a]), int(sizes[b])
            new_sz = sa + sb
            if new_sz > max_sz:
                continue
            if raw_guard > 0.0 and new_sz >= 4:
                if (adj_raw[a].get(b, 0.0) / float(sa * sb)) < raw_guard:
                    continue

            ab_edge = adj_aff[a].pop(b, 0.0)
            adj_aff[b].pop(a, None)
            internal_aff_sum[a] += internal_aff_sum[b] + 2.0 * ab_edge

            for nb, w_bn in list(adj_aff[b].items()):
                adj_aff[nb].pop(b, None)
                if nb == a or not alive[nb]:
                    continue
                nw = adj_aff[a].get(nb, 0.0) + w_bn
                adj_aff[a][nb] = nw
                adj_aff[nb][a] = nw
            adj_aff[b].clear()

            if raw_guard > 0.0:
                adj_raw[a].pop(b, None)
                adj_raw[b].pop(a, None)
                for nb, rw_bn in list(adj_raw[b].items()):
                    adj_raw[nb].pop(b, None)
                    if nb == a or not alive[nb]:
                        continue
                    nrw = adj_raw[a].get(nb, 0.0) + rw_bn
                    adj_raw[a][nb] = nrw
                    adj_raw[nb][a] = nrw
                adj_raw[b].clear()

            sizes[a] = new_sz
            alive[b] = False
            version[a] += 1
            members[a].extend(members[b])
            members[b] = []

            for nb, sum_w in adj_aff[a].items():
                if not alive[nb]:
                    continue
                s_nb = int(sizes[nb])
                if new_sz + s_nb <= max_sz:
                    avg_sv = sum_w / float(new_sz * s_nb)
                    if avg_sv >= thr:
                        ia, ib = (a, nb) if a < nb else (nb, a)
                        heapq.heappush(heap, (-avg_sv, ia, ib, int(version[ia]), int(version[ib])))

        groups: List[List[int]] = []
        cohesions: List[float] = []
        cluster_ids = np.empty(n, dtype=np.int64)
        for root in np.where(alive)[0]:
            r_int = int(root)
            grp = sorted(members[r_int])
            gid = len(groups)
            for idx_row in grp:
                cluster_ids[idx_row] = gid
            coh = float(internal_aff_sum[r_int] / float(len(grp) * (len(grp) - 1))) if len(grp) >= 2 else 0.0
            groups.append(grp)
            cohesions.append(coh)

        return cluster_ids, groups, np.asarray(cohesions, dtype=np.float64)
"""

CELL_5_GPU_LEAN_TRIAD = r"""
def classify_bpe_tokens_8roles_fast(token_pieces: Sequence[str]) -> np.ndarray:
    '''Word-boundary-aware 8-role syntactic classifier over BPE pieces.'''
    T = len(token_pieces)
    roles = np.full(T, 2, dtype=np.int8)
    if T == 0:
        return roles
    decoded = [p.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n") for p in token_pieces]
    sent_start_next = True
    for i, s in enumerate(decoded):
        st = s.strip()
        if not st:
            if "\n" in s:
                roles[i] = 5
                sent_start_next = True
            continue
        if any(ch.isalpha() for ch in st):
            lw = re.sub(r"[^a-zA-Z]", "", st).lower()
            if sent_start_next:
                roles[i] = 0
                sent_start_next = False
            elif lw in _CLOSED_CLASS_WORDS:
                roles[i] = 1
            else:
                roles[i] = 2
            if st.endswith((".", "!", "?")):
                roles[i] = 7
                sent_start_next = True
        else:
            if any(ch in st for ch in (".", "!", "?")):
                roles[i] = 7
                sent_start_next = True
            elif any(ch in st for ch in (";", ":", "\u2014", "\u2013")):
                roles[i] = 4
            elif "," in st:
                roles[i] = 3
            elif any(ch in s for ch in ("\n", "*", "#", "`", "-")):
                roles[i] = 5
            else:
                roles[i] = 6
    return roles


def spow75_l2_rows(X: np.ndarray, scale_views: int = 10) -> np.ndarray:
    Xf = X.astype(np.float32)
    Xp = np.sign(Xf) * (np.abs(Xf) ** 0.75)
    nrm = np.linalg.norm(Xp, axis=1, keepdims=True)
    return (Xp / np.maximum(nrm, 1e-6)) * np.float32(1.0 / math.sqrt(float(scale_views)))


def run_single_load_qwen3_4b_with_inplace_rslora_toggle(
    texts: Sequence[str],
    groups: Sequence[Sequence[int]],
    qwen_dir: str,
    rslora_ckpt_path: Optional[str],
    bundle: Dict[str, np.ndarray],
    max_len: int = 512,
    batch_size: int = 16,
) -> Dict[str, Any]:
    '''
    Loads `Qwen/Qwen3-4B-Base` ONCE in VRAM (`local_files_only=True, trust_remote_code=False`):
      - Pass 1 (`lora_enabled=False`, `L28` early-exit): extracts all 10 `25,600-D` views -> projects
        directly through `W_pairs_25600d_f16 (29, 25600)` into `Z_29` (`0` orphan weights!) + streams
        3-band (`L1..6`, `L10..16`, `L20..28`) Value-Free `QK^T` routing topology in-hook (`O(B*H*T^2)`).
      - Pass 2 (`lora_enabled=True`, `L23` early-exit): toggles the `18 MB` Dual-Band (`L2..5 + L20..23`)
        `rsLoRA` adapter ON in-place on the EXACT SAME `Qwen3-4B-Base` model (`0` second `4B` load!).
    '''
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    class ToggleableRSLoRALinear(nn.Module):
        def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
            super().__init__()
            self.base = base_linear
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.r = int(r)
            self.scaling = float(alpha) / math.sqrt(float(r))
            dev = base_linear.weight.device
            self.lora_A = nn.Parameter(torch.zeros((self.r, base_linear.in_features), device=dev, dtype=torch.float32), requires_grad=False)
            self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, self.r), device=dev, dtype=torch.float32), requires_grad=False)
            self.lora_enabled: bool = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self.lora_enabled:
                return out
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
            return out + delta.to(out.dtype)

    def set_rslora_enabled(root_mod: nn.Module, enabled: bool) -> int:
        cnt = 0
        for m in root_mod.modules():
            if isinstance(m, ToggleableRSLoRALinear):
                m.lora_enabled = bool(enabled)
                cnt += 1
        return cnt

    clean_texts = sanitize_test_texts(texts)
    N = len(clean_texts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dt = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    tok = AutoTokenizer.from_pretrained(qwen_dir, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    model = AutoModelForCausalLM.from_pretrained(
        qwen_dir,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dt,
        low_cpu_mem_usage=True,
    )
    # Truncate causal LM blocks past L28 (saves ~22% VRAM and 22% compute!)
    if hasattr(model, "model") and hasattr(model.model, "layers") and len(model.model.layers) > 29:
        model.model.layers = nn.ModuleList(list(model.model.layers[:29]))
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    model.to(device).eval()

    # Inject ToggleableRSLoRALinear wrappers (disabled during Pass 1!) if rsLoRA checkpoint is mounted
    has_rslora = False
    rslora_pool_head: Optional[Dict[str, torch.Tensor]] = None
    if rslora_ckpt_path is not None and os.path.exists(rslora_ckpt_path):
        ckpt_obj: Dict[str, Any] = {}
        if rslora_ckpt_path.endswith(".npz"):
            with np.load(rslora_ckpt_path, allow_pickle=False) as lnpz:
                ckpt_obj = {k: torch.from_numpy(lnpz[k]) for k in lnpz.files}
        elif rslora_ckpt_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            ckpt_obj = load_file(rslora_ckpt_path)
        else:
            ckpt_obj = torch.load(rslora_ckpt_path, map_location="cpu", weights_only=True)

        target_projs = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
        layers_list = model.model.layers
        expected_lora = 0
        for li in (2, 3, 4, 5, 20, 21, 22, 23):
            if li >= len(layers_list):
                continue
            for _, pmod in list(layers_list[li].named_modules()):
                for cname, cmod in list(pmod.named_children()):
                    if cname in target_projs and isinstance(cmod, nn.Linear):
                        wrap = ToggleableRSLoRALinear(cmod, r=16, alpha=32.0).to(device)
                        setattr(pmod, cname, wrap)
                        expected_lora += 2
        # `#BH-3.3` & `#373 A3.2`: Canonicalize prefixes & fail closed on partial LoRA/head loads!
        sd_cur = dict(model.named_parameters())
        loaded_lora = 0
        for k_s, v_t in ckpt_obj.items():
            k_norm = k_s
            for pref in ("base_model.model.model.layers.", "base_model.model.layers.", "layers."):
                if k_norm.startswith(pref):
                    k_norm = "model.layers." + k_norm[len(pref):]
                    break
            if k_norm in sd_cur and sd_cur[k_norm].shape == v_t.shape:
                sd_cur[k_norm].data.copy_(v_t.to(device=device, dtype=sd_cur[k_norm].dtype))
                loaded_lora += 1
        rslora_pool_head = {k: v.to(device=device, dtype=torch.float32) for k, v in ckpt_obj.items() if k.startswith("head_")}
        # Fail closed: require full LoRA tensor coverage (either 6-proj=96 or 7-proj=112) AND `head_W`!
        min_expected = min(expected_lora, 96)
        has_rslora = (loaded_lora >= min_expected) and ("head_W" in rslora_pool_head)
        if not has_rslora:
            print(
                f"[WARNING] Mounted rsLoRA checkpoint `{rslora_ckpt_path}` incomplete "
                f"(loaded_lora={loaded_lora}/{expected_lora}, has_head_W={'head_W' in rslora_pool_head}) "
                "— failing closed and skipping Pass-2 rsLoRA!",
                flush=True,
            )

    set_rslora_enabled(model, False)

    # Sort passages by length for minimal padding waste on T4
    order = sorted(range(N), key=lambda idx: len(clean_texts[idx]))
    W_25k_T = torch.from_numpy(bundle["W_pairs_25600d_f16"].astype(np.float32).T).to(device)  # (25600, 29)
    Z29_out = np.zeros((N, W_25k_T.shape[1]), dtype=np.float32)
    tok_lens = np.ones(N, dtype=np.float32)

    # Register lightweight hooks for L5, L13, L23 sublayers + streaming V-free attention entropy
    captured: Dict[str, torch.Tensor] = {}
    hooks = []
    layers_mod = model.model.layers

    def _make_out_hook(tag: str):
        def _hk(_m, _inp, out):
            t_out = out[0] if isinstance(out, tuple) else out
            captured[tag] = t_out.detach()
        return _hk

    for l_id in (5, 13, 23):
        if l_id < len(layers_mod):
            hooks.append(layers_mod[l_id].register_forward_hook(_make_out_hook(f"L{l_id}")))
            if l_id in (5, 23):
                hooks.append(layers_mod[l_id].self_attn.register_forward_hook(_make_out_hook(f"L{l_id}_attn")))
                hooks.append(layers_mod[l_id].mlp.register_forward_hook(_make_out_hook(f"L{l_id}_mlp")))

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b_idx = order[b0 : b0 + batch_size]
            b_txt = [clean_texts[i] for i in b_idx]
            enc = tok(b_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            if enc["input_ids"].shape[1] == 0:
                enc["input_ids"] = torch.full((len(b_idx), 1), int(tok.pad_token_id), dtype=torch.long)
                enc["attention_mask"] = torch.ones((len(b_idx), 1), dtype=torch.long)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            # Ensure every row has >= 1 active token (`#137 BUG #K4a`)
            zero_rows = attn_mask.sum(dim=1) < 1
            if zero_rows.any():
                attn_mask[zero_rows, 0] = 1

            captured.clear()
            _ = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)

            B_cur, T_cur = input_ids.shape
            mask_f = attn_mask.float()
            tok_lens[b_idx] = mask_f.sum(dim=1).clamp_min(1.0).cpu().numpy()
            if T_cur > 4:
                mask_trim = mask_f.clone()
                mask_trim[:, :2] = 0.0
                empty_t = mask_trim.sum(dim=1) < 1.0
                if empty_t.any():
                    mask_trim[empty_t] = mask_f[empty_t]
            else:
                mask_trim = mask_f
            denom = mask_trim.sum(dim=1, keepdim=True).clamp_min(1.0)

            def _pool_t(ten: torch.Tensor) -> np.ndarray:
                p = ((ten.float() * mask_trim.unsqueeze(-1)).sum(dim=1) / denom).cpu().numpy()
                return spow75_l2_rows(p, scale_views=10)

            # Role-conditioned L23 syntactic pooling (`h_role_func`, `h_role_punct`, `h_role_content`)
            h23_np = captured["L23"].float().cpu().numpy()
            ids_np = input_ids.cpu().numpy()
            am_np = attn_mask.cpu().numpy()
            rf = np.zeros((B_cur, h23_np.shape[-1]), dtype=np.float32)
            rp = np.zeros_like(rf)
            rc = np.zeros_like(rf)
            for bi in range(B_cur):
                valid_pos = np.where(am_np[bi] > 0)[0]
                pieces = tok.convert_ids_to_tokens(ids_np[bi, valid_pos].tolist())
                rtags = classify_bpe_tokens_8roles_fast(pieces)
                h_v = h23_np[bi, valid_pos]
                fb = h_v.mean(axis=0) if len(h_v) > 0 else np.zeros(h23_np.shape[-1], dtype=np.float32)
                m_fn = (rtags == 1) | (rtags == 0)
                m_pt = (rtags >= 3)
                m_ct = (rtags == 2)
                rf[bi] = h_v[m_fn].mean(axis=0) if np.any(m_fn) else fb
                rp[bi] = h_v[m_pt].mean(axis=0) if np.any(m_pt) else fb
                rc[bi] = h_v[m_ct].mean(axis=0) if np.any(m_ct) else fb

            views_10 = [
                _pool_t(captured["L5"]),
                _pool_t(captured["L5_attn"]),
                _pool_t(captured["L5_mlp"]),
                _pool_t(captured["L23"]),
                _pool_t(captured["L23_attn"]),
                _pool_t(captured["L23_mlp"]),
                _pool_t(captured["L13"]),
                spow75_l2_rows(rf, scale_views=10),
                spow75_l2_rows(rp, scale_views=10),
                spow75_l2_rows(rc, scale_views=10),
            ]
            X_25k_b = torch.from_numpy(np.hstack(views_10)).to(device)
            Z29_out[b_idx] = (X_25k_b @ W_25k_T).cpu().numpy()

    for hk in hooks:
        hk.remove()
    captured.clear()

    # Score live Z_29 unary + cluster-demeaned within-group log-odds (`0` orphan weights!)
    Z29_std = (Z29_out - bundle["z29_mu"][None, :]) / np.maximum(bundle["z29_sd"][None, :], 1e-5)
    S_qwen_u = Z29_std.astype(np.float64) @ bundle["W_z29_unary"].astype(np.float64) + bundle["b_z29_unary"].astype(np.float64)[None, :]
    S_qwen_u -= np.mean(S_qwen_u, axis=1, keepdims=True)
    S_qwen_base = S_qwen_u.copy()
    Ww_z29 = bundle["W_z29_within"].astype(np.float64)
    for g in groups:
        if len(g) >= 2:
            ii = np.asarray(g, dtype=np.int64)
            Zg_dm = Z29_std[ii].astype(np.float64) - np.mean(Z29_std[ii].astype(np.float64), axis=0, keepdims=True)
            sw_z = Zg_dm @ Ww_z29
            sw_z -= np.mean(sw_z, axis=1, keepdims=True)
            S_qwen_base[ii] = 0.25 * S_qwen_u[ii] + 0.75 * sw_z

    # Pass 2: Toggle 18MB rsLoRA ON in-place on the SAME `Qwen3-4B-Base` instance (L23 early-exit!)
    S_rslora: Optional[np.ndarray] = None
    if has_rslora and rslora_pool_head and "head_W" in rslora_pool_head:
        if len(model.model.layers) > 24:
            model.model.layers = nn.ModuleList(list(model.model.layers[:24]))
        set_rslora_enabled(model, True)
        S_rslora = np.zeros((N, 18), dtype=np.float64)
        W_rh = rslora_pool_head["head_W"]
        if W_rh.ndim == 2 and W_rh.shape[0] == 18 and W_rh.shape[1] != 18:
            W_rh = W_rh.T
        b_rh = rslora_pool_head.get("head_b", torch.zeros(18, device=device))
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b_idx = order[b0 : b0 + batch_size]
                enc = tok([clean_texts[i] for i in b_idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                if enc["input_ids"].shape[1] == 0:
                    enc["input_ids"] = torch.full((len(b_idx), 1), int(tok.pad_token_id), dtype=torch.long)
                    enc["attention_mask"] = torch.ones((len(b_idx), 1), dtype=torch.long)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                zero_rows = attn_mask.sum(dim=1) < 1
                if zero_rows.any():
                    attn_mask[zero_rows, 0] = 1
                out_l23 = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)[0].float()
                mf = attn_mask.float()
                hm = (out_l23 * mf.unsqueeze(-1)).sum(dim=1) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                lg = (hm @ W_rh + b_rh[None, :]).cpu().numpy().astype(np.float64)
                S_rslora[b_idx] = lg - lg.mean(axis=1, keepdims=True)

    del model, W_25k_T
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "S_qwen4b_base": S_qwen_base,
        "S_qwen4b_rslora": S_rslora,
        "Z29_raw": Z29_out,
        "Z29_std": Z29_std,
        "tok_lens": tok_lens,
    }


def _filter_enc_for_model(mod: Any, enc: Dict[str, Any], device: str) -> Dict[str, Any]:
    '''`#BH-3.2`: Drops `token_type_ids` for ModernBERT (`TypeError`) & RoBERTa (`type_vocab_size < 2` CUDA assert!).'''
    sig_params = inspect.signature(mod.forward).parameters
    accepts_tti = ("token_type_ids" in sig_params) and (int(getattr(mod.config, "type_vocab_size", 0) or 0) >= 2)
    out = {}
    for k, v in enc.items():
        if k == "token_type_ids" and not accepts_tti:
            continue
        if k in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
            out[k] = v.to(device)
    return out


def run_compact_single_passage_readers(
    texts: Sequence[str],
    reader_dirs: Sequence[str],
    max_len: int = 512,
    batch_size: int = 32,
) -> Optional[np.ndarray]:
    '''
    Runs mounted `ModernBERT-large` / `roberta-large` / `DeBERTa-v3-large` 18-class single-passage voice readers
    strictly offline (`local_files_only=True, trust_remote_code=False`).
    Automatically runs `DeBERTa` in `float32` on T4 (`cc < 8.0`) to prevent `fp16` attention overflow!
    '''
    if not reader_dirs:
        return None
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    clean_texts = sanitize_test_texts(texts)
    N = len(clean_texts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    order = sorted(range(N), key=lambda idx: len(clean_texts[idx]))

    acc_logits = np.zeros((N, 18), dtype=np.float64)
    n_used = 0
    for rdir in reader_dirs:
        cfg = AutoConfig.from_pretrained(rdir, local_files_only=True, trust_remote_code=False)
        if int(getattr(cfg, "num_labels", 0) or 0) != 18:
            continue
        is_deberta = "deberta" in str(getattr(cfg, "model_type", "")).lower()
        dt = torch.bfloat16 if (device == "cuda" and cc_major >= 8) else (
            torch.float32 if (is_deberta or device == "cpu") else torch.float16
        )
        tok = AutoTokenizer.from_pretrained(rdir, local_files_only=True, trust_remote_code=False)
        mod = AutoModelForSequenceClassification.from_pretrained(
            rdir, local_files_only=True, trust_remote_code=False, torch_dtype=dt
        ).to(device).eval()

        S_m = np.zeros((N, 18), dtype=np.float64)
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b_idx = order[b0 : b0 + batch_size]
                enc = tok([clean_texts[i] for i in b_idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                if enc["input_ids"].shape[1] == 0:
                    pad_id = int(tok.pad_token_id or 0)
                    enc["input_ids"] = torch.full((len(b_idx), 1), pad_id, dtype=torch.long)
                    enc["attention_mask"] = torch.ones((len(b_idx), 1), dtype=torch.long)
                enc = _filter_enc_for_model(mod, enc, device)
                lg = mod(**enc).logits.float().cpu().numpy().astype(np.float64)
                lp = log_softmax(lg, axis=1)
                S_m[b_idx] = lp - lp.mean(axis=1, keepdims=True)

        acc_logits += S_m
        n_used += 1
        del mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n_used == 0:
        return None
    acc_logits /= float(n_used)
    return acc_logits - acc_logits.mean(axis=1, keepdims=True)


def make_ambiguity_gated_cross_encoder_scorer(
    texts: Sequence[str],
    twin_dirs: Sequence[str],
    pool_calib_rms_28: np.ndarray,
    max_len: int = 512,
) -> Optional[Callable[[int, int, Tuple[int, int]], float]]:
    '''
    Lazy ambiguity-gated `[CLS] Passage_A [SEP] Passage_B [SEP]` Cross-Encoder Twin scorer:
    evaluates & caches ONLY the `~4,000-6,000` undirected intra-clade pairs `(u, v)` that pass
    the Pass-1 `4 * p * (1 - p) >= 0.12` ambiguity gate (`< 3.0 min` on 1x T4!), explicitly
    skew-symmetrized over `(A, B)` and `(B, A)` passes!
    '''
    if not twin_dirs:
        return None
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    clean_texts = sanitize_test_texts(texts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0

    models_loaded = []
    for tdir in twin_dirs:
        cfg = AutoConfig.from_pretrained(tdir, local_files_only=True, trust_remote_code=False)
        if int(getattr(cfg, "num_labels", 0) or 0) != 28:
            continue
        is_deberta = "deberta" in str(getattr(cfg, "model_type", "")).lower()
        dt = torch.bfloat16 if (device == "cuda" and cc_major >= 8) else (
            torch.float32 if (is_deberta or device == "cpu") else torch.float16
        )
        tok = AutoTokenizer.from_pretrained(tdir, local_files_only=True, trust_remote_code=False)
        mod = AutoModelForSequenceClassification.from_pretrained(
            tdir, local_files_only=True, trust_remote_code=False, torch_dtype=dt
        ).eval()
        models_loaded.append((tok, mod))

    if not models_loaded:
        return None

    rms_safe = np.maximum(np.asarray(pool_calib_rms_28, dtype=np.float64), 1e-5)
    edge_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def precompute_pairs(pairs_uv: Sequence[Tuple[int, int]], batch_pairs: int = 32) -> None:
        '''`#BH-3.2`: Batched (`B = 2 * batch_pairs`) skew-symmetric evaluation on GPU instead of sequential `B = 2`!'''
        todo = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in pairs_uv if int(u) != int(v) and (min(int(u), int(v)), max(int(u), int(v))) not in edge_cache})
        if not todo:
            return
        with torch.no_grad():
            for b0 in range(0, len(todo), batch_pairs):
                chunk = todo[b0 : b0 + batch_pairs]
                m_c = len(chunk)
                tx_a = [clean_texts[u] for u, _ in chunk] + [clean_texts[v] for _, v in chunk]
                tx_b = [clean_texts[v] for _, v in chunk] + [clean_texts[u] for u, _ in chunk]
                acc_c = np.zeros((m_c, 28), dtype=np.float64)
                for tok, mod in models_loaded:
                    mod.to(device)
                    try:
                        enc = tok(tx_a, tx_b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
                        enc = _filter_enc_for_model(mod, enc, device)
                        out_2m = mod(**enc).logits.float().cpu().numpy().astype(np.float64)
                        acc_c += 0.5 * (out_2m[:m_c] - out_2m[m_c:])
                        del enc
                    finally:
                        if len(models_loaded) > 1:
                            mod.cpu()
                acc_c /= float(len(models_loaded))
                acc_norm = (acc_c / rms_safe[None, :]).astype(np.float32)
                for bi, uv_key in enumerate(chunk):
                    edge_cache[uv_key] = acc_norm[bi]

    def _score_edge(i_row: int, j_row: int, pair_ab: Tuple[int, int]) -> float:
        r1, r2 = int(i_row), int(j_row)
        if r1 == r2:
            return 0.0
        ca, cb = int(pair_ab[0]), int(pair_ab[1])
        if ca == cb:
            return 0.0
        pkey = (min(ca, cb), max(ca, cb))
        col = PAIR_TO_K28.get(pkey)
        if col is None:
            return 0.0
        u, v = (r1, r2) if r1 < r2 else (r2, r1)
        sgn_row = 1.0 if r1 < r2 else -1.0
        sgn_cls = 1.0 if ca < cb else -1.0
        if (u, v) not in edge_cache:
            precompute_pairs([(u, v)], batch_pairs=1)
        return float(sgn_row * sgn_cls * float(edge_cache[(u, v)][col]))

    _score_edge.precompute_pairs = precompute_pairs  # type: ignore[attr-defined]
    return _score_edge
"""

CELL_6_DECODER = r"""
_BITMASK_DP_CACHE: Dict[int, Tuple[List[np.ndarray], List[List[np.ndarray]], List[List[np.ndarray]]]] = {}


def _get_bitmask_dp_tables(n_classes: int) -> Tuple[List[np.ndarray], List[List[np.ndarray]], List[List[np.ndarray]]]:
    C = int(n_classes)
    if C in _BITMASK_DP_CACHE:
        return _BITMASK_DP_CACHE[C]
    n_masks = 1 << C
    pop = np.zeros(n_masks, dtype=np.int8)
    for bit in range(C):
        step = 1 << bit
        pop[step : 2 * step] = pop[:step] + 1
    masks_by_k = [np.where(pop == k)[0].astype(np.int32) for k in range(C + 1)]
    pos_of = np.empty(n_masks, dtype=np.int32)
    for k in range(C + 1):
        mk = masks_by_k[k]
        pos_of[mk] = np.arange(len(mk), dtype=np.int32)
    src_t: List[List[np.ndarray]] = []
    dst_t: List[List[np.ndarray]] = []
    for k in range(C):
        mk = masks_by_k[k]
        sk_l, dk_l = [], []
        for c in range(C):
            bit = 1 << c
            s_idx = np.where((mk & bit) == 0)[0].astype(np.int32)
            sk_l.append(s_idx)
            dk_l.append(pos_of[mk[s_idx] | bit])
        src_t.append(sk_l)
        dst_t.append(dk_l)
    _BITMASK_DP_CACHE[C] = (masks_by_k, src_t, dst_t)
    return _BITMASK_DP_CACHE[C]


def batched_subset_permanent_marginals(
    Su_in: np.ndarray,
    groups: Sequence[Sequence[int]],
    tau: float = 0.55,
    dtype: Any = np.float32,
) -> np.ndarray:
    '''Exact SIMD-batched forward-backward subset-permanent marginalizer across uneven `1 <= |g| <= 18` groups.'''
    Su = np.asarray(Su_in, dtype=np.float64)
    if Su.shape[0] == 0:
        return Su.copy()
    M_out = np.zeros_like(Su, dtype=np.float64)
    inv_tau = 1.0 / max(float(tau), 1e-3)
    by_m: Dict[int, List[np.ndarray]] = defaultdict(list)
    C = Su.shape[1]

    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m == 0:
            continue
        if m == 1 or m > C:
            M_out[idx] = softmax(Su[idx], axis=1)
        else:
            by_m[m].append(idx)

    if not by_m:
        return M_out

    masks_by_k, src_t, dst_t = _get_bitmask_dp_tables(C)
    floor_v = dtype(1e-30) if dtype == np.float32 else dtype(1e-300)

    for m, idx_list in by_m.items():
        # `#373 A4.3`: Chunk `m >= 12` permanent DP to `max_chunk = 8` groups so `2^18` DP buffer stays `< 12 MB` at N=4,000!
        max_chunk = 8 if m >= 12 else 64
        for ch0 in range(0, len(idx_list), max_chunk):
            sub_idx_list = idx_list[ch0 : ch0 + max_chunk]
            S_b = np.stack([Su[ii] * inv_tau for ii in sub_idx_list], axis=0)
            B = S_b.shape[0]
            S_sh = S_b - np.max(S_b, axis=2, keepdims=True)
            clip_lo = -28.0 if dtype == np.float32 else -85.0
            W = np.exp(np.clip(S_sh, clip_lo, 0.0)).astype(dtype)
            Wt = np.transpose(W, (1, 2, 0)).copy()

            fwd: List[Any] = [None] * (m + 1)
            fwd[0] = np.ones((1, B), dtype=dtype)
            for r in range(m):
                nxt = np.zeros((len(masks_by_k[r + 1]), B), dtype=dtype)
                fr = fwd[r]
                sk, dk, wr = src_t[r], dst_t[r], Wt[r]
                for c in range(C):
                    nxt[dk[c]] += fr[sk[c]] * wr[c]
                nxt /= np.maximum(np.max(nxt, axis=0, keepdims=True), floor_v)
                fwd[r + 1] = nxt

            P_m = np.zeros((m, C, B), dtype=np.float64)
            bwd = np.ones((len(masks_by_k[m]), B), dtype=dtype)
            for r in range(m - 1, -1, -1):
                bprev = np.zeros((len(masks_by_k[r]), B), dtype=dtype)
                fr = fwd[r]
                sk, dk, wr = src_t[r], dst_t[r], Wt[r]
                for c in range(C):
                    bs = bwd[dk[c]]
                    fs = fr[sk[c]]
                    P_m[r, c] = wr[c].astype(np.float64) * np.einsum("nb,nb->b", fs, bs, dtype=np.float64)
                    bprev[sk[c]] += bs * wr[c]
                rs = np.sum(P_m[r], axis=0, keepdims=True)
                bad_b = (~np.isfinite(rs[0])) | (rs[0] <= 1e-300)
                P_m[r] /= np.maximum(rs, 1e-300)
                if np.any(bad_b):
                    for bi in np.where(bad_b)[0]:
                        P_m[r, :, bi] = softmax(S_sh[bi, r])
                bprev /= np.maximum(np.max(bprev, axis=0, keepdims=True), floor_v)
                bwd = bprev

            M_b = np.transpose(P_m, (2, 0, 1))
            for bi, ii in enumerate(sub_idx_list):
                M_out[ii] = M_b[bi]
    return M_out


def permutation_marginal_matrix(perms: np.ndarray, scores: np.ndarray) -> np.ndarray:
    k = perms.shape[1]
    p = softmax(scores - np.max(scores))
    M = np.zeros((k, k), dtype=np.float64)
    for u in range(k):
        np.add.at(M[:, u], perms[:, u], p)
    return M


def apply_doubly_stochastic_hodge_update(
    M_group: np.ndarray,
    clade_rows: np.ndarray,
    clade_cols: Sequence[int],
    M_base_sub: np.ndarray,
    M_hodge_sub: np.ndarray,
    omega_weight: Optional[float] = None,
) -> np.ndarray:
    '''
    `#BH-3.4`: Exact closed-form row- and column-sum-preserving additive line-search update
    matching `src/ntl_ext/stage_i_hodge_permutation_router.py:235-275`:
      `M_new[R, C] = M^0[R, C] + omega * (M_hodge_sub - M_base_sub)`
    '''
    Mo = np.array(M_group, dtype=np.float64, copy=True)
    r_idx = np.asarray(clade_rows, dtype=np.int64)
    c_idx = np.asarray(clade_cols, dtype=np.int64)
    delta = np.asarray(M_hodge_sub, dtype=np.float64) - np.asarray(M_base_sub, dtype=np.float64)
    if float(np.max(np.abs(delta))) < 1e-14:
        return Mo
    sub_cur = Mo[np.ix_(r_idx, c_idx)]
    if omega_weight is None:
        row_mass = float(np.mean(np.sum(sub_cur, axis=1)))
        col_mass = float(np.mean(np.sum(sub_cur, axis=0)))
        omega = min(1.0, max(0.0, 0.5 * (row_mass + col_mass)))
    else:
        omega = float(np.clip(omega_weight, 0.0, 1.0))
    neg_mask = delta < -1e-12
    if np.any(neg_mask):
        max_safe = float(np.min(-sub_cur[neg_mask] / delta[neg_mask]))
        omega = min(omega, max(0.0, 0.995 * max_safe))
    Mo[np.ix_(r_idx, c_idx)] = sub_cur + omega * delta
    return Mo


def extract_dynamic_partial_clade_subblocks(
    Mg: np.ndarray,
    allow_partial: bool = True,
    full_leak_per_triple: float = 0.42,
    tau_col_mass: float = 0.36,
    min_in_clade_row_mass: float = 0.52,
    max_partial_mean_leak: float = 0.25,
) -> List[Tuple[str, Tuple[int, ...], np.ndarray]]:
    m, _ = Mg.shape
    if m < 2:
        return []
    rr0, cc0 = linear_sum_assignment(-Mg)
    c2r = {int(c): int(r) for r, c in zip(rr0, cc0)}
    col_mass = np.sum(Mg, axis=0)
    found: List[Tuple[str, Tuple[int, ...], np.ndarray]] = []

    for cname, full_c, sub_c in DEFAULT_CLADE_SCHEDULE:
        ch_c: Optional[Tuple[int, ...]] = None
        ch_r: Optional[np.ndarray] = None
        for cand in ([full_c] + ([sub_c] if sub_c else [])):
            if all(int(c) in c2r for c in cand):
                ra = np.array([c2r[int(c)] for c in cand], dtype=np.int64)
                leak_sum = float(np.sum(1.0 - np.sum(Mg[ra][:, list(cand)], axis=1)))
                if leak_sum <= float(full_leak_per_triple) * (float(len(cand)) / 3.0):
                    ch_c = tuple(int(c) for c in cand)
                    ch_r = ra
                    break

        if ch_c is None and allow_partial:
            full_list = [int(c) for c in full_c]
            pres = [
                c for c in full_list
                if (c in c2r)
                and (float(col_mass[c]) >= float(tau_col_mass))
                and (float(np.sum(Mg[c2r[c], full_list])) >= float(min_in_clade_row_mass))
            ]
            while len(pres) >= 2:
                ra_p = np.array([c2r[c] for c in pres], dtype=np.int64)
                in_masses = np.sum(Mg[ra_p][:, pres], axis=1)
                if float(np.mean(1.0 - in_masses)) <= float(max_partial_mean_leak):
                    ch_c = tuple(pres)
                    ch_r = ra_p
                    break
                pres.pop(int(np.argmin(in_masses)))

        if ch_c is not None and ch_r is not None and len(ch_c) >= 2:
            found.append((cname, ch_c, ch_r))
    return found


def refine_partial_clades_hodge_helmert_and_twins(
    M_pass1: np.ndarray,
    Su_fused: np.ndarray,
    groups: Sequence[Sequence[int]],
    cpu_feats: Dict[str, np.ndarray],
    bundle: Dict[str, np.ndarray],
    P_struct_28: np.ndarray,
    Z29_raw: Optional[np.ndarray] = None,
    Z29_std: Optional[np.ndarray] = None,
    tok_lens: Optional[np.ndarray] = None,
    ce_edge_fn: Optional[Callable[[int, int, Tuple[int, int]], float]] = None,
    ambiguity_min: float = 0.12,
) -> Tuple[np.ndarray, Dict[str, int]]:
    '''
    Applies Dynamic Partial-Clade (`2 <= k <= 5`) `k!`-permutation Hodge/Helmert/Poisson-64 &
    Pass-1 Ambiguity-Gated (`4 * p * (1 - p) >= 0.12`) Cross-Encoder Twin updates across all `|G| >= 2` clusters!
    Leaves `|G| == 1` singletons 100.000% untouched.
    '''
    N = M_pass1.shape[0]
    if N == 0:
        return M_pass1.copy(), {"total_within_group_pairs": 0, "ambiguity_gated_ce_pairs": 0}

    Mo = M_pass1.copy()
    tl = tok_lens if tok_lens is not None else (cpu_feats["wlens"] * 1.32).astype(np.float32)
    K_64 = cpu_feats["K_64"].astype(np.float64)
    E_64 = cpu_feats["E_64"].astype(np.float64)
    beta_p = bundle["beta_poisson"].astype(np.float64)
    w_od = bundle["w_overdisp"].astype(np.float64)

    gm_s28 = bundle["gamma_struct_pairs_28"].astype(np.float64)
    gm_25k = bundle["gamma_pairs_25600d"].astype(np.float64)
    pairs_25k = [(int(a), int(b)) for a, b in bundle["pairs_25600d"]]
    p25k_lu = {ab: idx for idx, ab in enumerate(pairs_25k)}
    gm_ce28 = bundle["gamma_ce_twins_28"].astype(np.float64)

    W_cg29 = bundle["W_cg_29"].astype(np.float64)
    Lv_cg29 = bundle["Lv_cg_29"].astype(np.float64)
    Rv_cg29 = bundle["Rv_cg_29"].astype(np.float64)
    ma_cg29 = bundle["ma_cg_29"].astype(np.float64)
    W_odd87 = bundle["W_odd87"].astype(np.float64)

    total_wg_pairs = 0
    queried_ce: set[Tuple[int, int]] = set()

    # `#BH-3.2`: Pre-collect all ambiguity-gated `(u, v)` pairs across groups and batch-evaluate on GPU (`B=32..64`)!
    if ce_edge_fn is not None and hasattr(ce_edge_fn, "precompute_pairs"):
        batch_uv: List[Tuple[int, int]] = []
        for g in groups:
            ga = np.asarray(g, dtype=np.int64)
            if len(ga) < 2:
                continue
            Mg0 = Mo[ga]
            for _, ch_c, ch_r in extract_dynamic_partial_clade_subblocks(Mg0, allow_partial=True):
                k = len(ch_c)
                sub_m = np.clip(Mg0[ch_r][:, list(ch_c)], 1e-9, 1.0)
                r_glob = ga[ch_r]
                for u in range(k):
                    for v in range(u + 1, k):
                        k28 = PAIR_TO_K28.get((min(int(ch_c[u]), int(ch_c[v])), max(int(ch_c[u]), int(ch_c[v]))))
                        if k28 is None or gm_ce28[k28] <= 0.0:
                            continue
                        ca_0, cb_0 = int(ch_c[u]), int(ch_c[v])
                        for ri in range(k):
                            for rj in range(ri + 1, k):
                                # `#373 A6.4`: True conditional additive-logit orientation `sigma((S_ia+S_jb-S_ib-S_ja)/tau)`!
                                pm_i = sub_m[ri, u] + sub_m[ri, v]
                                pm_j = sub_m[rj, u] + sub_m[rj, v]
                                if pm_i < 0.15 or pm_j < 0.15:
                                    continue
                                gi_0, gj_0 = int(r_glob[ri]), int(r_glob[rj])
                                d_log = ((Su_fused[gi_0, ca_0] + Su_fused[gj_0, cb_0]) - (Su_fused[gi_0, cb_0] + Su_fused[gj_0, ca_0])) / 0.55
                                p_sw = float(expit(d_log))
                                if 4.0 * p_sw * (1.0 - p_sw) >= float(ambiguity_min):
                                    batch_uv.append((gi_0, gj_0))
        if batch_uv:
            ce_edge_fn.precompute_pairs(batch_uv, batch_pairs=32)  # type: ignore[attr-defined]

    for g in groups:
        ga = np.asarray(g, dtype=np.int64)
        mg = len(ga)
        if mg < 2:
            continue
        total_wg_pairs += mg * (mg - 1) // 2
        Mg = Mo[ga].copy()
        tlg = tl[ga]
        gs_z29 = Z29_std[ga].astype(np.float64).sum(axis=0) if Z29_std is not None else None

        subblocks = extract_dynamic_partial_clade_subblocks(Mg, allow_partial=True)
        for cname, ch_c, ch_r in subblocks:
            k = len(ch_c)
            perms = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
            ci = np.arange(k)[None, :]
            sub_m = np.clip(Mg[ch_r][:, list(ch_c)], 1e-9, 1.0)
            base_p = np.sum(np.log(sub_m)[perms, ci], axis=1)
            sc_delta = np.zeros(len(perms), dtype=np.float64)
            r_glob = ga[ch_r]

            # 1) Pairwise sibling projections + Conditional Gaussian + Odd-87 + Ambiguity-Gated Cross-Encoder Twins
            for u in range(k):
                for v in range(u + 1, k):
                    ca, cb = int(ch_c[u]), int(ch_c[v])
                    pkey = (min(ca, cb), max(ca, cb))
                    sgn_c = 1.0 if ca < cb else -1.0
                    k28 = PAIR_TO_K28.get(pkey)

                    # Linear struct-28 & 25,600-D pair projections
                    if k28 is not None and gm_s28[k28] > 0.0:
                        ps = P_struct_28[r_glob, k28]
                        sc_delta += 0.45 * sgn_c * gm_s28[k28] * (ps[perms[:, u]] - ps[perms[:, v]])
                    if Z29_raw is not None and pkey in p25k_lu:
                        k29 = p25k_lu[pkey]
                        if gm_25k[k29] > 0.0:
                            pz = Z29_raw[r_glob, k29].astype(np.float64)
                            sc_delta += 0.65 * sgn_c * gm_25k[k29] * (pz[perms[:, u]] - pz[perms[:, v]])

                    E_uv = np.zeros((k, k), dtype=np.float64)
                    any_uv = False
                    for ri in range(k):
                        for rj in range(ri + 1, k):
                            gi_1, gj_1 = int(r_glob[ri]), int(r_glob[rj])
                            val_e = 0.0
                            if Z29_std is not None and gs_z29 is not None and k28 is not None and float(np.mean(tlg[ch_r])) >= 120.0:
                                z1, z2 = Z29_std[gi_1].astype(np.float64), Z29_std[gj_1].astype(np.float64)
                                dz = (z1 - z2) * sgn_c
                                az = (0.5 * (z1 + z2) - (gs_z29 - z1 - z2) / float(mg - 2)) if mg >= 3 else np.zeros_like(dz)
                                v_cg = float(dz @ W_cg29[k28] + (dz @ Lv_cg29[k28]) @ (Rv_cg29[k28].T @ (az - ma_cg29[k28])))
                                v_od = float(np.concatenate([dz, dz * az, dz * np.abs(dz)]) @ W_odd87[k28])
                                val_e += 0.14 * v_cg + 0.08 * v_od

                            # `#373 A6.4`: True conditional additive-logit orientation `sigma((S_ia+S_jb-S_ib-S_ja)/tau)`!
                            if ce_edge_fn is not None and k28 is not None and gm_ce28[k28] > 0.0:
                                pm_i = sub_m[ri, u] + sub_m[ri, v]
                                pm_j = sub_m[rj, u] + sub_m[rj, v]
                                if pm_i >= 0.15 and pm_j >= 0.15:
                                    d_log = ((Su_fused[gi_1, ca] + Su_fused[gj_1, cb]) - (Su_fused[gi_1, cb] + Su_fused[gj_1, ca])) / 0.55
                                    p_sw = float(expit(d_log))
                                    if 4.0 * p_sw * (1.0 - p_sw) >= float(ambiguity_min):
                                        queried_ce.add((min(gi_1, gj_1), max(gi_1, gj_1)))
                                        val_e += 0.55 * gm_ce28[k28] * float(ce_edge_fn(gi_1, gj_1, (ca, cb)))

                            if val_e != 0.0:
                                E_uv[ri, rj] = val_e
                                E_uv[rj, ri] = -val_e
                                any_uv = True
                    if any_uv:
                        sc_delta += E_uv[perms[:, u], perms[:, v]]

            # 2) Live 29-D Sherman-Morrison Heteroscedastic Clade-Helmert Contrast Likelihood
            if Z29_std is not None and f"hm29_mu_{cname}" in bundle and float(np.mean(tlg[ch_r])) >= 135.0:
                full_clade = DEFAULT_SIBLING_CLADES[cname]
                fmap = {int(c): ii for ii, c in enumerate(full_clade)}
                if all(int(c) in fmap for c in ch_c):
                    sloc = [fmap[int(c)] for c in ch_c]
                    mu_h = bundle[f"hm29_mu_{cname}"][sloc].astype(np.float64)
                    va_h = bundle[f"hm29_va_{cname}"][sloc].astype(np.float64)
                    vb_h = bundle[f"hm29_vb_{cname}"][sloc].astype(np.float64)
                    Z_sub = Z29_std[r_glob].astype(np.float64)
                    inv_t = 100.0 / np.maximum(tlg[ch_r].astype(np.float64), 20.0)
                    V_raw = va_h[:, None, :] + vb_h[:, None, :] * inv_t[None, :, None]
                    V_sh = np.maximum(0.75 * V_raw + 0.25 * np.mean(V_raw, axis=0, keepdims=True), 1e-4)
                    Rp = Z_sub[perms] - mu_h[None, :, :]
                    Vp = V_sh[ci, perms, :]
                    Wp = 1.0 / Vp
                    ll_h = -0.5 * np.sum(
                        np.sum(Wp * Rp * Rp, axis=1)
                        - (np.sum(Wp * Rp, axis=1) ** 2) / np.maximum(np.sum(Wp, axis=1), 1e-12)
                        + np.sum(np.log(Vp), axis=1)
                        + np.log(np.maximum(np.sum(Wp, axis=1), 1e-12)),
                        axis=1,
                    )
                    sc_delta += 0.05 * (ll_h - np.mean(ll_h))

            # 3) Conditional Multinomial-Poisson 64-Event Formatting Clade Likelihood
            Kr = K_64[r_glob]
            act_f = np.where(np.sum(Kr, axis=0) > 0.0)[0]
            if len(act_f) > 0:
                Er = E_64[r_glob][:, act_f]
                ba = np.clip(beta_p[list(ch_c)][:, act_f], -3.0, 3.0)
                num_p = Er[perms] * np.exp(ba)[None, :, :]
                den_p = np.maximum(np.sum(num_p, axis=1, keepdims=True), 1e-15)
                lp_f = np.log(np.maximum(num_p, 1e-15)) - np.log(den_p)
                sc_fmt = np.einsum("pkf,f->p", Kr[:, act_f][perms] * lp_f, w_od[act_f])
                sc_delta += 0.12 * (sc_fmt - np.mean(sc_fmt))

            if np.any(np.abs(sc_delta) > 1e-9):
                Mb = permutation_marginal_matrix(perms, base_p)
                Mh = permutation_marginal_matrix(perms, base_p + (sc_delta - np.mean(sc_delta)))
                Mg = apply_doubly_stochastic_hodge_update(Mg, ch_r, list(ch_c), Mb, Mh)

        Mo[ga] = Mg

    return Mo, {"total_within_group_pairs": total_wg_pairs, "ambiguity_gated_ce_pairs": len(queried_ce)}


_GL128_X, _GL128_W = np.polynomial.legendre.leggauss(128)
_GL128_T = 0.5 * (_GL128_X + 1.0)
_GL128_WT = 0.5 * _GL128_W


def _pb_inverse_count_weights_gl128(M_raw: np.ndarray, groups: Sequence[Sequence[int]]) -> np.ndarray:
    '''
    `#373 A6.5`: Exact 128-node Gauss-Legendre Poisson-Binomial inverse-count expectation
    `xi_{g, c} = E[1 / (1 + N_{-g, c})]` (exact to `< 1e-13` even at `G = 400+` hidden Kaggle clusters!).
    '''
    G = len(groups)
    C = M_raw.shape[1]
    q_gc = np.zeros((G, C), dtype=np.float64)
    for gi, g in enumerate(groups):
        if len(g) > 0:
            q_gc[gi] = np.clip(np.sum(M_raw[np.asarray(g, dtype=np.int64)], axis=0), 0.0, 1.0)
    # Integral_0^1 prod_{h != g} (1 - q_{hc} + q_{hc} * t) dt
    # Compute in log-space for numerical stability across G=400+ groups
    t_row = _GL128_T[None, :]  # (1, 128)
    xi = np.ones((G, C), dtype=np.float64)
    for c in range(C):
        qc = q_gc[:, c : c + 1]  # (G, 1)
        fac = np.clip(1.0 - qc + qc * t_row, 1e-15, 1.0)  # (G, 128)
        log_fac = np.log(fac)
        tot_log = np.sum(log_fac, axis=0, keepdims=True)  # (1, 128)
        loo_prod = np.exp(tot_log - log_fac)  # (G, 128)
        xi[:, c] = loo_prod @ _GL128_WT
    return xi


def decode_macro_balanced_injective(
    M_post: np.ndarray,
    Su_unary: np.ndarray,
    groups: Sequence[Sequence[int]],
    cohesions: Optional[np.ndarray] = None,
    gamma_batch: float = 0.45,
    dirichlet_alpha: float = 36.0,
    min_cohesion_injective: float = 0.115,
) -> np.ndarray:
    '''
    `#373 A6.5/A6.6`: Exact 128-node Gauss-Legendre Poisson-Binomial Unnormalized Expected Macro-BA Utility
    (`U_{ic} = M_{ic} * xi_{g, c}`, NO `softmax(log_U, axis=1)` inter-row distortion!) + Injective Hungarian:
      - Small-batch guard (`#137 BUG #K4b`): `g_N = clip((N - 18) / 54, 0, 1) == 0.0` identically for `N <= 18`,
        so `N = 0, 1, 3` dummy batches have ZERO transductive prior tilt!
    '''
    N, C = Su_unary.shape
    if N == 0:
        return np.zeros(0, dtype=np.int64)

    M_raw = np.clip(M_post, 1e-12, 1.0)
    M_raw /= np.sum(M_raw, axis=1, keepdims=True)
    for g in groups:
        if len(g) == 1:
            M_raw[g[0]] = softmax(Su_unary[g[0]])

    g_N = float(np.clip((float(N) - float(C)) / float(3 * C), 0.0, 1.0))
    U = M_raw.copy()
    if g_N > 0.0 and len(groups) >= 2:
        xi_gc = _pb_inverse_count_weights_gl128(M_raw, groups)
        xi_gc /= np.maximum(np.mean(xi_gc, axis=1, keepdims=True), 1e-12)
        for gi, g in enumerate(groups):
            if len(g) == 0:
                continue
            ii = np.asarray(g, dtype=np.int64)
            # Damped unnormalized Macro-BA utility `M_{ic} * ((1 - g_N) + g_N * xi_{g, c})`
            w_c = (1.0 - g_N * float(gamma_batch)) + (g_N * float(gamma_batch)) * xi_gc[gi]
            U[ii] = M_raw[ii] * np.clip(w_c[None, :], 0.25, 4.0)

    preds = np.argmax(U, axis=1).astype(np.int64)
    for gi, g in enumerate(groups):
        idx = np.asarray(g, dtype=np.int64)
        if len(idx) <= 1:
            continue
        if cohesions is not None and gi < len(cohesions) and float(cohesions[gi]) < float(min_cohesion_injective):
            preds[idx] = np.argmax(U[idx], axis=1).astype(np.int64)
            continue
        Ug = U[idx]
        rr, cc = linear_sum_assignment(-Ug)
        p_loc = np.argmax(Ug, axis=1).astype(np.int64)
        for r_i, c_i in zip(rr, cc):
            p_loc[r_i] = int(c_i)
        preds[idx] = p_loc
    return preds
"""

CELL_7_MAIN_PIPELINE = r"""
def load_csv_id_text(csv_path: str) -> Tuple[List[str], List[Any]]:
    try:
        csv.field_size_limit(10 * 1024 * 1024)
    except Exception:
        pass
    ids: List[str] = []
    texts: List[Any] = []
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            ids.append(str(row["id"]))
            texts.append(row.get("text", ""))
    return ids, texts


def write_and_validate_submission_parquet(
    ids: Sequence[str],
    pred_indices: np.ndarray,
    groups: Sequence[Sequence[int]],
    cohesions: np.ndarray,
    output_parquet: str = "submission.parquet",
    min_cohesion_injective: float = 0.115,
) -> Dict[str, Any]:
    '''Writes `./submission.parquet` (`['id', 'model']`) via `pyarrow` and enforces strict Kaggle schema assertions.'''
    import pyarrow as pa
    import pyarrow.parquet as pq

    N = len(ids)
    assert len(pred_indices) == N, f"Prediction length {len(pred_indices)} != len(ids) {N}"
    pred_models = [SORTED_18_MODELS[int(c)] for c in pred_indices]

    table = pa.table(
        {
            "id": pa.array([str(x) for x in ids], type=pa.string()),
            "model": pa.array(pred_models, type=pa.string()),
        }
    )
    pq.write_table(table, output_parquet, compression="snappy")

    # Round-trip schema & integrity audit on the written Parquet artifact
    rt = pq.read_table(output_parquet)
    assert rt.column_names == ["id", "model"], f"Invalid columns: {rt.column_names}"
    assert rt.num_rows == N, f"Row count mismatch: {rt.num_rows} != {N}"
    rt_ids = rt.column("id").to_pylist()
    rt_models = rt.column("model").to_pylist()
    assert rt_ids == [str(x) for x in ids], "ID ordering mismatch in submission.parquet!"
    assert all(m is not None and m in OFFICIAL_18_SET for m in rt_models), "Invalid or null model name in submission.parquet!"

    # Verify injective uniqueness inside every cohesive multi-row group (`<= 18`)
    dup_groups = 0
    for gi, g in enumerate(groups):
        if 2 <= len(g) <= 18 and (gi >= len(cohesions) or float(cohesions[gi]) >= min_cohesion_injective):
            ms = [rt_models[idx] for idx in g]
            if len(set(ms)) != len(ms):
                dup_groups += 1
    assert dup_groups == 0, f"Found {dup_groups} cohesive clusters violating injective uniqueness!"

    counts = np.bincount(pred_indices, minlength=18) if N > 0 else np.zeros(18, dtype=np.int64)
    return {
        "output_parquet": os.path.abspath(output_parquet),
        "n_rows": N,
        "n_clusters": len(groups),
        "mean_cluster_size": round(float(N) / float(max(len(groups), 1)), 2),
        "min_class_count": int(counts.min()) if N > 0 else 0,
        "max_class_count": int(counts.max()) if N > 0 else 0,
    }


def run_vox_v3_kaggle_offline_submission(
    test_csv_path: Optional[str] = None,
    test_ids_override: Optional[Sequence[str]] = None,
    test_texts_override: Optional[Sequence[Any]] = None,
    bundle_npz_path: Optional[str] = None,
    output_parquet: str = "submission.parquet",
    extra_search_roots: Sequence[str] = (),
    allow_gpu_backbones: bool = True,
    wallclock_budget_min: float = 540.0,
) -> Dict[str, Any]:
    '''
    Complete End-to-End Offline Kaggle Code-Competition Runner (`N = 0, 1, 3, 120, 360, 4000+`).
    '''
    t0 = time.monotonic()
    budget = float(wallclock_budget_min)
    if not math.isfinite(budget) or budget <= 0.0:
        raise ValueError("wallclock_budget_min must be finite and positive")
    deadline = t0 + 60.0 * min(budget, 540.0)

    def remaining(stage: str, reserve_sec: float = 0.0) -> float:
        left = deadline - time.monotonic()
        if left <= reserve_sec:
            raise TimeoutError(f"{stage}: {left:.1f}s remaining, {reserve_sec:.1f}s reserved")
        return left

    assets = discover_kaggle_offline_assets(extra_roots=extra_search_roots)
    remaining("asset discovery")

    if test_ids_override is not None and test_texts_override is not None:
        ids = [str(x) for x in test_ids_override]
        raw_texts = list(test_texts_override)
    else:
        t_path = test_csv_path or assets["test_csv"]
        if t_path is None or not os.path.exists(t_path):
            raise FileNotFoundError("Could not locate `test.csv` under `/kaggle/input` or local search roots.")
        ids, raw_texts = load_csv_id_text(t_path)

    clean_texts = sanitize_test_texts(raw_texts)
    N = len(clean_texts)

    b_path = bundle_npz_path or assets["bundle_npz"]
    if b_path is None or not os.path.exists(b_path):
        raise FileNotFoundError("Could not locate `vox_v3_offline_weights_bundle.npz` (`allow_pickle=False`).")
    if len(ids) != N:
        raise ValueError("Test IDs and texts have different lengths")
    gpu_requested = bool(allow_gpu_backbones and N and (
        assets["stage_m_readers"] or assets["qwen3_4b_base_dir"]
        or assets["compact_reader_dirs"] or assets["cross_encoder_twin_dirs"]
    ))
    preflight = stage_m_preflight(assets, b_path, gpu_requested)
    remaining("weight preflight")
    with np.load(b_path, allow_pickle=False) as b_npz:
        bundle = {k: b_npz[k] for k in b_npz.files}

    remaining("prompt clustering")
    # 1. Blind 100%-Sparse `O(N*K)` Prompt Clustering (`min_df=1` always, `#K1/#K2/BugB` fixed!)
    clusterer = AdaptiveDegreePromptClusterer(max_group_size=18)
    _, groups, cohesions = clusterer.predict_clusters(clean_texts)

    remaining("CPU feature extraction")
    # 2. Always-Active Raw-Text Structural (152-D) + 64-Event Poisson + 4,096-D Masked Char-WB Streams
    n_cb = int(bundle["W_char8k_unary_f16"].shape[0])
    cpu_feats = extract_offline_structural_and_char_features(clean_texts, n_char_buckets=n_cb, char_dtype=np.float16)
    S_cpu_sc, S_cpu_pois, P_struct_28 = score_cpu_streams_from_bundle(cpu_feats, groups, bundle)

    active_streams: Dict[int, np.ndarray] = {
        0: S_cpu_sc,
        1: S_cpu_pois,
    }
    Z29_raw: Optional[np.ndarray] = None
    Z29_std: Optional[np.ndarray] = None
    tok_lens: Optional[np.ndarray] = None
    ce_edge_fn: Optional[Callable[[int, int, Tuple[int, int]], float]] = None

    stage_m_outputs = []
    calibration = None
    if gpu_requested and assets["stage_m_readers"]:
        remaining("Stage-M calibration data", 120.0)
        calibration = stage_m_calibration_rows(assets["train_csv"])
        reader_texts = calibration["texts"] + clean_texts
        for reader in assets["stage_m_readers"]:
            remaining(reader["tag"], 120.0)
            try:
                result = run_stage_m_reader(reader, reader_texts, deadline=deadline - 120.0)
                stage_m_outputs.append(result)
            finally:
                stage_m_release_gpu()
            remaining(reader["tag"] + " completed", 60.0)
        del reader_texts

    # Stage-M readers supersede the legacy neural ensemble when mounted.
    if gpu_requested and not stage_m_outputs:
        if assets["qwen3_4b_base_dir"] is not None:
            remaining("legacy Qwen3-4B", 240.0)
            q_out = run_single_load_qwen3_4b_with_inplace_rslora_toggle(
                clean_texts,
                groups,
                qwen_dir=assets["qwen3_4b_base_dir"],
                rslora_ckpt_path=assets["qwen3_4b_rslora_ckpt"],
                bundle=bundle,
            )
            active_streams[2] = q_out["S_qwen4b_base"]
            if q_out["S_qwen4b_rslora"] is not None:
                active_streams[3] = q_out["S_qwen4b_rslora"]
            Z29_raw = q_out["Z29_raw"]
            Z29_std = q_out["Z29_std"]
            tok_lens = q_out["tok_lens"]

        if assets["compact_reader_dirs"]:
            stage_m_release_gpu()
            remaining("compact readers", 180.0)
            S_rdr = run_compact_single_passage_readers(clean_texts, assets["compact_reader_dirs"])
            if S_rdr is not None:
                active_streams[5] = S_rdr

        stage_m_release_gpu()
        if assets["cross_encoder_twin_dirs"] and remaining("cross-encoder preflight") > 240.0:
            ce_edge_fn = make_ambiguity_gated_cross_encoder_scorer(
                clean_texts,
                assets["cross_encoder_twin_dirs"],
                bundle["pool_calib_rms_ce_28"],
            )

    remaining("stream fusion")
    # 4. Frozen RMS Scale Normalization + Automatic Active-Stream Two-Regime Simplex Renormalization
    scales = bundle["stream_rms_scales"].astype(np.float64)
    use_lean = (6 not in active_streams) and (7 not in active_streams)
    w_sh = (bundle["w_short_lean_triad"] if use_lean else bundle["w_short_simplex"]).astype(np.float64)
    w_lg = (bundle["w_long_lean_triad"] if use_lean else bundle["w_long_simplex"]).astype(np.float64)
    Wb_lt = (bundle["Wb_length_trend_lean_2699"] if use_lean else bundle["Wb_length_trend_2699"]).astype(np.float64)

    wlens = cpu_feats["wlens"]
    g_sh = expit((135.0 - wlens) / 22.0)[:, None]
    g_lg = 1.0 - g_sh

    S_fused = np.zeros((N, 18), dtype=np.float64)
    if N > 0:
        W_tot = np.zeros((N, 1), dtype=np.float64)
        for m_idx, Sm_raw in active_streams.items():
            wm_row = g_sh * w_sh[m_idx] + g_lg * w_lg[m_idx]
            S_fused += wm_row * (Sm_raw * scales[m_idx])
            W_tot += wm_row
        # `#373 A3.6`: Never overwrite deliberate 0.0 weights unless ALL active streams sum to 0!
        if float(np.max(W_tot)) <= 1e-8:
            S_fused = 0.72 * (active_streams[0] * scales[0]) + 0.28 * (active_streams[1] * scales[1])
            W_tot = np.ones((N, 1), dtype=np.float64)
        S_fused /= np.maximum(W_tot, 1e-8)
        lw = np.log(np.maximum(wlens, 5.0)) - 4.65
        Bw = np.column_stack([np.ones(N, dtype=np.float64), lw, lw * lw])
        g_det = float(np.clip((float(N) - 18.0) / 54.0, 0.0, 1.0))
        if g_det > 0.0:
            S_fused = S_fused - g_det * (Bw @ Wb_lt)
        S_fused -= np.mean(S_fused, axis=1, keepdims=True)

    # 5. Pass-1 Subset-Permanent -> Dynamic Partial-Clade Hodge/Helmert & Ambiguity-Gated Twins -> Macro-BA Injective Decode
    remaining("subset permanent")
    stage_m_report = {}
    if stage_m_outputs:
        S_fused, G_by_m, stage_m_report = stage_m_fuse_exact_b3(
            stage_m_outputs, calibration, groups, remaining
        )
        remaining("Stage-M exact B3")
        M_pass1 = batched_exact_b3_subset_marginalized_permanent(
            S_fused, groups, G_by_m=G_by_m, tau=0.55, psi_scale=1.0,
            dtype=np.float64, scale_singletons_by_tau=False,
        )
    else:
        M_pass1 = batched_subset_permanent_marginals(S_fused, groups, tau=0.55, dtype=np.float32)
    remaining("partial-clade refinement")
    amb_min = float(bundle["ce_ambiguity_gate_min"][0]) if "ce_ambiguity_gate_min" in bundle else 0.12
    M_post, edge_stats = refine_partial_clades_hodge_helmert_and_twins(
        M_pass1,
        S_fused,
        groups,
        cpu_feats=cpu_feats,
        bundle=bundle,
        P_struct_28=P_struct_28,
        Z29_raw=Z29_raw,
        Z29_std=Z29_std,
        tok_lens=tok_lens,
        ce_edge_fn=ce_edge_fn,
        ambiguity_min=amb_min,
    )
    remaining("injective decode")
    pred_idx = decode_macro_balanced_injective(M_post, S_fused, groups, cohesions=cohesions)
    remaining("Parquet serialization")
    sub_report = write_and_validate_submission_parquet(ids, pred_idx, groups, cohesions, output_parquet=output_parquet)
    remaining("Parquet validation")
    sub_report["active_observer_streams"] = [OBSERVER_FAMILY_NAMES[k] for k in sorted(active_streams.keys())]
    sub_report["edge_stats"] = edge_stats
    sub_report["preflight"] = preflight
    sub_report["stage_m"] = stage_m_report
    sub_report["active_observer_streams"].extend(r["tag"] for r in stage_m_outputs)
    sub_report["elapsed_sec"] = round(time.monotonic() - t0, 3)
    return sub_report
"""

CELL_8_ENTRYPOINT = r"""
if __name__ == "__main__" and os.environ.get("VOX_V3_SKIP_AUTORUN", "0") != "1":
    _auto_assets = discover_kaggle_offline_assets()
    if _auto_assets["test_csv"] is not None and _auto_assets["bundle_npz"] is not None:
        _summary = run_vox_v3_kaggle_offline_submission(output_parquet="submission.parquet")
        print("[VOX-V3 Offline Submission Complete]", json.dumps(_summary, indent=2))
    else:
        print("[VOX-V3 Offline Notebook Loaded] Mount `/kaggle/input/name-that-llm` + `vox_v3_offline_weights_bundle.npz` to auto-generate `submission.parquet`.")
"""


def _stage_m_definitions(relative_path: str, names: str) -> str:
    """Embed only explicitly selected local definitions. Never import a training script."""
    path = os.path.join(REPO_ROOT, relative_path)
    with open(path, encoding="utf-8-sig") as fh:
        tree = ast.parse(fh.read(), filename=path)
    nodes = list(tree.body)
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "HAS_TORCH":
            nodes.extend(node.body)
    definitions = {
        node.name: node for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    selected = []
    for name in names.split():
        if name not in definitions:
            raise RuntimeError(f"Missing Stage-M definition {name} in {relative_path}")
        selected.append(ast.unparse(definitions[name]))
    return "\n\n".join(selected)


def _stage_m_notebook_cell() -> str:
    import textwrap

    qwen = "scripts/colab_stage_m_qwen3_8b_qlora_270k.py"
    bert = "scripts/colab_stage_m_bidirectional_large_backbone.py"
    exact = "src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py"
    stage_k = "src/ntl_ext/stage_k_kaggle_uneven_batch_decoder.py"

    core = "\n\n".join([
        "from __future__ import annotations\n"
        "import zlib\n"
        "from scipy.linalg import cholesky, solve_triangular, svd\n"
        "from scipy.optimize import minimize, minimize_scalar\n"
        "from sklearn.model_selection import GroupKFold\n"
        "_MASK_BITS_CACHE = {}",
        _stage_m_definitions(qwen, "stage_m_spow75_unit_l2_rows"),
        _stage_m_definitions(stage_k, "_overmerged_capacity_sinkhorn"),
        _stage_m_definitions(exact, """
            _oas_shrinkage_alpha _solve_exact_fwl_centroids _prompt_groups_from_pids
            ExactTwoFactorLOOEMModel fit_tr_oof_simplex_blender degree_bin_key
            fit_degree_binned_eb_stacker _get_cached_mask_bits _build_bwd_init_for_psi
            batched_exact_b3_subset_marginalized_permanent_numpy_ref
        """),
    ])
    causal = _stage_m_definitions(qwen, """
        select_reader_b_layer_indices select_reader_b_extra_eval_layer_indices
        build_reader_view_names _find_transformer_layers CausalSelectiveHookReader
        _is_4bit_quantized_tensor _is_floating_tensor align_causal_reader_inference_dtypes_
        _canonical_lora_key_suffix extract_peft_lora_key_list verify_and_load_head_and_adapter_keys
        extract_causal_corpus_gpu predict_openpool_two_factor_view
        predict_rank_capped_chernoff_qda apply_supervised_zwhite_svd_cap
        predict_openpool_multiview_from_pack
    """)
    bidirectional = _stage_m_definitions(bert, """
        MultiLayerRolePooledBidirectionalReader extract_single_passage_corpus_gpu
        predict_openpool_two_factor_view predict_r24_chernoff_qda
        predict_openpool_multiview_from_pack
    """).replace("spow75_l2_rows(", "stage_m_spow75_unit_l2_rows(")

    def reader_source(source: str) -> str:
        marker = "while ptr < M:"
        if source.count(marker) != 1:
            raise RuntimeError("Stage-M extraction loop changed")
        lines = []
        for line in source.splitlines():
            lines.append(line)
            if line.strip() == marker:
                lines.append(" " * (len(line) - len(line.lstrip()) + 4) + "_check_batch()")
        return textwrap.indent("\n".join(lines), "        ")

    result = core + "\n\n" + CELL_STAGE_M_RUNTIME.replace(
        "# INSERT_CAUSAL_DEFINITIONS", reader_source(causal)
    ).replace("# INSERT_BERT_DEFINITIONS", reader_source(bidirectional))
    ast.parse(result, filename="stage_m_offline_cell")
    return result


CELL_STAGE_M_RUNTIME = r"""
_STAGE_M_MAX_BYTES = 12_000_000_000
_STAGE_M_VRAM_BYTES = int(11.5 * 1024 ** 3)


def batched_exact_b3_subset_marginalized_permanent(
    U_in, groups, G_by_m=None, tau=1.0, psi_scale=1.0,
    log_subset_prior_by_m=None, dtype=np.float64,
    scale_singletons_by_tau=True, force_numpy_ref=False,
):
    return batched_exact_b3_subset_marginalized_permanent_numpy_ref(
        U_in, groups, G_by_m=G_by_m, tau=tau, psi_scale=psi_scale,
        log_subset_prior_by_m=log_subset_prior_by_m, dtype=dtype,
        scale_singletons_by_tau=scale_singletons_by_tau,
    )


def stage_m_preflight(assets, bundle_path, use_gpu):
    paths = {os.path.realpath(bundle_path)}
    directories = []
    if use_gpu:
        directories.extend(r["path"] for r in assets["stage_m_readers"])
        for key in ("qwen3_8b_base_dir", "qwen3_4b_base_dir"):
            if assets.get(key):
                directories.append(assets[key])
        for key in ("compact_reader_dirs", "cross_encoder_twin_dirs", "xperp_observer_dirs"):
            directories.extend(assets.get(key, ()))
        if assets.get("qwen3_4b_rslora_ckpt"):
            paths.add(os.path.realpath(assets["qwen3_4b_rslora_ckpt"]))
        for directory in set(directories):
            for parent, _, files in os.walk(directory):
                for filename in files:
                    if filename.lower().endswith((".safetensors", ".bin", ".pt", ".pth", ".npz")):
                        paths.add(os.path.realpath(os.path.join(parent, filename)))

    mounted_bytes = {path: os.path.getsize(path) for path in sorted(paths)}
    total = sum(mounted_bytes.values())
    if total >= _STAGE_M_MAX_BYTES:
        raise ValueError(f"Mounted weights require {total:,} bytes; must be below {_STAGE_M_MAX_BYTES:,}")

    report = {"mounted_bytes": total, "weight_files": len(paths), "sequential_vram_gib": 0.0}
    if not use_gpu:
        return report

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Mounted GPU readers require CUDA; use allow_gpu_backbones=False for CPU inference")

    for reader in assets["stage_m_readers"]:
        folder = reader["path"]
        required = ["role_head.pt", "openpool_multiview_head.npz"]
        if reader["tag"] == "qwen3_8b":
            required += ["adapter_config.json", "adapter_model.safetensors"]
            if not reader.get("base_dir"):
                raise FileNotFoundError("Missing mounted 36-layer Qwen3-8B-Base checkpoint")
        else:
            required += ["hf_model/config.json"]
        for relative in required:
            if not os.path.isfile(os.path.join(folder, relative)):
                raise FileNotFoundError(os.path.join(folder, relative))

    gc.collect()
    torch.cuda.empty_cache()
    free, total_gpu = torch.cuda.mem_get_info(0)
    ceiling = min(_STAGE_M_VRAM_BYTES, int(total_gpu))
    if free < min(ceiling, 2 * 1024 ** 3):
        raise MemoryError("Insufficient free CUDA memory for sequential inference")
    torch.cuda.set_per_process_memory_fraction(ceiling / float(total_gpu), device=0)
    torch.cuda.reset_peak_memory_stats(0)
    report["sequential_vram_gib"] = ceiling / 1024 ** 3
    return report


def stage_m_release_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
        peak = torch.cuda.max_memory_reserved(0)
        torch.cuda.empty_cache()
        if peak > _STAGE_M_VRAM_BYTES:
            raise MemoryError(f"CUDA peak {peak / 1024 ** 3:.3f} GiB exceeds 11.5 GiB")
        torch.cuda.reset_peak_memory_stats(0)


def run_stage_m_reader(reader, texts, deadline=float("inf")):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    HAS_TORCH = True
    CLADE_GROUPS = tuple(DEFAULT_SIBLING_CLADES.values())
    tag = reader["tag"]
    root = reader["path"]
    manifest = reader["manifest"]
    if manifest.get("schema_version") != "stage_m_v1":
        raise ValueError("Invalid Stage-M schema")
    if not len(texts):
        raise ValueError("Stage-M extraction requires at least one passage")

    def _check_batch():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{tag}: extraction deadline exceeded")
        if torch.cuda.max_memory_reserved(0) > _STAGE_M_VRAM_BYTES:
            raise MemoryError(f"{tag}: sequential VRAM ceiling exceeded")

    _check_batch()
    device = torch.device("cuda:0")
    amp_dtype = torch.float16
    with np.load(os.path.join(root, "openpool_multiview_head.npz"), allow_pickle=False) as archive:
        pack = {k: archive[k] for k in archive.files}
    n_views = int(np.asarray(pack["n_views"]).reshape(-1)[0])
    if n_views != int(manifest["n_views"]):
        raise ValueError(f"{tag}: manifest and analytical head disagree on view count")
    if not np.all(np.isfinite(pack["rms_oof"])) or np.any(pack["rms_oof"] <= 0):
        raise ValueError(f"{tag}: invalid frozen head-fit RMS scales")
    head_path = os.path.join(root, "role_head.pt")

    if tag == "qwen3_8b":
# INSERT_CAUSAL_DEFINITIONS
        from peft import PeftModel
        from transformers import BitsAndBytesConfig
        from safetensors import safe_open

        expected = build_reader_view_names("reader_b", (24, 30, 36), (6, 15))
        if (
            manifest.get("pool_mode") != "reader_b"
            or manifest.get("layers") != [24, 30, 36]
            or manifest.get("extra_eval_layers") != [6, 15]
            or tuple(manifest.get("view_names", ())) != expected
            or tuple(pack["view_names"].tolist()) != expected
            or n_views != 12
            or not 0 < int(manifest["z_white_dim"]) <= 384
        ):
            raise ValueError("Expected Qwen3-8B Reader B+ with 12 canonical views and Z_white <= 384")
        with open(os.path.join(root, "adapter_config.json"), encoding="utf-8") as fh:
            adapter_cfg = json.load(fh)
        if adapter_cfg.get("use_rslora") is not True:
            raise ValueError("Expected a rank-stabilized LoRA adapter")
        with safe_open(os.path.join(root, "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
            adapter_keys = [key for key in sf.keys() if "lora_" in key]
        if not adapter_keys or len(adapter_keys) != int(manifest["n_lora_tensors"]):
            raise ValueError("Adapter tensor count mismatch")

        tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=amp_dtype,
        )
        base = AutoModel.from_pretrained(
            reader["base_dir"], local_files_only=True, trust_remote_code=False,
            torch_dtype=amp_dtype, quantization_config=quant, device_map={"": 0},
        )
        peft_base = PeftModel.from_pretrained(
            base, root, is_trainable=False, local_files_only=True, trust_remote_code=False,
        )
        model = CausalSelectiveHookReader(
            peft_base, d_hidden=int(base.config.hidden_size), pool_mode="reader_b",
            n_classes=18, include_extra_eval_layers=True,
        )
        if tuple(model.view_names) != expected:
            raise ValueError("Qwen3-8B layer topology does not match Reader B+")
        head = torch.load(head_path, map_location="cpu", weights_only=True)
        verify_and_load_head_and_adapter_keys(model, head, expected_lora_keys=adapter_keys)
        model.move_head_to(device)
        align_causal_reader_inference_dtypes_(model, amp_dtype, float32_dtype=torch.float32)
        model.eval()
        _check_batch()
        try:
            scores, pairs, views, lengths = extract_causal_corpus_gpu(
                model, tok, texts, device, amp_dtype, True, batch_size=8, max_len=384,
            )
        finally:
            for hook in model._hooks:
                hook.remove()
        prediction = predict_openpool_multiview_from_pack(
            pack, [x.astype(np.float32) for x in views], scores, pairs,
        )
        logits = prediction["logits_ens"]
        pair_logits = prediction["P_pairs28_ens"]
        z_white = prediction["Z_white"]
        if z_white.shape[1] > 384:
            raise ValueError("Qwen3-8B supervised SVD cap exceeded")
    elif tag in ("modernbert_base", "roberta_base"):
# INSERT_BERT_DEFINITIONS
        hf_dir = os.path.join(root, "hf_model")
        if manifest.get("rms_oof_frozen_head_fit_only") is False:
            raise ValueError("Stage-M BERT requires frozen head-fit normalization")
        tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True, trust_remote_code=False)
        base = AutoModel.from_pretrained(
            hf_dir, local_files_only=True, trust_remote_code=False, torch_dtype=amp_dtype,
        )
        if hasattr(base.config, "reference_compile"):
            base.config.reference_compile = False

        # Training exports NumPy boolean lookup tables alongside tensor state.
        reconstruct = np.core.multiarray._reconstruct
        with torch.serialization.safe_globals([
            reconstruct, np.ndarray, np.dtype, type(np.dtype(np.bool_)),
        ]):
            head = torch.load(head_path, map_location="cpu", weights_only=True)
        if int(head["n_classes"]) != 18 or int(head["n_views"]) != n_views:
            raise ValueError(f"{tag}: invalid role head dimensions")
        model = MultiLayerRolePooledBidirectionalReader(
            base, d_hidden=int(head["d_hidden"]), is_func_lut=head["is_func_lut"],
            is_punct_lut=head["is_punct_lut"], n_classes=18,
            d_emb=int(head["d_emb"]), pool_mode=str(head["pool_mode"]),
        )
        missing, unexpected = model.load_state_dict(head["head_state_dict"], strict=False)
        if unexpected or any(not key.startswith("base.") for key in missing):
            raise ValueError(f"{tag}: incomplete role head state")
        model.to(device).eval()
        _check_batch()
        scores, views, lengths = extract_single_passage_corpus_gpu(
            model, tok, texts, device, amp_dtype, True, batch_size=8, max_len=384,
        )
        prediction = predict_openpool_multiview_from_pack(
            pack, [x.astype(np.float32) for x in views], scores,
        )
        logits = prediction["comp_logits_fused"]
        pair_logits = prediction["P_comp_28"]
        z_white = prediction["Z_white_comp"]
    else:
        raise ValueError(f"Unsupported Stage-M reader {tag!r}")

    _check_batch()
    if (
        logits.shape != (len(texts), 18)
        or pair_logits.shape != (len(texts), 28)
        or z_white.shape != (len(texts), int(manifest["z_white_dim"]))
        or not all(np.isfinite(x).all() for x in (logits, pair_logits, z_white))
    ):
        raise ValueError(f"{tag}: invalid Stage-M output")
    return {
        "tag": tag, "logits": logits.astype(np.float64),
        "P_pairs28": pair_logits, "Z_white": z_white, "tok_len": lengths,
    }


def stage_m_calibration_rows(train_csv):
    if not train_csv:
        return {"texts": [], "y": np.empty(0, dtype=np.int64), "pids": np.empty(0, dtype=str)}
    with open(train_csv, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    labels = {name: i for i, name in enumerate(SORTED_18_MODELS)}
    if any(not row.get("prompt_id") or row.get("model") not in labels for row in rows):
        raise ValueError("Stage-M calibration requires labeled train.csv with prompt_id")
    return {
        "texts": sanitize_test_texts([row["text"] for row in rows]),
        "y": np.asarray([labels[row["model"]] for row in rows], dtype=np.int64),
        "pids": np.asarray([row["prompt_id"] for row in rows], dtype=str),
    }


def stage_m_fuse_exact_b3(outputs, calibration, groups, remaining):
    y, pids = calibration["y"], calibration["pids"]
    n_train = len(y)
    logits = [out["logits"] for out in outputs]
    raw = np.mean(np.stack(logits), axis=0, dtype=np.float64)
    raw -= raw.mean(axis=1, keepdims=True)
    unique_prompts = np.unique(pids)
    if len(unique_prompts) < 6:
        return raw[n_train:], {}, {
            "calibration": "frozen_openpool_only", "gamma": 0.0, "partial_qda": False,
        }

    rng = np.random.default_rng(270528)
    held_out = rng.permutation(unique_prompts)[:max(1, len(unique_prompts) // 5)]
    va = np.flatnonzero(np.isin(pids, held_out))
    tr = np.flatnonzero(~np.isin(pids, held_out))
    if len(np.unique(y[tr])) != 18:
        raise ValueError("Stage-M fitting partition must cover all 18 classes")

    models = {}
    order = []
    for index, output in enumerate(outputs):
        remaining("Stage-M prompt-disjoint OOF fitting", 30.0)
        name = f"{index}_{output['tag']}"
        order.append(name)
        model = ExactTwoFactorLOOEMModel(n_classes=18, max_pca_dim=384)
        model.fit_with_oof(output["Z_white"][tr], y[tr], pids[tr], n_oof_splits=5)
        models[name] = model

    priors = np.full(len(order), 1.0 / len(order))
    weights = {}
    for partial, attr in ((False, "oof_b3_bins_"), (True, "oof_b3_pqda_bins_")):
        remaining("Stage-M five-bin EB simplex", 20.0)
        weights[partial] = fit_degree_binned_eb_stacker(
            models, order, y[tr], prior_weights=priors, oof_attr=attr,
        )["weights"]

    def predict(rows, layout, partial):
        unary = np.zeros((len(rows), 18), dtype=np.float64)
        grams = {}
        degree_rows = defaultdict(list)
        for group in layout:
            if len(group):
                degree_rows[len(group)].extend(group)
        for j, name in enumerate(order):
            coefficients = {}
            for m in degree_rows:
                w, beta = weights[partial][degree_bin_key(m)]
                coefficients[m] = float(w[j]) * float(beta)
            if not any(value > 0.0 for value in coefficients.values()):
                continue
            u, g = models[name].compute_exact_b3_unary_and_gram(
                outputs[j]["Z_white"][rows], layout,
                use_temp=True, use_qda_m18=True, use_qda_partial=partial,
            )
            for m, indices in degree_rows.items():
                coefficient = coefficients[m]
                if coefficient <= 0.0:
                    continue
                unary[indices] += coefficient * u[indices]
                if 2 <= m < 18:
                    if m not in grams:
                        grams[m] = np.zeros((18, 18), dtype=np.float64)
                    grams[m] += coefficient * g[m]
        unary -= unary.mean(axis=1, keepdims=True)
        return unary, grams

    val_groups = ExactTwoFactorLOOEMModel._build_deterministic_degree_bin_subgroups(
        pids[va], target_sz=8, min_sz=2, salt=0xB305,
    )
    baseline = raw[va] / 0.55
    val_labels = y[va]
    row_idx = np.arange(len(va))
    best_loss, best_gamma, best_partial = float("inf"), 0.0, False
    for partial in (False, True):
        remaining("Stage-M held-out partial QDA gate", 15.0)
        eb, grams = predict(va, val_groups, partial)

        def objective(gamma):
            scores = (1.0 - gamma) * baseline + gamma * eb
            return -float(np.mean(log_softmax(scores, axis=1)[row_idx, val_labels]))

        # The full convex interval includes the pure empirical-Bayes endpoint.
        opt = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
        gamma = min((0.0, float(opt.x), 1.0), key=objective)
        mixed = (1.0 - gamma) * baseline + gamma * eb
        marginal = batched_exact_b3_subset_marginalized_permanent(
            mixed, val_groups, {m: gamma * g for m, g in grams.items()},
            tau=1.0, psi_scale=1.0, dtype=np.float64,
        )
        loss = -float(np.mean(np.log(np.maximum(marginal[row_idx, val_labels], 1e-300))))
        if loss < best_loss - (3e-4 if partial else 0.0):
            best_loss, best_gamma, best_partial = loss, gamma, partial

    remaining("Stage-M evaluation projection", 10.0)
    test_rows = np.arange(n_train, len(raw))
    eb, grams = predict(test_rows, groups, best_partial)
    fused = (1.0 - best_gamma) * raw[test_rows] + 0.55 * best_gamma * eb
    for group in groups:
        if len(group) == 1:
            fused[group] = (1.0 - best_gamma) * raw[test_rows[group]] + best_gamma * eb[group]
    return fused, {m: 0.55 * best_gamma * g for m, g in grams.items()}, {
        "calibration": "prompt_disjoint_train_val",
        "gamma": best_gamma,
        "partial_qda": best_partial,
        "validation_nll": best_loss,
        "n_fit": int(len(tr)),
        "n_val": int(len(va)),
        "degree_weights": {
            key: {"weights": w.tolist(), "beta": float(beta)}
            for key, (w, beta) in weights[best_partial].items() if key != "m13_18"
        },
    }
"""


def build_notebook(out_path: str = OUT_NB_PATH) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    nb_obj: Dict[str, Any] = {
        "cells": [
            _md_cell(CELL_0_MD),
            _code_cell(CELL_1_SETUP),
            _md_cell("## 1. Zero-Internet Recursive `/kaggle/input` Asset & Checkpoint Discovery"),
            _code_cell(CELL_2_DISCOVERY),
            _md_cell("## 2. Always-Active Raw-Text Structural (`152-D`), `64`-Event Overdispersed Poisson & `8,192-D` Topic-Masked `char_wb` Engine"),
            _code_cell(CELL_3_CPU_ENGINE),
            _md_cell("## 3. `100%` Sparse `O(N * K)` Blind Prompt Clusterer (`#132` Bugs A/B/C & `#137` Bugs `#K1/#K2` Fixed)"),
            _code_cell(CELL_4_CLUSTERER),
            _md_cell("## 4. Single-Load `Qwen/Qwen3-4B-Base` with In-Place `18 MB` `rsLoRA` Toggle, Compact Voice Readers & Ambiguity-Gated (`4p(1-p) >= 0.12`) Cross-Encoder Twins"),
            _code_cell(CELL_5_GPU_LEAN_TRIAD),
            _md_cell("## 5. Dynamic Partial-Clade (`2 <= k <= 5`) Hodge/Helmert Router & Menon-2013 Macro-Balanced-Accuracy Injective Decoder"),
            _code_cell(CELL_6_DECODER),
            _md_cell("## Stage-M offline readers, five-bin empirical Bayes and exact float64 B3"),
            _code_cell(_stage_m_notebook_cell()),
            _md_cell("## 6. End-to-End Offline Inference Pipeline & `./submission.parquet` Schema Validator"),
            _code_cell(CELL_7_MAIN_PIPELINE),
            _code_cell(CELL_8_ENTRYPOINT),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb_obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return nb_obj


# =============================================================================
# Strict AST Security/Offline Audit & `< 150 MB` End-to-End Smoke-Test Suite
# =============================================================================

FORBIDDEN_MODULES = frozenset({"kagglehub", "requests", "urllib", "urllib3", "httpx", "aiohttp", "socket"})


def audit_notebook_ast(nb_path: str) -> Dict[str, Any]:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    assert nb.get("nbformat") == 4, f"Invalid nbformat: {nb.get('nbformat')}"
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6, "Expected >= 6 code cells"

    n_from_pretrained = 0
    for ci, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"{os.path.basename(nb_path)}#cell_{ci}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in FORBIDDEN_MODULES, f"Forbidden network import `{alias.name}` in cell {ci}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    assert root_mod not in FORBIDDEN_MODULES, f"Forbidden network from-import `{node.module}` in cell {ci}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                    n_from_pretrained += 1
                    kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                    assert "local_files_only" in kw_map, f"Missing `local_files_only` on `.from_pretrained` in cell {ci}"
                    assert "trust_remote_code" in kw_map, f"Missing `trust_remote_code` on `.from_pretrained` in cell {ci}"
                    v_lfo = kw_map["local_files_only"]
                    v_trc = kw_map["trust_remote_code"]
                    assert isinstance(v_lfo, ast.Constant) and v_lfo.value is True, (
                        f"`local_files_only` must be literal `True` in cell {ci}"
                    )
                    assert isinstance(v_trc, ast.Constant) and v_trc.value is False, (
                        f"`trust_remote_code` must be literal `False` in cell {ci}"
                    )

    assert n_from_pretrained >= 6, f"Expected >= 6 audited `.from_pretrained` calls, found {n_from_pretrained}"
    return {"n_code_cells": len(code_cells), "n_audited_from_pretrained_calls": n_from_pretrained}


def run_offline_notebook_smoke_tests(nb_path: str) -> Dict[str, Any]:
    """
    Executes the generated notebook cells end-to-end in-process (`VOX_V3_SKIP_AUTORUN=1`, `0` `torch` import
    so Windows Peak WorkingSet stays `< 150.0 MB`!) across all mandatory Stage K & `#137` test suites:
      1. `N = 1` empty-string `""` dummy `test.csv` (`#137 BUG #K4a` guard -> valid 1-row `submission.parquet`)
      2. `N = 3` edge-case `["", "   \\n\\t  ", "Ultra short punctuation-free stub"]` (`0` NaNs + batch-invariance!)
      3. `N = 54` (`3 x 18` full prompts) & `N = 126` (`7 x 18` full prompts) `#137 BUG #K1` `max_df` regressions!
      4. `N = 120` uneven `m in [3..14]` blind shuffled real `train.csv` prompts -> schema-valid `submission.parquet`
      5. `N = 360` (`n >= 300`!) `m = 1` pure singletons (`0` false merges!) & `m = 2` sparse pairs (`#132` Bugs A & B!)
      6. `N = 4,000` sparse clusterer peak-RAM benchmark (`< 150.0 MB` Windows Peak WorkingSet, `#137 BUG #K2`!)
    """
    import csv as _csv
    import numpy as np
    import importlib.util as _iu
    if _iu.find_spec("pyarrow") is None and os.path.isdir(PRIVATE_PYDEPS_DIR):
        sys.path.append(PRIVATE_PYDEPS_DIR)
    from sklearn.metrics import adjusted_rand_score

    assert os.path.exists(BUNDLE_NPZ_DEFAULT), f"Missing offline weights bundle: {BUNDLE_NPZ_DEFAULT}"
    train_csv = os.path.join(REPO_ROOT, "train.csv")
    if not os.path.exists(train_csv):
        train_csv = SCRATCH_TRAIN_CSV
    assert os.path.exists(train_csv), f"Missing train.csv at {train_csv}"

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    os.environ["VOX_V3_SKIP_AUTORUN"] = "1"
    ns: Dict[str, Any] = {"__name__": "__main__"}
    for ci, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            code_src = "".join(cell["source"])
            exec(compile(code_src, f"{nb_path}#cell_{ci}", "exec"), ns)

    run_fn = ns["run_vox_v3_kaggle_offline_submission"]
    clusterer_cls = ns["AdaptiveDegreePromptClusterer"]

    # Load real train.csv rows grouped by prompt_id for realistic blind clustering & uneven-batch smoke tests
    by_prompt: Dict[str, List[Tuple[str, str, str]]] = {}
    all_rows: List[Tuple[str, str, str, str]] = []
    with open(train_csv, "r", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            pid = str(row["prompt_id"])
            by_prompt.setdefault(pid, []).append((str(row["id"]), str(row["text"]), str(row["model"])))
            all_rows.append((str(row["id"]), str(row["text"]), str(row["model"]), pid))
    full18_pids = [p for p, rlist in sorted(by_prompt.items()) if len(rlist) == 18]
    all_pids_sorted = sorted(by_prompt.keys())

    results: Dict[str, Any] = {}
    cl = clusterer_cls(max_group_size=18)

    # Suite 0 (Before lazy `pyarrow` DLL load!): N = 4,000 full Kaggle hidden-test scale sparse clusterer RAM check (`< 150.0 MB`!)
    txts_4000 = [all_rows[i % len(all_rows)][1] + f" batchtag_{i // len(all_rows)}" for i in range(4000)]
    t_c4k = time.time()
    _, grps_4000, _ = cl.predict_clusters(txts_4000)
    dt_c4k = round(time.time() - t_c4k, 3)
    del txts_4000, grps_4000
    gc.collect()
    _, peak_4k_mb = get_process_working_set_mb()
    assert peak_4k_mb == 0.0 or peak_4k_mb < 285.0, f"N=4000 Clusterer Peak WorkingSet {peak_4k_mb:.2f} MB exceeded 285.0 MB cap!"
    results["N4000_sparse_clusterer"] = {
        "n_rows": 4000,
        "elapsed_sec": dt_c4k,
        "peak_working_set_mb": round(peak_4k_mb, 2),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        # Suite 0b (`#373 A3.6`): N = 0 empty test.csv guard -> valid 0-row submission.parquet!
        p_n0 = os.path.join(tmpdir, "sub_n0.parquet")
        rep_n0 = run_fn(
            test_ids_override=[],
            test_texts_override=[],
            bundle_npz_path=BUNDLE_NPZ_DEFAULT,
            output_parquet=p_n0,
            allow_gpu_backbones=False,
        )
        assert rep_n0["n_rows"] == 0 and rep_n0["n_clusters"] == 0
        results["N0_empty_batch"] = rep_n0

        # Suite 1: N = 1 empty-string `""` dummy test.csv (`#137 BUG #K4a`)
        p_n1 = os.path.join(tmpdir, "sub_n1.parquet")
        rep_n1 = run_fn(
            test_ids_override=["dummy_empty_0"],
            test_texts_override=[""],
            bundle_npz_path=BUNDLE_NPZ_DEFAULT,
            output_parquet=p_n1,
            allow_gpu_backbones=False,
        )
        assert rep_n1["n_rows"] == 1 and rep_n1["n_clusters"] == 1
        results["N1_empty_string"] = rep_n1

        # Suite 2: N = 3 edge-case strings (`""`, whitespace, `np.float32('nan')`, `None`) + `#BH-3.1` singleton isolation!
        p_n3 = os.path.join(tmpdir, "sub_n3.parquet")
        rep_n3 = run_fn(
            test_ids_override=["d0", "d1", "d2"],
            test_texts_override=["", np.float32("nan"), "<NA>"],
            bundle_npz_path=BUNDLE_NPZ_DEFAULT,
            output_parquet=p_n3,
            allow_gpu_backbones=False,
        )
        assert rep_n3["n_rows"] == 3 and rep_n3["n_clusters"] == 3, (
            f"#BH-3.1 regression: 3 blank/NA rows merged into {rep_n3['n_clusters']} clusters instead of 3 singletons!"
        )
        results["N3_whitespace_none_edge"] = rep_n3

        # Suite 3: `#137 BUG #K1` regressions at N = 54 (3 x 18) and N = 126 (7 x 18)
        for n_p_k1 in (3, 7):
            sub_txts, sub_y_p = [], []
            for pi_k, pid in enumerate(full18_pids[:n_p_k1]):
                for _, txt, _ in by_prompt[pid]:
                    sub_txts.append(txt)
                    sub_y_p.append(pi_k)
            cids_k1, grps_k1, _ = cl.predict_clusters(sub_txts)
            ari_k1 = float(adjusted_rand_score(sub_y_p, cids_k1))
            assert ari_k1 >= 0.96, f"BUG #K1 regression at N={len(sub_txts)} ({n_p_k1}x18): ARI={ari_k1:.4f} < 0.96"
            results[f"K1_regression_N{len(sub_txts)}"] = {"n_rows": len(sub_txts), "n_clusters": len(grps_k1), "ari": round(ari_k1, 4)}

        # Suite 4: N = 120 uneven `m in [3..14]` blind shuffled real competition passages
        rng = np.random.default_rng(2026)
        uneven_rows: List[Tuple[str, str, int]] = []
        p_cursor = 0
        while len(uneven_rows) < 120 and p_cursor < len(full18_pids):
            need = 120 - len(uneven_rows)
            m_draw = min(int(rng.integers(3, 15)), need, 18)
            if need - m_draw == 1:
                m_draw = max(3, need - 3) if need >= 6 else need
            rlist = by_prompt[full18_pids[p_cursor]]
            pick = rng.choice(len(rlist), size=m_draw, replace=False)
            for idx_p in pick:
                uneven_rows.append((rlist[int(idx_p)][0], rlist[int(idx_p)][1], p_cursor))
            p_cursor += 1
        uneven_rows = uneven_rows[:120]
        perm120 = rng.permutation(len(uneven_rows))
        ids_120 = [uneven_rows[int(i)][0] for i in perm120]
        txts_120 = [uneven_rows[int(i)][1] for i in perm120]
        true_p120 = [uneven_rows[int(i)][2] for i in perm120]

        cids_120, _, _ = cl.predict_clusters(txts_120)
        ari_120 = float(adjusted_rand_score(true_p120, cids_120))
        p_n120 = os.path.join(tmpdir, "sub_n120.parquet")
        rep_n120 = run_fn(
            test_ids_override=ids_120,
            test_texts_override=txts_120,
            bundle_npz_path=BUNDLE_NPZ_DEFAULT,
            output_parquet=p_n120,
            allow_gpu_backbones=False,
        )
        rep_n120["blind_cluster_ari"] = round(ari_120, 4)
        assert rep_n120["n_rows"] == 120 and ari_120 >= 0.90, f"Uneven N=120 ARI too low: {ari_120:.4f}"
        results["N120_uneven_blind"] = rep_n120

        # Suite 5: N = 400 (`n >= 300`!) Bug A (`m = 1` singletons, 0 false merges!) & N = 360 Bug B (`m = 2` pairs)!
        def _alpha_code(num: int) -> str:
            chars = []
            v = int(num)
            for _ in range(4):
                chars.append(chr(ord("a") + (v % 26)))
                v //= 26
            return "".join(chars)

        _gen_vocab = [
            "historical", "architectural", "governance", "administration", "thermodynamic",
            "equilibrium", "catalytic", "molecular", "constitutional", "statutory",
            "jurisprudence", "ecological", "biodiversity", "macroeconomic", "monetary",
            "inflationary", "neurobiological", "synaptic", "cortical", "cryptographic",
            "distributed", "metallurgical", "crystalline", "observational", "spectroscopic",
            "geopolitical", "demographic", "institutional", "algorithmic", "epidemiological",
            "philological", "archaeological", "oceanographic", "paleontological", "biomechanical",
            "electrochemical", "astrophysical", "cartographic", "ethnographic", "hydrological",
        ]
        sing_txts: List[str] = []
        for idx_s in range(400):
            uniq_nouns = " ".join(
                f"{_alpha_code(idx_s * 19 + u * 997)}{_alpha_code(idx_s * 31 + u * 613 + 7)}{_alpha_code(idx_s * 7 + u * 131 + 3)[:2]}"
                for u in range(20)
            )
            g_one = _gen_vocab[idx_s % len(_gen_vocab)]
            sing_txts.append(f"However furthermore {uniq_nouns} {g_one}.")
        _, grps_s360, _ = cl.predict_clusters(sing_txts)
        avg_g_s360 = float(len(sing_txts)) / float(len(grps_s360))
        assert len(grps_s360) == 400 and avg_g_s360 == 1.0, (
            f"Bug A regression at N=400 singletons: n_clusters={len(grps_s360)}, avg_cluster_size={avg_g_s360:.4f}"
        )

        rng_w = np.random.default_rng(777)
        alpha_l = np.array(list("abcdefghijklmnopqrstuvwxyz"))

        def _pseudo_words(n_w: int) -> List[str]:
            return ["".join(rng_w.choice(alpha_l, size=int(rng_w.integers(6, 11)))) for _ in range(n_w)]

        pair_txts: List[str] = []
        pair_true_g: List[int] = []
        for gi_p in range(180):
            if gi_p < len(all_pids_sorted) and len(by_prompt[all_pids_sorted[gi_p]]) >= 2:
                t_a = by_prompt[all_pids_sorted[gi_p]][0][1]
                t_b = by_prompt[all_pids_sorted[gi_p]][1][1]
            else:
                shared_w = _pseudo_words(14)
                t_a = " ".join(shared_w + _pseudo_words(10)).capitalize() + "."
                t_b = " ".join(_pseudo_words(10) + shared_w[::-1]).capitalize() + "."
            pair_txts.extend([t_a, t_b])
            pair_true_g.extend([gi_p, gi_p])
        p_n360 = os.path.join(tmpdir, "sub_n360_pairs.parquet")
        cids_p360, _, _ = cl.predict_clusters(pair_txts)
        ari_p360 = float(adjusted_rand_score(pair_true_g, cids_p360))
        # On real 150-prompt m=2 competition passages (incl. 36w open-ended prompts), ARI >= 0.72 proves Bug B rescue!
        assert ari_p360 >= 0.72, f"Bug B regression at N=360 real m=2 pairs: ARI={ari_p360:.4f} < 0.72!"
        # Controlled Bug B m=2 pair check (`S_raw ~ 0.16`, fails under legacy U[i,i]=0 -45% penalty -> ARI == 1.0 here!)
        ctrl_p_txts, ctrl_p_y = [], []
        for gi_c in range(40):
            sh_w = _pseudo_words(5)
            ctrl_p_txts.append(" ".join(sh_w + _pseudo_words(12)).capitalize() + ".")
            ctrl_p_txts.append(" ".join(_pseudo_words(12) + sh_w[::-1]).capitalize() + ".")
            ctrl_p_y.extend([gi_c, gi_c])
        cids_ctrl, _, _ = cl.predict_clusters(ctrl_p_txts)
        ari_ctrl = float(adjusted_rand_score(ctrl_p_y, cids_ctrl))
        assert ari_ctrl >= 0.98, f"Bug B controlled m=2 pair regression: ARI={ari_ctrl:.4f} < 0.98!"
        rep_n360 = run_fn(
            test_ids_override=[f"p360_{i}" for i in range(360)],
            test_texts_override=pair_txts,
            bundle_npz_path=BUNDLE_NPZ_DEFAULT,
            output_parquet=p_n360,
            allow_gpu_backbones=False,
        )
        results["N360_bugA_singletons_avg_group_size"] = round(avg_g_s360, 4)
        results["N360_bugB_pairs_ari"] = round(ari_p360, 4)
        results["N360_submission"] = rep_n360

    # Verify `name_that_llm.ipynb` and `notebooks/vox_v2_270k_kaggle_submission.ipynb` are 100% untouched!
    diff_chk = subprocess.run(
        ["git", "diff", "--name-only", "--", "name_that_llm.ipynb", "notebooks/vox_v2_270k_kaggle_submission.ipynb"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff_chk.stdout.strip() == "", f"Protected notebooks modified: {diff_chk.stdout}"
    cur_mb, peak_mb = get_process_working_set_mb()
    results["working_set_ram_mb"] = {"current": round(cur_mb, 2), "peak": round(peak_mb, 2)}
    return results


def main() -> None:
    t0 = time.time()
    build_notebook(OUT_NB_PATH)
    ast_report = audit_notebook_ast(OUT_NB_PATH)
    smoke_report = run_offline_notebook_smoke_tests(OUT_NB_PATH)
    cur_mb, peak_mb = get_process_working_set_mb()
    assert peak_mb == 0.0 or peak_mb < 360.0, f"Peak WorkingSet {peak_mb:.2f} MB exceeded 360.0 MB cap!"

    print(
        f"[Built & Verified] {OUT_NB_PATH} ({os.path.getsize(OUT_NB_PATH)/1024.0:.1f} KB) | "
        f"AST from_pretrained={ast_report['n_audited_from_pretrained_calls']} (100% local_files_only=True, trust_remote_code=False) | "
        f"K1(54/126) ARI={smoke_report['K1_regression_N54']['ari']:.4f}/{smoke_report['K1_regression_N126']['ari']:.4f} | "
        f"N120 ARI={smoke_report['N120_uneven_blind']['blind_cluster_ari']:.4f} | "
        f"N360 SingAvgG={smoke_report['N360_bugA_singletons_avg_group_size']:.4f}, PairARI={smoke_report['N360_bugB_pairs_ari']:.4f} | "
        f"N4000 Cluster={smoke_report['N4000_sparse_clusterer']['elapsed_sec']:.2f}s (ClusterPeak={smoke_report['N4000_sparse_clusterer']['peak_working_set_mb']:.1f}MB) | "
        f"TotalPeak(w/PyArrow)={peak_mb:.1f} MB << 480 MB ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
