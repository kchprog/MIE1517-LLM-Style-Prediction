#!/usr/bin/env python3
"""
scripts/evaluate_stage_m_oracle_regret_audit.py

Stage M Category-1 oracle regret audit.

Run from the repository root:

    python scripts/evaluate_stage_m_oracle_regret_audit.py

Force a fresh replay:

    python scripts/evaluate_stage_m_oracle_regret_audit.py --refresh

Outputs:

    results/vox_v2_final/stage_m_oracle_regret_audit_summary.json
    docs/STAGE_M_ORACLE_REGRET_WATERFALL.md

The expensive fold replay is cached in:

    results/vox_v2_final/.stage_m_oracle_cache/

Scientific conventions
----------------------
* All reported BA values are fractions in JSON unless labelled "pp".
* The primary estimator is the arithmetic mean of the 20 fold BAs.
* Diagnostic oracle labels are never used by the deployable estimator.
* The seven explanatory diagnostics overlap. A separate first-rescue
  partition assigns each baseline error to exactly one category.
* The SNR intervention adds a specified amount of correct-class log
  evidence to frozen pre-decoder unaries. Its thresholds are conditional
  simulation results, not universal predictions of future model quality.
* The reference evaluator is reused in memory. Its source is pinned to
  the inspected revision. No repository source file is modified.
* A cold run is computationally expensive. A cache hit avoids model
  fitting and permanent recomputation.

Requires Python 3.10+, NumPy, SciPy >= 1.9 and scikit-learn.
"""

from __future__ import annotations

import os
import sys
import time

START = time.perf_counter()

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_key] = "1"

if any(k == "torch" or k.startswith("torch.") for k in sys.modules):
    raise RuntimeError("Start the audit in a fresh Python interpreter.")

# Prevent optional dependency probes from importing PyTorch.
sys.modules["torch"] = None

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    linear_sum_assignment,
    milp,
    minimize,
    minimize_scalar,
)
from scipy.special import log_softmax, softmax
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "ntl_ext"
RES = ROOT / "results" / "vox_v2_final"
DOCS = ROOT / "docs"

REFERENCE = ROOT / "scripts" / "evaluate_stage_m_90pct_breakthrough.py"
DEV_SUMMARY = RES / "stage_m_90pct_breakthrough_dev_summary.json"

OUT_JSON = RES / "stage_m_oracle_regret_audit_summary.json"
OUT_MD = DOCS / "STAGE_M_ORACLE_REGRET_WATERFALL.md"

REFERENCE_SHA256 = (
    "c3d8bae7fec1a7712f4dcca8637864ae7"
    "b01f189c8dbc25f8408e64abd705b28"
)

SEEDS = [42] + list(range(101, 120))
C = 18
N = 2699
TARGET = 0.9000
TAU = 0.55

LAYOUTS = {
    "full_m18": 0,
    "uneven_m4_16": 1,
    "singleton_m1": 4,
}

SHORT = {
    "full_m18": "m=18",
    "uneven_m4_16": "Uneven",
    "singleton_m1": "m=1",
}

MODELS = ("M3", "M4", "M5")

MODEL_KEYS = {
    "M3": "M3_Clean_ActiveFoldEB_IterativeLOOEM_Attn_PB",
    "M4": "M4_Clean_ActiveFoldEB_ExactB3_Hero_PB",
    "M5": "M5_Clean_Practical_LeanTriad_Under12GB_ExactB3",
}

GAINS = np.asarray(
    [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0,
     2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
    dtype=np.float64,
)

BERT_FILE = "stage_k_openpool_single_reader_2699.npz"
PILOT_FILE = "stage_m_qwen3_8b_qlora_pilot18000_2699.npz"
FULL_FILE = "stage_m_qwen3_8b_qlora_2699.npz"
MARKOV_FILE = "stage_k_word_ontology_markov_oof.npz"
STAGE_L_FILE = "stage_l_full270k_90pct_2699.npz"
BIDIR_FILE = "stage_m_bidirectional_large_2699.npz"

REQUIRED_FILES = (
    "stage_e_cross_perp_probs.npz",
    "full255k_clade_helmert_cache.npz",
    "stage_i_openpool_sibling_specialists.npz",
    "stage_h1_frontier_8b_9b_probs.npz",
    "stage_h2_setvoice_255k_probs.npz",
    "stage_f_270k_structural_probs.npz",
    BERT_FILE,
    PILOT_FILE,
    MARKOV_FILE,
)

OPTIONAL_FILES = (FULL_FILE, STAGE_L_FILE, BIDIR_FILE)

CACHE_SCHEMA = 1

EXPECTED_CLASSES = (
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
)

CLADES = {
    "Fable_GLM_Kimi": (0, 9, 10, 16),
    "Gemini_Family": (7, 8),
    "GPT_Family": (12, 13, 14),
}

TRIAD = (0, 9, 10)
TWIN_IDS = tuple(sorted(set(sum(CLADES.values(), ()))))

BUCKETS = (
    "01_blind_clustering",
    "02_active_subset",
    "03_within_twin_clade",
    "04_singleton_calibration",
    "05_reader_union",
    "06_remaining_length_stratified",
    "07_additional_signal_gain",
)

OBSERVED_ARCHIVES = {}


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def finite(x, name):
    a = np.asarray(x)
    if a.dtype.kind in "biufc":
        require(np.isfinite(a).all(), f"Nonfinite values in {name}")
    return a


def check_tree(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_tree(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_tree(v, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        finite(obj, path)
    elif isinstance(obj, (float, np.floating)):
        require(np.isfinite(obj), f"Nonfinite scalar at {path}")


def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            delete=False,
        ) as f:
            tmp = Path(f.name)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def atomic_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        require(a.dtype.kind in "biuf", f"Non-numeric cache member {k}")
        clean[k] = finite(a, k)

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            np.savez_compressed(f, **clean)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


class Archive:
    """Checked, pickle-disabled NPZ access."""

    def __init__(self, path, allow_pickle=False):
        require(allow_pickle is False, "Pickle access is forbidden")
        self.path = Path(path)
        self.data = np.load(self.path, allow_pickle=False)
        self.files = self.data.files

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.data.close()

    def __getitem__(self, key):
        require(key in self.files, f"Missing {self.path.name}:{key}")
        a = self.data[key]
        require(
            a.dtype.kind in "biufcUS",
            f"Unsupported dtype in {self.path.name}:{key}",
        )
        finite(a, f"{self.path.name}:{key}")
        OBSERVED_ARCHIVES.setdefault(self.path.name, {})[key] = {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
        return a


def load_numeric(path, key, shape=None):
    with Archive(path) as z:
        a = z[key]
    require(a.dtype.kind in "biuf", f"Expected numeric {path}:{key}")
    if shape is not None:
        require(a.shape == shape, f"{path}:{key} has shape {a.shape}")
    return a


def load_pool_matrix(path, key, chunk_rows=16384):
    del chunk_rows
    x = load_numeric(path, key)
    require(x.ndim == 2, f"Invalid matrix {key}")
    return np.asarray(x, dtype=np.float32)


class Column(np.ndarray):
    """Minimal positional-column interface for the repository splitter."""

    @property
    def iloc(self):
        return self


class Table:
    """Only the tabular operations used by the inspected CPU evaluator."""

    def __init__(self, columns):
        self.columns = tuple(columns)
        self.data = {
            k: np.asarray(v).view(Column)
            for k, v in columns.items()
        }
        sizes = {len(v) for v in self.data.values()}
        require(len(sizes) == 1, "Unequal table column lengths")
        self.n = sizes.pop()

    @property
    def iloc(self):
        return self

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.data[key]
        return Table({k: v[key] for k, v in self.data.items()})


def read_train(path):
    csv.field_size_limit(32 * 1024 * 1024)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(
            {"id", "prompt_id", "text", "model"} <= set(reader.fieldnames or []),
            "Unexpected train.csv schema",
        )
        rows = list(reader)

    require(len(rows) == N, f"Expected {N} rows, got {len(rows)}")

    ids = np.asarray([r["id"] for r in rows], dtype=str)
    pids = np.asarray([r["prompt_id"] for r in rows], dtype=str)
    texts = [r["text"] for r in rows]
    classes = sorted({r["model"] for r in rows})

    require(tuple(classes) == EXPECTED_CLASSES, "Class order has changed")
    require(len(np.unique(ids)) == N, "Duplicate row IDs")
    require(len(np.unique(pids)) == 150, "Unexpected prompt count")
    require(all(isinstance(t, str) and t.strip() for t in texts),
            "Missing passage text")

    c2i = {c: i for i, c in enumerate(classes)}
    y = np.asarray([c2i[r["model"]] for r in rows], dtype=np.int64)
    wl = np.asarray([max(len(t.split()), 5) for t in texts], dtype=np.float64)

    require(
        len(set(zip(pids.tolist(), y.tolist()))) == N,
        "A true prompt contains repeated class labels",
    )

    return {
        "ids": ids,
        "pids": pids,
        "texts": texts,
        "classes": classes,
        "y": y,
        "wl": wl,
    }


def load_cpu_subset(name, selected=None):
    """
    Import the required repository CPU definitions without importing the
    eager ntl_ext package initializer or the optional neural DP module.
    """
    path = SRC / f"{name}.py"
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))

    body = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(a.name in {"pandas", "torch"} for a in node.names):
                continue
        if isinstance(node, ast.ImportFrom):
            if node.module and (
                node.module.startswith("torch")
                or node.module == "engine_80pct_swap_and_robust_dp"
            ):
                continue

        if selected is not None:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.level:
                    continue
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if node.name not in selected:
                    continue
            else:
                continue

        body.append(node)

    tree.body = body
    fullname = "ntl_ext." + name
    module = types.ModuleType(fullname)
    module.__file__ = str(path)
    module.__package__ = "ntl_ext"
    sys.modules[fullname] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    setattr(sys.modules["ntl_ext"], name, module)
    return module


def bootstrap():
    """
    Build a CPU-only namespace. The evaluator is read locally and never
    invoked through its CLI, so it cannot overwrite historical summaries.
    """
    source = REFERENCE.read_text(encoding="utf-8-sig")
    source = source.replace("\r\n", "\n")

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    require(
        digest == REFERENCE_SHA256,
        "Reference evaluator revision changed. Re-audit the integration "
        "ranges before running this script.",
    )

    package = types.ModuleType("ntl_ext")
    package.__path__ = [str(SRC)]
    package.__package__ = "ntl_ext"
    sys.modules["ntl_ext"] = package

    config = load_cpu_subset("config_data")
    load_cpu_subset("stage_k_novel_methods")
    load_cpu_subset(
        "paired_difference_clade_fisher",
        selected={"calibrate_pair_gammas_on_oof"},
    )

    from ntl_ext import stage_m_set_transformer_and_domain_adapt as stage_m

    # Allow the repository's exact float64 native C DP kernel (0 PyTorch DLLs) when available.

    lines = source.splitlines()

    def section(first, last):
        return "\n".join(lines[first - 1:last]) + "\n"

    # Retain the inspected definitions and clean model-fitting sections.
    # Exclude the legacy cache loads, global true-prompt edge precomputation,
    # original CLI, output writers and unrelated ablation evaluation.
    parts = [
        section(24, 45),
        section(51, 54),
        section(59, 116),
        section(152, 269),
        section(297, 608),
        """
def fit_clean_rotations(res_dir, data, rot20_splits, wanted, visit):
    active_rot_seeds = list(ROTATION_SEEDS)
    tr_idx_s42, va_idx_s42, te_idx_s42 = rot20_splits[0]
    cls_list = data["classes"]
    C = len(cls_list)
    ids_all_2699 = data["ids"]
    p_all_2699 = data["pids"]
    y_all_2699 = data["y"]
    texts_all_2699 = data["texts"]
    wlen_all_2699 = data["wl"]
    id_to_gidx = {str(x): i for i, x in enumerate(ids_all_2699)}
    run_legacy = False
    pm_nl_m = {}
""",
        section(723, 756),
        section(771, 785),
        section(788, 789),
        section(793, 919),
        section(927, 945),
        section(948, 948),
        section(984, 1396),
        section(1437, 1444),
        section(1542, 1595),
        section(1604, 1604),
        """
        if rot_i not in wanted:
            continue
""",
        section(1605, 1666),
        section(1669, 1687),
        section(1695, 1922),
        section(1927, 2656),
        section(2751, 2792),
        """
        visit(locals())
""",
    ]

    code = "\n".join(parts)
    code = code.replace("pd.DataFrame", "Table")
    code = re.sub(r"allow_pickle=\w+", "allow_pickle=False", code)
    code = code.replace("np.load(", "Archive(")

    # Recompute training edges directly from each active training group.
    # This retains the original arithmetic without constructing a cache
    # using globally known prompt membership.
    code = code.replace("use_train_cache=True", "use_train_cache=False")

    old_signature = "def _extract_test_pack(test_df: Table)"
    require(code.count(old_signature) == 1, "Missing test-pack entry point")
    code = code.replace(
        old_signature,
        "def _extract_test_pack(test_df: Table, forced=None)",
    )

    old_cluster = "cl_stagek.predict_clusters(t_list)"
    require(code.count(old_cluster) == 1, "Missing blind clusterer")
    code = code.replace(
        old_cluster,
        "(cl_stagek.predict_clusters(t_list) if forced is None else forced)",
    )

    # Expose exactly the permanent call used by the analytical refinement
    # pipeline. The known-subset intervention replaces this call locally.
    old_perm = "return batched_exact_b3_subset_marginalized_permanent("
    require(code.count(old_perm) == 1, "Unexpected permanent call structure")
    code = code.replace(old_perm, "return audit_permanent(")

    module = types.ModuleType("_stage_m_clean_replay")
    module.__file__ = str(REFERENCE)
    module.Table = Table
    module.Archive = Archive
    module._load_npz_f32_2d_low_ram = load_pool_matrix
    module.audit_permanent = (
        stage_m.batched_exact_b3_subset_marginalized_permanent
    )

    exec(
        compile(code, str(REFERENCE) + "[clean-audit]", "exec"),
        module.__dict__,
    )

    require(module.ROTATION_SEEDS == SEEDS, "Rotation seed mismatch")
    require(
        all(module.KAGGLE_LAYOUTS[i] == name for name, i in LAYOUTS.items()),
        "Layout order mismatch",
    )
    require(sys.modules.get("torch") is None, "PyTorch was imported")

    return module, stage_m, config


def make_splits(config, data):
    table = Table({"prompt_id": data["pids"]})
    splits = []

    for seed in SEEDS:
        tr, va, te = config.make_split_55_25_20(table, seed=seed)
        tr, va, te = (
            np.asarray(a, dtype=np.int64) for a in (tr, va, te)
        )

        require(
            np.array_equal(np.sort(np.concatenate((tr, va, te))), np.arange(N)),
            f"Invalid split for seed {seed}",
        )

        groups = [set(data["pids"][a].tolist()) for a in (tr, va, te)]
        require(
            [len(g) for g in groups] == [81, 38, 31],
            f"Unexpected prompt counts for seed {seed}",
        )
        require(
            not (groups[0] & groups[1] or groups[0] & groups[2]
                 or groups[1] & groups[2]),
            "Prompt leakage",
        )
        splits.append((tr, va, te))

    require(
        [len(a) for a in splits[0]] == [1457, 684, 558],
        "Seed-42 row counts do not match",
    )
    return splits


def load_readers(data, splits):
    readers = {
        "BERT": load_numeric(
            RES / BERT_FILE, "logits_2699_ens", (N, C)
        ).astype(np.float64),
        "Qwen4B_dom": None,
        "Reader_B_plus_18k": load_numeric(
            RES / PILOT_FILE, "logits_2699_ens", (N, C)
        ).astype(np.float64),
    }

    with Archive(RES / PILOT_FILE) as z:
        required = {
            "logits_2699_ens": (N, C),
            "probs_2699_ens": (N, C),
            "logits_2699_neural": (N, C),
            "logits_2699_plda": (N, C),
            "logits_2699_crossview": (N, C),
            "logits_2699_chernoff_qda": (N, C),
            "P_pairs28_2699_ens": (N, 28),
            "Z_white_2699": (N, 384),
            "z_norm_2699": (N, 768),
            "pairs_28": (28, 2),
            "tok_len_2699": (N,),
        }
        for key, shape in required.items():
            require(z[key].shape == shape, f"Pilot shape mismatch for {key}")

    with Archive(RES / MARKOV_FILE) as z:
        require(np.array_equal(z["ids_2699"], data["ids"]),
                "Markov row IDs mismatch")
        require(np.array_equal(z["pids_2699"], data["pids"]),
                "Markov prompt IDs mismatch")
        require(np.array_equal(z["y_2699"], data["y"]),
                "Markov labels mismatch")
        require(np.array_equal(z["classes"], data["classes"]),
                "Markov class ordering mismatch")
        require(np.array_equal(z["rotation_seeds"], SEEDS),
                "Markov rotation seeds mismatch")

        role = z["rot20_split_role"]
        markov = z["rot20_logp_unary_unifiedABCD"].astype(np.float32)

        require(role.shape == (20, N), "Invalid Markov role matrix")
        require(markov.shape == (20, N, C), "Invalid Markov unary scores")

        for r, split in enumerate(splits):
            for j, idx in enumerate(split):
                require(
                    np.array_equal(np.flatnonzero(role[r] == j), idx),
                    f"Markov role mismatch at rotation {r}, role {j}",
                )

        for key, idx in zip(
            ("tr42_idx", "va42_idx", "te42_idx"), splits[0]
        ):
            require(np.array_equal(z[key], idx), f"Mismatch in {key}")

    readers["Markov_unary"] = markov

    if (RES / FULL_FILE).exists():
        readers["Qwen3_8B_Phase2"] = load_numeric(
            RES / FULL_FILE, "logits_2699_ens", (N, C)
        ).astype(np.float64)

    if (RES / STAGE_L_FILE).exists():
        with Archive(RES / STAGE_L_FILE) as z:
            for key in (
                "qwen4b_logits_2699",
                "logits_2699_ens",
                "S_2699_ens",
                "logits_2699",
            ):
                if key in z.files and z[key].shape == (N, C):
                    readers["Qwen4B_StageL"] = z[key].astype(np.float64)
                    break

    if (RES / BIDIR_FILE).exists():
        readers["Bidir_large"] = load_numeric(
            RES / BIDIR_FILE, "logits_2699_ens", (N, C)
        ).astype(np.float64)

    return readers


def fingerprint(train_path):
    h = hashlib.sha256()

    files = [
        train_path,
        Path(__file__),
        REFERENCE,
        *sorted(SRC.glob("*.py")),
        *(RES / n for n in REQUIRED_FILES),
        *(RES / n for n in OPTIONAL_FILES if (RES / n).exists()),
    ]

    manifest = {}
    for path in files:
        require(path.is_file(), f"Missing required file {path}")
        digest = file_sha(path)
        manifest[path.name] = digest
        h.update(path.name.encode())
        h.update(digest.encode())

    settings = {
        "schema": CACHE_SCHEMA,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "python": list(sys.version_info[:3]),
        "gains": GAINS.tolist(),
        "seeds": SEEDS,
    }

    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest(), manifest, settings


def ba_weights(y):
    y = np.asarray(y, dtype=np.int64)
    require(y.size > 0, "Empty metric sample")
    counts = np.bincount(y, minlength=C)
    return 1.0 / (np.count_nonzero(counts) * counts[y])


def ba(y, pred):
    return float(ba_weights(y) @ (np.asarray(pred) == y))


def recall(y, pred, members):
    mask = np.isin(y, members)
    require(mask.any(), "Empty clade support")
    return ba(y[mask], np.asarray(pred)[mask])


def nll(logits, y):
    lp = log_softmax(logits, axis=1)
    return float(-np.mean(lp[np.arange(len(y)), y]))


def fit_temperature(logits, y):
    def loss(log_t):
        return nll(logits / math.exp(float(log_t)), y)

    result = minimize_scalar(
        loss,
        bounds=(-4.0, 4.0),
        method="bounded",
        options={"xatol": 1e-9},
    )
    require(result.success, "Temperature optimization failed")
    return float(math.exp(result.x))


def fit_oof_calibrator(logits, y):
    """Regularized temperature and class offsets on training OOF scores."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    weight = ba_weights(y)
    rows = np.arange(len(y))
    lam = 0.012

    def objective(v):
        inv_t = math.exp(-float(v[0]))
        b = v[1:] - np.mean(v[1:])
        z = inv_t * x + b
        lp = log_softmax(z, axis=1)
        loss = -float(weight @ lp[rows, y])
        loss += lam * float(b @ b) + 0.001 * float(v[0] ** 2)

        grad = np.exp(lp)
        grad[rows, y] -= 1.0
        grad *= weight[:, None]

        gt = -inv_t * float(np.sum(grad * x)) + 0.002 * v[0]
        gb = grad.sum(axis=0) + 2.0 * lam * b
        gb -= gb.mean()
        return loss, np.r_[gt, gb]

    result = minimize(
        objective,
        np.zeros(C + 1),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-4.0, 4.0)] + [(-5.0, 5.0)] * C,
        options={"maxiter": 400, "ftol": 1e-12},
    )
    require(result.success, f"OOF calibration failed: {result.message}")

    b = result.x[1:]
    return math.exp(float(result.x[0])), b - b.mean()


def oracle_prior_milp(logits, y):
    """
    Maximize empirical singleton BA over shared additive class offsets.

    Each binary variable permits one row's correct-class inequalities
    to be dropped. Positive temperature is absorbed into the offsets.

    The small positive margin removes ambiguous ties. This is an oracle
    diagnostic and must never be used for deployment.
    """
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    w = ba_weights(y)
    eps = 1e-5
    bound = (C + 1) * (float(np.ptp(x)) + 1.0)
    big_m = 2.0 * bound + float(np.ptp(x)) + 2.0

    a = np.zeros((n * (C - 1), C + n), dtype=np.float64)
    lower = np.empty(len(a), dtype=np.float64)

    k = 0
    for i, true_c in enumerate(y):
        for other in range(C):
            if other == true_c:
                continue
            a[k, true_c] = 1.0
            a[k, other] = -1.0
            a[k, C + i] = big_m
            lower[k] = x[i, other] - x[i, true_c] + eps
            k += 1

    lb = np.r_[np.full(C, -bound), np.zeros(n)]
    ub = np.r_[np.full(C, bound), np.ones(n)]
    lb[0] = ub[0] = 0.0

    result = milp(
        c=np.r_[np.zeros(C), w],
        integrality=np.r_[np.zeros(C, dtype=int), np.ones(n, dtype=int)],
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(a, lower, np.inf),
        options={"mip_rel_gap": 0.0, "presolve": True},
    )

    require(result.success, f"Oracle MILP failed: {result.message}")
    b = finite(result.x[:C], "oracle prior offsets")
    pred = np.argmax(x + b, axis=1)
    score = ba(y, pred)

    require(
        score + 1e-6 >= 1.0 - float(result.fun),
        "MILP assignment failed numerical verification",
    )

    raw = np.argmax(x, axis=1)
    if score < ba(y, raw):
        return raw, np.zeros(C)
    return pred, b


def make_layout(module, data, te, r, layout):
    idx_lay = LAYOUTS[layout]

    loc = module.sample_kaggle_layout_indices(
        data["pids"][te],
        layout,
        seed=r * 31 + idx_lay,
        y_int=data["y"][te],
        n_classes=C,
    )

    chosen = te[loc]
    rng = np.random.default_rng(900001 + 173 * (r * 53 + idx_lay))
    idx = chosen[rng.permutation(len(chosen))]

    table = Table({
        "id": data["ids"][idx],
        "text": [data["texts"][i] for i in idx],
    })

    require(len(np.unique(idx)) == len(idx), "Repeated layout row")
    return idx, table


def cluster_labels(groups, n):
    cid = np.full(n, -1, dtype=np.int64)
    for k, g in enumerate(groups):
        idx = np.asarray(g, dtype=np.int64)
        require(len(idx) > 0 and len(idx) <= C, "Invalid group size")
        require((cid[idx] < 0).all(), "Overlapping groups")
        cid[idx] = k
    require((cid >= 0).all(), "Incomplete group partition")
    return cid


def true_group_pack(module, f, table, blind, pids):
    groups = module._prompt_groups_from_ids(pids)
    cid = cluster_labels(groups, len(pids))

    blind_key = {
        tuple(sorted(g)): float(coh)
        for g, coh in zip(blind["grps"], blind["coh"])
    }

    if all(tuple(g) in blind_key for g in groups):
        return blind

    # Evaluate the true partition using text-derived cohesion. Prompt
    # labels specify group membership only in this oracle branch.
    aff = f["cl_stagek"].compute_affinity_matrix(
        table["text"].astype(str).tolist()
    )

    coh = np.zeros(len(groups), dtype=np.float64)
    for j, g in enumerate(groups):
        if tuple(g) in blind_key:
            coh[j] = blind_key[tuple(g)]
        elif len(g) > 1:
            a = aff[np.ix_(g, g)].astype(np.float64)
            coh[j] = (a.sum() - np.trace(a)) / (len(g) * (len(g) - 1))

    return f["_extract_test_pack"](table, forced=(cid, groups, coh))


def active_sets(groups, y):
    allowed = {}
    for g in groups:
        rows = tuple(int(x) for x in g)
        classes = np.unique(y[list(rows)])
        require(len(classes) == len(rows), "Non-injective true group")
        allowed[rows] = classes
    return allowed


def conditional_permanent(stage_m, allowed):
    """
    Restrict every permanent solve, including refinement passes, to the
    group-specific true active class set.

    Given the active set, the B3 terminal potential is constant and
    cancels from the normalized posterior.
    """
    def solve(u, groups, **kwargs):
        u = np.asarray(u, dtype=np.float64)
        out = np.zeros_like(u)
        tau = float(kwargs.get("tau", 1.0))

        for g in groups:
            ii = np.asarray(g, dtype=np.int64)
            columns = allowed[tuple(ii.tolist())]
            sub = u[np.ix_(ii, columns)]

            if len(ii) == 1:
                p = np.ones((1, 1), dtype=np.float64)
            else:
                p = stage_m.batched_exact_b3_subset_marginalized_permanent(
                    sub,
                    [list(range(len(ii)))],
                    G_by_m=None,
                    tau=tau,
                    psi_scale=0.0,
                    dtype=np.float64,
                    scale_singletons_by_tau=False,
                    force_numpy_ref=True,
                )

            out[np.ix_(ii, columns)] = p

        return finite(out, "conditional permanent")

    return solve


def hungarian(marginals, groups, allowed=None):
    out = np.full(len(marginals), -1, dtype=np.int64)
    for g in groups:
        ii = np.asarray(g, dtype=np.int64)
        cols = (
            np.arange(C, dtype=np.int64)
            if allowed is None
            else allowed[tuple(ii.tolist())]
        )
        m = marginals[np.ix_(ii, cols)]
        rr, cc = linear_sum_assignment(-m)
        out[ii[rr]] = cols[cc]
    require((out >= 0).all(), "Incomplete Hungarian assignment")
    return out


def singleton_logits(f, pack, lean):
    suffix = "l" if lean else "f"
    gamma = float(f[f"gamma_sing_{suffix}"])
    op = pack[f"L_op_sing_{suffix}"]
    eb = f["_predict_eb_sing_cached"](pack["g_idx"], is_lean=lean)
    x = (1.0 - gamma) * op + gamma * eb
    return finite(x - x.mean(axis=1, keepdims=True), "singleton logits")


def prepare_model(f, pack, model):
    lean = model == "M5"
    suffix = "l" if lean else "f"

    if model == "M3":
        u, w = f["_fuse_clean_eb_looem"](
            pack,
            f["gamma_sing_f"],
            f["gamma_m18_f"],
            f["gamma_part_f"],
            is_lean=False,
            beta_attn=f["best_m3_beta_attn_f"],
            n_em_iters=f["best_m3_em_iters_f"],
        )
        grams = None
        psi = 0.0
    else:
        u, grams, w = f["_fuse_clean_eb_exact_b3"](
            pack,
            f[f"gamma_sing_{suffix}"],
            f[f"gamma_m18_b3_{suffix}"],
            f[f"gamma_part_b3_{suffix}"],
            is_lean=lean,
            use_qda_partial=f[f"best_b3_pqda_{suffix}"],
        )
        psi = float(f[f"best_psi_{suffix}"])

    finite(u, "pre-decoder unary")
    if grams is not None:
        for size, g in grams.items():
            finite(g, f"Gram matrix m={size}")

    return {
        "u": np.asarray(u, dtype=np.float64),
        "grams": grams,
        "w": w,
        "psi": psi,
        "lean": lean,
        "suffix": suffix,
    }


def decode(module, stage_m, f, pack, model_pack,
           gain=0.0, oracle_y=None, allowed=None, capture=False):
    """
    Frozen inference. Only the explicit oracle arguments may carry labels.
    """
    groups = pack["grps"]
    suffix = model_pack["suffix"]
    u = model_pack["u"].copy()

    if gain != 0.0:
        require(oracle_y is not None, "Missing SNR oracle labels")
        for group in groups:
            ii = np.asarray(group, dtype=np.int64)
            scale = TAU if len(ii) >= 2 else 1.0
            u[ii, oracle_y[ii]] += scale * float(gain)

    original = module.audit_permanent
    solver = (
        original if allowed is None
        else conditional_permanent(stage_m, allowed)
    )

    captured = []

    def tracked(scores, group_list, **kwargs):
        m = solver(scores, group_list, **kwargs)
        if capture and not captured:
            captured.append(np.asarray(m, dtype=np.float64).copy())
        return m

    module.audit_permanent = tracked
    try:
        mh = f["_run_hodge"](
            pack,
            u,
            model_pack["w"],
            f[f"pair_specs_cln_{suffix}"],
            f[f"th_cln_{suffix}"],
            model_pack["lean"],
            False,
            True,
            G_by_m_b3=model_pack["grams"],
            psi_scale_b3=model_pack["psi"],
            use_absent_twins=True,
        )
    finally:
        module.audit_permanent = original

    finite(mh, "refined marginals")

    if allowed is None:
        pred = f[f"dec_cln_{suffix}"].decode(
            mh,
            u,
            groups,
            pack["wl"],
            M_sv=None,
            cohesions=pack["coh"],
        )
    else:
        # Enforce exact support again after clade and Hodge refinement.
        pred = hungarian(mh, groups, allowed)

    pred = np.asarray(pred, dtype=np.int64)
    require(
        pred.shape == (len(u),) and ((pred >= 0) & (pred < C)).all(),
        "Invalid decoder predictions",
    )

    raw = captured[0] if captured else None
    return pred, raw


def run_rotation(module, stage_m, f, data, readers):
    r = int(f["rot_i"])
    te = f["te_r"]
    y_all = data["y"]
    cuts = np.quantile(data["wl"][f["tr_r"]], [0.25, 0.50, 0.75])

    result = {
        "seed": np.asarray(SEEDS[r]),
        "cuts": cuts,
    }

    # Qwen4B is the reference fold-local Z640 domain adapter.
    # Seed-42-only qwen4b_tr55_* artifacts are deliberately excluded.
    q4 = finite(
        f["qwen4_dom_pack"]["S_dom_all_eval"],
        "Qwen4B fold-local scores",
    )

    for layout in LAYOUTS:
        prefix = layout + "__"
        idx, table = make_layout(module, data, te, r, layout)
        y = y_all[idx]
        pids = data["pids"][idx]

        blind = f["_extract_test_pack"](table)
        require(np.array_equal(blind["g_idx"], idx),
                "Test-pack row alignment mismatch")

        actual = true_group_pack(module, f, table, blind, pids)

        result[prefix + "idx"] = idx
        result[prefix + "y"] = y
        result[prefix + "q"] = np.digitize(
            data["wl"][idx], cuts, right=True
        )
        result[prefix + "ari"] = np.asarray(
            adjusted_rand_score(pids, blind["cid"]),
            dtype=np.float64,
        )

        reader_pred = []
        for name, scores in readers.items():
            if name == "Qwen4B_dom":
                x = q4[idx]
            elif scores.ndim == 3:
                x = scores[r, idx]
            else:
                x = scores[idx]
            require(x.shape == (len(idx), C), f"Bad reader {name}")
            reader_pred.append(np.argmax(finite(x, name), axis=1))

        result[prefix + "reader_pred"] = np.column_stack(reader_pred)

        for model in MODELS:
            key = prefix + model + "__"

            # The reference explicitly reuses M3 on sampled singleton M4,
            # including the rare rotation with a blind false merge.
            if layout == "singleton_m1" and model == "M4":
                old = prefix + "M3__"
                for k, v in list(result.items()):
                    if k.startswith(old):
                        result[key + k[len(old):]] = v.copy()
                continue

            fitted = prepare_model(f, blind, model)

            pred, raw = decode(
                module, stage_m, f, blind, fitted,
                capture=layout == "uneven_m4_16",
            )
            result[key + "base"] = pred

            if actual is blind:
                true_pred = pred.copy()
                true_fit = fitted
                true_raw = raw
            else:
                true_fit = prepare_model(f, actual, model)
                true_pred, true_raw = decode(
                    module, stage_m, f, actual, true_fit,
                    capture=layout == "uneven_m4_16",
                )

            result[key + "true"] = true_pred

            if layout == "uneven_m4_16":
                allowed = active_sets(actual["grps"], y)
                known_pred, known_raw = decode(
                    module, stage_m, f, actual, true_fit,
                    allowed=allowed, capture=True,
                )
                require(true_raw is not None and known_raw is not None,
                        "Missing first-pass posterior")

                result[key + "subset"] = known_pred
                result[key + "marginal_hungarian"] = hungarian(
                    true_raw, actual["grps"]
                )
                result[key + "known_hungarian"] = hungarian(
                    known_raw, actual["grps"], allowed
                )

                for group in actual["grps"]:
                    ii = np.asarray(group, dtype=np.int64)
                    require(
                        np.array_equal(
                            np.sort(known_pred[ii]),
                            np.sort(y[ii]),
                        ),
                        "Known-subset oracle violated its support",
                    )

            if layout == "singleton_m1":
                lean = model == "M5"
                suffix = "l" if lean else "f"
                x = singleton_logits(f, blind, lean)

                oof_x = finite(
                    f[f"L_tr_sing_{suffix}"], "training OOF logits"
                )
                oof_y = f["y_tr"]

                t_oof, b_oof = fit_oof_calibrator(oof_x, oof_y)
                t_oracle = fit_temperature(x, y)
                oracle_pred, b_oracle = oracle_prior_milp(x / t_oracle, y)

                map_pred = np.argmax(x, axis=1)
                temp_pred = np.argmax(x / t_oracle, axis=1)

                require(np.array_equal(map_pred, temp_pred),
                        "Positive scalar temperature changed MAP")

                result[key + "map"] = map_pred
                result[key + "oof"] = np.argmax(x / t_oof + b_oof, axis=1)
                result[key + "oracle"] = oracle_pred
                result[key + "calibration"] = np.asarray([
                    t_oof,
                    t_oracle,
                    nll(x, y),
                    nll(x / t_oracle, y),
                    nll(x / t_oof + b_oof, y),
                    np.linalg.norm(b_oof),
                    np.linalg.norm(b_oracle),
                ])

            # Exact grid replay. No reuse of marginals from a different
            # unary matrix or replacement of the B3 terminal potential.
            sweep = [pred]
            for gain in GAINS[1:]:
                simulated, _ = decode(
                    module,
                    stage_m,
                    f,
                    blind,
                    fitted,
                    gain=float(gain),
                    oracle_y=y,
                )
                sweep.append(simulated)

            result[key + "sweep"] = np.asarray(sweep, dtype=np.int16)

            if layout == "full_m18":
                # Paired independent singleton scores on every outer row.
                x = singleton_logits(f, blind, model == "M5")
                pointwise = []
                for gain in GAINS:
                    z = x.copy()
                    z[np.arange(len(y)), y] += gain
                    pointwise.append(np.argmax(z, axis=1))
                result[key + "independent_sweep"] = np.asarray(
                    pointwise, dtype=np.int16
                )

    for k, v in result.items():
        finite(v, f"rotation {r}: {k}")

    return result


def read_cache(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: finite(z[k], f"cache {k}") for k in z.files}


def validate_cache_record(record, r, data, module, splits, n_readers):
    require(int(record["seed"]) == SEEDS[r], "Cached seed mismatch")
    for lay in LAYOUTS:
        key = lay + "__"
        idx, _ = make_layout(module, data, splits[r][2], r, lay)
        require(np.array_equal(record[key + "idx"], idx),
                "Cached layout mismatch")
        require(np.array_equal(record[key + "y"], data["y"][idx]),
                "Cached target mismatch")
        require(record[key + "reader_pred"].shape == (len(idx), n_readers),
                "Cached reader mismatch")

        for model in MODELS:
            k = key + model + "__"
            require(record[k + "sweep"].shape == (len(GAINS), len(idx)),
                    "Cached sensitivity shape mismatch")
            require(np.array_equal(record[k + "sweep"][0], record[k + "base"]),
                    "Zero-gain sensitivity mismatch")

            for suffix in ("base", "true", "sweep"):
                a = record[k + suffix]
                require(((a >= 0) & (a < C)).all(),
                        "Invalid cached prediction")


def collect(records, layout, model):
    prefix = layout + "__"
    key = prefix + model + "__"
    out = []

    for record in records:
        d = {
            "y": record[prefix + "y"],
            "q": record[prefix + "q"],
            "idx": record[prefix + "idx"],
            "ari": float(record[prefix + "ari"]),
            "readers": record[prefix + "reader_pred"],
        }
        d.update({
            k[len(key):]: value
            for k, value in record.items() if k.startswith(key)
        })
        out.append(d)

    return out


def mean_metric(folds, name):
    return float(np.mean([ba(d["y"], d[name]) for d in folds]))


def paired_effect(folds, before, after):
    values = []
    fixed = []
    broken = []

    for d in folds:
        y = d["y"]
        w = ba_weights(y)
        a = d[before] == y
        b = d[after] == y
        values.append(float(w @ b - w @ a))
        fixed.append(float(w @ (~a & b)))
        broken.append(float(w @ (a & ~b)))

    return {
        "before_ba": mean_metric(folds, before),
        "after_ba": mean_metric(folds, after),
        "delta_pp": 100.0 * float(np.mean(values)),
        "fixed_pp": 100.0 * float(np.mean(fixed)),
        "broken_pp": 100.0 * float(np.mean(broken)),
        "paired_sd_pp": 100.0 * float(np.std(values, ddof=1)),
        "wins": int(np.sum(np.asarray(values) > 1e-12)),
        "losses": int(np.sum(np.asarray(values) < -1e-12)),
        "fold_delta_pp": 100.0 * np.asarray(values),
    }


def twin_mask(y, pred, members):
    return (
        (y != pred)
        & np.isin(y, members)
        & np.isin(pred, members)
    )


def clade_metrics(folds):
    result = {}
    for name, members in CLADES.items():
        within = []
        all_errors = []
        recalls = []

        for d in folds:
            y, p = d["y"], d["base"]
            w = ba_weights(y)
            mask = twin_mask(y, p, members)

            within.append(float(w @ mask))
            all_errors.append(float(w @ ((p != y) & np.isin(y, members))))
            recalls.append(recall(y, p, members))

        base = mean_metric(folds, "base")

        result[name] = {
            "members": [EXPECTED_CLASSES[i] for i in members],
            "recall": float(np.mean(recalls)),
            "pure_confusion_gain_pp": 100.0 * float(np.mean(within)),
            "pure_confusion_ceiling_ba": base + float(np.mean(within)),
            "all_member_error_ceiling_ba": base + float(np.mean(all_errors)),
        }

    result["combined_pure_ceiling_ba"] = (
        mean_metric(folds, "base")
        + sum(result[k]["pure_confusion_gain_pp"] for k in CLADES) / 100.0
    )
    result["reference_twin_triad_recall"] = float(np.mean([
        recall(d["y"], d["base"], TRIAD) for d in folds
    ]))
    return result


def reader_metrics(folds, reader_names):
    k = len(reader_names)
    reader_ba = defaultdict(list)
    union_ba = []
    union_with_baseline = []
    unique_lift = defaultdict(list)
    errors = []

    for d in folds:
        y = d["y"]
        w = ba_weights(y)
        correct = d["readers"] == y[:, None]
        errors.append((~correct).astype(np.float64))
        union = correct.any(axis=1)

        union_ba.append(float(w @ union))
        union_with_baseline.append(
            float(w @ (union | (d["base"] == y)))
        )

        for j, name in enumerate(reader_names):
            reader_ba[name].append(float(w @ correct[:, j]))
            unique = correct[:, j] & (correct.sum(axis=1) == 1)
            unique_lift[name].append(float(w @ unique))

    e = np.vstack(errors)
    z = e - e.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(z, axis=0)
    denom = np.outer(norm, norm)

    corr = np.divide(
        z.T @ z,
        denom,
        out=np.zeros((k, k), dtype=np.float64),
        where=denom > 0,
    )

    return {
        "reader_order": list(reader_names),
        "reader_ba": {
            name: float(np.mean(reader_ba[name])) for name in reader_names
        },
        "oracle_union_ba": float(np.mean(union_ba)),
        "oracle_union_with_clean_ba": float(np.mean(union_with_baseline)),
        "unique_reader_rescue_pp": {
            name: 100.0 * float(np.mean(unique_lift[name]))
            for name in reader_names
        },
        "residual_error_pearson": np.clip(corr, -1.0, 1.0),
        "correlation_observations": int(len(e)),
        "constant_error_readers": [
            reader_names[i] for i in range(k) if norm[i] == 0.0
        ],
        "correlation_convention": (
            "Pooled outer-fold row exposures. Constant residual columns "
            "receive zero correlation and are listed explicitly."
        ),
    }


def quartile_metrics(folds):
    result = {}
    total_errors = sum(int(np.sum(d["base"] != d["y"])) for d in folds)
    total_macro_error = 1.0 - mean_metric(folds, "base")

    for q in range(4):
        scores = []
        rows = 0
        errors = 0
        contribution = []

        for d in folds:
            y, p = d["y"], d["base"]
            mask = d["q"] == q
            w = ba_weights(y)
            err = (y != p) & mask

            scores.append(
                ba(y[mask], p[mask]) if mask.any() else ba(y, p)
            )
            rows += int(mask.sum())
            errors += int(err.sum())
            contribution.append(float(w @ err))

        mass = float(np.mean(contribution))
        result[f"Q{q + 1}"] = {
            "mean_fold_ba": float(np.mean(scores)),
            "rows": rows,
            "errors": errors,
            "raw_error_share": errors / max(total_errors, 1),
            "macro_error_share": mass / max(total_macro_error, 1e-15),
            "macro_error_pp": 100.0 * mass,
        }

    require(
        abs(sum(v["macro_error_pp"] for v in result.values())
            - 100.0 * total_macro_error) < 1e-8,
        "Quartile macro error accounting failed",
    )
    return result


def sensitivity_curve(folds, singleton, full):
    curve = []

    for j, gain in enumerate(GAINS):
        grouped_ba = []
        grouped_twin = []
        sampled_ba = []
        sampled_acc = []
        sampled_twin = []
        full_point_ba = []
        full_point_acc = []
        full_point_twin = []

        for d, s, a in zip(folds, singleton, full):
            y, p = d["y"], d["sweep"][j]
            sy, sp = s["y"], s["sweep"][j]
            ay, ap = a["y"], a["independent_sweep"][j]

            grouped_ba.append(ba(y, p))
            grouped_twin.append(recall(y, p, TRIAD))
            sampled_ba.append(ba(sy, sp))
            sampled_acc.append(float(np.mean(sy == sp)))
            sampled_twin.append(recall(sy, sp, TRIAD))
            full_point_ba.append(ba(ay, ap))
            full_point_acc.append(float(np.mean(ay == ap)))
            full_point_twin.append(recall(ay, ap, TRIAD))

        curve.append({
            "gain_log_evidence": float(gain),
            "grouped_ba": float(np.mean(grouped_ba)),
            "grouped_twin_triad_recall": float(np.mean(grouped_twin)),
            "sampled_m1_ba": float(np.mean(sampled_ba)),
            "sampled_m1_accuracy": float(np.mean(sampled_acc)),
            "sampled_m1_twin_triad_recall": float(np.mean(sampled_twin)),
            "all_outer_rows_m1_ba": float(np.mean(full_point_ba)),
            "all_outer_rows_m1_accuracy": float(np.mean(full_point_acc)),
            "all_outer_rows_m1_twin_triad_recall": float(
                np.mean(full_point_twin)
            ),
            "fold_grouped_ba": grouped_ba,
        })

    first = next(
        (j for j, point in enumerate(curve)
         if point["grouped_ba"] >= TARGET),
        None,
    )

    best = int(np.argmax([p["grouped_ba"] for p in curve]))
    chosen = best if first is None else first

    return {
        "curve": curve,
        "target_reached": first is not None,
        "first_crossing": None if first is None else curve[first],
        "previous_grid_point": (
            curve[first - 1] if first is not None and first > 0 else None
        ),
        "best_grid_point": curve[best],
        "accounting_grid_index": chosen,
        "monotone_on_grid": bool(np.all(
            np.diff([p["grouped_ba"] for p in curve]) >= -1e-12
        )),
    }


def required_twin_recall(folds, members):
    """
    Exact conditional accounting identity holding the other classes'
    observed macro-BA contribution fixed.
    """
    non_twin = []
    twin_weight = []

    for d in folds:
        y, p = d["y"], d["base"]
        w = ba_weights(y)
        m = np.isin(y, members)
        non_twin.append(float(w @ ((p == y) & ~m)))
        twin_weight.append(float(w @ m))

    a = float(np.mean(non_twin))
    b = float(np.mean(twin_weight))
    needed = (TARGET - a) / b

    return {
        "non_twin_correct_mass": a,
        "twin_macro_weight": b,
        "required_recall": needed,
        "feasible_with_other_classes_fixed": bool(needed <= 1.0),
        "perfect_twin_ceiling": a + b,
    }


def singleton_calibration(folds):
    v = np.vstack([d["calibration"] for d in folds])
    base = mean_metric(folds, "base")
    raw = mean_metric(folds, "map")
    safe = mean_metric(folds, "oof")
    oracle = mean_metric(folds, "oracle")

    return {
        "deployed_ba": base,
        "independent_map_ba": raw,
        "temperature_only_map_ba": raw,
        "oof_temperature_prior_ba": safe,
        "oracle_temperature_prior_ba": oracle,
        "oof_vs_deployed_pp": 100.0 * (safe - base),
        "oracle_vs_deployed_pp": 100.0 * (oracle - base),
        "oracle_vs_map_pp": 100.0 * (oracle - raw),
        "oof_temperature_mean": float(v[:, 0].mean()),
        "oracle_temperature_mean": float(v[:, 1].mean()),
        "raw_nll": float(v[:, 2].mean()),
        "oracle_temperature_nll": float(v[:, 3].mean()),
        "oof_calibrated_nll": float(v[:, 4].mean()),
        "oracle_method": (
            "Per-fold multinomial NLL temperature followed by a shared "
            "class-offset maximum-BA MILP with a 1e-5 strict margin."
        ),
    }


def first_rescue_partition(folds, grid_index):
    """
    Mutually exclusive accounting of the original model's errors.

    Interventions are evaluated against the same original errors.
    An error is assigned to the first intervention capable of fixing it.

    The residual is separated into:
      6. still wrong under the selected gain, stratified by length
      7. rescued only by the selected gain

    This is descriptive accounting, not causal identification.
    """
    masses = np.zeros(7, dtype=np.float64)
    remaining_q = np.zeros(4, dtype=np.float64)
    exposure_counts = np.zeros(7, dtype=np.int64)

    for d in folds:
        y, p = d["y"], d["base"]
        w = ba_weights(y)
        remaining = p != y
        original = remaining.copy()
        masks = []

        def claim(candidate):
            nonlocal remaining
            mask = remaining & candidate
            masks.append(mask)
            remaining = remaining & ~mask

        claim(d["true"] == y)

        claim(
            d["subset"] == y
            if "subset" in d else np.zeros(len(y), dtype=bool)
        )

        pure = np.zeros(len(y), dtype=bool)
        for members in CLADES.values():
            pure |= twin_mask(y, p, members)
        claim(pure)

        claim(
            d["oracle"] == y
            if "oracle" in d else np.zeros(len(y), dtype=bool)
        )

        claim((d["readers"] == y[:, None]).any(axis=1))

        simulated_correct = d["sweep"][grid_index] == y
        unresolved = remaining & ~simulated_correct
        signal_only = remaining & simulated_correct

        masks.extend([unresolved, signal_only])

        membership = np.sum(np.stack(masks), axis=0)
        require(
            np.array_equal(membership, original.astype(int)),
            "First-rescue partition overlaps or misses errors",
        )

        for j, mask in enumerate(masks):
            masses[j] += float(w @ mask) / len(folds)
            exposure_counts[j] += int(mask.sum())

        for q in range(4):
            remaining_q[q] += (
                float(w @ (unresolved & (d["q"] == q))) / len(folds)
            )

    base = mean_metric(folds, "base")
    gap = max(TARGET - base, 0.0)

    require(abs(masses.sum() - (1.0 - base)) < 1e-10,
            "Error mass failed to reconcile")

    # Allocate the target gap by the declared rescue order. Unresolved
    # mass is assigned last and is explicitly not a demonstrated lift.
    need = gap
    budget = np.zeros(7, dtype=np.float64)
    for j in (0, 1, 2, 3, 4, 6, 5):
        budget[j] = min(masses[j], need)
        need = max(0.0, need - budget[j])

    require(abs(budget.sum() - gap) < 1e-10,
            "Target gap failed to reconcile")

    return {
        "base_ba": base,
        "target_ba": TARGET,
        "target_gap_pp": 100.0 * gap,
        "total_error_pp": 100.0 * float(masses.sum()),
        "priority": [BUCKETS[i] for i in (0, 1, 2, 3, 4, 6, 5)],
        "buckets": {
            name: {
                "exclusive_error_mass_pp": 100.0 * float(masses[i]),
                "target_budget_pp": 100.0 * float(budget[i]),
                "row_exposures": int(exposure_counts[i]),
            }
            for i, name in enumerate(BUCKETS)
        },
        "unresolved_by_length_pp": {
            f"Q{q + 1}": 100.0 * float(remaining_q[q]) for q in range(4)
        },
        "unresolved_target_pp": 100.0 * float(budget[5]),
        "accounting_check_pp": 100.0 * float(budget.sum() - gap),
    }


def summarize(records, reader_names, historical):
    result = {}

    for model in MODELS:
        all_folds = {
            lay: collect(records, lay, model) for lay in LAYOUTS
        }
        singleton = all_folds["singleton_m1"]
        full = all_folds["full_m18"]
        result[model] = {}

        for lay, folds in all_folds.items():
            scores = np.asarray([
                ba(d["y"], d["base"]) for d in folds
            ])
            base = float(scores.mean())
            hist = historical["models"][MODEL_KEYS[model]][lay]

            curve = sensitivity_curve(folds, singleton, full)

            require(
                abs(curve["curve"][0]["grouped_ba"] - base) < 1e-12,
                f"Zero-gain mismatch for {model}/{lay}",
            )

            entry = {
                "n_rotations": len(folds),
                "baseline_ba": base,
                "baseline_sd": float(scores.std(ddof=1)),
                "fold_ba": scores,
                "historical_dev_ba": float(hist["mean_ba_pct"]) / 100.0,
                "historical_delta_pp": (
                    100.0 * base - float(hist["mean_ba_pct"])
                ),
                "target_gap_pp": 100.0 * (TARGET - base),
                "fraction_of_errors_to_remove": (
                    max(0.0, TARGET - base) / max(1.0 - base, 1e-15)
                ),
                "01_clustering": {
                    **paired_effect(folds, "base", "true"),
                    "mean_ari": float(np.mean([d["ari"] for d in folds])),
                },
                "02_subset": None,
                "03_twins": clade_metrics(folds),
                "04_calibration": None,
                "05_readers": reader_metrics(folds, reader_names),
                "06_length": quartile_metrics(folds),
                "07_sensitivity": curve,
                "conditional_twin_requirement": {
                    "reference_triad": required_twin_recall(folds, TRIAD),
                    "all_requested_clades": required_twin_recall(
                        folds, TWIN_IDS
                    ),
                },
                "exclusive_waterfall": first_rescue_partition(
                    folds, curve["accounting_grid_index"]
                ),
            }

            if lay == "uneven_m4_16":
                entry["02_subset"] = {
                    "matched_first_pass_hungarian": paired_effect(
                        folds, "marginal_hungarian", "known_hungarian"
                    ),
                    "refined_known_subset_vs_true_groups": paired_effect(
                        folds, "true", "subset"
                    ),
                    "marginal_model": (
                        "LOO-EM with permanent"
                        if model == "M3" else "Exact B3"
                    ),
                    "interpretation": (
                        "The matched first-pass comparison holds unary "
                        "scores and Hungarian decision rule fixed. "
                        "The refined comparison also changes the final "
                        "utility to support-constrained Hungarian."
                    ),
                }

            if lay == "singleton_m1":
                entry["04_calibration"] = singleton_calibration(folds)

            result[model][lay] = entry

    return result


def pct(x):
    return f"{100.0 * float(x):.2f}%"


def pp(x):
    return f"{float(x):+.2f}"


def md_table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(v) for v in row) + " |" for row in rows),
    ])


def report(summary):
    models = summary["models"]
    output = [
        "# Stage M — Oracle regret waterfall",
        "",
        "Twenty prompt-disjoint rotations. Scores are mean fold balanced "
        "accuracy unless explicitly marked otherwise.",
        "",
        "**Target 90.00%.** Oracle results use held-out labels only for "
        "diagnosis. They are ineligible as deployment estimates.",
        "",
        f"Phase 2 artifact present | "
        f"**{summary['phase2_present']}**",
        "",
        f"Reference parity | **{summary['baseline_parity']['status']}**",
        "",
        "## Clean baselines",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in LAYOUTS:
            x = models[model][lay]
            rows.append([
                model,
                SHORT[lay],
                pct(x["baseline_ba"]),
                pct(x["historical_dev_ba"]),
                f"{x['target_gap_pp']:.2f}",
                pct(x["fraction_of_errors_to_remove"]),
            ])

    output += [
        md_table(
            ["Model", "Layout", "Replay BA", "Historical BA",
             "Gap (pp)", "Errors to remove"],
            rows,
        ),
        "",
        "The historical 80.10% full score is M3. The historical 71.94% "
        "Uneven score is M4. The pilot is independently audited as a reader.",
        "",
        "## 1. Blind SNN clustering",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in LAYOUTS:
            x = models[model][lay]["01_clustering"]
            rows.append([
                model, SHORT[lay], f"{x['mean_ari']:.5f}",
                pct(x["before_ba"]), pct(x["after_ba"]),
                pp(x["delta_pp"]), f"{x['fixed_pp']:.2f}",
                f"{x['broken_pp']:.2f}",
            ])

    output += [
        md_table(
            ["Model", "Layout", "ARI", "Blind", "True groups",
             "Net pp", "Fixed pp", "Broken pp"],
            rows,
        ),
        "",
        "The true-group branch recomputes group-dependent features using "
        "only the visible rows. Cohesion remains text-derived.",
        "",
        "## 2. Incomplete-subset uncertainty",
        "",
    ]

    rows = []
    for model in MODELS:
        x = models[model]["uneven_m4_16"]["02_subset"]
        a = x["matched_first_pass_hungarian"]
        b = x["refined_known_subset_vs_true_groups"]
        rows.append([
            model, pct(a["before_ba"]), pct(a["after_ba"]),
            pp(a["delta_pp"]), pct(b["after_ba"]), pp(b["delta_pp"]),
        ])

    output += [
        md_table(
            ["Model", "Unknown S", "Known S", "Matched Δ pp",
             "Refined known S", "Refined Δ pp"],
            rows,
        ),
        "",
        "The matched comparison uses the same first-pass unary matrix and "
        "Hungarian decision rule. Conditioning on the exact active set "
        "makes the B3 subset potential constant.",
        "",
        "## 3. Pure twin-clade ambiguity",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in LAYOUTS:
            x = models[model][lay]["03_twins"]
            rows.append([
                model, SHORT[lay],
                pct(x["reference_twin_triad_recall"]),
                *[
                    f"{x[k]['pure_confusion_gain_pp']:.2f}"
                    for k in CLADES
                ],
                pct(x["combined_pure_ceiling_ba"]),
            ])

    output += [
        md_table(
            ["Model", "Layout", "Triad recall", "Fable/GLM/Kimi pp",
             "Gemini pp", "GPT pp", "Combined ceiling"],
            rows,
        ),
        "",
        "Pure confusion requires both the prediction and truth to belong "
        "to the same requested clade. Cross-clade errors remain untouched.",
        "",
        "## 4. Singleton calibration",
        "",
    ]

    rows = []
    for model in MODELS:
        x = models[model]["singleton_m1"]["04_calibration"]
        rows.append([
            model, pct(x["deployed_ba"]), pct(x["independent_map_ba"]),
            pct(x["temperature_only_map_ba"]),
            pct(x["oof_temperature_prior_ba"]),
            pct(x["oracle_temperature_prior_ba"]),
            pp(x["oof_vs_deployed_pp"]),
            pp(x["oracle_vs_deployed_pp"]),
        ])

    output += [
        md_table(
            ["Model", "Deployed", "MAP", "T only", "Train OOF",
             "Oracle T + prior", "OOF Δ pp", "Oracle Δ pp"],
            rows,
        ),
        "",
        "Positive scalar temperature preserves MAP rankings. Class offsets "
        "can change rankings. The oracle MILP optimizes empirical BA on "
        "the sampled singleton fold and is strictly diagnostic.",
        "",
        "## 5. Cross-reader complementarity",
        "",
    ]

    reader_names = summary["reader_order"]
    rows = []

    for lay in LAYOUTS:
        x = models["M4"][lay]["05_readers"]
        rows.append([
            SHORT[lay],
            *[pct(x["reader_ba"][n]) for n in reader_names],
            pct(x["oracle_union_ba"]),
            pct(x["oracle_union_with_clean_ba"]),
        ])

    output += [
        md_table(
            ["Layout", *reader_names, "Reader union", "Union + M4"],
            rows,
        ),
        "",
        "Reader scores are independent unary MAP predictions. The Markov "
        "reader uses the rotation-specific unary archive. The Qwen4B "
        "reader uses the reference fold-local Z640 adapter.",
        "",
    ]

    for lay in LAYOUTS:
        x = models["M4"][lay]["05_readers"]
        matrix = x["residual_error_pearson"]
        rows = [
            [name, *[f"{v:.3f}" for v in row]]
            for name, row in zip(reader_names, matrix)
        ]

        output += [
            f"### {SHORT[lay]} residual error correlations",
            "",
            md_table(["Reader", *reader_names], rows),
            "",
        ]

    output += [
        "## 6. Length-quartile waterfall",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in LAYOUTS:
            x = models[model][lay]["06_length"]
            for q, v in x.items():
                rows.append([
                    model, SHORT[lay], q,
                    pct(v["mean_fold_ba"]),
                    v["errors"], pct(v["raw_error_share"]),
                    pct(v["macro_error_share"]),
                    f"{v['macro_error_pp']:.2f}",
                ])

    output += [
        md_table(
            ["Model", "Layout", "Q", "BA", "Errors",
             "Raw share", "Macro share", "Error pp"],
            rows,
        ),
        "",
        "Quartiles use training-fold word-count cuts with right-inclusive "
        "boundaries. Macro error contributions reconcile exactly to "
        "100% minus the baseline BA.",
        "",
        "## 7. Phase 2 sensitivity",
        "",
        "The intervention adds correct-class log evidence to frozen "
        "unaries and reruns the complete decoder at each tested gain. "
        "The first crossing is exact on the declared grid. Future reader "
        "accuracy alone cannot identify a unique contextual threshold.",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in ("full_m18", "uneven_m4_16"):
            x = models[model][lay]
            c = x["07_sensitivity"]["first_crossing"]
            requirement = x["conditional_twin_requirement"]["reference_triad"]

            if c is None:
                rows.append([
                    model, SHORT[lay], "Unreached", "—", "—",
                    "—", "—", "—",
                    pct(requirement["required_recall"]),
                ])
            else:
                rows.append([
                    model, SHORT[lay],
                    f"{c['gain_log_evidence']:.2f}",
                    pct(c["grouped_ba"]),
                    pct(c["sampled_m1_ba"]),
                    pct(c["all_outer_rows_m1_accuracy"]),
                    pct(c["all_outer_rows_m1_twin_triad_recall"]),
                    pct(c["grouped_twin_triad_recall"]),
                    pct(requirement["required_recall"]),
                ])

    output += [
        md_table(
            ["Model", "Layout", "Gain", "Grouped BA", "Sampled m1 BA",
             "All-row m1 Acc", "All-row m1 twin recall",
             "Grouped twin recall", "Twin-only requirement"],
            rows,
        ),
        "",
        "A twin-only requirement above 100% proves that correcting the "
        "reference triad alone cannot close the gap while other class "
        "recalls stay fixed.",
        "",
        "### M4 sensitivity grid",
        "",
    ]

    full = models["M4"]["full_m18"]["07_sensitivity"]["curve"]
    uneven = models["M4"]["uneven_m4_16"]["07_sensitivity"]["curve"]

    rows = []
    for a, b in zip(full, uneven):
        rows.append([
            f"{a['gain_log_evidence']:.2f}",
            pct(a["all_outer_rows_m1_ba"]),
            pct(a["all_outer_rows_m1_twin_triad_recall"]),
            pct(a["grouped_ba"]),
            pct(b["grouped_ba"]),
        ])

    output += [
        md_table(
            ["Gain", "Independent m1 BA", "m1 twin recall",
             "Full BA", "Uneven BA"],
            rows,
        ),
        "",
        "## Exclusive regret accounting",
        "",
        "Each baseline error is credited once using the declared "
        "first-rescue priority. Gross oracle rescue and net BA change "
        "answer different questions. Length and sensitivity describe "
        "the residual after the first five rescue tests.",
        "",
    ]

    rows = []
    for model in MODELS:
        for lay in LAYOUTS:
            x = models[model][lay]["exclusive_waterfall"]
            rows.append([
                model,
                SHORT[lay],
                *[
                    f"{x['buckets'][b]['exclusive_error_mass_pp']:.2f}"
                    for b in BUCKETS
                ],
                f"{x['total_error_pp']:.2f}",
                f"{x['target_gap_pp']:.2f}",
            ])

    output += [
        md_table(
            ["Model", "Layout", "SNN", "Subset", "Twins", "Cal",
             "Union", "Residual", "Signal", "Error pp", "Gap pp"],
            rows,
        ),
        "",
        "The JSON includes a separate priority-capped 90% target budget, "
        "paired losses, individual fold scores and unresolved quartile mass.",
        "",
        "## Phase 2 recommendations — gpt-6.3-astra",
        "",
    ]

    m4u = models["M4"]["uneven_m4_16"]
    m4f = models["M4"]["full_m18"]
    m4s = models["M4"]["singleton_m1"]
    subset = m4u["02_subset"]["matched_first_pass_hungarian"]
    clade = m4u["03_twins"]
    reader = m4u["05_readers"]
    cal = m4s["04_calibration"]

    q = max(
        m4u["06_length"],
        key=lambda k: m4u["06_length"][k]["macro_error_pp"],
    )

    ranked_readers = sorted(
        reader["unique_reader_rescue_pp"].items(),
        key=lambda x: -x[1],
    )

    output += [
        f"1. **Re-evaluate the full-depth Qwen reader immediately.** "
        f"M4 currently needs {m4f['target_gap_pp']:.2f} pp on full "
        f"groups and {m4u['target_gap_pp']:.2f} pp on Uneven. "
        "Use the same 20 folds, paired singleton controls, and frozen "
        "Category-1 input contract.",
        "",
        f"2. **Prioritize incomplete-group recovery according to its "
        f"measured ceiling.** Revealing the active set changes the M4 "
        f"matched Hungarian score by {pp(subset['delta_pp'])} pp. "
        "Evaluate presence priors and absent-twin specialists on inner "
        "validation folds before admitting them.",
        "",
        f"3. **Separate twin discrimination from general recognition.** "
        f"Perfect within-clade resolution reaches "
        f"{pct(clade['combined_pure_ceiling_ba'])} on Uneven. "
        "Measure cross-clade errors separately when selecting Phase 2 "
        "training examples.",
        "",
        f"4. **Target {q} passages.** They contribute "
        f"{m4u['06_length'][q]['macro_error_pp']:.2f} pp of M4's "
        "Uneven macro error. Compare length-stratified sampling and "
        "crop policies using the same held-out prompts.",
        "",
        f"5. **Select additional readers by unique rescue.** "
        f"{ranked_readers[0][0]} supplies the largest unique unary "
        f"rescue at {ranked_readers[0][1]:.2f} pp. Recompute this ranking "
        "after the full-depth reader lands, then validate fusion gains "
        "using training-only fitted weights.",
        "",
        f"6. **Keep calibration evidence-based.** The fold-safe "
        f"singleton adjustment changes BA by "
        f"{pp(cal['oof_vs_deployed_pp'])} pp. "
        "Require paired improvement before changing deployment calibration.",
        "",
        "## Reproducibility",
        "",
        f"- Rotation seeds `{SEEDS}`",
        f"- NumPy `{np.__version__}`, SciPy `{scipy.__version__}`, "
        f"scikit-learn `{sklearn.__version__}`",
        f"- Cached rotations reused `{summary['cache_hits']}/20`",
        f"- Elapsed through analysis `{summary['elapsed_sec']:.2f}s`",
        "- Pickle disabled on every archive load",
        "- Native permanent compilation disabled",
        "- All numeric outputs checked for finiteness",
        "",
        "Rotation samples overlap. Fold variability is descriptive and "
        "must not be interpreted as 20 independent experiments.",
        "",
    ]

    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    require(__debug__, "Run Python without -O so reference assertions remain active")
    require(REFERENCE.is_file(), f"Missing {REFERENCE}")
    require(DEV_SUMMARY.is_file(), f"Missing {DEV_SUMMARY}")

    for name in REQUIRED_FILES:
        require((RES / name).is_file(), f"Missing {RES / name}")

    source = REFERENCE.read_text(encoding="utf-8-sig")
    scratch_line = source.splitlines()[679]
    require("scratch =" in scratch_line, "Reference train path changed")
    scratch = Path(ast.literal_eval(scratch_line.split("=", 1)[1].strip()))

    train_path = args.train_csv
    if train_path is None:
        train_path = (
            ROOT / "train.csv"
            if (ROOT / "train.csv").exists()
            else scratch / "train.csv"
        )

    require(train_path.is_file(), f"Missing train.csv at {train_path}")

    print("[1/5] Checking CPU-only reference and input alignment", flush=True)

    module, stage_m, config = bootstrap()
    data = read_train(train_path)
    splits = make_splits(config, data)
    readers = load_readers(data, splits)

    with DEV_SUMMARY.open("r", encoding="utf-8-sig") as f:
        historical = json.load(f)

    require(historical["n_rotations"] == 20, "Invalid historical run count")
    require(historical["rotation_seeds"] == SEEDS,
            "Historical rotation order mismatch")
    require(historical["eval_mode"] == "dev",
            "Expected the historical dev baseline")

    print("[2/5] Verifying cache provenance", flush=True)

    cache_key, manifest, versions = fingerprint(train_path)
    cache_dir = RES / ".stage_m_oracle_cache" / cache_key
    records = [None] * len(SEEDS)
    wanted = set()

    for r, seed in enumerate(SEEDS):
        path = cache_dir / f"rotation_{r:02d}_seed_{seed}.npz"

        if path.exists() and not args.refresh:
            try:
                rec = read_cache(path)
                validate_cache_record(
                    rec, r, data, module, splits, len(readers)
                )
                records[r] = rec
                continue
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                print(f"  Cache rejected for seed {seed}: {exc}", flush=True)

        wanted.add(r)

    cache_hits = len(SEEDS) - len(wanted)

    print(
        f"[3/5] {cache_hits}/20 cache hits, "
        f"{len(wanted)} exact rotations to compute",
        flush=True,
    )

    checks_file = cache_dir / "self_tests.json"

    if wanted or not checks_file.exists():
        print("  Running repository numerical self-tests", flush=True)
        self_tests = stage_m.run_stage_m_self_tests()

        require(self_tests["status"] == "PASS", "Stage M self-tests failed")
        require(
            self_tests["unavailable_peer_1e6_corruption_err"] == 0.0,
            "Unavailable-peer invariance failed",
        )
        require(
            self_tests["b3_exact_mvn_dp_vs_bruteforce_err"] <= 1e-12,
            "B3 brute-force parity failed",
        )
        check_tree(self_tests)
        atomic_text(
            checks_file,
            json.dumps(
                self_tests, indent=2, allow_nan=False, default=json_default
            ) + "\n",
        )
    else:
        self_tests = json.loads(checks_file.read_text(encoding="utf-8"))
        check_tree(self_tests)
        require(self_tests["status"] == "PASS", "Invalid cached self-tests")

    if wanted:
        print(
            "  Cold replay includes exact NumPy B3 and SNR re-decoding. "
            "The first run may take substantially longer than 60 seconds.",
            flush=True,
        )

        def visit(f):
            r = int(f["rot_i"])
            begin = time.perf_counter()
            print(f"  Rotation {r + 1}/20, seed {SEEDS[r]}", flush=True)

            rec = run_rotation(module, stage_m, f, data, readers)
            validate_cache_record(
                rec, r, data, module, splits, len(readers)
            )

            path = cache_dir / f"rotation_{r:02d}_seed_{SEEDS[r]}.npz"
            atomic_npz(path, rec)
            records[r] = rec

            print(
                f"    Saved verified rotation in "
                f"{time.perf_counter() - begin:.2f}s",
                flush=True,
            )

        module.fit_clean_rotations(
            str(RES), data, splits, wanted, visit
        )

    require(all(x is not None for x in records), "Missing completed rotations")
    require(sys.modules.get("torch") is None, "PyTorch unexpectedly loaded")

    print("[4/5] Computing paired diagnostics and exclusive regret", flush=True)

    results = summarize(records, list(readers), historical)

    extra = [f for f in OPTIONAL_FILES if (RES / f).exists()]
    deviations = {
        model: {
            lay: results[model][lay]["historical_delta_pp"]
            for lay in LAYOUTS
        }
        for model in MODELS
    }

    max_deviation = max(
        abs(value)
        for by_layout in deviations.values()
        for value in by_layout.values()
    )

    if extra:
        parity_status = "Changed reader portfolio"
    elif max_deviation <= 0.0050001:
        parity_status = "Matches historical rounding"
    else:
        parity_status = "REVIEW REQUIRED — historical score mismatch"

    summary = {
        "schema_version": CACHE_SCHEMA,
        "stage": "Stage M oracle regret audit",
        "target_ba": TARGET,
        "n_rotations": len(SEEDS),
        "rotation_seeds": SEEDS,
        "classes": data["classes"],
        "reader_order": list(readers),
        "phase2_present": (RES / FULL_FILE).exists(),
        "optional_artifacts_present": extra,
        "reference_sha256": REFERENCE_SHA256,
        "input_sha256": manifest,
        "cache_key": cache_key,
        "cache_hits": cache_hits,
        "versions": versions,
        "archive_members_inspected_this_run": OBSERVED_ARCHIVES,
        "self_tests": self_tests,
        "baseline_parity": {
            "status": parity_status,
            "max_abs_delta_pp": max_deviation,
            "delta_pp": deviations,
            "historical_elapsed_sec": historical["elapsed_sec"],
            "historical_dp_backend": historical[
                "timing_and_dp_telemetry"
            ]["dp_kernel_telemetry"]["backend"],
        },
        "protocol": {
            "layout_indices": LAYOUTS,
            "sampler_seed": "rotation_index * 31 + layout_index",
            "shuffle_seed": (
                "900001 + 173 * (rotation_index * 53 + layout_index)"
            ),
            "quartile_definition": (
                "max(5, whitespace word count), training-fold "
                "25/50/75 percentiles, np.digitize(right=True)"
            ),
            "aggregation": "Unweighted mean of 20 outer-fold macro BAs",
            "category": 1,
            "allow_pickle": False,
            "native_dp": stage_m._NATIVE_DP_LIB is not None,
            "torch_imported": False,
            "b3_tau": TAU,
            "oracle_gain_grid": GAINS,
            "sensitivity_intervention": (
                "Correct-class log-evidence increment on fixed fused "
                "unaries. Multiply by 0.55 for multirow groups. Preserve "
                "the fitted Gram potential and rerun all refinement passes."
            ),
            "pilot_role": (
                "Independent reader diagnostic. Historical clean baseline "
                "remains unchanged unless a reference auto-plug file exists."
            ),
            "markov_role": "rot20_logp_unary_unifiedABCD",
            "qwen4b_role": "Fold-local Z640 domain adapter",
            "accounting": (
                "First-rescue partition of baseline classification errors. "
                "The gap budget is priority-capped. Standalone oracle "
                "effects, length and SNR sensitivity are not independent "
                "causal effects."
            ),
        },
        "folds": [
            {
                "rotation": r,
                "seed": SEEDS[r],
                "train_indices": tr,
                "validation_indices": va,
                "test_indices": te,
                "quartile_cuts": records[r]["cuts"],
                "visible_shuffled_indices": {
                    lay: records[r][lay + "__idx"] for lay in LAYOUTS
                },
            }
            for r, (tr, va, te) in enumerate(splits)
        ],
        "models": results,
        "all_numeric_outputs_finite": True,
        "elapsed_sec": time.perf_counter() - START,
    }

    summary["under_60_seconds_through_analysis"] = (
        summary["elapsed_sec"] < 60.0
    )

    check_tree(summary)

    payload = json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
        default=json_default,
    ) + "\n"

    markdown = report(summary)
    require(markdown.strip(), "Empty Markdown report")
    require(len(json.loads(payload)["models"]) == 3,
            "JSON serialization verification failed")

    print("[5/5] Writing validated JSON and Markdown", flush=True)

    atomic_text(OUT_JSON, payload)
    atomic_text(OUT_MD, markdown)

    require(OUT_JSON.is_file() and OUT_JSON.stat().st_size > 0,
            "JSON output missing")
    require(OUT_MD.is_file() and OUT_MD.stat().st_size > 0,
            "Markdown output missing")

    print()
    print("Model       m=18       Uneven       m=1")
    for model in MODELS:
        row = results[model]
        print(
            f"{model:<8}"
            f"{pct(row['full_m18']['baseline_ba']):>10}"
            f"{pct(row['uneven_m4_16']['baseline_ba']):>13}"
            f"{pct(row['singleton_m1']['baseline_ba']):>10}"
        )

    print()
    print(f"Reference parity: {parity_status}")
    print(f"Elapsed: {time.perf_counter() - START:.2f}s")
    print(f"JSON: {OUT_JSON}")
    print(f"Markdown: {OUT_MD}")

    if not extra and max_deviation > 0.0050001:
        print(
            "WARNING: The replay differs from the recorded baseline. "
            "Inspect provenance and numerical parity before using the "
            "results for a scientific claim.",
            file=sys.stderr,
        )
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())