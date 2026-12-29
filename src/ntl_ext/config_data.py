"""
Environment setup, Kaggle/Drive dataset loading, leak-free 55/25/20 splitting,
and official evaluation metrics matching MIE1517 Name That LLM benchmarks.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

LAB_MAP: Dict[str, str] = {
    "gpt": "OpenAI",
    "gemini": "Google",
    "claude": "Anthropic",
    "qwen": "Qwen",
    "glm": "ZAI",
    "kimi": "Moonshot",
}


def get_labs(model_names: Sequence[str]) -> np.ndarray:
    """Map model identifiers to their 6 frontier lab names."""
    out = []
    for name in model_names:
        m = re.match(r"[a-z]+", str(name).lower())
        prefix = m.group() if m else str(name)
        out.append(LAB_MAP.get(prefix, prefix))
    return np.asarray(out, dtype=object)


def normalize_text(text: str) -> str:
    """Whitespace-normalized lowercase text key for strict train/pool deduplication."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


@dataclass
class EnvConfig:
    in_colab: bool
    drive_cache: Optional[str]
    feat_dir: str
    traj_persist_dir: str
    traj_scratch_dir: str
    kagglehub_cache: str
    hf_home: str
    device: str
    native_bf16: bool
    vram_gb: float
    drive_free_gb: float
    scratch_free_gb: float


def _disk_free_gb(path: str) -> float:
    try:
        os.makedirs(path, exist_ok=True)
        return shutil.disk_usage(path).free / (1024 ** 3)
    except Exception:
        return 0.0


def setup_environment(
    cache_hf_on_drive: bool = True,
    mount_drive: bool = True,
    local_root: str = ".dev/run",
) -> EnvConfig:
    """
    Configure Google Colab Drive persistence, Colab Secrets (when in web Colab),
    and GPU/disk diagnostics. Works seamlessly in:
      - Google Colab web UI (auto Drive mount + Colab Secrets)
      - Official VS Code `Google.colab` extension (detects already-mounted Drive
        or falls back cleanly to `/content` + env credentials)
      - Local workstation / CPU smoke testing
    """
    in_colab = False
    try:
        import google.colab  # type: ignore
        in_colab = True
    except ImportError:
        in_colab = False

    # 1. Load secrets from Colab userdata if available (never echoes values)
    if in_colab:
        try:
            from google.colab import userdata  # type: ignore

            loaded = []
            for key in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "HF_TOKEN"):
                if key not in os.environ:
                    try:
                        val = userdata.get(key)
                        if val:
                            os.environ[key] = val.strip()
                            loaded.append(key)
                    except Exception:
                        pass
            if loaded:
                print(f"[Secrets] Loaded from Colab userdata: {loaded}")
        except Exception:
            print(
                "[Secrets] Colab userdata unavailable (normal inside VS Code Google.colab extension). "
                "Using existing env vars, ~/.kaggle/kaggle.json, or cached Drive datasets."
            )

    if "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ:
        kdir = os.path.expanduser("~/.kaggle")
        os.makedirs(kdir, exist_ok=True)
        kjson = os.path.join(kdir, "kaggle.json")
        if not os.path.exists(kjson):
            with open(kjson, "w", encoding="utf-8") as f:
                json.dump(
                    {"username": os.environ["KAGGLE_USERNAME"], "key": os.environ["KAGGLE_KEY"]},
                    f,
                )
            try:
                os.chmod(kjson, 0o600)
            except Exception:
                pass

    # 2. Mount / detect Google Drive cache
    drive_cache = None
    if in_colab:
        drive_my = "/content/drive/MyDrive"
        if mount_drive and not os.path.exists(drive_my):
            try:
                from google.colab import drive  # type: ignore

                drive.mount("/content/drive")
            except Exception as exc:
                print(
                    f"[Drive] drive.mount() skipped/failed ({exc}). "
                    "In VS Code, run Command Palette -> 'Colab: Mount Google Drive to Server' "
                    "if you want Drive persistence; falling back to /content cache."
                )
        if os.path.exists(drive_my):
            drive_cache = os.path.join(drive_my, "name_that_llm_cache")
            os.makedirs(drive_cache, exist_ok=True)

    base_cache = drive_cache if drive_cache else os.path.abspath(local_root)
    feat_dir = os.path.join(base_cache, "features")
    traj_persist_dir = os.path.join(base_cache, "trajectory_probing")
    kagglehub_cache = os.environ.get("KAGGLEHUB_CACHE", os.path.join(base_cache, "kaggle_cache"))
    hf_home = os.environ.get(
        "HF_HOME",
        os.path.join(drive_cache, "hf_cache") if (drive_cache and cache_hf_on_drive) else os.path.join(base_cache, "hf_cache"),
    )

    os.environ["KAGGLEHUB_CACHE"] = kagglehub_cache
    os.environ["HF_HOME"] = hf_home

    # Large raw 4096-D progression shards go to fast local SSD (/content) on Colab
    # unless Drive has ample free space (>= 30 GB).
    drive_free_gb = _disk_free_gb(drive_cache) if drive_cache else 0.0
    if in_colab:
        traj_scratch_dir = "/content/traj_shards"
    else:
        traj_scratch_dir = os.path.join(base_cache, "traj_shards")
    scratch_free_gb = _disk_free_gb(traj_scratch_dir)

    for d in (feat_dir, traj_persist_dir, traj_scratch_dir, kagglehub_cache, hf_home):
        os.makedirs(d, exist_ok=True)

    # 3. GPU diagnostics
    device, native_bf16, vram_gb = "cpu", False, 0.0
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / 1e9
            native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
            print(
                f"[GPU] {props.name} | VRAM={vram_gb:.1f} GB | native_bf16={native_bf16} "
                f"| Drive={drive_cache or 'disabled'} ({drive_free_gb:.1f} GB free) "
                f"| Scratch={traj_scratch_dir} ({scratch_free_gb:.1f} GB free)"
            )
        else:
            print(f"[CPU] No CUDA GPU detected | cache={base_cache}")
    except ImportError:
        print(f"[CPU] PyTorch not installed | cache={base_cache}")

    return EnvConfig(
        in_colab=in_colab,
        drive_cache=drive_cache,
        feat_dir=feat_dir,
        traj_persist_dir=traj_persist_dir,
        traj_scratch_dir=traj_scratch_dir,
        kagglehub_cache=kagglehub_cache,
        hf_home=hf_home,
        device=device,
        native_bf16=native_bf16,
        vram_gb=vram_gb,
        drive_free_gb=drive_free_gb,
        scratch_free_gb=scratch_free_gb,
    )


def _find_first(patterns: Iterable[str]) -> Optional[str]:
    for pat in patterns:
        hits = sorted(glob.glob(os.path.expanduser(pat), recursive=True))
        if hits:
            return hits[0]
    return None


def load_competition_data(env: EnvConfig) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], str]:
    """Load official Kaggle `name-that-llm` train.csv (and test.csv if present)."""
    search_pats = [
        f"{env.kagglehub_cache}/competitions/name-that-llm*/train.csv",
        "~/.cache/kagglehub/competitions/name-that-llm*/train.csv",
    ]
    if env.drive_cache:
        search_pats.append(f"{env.drive_cache}/**/train.csv")

    hit = _find_first(search_pats)
    if hit:
        comp_dir = os.path.dirname(hit)
        print(f"[Data] Competition cache hit: {comp_dir}")
    else:
        import kagglehub  # type: ignore

        try:
            comp_dir = kagglehub.competition_download("name-that-llm")
        except Exception:
            kagglehub.login()
            comp_dir = kagglehub.competition_download("name-that-llm")
        print(f"[Data] Downloaded competition dataset: {comp_dir}")

    train_df = pd.read_csv(os.path.join(comp_dir, "train.csv")).reset_index(drop=True)
    test_path = os.path.join(comp_dir, "test.csv")
    test_df = pd.read_csv(test_path).reset_index(drop=True) if os.path.exists(test_path) else None
    print(
        f"[Data] train.csv: {len(train_df):,} rows | "
        f"{train_df['model'].nunique()} models | {train_df['prompt_id'].nunique()} prompts"
    )
    return train_df, test_df, comp_dir


def make_split_55_25_20(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reproduce exact leak-free 55 / 25 / 20 prompt-grouped split from `name_that_llm.ipynb` Cell 10C:
      - tr55_idx: 1,457 passages (81 prompts)
      - va25_idx:   684 passages (38 prompts)
      - te20_idx:   558 passages (31 unseen prompts, strictly untouched)
    """
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_orig, va25_idx = next(gss1.split(df, groups=df["prompt_id"]))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.268, random_state=seed)
    rel_tr, rel_te = next(gss2.split(df.iloc[tr_orig], groups=df["prompt_id"].iloc[tr_orig]))
    tr55_idx, te20_idx = tr_orig[rel_tr], tr_orig[rel_te]

    p_tr = set(df["prompt_id"].iloc[tr55_idx])
    p_va = set(df["prompt_id"].iloc[va25_idx])
    p_te = set(df["prompt_id"].iloc[te20_idx])
    assert len(p_tr & p_va) == 0 and len(p_tr & p_te) == 0 and len(p_va & p_te) == 0, "Prompt overlap detected!"
    return tr55_idx, va25_idx, te20_idx


def load_full_open_pool(
    env: EnvConfig,
    train_df: pd.DataFrame,
    max_rows: Optional[int] = None,
    kimi_reasoning_high: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load & hygiene-filter the external Community Open Pool (`crtproduction/name-that-llm-open-pool`):
      1. Filter to the 18 competition models.
      2. Keep `gen_reasoning == "high"` for `kimi-k3` (matching competition harness).
      3. Deduplicate on `(prompt_canon, model)` keeping highest `match_weight`.
      4. Deduplicate normalized text and remove ANY passage overlapping competition `train.csv`
         by normalized text (guarantees 0 text/prompt leakage into `va25` or `te20`).
    """
    search_pats = [
        f"{env.kagglehub_cache}/datasets/crtproduction/name-that-llm-open-pool/**/ntl_open_pool.parquet",
        "~/.cache/kagglehub/datasets/crtproduction/name-that-llm-open-pool/**/ntl_open_pool.parquet",
    ]
    if env.drive_cache:
        search_pats.append(f"{env.drive_cache}/**/ntl_open_pool.parquet")

    parquet_path = _find_first(search_pats)
    if parquet_path:
        print(f"[Pool] Community Open Pool cache hit: {parquet_path}")
    else:
        import kagglehub  # type: ignore

        print("[Pool] Downloading Community Open Pool `crtproduction/name-that-llm-open-pool`...")
        try:
            pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        except Exception:
            kagglehub.login()
            pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        parquet_path = _find_first([f"{pdir}/**/ntl_open_pool.parquet", f"{pdir}/ntl_open_pool.parquet"])
        if not parquet_path:
            raise FileNotFoundError(f"ntl_open_pool.parquet not found under {pdir}")
        print(f"[Pool] Downloaded Community Open Pool: {parquet_path}")

    wanted_cols = [
        "id", "text", "model", "lab", "prompt_canon", "match_weight", "gen_reasoning",
        "flag_near_train_prompt", "flag_train_prompt_regen",
    ]
    try:
        import pyarrow.parquet as pq  # type: ignore

        avail = set(pq.ParquetFile(parquet_path).schema.names)
        cols = [c for c in wanted_cols if c in avail]
    except Exception:
        cols = wanted_cols

    df = pd.read_parquet(parquet_path, columns=cols)
    valid_models = set(train_df["model"].unique())
    df = df[df["model"].isin(valid_models)].copy()
    df = df[df["text"].notna() & (df["text"].astype(str).str.len() > 20)].copy()

    if "flag_near_train_prompt" in df.columns:
        df = df[~df["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in df.columns:
        df = df[~df["flag_train_prompt_regen"].fillna(False)]
    if kimi_reasoning_high and "gen_reasoning" in df.columns:
        df = df[(df["model"] != "kimi-k3") | (df["gen_reasoning"] == "high")]

    if "match_weight" in df.columns:
        df = df.sort_values("match_weight", ascending=False)
    if "prompt_canon" in df.columns:
        df = df.drop_duplicates(["prompt_canon", "model"])

    # Strict normalized text deduplication and zero-overlap purge vs competition train_df
    comp_norm = set(normalize_text(t) for t in train_df["text"].tolist())
    df["_norm"] = [normalize_text(t) for t in df["text"].tolist()]
    df = df[~df["_norm"].isin(comp_norm)]
    df = df.drop_duplicates("_norm").drop(columns=["_norm"]).reset_index(drop=True)

    # Deterministic order for resumable sharded extraction!
    sort_cols = [c for c in ("prompt_canon", "model", "id") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if max_rows is not None and len(df) > max_rows:
        # Stratified prompt-grouped subsampling for FAST_DEBUG / scaling curves
        rng = np.random.default_rng(seed)
        if "prompt_canon" in df.columns:
            uniq_p = df["prompt_canon"].unique()
            perm_p = rng.permutation(uniq_p)
            sizes = df.groupby("prompt_canon").size()
            keep_p, total = [], 0
            for p in perm_p:
                keep_p.append(p)
                total += int(sizes[p])
                if total >= max_rows:
                    break
            df = df[df["prompt_canon"].isin(keep_p)].reset_index(drop=True)
            if len(df) > max_rows:
                df = df.iloc[:max_rows].reset_index(drop=True)
        else:
            idx = rng.choice(len(df), size=max_rows, replace=False)
            df = df.iloc[np.sort(idx)].reset_index(drop=True)

    print(
        f"[Pool] Clean deduplicated Open Pool ready: {len(df):,} passages | "
        f"{df['model'].nunique()} models | "
        f"{df['prompt_canon'].nunique() if 'prompt_canon' in df.columns else 0:,} unique prompts (0 comp overlap)"
    )
    return df


def log_prob_blend(prob_list: Sequence[np.ndarray], weights: Sequence[float], eps: float = 1e-7) -> np.ndarray:
    """Weighted geometric-mean blend in log-probability space -> normalized probabilities (N, C)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    log_p = sum(wi * np.log(np.clip(p.astype(np.float64), eps, 1.0)) for wi, p in zip(w, prob_list))
    log_p = log_p - log_p.max(axis=-1, keepdims=True)
    ex = np.exp(log_p)
    return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)


def score_predictions(y_true: Sequence[str], probs: np.ndarray, classes: Sequence[str]) -> Dict[str, float]:
    """
    Compute all 8 benchmark metrics matching `README.md` and `docs/results_log.md`:
      bal_acc, auroc_ovr, lab_bal_acc, lab_auroc_ovr, top3, top5, true_lab_block, cross_lab_miss
    """
    classes_arr = np.asarray(classes, dtype=object)
    y_arr = np.asarray(y_true, dtype=object)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)

    preds = classes_arr[probs.argmax(axis=-1)]
    cls_labs = get_labs(classes_arr)
    labs = np.array(sorted(np.unique(cls_labs)), dtype=object)
    lab_probs = np.column_stack([probs[:, cls_labs == g].sum(axis=1) for g in labs])
    y_labs = get_labs(y_arr)
    pred_labs = get_labs(preds)

    c2i = {c: i for i, c in enumerate(classes_arr)}
    y_idx = np.array([c2i[y] for y in y_arr], dtype=np.int64)
    order = np.argsort(-probs, axis=-1)
    top3 = float(np.mean([y_idx[i] in order[i, :3] for i in range(len(y_idx))]))
    top5 = float(np.mean([y_idx[i] in order[i, :5] for i in range(len(y_idx))]))
    true_lab_block = float(np.mean(pred_labs == y_labs))

    # Handle small FAST_DEBUG splits gracefully if a class is missing in y_true
    try:
        auroc = float(roc_auc_score(y_arr, probs, multi_class="ovr", average="macro", labels=classes_arr))
    except ValueError:
        auroc = float("nan")
    try:
        lab_auroc = float(roc_auc_score(y_labs, lab_probs, multi_class="ovr", average="macro", labels=labs))
    except ValueError:
        lab_auroc = float("nan")

    return {
        "bal_acc": float(balanced_accuracy_score(y_arr, preds)),
        "auroc_ovr": auroc,
        "lab_bal_acc": float(balanced_accuracy_score(y_labs, labs[lab_probs.argmax(axis=-1)])),
        "lab_auroc_ovr": lab_auroc,
        "top3": top3,
        "top5": top5,
        "true_lab_block": true_lab_block,
        "cross_lab_miss": 1.0 - true_lab_block,
    }


def fit_oof_temperature_blend(
    oof_probs_list: Sequence[np.ndarray],
    y_int: np.ndarray,
    eval_probs_lists: Sequence[Sequence[np.ndarray]],
    l2_reg: float = 1e-2,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Strictly leak-free OOF temperature-calibrated expert fusion (fit only on inner OOF predictions of `tr55`).
    Optimizes positive expert weights `w` (simplex via softmax) and per-expert temperatures `T > 0`
    minimizing regularized cross-entropy on `oof_probs_list`.
    """
    M = len(oof_probs_list)
    oof_logp = [np.log(np.clip(p.astype(np.float64), eps, 1.0)) for p in oof_probs_list]

    def _combine(logp_list: Sequence[np.ndarray], params: np.ndarray) -> np.ndarray:
        raw_w = params[:M]
        log_t = np.clip(params[M:], -2.0, 2.0)
        w = np.exp(raw_w - raw_w.max())
        w = w / w.sum()
        temps = np.exp(log_t)
        logits = sum((w[m] / temps[m]) * logp_list[m] for m in range(M))
        logits = logits - logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=-1, keepdims=True)

    def _loss(params: np.ndarray) -> float:
        probs = _combine(oof_logp, params)
        nll = -np.mean(np.log(np.clip(probs[np.arange(len(y_int)), y_int], 1e-12, 1.0)))
        reg = l2_reg * (np.sum(params[:M] ** 2) + np.sum(params[M:] ** 2))
        return float(nll + reg)

    x0 = np.zeros(2 * M, dtype=np.float64)
    res = minimize(_loss, x0, method="L-BFGS-B", options={"maxiter": 200})
    params = res.x
    w = np.exp(params[:M] - params[:M].max())
    w = w / w.sum()
    temps = np.exp(np.clip(params[M:], -2.0, 2.0))

    blended_evals = []
    for probs_list in eval_probs_lists:
        lp = [np.log(np.clip(p.astype(np.float64), eps, 1.0)) for p in probs_list]
        blended_evals.append(_combine(lp, params).astype(np.float32))
    return w.astype(np.float32), temps.astype(np.float32), blended_evals


def inner_prompt_folds(
    prompt_ids: np.ndarray,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Leak-free prompt-grouped CV splits strictly inside `tr55`."""
    n_groups = len(np.unique(prompt_ids))
    k = min(n_splits, max(2, n_groups))
    gkf = GroupKFold(n_splits=k)
    dummy = np.zeros(len(prompt_ids), dtype=np.int8)
    return list(gkf.split(dummy, groups=prompt_ids))
