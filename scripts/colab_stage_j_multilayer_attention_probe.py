"""
Stage J — Colab GPU Multi-Layer Value-Free (`QK^T`) Attention-Matrix Topology &
Cross-Passage Alignment Asymmetry Probe (`scripts/colab_stage_j_multilayer_attention_probe.py`).

Extracts TWO compact, zero-`V`-bloat streaming attention-routing operators (`trust_remote_code=False`
everywhere, `0` `train.csv` rows in Open-Pool specialist fitting, `0` `va25` RMS/label leakage, and
`0` `te20` touch!):

  1. Operator (A) — Single-Passage Multi-Layer Per-Head `V`-Free Routing Topology:
       Streams 3 mechanistic bands (`early_syntactic` L1..6, `mid_induction` L10..16, `deep_discourse`
       L20..28) via layer-wise forward hooks (`peak_simultaneous_attn_layers == 1`), fits training-only
       `LeanLengthLEACE` + Two-Factor Mirror-PLDA + 28-pair Conditional Gaussian Quadratic Scorer on
       zero-overlap Open Pool mirror prompts, and scores blind `LatentPromptClusterer` intra-group edges.

  2. Operator (B) — Cross-Passage `[CLS] Passage_A [SEP] Passage_B [SEP]` Alignment Asymmetry:
       Streams ALL layers & heads of `trust_remote_code=False` bidirectional encoders (`deberta-v3-base`,
       `roberta-base`, `ModernBERT-base`) across `(A, B)` and `(B, A)` passes (`peak_simultaneous_attn_layers == 1`),
       extracts novelty/coverage max-alignment asymmetry, cross-entropy asymmetry, and `[SEP]`/opening-anchor
       routing, fits bias-free L2-regularized 28-pair swap hyperplanes on zero-overlap Open Pool pairs
       (with `40%` `Q1` `36-65w` short-crop support), and exports a pure-numeric (`allow_pickle=False`)
       Stage I/J Hodge-ready 28-pair edge pack (`stage_j_multilayer_attention_topology_edges.npz`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import glob
import json
import math
import os
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
from scipy.optimize import minimize_scalar

if os.path.exists("/content/ntl_vox_v2.tar.gz") and not os.path.exists("/content/NameThatLLM/src"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as _tf:
        _tf.extractall("/content/NameThatLLM")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _src_cand in (os.path.join(REPO_ROOT, "src"), "/content/NameThatLLM/src"):
    if os.path.isdir(_src_cand) and _src_cand not in sys.path:
        sys.path.insert(0, _src_cand)

import importlib.util

# Load `stage_j_multilayer_attention_topology.py` cleanly without forcing eager `ntl_ext/__init__.py` imports
_TOPO_MOD_PATH = os.path.join(REPO_ROOT, "src", "ntl_ext", "stage_j_multilayer_attention_topology.py")
if not os.path.exists(_TOPO_MOD_PATH) and os.path.exists(
    "/content/NameThatLLM/src/ntl_ext/stage_j_multilayer_attention_topology.py"
):
    _TOPO_MOD_PATH = "/content/NameThatLLM/src/ntl_ext/stage_j_multilayer_attention_topology.py"

_topo_spec = importlib.util.spec_from_file_location("stage_j_multilayer_attention_topology", _TOPO_MOD_PATH)
assert _topo_spec is not None and _topo_spec.loader is not None
topo = importlib.util.module_from_spec(_topo_spec)
_topo_spec.loader.exec_module(topo)


# =============================================================================
# 1. Zero-Overlap Open Pool Indexing & 40% Q1 (36-65w) Short-Crop Augmentation
# =============================================================================

def maybe_q1_short_crop_pair(
    text_a: str,
    text_b: str,
    rng: np.random.Generator,
    crop_prob: float = 0.40,
    min_words: int = 36,
    max_words: int = 65,
) -> Tuple[str, str, bool]:
    """Aligned `40%` `Q1` (`36-65w`) short-crop augmentation for matched sibling passages."""
    sa, sb = str(text_a), str(text_b)
    if float(crop_prob) <= 0.0 or rng.random() >= float(crop_prob):
        return sa, sb, False

    target_w = int(rng.integers(int(min_words), int(max_words) + 1))
    keep_open = bool(rng.random() < 0.75)
    rel_pos = float(rng.uniform(0.0, 1.0))

    def _slice_words(txt: str) -> Tuple[str, bool]:
        ws = txt.split()
        if len(ws) <= target_w:
            return txt, False
        if keep_open:
            return " ".join(ws[:target_w]), True
        max_st = len(ws) - target_w
        st = max(0, min(int(round(rel_pos * max_st)), max_st))
        return " ".join(ws[st : st + target_w]), True

    ca, fa = _slice_words(sa)
    cb, fb = _slice_words(sb)
    return ca, cb, (fa or fb)


def get_pair_priority_weight(pair_ab: Tuple[int, int]) -> float:
    ab = (min(int(pair_ab[0]), int(pair_ab[1])), max(int(pair_ab[0]), int(pair_ab[1])))
    if ab in topo.PRIMARY_6_BOTTLENECK_PAIRS:
        return 4.5
    if ab in topo.TWIN_FOCUS_10_PAIRS:
        return 2.8
    if ab in ((6, 7), (6, 8)):
        return 1.8
    return 1.0


def index_zero_overlap_open_pool(
    pool_texts: Sequence[str],
    pool_models: Sequence[int],
    pool_prompts: Sequence[str],
    comp_texts_for_dedup: Sequence[str],
    n_calib_prompts: int = 800,
    seed: int = 202607,
) -> Dict[str, Any]:
    """
    Deduplicates Open Pool strictly against normalized `train.csv` passages (`0` overlap!) and splits
    multi-model mirror prompts disjointly into `train_prompts` and `calib_prompts`.
    """
    comp_norms = {topo.normalize_text(t) for t in comp_texts_for_dedup}
    seen_norms = set()
    by_prompt: Dict[str, Dict[int, int]] = defaultdict(dict)

    clean_texts: List[str] = []
    clean_y: List[int] = []
    clean_p: List[str] = []

    for txt, yc_raw, pid_raw in zip(pool_texts, pool_models, pool_prompts):
        yc = int(yc_raw)
        if yc < 0 or yc >= len(topo.SORTED_18_MODELS):
            continue
        tn = topo.normalize_text(txt)
        if not tn or tn in comp_norms or tn in seen_norms:
            continue
        pid = str(pid_raw)
        if yc in by_prompt[pid]:
            continue
        idx_new = len(clean_texts)
        clean_texts.append(str(txt))
        clean_y.append(yc)
        clean_p.append(pid)
        seen_norms.add(tn)
        by_prompt[pid][yc] = idx_new

    clade1 = {0, 9, 10, 16}
    ranked_prompts: List[Tuple[int, str, Dict[int, int]]] = []
    for pid, cmap in by_prompt.items():
        if len(cmap) < 2:
            continue
        c1_n = sum(1 for c in clade1 if c in cmap)
        gem_n = int(7 in cmap and 8 in cmap)
        gpt_n = sum(1 for c in (12, 13, 14) if c in cmap)
        rich = c1_n * 50 + gem_n * 40 + gpt_n * 25 + len(cmap)
        ranked_prompts.append((rich, pid, cmap))

    ranked_prompts.sort(key=lambda it: (-it[0], it[1]))
    rng = np.random.default_rng(seed)
    n_tot = len(ranked_prompts)
    n_cal = min(max(int(n_calib_prompts), 1), max(1, n_tot // 4)) if n_tot >= 4 else max(0, n_tot - 1)
    cal_mask = np.zeros(n_tot, dtype=bool)
    if n_cal > 0:
        stride = max(2, n_tot // n_cal)
        pool_cands = np.arange(0, min(n_tot, n_cal * stride), dtype=np.int64)
        cal_mask[rng.choice(pool_cands, size=min(n_cal, len(pool_cands)), replace=False)] = True

    train_cmaps: List[Tuple[str, Dict[int, int]]] = []
    calib_cmaps: List[Tuple[str, Dict[int, int]]] = []
    for idx_p, (_, pid, cmap) in enumerate(ranked_prompts):
        if cal_mask[idx_p]:
            calib_cmaps.append((pid, cmap))
        else:
            train_cmaps.append((pid, cmap))

    assert {p for p, _ in train_cmaps}.isdisjoint({p for p, _ in calib_cmaps}), "Open Pool prompt split overlap!"

    def _build_pairs(cmaps: Sequence[Tuple[str, Dict[int, int]]]) -> Tuple[np.ndarray, np.ndarray]:
        plist: List[Tuple[int, int, int]] = []
        pw: List[float] = []
        for _, cm in cmaps:
            for k28, (ca, cb) in enumerate(topo.INTRA_28_PAIRS):
                if ca in cm and cb in cm:
                    plist.append((cm[ca], cm[cb], k28))
                    pw.append(get_pair_priority_weight((ca, cb)))
        arr = np.asarray(plist, dtype=np.int64) if plist else np.zeros((0, 3), dtype=np.int64)
        w = np.asarray(pw, dtype=np.float64) if pw else np.zeros(0, dtype=np.float64)
        if len(w) > 0:
            w /= w.sum()
        return arr, w

    tr_pairs, tr_probs = _build_pairs(train_cmaps)
    ca_pairs, _ = _build_pairs(calib_cmaps)
    return {
        "clean_texts": clean_texts,
        "clean_y": np.asarray(clean_y, dtype=np.int64),
        "clean_prompts": np.asarray(clean_p, dtype=object),
        "train_cmaps": train_cmaps,
        "calib_cmaps": calib_cmaps,
        "train_pairs": tr_pairs,
        "train_pair_probs": tr_probs,
        "calib_pairs": ca_pairs,
    }


def load_or_bootstrap_open_pool_270k(comp_df: Any, cache_dir: str = "/content/vox_full_cache") -> Any:
    """Loads cached `pool_full_index.parquet` or bootstraps `crtproduction/name-that-llm-open-pool`."""
    import pandas as pd

    os.makedirs(cache_dir, exist_ok=True)
    pool_idx_path = os.path.join(cache_dir, "pool_full_index.parquet")
    valid_models = set(comp_df["model"].astype(str).unique())

    for pq_path in [pool_idx_path] + sorted(glob.glob("/content/**/*open*pool*.parquet", recursive=True)):
        if os.path.exists(pq_path):
            df = pd.read_parquet(pq_path)
            if {"text", "model", "prompt_canon"}.issubset(df.columns) and len(df) >= 20000:
                df = df[df["model"].isin(valid_models)].reset_index(drop=True)
                print(f"[Stage J Attn-Probe] Loaded cached Open Pool: {pq_path} ({len(df):,} rows)", flush=True)
                return df

    import subprocess
    import pyarrow.parquet as pq_mod

    print("[Stage J Attn-Probe] Bootstrapping 270,528 Open Pool from KaggleHub...", flush=True)
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
        import kagglehub  # type: ignore[import-not-found]

    pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
    hits = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"ntl_open_pool.parquet not found under {pdir}")
    raw_pq = hits[0]
    avail = set(pq_mod.ParquetFile(raw_pq).schema.names)
    cols = [
        c
        for c in (
            "id", "text", "model", "prompt_canon", "match_weight",
            "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen",
        )
        if c in avail
    ]
    pdf = pd.read_parquet(raw_pq, columns=cols)
    pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(valid_models)].copy()
    if "flag_near_train_prompt" in pdf.columns:
        pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in pdf.columns:
        pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in pdf.columns:
        pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
    if "match_weight" in pdf.columns:
        pdf = pdf.sort_values("match_weight", ascending=False)
    pdf = pdf.drop_duplicates(["prompt_canon", "model"])

    comp_norms = {topo.normalize_text(t) for t in comp_df["text"].astype(str).tolist()}
    pdf["_norm"] = [topo.normalize_text(t) for t in pdf["text"].astype(str).tolist()]
    pdf = pdf[~pdf["_norm"].isin(comp_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
    pdf["_pcnt"] = pdf.groupby("prompt_canon")["model"].transform("nunique")
    pdf = pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    pdf[["text", "model", "prompt_canon", "_pcnt"]].to_parquet(pool_idx_path, index=False)
    return pdf


def fit_oos_calib_blend_weights_28(
    single_cal_norm_by_k: Dict[int, List[float]],
    cross_cal_norm_by_k: Dict[int, List[float]],
) -> np.ndarray:
    """
    Fits convex OOS weight `w_cross[k28] in [0, 1]` strictly on held-out Open Pool `calib_pairs`
    (`0` `va25` statistics or labels!) minimizing swap logistic loss on `(1 - w) * s_single + w * s_cross`.
    """
    w_out = np.full(len(topo.INTRA_28_PAIRS), 0.60, dtype=np.float64)
    for k28 in range(len(topo.INTRA_28_PAIRS)):
        s_l = single_cal_norm_by_k.get(k28, [])
        c_l = cross_cal_norm_by_k.get(k28, [])
        if len(s_l) >= 12 and len(s_l) == len(c_l):
            sa = np.asarray(s_l, dtype=np.float64)
            ca = np.asarray(c_l, dtype=np.float64)

            def _loss(w: float) -> float:
                den = math.sqrt(max((1.0 - w) ** 2 + w * w, 1e-8))
                m = ((1.0 - w) * sa + w * ca) / den
                return float(np.mean(np.logaddexp(0.0, -m))) + 0.02 * ((w - 0.55) ** 2)

            res = minimize_scalar(_loss, bounds=(0.0, 1.0), method="bounded")
            w_out[k28] = float(res.x)
    return w_out


# =============================================================================
# 2. Main Colab GPU Driver (`trust_remote_code=False`, `0` `te20` Touch!)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="/content/train.csv")
    ap.add_argument("--out-dir", default="/content/vox_full_results")
    ap.add_argument("--cache-dir", default="/content/vox_full_cache")
    ap.add_argument("--single-backbone", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--cross-backbones", default="answerdotai/ModernBERT-base,FacebookAI/roberta-base")
    ap.add_argument("--max-single-pool-rows", type=int, default=6400)
    ap.add_argument("--max-single-calib-rows", type=int, default=2400)
    ap.add_argument("--max-cross-train-pairs", type=int, default=6000)
    ap.add_argument("--max-cross-calib-pairs", type=int, default=2400)
    ap.add_argument("--n-calib-prompts", type=int, default=900)
    ap.add_argument("--crop-prob-q1", type=float, default=0.40)
    ap.add_argument(
        "--report-va25-diagnostics",
        action="store_true",
        help="Optional read-only va25 swap diagnostic print AFTER frozen export (0 va25 fit/selection).",
    )
    args = ap.parse_args()

    import pandas as pd
    import torch
    from sklearn.metrics import adjusted_rand_score
    from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
    from ntl_ext.config_data import make_split_55_25_20

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    train_csv_path = args.train_csv
    if not os.path.exists(train_csv_path):
        for alt in ("/content/NameThatLLM/train.csv", os.path.join(REPO_ROOT, "train.csv")):
            if os.path.exists(alt):
                train_csv_path = alt
                break

    comp_df = pd.read_csv(train_csv_path).reset_index(drop=True)
    # STRICT ZERO-te20 ACCESS: discard holdout indices immediately!
    tr_idx, va_idx, _ = make_split_55_25_20(comp_df, seed=42)
    classes = tuple(sorted(comp_df["model"].astype(str).unique()))
    assert classes == topo.SORTED_18_MODELS, f"Unexpected model list: {classes}"
    c2i = {m: i for i, m in enumerate(topo.SORTED_18_MODELS)}

    texts_tr = comp_df["text"].iloc[tr_idx].astype(str).tolist()
    texts_va = comp_df["text"].iloc[va_idx].astype(str).tolist()
    p_va_diag = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    clusterer = LatentPromptClusterer(max_group_size=len(topo.SORTED_18_MODELS))
    _, groups_tr, _ = clusterer.cluster_from_affinity(clusterer.compute_affinity_matrix(texts_tr))
    cid_va, groups_va, _ = clusterer.cluster_from_affinity(clusterer.compute_affinity_matrix(texts_va))
    va_ari = float(adjusted_rand_score(p_va_diag, cid_va))
    print(f"[Stage J Attn-Probe] Blind LatentPromptClusterer va25 ARI={va_ari:.4f} ({len(groups_va)} groups)", flush=True)

    pool_df = load_or_bootstrap_open_pool_270k(comp_df, cache_dir=args.cache_dir)
    pool_models = np.array([c2i[str(m)] for m in pool_df["model"].astype(str)], dtype=np.int64)
    pool_idx = index_zero_overlap_open_pool(
        pool_texts=pool_df["text"].astype(str).tolist(),
        pool_models=pool_models,
        pool_prompts=pool_df["prompt_canon"].astype(str).tolist(),
        comp_texts_for_dedup=comp_df["text"].astype(str).tolist(),
        n_calib_prompts=args.n_calib_prompts,
        seed=202607,
    )
    del pool_df
    gc.collect()

    clean_texts = pool_idx["clean_texts"]
    clean_y = pool_idx["clean_y"]
    clean_p = pool_idx["clean_prompts"]
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    # =========================================================================
    # Phase A: Operator (A) Single-Passage Multi-Layer Per-Head V-Free Topology
    # =========================================================================
    single_cands = [
        args.single_backbone,
        "Qwen/Qwen2.5-3B",
        "answerdotai/ModernBERT-base",
        "FacebookAI/roberta-large",
    ]
    single_ext = None
    used_single_repo = ""
    for cand in single_cands:
        if not cand:
            continue
        try:
            is_causal = not any(k in cand.lower() for k in ("bert", "roberta", "deberta"))
            print(f"\n[Operator A] Loading `{cand}` (is_causal={is_causal}, trust_remote_code=False)...", flush=True)
            single_ext = topo.HFSinglePassageAttentionTopologyExtractor(
                model_name=cand,
                is_causal_lm=is_causal,
                max_len=320,
                batch_size=20 if is_causal else 32,
                device=device_str,
            )
            _smk = single_ext.extract(["However — smoke test passage; with clauses, and repeated words repeated words."])
            assert _smk["peak_simultaneous_attn_layers"] == 1
            used_single_repo = cand
            break
        except Exception as exc:
            print(f"  [Skip `{cand}`]: {type(exc).__name__}: {exc}", flush=True)
            if single_ext is not None:
                del single_ext
            single_ext = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if single_ext is None:
        raise RuntimeError("No Operator (A) single-passage backbone succeeded with trust_remote_code=False!")

    # Collect top twin-rich Open Pool training & calibration prompt rows
    sp_tr_rows: List[int] = []
    for _, cm in pool_idx["train_cmaps"]:
        if len(sp_tr_rows) + len(cm) > args.max_single_pool_rows:
            break
        sp_tr_rows.extend(sorted(cm.values()))

    sp_cal_rows: List[int] = []
    sp_cal_groups: List[List[int]] = []
    sp_cal_cmaps_loc: List[Dict[int, int]] = []
    for _, cm in pool_idx["calib_cmaps"]:
        if len(sp_cal_rows) + len(cm) > args.max_single_calib_rows:
            break
        loc_map: Dict[int, int] = {}
        grp_loc: List[int] = []
        for cls_c, r_pool in sorted(cm.items()):
            loc_i = len(sp_cal_rows)
            sp_cal_rows.append(int(r_pool))
            loc_map[int(cls_c)] = loc_i
            grp_loc.append(loc_i)
        sp_cal_groups.append(grp_loc)
        sp_cal_cmaps_loc.append(loc_map)

    ext_pool_tr = single_ext.extract([clean_texts[i] for i in sp_tr_rows])
    ext_pool_ca = single_ext.extract([clean_texts[i] for i in sp_cal_rows])
    ext_comp_tr = single_ext.extract(texts_tr)
    ext_comp_va = single_ext.extract(texts_va)
    assert ext_comp_va["peak_simultaneous_attn_layers"] == 1, "Streaming hook violated 1-layer peak invariant!"

    single_bands_info = {k: list(v) for k, v in single_ext.bands.items()}
    del single_ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    single_scorer = topo.SinglePassageTopologyMirrorCondGaussianScorer(subspace_rank=44, bilin_rank=8).fit(
        X_topo_train=ext_pool_tr["X_topo"],
        tok_len_train=ext_pool_tr["tok_len"],
        y_train=clean_y[sp_tr_rows],
        prompts_train=clean_p[sp_tr_rows],
    )
    del ext_pool_tr

    Z_cal_sp = single_scorer.transform_subspace(ext_pool_ca["X_topo"], ext_pool_ca["tok_len"])
    Z_tr_sp = single_scorer.transform_subspace(ext_comp_tr["X_topo"], ext_comp_tr["tok_len"])
    Z_va_sp = single_scorer.transform_subspace(ext_comp_va["X_topo"], ext_comp_va["tok_len"])
    S_unary_tr_18 = single_scorer.predict_unary_log_odds(ext_comp_tr["X_topo"], ext_comp_tr["tok_len"]).astype(np.float32)
    S_unary_va_18 = single_scorer.predict_unary_log_odds(ext_comp_va["X_topo"], ext_comp_va["tok_len"]).astype(np.float32)
    del ext_pool_ca, ext_comp_tr, ext_comp_va

    # Calibrate Operator (A) per-pair RMS strictly on disjoint Open Pool `calib_cmaps` (`0` `va25` stats!)
    sp_sq_sum = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.float64)
    sp_cnt = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.int64)
    sp_oks: Dict[int, List[bool]] = defaultdict(list)
    for grp_loc, cm_loc in zip(sp_cal_groups, sp_cal_cmaps_loc):
        for k28, (ca, cb) in enumerate(topo.INTRA_28_PAIRS):
            if ca in cm_loc and cb in cm_loc:
                v = float(single_scorer.score_pair_in_group(Z_cal_sp, cm_loc[ca], cm_loc[cb], grp_loc, k28=k28)[0])
                sp_sq_sum[k28] += v * v
                sp_cnt[k28] += 1
                sp_oks[k28].append(v > 0.0)

    g_rms_sp = max(math.sqrt(float(np.sum(sp_sq_sum)) / float(max(int(np.sum(sp_cnt)), 1))), 0.25)
    rms_single_28 = np.array(
        [
            max(math.sqrt(sp_sq_sum[k] / float(sp_cnt[k])), 0.20) if sp_cnt[k] >= 10 else g_rms_sp
            for k in range(len(topo.INTRA_28_PAIRS))
        ],
        dtype=np.float64,
    )
    single_p6_cal = {
        f"{topo.SORTED_18_MODELS[ca]} <-> {topo.SORTED_18_MODELS[cb]}": round(float(np.mean(sp_oks[topo.PAIR_TO_K28[(ca, cb)]])) * 100.0, 2)
        for ca, cb in topo.PRIMARY_6_BOTTLENECK_PAIRS
        if sp_oks[topo.PAIR_TO_K28[(ca, cb)]]
    }
    print(f"[Operator A `{used_single_repo}`] OpenPool-OOS Primary6 Swap% = {single_p6_cal}", flush=True)

    # =========================================================================
    # Phase B: Operator (B) Cross-Passage Multi-Layer Alignment Asymmetry
    # =========================================================================
    rng = np.random.default_rng(202608)
    tr_pairs_all = pool_idx["train_pairs"]
    tr_p_probs = pool_idx["train_pair_probs"]
    n_sel_tr = min(int(args.max_cross_train_pairs), len(tr_pairs_all))
    tr_pick_idx = rng.choice(len(tr_pairs_all), size=n_sel_tr, replace=False, p=tr_p_probs)
    sel_tr_pairs = tr_pairs_all[tr_pick_idx]

    cr_tr_a: List[str] = []
    cr_tr_b: List[str] = []
    cr_tr_k28 = np.empty(n_sel_tr, dtype=np.int64)
    for idx_m, (ra, rb, k28) in enumerate(sel_tr_pairs):
        ta, tb, _ = maybe_q1_short_crop_pair(
            clean_texts[int(ra)], clean_texts[int(rb)], rng, crop_prob=args.crop_prob_q1
        )
        cr_tr_a.append(ta)
        cr_tr_b.append(tb)
        cr_tr_k28[idx_m] = int(k28)

    # Select balanced calibration pairs from disjoint Open Pool `calib_pairs`
    ca_pairs_all = pool_idx["calib_pairs"]
    per_k_cap = max(25, int(args.max_cross_calib_pairs) // len(topo.INTRA_28_PAIRS))
    per_k_cnt: Dict[int, int] = defaultdict(int)
    sel_ca_list: List[Tuple[int, int, int]] = []
    for ra, rb, k28 in ca_pairs_all:
        ki = int(k28)
        if per_k_cnt[ki] < per_k_cap:
            sel_ca_list.append((int(ra), int(rb), ki))
            per_k_cnt[ki] += 1

    cr_ca_a = [clean_texts[c[0]] for c in sel_ca_list]
    cr_ca_b = [clean_texts[c[1]] for c in sel_ca_list]
    cr_ca_k28 = np.array([c[2] for c in sel_ca_list], dtype=np.int64)

    # Pre-build unordered blind-group edge pairs for tr55 and va25
    def _collect_group_edges(grps: Sequence[Sequence[int]]) -> Tuple[List[int], List[int]]:
        eu, ev = [], []
        for g in grps:
            rs = sorted(int(r) for r in g)
            for ia in range(len(rs)):
                for ib in range(ia + 1, len(rs)):
                    eu.append(rs[ia])
                    ev.append(rs[ib])
        return eu, ev

    tr_eu_list, tr_ev_list = _collect_group_edges(groups_tr)
    va_eu_list, va_ev_list = _collect_group_edges(groups_va)

    wanted_cross = [s.strip() for s in args.cross_backbones.split(",") if s.strip()]
    for fb_c in ("FacebookAI/roberta-base", "FacebookAI/roberta-large"):
        if fb_c not in wanted_cross:
            wanted_cross.append(fb_c)
    target_cross_count = max(1, len([s.strip() for s in args.cross_backbones.split(",") if s.strip()]))

    cross_cal_ens = np.zeros((len(sel_ca_list), len(topo.INTRA_28_PAIRS)), dtype=np.float64)
    cross_tr_edges_ens = np.zeros((len(tr_eu_list), len(topo.INTRA_28_PAIRS)), dtype=np.float64)
    cross_va_edges_ens = np.zeros((len(va_eu_list), len(topo.INTRA_28_PAIRS)), dtype=np.float64)
    used_cross_summaries: List[Dict[str, Any]] = []

    for repo_c in wanted_cross:
        if len(used_cross_summaries) >= target_cross_count:
            break
        cext = None
        try:
            print(f"\n[Operator B] Loading `{repo_c}` (ALL layers, trust_remote_code=False)...", flush=True)
            cext = topo.HFCrossPassageAlignmentTopologyExtractor(
                model_name=repo_c, max_len=320, batch_size=44, device=device_str
            )
            psi_tr, st_tr = cext.extract_skew_symmetric_pairs(cr_tr_a, cr_tr_b)
            assert st_tr["peak_simultaneous_attn_layers"] == 1, "Cross streaming hook violated 1-layer peak invariant!"
            cscorer = topo.CrossPassageAlignmentPairScorer(l2_reg=1.5).fit(psi_tr, cr_tr_k28)
            del psi_tr

            psi_ca, _ = cext.extract_skew_symmetric_pairs(cr_ca_a, cr_ca_b)
            sc_ca = cscorer.score_psi(psi_ca)
            del psi_ca

            # Normalize each backbone by its own Open Pool calib RMS before ensembling
            sq_b = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.float64)
            cn_b = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.int64)
            ok_b: Dict[int, List[bool]] = defaultdict(list)
            for bi_c, ki in enumerate(cr_ca_k28):
                val = float(sc_ca[bi_c, ki])
                sq_b[ki] += val * val
                cn_b[ki] += 1
                ok_b[int(ki)].append(val > 0.0)
            g_b = max(math.sqrt(float(np.sum(sq_b)) / float(max(int(np.sum(cn_b)), 1))), 0.25)
            rms_b = np.array(
                [max(math.sqrt(sq_b[k] / float(cn_b[k])), 0.20) if cn_b[k] >= 10 else g_b for k in range(len(topo.INTRA_28_PAIRS))],
                dtype=np.float64,
            )

            psi_comp_tr, _ = cext.extract_skew_symmetric_pairs(
                [texts_tr[i] for i in tr_eu_list], [texts_tr[j] for j in tr_ev_list]
            )
            sc_tr_b = cscorer.score_psi(psi_comp_tr) / rms_b[None, :]
            del psi_comp_tr

            psi_comp_va, st_va = cext.extract_skew_symmetric_pairs(
                [texts_va[i] for i in va_eu_list], [texts_va[j] for j in va_ev_list]
            )
            assert st_va["peak_simultaneous_attn_layers"] == 1
            sc_va_b = cscorer.score_psi(psi_comp_va) / rms_b[None, :]
            del psi_comp_va

            cross_cal_ens += sc_ca / rms_b[None, :]
            cross_tr_edges_ens += sc_tr_b
            cross_va_edges_ens += sc_va_b
        except Exception as exc:
            print(f"  [Skip `{repo_c}`]: {type(exc).__name__}: {exc}", flush=True)
            if cext is not None:
                del cext
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        del cext
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        p6_b = {
            f"{topo.SORTED_18_MODELS[ca]} <-> {topo.SORTED_18_MODELS[cb]}": round(
                float(np.mean(ok_b[topo.PAIR_TO_K28[(ca, cb)]])) * 100.0, 2
            )
            for ca, cb in topo.PRIMARY_6_BOTTLENECK_PAIRS
            if ok_b[topo.PAIR_TO_K28[(ca, cb)]]
        }
        print(f"  [Operator B `{repo_c}`] OpenPool-OOS Primary6 Swap% = {p6_b}", flush=True)
        used_cross_summaries.append({"repo": repo_c, "open_pool_calib_primary6_swap_pct": p6_b})

    if not used_cross_summaries:
        raise RuntimeError("No Operator (B) cross-passage backbones succeeded with trust_remote_code=False!")

    n_cb = float(len(used_cross_summaries))
    cross_cal_ens /= n_cb
    cross_tr_edges_ens /= n_cb
    cross_va_edges_ens /= n_cb

    # Final Open Pool calibration RMS for ensemble cross-passage alignment scores (`0` `va25` stats!)
    cr_sq = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.float64)
    cr_cnt = np.zeros(len(topo.INTRA_28_PAIRS), dtype=np.int64)
    cr_oks: Dict[int, List[bool]] = defaultdict(list)
    for bi_c, ki in enumerate(cr_ca_k28):
        v = float(cross_cal_ens[bi_c, ki])
        cr_sq[ki] += v * v
        cr_cnt[ki] += 1
        cr_oks[int(ki)].append(v > 0.0)
    g_cr = max(math.sqrt(float(np.sum(cr_sq)) / float(max(int(np.sum(cr_cnt)), 1))), 0.25)
    rms_cross_28 = np.array(
        [max(math.sqrt(cr_sq[k] / float(cr_cnt[k])), 0.20) if cr_cnt[k] >= 10 else g_cr for k in range(len(topo.INTRA_28_PAIRS))],
        dtype=np.float64,
    )

    # Fit OOS convex blend weights between Operator (A) and Operator (B) on matched Open Pool calib pairs
    cal_row_to_sp_loc = {int(r_pool): (gi, loc_i) for gi, grp in enumerate(sp_cal_groups) for loc_i, r_pool in zip(grp, [sp_cal_rows[x] for x in grp])}
    s_cal_by_k: Dict[int, List[float]] = defaultdict(list)
    c_cal_by_k: Dict[int, List[float]] = defaultdict(list)
    for bi_c, (ra, rb, ki) in enumerate(sel_ca_list):
        if ra in cal_row_to_sp_loc and rb in cal_row_to_sp_loc:
            ga, la = cal_row_to_sp_loc[ra]
            gb, lb = cal_row_to_sp_loc[rb]
            if ga == gb:
                vs = float(single_scorer.score_pair_in_group(Z_cal_sp, la, lb, sp_cal_groups[ga], k28=ki)[0]) / rms_single_28[ki]
                vc = float(cross_cal_ens[bi_c, ki]) / rms_cross_28[ki]
                s_cal_by_k[ki].append(vs)
                c_cal_by_k[ki].append(vc)
    blend_w_cross_28 = fit_oos_calib_blend_weights_28(s_cal_by_k, c_cal_by_k)

    # Map pre-extracted cross edge arrays into O(1) batch lookup for `build_attention_topology_blind_group_pack`
    tr_cross_map = {(u, v): idx for idx, (u, v) in enumerate(zip(tr_eu_list, tr_ev_list))}
    va_cross_map = {(u, v): idx for idx, (u, v) in enumerate(zip(va_eu_list, va_ev_list))}

    tr_pack = topo.build_attention_topology_blind_group_pack(
        groups=groups_tr,
        n_rows=len(texts_tr),
        single_edge_scorer_fn=lambda u, v, g: single_scorer.score_pair_in_group(Z_tr_sp, u, v, g),
        cross_pair_Batch_scorer_fn=lambda ru, rv: np.vstack([cross_tr_edges_ens[tr_cross_map[(u, v)]] for u, v in zip(ru, rv)]),
        rms_single_28=rms_single_28,
        rms_cross_28=rms_cross_28,
        blend_weight_cross_28=blend_w_cross_28,
    )
    va_pack = topo.build_attention_topology_blind_group_pack(
        groups=groups_va,
        n_rows=len(texts_va),
        single_edge_scorer_fn=lambda u, v, g: single_scorer.score_pair_in_group(Z_va_sp, u, v, g),
        cross_pair_Batch_scorer_fn=lambda ru, rv: np.vstack([cross_va_edges_ens[va_cross_map[(u, v)]] for u, v in zip(ru, rv)]),
        rms_single_28=rms_single_28,
        rms_cross_28=rms_cross_28,
        blend_weight_cross_28=blend_w_cross_28,
    )

    out_npz = os.path.join(args.out_dir, "stage_j_multilayer_attention_topology_edges.npz")
    topo.export_attention_topology_edge_pack_npz(
        out_npz_path=out_npz,
        tr_idx=tr_idx,
        va_idx=va_idx,
        tr_pack=tr_pack,
        va_pack=va_pack,
        pool_calib_rms_single_28=rms_single_28,
        pool_calib_rms_cross_28=rms_cross_28,
        pool_calib_rms_28=np.ones(len(topo.INTRA_28_PAIRS), dtype=np.float32),
        blend_weight_cross_28=blend_w_cross_28,
    )

    out_unary_npz = os.path.join(args.out_dir, "stage_j_single_passage_vfree_unary.npz")
    np.savez_compressed(
        out_unary_npz,
        tr_idx=np.asarray(tr_idx, dtype=np.int64),
        va_idx=np.asarray(va_idx, dtype=np.int64),
        S_tr_vfree_18=S_unary_tr_18,
        S_va_vfree_18=S_unary_va_18,
    )

    summary: Dict[str, Any] = {
        "single_passage_backbone": used_single_repo,
        "single_passage_bands": single_bands_info,
        "single_open_pool_calib_primary6_swap_pct": single_p6_cal,
        "cross_passage_backbones": used_cross_summaries,
        "peak_simultaneous_attn_layers": 1,
        "trust_remote_code": False,
        "zero_train_csv_in_specialist_fit": True,
        "zero_va25_rms_normalization": True,
        "te20_touched": False,
        "va25_blind_cluster_ari": round(va_ari, 4),
        "tr_blind_edges": int(len(tr_pack["edge_u"])),
        "va_blind_edges": int(len(va_pack["edge_u"])),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if args.report_va25_diagnostics:
        lookup = topo.AttentionTopologyHodgeEdgeLookup(out_npz)
        y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
        by_pva: Dict[str, Dict[int, int]] = defaultdict(dict)
        for loc_i, pid in enumerate(p_va_diag):
            by_pva[str(pid)][int(y_va[loc_i])] = loc_i
        for st_nm in ("single", "cross", "combined"):
            diag_s = {}
            for ca, cb in topo.PRIMARY_6_BOTTLENECK_PAIRS:
                oks = [
                    lookup.score_pair("va", cm[ca], cm[cb], (ca, cb), stream=st_nm) > 0.0
                    for cm in by_pva.values()
                    if ca in cm and cb in cm
                ]
                if oks:
                    diag_s[f"{topo.SORTED_18_MODELS[ca]} <-> {topo.SORTED_18_MODELS[cb]}"] = round(
                        float(np.mean(oks)) * 100.0, 2
                    )
            summary[f"va25_readonly_primary6_swap_pct_{st_nm}"] = diag_s
            print(f"[Read-Only va25 Primary6 `{st_nm}`] {diag_s}", flush=True)

    out_json = os.path.join(args.out_dir, "stage_j_multilayer_attention_topology_summary.json")
    with open(out_json, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage J Attn-Probe] Saved {out_npz} & {out_json} ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
