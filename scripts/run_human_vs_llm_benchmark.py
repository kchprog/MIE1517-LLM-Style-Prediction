"""
Compact Human-vs-LLM Text Detector Runner (`VoxCompactExtractor` + `VoxVoiceDetector`).

Demonstrates switching the exact same VOX-PLDA / DRIFT-v2 core to **Human vs. LLM detection**
in ONE line (`VoxVoiceDetector(mode="human_vs_llm", human_label="human")`), supporting:
  1. Multi-Voice Marginalized Mode (Pangram-style: individual LLM voices + `"human"` -> sharp
     per-LLM Spherical PLDA + Hierarchical Specialists + Human-Ellipsoid Unseen-LLM Guard!)
  2. Pure 2-Class Binary Mode (`"human"` vs `"llm"` -> adds Heteroscedastic Shrinkage-QDA +
     Log-Euclidean SPD Covariance + Newton Decoding-Physics + Wavelet TDT / Lastde++!)

Usage Examples:
  # Instant CPU synthetic benchmark (multi-voice + unseen-LLM + pure binary):
  py -3.11 scripts/run_human_vs_llm_benchmark.py --source synthetic

  # Real GPU run on any CSV/Parquet with columns (`text`, `label`, optional `prompt_id`):
  python3 scripts/run_human_vs_llm_benchmark.py --source csv --csv-path my_human_llm.parquet --backbone Qwen/Qwen3-8B-Base

  # Real GPU run pulling public HuggingFace HC3 (Human vs ChatGPT) on Colab L4/A100:
  python3 scripts/run_human_vs_llm_benchmark.py --source hf_hc3 --max-samples 3000 --backbone Qwen/Qwen3-8B-Base
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from ntl_ext.vox_detector import VoxVoiceDetector
from ntl_ext.vox_extractor_v2 import (
    VoxCompactExtractor,
    apply_wiener_role_residualizers,
    fit_wiener_role_residualizers,
)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def prompt_grouped_split(prompt_ids: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict 60 / 20 / 20 prompt-disjoint train / val / untouched test split."""
    uniq = np.sort(np.unique(prompt_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_tr = int(0.60 * len(perm))
    n_va = int(0.20 * len(perm))
    p_tr = set(perm[:n_tr])
    p_va = set(perm[n_tr : n_tr + n_va])
    p_te = set(perm[n_tr + n_va :])
    idx_tr = np.where(np.isin(prompt_ids, list(p_tr)))[0]
    idx_va = np.where(np.isin(prompt_ids, list(p_va)))[0]
    idx_te = np.where(np.isin(prompt_ids, list(p_te)))[0]
    return idx_tr, idx_va, idx_te


def load_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    if args.source == "csv":
        assert args.csv_path, "--csv-path is required for --source csv"
        if args.csv_path.endswith(".parquet"):
            df = pd.read_parquet(args.csv_path)
        else:
            df = pd.read_csv(args.csv_path)
        assert "text" in df.columns and "label" in df.columns
        if "prompt_id" not in df.columns:
            df["prompt_id"] = np.arange(len(df))
        return df[["text", "label", "prompt_id"]].dropna().reset_index(drop=True)

    if args.source == "hf_hc3":
        import json as _json
        from huggingface_hub import hf_hub_download

        jpath = hf_hub_download(repo_id="Hello-SimpleAI/HC3", filename="all.jsonl", repo_type="dataset")
        rows = []
        with open(jpath, "r", encoding="utf-8") as jf:
            for qi, line in enumerate(jf):
                ex = _json.loads(line)
                h_ans = [a for a in (ex.get("human_answers") or []) if a and len(str(a).strip()) > 60]
                c_ans = [a for a in (ex.get("chatgpt_answers") or []) if a and len(str(a).strip()) > 60]
                if h_ans and c_ans:
                    rows.append({"text": str(h_ans[0]).strip(), "label": "human", "prompt_id": f"hc3_{qi}"})
                    rows.append({"text": str(c_ans[0]).strip(), "label": "chatgpt", "prompt_id": f"hc3_{qi}"})
                if args.max_samples > 0 and len(rows) >= args.max_samples:
                    break
        return pd.DataFrame(rows)

    raise ValueError(f"Unsupported --source: {args.source}")


def run_synthetic_demo() -> None:
    t0 = time.time()
    rng = np.random.default_rng(123)
    d, r_topic = 64, 16
    B_t, _ = np.linalg.qr(rng.normal(size=(d, r_topic)))
    B_t = B_t.T  # (r_topic, d)

    # 1 human voice (richer heteroscedastic variance!) + 6 distinct LLM voices (tighter RLHF variance!)
    voices = ["human", "claude-sonnet", "gpt-5", "gemini-flash", "llama-4", "deepseek-v3", "unseen-future-llm"]
    mu_v = rng.normal(scale=0.6, size=(len(voices), d))
    mu_v[0] = rng.normal(scale=0.9, size=d)

    Xs, ys, ps, auxs, lens = [], [], [], [], []
    for p in range(250):
        z_p = rng.normal(scale=5.0, size=r_topic) @ B_t
        for vi, vname in enumerate(voices):
            is_h = (vi == 0)
            rad = rng.uniform(0.7, 1.6)
            noise_scale = 0.65 if is_h else 0.28  # RLHF variance collapse on LLMs!
            x = rad * (z_p + mu_v[vi] + rng.normal(scale=noise_scale, size=d))
            # Synthetic compact aux (Newton temp/PIT + TDT wavelets + SPD cov)
            aux = rng.normal(loc=0.6 if is_h else -0.4, scale=0.8, size=32)
            Xs.append(x)
            ys.append(vname)
            ps.append(p)
            auxs.append(aux)
            lens.append(int(rng.integers(80, 500)))

    X = np.asarray(Xs, dtype=np.float32)
    y = np.asarray(ys, dtype=object)
    p = np.asarray(ps, dtype=np.int64)
    A = np.asarray(auxs, dtype=np.float32)
    L = np.asarray(lens, dtype=np.int32)

    tr, va, te = prompt_grouped_split(p, seed=42)
    # Hold out "unseen-future-llm" completely from training!
    tr_seen = tr[y[tr] != "unseen-future-llm"]

    det = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(1.0, 4.0), use_human_anomaly_guard=True)
    rep = det.fit(
        {"L5_attn": X[tr_seen], "L23_mlp": X[tr_seen] + rng.normal(scale=0.1, size=X[tr_seen].shape).astype(np.float32)},
        y[tr_seen],
        prompt_ids_fit=p[tr_seen],
        X_aux_cal=A[tr_seen],
        tok_len_cal=L[tr_seen],
    )
    p_te = det.predict_proba(
        {"L5_attn": X[te], "L23_mlp": X[te]},
        X_aux=A[te],
    )
    y_bin_te = (y[te] != "human").astype(np.int64)
    auc_all = float(roc_auc_score(y_bin_te, p_te[:, 1]))
    tpr1 = tpr_at_fpr(y_bin_te, p_te[:, 1], 0.01)
    bal_all = float(balanced_accuracy_score(y_bin_te, (p_te[:, 1] >= 0.5).astype(np.int64)))

    u_mask = (y[te] == "human") | (y[te] == "unseen-future-llm")
    auc_unseen = float(roc_auc_score((y[te][u_mask] != "human").astype(np.int64), p_te[u_mask, 1]))
    tpr1_unseen = tpr_at_fpr((y[te][u_mask] != "human").astype(np.int64), p_te[u_mask, 1], 0.01)

    print(
        f"[Human-vs-LLM Synthetic Demo] elapsed={time.time()-t0:.2f}s | OOF AUROC={rep.inner_oof_auroc:.4f}\n"
        f"  All Test (incl. unseen LLM): AUROC={auc_all:.4f} | BalAcc={bal_all:.4f} | TPR@1%FPR={tpr1:.4f}\n"
        f"  Strictly Human vs UNSEEN LLM: AUROC={auc_unseen:.4f} | TPR@1%FPR={tpr1_unseen:.4f}"
    )
    assert auc_all > 0.98 and auc_unseen > 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("synthetic", "csv", "hf_hc3"), default="synthetic")
    ap.add_argument("--csv-path", default="")
    ap.add_argument("--max-samples", type=int, default=3000)
    ap.add_argument("--backbone", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--human-label", default="human")
    ap.add_argument("--save-ckpt", default="results/vox_human_vs_llm.pkl")
    args = ap.parse_args()

    if args.source == "synthetic":
        run_synthetic_demo()
        return

    t0 = time.time()
    df = load_dataframe(args)
    print(f"[Human-vs-LLM] Loaded {len(df):,} passages | classes={df['label'].value_counts().to_dict()}")

    tr, va, te = prompt_grouped_split(df["prompt_id"].to_numpy(), seed=42)
    extractor = VoxCompactExtractor(
        model_name=args.backbone,
        split_sublayers=True,
        trim_sink=2,
        spd_rank=16,
        max_len=args.max_len,
        batch_size=args.batch_size,
    )
    feats = extractor.extract(df["text"].tolist(), show_progress=True)

    # Fit Corpus-Centered Wiener Cross-Role Residualizer strictly on training slice!
    f_tr = {k: v[tr] if isinstance(v, np.ndarray) else {lk: lv[tr] for lk, lv in v.items()} for k, v in feats.items()}
    wiener = fit_wiener_role_residualizers(f_tr, ridge_frac=0.05)
    w_all = apply_wiener_role_residualizers(feats, wiener)

    X_layers_all = dict(feats["X_layers"])
    X_layers_all.update(w_all)

    def _slice_layers(idx: np.ndarray) -> Dict[str, np.ndarray]:
        return {k: v[idx] for k, v in X_layers_all.items()}

    y_all = df["label"].to_numpy(dtype=object)
    p_all = df["prompt_id"].to_numpy()
    det = VoxVoiceDetector(
        mode="human_vs_llm",
        human_label=args.human_label,
        lambda_grid=(0.5, 1.0, 2.0, 4.0),
        use_leace_length_erasure=True,
        use_hierarchy=True,
        use_human_anomaly_guard=True,
    )
    rep = det.fit(
        _slice_layers(tr),
        y_all[tr],
        prompt_ids_fit=p_all[tr],
        X_aux_cal=feats["X_aux"][tr],
        tok_len_cal=feats["tok_len"][tr],
    )
    for split_name, idx in (("Val", va), ("Untouched Test", te)):
        probs = det.predict_proba(_slice_layers(idx), X_aux=feats["X_aux"][idx])
        y_bin = (y_all[idx] != args.human_label).astype(np.int64)
        auc = float(roc_auc_score(y_bin, probs[:, 1]))
        bal = float(balanced_accuracy_score(y_bin, (probs[:, 1] >= 0.5).astype(np.int64)))
        t1 = tpr_at_fpr(y_bin, probs[:, 1], 0.01)
        print(f"  [{split_name:<14s}] AUROC={auc:.4f} | BalAcc={bal:.4f} | TPR@1%FPR={t1:.4f}")

    if args.save_ckpt:
        det.save(args.save_ckpt)
        print(f"[Human-vs-LLM] Saved compact detector -> {args.save_ckpt} (elapsed={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
