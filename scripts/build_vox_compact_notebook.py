"""
Compiles the compact, high-powered VOX-V2 / Human-vs-LLM modules into a clean, self-contained
Google Colab notebook `notebooks/02_vox_compact_voice_and_human_vs_llm.ipynb`.

Includes:
  - `config_data.py`, `lda_basis.py`, `syntactic_residuals.py`
  - `vox_plda.py` (Two-Factor Alternating GLS PLDA + OAS + Spherical Length-Norm + Oblique LEACE + Hierarchical Specialist PLDA)
  - `vox_extractor_v2.py` (Compact single-pass `VoxCompactExtractor` with sink-trimmed `self_attn`/`mlp` hooks,
    Corpus-Centered Wiener Cross-Role Residualizer, Log-Euclidean SPD Covariance, Depth-2 Levy/Wavelets/Lastde++,
    Exact 3-Step Newton Decoding-Physics, & Fixed-BPE 8-Role Syntactic Markov)
  - `sequential_preprompt.py` (Protocol A KV-Cached Exemplar Reranker, Protocol B Self-Echo, Protocol C Meta-Lens)
  - `vox_detector.py` (1-line switchable `VoxVoiceDetector`: `multiclass` <-> `human_vs_llm` <-> `open_set_verify`)
"""

from __future__ import annotations

import json
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "ntl_ext"
OUT_NB = REPO_ROOT / "notebooks" / "02_vox_compact_voice_and_human_vs_llm.ipynb"


def _strip_relative_imports(src: str) -> str:
    lines = src.splitlines()
    out = []
    skip_paren = False
    for line in lines:
        if skip_paren:
            if ")" in line:
                skip_paren = False
            continue
        if re.match(r"^\s*from\s+\.[a-zA-Z0-9_]+\s+import\s+", line):
            if "(" in line and ")" not in line:
                skip_paren = True
            continue
        out.append(line)
    return "\n".join(out).strip() + "\n"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.strip().splitlines()]}


def _code(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in code.rstrip().splitlines()],
    }


def build() -> None:
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    modules = [
        ("Module 1 — Data Splits, Metrics & Leak-Free OOF Fusion", "config_data.py"),
        ("Module 2 — Streaming Shrinkage LDA & Heteroscedastic Shrinkage QDA", "lda_basis.py"),
        ("Module 3 — Function-Word & Syntactic Vocabulary Anchors", "syntactic_residuals.py"),
        ("Module 4 — VOX-PLDA (Two-Factor Mirror GLS, OAS, Spherical Norm, Oblique LEACE, Hierarchical Specialists)", "vox_plda.py"),
        ("Module 5 — VOX-Extractor V2 (`VoxCompactExtractor`, Wiener Residualizer, SPD Cov, Levy/Wavelet/Lastde++, Exact Newton Decoding-Physics)", "vox_extractor_v2.py"),
        ("Module 6 — Sequential Pre-Prompting (Protocol A KV-Cached Reranker, Protocol B Self-Echo, Protocol C Meta-Lens)", "sequential_preprompt.py"),
        ("Module 7 — Compact Drop-In `VoxVoiceDetector` (`multiclass` <-> `human_vs_llm` <-> `open_set_verify`)", "vox_detector.py"),
    ]

    cells = [
        _md(
            """
# VOX-V2 Compact Voice Detector & Human-vs-LLM Classifier

**Strictly local branch:** `exp/markov-preprompt-hardneg` (original `name_that_llm.ipynb` untouched).

### One-Line Task Switching
- **18-Model / 6-Lab Attribution:** `VoxVoiceDetector(mode="multiclass", use_hierarchy=True)`
- **Human vs. LLM Detection (Pangram-style Multi-Voice Marginalized + Unseen-LLM Guard OR Pure 2-Class Binary):**
  `VoxVoiceDetector(mode="human_vs_llm", human_label="human", use_human_anomaly_guard=True)`
- **Zero-Retrain Open-Set Verification:** `det.verify_same_voice_cosine(X_a, X_b)` / `det.human_anomaly_score(X)`

### Compact Single-Pass Feature Footprint (~18 KB / passage)
1. **Sink-trimmed ($t \\ge 2$) `self_attn` + `mlp` means** at early & late observer layers (`Qwen3-8B-Base`, or lighter `Qwen3-4B-Base` / `Qwen3-1.7B-Base`)
2. **Corpus-Centered Wiener Cross-Role Residuals** (`func_word` & `rhet_punct` residualized against `content` via full $d\\times d$ Schur complement)
3. **Log-Euclidean SPD Trajectory Covariance** ($\\mathrm{vech}(\\log C_i)$, exact prompt-shadow translation invariant; exposes RLHF variance collapse)
4. **Raw-Token Depth-2 Levy Path Signatures + Dyadic Haar Wavelets (`TDT`) + `Lastde++`** (68-D, zero `T->32` boxcar distortion)
5. **Exact 3-Step Newton Decoding-Physics** (14-D: $\\hat\\beta_{\\text{MLE}}$, top-64 $\\hat\\beta_{\\text{head}}$, convex 2-D entropy-slope GLM, $\\hat\\beta$-PIT, min-$p$, repetition-penalty $\\Delta_{\\text{rep}}$, NTS)
6. **Fixed-BPE 8-Role Syntactic Markov** (84-D) + **Oblique LEACE** exact length erasure!
"""
        ),
        _code(
            """# Verify lightweight packages
import importlib.util, subprocess, sys
for pkg, mod in [("datasets", "datasets"), ("pyarrow", "pyarrow"), ("accelerate", "accelerate")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Dependencies ready.")
"""
        ),
    ]

    for title, fname in modules:
        raw = (SRC_DIR / fname).read_text(encoding="utf-8")
        cells.append(_md(f"## {title}"))
        cells.append(_code(_strip_relative_imports(raw)))

    cells.append(_md("## Quickstart — Human-vs-LLM Benchmark (Switch `MODE` or `BACKBONE` in 1 Line!)"))
    cells.append(
        _code(
            """# Choose MODE = "human_vs_llm" (HC3 or your own CSV/Parquet) or "multiclass" (Open Pool v23)
BACKBONE = "Qwen/Qwen3-8B-Base"   # Or "Qwen/Qwen3-4B-Base" for <10 GB VRAM!
MAX_SAMPLES = 2000

import json as _json, numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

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
        if len(rows) >= MAX_SAMPLES:
            break
df = pd.DataFrame(rows)
print(f"Loaded {len(df):,} passages:", df["label"].value_counts().to_dict())

# Strict prompt-grouped 60/20/20 split
uniq_p = np.sort(df["prompt_id"].unique())
rng = np.random.default_rng(42)
perm = rng.permutation(uniq_p)
p_tr, p_va, p_te = set(perm[:int(0.6*len(perm))]), set(perm[int(0.6*len(perm)):int(0.8*len(perm))]), set(perm[int(0.8*len(perm)):])
tr = np.where(df["prompt_id"].isin(p_tr))[0]
va = np.where(df["prompt_id"].isin(p_va))[0]
te = np.where(df["prompt_id"].isin(p_te))[0]

extractor = VoxCompactExtractor(model_name=BACKBONE, split_sublayers=True, trim_sink=2, batch_size=24)
feats = extractor.extract(df["text"].tolist(), show_progress=True)

# Fit leak-free Corpus-Centered Wiener Cross-Role Residualizer strictly on `tr`
f_tr = {k: v[tr] if isinstance(v, np.ndarray) else {lk: lv[tr] for lk, lv in v.items()} for k, v in feats.items()}
wiener = fit_wiener_role_residualizers(f_tr, ridge_frac=0.05)
X_all = dict(feats["X_layers"])
X_all.update(apply_wiener_role_residualizers(feats, wiener))

det = VoxVoiceDetector(mode="human_vs_llm", human_label="human", use_leace_length_erasure=True, use_human_anomaly_guard=True)
rep = det.fit(
    {k: v[tr] for k, v in X_all.items()},
    df["label"].iloc[tr].to_numpy(),
    prompt_ids_fit=df["prompt_id"].iloc[tr].to_numpy(),
    X_aux_cal=feats["X_aux"][tr],
    tok_len_cal=feats["tok_len"][tr],
)
print("Fit report:", rep)

for name, idx in (("Val", va), ("Untouched Test", te)):
    probs = det.predict_proba({k: v[idx] for k, v in X_all.items()}, X_aux=feats["X_aux"][idx])
    y_bin = (df["label"].iloc[idx].to_numpy() != "human").astype(int)
    fpr, tpr, _ = roc_curve(y_bin, probs[:, 1])
    tpr1 = float(tpr[np.where(fpr <= 0.01)[0][-1]]) if np.any(fpr <= 0.01) else 0.0
    print(f"[{name:14s}] AUROC={roc_auc_score(y_bin, probs[:, 1]):.4f} | BalAcc={balanced_accuracy_score(y_bin, (probs[:, 1]>=0.5).astype(int)):.4f} | TPR@1%FPR={tpr1:.4f}")

det.save("/content/vox_human_vs_llm.pkl")
print("Saved compact detector checkpoint -> /content/vox_human_vs_llm.pkl")
"""
        ),
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4"},
        },
        "cells": cells,
    }
    OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Built compact VOX-V2 notebook -> {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    build()
