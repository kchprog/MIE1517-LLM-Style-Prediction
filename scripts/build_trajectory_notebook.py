"""
Compiles the modular `src/ntl_ext/*.py` source files into a 100% self-contained, runnable
Jupyter/Colab notebook `notebooks/01_trajectory_probing.ipynb`.

Why self-contained?
When you open `notebooks/01_trajectory_probing.ipynb` in VS Code and attach a remote GPU
kernel via the official `Google.colab` extension (or open it directly in Google Colab web UI),
the remote VM runs `/content/` independently of your local Windows filesystem. Embedding
the exact `src/ntl_ext/` modules cleanly as setup cells guarantees zero `ModuleNotFoundError`
while keeping `src/ntl_ext/` as the single source of truth on local branch `exp/markov-preprompt-hardneg`.
"""

from __future__ import annotations

import json
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "ntl_ext"
OUT_NB = REPO_ROOT / "notebooks" / "01_trajectory_probing.ipynb"


def _strip_relative_imports(src: str) -> str:
    """Convert intra-package relative imports (`from .xyz import ...`) cleanly for flat notebook execution."""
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


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in text.strip().splitlines()],
    }


def _code_cell(code: str) -> dict:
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
        ("Cell 1 — Environment, Drive Cache, Kaggle Dataset & Leak-Free 55/25/20 Split", "config_data.py"),
        ("Cell 2 — Exact Streaming Ledoit-Wolf Shrinkage LDA, Trajectory Basis & Shrinkage QDA", "lda_basis.py"),
        ("Cell 3 — Syntactic Event-Conditioned & Depth/Causal Residual Fingerprinting (`DRIFT-SynRes`)", "syntactic_residuals.py"),
        ("Cell 4 — Single-Pass Full-Sequence Trajectory, Syntactic Residuals & `lm_head` Extractor (`Qwen3-8B-Base`)", "trajectory_extractor.py"),
        ("Cell 5 — Full-Set Bayesian Discrete Markov Chains (1st/2nd Order) & Continuous VAR(1)", "markov_models.py"),
        ("Cell 6 — Non-Linear Trajectory Probes (Multi-Stage 4096-D LDA/QDA, Dilated TCN, BiGRU-SelfAttn)", "neural_trajectory_probes.py"),
        ("Cell 7 — Novel `DRIFT-HardSupCon` (LDA-Whitened Residual-Trajectory Encoder + Memory-Bank Hard-Negative Mining + CosFace)", "hard_residual_supcon.py"),
        ("Cell 8 — Trajectory & Transition Diagnostic Visualizations", "diagnostics.py"),
        ("Cell 9 — End-to-End Full-Set Trajectory & DRIFT-SupLDA Pipeline", "pipeline.py"),
    ]

    cells = [
        _md_cell(
            """
# Name That LLM — DRIFT-SupLDA: Dynamic Residual, Syntactic & Trajectory Fingerprinting

**Local branch:** `exp/markov-preprompt-hardneg` (original `name_that_llm.ipynb` untouched).

### How to Run on Your Colab GPU (Google-Native)
- **Option A — Official `google-colab-cli` (WSL 2) / VS Code Official `Google.colab` Extension:** Connect directly to your Colab **L4 / A100** GPU.
- **Option B — Google Colab Web UI:** Open this notebook → choose **A100** or **L4** GPU → toggle **Notebook access ON** for your existing `KAGGLE_API_TOKEN` secret in the left **Secrets** sidebar (account-wide, zero re-typing).

### Novel Method: `DRIFT-SupLDA` + Full-Sequence Trajectory Probing (Strictly Leak-Free `55 / 25 / 20`)
Samples both **hidden-state progression** and **depth/causal/syntactic residuals** across the entire sequence (`0% → 100%`, `MAX_LEN = 512`) of frozen `Qwen/Qwen3-8B-Base` (`L4, L5, L22, L23` + `lm_head`) in a single resumable pass, fit on the **full set** (`1,457` `tr55` + `~182,226` Open Pool; `0` overlap with `Val=684` or untouched `Test=558`):
1. **Depth & Causal-Innovation Residuals:** Exact block updates $\\Delta_{\\text{depth}} h^{(5)} = h^{(5)} - h^{(4)}$ and $\\Delta_{\\text{depth}} h^{(23)} = h^{(23)} - h^{(22)}$ plus causal running innovation $\\bar{r} = \\overline{h_t - \\bar{h}_{1:t-1}}$ (cancelling static prompt shadow $\\mu_p$ at test time).
2. **Syntactic Event-Conditioned Residual Fingerprinting:** Token-level classification into 5 universal syntactic roles (`SENT_START`, `FUNC_WORD`, `CONTENT`, `CLAUSE_PUNCT`, `SENT_END`) yields full-`4096-D` topic-cancelled syntactic contrast $\\bar{h}_{\\text{FUNC+PUNCT}} - \\bar{h}_{\\text{CONTENT}}$, sentence cadence $\\bar{h}_{\\text{END}} - \\bar{h}_{\\text{START}}$, clause-boundary impulse curvature, and a pure vocabulary-free 48-D 5-state syntactic Markov fingerprint.
3. **Full-4096-D Multi-Stage Progression LDA + Shrinkage QDA (`T1`):** `Q1..Q4`, self-cancelling `Q4 − Q1` drift, Legendre slope/curvature, and class-specific covariance QDA.
4. **Full-Set Bayesian Discrete Markov Chains (`T2`) & Continuous Closed-Form `VAR(1)` (`T3`):** 1st/2nd-order transition matrices, spectral mixing gaps, entropy rates, $18\\times 18$ JS-divergence clustering, and continuous linear-Gaussian transition dynamics.
5. **Novel `DRIFT-HardSupCon` (`T4/DRIFT`):** Dual-stream encoder fusing **analytically pool-LDA-whitened residual/syntactic views** with **passage-centered temporal residual trajectories** (`v_t - mean(v)`, `dv_t`, `u_seq`), trained with a **Cross-Batch Memory Queue (`Q=2048`) Online Hard-Negative Mirror-SupCon + CosFace Angular Margin + 2-Round Pangram-Style Pool Hard-Negative Mining**!
6. **Leak-Free Inner-OOF Temperature-Calibrated Fusion (`T5`)** vs. Champion `M4` (`53.94%–55.02%` untouched test Bal Acc / `0.9485` AUROC).
"""
        ),
        _code_cell(
            """# Install / verify lightweight dependencies (Colab usually has torch/transformers preinstalled)
import importlib.util, subprocess, sys
for pkg, mod in [("kagglehub", "kagglehub"), ("pyarrow", "pyarrow"), ("accelerate", "accelerate")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
print("Dependencies verified.")
"""
        ),
    ]

    for title, fname in modules:
        raw = (SRC_DIR / fname).read_text(encoding="utf-8")
        # Keep matplotlib inline in notebook instead of forcing Agg backend
        if fname == "diagnostics.py":
            raw = raw.replace('matplotlib.use("Agg")\n', "")
        cleaned = _strip_relative_imports(raw)
        cells.append(_md_cell(f"## {title}"))
        cells.append(_code_cell(cleaned))

    cells.append(_md_cell("## Cell 8 — Run Full-Sequence Trajectory Probing (`FAST_DEBUG = False` for Full 182k Set)"))
    cells.append(
        _code_cell(
            """# Flip FAST_DEBUG = True for a ~2-minute smoke test; keep False for the FULL 2,699 + 182k set!
FAST_DEBUG = False

# Optional: if running via VS Code Google.colab extension where Colab Secrets (userdata)
# aren't forwarded automatically AND datasets aren't already cached on Drive, uncomment once:
# import os; os.environ["KAGGLE_API_TOKEN"] = "<your_token>"

summary = run_trajectory_probing_suite(
    fast_debug=FAST_DEBUG,
    model_name="Qwen/Qwen3-8B-Base",
    layer_ids=(5, 23),
    max_len=512,
    batch_size=None,     # auto: 24 on A100 (>=38GB), 16 on L4 (>=20GB), 8 on T4
    pilot_pool_rows=12_000,
    n_res_dims=30,
    markov_states=32,
    pre_epochs=8,
    ft_epochs=20,
    seed=42,
)
"""
        )
    )
    cells.append(_md_cell("## Cell 9 — Summary Benchmark Table & Inline Diagnostic Figures"))
    cells.append(
        _code_cell(
            """import pandas as pd
from IPython.display import Image, display

rows = []
for name, rec in summary["results"].items():
    v, t = rec["val"], rec["test"]
    rows.append({
        "Model": name,
        "Val Bal": v["bal_acc"],
        "Test Bal": t["bal_acc"],
        "Val AUROC": v["auroc_ovr"],
        "Test AUROC": t["auroc_ovr"],
        "Val Lab": v["lab_bal_acc"],
        "Test Lab": t["lab_bal_acc"],
        "Val Top3": v["top3"],
        "Test Top3": t["top3"],
        "Test LabBlock": t["true_lab_block"],
    })
df_res = pd.DataFrame(rows).set_index("Model").sort_values("Test Bal", ascending=False)
display(df_res.round(4))

print("\\nMarkov Lab-Clustering JS Ratios:")
for k, v in summary["diagnostics"].items():
    if isinstance(v, dict) and "inter_over_intra_ratio" in v:
        print(f"  {k}: intra_lab_JS={v['intra_lab_js']:.4f} | inter_lab_JS={v['inter_lab_js']:.4f} | ratio={v['inter_over_intra_ratio']:.2f}x")

for label, fpath in summary["figures"].items():
    print(f"\\n--- {label}: {fpath} ---")
    display(Image(filename=fpath))
"""
        )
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
    print(f"Built self-contained notebook -> {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    build()
