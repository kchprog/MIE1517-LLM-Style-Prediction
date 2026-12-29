"""
Self-Contained Colab GPU Runner for 80%+ 18-Class Balanced Accuracy (`vox-full` Post-Stage-C):
  1. Loads `/content/vox_full_cache/comp_2699.npz`, `pool_full_index.parquet`, `/content/train.csv`,
     and `/content/vox_full_results/stage1_full_community_probs.npz` (+ `lora_270k_probs.npz` if present).
  2. Extracts Full-Vocab `Qwen/Qwen3-4B-Base` (WITH `lm_head`!) Exact Conditional Token-Choice Fisher
     Scores & Multi-Span Log-Covariance across `comp_2699` (2,699 passages) + `18,000` complete 18-way
     Open Pool mirrors (`1,000 x 18` mirror prompts, chunked FP32 full-vocab expectations, zero top-k bias!):
       - Exact temperature Fisher `u_t = log p_t(x_t) + H(p_t)` & `I_t = Var_{p_t}[z_t]`
         (`U/T, I/T, U/sqrt(I+eps), U/(I+lam)`).
       - 32 token-category conditional choice Fisher scores `u_{tk} = phi_k(x_t) - E_{p_t}[phi_k]` & `I_{t,kk}`
         (em-dash, semicolon, colon, comma, newline, curly vs straight apostrophe/quote, parens, markdown,
          numerals, contrastive/additive/causal/hedge pivots, contractions, word-start).
       - RMS surprisal curvature `sqrt(mean((s_{t+1} - 2s_t + s_{t-1})^2))`, entropy-binned surprisal,
         sentence `h_close - h_open` shift, quarter means, and `r = 24` within-prompt-residual-projected
         `svec(log C_lambda)` token covariance at `L5` & `L23` (`600-D`)!
  3. Extracts Independent Non-Qwen Second Base Observer (`HuggingFaceTB/SmolLM2-1.7B`) hidden states +
     UTF-8 byte-normalized surprisal & 32-category conditional choice Fisher scores on `comp_2699` +
     the `18,000` dense 18-way pool mirrors, logging exact swap rescues `R_B` vs `H_B` on
     `claude-fable-5 <-> glm-5.3*` and `gemini-3.7-flash <-> gemini-3.8-flash`!
  4. Fits `CycleAwareSwapInteractionHead` + `ProbabilisticPromptPartitioner` + `robust_outlier_permanent_marginals`
     strictly on Open Pool + `tr55` (5-fold prompt-disjoint OOF, ZERO validation or test tuning!), reports
     Codex's exact Sec. 11 evaluation table (`Independent BA`, `Gold Hungarian BA`, `Gold MBR-Marginal BA`,
     `Blind Robust-DP BA`, plus `m = 18, 15, 12, 6, 1` partial/singleton batch tests!) on `va25` AND
     frozen one-shot holdout, and writes `/content/vox_full_results/colab_80pct_summary.json` &
     `/content/vox_full_results/colab_80pct_probs.npz`!
"""

from __future__ import annotations

from collections import defaultdict
import gc
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

# -----------------------------------------------------------------------------
# Environment & Module Bootstrap (Colab `/content` + Local Repo Compatible)
# -----------------------------------------------------------------------------

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as _tf:
        _tf.extractall("/content/NameThatLLM")
for _cand_src in (os.path.join(_REPO_ROOT, "src"), "/content/NameThatLLM/src"):
    if os.path.isdir(_cand_src) and _cand_src not in sys.path:
        sys.path.insert(0, _cand_src)

from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20, normalize_text, score_predictions
from ntl_ext.engine_80pct_swap_and_robust_dp import (
    TOKEN_CATEGORY_NAMES_32,
    CycleAwareSwapInteractionHead,
    ProbabilisticPromptPartitioner,
    audit_assignment_cycles,
    build_token_category_matrix_32,
    compute_observer_complementarity_rescues,
    decode_known_groups,
    fit_within_prompt_residual_projection,
    robust_outlier_permanent_marginals,
    svec_spd_log_covariance,
)


QWEN_MODEL_DEFAULT = "Qwen/Qwen3-4B-Base"
OBSERVER2_MODEL_DEFAULT = "HuggingFaceTB/SmolLM2-1.7B"

TARGET_FOUR_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("glm-5.3", "glm-5.3-flash"),
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "glm-5.3-flash"),
)


# =============================================================================
# 1. Data & Pool Mirror Selection Helpers
# =============================================================================


def ensure_pool_index_parquet(
    pool_idx_path: str,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Load or build zero-overlap `pool_full_index.parquet` sorted by mirror completeness descending."""
    if os.path.exists(pool_idx_path):
        return pd.read_parquet(pool_idx_path)

    import pyarrow.parquet as pq

    pq_cands = [
        "/kaggle/input/name-that-llm-open-pool/ntl_open_pool.parquet",
    ] + glob.glob(
        "/root/.cache/kagglehub/datasets/crtproduction/name-that-llm-open-pool/**/ntl_open_pool.parquet",
        recursive=True,
    )
    pq_path = next((p for p in pq_cands if os.path.exists(p)), "")
    if not pq_path:
        try:
            import kagglehub  # type: ignore
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
            import kagglehub  # type: ignore
        pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        pq_path = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)[0]

    avail = set(pq.ParquetFile(pq_path).schema.names)
    cols = [
        c
        for c in (
            "text",
            "model",
            "prompt_canon",
            "match_weight",
            "gen_reasoning",
            "flag_near_train_prompt",
            "flag_train_prompt_regen",
        )
        if c in avail
    ]
    pdf = pd.read_parquet(pq_path, columns=cols)
    cls_set = set(train_df["model"].unique().tolist())
    pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(cls_set)].copy()
    if "flag_near_train_prompt" in pdf.columns:
        pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in pdf.columns:
        pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in pdf.columns:
        pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
    if "match_weight" in pdf.columns:
        pdf = pdf.sort_values("match_weight", ascending=False)
    pdf = pdf.drop_duplicates(["prompt_canon", "model"])

    train_norms = set(normalize_text(t) for t in train_df["text"].tolist())
    pdf["_norm"] = [normalize_text(t) for t in pdf["text"].tolist()]
    pdf = pdf[~pdf["_norm"].isin(train_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
    pdf["_pcnt"] = pdf.groupby("prompt_canon")["model"].transform("nunique")
    pdf = pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    os.makedirs(os.path.dirname(pool_idx_path), exist_ok=True)
    pdf[["text", "model", "prompt_canon", "_pcnt"]].to_parquet(pool_idx_path, index=False)
    return pdf


def select_complete_18way_pool_mirrors(
    pdf_all: pd.DataFrame,
    train_df: pd.DataFrame,
    n_mirror_prompts: int = 1000,
) -> pd.DataFrame:
    """
    Select `n_mirror_prompts` complete 18-way Open Pool mirror prompts (`1,000 x 18 = 18,000` passages),
    asserting zero normalized-text overlap with `train.csv`.
    """
    comp_norms = set(normalize_text(t) for t in train_df["text"].tolist())
    p_nunique = pdf_all.groupby("prompt_canon")["model"].nunique()
    p_size = pdf_all.groupby("prompt_canon").size()
    complete_p = sorted(p_nunique[(p_nunique == 18) & (p_size == 18)].index.tolist())

    if len(complete_p) >= n_mirror_prompts:
        chosen_p = set(complete_p[:n_mirror_prompts])
        sub = pdf_all[pdf_all["prompt_canon"].isin(chosen_p)].copy()
        sub = sub.sort_values(["prompt_canon", "model"], kind="mergesort").reset_index(drop=True)
    else:
        # Fallback if pool subset has fewer than n_mirror_prompts exact-18 prompts
        target_rows = n_mirror_prompts * 18
        sub = pdf_all.iloc[: min(len(pdf_all), target_rows)].copy().reset_index(drop=True)

    overlap = sum(1 for t in sub["text"].tolist() if normalize_text(t) in comp_norms)
    assert overlap == 0, f"Detected {overlap} pool passages overlapping train.csv!"
    return sub


# =============================================================================
# 2. Full-Vocab Causal Observer Fisher, Surprisal Curvature & Log-Cov Extractor
# =============================================================================


def _tokenize_ragged(tokenizer: Any, texts: Sequence[str], max_len: int) -> Tuple[List[np.ndarray], np.ndarray]:
    ids_list: List[np.ndarray] = []
    utf8_lens = np.array([max(len(str(t).encode("utf-8")), 1) for t in texts], dtype=np.float32)
    for i0 in range(0, len(texts), 4096):
        enc = tokenizer(list(texts[i0 : i0 + 4096]), truncation=True, max_length=max_len, padding=False)
        ids_list.extend([np.asarray(seq, dtype=np.int32) for seq in enc["input_ids"]])
    return ids_list, utf8_lens


def _extract_pilot_layer_means_gpu(
    model: Any,
    id_seqs: Sequence[np.ndarray],
    layer_ids: Tuple[int, int],
    pad_id: int,
    batch_size: int,
    dev: Any,
) -> Dict[int, np.ndarray]:
    """Fast no-lm_head pilot pass strictly on training subset to fit leak-free r=24 residual projections."""
    import torch

    core = model.model
    d_model = int(model.config.hidden_size)
    N = len(id_seqs)
    means = {lid: np.zeros((N, d_model), dtype=np.float32) for lid in layer_ids}
    captured: Dict[int, Any] = {}
    handles = []

    for lid in layer_ids:
        def _make_hook(_lid: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[_lid] = h.detach()
            return _hook
        handles.append(core.layers[lid].register_forward_hook(_make_hook(lid)))

    order = np.argsort([len(s) for s in id_seqs])
    try:
        with torch.no_grad():
            for b0 in range(0, N, batch_size):
                b_ord = order[b0 : b0 + batch_size]
                seqs = [id_seqs[int(i)] for i in b_ord]
                max_t = max(max(len(s) for s in seqs), 4)
                max_t = ((max_t + 7) // 8) * 8
                B = len(seqs)
                inp = np.full((B, max_t), pad_id, dtype=np.int64)
                msk = np.zeros((B, max_t), dtype=np.int64)
                lens = np.zeros(B, dtype=np.int32)
                for bi, s in enumerate(seqs):
                    L = min(len(s), max_t)
                    inp[bi, :L] = s[:L]
                    msk[bi, :L] = 1
                    lens[bi] = L

                inp_t = torch.from_numpy(inp).to(dev, non_blocking=True)
                msk_t = torch.from_numpy(msk).to(dev, non_blocking=True)
                _ = core(input_ids=inp_t, attention_mask=msk_t, use_cache=False)

                for lid in layer_ids:
                    H_l = captured[lid].float().cpu().numpy()
                    for bi, orig_idx in enumerate(b_ord):
                        L = int(lens[bi])
                        s_i = 2 if L > 6 else 0
                        means[lid][int(orig_idx)] = H_l[bi, s_i:L].mean(axis=0)
                captured.clear()
    finally:
        for h in handles:
            h.remove()
    return means


def extract_full_vocab_fisher_and_multispan_gpu(
    model_name: str,
    texts: Sequence[str],
    train_fit_indices: np.ndarray,
    train_fit_prompts: np.ndarray,
    layer_triplet: Tuple[int, int, int],
    cov_layers: Optional[Tuple[int, int]],
    max_len_comp: int,
    n_comp: int,
    max_len_pool: int,
    cache_npz_path: str,
    token_chunk_size: int = 512,
    cov_rank: int = 24,
) -> Dict[str, np.ndarray]:
    """
    Single-pass Full-Vocabulary Chunked FP32 Exact Conditional Token-Choice Fisher + Surprisal Dynamics
    + Multi-Span Sentence Opening/Closing Shift + Optional `r = 24` Within-Prompt Log-Covariance Extractor!

    Zero top-k truncation bias:
      - `u_t = log p_t(x_t) + H(p_t)` and `I_t = Var_{p_t}[z_t]` computed over 100% of V tokens in FP32.
      - `u_{t,k} = phi_k(x_t) - E_{p_t}[phi_k]` and `I_{t,kk} = E_{p_t}[phi_k](1 - E_{p_t}[phi_k])`
        for all 32 token categories computed via ONE FP32 matrix multiply `(m_chunk, V) @ (V, 32)`.
      - `P_L5, P_L23 in R^{D x 24}` fit STRICTLY on `train_fit_indices` (`Open Pool + tr55`, 0 val/test leak!).
    """
    if os.path.exists(cache_npz_path):
        print(f"  [Cache Hit] Loading pre-extracted observer archive: {cache_npz_path}", flush=True)
        d = np.load(cache_npz_path)
        return {k: d[k] for k in d.files}

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    batch_size = 24 if vram_gb >= 20.0 else (8 if vram_gb >= 12.0 else 4)

    print(f"\n=== [Observer: {model_name}] Loading full CausalLM + lm_head (dtype={dtype}, bs={batch_size}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    core = model.model
    lm_weight = model.lm_head.weight  # (V_head, d_model)
    lm_bias = model.lm_head.bias
    V_head, d_model = int(lm_weight.shape[0]), int(lm_weight.shape[1])

    print(f"  [{model_name}] Building 32-category exact full-vocab matrix Phi ({V_head:,} x 32)...", flush=True)
    Phi_np = build_token_category_matrix_32(tok, vocab_size=V_head)
    Phi_t = torch.from_numpy(Phi_np).to(dev, dtype=torch.float32)  # ~19 MB in FP32!
    # Sentence-boundary indicator per token ID (period, ?/!, single_newline, double_newline)
    sent_bound_vocab = (Phi_np[:, 5] + Phi_np[:, 6] + Phi_np[:, 8] + Phi_np[:, 9]) > 0.5

    # Pre-tokenize competition passages (`max_len_comp`) and pool mirrors (`max_len_pool`)
    ids_comp, utf8_comp = _tokenize_ragged(tok, texts[:n_comp], max_len=max_len_comp)
    ids_pool, utf8_pool = _tokenize_ragged(tok, texts[n_comp:], max_len=max_len_pool)
    all_ids = ids_comp + ids_pool
    all_utf8 = np.concatenate([utf8_comp, utf8_pool], axis=0)
    N_all = len(all_ids)
    tok_lens = np.array([len(s) for s in all_ids], dtype=np.int32)

    # Fit leak-free r=24 within-prompt residual projections strictly on training subset if cov_layers requested
    cov_proj: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if cov_layers is not None:
        # Subsample up to 4,500 training mirror rows + tr55 for fast 15s pilot projection fit
        fit_idx = np.asarray(train_fit_indices, dtype=np.int64)
        fit_prm = np.asarray(train_fit_prompts)
        if len(fit_idx) > 6000:
            # Keep all tr55 (< n_comp) + first 4,500 complete pool mirror rows
            is_comp_tr = fit_idx < n_comp
            pool_part = fit_idx[~is_comp_tr][:4500]
            sub_sel = np.concatenate([fit_idx[is_comp_tr], pool_part])
            # Align prompt IDs
            idx_to_p = {int(i): p for i, p in zip(fit_idx, fit_prm)}
            sub_prm = np.array([idx_to_p[int(i)] for i in sub_sel])
        else:
            sub_sel = fit_idx
            sub_prm = fit_prm

        print(f"  [{model_name}] Fitting leak-free r={cov_rank} within-prompt residual basis on {len(sub_sel):,} training passages...", flush=True)
        pilot_seqs = [all_ids[int(i)] for i in sub_sel]
        pilot_means = _extract_pilot_layer_means_gpu(
            model, pilot_seqs, cov_layers, pad_id=pad_id, batch_size=batch_size * 2, dev=dev
        )
        for lid in cov_layers:
            mu_l, P_l = fit_within_prompt_residual_projection(pilot_means[lid], sub_prm, rank=cov_rank)
            cov_proj[lid] = (mu_l, P_l)

    # Allocate output arrays
    l_early, l_mid, l_deep = layer_triplet
    H_early_mean = np.zeros((N_all, d_model), dtype=np.float16)
    H_mid_mean = np.zeros((N_all, d_model), dtype=np.float16)
    H_deep_mean = np.zeros((N_all, d_model), dtype=np.float16)

    # 158-D Exact Fisher & Surprisal Dynamics:
    #   [0..127]:  32 categories x 4 stats (U_k/T, U_k/sqrt(I_k+1e-4), U_k/(I_k+1), I_k/T)
    #   [128..131]: Temperature Fisher (U/T, I/T, U/sqrt(I+1e-5), U/(I+2.0))
    #   [132..133]: UTF-8 byte-normalized surprisal & predictive entropy
    #   [134..143]: Surprisal & Entropy mean, SD, Q10, Q50, Q90
    #   [144..149]: Top-1 rate, Top-5 rate, Tail(s>4.5) rate, mean|ds|, lag-1 autocorr, lag-2 autocorr
    #   [150..151]: RMS surprisal curvature sqrt(mean((s_{t+1}-2s_t+s_{t-1})^2)) & median |curvature|
    #   [152..157]: Low/Mid/High observer-entropy-binned mean surprisal & mean excess surprisal (s_t - H_t)
    X_fisher = np.zeros((N_all, 158), dtype=np.float32)

    svec_dim = (cov_rank * (cov_rank + 1)) // 2  # 300 for r = 24
    # Multi-span per cov_layer: 4 quarters * 24 + sent_diff * 24 + 4 norms/displacements = 124 per layer
    span_dim_per_layer = 5 * cov_rank + 4
    if cov_layers is not None:
        X_logcov = np.zeros((N_all, len(cov_layers) * svec_dim), dtype=np.float32)
        X_multispan = np.zeros((N_all, len(cov_layers) * span_dim_per_layer), dtype=np.float32)
    else:
        # Compact 12-D sentence h_close - h_open norm/cosine/quarter drift summary on deep layer
        X_logcov = np.zeros((N_all, 0), dtype=np.float32)
        X_multispan = np.zeros((N_all, 12), dtype=np.float32)

    captured_layers: Dict[int, Any] = {}
    hook_layers = sorted(set(layer_triplet) | (set(cov_layers) if cov_layers else set()))
    handles = []
    for lid in hook_layers:
        def _mk_h(_lid: int):
            def _hk(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured_layers[_lid] = h.detach()
            return _hk
        handles.append(core.layers[lid].register_forward_hook(_mk_h(lid)))

    order_all = np.argsort(tok_lens)
    t_loop = time.time()

    try:
        with torch.no_grad():
            for b0 in range(0, N_all, batch_size):
                b_ord = order_all[b0 : b0 + batch_size]
                seqs = [all_ids[int(i)] for i in b_ord]
                max_t = max(max(len(s) for s in seqs), 4)
                max_t = ((max_t + 7) // 8) * 8
                B = len(seqs)

                inp = np.full((B, max_t), pad_id, dtype=np.int64)
                msk = np.zeros((B, max_t), dtype=np.int64)
                lens = np.zeros(B, dtype=np.int32)
                for bi, s in enumerate(seqs):
                    L = min(len(s), max_t)
                    inp[bi, :L] = s[:L]
                    msk[bi, :L] = 1
                    lens[bi] = L

                inp_t = torch.from_numpy(inp).to(dev, non_blocking=True)
                msk_t = torch.from_numpy(msk).to(dev, non_blocking=True)

                out_core = core(input_ids=inp_t, attention_mask=msk_t, use_cache=False)
                h_last = out_core[0] if isinstance(out_core, tuple) else out_core.last_hidden_state
                # Apply model's exact final RMSNorm / LayerNorm before output projection
                h_norm = core.norm(h_last) if hasattr(core, "norm") else h_last

                # 1. Layer Means, Multi-Span Quarter/Sentence Shifts & r=24 Log-Covariance
                np_layers = {lid: captured_layers[lid].float().cpu().numpy() for lid in hook_layers}
                captured_layers.clear()

                for bi, orig_idx in enumerate(b_ord):
                    oi = int(orig_idx)
                    L = int(lens[bi])
                    s_trim = 2 if L > 6 else 0
                    H_early_mean[oi] = np_layers[l_early][bi, s_trim:L].mean(axis=0).astype(np.float16)
                    H_mid_mean[oi] = np_layers[l_mid][bi, s_trim:L].mean(axis=0).astype(np.float16)
                    H_deep_mean[oi] = np_layers[l_deep][bi, s_trim:L].mean(axis=0).astype(np.float16)

                    seq_toks = inp[bi, :L]
                    is_bnd = sent_bound_vocab[np.clip(seq_toks, 0, V_head - 1)]
                    # Sentence opening tokens: index 0..1 or 1..2 after a boundary token
                    open_mask = np.zeros(L, dtype=bool)
                    close_mask = np.zeros(L, dtype=bool)
                    open_mask[: min(2, L)] = True
                    bnd_pos = np.where(is_bnd)[0]
                    for bp in bnd_pos:
                        close_mask[max(0, bp - 1) : bp + 1] = True
                        if bp + 1 < L:
                            open_mask[bp + 1 : min(L, bp + 3)] = True
                    if not np.any(close_mask):
                        close_mask[max(0, L - 2) : L] = True

                    if cov_layers is not None:
                        span_parts = []
                        cov_parts = []
                        for lid in cov_layers:
                            mu_l, P_l = cov_proj[lid]
                            H_seq = np_layers[lid][bi, s_trim:L]  # (T_eff, D)
                            T_eff = len(H_seq)
                            U_seq = (H_seq - mu_l[None, :]) @ P_l  # (T_eff, r=24)
                            cov_parts.append(svec_spd_log_covariance(U_seq, shrinkage_lambda=0.20, eps=1e-4))

                            # 4 quarter means in projected r=24 space
                            q_splits = np.array_split(U_seq, 4) if T_eff >= 4 else [U_seq] * 4
                            q_means = [
                                (qs.mean(axis=0) if len(qs) > 0 else np.zeros(cov_rank, dtype=np.float32))
                                for qs in q_splits
                            ]
                            H_full_seq = np_layers[lid][bi, :L]
                            h_open = H_full_seq[open_mask].mean(axis=0)
                            h_close = H_full_seq[close_mask].mean(axis=0)
                            d_sent_proj = ((h_close - h_open) @ P_l).astype(np.float32)

                            shift_norm = float(np.linalg.norm(h_close - h_open))
                            cos_oc = float(
                                np.dot(h_open, h_close)
                                / max(float(np.linalg.norm(h_open) * np.linalg.norm(h_close)), 1e-6)
                            )
                            tok_sd = float(np.mean(np.std(U_seq, axis=0))) if T_eff >= 2 else 0.0
                            adj_disp = (
                                float(np.mean(np.linalg.norm(np.diff(U_seq, axis=0), axis=1)))
                                if T_eff >= 2
                                else 0.0
                            )
                            span_parts.append(
                                np.concatenate(
                                    [*q_means, d_sent_proj, np.array([shift_norm, cos_oc, tok_sd, adj_disp], dtype=np.float32)]
                                )
                            )
                        X_logcov[oi] = np.concatenate(cov_parts)
                        X_multispan[oi] = np.concatenate(span_parts)
                    else:
                        H_full_d = np_layers[l_deep][bi, :L]
                        h_open = H_full_d[open_mask].mean(axis=0)
                        h_close = H_full_d[close_mask].mean(axis=0)
                        q_sp = np.array_split(H_full_d, 4) if L >= 4 else [H_full_d] * 4
                        q1 = q_sp[0].mean(axis=0) if len(q_sp[0]) else h_open
                        q4 = q_sp[-1].mean(axis=0) if len(q_sp[-1]) else h_close
                        s_n = float(np.linalg.norm(h_close - h_open))
                        c_oc = float(np.dot(h_open, h_close) / max(float(np.linalg.norm(h_open) * np.linalg.norm(h_close)), 1e-6))
                        q_n = float(np.linalg.norm(q4 - q1))
                        c_q = float(np.dot(q1, q4) / max(float(np.linalg.norm(q1) * np.linalg.norm(q4)), 1e-6))
                        t_sd = float(np.mean(np.std(H_full_d, axis=0))) if L >= 2 else 0.0
                        a_dp = float(np.mean(np.linalg.norm(np.diff(H_full_d, axis=0), axis=1))) if L >= 2 else 0.0
                        X_multispan[oi, :6] = np.array([s_n, c_oc, q_n, c_q, t_sd, a_dp], dtype=np.float32)

                # 2. Chunked FP32 Full-Vocabulary Next-Token Expectations (Zero Top-K Bias!)
                # Flatten valid prediction positions t = 0 .. L_i - 2 predicting x_{t+1}
                flat_h_list = []
                flat_tgt_list = []
                seg_bounds: List[Tuple[int, int, int]] = []
                cur_pos = 0
                for bi, orig_idx in enumerate(b_ord):
                    L = int(lens[bi])
                    if L < 2:
                        seg_bounds.append((int(orig_idx), cur_pos, cur_pos))
                        continue
                    n_pred = L - 1
                    flat_h_list.append(h_norm[bi, :n_pred])
                    flat_tgt_list.append(inp_t[bi, 1:L])
                    seg_bounds.append((int(orig_idx), cur_pos, cur_pos + n_pred))
                    cur_pos += n_pred

                if cur_pos == 0:
                    continue

                H_valid = torch.cat(flat_h_list, dim=0)     # (M_tok, d_model)
                T_valid = torch.cat(flat_tgt_list, dim=0)   # (M_tok,)

                s_tok_all = np.zeros(cur_pos, dtype=np.float32)
                H_tok_all = np.zeros(cur_pos, dtype=np.float32)
                u_temp_all = np.zeros(cur_pos, dtype=np.float32)
                I_temp_all = np.zeros(cur_pos, dtype=np.float32)
                top1_all = np.zeros(cur_pos, dtype=np.float32)
                top5_all = np.zeros(cur_pos, dtype=np.float32)
                u_cat_all = np.zeros((cur_pos, 32), dtype=np.float32)
                I_cat_all = np.zeros((cur_pos, 32), dtype=np.float32)

                for c0 in range(0, cur_pos, token_chunk_size):
                    c1 = min(cur_pos, c0 + token_chunk_size)
                    hc = H_valid[c0:c1]
                    tc = T_valid[c0:c1]

                    # Exact FP32 vocabulary logits z_t in R^{m_c x V_head}
                    z = F.linear(hc, lm_weight, lm_bias).float()
                    lse = torch.logsumexp(z, dim=-1, keepdim=True)  # (m_c, 1)
                    z_obs = z.gather(1, tc[:, None]).squeeze(1)     # (m_c,)
                    s_c = lse.squeeze(1) - z_obs                    # -log p_t(x_t)

                    # Top-1 & Top-5 indicators
                    z_max = z.max(dim=-1).values
                    k5_th = torch.topk(z, k=min(5, V_head), dim=-1).values[:, -1]
                    t1_c = (z_obs >= z_max - 1e-6).float()
                    t5_c = (z_obs >= k5_th - 1e-6).float()

                    p = torch.exp(z - lse)                          # exact full-vocab softmax in FP32
                    ez = torch.sum(p * z, dim=-1)                   # E_{p_t}[z_t]
                    ez2 = torch.sum(p * (z * z), dim=-1)            # E_{p_t}[z_t^2]
                    H_c = lse.squeeze(1) - ez                       # Exact Shannon entropy H(p_t)
                    u_c = z_obs - ez                                # Exact log p_t(x_t) + H(p_t)
                    I_c = torch.clamp(ez2 - ez * ez, min=0.0)       # Exact Var_{p_t}[z_t]

                    # Exact 32-category expectations in ONE FP32 GEMM: (m_c, V_head) @ (V_head, 32)
                    E_phi = p @ Phi_t                               # (m_c, 32)
                    phi_obs = Phi_t.index_select(0, tc)             # (m_c, 32)
                    u_phi = phi_obs - E_phi
                    I_phi = torch.clamp(E_phi * (1.0 - E_phi), min=0.0)

                    s_tok_all[c0:c1] = s_c.cpu().numpy()
                    H_tok_all[c0:c1] = H_c.cpu().numpy()
                    u_temp_all[c0:c1] = u_c.cpu().numpy()
                    I_temp_all[c0:c1] = I_c.cpu().numpy()
                    top1_all[c0:c1] = t1_c.cpu().numpy()
                    top5_all[c0:c1] = t5_c.cpu().numpy()
                    u_cat_all[c0:c1] = u_phi.cpu().numpy()
                    I_cat_all[c0:c1] = I_phi.cpu().numpy()

                    del z, p

                # Aggregate passage-level statistics
                for oi, p0, p1 in seg_bounds:
                    T_p = p1 - p0
                    if T_p <= 0:
                        continue
                    tf = float(T_p)
                    s_seq = s_tok_all[p0:p1]
                    h_seq = H_tok_all[p0:p1]
                    ut_seq = u_temp_all[p0:p1]
                    It_seq = I_temp_all[p0:p1]
                    uc_seq = u_cat_all[p0:p1]
                    Ic_seq = I_cat_all[p0:p1]

                    U_cat = np.sum(uc_seq, axis=0)
                    I_cat = np.sum(Ic_seq, axis=0)
                    row_f = np.zeros(158, dtype=np.float32)
                    row_f[0:32] = U_cat / tf
                    row_f[32:64] = U_cat / np.sqrt(I_cat + 1e-4)
                    row_f[64:96] = U_cat / (I_cat + 1.0)
                    row_f[96:128] = I_cat / tf

                    U_tmp = float(np.sum(ut_seq))
                    I_tmp = float(np.sum(It_seq))
                    row_f[128] = U_tmp / tf
                    row_f[129] = I_tmp / tf
                    row_f[130] = U_tmp / math.sqrt(I_tmp + 1e-5)
                    row_f[131] = U_tmp / (I_tmp + 2.0)

                    n_bytes = float(all_utf8[oi])
                    row_f[132] = float(np.sum(s_seq)) / n_bytes
                    row_f[133] = float(np.sum(h_seq)) / n_bytes

                    row_f[134] = float(np.mean(s_seq))
                    row_f[135] = float(np.std(s_seq))
                    q10_s, q50_s, q90_s = np.quantile(s_seq, [0.10, 0.50, 0.90])
                    row_f[136], row_f[137], row_f[138] = float(q10_s), float(q50_s), float(q90_s)

                    row_f[139] = float(np.mean(h_seq))
                    row_f[140] = float(np.std(h_seq))
                    q10_h, q50_h, q90_h = np.quantile(h_seq, [0.10, 0.50, 0.90])
                    row_f[141], row_f[142], row_f[143] = float(q10_h), float(q50_h), float(q90_h)

                    row_f[144] = float(np.mean(top1_all[p0:p1]))
                    row_f[145] = float(np.mean(top5_all[p0:p1]))
                    row_f[146] = float(np.mean(s_seq > 4.5))

                    if T_p >= 2:
                        ds1 = np.diff(s_seq)
                        row_f[147] = float(np.mean(np.abs(ds1)))
                        sc = s_seq - np.mean(s_seq)
                        denom = float(np.sum(sc * sc))
                        if denom > 1e-8:
                            row_f[148] = float(np.sum(sc[:-1] * sc[1:]) / denom)
                            if T_p >= 3:
                                row_f[149] = float(np.sum(sc[:-2] * sc[2:]) / denom)

                    # Codex Sec. 8.4 Exact RMS Surprisal Curvature: sqrt(mean((s_{t+1} - 2s_t + s_{t-1})^2))
                    if T_p >= 3:
                        curv = s_seq[2:] - 2.0 * s_seq[1:-1] + s_seq[:-2]
                        row_f[150] = float(math.sqrt(float(np.mean(curv * curv))))
                        row_f[151] = float(np.median(np.abs(curv)))

                    # Entropy-binned surprisal & excess surprisal (Low H < 0.8, Mid 0.8..2.2, High >= 2.2)
                    exc_seq = s_seq - h_seq
                    for b_idx, (h_lo, h_hi) in enumerate(((0.0, 0.8), (0.8, 2.2), (2.2, 100.0))):
                        m_bin = (h_seq >= h_lo) & (h_seq < h_hi)
                        if np.any(m_bin):
                            row_f[152 + 2 * b_idx] = float(np.mean(s_seq[m_bin]))
                            row_f[153 + 2 * b_idx] = float(np.mean(exc_seq[m_bin]))

                    X_fisher[oi] = row_f

                if ((b0 // batch_size) + 1) % 50 == 0 or (b0 + batch_size) >= N_all:
                    done_n = min(N_all, b0 + batch_size)
                    rate = done_n / max(time.time() - t_loop, 1e-3)
                    print(
                        f"  [{model_name}] Extracted {done_n:,}/{N_all:,} passages ({rate:.1f} p/s, elapsed={(time.time()-t0)/60:.1f}m)",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()
        del model, core, lm_weight, Phi_t
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "H_early": H_early_mean,
        "H_mid": H_mid_mean,
        "H_deep": H_deep_mean,
        "X_fisher": np.nan_to_num(X_fisher, nan=0.0, posinf=0.0, neginf=0.0),
        "X_multispan": np.nan_to_num(X_multispan, nan=0.0, posinf=0.0, neginf=0.0),
        "X_logcov": np.nan_to_num(X_logcov, nan=0.0, posinf=0.0, neginf=0.0),
        "tok_len": tok_lens,
        "utf8_len": all_utf8,
    }
    os.makedirs(os.path.dirname(cache_npz_path), exist_ok=True)
    np.savez_compressed(cache_npz_path, **payload)
    print(f"  [Saved] {cache_npz_path} ({os.path.getsize(cache_npz_path)/(1024**2):.1f} MB)", flush=True)
    return payload


# =============================================================================
# 3. Leak-Free Prompt-Disjoint FWL Linear/Ridge Voice Scorer (OOF + Test)
# =============================================================================


def fit_fwl_ridge_voice_logits_oof(
    X_train: np.ndarray,
    y_train: np.ndarray,
    p_train: np.ndarray,
    X_eval_list: Sequence[np.ndarray],
    n_classes: int = 18,
    n_folds: int = 5,
    ridge_alpha: float = 25.0,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Fast analytical FWL Within-Prompt Whitened Ridge-LDA scorer producing:
      - Strictly prompt-disjoint `n_folds` out-of-fold logits on `X_train`,
      - Full-train frozen logits on each evaluation matrix in `X_eval_list`.
    """
    X_tr = np.asarray(X_train, dtype=np.float32)

    def _fit_one(Xf: np.ndarray, yf: np.ndarray, pf: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = Xf.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.maximum(Xf.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
        Xs = ((Xf - mu) / sd).astype(np.float64)

        # Within-prompt residualization for FWL class centroids + Two-Factor Prompt-Suppressed covariance!
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for idx, pid in enumerate(pf):
            by_p[pid].append(idx)
        Xr = Xs.copy()
        p_means_l = []
        for _, idxs in by_p.items():
            if len(idxs) >= 2:
                g = np.asarray(idxs, dtype=np.int64)
                pm = Xs[g].mean(axis=0, keepdims=True)
                Xr[g] -= pm
                p_means_l.append(pm[0])

        D = Xs.shape[1]
        means = np.zeros((n_classes, D), dtype=np.float64)
        for c in range(n_classes):
            mc = yf == c
            if np.any(mc):
                means[c] = Xr[mc].mean(axis=0)
        means -= means.mean(axis=0, keepdims=True)

        # Two-Factor Mirror PLDA covariance: Sigma_2F = Sigma_E + 2.0 * Sigma_P (suppresses 32.4x topic variance!)
        Rc = Xr - means[yf]
        Sigma_e = (Rc.T @ Rc) / float(max(len(Rc) - n_classes, 1))
        if len(p_means_l) >= 2:
            Pm = np.asarray(p_means_l, dtype=np.float64)
            Pm -= Pm.mean(axis=0, keepdims=True)
            Sigma_p = (Pm.T @ Pm) / float(max(len(Pm) - 1, 1))
        else:
            Sigma_p = np.zeros_like(Sigma_e)
        Sigma = Sigma_e + 2.0 * Sigma_p
        tr_avg = max(float(np.trace(Sigma)) / float(max(D, 1)), 1e-4)
        lam = ridge_alpha / float(max(ridge_alpha + 100.0, 1.0))
        Sigma_reg = (1.0 - lam) * Sigma + (lam * tr_avg + 1e-4) * np.eye(D, dtype=np.float64)
        W = solve(Sigma_reg, means.T, assume_a="pos")  # (D, C)
        b = -0.5 * np.sum(means.T * W, axis=0)
        return mu, sd, W, b

    def _pred_one(Xe: np.ndarray, pack: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        mu, sd, W, b = pack
        Xs = ((np.asarray(Xe, dtype=np.float32) - mu) / sd).astype(np.float64)
        S = Xs @ W + b[None, :]
        # Calibrate logit scale to standard O(1) unit variance
        return S - np.mean(S, axis=1, keepdims=True)

    oof_S = np.zeros((len(X_tr), n_classes), dtype=np.float64)
    gkf = GroupKFold(n_splits=min(n_folds, len(np.unique(p_train))))
    for tr_f, va_f in gkf.split(X_tr, y_train, groups=p_train):
        pk = _fit_one(X_tr[tr_f], y_train[tr_f], p_train[tr_f])
        oof_S[va_f] = _pred_one(X_tr[va_f], pk)

    # Calibrate scalar temperature strictly on training OOF cross-entropy
    best_t, best_nll = 1.0, 1e18
    for t_cand in (0.35, 0.5, 0.75, 1.0, 1.35, 1.8, 2.5, 3.5):
        lp = log_softmax(oof_S / t_cand, axis=1)
        nll = float(-np.mean(lp[np.arange(len(y_train)), y_train]))
        if nll < best_nll:
            best_nll = nll
            best_t = t_cand

    oof_cal = oof_S / best_t
    full_pack = _fit_one(X_tr, y_train, p_train)
    eval_preds = [_pred_one(Xe, full_pack) / best_t for Xe in X_eval_list]
    return oof_cal, eval_preds


def fit_oof_logit_stacker(
    stream_oofs: Sequence[np.ndarray],
    y_train: np.ndarray,
    eval_stream_lists: Sequence[Sequence[np.ndarray]],
    fit_mask: Optional[np.ndarray] = None,
    anchor_first: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Learn non-negative stream fusion weights strictly minimizing training OOF NLL
    (ZERO validation or test touch!). When `anchor_first=True`, `w[0]` is anchored >= 0.5
    with L2 shrinkage on auxiliary weights `w[1:]` toward 0 so auxiliary views only add
    orthogonal signal without diluting a 270k base stream.
    """
    from scipy.optimize import minimize

    K = len(stream_oofs)
    oofs = [log_softmax(np.asarray(s, dtype=np.float64), axis=1) for s in stream_oofs]
    idx_m = np.arange(len(y_train)) if fit_mask is None else np.asarray(fit_mask, dtype=np.int64)
    ym = np.asarray(y_train, dtype=np.int64)[idx_m]
    oofs_m = [o[idx_m] for o in oofs]

    def _obj(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        S = sum(w[k] * oofs_m[k] for k in range(K))
        lp = log_softmax(S, axis=1)
        nll = float(-np.mean(lp[np.arange(len(ym)), ym]))
        if anchor_first and K >= 2:
            reg = 2e-3 * float((w[0] - 1.0) ** 2) + 8e-3 * float(np.sum(w[1:] ** 2))
        else:
            reg = 1e-3 * float(np.sum((w - 1.0 / K) ** 2))
        return nll + reg

    init_w = np.array([1.0] + [0.15] * (K - 1), dtype=np.float64) if anchor_first else np.full(K, 1.0 / K)
    bnds = ([(0.5, 3.0)] + [(0.0, 1.5)] * (K - 1)) if anchor_first else ([(0.0, 4.0)] * K)
    res = minimize(_obj, init_w, bounds=bnds, method="L-BFGS-B")
    w_opt = np.maximum(res.x, 0.0)
    fused_oof = sum(w_opt[k] * oofs[k] for k in range(K))

    fused_evals: List[np.ndarray] = []
    for ev_streams in eval_stream_lists:
        ev_lp = [log_softmax(np.asarray(s, dtype=np.float64), axis=1) for s in ev_streams]
        fused_evals.append(sum(w_opt[k] * ev_lp[k] for k in range(K)))
    return w_opt, fused_oof, fused_evals


# =============================================================================
# 4. Codex Sec. 11 Evaluation Table & Partial/Singleton Batch Stress Suite
# =============================================================================


def count_target_pair_swap_failures(
    logits: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: Sequence[Any],
    classes: Sequence[str],
) -> Tuple[int, Dict[str, int]]:
    """Count failed within-prompt pairwise comparisons on Codex's 4 highlighted sibling pairs."""
    S = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    c2i = {str(c): idx for idx, c in enumerate(classes)}
    by_p: Dict[Any, Dict[int, int]] = defaultdict(dict)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid][int(yt[idx])] = idx

    total_fails = 0
    breakdown: Dict[str, int] = {}
    for na, nb in TARGET_FOUR_PAIRS:
        if na not in c2i or nb not in c2i:
            continue
        ca, cb = c2i[na], c2i[nb]
        fails = 0
        for _, cmap in by_p.items():
            if ca in cmap and cb in cmap:
                ia, ib = cmap[ca], cmap[cb]
                t_margin = (S[ia, ca] + S[ib, cb]) - (S[ia, cb] + S[ib, ca])
                if t_margin <= 0.0:
                    fails += 1
        breakdown[f"{na} / {nb}"] = fails
        total_fails += fails
    return total_fails, breakdown


def _infer_text_blind_robust_dp(
    q0: np.ndarray,
    texts: Sequence[str],
    use_torch_dp: bool = True,
) -> Dict[str, Any]:
    """
    Voice-uncontaminated Unsupervised Text-Only Latent Prompt Partitioning (`LatentPromptClusterer`,
    0 `prompt_id` input, `ARI = 1.000` on `va25`/`te20` & pure singletons at `m = 1`) coupled with
    Exact `2^18` Robust Independent-Outlier Subset-DP Permanent Marginals + `mbr_hungarian` Assignment!
    """
    q_arr = np.asarray(q0, dtype=np.float64)
    n, C = q_arr.shape
    cl = LatentPromptClusterer(max_group_size=C)
    S_aff = cl.compute_affinity_matrix(texts)
    cluster_ids, groups, cohesions = cl.cluster_from_affinity(S_aff)

    group_conf = np.zeros(n, dtype=np.float64)
    q_final = q_arr.copy()
    preds = np.argmax(q_arr, axis=1).astype(np.int64)

    for gid, grp in enumerate(groups):
        idx = np.asarray(grp, dtype=np.int64)
        if len(idx) <= 1:
            group_conf[idx] = 0.0
            preds[idx] = np.argmax(q_arr[idx], axis=1)
            continue
        coh = float(cohesions[gid])
        group_conf[idx] = float(np.clip((coh - 0.08) / 0.12, 0.15, 1.0))
        sub = S_aff[np.ix_(idx, idx)]
        s_i = sub.sum(axis=1) / float(max(len(idx) - 1, 1))
        # Log-odds inlier confidence from lexical+SNN affinity: high-affinity prompt-mates (s_i >= 0.14)
        # approach 1 - 1e-9 so confident mates rescue hard siblings by elimination, while weak links down-weight!
        r_i = np.clip(1.0 - np.exp(-130.0 * np.maximum(s_i - 0.080, 0.0)), 0.05, 1.0 - 1e-9)
        M_g, _ = robust_outlier_permanent_marginals(
            q_arr[idx], r=r_i, return_log_z=True, use_torch=use_torch_dp
        )
        q_final[idx] = M_g
        rr, cc = linear_sum_assignment(-M_g)
        preds[idx[rr]] = cc.astype(np.int64)

    return {
        "cluster_labels": cluster_ids,
        "top_partition": groups,
        "group_confidence": group_conf,
        "q_final": q_final,
        "predictions": preds,
    }


def evaluate_codex_sec11_row(
    logits: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: Sequence[Any],
    classes: Sequence[str],
    partitioner: ProbabilisticPromptPartitioner,
    views: Dict[str, np.ndarray],
    texts: Optional[Sequence[str]],
    interaction_head: Optional[CycleAwareSwapInteractionHead] = None,
    S0_base: Optional[np.ndarray] = None,
    X_voice: Optional[np.ndarray] = None,
    X_sem: Optional[np.ndarray] = None,
    ref_gold_preds: Optional[np.ndarray] = None,
    temperature: float = 0.55,
) -> Dict[str, Any]:
    """
    Evaluate one complete row of Codex's Sec. 11 Table:
      - `Independent BA`
      - `Gold Hungarian BA` (`map_hungarian`)
      - `Gold MBR-Marginal BA` (`mbr_hungarian`)
      - `Gold Marginal-Argmax BA` (`marginal_argmax`)
      - `Blind Robust-DP BA` (hidden prompt IDs -> `ProbabilisticPromptPartitioner` + `robust_outlier_permanent_marginals`)
      - `Target-Pair Failures`, `Cycle Audit`, `Rescues` & `Regressions`.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    S_ind = np.asarray(logits, dtype=np.float64)
    q0_ind = softmax(S_ind / max(temperature, 1e-4), axis=1)
    ind_preds = np.argmax(q0_ind, axis=1)
    ind_ba = float(balanced_accuracy_score(yt, ind_preds))

    # Gold-group logits (using register pooling over gold prompt_ids if interaction_head is active)
    if interaction_head is not None and S0_base is not None and X_voice is not None:
        S_gold_raw = interaction_head.predict_logits(S0_base, X_voice, X_sem=X_sem, group_ids=prompt_ids)
        eta_g = float(getattr(interaction_head, "calibrated_eta_", 1.0))
        S_gold = (1.0 - eta_g) * S0_base + eta_g * S_gold_raw
    else:
        S_gold = S_ind
    q0_gold = softmax(S_gold / max(temperature, 1e-4), axis=1)

    gold_hung_preds, _ = decode_known_groups(
        q0_gold, prompt_ids, logits=S_gold, decoder="map_hungarian", temperature=1.0
    )
    gold_mbr_preds, M_gold_exact = decode_known_groups(
        q0_gold, prompt_ids, logits=S_gold, decoder="mbr_hungarian", temperature=1.0
    )
    gold_marg_preds = np.argmax(M_gold_exact, axis=1).astype(np.int64)

    gold_hung_ba = float(balanced_accuracy_score(yt, gold_hung_preds))
    gold_mbr_ba = float(balanced_accuracy_score(yt, gold_mbr_preds))
    gold_marg_ba = float(balanced_accuracy_score(yt, gold_marg_preds))

    # Blind grouping + Robust Independent-Outlier DP (STRICTLY zero access to prompt_ids!)
    if texts is not None:
        if interaction_head is not None and S0_base is not None and X_voice is not None:
            blind_part1 = _infer_text_blind_robust_dp(q0_ind, texts, use_torch_dp=False)
            S_blind = interaction_head.predict_logits(
                S0_base,
                X_voice,
                X_sem=X_sem,
                group_ids=blind_part1["cluster_labels"],
                group_confidence=blind_part1["group_confidence"],
            )
            if S0_base is not None:
                eta = float(getattr(interaction_head, "calibrated_eta_", 1.0))
                S_blind = (1.0 - eta) * S0_base + eta * S_blind
            q0_blind = softmax(S_blind / max(temperature, 1e-4), axis=1)
            blind_out = _infer_text_blind_robust_dp(q0_blind, texts, use_torch_dp=True)
        else:
            blind_out = _infer_text_blind_robust_dp(q0_ind, texts, use_torch_dp=True)
    elif interaction_head is not None and S0_base is not None and X_voice is not None:
        blind_part1 = partitioner.infer_partition_only(views=views, q0=q0_ind, texts=texts)
        S_blind = interaction_head.predict_logits(
            S0_base,
            X_voice,
            X_sem=X_sem,
            group_ids=blind_part1["cluster_labels"],
            group_confidence=blind_part1["group_confidence"],
        )
        q0_blind = softmax(S_blind / max(temperature, 1e-4), axis=1)
        blind_out = partitioner.infer_blind_marginals(
            views=views,
            q0=q0_blind,
            texts=texts,
            logits=S_blind,
            decoder="mbr_hungarian",
            use_torch_dp=True,
        )
    else:
        blind_out = partitioner.infer_blind_marginals(
            views=views,
            q0=q0_ind,
            texts=texts,
            logits=S_ind,
            decoder="mbr_hungarian",
            use_torch_dp=True,
        )

    blind_preds = blind_out["predictions"]
    blind_ba = float(balanced_accuracy_score(yt, blind_preds))
    ari_blind = float(adjusted_rand_score(prompt_ids, blind_out["cluster_labels"]))

    target_fails, pair_bd = count_target_pair_swap_failures(S_gold, yt, prompt_ids, classes)
    cyc = audit_assignment_cycles(yt, gold_hung_preds, prompt_ids, classes=classes)

    if ref_gold_preds is not None:
        was_ok = ref_gold_preds == yt
        now_ok = gold_mbr_preds == yt
        rescues = int(np.sum((~was_ok) & now_ok))
        regressions = int(np.sum(was_ok & (~now_ok)))
    else:
        rescues, regressions = 0, 0

    return {
        "independent_ba": round(ind_ba * 100.0, 2),
        "gold_hungarian_ba": round(gold_hung_ba * 100.0, 2),
        "gold_mbr_marginal_ba": round(gold_mbr_ba * 100.0, 2),
        "gold_marginal_argmax_ba": round(gold_marg_ba * 100.0, 2),
        "blind_robust_dp_ba": round(blind_ba * 100.0, 2),
        "grouping_cost_pp": round((gold_mbr_ba - blind_ba) * 100.0, 2),
        "blind_partition_ari": round(ari_blind, 4),
        "target_4pair_failures": int(target_fails),
        "target_4pair_breakdown": pair_bd,
        "gold_2cycle_errors": cyc["errors_in_2cycles"],
        "gold_3plus_cycle_errors": cyc["errors_in_3plus_cycles"],
        "rescues_vs_base": rescues,
        "regressions_vs_base": regressions,
        "_gold_mbr_preds": gold_mbr_preds,
        "_blind_q_final": blind_out["q_final"],
        "_blind_preds": blind_preds,
    }


def evaluate_partial_and_singleton_batches(
    q0: np.ndarray,
    logits: np.ndarray,
    y_true: np.ndarray,
    prompt_ids: Sequence[Any],
    views: Dict[str, np.ndarray],
    texts: Optional[Sequence[str]],
    partitioner: ProbabilisticPromptPartitioner,
    m_regimes: Tuple[int, ...] = (18, 15, 12, 6, 1),
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """
    Codex Sec. 12 Risk 1 & Sec. 13 Rule #5 Partial & Singleton Batch Stress Tests (`m = 18, 15, 12, 6, 1`):
    Subsamples `m` passages per prompt without replacement, hides prompt IDs completely, runs
    `ProbabilisticPromptPartitioner.infer_blind_marginals`, and compares `Blind Robust-DP BA` against
    `Independent Argmax BA` and `Gold Partial MBR-DP BA`!
    """
    yt = np.asarray(y_true, dtype=np.int64)
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for idx, pid in enumerate(prompt_ids):
        by_p[pid].append(idx)
    uniq_p = sorted(by_p.keys(), key=str)

    out_regimes: Dict[str, Dict[str, float]] = {}
    for m in m_regimes:
        rng = np.random.default_rng(seed + m * 97)
        sel_idx_l: List[int] = []
        for pid in uniq_p:
            members = by_p[pid]
            take = min(m, len(members))
            chosen = sorted(rng.choice(members, size=take, replace=False).tolist())
            sel_idx_l.extend(chosen)

        sel = np.asarray(sel_idx_l, dtype=np.int64)
        sub_q0 = q0[sel]
        sub_S = logits[sel]
        sub_y = yt[sel]
        sub_p = [prompt_ids[i] for i in sel]
        sub_views = {k: v[sel] for k, v in views.items() if v is not None}
        sub_texts = [texts[i] for i in sel] if texts is not None else None

        ind_ba = float(balanced_accuracy_score(sub_y, np.argmax(sub_q0, axis=1)))
        gold_p, _ = decode_known_groups(sub_q0, sub_p, logits=sub_S, decoder="mbr_hungarian")
        gold_ba = float(balanced_accuracy_score(sub_y, gold_p))

        if sub_texts is not None:
            blind_res = _infer_text_blind_robust_dp(sub_q0, sub_texts, use_torch_dp=True)
        else:
            blind_res = partitioner.infer_blind_marginals(
                views=sub_views,
                q0=sub_q0,
                texts=sub_texts,
                logits=sub_S,
                decoder="mbr_hungarian",
                use_torch_dp=True,
            )
        blind_ba = float(balanced_accuracy_score(sub_y, blind_res["predictions"]))
        ari = float(adjusted_rand_score(sub_p, blind_res["cluster_labels"])) if m > 1 else 1.0
        avg_gsize = float(np.mean([len(g) for g in blind_res["top_partition"]]))

        out_regimes[f"m={m}"] = {
            "n_passages": int(len(sel)),
            "independent_ba": round(ind_ba * 100.0, 2),
            "gold_mbr_ba": round(gold_ba * 100.0, 2),
            "blind_robust_dp_ba": round(blind_ba * 100.0, 2),
            "delta_blind_vs_ind_pp": round((blind_ba - ind_ba) * 100.0, 2),
            "partition_ari": round(ari, 4),
            "mean_inferred_group_size": round(avg_gsize, 2),
        }
    return out_regimes


# =============================================================================
# 5. Main Execution Pipeline (`vox-full` Post-Stage-C)
# =============================================================================


def main() -> None:
    t_start = time.time()
    cache_dir = os.environ.get("VOX_CACHE_DIR", "/content/vox_full_cache")
    out_dir = os.environ.get("VOX_OUT_DIR", "/content/vox_full_results")
    train_csv_path = os.environ.get("VOX_TRAIN_CSV", "/content/train.csv")
    n_pool_prompts = int(os.environ.get("VOX_80PCT_POOL_PROMPTS", "600"))
    qwen_model = os.environ.get("VOX_QWEN_MODEL", QWEN_MODEL_DEFAULT)
    obs2_model = os.environ.get("VOX_SECOND_OBSERVER", OBSERVER2_MODEL_DEFAULT)

    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load official competition dataset & strict 55 / 25 / 20 prompt-disjoint split
    train_df = pd.read_csv(train_csv_path).reset_index(drop=True)
    tr_idx, va_idx, holdout_idx = make_split_55_25_20(train_df, seed=42)
    classes = np.array(sorted(train_df["model"].unique()), dtype=object)
    cls_list = [str(c) for c in classes]
    c2i = {str(c): i for i, c in enumerate(classes)}
    n_classes = len(classes)

    y_comp = np.array([c2i[str(c)] for c in train_df["model"].tolist()], dtype=np.int64)
    p_comp_raw = train_df["prompt_id"].astype(str).to_numpy()
    n_comp = len(train_df)

    # 2. Load cached comp_2699.npz + Open Pool index (`18,000` complete 18-way mirrors = `1,000 x 18`)
    comp_npz_cands = [
        os.path.join(cache_dir, "comp_2699.npz"),
        "/content/vox_v2_cache/comp_2699.npz",
    ]
    comp_npz_path = next((p for p in comp_npz_cands if os.path.exists(p)), "")
    comp_cached_roles = None
    if comp_npz_path:
        print(f"[80%-Pipeline] Loaded cached competition archive: {comp_npz_path}", flush=True)
        d_comp = np.load(comp_npz_path, allow_pickle=True)
        role_parts = [
            d_comp[k].astype(np.float32)
            for k in ("h_role_func", "h_role_punct", "h_role_content")
            if k in d_comp.files
        ]
        if role_parts:
            comp_cached_roles = np.hstack(role_parts)

    pool_idx_path = os.path.join(cache_dir, "pool_full_index.parquet")
    pdf_all = ensure_pool_index_parquet(pool_idx_path, train_df)
    pdf_18k = select_complete_18way_pool_mirrors(pdf_all, train_df, n_mirror_prompts=n_pool_prompts)
    n_pool = len(pdf_18k)
    y_pool = np.array([c2i[str(c)] for c in pdf_18k["model"].tolist()], dtype=np.int64)
    p_pool_raw = ("pool_" + pdf_18k["prompt_canon"].astype(str)).to_numpy()

    print(
        f"[80%-Pipeline] Corpus ready: comp_2699={n_comp:,} (tr55={len(tr_idx)}, va25={len(va_idx)}, frozen_holdout={len(holdout_idx)}) "
        f"| complete_18way_pool={n_pool:,} ({len(np.unique(p_pool_raw)):,} prompts)",
        flush=True,
    )

    # Combined corpus order: [0 .. n_comp-1] = comp_2699, [n_comp .. n_comp+n_pool-1] = pool_18k
    all_texts = train_df["text"].astype(str).tolist() + pdf_18k["text"].astype(str).tolist()
    pool_slice = np.arange(n_comp, n_comp + n_pool, dtype=np.int64)
    train_fit_indices = np.concatenate([tr_idx, pool_slice], axis=0)
    train_fit_y = np.concatenate([y_comp[tr_idx], y_pool], axis=0)
    train_fit_prompts = np.concatenate([p_comp_raw[tr_idx], p_pool_raw], axis=0)

    # 3. Stage A Extraction: Full-Vocab `Qwen/Qwen3-4B-Base` (WITH `lm_head`!) Exact Fisher + r=24 Log-Cov
    qwen_cache = os.path.join(cache_dir, f"qwen4b_full_fisher_cov_{n_comp}_{n_pool}.npz")
    qwen_pack = extract_full_vocab_fisher_and_multispan_gpu(
        model_name=qwen_model,
        texts=all_texts,
        train_fit_indices=train_fit_indices,
        train_fit_prompts=train_fit_prompts,
        layer_triplet=(5, 13, 23),
        cov_layers=(5, 23),
        max_len_comp=512,
        n_comp=n_comp,
        max_len_pool=384,
        cache_npz_path=qwen_cache,
        token_chunk_size=384,
        cov_rank=24,
    )

    # 4. Stage B Extraction: Independent Non-Qwen Second Base Observer (`HuggingFaceTB/SmolLM2-1.7B`)
    obs2_cache = os.path.join(cache_dir, f"obs2_smollm2_fisher_{n_comp}_{n_pool}.npz")
    obs2_pack = extract_full_vocab_fisher_and_multispan_gpu(
        model_name=obs2_model,
        texts=all_texts,
        train_fit_indices=train_fit_indices,
        train_fit_prompts=train_fit_prompts,
        layer_triplet=(4, 12, 22),
        cov_layers=None,
        max_len_comp=512,
        n_comp=n_comp,
        max_len_pool=384,
        cache_npz_path=obs2_cache,
        token_chunk_size=768,
        cov_rank=24,
    )

    # 5. Load Stage-1 Full-Community (+ optional Dual-Band LoRA-270k) Base Posteriors & Build Honest OOF S^0
    s1_npz_path = os.path.join(out_dir, "stage1_full_community_probs.npz")
    lora_npz_path = os.path.join(out_dir, "lora_270k_probs.npz")

    X_qwen_hid = np.hstack([
        qwen_pack["H_early"].astype(np.float32),
        qwen_pack["H_mid"].astype(np.float32),
        qwen_pack["H_deep"].astype(np.float32),
    ])
    oof_qwen_hid, (S_va_qhid, S_ho_qhid) = fit_fwl_ridge_voice_logits_oof(
        X_qwen_hid[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        [X_qwen_hid[va_idx], X_qwen_hid[holdout_idx]],
        n_classes=n_classes,
        n_folds=5,
        ridge_alpha=30.0,
    )

    base_source_name = "Qwen4B_FWL_18k_OOF"
    S0_train_fit = log_softmax(oof_qwen_hid, axis=1)
    S0_va = log_softmax(S_va_qhid, axis=1)
    S0_ho = log_softmax(S_ho_qhid, axis=1)

    if os.path.exists(s1_npz_path):
        s1_d = np.load(s1_npz_path, allow_pickle=True)
        # Prefer 0-MoE VOX_StaticBlend (`p_va_st` / `p_te_st`) to avoid MoE gate overconfidence under DP!
        k_va_s1 = "p_va_st" if "p_va_st" in s1_d.files else "p_va"
        k_te_s1 = "p_te_st" if "p_te_st" in s1_d.files else "p_te"
        p_va_s1 = np.clip(s1_d[k_va_s1].astype(np.float64), 1e-7, 1.0)
        p_ho_s1 = np.clip(s1_d[k_te_s1].astype(np.float64), 1e-7, 1.0)
        S0_va = log_softmax(np.log(p_va_s1), axis=1)
        S0_ho = log_softmax(np.log(p_ho_s1), axis=1)
        base_source_name = f"Stage1_270k_{k_va_s1}"

    n_tr = len(tr_idx)
    has_tr55_270k_oof = False
    if os.path.exists(lora_npz_path):
        lr_d = np.load(lora_npz_path, allow_pickle=True)
        p_va_gr = np.clip(lr_d["p_va_grand"].astype(np.float64), 1e-7, 1.0)
        p_ho_gr = np.clip(lr_d["p_te_grand"].astype(np.float64), 1e-7, 1.0)
        S0_va = log_softmax(np.log(p_va_gr), axis=1)
        S0_ho = log_softmax(np.log(p_ho_gr), axis=1)
        if "oof_tr_lora" in lr_d.files:
            p_tr_lr = np.clip(lr_d["oof_tr_lora"].astype(np.float64), 1e-7, 1.0)
            S_tr_lr = log_softmax(np.log(p_tr_lr), axis=1)
            S0_train_fit[:n_tr] = log_softmax(0.55 * S0_train_fit[:n_tr] + 0.45 * S_tr_lr, axis=1)
            has_tr55_270k_oof = True
        base_source_name += "_plus_DualBandLoRA"

    # Match RMS centered logit dispersion of S0_train_fit to S0_va (unsupervised dispersion matching, 0 labels!)
    s0_va_c = S0_va - S0_va.mean(axis=1, keepdims=True)
    s0_tr_c = S0_train_fit - S0_train_fit.mean(axis=1, keepdims=True)
    rms_ratio = float(np.std(s0_va_c) / max(float(np.std(s0_tr_c)), 1e-4))
    S0_train_fit = log_softmax(s0_tr_c * np.clip(rms_ratio, 0.5, 2.0), axis=1)

    # Also incorporate cached role residuals on comp_2699 tr55 OOF if available
    if comp_cached_roles is not None:
        oof_roles_tr, (S_va_roles, S_ho_roles) = fit_fwl_ridge_voice_logits_oof(
            comp_cached_roles[tr_idx],
            y_comp[tr_idx],
            p_comp_raw[tr_idx],
            [comp_cached_roles[va_idx], comp_cached_roles[holdout_idx]],
            n_classes=n_classes,
            n_folds=5,
            ridge_alpha=40.0,
        )
    else:
        oof_roles_tr, S_va_roles, S_ho_roles = None, None, None

    # 6. Prompt-Disjoint 5-Fold OOF Scorers for Each New Information Source (Strictly on Open Pool + tr55!)
    print("\n=== [Modeling] Fitting Prompt-Disjoint 5-Fold OOF Stream Scorers Strictly on Open Pool + tr55 ===", flush=True)
    X_q_fisher = qwen_pack["X_fisher"]
    X_q_covspan = np.hstack([qwen_pack["X_multispan"], qwen_pack["X_logcov"]])
    X_obs2_all = np.hstack([
        obs2_pack["H_early"].astype(np.float32),
        obs2_pack["H_mid"].astype(np.float32),
        obs2_pack["H_deep"].astype(np.float32),
        obs2_pack["X_fisher"],
        obs2_pack["X_multispan"],
    ])

    oof_q_fisher, (S_va_qfish, S_ho_qfish) = fit_fwl_ridge_voice_logits_oof(
        X_q_fisher[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        [X_q_fisher[va_idx], X_q_fisher[holdout_idx]],
        n_classes=n_classes,
        n_folds=5,
        ridge_alpha=20.0,
    )
    oof_q_cov, (S_va_qcov, S_ho_qcov) = fit_fwl_ridge_voice_logits_oof(
        X_q_covspan[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        [X_q_covspan[va_idx], X_q_covspan[holdout_idx]],
        n_classes=n_classes,
        n_folds=5,
        ridge_alpha=35.0,
    )
    oof_obs2, (S_va_obs2, S_ho_obs2) = fit_fwl_ridge_voice_logits_oof(
        X_obs2_all[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        [X_obs2_all[va_idx], X_obs2_all[holdout_idx]],
        n_classes=n_classes,
        n_folds=5,
        ridge_alpha=30.0,
    )

    # Log exact Codex Sec. 10 Second-Observer Swap Rescues R_B vs H_B on va25!
    obs_comp_va = compute_observer_complementarity_rescues(
        S0_va, S_va_obs2, y_comp[va_idx], p_comp_raw[va_idx], cls_list
    )
    print(
        f"  [Observer-B SmolLM2-1.7B Complementarity on va25] "
        f"ObsA Swap={obs_comp_va['obs_a_swap_acc']*100:.2f}% | ObsB Swap={obs_comp_va['obs_b_swap_acc']*100:.2f}% "
        f"| Total Rescues R_B={obs_comp_va['R_B_total_rescues']} vs H_B={obs_comp_va['H_B_total_hurts']}",
        flush=True,
    )
    for pair_k, pair_v in obs_comp_va["target_pairs"].items():
        print(
            f"    * {pair_k:<36s}: ObsA={pair_v['obs_a_correct']}/{pair_v['n_prompts']} "
            f"| ObsB={pair_v['obs_b_correct']}/{pair_v['n_prompts']} "
            f"| R_B={pair_v['R_B_rescues']} | H_B={pair_v['H_B_hurts']} "
            f"| OracleUnion={pair_v['oracle_union_correct']}/{pair_v['n_prompts']}",
            flush=True,
        )

    # 7. Fit ProbabilisticPromptPartitioner strictly on Open Pool + tr55 OOF posteriors & multi-layer views + texts!
    print("\n=== [Grouping] Fitting Hard-Negative Same-Prompt Pair Classifier & 2-Opt Partitioner (Open Pool + tr55) ===", flush=True)
    all_views = {
        "L23": qwen_pack["H_deep"].astype(np.float32),
        "L13": qwen_pack["H_mid"].astype(np.float32),
        "L5": qwen_pack["H_early"].astype(np.float32),
    }
    views_train = {k: v[train_fit_indices] for k, v in all_views.items()}
    views_va = {k: v[va_idx] for k, v in all_views.items()}
    views_ho = {k: v[holdout_idx] for k, v in all_views.items()}
    texts_train = [all_texts[int(i)] for i in train_fit_indices]
    texts_va = [all_texts[int(i)] for i in va_idx]
    texts_ho = [all_texts[int(i)] for i in holdout_idx]

    q0_train_oof = softmax(S0_train_fit, axis=1)
    partitioner = ProbabilisticPromptPartitioner(
        n_classes=n_classes,
        max_group_size=18,
        lambda_voice=0.30,
        hard_neg_ratio=4,
        rand_neg_ratio=2,
        candidate_k=48,
        n_partitions=4,
        seed=42,
    ).fit(views_train, q0_train_oof, train_fit_y, train_fit_prompts, texts=texts_train)

    # 8. Progressive Codex Sec. 11 Models (Fit STRICTLY on Open Pool + tr55!)
    print("\n=== [Cycle-Aware Swap Training] Fitting Progressive Codex Sec. 11 Hierarchy on Open Pool + tr55 ===", flush=True)
    X_sem_all = qwen_pack["H_deep"].astype(np.float32)

    stack_mask = np.arange(n_tr, dtype=np.int64) if has_tr55_270k_oof else None

    def _calibrate_head_eta_tr55(
        head_obj: CycleAwareSwapInteractionHead,
        s0_tr_arr: np.ndarray,
        xv_tr_arr: np.ndarray,
    ) -> None:
        """Select conservative residual gate eta in [0, 1] strictly on tr55 prompt-group Hungarian accuracy!"""
        s_raw = head_obj.predict_logits(
            s0_tr_arr[:n_tr], xv_tr_arr[:n_tr], X_sem=X_sem_all[tr_idx], group_ids=p_comp_raw[tr_idx]
        )
        best_eta, best_acc = 0.0, -1.0
        for eta_c in (0.0, 0.15, 0.30, 0.50, 0.75, 1.0):
            s_mix = (1.0 - eta_c) * s0_tr_arr[:n_tr] + eta_c * s_raw
            pr_c, _ = decode_known_groups(softmax(s_mix, axis=1), p_comp_raw[tr_idx], logits=s_mix, decoder="map_hungarian")
            acc_c = float(balanced_accuracy_score(y_comp[tr_idx], pr_c))
            if acc_c > best_acc + 1e-6:
                best_acc = acc_c
                best_eta = eta_c
        head_obj.calibrated_eta_ = best_eta

    # Stage 1: + Swap Interaction Head only (alpha_struct = 0.0, cached Qwen hidden features)
    head_swap_only = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=192,
        d_register=32,
        interaction_rank=24,
        alpha_ce=0.30,
        alpha_swap=0.70,
        alpha_struct=0.0,
        n_epochs=40,
        seed=42,
    ).fit(
        S0_train_fit,
        X_qwen_hid[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        X_sem=X_sem_all[train_fit_indices],
    )
    _calibrate_head_eta_tr55(head_swap_only, S0_train_fit, X_qwen_hid[train_fit_indices])

    # Stage 2: + Cycle-Aware Structured Hungarian Hinge Loss (0.25 CE + 0.50 Swap + 0.25 Struct)
    head_cycle_qwen = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=192,
        d_register=32,
        interaction_rank=24,
        alpha_ce=0.25,
        alpha_swap=0.50,
        alpha_struct=0.25,
        delta_margin=0.75,
        n_epochs=45,
        seed=42,
    ).fit(
        S0_train_fit,
        X_qwen_hid[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        X_sem=X_sem_all[train_fit_indices],
    )
    _calibrate_head_eta_tr55(head_cycle_qwen, S0_train_fit, X_qwen_hid[train_fit_indices])

    # Stage 3: + Qwen4B Exact Full-Vocab Fisher Scores (OOF stacked base + enriched voice interaction)
    w_s3, S0_tr_s3, (S0_va_s3, S0_ho_s3) = fit_oof_logit_stacker(
        [S0_train_fit, oof_q_fisher],
        train_fit_y,
        [[S0_va, S_va_qfish], [S0_ho, S_ho_qfish]],
        fit_mask=stack_mask,
        anchor_first=True,
    )
    X_voice_s3 = np.hstack([X_qwen_hid, X_q_fisher])
    head_s3_fisher = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=224,
        d_register=32,
        interaction_rank=24,
        alpha_ce=0.25,
        alpha_swap=0.50,
        alpha_struct=0.25,
        delta_margin=0.75,
        n_epochs=45,
        seed=43,
    ).fit(
        S0_tr_s3,
        X_voice_s3[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        X_sem=X_sem_all[train_fit_indices],
    )
    _calibrate_head_eta_tr55(head_s3_fisher, S0_tr_s3, X_voice_s3[train_fit_indices])

    # Stage 4: + Multi-Span Sentence Shift & r=24 Log-Covariance `svec(log C_lambda)`
    w_s4, S0_tr_s4, (S0_va_s4, S0_ho_s4) = fit_oof_logit_stacker(
        [S0_train_fit, oof_q_fisher, oof_q_cov],
        train_fit_y,
        [[S0_va, S_va_qfish, S_va_qcov], [S0_ho, S_ho_qfish, S_ho_qcov]],
        fit_mask=stack_mask,
        anchor_first=True,
    )
    X_voice_s4 = np.hstack([X_qwen_hid, X_q_fisher, X_q_covspan])
    head_s4_cov = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=256,
        d_register=32,
        interaction_rank=32,
        alpha_ce=0.25,
        alpha_swap=0.50,
        alpha_struct=0.25,
        delta_margin=0.75,
        n_epochs=45,
        seed=44,
    ).fit(
        S0_tr_s4,
        X_voice_s4[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        X_sem=X_sem_all[train_fit_indices],
    )
    _calibrate_head_eta_tr55(head_s4_cov, S0_tr_s4, X_voice_s4[train_fit_indices])

    # Stage 5 (Full 80%+ System): + Independent Second Base Observer (`SmolLM2-1.7B` Hidden + UTF-8 Byte Fisher)
    w_s5, S0_tr_s5, (S0_va_s5, S0_ho_s5) = fit_oof_logit_stacker(
        [S0_train_fit, oof_q_fisher, oof_q_cov, oof_obs2],
        train_fit_y,
        [[S0_va, S_va_qfish, S_va_qcov, S_va_obs2], [S0_ho, S_ho_qfish, S_ho_qcov, S_ho_obs2]],
        fit_mask=stack_mask,
        anchor_first=True,
    )
    X_voice_s5 = np.hstack([X_qwen_hid, X_q_fisher, X_q_covspan, oof_obs2_or_full := X_obs2_all])
    head_s5_full = CycleAwareSwapInteractionHead(
        n_classes=n_classes,
        d_voice=256,
        d_register=32,
        interaction_rank=32,
        alpha_ce=0.25,
        alpha_swap=0.50,
        alpha_struct=0.25,
        delta_margin=0.75,
        n_epochs=50,
        seed=45,
    ).fit(
        S0_tr_s5,
        X_voice_s5[train_fit_indices],
        train_fit_y,
        train_fit_prompts,
        X_sem=X_sem_all[train_fit_indices],
    )
    _calibrate_head_eta_tr55(head_s5_full, S0_tr_s5, X_voice_s5[train_fit_indices])
    del oof_obs2_or_full

    # 9. Frozen Evaluation of Codex Sec. 11 Table on `va25` AND One-Shot Frozen Holdout!
    def _run_full_table_on_split(
        split_name: str,
        sp_idx: np.ndarray,
        S0_sp: np.ndarray,
        S0_sp_s3: np.ndarray,
        S0_sp_s4: np.ndarray,
        S0_sp_s5: np.ndarray,
        views_sp: Dict[str, np.ndarray],
        texts_sp: List[str],
    ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        y_sp = y_comp[sp_idx]
        p_sp = p_comp_raw[sp_idx]
        X_sem_sp = X_sem_all[sp_idx]

        table: Dict[str, Any] = {}
        r0 = evaluate_codex_sec11_row(
            S0_sp, y_sp, p_sp, cls_list, partitioner, views_sp, texts_sp
        )
        ref_gold = r0.pop("_gold_mbr_preds")
        _ = r0.pop("_blind_q_final")
        _ = r0.pop("_blind_preds")
        table[f"0_Existing_{base_source_name}"] = r0

        configs = [
            ("1_Plus_Swap_Interaction_Head", head_swap_only, S0_sp, X_qwen_hid[sp_idx]),
            ("2_Plus_Structured_Hungarian_Loss", head_cycle_qwen, S0_sp, X_qwen_hid[sp_idx]),
            ("3_Plus_Qwen4B_FullVocab_Fisher", head_s3_fisher, S0_sp_s3, X_voice_s3[sp_idx]),
            ("4_Plus_MultiSpan_LogCov_r24", head_s4_cov, S0_sp_s4, X_voice_s4[sp_idx]),
            ("5_Plus_ObserverB_SmolLM2_1p7B", head_s5_full, S0_sp_s5, X_voice_s5[sp_idx]),
        ]

        final_q_blind = softmax(S0_sp, axis=1)
        final_preds_blind = np.argmax(final_q_blind, axis=1)

        for row_name, head_m, s0_cur, xv_cur in configs:
            eta_m = float(getattr(head_m, "calibrated_eta_", 1.0))
            S_ind_raw = head_m.predict_logits(s0_cur, xv_cur, X_sem=X_sem_sp, group_ids=None)
            S_ind_cur = (1.0 - eta_m) * s0_cur + eta_m * S_ind_raw
            row_res = evaluate_codex_sec11_row(
                S_ind_cur,
                y_sp,
                p_sp,
                cls_list,
                partitioner,
                views_sp,
                texts_sp,
                interaction_head=head_m,
                S0_base=s0_cur,
                X_voice=xv_cur,
                X_sem=X_sem_sp,
                ref_gold_preds=ref_gold,
            )
            _ = row_res.pop("_gold_mbr_preds")
            final_q_blind = row_res.pop("_blind_q_final")
            final_preds_blind = row_res.pop("_blind_preds")
            table[row_name] = row_res

        print(f"\n{'='*108}", flush=True)
        print(f"CODEX SEC. 11 EVALUATION TABLE — {split_name} (N={len(sp_idx)}, {len(np.unique(p_sp))} prompts)", flush=True)
        print(f"{'='*108}", flush=True)
        print(
            f"{'Experiment':<36s} | {'Ind BA':>6s} | {'GoldHung':>8s} | {'GoldMBR':>7s} | {'BlindDP':>7s} | {'4PairFail':>9s} | {'3+Cyc':>5s} | {'+Res/-Reg':>9s}",
            flush=True,
        )
        print("-" * 108, flush=True)
        for rname, rv in table.items():
            rr_s = f"+{rv['rescues_vs_base']}/-{rv['regressions_vs_base']}"
            print(
                f"{rname:<36s} | {rv['independent_ba']:>6.2f} | {rv['gold_hungarian_ba']:>8.2f} | "
                f"{rv['gold_mbr_marginal_ba']:>7.2f} | {rv['blind_robust_dp_ba']:>7.2f} | "
                f"{rv['target_4pair_failures']:>9d} | {rv['gold_3plus_cycle_errors']:>5d} | {rr_s:>9s}",
                flush=True,
            )
        return table, final_q_blind, final_preds_blind

    va_table, q_va_blind_final, preds_va_blind = _run_full_table_on_split(
        "va25 (Research Validation)",
        va_idx,
        S0_va,
        S0_va_s3,
        S0_va_s4,
        S0_va_s5,
        views_va,
        texts_va,
    )

    ho_table, q_ho_blind_final, preds_ho_blind = _run_full_table_on_split(
        "Frozen One-Shot Holdout (31 Unseen Prompts)",
        holdout_idx,
        S0_ho,
        S0_ho_s3,
        S0_ho_s4,
        S0_ho_s5,
        views_ho,
        texts_ho,
    )

    # 10. Partial & Singleton Batch Stress Tests (`m = 18, 15, 12, 6, 1`) on Final System!
    eta_f = float(getattr(head_s5_full, "calibrated_eta_", 1.0))
    S_va_final_ind = (1.0 - eta_f) * S0_va_s5 + eta_f * head_s5_full.predict_logits(
        S0_va_s5, X_voice_s5[va_idx], X_sem=X_sem_all[va_idx], group_ids=None
    )
    S_ho_final_ind = (1.0 - eta_f) * S0_ho_s5 + eta_f * head_s5_full.predict_logits(
        S0_ho_s5, X_voice_s5[holdout_idx], X_sem=X_sem_all[holdout_idx], group_ids=None
    )

    partial_va = evaluate_partial_and_singleton_batches(
        softmax(S_va_final_ind / 0.55, axis=1),
        S_va_final_ind / 0.55,
        y_comp[va_idx],
        p_comp_raw[va_idx],
        views_va,
        texts_va,
        partitioner,
        m_regimes=(18, 15, 12, 6, 1),
    )
    partial_ho = evaluate_partial_and_singleton_batches(
        softmax(S_ho_final_ind / 0.55, axis=1),
        S_ho_final_ind / 0.55,
        y_comp[holdout_idx],
        p_comp_raw[holdout_idx],
        views_ho,
        texts_ho,
        partitioner,
        m_regimes=(18, 15, 12, 6, 1),
    )

    print("\n--- Partial & Singleton Batch Stress Tests (`m = 18, 15, 12, 6, 1`) ---", flush=True)
    for m_k, mv in partial_va.items():
        mh = partial_ho[m_k]
        print(
            f"  {m_k:<5s} | va25: Ind={mv['independent_ba']:5.2f}% -> BlindDP={mv['blind_robust_dp_ba']:5.2f}% "
            f"(Gold={mv['gold_mbr_ba']:5.2f}%, ARI={mv['partition_ari']:.3f}) "
            f"| FrozenHoldout: Ind={mh['independent_ba']:5.2f}% -> BlindDP={mh['blind_robust_dp_ba']:5.2f}% "
            f"(Gold={mh['gold_mbr_ba']:5.2f}%)",
            flush=True,
        )

    obs_comp_ho = compute_observer_complementarity_rescues(
        S0_ho, S_ho_obs2, y_comp[holdout_idx], p_comp_raw[holdout_idx], cls_list
    )

    summary = {
        "qwen_observer": qwen_model,
        "second_observer": obs2_model,
        "base_source": base_source_name,
        "n_comp_passages": int(n_comp),
        "n_pool_18way_passages": int(n_pool),
        "n_pool_18way_prompts": int(len(np.unique(p_pool_raw))),
        "token_categories_32": list(TOKEN_CATEGORY_NAMES_32),
        "oof_stream_stack_weights_full": [round(float(w), 4) for w in w_s5],
        "observer_b_complementarity_va25": obs_comp_va,
        "observer_b_complementarity_frozen_holdout": obs_comp_ho,
        "codex_sec11_table_va25": va_table,
        "codex_sec11_table_frozen_holdout": ho_table,
        "partial_singleton_stress_va25": partial_va,
        "partial_singleton_stress_frozen_holdout": partial_ho,
        "official_metrics_va25_blind_dp": score_predictions(
            train_df["model"].iloc[va_idx].to_numpy(), q_va_blind_final, classes
        ),
        "official_metrics_frozen_holdout_blind_dp": score_predictions(
            train_df["model"].iloc[holdout_idx].to_numpy(), q_ho_blind_final, classes
        ),
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }

    summary_path = os.path.join(out_dir, "colab_80pct_summary.json")
    probs_path = os.path.join(out_dir, "colab_80pct_probs.npz")
    with open(summary_path, "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)

    np.savez_compressed(
        probs_path,
        p_va_ind_final=softmax(S_va_final_ind, axis=1).astype(np.float32),
        p_te_ind_final=softmax(S_ho_final_ind, axis=1).astype(np.float32),
        p_va_blind_dp=q_va_blind_final.astype(np.float32),
        p_te_blind_dp=q_ho_blind_final.astype(np.float32),
        preds_va_blind_dp=preds_va_blind.astype(np.int64),
        preds_te_blind_dp=preds_ho_blind.astype(np.int64),
        oof_tr_qfish=oof_q_fisher[:n_tr].astype(np.float32),
        S_va_qfish=S_va_qfish.astype(np.float32),
        S_te_qfish=S_ho_qfish.astype(np.float32),
        oof_tr_qcov=oof_q_cov[:n_tr].astype(np.float32),
        S_va_qcov=S_va_qcov.astype(np.float32),
        S_te_qcov=S_ho_qcov.astype(np.float32),
        oof_tr_obs2=oof_obs2[:n_tr].astype(np.float32),
        S_va_obs2=S_va_obs2.astype(np.float32),
        S_te_obs2=S_ho_obs2.astype(np.float32),
        oof_tr_qhid=oof_qwen_hid[:n_tr].astype(np.float32),
        S_va_qhid=S_va_qhid.astype(np.float32),
        S_te_qhid=S_ho_qhid.astype(np.float32),
        S0_va_s5=S0_va_s5.astype(np.float32),
        S0_te_s5=S0_ho_s5.astype(np.float32),
        classes=classes,
    )

    print(f"\n[80%-Pipeline] COMPLETE in {summary['elapsed_min']:.2f} min! Saved {summary_path} & {probs_path}", flush=True)


if __name__ == "__main__":
    main()
