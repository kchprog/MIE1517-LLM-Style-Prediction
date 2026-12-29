"""
Single-pass full-sequence trajectory extractor for frozen `Qwen/Qwen3-8B-Base`:
  1. `h_mean`:  (N, 2, 4096) fp16  — exact masked global mean at L5 & L23 (reproduces Champion M4)
  2. `h_bins`:  (N, 2, 4, 4096) fp16 — 4 equal-progress stages (Q1..Q4 across 0%..100% of sequence)
  3. `v_seq`:   (N, 2, 32, R) fp16 — 32-step high-resolution sampled progression in leak-free R-dim style+residual space
  4. `u_seq`:   (N, 32, 6) fp16    — 32-step topic-blind `lm_head` distributional waveform [log_p, H, z_curv, log_rank, p_max, margin]
  5. `tok_dyn`: (N, 2, 24) fp32    — exact full-token-resolution kinematic, spectral & confidence-evolution statistics
  6. `tok_len`: (N,) int32         — exact real token count per passage

Resumable shard checkpointing keeps peak CPU RAM low (<4 GB) and VRAM-safe (<14 GB even on T4 via
chunked 151k-vocab `lm_head` statistics).
"""

from __future__ import annotations

import gc
import glob
import os
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .config_data import EnvConfig
from .lda_basis import fit_leakfree_trajectory_basis
from .syntactic_residuals import (
    N_RESIDUAL_VIEWS,
    N_SYNTACTIC_MARKOV_FEATS,
    RESIDUAL_VIEW_NAMES,
    classify_token_syntactic_roles,
    compute_residual_views_torch,
    compute_syntactic_markov_features,
)

PROBE_MODEL_DEFAULT = "Qwen/Qwen3-8B-Base"
TARGET_LAYERS_DEFAULT = (5, 23)
N_PROG_BINS = 4
N_TRAJ_STEPS = 32
N_DIST_CHANNELS = 7   # [log_p, entropy, z_curv, log_rank, p_max, margin, local_tau_mle]
N_TOK_DYN_FEATS = 24
N_TEMP_EST_FEATS = 16

# 5 tightly bracketed log-spaced candidate decoding temperatures around [0.65, 1.50] (all 18 LLMs lie in ~0.95..1.15)
TAU_GRID = np.array([0.65, 0.82, 1.00, 1.22, 1.50], dtype=np.float32)
LOG_TAU_GRID = np.log(TAU_GRID).astype(np.float32)
BETA_GRID = (1.0 / TAU_GRID).astype(np.float32)

TEMP_EST_NAMES: Tuple[str, ...] = (
    "tau_mle_global",
    "tau_nll_at_1",
    "tau_nll_at_opt",
    "tau_nll_gain",
    "tau_q1",
    "tau_q2",
    "tau_q3",
    "tau_q4",
    "tau_drift_q4_q1",
    "tau_low_H",
    "tau_high_H",
    "tau_H_gap",
    "cum_p_mean",
    "cum_p_q95",
    "min_p_log_ratio_q05",
    "frac_top1",
)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_bitsandbytes() -> None:
    import importlib
    import importlib.metadata
    import logging
    import subprocess
    import sys
    from packaging import version
    import transformers.utils.import_utils as iu

    try:
        ok = version.parse(importlib.metadata.version("bitsandbytes")) >= version.parse("0.46.1")
    except Exception:
        ok = False
    if not ok:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes>=0.46.1", "accelerate"]
        )
    importlib.invalidate_caches()
    for fn_name in ("is_bitsandbytes_available", "is_accelerate_available"):
        fn = getattr(iu, fn_name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()
    if hasattr(iu, "_bitsandbytes_available"):
        iu._bitsandbytes_available = True
    logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)


def load_qwen_observer(
    env: EnvConfig,
    model_name: str = PROBE_MODEL_DEFAULT,
    quant_on_t4: str = "8bit",
):
    """Load frozen `Qwen/Qwen3-8B-Base` with hardware-appropriate precision and SDPA."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    free_gpu()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kw: Dict = {"attn_implementation": "sdpa"}
    if env.device == "cuda" and env.native_bf16 and env.vram_gb >= 20:
        kw["dtype"] = torch.bfloat16
    elif env.device == "cuda" and quant_on_t4 in ("8bit", "4bit") and any(s in model_name for s in ("7B", "8B")):
        _ensure_bitsandbytes()
        from transformers import BitsAndBytesConfig

        use_8bit = (quant_on_t4 == "8bit") and (env.vram_gb >= 14.0)
        kw["dtype"] = torch.float16 if use_8bit else (torch.bfloat16 if env.native_bf16 else torch.float16)
        kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True)
            if use_8bit
            else BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if env.native_bf16 else torch.float16,
            )
        )
        kw["device_map"] = "auto" if use_8bit else {"": 0}
    else:
        kw["dtype"] = torch.float16 if env.device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    if "device_map" not in kw:
        model = model.to(env.device)
    print(
        f"[Observer] Loaded {model_name} | layers={model.config.num_hidden_layers}, "
        f"d={model.config.hidden_size}, device={model.device}, dtype={model.dtype}"
    )
    return tok, model


def _resample_sequence_torch(seq: torch.Tensor, n_steps: int) -> torch.Tensor:
    """
    Resample a `(T, C)` float32 tensor evenly across `[0%, 100%]` into `(n_steps, C)`.
    Uses adaptive window averaging when `T >= n_steps` (every token contributes) and
    linear interpolation when `T < n_steps`.
    """
    T, C = seq.shape
    if T == 0:
        return torch.zeros((n_steps, C), dtype=torch.float32, device=seq.device)
    if T == 1:
        return seq.expand(n_steps, C).clone()
    x = seq.transpose(0, 1).unsqueeze(0)  # (1, C, T)
    if T >= n_steps:
        y = F.adaptive_avg_pool1d(x, n_steps)
    else:
        y = F.interpolate(x, size=n_steps, mode="linear", align_corners=True)
    return y.squeeze(0).transpose(0, 1)  # (n_steps, C)


def _compute_4stage_bins_torch(h_real: torch.Tensor, n_bins: int = N_PROG_BINS) -> torch.Tensor:
    """
    Split `(T, d)` real-token hidden states into `n_bins` contiguous equal-progress stages
    across `[0%, 100%]` of the full sequence -> `(n_bins, d)`.
    """
    T, d = h_real.shape
    if T == 0:
        return torch.zeros((n_bins, d), dtype=torch.float32, device=h_real.device)
    if T < n_bins:
        return _resample_sequence_torch(h_real, n_bins)
    edges = np.linspace(0, T, n_bins + 1, dtype=np.int64)
    out = torch.empty((n_bins, d), dtype=torch.float32, device=h_real.device)
    for k in range(n_bins):
        a, b = int(edges[k]), int(edges[k + 1])
        if b <= a:
            b = min(T, a + 1)
            a = max(0, b - 1)
        out[k] = h_real[a:b].mean(dim=0)
    return out


def _parabolic_tau_argmin(nll_curve: np.ndarray) -> Tuple[float, float]:
    """
    Convex 1-D MLE effective temperature via exact parabolic interpolation in log(tau) space
    around the minimum of `nll_curve` evaluated on `TAU_GRID`.
    Returns `(tau_hat, min_nll_hat)`.
    """
    k = int(np.argmin(nll_curve))
    if 0 < k < len(nll_curve) - 1:
        y0, y1, y2 = float(nll_curve[k - 1]), float(nll_curve[k]), float(nll_curve[k + 1])
        x0, x1, x2 = float(LOG_TAU_GRID[k - 1]), float(LOG_TAU_GRID[k]), float(LOG_TAU_GRID[k + 1])
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if abs(denom) > 1e-12:
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
            if a > 1e-9:
                x_star = float(np.clip(-b / (2.0 * a), x0, x2))
                c = y1 - a * x1 * x1 - b * x1
                y_star = float(a * x_star * x_star + b * x_star + c)
                return float(np.exp(x_star)), min(y1, y_star)
    return float(TAU_GRID[k]), float(nll_curve[k])


def _compute_batch_lm_head_packed(
    last_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    mask: torch.Tensor,
    lm_head: torch.nn.Module,
    n_steps: int = N_TRAJ_STEPS,
    chunk_tokens: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Packed-batch GPU computation of 7-channel `lm_head` distributional waveforms + 16-D Decoding
    Temperature & Sampling-Geometry signatures across an entire batch of `B` passages at once.
    Packing all valid next-token states into contiguous `chunk_tokens=512` slices reduces CUDA
    kernel launches by ~10x while keeping peak 151k-vocab VRAM under ~350 MB.
    """
    B = last_hidden.shape[0]
    u_batch = np.zeros((B, n_steps, N_DIST_CHANNELS), dtype=np.float16)
    u_batch[:, :, 6] = 1.0
    temp_batch = np.zeros((B, N_TEMP_EST_FEATS), dtype=np.float32)
    temp_batch[:, [0, 4, 5, 6, 7, 9, 10]] = 1.0

    h_parts, y_parts, spans = [], [], []
    cursor = 0
    for bi in range(B):
        mi = mask[bi]
        T_i = int(mi.sum().item())
        if T_i <= 1:
            spans.append((cursor, cursor))
            continue
        h_parts.append(last_hidden[bi, mi][:-1])
        y_parts.append(input_ids[bi, mi][1:])
        spans.append((cursor, cursor + T_i - 1))
        cursor += T_i - 1

    if cursor == 0:
        return u_batch, temp_batch

    H_all = torch.cat(h_parts, dim=0)  # (M_tot, d)
    Y_all = torch.cat(y_parts, dim=0)  # (M_tot,)
    n_tau = len(BETA_GRID)
    u_all = torch.empty((cursor, 6), dtype=torch.float32, device=H_all.device)
    nll_all = torch.empty((cursor, n_tau), dtype=torch.float32, device=H_all.device)
    cump_all = torch.empty((cursor,), dtype=torch.float32, device=H_all.device)
    top1_all = torch.empty((cursor,), dtype=torch.float32, device=H_all.device)
    lm_dtype = next(lm_head.parameters()).dtype

    for c0 in range(0, cursor, chunk_tokens):
        c1 = min(cursor, c0 + chunk_tokens)
        logits = lm_head(H_all[c0:c1].to(dtype=lm_dtype)).float()
        y_c = Y_all[c0:c1]

        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_probs = logits - lse
        probs = torch.exp(log_probs)

        tok_idx = torch.arange(c1 - c0, device=logits.device)
        tok_logit = logits[tok_idx, y_c]
        log_p = log_probs[tok_idx, y_c]

        entropy = -(probs * log_probs).sum(dim=-1)
        e_logp2 = (probs * (log_probs * log_probs)).sum(dim=-1)
        z_curv = (log_p + entropy) / torch.sqrt(torch.clamp(e_logp2 - entropy * entropy, min=1e-6))

        greater_mask = logits > tok_logit.unsqueeze(-1)
        rank = greater_mask.sum(dim=-1).float()
        cump_all[c0:c1] = (probs * greater_mask.float()).sum(dim=-1)
        top1_all[c0:c1] = (rank == 0).float()

        top2 = torch.topk(probs, k=2, dim=-1).values
        u_all[c0:c1, 0] = log_p
        u_all[c0:c1, 1] = entropy
        u_all[c0:c1, 2] = z_curv
        u_all[c0:c1, 3] = torch.log1p(rank)
        u_all[c0:c1, 4] = top2[:, 0]
        u_all[c0:c1, 5] = top2[:, 0] - top2[:, 1]

        for gi, b_val in enumerate(BETA_GRID):
            if abs(b_val - 1.0) < 1e-6:
                nll_all[c0:c1, gi] = -log_p
            else:
                nll_all[c0:c1, gi] = torch.logsumexp(logits * float(b_val), dim=-1) - float(b_val) * tok_logit
        del logits, log_probs, probs, greater_mask

    idx_t1 = int(np.argmin(np.abs(TAU_GRID - 1.0)))
    u_all_cpu = u_all
    nll_all_cpu = nll_all.cpu().numpy()
    ent_all_np = u_all[:, 1].cpu().numpy()
    logp_all_np = u_all[:, 0].cpu().numpy()
    pmax_all_np = np.clip(u_all[:, 4].cpu().numpy(), 1e-8, 1.0)
    cump_all_np = cump_all.cpu().numpy()
    top1_all_np = top1_all.cpu().numpy()

    for bi, (a0, a1) in enumerate(spans):
        M_i = a1 - a0
        if M_i <= 0:
            continue
        u6 = _resample_sequence_torch(u_all_cpu[a0:a1], n_steps).cpu().numpy()
        nll_s = _resample_sequence_torch(nll_all[a0:a1], n_steps).cpu().numpy()
        loc_tau = np.array([_parabolic_tau_argmin(nll_s[s])[0] for s in range(n_steps)], dtype=np.float32)
        u_batch[bi, :, :6] = u6.astype(np.float16)
        u_batch[bi, :, 6] = loc_tau.astype(np.float16)

        nll_np = nll_all_cpu[a0:a1]
        ent_np = ent_all_np[a0:a1]
        logp_np = logp_all_np[a0:a1]
        pmax_np = pmax_all_np[a0:a1]
        cump_np = cump_all_np[a0:a1]
        top1_np = top1_all_np[a0:a1]

        tau_g, nll_opt = _parabolic_tau_argmin(nll_np.mean(axis=0))
        nll_1 = float(nll_np[:, idx_t1].mean())
        edges = np.linspace(0, M_i, 5, dtype=np.int64)
        q_taus = [
            tau_g if int(edges[k + 1]) <= int(edges[k]) else _parabolic_tau_argmin(nll_np[int(edges[k]) : int(edges[k + 1])].mean(axis=0))[0]
            for k in range(4)
        ]
        med_h = float(np.median(ent_np))
        lo_m, hi_m = ent_np <= med_h, ent_np > med_h
        tau_lo = _parabolic_tau_argmin(nll_np[lo_m].mean(axis=0))[0] if lo_m.any() else tau_g
        tau_hi = _parabolic_tau_argmin(nll_np[hi_m].mean(axis=0))[0] if hi_m.any() else tau_g
        log_minp = logp_np - np.log(pmax_np)

        tvec = temp_batch[bi]
        tvec[0] = tau_g
        tvec[1] = nll_1
        tvec[2] = nll_opt
        tvec[3] = max(0.0, nll_1 - nll_opt)
        tvec[4:8] = q_taus
        tvec[8] = q_taus[3] - q_taus[0]
        tvec[9] = tau_lo
        tvec[10] = tau_hi
        tvec[11] = tau_hi - tau_lo
        tvec[12] = float(cump_np.mean())
        tvec[13] = float(np.quantile(cump_np, 0.95))
        tvec[14] = float(np.quantile(log_minp, 0.05))
        tvec[15] = float(top1_np.mean())
        temp_batch[bi] = np.nan_to_num(tvec, nan=0.0, posinf=0.0, neginf=0.0)

    return u_batch, temp_batch


def _compute_lm_head_waveform_and_temp_chunked(
    h_last_real: torch.Tensor,
    target_ids: torch.Tensor,
    lm_head: torch.nn.Module,
    n_steps: int = N_TRAJ_STEPS,
    chunk_tokens: int = 128,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Compute exact 7-channel topic-blind distributional micro-trajectory:
      `[log_p, entropy, z_curv, log_rank, p_max, margin, local_tau_mle]`
    AND 16-D per-passage Decoding Temperature & Sampling-Geometry signature (`TEMP_EST_NAMES`):
      - Global MLE effective temperature `tau_mle_global` + `tau_nll_gain`
      - Quarter-by-quarter temperature trajectory `tau_q1..tau_q4` & `tau_drift`
      - Low-entropy vs high-entropy temperature contrast `tau_high_H - tau_low_H` (RLHF sharpening vs sampling T)
      - Nucleus top-p cutoff (`cum_p_mean`, `cum_p_q95`), `min_p` floor (`log(p_t/p_max)` q05), and `frac_top1`.
    Uses 128-token chunking so the 151k-vocab projection stays < 150 MB peak VRAM.
    """
    n_tok = h_last_real.shape[0]
    temp_out = np.zeros(N_TEMP_EST_FEATS, dtype=np.float32)
    temp_out[0] = temp_out[4] = temp_out[5] = temp_out[6] = temp_out[7] = temp_out[9] = temp_out[10] = 1.0
    if n_tok <= 1:
        u_empty = torch.zeros((n_steps, N_DIST_CHANNELS), dtype=torch.float32, device=h_last_real.device)
        u_empty[:, 6] = 1.0
        return u_empty, temp_out

    h_in = h_last_real[:-1]
    y_ids = target_ids[1:]
    M = h_in.shape[0]
    n_tau = len(BETA_GRID)
    u_base = torch.empty((M, 6), dtype=torch.float32, device=h_last_real.device)
    nll_grid = torch.empty((M, n_tau), dtype=torch.float32, device=h_last_real.device)
    cum_p = torch.empty((M,), dtype=torch.float32, device=h_last_real.device)
    is_top1 = torch.empty((M,), dtype=torch.float32, device=h_last_real.device)
    lm_dtype = next(lm_head.parameters()).dtype

    for c0 in range(0, M, chunk_tokens):
        c1 = min(M, c0 + chunk_tokens)
        logits = lm_head(h_in[c0:c1].to(dtype=lm_dtype)).float()  # (c, V)
        y_c = y_ids[c0:c1]

        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_probs = logits - lse
        probs = torch.exp(log_probs)

        tok_idx = torch.arange(c1 - c0, device=logits.device)
        tok_logit = logits[tok_idx, y_c]
        log_p = log_probs[tok_idx, y_c]

        plogp = probs * log_probs
        entropy = -plogp.sum(dim=-1)
        e_logp2 = (probs * (log_probs * log_probs)).sum(dim=-1)
        var_logp = torch.clamp(e_logp2 - entropy * entropy, min=1e-6)
        z_curv = (log_p + entropy) / torch.sqrt(var_logp)

        greater_mask = logits > tok_logit.unsqueeze(-1)
        rank = greater_mask.sum(dim=-1).float()
        log_rank = torch.log1p(rank)
        # Nucleus cumulative probability mass of tokens strictly more probable than x_t
        cum_p[c0:c1] = (probs * greater_mask.float()).sum(dim=-1)
        is_top1[c0:c1] = (rank == 0).float()

        top2 = torch.topk(probs, k=2, dim=-1).values
        p_max = top2[:, 0]
        margin = top2[:, 0] - top2[:, 1]

        u_base[c0:c1, 0] = log_p
        u_base[c0:c1, 1] = entropy
        u_base[c0:c1, 2] = z_curv
        u_base[c0:c1, 3] = log_rank
        u_base[c0:c1, 4] = p_max
        u_base[c0:c1, 5] = margin

        # Exact 11-point Gibbs temperature NLL grid: -beta * logit(x_t) + logsumexp(beta * logits)
        for gi, b_val in enumerate(BETA_GRID):
            if abs(b_val - 1.0) < 1e-6:
                nll_grid[c0:c1, gi] = -log_p
            else:
                nll_grid[c0:c1, gi] = torch.logsumexp(logits * float(b_val), dim=-1) - float(b_val) * tok_logit

        del logits, log_probs, probs, greater_mask

    # Resample 6 base channels + compute per-step local effective temperature channel (ch 6)
    u_resamp_6 = _resample_sequence_torch(u_base, n_steps)  # (S, 6)
    nll_resamp = _resample_sequence_torch(nll_grid, n_steps).cpu().numpy()  # (S, 11)
    local_tau = np.array([_parabolic_tau_argmin(nll_resamp[s])[0] for s in range(n_steps)], dtype=np.float32)
    u_resamp_7 = torch.cat(
        [u_resamp_6, torch.tensor(local_tau, dtype=torch.float32, device=h_last_real.device).unsqueeze(-1)],
        dim=-1,
    )

    # 16-D Decoding Temperature & Sampling-Geometry summary on CPU
    nll_np = nll_grid.cpu().numpy()  # (M, 11)
    ent_np = u_base[:, 1].cpu().numpy()
    logp_np = u_base[:, 0].cpu().numpy()
    pmax_np = np.clip(u_base[:, 4].cpu().numpy(), 1e-8, 1.0)
    cump_np = cum_p.cpu().numpy()
    top1_np = is_top1.cpu().numpy()

    idx_t1 = int(np.argmin(np.abs(TAU_GRID - 1.0)))
    tau_g, nll_opt = _parabolic_tau_argmin(nll_np.mean(axis=0))
    nll_1 = float(nll_np[:, idx_t1].mean())

    edges = np.linspace(0, M, 5, dtype=np.int64)
    q_taus = []
    for k in range(4):
        a, b = int(edges[k]), int(edges[k + 1])
        if b <= a:
            q_taus.append(tau_g)
        else:
            q_taus.append(_parabolic_tau_argmin(nll_np[a:b].mean(axis=0))[0])

    med_h = float(np.median(ent_np))
    lo_m = ent_np <= med_h
    hi_m = ent_np > med_h
    tau_lo = _parabolic_tau_argmin(nll_np[lo_m].mean(axis=0))[0] if lo_m.any() else tau_g
    tau_hi = _parabolic_tau_argmin(nll_np[hi_m].mean(axis=0))[0] if hi_m.any() else tau_g

    log_minp_ratio = logp_np - np.log(pmax_np)  # log(p_t / p_max) <= 0

    temp_out[0] = tau_g
    temp_out[1] = nll_1
    temp_out[2] = nll_opt
    temp_out[3] = max(0.0, nll_1 - nll_opt)
    temp_out[4:8] = q_taus
    temp_out[8] = q_taus[3] - q_taus[0]
    temp_out[9] = tau_lo
    temp_out[10] = tau_hi
    temp_out[11] = tau_hi - tau_lo
    temp_out[12] = float(cump_np.mean())
    temp_out[13] = float(np.quantile(cump_np, 0.95))
    temp_out[14] = float(np.quantile(log_minp_ratio, 0.05))
    temp_out[15] = float(top1_np.mean())

    return u_resamp_7, np.nan_to_num(temp_out, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_token_kinematics_torch(
    v_tok: torch.Tensor,
    n_lda: int,
    raw_lda_tok: torch.Tensor,
) -> torch.Tensor:
    """
    Compute 24 exact full-token-resolution kinematic, spectral, autocorrelation, and
    confidence-evolution statistics directly over `v_tok: (T, R)` and `raw_lda_tok: (T, C)`
    BEFORE resampling to 32 steps.
    """
    T, R = v_tok.shape
    feats = torch.zeros(N_TOK_DYN_FEATS, dtype=torch.float32, device=v_tok.device)
    feats[0] = float(np.log1p(T))
    if T < 3:
        return feats

    z_lda = v_tok[:, :n_lda]  # (T, C) standardized LDA trajectory
    dv = v_tok[1:] - v_tok[:-1]  # (T-1, R)
    speed = torch.linalg.norm(dv, dim=-1)  # (T-1,)
    dv_lda = z_lda[1:] - z_lda[:-1]
    speed_lda = torch.linalg.norm(dv_lda, dim=-1)

    feats[1] = speed.mean()
    feats[2] = speed.std(unbiased=False)
    feats[3] = speed.max()
    feats[4] = speed_lda.mean()
    feats[5] = speed_lda.std(unbiased=False)

    # Acceleration (2nd differences)
    ddv = dv[1:] - dv[:-1]  # (T-2, R)
    acc = torch.linalg.norm(ddv, dim=-1)
    feats[6] = acc.mean()
    feats[7] = acc.std(unbiased=False)

    # Early-half vs late-half velocity ratio (settling vs diverging dynamics)
    mid = max(1, (T - 1) // 2)
    early_spd = speed[:mid].mean().clamp_min(1e-6)
    late_spd = speed[mid:].mean().clamp_min(1e-6)
    feats[8] = late_spd / early_spd
    feats[9] = torch.log(late_spd / early_spd)

    # Directional persistence: cos(dv_t, dv_{t-1})
    cos_turn = F.cosine_similarity(dv[1:], dv[:-1], dim=-1, eps=1e-6)
    feats[10] = cos_turn.mean()
    feats[11] = cos_turn.std(unbiased=False)

    # Path-length tortuosity & net displacement (using 10%-window start/end anchors for noise stability)
    w = max(1, T // 10)
    v_start = v_tok[:w].mean(dim=0)
    v_end = v_tok[-w:].mean(dim=0)
    net_disp = torch.linalg.norm(v_end - v_start).clamp_min(1e-6)
    path_len = speed.sum().clamp_min(1e-6)
    feats[12] = net_disp
    feats[13] = torch.log1p(path_len / net_disp)  # log-tortuosity
    feats[14] = torch.linalg.norm(z_lda[-w:].mean(dim=0) - z_lda[:w].mean(dim=0))

    # Mean-centered lag-1, lag-2, lag-4 autocorrelation across LDA coordinates
    zc = z_lda - z_lda.mean(dim=0, keepdim=True)
    var_z = (zc * zc).mean(dim=0).clamp_min(1e-6)
    for fi, lag in zip((15, 16, 17), (1, 2, 4)):
        if T > lag + 1:
            ac = ((zc[lag:] * zc[:-lag]).mean(dim=0) / var_z).mean()
            feats[fi] = torch.clamp(ac, -1.0, 1.0)

    # Spectral roughness: high-frequency vs low-frequency FFT energy ratio across LDA trajectory
    if T >= 8:
        spec = torch.fft.rfft(zc, dim=0).abs().pow(2).mean(dim=-1)  # (T//2 + 1,)
        spec_ac = spec[1:]  # drop DC
        k_split = max(1, len(spec_ac) // 3)
        low_e = spec_ac[:k_split].sum().clamp_min(1e-8)
        high_e = spec_ac[k_split:].sum().clamp_min(1e-8)
        feats[18] = torch.log(high_e / low_e)
        # Spectral centroid (normalized 0..1)
        freqs = torch.linspace(0.0, 1.0, len(spec_ac), device=v_tok.device)
        feats[19] = (freqs * spec_ac).sum() / spec_ac.sum().clamp_min(1e-8)

    # Observer confidence evolution along the passage using exact raw LDA logits
    # Scale logits by 0.25 to keep per-token softmax well-conditioned
    p_tok = F.softmax(raw_lda_tok * 0.25, dim=-1)  # (T, C)
    ent_tok = -(p_tok * torch.log(p_tok.clamp_min(1e-8))).sum(dim=-1)
    q = max(1, T // 4)
    p_start = p_tok[:q].mean(dim=0).clamp_min(1e-7)
    p_mid = p_tok[q : max(q + 1, 3 * q)].mean(dim=0).clamp_min(1e-7)
    p_end = p_tok[-q:].mean(dim=0).clamp_min(1e-7)
    p_global = p_tok.mean(dim=0)

    feats[20] = ent_tok[:q].mean()
    feats[21] = ent_tok[-q:].mean() - ent_tok[:q].mean()  # entropy drop across passage
    feats[22] = (p_end * torch.log(p_end / p_start)).sum()  # KL(p_end || p_start)
    global_pred = p_global.argmax()
    feats[23] = (p_tok.argmax(dim=-1) == global_pred).float().mean()  # token argmax agreement stability
    return feats


class BasisProjectorGPU:
    """Fast GPU projector applying leak-free LDA + orthogonal residual basis to per-token hidden states."""

    def __init__(self, basis: dict, device: torch.device):
        self.n_lda = int(basis["n_lda"])
        self.n_res = int(basis["n_res"])
        self.g_mean = torch.tensor(basis["g_mean"], dtype=torch.float32, device=device)
        self.g_inv_std = torch.tensor(basis["g_inv_std"], dtype=torch.float32, device=device)
        self.W_lda = torch.tensor(basis["W_lda_raw"], dtype=torch.float32, device=device)
        self.b_lda = torch.tensor(basis["lda_intercept"], dtype=torch.float32, device=device)
        self.lda_shift = torch.tensor(basis["lda_shift"], dtype=torch.float32, device=device)
        self.lda_scale = torch.tensor(basis["lda_scale"], dtype=torch.float32, device=device)
        self.W_res = torch.tensor(basis["W_res"], dtype=torch.float32, device=device)
        self.res_scale = torch.tensor(basis["res_scale"], dtype=torch.float32, device=device)

    @property
    def out_dim(self) -> int:
        return self.n_lda + self.n_res

    def project(self, h_tok: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(v_tok: (T, R), raw_lda_tok: (T, C))`."""
        xs = (h_tok - self.g_mean) * self.g_inv_std
        raw_lda = xs @ self.W_lda + self.b_lda
        z_lda = (raw_lda - self.lda_shift) / self.lda_scale
        z_res = (xs @ self.W_res) / self.res_scale
        return torch.cat([z_lda, z_res], dim=-1), raw_lda


@dataclass
class ShardManifest:
    tag: str
    n_total: int
    shard_size: int
    layer_ids: Tuple[int, ...]
    compact_paths: List[str]
    bins_paths: List[Optional[str]]
    res_views_paths: Optional[List[Optional[str]]] = None


@torch.inference_mode()
def extract_mean_only_sharded(
    tag: str,
    texts: Sequence[str],
    tok,
    model,
    out_dir: str,
    layer_ids: Tuple[int, ...] = TARGET_LAYERS_DEFAULT,
    batch_size: int = 8,
    max_len: int = 512,
    shard_size: int = 500,
) -> np.ndarray:
    """Fast resumable extraction of mean-pooled hidden states `(N, L, d)` fp16 (used for pilot basis bootstrap)."""
    os.makedirs(out_dir, exist_ok=True)
    slug = model.name_or_path.split("/")[-1]
    ltag = "-".join(map(str, layer_ids))
    d = model.config.hidden_size
    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for lid in layer_ids:
        def _hook(mod, args, kwargs, out, _lid=lid):
            captured[_lid] = (out[0] if isinstance(out, tuple) else out).detach()
        hooks.append(decoder_layers[lid - 1].register_forward_hook(_hook, with_kwargs=True))

    shards = []
    try:
        for s0 in range(0, len(texts), shard_size):
            s1 = min(len(texts), s0 + shard_size)
            sp = os.path.join(out_dir, f"{slug}_{tag}_mean_L{ltag}_s{s0:06d}_{s1:06d}.npz")
            if os.path.exists(sp):
                shards.append(np.load(sp)["h_mean"])
                continue
            n = s1 - s0
            sub = texts[s0:s1]
            order = np.argsort([len(t) for t in sub])
            h_mean = np.zeros((n, len(layer_ids), d), dtype=np.float16)
            for b0 in tqdm(range(0, n, batch_size), desc=f"mean {tag} [{s0}:{s1}]"):
                idx = order[b0 : b0 + batch_size]
                enc = tok(
                    [sub[i] for i in idx],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                captured.clear()
                _ = model.model(**enc, use_cache=False)
                mask = enc["attention_mask"].bool()
                for j, lid in enumerate(layer_ids):
                    ho = captured[lid].float()
                    for bi, orig_i in enumerate(idx):
                        h_mean[orig_i, j] = ho[bi, mask[bi]].mean(dim=0).cpu().numpy().astype(np.float16)
            np.savez_compressed(sp, h_mean=h_mean)
            shards.append(h_mean)
    finally:
        for h in hooks:
            h.remove()
    return np.concatenate(shards, axis=0)


def build_or_load_trajectory_basis(
    env: EnvConfig,
    train_df,
    pool_df,
    tr55_idx: np.ndarray,
    classes: Sequence[str],
    tok,
    model,
    layer_ids: Tuple[int, ...] = TARGET_LAYERS_DEFAULT,
    pilot_pool_rows: int = 12_000,
    n_res_dims: int = 30,
    batch_size: int = 8,
    max_len: int = 512,
    basis_tag: str = "basis_55_25_20",
    seed: int = 42,
) -> Dict[int, dict]:
    """
    Build (or reload from Drive) the strictly leak-free `4096 -> (18 + n_res_dims)` style+residual
    projection basis for each target layer, fit ONLY on `tr55` + external pool (NEVER `va25` or `te20`).
    """
    ltag = "-".join(map(str, layer_ids))
    basis_path = os.path.join(env.traj_persist_dir, f"{basis_tag}_L{ltag}_r{n_res_dims}.npz")
    if os.path.exists(basis_path):
        print(f"[Basis] Cache hit: {basis_path}")
        raw = np.load(basis_path)
        out: Dict[int, dict] = {}
        for lid in layer_ids:
            prefix = f"L{lid}_"
            out[lid] = {k[len(prefix):]: raw[k] for k in raw.files if k.startswith(prefix)}
        return out

    c2i = {c: i for i, c in enumerate(classes)}
    y_real_i = np.array([c2i[c] for c in train_df["model"].to_numpy()], dtype=np.int64)
    y_pool_i = np.array([c2i[c] for c in pool_df["model"].to_numpy()], dtype=np.int64)

    pilot_dir = os.path.join(env.traj_persist_dir, "pilot_means")
    print(f"[Basis] Extracting pilot means for leak-free projection basis (tr55={len(tr55_idx)}, pilot_pool<={pilot_pool_rows})...")
    h_real_tr = extract_mean_only_sharded(
        f"tr55_{len(tr55_idx)}_ml{max_len}",
        train_df["text"].iloc[tr55_idx].tolist(),
        tok,
        model,
        out_dir=pilot_dir,
        layer_ids=layer_ids,
        batch_size=batch_size,
        max_len=max_len,
        shard_size=500,
    )

    n_pilot = min(len(pool_df), pilot_pool_rows)
    if n_pilot > 0:
        rng = np.random.default_rng(seed)
        # Stratified pilot subsample across all 18 models for balanced covariance
        per_cls = max(1, n_pilot // len(classes))
        p_idx_parts = []
        for c in range(len(classes)):
            c_idx = np.where(y_pool_i == c)[0]
            if len(c_idx) > 0:
                take = min(len(c_idx), per_cls)
                p_idx_parts.append(rng.choice(c_idx, size=take, replace=False))
        pilot_idx = np.sort(np.concatenate(p_idx_parts))
        h_pool_pilot = extract_mean_only_sharded(
            f"pool_pilot{len(pilot_idx)}_ml{max_len}",
            pool_df["text"].iloc[pilot_idx].tolist(),
            tok,
            model,
            out_dir=pilot_dir,
            layer_ids=layer_ids,
            batch_size=batch_size,
            max_len=max_len,
            shard_size=1000,
        )
        y_fit = np.concatenate([y_real_i[tr55_idx], y_pool_i[pilot_idx]], axis=0)
    else:
        h_pool_pilot = None
        y_fit = y_real_i[tr55_idx]

    bases: Dict[int, dict] = {}
    flat_save = {}
    for j, lid in enumerate(layer_ids):
        X_fit = (
            np.concatenate([h_real_tr[:, j], h_pool_pilot[:, j]], axis=0)
            if h_pool_pilot is not None
            else h_real_tr[:, j]
        )
        b = fit_leakfree_trajectory_basis(X_fit, y_fit, len(classes), n_res_dims=n_res_dims, seed=seed)
        bases[lid] = b
        print(
            f"  [Basis L{lid}] fitted on {len(X_fit):,} leak-free passages | "
            f"LW alpha={float(b['lda_alpha']):.4f} | dims={int(b['n_lda'])} LDA + {int(b['n_res'])} res"
        )
        for k, v in b.items():
            flat_save[f"L{lid}_{k}"] = v

    np.savez_compressed(basis_path, **flat_save)
    print(f"[Basis] Saved leak-free basis -> {basis_path}")
    return bases


@torch.inference_mode()
def extract_full_sequence_trajectories(
    tag: str,
    texts: Sequence[str],
    tok,
    model,
    bases: Dict[int, dict],
    env: EnvConfig,
    layer_ids: Tuple[int, ...] = TARGET_LAYERS_DEFAULT,
    batch_size: int = 8,
    max_len: int = 512,
    shard_size: int = 2000,
    n_bins: int = N_PROG_BINS,
    n_steps: int = N_TRAJ_STEPS,
    save_h_bins: bool = True,
    save_res_views: bool = True,
    save_h_bins_to_drive: bool = False,
    lm_chunk_tokens: int = 128,
) -> ShardManifest:
    """
    Single-pass resumable sharded extraction of full-sequence hidden-state progression,
    depth/temporal/syntactic residual views, syntactic Markov features, & `lm_head` waveforms.

    Hooks BOTH `l` and `l-1` for each target layer so exact block depth-residuals `h^(l) - h^(l-1)`
    require zero extra forward passes!
    """
    slug = model.name_or_path.split("/")[-1]
    ltag = "-".join(map(str, layer_ids))
    d = model.config.hidden_size
    n_layers = len(layer_ids)

    compact_dir = os.path.join(env.traj_persist_dir, f"compact_v2_{tag}_L{ltag}_ml{max_len}")
    bins_dir = os.path.join(
        env.traj_persist_dir if save_h_bins_to_drive else env.traj_scratch_dir,
        f"hbins_{tag}_L{ltag}_ml{max_len}",
    )
    res_dir = os.path.join(
        env.traj_persist_dir if save_h_bins_to_drive else env.traj_scratch_dir,
        f"hres_{tag}_L{ltag}_ml{max_len}",
    )
    os.makedirs(compact_dir, exist_ok=True)
    if save_h_bins:
        os.makedirs(bins_dir, exist_ok=True)
    if save_res_views:
        os.makedirs(res_dir, exist_ok=True)

    projectors = {lid: BasisProjectorGPU(bases[lid], model.device) for lid in layer_ids}
    r_dim = projectors[layer_ids[0]].out_dim

    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers
    lm_head = model.lm_head

    # Hook target layers l AND predecessor layers l-1 (for exact block residual updates h^(l) - h^(l-1))
    hook_lids = sorted(set(list(layer_ids) + [max(1, l - 1) for l in layer_ids]))
    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for lid in hook_lids:
        def _hook(mod, args, kwargs, out, _lid=lid):
            captured[_lid] = (out[0] if isinstance(out, tuple) else out).detach()
        hooks.append(decoder_layers[lid - 1].register_forward_hook(_hook, with_kwargs=True))

    compact_paths: List[str] = []
    bins_paths: List[Optional[str]] = []
    res_views_paths: List[Optional[str]] = []

    try:
        for s0 in range(0, len(texts), shard_size):
            s1 = min(len(texts), s0 + shard_size)
            c_path = os.path.join(compact_dir, f"{slug}_{tag}_s{s0:06d}_{s1:06d}.npz")
            b_path = os.path.join(bins_dir, f"{slug}_{tag}_hbins_s{s0:06d}_{s1:06d}.npz") if save_h_bins else None
            r_path = os.path.join(res_dir, f"{slug}_{tag}_hres_s{s0:06d}_{s1:06d}.npz") if save_res_views else None

            c_ok = os.path.exists(c_path)
            b_ok = (not save_h_bins) or (b_path is not None and os.path.exists(b_path))
            r_ok = (not save_res_views) or (r_path is not None and os.path.exists(r_path))
            if c_ok and b_ok and r_ok:
                compact_paths.append(c_path)
                bins_paths.append(b_path)
                res_views_paths.append(r_path)
                continue

            n = s1 - s0
            sub = texts[s0:s1]
            order = np.argsort([len(t) for t in sub])

            h_mean_arr = np.zeros((n, n_layers, d), dtype=np.float16)
            h_bins_arr = np.zeros((n, n_layers, n_bins, d), dtype=np.float16) if save_h_bins else None
            # Store the 7 novel residual/syntactic views (excluding view 0 = mean already in h_mean)
            h_res_arr = np.zeros((n, n_layers, N_RESIDUAL_VIEWS - 1, d), dtype=np.float16) if save_res_views else None
            v_seq_arr = np.zeros((n, n_layers, n_steps, r_dim), dtype=np.float16)
            u_seq_arr = np.zeros((n, n_steps, N_DIST_CHANNELS), dtype=np.float16)
            tok_dyn_arr = np.zeros((n, n_layers, N_TOK_DYN_FEATS), dtype=np.float32)
            syn_markov_arr = np.zeros((n, N_SYNTACTIC_MARKOV_FEATS), dtype=np.float32)
            temp_est_arr = np.zeros((n, N_TEMP_EST_FEATS), dtype=np.float32)
            tok_len_arr = np.zeros((n,), dtype=np.int32)

            for b0 in tqdm(range(0, n, batch_size), desc=f"drift-traj {tag} [{s0}:{s1}/{len(texts)}]"):
                idx = order[b0 : b0 + batch_size]
                enc = tok(
                    [sub[i] for i in idx],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                captured.clear()

                base_out = model.model(**enc, use_cache=False)
                last_hidden = base_out.last_hidden_state
                mask = enc["attention_mask"].bool()
                input_ids = enc["input_ids"]

                # 1. Packed-batch topic-blind lm_head waveform (7ch incl. local tau) + 16-D Decoding Temp Est
                u_b, temp_b = _compute_batch_lm_head_packed(
                    last_hidden, input_ids, mask, lm_head, n_steps=n_steps, chunk_tokens=max(lm_chunk_tokens, 512)
                )

                for bi, orig_i in enumerate(idx):
                    m_i = mask[bi]
                    T_i = int(m_i.sum().item())
                    tok_len_arr[orig_i] = T_i
                    u_seq_arr[orig_i] = u_b[bi]
                    temp_est_arr[orig_i] = temp_b[bi]

                    ids_i = input_ids[bi, m_i]
                    pieces_i = tok.convert_ids_to_tokens(ids_i.tolist())
                    roles_np = classify_token_syntactic_roles(pieces_i)
                    syn_markov_arr[orig_i] = compute_syntactic_markov_features(roles_np)

                    # 2. Per-layer progression bins, syntactic/depth residual views, style trajectory & kinematics
                    for j, lid in enumerate(layer_ids):
                        h_tok = captured[lid][bi, m_i].float()  # (T_i, d)
                        prev_lid = max(1, lid - 1)
                        h_prev_tok = captured[prev_lid][bi, m_i].float()

                        h_mean_arr[orig_i, j] = h_tok.mean(dim=0).cpu().numpy().astype(np.float16)
                        if h_bins_arr is not None:
                            h_bins_arr[orig_i, j] = _compute_4stage_bins_torch(h_tok, n_bins).cpu().numpy().astype(np.float16)
                        if h_res_arr is not None:
                            rv = compute_residual_views_torch(h_tok, h_prev_tok, roles_np)  # (8, d)
                            h_res_arr[orig_i, j] = rv[1:].cpu().numpy().astype(np.float16)

                        proj = projectors[lid]
                        v_tok, raw_lda_tok = proj.project(h_tok)  # (T_i, R), (T_i, C)
                        v_seq_arr[orig_i, j] = _resample_sequence_torch(v_tok, n_steps).cpu().numpy().astype(np.float16)
                        tok_dyn_arr[orig_i, j] = _compute_token_kinematics_torch(
                            v_tok, proj.n_lda, raw_lda_tok
                        ).cpu().numpy()

            np.savez_compressed(
                c_path,
                h_mean=h_mean_arr,
                v_seq=v_seq_arr,
                u_seq=u_seq_arr,
                tok_dyn=tok_dyn_arr,
                syn_markov=syn_markov_arr,
                temp_est=temp_est_arr,
                tok_len=tok_len_arr,
                layer_ids=np.array(layer_ids, dtype=np.int32),
            )
            if save_h_bins and b_path is not None and h_bins_arr is not None:
                np.savez(b_path, h_bins=h_bins_arr)
            if save_res_views and r_path is not None and h_res_arr is not None:
                np.savez(r_path, h_res=h_res_arr)

            compact_paths.append(c_path)
            bins_paths.append(b_path)
            res_views_paths.append(r_path)
    finally:
        for h in hooks:
            h.remove()

    print(f"[Extract] Finished `{tag}`: {len(texts):,} passages across {len(compact_paths)} shards.")
    return ShardManifest(
        tag=tag,
        n_total=len(texts),
        shard_size=shard_size,
        layer_ids=tuple(layer_ids),
        compact_paths=compact_paths,
        bins_paths=bins_paths,
        res_views_paths=res_views_paths,
    )


def load_compact_manifest(
    manifest: ShardManifest,
    keys: Sequence[str] = ("h_mean", "v_seq", "u_seq", "tok_dyn", "syn_markov", "temp_est", "tok_len"),
) -> Dict[str, np.ndarray]:
    """Load compact arrays for small/medium datasets (e.g., all 2,699 competition passages)."""
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for p in manifest.compact_paths:
        z = np.load(p)
        for k in keys:
            if k in z.files:
                parts[k].append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items() if v}


def load_h_res_manifest(manifest: ShardManifest) -> np.ndarray:
    """Load full `(N, L, 7, d)` residual/syntactic views into memory (for the 2,699 real passages)."""
    assert manifest.res_views_paths is not None
    parts = []
    for p in manifest.res_views_paths:
        if p is None or not os.path.exists(p):
            raise FileNotFoundError(f"Missing h_res shard: {p}")
        parts.append(np.load(p)["h_res"])
    return np.concatenate(parts, axis=0)


def iter_h_res_view_chunks(
    manifest: ShardManifest,
    y_all: np.ndarray,
    layer_idx: int,
    view_slot: int,
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    """Stream `(X_chunk_f32, y_chunk_int)` for residual/syntactic view slot `0..6` (corresponding to RESIDUAL_VIEW_NAMES[1:])."""
    assert manifest.res_views_paths is not None
    offset = 0
    for p in manifest.res_views_paths:
        if p is None or not os.path.exists(p):
            raise FileNotFoundError(f"Missing h_res shard: {p}")
        hr = np.load(p)["h_res"][:, layer_idx, view_slot, :].astype(np.float32)
        n = len(hr)
        yield hr, y_all[offset : offset + n]
        offset += n


def load_h_bins_manifest(manifest: ShardManifest) -> np.ndarray:
    """Load full `(N, L, 4, d)` progression bins into memory (intended for the 2,699 real passages)."""
    parts = []
    for p in manifest.bins_paths:
        if p is None or not os.path.exists(p):
            raise FileNotFoundError(f"Missing h_bins shard: {p}")
        parts.append(np.load(p)["h_bins"])
    return np.concatenate(parts, axis=0)


def iter_compact_shards(
    manifest: ShardManifest,
    y_all: np.ndarray,
    keys: Sequence[str] = ("v_seq", "u_seq", "tok_dyn", "tok_len"),
) -> Iterable[Tuple[Dict[str, np.ndarray], np.ndarray]]:
    """Stream compact shards one by one with aligned integer labels `y_chunk` (low peak RAM)."""
    offset = 0
    for p in manifest.compact_paths:
        z = np.load(p)
        n = len(z[keys[0]])
        chunk = {k: z[k] for k in keys}
        yield chunk, y_all[offset : offset + n]
        offset += n


def iter_h_bins_stage_chunks(
    manifest: ShardManifest,
    y_all: np.ndarray,
    layer_idx: int,
    transform_fn: Callable[[np.ndarray], np.ndarray],
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    """
    Stream `(X_chunk_f32, y_chunk_int)` from `h_bins` shards applying `transform_fn`
    to `(n, 4, d)` progression bins (e.g., Q1, Q2, Q3, Q4, Q4-Q1, Legendre slope/curv).
    """
    offset = 0
    for p in manifest.bins_paths:
        if p is None or not os.path.exists(p):
            raise FileNotFoundError(f"Missing h_bins shard: {p}")
        hb = np.load(p)["h_bins"][:, layer_idx]  # (n, 4, d)
        n = len(hb)
        yield transform_fn(hb), y_all[offset : offset + n]
        offset += n
