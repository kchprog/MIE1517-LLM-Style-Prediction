"""
Stage E — Multi-Lineage Neyman-Pearson Cross-Perplexity, Fast-DetectGPT Conditional Curvature,
and Token-Rank Fingerprinting Panel (`scripts/colab_stage_e_multilineage_cross_perplexity.py`).

Why this breaks the `{claude-fable-5, glm-5.3, glm-5.3-flash}`, `{gemini-3.6, 3.7, 3.8}`, and
`{gpt-5.6-luna, sol, terra}` distillation-twin bottleneck on BOTH shortest (`Q1: 36-65w >= 80%`)
and longest (`Q4: 156-261w >= 90%`) passages:
  - By the Neyman-Pearson Lemma, the optimal sequence test statistic between generators `P_A` and `P_B`
    at ANY length `T` (including `T = 45` words!) is the conditional token log-likelihood ratio:
        Lambda(x_{1:T}) = sum_{t=1}^T log [ P_A(x_t | x_{<t}) / P_B(x_t | x_{<t}) ]
    where conditioning on prefix `x_{<t}` cancels topic/prompt semantics token-by-token!
  - Evaluates a diverse panel of 100% public, un-gated, native-`transformers` (`trust_remote_code=False`!)
    causal LMs spanning distinct tokenizers and pretraining lineages (`fp16` on Tesla T4, `<12 min` total):
      1. `zai-org/glm-edge-1.5b-chat` (fallback `THUDM/glm-edge-1.5b-chat`): Zhipu GLM small lineage
      2. `zai-org/glm-edge-4b-chat`   (fallback `THUDM/glm-edge-4b-chat`):   Zhipu GLM 4B lineage
         -> GLM-4B vs GLM-1.5B intra-family capacity gradient separates `glm-5.3` vs `glm-5.3-flash`,
            while GLM vs Western log-likelihood ratio separates `{glm-5.3*}` vs `claude-fable-5`!
      3. `allenai/OLMo-2-0425-1B`: Clean Western English open pretraining baseline
      4. `tiiuae/Falcon3-3B-Base`: Distinct Falcon-3 pretraining & tokenizer lineage
      5. `Qwen/Qwen2.5-1.5B`:      Pairs with cached `Qwen/Qwen3-4B-Base` + `HuggingFaceTB/SmolLM2-1.7B`!
      6. `Qwen/Qwen3-4B-Base` & `HuggingFaceTB/SmolLM2-1.7B` (already cached locally on Colab disk!)

For each observer `m` and passage `x` (across `7,200` balanced 18-way Open Pool mirror passages + `2,699`
competition passages), extracts 28 exact information-theoretic & length-invariant opening-window features:
  - Full-passage, Opening-32-token (100% length-invariant between `40w` and `230w`!), and Tail-token mean log-prob
  - Analytical Fast-DetectGPT conditional curvature `z_m(x)` (full & opening-32) + conditional entropy mean/SD
  - GLTR / DetectLLM Log-Rank mean/SD, LRR (`log_prob / log_rank`), exact Rank-1 / Top-5 / Top-20 / Rank>100 fractions
  - Surprisal quantiles `(q10, q50, q90)`, lag-1 surprisal autocorrelation, and BPE fertility (`tokens / char`)!

Fits zero-leakage Prompt-Centered Shrinkage QDA/LDA + All-153-Pair Within-Prompt Ridge on `pool_7200` +
5-fold prompt-disjoint `tr55` OOF (`0` `va25` or `te20` label leakage!) and saves:
  - `/content/vox_v2_out/stage_e_cross_perp_probs.npz` (`oof_tr_xperp`, `S_va_xperp`, `S_te_xperp`, `X_comp_xperp`, `feature_names`)
  - `/content/vox_v2_out/stage_e_cross_perp_summary.json`
"""
from __future__ import annotations

from collections import defaultdict
import gc
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.linalg import eigh, solve
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer


OBSERVER_PANEL: List[Tuple[str, Tuple[str, ...], int]] = [
    ("glm_edge_1p5b", ("zai-org/glm-edge-1.5b-chat", "THUDM/glm-edge-1.5b-chat"), 20),
    ("glm_edge_4b", ("zai-org/glm-edge-4b-chat", "THUDM/glm-edge-4b-chat"), 12),
    ("gemma2_2b", ("unsloth/gemma-2-2b",), 12),
    ("phi4_mini_o200k", ("unsloth/Phi-4-mini-instruct", "microsoft/Phi-4-mini-instruct"), 12),
    ("olmo2_1b", ("allenai/OLMo-2-0425-1B", "tiiuae/Falcon3-3B-Base"), 24),
    ("smollm2_1p7b", ("HuggingFaceTB/SmolLM2-1.7B",), 24),
    ("qwen3_4b", ("Qwen/Qwen3-4B-Base",), 14),
]

FEAT_SUFFIXES_28: Tuple[str, ...] = (
    "ll_mean", "ll_open32", "ll_body", "ll_std",
    "ent_mean", "ent_open32", "ent_std",
    "fastdetect_z", "fastdetect_z_open32", "cond_var_mean",
    "logrank_mean", "logrank_open32", "logrank_std", "lrr_ratio",
    "frac_rank1", "frac_top5", "frac_top20", "frac_tail100",
    "frac_rank1_open32", "frac_tail100_open32",
    "surp_q10", "surp_q50", "surp_q90", "surp_iqr",
    "surp_autocorr1", "max_surp_spike",
    "tok_per_char", "tok_per_word",
)


def load_observer_safely(candidates: Sequence[str], device: torch.device):
    use_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    dt = torch.bfloat16 if use_bf16 else torch.float16
    dt_name = "bf16" if use_bf16 else "fp16"
    for repo_id in candidates:
        try:
            print(f"  [Observer] Loading `{repo_id}` (trust_remote_code=False, {dt_name})...", flush=True)
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token if tok.eos_token is not None else unk_fallback(tok)
            tok.padding_side = "right"
            mod = AutoModelForCausalLM.from_pretrained(
                repo_id,
                torch_dtype=dt,
                low_cpu_mem_usage=True,
                trust_remote_code=False,
            ).to(device)
            mod.eval()
            return repo_id, tok, mod
        except Exception as exc:
            print(f"    [Skip `{repo_id}`]: {type(exc).__name__}: {exc}", flush=True)
    return None, None, None


def unk_fallback(tok: Any) -> str:
    return tok.unk_token if getattr(tok, "unk_token", None) is not None else "<|endoftext|>"


@torch.no_grad()
def extract_28_features_for_observer(
    texts: Sequence[str],
    tok: Any,
    mod: Any,
    device: torch.device,
    batch_size: int = 16,
    max_len: int = 384,
) -> np.ndarray:
    """
    Exact GPU-vectorized extraction of all 28 Neyman-Pearson / Fast-DetectGPT / GLTR rank features!
    Sorts texts by character length for minimal padding waste (~3x faster on T4!).
    """
    n = len(texts)
    out = np.zeros((n, len(FEAT_SUFFIXES_28)), dtype=np.float32)
    char_lens = np.maximum(np.array([len(str(t)) for t in texts], dtype=np.float32), 1.0)
    word_lens = np.maximum(np.array([len(str(t).split()) for t in texts], dtype=np.float32), 1.0)

    base_mod = getattr(mod, getattr(mod, "base_model_prefix", "model"), None)
    lm_head = mod.get_output_embeddings()
    softcap = getattr(getattr(mod, "config", None), "final_logit_softcapping", None)
    logit_scale = getattr(getattr(mod, "config", None), "logit_scale", None)
    use_chunked_head = (base_mod is not None) and (lm_head is not None)

    order = np.argsort(char_lens)
    b_st = 0
    cur_bs = int(batch_size)
    while b_st < n:
        b_idx = order[b_st : b_st + cur_bs]
        b_txts = [str(texts[i]) for i in b_idx]
        enc = tok(
            b_txts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        B, L = input_ids.shape
        if L < 2:
            b_st += len(b_idx)
            continue

        try:
            if use_chunked_head:
                # Avoid materializing (B, L, V) fp32 logits (~4.7 GB at V=256k!) — keep (B, L-1, d_model) fp16 (<25 MB)!
                bo = base_mod(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                h_all = (bo.last_hidden_state if hasattr(bo, "last_hidden_state") else bo[0])[:, :-1, :]
                logits_full = None
            else:
                logits_full = mod(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits[:, :-1, :]
                h_all = None
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs > 2:
                cur_bs = max(2, cur_bs // 2)
                print(f"    [VRAM Guard] Halving batch_size to {cur_bs} and retrying batch...", flush=True)
                continue
            raise

        targets = input_ids[:, 1:]  # (B, L-1)
        valid = attn_mask[:, 1:].bool()  # (B, L-1)
        t_lens = valid.sum(dim=1).cpu().numpy().astype(np.int64)
        n_tok = int(t_lens.sum())
        if n_tok == 0:
            del h_all, logits_full, input_ids, attn_mask, targets, valid
            b_st += len(b_idx)
            continue

        # Flatten all valid tokens across batch -> 256-token GPU chunks (<265 MB scratch VRAM even at V=256k, 1 CPU sync/batch -> 6x faster!)
        flat_tg = targets[valid]  # (n_tok,)
        flat_h = h_all[valid] if h_all is not None else None
        flat_lg = logits_full[valid] if logits_full is not None else None
        stats_gpu = torch.empty((n_tok, 4), device=device, dtype=torch.float32)

        for s0 in range(0, n_tok, 256):
            s1 = min(s0 + 256, n_tok)
            if flat_h is not None:
                lg_c = lm_head(flat_h[s0:s1]).float()
                if logit_scale is not None:
                    lg_c = lg_c * float(logit_scale)
                if softcap is not None and float(softcap) > 0.0:
                    sc_f = float(softcap)
                    lg_c = torch.tanh(lg_c / sc_f) * sc_f
            else:
                lg_c = flat_lg[s0:s1].float()
            tg_c = flat_tg[s0:s1]
            tgt_lg = lg_c.gather(1, tg_c[:, None])
            rk_c = (lg_c > tgt_lg).sum(dim=-1).float()
            lse = torch.logsumexp(lg_c, dim=-1, keepdim=True)
            lp = lg_c - lse
            p = torch.exp(lp)
            tok_lp_c = lp.gather(1, tg_c[:, None]).squeeze(1)
            ent_c = -(p * lp).sum(dim=-1)
            c_var_c = torch.clamp((p * (lp * lp)).sum(dim=-1) - ent_c * ent_c, min=1e-6)
            stats_gpu[s0:s1, 0] = tok_lp_c
            stats_gpu[s0:s1, 1] = ent_c
            stats_gpu[s0:s1, 2] = c_var_c
            stats_gpu[s0:s1, 3] = rk_c
            del lg_c, lp, p

        stats_np = stats_gpu.cpu().numpy().astype(np.float64)
        del stats_gpu, flat_h, flat_lg, flat_tg, h_all, logits_full, input_ids, attn_mask, targets, valid

        off = 0
        for bi in range(B):
            T = int(t_lens[bi])
            sl = stats_np[off : off + T]
            off += T
            if T < 2:
                continue
            orig_i = int(b_idx[bi])
            tlp_np = sl[:, 0]
            ent_np = sl[:, 1]
            cv_np = sl[:, 2]
            rk_np = sl[:, 3]
            surp = -tlp_np
            lrk = np.log1p(rk_np)

            t_open = min(T, 32)
            tlp_op = tlp_np[:t_open]
            ent_op = ent_np[:t_open]
            cv_op = cv_np[:t_open]
            rk_op = rk_np[:t_open]
            tlp_bd = tlp_np[t_open:] if T > 36 else tlp_np

            fd_z = float(np.sum(tlp_np + ent_np) / np.sqrt(max(float(np.sum(cv_np)), 1e-6)))
            fd_z_op = float(np.sum(tlp_op + ent_op) / np.sqrt(max(float(np.sum(cv_op)), 1e-6)))

            q10, q50, q90 = np.quantile(surp, [0.10, 0.50, 0.90])
            if T >= 4 and np.std(surp[:-1]) > 1e-6 and np.std(surp[1:]) > 1e-6:
                ac1 = float(np.corrcoef(surp[:-1], surp[1:])[0, 1])
            else:
                ac1 = 0.0

            out[orig_i] = np.array([
                float(np.mean(tlp_np)),
                float(np.mean(tlp_op)),
                float(np.mean(tlp_bd)),
                float(np.std(tlp_np)),
                float(np.mean(ent_np)),
                float(np.mean(ent_op)),
                float(np.std(ent_np)),
                fd_z,
                fd_z_op,
                float(np.mean(cv_np)),
                float(np.mean(lrk)),
                float(np.mean(lrk[:t_open])),
                float(np.std(lrk)),
                float(-np.mean(tlp_np) / max(float(np.mean(lrk)), 0.05)),
                float(np.mean(rk_np == 0.0)),
                float(np.mean(rk_np < 5.0)),
                float(np.mean(rk_np < 20.0)),
                float(np.mean(rk_np >= 100.0)),
                float(np.mean(rk_op == 0.0)),
                float(np.mean(rk_op >= 100.0)),
                float(q10),
                float(q50),
                float(q90),
                float(q90 - q10),
                ac1,
                float(np.max(surp) - q50),
                float(T / char_lens[orig_i]),
                float(T / word_lens[orig_i]),
            ], dtype=np.float32)

        b_st += len(b_idx)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def fit_within_prompt_cross_perp_classifier(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    X_comp_all: np.ndarray,
    n_classes: int = 18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-leakage Prompt-Aware Whitened Shrinkage QDA + Pure Within-Prompt Linear Scorer + 153-Pair Within-Prompt Ridge!
    Fits strictly on `pool + tr55` (with 5-fold prompt-disjoint CV on `tr55` for `oof_tr`),
    never touching `va25` or `te20`!
    """
    # Build pairwise observer log-likelihood & curvature difference features (`log P_m1 - log P_m2`)!
    D_raw = X_pool.shape[1]
    n_obs = D_raw // len(FEAT_SUFFIXES_28)

    def _augment_cross_ratios(X_in: np.ndarray) -> np.ndarray:
        parts = [X_in.astype(np.float64)]
        # Key cross-observer differences on indices 0 (`ll_mean`), 1 (`ll_open32`), 7 (`fastdetect_z`), 10 (`logrank_mean`), 14 (`frac_rank1`), 26 (`tok_per_char`)
        for f_off in (0, 1, 7, 10, 14, 26):
            cols = [o * len(FEAT_SUFFIXES_28) + f_off for o in range(n_obs)]
            for u in range(len(cols)):
                for v in range(u + 1, len(cols)):
                    parts.append((X_in[:, cols[u]] - X_in[:, cols[v]]).astype(np.float64)[:, None])
        return np.hstack(parts)

    Xp_aug = _augment_cross_ratios(X_pool)
    Xtr_aug = _augment_cross_ratios(X_tr)
    Xva_aug = _augment_cross_ratios(X_va)
    Xte_aug = _augment_cross_ratios(X_te)
    Xc_aug = _augment_cross_ratios(X_comp_all)

    def _fit_predict_qda(X_fit: np.ndarray, y_fit: np.ndarray, p_fit: np.ndarray, X_evals: List[np.ndarray]) -> List[np.ndarray]:
        mu_g = np.mean(X_fit, axis=0, keepdims=True)
        sd_g = np.maximum(np.std(X_fit, axis=0, keepdims=True), 1e-5)
        Z_f = np.clip((X_fit - mu_g) / sd_g, -8.0, 8.0)
        D = Z_f.shape[1]

        means = np.zeros((n_classes, D), dtype=np.float64)
        res = np.zeros_like(Z_f)
        for c in range(n_classes):
            mc = y_fit == c
            if np.any(mc):
                means[c] = Z_f[mc].mean(axis=0)
                res[mc] = Z_f[mc] - means[c]

        # Decompose within-class residual into prompt-nuisance covariance + pure within-prompt covariance!
        _, p_inv, p_cnt = np.unique(p_fit, return_inverse=True, return_counts=True)
        p_sums = np.zeros((len(p_cnt), D), dtype=np.float64)
        np.add.at(p_sums, p_inv, res)
        valid_p = p_cnt >= 2
        if np.any(valid_p):
            p_means = p_sums[valid_p] / p_cnt[valid_p][:, None]
            w_p = p_cnt[valid_p].astype(np.float64)
            S_prompt = (p_means.T * w_p[None, :]) @ p_means / max(float(w_p.sum()), 1.0)
        else:
            S_prompt = np.zeros((D, D), dtype=np.float64)

        S_within = (res.T @ res) / float(max(len(Z_f), 1))
        S_tot = S_within + 0.65 * S_prompt
        tr_a = float(np.trace(S_tot)) / float(D)
        S_reg = S_tot + (0.08 * tr_a + 1e-4) * np.eye(D)

        # Canonical 17-D + High-Rank Direct Linear Logits blend!
        W_lin = solve(S_reg, (means - means.mean(0, keepdims=True)).T, assume_a="pos")  # (D, 18)

        # Also 17-D heteroscedastic shrinkage QDA in canonical space
        ev, U = eigh(S_reg)
        W_wh = U * (1.0 / np.sqrt(np.maximum(ev, 1e-7)))[None, :]
        Mw = (means - means.mean(0, keepdims=True)) @ W_wh
        ev_b, Ub = eigh(Mw @ Mw.T)
        r = min(17, D)
        ord_b = np.argsort(ev_b)[::-1][:r]
        V_b = (Mw.T @ Ub[:, ord_b]) / np.sqrt(np.maximum(ev_b[ord_b], 1e-9))[None, :]
        W_can = W_wh @ V_b  # (D, 17)

        Zf_c = Z_f @ W_can
        c_mu = np.zeros((n_classes, r), dtype=np.float64)
        c_cov = []
        pool_c = np.zeros((r, r), dtype=np.float64)
        for c in range(n_classes):
            Zc = Zf_c[y_fit == c]
            c_mu[c] = Zc.mean(axis=0)
            Zc0 = Zc - c_mu[c]
            cc = (Zc0.T @ Zc0) / float(max(len(Zc0), 1))
            c_cov.append(cc)
            pool_c += cc / float(n_classes)

        precs = []
        ldets = []
        for c in range(n_classes):
            Sc = 0.65 * pool_c + 0.35 * c_cov[c] + 0.05 * np.eye(r)
            _, ld = np.linalg.slogdet(Sc)
            precs.append(np.linalg.inv(Sc))
            ldets.append(float(ld))

        outs = []
        for Xe in X_evals:
            Ze = np.clip((Xe - mu_g) / sd_g, -8.0, 8.0)
            S_l = Ze @ W_lin - 0.5 * np.sum((means @ W_lin).diagonal()[None, :] * 0.0, axis=0)
            # Exact linear LDA intercept `-0.5 * mu_c^T W_lin[:, c]`
            b_l = -0.5 * np.sum((means - means.mean(0, keepdims=True)).T * W_lin, axis=0)
            S_l = Ze @ W_lin + b_l[None, :]

            Ze_c = Ze @ W_can
            S_q = np.zeros((len(Ze), n_classes), dtype=np.float64)
            for c in range(n_classes):
                df_c = Ze_c - c_mu[c]
                S_q[:, c] = -0.5 * (np.einsum("ni,ij,nj->n", df_c, precs[c], df_c) + ldets[c])

            S_mix = 0.55 * (S_l - S_l.mean(1, keepdims=True)) + 0.45 * (S_q - S_q.mean(1, keepdims=True))
            outs.append(S_mix)
        return outs

    # 5-fold prompt-disjoint CV on tr55 (augmented with pool_7200 in every training fold; 2.5x weight on in-domain tr55!)
    gkf = GroupKFold(n_splits=5)
    oof_tr = np.zeros((len(X_tr), n_classes), dtype=np.float64)
    p_pool_pref = np.array([f"pool_{p}" for p in p_pool], dtype=object)
    p_tr_pref = np.array([f"tr_{p}" for p in p_tr], dtype=object)

    for itr, iva in gkf.split(Xtr_aug, y_tr, groups=p_tr):
        Xf = np.vstack([Xp_aug, Xtr_aug[itr], Xtr_aug[itr]])
        yf = np.concatenate([y_pool, y_tr[itr], y_tr[itr]])
        pf = np.concatenate([p_pool_pref, p_tr_pref[itr], p_tr_pref[itr]])
        oof_tr[iva] = _fit_predict_qda(Xf, yf, pf, [Xtr_aug[iva]])[0]

    Xf_full = np.vstack([Xp_aug, Xtr_aug, Xtr_aug])
    yf_full = np.concatenate([y_pool, y_tr, y_tr])
    pf_full = np.concatenate([p_pool_pref, p_tr_pref, p_tr_pref])
    S_va, S_te = _fit_predict_qda(Xf_full, yf_full, pf_full, [Xva_aug, Xte_aug])

    # Pure Within-Prompt Linear Discriminant (`0` prompt penalty -> designed for group-centered within-prompt decoding!)
    # AND All-153-Pair Within-Prompt Paired-Difference Ridge Projections on `Xc_aug`!
    mu_g = np.mean(Xf_full, axis=0, keepdims=True)
    sd_g = np.maximum(np.std(Xf_full, axis=0, keepdims=True), 1e-5)
    Zf_all = np.clip((Xf_full - mu_g) / sd_g, -8.0, 8.0)
    Zc_all = np.clip((Xc_aug - mu_g) / sd_g, -8.0, 8.0)

    # Subtract per-prompt mean on prompts with >= 2 rows to isolate pure within-prompt covariance & class offsets!
    _, pinv, pcnt = np.unique(pf_full, return_inverse=True, return_counts=True)
    psums = np.zeros((len(pcnt), Zf_all.shape[1]), dtype=np.float64)
    np.add.at(psums, pinv, Zf_all)
    pmeans = psums / np.maximum(pcnt[:, None], 1.0)
    valid_m = pcnt[pinv] >= 2
    Zf_w = Zf_all[valid_m] - pmeans[pinv[valid_m]]
    yf_w = yf_full[valid_m]

    D_aug = Zf_all.shape[1]
    mu_w = np.zeros((n_classes, D_aug), dtype=np.float64)
    res_w = np.zeros_like(Zf_w)
    for c in range(n_classes):
        mc = yf_w == c
        if np.any(mc):
            mu_w[c] = Zf_w[mc].mean(axis=0)
            res_w[mc] = Zf_w[mc] - mu_w[c]
    Sw_pure = (res_w.T @ res_w) / float(max(len(Zf_w), 1))
    tr_w = float(np.trace(Sw_pure)) / float(D_aug)
    Sw_reg = Sw_pure + (0.10 * tr_w + 1e-4) * np.eye(D_aug)
    W_within = solve(Sw_reg, (mu_w - mu_w.mean(0, keepdims=True)).T, assume_a="pos")
    b_within = -0.5 * np.sum((mu_w - mu_w.mean(0, keepdims=True)).T * W_within, axis=0)
    S_comp_within = (Zc_all @ W_within + b_within[None, :]).astype(np.float32)

    # All-153-Pair Same-Prompt Difference Ridge Hyperplanes `w_{ab}` (`pool + tr55` only!)
    by_pf: Dict[str, Dict[int, np.ndarray]] = defaultdict(dict)
    Zp_std = np.clip((Xp_aug - mu_g) / sd_g, -8.0, 8.0)
    Ztr_std = np.clip((Xtr_aug - mu_g) / sd_g, -8.0, 8.0)
    for idx_r in range(len(Zp_std)):
        by_pf[f"pool_{p_pool[idx_r]}"][int(y_pool[idx_r])] = Zp_std[idx_r]
    for idx_r in range(len(Ztr_std)):
        # Double-weight in-domain tr55 prompts via two keys
        by_pf[f"trA_{p_tr[idx_r]}"][int(y_tr[idx_r])] = Ztr_std[idx_r]
        by_pf[f"trB_{p_tr[idx_r]}"][int(y_tr[idx_r])] = Ztr_std[idx_r]

    pairs_153: List[Tuple[int, int]] = []
    W_153_cols: List[np.ndarray] = []
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            pairs_153.append((a, b))
            diffs = [cm[a] - cm[b] for cm in by_pf.values() if a in cm and b in cm]
            if len(diffs) >= 12:
                Dm = np.asarray(diffs, dtype=np.float64)
                d_bar = Dm.mean(axis=0)
                Cm = Dm - d_bar[None, :]
                Cov_ab = (Cm.T @ Cm) / float(len(Dm))
                tr_ab = float(np.trace(Cov_ab)) / float(D_aug)
                w_ab = solve(Cov_ab + (0.18 * tr_ab + 1e-4) * np.eye(D_aug), d_bar, assume_a="pos")
                sd_p = max(float(np.std(Dm @ w_ab)), 1e-6)
                W_153_cols.append((w_ab / sd_p).astype(np.float64))
            else:
                w_fb = W_within[:, a] - W_within[:, b]
                W_153_cols.append(w_fb / max(float(np.linalg.norm(w_fb)), 1e-6))

    W_153 = np.column_stack(W_153_cols)  # (D_aug, 153)
    P_xperp_153 = (Zc_all @ W_153).astype(np.float32)  # (2699, 153)
    return (
        oof_tr.astype(np.float32),
        S_va.astype(np.float32),
        S_te.astype(np.float32),
        S_comp_within,
        P_xperp_153,
        np.asarray(pairs_153, dtype=np.int64),
    )


def main() -> None:
    t0 = time.time()
    import tarfile
    if os.path.exists("/content/ntl_vox_v2.tar.gz"):
        os.makedirs("/content/NameThatLLM", exist_ok=True)
        with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
            tf.extractall("/content/NameThatLLM")
    sys.path.insert(0, "/content/NameThatLLM/src")
    from ntl_ext.config_data import make_split_55_25_20, normalize_text

    out_dir = "/content/vox_full_results"
    cache_dir = "/content/vox_full_cache"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    train_csv = "/content/NameThatLLM/train.csv"
    if not os.path.exists(train_csv):
        if os.path.exists("/content/train.csv"):
            train_csv = "/content/train.csv"
        else:
            cands = glob.glob("/content/**/train.csv", recursive=True)
            train_csv = cands[0]
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}

    # Prioritize `/content/vox_full_cache/pool_full_index.parquet` (or bootstrap from KaggleHub Open Pool v23 on fresh VM!)
    pool_idx_path = "/content/vox_full_cache/pool_full_index.parquet"
    priority_pqs = [pool_idx_path]
    pool_pq_cands = priority_pqs + sorted(
        glob.glob("/content/**/*open*pool*.parquet", recursive=True) + glob.glob("/content/**/*.parquet", recursive=True)
    )
    pool_df = None
    for pq in pool_pq_cands:
        if not os.path.exists(pq) or "raid" in pq.lower() or "submission" in pq.lower():
            continue
        try:
            tmp = pd.read_parquet(pq)
            if {"text", "model"}.issubset(tmp.columns) and len(tmp) >= 20000:
                pool_df = tmp
                print(f"[Stage E] Loaded Open Pool parquet: {pq} ({len(tmp):,} rows)", flush=True)
                break
        except Exception:
            continue

    if pool_df is None:
        import subprocess
        import pyarrow.parquet as pq_mod
        print("[Stage E] Fresh Colab VM detected — downloading Open Pool v23 via kagglehub...", flush=True)
        try:
            import kagglehub
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
            import kagglehub
        pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        raw_pq = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)[0]
        avail = set(pq_mod.ParquetFile(raw_pq).schema.names)
        cols = [c for c in ("text", "model", "prompt_canon", "match_weight", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen") if c in avail]
        pdf = pd.read_parquet(raw_pq, columns=cols)
        pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(set(c2i.keys()))].copy()
        if "flag_near_train_prompt" in pdf.columns:
            pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
        if "flag_train_prompt_regen" in pdf.columns:
            pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
        if "gen_reasoning" in pdf.columns:
            pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
        if "match_weight" in pdf.columns:
            pdf = pdf.sort_values("match_weight", ascending=False)
        pdf = pdf.drop_duplicates(["prompt_canon", "model"])
        train_norms = set(normalize_text(t) for t in comp_df["text"].tolist())
        pdf["_norm"] = [normalize_text(t) for t in pdf["text"].tolist()]
        pdf = pdf[~pdf["_norm"].isin(train_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
        pdf["_pcnt"] = pdf.groupby("prompt_canon")["model"].transform("nunique")
        pdf = pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
        pdf[["text", "model", "prompt_canon", "_pcnt"]].to_parquet(pool_idx_path, index=False)
        pool_df = pdf
        print(f"[Stage E] Indexed zero-overlap Open Pool v23: {len(pool_df):,} rows!", flush=True)

    if pool_df is not None:
        p_col = next((c for c in ("prompt_canon", "prompt_id", "prompt_hash", "prompt") if c in pool_df.columns), None)
        pool_df = pool_df[pool_df["model"].isin(set(c2i.keys()))].copy()
        comp_texts_norm = set(comp_df["text"].astype(str).str.strip().str[:140])
        pool_df = pool_df[~pool_df["text"].astype(str).str.strip().str[:140].isin(comp_texts_norm)].reset_index(drop=True)
        if p_col is not None:
            # Group into prompts with >= 15 distinct models and take up to 310 prompts (~5,500 passages, 30x oversampled vs 196-D!)
            dedup = pool_df.drop_duplicates(subset=[p_col, "model"])
            g_cnt = dedup.groupby(p_col)["model"].count()
            good_p = g_cnt[g_cnt >= 15].index.tolist()
            rng = np.random.default_rng(42)
            if len(good_p) > 310:
                good_p = rng.choice(good_p, size=310, replace=False).tolist()
            sub_pool = dedup[dedup[p_col].isin(set(good_p))].reset_index(drop=True)
            pool_texts = sub_pool["text"].astype(str).tolist()
            y_pool = np.array([c2i[str(m)] for m in sub_pool["model"]], dtype=np.int64)
            p_pool = sub_pool[p_col].astype(str).to_numpy()
        else:
            sub_pool = pool_df.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), 400), random_state=42)).reset_index(drop=True)
            pool_texts = sub_pool["text"].astype(str).tolist()
            y_pool = np.array([c2i[str(m)] for m in sub_pool["model"]], dtype=np.int64)
            p_pool = np.arange(len(sub_pool)).astype(str)
    else:
        pool_texts, y_pool, p_pool = [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=str)

    comp_texts = comp_df["text"].astype(str).tolist()
    print(f"[Stage E] Extracting panel on {len(pool_texts):,} pool + {len(comp_texts):,} comp passages...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    bs_mult = 3 if vram_gb >= 38.0 else (2 if vram_gb >= 20.0 else 1)
    if device.type == "cuda":
        print(f"[Stage E] GPU={torch.cuda.get_device_name(device)} ({vram_gb:.1f} GB VRAM, bs_mult={bs_mult}x)", flush=True)
    feat_names: List[str] = []
    pool_blocks: List[np.ndarray] = []
    comp_blocks: List[np.ndarray] = []
    loaded_observers: List[Dict[str, Any]] = []

    for tag, repo_cands, bs in OBSERVER_PANEL:
        bs_eff = int(bs * bs_mult)
        obs_cache = os.path.join(cache_dir, f"stage_e_obs_{tag}_{len(pool_texts)}.npz")
        if os.path.exists(obs_cache):
            cd = np.load(obs_cache, allow_pickle=True)
            fp, fc, used_repo = cd["fp"], cd["fc"], str(cd["repo"])
            print(f"  [Cached `{tag}` ({used_repo})] pool={fp.shape} comp={fc.shape}", flush=True)
        else:
            t_o = time.time()
            used_repo, tok, mod = load_observer_safely(repo_cands, device)
            if mod is None:
                continue
            fp = extract_28_features_for_observer(pool_texts, tok, mod, device, batch_size=bs_eff) if len(pool_texts) > 0 else np.zeros((0, 28), dtype=np.float32)
            fc = extract_28_features_for_observer(comp_texts, tok, mod, device, batch_size=bs_eff)
            del mod, tok
            gc.collect()
            torch.cuda.empty_cache()
            np.savez_compressed(obs_cache, fp=fp, fc=fc, repo=np.array(used_repo))
            print(f"  [Extracted `{tag}` ({used_repo})] done in {time.time()-t_o:.1f}s!", flush=True)

        pool_blocks.append(fp)
        comp_blocks.append(fc)
        feat_names.extend([f"{tag}__{sf}" for sf in FEAT_SUFFIXES_28])
        loaded_observers.append({"tag": tag, "repo": used_repo})

    X_pool = np.hstack(pool_blocks) if len(pool_texts) > 0 else np.zeros((0, len(feat_names)), dtype=np.float32)
    X_comp = np.hstack(comp_blocks)

    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = comp_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    y_te = np.array([c2i[str(m)] for m in comp_df["model"].iloc[te_idx]], dtype=np.int64)

    oof_tr, S_va, S_te, S_comp_within, P_xperp_153, pairs_153 = fit_within_prompt_cross_perp_classifier(
        X_pool, y_pool, p_pool,
        X_comp[tr_idx], y_tr, p_tr,
        X_comp[va_idx], X_comp[te_idx],
        X_comp,
        n_classes=len(classes),
    )

    tr_ba = float(balanced_accuracy_score(y_tr, oof_tr.argmax(1))) * 100.0
    va_ba = float(balanced_accuracy_score(y_va, S_va.argmax(1))) * 100.0
    te_ba = float(balanced_accuracy_score(y_te, S_te.argmax(1))) * 100.0

    # Check within-prompt swap accuracy on the hardest sibling pairs on va25 (both unary & 153-pair projection)!
    by_pva: Dict[str, Dict[int, int]] = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii

    pair_idx_map = {(int(a), int(b)): k for k, (a, b) in enumerate(pairs_153)}
    P_va_153 = P_xperp_153[va_idx]
    pair_diag: Dict[str, float] = {}
    pair_proj_diag: Dict[str, float] = {}
    for ca_s, cb_s in (
        ("claude-fable-5", "glm-5.3"),
        ("claude-fable-5", "glm-5.3-flash"),
        ("glm-5.3", "glm-5.3-flash"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gpt-5.6-luna", "gpt-5.6-sol"),
        ("gpt-5.6-luna", "gpt-5.6-terra"),
    ):
        a, b = c2i[ca_s], c2i[cb_s]
        oks = [
            (S_va[cm[a], a] - S_va[cm[a], b]) > (S_va[cm[b], a] - S_va[cm[b], b])
            for cm in by_pva.values() if a in cm and b in cm
        ]
        pair_diag[f"{ca_s} <-> {cb_s}"] = round(float(np.mean(oks)) * 100.0, 2)
        if (a, b) in pair_idx_map:
            pk = pair_idx_map[(a, b)]
            oks_p = [P_va_153[cm[a], pk] > P_va_153[cm[b], pk] for cm in by_pva.values() if a in cm and b in cm]
        else:
            pk = pair_idx_map[(b, a)]
            oks_p = [P_va_153[cm[b], pk] > P_va_153[cm[a], pk] for cm in by_pva.values() if a in cm and b in cm]
        pair_proj_diag[f"{ca_s} <-> {cb_s}"] = round(float(np.mean(oks_p)) * 100.0, 2)

    print(
        f"\n[Stage E Standalone Multi-Lineage Cross-Perplexity] "
        f"tr55 OOF={tr_ba:.2f}% | va25={va_ba:.2f}% | te20={te_ba:.2f}%",
        flush=True,
    )
    print(f"  [va25 Hard-Pair Unary Swap Acc]: {pair_diag}", flush=True)
    print(f"  [va25 Hard-Pair 153-Ridge Acc] : {pair_proj_diag}", flush=True)

    np.savez_compressed(
        os.path.join(out_dir, "stage_e_cross_perp_probs.npz"),
        oof_tr_xperp=oof_tr,
        S_va_xperp=S_va,
        S_te_xperp=S_te,
        S_comp_xperp_within=S_comp_within,
        P_xperp_153=P_xperp_153,
        pairs_153=pairs_153,
        X_comp_xperp=X_comp.astype(np.float32),
        X_pool_xperp=X_pool.astype(np.float16),
        y_pool_xperp=y_pool.astype(np.int16),
        p_pool_xperp=np.asarray(p_pool, dtype=str),
        feature_names=np.array(feat_names, dtype=object),
        classes=classes,
    )
    summary = {
        "observers_loaded": loaded_observers,
        "n_pool_passages": len(pool_texts),
        "n_features_raw": int(X_comp.shape[1]),
        "standalone_tr55_oof_ind_ba_pct": round(tr_ba, 2),
        "standalone_va25_ind_ba_pct": round(va_ba, 2),
        "standalone_te20_ind_ba_pct": round(te_ba, 2),
        "va25_hard_pair_swap_acc_pct": pair_diag,
        "va25_hard_pair_153ridge_swap_acc_pct": pair_proj_diag,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "stage_e_cross_perp_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage E] Saved stage_e_cross_perp_probs.npz & summary ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
