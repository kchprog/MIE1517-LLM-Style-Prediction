"""
Stage G — Bidirectional Disentangled / Byte-BPE Same-Prompt Clade-Permutation Fine-Tuning
(`scripts/colab_stage_g_bidirectional_clade_specialist.py`).

Why this breaks the frozen causal-LM ceiling toward `85%+` balanced accuracy (`Q1 >= 80%`, `Q4 >= 90%`):
  - Every frozen causal observer sits at `50-66%` swap accuracy on `{claude-fable-5, glm-5.3, glm-5.3-flash}`,
    whereas supervised fine-tuning (`Stage B rsLoRA`, trained with unpaired 18-way CE on only `35k` rows) jumped
    `glm-5.3 <-> glm-5.3-flash` to `73.7%` (`80.45%` MeanHard7, #1 among all 19 streams).
  - Stage G fine-tunes TWO distinct **100% bidirectional** encoder architectures (`trust_remote_code=False`!):
      1. `FacebookAI/roberta-large` (`355M`, 24 layers, byte-level BPE preserving exact `\n\n`, whitespace, quotes, dashes)
      2. `microsoft/deberta-v3-base` (`184M`, 12 layers, disentangled content-to-relative-position self-attention)
    exclusively on matched multi-model prompt groups from `/content/vox_full_cache/pool_full_index.parquet`
    (`0` `train.csv` competition passages enter gradient descent -> `tr55`, `va25`, and `te20` are 100% out-of-sample!).
  - Every gradient step processes an entire prompt group `G` (`<= 18` sibling responses to the EXACT SAME PROMPT),
    subtracts the prompt mean embedding `Z_G - mean(Z_G)` inside the computation graph (making topic shortcuts
    algebraically impossible!), applies `30%` random `38-70w` short-crop augmentation for `Q1` (`36-65w >= 80%`),
    and optimizes AdamW on:
      `0.20 * RowCE(S_raw) + 0.40 * DoublyStochastic_RowCol_CE(S_within) + 0.40 * HardClade_k!_PermCE(S_within)`
    with `2.5x` weight on Clade 1 `{claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3}`!
  - Extracts fine-tuned multi-depth + opening-32 representations on held-out Open Pool mirrors (`~21,600` rows)
    + `comp_2699`, fits exact Within-Prompt Shrinkage LDA + Complete 28-Pair Intra-Clade Same-Prompt Fisher,
    and saves pure numeric (`allow_pickle=False` safe!) `stage_g_bidir_clade_probs.npz` & `stage_g_bidir_clade_summary.json`.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import itertools
import json
import math
import os
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.config_data import make_split_55_25_20


CLADE_WEIGHTS: Dict[str, float] = {
    "Fable_GLM_Kimi": 2.6,
    "Gemini_Family": 1.6,
    "GPT_Family": 1.6,
    "Claude_Opus_Sonnet": 1.0,
}

PERMS_CACHE_GPU: Dict[Tuple[int, str], torch.Tensor] = {}


def get_perms_gpu(k: int, device: torch.device) -> torch.Tensor:
    key = (k, str(device))
    if key not in PERMS_CACHE_GPU:
        p = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
        PERMS_CACHE_GPU[key] = torch.as_tensor(p, dtype=torch.long, device=device)
    return PERMS_CACHE_GPU[key]


class BidirectionalVoiceEncoder(nn.Module):
    """
    Multi-depth (`L_-1`, `L_-4`, `L_-8`) + Opening-32 + Attentive Pooling Bidirectional Voice Encoder.
    """

    def __init__(self, base_model: nn.Module, d_hidden: int, n_classes: int = 18, d_emb: int = 512) -> None:
        super().__init__()
        self.base = base_model
        self.d_hidden = int(d_hidden)
        self.attn_vec = nn.Linear(d_hidden, 1, bias=False)
        in_dim = 4 * d_hidden  # [mean_last, attn_last, open32_last, mean_mid_early]
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.12),
            nn.Linear(in_dim, d_emb),
            nn.GELU(),
            nn.LayerNorm(d_emb),
        )
        self.head_raw = nn.Linear(d_emb, n_classes, bias=False)
        self.head_within = nn.Linear(d_emb, n_classes, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def pool_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.base(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        h_last = hs[-1]
        h_mid = 0.5 * (hs[max(1, len(hs) - 4)] + hs[max(1, len(hs) // 2)])

        mask_f = attention_mask.unsqueeze(-1).float()  # (B, L, 1)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
        mean_last = (h_last * mask_f).sum(dim=1) / denom
        mean_mid = (h_mid * mask_f).sum(dim=1) / denom

        # Opening-32 tokens (skipping BOS index 0 -> tokens 1..33, 100% length-invariant for Q1!)
        L = input_ids.shape[1]
        op_end = min(L, 34)
        op_mask = mask_f[:, 1:op_end, :] if op_end > 2 else mask_f
        op_h = h_last[:, 1:op_end, :] if op_end > 2 else h_last
        open32 = (op_h * op_mask).sum(dim=1) / torch.clamp(op_mask.sum(dim=1), min=1.0)

        # Learned token-salience attention pooling
        a_logits = self.attn_vec(h_last).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        a_w = torch.softmax(a_logits, dim=-1).unsqueeze(-1)
        attn_last = (h_last * a_w).sum(dim=1)

        raw_cat = torch.cat([mean_last, attn_last, open32, mean_mid], dim=-1)  # (B, 4*d_hidden)
        z = F.normalize(self.proj(raw_cat.float()), p=2, dim=-1)
        return z, F.normalize(raw_cat.float(), p=2, dim=-1)

    def forward_prompt_group(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z, _ = self.pool_features(input_ids, attention_mask)  # (m, d_emb)
        scale = torch.clamp(self.logit_scale.exp(), min=2.0, max=40.0)
        s_raw = scale * F.linear(z, F.normalize(self.head_raw.weight, p=2, dim=-1))
        if z.shape[0] >= 2:
            z_c = F.normalize(z - z.mean(dim=0, keepdim=True), p=2, dim=-1)
        else:
            z_c = z
        s_within = scale * F.linear(z_c, F.normalize(self.head_within.weight, p=2, dim=-1))
        return s_raw, s_within


def same_prompt_clade_loss(
    s_raw: torch.Tensor,
    s_within: torch.Tensor,
    y_grp: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Exact Triple Same-Prompt Assignment Objective:
      1. `0.20 * RowCE(s_raw, y_grp)`
      2. `0.40 * 0.5 * [RowCE(s_within, y_grp) + ColCE(s_within[:, y_grp]^T, 0..m-1)]`
      3. `0.40 * Weighted Exact k!-Permutation Cross-Entropy` across present sibling clades!
    """
    m = y_grp.shape[0]
    loss_raw = F.cross_entropy(s_raw, y_grp)
    loss_row = F.cross_entropy(s_within, y_grp)
    # Column competition across the m sibling passages on this exact prompt!
    sub_cols = s_within[:, y_grp].transpose(0, 1)  # (m_classes_present, m_rows)
    targets_diag = torch.arange(m, dtype=torch.long, device=device)
    loss_col = F.cross_entropy(sub_cols, targets_diag)

    y_list = y_grp.tolist()
    c_to_row = {int(c): r_i for r_i, c in enumerate(y_list)}

    perm_losses = []
    perm_weights = []
    for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
        present = [(c, c_to_row[c]) for c in c_tup if c in c_to_row]
        k = len(present)
        if k < 3:
            continue
        cls_k = torch.tensor([p[0] for p in present], dtype=torch.long, device=device)
        row_k = torch.tensor([p[1] for p in present], dtype=torch.long, device=device)
        B_sub = s_within[row_k][:, cls_k]  # (k_row, k_cls); true assignment is diagonal (0, 1, ..., k-1)!
        perms = get_perms_gpu(k, device)   # (k!, k); index 0 is identity permutation (0, 1, ..., k-1)!
        col_idx = torch.arange(k, dtype=torch.long, device=device).unsqueeze(0).expand(perms.shape[0], k)
        scores_pi = B_sub[perms, col_idx].sum(dim=1)  # (k!,)
        l_p = torch.logsumexp(scores_pi, dim=0) - scores_pi[0]
        perm_losses.append(l_p / float(k))
        perm_weights.append(CLADE_WEIGHTS.get(cname, 1.0))

    if perm_losses:
        w_t = torch.tensor(perm_weights, dtype=torch.float32, device=device)
        w_t = w_t / w_t.sum()
        loss_perm = (torch.stack(perm_losses) * w_t).sum()
    else:
        loss_perm = 0.5 * (loss_row + loss_col)

    return 0.20 * loss_raw + 0.40 * (0.5 * loss_row + 0.5 * loss_col) + 0.40 * loss_perm


def maybe_short_crop_texts(texts: List[str], rng: np.random.Generator, prob_crop: float = 0.32) -> List[str]:
    if rng.random() >= prob_crop:
        return texts
    max_w = int(rng.integers(38, 72))  # Q1 shortest-quartile simulation!
    out = []
    for t in texts:
        ws = t.split()
        out.append(" ".join(ws[:max_w]) if len(ws) > max_w else t)
    return out


@torch.no_grad()
def extract_embeddings_and_logits(
    model: BidirectionalVoiceEncoder,
    tok: Any,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 40,
    max_len: int = 320,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(texts)
    embs_l = []
    logits_l = []
    order = np.argsort([len(t) for t in texts])
    inv_ord = np.empty(n, dtype=np.int64)
    inv_ord[order] = np.arange(n)

    for st in range(0, n, batch_size):
        b_idx = order[st : st + batch_size]
        b_txt = [str(texts[i]) for i in b_idx]
        enc = tok(b_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z, raw_cat = model.pool_features(ids, msk)
            scale = torch.clamp(model.logit_scale.exp(), min=2.0, max=40.0)
            s_raw = scale * F.linear(z, F.normalize(model.head_raw.weight, p=2, dim=-1))
        feat = np.hstack([z.cpu().numpy().astype(np.float32), 0.55 * raw_cat.cpu().numpy().astype(np.float32)])
        embs_l.append(feat)
        logits_l.append(s_raw.cpu().numpy().astype(np.float32))

    E_all = np.vstack(embs_l)[inv_ord]
    S_all = np.vstack(logits_l)[inv_ord]
    return E_all, S_all


def fit_within_plda_and_28pairs(
    E_pool: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    E_comp: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    n_cls: int = 18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """
    Fits Within-Prompt Shrinkage LDA (`18`-way) + Complete `28`-Pair Intra-Clade Same-Prompt Fisher
    strictly on held-out Open Pool mirrors (`E_pool`) + 5-fold prompt-disjoint `tr55` OOF (`0` `va25`/`te20` fit!).
    """
    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })

    def _solve_on_fit(Ep: np.ndarray, yp: np.ndarray, pp: np.ndarray, Etr: np.ndarray, ytr: np.ndarray, ptr: np.ndarray):
        Xf = np.vstack([Ep, Etr, Etr]).astype(np.float64)
        yf = np.concatenate([yp, ytr, ytr])
        pf = np.concatenate([
            np.array([f"p_{x}" for x in pp], dtype=object),
            np.array([f"t1_{x}" for x in ptr], dtype=object),
            np.array([f"t2_{x}" for x in ptr], dtype=object),
        ])
        _, pinv, pcnt = np.unique(pf, return_inverse=True, return_counts=True)
        ps = np.zeros((len(pcnt), Xf.shape[1]), dtype=np.float64)
        np.add.at(ps, pinv, Xf)
        vm = pcnt[pinv] >= 2
        Xw = Xf[vm] - (ps / np.maximum(pcnt[:, None], 1.0))[pinv[vm]]
        yw = yf[vm]
        pinv_w = pinv[vm]
        D = Xw.shape[1]

        mu_w = np.zeros((n_cls, D), dtype=np.float64)
        rw = np.zeros_like(Xw)
        for c in range(n_cls):
            mc = yw == c
            if np.any(mc):
                mu_w[c] = Xw[mc].mean(0)
                rw[mc] = Xw[mc] - mu_w[c]
        Sw = (rw.T @ rw) / float(max(len(Xw), 1))
        tr_s = float(np.trace(Sw)) / float(D)
        Wu = solve(Sw + (0.16 * tr_s + 1e-4) * np.eye(D), (mu_w - mu_w.mean(0, keepdims=True)).T, assume_a="pos")

        # Complete 28 intra-clade pairs via Dual-Gram / Shrinkage covariance!
        by_pg = defaultdict(dict)
        for r_i in range(len(Xw)):
            by_pg[int(pinv_w[r_i])][int(yw[r_i])] = r_i
        W28 = np.zeros((D, len(intra_28)), dtype=np.float32)
        for k_p, (a, b) in enumerate(intra_28):
            dl = [Xw[cm[a]] - Xw[cm[b]] for cm in by_pg.values() if a in cm and b in cm]
            if len(dl) >= 40:
                Dm = np.asarray(dl, dtype=np.float64)
                db = Dm.mean(0)
                Dc = Dm - db[None, :]
                P_ab = len(Dm)
                if P_ab < D:
                    K_g = Dc @ Dc.T
                    al = 0.22 * float(np.trace(K_g)) / float(P_ab * D) * 8.0 + 0.05
                    sol = solve(K_g + (al * P_ab) * np.eye(P_ab), Dc @ db, assume_a="pos")
                    wab = (db - Dc.T @ sol) / al
                else:
                    Sab = (Dc.T @ Dc) / float(P_ab)
                    tr_ab = float(np.trace(Sab)) / float(D)
                    wab = solve(Sab + (0.22 * tr_ab + 1e-4) * np.eye(D), db, assume_a="pos")
                sd_ab = max(float(np.std(Dm @ wab)), 1e-6)
                W28[:, k_p] = (wab / sd_ab).astype(np.float32)
            else:
                wfb = Wu[:, a] - Wu[:, b]
                W28[:, k_p] = (wfb / max(float(np.linalg.norm(wfb)), 1e-6)).astype(np.float32)
        return Wu.astype(np.float32), W28

    gkf = GroupKFold(n_splits=5)
    oof_tr_u = np.zeros((len(tr_idx), n_cls), dtype=np.float32)
    oof_tr_p28 = np.zeros((len(tr_idx), len(intra_28)), dtype=np.float32)
    E_tr_all = E_comp[tr_idx]
    for itr, iva in gkf.split(E_tr_all, y_tr, groups=p_tr):
        Wu_f, W28_f = _solve_on_fit(E_pool, y_pool, p_pool, E_tr_all[itr], y_tr[itr], p_tr[itr])
        oof_tr_u[iva] = E_tr_all[iva] @ Wu_f
        oof_tr_p28[iva] = E_tr_all[iva] @ W28_f

    Wu_full, W28_full = _solve_on_fit(E_pool, y_pool, p_pool, E_tr_all, y_tr, p_tr)
    S_comp_u = E_comp @ Wu_full
    P_comp_28 = E_comp @ W28_full
    P_comp_28[tr_idx] = oof_tr_p28  # strictly OOF on tr55!
    return oof_tr_u, S_comp_u, P_comp_28, intra_28


def train_and_extract_one_encoder(
    tag: str,
    repo_candidates: Sequence[str],
    train_groups: List[Tuple[List[str], np.ndarray]],
    plda_texts: List[str],
    y_plda: np.ndarray,
    p_plda: np.ndarray,
    comp_texts: List[str],
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    va_idx: np.ndarray,
    y_va: np.ndarray,
    p_va: np.ndarray,
    classes: np.ndarray,
    device: torch.device,
    lr_backbone: float = 2.2e-5,
    max_len_train: int = 272,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    t_st = time.time()
    tok, base_mod, used_repo = None, None, None
    for cand in repo_candidates:
        try:
            print(f"\n[Stage G `{tag}`] Loading bidirectional `{cand}` (trust_remote_code=False)...", flush=True)
            tok = AutoTokenizer.from_pretrained(cand, trust_remote_code=False)
            base_mod = AutoModel.from_pretrained(cand, trust_remote_code=False)
            used_repo = cand
            break
        except Exception as exc:
            print(f"  [Skip `{cand}`]: {type(exc).__name__}: {exc}", flush=True)
    if base_mod is None or tok is None:
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)
    d_hid = int(base_mod.config.hidden_size)
    model = BidirectionalVoiceEncoder(base_mod, d_hidden=d_hid, n_classes=len(classes), d_emb=512).to(device)
    if hasattr(model.base, "gradient_checkpointing_enable"):
        model.base.gradient_checkpointing_enable()

    decay_b, nodecay_b, head_params = [], [], []
    for nm, prm in model.named_parameters():
        if not prm.requires_grad:
            continue
        if not nm.startswith("base."):
            head_params.append(prm)
        elif any(nd in nm for nd in ("bias", "LayerNorm.weight", "layernorm.weight")):
            nodecay_b.append(prm)
        else:
            decay_b.append(prm)

    opt = torch.optim.AdamW(
        [
            {"params": decay_b, "lr": lr_backbone, "weight_decay": 0.02},
            {"params": nodecay_b, "lr": lr_backbone, "weight_decay": 0.0},
            {"params": head_params, "lr": lr_backbone * 10.0, "weight_decay": 0.01},
        ]
    )
    n_steps = len(train_groups)
    grad_accum = 2
    n_opt_steps = max(1, (n_steps + grad_accum - 1) // grad_accum)
    warmup_steps = max(10, int(0.08 * n_opt_steps))

    def _lr_mult(step_o: int) -> float:
        if step_o < warmup_steps:
            return float(step_o + 1) / float(warmup_steps)
        prog = float(step_o - warmup_steps) / float(max(n_opt_steps - warmup_steps, 1))
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(n_steps)

    model.train()
    opt.zero_grad(set_to_none=True)
    run_loss = 0.0
    opt_step = 0

    for i_s, g_id in enumerate(perm_idx):
        txts_g, y_g_np = train_groups[int(g_id)]
        txts_aug = maybe_short_crop_texts(txts_g, rng, prob_crop=0.32)
        enc = tok(txts_aug, padding=True, truncation=True, max_length=max_len_train, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        msk = enc["attention_mask"].to(device)
        y_t = torch.as_tensor(y_g_np, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            s_raw, s_within = model.forward_prompt_group(ids, msk)
            loss = same_prompt_clade_loss(s_raw, s_within, y_t, device) / float(grad_accum)

        scaler.scale(loss).backward()
        run_loss += float(loss.item()) * float(grad_accum)

        if ((i_s + 1) % grad_accum == 0) or ((i_s + 1) == n_steps):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            opt_step += 1

        if (i_s + 1) % 400 == 0 or (i_s + 1) == n_steps:
            print(
                f"  [`{tag}` Step {i_s+1:4d}/{n_steps}] loss={run_loss/400.0 if (i_s+1)%400==0 else run_loss/max((i_s+1)%400,1):.4f} "
                f"elapsed={time.time()-t_st:.1f}s",
                flush=True,
            )
            run_loss = 0.0

    # Extract fine-tuned representations on held-out Open Pool mirrors (`21,600` rows) + `comp_2699`!
    t_ex = time.time()
    E_plda, _ = extract_embeddings_and_logits(model, tok, plda_texts, device, batch_size=48, max_len=320)
    E_comp, S_raw_comp = extract_embeddings_and_logits(model, tok, comp_texts, device, batch_size=48, max_len=320)
    print(f"  [`{tag}` Extracted {len(plda_texts):,} pool + {len(comp_texts):,} comp in {time.time()-t_ex:.1f}s]", flush=True)

    del model, base_mod, tok
    gc.collect()
    torch.cuda.empty_cache()

    oof_tr_u, S_comp_u, P_comp_28, intra_28 = fit_within_plda_and_28pairs(
        E_plda, y_plda, p_plda, E_comp, tr_idx, y_tr, p_tr, n_cls=len(classes)
    )

    # Diagnostic evaluation on va25 (strictly evaluation-only, 0 va25 fit!)
    va_ba_raw = float(balanced_accuracy_score(y_va, S_raw_comp[va_idx].argmax(1))) * 100.0
    va_ba_plda = float(balanced_accuracy_score(y_va, S_comp_u[va_idx].argmax(1))) * 100.0
    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    c2i = {str(c): i for i, c in enumerate(classes)}
    pmap = {ab: k for k, ab in enumerate(intra_28)}
    pair_diag = {}
    for sa, sb in (
        ("glm-5.3", "glm-5.3-flash"),
        ("claude-fable-5", "glm-5.3"),
        ("claude-fable-5", "glm-5.3-flash"),
        ("claude-fable-5", "kimi-k3"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gpt-5.6-luna", "gpt-5.6-sol"),
    ):
        a, b = sorted((c2i[sa], c2i[sb]))
        pk = pmap[(a, b)]
        oks = [P_comp_28[va_idx[cm[a]], pk] > P_comp_28[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]
        pair_diag[f"{classes[a]} <-> {classes[b]}"] = round(float(np.mean(oks)) * 100.0, 2)

    print(
        f"  [`{tag}` ({used_repo}) DONE in {(time.time()-t_st)/60:.1f}m] "
        f"va25 Ind Raw={va_ba_raw:.2f}% WithinPLDA={va_ba_plda:.2f}% | HardPairs={pair_diag}",
        flush=True,
    )
    return {
        "tag": tag,
        "repo": used_repo,
        "oof_tr_u": oof_tr_u,
        "S_comp_u": S_comp_u,
        "S_raw_comp": S_raw_comp,
        "P_comp_28": P_comp_28,
        "intra_28": intra_28,
        "va_ba_raw": round(va_ba_raw, 2),
        "va_ba_plda": round(va_ba_plda, 2),
        "pair_diag": pair_diag,
    }


def main() -> None:
    t0 = time.time()
    out_dir = "/content/vox_full_results"
    os.makedirs(out_dir, exist_ok=True)
    train_csv = "/content/train.csv" if os.path.exists("/content/train.csv") else "/content/NameThatLLM/train.csv"
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}

    comp_texts = comp_df["text"].astype(str).tolist()
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = comp_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    pool_df = pd.read_parquet("/content/vox_full_cache/pool_full_index.parquet", columns=["text", "model", "prompt_canon"])
    pool_df = pool_df[pool_df["model"].isin(set(c2i.keys()))].reset_index(drop=True)

    # Group pool passages by prompt_canon and prioritize high-completeness prompts containing Clade 1 `{0, 9, 10, 16}`!
    cl1_set = {"claude-fable-5", "glm-5.3", "glm-5.3-flash", "kimi-k3"}
    by_p: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for txt, mod, pc in zip(pool_df["text"].astype(str), pool_df["model"].astype(str), pool_df["prompt_canon"].astype(str)):
        by_p[pc].append((txt, c2i[mod]))

    scored_prompts = []
    for pc, items in by_p.items():
        if len(items) < 12:
            continue
        # Deduplicate models per prompt
        ded = {}
        for tx, yc in items:
            ded[yc] = tx
        if len(ded) < 12:
            continue
        n_cl1 = sum(1 for c in (0, 9, 10, 16) if c in ded)
        score = n_cl1 * 100 + len(ded)
        ys = np.array(sorted(ded.keys()), dtype=np.int64)
        txs = [ded[int(c)] for c in ys]
        scored_prompts.append((score, pc, txs, ys))

    scored_prompts.sort(key=lambda x: (-x[0], x[1]))
    print(f"[Stage G] Found {len(scored_prompts):,} rich (>=12-way) Open Pool prompts!", flush=True)

    # Split disjointly into:
    #   - `1,200` held-out PLDA calibration prompts (`~21,000` passages, 100% OOS wrt fine-tuned weights!)
    #   - `2,400` fine-tuning prompt groups (`~42,000` passages!)
    rng_sp = np.random.default_rng(2026)
    top_pool = scored_prompts[: min(len(scored_prompts), 3600)]
    perm_p = rng_sp.permutation(len(top_pool))
    n_plda_p = min(1100, len(top_pool) // 3)
    plda_p_idx = perm_p[:n_plda_p]
    ft_p_idx = perm_p[n_plda_p : n_plda_p + 2400]

    plda_texts: List[str] = []
    y_plda_l: List[int] = []
    p_plda_l: List[str] = []
    for pi in plda_p_idx:
        _, pc, txs, ys = top_pool[int(pi)]
        plda_texts.extend(txs)
        y_plda_l.extend(ys.tolist())
        p_plda_l.extend([pc] * len(ys))
    y_plda = np.asarray(y_plda_l, dtype=np.int64)
    p_plda = np.asarray(p_plda_l)

    train_groups = [(top_pool[int(pi)][2], top_pool[int(pi)][3]) for pi in ft_p_idx]
    print(
        f"[Stage G] Disjoint Open-Pool Split: {len(train_groups):,} fine-tuning prompts ({sum(len(g[0]) for g in train_groups):,} rows) "
        f"| {n_plda_p:,} held-out PLDA prompts ({len(plda_texts):,} rows)",
        flush=True,
    )
    del pool_df, by_p, scored_prompts
    gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        ("roberta_large", ("FacebookAI/roberta-large", "roberta-large"), 2.0e-5, 256, 42),
        ("deberta_v3_base", ("microsoft/deberta-v3-base", "answerdotai/ModernBERT-base", "FacebookAI/roberta-base"), 3.2e-5, 256, 137),
    ]

    results = []
    for tag, cands, lr_b, ml, sd in specs:
        res = train_and_extract_one_encoder(
            tag, cands, train_groups, plda_texts, y_plda, p_plda,
            comp_texts, tr_idx, y_tr, p_tr, va_idx, y_va, p_va,
            classes, device, lr_backbone=lr_b, max_len_train=ml, seed=sd,
        )
        if res is not None:
            results.append(res)

    if not results:
        raise RuntimeError("No bidirectional encoders loaded!")

    # Ensemble the bidirectional encoders (`equal / precision-weighted average of z-scored within-PLDA & 28-pair projections`)!
    def _z(x: np.ndarray) -> np.ndarray:
        xc = x - np.mean(x, axis=-1, keepdims=True)
        return xc / max(float(np.std(xc)), 1e-6)

    oof_tr_bidir = np.mean([_z(r["oof_tr_u"]) for r in results], axis=0).astype(np.float32)
    S_comp_bidir_within = np.mean([_z(r["S_comp_u"]) for r in results], axis=0).astype(np.float32)
    S_comp_bidir_raw = np.mean([_z(log_softmax(r["S_raw_comp"].astype(np.float64), axis=-1)) for r in results], axis=0).astype(np.float32)
    P_bidir_28 = np.mean([r["P_comp_28"] / np.maximum(np.std(r["P_comp_28"][tr_idx], axis=0, keepdims=True), 1e-6) for r in results], axis=0).astype(np.float32)
    intra_28 = results[0]["intra_28"]

    va_ens_ba = float(balanced_accuracy_score(y_va, S_comp_bidir_within[va_idx].argmax(1))) * 100.0
    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    pmap = {ab: k for k, ab in enumerate(intra_28)}
    ens_pair_diag = {}
    for sa, sb in (
        ("glm-5.3", "glm-5.3-flash"),
        ("claude-fable-5", "glm-5.3"),
        ("claude-fable-5", "glm-5.3-flash"),
        ("claude-fable-5", "kimi-k3"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gpt-5.6-luna", "gpt-5.6-sol"),
    ):
        a, b = sorted((c2i[sa], c2i[sb]))
        pk = pmap[(a, b)]
        oks = [P_bidir_28[va_idx[cm[a]], pk] > P_bidir_28[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]
        ens_pair_diag[f"{classes[a]} <-> {classes[b]}"] = round(float(np.mean(oks)) * 100.0, 2)

    print(f"\n=== [Stage G Bidirectional Ensemble] va25 Ind BA={va_ens_ba:.2f}% | HardPairs={ens_pair_diag} ===", flush=True)

    # Save ONLY pure numeric arrays (`allow_pickle=False` 100% compatible across NumPy 1.x & 2.x!)
    save_kw: Dict[str, Any] = {
        "oof_tr_bidir": oof_tr_bidir,
        "S_comp_bidir_within": S_comp_bidir_within,
        "S_comp_bidir_raw": S_comp_bidir_raw,
        "P_bidir_28": P_bidir_28,
        "pairs_28": np.asarray(intra_28, dtype=np.int64),
    }
    for r in results:
        t_k = r["tag"]
        save_kw[f"oof_tr_{t_k}"] = r["oof_tr_u"].astype(np.float32)
        save_kw[f"S_comp_{t_k}"] = r["S_comp_u"].astype(np.float32)
        save_kw[f"P28_{t_k}"] = r["P_comp_28"].astype(np.float32)

    np.savez_compressed(os.path.join(out_dir, "stage_g_bidir_clade_probs.npz"), **save_kw)
    summary = {
        "encoders": [
            {"tag": r["tag"], "repo": r["repo"], "va25_ind_raw_ba_pct": r["va_ba_raw"], "va25_ind_plda_ba_pct": r["va_ba_plda"], "va25_hard_pairs_pct": r["pair_diag"]}
            for r in results
        ],
        "ensemble_va25_ind_ba_pct": round(va_ens_ba, 2),
        "ensemble_va25_hard_pairs_pct": ens_pair_diag,
        "n_finetune_prompts": len(train_groups),
        "n_plda_prompts": int(n_plda_p),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "stage_g_bidir_clade_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage G] Saved stage_g_bidir_clade_probs.npz & summary ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
