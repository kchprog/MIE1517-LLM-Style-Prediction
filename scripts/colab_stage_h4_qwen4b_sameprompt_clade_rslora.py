"""
Stage H4 — `Qwen/Qwen3-4B-Base` Same-Prompt Clade-Permutation & `Q1` Short-Crop `rsLoRA` Specialist
(`scripts/colab_stage_h4_qwen4b_sameprompt_clade_rslora.py`).

Why Stage H4 directly targets the #1 remaining error bottleneck (`68 / 121` `va25` errors!):
  1. Error audit showed `45 / 121` errors sit inside Clade 1 `{claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3}`,
     plus `14` inside `{gemini-3.6, 3.7, 3.8}` and `14` inside `{gpt-5.6-luna, sol, terra}`.
  2. Earlier Stage B (`Qwen3-4B-Base` `rsLoRA`) was the ONLY model in our 25-stream inventory to break `73.7%`
     on `glm-5.3 <-> glm-5.3-flash` (`#1 MeanHard7 = 80.45%`), even though it was trained unpaired and gave
     `conf_prior = 0.05` (zero hard-rival pressure) across `claude-fable-5 <-> glm-5.3 / glm-5.3-flash / kimi-k3`
     and zero `Q1` (`36-64w`) short-crop augmentation.
  3. Stage H4 loads `Qwen/Qwen3-4B-Base` (`trust_remote_code=False`), surgically truncates on CPU to `L0..20`
     (`21` blocks, `< 6.5 GB` peak VRAM on `14.6 GB` T4), freezes `embed_tokens` + `L0..14` (zero prefix autograd
     graph!), injects `RSLoRALinear(r=16, alpha=32)` into `L15..20`, and trains strictly on Clade-dense Open Pool
     same-prompt sibling groups (`1,600` training prompts, `0` `train.csv` rows in gradient descent!) with:
       - `45%` random `Q1` short-crop augmentation (`36-68` words)
       - Exact in-graph within-prompt centering `z_G - mean(z_G)` (topic shortcuts algebraically impossible!)
       - `0.20 * L_row_Q1(S_raw) + 0.25 * L_rowcol(S_within) + 0.40 * L_clade_k!(3.5x Clade 1) + 0.15 * L_pair36`
  4. Merges `rsLoRA` weights in-place and extracts 6 adapted views (`L6_early, L15_mid, L20_mean, L20_attn,
     L20_open32, L20_open_res`) across `1,080` strictly disjoint complete 18-way Open Pool mirrors (`~19,440` rows)
     + `comp_2699`, fitting Woodbury Mirror PLDA (`+MAP`), All-Length-Shrunk Length-Regime Within-Prompt PLDA, and
     `15,360-D` Uncentered Dual-Gram Ridge Paired-Difference Fisher (`36` pairs).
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

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
from scipy.linalg import solve
import sklearn.metrics as skm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.lora_voice_expert import inject_rslora_into_blocks, merge_all_rslora_
from ntl_ext.vox_plda import fit_woodbury_prompt_cv_plda, predict_woodbury_plda_pack


CLADE_WEIGHTS: Dict[str, float] = {
    "Fable_GLM_Kimi": 3.5,
    "Gemini_Family": 1.8,
    "GPT_Family": 1.8,
    "Claude_Opus_Sonnet": 1.2,
}

PERMS_GPU: Dict[Tuple[int, str], torch.Tensor] = {}


def get_perms_gpu(k: int, dev: torch.device) -> torch.Tensor:
    key = (k, str(dev))
    if key not in PERMS_GPU:
        p = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
        PERMS_GPU[key] = torch.as_tensor(p, dtype=torch.long, device=dev)
    return PERMS_GPU[key]


def spow75_l2_inplace(X: np.ndarray) -> None:
    for st in range(0, len(X), 2048):
        sub = X[st : st + 2048]
        sgn = np.sign(sub)
        np.abs(sub, out=sub)
        np.power(sub, 0.75, out=sub)
        sub *= sgn
        sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)


class SamePromptCladeLoRAHead(nn.Module):
    """
    Multi-view (`L20_mean, L20_attn, L20_open32, L20_open_res, L6_early`) Cosine & 36-Pair Head
    with exact in-graph within-prompt centering (`z_G - mean(z_G)`).
    """

    def __init__(self, d_hid: int = 2560, n_cls: int = 18, n_pairs: int = 36, d_emb: int = 512) -> None:
        super().__init__()
        self.d_hid = int(d_hid)
        self.attn_gate = nn.Sequential(
            nn.LayerNorm(d_hid),
            nn.Linear(d_hid, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        in_dim = 5 * d_hid
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.12),
            nn.Linear(in_dim, d_emb),
            nn.GELU(),
            nn.LayerNorm(d_emb),
        )
        self.head_raw = nn.Linear(d_emb, n_cls, bias=False)
        self.head_within = nn.Linear(d_emb, n_cls, bias=False)
        self.head_pairs = nn.Linear(d_emb, n_pairs, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(15.0), dtype=torch.float32))

    def extract_six_views(
        self, h_e: torch.Tensor, h_m: torch.Tensor, h_d: torch.Tensor, msk_t: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        B, T, _ = h_d.shape
        pos = torch.arange(T, device=h_d.device).unsqueeze(0)
        lens_b = msk_t.sum(dim=1, keepdim=True)
        valid_trim = (msk_t == 1) & ((pos >= 2) | (lens_b <= 3))
        vt_f = valid_trim.unsqueeze(-1).float()
        den_vt = torch.clamp(vt_f.sum(dim=1), min=1.0)

        v_e = (h_e.float() * vt_f).sum(dim=1) / den_vt
        v_m = (h_m.float() * vt_f).sum(dim=1) / den_vt
        hd_f = h_d.float()
        v_d_mean = (hd_f * vt_f).sum(dim=1) / den_vt

        a_sc = self.attn_gate(hd_f).squeeze(-1).masked_fill(~valid_trim, -1e4)
        a_w = torch.softmax(a_sc, dim=1).unsqueeze(-1)
        v_d_attn = (hd_f * a_w).sum(dim=1)

        open_m = (msk_t == 1) & (pos >= 1) & (pos <= 33)
        has_op = open_m.sum(dim=1, keepdim=True) >= 1
        om_f = torch.where(has_op, open_m, msk_t == 1).unsqueeze(-1).float()
        v_open32 = (hd_f * om_f).sum(dim=1) / torch.clamp(om_f.sum(dim=1), min=1.0)
        v_open_res = v_open32 - v_d_mean
        return v_e, v_m, v_d_mean, v_d_attn, v_open32, v_open_res

    def forward_group(
        self, h_e: torch.Tensor, h_m: torch.Tensor, h_d: torch.Tensor, msk_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_e, _, v_d_mean, v_d_attn, v_open32, v_open_res = self.extract_six_views(h_e, h_m, h_d, msk_t)
        cat_5 = torch.cat([v_d_mean, v_d_attn, v_open32, v_open_res, v_e], dim=-1)
        z = F.normalize(self.proj(cat_5), p=2, dim=-1)
        sc = torch.clamp(self.logit_scale.exp(), min=3.0, max=36.0)
        s_raw = sc * F.linear(z, F.normalize(self.head_raw.weight, p=2, dim=-1))
        if z.shape[0] >= 2:
            zc = F.normalize(z - z.mean(dim=0, keepdim=True), p=2, dim=-1)
        else:
            zc = z
        s_within = sc * F.linear(zc, F.normalize(self.head_within.weight, p=2, dim=-1))
        p_36 = self.head_pairs(zc)
        return s_raw, s_within, p_36


def same_prompt_clade_rslora_loss(
    s_raw: torch.Tensor,
    s_within: torch.Tensor,
    p_36: torch.Tensor,
    y_grp: torch.Tensor,
    tok_lens: torch.Tensor,
    pair_map: Dict[Tuple[int, int], int],
    dev: torch.device,
) -> torch.Tensor:
    m = y_grp.shape[0]
    w_q1 = torch.where(tok_lens <= 105, 1.45, 1.00)
    ce_raw = F.cross_entropy(s_raw, y_grp, reduction="none")
    l_raw = (ce_raw * w_q1).sum() / torch.clamp(w_q1.sum(), min=1.0)

    ce_row = F.cross_entropy(s_within, y_grp, reduction="none")
    l_row = (ce_row * w_q1).sum() / torch.clamp(w_q1.sum(), min=1.0)

    sub_cols = s_within[:, y_grp].transpose(0, 1)
    l_col = F.cross_entropy(sub_cols, torch.arange(m, dtype=torch.long, device=dev))
    l_rc = 0.5 * (l_row + l_col)

    y_list = y_grp.tolist()
    c2r = {int(c): ri for ri, c in enumerate(y_list)}

    perm_losses = []
    perm_ws = []
    for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
        pres = [c for c in c_tup if c in c2r]
        k = len(pres)
        if k < 2:
            continue
        rk = torch.tensor([c2r[c] for c in pres], dtype=torch.long, device=dev)
        ck = torch.tensor(pres, dtype=torch.long, device=dev)
        B_sub = s_within[rk][:, ck]
        perms = get_perms_gpu(k, dev)
        ci = torch.arange(k, dtype=torch.long, device=dev).unsqueeze(0).expand(perms.shape[0], k)
        sc_pi = B_sub[perms, ci].sum(dim=1)
        perm_losses.append((torch.logsumexp(sc_pi, dim=0) - sc_pi[0]) / float(k))
        perm_ws.append(CLADE_WEIGHTS.get(cname, 1.0))

    if perm_losses:
        wt = torch.tensor(perm_ws, dtype=torch.float32, device=dev)
        wt = wt / wt.sum()
        l_clade = (torch.stack(perm_losses) * wt).sum()
    else:
        l_clade = l_rc

    p_margins = []
    p_weights = []
    clade1_set = set(DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"])
    for (ca, cb), pk in pair_map.items():
        if ca in c2r and cb in c2r:
            ra, rb = c2r[ca], c2r[cb]
            # Pair margin on BOTH p_36 head and s_within difference!
            m_p = p_36[ra, pk] - p_36[rb, pk]
            m_s = 0.25 * ((s_within[ra, ca] - s_within[ra, cb]) - (s_within[rb, ca] - s_within[rb, cb]))
            p_margins.append(F.softplus(-1.5 * m_p) + 0.5 * F.softplus(-m_s))
            p_weights.append(2.8 if (ca in clade1_set and cb in clade1_set) else 1.2)

    if p_margins:
        pw_t = torch.tensor(p_weights, dtype=torch.float32, device=dev)
        pw_t = pw_t / pw_t.sum()
        l_p36 = (torch.stack(p_margins) * pw_t).sum()
    else:
        l_p36 = torch.tensor(0.0, device=dev)

    return 0.20 * l_raw + 0.25 * l_rc + 0.40 * l_clade + 0.15 * l_p36


def crop_short_q1(text: str, rng: np.random.Generator) -> str:
    words = text.split()
    if len(words) <= 68:
        return text
    target_w = int(rng.integers(38, 69))
    # 70% keep natural opening (preserving opening cadence), 30% interior discourse slice
    if rng.random() < 0.70:
        return " ".join(words[:target_w])
    st = int(rng.integers(0, max(1, len(words) - target_w)))
    return " ".join(words[st : st + target_w])


def main() -> None:
    t0 = time.time()
    out_dir = "/content/vox_full_results"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    repo = "Qwen/Qwen3-4B-Base"

    train_csv = "/content/train.csv" if os.path.exists("/content/train.csv") else "/content/NameThatLLM/train.csv"
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    n_cls = len(classes)
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = comp_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    pool_pq = "/content/vox_full_cache/pool_full_index.parquet"
    assert os.path.exists(pool_pq), f"Missing {pool_pq}"
    pool_df = pd.read_parquet(pool_pq)

    # Strictly partition Open Pool prompts into:
    #   (A) Held-out Analytical PLDA & Dual-Gram Fisher Mirrors: top `1,080` complete 18-way prompts (`~19,440` rows)
    #   (B) Disjoint Same-Prompt rsLoRA Fine-Tuning Prompts: next `1,600` Clade-1-dense prompts (`0` overlap with A or train.csv!)
    all_u_prompts = pool_df["prompt_canon"].drop_duplicates().tolist()
    n_plda_prompts = 1080 if vram_gb < 18.0 else 2048
    plda_prompt_set = set(all_u_prompts[:n_plda_prompts])
    plda_df = pool_df[pool_df["prompt_canon"].isin(plda_prompt_set)].reset_index(drop=True)

    rem_df = pool_df[~pool_df["prompt_canon"].isin(plda_prompt_set)].reset_index(drop=True)
    rem_y = np.array([c2i[str(m)] for m in rem_df["model"]], dtype=np.int64)
    rem_p = rem_df["prompt_canon"].astype(str).to_numpy()
    rem_texts = rem_df["text"].astype(str).tolist()
    del pool_df, rem_df
    gc.collect()

    clade1_ids = set(DEFAULT_SIBLING_CLADES["Fable_GLM_Kimi"])
    all_clade_ids = set().union(*[set(t) for t in DEFAULT_SIBLING_CLADES.values()])

    by_rem_p: Dict[str, List[int]] = defaultdict(list)
    for idx, pid in enumerate(rem_p):
        by_rem_p[pid].append(idx)

    # Score candidate training groups by Clade-1 completeness (`{0, 9, 10, 16}`) + total clade richness!
    scored_groups: List[Tuple[int, int, List[int]]] = []
    for pid, idxs in by_rem_p.items():
        if len(idxs) < 6:
            continue
        ys_set = {int(rem_y[i]) for i in idxs}
        c1_cnt = len(ys_set & clade1_ids)
        if c1_cnt < 3:
            continue
        scored_groups.append((c1_cnt, len(idxs), idxs))
    scored_groups.sort(key=lambda t: (t[0], t[1]), reverse=True)
    n_ft_prompts = min(1600 if vram_gb < 18.0 else 2800, len(scored_groups))
    ft_groups = [g[2] for g in scored_groups[:n_ft_prompts]]
    print(
        f"[Stage H4] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | "
        f"Disjoint FT Clade-1 Groups={len(ft_groups):,} | Held-Out 18-Way PLDA Pool={len(plda_df):,} rows ({n_plda_prompts} prompts)",
        flush=True,
    )

    intra_28 = {
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    }
    extra_rivals = {(0, 17), (9, 17), (10, 17), (16, 17), (1, 5), (4, 15), (6, 12), (8, 13)}
    pairs_target = sorted(intra_28 | extra_rivals)
    pair_map = {ab: k for k, ab in enumerate(pairs_target)}

    l_early, l_mid, l_deep = 6, 15, 20
    lora_layers = (15, 16, 17, 18, 19, 20)

    print(f"[Stage H4] Loading `{repo}` on CPU, truncating to L{l_deep}, trust_remote_code=False...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    pad_id = int(tok.pad_token_id)

    full_m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False)
    core = full_m.model
    while len(core.layers) > l_deep + 1:
        del core.layers[-1]
    core.config.num_hidden_layers = len(core.layers)
    if hasattr(core.config, "layer_types") and core.config.layer_types is not None:
        core.config.layer_types = list(core.config.layer_types)[: len(core.layers)]
    if hasattr(full_m, "lm_head"):
        del full_m.lm_head
    del full_m
    gc.collect()

    core = core.to(dev)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)

    d_hid = int(core.config.hidden_size)
    n_lora = inject_rslora_into_blocks(
        core.layers,
        lora_layers,
        target_proj_names=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"),
        r=16,
        alpha=32.0,
        dropout=0.06,
    )
    head = SamePromptCladeLoRAHead(d_hid=d_hid, n_cls=n_cls, n_pairs=len(pairs_target), d_emb=512).to(dev)
    vram_res = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    print(f"  [Stage H4] Truncated[:{l_deep+1}] + {n_lora:,} rsLoRA params on L{lora_layers} | Resident VRAM={vram_res:.2f} GB!", flush=True)

    lora_params = [p for p in core.parameters() if p.requires_grad]
    head_decay = [p for n, p in head.named_parameters() if p.requires_grad and p.ndim >= 2 and "norm" not in n.lower()]
    head_nodecay = [p for n, p in head.named_parameters() if p.requires_grad and (p.ndim < 2 or "norm" in n.lower())]

    lr_peak = 2.4e-4
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_peak, "weight_decay": 1.5e-2},
            {"params": head_decay, "lr": lr_peak * 2.8, "weight_decay": 3.0e-2},
            {"params": head_nodecay, "lr": lr_peak * 2.8, "weight_decay": 0.0},
        ]
    )

    n_epochs = 1
    grad_accum = 2
    total_opt_steps = max(1, (len(ft_groups) * n_epochs) // grad_accum)
    warm_steps = max(20, int(0.08 * total_opt_steps))

    def _lr_fn(st: int) -> float:
        if st < warm_steps:
            return float(st + 1) / float(warm_steps)
        pr = min(1.0, float(st - warm_steps) / float(max(1, total_opt_steps - warm_steps)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * pr))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=(dtype == torch.float16))
    rng = np.random.default_rng(202604)
    max_sib = 12 if vram_gb < 18.0 else 18
    max_len_tr = 256

    head.train()
    opt.zero_grad(set_to_none=True)
    run_loss = 0.0
    opt_step = 0
    t_ft = time.time()

    order_g = rng.permutation(len(ft_groups))
    for step_g, gi in enumerate(order_g):
        idxs = list(ft_groups[int(gi)])
        # Always retain all Clade-1 siblings `{0, 9, 10, 16}` + prioritize intra-clade siblings when subsampling `<= max_sib`!
        if len(idxs) > max_sib:
            c1_rows = [i for i in idxs if int(rem_y[i]) in clade1_ids]
            cl_rows = [i for i in idxs if (int(rem_y[i]) in all_clade_ids) and (int(rem_y[i]) not in clade1_ids)]
            ot_rows = [i for i in idxs if int(rem_y[i]) not in all_clade_ids]
            rng.shuffle(cl_rows)
            rng.shuffle(ot_rows)
            idxs = (c1_rows + cl_rows + ot_rows)[:max_sib]
        rng.shuffle(idxs)

        # Deduplicate classes inside group
        seen_c = set()
        u_idxs = []
        for ii in idxs:
            yv = int(rem_y[ii])
            if yv not in seen_c:
                seen_c.add(yv)
                u_idxs.append(ii)
        if len(u_idxs) < 4:
            continue

        # 45% group/row Q1 short-crop augmentation (`38-68` words)!
        do_group_crop = rng.random() < 0.30
        txts_g = []
        for ii in u_idxs:
            t_raw = rem_texts[ii]
            if do_group_crop or (rng.random() < 0.22):
                t_raw = crop_short_q1(t_raw, rng)
            txts_g.append(t_raw)

        enc = tok(txts_g, truncation=True, max_length=max_len_tr, padding=True, return_tensors="pt")
        inp_t = enc["input_ids"].to(dev, non_blocking=True)
        msk_t = enc["attention_mask"].to(dev, non_blocking=True)
        y_g = torch.tensor([int(rem_y[ii]) for ii in u_idxs], dtype=torch.long, device=dev)
        tl_g = msk_t.sum(dim=1)

        out = core(input_ids=inp_t, attention_mask=msk_t, output_hidden_states=True, use_cache=False, return_dict=True)
        hs = out.hidden_states
        if step_g == 0:
            assert (not hs[15].requires_grad) and hs[l_deep + 1].requires_grad, "Prefix autograd check failed!"

        s_raw, s_within, p_36 = head.forward_group(hs[l_early + 1], hs[l_mid + 1], hs[l_deep + 1], msk_t)
        loss = same_prompt_clade_rslora_loss(s_raw, s_within, p_36, y_g, tl_g, pair_map, dev) / float(grad_accum)

        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            run_loss += float(loss.detach().item()) * float(grad_accum)
        del out, hs

        if (step_g + 1) % grad_accum == 0 or (step_g + 1) == len(order_g):
            prev_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + head_decay + head_nodecay, 1.5)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_sc):
                sched.step()
            opt_step += 1

        if step_g == 0 or (step_g + 1) % 320 == 0 or (step_g + 1) == len(order_g):
            el = time.time() - t_ft
            print(
                f"  [Stage H4 FT {step_g+1:4d}/{len(order_g)} groups] loss={run_loss/max(1,step_g+1):.4f} "
                f"| {(step_g+1)/max(el,1e-3):.2f} grp/s ({el:.1f}s)",
                flush=True,
            )

    del rem_texts, rem_y, rem_p, by_rem_p, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()

    # Merge rsLoRA weights in-place for zero-overhead fp16/bf16 extraction on held-out 18-way mirrors + comp_2699!
    n_merged = merge_all_rslora_(core)
    core.eval()
    head.eval()
    print(f"[Stage H4] Merged {n_merged} rsLoRA modules; extracting held-out {len(plda_df):,} pool + 2,699 comp...", flush=True)

    pool_texts = plda_df["text"].astype(str).tolist()
    y_pool = np.array([c2i[str(m)] for m in plda_df["model"]], dtype=np.int64)
    p_pool = plda_df["prompt_canon"].astype(str).to_numpy()
    comp_texts = comp_df["text"].astype(str).tolist()

    def _extract_six(texts: List[str], label: str, bs_init: int = 24) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = len(texts)
        t_c = time.time()
        id_seqs: List[np.ndarray] = []
        for i0 in range(0, N, 4096):
            enc = tok(texts[i0 : i0 + 4096], truncation=True, max_length=272, padding=False)
            id_seqs.extend([np.asarray(s, dtype=np.int32) for s in enc["input_ids"]])
        tok_lens = np.array([len(s) for s in id_seqs], dtype=np.int32)
        order = np.argsort(tok_lens, kind="mergesort")

        V_out = np.empty((6, N, d_hid), dtype=np.float16)
        Z_emb = np.empty((N, 512), dtype=np.float32)
        cur_bs = bs_init
        ptr = 0
        with torch.inference_mode():
            while ptr < N:
                sl = order[ptr : min(ptr + cur_bs, N)]
                B = len(sl)
                max_t = ((max(max(int(tok_lens[i]) for i in sl), 4) + 7) // 8) * 8
                inp_np = np.full((B, max_t), pad_id, dtype=np.int64)
                msk_np = np.zeros((B, max_t), dtype=np.int64)
                for bi, idx_o in enumerate(sl):
                    seq = id_seqs[int(idx_o)]
                    inp_np[bi, : len(seq)] = seq
                    msk_np[bi, : len(seq)] = 1
                try:
                    inp_t = torch.from_numpy(inp_np).to(dev, non_blocking=True)
                    msk_t = torch.from_numpy(msk_np).to(dev, non_blocking=True)
                    out = core(input_ids=inp_t, attention_mask=msk_t, output_hidden_states=True, use_cache=False, return_dict=True)
                    hs = out.hidden_states
                    six_v = head.extract_six_views(hs[l_early + 1], hs[l_mid + 1], hs[l_deep + 1], msk_t)
                    for vi, vt in enumerate(six_v):
                        V_out[vi, sl] = vt.cpu().numpy().astype(np.float16)
                    cat_5 = torch.cat([six_v[2], six_v[3], six_v[4], six_v[5], six_v[0]], dim=-1)
                    z_b = F.normalize(head.proj(cat_5), p=2, dim=-1)
                    Z_emb[sl] = z_b.cpu().numpy().astype(np.float32)
                    del out, hs
                    ptr += B
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs <= 2:
                        raise
                    cur_bs = max(2, cur_bs // 2)
        print(f"  [Stage H4 Extracted {label} N={N:,}] {N/max(time.time()-t_c,1e-3):.1f} pass/s ({time.time()-t_c:.1f}s)", flush=True)
        return V_out, tok_lens, Z_emb

    Vp_6, tl_p, _ = _extract_six(pool_texts, "HeldOutPool", bs_init=24 if vram_gb < 18.0 else 64)
    Vc_6, tl_c, Zc_512 = _extract_six(comp_texts, "Comp2699", bs_init=24 if vram_gb < 18.0 else 64)

    with torch.no_grad():
        sc_np = float(torch.clamp(head.logit_scale.exp(), min=3.0, max=36.0).item())
        W_raw_np = F.normalize(head.head_raw.weight, p=2, dim=-1).cpu().numpy().astype(np.float32)
        W_wit_np = F.normalize(head.head_within.weight, p=2, dim=-1).cpu().numpy().astype(np.float32)
        W_p36_np = head.head_pairs.weight.cpu().numpy().astype(np.float32)

    S_comp_neural_raw = sc_np * (Zc_512 @ W_raw_np.T)
    S_comp_neural_within = sc_np * (Zc_512 @ W_wit_np.T)
    P_comp_neural_36 = Zc_512 @ W_p36_np.T

    del core, head, tok
    gc.collect()
    torch.cuda.empty_cache()

    # Fit Analytical Woodbury PLDA (+MAP) + Within-Prompt Length-Regime PLDA + 15,360-D Uncentered Dual-Gram Fisher!
    _, p_inv_p, p_cnt_p = np.unique(p_pool, return_inverse=True, return_counts=True)
    n_pg = len(p_cnt_p)
    p_tr_int = pd.factorize(p_tr)[0].astype(np.int64)
    n_comp = Vc_6.shape[1]
    eye_d = np.eye(d_hid, dtype=np.float32)
    m_sh_p = tl_p <= 125
    m_lg_p = tl_p >= 135

    S_within_all = np.zeros((6, n_comp, n_cls), dtype=np.float32)
    S_within_sh = np.zeros((6, n_comp, n_cls), dtype=np.float32)
    S_within_lg = np.zeros((6, n_comp, n_cls), dtype=np.float32)
    wb_oofs, wb_vas, wb_tes = [], [], []

    for vi in range(6):
        Xp = Vp_6[vi].astype(np.float32)
        Xc = Vc_6[vi].astype(np.float32)
        spow75_l2_inplace(Xp)
        spow75_l2_inplace(Xc)

        if vi in (0, 1, 2, 3, 4):
            pk = fit_woodbury_prompt_cv_plda(
                Xp, y_pool, p_inv_p.astype(np.int64),
                X_cal=Xc[tr_idx], y_cal=y_tr, p_cal=p_tr_int,
                n_classes=n_cls, lambda_grid=(1.5, 3.0), alpha_grid=(0.12, 0.24),
                enable_map_centroid_adapt=True, pre_norm="none",
            )
            wb_oofs.append(np.log(np.clip(pk["oof_tr"], 1e-7, 1.0)))
            wb_vas.append(np.log(np.clip(predict_woodbury_plda_pack(pk, Xc[va_idx]), 1e-7, 1.0)))
            wb_tes.append(np.log(np.clip(predict_woodbury_plda_pack(pk, Xc[te_idx]), 1e-7, 1.0)))

        ps = np.zeros((n_pg, d_hid), dtype=np.float32)
        np.add.at(ps, p_inv_p, Xp)
        Xw = Xp - (ps / np.maximum(p_cnt_p[:, None], 1.0).astype(np.float32))[p_inv_p]
        del ps

        def _solve_w(mask_sub: Optional[np.ndarray]) -> np.ndarray:
            Xs = Xw if mask_sub is None else Xw[mask_sub]
            ys = y_pool if mask_sub is None else y_pool[mask_sub]
            mu = np.zeros((n_cls, d_hid), dtype=np.float32)
            for c in range(n_cls):
                mc = ys == c
                if np.any(mc):
                    mu[c] = Xs[mc].mean(axis=0, dtype=np.float64).astype(np.float32)
            mu -= mu.mean(axis=0, keepdims=True)
            cls_p = (np.bincount(ys, minlength=n_cls) / float(max(len(ys), 1))).astype(np.float32)
            Sw = (Xs.T @ Xs) / float(max(len(Xs), 1)) - (mu.T * cls_p[None, :]) @ mu
            tr_s = float(np.trace(Sw)) / float(d_hid)
            return solve(Sw + np.float32(max(0.18 * tr_s, 1e-4)) * eye_d, mu.T, assume_a="pos").astype(np.float32)

        W_all = _solve_w(None)
        W_sh = 0.65 * _solve_w(m_sh_p) + 0.35 * W_all if int(m_sh_p.sum()) >= 1500 else W_all
        W_lg = 0.65 * _solve_w(m_lg_p) + 0.35 * W_all if int(m_lg_p.sum()) >= 1500 else W_all
        S_within_all[vi] = Xc @ W_all
        S_within_sh[vi] = Xc @ W_sh
        S_within_lg[vi] = Xc @ W_lg

        Vp_6[vi] = Xp.astype(np.float16)
        Vc_6[vi] = Xc.astype(np.float16)
        del Xp, Xc, Xw

    vw = np.array([0.14, 0.16, 0.28, 0.24, 0.18], dtype=np.float64)
    oof_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(vw, wb_oofs)).astype(np.float32)
    S_va_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(vw, wb_vas)).astype(np.float32)
    S_te_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(vw, wb_tes)).astype(np.float32)

    # 15,360-D Uncentered Dual-Gram Ridge Paired-Difference Fisher standardized by LOO within-prompt pair SD!
    by_pg: List[Dict[int, int]] = [dict() for _ in range(n_pg)]
    for i_row in range(len(y_pool)):
        by_pg[int(p_inv_p[i_row])][int(y_pool[i_row])] = i_row

    P_comp_pairs = np.zeros((n_comp, len(pairs_target)), dtype=np.float32)
    for kp, (ca, cb) in enumerate(pairs_target):
        ia_l, ib_l = [], []
        for cmap in by_pg:
            if ca in cmap and cb in cmap:
                ia_l.append(cmap[ca])
                ib_l.append(cmap[cb])
        n_ab = len(ia_l)
        if n_ab < 40:
            continue
        ia_a = np.asarray(ia_l, dtype=np.int64)
        ib_a = np.asarray(ib_l, dtype=np.int64)
        G_ab = np.zeros((n_ab, n_ab), dtype=np.float64)
        for vi in range(6):
            Dv = Vp_6[vi, ia_a].astype(np.float32) - Vp_6[vi, ib_a].astype(np.float32)
            G_ab += (Dv @ Dv.T).astype(np.float64)
        tr_g = float(np.trace(G_ab)) / float(n_ab)
        reg_diag = float(n_ab) * max(0.24 * tr_g, 1e-4)
        A_mat = G_ab + reg_diag * np.eye(n_ab, dtype=np.float64)
        alpha_dual = solve(A_mat, np.ones(n_ab, dtype=np.float64), assume_a="pos")

        # Unsupervised scale calibration: typical within-prompt difference magnitude `sqrt(alpha^T G^2 alpha / n_ab)`!
        g_al = G_ab @ alpha_dual
        rms_diff = max(float(np.sqrt(np.mean(g_al * g_al))), 1e-6)
        al_f32 = alpha_dual.astype(np.float32)
        proj_c = np.zeros(n_comp, dtype=np.float64)
        for vi in range(6):
            Dv = Vp_6[vi, ia_a].astype(np.float32) - Vp_6[vi, ib_a].astype(np.float32)
            wv = Dv.T @ al_f32
            proj_c += (Vc_6[vi].astype(np.float32) @ wv).astype(np.float64)
        P_comp_pairs[:, kp] = (proj_c / rms_diff).astype(np.float32)

    va_wb_ba = float(skm.balanced_accuracy_score(y_va, S_va_wb.argmax(1))) * 100.0
    va_nr_ba = float(skm.balanced_accuracy_score(y_va, S_comp_neural_raw[va_idx].argmax(1))) * 100.0

    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    hard_diag = {}
    hard_wb_diag = {}
    for a, b in ((9, 10), (0, 9), (0, 10), (0, 16), (7, 8), (12, 13), (12, 14)):
        if (a, b) in pair_map:
            pk = pair_map[(a, b)]
            oks = [P_comp_pairs[va_idx[cm[a]], pk] > P_comp_pairs[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]
            hard_diag[f"{a}<->{b}"] = round(float(np.mean(oks)) * 100.0, 2)
            oks_wb = [(S_va_wb[cm[a], a] - S_va_wb[cm[a], b]) > (S_va_wb[cm[b], a] - S_va_wb[cm[b], b]) for cm in by_pva.values() if a in cm and b in cm]
            hard_wb_diag[f"{a}<->{b}"] = round(float(np.mean(oks_wb)) * 100.0, 2)

    S_open_q1 = (0.45 * S_within_sh[4] + 0.20 * S_within_sh[5] + 0.20 * S_within_sh[0] + 0.15 * S_within_sh[3]).astype(np.float32)
    np.savez_compressed(
        os.path.join(out_dir, "stage_h4_clade_rslora_probs.npz"),
        pairs=np.asarray(pairs_target, dtype=np.int64),
        oof_tr_wb=oof_wb,
        S_va_wb=S_va_wb,
        S_te_wb=S_te_wb,
        S_within_all=S_within_all.mean(0).astype(np.float32),
        S_within_sh=S_within_sh.mean(0).astype(np.float32),
        S_within_lg=S_within_lg.mean(0).astype(np.float32),
        S_within_open32=S_open_q1,
        S_neural_raw=S_comp_neural_raw.astype(np.float32),
        S_neural_within=S_comp_neural_within.astype(np.float32),
        P_pairs_dualgram=P_comp_pairs,
        P_pairs_neural=P_comp_neural_36.astype(np.float32),
    )
    summary = {
        "repo": repo,
        "lora_layers": list(lora_layers),
        "n_ft_clade1_groups": len(ft_groups),
        "n_heldout_plda_rows": len(pool_texts),
        "va25_woodbury_ind_ba_pct": round(va_wb_ba, 2),
        "va25_neural_raw_ind_ba_pct": round(va_nr_ba, 2),
        "va25_hard_pairs_dualgram_pct": hard_diag,
        "va25_hard_pairs_woodbury_pct": hard_wb_diag,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "stage_h4_clade_rslora_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"=== [Stage H4 COMPLETE in {summary['elapsed_sec']}s] WB={va_wb_ba:.2f}% | HardDualGram={hard_diag} | HardWB={hard_wb_diag} ===", flush=True)


if __name__ == "__main__":
    main()
