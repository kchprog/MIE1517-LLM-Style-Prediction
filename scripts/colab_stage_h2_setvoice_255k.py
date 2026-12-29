"""
Stage H2 — `SetVoice-255k`: Structured Clade-Permutation Multi-View Set-Transformer & Contextual Residual MLP
Across All `44,054` Multi-Model Open Pool Prompts (`255,025` Passages, `10 x 64-D = 640-D` Cholesky-Whitened Views)
(`scripts/colab_stage_h2_setvoice_255k.py`).

Implements Codex's Exact Mathematical Prescription (`scratch/codex_stage_h_advice.md`, Sections 2–5):
  1. **Observation-Conditioned CRF Compatibility with Exact Subset-Permanent Decoding:**
     Any permutation-equivariant contextual scorer `S_{i, c} = f_theta(X_G)_{i, c}` (including centered contextual
     MLPs and multi-head sibling self-attention!) produces fixed row-class potentials for observed set `X_G`, so
     `P(pi | X_G) = exp(sum_i S_{i, pi(i)}) / per(exp(S))` remains an exact subset-permanent CRF!
  2. **Preventing Exclusivity Double-Counting via Structured Clade-Permutation Training:**
     Trains with `0.30 * L_row + 0.10 * L_col(present_only) + 0.60 * L_clade_k!(present >= 2)` (weighted `2.2x` on
     Clade 1 `{claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3}`, `1.6x` on Gemini & GPT clades, and `1.4x` on
     short `Q1` passages `tok_len <= 110`), with `50%` dense (`m >= 12`) mirrors + `50%` natural partial groups
     with random within-group thinning (never exposing true present-class masks to the network!).
  3. **Three Matched Ablations Trained Cleanly on `255,025` Open Pool ONLY (`0` `train.csv` rows in gradient descent!):**
     - `ind_mlp`: Passage-independent 10-view nonlinear residual MLP (`|G| == 1` singleton-safe!)
     - `ctx_mlp`: Within-group centered + prompt-mean-context nonlinear residual MLP (`0` inter-row attention)
     - `set_attn`: Within-group centered + 2 pre-LN Multi-Head Sibling Self-Attention blocks (`4` heads, `0` pos-enc,
       randomized row order -> strict row-permutation equivariance!)
  4. **Blind Inference (`0` `prompt_id` input!) & Concave Permanent-Gradient Screening (`g = sum (Y - M^0) * H`):**
     Evaluates `tr55`, `va25`, and `te20` independently inside blind `LatentPromptClusterer` groups (`ARI = 1.0000`,
     exact `0.0` group residual on `|G| == 1` singletons!), plus saves `28`-pair intra-clade energy differences.
"""
from __future__ import annotations

from collections import defaultdict
import itertools
import json
import math
import os
import sys
import tarfile
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _cand_src in ("/content/NameThatLLM/src", os.path.join(REPO_ROOT, "src")):
    if os.path.isdir(_cand_src) and _cand_src not in sys.path:
        sys.path.insert(0, _cand_src)

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer, exact_subset_permanent_marginals
from ntl_ext.config_data import make_split_55_25_20


CLADE_WEIGHTS: Dict[str, float] = {
    "Fable_GLM_Kimi": 2.2,
    "Gemini_Family": 1.6,
    "GPT_Family": 1.6,
    "Claude_Opus_Sonnet": 1.1,
}

PERMS_GPU: Dict[Tuple[int, str], torch.Tensor] = {}


def get_perms(k: int, dev: torch.device) -> torch.Tensor:
    key = (k, str(dev))
    if key not in PERMS_GPU:
        p = np.array(list(itertools.permutations(range(k))), dtype=np.int64)
        PERMS_GPU[key] = torch.as_tensor(p, dtype=torch.long, device=dev)
    return PERMS_GPU[key]


class EquivariantSiblingBlock(nn.Module):
    """Pre-LayerNorm Row-Permutation-Equivariant Multi-Head Sibling Self-Attention Block (`0` positional encoding!)."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 512, dropout: float = 0.10) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, M, D), key_padding_mask: (B, M) bool where True == padded slot
        h = self.ln1(x)
        a_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(a_out)
        x = x + self.ff(self.ln2(x))
        return x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)


class MultiViewSetVoiceNet(nn.Module):
    """
    10-View (`10 x 64-D = 640-D`) Equivariant Voice Energy Network supporting three matched modes:
      - `mode == "ind_mlp"` : strictly passage-independent `(z_i, log_T_i)`
      - `mode == "ctx_mlp"` : within-group centered `(z_i - z_bar_G, z_bar_G, log_T_i, log_T_bar_G, m_norm)`
      - `mode == "set_attn"`: `ctx_mlp` trunk + 2 pre-LN 4-head Equivariant Sibling Attention blocks!
    """

    def __init__(self, mode: str, n_views: int = 10, d_view: int = 64, d_proj: int = 64, d_model: int = 256, n_cls: int = 18) -> None:
        super().__init__()
        assert mode in ("ind_mlp", "ctx_mlp", "set_attn")
        self.mode = mode
        self.n_views = n_views
        self.d_view = d_view

        # Per-view 64 -> 64 nonlinear bottleneck preserving view identity
        self.view_projs = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_view), nn.Linear(d_view, d_proj), nn.GELU())
            for _ in range(n_views)
        ])
        d_cat = n_views * d_proj  # 640

        if mode == "ind_mlp":
            in_dim = d_cat + 2  # [h_views, log_T, inv_T]
        else:
            in_dim = 2 * d_cat + 4  # [h_tilde, 0.35 * h_mean_G, log_T, inv_T, log_T_rel, m_norm]

        self.in_net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.12),
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
        )
        self.res_mlp = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(512, d_model),
        )
        self.blocks = nn.ModuleList(
            [EquivariantSiblingBlock(d_model=d_model, n_heads=4, d_ff=512, dropout=0.10) for _ in range(2)]
            if mode == "set_attn" else []
        )
        self.ln_out = nn.LayerNorm(d_model)
        self.head_cls = nn.Linear(d_model, n_cls)
        self.head_p28 = nn.Linear(d_model, 28, bias=False)

    def forward(self, z_bmd: torch.Tensor, tok_bm: torch.Tensor, valid_bm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # z_bmd: (B, M, 640), tok_bm: (B, M), valid_bm: (B, M) bool (True == valid row)
        B, M, _ = z_bmd.shape
        vf = valid_bm.unsqueeze(-1).float()  # (B, M, 1)
        cnt = torch.clamp(vf.sum(dim=1, keepdim=True), min=1.0)  # (B, 1, 1)

        v_outs = []
        for vi in range(self.n_views):
            zv = z_bmd[:, :, vi * self.d_view : (vi + 1) * self.d_view]
            v_outs.append(self.view_projs[vi](zv))
        h_cat = torch.cat(v_outs, dim=-1) * vf  # (B, M, 640)

        lt = (torch.log(torch.clamp(tok_bm.float(), min=12.0)) - 4.85).unsqueeze(-1) * vf
        inv_t = (100.0 / torch.clamp(tok_bm.float(), min=16.0) - 0.85).unsqueeze(-1) * vf

        if self.mode == "ind_mlp":
            feat = torch.cat([h_cat, lt, inv_t], dim=-1)
        else:
            h_mean = (h_cat.sum(dim=1, keepdim=True) / cnt)
            dof = torch.sqrt(torch.clamp(cnt, min=2.0) / torch.clamp(cnt - 1.0, min=1.0))
            is_multi = (cnt >= 1.5).float()
            h_tilde = (h_cat - h_mean) * dof * is_multi * vf
            lt_mean = (lt.sum(dim=1, keepdim=True) / cnt)
            lt_rel = (lt - lt_mean) * is_multi * vf
            m_norm = ((cnt - 10.0) / 8.0).expand(B, M, 1) * vf
            feat = torch.cat([h_tilde, 0.35 * h_mean.expand(B, M, -1) * vf, lt, inv_t, lt_rel, m_norm], dim=-1)

        h = self.in_net(feat)
        h = (h + self.res_mlp(h)) * vf
        if self.mode == "set_attn":
            pad_mask = ~valid_bm  # True where padded
            for blk in self.blocks:
                h = blk(h, pad_mask)
        h_f = self.ln_out(h) * vf
        s_cls = self.head_cls(h_f)
        s_cls = s_cls - s_cls.mean(dim=-1, keepdim=True)
        p_28 = self.head_p28(h_f)
        return s_cls, p_28


def structured_batch_loss(
    s_cls: torch.Tensor,
    p_28: torch.Tensor,
    y_bm: torch.Tensor,
    tok_bm: torch.Tensor,
    valid_bm: torch.Tensor,
    intra_28: List[Tuple[int, int]],
    dev: torch.device,
) -> torch.Tensor:
    """
    Codex Sec 2–3 Structured Assignment Energy Loss across a mini-batch of `B` prompt groups:
      `0.30 * L_row(Q1-weighted) + 0.10 * L_col(present_only) + 0.50 * L_clade_k!(present >= 2) + 0.10 * L_pair28`
    """
    B, M, C = s_cls.shape
    # 1. Q1-upweighted (`1.4x` for tok <= 110) Row Cross-Entropy
    v_flat = valid_bm.reshape(-1)
    s_flat = s_cls.reshape(-1, C)[v_flat]
    y_flat = y_bm.reshape(-1)[v_flat]
    t_flat = tok_bm.reshape(-1)[v_flat]
    w_q1 = torch.where(t_flat <= 110, 1.40, 1.00)
    ce_each = F.cross_entropy(s_flat, y_flat, reduction="none")
    l_row = (ce_each * w_q1).sum() / torch.clamp(w_q1.sum(), min=1.0)

    # 2. Present-only Column Cross-Entropy + Conditional k!-Clade Permutation Loss + 28-Pair Margin Loss
    col_losses = []
    clade_losses = []
    clade_ws = []
    pair_margins = []
    p28_map = {ab: k for k, ab in enumerate(intra_28)}

    y_cpu = y_bm.cpu().numpy()
    v_cpu = valid_bm.cpu().numpy()

    for b in range(B):
        vb = np.where(v_cpu[b])[0]
        m = len(vb)
        if m < 2:
            continue
        yb = y_cpu[b, vb]
        # Deduplicate classes if any rare duplicate exists
        c2r: Dict[int, int] = {}
        for r_loc, c_val in enumerate(yb):
            c2r[int(c_val)] = int(vb[r_loc])
        if len(c2r) < 2:
            continue
        pres_cls = sorted(c2r.keys())
        pres_rows = [c2r[c] for c in pres_cls]
        r_t = torch.tensor(pres_rows, dtype=torch.long, device=dev)
        c_t = torch.tensor(pres_cls, dtype=torch.long, device=dev)

        sub_mat = s_cls[b, r_t][:, c_t]  # (m_u, m_u); diagonal is ground-truth!
        diag_tgt = torch.arange(len(pres_cls), dtype=torch.long, device=dev)
        col_losses.append(F.cross_entropy(sub_mat.transpose(0, 1), diag_tgt))

        for cname, c_tup in DEFAULT_SIBLING_CLADES.items():
            c_in = [c for c in c_tup if c in c2r]
            k = len(c_in)
            if k < 2:
                continue
            rk_t = torch.tensor([c2r[c] for c in c_in], dtype=torch.long, device=dev)
            ck_t = torch.tensor(c_in, dtype=torch.long, device=dev)
            B_cl = s_cls[b, rk_t][:, ck_t]  # (k, k)
            perms = get_perms(k, dev)       # (k!, k); index 0 is identity!
            ci = torch.arange(k, dtype=torch.long, device=dev).unsqueeze(0).expand(perms.shape[0], k)
            sc_pi = B_cl[perms, ci].sum(dim=1)
            lp = (torch.logsumexp(sc_pi, dim=0) - sc_pi[0]) / float(k)
            clade_losses.append(lp)
            clade_ws.append(CLADE_WEIGHTS.get(cname, 1.0))

            # Explicit 28-pair antisymmetric head supervision on observed sibling pairs!
            for u_i in range(k):
                for v_i in range(u_i + 1, k):
                    ca, cb = min(c_in[u_i], c_in[v_i]), max(c_in[u_i], c_in[v_i])
                    pk = p28_map[(ca, cb)]
                    ra, rb = c2r[ca], c2r[cb]
                    pair_margins.append(p_28[b, ra, pk] - p_28[b, rb, pk])

    l_col = torch.stack(col_losses).mean() if col_losses else l_row
    if clade_losses:
        wt = torch.tensor(clade_ws, dtype=torch.float32, device=dev)
        wt = wt / wt.sum()
        l_clade = (torch.stack(clade_losses) * wt).sum()
    else:
        l_clade = l_col

    if pair_margins:
        pm_t = torch.stack(pair_margins)
        l_p28 = F.softplus(-pm_t).mean()
    else:
        l_p28 = torch.tensor(0.0, device=dev)

    return 0.30 * l_row + 0.10 * l_col + 0.50 * l_clade + 0.10 * l_p28


@torch.no_grad()
def predict_blind_groups(
    model: MultiViewSetVoiceNet,
    Z_split: np.ndarray,
    tok_split: np.ndarray,
    groups: Sequence[Sequence[int]],
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scores `Z_split` strictly inside blind `LatentPromptClusterer` groups (`0` `prompt_id` input!)."""
    model.eval()
    N = len(Z_split)
    S_out = np.zeros((N, 18), dtype=np.float32)
    P28_out = np.zeros((N, 28), dtype=np.float32)
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        m = len(idx)
        if m == 1 and model.mode != "ind_mlp":
            # Exact 0.0 contextual residual on singletons!
            continue
        zb = torch.from_numpy(Z_split[idx][None, :, :]).to(dev)
        tb = torch.from_numpy(tok_split[idx][None, :]).to(dev)
        vb = torch.ones((1, m), dtype=torch.bool, device=dev)
        sc, p28 = model(zb, tb, vb)
        S_out[idx] = sc[0].cpu().numpy().astype(np.float32)
        P28_out[idx] = p28[0].cpu().numpy().astype(np.float32)
    return S_out, P28_out


def main() -> None:
    t0 = time.time()
    scratch_loc = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch"
    out_dir = sys.argv[1] if len(sys.argv) > 1 else ("/content/vox_full_results" if os.path.exists("/content") else os.path.join(REPO_ROOT, "results", "vox_v2_final"))
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_path = "/content/setvoice_255k_640d.npz" if os.path.exists("/content/setvoice_255k_640d.npz") else os.path.join(scratch_loc, "setvoice_255k_640d.npz")
    with np.load(sub_path, allow_pickle=False) as d_sub:
        Z_q8 = d_sub["Z_pool_q8"].copy()        # (255025, 640) int8 — only 163 MB!
        Z_sc = d_sub["Z_pool_sc"].copy()        # (255025, 10) float16 — only 5 MB!
        y_pool = d_sub["y_pool"].astype(np.int64)
        tok_pool = d_sub["tok_len_pool"].astype(np.int32)
        seg_starts = d_sub["seg_starts"].astype(np.int64)
        g_counts = d_sub["g_counts"].astype(np.int64)
        Z_comp = d_sub["Z_comp"].astype(np.float32)
        tok_comp = d_sub["tok_len_comp"].astype(np.int32)

    n_pool = len(y_pool)
    train_csv = next(
        p for p in ("/content/train.csv", "/content/NameThatLLM/train.csv", os.path.join(REPO_ROOT, "train.csv"), os.path.join(scratch_loc, "train.csv"))
        if os.path.exists(p)
    )
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)

    cl = LatentPromptClusterer(max_group_size=18)
    _, groups_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[tr_idx].astype(str).tolist()))
    _, groups_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[va_idx].astype(str).tolist()))
    _, groups_te, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[te_idx].astype(str).tolist()))

    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })

    # Codex Sec 3: Separate dense mirrors (`m >= 12`) vs natural groups (`m >= 2`) for 50% / 50% balanced sampling!
    dense_gids = np.where(g_counts >= 12)[0]
    all_gids = np.arange(len(g_counts))
    print(
        f"[SetVoice-255k] Pool={n_pool:,} rows across {len(g_counts):,} groups | Dense(>=12)={len(dense_gids):,} groups | Device={dev}",
        flush=True,
    )

    def sample_padded_batch(gids: np.ndarray, rng: np.random.Generator, allow_thin: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(gids)
        M_max = 18
        Zb = np.zeros((B, M_max, 640), dtype=np.float32)
        Yb = np.zeros((B, M_max), dtype=np.int64)
        Tb = np.zeros((B, M_max), dtype=np.int32)
        Vb = np.zeros((B, M_max), dtype=bool)
        for bi, gid in enumerate(gids):
            st = int(seg_starts[gid])
            cnt = int(g_counts[gid])
            rows = np.arange(st, st + cnt)
            rng.shuffle(rows)  # randomized row order -> enforces exact row-permutation equivariance!
            if len(rows) > M_max:
                rows = rows[:M_max]
            if allow_thin and len(rows) >= 5 and rng.random() < 0.30:
                keep_m = int(rng.integers(max(2, len(rows) // 2), len(rows) + 1))
                rows = rows[:keep_m]
            m_use = len(rows)
            q_sub = Z_q8[rows].reshape(m_use, 10, 64).astype(np.float32)
            s_sub = Z_sc[rows].astype(np.float32)[:, :, None]
            Zb[bi, :m_use] = (q_sub * s_sub).reshape(m_use, 640)
            Yb[bi, :m_use] = y_pool[rows]
            Tb[bi, :m_use] = tok_pool[rows]
            Vb[bi, :m_use] = True
        return (
            torch.from_numpy(Zb).to(dev, non_blocking=True),
            torch.from_numpy(Yb).to(dev, non_blocking=True),
            torch.from_numpy(Tb).to(dev, non_blocking=True),
            torch.from_numpy(Vb).to(dev, non_blocking=True),
        )

    save_npz: Dict[str, Any] = {"pairs_28": np.asarray(intra_28, dtype=np.int64)}
    summary: Dict[str, Any] = {"n_pool_rows": int(n_pool), "n_pool_groups": int(len(g_counts)), "n_dense_groups": int(len(dense_gids)), "models": {}}

    for mode, n_steps, bs, lr in (
        ("ind_mlp", 2200, 48, 9e-4),
        ("ctx_mlp", 2600, 48, 9e-4),
        ("set_attn", 3000, 48, 7.5e-4),
    ):
        tm = time.time()
        torch.manual_seed(2026)
        rng = np.random.default_rng(2026)
        net = MultiViewSetVoiceNet(mode=mode).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
        warmup = int(0.08 * n_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / max(warmup, 1) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(n_steps - warmup, 1)))),
        )

        net.train()
        rloss = 0.0
        for step in range(n_steps):
            # 50% dense (>=12) mirrors + 50% natural group population!
            n_d = bs // 2 if len(dense_gids) > 0 else 0
            g_d = rng.choice(dense_gids, size=n_d, replace=True) if n_d > 0 else np.empty(0, dtype=np.int64)
            g_a = rng.choice(all_gids, size=bs - n_d, replace=True)
            g_batch = np.concatenate([g_d, g_a])

            zb, yb, tb, vb = sample_padded_batch(g_batch, rng, allow_thin=(mode != "ind_mlp"))
            opt.zero_grad(set_to_none=True)
            sc, p28 = net(zb, tb, vb)
            loss = structured_batch_loss(sc, p28, yb, tb, vb, intra_28, dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
            opt.step()
            sched.step()
            rloss += float(loss.item())

            if (step + 1) % 600 == 0 or (step + 1) == n_steps:
                print(f"  [SetVoice `{mode}` step {step+1:4d}/{n_steps}] loss={rloss/min(600, step+1):.4f} ({time.time()-tm:.1f}s)", flush=True)
                rloss = 0.0

        S_tr, P28_tr = predict_blind_groups(net, Z_comp[tr_idx], tok_comp[tr_idx], groups_tr, dev)
        S_va, P28_va = predict_blind_groups(net, Z_comp[va_idx], tok_comp[va_idx], groups_va, dev)
        S_te, P28_te = predict_blind_groups(net, Z_comp[te_idx], tok_comp[te_idx], groups_te, dev)

        tr_ind = float(balanced_accuracy_score(y_tr, S_tr.argmax(1))) * 100.0
        va_ind = float(balanced_accuracy_score(y_va, S_va.argmax(1))) * 100.0

        # Standalone Pass-1 Permanent DP check on va25 (evaluation-only, 0 va25 fit!)
        from scipy.optimize import linear_sum_assignment
        pr_dp = np.zeros_like(y_va)
        for g in groups_va:
            idx = np.asarray(g)
            Mc = exact_subset_permanent_marginals(S_va[idx] / 0.65)
            rr, cc = linear_sum_assignment(-Mc)
            pr_dp[idx[rr]] = cc
        va_dp = float(balanced_accuracy_score(y_va, pr_dp)) * 100.0

        print(f"=== [SetVoice `{mode}` DONE in {time.time()-tm:.1f}s] tr55_Ind={tr_ind:.2f}% | va25_Ind={va_ind:.2f}% | va25_Pass1DP={va_dp:.2f}% ===", flush=True)
        save_npz[f"S_tr_{mode}"] = S_tr
        save_npz[f"S_va_{mode}"] = S_va
        save_npz[f"S_te_{mode}"] = S_te
        save_npz[f"P28_tr_{mode}"] = P28_tr
        save_npz[f"P28_va_{mode}"] = P28_va
        save_npz[f"P28_te_{mode}"] = P28_te
        summary["models"][mode] = {
            "tr55_oos_ind_ba_pct": round(tr_ind, 2),
            "va25_oos_ind_ba_pct": round(va_ind, 2),
            "va25_oos_pass1_dp_ba_pct": round(va_dp, 2),
            "elapsed_sec": round(time.time() - tm, 2),
        }

    np.savez_compressed(os.path.join(out_dir, "stage_h2_setvoice_255k_probs.npz"), **save_npz)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(out_dir, "stage_h2_setvoice_255k_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Stage H2 SetVoice-255k] Saved probs & summary ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
