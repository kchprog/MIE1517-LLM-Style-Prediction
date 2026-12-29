"""
Non-linear full-sequence trajectory models beyond static linear probing:
  1. Full-4096-D Multi-Stage Progression & Self-Cancelling Transition Shrinkage LDA
     (Q1, Q2, Q3, Q4, Q4-Q1 drift, Legendre slope/curvature) + Shrinkage QDA on trajectory logits.
  2. TrajectoryTCN: Multi-Scale Dilated Temporal ConvNet + 4-Head Attentive Statistics Pooling
     + full-token kinematic branch, pretrained on full 182k Open Pool & calibrated on tr55
     with strict inner-prompt early stopping (zero leakage to va25 or te20).
  3. TrajectoryBiGRUAttn: Bidirectional GRU + Self-Attention Trajectory Transformer +
     attentive pooling, directly measuring non-Markovian sequence lift over Markov & VAR(1).
"""

from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from .lda_basis import (
    ShrinkageQDA,
    fit_calibrated_score_head,
    fit_exact_lw_lda,
    fit_exact_lw_lda_streaming,
    lda_scores,
)
from .trajectory_extractor import ShardManifest, iter_compact_shards, iter_h_bins_stage_chunks


# ── Trajectory feature builder (shared by TCN & BiGRU-Attn) ───────────────────

def build_trajectory_tensor(
    v_seq: np.ndarray,
    u_seq: np.ndarray,
    tok_dyn: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build rich per-step trajectory tensor `(N, S, D_seq)` and passage-level kinematic vector `(N, D_dyn)`:
      - `v_seq`:   `(N, L, S, R)` standardized style+residual trajectory across L layers (L5, L23)
      - `dv_seq`:  `(N, L, S, R)` step-to-step velocity (0-padded at t=0)
      - `u_seq`:   `(N, S, 6)` topic-blind `lm_head` distributional waveform
      - `du_seq`:  `(N, S, 6)` distributional velocity
      - `pos`:     `(N, S, 4)` progression coordinates `[t, t^2, sin(pi*t), cos(pi*t)]` for `t in [-1, 1]`
    """
    v32 = np.asarray(v_seq, dtype=np.float32)  # (N, L, S, R)
    u32 = np.asarray(u_seq, dtype=np.float32)  # (N, S, 6)
    d32 = np.asarray(tok_dyn, dtype=np.float32)  # (N, L, 24)
    N, L, S, R = v32.shape

    # Flatten layers into channel dim: (N, S, L*R)
    v_flat = np.transpose(v32, (0, 2, 1, 3)).reshape(N, S, L * R)
    dv_flat = np.zeros_like(v_flat)
    dv_flat[:, 1:, :] = v_flat[:, 1:, :] - v_flat[:, :-1, :]

    du = np.zeros_like(u32)
    du[:, 1:, :] = u32[:, 1:, :] - u32[:, :-1, :]

    t_grid = np.linspace(-1.0, 1.0, S, dtype=np.float32)
    pos = np.stack(
        [t_grid, t_grid * t_grid, np.sin(np.pi * t_grid), np.cos(np.pi * t_grid)],
        axis=-1,
    )  # (S, 4)
    pos_b = np.broadcast_to(pos[None, :, :], (N, S, 4))

    X_seq = np.concatenate([v_flat, dv_flat, u32, du, pos_b], axis=-1).astype(np.float32)
    X_dyn = d32.reshape(N, -1).astype(np.float32)
    # Clean any rare non-finite values safely
    X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0)
    X_dyn = np.nan_to_num(X_dyn, nan=0.0, posinf=0.0, neginf=0.0)
    return X_seq, X_dyn


def fit_trajectory_normalizer_streaming(
    pool_manifest: Optional[ShardManifest],
    y_pool_i: Optional[np.ndarray],
    real_compact: Dict[str, np.ndarray],
    tr55_idx: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute exact channel-wise mean & inv_std strictly on `tr55` + pool (never touching va25/te20)."""
    seq_s1, seq_s2, seq_n = None, None, 0
    dyn_s1, dyn_s2, dyn_n = None, None, 0

    def _accum(X_seq: np.ndarray, X_dyn: np.ndarray) -> None:
        nonlocal seq_s1, seq_s2, seq_n, dyn_s1, dyn_s2, dyn_n
        sf = X_seq.reshape(-1, X_seq.shape[-1]).astype(np.float64)
        df = X_dyn.astype(np.float64)
        if seq_s1 is None:
            seq_s1 = np.zeros(sf.shape[1], dtype=np.float64)
            seq_s2 = np.zeros(sf.shape[1], dtype=np.float64)
            dyn_s1 = np.zeros(df.shape[1], dtype=np.float64)
            dyn_s2 = np.zeros(df.shape[1], dtype=np.float64)
        seq_s1 += sf.sum(axis=0)
        seq_s2 += (sf * sf).sum(axis=0)
        seq_n += len(sf)
        dyn_s1 += df.sum(axis=0)
        dyn_s2 += (df * df).sum(axis=0)
        dyn_n += len(df)

    # Real train split only
    Xs_tr, Xd_tr = build_trajectory_tensor(
        real_compact["v_seq"][tr55_idx],
        real_compact["u_seq"][tr55_idx],
        real_compact["tok_dyn"][tr55_idx],
    )
    _accum(Xs_tr, Xd_tr)

    if pool_manifest is not None and y_pool_i is not None and len(y_pool_i) > 0:
        for ch, _ in iter_compact_shards(pool_manifest, y_pool_i, keys=("v_seq", "u_seq", "tok_dyn")):
            Xs, Xd = build_trajectory_tensor(ch["v_seq"], ch["u_seq"], ch["tok_dyn"])
            _accum(Xs, Xd)

    seq_mu = (seq_s1 / max(seq_n, 1)).astype(np.float32)
    seq_inv = (1.0 / np.sqrt(np.maximum(seq_s2 / max(seq_n, 1) - (seq_s1 / max(seq_n, 1)) ** 2, 1e-6))).astype(np.float32)
    dyn_mu = (dyn_s1 / max(dyn_n, 1)).astype(np.float32)
    dyn_inv = (1.0 / np.sqrt(np.maximum(dyn_s2 / max(dyn_n, 1) - (dyn_s1 / max(dyn_n, 1)) ** 2, 1e-6))).astype(np.float32)
    return {"seq_mu": seq_mu, "seq_inv": seq_inv, "dyn_mu": dyn_mu, "dyn_inv": dyn_inv}


def apply_trajectory_normalizer(
    X_seq: np.ndarray, X_dyn: np.ndarray, norm: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    Xs = np.clip((X_seq - norm["seq_mu"]) * norm["seq_inv"], -12.0, 12.0)
    Xd = np.clip((X_dyn - norm["dyn_mu"]) * norm["dyn_inv"], -12.0, 12.0)
    return Xs.astype(np.float32), Xd.astype(np.float32)


# ── Multi-Head Attentive Statistics Pooling ───────────────────────────────────

class MultiHeadAttentiveStatsPool(nn.Module):
    """
    Learns `n_heads` progression attention distributions over the S sequence steps,
    producing concatenated attentive means and attentive standard deviations plus
    interpretable attention weights `(B, n_heads, S)`.
    """

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, n_heads),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: (B, S, D)
        scores = self.attn(h).transpose(1, 2)  # (B, H, S)
        weights = F.softmax(scores, dim=-1)    # (B, H, S)
        # Weighted mean per head: (B, H, D)
        mean = torch.bmm(weights, h)
        # Weighted std per head
        sq_mean = torch.bmm(weights, h * h)
        std = torch.sqrt(torch.clamp(sq_mean - mean * mean, min=1e-6))
        pooled = torch.cat([mean.flatten(1), std.flatten(1)], dim=-1)  # (B, 2*H*D)
        return pooled, weights


class DilatedResBlock(nn.Module):
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, S)
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + self.drop(h))


class TrajectoryTCN(nn.Module):
    """
    Model T4a: Multi-Scale Dilated Temporal ConvNet (dilations 1, 2, 4, 8) +
    4-Head Attentive Statistics Pooling + Full-Token Kinematic Branch.
    """

    def __init__(
        self,
        seq_dim: int,
        dyn_dim: int,
        n_classes: int,
        d_model: int = 192,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(seq_dim)
        self.in_proj = nn.Linear(seq_dim, d_model)
        self.blocks = nn.ModuleList(
            [DilatedResBlock(d_model, dilation=d, dropout=dropout) for d in (1, 2, 4, 8)]
        )
        self.pool = MultiHeadAttentiveStatsPool(d_model, n_heads=n_heads)
        self.dyn_branch = nn.Sequential(
            nn.LayerNorm(dyn_dim),
            nn.Dropout(dropout),
            nn.Linear(dyn_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused_dim = 2 * n_heads * d_model + 96
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_dyn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_norm(x_seq)).transpose(1, 2)  # (B, D, S)
        for blk in self.blocks:
            h = blk(h)
        h_seq = h.transpose(1, 2)  # (B, S, D)
        pooled, attn_w = self.pool(h_seq)
        d_emb = self.dyn_branch(x_dyn)
        logits = self.head(torch.cat([pooled, d_emb], dim=-1))
        return logits, attn_w


class TrajectoryBiGRUAttn(nn.Module):
    """
    Model T4b: 2-Layer Bidirectional GRU + Multi-Head Self-Attention Trajectory Transformer
    + Attentive Statistics Pooling + Full-Token Kinematic Branch.
    """

    def __init__(
        self,
        seq_dim: int,
        dyn_dim: int,
        n_classes: int,
        hidden: int = 160,
        n_heads: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        d_model = 2 * hidden
        self.in_norm = nn.LayerNorm(seq_dim)
        self.in_proj = nn.Linear(seq_dim, d_model)
        self.gru = nn.GRU(
            d_model,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pool = MultiHeadAttentiveStatsPool(d_model, n_heads=n_heads)
        self.dyn_branch = nn.Sequential(
            nn.LayerNorm(dyn_dim),
            nn.Dropout(dropout),
            nn.Linear(dyn_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused_dim = 2 * n_heads * d_model + 96
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_dyn: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.gelu(self.in_proj(self.in_norm(x_seq)))
        h_gru, _ = self.gru(h)
        h_att = self.attn_layer(h_gru)
        pooled, attn_w = self.pool(h_att)
        d_emb = self.dyn_branch(x_dyn)
        logits = self.head(torch.cat([pooled, d_emb], dim=-1))
        return logits, attn_w


def _predict_neural_batched(
    model: nn.Module,
    X_seq: np.ndarray,
    X_dyn: np.ndarray,
    device: str,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, attn_list = [], []
    with torch.no_grad():
        for i0 in range(0, len(X_seq), batch_size):
            xs = torch.tensor(X_seq[i0 : i0 + batch_size], dtype=torch.float32, device=device)
            xd = torch.tensor(X_dyn[i0 : i0 + batch_size], dtype=torch.float32, device=device)
            lg, aw = model(xs, xd)
            probs_list.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
            attn_list.append(aw.float().cpu().numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(attn_list, axis=0)


def train_trajectory_neural_probe(
    arch: str,
    pool_manifest: Optional[ShardManifest],
    y_pool_i: Optional[np.ndarray],
    real_compact: Dict[str, np.ndarray],
    y_real_i: np.ndarray,
    prompt_ids_real: np.ndarray,
    tr55_idx: np.ndarray,
    va25_idx: np.ndarray,
    te20_idx: np.ndarray,
    n_classes: int,
    norm: Dict[str, np.ndarray],
    device: str = "cuda",
    native_bf16: bool = True,
    pre_epochs: int = 8,
    ft_epochs: int = 20,
    batch_size: int = 256,
    pre_lr: float = 1e-3,
    ft_lr: float = 2e-4,
    weight_decay: float = 2e-2,
    seed: int = 42,
) -> Dict:
    """
    Leak-free two-stage neural trajectory probe training:
      - Stage 1: Streaming full-pool pretraining over all `182k` Open Pool shards (label-smoothed CE),
                 selecting best Stage-1 checkpoint strictly by inner-tr55 validation accuracy.
      - Stage 2: Low-LR real-data calibration on `tr55` using a strictly inner prompt-grouped
                 85/15 split for epoch selection, then refitting on 100% of `tr55` for `best_ep`
                 epochs (ZERO peeking at `va25` or `te20`).
      - Also produces strictly leak-free inner-OOF predictions on `tr55` for downstream OOF fusion!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Prepare normalized real splits
    Xs_tr_raw, Xd_tr_raw = build_trajectory_tensor(
        real_compact["v_seq"][tr55_idx], real_compact["u_seq"][tr55_idx], real_compact["tok_dyn"][tr55_idx]
    )
    Xs_va_raw, Xd_va_raw = build_trajectory_tensor(
        real_compact["v_seq"][va25_idx], real_compact["u_seq"][va25_idx], real_compact["tok_dyn"][va25_idx]
    )
    Xs_te_raw, Xd_te_raw = build_trajectory_tensor(
        real_compact["v_seq"][te20_idx], real_compact["u_seq"][te20_idx], real_compact["tok_dyn"][te20_idx]
    )
    Xs_tr, Xd_tr = apply_trajectory_normalizer(Xs_tr_raw, Xd_tr_raw, norm)
    Xs_va, Xd_va = apply_trajectory_normalizer(Xs_va_raw, Xd_va_raw, norm)
    Xs_te, Xd_te = apply_trajectory_normalizer(Xs_te_raw, Xd_te_raw, norm)

    y_tr = y_real_i[tr55_idx]
    p_tr = prompt_ids_real[tr55_idx]
    seq_dim, dyn_dim = Xs_tr.shape[-1], Xd_tr.shape[-1]

    def _make_model() -> nn.Module:
        if arch == "tcn":
            return TrajectoryTCN(seq_dim, dyn_dim, n_classes, d_model=192, n_heads=4, dropout=0.25).to(device)
        elif arch == "bigru_attn":
            return TrajectoryBiGRUAttn(seq_dim, dyn_dim, n_classes, hidden=160, n_heads=4, dropout=0.25).to(device)
        raise ValueError(f"Unknown arch: {arch}")

    # Strict inner prompt-grouped holdout inside tr55 for checkpoint selection
    gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 100)
    in_tr, in_va = next(gss.split(Xs_tr, y_tr, groups=p_tr))

    model = _make_model()
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    def _make_scaler():
        enabled = use_amp and not native_bf16
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", enabled=enabled)
        return torch.cuda.amp.GradScaler(enabled=enabled)
    scaler = _make_scaler()

    history = {"stage1_loss": [], "stage1_in_bal": [], "stage2_in_bal": []}

    # ── Stage 1: Full-pool streaming pretraining ──────────────────────────────
    has_pool = pool_manifest is not None and y_pool_i is not None and len(y_pool_i) > 0 and pre_epochs > 0
    if has_pool:
        cnt = np.bincount(y_pool_i, minlength=n_classes).astype(np.float32)
        cw = torch.tensor(cnt.sum() / (n_classes * np.maximum(cnt, 1.0)), device=device)
        ce_pool = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        opt = torch.optim.AdamW(model.parameters(), lr=pre_lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pre_epochs)

        best_s1, best_s1_st = -1.0, copy.deepcopy(model.state_dict())
        rng = np.random.default_rng(seed)
        offsets = np.cumsum([0] + [len(np.load(p)["tok_len"]) for p in pool_manifest.compact_paths])
        for ep in range(1, pre_epochs + 1):
            model.train()
            ep_losses = []
            # Stream shards in shuffled order each epoch (low peak RAM!)
            shard_order = rng.permutation(len(pool_manifest.compact_paths))
            for si in shard_order:
                z = np.load(pool_manifest.compact_paths[si])
                ys = y_pool_i[offsets[si] : offsets[si + 1]]
                Xs_sh, Xd_sh = build_trajectory_tensor(z["v_seq"], z["u_seq"], z["tok_dyn"])
                Xs_sh, Xd_sh = apply_trajectory_normalizer(Xs_sh, Xd_sh, norm)
                perm = rng.permutation(len(ys))
                for b0 in range(0, len(ys), batch_size):
                    idx = perm[b0 : b0 + batch_size]
                    xs = torch.tensor(Xs_sh[idx], dtype=torch.float32, device=device)
                    xd = torch.tensor(Xd_sh[idx], dtype=torch.float32, device=device)
                    yb = torch.tensor(ys[idx], dtype=torch.long, device=device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg, _ = model(xs, xd)
                        loss = ce_pool(lg, yb)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    ep_losses.append(float(loss.item()))
            sched.step()
            p_in, _ = _predict_neural_batched(model, Xs_tr[in_va], Xd_tr[in_va], device)
            in_bal = float(balanced_accuracy_score(y_tr[in_va], p_in.argmax(axis=-1)))
            history["stage1_loss"].append(float(np.mean(ep_losses)))
            history["stage1_in_bal"].append(in_bal)
            if in_bal >= best_s1:
                best_s1, best_s1_st = in_bal, copy.deepcopy(model.state_dict())
            print(f"  [{arch} S1 ep {ep:02d}/{pre_epochs}] pool_loss={np.mean(ep_losses):.4f} | inner_tr55_bal={in_bal:.4f}")
        model.load_state_dict(best_s1_st)
    stage1_state = copy.deepcopy(model.state_dict())

    # Evaluate zero-shot Stage-1 (pool-only) on va25 and te20 for scaling diagnostic
    p_va_s1, _ = _predict_neural_batched(model, Xs_va, Xd_va, device)
    p_te_s1, _ = _predict_neural_batched(model, Xs_te, Xd_te, device)

    # ── Stage 2a: Select optimal fine-tuning epoch strictly on inner tr55 split ──
    cnt_r = np.bincount(y_tr[in_tr], minlength=n_classes).astype(np.float32)
    cw_r = torch.tensor(cnt_r.sum() / (n_classes * np.maximum(cnt_r, 1.0)), device=device)
    ce_r = nn.CrossEntropyLoss(weight=cw_r, label_smoothing=0.05)

    def _run_ft(init_state: dict, tr_sub: np.ndarray, epochs_run: int, eval_sub: Optional[np.ndarray] = None):
        m = _make_model()
        m.load_state_dict(copy.deepcopy(init_state))
        opt_f = torch.optim.AdamW(m.parameters(), lr=ft_lr, weight_decay=weight_decay)
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(epochs_run, 1))
        sc_f = _make_scaler()
        rng_f = np.random.default_rng(seed + 7)
        best_ep, best_b, best_st = 1, -1.0, copy.deepcopy(m.state_dict())
        bals = []
        for ep in range(1, epochs_run + 1):
            m.train()
            perm = rng_f.permutation(len(tr_sub))
            for b0 in range(0, len(tr_sub), min(batch_size, 128)):
                idx = tr_sub[perm[b0 : b0 + min(batch_size, 128)]]
                xs = torch.tensor(Xs_tr[idx], dtype=torch.float32, device=device)
                xd = torch.tensor(Xd_tr[idx], dtype=torch.float32, device=device)
                yb = torch.tensor(y_tr[idx], dtype=torch.long, device=device)
                opt_f.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg, _ = m(xs, xd)
                    loss = ce_r(lg, yb)
                if sc_f.is_enabled():
                    sc_f.scale(loss).backward()
                    sc_f.unscale_(opt_f)
                    nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    sc_f.step(opt_f)
                    sc_f.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt_f.step()
            sched_f.step()
            if eval_sub is not None:
                pe, _ = _predict_neural_batched(m, Xs_tr[eval_sub], Xd_tr[eval_sub], device)
                b = float(balanced_accuracy_score(y_tr[eval_sub], pe.argmax(axis=-1)))
                bals.append(b)
                if b >= best_b:
                    best_b, best_ep, best_st = b, ep, copy.deepcopy(m.state_dict())
        if eval_sub is not None:
            m.load_state_dict(best_st)
        return m, best_ep, best_b, bals

    _, best_ft_ep, best_in_bal, s2_bals = _run_ft(stage1_state, in_tr, ft_epochs, eval_sub=in_va)
    history["stage2_in_bal"] = s2_bals
    print(f"  [{arch} S2 inner-CV] selected ft_epochs={best_ft_ep} (inner_tr55_bal={best_in_bal:.4f})")

    # ── Stage 2b: Generate leak-free 5-fold inner OOF on tr55 (for downstream fusion) ──
    from .config_data import inner_prompt_folds

    oof_tr = np.zeros((len(tr55_idx), n_classes), dtype=np.float32)
    for itr, iva in inner_prompt_folds(p_tr, n_splits=5):
        m_fold, _, _, _ = _run_ft(stage1_state, itr, best_ft_ep, eval_sub=None)
        oof_tr[iva], _ = _predict_neural_batched(m_fold, Xs_tr[iva], Xd_tr[iva], device)

    # ── Stage 2c: Final refit on 100% of tr55 for exactly `best_ft_ep` epochs ──
    final_model, _, _, _ = _run_ft(stage1_state, np.arange(len(tr55_idx)), best_ft_ep, eval_sub=None)
    p_va, attn_va = _predict_neural_batched(final_model, Xs_va, Xd_va, device)
    p_te, attn_te = _predict_neural_batched(final_model, Xs_te, Xd_te, device)

    return {
        "arch": arch,
        "best_ft_ep": best_ft_ep,
        "oof_tr": oof_tr,
        "p_va_s1": p_va_s1,
        "p_te_s1": p_te_s1,
        "p_va": p_va,
        "p_te": p_te,
        "attn_va": attn_va,  # (N_va, 4, 32)
        "attn_te": attn_te,  # (N_te, 4, 32)
        "history": history,
    }


# ── Model T1 & T5: Full-4096-D Multi-Stage Progression & Self-Cancelling Transition LDA + QDA ──

STAGE_TRANSFORMS = {
    "mean": lambda hb: hb.astype(np.float32).mean(axis=1),
    "Q1_open": lambda hb: hb[:, 0, :].astype(np.float32),
    "Q2_early": lambda hb: hb[:, 1, :].astype(np.float32),
    "Q3_late": lambda hb: hb[:, 2, :].astype(np.float32),
    "Q4_close": lambda hb: hb[:, 3, :].astype(np.float32),
    "delta_Q4_Q1": lambda hb: hb[:, 3, :].astype(np.float32) - hb[:, 0, :].astype(np.float32),
    "legendre_slope": lambda hb: (
        -0.75 * hb[:, 0, :].astype(np.float32)
        - 0.25 * hb[:, 1, :].astype(np.float32)
        + 0.25 * hb[:, 2, :].astype(np.float32)
        + 0.75 * hb[:, 3, :].astype(np.float32)
    ),
    "legendre_curv": lambda hb: (
        0.5 * hb[:, 0, :].astype(np.float32)
        - 0.5 * hb[:, 1, :].astype(np.float32)
        - 0.5 * hb[:, 2, :].astype(np.float32)
        + 0.5 * hb[:, 3, :].astype(np.float32)
    ),
}


def run_multistage_full4096_trajectory_lda(
    real_h_bins: np.ndarray,
    pool_manifest: Optional[ShardManifest],
    y_pool_i: Optional[np.ndarray],
    y_real_i: np.ndarray,
    prompt_ids_real: np.ndarray,
    tr55_idx: np.ndarray,
    va25_idx: np.ndarray,
    te20_idx: np.ndarray,
    layer_ids: Tuple[int, ...],
    n_classes: int,
    stages: Sequence[str] = (
        "mean",
        "Q1_open",
        "Q2_early",
        "Q3_late",
        "Q4_close",
        "delta_Q4_Q1",
        "legendre_slope",
        "legendre_curv",
    ),
) -> Dict:
    """
    Fit exact Ledoit-Wolf Shrinkage LDA in full 4,096-D space across ALL `tr55 + full_pool` passages
    for each progression stage & trajectory differential (`mean`, `Q1..Q4`, `Q4-Q1`, `slope`, `curv`),
    plus a Regularized Shrinkage QDA head on the stacked multi-stage progression discriminant space.
    """
    p_dim = real_h_bins.shape[-1]
    has_pool = (
        pool_manifest is not None
        and y_pool_i is not None
        and len(y_pool_i) > 0
        and all(bp is not None for bp in pool_manifest.bins_paths)
    )

    stage_results: Dict[str, Dict] = {}
    stacked_tr, stacked_va, stacked_te = [], [], []
    q_only_tr, q_only_va, q_only_te = [], [], []

    for j, lid in enumerate(layer_ids):
        hb_real_l = real_h_bins[:, j]  # (N_real, 4, 4096)
        for st_name in stages:
            fn = STAGE_TRANSFORMS[st_name]
            X_real_s = fn(hb_real_l)
            X_tr_s = X_real_s[tr55_idx]
            X_va_s = X_real_s[va25_idx]
            X_te_s = X_real_s[te20_idx]

            if has_pool:
                def _chunk_iter(_j=j, _fn=fn, _xtr=X_tr_s, _ytr=y_real_i[tr55_idx]):
                    yield from iter_h_bins_stage_chunks(pool_manifest, y_pool_i, _j, _fn)
                    yield _xtr, _ytr

                lda_params = fit_exact_lw_lda_streaming(_chunk_iter, n_classes=n_classes, p=p_dim, class_batch_size=6)
            else:
                lda_params = fit_exact_lw_lda(X_tr_s, y_real_i[tr55_idx], n_classes=n_classes)

            s_tr = lda_scores(X_tr_s, lda_params)
            s_va = lda_scores(X_va_s, lda_params)
            s_te = lda_scores(X_te_s, lda_params)

            oof_tr, (p_va, p_te), best_c = fit_calibrated_score_head(
                s_tr, y_real_i[tr55_idx], prompt_ids_real[tr55_idx], [s_va, s_te]
            )
            key = f"L{lid}_{st_name}"
            stage_results[key] = {
                "alpha": float(lda_params[4]),
                "best_C": best_c,
                "s_tr": s_tr,
                "s_va": s_va,
                "s_te": s_te,
                "oof_tr": oof_tr,
                "p_va": p_va,
                "p_te": p_te,
            }
            if st_name in ("Q1_open", "Q2_early", "Q3_late", "Q4_close"):
                q_only_tr.append(s_tr)
                q_only_va.append(s_va)
                q_only_te.append(s_te)
            if st_name != "mean":
                stacked_tr.append(s_tr)
                stacked_va.append(s_va)
                stacked_te.append(s_te)
            print(
                f"  [Full-4096 LDA {key:18s}] LW alpha={lda_params[4]:.4f} | "
                f"inner_tr_oof_bal={balanced_accuracy_score(y_real_i[tr55_idx], oof_tr.argmax(-1)):.4f}"
            )

    # Non-linear Shrinkage QDA on stacked 4-stage progression discriminant coordinates (Q1..Q4 across L5 & L23)
    Xq_tr = np.hstack(q_only_tr)
    Xq_va = np.hstack(q_only_va)
    Xq_te = np.hstack(q_only_te)
    from .config_data import inner_prompt_folds

    folds = inner_prompt_folds(prompt_ids_real[tr55_idx], n_splits=5)
    best_gamma, best_qda_bal, best_qda_oof = 0.5, -1.0, None
    for gamma in (0.15, 0.35, 0.55, 0.75, 0.90):
        oof = np.zeros((len(tr55_idx), n_classes), dtype=np.float32)
        for itr, iva in folds:
            qda = ShrinkageQDA(gamma=gamma).fit(Xq_tr[itr], y_real_i[tr55_idx][itr], n_classes)
            oof[iva] = qda.predict_proba(Xq_tr[iva])
        bal = float(balanced_accuracy_score(y_real_i[tr55_idx], oof.argmax(axis=-1)))
        if bal > best_qda_bal:
            best_qda_bal, best_gamma, best_qda_oof = bal, gamma, oof

    qda_full = ShrinkageQDA(gamma=best_gamma).fit(Xq_tr, y_real_i[tr55_idx], n_classes)
    # Calibrate QDA log-scores via inner-CV head for well-calibrated probabilities
    qda_s_tr = qda_full.log_scores(Xq_tr)
    qda_s_va = qda_full.log_scores(Xq_va)
    qda_s_te = qda_full.log_scores(Xq_te)
    qda_oof_cal, (qda_p_va, qda_p_te), qda_c = fit_calibrated_score_head(
        qda_s_tr, y_real_i[tr55_idx], prompt_ids_real[tr55_idx], [qda_s_va, qda_s_te]
    )

    # Joint multi-stage + differential calibrated linear/ridge stack over Q1..Q4 + slope + curv + delta
    Xall_tr = np.hstack(stacked_tr)
    Xall_va = np.hstack(stacked_va)
    Xall_te = np.hstack(stacked_te)
    joint_oof, (joint_p_va, joint_p_te), joint_c = fit_calibrated_score_head(
        Xall_tr, y_real_i[tr55_idx], prompt_ids_real[tr55_idx], [Xall_va, Xall_te], C_grid=(0.01, 0.05, 0.1, 0.3, 1.0)
    )

    return {
        "stages": stage_results,
        "qda_multistage": {
            "best_gamma": best_gamma,
            "best_C": qda_c,
            "oof_tr": qda_oof_cal,
            "p_va": qda_p_va,
            "p_te": qda_p_te,
        },
        "joint_multistage_stack": {
            "best_C": joint_c,
            "oof_tr": joint_oof,
            "p_va": joint_p_va,
            "p_te": joint_p_te,
        },
    }
