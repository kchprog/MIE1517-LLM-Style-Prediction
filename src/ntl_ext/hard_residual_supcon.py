"""
DRIFT-HardSupCon: LDA-Whitened Multi-View Residual-Trajectory Encoder with:
  1. Analytical Mahalanobis-Whitened Front-End (closed-form 182k Shrinkage LDA coordinates
     across static mean, depth residual, causal running innovation, syntactic contrast,
     sentence cadence, clause-boundary impulse, and Q1..Q4 passage progression!)
  2. Dual-Stream Architecture:
       - Branch A (Static + Syntactic/Depth Residual MLP with Residual Gating)
       - Branch B (Passage-Centered Temporal Residual Trajectory TCN + 4-Head Attentive Pooling
                   over topic-cancelled `v_t - mean(v)`, velocity `dv_t`, `u_seq`, and 48-D syntactic Markov features!)
  3. Cross-Batch Memory Bank (`Q=2048`) Online Hard-Negative Mirror-SupCon + CosFace Angular Margin:
       - Dynamically upweights the hardest intra-batch & memory-queue negatives per anchor via
         `w_hard(i, k) = exp(gamma_hard * stop_grad(cos(z_i, z_k)))`
       - Combines dynamic hardness with explicit intra-lab sibling & same-prompt mirror penalties
         plus quadratic margin repulsion `ReLU(cos - m_sib)^2`
       - CosFace angular-margin classifier head `s * (cos(theta_y) - m_cos)` for crisp sibling separation
  4. Two-Round Pangram-Style Pool Hard-Negative Mining:
       - After Round 1 on the full 182k pool, scores every pool passage to find lowest-margin
         boundary examples and oversamples those hard passages (and their prompt mirrors) 3x in Round 2!
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

from .config_data import get_labs, inner_prompt_folds


class SubCenterAdaFaceHead(nn.Module):
    """
    Sub-Center AdaFace angular-margin head (Deng et al., ECCV 2020 + Kim et al., CVPR 2022):
      - K=3 sub-centers per model (`cos_m = max_k <h_hat, w_{m,k}>`) handle multi-genre style modes
      - Feature-norm quality proxy `q_hat = clip((||h|| - mu) / sd, -1, 1)` adaptively scales
        angular vs additive cosine margins (hard/short passages get softer margins; rich passages
        get sharper sibling-separating angular margins!).
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        n_subcenters: int = 3,
        scale: float = 16.0,
        margin: float = 0.22,
        h_scale: float = 0.33,
        ema_alpha: float = 0.02,
    ):
        super().__init__()
        self.n_classes = int(n_classes)
        self.n_subcenters = int(n_subcenters)
        self.weight = nn.Parameter(torch.empty(n_classes * n_subcenters, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)
        self.h_scale = float(h_scale)
        self.ema_alpha = float(ema_alpha)
        self.register_buffer("norm_mean", torch.tensor(10.0))
        self.register_buffer("norm_std", torch.tensor(3.0))

    def forward(self, h: torch.Tensor, y: Optional[torch.Tensor] = None) -> torch.Tensor:
        norms = torch.linalg.norm(h.float(), dim=-1, keepdim=True).clamp(min=1e-4, max=100.0)
        h_n = F.normalize(h.float(), dim=-1)
        w_n = F.normalize(self.weight.float(), dim=-1)
        cos_all = (h_n @ w_n.T).view(-1, self.n_classes, self.n_subcenters)
        cos = cos_all.max(dim=-1).values  # (B, C)

        if y is not None and self.training and self.margin > 0.0:
            with torch.no_grad():
                b_mean = norms.mean()
                b_std = norms.std(unbiased=False).clamp_min(1e-3)
                self.norm_mean.mul_(1.0 - self.ema_alpha).add_(self.ema_alpha * b_mean)
                self.norm_std.mul_(1.0 - self.ema_alpha).add_(self.ema_alpha * b_std)
                q_hat = torch.clamp(((norms - self.norm_mean) / self.norm_std.clamp_min(1e-3)) * self.h_scale, -1.0, 1.0)
            m_ang = -self.margin * q_hat           # (B, 1)
            m_add = self.margin * q_hat + self.margin
            one_hot = F.one_hot(y, num_classes=self.n_classes).to(dtype=cos.dtype)
            # Apply AdaFace angular + additive margin strictly to target logit
            cos_clamped = cos.clamp(-1.0 + 1e-5, 1.0 - 1e-5)
            theta = torch.acos(cos_clamped)
            cos_target = torch.cos((theta + m_ang).clamp(0.0, math.pi)) - m_add
            cos = torch.where(one_hot > 0.5, cos_target, cos)
        return (cos * self.scale).to(dtype=h.dtype)


# Backward-compatible alias
CosFaceHead = SubCenterAdaFaceHead


class PromptMirrorBatchSampler:
    """
    Yields mini-batches constructed from complete/multi-model prompt mirror groups so same-prompt
    inter-lab mirrors and intra-lab sibling mirrors co-occur inside EVERY mini-batch (fixing the
    uniform-shuffle ~1.3% mirror co-occurrence bug!).
    """

    def __init__(self, indices: np.ndarray, prompt_ids: np.ndarray, batch_size: int = 256, seed: int = 0):
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        groups: Dict[int, List[int]] = {}
        for idx in indices.tolist():
            groups.setdefault(int(prompt_ids[idx]), []).append(idx)
        # Keep multi-model prompt groups together; pack small single-model prompts into chunks
        self.multi_groups = [np.asarray(v, dtype=np.int64) for v in groups.values() if len(v) >= 2]
        self.singles = np.asarray([v[0] for v in groups.values() if len(v) == 1], dtype=np.int64)

    def __iter__(self):
        rng = self.rng
        order_g = rng.permutation(len(self.multi_groups))
        # Interleave singles into chunks of 18 so every batch mixes mirrors + diverse negatives
        s_perm = rng.permutation(self.singles) if len(self.singles) > 0 else np.empty(0, dtype=np.int64)
        s_chunks = [s_perm[i : i + 18] for i in range(0, len(s_perm), 18)]
        units = [self.multi_groups[i] for i in order_g] + s_chunks
        u_order = rng.permutation(len(units))

        cur: List[np.ndarray] = []
        cur_n = 0
        for ui in u_order:
            u = units[ui]
            if cur_n > 0 and cur_n + len(u) > self.batch_size:
                yield np.concatenate(cur, axis=0)
                cur, cur_n = [], 0
            cur.append(u)
            cur_n += len(u)
        if cur:
            yield np.concatenate(cur, axis=0)


def intra_lab_circle_loss(
    z: torch.Tensor,
    y_model: torch.Tensor,
    y_lab: torch.Tensor,
    prompt_ids: torch.Tensor,
    margin: float = 0.25,
    gamma: float = 24.0,
) -> torch.Tensor:
    """
    Self-Paced Circle Loss (Sun et al., CVPR 2020) strictly over cross-prompt positives vs.
    intra-lab sibling negatives (with 2x emphasis on same-prompt sibling mirrors).
    """
    z_f = z.float()
    B = z_f.size(0)
    cos = z_f @ z_f.T
    eye = torch.eye(B, dtype=torch.bool, device=z_f.device)
    same_model = (y_model[:, None] == y_model[None, :]) & ~eye
    same_lab = (y_lab[:, None] == y_lab[None, :]) & ~eye
    same_prompt = (prompt_ids[:, None] == prompt_ids[None, :]) & ~eye

    pos_mask = same_model & ~same_prompt
    sib_neg = (~same_model) & same_lab & ~eye
    valid = (pos_mask.sum(dim=1) > 0) & (sib_neg.sum(dim=1) > 0)
    if not valid.any():
        return z_f.sum() * 0.0

    O_p = 1.0 + margin
    O_n = -margin
    delta_p = 1.0 - margin
    delta_n = margin

    alpha_p = F.relu(O_p - cos.detach())
    alpha_n = F.relu(cos.detach() - O_n)

    logit_p = -gamma * alpha_p * (cos - delta_p)
    logit_n = gamma * alpha_n * (cos - delta_n)
    # Give same-prompt sibling mirrors +log(2) weight inside Circle Loss denominator
    logit_n = logit_n + torch.where(sib_neg & same_prompt, math.log(2.0), 0.0)

    logit_p = logit_p.masked_fill(~pos_mask, float("-inf"))
    logit_n = logit_n.masked_fill(~sib_neg, float("-inf"))

    lse_p = torch.logsumexp(logit_p[valid], dim=1)
    lse_n = torch.logsumexp(logit_n[valid], dim=1)
    return F.softplus(lse_p + lse_n).mean()


class _ResidualConvBlock(nn.Module):
    def __init__(self, d_model: int, dilation: int, dropout: float = 0.25):
        super().__init__()
        self.c1 = nn.Conv1d(d_model, d_model, 3, padding=dilation, dilation=dilation)
        self.n1 = nn.GroupNorm(8, d_model)
        self.c2 = nn.Conv1d(d_model, d_model, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(8, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(x)))
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return F.gelu(x + self.drop(h))


class DRIFTResidualSupConNet(nn.Module):
    """
    Dual-stream fingerprint encoder fusing:
      - `x_views`: `(B, D_views)` analytically LDA-whitened multi-view residual & syntactic scores
                   + 48-D syntactic Markov vector + full-token kinematics
      - `x_seq`:   `(B, S, D_seq)` passage-centered temporal residual trajectory `(v_t - mean(v))`,
                   step velocity `dv_t`, `lm_head` distributional waveform `u_seq`, and progress coords
    Outputs:
      - `logits`:  `(B, C)` CosFace angular-margin logits
      - `z`:       `(B, proj_dim)` L2-normalized hypersphere embedding for Hard-Negative Mirror-SupCon
      - `h_fuse`:  `(B, d_fuse)` pre-projection fused fingerprint representation
      - `attn_w`:  `(B, n_heads, S)` interpretable temporal attention weights
    """

    def __init__(
        self,
        views_dim: int,
        seq_dim: int,
        n_classes: int,
        d_branch: int = 256,
        d_seq: int = 160,
        proj_dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
        cos_scale: float = 16.0,
        cos_margin: float = 0.20,
    ):
        super().__init__()
        # Branch A: Multi-view LDA-whitened residual & syntactic fingerprint MLP with residual skip
        self.view_in = nn.Sequential(
            nn.LayerNorm(views_dim),
            nn.Dropout(dropout),
            nn.Linear(views_dim, d_branch),
            nn.GELU(),
        )
        self.view_res = nn.Sequential(
            nn.LayerNorm(d_branch),
            nn.Dropout(dropout),
            nn.Linear(d_branch, d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_branch, d_branch),
        )

        # Branch B: Passage-centered residual trajectory TCN + multi-head attentive stats pooling
        self.seq_in = nn.Sequential(nn.LayerNorm(seq_dim), nn.Linear(seq_dim, d_seq))
        self.tcn = nn.ModuleList(
            [_ResidualConvBlock(d_seq, dilation=d, dropout=dropout) for d in (1, 2, 4, 8)]
        )
        self.attn_score = nn.Sequential(
            nn.Linear(d_seq, d_seq // 2),
            nn.Tanh(),
            nn.Linear(d_seq // 2, n_heads),
        )
        self.seq_out = nn.Sequential(
            nn.LayerNorm(2 * n_heads * d_seq),
            nn.Dropout(dropout),
            nn.Linear(2 * n_heads * d_seq, d_branch),
            nn.GELU(),
        )

        # Learned cross-stream feature-wise gate: dynamically weights static/syntactic vs trajectory residuals!
        self.gate = nn.Sequential(
            nn.Linear(2 * d_branch, d_branch),
            nn.Sigmoid(),
        )
        self.fuse_norm = nn.LayerNorm(d_branch)
        self.proj = nn.Sequential(
            nn.Linear(d_branch, d_branch),
            nn.GELU(),
            nn.Linear(d_branch, proj_dim),
        )
        self.head = CosFaceHead(d_branch, n_classes, scale=cos_scale, margin=cos_margin)

    def forward(
        self,
        x_views: torch.Tensor,
        x_seq: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hv0 = self.view_in(x_views)
        hv = hv0 + 0.5 * self.view_res(hv0)  # (B, d_branch)

        hs = self.seq_in(x_seq).transpose(1, 2)  # (B, d_seq, S)
        for blk in self.tcn:
            hs = blk(hs)
        hs = hs.transpose(1, 2)  # (B, S, d_seq)

        aw = F.softmax(self.attn_score(hs).transpose(1, 2), dim=-1)  # (B, H, S)
        mu = torch.bmm(aw, hs)
        sd = torch.sqrt(torch.clamp(torch.bmm(aw, hs * hs) - mu * mu, min=1e-6))
        ht = self.seq_out(torch.cat([mu.flatten(1), sd.flatten(1)], dim=-1))  # (B, d_branch)

        g = self.gate(torch.cat([hv, ht], dim=-1))
        h_fuse = self.fuse_norm(g * hv + (1.0 - g) * ht + 0.25 * (hv + ht))
        z = F.normalize(self.proj(h_fuse), dim=-1)
        logits = self.head(h_fuse, y=y)
        return logits, z, h_fuse, aw


class EmbeddingMemoryBank:
    """FIFO cross-batch memory queue (XBM / MoCo style) for rich online hard-negative mining."""

    def __init__(self, capacity: int, dim: int, device: str):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.device = device
        self.z = torch.empty((0, dim), dtype=torch.float32, device=device)
        self.y = torch.empty((0,), dtype=torch.long, device=device)
        self.lab = torch.empty((0,), dtype=torch.long, device=device)
        self.pid = torch.empty((0,), dtype=torch.long, device=device)

    @torch.no_grad()
    def enqueue(self, z_b: torch.Tensor, y_b: torch.Tensor, lab_b: torch.Tensor, pid_b: torch.Tensor) -> None:
        self.z = torch.cat([self.z, z_b.detach().float()], dim=0)[-self.capacity :]
        self.y = torch.cat([self.y, y_b.detach().long()], dim=0)[-self.capacity :]
        self.lab = torch.cat([self.lab, lab_b.detach().long()], dim=0)[-self.capacity :]
        self.pid = torch.cat([self.pid, pid_b.detach().long()], dim=0)[-self.capacity :]


def online_hard_mirror_supcon_loss(
    z: torch.Tensor,
    y_model: torch.Tensor,
    y_lab: torch.Tensor,
    prompt_ids: torch.Tensor,
    queue: Optional[EmbeddingMemoryBank] = None,
    tau: float = 0.08,
    w_mirror: float = 2.0,
    w_sibling: float = 16.0,
    w_sib_mirror: float = 32.0,
    hard_beta: float = 3.0,
    m_sib: float = 0.22,
    beta_margin: float = 4.0,
) -> torch.Tensor:
    """
    Upgraded Online Hard-Negative Sibling-Mirror-SupCon with Cross-Batch Memory Bank:
      - Anchors `z` (B, D) contrasted against `[z; queue.z]` (B + Q, D).
      - Positives: same model, different prompt (forces prompt-shadow invariance).
      - Negatives receive BOTH structural weights (`w_mirror`, `w_sibling`, `w_sib_mirror`) AND
        **dynamic online hardness weights** `exp(hard_beta * stop_grad(cos_ik))` normalized per anchor,
        automatically mining the hardest boundary twins (whether intra-lab OR cross-lab lookalikes!).
      - Quadratic close-clustering margin penalty `ReLU(cos - m_sib)^2` on intra-lab siblings and
        top-k hardest cross-lab false-twin negatives.
    """
    z_f = z.float()
    B = z_f.size(0)
    if queue is not None and len(queue.y) > 0:
        z_all = torch.cat([z_f, queue.z], dim=0)
        y_all = torch.cat([y_model, queue.y], dim=0)
        l_all = torch.cat([y_lab, queue.lab], dim=0)
        p_all = torch.cat([prompt_ids, queue.pid], dim=0)
    else:
        z_all, y_all, l_all, p_all = z_f, y_model, y_lab, prompt_ids

    M = z_all.size(0)
    cos = z_f @ z_all.T  # (B, M)
    sim = cos / tau

    self_mask = torch.zeros((B, M), dtype=torch.bool, device=z_f.device)
    self_mask[torch.arange(B, device=z_f.device), torch.arange(B, device=z_f.device)] = True

    same_model = (y_model[:, None] == y_all[None, :]) & ~self_mask
    same_lab = (y_lab[:, None] == l_all[None, :]) & ~self_mask
    same_prompt = (prompt_ids[:, None] == p_all[None, :]) & ~self_mask

    pos_mask = same_model & ~same_prompt
    valid = pos_mask.sum(dim=1) > 0
    if not valid.any():
        return z_f.sum() * 0.0

    neg = ~same_model & ~self_mask
    log_w = torch.zeros((B, M), dtype=torch.float32, device=z_f.device)
    log_w = log_w.masked_fill(neg & same_prompt & ~same_lab, math.log(w_mirror))
    log_w = log_w.masked_fill(neg & ~same_prompt & same_lab, math.log(w_sibling))
    log_w = log_w.masked_fill(neg & same_prompt & same_lab, math.log(w_sib_mirror))

    # Dynamic online hard-negative weighting (stop-gradient): sharpens gradient onto closest boundary negatives
    if hard_beta > 0.0:
        with torch.no_grad():
            cos_neg = cos.detach().masked_fill(~neg, -2.0)
            # Zero-centered relative hardness so average negative weight scale stays well-conditioned
            neg_mean = (cos.detach() * neg.float()).sum(dim=1, keepdim=True) / neg.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            hard_bonus = torch.clamp(hard_beta * (cos_neg - neg_mean), min=-2.0, max=4.0)
        log_w = torch.where(neg, log_w + hard_bonus, log_w)

    log_w = log_w.masked_fill(self_mask, float("-inf"))
    denom = torch.logsumexp(sim + log_w, dim=1, keepdim=True)
    supcon = -((sim - denom) * pos_mask.float()).sum(dim=1)[valid] / pos_mask.sum(dim=1)[valid]
    loss = supcon.mean()

    # Quadratic repulsion on intra-lab siblings AND top-8 hardest cross-lab lookalikes per anchor
    if beta_margin > 0.0 and neg.any():
        sib_neg = neg & same_lab
        with torch.no_grad():
            cross_cos = cos.detach().masked_fill(~(neg & ~same_lab), -2.0)
            k_hard = min(8, M)
            topk_idx = torch.topk(cross_cos, k=k_hard, dim=1).indices
            hard_cross = torch.zeros_like(neg)
            hard_cross.scatter_(1, topk_idx, True)
            hard_cross = hard_cross & neg & ~same_lab

        target_neg = sib_neg | hard_cross
        if target_neg.any():
            excess = F.relu(cos - m_sib).pow(2)
            w_m = torch.where(
                sib_neg & same_prompt,
                torch.tensor(2.5, device=z_f.device),
                torch.where(sib_neg, torch.tensor(1.5, device=z_f.device), torch.tensor(1.0, device=z_f.device)),
            )
            margin_loss = (excess * w_m * target_neg.float()).sum() / (w_m * target_neg.float()).sum().clamp_min(1.0)
            loss = loss + beta_margin * margin_loss

    return loss


def build_centered_residual_seq(
    v_seq: np.ndarray,
    u_seq: np.ndarray,
) -> np.ndarray:
    """
    Build passage-centered temporal residual sequence `(N, S, D_seq)` where static passage mean is
    explicitly subtracted so Branch B focuses purely on HOW hidden states evolve across the passage:
      - `v_centered = v_t - mean_t(v_t)`  (L * R channels — static prompt shadow cancels!)
      - `dv_t       = v_t - v_{t-1}`      (L * R channels — instantaneous velocity!)
      - `u_seq` & `du_seq`                (12 channels — topic-blind lm_head entropy/curvature dynamics!)
      - `pos`                             (4 channels — [t, t^2, sin(pi*t), cos(pi*t)])
    """
    v32 = np.asarray(v_seq, dtype=np.float32)  # (N, L, S, R)
    u32 = np.asarray(u_seq, dtype=np.float32)  # (N, S, 6)
    N, L, S, R = v32.shape
    v_flat = np.transpose(v32, (0, 2, 1, 3)).reshape(N, S, L * R)
    v_centered = v_flat - v_flat.mean(axis=1, keepdims=True)
    dv = np.zeros_like(v_flat)
    dv[:, 1:, :] = v_flat[:, 1:, :] - v_flat[:, :-1, :]

    du = np.zeros_like(u32)
    du[:, 1:, :] = u32[:, 1:, :] - u32[:, :-1, :]

    t_grid = np.linspace(-1.0, 1.0, S, dtype=np.float32)
    pos = np.broadcast_to(
        np.stack([t_grid, t_grid * t_grid, np.sin(np.pi * t_grid), np.cos(np.pi * t_grid)], axis=-1)[None, :, :],
        (N, S, 4),
    )
    out = np.concatenate([v_centered, dv, u32, du, pos], axis=-1).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def _predict_drift_batched(
    model: DRIFTResidualSupConNet,
    X_views: np.ndarray,
    X_seq: np.ndarray,
    device: str,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    p_list, z_list, aw_list = [], [], []
    for i0 in range(0, len(X_views), batch_size):
        xv = torch.tensor(X_views[i0 : i0 + batch_size], dtype=torch.float32, device=device)
        xs = torch.tensor(X_seq[i0 : i0 + batch_size], dtype=torch.float32, device=device)
        lg, z, _, aw = model(xv, xs, y=None)
        p_list.append(F.softmax(lg.float(), dim=-1).cpu().numpy())
        z_list.append(z.float().cpu().numpy())
        aw_list.append(aw.float().cpu().numpy())
    return np.concatenate(p_list, axis=0), np.concatenate(z_list, axis=0), np.concatenate(aw_list, axis=0)


def _compute_margin_hardness(probs: np.ndarray, y_int: np.ndarray) -> np.ndarray:
    """Return per-sample hardness = max_{c != y} p_c - p_y in [-1, +1] (higher = harder / misclassified)."""
    N = len(y_int)
    p_true = probs[np.arange(N), y_int]
    p_copy = probs.copy()
    p_copy[np.arange(N), y_int] = -1.0
    p_rival = p_copy.max(axis=-1)
    return (p_rival - p_true).astype(np.float32)


def train_drift_hard_supcon(
    X_views_pool: Optional[np.ndarray],
    v_seq_pool_f16: Optional[np.ndarray],
    u_seq_pool_f16: Optional[np.ndarray],
    y_pool_i: Optional[np.ndarray],
    p_pool_id: Optional[np.ndarray],
    X_views_real: np.ndarray,
    v_seq_real_f16: np.ndarray,
    u_seq_real_f16: np.ndarray,
    y_real_i: np.ndarray,
    p_real_id: np.ndarray,
    classes: Sequence[str],
    tr55_idx: np.ndarray,
    va25_idx: np.ndarray,
    te20_idx: np.ndarray,
    device: str = "cuda",
    native_bf16: bool = True,
    round1_epochs: int = 10,
    round2_epochs: int = 6,
    ft_epochs: int = 18,
    batch_size: int = 256,
    lr: float = 8e-4,
    ft_lr: float = 2e-4,
    weight_decay: float = 2.5e-2,
    supcon_lam: float = 0.50,
    hard_mine_frac: float = 0.25,
    hard_oversample: int = 3,
    queue_size: int = 2048,
    seed: int = 42,
) -> Dict:
    """
    End-to-end strictly leak-free training of `DRIFTResidualSupConNet`:
      - Keeps peak CPU RAM under ~1.5 GB for all 182k pool rows by assembling centered
        residual sequences `(v_t - mean(v), dv_t, u_seq, du_seq, pos)` on the fly per batch
        from compact fp16 `(v_seq_pool_f16, u_seq_pool_f16)`!
      - Round 1: Pretrains on full pool with CosFace + Online Hard-Negative Memory-Bank Mirror-SupCon.
      - Pangram-Style Hard-Negative Mining: Scores all pool rows after Round 1, mines the hardest
        `hard_mine_frac` (25%) boundary/misclassified examples, and oversamples them in Round 2.
      - Stage 2: Low-LR calibration on `tr55`, selecting stopping epoch strictly on inner prompt-grouped
        holdout inside `tr55`, plus 5-fold inner OOF probs on `tr55` for leak-free fusion.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(classes)
    cls_labs = get_labs(classes)
    lab_uniq = sorted(set(cls_labs))
    l2i = {lb: i for i, lb in enumerate(lab_uniq)}
    cls_to_lab_i = np.array([l2i[lb] for lb in cls_labs], dtype=np.int64)

    X_seq_real = build_centered_residual_seq(v_seq_real_f16, u_seq_real_f16)
    has_pool = (
        X_views_pool is not None
        and v_seq_pool_f16 is not None
        and u_seq_pool_f16 is not None
        and y_pool_i is not None
        and len(y_pool_i) > 0
    )

    # 1. Fit leak-free normalizers strictly on pool + tr55 (streaming over pool)
    if has_pool:
        v_s1 = X_views_real[tr55_idx].sum(axis=0, dtype=np.float64)
        v_s2 = (X_views_real[tr55_idx].astype(np.float64) ** 2).sum(axis=0)
        v_n = len(tr55_idx)
        for i0 in range(0, len(X_views_pool), 8192):
            blk = X_views_pool[i0 : i0 + 8192].astype(np.float64)
            v_s1 += blk.sum(axis=0)
            v_s2 += (blk * blk).sum(axis=0)
            v_n += len(blk)
        v_mu = (v_s1 / v_n).astype(np.float32)
        v_var = np.maximum(v_s2 / v_n - (v_s1 / v_n) ** 2, 1e-6)

        sf_r = X_seq_real[tr55_idx].reshape(-1, X_seq_real.shape[-1]).astype(np.float64)
        s1 = sf_r.sum(axis=0)
        s2 = (sf_r * sf_r).sum(axis=0)
        sn = len(sf_r)
        for i0 in range(0, len(y_pool_i), 4096):
            blk = build_centered_residual_seq(v_seq_pool_f16[i0 : i0 + 4096], u_seq_pool_f16[i0 : i0 + 4096])
            bf = blk.reshape(-1, blk.shape[-1]).astype(np.float64)
            s1 += bf.sum(axis=0)
            s2 += (bf * bf).sum(axis=0)
            sn += len(bf)
        s_mu = (s1 / sn).astype(np.float32)
        s_inv = (1.0 / np.sqrt(np.maximum(s2 / sn - (s1 / sn) ** 2, 1e-6))).astype(np.float32)
    else:
        v_mu = X_views_real[tr55_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
        v_var = X_views_real[tr55_idx].var(axis=0, dtype=np.float64)
        sf = X_seq_real[tr55_idx].reshape(-1, X_seq_real.shape[-1]).astype(np.float64)
        s_mu = sf.mean(axis=0).astype(np.float32)
        s_inv = (1.0 / np.sqrt(np.maximum(sf.var(axis=0), 1e-6))).astype(np.float32)
    v_inv = (1.0 / np.sqrt(np.maximum(v_var, 1e-6))).astype(np.float32)

    def _nv(x: np.ndarray) -> np.ndarray:
        return np.clip((x.astype(np.float32) - v_mu) * v_inv, -12.0, 12.0)

    def _ns(x: np.ndarray) -> np.ndarray:
        return np.clip((x.astype(np.float32) - s_mu) * s_inv, -12.0, 12.0)

    def _pool_seq_batch(idx: np.ndarray) -> np.ndarray:
        return _ns(build_centered_residual_seq(v_seq_pool_f16[idx], u_seq_pool_f16[idx]))

    Xv_tr, Xs_tr = _nv(X_views_real[tr55_idx]), _ns(X_seq_real[tr55_idx])
    Xv_va, Xs_va = _nv(X_views_real[va25_idx]), _ns(X_seq_real[va25_idx])
    Xv_te, Xs_te = _nv(X_views_real[te20_idx]), _ns(X_seq_real[te20_idx])

    y_tr = y_real_i[tr55_idx]
    l_tr = cls_to_lab_i[y_tr]
    p_tr = p_real_id[tr55_idx]

    # Inner prompt-grouped holdout strictly inside tr55
    in_tr, in_va = next(
        GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + 100).split(Xv_tr, y_tr, groups=p_tr)
    )

    views_dim, seq_dim = Xv_tr.shape[-1], Xs_tr.shape[-1]

    def _make_net() -> DRIFTResidualSupConNet:
        return DRIFTResidualSupConNet(
            views_dim=views_dim,
            seq_dim=seq_dim,
            n_classes=n_classes,
            d_branch=256,
            d_seq=160,
            proj_dim=64,
            n_heads=4,
            dropout=0.25,
            cos_scale=16.0,
            cos_margin=0.20,
        ).to(device)

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    def _make_scaler():
        en = use_amp and not native_bf16
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", enabled=en)
        return torch.cuda.amp.GradScaler(enabled=en)

    net = _make_net()
    mining_diag: Dict = {}

    # ── Pool Pretraining: Round 1 + Pangram-Style Hard-Negative Mining -> Round 2 ──
    if has_pool and round1_epochs > 0:
        l_pool = cls_to_lab_i[y_pool_i]
        p_pool_int = p_pool_id if p_pool_id is not None else np.arange(len(y_pool_i), dtype=np.int64)
        cnt_p = np.bincount(y_pool_i, minlength=n_classes).astype(np.float32)
        cw_p = torch.tensor(cnt_p.sum() / (n_classes * np.maximum(cnt_p, 1.0)), device=device)
        ce_p = nn.CrossEntropyLoss(weight=cw_p, label_smoothing=0.05)

        def _train_pool_round(
            sample_indices: np.ndarray,
            n_ep: int,
            round_lr: float,
            tag: str,
        ):
            opt = torch.optim.AdamW(net.parameters(), lr=round_lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1))
            sc = _make_scaler()
            queue = EmbeddingMemoryBank(queue_size, 64, device)
            rng = np.random.default_rng(seed + (10 if tag == "R2" else 0))

            best_b, best_st = -1.0, copy.deepcopy(net.state_dict())
            for ep in range(1, n_ep + 1):
                net.train()
                # True prompt-grouped mirror batching so sibling mirrors co-occur inside every batch!
                sampler = PromptMirrorBatchSampler(
                    sample_indices, p_pool_int, batch_size=batch_size, seed=seed + ep + (100 if tag == "R2" else 0)
                )
                ep_losses = []
                for idx in sampler:
                    if len(idx) < 4:
                        continue
                    xv = torch.tensor(_nv(X_views_pool[idx]), dtype=torch.float32, device=device)
                    xs = torch.tensor(_pool_seq_batch(idx), dtype=torch.float32, device=device)
                    yb = torch.tensor(y_pool_i[idx], dtype=torch.long, device=device)
                    lb = torch.tensor(l_pool[idx], dtype=torch.long, device=device)
                    pb = torch.tensor(p_pool_int[idx], dtype=torch.long, device=device)

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg, z, _, _ = net(xv, xs, y=yb)
                        l_ce = ce_p(lg, yb)
                    l_sup = online_hard_mirror_supcon_loss(z.float(), yb, lb, pb, queue=queue)
                    l_circ = intra_lab_circle_loss(z.float(), yb, lb, pb)
                    loss = l_ce + supcon_lam * (l_sup + 0.35 * l_circ)
                    if sc.is_enabled():
                        sc.scale(loss).backward()
                        sc.unscale_(opt)
                        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        sc.step(opt)
                        sc.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                    queue.enqueue(z, yb, lb, pb)
                    ep_losses.append(float(loss.item()))
                sched.step()
                p_in, _, _ = _predict_drift_batched(net, Xv_tr[in_va], Xs_tr[in_va], device)
                in_bal = float(balanced_accuracy_score(y_tr[in_va], p_in.argmax(axis=-1)))
                if in_bal >= best_b:
                    best_b, best_st = in_bal, copy.deepcopy(net.state_dict())
                print(f"  [DRIFT-HardSupCon {tag} ep {ep:02d}/{n_ep}] loss={np.mean(ep_losses):.4f} | inner_tr55_bal={in_bal:.4f}")
            net.load_state_dict(best_st)
            return best_b

        all_pool_idx = np.arange(len(y_pool_i), dtype=np.int64)
        r1_in_bal = _train_pool_round(all_pool_idx, round1_epochs, lr, "R1")
        p_va_r1, _, _ = _predict_drift_batched(net, Xv_va, Xs_va, device)
        p_te_r1, _, _ = _predict_drift_batched(net, Xv_te, Xs_te, device)

        # Pangram-style Round-1 -> Round-2 Hard-Negative Pool Mining!
        if round2_epochs > 0:
            pool_probs_parts = []
            for i0 in range(0, len(y_pool_i), 1024):
                idx_sl = np.arange(i0, min(len(y_pool_i), i0 + 1024))
                pb_p, _, _ = _predict_drift_batched(
                    net, _nv(X_views_pool[idx_sl]), _pool_seq_batch(idx_sl), device, batch_size=512
                )
                pool_probs_parts.append(pb_p)
            pool_probs = np.concatenate(pool_probs_parts, axis=0)
            hardness = _compute_margin_hardness(pool_probs, y_pool_i)
            # Class-balanced Pangram mirror-pair mining: mine top hard_mine_frac PER CLASS (preserves priors!)
            # AND pair each mined passage with its same-prompt rival mirror passage!
            pm_lookup: Dict[Tuple[int, int], int] = {}
            for ii in range(len(y_pool_i)):
                pm_lookup[(int(p_pool_int[ii]), int(y_pool_i[ii]))] = ii
            rival_cls = pool_probs.copy()
            rival_cls[np.arange(len(y_pool_i)), y_pool_i] = -1.0
            top_rival = rival_cls.argmax(axis=-1)

            mined_set = set()
            for c in range(n_classes):
                c_idx = np.where(y_pool_i == c)[0]
                if len(c_idx) == 0:
                    continue
                k_take = max(1, int(len(c_idx) * hard_mine_frac))
                c_hard = c_idx[np.argsort(-hardness[c_idx])[:k_take]]
                for hi in c_hard.tolist():
                    mined_set.add(hi)
                    partner = pm_lookup.get((int(p_pool_int[hi]), int(top_rival[hi])))
                    if partner is not None:
                        mined_set.add(partner)
            hard_idx = np.array(sorted(mined_set), dtype=np.int64)
            thresh = float(np.quantile(hardness, 1.0 - hard_mine_frac))
            mis_rate = float(np.mean(hardness > 0.0))
            mining_diag = {
                "r1_inner_tr55_bal": float(r1_in_bal),
                "pool_r1_misclassified_frac": mis_rate,
                "mined_hard_mirror_count": int(len(hard_idx)),
                "hardness_threshold": thresh,
            }
            print(
                f"  [Pangram Mirror-Pair Mining] Pool R1 misclassified={mis_rate*100:.1f}% | "
                f"mined {len(hard_idx):,} class-balanced hard+rival mirror pairs -> oversampling {hard_oversample}x in R2"
            )
            r2_idx = np.concatenate([all_pool_idx] + [hard_idx] * max(1, hard_oversample - 1), axis=0)
            r2_in_bal = _train_pool_round(r2_idx, round2_epochs, lr * 0.4, "R2")
            mining_diag["r2_inner_tr55_bal"] = float(r2_in_bal)
    else:
        p_va_r1, _, _ = _predict_drift_batched(net, Xv_va, Xs_va, device)
        p_te_r1, _, _ = _predict_drift_batched(net, Xv_te, Xs_te, device)

    pretrain_state = copy.deepcopy(net.state_dict())
    p_va_s1, _, _ = _predict_drift_batched(net, Xv_va, Xs_va, device)
    p_te_s1, _, _ = _predict_drift_batched(net, Xv_te, Xs_te, device)

    # ── Stage 2: Leak-Free Low-LR Calibration on tr55 (Inner-CV Epoch Selection) ──
    cnt_r = np.bincount(y_tr[in_tr], minlength=n_classes).astype(np.float32)
    cw_r = torch.tensor(cnt_r.sum() / (n_classes * np.maximum(cnt_r, 1.0)), device=device)
    ce_r = nn.CrossEntropyLoss(weight=cw_r, label_smoothing=0.05)

    def _run_ft(init_st: dict, tr_sub: np.ndarray, epochs_run: int, eval_sub: Optional[np.ndarray] = None):
        m = _make_net()
        m.load_state_dict(copy.deepcopy(init_st))
        opt_f = torch.optim.AdamW(m.parameters(), lr=ft_lr, weight_decay=weight_decay)
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(epochs_run, 1))
        sc_f = _make_scaler()
        q_f = EmbeddingMemoryBank(min(512, len(tr_sub)), 64, device)
        rng_f = np.random.default_rng(seed + 77)
        best_ep, best_b, best_st = 1, -1.0, copy.deepcopy(m.state_dict())

        for ep in range(1, epochs_run + 1):
            m.train()
            sampler_f = PromptMirrorBatchSampler(tr_sub, p_tr, batch_size=min(batch_size, 128), seed=seed + 77 + ep)
            for idx in sampler_f:
                if len(idx) < 4:
                    continue
                xv = torch.tensor(Xv_tr[idx], dtype=torch.float32, device=device)
                xs = torch.tensor(Xs_tr[idx], dtype=torch.float32, device=device)
                yb = torch.tensor(y_tr[idx], dtype=torch.long, device=device)
                lb = torch.tensor(l_tr[idx], dtype=torch.long, device=device)
                pb = torch.tensor(p_tr[idx], dtype=torch.long, device=device)

                opt_f.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg, z, _, _ = m(xv, xs, y=yb)
                    l_ce = ce_r(lg, yb)
                l_sup = online_hard_mirror_supcon_loss(z.float(), yb, lb, pb, queue=q_f)
                l_circ = intra_lab_circle_loss(z.float(), yb, lb, pb)
                loss = l_ce + (0.35 * supcon_lam) * (l_sup + 0.35 * l_circ)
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
                q_f.enqueue(z, yb, lb, pb)
            sched_f.step()

            if eval_sub is not None:
                pe, _, _ = _predict_drift_batched(m, Xv_tr[eval_sub], Xs_tr[eval_sub], device)
                b = float(balanced_accuracy_score(y_tr[eval_sub], pe.argmax(axis=-1)))
                if b >= best_b:
                    best_b, best_ep, best_st = b, ep, copy.deepcopy(m.state_dict())
        if eval_sub is not None:
            m.load_state_dict(best_st)
        return m, best_ep, best_b

    _, best_ft_ep, best_in_bal = _run_ft(pretrain_state, in_tr, ft_epochs, eval_sub=in_va)
    print(f"  [DRIFT-HardSupCon S2 inner-CV] selected ft_epochs={best_ft_ep} (inner_tr55_bal={best_in_bal:.4f})")

    # Leak-free 5-fold inner OOF on tr55
    oof_tr = np.zeros((len(tr55_idx), n_classes), dtype=np.float32)
    for itr, iva in inner_prompt_folds(p_tr, n_splits=5):
        mf, _, _ = _run_ft(pretrain_state, itr, best_ft_ep, eval_sub=None)
        oof_tr[iva], _, _ = _predict_drift_batched(mf, Xv_tr[iva], Xs_tr[iva], device)

    # Final refit on 100% of tr55 for exactly best_ft_ep epochs
    final_net, _, _ = _run_ft(pretrain_state, np.arange(len(tr55_idx)), best_ft_ep, eval_sub=None)
    p_va, z_va, attn_va = _predict_drift_batched(final_net, Xv_va, Xs_va, device)
    p_te, z_te, attn_te = _predict_drift_batched(final_net, Xv_te, Xs_te, device)

    # Measure unseen test geometry: cross-prompt pos_cos vs mirror_cos vs intra-lab sibling_mirror_cos
    def _geo(z_ev: np.ndarray, y_ev: np.ndarray, p_ev: np.ndarray) -> Dict[str, float]:
        zn = z_ev / (np.linalg.norm(z_ev, axis=-1, keepdims=True) + 1e-8)
        S = zn @ zn.T
        eye = np.eye(len(zn), dtype=bool)
        l_ev = cls_to_lab_i[y_ev]
        sm = (y_ev[:, None] == y_ev[None, :]) & ~eye
        sl = (l_ev[:, None] == l_ev[None, :]) & ~eye
        sp = (p_ev[:, None] == p_ev[None, :]) & ~eye
        pos = float(S[sm & ~sp].mean()) if (sm & ~sp).any() else float("nan")
        mir = float(S[(~sm) & sp].mean()) if ((~sm) & sp).any() else float("nan")
        sib = float(S[(~sm) & sp & sl].mean()) if ((~sm) & sp & sl).any() else float("nan")
        return {
            "pos_cos": pos,
            "mirror_cos": mir,
            "mirror_gap": pos - mir,
            "sib_mirror_cos": sib,
            "sib_gap": pos - sib,
        }

    geo_va = _geo(z_va, y_real_i[va25_idx], p_real_id[va25_idx])
    geo_te = _geo(z_te, y_real_i[te20_idx], p_real_id[te20_idx])
    print(
        f"  [DRIFT-HardSupCon Geometry Test] pos={geo_te['pos_cos']:.3f} | "
        f"mir={geo_te['mirror_cos']:.3f} (gap={geo_te['mirror_gap']:+.3f}) | "
        f"sib_mir={geo_te['sib_mirror_cos']:.3f} (sib_gap={geo_te['sib_gap']:+.3f})"
    )

    return {
        "best_ft_ep": best_ft_ep,
        "oof_tr": oof_tr,
        "p_va_r1": p_va_r1,
        "p_te_r1": p_te_r1,
        "p_va_s1": p_va_s1,
        "p_te_s1": p_te_s1,
        "p_va": p_va,
        "p_te": p_te,
        "attn_va": attn_va,
        "attn_te": attn_te,
        "geo_va": geo_va,
        "geo_te": geo_te,
        "mining_diag": mining_diag,
    }
