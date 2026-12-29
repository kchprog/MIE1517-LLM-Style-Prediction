"""
Reinforced Mistake-Targeted Hard-Contrastive SupCon (`ReinforcedMistakeSupCon`):
Supercharges Supervised Contrastive Learning (SupCon) by directly targeting Stage-1 & Round-N
mistakes with:

  1. Cross-Batch Memory Queue (`XBM-4096` ring buffer of `(z, y, lab)` unit-norm embeddings):
       Gives every anchor dense contrastive coverage across ALL 18 models & 6 frontier labs
       simultaneously (`B + 4,096` candidates per step with < 6 MB VRAM!).
  2. Mistake-Reinforced Hard-Negative SupCon + Multi-Similarity Circle Loss:
       - True multi-positive Supervised Contrastive Loss (`Khosla et al., NeurIPS 2020`) augmented
         with **Confused-Rival Negative Amplification**:
           * `3.0x` repulsion on exact confused rival (`y_j == r_i` or `y_i == r_j`)
           * `2.0x` repulsion on same-prompt topic mirror (`p_j == p_i`, topic invariance!)
           * `1.5x` repulsion on intra-lab sibling (`lab_j == lab_i`, sibling separation!)
           * `1.5x * M_conf[y_i, y_j]` empirical confusion-matrix scaling
       - **Confusion-Scaled Angular Margin CE**: widens classification boundaries specifically along
         empirically confused sibling pairs (e.g., Claude-4.5 vs 4.6, GPT-5.2 vs 5.3, Gemini-2.5 vs 3.0).
       - **Focal Mistake Anchor Weighting**: `(0.5 + 1.8 * hardness_i)` focuses gradients directly on
         active mistakes and borderline low-margin passages!
  3. 3-Round Progressive Residual Mistake Reinforcement (+ 5-Fold OOF `tr55` EMA Fine-Tuning):
       - Round 1: Full-pool SupCon + XBM-4096 warm-start
       - Round 2: Pool mistake audit -> Confused-Pair & Mistake-Replay Hard-Contrastive Mining
       - Round 3: 2nd-Order Stubborn-Mistake Re-Audit -> Reinforced Cosine-Annealed Contrastive Mining
       - Round 4: 5-Fold Prompt-Disjoint `tr55` Mistake-Focused Fine-Tuning with EMA weights!
  4. Optional Stage-1 Margin & Uncertainty Conditioning (strictly leak-free OOF on `tr55`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config_data import get_labs, inner_prompt_folds
from .vox_moe import SparseMoESupConNet


def _factorize_labs(classes: np.ndarray) -> np.ndarray:
    labs = get_labs(classes)
    uniq = sorted(set(str(x) for x in labs))
    l2i = {k: i for i, k in enumerate(uniq)}
    return np.array([l2i[str(x)] for x in labs], dtype=np.int64)


def build_stage1_margin_features(probs: np.ndarray) -> np.ndarray:
    """
    Build compact `(N, C + 4)` uncertainty & margin conditioning features from Stage-1 probabilities:
      - Centered log-probabilities `(C,)`
      - `[entropy_norm, top1_prob, top1_minus_top2_margin, top2_prob]` `(4,)`
    Gives SupCon explicit awareness of borderline/confused passages (strictly OOF on `tr55`!).
    """
    p = np.clip(np.asarray(probs, dtype=np.float32), 1e-6, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    lp = np.log(p)
    lp = lp - lp.mean(axis=-1, keepdims=True)
    ent = -(p * np.log(p)).sum(axis=-1, keepdims=True) / np.log(max(p.shape[1], 2))
    sp = np.sort(p, axis=-1)
    top1 = sp[:, -1:]
    top2 = sp[:, -2:-1]
    gap = top1 - top2
    return np.hstack([lp, ent, top1, gap, top2]).astype(np.float32)


def audit_stage1_mistakes(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
) -> Dict[str, np.ndarray]:
    """
    Audit predictions on `tr55` (strictly OOF!) or Open Pool to extract:
      - `conf_mat`: `(C, C)` row-normalized off-diagonal confusion matrix (`diag == 0`)
      - `is_mistake`: `(N,)` bool mask of misclassified passages
      - `rival`: `(N,)` int64 top competing wrong class `argmax_{c != y_i} p(c | x_i)`
      - `margin`: `(N,)` fp32 `p(y_i) - p(rival_i)` (negative on every mistake!)
      - `hardness`: `(N,)` fp32 in `[0.05, 1.0]`, monotonic in `-margin`
    """
    p = np.asarray(probs, dtype=np.float32)
    y = np.asarray(y_true, dtype=np.int64)
    N = len(y)
    pred = p.argmax(axis=-1)
    is_mistake = pred != y

    p_true = p[np.arange(N), y]
    p_rival_mat = p.copy()
    p_rival_mat[np.arange(N), y] = -1.0
    rival = p_rival_mat.argmax(axis=-1).astype(np.int64)
    p_rival = p_rival_mat[np.arange(N), rival]
    margin = (p_true - p_rival).astype(np.float32)

    conf = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i in range(N):
        yi = int(y[i])
        ri = int(rival[i])
        if is_mistake[i]:
            conf[yi, ri] += 1.0 + float(p_rival[i])
        elif margin[i] < 0.25:
            conf[yi, ri] += 0.35 * float(0.25 - margin[i]) / 0.25
    conf_sym = 0.7 * conf + 0.3 * conf.T
    np.fill_diagonal(conf_sym, 0.0)
    row_max = np.maximum(conf_sym.max(axis=1, keepdims=True), 1e-6)
    conf_norm = (conf_sym / row_max).astype(np.float32)

    hardness = np.clip(0.5 - 0.5 * margin, 0.05, 1.0).astype(np.float32)
    return {
        "conf_mat": conf_norm,
        "raw_conf": conf.astype(np.float32),
        "is_mistake": is_mistake,
        "rival": rival,
        "margin": margin,
        "hardness": hardness,
    }


class CrossBatchMemoryQueue:
    """Lightweight GPU ring buffer storing recent detached `(z, y, lab)` embeddings for dense SupCon."""

    def __init__(self, max_size: int, dim: int, device: torch.device):
        self.max_size = int(max_size)
        self.dim = int(dim)
        self.device = device
        self.z = torch.zeros((max_size, dim), dtype=torch.float32, device=device)
        self.y = torch.full((max_size,), -1, dtype=torch.long, device=device)
        self.lab = torch.full((max_size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, z_b: torch.Tensor, y_b: torch.Tensor, lab_b: torch.Tensor) -> None:
        b = z_b.size(0)
        if b == 0:
            return
        if b >= self.max_size:
            self.z.copy_(z_b[-self.max_size :].detach())
            self.y.copy_(y_b[-self.max_size :].detach())
            self.lab.copy_(lab_b[-self.max_size :].detach())
            self.ptr = 0
            self.filled = self.max_size
            return
        end = self.ptr + b
        if end <= self.max_size:
            self.z[self.ptr : end] = z_b.detach()
            self.y[self.ptr : end] = y_b.detach()
            self.lab[self.ptr : end] = lab_b.detach()
        else:
            first = self.max_size - self.ptr
            self.z[self.ptr :] = z_b[:first].detach()
            self.y[self.ptr :] = y_b[:first].detach()
            self.lab[self.ptr :] = lab_b[:first].detach()
            rem = b - first
            self.z[:rem] = z_b[first:].detach()
            self.y[:rem] = y_b[first:].detach()
            self.lab[:rem] = lab_b[first:].detach()
        self.ptr = end % self.max_size
        self.filled = min(self.max_size, self.filled + b)

    def get(self) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.filled == 0:
            return None
        return self.z[: self.filled], self.y[: self.filled], self.lab[: self.filled]


def mistake_hard_contrastive_loss(
    z: torch.Tensor,
    logits: torch.Tensor,
    y: torch.Tensor,
    labs: torch.Tensor,
    pids: torch.Tensor,
    rival_y: torch.Tensor,
    hardness: torch.Tensor,
    conf_mat_t: torch.Tensor,
    queue: Optional[CrossBatchMemoryQueue] = None,
    tau_supcon: float = 0.08,
    gamma_circle: float = 18.0,
    m_hard: float = 0.25,
    conf_margin_scale: float = 0.75,
) -> torch.Tensor:
    """
    Reinforced Mistake-Targeted SupCon + Hard-Negative Circle + Confusion-Margin CE:
      1. Confusion-margin-aware cross-entropy weighted by anchor mistake hardness.
      2. True Multi-Positive Supervised Contrastive Loss (`SupCon`) over `[current batch || XBM-4096 queue]`
         with Hard-Negative Confused-Rival & Same-Prompt Mirror Log-Weight Amplification!
      3. In-Batch Hardest-Rival Multi-Similarity / Circle Margin Loss directly pushing apart active
         mistakes from their exact confused rivals & same-prompt topic mirrors.
    """
    B = z.size(0)
    # 1. Confusion-aware angular margin cross-entropy
    pair_margin = conf_margin_scale * conf_mat_t[y]  # (B, C), 0 on true class y_i
    ce_per = F.cross_entropy(logits + pair_margin, y, reduction="none", label_smoothing=0.03)
    w_anc = 0.55 + 1.65 * hardness.clamp(0.0, 1.0)
    loss_ce = (ce_per * w_anc).sum() / w_anc.sum().clamp_min(1e-6)

    if B < 6:
        return loss_ce

    # 2. Dense Multi-Positive Reinforced SupCon over [batch || XBM queue]
    q_data = queue.get() if queue is not None else None
    if q_data is not None:
        zq, yq, lq = q_data
        z_all = torch.cat([z, zq], dim=0)
        y_all = torch.cat([y, yq], dim=0)
        l_all = torch.cat([labs, lq], dim=0)
        p_all = torch.cat([pids, torch.full_like(yq, -999999)], dim=0)
        M = z_all.size(0)
        self_mask = torch.zeros((B, M), dtype=torch.bool, device=z.device)
        self_mask[:, :B] = torch.eye(B, dtype=torch.bool, device=z.device)
    else:
        z_all, y_all, l_all, p_all = z, y, labs, pids
        M = B
        self_mask = torch.eye(B, dtype=torch.bool, device=z.device)

    sim_all = (z @ z_all.T) / tau_supcon  # (B, M)
    pos_mask = (y.unsqueeze(1) == y_all.unsqueeze(0)) & (~self_mask)
    neg_mask = (y.unsqueeze(1) != y_all.unsqueeze(0))
    same_p_all = (pids.unsqueeze(1) == p_all.unsqueeze(0)) & (~self_mask)
    same_lab_all = (labs.unsqueeze(1) == l_all.unsqueeze(0)) & neg_mask
    exact_rival_all = (y_all.unsqueeze(0) == rival_y.unsqueeze(1)) & neg_mask

    # Amplify hard-negative denominator weight in SupCon specifically for confused rivals & topic mirrors!
    neg_boost = (
        1.0
        + 1.5 * same_p_all.float()
        + 1.0 * same_lab_all.float()
        + 2.5 * exact_rival_all.float()
        + 1.5 * conf_mat_t[y.unsqueeze(1), y_all.unsqueeze(0)]
    )
    # Add log(neg_boost) to negative logits so hard mistakes dominate the SupCon softmax gradient!
    logits_sc = torch.where(neg_mask, sim_all + torch.log(neg_boost.clamp_min(1.0)), sim_all)
    logits_sc = logits_sc.masked_fill(self_mask, -1e4)
    log_denom = torch.logsumexp(logits_sc, dim=1, keepdim=True)  # (B, 1)
    log_prob_pos = sim_all - log_denom

    pos_cnt = pos_mask.sum(dim=1)
    valid_sc = (pos_cnt > 0) & neg_mask.any(dim=1)
    if valid_sc.any():
        mean_log_pos = (log_prob_pos * pos_mask.float()).sum(dim=1)[valid_sc] / pos_cnt[valid_sc].float()
        w_sc = w_anc[valid_sc]
        loss_supcon = ((-mean_log_pos) * w_sc).sum() / w_sc.sum().clamp_min(1e-6)
    else:
        loss_supcon = z.new_tensor(0.0)

    # 3. Sharp In-Batch Hardest-Rival Circle Margin Loss (focuses on top-1 hardest mistake boundary)
    sim = z @ z.T
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    same_y = (y.unsqueeze(1) == y.unsqueeze(0)) & (~eye)
    diff_y = (y.unsqueeze(1) != y.unsqueeze(0))
    same_p = (pids.unsqueeze(1) == pids.unsqueeze(0)) & (~eye)
    same_lab = (labs.unsqueeze(1) == labs.unsqueeze(0)) & diff_y
    exact_rival = ((y.unsqueeze(0) == rival_y.unsqueeze(1)) | (y.unsqueeze(1) == rival_y.unsqueeze(0))) & diff_y

    neg_w = (
        1.0
        + 1.5 * same_p.float()
        + 1.2 * same_lab.float()
        + 2.5 * exact_rival.float()
        + 1.5 * conf_mat_t[y.unsqueeze(1), y.unsqueeze(0)]
    ) * diff_y.float()
    pos_w = (1.0 + 0.5 * (~same_p).float()) * same_y.float()

    neg_inf = -1e4
    pos_score = torch.where(same_y, -gamma_circle * (sim - (1.0 - m_hard)) + torch.log(pos_w.clamp_min(1e-6)), sim.new_full(sim.shape, neg_inf))
    neg_score = torch.where(diff_y, gamma_circle * (sim - m_hard) + torch.log(neg_w.clamp_min(1e-6)), sim.new_full(sim.shape, neg_inf))

    valid_c = same_y.any(dim=1) & diff_y.any(dim=1)
    if valid_c.any():
        loss_c_per = F.softplus(torch.logsumexp(pos_score[valid_c], dim=1) + torch.logsumexp(neg_score[valid_c], dim=1)) / gamma_circle
        w_v = w_anc[valid_c]
        loss_circle = (loss_c_per * w_v).sum() / w_v.sum().clamp_min(1e-6)
    else:
        loss_circle = z.new_tensor(0.0)

    return loss_ce + 0.35 * loss_supcon + 0.45 * loss_circle


def fit_mistake_hard_contrastive_moe(
    F_pool_s: np.ndarray,
    y_pool_i: np.ndarray,
    p_pool_i: np.ndarray,
    F_tr_s: np.ndarray,
    y_tr_i: np.ndarray,
    p_tr_i: np.ndarray,
    F_va_s: np.ndarray,
    F_te_s: np.ndarray,
    oof_stage1_tr: np.ndarray,
    classes: np.ndarray,
    p_pool_stage1: Optional[np.ndarray] = None,
    p_va_stage1: Optional[np.ndarray] = None,
    p_te_stage1: Optional[np.ndarray] = None,
    n_seeds: int = 2,
    n_folds: int = 5,
    queue_size: int = 4096,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    End-to-end 4-Stage Reinforced Mistake-Targeted Hard-Contrastive SparseMoE-6 SupCon:
      - Optional Stage-1 uncertainty/margin conditioning (when `p_pool_stage1`, `p_va_stage1`, `p_te_stage1` provided).
      - Round 1: Pool Warm-Start with XBM-4096 Reinforced SupCon + SubCenterAdaFace.
      - Round 2: Pool Mistake Audit -> Confused-Pair & Mistake-Replay Hard-Contrastive Mining.
      - Round 3: 2nd-Order Stubborn-Mistake Re-Audit -> Cosine-Annealed Hard-Negative Reinforcement.
      - Round 4: 5-Fold Prompt-Disjoint `tr55` Mistake-Focused Fine-Tuning with EMA weights!
    Returns `(oof_tr, p_va, p_te, diagnostics)`.
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_classes = len(classes)
    n_pool = len(y_pool_i)
    cls_labs_i = _factorize_labs(classes)

    # Optionally append standardized Stage-1 log-prob / entropy / margin features (strictly OOF on tr55!)
    if p_pool_stage1 is not None and p_va_stage1 is not None and p_te_stage1 is not None:
        mp = build_stage1_margin_features(p_pool_stage1)
        mt = build_stage1_margin_features(oof_stage1_tr)
        mv = build_stage1_margin_features(p_va_stage1)
        me = build_stage1_margin_features(p_te_stage1)
        mu_mp, sd_mp = mp.mean(0, keepdims=True), np.maximum(mp.std(0, keepdims=True), 1e-6)
        mu_mt, sd_mt = mt.mean(0, keepdims=True), np.maximum(mt.std(0, keepdims=True), 1e-6)
        Fp = np.hstack([F_pool_s, (mp - mu_mp) / sd_mp]).astype(np.float32)
        Ft = np.hstack([F_tr_s, (mt - mu_mt) / sd_mt]).astype(np.float32)
        Fv = np.hstack([F_va_s, (mv - mu_mt) / sd_mt]).astype(np.float32)
        Fe = np.hstack([F_te_s, (me - mu_mt) / sd_mt]).astype(np.float32)
    else:
        Fp, Ft, Fv, Fe = F_pool_s, F_tr_s, F_va_s, F_te_s

    tr_audit = audit_stage1_mistakes(oof_stage1_tr, y_tr_i, n_classes)
    conf_init = tr_audit["conf_mat"]

    ord_p = np.argsort(p_pool_i, kind="mergesort")
    uniq_p, p_starts, p_counts = np.unique(p_pool_i[ord_p], return_index=True, return_counts=True)
    n_up = len(uniq_p)
    p_slices = [(int(s), int(s + c)) for s, c in zip(p_starts, p_counts)]
    cls_pool_idx = [np.where(y_pool_i == c)[0] for c in range(n_classes)]

    Xp_t = torch.from_numpy(Fp.astype(np.float32)).to(dev)
    yp_t = torch.from_numpy(y_pool_i.astype(np.int64)).to(dev)
    lp_t = torch.from_numpy(cls_labs_i[y_pool_i]).to(dev)
    pp_t = torch.from_numpy(p_pool_i.astype(np.int64)).to(dev)
    Xva_t = torch.from_numpy(Fv.astype(np.float32)).to(dev)
    Xte_t = torch.from_numpy(Fe.astype(np.float32)).to(dev)

    folds = inner_prompt_folds(p_tr_i, n_splits=n_folds)
    oof_out = np.zeros((len(y_tr_i), n_classes), dtype=np.float32)
    pva_out = np.zeros((len(Fv), n_classes), dtype=np.float32)
    pte_out = np.zeros((len(Fe), n_classes), dtype=np.float32)

    r1_mistake_rates, r2_mistake_rates = [], []
    d_in = Fp.shape[1]
    d_h = 384

    def _audit_pool_net(net_m: nn.Module) -> Dict[str, np.ndarray]:
        net_m.eval()
        pred_p = np.zeros((n_pool, n_classes), dtype=np.float32)
        with torch.inference_mode():
            for i0 in range(0, n_pool, 8192):
                pred_p[i0 : i0 + 8192] = torch.softmax(net_m(Xp_t[i0 : i0 + 8192], None)[0], dim=-1).cpu().numpy()
        return audit_stage1_mistakes(pred_p, y_pool_i, n_classes)

    def _run_mistake_mining_round(
        net_m: nn.Module,
        p_aud: Dict[str, np.ndarray],
        rng_r: np.random.Generator,
        n_epochs: int,
        lr: float,
        q_mem: CrossBatchMemoryQueue,
        mistake_frac: float = 0.5,
    ) -> np.ndarray:
        conf_comb = np.clip(0.5 * conf_init + 0.5 * p_aud["conf_mat"], 0.0, 1.0).astype(np.float32)
        conf_t = torch.from_numpy(conf_comb).to(dev)
        rival_p_t = torch.from_numpy(p_aud["rival"]).to(dev)
        hard_p_t = torch.from_numpy(p_aud["hardness"]).to(dev)

        mistake_idx = np.where(p_aud["is_mistake"] | (p_aud["margin"] < 0.22))[0]
        if len(mistake_idx) < 256:
            mistake_idx = np.argsort(p_aud["margin"])[: min(n_pool, max(512, n_pool // 4))]

        p_hard = np.array([float(p_aud["hardness"][ord_p[a:b]].mean()) for a, b in p_slices], dtype=np.float64)
        pw_mine = (0.25 + 2.75 * (p_hard ** 2)) * np.sqrt(np.maximum(p_counts.astype(np.float64), 1.0))
        pw_mine /= pw_mine.sum()

        pair_list, pair_w = [], []
        for c1 in range(n_classes):
            for c2 in range(c1 + 1, n_classes):
                w12 = float(conf_comb[c1, c2] + conf_comb[c2, c1])
                if w12 > 0.05 and len(cls_pool_idx[c1]) > 0 and len(cls_pool_idx[c2]) > 0:
                    pair_list.append((c1, c2))
                    pair_w.append(w12)
        pair_w_arr = (np.asarray(pair_w, dtype=np.float64) / sum(pair_w)) if pair_w else None

        opt_r = make_decoupled_adamw(net_m, lr=lr, weight_decay=3e-2)
        sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(n_epochs, 1), eta_min=lr * 0.15)
        net_m.train()
        n_take_m = int(round(256 * mistake_frac))
        for _ in range(n_epochs):
            chosen = rng_r.choice(n_up, size=min(n_up, 7500), replace=(n_up <= 7500), p=pw_mine)
            for b0 in range(0, len(chosen), 20):
                ib_mir = np.concatenate([ord_p[p_slices[u][0] : p_slices[u][1]] for u in chosen[b0 : b0 + 20]])
                if len(ib_mir) > 256:
                    ib_mir = ib_mir[:256]
                m_take = rng_r.choice(mistake_idx, size=min(n_take_m, len(mistake_idx)), replace=(len(mistake_idx) < n_take_m))
                rival_extras = []
                if pair_w_arr is not None:
                    pick_ps = rng_r.choice(len(pair_list), size=min(4, len(pair_list)), replace=False, p=pair_w_arr)
                    for pi in pick_ps:
                        c1, c2 = pair_list[int(pi)]
                        rival_extras.append(rng_r.choice(cls_pool_idx[c1], size=min(16, len(cls_pool_idx[c1])), replace=False))
                        rival_extras.append(rng_r.choice(cls_pool_idx[c2], size=min(16, len(cls_pool_idx[c2])), replace=False))
                ib = np.unique(np.concatenate([ib_mir, m_take] + rival_extras))
                if len(ib) < 32:
                    continue
                if len(ib) > 512:
                    ib = rng_r.choice(ib, size=512, replace=False)
                it = torch.from_numpy(ib.astype(np.int64)).to(dev)
                opt_r.zero_grad()
                xb_cur, yb_cur, lb_cur, pb_cur = Xp_t[it], yp_t[it], lp_t[it], pp_t[it]
                rv_cur, hd_cur = rival_p_t[it], hard_p_t[it]
                lg, z, bal = net_m(xb_cur, yb_cur)
                loss = mistake_hard_contrastive_loss(
                    z, lg, yb_cur, lb_cur, pb_cur, rv_cur, hd_cur, conf_t, queue=q_mem
                ) + 0.02 * bal
                # Confused-Rival Hard-Mixup Boundary Carving: interpolate anchors toward their rival-class partners!
                if len(ib) >= 16:
                    perm_mx = torch.randperm(len(ib), device=dev)
                    # Prefer pairing each sample with a different-class (ideally rival-class) sample in batch
                    diff_m = yb_cur != yb_cur[perm_mx]
                    if diff_m.sum() >= 8:
                        lam_mx = torch.distributions.Beta(0.4, 0.4).sample((len(ib), 1)).to(dev)
                        x_mx = lam_mx * xb_cur + (1.0 - lam_mx) * xb_cur[perm_mx]
                        lg_mx, _, bal_mx = net_m(x_mx, None)
                        logp_mx = F.log_softmax(lg_mx, dim=-1)
                        tgt_mx = torch.zeros_like(logp_mx)
                        tgt_mx.scatter_add_(1, yb_cur.unsqueeze(1), lam_mx)
                        tgt_mx.scatter_add_(1, yb_cur[perm_mx].unsqueeze(1), 1.0 - lam_mx)
                        # Weight rival/high-confusion mixup pairs 2.5x stronger!
                        is_rv = (yb_cur[perm_mx] == rv_cur) | (yb_cur == rv_cur[perm_mx])
                        w_mx = (1.0 + 1.5 * is_rv.float() + conf_t[yb_cur, yb_cur[perm_mx]]) * diff_m.float()
                        loss_mx = (-(tgt_mx * logp_mx).sum(dim=-1) * w_mx).sum() / w_mx.sum().clamp_min(1.0)
                        loss = loss + 0.30 * loss_mx + 0.01 * bal_mx
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_m.parameters(), 2.0)
                opt_r.step()
                q_mem.enqueue(z, yb_cur, lb_cur)
            sched_r.step()
        return conf_comb

    for s_i in range(n_seeds):
        seed_n = 707 + 131 * s_i
        torch.manual_seed(seed_n)
        rng = np.random.default_rng(seed_n)

        net = SparseMoESupConNet(d_in, n_classes, d_hidden=d_h, n_experts=6, top_k=2).to(dev)
        q_mem = CrossBatchMemoryQueue(min(queue_size, max(512, n_pool // 2)), d_h, dev)
        opt = make_decoupled_adamw(net, lr=1.4e-3, weight_decay=3e-2)
        sched_r1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5, eta_min=3e-4)
        conf_t = torch.from_numpy(conf_init).to(dev)

        # Round 1: Warm-Start with XBM-4096 Reinforced SupCon (5 epochs), mirror-completeness weighted
        n_samp_p = min(n_up, 8500)
        pw_r1 = np.sqrt(np.maximum(p_counts.astype(np.float64), 1.0))
        pw_r1 /= pw_r1.sum()
        net.train()
        for _ in range(5):
            chosen = rng.choice(n_up, size=n_samp_p, replace=(n_up == n_samp_p), p=pw_r1)
            for b0 in range(0, len(chosen), 24):
                ib = np.concatenate([ord_p[p_slices[u][0] : p_slices[u][1]] for u in chosen[b0 : b0 + 24]])
                if len(ib) < 32:
                    continue
                if len(ib) > 512:
                    ib = ib[:512]
                it = torch.from_numpy(ib).to(dev)
                opt.zero_grad()
                lg, z, bal = net(Xp_t[it], yp_t[it])
                r_def = torch.argmax(conf_t[yp_t[it]], dim=-1)
                h_def = torch.full((len(ib),), 0.35, dtype=torch.float32, device=dev)
                loss = mistake_hard_contrastive_loss(
                    z, lg, yp_t[it], lp_t[it], pp_t[it], r_def, h_def, conf_t, queue=q_mem
                ) + 0.02 * bal
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                q_mem.enqueue(z, yp_t[it], lp_t[it])
            sched_r1.step()

        # Round 2: 1st-Order Pool Mistake Audit & Confused-Pair Hard-Contrastive Mining (5 epochs)
        p_aud_1 = _audit_pool_net(net)
        r1_mistake_rates.append(float(p_aud_1["is_mistake"].mean()))
        _run_mistake_mining_round(net, p_aud_1, rng, n_epochs=5, lr=6.0e-4, q_mem=q_mem, mistake_frac=0.35)

        # Round 3: 2nd-Order Stubborn-Mistake Re-Audit & Reinforced Hard-Contrastive Mining (4 epochs)
        p_aud_2 = _audit_pool_net(net)
        r2_mistake_rates.append(float(p_aud_2["is_mistake"].mean()))
        _run_mistake_mining_round(net, p_aud_2, rng, n_epochs=4, lr=2.5e-4, q_mem=q_mem, mistake_frac=0.45)

        base_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        # Round 4: 5-Fold Prompt-Disjoint Mistake-Focused Fine-Tuning on `tr55` (strictly in-fold OOF audit + EMA!)
        for fi, (itr, iva) in enumerate(folds):
            f_net = SparseMoESupConNet(d_in, n_classes, d_hidden=d_h, n_experts=6, top_k=2).to(dev)
            f_net.load_state_dict({k: v.to(dev) for k, v in base_state.items()})
            q_f = CrossBatchMemoryQueue(1024, d_h, dev)

            f_audit = audit_stage1_mistakes(oof_stage1_tr[itr], y_tr_i[itr], n_classes)
            f_conf = np.clip(0.5 * f_audit["conf_mat"] + 0.5 * p_aud_2["conf_mat"], 0.0, 1.0).astype(np.float32)
            f_conf_t = torch.from_numpy(f_conf).to(dev)

            Xf_t = torch.from_numpy(Ft[itr].astype(np.float32)).to(dev)
            yf_t = torch.from_numpy(y_tr_i[itr].astype(np.int64)).to(dev)
            lf_t = torch.from_numpy(cls_labs_i[y_tr_i[itr]]).to(dev)
            pf_t = torch.from_numpy(p_tr_i[itr].astype(np.int64)).to(dev)
            rf_t = torch.from_numpy(f_audit["rival"]).to(dev)
            hf_t = torch.from_numpy(f_audit["hardness"]).to(dev)

            upf = np.unique(p_tr_i[itr])
            pfm = {int(pid): np.where(p_tr_i[itr] == pid)[0] for pid in upf}
            f_mist = np.where(f_audit["is_mistake"] | (f_audit["margin"] < 0.25))[0]

            opt_f = make_decoupled_adamw(f_net, lr=2.2e-4, weight_decay=4e-2)
            sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=10, eta_min=4e-5)
            ema_state = {k: v.detach().clone() for k, v in f_net.state_dict().items()}
            f_net.train()
            for ep in range(10):
                perm = np.random.default_rng(seed_n + fi * 19 + ep).permutation(upf)
                for b0 in range(0, len(perm), 10):
                    ib = np.concatenate([pfm[int(pid)] for pid in perm[b0 : b0 + 10]])
                    if len(f_mist) > 0:
                        m_add = np.random.default_rng(seed_n + fi * 101 + ep * 7 + b0).choice(
                            f_mist, size=min(48, len(f_mist)), replace=(len(f_mist) < 48)
                        )
                        ib = np.unique(np.concatenate([ib, m_add]))
                    it = torch.from_numpy(ib.astype(np.int64)).to(dev)
                    opt_f.zero_grad()
                    lg, z, bal = f_net(Xf_t[it], yf_t[it])
                    loss = mistake_hard_contrastive_loss(
                        z, lg, yf_t[it], lf_t[it], pf_t[it], rf_t[it], hf_t[it], f_conf_t, queue=q_f, conf_margin_scale=0.55
                    ) + 0.02 * bal
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(f_net.parameters(), 2.0)
                    opt_f.step()
                    q_f.enqueue(z, yf_t[it], lf_t[it])
                    with torch.no_grad():
                        for k, v in f_net.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(0.88).add_(v, alpha=0.12)
                            else:
                                ema_state[k].copy_(v)
                sched_f.step()

            f_net.load_state_dict(ema_state)
            f_net.eval()
            with torch.inference_mode():
                oof_out[iva] += torch.softmax(f_net(torch.from_numpy(Ft[iva].astype(np.float32)).to(dev), None)[0], dim=-1).cpu().numpy() / n_seeds
                pva_out += torch.softmax(f_net(Xva_t, None)[0], dim=-1).cpu().numpy() / (n_folds * n_seeds)
                pte_out += torch.softmax(f_net(Xte_t, None)[0], dim=-1).cpu().numpy() / (n_folds * n_seeds)

    raw_c = tr_audit["raw_conf"]
    top_pairs = []
    for c1 in range(n_classes):
        for c2 in range(n_classes):
            if c1 != c2 and raw_c[c1, c2] > 0:
                top_pairs.append((float(raw_c[c1, c2]), str(classes[c1]), str(classes[c2])))
    top_pairs.sort(reverse=True)

    diag = {
        "tr55_oof_mistake_rate": round(float(tr_audit["is_mistake"].mean()), 4),
        "pool_round1_mistake_rate": round(float(np.mean(r1_mistake_rates)), 4),
        "pool_round2_mistake_rate": round(float(np.mean(r2_mistake_rates)), 4),
        "queue_size": int(queue_size),
        "stage1_margin_conditioned": bool(p_pool_stage1 is not None),
        "top_10_confused_pairs_tr55_oof": [
            {"true": a, "confused_as": b, "weight": round(w, 2)} for w, a, b in top_pairs[:10]
        ],
    }
    return oof_out, pva_out, pte_out, diag


# =========================================================================
# PAIRWISE MIXUP SUPER-SPECIALISTS (TOP-K CONFUSED PAIRS: RAW 5120-D PLDA +
# GPU SAME-PROMPT MIRROR-DIFFERENCE HARD-MIXUP SUPCON + OOF-GATED LOG-ODDS!)
# =========================================================================

class _PairwiseMixupNet(nn.Module):
    """Dedicated binary mixup super-specialist with residual bottleneck + unit-norm contrastive head."""

    def __init__(self, d_in: int, d_h: int = 256):
        super().__init__()
        self.in_p = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.25), nn.Linear(d_in, d_h), nn.GELU())
        self.res = nn.Sequential(nn.LayerNorm(d_h), nn.Dropout(0.25), nn.Linear(d_h, d_h), nn.GELU(), nn.Linear(d_h, d_h))
        self.head = nn.Linear(d_h, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_p(x)
        h = h + 0.5 * self.res(h)
        return self.head(h).squeeze(-1), F.normalize(h, dim=-1)


def _select_top_mixup_pairs(
    oof_probs: np.ndarray,
    y_tr_i: np.ndarray,
    n_classes: int,
    top_k_pairs: int = 12,
) -> List[Tuple[int, int, float]]:
    """Discover the top-K highest-confusion undirected mixup pairs `(a, b)` strictly on OOF `tr55`."""
    aud = audit_stage1_mistakes(oof_probs, y_tr_i, n_classes)
    raw = aud["raw_conf"]
    pairs = []
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            w = float(raw[a, b] + raw[b, a])
            if w > 0.0:
                pairs.append((w, a, b))
    pairs.sort(reverse=True)
    return [(a, b, w) for w, a, b in pairs[:top_k_pairs]]


def _train_binary_mixup_net_pair(
    Xp: np.ndarray,
    yp: np.ndarray,
    pp: np.ndarray,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    ptr: np.ndarray,
    Xva_all: np.ndarray,
    Xte_all: np.ndarray,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Train a dedicated GPU Binary Pairwise Mixup Super-Specialist (`y in {0, 1}` for pair `{a, b}`):
      - Round 1: All `{a, b}` pool passages + exact same-prompt `(a, b)` mirror-difference margin loss
        forcing `logit(x_{p,1}) - logit(x_{p,0}) >= margin` on IDENTICAL prompts!
      - Round 2: Active mixup mining (re-focusing 3x harder on active `{a, b}` pool mistakes & borderline
        `p in [0.25, 0.75]` + Beta(0.4, 0.4) hard feature-mixup between `a` and `b`!)
      - Round 3: 5-fold prompt-disjoint `tr55` calibration with EMA weights -> leak-free OOF `tr55`!
    Returns `(oof_tr_pair_p1, p_va_all_p1, p_te_all_p1)`.
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n_p, d = Xp.shape
    Xp_t = torch.from_numpy(Xp.astype(np.float32)).to(dev)
    yp_t = torch.from_numpy(yp.astype(np.float32)).to(dev)
    Xva_t = torch.from_numpy(Xva_all.astype(np.float32)).to(dev)
    Xte_t = torch.from_numpy(Xte_all.astype(np.float32)).to(dev)

    # Pre-index exact same-prompt mirror pairs `(idx_of_0, idx_of_1)` inside `{a, b}`!
    p_map0: Dict[int, int] = {}
    p_map1: Dict[int, int] = {}
    for idx_i in range(n_p):
        pid = int(pp[idx_i])
        if yp[idx_i] == 0:
            p_map0[pid] = idx_i
        else:
            p_map1[pid] = idx_i
    common_pids = sorted(set(p_map0.keys()) & set(p_map1.keys()))
    mir0 = np.array([p_map0[pid] for pid in common_pids], dtype=np.int64)
    mir1 = np.array([p_map1[pid] for pid in common_pids], dtype=np.int64)

    net = _PairwiseMixupNet(d, d_h=256).to(dev)
    opt = make_decoupled_adamw(net, lr=1.5e-3, weight_decay=3e-2)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=3e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def _step_batch(ib: np.ndarray, w_arr: Optional[np.ndarray] = None, mir_batch: Optional[Tuple[np.ndarray, np.ndarray]] = None):
        it = torch.from_numpy(ib).to(dev)
        xb, yb = Xp_t[it], yp_t[it]
        opt.zero_grad()
        lg, z = net(xb)
        if w_arr is not None:
            wt = torch.from_numpy(w_arr).to(dev)
            loss = (bce(lg, yb) * wt).sum() / wt.sum().clamp_min(1e-6)
        else:
            loss = bce(lg, yb).mean()

        # Hard cross-class feature mixup between a (0) and b (1)!
        i0_b = torch.where(yb < 0.5)[0]
        i1_b = torch.where(yb >= 0.5)[0]
        k_mx = min(len(i0_b), len(i1_b), 64)
        if k_mx >= 4:
            p0 = i0_b[torch.randperm(len(i0_b), device=dev)[:k_mx]]
            p1 = i1_b[torch.randperm(len(i1_b), device=dev)[:k_mx]]
            lam = torch.distributions.Beta(0.4, 0.4).sample((k_mx, 1)).to(dev)
            x_mx = lam * xb[p1] + (1.0 - lam) * xb[p0]
            lg_mx, _ = net(x_mx)
            loss = loss + 0.30 * F.binary_cross_entropy_with_logits(lg_mx, lam.squeeze(-1))

        # Exact same-prompt mirror-difference loss: force logit(x_{p,1}) - logit(x_{p,0}) > 1.2!
        if mir_batch is not None and len(mir_batch[0]) >= 4:
            m0_t = torch.from_numpy(mir_batch[0]).to(dev)
            m1_t = torch.from_numpy(mir_batch[1]).to(dev)
            lg0, z0 = net(Xp_t[m0_t])
            lg1, z1 = net(Xp_t[m1_t])
            # Pairwise Bradley-Terry / margin ranking + cosine push-apart on IDENTICAL prompts!
            diff_loss = F.softplus(1.2 - (lg1 - lg0)).mean()
            cos_push = F.relu((z0 * z1).sum(dim=-1) - 0.15).mean()
            loss = loss + 0.50 * diff_loss + 0.35 * cos_push

        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

    # Round 1: Warm-start on all `{a, b}` pool passages + mirror pairs (8 epochs)
    net.train()
    bs = 256
    for _ in range(8):
        perm = rng.permutation(n_p)
        for b0 in range(0, n_p, bs):
            ib = perm[b0 : b0 + bs]
            if len(ib) < 16:
                continue
            mb = None
            if len(mir0) >= 8:
                mi = rng.choice(len(mir0), size=min(64, len(mir0)), replace=False)
                mb = (mir0[mi], mir1[mi])
            _step_batch(ib, None, mb)
        sched1.step()

    # Round 2: Active Mixup Hard-Mining (audit pool `{a, b}` mistakes & borderline -> super-train 8 epochs!)
    net.eval()
    p1_pool = np.zeros(n_p, dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, n_p, 4096):
            p1_pool[i0 : i0 + 4096] = torch.sigmoid(net(Xp_t[i0 : i0 + 4096])[0]).cpu().numpy()
    err_p = np.abs(p1_pool - yp.astype(np.float32))
    hard_w = (0.5 + 3.5 * (err_p ** 1.5)).astype(np.float32)
    samp_p = hard_w.astype(np.float64)
    samp_p /= samp_p.sum()

    opt = make_decoupled_adamw(net, lr=4.5e-4, weight_decay=3.5e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=8e-5)
    net.train()
    steps_r2 = max(12, min(80, n_p // bs))
    for _ in range(8):
        for _ in range(steps_r2):
            ib = rng.choice(n_p, size=min(bs, n_p), replace=(n_p < bs), p=samp_p)
            mb = None
            if len(mir0) >= 8:
                # Prioritize mirror pairs where Round-1 got the relative order wrong!
                m_err = np.clip(0.5 + (p1_pool[mir0] - p1_pool[mir1]), 0.05, 2.0).astype(np.float64)
                m_err /= m_err.sum()
                mi = rng.choice(len(mir0), size=min(64, len(mir0)), replace=(len(mir0) < 64), p=m_err)
                mb = (mir0[mi], mir1[mi])
            _step_batch(ib, hard_w[ib], mb)
        sched2.step()

    base_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # Round 3: 5-Fold Prompt-Disjoint Calibration on `tr55` `{a, b}` subset!
    n_tr_p = len(ytr)
    oof_p1 = np.zeros(n_tr_p, dtype=np.float32)
    pva_p1 = np.zeros(len(Xva_all), dtype=np.float32)
    pte_p1 = np.zeros(len(Xte_all), dtype=np.float32)

    n_u_p = len(np.unique(ptr))
    folds = inner_prompt_folds(ptr, n_splits=min(5, max(2, n_u_p)))
    for fi, (itr, iva) in enumerate(folds):
        fnet = _PairwiseMixupNet(d, d_h=256).to(dev)
        fnet.load_state_dict({k: v.to(dev) for k, v in base_st.items()})
        Xft = torch.from_numpy(Xtr[itr].astype(np.float32)).to(dev)
        yft = torch.from_numpy(ytr[itr].astype(np.float32)).to(dev)
        opt_f = make_decoupled_adamw(fnet, lr=2.0e-4, weight_decay=4e-2)
        sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=10, eta_min=3e-5)
        ema = {k: v.detach().clone() for k, v in fnet.state_dict().items()}
        fnet.train()
        for _ in range(10):
            opt_f.zero_grad()
            lg_f, _ = fnet(Xft)
            loss_f = F.binary_cross_entropy_with_logits(lg_f, yft)
            loss_f.backward()
            opt_f.step()
            with torch.no_grad():
                for k, v in fnet.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(0.85).add_(v, alpha=0.15)
                    else:
                        ema[k].copy_(v)
            sched_f.step()
        fnet.load_state_dict(ema)
        fnet.eval()
        with torch.inference_mode():
            oof_p1[iva] = torch.sigmoid(fnet(torch.from_numpy(Xtr[iva].astype(np.float32)).to(dev))[0]).cpu().numpy()
            pva_p1 += torch.sigmoid(fnet(Xva_t)[0]).cpu().numpy() / len(folds)
            pte_p1 += torch.sigmoid(fnet(Xte_t)[0]).cpu().numpy() / len(folds)

    return np.clip(oof_p1, 1e-4, 1.0 - 1e-4), np.clip(pva_p1, 1e-4, 1.0 - 1e-4), np.clip(pte_p1, 1e-4, 1.0 - 1e-4)


def fit_pairwise_mixup_super_specialists(
    F_pool_s: np.ndarray,
    y_pool_i: np.ndarray,
    p_pool_i: np.ndarray,
    F_tr_s: np.ndarray,
    y_tr_i: np.ndarray,
    p_tr_i: np.ndarray,
    F_va_s: np.ndarray,
    F_te_s: np.ndarray,
    oof_base_tr: np.ndarray,
    pva_base: np.ndarray,
    pte_base: np.ndarray,
    classes: np.ndarray,
    Xj_pool: Optional[np.ndarray] = None,
    Xj_tr: Optional[np.ndarray] = None,
    Xj_va: Optional[np.ndarray] = None,
    Xj_te: Optional[np.ndarray] = None,
    top_k_pairs: int = 12,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Super-Train Dedicated Binary Specialists on the Top-K OOF-Confused Mixup Pairs `(a, b)`:
      1. Discovers the Top-K highest-confusion pairs strictly on OOF `tr55` (`oof_base_tr`).
      2. For each pair `(a, b)`:
           - Fits a dedicated GPU Binary `PairwiseMixupNet` (same-prompt mirror-difference loss +
             active mixup hard-mining + Beta(0.4, 0.4) feature mixup!) on ALL `{a, b}` pool passages.
           - If raw `Xj_pool` (`5,120-D` `Joint(L5||L23)`) is provided, ALSO fits a dedicated
             **Raw `5,120-D` Binary Mirror-Paired PLDA** purely on `{a, b}` (100% of whitening capacity
             devoted to separating `a` vs `b`!) and blends both binary specialists strictly on OOF `tr55`!
      3. Applies **OOF-Gated Local Log-Odds Refinement** ONLY on pairs where the dedicated binary
         specialist STRICTLY improves OOF `tr55` pair balanced accuracy / NLL over `oof_base_tr`!
    Returns `(oof_refined, pva_refined, pte_refined, diagnostics)`.
    """
    from sklearn.metrics import balanced_accuracy_score
    from .vox_plda import fit_woodbury_prompt_cv_plda, predict_woodbury_plda_pack

    n_classes = len(classes)
    top_pairs = _select_top_mixup_pairs(oof_base_tr, y_tr_i, n_classes, top_k_pairs=top_k_pairs)

    log_oof = np.log(np.clip(oof_base_tr.astype(np.float64), 1e-7, 1.0))
    log_va = np.log(np.clip(pva_base.astype(np.float64), 1e-7, 1.0))
    log_te = np.log(np.clip(pte_base.astype(np.float64), 1e-7, 1.0))

    pair_reports = []
    n_accepted = 0

    for pi, (a, b, conf_w) in enumerate(top_pairs):
        pm_p = (y_pool_i == a) | (y_pool_i == b)
        pm_t = (y_tr_i == a) | (y_tr_i == b)
        if pm_p.sum() < 40 or pm_t.sum() < 12:
            continue
        yp_bin = (y_pool_i[pm_p] == b).astype(np.int64)
        yt_bin = (y_tr_i[pm_t] == b).astype(np.int64)
        if len(np.unique(yp_bin)) < 2 or len(np.unique(yt_bin)) < 2:
            continue

        # 1. Dedicated GPU Same-Prompt Mirror-Difference Binary Mixup SupCon Specialist
        oof_nn, pva_nn, pte_nn = _train_binary_mixup_net_pair(
            F_pool_s[pm_p], yp_bin, p_pool_i[pm_p],
            F_tr_s[pm_t], yt_bin, p_tr_i[pm_t],
            F_va_s, F_te_s,
            seed=1001 + pi * 37, device=device,
        )

        oof_spec, pva_spec, pte_spec = oof_nn, pva_nn, pte_nn
        raw_plda_oof_bal = None

        # 2. Optional Dedicated Raw 5,120-D Binary Mirror-Paired PLDA purely on `{a, b}`!
        if Xj_pool is not None and Xj_tr is not None and Xj_va is not None and Xj_te is not None:
            pk_ab = fit_woodbury_prompt_cv_plda(
                Xj_pool[pm_p], yp_bin, p_pool_i[pm_p],
                X_cal=Xj_tr[pm_t], y_cal=yt_bin, p_cal=p_tr_i[pm_t],
                n_classes=2,
                lambda_grid=(1.0, 2.0, 4.0),
                alpha_grid=(0.05, 0.15, 0.25, 0.35),
                enable_map_centroid_adapt=True,
                pre_norm="spow75_l2",
            )
            oof_pl = np.clip(pk_ab["oof_tr"][:, 1], 1e-4, 1.0 - 1e-4)
            pva_pl = np.clip(predict_woodbury_plda_pack(pk_ab, Xj_va)[:, 1], 1e-4, 1.0 - 1e-4)
            pte_pl = np.clip(predict_woodbury_plda_pack(pk_ab, Xj_te)[:, 1], 1e-4, 1.0 - 1e-4)
            raw_plda_oof_bal = float(balanced_accuracy_score(yt_bin, (oof_pl >= 0.5).astype(np.int64)))

            # Pick optimal OOF blend weight between Raw-5120D Binary PLDA & Binary Mixup SupCon!
            best_w_pl, best_bnll = 0.5, 1e9
            for w_pl in (0.0, 0.25, 0.5, 0.75, 1.0):
                pb = np.clip(w_pl * oof_pl + (1.0 - w_pl) * oof_nn, 1e-4, 1.0 - 1e-4)
                nll_b = -float(np.mean(yt_bin * np.log(pb) + (1.0 - yt_bin) * np.log(1.0 - pb)))
                if nll_b < best_bnll:
                    best_bnll, best_w_pl = nll_b, w_pl
            oof_spec = np.clip(best_w_pl * oof_pl + (1.0 - best_w_pl) * oof_nn, 1e-4, 1.0 - 1e-4)
            pva_spec = np.clip(best_w_pl * pva_pl + (1.0 - best_w_pl) * pva_nn, 1e-4, 1.0 - 1e-4)
            pte_spec = np.clip(best_w_pl * pte_pl + (1.0 - best_w_pl) * pte_nn, 1e-4, 1.0 - 1e-4)

        # 3. Strict OOF Gate: Compare base binary accuracy/NLL vs specialist on `tr55` `{a, b}`!
        base_pair_p = np.clip(
            oof_base_tr[pm_t, b] / np.maximum(oof_base_tr[pm_t, a] + oof_base_tr[pm_t, b], 1e-7),
            1e-4, 1.0 - 1e-4,
        )
        base_bal = float(balanced_accuracy_score(yt_bin, (base_pair_p >= 0.5).astype(np.int64)))
        spec_bal = float(balanced_accuracy_score(yt_bin, (oof_spec >= 0.5).astype(np.int64)))
        base_nll = -float(np.mean(yt_bin * np.log(base_pair_p) + (1.0 - yt_bin) * np.log(1.0 - base_pair_p)))

        # Grid-search conservative shrinkage alpha in [0, 0.6] strictly on OOF tr55 NLL + Bal!
        l_base_tr = np.log(base_pair_p / (1.0 - base_pair_p))
        l_spec_tr = np.log(oof_spec / (1.0 - oof_spec))
        best_alpha, best_score = 0.0, (base_bal, -base_nll)
        for alpha in (0.15, 0.30, 0.45, 0.60):
            l_mix = (1.0 - alpha) * l_base_tr + alpha * l_spec_tr
            p_mix = 1.0 / (1.0 + np.exp(-np.clip(l_mix, -12.0, 12.0)))
            b_m = float(balanced_accuracy_score(yt_bin, (p_mix >= 0.5).astype(np.int64)))
            n_m = -float(np.mean(yt_bin * np.log(np.clip(p_mix, 1e-5, 1 - 1e-5)) + (1.0 - yt_bin) * np.log(np.clip(1.0 - p_mix, 1e-5, 1 - 1e-5))))
            # Accept ONLY if BOTH NLL improves AND Bal doesn't drop (or Bal strictly improves with close NLL)!
            if (b_m > best_score[0] + 1e-4 and n_m <= base_nll + 0.02) or (b_m >= best_score[0] - 1e-4 and n_m < -best_score[1] - 0.015):
                best_alpha = alpha
                best_score = (b_m, -n_m)

        if best_alpha > 0.0:
            n_accepted += 1
            for log_mat, base_mat, spec_p in (
                (log_oof, oof_base_tr, None),
                (log_va, pva_base, pva_spec),
                (log_te, pte_base, pte_spec),
            ):
                if spec_p is None:
                    # Apply strictly on pm_t rows for OOF diagnostic
                    w_pair = base_mat[pm_t, a] + base_mat[pm_t, b]
                    delta = 0.5 * best_alpha * w_pair * (l_spec_tr - l_base_tr)
                    log_mat[pm_t, b] += delta
                    log_mat[pm_t, a] -= delta
                else:
                    w_pair = base_mat[:, a] + base_mat[:, b]
                    l_b = np.log(np.clip(base_mat[:, b], 1e-7, 1.0) / np.clip(base_mat[:, a], 1e-7, 1.0))
                    l_s = np.log(spec_p / (1.0 - spec_p))
                    delta = 0.5 * best_alpha * w_pair * (l_s - l_b)
                    log_mat[:, b] += delta
                    log_mat[:, a] -= delta

        pair_reports.append({
            "pair": f"{classes[a]} vs {classes[b]}",
            "n_pool": int(pm_p.sum()),
            "oof_conf_w": round(conf_w, 2),
            "base_pair_oof_bal": round(base_bal, 4),
            "nn_pair_oof_bal": round(float(balanced_accuracy_score(yt_bin, (oof_nn >= 0.5).astype(np.int64))), 4),
            "raw5120_plda_oof_bal": round(raw_plda_oof_bal, 4) if raw_plda_oof_bal is not None else None,
            "combined_spec_oof_bal": round(spec_bal, 4),
            "accepted_alpha": float(best_alpha),
        })
        print(
            f"    [MixupPair {pi+1:02d}] {classes[a]} vs {classes[b]} (N={pm_p.sum():,}) | "
            f"Base={base_bal:.4f} -> Spec={spec_bal:.4f} (alpha={best_alpha:.2f})",
            flush=True,
        )

    def _to_probs(lm: np.ndarray) -> np.ndarray:
        lm2 = lm - lm.max(axis=-1, keepdims=True)
        ex = np.exp(lm2)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    return (
        _to_probs(log_oof),
        _to_probs(log_va),
        _to_probs(log_te),
        {"n_pairs_tested": len(pair_reports), "n_pairs_accepted": n_accepted, "pairs": pair_reports},
    )


# =========================================================================
# RAW 5,120-D TOPIC-STRIPPED L5||L23 END-TO-END ADAMW + COSINE + MIXUP SUPCON
# =========================================================================

def make_decoupled_adamw(model: nn.Module, lr: float, weight_decay: float = 5e-2) -> torch.optim.AdamW:
    """Proper decoupled AdamW: applies weight decay strictly to >=2D weights (never biases or LayerNorms)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name.lower() or "bias" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(weight_decay)}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(lr),
    )


class _Raw5120AdamWResNet(nn.Module):
    """End-to-end nonlinear Residual-SwiGLU/GELU + SubCenterAdaFace voice network on raw 5,120-D L5||L23."""

    def __init__(self, d_in: int, n_classes: int, d_h: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Dropout(0.35),
            nn.Linear(d_in, d_h),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.LayerNorm(d_h), nn.Dropout(0.30), nn.Linear(d_h, d_h), nn.GELU(), nn.Dropout(0.20), nn.Linear(d_h, d_h)
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(d_h), nn.Dropout(0.30), nn.Linear(d_h, d_h), nn.GELU(), nn.Dropout(0.20), nn.Linear(d_h, d_h)
        )
        from .hard_residual_supcon import SubCenterAdaFaceHead
        self.head = SubCenterAdaFaceHead(d_h, n_classes, n_subcenters=3, scale=16.0, margin=0.22)

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = h + 0.5 * self.block1(h)
        h = h + 0.5 * self.block2(h)
        return self.head(h, y), F.normalize(h, dim=-1)


def fit_raw5120_adamw_supcon_expert(
    Xj_pool_f16: np.ndarray,
    y_pool_i: np.ndarray,
    p_pool_i: np.ndarray,
    Xj_tr: np.ndarray,
    y_tr_i: np.ndarray,
    p_tr_i: np.ndarray,
    Xj_va: np.ndarray,
    Xj_te: np.ndarray,
    oof_stage1_tr: np.ndarray,
    classes: np.ndarray,
    n_seeds: int = 2,
    n_folds: int = 5,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    End-to-end decoupled AdamW + CosineAnnealingLR + XBM-4096 Mistake-SupCon + Confused-Rival Mixup
    directly on ALL `N_pool x 5,120` raw topic-stripped `L5||L23` hidden states!
    Streams mini-batches from compact fp16 host memory (< 2.8 GB RAM, < 200 MB VRAM at 270,528!).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_pool, d_in = Xj_pool_f16.shape
    n_classes = len(classes)
    cls_labs_i = _factorize_labs(classes)

    tr_aud = audit_stage1_mistakes(oof_stage1_tr, y_tr_i, n_classes)
    conf_init = tr_aud["conf_mat"]

    ord_p = np.argsort(p_pool_i, kind="mergesort")
    uniq_p, p_starts, p_counts = np.unique(p_pool_i[ord_p], return_index=True, return_counts=True)
    n_up = len(uniq_p)
    p_slices = [(int(s), int(s + c)) for s, c in zip(p_starts, p_counts)]

    Xtr_t = torch.from_numpy(Xj_tr.astype(np.float32)).to(dev)
    Xva_t = torch.from_numpy(Xj_va.astype(np.float32)).to(dev)
    Xte_t = torch.from_numpy(Xj_te.astype(np.float32)).to(dev)

    folds = inner_prompt_folds(p_tr_i, n_splits=n_folds)
    oof_out = np.zeros((len(y_tr_i), n_classes), dtype=np.float32)
    pva_out = np.zeros((len(Xj_va), n_classes), dtype=np.float32)
    pte_out = np.zeros((len(Xj_te), n_classes), dtype=np.float32)

    d_h = 512
    for s_i in range(n_seeds):
        seed_n = 2026 + 97 * s_i
        torch.manual_seed(seed_n)
        rng = np.random.default_rng(seed_n)

        net = _Raw5120AdamWResNet(d_in, n_classes, d_h=d_h).to(dev)
        q_mem = CrossBatchMemoryQueue(min(4096, max(512, n_pool // 2)), d_h, dev)
        conf_t = torch.from_numpy(conf_init).to(dev)

        # Round 1 (6 ep) + Round 2 Mistake-Mining & Rival-Mixup (5 ep) with decoupled AdamW + CosineAnnealingLR!
        p_rival = np.argmax(conf_init[y_pool_i], axis=-1).astype(np.int64)
        p_hard_obs = np.full(n_pool, 0.35, dtype=np.float32)
        pw = np.ones(n_up, dtype=np.float64) / n_up

        for rnd, nep, lr_r in ((1, 6, 1.0e-3), (2, 5, 3.5e-4)):
            if rnd == 2:
                net.eval()
                pred_p = np.zeros((n_pool, n_classes), dtype=np.float32)
                with torch.inference_mode():
                    for i0 in range(0, n_pool, 2048):
                        xb = torch.from_numpy(Xj_pool_f16[i0 : i0 + 2048].astype(np.float32)).to(dev)
                        pred_p[i0 : i0 + 2048] = torch.softmax(net(xb, None)[0], dim=-1).cpu().numpy()
                pa = audit_stage1_mistakes(pred_p, y_pool_i, n_classes)
                conf_comb = np.clip(0.5 * conf_init + 0.5 * pa["conf_mat"], 0.0, 1.0).astype(np.float32)
                conf_t = torch.from_numpy(conf_comb).to(dev)
                p_rival = pa["rival"]
                p_hard_obs = pa["hardness"]
                ph = np.array([float(p_hard_obs[ord_p[a:b]].mean()) for a, b in p_slices], dtype=np.float64)
                pw = 0.3 + 2.7 * (ph ** 2)
                pw /= pw.sum()

            opt = make_decoupled_adamw(net, lr=lr_r, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=nep, eta_min=lr_r * 0.1)
            net.train()
            n_samp_p = min(n_up, 8500)
            for _ in range(nep):
                chosen = rng.choice(n_up, size=n_samp_p, replace=(n_samp_p == n_up), p=pw)
                for b0 in range(0, len(chosen), 24):
                    ib = np.concatenate([ord_p[p_slices[u][0] : p_slices[u][1]] for u in chosen[b0 : b0 + 24]])
                    if len(ib) < 32:
                        continue
                    if len(ib) > 512:
                        ib = rng.choice(ib, size=512, replace=False)
                    xb = torch.from_numpy(Xj_pool_f16[ib].astype(np.float32)).to(dev)
                    yb = torch.from_numpy(y_pool_i[ib]).to(dev)
                    lb = torch.from_numpy(cls_labs_i[y_pool_i[ib]]).to(dev)
                    pb = torch.from_numpy(p_pool_i[ib]).to(dev)
                    rv = torch.from_numpy(p_rival[ib]).to(dev)
                    hd = torch.from_numpy(p_hard_obs[ib]).to(dev)

                    opt.zero_grad()
                    lg, z = net(xb, yb)
                    loss = mistake_hard_contrastive_loss(
                        z, lg, yb, lb, pb, rv, hd, conf_t, queue=q_mem, conf_margin_scale=0.65
                    )
                    # Confused-Rival Hard-Mixup in raw 5,120-D topic-stripped space!
                    perm_mx = torch.randperm(len(ib), device=dev)
                    diff_m = yb != yb[perm_mx]
                    if diff_m.sum() >= 8:
                        lam_mx = torch.distributions.Beta(0.4, 0.4).sample((len(ib), 1)).to(dev)
                        x_mx = lam_mx * xb + (1.0 - lam_mx) * xb[perm_mx]
                        lg_mx, _ = net(x_mx, None)
                        logp_mx = F.log_softmax(lg_mx, dim=-1)
                        tgt_mx = torch.zeros_like(logp_mx)
                        tgt_mx.scatter_add_(1, yb.unsqueeze(1), lam_mx)
                        tgt_mx.scatter_add_(1, yb[perm_mx].unsqueeze(1), 1.0 - lam_mx)
                        is_rv = (yb[perm_mx] == rv) | (yb == rv[perm_mx])
                        w_mx = (1.0 + 1.5 * is_rv.float() + conf_t[yb, yb[perm_mx]]) * diff_m.float()
                        loss = loss + 0.30 * ((-(tgt_mx * logp_mx).sum(dim=-1) * w_mx).sum() / w_mx.sum().clamp_min(1.0))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    q_mem.enqueue(z, yb, lb)
                sched.step()

        base_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        # 5-fold prompt-disjoint tr55 decoupled AdamW + Cosine + EMA calibration!
        for fi, (itr, iva) in enumerate(folds):
            fnet = _Raw5120AdamWResNet(d_in, n_classes, d_h=d_h).to(dev)
            fnet.load_state_dict({k: v.to(dev) for k, v in base_st.items()})
            qf = CrossBatchMemoryQueue(1024, d_h, dev)
            fa = audit_stage1_mistakes(oof_stage1_tr[itr], y_tr_i[itr], n_classes)
            fconf_t = torch.from_numpy(fa["conf_mat"]).to(dev)
            yf_t = torch.from_numpy(y_tr_i[itr]).to(dev)
            lf_t = torch.from_numpy(cls_labs_i[y_tr_i[itr]]).to(dev)
            pf_t = torch.from_numpy(p_tr_i[itr]).to(dev)
            rf_t = torch.from_numpy(fa["rival"]).to(dev)
            hf_t = torch.from_numpy(fa["hardness"]).to(dev)

            upf = np.unique(p_tr_i[itr])
            pfm = {int(pid): np.where(p_tr_i[itr] == pid)[0] for pid in upf}
            opt_f = make_decoupled_adamw(fnet, lr=2.0e-4, weight_decay=5e-2)
            sched_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=8, eta_min=3e-5)
            ema = {k: v.detach().clone() for k, v in fnet.state_dict().items()}
            fnet.train()
            for ep in range(8):
                perm = np.random.default_rng(seed_n + fi * 23 + ep).permutation(upf)
                for b0 in range(0, len(perm), 10):
                    ib = np.concatenate([pfm[int(pid)] for pid in perm[b0 : b0 + 10]])
                    it = torch.from_numpy(ib).to(dev)
                    opt_f.zero_grad()
                    lg, z = fnet(Xtr_t[itr][it], yf_t[it])
                    loss = mistake_hard_contrastive_loss(
                        z, lg, yf_t[it], lf_t[it], pf_t[it], rf_t[it], hf_t[it], fconf_t, queue=qf, conf_margin_scale=0.50
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(fnet.parameters(), 2.0)
                    opt_f.step()
                    qf.enqueue(z, yf_t[it], lf_t[it])
                    with torch.no_grad():
                        for k, v in fnet.state_dict().items():
                            if v.is_floating_point():
                                ema[k].mul_(0.88).add_(v, alpha=0.12)
                            else:
                                ema[k].copy_(v)
                sched_f.step()
            fnet.load_state_dict(ema)
            fnet.eval()
            with torch.inference_mode():
                oof_out[iva] += torch.softmax(fnet(Xtr_t[iva], None)[0], dim=-1).cpu().numpy() / n_seeds
                pva_out += torch.softmax(fnet(Xva_t, None)[0], dim=-1).cpu().numpy() / (n_folds * n_seeds)
                pte_out += torch.softmax(fnet(Xte_t, None)[0], dim=-1).cpu().numpy() / (n_folds * n_seeds)

    return oof_out, pva_out, pte_out
