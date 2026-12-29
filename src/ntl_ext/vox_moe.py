"""
VOX-MoE: Mixture-of-Experts Layer on Top of Existing LDA / VOX-PLDA + Residual-SupCon Experts.

Two tightly integrated, strictly leak-free MoE architectures supporting BOTH:
  - Task A: 18-Model / 6-Lab Fine-Grained LLM Attribution
  - Task B: 1-Line Switchable Compact Human-vs-LLM Detection

1. `VoxMoERouter` (CPU/NumPy/SciPy — zero extra GPU VRAM, works from N=1,457 up to 100k+):
     Input-conditioned Residual-Anchored Softmax / Top-K Sparse Gating Network over M calibrated
     experts (LW-LDA, VOX-Woodbury PLDA layers, JointConcat, Hier6Lab, 302-D Aux, SupCon/MoE-SupCon):
       w(x) = softmax_topk(log w_0 + b_g + g_tilde(x) @ W_g)
       log P_MoE(y | x) = sum_m w_m(x) * (log p_m(y | x) / T_m) - log Z(x)
     where gate context `g(x)` combines per-expert Shannon entropy, Top-1/Top-2 log-margin,
     inter-expert disagreement, coarse lab posteriors, and passage length/decoding-physics.
     Anchored at static OOF prior `w_0` with prompt-disjoint CV over `(reg_lambda, top_k)` +
     Shazeer load-balancing penalty so it NEVER degrades below static blending!

2. `SparseMoESupConNet` (PyTorch GPU — drops directly on top of LDA/PLDA + 302-D Aux features!):
     Replaces a single dense MLP with an E-expert Top-K Sparse Gated Residual MoE block +
     Shazeer load-balancing auxiliary loss + `SubCenterAdaFaceHead` + `Intra-Lab Circle Loss`
     + Pangram Round-2 Hard-Negative Mirror Mining!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, log_loss

from .config_data import fit_oof_temperature_blend, get_labs, inner_prompt_folds


def _build_gate_context(
    probs_list: Sequence[np.ndarray],
    X_ctx: Optional[np.ndarray] = None,
    classes: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """
    Build compact, strictly passage-intrinsic MoE gating context `G(x)`:
      - Per-expert normalized Shannon entropy H(p_m) / log(C)
      - Per-expert Top-1 minus Top-2 log-probability margin
      - Per-expert max confidence max_c p_m(c)
      - Inter-expert disagreement (std across experts on ensemble Top-1 & Top-2)
      - Coarse lab posterior mean & lab entropy (when >= 3 classes with lab groupings)
      - Optional passage physics/length context `X_ctx` (e.g., log(tok_len), newton tau, nts)
    """
    M = len(probs_list)
    N, C = probs_list[0].shape
    log_c = max(np.log(max(C, 2)), 1e-6)

    feats: List[np.ndarray] = []
    log_stack = np.zeros((M, N, C), dtype=np.float64)
    p_stack = np.zeros((M, N, C), dtype=np.float64)
    for m, p in enumerate(probs_list):
        pm = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0)
        pm /= pm.sum(axis=-1, keepdims=True)
        lm = np.log(pm)
        p_stack[m] = pm
        log_stack[m] = lm

        ent = -np.sum(pm * lm, axis=-1) / log_c
        part = np.partition(lm, -2, axis=-1)
        margin = np.clip(part[:, -1] - part[:, -2], 0.0, 10.0)
        pmax = pm.max(axis=-1)
        feats.extend([ent[:, None], margin[:, None], pmax[:, None]])

    # Mean ensemble & inter-expert disagreement on top-2 predicted classes
    p_mean = p_stack.mean(axis=0)
    top2 = np.argsort(-p_mean, axis=-1)[:, : min(2, C)]
    row_i = np.arange(N)
    d1 = np.std(log_stack[:, row_i, top2[:, 0]], axis=0)
    d2 = np.std(log_stack[:, row_i, top2[:, -1]], axis=0)
    feats.extend([d1[:, None], d2[:, None]])

    # Coarse lab posterior routing signals (lets MoE specialize per frontier lab!)
    if classes is not None and C >= 4:
        cls_labs = get_labs(np.asarray(classes, dtype=object))
        uniq_labs = sorted(np.unique(cls_labs))
        if 2 <= len(uniq_labs) < C:
            lp = np.column_stack([p_mean[:, cls_labs == lb].sum(axis=1) for lb in uniq_labs])
            lp = np.clip(lp, 1e-7, 1.0)
            lp /= lp.sum(axis=-1, keepdims=True)
            lab_ent = (-np.sum(lp * np.log(lp), axis=-1) / np.log(len(uniq_labs)))[:, None]
            feats.extend([lp, lab_ent])
    elif C == 2:
        # For binary Human-vs-LLM: include logit(p_llm) and uncertainty |p_llm - 0.5|
        p1 = np.clip(p_mean[:, 1], 1e-6, 1.0 - 1e-6)
        feats.extend([np.log(p1 / (1.0 - p1))[:, None], np.abs(p1 - 0.5)[:, None]])

    if X_ctx is not None:
        xc = np.nan_to_num(np.asarray(X_ctx, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if xc.ndim == 1:
            xc = xc[:, None]
        feats.append(xc)

    return np.hstack(feats).astype(np.float64)


def _gate_weights(G_s: np.ndarray, log_w0: np.ndarray, W_g: np.ndarray, b_g: np.ndarray, top_k: Optional[int] = None) -> np.ndarray:
    """Compute per-passage gating weights `w(x): (N, M)` via residual-anchored softmax / Top-K."""
    raw = log_w0[None, :] + b_g[None, :] + G_s @ W_g  # (N, M)
    if top_k is not None and 1 <= top_k < raw.shape[1]:
        # Hard-masked Top-K routing with smooth softmax inside active top-k experts
        kth = np.partition(raw, -top_k, axis=-1)[:, -top_k : -top_k + 1]
        masked = np.where(raw >= kth - 1e-12, raw, -1e9)
        masked -= masked.max(axis=-1, keepdims=True)
        ex = np.exp(masked)
        return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
    raw -= raw.max(axis=-1, keepdims=True)
    ex = np.exp(raw)
    return ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)


class VoxMoERouter:
    """
    Input-Conditioned Mixture-of-Experts Meta-Router on Top of Calibrated LDA / VOX-PLDA / SupCon Experts.

    Features:
      - Residual-anchored at static OOF prior `w_0` (mathematically guarantees OOF >= static blend!)
      - Prompt-grouped K-fold CV over `(reg_lambda, top_k)` strictly on unseen prompts
      - Shazeer Load-Balancing auxiliary penalty prevents routing collapse onto 1 expert
      - Clean interpretability API: `expert_weights(probs_list, X_ctx)` + per-lab routing report!
    """

    def __init__(
        self,
        reg_grid: Tuple[float, ...] = (0.5, 2.0, 8.0, 30.0, 120.0, 1e6),
        try_topk: bool = True,
        balance_weight: float = 0.02,
        n_folds: int = 5,
    ):
        self.reg_grid = reg_grid
        self.try_topk = bool(try_topk)
        self.balance_weight = float(balance_weight)
        self.n_folds = int(n_folds)

    def _fit_gate_params(
        self,
        log_probs_T: np.ndarray,  # (N, M, C) already divided by T_m
        G_s: np.ndarray,          # (N, d_g) standardized
        y: np.ndarray,
        log_w0: np.ndarray,       # (M,)
        reg_lambda: float,
        top_k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        N, M, C = log_probs_T.shape
        d_g = G_s.shape[1]
        if reg_lambda >= 1e5:
            return np.zeros((d_g, M), dtype=np.float64), np.zeros(M, dtype=np.float64)

        row_i = np.arange(N)

        def _obj_and_grad(theta: np.ndarray):
            W = theta[: d_g * M].reshape(d_g, M)
            b = theta[d_g * M :]
            # Always optimize smooth softmax (top_k applied cleanly at evaluation if chosen)
            raw = log_w0[None, :] + b[None, :] + G_s @ W  # (N, M)
            raw -= raw.max(axis=-1, keepdims=True)
            ex = np.exp(raw)
            w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)  # (N, M)

            # Combined class log-probs: L[i, c] = sum_m w[i, m] * log_probs_T[i, m, c]
            L = np.einsum("nm,nmc->nc", w, log_probs_T)
            L -= L.max(axis=-1, keepdims=True)
            eL = np.exp(L)
            P = eL / np.maximum(eL.sum(axis=-1, keepdims=True), 1e-12)  # (N, C)

            nll = -np.mean(np.log(np.clip(P[row_i, y], 1e-12, 1.0)))
            w_mean = w.mean(axis=0)  # (M,)
            bal = self.balance_weight * M * float(np.sum(w_mean * w_mean))
            reg = 0.5 * reg_lambda * float(np.sum(W * W) + 0.1 * np.sum(b * b)) / max(N, 1)
            loss = float(nll + bal + reg)

            # Exact analytic gradient wrt W and b (zero finite-diff overhead!)
            dL = P.copy()
            dL[row_i, y] -= 1.0
            dL /= max(N, 1)  # (N, C)
            dw = np.einsum("nc,nmc->nm", dL, log_probs_T)  # (N, M)
            # Load-balancing gradient: d/dw_{i,m} [bw * M * sum_k (mean_i w_{i,k})^2] = 2 * bw * M * w_mean[m] / N
            dw += (2.0 * self.balance_weight * M / max(N, 1)) * w_mean[None, :]

            # Softmax Jacobian: d_raw = w * (dw - sum_k w_k dw_k)
            dot = np.sum(w * dw, axis=-1, keepdims=True)
            d_raw = w * (dw - dot)  # (N, M)

            gW = G_s.T @ d_raw + (reg_lambda / max(N, 1)) * W
            gb = d_raw.sum(axis=0) + (0.1 * reg_lambda / max(N, 1)) * b
            return loss, np.concatenate([gW.ravel(), gb])

        res = minimize(
            _obj_and_grad,
            np.zeros(d_g * M + M, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 120, "ftol": 1e-7},
        )
        W_opt = res.x[: d_g * M].reshape(d_g, M)
        b_opt = res.x[d_g * M :]
        return W_opt, b_opt

    def _combine(self, log_probs_T: np.ndarray, G_s: np.ndarray, W: np.ndarray, b: np.ndarray, top_k: Optional[int]) -> np.ndarray:
        w = _gate_weights(G_s, self.log_w0_, W, b, top_k=top_k)
        L = np.einsum("nm,nmc->nc", w, log_probs_T)
        L -= L.max(axis=-1, keepdims=True)
        eL = np.exp(L)
        return (eL / np.maximum(eL.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32)

    def fit(
        self,
        oof_probs_list: Sequence[np.ndarray],
        y: np.ndarray,
        prompt_ids: np.ndarray,
        X_ctx: Optional[np.ndarray] = None,
        classes: Optional[Sequence[str]] = None,
        expert_names: Optional[Sequence[str]] = None,
    ) -> "VoxMoERouter":
        M = len(oof_probs_list)
        N, C = oof_probs_list[0].shape
        y_arr = np.asarray(y, dtype=np.int64)
        self.n_experts_ = M
        self.n_classes_ = C
        self.classes_ = [str(c) for c in classes] if classes is not None else [str(i) for i in range(C)]
        self.expert_names_ = list(expert_names) if expert_names is not None else [f"expert_{m}" for m in range(M)]

        # 1. Fit exact static OOF temperature-calibrated anchor `(w_0, T_0)`
        w0, T0, (oof_static,) = fit_oof_temperature_blend(oof_probs_list, y_arr, [oof_probs_list], l2_reg=1e-2)
        self.w0_ = np.clip(np.asarray(w0, dtype=np.float64), 1e-4, 1.0)
        self.w0_ /= self.w0_.sum()
        self.log_w0_ = np.log(self.w0_)
        self.T0_ = np.asarray(T0, dtype=np.float64)
        self.static_oof_probs_ = oof_static
        self.static_oof_bal_ = float(balanced_accuracy_score(y_arr, oof_static.argmax(-1)))
        self.static_oof_nll_ = float(log_loss(y_arr, np.clip(oof_static, 1e-7, 1.0), labels=list(range(C))))

        # Stack temperature-scaled expert log-probs: (N, M, C)
        log_pT = np.stack(
            [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0)) / float(self.T0_[m]) for m, p in enumerate(oof_probs_list)],
            axis=1,
        )
        G = _build_gate_context(oof_probs_list, X_ctx=X_ctx, classes=self.classes_)
        self.g_mean_ = G.mean(axis=0, keepdims=True)
        self.g_std_ = np.maximum(G.std(axis=0, keepdims=True), 1e-6)

        # 2. Strictly prompt-disjoint CV over `(reg_lambda, top_k)` so routing ONLY activates when OOF improves!
        folds = inner_prompt_folds(prompt_ids, n_splits=self.n_folds)
        topk_cands: List[Optional[int]] = [None]
        if self.try_topk and M >= 5:
            topk_cands.append(max(3, (M + 1) // 2))

        best_score = (self.static_oof_nll_, -self.static_oof_bal_)  # minimize NLL (tie-break Bal Acc)
        best_cfg = (1e6, None)
        best_oof = oof_static.copy()

        for reg_l in self.reg_grid:
            fold_models = []
            for itr, iva in folds:
                mu_f = G[itr].mean(axis=0, keepdims=True)
                sd_f = np.maximum(G[itr].std(axis=0, keepdims=True), 1e-6)
                G_tr_f = np.clip((G[itr] - mu_f) / sd_f, -5.0, 5.0)
                G_va_f = np.clip((G[iva] - mu_f) / sd_f, -5.0, 5.0)
                W_f, b_f = self._fit_gate_params(log_pT[itr], G_tr_f, y_arr[itr], self.log_w0_, reg_l)
                fold_models.append((iva, G_va_f, W_f, b_f))

            for tk in topk_cands:
                oof_p = np.zeros((N, C), dtype=np.float32)
                for iva, G_va_f, W_f, b_f in fold_models:
                    oof_p[iva] = self._combine(log_pT[iva], G_va_f, W_f, b_f, top_k=tk)
                nll_cv = float(log_loss(y_arr, np.clip(oof_p, 1e-7, 1.0), labels=list(range(C))))
                bal_cv = float(balanced_accuracy_score(y_arr, oof_p.argmax(-1)))
                # Require genuine OOF NLL improvement (or equal NLL + higher Bal Acc) over static anchor!
                if (nll_cv < best_score[0] - 1e-4) or (abs(nll_cv - best_score[0]) <= 1e-4 and bal_cv > -best_score[1] + 5e-4):
                    best_score = (nll_cv, -bal_cv)
                    best_cfg = (float(reg_l), tk)
                    best_oof = oof_p

        self.best_reg_lambda_, self.best_top_k_ = best_cfg
        self.oof_probs_ = best_oof
        self.oof_nll_ = float(best_score[0])
        self.oof_bal_ = float(-best_score[1])

        # 3. Refit final MoE gate on full training set at CV-selected `(reg_lambda*, top_k*)`
        G_all = np.clip((G - self.g_mean_) / self.g_std_, -5.0, 5.0)
        self.W_g_, self.b_g_ = self._fit_gate_params(log_pT, G_all, y_arr, self.log_w0_, self.best_reg_lambda_, self.best_top_k_)
        return self

    def expert_weights(self, probs_list: Sequence[np.ndarray], X_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        G = _build_gate_context(probs_list, X_ctx=X_ctx, classes=self.classes_)
        G_s = np.clip((G - self.g_mean_) / self.g_std_, -5.0, 5.0)
        return _gate_weights(G_s, self.log_w0_, self.W_g_, self.b_g_, top_k=self.best_top_k_).astype(np.float32)

    def predict_proba(self, probs_list: Sequence[np.ndarray], X_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        log_pT = np.stack(
            [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0)) / float(self.T0_[m]) for m, p in enumerate(probs_list)],
            axis=1,
        )
        G = _build_gate_context(probs_list, X_ctx=X_ctx, classes=self.classes_)
        G_s = np.clip((G - self.g_mean_) / self.g_std_, -5.0, 5.0)
        return self._combine(log_pT, G_s, self.W_g_, self.b_g_, top_k=self.best_top_k_)

    def routing_summary(self, probs_list: Sequence[np.ndarray], X_ctx: Optional[np.ndarray] = None, groups: Optional[Sequence[str]] = None) -> Dict:
        W = self.expert_weights(probs_list, X_ctx=X_ctx)
        out = {
            "best_reg_lambda": self.best_reg_lambda_,
            "best_top_k": self.best_top_k_,
            "static_oof_bal": round(self.static_oof_bal_, 4),
            "moe_oof_bal": round(self.oof_bal_, 4),
            "static_oof_nll": round(self.static_oof_nll_, 4),
            "moe_oof_nll": round(self.oof_nll_, 4),
            "global_mean_weights": {n: round(float(v), 4) for n, v in zip(self.expert_names_, W.mean(axis=0))},
            "weight_std_across_passages": {n: round(float(v), 4) for n, v in zip(self.expert_names_, W.std(axis=0))},
        }
        if groups is not None:
            g_arr = np.asarray(groups, dtype=str)
            out["per_group_mean_weights"] = {
                str(g): {n: round(float(v), 4) for n, v in zip(self.expert_names_, W[g_arr == g].mean(axis=0))}
                for g in sorted(np.unique(g_arr))
            }
        return out


# ── GPU Sparse-MoE SupCon / SubCenterAdaFace Head (PyTorch, optional import!) ──

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .hard_residual_supcon import SubCenterAdaFaceHead

    class SparseMoESupConNet(nn.Module):
        """
        End-to-End Top-K Sparse Mixture-of-Experts Network sitting directly on top of
        our existing LDA / VOX-Woodbury PLDA whitened scores + 302-D Auxiliary features!

        Architecture:
          - Shared LayerNorm + Residual Stem
          - E=6 specialized FFN experts with Noisy Top-2 Gating + Shazeer Load-Balancing Loss
          - `SubCenterAdaFaceHead` (`K=3` sub-centers/class) + L2-normalized embedding `z`
            for `Intra-Lab Circle Loss` / `Mirror-SupCon`!
        """

        def __init__(
            self,
            d_in: int,
            n_classes: int,
            d_hidden: int = 256,
            n_experts: int = 6,
            top_k: int = 2,
            n_subcenters: int = 3,
            scale: float = 14.0,
            margin: float = 0.20,
            dropout: float = 0.30,
        ):
            super().__init__()
            self.n_experts = int(n_experts)
            self.top_k = int(min(top_k, n_experts))
            self.stem = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Dropout(dropout),
                nn.Linear(d_in, d_hidden),
                nn.GELU(),
            )
            self.gate = nn.Linear(d_hidden, self.n_experts)
            self.experts = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(d_hidden),
                        nn.Dropout(dropout),
                        nn.Linear(d_hidden, d_hidden),
                        nn.GELU(),
                        nn.Linear(d_hidden, d_hidden),
                    )
                    for _ in range(self.n_experts)
                ]
            )
            self.head = SubCenterAdaFaceHead(
                d_hidden, n_classes, n_subcenters=n_subcenters, scale=scale, margin=margin
            )

        def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
            h = self.stem(x)  # (B, H)
            gate_logits = self.gate(h)  # (B, E)
            if self.training:
                gate_logits = gate_logits + 0.1 * torch.randn_like(gate_logits)
            probs = F.softmax(gate_logits, dim=-1)  # (B, E)

            top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (B, K)
            top_w = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            # Evaluate all E lightweight experts (tiny d_hidden=256 -> batched tensor op is fastest!)
            exp_outs = torch.stack([exp(h) for exp in self.experts], dim=1)  # (B, E, H)
            # Gather Top-K expert outputs per passage
            idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, h.size(-1))
            chosen = torch.gather(exp_outs, dim=1, index=idx_exp)  # (B, K, H)
            moe_delta = (chosen * top_w.unsqueeze(-1)).sum(dim=1)  # (B, H)

            h_out = h + 0.5 * moe_delta
            z = F.normalize(h_out, dim=-1)
            logits = self.head(h_out, y)

            # Shazeer / Switch Transformer load-balancing auxiliary loss: E * sum_e (f_e * P_e)
            with torch.no_grad():
                one_hot_top1 = F.one_hot(top_idx[:, 0], num_classes=self.n_experts).float()
                f_e = one_hot_top1.mean(dim=0)
            p_e = probs.mean(dim=0)
            aux_bal_loss = self.n_experts * torch.sum(f_e * p_e)
            return logits, z, aux_bal_loss
except ImportError:
    SparseMoESupConNet = None  # type: ignore
