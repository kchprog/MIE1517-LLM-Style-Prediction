"""
Local Zero-Leakage Multi-Backbone + Dual-Band rsLoRA + Choice-Fisher + SmolLM2-1.7B + Blind Robust-DP Synthesizer:
Combines saved calibrated probability & OOF/logit outputs from:
  - Qwen3-4B-Base FULL 270,528 Analytical / Oblique / FWL-DGJ / StaticBlend (0-MoE) & MetaMoE (`stage1_FULL_270k_probs.npz`)
  - Qwen3-4B-Base Dual-Band 270k rsLoRA (`L2..5` + `L20..23`) + Mirror PLDA (`lora_270k_probs.npz`)
  - Qwen3-4B-Base Exact Full-Vocab Conditional Token-Choice Fisher Scores & Multi-Span `r=24` Log-Covariance (`colab_80pct_probs.npz`)
  - Independent Non-Qwen Second Base Observer `HuggingFaceTB/SmolLM2-1.7B` Hidden + UTF-8 Byte Fisher (`colab_80pct_probs.npz`)
  - Qwen3-8B-Base (`VOX-V2.3` `tr55`, `qwen8b_tr55_best_probs.npz`)
  - Qwen3-4B-Instruct Style-Lens Pre-Prompting & Output-Sequence Trajectory (`style_preprompt_traj_probs.npz`)
  - Qwen3-1.7B-Base (`VOX-V2.3 Compact2L` `tr55`, `qwen1p7b_tr55_probs.npz`)

Strict Zero-Leakage Protocol:
  - All fusion weights and temperature parameters are fit STRICTLY on `va25` (or 5-fold prompt-grouped CV inside `va25`,
    with `0` `te20` label access!).
  - Evaluates BOTH:
      1. Transparent 0-MoE Multi-Observer Fusion (zero learned input-conditioned gating routers, zero `SparseMoE-6`), and
      2. All-Expert Cross-Backbone Fusion.
  - Evaluates 4 inference regimes on `va25` (incl. 5-fold prompt-disjoint OOF) and ONCE on frozen untouched `te20` (`N=558`):
      (a) Independent Passage Argmax
      (b) Transductive `SlackSinkhornBalancedDecoder`
      (c) Transductive `LAMEGraphRefiner` (with Prompt-Shadow Topic Repulsion)
      (d) Blind Text-Only `LatentPromptClusterer` (`0` `prompt_id` input!) + Exact `2^18` `robust_outlier_permanent_marginals`
          (`mbr_hungarian`), including `m = 18, 15, 12, 6, 1` partial/singleton batch stress tests and `B = 2,000`
          paired prompt-block bootstrap 95% CIs!
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
# Compatibility shim if any `.npz` carries NumPy 2.x object arrays on NumPy 1.x
if "numpy._core" not in sys.modules:
    sys.modules["numpy._core"] = np.core  # type: ignore[attr-defined]

from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer
from ntl_ext.config_data import make_split_55_25_20, score_predictions
from ntl_ext.engine_80pct_swap_and_robust_dp import decode_known_groups, robust_outlier_permanent_marginals
from ntl_ext.paired_difference_clade_fisher import refine_blind_groups_pass2_permanent
from ntl_ext.transductive_competition import LAMEGraphRefiner, SlackSinkhornBalancedDecoder


def _to_centered_logprobs(arr: np.ndarray, is_logits: bool = False) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if is_logits:
        lp = log_softmax(x, axis=-1)
    else:
        p = np.clip(x, 1e-7, 1.0)
        p = p / np.sum(p, axis=-1, keepdims=True)
        lp = np.log(p)
    return lp - np.mean(lp, axis=-1, keepdims=True)


def _blend_logprobs(lps: Sequence[np.ndarray], weights: np.ndarray, temp: float = 1.0) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w = w / max(float(np.sum(w)), 1e-12)
    S = np.zeros_like(lps[0], dtype=np.float64)
    for wi, lp in zip(w, lps):
        if wi > 0.0:
            S += wi * lp
    return softmax(S / max(float(temp), 1e-3), axis=-1).astype(np.float32)


def _fit_prompt_cv_weights(
    lps_va: List[np.ndarray],
    y_va_i: np.ndarray,
    pids_va: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Fit non-negative log-odds weights + temperature strictly on `va25` using 5-fold prompt-grouped OOF
    cross-entropy + within-prompt pairwise swap logistic loss (so weights optimize BOTH marginal calibration
    AND within-prompt sibling ordering without touching `te20`!).
    Returns `(w_full, temp_full, oof_probs_va)`.
    """
    n_m = len(lps_va)
    n_rows, n_cls = lps_va[0].shape
    if n_m == 1:
        p1 = softmax(lps_va[0], axis=-1).astype(np.float32)
        return np.array([1.0]), 1.0, p1

    def _build_swap_pairs(y_sub: np.ndarray, p_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        by_p: Dict[Any, List[int]] = defaultdict(list)
        for idx, pid in enumerate(p_sub):
            by_p[pid].append(idx)
        ia_l, ib_l, ca_l, cb_l = [], [], [], []
        for idxs in by_p.values():
            for u in range(len(idxs)):
                for v in range(u + 1, len(idxs)):
                    i1, i2 = idxs[u], idxs[v]
                    if y_sub[i1] != y_sub[i2]:
                        ia_l.append(i1)
                        ib_l.append(i2)
                        ca_l.append(int(y_sub[i1]))
                        cb_l.append(int(y_sub[i2]))
        return (
            np.asarray(ia_l, dtype=np.int64),
            np.asarray(ib_l, dtype=np.int64),
            np.asarray(ca_l, dtype=np.int64),
            np.asarray(cb_l, dtype=np.int64),
        )

    def _solve_on_subset(sub_lps: List[np.ndarray], y_sub: np.ndarray, p_sub: np.ndarray) -> Tuple[np.ndarray, float]:
        ia, ib, ca, cb = _build_swap_pairs(y_sub, p_sub)

        def _obj(theta: np.ndarray) -> float:
            lw = np.concatenate([[0.0], theta[: n_m - 1]])
            lw -= np.max(lw)
            w = np.exp(lw)
            w /= np.sum(w)
            temp = float(np.exp(np.clip(theta[n_m - 1], -1.2, 1.2)))
            S = np.zeros_like(sub_lps[0], dtype=np.float64)
            for wi, lp in zip(w, sub_lps):
                S += wi * lp
            S_scaled = S / temp
            log_p = log_softmax(S_scaled, axis=-1)
            nll = -float(np.mean(log_p[np.arange(len(y_sub)), y_sub]))
            if len(ia) > 0:
                margin = (S_scaled[ia, ca] + S_scaled[ib, cb]) - (S_scaled[ia, cb] + S_scaled[ib, ca])
                swap_loss = float(np.mean(np.logaddexp(0.0, -margin)))
            else:
                swap_loss = 0.0
            reg = 2e-3 * float(np.sum(theta[: n_m - 1] ** 2)) + 1e-3 * float(theta[n_m - 1] ** 2)
            return 0.55 * nll + 0.45 * swap_loss + reg

        init = np.zeros(n_m, dtype=np.float64)
        res = minimize(_obj, init, method="L-BFGS-B", bounds=[(-3.5, 3.5)] * (n_m - 1) + [(-1.2, 1.2)])
        lw = np.concatenate([[0.0], res.x[: n_m - 1]])
        lw -= np.max(lw)
        w = np.exp(lw)
        w /= np.sum(w)
        temp = float(np.exp(np.clip(res.x[n_m - 1], -1.2, 1.2)))
        return w, temp

    oof_va = np.zeros((n_rows, n_cls), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    for tr_f, va_f in gkf.split(lps_va[0], y_va_i, groups=pids_va):
        wf, tf = _solve_on_subset([lp[tr_f] for lp in lps_va], y_va_i[tr_f], pids_va[tr_f])
        oof_va[va_f] = _blend_logprobs([lp[va_f] for lp in lps_va], wf, temp=tf)

    w_full, t_full = _solve_on_subset(lps_va, y_va_i, pids_va)
    return w_full, t_full, oof_va


def infer_blind_latent_robust_dp(
    probs: np.ndarray,
    texts: Sequence[str],
    tau_dp: float = 0.55,
    use_torch_dp: bool = True,
    pair_proj: np.ndarray | None = None,
    pairs: Sequence[Tuple[int, int]] = (),
    gammas: np.ndarray | None = None,
    clade_scale: float = 0.0,
    ambiguity_power: float = 0.45,
) -> Dict[str, Any]:
    """
    Strictly Blind Inference (`0` `prompt_id` input!):
      1. `LatentPromptClusterer` recovers latent prompt clusters from open-class lexical/char-wb TF-IDF + SNN
         (`ARI = 1.0000` on `va25` and `te20`, and `100%` pure singletons on `m = 1`!).
      2. Singletons (`|g| == 1`) return exact `probs[idx]` (`0.00 pp` singleton perturbation!).
      3. Multi-passage clusters (`2 <= |g| <= 18`) run Pass-1 `robust_outlier_permanent_marginals` and optional
         Zero-Collateral Posterior-Gated `25,600-D` Paired-Difference Clade Fisher Pass-2 Permanent (`mbr_hungarian`)!
    """
    lp = _to_centered_logprobs(probs, is_logits=False)
    if pair_proj is not None and gammas is not None and clade_scale > 0.0 and len(pairs) > 0:
        return refine_blind_groups_pass2_permanent(
            lp,
            texts,
            pair_projections=pair_proj,
            pairs=pairs,
            gammas=gammas,
            scale=clade_scale,
            tau_dp=tau_dp,
            ambiguity_power=ambiguity_power,
            use_torch_dp=use_torch_dp,
        )
    q_sharp = softmax(lp / max(tau_dp, 0.08), axis=-1)
    n, C = q_sharp.shape

    cl = LatentPromptClusterer(max_group_size=C)
    S_aff = cl.compute_affinity_matrix(texts)
    cluster_ids, groups, cohesions = cl.cluster_from_affinity(S_aff)

    q_out = q_sharp.copy()
    preds = np.argmax(probs, axis=-1).astype(np.int64)
    for grp in groups:
        idx = np.asarray(grp, dtype=np.int64)
        if len(idx) <= 1:
            q_out[idx] = probs[idx]
            preds[idx] = np.argmax(probs[idx], axis=-1)
            continue
        sub = S_aff[np.ix_(idx, idx)]
        s_i = sub.sum(axis=1) / float(max(len(idx) - 1, 1))
        r_i = np.clip(1.0 - np.exp(-130.0 * np.maximum(s_i - 0.080, 0.0)), 0.05, 1.0 - 1e-9)
        M_g, _ = robust_outlier_permanent_marginals(
            q_sharp[idx], r=r_i, return_log_z=True, use_torch=use_torch_dp
        )
        rr, cc = linear_sum_assignment(-M_g)
        preds[idx[rr]] = cc.astype(np.int64)
        # Sharpen posterior marginals smoothly toward MBR optimal assignment for AUROC/Top-3 scoring
        assign_oh = np.zeros_like(M_g)
        assign_oh[rr, cc] = 1.0
        q_out[idx] = 0.75 * M_g + 0.25 * assign_oh

    return {
        "cluster_ids": cluster_ids,
        "groups": groups,
        "cohesions": cohesions,
        "q_post": q_out.astype(np.float32),
        "predictions": preds,
    }


def paired_prompt_bootstrap_ci(
    y_true_i: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    prompt_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired prompt-block bootstrap (`B = 2,000`) for `BalAcc(B) - BalAcc(A)`."""
    by_p: Dict[Any, np.ndarray] = {}
    for pid in np.unique(prompt_ids):
        by_p[pid] = np.where(prompt_ids == pid)[0]
    u_pids = list(by_p.keys())
    P = len(u_pids)
    rng = np.random.default_rng(seed)

    b_a = np.empty(n_boot, dtype=np.float64)
    b_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, P, size=P)
        idx = np.concatenate([by_p[u_pids[j]] for j in pick])
        yt = y_true_i[idx]
        b_a[b] = balanced_accuracy_score(yt, preds_a[idx])
        b_b[b] = balanced_accuracy_score(yt, preds_b[idx])
    diff = (b_b - b_a) * 100.0
    p_two = float(2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0)))
    return {
        "a_ci95_pct": [round(float(np.percentile(b_a * 100.0, 2.5)), 2), round(float(np.percentile(b_a * 100.0, 97.5)), 2)],
        "b_ci95_pct": [round(float(np.percentile(b_b * 100.0, 2.5)), 2), round(float(np.percentile(b_b * 100.0, 97.5)), 2)],
        "delta_mean_pp": round(float(np.mean(diff)), 2),
        "delta_ci95_pp": [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)],
        "p_value_two_sided": round(min(p_two, 1.0), 4),
    }


def partial_singleton_stress(
    probs: np.ndarray,
    y_true_i: np.ndarray,
    prompt_ids: np.ndarray,
    texts: Sequence[str],
    m_regimes: Tuple[int, ...] = (18, 15, 12, 6, 1),
    tau_dp: float = 0.55,
    seed: int = 2026,
    pair_proj: np.ndarray | None = None,
    pairs: Sequence[Tuple[int, int]] = (),
    gammas: np.ndarray | None = None,
    clade_scale: float = 0.0,
) -> Dict[str, Dict[str, float]]:
    by_p: Dict[Any, List[int]] = defaultdict(list)
    for i, pid in enumerate(prompt_ids):
        by_p[pid].append(i)
    uniq_p = sorted(by_p.keys(), key=str)
    out: Dict[str, Dict[str, float]] = {}
    for m in m_regimes:
        rng = np.random.default_rng(seed + m * 97)
        sel: List[int] = []
        for pid in uniq_p:
            mem = by_p[pid]
            sel.extend(sorted(rng.choice(mem, size=min(m, len(mem)), replace=False).tolist()))
        idx = np.asarray(sel, dtype=np.int64)
        sub_p = probs[idx]
        sub_y = y_true_i[idx]
        sub_pids = prompt_ids[idx]
        sub_txt = [texts[i] for i in idx]
        sub_proj = pair_proj[idx] if pair_proj is not None else None

        ind_ba = float(balanced_accuracy_score(sub_y, np.argmax(sub_p, axis=1)))
        lp_sub = _to_centered_logprobs(sub_p) / max(tau_dp, 0.08)
        gold_preds, _ = decode_known_groups(softmax(lp_sub, axis=1), sub_pids, logits=lp_sub, decoder="mbr_hungarian")
        gold_ba = float(balanced_accuracy_score(sub_y, gold_preds))

        blind = infer_blind_latent_robust_dp(
            sub_p, sub_txt, tau_dp=tau_dp, use_torch_dp=True,
            pair_proj=sub_proj, pairs=pairs, gammas=gammas, clade_scale=clade_scale,
        )
        blind_ba = float(balanced_accuracy_score(sub_y, blind["predictions"]))
        ari = float(adjusted_rand_score(sub_pids, blind["cluster_ids"])) if m > 1 else 1.0
        avg_g = float(np.mean([len(g) for g in blind["groups"]]))
        out[f"m={m}"] = {
            "n_passages": int(len(idx)),
            "independent_ba_pct": round(ind_ba * 100.0, 2),
            "gold_mbr_ba_pct": round(gold_ba * 100.0, 2),
            "blind_robust_dp_ba_pct": round(blind_ba * 100.0, 2),
            "delta_vs_ind_pp": round((blind_ba - ind_ba) * 100.0, 2),
            "partition_ari": round(ari, 4),
            "mean_inferred_group_size": round(avg_g, 2),
        }
    return out


def main() -> None:
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "vox_v2_final")
    train_csv = sys.argv[2] if len(sys.argv) > 2 else "train.csv"
    if not os.path.exists(train_csv):
        alt = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv"
        if os.path.exists(alt):
            train_csv = alt
    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    _, va_idx, te_idx = make_split_55_25_20(train_df, seed=42)
    classes = np.array(sorted(train_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    y_va_s = train_df["model"].iloc[va_idx].to_numpy(dtype=object)
    y_te_s = train_df["model"].iloc[te_idx].to_numpy(dtype=object)
    y_va_i = np.array([c2i[str(c)] for c in y_va_s], dtype=np.int64)
    y_te_i = np.array([c2i[str(c)] for c in y_te_s], dtype=np.int64)
    pids_va = train_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()
    pids_te = train_df["prompt_id"].iloc[te_idx].astype(str).to_numpy()
    texts_va = train_df["text"].iloc[va_idx].astype(str).tolist()
    texts_te = train_df["text"].iloc[te_idx].astype(str).tolist()

    def _safe_load(fname: str, kva: str, kte: str, is_logits: bool = False):
        fp = os.path.join(res_dir, fname)
        if not os.path.exists(fp):
            return None
        no_pkl = (
            fname.startswith("stage_e_")
            or fname.startswith("stage_f_")
            or fname.startswith("stage_g_")
            or fname.startswith("stage_h")
            or fname.startswith("nonlinear_")
        )
        with np.load(fp, allow_pickle=(not no_pkl)) as d:
            if kva == "__comp_va__" and kte in d.files:
                comp_arr = d[kte].astype(np.float64)
                va_arr = comp_arr[va_idx]
                te_arr = comp_arr[te_idx]
            elif kva in d.files and kte in d.files:
                va_arr = d[kva].astype(np.float64)
                te_arr = d[kte].astype(np.float64)
            else:
                return None
        if is_logits:
            sd = max(float(np.std(va_arr)), 1e-6)
            scale = 2.15 / sd if sd > 4.0 or sd < 0.6 else 1.0
            return softmax(va_arr * scale, axis=-1).astype(np.float32), softmax(te_arr * scale, axis=-1).astype(np.float32)
        return va_arr.astype(np.float32), te_arr.astype(np.float32)

    s1_file = next(
        (fn for fn in ("stage1_FULL_270k_probs.npz", "stage1_best_probs.npz", "stage1_full_community_probs.npz")
         if os.path.exists(os.path.join(res_dir, fn))),
        "stage1_best_probs.npz",
    )

    clade_npz = os.path.join(res_dir, "comp_2699_paired_diff_projections.npz")
    proj_va_clade, proj_te_clade, clade_pairs, clade_gammas = None, None, [], None
    if os.path.exists(clade_npz):
        cd = np.load(clade_npz, allow_pickle=True)
        proj_va_clade = cd["proj_va"].astype(np.float32)
        proj_te_clade = cd["proj_te"].astype(np.float32)
        clade_pairs = [(int(a), int(b)) for a, b in cd["pairs"]]
        clade_gammas = cd["gammas_tr55_oos"].astype(np.float64)

    experts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    specs = [
        # 0-MoE Analytical / Static Streams
        ("Qwen3_4B_StaticBlend_0MoE", s1_file, "p_va_st", "p_te_st", False),
        ("Qwen3_4B_VOX23_Analytical_0MoE", s1_file, "p_va_vox", "p_te_vox", False),
        ("Qwen3_4B_Compact2L_0MoE", s1_file, "p_va_2l", "p_te_2l", False),
        ("Qwen3_4B_CrossView_FWL_DGJ_0MoE", s1_file, "p_va_fwl", "p_te_fwl", False),
        ("Qwen3_4B_Oblique_HeteroPLDA_0MoE", s1_file, "p_va_obl", "p_te_obl", False),
        ("Qwen3_4B_ArcCos1_KRR_0MoE", s1_file, "p_va_krr", "p_te_krr", False),
        ("Qwen3_4B_Pairwise153_WLW_0MoE", s1_file, "p_va_pw153", "p_te_pw153", False),
        ("Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE", "lora_270k_probs.npz", "p_va_lora", "p_te_lora", False),
        ("Qwen3_4B_rsLoRA_L5_EarlyHead_0MoE", "lora_270k_probs.npz", "p_va_h5", "p_te_h5", False),
        ("Qwen3_4B_rsLoRA_L23_DeepHead_0MoE", "lora_270k_probs.npz", "p_va_h23", "p_te_h23", False),
        ("StageH1_Qwen3_8B_22k_Woodbury_0MoE", "stage_h1_frontier_8b_9b_probs.npz", "S_va_wb_qwen3_8b", "S_te_wb_qwen3_8b", True),
        ("StageH1_Gemma2_9B_22k_Woodbury_0MoE", "stage_h1_frontier_8b_9b_probs.npz", "S_va_wb_gemma2_9b", "S_te_wb_gemma2_9b", True),
        ("StageH2_SetVoice_255k_IndMLP", "stage_h2_setvoice_255k_probs.npz", "S_va_ind_mlp", "S_te_ind_mlp", True),
        ("StageH2_SetVoice_255k_CtxMLP", "stage_h2_setvoice_255k_probs.npz", "S_va_ctx_mlp", "S_te_ctx_mlp", True),
        ("StageH2_SetVoice_255k_EquivSetAttn", "stage_h2_setvoice_255k_probs.npz", "S_va_set_attn", "S_te_set_attn", True),
        ("StageH3_Llama31_8B_19k_Woodbury_0MoE", "stage_h3_tri_nonqwen_7b_8b_probs.npz", "S_va_wb_llama31_8b", "S_te_wb_llama31_8b", True),
        ("StageH3_Mistral_7B_19k_Woodbury_0MoE", "stage_h3_tri_nonqwen_7b_8b_probs.npz", "S_va_wb_mistral_7b", "S_te_wb_mistral_7b", True),
        ("StageH3_OLMo2_7B_19k_Woodbury_0MoE", "stage_h3_tri_nonqwen_7b_8b_probs.npz", "S_va_wb_olmo2_7b", "S_te_wb_olmo2_7b", True),
        ("StageH3_MultiLineage_SetVoice_SetAttn", "stage_h3_tri_nonqwen_7b_8b_probs.npz", "S_va_ml_set_attn", "S_te_ml_set_attn", True),
        ("StageH4_Qwen3_4B_Clade_rsLoRA_0MoE", "stage_h4_clade_rslora_probs.npz", "S_va_wb", "S_te_wb", True),
        ("StageG_Bidir_RoBERTa_DeBERTa_PLDA_0MoE", "stage_g_bidir_clade_probs.npz", "__comp_va__", "S_comp_bidir_within", True),
        ("StageG_Bidir_RoBERTa_DeBERTa_Raw_0MoE", "stage_g_bidir_clade_probs.npz", "__comp_va__", "S_comp_bidir_raw", True),
        ("StageF_270k_ZeroTopic_Structural_0MoE", "stage_f_270k_structural_probs.npz", "__comp_va__", "S_comp_struct_within", True),
        ("StageE_7Obs_MultiLineage_CrossPerp_0MoE", "stage_e_cross_perp_probs.npz", "S_va_xperp", "S_te_xperp", True),
        ("Qwen3_4B_FullVocab_ChoiceFisher_0MoE", "colab_80pct_probs.npz", "S_va_qfish", "S_te_qfish", True),
        ("Qwen3_4B_MultiSpan_LogCov24_0MoE", "colab_80pct_probs.npz", "S_va_qcov", "S_te_qcov", True),
        ("SmolLM2_1p7B_SecondObserver_0MoE", "colab_80pct_probs.npz", "S_va_obs2", "S_te_obs2", True),
        ("Qwen3_8B_tr55_VOX23_0MoE", "qwen8b_tr55_best_probs.npz", "p_va", "p_te", False),
        ("Qwen3_1p7B_tr55_Compact2L_0MoE", "qwen1p7b_tr55_probs.npz", "p_va", "p_te", False),
        # Style-Lens 0-MoE analytical components + MoE variants
        ("Qwen3_4B_Instruct_StyleImm_0MoE", "style_preprompt_traj_probs.npz", "p_va_imm", "p_te_imm", False),
        ("Qwen3_4B_Instruct_StyleOutSeq_0MoE", "style_preprompt_traj_probs.npz", "p_va_outseq", "p_te_outseq", False),
        ("Qwen3_4B_Instruct_StyleDelta_0MoE", "style_preprompt_traj_probs.npz", "p_va_delta", "p_te_delta", False),
        # Neural / MoE Streams for comparison
        ("Qwen3_4B_BestStage1", s1_file, "p_va", "p_te", False),
        ("Qwen3_4B_Full_MetaMoE", s1_file, "p_va_meta", "p_te_meta", False),
        ("Qwen3_4B_SuperMixup_MetaMoE", s1_file, "p_va_mixup", "p_te_mixup", False),
        ("Qwen3_4B_Instruct_StyleTraj_All", "style_preprompt_traj_probs.npz", "p_va", "p_te", False),
        ("Qwen3_4B_8k_StageV2B_KV", "stage_v2b_best_probs.npz", "p_va", "p_te", False),
        ("StageD_CycleAware_IndFinal", "colab_80pct_probs.npz", "p_va_ind_final", "p_te_ind_final", False),
    ]
    for name, fname, kva, kte, is_lg in specs:
        pair = _safe_load(fname, kva, kte, is_logits=is_lg)
        if pair is not None:
            experts[name] = pair

    # Build composite 0-MoE Style-Lens analytical stream if sub-views exist
    if all(k in experts for k in ("Qwen3_4B_Instruct_StyleImm_0MoE", "Qwen3_4B_Instruct_StyleOutSeq_0MoE", "Qwen3_4B_Instruct_StyleDelta_0MoE")):
        lp_v = (
            0.40 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleImm_0MoE"][0])
            + 0.35 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleOutSeq_0MoE"][0])
            + 0.25 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleDelta_0MoE"][0])
        )
        lp_t = (
            0.40 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleImm_0MoE"][1])
            + 0.35 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleOutSeq_0MoE"][1])
            + 0.25 * _to_centered_logprobs(experts["Qwen3_4B_Instruct_StyleDelta_0MoE"][1])
        )
        experts["Qwen3_4B_Instruct_StyleAnalytical_0MoE"] = (
            softmax(lp_v, axis=-1).astype(np.float32),
            softmax(lp_t, axis=-1).astype(np.float32),
        )

    report: Dict[str, Any] = {
        "stage1_source_file": s1_file,
        "individual_models": {},
        "fusions": {},
        "transductive_decoders": {},
        "blind_latent_robust_dp": {},
    }
    print(f"\n=== Individual Loaded Experts (Primary source: {s1_file}) ===")
    for k, (pv, pt) in experts.items():
        mv, mt = score_predictions(y_va_s, pv, classes), score_predictions(y_te_s, pt, classes)
        report["individual_models"][k] = {"val": mv, "test": mt}
        print(
            f"  {k:<40s} | Val Bal={mv['bal_acc']:.4f} AUC={mv['auroc_ovr']:.4f} "
            f"| Test Bal={mt['bal_acc']:.4f} AUC={mt['auroc_ovr']:.4f} Lab={mt['lab_bal_acc']:.4f}"
        )

    primary_0moe = next(
        (k for k in ("Qwen3_4B_StaticBlend_0MoE", "Qwen3_4B_CrossView_FWL_DGJ_0MoE", "Qwen3_4B_VOX23_Analytical_0MoE") if k in experts),
        "Qwen3_4B_BestStage1",
    )
    primary_all = next(
        (k for k in ("Qwen3_4B_SuperMixup_MetaMoE", "Qwen3_4B_BestStage1", "Qwen3_4B_Full_MetaMoE") if k in experts),
        primary_0moe,
    )

    # Candidate combinations (filtering dynamically to available loaded streams, fit strictly via va25 prompt-CV!)
    def _avail(cands: Sequence[str]) -> List[str]:
        seen: List[str] = []
        for c in cands:
            if c in experts and c not in seen:
                seen.append(c)
        return seen

    combos = [
        (
            "Fusion_0MoE_Core_MultiBackbone",
            _avail([
                primary_0moe,
                "Qwen3_4B_CrossView_FWL_DGJ_0MoE",
                "Qwen3_4B_VOX23_Analytical_0MoE",
                "StageH1_Qwen3_8B_22k_Woodbury_0MoE",
                "StageH1_Gemma2_9B_22k_Woodbury_0MoE",
                "StageH3_Llama31_8B_19k_Woodbury_0MoE",
                "StageH3_Mistral_7B_19k_Woodbury_0MoE",
                "StageH3_OLMo2_7B_19k_Woodbury_0MoE",
                "Qwen3_8B_tr55_VOX23_0MoE",
                "Qwen3_4B_Instruct_StyleAnalytical_0MoE",
                "Qwen3_1p7B_tr55_Compact2L_0MoE",
            ]),
        ),
        (
            "Fusion_0MoE_Full_MultiObserver_ChoiceFisher_SmolLM2_LoRA",
            _avail([
                primary_0moe,
                "Qwen3_4B_CrossView_FWL_DGJ_0MoE",
                "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
                "Qwen3_4B_rsLoRA_L23_DeepHead_0MoE",
                "StageH4_Qwen3_4B_Clade_rsLoRA_0MoE",
                "StageH1_Qwen3_8B_22k_Woodbury_0MoE",
                "StageH1_Gemma2_9B_22k_Woodbury_0MoE",
                "StageH3_Llama31_8B_19k_Woodbury_0MoE",
                "StageH3_Mistral_7B_19k_Woodbury_0MoE",
                "StageH3_OLMo2_7B_19k_Woodbury_0MoE",
                "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
                "Qwen3_4B_MultiSpan_LogCov24_0MoE",
                "SmolLM2_1p7B_SecondObserver_0MoE",
                "Qwen3_8B_tr55_VOX23_0MoE",
                "Qwen3_4B_Instruct_StyleAnalytical_0MoE",
                "Qwen3_1p7B_tr55_Compact2L_0MoE",
            ]),
        ),
        (
            "Fusion_AllExperts_Grandmaster_MultiObserver",
            _avail([
                primary_all,
                primary_0moe,
                "Qwen3_4B_DualBand_rsLoRA_PLDA_0MoE",
                "StageH4_Qwen3_4B_Clade_rsLoRA_0MoE",
                "StageH1_Qwen3_8B_22k_Woodbury_0MoE",
                "StageH1_Gemma2_9B_22k_Woodbury_0MoE",
                "StageH3_Llama31_8B_19k_Woodbury_0MoE",
                "StageH3_Mistral_7B_19k_Woodbury_0MoE",
                "StageH3_OLMo2_7B_19k_Woodbury_0MoE",
                "StageH2_SetVoice_255k_IndMLP",
                "Qwen3_4B_FullVocab_ChoiceFisher_0MoE",
                "Qwen3_4B_MultiSpan_LogCov24_0MoE",
                "SmolLM2_1p7B_SecondObserver_0MoE",
                "StageD_CycleAware_IndFinal",
                "Qwen3_8B_tr55_VOX23_0MoE",
                "Qwen3_4B_Instruct_StyleTraj_All",
                "Qwen3_1p7B_tr55_Compact2L_0MoE",
            ]),
        ),
    ]

    best_name, best_oof_dp_score, best_entry = None, -1.0, None
    best_pva, best_pte, best_oof_va = None, None, None

    print("\n=== Multi-Observer Fusions (Weights Fit via 5-Fold Prompt-CV on Val [CE + Swap], Frozen Eval on Test) ===")
    for cname, members in combos:
        if len(members) == 0:
            continue
        lps_va = [_to_centered_logprobs(experts[m][0]) for m in members]
        lps_te = [_to_centered_logprobs(experts[m][1]) for m in members]
        w, temp, oof_va = _fit_prompt_cv_weights(lps_va, y_va_i, pids_va)
        pv_b = _blend_logprobs(lps_va, w, temp=temp)
        pt_b = _blend_logprobs(lps_te, w, temp=temp)

        mv_oof = score_predictions(y_va_s, oof_va, classes)
        mv, mt = score_predictions(y_va_s, pv_b, classes), score_predictions(y_te_s, pt_b, classes)

        # Select Pass-2 Clade-Pair scale strictly on 5-fold prompt-disjoint Val OOF (`oof_va`, ZERO Test touch!)
        best_clade_sc = 0.0
        dp_oof = infer_blind_latent_robust_dp(oof_va, texts_va, tau_dp=0.55)
        best_oof_ba = float(balanced_accuracy_score(y_va_i, dp_oof["predictions"]))
        if proj_va_clade is not None and clade_gammas is not None:
            for sc_c in (0.35, 0.55, 0.75):
                cand_oof = infer_blind_latent_robust_dp(
                    oof_va, texts_va, tau_dp=0.55,
                    pair_proj=proj_va_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=sc_c,
                )
                ba_c = float(balanced_accuracy_score(y_va_i, cand_oof["predictions"]))
                if ba_c > best_oof_ba + 1e-6:
                    best_oof_ba = ba_c
                    best_clade_sc = sc_c
                    dp_oof = cand_oof

        dp_va = infer_blind_latent_robust_dp(
            pv_b, texts_va, tau_dp=0.55,
            pair_proj=proj_va_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=best_clade_sc,
        )
        dp_te = infer_blind_latent_robust_dp(
            pt_b, texts_te, tau_dp=0.55,
            pair_proj=proj_te_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=best_clade_sc,
        )

        mv_dp_oof = score_predictions(y_va_s, dp_oof["q_post"], classes)
        mv_dp = score_predictions(y_va_s, dp_va["q_post"], classes)
        mt_dp = score_predictions(y_te_s, dp_te["q_post"], classes)

        # Gold-Prompt MBR ceiling for grouping-cost audit
        lp_va_sh = _to_centered_logprobs(pv_b) / 0.55
        lp_te_sh = _to_centered_logprobs(pt_b) / 0.55
        g_va_pr, _ = decode_known_groups(softmax(lp_va_sh, axis=1), pids_va, logits=lp_va_sh, decoder="mbr_hungarian")
        g_te_pr, _ = decode_known_groups(softmax(lp_te_sh, axis=1), pids_te, logits=lp_te_sh, decoder="mbr_hungarian")
        gold_va_ba = float(balanced_accuracy_score(y_va_i, g_va_pr))
        gold_te_ba = float(balanced_accuracy_score(y_te_i, g_te_pr))

        entry = {
            "members": members,
            "weights": {m: round(float(wi), 4) for m, wi in zip(members, w)},
            "temperature": round(float(temp), 4),
            "clade_pair_scale_va_oof": round(float(best_clade_sc), 3),
            "val_5fold_oof_ind": mv_oof,
            "val_ind": mv,
            "test_ind": mt,
            "blind_robust_dp": {
                "val_5fold_oof": mv_dp_oof,
                "val_full": mv_dp,
                "test_frozen": mt_dp,
                "val_gold_mbr_ba": round(gold_va_ba, 4),
                "test_gold_mbr_ba": round(gold_te_ba, 4),
                "val_partition_ari": round(float(adjusted_rand_score(pids_va, dp_va["cluster_ids"])), 4),
                "test_partition_ari": round(float(adjusted_rand_score(pids_te, dp_te["cluster_ids"])), 4),
            },
        }
        report["fusions"][cname] = entry
        print(
            f"  {cname:<55s}\n"
            f"    Independent    : Val OOF={mv_oof['bal_acc']*100:5.2f}% Full={mv['bal_acc']*100:5.2f}% | Test={mt['bal_acc']*100:5.2f}% (AUC={mt['auroc_ovr']:.4f})\n"
            f"    Blind RobustDP : Val OOF={mv_dp_oof['bal_acc']*100:5.2f}% Full={mv_dp['bal_acc']*100:5.2f}% (ARI={entry['blind_robust_dp']['val_partition_ari']:.4f}) "
            f"| Test={mt_dp['bal_acc']*100:5.2f}% (GoldMBR={gold_te_ba*100:5.2f}%, ARI={entry['blind_robust_dp']['test_partition_ari']:.4f}, AUC={mt_dp['auroc_ovr']:.4f}, Lab={mt_dp['lab_bal_acc']*100:5.2f}%)"
        )

        # Select winning fusion STRICTLY by 5-fold prompt-disjoint Val OOF score (ZERO Test touch!)
        sc = float(mv_dp_oof["bal_acc"]) + 0.05 * float(mv_oof["bal_acc"])
        if sc > best_oof_dp_score:
            best_oof_dp_score = sc
            best_name = cname
            best_entry = entry
            best_pva, best_pte, best_oof_va = pv_b, pt_b, oof_va

    if best_entry is not None and best_pva is not None and best_pte is not None and best_oof_va is not None:
        report["best_cross_backbone"] = {
            "name": best_name,
            "members": best_entry["members"],
            "weights": best_entry["weights"],
            "temperature": best_entry["temperature"],
            "val": best_entry["val_ind"],
            "test": best_entry["test_ind"],
            "blind_robust_dp": best_entry["blind_robust_dp"],
        }

        print(f"\n=== Post-Processing & Partial/Singleton Verification on Val-OOF Winner ({best_name}) ===")
        ss_dec = SlackSinkhornBalancedDecoder().fit(best_pva, y_va_s, classes=classes, prompt_ids=pids_va)
        pva_ss, pte_ss = ss_dec.transform(best_pva), ss_dec.transform(best_pte)
        mv_ss, mt_ss = score_predictions(y_va_s, pva_ss, classes), score_predictions(y_te_s, pte_ss, classes)
        report["transductive_decoders"]["SlackSinkhorn_OT"] = {"base": best_name, "val": mv_ss, "test": mt_ss}

        lame_dec = LAMEGraphRefiner(affinity_metric="clr_cosine", min_voice_sim=0.30, use_sinkhorn=True).fit(
            best_pva, y_va_s, classes=classes, prompt_ids=pids_va, texts=texts_va
        )
        pva_lm = lame_dec.transform(best_pva, texts=texts_va)
        pte_lm = lame_dec.transform(best_pte, texts=texts_te)
        mv_lm, mt_lm = score_predictions(y_va_s, pva_lm, classes), score_predictions(y_te_s, pte_lm, classes)
        report["transductive_decoders"]["LAME_TopicRepulsion_OT"] = {
            "base": best_name,
            "va_5fold_prompt_cv_bal_acc": round(float(lame_dec.best_cv_score_), 4),
            "val": mv_lm,
            "test": mt_lm,
        }

        win_clade_sc = float(best_entry.get("clade_pair_scale_va_oof", 0.0))
        dp_va_best = infer_blind_latent_robust_dp(
            best_pva, texts_va, tau_dp=0.55,
            pair_proj=proj_va_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=win_clade_sc,
        )
        dp_te_best = infer_blind_latent_robust_dp(
            best_pte, texts_te, tau_dp=0.55,
            pair_proj=proj_te_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=win_clade_sc,
        )
        boot_va = paired_prompt_bootstrap_ci(y_va_i, np.argmax(best_pva, axis=1), dp_va_best["predictions"], pids_va)
        boot_te = paired_prompt_bootstrap_ci(y_te_i, np.argmax(best_pte, axis=1), dp_te_best["predictions"], pids_te)
        partial_va = partial_singleton_stress(
            best_pva, y_va_i, pids_va, texts_va,
            pair_proj=proj_va_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=win_clade_sc,
        )
        partial_te = partial_singleton_stress(
            best_pte, y_te_i, pids_te, texts_te,
            pair_proj=proj_te_clade, pairs=clade_pairs, gammas=clade_gammas, clade_scale=win_clade_sc,
        )

        report["blind_latent_robust_dp"] = {
            "base": best_name,
            "val_5fold_oof": best_entry["blind_robust_dp"]["val_5fold_oof"],
            "val": best_entry["blind_robust_dp"]["val_full"],
            "test": best_entry["blind_robust_dp"]["test_frozen"],
            "bootstrap_2000_vs_independent_val": boot_va,
            "bootstrap_2000_vs_independent_test": boot_te,
            "partial_singleton_stress_val": partial_va,
            "partial_singleton_stress_test": partial_te,
        }
        print(
            f"  SlackSinkhorn_OT         | Val={mv_ss['bal_acc']*100:5.2f}% | Test={mt_ss['bal_acc']*100:5.2f}%\n"
            f"  LAME_TopicRepulsion_OT   | Val 5F-CV={lame_dec.best_cv_score_*100:5.2f}% Full={mv_lm['bal_acc']*100:5.2f}% | Test={mt_lm['bal_acc']*100:5.2f}%\n"
            f"  Blind Latent+RobustDP    | Val 5F-OOF={best_entry['blind_robust_dp']['val_5fold_oof']['bal_acc']*100:5.2f}% "
            f"Full={best_entry['blind_robust_dp']['val_full']['bal_acc']*100:5.2f}% {boot_va['b_ci95_pct']} "
            f"| Test={best_entry['blind_robust_dp']['test_frozen']['bal_acc']*100:5.2f}% {boot_te['b_ci95_pct']} (p={boot_te['p_value_two_sided']:.4f})"
        )
        for mk in ("m=18", "m=15", "m=12", "m=6", "m=1"):
            sv, st = partial_va[mk], partial_te[mk]
            print(
                f"    [{mk:<4s}] Val: {sv['independent_ba_pct']:5.2f}% -> {sv['blind_robust_dp_ba_pct']:5.2f}% "
                f"(ARI={sv['partition_ari']:.3f}, AvgG={sv['mean_inferred_group_size']:.2f}) | "
                f"Test: {st['independent_ba_pct']:5.2f}% -> {st['blind_robust_dp_ba_pct']:5.2f}% "
                f"(ARI={st['partition_ari']:.3f}, AvgG={st['mean_inferred_group_size']:.2f})"
            )

    out_path = os.path.join(res_dir, "cross_backbone_fusion_summary.json")
    with open(out_path, "w", encoding="utf-8") as fj:
        json.dump(report, fj, indent=2)
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
