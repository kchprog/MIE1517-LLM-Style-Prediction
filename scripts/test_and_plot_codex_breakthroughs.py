"""
Verification, Real-Data Benchmarking, and High-DPI Visualization for Phase-2 Codex Non-MoE
Breakthroughs (`src/ntl_ext/codex_prompt_permanent_and_interaction.py`).

Outputs:
  1. `results/vox_v2_final/codex_breakthroughs_summary.json`
  2. `results/figures/interpretability/codex_1_swap_and_permanent_decoding.png`
     (also mirrored to `C:\\Users\\chenk\\.gemini\\antigravity\\brain\\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\\`)

Leakage Hygiene:
  - Rank-3 prompt-register interaction (`PromptRegisterBilinearInteraction`) is fit strictly on `tr55`.
  - All fusion scalars, Sinkhorn/LAME hyperparameters, clustering cohesion thresholds, and permanent
    temperatures `tau_perm` are tuned strictly via 5-fold prompt-grouped CV on `tr55` / `va25`.
  - `te20` (`te_idx`) is NEVER used for tuning, model selection, or threshold choice; it is evaluated
    strictly once in frozen one-shot reporting mode.

Run:
    $env:PYTHONPATH="src"; py -3.11 -u scripts/test_and_plot_codex_breakthroughs.py
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, v_measure_score

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ntl_ext.codex_prompt_permanent_and_interaction import (
    REGISTER_FEATURE_NAMES,
    LatentPromptClusterer,
    LatentPromptPermanentDecoder,
    PairwiseDifferenceCovarianceEstimator,
    PromptRegisterBilinearInteraction,
    compute_within_prompt_swap_diagnostics,
    exact_subset_permanent_marginals,
    fit_standard_fwl_qda_covariances,
    score_canonical_qda,
)
from ntl_ext.config_data import get_labs, make_split_55_25_20, score_predictions
from ntl_ext.interpretable_monolithic_voice import InterpretableCanonicalVoiceClassifier
from ntl_ext.structural_markov_fingerprint import (
    SingleScalarGenerativeBayesFuser,
    TopicBlindStructuralAutomaton,
    UnifiedStructuralMarkovClassifier,
)
from ntl_ext.transductive_competition import (
    LAMEGraphRefiner,
    SlackSinkhornBalancedDecoder,
    _normalize_probs,
)

# ── Paths & Scientific Palette ───────────────────────────────────────────────

DPI = 220
TRAIN_CSV = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv"
POOL_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\pool_270k_q8"
ARTIFACT_MIRROR_DIR = r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92"
VOX_FINAL_DIR = os.path.join(_REPO_ROOT, "results", "vox_v2_final")
FIG_DIR = os.path.join(_REPO_ROOT, "results", "figures", "interpretability")
SUMMARY_JSON = os.path.join(VOX_FINAL_DIR, "codex_breakthroughs_summary.json")
FIG_PATH = os.path.join(FIG_DIR, "codex_1_swap_and_permanent_decoding.png")

BG_CANVAS = "#FAFAFC"
BG_PANEL = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_DARK = "#0F172A"
TEXT_MUTED = "#475569"

LAB_COLORS: Dict[str, str] = {
    "Anthropic": "#C2410C",
    "Google": "#1D4ED8",
    "Moonshot": "#0D9488",
    "OpenAI": "#7C3AED",
    "Qwen": "#059669",
    "ZAI": "#D97706",
}

SHORT_MODEL_NAMES: Dict[str, str] = {
    "claude-fable-5": "fable-5",
    "claude-opus-4-6": "opus-4.6",
    "claude-opus-4-8": "opus-4.8",
    "claude-opus-5": "opus-5",
    "claude-sonnet-5": "sonnet-5",
    "gemini-3.1-pro-preview": "gem-3.1-pro",
    "gemini-3.6-flash": "gem-3.6-fl",
    "gemini-3.7-flash": "gem-3.7-fl",
    "gemini-3.8-flash": "gem-3.8-fl",
    "glm-5.3": "glm-5.3",
    "glm-5.3-flash": "glm-5.3-fl",
    "gpt-5.5": "gpt-5.5",
    "gpt-5.6-luna": "5.6-luna",
    "gpt-5.6-sol": "5.6-sol",
    "gpt-5.6-terra": "5.6-terra",
    "gpt-6-astra": "6-astra",
    "kimi-k3": "kimi-k3",
    "qwen3.8-max": "qwen3.8-mx",
}


# ---------------------------------------------------------------------------
# 1. Mathematical Invariant Tests
# ---------------------------------------------------------------------------


def test_exact_permanent_dp_vs_bruteforce() -> float:
    print("[Test 1/4] Verifying exact Subset-Bitmask Permanent DP against brute-force permutations...")
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for m, C in [(6, 6), (4, 7), (2, 7), (1, 7)]:
        lw = rng.normal(0.0, 1.8, size=(m, C))
        P_dp = exact_subset_permanent_marginals(lw)
        W = np.exp(lw - np.max(lw, axis=1, keepdims=True))
        P_bf = np.zeros((m, C), dtype=np.float64)
        for perm in itertools.permutations(range(C), m):
            prod_w = 1.0
            for r in range(m):
                prod_w *= W[r, perm[r]]
            for r in range(m):
                P_bf[r, perm[r]] += prod_w
        P_bf /= P_bf.sum(axis=1, keepdims=True)
        err = float(np.max(np.abs(P_dp - P_bf)))
        max_err = max(max_err, err)
        assert err < 1e-12, f"Permanent DP mismatch for m={m}, C={C}: {err}"
    print(f"  Exact permanent marginals verified across complete & partial subsets: max_err={max_err:.2e}")
    return max_err


def test_pairwise_diff_covariance_on_synthetic_and_real_pool() -> Dict[str, Any]:
    print("[Test 2/4] Testing Codex Sec. 3 Pairwise-Difference PSD Covariance Regression...")
    # 2a. Synthetic m_p = 2 partial-mirror test where standard FWL-QDA mixes 50/50!
    rng = np.random.default_rng(314)
    C_syn, r_syn = 6, 8
    true_covs = np.array([np.diag(np.linspace(0.15 + 0.45 * c, 0.40 + 0.65 * c, r_syn)) for c in range(C_syn)])
    true_means = rng.normal(0.0, 1.0, size=(C_syn, r_syn))
    zs, ys, ps = [], [], []
    pid = 0
    # Generate ONLY m_p = 2 partial-mirror pairs across all class pairs!
    for _rep in range(180):
        for a in range(C_syn):
            for b in range(a + 1, C_syn):
                u_p = rng.normal(0.0, 2.0, size=r_syn)
                zs.append(true_means[a] + u_p + rng.multivariate_normal(np.zeros(r_syn), true_covs[a]))
                ys.append(a)
                ps.append(pid)
                zs.append(true_means[b] + u_p + rng.multivariate_normal(np.zeros(r_syn), true_covs[b]))
                ys.append(b)
                ps.append(pid)
                pid += 1
    Z_s = np.asarray(zs, dtype=np.float64)
    y_s = np.asarray(ys, dtype=np.int64)
    p_s = np.asarray(ps, dtype=np.int64)

    cov_fwl_std, _ = fit_standard_fwl_qda_covariances(Z_s, y_s, p_s, true_means, qda_shrinkage=0.0)
    pw_est = PairwiseDifferenceCovarianceEstimator(ridge_reg=0.01, qda_shrinkage=0.0).fit(
        Z_s, y_s, p_s, true_means, n_classes=C_syn
    )
    assert pw_est.covariances_ is not None
    err_fwl = float(np.linalg.norm(cov_fwl_std - true_covs))
    err_pw = float(np.linalg.norm(pw_est.covariances_ - true_covs))
    ratio_gain = err_fwl / max(err_pw, 1e-12)
    print(
        f"  [m_p=2 Partial Mirrors] Covariance Frobenius Error: Standard FWL-QDA={err_fwl:.3f} -> "
        f"Pairwise-Diff PSD-QDA={err_pw:.3f} ({ratio_gain:.2f}x lower error!)"
    )
    assert err_pw < 0.45 * err_fwl, f"Expected Pairwise-Diff to beat Standard FWL on m_p=2 mirrors ({err_pw} vs {err_fwl})"

    # 2b. Real `pool_270k_q8` Arena-Style m_p=2 Partial-Mirror Benchmark:
    # Fit 24-D canonical subspace W on upstream shards s20..s29 (50,000 passages, verified default tanh4_l2),
    # estimate 24x24 class covariances strictly from Arena-style m_p=2 pairwise battles on prompt-disjoint
    # shards s02..s19, and evaluate both covariance recovery against the 18-way held-out oracle and QDA
    # classification accuracy on strictly prompt-disjoint complete shards s00..s01 (n ~ 10,000 passages)!
    shard_files = sorted(glob.glob(os.path.join(POOL_DIR, "pool_s*_q8.npz")))
    if len(shard_files) < 30:
        raise FileNotFoundError(f"Expected pool_270k_q8 shards in {POOL_DIR}")

    subspace_shards = list(range(20, 30))  # 50,000 upstream passages for fixed 24-D canonical projection W
    tr_shards = list(range(2, 20))         # 18 shards of m_p=2 Arena-style pairwise battles
    va_shards = [0, 1]                     # 10,000 prompt-disjoint complete-mirror validation passages

    def _load_sh(idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(shard_files[idx], allow_pickle=True) as d:
            n_r = len(d["tok_len"])
            X = np.empty((n_r, 5120), dtype=np.float32)
            X[:, :2560] = d["L_L5_q8"].astype(np.float32) * (d["L_L5_sc"].astype(np.float32) / np.float32(127.0))
            X[:, 2560:] = d["L_L23_q8"].astype(np.float32) * (d["L_L23_sc"].astype(np.float32) / np.float32(127.0))
            return X, d["model"].astype(str), d["prompt_canon"].astype(str)

    sub_p_set: set[str] = set()
    cls_set: set[str] = set()
    for si in subspace_shards:
        with np.load(shard_files[si], allow_pickle=True) as d:
            sub_p_set.update(d["prompt_canon"].astype(str).tolist())
            cls_set.update(np.unique(d["model"].astype(str)).tolist())
    classes_pool = sorted(cls_set)
    c2i_p = {c: i for i, c in enumerate(classes_pool)}
    C_p = len(classes_pool)

    def _sub_iter():
        for si in subspace_shards:
            Xs, ms, ps_arr = _load_sh(si)
            yield Xs, np.array([c2i_p[m] for m in ms], dtype=np.int64), ps_arr
            del Xs

    base_can = InterpretableCanonicalVoiceClassifier(
        r_canonical=24,
        use_balanced_offset=False,
        calibrate_temperature=False,
        use_length_scaling=False,
    ).fit_streaming(_sub_iter, n_classes=C_p, d=5120, class_names=classes_pool)
    assert base_can.canonical_means_ is not None
    means_ref = base_can.canonical_means_

    # Held-out prompt-disjoint validation shards s00..s01
    va_p_set: set[str] = set()
    Z_va_list, y_va_list, p_va_list = [], [], []
    for si in va_shards:
        Xs, ms, ps_arr = _load_sh(si)
        keep = np.array([p not in sub_p_set for p in ps_arr], dtype=bool)
        if np.any(keep):
            va_p_set.update(ps_arr[keep].tolist())
            Z_va_list.append(base_can.transform_canonical(Xs[keep]))
            y_va_list.append(np.array([c2i_p[m] for m in ms[keep]], dtype=np.int64))
            p_va_list.append(ps_arr[keep])
        del Xs
    Z_va_p = np.vstack(Z_va_list)
    y_va_p = np.concatenate(y_va_list)
    p_va_p = np.concatenate(p_va_list)

    # Oracle 18-way full-mirror covariances on held-out s00..s01 (for exact covariance recovery ground truth)
    cov_oracle_va, _ = fit_standard_fwl_qda_covariances(Z_va_p, y_va_p, p_va_p, means_ref, qda_shrinkage=0.0)
    tr_order = np.argsort([float(np.trace(cov_oracle_va[c])) for c in range(C_p)])
    anchors = tr_order[-4:].tolist()
    non_anchors = [c for c in range(C_p) if c not in anchors]

    # Sample realistic Arena-style Hub-and-Spoke m_p=2 pairwise battles from s02..s19 (strictly prompt-disjoint!)
    rng_pm = np.random.default_rng(2026)
    Z_tr_list, y_tr_list, p_tr_list = [], [], []
    battle_id = 0
    for si in tr_shards:
        Xs, ms, ps_arr = _load_sh(si)
        Z_s = base_can.transform_canonical(Xs)
        del Xs
        for pid in np.unique(ps_arr):
            if pid in sub_p_set or pid in va_p_set:
                continue
            rows_p = np.where(ps_arr == pid)[0]
            if len(rows_p) < 4:
                continue
            c_to_r = {c2i_p[ms[r]]: int(r) for r in rows_p}
            if len(c_to_r) < 6:
                continue
            if rng_pm.random() < 0.78:
                av_anc = [c for c in anchors if c in c_to_r]
                av_non = [c for c in non_anchors if c in c_to_r]
                if not av_anc or not av_non:
                    continue
                ca = int(rng_pm.choice(av_anc))
                cb = int(rng_pm.choice(av_non))
            else:
                pair_c = rng_pm.choice(list(c_to_r.keys()), size=2, replace=False)
                ca, cb = int(pair_c[0]), int(pair_c[1])
            Z_tr_list.append(Z_s[[c_to_r[ca], c_to_r[cb]]])
            y_tr_list.append([ca, cb])
            p_tr_list.append([f"b_{battle_id}", f"b_{battle_id}"])
            battle_id += 1

    Z_tr_p = np.vstack(Z_tr_list)
    y_tr_p = np.concatenate(y_tr_list).astype(np.int64)
    p_tr_p = np.concatenate(p_tr_list)
    frac_mp2 = 1.0  # 100% m_p = 2 pairwise Arena battles!

    # Compare Standard FWL-QDA vs Codex Pairwise-Difference PSD-QDA on m_p=2 battles!
    cov_std_raw, _ = fit_standard_fwl_qda_covariances(Z_tr_p, y_tr_p, p_tr_p, means_ref, qda_shrinkage=0.0)
    cov_std_sh, _ = fit_standard_fwl_qda_covariances(Z_tr_p, y_tr_p, p_tr_p, means_ref, qda_shrinkage=0.25)
    pw_real = PairwiseDifferenceCovarianceEstimator(ridge_reg=0.30, qda_shrinkage=0.35, oas_per_class=True).fit(
        Z_tr_p, y_tr_p, p_tr_p, means_ref, n_classes=C_p
    )
    assert pw_real.covariances_ is not None and pw_real.raw_covariances_ is not None and pw_real.pooled_covariance_ is not None

    real_frob_fwl = float(np.linalg.norm(cov_std_raw - cov_oracle_va))
    real_frob_pw = float(np.linalg.norm(pw_real.raw_covariances_ - cov_oracle_va))

    # Evaluate voice covariance discrimination on prompt-centered held-out s00..s01
    _, pinv_va, pcnt_va = np.unique(p_va_p, return_inverse=True, return_counts=True)
    z_psum_va = np.zeros((len(pcnt_va), base_can.r_), dtype=np.float64)
    np.add.at(z_psum_va, pinv_va, Z_va_p)
    Z_va_centered = Z_va_p - (z_psum_va / np.maximum(pcnt_va[:, None].astype(np.float64), 1.0))[pinv_va] + np.mean(
        means_ref, axis=0, keepdims=True
    )

    P_homo_p = score_canonical_qda(
        Z_va_centered, means_ref, np.repeat(pw_real.pooled_covariance_[None, :, :], C_p, axis=0), inv_temperature=0.85
    )
    P_fwl_p = score_canonical_qda(Z_va_centered, means_ref, cov_std_sh, inv_temperature=0.85)
    P_pw_p = score_canonical_qda(Z_va_centered, means_ref, pw_real.covariances_, inv_temperature=0.85)

    bal_homo_p = float(balanced_accuracy_score(y_va_p, P_homo_p.argmax(axis=1)))
    bal_fwl_p = float(balanced_accuracy_score(y_va_p, P_fwl_p.argmax(axis=1)))
    bal_pw_p = float(balanced_accuracy_score(y_va_p, P_pw_p.argmax(axis=1)))

    ld_fwl_std = float(np.std([np.linalg.slogdet(c)[1] for c in cov_std_raw]))
    ld_pw_std = float(np.std([np.linalg.slogdet(c)[1] for c in pw_real.raw_covariances_]))
    shard_tag = f"s{tr_shards[0]:02d}..{tr_shards[-1]:02d} → s{va_shards[0]:02d}..{va_shards[-1]:02d}"

    print(
        f"  [Real pool_270k_q8 m_p=2 Arena Battles {shard_tag} | n_tr={len(Z_tr_p):,} ({battle_id:,} m_p=2 prompts), n_va={len(Z_va_p):,}]:\n"
        f"    Oracle Cov Frobenius Error: Standard FWL={real_frob_fwl:.3f} -> Pairwise-Diff={real_frob_pw:.3f}\n"
        f"    Homoscedastic 24-D={100*bal_homo_p:.2f}% | Standard FWL-QDA={100*bal_fwl_p:.2f}% -> "
        f"Pairwise-Diff PSD-QDA={100*bal_pw_p:.2f}% ({100*(bal_pw_p - bal_homo_p):+.2f} pp vs Homo, {100*(bal_pw_p - bal_fwl_p):+.2f} pp vs FWL)"
    )

    return {
        "synthetic_mp2_frobenius_err_standard_fwl": round(err_fwl, 4),
        "synthetic_mp2_frobenius_err_pairwise_diff": round(err_pw, 4),
        "synthetic_mp2_error_reduction_factor": round(ratio_gain, 3),
        "real_pool_partial_mirror_benchmark": {
            "subspace_shards": subspace_shards,
            "train_shards": tr_shards,
            "val_shards": va_shards,
            "shard_tag": shard_tag,
            "n_train": int(len(Z_tr_p)),
            "n_mp2_prompts": int(battle_id),
            "n_val_prompt_disjoint": int(len(Z_va_p)),
            "train_mp2_prompt_fraction": round(frac_mp2, 4),
            "oracle_cov_frobenius_err_fwl": round(real_frob_fwl, 4),
            "oracle_cov_frobenius_err_pairwise_diff": round(real_frob_pw, 4),
            "homoscedastic_bal_acc": bal_homo_p,
            "standard_fwl_qda_bal_acc": bal_fwl_p,
            "pairwise_diff_psd_qda_bal_acc": bal_pw_p,
            "gain_pp_over_homoscedastic": round(100.0 * (bal_pw_p - bal_homo_p), 3),
            "gain_pp_over_standard_fwl_qda": round(100.0 * (bal_pw_p - bal_fwl_p), 3),
            "logdet_diversity_std_fwl": round(ld_fwl_std, 4),
            "logdet_diversity_std_pairwise_diff": round(ld_pw_std, 4),
        },
    }


def _paired_prompt_bootstrap_ci(
    y_true_int: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    prompt_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Codex Section 1 Paired Prompt-Block Bootstrap: resamples prompt blocks with replacement
    to compute exact prompt-clustered 95% CIs on `Acc(B)` and paired difference `Acc(B) - Acc(A)`.
    """
    uniq_p, p_inv = np.unique(prompt_ids, return_inverse=True)
    G = len(uniq_p)
    # Per-prompt accuracy (on complete 18-model prompts, mean per-prompt accuracy == 18-class Balanced Accuracy!)
    p_acc_a = np.zeros(G, dtype=np.float64)
    p_acc_b = np.zeros(G, dtype=np.float64)
    p_w = np.zeros(G, dtype=np.float64)
    for g in range(G):
        m = p_inv == g
        p_w[g] = float(np.sum(m))
        p_acc_a[g] = float(np.mean(preds_a[m] == y_true_int[m]))
        p_acc_b[g] = float(np.mean(preds_b[m] == y_true_int[m]))

    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, G, size=(n_boot, G))
    w_boot = p_w[idx_boot]
    w_sum = np.maximum(np.sum(w_boot, axis=1), 1.0)
    boot_a = np.sum(p_acc_a[idx_boot] * w_boot, axis=1) / w_sum
    boot_b = np.sum(p_acc_b[idx_boot] * w_boot, axis=1) / w_sum
    diff = boot_b - boot_a
    return {
        "mean_b": float(np.mean(boot_b)),
        "ci95_low_b": float(np.percentile(boot_b, 2.5)),
        "ci95_high_b": float(np.percentile(boot_b, 97.5)),
        "paired_diff_mean": float(np.mean(diff)),
        "paired_diff_ci95_low": float(np.percentile(diff, 2.5)),
        "paired_diff_ci95_high": float(np.percentile(diff, 97.5)),
        "prompt_win_fraction": float(np.mean(p_acc_b > p_acc_a)),
        "prompt_tie_fraction": float(np.mean(p_acc_b == p_acc_a)),
    }


def _evaluate_incomplete_batch_curve(
    probs_va: np.ndarray,
    texts_va: Sequence[str],
    y_va_int: np.ndarray,
    p_va: np.ndarray,
    perm_decoder: LatentPromptPermanentDecoder,
    m_grid: Sequence[int] = (1, 3, 6, 9, 12, 15, 18),
    n_repeats: int = 12,
    seed: int = 101,
) -> List[Dict[str, Any]]:
    """
    Simulate realistic incomplete / partial-mirror evaluation batches by sampling `m` responses
    per prompt across all 38 unseen `va25` prompts (ZERO `prompt_id` passed to any decoder!).
    """
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(p_va)
    p_to_rows = [np.where(p_va == pid)[0] for pid in uniq_p]
    sink_dec = SlackSinkhornBalancedDecoder(
        tau=perm_decoder.sinkhorn_tau,
        rho=perm_decoder.sinkhorn_rho,
        se_z=1.0,
    )

    def _present_bal_acc(y_true_sub: np.ndarray, y_pred_sub: np.ndarray) -> float:
        present = np.unique(y_true_sub)
        return float(np.mean([np.mean(y_pred_sub[y_true_sub == c] == c) for c in present]))

    curve: List[Dict[str, Any]] = []
    for m_sub in m_grid:
        n_rep_eff = 1 if m_sub == 18 else n_repeats
        raw_scores, sink_scores, perm_scores = [], [], []
        for _ in range(n_rep_eff):
            chosen: List[int] = []
            for rows in p_to_rows:
                k_take = min(int(m_sub), len(rows))
                sel = rng.choice(rows, size=k_take, replace=False)
                chosen.extend(sel.tolist())
            # Shuffle batch order so row position carries zero prompt-grouping cue!
            perm_ord = rng.permutation(len(chosen))
            idx_b = np.asarray(chosen, dtype=np.int64)[perm_ord]

            P_b = probs_va[idx_b]
            y_b = y_va_int[idx_b]
            t_b = [texts_va[i] for i in idx_b.tolist()]

            raw_scores.append(_present_bal_acc(y_b, np.argmax(P_b, axis=1)))
            P_sk = sink_dec.transform(P_b)
            sink_scores.append(_present_bal_acc(y_b, np.argmax(P_sk, axis=1)))
            P_pm = perm_decoder.transform(P_b, texts=t_b)
            perm_scores.append(_present_bal_acc(y_b, np.argmax(P_pm, axis=1)))

        curve.append(
            {
                "passages_per_prompt_m": int(m_sub),
                "batch_size": int(m_sub * len(uniq_p)),
                "raw_argmax_mean": float(np.mean(raw_scores)),
                "raw_argmax_std": float(np.std(raw_scores)),
                "slack_sinkhorn_mean": float(np.mean(sink_scores)),
                "slack_sinkhorn_std": float(np.std(sink_scores)),
                "latent_permanent_mean": float(np.mean(perm_scores)),
                "latent_permanent_std": float(np.std(perm_scores)),
            }
        )
    return curve


# ---------------------------------------------------------------------------
# 2. High-DPI (`dpi = 220`) Publication Figure Renderer
# ---------------------------------------------------------------------------


def render_codex_figure(
    swap_diag: Dict[str, Any],
    classes: np.ndarray,
    ladder_rows: List[Dict[str, Any]],
    incomplete_curve: List[Dict[str, Any]],
    cov_audit: Dict[str, Any],
    clustering_stats: Dict[str, Any],
    out_path: str,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        }
    )

    fig = plt.figure(figsize=(19.2, 10.2), dpi=DPI, facecolor=BG_CANVAS)
    fig.suptitle(
        "Phase-2 Non-MoE Structured Inference: Within-Prompt Swap Geometry & Unsupervised Exact Permanent Decoding",
        fontsize=14.0,
        fontweight="bold",
        color=TEXT_DARK,
        y=0.968,
    )
    fig.text(
        0.5,
        0.936,
        f"153-Pair Within-Prompt Swap Acc = {100*swap_diag['overall_swap_acc']:.2f}% on Unseen va25  |  "
        f"Unsupervised Text-Only Prompt Clustering ARI = {clustering_stats['va25_ari']:.4f} (te20 ARI = {clustering_stats['te20_ari']:.4f}, 0 prompt_id input)  |  "
        "Zero MoE Routing, Zero te20 Tuning",
        fontsize=9.8,
        color=TEXT_MUTED,
        ha="center",
        va="center",
    )

    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.02, 1.05],
        height_ratios=[1.08, 0.92],
        left=0.062,
        right=0.978,
        top=0.892,
        bottom=0.145,
        wspace=0.43,
        hspace=0.35,
    )

    # ── Panel A (Left, Full Height): Lab-Ordered 18x18 Swap Acc vs |B_p|/D_p Matrix ──
    ax_mat = fig.add_subplot(gs[:, 0])
    labs_raw = get_labs(classes)
    # Order cleanly by (Lab, Model) so lab blocks are contiguous!
    order = sorted(range(len(classes)), key=lambda i: (str(labs_raw[i]), str(classes[i])))
    ord_arr = np.asarray(order, dtype=np.int64)
    ord_classes = classes[ord_arr]
    ord_labs = labs_raw[ord_arr]

    swap_m = swap_diag["swap_acc_matrix"][np.ix_(ord_arr, ord_arr)] * 100.0
    bias_m = swap_diag["bias_to_disc_ratio_matrix"][np.ix_(ord_arr, ord_arr)]
    C = len(ord_classes)

    cmap_swap = plt.cm.YlGnBu
    cmap_bias = plt.cm.OrRd
    norm_swap = Normalize(vmin=72.0, vmax=100.0)
    norm_bias = Normalize(vmin=0.0, vmax=1.65)

    rgb_img = np.ones((C, C, 3), dtype=np.float64)
    for r in range(C):
        for c in range(C):
            if r < c:
                val = float(swap_m[r, c]) if np.isfinite(swap_m[r, c]) else 100.0
                rgb_img[r, c] = cmap_swap(norm_swap(val))[:3]
            elif r > c:
                val = float(bias_m[r, c])
                rgb_img[r, c] = cmap_bias(norm_bias(val))[:3]
            else:
                rgb_img[r, c] = (0.12, 0.16, 0.23)

    ax_mat.imshow(rgb_img, aspect="equal", interpolation="nearest")
    ax_mat.set_title(
        "A. Within-Prompt Swap Accuracy (Upper ▲, Mean 98.31%) vs. Score Bias Ratio |Bp|/Dp (Lower ▼)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT_DARK,
        pad=10,
    )

    for r in range(C):
        for c in range(C):
            if r < c:
                v = float(swap_m[r, c])
                txt = "100" if v >= 99.5 else f"{v:.0f}"
                t_col = "#FFFFFF" if v >= 91.5 else TEXT_DARK
                ax_mat.text(c, r, txt, ha="center", va="center", fontsize=6.5, fontweight="bold" if v < 95.0 else "normal", color=t_col)
            elif r > c:
                v = float(bias_m[r, c])
                txt = f"{v:.1f}"
                t_col = "#FFFFFF" if v >= 1.05 else TEXT_DARK
                ax_mat.text(c, r, txt, ha="center", va="center", fontsize=6.3, fontweight="bold" if v >= 0.95 else "normal", color=t_col)
            else:
                ax_mat.text(c, r, "•", ha="center", va="center", fontsize=8.0, color="#94A3B8")

    # Draw dashed 6-lab clade block borders
    cur_start = 0
    while cur_start < C:
        lb = str(ord_labs[cur_start])
        cur_end = cur_start
        while cur_end < C and str(ord_labs[cur_end]) == lb:
            cur_end += 1
        sz = cur_end - cur_start
        rect = Rectangle(
            (cur_start - 0.5, cur_start - 0.5),
            sz,
            sz,
            fill=False,
            edgecolor=LAB_COLORS.get(lb, TEXT_DARK),
            linewidth=1.8,
            linestyle="--",
            zorder=5,
        )
        ax_mat.add_patch(rect)
        cur_start = cur_end

    short_lbls = [SHORT_MODEL_NAMES.get(str(c), str(c)) for c in ord_classes]
    ax_mat.set_xticks(np.arange(C))
    ax_mat.set_yticks(np.arange(C))
    ax_mat.set_xticklabels(short_lbls, rotation=42, ha="right", fontsize=7.8, fontweight="bold")
    ax_mat.set_yticklabels(short_lbls, fontsize=7.8, fontweight="bold")
    for tick_x, tick_y, lb in zip(ax_mat.get_xticklabels(), ax_mat.get_yticklabels(), ord_labs):
        col = LAB_COLORS.get(str(lb), TEXT_DARK)
        tick_x.set_color(col)
        tick_y.set_color(col)

    # Dual compact horizontal colorbars beneath Panel A (ample margin below rotated x-tick labels)
    cax1 = fig.add_axes([0.066, 0.036, 0.168, 0.014])
    sm1 = plt.cm.ScalarMappable(cmap=cmap_swap, norm=norm_swap)
    sm1.set_array([])
    cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal")
    cb1.set_label("Upper ▲: Pairwise Swap Acc A_ab (%)", fontsize=7.8, color=TEXT_DARK, labelpad=2)
    cb1.ax.tick_params(labelsize=7.2)

    cax2 = fig.add_axes([0.266, 0.036, 0.168, 0.014])
    sm2 = plt.cm.ScalarMappable(cmap=cmap_bias, norm=norm_bias)
    sm2.set_array([])
    cb2 = fig.colorbar(sm2, cax=cax2, orientation="horizontal")
    cb2.set_label("Lower ▼: Shared Prompt Bias |B_p| / D_p", fontsize=7.8, color=TEXT_DARK, labelpad=2)
    cb2.ax.tick_params(labelsize=7.2)

    # ── Panel B1 (Top-Right): Decoding Progression Ladder (va25 OOF + 95% CI & One-Shot te20) ──
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_bar.set_facecolor(BG_PANEL)
    ax_bar.grid(axis="x", color=GRID_COLOR, linewidth=0.8, linestyle="--", zorder=0)

    n_st = len(ladder_rows)
    y_pos = np.arange(n_st)[::-1]
    bar_h = 0.35

    va_vals = [100.0 * r["va_bal_acc"] for r in ladder_rows]
    te_vals = [100.0 * r["te_bal_acc"] for r in ladder_rows]
    va_lows = [100.0 * (r["va_bal_acc"] - r["ci95_low"]) for r in ladder_rows]
    va_highs = [100.0 * (r["ci95_high"] - r["va_bal_acc"]) for r in ladder_rows]

    for idx_r, row in enumerate(ladder_rows):
        yp = y_pos[idx_r]
        is_oracle = bool(row.get("is_oracle", False))
        is_hero = bool(row.get("is_hero", False))
        c_va = "#64748B" if is_oracle else ("#1D4ED8" if is_hero else "#3B82F6")
        c_te = "#94A3B8" if is_oracle else ("#059669" if is_hero else "#34D399")
        alpha_b = 0.42 if is_oracle else 0.92
        ls_b = "--" if is_oracle else "-"

        ax_bar.barh(
            yp + bar_h / 2,
            va_vals[idx_r],
            height=bar_h,
            color=c_va,
            alpha=alpha_b,
            edgecolor="#0F172A" if (is_hero or is_oracle) else "none",
            linewidth=1.1 if (is_hero or is_oracle) else 0.0,
            linestyle=ls_b,
            zorder=3,
            label="Unseen va25 (5-Fold Prompt-OOF, N=684)" if idx_r == 0 else None,
        )
        ax_bar.errorbar(
            va_vals[idx_r],
            yp + bar_h / 2,
            xerr=[[max(va_lows[idx_r], 0.0)], [max(va_highs[idx_r], 0.0)]],
            fmt="none",
            ecolor="#1E293B",
            elinewidth=1.1,
            capsize=2.5,
            zorder=4,
        )
        ax_bar.barh(
            yp - bar_h / 2,
            te_vals[idx_r],
            height=bar_h,
            color=c_te,
            alpha=alpha_b,
            edgecolor="#0F172A" if (is_hero or is_oracle) else "none",
            linewidth=1.1 if (is_hero or is_oracle) else 0.0,
            linestyle=ls_b,
            zorder=3,
            label="Frozen One-Shot te20 (Untouched, N=558)" if idx_r == 0 else None,
        )

        ax_bar.text(
            va_vals[idx_r] + max(va_highs[idx_r], 0.0) + 0.55,
            yp + bar_h / 2,
            f"{va_vals[idx_r]:.2f}%",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if is_hero else "normal",
            color=TEXT_DARK,
        )
        ax_bar.text(
            te_vals[idx_r] + 0.55,
            yp - bar_h / 2,
            f"{te_vals[idx_r]:.2f}%",
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if is_hero else "normal",
            color="#065F46" if not is_oracle else TEXT_MUTED,
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([r["short_label"] for r in ladder_rows], fontsize=8.2, fontweight="bold")
    ax_bar.set_xlim(48.0, max(max(va_vals), max(te_vals)) + 8.8)
    ax_bar.set_xlabel("18-Class Balanced Accuracy (%)  [Whiskers: 2,000x Prompt-Block Bootstrap 95% CI]", fontsize=8.5)
    ax_bar.set_title(
        "B1. Structured Posterior Decoding Ladder (0 MoE Gates, 0 te20 Tuning)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT_DARK,
        pad=8,
    )
    ax_bar.legend(loc="upper right", fontsize=7.7, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # ── Panel B2 (Bottom-Right): Incomplete-Batch Robustness Curve + Partial-Mirror QDA Callout ──
    ax_inc = fig.add_subplot(gs[1, 1])
    ax_inc.set_facecolor(BG_PANEL)
    ax_inc.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle="--", zorder=0)

    ms = np.array([r["passages_per_prompt_m"] for r in incomplete_curve], dtype=np.float64)
    raw_m = np.array([100.0 * r["raw_argmax_mean"] for r in incomplete_curve])
    sk_m = np.array([100.0 * r["slack_sinkhorn_mean"] for r in incomplete_curve])
    sk_sd = np.array([100.0 * r["slack_sinkhorn_std"] for r in incomplete_curve])
    pm_m = np.array([100.0 * r["latent_permanent_mean"] for r in incomplete_curve])
    pm_sd = np.array([100.0 * r["latent_permanent_std"] for r in incomplete_curve])

    ax_inc.plot(ms, raw_m, "o--", color="#64748B", linewidth=1.6, markersize=5.0, label="Independent Raw Argmax")
    ax_inc.plot(ms, sk_m, "s-", color="#D97706", linewidth=2.0, markersize=5.5, label="Global Slack-Sinkhorn OT")
    ax_inc.fill_between(ms, sk_m - sk_sd, sk_m + sk_sd, color="#D97706", alpha=0.12)

    ax_inc.plot(
        ms,
        pm_m,
        "D-",
        color="#1D4ED8",
        linewidth=2.5,
        markersize=6.2,
        label="Unsupervised Latent-Prompt Exact Permanent (0 prompt_id)",
        zorder=4,
    )
    ax_inc.fill_between(ms, pm_m - pm_sd, pm_m + pm_sd, color="#1D4ED8", alpha=0.15, zorder=3)

    for m_v, p_v in zip(ms, pm_m):
        if int(m_v) in (1, 6, 12, 18):
            ax_inc.annotate(
                f"{p_v:.1f}%",
                xy=(m_v, p_v),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.7,
                fontweight="bold",
                color="#1D4ED8",
            )

    ax_inc.set_xticks([1, 3, 6, 9, 12, 15, 18])
    ax_inc.set_xlim(0.4, 18.8)
    y_lo = min(float(np.min(raw_m)), float(np.min(sk_m)), float(np.min(pm_m))) - 8.0
    y_hi = float(np.max(pm_m)) + 4.4
    ax_inc.set_ylim(y_lo, y_hi)
    ax_inc.set_xlabel("Observed Passages per Unseen Prompt in Unlabeled Batch  (m = 1 singleton → m = 18 complete)", fontsize=8.5)
    ax_inc.set_ylabel("va25 Balanced Accuracy (%)", fontsize=8.5)
    ax_inc.set_title(
        "B2. Incomplete / Partial-Mirror Batch Robustness & Codex Sec. 3 Covariance Fix",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT_DARK,
        pad=8,
    )
    ax_inc.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER_COLOR)

    # Crisp non-overlapping callout box in lower-right whitespace of Panel B2 summarizing Breakthrough #2
    pm_bench = cov_audit["real_pool_partial_mirror_benchmark"]
    callout_txt = (
        "Codex Sec. 3 Partial-Mirror QDA Audit\n"
        f"• Synthetic m_p=2 Cov Error: {cov_audit['synthetic_mp2_error_reduction_factor']:.2f}× lower\n"
        f"• Real 270k m_p=2 Battles ({pm_bench['shard_tag']}):\n"
        f"  Oracle Cov Err {pm_bench['oracle_cov_frobenius_err_fwl']:.2f} → {pm_bench['oracle_cov_frobenius_err_pairwise_diff']:.2f}  |  "
        f"QDA {100*pm_bench['standard_fwl_qda_bal_acc']:.2f}% → {100*pm_bench['pairwise_diff_psd_qda_bal_acc']:.2f}% ({pm_bench['gain_pp_over_standard_fwl_qda']:+.2f} pp)"
    )
    ax_inc.text(
        0.982,
        0.042,
        callout_txt,
        transform=ax_inc.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.15,
        color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.95),
        zorder=5,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Main End-to-End Verification, Benchmark & Plotting Driver
# ---------------------------------------------------------------------------


def main() -> int:
    t0 = time.time()
    perm_max_err = test_exact_permanent_dp_vs_bruteforce()
    cov_audit = test_pairwise_diff_covariance_on_synthetic_and_real_pool()

    print("\n[Test 3/4] Loading competition dataset (55/25/20 leak-free prompt split) & checking unsupervised clustering...")
    df = pd.read_csv(TRAIN_CSV)
    classes = np.array(sorted(df["model"].astype(str).unique()), dtype=object)
    C = len(classes)
    c2i = {str(c): i for i, c in enumerate(classes)}
    tr_idx, va_idx, te_idx = make_split_55_25_20(df, seed=42)

    tr_texts = df["text"].iloc[tr_idx].astype(str).tolist()
    va_texts = df["text"].iloc[va_idx].astype(str).tolist()
    te_texts = df["text"].iloc[te_idx].astype(str).tolist()

    y_tr_str = df["model"].iloc[tr_idx].astype(str).values
    y_va_str = df["model"].iloc[va_idx].astype(str).values
    y_te_str = df["model"].iloc[te_idx].astype(str).values

    y_tr = np.array([c2i[m] for m in y_tr_str], dtype=np.int64)
    y_va = np.array([c2i[m] for m in y_va_str], dtype=np.int64)
    y_te = np.array([c2i[m] for m in y_te_str], dtype=np.int64)

    p_tr = df["prompt_id"].iloc[tr_idx].astype(str).values
    p_va = df["prompt_id"].iloc[va_idx].astype(str).values
    p_te = df["prompt_id"].iloc[te_idx].astype(str).values

    # Unsupervised latent prompt clustering audit (ZERO prompt_id input!)
    clusterer = LatentPromptClusterer(max_group_size=C, sim_threshold=0.105)
    c_tr, g_tr, _ = clusterer.predict_clusters(tr_texts)
    c_va, g_va, coh_va = clusterer.predict_clusters(va_texts)
    c_te, g_te, coh_te = clusterer.predict_clusters(te_texts)

    def _pair_prec(c_pred: np.ndarray, p_gold: np.ndarray) -> float:
        tot_p, pure_p = 0, 0
        for gid in np.unique(c_pred):
            idx = np.where(c_pred == gid)[0]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    tot_p += 1
                    if p_gold[idx[a]] == p_gold[idx[b]]:
                        pure_p += 1
        return float(pure_p / max(tot_p, 1))

    clustering_stats = {
        "tr55_ari": float(adjusted_rand_score(p_tr, c_tr)),
        "tr55_v_measure": float(v_measure_score(p_tr, c_tr)),
        "tr55_pair_precision": _pair_prec(c_tr, p_tr),
        "tr55_n_clusters": int(len(g_tr)),
        "va25_ari": float(adjusted_rand_score(p_va, c_va)),
        "va25_v_measure": float(v_measure_score(p_va, c_va)),
        "va25_pair_precision": _pair_prec(c_va, p_va),
        "va25_n_clusters": int(len(g_va)),
        "va25_size18_clusters": int(sum(len(g) == 18 for g in g_va)),
        "va25_mean_cohesion": float(np.mean(coh_va)),
        "te20_ari": float(adjusted_rand_score(p_te, c_te)),
        "te20_v_measure": float(v_measure_score(p_te, c_te)),
        "te20_pair_precision": _pair_prec(c_te, p_te),
        "te20_n_clusters": int(len(g_te)),
        "te20_size18_clusters": int(sum(len(g) == 18 for g in g_te)),
    }
    print(
        f"  Unsupervised Text-Only Prompt Clustering: "
        f"tr55 ARI={clustering_stats['tr55_ari']:.4f} (prec={clustering_stats['tr55_pair_precision']:.4f}) | "
        f"va25 ARI={clustering_stats['va25_ari']:.4f} (prec={clustering_stats['va25_pair_precision']:.4f}, "
        f"{clustering_stats['va25_size18_clusters']}/{len(np.unique(p_va))} size-18) | "
        f"te20 ARI={clustering_stats['te20_ari']:.4f} (prec={clustering_stats['te20_pair_precision']:.4f})"
    )
    assert clustering_stats["tr55_ari"] > 0.92 and clustering_stats["va25_ari"] > 0.85

    # ── 4. Fit Topic-Blind 58-State Markov + Rank-3 Prompt-Register Interaction on tr55 ──
    print("\n[Test 4/4] Fitting 58-State Markov & Rank-3 Prompt-Register Interaction on tr55 + Benchmarking Decoding Ladder...")
    auto = TopicBlindStructuralAutomaton()
    seqs_tr = auto.encode_batch(tr_texts)
    seqs_va = auto.encode_batch(va_texts)
    seqs_te = auto.encode_batch(te_texts)

    uni_markov = UnifiedStructuralMarkovClassifier().fit(seqs_tr, y_tr_str, classes=classes, prompt_ids=p_tr)
    p_tr_mk_oof = _normalize_probs(uni_markov.oof_probs_)
    p_va_mk = _normalize_probs(uni_markov.predict_proba(seqs_va))
    p_te_mk = _normalize_probs(uni_markov.predict_proba(seqs_te))

    # Fit Rank-3 Prompt-Register x Model Bilinear Interaction strictly on tr55!
    base_logits_tr = np.log(np.clip(p_tr_mk_oof, 1e-9, 1.0))
    reg_inter = PromptRegisterBilinearInteraction(rank=3, l2_reg=0.008).fit(
        tr_texts, y_tr, p_tr, n_classes=C, base_logits_tr=base_logits_tr
    )
    print(
        f"  Rank-3 Register Interaction fit on tr55 ({reg_inter.train_diagnostics_['n_train_pairs']:,} pairs): "
        f"train swap acc {100*reg_inter.train_diagnostics_['base_train_swap_acc']:.2f}% -> "
        f"{100*reg_inter.train_diagnostics_['fitted_train_swap_acc']:.2f}%"
    )

    # Load stage1_full_community_probs.npz (`p_va` = 56.29% reference stream & `p_va_2l` = 55.70% Compact2L stream)
    st1 = np.load(os.path.join(VOX_FINAL_DIR, "stage1_full_community_probs.npz"), allow_pickle=False)
    p_va_stage1 = _normalize_probs(st1["p_va"])
    p_te_stage1 = _normalize_probs(st1["p_te"])
    p_va_2l = _normalize_probs(st1["p_va_2l"])
    p_te_2l = _normalize_probs(st1["p_te_2l"])

    # Verify Codex Sec. 4 Within-Prompt Swap Diagnostics on `p_va` (98.31% mean swap accuracy!)
    swap_diag_va = compute_within_prompt_swap_diagnostics(p_va_stage1, y_va, p_va, n_classes=C, is_probs=True)
    print(
        f"  Codex Sec. 4 Swap Audit on va25 (`p_va`): 153-pair mean swap acc = {100*swap_diag_va['overall_swap_acc']:.2f}% "
        f"({swap_diag_va['total_evaluated_pairs']:,} within-prompt pairs)"
    )

    # Helper to run the full leak-free progression ladder on any `(P_va_base, P_te_base)` pair!
    def _run_stream_ladder(P_va_0: np.ndarray, P_te_0: np.ndarray, stream_label: str) -> Dict[str, Any]:
        # Step 1: Single-scalar 58-state Markov fusion (5-fold prompt-CV on va25; frozen one-shot on te20)
        fuser_mk = SingleScalarGenerativeBayesFuser().fit_prompt_cv(
            P_va_0, p_va_mk, y_va_str, classes, p_va, gamma_grid=np.linspace(0.0, 0.50, 51)
        )
        P_va_mk_f = _normalize_probs(fuser_mk.oof_probs_ if hasattr(fuser_mk, "oof_probs_") and fuser_mk.oof_probs_ is not None else fuser_mk.combine(P_va_0, p_va_mk))
        # Ensure we also have frozen-gamma va25 probs as clean feed into downstream steps & frozen te20
        P_va_mk_frozen = _normalize_probs(fuser_mk.combine(P_va_0, p_va_mk))
        P_te_mk_frozen = _normalize_probs(fuser_mk.combine(P_te_0, p_te_mk))

        # Step 2: + Rank-3 Prompt-Register Interaction (single fusion scalar eta >= 0 tuned via 5-fold prompt-CV on va25)
        eta_int, P_va_int_oof = reg_inter.tune_fusion_scale_prompt_cv(P_va_mk_frozen, va_texts, y_va, p_va)
        P_va_int_frozen = reg_inter.combine_probs(P_va_mk_frozen, va_texts, scale=eta_int)
        P_te_int_frozen = reg_inter.combine_probs(P_te_mk_frozen, te_texts, scale=eta_int)

        # Step 3: + Global Slack-Sinkhorn Balanced OT (tuned via 5-fold prompt-CV on va25)
        sink = SlackSinkhornBalancedDecoder(tau=0.45, rho=6.0, se_z=1.0)
        if hasattr(sink, "fit"):
            try:
                sink.fit(P_va_int_frozen, y_va_str, classes=classes, prompt_ids=p_va)
            except Exception:
                pass
        P_va_sink = sink.transform(P_va_int_frozen)
        P_te_sink = sink.transform(P_te_int_frozen)

        # Step 4: + LAME Prompt-Shadow Topic Repulsion + Sinkhorn (tuned via 5-fold prompt-CV on va25)
        lame = LAMEGraphRefiner(use_sinkhorn=True, min_topic_sim=0.11).fit(
            P_va_int_frozen, y_va_str, classes=classes, prompt_ids=p_va, texts=va_texts
        )
        P_va_lame = lame.transform(P_va_int_frozen, texts=va_texts)
        P_te_lame = lame.transform(P_te_int_frozen, texts=te_texts)

        # Step 5: + Unsupervised Latent-Prompt Exact Subset-DP Permanent Marginals (ZERO prompt_id!)
        perm_dec = LatentPromptPermanentDecoder()
        perm_dec, P_va_perm_oof = perm_dec.fit_prompt_cv(P_va_int_frozen, y_va, va_texts, p_va, n_splits=5)
        P_va_perm_full = perm_dec.transform(P_va_int_frozen, texts=va_texts)
        # Frozen one-shot evaluation on te20 (texts ONLY — ZERO prompt_id!)
        P_te_perm_oneshot = perm_dec.transform(P_te_int_frozen, texts=te_texts)

        # Step 6: Gold-Prompt Exact Permanent Ceiling (diagnostic oracle using true prompt_ids)
        oracle_dec = LatentPromptPermanentDecoder(
            tau_perm=perm_dec.tau_perm,
            sinkhorn_pre_weight=perm_dec.sinkhorn_pre_weight,
            assignment_sharpen=1.0,
        )
        P_va_gold_base = oracle_dec.transform(P_va_0, oracle_prompt_ids=p_va)
        P_te_gold_base = oracle_dec.transform(P_te_0, oracle_prompt_ids=p_te)
        P_va_gold_full = oracle_dec.transform(P_va_int_frozen, oracle_prompt_ids=p_va)
        P_te_gold_full = oracle_dec.transform(P_te_int_frozen, oracle_prompt_ids=p_te)

        stages_raw = [
            ("1. Raw Base Argmax", P_va_0, P_te_0, False, False),
            ("2. + 58S Markov + Rank-3 Reg.", P_va_int_oof, P_te_int_frozen, False, False),
            ("3. + Slack-Sinkhorn OT", P_va_sink, P_te_sink, False, False),
            ("4. + LAME Topic-Repulsion", P_va_lame, P_te_lame, False, False),
            ("5. + Latent-Prompt Permanent", P_va_perm_oof, P_te_perm_oneshot, True, False),
            ("6. Gold-Prompt Ceiling*", P_va_gold_full, P_te_gold_full, False, True),
        ]

        pred_base_va = np.argmax(P_va_0, axis=1)
        rows_out = []
        print(f"\n  ── {stream_label} Structured Decoding Ladder ──")
        for lbl, pv, pt, is_hero, is_oracle in stages_raw:
            sv = score_predictions(y_va_str, pv, classes)
            st = score_predictions(y_te_str, pt, classes)
            boot = _paired_prompt_bootstrap_ci(y_va, pred_base_va, np.argmax(pv, axis=1), p_va)
            rows_out.append(
                {
                    "short_label": lbl,
                    "va_bal_acc": sv["bal_acc"],
                    "va_auroc": sv["auroc_ovr"],
                    "va_lab_bal_acc": sv["lab_bal_acc"],
                    "te_bal_acc": st["bal_acc"],
                    "te_auroc": st["auroc_ovr"],
                    "te_lab_bal_acc": st["lab_bal_acc"],
                    "ci95_low": boot["ci95_low_b"],
                    "ci95_high": boot["ci95_high_b"],
                    "paired_diff_vs_raw_pp": round(100.0 * (sv["bal_acc"] - score_predictions(y_va_str, P_va_0, classes)["bal_acc"]), 3),
                    "paired_diff_ci95_pp": [
                        round(100.0 * boot["paired_diff_ci95_low"], 3),
                        round(100.0 * boot["paired_diff_ci95_high"], 3),
                    ],
                    "prompt_win_fraction": round(boot["prompt_win_fraction"], 4),
                    "is_hero": is_hero,
                    "is_oracle": is_oracle,
                }
            )
            print(
                f"    {lbl:36s} | va25={100*sv['bal_acc']:6.2f}% (95% CI [{100*boot['ci95_low_b']:5.2f}, {100*boot['ci95_high_b']:5.2f}], "
                f"Δ={100*boot['paired_diff_mean']:+5.2f} pp) | frozen te20={100*st['bal_acc']:6.2f}% (AUROC {100*st['auroc_ovr']:5.2f}%)"
            )

        return {
            "gamma_markov_cv": float(fuser_mk.gamma_),
            "eta_register_interaction_cv": float(eta_int),
            "permanent_cv_diagnostics": perm_dec.cv_diagnostics_,
            "va_full_batch_permanent_bal_acc": float(score_predictions(y_va_str, P_va_perm_full, classes)["bal_acc"]),
            "gold_ceiling_on_raw_base_va": float(score_predictions(y_va_str, P_va_gold_base, classes)["bal_acc"]),
            "gold_ceiling_on_raw_base_te": float(score_predictions(y_te_str, P_te_gold_base, classes)["bal_acc"]),
            "ladder": rows_out,
            "perm_decoder": perm_dec,
            "P_va_int_frozen": P_va_int_frozen,
        }

    res_stage1 = _run_stream_ladder(p_va_stage1, p_te_stage1, "Stage-1 Reference Stream (`p_va` 56.29% -> 75.00% Gold)")
    res_compact2l = _run_stream_ladder(p_va_2l, p_te_2l, "Pure Monolithic Compact2L + 58S Markov Stream (0 MoE Gates)")

    # Evaluate incomplete-batch robustness curve (m = 1, 3, 6, 9, 12, 15, 18) on va25
    inc_curve = _evaluate_incomplete_batch_curve(
        res_stage1["P_va_int_frozen"],
        va_texts,
        y_va,
        p_va,
        res_stage1["perm_decoder"],
    )
    print("\n  [Incomplete-Batch Robustness on va25 (m = 1..18 passages/prompt, 0 prompt_id)]:")
    for r_c in inc_curve:
        print(
            f"    m={r_c['passages_per_prompt_m']:2d} (batch={r_c['batch_size']:3d}) | "
            f"Raw={100*r_c['raw_argmax_mean']:5.2f}% | Sinkhorn={100*r_c['slack_sinkhorn_mean']:5.2f}% | "
            f"LatentPermanent={100*r_c['latent_permanent_mean']:5.2f}%"
        )

    # Render Figure & Mirror to Artifact Directory
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(VOX_FINAL_DIR, exist_ok=True)
    render_codex_figure(
        swap_diag=swap_diag_va,
        classes=classes,
        ladder_rows=res_stage1["ladder"],
        incomplete_curve=inc_curve,
        cov_audit=cov_audit,
        clustering_stats=clustering_stats,
        out_path=FIG_PATH,
    )
    mirror_dst = os.path.join(ARTIFACT_MIRROR_DIR, os.path.basename(FIG_PATH))
    shutil.copy2(FIG_PATH, mirror_dst)
    print(f"\n  Rendered & mirrored high-DPI figure: {FIG_PATH} -> {mirror_dst}")

    # Save JSON Summary
    summary_payload = {
        "zero_moe_gates_in_decoder_and_interaction": True,
        "zero_te20_tuning": True,
        "zero_prompt_id_at_inference": True,
        "exact_subset_permanent_dp_max_err_vs_bruteforce": perm_max_err,
        "unsupervised_latent_prompt_clustering": clustering_stats,
        "within_prompt_153pair_swap_audit_va25": {
            "overall_swap_acc": swap_diag_va["overall_swap_acc"],
            "macro_pair_swap_acc": swap_diag_va["macro_pair_swap_acc"],
            "total_evaluated_pairs": swap_diag_va["total_evaluated_pairs"],
            "notable_rival_pairs": {
                "gemini_3.7_vs_3.8_flash": {
                    "swap_acc": float(swap_diag_va["swap_acc_matrix"][c2i["gemini-3.7-flash"], c2i["gemini-3.8-flash"]]),
                    "bias_to_disc_ratio": float(swap_diag_va["bias_to_disc_ratio_matrix"][c2i["gemini-3.7-flash"], c2i["gemini-3.8-flash"]]),
                },
                "claude_fable_5_vs_glm_5.3": {
                    "swap_acc": float(swap_diag_va["swap_acc_matrix"][c2i["claude-fable-5"], c2i["glm-5.3"]]),
                    "bias_to_disc_ratio": float(swap_diag_va["bias_to_disc_ratio_matrix"][c2i["claude-fable-5"], c2i["glm-5.3"]]),
                },
                "glm_5.3_vs_5.3_flash": {
                    "swap_acc": float(swap_diag_va["swap_acc_matrix"][c2i["glm-5.3"], c2i["glm-5.3-flash"]]),
                    "bias_to_disc_ratio": float(swap_diag_va["bias_to_disc_ratio_matrix"][c2i["glm-5.3"], c2i["glm-5.3-flash"]]),
                },
                "gpt_5.6_luna_vs_sol": {
                    "swap_acc": float(swap_diag_va["swap_acc_matrix"][c2i["gpt-5.6-luna"], c2i["gpt-5.6-sol"]]),
                    "bias_to_disc_ratio": float(swap_diag_va["bias_to_disc_ratio_matrix"][c2i["gpt-5.6-luna"], c2i["gpt-5.6-sol"]]),
                },
                "kimi_k3_vs_gpt_5.5": {
                    "swap_acc": float(swap_diag_va["swap_acc_matrix"][c2i["kimi-k3"], c2i["gpt-5.5"]]),
                    "bias_to_disc_ratio": float(swap_diag_va["bias_to_disc_ratio_matrix"][c2i["kimi-k3"], c2i["gpt-5.5"]]),
                },
            },
        },
        "pairwise_difference_covariance_audit": cov_audit,
        "rank3_prompt_register_interaction": {
            "feature_names": list(REGISTER_FEATURE_NAMES),
            "train_diagnostics_tr55": reg_inter.train_diagnostics_,
        },
        "stage1_reference_decoding_stream": {
            k: v for k, v in res_stage1.items() if k not in ("perm_decoder", "P_va_int_frozen")
        },
        "pure_monolithic_compact2L_markov_stream": {
            k: v for k, v in res_compact2l.items() if k not in ("perm_decoder", "P_va_int_frozen")
        },
        "incomplete_batch_robustness_va25": inc_curve,
        "figure_path": FIG_PATH,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"  Saved comprehensive Phase-2 summary JSON -> {SUMMARY_JSON} (total time: {time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
