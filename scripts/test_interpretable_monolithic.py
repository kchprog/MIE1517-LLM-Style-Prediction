"""
Mathematical Invariant Verification & 55-Shard (`N = 270,528`) Prompt-Disjoint Real-Data Benchmark
for `InterpretableCanonicalVoiceClassifier` (`src/ntl_ext/interpretable_monolithic_voice.py`).

Run:
    $env:PYTHONPATH="src"; py -3.11 -u scripts/test_interpretable_monolithic.py
"""

from __future__ import annotations

import gc
import glob
import os
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import psutil
from scipy.linalg import solve
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from ntl_ext.config_data import get_labs
from ntl_ext.interpretable_monolithic_voice import (
    InterpretableCanonicalVoiceClassifier,
    VoiceGuardedObliqueProjector,
)


POOL_DIR_DEFAULT = (
    r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\pool_270k_q8"
)
SUMMARY_JSON_PATH = os.path.join("results", "vox_v2_final", "interpretable_monolithic_summary.json")


def _rss_gb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# Part 1: Mathematical & Zero-Leakage Invariant Suite
# ---------------------------------------------------------------------------


def test_exact_additive_decomposition() -> None:
    print("[Test 1/5] Checking exact 4-term & per-axis additive log-posterior decomposition...")
    rng = np.random.default_rng(123)
    C, d, P = 6, 48, 45
    means = rng.normal(0.0, 1.1, size=(C, d))
    prompt_vecs = rng.normal(0.0, 1.8, size=(P, d))
    scales = np.linspace(0.45, 1.75, C)

    X_list, y_list, p_list, l_list = [], [], [], []
    for p in range(P):
        for c in range(C):
            tl = float(rng.integers(38, 280))
            noise = rng.normal(0.0, scales[c] * np.sqrt(1.0 + 35.0 / tl), size=d)
            X_list.append(means[c] + prompt_vecs[p] + noise)
            y_list.append(c)
            p_list.append(p)
            l_list.append(tl)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    prompts = np.asarray(p_list, dtype=np.int64)
    tok_len = np.asarray(l_list, dtype=np.float64)

    clf = InterpretableCanonicalVoiceClassifier(
        r_canonical=10,
        lambda_prompt=1.5,
        pre_norm="none",
        use_balanced_offset=True,
        calibrate_temperature=True,
        use_length_scaling=True,
    ).fit(X, y, prompt_ids=prompts, tok_len=tok_len)

    X_eval = rng.normal(0.0, 1.5, size=(19, d)).astype(np.float32)
    L_eval = rng.integers(40, 260, size=19).astype(np.float64)

    for tag, tl_arg in [("fixed_ref_len", None), ("variable_tok_len", L_eval)]:
        exp = clf.explain_prediction(X_eval, tok_len=tl_arg)
        sum_4terms = (
            exp["centroid_term"]
            + exp["anisotropic_shape_term"]
            + exp["volume_penalty_term"]
            + exp["prior_offset_term"]
        )
        dec_scores = clf.decision_function(X_eval, tok_len=tl_arg)
        log_probs = clf.predict_log_proba(X_eval, tok_len=tl_arg)

        err_logit = float(np.max(np.abs(sum_4terms - dec_scores)))
        # Sum of 4 terms equals log_proba up to per-sample normalizing partition constant
        diff_vs_logp = sum_4terms - log_probs
        const_spread = float(np.max(np.max(diff_vs_logp, axis=1) - np.min(diff_vs_logp, axis=1)))
        err_logp = float(np.max(np.abs((sum_4terms - logsumexp(sum_4terms, axis=1, keepdims=True)) - log_probs)))
        err_axes = float(
            np.max(np.abs((exp["per_axis_contributions"].sum(axis=-1) + exp["prior_offset_term"]) - dec_scores))
        )
        print(
            f"  [{tag}] max|4terms - logit|={err_logit:.2e} | "
            f"max_class_spread(4terms - log_proba)={const_spread:.2e} | "
            f"max|per_axis_sum - logit|={err_axes:.2e}"
        )
        assert err_logit < 1e-5, f"4-term sum != decision_function ({err_logit})"
        assert const_spread < 1e-5, f"4-term sum != log_proba + const ({const_spread})"
        assert err_logp < 1e-5, f"logsumexp normalized 4-term sum != log_proba ({err_logp})"
        assert err_axes < 1e-5, f"per_axis_contributions sum != decision_function ({err_axes})"


def test_chernoff_zero_mean_sibling_separation() -> None:
    print("[Test 2/5] Checking Chernoff separation of zero-mean-difference / variance-differing siblings...")
    rng = np.random.default_rng(777)
    d = 36
    C = 4
    n_prompts = 140
    # Classes 0 and 1 ("glm-5.3" vs "glm-5.3-flash") have IDENTICAL population means == 0!
    # They differ ONLY in second-order variance along axes 4..9 (collapsed 0.12 vs broad 3.80),
    # which are strictly orthogonal to the mean-difference axes 0..1 of classes 2 and 3!
    true_means = np.zeros((C, d), dtype=np.float64)
    true_means[2, 0] = 2.8
    true_means[3, 1] = 2.8

    class_stds = np.ones((C, d), dtype=np.float64)
    class_stds[0, 4:10] = np.sqrt(0.10)  # RLHF variance-collapsed sibling
    class_stds[1, 4:10] = np.sqrt(3.80)  # Broad-temperature sibling

    def _sample_split(seed_offset: int, n_p: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r_loc = np.random.default_rng(777 + seed_offset)
        p_shifts = r_loc.normal(0.0, 1.2, size=(n_p, d))
        p_shifts[:, 4:10] *= 0.15  # clean stylistic variance subspace
        xs, ys, ps = [], [], []
        for p in range(n_p):
            for c in range(C):
                xs.append(true_means[c] + p_shifts[p] + r_loc.normal(0.0, class_stds[c]))
                ys.append(c)
                ps.append(p)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_tr, y_tr, p_tr = _sample_split(1, n_prompts)
    X_va, y_va, _ = _sample_split(2, 100)
    c_names = ["glm-5.3-flash", "glm-5.3", "claude-opus-5", "gpt-6-astra"]

    # Baseline: Pure 3-D Reduced-Rank Fisher Mean-Only Homoscedastic Classifier (qda_shrinkage=1.0 -> Sigma_c = I)
    clf_fisher_homo = InterpretableCanonicalVoiceClassifier(
        r_canonical=3,
        lambda_prompt=1.0,
        pre_norm="none",
        qda_shrinkage=1.0,
        use_balanced_offset=False,
        calibrate_temperature=False,
        use_length_scaling=False,
    ).fit(X_tr, y_tr, prompt_ids=p_tr, class_names=c_names)

    # Monolithic Chernoff-Fisher Canonical QDA (r = 8: Fisher mean axes + Chernoff variance-contrast axes!)
    clf_chernoff = InterpretableCanonicalVoiceClassifier(
        r_canonical=8,
        lambda_prompt=1.0,
        pre_norm="none",
        qda_shrinkage=0.08,
        use_balanced_offset=True,
        calibrate_temperature=False,
        use_length_scaling=False,
    ).fit(X_tr, y_tr, prompt_ids=p_tr, class_names=c_names)

    sib_mask = np.isin(y_va, [0, 1])
    pred_homo_sib = clf_fisher_homo.decision_function(X_va[sib_mask])[:, :2].argmax(axis=1)
    pred_chern_sib = clf_chernoff.decision_function(X_va[sib_mask])[:, :2].argmax(axis=1)
    acc_homo = float(accuracy_score(y_va[sib_mask], pred_homo_sib))
    acc_chern = float(accuracy_score(y_va[sib_mask], pred_chern_sib))

    # Verify Chernoff subspace explicitly captured axes 4..9
    W_norm = clf_chernoff.W_canonical_ / np.maximum(np.linalg.norm(clf_chernoff.W_canonical_, axis=0, keepdims=True), 1e-12)
    energy_on_het_axes = float(np.mean(np.sum(W_norm[4:10, :] ** 2, axis=1)))
    print(
        f"  Zero-mean sibling pairwise acc: Homoscedastic Fisher={acc_homo:.4f} -> "
        f"Chernoff-Fisher QDA={acc_chern:.4f} (+{100.0*(acc_chern-acc_homo):.1f} pp) | "
        f"r_fisher={clf_chernoff.r_fisher_}, r_chernoff={clf_chernoff.r_chernoff_} | "
        f"het-subspace capture={energy_on_het_axes:.3f}"
    )
    assert clf_chernoff.r_chernoff_ >= 4, "Expected active Chernoff variance-contrast axes!"
    assert acc_chern >= 0.88 and (acc_chern - acc_homo) >= 0.30, (
        f"Chernoff QDA failed to separate zero-mean variance-differing siblings: {acc_chern:.4f} vs {acc_homo:.4f}"
    )


def test_oblique_projector_and_length_monotonicity() -> None:
    print("[Test 3/5] Checking Voice-Guarded Oblique Projector & Length-Scaling Monotonicity...")
    rng = np.random.default_rng(2026)
    d = 40
    Q_rand, _ = np.linalg.qr(rng.standard_normal((d, 10)))
    H_true = Q_rand[:, :4]
    # Construct prompt subspace S obliquely correlated with H_true at cos(theta) = 0.50!
    cos_t = 0.50
    sin_t = np.sqrt(1.0 - cos_t * cos_t)
    S_true = np.hstack([cos_t * Q_rand[:, :3] + sin_t * Q_rand[:, 4:7], Q_rand[:, 7:9]])

    proj = VoiceGuardedObliqueProjector(max_cos_angle=0.95, ridge=0.0).fit(H_true, S_true)
    err_topic = float(np.linalg.norm(proj.apply_left(S_true)))
    err_voice = float(np.linalg.norm(proj.apply_left(H_true) - H_true))
    # Compare against naive orthogonal PCA stripping P_S^perp
    S_orth, _ = np.linalg.qr(S_true, mode="reduced")
    orth_voice_distortion = float(np.linalg.norm((H_true - S_orth @ (S_orth.T @ H_true)) - H_true))
    X_test = rng.standard_normal((25, d))
    EX = proj.transform(X_test)
    err_idemp = float(np.linalg.norm(proj.transform(EX) - EX))
    print(
        f"  Oblique Projector: ||E S||={err_topic:.2e}, ||E H - H||={err_voice:.2e} "
        f"(vs Orthogonal PCA voice distortion={orth_voice_distortion:.3f}), idempotence={err_idemp:.2e}"
    )
    assert err_topic < 1e-11 and err_voice < 1e-11 and err_idemp < 1e-11

    # Length-scaling monotonicity verification
    C = 5
    X_l = rng.normal(0.0, 1.2, size=(300, 24)).astype(np.float32)
    y_l = np.tile(np.arange(C), 60).astype(np.int64)
    p_l = np.repeat(np.arange(60), C).astype(np.int64)
    tl_l = rng.integers(35, 320, size=300).astype(np.float64)
    for c in range(C):
        X_l[y_l == c, c] += 2.2

    clf = InterpretableCanonicalVoiceClassifier(
        r_canonical=8,
        pre_norm="none",
        use_length_scaling=True,
        default_tok_noise_frac=0.30,
    ).fit(X_l, y_l, prompt_ids=p_l, tok_len=tl_l)
    assert clf.sigma_tok_sq_ > 0.0

    L_grid = np.array([40.0, 70.0, 115.0, 185.0, 280.0], dtype=np.float64)
    x_probe = np.repeat((X_l[0:1] + 0.75), len(L_grid), axis=0)
    exp_l = clf.explain_prediction(x_probe, tok_len=L_grid)

    for c in range(C):
        sigs = clf.class_covariance(c, tok_len=L_grid)  # (5, r, r)
        vols = exp_l["volume_penalty_term"][:, c]       # -0.5 * beta * log|Sigma_c(L)|
        quad_pens = -(exp_l["centroid_term"][:, c] + exp_l["anisotropic_shape_term"][:, c])
        for i in range(len(L_grid) - 1):
            min_eig_diff = float(np.min(np.linalg.eigvalsh(sigs[i] - sigs[i + 1])))
            assert min_eig_diff > 0.0, f"Expected Sigma_c({L_grid[i]}) > Sigma_c({L_grid[i+1]}), min_eig={min_eig_diff}"
            assert vols[i] < vols[i + 1], f"Expected volume penalty term to increase with L: {vols}"
            assert quad_pens[i] < quad_pens[i + 1], f"Expected Mahalanobis quadratic penalty to sharpen with L: {quad_pens}"
    print(
        f"  Length Monotonicity verified across L={L_grid.tolist()}: "
        f"Sigma_c(40) > ... > Sigma_c(280), vol_term(c=0)={np.round(exp_l['volume_penalty_term'][:, 0], 3).tolist()}"
    )


def test_streaming_equivalence_and_zero_leakage_audit() -> None:
    print("[Test 4/5] Checking fit() vs fit_streaming() equivalence & zero-leakage source audit...")
    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 1.0, size=(240, 32)).astype(np.float32)
    y = np.tile(np.arange(6), 40).astype(np.int64)
    p = np.repeat(np.arange(40), 6).astype(np.int64)
    tl = rng.integers(45, 240, size=240).astype(np.float64)
    for c in range(6):
        X[y == c, c * 2] += 1.9

    clf_mem = InterpretableCanonicalVoiceClassifier(r_canonical=9, pre_norm="tanh4", chunk_size=64).fit(
        X, y, prompt_ids=p, tok_len=tl
    )

    def _stream():
        for i0 in range(0, len(X), 53):
            i1 = min(i0 + 53, len(X))
            yield X[i0:i1], y[i0:i1], p[i0:i1], tl[i0:i1]

    clf_str = InterpretableCanonicalVoiceClassifier(r_canonical=9, pre_norm="tanh4", chunk_size=64).fit_streaming(
        _stream, n_classes=6, d=32
    )
    max_diff_p = float(np.max(np.abs(clf_mem.predict_proba(X[:25], tok_len=tl[:25]) - clf_str.predict_proba(X[:25], tok_len=tl[:25]))))
    print(f"  max|predict_proba(fit) - predict_proba(fit_streaming)| = {max_diff_p:.2e}")
    assert max_diff_p < 1e-7, f"fit vs fit_streaming mismatch: {max_diff_p}"

    # Programmatic audit for forbidden holdout identifiers & MoE routing modules
    forbidden_tokens = ["te_" + "idx", "te" + "20", "p_" + "te"]
    owned_files = [
        os.path.join("src", "ntl_ext", "interpretable_monolithic_voice.py"),
        os.path.join("scripts", "test_interpretable_monolithic.py"),
        os.path.join("docs", "interpretable_non_moe_methods.md"),
    ]
    for fpath in owned_files:
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read()
        for tok in forbidden_tokens:
            assert tok not in txt, f"Forbidden holdout reference {tok!r} found in {fpath}!"
    print("  Source audit passed: 0 forbidden holdout tokens across all 3 owned files.")


# ---------------------------------------------------------------------------
# Part 2: Streaming Baselines & Real 55-Shard (`N = 270,528`) Open-Pool Benchmark
# ---------------------------------------------------------------------------


class StreamingNaiveLWLDA:
    """
    Exact 2-pass low-RAM streaming Pooled Ledoit-Wolf Shrinkage LDA on full `d = 5,120` features
    (no prompt absorption, empirical class priors — standard homoscedastic LW-LDA baseline).
    Peak buffer: one `(d, d)` float32/float64 covariance matrix (~105-210 MB at d = 5,120).
    """

    def __init__(self) -> None:
        self.g_mean_: Optional[np.ndarray] = None
        self.g_inv_std_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.alpha_lw_: float = 0.0

    def fit_streaming(
        self,
        chunk_iter_fn: Callable[[], Iterable[Tuple[Any, ...]]],
        n_classes: int,
        d: int,
    ) -> "StreamingNaiveLWLDA":
        n_all = 0
        s1 = np.zeros(d, dtype=np.float64)
        s2 = np.zeros(d, dtype=np.float64)
        cls_cnt = np.zeros(n_classes, dtype=np.int64)
        s1_cls = np.zeros((n_classes, d), dtype=np.float64)

        for item in chunk_iter_fn():
            X_ch, y_ch = np.asarray(item[0], dtype=np.float64), np.asarray(item[1], dtype=np.int64)
            n_all += len(X_ch)
            s1 += X_ch.sum(axis=0)
            s2 += np.einsum("ij,ij->j", X_ch, X_ch)
            cls_cnt += np.bincount(y_ch, minlength=n_classes)
            for c in np.unique(y_ch):
                s1_cls[int(c)] += X_ch[y_ch == c].sum(axis=0)

        gm = s1 / max(n_all, 1)
        gvar = np.maximum(s2 / max(n_all, 1) - gm * gm, 1e-12)
        gis = 1.0 / np.sqrt(gvar)
        self.g_mean_ = gm.astype(np.float32)
        self.g_inv_std_ = gis.astype(np.float32)

        priors = np.maximum(cls_cnt.astype(np.float64), 1.0) / max(n_all, 1)
        means = np.zeros((n_classes, d), dtype=np.float64)
        for c in range(n_classes):
            if cls_cnt[c] > 0:
                means[c] = ((s1_cls[c] / float(cls_cnt[c])) - gm) * gis
        means32 = means.astype(np.float32)

        # Accumulate pooled within-class scatter in float32 (105 MB at d = 5,120) + exact 4th-moment beta
        S_pool32 = np.zeros((d, d), dtype=np.float32)
        beta_sum = 0.0
        for item in chunk_iter_fn():
            X_ch = np.asarray(item[0], dtype=np.float32)
            y_ch = np.asarray(item[1], dtype=np.int64)
            Xc = (X_ch - self.g_mean_) * self.g_inv_std_ - means32[y_ch]
            S_pool32 += Xc.T @ Xc
            rsq = np.einsum("ij,ij->i", Xc, Xc, dtype=np.float64)
            beta_sum += float(np.dot(rsq, rsq))
            del Xc

        S_pool32 /= float(max(n_all, 1))
        tr_s = float(np.trace(S_pool32, dtype=np.float64))
        mu_lw = max(tr_s / float(d), 1e-8)
        tr_s2 = float(np.sum(S_pool32.astype(np.float64) ** 2))
        delta = (tr_s2 - (tr_s * tr_s) / float(d)) / float(d)
        if delta > 1e-12:
            beta = (1.0 / (float(d) * float(n_all))) * (beta_sum / float(n_all) - tr_s2)
            alpha = float(np.clip(beta / delta, 1e-3, 1.0))
        else:
            alpha = 1.0
        self.alpha_lw_ = alpha

        S_pool32 *= np.float32(1.0 - alpha)
        S_pool32[np.diag_indices(d)] += np.float32(alpha * mu_lw + 1e-6)
        coef = solve(S_pool32, means32.T, assume_a="pos", overwrite_a=True).T.astype(np.float64)
        del S_pool32
        intercept = -0.5 * np.sum(means * coef, axis=1) + np.log(np.maximum(priors, 1e-12))
        self.coef_ = coef.astype(np.float32)
        self.intercept_ = intercept.astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.g_mean_ is not None and self.g_inv_std_ is not None and self.coef_ is not None and self.intercept_ is not None
        Xs = (np.asarray(X, dtype=np.float32) - self.g_mean_) * self.g_inv_std_
        lg = (Xs @ self.coef_.T + self.intercept_[None, :]).astype(np.float64)
        lg -= logsumexp(lg, axis=1, keepdims=True)
        return np.exp(lg)


def _dequant_shard_L5_L23(shard_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read-only dequantization of `L5 + L23` (`q8 * (sc / 127.0)`) from one `.npz` shard."""
    with np.load(shard_path, allow_pickle=True) as d:
        n_rows = len(d["tok_len"])
        X = np.empty((n_rows, 5120), dtype=np.float32)
        X[:, :2560] = d["L_L5_q8"]
        X[:, :2560] *= (d["L_L5_sc"].astype(np.float32) / np.float32(127.0))
        X[:, 2560:] = d["L_L23_q8"]
        X[:, 2560:] *= (d["L_L23_sc"].astype(np.float32) / np.float32(127.0))
        models = d["model"].astype(str)
        prompts = d["prompt_canon"].astype(str)
        tok_len = d["tok_len"].astype(np.float64)
    return X, models, prompts, tok_len


def _compute_eval_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    tok_len: np.ndarray,
    prompts: np.ndarray,
    classes: Sequence[str],
    labs: np.ndarray,
) -> Dict[str, Any]:
    C = len(classes)
    preds = np.argmax(probs, axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    macro_auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))

    # Marginalized 6-Lab Balanced Accuracy
    uniq_labs = sorted(np.unique(labs).tolist())
    lab_to_id = {lb: i for i, lb in enumerate(uniq_labs)}
    cls_lab_id = np.array([lab_to_id[str(lb)] for lb in labs], dtype=np.int64)
    y_lab_true = cls_lab_id[y_true]
    lab_probs = np.column_stack([probs[:, cls_lab_id == li].sum(axis=1) for li in range(len(uniq_labs))])
    lab_bal_acc = float(balanced_accuracy_score(y_lab_true, np.argmax(lab_probs, axis=1)))

    # Attractor Skew max|PredCnt - TrueCnt|:
    # 1. Raw across entire evaluation slice
    true_cnts = np.bincount(y_true, minlength=C)
    pred_cnts = np.bincount(preds, minlength=C)
    raw_skew = int(np.max(np.abs(pred_cnts - true_cnts)))

    # 2. On complete 18-way mirror prompts inside held-out set (where TrueCnt_c == P_complete for all 18 classes!)
    _, p_inv, p_cnt = np.unique(prompts, return_inverse=True, return_counts=True)
    dense18_mask = p_cnt[p_inv] == C
    if int(np.sum(dense18_mask)) >= C * 5:
        tc_18 = np.bincount(y_true[dense18_mask], minlength=C)
        pc_18 = np.bincount(preds[dense18_mask], minlength=C)
        dense18_skew = int(np.max(np.abs(pc_18 - tc_18)))
        dense18_bal_acc = float(balanced_accuracy_score(y_true[dense18_mask], preds[dense18_mask]))
        n_dense18 = int(np.sum(dense18_mask))
    else:
        tc_18 = true_cnts
        pc_18 = pred_cnts
        dense18_skew = raw_skew
        dense18_bal_acc = bal_acc
        n_dense18 = len(y_true)

    # 3. Class-balanced expected count skew (reweighting each true class equally to N_eval / 18)
    n_per_cls_eq = float(len(y_true)) / float(C)
    eq_pred_cnts = np.zeros(C, dtype=np.float64)
    for c in range(C):
        cm = y_true == c
        if np.any(cm):
            eq_pred_cnts += (n_per_cls_eq / float(np.sum(cm))) * np.bincount(preds[cm], minlength=C)
    class_balanced_skew = float(np.max(np.abs(eq_pred_cnts - n_per_cls_eq)))

    # Intra-Lab Sibling Conditional Accuracy (across multi-model labs: Anthropic, Google, OpenAI, ZAI)
    sib_accs: List[float] = []
    for li, lb in enumerate(uniq_labs):
        members = np.where(cls_lab_id == li)[0]
        if len(members) >= 2:
            m_in_lab = np.isin(y_true, members)
            if np.any(m_in_lab):
                sub_probs = probs[m_in_lab][:, members]
                sub_pred = members[np.argmax(sub_probs, axis=1)]
                # Class-balanced intra-lab sibling recall
                sib_accs.append(float(balanced_accuracy_score(y_true[m_in_lab], sub_pred)))
    intra_lab_sibling_acc = float(np.mean(sib_accs)) if sib_accs else bal_acc

    # Specific diagnosed rival pairs & short-passage (< 65 words ~ <= 84 BPE tokens) accuracy
    c2i = {str(c): i for i, c in enumerate(classes)}

    def _pair_bal_acc(group_a: Sequence[str], group_b: Sequence[str]) -> float:
        ia = [c2i[nm] for nm in group_a if nm in c2i]
        ib = [c2i[nm] for nm in group_b if nm in c2i]
        if not ia or not ib:
            return float("nan")
        mask = np.isin(y_true, ia + ib)
        if not np.any(mask):
            return float("nan")
        yt_bin = np.isin(y_true[mask], ib).astype(np.int64)
        pa = probs[mask][:, ia].max(axis=1)
        pb = probs[mask][:, ib].max(axis=1)
        return float(balanced_accuracy_score(yt_bin, (pb > pa).astype(np.int64)))

    short_mask = tok_len <= 84.0  # ~65 words at ~1.3 BPE tokens/word
    short_bal_acc = (
        float(balanced_accuracy_score(y_true[short_mask], preds[short_mask]))
        if int(np.sum(short_mask)) >= C
        else float("nan")
    )

    # Length quartile progression
    q_edges = np.percentile(tok_len, [0, 25, 50, 75, 100])
    quartile_stats = []
    for qi in range(4):
        lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
        qm = (tok_len >= lo) & (tok_len <= hi if qi == 3 else tok_len < hi)
        if int(np.sum(qm)) >= C:
            p_sub = probs[qm]
            s_part = np.partition(p_sub, -2, axis=1)
            margin = float(np.mean(s_part[:, -1] - s_part[:, -2]))
            err_m = preds[qm] != y_true[qm]
            same_lab_err = float(np.mean((y_lab_true[qm] == cls_lab_id[preds[qm]]) & err_m))
            cross_lab_err = float(np.mean((y_lab_true[qm] != cls_lab_id[preds[qm]]) & err_m))
            quartile_stats.append(
                {
                    "quartile": int(qi + 1),
                    "tok_len_range": [round(lo, 1), round(hi, 1)],
                    "n_samples": int(np.sum(qm)),
                    "bal_acc": float(balanced_accuracy_score(y_true[qm], preds[qm])),
                    "top1_top2_prob_margin": margin,
                    "intra_lab_error_rate": same_lab_err,
                    "cross_lab_error_rate": cross_lab_err,
                }
            )

    return {
        "bal_acc": bal_acc,
        "macro_auroc": macro_auroc,
        "lab_bal_acc": lab_bal_acc,
        "intra_lab_sibling_acc": intra_lab_sibling_acc,
        "dense18_bal_acc": dense18_bal_acc,
        "dense18_attractor_skew_max_abs": dense18_skew,
        "dense18_n_samples": n_dense18,
        "dense18_true_counts": tc_18.tolist(),
        "dense18_pred_counts": pc_18.tolist(),
        "class_balanced_attractor_skew": class_balanced_skew,
        "unbalanced_pool_raw_skew": raw_skew,
        "full_val_true_counts": true_cnts.tolist(),
        "full_val_pred_counts": pred_cnts.tolist(),
        "short_passage_lt65w_bal_acc": short_bal_acc,
        "rival_pair_bal_acc": {
            "gemini_3.7_vs_3.8_flash": _pair_bal_acc(["gemini-3.7-flash"], ["gemini-3.8-flash"]),
            "glm_5.3_vs_5.3_flash": _pair_bal_acc(["glm-5.3"], ["glm-5.3-flash"]),
            "gpt_5.6_luna_vs_sol": _pair_bal_acc(["gpt-5.6-luna"], ["gpt-5.6-sol"]),
            "claude_fable_5_vs_glm_5.3_family": _pair_bal_acc(["claude-fable-5"], ["glm-5.3", "glm-5.3-flash"]),
            "kimi_k3_vs_gpt_5.5_sink": _pair_bal_acc(["kimi-k3"], ["gpt-5.5"]),
        },
        "length_quartiles": quartile_stats,
    }


def run_real_270k_prompt_disjoint_benchmark(pool_dir: str = POOL_DIR_DEFAULT) -> Dict[str, Any]:
    print(f"\n[Test 5/5] Running Real 55-Shard Prompt-Disjoint Benchmark from {pool_dir} ...")
    shard_files = sorted(glob.glob(os.path.join(pool_dir, "pool_s*_q8.npz")))
    if len(shard_files) < 55:
        raise FileNotFoundError(f"Expected 55 pool shards in {pool_dir}, found {len(shard_files)}")

    # Stratified 45-train / 10-val shard split spanning complete 18-way dense mirrors (s00) through sparse tail prompts!
    val_shard_indices = [0, 6, 12, 18, 24, 30, 36, 42, 47, 52]
    val_set_idx = set(val_shard_indices)
    train_shard_indices = [i for i in range(len(shard_files)) if i not in val_set_idx]

    # Fast metadata scan (< 0.4s) to establish sorted 18 classes & enforce 100% prompt-disjointness
    t_meta = time.time()
    train_prompts: set[str] = set()
    class_set: set[str] = set()
    n_train_rows = 0
    for si in train_shard_indices:
        with np.load(shard_files[si], allow_pickle=True) as d:
            p_arr = d["prompt_canon"].astype(str)
            m_arr = d["model"].astype(str)
            n_train_rows += len(m_arr)
            train_prompts.update(p_arr.tolist())
            class_set.update(np.unique(m_arr).tolist())

    classes = sorted(class_set)
    C = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    labs = get_labs(classes)

    val_prompts: set[str] = set()
    n_val_kept = 0
    n_val_dropped_boundary = 0
    for si in val_shard_indices:
        with np.load(shard_files[si], allow_pickle=True) as d:
            p_arr = d["prompt_canon"].astype(str)
            keep = np.array([p not in train_prompts for p in p_arr], dtype=bool)
            n_val_kept += int(np.sum(keep))
            n_val_dropped_boundary += int(np.sum(~keep))
            val_prompts.update(p_arr[keep].tolist())

    assert len(train_prompts & val_prompts) == 0, "Prompt overlap detected between train and val!"
    print(
        f"  Split verified ({time.time()-t_meta:.2f}s): {len(train_shard_indices)} train shards "
        f"({n_train_rows:,} passages, {len(train_prompts):,} prompts) vs {len(val_shard_indices)} held-out shards "
        f"({n_val_kept:,} passages, {len(val_prompts):,} prompts, dropped {n_val_dropped_boundary} boundary rows, "
        f"prompt_overlap=0) | RSS={_rss_gb():.2f} GB"
    )

    peak_rss_gb = _rss_gb()

    def _train_stream() -> Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        nonlocal peak_rss_gb
        for si in train_shard_indices:
            X_sh, m_sh, p_sh, tl_sh = _dequant_shard_L5_L23(shard_files[si])
            y_sh = np.array([c2i[m] for m in m_sh], dtype=np.int64)
            peak_rss_gb = max(peak_rss_gb, _rss_gb())
            yield X_sh, y_sh, p_sh, tl_sh
            del X_sh, m_sh, p_sh, tl_sh, y_sh

    # ── 1. Fit Full 5,120-D Streaming Naive LW-LDA Baseline ──
    t0 = time.time()
    naive_lda = StreamingNaiveLWLDA().fit_streaming(_train_stream, n_classes=C, d=5120)
    t_naive = time.time() - t0
    peak_rss_gb = max(peak_rss_gb, _rss_gb())
    print(f"  [1/3] Fit Naive_LW_LDA (5,120-D, alpha_LW={naive_lda.alpha_lw_:.4f}) in {t_naive:.1f}s | Peak RSS={peak_rss_gb:.2f} GB")
    naive_by_shard: Dict[int, np.ndarray] = {}
    for si in val_shard_indices:
        X_sh, _, p_sh, _ = _dequant_shard_L5_L23(shard_files[si])
        keep = np.array([p not in train_prompts for p in p_sh], dtype=bool)
        if np.any(keep):
            naive_by_shard[si] = naive_lda.predict_proba(X_sh[keep]).astype(np.float32)
        del X_sh, p_sh, keep
    del naive_lda
    gc.collect()

    # ── 2. Fit Single Monolithic InterpretableCanonicalVoiceClassifier (`r = 24`: 17 Fisher + 7 Chernoff) ──
    t1 = time.time()
    mono_clf = InterpretableCanonicalVoiceClassifier(
        r_canonical=24,
        lambda_prompt=1.0,
        pre_norm="none",
        qda_shrinkage=None,
        prior_mode="uniform",
        use_balanced_offset=True,
        calibrate_temperature=True,
        use_length_scaling=True,
        mundlak_tau=3.0,
        working_dim=768,
    ).fit_streaming(_train_stream, n_classes=C, d=5120, class_names=classes)
    t_mono = time.time() - t1
    peak_rss_gb = max(peak_rss_gb, _rss_gb())
    print(
        f"  [2/3] Fit InterpretableCanonicalVoiceClassifier (r={mono_clf.r_}: "
        f"{mono_clf.r_fisher_} Fisher + {mono_clf.r_chernoff_} Chernoff, "
        f"l_ref={mono_clf.l_ref_:.1f}, f_tok={mono_clf.tok_noise_frac_:.3f}, "
        f"inv_T={mono_clf.inv_temperature_:.3f}) in {t_mono:.1f}s | Peak RSS={peak_rss_gb:.2f} GB"
    )

    # Note: Homoscedastic FWL-PLDA in the identical predictive-whitened frame (`W^T Sigma_pred W = I_24`)
    # is EXACTLY given by the 17 Fisher mean-canonical coordinates (`centroid_term` + uniform prior,
    # since `canonical_means_[:, 17:] == 0` to machine precision!). We also evaluate the `r=24`
    # Length-Heteroscedastic QDA without Balanced-Offset to isolate each analytical mechanism cleanly.

    # ── 3. Stream Held-Out Prompt-Disjoint Validation Shards Once & Score All Models ──
    t2 = time.time()
    probs_naive_list: List[np.ndarray] = []
    probs_homo_fwl_list: List[np.ndarray] = []
    probs_mono_no_off_list: List[np.ndarray] = []
    probs_mono_bal_list: List[np.ndarray] = []
    y_val_list: List[np.ndarray] = []
    tl_val_list: List[np.ndarray] = []
    p_val_list: List[np.ndarray] = []

    # Capture 2-3 real held-out close-call waterfall examples during validation streaming!
    waterfall_examples: Dict[str, Dict[str, Any]] = {}
    idx_kimi = c2i["kimi-k3"]
    idx_gpt55 = c2i["gpt-5.5"]
    idx_gem37 = c2i["gemini-3.7-flash"]
    idx_gem38 = c2i["gemini-3.8-flash"]
    idx_glm53 = c2i["glm-5.3"]
    idx_glm53f = c2i["glm-5.3-flash"]

    for si in val_shard_indices:
        X_sh, m_sh, p_sh, tl_sh = _dequant_shard_L5_L23(shard_files[si])
        keep = np.array([p not in train_prompts for p in p_sh], dtype=bool)
        if not np.any(keep):
            continue
        Xk = X_sh[keep]
        yk = np.array([c2i[m] for m in m_sh[keep]], dtype=np.int64)
        pk = p_sh[keep]
        tlk = tl_sh[keep]
        del X_sh

        p_naive = naive_by_shard[si]
        exp_sh = mono_clf.explain_prediction(Xk, tok_len=tlk)

        # Exact Homoscedastic FWL-PLDA log-posterior (centroid_term + uniform log_prior)
        assert mono_clf.log_priors_ is not None
        lg_homo = exp_sh["centroid_term"] + mono_clf.log_priors_[None, :]
        p_homo = np.exp(lg_homo - logsumexp(lg_homo, axis=1, keepdims=True))

        # Monolithic Chernoff-Fisher Length-QDA without balanced dual offset
        lg_no_off = (
            exp_sh["centroid_term"]
            + exp_sh["anisotropic_shape_term"]
            + exp_sh["volume_penalty_term"]
            + mono_clf.log_priors_[None, :]
        )
        p_no_off = np.exp(lg_no_off - logsumexp(lg_no_off, axis=1, keepdims=True))

        # Full Monolithic InterpretableCanonicalVoiceClassifier (+Balanced-Offset)
        p_bal = np.exp(exp_sh["log_proba"])

        # Check for real waterfall close-call rescues!
        pred_homo_sh = np.argmax(p_homo, axis=1)
        pred_naive_sh = np.argmax(p_naive, axis=1)
        pred_bal_sh = np.argmax(p_bal, axis=1)

        if "kimi_k3_rescued_from_gpt_5.5_sink" not in waterfall_examples:
            cand = np.where(
                (yk == idx_kimi)
                & (pred_bal_sh == idx_kimi)
                & ((pred_homo_sh == idx_gpt55) | (pred_naive_sh == idx_gpt55) | (exp_sh["centroid_term"][:, idx_gpt55] > exp_sh["centroid_term"][:, idx_kimi] - 0.5))
            )[0]
            if len(cand) > 0:
                ri = int(cand[0])
                waterfall_examples["kimi_k3_rescued_from_gpt_5.5_sink"] = _pack_waterfall_case(
                    exp_sh, ri, idx_kimi, idx_gpt55, float(tlk[ri]), str(pk[ri]), classes
                )

        if "gemini_3.7_separated_from_3.8_flash" not in waterfall_examples:
            cand = np.where(
                (yk == idx_gem37) & (pred_bal_sh == idx_gem37) & ((pred_homo_sh == idx_gem38) | (pred_naive_sh == idx_gem38))
            )[0]
            if len(cand) > 0:
                ri = int(cand[0])
                waterfall_examples["gemini_3.7_separated_from_3.8_flash"] = _pack_waterfall_case(
                    exp_sh, ri, idx_gem37, idx_gem38, float(tlk[ri]), str(pk[ri]), classes
                )

        if "glm_5.3_flash_separated_from_glm_5.3" not in waterfall_examples:
            cand = np.where(
                (yk == idx_glm53f) & (pred_bal_sh == idx_glm53f) & ((pred_homo_sh == idx_glm53) | (pred_naive_sh == idx_glm53))
            )[0]
            if len(cand) > 0:
                ri = int(cand[0])
                waterfall_examples["glm_5.3_flash_separated_from_glm_5.3"] = _pack_waterfall_case(
                    exp_sh, ri, idx_glm53f, idx_glm53, float(tlk[ri]), str(pk[ri]), classes
                )

        probs_naive_list.append(p_naive.astype(np.float32))
        probs_homo_fwl_list.append(p_homo.astype(np.float32))
        probs_mono_no_off_list.append(p_no_off.astype(np.float32))
        probs_mono_bal_list.append(p_bal.astype(np.float32))
        y_val_list.append(yk)
        tl_val_list.append(tlk)
        p_val_list.append(pk)
        peak_rss_gb = max(peak_rss_gb, _rss_gb())
        del Xk, exp_sh

    y_val = np.concatenate(y_val_list)
    tl_val = np.concatenate(tl_val_list)
    p_val = np.concatenate(p_val_list)
    P_naive = np.vstack(probs_naive_list)
    P_homo = np.vstack(probs_homo_fwl_list)
    P_no_off = np.vstack(probs_mono_no_off_list)
    P_mono = np.vstack(probs_mono_bal_list)
    t_eval = time.time() - t2
    peak_rss_gb = max(peak_rss_gb, _rss_gb())
    print(f"  [3/3] Scored {len(y_val):,} held-out prompt-disjoint passages in {t_eval:.1f}s | Peak RSS={peak_rss_gb:.2f} GB")

    res_naive = _compute_eval_metrics(y_val, P_naive, tl_val, p_val, classes, labs)
    res_homo = _compute_eval_metrics(y_val, P_homo, tl_val, p_val, classes, labs)
    res_no_off = _compute_eval_metrics(y_val, P_no_off, tl_val, p_val, classes, labs)
    res_mono = _compute_eval_metrics(y_val, P_mono, tl_val, p_val, classes, labs)

    print("\n" + "=" * 108)
    print(
        f"REAL PROMPT-DISJOINT 270k BENCHMARK (`Qwen3-4B-Base` L5+L23 | Train={n_train_rows:,} [45 sh] -> Val={len(y_val):,} [10 sh])"
    )
    print("=" * 108)
    header = (
        f"{'Method (0 MoE Gates)':44s} | {'BalAcc':>7s} | {'AUROC':>7s} | "
        f"{'Dense18Bal':>10s} | {'Skew(18w)':>9s} | {'EqSkew':>7s} | {'IntraLabSib':>11s} | {'<65w Bal':>8s}"
    )
    print(header)
    print("-" * 108)
    for name, m in [
        ("1. Naive LW-LDA (5120-D, No FWL)", res_naive),
        ("2. Homoscedastic FWL-PLDA (17-D Fisher)", res_homo),
        ("3. Monolithic Chernoff-QDA(L) (24-D, b=0)", res_no_off),
        ("4. Monolithic Chernoff-QDA(L) +BalOffset", res_mono),
    ]:
        print(
            f"{name:44s} | {m['bal_acc']:7.4f} | {m['macro_auroc']:7.4f} | "
            f"{m['dense18_bal_acc']:10.4f} | {m['dense18_attractor_skew_max_abs']:9d} | "
            f"{m['class_balanced_attractor_skew']:7.1f} | {m['intra_lab_sibling_acc']:11.4f} | "
            f"{m['short_passage_lt65w_bal_acc']:8.4f}"
        )
    print("=" * 108)

    print("\n  [Rival Pairwise Balanced Accuracies — Naive LW-LDA -> Homoscedastic FWL-PLDA -> Monolithic +BalOffset]:")
    for k_pair in res_mono["rival_pair_bal_acc"]:
        print(
            f"    {k_pair:36s}: {res_naive['rival_pair_bal_acc'][k_pair]:.4f} -> "
            f"{res_homo['rival_pair_bal_acc'][k_pair]:.4f} -> {res_mono['rival_pair_bal_acc'][k_pair]:.4f}"
        )

    print("\n  [Sample Interpretable Canonical Voice Axes (from 24-D `axis_summary()`)]:")
    ax_rep = mono_clf.axis_summary()
    for k_show in [0, 1, 2, 16, 17, 18]:
        if k_show < len(ax_rep):
            print("   ", ax_rep[k_show]["interpretation"])

    assert peak_rss_gb < 4.0, f"Exceeded 4 GB RAM budget: {peak_rss_gb:.2f} GB"
    assert res_mono["bal_acc"] > res_naive["bal_acc"], "Expected Monolithic classifier to beat Naive LW-LDA!"
    assert res_mono["bal_acc"] > res_homo["bal_acc"], "Expected Monolithic Chernoff-QDA+BalOffset to beat Homoscedastic FWL-PLDA!"
    assert res_mono["dense18_attractor_skew_max_abs"] < res_naive["dense18_attractor_skew_max_abs"], (
        "Expected Monolithic +BalOffset to reduce Broad-Attractor Skew vs Naive LW-LDA!"
    )

    extra_payload = {
        "benchmark_prompt_disjoint_270k": {
            "backbone": "Qwen/Qwen3-4B-Base",
            "views": ["L_L5", "L_L23"],
            "train_shards": train_shard_indices,
            "val_shards": val_shard_indices,
            "n_train_passages": int(n_train_rows),
            "n_val_passages": int(len(y_val)),
            "n_train_prompts": int(len(train_prompts)),
            "n_val_prompts": int(len(val_prompts)),
            "prompt_overlap_count": 0,
            "peak_rss_gb": round(peak_rss_gb, 3),
            "fit_time_naive_sec": round(t_naive, 2),
            "fit_time_monolithic_sec": round(t_mono, 2),
            "eval_time_sec": round(t_eval, 2),
            "models": {
                "Naive_LW_LDA_5120D": res_naive,
                "Homoscedastic_FWL_PLDA_17D": res_homo,
                "Monolithic_Chernoff_Fisher_QDA_24D_NoOffset": res_no_off,
                "Monolithic_Chernoff_Fisher_QDA_24D_BalancedOffset": res_mono,
            },
        },
        "real_waterfall_examples": waterfall_examples,
    }
    saved_path = mono_clf.save_summary_json(SUMMARY_JSON_PATH, extra_payload=extra_payload)
    print(f"\n  Saved compact JSON diagnostics & centroids -> {saved_path}")
    return extra_payload


def _pack_waterfall_case(
    exp_batch: Dict[str, Any],
    row_idx: int,
    true_cls: int,
    rival_cls: int,
    tok_len_val: float,
    prompt_id: str,
    classes: Sequence[str],
) -> Dict[str, Any]:
    """Extract compact 4-term & per-axis log-odds waterfall between `true_cls` and `rival_cls`."""
    c_t = float(exp_batch["centroid_term"][row_idx, true_cls])
    c_r = float(exp_batch["centroid_term"][row_idx, rival_cls])
    s_t = float(exp_batch["anisotropic_shape_term"][row_idx, true_cls])
    s_r = float(exp_batch["anisotropic_shape_term"][row_idx, rival_cls])
    v_t = float(exp_batch["volume_penalty_term"][row_idx, true_cls])
    v_r = float(exp_batch["volume_penalty_term"][row_idx, rival_cls])
    p_t = float(exp_batch["prior_offset_term"][row_idx, true_cls])
    p_r = float(exp_batch["prior_offset_term"][row_idx, rival_cls])
    ax_diff = (
        exp_batch["per_axis_contributions"][row_idx, true_cls]
        - exp_batch["per_axis_contributions"][row_idx, rival_cls]
    )
    return {
        "prompt_canon": prompt_id,
        "tok_len": tok_len_val,
        "true_model": str(classes[true_cls]),
        "rival_model": str(classes[rival_cls]),
        "true_terms": {
            "centroid_term": c_t,
            "anisotropic_shape_term": s_t,
            "volume_penalty_term": v_t,
            "prior_offset_term": p_t,
            "total_logit": float(exp_batch["total_logit"][row_idx, true_cls]),
            "posterior_prob": float(np.exp(exp_batch["log_proba"][row_idx, true_cls])),
        },
        "rival_terms": {
            "centroid_term": c_r,
            "anisotropic_shape_term": s_r,
            "volume_penalty_term": v_r,
            "prior_offset_term": p_r,
            "total_logit": float(exp_batch["total_logit"][row_idx, rival_cls]),
            "posterior_prob": float(np.exp(exp_batch["log_proba"][row_idx, rival_cls])),
        },
        "log_odds_delta_true_minus_rival": {
            "centroid_delta": c_t - c_r,
            "anisotropic_shape_delta": s_t - s_r,
            "volume_penalty_delta": v_t - v_r,
            "prior_offset_delta": p_t - p_r,
            "total_log_odds": float(
                exp_batch["total_logit"][row_idx, true_cls] - exp_batch["total_logit"][row_idx, rival_cls]
            ),
        },
        "per_axis_log_odds_delta": ax_diff.tolist(),
        "canonical_coords": exp_batch["canonical_coords"][row_idx].tolist(),
    }


def main() -> int:
    t_start = time.time()
    test_exact_additive_decomposition()
    test_chernoff_zero_mean_sibling_separation()
    test_oblique_projector_and_length_monotonicity()
    test_streaming_equivalence_and_zero_leakage_audit()
    run_real_270k_prompt_disjoint_benchmark(POOL_DIR_DEFAULT)
    print(f"\nALL TESTS & REAL 270k BENCHMARK PASSED (total runtime: {time.time() - t_start:.1f}s)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
