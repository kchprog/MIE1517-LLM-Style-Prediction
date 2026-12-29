"""
Comprehensive mathematical-invariant & end-to-end verification suite for VOX-PLDA / DRIFT-v2:
  0. AST syntax check across ALL `src/ntl_ext/*.py` and `scripts/*.py` modules.
  1. ObliqueLEACE exactness: max|Cov(r_LEACE(X), Z)| < 1e-5
  2. WienerCrossRoleResidualizer exactness under full d x d topic rotation: max|Cov(r, h_cont)| < 1e-4
  3. Fixed BPE word-boundary 8-role classifier (continuation subwords & single SENT_END) + 84-D Markov
  4. Log-Euclidean SPD covariance exact prompt-shadow translation invariance (< 1e-5) + 68-D Levy/Wavelet/Lastde++
  5. Two-Factor Mirror PLDA beats naive unpaired LDA on unbalanced mirror pool + Hierarchical 6-Lab Specialist PLDA
  6. Compact `VoxVoiceDetector` drop-in switching:
       - `mode="multiclass"` (18-model + Hierarchical 6-Lab Specialists)
       - `mode="human_vs_llm"` Multi-LLM Marginalized + ZERO-SHOT UNSEEN-LLM DETECTION!
       - `mode="human_vs_llm"` Pure 2-Class Binary Mode under RLHF variance collapse!
       - `mode="open_set_verify"` + `save()`/`load()` exact round-trip check!
"""

from __future__ import annotations

import ast
import glob
import os
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from ntl_ext.lda_basis import fit_calibrated_score_head, fit_exact_lw_lda, lda_scores
from ntl_ext.vox_detector import VoxVoiceDetector
from ntl_ext.vox_extractor_v2 import (
    ROLE8_COMMA,
    ROLE8_CONTENT,
    ROLE8_FUNC_WORD,
    ROLE8_RHET_PUNCT,
    ROLE8_SENT_END,
    ROLE8_SENT_START,
    WienerCrossRoleResidualizer,
    classify_bpe_tokens_8roles,
    compute_syntactic_markov8_features,
    log_euclidean_spd_cov_vector,
    raw_token_path_signature_and_wavelets,
)
from ntl_ext.vox_plda import (
    ObliqueLEACE,
    SphericalMirrorPLDA,
    fit_hierarchical_lab_sibling_plda,
    fit_two_factor_mirror_model_streaming,
)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)

    # 0. AST syntax check across EVERY python file in repo
    py_files = sorted(glob.glob(os.path.join(REPO_ROOT, "src", "ntl_ext", "*.py")) + glob.glob(os.path.join(REPO_ROOT, "scripts", "*.py")))
    for fp in py_files:
        ast.parse(open(fp, encoding="utf-8").read(), filename=fp)
    print(f"[Pass 0] AST syntax verified across {len(py_files)} Python modules/scripts.")

    # 1. ObliqueLEACE exact linear guardedness check: Cov(r_LEACE(X), Z) == 0
    X = rng.normal(size=(800, 48))
    Z = rng.normal(size=(800, 4))
    X += Z @ rng.normal(scale=2.5, size=(4, 48))
    leace = ObliqueLEACE(reg_xx=1e-8).fit(X, Z)
    X_erased = leace.transform(X)
    cov_after = ((X_erased - X_erased.mean(0)).T @ (Z - Z.mean(0))) / len(X)
    max_cov = float(np.max(np.abs(cov_after)))
    print(f"[Pass 1] ObliqueLEACE exact guardedness: max|Cov(r_LEACE(X), Z)| = {max_cov:.2e}")
    assert max_cov < 1e-5, f"LEACE residual covariance too high: {max_cov}"

    # 2. WienerCrossRoleResidualizer exactness under full d x d topic rotation A_syn != c * A_cont
    d_w = 40
    z_topic = rng.normal(scale=3.0, size=(1200, 12))
    A_cont = rng.normal(size=(12, d_w))
    A_syn = rng.normal(size=(12, d_w))
    H_cont = z_topic @ A_cont + rng.normal(scale=0.4, size=(1200, d_w)) + 5.0
    H_syn = z_topic @ A_syn + rng.normal(scale=0.4, size=(1200, d_w)) - 3.0
    wiener = WienerCrossRoleResidualizer(ridge_frac=1e-6).fit(H_syn, H_cont)
    R_syn = wiener.transform(H_syn, H_cont)
    cov_wc = ((R_syn - R_syn.mean(0)).T @ (H_cont - H_cont.mean(0))) / len(H_cont)
    max_wc = float(np.max(np.abs(cov_wc)))
    print(f"[Pass 2] WienerCrossRoleResidualizer under full rotated topic: max|Cov(r, h_cont)| = {max_wc:.2e}")
    assert max_wc < 1e-4

    # 3. Fixed BPE word-boundary 8-role classifier checks (continuation subwords & single SENT_END)
    pieces = ["However", ",", "Ġin", "form", "ation", "Ġhist", "or", "y", "—", "Ġthe", "Ġmodel", "Ġworks", ".", "ĠNext", "Ġline", "!"]
    roles = classify_bpe_tokens_8roles(pieces)
    assert roles[0] == ROLE8_SENT_START
    assert roles[1] == ROLE8_COMMA
    assert list(roles[2:5]) == [ROLE8_CONTENT, ROLE8_CONTENT, ROLE8_CONTENT], f"BPE continuation bug: {roles[2:5]}"
    assert list(roles[5:8]) == [ROLE8_CONTENT, ROLE8_CONTENT, ROLE8_CONTENT], f"BPE continuation bug: {roles[5:8]}"
    assert roles[8] == ROLE8_RHET_PUNCT
    assert roles[9] == ROLE8_FUNC_WORD
    assert roles[11] == ROLE8_CONTENT and roles[12] == ROLE8_SENT_END, f"Double SENT_END bug: {roles[11:13]}"
    assert roles[13] == ROLE8_SENT_START and roles[15] == ROLE8_SENT_END
    sm8 = compute_syntactic_markov8_features(roles)
    assert sm8.shape == (84,) and np.isfinite(sm8).all() and abs(sm8[64:72].sum() - 1.0) < 1e-5
    print(f"[Pass 3] BPE 8-role syntactic classifier & 84-D Markov vector verified (0 continuation/SENT_END bugs).")

    # 4. Log-Euclidean SPD covariance exact prompt-shadow translation invariance + Raw-Token Path Signatures/Wavelets/Lastde++
    z_tok = rng.normal(size=(120, 16))
    z_tok_shifted = z_tok + rng.normal(scale=50.0, size=(1, 16))
    phi1 = log_euclidean_spd_cov_vector(z_tok, trim_sink=2)
    phi2 = log_euclidean_spd_cov_vector(z_tok_shifted, trim_sink=2)
    spd_diff = float(np.max(np.abs(phi1 - phi2)))
    assert phi1.shape == (16 * 17 // 2,) and spd_diff < 1e-5
    u_raw = rng.normal(size=(180, 6))
    psig = raw_token_path_signature_and_wavelets(u_raw, trim_sink=2)
    assert psig.shape == (68,) and np.isfinite(psig).all()
    print(f"[Pass 4] Log-Euclidean SPD exact prompt-shadow invariance ({spd_diff:.2e}) & 68-D Levy/Wavelet/Lastde++ OK.")

    # 5. Realistic Anisotropic Transformer Residual Stream:
    #    - Massive prompt/topic variance concentrated in a 16-D topic subspace (realistic!)
    #    - Unbalanced mirror pool where certain models appear preferentially on certain topics (prompt-imbalance trap!)
    #    - Radial length heteroscedasticity rad ~ U(0.5, 2.0) (tests Spherical Length-Norm!)
    #    - Lab-specific sibling noise structure (tests Hierarchical 6-Lab Specialist PLDA!)
    classes = np.array(
        [
            "claude-fable-5", "claude-opus-4-6", "claude-opus-5",
            "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
            "glm-5.3", "glm-5.3-flash", "glm-5.3-pro",
            "gpt-5.6-luna", "gpt-5.6-sol", "gpt-6-astra",
            "kimi-k3", "kimi-k3-mini", "kimi-k3-pro",
            "qwen-3-max", "qwen-3-plus", "qwen-3-turbo",
        ],
        dtype=object,
    )
    C, d, r_topic = 18, 48, 16
    B_topic = rng.normal(scale=1.0, size=(r_topic, d))
    B_topic, _ = np.linalg.qr(B_topic.T)
    B_topic = B_topic.T  # (r_topic, d) orthonormal topic subspace

    lab_mu = rng.normal(scale=1.4, size=(6, d))
    voice_mu = lab_mu[np.arange(C) // 3] + rng.normal(scale=0.38, size=(C, d))
    # Give each lab a slightly distinct nuisance covariance direction so lab-local whitening shines!
    lab_nuis = [rng.normal(scale=1.0, size=(4, d)) for _ in range(6)]

    def _gen_mirror(n_p: int, p_offset: int, biased_drop: bool = False):
        Xs, ys, ps = [], [], []
        for p in range(n_p):
            z_low = rng.normal(scale=6.0, size=r_topic)
            z_p = z_low @ B_topic + rng.normal(scale=0.25, size=d)
            rad = rng.uniform(0.5, 2.0)
            for m in range(C):
                # Deliberate unbalanced mirror sampling correlated with prompt topic z_low[0]!
                if biased_drop:
                    keep_p = 0.85 if ((z_low[0] > 0) == (m % 2 == 0)) else 0.25
                    if rng.random() > keep_p:
                        continue
                lb = m // 3
                eps_lab = rng.normal(scale=0.45, size=4) @ lab_nuis[lb]
                eps = rng.normal(scale=0.30, size=d) + eps_lab
                Xs.append(rad * (z_p + voice_mu[m] + eps))
                ys.append(m)
                ps.append(p_offset + p)
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_pool, y_pool, p_pool = _gen_mirror(220, 0, biased_drop=True)  # severely topic-biased unbalanced mirror pool!
    X_tr, y_tr, p_tr = _gen_mirror(80, 1000, biased_drop=False)
    X_va, y_va, p_va = _gen_mirror(30, 2000, biased_drop=False)
    X_te, y_te, p_te = _gen_mirror(30, 3000, biased_drop=False)

    # Compare Naive Marginal LW-LDA (M4 baseline) vs Two-Factor Mirror PLDA vs Hierarchical 6-Lab Specialist PLDA!
    X_fit_all = np.vstack([X_pool, X_tr])
    y_fit_all = np.concatenate([y_pool, y_tr])
    lda_m4 = fit_exact_lw_lda(X_fit_all, y_fit_all, C)
    _, (pva_m4, pte_m4), _ = fit_calibrated_score_head(
        lda_scores(X_tr, lda_m4), y_tr, p_tr, [lda_scores(X_va, lda_m4), lda_scores(X_te, lda_m4)]
    )
    bal_m4 = float(balanced_accuracy_score(y_te, pte_m4.argmax(-1)))

    def _iter_all():
        yield X_pool, y_pool, p_pool
        yield X_tr, y_tr, p_tr

    tf_m = fit_two_factor_mirror_model_streaming(_iter_all, n_classes=C, p=d, n_gls_iters=5)
    plda = SphericalMirrorPLDA(tf_m, lambda_prompt=4.0)
    oof_g, (pva_g, pte_g), _ = fit_calibrated_score_head(
        plda.joint_score_features(X_tr), y_tr, p_tr,
        [plda.joint_score_features(X_va), plda.joint_score_features(X_te)],
    )
    hier = fit_hierarchical_lab_sibling_plda(
        _iter_all, X_tr, y_tr, p_tr, X_va, X_te, classes, oof_g, pva_g, pte_g, lambda_prompt=4.0
    )
    bal_g = float(balanced_accuracy_score(y_te, pte_g.argmax(-1)))
    bal_h = float(balanced_accuracy_score(y_te, hier["p_te"].argmax(-1)))
    print(
        f"[Pass 5] Unbalanced Mirror Pool -> Naive M4 Bal={bal_m4:.4f} | "
        f"Two-Factor Spherical PLDA Bal={bal_g:.4f} | Hierarchical 6-Lab Specialist Bal={bal_h:.4f} "
        f"(tau_lab={hier['tau_lab']:.2f}, tau_sib={hier['tau_sib']:.2f})"
    )
    assert bal_g > bal_m4 + 0.02 and bal_h > bal_g and bal_h > 0.93

    # 6. Compact VoxVoiceDetector:
    #    (a) 18-model multiclass + Hierarchical Specialists
    #    (b) Multi-LLM Marginalized Human-vs-LLM INCLUDING ZERO-SHOT UNSEEN LLM FAMILY!
    #    (c) Pure 2-class Binary Human-vs-LLM under RLHF variance collapse!
    #    (d) Open-set cosine verification + save()/load() exact round-trip!
    det_mc = VoxVoiceDetector(mode="multiclass", lambda_grid=(1.0, 4.0), use_hierarchy=True)
    rep_mc = det_mc.fit(
        {"L5": X_pool, "L23": X_pool + rng.normal(scale=0.1, size=X_pool.shape).astype(np.float32)},
        classes[y_pool], p_pool,
        X_cal_layers={"L5": X_tr, "L23": X_tr + rng.normal(scale=0.1, size=X_tr.shape).astype(np.float32)},
        y_cal_str=classes[y_tr], prompt_ids_cal=p_tr,
        tok_len_cal=rng.integers(60, 480, size=len(X_tr)),
    )
    assert rep_mc.used_hierarchy is True
    p_te_mc = det_mc.predict_proba({"L5": X_te, "L23": X_te})
    mc_bal = float(balanced_accuracy_score(y_te, p_te_mc.argmax(-1)))

    # Save / Load round-trip check
    with tempfile.TemporaryDirectory() as td:
        ckpt = det_mc.save(os.path.join(td, "vox_mc.pkl"))
        det_mc2 = VoxVoiceDetector.load(ckpt)
        p_te_mc2 = det_mc2.predict_proba({"L5": X_te, "L23": X_te})
        assert float(np.max(np.abs(p_te_mc - p_te_mc2))) < 1e-6
    print(f"[Pass 6a] VoxVoiceDetector Multiclass (+Hierarchy + save/load): Bal={mc_bal:.4f} ({time.time()-t0:.1f}s)")

    # (b) Multi-LLM Marginalized Human-vs-LLM: class 0 = "human", classes 1..14 = seen LLMs, classes 15..17 = UNSEEN Qwen family!
    classes_hv = classes.copy()
    classes_hv[0] = "human"
    seen_m_pool = y_pool < 15
    seen_m_tr = y_tr < 15
    det_hv = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(1.0, 4.0), use_human_anomaly_guard=True)
    rep_hv = det_hv.fit(
        {"L5": X_pool[seen_m_pool], "L23": X_pool[seen_m_pool]},
        classes_hv[y_pool[seen_m_pool]], p_pool[seen_m_pool],
        X_cal_layers={"L5": X_tr[seen_m_tr], "L23": X_tr[seen_m_tr]},
        y_cal_str=classes_hv[y_tr[seen_m_tr]], prompt_ids_cal=p_tr[seen_m_tr],
        tok_len_cal=rng.integers(60, 480, size=int(seen_m_tr.sum())),
    )
    assert rep_hv.used_human_anomaly_guard is True
    p_te_hv = det_hv.predict_proba({"L5": X_te, "L23": X_te})  # evaluated on ALL 18 incl. UNSEEN classes 15..17!
    y_bin_all = (y_te != 0).astype(np.int64)
    hv_auc_all = float(roc_auc_score(y_bin_all, p_te_hv[:, 1]))
    unseen_mask = (y_te == 0) | (y_te >= 15)  # strictly Human vs UNSEEN LLM family!
    hv_auc_unseen = float(roc_auc_score((y_te[unseen_mask] != 0).astype(np.int64), p_te_hv[unseen_mask, 1]))
    print(f"[Pass 6b] VoxVoiceDetector Human-vs-LLM (Multi-Voice): AUROC={hv_auc_all:.4f} | UNSEEN-LLM AUROC={hv_auc_unseen:.4f} ({time.time()-t0:.1f}s)")

    # (c) Pure 2-class Binary Mode ("human" vs "llm") where Human has higher RLHF-free variance!
    X_bin_h = rng.normal(scale=1.8, size=(300, 24)).astype(np.float32)  # rich human variance
    X_bin_ai = rng.normal(scale=0.6, size=(300, 24)).astype(np.float32) + 0.35  # RLHF mode-collapsed AI!
    X_bin_tr = np.vstack([X_bin_h[:200], X_bin_ai[:200]])
    y_bin_tr_s = np.array(["human"] * 200 + ["llm"] * 200, dtype=object)
    X_bin_te = np.vstack([X_bin_h[200:], X_bin_ai[200:]])
    y_bin_te_i = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    det_bin = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(1.0,), use_hierarchy=False)
    det_bin.fit({"L23": X_bin_tr}, y_bin_tr_s)
    p_bin_te = det_bin.predict_proba({"L23": X_bin_te})
    bin_auc = float(roc_auc_score(y_bin_te_i, p_bin_te[:, 1]))

    # (d) Open-set same-voice vs different-voice cosine check
    same_idx = np.where(y_te == 3)[0]
    diff_idx = np.where(y_te == 10)[0]
    cos_same = det_mc.verify_same_voice_cosine(
        {"L5": X_te[same_idx[:10]], "L23": X_te[same_idx[:10]]},
        {"L5": X_te[same_idx[10:20]], "L23": X_te[same_idx[10:20]]},
    ).mean()
    cos_diff = det_mc.verify_same_voice_cosine(
        {"L5": X_te[same_idx[:10]], "L23": X_te[same_idx[:10]]},
        {"L5": X_te[diff_idx[:10]], "L23": X_te[diff_idx[:10]]},
    ).mean()
    print(
        f"[Pass 6] Compact VoxVoiceDetector:\n"
        f"         - 18-Model Multiclass (+Hierarchy) Bal={mc_bal:.4f} (save/load exact)\n"
        f"         - Human-vs-LLM (Multi-Voice) AUROC={hv_auc_all:.4f} | UNSEEN-LLM-Family AUROC={hv_auc_unseen:.4f}\n"
        f"         - Human-vs-LLM (Pure 2-Class Variance Collapse) AUROC={bin_auc:.4f}\n"
        f"         - Open-Set Cosine: same={cos_same:+.3f} vs diff={cos_diff:+.3f}"
    )
    assert mc_bal > 0.90 and hv_auc_all > 0.98 and hv_auc_unseen > 0.95 and bin_auc > 0.95 and cos_same > cos_diff + 0.15

    # 7. Generalized-Rayleigh TopicSubspaceStripper & Cross-Layer Orthogonal Procrustes Alignment
    from ntl_ext.topic_alignment import (
        TopicSubspaceStripper,
        apply_orthogonal_alignment_chunked,
        fit_orthogonal_procrustes_alignment,
    )
    n_p7, c7, d7, k_top = 40, 6, 64, 8
    B_top, _ = np.linalg.qr(rng.normal(size=(d7, k_top)))
    B_top = B_top.T  # (k_top, d7)
    # Place voice strictly orthogonal to B_top so stripping removes ~100% pure topic and preserves ~100% voice!
    V_raw = rng.normal(size=(c7, d7))
    V_voice = V_raw - (V_raw @ B_top.T) @ B_top
    V_voice = V_voice / np.maximum(np.linalg.norm(V_voice, axis=1, keepdims=True), 1e-6) * 1.2
    X7, y7, p7 = [], [], []
    for pp in range(n_p7):
        zt = rng.normal(scale=4.0, size=k_top) @ B_top
        for cc in range(c7):
            X7.append(zt + V_voice[cc] + rng.normal(scale=0.15, size=d7))
            y7.append(cc)
            p7.append(pp)
    X7 = np.asarray(X7, dtype=np.float32)
    y7 = np.asarray(y7, dtype=np.int64)
    p7 = np.asarray(p7, dtype=np.int64)
    strip = TopicSubspaceStripper(voice_reg=0.05, max_k=32).fit(X7, y7, p7, n_classes=c7, k_strip=k_top, pre_norm="none")
    X7_s = strip.transform(X7)
    # Topic energy removed vs voice energy preserved
    top_before = float(np.mean(np.sum((X7 @ B_top.T) ** 2, axis=1)))
    top_after = float(np.mean(np.sum((X7_s @ B_top.T) ** 2, axis=1)))
    removed_frac = 1.0 - top_after / max(top_before, 1e-9)
    # Orthogonal Procrustes alignment under arbitrary random rotation Q_true!
    Q_true, _ = np.linalg.qr(rng.normal(size=(d7, d7)))
    X7_rot = (X7_s @ Q_true.T).astype(np.float32)
    Q_est = fit_orthogonal_procrustes_alignment(X7_rot, X7_s, y7, n_classes=c7, centroid_weight=4.0)
    X7_rec = apply_orthogonal_alignment_chunked(X7_rot, Q_est)
    rel_err = float(np.linalg.norm(X7_rec - X7_s) / np.maximum(np.linalg.norm(X7_s), 1e-6))
    print(f"[Pass 7] TopicSubspaceStripper removed {removed_frac*100:.2f}% pure topic | Procrustes Q rel_err={rel_err:.2e}")
    assert removed_frac > 0.90 and rel_err < 1e-3

    # 8. Transductive Sinkhorn-Knopp Optimal-Transport Balanced-Accuracy Decoder (cures broad-attractor skew!)
    from ntl_ext.lora_voice_expert import sinkhorn_optimal_transport_probs
    rng8 = np.random.default_rng(8)
    n8, c8 = 360, 18
    y8 = np.repeat(np.arange(c8), n8 // c8)
    logits8 = np.eye(c8)[y8] * 1.4 + rng8.normal(scale=0.85, size=(n8, c8))
    # Inject realistic broad-attractor bias on 3 models so raw argmax over-predicts them and starves siblings!
    logits8[:, :3] += 0.95
    ex8 = np.exp(logits8 - logits8.max(axis=1, keepdims=True))
    p8 = ex8 / ex8.sum(axis=1, keepdims=True)
    q8 = sinkhorn_optimal_transport_probs(p8, tau=0.35, blend=1.0, n_iters=50)
    col_err = float(np.max(np.abs(q8.sum(axis=0) - (n8 / c8))))
    bal_raw8 = float(balanced_accuracy_score(y8, p8.argmax(axis=1)))
    bal_ot8 = float(balanced_accuracy_score(y8, q8.argmax(axis=1)))
    print(f"[Pass 8] Sinkhorn-Knopp OT Decoder: raw Bal={bal_raw8:.4f} -> OT Bal={bal_ot8:.4f} (col_err={col_err:.2e})")
    assert col_err < 1e-3 and bal_ot8 > bal_raw8 + 0.03

    print(f"\nALL VOX-PLDA / DRIFT-v2 UNIT & INVARIANT TESTS PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
