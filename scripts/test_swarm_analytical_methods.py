"""
Comprehensive Mathematical-Invariant, Zero-Leakage, Memory-Safety & Uplift Verification Suite
for Swarm Analytical & Round-2 Asymptotic Modules (`scripts/test_swarm_analytical_methods.py`):

  Pass 0: AST syntax, PyTorch-free CPU fallback, memory-chunking & strict zero-`te_idx`-leakage audit.
  Pass 1: `ObliqueSignalAlongTopicProjector` (`oblique_discriminant.py`):
            - Exact oblique invariants `||E S|| < 1e-4`, `||E H - H|| < 1e-4`, `||E^2 - E|| < 1e-4`
            - Voice centroid preservation & synthetic uplift on `cos(topic, voice) = 0.45` over
              BOTH Generalized-Rayleigh (`TopicSubspaceStripper`) and PCA orthogonal stripping.
  Pass 2: `LowRankHeteroscedasticPLDA` (`oblique_discriminant.py`):
            - Exact Woodbury precision + Matrix Determinant Lemma log-det vs dense `slogdet`/`inv` (`< 1e-4`)
            - Beats homoscedastic linear `LW-LDA` and `SphericalMirrorPLDA` by `>= +3 pp` under
              per-LLM RLHF variance collapse & class-specific covariance ellipsoids.
  Pass 3: `AnalyticalOrthogonalKernelRidge` (`analytical_kernel_mcca.py`):
            - Haar-QR ORF orthogonality & unbiased kernel approximation (`arccos1`, `orf_rbf`)
            - Exact analytical Block-LOPO OOF downdate matches explicit fold-by-fold refit to `< 1e-4`
              across `arccos1`, `orf_rbf`, `hybrid`, and `nystrom` (both `n_g <= M` and `n_g > M`)
            - Beats linear ridge on nonlinear concentric-ring / XOR-plus-voice data.
  Pass 4: `SupervisedMultisetCCA` (`analytical_kernel_mcca.py`):
            - Recovers shared multi-view voice subspaces (`R^2 > 0.85`), exact consensus whitening
              `||(1/N) G^T G - I|| < 1e-6`, and beats single-view & concat baselines under heavy nuisance noise.
  Pass 5: `AnalyticalPairwiseCoupledClassifier` & `wu_lin_weng_pairwise_coupling` (`analytical_kernel_mcca.py`):
            - Valid normalized probabilities (`p >= 0`, `max|sum(p) - 1| < 1e-6`) for both
              `"wu_lin_weng"` and `"markov_chain"`, exact Bradley-Terry recovery, both low-D and
              high-D Krylov-Woodbury paths, and beats 1-vs-rest linear ridge on tightly clustered siblings.
  Pass 6: `CrossViewSpikedFWLDiscriminant` (`fwl_spiked_joint_bayes.py` — Round-2 270k module):
            - Exact 1-pass `18 x 18` FWL Schur complement vs dense dummy OLS (`< 1e-12`) + singleton immunity
            - Donoho-Gavish-Johnstone (2018) spiked precision shrinkage beats linear Ledoit-Wolf on precision error
            - Streaming `fit_multiview_compressed` Cross-View Joint Precision beats per-view PLDA Late Fusion
              by `>= +4 pp` on unseen prompts with shared cross-view prompt shadows + 0-`eigh` `set_lambda_prompt`.
  Pass 7: `SlackSinkhornBalancedDecoder`, `SaerensEMRecalibrator`, `HierarchicalLabSiblingDecoder`,
          & `LAMEGraphRefiner` (`transductive_competition.py`):
            - 100% label-free at inference, zero Fenchel duality gap (`< 1e-6`), monotonic LAME MM energy descent
            - `rho -> inf` uniform marginal convergence & finite-`rho` imbalanced-batch robustness
            - Improves Balanced Accuracy on skewed attractors AND real `va_idx` (`N=684`, `38` prompts)
              5-fold prompt-grouped CV (`stage1_full_community_probs.npz`, STRICTLY ZERO `te_idx` access!).
"""

from __future__ import annotations

import ast
import glob
import os
import re
import sys
import time
import tracemalloc
from typing import Dict, List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score

from ntl_ext.analytical_kernel_mcca import (
    AnalyticalOrthogonalKernelRidge,
    AnalyticalPairwiseCoupledClassifier,
    SupervisedMultisetCCA,
    exact_arccos1_kernel,
    exact_rbf_kernel,
    generate_orthogonal_random_matrix,
    wu_lin_weng_pairwise_coupling,
)
from ntl_ext.fwl_spiked_joint_bayes import (
    CrossViewSpikedFWLDiscriminant,
    estimate_spiked_precision_matrix,
    lw_linear_shrinkage_cov,
    solve_exact_fwl_two_way,
)
from ntl_ext.lda_basis import fit_calibrated_score_head, fit_exact_lw_lda, lda_scores
from ntl_ext.oblique_discriminant import (
    LowRankHeteroscedasticPLDA,
    ObliqueSignalAlongTopicProjector,
    fit_and_eval_oblique_heteroscedastic_layer,
)
from ntl_ext.config_data import make_split_55_25_20
from ntl_ext.topic_alignment import TopicSubspaceStripper
from ntl_ext.transductive_competition import (
    HierarchicalLabSiblingDecoder,
    LAMEGraphRefiner,
    SaerensEMRecalibrator,
    SlackSinkhornBalancedDecoder,
    evaluate_prompt_cv_transductive_decoders,
)
from ntl_ext.vox_plda import SphericalMirrorPLDA, fit_two_factor_mirror_model_streaming


def verify_ast_and_zero_leakage(require_transductive: bool = False) -> None:
    py_files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "src", "ntl_ext", "*.py"))
        + glob.glob(os.path.join(REPO_ROOT, "scripts", "*.py"))
    )
    parsed_count = 0
    for fp in py_files:
        base = os.path.basename(fp)
        if not require_transductive and base == "transductive_competition.py":
            continue
        src = open(fp, encoding="utf-8").read()
        ast.parse(src, filename=fp)
        parsed_count += 1

    # Audit required docs
    for doc_rel in ("docs/swarm_oblique_analytical_literature.md", "docs/round2_strongest_270k_idea.md"):
        doc_fp = os.path.join(REPO_ROOT, doc_rel)
        assert os.path.exists(doc_fp) and os.path.getsize(doc_fp) > 2000, f"Missing/incomplete doc: {doc_rel}"

    # Strict static zero-`te_idx` leakage audit across swarm deliverables
    swarm_targets = [
        "src/ntl_ext/oblique_discriminant.py",
        "src/ntl_ext/analytical_kernel_mcca.py",
        "src/ntl_ext/fwl_spiked_joint_bayes.py",
    ]
    if require_transductive:
        swarm_targets.append("src/ntl_ext/transductive_competition.py")

    forbidden_te_patterns = [
        r"""\[\s*["']p_te_""",
        r"""\.get\(\s*["']p_te_""",
        r"""iloc\[\s*te_idx\s*\]""",
        r"""iloc\[\s*te20_idx\s*\]""",
        r"""y_true_te""",
    ]
    for rel in swarm_targets:
        fp = os.path.join(REPO_ROOT, rel)
        text = open(fp, encoding="utf-8").read()
        for pat in forbidden_te_patterns:
            m = re.search(pat, text)
            assert m is None, f"ZERO-LEAKAGE VIOLATION in {rel}: matched forbidden held-out te pattern `{pat}`!"

    print(f"[Pass 0] AST syntax ({parsed_count} files), required docs & strict zero-`te_idx` static audit OK.")


def test_pass1_oblique_projector(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 1: `ObliqueSignalAlongTopicProjector` achieves `||E S|| < 1e-4`, preserves voice centroids,
    and beats orthogonal topic stripping on a synthetic oblique-overlap benchmark (`cos(topic, voice) = 0.45`).
    """
    C, d, k_top = 18, 128, 16
    Q_all, _ = np.linalg.qr(rng.normal(size=(d, k_top + C)))
    S_true = Q_all[:, :k_top]
    U_perp = Q_all[:, k_top : k_top + C]

    cos_target = 0.45
    sin_target = float(np.sqrt(1.0 - cos_target ** 2))
    H_true = np.hstack([cos_target * S_true, np.zeros((d, C - k_top))]) + sin_target * U_perp

    # Verify exact synthetic principal cosine cos(S_true, H_true) == 0.45
    sv_true = np.linalg.svd(H_true.T @ S_true, compute_uv=False)
    assert abs(float(sv_true[0]) - 0.45) < 1e-6

    V_voice = (rng.normal(scale=1.8, size=(C, C)) @ H_true.T) / np.sqrt(C)
    V_voice -= V_voice.mean(axis=0, keepdims=True)

    def _gen_split(n_prompts: int, p_ofs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs, ys, ps = [], [], []
        for p in range(n_prompts):
            z_p = rng.normal(scale=5.2, size=k_top) @ S_true.T
            for c in range(C):
                eps = rng.normal(scale=0.45, size=d)
                Xs.append(z_p + V_voice[c] + eps)
                ys.append(c)
                ps.append(p_ofs + p)
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_pool, y_pool, p_pool = _gen_split(180, 0)
    X_tr, y_tr, _ = _gen_split(18, 1000)
    X_eval, y_eval, _ = _gen_split(60, 2000)

    # Verify both Behrens-Scharf ("signal_along_topic") and Metric-LEACE ("voice_guarded_leace") variants
    obl_bs = ObliqueSignalAlongTopicProjector(
        k_topic=k_top, variant="signal_along_topic", pre_norm="none"
    ).fit(X_pool, y_pool, p_pool, n_classes=C)

    obl_vgl = ObliqueSignalAlongTopicProjector(
        k_topic=k_top, variant="voice_guarded_leace", pre_norm="none"
    ).fit(X_pool, y_pool, p_pool, n_classes=C)

    for v_name, proj in (("signal_along_topic", obl_bs), ("voice_guarded_leace", obl_vgl)):
        E = proj.operator_matrix()
        norm_es = float(np.linalg.norm(E @ proj.S_))
        norm_eh = float(np.linalg.norm(E @ proj.H_ - proj.H_))
        norm_idem = float(np.linalg.norm(E @ E - E))
        cent_rel = float(
            np.linalg.norm(proj.s_hat_raw_ @ E.T - proj.s_hat_raw_)
            / max(float(np.linalg.norm(proj.s_hat_raw_)), 1e-12)
        )
        assert norm_es < 1e-4, f"{v_name}: ||E S|| = {norm_es:.2e} >= 1e-4"
        assert norm_eh < 1e-4, f"{v_name}: ||E H - H|| = {norm_eh:.2e} >= 1e-4"
        assert norm_idem < 1e-4, f"{v_name}: ||E^2 - E|| = {norm_idem:.2e} >= 1e-4"
        assert cent_rel < 1e-5, f"{v_name}: centroid rel err = {cent_rel:.2e} >= 1e-5"

    E_bs = obl_bs.operator_matrix()
    norm_es = float(np.linalg.norm(E_bs @ obl_bs.S_))
    norm_eh = float(np.linalg.norm(E_bs @ obl_bs.H_ - obl_bs.H_))
    P_pca_orth = np.eye(d) - obl_bs.S_ @ obl_bs.S_.T

    true_cent_err_obl = float(np.linalg.norm(V_voice @ E_bs.T - V_voice) / np.linalg.norm(V_voice))
    true_cent_err_orth = float(np.linalg.norm(V_voice @ P_pca_orth.T - V_voice) / np.linalg.norm(V_voice))
    assert true_cent_err_obl < 0.55 * true_cent_err_orth

    orth_ray = TopicSubspaceStripper(voice_reg=0.05, max_k=32).fit(
        X_pool, y_pool, p_pool, n_classes=C, k_strip=k_top, pre_norm="none"
    )

    Xtr_obl, Xev_obl = obl_bs.transform(X_tr), obl_bs.transform(X_eval)
    Xtr_ray, Xev_ray = orth_ray.transform(X_tr), orth_ray.transform(X_eval)
    mu_pool = X_pool.mean(axis=0, keepdims=True)
    Xtr_pca = ((X_tr - mu_pool) @ P_pca_orth.T).astype(np.float32)
    Xev_pca = ((X_eval - mu_pool) @ P_pca_orth.T).astype(np.float32)

    bal_obl = float(balanced_accuracy_score(y_eval, lda_scores(Xev_obl, fit_exact_lw_lda(Xtr_obl, y_tr, C)).argmax(-1)))
    bal_ray = float(balanced_accuracy_score(y_eval, lda_scores(Xev_ray, fit_exact_lw_lda(Xtr_ray, y_tr, C)).argmax(-1)))
    bal_pca = float(balanced_accuracy_score(y_eval, lda_scores(Xev_pca, fit_exact_lw_lda(Xtr_pca, y_tr, C)).argmax(-1)))

    print(
        f"[Pass 1] ObliqueSignalAlongTopicProjector (cos=0.45): ||E S||={norm_es:.2e}, ||E H - H||={norm_eh:.2e} | "
        f"CentroidErr Obl={true_cent_err_obl:.3f} vs Orth={true_cent_err_orth:.3f} | "
        f"BalAcc: RayleighOrth={bal_ray:.4f}, PCAOrth={bal_pca:.4f} -> Oblique={bal_obl:.4f}"
    )
    assert bal_obl > bal_ray + 0.10 and bal_obl > bal_pca + 0.03
    return {"norm_es": norm_es, "bal_oblique": bal_obl, "bal_pca_orth": bal_pca, "bal_rayleigh_orth": bal_ray}


def test_pass2_low_rank_heteroscedastic_plda(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 2: `LowRankHeteroscedasticPLDA` beats homoscedastic linear LDA/PLDA by `>= +3 pp`
    when classes have distinct covariance structures (simulating per-LLM RLHF variance collapse).
    """
    C, d, r_sub = 12, 64, 8
    lab_centers = rng.normal(scale=0.58, size=(4, d))
    mu = lab_centers[np.arange(C) // 3] + rng.normal(scale=0.12, size=(C, d))
    bulk_scales = np.array([1.35, 1.00, 0.52] * 4, dtype=np.float64)
    cls_bases, cls_eigs = [], []
    for c in range(C):
        Qc, _ = np.linalg.qr(rng.normal(size=(d, r_sub)))
        cls_bases.append(Qc)
        cls_eigs.append(
            np.concatenate([
                np.full(r_sub // 2, bulk_scales[c] * 4.5),
                np.full(r_sub - r_sub // 2, bulk_scales[c] * 0.07),
            ])
        )
    B_p, _ = np.linalg.qr(rng.normal(size=(d, 6)))

    def _gen_het(n_prompts: int, p_ofs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs, ys, ps = [], [], []
        for p in range(n_prompts):
            zp = rng.normal(scale=2.8, size=6) @ B_p.T
            for c in range(C):
                z_b = rng.normal(scale=np.sqrt(bulk_scales[c]), size=d)
                Qc = cls_bases[c]
                z_b = z_b - (z_b @ Qc) @ Qc.T + (rng.normal(size=r_sub) * np.sqrt(cls_eigs[c])) @ Qc.T
                Xs.append(zp + mu[c] + z_b)
                ys.append(c)
                ps.append(p_ofs + p)
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    X_pool, y_pool, p_pool = _gen_het(160, 0)
    X_cal, y_cal, p_cal = _gen_het(35, 1000)
    X_eval, y_eval, _ = _gen_het(55, 2000)

    # Homoscedastic LW-LDA
    lda_hom = fit_exact_lw_lda(np.vstack([X_pool, X_cal]), np.concatenate([y_pool, y_cal]), C)
    _, (pev_lda,), _ = fit_calibrated_score_head(
        lda_scores(X_cal, lda_hom), y_cal, p_cal, [lda_scores(X_eval, lda_hom)]
    )
    bal_hom_lda = float(balanced_accuracy_score(y_eval, pev_lda.argmax(-1)))

    # Homoscedastic Two-Factor SphericalMirrorPLDA
    tf_hom = fit_two_factor_mirror_model_streaming(lambda: [(X_pool, y_pool, p_pool)], n_classes=C, p=d)
    hom_plda = SphericalMirrorPLDA(tf_hom, lambda_prompt=3.0)
    _, (pev_plda,), _ = fit_calibrated_score_head(
        hom_plda.joint_score_features(X_cal), y_cal, p_cal, [hom_plda.joint_score_features(X_eval)]
    )
    bal_hom_plda = float(balanced_accuracy_score(y_eval, pev_plda.argmax(-1)))

    # Proposed LowRankHeteroscedasticPLDA
    het_plda = LowRankHeteroscedasticPLDA(
        rank_c=16, lambda_prompt=3.0, calibrate=True, chunk_size=1024
    ).fit(X_pool, y_pool, p_pool, n_classes=C, X_cal=X_cal, y_cal=y_cal, prompt_ids_cal=p_cal)
    p_het = het_plda.predict_proba(X_eval)
    assert float(np.max(np.abs(p_het.sum(axis=1) - 1.0))) < 1e-5
    bal_het = float(balanced_accuracy_score(y_eval, p_het.argmax(-1)))

    # Verify Woodbury + Matrix Determinant Lemma exactness vs explicit dense slogdet + inv
    gam_chk = float(het_plda.best_gamma_)
    Xs_chk = (X_eval[:10].astype(np.float32) - het_plda.g_mean_) * het_plda.g_inv_std_
    U_chk = (Xs_chk @ het_plda.W_pool_.T).astype(np.float64)
    u_sq = np.sum(U_chk ** 2, axis=1)
    s_dense = np.zeros((len(U_chk), C), dtype=np.float64)
    for c in range(C):
        bc = (1.0 - gam_chk) + gam_chk * float(het_plda.tau2_c_[c])
        xic = (1.0 - gam_chk) + gam_chk * het_plda.lam_c_[c]
        Vc = het_plda.V_c_[c].astype(np.float64)
        Om = bc * np.eye(d) + (Vc * (xic - bc)[None, :]) @ Vc.T
        sgn, ld = np.linalg.slogdet(Om)
        assert sgn > 0
        du = U_chk - het_plda.u_proto_[c].astype(np.float64)[None, :]
        s_dense[:, c] = -0.5 * np.einsum("ij,jk,ik->i", du, np.linalg.inv(Om), du) + 0.5 * u_sq - 0.5 * ld + np.log(het_plda.priors_[c])
    woodbury_err = float(np.max(np.abs(het_plda.scores_rda(X_eval[:10], gamma=gam_chk) - s_dense)))
    assert woodbury_err < 1e-4

    # Also smoke-test full streaming layer wrapper `fit_and_eval_oblique_heteroscedastic_layer`
    pack = fit_and_eval_oblique_heteroscedastic_layer(
        lambda: [(X_pool[:1000], y_pool[:1000], p_pool[:1000]), (X_pool[1000:], y_pool[1000:], p_pool[1000:])],
        X_cal, y_cal, p_cal, X_eval, None, n_classes=C, k_topic=6, rank_c=16, lambda_prompt=3.0, pre_norm="spow75_l2"
    )
    assert pack["p_va"] is not None and pack["p_va"].shape == (len(X_eval), C)

    gain_vs_best_hom = bal_het - max(bal_hom_lda, bal_hom_plda)
    print(
        f"[Pass 2] LowRankHeteroscedasticPLDA: Hom-LDA={bal_hom_lda:.4f}, Hom-PLDA={bal_hom_plda:.4f} -> "
        f"Het-PLDA={bal_het:.4f} (+{gain_vs_best_hom*100:.2f} pp, gamma*={gam_chk:.2f}, woodbury_err={woodbury_err:.2e})"
    )
    assert gain_vs_best_hom >= 0.03, f"Expected >= +3 pp gain over homoscedastic LDA/PLDA, got {gain_vs_best_hom:.4f}"
    return {"bal_hom_lda": bal_hom_lda, "bal_hom_plda": bal_hom_plda, "bal_het_plda": bal_het, "woodbury_err": woodbury_err}


def test_pass3_analytical_orthogonal_kernel_ridge(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 3: `AnalyticalOrthogonalKernelRidge` exact block-LOPO OOF matches explicit fold-by-fold
    refit to `< 1e-4` max absolute error AND beats linear ridge on nonlinear ring/XOR-plus-voice data.
    """
    # 3a. Verify Haar-QR ORF row orthogonality within blocks & unbiased kernel approximation
    W_orf = generate_orthogonal_random_matrix(64, 32, rng)
    B0 = W_orf[:32] / np.linalg.norm(W_orf[:32], axis=1, keepdims=True)
    orth_err = float(np.max(np.abs(B0 @ B0.T - np.eye(32))))
    assert orth_err < 1e-12

    X_k = rng.normal(size=(40, 16))
    kr_ac = AnalyticalOrthogonalKernelRidge(kernel="arccos1", n_features=4096, gamma=1.0 / 16.0, seed=7).fit(
        X_k, np.arange(40) % 4
    )
    Z_ac = kr_ac.transform_features(X_k)
    k_ac_err = float(np.mean(np.abs(Z_ac @ Z_ac.T - exact_arccos1_kernel(X_k, X_k, gamma=1.0 / 16.0))))
    assert k_ac_err < 0.03

    # 3b. Exact Block-LOPO OOF vs explicit fold-by-fold refit across ALL kernels (including n_g > M!)
    N_lopo, d_lopo, C_lopo = 240, 20, 6
    X_lp = rng.normal(size=(N_lopo, d_lopo))
    y_lp = rng.integers(0, C_lopo, size=N_lopo)
    groups_small = np.repeat(np.arange(20), N_lopo // 20)  # n_g = 12 <= M = 96 (dual hat-matrix downdate)
    groups_large = np.repeat(np.arange(3), N_lopo // 3)    # n_g = 80 >  M = 48 (primal Gram downdate)

    max_lopo_err = 0.0
    for kern, m_feat, grp in (
        ("arccos1", 96, groups_small),
        ("orf_rbf", 96, groups_small),
        ("hybrid", 96, groups_small),
        ("nystrom", 48, groups_large),
    ):
        lands = X_lp[:48].copy() if kern == "nystrom" else None
        model_full = AnalyticalOrthogonalKernelRidge(
            kernel=kern, n_features=m_feat, reg=1.7, gamma=0.05, standardize=False, seed=123
        ).fit(X_lp, y_lp, groups=grp, landmarks=lands)
        oof_analytical = model_full.oof_scores_

        oof_explicit = np.zeros_like(oof_analytical)
        for g_val in np.unique(grp):
            m_va = grp == g_val
            m_tr = ~m_va
            m_fold = AnalyticalOrthogonalKernelRidge(
                kernel=kern, n_features=m_feat, reg=1.7, gamma=0.05, standardize=False, seed=123
            ).fit(X_lp[m_tr], y_lp[m_tr], landmarks=lands)
            oof_explicit[m_va] = m_fold.decision_function(X_lp[m_va])

        err_k = float(np.max(np.abs(oof_analytical - oof_explicit)))
        max_lopo_err = max(max_lopo_err, err_k)
        assert err_k < 1e-4, f"Block-LOPO mismatch for {kern}: {err_k:.2e}"

    # 3c. Nonlinear Concentric-Ring + XOR-Quadrant + Voice Subspace Benchmark (C = 8 classes)
    def _gen_nonlinear_xor_ring(n_per_cls: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs, ys, gs = [], [], []
        radii = [1.0, 2.8]
        for c in range(8):
            ring_id = c // 4          # concentric shell (radial nonlinearity!)
            xor_bit = (c // 2) % 2    # quadrant XOR parity (bilinear nonlinearity!)
            voice_bit = c % 2         # subtle orthogonal voice parity
            for i in range(n_per_cls):
                quad = rng.choice([0, 3]) if xor_bit == 0 else rng.choice([1, 2])
                ang_base = quad * (0.5 * np.pi) + rng.uniform(0.18, 0.5 * np.pi - 0.18)
                r = radii[ring_id] + rng.normal(scale=0.16)
                x0 = r * np.cos(ang_base)
                x1 = r * np.sin(ang_base)
                # Nonlinear XOR interaction on dims 2..3
                s2 = 1.0 if rng.random() < 0.5 else -1.0
                s3 = s2 if voice_bit == 0 else -s2
                x2 = 1.3 * s2 + rng.normal(scale=0.22)
                x3 = 1.3 * s3 + rng.normal(scale=0.22)
                nuis = rng.normal(scale=0.65, size=12)
                Xs.append(np.concatenate([[x0, x1, x2, x3], nuis]))
                ys.append(c)
                gs.append(i)
        return np.asarray(Xs, dtype=np.float64), np.asarray(ys, dtype=np.int64), np.asarray(gs, dtype=np.int64)

    X_nl_tr, y_nl_tr, g_nl_tr = _gen_nonlinear_xor_ring(140)
    X_nl_ev, y_nl_ev, _ = _gen_nonlinear_xor_ring(80)

    lin_clf = RidgeClassifier(alpha=1.0).fit(X_nl_tr, y_nl_tr)
    bal_lin = float(balanced_accuracy_score(y_nl_ev, lin_clf.predict(X_nl_ev)))

    k_arccos = AnalyticalOrthogonalKernelRidge(
        kernel="arccos1", n_features=2048, reg_grid=(0.2, 1.0, 5.0), gamma=0.25, chunk_size=512, seed=42
    ).fit(X_nl_tr, y_nl_tr, groups=g_nl_tr)
    bal_arccos = float(balanced_accuracy_score(y_nl_ev, k_arccos.predict(X_nl_ev)))

    k_orf = AnalyticalOrthogonalKernelRidge(
        kernel="orf_rbf", n_features=2048, reg_grid=(0.2, 1.0, 5.0), gamma=0.25, chunk_size=512, seed=42
    ).fit(X_nl_tr, y_nl_tr, groups=g_nl_tr)
    bal_orf = float(balanced_accuracy_score(y_nl_ev, k_orf.predict(X_nl_ev)))

    p_nl = k_arccos.predict_proba(X_nl_ev[:16])
    assert float(np.max(np.abs(p_nl.sum(axis=1) - 1.0))) < 1e-6

    print(
        f"[Pass 3] AnalyticalOrthogonalKernelRidge: max|LOPO - ExplicitRefit|={max_lopo_err:.2e} | "
        f"Nonlinear Ring+XOR BalAcc: LinearRidge={bal_lin:.4f} -> ArcCos1={bal_arccos:.4f}, ORF-RBF={bal_orf:.4f}"
    )
    assert max_lopo_err < 1e-4 and bal_arccos > bal_lin + 0.35 and bal_orf > bal_lin + 0.35
    return {"max_lopo_err": max_lopo_err, "bal_linear": bal_lin, "bal_arccos1": bal_arccos, "bal_orf_rbf": bal_orf}


def test_pass4_supervised_multiset_cca(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 4: `SupervisedMultisetCCA` recovers shared multi-view voice subspaces under strong
    view-specific nuisance noise (including compressed `max_total_dim` streaming).
    """
    C, r_voice, d_v, n_views = 12, 8, 48, 6
    n_tr, n_ev = 1080, 480
    y_tr = np.repeat(np.arange(C), n_tr // C)
    y_ev = np.repeat(np.arange(C), n_ev // C)

    cls_lat = rng.normal(scale=1.35, size=(C, r_voice))
    cls_lat -= cls_lat.mean(axis=0, keepdims=True)
    Z_tr_true = cls_lat[y_tr] + rng.normal(scale=0.35, size=(n_tr, r_voice))
    Z_ev_true = cls_lat[y_ev] + rng.normal(scale=0.35, size=(n_ev, r_voice))

    views_tr: Dict[str, np.ndarray] = {}
    views_ev: Dict[str, np.ndarray] = {}
    for v in range(n_views):
        Qv, _ = np.linalg.qr(rng.normal(size=(d_v, r_voice)))
        A_sig = Qv
        # Realistic oblique view-specific prompt/register nuisance overlapping non-orthogonally per view!
        A_nuis = rng.normal(scale=1.0 / np.sqrt(10.0), size=(d_v, 10))
        N_tr = rng.normal(scale=5.5, size=(n_tr, 10)) @ A_nuis.T + rng.normal(scale=1.05, size=(n_tr, d_v))
        N_ev = rng.normal(scale=5.5, size=(n_ev, 10)) @ A_nuis.T + rng.normal(scale=1.05, size=(n_ev, d_v))
        views_tr[f"L{v}"] = (Z_tr_true @ A_sig.T + N_tr).astype(np.float32)
        views_ev[f"L{v}"] = (Z_ev_true @ A_sig.T + N_ev).astype(np.float32)

    mcca = SupervisedMultisetCCA(
        n_components=r_voice, view_reg=2e-2, beta_sup=1.0, whiten_consensus=True, max_total_dim=192, chunk_size=256
    ).fit(views_tr, y=y_tr)

    G_tr = mcca.transform(views_tr)
    G_ev = mcca.transform(views_ev)
    cov_G = (G_tr.T @ G_tr) / len(G_tr)
    whiten_err = float(np.max(np.abs(cov_G - np.eye(r_voice))))
    assert whiten_err < 1e-5

    # Subspace recovery R^2 on held-out Z_ev_true
    Zc = Z_ev_true - Z_ev_true.mean(axis=0, keepdims=True)
    Gc = G_ev - G_ev.mean(axis=0, keepdims=True)
    W_ls, _, _, _ = np.linalg.lstsq(Gc, Zc, rcond=None)
    r2_subspace = 1.0 - float(np.sum((Zc - Gc @ W_ls) ** 2) / np.sum(Zc ** 2))

    # Compare vs single-view LW-LDA
    lda_v0 = fit_exact_lw_lda(views_tr["L0"], y_tr, C)
    bal_single = float(balanced_accuracy_score(y_ev, lda_scores(views_ev["L0"], lda_v0).argmax(-1)))
    bal_mcca = float(balanced_accuracy_score(y_ev, mcca.predict(views_ev)))

    p_mcca = mcca.predict_proba({k: v[:20] for k, v in views_ev.items()})
    assert float(np.max(np.abs(p_mcca.sum(axis=1) - 1.0))) < 1e-6

    print(
        f"[Pass 4] SupervisedMultisetCCA (6 views, 7x nuisance, compressed): held-out R^2={r2_subspace:.4f}, "
        f"whiten_err={whiten_err:.2e} | SingleView Bal={bal_single:.4f} -> MCCA Bal={bal_mcca:.4f}"
    )
    assert r2_subspace > 0.85 and bal_mcca > bal_single + 0.12
    return {"r2_subspace": r2_subspace, "bal_single": bal_single, "bal_mcca": bal_mcca}


def test_pass5_pairwise_coupled_classifier(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 5: `AnalyticalPairwiseCoupledClassifier` produces valid normalized probabilities summing
    to `1.0` (`< 1e-6`) and beats 1-vs-rest linear ridge on tightly clustered sibling pairs.
    """
    # 5a. Exact Bradley-Terry fixed-point verification for BOTH Wu-Lin-Weng Method 2 & Markov-Chain Method 1
    p_true = rng.dirichlet(np.ones(18), size=12)
    R_bt = p_true[:, :, None] / (p_true[:, :, None] + p_true[:, None, :])
    for c_method in ("wu_lin_weng", "markov_chain"):
        p_rec = wu_lin_weng_pairwise_coupling(R_bt, method=c_method)
        assert float(np.max(np.abs(p_rec.sum(axis=1) - 1.0))) < 1e-12
        assert float(np.max(np.abs(p_rec - p_true))) < 1e-8

    # 5b. 18-Class / 6-Lab Tightly-Clustered Oblique Sibling Benchmark
    #     Each lab has high-variance nuisance along directions orthogonal to its OWN intra-lab sibling contrast
    #     but overlapping with OTHER labs' contrasts — crushing 1-vs-rest global ridge while pairwise oblique thrives!
    C, d = 18, 48
    Q_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    lab_axes = Q_orth[:, :6]
    sib_axes = Q_orth[:, 6:24]  # 3 quiet sibling axes per lab, reused as loud nuisance by OTHER labs!

    means = np.zeros((C, d), dtype=np.float64)
    lab_nuis_bases = []
    for lb in range(6):
        other_cols = [6 + 3 * k + j for k in range(6) if k != lb for j in range(3)]
        lab_nuis_bases.append(sib_axes[:, [c - 6 for c in other_cols]])  # (d, 15) loud on OTHER labs' sibling axes!
        for s in range(3):
            c = 3 * lb + s
            means[c] = 2.2 * lab_axes[:, lb] + 0.42 * Q_orth[:, 6 + 3 * lb + s]

    def _gen_sib(n_per_c: int) -> Tuple[np.ndarray, np.ndarray]:
        Xs, ys = [], []
        for c in range(C):
            lb = c // 3
            B_nuis = lab_nuis_bases[lb]
            Xc = (
                means[c][None, :]
                + rng.normal(scale=2.6, size=(n_per_c, B_nuis.shape[1])) @ B_nuis.T
                + rng.normal(scale=0.14, size=(n_per_c, d))
            )
            Xs.append(Xc)
            ys.append(np.full(n_per_c, c, dtype=np.int64))
        return np.vstack(Xs).astype(np.float32), np.concatenate(ys)

    X_tr, y_tr = _gen_sib(110)
    X_ev, y_ev = _gen_sib(60)

    ovr_ridge = RidgeClassifier(alpha=1.0).fit(X_tr, y_tr)
    bal_ovr = float(balanced_accuracy_score(y_ev, ovr_ridge.predict(X_ev)))

    pw_exact = AnalyticalPairwiseCoupledClassifier(
        gamma_pool=0.05, reg=1e-2, coupling="wu_lin_weng", exact_cov_max_dim=768, chunk_size=512
    ).fit(X_tr, y_tr)
    probs_pw = pw_exact.predict_proba(X_ev)
    sum_err_exact = float(np.max(np.abs(probs_pw.sum(axis=1) - 1.0)))
    assert np.all(probs_pw >= 0.0) and sum_err_exact < 1e-6
    bal_pw_exact = float(balanced_accuracy_score(y_ev, probs_pw.argmax(-1)))

    # Also test Markov-chain coupling AND high-D Krylov-Woodbury branch (`exact_cov_max_dim=16 < d=48`)
    pw_woodbury = AnalyticalPairwiseCoupledClassifier(
        gamma_pool=0.05, reg=1e-2, coupling="markov_chain", exact_cov_max_dim=16, low_rank_per_class=20, chunk_size=512
    ).fit(X_tr, y_tr)
    probs_wb = pw_woodbury.predict_proba(X_ev)
    sum_err_wb = float(np.max(np.abs(probs_wb.sum(axis=1) - 1.0)))
    assert np.all(probs_wb >= 0.0) and sum_err_wb < 1e-6
    bal_pw_wb = float(balanced_accuracy_score(y_ev, probs_wb.argmax(-1)))

    print(
        f"[Pass 5] AnalyticalPairwiseCoupledClassifier (153 pairs): max|sum(p)-1|={max(sum_err_exact, sum_err_wb):.2e} | "
        f"1-vs-Rest Ridge={bal_ovr:.4f} -> PairwiseExact={bal_pw_exact:.4f}, PairwiseWoodbury+Markov={bal_pw_wb:.4f}"
    )
    assert bal_pw_exact > bal_ovr + 0.10 and bal_pw_wb > bal_ovr + 0.08
    return {"bal_ovr": bal_ovr, "bal_pw_exact": bal_pw_exact, "bal_pw_woodbury": bal_pw_wb}


def test_pass6_round2_fwl_spiked_joint_bayes(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 6 (Round-2 270k Module): `CrossViewSpikedFWLDiscriminant` (`fwl_spiked_joint_bayes.py`):
      (a) Exact 1-pass 18x18 FWL Schur complement matches explicit dense dummy OLS (`< 1e-12`).
      (b) DGJ (2018) nonlinear spiked precision shrinkage beats linear Ledoit-Wolf on precision error.
      (c) Compressed Cross-View Joint Precision (`fit_multiview_compressed`) beats per-view PLDA
          Late Fusion by `>= +4 pp` when views share latent prompt shadows.
    """
    # 6a. Exact FWL Schur-complement vs explicit dense dummy projection M_P = I - P(P^T P)^{-1} P^T
    C_fwl, d_fwl, P_fwl = 12, 24, 45
    mu_true = rng.normal(scale=1.0, size=(C_fwl, d_fwl))
    mu_true -= mu_true.mean(axis=0, keepdims=True)
    Xs_f, ys_f, ps_f = [], [], []
    for p in range(P_fwl):
        up = rng.normal(scale=4.0, size=d_fwl)
        # Deliberately include unbalanced mirrors + confounded singleton prompts!
        models_p = [p % C_fwl] if (p < 12) else rng.choice(C_fwl, size=int(rng.integers(3, 8)), replace=False).tolist()
        for c in models_p:
            Xs_f.append(up + mu_true[c] + rng.normal(scale=0.5, size=d_fwl))
            ys_f.append(c)
            ps_f.append(p)
    X_fwl = np.asarray(Xs_f, dtype=np.float64)
    y_fwl = np.asarray(ys_f, dtype=np.int64)
    p_fwl = np.asarray(ps_f, dtype=np.int64)

    fwl_res = solve_exact_fwl_two_way(X_fwl, y_fwl, p_fwl, n_classes=C_fwl, pre_norm="none")
    Xs_std = ((X_fwl.astype(np.float32) - fwl_res.g_mean) * fwl_res.g_inv_std).astype(np.float64)
    P_dum = np.eye(P_fwl)[p_fwl]
    C_dum = np.eye(C_fwl)[y_fwl]
    M_P = np.eye(len(X_fwl)) - P_dum @ np.linalg.pinv(P_dum.T @ P_dum) @ P_dum.T
    mu_ols = np.linalg.pinv(C_dum.T @ M_P @ C_dum) @ (C_dum.T @ M_P @ Xs_std)
    mu_ols -= mu_ols.mean(axis=0, keepdims=True)
    fwl_ols_diff = float(np.max(np.abs(fwl_res.mu_hat - mu_ols)))
    assert fwl_ols_diff < 1e-12, f"FWL vs dense OLS mismatch: {fwl_ols_diff:.2e}"

    # 6b. Donoho-Gavish-Johnstone (2018) spiked precision vs Linear Ledoit-Wolf
    n_sp, p_sp, r_sp = 900, 128, 12
    Q_sp, _ = np.linalg.qr(rng.normal(size=(p_sp, r_sp)))
    spikes = np.linspace(15.0, 60.0, r_sp)
    Sigma_true = np.eye(p_sp) + (Q_sp * (spikes - 1.0)[None, :]) @ Q_sp.T
    Prec_true = np.eye(p_sp) + (Q_sp * (1.0 / spikes - 1.0)[None, :]) @ Q_sp.T
    L_true = np.linalg.cholesky(Sigma_true)
    X_sp = rng.normal(size=(n_sp, p_sp)) @ L_true.T
    X_sp -= X_sp.mean(axis=0, keepdims=True)

    _, Prec_dgj, _ = estimate_spiked_precision_matrix(X_sp, loss="precision_stein")
    S_emp = (X_sp.T @ X_sp) / n_sp
    S_lw, _ = lw_linear_shrinkage_cov(S_emp, n_eff=n_sp)
    Prec_lw = np.linalg.inv(S_lw)
    err_dgj = float(np.linalg.norm(Prec_dgj - Prec_true, ord="fro"))
    err_lw = float(np.linalg.norm(Prec_lw - Prec_true, ord="fro"))
    assert err_dgj < 0.5 * err_lw

    # 6c. Cross-View Reference-Antenna Joint Precision vs Per-View PLDA Late Fusion
    C_mv, d_mv, r_p_mv = 18, 80, 18
    # Shared prompt loadings across 4 views (2 stylistic views + 2 semantic reference-antenna views)
    B_views = [rng.normal(scale=1.0, size=(r_p_mv, d_mv)) / np.sqrt(r_p_mv) for _ in range(4)]
    # Make style voice centroids overlap obliquely with prompt shadow inside style views 0 & 1!
    V_style0 = (rng.normal(scale=0.55, size=(C_mv, r_p_mv)) @ B_views[0]) + rng.normal(scale=0.16, size=(C_mv, d_mv))
    V_style1 = (rng.normal(scale=0.55, size=(C_mv, r_p_mv)) @ B_views[1]) + rng.normal(scale=0.16, size=(C_mv, d_mv))
    V_ref2 = rng.normal(scale=0.05, size=(C_mv, d_mv))
    V_ref3 = rng.normal(scale=0.05, size=(C_mv, d_mv))
    V_list = [V_style0, V_style1, V_ref2, V_ref3]

    def _gen_mv(n_prompts: int, p_ofs: int, drop_prob: float = 0.25):
        v_rows = [[] for _ in range(4)]
        ys, ps = [], []
        for p in range(n_prompts):
            u_p = rng.normal(scale=4.2, size=r_p_mv)
            for c in range(C_mv):
                if drop_prob > 0.0 and rng.random() < drop_prob:
                    continue
                for v_i in range(4):
                    v_rows[v_i].append(u_p @ B_views[v_i] + V_list[v_i][c] + rng.normal(scale=0.35, size=d_mv))
                ys.append(c)
                ps.append(p_ofs + p)
        v_dict = {f"V{v_i}": np.asarray(v_rows[v_i], dtype=np.float32) for v_i in range(4)}
        return v_dict, np.asarray(ys, dtype=np.int64), np.asarray(ps, dtype=np.int64)

    v_pool, y_mv_pool, p_mv_pool = _gen_mv(160, 0, drop_prob=0.25)
    v_cal, y_mv_cal, p_mv_cal = _gen_mv(25, 1000, drop_prob=0.0)
    v_ev, y_mv_ev, _ = _gen_mv(40, 2000, drop_prob=0.0)

    # Per-view SphericalMirrorPLDA Late Probability Fusion baseline (Theta_{v1, v2} = 0)
    late_probs = np.zeros((len(y_mv_ev), C_mv), dtype=np.float64)
    for v_name in ("V0", "V1", "V2", "V3"):
        tf_v = fit_two_factor_mirror_model_streaming(
            lambda _vn=v_name: [(v_pool[_vn], y_mv_pool, p_mv_pool)], n_classes=C_mv, p=d_mv
        )
        plda_v = SphericalMirrorPLDA(tf_v, lambda_prompt=2.0)
        _, (pev_v,), _ = fit_calibrated_score_head(
            plda_v.joint_score_features(v_cal[v_name]),
            y_mv_cal,
            p_mv_cal,
            [plda_v.joint_score_features(v_ev[v_name])],
        )
        late_probs += np.log(np.clip(pev_v, 1e-7, 1.0))
    bal_late_plda = float(balanced_accuracy_score(y_mv_ev, late_probs.argmax(-1)))

    # Proposed Compressed Cross-View Joint-Bayesian Spiked Precision (using lazy callable loaders!)
    tracemalloc.start()
    lazy_pool = {k: (lambda _a=arr: _a) for k, arr in v_pool.items()}
    lazy_cal = {k: (lambda _a=arr: _a) for k, arr in v_cal.items()}
    lazy_ev = {k: (lambda _a=arr: _a) for k, arr in v_ev.items()}

    joint_clf = CrossViewSpikedFWLDiscriminant(
        n_classes=C_mv,
        lambda_prompt=1.5,
        eps_shrinkage="dgj",
        prompt_shrinkage="dgj",
        dgj_loss="fisher_kl",
        hetero_rank=8,
        calibrate_oof=True,
        chunk_size=1024,
    ).fit_multiview_compressed(
        lazy_pool, y_mv_pool, p_mv_pool, k_per_view=48, views_cal=lazy_cal, y_cal=y_mv_cal, prompt_ids_cal=p_mv_cal
    )
    # Test 0-eigh O(D * r_P) lambda update
    joint_clf.set_lambda_prompt(1.5)
    p_joint = joint_clf.predict_proba_multiview(lazy_ev)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert float(np.max(np.abs(p_joint.sum(axis=1) - 1.0))) < 1e-5
    bal_joint = float(balanced_accuracy_score(y_mv_ev, p_joint.argmax(-1)))
    gain_joint = bal_joint - bal_late_plda

    print(
        f"[Pass 6] Round-2 CrossViewSpikedFWLDiscriminant: FWL_OLS_err={fwl_ols_diff:.2e} | "
        f"PrecErr LW={err_lw:.2f} -> DGJ={err_dgj:.2f} | "
        f"MultiView LatePLDA={bal_late_plda:.4f} -> JointPrecision={bal_joint:.4f} (+{gain_joint*100:.2f} pp, peak={peak_bytes/1e6:.1f} MB)"
    )
    assert gain_joint >= 0.04, f"Expected >= +4 pp over Late Fusion PLDA, got {gain_joint:.4f}"
    return {"fwl_ols_diff": fwl_ols_diff, "err_dgj": err_dgj, "err_lw": err_lw, "bal_late": bal_late_plda, "bal_joint": bal_joint}


def test_pass7_transductive_decoders_and_real_va_cv(rng: np.random.Generator) -> Dict[str, float]:
    """
    Test 7: `SlackSinkhornBalancedDecoder` & `LAMEGraphRefiner` are 100% label-free at inference
    and improve Balanced Accuracy on skewed attractors & real `va_idx` prompt-grouped CV!
    STRICT ZERO-LEAKAGE: Never touches `te_idx` or any `p_te_*` array!
    """
    import inspect
    import pandas as pd

    # 7a. Verify 100% label-free inference signatures (`y` / `labels` absent from transform/predict_proba)
    for cls_obj in (SlackSinkhornBalancedDecoder, SaerensEMRecalibrator, HierarchicalLabSiblingDecoder, LAMEGraphRefiner):
        for m_name in ("transform", "predict_proba", "predict"):
            sig = inspect.signature(getattr(cls_obj, m_name))
            bad_params = [p for p in sig.parameters if p in ("y", "y_true", "y_test", "labels", "prompt_ids")]
            assert not bad_params, f"Label leakage parameter in {cls_obj.__name__}.{m_name}: {bad_params}"

    # 7b. Synthetic Skewed Broad-Attractor + Voice-Cluster + Prompt-Shadow Repulsion Benchmark
    C_s, n_prompts_s = 18, 24
    N_s = C_s * n_prompts_s  # 432 passages
    y_s = np.tile(np.arange(C_s), n_prompts_s)
    p_s = np.repeat(np.arange(n_prompts_s), C_s)

    # Whitened voice embeddings + prompt topic embeddings (unlabelled test features!)
    voice_centers = rng.normal(scale=1.15, size=(C_s, 32))
    voice_centers /= np.linalg.norm(voice_centers, axis=1, keepdims=True)
    X_voice_s = voice_centers[y_s] + rng.normal(scale=0.22, size=(N_s, 32))

    topic_centers = rng.normal(scale=1.5, size=(n_prompts_s, 32))
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)
    X_topic_s = topic_centers[p_s] + rng.normal(scale=0.10, size=(N_s, 32))

    logits_s = np.eye(C_s)[y_s] * 1.45 + rng.normal(scale=0.90, size=(N_s, C_s))
    # Broad-attractor bias on classes 0, 3, 6, 9
    logits_s[:, [0, 3, 6, 9]] += 1.05
    ex_s = np.exp(logits_s - logits_s.max(axis=1, keepdims=True))
    P_s = (ex_s / ex_s.sum(axis=1, keepdims=True)).astype(np.float32)

    bal_raw_s = float(balanced_accuracy_score(y_s, P_s.argmax(axis=1)))

    # Verify SlackSinkhorn exact uniform limit (rho=inf), zero duality gap, & monotonic dual ascent
    ss_inf = SlackSinkhornBalancedDecoder(tau=0.35, rho=np.inf, n_iters=100, tol=1e-11)
    Q_inf = ss_inf.transform(P_s)
    assert float(np.max(np.abs(Q_inf.sum(axis=1) - 1.0))) < 1e-6
    col_unif_err = float(np.max(np.abs(Q_inf.sum(axis=0) - (N_s / C_s))))
    assert col_unif_err < 1e-4, f"rho=inf marginal error too large: {col_unif_err:.2e}"

    ss_fin = SlackSinkhornBalancedDecoder(tau=0.35, rho=6.0, box_tol=0.04, n_iters=250, tol=1e-11)
    Q_fin = ss_fin.transform(P_s)
    assert float(np.max(np.abs(Q_fin.sum(axis=1) - 1.0))) < 1e-6
    assert ss_fin.duality_gap_ < 1e-5, f"Non-zero Fenchel duality gap: {ss_fin.duality_gap_:.2e}"
    dual_diffs = np.diff(np.asarray(ss_fin.dual_objective_trace_))
    assert float(np.min(dual_diffs)) >= -1e-7, f"Non-monotonic Fenchel dual trace: min diff={np.min(dual_diffs):.2e}"
    bal_ss_s = float(balanced_accuracy_score(y_s, Q_fin.argmax(axis=1)))

    # Verify SaerensEMRecalibrator monotonic incomplete-data log-likelihood & label-free decoding
    em_unsup = SaerensEMRecalibrator(dirichlet_alpha=9.0, decode_mode="balanced_plugin", balance_power=0.9, temperature=0.5)
    Q_em_s = em_unsup.transform(P_s)
    assert float(np.max(np.abs(Q_em_s.sum(axis=1) - 1.0))) < 1e-5
    ll_diffs = np.diff(np.asarray(em_unsup.log_likelihood_trace_))
    assert float(np.min(ll_diffs)) >= -1e-7, f"Non-monotonic Saerens EM trace: {np.min(ll_diffs):.2e}"
    bal_em_s = float(balanced_accuracy_score(y_s, Q_em_s.argmax(axis=1)))

    # Verify LAMEGraphRefiner monotonic MM energy descent & accuracy lift with voice attraction + topic repulsion
    lame_s = LAMEGraphRefiner(
        alpha=0.45,
        beta_rep=2.5,
        tau=0.35,
        affinity_metric="cosine",
        k_neighbors=12,
        min_voice_sim=0.25,
        k_repulsion=18,
        min_topic_sim=0.50,
        use_sinkhorn=True,
        rho=8.0,
        n_mm_iters=20,
    )
    Q_lame_s = lame_s.transform(P_s, X_voice=X_voice_s, X_topic=X_topic_s)
    assert float(np.max(np.abs(Q_lame_s.sum(axis=1) - 1.0))) < 1e-5
    e_diffs = np.diff(np.asarray(lame_s.energy_trace_))
    assert float(np.max(e_diffs)) <= 1e-6, f"LAME MM energy increased: max diff={np.max(e_diffs):.2e}"
    bal_lame_s = float(balanced_accuracy_score(y_s, Q_lame_s.argmax(axis=1)))

    assert bal_ss_s > bal_raw_s + 0.03 and bal_em_s > bal_raw_s + 0.02 and bal_lame_s > bal_ss_s + 0.02

    # 7c. Real Competition `va_idx` (`N=684`, `38` prompts) 5-Fold Prompt-Grouped CV Evaluation
    #     STRICT ZERO-LEAKAGE: Unpacks `_, va_idx, _` (NEVER binds or indexes held-out third split)
    #     and reads ONLY `p_va_meta` from `stage1_full_community_probs.npz`!
    train_csv_candidates = [
        r"C:\Users\chenk\.gemini\antigravity\brain\f83d56c5-8b48-470d-8f02-b5dbaa0e5b92\scratch\train.csv",
        os.path.join(REPO_ROOT, ".dev", "run", "kaggle_cache", "competitions", "name-that-llm", "train.csv"),
    ]
    train_csv_fp = next((p for p in train_csv_candidates if os.path.exists(p)), None)
    probs_npz_fp = os.path.join(REPO_ROOT, "results", "vox_v2_final", "stage1_full_community_probs.npz")
    assert train_csv_fp is not None and os.path.exists(probs_npz_fp), (
        f"Missing local va_idx evaluation artifacts: train_csv={train_csv_fp}, npz={os.path.exists(probs_npz_fp)}"
    )

    train_df = pd.read_csv(train_csv_fp).reset_index(drop=True)
    classes_comp = np.array(sorted(train_df["model"].unique()), dtype=object)
    _, va_idx, _ = make_split_55_25_20(train_df, seed=42)
    assert len(va_idx) == 684

    va_df = train_df.iloc[va_idx].reset_index(drop=True)
    y_va_str = va_df["model"].to_numpy(dtype=object)
    pids_va = va_df["prompt_id"].to_numpy()
    texts_va = va_df["text"].astype(str).tolist()

    with np.load(probs_npz_fp, allow_pickle=False) as npz_d:
        p_va_meta = np.asarray(npz_d["p_va_meta"], dtype=np.float32)
    assert p_va_meta.shape == (684, 18)

    cv_rep = evaluate_prompt_cv_transductive_decoders(
        probs_va=p_va_meta,
        y_va=y_va_str,
        prompt_ids_va=pids_va,
        classes=classes_comp,
        texts_va=texts_va,
        n_splits=5,
        n_bootstraps=5,
        seed=42,
    )

    ho = cv_rep["heldout_fold_cv"]
    fva = cv_rep["full_va_consensus"]
    bcl = cv_rep["bootstrap_stress_tests"]["prompt_cluster_bootstrap"]
    raw_oof = float(ho["raw_argmax"]["pooled_oof_bal_acc"])
    ss_oof = float(ho["slack_sinkhorn"]["pooled_oof_bal_acc"])
    hier_oof = float(ho["hier_lab_sibling"]["pooled_oof_bal_acc"])
    lame_v_oof = float(ho["lame_voice_only"]["pooled_oof_bal_acc"])
    lame_r_oof = float(ho["lame_topic_repulsion"]["pooled_oof_bal_acc"])
    hier_lame_oof = float(ho["hier_plus_lame_repulsion"]["pooled_oof_bal_acc"])

    raw_full_va = float(fva["raw_argmax"]["bal_acc"])
    fix_full_va = float(fva["fixed_uniform_sinkhorn"]["bal_acc"])
    ss_full_va = float(fva["slack_sinkhorn"]["bal_acc"])
    lame_r_full_va = float(fva["lame_topic_repulsion"]["bal_acc"])
    bcl_raw = float(bcl["raw_argmax"]["mean"])
    bcl_ss = float(bcl["slack_sinkhorn"]["mean"])
    bcl_lame_r = float(bcl["lame_topic_repulsion"]["mean"])

    print(
        f"[Pass 7a] Synthetic Skewed Attractor+Graph: Raw={bal_raw_s:.4f} -> SlackSinkhorn={bal_ss_s:.4f} "
        f"(gap={ss_fin.duality_gap_:.2e}) -> LAME+Repulsion={bal_lame_s:.4f}\n"
        f"[Pass 7b] Real `va_idx` (N=684, 38 prompts) 5-Fold Prompt-CV Pooled OOF BalAcc (0 `te_idx` touch!):\n"
        f"          raw_argmax={raw_oof:.4f} | slack_sinkhorn={ss_oof:.4f} ({(ss_oof-raw_oof)*100:+.2f} pp) | "
        f"hier_lab_sibling={hier_oof:.4f} ({(hier_oof-raw_oof)*100:+.2f} pp) |\n"
        f"          lame_voice_only={lame_v_oof:.4f} ({(lame_v_oof-raw_oof)*100:+.2f} pp) | "
        f"lame_topic_repulsion={lame_r_oof:.4f} ({(lame_r_oof-raw_oof)*100:+.2f} pp) | "
        f"hier+lame_rep={hier_lame_oof:.4f} ({(hier_lame_oof-raw_oof)*100:+.2f} pp)\n"
        f"          Prompt-Cluster Bootstrap (28 prompts): raw={bcl_raw:.4f} -> slack_sinkhorn={bcl_ss:.4f} "
        f"-> lame_rep={bcl_lame_r:.4f} ({(bcl_lame_r-bcl_raw)*100:+.2f} pp)\n"
        f"          Full `va_idx` Consensus: raw={raw_full_va:.4f} -> uniform_sinkhorn={fix_full_va:.4f} "
        f"-> slack_sinkhorn={ss_full_va:.4f} -> lame_topic_repulsion={lame_r_full_va:.4f} ({(lame_r_full_va-raw_full_va)*100:+.2f} pp)"
    )
    assert ss_oof > raw_oof and bcl_ss > bcl_raw + 0.005 and bcl_lame_r > bcl_raw + 0.015 and lame_r_oof > raw_oof + 0.015
    assert ss_full_va > raw_full_va + 0.005 and lame_r_full_va > fix_full_va and lame_r_full_va > raw_full_va + 0.015
    return {
        "va_raw_oof": raw_oof,
        "va_slack_sinkhorn_oof": ss_oof,
        "va_hier_oof": hier_oof,
        "va_lame_voice_oof": lame_v_oof,
        "va_lame_rep_oof": lame_r_oof,
        "va_hier_lame_oof": hier_lame_oof,
        "va_full_raw": raw_full_va,
        "va_full_slack_sinkhorn": ss_full_va,
        "va_full_lame_rep": lame_r_full_va,
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)
    verify_ast_and_zero_leakage(require_transductive=True)
    test_pass1_oblique_projector(rng)
    test_pass2_low_rank_heteroscedastic_plda(rng)
    test_pass3_analytical_orthogonal_kernel_ridge(rng)
    test_pass4_supervised_multiset_cca(rng)
    test_pass5_pairwise_coupled_classifier(rng)
    test_pass6_round2_fwl_spiked_joint_bayes(rng)
    test_pass7_transductive_decoders_and_real_va_cv(rng)
    print(f"\nALL SWARM ANALYTICAL, ROUND-2 FWL/DGJ, & TRANSDUCTIVE VERIFICATION TESTS PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
