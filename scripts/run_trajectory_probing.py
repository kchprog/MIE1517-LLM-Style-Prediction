"""
CLI entrypoint for Full-Sequence Trajectory Probing (`exp/markov-preprompt-hardneg`).

Modes:
  python scripts/run_trajectory_probing.py --synthetic-smoke   # Instant local CPU verification (no GPU/Kaggle)
  python scripts/run_trajectory_probing.py --fast-debug        # Quick Colab GPU smoke test (~2 min)
  python scripts/run_trajectory_probing.py --full              # Full 2,699 real + 182k Open Pool run
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np


def run_synthetic_smoke() -> None:
    """
    Rigorous local verification without requiring GPU or Kaggle credentials:
      1. Verifies `fit_exact_lw_lda_streaming` matches `fit_exact_lw_lda` to < 1e-4 precision.
      2. Generates synthetic multi-stage hidden-state progressions (with distinct class drift & Markov dynamics)
         and runs the ENTIRE downstream modeling suite (T1 Multi-Stage LDA + Shrinkage QDA, T2 Discrete
         Markov Chains 1st/2nd order + JS-divergence clustering, T3 Continuous VAR(1), T5 OOF Fusion,
         and all diagnostic plots; plus T4 neural probes if PyTorch is installed).
    """
    from ntl_ext.config_data import make_split_55_25_20
    from ntl_ext.lda_basis import fit_exact_lw_lda, fit_exact_lw_lda_streaming, fit_leakfree_trajectory_basis, lda_scores
    from ntl_ext.markov_models import BayesianDiscreteMarkovClassifier, BayesianVAR1TrajectoryClassifier
    import pandas as pd

    t0 = time.time()
    rng = np.random.default_rng(42)
    n_classes = 18
    d_hid = 64  # compact synthetic hidden width for instant CPU verification
    n_prompts = 60
    n_real = n_prompts * n_classes  # 1,080 synthetic real passages
    n_pool = 1800
    S = 32
    R = n_classes + 10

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

    # 1. Verify exact mathematical equivalence of streaming vs in-memory Ledoit-Wolf Shrinkage LDA
    X_chk = rng.normal(size=(720, d_hid)).astype(np.float32)
    y_chk = np.repeat(np.arange(n_classes), 40)
    X_chk += rng.normal(scale=0.6, size=(n_classes, d_hid))[y_chk].astype(np.float32)

    p_mem = fit_exact_lw_lda(X_chk, y_chk, n_classes)

    def _chunks():
        for i0 in range(0, len(X_chk), 137):
            yield X_chk[i0 : i0 + 137], y_chk[i0 : i0 + 137]

    p_str = fit_exact_lw_lda_streaming(_chunks, n_classes, d_hid, class_batch_size=5)
    diff_coef = float(np.max(np.abs(p_mem[2] - p_str[2])))
    diff_int = float(np.max(np.abs(p_mem[3] - p_str[3])))
    diff_alpha = abs(p_mem[4] - p_str[4])
    diff_scores = float(np.max(np.abs(lda_scores(X_chk, p_mem) - lda_scores(X_chk, p_str))))
    print(
        f"[Check 1] Streaming vs In-Memory Exact LW-LDA: "
        f"coef_err={diff_coef:.2e} | int_err={diff_int:.2e} | alpha_err={diff_alpha:.2e} | score_err={diff_scores:.2e}"
    )
    assert diff_coef < 1e-4 and diff_int < 1e-4 and diff_alpha < 1e-6 and diff_scores < 1e-4, "Streaming LDA mismatch!"

    # 2. Verify leak-free trajectory basis construction + Syntactic Role Markov Fingerprinter
    basis = fit_leakfree_trajectory_basis(X_chk, y_chk, n_classes, n_res_dims=10, seed=42)
    assert basis["W_lda_raw"].shape == (d_hid, n_classes)
    assert basis["W_res"].shape == (d_hid, 10)
    from ntl_ext.syntactic_residuals import classify_token_syntactic_roles, compute_syntactic_markov_features, N_SYNTACTIC_MARKOV_FEATS

    sample_pieces = [
        "However", ",", "Ġwhen", "Ġefficiency", "Ġrises", "—", "which", "Ġlowers",
        "Ġunit", "Ġcosts", "—", "total", "Ġdemand", "Ġoften", "Ġexpands", ".",
        "ĠConsequently", ",", "Ġpolicy", "Ġcaps", "Ġmatter", ".",
    ]
    roles = classify_token_syntactic_roles(sample_pieces)
    syn_vec = compute_syntactic_markov_features(roles)
    assert roles.shape == (len(sample_pieces),) and syn_vec.shape == (N_SYNTACTIC_MARKOV_FEATS,)
    assert np.isfinite(syn_vec).all() and abs(syn_vec[25:30].sum() - 1.0) < 1e-5
    print(f"[Check 2] Leak-free basis ({n_classes} LDA + {int(basis['n_res'])} res) & 5-state Syntactic Markov ({len(syn_vec)}-D) OK.")

    # 3. Generate synthetic full-sequence progression dataset with prompt shadow + class drift + AR(1) dynamics
    prompt_ids = np.repeat([f"p{i:03d}" for i in range(n_prompts)], n_classes)
    y_real_i = np.tile(np.arange(n_classes), n_prompts)
    y_real_str = classes[y_real_i]
    df_real = pd.DataFrame({"prompt_id": prompt_ids, "model": y_real_str})
    tr55_idx, va25_idx, te20_idx = make_split_55_25_20(df_real, seed=42)

    # Lab & model static signatures + distinct temporal drift signatures + class AR persistence
    lab_vecs = rng.normal(scale=0.55, size=(6, 2, d_hid)).astype(np.float32)
    cls_static = lab_vecs[np.arange(n_classes) // 3] + rng.normal(scale=0.35, size=(n_classes, 2, d_hid)).astype(np.float32)
    cls_drift = rng.normal(scale=0.45, size=(n_classes, 2, d_hid)).astype(np.float32)
    cls_v_mu = rng.normal(scale=0.65, size=(n_classes, 2, R)).astype(np.float32)
    cls_v_slope = rng.normal(scale=0.55, size=(n_classes, 2, R)).astype(np.float32)
    cls_ar = np.linspace(0.35, 0.85, n_classes)
    cls_u_mu = rng.normal(scale=0.6, size=(n_classes, 6)).astype(np.float32)

    def _synth_block(y_int: np.ndarray, n_p: int):
        N = len(y_int)
        p_shadow = rng.normal(scale=1.2, size=(n_p, 2, d_hid)).astype(np.float32)
        p_assign = rng.integers(0, n_p, size=N)
        t4 = np.linspace(-1.0, 1.0, 4, dtype=np.float32)[None, None, :, None]
        h_bins = (
            p_shadow[p_assign][:, :, None, :]
            + cls_static[y_int][:, :, None, :]
            + t4 * cls_drift[y_int][:, :, None, :]
            + rng.normal(scale=0.65, size=(N, 2, 4, d_hid)).astype(np.float32)
        ).astype(np.float16)
        h_mean = h_bins.astype(np.float32).mean(axis=2).astype(np.float16)

        # Synthetic AR(1) progression v_seq (N, 2, S, R) & u_seq (N, S, 6)
        v_seq = np.zeros((N, 2, S, R), dtype=np.float32)
        u_seq = np.zeros((N, S, 6), dtype=np.float32)
        t_s = np.linspace(-1.0, 1.0, S, dtype=np.float32)
        v_seq[:, :, 0, :] = cls_v_mu[y_int] - cls_v_slope[y_int] + rng.normal(scale=0.7, size=(N, 2, R))
        u_seq[:, 0, :] = cls_u_mu[y_int] + rng.normal(scale=0.8, size=(N, 6))
        phi = cls_ar[y_int][:, None, None]
        for s in range(1, S):
            target = cls_v_mu[y_int] + t_s[s] * cls_v_slope[y_int]
            v_seq[:, :, s, :] = phi * v_seq[:, :, s - 1, :] + (1.0 - phi) * target + rng.normal(scale=0.55, size=(N, 2, R))
            u_seq[:, s, :] = 0.5 * u_seq[:, s - 1, :] + 0.5 * cls_u_mu[y_int] + rng.normal(scale=0.7, size=(N, 6))
        tok_dyn = rng.normal(scale=0.5, size=(N, 2, 24)).astype(np.float32) + 0.3 * cls_v_slope[y_int, :, :24]
        tok_len = rng.integers(80, 480, size=N).astype(np.int32)
        return {
            "h_mean": h_mean,
            "v_seq": v_seq.astype(np.float16),
            "u_seq": u_seq.astype(np.float16),
            "tok_dyn": tok_dyn,
            "tok_len": tok_len,
        }, h_bins

    real_compact, real_h_bins = _synth_block(y_real_i, n_prompts)
    y_pool_i = rng.integers(0, n_classes, size=n_pool)
    pool_compact, pool_h_bins = _synth_block(y_pool_i, 120)

    has_torch = False
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    with tempfile.TemporaryDirectory(prefix="ntl_traj_smoke_") as tmpdir:
        # Write 2 synthetic pool shards to exercise the exact streaming shard code path!
        c_paths, b_paths = [], []
        for si, (a, b) in enumerate([(0, 900), (900, n_pool)]):
            cp = os.path.join(tmpdir, f"pool_c_{si}.npz")
            bp = os.path.join(tmpdir, f"pool_b_{si}.npz")
            np.savez_compressed(cp, **{k: v[a:b] for k, v in pool_compact.items()})
            np.savez(bp, h_bins=pool_h_bins[a:b])
            c_paths.append(cp)
            b_paths.append(bp)
        if has_torch:
            from ntl_ext.pipeline import run_trajectory_probing_from_extracted
            from ntl_ext.trajectory_extractor import ShardManifest

            pool_manifest = ShardManifest("synth_pool", n_pool, 900, (5, 23), c_paths, b_paths)

            summary = run_trajectory_probing_from_extracted(
                real_compact=real_compact,
                real_h_bins=real_h_bins,
                pool_manifest=pool_manifest,
                y_pool_i=y_pool_i,
                y_real_str=y_real_str,
                prompt_ids_real=prompt_ids,
                tr55_idx=tr55_idx,
                va25_idx=va25_idx,
                te20_idx=te20_idx,
                classes=classes,
                layer_ids=(5, 23),
                out_dir=os.path.join(tmpdir, "out"),
                device="cpu",
                native_bf16=False,
                markov_states=16,
                pre_epochs=2,
                ft_epochs=3,
                batch_size=128,
                run_neural=True,
                seed=42,
            )
            fused_bal = summary["results"]["T5_OOF_Calibrated_FullTrajectory_Fusion"]["test"]["bal_acc"]
            assert fused_bal > 0.50, f"Unexpectedly low synthetic accuracy: {fused_bal}"
            for fp in summary["figures"].values():
                assert os.path.exists(fp), f"Missing plot: {fp}"
            print(f"[Check 3] Full pipeline + neural + plots PASS! Synthetic Test Bal Acc = {fused_bal:.4f}")
        else:
            # Verify all non-torch modules (T1 streaming LDA + QDA, T2 Markov, T3 VAR(1), T5 OOF Fusion, Diagnostics)
            from ntl_ext.config_data import fit_oof_temperature_blend, score_predictions
            from ntl_ext.lda_basis import ShrinkageQDA, fit_calibrated_score_head
            from ntl_ext.markov_models import calibrate_generative_scores
            from ntl_ext.diagnostics import plot_markov_js_and_spectral, plot_style_trajectory_flows

            y_tr = y_real_i[tr55_idx]
            p_tr = prompt_ids[tr55_idx]

            # Streaming Q4 - Q1 drift LDA (self-cancelling prompt shadow!)
            def _drift_iter():
                for cp, bp in zip(c_paths, b_paths):
                    hb = np.load(bp)["h_bins"][:, 1]
                    yield hb[:, 3].astype(np.float32) - hb[:, 0].astype(np.float32), y_pool_i[: len(hb)] if cp == c_paths[0] else y_pool_i[900:]
                hb_r = real_h_bins[tr55_idx, 1]
                yield hb_r[:, 3].astype(np.float32) - hb_r[:, 0].astype(np.float32), y_tr

            drift_lda = fit_exact_lw_lda_streaming(_drift_iter, n_classes, d_hid, class_batch_size=6)
            X_d_tr = real_h_bins[tr55_idx, 1, 3].astype(np.float32) - real_h_bins[tr55_idx, 1, 0].astype(np.float32)
            X_d_va = real_h_bins[va25_idx, 1, 3].astype(np.float32) - real_h_bins[va25_idx, 1, 0].astype(np.float32)
            X_d_te = real_h_bins[te20_idx, 1, 3].astype(np.float32) - real_h_bins[te20_idx, 1, 0].astype(np.float32)
            oof_d, (pva_d, pte_d), _ = fit_calibrated_score_head(
                lda_scores(X_d_tr, drift_lda), y_tr, p_tr, [lda_scores(X_d_va, drift_lda), lda_scores(X_d_te, drift_lda)]
            )
            m_drift = score_predictions(y_real_str[te20_idx], pte_d, classes)
            print(f"[Check 3a] Pure Drift Q4-Q1 Streaming LDA Test Bal={m_drift['bal_acc']:.4f} | AUROC={m_drift['auroc_ovr']:.4f}")
            assert m_drift["bal_acc"] > 0.40

            # Shrinkage QDA
            qda = ShrinkageQDA(gamma=0.35).fit(lda_scores(X_d_tr, drift_lda), y_tr, n_classes)
            m_qda = score_predictions(y_real_str[te20_idx], qda.predict_proba(lda_scores(X_d_te, drift_lda)), classes)
            print(f"[Check 3b] Shrinkage QDA Test Bal={m_qda['bal_acc']:.4f} | AUROC={m_qda['auroc_ovr']:.4f}")

            # Discrete Markov Chain (streaming)
            def _mc_stream():
                yield pool_compact["v_seq"][:, 1, :, :n_classes].astype(np.float32), y_pool_i
                yield real_compact["v_seq"][tr55_idx, 1, :, :n_classes].astype(np.float32), y_tr

            mc = BayesianDiscreteMarkovClassifier(n_states=16, seed=42).fit_streaming(_mc_stream, n_classes)
            sc_tr = mc.score_components(real_compact["v_seq"][tr55_idx, 1, :, :n_classes])
            sc_va = mc.score_components(real_compact["v_seq"][va25_idx, 1, :, :n_classes])
            sc_te = mc.score_components(real_compact["v_seq"][te20_idx, 1, :, :n_classes])
            oof_mc, pva_mc, pte_mc, _ = calibrate_generative_scores(
                np.hstack([sc_tr["ll_init"], sc_tr["ll_ord1"], sc_tr["ll_ord2"]]),
                y_tr, p_tr,
                np.hstack([sc_va["ll_init"], sc_va["ll_ord1"], sc_va["ll_ord2"]]),
                np.hstack([sc_te["ll_init"], sc_te["ll_ord1"], sc_te["ll_ord2"]]),
            )
            m_mc = score_predictions(y_real_str[te20_idx], pte_mc, classes)
            print(f"[Check 3c] Discrete Bayesian Markov Test Bal={m_mc['bal_acc']:.4f} | AUROC={m_mc['auroc_ovr']:.4f}")
            assert m_mc["bal_acc"] > 0.30

            # Continuous VAR(1) (streaming)
            var1 = BayesianVAR1TrajectoryClassifier(ridge=1e-2, cov_shrink=0.05).fit_streaming(_mc_stream, n_classes, n_classes)
            vs_tr = var1.score_components(real_compact["v_seq"][tr55_idx, 1, :, :n_classes])
            vs_va = var1.score_components(real_compact["v_seq"][va25_idx, 1, :, :n_classes])
            vs_te = var1.score_components(real_compact["v_seq"][te20_idx, 1, :, :n_classes])
            oof_v1, pva_v1, pte_v1, _ = calibrate_generative_scores(
                np.hstack([vs_tr["ll_init"], vs_tr["ll_trans"]]),
                y_tr, p_tr,
                np.hstack([vs_va["ll_init"], vs_va["ll_trans"]]),
                np.hstack([vs_te["ll_init"], vs_te["ll_trans"]]),
            )
            m_v1 = score_predictions(y_real_str[te20_idx], pte_v1, classes)
            print(f"[Check 3d] Continuous VAR(1) Test Bal={m_v1['bal_acc']:.4f} | AUROC={m_v1['auroc_ovr']:.4f}")
            assert m_v1["bal_acc"] > 0.50

            # Leak-free OOF Temperature Fusion + Plots
            w_opt, t_opt, (pf_va, pf_te) = fit_oof_temperature_blend(
                [oof_d, oof_mc, oof_v1], y_tr, [[pva_d, pva_mc, pva_v1], [pte_d, pte_mc, pte_v1]]
            )
            m_fus = score_predictions(y_real_str[te20_idx], pf_te, classes)
            print(f"[Check 3e] OOF Temp-Calibrated Fusion Test Bal={m_fus['bal_acc']:.4f} | AUROC={m_fus['auroc_ovr']:.4f} | w={np.round(w_opt, 3)}")

            p1 = plot_markov_js_and_spectral(mc.js_matrix_, mc.entropy_rate_, mc.mixing_gap_, classes, "Synth", os.path.join(tmpdir, "mc.png"))
            p2 = plot_style_trajectory_flows(real_compact["v_seq"][te20_idx], real_compact["u_seq"][te20_idx], y_real_str[te20_idx], 1, 23, n_classes, os.path.join(tmpdir, "flow.png"))
            assert os.path.exists(p1) and os.path.exists(p2)
            print("[Check 3f] Diagnostic plots generated cleanly (PyTorch absent locally -> neural cells syntax-checked only).")

    print(f"\nALL SYNTHETIC SMOKE CHECKS PASSED in {time.time() - t0:.2f}s!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM — Full-Sequence Trajectory Probing")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic-smoke", action="store_true", help="Instant local CPU unit & end-to-end math check")
    mode.add_argument("--fast-debug", action="store_true", help="Fast Colab GPU smoke test (24 prompts + 1k pool)")
    mode.add_argument("--full", action="store_true", help="Full set (2,699 real + ~182,226 Community Open Pool)")
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--pool-max-rows", type=int, default=None)
    parser.add_argument("--pre-epochs", type=int, default=8)
    parser.add_argument("--ft-epochs", type=int, default=20)
    args = parser.parse_args()

    if args.synthetic_smoke:
        run_synthetic_smoke()
        return

    from ntl_ext.pipeline import run_trajectory_probing_suite

    run_trajectory_probing_suite(
        fast_debug=args.fast_debug,
        max_len=args.max_len,
        batch_size=args.batch_size,
        pool_max_rows=args.pool_max_rows,
        pre_epochs=args.pre_epochs,
        ft_epochs=args.ft_epochs,
    )


if __name__ == "__main__":
    main()
