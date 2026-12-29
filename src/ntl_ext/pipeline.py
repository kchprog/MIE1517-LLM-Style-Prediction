"""
End-to-end leak-free Full-Sequence Trajectory Probing pipeline (fit on full 182k pool + tr55,
evaluated strictly on va25 [684] and untouched te20 [558]).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config_data import (
    EnvConfig,
    fit_oof_temperature_blend,
    load_competition_data,
    load_full_open_pool,
    log_prob_blend,
    make_split_55_25_20,
    score_predictions,
    setup_environment,
)
from .diagnostics import (
    plot_attention_profile,
    plot_markov_js_and_spectral,
    plot_model_comparison_and_disagreement,
    plot_stage_progression_curve,
    plot_style_trajectory_flows,
)
from .hard_residual_supcon import train_drift_hard_supcon
from .lda_basis import fit_calibrated_score_head, fit_exact_lw_lda, fit_exact_lw_lda_streaming, lda_scores
from .markov_models import (
    BayesianDiscreteMarkovClassifier,
    BayesianVAR1TrajectoryClassifier,
    calibrate_generative_scores,
)
from .neural_trajectory_probes import (
    fit_trajectory_normalizer_streaming,
    run_multistage_full4096_trajectory_lda,
    train_trajectory_neural_probe,
)
from .syntactic_residuals import RESIDUAL_VIEW_NAMES
from .trajectory_extractor import (
    PROBE_MODEL_DEFAULT,
    TARGET_LAYERS_DEFAULT,
    ShardManifest,
    build_or_load_trajectory_basis,
    extract_full_sequence_trajectories,
    free_gpu,
    iter_compact_shards,
    iter_h_bins_stage_chunks,
    iter_h_res_view_chunks,
    load_compact_manifest,
    load_h_bins_manifest,
    load_h_res_manifest,
    load_qwen_observer,
)


def _ols_residualize(
    Y_tr: np.ndarray,
    C_tr: np.ndarray,
    Y_evals: List[np.ndarray],
    C_evals: List[np.ndarray],
    ridge: float = 1e-4,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Strictly leak-free OLS shared-variance deflation:
    Regresses out nuisance/shared confound matrix `C` (e.g., length polynomials `[1, log(1+T), T, 1/sqrt(T)]`
    or Static M4 global-mean logits) fit ONLY on `tr55`, returning orthogonalized residuals `Y _|_ C`.
    """
    C64 = np.asarray(C_tr, dtype=np.float64)
    Y64 = np.asarray(Y_tr, dtype=np.float64)
    k = C64.shape[1]
    lhs = C64.T @ C64 + ridge * np.eye(k, dtype=np.float64)
    B = np.linalg.solve(lhs, C64.T @ Y64)  # (k, D)
    Y_tr_res = (Y64 - C64 @ B).astype(np.float32)
    out_evals = [
        (np.asarray(Ye, dtype=np.float64) - np.asarray(Ce, dtype=np.float64) @ B).astype(np.float32)
        for Ye, Ce in zip(Y_evals, C_evals)
    ]
    return Y_tr_res, out_evals


def _length_confound_basis(tok_len: np.ndarray) -> np.ndarray:
    t = np.maximum(np.asarray(tok_len, dtype=np.float64), 1.0)
    return np.column_stack([np.ones_like(t), np.log1p(t), t / 512.0, 1.0 / np.sqrt(t)])


def _eval_and_record(
    store: Dict[str, Dict[str, Dict[str, float]]],
    key: str,
    y_va_str: np.ndarray,
    p_va: np.ndarray,
    y_te_str: np.ndarray,
    p_te: np.ndarray,
    classes: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    rec = {
        "val": score_predictions(y_va_str, p_va, classes),
        "test": score_predictions(y_te_str, p_te, classes),
    }
    store[key] = rec
    v, t = rec["val"], rec["test"]
    print(
        f"  {key:36s} | Bal={v['bal_acc']:.4f}/{t['bal_acc']:.4f} "
        f"| AUROC={v['auroc_ovr']:.4f}/{t['auroc_ovr']:.4f} "
        f"| Lab={v['lab_bal_acc']:.4f}/{t['lab_bal_acc']:.4f} "
        f"| Top3={v['top3']:.4f}/{t['top3']:.4f}"
    )
    return rec


def run_trajectory_probing_from_extracted(
    real_compact: Dict[str, np.ndarray],
    real_h_bins: np.ndarray,
    pool_manifest: Optional[ShardManifest],
    y_pool_i: Optional[np.ndarray],
    y_real_str: np.ndarray,
    prompt_ids_real: np.ndarray,
    tr55_idx: np.ndarray,
    va25_idx: np.ndarray,
    te20_idx: np.ndarray,
    classes: np.ndarray,
    layer_ids: Tuple[int, ...],
    out_dir: str,
    real_h_res: Optional[np.ndarray] = None,
    p_pool_id: Optional[np.ndarray] = None,
    device: str = "cuda",
    native_bf16: bool = True,
    markov_states: int = 32,
    pre_epochs: int = 8,
    ft_epochs: int = 20,
    batch_size: int = 256,
    run_neural: bool = True,
    seed: int = 42,
) -> Dict:
    """
    Core modeling & evaluation driver given extracted real + full-pool trajectories.
    Separated from LLM extraction so it can be unit-tested cleanly on synthetic data
    AND re-run in seconds on cached shards without touching the 8B backbone.
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    c2i = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)
    y_real_i = np.array([c2i[c] for c in y_real_str], dtype=np.int64)
    y_tr_i = y_real_i[tr55_idx]
    p_tr_grp = prompt_ids_real[tr55_idx]
    y_va_str = y_real_str[va25_idx]
    y_te_str = y_real_str[te20_idx]

    has_pool = pool_manifest is not None and y_pool_i is not None and len(y_pool_i) > 0
    results_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    diagnostics_meta: Dict = {}

    # ── 1. Model T1: Full-4096-D Multi-Stage Progression + Drift LDA + Shrinkage QDA ──
    print("\n=== [1/5] Full-4096-D Multi-Stage Progression & Self-Cancelling Transition Shrinkage LDA ===")
    ms_out = run_multistage_full4096_trajectory_lda(
        real_h_bins=real_h_bins,
        pool_manifest=pool_manifest,
        y_pool_i=y_pool_i,
        y_real_i=y_real_i,
        prompt_ids_real=prompt_ids_real,
        tr55_idx=tr55_idx,
        va25_idx=va25_idx,
        te20_idx=te20_idx,
        layer_ids=layer_ids,
        n_classes=n_classes,
    )
    for k, d in ms_out["stages"].items():
        _eval_and_record(results_table, f"T1_{k}", y_va_str, d["p_va"], y_te_str, d["p_te"], classes)

    # Static M4 Champion reproduction (0.40 L5 + 0.60 L23 and 0.50/0.50 on global mean)
    l5_k, l23_k = f"L{layer_ids[0]}_mean", f"L{layer_ids[-1]}_mean"
    p_m4_oof = log_prob_blend([ms_out["stages"][l5_k]["oof_tr"], ms_out["stages"][l23_k]["oof_tr"]], [0.40, 0.60])
    p_m4_va = log_prob_blend([ms_out["stages"][l5_k]["p_va"], ms_out["stages"][l23_k]["p_va"]], [0.40, 0.60])
    p_m4_te = log_prob_blend([ms_out["stages"][l5_k]["p_te"], ms_out["stages"][l23_k]["p_te"]], [0.40, 0.60])
    _eval_and_record(results_table, "Baseline_M4_StaticMean_40_60", y_va_str, p_m4_va, y_te_str, p_m4_te, classes)

    p_m4_50_va = log_prob_blend([ms_out["stages"][l5_k]["p_va"], ms_out["stages"][l23_k]["p_va"]], [0.50, 0.50])
    p_m4_50_te = log_prob_blend([ms_out["stages"][l5_k]["p_te"], ms_out["stages"][l23_k]["p_te"]], [0.50, 0.50])
    _eval_and_record(results_table, "Baseline_M4_StaticMean_50_50", y_va_str, p_m4_50_va, y_te_str, p_m4_50_te, classes)

    # Pure Q4-Q1 self-cancelling drift blend (L5 + L23)
    d5_k, d23_k = f"L{layer_ids[0]}_delta_Q4_Q1", f"L{layer_ids[-1]}_delta_Q4_Q1"
    p_drift_oof = log_prob_blend([ms_out["stages"][d5_k]["oof_tr"], ms_out["stages"][d23_k]["oof_tr"]], [0.40, 0.60])
    p_drift_va = log_prob_blend([ms_out["stages"][d5_k]["p_va"], ms_out["stages"][d23_k]["p_va"]], [0.40, 0.60])
    p_drift_te = log_prob_blend([ms_out["stages"][d5_k]["p_te"], ms_out["stages"][d23_k]["p_te"]], [0.40, 0.60])
    _eval_and_record(results_table, "T1_PureDrift_Q4minusQ1_L5L23", y_va_str, p_drift_va, y_te_str, p_drift_te, classes)

    # Multi-stage Shrinkage QDA & Joint Multi-Stage Stack
    qda_d = ms_out["qda_multistage"]
    _eval_and_record(results_table, "T1_MultiStage_ShrinkageQDA", y_va_str, qda_d["p_va"], y_te_str, qda_d["p_te"], classes)
    jst_d = ms_out["joint_multistage_stack"]
    _eval_and_record(results_table, "T1_MultiStage_Full4096_Stack", y_va_str, jst_d["p_va"], y_te_str, jst_d["p_te"], classes)

    # ── 1b. DRIFT Syntactic & Depth/Causal Residual Views (Full-4096-D + Pure 48-D Syntactic Markov) ──
    syn_markov_oof, syn_markov_va, syn_markov_te = None, None, None
    synres_stack_oof, synres_stack_va, synres_stack_te = None, None, None
    # Collect leak-free LDA-whitened view scores (pool-only LDA when len(pool) >= 5000 so tr55 is 100% OOS!)
    drift_view_real_blocks: List[np.ndarray] = []
    drift_view_pool_blocks: List[np.ndarray] = []
    pool_only_frontend = has_pool and len(y_pool_i) >= 5000

    if "syn_markov" in real_compact:
        print("\n=== [1b/6] Pure 5-State Syntactic Role Markov (Raw & Length-Deflated), Temp Est & Residual Views ===")
        sm_tr = real_compact["syn_markov"][tr55_idx]
        sm_va = real_compact["syn_markov"][va25_idx]
        sm_te = real_compact["syn_markov"][te20_idx]
        syn_markov_oof, syn_markov_va, syn_markov_te, _ = calibrate_generative_scores(
            sm_tr, y_tr_i, p_tr_grp, sm_va, sm_te
        )
        _eval_and_record(results_table, "S0_PureSyntactic_5StateMarkov48", y_va_str, syn_markov_va, y_te_str, syn_markov_te, classes)

        # Length-confound deflated 5-state syntactic Markov (proves resistance to passage-length shortcuts!)
        L_tr = _length_confound_basis(real_compact["tok_len"][tr55_idx])
        L_va = _length_confound_basis(real_compact["tok_len"][va25_idx])
        L_te = _length_confound_basis(real_compact["tok_len"][te20_idx])
        sm_tr_dl, (sm_va_dl, sm_te_dl) = _ols_residualize(sm_tr, L_tr, [sm_va, sm_te], [L_va, L_te])
        _, syn_dl_va, syn_dl_te, _ = calibrate_generative_scores(sm_tr_dl, y_tr_i, p_tr_grp, sm_va_dl, sm_te_dl)
        _eval_and_record(results_table, "S0_PureSyntactic_LengthDeflated", y_va_str, syn_dl_va, y_te_str, syn_dl_te, classes)

    if "temp_est" in real_compact:
        te_tr = real_compact["temp_est"][tr55_idx]
        te_va = real_compact["temp_est"][va25_idx]
        te_te = real_compact["temp_est"][te20_idx]
        _, temp_va, temp_te, _ = calibrate_generative_scores(te_tr, y_tr_i, p_tr_grp, te_va, te_te)
        _eval_and_record(results_table, "T0_DecodingTempEst_16D", y_va_str, temp_va, y_te_str, temp_te, classes)
        # Per-model estimated decoding temperature & sampling-geometry diagnostics on full real dataset
        temp_summary = {}
        for c_i, cname in enumerate(classes):
            cm = y_real_i == c_i
            if cm.any():
                vals = real_compact["temp_est"][cm]
                temp_summary[str(cname)] = {
                    "tau_mle_mean": float(vals[:, 0].mean()),
                    "tau_mle_std": float(vals[:, 0].std()),
                    "tau_drift_q4_q1": float(vals[:, 8].mean()),
                    "tau_low_H": float(vals[:, 9].mean()),
                    "tau_high_H": float(vals[:, 10].mean()),
                    "tau_H_gap": float(vals[:, 11].mean()),
                    "cum_p_q95": float(vals[:, 13].mean()),
                    "frac_top1": float(vals[:, 15].mean()),
                }
        diagnostics_meta["per_model_temperature_est"] = temp_summary
        print("  [Temperature Estimation] Top-5 lowest vs highest estimated effective tau (MLE):")
        ordered_tau = sorted(temp_summary.items(), key=lambda kv: kv[1]["tau_mle_mean"])
        for cname, td in ordered_tau[:4] + ordered_tau[-4:]:
            print(
                f"    {cname:24s} | tau={td['tau_mle_mean']:.3f}±{td['tau_mle_std']:.3f} "
                f"| Q4-Q1={td['tau_drift_q4_q1']:+.3f} | hiH-loH={td['tau_H_gap']:+.3f} "
                f"| cum_p95={td['cum_p_q95']:.3f} | top1={td['frac_top1']*100:.1f}%"
            )

    has_res_views = (
        real_h_res is not None
        and (
            not has_pool
            or (pool_manifest.res_views_paths is not None and all(p is not None for p in pool_manifest.res_views_paths))
        )
    )
    if has_res_views and real_h_res is not None:
        p_dim = real_h_res.shape[-1]
        res_names = RESIDUAL_VIEW_NAMES[1:]  # 7 views: depth_res, causal_innov, syn_func, syn_punct, syn_contrast, cadence_res, punct_impulse
        res_tr_list, res_va_list, res_te_list = [], [], []

        for j, lid in enumerate(layer_ids):
            # Also add static mean + Q4-Q1 drift into DRIFT multi-view tensor
            if pool_only_frontend:
                def _mean_p_iter(_j=j):
                    yield from iter_h_bins_stage_chunks(pool_manifest, y_pool_i, _j, lambda hb: hb.astype(np.float32).mean(axis=1))
                lda_m_fe = fit_exact_lw_lda_streaming(_mean_p_iter, n_classes=n_classes, p=p_dim, class_batch_size=6)
                def _drift_p_iter(_j=j):
                    yield from iter_h_bins_stage_chunks(pool_manifest, y_pool_i, _j, lambda hb: hb[:, 3].astype(np.float32) - hb[:, 0].astype(np.float32))
                lda_d_fe = fit_exact_lw_lda_streaming(_drift_p_iter, n_classes=n_classes, p=p_dim, class_batch_size=6)
            else:
                lda_m_fe = fit_exact_lw_lda(real_h_bins[tr55_idx, j].astype(np.float32).mean(axis=1), y_tr_i, n_classes)
                lda_d_fe = fit_exact_lw_lda(
                    real_h_bins[tr55_idx, j, 3].astype(np.float32) - real_h_bins[tr55_idx, j, 0].astype(np.float32),
                    y_tr_i,
                    n_classes,
                )
            drift_view_real_blocks.append(lda_scores(real_h_bins[:, j].astype(np.float32).mean(axis=1), lda_m_fe))
            drift_view_real_blocks.append(
                lda_scores(real_h_bins[:, j, 3].astype(np.float32) - real_h_bins[:, j, 0].astype(np.float32), lda_d_fe)
            )
            if has_pool:
                pm_chunks = [lda_scores(xc, lda_m_fe) for xc, _ in iter_h_bins_stage_chunks(pool_manifest, y_pool_i, j, lambda hb: hb.astype(np.float32).mean(axis=1))]
                pd_chunks = [lda_scores(xc, lda_d_fe) for xc, _ in iter_h_bins_stage_chunks(pool_manifest, y_pool_i, j, lambda hb: hb[:, 3].astype(np.float32) - hb[:, 0].astype(np.float32))]
                drift_view_pool_blocks.append(np.concatenate(pm_chunks, axis=0).astype(np.float16))
                drift_view_pool_blocks.append(np.concatenate(pd_chunks, axis=0).astype(np.float16))

            for v_slot, v_name in enumerate(res_names):
                X_real_v = real_h_res[:, j, v_slot, :].astype(np.float32)
                if has_pool:
                    def _res_iter_all(_j=j, _vs=v_slot, _xtr=X_real_v[tr55_idx], _ytr=y_tr_i):
                        yield from iter_h_res_view_chunks(pool_manifest, y_pool_i, _j, _vs)
                        yield _xtr, _ytr

                    lda_v = fit_exact_lw_lda_streaming(_res_iter_all, n_classes=n_classes, p=p_dim, class_batch_size=6)
                    if pool_only_frontend:
                        def _res_iter_pool(_j=j, _vs=v_slot):
                            yield from iter_h_res_view_chunks(pool_manifest, y_pool_i, _j, _vs)
                        lda_v_fe = fit_exact_lw_lda_streaming(_res_iter_pool, n_classes=n_classes, p=p_dim, class_batch_size=6)
                    else:
                        lda_v_fe = lda_v
                else:
                    lda_v = fit_exact_lw_lda(X_real_v[tr55_idx], y_tr_i, n_classes=n_classes)
                    lda_v_fe = lda_v

                s_tr_v = lda_scores(X_real_v[tr55_idx], lda_v)
                s_va_v = lda_scores(X_real_v[va25_idx], lda_v)
                s_te_v = lda_scores(X_real_v[te20_idx], lda_v)
                _, (pva_v, pte_v), _ = fit_calibrated_score_head(s_tr_v, y_tr_i, p_tr_grp, [s_va_v, s_te_v])
                _eval_and_record(results_table, f"DRIFT_L{lid}_{v_name}", y_va_str, pva_v, y_te_str, pte_v, classes)

                res_tr_list.append(s_tr_v)
                res_va_list.append(s_va_v)
                res_te_list.append(s_te_v)

                drift_view_real_blocks.append(lda_scores(X_real_v, lda_v_fe))
                if has_pool:
                    pv_chunks = [lda_scores(xc, lda_v_fe) for xc, _ in iter_h_res_view_chunks(pool_manifest, y_pool_i, j, v_slot)]
                    drift_view_pool_blocks.append(np.concatenate(pv_chunks, axis=0).astype(np.float16))

        # Stacked full-4096-D Syntactic + Depth + Causal Innovation Residual LDA
        res_tr_mat, res_va_mat, res_te_mat = np.hstack(res_tr_list), np.hstack(res_va_list), np.hstack(res_te_list)
        synres_stack_oof, (synres_stack_va, synres_stack_te), _ = fit_calibrated_score_head(
            res_tr_mat, y_tr_i, p_tr_grp, [res_va_mat, res_te_mat], C_grid=(0.01, 0.05, 0.1, 0.3, 1.0)
        )
        _eval_and_record(results_table, "DRIFT_SynRes_Full4096_Stack", y_va_str, synres_stack_va, y_te_str, synres_stack_te, classes)

        # Strict Shared-Variance Deflation Audit: regress out BOTH length polynomials AND Static M4 L5+L23 scores!
        # Proves how much genuinely orthogonal signal remains beyond Static M4 global mean & passage length.
        C_m4_tr = np.hstack([
            _length_confound_basis(real_compact["tok_len"][tr55_idx]),
            ms_out["stages"][l5_k]["s_tr"],
            ms_out["stages"][l23_k]["s_tr"],
        ])
        C_m4_va = np.hstack([
            _length_confound_basis(real_compact["tok_len"][va25_idx]),
            ms_out["stages"][l5_k]["s_va"],
            ms_out["stages"][l23_k]["s_va"],
        ])
        C_m4_te = np.hstack([
            _length_confound_basis(real_compact["tok_len"][te20_idx]),
            ms_out["stages"][l5_k]["s_te"],
            ms_out["stages"][l23_k]["s_te"],
        ])
        res_tr_perp, (res_va_perp, res_te_perp) = _ols_residualize(
            res_tr_mat, C_m4_tr, [res_va_mat, res_te_mat], [C_m4_va, C_m4_te]
        )
        _, (p_perp_va, p_perp_te), _ = fit_calibrated_score_head(
            res_tr_perp, y_tr_i, p_tr_grp, [res_va_perp, res_te_perp], C_grid=(0.01, 0.05, 0.1, 0.3, 1.0)
        )
        _eval_and_record(results_table, "Audit_SynRes_Orthogonal_To_M4_And_Len", y_va_str, p_perp_va, y_te_str, p_perp_te, classes)

        # Apples-to-apples paired lift check: equal 0.50/0.50 & 0.65/0.35 Static M4 + DRIFT_SynRes
        p_pair_va = log_prob_blend([p_m4_va, synres_stack_va], [0.60, 0.40])
        p_pair_te = log_prob_blend([p_m4_te, synres_stack_te], [0.60, 0.40])
        _eval_and_record(results_table, "ApplesToApples_M4_Plus_SynRes_60_40", y_va_str, p_pair_va, y_te_str, p_pair_te, classes)

    # ── 2. Model T2: Discrete-State Bayesian Markov Chains (Full Set) ──
    print("\n=== [2/5] Full-Set Bayesian Discrete Markov Chains (1st & 2nd Order Dirichlet-Categorical) ===")

    def _u_stream():
        if has_pool:
            for ch, yc in iter_compact_shards(pool_manifest, y_pool_i, keys=("u_seq",)):
                yield ch["u_seq"].astype(np.float32), yc
        yield real_compact["u_seq"][tr55_idx].astype(np.float32), y_tr_i

    mc_dist = BayesianDiscreteMarkovClassifier(n_states=markov_states, seed=seed).fit_streaming(_u_stream, n_classes)
    u_sc_tr = mc_dist.score_components(real_compact["u_seq"][tr55_idx])
    u_sc_va = mc_dist.score_components(real_compact["u_seq"][va25_idx])
    u_sc_te = mc_dist.score_components(real_compact["u_seq"][te20_idx])
    mc_u_oof, mc_u_va, mc_u_te, _ = calibrate_generative_scores(
        np.hstack([u_sc_tr["ll_init"], u_sc_tr["ll_ord1"], u_sc_tr["ll_ord2"]]),
        y_tr_i,
        p_tr_grp,
        np.hstack([u_sc_va["ll_init"], u_sc_va["ll_ord1"], u_sc_va["ll_ord2"]]),
        np.hstack([u_sc_te["ll_init"], u_sc_te["ll_ord1"], u_sc_te["ll_ord2"]]),
    )
    _eval_and_record(results_table, "T2a_Markov_Distributional_TopicBlind", y_va_str, mc_u_va, y_te_str, mc_u_te, classes)
    diagnostics_meta["markov_dist"] = mc_dist.diagnostics_summary(classes)

    # Latent style Markov chains (position stream + pure velocity transition stream) for each layer
    mc_style_oof_list, mc_style_va_list, mc_style_te_list = [], [], []
    mc_vel_oof_list, mc_vel_va_list, mc_vel_te_list = [], [], []
    mc_l23_obj = None

    for j, lid in enumerate(layer_ids):
        def _v_stream(_j=j):
            if has_pool:
                for ch, yc in iter_compact_shards(pool_manifest, y_pool_i, keys=("v_seq",)):
                    yield ch["v_seq"][:, _j, :, :n_classes].astype(np.float32), yc
            yield real_compact["v_seq"][tr55_idx, _j, :, :n_classes].astype(np.float32), y_tr_i

        mc_v = BayesianDiscreteMarkovClassifier(n_states=markov_states, seed=seed + lid).fit_streaming(_v_stream, n_classes)
        if j == len(layer_ids) - 1:
            mc_l23_obj = mc_v
        v_tr = mc_v.score_components(real_compact["v_seq"][tr55_idx, j, :, :n_classes])
        v_va = mc_v.score_components(real_compact["v_seq"][va25_idx, j, :, :n_classes])
        v_te = mc_v.score_components(real_compact["v_seq"][te20_idx, j, :, :n_classes])
        oof_v, pva_v, pte_v, _ = calibrate_generative_scores(
            np.hstack([v_tr["ll_init"], v_tr["ll_ord1"], v_tr["ll_ord2"]]),
            y_tr_i,
            p_tr_grp,
            np.hstack([v_va["ll_init"], v_va["ll_ord1"], v_va["ll_ord2"]]),
            np.hstack([v_te["ll_init"], v_te["ll_ord1"], v_te["ll_ord2"]]),
        )
        _eval_and_record(results_table, f"T2b_Markov_LatentStyle_L{lid}", y_va_str, pva_v, y_te_str, pte_v, classes)
        diagnostics_meta[f"markov_style_L{lid}"] = mc_v.diagnostics_summary(classes)
        mc_style_oof_list.append(oof_v)
        mc_style_va_list.append(pva_v)
        mc_style_te_list.append(pte_v)

        # Pure velocity Markov chain (step transitions dv_t = v_t - v_{t-1})
        def _dv_stream(_j=j):
            if has_pool:
                for ch, yc in iter_compact_shards(pool_manifest, y_pool_i, keys=("v_seq",)):
                    vs = ch["v_seq"][:, _j, :, :n_classes].astype(np.float32)
                    yield vs[:, 1:, :] - vs[:, :-1, :], yc
            vs_r = real_compact["v_seq"][tr55_idx, _j, :, :n_classes].astype(np.float32)
            yield vs_r[:, 1:, :] - vs_r[:, :-1, :], y_tr_i

        mc_dv = BayesianDiscreteMarkovClassifier(n_states=markov_states, seed=seed + 100 + lid).fit_streaming(_dv_stream, n_classes)
        vr_tr = real_compact["v_seq"][tr55_idx, j, :, :n_classes].astype(np.float32)
        vr_va = real_compact["v_seq"][va25_idx, j, :, :n_classes].astype(np.float32)
        vr_te = real_compact["v_seq"][te20_idx, j, :, :n_classes].astype(np.float32)
        dv_tr = mc_dv.score_components(vr_tr[:, 1:, :] - vr_tr[:, :-1, :])
        dv_va = mc_dv.score_components(vr_va[:, 1:, :] - vr_va[:, :-1, :])
        dv_te = mc_dv.score_components(vr_te[:, 1:, :] - vr_te[:, :-1, :])
        oof_dv, pva_dv, pte_dv, _ = calibrate_generative_scores(
            np.hstack([dv_tr["ll_ord1"], dv_tr["ll_ord2"]]),
            y_tr_i,
            p_tr_grp,
            np.hstack([dv_va["ll_ord1"], dv_va["ll_ord2"]]),
            np.hstack([dv_te["ll_ord1"], dv_te["ll_ord2"]]),
        )
        _eval_and_record(results_table, f"T2c_Markov_Velocity_L{lid}", y_va_str, pva_dv, y_te_str, pte_dv, classes)
        mc_vel_oof_list.append(oof_dv)
        mc_vel_va_list.append(pva_dv)
        mc_vel_te_list.append(pte_dv)

    mc_all_oof = log_prob_blend(mc_style_oof_list + [mc_u_oof], [0.40, 0.50, 0.10] if len(layer_ids) == 2 else [0.8, 0.2])
    mc_all_va = log_prob_blend(mc_style_va_list + [mc_u_va], [0.40, 0.50, 0.10] if len(layer_ids) == 2 else [0.8, 0.2])
    mc_all_te = log_prob_blend(mc_style_te_list + [mc_u_te], [0.40, 0.50, 0.10] if len(layer_ids) == 2 else [0.8, 0.2])
    _eval_and_record(results_table, "T2_Markov_Ensemble_L5L23Dist", y_va_str, mc_all_va, y_te_str, mc_all_te, classes)

    # ── 3. Model T3: Continuous-State Closed-Form Bayesian VAR(1) (Full Set) ──
    print("\n=== [3/5] Full-Set Continuous-State Closed-Form Bayesian VAR(1) ===")
    var_oof_list, var_va_list, var_te_list = [], [], []
    var_trans_va_list, var_trans_te_list = [], []

    for j, lid in enumerate(layer_ids):
        v_dim = min(real_compact["v_seq"].shape[-1], n_classes + 14)

        def _var_stream(_j=j, _d=v_dim):
            if has_pool:
                for ch, yc in iter_compact_shards(pool_manifest, y_pool_i, keys=("v_seq",)):
                    yield ch["v_seq"][:, _j, :, :_d].astype(np.float32), yc
            yield real_compact["v_seq"][tr55_idx, _j, :, :_d].astype(np.float32), y_tr_i

        var1 = BayesianVAR1TrajectoryClassifier(ridge=1e-2, cov_shrink=0.05).fit_streaming(_var_stream, n_classes, v_dim)
        sc_tr = var1.score_components(real_compact["v_seq"][tr55_idx, j, :, :v_dim])
        sc_va = var1.score_components(real_compact["v_seq"][va25_idx, j, :, :v_dim])
        sc_te = var1.score_components(real_compact["v_seq"][te20_idx, j, :, :v_dim])

        # Pure transition-only VAR(1) (dropping v_1 completely)
        _, pva_to, pte_to, _ = calibrate_generative_scores(
            sc_tr["ll_trans"], y_tr_i, p_tr_grp, sc_va["ll_trans"], sc_te["ll_trans"]
        )
        _eval_and_record(results_table, f"T3a_VAR1_TransitionOnly_L{lid}", y_va_str, pva_to, y_te_str, pte_to, classes)
        var_trans_va_list.append(pva_to)
        var_trans_te_list.append(pte_to)

        # Full VAR(1) (initial state + transitions)
        oof_vf, pva_vf, pte_vf, _ = calibrate_generative_scores(
            np.hstack([sc_tr["ll_init"], sc_tr["ll_trans"]]),
            y_tr_i,
            p_tr_grp,
            np.hstack([sc_va["ll_init"], sc_va["ll_trans"]]),
            np.hstack([sc_te["ll_init"], sc_te["ll_trans"]]),
        )
        _eval_and_record(results_table, f"T3b_VAR1_FullTraj_L{lid}", y_va_str, pva_vf, y_te_str, pte_vf, classes)
        diagnostics_meta[f"var1_L{lid}"] = var1.diagnostics_summary(classes)
        var_oof_list.append(oof_vf)
        var_va_list.append(pva_vf)
        var_te_list.append(pte_vf)

    var_blend_oof = log_prob_blend(var_oof_list, [0.40, 0.60] if len(layer_ids) == 2 else [1.0])
    var_blend_va = log_prob_blend(var_va_list, [0.40, 0.60] if len(layer_ids) == 2 else [1.0])
    var_blend_te = log_prob_blend(var_te_list, [0.40, 0.60] if len(layer_ids) == 2 else [1.0])
    _eval_and_record(results_table, "T3_VAR1_L5L23_Blend", y_va_str, var_blend_va, y_te_str, var_blend_te, classes)

    # ── 4. Model T4: Non-Linear Neural Trajectory Probes (TCN & BiGRU-Attn) ──
    tcn_out, bigru_out = None, None
    attn_profiles: Dict[str, np.ndarray] = {}
    if run_neural:
        print("\n=== [4/5] Full-Set Non-Linear Neural Trajectory Probes (TCN & BiGRU-SelfAttn) ===")
        norm = fit_trajectory_normalizer_streaming(pool_manifest, y_pool_i, real_compact, tr55_idx)

        tcn_out = train_trajectory_neural_probe(
            arch="tcn",
            pool_manifest=pool_manifest,
            y_pool_i=y_pool_i,
            real_compact=real_compact,
            y_real_i=y_real_i,
            prompt_ids_real=prompt_ids_real,
            tr55_idx=tr55_idx,
            va25_idx=va25_idx,
            te20_idx=te20_idx,
            n_classes=n_classes,
            norm=norm,
            device=device,
            native_bf16=native_bf16,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
            batch_size=batch_size,
            seed=seed,
        )
        _eval_and_record(results_table, "T4a_TrajectoryTCN_Stage1_ZeroShot", y_va_str, tcn_out["p_va_s1"], y_te_str, tcn_out["p_te_s1"], classes)
        _eval_and_record(results_table, "T4a_TrajectoryTCN_Calibrated", y_va_str, tcn_out["p_va"], y_te_str, tcn_out["p_te"], classes)
        attn_profiles["TrajectoryTCN"] = tcn_out["attn_te"]

        bigru_out = train_trajectory_neural_probe(
            arch="bigru_attn",
            pool_manifest=pool_manifest,
            y_pool_i=y_pool_i,
            real_compact=real_compact,
            y_real_i=y_real_i,
            prompt_ids_real=prompt_ids_real,
            tr55_idx=tr55_idx,
            va25_idx=va25_idx,
            te20_idx=te20_idx,
            n_classes=n_classes,
            norm=norm,
            device=device,
            native_bf16=native_bf16,
            pre_epochs=pre_epochs,
            ft_epochs=ft_epochs,
            batch_size=batch_size,
            seed=seed + 1,
        )
        _eval_and_record(results_table, "T4b_TrajectoryBiGRUAttn_Stage1_ZeroShot", y_va_str, bigru_out["p_va_s1"], y_te_str, bigru_out["p_te_s1"], classes)
        _eval_and_record(results_table, "T4b_TrajectoryBiGRUAttn_Calibrated", y_va_str, bigru_out["p_va"], y_te_str, bigru_out["p_te"], classes)
        attn_profiles["TrajectoryBiGRUAttn"] = bigru_out["attn_te"]

    # ── 4b. NOVEL DRIFT-HardSupCon (LDA-Whitened Residual/Syntactic Views + Passage-Centered Trajectory + Hard-Negative Mining) ──
    drift_supcon_out = None
    if run_neural and drift_view_real_blocks:
        print("\n=== [4b/6] Novel DRIFT-HardSupCon (LDA-Whitened Residuals + Trajectory + 2-Round Hard-Negative Mining) ===")
        real_extra = [real_compact["tok_dyn"].reshape(len(y_real_str), -1).astype(np.float32)]
        if "syn_markov" in real_compact:
            real_extra.append(real_compact["syn_markov"].astype(np.float32))
        if "temp_est" in real_compact:
            real_extra.append(real_compact["temp_est"].astype(np.float32))
        X_views_real = np.hstack(drift_view_real_blocks + real_extra).astype(np.float32)

        if has_pool and drift_view_pool_blocks:
            v_pool_parts, u_pool_parts, dyn_pool_parts, syn_pool_parts, tmp_pool_parts = [], [], [], [], []
            want_keys = ["v_seq", "u_seq", "tok_dyn"]
            if "syn_markov" in real_compact:
                want_keys.append("syn_markov")
            if "temp_est" in real_compact:
                want_keys.append("temp_est")
            for ch, _ in iter_compact_shards(pool_manifest, y_pool_i, keys=tuple(want_keys)):
                v_pool_parts.append(ch["v_seq"])
                u_pool_parts.append(ch["u_seq"])
                dyn_pool_parts.append(ch["tok_dyn"].reshape(len(ch["tok_dyn"]), -1).astype(np.float16))
                if "syn_markov" in ch:
                    syn_pool_parts.append(ch["syn_markov"].astype(np.float16))
                if "temp_est" in ch:
                    tmp_pool_parts.append(ch["temp_est"].astype(np.float16))
            v_seq_pool_f16 = np.concatenate(v_pool_parts, axis=0)
            u_seq_pool_f16 = np.concatenate(u_pool_parts, axis=0)
            pool_extra = [np.concatenate(dyn_pool_parts, axis=0)]
            if syn_pool_parts:
                pool_extra.append(np.concatenate(syn_pool_parts, axis=0))
            if tmp_pool_parts:
                pool_extra.append(np.concatenate(tmp_pool_parts, axis=0))
            X_views_pool = np.hstack(drift_view_pool_blocks + pool_extra).astype(np.float16)
        else:
            X_views_pool, v_seq_pool_f16, u_seq_pool_f16 = None, None, None

        p_real_int = pd.factorize(prompt_ids_real)[0].astype(np.int64)
        drift_supcon_out = train_drift_hard_supcon(
            X_views_pool=X_views_pool,
            v_seq_pool_f16=v_seq_pool_f16,
            u_seq_pool_f16=u_seq_pool_f16,
            y_pool_i=y_pool_i,
            p_pool_id=p_pool_id,
            X_views_real=X_views_real,
            v_seq_real_f16=real_compact["v_seq"],
            u_seq_real_f16=real_compact["u_seq"],
            y_real_i=y_real_i,
            p_real_id=p_real_int,
            classes=classes,
            tr55_idx=tr55_idx,
            va25_idx=va25_idx,
            te20_idx=te20_idx,
            device=device,
            native_bf16=native_bf16,
            round1_epochs=max(2, pre_epochs),
            round2_epochs=max(2, pre_epochs // 2),
            ft_epochs=ft_epochs,
            batch_size=batch_size,
            seed=seed + 13,
        )
        _eval_and_record(results_table, "DRIFT_HardSupCon_Round1_ZeroShot", y_va_str, drift_supcon_out["p_va_r1"], y_te_str, drift_supcon_out["p_te_r1"], classes)
        _eval_and_record(results_table, "DRIFT_HardSupCon_Round2Mined_ZeroShot", y_va_str, drift_supcon_out["p_va_s1"], y_te_str, drift_supcon_out["p_te_s1"], classes)
        _eval_and_record(results_table, "DRIFT_HardSupCon_Calibrated", y_va_str, drift_supcon_out["p_va"], y_te_str, drift_supcon_out["p_te"], classes)
        attn_profiles["DRIFT-HardSupCon"] = drift_supcon_out["attn_te"]
        diagnostics_meta["drift_supcon_geo_va"] = drift_supcon_out["geo_va"]
        diagnostics_meta["drift_supcon_geo_te"] = drift_supcon_out["geo_te"]
        diagnostics_meta["drift_mining"] = drift_supcon_out["mining_diag"]

    # ── 5. Strictly Leak-Free Inner-OOF Temperature-Calibrated Champion Fusion ──
    print("\n=== [5/5] Leak-Free Inner-OOF Temperature-Calibrated Trajectory + Static Fusion ===")
    experts_names = [
        "M4_Static",
        "T1_MultiStage",
        "T1_QDA",
        "T2_Markov",
        "T3_VAR1",
    ]
    oof_experts = [p_m4_oof, jst_d["oof_tr"], qda_d["oof_tr"], mc_all_oof, var_blend_oof]
    va_experts = [p_m4_va, jst_d["p_va"], qda_d["p_va"], mc_all_va, var_blend_va]
    te_experts = [p_m4_te, jst_d["p_te"], qda_d["p_te"], mc_all_te, var_blend_te]
    if synres_stack_oof is not None:
        experts_names.append("DRIFT_SynRes")
        oof_experts.append(synres_stack_oof)
        va_experts.append(synres_stack_va)
        te_experts.append(synres_stack_te)
    if tcn_out is not None and bigru_out is not None:
        experts_names += ["T4a_TCN", "T4b_BiGRU"]
        oof_experts += [tcn_out["oof_tr"], bigru_out["oof_tr"]]
        va_experts += [tcn_out["p_va"], bigru_out["p_va"]]
        te_experts += [tcn_out["p_te"], bigru_out["p_te"]]
    if drift_supcon_out is not None:
        experts_names.append("DRIFT_HardSupCon")
        oof_experts.append(drift_supcon_out["oof_tr"])
        va_experts.append(drift_supcon_out["p_va"])
        te_experts.append(drift_supcon_out["p_te"])

    w_opt, T_opt, (p_fused_va, p_fused_te) = fit_oof_temperature_blend(
        oof_experts, y_tr_i, [va_experts, te_experts], l2_reg=1e-2
    )
    _eval_and_record(results_table, "T5_OOF_Calibrated_FullTrajectory_Fusion", y_va_str, p_fused_va, y_te_str, p_fused_te, classes)
    print("  Learned OOF Fusion Weights:", {n: round(float(w), 4) for n, w in zip(experts_names, w_opt)})
    print("  Learned OOF Temperatures:  ", {n: round(float(t), 4) for n, t in zip(experts_names, T_opt)})
    diagnostics_meta["fusion_weights"] = {n: float(w) for n, w in zip(experts_names, w_opt)}
    diagnostics_meta["fusion_temperatures"] = {n: float(t) for n, t in zip(experts_names, T_opt)}

    # Also report a zero-hyperparameter-tuning equal trajectory+static blend (sanity check against OOF tuning)
    p_eq_va = log_prob_blend(va_experts, np.ones(len(va_experts)))
    p_eq_te = log_prob_blend(te_experts, np.ones(len(te_experts)))
    _eval_and_record(results_table, "T5_Untuned_Equal_Trajectory_Blend", y_va_str, p_eq_va, y_te_str, p_eq_te, classes)

    # ── Generate Diagnostic Plots ──
    fig_paths = {}
    fig_paths["stage_progression"] = plot_stage_progression_curve(
        results_table, layer_ids, os.path.join(fig_dir, "01_stage_progression_curve.png")
    )
    if mc_l23_obj is not None:
        fig_paths["markov_style_js"] = plot_markov_js_and_spectral(
            mc_l23_obj.js_matrix_,
            mc_l23_obj.entropy_rate_,
            mc_l23_obj.mixing_gap_,
            classes,
            f"Latent Style L{layer_ids[-1]}",
            os.path.join(fig_dir, "02_markov_style_js_spectral.png"),
        )
    fig_paths["markov_dist_js"] = plot_markov_js_and_spectral(
        mc_dist.js_matrix_,
        mc_dist.entropy_rate_,
        mc_dist.mixing_gap_,
        classes,
        "Topic-Blind Distributional Stream",
        os.path.join(fig_dir, "02b_markov_dist_js_spectral.png"),
    )
    fig_paths["style_flows"] = plot_style_trajectory_flows(
        real_compact["v_seq"][te20_idx],
        real_compact["u_seq"][te20_idx],
        y_te_str,
        layer_idx=len(layer_ids) - 1,
        layer_id=layer_ids[-1],
        n_lda=n_classes,
        out_path=os.path.join(fig_dir, "03_style_trajectory_flows.png"),
    )
    if attn_profiles:
        fig_paths["attention_profiles"] = plot_attention_profile(
            attn_profiles, os.path.join(fig_dir, "04_temporal_attention_profiles.png")
        )

    headline_keys = [
        "Baseline_M4_StaticMean_40_60",
        "S0_PureSyntactic_5StateMarkov48",
        "T1_PureDrift_Q4minusQ1_L5L23",
        "T1_MultiStage_Full4096_Stack",
        "T1_MultiStage_ShrinkageQDA",
        "DRIFT_SynRes_Full4096_Stack",
        "T2a_Markov_Distributional_TopicBlind",
        "T2_Markov_Ensemble_L5L23Dist",
        "T3_VAR1_L5L23_Blend",
    ]
    if tcn_out is not None:
        headline_keys.append("T4a_TrajectoryTCN_Calibrated")
    if bigru_out is not None:
        headline_keys.append("T4b_TrajectoryBiGRUAttn_Calibrated")
    if drift_supcon_out is not None:
        headline_keys.append("DRIFT_HardSupCon_Calibrated")
    headline_keys.append("T5_OOF_Calibrated_FullTrajectory_Fusion")

    headline_metrics = {k: results_table[k] for k in headline_keys if k in results_table}
    test_probs_dict = {n: p for n, p in zip(experts_names, te_experts)}
    test_probs_dict["T5_Fused"] = p_fused_te
    fig_paths["comparison_disagreement"] = plot_model_comparison_and_disagreement(
        headline_metrics, test_probs_dict, os.path.join(fig_dir, "05_comparison_and_disagreement.png")
    )

    elapsed = time.time() - t0
    summary_payload = {
        "elapsed_seconds": round(elapsed, 2),
        "n_real": int(len(y_real_str)),
        "n_tr55": int(len(tr55_idx)),
        "n_va25": int(len(va25_idx)),
        "n_te20": int(len(te20_idx)),
        "n_pool": int(len(y_pool_i)) if has_pool else 0,
        "layer_ids": list(layer_ids),
        "results": results_table,
        "diagnostics": diagnostics_meta,
        "figures": fig_paths,
    }
    summary_path = os.path.join(out_dir, "trajectory_probing_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    preds_path = os.path.join(out_dir, "trajectory_probing_preds.npz")
    np.savez_compressed(
        preds_path,
        classes=classes,
        y_va=y_va_str,
        y_te=y_te_str,
        **{f"va_{n}": p for n, p in zip(experts_names, va_experts)},
        **{f"te_{n}": p for n, p in zip(experts_names, te_experts)},
        va_T5_Fused=p_fused_va,
        te_T5_Fused=p_fused_te,
    )
    print(f"\n[Done] Trajectory Probing finished in {elapsed:.1f}s -> {summary_path}")
    return summary_payload


def run_trajectory_probing_suite(
    fast_debug: bool = False,
    model_name: str = PROBE_MODEL_DEFAULT,
    layer_ids: Tuple[int, ...] = TARGET_LAYERS_DEFAULT,
    max_len: int = 512,
    batch_size: Optional[int] = None,
    pool_max_rows: Optional[int] = None,
    pilot_pool_rows: int = 12_000,
    n_res_dims: int = 30,
    markov_states: int = 32,
    pre_epochs: int = 8,
    ft_epochs: int = 20,
    seed: int = 42,
) -> Dict:
    """
    Full Colab/GPU entrypoint:
      - `fast_debug=True`:  24 real prompts + 1,000 Open Pool passages (`max_len=256`, ~2 min smoke test)
      - `fast_debug=False`: Full set — all 2,699 competition + all ~182,226 Community Open Pool passages!
    """
    env = setup_environment()
    if batch_size is None:
        batch_size = 24 if env.vram_gb >= 38 else (16 if env.vram_gb >= 20 else 8)
    print(f"[Config] fast_debug={fast_debug} | max_len={max_len} | extract_batch_size={batch_size} | layers={layer_ids}")
    train_df, _, _ = load_competition_data(env)

    if fast_debug:
        keep_p = pd.Series(train_df["prompt_id"].unique()).sample(
            min(24, train_df["prompt_id"].nunique()), random_state=seed
        )
        train_df = train_df[train_df["prompt_id"].isin(keep_p)].reset_index(drop=True)
        eff_max_len = min(max_len, 256)
        eff_pool_max = 1000 if pool_max_rows is None else pool_max_rows
        eff_pilot = 600
        eff_pre_ep = min(pre_epochs, 3)
        eff_ft_ep = min(ft_epochs, 8)
        tag_suffix = f"dbg_n{len(train_df)}_p{eff_pool_max}"
    else:
        eff_max_len = max_len
        eff_pool_max = pool_max_rows
        eff_pilot = pilot_pool_rows
        eff_pre_ep = pre_epochs
        eff_ft_ep = ft_epochs
        tag_suffix = f"full_n{len(train_df)}"

    tr55_idx, va25_idx, te20_idx = make_split_55_25_20(train_df, seed=seed)
    classes = np.array(sorted(train_df["model"].unique()), dtype=object)
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"[Split 55/25/20] tr55={len(tr55_idx)} | va25={len(va25_idx)} | untouched te20={len(te20_idx)}")

    pool_df = load_full_open_pool(env, train_df, max_rows=eff_pool_max, seed=seed)
    y_pool_i = np.array([c2i[c] for c in pool_df["model"].to_numpy()], dtype=np.int64)

    # Load frozen Qwen3-8B-Base observer once for basis + full-sequence trajectory extraction
    tok, model = load_qwen_observer(env, model_name=model_name)
    bases = build_or_load_trajectory_basis(
        env=env,
        train_df=train_df,
        pool_df=pool_df,
        tr55_idx=tr55_idx,
        classes=classes,
        tok=tok,
        model=model,
        layer_ids=layer_ids,
        pilot_pool_rows=eff_pilot,
        n_res_dims=n_res_dims,
        batch_size=batch_size,
        max_len=eff_max_len,
        basis_tag=f"basis_{tag_suffix}",
        seed=seed,
    )

    real_manifest = extract_full_sequence_trajectories(
        tag=f"real_{tag_suffix}",
        texts=train_df["text"].tolist(),
        tok=tok,
        model=model,
        bases=bases,
        env=env,
        layer_ids=layer_ids,
        batch_size=batch_size,
        max_len=eff_max_len,
        shard_size=500,
        save_h_bins=True,
        save_res_views=True,
        save_h_bins_to_drive=True,  # ~480 MB total for all 2,699 competition passages
    )
    can_save_pool_res = env.scratch_free_gb >= 45.0 or fast_debug or (eff_pool_max is not None and eff_pool_max <= 50_000)
    pool_manifest = extract_full_sequence_trajectories(
        tag=f"pool_{tag_suffix}_{len(pool_df)}",
        texts=pool_df["text"].tolist(),
        tok=tok,
        model=model,
        bases=bases,
        env=env,
        layer_ids=layer_ids,
        batch_size=batch_size,
        max_len=eff_max_len,
        shard_size=2000,
        save_h_bins=True,
        save_res_views=can_save_pool_res,
        save_h_bins_to_drive=(env.drive_free_gb >= 55.0),
    )

    # Release the 8B observer before fitting trajectory & neural probes
    del model
    free_gpu()

    real_compact = load_compact_manifest(real_manifest)
    real_h_bins = load_h_bins_manifest(real_manifest)
    real_h_res = load_h_res_manifest(real_manifest) if can_save_pool_res else None
    p_pool_id = (
        pd.factorize(pool_df["prompt_canon"])[0].astype(np.int64)
        if "prompt_canon" in pool_df.columns
        else np.arange(len(pool_df), dtype=np.int64)
    )

    out_dir = os.path.join(env.traj_persist_dir, f"results_drift_{tag_suffix}")
    return run_trajectory_probing_from_extracted(
        real_compact=real_compact,
        real_h_bins=real_h_bins,
        real_h_res=real_h_res,
        pool_manifest=pool_manifest,
        y_pool_i=y_pool_i,
        p_pool_id=p_pool_id,
        y_real_str=train_df["model"].to_numpy(dtype=object),
        prompt_ids_real=train_df["prompt_id"].to_numpy(),
        tr55_idx=tr55_idx,
        va25_idx=va25_idx,
        te20_idx=te20_idx,
        classes=classes,
        layer_ids=layer_ids,
        out_dir=out_dir,
        device=env.device,
        native_bf16=env.native_bf16,
        markov_states=markov_states,
        pre_epochs=eff_pre_ep,
        ft_epochs=eff_ft_ep,
        seed=seed,
    )
