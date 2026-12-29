"""
Stage V2-A Zero-Re-Extraction Evaluator on Completed `/content/drift_full_community/` Shards.

Runs strictly on CPU (0 GB VRAM — safe alongside background GPU extraction if desired, or fast standalone!)
and benchmarks our V2 mathematical upgrades head-to-head against Baseline M4 on the EXACT same
prompt-disjoint `bench5760` (`tr_cal=2,160` / `va=1,800` / untouched `te=1,800`) + completed pool shards:
  1. `Baseline_M4_StaticMean_40_60` (Unpaired marginal LW-LDA `L5+L23`)
  2. `VOX_PLDA_Mahal_L5L23` (Two-Factor Alternating GLS + OAS + Prompt-Amplified `Sigma_lambda`)
  3. `VOX_PLDA_Spherical_LEACE_L5L23` (+ Dimension-Invariant Spherical Norm + Oblique LEACE length erasure)
  4. `VOX_Hierarchical_6Lab_Specialist_L5L23` (+ 6 dedicated `4096x4096` lab-local sibling specialist PLDAs!)
  5. `VOX_Compact_Detector_Full` (`VoxVoiceDetector(mode="multiclass")` fusing PLDA + Hierarchy + compact Aux!)
  6. `VOX_HumanVsLLM_UnseenLab_StressTest` (real-embedding zero-shot unseen-family detection stress test!)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from ntl_ext.config_data import LAB_MAP, fit_oof_temperature_blend, get_labs, score_predictions
from ntl_ext.lda_basis import fit_calibrated_score_head, fit_exact_lw_lda_streaming, lda_scores
from ntl_ext.vox_detector import VoxVoiceDetector
from ntl_ext.vox_plda import (
    ObliqueLEACE,
    SphericalMirrorPLDA,
    fit_and_eval_vox_plda_layer,
    fit_hierarchical_lab_sibling_plda,
)

# Reuse exact Open Pool v23 deterministic split from `run_full_community_drift.py`
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
from run_full_community_drift import load_and_split_open_pool_v23


def _load_compact_glob(pattern: str) -> Dict[str, np.ndarray]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No shards matching: {pattern}")
    keys = ["h_mean", "tok_len", "tok_dyn", "syn_markov", "temp_est"]
    buf = {k: [] for k in keys}
    for p in paths:
        d = np.load(p)
        for k in keys:
            if k in d.files:
                buf[k].append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in buf.items() if v}


def _discover_pool_compact_shards(persist_dir: str, max_rows: int = 0) -> Tuple[List[str], int]:
    """Find contiguous completed `pool_seg_*` compact shards in exact nested order."""
    all_p = sorted(glob.glob(os.path.join(persist_dir, "pool_seg_*_compact_s*.npz")))
    if not all_p:
        raise FileNotFoundError(f"No completed pool_seg compact shards in {persist_dir}")
    selected, n_rows = [], 0
    for p in all_p:
        d = np.load(p)
        nr = len(d["tok_len"])
        if max_rows > 0 and n_rows >= max_rows:
            break
        selected.append(p)
        n_rows += nr
    return selected, n_rows


def _length_basis(tok_len: np.ndarray) -> np.ndarray:
    t = np.maximum(np.asarray(tok_len, dtype=np.float64), 1.0)
    return np.column_stack([np.log1p(t), t / 512.0, 1.0 / np.sqrt(t)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default="/content/drift_full_community")
    ap.add_argument("--max-pool-rows", type=int, default=0, help="0 = use all completed pool shards")
    ap.add_argument("--lambda-grid", default="0.5,1.0,2.0,4.0")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    persist_dir = os.path.join(args.work_root, "persist")
    lam_grid = tuple(float(x) for x in args.lambda_grid.split(",") if x.strip())

    bench_df, pool_df, tr_idx, va_idx, te_idx, classes = load_and_split_open_pool_v23()
    c2i = {c: i for i, c in enumerate(classes)}
    y_bench_str = bench_df["model"].to_numpy(dtype=object)
    y_bench_i = np.array([c2i[c] for c in y_bench_str], dtype=np.int64)
    p_bench_i = pd.factorize(bench_df["prompt_canon"])[0].astype(np.int64)

    bench_data = _load_compact_glob(os.path.join(persist_dir, "bench5760_compact_s*.npz"))
    assert len(bench_data["tok_len"]) == len(bench_df), (
        f"bench5760 incomplete: {len(bench_data['tok_len'])} vs {len(bench_df)}"
    )

    pool_paths, n_pool = _discover_pool_compact_shards(persist_dir, max_rows=args.max_pool_rows)
    y_pool_i = np.array([c2i[c] for c in pool_df["model"].iloc[:n_pool].to_numpy()], dtype=np.int64)
    # Offset pool prompt IDs cleanly above bench prompt IDs so zero accidental ID collision!
    p_pool_i = pd.factorize(pool_df["prompt_canon"].iloc[:n_pool])[0].astype(np.int64) + int(p_bench_i.max() + 100)
    print(f"[VOX V2-A] Loaded bench5760 + {len(pool_paths)} completed pool shards (N_pool={n_pool:,}) in {time.time()-t0:.1f}s")

    H_bench = bench_data["h_mean"]  # (5760, 2, 4096) for [L5, L23]
    tok_len_bench = bench_data["tok_len"]
    aux_parts = [bench_data[k] for k in ("tok_dyn", "syn_markov", "temp_est") if k in bench_data]
    X_aux_bench = np.hstack(aux_parts).astype(np.float32) if aux_parts else None

    y_tr, y_va, y_te = y_bench_i[tr_idx], y_bench_i[va_idx], y_bench_i[te_idx]
    y_va_str, y_te_str = y_bench_str[va_idx], y_bench_str[te_idx]
    p_tr = p_bench_i[tr_idx]
    n_classes = len(classes)

    results = {}

    def _rec(name: str, p_va: np.ndarray, p_te: np.ndarray) -> None:
        m_va = score_predictions(y_va_str, p_va, classes)
        m_te = score_predictions(y_te_str, p_te, classes)
        results[name] = {"val": m_va, "test": m_te}
        print(
            f"  {name:<42s} | Val Bal={m_va['bal_acc']:.4f} AUROC={m_va['auroc_ovr']:.4f} "
            f"| Test Bal={m_te['bal_acc']:.4f} AUROC={m_te['auroc_ovr']:.4f} Lab={m_te['lab_bal_acc']:.4f} Top3={m_te['top3']:.4f}"
        )

    # ── 1. Baseline M4: Unpaired Streaming Ledoit-Wolf LDA (L5 & L23, 40/60) ──
    print("\n[Stage 1] Baseline M4 (Unpaired Marginal LW-LDA L5 + L23)...")
    m4_oofs, m4_vas, m4_tes = [], [], []
    for j, lname in enumerate(("L5", "L23")):
        X_tr_l, X_va_l, X_te_l = H_bench[tr_idx, j], H_bench[va_idx, j], H_bench[te_idx, j]

        def _iter_m4(_j=j, _Xtr=X_tr_l):
            yield _Xtr, y_tr
            off = 0
            for sp in pool_paths:
                arr = np.load(sp)["h_mean"][:, _j, :]
                nr = len(arr)
                yield arr, y_pool_i[off : off + nr]
                off += nr

        lda = fit_exact_lw_lda_streaming(_iter_m4, n_classes=n_classes, p=X_tr_l.shape[1])
        oof, (pva, pte), _ = fit_calibrated_score_head(
            lda_scores(X_tr_l, lda), y_tr, p_tr, [lda_scores(X_va_l, lda), lda_scores(X_te_l, lda)]
        )
        m4_oofs.append(oof)
        m4_vas.append(pva)
        m4_tes.append(pte)
        _rec(f"Baseline_M4_{lname}", pva, pte)

    # Standard 40/60 log-prob blend (matching original champion M4)
    def _blend_40_60(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        lg = 0.4 * np.log(np.clip(p0, 1e-7, 1.0)) + 0.6 * np.log(np.clip(p1, 1e-7, 1.0))
        lg -= lg.max(axis=-1, keepdims=True)
        ex = np.exp(lg)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    _rec("Baseline_M4_StaticMean_40_60", _blend_40_60(m4_vas[0], m4_vas[1]), _blend_40_60(m4_tes[0], m4_tes[1]))

    # ── 2. VOX-PLDA V2-A: Two-Factor Mirror PLDA + Spherical Norm + Oblique LEACE + Hierarchical 6-Lab Specialists ──
    print("\n[Stage 2] VOX-PLDA V2-A (Two-Factor Alternating GLS + OAS + Spherical + LEACE + 6-Lab Specialists)...")
    vox_oofs_m, vox_vas_m, vox_tes_m = [], [], []
    vox_oofs_leace, vox_vas_leace, vox_tes_leace = [], [], []
    vox_oofs_hier, vox_vas_hier, vox_tes_hier = [], [], []

    L_tr = _length_basis(tok_len_bench[tr_idx])
    for j, lname in enumerate(("L5", "L23")):
        X_tr_l, X_va_l, X_te_l = H_bench[tr_idx, j], H_bench[va_idx, j], H_bench[te_idx, j]

        def _iter_tf(_j=j, _Xtr=X_tr_l):
            yield _Xtr, y_tr, p_tr
            off = 0
            for sp in pool_paths:
                arr = np.load(sp)["h_mean"][:, _j, :]
                nr = len(arr)
                yield arr, y_pool_i[off : off + nr], p_pool_i[off : off + nr]
                off += nr

        pack = fit_and_eval_vox_plda_layer(
            _iter_tf, X_tr_l, y_tr, p_tr, X_va_l, X_te_l, n_classes=n_classes, lambda_grid=lam_grid, n_gls_iters=5
        )
        print(
            f"  [{lname}] best_lambda={pack['best_lambda']:.2f} | "
            f"alpha_P={pack['alpha_P']:.4f}, alpha_E={pack['alpha_E']:.4f}"
        )
        _rec(f"VOX_PLDA_Mahal_{lname}", pack["mahal"]["p_va"], pack["mahal"]["p_te"])
        _rec(f"VOX_PLDA_JointSphere_{lname}", pack["joint"]["p_va"], pack["joint"]["p_te"])
        vox_oofs_m.append(pack["mahal"]["oof_tr"])
        vox_vas_m.append(pack["mahal"]["p_va"])
        vox_tes_m.append(pack["mahal"]["p_te"])

        # Apply exact Oblique LEACE length erasure on the joint PLDA scores
        plda_best = SphericalMirrorPLDA(pack["tf_model"], lambda_prompt=pack["best_lambda"])
        F_tr = plda_best.joint_score_features(X_tr_l)
        F_va = plda_best.joint_score_features(X_va_l)
        F_te = plda_best.joint_score_features(X_te_l)
        leace = ObliqueLEACE(reg_xx=1e-2).fit(F_tr, L_tr)
        oof_l, (pva_l, pte_l), _ = fit_calibrated_score_head(
            leace.transform(F_tr), y_tr, p_tr, [leace.transform(F_va), leace.transform(F_te)]
        )
        _rec(f"VOX_PLDA_Sphere_LEACE_{lname}", pva_l, pte_l)
        vox_oofs_leace.append(oof_l)
        vox_vas_leace.append(pva_l)
        vox_tes_leace.append(pte_l)

        # Hierarchical 6-Lab Sibling Specialist PLDA (6 dedicated 4096x4096 lab-local precision matrices!)
        hier = fit_hierarchical_lab_sibling_plda(
            _iter_tf,
            X_tr_l, y_tr, p_tr, X_va_l, X_te_l,
            classes=classes,
            global_oof_probs=oof_l,
            global_va_probs=pva_l,
            global_te_probs=pte_l,
            lambda_prompt=pack["best_lambda"],
            n_gls_iters=5,
        )
        _rec(f"VOX_Hierarchical_6Lab_{lname}", hier["p_va"], hier["p_te"])
        vox_oofs_hier.append(hier["oof_tr"])
        vox_vas_hier.append(hier["p_va"])
        vox_tes_hier.append(hier["p_te"])

    # Leak-free inner-OOF fusion across L5 + L23 for each VOX-PLDA tier
    for tag, oofs, vas, tes in (
        ("VOX_PLDA_Mahal_L5L23_OOF", vox_oofs_m, vox_vas_m, vox_tes_m),
        ("VOX_PLDA_Sphere_LEACE_L5L23_OOF", vox_oofs_leace, vox_vas_leace, vox_tes_leace),
        ("VOX_Hierarchical_6Lab_L5L23_OOF", vox_oofs_hier, vox_vas_hier, vox_tes_hier),
    ):
        _, _, (pva_f, pte_f) = fit_oof_temperature_blend(oofs, y_tr, [vas, tes], l2_reg=1e-2)
        _rec(tag, pva_f, pte_f)

    # Full VOX V2-A Fusion: Global Spherical+LEACE (L5, L23) + Hierarchical 6-Lab Specialists (L5, L23) + Aux!
    all_oofs = vox_oofs_leace + vox_oofs_hier
    all_vas = vox_vas_leace + vox_vas_hier
    all_tes = vox_tes_leace + vox_tes_hier
    if X_aux_bench is not None:
        Xa_tr = np.nan_to_num(X_aux_bench[tr_idx], nan=0.0, posinf=0.0, neginf=0.0)
        Xa_va = np.nan_to_num(X_aux_bench[va_idx], nan=0.0, posinf=0.0, neginf=0.0)
        Xa_te = np.nan_to_num(X_aux_bench[te_idx], nan=0.0, posinf=0.0, neginf=0.0)
        mu_a = Xa_tr.mean(axis=0, keepdims=True)
        sd_a = np.maximum(Xa_tr.std(axis=0, keepdims=True), 1e-6)
        leace_a = ObliqueLEACE(reg_xx=1e-2).fit((Xa_tr - mu_a) / sd_a, L_tr)
        oof_a, (pva_a, pte_a), _ = fit_calibrated_score_head(
            leace_a.transform((Xa_tr - mu_a) / sd_a),
            y_tr, p_tr,
            [leace_a.transform((Xa_va - mu_a) / sd_a), leace_a.transform((Xa_te - mu_a) / sd_a)],
        )
        _rec("VOX_Aux_Temp_Syn_Kinematics_LEACE", pva_a, pte_a)
        all_oofs.append(oof_a)
        all_vas.append(pva_a)
        all_tes.append(pte_a)

    w_opt, T_opt, (pva_full, pte_full) = fit_oof_temperature_blend(all_oofs, y_tr, [all_vas, all_tes], l2_reg=1e-2)
    _rec("VOX_V2A_Full_OOF_Fusion", pva_full, pte_full)

    # ── 3. Zero-Shot Unseen-Lab Binary Verification Stress Test using compact `VoxVoiceDetector(mode="human_vs_llm")` ──
    # Hold out ALL 3 Qwen models from training, treat `claude-opus-5` as reference voice ("human") to test
    # whether the Human-Ellipsoid Anomaly Guard + Multi-Voice Marginalization catches UNSEEN families cleanly!
    print("\n[Stage 3] Compact `VoxVoiceDetector(mode='human_vs_llm')` Unseen-Family Stress Test on bench5760...")
    ref_voice = str(classes[0])
    unseen_lab = "Qwen"
    cls_labs = get_labs(classes)
    unseen_cls = set(classes[cls_labs == unseen_lab].tolist())
    seen_tr_m = np.array([str(c) not in unseen_cls for c in y_bench_str[tr_idx]], dtype=bool)
    y_cal_hv = np.where(y_bench_str[tr_idx][seen_tr_m] == ref_voice, "human", y_bench_str[tr_idx][seen_tr_m])

    det_hv = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(1.0, 2.0), use_hierarchy=True)
    rep_hv = det_hv.fit(
        {"L5": H_bench[tr_idx, 0][seen_tr_m], "L23": H_bench[tr_idx, 1][seen_tr_m]},
        y_cal_hv,
        prompt_ids_fit=p_tr[seen_tr_m],
        X_aux_cal=X_aux_bench[tr_idx][seen_tr_m] if X_aux_bench is not None else None,
        tok_len_cal=tok_len_bench[tr_idx][seen_tr_m],
    )
    p_te_hv = det_hv.predict_proba(
        {"L5": H_bench[te_idx, 0], "L23": H_bench[te_idx, 1]},
        X_aux=X_aux_bench[te_idx] if X_aux_bench is not None else None,
    )
    y_te_bin = (y_te_str != ref_voice).astype(np.int64)
    auc_all = float(roc_auc_score(y_te_bin, p_te_hv[:, 1]))
    unseen_te_m = (y_te_str == ref_voice) | np.isin(y_te_str, list(unseen_cls))
    auc_unseen = float(roc_auc_score((y_te_str[unseen_te_m] != ref_voice).astype(np.int64), p_te_hv[unseen_te_m, 1]))
    print(
        f"  [Compact VoxVoiceDetector Stress Test] ref='{ref_voice}' vs all others: "
        f"Test AUROC={auc_all:.4f} | Strictly UNSEEN Lab ('{unseen_lab}') AUROC={auc_unseen:.4f}"
    )

    out_path = args.out_json or os.path.join(args.work_root, f"vox_v2a_results_n{n_pool}.json")
    payload = {
        "n_pool": n_pool,
        "elapsed_sec": round(time.time() - t0, 2),
        "fusion_weights": [round(float(x), 4) for x in w_opt],
        "fusion_temps": [round(float(x), 4) for x in T_opt],
        "results": results,
        "compact_unseen_family_stress_test": {
            "ref_voice": ref_voice,
            "unseen_lab": unseen_lab,
            "auroc_all": auc_all,
            "auroc_unseen_lab": auc_unseen,
            "inner_oof_auroc": rep_hv.inner_oof_auroc,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[VOX V2-A] Saved full summary -> {out_path} (elapsed={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
