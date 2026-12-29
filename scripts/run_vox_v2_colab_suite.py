"""
Compact High-Powered VOX-V2 End-to-End Colab GPU Suite:
  Experiment 1 — Official Kaggle `55/25/20` (`Val=684` / Untouched `Test=558`) 18-Model Attribution:
    - Extracts compact VOX-V2 single-pass features (`VoxCompactExtractor`: sink-trimmed `self_attn`+`mlp`
      at L5/L23 + Corpus-Centered Wiener Cross-Role Residuals + Log-Euclidean SPD Cov + Raw-Token
      Depth-2 Levy/Wavelet/Lastde++ + Exact 3-Step Newton Decoding-Physics + Fixed-BPE 8-Role Markov)
      on all 2,699 official passages (+ optional N_pool Open Pool v23 mirrors!).
    - Head-to-head comparison: Static M4 Baseline vs Two-Factor Spherical PLDA + Oblique LEACE +
      Hierarchical 6-Lab Specialist PLDA + Compact `VoxVoiceDetector(mode="multiclass")` +
      Stage V2-B `KVContrastiveExemplarReranker` (Protocol A Top-3 reranker on borderline passages)!
  Experiment 2 — Compact Human-vs-LLM Detection & Zero-Shot Unseen Frontier-LLM Transfer:
    - Extracts compact VOX-V2 features on HuggingFace `Hello-SimpleAI/HC3` (`human` vs `chatgpt`)
      plus unseen 2025-2026 frontier LLMs from Open Pool v23 (Claude/Gemini/GPT/Qwen/GLM/Kimi).
    - Benchmarks ONE-LINE switch `VoxVoiceDetector(mode="human_vs_llm", human_label="human")` on:
        (a) In-domain unseen-prompt Human vs. ChatGPT (AUROC, BalAcc, TPR@1%FPR)
        (b) Strictly ZERO-SHOT Human vs. Unseen 2025-2026 Frontier LLMs!
        (c) Multi-Voice Pangram-style mode (Human + 4 frontier labs -> zero-shot on 2 held-out frontier labs!)
    - Saves compact `.pkl` checkpoints (~15-30 MB) ready for instant deployment!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from ntl_ext.config_data import get_labs, make_split_55_25_20, score_predictions
from ntl_ext.lda_basis import fit_calibrated_score_head, fit_exact_lw_lda, lda_scores
from ntl_ext.sequential_preprompt import KVContrastiveExemplarReranker
from ntl_ext.vox_detector import VoxVoiceDetector
from ntl_ext.vox_extractor_v2 import (
    VoxCompactExtractor,
    apply_wiener_role_residualizers,
    fit_wiener_role_residualizers,
)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default="/content/train.csv")
    ap.add_argument("--open-pool-parquet", default="/kaggle/input/name-that-llm-open-pool/ntl_open_pool.parquet")
    ap.add_argument("--backbone", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--n-pool", type=int, default=6000, help="Open Pool v23 mirrors to augment official 55/25/20")
    ap.add_argument("--hc3-max", type=int, default=1600, help="Total HC3 passages (human + chatgpt) for Exp 2")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--run-reranker", action="store_true", help="Also run Stage V2-B Protocol A KV reranker on Val/Test")
    ap.add_argument("--out-dir", default="/content/vox_v2_results")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    report: Dict = {"backbone": args.backbone, "n_pool": args.n_pool}

    extractor = VoxCompactExtractor(
        model_name=args.backbone,
        split_sublayers=True,
        trim_sink=2,
        spd_rank=16,
        max_len=512,
        batch_size=args.batch_size,
    )
    l_e, l_l = extractor.layers
    print(f"[VOX-V2 Suite] Loaded {args.backbone} | layers=({l_e}, {l_l}) | d={extractor.d_model}")

    # =========================================================================
    # EXPERIMENT 1: Official 55/25/20 Kaggle Attribution (`Val=684` / `Test=558`)
    # =========================================================================
    if os.path.exists(args.train_csv):
        train_df = pd.read_csv(args.train_csv).reset_index(drop=True)
        tr_idx, va_idx, te_idx = make_split_55_25_20(train_df, seed=42)
        classes = np.array(sorted(train_df["model"].unique()), dtype=object)
        c2i = {str(c): i for i, c in enumerate(classes)}
        y_all_str = train_df["model"].to_numpy(dtype=object)
        y_all_i = np.array([c2i[str(c)] for c in y_all_str], dtype=np.int64)
        p_all = train_df["prompt_id"].to_numpy()

        print(f"\n[Exp 1] Extracting compact VOX-V2 features on {len(train_df):,} official competition passages...")
        comp_cache = os.path.join(args.out_dir, f"cache_comp_{args.backbone.replace('/', '_')}.npz")
        if os.path.exists(comp_cache):
            cd = np.load(comp_cache)
            f_comp = {
                "X_layers": {k[2:]: cd[k] for k in cd.files if k.startswith("L_")},
                "X_aux": cd["X_aux"],
                "h_role_func": cd["h_role_func"],
                "h_role_punct": cd["h_role_punct"],
                "h_role_content": cd["h_role_content"],
                "tok_len": cd["tok_len"],
            }
            print(f"  [Cache Hit] {comp_cache}")
        else:
            f_comp = extractor.extract(train_df["text"].tolist(), show_progress=True)
            np.savez(
                comp_cache,
                **{f"L_{k}": v.astype(np.float16) for k, v in f_comp["X_layers"].items()},
                X_aux=f_comp["X_aux"],
                h_role_func=f_comp["h_role_func"].astype(np.float16),
                h_role_punct=f_comp["h_role_punct"].astype(np.float16),
                h_role_content=f_comp["h_role_content"].astype(np.float16),
                tok_len=f_comp["tok_len"],
            )

        # Optional leak-free Open Pool v23 mirror augmentation
        X_fit_layers = {k: v[tr_idx] for k, v in f_comp["X_layers"].items()}
        y_fit_str = y_all_str[tr_idx]
        p_fit_raw = p_all[tr_idx].astype(object)
        f_tr_for_wiener = {k: v[tr_idx] for k, v in f_comp.items() if isinstance(v, np.ndarray)}

        if args.n_pool > 0 and os.path.exists(args.open_pool_parquet):
            import pyarrow.parquet as pq
            from ntl_ext.config_data import normalize_text

            avail = set(pq.ParquetFile(args.open_pool_parquet).schema.names)
            cols = [c for c in ("text", "model", "prompt_canon", "match_weight", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen") if c in avail]
            pdf = pd.read_parquet(args.open_pool_parquet, columns=cols)
            pdf = pdf[pdf["text"].notna() & (pdf["text"].astype(str).str.len() > 20) & pdf["model"].isin(classes)].copy()
            if "flag_near_train_prompt" in pdf.columns:
                pdf = pdf[~pdf["flag_near_train_prompt"].fillna(False)]
            if "flag_train_prompt_regen" in pdf.columns:
                pdf = pdf[~pdf["flag_train_prompt_regen"].fillna(False)]
            if "gen_reasoning" in pdf.columns:
                pdf = pdf[(pdf["model"] != "kimi-k3") | (pdf["gen_reasoning"] == "high")]
            pdf = pdf.drop_duplicates(["prompt_canon", "model"])
            train_norms = set(normalize_text(t) for t in train_df["text"].tolist())
            pdf["_norm"] = [normalize_text(t) for t in pdf["text"].tolist()]
            pdf = pdf[~pdf["_norm"].isin(train_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
            # Pick highest mirror-completeness prompts first!
            pdf["_pcnt"] = pdf.groupby("prompt_canon")["model"].transform("nunique")
            pdf = pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort")
            pdf = pdf.iloc[: args.n_pool].reset_index(drop=True)
            pool_cache = os.path.join(args.out_dir, f"cache_pool{len(pdf)}_{args.backbone.replace('/', '_')}.npz")
            if os.path.exists(pool_cache):
                pd_c = np.load(pool_cache)
                f_pool = {
                    "X_layers": {k[2:]: pd_c[k] for k in pd_c.files if k.startswith("L_")},
                    "X_aux": pd_c["X_aux"],
                    "h_role_func": pd_c["h_role_func"],
                    "h_role_punct": pd_c["h_role_punct"],
                    "h_role_content": pd_c["h_role_content"],
                    "tok_len": pd_c["tok_len"],
                }
                print(f"  [Cache Hit] {pool_cache}")
            else:
                print(f"[Exp 1] Extracting {len(pdf):,} zero-overlap Open Pool v23 mirror passages...")
                f_pool = extractor.extract(pdf["text"].tolist(), show_progress=True)
                np.savez(
                    pool_cache,
                    **{f"L_{k}": v.astype(np.float16) for k, v in f_pool["X_layers"].items()},
                    X_aux=f_pool["X_aux"],
                    h_role_func=f_pool["h_role_func"].astype(np.float16),
                    h_role_punct=f_pool["h_role_punct"].astype(np.float16),
                    h_role_content=f_pool["h_role_content"].astype(np.float16),
                    tok_len=f_pool["tok_len"],
                )
            for k in X_fit_layers:
                X_fit_layers[k] = np.concatenate([X_fit_layers[k], f_pool["X_layers"][k]], axis=0)
            y_fit_str = np.concatenate([y_fit_str, pdf["model"].to_numpy(dtype=object)], axis=0)
            p_fit_raw = np.concatenate([p_fit_raw, ("pool_" + pdf["prompt_canon"].astype(str)).to_numpy(dtype=object)], axis=0)
            for rk in ("h_role_func", "h_role_punct", "h_role_content"):
                f_tr_for_wiener[rk] = np.concatenate([f_comp[rk][tr_idx], f_pool[rk]], axis=0)
            f_pool_for_exp2 = (pdf, f_pool)
        else:
            f_pool_for_exp2 = None

        # Fit Corpus-Centered Wiener Cross-Role Residualizers strictly on training data!
        wiener = fit_wiener_role_residualizers(f_tr_for_wiener, ridge_frac=0.05)
        w_comp = apply_wiener_role_residualizers(f_comp, wiener)
        w_fit = apply_wiener_role_residualizers(f_tr_for_wiener, wiener)

        X_comp_all = dict(f_comp["X_layers"])
        X_comp_all.update(w_comp)
        X_fit_all = dict(X_fit_layers)
        X_fit_all.update(w_fit)

        # Baseline M4 (Exact Unpaired Marginal LW-LDA on post-block residual stream L_early & L_late)
        X_m4_fit_e = X_fit_layers[f"L{l_e}"]
        X_m4_fit_l = X_fit_layers[f"L{l_l}"]
        X_m4_c_e = f_comp["X_layers"][f"L{l_e}"]
        X_m4_c_l = f_comp["X_layers"][f"L{l_l}"]
        y_fit_i = np.array([c2i[str(c)] for c in y_fit_str], dtype=np.int64)
        lda_e = fit_exact_lw_lda(X_m4_fit_e, y_fit_i, len(classes))
        lda_l = fit_exact_lw_lda(X_m4_fit_l, y_fit_i, len(classes))
        _, (pva_e, pte_e), _ = fit_calibrated_score_head(
            lda_scores(X_m4_c_e[tr_idx], lda_e), y_all_i[tr_idx], p_all[tr_idx],
            [lda_scores(X_m4_c_e[va_idx], lda_e), lda_scores(X_m4_c_e[te_idx], lda_e)],
        )
        _, (pva_l, pte_l), _ = fit_calibrated_score_head(
            lda_scores(X_m4_c_l[tr_idx], lda_l), y_all_i[tr_idx], p_all[tr_idx],
            [lda_scores(X_m4_c_l[va_idx], lda_l), lda_scores(X_m4_c_l[te_idx], lda_l)],
        )
        def _b4060(a, b):
            lg = 0.4 * np.log(np.clip(a, 1e-7, 1.0)) + 0.6 * np.log(np.clip(b, 1e-7, 1.0))
            lg -= lg.max(-1, keepdims=True)
            ex = np.exp(lg)
            return (ex / ex.sum(-1, keepdims=True)).astype(np.float32)

        m4_va = score_predictions(y_all_str[va_idx], _b4060(pva_e, pva_l), classes)
        m4_te = score_predictions(y_all_str[te_idx], _b4060(pte_e, pte_l), classes)
        print(f"  [Baseline M4]       Val Bal={m4_va['bal_acc']:.4f} AUROC={m4_va['auroc_ovr']:.4f} | Test Bal={m4_te['bal_acc']:.4f} AUROC={m4_te['auroc_ovr']:.4f}")

        # Compact VOX-V2 Multiclass Detector (sub-layers + Wiener + Spherical PLDA + LEACE + 6-Lab Specialists + 302-D Aux!)
        det_mc = VoxVoiceDetector(
            mode="multiclass",
            lambda_grid=(0.5, 1.0, 2.0, 4.0),
            use_leace_length_erasure=True,
            use_hierarchy=True,
        )
        rep_mc = det_mc.fit(
            X_fit_all, y_fit_str, prompt_ids_fit=p_fit_raw,
            X_cal_layers={k: v[tr_idx] for k, v in X_comp_all.items()},
            y_cal_str=y_all_str[tr_idx],
            prompt_ids_cal=p_all[tr_idx],
            X_aux_cal=f_comp["X_aux"][tr_idx],
            tok_len_cal=f_comp["tok_len"][tr_idx],
        )
        pva_vox = det_mc.predict_proba({k: v[va_idx] for k, v in X_comp_all.items()}, X_aux=f_comp["X_aux"][va_idx])
        pte_vox = det_mc.predict_proba({k: v[te_idx] for k, v in X_comp_all.items()}, X_aux=f_comp["X_aux"][te_idx])
        vox_va = score_predictions(y_all_str[va_idx], pva_vox, classes)
        vox_te = score_predictions(y_all_str[te_idx], pte_vox, classes)
        print(f"  [VOX-V2 Compact]    Val Bal={vox_va['bal_acc']:.4f} AUROC={vox_va['auroc_ovr']:.4f} | Test Bal={vox_te['bal_acc']:.4f} AUROC={vox_te['auroc_ovr']:.4f}")
        print("  [VOX-V2 Weights]   ", rep_mc.fusion_weights)
        det_mc.save(os.path.join(args.out_dir, "vox_v2_multiclass_18model.pkl"))

        report["exp1_official_55_25_20"] = {
            "baseline_m4": {"val": m4_va, "test": m4_te},
            "vox_v2_compact": {"val": vox_va, "test": vox_te, "weights": rep_mc.fusion_weights, "lambdas": rep_mc.best_lambdas},
        }

        # Optional Stage V2-B Protocol A: KV-Cached Top-3 Contrastive Exemplar Reranker!
        if args.run_reranker:
            print("\n[Exp 1b] Running Stage V2-B Protocol A KV-Cached Contrastive Exemplar Reranker (Top-3)...")
            tr_texts_arr = train_df["text"].iloc[tr_idx].to_numpy(dtype=object)
            tr_y_arr = y_all_str[tr_idx]
            ex_bank = {}
            for cname in classes:
                cm = np.where(tr_y_arr == cname)[0]
                # Pick 2 medium-length cross-prompt exemplars strictly from tr55
                lens_c = np.array([len(str(tr_texts_arr[i])) for i in cm])
                ord_c = cm[np.argsort(np.abs(lens_c - np.median(lens_c)))]
                ex_bank[str(cname)] = [str(tr_texts_arr[i]) for i in ord_c[:2]]
            neutral_ctrl = [
                "The archive lists municipal transit timetables, coastal weather reports, and regional agricultural indices for reference.",
                "Standard catalog entries summarize hardware specifications, maintenance schedules, and archival inventory dates neutrally.",
            ]
            reranker = KVContrastiveExemplarReranker(
                extractor.tok, extractor.model, layer_id=l_l, prefix_len=384, passage_max_len=320
            )
            reranker.build_kv_bank(ex_bank, neutral_control_texts=neutral_ctrl)

            va_texts = train_df["text"].iloc[va_idx].tolist()
            te_texts = train_df["text"].iloc[te_idx].tolist()
            topk_va = np.argsort(-pva_vox, axis=-1)[:, :3]
            topk_te = np.argsort(-pte_vox, axis=-1)[:, :3]
            s_nll_va, _ = reranker.score_candidates(va_texts, topk_va, classes)
            s_nll_te, _ = reranker.score_candidates(te_texts, topk_te, classes)

            best_b, best_vb = 0.0, vox_va["bal_acc"]
            for beta_nll in (0.05, 0.15, 0.30, 0.45, 0.70, 1.0):
                p_rr_va = reranker.rerank_stage1_probs(pva_vox, topk_va, s_nll_va, beta_nll=beta_nll, beta_act=0.0)
                vb = float(balanced_accuracy_score(y_all_str[va_idx], classes[p_rr_va.argmax(-1)]))
                if vb > best_vb:
                    best_vb, best_b = vb, beta_nll
            p_te_rr = reranker.rerank_stage1_probs(pte_vox, topk_te, s_nll_te, beta_nll=best_b, beta_act=0.0)
            rr_te = score_predictions(y_all_str[te_idx], p_te_rr, classes)
            print(f"  [VOX-V2 + KV Rerank] best_beta={best_b:.2f} | Val Bal={best_vb:.4f} | Test Bal={rr_te['bal_acc']:.4f} AUROC={rr_te['auroc_ovr']:.4f}")
            report["exp1_official_55_25_20"]["vox_v2_plus_kv_reranker"] = {"best_beta_nll": best_b, "val_bal": best_vb, "test": rr_te}
    else:
        f_pool_for_exp2 = None
        print(f"[Exp 1] Skipped (--train-csv not found at {args.train_csv})")

    # =========================================================================
    # EXPERIMENT 2: Compact Human-vs-LLM Detection + Zero-Shot Frontier Transfer
    # =========================================================================
    try:
        import json as _json
        from huggingface_hub import hf_hub_download
        print(f"\n[Exp 2] Loading HuggingFace HC3 via direct JSONL (up to {args.hc3_max} paired passages)...")
        jpath = hf_hub_download(repo_id="Hello-SimpleAI/HC3", filename="all.jsonl", repo_type="dataset")
        rows = []
        with open(jpath, "r", encoding="utf-8") as jf:
            for qi, line in enumerate(jf):
                ex = _json.loads(line)
                h_ans = [a for a in (ex.get("human_answers") or []) if a and len(str(a).strip()) > 80]
                c_ans = [a for a in (ex.get("chatgpt_answers") or []) if a and len(str(a).strip()) > 80]
                if h_ans and c_ans:
                    rows.append({"text": str(h_ans[0]).strip(), "label": "human", "prompt_id": f"hc3_{qi}"})
                    rows.append({"text": str(c_ans[0]).strip(), "label": "chatgpt", "prompt_id": f"hc3_{qi}"})
                if len(rows) >= args.hc3_max:
                    break
        hdf = pd.DataFrame(rows)
        hc3_cache = os.path.join(args.out_dir, f"cache_hc3_{len(hdf)}_{args.backbone.replace('/', '_')}.npz")
        if os.path.exists(hc3_cache):
            hd_c = np.load(hc3_cache)
            f_hc3 = {
                "X_layers": {k[2:]: hd_c[k] for k in hd_c.files if k.startswith("L_")},
                "X_aux": hd_c["X_aux"],
                "h_role_func": hd_c["h_role_func"],
                "h_role_punct": hd_c["h_role_punct"],
                "h_role_content": hd_c["h_role_content"],
                "tok_len": hd_c["tok_len"],
            }
            print(f"  [Cache Hit] {hc3_cache}")
        else:
            f_hc3 = extractor.extract(hdf["text"].tolist(), show_progress=True)
            np.savez(
                hc3_cache,
                **{f"L_{k}": v.astype(np.float16) for k, v in f_hc3["X_layers"].items()},
                X_aux=f_hc3["X_aux"],
                h_role_func=f_hc3["h_role_func"].astype(np.float16),
                h_role_punct=f_hc3["h_role_punct"].astype(np.float16),
                h_role_content=f_hc3["h_role_content"].astype(np.float16),
                tok_len=f_hc3["tok_len"],
            )

        uniq_p = np.sort(hdf["prompt_id"].unique())
        rng = np.random.default_rng(42)
        perm = rng.permutation(uniq_p)
        p_tr_h = set(perm[: int(0.65 * len(perm))])
        tr_h = np.where(hdf["prompt_id"].isin(p_tr_h))[0]
        te_h = np.where(~hdf["prompt_id"].isin(p_tr_h))[0]

        f_tr_h = {k: v[tr_h] for k, v in f_hc3.items() if isinstance(v, np.ndarray)}
        w_h = fit_wiener_role_residualizers(f_tr_h, ridge_frac=0.05)
        Xh_all = dict(f_hc3["X_layers"])
        Xh_all.update(apply_wiener_role_residualizers(f_hc3, w_h))

        # (a) Pure 2-class Human vs ChatGPT -> Zero-Shot transfer to 2025-2026 Frontier LLMs!
        det_hv_bin = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(0.5, 1.0, 2.0), use_human_anomaly_guard=True)
        rep_hv = det_hv_bin.fit(
            {k: v[tr_h] for k, v in Xh_all.items()},
            hdf["label"].iloc[tr_h].to_numpy(),
            prompt_ids_fit=hdf["prompt_id"].iloc[tr_h].to_numpy(),
            X_aux_cal=f_hc3["X_aux"][tr_h],
            tok_len_cal=f_hc3["tok_len"][tr_h],
        )
        p_te_h = det_hv_bin.predict_proba({k: v[te_h] for k, v in Xh_all.items()}, X_aux=f_hc3["X_aux"][te_h])
        y_te_h = (hdf["label"].iloc[te_h].to_numpy() != "human").astype(np.int64)
        auc_hc3 = float(roc_auc_score(y_te_h, p_te_h[:, 1]))
        bal_hc3 = float(balanced_accuracy_score(y_te_h, (p_te_h[:, 1] >= 0.5).astype(np.int64)))
        tpr1_hc3 = tpr_at_fpr(y_te_h, p_te_h[:, 1], 0.01)
        print(f"  [Exp 2a HC3 Human vs ChatGPT] AUROC={auc_hc3:.4f} | BalAcc={bal_hc3:.4f} | TPR@1%FPR={tpr1_hc3:.4f}")
        det_hv_bin.save(os.path.join(args.out_dir, "vox_v2_human_vs_llm_hc3.pkl"))

        exp2_rep = {"hc3_binary": {"auroc": auc_hc3, "bal_acc": bal_hc3, "tpr_at_1pct_fpr": tpr1_hc3}}

        # (b) Strictly ZERO-SHOT Human vs UNSEEN 2025-2026 Frontier LLMs (using already-extracted pool/comp!)
        if f_pool_for_exp2 is not None:
            pdf_2, f_p2 = f_pool_for_exp2
            sub_ai = np.arange(min(1800, len(pdf_2)))
            Xp2 = dict(f_p2["X_layers"])
            Xp2.update(apply_wiener_role_residualizers(f_p2, w_h))
            hum_te_idx = te_h[hdf["label"].iloc[te_h].to_numpy() == "human"]
            X_zs = {k: np.concatenate([Xh_all[k][hum_te_idx], Xp2[k][sub_ai]], axis=0) for k in Xh_all}
            A_zs = np.concatenate([f_hc3["X_aux"][hum_te_idx], f_p2["X_aux"][sub_ai]], axis=0)
            y_zs = np.concatenate([np.zeros(len(hum_te_idx), dtype=np.int64), np.ones(len(sub_ai), dtype=np.int64)])
            p_zs = det_hv_bin.predict_proba(X_zs, X_aux=A_zs)
            auc_zs = float(roc_auc_score(y_zs, p_zs[:, 1]))
            tpr1_zs = tpr_at_fpr(y_zs, p_zs[:, 1], 0.01)
            print(f"  [Exp 2b ZERO-SHOT HC3->18 Frontier LLMs] AUROC={auc_zs:.4f} | TPR@1%FPR={tpr1_zs:.4f}")
            exp2_rep["zero_shot_to_18_frontier_llms"] = {"auroc": auc_zs, "tpr_at_1pct_fpr": tpr1_zs}

            # (c) Pangram-Style Multi-Voice Human + 4 Frontier Labs -> Zero-Shot on 2 HELD-OUT Frontier Labs!
            p_labs = get_labs(pdf_2["model"].to_numpy(dtype=object))
            held_out_labs = {"Qwen", "Kimi"}
            ai_tr_m = ~np.isin(p_labs, list(held_out_labs))
            ai_ho_m = np.isin(p_labs, list(held_out_labs))
            ai_tr_i = np.where(ai_tr_m)[0][:2400]
            ai_ho_i = np.where(ai_ho_m)[0][:600]
            hum_tr_i = tr_h[hdf["label"].iloc[tr_h].to_numpy() == "human"]

            X_mv_tr = {k: np.concatenate([Xh_all[k][hum_tr_i], Xp2[k][ai_tr_i]], axis=0) for k in Xh_all}
            y_mv_tr = np.concatenate([np.full(len(hum_tr_i), "human", dtype=object), pdf_2["model"].iloc[ai_tr_i].to_numpy(dtype=object)])
            p_mv_tr = np.concatenate([hdf["prompt_id"].iloc[hum_tr_i].to_numpy(dtype=object), ("p_" + pdf_2["prompt_canon"].iloc[ai_tr_i].astype(str)).to_numpy(dtype=object)])
            A_mv_tr = np.concatenate([f_hc3["X_aux"][hum_tr_i], f_p2["X_aux"][ai_tr_i]], axis=0)
            L_mv_tr = np.concatenate([f_hc3["tok_len"][hum_tr_i], f_p2["tok_len"][ai_tr_i]], axis=0)

            det_mv = VoxVoiceDetector(mode="human_vs_llm", human_label="human", lambda_grid=(0.5, 1.0, 2.0), use_hierarchy=True, use_human_anomaly_guard=True)
            det_mv.fit(X_mv_tr, y_mv_tr, prompt_ids_fit=p_mv_tr, X_aux_cal=A_mv_tr, tok_len_cal=L_mv_tr)
            X_ho = {k: np.concatenate([Xh_all[k][hum_te_idx], Xp2[k][ai_ho_i]], axis=0) for k in Xh_all}
            A_ho = np.concatenate([f_hc3["X_aux"][hum_te_idx], f_p2["X_aux"][ai_ho_i]], axis=0)
            y_ho = np.concatenate([np.zeros(len(hum_te_idx), dtype=np.int64), np.ones(len(ai_ho_i), dtype=np.int64)])
            p_ho = det_mv.predict_proba(X_ho, X_aux=A_ho)
            auc_ho = float(roc_auc_score(y_ho, p_ho[:, 1]))
            tpr1_ho = tpr_at_fpr(y_ho, p_ho[:, 1], 0.01)
            print(f"  [Exp 2c Pangram Multi-Voice -> UNSEEN Qwen+Kimi Labs] AUROC={auc_ho:.4f} | TPR@1%FPR={tpr1_ho:.4f}")
            det_mv.save(os.path.join(args.out_dir, "vox_v2_human_vs_multillm.pkl"))
            exp2_rep["multivoice_to_unseen_qwen_kimi"] = {"auroc": auc_ho, "tpr_at_1pct_fpr": tpr1_ho}

        report["exp2_human_vs_llm"] = exp2_rep
    except Exception as exc:
        print(f"[Exp 2] Warning: {exc}")
        report["exp2_error"] = str(exc)

    report["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    out_json = os.path.join(args.out_dir, "vox_v2_suite_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[VOX-V2 Suite] Complete in {report['total_elapsed_min']:.1f} min -> {out_json}")


if __name__ == "__main__":
    main()
