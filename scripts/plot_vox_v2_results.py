"""
Generate publication-grade summary figures from downloaded VOX-V2.3 / VOX-MoE results:
  1. fig1_pool_scaling_and_moe.png:
       - Open Pool v23 Scaling Curve (0 -> 4k -> 8k): Baseline M4 vs VOX-V2.3 Compact2L / Full+MAP+MoE /
         GPU SparseMoE-6 SupCon / VoxMoERouter / Stage V2-B / Cross-Backbone Fusion
       - Per-Lab Dynamic Expert Routing Weights Heatmap (VoxMoERouter diagnostics)
  2. fig2_human_vs_llm_and_lodo.png:
       - Compact Human-vs-LLM (HC3, Zero-Shot 18 Frontier LLMs NoGuard vs FixedGuard, Pangram Multi-Voice -> Unseen Qwen+Moonshot)
       - 5-Domain Leave-One-Domain-Out (LODO) Cross-Domain Human-vs-LLM (AUROC & TPR@1%FPR)
  3. fig3_aux302_ablation.png:
       - 302-D Auxiliary Feature-Group Ablation on 18-Model Attribution & 5-Domain HC3 Human-vs-LLM
  4. fig4_compact_backbone_pareto.png:
       - Compact Observer Backbone Pareto Frontier (Qwen3-1.7B vs Qwen3-4B vs Qwen3-8B)
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> None:
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "vox_v2_final")
    os.makedirs(res_dir, exist_ok=True)

    p1 = _load_json(os.path.join(res_dir, "phase1_qwen4b_core_and_human_summary.json"))
    p1c = _load_json(os.path.join(res_dir, "phase1c_qwen4b_human_fixed_summary.json"))
    hc9 = _load_json(os.path.join(res_dir, "vox_v2_9k_summary.json"))
    hc25 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_25k_mistake_supcon.json"))
    hc35 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_35k.json")) or _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_25k.json"))
    hc75 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_75k.json"))
    hc90 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_90k.json"))
    hc180 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_180k.json"))
    hc270 = _load_json(os.path.join(res_dir, "vox_v2_full_community_summary_FULL_270k.json"))
    lora270 = _load_json(os.path.join(res_dir, "lora_270k_summary.json"))
    raid = _load_json(os.path.join(res_dir, "raid_human_vs_llm_summary.json"))
    s2 = _load_json(os.path.join(res_dir, "stage_v2b_preprompt_summary.json"))
    pa17 = _load_json(os.path.join(res_dir, "compact_1p7b_pareto.json"))
    xf = _load_json(os.path.join(res_dir, "cross_backbone_fusion_summary.json"))

    # Pick highest-scale completed full-community JSON for VoxMoERouter heatmap & Pangram
    hc_latest = next((d for d in (hc270, hc180, hc90, hc35, hc25, hc9) if d and d.get("moe_routing_diagnostics")), hc9)
    hc_pan_src = next((d for d in (hc270, hc180, hc90, hc35, hc25, hc9) if d and d.get("exp2_pangram_multivoice")), hc9)

    # ── Figure 1: Full Community Pool Scaling Curve (0k -> 9k -> 25k -> 35k -> 75k -> 90k -> 270.5k) + VoxMoERouter Heatmap ──
    exp0 = p1.get("exp1_tr55_full_vox_v2", {})
    combined_18m = dict(exp0)
    for src_d in (hc9, hc25, hc35, hc75, hc90, hc180, hc270):
        combined_18m.update(src_d.get("exp1_pool_scaling_and_moe", {}))
        combined_18m.update(src_d.get("exp1_full_community", {}))

    if combined_18m:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=170)

        def _pull_series(candidates_by_scale, split="test", metric="bal_acc"):
            xs, ys = [], []
            for sc, cands in candidates_by_scale:
                for c in cands:
                    if c in combined_18m:
                        xs.append(sc)
                        ys.append(100.0 * combined_18m[c][split][metric])
                        break
            return xs, ys

        def _prefix_cands(prefix: str, n_exact_list: list[int]):
            out = [f"{prefix}_{n}" for n in n_exact_list]
            for k in combined_18m:
                if k.startswith(prefix + "_"):
                    try:
                        nv = int(k.rsplit("_", 1)[-1])
                        if any(abs(nv - t) <= 2000 for t in n_exact_list):
                            out.append(k)
                    except ValueError:
                        pass
            return out

        ax = axes[0]
        series_spec = [
            (
                "Baseline M4 (L5+L23 LW-LDA)",
                "o--",
                "#7f7f7f",
                [
                    (0.0, ["Baseline_M4_L5L23_tr55"]),
                    (9.0, ["Baseline_M4_L5L23_pool9000", "Baseline_M4_L5L23_FULL_9000"]),
                    (35.0, _prefix_cands("Baseline_M4_L5L23_FULL", [35000])),
                    (75.0, _prefix_cands("Baseline_M4_L5L23_FULL", [75000])),
                    (90.0, _prefix_cands("Baseline_M4_L5L23_FULL", [90000])),
                    (180.0, _prefix_cands("Baseline_M4_L5L23_FULL", [180000])),
                    (270.5, _prefix_cands("Baseline_M4_L5L23_FULL", [270528])),
                ],
            ),
            (
                "VOX-V2.3 Compact2L (+MAP +MoE)",
                "s-",
                "#1f77b4",
                [
                    (0.0, ["VOX_V2.3_Compact2L_Aux_tr55"]),
                    (9.0, ["VOX_V2.3_Compact2L_MAP_MoE_pool9000", "VOX_V2.3_Compact2L_MAP_MoE_FULL_9000"]),
                    (35.0, _prefix_cands("VOX_V2.3_Compact2L_MAP_MoE_FULL", [35000])),
                    (90.0, _prefix_cands("VOX_V2.3_Compact2L_MAP_MoE_FULL", [90000])),
                    (180.0, _prefix_cands("VOX_V2.3_Compact2L_MAP_MoE_FULL", [180000])),
                    (270.5, _prefix_cands("VOX_V2.3_Compact2L_MAP_MoE_FULL", [270528])),
                ],
            ),
            (
                "VOX-V2.3 Full Multi-View (+MAP +MoE)",
                "D-",
                "#2ca02c",
                [
                    (0.0, ["VOX_V2.3_FullMultiView_Aux_tr55"]),
                    (9.0, ["VOX_V2.3_FullMultiView_MAP_MoE_pool9000", "VOX_V2.3_FullMultiView_MAP_MoE_FULL_9000"]),
                    (35.0, _prefix_cands("VOX_V2.3_FullMultiView_MAP_MoE_FULL", [35000])),
                    (90.0, _prefix_cands("VOX_V2.3_FullMultiView_MAP_MoE_FULL", [90000])),
                    (180.0, _prefix_cands("VOX_V2.3_FullMultiView_MAP_MoE_FULL", [180000])),
                    (270.5, _prefix_cands("VOX_V2.3_FullMultiView_MAP_MoE_FULL", [270528])),
                ],
            ),
            (
                "VoxMoERouter [11-Expert + MistakeSupCon]",
                "P-",
                "#9467bd",
                [
                    (9.0, ["VOX_MoERouter_On_LDA_VOX_SupCon_pool9000", "VOX_MoERouter_On_LDA_VOX_SupCon_FULL_9000"]),
                    (25.0, _prefix_cands("VOX_MoERouter_On_LDA_VOX_SupCon_FULL", [25000])),
                    (35.0, _prefix_cands("VOX_MoERouter_On_LDA_VOX_SupCon_FULL", [35000])),
                    (90.0, _prefix_cands("VOX_MoERouter_On_LDA_VOX_SupCon_FULL", [90000])),
                    (180.0, _prefix_cands("VOX_MoERouter_On_LDA_VOX_SupCon_FULL", [180000])),
                    (270.5, _prefix_cands("VOX_MoERouter_On_LDA_VOX_SupCon_FULL", [270528])),
                ],
            ),
            (
                "VOX 270k + Transductive LAME-OT",
                "*-",
                "#ff7f0e",
                [
                    (270.5, _prefix_cands("VOX_Transductive_LAME_TopicRepulsion_FULL", [270528])),
                ],
            ),
        ]
        max_x = 9.0
        for lbl, sty, col, spec in series_spec:
            xs, ys = _pull_series(spec, split="test", metric="bal_acc")
            if xs:
                max_x = max(max_x, max(xs))
                ax.plot(xs, ys, sty, color=col, linewidth=2.3, markersize=7.2, label=f"{lbl} ({ys[-1]:.2f}%)")

        # Reference horizontal lines: Original 182k Qwen3-8B champion (57.16%) + 3-Backbone Fusion
        ax.axhline(57.16, color="#d62728", linestyle="-.", linewidth=1.6, alpha=0.85, label="Prior 182k Qwen3-8B Champion: 57.16%")
        if "best_cross_backbone" in xf:
            yv = 100.0 * xf["best_cross_backbone"]["test"]["bal_acc"]
            ax.axhline(yv, color="#17becf", linestyle=":", linewidth=2.0, label=f"3-Backbone Fusion (8B+4B+1.7B): {yv:.2f}%")

        ax.set_xlabel("Added Zero-Overlap Community Open Pool v23 Passages (x1,000)")
        ax.set_ylabel("Untouched Test 18-Model Balanced Accuracy (%)")
        ax.set_title("Official 55/25/20 Scaling Curve (Qwen3-4B Primary, Zero Overlap)")
        ax.set_xlim(-5, max_x + 12)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.6, loc="lower right")

        # Panel B: VoxMoERouter per-lab routing heatmap OR Val vs Test AUROC comparison
        ax2 = axes[1]
        diag = hc_latest.get("moe_routing_diagnostics", {})
        by_grp = diag.get("by_group", {})
        if by_grp:
            labs = sorted(by_grp.keys())
            exps = list(diag.get("global_mean_weights", {}).keys())
            mat = np.array([[by_grp[lb].get(ex, 0.0) for ex in exps] for lb in labs], dtype=np.float32)
            im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.45, float(mat.max()) + 0.03))
            ax2.set_xticks(np.arange(len(exps)))
            ax2.set_xticklabels([e.replace("_", "\n") for e in exps], fontsize=8.0)
            ax2.set_yticks(np.arange(len(labs)))
            ax2.set_yticklabels(labs, fontsize=9.0)
            for i in range(len(labs)):
                for j in range(len(exps)):
                    val = mat[i, j]
                    ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.25 else "black", fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Mean Router Gate Weight")
            n_tag = hc_latest.get("n_pool_used", 0)
            ax2.set_title(f"VoxMoERouter Per-Lab Routing (N_pool={n_tag:,}, Val=684)")
        else:
            for lbl, sty, col, spec in series_spec:
                xs, ys = _pull_series(spec, split="test", metric="auroc_ovr")
                if xs:
                    ax2.plot(xs, ys, sty, color=col, linewidth=2.3, markersize=7.5, label=lbl)
            ax2.set_xlabel("Added Zero-Overlap Open Pool v23 Passages (x1,000)")
            ax2.set_ylabel("Untouched Test 18-Model OvR AUROC (%)")
            ax2.set_title("Untouched Test AUROC Scaling (Qwen3-4B)")
            ax2.grid(alpha=0.3)
            ax2.legend(fontsize=8.5)

        plt.tight_layout()
        plt.savefig(os.path.join(res_dir, "fig1_pool_scaling_and_moe.png"))
        plt.close()

    # ── Figure 2: Compact Human-vs-LLM, Zero-Shot 18-LLM, Pangram Multi-Voice & 5-Domain LODO ──
    h_fix = p1c.get("human_vs_llm", {})
    h_aux = p1.get("exp2_human_vs_llm", {}).get("hc3_aux_ablation", {})
    h_pan = hc_pan_src.get("exp2_pangram_multivoice", {})
    lodo = h_fix.get("lodo_5domain_compact2L", {})

    if h_fix or h_pan:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=170)

        bars = []
        if "AllCombined_302D" in h_aux:
            bars.append(("HC3\nAux-302 Only", h_aux["AllCombined_302D"]["auroc"], h_aux["AllCombined_302D"]["tpr_at_1pct_fpr"]))
        if "Compact2L_FixedGuard_MoE" in h_fix:
            bars.append(("HC3\nCompact2L+Guard", h_fix["Compact2L_FixedGuard_MoE"]["hc3"]["auroc"], h_fix["Compact2L_FixedGuard_MoE"]["hc3"]["tpr_at_1pct_fpr"]))
        if "Compact2L_NoGuard_MoE" in h_fix:
            bars.append(("Zero-Shot 18LLM\nNoGuard", h_fix["Compact2L_NoGuard_MoE"]["zero_shot_18_frontier"]["auroc"], h_fix["Compact2L_NoGuard_MoE"]["zero_shot_18_frontier"]["tpr_at_1pct_fpr"]))
        if "Compact2L_FixedGuard_MoE" in h_fix:
            bars.append(("Zero-Shot 18LLM\nCompact2L+Guard", h_fix["Compact2L_FixedGuard_MoE"]["zero_shot_18_frontier"]["auroc"], h_fix["Compact2L_FixedGuard_MoE"]["zero_shot_18_frontier"]["tpr_at_1pct_fpr"]))
        if "FullVOX_FixedGuard_MoE" in h_fix:
            bars.append(("Zero-Shot 18LLM\nFullVOX+Guard", h_fix["FullVOX_FixedGuard_MoE"]["zero_shot_18_frontier"]["auroc"], h_fix["FullVOX_FixedGuard_MoE"]["zero_shot_18_frontier"]["tpr_at_1pct_fpr"]))
        if "unseen_qwen_moonshot_labs" in h_pan:
            bars.append(("Pangram->UNSEEN\nQwen+Moonshot", h_pan["unseen_qwen_moonshot_labs"]["auroc"], h_pan["unseen_qwen_moonshot_labs"]["tpr_at_1pct_fpr"]))
        elif "Compact2L_MoE" in h_pan:
            bars.append(("Pangram->UNSEEN\nQwen+Moonshot", h_pan["Compact2L_MoE"]["auroc"], h_pan["Compact2L_MoE"]["tpr_at_1pct_fpr"]))

        if bars:
            x = np.arange(len(bars))
            w = 0.36
            aucs = [100.0 * b[1] for b in bars]
            tprs = [100.0 * b[2] for b in bars]
            axes[0].bar(x - w / 2, aucs, w, label="AUROC (%)", color="#1f77b4")
            axes[0].bar(x + w / 2, tprs, w, label="TPR @ 1% FPR (%)", color="#2ca02c")
            for xi, a, t in zip(x, aucs, tprs):
                axes[0].text(xi - w / 2, a + 1.2, f"{a:.1f}", ha="center", va="bottom", fontsize=7.5)
                axes[0].text(xi + w / 2, t + 1.2, f"{t:.1f}", ha="center", va="bottom", fontsize=7.5)
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([b[0] for b in bars], fontsize=8.0)
            axes[0].set_ylim(0, 110)
            axes[0].set_ylabel("Score (%)")
            axes[0].set_title("Human-vs-LLM & Zero-Shot Unseen Frontier LLMs (Qwen3-4B)")
            axes[0].grid(axis="y", alpha=0.3)
            axes[0].legend(loc="lower left")

        if lodo:
            doms = sorted(lodo.keys())
            x = np.arange(len(doms))
            w = 0.36
            aucs = [100.0 * lodo[d]["auroc"] for d in doms]
            tprs = [100.0 * lodo[d]["tpr_at_1pct_fpr"] for d in doms]
            axes[1].bar(x - w / 2, aucs, w, label="AUROC (%)", color="#1f77b4")
            axes[1].bar(x + w / 2, tprs, w, label="TPR @ 1% FPR (%)", color="#ff7f0e")
            for xi, a, t in zip(x, aucs, tprs):
                axes[1].text(xi - w / 2, a + 1.0, f"{a:.1f}", ha="center", va="bottom", fontsize=8.0)
                axes[1].text(xi + w / 2, t + 1.0, f"{t:.1f}", ha="center", va="bottom", fontsize=8.0)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(doms, fontsize=9.0)
            axes[1].set_ylim(0, 110)
            axes[1].set_ylabel("Score (%)")
            axes[1].set_title(f"5-Domain LODO Human-vs-LLM (Mean AUROC={np.mean(aucs):.2f}%)")
            axes[1].grid(axis="y", alpha=0.3)
            axes[1].legend(loc="lower left")

        plt.tight_layout()
        plt.savefig(os.path.join(res_dir, "fig2_human_vs_llm_and_lodo.png"))
        plt.close()

    # ── Figure 3: 302-D Auxiliary Feature-Group Ablation (18-Model & HC3) ──
    aux18 = p1.get("exp1_aux_ablation_tr55", {})
    if aux18 and h_aux:
        grps = [
            ("NewtonPhysics_14D", "Newton\nPhysics (14D)"),
            ("LevyWaveletLastde_68D", "Levy+Wavelet\n+Lastde (68D)"),
            ("FixedBPE8RoleMarkov_84D", "BPE 8-Role\nMarkov (84D)"),
            ("LogEuclideanSPD_136D", "Log-Euclid\nSPD (136D)"),
            ("AllCombined_302D", "All Combined\n(302D)"),
        ]
        x = np.arange(len(grps))
        w = 0.36
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=170)

        m18_bal = [100.0 * aux18[k]["test"]["bal_acc"] for k, _ in grps if k in aux18]
        m18_auc = [100.0 * aux18[k]["test"]["auroc_ovr"] for k, _ in grps if k in aux18]
        axes[0].bar(x - w / 2, m18_bal, w, label="Test Bal Acc (%)", color="#1f77b4")
        axes[0].bar(x + w / 2, m18_auc, w, label="Test OvR AUROC (%)", color="#9467bd")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([lb for _, lb in grps], fontsize=8.5)
        axes[0].set_ylim(0, 90)
        axes[0].set_ylabel("Score (%)")
        axes[0].set_title("302-D Auxiliary Ablation: 18-Model Attribution (No Hidden States)")
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend()

        hc_auc = [100.0 * h_aux[k]["auroc"] for k, _ in grps if k in h_aux]
        hc_tpr = [100.0 * h_aux[k]["tpr_at_1pct_fpr"] for k, _ in grps if k in h_aux]
        axes[1].bar(x - w / 2, hc_auc, w, label="HC3 AUROC (%)", color="#1f77b4")
        axes[1].bar(x + w / 2, hc_tpr, w, label="HC3 TPR @ 1% FPR (%)", color="#2ca02c")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([lb for _, lb in grps], fontsize=8.5)
        axes[1].set_ylim(0, 110)
        axes[1].set_ylabel("Score (%)")
        axes[1].set_title("302-D Auxiliary Ablation: 5-Domain HC3 Human-vs-LLM")
        axes[1].grid(axis="y", alpha=0.3)
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(res_dir, "fig3_aux302_ablation.png"))
        plt.close()

    # ── Figure 4: Compact Observer Backbone Pareto Frontier (1.7B vs 4B vs 8B) ──
    pts = []
    if pa17:
        pts.append({
            "name": "Qwen3-1.7B-Base",
            "vram": float(pa17.get("peak_vram_gb", 3.5)),
            "m18_bal": 100.0 * pa17["m18_compact2L_tr55"]["test"]["bal_acc"],
            "m18_auc": 100.0 * pa17["m18_compact2L_tr55"]["test"]["auroc_ovr"],
            "zs_auc": 100.0 * pa17["zero_shot_18_frontier"]["auroc"],
            "lodo_auc": 100.0 * pa17["lodo_5dom_mean_auroc"],
        })
    if "VOX_V2.3_Compact2L_Aux_tr55" in exp0 and "Compact2L_FixedGuard_MoE" in h_fix:
        pts.append({
            "name": "Qwen3-4B-Base",
            "vram": 8.2,
            "m18_bal": 100.0 * exp0["VOX_V2.3_Compact2L_Aux_tr55"]["test"]["bal_acc"],
            "m18_auc": 100.0 * exp0["VOX_V2.3_Compact2L_Aux_tr55"]["test"]["auroc_ovr"],
            "zs_auc": 100.0 * h_fix["Compact2L_FixedGuard_MoE"]["zero_shot_18_frontier"]["auroc"],
            "lodo_auc": 100.0 * float(np.mean([v["auroc"] for v in lodo.values()])) if lodo else np.nan,
        })
    # Add Qwen3-8B tr55 verified benchmark (from hillclimb_iter4 / cross_backbone)
    pts.append({
        "name": "Qwen3-8B-Base",
        "vram": 16.0,
        "m18_bal": 42.83,
        "m18_auc": 91.71,
        "zs_auc": np.nan,
        "lodo_auc": np.nan,
    })

    if len(pts) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=170)
        vrams = [p["vram"] for p in pts]
        axes[0].plot(vrams, [p["m18_bal"] for p in pts], "s-", color="#1f77b4", linewidth=2.3, markersize=8.5, label="18-Model Test Bal Acc (tr55-only)")
        axes[0].set_xlabel("Observer Model Peak VRAM (GiB)")
        axes[0].set_ylabel("Untouched Test Bal Acc (%)")
        axes[0].set_title("18-Model Attribution vs Observer Size (tr55-only)")
        for p in pts:
            axes[0].annotate(f"{p['name']}\n({p['m18_bal']:.2f}%)", (p["vram"], p["m18_bal"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0)
        axes[0].grid(alpha=0.3)
        axes[0].set_ylim(min(p["m18_bal"] for p in pts) - 3.0, max(p["m18_bal"] for p in pts) + 3.5)

        hpts = [p for p in pts if not np.isnan(p["zs_auc"])]
        if hpts:
            hv = [p["vram"] for p in hpts]
            axes[1].plot(hv, [p["lodo_auc"] for p in hpts], "D-", color="#2ca02c", linewidth=2.3, markersize=8.5, label="5-Domain LODO Mean AUROC (%)")
            axes[1].plot(hv, [p["zs_auc"] for p in hpts], "o--", color="#ff7f0e", linewidth=2.3, markersize=8.5, label="Zero-Shot 18 Frontier LLMs AUROC (%)")
            for p in hpts:
                axes[1].annotate(p["name"], (p["vram"], p["zs_auc"]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.0)
            axes[1].set_xlabel("Observer Model Peak VRAM (GiB)")
            axes[1].set_ylabel("Human-vs-LLM AUROC (%)")
            axes[1].set_title("Compact Human-vs-LLM Pareto (1.7B vs 4B)")
            axes[1].set_ylim(80, 102)
            axes[1].grid(alpha=0.3)
            axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(res_dir, "fig4_compact_backbone_pareto.png"))
        plt.close()

    # ── Figure 5: ACL 2024 RAID Same-Prompt Paired Human-vs-LLM, Unseen Families, 8-Domain LODO & Adversarial Attacks ──
    if raid:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=170)
        rbars = []
        e1 = raid.get("exp1_clean_paired_multi_llm", {})
        e2 = raid.get("exp2_zero_shot_unseen_families_same_prompts", {})
        e4 = raid.get("exp4_adversarial_attacks", {})
        for lbl, d_m in (
            ("Clean Paired\n(11 LLMs)", e1.get("Compact2L_Guard", e1)),
            ("Zero-Shot Unseen\n{GPT4,Llama,Mistral}", e2.get("Compact2L_Guard", e2)),
            ("Adversarial\n(Clean-Trained)", e4.get("clean_trained_overall", {})),
            ("Adversarial\n(Hardened)", e4.get("adversarially_hardened_overall", {})),
        ):
            if isinstance(d_m, dict) and "auroc" in d_m:
                rbars.append((lbl, 100.0 * float(d_m["auroc"]), 100.0 * float(d_m.get("tpr_at_1pct_fpr", 0.0))))
        if rbars:
            x = np.arange(len(rbars))
            w = 0.36
            axes[0].bar(x - w / 2, [b[1] for b in rbars], w, label="AUROC (%)", color="#1f77b4")
            axes[0].bar(x + w / 2, [b[2] for b in rbars], w, label="TPR @ 1% FPR (%)", color="#2ca02c")
            for xi, (_, a, t) in enumerate(rbars):
                axes[0].text(xi - w / 2, a + 1.0, f"{a:.1f}", ha="center", va="bottom", fontsize=8.0)
                axes[0].text(xi + w / 2, t + 1.0, f"{t:.1f}", ha="center", va="bottom", fontsize=8.0)
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([b[0] for b in rbars], fontsize=8.2)
            axes[0].set_ylim(0, 110)
            axes[0].set_ylabel("Score (%)")
            axes[0].set_title("ACL 2024 RAID Human-vs-LLM (Same-Prompt `source_id` Disjoint)")
            axes[0].grid(axis="y", alpha=0.3)
            axes[0].legend(loc="lower left")

        lodo8 = raid.get("exp3_lodo_8domains", {})
        dom_dict = {k: v for k, v in lodo8.items() if isinstance(v, dict) and "auroc" in v}
        if dom_dict:
            doms = sorted(dom_dict.keys())
            x = np.arange(len(doms))
            w = 0.36
            aucs = [100.0 * float(dom_dict[d]["auroc"]) for d in doms]
            tprs = [100.0 * float(dom_dict[d].get("tpr_at_1pct_fpr", 0.0)) for d in doms]
            axes[1].bar(x - w / 2, aucs, w, label="AUROC (%)", color="#1f77b4")
            axes[1].bar(x + w / 2, tprs, w, label="TPR @ 1% FPR (%)", color="#ff7f0e")
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(doms, rotation=22, ha="right", fontsize=8.5)
            axes[1].set_ylim(0, 110)
            axes[1].set_ylabel("Score (%)")
            axes[1].set_title(f"RAID 8-Domain LODO Human-vs-LLM (Mean AUROC={np.mean(aucs):.2f}%)")
            axes[1].grid(axis="y", alpha=0.3)
            axes[1].legend(loc="lower left")

        plt.tight_layout()
        plt.savefig(os.path.join(res_dir, "fig5_raid_human_vs_llm.png"))
        plt.close()

    print(f"[plot_vox_v2_results] Saved diagnostic figures in {res_dir}")


if __name__ == "__main__":
    main()
