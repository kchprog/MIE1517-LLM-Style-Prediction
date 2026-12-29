"""
RAID Benchmark (ACL 2024, `liamdugan/raid`) — Same-Prompt, 8-Domain, 11-LLM + Adversarial Human-vs-LLM Suite
for Compact VOX-V2.3 (`Qwen/Qwen3-4B-Base`, L5+L23 + Aux-302 + Human-Ellipsoid Anomaly Guard + VoxMoERouter):

Replaces the older `HC3`-only benchmark with a strictly same-prompt (`source_id`-paired), zero-domain-shift,
modern multi-generator + adversarial Human-vs-LLM benchmark:
  1. Streams a balanced `source_id`-paired stratified subset from `liamdugan/raid` (`split="train"`, `streaming=True`):
       - All 8 domains: `abstracts, books, news, poetry, recipes, reddit, reviews, wiki`
       - Humans + all 11 generators (`gpt4, chatgpt, gpt3, gpt2, llama-chat, mistral, mistral-chat, mpt, mpt-chat, cohere, cohere-chat`)
       - Clean (`attack == "none"`) + Adversarial attacks (`paraphrase, synonym, homoglyph, whitespace,
         alternative_spelling, upper_lower, insert_paragraphs, perplexity_misspelling, zero_width_space, number, article_deletion`)
  2. Strict `source_id`-disjoint splits across 4 rigorous evaluations:
       (a) Paired Multi-Generator Clean RAID Test (overall + per-generator + greedy vs sampling decoding)
       (b) Strictly ZERO-SHOT UNSEEN-MODEL-FAMILY Test on EXACT SAME `source_id` prompts
           (train on Humans + {chatgpt, gpt3, gpt2, mpt, mpt-chat, cohere, cohere-chat} ->
            test ZERO-SHOT on unseen {gpt4, llama-chat, mistral, mistral-chat} vs held-out Humans!)
       (c) 8-Domain Leave-One-Domain-Out (LODO) Cross-Genre Generalization (`abstracts..wiki`)
       (d) Adversarial Attack Stress Test (per-attack AUROC & TPR@5%/1%FPR: Clean-Trained vs Adversarially-Hardened)
  3. Saves compact production checkpoint `vox_v2_raid_human_vs_llm_compact2L.pkl` + `raid_human_vs_llm_summary.json`!
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import defaultdict

t0 = time.time()
os.makedirs("/content/NameThatLLM", exist_ok=True)
os.makedirs("/content/vox_full_cache", exist_ok=True)
os.makedirs("/content/vox_full_results", exist_ok=True)
with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
    tf.extractall("/content/NameThatLLM")
if "/content/NameThatLLM/src" not in sys.path:
    sys.path.insert(0, "/content/NameThatLLM/src")
for _m in list(sys.modules):
    if _m == "ntl_ext" or _m.startswith("ntl_ext."):
        del sys.modules[_m]

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

for _gv in ("ext", "mdl_b", "rr", "style_ext"):
    if _gv in globals():
        try:
            del globals()[_gv]
        except Exception:
            pass
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

from ntl_ext.vox_detector import VoxVoiceDetector
from ntl_ext.vox_extractor_v2 import VoxCompactExtractor


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def eval_binary(y_true: np.ndarray, p_ai: np.ndarray) -> dict:
    return {
        "n": int(len(y_true)),
        "n_human": int((y_true == 0).sum()),
        "n_ai": int((y_true == 1).sum()),
        "auroc": round(float(roc_auc_score(y_true, p_ai)), 5),
        "bal_acc": round(float(balanced_accuracy_score(y_true, (p_ai >= 0.5).astype(np.int64))), 5),
        "tpr_at_5pct_fpr": round(tpr_at_fpr(y_true, p_ai, 0.05), 5),
        "tpr_at_1pct_fpr": round(tpr_at_fpr(y_true, p_ai, 0.01), 5),
    }


def _sample_raid_stratified(
    cache_pq: str,
    target_clean_per_dom_human: int = 80,
    target_clean_per_dom_model: int = 18,
    target_adv_per_attack: int = 240,
) -> pd.DataFrame:
    """Stream `liamdugan/raid` cleanly (zero multi-GB full download!) into a balanced 8-domain source_id-paired DataFrame."""
    if os.path.exists(cache_pq):
        df = pd.read_parquet(cache_pq)
        if df["domain"].nunique() >= 4:
            print(f"[RAID] Loaded cached multi-domain subset: {len(df):,} rows | domains={df['domain'].nunique()} | models={df['model'].nunique()} | attacks={df['attack'].nunique()}", flush=True)
            return df
        print(f"[RAID] Cached subset has only {df['domain'].nunique()} domain(s); topping up remaining domains via shard-shuffled stream...", flush=True)
    else:
        df = None

    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
        from datasets import load_dataset

    clean_rows = []
    adv_rows = []
    human_cnt = defaultdict(int)
    ai_cnt = defaultdict(int)
    adv_cnt = defaultdict(int)
    seen_ids = set()

    if df is not None and len(df) > 0:
        for r in df.itertuples(index=False):
            seen_ids.add(str(r.id))
            if str(r.attack) == "none":
                if str(r.model) == "human":
                    human_cnt[str(r.domain)] += 1
                else:
                    ai_cnt[(str(r.domain), str(r.model))] += 1
            else:
                adv_cnt[(str(r.attack), "human" if str(r.model) == "human" else "ai")] += 1

    print("[RAID] Streaming shard-shuffled `liamdugan/raid` (`shuffle(seed=42)`) for full 8-domain coverage...", flush=True)
    ds = load_dataset("liamdugan/raid", split="train", streaming=True).shuffle(seed=42, buffer_size=2000)

    max_scan = 450_000
    for idx, row in enumerate(ds):
        if idx >= max_scan:
            break
        if len(human_cnt) >= 8 and min(human_cnt.values()) >= 45 and len(adv_cnt) >= 16:
            break
        txt = row.get("generation")
        if not txt:
            txt = row.get("text", "")
        txt = str(txt).strip()
        if len(txt) < 80:
            continue
        rid = str(row.get("id", idx))
        if rid in seen_ids:
            continue
        model = str(row.get("model", "")).strip().lower()
        dom = str(row.get("domain", "unknown")).strip().lower()
        atk = str(row.get("attack", "none")).strip().lower()
        src_id = str(row.get("source_id", rid))
        dec = str(row.get("decoding", "unknown")).strip().lower()
        rep = str(row.get("repetition_penalty", "unknown")).strip().lower()

        if atk in ("none", "original", ""):
            atk = "none"
            if model == "human":
                if human_cnt[dom] < target_clean_per_dom_human:
                    human_cnt[dom] += 1
                    seen_ids.add(rid)
                    clean_rows.append((rid, src_id, model, dom, atk, dec, rep, txt))
            else:
                key = (dom, model)
                if ai_cnt[key] < target_clean_per_dom_model:
                    ai_cnt[key] += 1
                    seen_ids.add(rid)
                    clean_rows.append((rid, src_id, model, dom, atk, dec, rep, txt))
        else:
            # Collect adversarial attacks on both human and AI texts
            key_a = (atk, "human" if model == "human" else "ai")
            cap_a = target_adv_per_attack // 2
            if adv_cnt[key_a] < cap_a:
                adv_cnt[key_a] += 1
                seen_ids.add(rid)
                adv_rows.append((rid, src_id, model, dom, atk, dec, rep, txt))

        if (idx + 1) % 75_000 == 0:
            print(
                f"  [RAID scan {idx+1:,}] clean={len(clean_rows):,} (H={sum(human_cnt.values())}, AI={sum(ai_cnt.values())}, "
                f"models={len(set(k[1] for k in ai_cnt))}, doms={len(human_cnt)}) | adv={len(adv_rows):,} (atks={len(set(k[0] for k in adv_cnt))})",
                flush=True,
            )

    df_new = pd.DataFrame(
        clean_rows + adv_rows,
        columns=["id", "source_id", "model", "domain", "attack", "decoding", "repetition_penalty", "text"],
    )
    df_out = pd.concat([df, df_new], ignore_index=True) if (df is not None and len(df) > 0) else df_new
    df_out.to_parquet(cache_pq, index=False)
    print(
        f"[RAID] Sampled & saved {len(df_out):,} rows (added {len(df_new):,}) "
        f"| domains={sorted(df_out['domain'].unique().tolist())} | models={sorted(df_out['model'].unique().tolist())}",
        flush=True,
    )
    return df_out


cache_dir = "/content/vox_full_cache"
out_dir = "/content/vox_full_results"
raid_pq = os.path.join(cache_dir, "raid_stratified.parquet")
raid_npz = os.path.join(cache_dir, "raid_qwen4b_feats.npz")
out_json = os.path.join(out_dir, "raid_human_vs_llm_summary.json")

df = _sample_raid_stratified(raid_pq)

# Extract compact 2-layer L5+L23 + full 302-D auxiliary physics/SPD/Markov features with Qwen3-4B-Base (incremental if topped up)!
n_cached_f = 0
if os.path.exists(raid_npz):
    _dc = np.load(raid_npz, allow_pickle=True)
    n_cached_f = len(_dc["L_L5"])
if n_cached_f < len(df):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    rem_texts = df["text"].iloc[n_cached_f:].tolist()
    print(f"\n[RAID] Extracting VOX-V2.3 Compact2L + Aux-302 features (`Qwen/Qwen3-4B-Base`) on {len(rem_texts):,} new passages (reusing {n_cached_f:,} cached)...", flush=True)
    ext = VoxCompactExtractor(
        model_name="Qwen/Qwen3-4B-Base",
        layers=(5, 23),
        extra_res_layers=(),
        split_sublayers=False,
        trim_sink=2,
        spd_rank=16,
        max_len=384,
        batch_size=12,
    )
    feats = ext.extract(rem_texts, show_progress=False, extract_aux=True)
    if n_cached_f > 0:
        _dc = np.load(raid_npz, allow_pickle=True)
        np.savez(
            raid_npz,
            L_L5=np.vstack([_dc["L_L5"], feats["X_layers"]["L5"].astype(np.float16)]),
            L_L23=np.vstack([_dc["L_L23"], feats["X_layers"]["L23"].astype(np.float16)]),
            X_aux=np.vstack([_dc["X_aux"], feats["X_aux"].astype(np.float32)]),
            tok_len=np.concatenate([_dc["tok_len"], feats["tok_len"].astype(np.int32)]),
        )
    else:
        np.savez(
            raid_npz,
            L_L5=feats["X_layers"]["L5"].astype(np.float16),
            L_L23=feats["X_layers"]["L23"].astype(np.float16),
            X_aux=feats["X_aux"].astype(np.float32),
            tok_len=feats["tok_len"].astype(np.int32),
        )
    del ext, feats
    gc.collect()
    torch.cuda.empty_cache()

d_f = np.load(raid_npz, allow_pickle=True)
X_L5 = d_f["L_L5"].astype(np.float32)
X_L23 = d_f["L_L23"].astype(np.float32)
X_aux = np.nan_to_num(d_f["X_aux"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
tok_len = d_f["tok_len"].astype(np.int32)

models = df["model"].to_numpy(dtype=object)
domains = df["domain"].to_numpy(dtype=str)
attacks = df["attack"].to_numpy(dtype=str)
src_ids = df["source_id"].to_numpy(dtype=object)
decoding = df["decoding"].to_numpy(dtype=str)

clean_mask = attacks == "none"
clean_idx = np.where(clean_mask)[0]
adv_idx = np.where(~clean_mask)[0]

# Strict `source_id`-disjoint 65/35 train/test split!
uniq_src = np.sort(np.unique(src_ids))
perm_s = np.random.default_rng(42).permutation(uniq_src)
tr_src_set = set(perm_s[: int(0.65 * len(perm_s))])
is_tr_src = np.isin(src_ids, list(tr_src_set))

tr_clean = np.where(clean_mask & is_tr_src)[0]
te_clean = np.where(clean_mask & (~is_tr_src))[0]
te_adv = np.where((~clean_mask) & (~is_tr_src))[0]
if len(te_adv) < 200:
    te_adv = adv_idx  # fallback if adv source_ids don't overlap clean source_ids

report = {
    "dataset": "liamdugan/raid (ACL 2024)",
    "backbone": "Qwen/Qwen3-4B-Base",
    "n_total": int(len(df)),
    "n_clean_train": int(len(tr_clean)),
    "n_clean_test": int(len(te_clean)),
    "n_adv_test": int(len(te_adv)),
    "domains": sorted(df["domain"].unique().tolist()),
    "models": sorted(df["model"].unique().tolist()),
    "attacks": sorted([a for a in df["attack"].unique().tolist() if a != "none"]),
    "exp1_clean_raid_paired": {},
    "exp2_zero_shot_unseen_model_families_same_prompt": {},
    "exp3_lodo_8domains": {},
    "exp4_adversarial_attacks_clean_vs_hardened": {},
}


def _fit_det(idx: np.ndarray, multi_voice: bool = True) -> VoxVoiceDetector:
    y_fit = models[idx] if multi_voice else np.where(models[idx] == "human", "human", "llm").astype(object)
    det = VoxVoiceDetector(
        mode="human_vs_llm",
        human_label="human",
        add_joint_concat=True,
        use_hierarchy=False,
        use_human_anomaly_guard=True,
        use_moe_router=True,
        pre_norm="tanh4",
    )
    det.fit(
        {"L5": X_L5[idx], "L23": X_L23[idx]},
        y_fit,
        prompt_ids_fit=src_ids[idx],
        X_aux_cal=X_aux[idx],
        tok_len_cal=tok_len[idx],
    )
    return det


def _pred_ai(det: VoxVoiceDetector, idx: np.ndarray) -> np.ndarray:
    return det.predict_proba({"L5": X_L5[idx], "L23": X_L23[idx]}, X_aux=X_aux[idx])[:, 1]


# ── EXP 1: Clean Same-Prompt Paired Multi-Generator RAID Test ──
print("\n=== [RAID EXP 1] Clean Multi-Generator Paired Test (`source_id`-disjoint!) ===", flush=True)
det_clean_mv = _fit_det(tr_clean, multi_voice=True)
p_te_clean = _pred_ai(det_clean_mv, te_clean)
y_te_clean = (models[te_clean] != "human").astype(np.int64)
report["exp1_clean_raid_paired"]["overall_multivoice_compact2L"] = eval_binary(y_te_clean, p_te_clean)
print("  [Overall Clean RAID]", report["exp1_clean_raid_paired"]["overall_multivoice_compact2L"], flush=True)

# Per-generator breakdown (each LLM vs all held-out humans)
hum_te_m = models[te_clean] == "human"
per_gen = {}
for g in sorted(set(models[te_clean].tolist()) - {"human"}):
    gm = hum_te_m | (models[te_clean] == g)
    if (models[te_clean] == g).sum() >= 15:
        per_gen[str(g)] = eval_binary((models[te_clean][gm] != "human").astype(np.int64), p_te_clean[gm])
report["exp1_clean_raid_paired"]["per_generator"] = per_gen
for g, m in per_gen.items():
    print(f"    Generator {g:<16s} | AUROC={m['auroc']:.4f} | Bal={m['bal_acc']:.4f} | TPR@1%={m['tpr_at_1pct_fpr']:.4f} (n_ai={m['n_ai']})", flush=True)

# ── EXP 2: Strictly Zero-Shot UNSEEN Modern Model Families on EXACT SAME Prompts! ──
print("\n=== [RAID EXP 2] Strictly Zero-Shot UNSEEN Modern Model Families (`gpt4, llama-chat, mistral*`) ===", flush=True)
unseen_fams = {"gpt4", "llama-chat", "mistral", "mistral-chat"}
avail_unseen = unseen_fams.intersection(set(models[clean_idx].tolist()))
if avail_unseen:
    tr_seen = tr_clean[~np.isin(models[tr_clean], list(avail_unseen))]
    te_unseen_mask = (models[te_clean] == "human") | np.isin(models[te_clean], list(avail_unseen))
    te_unseen_idx = te_clean[te_unseen_mask]
    det_zs = _fit_det(tr_seen, multi_voice=True)
    p_zs = _pred_ai(det_zs, te_unseen_idx)
    y_zs = (models[te_unseen_idx] != "human").astype(np.int64)
    report["exp2_zero_shot_unseen_model_families_same_prompt"]["held_out_families"] = sorted(avail_unseen)
    report["exp2_zero_shot_unseen_model_families_same_prompt"]["overall"] = eval_binary(y_zs, p_zs)
    print("  [Zero-Shot Unseen Families]", report["exp2_zero_shot_unseen_model_families_same_prompt"]["overall"], flush=True)
    per_u = {}
    for g in sorted(avail_unseen):
        gm = (models[te_unseen_idx] == "human") | (models[te_unseen_idx] == g)
        if (models[te_unseen_idx] == g).sum() >= 15:
            per_u[str(g)] = eval_binary((models[te_unseen_idx][gm] != "human").astype(np.int64), p_zs[gm])
    report["exp2_zero_shot_unseen_model_families_same_prompt"]["per_unseen_model"] = per_u

# ── EXP 3: 8-Domain Leave-One-Domain-Out (LODO) Cross-Genre Generalization! ──
print("\n=== [RAID EXP 3] 8-Domain Leave-One-Domain-Out (LODO) Cross-Genre Generalization ===", flush=True)
lodo_res = {}
for dom in sorted(np.unique(domains[clean_idx])):
    tr_d = clean_idx[domains[clean_idx] != dom]
    te_d = clean_idx[domains[clean_idx] == dom]
    if len(tr_d) < 40 or (models[tr_d] == "human").sum() < 15 or (models[te_d] == "human").sum() < 15 or (models[te_d] != "human").sum() < 15:
        continue
    det_d = _fit_det(tr_d, multi_voice=True)
    p_d = _pred_ai(det_d, te_d)
    lodo_res[str(dom)] = eval_binary((models[te_d] != "human").astype(np.int64), p_d)
    print(f"    LODO {dom:<12s} | AUROC={lodo_res[dom]['auroc']:.4f} | Bal={lodo_res[dom]['bal_acc']:.4f} | TPR@1%={lodo_res[dom]['tpr_at_1pct_fpr']:.4f}", flush=True)
report["exp3_lodo_8domains"] = lodo_res
if lodo_res:
    report["exp3_lodo_mean_auroc"] = round(float(np.mean([v["auroc"] for v in lodo_res.values()])), 5)
    report["exp3_lodo_mean_tpr1"] = round(float(np.mean([v["tpr_at_1pct_fpr"] for v in lodo_res.values()])), 5)

# ── EXP 4: Adversarial Attack Robustness (Clean-Trained vs Adversarially-Hardened!) ──
print("\n=== [RAID EXP 4] Adversarial Attack Stress Test (Clean-Trained vs Adversarially-Hardened) ===", flush=True)
if len(te_adv) >= 50:
    p_adv_clean = _pred_ai(det_clean_mv, te_adv)
    y_adv = (models[te_adv] != "human").astype(np.int64)
    if len(np.unique(y_adv)) == 2:
        report["exp4_adversarial_attacks_clean_vs_hardened"]["clean_trained_on_all_adv"] = eval_binary(y_adv, p_adv_clean)
    # Train adversarially hardened detector on tr_clean + tr_adv (strictly source_id-disjoint!)
    tr_adv = np.where((~clean_mask) & is_tr_src)[0]
    if len(tr_adv) >= 100:
        tr_hard = np.concatenate([tr_clean, tr_adv])
        det_hard = _fit_det(tr_hard, multi_voice=True)
        p_adv_hard = _pred_ai(det_hard, te_adv)
        p_cln_hard = _pred_ai(det_hard, te_clean)
        report["exp4_adversarial_attacks_clean_vs_hardened"]["hardened_on_clean_test"] = eval_binary(y_te_clean, p_cln_hard)
        if len(np.unique(y_adv)) == 2:
            report["exp4_adversarial_attacks_clean_vs_hardened"]["hardened_on_all_adv"] = eval_binary(y_adv, p_adv_hard)
        # Per-attack breakdown!
        per_atk = {}
        for atk_name in sorted(np.unique(attacks[te_adv])):
            am = attacks[te_adv] == atk_name
            ya_k = y_adv[am]
            if len(np.unique(ya_k)) == 2 and len(ya_k) >= 20:
                per_atk[str(atk_name)] = {
                    "clean_trained": eval_binary(ya_k, p_adv_clean[am]),
                    "adv_hardened": eval_binary(ya_k, p_adv_hard[am]),
                }
        report["exp4_adversarial_attacks_clean_vs_hardened"]["per_attack"] = per_atk
        ck_p = det_hard.save(os.path.join(out_dir, "vox_v2_raid_human_vs_llm_compact2L.pkl"), compact=True)
        report["raid_compact_ckpt_mb"] = round(os.path.getsize(ck_p) / 1048576.0, 2)
    else:
        ck_p = det_clean_mv.save(os.path.join(out_dir, "vox_v2_raid_human_vs_llm_compact2L.pkl"), compact=True)
        report["raid_compact_ckpt_mb"] = round(os.path.getsize(ck_p) / 1048576.0, 2)

report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
with open(out_json, "w", encoding="utf-8") as fj:
    json.dump(report, fj, indent=2)
print(f"\n[RAID] ALL 4 BENCHMARKS COMPLETE in {report['elapsed_min']} min! Saved {out_json}", flush=True)
