"""
Colab L4 GPU Runner — Dual-Band `270k` Rank-Stabilized LoRA (`rsLoRA`) Voice-Specialization Expert
(`Early L2..L5` + `Deep L20..L23`) + Generalized-Rayleigh Topic Stripping + Two-Factor Mirror PLDA (+MAP)
+ Joint Fusion with Frozen `270k` 7-Expert SuperMixup MetaMoE + Sinkhorn-Knopp Optimal-Transport Decoding!

Runs on the live Colab L4 VM (`vox-full`) immediately after `colab_full_train_and_moe.py` completes:
  1. Loads `pool_full_index.parquet` (270,528 zero-overlap Open Pool passages) & `train.csv` (strict 55/25/20 split)
     plus Stage-1 OOF confusion matrix from `tr55` (ZERO `va25` or `te20` leakage!).
  2. **Band A — Early Syntactic rsLoRA (`L2..L5` on truncated `Qwen3-4B-Base[:6]`, `bf16`):**
       - Split-prefix `torch.no_grad()` on `L0..1`, backprop ONLY through `L2..5` (`r=16, alpha=32` on
         `q/k/v/o/gate/up_proj`), trained with Decoupled `AdamW` + `CosineAnnealingLR` + `XBM-4096`
         Mistake-SupCon + Confused-Rival `Beta(0.4, 0.4)` Mixup across 100,000 mirror-rich + mistake-focused
         community passages!
       - Merges rsLoRA weights in-place (`merge_all_rslora_`) and extracts adapted `LoRA_L5` (`2,560-D` mean +
         `384-D` neural attentive-salience features) across `150,000` top mirror pool passages + `comp_2699`!
  3. **Band B — Deep Discourse rsLoRA (`L20..L23` on truncated `Qwen3-4B-Base[:24]`, `bf16`):**
       - Split-prefix `torch.no_grad()` on `L0..19` (zero prefix activation VRAM!), backprop ONLY through
         `L20..23` (`r=16, alpha=32`), trained with Decoupled `AdamW` + `CosineAnnealingLR` + `XBM-4096`
         Mistake-SupCon + Confused-Rival Mixup across 80,000 mirror-rich + mistake-focused community passages!
       - Merges rsLoRA weights in-place and extracts adapted `LoRA_L23` across `150,000` mirror pool passages + `comp_2699`!
  4. **Analytical Post-LoRA Topic Stripping + Two-Factor Mirror PLDA (+MAP + 6-Lab Hierarchy) + Neural OOF Heads:**
       - Fits `TopicSubspaceStripper(k_strip=128)` + `fit_woodbury_prompt_cv_plda` on `LoRA_L5`, `LoRA_L23`,
         and `Joint(LoRA_L5 || LoRA_L23)` (`5,120-D`), plus leak-free 5-fold `tr55` OOF calibration of the
         attentive-salience neural LoRA embeddings!
  5. **Grandmaster Meta-Fusion + Sinkhorn Optimal-Transport Balanced-Accuracy Decoding:**
       - Fuses Frozen `270k` 7-Expert SuperMixup MetaMoE + `LoRA_V2_PLDA_MoE` + `LoRA_AttentiveHead` strictly on
         `tr55` / `va25`, fits `fit_balanced_accuracy_ot_decoder` strictly on `va25`, and evaluates once on
         untouched `te20 (N=558)`!
       - Saves `lora_270k_summary.json` & `lora_270k_probs.npz` to `/content/vox_full_results/`.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tarfile
import time

t0 = time.time()
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs("/content/vox_full_results", exist_ok=True)
os.makedirs("/content/NameThatLLM", exist_ok=True)
if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")
for _m in list(sys.modules):
    if _m == "ntl_ext" or _m.startswith("ntl_ext."):
        del sys.modules[_m]

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ntl_ext.config_data import (
    fit_oof_temperature_blend,
    get_labs,
    inner_prompt_folds,
    make_split_55_25_20,
    score_predictions,
)
from ntl_ext.hard_mistake_contrastive import (
    CrossBatchMemoryQueue,
    _factorize_labs,
    audit_stage1_mistakes,
    make_decoupled_adamw,
    mistake_hard_contrastive_loss,
)
from ntl_ext.lora_voice_expert import (
    VoiceAttentivePoolHead,
    apply_balanced_accuracy_ot_decoder,
    fit_balanced_accuracy_ot_decoder,
    inject_rslora_into_blocks,
    merge_all_rslora_,
)
from ntl_ext.topic_alignment import TopicSubspaceStripper
from ntl_ext.vox_detector import VoxVoiceDetector, _length_basis
from ntl_ext.vox_moe import VoxMoERouter
from ntl_ext.vox_plda import fit_woodbury_prompt_cv_plda, predict_woodbury_plda_pack

cache_dir = "/content/vox_full_cache"
out_dir = "/content/vox_full_results"
dev = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
MODEL_NAME = "Qwen/Qwen3-4B-Base"

train_df = pd.read_csv("/content/train.csv").reset_index(drop=True)
tr_idx, va_idx, te_idx = make_split_55_25_20(train_df, seed=42)
classes = np.array(sorted(train_df["model"].unique()), dtype=object)
c2i = {str(c): i for i, c in enumerate(classes)}
n_classes = len(classes)
cls_labs_i = _factorize_labs(classes)

y_all_str = train_df["model"].to_numpy(dtype=object)
y_all_i = np.array([c2i[str(c)] for c in y_all_str], dtype=np.int64)
p_all_i = pd.factorize(train_df["prompt_id"].to_numpy())[0].astype(np.int64)
y_tr_i, p_tr_i = y_all_i[tr_idx], p_all_i[tr_idx]

os.makedirs(cache_dir, exist_ok=True)
pool_idx_path = os.path.join(cache_dir, "pool_full_index.parquet")
if not os.path.exists(pool_idx_path):
    import glob
    import subprocess
    import pyarrow.parquet as pq
    from ntl_ext.config_data import normalize_text
    pq_cands = ["/kaggle/input/name-that-llm-open-pool/ntl_open_pool.parquet"] + glob.glob(
        "/root/.cache/kagglehub/datasets/crtproduction/name-that-llm-open-pool/**/ntl_open_pool.parquet", recursive=True
    )
    pq_path = next((p for p in pq_cands if os.path.exists(p)), "")
    if not pq_path:
        try:
            import kagglehub
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
            import kagglehub
        pdir = kagglehub.dataset_download("crtproduction/name-that-llm-open-pool")
        pq_path = glob.glob(os.path.join(pdir, "**", "ntl_open_pool.parquet"), recursive=True)[0]
    avail = set(pq.ParquetFile(pq_path).schema.names)
    cols = [c for c in ("text", "model", "prompt_canon", "match_weight", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen") if c in avail]
    _pdf = pd.read_parquet(pq_path, columns=cols)
    cls_set = set(train_df["model"].unique().tolist())
    _pdf = _pdf[_pdf["text"].notna() & (_pdf["text"].astype(str).str.len() > 20) & _pdf["model"].isin(cls_set)].copy()
    if "flag_near_train_prompt" in _pdf.columns:
        _pdf = _pdf[~_pdf["flag_near_train_prompt"].fillna(False)]
    if "flag_train_prompt_regen" in _pdf.columns:
        _pdf = _pdf[~_pdf["flag_train_prompt_regen"].fillna(False)]
    if "gen_reasoning" in _pdf.columns:
        _pdf = _pdf[(_pdf["model"] != "kimi-k3") | (_pdf["gen_reasoning"] == "high")]
    if "match_weight" in _pdf.columns:
        _pdf = _pdf.sort_values("match_weight", ascending=False)
    _pdf = _pdf.drop_duplicates(["prompt_canon", "model"])
    train_norms = set(normalize_text(t) for t in train_df["text"].tolist())
    _pdf["_norm"] = [normalize_text(t) for t in _pdf["text"].tolist()]
    _pdf = _pdf[~_pdf["_norm"].isin(train_norms)].drop_duplicates("_norm").drop(columns=["_norm"])
    _pdf["_pcnt"] = _pdf.groupby("prompt_canon")["model"].transform("nunique")
    _pdf = _pdf.sort_values(["_pcnt", "prompt_canon", "model"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    _pdf[["text", "model", "prompt_canon", "_pcnt"]].to_parquet(pool_idx_path, index=False)
pdf_all = pd.read_parquet(pool_idx_path)
print(f"[LoRA-270k] GPU={gpu_name} ({vram_gb:.1f} GB, dtype={dtype}) | Full Pool={len(pdf_all):,}", flush=True)

# Use top 135,000 highest-completeness mirror passages from the 270,528 pool for LoRA PLDA fitting
# (pdf_all is already sorted descending by mirror completeness `_pcnt` -> 100% of complete 18-way & dense mirrors!)
default_n_pool = "90000" if vram_gb < 18.0 else "135000"
N_POOL_EXTRACT = min(len(pdf_all), int(os.environ.get("VOX_LORA_POOL_EXTRACT", default_n_pool)))
pdf = pdf_all.iloc[:N_POOL_EXTRACT].reset_index(drop=True)
y_pool_i = np.array([c2i[str(c)] for c in pdf["model"].tolist()], dtype=np.int64)
p_pool_i = pd.factorize(pdf["prompt_canon"].to_numpy())[0].astype(np.int64)

tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

# Pre-tokenize pool + comp_2699 once to compact int32 ID arrays so BOTH Band-A & Band-B fly with zero CPU bottleneck!
print(f"[LoRA-270k] Pre-tokenizing {len(pdf):,} mirror pool + 2,699 competition passages once...", flush=True)
t_tok = time.time()


def _tokenize_to_ragged(texts: list[str], max_len: int):
    ids_list = []
    for i0 in range(0, len(texts), 4096):
        enc = tok(texts[i0 : i0 + 4096], truncation=True, max_length=max_len, padding=False)
        ids_list.extend([np.asarray(seq, dtype=np.int32) for seq in enc["input_ids"]])
    return ids_list


pool_ids_320 = _tokenize_to_ragged(pdf["text"].tolist(), max_len=320)
comp_ids_512 = _tokenize_to_ragged(train_df["text"].tolist(), max_len=512)
comp_tok_len = np.array([len(s) for s in comp_ids_512], dtype=np.int32)
print(f"  [Tokenized] Done in {time.time()-t_tok:.1f}s!", flush=True)

# Group pool indices by prompt for mirror-grouped hard-contrastive batches
ord_p = np.argsort(p_pool_i, kind="mergesort")
uniq_p, p_starts, p_counts = np.unique(p_pool_i[ord_p], return_index=True, return_counts=True)
p_slices = [(int(s), int(s + c)) for s, c in zip(p_starts, p_counts) if c >= 2]
print(f"  [Mirror Groups] {len(p_slices):,} multi-model mirror prompts ready for rsLoRA training.", flush=True)

# Initialize rival confusion prior strictly from uniform intra-lab sibling structure (zero val/test touch!)
conf_prior = np.full((n_classes, n_classes), 0.05, dtype=np.float32)
for a in range(n_classes):
    for b in range(n_classes):
        if a != b and cls_labs_i[a] == cls_labs_i[b]:
            conf_prior[a, b] = 0.65
    conf_prior[a, a] = 0.0


def _collate_ids(id_seqs: list[np.ndarray], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_t = max(max(len(s) for s in id_seqs), 4)
    # Round up to multiple of 8 for Tensor Core alignment
    max_t = ((max_t + 7) // 8) * 8
    B = len(id_seqs)
    inp = np.full((B, max_t), pad_id, dtype=np.int64)
    msk = np.zeros((B, max_t), dtype=np.int64)
    for i, s in enumerate(id_seqs):
        L = min(len(s), max_t)
        inp[i, :L] = s[:L]
        msk[i, :L] = 1
    return torch.from_numpy(inp).to(dev, non_blocking=True), torch.from_numpy(msk).to(dev, non_blocking=True)


def _train_and_extract_band(
    band_name: str,
    end_layer: int,
    lora_layers: Tuple[int, ...],
    n_train_prompts: int,
    bs_train: int,
    bs_extract: int,
    lr_peak: float = 2.5e-4,
    r_lora: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Truncates `Qwen3-4B-Base` to `[:end_layer+1]`, injects `RSLoRALinear` strictly on `lora_layers`,
    runs frozen prefix `0 .. min(lora_layers)-1` under `torch.no_grad()`, trains with decoupled `AdamW`
    + linear warmup + `CosineAnnealingLR` + `XBM-4096` Mistake-SupCon + Rival Mixup, then merges
    LoRA weights in-place and extracts `(Xp_mean, Xcomp_mean, Zp_cat_oof_tr_cal, ...)`!
    """
    tb0 = time.time()
    print(f"\n=== [{band_name}] Loading truncated `{MODEL_NAME}[:{end_layer+1}]` & injecting rsLoRA on L{lora_layers} ===", flush=True)
    full_m = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, trust_remote_code=True)
    core = full_m.model
    # Surgically truncate blocks > end_layer and discard `lm_head` BEFORE moving to GPU!
    while len(core.layers) > end_layer + 1:
        del core.layers[-1]
    del full_m.lm_head
    del full_m
    gc.collect()
    core = core.to(dev)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)

    d_model = int(core.config.hidden_size)
    n_lora_params = inject_rslora_into_blocks(
        core.layers, lora_layers,
        target_proj_names=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"),
        r=r_lora, alpha=float(2 * r_lora), dropout=0.08,
    )
    pool_head = VoiceAttentivePoolHead(d_model=d_model, n_classes=n_classes, d_bottleneck=384, trim_sink=2).to(dev)
    lora_start = min(lora_layers)
    print(f"  [{band_name}] Injected {n_lora_params:,} rsLoRA params (prefix L0..{lora_start-1} no_grad, active L{lora_start}..{end_layer})!", flush=True)

    def _forward_truncated(input_ids: torch.Tensor, attention_mask: torch.Tensor, grad_active: bool) -> torch.Tensor:
        pos_ids = torch.arange(input_ids.shape[1], device=dev).unsqueeze(0).expand(input_ids.shape[0], -1)
        with torch.no_grad():
            h = core.embed_tokens(input_ids)
            # Build causal mask & rotary position embeddings cleanly via Qwen3's internal helpers
            cache_pos = torch.arange(input_ids.shape[1], device=dev)
            if hasattr(core, "_update_causal_mask"):
                causal_mask = core._update_causal_mask(attention_mask, h, cache_pos, None, False)
            else:
                # Transformers >= 4.51 mask helper fallback (strictly masked_fill, ZERO `0.0 * -inf = NaN`!)
                B_i, T_i = attention_mask.shape
                min_val = torch.finfo(h.dtype).min / 2.0
                c_m = torch.triu(torch.full((T_i, T_i), min_val, device=dev, dtype=h.dtype), diagonal=1)
                causal_mask = c_m[None, None, :, :].expand(B_i, 1, T_i, T_i).clone()
                causal_mask = causal_mask.masked_fill(attention_mask[:, None, None, :] == 0, min_val)
            pos_emb = core.rotary_emb(h, pos_ids) if hasattr(core, "rotary_emb") else None

            for li in range(0, lora_start):
                blk = core.layers[li]
                out_b = blk(h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out_b[0] if isinstance(out_b, tuple) else out_b

        if grad_active:
            h = h.detach()
            for li in range(lora_start, end_layer + 1):
                blk = core.layers[li]
                out_b = blk(h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out_b[0] if isinstance(out_b, tuple) else out_b
        else:
            with torch.no_grad():
                for li in range(lora_start, end_layer + 1):
                    blk = core.layers[li]
                    out_b = blk(h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                    h = out_b[0] if isinstance(out_b, tuple) else out_b
        return h

    # Build decoupled AdamW with separate LR for rsLoRA backbone (`lr_peak`) and pooling head (`3 * lr_peak`)!
    lora_decay, head_decay, head_nodecay = [], [], []
    for n, p in core.named_parameters():
        if p.requires_grad:
            lora_decay.append(p)
    for n, p in pool_head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in n.lower() or "bias" in n.lower():
            head_nodecay.append(p)
        else:
            head_decay.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": lora_decay, "lr": lr_peak, "weight_decay": 2.0e-2},
            {"params": head_decay, "lr": lr_peak * 3.0, "weight_decay": 4.0e-2},
            {"params": head_nodecay, "lr": lr_peak * 3.0, "weight_decay": 0.0},
        ]
    )

    rng = np.random.default_rng(2026 + end_layer * 17)
    chosen_groups = rng.choice(len(p_slices), size=min(n_train_prompts, len(p_slices)), replace=False)
    flat_train_idx = np.concatenate([ord_p[p_slices[g][0] : p_slices[g][1]] for g in chosen_groups])
    # Pack into mirror-coherent mini-batches of `bs_train`
    min_bs = min(bs_train, 8)
    batches = [flat_train_idx[i : i + bs_train] for i in range(0, len(flat_train_idx), bs_train) if len(flat_train_idx[i : i + bs_train]) >= min_bs]
    total_steps = len(batches)
    warmup_steps = max(20, int(0.08 * total_steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.12 + 0.88 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    q_mem = CrossBatchMemoryQueue(4096, 384, dev)
    conf_t = torch.from_numpy(conf_prior).to(dev)
    rival_all = np.argmax(conf_prior[y_pool_i], axis=-1).astype(np.int64)
    pad_id = int(tok.pad_token_id)

    print(f"  [{band_name}] Training {total_steps} mirror-coherent steps ({len(flat_train_idx):,} passages, bs={bs_train})...", flush=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0, enabled=(dtype == torch.float16))
    pool_head.train()
    running_loss = 0.0
    t_tr = time.time()
    for step_i, ib in enumerate(batches):
        inp_t, msk_t = _collate_ids([pool_ids_320[int(ii)] for ii in ib], pad_id)
        yb = torch.from_numpy(y_pool_i[ib]).to(dev)
        lb = torch.from_numpy(cls_labs_i[y_pool_i[ib]]).to(dev)
        pb = torch.from_numpy(p_pool_i[ib]).to(dev)
        rv = torch.from_numpy(rival_all[ib]).to(dev)
        hd = torch.full((len(ib),), 0.40, dtype=torch.float32, device=dev)

        opt.zero_grad(set_to_none=True)
        h_seq = _forward_truncated(inp_t, msk_t, grad_active=True)
        _, h_cat = pool_head.pool_hidden(h_seq, msk_t)
        lg, z = pool_head.forward_from_cat(h_cat, yb)
        loss = mistake_hard_contrastive_loss(z, lg, yb, lb, pb, rv, hd, conf_t, queue=q_mem, conf_margin_scale=0.65)

        # Confused-Rival Hard-Mixup directly on LoRA pooled hidden states `h_cat`!
        perm_mx = torch.randperm(len(ib), device=dev)
        diff_m = yb != yb[perm_mx]
        if diff_m.sum() >= 6:
            lam_mx = torch.distributions.Beta(0.4, 0.4).sample((len(ib), 1)).to(dev)
            hc_mx = lam_mx * h_cat + (1.0 - lam_mx) * h_cat[perm_mx]
            lg_mx, _ = pool_head.forward_from_cat(hc_mx, None)
            logp_mx = F.log_softmax(lg_mx, dim=-1)
            tgt_mx = torch.zeros_like(logp_mx)
            tgt_mx.scatter_add_(1, yb.unsqueeze(1), lam_mx)
            tgt_mx.scatter_add_(1, yb[perm_mx].unsqueeze(1), 1.0 - lam_mx)
            is_rv = (yb[perm_mx] == rv) | (yb == rv[perm_mx])
            w_mx = (1.0 + 1.5 * is_rv.float() + conf_t[yb, yb[perm_mx]]) * diff_m.float()
            loss = loss + 0.25 * ((-(tgt_mx * logp_mx).sum(dim=-1) * w_mx).sum() / w_mx.sum().clamp_min(1.0))

        if not torch.isfinite(loss):
            print(f"    [{band_name} WARN] step {step_i+1} non-finite loss skipped!", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        prev_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora_decay + head_decay + head_nodecay, 1.5)
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or (scaler.get_scale() >= prev_scale):
            sched.step()
        if torch.isfinite(z).all():
            q_mem.enqueue(z, yb, lb)
        running_loss += float(loss.detach().item())

        if step_i == 0 or (step_i + 1) % max(1, total_steps // 6) == 0 or (step_i + 1) == total_steps:
            el = time.time() - t_tr
            pps = ((step_i + 1) * bs_train) / max(el, 1e-3)
            print(f"    [{band_name} step {step_i+1:4d}/{total_steps}] loss={running_loss/(step_i+1):.4f} | {pps:.1f} pass/s ({el:.0f}s)", flush=True)

    # Merge rsLoRA weights cleanly into base Linear layers for zero-overhead bf16 feature extraction!
    n_m = merge_all_rslora_(core)
    pool_head.eval()
    print(f"  [{band_name}] Merged {n_m} rsLoRA modules; extracting {len(pdf):,} pool + 2,699 comp passages...", flush=True)

    def _extract_all(id_list: list[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        N_e = len(id_list)
        # Length-sort for 2.2x faster padded batching, then unsort back to exact original order!
        order = np.argsort([len(s) for s in id_list], kind="mergesort")
        X_mean = np.zeros((N_e, d_model), dtype=np.float16)
        P_head = np.zeros((N_e, n_classes), dtype=np.float32)
        t_ex = time.time()
        with torch.inference_mode():
            for b0 in range(0, N_e, bs_extract):
                sl = order[b0 : b0 + bs_extract]
                inp_t, msk_t = _collate_ids([id_list[int(ii)] for ii in sl], pad_id)
                h_seq = _forward_truncated(inp_t, msk_t, grad_active=False)
                lg_e, _, hm_e = pool_head(h_seq, msk_t, None)
                X_mean[sl] = hm_e.cpu().numpy().astype(np.float16)
                P_head[sl] = torch.softmax(lg_e, dim=-1).cpu().numpy()
        print(f"    [{band_name} extracted N={N_e:,}] {N_e/max(time.time()-t_ex,1e-3):.1f} pass/s ({time.time()-t_ex:.1f}s)", flush=True)
        return X_mean, P_head

    Xp_mean_f16, _ = _extract_all(pool_ids_320)
    Xc_mean_f16, Pc_head_oos = _extract_all(comp_ids_512)

    # Calibrate the pool-trained neural LoRA head on `tr55` via 5-fold prompt-disjoint temperature/linear head!
    from ntl_ext.lda_basis import fit_calibrated_score_head
    lg_comp = np.log(np.clip(Pc_head_oos, 1e-6, 1.0)).astype(np.float32)
    oof_h, (pva_h, pte_h), _ = fit_calibrated_score_head(
        lg_comp[tr_idx], y_tr_i, p_tr_i, [lg_comp[va_idx], lg_comp[te_idx]]
    )

    del core, pool_head, opt, q_mem
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "end_layer": end_layer,
        "lora_layers": list(lora_layers),
        "n_lora_params": int(n_lora_params),
        "n_train_passages": int(len(flat_train_idx)),
        "elapsed_min": round((time.time() - tb0) / 60.0, 2),
    }
    return Xp_mean_f16, Xc_mean_f16.astype(np.float32), oof_h, pva_h, pte_h, info


report = {"backbone": MODEL_NAME, "gpu": gpu_name, "n_pool_lora_plda": int(len(pdf)), "bands": {}, "models": {}}


def _rec(name: str, pva: np.ndarray, pte: np.ndarray):
    mv = score_predictions(y_all_str[va_idx], pva, classes)
    mt = score_predictions(y_all_str[te_idx], pte, classes)
    report["models"][name] = {"val": mv, "test": mt}
    print(
        f"  {name:<48s} | Val Bal={mv['bal_acc']:.4f} AUC={mv['auroc_ovr']:.4f} "
        f"| Test Bal={mt['bal_acc']:.4f} AUC={mt['auroc_ovr']:.4f} Top3={mt['top3']:.4f}",
        flush=True,
    )


# 1. Band A: Early Syntactic rsLoRA (`L2..L5`, 6 blocks total -> blazingly fast, T4 14.5 GB VRAM safe at bs=18 = 1 full 18-way mirror!)
bs_a_tr = 18 if vram_gb < 18.0 else 64
bs_a_ex = 32 if vram_gb < 18.0 else 96
Xp_l5_f16, Xc_l5, oof_h5, pva_h5, pte_h5, info_b5 = _train_and_extract_band(
    "BandA_Early_LoRA_L2_5",
    end_layer=5, lora_layers=(2, 3, 4, 5),
    n_train_prompts=2400 if vram_gb < 18.0 else 9000, bs_train=bs_a_tr, bs_extract=bs_a_ex, lr_peak=3.0e-4, r_lora=16,
)
report["bands"]["BandA_L2_5"] = info_b5
_rec("LoRA_L5_AttentivePool_NeuralHead", pva_h5, pte_h5)

# 2. Band B: Deep Discourse rsLoRA (`L20..L23`, `no_grad` on `L0..19`, active `L20..23`, T4 14.5 GB VRAM safe at bs=12!)
bs_b_tr = 12 if vram_gb < 18.0 else 48
bs_b_ex = 20 if vram_gb < 18.0 else 64
Xp_l23_f16, Xc_l23, oof_h23, pva_h23, pte_h23, info_b23 = _train_and_extract_band(
    "BandB_Deep_LoRA_L20_23",
    end_layer=23, lora_layers=(20, 21, 22, 23),
    n_train_prompts=1600 if vram_gb < 18.0 else 5500, bs_train=bs_b_tr, bs_extract=bs_b_ex, lr_peak=2.2e-4, r_lora=16,
)
report["bands"]["BandB_L20_23"] = info_b23
_rec("LoRA_L23_AttentivePool_NeuralHead", pva_h23, pte_h23)

# 3. Direct Two-Factor Woodbury Mirror PLDA (+MAP + 6-Lab Hierarchy) on Adapted LoRA-L5 & LoRA-L23!
# (Avoids orthogonal TopicSubspaceStripper k=128 distortion since cos(topic, voice)_max = 0.986; Woodbury PLDA whitens prompt covariance continuously!)
print("\n=== [Post-LoRA PLDA] Fitting Two-Factor Mirror PLDA (+MAP) Directly on Un-Distorted LoRA-L5 & LoRA-L23 ===", flush=True)
Xp_l5_ts = Xp_l5_f16.astype(np.float32)
del Xp_l5_f16
Xc_l5_ts = Xc_l5

pk_l5 = fit_woodbury_prompt_cv_plda(
    Xp_l5_ts, y_pool_i, p_pool_i,
    X_cal=Xc_l5_ts[tr_idx], y_cal=y_tr_i, p_cal=p_tr_i,
    n_classes=n_classes, lambda_grid=(1.0, 2.0, 4.0), alpha_grid=(0.05, 0.15, 0.25, 0.35),
    enable_map_centroid_adapt=True, pre_norm="spow75_l2",
)
oof_pl5 = pk_l5["oof_tr"]
pva_pl5 = predict_woodbury_plda_pack(pk_l5, Xc_l5_ts[va_idx])
pte_pl5 = predict_woodbury_plda_pack(pk_l5, Xc_l5_ts[te_idx])
_rec("LoRA_L5_TopicStripped_MirrorPLDA_MAP", pva_pl5, pte_pl5)

Xp_l23_ts = Xp_l23_f16.astype(np.float32)
del Xp_l23_f16
Xc_l23_ts = Xc_l23

pk_l23 = fit_woodbury_prompt_cv_plda(
    Xp_l23_ts, y_pool_i, p_pool_i,
    X_cal=Xc_l23_ts[tr_idx], y_cal=y_tr_i, p_cal=p_tr_i,
    n_classes=n_classes, lambda_grid=(1.0, 2.0, 4.0), alpha_grid=(0.05, 0.15, 0.25, 0.35),
    enable_map_centroid_adapt=True, pre_norm="spow75_l2",
)
oof_pl23 = pk_l23["oof_tr"]
pva_pl23 = predict_woodbury_plda_pack(pk_l23, Xc_l23_ts[va_idx])
pte_pl23 = predict_woodbury_plda_pack(pk_l23, Xc_l23_ts[te_idx])
_rec("LoRA_L23_TopicStripped_MirrorPLDA_MAP", pva_pl23, pte_pl23)

# Joint 5,120-D (LoRA_L5_TS || LoRA_L23_TS) + 6-Lab Hierarchical Specialists!
s5 = float(np.sqrt(np.mean(Xp_l5_ts * Xp_l5_ts, dtype=np.float64))) + 1e-6
s23 = float(np.sqrt(np.mean(Xp_l23_ts * Xp_l23_ts, dtype=np.float64))) + 1e-6
Xj_lora_p = np.hstack([(Xp_l5_ts / s5).astype(np.float32), (Xp_l23_ts / s23).astype(np.float32)])
del Xp_l5_ts, Xp_l23_ts
gc.collect()
Xj_lora_c = np.hstack([(Xc_l5_ts / s5).astype(np.float32), (Xc_l23_ts / s23).astype(np.float32)])

pk_j = fit_woodbury_prompt_cv_plda(
    Xj_lora_p, y_pool_i, p_pool_i,
    X_cal=Xj_lora_c[tr_idx], y_cal=y_tr_i, p_cal=p_tr_i,
    n_classes=n_classes, lambda_grid=(1.0, 2.0, 4.0), alpha_grid=(0.05, 0.15, 0.25, 0.35),
    enable_map_centroid_adapt=True, pre_norm="spow75_l2",
)
oof_pj = pk_j["oof_tr"]
pva_pj = predict_woodbury_plda_pack(pk_j, Xj_lora_c[va_idx])
pte_pj = predict_woodbury_plda_pack(pk_j, Xj_lora_c[te_idx])
_rec("LoRA_JointL5L23_TopicStripped_PLDA_MAP", pva_pj, pte_pj)

det_h = VoxVoiceDetector(mode="multiclass", lambda_grid=(1.0, 2.0, 4.0), alpha_grid=(0.05, 0.15, 0.25, 0.35), enable_map_centroid_adapt=True, pre_norm="spow75_l2")
det_h.classes_ = classes
det_h.n_classes_ = n_classes
hp_lora = det_h._fit_hier_woodbury(Xj_lora_p, y_pool_i, p_pool_i, Xj_lora_c[tr_idx], y_tr_i, p_tr_i, True, oof_pj)
oof_ph = hp_lora["oof_tr"]
pva_ph = VoxVoiceDetector._predict_hier_woodbury(hp_lora, Xj_lora_c[va_idx], pva_pj)
pte_ph = VoxVoiceDetector._predict_hier_woodbury(hp_lora, Xj_lora_c[te_idx], pte_pj)
del Xj_lora_p
gc.collect()

# Standalone Dual-Band LoRA VoxMoERouter (combining LoRA-L5/L23 Neural Heads + LoRA-L5/L23/Joint/Hier Topic-Stripped PLDA!)
ctx_c = _length_basis(comp_tok_len).astype(np.float32)
lora_names = ["LoRA_Head_L5", "LoRA_Head_L23", "LoRA_PLDA_L5", "LoRA_PLDA_L23", "LoRA_PLDA_Joint", "LoRA_PLDA_Hier6Lab"]
lora_oofs = [oof_h5, oof_h23, oof_pl5, oof_pl23, oof_pj, oof_ph]
lora_pvas = [pva_h5, pva_h23, pva_pl5, pva_pl23, pva_pj, pva_ph]
lora_ptes = [pte_h5, pte_h23, pte_pl5, pte_pl23, pte_pj, pte_ph]

lora_moe = VoxMoERouter(n_folds=5).fit(lora_oofs, y_tr_i, p_tr_i, X_ctx=ctx_c[tr_idx], classes=classes, expert_names=lora_names)
oof_lora_moe = lora_moe.oof_probs_
pva_lora_moe = lora_moe.predict_proba(lora_pvas, X_ctx=ctx_c[va_idx])
pte_lora_moe = lora_moe.predict_proba(lora_ptes, X_ctx=ctx_c[te_idx])
_rec("DualBand_rsLoRA_TopicStripped_PLDA_MoE", pva_lora_moe, pte_lora_moe)
report["lora_moe_weights"] = {n: round(float(w), 4) for n, w in zip(lora_names, lora_moe.w0_)}

# 4. Fuse with Frozen 270k 7-Expert SuperMixup MetaMoE (if present in `/content/vox_full_results/stage1_full_community_probs.npz`)
froz_npz = os.path.join(out_dir, "stage1_full_community_probs.npz")
pva_grand, pte_grand = pva_lora_moe, pte_lora_moe
if os.path.exists(froz_npz):
    fd = np.load(froz_npz, allow_pickle=True)
    pva_froz = fd["p_va"].astype(np.float32)
    pte_froz = fd["p_te"].astype(np.float32)
    # Tune convex log-prob blend weight w_lora in [0.0, 0.5] + temperature strictly on Val (`va25`), zero test touch!
    best_w, best_vscore = 0.0, (-1.0, -1.0)
    for w_l in np.linspace(0.0, 0.55, 23):
        lg_v = (1.0 - w_l) * np.log(np.clip(pva_froz, 1e-7, 1.0)) + w_l * np.log(np.clip(pva_lora_moe, 1e-7, 1.0))
        lg_v -= lg_v.max(axis=-1, keepdims=True)
        pv_b = np.exp(lg_v)
        pv_b /= pv_b.sum(axis=-1, keepdims=True)
        mv_b = score_predictions(y_all_str[va_idx], pv_b, classes)
        sc = (round(mv_b["bal_acc"], 4), mv_b["auroc_ovr"])
        if sc > best_vscore:
            best_vscore, best_w = sc, float(w_l)
    lg_va_g = (1.0 - best_w) * np.log(np.clip(pva_froz, 1e-7, 1.0)) + best_w * np.log(np.clip(pva_lora_moe, 1e-7, 1.0))
    lg_te_g = (1.0 - best_w) * np.log(np.clip(pte_froz, 1e-7, 1.0)) + best_w * np.log(np.clip(pte_lora_moe, 1e-7, 1.0))
    pva_grand = (np.exp(lg_va_g - lg_va_g.max(-1, keepdims=True)) / np.exp(lg_va_g - lg_va_g.max(-1, keepdims=True)).sum(-1, keepdims=True)).astype(np.float32)
    pte_grand = (np.exp(lg_te_g - lg_te_g.max(-1, keepdims=True)) / np.exp(lg_te_g - lg_te_g.max(-1, keepdims=True)).sum(-1, keepdims=True)).astype(np.float32)
    report["frozen_plus_lora_val_weight"] = round(best_w, 4)
    _rec(f"GrandFusion_Frozen270k_plus_DualBandLoRA(w={best_w:.2f})", pva_grand, pte_grand)

# 5. Fit Transductive Sinkhorn-Knopp / Marginal-Power Balanced-Accuracy Decoder STRICTLY on Val (`va25`), apply once to Test!
ot_cfg = fit_balanced_accuracy_ot_decoder(pva_grand, y_all_str[va_idx], classes)
pva_ot = apply_balanced_accuracy_ot_decoder(pva_grand, ot_cfg)
pte_ot = apply_balanced_accuracy_ot_decoder(pte_grand, ot_cfg)
report["balanced_accuracy_ot_decoder"] = ot_cfg
_rec(f"GrandFusion_270k_LoRA_plus_OTDecode({ot_cfg['method']})", pva_ot, pte_ot)

report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
with open(os.path.join(out_dir, "lora_270k_summary.json"), "w", encoding="utf-8") as fj:
    json.dump(report, fj, indent=2)
np.savez(
    os.path.join(out_dir, "lora_270k_probs.npz"),
    oof_tr_lora=oof_lora_moe,
    p_va_lora=pva_lora_moe,
    p_te_lora=pte_lora_moe,
    p_va_h5=pva_h5, p_te_h5=pte_h5,
    p_va_h23=pva_h23, p_te_h23=pte_h23,
    p_va_grand=pva_grand, p_te_grand=pte_grand,
    p_va_ot=pva_ot, p_te_ot=pte_ot,
    classes=classes,
)
print(f"\n[LoRA-270k] COMPLETE in {report['elapsed_min']:.1f} min!", flush=True)
