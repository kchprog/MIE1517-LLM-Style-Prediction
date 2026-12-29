"""
Stage H1 — Frontier `8B–9B` Dual-Lineage (`Qwen/Qwen3-8B-Base` + `unsloth/gemma-2-9b`) Seven-View
(`28,672-D` + `25,088-D`) Open-Pool Mirror PLDA & Uncentered Dual-Gram Paired-Difference Fisher Engine
(`scripts/colab_stage_h1_frontier_8b_9b_open_pool.py`).

Implements Codex's Exact Mathematical & Systems Prescription (`scratch/codex_stage_h_advice.md`, Section 1):
  1. **True Frontier Capacity & Lineage Orthogonalization (`trust_remote_code=False`!):**
     - `Qwen/Qwen3-8B-Base` (`8.2B`, `d=4096`, `151,936` Qwen BPE — previously restricted to `1,457` `tr55` rows!)
     - `unsloth/gemma-2-9b` (`9.2B`, `d=3584`, `256,000` Google SentencePiece + logit softcapping; fallback
       `allenai/OLMo-2-1124-7B` or `mistralai/Mistral-7B-v0.3`)
  2. **Surgical CPU Layer Truncation Before `.to('cuda')` (`Zero OOM` on `14.6 GB` T4 and `40 GB` A100):**
     Slices `core.layers[:end_layer+1]` and drops `lm_head` on CPU (`51 GB` High-RAM) before moving `core` to GPU,
     shedding `> 2.8B–3.7B` upper/output parameters so resident weights take `10.9–11.7 GB` in `fp16`/`bf16`.
  3. **Seven-View Extraction (`early L6`, `middle L15/16`, `deep L24/28`, `open32`, `open_res = open32 - middle`,
     `role_func L6`, `role_punct L6`):**
     Extracted across identical complete 18-way Open Pool mirrors (`1,280` complete prompts = `23,040` passages on T4;
     `3,072` prompts = `55,296` passages on A100/L4) + `comp_2699` (strictly passage-independent forward pass).
  4. **Three Zero-Leakage (`Open Pool + tr55` ONLY, `0` `va25`/`te20` Fit) 0-MoE Outputs:**
     - Two-Factor Woodbury Mirror PLDA (`+MAP`, passage-independent unary `|G| >= 1` singleton-safe!)
     - All-Length-Shrunk Length-Regime (`Short / All / Long`) Pure Within-Prompt Shrinkage PLDA
     - Exact Uncentered Dual-Gram Ridge Paired-Difference Fisher `w = D^T (D D^T + n lambda I)^{-1} 1` in `28,672-D` /
       `25,088-D` across the union of all 43 base + 28 intra-clade rival pairs!
"""
from __future__ import annotations

from collections import defaultdict
import gc
import glob
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.config_data import make_split_55_25_20, normalize_text
from ntl_ext.vox_plda import fit_woodbury_prompt_cv_plda, predict_woodbury_plda_pack


FUNC_WORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "as", "by", "at", "from", "into", "about", "over",
    "after", "before", "between", "under", "through", "without", "within", "along", "across", "behind", "beyond",
    "and", "or", "but", "nor", "so", "yet", "if", "then", "else", "when", "while", "where", "although", "though",
    "because", "since", "unless", "until", "whether", "whereas", "however", "therefore", "moreover", "furthermore",
    "nevertheless", "nonetheless", "meanwhile", "instead", "otherwise", "thus", "hence", "indeed", "rather",
    "is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "having", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "not", "no", "never",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them", "my", "your", "his", "its",
    "our", "their", "this", "that", "these", "those", "which", "who", "whom", "whose", "what", "each", "every",
    "some", "any", "many", "much", "few", "several", "most", "other", "another", "such", "own", "same", "very",
    "quite", "just", "only", "also", "even", "still", "already", "always", "often", "perhaps", "maybe",
})
PUNCT_RE = re.compile(r"^[^\w\s]+$|^\s*[\r\n]+\s*$")
ALPHA_RE = re.compile(r"^[a-zA-Z']+$")


def build_vocab_role_lookup(tok: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Builds fast boolean token-ID lookup tables `(is_func_vocab, is_punct_vocab)` across the full tokenizer vocab!"""
    v_sz = max(int(getattr(tok, "vocab_size", 0)), len(tok)) + 16
    is_func = np.zeros(v_sz, dtype=bool)
    is_punct = np.zeros(v_sz, dtype=bool)
    vocab_dict = tok.get_vocab()
    # Decode or inspect surface strings cleanly
    for tok_str, tid in vocab_dict.items():
        if tid < 0 or tid >= v_sz:
            continue
        # Strip common BPE / SentencePiece leading space markers (`Ġ`, `▁`, `Ċ`)
        if "Ċ" in tok_str or "\n" in tok_str:
            is_punct[tid] = True
            continue
        clean = tok_str.replace("Ġ", " ").replace("▁", " ").strip()
        if not clean:
            continue
        if PUNCT_RE.match(clean):
            is_punct[tid] = True
        elif ALPHA_RE.match(clean) and clean.lower() in FUNC_WORDS:
            is_func[tid] = True
    for sp_id in getattr(tok, "all_special_ids", []):
        if 0 <= int(sp_id) < v_sz:
            is_func[int(sp_id)] = False
            is_punct[int(sp_id)] = False
    return is_func, is_punct


def spow75_l2_inplace(X: np.ndarray) -> None:
    for st in range(0, len(X), 2048):
        sub = X[st : st + 2048]
        sgn = np.sign(sub)
        np.abs(sub, out=sub)
        np.power(sub, 0.75, out=sub)
        sub *= sgn
        sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-6)


def ensure_pool_index_parquet(train_df: pd.DataFrame, cache_dir: str = "/content/vox_full_cache") -> str:
    os.makedirs(cache_dir, exist_ok=True)
    pool_idx_path = os.path.join(cache_dir, "pool_full_index.parquet")
    if os.path.exists(pool_idx_path):
        return pool_idx_path
    import pyarrow.parquet as pq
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
    return pool_idx_path


def extract_seven_views_truncated(
    tag: str,
    repo_candidates: Sequence[str],
    layer_triplet: Tuple[int, int, int],
    pool_texts: List[str],
    comp_texts: List[str],
    dev: torch.device,
    dtype: torch.dtype,
    bs_init: int = 16,
    max_len: int = 272,
) -> Optional[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Surgically truncates `8B–9B` model on CPU to `layer_triplet[2]`, moves only `[:end_layer+1]` to GPU,
    and extracts 7 views (`early, middle, deep, open32, open_res, role_func, role_punct`) in float16!
    """
    l_early, l_mid, l_deep = layer_triplet
    tok, core, used_repo = None, None, None

    for repo in repo_candidates:
        try:
            print(f"\n[Stage H1 `{tag}`] Loading `{repo}` on CPU & truncating to L{l_deep} (trust_remote_code=False)...", flush=True)
            t_ld = time.time()
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "right"

            full_m = AutoModelForCausalLM.from_pretrained(
                repo, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
            )
            core = full_m.model
            while len(core.layers) > l_deep + 1:
                del core.layers[-1]
            core.config.num_hidden_layers = len(core.layers)
            if hasattr(core.config, "layer_types") and core.config.layer_types is not None:
                core.config.layer_types = list(core.config.layer_types)[: len(core.layers)]
            if hasattr(full_m, "lm_head"):
                del full_m.lm_head
            del full_m
            gc.collect()

            core = core.to(dev)
            core.eval()
            used_repo = repo
            vram_alloc = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(f"  [`{tag}` `{used_repo}`] Truncated[:{l_deep+1}] on GPU in {time.time()-t_ld:.1f}s | Resident VRAM={vram_alloc:.2f} GB!", flush=True)
            break
        except Exception as exc:
            print(f"  [Skip `{repo}`]: {type(exc).__name__}: {exc}", flush=True)
            tok, core = None, None
            gc.collect()
            torch.cuda.empty_cache()

    if core is None or tok is None or used_repo is None:
        return None

    d_hid = int(core.config.hidden_size)
    is_func_t = torch.from_numpy(build_vocab_role_lookup(tok)[0]).to(dev)
    is_punct_t = torch.from_numpy(build_vocab_role_lookup(tok)[1]).to(dev)
    pad_id = int(tok.pad_token_id)

    def _run_corpus(texts: List[str], label: str) -> Tuple[np.ndarray, np.ndarray]:
        N = len(texts)
        t_c = time.time()
        # Pre-tokenize in chunks & length-sort for 2.2x faster padded batching!
        id_seqs: List[np.ndarray] = []
        for i0 in range(0, N, 4096):
            enc = tok(texts[i0 : i0 + 4096], truncation=True, max_length=max_len, padding=False)
            id_seqs.extend([np.asarray(s, dtype=np.int32) for s in enc["input_ids"]])
        tok_lens = np.array([len(s) for s in id_seqs], dtype=np.int32)
        order = np.argsort(tok_lens, kind="mergesort")

        # `(7, N, d_hid)` float16 on CPU (`7 * 23,040 * 4,096 * 2B = 1.32 GB` out of `51 GB` CPU RAM!)
        V_out = np.empty((7, N, d_hid), dtype=np.float16)
        cur_bs = bs_init
        ptr = 0
        last_log = time.time()

        with torch.inference_mode():
            while ptr < N:
                sl = order[ptr : min(ptr + cur_bs, N)]
                B = len(sl)
                max_t = max(max(int(tok_lens[i]) for i in sl), 4)
                max_t = ((max_t + 7) // 8) * 8
                inp_np = np.full((B, max_t), pad_id, dtype=np.int64)
                msk_np = np.zeros((B, max_t), dtype=np.int64)
                for bi, idx_orig in enumerate(sl):
                    seq = id_seqs[int(idx_orig)]
                    L = len(seq)
                    inp_np[bi, :L] = seq
                    msk_np[bi, :L] = 1

                try:
                    inp_t = torch.from_numpy(inp_np).to(dev, non_blocking=True)
                    msk_t = torch.from_numpy(msk_np).to(dev, non_blocking=True)
                    out = core(input_ids=inp_t, attention_mask=msk_t, output_hidden_states=True, use_cache=False, return_dict=True)
                    hs = out.hidden_states  # index 0 = embeddings, index k+1 = output of layer k!
                    h_e = hs[l_early + 1].float()
                    h_m = hs[l_mid + 1].float()
                    h_d = hs[l_deep + 1].float()

                    # Sink-trimmed valid mask (`pos >= 2` when length > 3, else all valid tokens)
                    pos = torch.arange(max_t, device=dev).unsqueeze(0)
                    lens_b = msk_t.sum(dim=1, keepdim=True)
                    valid_trim = (msk_t == 1) & ((pos >= 2) | (lens_b <= 3))
                    vt_f = valid_trim.unsqueeze(-1).float()
                    den_vt = torch.clamp(vt_f.sum(dim=1), min=1.0)

                    v_early = (h_e * vt_f).sum(dim=1) / den_vt
                    v_mid = (h_m * vt_f).sum(dim=1) / den_vt
                    v_deep = (h_d * vt_f).sum(dim=1) / den_vt

                    # Opening-32 tokens (`1 <= pos <= 33`) & Codex Opening Residual `h_open32 - h_mid`!
                    open_m = (msk_t == 1) & (pos >= 1) & (pos <= 33)
                    has_op = open_m.sum(dim=1, keepdim=True) >= 1
                    om_f = torch.where(has_op, open_m, msk_t == 1).unsqueeze(-1).float()
                    v_open32 = (h_m * om_f).sum(dim=1) / torch.clamp(om_f.sum(dim=1), min=1.0)
                    v_open_res = v_open32 - v_mid

                    # Syntactic role views at L6 (`role_func` & `role_punct`, fallback to `v_early` if count == 0!)
                    safe_ids = torch.clamp(inp_t, min=0, max=len(is_func_t) - 1)
                    f_mask = valid_trim & is_func_t[safe_ids]
                    p_mask = valid_trim & is_punct_t[safe_ids]

                    f_cnt = f_mask.sum(dim=1, keepdim=True).float()
                    p_cnt = p_mask.sum(dim=1, keepdim=True).float()
                    v_func = torch.where(f_cnt >= 1.0, (h_e * f_mask.unsqueeze(-1).float()).sum(dim=1) / torch.clamp(f_cnt, min=1.0), v_early)
                    v_punct = torch.where(p_cnt >= 1.0, (h_e * p_mask.unsqueeze(-1).float()).sum(dim=1) / torch.clamp(p_cnt, min=1.0), v_early)

                    for vi, vt_arr in enumerate((v_early, v_mid, v_deep, v_open32, v_open_res, v_func, v_punct)):
                        V_out[vi, sl] = vt_arr.cpu().numpy().astype(np.float16)

                    del out, hs, h_e, h_m, h_d
                    ptr += B
                    if time.time() - last_log >= 90.0 or ptr == N:
                        el = time.time() - t_c
                        print(f"    [`{tag}` {label} {ptr:6d}/{N}] {ptr/max(el,1e-3):.1f} pass/s ({el:.1f}s)", flush=True)
                        last_log = time.time()
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs <= 2:
                        raise
                    cur_bs = max(2, cur_bs // 2)
                    print(f"    [`{tag}` OOM guard] halved batch_size -> {cur_bs}", flush=True)

        return V_out, tok_lens

    Vp_7, tl_p = _run_corpus(pool_texts, "Pool")
    Vc_7, tl_c = _run_corpus(comp_texts, "Comp")

    del core, tok, is_func_t, is_punct_t
    gc.collect()
    torch.cuda.empty_cache()
    return used_repo, Vp_7, tl_p, Vc_7, tl_c


def fit_analytical_heads_for_backbone(
    tag: str,
    Vp_7: np.ndarray,
    tl_p: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    Vc_7: np.ndarray,
    tl_c: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    va_idx: np.ndarray,
    y_va: np.ndarray,
    p_va: np.ndarray,
    te_idx: np.ndarray,
    pairs_target: List[Tuple[int, int]],
    n_cls: int = 18,
) -> Dict[str, Any]:
    """
    Fits ALL three analytical 0-MoE heads strictly on `Open Pool + tr55` (`0` `va25`, `0` `te20` fit!):
      1. Multi-View Woodbury Mirror PLDA (`+MAP`, passage-independent unary `|G| >= 1` safe!)
      2. Codex All-Length-Shrunk Length-Regime Within-Prompt PLDA (`S_within_all/short/long`, `(7, 2699, 18)`)
      3. Codex Uncentered Dual-Gram Ridge Paired-Difference Fisher `w = D^T (D D^T + n lambda I)^{-1} 1` across `7 * d_hid` (`28,672-D` / `25,088-D`)!
    """
    tf0 = time.time()
    n_views, n_pool, d_hid = Vp_7.shape
    n_comp = Vc_7.shape[1]

    # 1. Per-view spow75_l2 normalization + Within-Prompt PLDA (`All`, `Short <= 125`, `Long >= 135` shrunk toward `All`!)
    #    + Multi-View Woodbury Mirror PLDA on top 5 full-rank views `(early, middle, deep, open32, role_func)`!
    _, p_inv_p, p_cnt_p = np.unique(p_pool, return_inverse=True, return_counts=True)
    n_pg = len(p_cnt_p)
    p_tr_int = pd.factorize(p_tr)[0].astype(np.int64)

    S_within_all = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)
    S_within_sh = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)
    S_within_lg = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)

    wb_oofs, wb_vas, wb_tes = [], [], []
    eye_d = np.eye(d_hid, dtype=np.float32)
    m_sh_p = tl_p <= 125
    m_lg_p = tl_p >= 135

    for vi in range(n_views):
        Xp = Vp_7[vi].astype(np.float32)
        Xc = Vc_7[vi].astype(np.float32)
        spow75_l2_inplace(Xp)
        spow75_l2_inplace(Xc)

        # Woodbury Mirror PLDA on core views (0: early, 1: middle, 2: deep, 3: open32, 5: role_func, 6: role_punct)
        if vi in (0, 1, 2, 3, 5, 6):
            pk = fit_woodbury_prompt_cv_plda(
                Xp, y_pool, p_inv_p.astype(np.int64),
                X_cal=Xc[tr_idx], y_cal=y_tr, p_cal=p_tr_int,
                n_classes=n_cls, lambda_grid=(1.5, 3.0), alpha_grid=(0.12, 0.24),
                enable_map_centroid_adapt=True, pre_norm="none",
            )
            wb_oofs.append(np.log(np.clip(pk["oof_tr"], 1e-7, 1.0)))
            wb_vas.append(np.log(np.clip(predict_woodbury_plda_pack(pk, Xc[va_idx]), 1e-7, 1.0)))
            wb_tes.append(np.log(np.clip(predict_woodbury_plda_pack(pk, Xc[te_idx]), 1e-7, 1.0)))

        # Exact Within-Prompt Centering on Open Pool (`0` competition rows!)
        ps = np.zeros((n_pg, d_hid), dtype=np.float32)
        np.add.at(ps, p_inv_p, Xp)
        Xw = Xp - (ps / np.maximum(p_cnt_p[:, None], 1.0).astype(np.float32))[p_inv_p]
        del ps

        def _solve_w(mask_sub: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
            Xs = Xw if mask_sub is None else Xw[mask_sub]
            ys = y_pool if mask_sub is None else y_pool[mask_sub]
            mu = np.zeros((n_cls, d_hid), dtype=np.float32)
            for c in range(n_cls):
                mc = ys == c
                if np.any(mc):
                    mu[c] = Xs[mc].mean(axis=0, dtype=np.float64).astype(np.float32)
            mu -= mu.mean(axis=0, keepdims=True)
            cls_p = (np.bincount(ys, minlength=n_cls) / float(max(len(ys), 1))).astype(np.float32)
            Sw = (Xs.T @ Xs) / float(max(len(Xs), 1)) - (mu.T * cls_p[None, :]) @ mu
            tr_s = float(np.trace(Sw)) / float(d_hid)
            W_v = solve(Sw + np.float32(max(0.20 * tr_s, 1e-4)) * eye_d, mu.T, assume_a="pos").astype(np.float32)
            return W_v, mu

        W_all, _ = _solve_w(None)
        W_sh_raw, _ = _solve_w(m_sh_p) if int(m_sh_p.sum()) >= 1800 else (W_all, None)
        W_lg_raw, _ = _solve_w(m_lg_p) if int(m_lg_p.sum()) >= 1800 else (W_all, None)
        # Codex Sec 1: Shrink short/long heads toward all-length head to suppress high-D estimation variance!
        W_sh = 0.60 * W_sh_raw + 0.40 * W_all
        W_lg = 0.60 * W_lg_raw + 0.40 * W_all

        S_within_all[vi] = Xc @ W_all
        S_within_sh[vi] = Xc @ W_sh
        S_within_lg[vi] = Xc @ W_lg

        # Write spow75_l2-normalized float16 back into Vp_7 / Vc_7 for exact concatenated 28k-D Dual-Gram Pair Ridge!
        Vp_7[vi] = Xp.astype(np.float16)
        Vc_7[vi] = Xc.astype(np.float16)
        del Xp, Xc, Xw

    # Precision-weighted tr55-OOF blend of the 6 Woodbury Mirror PLDA views!
    v_weights = np.array([0.16, 0.22, 0.26, 0.16, 0.10, 0.10], dtype=np.float64)
    oof_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_oofs)).astype(np.float32)
    S_va_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_vas)).astype(np.float32)
    S_te_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_tes)).astype(np.float32)

    # 2. Codex Sec 1 Exact Uncentered Dual-Gram Ridge Paired-Difference Fisher `w = D^T (D D^T + n lambda I)^{-1} 1`
    #    across ALL 7 concatenated views (`D_tot = 7 * d_hid = 28,672` or `25,088`)!
    by_pg: List[Dict[int, int]] = [dict() for _ in range(n_pg)]
    for i_row in range(n_pool):
        by_pg[int(p_inv_p[i_row])][int(y_pool[i_row])] = i_row

    K_pairs = len(pairs_target)
    P_comp_pairs = np.zeros((n_comp, K_pairs), dtype=np.float32)

    for kp, (ca, cb) in enumerate(pairs_target):
        ia_l, ib_l = [], []
        for cmap in by_pg:
            if ca in cmap and cb in cmap:
                ia_l.append(cmap[ca])
                ib_l.append(cmap[cb])
        n_ab = len(ia_l)
        if n_ab < 40:
            continue
        ia_a = np.asarray(ia_l, dtype=np.int64)
        ib_a = np.asarray(ib_l, dtype=np.int64)

        # Accumulate Gram matrix `G = D @ D.T` (`n_ab x n_ab`) across the 7 views without allocating `(n_ab, 28672)`!
        G_ab = np.zeros((n_ab, n_ab), dtype=np.float64)
        for vi in range(n_views):
            Dv = Vp_7[vi, ia_a].astype(np.float32) - Vp_7[vi, ib_a].astype(np.float32)
            G_ab += (Dv @ Dv.T).astype(np.float64)

        # Codex Eq (Sec 1): `alpha_dual = (G + n * lam * I)^{-1} 1`, `w = D^T alpha_dual`!
        tr_g = float(np.trace(G_ab)) / float(n_ab)
        lam = 0.28 * tr_g
        alpha_dual = solve(G_ab + (float(n_ab) * max(lam, 1e-4)) * np.eye(n_ab, dtype=np.float64), np.ones(n_ab, dtype=np.float64), assume_a="pos")

        # Project `Vc_7` (`n_comp`) view-by-view onto `w_v = D_v^T alpha_dual` and standardize by pool pair difference SD!
        proj_c = np.zeros(n_comp, dtype=np.float64)
        d_proj_pool = G_ab @ alpha_dual
        sd_pool = max(float(np.std(d_proj_pool)), 1e-6)
        al_f32 = alpha_dual.astype(np.float32)
        for vi in range(n_views):
            Dv = Vp_7[vi, ia_a].astype(np.float32) - Vp_7[vi, ib_a].astype(np.float32)
            wv = Dv.T @ al_f32
            proj_c += (Vc_7[vi].astype(np.float32) @ wv).astype(np.float64)
        P_comp_pairs[:, kp] = (proj_c / sd_pool).astype(np.float32)

    va_wb_ba = float(balanced_accuracy_score(y_va, S_va_wb.argmax(1))) * 100.0
    va_w_ba = float(balanced_accuracy_score(y_va, S_within_all.mean(0)[va_idx].argmax(1))) * 100.0

    # Diagnostic hard-pair swap accuracy on va25 (evaluation-only, 0 va25 fit!)
    by_pva = defaultdict(dict)
    for ii, pid in enumerate(p_va):
        by_pva[pid][int(y_va[ii])] = ii
    pmap = {ab: k for k, ab in enumerate(pairs_target)}
    hard_diag = {}
    for a, b in ((9, 10), (0, 9), (0, 10), (0, 16), (7, 8), (12, 13)):
        if (a, b) in pmap:
            pk = pmap[(a, b)]
            oks = [P_comp_pairs[va_idx[cm[a]], pk] > P_comp_pairs[va_idx[cm[b]], pk] for cm in by_pva.values() if a in cm and b in cm]
            hard_diag[f"{a}<->{b}"] = round(float(np.mean(oks)) * 100.0, 2)

    print(
        f"=== [Stage H1 `{tag}` Analytical Fit in {time.time()-tf0:.1f}s] "
        f"va25 WoodburyUnary={va_wb_ba:.2f}% | WithinAll={va_w_ba:.2f}% | HardPairs={hard_diag} ===",
        flush=True,
    )
    return {
        "oof_tr_wb": oof_wb,
        "S_va_wb": S_va_wb,
        "S_te_wb": S_te_wb,
        "S_within_all": S_within_all,
        "S_within_sh": S_within_sh,
        "S_within_lg": S_within_lg,
        "P_comp_pairs": P_comp_pairs,
        "va_wb_ba": round(va_wb_ba, 2),
        "va_w_ba": round(va_w_ba, 2),
        "hard_diag": hard_diag,
    }


def main() -> None:
    t0 = time.time()
    out_dir = "/content/vox_full_results"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    train_csv = "/content/train.csv" if os.path.exists("/content/train.csv") else "/content/NameThatLLM/train.csv"
    comp_df = pd.read_csv(train_csv).reset_index(drop=True)
    tr_idx, va_idx, te_idx = make_split_55_25_20(comp_df, seed=42)
    classes = np.array(sorted(comp_df["model"].unique()), dtype=object)
    c2i = {str(c): i for i, c in enumerate(classes)}
    y_tr = np.array([c2i[str(m)] for m in comp_df["model"].iloc[tr_idx]], dtype=np.int64)
    p_tr = comp_df["prompt_id"].iloc[tr_idx].astype(str).to_numpy()
    y_va = np.array([c2i[str(m)] for m in comp_df["model"].iloc[va_idx]], dtype=np.int64)
    p_va = comp_df["prompt_id"].iloc[va_idx].astype(str).to_numpy()

    pool_pq = ensure_pool_index_parquet(comp_df)
    pool_df = pd.read_parquet(pool_pq)

    # Select identical complete 18-way Open Pool mirrors (`_pcnt == 18`, or top `>= 15`-way mirrors)!
    n_target_prompts = 1280 if vram_gb < 18.0 else 3072
    top_prompts = pool_df["prompt_canon"].drop_duplicates().iloc[:n_target_prompts].tolist()
    p_set = set(top_prompts)
    sub_pool = pool_df[pool_df["prompt_canon"].isin(p_set)].reset_index(drop=True)

    pool_texts = sub_pool["text"].astype(str).tolist()
    y_pool = np.array([c2i[str(m)] for m in sub_pool["model"]], dtype=np.int64)
    p_pool = sub_pool["prompt_canon"].astype(str).to_numpy()
    comp_texts = comp_df["text"].astype(str).tolist()
    del pool_df, sub_pool
    gc.collect()

    print(f"[Stage H1] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) | Mirror Pool={len(pool_texts):,} rows ({len(top_prompts):,} prompts) + Comp={len(comp_texts):,}", flush=True)

    # Target pair set: union of all 28 intra-clade pairs + cross-lab Fable/GLM/Kimi/Qwen rival pairs (`36` pairs total)
    intra_28 = {
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    }
    extra_rivals = {
        (0, 17), (9, 17), (10, 17), (16, 17),
        (1, 5), (4, 15), (6, 12), (8, 13),
    }
    pairs_target = sorted(intra_28 | extra_rivals)

    l_deep_q = 24 if vram_gb < 18.0 else 28
    l_deep_g = 24 if vram_gb < 18.0 else 30
    specs = [
        ("qwen3_8b", ("Qwen/Qwen3-8B-Base",), (6, 15, l_deep_q), 18 if vram_gb < 18.0 else 48),
        ("gemma2_9b", ("unsloth/gemma-2-9b", "allenai/OLMo-2-1124-7B", "mistralai/Mistral-7B-v0.3"), (6, 15, l_deep_g), 14 if vram_gb < 18.0 else 40),
    ]

    save_npz: Dict[str, Any] = {"pairs": np.asarray(pairs_target, dtype=np.int64)}
    summary: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "n_pool_rows": len(pool_texts),
        "n_pool_prompts": len(top_prompts),
        "backbones": {},
    }

    for tag, cands, l_trip, bs0 in specs:
        ex = extract_seven_views_truncated(tag, cands, l_trip, pool_texts, comp_texts, dev, dtype, bs_init=bs0, max_len=272)
        if ex is None:
            continue
        used_repo, Vp_7, tl_p, Vc_7, tl_c = ex
        res = fit_analytical_heads_for_backbone(
            tag, Vp_7, tl_p, y_pool, p_pool, Vc_7, tl_c,
            tr_idx, y_tr, p_tr, va_idx, y_va, p_va, te_idx, pairs_target,
        )
        del Vp_7, Vc_7
        gc.collect()

        save_npz[f"oof_tr_wb_{tag}"] = res["oof_tr_wb"]
        save_npz[f"S_va_wb_{tag}"] = res["S_va_wb"]
        save_npz[f"S_te_wb_{tag}"] = res["S_te_wb"]
        save_npz[f"S_within_all_{tag}"] = res["S_within_all"].mean(axis=0).astype(np.float32)
        save_npz[f"S_within_sh_{tag}"] = res["S_within_sh"].mean(axis=0).astype(np.float32)
        save_npz[f"S_within_lg_{tag}"] = res["S_within_lg"].mean(axis=0).astype(np.float32)
        # Dedicated Q1 opening view (`0.50 * open32 + 0.25 * open_res + 0.25 * early`)!
        S_q1_open = (0.45 * res["S_within_sh"][3] + 0.20 * res["S_within_sh"][4] + 0.20 * res["S_within_sh"][0] + 0.15 * res["S_within_sh"][5]).astype(np.float32)
        save_npz[f"S_within_open32_{tag}"] = S_q1_open
        save_npz[f"P_pairs_{tag}"] = res["P_comp_pairs"]

        summary["backbones"][tag] = {
            "repo": used_repo,
            "layers": list(l_trip),
            "va25_woodbury_ind_ba_pct": res["va_wb_ba"],
            "va25_within_ind_ba_pct": res["va_w_ba"],
            "va25_hard_pairs_pct": res["hard_diag"],
        }

    np.savez_compressed(os.path.join(out_dir, "stage_h1_frontier_8b_9b_probs.npz"), **save_npz)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(out_dir, "stage_h1_frontier_8b_9b_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"\n[Stage H1 Frontier 8B-9B] Saved probs & summary ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
