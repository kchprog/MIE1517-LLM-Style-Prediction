"""
Stage H3 — Tri-NonQwen `7B–8B` Frontier Base Council (`unsloth/Meta-Llama-3.1-8B` + `mistralai/Mistral-7B-v0.3`
+ `allenai/OLMo-2-1124-7B`) + Multi-Lineage Cholesky-Whitened `SetVoice` Set-Transformer
(`scripts/colab_stage_h3_tri_nonqwen_7b_8b_open_pool.py`).

Completes our Five-Lineage `7B–9B` Frontier Base Council alongside Stage H1 (`Qwen3-8B-Base` + `Gemma-2-9B`):
  1. Loads three genuinely independent non-Qwen, non-Google `7B–8B` frontier base families (`trust_remote_code=False`),
     surgically truncated on CPU to `L0..21` (`22` blocks -> `< 9.2 GB` resident VRAM on `14.6 GB` T4):
       - `llama31_8b`: `unsloth/Meta-Llama-3.1-8B` (`8.0B`, Meta `128,256` TikToken BPE)
       - `mistral_7b`: `mistralai/Mistral-7B-v0.3` (`7.2B`, Mistral `32,768` SentencePiece)
       - `olmo2_7b`  : `allenai/OLMo-2-1124-7B` (`7.3B`, AI2 `100,352` Dolma BPE + QK-Norm; fallback `ibm-granite/granite-3.3-8b-base`)
  2. Extracts 7 views (`early L5, middle L13, deep L21, open32, open_res = open32 - middle, role_func L5, role_punct L5`)
     across `1,080` complete 18-way Open Pool mirrors (`~19,440` rows) + `comp_2699`, with per-backbone checkpointing!
  3. Fits strictly on `Open Pool + tr55` (`0` `va25`/`te20` fit!):
       - Multi-View Woodbury Mirror PLDA (`+MAP`, passage-independent unary `|G| >= 1` safe!)
       - All-Length-Shrunk Length-Regime Within-Prompt PLDA (`All / Short / Long / Open32`)
       - `28,672-D` Exact Uncentered Dual-Gram Ridge Paired-Difference Fisher (`36` pairs)
       - Exact Cholesky-Whitened Within-Prompt `7 x 48-D = 336-D` coordinates per backbone (`3 x 336-D = 1,008-D`)
  4. Trains `MultiLineage_SetVoice` (`ctx_mlp` + `set_attn`, 2 pre-LN 4-head Equivariant Sibling Self-Attention blocks)
     on the `1,008-D` non-Qwen `7B–8B` Cholesky-whitened mirror representations (`0` `train.csv` rows in gradient descent!)
     and scores `tr55`, `va25`, and `te20` inside blind `LatentPromptClusterer` groups (`ARI = 1.0000`).
"""
from __future__ import annotations

from collections import defaultdict
import gc
import itertools
import json
import os
import re
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve
from sklearn.metrics import balanced_accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

if os.path.exists("/content/ntl_vox_v2.tar.gz"):
    os.makedirs("/content/NameThatLLM", exist_ok=True)
    with tarfile.open("/content/ntl_vox_v2.tar.gz", "r:gz") as tf:
        tf.extractall("/content/NameThatLLM")
sys.path.insert(0, "/content/NameThatLLM/src")

from ntl_ext.clade_helmert_and_length_engine import DEFAULT_SIBLING_CLADES
from ntl_ext.codex_prompt_permanent_and_interaction import LatentPromptClusterer, exact_subset_permanent_marginals
from ntl_ext.config_data import make_split_55_25_20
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
    v_sz = max(int(getattr(tok, "vocab_size", 0)), len(tok)) + 16
    is_func = np.zeros(v_sz, dtype=bool)
    is_punct = np.zeros(v_sz, dtype=bool)
    for tok_str, tid in tok.get_vocab().items():
        if tid < 0 or tid >= v_sz:
            continue
        if "Ċ" in tok_str or "\n" in tok_str or "<0x0A>" in tok_str:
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


def extract_seven_views_truncated(
    tag: str,
    repo_candidates: Sequence[str],
    layer_triplet: Tuple[int, int, int],
    pool_texts: List[str],
    comp_texts: List[str],
    dev: torch.device,
    dtype: torch.dtype,
    bs_init: int = 20,
    max_len: int = 264,
) -> Optional[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    l_early, l_mid, l_deep = layer_triplet
    tok, core, used_repo = None, None, None
    for repo in repo_candidates:
        try:
            print(f"\n[Stage H3 `{tag}`] Loading `{repo}` on CPU & truncating to L{l_deep} (trust_remote_code=False)...", flush=True)
            t_ld = time.time()
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "right"

            full_m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False)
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
    lu_f, lu_p = build_vocab_role_lookup(tok)
    is_func_t = torch.from_numpy(lu_f).to(dev)
    is_punct_t = torch.from_numpy(lu_p).to(dev)
    pad_id = int(tok.pad_token_id)

    def _run_corpus(texts: List[str], label: str) -> Tuple[np.ndarray, np.ndarray]:
        N = len(texts)
        t_c = time.time()
        id_seqs: List[np.ndarray] = []
        for i0 in range(0, N, 4096):
            enc = tok(texts[i0 : i0 + 4096], truncation=True, max_length=max_len, padding=False)
            id_seqs.extend([np.asarray(s, dtype=np.int32) for s in enc["input_ids"]])
        tok_lens = np.array([len(s) for s in id_seqs], dtype=np.int32)
        order = np.argsort(tok_lens, kind="mergesort")

        V_out = np.empty((7, N, d_hid), dtype=np.float16)
        cur_bs = bs_init
        ptr = 0
        last_log = time.time()

        with torch.inference_mode():
            while ptr < N:
                sl = order[ptr : min(ptr + cur_bs, N)]
                B = len(sl)
                max_t = ((max(max(int(tok_lens[i]) for i in sl), 4) + 7) // 8) * 8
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
                    hs = out.hidden_states
                    h_e = hs[l_early + 1].float()
                    h_m = hs[l_mid + 1].float()
                    h_d = hs[l_deep + 1].float()

                    pos = torch.arange(max_t, device=dev).unsqueeze(0)
                    lens_b = msk_t.sum(dim=1, keepdim=True)
                    valid_trim = (msk_t == 1) & ((pos >= 2) | (lens_b <= 3))
                    vt_f = valid_trim.unsqueeze(-1).float()
                    den_vt = torch.clamp(vt_f.sum(dim=1), min=1.0)

                    v_early = (h_e * vt_f).sum(dim=1) / den_vt
                    v_mid = (h_m * vt_f).sum(dim=1) / den_vt
                    v_deep = (h_d * vt_f).sum(dim=1) / den_vt

                    open_m = (msk_t == 1) & (pos >= 1) & (pos <= 33)
                    has_op = open_m.sum(dim=1, keepdim=True) >= 1
                    om_f = torch.where(has_op, open_m, msk_t == 1).unsqueeze(-1).float()
                    v_open32 = (h_m * om_f).sum(dim=1) / torch.clamp(om_f.sum(dim=1), min=1.0)
                    v_open_res = v_open32 - v_mid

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


def fit_analytical_and_whitened_subspace(
    tag: str,
    Vp_7: np.ndarray,
    tl_p: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    Vc_7: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    p_tr: np.ndarray,
    va_idx: np.ndarray,
    y_va: np.ndarray,
    p_va: np.ndarray,
    te_idx: np.ndarray,
    pairs_target: List[Tuple[int, int]],
    intra_28: List[Tuple[int, int]],
    d_sub: int = 48,
    n_cls: int = 18,
) -> Dict[str, Any]:
    tf0 = time.time()
    n_views, n_pool, d_hid = Vp_7.shape
    n_comp = Vc_7.shape[1]

    _, p_inv_p, p_cnt_p = np.unique(p_pool, return_inverse=True, return_counts=True)
    n_pg = len(p_cnt_p)
    p_tr_int = pd.factorize(p_tr)[0].astype(np.int64)

    by_pg: List[Dict[int, int]] = [dict() for _ in range(n_pg)]
    for i_row in range(n_pool):
        by_pg[int(p_inv_p[i_row])][int(y_pool[i_row])] = i_row

    S_within_all = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)
    S_within_sh = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)
    S_within_lg = np.zeros((n_views, n_comp, n_cls), dtype=np.float32)
    Zp_white = np.zeros((n_pool, n_views * d_sub), dtype=np.float16)
    Zc_white = np.zeros((n_comp, n_views * d_sub), dtype=np.float32)

    wb_oofs, wb_vas, wb_tes = [], [], []
    eye_d = np.eye(d_hid, dtype=np.float32)
    m_sh_p = tl_p <= 125
    m_lg_p = tl_p >= 135

    # Pre-index intra-28 paired row indices once for fast Cholesky subspace basis construction!
    p28_idx = []
    for ca, cb in intra_28:
        ia_l = [cm[ca] for cm in by_pg if ca in cm and cb in cm]
        ib_l = [cm[cb] for cm in by_pg if ca in cm and cb in cm]
        p28_idx.append((np.asarray(ia_l, dtype=np.int64), np.asarray(ib_l, dtype=np.int64)))

    for vi in range(n_views):
        Xp = Vp_7[vi].astype(np.float32)
        Xc = Vc_7[vi].astype(np.float32)
        spow75_l2_inplace(Xp)
        spow75_l2_inplace(Xc)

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

        ps = np.zeros((n_pg, d_hid), dtype=np.float32)
        np.add.at(ps, p_inv_p, Xp)
        Xw = Xp - (ps / np.maximum(p_cnt_p[:, None], 1.0).astype(np.float32))[p_inv_p]
        del ps

        def _solve_w(mask_sub: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            Sw_reg = Sw + np.float32(max(0.20 * tr_s, 1e-4)) * eye_d
            W_v = solve(Sw_reg, mu.T, assume_a="pos").astype(np.float32)
            return W_v, mu, Sw_reg

        W_all, _, Sw_reg = _solve_w(None)
        W_sh = (0.60 * _solve_w(m_sh_p)[0] + 0.40 * W_all) if int(m_sh_p.sum()) >= 1800 else W_all
        W_lg = (0.60 * _solve_w(m_lg_p)[0] + 0.40 * W_all) if int(m_lg_p.sum()) >= 1800 else W_all

        S_within_all[vi] = Xc @ W_all
        S_within_sh[vi] = Xc @ W_sh
        S_within_lg[vi] = Xc @ W_lg

        # Build exact `d_sub = 48`-D Cholesky-Whitened Within-Prompt Subspace (`17` class axes + `28` intra-clade axes + `3` residual)!
        mean_diffs = np.zeros((d_hid, len(intra_28)), dtype=np.float32)
        for j28, (ia_28, ib_28) in enumerate(p28_idx):
            if len(ia_28) >= 20:
                mean_diffs[:, j28] = (Xp[ia_28] - Xp[ib_28]).mean(axis=0, dtype=np.float64).astype(np.float32)
        W_p28 = solve(Sw_reg, mean_diffs, assume_a="pos").astype(np.float32)
        B_raw = np.hstack([W_all[:, :17], W_p28, np.random.default_rng(100 + vi).standard_normal((d_hid, 6)).astype(np.float32)])
        Q_b, _ = np.linalg.qr(B_raw.astype(np.float64), mode="reduced")
        Q_b = Q_b[:, :d_sub]
        Cov_sub = Q_b.T @ Sw_reg.astype(np.float64) @ Q_b + 1e-6 * np.eye(d_sub)
        L_chol = cholesky(Cov_sub, lower=True)
        P_wh = solve(L_chol, Q_b.T, lower=True).T.astype(np.float32)  # (d_hid, 48)
        mu_g = Xp.mean(axis=0, keepdims=True)
        Zp_white[:, vi * d_sub : (vi + 1) * d_sub] = ((Xp - mu_g) @ P_wh).astype(np.float16)
        Zc_white[:, vi * d_sub : (vi + 1) * d_sub] = (Xc - mu_g) @ P_wh

        Vp_7[vi] = Xp.astype(np.float16)
        Vc_7[vi] = Xc.astype(np.float16)
        del Xp, Xc, Xw, Sw_reg

    v_weights = np.array([0.16, 0.22, 0.26, 0.16, 0.10, 0.10], dtype=np.float64)
    oof_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_oofs)).astype(np.float32)
    S_va_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_vas)).astype(np.float32)
    S_te_wb = sum(w * (a - a.mean(-1, keepdims=True)) for w, a in zip(v_weights, wb_tes)).astype(np.float32)

    # 28,672-D Exact Uncentered Dual-Gram Ridge Paired-Difference Fisher standardized by RMS within-prompt difference!
    P_comp_pairs = np.zeros((n_comp, len(pairs_target)), dtype=np.float32)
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
        G_ab = np.zeros((n_ab, n_ab), dtype=np.float64)
        for vi in range(n_views):
            Dv = Vp_7[vi, ia_a].astype(np.float32) - Vp_7[vi, ib_a].astype(np.float32)
            G_ab += (Dv @ Dv.T).astype(np.float64)
        tr_g = float(np.trace(G_ab)) / float(n_ab)
        alpha_dual = solve(G_ab + (float(n_ab) * max(0.28 * tr_g, 1e-4)) * np.eye(n_ab, dtype=np.float64), np.ones(n_ab, dtype=np.float64), assume_a="pos")
        g_al = G_ab @ alpha_dual
        rms_diff = max(float(np.sqrt(np.mean(g_al * g_al))), 1e-6)
        al_f32 = alpha_dual.astype(np.float32)
        proj_c = np.zeros(n_comp, dtype=np.float64)
        for vi in range(n_views):
            Dv = Vp_7[vi, ia_a].astype(np.float32) - Vp_7[vi, ib_a].astype(np.float32)
            wv = Dv.T @ al_f32
            proj_c += (Vc_7[vi].astype(np.float32) @ wv).astype(np.float64)
        P_comp_pairs[:, kp] = (proj_c / rms_diff).astype(np.float32)

    va_wb_ba = float(balanced_accuracy_score(y_va, S_va_wb.argmax(1))) * 100.0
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

    print(f"=== [Stage H3 `{tag}` Fit in {time.time()-tf0:.1f}s] va25 WoodburyUnary={va_wb_ba:.2f}% | HardPairs={hard_diag} ===", flush=True)
    return {
        "oof_tr_wb": oof_wb,
        "S_va_wb": S_va_wb,
        "S_te_wb": S_te_wb,
        "S_within_all": S_within_all.mean(0).astype(np.float32),
        "S_within_sh": S_within_sh.mean(0).astype(np.float32),
        "S_within_lg": S_within_lg.mean(0).astype(np.float32),
        "S_within_open32": (0.45 * S_within_sh[3] + 0.20 * S_within_sh[4] + 0.20 * S_within_sh[0] + 0.15 * S_within_sh[5]).astype(np.float32),
        "P_comp_pairs": P_comp_pairs,
        "Zp_white": Zp_white,
        "Zc_white": Zc_white,
        "va_wb_ba": round(va_wb_ba, 2),
        "hard_diag": hard_diag,
    }


class MultiLineageSetVoice(nn.Module):
    """Equivariant Sibling Set-Transformer over Multi-Lineage (`Llama + Mistral + OLMo` `21 x 48-D = 1,008-D`) Views."""

    def __init__(self, mode: str, n_views: int, d_view: int = 48, d_model: int = 256, n_cls: int = 18) -> None:
        super().__init__()
        self.mode = mode
        self.n_views = n_views
        self.d_view = d_view
        self.v_projs = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_view), nn.Linear(d_view, 32), nn.GELU())
            for _ in range(n_views)
        ])
        d_cat = n_views * 32
        in_dim = 2 * d_cat + 3
        self.in_net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.15),
            nn.Linear(in_dim, 384),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(384, d_model),
            nn.LayerNorm(d_model),
        )
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=512, dropout=0.12, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ] if mode == "set_attn" else [])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_cls)

    def forward(self, z_bmd: torch.Tensor, tok_bm: torch.Tensor, valid_bm: torch.Tensor) -> torch.Tensor:
        B, M, _ = z_bmd.shape
        vf = valid_bm.unsqueeze(-1).float()
        cnt = torch.clamp(vf.sum(dim=1, keepdim=True), min=1.0)
        h_cat = torch.cat([self.v_projs[i](z_bmd[:, :, i * self.d_view : (i + 1) * self.d_view]) for i in range(self.n_views)], dim=-1) * vf
        h_mean = h_cat.sum(dim=1, keepdim=True) / cnt
        is_m = (cnt >= 1.5).float()
        dof = torch.sqrt(torch.clamp(cnt, min=2.0) / torch.clamp(cnt - 1.0, min=1.0))
        h_tilde = (h_cat - h_mean) * dof * is_m * vf
        lt = (torch.log(torch.clamp(tok_bm.float(), min=12.0)) - 4.85).unsqueeze(-1) * vf
        inv_t = (100.0 / torch.clamp(tok_bm.float(), min=16.0) - 0.85).unsqueeze(-1) * vf
        m_n = ((cnt - 10.0) / 8.0).expand(B, M, 1) * vf
        h = self.in_net(torch.cat([h_tilde, 0.30 * h_mean.expand(B, M, -1) * vf, lt, inv_t, m_n], dim=-1)) * vf
        if self.mode == "set_attn":
            pad_mask = ~valid_bm
            for blk in self.blocks:
                h = blk(h, src_key_padding_mask=pad_mask).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        s = self.head(self.ln_f(h) * vf)
        return s - s.mean(dim=-1, keepdim=True)


def train_multilineage_setvoice(
    Zp_all: np.ndarray,
    tl_p: np.ndarray,
    y_pool: np.ndarray,
    p_pool: np.ndarray,
    Zc_all: np.ndarray,
    tl_c: np.ndarray,
    comp_df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    y_va: np.ndarray,
    dev: torch.device,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t_sv = time.time()
    n_views = Zp_all.shape[1] // 48
    by_p: Dict[str, List[int]] = defaultdict(list)
    for i, pid in enumerate(p_pool):
        by_p[str(pid)].append(i)
    grp_list = [np.asarray(v, dtype=np.int64) for v in by_p.values() if len(v) >= 6]

    cl = LatentPromptClusterer(max_group_size=18)
    _, grps_tr, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[tr_idx].astype(str).tolist()))
    _, grps_va, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[va_idx].astype(str).tolist()))
    _, grps_te, _ = cl.cluster_from_affinity(cl.compute_affinity_matrix(comp_df["text"].iloc[te_idx].astype(str).tolist()))

    perms_k = {k: torch.tensor(list(itertools.permutations(range(k))), dtype=torch.long, device=dev) for k in (2, 3, 4)}
    cw_map = {"Fable_GLM_Kimi": 2.6, "Gemini_Family": 1.7, "GPT_Family": 1.7, "Claude_Opus_Sonnet": 1.1}

    out_arrs: Dict[str, np.ndarray] = {}
    sv_info: Dict[str, Any] = {}
    rng = np.random.default_rng(202603)

    for mode in ("ctx_mlp", "set_attn"):
        net = MultiLineageSetVoice(mode=mode, n_views=n_views, d_view=48, d_model=256, n_cls=18).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=2.5e-2)
        n_steps = 420
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=8e-5)
        net.train()
        B = 24
        for st in range(n_steps):
            picks = rng.choice(len(grp_list), size=B, replace=True)
            z_np = np.zeros((B, 18, Zp_all.shape[1]), dtype=np.float32)
            t_np = np.ones((B, 18), dtype=np.float32) * 100.0
            y_np = np.zeros((B, 18), dtype=np.int64)
            v_np = np.zeros((B, 18), dtype=bool)
            for b, gi in enumerate(picks):
                rows = grp_list[int(gi)].copy()
                rng.shuffle(rows)
                # 45% random partial-group thinning (`4..17` siblings) so partial clusters work cleanly!
                if rng.random() < 0.45 and len(rows) > 5:
                    keep_m = int(rng.integers(4, len(rows)))
                    rows = rows[:keep_m]
                rows = rows[:18]
                m = len(rows)
                z_np[b, :m] = Zp_all[rows].astype(np.float32)
                t_np[b, :m] = tl_p[rows].astype(np.float32)
                y_np[b, :m] = y_pool[rows]
                v_np[b, :m] = True

            zt = torch.from_numpy(z_np).to(dev)
            tt = torch.from_numpy(t_np).to(dev)
            yt = torch.from_numpy(y_np).to(dev)
            vt = torch.from_numpy(v_np).to(dev)

            opt.zero_grad(set_to_none=True)
            s = net(zt, tt, vt)
            vf = vt.reshape(-1)
            wq = torch.where(tt.reshape(-1)[vf] <= 110, 1.4, 1.0)
            l_row = (F.cross_entropy(s.reshape(-1, 18)[vf], yt.reshape(-1)[vf], reduction="none") * wq).sum() / wq.sum()

            col_l, cl_l, cl_w = [], [], []
            for b in range(B):
                vb = np.where(v_np[b])[0]
                c2r = {int(y_np[b, r]): int(r) for r in vb}
                if len(c2r) < 2:
                    continue
                pc = sorted(c2r.keys())
                pr = [c2r[c] for c in pc]
                sub_m = s[b, pr][:, pc]
                col_l.append(F.cross_entropy(sub_m.transpose(0, 1), torch.arange(len(pc), device=dev)))
                for cn, ct in DEFAULT_SIBLING_CLADES.items():
                    cin = [c for c in ct if c in c2r]
                    k = len(cin)
                    if k < 2:
                        continue
                    Bcl = s[b, [c2r[c] for c in cin]][:, cin]
                    pm = perms_k[k]
                    ci = torch.arange(k, device=dev).unsqueeze(0).expand(pm.shape[0], k)
                    sp = Bcl[pm, ci].sum(1)
                    cl_l.append((torch.logsumexp(sp, 0) - sp[0]) / float(k))
                    cl_w.append(cw_map.get(cn, 1.0))

            l_col = torch.stack(col_l).mean() if col_l else l_row
            if cl_l:
                wt = torch.tensor(cl_w, dtype=torch.float32, device=dev)
                l_cl = (torch.stack(cl_l) * (wt / wt.sum())).sum()
            else:
                l_cl = l_col
            loss = 0.30 * l_row + 0.15 * l_col + 0.55 * l_cl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            sched.step()

        net.eval()

        def _pred_sp(sp_idx: np.ndarray, grps: Sequence[Sequence[int]]) -> np.ndarray:
            S_o = np.zeros((len(sp_idx), 18), dtype=np.float32)
            Zs = Zc_all[sp_idx]
            ts = tl_c[sp_idx]
            with torch.no_grad():
                for g in grps:
                    ii = np.asarray(g, dtype=np.int64)
                    zt = torch.from_numpy(Zs[ii][None, :, :]).to(dev)
                    tt = torch.from_numpy(ts[ii].astype(np.float32)[None, :]).to(dev)
                    vt = torch.ones((1, len(ii)), dtype=torch.bool, device=dev)
                    S_o[ii] = net(zt, tt, vt)[0].cpu().numpy().astype(np.float32)
            return S_o

        out_arrs[f"S_tr_ml_{mode}"] = _pred_sp(tr_idx, grps_tr)
        out_arrs[f"S_va_ml_{mode}"] = _pred_sp(va_idx, grps_va)
        out_arrs[f"S_te_ml_{mode}"] = _pred_sp(te_idx, grps_te)

        ind_ba = float(balanced_accuracy_score(y_va, out_arrs[f"S_va_ml_{mode}"].argmax(1))) * 100.0
        pr_dp = np.zeros_like(y_va)
        from scipy.optimize import linear_sum_assignment
        for g in grps_va:
            ii = np.asarray(g, dtype=np.int64)
            M_g = exact_subset_permanent_marginals(out_arrs[f"S_va_ml_{mode}"][ii].astype(np.float64) / 2.0)
            rr, cc = linear_sum_assignment(-M_g)
            pr_dp[ii[rr]] = cc
        dp_ba = float(balanced_accuracy_score(y_va, pr_dp)) * 100.0
        sv_info[mode] = {"va25_ind_ba_pct": round(ind_ba, 2), "va25_dp_ba_pct": round(dp_ba, 2)}
        print(f"  [MultiLineage SetVoice `{mode}`] va25 Ind={ind_ba:.2f}% | Pass-1 DP={dp_ba:.2f}%!", flush=True)

    sv_info["elapsed_sec"] = round(time.time() - t_sv, 2)
    return out_arrs, sv_info


def main() -> None:
    t0 = time.time()
    out_dir = "/content/vox_full_results"
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "stage_h3_ckpt.npz")
    ckpt_json = os.path.join(out_dir, "stage_h3_ckpt.json")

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

    pool_pq = "/content/vox_full_cache/pool_full_index.parquet"
    assert os.path.exists(pool_pq), f"Missing {pool_pq}"
    pool_df = pd.read_parquet(pool_pq)

    n_target_prompts = 1080 if vram_gb < 18.0 else 2560
    top_prompts = pool_df["prompt_canon"].drop_duplicates().iloc[:n_target_prompts].tolist()
    sub_pool = pool_df[pool_df["prompt_canon"].isin(set(top_prompts))].reset_index(drop=True)
    pool_texts = sub_pool["text"].astype(str).tolist()
    y_pool = np.array([c2i[str(m)] for m in sub_pool["model"]], dtype=np.int64)
    p_pool = sub_pool["prompt_canon"].astype(str).to_numpy()
    comp_texts = comp_df["text"].astype(str).tolist()
    del pool_df, sub_pool
    gc.collect()

    intra_28 = sorted({
        (min(ct[u], ct[v]), max(ct[u], ct[v]))
        for ct in DEFAULT_SIBLING_CLADES.values()
        for u in range(len(ct)) for v in range(u + 1, len(ct))
    })
    extra_rivals = {(0, 17), (9, 17), (10, 17), (16, 17), (1, 5), (4, 15), (6, 12), (8, 13)}
    pairs_target = sorted(set(intra_28) | extra_rivals)

    specs = [
        ("llama31_8b", ("unsloth/Meta-Llama-3.1-8B", "ibm-granite/granite-3.3-8b-base"), (5, 13, 21), 20 if vram_gb < 18.0 else 48),
        ("mistral_7b", ("mistralai/Mistral-7B-v0.3", "ibm-granite/granite-3.3-8b-base"), (5, 13, 21), 20 if vram_gb < 18.0 else 48),
        ("olmo2_7b", ("allenai/OLMo-2-1124-7B", "ibm-granite/granite-3.3-8b-base"), (5, 13, 21), 20 if vram_gb < 18.0 else 48),
    ]

    save_npz: Dict[str, Any] = {"pairs": np.asarray(pairs_target, dtype=np.int64)}
    summary: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "n_pool_rows": len(pool_texts),
        "n_pool_prompts": len(top_prompts),
        "backbones": {},
    }
    if os.path.exists(ckpt_path) and os.path.exists(ckpt_json):
        with np.load(ckpt_path, allow_pickle=False) as ck:
            for k in ck.files:
                save_npz[k] = ck[k]
        with open(ckpt_json, "r", encoding="utf-8") as fj:
            summary = json.load(fj)
        print(f"[Stage H3] Resumed checkpoint with backbones={list(summary['backbones'].keys())}", flush=True)

    Zp_whites: List[np.ndarray] = []
    Zc_whites: List[np.ndarray] = []
    tl_p_ref: Optional[np.ndarray] = None
    tl_c_ref: Optional[np.ndarray] = None

    for tag, cands, l_trip, bs0 in specs:
        if tag in summary["backbones"] and f"Zp_white_{tag}" in save_npz:
            print(f"[Stage H3] Skipping already-checkpointed `{tag}`", flush=True)
            Zp_whites.append(save_npz[f"Zp_white_{tag}"])
            Zc_whites.append(save_npz[f"Zc_white_{tag}"])
            if "tl_p_ref" in save_npz:
                tl_p_ref = save_npz["tl_p_ref"]
                tl_c_ref = save_npz["tl_c_ref"]
            continue

        ex = extract_seven_views_truncated(tag, cands, l_trip, pool_texts, comp_texts, dev, dtype, bs_init=bs0, max_len=264)
        if ex is None:
            continue
        used_repo, Vp_7, tl_p, Vc_7, tl_c = ex
        if tl_p_ref is None:
            tl_p_ref, tl_c_ref = tl_p, tl_c
            save_npz["tl_p_ref"] = tl_p
            save_npz["tl_c_ref"] = tl_c

        res = fit_analytical_and_whitened_subspace(
            tag, Vp_7, tl_p, y_pool, p_pool, Vc_7,
            tr_idx, y_tr, p_tr, va_idx, y_va, p_va, te_idx,
            pairs_target, intra_28, d_sub=48,
        )
        del Vp_7, Vc_7
        gc.collect()

        save_npz[f"oof_tr_wb_{tag}"] = res["oof_tr_wb"]
        save_npz[f"S_va_wb_{tag}"] = res["S_va_wb"]
        save_npz[f"S_te_wb_{tag}"] = res["S_te_wb"]
        save_npz[f"S_within_all_{tag}"] = res["S_within_all"]
        save_npz[f"S_within_sh_{tag}"] = res["S_within_sh"]
        save_npz[f"S_within_lg_{tag}"] = res["S_within_lg"]
        save_npz[f"S_within_open32_{tag}"] = res["S_within_open32"]
        save_npz[f"P_pairs_{tag}"] = res["P_comp_pairs"]
        save_npz[f"Zp_white_{tag}"] = res["Zp_white"]
        save_npz[f"Zc_white_{tag}"] = res["Zc_white"]
        Zp_whites.append(res["Zp_white"])
        Zc_whites.append(res["Zc_white"])

        summary["backbones"][tag] = {
            "repo": used_repo,
            "layers": list(l_trip),
            "va25_woodbury_ind_ba_pct": res["va_wb_ba"],
            "va25_hard_pairs_pct": res["hard_diag"],
        }
        np.savez_compressed(ckpt_path, **save_npz)
        with open(ckpt_json, "w", encoding="utf-8") as fj:
            json.dump(summary, fj, indent=2)

    if len(Zp_whites) >= 2 and tl_p_ref is not None and tl_c_ref is not None:
        Zp_ml = np.hstack(Zp_whites)
        Zc_ml = np.hstack(Zc_whites)
        sv_arrs, sv_info = train_multilineage_setvoice(
            Zp_ml, tl_p_ref, y_pool, p_pool, Zc_ml, tl_c_ref, comp_df, tr_idx, va_idx, te_idx, y_va, dev
        )
        save_npz.update(sv_arrs)
        summary["multilineage_setvoice"] = sv_info

    # Strip temporary bulky Zp_white/Zc_white arrays before saving final lightweight probs file!
    final_npz = {k: v for k, v in save_npz.items() if not (k.startswith("Zp_white_") or k.startswith("Zc_white_") or k in ("tl_p_ref", "tl_c_ref"))}
    np.savez_compressed(os.path.join(out_dir, "stage_h3_tri_nonqwen_7b_8b_probs.npz"), **final_npz)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(out_dir, "stage_h3_tri_nonqwen_7b_8b_summary.json"), "w", encoding="utf-8") as fj:
        json.dump(summary, fj, indent=2)
    print(f"\n[Stage H3 Tri-NonQwen 7B-8B + MultiLineage SetVoice] COMPLETE ({summary['elapsed_sec']}s)!", flush=True)


if __name__ == "__main__":
    main()
