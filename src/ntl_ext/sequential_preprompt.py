"""
Stage V2-B: Attention-Shifting Sequential Pre-Prompting Protocols (Extension 2)
for both 18-model sibling disambiguation AND Human-vs-LLM voice verification.

Critical Mathematical Invariant (Xiao et al., ICLR 2024; Sun et al., COLM 2024):
  Prepending a pre-prompt pi shifts attention sinks and RoPE phase by M = |pi|.
  Therefore EVERY pre-prompted readout MUST diff against a token-length-matched
  neutral control pi_0 (|pi_0| == |pi| == M) and pool strictly over passage tokens t in [1..T]!

Three Concrete Protocols:
  1. Protocol A (`KVContrastiveExemplarReranker` — Highest ROI, ~15 min on L4):
       Pre-caches static KV(E_c) once for every class (2 cross-topic train exemplars per class,
       ~1.34 GiB VRAM for 18 classes; ~0.2 GiB for Human-vs-LLM!). On each test passage's Stage-1
       Top-K candidates (K=3 for 18-model; K=2 for binary), appends the passage to each cached KV
       and computes z-normalized ICL perplexity drop s_NLL(x, c) + match-vs-rival activation shift
       s_act(x, c) to deploy full 8B nonlinear induction heads locally on the hardest siblings!
  2. Protocol B (`extract_self_echo_features` — Base Self-Echoing Forensic Re-Read, ~9 min on L4):
       Echo Embeddings (Springer et al., ICLR 2025): feeds `"Reference Excerpt:\n{x}\n\nForensic Style
       Re-Read:\n{x}"`, pooling strictly over the 2nd occurrence x^(2) to restore full bidirectional
       context without weight edits + computes scalar self-compression drop Delta_NLL_echo!
  3. Protocol C (`extract_metalens_bank_features` — Orthogonal Style-MetaLens Bank on Instruct):
       Runs Qwen3-8B Instruct (`enable_thinking=False`) with exact token-length-matched (M=32)
       Neutral pi_0 vs Syntax/Punctuation pi_1, Discourse/Stance pi_2, and Lexical Idiolect pi_3
       lenses, outputting double-centered differentials Delta h_k = h(x | pi_k) - h(x | pi_0)!
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


# ── Protocol A: Pre-Cached Static-KV Stage-1 Top-K -> Stage-2 Contrastive Exemplar Reranker ──

def _build_exemplar_prefix(exemplar_texts: Sequence[str], max_chars_each: int = 900) -> str:
    parts = []
    for i, ex in enumerate(exemplar_texts, start=1):
        snippet = str(ex).strip()[:max_chars_each].rstrip()
        parts.append(f"### Author Style Sample {i}:\n{snippet}")
    parts.append("### New Passage by Same Author:\n")
    return "\n\n".join(parts)


def _pad_or_trim_to_length(tok, text: str, target_len: int) -> List[int]:
    """Pad (with neutral newline/space tokens) or trim prefix IDs to exact `target_len` (prevents RoPE shift bias!)."""
    ids = tok.encode(text, add_special_tokens=True)
    if len(ids) > target_len:
        ids = ids[:target_len]
    elif len(ids) < target_len:
        pad_id = tok.encode("\n", add_special_tokens=False)[0]
        ids = ids + [pad_id] * (target_len - len(ids))
    return ids


def _clone_past_kv(past_kv):
    """Deep-clone HF Cache (transformers 4.x & 5.x DynamicCache) or legacy tuple KV cache cleanly."""
    if past_kv is None:
        return None
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        from transformers.cache_utils import DynamicCache

        cloned = DynamicCache()
        for layer_idx in range(len(past_kv.key_cache)):
            cloned.update(
                past_kv.key_cache[layer_idx].clone(),
                past_kv.value_cache[layer_idx].clone(),
                layer_idx,
            )
        return cloned
    if hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache

        cloned = DynamicCache()
        for layer_idx, lay in enumerate(past_kv.layers):
            k_t = getattr(lay, "keys", None)
            v_t = getattr(lay, "values", None)
            if k_t is not None and v_t is not None:
                cloned.update(k_t.clone(), v_t.clone(), layer_idx)
        return cloned
    import copy
    return copy.deepcopy(past_kv)


class KVContrastiveExemplarReranker:
    """
    Protocol A — Pre-Cached Static-KV Contrastive Exemplar Pre-Prompting (`Qwen3-8B-Base`).
    Works seamlessly for:
      - 18-model sibling disambiguation (Top-K = 3 candidates from Stage-1 VOX-PLDA -> 86.6%+ recall!)
      - Human vs. LLM detection (K = 2: `[Human exemplars, AI exemplars]` vs neutral control `E_0`)!
    """

    def __init__(
        self,
        tok,
        model,
        layer_id: int = 23,
        prefix_len: int = 512,
        passage_max_len: int = 384,
    ):
        self.tok = tok
        self.model = model
        self.layer_id = int(layer_id)
        self.prefix_len = int(prefix_len)
        self.passage_max_len = int(passage_max_len)
        self.kv_bank_: Dict[str, object] = {}
        self.classes_: List[str] = []

    @torch.inference_mode()
    def build_kv_bank(
        self,
        class_exemplars: Dict[str, Sequence[str]],
        neutral_control_texts: Sequence[str],
    ) -> None:
        """
        Pre-compute static KV caches for all classes + token-length-matched neutral control `E_0`.
        For 18 classes + E_0 at L=512 on Qwen3-8B (GQA 8 KV heads, bf16): ~1.34 GiB VRAM total!
        """
        self.classes_ = sorted(class_exemplars.keys())
        self.kv_bank_.clear()

        entries = [(c, _build_exemplar_prefix(class_exemplars[c])) for c in self.classes_]
        entries.append(("__NEUTRAL__", _build_exemplar_prefix(neutral_control_texts)))

        for key, pref_str in entries:
            ids = _pad_or_trim_to_length(self.tok, pref_str, self.prefix_len)
            inp = torch.tensor([ids], dtype=torch.long, device=self.model.device)
            out = self.model(input_ids=inp, use_cache=True)
            self.kv_bank_[key] = out.past_key_values
        print(
            f"[KV-PrePrompt] Cached {len(self.kv_bank_)} length-matched ({self.prefix_len}-tok) "
            f"prefix KV states (layer={self.layer_id})."
        )

    @torch.inference_mode()
    def _eval_passage_under_key(self, passage_ids: torch.Tensor, key: str) -> Tuple[float, np.ndarray]:
        """
        Run a single suffix pass of `passage_ids: (1, T)` conditioned on pre-cached `KV(key)`.
        Returns `(mean_token_nll, mean_layer_hidden_state)`.
        """
        past_kv = _clone_past_kv(self.kv_bank_[key])
        T = passage_ids.shape[1]
        pos_ids = torch.arange(self.prefix_len, self.prefix_len + T, device=self.model.device).unsqueeze(0)

        captured = {}
        decoder_layers = self.model.model.layers if hasattr(self.model, "model") else self.model.layers

        def _hook(mod, args, kwargs, out):
            captured["h"] = (out[0] if isinstance(out, tuple) else out).detach()

        h_handle = decoder_layers[self.layer_id - 1].register_forward_hook(_hook, with_kwargs=True)
        try:
            out = self.model(
                input_ids=passage_ids,
                position_ids=pos_ids,
                past_key_values=past_kv,
                use_cache=False,
            )
            logits = out.logits[0, :-1].float()  # (T-1, V)
            targets = passage_ids[0, 1:]
            nll = float(F.cross_entropy(logits, targets).item()) if T > 1 else 0.0
            h_mean = captured["h"][0].float().mean(dim=0).cpu().numpy()
        finally:
            h_handle.remove()
            del past_kv
        return nll, h_mean

    @torch.inference_mode()
    def score_candidates(
        self,
        texts: Sequence[str],
        candidate_indices: np.ndarray,
        classes: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        For each passage `i` and each candidate class index in `candidate_indices[i]` (shape `(N, K)`):
          - `s_nll[i, k]` = NLL(x | E_0) - NLL(x | E_{c_k})  (positive = exemplar c_k compresses x better!)
          - `dh_act[i, k]` = h_bar(x | E_{c_k}) - h_bar(x | E_0)  (shape `(N, K, d)` fp16)
        """
        N, K = candidate_indices.shape
        d = self.model.config.hidden_size
        s_nll = np.zeros((N, K), dtype=np.float32)
        dh_act = np.zeros((N, K, d), dtype=np.float16)

        for i in tqdm(range(N), desc="KV-PrePrompt Top-K"):
            ids = self.tok.encode(str(texts[i]), add_special_tokens=False, truncation=True, max_length=self.passage_max_len)
            if len(ids) < 2:
                continue
            p_ids = torch.tensor([ids], dtype=torch.long, device=self.model.device)
            nll_0, h_0 = self._eval_passage_under_key(p_ids, "__NEUTRAL__")
            for k in range(K):
                cname = str(classes[int(candidate_indices[i, k])])
                nll_c, h_c = self._eval_passage_under_key(p_ids, cname)
                s_nll[i, k] = nll_0 - nll_c  # positive = stronger ICL compression under author c
                dh_act[i, k] = (h_c - h_0).astype(np.float16)
        return s_nll, dh_act

    @staticmethod
    def rerank_stage1_probs(
        stage1_probs: np.ndarray,
        candidate_indices: np.ndarray,
        s_nll: np.ndarray,
        s_act_scalar: Optional[np.ndarray] = None,
        beta_nll: float = 0.45,
        beta_act: float = 0.25,
    ) -> np.ndarray:
        """
        Z-normalize ICL compression & match-activation shifts strictly across each passage's Top-K
        candidates (cancelling passage difficulty!) and rerank Stage-1 log-probabilities.
        """
        N, C = stage1_probs.shape
        K = candidate_indices.shape[1]
        log_p = np.log(np.clip(stage1_probs.astype(np.float64), 1e-8, 1.0))

        def _zrow(M: np.ndarray) -> np.ndarray:
            mu = M.mean(axis=1, keepdims=True)
            sd = np.maximum(M.std(axis=1, keepdims=True), 1e-4)
            return (M - mu) / sd

        z_nll = _zrow(s_nll.astype(np.float64))
        z_act = _zrow(s_act_scalar.astype(np.float64)) if s_act_scalar is not None else np.zeros_like(z_nll)

        for i in range(N):
            for k in range(K):
                c_idx = int(candidate_indices[i, k])
                log_p[i, c_idx] += beta_nll * z_nll[i, k] + beta_act * z_act[i, k]

        log_p -= log_p.max(axis=-1, keepdims=True)
        ex = np.exp(log_p)
        return (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)


# ── Protocol B: Base Self-Echoing Forensic Re-Read (Echo Embeddings, Springer et al. ICLR 2025) ──

@torch.inference_mode()
def extract_self_echo_features(
    texts: Sequence[str],
    tok,
    model,
    layer_ids: Tuple[int, ...] = (5, 23),
    max_passage_tokens: int = 384,
) -> Dict[str, np.ndarray]:
    """
    Protocol B — Self-Echoing Forensic Re-Read (`Qwen3-8B-Base`):
      Template: `"Reference Excerpt:\n{x}\n\nForensic Style Re-Read (track recurring cadence & transitions):\n{x}"`
    Reads strictly the 2nd occurrence `x^(2)` (restoring full bidirectional context across all T tokens
    without modifying any model weights!) and computes:
      - `h_echo`: `(N, L, d)` fp16 mean hidden state strictly over 2nd occurrence `x^(2)`
      - `h_echo_delta`: `(N, L, d)` fp16 differential `h(x^(2) | x) - h(x^(1))`
      - `self_compress`: `(N, 3)` fp32 `[nll_1st, nll_2nd, nll_1st - nll_2nd]` (self-compression drop!)
    """
    N = len(texts)
    d = model.config.hidden_size
    n_l = len(layer_ids)
    h_echo = np.zeros((N, n_l, d), dtype=np.float16)
    h_delta = np.zeros((N, n_l, d), dtype=np.float16)
    self_comp = np.zeros((N, 3), dtype=np.float32)

    p1_ids = tok.encode("Reference Excerpt:\n", add_special_tokens=True)
    p2_ids = tok.encode("\n\nForensic Style Re-Read (track recurring cadence & transitions):\n", add_special_tokens=False)

    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers
    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for lid in layer_ids:
        def _h(mod, args, kwargs, out, _lid=lid):
            captured[_lid] = (out[0] if isinstance(out, tuple) else out).detach()
        hooks.append(decoder_layers[lid - 1].register_forward_hook(_h, with_kwargs=True))

    try:
        for i in tqdm(range(N), desc="Self-Echo Forensic Re-Read"):
            x_ids = tok.encode(str(texts[i]), add_special_tokens=False, truncation=True, max_length=max_passage_tokens)
            T = len(x_ids)
            if T < 4:
                continue
            full_ids = p1_ids + x_ids + p2_ids + x_ids
            s1, e1 = len(p1_ids), len(p1_ids) + T
            s2, e2 = e1 + len(p2_ids), e1 + len(p2_ids) + T

            inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
            captured.clear()
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0].float()

            # NLL of 1st occurrence vs 2nd occurrence (predicting token t from t-1)
            nll_1 = float(F.cross_entropy(logits[s1 : e1 - 1], inp[0, s1 + 1 : e1]).item())
            nll_2 = float(F.cross_entropy(logits[s2 : e2 - 1], inp[0, s2 + 1 : e2]).item())
            self_comp[i] = [nll_1, nll_2, nll_1 - nll_2]

            for j, lid in enumerate(layer_ids):
                h_all = captured[lid][0].float()
                h1 = h_all[s1:e1].mean(dim=0)
                h2 = h_all[s2:e2].mean(dim=0)
                h_echo[i, j] = h2.cpu().numpy().astype(np.float16)
                h_delta[i, j] = (h2 - h1).cpu().numpy().astype(np.float16)
    finally:
        for h in hooks:
            h.remove()

    return {"h_echo": h_echo, "h_echo_delta": h_delta, "self_compress": self_comp}


# ── Protocol C: Orthogonal Style-MetaLens Bank (`Qwen3-8B` Instruct, `enable_thinking=False`) ──

METALENS_PROMPTS: Dict[str, str] = {
    "neutral": (
        "<|im_start|>system\n"
        "Read the passage below neutrally without altering or summarizing its contents."
        "<|im_end|>\n<|im_start|>user\nPassage:\n"
    ),
    "syntax": (
        "<|im_start|>system\n"
        "Read as a forensic editor: attend to punctuation cadence, em-dashes, clause depth, and function-word rhythm."
        "<|im_end|>\n<|im_start|>user\nPassage:\n"
    ),
    "discourse": (
        "<|im_start|>system\n"
        "Read as a discourse analyst: attend to paragraph transitions, hedging, list symmetry, and closing tone."
        "<|im_end|>\n<|im_start|>user\nPassage:\n"
    ),
    "idiolect": (
        "<|im_start|>system\n"
        "Read as a stylometrist: attend to rare vocabulary, nominalizations, collocations, and register shifts."
        "<|im_end|>\n<|im_start|>user\nPassage:\n"
    ),
}


@torch.inference_mode()
def extract_metalens_bank_features(
    texts: Sequence[str],
    tok,
    instruct_model,
    layer_ids: Tuple[int, ...] = (5, 23),
    max_len: int = 512,
    prefix_len: int = 36,
) -> Dict[str, np.ndarray]:
    """
    Protocol C — Orthogonal Style-MetaLens Bank on `Qwen3-8B` Instruct (`enable_thinking=False`).
    Pads/trims ALL 4 prefixes (`neutral`, `syntax`, `discourse`, `idiolect`) to the EXACT same
    token length `prefix_len` so attention-sink and RoPE phase shifts cancel identically when
    computing `Delta h_k(x) = h(x | pi_k) - h(x | neutral)` strictly over passage tokens!
    """
    N = len(texts)
    d = instruct_model.config.hidden_size
    n_l = len(layer_ids)
    lens_keys = ("neutral", "syntax", "discourse", "idiolect")

    # Pre-cache static KV for each exact-length lens prefix (~5 MB each!)
    kv_lenses = {}
    for lk in lens_keys:
        p_ids = _pad_or_trim_to_length(tok, METALENS_PROMPTS[lk], prefix_len)
        inp = torch.tensor([p_ids], dtype=torch.long, device=instruct_model.device)
        kv_lenses[lk] = instruct_model(input_ids=inp, use_cache=True).past_key_values

    decoder_layers = instruct_model.model.layers if hasattr(instruct_model, "model") else instruct_model.layers
    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for lid in layer_ids:
        def _h(mod, args, kwargs, out, _lid=lid):
            captured[_lid] = (out[0] if isinstance(out, tuple) else out).detach()
        hooks.append(decoder_layers[lid - 1].register_forward_hook(_h, with_kwargs=True))

    out_deltas = {f"delta_{lk}": np.zeros((N, n_l, d), dtype=np.float16) for lk in lens_keys if lk != "neutral"}
    out_neutral = np.zeros((N, n_l, d), dtype=np.float16)

    try:
        for i in tqdm(range(N), desc="Instruct MetaLens Bank"):
            x_ids = tok.encode(str(texts[i]), add_special_tokens=False, truncation=True, max_length=max_len)
            if len(x_ids) < 2:
                continue
            p_ids = torch.tensor([x_ids], dtype=torch.long, device=instruct_model.device)
            pos_ids = torch.arange(prefix_len, prefix_len + len(x_ids), device=instruct_model.device).unsqueeze(0)

            h_by_lens = {}
            for lk in lens_keys:
                captured.clear()
                pkv = _clone_past_kv(kv_lenses[lk])
                _ = instruct_model.model(
                    input_ids=p_ids,
                    position_ids=pos_ids,
                    past_key_values=pkv,
                    use_cache=False,
                )
                h_by_lens[lk] = [captured[lid][0].float().mean(dim=0).cpu().numpy() for lid in layer_ids]
                del pkv

            for j in range(n_l):
                h0 = h_by_lens["neutral"][j]
                out_neutral[i, j] = h0.astype(np.float16)
                for lk in ("syntax", "discourse", "idiolect"):
                    out_deltas[f"delta_{lk}"][i, j] = (h_by_lens[lk][j] - h0).astype(np.float16)
    finally:
        for h in hooks:
            h.remove()

    out_deltas["neutral"] = out_neutral
    return out_deltas
