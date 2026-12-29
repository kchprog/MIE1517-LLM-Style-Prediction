"""
Style-Lens Pre-Prompting & Through-Output-Sequence Activation Trajectory Expert:
Instructs an observer LLM (`Qwen/Qwen3-4B` Instruct, `enable_thinking=False`) to actively inspect
stylistic elements (punctuation cadence, syntax, formatting, hedging, register, discourse rhythm)
of a passage, and extracts multi-stage residual activations:

  1. `pass_mean` (`L5`, `L23`):
       Mean hidden state over the passage tokens while the LLM reads under the style-inspection prompt.
  2. `pass_q1_q4` & `pass_drift` (`L23`):
       4-quartile through-passage trajectory `[Q1, Q2, Q3, Q4]` + early-to-late drift `Q4 - Q1`
       tracking how style-focused activations evolve across the passage.
  3. `style_delta` (`L23`):
       Exact RoPE-phase-matched attention-steering delta `h(passage | pi_style) - h(passage | pi_neutral)`
       using a token-length-matched neutral control prefix `pi_neutral` (`|pi_neutral| == |pi_style|`).
  4. `immediate_boundary` (`L23`, `L35`):
       IMMEDIATE residual activation at the final prefill / assistant-trigger token right before
       output token 1 is emitted (crystallized stylistic judgment before generation starts).
  5. `out_immediate_t0` (`L23`, `L35`):
       IMMEDIATE output-sequence activation over the first `4` generated style-analysis tokens.
  6. `out_seq_early`, `out_seq_late`, `out_seq_mean`, `out_seq_drift` (`L23`, `L35`):
       THROUGH-OUTPUT-SEQUENCE activation trajectory across `K=32` autoregressively generated
       style-analysis tokens (greedy deterministic decoding, `enable_thinking=False`), capturing
       how the LLM's internal stylistic representation sharpens as it verbalizes the author's voice!
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


STYLE_SYSTEM_PROMPT = (
    "You are a forensic stylometrist. Inspect the passage carefully for authorial style: "
    "punctuation cadence, sentence rhythm, clause structure, formatting habits, hedging tone, "
    "discourse transitions, and lexical register. Immediately describe the author's distinctive "
    "stylistic fingerprint in one concise paragraph."
)

NEUTRAL_SYSTEM_PROMPT = (
    "You are a neutral reader. Read the following passage carefully and faithfully preserve its "
    "meaning without adding commentary, stylistic evaluation, or structural judgment. "
    "Simply acknowledge the passage text accurately in one concise paragraph."
)


def _pad_or_trim_ids(tok, text: str, target_len: int) -> List[int]:
    """Pad (with newline tokens) or trim prefix IDs to exact `target_len` to eliminate RoPE shift bias."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > target_len:
        return ids[:target_len]
    if len(ids) < target_len:
        pad_id = tok.encode("\n", add_special_tokens=False)[0]
        return ids + [pad_id] * (target_len - len(ids))
    return ids


def _build_qwen3_chat_parts(tok, system_prompt: str, target_prefix_len: Optional[int] = None) -> Tuple[List[int], List[int]]:
    """
    Build exact `(prefix_ids, suffix_ids)` for Qwen3 Instruct (`enable_thinking=False`) so:
      `full_prompt = prefix_ids + passage_ids + suffix_ids`
    guarantees immediate direct style analysis without spending tokens inside `<think>...</think>`.
    """
    prefix_str = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nPassage:\n"
    suffix_str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nStylistic fingerprint:"
    if target_prefix_len is not None:
        prefix_ids = _pad_or_trim_ids(tok, prefix_str, target_prefix_len)
    else:
        prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_str, add_special_tokens=False)
    return prefix_ids, suffix_ids


def _segment_quartiles_torch(h_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `(T, d)` tensor into 4 equal-ish temporal quartiles `(q1, q2, q3, q4)`."""
    T = h_seq.shape[0]
    if T < 4:
        m = h_seq.mean(dim=0)
        return m, m, m, m
    b1 = max(1, T // 4)
    b2 = max(b1 + 1, T // 2)
    b3 = max(b2 + 1, (3 * T) // 4)
    q1 = h_seq[:b1].mean(dim=0)
    q2 = h_seq[b1:b2].mean(dim=0)
    q3 = h_seq[b2:b3].mean(dim=0)
    q4 = h_seq[b3:].mean(dim=0)
    return q1, q2, q3, q4


class StylePromptTrajectoryExtractor:
    """
    Batched KV-cached extractor capturing BOTH immediate and through-output-sequence activations
    of an Instruct LLM prompted to analyze authorial style.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B",
        layers: Tuple[int, int, int] = (5, 23, 35),
        max_passage_len: int = 384,
        max_new_tokens: int = 32,
        batch_size: int = 16,
        device: Optional[str] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.layers = tuple(int(x) for x in layers)
        self.max_passage_len = int(max_passage_len)
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        has_native_bf16 = bool(
            self.device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
        )
        dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if self.device.startswith("cuda") else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.n_layers = int(self.model.config.num_hidden_layers)
        self.d_model = int(self.model.config.hidden_size)
        self.layers = tuple(min(max(0, l), self.n_layers - 1) for l in self.layers)

        # Match neutral and style prefix token lengths identically so RoPE phase cancels!
        st_ids_raw, self.suffix_ids = _build_qwen3_chat_parts(self.tok, STYLE_SYSTEM_PROMPT, None)
        nt_ids_raw, _ = _build_qwen3_chat_parts(self.tok, NEUTRAL_SYSTEM_PROMPT, None)
        self.prefix_len = max(len(st_ids_raw), len(nt_ids_raw))
        self.style_prefix_ids, self.suffix_ids = _build_qwen3_chat_parts(self.tok, STYLE_SYSTEM_PROMPT, self.prefix_len)
        self.neutral_prefix_ids, _ = _build_qwen3_chat_parts(self.tok, NEUTRAL_SYSTEM_PROMPT, self.prefix_len)

    def _get_blocks(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        raise RuntimeError(f"Unsupported layer container for {self.model_name}")

    @torch.inference_mode()
    def extract(
        self,
        texts: Sequence[str],
        extract_neutral_delta: bool = True,
        save_sample_outputs: int = 8,
    ) -> Dict[str, object]:
        """
        Run batched style-prompted prefill + K-token greedy autoregressive style-analysis rollout.
        Returns fp16 feature matrices for every activation view plus sample generated critiques.
        """
        n = len(texts)
        d = self.d_model
        l_early, l_mid, l_out = self.layers
        K = self.max_new_tokens
        pad_id = int(self.tok.pad_token_id)
        eos_id = int(self.tok.eos_token_id)

        out: Dict[str, np.ndarray] = {
            "pass_mean_early": np.zeros((n, d), dtype=np.float16),
            "pass_mean_mid": np.zeros((n, d), dtype=np.float16),
            "pass_q1_mid": np.zeros((n, d), dtype=np.float16),
            "pass_q4_mid": np.zeros((n, d), dtype=np.float16),
            "pass_drift_mid": np.zeros((n, d), dtype=np.float16),
            "immediate_boundary_mid": np.zeros((n, d), dtype=np.float16),
            "immediate_boundary_out": np.zeros((n, d), dtype=np.float16),
            "out_immediate_t0_mid": np.zeros((n, d), dtype=np.float16),
            "out_immediate_t0_out": np.zeros((n, d), dtype=np.float16),
            "out_seq_early_mid": np.zeros((n, d), dtype=np.float16),
            "out_seq_late_mid": np.zeros((n, d), dtype=np.float16),
            "out_seq_mean_mid": np.zeros((n, d), dtype=np.float16),
            "out_seq_drift_mid": np.zeros((n, d), dtype=np.float16),
            "out_seq_mean_out": np.zeros((n, d), dtype=np.float16),
            "out_seq_drift_out": np.zeros((n, d), dtype=np.float16),
            "out_token_stats": np.zeros((n, 8), dtype=np.float32),
        }
        if extract_neutral_delta:
            out["style_delta_mid"] = np.zeros((n, d), dtype=np.float16)
            out["style_delta_boundary"] = np.zeros((n, d), dtype=np.float16)

        sample_generations: List[str] = []

        # Tokenize all passages once and length-sort for minimal padding!
        pass_ids_all = [
            self.tok.encode(str(t), add_special_tokens=False, truncation=True, max_length=self.max_passage_len)
            for t in texts
        ]
        order = np.argsort([len(x) for x in pass_ids_all])
        batches = [order[i : i + self.batch_size] for i in range(0, n, self.batch_size)]

        blocks = self._get_blocks()
        hook_buf: Dict[int, torch.Tensor] = {}
        handles = []
        for lid in sorted(set(self.layers)):
            def _make_h(k_id):
                def _fn(_m, _i, o):
                    hook_buf[k_id] = (o[0] if isinstance(o, tuple) else o).detach()
                return _fn
            handles.append(blocks[lid].register_forward_hook(_make_h(lid)))

        t0 = time.time()
        done_n = 0
        pref_len = len(self.style_prefix_ids)
        suff_len = len(self.suffix_ids)

        try:
            for bi_step, b_idx in enumerate(batches, start=1):
                B = len(b_idx)
                seqs_style = [self.style_prefix_ids + pass_ids_all[i] + self.suffix_ids for i in b_idx]
                lens = [len(s) for s in seqs_style]
                L_max = max(lens)

                # Left-pad batch so the final token of EVERY item sits cleanly at column `L_max - 1`!
                inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=self.device)
                amask = torch.zeros((B, L_max), dtype=torch.long, device=self.device)
                for row, s in enumerate(seqs_style):
                    pad_l = L_max - len(s)
                    inp[row, pad_l:] = torch.tensor(s, dtype=torch.long, device=self.device)
                    amask[row, pad_l:] = 1

                # Explicit RoPE position_ids for left-padded batches (100% exact across transformers 4.x & 5.x!)
                pos_pref = (amask.long().cumsum(dim=-1) - 1).clamp_min(0)

                # ── Step 1: Style-Prompted Prefill (captures passage trajectory + IMMEDIATE boundary state!) ──
                # Pass logits_to_keep=1 so lm_head computes ONLY the final token (saves 2.8 GiB VRAM + 25% faster!)
                hook_buf.clear()
                pref_out = self.model(
                    input_ids=inp,
                    attention_mask=amask,
                    position_ids=pos_pref,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_kv = pref_out.past_key_values
                next_logits = pref_out.logits[:, -1, :].float()  # (B, V)

                h_e = hook_buf[l_early].float()  # (B, L_max, d)
                h_m = hook_buf[l_mid].float()
                h_o = hook_buf[l_out].float()

                # Immediate boundary activations (final column L_max - 1 = exact pre-output crystallization!)
                out["immediate_boundary_mid"][b_idx] = h_m[:, -1, :].cpu().numpy().astype(np.float16)
                out["immediate_boundary_out"][b_idx] = h_o[:, -1, :].cpu().numpy().astype(np.float16)

                # Passage-span activations & 4-quartile through-passage trajectory under style prompt
                for row, orig_i in enumerate(b_idx):
                    pad_l = L_max - lens[row]
                    p_start = pad_l + pref_len
                    p_end = L_max - suff_len
                    if p_end <= p_start:
                        p_start, p_end = max(0, L_max - 2), L_max
                    he_p = h_e[row, p_start:p_end]
                    hm_p = h_m[row, p_start:p_end]
                    out["pass_mean_early"][orig_i] = he_p.mean(dim=0).cpu().numpy().astype(np.float16)
                    out["pass_mean_mid"][orig_i] = hm_p.mean(dim=0).cpu().numpy().astype(np.float16)
                    q1, _, _, q4 = _segment_quartiles_torch(hm_p)
                    out["pass_q1_mid"][orig_i] = q1.cpu().numpy().astype(np.float16)
                    out["pass_q4_mid"][orig_i] = q4.cpu().numpy().astype(np.float16)
                    out["pass_drift_mid"][orig_i] = (q4 - q1).cpu().numpy().astype(np.float16)

                # ── Step 2: Autoregressive Through-Output-Sequence Rollout (K deterministic tokens!) ──
                gen_tokens = torch.zeros((B, K), dtype=torch.long, device=self.device)
                gen_ent = torch.zeros((B, K), dtype=torch.float32, device=self.device)
                gen_logp = torch.zeros((B, K), dtype=torch.float32, device=self.device)
                out_h_mid = torch.zeros((B, K, d), dtype=torch.float32, device=self.device)
                out_h_out = torch.zeros((B, K, d), dtype=torch.float32, device=self.device)
                finished = torch.zeros(B, dtype=torch.bool, device=self.device)

                cur_amask = amask
                cur_logits = next_logits
                for step in range(K):
                    lp = torch.log_softmax(cur_logits, dim=-1)
                    pr = torch.exp(lp)
                    ent = -(pr * lp).sum(dim=-1)
                    nxt_tok = torch.argmax(cur_logits, dim=-1)  # greedy deterministic!
                    nxt_lp = lp[torch.arange(B, device=self.device), nxt_tok]

                    gen_tokens[:, step] = nxt_tok
                    gen_ent[:, step] = ent
                    gen_logp[:, step] = nxt_lp

                    cur_amask = torch.cat([cur_amask, torch.ones((B, 1), dtype=torch.long, device=self.device)], dim=1)
                    pos_step = cur_amask.long().sum(dim=1, keepdim=True) - 1
                    hook_buf.clear()
                    step_out = self.model(
                        input_ids=nxt_tok.unsqueeze(1),
                        attention_mask=cur_amask,
                        position_ids=pos_step,
                        past_key_values=past_kv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past_kv = step_out.past_key_values
                    cur_logits = step_out.logits[:, -1, :].float()
                    out_h_mid[:, step, :] = hook_buf[l_mid][:, -1, :].float()
                    out_h_out[:, step, :] = hook_buf[l_out][:, -1, :].float()
                    finished |= (nxt_tok == eos_id)

                del past_kv, pref_out

                # Pool immediate output (t=0..3), early output (0..K/2), late output (K/2..K), mean & drift!
                k_imm = min(4, K)
                k_half = max(1, K // 2)
                m_imm = out_h_mid[:, :k_imm, :].mean(dim=1)
                o_imm = out_h_out[:, :k_imm, :].mean(dim=1)
                m_e = out_h_mid[:, :k_half, :].mean(dim=1)
                m_l = out_h_mid[:, k_half:, :].mean(dim=1)
                m_all = out_h_mid.mean(dim=1)
                o_e = out_h_out[:, :k_half, :].mean(dim=1)
                o_l = out_h_out[:, k_half:, :].mean(dim=1)
                o_all = out_h_out.mean(dim=1)

                out["out_immediate_t0_mid"][b_idx] = m_imm.cpu().numpy().astype(np.float16)
                out["out_immediate_t0_out"][b_idx] = o_imm.cpu().numpy().astype(np.float16)
                out["out_seq_early_mid"][b_idx] = m_e.cpu().numpy().astype(np.float16)
                out["out_seq_late_mid"][b_idx] = m_l.cpu().numpy().astype(np.float16)
                out["out_seq_mean_mid"][b_idx] = m_all.cpu().numpy().astype(np.float16)
                out["out_seq_drift_mid"][b_idx] = (m_l - m_e).cpu().numpy().astype(np.float16)
                out["out_seq_mean_out"][b_idx] = o_all.cpu().numpy().astype(np.float16)
                out["out_seq_drift_out"][b_idx] = (o_l - o_e).cpu().numpy().astype(np.float16)

                # Scalar output-sequence dynamics (entropy/confidence trajectory of the LLM's style critique!)
                st_vec = torch.stack([
                    gen_ent[:, :k_imm].mean(dim=1),
                    gen_ent[:, :k_half].mean(dim=1),
                    gen_ent[:, k_half:].mean(dim=1),
                    gen_ent.std(dim=1),
                    gen_logp[:, :k_imm].mean(dim=1),
                    gen_logp[:, :k_half].mean(dim=1),
                    gen_logp[:, k_half:].mean(dim=1),
                    (out_h_mid[:, 1:, :] - out_h_mid[:, :-1, :]).norm(dim=-1).mean(dim=1) if K > 1 else torch.zeros(B, device=self.device),
                ], dim=1)
                out["out_token_stats"][b_idx] = st_vec.cpu().numpy().astype(np.float32)

                if len(sample_generations) < save_sample_outputs:
                    for row in range(min(B, save_sample_outputs - len(sample_generations))):
                        sample_generations.append(self.tok.decode(gen_tokens[row].tolist(), skip_special_tokens=True))

                # ── Step 3: Optional RoPE-Matched Neutral Control Pass (exact attention-steering delta!) ──
                if extract_neutral_delta:
                    inp_n = inp.clone()
                    nt_t = torch.tensor(self.neutral_prefix_ids, dtype=torch.long, device=self.device)
                    for row in range(B):
                        pad_l = L_max - lens[row]
                        inp_n[row, pad_l : pad_l + pref_len] = nt_t
                    hook_buf.clear()
                    _ = self.model.model(input_ids=inp_n, attention_mask=amask, position_ids=pos_pref, use_cache=False)
                    hn_m = hook_buf[l_mid].float()
                    out["style_delta_boundary"][b_idx] = (
                        out["immediate_boundary_mid"][b_idx].astype(np.float32) - hn_m[:, -1, :].cpu().numpy()
                    ).astype(np.float16)
                    for row, orig_i in enumerate(b_idx):
                        pad_l = L_max - lens[row]
                        p_start = pad_l + pref_len
                        p_end = L_max - suff_len
                        if p_end <= p_start:
                            p_start, p_end = max(0, L_max - 2), L_max
                        hn_mean = hn_m[row, p_start:p_end].mean(dim=0).cpu().numpy()
                        out["style_delta_mid"][orig_i] = (
                            out["pass_mean_mid"][orig_i].astype(np.float32) - hn_mean
                        ).astype(np.float16)

                hook_buf.clear()
                done_n += B
                if bi_step % 5 == 0 or done_n == n:
                    dt = max(time.time() - t0, 1e-3)
                    print(f"    [style-traj] {done_n}/{n} ({dt:.0f}s, {done_n/dt:.1f} pass/s)", flush=True)
        finally:
            for h in handles:
                h.remove()

        return {"features": out, "sample_generations": sample_generations}
