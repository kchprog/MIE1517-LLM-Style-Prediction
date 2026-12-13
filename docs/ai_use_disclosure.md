# AI Use Disclosure & Transcript Index

- **Assistants Used:** Gemini 4 Neon (Antigravity IDE) for Socratic conceptual/mathematical dialogue, literature review, code/GPU scaffolding, evaluation scripts, plotting, and LaTeX formatting; Claude Code (`2026-11-04`) for initial project scoping.
- **Authorship & Report Integrity:** As permitted by MIE1517 course policy, LLMs were used transparently as research and engineering assistants. All research directions, modeling decisions, empirical diagnoses, and final report prose were written directly by the project authors; LLM assistance in the report itself was restricted to verified tables, plots, LaTeX equation typesetting, and code cells (marked `# Code written with LLM Gemini 4 Neon` where applicable).

---

## Division of Contributions

**Author-Directed Hypotheses, Pivots & Decisions:**
- Framed the project around probing frozen intermediate LLM hidden states (`Qwen3-0.6B-Base` vs. post-trained; scaled to `Qwen3-8B-Base`) rather than black-box API detectors, diagnosing early-layer vs. deep-layer trade-offs (`L5` vs. `L23`).
- Designed strict prompt-grouped validation (`75/25`, later tightened to leak-free `55/25/20` with an untouched `N = 558` test set) and directed scaling onto the `182,226`-passage Community Open Pool.
- Proposed **Mirror-SupCon** (connecting conceptual prompt-shadow removal with Pangram-style mirror pairs) and aggressive intra-lab sibling repulsion (`8x–32x`), then pruned noisy features/MoE routers down to four clean core models (`TF-IDF`, `Frozen Qwen Linear`, `Mirror-SupCon`, and closed-form `Ledoit–Wolf Shrinkage LDA`).
- Directed the full-`182k` 3-layer LoRA completeness check (`0.027%` params), qualitative held-out error analysis, surface stylometry cross-check, and live 9-passage unseen-prompt (`Jevons paradox`) evaluation across 5 labs including 2 out-of-distribution next-generation models.

**LLM-Assisted Execution (Gemini 4 Neon / Claude Code):**
- **Socratic math & literature:** Surveyed attribution/detection references (`Huang et al., 2024`; `Jawahar et al., 2019`; `Xu & Zubiaga, 2025`; `Emi & Spero, 2024`; `Khosla et al., 2020`; `Ledoit & Wolf, 2004`), formalized sibling-clique AUROC bounds, Ledoit–Wolf whitening vs. hypersphere contrastive geometry, and typeset LaTeX variable tables.
- **Engineering & visualization:** Built local GPU extraction/training scripts, cached shard pipelines, `55/25/20` leak-free reevaluation runners, publication matplotlib diagrams (`docs/figures/`), and live single-pass inference runners.

---

## Sanitized Conversation Transcripts (`docs/`)

All substantive user–assistant dialogues (tool calls, tool outputs, internal reasoning, system/housekeeping turns, and personal identifiers/local paths omitted or sanitized):

1. `docs/conversation_transcript.md` — Initial scoping & baseline notebook setup (Claude Code, `2026-11-04`).
2. `docs/conversation_transcript_gemini_part1.md` — Multi-depth probing, Base vs. Instruct, stylometrics, Mirror-SupCon, Shrinkage LDA & dimensionality reduction (Gemini 4 Neon).
3. `docs/conversation_transcript_gemini_part2_writeup.md` — AUROC vs. accuracy synthesis, `182k` full-pool scaling, Depth-vs-Data inversion & presentation prep (Gemini 4 Neon).
4. `docs/conversation_transcript_gemini_part3_final.md` — Leak-free `55/25/20` reevaluation (`N = 558`), aggressive `32x` Mirror-SupCon, Core-4 pruning, 3-layer LoRA check, qualitative analysis & 9-passage live Jevons evaluation (Gemini 4 Neon).
