# Transcript Archive Summary: Human Contributions & Conceptual Ownership

## Overview
This archive (`conversation_transcripts.zip`) contains the complete, sanitized research dialogues between the project author(s) and AI coding/research assistants (Claude Code for initial project scoping; Gemini 4 Neon via Antigravity IDE for Socratic modeling, debugging, and visualization). Administrative housekeeping turns (disclosure formatting, Drive uploads, local path checks), tool logs, and internal model reasoning are omitted.

**Authorship & Integrity Policy:** LLMs were permitted tools in MIE1517 and were used transparently as Socratic sounding boards, literature synthesizers, and code/visualization assistants. Every core research pivot, hypothesis, modeling decision, and empirical diagnosis originated from or was directed by the human author(s). All prose in the final submitted report is written directly by the human author(s) with zero AI-generated text.

---

## Human-Originated Ideas, Hypotheses & Key Scientific Pivots

1. **Direct Inspection of Intermediate Activations Over Black-Box Classifiers (Transcript 1, Nov 4-14)**
   - Initiated the project around probing intermediate hidden representations of a frozen open-weight LLM rather than relying on off-the-shelf text detectors or API prompting, explicitly tying the project to MIE1517's core themes of feature extraction and transfer learning.
   - Questioned small-sample limits (`N = 2,699`) early and drove the structured evaluation of auxiliary external data (`ntl_open_pool.parquet`) under strict `prompt_id`-grouped validation to prevent topic leakage.

2. **Residual-Stream Collinearity, Layer Deltas & Contextual Span Pooling (Transcript 2, Part 1)**
   - Proposed probing across network depth, then independently identified residual-stream collinearity across adjacent layers and proposed probing **block residual updates** ($\Delta h^{(\ell)} = h^{(\ell)} - h^{(\ell-1)}$) while flagging coordinate-basis collision risks in naive layer summation.
   - Proposed extending beyond flat token mean pooling to **sentence-level pooling**, selected **single-pass contextual span pooling (Mode B)** over independent sentence batching, and noted causal cross-sentence collinearity.
   - Proposed comparing **PCA vs. PLS** (fitted strictly inside validation folds) against learned low-dimensional bottlenecks (`128 -> 32` MLP), and established a disciplined regularization order (`dropout -> weight decay -> capacity / early stopping`).
   - Proposed two original auxiliary probes: a **length-weighted single-logit recurrent micro-signal model** (`03c_logit_lstm.py`) and a **Bayesian Markov chain** null baseline over latent regimes.

3. **Empirical Diagnosis of Base vs. Instruct & Early-Layer Focus (Transcript 2, Part 1)**
   - Interpreted the initial `Qwen3-0.6B` results (`Base L4 = 34.7%` > `Post-trained L4 = 32.2%` > `L28 = 26.0%`), hypothesizing that early blocks retain local structural/syntactic cues before deeper blocks normalize toward semantic next-token targets and before post-training compresses observer sensitivity.
   - Redirected the pipeline to `Qwen3-8B-Base`, early-depth striding (`DEPTH_FRACS = (0.14, 0.35, 0.65, 1.0)`), marginalized **6-lab family metrics**, and **Macro OvR AUROC**.

4. **Two-Stage Open Pool Warm-Start & Conceptual Steering into Mirror-SupCon (Transcript 2, Part 1)**
   - Observed that naive joint mixing of Community Open Pool passages yielded weak gains due to harness/prompt shift, and proposed **two-stage warm-start pretraining** (`Pool -> Real` low-LR fine-tuning), which immediately outperformed matched real-only scratch models (`43.1%` vs. `41.2%`).
   - Connected prior personal intuition on **conceptual steering ("subtracting the semantic shadow of the prompt")** with prompt-mirror pairs to propose **Mirror-SupCon** (`PromptBatchSampler` pulling cross-prompt positives and pushing same-prompt mirrors).
   - Diagnosed from empirical outputs that inter-lab separation was strong while **intra-lab sibling discrimination was the bottleneck**, and directed the shift to **Sibling-Weighted Mirror-SupCon** with aggressive close-clustering repulsion on the **complete-mirror pool** (`442 x 18 = 7,956` passages), lifting standalone neural accuracy to `44.4%` (`45.2%` late-fused `L5+L23`).

5. **21-Feature Stylometric Ablation & Orthogonal Blending (Transcript 2, Part 1)**
   - Skeptical of coarse `lm_head` distributional scalars (`12.7%` standalone) after reading the underlying detection literature, proposed testing explicit linguistic/statistical features with potential orthogonality to neural probes: specifically **MATTR (`window = 30, 50`) vs. raw TTR**, **sentence-length moments 1 through 4** (mean, std, skewness, excess kurtosis), word-length moments, and punctuation/Markdown rates (`em_dash`, dashes, `:`, `;`, `()`, quotes, `?/!`, newlines, lists, `**`, `#`).
   - Confirmed empirically that `em_dash_rate` (`F = 70.9`) and `MATTR-30/50` (`F = 9.5 / 8.8 > TTR`) carry genuine standalone signal (`23.8%` from 21 dims) and lift Qwen + Char TF-IDF log-probability blends (`65.6%` Qwen vs. TF-IDF disagreement).

6. **Pruning Feature Bloat, Analytical Shrinkage LDA & Router Restraint (Transcript 2, Part 1 & Part 2)**
   - Recognized that high-dimensional early concatenation (`40,982-D` Mode-B features; `8,192-D` `L5+L23`) inflated parameter count and variance, and initiated branch `exp/learned-router-dimred` to drop excess engineered metrics (`sent_std`, `close_open`, `d_mean`, `geom`, `lm_stats`), test **late fusion of early (`L5`) + mid-late (`L23`) layers**, evaluate **supervised dimensionality reduction (Ledoit-Wolf Shrinkage LDA)**, and test a learned router.
   - Recognized that simple **8-parameter OOF temperature calibration** (`49.0%` / `0.934` AUROC) beat heavier meta-routers (`48.8%` MLP gate, `46.8%` PLS stacker) and explicitly declined over-engineering larger routers.
   - Proposed and tested **truncated `L0..6` contrastive QLoRA** as a controlled comparison against frozen features, establishing that analytical within-class covariance whitening (`+13.2 pp` when applied on top of QLoRA) drives generalization and that keeping `Qwen3-8B-Base` frozen outperforms fine-tuning on `7.9k` passages.

7. **182k Full-Pool Scaling, Depth-vs-Data Inversion & AUROC-vs-Accuracy Synthesis (Transcript 2, Part 2)**
   - Directed the final scaling experiment over all **`182,226` deduplicated Community Open Pool passages** to test whether Mirror-SupCon closes the gap with Shrinkage LDA at scale:
     - Cracked the **Sibling Paradox** in Mirror-SupCon (`L23` `sib_gap` flipped from `-0.025` to `+0.096`, reaching `49.0% / 0.934` AUROC on a single backbone).
     - Uncovered **Depth-vs-Data Inversion**: `L5 > L23` at `2k-7.9k` ($n \lesssim d$, high shrinkage $\alpha^*$), reversing to `L23 > L5` at `45k-182k` ($n \gg d$, $\alpha^* \to 0$), pushing single-backbone frozen Shrinkage LDA (`0.4 L5 + 0.6 L23`) to **`57.2%` balanced accuracy / `0.952` 18-class AUROC / `0.960` 6-lab AUROC**.
   - Raised the central evaluation question (**why Macro OvR AUROCs reach `0.934-0.960` while 18-class argmax accuracy is `49-57%`**) and worked through the underlying statistics (effective degrees of freedom of Ledoit-Wolf $\alpha$ vs. 2.1M-param MLPs, OOD covariance generalization, error orthogonality, and sibling-clique AUROC bounds) in Socratic Q&A.
   - Conceptualized the **2D/3D PCA lab-vs-topic validation figures** (`06`, `07`, `09`) and the **32-passage animated live-routing demo** (`08_attribution_demo.gif`).

---

## Archive Contents (`conversation_transcripts.zip`)

| File Inside Zip | Scope | Role of Assistant |
| :--- | :--- | :--- |
| `README_TRANSCRIPTS_SUMMARY.txt` | This summary of human contributions & archive index (plaintext) | Structured disclosure index |
| `conversation_transcript_claude.txt` | Initial Kaggle `name-that-llm` scoping, baseline setup & attention-pooling theory (`Nov 4-14, 2026`, Claude Code, plaintext) | Literature/forum lookup, notebook setup, conceptual quizzes |
| `conversation_transcript_gemini_part1_modeling.txt` | Full modeling arc: probing, Mode-B, Pool warm-start, Stylometrics, Sibling-Weighted Mirror-SupCon, `exp/learned-router-dimred` (Shrinkage LDA + Router), QLoRA, PCA & GIF demo (`Nov-Dec 2026`, Gemini 4 Neon, plaintext; administrative tail omitted) | Socratic math checks, code/GPU engineering, debugging, plots |
| `conversation_transcript_gemini_part2_writeup.txt` | Conceptual synthesis, AUROC-vs-accuracy math, `182k` full-pool scaling & Depth Inversion, Full-Mirror QLoRA ablation, Socratic Q&A defense prep, and slide/visual alignment (`Dec 2026`, Gemini 4 Neon, plaintext) | Socratic Q&A, scaling scripts, publication figures |
| `conversation_transcript_gemini_part3_final.md` | Leak-free `55/25/20` untouched-test (`N = 558`) reevaluation, `8x–32x` Mirror-SupCon, Core-4 pruning, full-`182k` 3-layer LoRA check, qualitative error analysis & live 9-passage Jevons unseen-prompt test (`Dec 7–13, 2026`, Gemini 4 Neon) | Evaluation scripts, figures, LaTeX tables, live GPU inference |
