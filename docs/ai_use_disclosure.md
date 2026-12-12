# AI Use Disclosure & Conceptual Collaboration Log

- **Assistant / Model Used:** Gemini 4 Neon (via Antigravity IDE); initial scoping session with Claude Code (`2026-11-04`).
- **Collaboration Protocol:** Socratic dialogue for conceptual, mathematical, and modeling exploration; hands-on assistance for literature synthesis, code scaffolding, GPU systems engineering, debugging, and figure/outline generation. All AI-authored notebook cells and scripts are marked at the top with `# Code written with LLM Gemini 4 Neon`.
- **Report Authorship & Zero-AI-Prose Policy:** Although LLMs are permitted tools in this course and disclosed transparently (including a one-sentence disclosure in the report introduction noting LLM use for conceptual exploration), **no AI-generated prose is included in the final submitted report**. Final writing scaffolds (`docs/final_submission_outline.md`) were deliberately restricted to verified statistics, tables, typeset equations, and APA 7th references so all report prose is written directly by the author(s).

---

## 1. Division of Conceptual Contributions

### Author-Initiated Directions, Hypotheses & Design Choices
- **Overall project pivot & goals:** Proposed a multi-signal (text-only) AI detection and **few-shot open-model attribution** direction (with interpretability as secondary goal), exploring latent-space structure and autoregressive/RLHF/decoding tells (`top-k`, sampling) beyond standard LLM-to-LLM distributional training.
- **Micro-level recurrent probe:** Proposed applying an LSTM/RNN to per-sentence / per-token distributional signals—specifically proposing the heavy-inductive-assumption **"one logit per passage, weighted by length"** formulation.
- **Probabilistic Markov / Bayesian baseline:** Proposed testing a probabilistic Markov chain over latent vectors (with Bayesian transition probabilities and clustering) to isolate autoregressive signatures independent of the full text.
- **Bigger-Qwen MLP extension:** Designed the **Qwen 7B/8B 2-layer `128 -> 32` MLP** extension on the full Kaggle `name-that-llm` dataset.
- **Multi-layer & sequence encoding deductions (via Socratic dialogue):**
  - Proposed probing across all layers (initially considering ElasticNet), then identified the residual-stream collinearity problem and proposed probing **block residual updates** ($\Delta h^{(\ell)} = h^{(\ell)} - h^{(\ell-1)}$) as well as the coordinate-basis collision risk of naive scalar layer addition.
  - Proposed **sentence batching** beyond token mean pooling, selected **contextual single-pass span pooling (Mode B)** over independent sentence batching, and noted causal cross-sentence collinearity.
  - Proposed comparing **PCA vs. PLS** (fitted strictly inside validation folds) vs. learned bottlenecks, and ordering regularization (`dropout -> weight decay -> reduced expressiveness / early stopping`).
- **Empirical diagnosis of real Colab results (`9bcb9b7`):** Hypothesized that `Qwen3-0.6B-Base` Layer 4 beat post-trained and deeper layers because early blocks retain local structural signal before deep blocks add autoregressive semantic variance; initiated the shift toward early depth fractions (`~14%`), `Base` checkpoints, model-family (`lab`) metrics, AUROC, and standard-split train/val learning curves.
- **Instruct-model exploration:** Raised the question of whether an Instruct model could summarize passages for classification, and recognized during discussion why literal summarization erases surface style while prompted last-token states mirror task-steered attention.
- **Open Pool diagnosis & warm-start idea:** Observed that joint training with the large community Open Pool had yielded limited gains so far, and proposed **two-stage warm-start ("pre-finetuning")** on the Open Pool followed by fine-tuning on the cleaner real training split.
- **Conceptual steering $\to$ Mirror-Contrastive learning:** Connected prior personal experiments in conceptual steering ("subtracting out the semantic shadow of the question") with Pangram-style mirror pairs to propose **Mirror-SupCon** (`SupCon` with same-prompt hard negatives and cross-prompt positives) on `train.csv`.
- **Pruning feature bloat & classical simplification (`exp/learned-router-dimred`):** Pushed to drop noisy engineered blocks (`sent_std`, `close_open`, `d_mean`, `geom`, `lm_stats`) down to a clean 4-signal core (`L5`, `L23`, `Char TF-IDF`, `21-dim Style`), evaluate dimensionality reduction (`PCA-256` vs. closed-form **Ledoit-Wolf Shrinkage LDA**), and reject over-parameterized meta-routers in favor of minimal, leak-free calibration.
- **Socratic conceptual & mathematical inquiries shaping the final synthesis:**
  - Raised the central evaluation paradox—*why Macro OvR AUROCs remain very high (`0.9339` 18-class, `0.9468` 6-lab) while 18-class argmax balanced accuracy is modest (`49.0%`)*—driving the geometric explanation for the final report and presentation.
  - Requested a plain-English, jargon-free walkthrough of the final 4-expert + 8-parameter calibrated system to verify conceptual alignment before drafting slides and teammate handoff notes.
  - Probed the direct comparison between **Ledoit-Wolf Shrinkage LDA** and **Mirror-SupCon**, specifically asking the out-of-distribution generalization question: *on truly held-out topic domains/genres (beyond unseen prompts from the same distribution), would SupCon be stronger or weaker than Shrinkage LDA?*
  - Rejected expanding into larger multi-expert routers and directed a focused final scaling test: **extracting and pretraining Mirror-SupCon on the full deduplicated Community Open Pool (`~182k` passages)** to test whether substantially larger pool scale narrows the gap with closed-form Shrinkage LDA.
  - Guided the distillation of technical logs into a concise `<8`-minute, 10-slide presentation scaffold (starting from dataset structure and split hygiene) and a point-form teammate handoff writeup.

### LLM-Assisted Conceptual Formalizations, Literature Grounding & Engineering (Gemini 4 Neon)
- **Literature synthesis (2023–2026):** Surveyed and mapped existing detection/attribution literature (Binoculars, Fast-DetectGPT, FourierGPT, Lastde/Lastde++, BiScope, Intrinsic Dimension/PHD, Text Fluoroscopy, RepreGuard, Steer-to-Detect, Gemma Scope / diff-SAEs, Xu & Zubiaga 2025 on RLHF detectability, Sun et al. 2025/2026 on Top-$k$ theory, Papadopoulos et al. *Arrows of Time for LLMs*, Pangram Labs Emi & Spero `arXiv:2402.14873` on synthetic mirrors & hard-negative mining, and modern text clustering pipelines `UMAP -> HDBSCAN`, Spherical $k$-Means, von Mises–Fisher mixtures, and topic-vs-style confounding).
- **Mathematical formalizations:**
  - Formalized the four-view **Factorized Mechanistic Probing** concept (autoregressive causality/logit-lens, Base-vs-Instruct KL-RLHF soft advantage $\Delta \ell_t = \frac{1}{\beta}A^*$ & residual delta $\delta^{(\text{align})}_\ell$, censored-tail rank-survival curves, and effective rank / trajectory geometry) with Ledoit-Wolf shrinkage Mahalanobis prototypes for open-set few-shot attribution.
  - Added **Gram–Schmidt orthogonalization** ($\delta^\perp_\ell$) and basis-alignment cosine diagnostics ($\bar{c}_\ell$) to distinguish angular post-training shifts from radial norm scaling.
  - Formalized the **Dirichlet–Categorical Bayesian Markov chain** (plus stationary-weighted KL divergence clustering and continuous $\mathrm{VAR}(1)$) and noted that clustering *distributional uncertainty regimes* $u_t$ avoids topic leakage compared to clustering raw hidden states.
  - Formalized **Mode B discourse geometry** on unit-normalized sentence trajectories: step sizes $\|\Delta \hat{e}_m\|$, turning cosine $\cos(\Delta \hat{e}_m, \Delta \hat{e}_{m-1})$ inside the local 2D plane around $\mathbb{R}^d$'s $90^\circ$ orthogonality baseline, tortuosity $\tau$, essay-bow loop return $r_{\text{loop}}$, closing-minus-opening shift $e_{\text{close}} - e_{\text{open}}$, and effective rank $\mathrm{erank}(H)$.
  - Formalized multiclass **PLS-DA** rank bounds ($\le C-1$ on one-hot $Y$), marginalized lab-family probabilities ($P(\text{lab}=g \mid x) = \sum_{m \in g} P(\text{model}=m \mid x)$), **Prompted Last-Token Probing (Method 3)** for Instruct models, **Prompt-Shadow Nullspace Erasure** ($I - U_{\text{topic}} U_{\text{topic}}^\top$), and **Prompt-Grouped Mirror-SupCon** on the unit hypersphere $\mathbb{S}^{31}$ (Wang & Isola alignment/uniformity, norm-hacking prevention, and SimCLR intermediate-layer transfer).
  - **Socratic mathematical & conceptual synthesis:**
    - Derived the **sibling-clique AUROC bound** ($\frac{15}{17}(1.0) + \frac{2}{17}(0.5) = 0.9412$ theoretical OvR AUROC vs. $33.3\%$ within-clique argmax for 3 indistinguishable intra-lab siblings across 6 labs), paired with column-wise ranking vs. 17-way joint-maximum analysis, short-passage token budgets, and logit temperature calibration to explain the `0.9339` AUROC vs. `49.0%` accuracy gap.
    - Contrasted **Ledoit-Wolf Shrinkage LDA** vs. **Mirror-SupCon** geometrically: closed-form global $\Sigma_W^{-1}$ whitening (which implicitly exploits balanced mirror prompts and avoids overfitting at $N=2{,}015$, but leaves orthogonal unseen-genre directions un-suppressed) vs. bounded unit-hypersphere contrastive learning (explicit mirror pairing, nonlinear genre adaptability, open-set prototype capability, higher variance at small $N$).
    - Interpreted the learned 8-parameter OOF combiner (`w=[0.168, 0.255, 0.427, 0.149]`, `T=[0.696, 0.728, 0.483, 0.606]`), noting that `T_TFIDF = 0.483` primarily rescales flatter L2-normalized TF-IDF probabilities to match Shrinkage LDA's logit range while `L5` and `L23` split the correlated backbone vote.
- **Summarization, Communication & Presentation Scaffolding:**
  - Synthesized frozen experiment logs, architecture diagrams, and branch code into plain-English explanations, a `<8`-minute 10-slide presentation scaffold (with Slide 2 dataset content and speaker notes), and a structured point-form teammate handoff writeup (`docs/teammate_writeup.md`) strictly grounded in verified metrics and figure inventories.
- **Systems, Hardware & Debugging:**
  - Estimated Colab T4 vs. L4 vs. TPU FLOPs/VRAM and flagged compute-bound `bitsandbytes` NF4 dequantization slowdowns, 4-bit hidden-state degradation vs. INT8 / native BF16, `use_cache=False`, forward hooks vs. `output_hidden_states=True`, and PyTorch/XLA variable-length recompilation stalls.
  - Diagnosed the scikit-learn `MLPClassifier(early_stopping=True)` `TypeError: ufunc 'isnan' not supported` crash on string labels (`LabelEncoder` fix).
  - Caught and fixed float32 precision loss in `ortho_delta` on high-norm layers, `PLSRegression` `float64 -> float32` PyTorch dtype mismatch, stale shard filenames across `DEPTH_FRACS` edits, and the cell-deletion length bug in `.dev/build_and_test.py`.

---

## 2. Ideas Considered, Deferred, or Rejected (Discussion Record)

| Idea Discussed | Status | Reason / Takeaway |
| :--- | :--- | :--- |
| **ElasticNet across all concatenated layers** | Considered & refined | ~140k features with heavy residual collinearity; coordinate-wise $\ell_1/\ell_2$ smears across layers. Refined to strided block residual updates $\Delta h^{(\ell)}$ + Group Lasso / in-fold PLS-DA. |
| **Independent sentence batching (Mode A)** | Considered & deferred | Loses cross-sentence autoregressive context; **Mode B** (single causal pass $\to$ sentence-span pooling) selected instead. |
| **Literal Instruct content summarization $\to$ classify** | Considered & rejected | Acts like a paraphrasing attack, rewriting text into the observer's voice and erasing source lexical/sampling cues. |
| **Style-Prompted Instruct Last-Token Probing (Method 3)** | Planned / future work | Uses Instruct's final prompt token (`:`) as a zero-decoding task-steered attention pooler; expected to peak deeper (~60–85%) to complement early Base (~14%). |
| **Closed-form Prompt-Shadow Nullspace Erasure ($I - U_{\text{topic}} U_{\text{topic}}^\top$)** | Considered & deferred | With ~112 training prompts in $\mathbb{R}^{4096}$, $\mathrm{rank}(\Sigma_{\text{topic}}) \le 112$ misses unseen test-topic directions. |
| **Full 4-view FMP (Gemma Scope SAEs + ModernBERT bidirectional probe)** | Proposed / future work | Documented in research proposal; deferred while validating core Qwen-8B Base, Mode B discourse, and Mirror-SupCon on Colab. |
| **Bayesian Distributional-Regime Markov Chain** | Discussed / not yet coded | Clean 1st-order Markov null baseline against the micro-signal BiLSTM (`A_LSTM - A_Markov`). |
| **Open Pool two-stage warm-start** | Completed & validated | Pretraining on Community Open Pool then fine-tuning on clean `tr_idx` outperformed matched scratch (`0.4313` vs. `0.4123` MLP; `0.4444` Stage 2b Joint SupCon). |
| **Mirror-SupCon (`PromptBatchSampler` + sibling-weighted mirror loss on $\mathbb{S}^{31}$)** | Completed (`7,956` mirrors) + full `182k` scaling test | Cleanly inverted cross-prompt topic bias (`mirror_gap > 0`, `0.4518` L5+L23 late fusion) and surfaced the `sib_gap < 0` intra-lab sibling diagnostic; final `~182k` full-pool pretraining test launched to check data-scale limits. |
| **Clean 4-signal core + Ledoit-Wolf Shrinkage LDA + 8-param OOF blend** | Adopted as final model | Dropping noisy engineered features and whitening `L5`/`L23` analytically via Shrinkage LDA (`0.4678` / `0.6805` lab) + 8-param OOF temperature calibration reached `0.4898` bal_acc / `0.9339` AUROC (`0.6807` / `0.9468` lab). |
| **Complex / input-conditioned meta-routers** | Evaluated & kept as diagnostic only | Input-conditioned MLP router (`0.4883`) confirmed longer passages shift trust from `TF-IDF` (`0.604 -> 0.477`) to `L5+L23` (`0.280 -> 0.424`), but slightly trailed the simpler 8-param static blend (`0.4898`) on AUROC and variance; larger routers explicitly declined. |

---

## 3. Code & Documentation Attribution Inventory

- **Cells authored with LLM Gemini 4 Neon (marked in-file and in `name_that_llm.ipynb`):**
  - `.dev/cells/03b_base_vs_instruct.py` *(paused/commented run, helper active)*
  - `.dev/cells/03c_logit_lstm.py` *(paused/commented run, helpers active)*
  - `.dev/cells/09a_qwen7b_setup.py`
  - `.dev/cells/09b_discourse_extract.py`
  - `.dev/cells/09c_mlp_defs.py`
  - `.dev/cells/09d_qwen7b_run.py`
  - `.dev/cells/09e_pool_pretrain_grid.py` *(two-stage Community Open Pool pretraining + AdamW fine-tuning grid with `CosineAnnealingLR` and matched scratch comparison)*
  - `.dev/cells/10_mirror_supcon.py` *(implemented with Gemini 4 Neon upon request after Socratic co-design of prompt-grouped batching, weighted mirror margin, and hypersphere vs. Euclidean geometry; wrapped in `run_mirror_supcon_arm()`)*
  - `.dev/cells/10b_stylo_tfidf_blend.py` *(21-feature stylometric ablation — TTR, MATTR-30/50, sentence-length moments 1–4, word-length moments, punctuation/Markdown rates — plus Qwen + Char TF-IDF log-probability blends)*
  - `.dev/cells/11_main.py` *(single `main()` driver calling `run_qwen_probe_arm()`, `run_pool_pretrain_arm()`, `run_mirror_supcon_arm()`, and `run_stylo_blend_arm()`)*
- **Non-destructive maintenance & documentation edits by Gemini 4 Neon:**
  - Added Google Drive startup caching (`FEAT_DIR`, `KAGGLEHUB_CACHE`, `HF_HOME`) in `.dev/cells/01_config.py` and fast shard-cache reload (`load_or_extract_sharded`) in `09b`/`09d`.
  - Commented out earlier top-level experiment runs (preserving all original helpers) in `.dev/cells/01_config.py`, `03_sweep.py`, `04_pool.py`, `05_pool_probe.py`, `07_finetune_run.py`, `08_scaling.py`; updated `.dev/cells/00_header.md` and `.dev/build_and_test.py` (dynamic slice end-index fix) and rebuilt `name_that_llm.ipynb`.
  - Authored `.dev/make_diagrams.py`, `.dev/make_pca_plots.py`, `.dev/make_demo_gif.py`, `.dev/make_4models_arch.py`, `.dev/make_auroc_visuals.py`, `.dev/make_slide_analogs_p1.py`, `.dev/make_slide_analogs_p2.py`, `.dev/make_fig23_qlora.py`, `.dev/make_fig24_final_lda_arch.py`, `.dev/make_fig25_lda_vs_supcon_nodata.py`, `.dev/make_fig25b_equations.py`, `.dev/make_4model_demos.py`, `.dev/make_fig28_length_acc.py`, `.dev/make_fig29_qwen06b_blocks.py`, `.dev/make_fig30_supreme_generations.py`, and `.dev/make_anim_supcon_lda.py` generating `docs/figures/01–32*`, plus local RTX 5070 CLI runner `.dev/run_local.py` and experiment runners `.dev/run_final_experiments.py`, `.dev/run_router_branch.py`, `.dev/run_final_lora_lda.py`, `.dev/run_full_pool_supcon.py`, `.dev/eval_182k_lda_scaling.py`, and `.dev/run_full_mirror_qlora.py`; assisted with Google Slides artifact cleanup, reconciled appendix table formatting, deck reordering, and visual replacement; maintained `docs/architecture_diagrams.md`, `docs/results_log.md`, `docs/teammate_writeup.md`, `docs/final_submission_outline.md` (stats-only outline, equations, and APA 7th bibliography; zero prose), and `docs/ai_use_disclosure.md`.
- **Subagent-assisted visualization:** Delegated CPU-only rendering of `docs/figures/08_attribution_demo.gif` (32 unseen validation passages routed live through the 4-expert Shrinkage-LDA + TF-IDF + Style calibrated router into all 6 lab containers / 18 model slots) to an isolated Antigravity subagent (`.dev/make_demo_gif.py`).

---

## 4. Exported Conversation Transcripts (Sanitized)

All user–assistant research dialogues (tool calls, internal reasoning, system messages, and local paths/personal identifiers omitted or sanitized) are archived under `docs/`:

1. **`docs/conversation_transcript.md`** — Initial project planning and notebook setup with Claude Code (`2026-11-04`).
2. **`docs/conversation_transcript_gemini_part1.md`** — Socratic modeling, `lm_head` & 21-feature stylometric ablations (`MATTR-30/50`, moments 1–4, punct/MD), local RTX 5070 CLI execution, Complete-Mirror Sibling-Weighted Mirror-SupCon (`7,956` passages), `L5+L23` late fusion, `exp/learned-router-dimred` (Shrinkage LDA + 8-param OOF router + Truncated `L0..6` QLoRA `0.4942 / 0.9367 / 0.9500`), 2D/3D PCA plots, and 32-passage GIF demo with Gemini 4 Neon (`101` user / `142` assistant turns).
3. **`docs/conversation_transcript_gemini_part2_writeup.md`** — Forked writeup synthesis, AUROC vs. accuracy analysis, `~182k` full-pool scaling, slides/visuals, and teammate handoff with Gemini 4 Neon (`48` user / `46` assistant turns).
