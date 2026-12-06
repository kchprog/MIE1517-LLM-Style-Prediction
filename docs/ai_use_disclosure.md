# AI Use Disclosure & Conceptual Collaboration Log

- **Assistant / Model Used:** Gemini 4 Neon (via Antigravity IDE)
- **Collaboration Protocol:** Socratic dialogue for conceptual, mathematical, and modeling decisions; hands-on assistance for literature synthesis, code scaffolding, Colab/GPU systems engineering, and debugging. All AI-authored notebook cells are explicitly marked at the top with `# Code written with LLM Gemini 4 Neon`.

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

### LLM-Assisted Conceptual Formalizations, Literature Grounding & Engineering (Gemini 4 Neon)
- **Literature synthesis (2023–2026):** Surveyed and mapped existing detection/attribution literature (Binoculars, Fast-DetectGPT, FourierGPT, Lastde/Lastde++, BiScope, Intrinsic Dimension/PHD, Text Fluoroscopy, RepreGuard, Steer-to-Detect, Gemma Scope / diff-SAEs, Xu & Zubiaga 2025 on RLHF detectability, Sun et al. 2025/2026 on Top-$k$ theory, Papadopoulos et al. *Arrows of Time for LLMs*, Pangram Labs Emi & Spero `arXiv:2402.14873` on synthetic mirrors & hard-negative mining, and modern text clustering pipelines `UMAP -> HDBSCAN`, Spherical $k$-Means, von Mises–Fisher mixtures, and topic-vs-style confounding).
- **Mathematical formalizations:**
  - Formalized the four-view **Factorized Mechanistic Probing** concept (autoregressive causality/logit-lens, Base-vs-Instruct KL-RLHF soft advantage $\Delta \ell_t = \frac{1}{\beta}A^*$ & residual delta $\delta^{(\text{align})}_\ell$, censored-tail rank-survival curves, and effective rank / trajectory geometry) with Ledoit-Wolf shrinkage Mahalanobis prototypes for open-set few-shot attribution.
  - Added **Gram–Schmidt orthogonalization** ($\delta^\perp_\ell$) and basis-alignment cosine diagnostics ($\bar{c}_\ell$) to distinguish angular post-training shifts from radial norm scaling.
  - Formalized the **Dirichlet–Categorical Bayesian Markov chain** (plus stationary-weighted KL divergence clustering and continuous $\mathrm{VAR}(1)$) and noted that clustering *distributional uncertainty regimes* $u_t$ avoids topic leakage compared to clustering raw hidden states.
  - Formalized **Mode B discourse geometry** on unit-normalized sentence trajectories: step sizes $\|\Delta \hat{e}_m\|$, turning cosine $\cos(\Delta \hat{e}_m, \Delta \hat{e}_{m-1})$ inside the local 2D plane around $\mathbb{R}^d$'s $90^\circ$ orthogonality baseline, tortuosity $\tau$, essay-bow loop return $r_{\text{loop}}$, closing-minus-opening shift $e_{\text{close}} - e_{\text{open}}$, and effective rank $\mathrm{erank}(H)$.
  - Formalized multiclass **PLS-DA** rank bounds ($\le C-1$ on one-hot $Y$), marginalized lab-family probabilities ($P(\text{lab}=g \mid x) = \sum_{m \in g} P(\text{model}=m \mid x)$), **Prompted Last-Token Probing (Method 3)** for Instruct models, **Prompt-Shadow Nullspace Erasure** ($I - U_{\text{topic}} U_{\text{topic}}^\top$), and **Prompt-Grouped Mirror-SupCon** on the unit hypersphere $\mathbb{S}^{31}$ (Wang & Isola alignment/uniformity, norm-hacking prevention, and SimCLR intermediate-layer transfer).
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
| **Open Pool two-stage warm-start** | Planned next after baseline curves | Addresses ~8:1 harness-dominance shift seen in joint training; pre-train `ProbeMLP` briefly on pool, then fine-tune at low LR strictly on clean `tr_idx`. |
| **Mirror-SupCon (`PromptBatchSampler` + weighted mirror loss on $\mathbb{S}^{31}$)** | In active Socratic co-design | Skeleton drafted only; weighting tiers ($\gamma_{\text{mirror}}$, $\gamma_{\text{sibling}}$), temperature $\tau$, and Leave-Models-Out few-shot evaluation currently being designed. |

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
  - Authored `.dev/make_diagrams.py` (marked `# Code written with LLM Gemini 4 Neon`) generating `docs/figures/01–04*.png`, and maintained `docs/architecture_diagrams.md`, `docs/results_log.md`, and `docs/ai_use_disclosure.md`.
