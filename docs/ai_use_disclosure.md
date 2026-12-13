# AI Use Disclosure

**Assistant / Model Used:** I used Gemini 4 Neon (via Antigravity IDE), with some initial scoping done with Claude Code's Opus 5.5 (`2026-11-04`).

I retained my full conversations with my agent in logs (sanitized copies archived under `docs/transcripts/`), and disclosed AI use in our submission notebook as well. Let me know if anything else is needed.

In general, I used the LLMs in a Socratic dialogue for conceptual, mathematical, and modeling exploration, and found it actually very useful in exploring new ideas and helping me formalize some intuitions I had regarding implementation (like the residual-stream collinearity problem between layers, which helped me switch to probing block residual updates as well as understand the coordinate-basis collision risk of naive scalar layer addition as a feature compression model). It was also very helpful for learning about the properties of Supervised Contrastive learning (which I found challenging to really get from the text alone).

- Critically, I feel that the major pitfall of LLM use is not in its tendency to make mistakes (which can be caught via writing up clear specifications and test cases ourselves) but in that it tends to hurt learning by giving you a sense of mastery over the topic without actually requiring that mastery. To fight against this tendency and ensure I got the most out of the course, I had the LLM engage me in Socratic discussions at both the high conceptual level and at the implementation level, and worked to actually argue my case when I had an intuition or wanted to implement a new direction.
- I also used the LLM for hands-on assistance for literature synthesis, actually operationalizing the work with coding, GPU systems configuration (had problems with `.ipynb`), debugging, and figure/outline generation.
  - In hindsight: because of the allure of the agentic system and because of time crunch, we didn't write as much code by hand as we would have liked. What really exacerbated this was a combination of time crunch and our decision to explore and implement/try a large number of concepts (like a Bayesian model / LSTM) prior to deciding on our main focus, which is an approach that isn't practical to do by hand.
- In a tertiary capacity, we used it for some administrative work: finding typos in drafts, regenerating graphs with new data, and uploading those to our slideshow presentation and to our notebook submission. Our slideshow was planned by hand (and was excessively long), but we did use the model to produce the visually pleasing animations of model performance we showed during the presentation.
- The main AI-authored notebook cells and scripts are marked at the top with `# disclosure: we generated this using LLM`. We used these tools extensively to iterate through designs that we conceived of and to explore different ideas, as well as a Socratic partner to ensure we actually *understood* and *could make informed, intelligent decisions* and weren't just letting it do random things of its own volition.

Although LLMs are permitted tools in this course and disclosed transparently (including a short disclosure in the report introduction noting LLM use for conceptual exploration), we didn't include AI-generated explanations and analysis in the final submitted report. Final writing scaffolds were deliberately restricted to verified statistics, tables, typeset equations, and APA 7th references.

---

### Our Directions, Hypotheses, and Decisions

- **Overall project pivot & goals:**
  - We proposed a multi-signal (text-only) AI detection and few-shot open-model attribution direction (with interpretability as secondary goal), exploring latent-space structure and autoregressive/RLHF/decoding tells (`top-k`, sampling) beyond standard LLM-to-LLM distributional training. We also chose to focus primarily on the model linear probe as our architectural basis after a few experiments.
- **Micro-level recurrent probe:** Proposed applying an LSTM/RNN to per-sentence / per-token distributional signals—specifically proposing the heavy-inductive-assumption "one logit per passage, weighted by length" formulation.
  - We also proposed testing a probabilistic Markov chain over latent vectors (with Bayesian transition probabilities and clustering) to isolate autoregressive signatures independent of the full text.
- **Bigger-Qwen MLP extension:** Designed the Qwen 7B/8B 2-layer `128 -> 32` MLP extension on the full Kaggle `name-that-llm` dataset.
- **Multi-layer & sequence encoding deductions (via Socratic dialogue):**
  - Proposed probing across all layers (initially considering ElasticNet), then identified residual-stream collinearity and shifted to probing block residual updates.
  - Proposed sentence batching beyond token mean pooling, selected contextual single-pass span pooling (Mode B) over independent sentence batching, and noted causal cross-sentence collinearity.
  - Proposed comparing PCA vs. PLS (fitted strictly inside validation folds) vs. learned bottlenecks, and ordering regularization (`dropout -> weight decay -> reduced expressiveness / early stopping`).
- **Empirical diagnosis of real Colab results (`9bcb9b7`):** Hypothesized that `Qwen3-0.6B-Base` Layer 4 beat post-trained and deeper layers because early blocks retain local structural signal before deep blocks add autoregressive semantic variance; initiated the shift toward early depth fractions (`~14%`), Base checkpoints, model-family (lab) metrics, AUROC, and standard-split train/val learning curves.
- **Instruct-model exploration:** We discussed whether an Instruct model could summarize passages for classification (hence providing an enriched hidden state prior to any generation taking place), and noted that attempting literal summarization erases surface style while prompted last-token states mirror task-steered attention.
- **Open Pool diagnosis & warm-start idea:** Observed that joint training with the large community Open Pool had yielded limited gains so far, and proposed two-stage warm-start ("pre-finetuning") on the Open Pool followed by fine-tuning on the cleaner real training split.
- **Conceptual steering → Mirror-Contrastive learning:** Connected prior personal experiments in conceptual steering ("subtracting out the semantic shadow of the question") with Pangram-style mirror pairs to propose Mirror-SupCon (`SupCon` with same-prompt hard negatives and cross-prompt positives) on `train.csv`.
- **Pruning feature bloat & classical simplification (`exp/learned-router-dimred`):** Pushed to drop noisy engineered blocks (`sent_std`, `close_open`, `d_mean`, `geom`, `lm_stats`) down to a clean core, evaluate dimensionality reduction (`PCA-256` vs. closed-form Ledoit–Wolf Shrinkage LDA), and reject over-parameterized meta-routers in favor of minimal, leak-free calibration.
- **Socratic conceptual & mathematical inquiries shaping the final synthesis:**
  - Raised the central evaluation paradox of *why Macro OvR AUROCs remain very high (`0.9339` 18-class, `0.9468` 6-lab) while 18-class argmax balanced accuracy is modest (`49.0%`)*, driving the geometric explanation for the final report and presentation.
  - Probed the direct comparison between Ledoit–Wolf Shrinkage LDA and Mirror-SupCon, specifically considering the out-of-distribution generalization question: *on truly held-out topic domains/genres (beyond unseen prompts from the same distribution), would SupCon be stronger or weaker than Shrinkage LDA?*

---

### LLM-Assisted Conceptual Formalizations, Literature Grounding & Engineering (Gemini 4 Neon)

- **Literature synthesis (2023–2026):** Surveyed and mapped existing detection/attribution literature (Binoculars, Fast-DetectGPT, FourierGPT, Lastde/Lastde++, BiScope, Intrinsic Dimension/PHD, Text Fluoroscopy, RepreGuard, Steer-to-Detect, Gemma Scope / diff-SAEs, Xu & Zubiaga 2025 on RLHF detectability, Sun et al. 2025/2026 on Top-$k$ theory, Papadopoulos et al. *Arrows of Time for LLMs*, Pangram Labs Emi & Spero `arXiv:2402.14873` on synthetic mirrors & hard-negative mining, and modern text clustering pipelines `UMAP -> HDBSCAN`, Spherical $k$-Means, von Mises–Fisher mixtures, and topic-vs-style confounding).
- **Mathematical formalizations:**
  - Formalized the four-view Factorized Mechanistic Probing concept (autoregressive causality/logit-lens, Base-vs-Instruct KL-RLHF soft advantage & residual delta, censored-tail rank-survival curves, and effective rank / trajectory geometry) with Ledoit–Wolf shrinkage Mahalanobis prototypes for open-set few-shot attribution.
  - Added Gram–Schmidt orthogonalization ($\delta^\perp_\ell$) and basis-alignment cosine diagnostics ($\bar{c}_\ell$) to distinguish angular post-training shifts from radial norm scaling.
  - Formalized the Dirichlet–Categorical Bayesian Markov chain (plus stationary-weighted KL divergence clustering and continuous $\mathrm{VAR}(1)$) and noted that clustering *distributional uncertainty regimes* avoids topic leakage compared to clustering raw hidden states.
  - Formalized Mode B discourse geometry on unit-normalized sentence trajectories: step sizes $\|\Delta \hat{e}_m\|$, turning cosine inside the local 2D plane around $\mathbb{R}^d$'s orthogonality baseline, tortuosity, essay-bow loop return $r_{\text{loop}}$, closing-minus-opening shift $e_{\text{close}} - e_{\text{open}}$, and effective rank $\mathrm{erank}(H)$.
  - Formalized multiclass PLS-DA rank bounds, marginalized lab-family probabilities ($P(\text{lab}=g \mid x) = \sum_{m \in g} P(\text{model}=m \mid x)$), Prompted Last-Token Probing (Method 3) for Instruct models, Prompt-Shadow Nullspace Erasure ($I - U_{\text{topic}} U_{\text{topic}}^\top$), and Prompt-Grouped Mirror-SupCon on the unit hypersphere $\mathbb{S}^{31}$ (Wang & Isola alignment/uniformity, norm-hacking prevention, and SimCLR intermediate-layer transfer).
  - **Socratic mathematical & conceptual synthesis:**
    - Derived the sibling-clique AUROC bound ($\frac{16}{17} \approx 0.9412$ theoretical OvR AUROC vs. $33.3\%$ within-clique argmax for 3 indistinguishable intra-lab siblings across 6 labs), paired with column-wise ranking vs. 17-way joint-maximum analysis, short-passage token budgets, and logit temperature calibration to explain the `0.9339` AUROC vs. `49.0%` accuracy gap.
    - Contrasted Ledoit–Wolf Shrinkage LDA vs. Mirror-SupCon geometrically: closed-form global $\Sigma_W^{-1}$ whitening (which implicitly exploits balanced mirror prompts and avoids overfitting at small $N$, but leaves orthogonal unseen-genre directions un-suppressed) vs. bounded unit-hypersphere contrastive learning (explicit mirror pairing, nonlinear genre adaptability, open-set prototype capability, higher variance at small $N$).
    - Interpreted the learned 8-parameter OOF combiner (`w=[0.168, 0.255, 0.427, 0.149]`, `T=[0.696, 0.728, 0.483, 0.606]`), noting that `T_TFIDF = 0.483` primarily rescales flatter L2-normalized TF-IDF probabilities to match Shrinkage LDA's logit range while `L5` and `L23` split the correlated backbone vote.
- **Summarization, Communication & Presentation Scaffolding:**
  - Synthesized frozen experiment logs, architecture diagrams, and branch code into plain-English explanations, a `<8`-minute 10-slide presentation scaffold (with Slide 2 dataset content and speaker notes), and a structured point-form teammate handoff writeup strictly grounded in verified metrics and figure inventories.
- **Systems, Hardware & Debugging:**
  - Estimated Colab T4 vs. L4 vs. TPU FLOPs/VRAM and flagged compute-bound `bitsandbytes` NF4 dequantization slowdowns, 4-bit hidden-state degradation vs. INT8 / native BF16, `use_cache=False`, forward hooks vs. `output_hidden_states=True`, and PyTorch/XLA variable-length recompilation stalls.
  - Diagnosed the scikit-learn `MLPClassifier(early_stopping=True)` `TypeError: ufunc 'isnan' not supported` crash on string labels (`LabelEncoder` fix).
  - Caught and fixed float32 precision loss in `ortho_delta` on high-norm layers, `PLSRegression` `float64 -> float32` PyTorch dtype mismatch, stale shard filenames across `DEPTH_FRACS` edits, and the cell-deletion length bug in `.dev/build_and_test.py`.

---

### Sanitized Transcript Archive (`docs/transcripts/`)
1. `docs/transcripts/README_TRANSCRIPTS_SUMMARY.md` — Summary index of human contributions & transcripts.
2. `docs/transcripts/conversation_transcript_claude.md` — Initial scoping & setup (Claude Code, `2026-11-04`).
3. `docs/transcripts/conversation_transcript_gemini_part1.md` — Probing, stylometrics, Mirror-SupCon & Shrinkage LDA (Gemini 4 Neon).
4. `docs/transcripts/conversation_transcript_gemini_part2_writeup.md` — AUROC vs. accuracy synthesis, `182k` scaling & presentation prep (Gemini 4 Neon).
5. `docs/transcripts/conversation_transcript_gemini_part3_final.md` — Leak-free `55/25/20` reevaluation, `32x` Mirror-SupCon, 3-layer LoRA check, qualitative analysis & 9-passage live Jevons test (Gemini 4 Neon).
