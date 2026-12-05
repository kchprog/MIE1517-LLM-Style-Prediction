# Architecture & Probing Diagrams

Visual documentation of the probing, sequence-geometry, and contrastive attribution approaches implemented in this repository. All figures are saved at 220 DPI in `docs/figures/` and can be regenerated or updated with new Colab numbers by running `.dev/make_diagrams.py`.

---

## 1. Multi-Layer Linear Probing & Empirical Depth Decay
![Multi-Layer Linear Probing Architecture and Empirical Depth Decay](figures/01_layer_probing_architecture.png)

- **Left (Panel A):** Residual-stream extraction across early (`Layer 4`, ~14%), middle (`Layer 14`, 50%), and final (`Layer 28/36`, 100%) Transformer blocks, illustrating raw hidden states $h^{(\ell)}$, block residual updates $\Delta h^{(\ell)} = h^{(\ell)} - h^{(\ell-1)}$, and matched Base-vs-Post-trained decompositions ($\delta_\ell$ and Gram–Schmidt orthogonalized $\delta^\perp_\ell$).
- **Right (Panel B):** Real Kaggle `name-that-llm` results ($N = 2{,}699$, `MAX_TOKENS = 128`, 75/25 `GroupShuffleSplit` on `prompt_id`, commit `9bcb9b7`). Early Layer 4 `Qwen3-0.6B-Base` (`0.3465`) outperforms both the post-trained checkpoint (`0.3216`) and deeper layers (`0.2602`), motivating the shift of `DEPTH_FRACS` to `(0.14, 0.35, 0.65, 1.0)` on `Qwen3-8B-Base`.

---

## 2. Mode B Contextual Sentence Discourse & `128 -> 32` MLP / PLS-DA Pipeline
![Mode B Contextual Sentence Pooling, Discourse Geometry and MLP Pipeline](figures/02_modeB_discourse_mlp.png)

- **Top (Panel A):** Single-pass hooked extraction on `Qwen3-8B-Base` (`use_cache=False`, resumable 500-passage Google Drive shards) splitting into a 4-depth residual-update branch and a Mode B contextual sentence-span branch, followed by strictly in-fold `StandardScaler` (+ optional multiclass `PLS-DA`, $k \le 16$ per block) into the regularized `128 -> 32 -> 18` `ProbeMLP` with marginalized 6-lab reporting.
- **Bottom-Left (Panel B):** Dimensionality and inductive role of each extracted feature block.
- **Bottom-Right (Panel C):** Geometric interpretation of consecutive inter-sentence steps $\Delta \hat{e}_m = \hat{e}_m - \hat{e}_{m-1}$ inside local 2D step planes (acute continuation, orthogonal lateral pivot, obtuse semantic reversal/hedge, tortuosity $\tau$, and essay-bow loop return $r_{\text{loop}}$).

---

## 3. Mirror-SupCon: Erasing the Prompt Shadow on $\mathbb{S}^{31}$
![Mirror-SupCon Prompt-Grouped Batching and Hypersphere Geometry](figures/03_mirror_supcon_hypersphere.png)

- **Left (Panel A):** Pairwise $(B \times B)$ mask structure produced by `PromptBatchSampler` ($P = 4$ prompts $\times$ all $18$ models per batch), pairing cross-prompt positives (pull together to erase $\mu_p$) against same-prompt mirror hard negatives weighted by $w_{\text{mirror}}$ (effective angular margin $\Delta = \tau \log w_{\text{mirror}}$).
- **Middle & Right (Panels B–C):** Prompt-shadow inversion observed on the local 540-row synthetic validation check: raw hidden space clusters by `prompt_id` (gap `-0.034`), whereas the `d -> 128 -> 32` Mirror-SupCon encoder organizes the 32-D unit hypersphere $\mathbb{S}^{31}$ by model identity (gap `+0.527`), enabling both zero-parameter **Cosine Prototype** classification (for few-shot unseen models) and a **32-D Logistic Probe**.

---

## 4. Unified Overview of All Five Approaches
![Unified Map of All Five Approaches in Repository](figures/04_approaches_overview.png)

Master comparison of all five implemented tracks (Char TF-IDF surface baseline, Base-vs-Instruct layer probing, Bigger-Qwen Mode B discourse + `128 -> 32` MLP/PLS-DA, topic-blind `lm_head` length-weighted BiLSTM, and Mirror-SupCon metric learning) alongside planned extensions (Method 3 style-prompted Instruct probing, two-stage Open Pool warm-start, and Leave-Models-Out few-shot attribution).
