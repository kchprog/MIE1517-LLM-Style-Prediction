# VOX-V2 / DRIFT-V2 (Stages A–I): Complete Plain-Language, Mathematical, Forensic, and Systems Architecture for Frontier LLM Voice Attribution & Human-vs-LLM Detection

## 1. Plain-Language Architecture Overview (How the Engine Works)

Identifying which of **18 frontier LLMs across 6 labs** (`claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`, `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `glm-5.3`, `glm-5.3-flash`, `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `kimi-k3`, `qwen3.8-max`) wrote a short unlabeled passage (`36–263` words) is difficult for three practical reasons:

1. **Topic swamps voice (`10x–30x` larger variance):** Whether a passage discusses Arctic permafrost, Hilbert's Hotel, or Python code changes neural activations far more than whether `gemini-3.7-flash` or `gemini-3.8-flash` wrote it.
2. **Sibling & distillation twins share mean vocabulary:** Sibling releases (`gemini-3.7-flash` vs. `gemini-3.8-flash`, `gpt-5.6-luna` vs. `sol` vs. `terra`) and cross-lab distillation twins (`claude-fable-5` vs. `glm-5.3` vs. `glm-5.3-flash`) produce nearly identical factual content, differing mainly in micro-cadence, formatting habits, cross-layer covariance, and post-training RLHF variance collapse.
3. **Latent batch structure without prompt IDs:** Unlabeled evaluation sets often contain multiple models answering the same prompt (or partial subsets $m \in \{18, 15, 12, 6\}$, or singletons $m = 1$), with **zero `prompt_id` metadata supplied at test time**.

Our completed system solves this in **four plain-language stages**:

1. **Stage 1 — Multi-Observer Voice Reading (Stages A–H):**
   Instead of trusting a single fine-tuned classifier, we read every passage through **orthogonal, topic-resistant lenses** trained on **`270,528` zero-overlap Community Open Pool v23 passages** (`+ 1,457` `tr55` passages):
   - **Internal brainwaves of base observers (`Qwen3-4B-Base`, `Qwen3-8B-Base`, `Gemma-2-9B`, `SmolLM2-1.7B`):** We tap early syntactic layers (`L5`), mid-layers (`L13`), and deep discourse layers (`L23`), separating attention vs. MLP sub-layers and separating function-word/punctuation activations from content words.
   - **Token-by-token surprise & trajectory physics:** We measure where the author chose specific markdown, punctuation, or discourse pivots *more often than a neutral base model expected at that exact prefix*, alongside multi-span rank-24 Log-Euclidean trajectory covariance.
   - **100% Zero-Topic Structural Automaton (`45,000,000` transitions):** A deterministic `58`-state automaton strips every content noun/verb down to punctuation, closed-class grammar pivots, and bound suffixes (`-ing`, `-tion`, `-ly`), paired with a `64`-event overdispersed Poisson formatting model.
   - **7-Observer Multi-Lineage Cross-Perplexity & Supervised Twin Breakers:** Seven diverse public LMs (`GLM-Edge`, `Gemma-2`, `Phi-4`, `OLMo-2`, `SmolLM2`, `Qwen3`) measure lineage-specific perplexity contrasts, while Dual-Band `rsLoRA` (`Qwen3-4B`) and bidirectional `RoBERTa-large + DeBERTa-v3` encoders are fine-tuned specifically on same-prompt sibling swaps (`+ SetVoice-255k` permutation-equivariant set attention).

2. **Stage 2 — Blind Prompt Grouping (`LatentPromptClusterer`, `0` `prompt_id` input):**
   Before making joint decisions, a voice-blind lexical/character TF-IDF Shared-Nearest-Neighbor clusterer groups passages that appear to answer the same prompt (`|G| <= 18`). It achieves **`ARI = 1.0000`** (`38/38` exact prompt groups on `va25`, `31/31` on `te20`) and cleanly leaves standalone passages (`m = 1`) as pure singletons (`AvgG = 1.00`), where all downstream group decoders execute an **exact decoder-level bypass (`0 / 38` changed singleton predictions)**.

3. **Stage 3 — Pass-1 `2^18` Exact Subset-Permanent & Pass-2 `25,600-D` Ambiguity-Gated Pair Refinement:**
   Within any multi-passage group ($2 \le |G| \le 18$), knowing that two passages came from different models turns independent `~60%` guesses into a joint Sudoku-like assignment problem. Rather than greedy matching, an outlier-guarded **`2^18` (`262,144`-state) forward-backward matrix-permanent dynamic program** computes exact posterior assignment probabilities $M^0_{i, c}$. Pass 2 then activates `25,600-D` same-prompt paired-difference hyperplanes (`u_p - u_p = 0`) *only* on pairs with high binary ambiguity entropy $4 p_{a|ab}(1 - p_{a|ab})$, leaving confident assignments untouched.

4. **Stage 4 — Stage I `Q4`-Protected Hodge Graph-Laplacian Clade-CRF & Doubly-Stochastic MBR Council:**
   Over half of all remaining errors occur inside 4 tight sibling clades (`{claude-fable-5, glm-5.3, glm-5.3-flash, kimi-k3}`, `Gemini Flash/Pro`, `GPT-5.5/5.6/6`, `Claude Opus/Sonnet`), often as 3-way circular swaps (`A -> B -> C -> A`). Directly adding pairwise classifiers creates inconsistent circular tournament scores ("curl") and hurts noisy `< 95`-token `Q1` snippets. Stage I projects 13 linear, quadratic Conditional-Gaussian, Conditional-Poisson, and 7-observer cross-perplexity pairwise channels through the **exact Hodge Graph-Laplacian pseudoinverse** onto valid `k!`-permutation potentials on long clades (`mean_tl >= 155` tokens), updating marginals via a row/column-mass-preserving doubly-stochastic delta before Minimum Bayes Risk (`linear_sum_assignment(-M)`) decoding.

---

## 2. End-to-End System Diagram

```mermaid
flowchart TD
    In["Raw Unlabeled Passages x_1 ... x_N (0 prompt_id input)"] --> LPC["LatentPromptClusterer: Open-Class Word/Char TF-IDF + SNN (ARI = 1.0000 on va25 & te20; AvgG = 1.00 at m = 1)"]

    subgraph Encoders["Orthogonal Representation & Specialist Stages (270,528 Open Pool v23 + tr55)"]
        SA["Stage A: Qwen3-4B 10-View 25,600-D spow75_l2 + Woodbury Mirror PLDA + FWL-DGJ + SuperMixup"]
        SB["Stage B: Dual-Band 270k rsLoRA (L2..5 + L20..23) + 90k Topic-Stripped Mirror PLDA"]
        SD["Stage D: Full-Vocab 32-Category Choice-Fisher + Multi-Span r=24 SPD Log-Cov + SmolLM2-1.7B"]
        SE["Stage E: 7-Observer Multi-Lineage Cross-Perplexity Panel (H_7 Contrasts + Conditional Gaussian)"]
        SF["Stage F: 270,528-Text Zero-Topic 58-State Markov (45M Trans) + 64-Event Overdispersed Poisson"]
        SG["Stage G: Bidirectional RoBERTa-large + DeBERTa-v3 Same-Prompt Clade-Permutation Specialists"]
        SH["Stage H: Frontier Qwen3-8B + Gemma-2-9B Open-Pool Woodbury + SetVoice-255k Set-Attention"]
        SI["Stage I-A/B: True-Spectrum 25,600-D Pair Fisher + 640x640 Cross-View Conditional Gaussian & QDA"]
    end

    In --> Encoders
    Encoders --> Unary["Convex Length-Regime Unary Log-Odds Coupler (tau_dp = 0.55)"]
    LPC --> Gate{"Cluster Size |G|"}
    Unary --> Gate

    Gate -->|"|G| == 1 (Singleton)"| Sing["Exact Decoder-Level Singleton Bypass (0 / 38 perturbations)"]
    Gate -->|"2 <= |G| <= 18"| DP1["Pass-1 Exact 2^18 Subset-Permanent Robust-DP Marginals M^0"]
    DP1 --> DP2["Pass-2 Binary-Ambiguity-Gated 25,600-D Paired-Difference Fisher + Q1-Safe Sub-Clade Permutations"]
    DP2 --> Hodge["Stage I Q4-Protected (mean_tl >= 155) 13-Channel Hodge Graph-Laplacian Clade-CRF"]
    Hodge --> MBR["Q1-Protected SetVoice-255k Doubly-Stochastic MBR Council (Hungarian Assignment)"]
```

---

## 3. Experimental Protocol, Provenance & Codex Verification Audit

### 3.1 Datasets & Prompt-Disjoint Splits
- **Official Competition Dataset (`train.csv`, `2,699` passages across `150` prompts, [config_data.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/config_data.py) `make_split_55_25_20(seed=42)`):**
  - `tr55`: `1,457` passages (`81` prompts) — in-domain training and 5-fold prompt-disjoint out-of-fold (`OOF`) calibration split.
  - `va25`: `684` passages (`38` unseen prompts, `171` passages per word-length quartile `Q1..Q4`) — development validation split.
  - `te20`: `558` passages (`31` unseen prompts) — **frozen prompt-disjoint holdout split** (`0` prompt overlap with `tr55` or `va25`, verified by explicit set-intersection assertions).
- **Zero-Overlap External Community Pool (`Open Pool v23`, `270,528` passages across `44,054+` multi-model prompts):**
  - Filtered to the 18 official models, removing `flag_near_train_prompt`, `flag_train_prompt_regen`, low-reasoning `kimi-k3` mismatches, duplicate `(prompt_canon, model)` pairs, and any normalized text overlap with `train.csv` (`0` overlap across all `270,528` rows).

### 3.2 Methodological Provenance & Qualifications (Audited with OpenAI Codex)
Following an independent read-only mathematical and code-path verification audit (`codex_final_audit_report.md`), we state four exact methodological qualifications transparently:
1. **Track A (`Zero-va25-Label-Fit` with Unsupervised Split-RMS Scaling):** Zero `va25` or `te20` class labels enter any feature extractor, PLDA subspace, pair hyperplane, convex stacker weight, or Stage I Hodge CRF parameter in Track A. Unsupervised split-wide RMS logit scale matching (`_rms_match`) is applied batchwise without labels; within `tr55`, Stage F Poisson rates and cached base pair channel weights were fit on `Open Pool + full tr55` prior to `tr55` CRF stacking (training-side stacking only; zero `va25`/`te20` label exposure).
2. **Track B (`Outer 5-Fold Prompt-Disjoint va25 OOF`):** Outer held-out `va25` prompt folds are excluded when fitting convex stacker weights and Stage I Hodge CRF parameters (`va_oof_th_*`), while the discrete 9-point `(sc_pair, w_helm)` decoder grid in [optimize_quartile_80_90_oof.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/optimize_quartile_80_90_oof.py) and ridge scalar $\lambda$ in [evaluate_stage_i_hodge_ladder.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/evaluate_stage_i_hodge_ladder.py) use in-sample / global-OOF-bank selection rather than a fully re-estimated inner OOF loop. Accordingly, **Track A (`Zero-va25-Label-Fit`) is our primary scientific benchmark**.
3. **Holdout (`te20`) Provenance:** Zero `te20` labels ever entered any Stage A–I feature normalizer, hyperplane, stacker, or CRF parameter. Because earlier milestone evaluations (`Stage A`, `Stage B`, `Stage D`, `Stage E`) logged diagnostic `te20` metrics during project development, `te20` is reported as a **frozen, prompt-disjoint holdout evaluation with prior milestone diagnostic exposure**, and our primary holdout claim is strictly anchored to the development-selected **Stage I Track A (`79.57%`)** configuration rather than post-hoc promoting the secondary `81.36%` 0-MoE multi-observer blend.
4. **Confidence Interval Attribution:** Paired prompt-block bootstrap confidence intervals (`B = 2,000`, resampling whole 18-passage prompt blocks) establish high statistical significance for the full multi-stage architecture over `StaticBlend_270k + Pass-1 DP` (`+5.41 pp`, `95% CI [+2.34, +8.63] pp`, `p = 0.0020` on `va25`; `+3.76 pp`, `95% CI [+0.17, +7.71] pp`, `p = 0.050` on `te20`, and `0-MoE` `+3.58 pp`, `95% CI [+0.18, +7.17] pp`, `p = 0.044` on `te20`). The final Stage I Hodge `I4` increment over `I0` (`+3` rescued / `0` broken on `va25`; `+4` rescued / `0` broken on `te20`) is directionally consistent and zero-regression on both splits, though formal prompt-level significance for a 3–4 passage delta alone cannot be powered by 31–38 prompts.

---

## 4. Complete Results & Statistical Benchmarks

### 4.1 Headline `va25` (`N = 684`, `38` Prompts) & Frozen Holdout `te20` (`N = 558`, `31` Prompts) Progression

| Milestone / Configuration (`ARI = 1.0000` Blind Text-Only Clustering on `va25` & `te20`) | `va25` Overall BA | `va25` `Q1` (`36–64w`) | `va25` `Q2` (`64–102w`) | `va25` `Q3` (`102–156w`) | `va25` `Q4` (`156–261w`) | Frozen `te20` Overall BA | `te20` `Q1..Q4` (`%`) | `te20` `AUROC` / `Top-3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline M4 (Qwen3-8B L5+L23 LW-LDA, tr55 Independent)` | `39.62%` | — | — | — | — | `39.07%` | — | `0.8951` / `74.19%` |
| `Qwen3-4B StaticBlend_270k (0-MoE Independent)` | `59.36%` | — | — | — | — | `58.78%` | — | `0.9540` / `85.66%` |
| `StaticBlend_270k + Blind Pass-1 2^18 Robust-DP` | `77.63%` (`531/684`) | `71.93%` | `74.85%` | `78.36%` | `85.38%` | `75.81%` (`423/558`) | `[67.88, 71.83, 75.91, 87.32]` | `0.9854` / `96.42%` |
| `Cross-Backbone Fusion_0MoE_Full (ChoiceFisher + SmolLM2 + LoRA + DP)` | `79.68%` *(5F-OOF)* | — | — | — | — | **`81.36%`** (`454/558`)* | — | **`0.9894`** / `97.85%` |
| `Stage H Reference I0 (Frontier 8B/9B + SetVoice-255k MBR)` | `82.60%` (`565/684`) | `78.95%` | `78.95%` | `83.04%` | `89.47%` | `78.85%` (`440/558`) | `[72.26, 77.46, 78.10, 87.32]` | `0.9883` / `97.49%` |
| **Track A (`Zero-va25-Label-Fit` `0-MoE` + Stage I `Q4`-Hodge)** | **`82.02%`** (`561/684`) | `77.19%` | `78.95%` | `82.46%` | **`89.47%`** | **`79.39%`** (`443/558`) | `[72.99, 76.76, 78.10, 89.44]` | `0.9878` / `97.31%` |
| **Track A (`Zero-va25-Label-Fit` `AllHybrid` + Stage I `Q4`-Hodge `I4`)** | **`83.04%`** (`568/684`) | **`78.95%`** | **`78.95%`** | **`83.63%`** | **`90.64%`** | **`79.57%`** (`444/558`) | **`[72.26, 77.46, 79.56, 88.73]`** | **`0.9885` / `97.67%`** |
| **Track B (`Outer 5F-OOF va25` `AllHybrid` + Stage I `Q4`-Hodge `I4`)** | **`83.04%`** (`568/684`) | **`78.95%`** | **`78.95%`** | **`83.63%`** | **`90.64%`** | `79.03%`–`79.57%`** | `[72.26, 77.46, 79.56, 88.73]` | **`0.9887` / `97.67%`** |

*\*Note: `Fusion_0MoE_Full_MultiObserver` (`81.36%` on `te20`, `79.68%` `va25` OOF in [cross_backbone_fusion_summary.json](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/results/vox_v2_final/cross_backbone_fusion_summary.json)) is reported as a secondary 0-MoE configuration; the `va25`-selected primary configuration in that script (`Fusion_AllExperts_Grandmaster_MultiObserver`, `80.85%` `va25` OOF) achieved `79.57%` (`95% CI [74.73%, 84.23%]`) on `te20`. \*\*In Track B `te20`, [evaluate_stage_i_hodge_ladder.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/evaluate_stage_i_hodge_ladder.py) (`lam=14, b_sv=0.06`) scored `79.03%` (`+1` net over `I0`) and [optimize_quartile_80_90_oof.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/optimize_quartile_80_90_oof.py) (`lam=6, b_sv=0.0`) scored `79.57%` (`Top-5 = 99.64%`, `True-Lab Block = 92.11%`).*

### 4.2 Stage I Hodge Clade-CRF Sequential Ablation Ladder ([stage_i_hodge_ladder_summary.json](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/results/vox_v2_final/stage_i_hodge_ladder_summary.json))

| Stage I Ladder Step (`Track A: Zero-va25-Label-Fit`, `zero_weight_diff = 0.0`, `m=1 perturbs = 0/38`) | `va25` Correct | `va25` BA | Rescued / Broken | `Q1..Q4` (`%`) | `va25` `3-Cycle` Errors | `Fable/GLM/Kimi` Clade Errs | Frozen `te20` BA (`Rescued/Broken`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `I0_Reference_82p60` (`Stage H` Baseline) | `565 / 684` | `82.60%` | `+0 / -0` | `[78.95, 78.95, 83.04, 89.47]` | `42` | `50` | `78.85%` (`440/558`, `ref`) |
| `I1a_Clean25600D_Q1Protected` (`alpha = 2e-4` True-25,600D) | `565 / 684` | `82.60%` | `+0 / -0` | `[78.95, 78.95, 83.04, 89.47]` | `42` | `50` | — |
| `I1b_Hodge_ExistingExperts_Only` (`Q4`-Gated `6`-ch Hodge) | `566 / 684` | `82.75%` | `+1 / -0` | `[78.95, 78.95, 83.63, 89.47]` | `39` | `49` | — |
| `I2_Hodge_Plus_True25k_CondGauss640_Odd1920` (`11`-ch Hodge) | `565 / 684` | `82.60%` | `+2 / -2` | `[78.95, 78.95, 83.63, 88.89]` | `36` | `50` | — |
| **`I4_Q4Gated_Hodge_Full13Ch_CondPoisson64_XPerpCG` (`13`-ch, `df_eff = 28.9`)** | **`568 / 684`** | **`83.04%`** | **`+3 / -0`** | **`[78.95, 78.95, 83.63, 90.64]`** | **`33` (`-21%`)** | **`47`** | **`79.57%` (`444/558`, `+4 / -0`)** |

### 4.3 Partial-Batch & Singleton Stress Tests (`m = 18, 15, 12, 6, 1`, `0` `prompt_id` Input)

| Models Present per Prompt (`m`) | `va25` Independent -> Blind `Robust-DP` | `va25` `ARI` (`AvgG`) | Frozen `te20` Independent -> Blind `Robust-DP` | `te20` `ARI` (`AvgG`) | Singleton / Partial Safety |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `m = 18` (Full prompt block) | `59.21%` -> **`80.56%`** *(+21.35 pp)* | `1.000` (`18.00`) | `60.39%` -> **`79.57%`** *(+19.18 pp)* | `1.000` (`18.00`) | Exact full-block recovery |
| `m = 15` (`83%` subset) | `57.08%` -> **`70.87%`** *(+13.79 pp)* | `0.994` (`14.62`) | `61.78%` -> **`73.91%`** *(+12.13 pp)* | `1.000` (`15.00`) | Smooth subset permanent marginalization |
| `m = 12` (`67%` subset) | `59.23%` -> **`69.81%`** *(+10.58 pp)* | `0.998` (`11.69`) | `60.75%` -> **`70.22%`** *(+9.47 pp)* | `1.000` (`12.00`) | `+9.5 to +10.6 pp` lift on partial pools |
| `m = 6` (`33%` subset) | `59.78%` -> **`60.60%`** *(+0.82 pp)* | `0.907` (`3.62`) | `58.91%` -> **`59.39%`** *(+0.48 pp)* | `0.920` (`3.96`) | Zero degradation on sparse subsets |
| **`m = 1` (Pure Singletons)** | `55.60%` -> **`55.60%`** *(0.00 pp)* | **`1.000` (`1.00`)** | `62.50%` -> **`62.50%`** *(0.00 pp)* | **`1.000` (`1.00`)** | **`0.00 pp` degradation (`0 / 38` perturbs)** |

---

## 5. Forensic Audit of Remaining Failure Cases (`va25`, `N = 684`)

Auditing the remaining errors on `va25` reveals that **global voice separation is largely solved** (`6-Lab Accuracy = 92.11% [630/684]`, `Marginal Top-2 Recall = 92.11%`, `Marginal Top-3 Recall = 97.37% [666/684]`; on frozen `te20`, `Top-3 = 97.67%`, `Top-5 = 99.64%`, `True-Lab Block = 92.11%`):

1. **Per-Model Recall Distribution (`15 / 18` models between `76.3%` and `100.0%`):**
   - `claude-opus-5`: **`100.0%` (`38/38`)** | `gpt-6-astra`: **`97.4%` (`37/38`)** | `gemini-3.1-pro-preview`: **`94.7%` (`36/38`)**
   - `gemini-3.6-flash`, `qwen3.8-max`: **`92.1%` (`35/38`)** each | `gpt-5.5`: **`89.5%` (`34/38`)**
   - `claude-opus-4-6`, `claude-opus-4-8`, `claude-sonnet-5`: **`86.8%` (`33/38`)** each
   - `gpt-5.6-sol`, `gpt-5.6-terra`: **`84.2%` (`32/38`)** each
   - `gpt-5.6-luna`, `gemini-3.8-flash`, `kimi-k3`: **`81.6%` (`31/38`)** each | `gemini-3.7-flash`: **`76.3%` (`29/38`)**
   - **The single remaining bottleneck triangle:** `{claude-fable-5 (55.3%), glm-5.3 (57.9%), glm-5.3-flash (60.5%)}`.

2. **Extreme Pairwise Concentration (`6` of `153` pairs = `3.9%` of pairs cause `~59%` of all errors):**
   - **Cross-Lab Distillation-Twin Triangle (`{claude-fable-5, glm-5.3, glm-5.3-flash}`):** Accounts for `37–40` errors (`claude-fable-5 <-> glm-5.3`, `glm-5.3 <-> glm-5.3-flash`, `claude-fable-5 <-> glm-5.3-flash`), plus `claude-fable-5 <-> kimi-k3` (`5` errors). Our Stage I-B `640 x 640` Cross-View QDA audit ([stage_i_full25600d_crossview_within_summary.json](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/results/vox_v2_final/stage_i_full25600d_crossview_within_summary.json)) proved *why*: `claude-fable-5` and `glm-5.3` share nearly identical linear first moments ($\mu_a \approx \mu_b$, `44.74%` linear `640-D` separation) while differing strongly in **second-order cross-layer covariance** ($\Sigma_{W, a} \neq \Sigma_{W, b}$, **`76.32%` [`29/38`] pairwise separation via `640 x 640` Cross-View QDA**!).
   - **Intra-Lab Minor Point-Release Twins:** `gemini-3.7-flash <-> gemini-3.8-flash` (`12` errors) and `gpt-5.6-luna <-> gpt-5.6-terra / sol` (`12` errors combined).

3. **Cycle Topology & Prompt-Genre Concentration:**
   - Under `2^18` bipartite assignment, no single passage can err in isolation: every mistake belongs to a permutation cycle (`58` rows in `2-cycles` [single transpositions], `33` rows in `3-cycles` [cut from `42` -> `33` by Stage I Hodge `I4`!], and `25` rows in `>=4-cycles`).
   - Nearly half of all prompts (`18 / 38 = 47.4%`) have `<= 1` swap (`>= 16/18` models right), whereas `5` short metaphorical or constrained-exposition prompts (`p009` Arctic permafrost, `p076` nostalgic kettle micro-fiction, `p141` Hilbert's Hotel, `p078` teleporter paradox, `p143` Reed–Solomon coding) account for `37%` of all errors, with `37` error rows having posterior top-2 gap `< 0.25`.

---

## 6. Mathematical Formulations of Stages A–I

### 6.1 Heavy-Tail Spherical Geometry & Two-Factor Woodbury Mirror PLDA ([vox_plda.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_plda.py))
To tame $>10\sigma$ outlier channels in transformer residual streams before covariance estimation, we apply elementwise signed-power compression followed by $\ell_2$ normalization (`spow75_l2`):
$$\phi(h) = \frac{\operatorname{sign}(h)\odot |h|^{0.75}}{\max\!\big(\|\operatorname{sign}(h)\odot |h|^{0.75}\|_2,\, 10^{-6}\big)}.$$
Under the unbalanced multi-model prompt-plus-voice model $x_{p, c} = \mu_0 + u_p + \mu_c + B_{\text{len}}(T_{p, c})\Gamma + \epsilon_{p, c}$ with $u_p \sim \mathcal{N}(0, \Sigma_P)$ and $\epsilon_{p, c} \sim \mathcal{N}(0, \Sigma_E)$, Frisch–Waugh–Lovell prompt absorption $M_P = I - P(P^\top P)^{-1}P^\top$ yields exact prompt-imbalance-free voice centroids $\hat\mu_c = ((X - B_{\text{len}}\hat\Gamma)^\top M_P D)(D^\top M_P D)^+$, and scoring uses Woodbury prompt-shadow suppression $\Sigma_\lambda = (1 - \alpha)(\lambda \hat\Sigma_P + \hat\Sigma_E) + \alpha \bar\sigma^2 I$ ($\lambda \ge 1$).

### 6.2 Cross-View Reference-Antenna FWL + Donoho–Gavish–Johnstone Spiked Precision ([fwl_spiked_joint_bayes.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/fwl_spiked_joint_bayes.py))
Because voice and topic subspaces overlap obliquely ($\cos(\mathcal{S}_{\text{voice}}, \mathcal{S}_{\text{topic}}) \to 0.99$), orthogonal topic projection erases genuine voice variance (`-13.98 pp` at `270k` scale). Instead, concatenating content/deep views alongside stylistic/function-word views in a `2,464-D` joint precision matrix $\Sigma_{\text{joint}}^{-1}$ lets deep semantic views act as a **reference antenna** that subtracts unseen prompt shadows out of syntactic views via Schur-complement conditioning without deleting oblique voice directions, regularized via Donoho–Gavish–Johnstone (2018) spiked eigenvalue shrinkage.

### 6.3 Token-Choice Fisher Scores, Log-Euclidean SPD Trajectory Covariance & Zero-Topic Structural Automaton
1. **32-Category Conditional Token-Choice Fisher ([conditional_choice_fisher.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/conditional_choice_fisher.py)):**
   $$g_k(x) = \frac{1}{\sqrt{T}} \sum_{t=1}^T \Big(\mathbf{1}[x_t \in V_k] - P_{\text{obs}}(V_k \mid x_{<t})\Big), \qquad k \in \{1, \dots, 32\},$$
   canceling prompt-driven formatting demand token-by-token against the prefix expectation $P_{\text{obs}}(V_k \mid x_{<t})$.
2. **Multi-Span Rank-24 Log-Euclidean SPD Trajectory Covariance ([vox_extractor_v2.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_extractor_v2.py)):**
   $$\psi_{\text{SPD}}(x) = \operatorname{vech}\!\Big(\log\Big(\frac{1}{T - 3}\sum_{t=2}^{T-1}(z_t - \bar z)(z_t - \bar z)^\top + \epsilon I_{24}\Big)\Big) \in \mathbb{R}^{300},$$
   which is algebraically invariant to any passage-constant prompt shift $u_p$.
3. **58-State Zero-Topic Markov (`45M` Transitions) & 64-Event Overdispersed Conditional Multinomial-Poisson ([structural_markov_fingerprint.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/structural_markov_fingerprint.py), [clade_helmert_and_length_engine.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/clade_helmert_and_length_engine.py)):**
   Conditioning formatting counts $(K_{i, f}, K_{j, f})$ with exposures $(E_{i, f}, E_{j, f})$ on the pair total $K_{+, f} = K_{i, f} + K_{j, f}$ eliminates the unknown prompt formatting rate $\alpha_{p, f}$ in closed form, yielding the exact antisymmetric conditional binomial log-odds:
   $$\ell_{ab}^{\text{Pois}}(i, j) = \sum_{f:\, K_{+, f} > 0} w_f \left[ (K_{i, f} - K_{j, f})\,\Delta\beta_{ab, f} - K_{+, f}\log\frac{E_{i, f}e^{\Delta\beta_{ab, f}} + E_{j, f}}{E_{i, f} + E_{j, f}e^{\Delta\beta_{ab, f}}} \right], \qquad \Delta\beta_{ab, f} = \beta_{a, f} - \beta_{b, f}.$$

### 6.4 Exclusivity Double-Counting Theorem & `Q1`-Safe Doubly-Stochastic MBR ([optimize_quartile_80_90_oof.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/optimize_quartile_80_90_oof.py))
Stage H2 `SetVoice-255k` (`EquivSetAttn`, `73.25%` standalone `va25` / `68.64%` `te20`) already internalizes within-prompt competition via prompt-mean subtraction and `4`-layer permutation-equivariant self-attention over `255,025` grouped Open Pool passages. Feeding `SetVoice` logits *inside* the `tau = 0.55` Pass-1 matrix permanent **double-counts mutual-exclusivity repulsion** (degrading `Q1` short passages by `-1.17 pp`). Instead, computing `SetVoice` permanent marginals $M^{\text{SV}}$ at its natural temperature $\tau_{\text{SV}} = 2.2$ and forming a `Q1`-gated convex mixture in **doubly-stochastic assignment-marginal space**:
$$M^{\text{MBR}}_{G} = (1 - \beta_{\text{SV}}\,g_{\text{len}}(w))\,M^{\text{Ana+Hodge}}_{G} + \beta_{\text{SV}}\,g_{\text{len}}(w)\,M^{\text{SV}}_{G}, \qquad g_{\text{len}}(w) = \sigma\!\Big(\frac{w - 68}{14}\Big),$$
eliminates double-counting while preserving `Q1` short-passage precision.

### 6.5 Stage I: True-Spectrum `25,600-D` Discovery, Conditional Gaussian Twin Scorer & Hodge Graph-Laplacian Clade-CRF ([stage_i_hodge_permutation_router.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/stage_i_hodge_permutation_router.py))

1. **True-Spectrum `25,600-D` Same-Prompt Dual-Gram Ridge (`alpha = 2e-4`):**
   Earlier `25,600-D` pair hyperplanes used trace-scaled ridge $\alpha_{\text{eff}} = \alpha \cdot \operatorname{tr}(G)/P$; because 10 unit-norm views have $\operatorname{tr}(G)/P \approx 20$, `alpha = 0.25` induced $\alpha_{\text{eff}} \approx 5.0$, shrinking `98%` of fine `attn`/`mlp`/role spectrum down to a naive mean difference! Restoring true-spectrum Dual-Gram ridge ($\alpha_{\text{true}} = 2 \times 10^{-4}$, $\alpha_{\text{eff}} \approx 0.004$) unlocked `86.84%` pairwise accuracy on `gemini-3.7-flash <-> gemini-3.8-flash` and `78.95%` on `glm-5.3 <-> glm-5.3-flash` from Open Pool data alone.

2. **Exact Antisymmetric Conditional Gaussian Pair Scorer (`score_conditional_gaussian_pair`):**
   For an unordered rival pair $\{a, b\}$ on rows $(i, j)$ inside group $G$ ($|G| = m \ge 3$), define the pair difference $d_{ij} = z_i - z_j$ and prompt-context anchor $a_{ij} = \frac{1}{2}(z_i + z_j) - \bar z_{G \setminus \{i, j\}}$. Conditioning $d_{ij} \mid a_{ij} \sim \mathcal{N}(\pm(\mu_d + B(a_{ij} - \mu_a)),\, \Sigma_{d \mid a})$ yields the exact log-likelihood ratio:
   $$\ell_{ab}^{\text{CG}}(i, j) = d_{ij}^\top w_{ab} + \big(L_{ab}^\top d_{ij}\big)^\top \big(R_{ab}^\top (a_{ij} - \mu_{a, ab})\big), \qquad L_{ab} R_{ab}^\top \approx 2\Sigma_{d \mid a}^{-1} B_{ab},$$
   which is **strictly odd under row transposition** ($\ell_{ab}^{\text{CG}}(j, i) = -\ell_{ab}^{\text{CG}}(i, j)$) because $d_{ji} = -d_{ij}$ while $a_{ji} = +a_{ij}$!

3. **Hodge Graph-Laplacian Permutation-Consistent Clade-CRF (`hodge_permutation_design`, `fit_hodge_permutation_crf`):**
   On an active $k$-model sibling clade $C = (c_0, \dots, c_{k-1})$ ($k \in \{2, 3, 4, 5\}$, $k! \le 120$) assigned to candidate rows $R = (r_0, \dots, r_{k-1})$ with mean length $\bar T_R \ge 155$ tokens, let $\Pi_k$ denote the $k!$ bijections $\pi : \{0, \dots, k-1\} \to \{0, \dots, k-1\}$. For every adjacent swap $\tau_{u, v}$ exchanging classes $c_u \leftrightarrow c_v$ between rows $(\pi(u), \pi(v))$, each specialist channel $s \in \{1, \dots, 13\}$ emits an antisymmetric edge residual $r_s(\pi, \tau_{u, v})$ relative to the anchor unary difference.
   Because arbitrary pairwise classifiers violate cycle consistency ($r_{ab} + r_{bc} + r_{ca} \neq 0$), we solve the weighted **Hodge Graph-Laplacian least-squares system** on the Cayley transposition graph of $S_k$ with zero-mean gauge fixing:
   $$H = \left(D^\top W D + \frac{1}{k!}\mathbf{1}_{k!}\mathbf{1}_{k!}^\top\right)^{-1} D^\top W R \;\in\; \mathbb{R}^{k! \times P_{\text{param}}},$$
   where $D$ is the directed edge-incidence matrix of $\Pi_k$ and $W = \operatorname{diag}(\sqrt{p_0(\pi) p_0(\pi')})$ weights edges around the high-probability ambiguity frontier of $p_0(\pi) = \operatorname{softmax}(S_{\text{base}}(\pi))$.
   - **Exact Zero-Weight & Conservative Invariance:** At $\theta = 0$, $S(\pi; 0) = S_{\text{base}}(\pi)$ reproduces baseline marginals with `0.0` numerical error; if a specialist is purely unary, $H$ recovers its exact conservative permutation potential to $< 2.6 \times 10^{-16}$.
   - **`1 : 4 : 16` Hierarchical Shrinkage (`429` nominal parameters, `df_eff = 28.9`):** Decomposing weights as $\theta_{s, (a, b)} = \theta_s^{\text{global}} + \theta_{s, \text{clade}}^{\text{clade}} + \theta_{s, (a, b)}^{\text{pair}}$ with ridge penalties $(1, 4, 16)\lambda$ lets all 28 intra-clade pairs share global specialist reliability while allowing sparse pair overrides only when strongly supported.
   - **Mass-Preserving Doubly-Stochastic Marginal Update (`apply_doubly_stochastic_hodge_update`):**
     $$M'_G[R, C] = M_G[R, C] + \omega_C \big(M_{\text{Hodge}}(\theta) - M_{\text{Base}}(0)\big),$$
     preserving both row sums and column sums of $M_G$ to $< 6.7 \times 10^{-16}$ because $M_{\text{Hodge}}(\theta)$ and $M_{\text{Base}}(0)$ are both doubly stochastic (`1`-sum rows and columns)!

---

## 7. Compact 1-Line Switchable Human-vs-LLM Detector (`HC3`, `Pangram`, & `ACL 2024 RAID`)

Switching `VoxVoiceDetector(mode="human_vs_llm")` transfers our compact 2-layer (`L5 + L23`) + `302-D` Newton decoding-physics / Log-Euclidean SPD covariance / 8-role syntactic Markov pipeline ([vox_detector.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_detector.py), [colab_raid_human_vs_llm.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/colab_raid_human_vs_llm.py)) directly to Human-vs-LLM detection (`0.714 ms/passage` head latency):

| Benchmark & Generalization Regime | `AUROC` | Balanced Accuracy | `TPR @ 1% FPR` | Key Architectural Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`HC3` 5-Domain Stratified Test (`Qwen3-4B Compact2L + OOD Guard`)** | **`1.0000`** | **`99.76%`** | **`100.00%`** | `302-D` zero-hidden-state physics/SPD/Markov alone gets `0.9959` `AUROC`! |
| **`HC3` 5-Domain Leave-One-Domain-Out (`LODO` Macro Mean)** | **`0.9968`** | **`97.88%`** | **`98.08%`** | Domain-invariant across held-out `finance`, `medicine`, `eli5`, `wiki`, `open_qa` |
| **`Pangram` Zero-Shot Unseen Frontier Labs (`Qwen + Moonshot` Held Out)** | **`0.9999`–`1.0000`** | **`99.30%`–`99.52%`** | **`99.55%`–`100.00%`** | Multi-voice human manifold + radial Mahalanobis OOD guard catches unseen labs |
| **`ACL 2024 RAID` Clean 8-Domain Benchmark (`11` Generators)** | **`1.0000`** | **`100.00%`** | **`100.00%`** | Exact prompt-disjoint cross-domain separation across 8 prose/code/news genres |
| **`ACL 2024 RAID` Strictly Zero-Shot Unseen Families (`GPT-4`, `Llama-Chat`, `Mistral`)** | **`1.0000`** | **`99.35%`** | **`100.00%`** | Zero-shot transfer to entirely unseen closed & open-weight model families |

---

## 8. Key Falsifications & Negative Results (What Did *Not* Work and Why)

| Falsified Hypothesis | Observed Delta | Mathematical Root Cause |
| :--- | :---: | :--- |
| **Hard Orthogonal Topic Erasure (`LEACE` on `270k` hidden states / logits)** | `-7.50 pp` to `-13.98 pp` | Topic and voice subspaces overlap obliquely ($\cos \to 0.99$); orthogonal projection deletes inter-model verbosity and hedging axes. Solved via Cross-View Reference-Antenna FWL (`+3.7 pp`). |
| **Gaussian OAS Shrinkage on Raw Transformer Activations** | `-6.14 pp` | Heavy-tailed $>10\sigma$ massive activations collapse OAS shrinkage $\alpha \to 0.02$; solved via `spow75_l2` signed-power spherical geometry (`+2.92 pp` Val / `+3.76 pp` Test). |
| **Feeding `SetVoice` Set-Attention Logits Inside `tau = 0.55` Pass-1 Permanent** | `-1.17 pp` on `Q1` | Double-counts mutual exclusivity already computed inside `EquivSetAttn`; solved via Doubly-Stochastic Assignment-Marginal MBR mixing at natural $\tau_{\text{SV}} = 2.2$. |
| **Unnormalized Additive Log-Odds Stacking (`sum(w) > 1.0`)** | `-2.90 pp` | Artificially lowers effective $\tau_{\text{dp}}$, saturating $M^0 \to 0.999$ and shutting off Pass-2 binary ambiguity entropy $(4 p_a(1 - p_a))^{0.45}$. |
| **Global Unary Mixing of Lower-SNR Auxiliary Modalities (`Stage E 56%`, `Stage F 43%`, `Stage G 59%`)** | `-1.31 pp` (`82.60% -> 81.29%`) | Dilutes `8B/9B + 270k 4B` unary log-odds globally across all 18 classes; routing them strictly inside the `1:4:16` L2-penalized `Q4` Stage I Hodge Clade-CRF reversed `-1.31 pp` into `+0.44 pp` (`va25`) and `+0.72 pp` (`te20`) with `0` regressions! |
| **Removing `< 95`-Token `Q1` Guard or Applying Hodge Below `mean_tl = 155`** | `-1.17 pp` on `Q1` | Short `< 65`-word passages rely on global `18x18` permanent coupling against the 14 non-clade models; local `k!`-clade overwriting amplifies short-sample variance. |

---

## 9. Complete 22-Module `src/ntl_ext` & Script Map

| Module / Script | Role & Key Exports |
| :--- | :--- |
| [config_data.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/config_data.py) | Deterministic `make_split_55_25_20(seed=42)`, `normalize_text`, 6-lab taxonomy, and `score_predictions`. |
| [lda_basis.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/lda_basis.py) | Exact streaming Ledoit–Wolf Shrinkage LDA, heteroscedastic QDA, and OOF score calibration heads. |
| [syntactic_residuals.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/syntactic_residuals.py) | Closed-class function-word, punctuation, and syntactic role vocabulary anchors. |
| [vox_plda.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_plda.py) | Two-factor Woodbury Mirror PLDA, `spow75_l2` geometry, MAP adaptation, and 6-lab hierarchical specialists. |
| [vox_extractor_v2.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_extractor_v2.py) | `VoxCompactExtractor`: early-exit `L5/L13/L23` `attn`/`mlp`, Wiener cross-role residuals, SPD log-cov, Lévy areas, Newton $\beta$-MLE. |
| [hard_residual_supcon.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/hard_residual_supcon.py) | `SubCenterAdaFace` and intra-lab circle contrastive loss primitives. |
| [vox_moe.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_moe.py) | `SparseMoESupConNet` and residual-anchored `VoxMoERouter` (benchmarked head-to-head against 0-MoE in [evaluate_moe_vs_monolithic.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/evaluate_moe_vs_monolithic.py)). |
| [vox_detector.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/vox_detector.py) | Drop-in 1-line switchable `VoxVoiceDetector` (`multiclass` <-> `human_vs_llm` <-> `open_set_verify`). |
| [topic_alignment.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/topic_alignment.py) | Cross-layer orthogonal Procrustes alignment utilities. |
| [hard_mistake_contrastive.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/hard_mistake_contrastive.py) | Decoupled-`AdamW` `Mistake-XBM-4096` SupCon, `Raw-5120D` ResNet, and Top-12 pairwise SuperMixup specialists. |
| [fwl_spiked_joint_bayes.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/fwl_spiked_joint_bayes.py) | Cross-View Reference-Antenna FWL absorption + Donoho–Gavish–Johnstone (2018) spiked joint-Bayesian precision. |
| [oblique_discriminant.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/oblique_discriminant.py) | Behrens–Scharf voice-guarded oblique erasure and low-rank heteroscedastic Friedman-RDA PLDA. |
| [analytical_kernel_mcca.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/analytical_kernel_mcca.py) | Closed-form `ArcCos1` Orthogonal Random Feature Kernel Ridge (`M=6144`), MAXVAR MCCA, and 153-pair WLW coupling. |
| [lora_voice_expert.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/lora_voice_expert.py) | Dual-Band Rank-Stabilized `rsLoRA` (`L2..5` + `L20..23`) + `90k` Mirror PLDA helpers. |
| [transductive_competition.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/transductive_competition.py) | `SlackSinkhornBalancedDecoder` and ICML-2022 `LAMEGraphRefiner` with prompt-shadow repulsion. |
| [structural_markov_fingerprint.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/structural_markov_fingerprint.py) | `TopicBlindStructuralAutomaton` (`K=58` zero-topic states) and `UnifiedStructuralMarkovClassifier`. |
| [codex_prompt_permanent_and_interaction.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/codex_prompt_permanent_and_interaction.py) | Blind text-only `LatentPromptClusterer` (`ARI = 1.0000`) and `2^18` exact subset-permanent engine. |
| [engine_80pct_swap_and_robust_dp.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/engine_80pct_swap_and_robust_dp.py) | Outlier-guarded `robust_outlier_permanent_marginals` (`mbr_hungarian`) and partial/singleton batch safety. |
| [paired_difference_clade_fisher.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/paired_difference_clade_fisher.py) | `25,600-D` Dual-Gram paired-difference Fisher hyperplanes and binary-ambiguity-entropy-gated Pass-2 permanent. |
| [clade_helmert_and_length_engine.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/clade_helmert_and_length_engine.py) | $O(k \cdot d)$ Sherman–Morrison heteroscedastic Helmert contrast likelihood and `ConditionalPoissonFormattingScorer`. |
| [clade_geometry_and_multirow_decoder.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/clade_geometry_and_multirow_decoder.py) | `H_7` orthonormal observer-disagreement contrasts, node-free clade geometry, and Laplace complement-permanent marginalizer. |
| [stage_i_hodge_permutation_router.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/stage_i_hodge_permutation_router.py) | **Stage I:** `hodge_permutation_design`, 35x batched-GEMM `fit_hodge_permutation_crf`, `score_conditional_gaussian_pair`, and `apply_doubly_stochastic_hodge_update`. |
| [optimize_quartile_80_90_oof.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/optimize_quartile_80_90_oof.py) | Official Track-A & Track-B length-quartile + Stage I Hodge synthesizer and frozen `te20` evaluator. |
| [evaluate_stage_i_hodge_ladder.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/evaluate_stage_i_hodge_ladder.py) | Sequential `I0 -> I1a -> I1b -> I2 -> I4` Stage I Hodge ablation, cycle-topology, and frozen `te20` auditor. |
| [vox_v2_270k_kaggle_submission.ipynb](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/notebooks/vox_v2_270k_kaggle_submission.ipynb) | Self-contained 48-cell AST-verified standalone Kaggle submission notebook embedding all 22 modules. |
| [02_vox_compact_voice_and_human_vs_llm.ipynb](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/notebooks/02_vox_compact_voice_and_human_vs_llm.ipynb) | Self-contained 18-cell AST-verified compact voice & 1-line switchable Human-vs-LLM notebook. |
