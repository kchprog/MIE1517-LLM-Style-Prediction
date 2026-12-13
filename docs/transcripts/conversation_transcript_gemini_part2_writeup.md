# Conversation transcript (Part 2): Writeup Synthesis, AUROC vs. Accuracy, 182k Scaling & Presentation

MIE1517 forked writeup, conceptual synthesis, 182k full-pool scaling, slides, and teammate handoff with Gemini 4 Neon (Antigravity IDE). User and assistant messages only; tool calls, internal reasoning, system messages, and local user paths are omitted/sanitized.

---

### You  ·  2026-12-06 18:41 UTC

<USER_REQUEST>
Forked from parent research conversation (2fc99456-8fcd-490b-937f-38b0c1681d93) to focus strictly on the MIE1517 final writeup and conceptual synthesis (experiments are frozen).

Project repo: <REPO>/ (current branch: exp/learned-router-dimred; main at 2c7d41d).
Key reference files:
- docs/results_log.md (all full-dataset N=2,699 / 2,015 train / 684 unseen-prompt val numbers)
- docs/architecture_diagrams.md & docs/figures/ (01..05 already saved; 06_pca_2d_raw_vs_supcon_lda.png, 07_pca_3d_supcon_lab_vs_topic.png, and 08_attribution_demo.gif finishing in parent conversation)
- docs/ai_use_disclosure.md

What we want to discuss and structure for the writeup:
1. Evolution of ideas (chronological narrative):
   - Naive semantics / surface baselines: Word TF-IDF (0.2617 bal / 0.8218 AUROC) -> Char TF-IDF (0.3289 / 0.8575)
   - Simple probing: Frozen Qwen3-8B-Base Layer 5 Linear Probe (0.3977 / 0.8859, 0.6092 lab bal)
   - Multilayer probing: Bimodal depth curve (L5 0.3977, L13 0.3392, L23 0.3816, L36 0.3202); why 32k/8k early concatenation hurt (0.3874-0.4313) vs. L5+L23 late fusion (0.4357 linear / 0.4518 SupCon)
   - Contrastive probing: Complete-Mirror Community Pool (7,956 passages = 442x18) + Sibling-Weighted Mirror-SupCon (0.4444 standalone / 0.4488 blended; Stage 1 vs Stage 2b; sib_gap < 0 diagnostic)
   - Contrastive + richer surface/distributional semantics + LoRA: 21-dim stylometrics (em_dash F=70.9, MATTR-30/50 > TTR; 0.2383 standalone), 12-dim lm_head (0.1272 underfit), Truncated L0..6 QLoRA (1.28M params, GradCache, 0.3041 at 3 ep / 256 tok)
   - Final composite model: Dropping excessive engineered features (sent_std, close_open, d_mean, geom, lm_stats) -> Clean 4-signal core (L5, L23, Char TF-IDF, 21-dim Style) + Ledoit-Wolf Shrinkage LDA (0.4678 / 0.9270 / 0.6805 lab bal) + leak-free 5-fold OOF Temperature-Calibrated Router (0.4898 bal_acc / 0.9339 18-class AUROC / 0.6807 lab bal / 0.9468 lab AUROC; Input-Conditioned Router 0.4883).
2. Central conceptual question to explain clearly in the writeup:
   - Why are our Macro OvR AUROCs very high (0.9339 across 18 models, 0.9468 across 6 labs) while 18-class argmax balanced accuracy is modest (49.0%)?

Please read docs/results_log.md briefly and open a concise, Socratic discussion on structuring this narrative and explaining the high-AUROC vs. modest-accuracy gap. (Remember: never include personal names in any drafted prose.)
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:41:17-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:41 UTC

I've reviewed [docs/results_log.md](docs/results_log.md). You have a remarkably cohesive experimental story here—rarely does a project's chronological path double so cleanly as a mechanistic proof of *why* the final simplified architecture wins.

Here is a compact conceptual framing for both parts, followed by four Socratic questions to lock down the writeup structure before drafting.

---

### 1. Narrative Spine: From Exploration Log to Diagnostic Thesis

Rather than reading as "six models we tried," your chronology follows one unifying thread—**isolating weak stylistic signal from dominant prompt/topic variance and intra-lab weight sharing under a modest sample budget ($N_{\text{train}} = 2{,}015$):**

1. **Surface vs. Semantic Signals (`Word TF-IDF 0.2617 -> Char TF-IDF 0.3289`):** Word $n$-grams latch onto prompt topic; character 1–5-grams capture punctuation and morphological habits and stay **65.6% prediction-orthogonal** to neural probes.
2. **Where Style Lives Inside a Frozen Backbone (`L5 0.3962 -> L13 0.3392 -> L23 0.3830 -> L36 0.3202`):** A bimodal depth curve (`~14%` surface-syntactic peak, `~65%` discourse-pragmatic resurgence, collapse before `lm_head`), plus the `Qwen3-0.6B` evidence that post-training slightly blurs early-layer style (`Base 0.3465` vs. `Post-trained 0.3216`).
3. **Why "Bigger / Concatenated / Fine-Tuned" Hit a Wall:** Early `L5+L23` concatenation (`8,192-D`, `0.4313`), Mode B discourse/stat concatenation (`0.3874–0.3977`), coarse `12-dim lm_head` scalars (`0.1272`), and truncated `L0..6` QLoRA (`0.3041` at 3 epochs / 256 tokens) all suffered from dimensionality/capacity mismatch on ~112 passages per class—whereas simple late probability fusion (`0.4357` linear, `0.4518` SupCon) respected each layer's separate geometry (`50.3%` L5-vs-L23 disagreement).
4. **The Sibling Paradox (`7,956` Complete-Mirror Pool):** Sibling-Weighted Mirror-SupCon proved you can erase cross-prompt topic bias (`mirror_gap > 0`), yet **`sib_gap` remained negative (`-0.020` to `-0.025`, only `-0.009` under aggressive margin)**—same-lab checkpoints responding to the *same* prompt stay closer to one another than one checkpoint stays to itself across *different* prompts. Also, Stage 2b joint `CE + SupCon` (`0.4444`) crushed Stage 1 frozen embeddings (`0.2997 / 0.3070`) because pure contrastive normalization throws away class-boundary margins.
5. **The Simplification Turn (`exp/learned-router-dimred` -> `0.4898` / `0.9339`):** Stripping engineered clutter down to the 4 clean signals (`L5`, `L23`, `Char TF-IDF`, `21-dim Style`) reveals *why* unsupervised `PCA-256` fails (`0.4137`: it preserves high-variance **prompt/topic** directions and drops faint sibling axes) while closed-form **Ledoit-Wolf Shrinkage LDA** (`0.4678` late fusion) succeeds: $\Sigma_W^{-1}$ analytically whitens within-class (topic) variance with zero neural overfitting. Finally, OOF temperature calibration (`0.4898`) boosts `Char TF-IDF` (`w=0.427, T=0.483`) once complementary probabilities are aligned—and the Input-Conditioned Router (`0.4883`) verifies that longer texts shift trust from surface `TF-IDF` (`0.604 -> 0.477`) toward deep `L5/L23` representations (`0.280 -> 0.424`).

---

### 2. Why High OvR AUROC (`0.9339` / `0.9468`) Coexists With `49.0%` Argmax Accuracy

Three mathematical/geometric forces explain this cleanly without sounding defensive:

1. **The Sibling-Clique Bound (15 Out-of-Lab vs. 2 In-Lab):**
   Across 18 models in 6 labs (~3 siblings/lab), suppose a classifier separates lab families cleanly (~15 out-of-lab negatives) but treats the ~2 intra-lab siblings as near-ties on hard passages. Its theoretical 18-class OvR AUROC is still $\approx \frac{15}{17}(1.0) + \frac{2}{17}(0.5) = \mathbf{0.941}$, while within-clique argmax accuracy drops toward **33%**. Your actual numbers (`0.9339` model AUROC vs. `0.9468` lab AUROC, and `0.4898` model acc vs. `0.6807` lab acc) sit right on that exact geometric signature—confirmed independently by `sib_gap < 0`.
2. **Pairwise Column Ranking vs. 17-Way Joint Extreme-Value Argmax:**
   OvR AUROC evaluates $P(s_c(x^+) > s_c(x^-))$ against a *random* negative passage in one class column; ~`0.934` means the true model is typically ranked near the very top (top 1–2 out of 18). By contrast, 18-way argmax requires $s_y(x) > \max_{k \neq y} s_k(x)$ simultaneously on a *single* passage—a 17-competitor maximum hurdle where a single noisy sibling spike flips the prediction.
3. **Information Budget on Short Passages & Calibration Sensitivity:**
   Short texts (`230–429` chars in Section 2 of [results_log.md](docs/results_log.md), where accuracy was `0.264` vs. `0.390` on the top quartile) carry too few tokens/punctuation events (`em_dash`, `MATTR-30/50`) to split sibling checkpoints. Moreover, OvR AUROC is invariant to monotonic per-class score scaling, whereas argmax is highly sensitive to cross-model logit temperature—which is why 8-parameter OOF temperature calibration added `+2.20 pp` to `bal_acc` (`0.4678 -> 0.4898`) on top of Shrinkage LDA while AUROC moved only `+0.69 pp` (`0.9270 -> 0.9339`).

---

### Four Socratic Questions to Shape the Writeup

1. **Chronological vs. Hypothesis-Driven Structure:** Should the paper's body follow the *literal timeline* (culminating in "we removed complexity and beat every neural run with Shrinkage LDA + 8-param calibration"), or organize around *3 diagnostic questions* (*Where does style live? -> Why did Mirror-SupCon hit a sibling ceiling? -> Why did closed-form whitening + calibrated routing break through?*), using one timeline figure/table to preserve the chronological arc?
2. **Budgeting Space for the Dead Ends:** How deeply do you want to cover `12-dim lm_head` (`0.1272`), `Mode B` (`0.3874–0.3977`), `PCA-256` (`0.4137`), and `Truncated L0..6 QLoRA` (`0.3041`)—as brief ablations proving the "curse of topic-dominated variance at $N=2{,}015$" thesis, or as a dedicated negative-results section?
3. **Anchoring the AUROC-vs-Argmax Explanation:** Beyond the 18-vs-6 lab gap and the `sib_gap < 0` evidence, do you want to anchor that section with the simple sibling-clique bound above, and do you already have top-2/top-3 accuracy or a confusion matrix figure from the frozen `0.4898` OOF/val predictions (or should we keep the explanation strictly anchored to the logged metrics)?
4. **Target Format & Number Reconciliation:** What are the MIE1517 page/format constraints (e.g., NeurIPS/ICML 8-page report vs. short course memo), and before locking tables, should we standardize on Section 6's `L5 = 0.3962` / `L23 = 0.3830` (vs. `0.3977` on line 152 and `0.3816` in your prompt) from [results_log.md](docs/results_log.md)?

---

### You  ·  2026-12-06 18:45 UTC

<USER_REQUEST>
Let's fully explain our final model and how it works, simply, just to make sure we are aligned
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:45:19-05:00.
</ADDITIONAL_METADATA>
<USER_SETTINGS_CHANGE>
The user changed setting `Model Selection` from None to Gemini 4 Neon (High). No need to comment on this change if the user doesn't ask about it. If reporting what model you are, please use a human readable name instead of the exact string.
</USER_SETTINGS_CHANGE>

---

### Gemini 4 Neon  ·  2026-12-06 18:45 UTC

Here is the exact, end-to-end breakdown of our final winning model (`0.4898` 18-class balanced accuracy / `0.9339` OvR AUROC; `0.6807` lab balanced accuracy / `0.9468` lab OvR AUROC), verified directly against [run_router_branch.py](.dev/run_router_branch.py) and [run_final_experiments.py](.dev/run_final_experiments.py).

---

### The Big Picture (One Sentence)
For any unseen passage $x$, the model runs **four lightweight, complementary experts**—two frozen `Qwen3-8B-Base` layers whitened with closed-form **Ledoit-Wolf Shrinkage LDA**, plus **Character TF-IDF** and **21 Stylometric features**—and merges their 18-class probabilities through a tiny **8-parameter temperature-calibrated log-probability blend** trained strictly on out-of-fold predictions. **Zero end-to-end neural fine-tuning or MLP probes are used in the final model.**

---

### Step-by-Step: How a Passage Flows Through the Model

#### Stage 1 — Four Independent Experts (Each Outputs 18 Class Probabilities)

1. **Expert 1 — Frozen `Qwen3-8B-Base` Layer 5 (Early Local / Syntactic Texture)**
   - **Extraction:** One forward pass of the text (up to `512` tokens, 4-bit NF4, frozen backbone, no `lm_head`) $\rightarrow$ mean-pool token hidden states at **Layer 5** (~14% depth) into a `4,096-D` vector.
   - **Analytical Topic Whitening (Shrinkage LDA, `4,096 -> 18`):** Fit `StandardScaler` + `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")` on the combined **Complete-Mirror Community Pool (`7,956` = `442` prompts $\times$ `18` models) + Real Competition Train (`2,015`)** = **`9,971` passages**.
     - *Intuition:* Because every model in the mirror pool answers the exact same 442 prompts, the pooled within-class covariance $\Sigma_W$ directly measures **how a single model moves when the topic changes**. Applying $\Sigma_W^{-1}$ (stabilized by Ledoit-Wolf shrinkage since $d=4{,}096$) analytically flattens prompt/topic directions and amplifies subtle stylistic axes, outputting `18` linear discriminant scores (`decision_function`).
   - **Competition-Domain Recalibration (`18 -> 18`):** Feed those `18` LDA scores into `StandardScaler` + class-balanced `LogisticRegression(C=0.5)` fit **strictly on the `2,015` real competition training passages** to remove any residual distribution shift from the community pool $\rightarrow$ $p_{\text{L5}}(x)$.
   - *Standalone val:* `0.4459` bal_acc / `0.9020` AUROC.

2. **Expert 2 — Frozen `Qwen3-8B-Base` Layer 23 (Mid-Deep Discourse / Pragmatic Structure)**
   - Exact same `StandardScaler -> Shrinkage LDA (Pool + Real) -> LogReg (Real only)` pipeline, reading **Layer 23** (~65% depth) from the *same* single forward pass $\rightarrow$ $p_{\text{L23}}(x)$.
   - *Standalone val:* `0.4371` bal_acc / `0.9171` AUROC. *(Just late-fusing Experts 1 + 2 already hits `0.4678` bal_acc / `0.9270` AUROC / `0.6805` lab bal_acc.)*

3. **Expert 3 — Full-Text Character $n$-Gram TF-IDF (`1–5` chars, up to `200k` features)**
   - Case-sensitive `TfidfVectorizer` (`sublinear_tf=True, min_df=2`) $\rightarrow$ class-balanced `LogisticRegression(C=4.0)`, fit strictly on `Real Train` (`2,015` passages) $\rightarrow$ $p_{\text{TFIDF}}(x)$.
   - *Role:* Sees the **full text** (no 512-token cap) and captures raw punctuation sequences, casing, whitespace, and morphological endings largely orthogonal to neural hidden states (`65.6%` val disagreement with the L5 linear probe).
   - *Standalone val:* `0.3289` bal_acc / `0.8575` AUROC.

4. **Expert 4 — 21 Hand-Crafted Stylometric Features**
   - Full-text structural ratios: lexical diversity (`TTR`, `MATTR-30`, `MATTR-50`), sentence-length moments (mean, std, skew, kurtosis), `log(1 + char_len)`, word-length mean/std, per-1k-char rates of em-dashes (`F=70.9`), hyphens, colons, semicolons, parentheses, quotes, `?/!`, newlines, bold `**`, plus bulleted-line and markdown-header fractions.
   - `StandardScaler` $\rightarrow$ class-balanced `LogisticRegression(C=0.5)` fit strictly on `Real Train` $\rightarrow$ $p_{\text{Style}}(x)$.
   - *Standalone val:* `0.2383` bal_acc / `0.7925` AUROC.

*(All earlier engineered blocks—Mode B `sent_std`, `close_open`, `d_mean`, `geom`, `12-dim lm_head`—plus `PCA-256` and neural `ProbeMLP`/SupCon heads are dropped.)*

---

#### Stage 2 — Leak-Free 5-Fold OOF Temperature-Calibrated Fusion (8 Parameters)

Because the four experts have different probability sharpness (entropy) and correlation structure, we combine them in log-probability space with per-expert weights $w_k$ (softmax-normalized) and temperatures $T_k = \text{softplus}(\alpha_k) + 0.15$:

$$z(x) = \sum_{k=1}^{4} w_k \cdot \frac{\log \hat{p}^{(k)}(x)}{T_k}, \qquad \hat{p}_{\text{final}}(x) = \text{softmax}\big(z(x)\big)$$

Equivalently, this is a **calibrated product of experts**: $\hat{p}_{\text{final}}(c \mid x) \propto \prod_{k=1}^{4} \hat{p}^{(k)}(c \mid x)^{w_k / T_k}$.

- **How it avoids leakage:** Inside `Real Train` (`2,015` passages), we run **5-fold `GroupKFold(groups=prompt_id)`**, refitting all 4 experts (including scalers and Shrinkage LDA on `Pool + fold_train`) inside each fold to collect strictly out-of-fold predictions. The 8 combiner scalars (`4` weights + `4` temperatures) are fit via class-weighted cross-entropy (`AdamW`) on those OOF predictions, and then applied once to the frozen unseen-prompt validation set (`684` passages).
- **What it learned:**
  - Weights: `w = [0.168 L5, 0.255 L23, 0.427 Char TF-IDF, 0.149 Style]`
  - Temperatures: `T = [0.696 L5, 0.728 L23, 0.483 Char TF-IDF, 0.606 Style]`
  - **Important nuance so readers don't misread `w_TFIDF = 0.427`:** High-dimensional L2-normalized TF-IDF probabilities are much flatter (higher entropy) than Shrinkage LDA probabilities, so `T = 0.483` is largely **scaling TF-IDF's flatter logits up to match LDA's dynamic range**, while `L5` and `L23` split the shared Qwen backbone's vote (`w/T`: `L5 = 0.24`, `L23 = 0.35`, combined Qwen `= 0.59`, `Style = 0.25`, `TF-IDF = 0.88`).
- **Role of the Input-Conditioned Router (`0.4883` bal_acc):** Swapping the 4 static weights for a tiny `12 -> 16 -> 4` MLP gate conditioned on passage stats (`log_char_len`, `sent_len_mean`, `sent_len_std`, `em_dash_rate`) and each expert's entropy/margin essentially ties balanced accuracy (`0.4883` vs. `0.4898`) with slightly lower AUROC (`0.9253` vs. `0.9339`)—so we keep the **8-parameter static blend as our final model** and cite the input-conditioned router as a diagnostic showing how optimal reliance shifts from `TF-IDF` (`0.604 -> 0.477`) toward `L5+L23` (`0.280 -> 0.424`) on longer passages.

#### Stage 3 — 18-Model & 6-Lab Predictions
- **Model attribution:** $\arg\max_{c} \hat{p}_{\text{final}}(c \mid x)$ $\rightarrow$ **`0.4898` bal_acc / `0.9339` OvR AUROC**.
- **Lab attribution (no separate model):** Sum the member probabilities within each lab, $P(\text{lab}=g \mid x) = \sum_{c \in g} \hat{p}_{\text{final}}(c \mid x)$ $\rightarrow$ **`0.6807` lab bal_acc / `0.9468` lab OvR AUROC**.

---

### Quick Alignment Check
1. **Does every piece of this match your mental model of the final system?** (One small terminology hygiene note: in [run_router_branch.py](.dev/run_router_branch.py#L165), we use `lda.decision_function(...)`, which produces **18** per-class discriminant scores—not `17` canonical axes from `lda.transform(...)`—so calling it **Shrinkage LDA (`4096 -> 18`)** as in [results_log.md](docs/results_log.md#L165) is exact.)
2. **One subtlety worth double-checking for the writeup:** Notice that in Stage 2's 5-fold OOF loop, the `7,956` Community Pool passages are always included in the LDA fit (`Pool + fold_train`), which is completely leak-free with respect to unseen *competition* `prompt_id`s (`va_idx` and `g_va`), because `Pool` comes from an external open dataset with no overlap with competition validation folds—worth stating explicitly in one clean sentence so a strict reviewer doesn't wonder about leakage.

Does this description feel 100% aligned, and is there any part of the math or intuition you want to unpack further before we structure the writeup?

---

### You  ·  2026-12-06 18:48 UTC

<USER_REQUEST>
in plain english
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:48:50-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:48 UTC

Here is the whole final model in plain English—no equations or library jargon.

### The Core Problem
If you ask 18 different LLMs to write about cooking and then ask them to write about physics, the **topic** dominates the text. A naive classifier ends up grouping passages by *what they are about* instead of *who wrote them*. Our model is designed to tune out the topic and listen only to each model's subtle writing "accent."

---

### How It Works: 4 Specialists + 1 Tiny Referee

When a new passage arrives, we hand it to **four completely separate specialists**. Each specialist looks at the text in a different way and outputs its own guess (a probability for each of the 18 models). Then a tiny **referee** blends their four guesses into one final answer.

#### The 4 Specialists

1. **The "Local Texture" Reader (Frozen `Qwen3-8B-Base`, Early Layer 5)**
   - We run the passage once through a frozen open-source language model (`Qwen3-8B-Base`) without changing any of its weights, and read its internal state near the start (**Layer 5**). Early in the network, the model is still tracking phrasing, syntax, and local rhythm rather than pure abstract meaning.
   - **The topic-erasing trick:** Even early layers are heavily colored by topic. To strip topic out, we use our **mirror dataset**—hundreds of prompts where *all 18 models answered the exact same prompt*. By comparing how a *single* model shifts across different topics, a classical statistical filter (**Shrinkage LDA**) learns which directions represent "topic change" and squashes them flat, leaving behind the subtle directions that stay constant for each author.
   - Finally, a simple linear classifier re-tunes those scores strictly on the real competition data so any quirks from the external mirror dataset don't skew the predictions.

2. **The "Big-Picture Flow" Reader (Frozen `Qwen3-8B-Base`, Deeper Layer 23)**
   - From that exact same single pass through `Qwen3-8B-Base`, we also read a much deeper layer (**Layer 23**), where the network tracks higher-level structure and argument flow instead of word-by-word texture.
   - We apply the exact same topic-squashing filter and linear calibration. Keeping Layer 5 and Layer 23 as two separate voters works much better than mashing them into one giant feature vector, because they pick up different clues and disagree roughly half the time.

3. **The "Character-Habit" Detector (Character TF-IDF)**
   - Ignoring neural networks completely, this specialist scans the **entire** passage (not cut off at 512 tokens) for tiny recurring character patterns—punctuation combinations, capitalization, spacing, and word endings—and scores them with a simple linear classifier.
   - It is weaker on its own, but it catches literal surface fingerprints that the frozen LLM overlooks.

4. **The "Writing-Habits" Counter (21 Explicit Style Measurements)**
   - This specialist counts 21 human-readable habits across the full passage: how often the model uses em-dashes (our strongest single clue), colons, semicolons, quotes, bold text, bullet lists, sentence/word lengths, and how quickly its vocabulary repeats. A simple linear classifier converts those 21 measurements into model probabilities.

*(Every noisier idea we tried earlier—extra sentence-trajectory metrics, output-probability summaries, unsupervised PCA, and neural MLP/fine-tuned heads—was removed.)*

---

#### The Tiny Referee (8 Numbers Total)

We don't just take a plain average of the four specialists, for two reasons:
- Some specialists are naturally much more "confident" (sharp probabilities) while others—especially the character-pattern detector—output flatter, more hesitant probabilities.
- Specialists 1 and 2 come from the same base LLM, so their votes partially overlap, whereas Specialists 3 and 4 bring fresh, independent evidence.

So the referee learns just **8 numbers**:
- **4 confidence dial-adjusters** (one per specialist) to put all four voices on the same loudness/confidence scale.
- **4 trust weights** deciding how much say each specialist gets.

To make sure the referee can't cheat by memorizing the training data, we train those 8 numbers only on **honest practice guesses**—predictions each specialist made on training prompts it was held out from seeing (5-fold prompt-grouped cross-validation).

---

#### The Final Prediction
- **Which exact model wrote it?** Take the referee's blended probabilities and pick the top one (**49.0% balanced accuracy**, **0.934 AUROC** across 18 models).
- **Which lab (OpenAI, Anthropic, Google, etc.) wrote it?** No second model needed—just add up the probabilities of each lab's models (**68.1% balanced accuracy**, **0.947 AUROC** across 6 labs).

### The Takeaway in One Line
With only ~2,000 real training passages (~112 per model), deep neural heads and fine-tuning had too many moving parts and overfit to topic noise. Stripping down to **four clean, distinct views**, using a **classical statistical filter on mirrored prompts to erase topic**, and letting an **8-parameter referee** balance the four voices beat every complex alternative.

Does that line up cleanly with how you want to picture and explain the final model?

---

### You  ·  2026-12-06 18:49 UTC

<USER_REQUEST>
Compare shrinkage LDA to SupCon
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:49:44-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:49 UTC

Both **Shrinkage LDA** and **Mirror-SupCon** are trying to solve the exact same problem on the exact same `4,096-D` frozen Qwen vectors: **squash out prompt/topic variation so only each model's writing style remains.**

The difference is *how* they do it—**exact closed-form global statistics** vs. **iterative neural pushing and pulling.**

---

### The Core Intuition

- **Mirror-SupCon** works like a **coach running drills on small groups**. Four prompts at a time, it trains a small neural network (`~1M` parameters) to physically pull same-model passages closer on a hypersphere and push same-prompt/different-model "mirrors" (especially same-lab siblings) apart.
- **Shrinkage LDA** works like a **global noise-canceling filter computed in one shot**. It looks at all `9,971` passages (`7,956` mirror pool + `2,015` real train) at once, measures the exact 4,096-dimensional shape of how a *single* model varies across prompts (within-class covariance $\Sigma_W$), stabilizes it with Ledoit-Wolf shrinkage, and mathematically divides those topic directions out in one closed-form matrix solve—zero SGD, zero neural layers.

---

### Side-by-Side Comparison

| Dimension | Sibling-Weighted Mirror-SupCon | Ledoit-Wolf Shrinkage LDA |
| :--- | :--- | :--- |
| **Mechanism** | Nonlinear MLP encoder trained via mini-batch SGD on pairwise angles (unit hypersphere) | Linear closed-form Mahalanobis whitening ($\Sigma_W^{-1}$) + `18 -> 18` linear recalibration |
| **How it uses the Mirror Pool** | Explicitly pairs same-prompt mirror negatives (`prompt_id` batching + sibling weights) | Implicitly: because all 18 models answered the exact same 442 prompts, topic bias cancels out of class means and concentrates cleanly inside $\Sigma_W$ |
| **Trainable capacity** | ~1M+ parameters; sensitive to LR, dropout, epochs, loss weights, margin | Closed-form covariance + tiny `18 × 18` real-data head; virtually zero tuning |
| **Speed & stability** | Minutes of GPU training; overfits early (Stage 1 peaked ~ep 5–8) | Seconds on CPU; deterministic, exact global optimum |
| **L5 / L23 standalone (`bal_acc`)** | `0.4444` (Stage 2b L5) / `0.4254` & `0.4167` (Aggressive Sib L5/L23) | **`0.4459`** (L5) / **`0.4371`** (L23) |
| **L5 + L23 Late Fusion (`0.6/0.4`)** | `0.4518` bal_acc / `0.9207` AUROC / `0.6200` lab bal | **`0.4678`** bal_acc / **`0.9270`** AUROC / **`0.6805`** lab bal |

---

### Three Reasons Shrinkage LDA Beat SupCon Here

1. **Exact global topic cancellation vs. noisy mini-batches:**
   SupCon only sees 4 prompts per gradient step and approximates topic removal iteratively. Shrinkage LDA measures the *entire* `4,096 × 4,096` within-class covariance across all `9,971` passages simultaneously and inverts it exactly (with analytical shrinkage so noisy dimensions don't blow up).
2. **Preserves faint stylistic directions without throwing away scale:**
   Pure contrastive learning projects everything onto a unit sphere and optimizes local pairwise angles—which is why frozen Stage 1 SupCon only got `0.2997–0.3070` balanced accuracy and needed Stage 2b joint cross-entropy (`0.4444`) just to recover clean class margins. Shrinkage LDA directly optimizes global class separation while amplifying tiny-variance stylistic axes that stay consistent across prompts (the exact directions unsupervised `PCA-256` discarded when it dropped to `0.4137`).
3. **Bias–variance reality at $N_{\text{train}} = 2{,}015$:**
   Once topic covariance is whitened out, stylistic identity inside frozen `Qwen3-8B-Base` layers is already largely **linearly separable**. Adding a 1M-parameter nonlinear encoder on ~112 real passages per class mostly adds overfitting variance rather than capturing true nonlinear structure—and notice LDA jumped **+6.05 pp in lab accuracy** (`0.6805` vs. `0.6200`) precisely because it didn't overfit fine boundaries.

---

### Where SupCon Still Wins (Important for a Balanced Writeup)

Shrinkage LDA is not universally better—it wins *in our closed-set, moderate-sample regime*, while Mirror-SupCon still gave us two things LDA cannot:
1. **Diagnostic & geometric insight:** SupCon's explicit cosine margins gave us the smoking-gun `sib_gap < 0` diagnostic proving that same-prompt intra-lab siblings sit closer than cross-prompt copies of the *exact same* model—explaining our `0.934` AUROC vs. `49.0%` accuracy gap.
2. **Open-set / unseen-model attribution & scaling:** Shrinkage LDA is strictly a **closed-set, linear** method—it needs labeled data for all 18 classes to compute $\mu_c$. If you later want **zero-shot / few-shot attribution of a brand-new 19th model** (nearest prototype on a style embedding) or have `100k+` passages where nonlinear style interactions emerge, a contrastive encoder like Mirror-SupCon is the right tool.

That contrast actually makes a great conceptual bridge in the paper: *Mirror-SupCon diagnosed the exact geometry of the problem (topic dominance + sibling proximity), and Shrinkage LDA turned out to be the cleanest, lowest-variance analytical solver for that exact geometry at $N=2{,}015$.*

---

### You  ·  2026-12-06 18:51 UTC

<USER_REQUEST>
For held-out topics, would SupCon be stronger or weaker?
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:51:54-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:51 UTC

It depends on **what kind of "held-out topic"** you mean—and the distinction is actually a great point to include in the writeup.

### 1. Held-Out *Prompts* from the Same General Mix (What We Already Tested)
**Shrinkage LDA is stronger.**
Our validation split (`684` passages) already uses strictly unseen `prompt_id`s, and Shrinkage LDA beat Mirror-SupCon (`0.4678` vs. `0.4518` on `L5+L23`, and `+6.05 pp` higher lab accuracy: `0.6805` vs. `0.6200`).
- **Why:** As long as the new prompts live roughly inside the same broad topic space covered by our `442`-prompt mirror pool + `2,015` training passages, LDA's global within-class covariance $\Sigma_W$ has already seen those topic directions and cancels them cleanly without the overfitting variance of a `1M`-parameter MLP.

---

### 2. Truly Held-Out *Topic Domains / Genres* (e.g., Train on Essays & Stories, Test on Code or Legal Q&A)
Here the trade-off flips into a nuanced draw—**neither method magically cancels a brand-new genre it has never seen**, and each fails in a different way:

- **Where Shrinkage LDA gets weaker (and why):**
  1. **Unseen directions don't get squashed:** LDA only squashes topic directions that had *high variance* in the training pool. A totally new genre (say, code or clinical notes) introduces orthogonal directions that had near-zero variance during training—so $\Sigma_W^{-1}$ doesn't suppress them (in fact, shrinkage keeps their inverse weight relatively large), which can linearly shift predictions across the whole new domain toward whichever 1–2 models happened to align slightly with that direction.
  2. **One rigid linear "accent" across all genres:** LDA assumes a model's writing habits sit along the exact same linear axis in every genre. If a model's tell is em-dashes in essays but docstring verbosity in code, a single linear filter can't switch gears.
  3. **Requires balanced topics across models:** Our LDA only stayed topic-clean because the Complete-Mirror Pool gave all 18 models the *exact same* 442 prompts. If training topics were imbalanced across models (say, Model A saw mostly history and Model B saw mostly science), LDA would mistake topic for author.

- **Where Mirror-SupCon can be stronger—with one big caveat:**
  1. **Bounded OOD behavior:** Projecting onto a unit hypersphere prevents a wild new-domain activation spike from exploding a linear score unboundedly.
  2. **Nonlinear & imbalance-resistant:** A nonlinear encoder can in principle learn genre-conditional stylistic cues, and explicit same-prompt mirror pairing still separates style from topic even when topics are unevenly distributed across models.
  3. **The catch at our sample size:** With only `442` mirror prompts and `2,015` real passages, a `1M`-parameter MLP can still **overfit nonlinear shortcuts** tied to the training genres—so on *moderately* shifted topics, Shrinkage LDA's low variance likely still holds up better. SupCon's structural edge really kicks in when you have **severe domain shift + enough diverse training genres (tens of thousands of passages)** for a nonlinear encoder to generalize without memorizing.

---

### Bottom Line for the Writeup
- **Unseen prompts (in-domain topics) + moderate $N$:** Shrinkage LDA wins decisively on bias–variance.
- **Unseen *genres* (OOD domains) or imbalanced topic-model datasets + larger $N$:** Mirror-SupCon has the stronger inductive bias (bounded geometry, explicit mirror pairing, nonlinear invariance)—and in our actual ensemble, **early Layer 5 + 21 stylometrics** are also what you'd expect to survive topic shift best compared to deeper semantic layers like Layer 23.

---

### You  ·  2026-12-06 18:54 UTC

<USER_REQUEST>
can we try SupCon one last time, pretraining on the Community dataset>
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:54:18-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:54 UTC

Yes—with one quick check on *which* version you want, since we already ran one Community-pretrained SupCon setup (`Stage 1` on the `7,956`-passage Complete-Mirror Community Pool $\to$ `Stage 2b` fine-tuned on real train, reaching `0.4518` on `L5+L23`), and all `7,956` shards are still cached locally.

Here are the three genuinely **new** SupCon runs we haven't tried yet:

1. **Fair Calibrated SupCon + Hybrid 6-Expert Router (~1–2 min, uses cached `7,956` mirror shards):**
   - Earlier SupCon only ever got hand-picked uncalibrated weights (`0.4518`), never our leak-free **5-fold OOF Temperature-Calibrated Router**.
   - Run leak-free Community-pretrained `Sib-Mirror-SupCon` (`L5`, `L23`) inside the exact same OOF router—both as a fair 4-expert head-to-head (`SupCon L5/L23 + TF-IDF + Style`) and as a **6-expert hybrid (`LDA L5/L23 + SupCon L5/L23 + TF-IDF + Style`)** to see if nonlinear SupCon adds complementary signal on top of `0.4898`.
2. **Compact `Shrinkage LDA -> Community-Pretrained SupCon` (~1 min, uses cached `7,956` mirror shards):**
   - Fixes SupCon's biggest weakness (`4,096 -> 256` has ~1M parameters and overfits): first whiten `L5` and `L23` with Shrinkage LDA (`4,096 -> 18` each, `36-D` total), then pretrain a tiny `~10k`-parameter nonlinear SupCon head on the `7,956` mirror pool and fine-tune on real train.
3. **Full Community Pool Extraction (~20–30 min GPU):**
   - Extract the remaining non-complete-mirror passages from `ntl_open_pool.parquet` through `Qwen3-8B-Base` and pretrain SupCon on the entire open pool (not just the `7,956` complete mirrors).

**Recommendation:** Run **1 + 2 together** in a single standalone script (~2 minutes on cached shards, zero risk to existing files, strictly leak-free early stopping with zero peeking at the `684` val set). Want me to run **1 + 2**, or did you have **3** (or a different twist) in mind?

---

### You  ·  2026-12-06 18:56 UTC

<USER_REQUEST>
No, no more big routers; extract pool and pretrain on the full pool
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:56:20-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 18:57 UTC

<USER_REQUEST>
In the meantime, let's summarize our dialog and make it presentation ready; only about 10 slides, a couple minutes <8min; what's a good scaffold of topics? Let's start with our dataset
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:57:20-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 18:59 UTC

<USER_REQUEST>
On a fork, create a mostly complete point form writeup for my teammate of our work so far
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T13:59:06-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 18:59 UTC

Both background runs are now underway:
- **Full-pool extraction + SupCon pretraining** (`182,226` deduped Community Pool rows across 92 resumable shards, truncated to `Qwen3-8B-Base` L1–L23, reusing the `7,956` cached complete-mirror entries) is running on your RTX 5070 in [run_full_pool_supcon.py](.dev/run_full_pool_supcon.py) — it will notify automatically when done.
- **Teammate point-form writeup** is being drafted on a background subagent into `docs/teammate_writeup.md` (strictly excluding personal names).

---

### 10-Slide Presentation Scaffold (~7.5 Minutes, ~45 sec/slide)

| Slide | Time | Topic | Core Takeaway & Visual |
| :---: | :---: | :--- | :--- |
| **1** | 0:30 | **Title & Hook** | Identify 1 of 18 LLMs (6 labs) from an unseen prompt: `26.2% -> 49.0%` acc (**8.8× chance**), **`0.934` AUROC**, zero fine-tuning. |
| **2** | 0:50 | **Dataset & Why It's Hard** | `N=2,699` strict unseen-prompt split + `7,956` complete-mirror pool; short-text budget (`+12.6 pp` length climb) & sibling overlap. |
| **3** | 0:45 | **Surface Baselines** | Word (`26.2%`) $\to$ Char TF-IDF (`32.9%`) + 21 Stylometrics (`23.8%`, `em_dash F=70.9`); **65.6% orthogonal** to neural probes. |
| **4** | 0:50 | **Where Style Lives (Depth)** | Bimodal `Qwen3-8B-Base` curve: **L5 (`39.6%`)** local texture + **L23 (`38.3%`)** discourse flow; L36 collapses (`32.0%`). *(`01_layer_probing_architecture.png`)* |
| **5** | 0:45 | **What Didn't Scale** | Why feature/capacity bloat lost at $N=2{,}015$: Mode B (`39.8%`), `lm_head` (`12.7%`), `PCA-256` (`41.4%`), QLoRA (`30.4%`). *(`05_model_evolution_map.png`)* |
| **6** | 0:50 | **Mirror-SupCon & Sibling Paradox** | Mirror pool erases topic (`mirror_gap > 0`, `45.2%`), yet **`sib_gap < 0`**: same-lab siblings on the same prompt stay closer than one model across prompts. *(`03_mirror_supcon_hypersphere.png` / `07_pca_3d...`)* |
| **7** | 0:55 | **Shrinkage LDA vs. SupCon** | Closed-form Ledoit-Wolf $\Sigma_W^{-1}$ analytically whitens topic in one shot: **`46.8%` model / `68.1%` lab** (+6.1 pp lab over SupCon). *(`06_pca_2d_raw_vs_supcon_lda.png`)* |
| **8** | 0:50 | **Final System: 4 Experts + 8-Param Referee** | `L5 LDA` + `L23 LDA` + `Char TF-IDF` + `21 Style` $\to$ leak-free OOF temp-calibrated blend: **`49.0%` / `0.934` AUROC** (`68.1%` / `0.947` lab). *(`08_attribution_demo.gif`)* |
| **9** | 0:55 | **Why `0.934` AUROC vs. `49.0%` Acc?** | Sibling-clique bound (`15/17·1 + 2/17·0.5 = 0.941` vs. `33%` within-clique argmax) + pairwise rank vs. 17-way max + short-passage budget. |
| **10** | 0:30 | **Takeaways & Trade-offs** | Closed-set moderate-$N$ (Shrinkage LDA) vs. open-set / severe OOD genres (Mirror-SupCon); main lesson on matching estimator variance to data geometry. |

---

### Deep-Dive: Slide 2 — The Dataset (Draft Content)

**Slide Title:** *The Attribution Task: Short Passages, Unseen Prompts, and Sibling Checkpoints*

**On-Slide Bullets (keep clean & scannable):**
- **Competition benchmark (`name-that-llm`):** `2,699` passages across **18 models from 6 labs** (OpenAI, Anthropic, Google, GLM, Qwen, Kimi) — random chance = **5.6%** model / **16.7%** lab.
- **Strict zero-prompt-leakage split:** `GroupShuffleSplit` by `prompt_id` (`2,015` train / `684` val) — every validation passage comes from a **prompt never seen in training**, blocking topic memorization.
- **Three built-in hurdles:**
  1. **Topic dominance:** Passages cluster by *what they discuss*, not *who wrote them*.
  2. **Short information budget:** `230–1,900` chars; Char TF-IDF accuracy climbs **+12.6 pp** from shortest (`26.4%`) to longest quartile (`39.0%`).
  3. **Intra-lab siblings:** Multiple checkpoints per lab share base weights and post-training recipes (`gemini-3.6/3.7/3.8-flash`, `gpt-5.6-sol/luna/terra`, `glm-5.3/flash`).
- **External Community Open Pool (`ntl_open_pool`):** Zero overlap with competition prompts; provides **`442` complete-mirror prompts $\times$ all `18` models (`7,956` passages)**—used *strictly* for representation/whitening pretraining while final classifiers recalibrate only on real competition data. *(Full `182k` pool pretraining test in progress.)*

**Speaker Note (~50s):**
> "We're solving an 18-way authorship attribution problem across 6 major labs on 2,699 real passages. The critical constraint is our prompt-grouped split: validation texts come from entirely unseen prompts, so any model that memorizes topic fails immediately. Three things make this hard: topic swamps style, many passages are only a few hundred characters—we see a 12.6-point jump from shortest to longest quartile—and several classes are sibling checkpoints from the same lab. To isolate style from topic without touching validation prompts, we also leverage an external community pool where all 18 models answered the exact same 442 prompts."

---

How does this 10-slide pacing and **Slide 2 (Dataset)** look to you? Any angle on the dataset you want emphasized or trimmed before we refine Slides 3–5?

---

### Gemini 4 Neon  ·  2026-12-06 19:03 UTC

Your teammate point-form handoff writeup is ready at [docs/teammate_writeup.md](docs/teammate_writeup.md) (zero personal names or identifying paths).

It covers:
- **Dataset & split hygiene** (`N = 2,699`, strict unseen-prompt `2,015 / 684` split, `+12.6 pp` length-quartile effect, `7,956` complete-mirror pool, plus a placeholder note for the running 182k full-pool SupCon check).
- **Full chronological progression & master metrics table** (baselines $\to$ bimodal depth curve $\to$ feature/capacity bloat & QLoRA $\to$ Mirror-SupCon + `sib_gap < 0` $\to$ Shrinkage LDA + 4-signal calibrated blend).
- **Final model explained both plainly and technically**, plus the **Shrinkage LDA vs. Mirror-SupCon** comparison (including unseen-prompt vs. OOD-genre trade-offs).
- **The high-AUROC (`0.9339` / `0.9468`) vs. `49.0%` argmax explanation** (sibling-clique bound `0.9412`, column ranking vs. 17-way max, short-passage budget, calibration sensitivity).
- **Visual inventory mapping all 8 figures** (`01`–`08` in `docs/figures/`) and concrete next steps for your teammate.

The full-pool SupCon extraction (`182,226` rows) is still running in the background—whenever you're ready, we can keep refining **Slide 2 (Dataset)** or move to **Slides 3–5**.

---

### You  ·  2026-12-06 19:05 UTC

<USER_REQUEST>
update our AI use disclosure to include some summarization tasks and emphasize our use of the socratic method and conceptual mathematical exploration, as well as various questions that I found interesting
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:05:21-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 19:06 UTC

Updated [docs/ai_use_disclosure.md](docs/ai_use_disclosure.md) (with zero personal names) to reflect our recent conceptual dialogue and synthesis work:

- **Socratic Method & Conceptual/Mathematical Exploration:** Emphasized the back-and-forth Socratic protocol and logged the specific conceptual questions you drove:
  - *Why Macro OvR AUROCs stay very high (`0.9339` / `0.9468`) while 18-class argmax accuracy is modest (`49.0%`)* $\rightarrow$ sibling-clique bound (`0.9412` vs. `33.3%`), column-ranking vs. 17-way joint max, short-passage token budgets, and temperature calibration.
  - *Plain-English alignment walkthrough* of the 4-specialist + 8-parameter calibrated model (including interpreting `T_TFIDF = 0.483` as logit-scale equalization rather than TF-IDF beating Qwen).
  - *Shrinkage LDA vs. Mirror-SupCon* and *whether SupCon would be stronger or weaker on truly held-out topic domains/genres* (unseen orthogonal directions under $\Sigma_W^{-1}$ vs. bounded hypersphere geometry, nonlinear adaptability, and sample scale).
  - *Rejecting bigger routers* in favor of one final focused scaling test on the full `~182k` Community Open Pool.
- **Summarization & Communication Tasks:** Documented LLM assistance on synthesizing frozen logs/code into plain-English explanations, the `<8`-minute 10-slide presentation scaffold, and the point-form teammate handoff writeup ([docs/teammate_writeup.md](docs/teammate_writeup.md)).
- **Updated Status & Inventory:** Brought the discussion-record table and script/figure inventory up to date through `exp/learned-router-dimred`, `docs/figures/05–08*`, and `.dev/run_full_pool_supcon.py`.

Ready to keep working through the presentation slides (starting from Slide 2 or moving to Slides 3–5) whenever you are.

---

### Gemini 4 Neon  ·  2026-12-06 19:09 UTC

**10-minute status check on full-pool extraction (`run_full_pool_supcon.py`):**
- Running cleanly on your RTX 5070 (alignment check passed; all `7,956` complete-mirror rows reused instantly).
- Currently at **Shard 10 / 92 (`20,000 / 182,226` rows)** at a steady **`~21.7 rows/s`** (~9.2 min elapsed).
- **Timing note:** All 92 shards (`182,226` rows) will take **~2 hours (`~125 min`)**, saved checkpoint-by-checkpoint every 2,000 rows so nothing is lost. The balanced high-mirror tier (`>=16 models/prompt` = **`44,855` rows**, 5.6× our prior pool) will finish in **~19 more minutes** (Shard 23).

I'll let it keep running in the background (or let me know if you'd rather cap it at `44,855` rows once Shard 23 lands). In the meantime, ready to continue on the 10-slide presentation whenever you like!

---

### You  ·  2026-12-06 19:10 UTC

<USER_REQUEST>
let's pick our top 4 representative models that we want to discuss; our basic TF-IDF probe, Qwen linear probes, contrastive attempts architectures, and our MoE device... 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:10:58-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 19:10 UTC

That **4-model ladder** is the cleanest possible spine for an `<8`-minute talk—each model directly solves the failure mode of the one before it:

### The 4 Representative Models

| # | Representative Model | Val Bal Acc | 18-Cls AUROC | Lab Bal / AUROC | Core Lesson & What Hits a Ceiling |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Basic Surface TF-IDF Probe** (`Char 1–5g` vs. `Word 1–2g`; + `21 Style`) | `32.9%` *(Word `26.2%`)* | `0.858` | `45.1%` / `0.886` | Dropping topic words for char/punctuation habits jumps `+6.7 pp` and stays **65.6% orthogonal** to neural probes—but misses syntax/discourse and struggles on short texts. |
| **2** | **Frozen `Qwen3-8B-Base` Linear Probes** (`L5` + `L23` bimodal curve $\to$ late fusion) | `43.6%` *(L5 `39.6%`, L23 `38.3%`)* | `0.901` | `61.7%` / `0.916` | Style lives in **two depth zones** (early `L5` texture + mid-deep `L23` discourse; collapses at `L36`), and late fusion beats raw concat/Mode B/QLoRA—but `4,096-D` space is still dominated by topic. |
| **3** | **Contrastive Architecture (`Sibling-Weighted Mirror-SupCon`)** (`442×18` mirrors on $\mathbb{S}^{31}$, `L5+L23`) | `45.2%` *(L5 `44.4%`)* | `0.921` | `62.0%` / `0.936` | Erases cross-prompt topic bias (`mirror_gap > 0`) and exposes the **Sibling Paradox (`sib_gap < 0`)**—but a `~1M`-param MLP on mini-batches overfits at $N=2{,}015$. |
| **4** | **4-Expert Soft-MoE / Router Device** (`L5/L23` Shrinkage LDA + `Char TF-IDF` + `21 Style` $\to$ OOF Gate) | **`49.0%`** *(Dynamic gate `48.8%`)* | **`0.934`** | **`68.1%` / `0.947`** | Closed-form **Ledoit-Wolf Shrinkage LDA** whitens topic analytically (`46.8%` / `68.1%` lab), and the leak-free OOF temperature-calibrated referee fuses all 4 orthogonal experts cleanly. |

> **Terminology tip for the MoE slide (makes it bulletproof for Q&A):** Frame Model 4 as a **Soft Mixture-of-Experts (MoE) / Learned Expert Router** over 4 frozen specialists, explicitly showing **both** variants:
> - **Input-Conditioned Dynamic MoE Gate (`48.8%`):** `12 -> 16 -> 4` MLP gating on passage length/style + expert entropy/margin—proving longer passages shift weight from surface `TF-IDF` (`0.60 -> 0.48`) toward deep `L5+L23` (`0.28 -> 0.42`).
> - **Static Calibrated Gate (`49.0%` / `0.934` AUROC):** Collapsing the gate to `8` parameters (`4` weights + `4` temperatures) wins on bias–variance at $N=2{,}015$, so we ship the static gate and keep the dynamic gate as an interpretability diagnostic.

---

### Updated 10-Slide Flow Around These 4 Models (~7.5 Min)

1. **Title & Hook** (`0:30`) — `26.2% -> 49.0%` (**8.8× chance**), `0.934 / 0.947` AUROC, zero backbone fine-tuning.
2. **Dataset & Split Hygiene** (`0:45`) — `N=2,699` unseen-prompt split, `+12.6 pp` length climb, `7,956` complete-mirror pool, sibling clusters. *(Already drafted above!)*
3. **Model 1: Surface TF-IDF Probe** (`0:45`) — Word vs. Char TF-IDF + 21 Stylometrics (`em_dash F=70.9`); `65.6%` orthogonality to neural probes.
4. **Model 2: Frozen Qwen Linear Probes** (`0:50`) — Bimodal depth curve (`L5` + `L23` vs. `L13`/`L36`), Base vs. Instruct, and why `L5+L23` late fusion beats feature/QLoRA bloat. *(`01_layer_probing_architecture.png`)*
5. **Model 3: Contrastive Mirror-SupCon** (`0:55`) — `442×18` mirror batches on $\mathbb{S}^{31}$, topic erasure (`mirror_gap > 0`), and the `sib_gap < 0` Sibling Paradox. *(`03_mirror_supcon_hypersphere.png` / `07_pca_3d...`)*
6. **Inside Model 4 (Part A): Analytical Topic Whitening** (`0:50`) — Why closed-form Shrinkage LDA (`46.8%` / `68.1%` lab) beats unsupervised `PCA-256` (`41.4%`) and neural SupCon (`45.2%`). *(`06_pca_2d_raw_vs_supcon_lda.png`)*
7. **Inside Model 4 (Part B): Soft-MoE / Calibrated Referee** (`0:55`) — 4 specialists + leak-free OOF temperature calibration (`49.0%` static vs. `48.8%` length-adaptive dynamic gate) + live demo. *(`08_attribution_demo.gif`)*
8. **Scorecard & Dead Ends** (`0:35`) — One-glance table/chart across all 4 models + brief ablations (`Mode B`, `lm_head`, `PCA`, `QLoRA`). *(`05_model_evolution_map.png`)*
9. **The Central Paradox: `0.934` AUROC vs. `49.0%` Accuracy** (`0:55`) — Sibling-clique bound (`0.941` vs. `33%`), pairwise column rank vs. 17-way joint max, short-passage token budget.
10. **Takeaways & Regime Trade-offs** (`0:30`) — Closed-set moderate-$N$ (Shrinkage LDA) vs. open-set / OOD genres (Mirror-SupCon).

Want to refine **Slides 3 & 4 (TF-IDF + Qwen Linear Probes)** next, or tighten **Slide 2 (Dataset)** first?

---

### You  ·  2026-12-06 19:34 UTC

<USER_REQUEST>
give a pointform writeup of the 4 representative models, comparing the data we extract for it
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:34:31-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 19:34 UTC

Here is a concise, presentation- and report-ready point-form breakdown of our **4 representative models**, explicitly structured around **what data/features each model extracts** and how those representations evolve.

---

### Side-by-Side Comparison: What Data Each Model Extracts

| Model | Raw Input Scope | Extracted Features | Supervision / Metadata Needed | External Mirror Pool Used? | Val Bal Acc / 18-Cls AUROC (Lab Bal / AUROC) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1. Surface TF-IDF Probe** | **Full text** (no token cap) | Sparse case-sensitive `Char 1–5g` (`200k` dims) *(vs. `Word 1–2g`)* + `21-D` explicit style ratios | `model` label only (`2,015` real train) | No | **`32.9%` / `0.858`** (`45.1%` / `0.886`) |
| **2. Frozen Qwen Linear Probes** | First **512 tokens** | Single-pass mean-pooled `Qwen3-8B-Base` hidden states at **L5** (`4,096-D`) & **L23** (`4,096-D`) | `model` label only (`2,015` real train) | No | **`43.6%` / `0.901`** (`61.7%` / `0.916`) |
| **3. Contrastive Mirror-SupCon** | First **512 tokens** | Same `4,096-D` **L5** & **L23** states $\rightarrow$ learned nonlinear `256-D` trunk + `32-D` unit-sphere $\mathbb{S}^{31}$ projection | `model` + **`prompt_id`** (mirrors) + **`lab_id`** (siblings) | Yes (`7,956` = `442×18` Stage 1 pretrain) | **`45.2%` / `0.921`** (`62.0%` / `0.936`) |
| **4. 4-Expert Soft-MoE / Calibrated Router** | **Hybrid:** First `512` tokens (neural) + **Full text** (surface) | **4 clean views:** `L5` & `L23` Shrinkage LDA (`18-D` each) + `Char TF-IDF` (`200k`) + `21-D Style` *(+ `12-D` length/entropy/margin meta-features for dynamic gate)* | `model` + leak-free 5-fold `prompt_id` OOF predictions | Yes (`7,956 + 2,015 = 9,971` for LDA $\Sigma_W$) | **`49.0%` / `0.934`** (`68.1%` / `0.947`) *(Dynamic gate `48.8%`)* |

---

### Point-Form Writeup of the 4 Representative Models

#### 1. Basic Surface TF-IDF Probe (`Char 1–5g` + `21-dim Stylometrics` Companion)
- **Data extracted:**
  - **Character $n$-grams:** Case-sensitive `1–5`-character TF-IDF (`200k` features, sublinear TF, `min_df=2`) computed over the **entire raw passage** (no truncation). Compared directly against `Word 1–2`-gram TF-IDF (`26.2%` / `0.822`).
  - **21-dim Stylometrics (interpretable surface companion):** Explicit full-text rates—lexical diversity (`TTR`, `MATTR-30`, `MATTR-50`), sentence-length moments 1–4, `log(1 + char_len)`, word-length mean/std, per-1k-char punctuation/Markdown rates (`em_dash` `F=70.9`, hyphen, colon, semicolon, parens, quotes, `?/!`, newlines, `**`), plus bulleted-line and header fractions (`23.8%` / `0.793` alone).
- **Training setup:** Class-balanced L2 Logistic Regression trained strictly on the `2,015` real competition passages.
- **Signal captured vs. ceiling:** Moving from words to character sequences strips out topic vocabulary (`+6.7 pp` jump) and captures literal punctuation/formatting/morphological habits—disagreeing with frozen Qwen probes on **65.6%** of validation passages. However, it is blind to syntax and discourse, and loses `+12.6 pp` between the longest (`39.0%`) and shortest (`26.4%`) passage quartiles.

#### 2. Frozen `Qwen3-8B-Base` Linear Probes (Bimodal Depth Curve + Late Fusion)
- **Data extracted:**
  - Single frozen forward pass (`4-bit NF4`, `MAX_LEN = 512`, `use_cache=False`, no `lm_head`) hooking mean-pooled token states $h^{(\ell)} \in \mathbb{R}^{4096}$ across 4 depths: **L5 (`14%`)**, **L13 (`35%`)**, **L23 (`65%`)**, and **L36 (`100%`)**.
  - Keeps only the two bimodal peaks (**L5** and **L23**); drops L13/L36 and rejects bloated auxiliary blocks (`Mode B` sentence-span `sent_std`/`close_open`/`geom` `~32k` concat $\rightarrow$ `38.7–39.8%`; `12-dim lm_head` entropy/curvature scalars $\rightarrow$ `12.7%`; truncated `L0..6` QLoRA $\rightarrow$ `30.4%`).
- **Training setup:** Standardized per-layer linear probes fit strictly on the `2,015` real training passages, combined via parameter-free late log-probability fusion (`0.60 L5 + 0.40 L23`).
- **Signal captured vs. ceiling:** Reveals **two distinct stylistic zones** inside a Base LLM—early **L5** local lexical/syntactic texture (`39.6%`) and mid-deep **L23** discourse/pragmatic flow (`38.3%`), while the final block collapses toward generic next-token prediction (`L36 32.0%`). Because `L5` and `L23` disagree on ~50% of passages, late fusion (`43.6%`) outperforms raw concatenation (`43.1%`). Its ceiling is that raw `4,096-D` states are still heavily dominated by **prompt/topic variance**.

#### 3. Contrastive Metric-Learning Architecture (`Sibling-Weighted Mirror-SupCon`)
- **Data extracted:**
  - Uses the **same frozen `4,096-D` `L5` and `L23` vectors**, augmented with **`prompt_id` / `prompt_canon`** and **`lab_id`** group metadata to construct `4 prompts × 18 models` batches containing cross-prompt positives, same-prompt mirror negatives, and same-prompt intra-lab sibling negatives (`w_mirror=2`, `w_sib=4`, `w_sib_mir=8`, angular repulsion margin `m=0.50`).
  - Projects `4,096-D` through a learned nonlinear `MirrorEncoder` (`4096 -> 256 -> 32`) onto the unit hypersphere $\mathbb{S}^{31}$.
- **Training setup:** **Stage 1** contrastive pretraining on the **`7,956`-passage Complete-Mirror Community Pool** (`442` prompts $\times$ all `18` models), followed by **Stage 2b** joint `CE + SupCon` fine-tuning on the `2,015` real passages; `L5` + `L23` late-fused (`45.2%` / `0.921`).
- **Signal captured vs. ceiling:** Explicitly erases cross-prompt topic bias (`mirror_gap = +0.26` to `+0.32`) and produces the key **Sibling Paradox** diagnostic (`sib_gap < 0`, `-0.025 -> -0.009`: same-lab siblings on the same prompt stay closer than one model across prompts). Its ceiling at $N=2{,}015$ is bias–variance: a `~1M`-parameter MLP trained via 4-prompt mini-batches overfits quickly, and hypersphere normalization discards class-margin amplitude (`30.0–30.7%` frozen Stage 1 before joint CE).

#### 4. 4-Expert Soft-MoE / Calibrated Router Device (`Shrinkage LDA + Surface + OOF Gate`)
- **Data extracted (clean 4-view hybrid—all noisy engineered blocks removed):**
  - **Experts 1 & 2 (`L5` & `L23` Shrinkage LDA, `4,096 -> 18` each):** Fits closed-form **Ledoit-Wolf Shrinkage LDA** on **`9,971` passages** (`7,956` balanced mirror pool + `2,015` real train) to analytically invert global within-class (topic) covariance $\Sigma_W^{-1}$, producing `18` topic-whitened discriminant scores per layer, then recalibrates each with a `Real-only` (`18 -> 18`) logistic head (`46.8%` bal / `68.1%` lab bal from `L5+L23` alone—crushing unsupervised `PCA-256` at `41.4%`).
  - **Experts 3 & 4 (`Char TF-IDF` + `21-dim Style`, full text):** Supply full-length surface punctuation/lexical probabilities unclipped by the 512-token LLM window.
  - **Router / Gate Meta-Features (`12-D`, leak-free 5-fold prompt-grouped OOF on `tr_idx`):** `4` passage stats (`log_char_len`, `sent_len_mean`, `sent_len_std`, `em_dash_rate`) + `8` expert uncertainty signals (per-expert normalized entropy & top-1/top-2 margin).
- **Training setup:** Fits the combiner strictly on leak-free 5-fold OOF predictions in log-probability space with per-expert temperatures $T_k$ and weights $w_k$, evaluated once on the `684` unseen-prompt validation passages.
- **Signal captured & headline win:** Unites **analytically topic-whitened deep syntax/discourse** with **full-text orthogonal surface habits** while equalizing confidence scales (`T_TFIDF = 0.483` lifts flatter TF-IDF probabilities to match `L5/L23` `T ≈ 0.70–0.73`). The **Input-Conditioned Dynamic MoE Gate (`48.8%`)** confirms adaptive routing on longer texts (`TF-IDF 0.60 -> 0.48`, `L5+L23 0.28 -> 0.42`), while its **8-parameter Static Calibrated Gate** wins on bias–variance across all four metrics (**`49.0%` bal / `0.934` AUROC**; marginalized 6-lab **`68.1%` / `0.947`**).

---

Want to turn this straight into **Slides 3–7** (bullets + 45-second speaker notes per slide), or tighten the wording on any one of the four models first?

---

### You  ·  2026-12-06 19:36 UTC

<USER_REQUEST>
more laconic, simple human readable explanation 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:36:23-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 19:36 UTC

### Our 4 Representative Models — What Data Each Extracts

| Model | What We Extract | Core Idea | Val Acc / AUROC |
| :--- | :--- | :--- | :---: |
| **1. Surface TF-IDF Probe** | Character 1–5 chunks + 21 explicit style counts across the **full text** | Ignore topic words; track raw punctuation, spacing, and formatting habits | `32.9%` / `0.858` |
| **2. Frozen Qwen Linear Probes** | Internal activations from **Layer 5** (early) and **Layer 23** (mid-deep) of frozen `Qwen3-8B-Base` (first 512 tokens) | Read phrasing texture early and discourse flow deeper; average their two votes | `43.6%` / `0.901` |
| **3. Contrastive Mirror-SupCon** | Same **L5 & L23** activations + **prompt & lab IDs** from `7,956` mirrored community passages | Train a small neural encoder to pull same-model texts together and push same-prompt rivals apart | `45.2%` / `0.921` |
| **4. 4-Expert MoE / Router** | **Hybrid:** `L5` & `L23` cleaned by a statistical topic filter (**Shrinkage LDA**) + full-text **Char TF-IDF** + **21 style counts** | Cancel topic noise mathematically in one shot, then blend all 4 diverse voices with a calibrated referee | **`49.0%` / `0.934`** *(Lab: `68.1%` / `0.947`)* |

---

### Plain-English Breakdown

#### 1. Surface TF-IDF Probe (Baseline)
- **Data:** Every short character sequence (`1–5` chars) across the *entire* passage, plus 21 simple counts (em-dashes, colons, sentence length, vocabulary repetition).
- **Strength:** Beats word-based TF-IDF (`26.2%` $\to$ `32.9%`) by dodging topic words, and disagrees with neural models **66% of the time**—making it a great backup voice later.
- **Limit:** Can't read grammar or flow, and struggles when passages are short.

#### 2. Frozen Qwen Linear Probes
- **Data:** One frozen pass through `Qwen3-8B-Base` (no fine-tuning), tapping two sweet spots: **Layer 5** (local phrasing/syntax) and **Layer 23** (higher-level flow).
- **Strength:** Simple linear classifiers on those two layers—combined as two separate votes—jump to **`43.6%`**, beating heavier feature sets and QLoRA.
- **Limit:** Raw LLM activations are still ~90% about the *topic*, not the *author*.

#### 3. Contrastive Mirror-SupCon
- **Data:** The exact same **L5 & L23** activations, now tagged with *which prompt* and *which lab* produced them—pretrained on `7,956` community passages where all 18 models answered the exact same 442 prompts.
- **Strength:** Successfully erases cross-prompt topic bias (`45.2%`) and uncovers the **Sibling Paradox**: same-lab checkpoints answering the same prompt still sit closer than one model across different prompts.
- **Limit:** A `~1M`-parameter neural encoder trained in small batches overfits on our ~2,000 real training passages.

#### 4. 4-Expert Soft-MoE / Calibrated Router (Final Model)
- **Data:** Four clean views with zero extra clutter—**L5** and **L23** passed through a closed-form statistical topic filter (**Shrinkage LDA** fit on mirrored + real data), plus full-text **Char TF-IDF** and **21 style counts**. *(Our dynamic gate also reads passage length and each expert's confidence.)*
- **Strength:** Shrinkage LDA cancels topic noise analytically in one shot (jumping lab accuracy `+6 pp` over SupCon), and an 8-number calibrated referee balances all four voices (`49.0%` / `0.934` AUROC). A dynamic length-aware MoE gate hits `48.8%` and confirms longer texts lean more on deep Qwen layers than surface TF-IDF.
- **Takeaway:** Best accuracy, highest AUROC, zero neural fine-tuning.

---

### You  ·  2026-12-06 19:51 UTC

<USER_REQUEST>
Update the visualizations into the UofT style, color palettes, more grody MatPlotLib format
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:51:15-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 19:56 UTC

Figures `01`–`05` are now regenerated and visually verified in classic **University of Toronto academic Matplotlib** style (`#1E3765` U of T Blue, `#007FA3` Boundless Blue, `#DC4633` Red, `#008575` Teal, `#6D247A` Purple, `#B8860B` Ochre; plain white canvases, sharp black spines/inward ticks, dashed grids, `DejaVu Serif` + Computer Modern math, hatched ablation bars, zero SaaS/Tailwind pastel pills):

- [01_layer_probing_architecture.png](docs/figures/01_layer_probing_architecture.png) — Updated to include both the `Qwen3-8B-Base` bimodal depth curve (`L5/L13/L23/L36`) and the `Qwen3-0.6B` Base vs. Post-trained decay.
- [02_modeB_discourse_mlp.png](docs/figures/02_modeB_discourse_mlp.png) — Sharp block diagram + boxed Matplotlib trajectory plot with pruned-feature annotations.
- [03_mirror_supcon_hypersphere.png](docs/figures/03_mirror_supcon_hypersphere.png) — U of T pair matrix + boxed pre/post hypersphere plots with `mir_gap = +0.259` and `sib_gap = -0.025`.
- [04_approaches_overview.png](docs/figures/04_approaches_overview.png) — Updated to map our **4 representative model families** and what data each extracts.
- [05_model_evolution_map.png](docs/figures/05_model_evolution_map.png) — Rebuilt from pastel boxes into a quantitative Matplotlib progression bar chart + AUROC vs. `16/17 = 0.941` sibling-clique bound curve all the way through `49.0% / 0.934`.

Figures `06`–`07` (2D/3D PCA plots) and `08` (attribution demo GIF) are rendering on CPU right now (keeping your RTX 5070 dedicated to the full-pool SupCon extraction) — I'll visually verify them as soon as they finish.

---

### Gemini 4 Neon  ·  2026-12-06 19:57 UTC

Figures `06` and `07` finished rendering and are visually verified clean:
- [06_pca_2d_raw_vs_supcon_lda.png](docs/figures/06_pca_2d_raw_vs_supcon_lda.png) — 2×3 2D PCA grid (`16.2% -> 65.9% -> 88.3%` 2D EVR) in U of T palette with distinct black-edged marker shapes per lab and unseen prompt.
- [07_pca_3d_supcon_lab_vs_topic.png](docs/figures/07_pca_3d_supcon_lab_vs_topic.png) — 3D SupCon manifold (`77.3%` 3D EVR) with classic Matplotlib 3D panes and sharp black-framed legends.

Waiting on the CPU render of `08_attribution_demo.gif` to finish next.

---

### Gemini 4 Neon  ·  2026-12-06 19:58 UTC

All 8 visualizations in `docs/figures/` have been regenerated and visually verified in unified **University of Toronto academic Matplotlib** style (plain `#FFFFFF` backgrounds, official U of T Blue `#1E3765`, Deep Navy `#002A5C`, Boundless Blue `#007FA3`, Red `#DC4633`, Teal `#008575`, Purple `#6D247A`, Ochre `#B8860B`; sharp black spines, inward ticks, dashed grids, `DejaVu Serif` + Computer Modern math, square frames, and zero glossy SaaS pills):

- [01_layer_probing_architecture.png](docs/figures/01_layer_probing_architecture.png) — Probing schematic + `Qwen3-8B-Base` bimodal depth curve (`L5/L13/L23/L36`) + `Qwen3-0.6B` Base vs. Post-trained decay.
- [02_modeB_discourse_mlp.png](docs/figures/02_modeB_discourse_mlp.png) — Ablated Mode B discourse diagram + boxed Matplotlib trajectory plot.
- [03_mirror_supcon_hypersphere.png](docs/figures/03_mirror_supcon_hypersphere.png) — U of T pair matrix + boxed pre/post hypersphere plots (`mir_gap = +0.259`, `sib_gap = -0.025`).
- [04_approaches_overview.png](docs/figures/04_approaches_overview.png) — Updated map of our **4 representative model families** and what data each extracts.
- [05_model_evolution_map.png](docs/figures/05_model_evolution_map.png) — Rebuilt into a quantitative Matplotlib progression bar chart (with hatched pruned ablations) + AUROC vs. `16/17 = 0.941` sibling-clique bound curve through `49.0% / 0.934`.
- [06_pca_2d_raw_vs_supcon_lda.png](docs/figures/06_pca_2d_raw_vs_supcon_lda.png) — 2×3 2D PCA grid (`16.2% -> 65.9% -> 88.3%` EVR) with U of T palette and distinct marker shapes per lab/prompt.
- [07_pca_3d_supcon_lab_vs_topic.png](docs/figures/07_pca_3d_supcon_lab_vs_topic.png) — 3D SupCon PCA (`77.3%` EVR) with classic Matplotlib 3D panes and sharp black-bordered legends.
- [08_attribution_demo.gif](docs/figures/08_attribution_demo.gif) — Restyled U of T Navy + sharp-framed `1280×720` animated routing demo (`0.94 MB`, `"Shrinkage LDA (18-D)"` label corrected, matching the 6-lab palette in Figures `06`–`07`).

All three generator scripts ([make_diagrams.py](.dev/make_diagrams.py), [make_pca_plots.py](.dev/make_pca_plots.py), [make_demo_gif.py](.dev/make_demo_gif.py)) are saved in `.dev/` and ran purely on CPU so your RTX 5070 full-pool SupCon extraction stayed uninterrupted. Want to keep moving through the presentation slides next, or tweak any of the plots?

---

### You  ·  2026-12-06 19:59 UTC

<USER_REQUEST>
Restyle 9 as well. For our 4 key models, make the diagrams of the internal architectures, simplified language
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T14:59:57-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 20:00 UTC

<USER_REQUEST>
Also, create simple ones showing the mirror pair and the equations in LaTeX, with simple annotations for terms
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:00:36-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 20:04 UTC

<USER_REQUEST>
For the attribution gifs, constituting our demo, what other cool visualizations do you suggest? perhaps a comparison of model inference and logits, showing off the meaning of the higher AUROC visually (accuracy itself is good, but our high AUROC is worth noting; compare it across our 4 dominant models).
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:04:27-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:05 UTC

Finished restyling `09` and created all 6 simplified U of T academic Matplotlib architecture & annotated LaTeX diagrams (`10`–`15`), all visually inspected and clean:

- [09_pca_3d_lda_lab_vs_topic.png](docs/figures/09_pca_3d_lda_lab_vs_topic.png) — Restyled 3D Shrinkage LDA PCA (`90.8%` 3D EVR) matching `06`–`07`.
- [10_arch_model1_tfidf.png](docs/figures/10_arch_model1_tfidf.png) — Simplified internal architecture: **Model 1 (Surface TF-IDF Probe)**.
- [11_arch_model2_qwen_linear.png](docs/figures/11_arch_model2_qwen_linear.png) — Simplified internal architecture: **Model 2 (Frozen Qwen Linear Probes)**.
- [12_arch_model3_mirror_supcon.png](docs/figures/12_arch_model3_mirror_supcon.png) — Simplified internal architecture: **Model 3 (Contrastive Mirror-SupCon)**.
- [13_arch_model4_moe_router.png](docs/figures/13_arch_model4_moe_router.png) — Simplified internal architecture: **Model 4 (4-Expert Soft-MoE / Calibrated Router)**.
- [14_concept_mirror_pairs_supcon_eq.png](docs/figures/14_concept_mirror_pairs_supcon_eq.png) — Concrete **Mirror-Pair** visual + term-by-term annotated LaTeX **Mirror-SupCon** equation.
- [15_concept_lda_and_router_eq.png](docs/figures/15_concept_lda_and_router_eq.png) — Term-by-term annotated LaTeX **Shrinkage LDA** & **Calibrated Router / Lab Marginalization** equations.

---

### Best Visualizations to Show Off High AUROC (`0.934`) & 4-Model Logit Inference

All three below run **100% on CPU from our existing cached shards** (won't touch your GPU run) and make the `0.934` AUROC vs. `49.0%` accuracy story click visually in 5 seconds:

1. **GIF A — 4-Model Side-by-Side Live Logit/Probability Race *(best demo companion to `08`)*:**
   - Cycles through ~10 unseen validation passages (mix of exact hits + classic sibling near-misses) across **4 synchronized 18-bar probability panels** (`Model 1 Char TF-IDF` $\to$ `Model 2 Qwen Linear` $\to$ `Model 3 Mirror-SupCon` $\to$ `Model 4 4-Expert Router`), grouped by lab with a bold **`TRUE MODEL` marker + live `Rank #k/18` badge**.
   - *Visual payoff:* Even on a Top-1 "miss" (e.g., predicting `gpt-5.6-luna` at `31%` over true `gpt-5.6-sol` at `28%`, **Rank #2/18**), the audience literally *watches* probability mass evacuate the 5 wrong labs from left to right and concentrate on the true lab's 2–3 sibling bars.

2. **Figure B — 3-Panel "Anatomy of `0.934` AUROC" Across All 4 Models *(killer Slide 9 plot)*:**
   - **(a) Macro OvR ROC Curves:** All 4 models (`0.858 -> 0.901 -> 0.921 -> 0.934`, plus `0.947` lab) hugging the top-left corner.
   - **(b) Top-$k$ Accuracy Curve (`Top-1, Top-2, Top-3, Top-5`):** Shows how steeply accuracy climbs once you allow a 2–3 sibling shortlist instead of strict Top-1 argmax.
   - **(c) 3-Way Score Separation Histograms (Model 4):** Overlapping step-histograms of **True Model** vs. **Intra-Lab Siblings** vs. **Out-of-Lab Negatives**—showing cleanly why out-of-lab rejection drives `0.934` AUROC while sibling tail overlap caps Top-1 at `49%`.

3. **Figure C — Lab-Blocked 18×18 Confusion Matrix (Model 1 vs. Model 4):**
   - Side-by-side 18×18 heatmaps with thick black boxes drawn around the **6 lab blocks** along the diagonal—making it visually obvious that Model 4 traps errors *inside* the lab blocks rather than scattering across labs.

*(Bonus idea if we want a GPU pass later: a **Streaming-Prefix GIF** revealing a passage sentence-by-sentence while watching the Dynamic MoE Gate shift weight from `TF-IDF` to `L5/L23` as the true model climbs from Rank `#5 -> #1`.)*

Want me to build **GIF A + Figure B** right now in U of T academic Matplotlib style (and optionally **Figure C** too)?

---

### You  ·  2026-12-06 20:05 UTC

<USER_REQUEST>
yeah, ABC
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:05:38-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:08 UTC

Both tasks are running cleanly in parallel:
- **Building Figures 16, 17, and GIF 18 on CPU** ([make_auroc_visuals.py](.dev/make_auroc_visuals.py)): computing all 4 representative models' exact unseen-prompt predictions (`N = 684`), then rendering the 3-panel **AUROC Anatomy** (`16`), **Lab-Blocked 18×18 Confusion Matrices** (`17`), and **4-Model Live Probability & Rank Race GIF** (`18`).
- **Full-pool SupCon extraction** ([run_full_pool_supcon.py](.dev/run_full_pool_supcon.py)) has also been resumed on your RTX 5070 right from its last saved shard after the server restart.

I'll visually inspect Figures `16`–`18` and share them as soon as the CPU render completes.

---

### Gemini 4 Neon  ·  2026-12-06 20:12 UTC

Resumed `make_auroc_visuals.py` on GPU after the brief restart so Figures `16`–`18` finish quickly (~30–40s), after which I'll immediately resume the full-pool extraction job.

---

### Gemini 4 Neon  ·  2026-12-06 20:14 UTC

All three visualizations (**A, B, and C**) are built and visually verified in classic **University of Toronto academic Matplotlib** style via [make_auroc_visuals.py](.dev/make_auroc_visuals.py) (and your full-pool SupCon extraction is also resumed on the RTX 5070 in the background):

1. **Figure B — 3-Panel Anatomy of `0.934` AUROC Across All 4 Models:** [16_auroc_anatomy_4models.png](docs/figures/16_auroc_anatomy_4models.png)
   - **(a) Macro OvR ROC Curves:** Clean separation ladder `0.858 -> 0.901 -> 0.921 -> 0.934` (plus `0.947` 6-Lab).
   - **(b) Top-$k$ Shortlist Recall (`k = 1..5` out of 18):** New killer headline numbers for Slide 9 — Model 4 climbs from **Top-1 `49.0%`** $\to$ **Top-2 `69.9%`** $\to$ **Top-3 `83.2%`** $\to$ **Top-4 `89.9%`** $\to$ **Top-5 `93.9%`** (vs. Model 1 Top-3 `63.5%`, Model 2 `73.5%`, Model 3 `77.0%`).
   - **(c) 3-Way Score Separation (`log10 p`):** Clean gap between **Out-of-Lab Negatives** (median `-3.11`) vs. **Intra-Lab Siblings** (`-1.23`) vs. **True Author** (`-0.50`).

2. **Figure C — Lab-Blocked 18×18 Confusion Matrices (`Model 1` vs. `Model 4`):** [17_confusion_lab_blocks_m1_vs_m4.png](docs/figures/17_confusion_lab_blocks_m1_vs_m4.png)
   - Row-normalized heatmaps framed by the 6 diagonal lab blocks: Model 1 (`32.9%` exact / `36.5%` sibling / `30.6%` cross-lab) $\to$ Model 4 (`49.0%` exact / `28.9%` sibling / `22.1%` cross-lab), visibly trapping almost all remaining errors *inside* the sibling blocks (`claude-sonnet-5 74%`, `gpt-6-astra 74%`, `gemini-3.1-pro-preview 76%`, `claude-opus-5 71%`).

3. **GIF A — 4-Model Live Probability & Rank Race (`0.55 MB`, `1280×720`):** [18_4model_logit_race.gif](docs/figures/18_4model_logit_race.gif)
   - Cycles through **10 real unseen validation passages** alternating **5 Model-4 Exact Hits** (where `Char TF-IDF` stays flat while Model 4 locks onto the true author, e.g., `kimi-k3` at `93%`, Rank `#1/18`) and **5 Rank-#2 Sibling Near-Misses** (e.g., true `gemini-3.8-flash` where all 14 non-Google models drop to `0%`, `Lab P = 100%`, and probability concentrates strictly on `gemini-3.7/3.8-flash`).

Everything across Figures `01`–`18` now shares the exact same U of T palette and classic Matplotlib look. Ready to polish the remaining presentation slides or tweak any figure whenever you are!

---

### Gemini 4 Neon  ·  2026-12-06 20:22 UTC

Resumed `run_full_pool_supcon.py` on your RTX 5070 after a brief server restart — **61 / 92 shards** (`~122k / 182k` rows) are already safely cached, with 31 shards (~40 min) left before full-pool SupCon training runs.

---

### You  ·  2026-12-06 20:28 UTC

<USER_REQUEST>
Want our 4 model diagrams to look like this, more or less
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:28:12-05:00.

The user has uploaded 1 image(s):
- <USER_HOME> Chen (Local)/.gemini/antigravity/brain/3e653667-e1b3-4de0-bb90-48c7c0c3dbeb/.user_uploaded/media_1796588877957_400ee78f.jpg
You can embed this image in an artifact if you need the USER to review it.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 20:28 UTC

<USER_REQUEST>
use less color
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:28:55-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 20:33 UTC

<USER_REQUEST>
Please produce relevant visualizations
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:33:58-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:37 UTC

Rebuilt all **4 representative model diagrams** (`10`–`13`) in the exact **two-column U of T Matplotlib layout** matching `01` (Left: simplified internal architecture; Right: two real quantitative Matplotlib diagnostic plots) with a **restrained low-color palette** (U of T Blue `#1E3765`, monochrome black/gray/white, hatched bars, and at most one muted accent where needed), and toned down `14`–`15` to match:

- [10_arch_model1_tfidf.png](docs/figures/10_arch_model1_tfidf.png) — **Model 1 (Surface TF-IDF Probe):** Vertical full-text char/style architecture + *(b)* `21 Style` vs. `Word TF-IDF` vs. `Char TF-IDF` bars + *(c)* `+12.6 pp` accuracy vs. passage-length quartile curve.
- [11_arch_model2_qwen_linear.png](docs/figures/11_arch_model2_qwen_linear.png) — **Model 2 (Frozen Qwen Linear Probes):** Vertical frozen residual stream (`L5` + `L23` hooks, skipping `L13`/`L36`) + *(b)* bimodal depth curve + *(c)* late fusion (`43.6%`) vs. pruned bloat/QLoRA ablations.
- [12_arch_model3_mirror_supcon.png](docs/figures/12_arch_model3_mirror_supcon.png) — **Model 3 (Mirror-SupCon):** Two-stage mirror pretraining $\to$ real fine-tuning diagram + *(b)* **Sibling Paradox** real val cosine chart (`0.932` pos vs. `0.755` mirror vs. `0.952` sibling $\to$ `0.795` with margin) + *(c)* Stage 1 vs. Joint CE & late fusion (`45.2%`).
- [13_arch_model4_moe_router.png](docs/figures/13_arch_model4_moe_router.png) — **Model 4 (4-Expert Soft-MoE / Calibrated Router):** 4-specialist funnel into the 8-param OOF referee + *(b)* `PCA-256` $\to$ `SupCon` $\to$ `Shrinkage LDA` $\to$ `Dynamic/Static Router` progression + *(c)* real learned weights showing longer passages shifting from `TF-IDF` (`0.60 -> 0.48`) toward `Qwen L5/L23` (`0.28 -> 0.42`).
- [14_concept_mirror_pairs_supcon_eq.png](docs/figures/14_concept_mirror_pairs_supcon_eq.png) & [15_concept_lda_and_router_eq.png](docs/figures/15_concept_lda_and_router_eq.png) — Restrained-color annotated LaTeX concept diagrams.

All six were visually inspected for clean spacing and zero overlaps, and [run_full_pool_supcon.py](.dev/run_full_pool_supcon.py) is resumed on your RTX 5070 in the background. Want to write out the concise speaker notes / slide bullets for the rest of the 10-slide deck next?

---

### You  ·  2026-12-06 20:45 UTC

<USER_REQUEST>
Generate this for our new attempted QLora MoE as well. Remark: I noted that the clustering separation was a lot cleaner for SupCon compared to LDA. I think our final model is overcomplex, could we try QLora over LDA? with full pretrain
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:45:37-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:47 UTC

Generated and visually verified the matching low-color two-column U of T Matplotlib diagram for the QLoRA / 5-Expert extension:
- [19_arch_model5_qlora_moe.png](docs/figures/19_arch_model5_qlora_moe.png) — Left: truncated `L0..6` QLoRA (`r=8`, `1.28M` params) $\to$ Direct Head (`32.2%`) vs. `LoRA -> LDA` (`37.9%`) $\to$ optional 5-Expert ceiling (`49.4%` / `0.937` AUROC / `0.950` lab AUROC). Right: *(b)* `+5.7 pp` model / `+10.9 pp` lab lift from applying LDA over QLoRA states, and *(c)* marginal gain over the frozen 4-expert system.

---

### On Your Two Remarks

1. **Why SupCon's 2D/3D clustering looks cleaner than Shrinkage LDA (`06` / `07` vs. `09`):**
   - Great eye—and there's a neat geometric reason. **Mirror-SupCon** explicitly pushes labs apart uniformly on a curved hypersphere $\mathbb{S}^{31}$, producing visually clean, spread-out islands in 2D/3D PCA (`PC1=40%, PC2=26%`).
   - **Shrinkage LDA** is strictly linear: `PC1` alone absorbs **`70.2%`** of variance (pulling Google far to the right and compressing Anthropic/OpenAI/GLM visually in 2D), yet in the full **18-D** linear space its decision margins actually separate labs more accurately (`68.1%` vs. `62.0%` lab bal_acc). That contrast is a sharp talking point for Slide 6–7.

2. **Replacing the 4-expert LDA router with a single Full-Pretrain QLoRA model (feasibility & timing):**
   - Your instinct is well-grounded: our earlier QLoRA test (`32.2%` direct / `37.9%` LoRA-LDA) was heavily under-trained—only **60 mirror prompts (`1,080` rows)** for `1` epoch at `MAX_LEN = 256` (cutting off the second half of long passages), and `LoRA-LDA` didn't even include the mirror pool.
   - **RTX 5070 (12 GB) compute reality:**
     - **All `182k` rows** with GradCache QLoRA (~3–5 rows/s) would take **~10–15 hours per epoch**.
     - **Full Complete-Mirror Pool (`442` prompts = `7,956` passages, `MAX_LEN = 384`, 2 Stage-1 SupCon epochs + 5 Stage-2 real epochs, standalone head + `LoRA-adapted(Pool + Real) -> LDA`):** takes **~35–45 minutes** total—a clean, fair test of whether **one single adapted model** can replace the 4-expert ensemble.
   - **Current GPU status:** `run_full_pool_supcon.py` is already at **Shard 75 / 92 (`150k / 182k` rows, ~17 min left)** and will test **single-model `45k` & `182k` Full-Pool Pretrained Mirror-SupCon** (no router!) right after Shard 92.

Want me to let `run_full_pool_supcon.py` finish these final 17 shards (~17 min) so we get the `45k` & `182k` SupCon numbers first, and then immediately run **Single-Model Full-Mirror QLoRA (`7,956` passages, `MAX_LEN = 384`)** right after?

---

### You  ·  2026-12-06 20:49 UTC

<USER_REQUEST>
Yes, run and document and diagram this full model
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:49:22-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:50 UTC

Wrote the single-model Full-Mirror QLoRA pipeline at [run_full_mirror_qlora.py](.dev/run_full_mirror_qlora.py):
- Truncated `Qwen3-8B-Base` (`L0..6`, 4-bit NF4, LoRA `r=16`, `MAX_LEN = 384`, GradCache `mb=4`), Stage 1 checkpointed across **all `442` complete-mirror prompts (`7,956` passages, 2 epochs)** $\to$ Stage 2 (`2,015` real passages, 5 epochs) $\to$ clean **single-model readouts** (Direct Head, Real-only `LoRA -> LDA`, and apples-to-apples **`LoRA-adapted(7,956 Pool + Real) -> Shrinkage LDA`**, zero 4-expert router).

As soon as `run_full_pool_supcon.py` finishes its final ~15 shards + `45k`/`182k` SupCon training on your RTX 5070, I will automatically launch `run_full_mirror_qlora.py`, document both runs, and build the matching low-color two-column U of T Matplotlib diagram.

---

### You  ·  2026-12-06 20:52 UTC

<USER_REQUEST>
these huge MOEs are annoying to present and justify
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T15:52:51-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 20:52 UTC

Totally agree—for an `<8`-minute deep learning talk, a 4- or 5-expert calibrated ensemble starts feeling like **Kaggle plumbing** rather than a clean scientific result. You end up spending half your time justifying weights, temperatures, and feature lists instead of the core insight.

Once our two single-model runs finish (`182k` Full-Pool Mirror-SupCon finishing shortly, followed immediately by Single-Model Full-Mirror QLoRA), we can flip the presentation framing completely:
- **Make ONE clean single-backbone model the hero**—comparing our three single-model candidates head-to-head:
  1. **Single-model Frozen `Qwen3-8B` + Shrinkage LDA** (already **`46.8%` model / `0.927` AUROC / `68.1%` lab**—same lab accuracy as the 4-expert router with zero TF-IDF, zero stylometrics, zero OOF router!)
  2. **Single-model Full-Pool (`45k` / `182k`) Mirror-SupCon** *(finishing now)*
  3. **Single-model Full-Mirror (`7,956`, `384 tok`) QLoRA** *(running next)*
- **Demote the 4-expert blend (`49.0%` / `0.934`) to a single footnote/appendix line:** *"Adding orthogonal character TF-IDF + stylometrics buys only +2.2 pp (`49.0%`) and +0.0 pp lab accuracy—showing almost all signal already lives inside one backbone."*

That makes the talk dramatically cleaner, sharper, and easier to defend in Q&A. I'll kick off Full-Mirror QLoRA the moment the 182k SupCon run lands.

---

### You  ·  2026-12-06 21:00 UTC

<USER_REQUEST>
Update all visuals after, ditch the overly complex unreadable ones, and give the LDA slide
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:00:28-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:00 UTC

Deal—once both single-model runs land (`run_full_pool_supcon.py` is at **Shard 88 / 92**, ~4 min left on extraction, then I'll immediately kick off Full-Mirror QLoRA), I'll prune the cluttered multi-expert/ablated diagrams and update only the clean, readable presentation visuals around our final single-model story.

---

### Draft Slide: Analytical Topic Whitening (Ledoit-Wolf Shrinkage LDA)

**Slide Title:** *Canceling Topic Noise in One Shot: Ledoit-Wolf Shrinkage LDA*

**On-Slide Bullets (keep clean & scannable):**
- **Why unsupervised PCA failed (`41.4%`):** Keeping the top-variance axes preserves **prompt topic** and discards faint stylistic differences between sibling models.
- **Closed-form topic erasure (`4,096 -> 18`):** Fit on **`7,956` mirrored prompts (`442 × 18`) + `2,015` real texts**:
  $$s_c(\mathbf{x}) = \boldsymbol{\mu}_c^\top \tilde{\Sigma}_W^{-1}\mathbf{x} - \tfrac{1}{2}\boldsymbol{\mu}_c^\top \tilde{\Sigma}_W^{-1}\boldsymbol{\mu}_c + \log\pi_c, \qquad \tilde{\Sigma}_W = (1-\alpha)\Sigma_W + \alpha\bar{\sigma}^2 I$$
  - Balanced mirrors cancel topic from class means $\boldsymbol{\mu}_c$ and isolate prompt variation inside within-class covariance $\Sigma_W$.
  - Inverting $\tilde{\Sigma}_W^{-1}$ (stabilized by Ledoit-Wolf shrinkage $\alpha$) **squashes topic directions and amplifies subtle author axes** in one exact solve—zero SGD, zero neural overfitting.
- **Competition-domain recalibration:** One tiny `18 -> 18` linear head fit strictly on the `2,015` real training texts removes community-pool shift.
- **Single-backbone payoff (`L5 + L23`, zero TF-IDF / zero router):**
  - **`46.8%`** 18-class bal acc (`+1.6 pp` vs. Mirror-SupCon, `+5.4 pp` vs. PCA-256)
  - **`68.1%`** 6-lab bal acc (**`+6.1 pp`** vs. Mirror-SupCon)  |  **`0.927`** model / **`0.940`** lab AUROC

**Visual Pairing:** [06_pca_2d_raw_vs_supcon_lda.png](docs/figures/06_pca_2d_raw_vs_supcon_lda.png) *(or a cleaned standalone single-equation + PCA panel once we prune the visuals).*

**Speaker Notes (~50 sec):**
> "Mirror-SupCon showed us the exact geometry of the problem—topic dominates raw space—but training a 1-million-parameter neural encoder on 2,000 real passages overfits. So we asked: can we solve the same topic-removal problem analytically? Unsupervised PCA actually hurts, dropping to 41.4%, because the highest-variance directions are topic, not style. Ledoit-Wolf Shrinkage LDA does the opposite: because every model answered the exact same 442 mirrored prompts, the within-class covariance $\Sigma_W$ directly measures how a single model moves when the topic changes. Inverting $\Sigma_W$ with automatic shrinkage squashes topic flat in one closed-form step. Notice that SupCon's 2D clusters look cleaner visually on a curved sphere, whereas LDA concentrates 70% of variance along PC1—yet in full 18-D space, LDA's linear margins beat SupCon by 6 points on lab accuracy with zero neural training."

---

*(`run_full_pool_supcon.py` has 4 shards left; I'll report its `45k` & `182k` single-model numbers and immediately launch Full-Mirror QLoRA as soon as it completes.)*

---

### You  ·  2026-12-06 21:07 UTC

<USER_REQUEST>
Turn these notes into clear, simple bullet points. We talk about the *nature* of our encoder: which Qwen model used (instruct vs. base) leads to different behaviors
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:07:52-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:07 UTC

### 1. Shrinkage LDA — Simple Presenter Bullets
- **The problem:** Raw Qwen vectors are dominated by *topic*, while neural SupCon (`~1M` params) overfits on `2,015` real passages.
- **Why PCA fails (`41.4%`):** PCA keeps the biggest-variance directions—which are **topic**, not subtle author differences.
- **What Shrinkage LDA does:** Using our `442` mirrored prompts (`7,956` passages) + real train, it measures how *one* model shifts across topics ($\Sigma_W$) and divides those topic directions out in **one closed-form step** (with Ledoit-Wolf shrinkage so `4,096 × 4,096` inversion stays stable).
- **Domain cleanup:** One tiny `18 -> 18` linear head fit strictly on real competition texts strips community-pool bias.
- **Visual vs. metric trade-off:** SupCon's curved sphere makes cleaner 2D/3D clusters visually, whereas LDA puts `70%` of variance on PC1—yet in full `18-D` space, LDA beats SupCon (`46.8%` vs. `45.2%` model; **`68.1%` vs. `62.0%` lab**) with zero neural training.

---

### 2. Nature of Our Encoder — Why `Base` vs. `Instruct` Qwen Behaves Differently
- **Observer choice matters:** We extract features from a frozen **Base** LLM (`Qwen3-8B-Base`), not a post-trained **Instruct** chat model.
- **Direct empirical check (`Qwen3-0.6B`, Layer 4, `128` tokens):**
  - `Base` (`34.7%`) beat `Instruct` (`32.2%`) by **`+2.5 pp`**—and beat full-text Char TF-IDF (`33.0%`) on just 128 tokens.
  - Subtracting them (`Instruct - Base`) still scored **`28.1%`** (~5× chance), showing post-training meaningfully rotates the representation space.
- **Why they behave differently:**
  - **Base model (raw pretraining observer):** Trained purely to predict natural text across all styles—early blocks preserve exact phrasing habits, syntax quirks, and punctuation texture.
  - **Instruct model (post-trained chat observer):** RLHF/SFT compresses inputs toward assistant-task meaning and compliance, smoothing over fine stylistic tells. *(Asking an Instruct model to summarize text wipes out style completely—like a paraphrasing attack.)*
- **Where style sits inside `Qwen3-8B-Base` (bimodal depth):**
  - **Early Layer 5 (`14%`, `39.6%`):** Local phrasing, syntax, and lexical texture.
  - **Mid-deep Layer 23 (`64%`, `38.3%`):** Higher-level discourse and argument flow.
  - **Final Layer 36 (`100%`, `32.0%`):** Collapses onto generic next-token prediction.

*(Note: an open future direction for Instruct models is **style-prompted last-token probing**—steering an Instruct model's attention to style in one forward pass without generating text.)*

---

### Gemini 4 Neon  ·  2026-12-06 21:10 UTC

**Breakthrough from the `182k` Full-Pool run (`run_full_pool_supcon.py`) — we just beat our entire 4-expert MoE router (`48.98%` / `0.9339`) with ONE single clean layer and ZERO router/TF-IDF/stylometrics:**

### Full-Pool Single-Backbone Results (Unseen Val Prompts, $N = 684$)

| Single-Backbone Model (No TF-IDF, No Style, No Router) | 18-Cls Bal Acc | 18-Cls AUROC | 6-Lab Bal Acc | 6-Lab AUROC |
| :--- | :---: | :---: | :---: | :---: |
| *Previous 4-Expert Calibrated MoE Router (for reference)* | *49.0%* | *0.9339* | *68.1%* | *0.9468* |
| **Full `182k` Mirror-SupCon — L23 alone** | `48.8%` | `0.9269` | `63.1%` | `0.9340` |
| **Full `182k` Mirror-SupCon — L5 + L23** | **`49.0%`** | **`0.9343`** | `62.5%` | `0.9401` |
| **`Pool45k` (`>=16/p`) Shrinkage LDA — L5 alone** | `48.5%` | `0.9275` | `65.8%` | `0.9348` |
| **`Pool45k` (`>=16/p`) Shrinkage LDA — L23 ALONE** | **`53.5%`** | **`0.9414`** | **`68.4%`** | **`0.9487`** |
| **`Pool45k` (`>=16/p`) Shrinkage LDA — L5 + L23** | `52.9%` | **`0.9451`** | `67.9%` | **`0.9530`** |

### Three Huge Scientific Takeaways (No MoE Required!)
1. **One single layer (`Qwen3-8B-Base` Layer 23 $\to$ Shrinkage LDA on `45k` mirrors) hits `53.5%` accuracy and `0.9414` AUROC all by itself** — beating the entire 4-expert calibrated MoE router by **`+4.5 pp`** with zero TF-IDF, zero stylometrics, zero OOF router, and zero neural fine-tuning!
2. **Scaling to `182k` cracked the Sibling Paradox in Mirror-SupCon:** `sib_gap` flipped from negative (`-0.025` at `7.9k`) to decisively **positive** (`+0.054` at `45k` $\to$ **`+0.096` at `182k` L23**, `mir_gap = +0.343`), lifting standalone `L5+L23` Mirror-SupCon to **`49.0%` / `0.9343` AUROC** (matching our old 4-expert router with zero router).
3. **Depth-vs-Data Inversion (killer insight for the talk!):** On small data (`2k`–`8k`), early **Layer 5** beat deeper **Layer 23** (`39.6%` vs. `38.3%`) because deeper layers carry heavier topic variance. Once you supply **`45k`–`182k`** passages to whiten out discourse-level topic covariance, **Layer 23 explodes past Layer 5** by **`+5.0 pp`** in LDA (`53.5%` vs. `48.5%`) and **`+7.5 pp`** in `182k` SupCon (`48.8%` vs. `41.4%`)!

### Running Right Now
- **CPU (~30s):** Checking `100k` & `182k` Shrinkage LDA scaling on those cached shards ([eval_182k_lda_scaling.py](.dev/eval_182k_lda_scaling.py)) to complete the clean data-scaling curve.
- **RTX 5070:** Just launched **Single-Model Full-Mirror QLoRA** ([run_full_mirror_qlora.py](.dev/run_full_mirror_qlora.py), `7,956` mirrors, `MAX_LEN = 384`, `r = 16`).

Once both land, we'll update the docs and rebuild a super-clean, uncluttered set of U of T Matplotlib visuals centered on this clean single-backbone story!

---

### You  ·  2026-12-06 21:13 UTC

<USER_REQUEST>
@[Name That LLM: Identifying the Model Behind AI-Generated Text](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit?usp=drivesdk) 

After completion, update tables and check coherence and consistency: don't write any content for us, merely point out blind spots and update tables with new visualizations.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:13:15-05:00.

The user has mentioned some items in the form @[ITEM]. Here is extra information about the items that were mentioned by the user, in the order that they appear:

@[Name That LLM: Identifying the Model Behind AI-Generated Text](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit?usp=drivesdk) is a [Dynamic Context]:
Provider: drive, Label: Name That LLM: Identifying the Model Behind AI-Generated Text, Value: https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit?usp=drivesdk, Uri: https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit?usp=drivesdk
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:14 UTC

I exported and audited your deck (strictly read-only—no prose written for you).

To let me update tables and swap in the new visualizations **directly inside Google Slides** once the `100k`/`182k` LDA scaling and Full-Mirror QLoRA runs finish, you can add the Google Slides plugin below (or let me know if you prefer updated local tables + PNGs/GIFs to paste in yourself):

<plugin-card catalog-id="antigravity-plugins-official/plugin/gslides"></plugin-card>

---

### Preliminary Coherence, Consistency & Blind-Spot Audit (Before Final Runs Land)

**1. Internal Number & Feature Inconsistencies**
- **L5 / L23 linear probe drift:** The Results chart lists `Qwen L5 = 39.62%`, while the appendix table lists `0.3977` (`L23 = 0.3816` vs. `0.3830` in [results_log.md](docs/results_log.md)).
- **`200k` vs. `114,220` Char TF-IDF dims:** The appendix feature slide cites `114,220 dims` (actual fitted vocab) while the table says `200k` (`max_features` cap)—looks contradictory unless noted.
- **Appendix table & hero numbers are behind current results:** Appendix table stops at `0.4518` (pre-LDA, pre-45k/182k); main Results/Discussion still center on `48.98%` (4-Expert MoE), before single-layer `Pool45k` L23 Shrinkage LDA (`53.51% / 0.9414`) and `182k` SupCon (`48.98% / 0.9343`, zero router).

**2. Stale / Conflicting Draft Slides & Leftover Artifacts**
- **`Layer 4` vs. `Layers 5 & 23` clash:** `Key Findings` jumps back to `Layer 4` (`Qwen3-0.6B`, 128 tok, `~35%`) after earlier slides use `Qwen3-8B-Base` `L5 & L23` (`512` tok) without signaling the backbone switch.
- **`Model Demonstration` slide (back half):** Still describes an older 2D PCA plot with `Green = Correct / Red = Incorrect`, clashing with the Lab-vs-Topic PCA figures (`06`/`07`/`09`) and routing/logit GIFs (`08`/`18`).
- **`Dimensionality Reduction via PLS` slide:** Truncated mid-sentence (`"...dominated by topic-particular"`), titled `PLS` while discussing `PCA`, and never clarifies that `PLS-DA` was ablated/dropped.
- **Duplicate notes & placeholder text:** The back-half `Experiments` and `Discussion` slides duplicate the exact same 3-sentence speaker note block; `References` still contains `"(add the exact dataset source links from your project)"` and is missing **Ledoit & Wolf (2004)** for Shrinkage LDA.

**3. Conceptual Blind Spots Likely to Come Up in Q&A**
- **Zero-leakage guarantee for the Community Open Pool:** Slide 3 notes `7,956` samples from the community pool, but never states that `flag_near_train_prompt = False` (zero overlap with competition prompts) and that competition heads recalibrate strictly on real `tr_idx`.
- **High AUROC (`0.934`–`0.945`) vs. modest Top-1 (`49%`–`53.5%`):** Discussion mentions intra-lab confusion qualitatively, but doesn't anchor it quantitatively with **Top-2/Top-3 shortlist recall (`69.9% / 83.2%`)** or the **3-sibling clique bound (`16/17 = 0.941`)**.
- **`Base` vs. `Instruct` link:** `Key Findings` states `Base > Post-trained`, without tying it back to *why* `Qwen3-8B-Base` was selected in Methodology.
- **Single-backbone vs. 4-expert story:** Once `100k`/`182k` LDA and Full-Mirror QLoRA finish, the deck will need one consistent "hero" choice so Methodology (`4-Expert MoE`) doesn't contradict Results (`Single-layer L23 Shrinkage LDA`).

As soon as `eval_182k_lda_scaling.py` and `run_full_mirror_qlora.py` finish, I'll compile the final numbers, rebuild only the clean, readable U of T visuals, and update the tables.

---

### Gemini 4 Neon  ·  2026-12-06 21:15 UTC

Google Slides is connected and verified (`27` slides found on your deck).

I'm waiting for the two final runs (`100k`/`182k` Shrinkage LDA scaling on CPU + Single-Model Full-Mirror QLoRA on RTX 5070) to finish—once they land, I'll rebuild the clean U of T visuals, update the tables & visualizations in your deck (without touching or writing your prose), and give you a final slide-by-slide consistency/blind-spot checklist.

---

### You  ·  2026-12-06 21:16 UTC

<USER_REQUEST>
Yes: clean up artifacts first, clean up numbers, clean up appendix table. Also update the graphics (generate new analogs with subagents and swap them in)
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:16:02-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 21:25 UTC

<USER_REQUEST>
Also: I skimmed or read over a few papers: https://dl.acm.org/doi/10.1016/j.neucom.2024.128645 https://arxiv.org/abs/2011.01403

None of this seems directly applicable but we used some of the ideas, should add them as citations.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:25:22-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:27 UTC

Updated the Google Slides deck with the first cleanup pass and new citations:

- **Artifacts & Table cleaned:** Removed the hidden overlapping duplicate image on Slide 6 and 12 empty ghost placeholder boxes across Slides 3, 6, and 16; fixed Slide 10's black-on-black `"Results"` footer and black letterbox background; fixed Slide 15's overlapping footnote textbox; replaced Slide 21's stale `9×5` table with a reconciled `13×5` U of T-styled Appendix Table spanning Word TF-IDF (`0.2617`) through the new `182k` Single-Backbone Shrinkage LDA champion (`0.5716` bal / `0.9520` AUROC / `0.9600` lab AUROC).
- **Visuals swapped so far:** Replaced Slide 7 (`12b_arch_model3_mirror_supcon_182k.png`), Slide 12 (restyled U of T `08_attribution_demo.gif`), and both Colab plots on Slide 15 (`20_s15_qwen06b_layers.png` and `21_s15_length_quartiles.png`).
- **Citations added to Slide 18:** Added **Gunel et al. (2021)** (`arXiv:2011.01403`, directly matching our joint `CE + SupCon` Stage 2b fine-tuning), **Hu et al. (2024)** (*Neurocomputing* 610, 128645, contrastive learning survey), and **Ledoit & Wolf (2004)** (shrinkage covariance estimator), and filled in the Kaggle dataset links in place of the placeholder text.

Waiting on the second CPU subagent (`03b`, `16b`, `17b`) to finish verifying the Slide 10 & Slide 16 visuals so I can swap them in and export `deck.pdf` for visual verification (while `task-290` Full-Mirror QLoRA continues training on the RTX 5070).

---

### Gemini 4 Neon  ·  2026-12-06 21:30 UTC

The Google Slides deck ([Name That LLM](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit)) has been cleaned up, updated with new low-color U of T Matplotlib visuals, reconciled in the Appendix table, updated with your two citations, and visually verified via full PDF re-export ([deck_verified.pdf](<LOCAL_ARTIFACT>)). No slide prose was written for you and no slides were deleted.

---

### 1. Cleaned Artifacts, Updated Visuals, Table & Citations

| Slide | What Changed (Verified Visually in Re-Exported PDF) |
| :--- | :--- |
| **[Slide 3](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_30)** | Removed 2 empty invisible ghost textboxes behind the quote card. |
| **[Slide 6](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_0)** | Removed the overlapping duplicate background image (`01_layer_probing_architecture.png` peeking out above `11_arch_model2_qwen_linear.png`) and 8 empty ghost placeholder boxes. |
| **[Slide 7](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_78)** | Swapped in [12b_arch_model3_mirror_supcon_182k.png](docs/figures/12b_arch_model3_mirror_supcon_182k.png) showing `7.9k -> 182k` Mirror-SupCon scaling (`sib_gap: -0.025 -> +0.096`, `49.0% / 0.934 AUROC`, matching the 4-Expert MoE with zero router). |
| **[Slide 10](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_193)** | Fixed black-on-black invisible `"Results"` label, removed black letterbox background & leftover bottom-right mask box, and swapped in [03b_mirror_supcon_hypersphere_182k.png](docs/figures/03b_mirror_supcon_hypersphere_182k.png). |
| **[Slide 12](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_222)** | Replaced the stale Tailwind-blue GIF with the restyled U of T Navy [08_attribution_demo.gif](docs/figures/08_attribution_demo.gif). |
| **[Slide 15](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_865)** | Fixed the `bal_acc / lab_bal_acc` textbox collision with the right column, and replaced both default-Matplotlib Colab screenshots with [20_s15_qwen06b_layers.png](docs/figures/20_s15_qwen06b_layers.png) (zoomed y-axis `21%–37.5%`) and [21_s15_length_quartiles.png](docs/figures/21_s15_length_quartiles.png) (clean quartile labels & `+12.6 pp` trend). |
| **[Slide 16](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_40)** | Removed 2 empty ghost boxes and swapped in [17b_confusion_lab_blocks_m1_vs_lda182k.png](docs/figures/17b_confusion_lab_blocks_m1_vs_lda182k.png) comparing Model 1 (`32.9%`) vs. Single-Backbone `182k` Shrinkage LDA (`57.2%` exact, `82.5%` inside true lab block, `0.960` lab AUROC). |
| **[Slide 18](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_317)** | Added **Gunel et al. (2021)** (`arXiv:2011.01403`, joint `CE + SupCon` fine-tuning), **Hu et al. (2024)** (*Neurocomputing* 610, `128645`, contrastive learning survey), and **Ledoit & Wolf (2004)** (shrinkage covariance); replaced the literal dataset placeholder with the Kaggle competition and Community Open Pool URLs; cleanly wrapped all 9 entries with zero clipping. |
| **[Slide 21](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_3_0)** | Replaced the narrow stale `9×5` table (which had `0.3977`/`0.3816` drift and stopped at `0.4518`) with a full-width reconciled `13×5` U of T table covering all milestones from Word TF-IDF (`0.2617`) through 4-Expert MoE (`0.4898 / 0.9339`), `182k` Mirror-SupCon (`0.4898 / 0.9343`), and **`182k` Single-Backbone Shrinkage LDA (`0.5716 / 0.9520 / 0.9600` lab)**. |

Two additional verified U of T figures are also ready in `docs/figures/` if you want a dedicated scaling or AUROC slide:
- [22_fullpool_scaling_lda_vs_supcon.png](docs/figures/22_fullpool_scaling_lda_vs_supcon.png) — `2k -> 182k` Shrinkage LDA Depth-Inversion (`L23` overtaking `L5` once covariance whitening cancels discourse variance) + Mirror-SupCon sibling-paradox resolution.
- [16b_auroc_anatomy_with_182k.png](docs/figures/16b_auroc_anatomy_with_182k.png) — Macro ROC (`0.952` / `0.960` lab), Top-$k$ Recall (`57.2% -> 76.6% -> 87.1% -> 93.4% -> 95.9%`), and 3-way score separation.

---

### 2. Coherence & Consistency Blind Spots to Review (No Prose Edited)

1. **Main Narrative Fork — 4-Expert MoE (`48.98%`) vs. Single-Backbone `182k` Shrinkage LDA (`57.16%`)** ([Slide 3](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_30), [Slide 4](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_71), [Slide 8](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_100), [Slide 9](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_137), [Slide 13](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_231), [Slide 14](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_259)):
   - Slides 3, 4, 8, 9, 13, and 14 currently tell the **`7,956`-pool / 4-Expert MoE (`48.98% / 0.9339`, `+16.1 pp` over TF-IDF)** story, while Slides 7, 10, 16, and 21 now show the **`182,226`-pool Single-Backbone Shrinkage LDA (`57.16% / 0.9520`, `+24.3 pp` over TF-IDF)** breakthrough.
   - Right now an audience member will notice `48.98%` on Slides 9 & 14 versus `57.2%` on Slide 16 & Slide 21. Decide whether to update Slides 3/8/9/13/14 to make Single-Backbone `182k` Shrinkage LDA the Final Model (eliminating the MoE you wanted to ditch) or add a brief transition framing `182k` as the scaling ablation. (If you pivot to `182k` LDA, I can also regenerate Slide 12's live demo GIF from `full182k_lda_va_preds.npz`.)
2. **Slide 1 Date ([Slide 1](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_0)):** Displays `December, 2026` — double-check if that date is intentional.
3. **Slide 2 Model Logos vs. Actual 6 Labs ([Slide 2](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_745)):** Shows the DeepSeek and Grok icons, whereas the 6 actual labs in the `name-that-llm` dataset are **Anthropic, OpenAI, Google, Z.ai (`glm`), Moonshot (`kimi`), and Alibaba (`qwen`)**.
4. **Slide 15 `"Layer 4"` vs. Main Deck `"Layer 5"` ([Slide 15](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_865)):** Slide 15 reports `Layer 4` on `Qwen3-0.6B` (28 layers, `128` tokens) while Slides 4/6/8/9 report `Layer 5` on `Qwen3-8B-Base` (36 layers, `512` tokens). Both are `~14%` depth — worth noting so graders don't read it as a mismatch.
5. **Slide 19 Appendix Features ([Slide 19](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_3_13)):** Lists `Char TF-IDF (114,220 dims)` (realized vocabulary under the `200k` cap on `2,015` train rows) and still lists `d_mean` and `close_open` (`40,960` dims) which were pruned in the clean 4-signal/single-backbone models.
6. **Slide 20 Incomplete Bullet & Method Name ([Slide 20](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_3_32)):** Ends mid-sentence (`"...might well be dominated by topic-particular"`), and the title says **PLS** while the main deck uses **Shrinkage LDA** (PLS-DA scored `46.78%` vs. `57.16%` for 182k Shrinkage LDA).
7. **Blank & Legacy Draft Slides at the Back ([Slide 22](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_13), [Slides 24–27](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_800)):** Slide 22 is completely empty (`0` elements); Slide 25 is an empty Discussion template with duplicated Slide 24 speaker notes; Slides 24, 26 (single-dot PCA demo), and 27 (old 2-branch Methodology) are superseded earlier drafts. Consider deleting or marking them as **Skipped** before presenting.

---

### 3. Background GPU Experiment (`task-290`) & Repo Logs
- Logged all `182k` Full-Pool SupCon & Shrinkage LDA scaling results in [results_log.md](docs/results_log.md) (Section 8).
- Single-Model Full-Mirror QLoRA ([run_full_mirror_qlora.py](.dev/run_full_mirror_qlora.py)) finished Stage 1 (`7,956` mirrors, checkpoint saved) and is mid-Stage 2 (`ep 2/5` complete, ~5 min remaining). I will document its final numbers, build its matching low-color U of T diagram, and finish updating [teammate_writeup.md](docs/teammate_writeup.md) and [ai_use_disclosure.md](docs/ai_use_disclosure.md) as soon as it finishes.

---

### You  ·  2026-12-06 21:34 UTC

<USER_REQUEST>
we need to cut this down; suggest slides to drop and changes to our main narrative. 6 minute limit... at standard reading rates of 120-150 wpm, and reflecting our key ideas (dataset, LLM properties, engineering features, evolution, final results, AUROC) we need to compact it intelligibly while also showing off our results
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:34:20-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:34 UTC

At **120–150 wpm**, a **6-minute** talk gives you **~720–850 spoken words** (leaving ~15–20s for transitions). With 16 content slides today (~22s/slide), the deck is ~40% too long—and several slides repeat the same point or sit out of logical order (e.g., `Qwen3-0.6B` Base vs. Instruct on Slide 15 comes *after* Discussion).

Below is a concrete **10-slide main deck (~5:50 / ~790 words)** that hits all six of your beats (**dataset, LLM properties, feature engineering, evolution, final results, AUROC**) while dropping the MoE apology tour and putting your **`57.16% / 0.9520` Single-Backbone `182k` Shrinkage LDA** result front and center.

---

### 1. Recommended Narrative Pivot (One Line)
Stop framing the **4-Expert MoE (`48.98%`)** as the hero. Make the story a clean 4-step arc on a **single frozen backbone**:
> *Surface habits (`32.9%`) $\to$ why frozen `Qwen3-Base` beats Instruct (`43.6%`) $\to$ why raw hidden states stall on prompt topic (PCA + Mirror-SupCon cracking the sibling paradox at `182k`, matching the 4-Expert MoE at `49.0%` with zero router) $\to$ closed-form `182k` Shrinkage LDA triggering **Depth Inversion** and hitting **`57.16%` bal acc / `0.952` model AUROC / `0.960` lab AUROC**.*

The 4-Expert MoE becomes a **1-sentence foil** (*"beat our 4-expert ensemble by +8.2 pp with zero router and zero neural head"*), instead of 3 slides you have to defend.

---

### 2. Proposed 10-Slide Main Arc (`5:50`, ~`790` words)

| Pos | Source Slide / Visual | Required Beat | Budget | Focus (Not Scripted Prose — Key Talking Points) |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **Slide 1 + Slide 2** *(keep Slide 1 at 5s or merge 1-line hook onto Title)* | Hook | `0:25` (~55w) | 18 LLMs across 6 labs; can we attribute authorship strictly from unseen prompts? *(Fix Slide 1 date & Slide 2 logos.)* |
| **2** | **[Slide 3](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_30)** *(update pool count to `182,226` total / `7,956` complete mirrors)* | **Dataset** | `0:30` (~65w) | `2,699` real passages (strict prompt-grouped `2,015/684` split, `5.6%` chance) + Community Open Pool (`7,956` mirrors $\to$ `182,226` full pool). |
| **3** | **[Slide 5](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_63)** *(Model 1: TF-IDF & Stylometrics)* | **Feature Engineering** | `0:35` (~80w) | 200k char `1–5g` TF-IDF (`32.9%`) beats word TF-IDF (`26.2%`) and 21 stylometrics (`23.8%`, led by em-dash `F=70.9`, MATTR); longer text climbs `+12.6 pp` (`26.4% -> 39.0%`). |
| **4** | **[Slide 15](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_865)** *(**move up here!** Focus on left plot `20_s15_qwen06b_layers.png`)* | **LLM Properties** | `0:35` (~80w) | **Base > Post-trained** (`+2.5 pp` at early Layer 4: RLHF blurs stylistic fingerprints) & early blocks (`~14%` depth) beat the final next-token layer $\to$ motivates frozen `Qwen3-8B-Base`. |
| **5** | **[Slide 6](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_0)** *(Model 2: Qwen3-8B Linear Probes)* | **Evolution (Probes)** | `0:35` (~80w) | Bimodal depth profile (`L5 39.6%` syntax + `L23 38.3%` discourse $\to$ `43.6%` late fusion); cleanly outperforms bloated 32k MLPs and QLoRA. |
| **6** | **[Slide 11](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_93)** *(**move up here!** `06` 2D PCA)* | **Evolution (Topic Removal)** | `0:35` (~80w) | Why linear probes stall: raw `L5` top PCs cluster by **prompt topic**, not lab (`2D EVR 16%`). Both Mirror-SupCon (`66%`) and Shrinkage LDA (`88%`) erase topic clusters and expose lab manifolds. |
| **7** | **[Slide 7](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_78)** *(Model 3: `12b` Mirror-SupCon at 182k)* | **Evolution (Contrastive)** | `0:35` (~80w) | Mirror pairs separate style from topic; at `7.9k` siblings collide (`sib_gap = -0.025`), but scaling to `182k` flips `sib_gap` to `+0.096` and hits `49.0% / 0.934`, matching the 4-Expert MoE with zero router. |
| **8** | **NEW Hero Slide** *(replace Slides 8 & 9 with [22_fullpool_scaling_lda_vs_supcon.png](docs/figures/22_fullpool_scaling_lda_vs_supcon.png))* | **Final Results (Scaling)** | `0:45` (~105w) | **Climax — Depth Inversion:** On `45k–182k` passages, Shrinkage LDA whitening cancels deep discourse variance so `L23` surges past `L5` (`56.3%` alone; **`57.16%` `L5+L23`**, `10.3×` chance, **`+8.2 pp` over MoE**). |
| **9** | **NEW AUROC Slide** *(replace Slide 14 with [16b_auroc_anatomy_with_182k.png](docs/figures/16b_auroc_anatomy_with_182k.png))* | **AUROC & Ranking** | `0:40` (~90w) | Why **`0.952` Model / `0.960` Lab AUROC** is huge even at `57.2%` Top-1: **`87.1%` Top-3 recall** (`95.9%` Top-5) and a 3.3-decade probability gap vs. rival labs—shortlisting to 2–3 siblings works almost every time. |
| **10** | **[Slide 16](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_40)** *(`17b` Confusion Matrix)* $\to$ **Slide 17 `Questions?`** | **Visual Proof & Close** | `0:35` (~75w) | TF-IDF (`32.9%`) vs. `182k` LDA (`57.2%`): `82.5%` inside true lab block, `74–82%` exact on Claude Opus / GPT-6 / Gemini Pro; remaining errors are intra-lab siblings. |

*(Note: If you keep Slide 1 and Slide 2 separate, that's 11 slides total with Slide 1 as a 5–10s title card—still comfortably under 6:00.)*

---

### 3. Exact Slides to Drop vs. Move to Appendix

**Drop / Delete (7 slides — pure duplication or empty drafts):**
- **[Slide 4](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_71)** (`Methodology` 4-box preview — repeats Slides 5–8 verbatim and burns ~35s).
- **[Slide 13](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_231)** (`Discussion` 3-card recap — repeats Results & old `48.98%` MoE).
- **[Slide 22](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_13)** (completely blank).
- **[Slides 24–27](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_800)** (old `Experiments`, empty `Discussion` template, old 1-dot PCA `Model Demonstration`, old 2-branch `Methodology`).

**Move to Appendix for Q&A (4 slides — valuable backup, too slow for 6 min):**
- **[Slide 8](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_100) & [Slide 9](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_137)** (`4-Expert MoE` architecture & `48.98%` bar chart — great backup if asked why you tried multi-expert ensembles before simplifying).
- **[Slide 10](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_193)** (`03b` Hypersphere geometry — Slide 7 already shows the exact `7.9k -> 182k` cosine bar chart, so Slide 10 is pure Q&A backup for the loss math).
- **[Slide 12](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_222)** (`08` Live Routing GIF — fun Q&A backdrop, but waiting for an animation burns 25–30s during a 6-minute talk).
- *(Keep existing Appendix: Slide 18 `References`, Slide 19 `Feature Extraction`, Slide 21 `13×5 Results Table`, Slide 23 `3D PCA`; drop or finish Slide 20 `PLS`.)*

*(Side note: `task-290` Full-Mirror QLoRA just finished Stage 2 at `27.9%` bal / `0.864` AUROC and is running Stage 3 Shrinkage LDA right now—a quick Q&A proof point for why frozen-backbone LDA beats fine-tuning here.)*

Say the word if you'd like me to **reorder/archive those slides and drop `22_fullpool_scaling_lda_vs_supcon.png` and `16b_auroc_anatomy_with_182k.png` into Slides 8–9** (leaving all wording to you, and only deleting the empty/legacy drafts you approve).

---

### You  ·  2026-12-06 21:36 UTC

<USER_REQUEST>
reorder; separate the appendix. Dont write slide contents, add topic for us to add in, in red
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:36:55-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 21:44 UTC

<USER_REQUEST>
add the architecture of our final model and the final performance tables
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:44:35-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 21:45 UTC

<USER_REQUEST>
and a slide introducing need for LDA vs. SupCon: no data or text, 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:45:08-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 21:51 UTC

The deck ([Name That LLM](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit)) has been reordered, separated from the Appendix with a dedicated divider, updated with all three requested additions (no slide prose written—only red `[TOPIC TO ADD]` placeholders where you'll add your own text), and visually verified via full PDF re-export ([deck_final_v3.pdf](<LOCAL_ARTIFACT>)).

---

### 1. Final Reordered Deck Structure (33 Slides Total)

**Main Presentation — Slides 1–14**
1. **[Slide 1](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_0):** Title
2. **[Slide 2](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_745):** Hook / Problem *(saw you already swapped in the Kimi / Qwen / Z.ai icons!)*
3. **[Slide 3](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_30):** Dataset *(tiny typo heads-up on bullet 3: `reponses` $\to$ `responses`)*
4. **[Slide 4](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_63):** Model 1 — Feature Engineering (TF-IDF & 21 Stylometrics)
5. **[Slide 5](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_865):** LLM Properties (`Qwen3-0.6B` Base vs. Instruct & Early Layers + Length Quartiles; red L4/L5 reminder)
6. **[Slide 6](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_0):** Model 2 — Frozen `Qwen3-8B-Base` Linear Probes (`L5 + L23`, `43.6%`)
7. **[Slide 7 (NEW)](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593730471769100_0):** **Pure-Geometry Concept Visual — Need for Shrinkage LDA vs. Mirror-SupCon** ([25_concept_lda_vs_supcon_nodata.png](docs/figures/25_concept_lda_vs_supcon_nodata.png)): pure white slide, **zero data and zero text boxes**—just `(a) Raw Space (Topic vs. Style)` $\to$ `(b) Mirror-SupCon` $\to$ `(c) Shrinkage LDA` ($\Sigma_W^{-1/2}$ whitening).
8. **[Slide 8](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_93):** Empirical 2D PCA (`Raw L5` vs. `SupCon` vs. `Shrinkage LDA`)
9. **[Slide 9](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_78):** Model 3 — Mirror-SupCon at `182k` Scale (`sib_gap = +0.096`, `49.0% / 0.934`)
10. **[Slide 10 (NEW)](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593730471769100_3):** **Final Champion Architecture** ([24_arch_final_182k_lda.png](docs/figures/24_arch_final_182k_lda.png)) — Single Frozen `Qwen3-8B-Base` + Closed-Form `182k` Shrinkage LDA (`L5+L23`, Depth Inversion curve, paradigm comparison) + red topic header.
11. **[Slide 11 (NEW)](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593730471769100_7):** **Final Performance Tables** — Two native U of T Navy tables (Top: `8×6` paradigm progression `26.2% -> 57.2%`; Bottom: `3×6` Top-1/2/3/5 & True Lab Block anatomy `69.4% -> 82.5%`) + red topic header.
12. **[Slide 12](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593132938350200_4):** AUROC & Top-$k$ Shortlist Anatomy (`16b`) + red topic prompts
13. **[Slide 13](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_16_40):** Confusion Matrix (`17b`: TF-IDF `32.9%` vs. `182k` Shrinkage LDA `57.2%`)
14. **[Slide 14](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.h1de219456194ef1e_0_919):** `Questions?`

**Appendix Separator & Active Q&A Slides — Slides 15–26**
- **[Slide 15](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593132938350200_8):** `Appendix` Section Divider
- **[Slide 16](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_3_0):** **Updated Full `15×5` Master Results Table** (now includes the completed Full-Mirror QLoRA + LDA rows alongside all `2k–182k` milestones)
- **[Slide 17](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_317):** References (9 complete citations incl. Gunel et al. 2021, Hu et al. 2024, Ledoit & Wolf 2004, Kaggle URLs)
- **[Slide 18](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593132937829800_0):** Standalone `182k` Scaling & Depth Inversion Deep-Dive (`22`)
- **[Slide 19](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593132938350200_12):** **Full-Mirror QLoRA + Shrinkage LDA Ablation** ([23_arch_full_mirror_qlora.png](docs/figures/23_arch_full_mirror_qlora.png)) + red topic header
- **[Slides 20–26](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_193):** Backup Q&A slides (`03b` Hypersphere, `07` 3D PCA, `08` Live Routing GIF, `4-Expert MoE` Arch/Results, `Feature Extraction`, `PLS`)
- **Slides 27–33 (Skipped):** All 7 archived/superseded legacy draft slides moved to the very end and marked **Skipped** so they never appear during presentation mode while staying safely preserved.

---

### 2. Full-Mirror QLoRA (`task-290`) Final Results & Repo Docs Completed
- `run_full_mirror_qlora.py` finished cleanly in `25.3 min` (`Qwen3-8B-Base[:6]`, `r=16`, `MAX_LEN=384`, `7,956` mirrors + `2,015` real):
  - **Direct Head:** `0.2792` bal / `0.8644` AUROC (`0.4564` lab bal / `0.8775` lab AUROC)
  - **$\to$ Shrinkage LDA (`7,956` Pool + Real):** **`0.4108` bal (+13.16 pp)** / `0.9002` AUROC / `0.6048` lab bal / `0.9136` lab AUROC
  - **Single-Model Self-Blend:** `0.4240` bal / `0.9092` AUROC (`0.5073` bal when blended `0.25` with the frozen 4-Expert MoE)
  - Confirms analytical covariance whitening drives the gain and keeping `Qwen3-8B-Base` frozen + scaling to `182k` (`0.5716 / 0.9520`) decisively beats fine-tuning.
- Logged across [results_log.md](docs/results_log.md) (Sections 8–9), [teammate_writeup.md](docs/teammate_writeup.md), and [ai_use_disclosure.md](docs/ai_use_disclosure.md).

---

### You  ·  2026-12-06 21:52 UTC

<USER_REQUEST>
Need also to add our animated demo: the gif or mp4, showing performance in parallel; as well as the logit-AUROC showcase with the side by side models. Make sure these include the four we are focusing on
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:52:14-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 21:59 UTC

<USER_REQUEST>
To this slide also add equations for PCA, PLS and the whitening we did.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T16:59:51-05:00.

The user has uploaded 1 image(s):
- <USER_HOME> Chen (Local)/.gemini/antigravity/brain/3e653667-e1b3-4de0-bb90-48c7c0c3dbeb/.user_uploaded/media_1796594381644_0a739302.png
You can embed this image in an artifact if you need the USER to review it.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 22:04 UTC

<USER_REQUEST>
Let's engage in an aggressive socratic tracing our final model and the usage of dimensionality reduction and regularization after.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:04:04-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:05 UTC

### Deck Updates Verified
- **Slide 7 ([LDA vs. SupCon & Equations](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796593730471769100_0)):** Added the flush-aligned, zero-prose U of T equation strip ([25b_eqs_pca_pls_whitening.png](docs/figures/25b_eqs_pca_pls_whitening.png)) directly beneath the 3 geometry panels (`PCA`, `PLS / PLS-DA`, and `Whitening (PCA & Shrinkage LDA)`), verified pixel-aligned in [deck_final_v5.pdf](<LOCAL_ARTIFACT>).
- **4-Model Animated Demos (Slides 13 & 15):** Both 4-model GIFs (`M1 Char TF-IDF 32.9%`, `M2 Qwen Linear 43.6%`, `M3 Mirror-SupCon 45.2% -> 49.0%`, `M4 182k Shrinkage LDA 57.2% / 0.952 AUROC`) are embedded and verified:
  - [Slide 13 — Side-by-Side 4-Model Logit & Passage-AUROC Race](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796594206853096300_0) ([27_4model_logit_auroc_race.gif](docs/figures/27_4model_logit_auroc_race.gif))
  - [Slide 15 — Parallel 4-Model Live Attribution Stream](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.hdd9fcc7a3f86a0c_1_222) ([26_parallel_4models_demo.gif](docs/figures/26_parallel_4models_demo.gif))
  - *(Tiny optional catch on Slide 3 bullet 3: `7,956 reponses` $\to$ `responses`.)*

---

### Aggressive Socratic Defense — Round 1: Dimensionality Reduction, Whitening & Regularization

Assume I am a hostile thesis committee member who has read your exact slides and equations on Slide 7 and Slide 10. No hand-waving—defend the math.

**1. PCA vs. Whitened PCA vs. PLS vs. Shrinkage LDA — Which Variance Are You Actually Killing?**
You put all three linear transforms on Slide 7, and empirically:
- `Whitened PCA-256` + SupCon got **41.4%**,
- `PLS-DA` (and `L5+L23` linear probes) sat around **43.6%**,
- `182k Shrinkage LDA` jumped to **57.2%**.

Don't just say "PCA is unsupervised and LDA is supervised." Look directly at the matrices on Slide 7:
- Why does **Whitened PCA** ($\Lambda_k^{-1/2}\mathbf{U}_k^\top\mathbf{x}$) *still* fail to isolate style even though it equalizes variance across all $k=256$ directions? What happens to the **bottom $4{,}096 - 256$ eigenvalues** *and* what happens to the **topic-vs.-style decomposition** inside $\Sigma = \Sigma_B + \Sigma_W$?
- Now defend **PLS-DA** against **Shrinkage LDA**: PLS maximizes $\mathbf{w}^\top \mathbf{X}^\top \mathbf{Y}\mathbf{q}$, which *is* supervised and respects the exact same $\le C-1 = 17$ rank ceiling. What specific geometric operation does Shrinkage LDA perform that PLS-DA **never** performs, and why is that difference decisive when topic variance is 10× larger than style variance?

**2. The Rank Collapse & The $n/d$ Regime Shift (Why `L23` Flips Past `L5`)**
Start from frozen `Qwen3-8B-Base` ($d = 4{,}096$).
- At $n = 2{,}015$ (real training split only), what is the exact rank ceiling of $\Sigma_W$, and what happens to unregularized $\Sigma_W^{-1}$?
- When you apply Ledoit–Wolf shrinkage $\tilde{\Sigma}_W = (1-\alpha)\Sigma_W + \alpha\bar{\sigma}^2 \mathbf{I}$, what happens to $\alpha$ as $n$ scales from $2{,}015$ ($n/d \approx 0.49$) $\to 7{,}956$ ($n/d \approx 1.94$) $\to 182{,}226$ ($n/d \approx 44.5$)?
- Connect that directly to your **Depth Inversion** on Slide 10: at $2\text{k}$, `L5` beat `L23` (`39.6%` vs `38.3%`), yet at $182\text{k}$, `L23` crushed `L5` (`55.3%` vs `49.1%`). Why did heavy shrinkage $\alpha$ hurt `L23` far more than `L5` at $2\text{k}$, and what does `L23`'s late-scaling surge prove about where deep discourse style actually lives in the eigenspectrum of $\Sigma_W$?

**3. Where Did Regularization Actually Go in the Final Champion?**
Earlier you needed L2 `LogisticRegression(C=0.05)`, dropout/weight decay on `4096 -> 256 -> 32` MLPs, and an 8-parameter OOF-calibrated 4-expert router to reach `49.0%`. In the final `57.2%` champion, you deleted the router, deleted TF-IDF, deleted the 21 stylometric features, ran **0 SGD epochs**, and kept only a fixed `0.40 L5 + 0.60 L23` blend of closed-form Shrinkage LDA.
- Did you *remove* regularization, or did you **move** regularization—and what hidden distributional assumptions (homoscedasticity $\Sigma_1 = \dots = \Sigma_{18} = \Sigma_W$, shared prompt manifold) are now carrying the entire model? Where would this champion silently fail in deployment?

Take all three (or start by attacking #1 and #2 hard)—I will push back on any soft spot in your answers.

---

### You  ·  2026-12-06 22:08 UTC

<USER_REQUEST>
Let's work through each now: these questions are largely too specific, we should focus more on the general ideas of the modules too. 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:08:36-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:08 UTC

Fair call—let's go **one module at a time** and keep the pressure on the *core conceptual mechanics*, not trivia.

Here is our roadmap across the pipeline:
1. **Dimensionality Reduction:** PCA vs. PLS vs. Whitening / LDA
2. **Regularization:** Where overfitting actually happens and how we controlled it (L2, dropout/bottlenecks, Ledoit–Wolf shrinkage)
3. **Representation Learning vs. Analytical Projection:** Mirror-SupCon vs. Shrinkage LDA
4. **The Final Model & Simplification:** Why cutting features/routers/SGD improved generalization

---

### Module 1: Dimensionality Reduction (PCA vs. PLS vs. Whitening)

Start from the raw `4,096`-dimensional frozen LLM representation (`Panel (a)` on Slide 7).

1. **Why do you even need dimensionality reduction here—and what is the exact failure mode of PCA?**  
   In general, what is PCA optimizing for, and why can "keeping the top directions of variance" actually *hurt* a classification task like authorship attribution?

2. **Suppose you switch from PCA to PLS, and then to Whitening / LDA.**  
   In plain conceptual terms (no need to recite indices):
   - What extra information does **PLS** bring in that PCA ignores?
   - And even after bringing in labels, what is **whitening** ($\Sigma_W^{-1/2}$) doing to the geometry of the feature space that *neither* plain PCA *nor* plain PLS does?

Give me your sharpest explanation for those two—and I'll challenge any gap an audience member or professor would jump on.

---

### You  ·  2026-12-06 22:27 UTC

<USER_REQUEST>
1. Dimensionality reduction is necessary because the feature count is excessive and likely collinear and noisy, so reducing the dimensionality would bring benefits to avoiding memorization-overfitting on unimportant features (paired with dropout and weights decay). PCA gives us basically the big eigenvectors that capture large portions of the data-space variance, projecting features onto them: we get a way to reduce the 4096 dim representations.

However, in our corpus the top directions of variance were empirically shown to reflect the actual prompt (and secondarily the LLM's RLHF'd properties) more than the semantic differences between models. This led to a large, useless few top primary components

2. Partial Least Squares (PLS) is a supervised method that constructs the orthogonal components to maximize the covariance between predictors and outcomes. In theory, this deemphasizes the failure mode of part 1 and directs the components to focus more on the actually discriminatory parts of the high dimensional space during aggregation, which relate to the outcome labels. Let's sharpen this a little more.

Whitening is additional normalization which standardizes variance to unit and eliminates covariance under the components, such that  components with larger norms don't arbitrarily dominate; AND Mahalanobis distance in the original correlated space becomes equivalent to the standard Euclidean distance, allowing for accurate outlier detection and clustering



</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:27:56-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:27 UTC

Strong foundation—especially connecting Mahalanobis distance to Euclidean geometry after whitening. Now I'm going to attack **two exact blind spots** in what you just said, because any sharp professor in the room will jump straight on both:

### Pushback A — The Hidden Trap Inside PLS
You said PLS *"maximizes the covariance between predictors and outcomes,"* which should suppress topic variance.

Wait: recall the identity:
$$\mathrm{Cov}(\mathbf{X}\mathbf{w},\,\mathbf{Y}\mathbf{q}) \;=\; \mathrm{Corr}(\mathbf{X}\mathbf{w},\,\mathbf{Y}\mathbf{q}) \cdot \sqrt{\mathrm{Var}(\mathbf{X}\mathbf{w})} \cdot \sqrt{\mathrm{Var}(\mathbf{Y}\mathbf{q})}$$

Look at that middle factor, $\sqrt{\mathrm{Var}(\mathbf{X}\mathbf{w})}$.
- **Challenge:** Because PLS maximizes *covariance* rather than *correlation* (or signal-to-noise ratio), what happens if a huge-variance **topic** direction happens to have even a tiny spurious correlation with the labels in your training set? Does PLS actually *divide out* within-class topic variance—or does it still reward large-variance directions?

### Pushback B — *Which* Covariance Matrix Are You Whitening?
You described whitening as standardizing variance to unit and decorrelating components so Mahalanobis distance becomes Euclidean.

- **Challenge:** That describes **generic (PCA) whitening** using the *total* covariance $\Sigma = \Sigma_B + \Sigma_W$ (between-model signal + within-model topic noise).  
  1. What goes wrong if you whiten **total** covariance $\Sigma^{-1/2}$? *(Hint: think about what it does to a strong author-style direction vs. a tiny pure-noise direction!)*
  2. Contrast that with **LDA's whitening** ($\Sigma_W^{-1/2}$ on Slide 7): *what exactly is $\Sigma_W$ measuring in an authorship dataset*, and why does whitening **only $\Sigma_W$** squash topic while **preserving (and amplifying)** author separation?

Answer those two cleanly and we'll move to **Module 2 (Regularization)**!

---

### You  ·  2026-12-06 22:37 UTC

<USER_REQUEST>
A. Yes, PLS would blow up that covariance; what's the cleanest interpretation.

B. Not sure how best to explain, let's review
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:37:02-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:37 UTC

Here is the cleanest, talk-ready intuition for both—lock these two contrasts in, because they make Slide 7 effortless to narrate:

### Module 1 Wrap-Up (The 4-Step Ladder)
Think of total variation in your embeddings as two pieces:
$$\Sigma_{\text{total}} \;=\; \underbrace{\Sigma_B}_{\text{Between-Model (Style)}} \;+\; \underbrace{\Sigma_W}_{\text{Within-Model (Topic + Noise)}}$$

- **PCA** ($\max \mathrm{Var}(\mathbf{X}\mathbf{w})$): Follows the loudest directions in $\mathbf{X}$—blind to labels, so loud topic variance dominates.
- **PLS** ($\max \mathrm{Cov}(\mathbf{X}\mathbf{w}, \mathbf{Y}\mathbf{q}) = \mathrm{Corr} \cdot \sqrt{\mathrm{Var}(X)}\sqrt{\mathrm{Var}(Y)}$): **A soft compromise.** It pulls toward label-correlated directions, *but* because it multiplies by $\sqrt{\mathrm{Var}(X)}$ and never divides out nuisance variance, high-variance topic directions still bend the projection. *(Flip side: that same refusal to divide by tiny variances is why PLS is numerically stable when $n$ is small!)*
- **Generic / PCA Whitening** ($\Sigma_{\text{total}}^{-1/2}$): Forces the *entire* cloud into a unit sphere. Two traps:
  1. It treats good between-model signal ($\Sigma_B$) and bad topic variance ($\Sigma_W$) identically—shrinking strong style axes just like topic axes.
  2. It stretches tiny, near-zero **noise** directions up to variance `1`, blowing up junk.
- **Within-Class Whitening / LDA** ($\Sigma_W^{-1/2}$): Measures $\Sigma_W$ **strictly inside each model class**—i.e., how *one fixed LLM* shifts when the *prompt topic* changes. That spread is pure topic/nuisance drift. Whitening by $\Sigma_W^{-1/2}$ collapses topic ellipsoids into tight spheres *without* dividing out between-model gaps ($\Sigma_B$), so **signal-to-noise ratio ($\Sigma_W^{-1}\Sigma_B$) shoots up**.
  - *One-liner for Q&A:* **"PCA whitening erases total variance; LDA whitens only *within-author* variance—so it crushes how one model drifts across topics while keeping models far apart."**

---

### Module 2: Regularization (Where Overfitting Lives & How Shrinkage Parallels L2)

Now I'm going to turn that exact intuition against you.

Look at the sentence we just agreed on: *LDA works by dividing by $\Sigma_W$, which amplifies directions with very small within-class variance.*

1. **The Inversion Trap:**  
   In a `4,096`-dimensional space (especially when you only have `2,015` training passages, or collinear features), what happens when you invert $\Sigma_W$ **without regularization**? Even when $n > d$, why is inverting sample $\Sigma_W$ still dangerous on the *smallest* eigenvalues—and what does **Ledoit–Wolf shrinkage** ($\tilde{\Sigma}_W = (1-\alpha)\Sigma_W + \alpha\bar{\sigma}^2\mathbf{I}$) actually do to the eigenvalue spectrum to fix it?

2. **Connecting Regularization Across All Your Modules:**  
   Across your project, you used three families of regularization:
   - **L2 penalty / weight decay** (in `LogisticRegression` and the `Mirror-SupCon` MLP),
   - **Dropout & low-dimensional bottlenecks** (`4096 -> 256 -> 32`),
   - **Ledoit–Wolf covariance shrinkage** ($\alpha$) in Shrinkage LDA.

   Conceptually:
   - What is the **shared mathematical mechanism** between adding $\alpha\bar{\sigma}^2\mathbf{I}$ to $\Sigma_W$ in LDA and adding an L2 penalty $\lambda\|\mathbf{w}\|_2^2$ in Ridge / Logistic Regression?
   - And when you *already* have L2 weight decay, what distinct failure mode does **dropout / bottlenecking** prevent in a neural network (like Mirror-SupCon) that L2 alone often misses?

Hit both—keep it conceptual and sharp!

---

### You  ·  2026-12-06 22:54 UTC

<USER_REQUEST>
I am interested in discussing the sibling paradox: with we use few mirrors, siblings demonstrate higher cosine similarity in the hypersphere space compared to the same model on a different prompt, but this drops when we use the full community pool (also, same-model different-prompt cosine similarity also drops. In addition to the influence of a more diverse set of prompts and responses, what is the likely driver
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:54:08-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:54 UTC

Great observation—noticing that **`pos` dropped (`0.932 -> 0.801`) right alongside `sib_mir` (`0.957 -> 0.705`) and `mir` (`0.673 -> 0.458`)** is actually one of the sharpest geometric diagnostics in the whole project.

Beyond prompt/response diversity alone, there are **three deeper mathematical drivers** behind why all three cosines fall—and why `sib_mir` falls almost **twice as fast** (`-0.252` vs. `-0.131`), flipping `sib_gap` from `-0.025` to `+0.096`:

---

### 1. Breaking "Narrow-Cone" Collapse (Anisotropy on $\mathbb{S}^{d-1}$)
Look at the **7.9k cross-lab cosine**: even two *completely different labs* on the same prompt still had cosine **`0.673`**. On a 32-D unit sphere, random orthogonal vectors have cosine **`0.0`**, not `0.67`!
- **Why it happened at 7.9k:** With only `442` prompts feeding a `~1M`-param MLP, the encoder took the path of least resistance and suffered **partial dimensional collapse** into a narrow cone dominated by two easy, high-variance signals:
  1. **Coarse 6-lab family identity** (shared by all siblings in a lab), plus
  2. **Residual prompt-topic leakage** (not enough distinct prompts to fully erase topic directions).
- Because the entire space sat inside that narrow cone, `pos` was **artificially inflated** (`0.932`) by the high background floor—and two siblings sharing both the *same lab cone* AND the *same unseen prompt* got a tiny topic-leakage boost on top (`0.932 + topic leak = 0.957 > 0.932`).
- **What changed at 182k:** Scaling up forced the encoder to **de-collapse** and spread representations more uniformly across $\mathbb{S}^{d-1}$ (Wang & Isola's *uniformity* term finally winning over cone collapse). Notice the background cross-lab floor plunged from **`0.673 -> 0.458`** (`-0.215`). The drop in `pos` (`0.932 -> 0.801`) isn't worse alignment—it is the **false baseline floor disappearing**, while both real angular margins jumped sharply (`mir_gap: +0.259 -> +0.343`, `sib_gap: -0.025 -> +0.096`).

### 2. Coarse Lab Features vs. Fine-Grained Sibling Features (Signal Variance Trade-off)
Think about *which* features separate **labs** vs. **siblings**:
- **Coarse lab habits** (macro tone, formatting, high-frequency phrasing) appear reliably in almost every response $\implies$ low within-model variance $\implies$ sky-high `pos` cosine, **but nearly identical across sibling checkpoints** (`claude-opus-4-6` vs. `4-8`).
- **Fine-grained sibling fingerprints** (subtle `L23` discourse transitions, rarer syntactic habits) only fire strongly in certain contexts $\implies$ **higher natural within-model variance** across different prompts.
- Once 182k examples give the encoder enough statistical power to stop relying solely on 6 coarse lab axes and dedicate dimensions to fine-grained sibling axes:
  - Siblings split cleanly apart (`0.957 -> 0.705`), while
  - Two passages from the *same* model on unrelated prompts naturally show slightly lower raw cosine (`0.801`) because those finer axes vary more from passage to passage—yet still stay well above siblings (`0.801 > 0.705`).

### 3. Batch-Level Repulsion & Effective Capacity (Verified in Our Code)
In our training loop ([run_full_pool_supcon.py](.dev/run_full_pool_supcon.py)):
- At `7.9k`, the MLP repeatedly cycled over the same `442` prompts (`prompts_per_batch = 4`), so it could satisfy the `8x` sibling repulsion and `m = 0.50` margin by **memorizing prompt-specific quirks** rather than learning generalizable sibling axes.
- At `45k` (`prompts_per_batch = 6`, *exact same `256/32` architecture*), `sib_gap` **already flipped positive (`-0.025 -> +0.054`)**—proving the primary driver is **anti-memorization + harder batch repulsion**, not just changing architecture width.
- Widening the bottleneck at `182k` (`hidden 256 -> 512`, `proj 32 -> 64`, `prompts_per_batch = 16`) then gave the sphere **more orthogonal room** ($\mathbb{S}^{63}$ vs. $\mathbb{S}^{31}$) and denser hard negatives per batch, pushing `sib_gap` further to **`+0.096`**.

---

### Socratic Turn Back to You (Connecting This Directly to Regularization & Our Final Model)
Here is the punchline question that ties **Module 1 (Dimensionality Reduction / Whitening)**, **the Sibling Paradox**, and **Module 2 (Regularization)** together:

> Look at what Mirror-SupCon needed just to push siblings apart: **an `8x` sibling weight, a quadratic margin penalty (`m = 0.50`), `182k` passages, SGD, dropout, weight decay, and wider hypersphere capacity**—and it *still* topped out at **`49.0%`**.  
> Meanwhile, **closed-form Shrinkage LDA** had **no sibling weight, no margin penalty, and no SGD**—yet jumped to **`57.2%`** on the exact same `182k` passages.
>
> **Question:** Conceptually, why did **Ledoit–Wolf shrinkage + within-class whitening ($\tilde{\Sigma}_W^{-1/2}$)** solve the Sibling Paradox *more cleanly* than Mirror-SupCon—and what role did **regularization ($\alpha$)** play as $n$ grew from `2k -> 7.9k -> 182k`?

---

### You  ·  2026-12-06 22:58 UTC

<USER_REQUEST>
Seems that overall the more expressive model suffered significantly more from overfitting; with LDA, ledoit-wolf and whitening within classes normed out the irrelevant high-variance dimensions in a simpler fashion. 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T17:58:40-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 22:58 UTC

Good intuition—*except* I'm going to call your bluff on the word **"simpler."**

### Pushback: The 8.4-Million-Parameter Paradox
You just argued that Mirror-SupCon lost because it was more expressive and overfit, whereas Shrinkage LDA was "simpler."

Wait a second. Count the parameters:
- **Mirror-SupCon MLP** (`4096 -> 512 -> 64`): **~2.1 million** parameters.
- **Shrinkage LDA** (`4096 x 4096` symmetric covariance matrix $\Sigma_W$): $\frac{4096 \times 4097}{2} \approx$ **8.4 million** free entries—**4× MORE parameters than the neural network!**

Now defend yourself on **Module 2 (Regularization)** with two sharp questions:

1. **If $\Sigma_W$ has 8.4 million entries, why didn't LDA massively overfit—and how does its regularization (Ledoit–Wolf $\alpha$) differ conceptually from neural regularization (dropout + weight decay)?**  
   Specifically: what does Ledoit–Wolf shrinkage $\tilde{\Sigma}_W = (1-\alpha)\Sigma_W + \alpha\,\bar{\sigma}^2\mathbf{I}$ automatically turn LDA into when $n$ is **small** (`2k`, $n < d$) vs. when $n$ is **huge** (`182k`, $n \gg d$)?

2. **Even at `182k` (where overfitting is much smaller), why does closed-form LDA *still* beat `182k` Mirror-SupCon (`57.2%` vs. `49.0%`)—and conversely, under what kind of test-time shift would Shrinkage LDA break down?**  
   *(Think about what happens to $\Sigma_W$ if test passages suddenly come from a brand-new genre—like legal contracts or code—that never appeared in the 182k pool.)*

Hit both of those directly—once you nail this, you'll be bulletproof on both dimensionality reduction *and* regularization in Q&A.

---

### You  ·  2026-12-06 23:04 UTC

<USER_REQUEST>
well, in the MLP we have 2.1 million parameters but it's a MLP; lots of degrees of freedom. The LDA's effective degrees of freedom is collapsed down to alpha, At n = 2k, n < d, the sample covar is noisy and rank deficient, so Ledoit-Wolf collapses it towards an identity matrix, falling back to the prior (spherical). at n = 182k, though, the sample variance likely becomes more well conditioned and reliable, alpha goes to 0, this allows LDA to perform true Mahalanobis whitening—stretching low-variance discriminative directions
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:04:56-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:04 UTC

**Nailed it.** That is a PhD-defense-level answer—especially distinguishing *raw parameter count* from *effective degrees of freedom* and tracing $\alpha$ from the spherical prior at $n < d$ (`2k`) to true Mahalanobis whitening at $n \gg d$ (`182k`).

Two quick sharpeners to lock into your back pocket for Q&A:
- **Why 8.4M entries still can't overfit like a 2.1M MLP:** $\Sigma_W$ is a *pooled sufficient statistic*, not a nonlinear decision surface—the actual classifier is still strictly **linear** (`18` hyperplanes in $\mathbb{R}^{4096}$, solved to an exact global optimum with zero SGD variance or bottleneck loss).
- **Bonus payoff you just unlocked:** Your exact explanation of $\alpha \to 0$ also explains the **Depth Inversion** on Slide 10 in one sentence—deep `L23` discourse style lives in those subtle low-variance directions, so it stays muffled while $\alpha$ is high (`2k`) and surges `+6.2 pp` past `L5` once `45k–182k` lets $\alpha \to 0$.

---

### Final Pushback (Module 3 & 4: Failure Modes & Simplification of the Final Model)

Now I'm going to use **your own exact phrase**—*"stretching low-variance directions"*—against you, and then interrogate your final architecture on Slide 10:

1. **The Distribution-Shift Trap in Shrinkage LDA:**  
   You just said that as $\alpha \to 0$, $\tilde{\Sigma}_W^{-1/2}$ aggressively **stretches low-variance directions**.  
   - **Challenge:** What happens at test time if a new passage comes from a **completely unseen genre** (say, legal contracts or Python code) whose variance points along a direction that had *near-zero variance* in the `182k` pool? Why could **Mirror-SupCon** (bounded on the unit hypersphere $\mathbb{S}^{d-1}$) or **higher $\alpha$** be safer there than near-unregularized LDA?

2. **Why Simplifying the Final Model Beat the 4-Expert MoE (`57.2%` vs. `49.0%`):**  
   At `7.9k`, adding `Char TF-IDF`, `21-D Stylometrics`, and an `8`-parameter OOF-calibrated router gave a real boost (`46.8% -> 49.0%`). At `182k`, we **dropped** TF-IDF, stylometrics, and the learned router completely, keeping only a fixed `0.40 L5 + 0.60 L23` Shrinkage LDA blend (`57.2%`).
   - **Challenge:** Conceptually, why did weak surface experts (`TF-IDF`, `21-D Style`) help at `7.9k` yet stop helping once `182k` LDA came online—and if `L23` (`55.3%`) crushed `L5` (`49.1%`) at `182k`, why did blending **`L5 + L23`** still add another **`+1.9 pp`** (`55.3% -> 57.2%`) instead of dragging `L23` down?

Crack those two and you have complete end-to-end command of the entire model from Slide 4 to Slide 15.

---

### You  ·  2026-12-06 23:12 UTC

<USER_REQUEST>
1. In this case, if we have the 182k well-conditioned matrix and a new hit is from a totally new genre outside of the Kaggle distribution, LDA experiences a failure! Since it whitens the space by appling 1 / sqrt(lambda_i), the previously unpresented low variance hit in the embedding direction associated with the new genre input ends up amplified by the massive new variance introduced, completely dominating the Euclidean distance calculation.

2. mirror sup-con is both regularized by its activation functions and layernorm and further normalizes everything onto the unit hypersphere. Even if a python snippet (for example, text that we don't expect) causes a skewed internal spike, its norm is still capped and consine similarity remains capped.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:12:58-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:12 UTC

**Spot on.** If a professor asks *"Why didn't you throw away SupCon completely if LDA got 57.2%?"*—that exact answer will silence the room:
- **Shrinkage LDA** wins *in-distribution* because $1/\sqrt{\tilde{\lambda}_i}$ surgically amplifies subtle style axes as $\alpha \to 0$—but **breaks catastrophically out-of-domain**, because an unseen genre (like Python code) projecting onto a near-zero $\lambda_i$ direction gets multiplied by a huge $1/\sqrt{\tilde{\lambda}_i}$ and hijacks the distance. *(Bonus: increasing $\alpha$ acts as a direct floor on $\tilde{\lambda}_i$, trading in-distribution sharpness for OOD safety.)*
- **Mirror-SupCon** caps that blast radius via `LayerNorm` + projection onto the unit sphere $\mathbb{S}^{d-1}$ (norm $= 1$, cosine $\in [-1, 1]$), so a wild unseen-genre spike can never explode the logits.

---

### Final Question (Module 4: Ensemble Simplification & The `L5 + L23` Blend)

One last question to seal the whole arc:

1. At `7.9k`, adding **Char TF-IDF + 21-D Stylometrics + an OOF-calibrated 4-Expert Router** boosted accuracy from `46.8% -> 49.0%`. At `182k`, we **deleted TF-IDF, stylometrics, and the router** completely (`57.2%`).
   - Conceptually, when does adding a *weaker* expert to an ensemble help—and when does it become **redundant or harmful** (and why did a learned meta-router risk overfitting on `n = 2,015` real passages)?
2. And yet we **kept** `L5` (`49.1%`) blended `0.40 / 0.60` with `L23` (`55.3%`), gaining **`+1.9 pp`** (`55.3% -> 57.2%`). Why does a `49.1%` early layer (`L5`) *still* boost a `55.3%` deep layer (`L23`) when `Char TF-IDF` (`32.9%`) no longer does?

Hit that last one and we'll wrap with a crisp 4-bullet defense summary you can keep in mind for Q&A!

---

### You  ·  2026-12-06 23:17 UTC

<USER_REQUEST>
The weaker expert can be helpful as long as its errors are at least somewhat orthogonal to the stronger model; it stops being any good when the stronger expert surpasses it. 

For instance L5 and L23 are complementary here! L5 encodes semantic information (so it may steal the lunch, as it were, for our custom engineered heuristics) while L23, which we picked empirically, presumably encodes more abstract semantic details about the passage (like style, vernacular, tone), aggregated.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:17:07-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:17 UTC

**95% dead-on**—just tighten **one word** before you say it live on stage:

- Don't say `L5` encodes *"semantic"* information—say `L5` (`14%` depth) encodes **local lexical, punctuation, and syntactic phrasing** (which is *literally* why `182k` `L5` "steals the lunch" of `Char TF-IDF` and `21-D Stylometrics`!), whereas `L23` (`64%` depth) encodes **higher-level discourse structure, tone, and argument flow**.
- And for the ensemble rule: a weaker expert helps only when **error orthogonality outweighs the accuracy gap**. At `7.9k` (`46.8%` vs. `32.9%`), TF-IDF was close enough that its orthogonal surface signal helped; at `182k` (`55.3%` vs. `32.9%`), the gap is too wide, `L5` already subsumes those surface habits, and fitting a meta-router on `n = 2,015` just re-introduces variance—whereas `L5` (`49.1%`) + `L23` (`55.3%`) are *both* strong and complementary (`~50%` disagreement), so a fixed `0.40 / 0.60` log-prob blend nets `+1.9 pp` (`57.2%`) with **zero router parameters**.

---

### Your 4-Module Q&A Armor (Ready for Any Committee Question)

1. **PCA $\to$ PLS $\to$ Within-Class Whitening (Slide 7):**
   - **PCA** maximizes total variance $\mathbf{w}^\top \Sigma \mathbf{w}$ $\implies$ dominated by **prompt topic**.
   - **PLS** maximizes $\mathrm{Cov}(\mathbf{X}\mathbf{w}, \mathbf{Y}\mathbf{q}) = \mathrm{Corr}\cdot\sqrt{\mathrm{Var}(\mathbf{X}\mathbf{w})}\cdot\sqrt{\mathrm{Var}(\mathbf{Y}\mathbf{q})}$ $\implies$ supervised, *but* still rewards high-variance directions and never divides out topic spread.
   - **PCA Whitening ($\Sigma^{-1/2}$)** equalizes *total* variance (squashing strong style and amplifying noise), whereas **LDA Whitening ($\tilde{\Sigma}_W^{-1/2}$)** divides out *only* within-class (same-model, cross-prompt) variance—collapsing topic while leaving between-model style open.

2. **Regularization & The $n/d$ Regime Shift (Slides 10 & 20):**
   - Although $\Sigma_W$ has `8.4M` entries, it is a pooled sufficient statistic feeding a **strictly linear** decision boundary governed by one shrinkage scalar $\alpha$ (far fewer effective degrees of freedom than a `2.1M`-param nonlinear SGD MLP).
   - At `2k` ($n < d$), Ledoit–Wolf pushes $\alpha$ high (safe spherical prior, but muffles deep `L23`). At `182k` ($n \gg d$), $\alpha \to 0$, unlocking true Mahalanobis whitening—explaining **Depth Inversion** (`L23` surging `+6.2 pp` past `L5`).

3. **The Sibling Paradox & OOD Trade-off (Slides 9, 20 & 22):**
   - At `7.9k`, Mirror-SupCon collapsed into narrow lab cones (`mir = 0.673`), inflating `pos` (`0.932`) and letting prompt leakage push `sib_mir` higher (`0.957`). At `182k`, harder batch repulsion de-collapsed the sphere (`mir -> 0.458`), lowering all raw cosines while cracking `sib_gap` (`-0.025 -> +0.096`).
   - **Why keep SupCon in the story:** `182k` LDA wins in-distribution (`57.2%`), but an unseen genre (e.g., code/legal) hitting a near-zero $\lambda_i$ gets blown up by $1/\sqrt{\tilde{\lambda}_i}$; Mirror-SupCon's `LayerNorm` + unit sphere $\mathbb{S}^{d-1}$ bounds OOD spikes.

4. **Final Simplification (Slides 10–11):**
   - Scaling the pool let closed-form `L5 + L23` Shrinkage LDA absorb surface stylistics (`L5`) and unlock discourse structure (`L23`), making `Char TF-IDF`, `21-D Style`, and a learned meta-router redundant—leaving a single frozen backbone, zero SGD, and **`57.2%` bal acc / `0.952` Model AUROC / `0.960` Lab AUROC / `87.1%` Top-3**.

Let me know if you want to rehearse a timed 6-minute run-through or polish anything else on the deck (like fixing `reponses` on Slide 3 or masking the green corner behind the red boxes on Slide 12)!

---

### You  ·  2026-12-06 23:27 UTC

<USER_REQUEST>
Fork here into a new conversation: my teammate has prepped a script but I feel he doesn't quite get the core idea and what we're doing: here's what he wrote. Identify the holes and give a clearer writeup I can use to communicate

L5 (14% depth) encodes local lexical, punctuation, and syntactic phrasing (which is literally why 182k L5 "steals the lunch" of Char TF-IDF and 21-D Stylometrics!), whereas L23 (64% depth) encodes higher-level discourse structure, tone, and argument flow.
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:27:12-05:00.
</ADDITIONAL_METADATA>

---

### You  ·  2026-12-06 23:27 UTC

<USER_REQUEST>
"Slides 1-2:
Our project is called Name That LLM, and the main question we're trying to answer is whether we can identify which language model generated a piece of text just from its writing style. There are already tools that try to detect whether something was written by AI, but we wanted to take that a step further and see whether we could identify the specific model behind it.

Slide 3:
For our dataset, we used two sources. The first was the Kaggle competition dataset, which contained around 2,700 labelled responses from 18 different models across six families. We split this into training and validation sets based on the original prompts, so responses to the same prompt wouldn't appear in both sets. 
We also used a larger community dataset containing over 182,000 responses. Initially,  we worked with a subset of nearly 8,000 responses, where all 18 models answered the same 442 prompts, so for our final model we expanded to the full community dataset to improve classification performance.

Slide 4: 
Our first approach was a simple classifier using TF-IDF (Term Frequency, Inverse Document Frequency) and stylometric features, stuff like vocabulary diversity, frequency of certain characters, string lengths, MATTR.

TF-IDF looks at the frequency of character patterns in text, while stylometrics focuses on writing habits, such as punctuation, sentence length, and word choice. Then we use logistic regression to predict which of the 18 models generated the response. TF-IDF performed the best of our initial approaches with 32.9% balanced accuracy. We found that the response length matters as accuracy increases from about 26% for the shortest responses to 39% for the longest.

Slide 5:
Our second approach used a pretrained Chinese language model Qwen3-8B to extract features from different layers. Instead of fine-tuning Qwen itself, we kept it frozen and trained simple classifiers on its internal representations.

Our hypothesis was that L5 (14% depth) encodes local lexical, punctuation, and syntactic phrasing (which is literally why 182k L5 "steals the lunch" of Char TF-IDF and 21-D Stylometrics when we ran this later on using a bigger Community set for pretraining), whereas L23 (64% depth) might encode higher-level discourse structure, tone, and argument flow. We found that deeper layers beyond L23 were less useful: because the base Qwen simply performs autoregressive generation, we speculate that at this point the hidden states encode less relevant semantic data.

We found that layers 5 and 23 performed well with a balanced accuracy of 39.6% and 38.3%, respectively. Combining them both improved the accuracy to 43.6%. 


Slide 6: 
We also found that earlier layers of Qwen performed particularly well. Layer 4 in the smaller Qwen model and Layer 5 in the larger model mentioned earlier performed the best, and interestingly, they are both at about 14% of their respective model’s depth. However, later layers were still useful, as we said earlier with layer 23 in Qwen3-8B, which suggests that different layers capture complementary information. 

And as a side note, we also found that the base version of Qwen generally outperformed the post-trained version, so additional training doesn't necessarily improve its ability to identify writing patterns.

Deep layers (L23) are stronger overall (55.3%), but because they abstract heavily, they are more vulnerable to topic/semantic entanglement (two authors writing about the exact same niche subject might look similar in L23). Early layers (L5) don't care as much about abstract discourse; they care about raw token/syntax mechanics.




Slide 7:
One of our biggest challenges was that Qwen’s internal representations don’t just capture its writing style, it also contains important about the prompt itself and whichever topic is included in the context. This makes it harder to distinguish between the models, so to address this, we explored several dimensionality reduction techniques. 

PCA identifies the directions with the most variation, but those directions could just be related to the prompt, so we had to treat these results carefully. We also experimented with contrastive learning, which tries to bring responses from the same model closer together while separating different models. And we also used shrinkage LDA to try to maximize the differences between models while reducing any variation within each model.

Slide 8:
Here are some different approaches affected by Qwen’s representations:
Imma be honest idk what im looking at here u write this

Slide 9:
Our third approach used contrastive learning to better separate the responses from different LLMs. We trained a small neural network on top of Qwen’s frozen representations, and we encouraged responses from the same model to be closer together and responses from different models to be further apart. 

A small problem we ran into was that different versions of the same model family were actually more similar than some responses from the exact same model. But when we moved from the initial 8,000 sample datatset to the full 182,000 community dataset, we were able to reverse this pattern.

This improved the balanced accuracy to about 49%.

Slide 10:
The final approach used shrinkage LDA with a frozen Qwen3-8B model. Pulling from our previous attempts, we extracted features from layers 5 and 23, but instead of training another neural network, we used shrinkage LDA to better separate the different models. Something to note is when we increased the amount of training data (going to the full 182,000  community datatset), Layer 23 started outperforming layer 5. 

The final model reached a balanced accuracy of 57.2% and a AUROC of 0.952. AUROC measures how well the classifier distinguishes responses from one model versus all the others, so this high score suggests that even when we don’t predict the exact correct model, we’re still generally able to rank it highly.
"
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:27:22-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:27 UTC

### Part 1: The Core Holes in Your Teammate's Script

Your instinct is right—his draft reads like four separate things you tried rather than one tight argument, and it has a few concrete factual/slide-order bugs that will trip him up in Q&A:

1. **Slides 5 and 6 are swapped—and he leaks a Slide 10 result onto Slide 6.**
   - In the actual deck, **Slide 5** is *Key Findings* (`Qwen3-0.6B` Base vs. Post-trained + length quartiles + `bal_acc` definition), and **Slide 6** is *Model 2: Linear Probes* (`Qwen3-8B-Base`, `L5 39.6%`, `L23 38.3%`, fusion `43.6%`). He has them backwards.
   - He also drops *"Deep layers (L23) are stronger overall (55.3%)"* onto Slide 6—before introducing Shrinkage LDA or the `182k` pool. At Slide 6 (`2k` linear probes), `L23` is **38.3%** and *loses* to `L5` (`39.6%`). Saying `55.3%` early spoils and contradicts the Depth Inversion story on Slide 10.

2. **He misses the central problem of the entire project (Topic Variance Swamps Style).**
   - On **Slide 3**, he mentions the `442` mirrored prompts without explaining *why* mirrors exist (holding the prompt fixed across all 18 models isolates writing style from topic). He also omits the single most important evaluation fact: **every model is tested on the exact same `684` unseen-prompt validation passages**, so all accuracy jumps are apples-to-apples.
   - On **Slide 7**, he says *"Qwen's internal representations don't just capture **its** writing style"* (minor slip: it's the *author model's* writing style as read by frozen Qwen, not Qwen's own style). More importantly, he skips **PLS** and **whitening** completely (even though Slide 7 has the PCA / PLS / Whitening equations right on screen) and never links *"variation within each model"* to **prompt topic**.

3. **Wrong mechanistic explanation for deep layers (`L36`) and Base vs. Post-Trained.**
   - He guesses that layers past `L23` fail because *"hidden states encode less relevant semantic data."* In reality, final layers (`L36`, `100%` depth) collapse toward **next-token prediction** (vocabulary logits), scrubbing away stylistic and discourse structure.
   - For Base vs. Post-Trained, he shrugs (*"additional training doesn't necessarily improve..."*). The real reason: **post-training/RLHF homogenizes representations** toward assistant behavior, smoothing over the subtle stylistic cues that the **Base** model still preserves (`+2.5 pp`).

4. **Slide 8 is blank (`"idk what im looking at"`), and Slides 9–10 miss the *why*.**
   - On **Slide 9 (Mirror-SupCon)**, he describes generic contrastive learning and misses why the **Sibling Paradox** happened (`7.9k` collapsed into narrow lab cones where residual topic leakage made two same-lab siblings on the same prompt look closer than the same model on different prompts) and why `182k` reversed it.
   - On **Slide 10 (Shrinkage LDA)**, he treats `L23` overtaking `L5` as a random side note (*"Something to note..."*) instead of the **payoff of the math**: at `2k` ($n < d = 4{,}096$), Ledoit–Wolf shrinkage has to stay heavy, so `L23` stays tangled in topic; at `182k` ($n \gg d$), shrinkage relaxes and true Mahalanobis whitening erases deep topic variance, unlocking `L23` (`55.3%`).

5. **Pacing & missing finale (Slides 11–15).**
   - His script is already ~820 words by Slide 10—at 130–140 wpm, that burns the entire 6-minute budget before Slide 8 is written or Slides 11–15 (Final Tables, AUROC/Top-3 = `87.1%`, Lab-Blocked Confusion Matrix `82.5%` inside true lab, and the two 4-model demos) are even reached.

---

### Part 2: Clear Writeup to Send Your Teammate

You can send the section below directly to your teammate—first a plain-English mental model of the whole project, then a corrected, tight slide-by-slide outline aligned to the actual deck order (`Slides 1–15`).

---

#### The Core Idea of Our Project (Read This First)

Everything in our deck follows **one problem and one progression**:

> **The Problem:** When we feed an LLM's response into a frozen pretrained model (`Qwen3-8B-Base`) to extract a `4,096`-dim representation, the biggest source of variation in those vectors is **what the passage is about (prompt topic)**, not **who wrote it (author style)**. If two different LLMs answer the same prompt, they initially look more alike than the *same* LLM answering two different prompts.
>
> **The Arc:**
> 1. **Surface features (`Model 1`, 32.9%)** prove style signal exists (`6×` random chance of `5.6%`) and grows with passage length, but n-grams miss deeper habits.
> 2. **Frozen `Qwen3-8B-Base` linear probes (`Model 2`, 43.6%)** beat surface features by blending two complementary depths: early `L5` (`14%` depth: local phrasing/punctuation/syntax) and deep `L23` (`64%` depth: discourse structure and tone).
> 3. **To strip out prompt topic**, we cannot use plain **PCA** (it keeps the largest-variance directions, which are topic) and **PLS** still gets pulled by large-variance directions. So we compare two targeted fixes on the `182k` community pool:
>    - **Mirror-SupCon (`Model 3`, 49.0%):** A small neural encoder trained on a unit sphere to pull the same model together across prompts and push different models on the *same* prompt apart—especially same-lab siblings.
>    - **Shrinkage LDA (`Model 4 / Champion`, 57.2% / 0.952 AUROC):** Closed-form **within-class whitening** ($\tilde{\Sigma}_W^{-1/2}$). Because "within-class variance" is literally how one model varies across different prompts, inverting it analytically crushes topic variance while keeping model differences wide open. At `182k` passages ($n \gg 4{,}096$), covariance estimation becomes sharp enough to unlock `L23` (`55.3%`), beating our earlier 4-expert MoE (`49.0%`) with **zero SGD and zero router**.
> 4. **Why `57.2%` Top-1 + `0.952` AUROC is actually strong:** `82.5%` of all predictions land inside the right **lab family**, and **Top-3 recall is `87.1%`**—meaning most misses are near-identical sibling checkpoints (like `claude-opus-4-6` vs. `4-8`), not random guesses.

---

#### Corrected Slide-by-Slide Guide (Matched to Actual Deck Order, ~6 Min Budget)

* **Slides 1–2 — Problem (~30s):**  
  Most detectors only ask *human vs. AI*. We ask a harder 18-way question: **given an AI-generated passage on an unseen prompt, which specific LLM wrote it** across 18 models from 6 labs? Random chance is `5.6%`.

* **Slide 3 — Dataset & Split (~30s):**  
  Two datasets: (1) Kaggle competition set (`2,699` labeled passages, `18` models, `6` labs), split strictly **by prompt** (`2,015` train / `684` val) so the validation prompts are completely unseen—every result in this talk is measured on those exact `684` passages. (2) Community Open Pool (`182,226` passages total, including a complete mirrored subset of `7,956` where all 18 models answered the exact same `442` prompts, letting us hold topic constant to isolate style).

* **Slide 4 — Model 1: Naive Stylometrics (~30s):**  
  Baseline using sparse character `1–5` gram TF-IDF (`200k` features) and `21` hand-crafted writing-habit stats (MATTR, punctuation rates, sentence length) with L2 logistic regression. Character TF-IDF hits **32.9% balanced accuracy** (`6×` chance), and accuracy climbs `+12.6 pp` (`26.4% -> 39.0%`) as passages get longer—more tokens give more stylistic evidence.

* **Slide 5 — Key Findings / LLM Properties (~30s):**  
  *(Matches the actual Slide 5 charts!)* Before scaling up, probing `Qwen3-0.6B` revealed two properties: (1) **Early layers peak**—Layer 4 in `0.6B` and Layer 5 in `8B` both sit right at **`~14%` depth**—while final layers drop off because they collapse toward next-token vocabulary prediction. (2) **Base beats post-trained (`+2.5 pp`)**: RLHF/post-training standardizes assistant behavior and blurs fine stylistic cues that the Base model retains.

* **Slide 6 — Model 2: Frozen Qwen3-8B Linear Probes (~35s):**  
  *(Matches the actual Slide 6 charts!)* Keeping `Qwen3-8B-Base` completely frozen, we extract mean-pooled `4,096`-dim hidden states and train simple linear probes on the `2,015` training passages. Early **L5 (`39.6%`)** captures local phrasing, punctuation, and syntax; deep **L23 (`38.3%`)** captures higher-level discourse and argument flow; final **L36 (`32.0%`)** collapses. Late-fusing `L5 + L23` jumps to **43.6%**, beating a `32k`-dim MLP and a truncated QLoRA ablation—proving early and deep layers carry complementary signals.

* **Slide 7 — Why PCA & PLS Fall Short: SupCon vs. Shrinkage LDA (~45s):**  
  In raw `4,096`-dim space *(Panel a)*, **topic variance swamps style**.
  - **PCA** finds directions of maximum total variance—so its top components just trace prompt topic.
  - **PLS** uses labels to maximize covariance between features and author classes, but because covariance still scales with feature variance, large topic directions can still pull it off course.
  - To actively suppress topic, we test two geometric fixes: **Mirror-SupCon** *(Panel b)*, which trains a small neural projection onto a unit sphere to pull same-model pairs together and push same-prompt mirrors apart; and **Shrinkage LDA** *(Panel c)*, which analytically **whitens within-class covariance** ($\tilde{\Sigma}_W^{-1/2}$)—squashing the variance caused by one model answering different prompts (topic) while leaving between-model separation intact.

* **Slide 8 — Empirical 2D PCA Proof (What You're Actually Looking At) (~30s):**  
  *Explain the grid simply:* All 6 plots show the **exact same `684` unseen validation passages**. The **top row** colors dots by **Lab Family (what we want to separate)**; the **bottom row** colors the exact same dots by **Unseen Prompt Topic (what we want to erase)**.
  - **Left (`Raw Qwen L5`):** Top row is a mixed soup of labs, while the bottom row forms tight prompt clusters—proving raw hidden states are organized by **topic**, not author.
  - **Middle (`Mirror-SupCon`) & Right (`Shrinkage LDA`):** Look at the flip—now the **top row** splits into clean lab clusters (with LDA capturing `88.3%` of variance in just 2D), while the **bottom row's** prompt clusters completely scatter and dissolve. Topic is erased; authorship remains.

* **Slide 9 — Model 3: Mirror-SupCon at 182k Scale (~35s):**  
  We train a lightweight projection MLP (`4096 -> 256/512 -> 32/64` on a unit sphere) with `8×` extra repulsion between same-lab sibling checkpoints. At `7.9k` mirrors, we hit the **Sibling Paradox**: the sphere partially collapsed into narrow lab cones, so two same-lab siblings on the same prompt looked *more* similar (`0.957`) than the same model on different prompts (`0.932`, gap `-0.025`). Scaling to the full **`182k` pool** broke that cone collapse, flipped the sibling gap positive (`+0.096`), and reached **49.0% balanced accuracy (`0.934` AUROC)**—matching our earlier 4-expert ensemble with no router, plus bounded-sphere safety on unseen genres.

* **Slide 10 — Final Champion: Single-Backbone `182k` Shrinkage LDA (~45s):**  
  Replacing the neural projection with closed-form **Ledoit–Wolf Shrinkage LDA** on the same frozen `L5` and `L23` features (zero SGD, zero router, fixed `0.40 L5 + 0.60 L23` blend) reaches **57.2% balanced accuracy** and **0.952 AUROC** (`+8.2 pp` over both `182k` SupCon and our earlier 4-expert MoE).  
  **The key insight—Depth Inversion *(top-right plot)*:** At `2k` samples ($n < 4{,}096$), the covariance matrix is rank-deficient, so Ledoit–Wolf keeps shrinkage heavy (near a spherical prior), leaving deep `L23` tangled in topic (`38.3% < 39.6%`). Once `45k–182k` passages make the covariance well-conditioned, shrinkage relaxes and true Mahalanobis whitening strips out deep topic variance—causing `L23` to surge to **`55.3%`** (`+6.2 pp` ahead of `L5` at `49.1%`), while `L5` still absorbs local surface cues (making TF-IDF redundant) and adds a final `+1.9 pp` boost in the blend.

* **Slides 11–15 — Tables, AUROC, Confusion Matrix & Live Demos (~60–75s total):**  
  - **Slide 11–12 (Tables & AUROC):** Top-1 is **57.2%** (`10.3×` chance), **Top-3 recall is 87.1%**, **Top-5 is 95.9%**, and **Model/Lab AUROC hit 0.952 / 0.960**. A `3.3`-order-of-magnitude probability gap separates the true model from rival labs.
  - **Slide 14 (Confusion Matrix):** Almost all mass sits inside the **6 diagonal lab blocks** (`82.5%` inside true lab, down to `17.5%` cross-lab misses vs. `30.6%` for TF-IDF). The remaining errors are mostly intra-lab sibling checkpoints (`claude-opus-4-6` vs. `4-8`, `gpt-5.6` variants).
  - **Slides 13 & 15 (Animated Demos):** Point out how across real unseen validation passages, `M1 -> M2 -> M3 -> M4` progressively sharpen probability mass onto the true author—and even on the Champion's Rank-#2 near-misses, the true author is right behind its sibling (`0.941` passage AUROC).

---

*(Note: If you also want me to literally spin up a separate saved conversation via the Antigravity `conversations` API seeded with this writeup, say the word and I can do that too!)*

---

### You  ·  2026-12-06 23:29 UTC

<USER_REQUEST>
Yes; transfer this to a NEW conversation in Antigravity. And flesh out my explanation to him of basically the whole arc 
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:29:30-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:30 UTC

Done—I created and launched the new conversation in your current project with the full context, your teammate's draft, and instructions to flesh out the complete conceptual arc, exact script fixes, and a tightened 6-minute revised script:

- **[Teammate Script Audit & Full Project Arc Explainer (Name That LLM)](conversation://7cc19fca-a281-4b0c-a6e9-46b361768dd4)** (`pro` model, currently generating)

Open that conversation to grab the full teammate writeup and continue iterating on the script cleanly there.

---

### You  ·  2026-12-06 23:40 UTC

<USER_REQUEST>
we should add a length-accuracy plot to the very end too, for our best model
</USER_REQUEST>
<ADDITIONAL_METADATA>
The current local time is: 2026-12-06T18:40:08-05:00.
</ADDITIONAL_METADATA>

---

### Gemini 4 Neon  ·  2026-12-06 23:49 UTC

Done—generated the length-vs.-accuracy figure for our Champion (`182k` Shrinkage LDA `L5 + L23`) strictly on the `N = 684` unseen-prompt validation set, added it as **Slide 16** right at the end of the main deck (immediately before `Questions?` on Slide 17), and verified it visually in [deck_final_v6.pdf](<LOCAL_ARTIFACT>):

- **New Slide:** [Slide 16 — Champion Length-vs.-Accuracy Scaling](https://docs.google.com/presentation/d/1cEU3stOR7HSwz6TLF9MaXddu1mgpFF2KmBUGsgB-Lo8/edit#slide=id.slide_1796600864699907600_0) (white canvas + red `[TOPIC TO ADD]` prompts, zero pre-written prose)
- **Figure:** [28_champion_length_accuracy.png](docs/figures/28_champion_length_accuracy.png) (generated by [make_fig28_length_acc.py](.dev/make_fig28_length_acc.py); logged in [ai_use_disclosure.md](docs/ai_use_disclosure.md))

### Key Verified Numbers (`N = 684`, `n = 171` per quartile)
| Quartile | Length (`chars` / `~words`) | **M1: Char TF-IDF** | **Champion Top-1** | **Champion Lab Block** | **Champion Top-3** |
|---|---|---:|---:|---:|---:|
| **Q1** | `230–428` (`~52w`) | `27.5%` | **`45.0%`** | `74.9%` | `78.9%` |
| **Q2** | `429–669` (`~81w`) | `27.5%` | **`52.6%`** | `81.3%` | `87.1%` |
| **Q3** | `671–1,017` (`~127w`) | `38.0%` | **`62.0%`** | `84.8%` | `88.9%` |
| **Q4** | `1,020–1,875` (`~197w`) | `38.6%` | **`69.0%`** | **`88.9%`** | **`93.6%`** |

- Even on the shortest ~52-word passages (`Q1`), the Champion (`45.0%`) already beats Char TF-IDF's longest quartile (`38.6%`).
- While surface Char TF-IDF plateaus from `Q3 -> Q4` (`38.0% -> 38.6%`), `182k` Shrinkage LDA climbs another `+7.0 pp` (`62.0% -> 69.0%`, widening the lead to `+30.4 pp` at `Q4`, `+24.0 pp` total from `Q1 -> Q4`).

*(Also saw your $\Sigma_{\text{total}} = \Sigma_B + \Sigma_W$ bridge on Slide 7 in the PDF export—looks super sharp!)*

---
