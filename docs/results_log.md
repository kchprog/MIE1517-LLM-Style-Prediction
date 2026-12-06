# Experiment Results Log (`name-that-llm`)

Running log of real-data benchmark performance on the Kaggle `name-that-llm` dataset ($N = 2{,}699$ passages, $18$ model classes across $6$ labs, chance balanced accuracy $= 1/18 = 0.0556$, chance Macro OvR AUROC $= 0.5000$). All splits group strictly by `prompt_id` so validation passages come from unseen prompts.

---

## 1. Summary Table (Real `train.csv`, $N = 2{,}699$)

| Experiment | Commit / Source | Split & Token Budget | Accuracy | Balanced Acc | Lab Bal Acc | Macro OvR AUROC | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Char TF-IDF (1–5, 200k) + LogReg (`C=4`)** | `72d5d5d` (Cell 7–8) | 5-fold `GroupKFold`, full text | 0.3298 | **0.3297** ($\pm 0.0238$) | **0.5504** | *TBD* | Train bal acc = 1.000; ~35s/fold |
| **Char TF-IDF (1–5, 3k) + LogReg (`C=4`)** | `72d5d5d` (Cell 11) | Fold 0 only (`GroupKFold`), full text | 0.2833 | 0.2833 | — | *TBD* | Capped at `max_features=3000` |
| **Char TF-IDF (1–5, 3k) + MLP `(64,)`** | `72d5d5d` (Cell 10) | Fold 0 only (`GroupKFold`), full text | 0.3093 | 0.3093 | — | *TBD* | 100 iters (`ConvergenceWarning`), 26.3s |
| **`Qwen3-0.6B-Base` Linear Probe — Layer 4** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.3465 | **0.3465** | — | *TBD* | Best overall so far despite 128-tok cap |
| **`Qwen3-0.6B` (Post-trained) — Layer 4** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.3216 | 0.3216 | — | *TBD* | 2.49 pp below Base at Layer 4 |
| **`Qwen3-0.6B` Difference (`Inst - Base`) — Layer 4** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2807 | 0.2807 | — | *TBD* | ~5× chance from pure post-training shift |
| **`Qwen3-0.6B-Base` Linear Probe — Layer 14** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2968 | 0.2968 | — | *TBD* | Mid-depth drop vs. Layer 4 |
| **`Qwen3-0.6B` (Post-trained) — Layer 14** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2851 | 0.2851 | — | *TBD* | — |
| **`Qwen3-0.6B` Difference (`Inst - Base`) — Layer 14** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2398 | 0.2398 | — | *TBD* | — |
| **`Qwen3-0.6B-Base` Linear Probe — Layer 28** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2602 | 0.2602 | — | *TBD* | Final block before `lm_head` |
| **`Qwen3-0.6B` (Post-trained) — Layer 28** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2617 | 0.2617 | — | *TBD* | Matches Base at final block |
| **`Qwen3-0.6B` Difference (`Inst - Base`) — Layer 28** | `9bcb9b7` (Cell 29) | 75/25 `GroupShuffleSplit` (`seed=42`), `MAX_TOKENS=128` | 0.2398 | 0.2398 | — | *TBD* | — |

> **Comparability Note for Writeup:** The TF-IDF baseline (`72d5d5d`) is scored on 5-fold `GroupKFold` over full-length passages, whereas the initial `Qwen3-0.6B` Base-vs-Instruct sweep (`9bcb9b7`) used a single 75/25 `GroupShuffleSplit(random_state=42)` truncated to `MAX_TOKENS = 128`. Before reporting final head-to-head tables, re-run on identical 5-fold `GroupKFold` splits and matched `MAX_LEN = 512`.

---

## 2. Diagnostic Breakdowns (From Real `72d5d5d` OOF Run)

### Accuracy vs. Passage Length (Char TF-IDF 5-Fold OOF)
| Length Quartile (chars) | Samples | Avg Length | Accuracy |
| :--- | :---: | :---: | :---: |
| `(230, 429]` | 678 | 346.1 | 0.264 |
| `(429, 670]` | 673 | 540.0 | 0.305 |
| `(670, 1027]` | 673 | 836.9 | 0.361 |
| `(1027, 1900]` | 675 | 1299.6 | 0.390 |

Accuracy climbs monotonically by **+12.6 percentage points** from the shortest to the longest quartile. Truncating passages at `MAX_TOKENS = 128` (~500–600 chars) discards the upper half of the length distribution where attribution signal is strongest.

### Per-Class F1 Highlights & Error Structure (Char TF-IDF 5-Fold OOF)
- **Easiest models to separate:** `gemini-3.1-pro-preview` (F1 `0.641`), `claude-opus-5` (`0.483`), `claude-opus-4-6` (`0.469`), `gpt-6-astra` (`0.444`).
- **Hardest models to separate:** `claude-fable-5` (F1 `0.142`), `glm-5.3` (`0.165`), `gpt-5.6-sol` (`0.179`), `glm-5.3-flash` (`0.203`).
- **Dominant error mode is intra-lab confusion:** Top off-diagonal confusions are almost entirely sibling checkpoints within the same family (`gemini-3.8-flash <-> 3.7-flash <-> 3.6-flash` account for >160 errors; `gpt-5.6-sol <-> luna <-> terra`; `glm-5.3 <-> glm-5.3-flash`), explaining why 6-way Lab balanced accuracy (`0.5504`) exceeds 18-way model balanced accuracy (`0.3297`) by +22.1 points.

---

## 3. Key Takeaways from `Qwen3-0.6B` Base vs. Post-Trained (`9bcb9b7`)

1. **Early layers outperform deep layers on mean-pooled linear probes:** Layer 4 (`0.3465` Base / `0.3216` Post-trained) beats Layer 14 (`0.2968` / `0.2851`) and Layer 28 (`0.2602` / `0.2617`) monotonically. Early blocks preserve lexical, formatting, and local syntactic geometry before deep blocks normalize passages toward generic next-token semantic targets.
2. **Base beats Post-trained at early and middle depth:** At Layer 4, `Qwen3-0.6B-Base` outperforms `Qwen3-0.6B` by +2.49 pp (`0.3465` vs. `0.3216`) and beats 5-fold full-text Char TF-IDF (`0.3297`) despite seeing only the first 128 tokens.
3. **Post-training residual shift (`Inst - Base`) carries substantial standalone signal:** Even after subtracting out the Base representation, raw difference vectors achieve `0.2807` at Layer 4 and `0.2398` at Layers 14 and 28 (~4.3×–5.0× chance).

---

## 4. Procedural Changelog & Working Notes for Writeup

### Procedural Decisions Log
1. **Baseline & Split Hygiene (`72d5d5d`):** Established 5-fold `GroupKFold(groups=prompt_id)` Char TF-IDF (1–5) + LogReg (`0.3297` bal acc, `0.5504` lab bal acc) and length-quartile diagnostics (+12.6 pp from shortest to longest quartile).
2. **Base vs. Post-Trained Layer Discovery (`9bcb9b7`):** Tested `Qwen3-0.6B-Base`, `Qwen3-0.6B` (post-trained), and raw difference ($\delta_\ell = h^{\text{Inst}}_\ell - h^{\text{Base}}_\ell$) at Layers 4, 14, 28 (`MAX_TOKENS=128`, 75/25 `GroupShuffleSplit`). Early Layer 4 `Base` (`0.3465`) outperformed both post-trained (`0.3216`) and deep Layer 28 (`0.2602`).
3. **Scaling to Larger Backbone & Early-Layer Focus (`09a`–`09d`):**
   - Paused older 0.6B/Pool/LoRA/Scaling runs non-destructively (commented out top-level runs, kept all helpers).
   - Switched target extractor to `Qwen/Qwen3-8B-Base` (auto BF16 on L4/A100, 8-bit on T4, no `lm_head`, `use_cache=False`, forward hooks on 4 strided depths) with resumable Google Drive shard checkpointing (`SHARD_SIZE=500`, layer IDs in filename).
   - Shifted `DEPTH_FRACS` from `(0.25, 0.50, 0.75, 1.0)` to `(0.14, 0.35, 0.65, 1.0)` to explicitly capture the early ~14% local-structure peak (Layer 4/28, Layer 5/36) alongside mid-late semantic layers (~65%) for Mode B sentence-span discourse geometry (`sent_std`, `close_open`, 10 trajectory scalars) and block residual updates ($\Delta h^{(\ell)} = h^{(\ell)} - h^{(\ell-1)}$).
4. **Evaluation & Diagnostics Upgrade (`09c`–`09d`):**
   - Added **Macro One-vs-Rest (OvR) AUROC** and **marginalized Lab-family metrics** ($P(\text{lab}=g \mid x) = \sum_{m \in g} P(\text{model}=m \mid x)$) to separate sibling-checkpoint confusion from lab-level separation.
   - Switched temporary iteration from 5-fold CV to a single matched 75/25 `GroupShuffleSplit(random_state=42)` (5× faster, directly comparable to `9bcb9b7`) with per-epoch Train vs. Validation Loss and Balanced Accuracy curves (`plot_learning_curves`).
   - Added in-fold multiclass **PLS-DA** (`PLSRegression` on one-hot $Y$, capped at $\le C-1$) alongside end-to-end regularized `128 -> 32` `ProbeMLP` (`LayerNorm` + `Dropout(0.35)` + `AdamW(wd=3e-2)`).
5. **Startup Drive Caching & Visual Documentation (`01_config.py`, `09a`–`09d`, `10_mirror_supcon.py`, `docs/figures/`):**
   - Added automatic Google Drive startup caching in `01_config.py` (`FEAT_DIR`, `KAGGLEHUB_CACHE`, and configurable `HF_HOME` via `CACHE_HF_ON_DRIVE = True`) plus `load_or_extract_sharded()` in `09b`/`09d` so Colab restarts skip loading the 8B LLM entirely once shards exist on Drive.
   - Implemented Mirror-SupCon (`10_mirror_supcon.py`, prompt-grouped `4 x 18` batches, weighted mirror hard negatives, unit-sphere cosine vs. unnormalized Euclidean toggle) and saved four high-resolution architecture/probing diagrams in `docs/figures/` (documented in `docs/architecture_diagrams.md`).

### Working Notes
- **Community Open Pool (`ntl_open_pool.parquet`) has yielded limited dividends so far:** Jointly mixing ~18k community passages with ~2.1k real competition passages (~8:1 ratio) has not produced clear gains yet, likely due to prompt/generation-harness shift pulling decision boundaries toward pool quirks. Planned fix: test **two-stage warm-start** (brief pre-training of `ProbeMLP` on Open Pool, then low-LR fine-tuning strictly on the clean real `tr_idx` split).
- **Scikit-learn `MLPClassifier` gotcha:** Passing string/object class labels with `early_stopping=True` triggers `TypeError: ufunc 'isnan' not supported` inside `BaseMultilayerPerceptron`; integer-encoding with `LabelEncoder` resolves it cleanly.
- **Future Instruct-Model Direction (Method 3):** Rather than asking a post-trained Instruct model to summarize content (which acts like a paraphrasing attack and scrubs surface style), test **style-prompted last-token probing**—appending a style-analysis instruction suffix and reading $h^{(\ell)}_T$ at the final token (`:`) in a single forward pass with zero decoding.

---

## 5. Real `Qwen3-8B-Base` Runs (`FAST_DEBUG = True`: 20 Prompts = 360 Passages, `MAX_LEN = 256`)

> **Setup:** 75/25 prompt-grouped split (`270` train / `90` val passages across 18 classes = 5 val passages/class), `540` Community Pool passages (`30/label`), `Qwen/Qwen3-8B-Base` (`DEPTH_FRACS = (0.14, 0.35, 0.65, 1.0)`). **Total Colab wall-clock runtime:** ~10 min end-to-end (cold start: model load + 900 passages extracted + 8-config AdamW grid + Mirror-SupCon; subsequent restarts hit Drive shard cache in seconds).

| Experiment | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Train Bal Acc | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Matched Scratch `128->32` MLP** (`drop=0.35, wd=0.01, lr=1e-3`) | **0.2889** | 0.8318 | — | — | ~1.000 | Strong overfitting (train loss ~0.35 vs. val loss ~2.28) |
| **AdamW Pool$\to$Real Best Bal Acc** (`drop=0.35, wd=0.01, ft_lr=3e-4`) | 0.2444 | 0.8008 | 0.4600 | 0.8331 | 0.2778 | Peaked at `best_epoch=1`; lower val loss (~2.18) than scratch across all 25 epochs |
| **AdamW Pool$\to$Real Best AUROC** (`drop=0.50, wd=0.05, ft_lr=3e-4`) | 0.2333 | **0.8380** | **0.4800** | **0.8556** | 0.7185 | Best calibration/ranking & lab separation (`best_epoch=18`); much less memorization |
| **Mirror-SupCon (`cosine`, $\tau=0.1, w_m=2.0$) $\to$ 32-D Prototype** | 0.1778 | 0.8063 | 0.3667 | 0.8326 | — | Val style–topic gap = **`+0.319`** (`pos=0.778`, `mir=0.459`); evaluated at ep 40 (val loss bottomed at ep ~11) |
| **Mirror-SupCon $\to$ 128-D Intermediate Prototype ($h_{128}$)** | 0.1889 | 0.8178 | 0.3733 | **0.8551** | — | Confirmed SimCLR prediction: $h_{128}$ beat final 32-D $z$ on both Model & Lab AUROC |
| **Mirror-SupCon $\to$ 32-D Logistic Probe** | 0.2000 | 0.7903 | 0.4500 | 0.8364 | — | Beat cosine prototype on argmax (+2.2 pp model, +8.3 pp lab) |

### Key Diagnostic Takeaways from `FAST_DEBUG` Curves
1. **Pool pretraining + higher dropout (`0.50`) improved probability ranking & calibration:** Even though 90-sample argmax `bal_acc` is noisy (1 passage = 1.11 pp), `Pool -> Real` held strictly lower validation cross-entropy (~2.18 vs. ~2.28) than `Scratch` across all 25 epochs, and `drop=0.50, wd=0.05, ft_lr=3e-4` hit the top **OvR AUROC (`0.8380`)** and **Lab AUROC (`0.8556`)**.
2. **Mirror-SupCon overfit after Epoch ~11–12:** Val SupCon loss dropped sharply from `~7.8 -> ~4.55` by Epoch 11, then climbed back to `~5.20` by Epoch 40 while train loss kept falling to `3.4`. Adding `argmin(val_loss)` early-stop checkpointing is an immediate free win before scaling to the full 2,699 passages.
3. **Every geometric prediction held on real data:** Positive cross-prompt cosine (`0.778`) cleanly exceeded same-prompt mirror cosine (`0.459`, gap `+0.319`); intermediate `128-D` $h_{128}$ beat `32-D` $z$ on AUROC (`0.8178 / 0.8551`); and the 32-D Logistic Probe beat Cosine Prototype on argmax (`0.4500` vs `0.3667` lab).

### 5b. Local RTX 5070 Run — `lm_head` Stats, Mirror-SupCon Early-Stop, Stylometrics & Log-Prob Blends (`FAST_DEBUG = True`)

> **Setup:** Local NVIDIA GeForce RTX 5070 (12 GB, CUDA 12.8), `Qwen/Qwen3-8B-Base` (4-bit NF4), same 75/25 prompt-grouped split (`270` train / `90` val, `540` Community Pool, `MAX_LEN = 256`). **Wall-clock:** `156.3s` cold extraction + all 4 arms; `25.5s` on shard cache hit.

| Experiment | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`lm_head` logit stats only (12 dims, Linear)** | 0.0889 | 0.6077 | 0.2000 | 0.5842 | Weak standalone signal (12 global scalars too coarse alone) |
| **Linear probe — Layer 5 / 13 / 23 / 36** | **0.2889** / 0.2000 / 0.2778 / 0.2778 | **0.8434** / 0.7973 / 0.8400 / 0.7992 | 0.4167 / 0.4450 / **0.5400** / 0.4883 | **0.8593** / 0.8391 / 0.8587 / 0.8344 | Layer 5 leads model-level; Layer 23 leads lab argmax (`0.5400`) |
| **`128->32` MLP (best Layer 5)** | **0.3222** | 0.8499 | 0.4850 | **0.8889** | Highest single-model `lab_auroc` (`best_epoch=34`) |
| **Multi-depth + Discourse + `lm_head` (PLS-DA + MLP)** | 0.2889 | 0.8421 | 0.5117 | 0.8667 | `best_epoch=22`, `train=0.9222` |
| **Multi-depth + Discourse + `lm_head` (End-to-end MLP)** | 0.3111 | 0.8111 | 0.4083 | 0.8495 | `best_epoch=7`, `train=0.9481` |
| **AdamW Pool$\to$Real Best** (`drop=0.35, wd=0.01, ft_lr=3e-4`) | 0.2889 | **0.8608** | 0.4683 | 0.8629 | Beats Matched Scratch (`0.2667` / `0.8308`) by +3.00 pp AUROC (`pool_only=0.1889`) |
| **Mirror-SupCon (`argmin(val_loss)` ep 15, `val_loss=4.478`) $\to$ 32-D LogReg** | 0.2556 | 0.8265 | 0.4850 | 0.8502 | Val geometry gap = `+0.103` (`pos=0.905`, `mir=0.802`); beats old ep-40 checkpoint (+5.6 pp bal_acc, +3.6 pp AUROC) |
| **Stylometric 21-dim only (Linear)** | 0.1667 | 0.7596 | 0.3833 | 0.8264 | **21 features beat 200k-feature Char TF-IDF** on 270 train passages |
| **Full-text Char TF-IDF (200k, LogReg)** | 0.1556 | 0.7574 | 0.3600 | 0.7830 | **63.3% val prediction disagreement** with Qwen Linear (strong orthogonality) |
| **2-Way Log-Prob Blend (`0.5 Qwen-Lin + 0.5 TF-IDF`)** | 0.2889 | 0.8507 | 0.4233 | 0.8615 | +0.73 pp model AUROC over Qwen-Lin alone |
| **3-Way Log-Prob Blend (`0.45 Qwen-Lin + 0.45 TF-IDF + 0.10 Style`)** | **0.3222** | 0.8574 | 0.4150 | **0.8762** | **+3.33 pp bal_acc, +1.40 pp model AUROC, +1.69 pp lab AUROC** over Qwen-Lin alone |
| **3-Way Log-Prob Blend (`0.45 Qwen-MLP + 0.45 TF-IDF + 0.10 Style`)** | 0.2667 | 0.8346 | 0.3950 | 0.8733 | +3.92 pp model AUROC & +4.27 pp lab AUROC over Qwen-MLP (`drop=0.5`) alone |

- **Top 10 Stylometric Features (Train ANOVA $F$-stat):** `em_dash_rate=7.9`, `word_len_mean=4.3`, `quote_rate=3.2`, `colon_rate=3.0`, `semicolon_rate=2.2`, `sent_len_std=2.2`, `hyphen_rate=2.1`, `word_len_std=2.1`, `sent_len_skew=1.3`, `mattr_50=1.0` (`mattr_50` outperformed both raw `ttr` and `mattr_30`).

---

## 6. Full-Dataset Results (`FAST_DEBUG = False`, $N = 2{,}699$, `MAX_LEN = 512`)

> **Setup:** Local NVIDIA GeForce RTX 5070 (12 GB, CUDA 12.8), `Qwen/Qwen3-8B-Base` (4-bit NF4), 75/25 prompt-grouped split (`2,015` train / `684` val passages across 18 classes), `4,500` Community Open Pool passages (`250/label`), `MAX_LEN = 512`. **Wall-clock:** `1117.3s` (18.6 min) cold extraction of all `7,199` passages + all four arms; all 15 shards now cached locally under `.dev/run/features/qwen7b_cache/`.

| Experiment | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`lm_head` logit stats only (12 dims, Linear)** | 0.1272 | 0.6650 | 0.2561 | 0.6725 | `train=0.1633` (zero overfitting; weak standalone probability signal, >2× chance) |
| **Stylometric 21-dim only (Linear)** | 0.2383 | 0.7925 | 0.3943 | 0.8143 | 4.3× chance from 21 hand-crafted features (`em_dash F=70.9`) |
| **Full-text Char TF-IDF (200k, LogReg)** | 0.3289 | 0.8575 | 0.4511 | 0.8856 | **65.6% val prediction disagreement** with Qwen Linear |
| **Linear probe — Layer 5 / 13 / 23 / 36** | **0.3962** / 0.3392 / 0.3830 / 0.3202 | **0.8858** / 0.8451 / 0.8742 / 0.8478 | **0.6092** / 0.5511 / 0.5879 / 0.5375 | **0.9004** / 0.8618 / 0.8923 / 0.8852 | Bimodal depth curve: **Layer 5 (`~14%`) #1**, Layer 23 (`~65%`) #2, final Layer 36 weakest |
| **`128->32` MLP (best Layer 5, Scratch, `drop=0.35`)** | 0.4225 | 0.8993 | 0.6522 | 0.9224 | `best_epoch=27`, `train=0.9990` |
| **Multi-depth + Discourse + `lm_head` (PLS-DA + MLP)** | 0.3874 | 0.8911 | 0.5803 | 0.9127 | `best_epoch=28`, `train=0.9146` |
| **Multi-depth + Discourse + `lm_head` (End-to-end MLP)** | 0.3977 | 0.8953 | 0.6044 | 0.9180 | `best_epoch=13`, `train=0.9926` |
| **Mirror-SupCon (`argmin(val_loss)` ep 8, `val_loss=3.824`) $\to$ 32-D LogReg** | 0.3129 | 0.8864 | 0.5739 | 0.9151 | Val cosine gap = **`+0.301`** (`pos=0.904`, `mir=0.603`); 32-D probe beats 4,096-D Linear on `lab_auroc` (`0.9151` vs `0.9004`); 128-D proto `0.2939`/`0.8754`, 32-D proto `0.2924`/`0.8705` |
| **Community Pool Zero-Shot (`pool_only`, `drop=0.50`)** | 0.3406 | — | — | — | **Never saw a competition prompt**, yet beat full-text TF-IDF (`0.3289`) trained on real data |
| **AdamW Pool$\to$Real Best (`drop=0.35, wd=0.05, ft_lr=3e-4`)** | **0.4313** | **0.9168** | **0.6577** | 0.9382 | **Best overall model** (`best_epoch=11`); beats Matched Scratch (`0.4123` / `0.9009`) by +1.90 pp bal & +1.59 pp AUROC |
| **AdamW Pool$\to$Real (`drop=0.50, wd=0.05, ft_lr=3e-4`)** | 0.4196 | 0.9167 | 0.6215 | **0.9389** | Highest single-model `lab_auroc` (`best_epoch=20`, less memorization `train=0.8366`) |
| **2-Way Log-Prob (`0.5 Qwen-Lin + 0.5 TF-IDF`)** | 0.4079 | 0.8951 | 0.5818 | 0.9122 | +1.17 pp bal_acc, +0.93 pp AUROC over Qwen-Lin |
| **3-Way Log-Prob (`0.45 Qwen-Lin + 0.45 TF-IDF + 0.10 Style`)** | 0.4240 | 0.8978 | 0.5779 | 0.9157 | **+2.78 pp bal_acc, +1.20 pp AUROC, +1.53 pp lab AUROC** over Qwen-Lin |
| **3-Way Log-Prob (`0.45 Qwen-MLP + 0.45 TF-IDF + 0.10 Style`)** | 0.4225 | 0.9146 | 0.5603 | 0.9368 | +0.73 pp bal_acc, +0.72 pp AUROC, +0.53 pp lab AUROC over Qwen-MLP (`0.4152`/`0.9074`) |
| **2-Way Log-Prob (`0.65 Pool-MLP + 0.35 TF-IDF`)** | **0.4327** | 0.9208 | 0.6375 | 0.9409 | **Best 18-class `bal_acc`** (+0.14 pp bal, +0.40 pp AUROC over Pool-MLP alone) |
| **3-Way Log-Prob (`0.55 Pool-MLP + 0.35 TF-IDF + 0.10 Style`)** | 0.4254 | **0.9221** | 0.6182 | **0.9421** | **Best 18-class AUROC (`0.9221`) & 6-Lab AUROC (`0.9421`)**; slight argmax dip reflects uncalibrated log-prob temperature |
| **3-Way Log-Prob (`0.65 Pool-MLP + 0.25 TF-IDF + 0.10 Style`)** | 0.4240 | 0.9212 | 0.6397 | 0.9418 | Higher lab argmax than 0.55/0.35/0.10 while keeping >0.921 / >0.941 AUROC |
| **Stage 1 Sib-Mirror-SupCon (`7,956` complete-mirror pool, ep 5) $\to$ Frozen `h_256` Lin / MLP** | 0.2997 / 0.3070 | 0.8777 / 0.8830 | 0.5480 / 0.4932 | 0.9010 / 0.9050 | Val cosine: `pos=0.932`, `mirror=0.755` (`+0.177`), **`intra-lab sibling_mirror=0.952` (`-0.020`)** |
| **Stage 2b E2E Joint (`CE + 0.25 * Sib-Mirror-SupCon`, `ft_lr=3e-4`, ep 15)** | **0.4444** | 0.9094 | 0.6224 | 0.9314 | **Best standalone model (+1.31 pp over Pool-MLP `0.4313`, +11.55 pp over TF-IDF)**; `mirror_gap=+0.259`, `sib_gap=-0.025` |
| **2-Way Log-Prob (`0.65 Joint-SupCon + 0.35 TF-IDF`)** | **0.4488** | 0.9133 | 0.5842 | 0.9348 | **New all-time high 18-class `bal_acc` (`0.4488`, +12.0 pp over TF-IDF)** |
| **3-Way Log-Prob (`0.55 Joint-SupCon + 0.35 TF-IDF + 0.10 Style`)** | 0.4474 | 0.9145 | 0.5814 | 0.9362 | +0.12 pp model AUROC & +0.14 pp lab AUROC over 2-way while holding `0.4474` bal_acc |
| **Aggressive Sib-SupCon (`w_s=4, w_sm=8, m=0.50`) — L5 / L23** | 0.4254 / 0.4167 | 0.9085 / 0.9057 | 0.6059 / 0.6206 | 0.9296 / 0.9184 | Margin cut `sib_mir_cos` from `0.921 -> 0.795` (L5) & `0.821` (L23, `sib_gap=-0.009`); **L5 vs L23 disagreement = 50.3%** |
| **Early Concat `L5 + L23` (8,192-D, Aggressive Sib-SupCon)** | 0.4313 | 0.9108 | 0.6094 | 0.9277 | High-dim concat adds only +0.59 pp over L5 alone |
| **Late Fusion `0.60 L5 + 0.40 L23` (Log-Prob)** | **0.4518** | 0.9207 | 0.6200 | 0.9363 | **New all-time high `bal_acc` (`0.4518`) — beats Early Concat by +2.05 pp with zero extra params** |
| **Late Fusion `0.45 L5 + 0.25 L23 + 0.20 TF-IDF + 0.10 Style`** | **0.4518** | **0.9221** | 0.5814 | 0.9390 | Ties all-time high `bal_acc` (`0.4518`) & model AUROC (`0.9221`, **+12.3 pp over TF-IDF**) |
| **Naive Word TF-IDF (`1–2g`, LogReg)** | 0.2617 | 0.8218 | 0.4274 | 0.8505 | Matched `2,015/684` lexical baseline; Char TF-IDF beats it by +6.72 pp |
| **Late Fusion of 2 Basic Linear Probes (`0.6 L5 + 0.4 L23`)** | 0.4357 | 0.9011 | 0.6173 | 0.9160 | Zero neural heads / zero Pool — beats L5 Linear alone (`0.3977`) by +3.80 pp |
| **Late Fusion Linear (`0.45 L5 + 0.30 L23 + 0.25 Char-TFIDF`)** | 0.4444 | 0.9043 | 0.6121 | 0.9201 | Pure linear/TF-IDF ensemble (+18.27 pp over Naive Word TF-IDF) |
| **Truncated `L0..6` QLoRA (`r=8`, GradCache `mb=6`, `MAX_LEN=256`, 3 ep)** | 0.3041 | 0.8773 | 0.4568 | 0.8977 | 1.28M trainable params (`437.6s`, 9.93 GB VRAM); still climbing steeply (`0.164->0.250->0.304`), `mir_gap=+0.188`, `sib_gap=-0.016`; +TF-IDF blend `0.3377 / 0.8886` |

---

## 7. Branch `exp/learned-router-dimred` — Clean 4-Signal Core, Shrinkage LDA & OOF Learned Router (`N = 2,699`)

> **Setup:** Dropped excess engineered features (`sent_std`, `close_open`, `d_mean`, `geom`, `lm_stats`), keeping only the 4 clean signals (`Qwen L5`, `Qwen L23`, `Char TF-IDF`, `21-dim Stylometrics`). Dimensionality reduction fit strictly on `mirror_pool7956 + tr_idx`; routers fit strictly on leak-free 5-fold prompt-grouped OOF predictions on `tr_idx` and evaluated once on `va_idx` (`684` passages).

| Experiment (Branch `exp/learned-router-dimred`) | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Whitened PCA-256: L5 / L23 / Late Fusion (0.6/0.4)** | 0.3772 / 0.3611 / 0.4137 | 0.8991 / 0.8874 / 0.9069 | 0.4871 / 0.4971 / 0.4980 | 0.9197 / 0.9051 / 0.9255 | Unsupervised PCA discards low-variance intra-lab sibling directions (-3.8 pp vs Raw) |
| **Shrinkage LDA (`4096->18`): L5 / L23 alone** | 0.4459 / 0.4371 | 0.9020 / 0.9171 | 0.6559 / 0.6414 | 0.9141 / 0.9296 | Closed-form Ledoit-Wolf Mahalanobis projection analytically whitens topic variance |
| **Shrinkage LDA: Concat `L5+L23` (`36-D`)** | 0.4649 | 0.9231 | 0.6564 | 0.9380 | Compact 36-D concat beats all prior neural MLPs |
| **Shrinkage LDA: `L5+L23` Late Fusion (`0.6/0.4`)** | 0.4678 | 0.9270 | 0.6805 | 0.9397 | +1.60 pp bal_acc & +2.28 pp lab_bal over previous best with zero neural training |
| **Static Log-Prob (`0.45 L5 + 0.25 L23 + 0.20 TF-IDF + 0.10 Style`)** | 0.4839 | 0.9283 | 0.6768 | 0.9409 | +3.21 pp over prior best (`0.4518`) |
| **Final-Stage PLS-DA (`72-D -> 16-D`) + LogReg** | 0.4678 | 0.9255 | 0.6419 | 0.9421 | Compressing 72 OOF log-probs to 16 PLS dims trails direct calibrated fusion |
| **Final-Stage Meta-LogReg (`72-D` OOF log-probs)** | 0.4737 | 0.9303 | 0.6296 | 0.9454 | Strong AUROC (`0.9303` / `0.9454`), slightly noisier argmax |
| **Learned Input-Conditioned Router (OOF-fit, 12 meta-dims)** | 0.4883 | 0.9253 | 0.6616 | 0.9357 | Shifts weight on long passages (`L5: 0.099->0.195`, `L23: 0.181->0.229`, `TF-IDF: 0.604->0.477`) |
| **Learned Temp-Calibrated Static Blend (OOF-fit, 8 params)** | **0.4898** | **0.9339** | **0.6807** | **0.9468** | **Best 4-expert frozen model (+22.8 pp over Word TF-IDF, +16.1 pp over Char TF-IDF)**; learned `w=[0.168, 0.255, 0.427, 0.149]`, `T=[0.696, 0.728, 0.483, 0.606]` |
| **Truncated `L0..6` QLoRA (`4 ep`, `MAX_LEN=256`, `mb=4`, `8.81 GB`) — Direct Head / `-> Shrinkage LDA`** | 0.3216 / 0.3787 | 0.8834 / 0.8967 | 0.4895 / 0.5987 | 0.9019 / 0.9212 | Shrinkage LDA on LoRA-adapted `L5` boosted standalone LoRA by **+5.71 pp model / +10.92 pp lab** |
| **5-Expert Blend (`0.80 Champion + 0.20 LoRA-Head`)** | **0.4942** | **0.9367** | 0.6732 | 0.9494 | **Final all-time high `bal_acc` (`0.4942`, +23.25 pp over Word TF-IDF) & 18-class AUROC (`0.9367`)** |
| **5-Expert Blend (`0.85 Champion + 0.15 LoRA-LDA`)** | 0.4912 | **0.9367** | 0.6719 | **0.9500** | **Final all-time high 6-Lab AUROC (`0.9500`)** |

- **PCA Explained Variance Ratios (Unseen Val `N=684`, see `docs/figures/06_pca_2d_raw_vs_supcon_lda.png` & `07_pca_3d_supcon_lab_vs_topic.png`):**
  - **Raw Frozen Qwen `L5` (`4,096-D`):** `PC1=10.35%`, `PC2=5.86%`, `PC3=4.76%` (**2D EVR = `16.21%`**, **3D EVR = `20.96%`**) — top PCs cluster tightly by *prompt topic*, scrambling labs.
  - **Sib-Mirror-SupCon `z` (`32-D`, topic removed):** `PC1=40.46%`, `PC2=25.56%`, `PC3=13.14%` (**2D EVR = `66.02%`**, **3D EVR = `79.16%`**) — prompts disperse uniformly across distinct lab manifolds.
  - **Shrinkage LDA (`18-D`, Mahalanobis whitened):** `PC1=70.21%`, `PC2=18.09%`, `PC3=2.53%` (**2D EVR = `88.30%`**, **3D EVR = `90.83%`**) — sharp lab separation with complete topic dispersal.

- **Top 10 Stylometric Features (Full `N=2,015` Train ANOVA $F$-stat):** `em_dash_rate=70.9`, `word_len_mean=31.0`, `colon_rate=21.9`, `word_len_std=17.8`, `semicolon_rate=15.5`, `quote_rate=14.3`, `sent_len_mean=11.2`, `mattr_30=9.5`, `mattr_50=8.8`, `sent_len_std=8.6` (both `mattr_30` and `mattr_50` decisively outperformed raw `ttr`).
