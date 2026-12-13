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

---

## 8. Full Community Open Pool Scaling (`182,226` Passages, Single Frozen `Qwen3-8B-Base`, Zero MoE Router)

> **Setup:** Extracted all `182,226` deduplicated passages from `ntl_open_pool.parquet` through frozen `Qwen/Qwen3-8B-Base` (4-bit NF4, `MAX_LEN = 512`, `92/92` resumable shards in `.dev/run/features/qwen7b_cache/full_pool_L5_L23/`). Evaluated strictly on the identical `684`-passage unseen-prompt validation set (`va_idx`, real competition prompts only, zero leakage). No TF-IDF, no stylometrics, and no multi-expert router were used.

| Experiment (Single Frozen `Qwen3-8B-Base`) | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Geometry / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Pool45k (>=16/p)` Mirror-SupCon: L5 / L23 / `L5+L23` (0.6/0.4)** | 0.3947 / 0.4269 / 0.4459 | 0.9103 / 0.9191 / 0.9280 | 0.5761 / 0.6145 / 0.5888 | 0.9310 / 0.9324 / 0.9452 | L23 overtakes L5; L23 `sib_gap = +0.0538` (`mir_gap = +0.2991`) |
| **`Full182k` Mirror-SupCon: L5 / L23 alone (`512-D` head)** | 0.4137 / 0.4883 | 0.9143 / 0.9269 | 0.5954 / 0.6309 | 0.9214 / 0.9340 | **Sibling Paradox cracked:** L23 `pos=0.801`, `sib_mir=0.705`, `mir=0.458` (**`sib_gap = +0.0962`**, `mir_gap = +0.3427`) |
| **`Full182k` Mirror-SupCon: `L5+L23` (`0.6/0.4`)** | **0.4898** | **0.9343** | 0.6254 | 0.9401 | **Matches/beats old 4-Expert MoE (`0.4898 / 0.9339`) with zero TF-IDF, zero stylometrics, zero router** |
| **`Pool45k (>=16/p)` Shrinkage LDA: L5 / L23 / `L5+L23`** | 0.4854 / 0.5351 / 0.5292 | 0.9275 / 0.9414 / 0.9451 | 0.6575 / 0.6838 / 0.6792 | 0.9348 / 0.9487 / 0.9530 | Closed-form Ledoit-Wolf LDA; L23 surges +4.97 pp past L5 once covariance whitening cancels discourse variance |
| **`Pool100k (>=12/p)` Shrinkage LDA: L5 / L23 / `L5+L23`** | 0.5044 / 0.5629 / 0.5585 | 0.9331 / 0.9466 / 0.9511 | 0.6399 / 0.6890 / 0.6757 | 0.9417 / 0.9523 / 0.9573 | Single-layer `L23` hits `0.5629` bal acc (+7.31 pp over old 4-Expert MoE) |
| **`Full182k` Shrinkage LDA: L5 / L23 alone** | 0.4912 / 0.5526 | 0.9359 / 0.9482 | 0.6178 / **0.6978** | 0.9472 / 0.9562 | Highest 6-Lab balanced accuracy (**`0.6978`**, `L23` alone) |
| **`Full182k` Shrinkage LDA: `L5+L23` (`0.4/0.6`) — NEW CHAMPION** | **0.5716** | **0.9520** | 0.6748 | **0.9600** | **10.3× chance (`+8.18 pp` over 4-Expert MoE, `+24.27 pp` over Char TF-IDF, `+30.99 pp` over Word TF-IDF)** — single frozen backbone, zero neural head, zero router |

### Key Scientific Discovery — Depth-vs-Data Inversion
1. **Small-sample regime (`2k`–`7.9k` passages):** Early **Layer 5** beats deeper **Layer 23** (`0.3962` vs `0.3830` linear; `0.4459` vs `0.4371` LDA) because deeper discourse layers carry high-dimensional topic variance that overfits small covariance estimates.
2. **Large-pool regime (`45k`–`182k` passages):** With tens of thousands of passages spanning diverse prompts, shrinkage covariance whitening ($\Sigma_W^{-1}$) cleanly cancels discourse/topic variance and **Layer 23 surges past Layer 5** (`0.5351` vs `0.4854` at 45k; `0.5629` vs `0.5044` at 100k; `0.5526` vs `0.4912` at 182k; `0.4883` vs `0.4137` in 182k SupCon).
3. **Sibling Paradox Resolved:** At `7.9k` passages, intra-lab sibling mirrors sat closer than same-model cross-prompt positives (`sib_gap = -0.025`). Scaling Mirror-SupCon to `182k` flips `sib_gap` cleanly positive (**`+0.0962`** on L23) and matches the entire 4-expert MoE (`0.4898 / 0.9343`) using a single backbone, while closed-form Shrinkage LDA pushes single-backbone accuracy all the way to **`0.5716` bal acc / `0.9520` AUROC / `0.9600` Lab AUROC**.

---

## 9. Single-Model Full-Mirror QLoRA + Shrinkage LDA Ablation (`run_full_mirror_qlora.py`)

> **Setup:** Single truncated `Qwen/Qwen3-8B-Base[:6]` backbone (4-bit NF4, LoRA `r=16, alpha=32` on `q/k/v/o_proj` = `2.56M` trainable params, `0.143%`, `MAX_LEN = 384`, peak `6.56 GB` VRAM, total runtime `25.3 min` on RTX 5070). Stage 1: 2 epochs of Mirror-SupCon over all `7,956` complete-mirror passages (`442 × 18`, saved to `.dev/run/qlora_fullmirror_s1/`). Stage 2: 5 epochs joint `CE + 0.25 * Sib-Mirror-SupCon` on `2,015` real passages. Stage 3: extract adapted `L5` hidden states and fit closed-form Shrinkage LDA. Evaluated on identical `N = 684` unseen validation prompts.

| Experiment (`Qwen3-8B-Base[:6]` QLoRA, `r=16`, `384 tok`) | Val Bal Acc | Val OvR AUROC | Lab Bal Acc | Lab OvR AUROC | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full-Mirror QLoRA — Direct Classification Head (Ep 5)** | 0.2792 | 0.8644 | 0.4564 | 0.8775 | Climbed cleanly (`0.149->0.208->0.252->0.266->0.279`), `mir_gap=+0.294`, `sib_gap=-0.013` |
| **Full-Mirror QLoRA $\to$ Shrinkage LDA (Real-only `2,015`)** | 0.3655 | 0.8878 | 0.5533 | 0.9029 | **+8.63 pp** over Direct Head just from analytical topic whitening |
| **Full-Mirror QLoRA $\to$ Shrinkage LDA (`7,956` Pool + Real)** | 0.4108 | 0.9002 | 0.6048 | 0.9136 | **+13.16 pp** over Direct Head; still trails frozen `L5` LDA (`0.4459`) on the exact same `7,956` pool |
| **Single-Model Self-Blend (`0.5 Direct + 0.5 LoRA-Pool-LDA`)** | 0.4240 | 0.9092 | 0.5807 | 0.9205 | Best single-backbone QLoRA configuration (`0.9092` AUROC / `0.9205` lab AUROC) |
| **Ref Blend: `0.75` Frozen 4-Expert + `0.25` Full-Mirror QLoRA-LDA** | **0.5073** | 0.9342 | **0.6899** | 0.9443 | **+1.75 pp** over Frozen 4-Expert (`0.4898`), confirming adapted weights carry orthogonal signal, though `182k` Frozen Shrinkage LDA (`0.5716 / 0.9520`) decisively wins without fine-tuning |

### Takeaway — Why Frozen `Qwen3-8B-Base` + Large-Pool LDA Beats QLoRA Fine-Tuning
- Applying Shrinkage LDA on top of QLoRA (`0.2792 -> 0.4108`) confirms that **within-class covariance whitening** drives the bulk of generalization on unseen prompts.
- Fine-tuning `L0..5` weights on `7,956` passages (`0.4108`) slightly degrades standalone representation quality relative to keeping `Qwen3-8B-Base` completely frozen (`0.4459` `L5` on `7.9k`, `0.5716` `L5+L23` on `182k`)—mirroring our earlier finding that post-training/RLHF weakens stylistic separability relative to the pre-trained base model. Keeping the backbone frozen also lets us scale effortlessly to `182,226` passages for **+14.8 pp** higher accuracy than QLoRA self-blend (`0.5716` vs. `0.4240`).

---

## 10. Outer Generalization, Split Stability & Hyperparameter-Leakage Audit (`run_outer_5fold_audit.py`)

> **Motivation:** Because Kaggle hides official `test.csv` labels behind leaderboard submissions, our `75/25` prompt-grouped holdout (`2,015` train / `684` val) served as our consistent local validation benchmark across iterations. To verify that `57.16% / 0.9520` is neither a lucky 25% split nor inflated by validation-selection reuse, we ran two leak-free outer audits across **all `N = 2,699` competition passages** (saved in `.dev/run/outer_5fold_audit.json`, with exact 4-decimal reproduction check on `va_684`: `0.5716` bal / `0.9520` AUROC / `0.6748` lab bal / `0.9600` lab AUROC / `0.8713` Top-3).

### 10a. Zero-Kaggle-Fit `182k` Pool-Only Shrinkage LDA (`0` Competition Rows Trained)
Fitting closed-form Ledoit–Wolf Shrinkage LDA strictly on the external `182,226` pool alone (**zero** Kaggle rows used in scaling, LDA, or logistic recalibration) and scoring `va_684` (watched during development) vs. `tr_2015` (**75% of competition prompts never evaluated during development**):

| Evaluation Slice (`0` Kaggle Train Rows) | Bal Acc | Macro OvR AUROC | Top-3 Recall | 6-Lab Bal Acc | 6-Lab OvR AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`va_684` (watched during dev)** | `0.5439` | `0.9494` | `0.8611` | `0.6928` | `0.9551` |
| **`tr_2015` (never evaluated during dev)** | **`0.5497`** | **`0.9497`** | **`0.8715`** | **`0.7265`** | `0.9539` |
| **All `2,699` Competition Passages** | **`0.5483`** | **`0.9496`** | **`0.8688`** | **`0.7180`** | `0.9542` |

- **Finding:** `va_684` was slightly *harder* than the remaining `2,015` competition passages (`54.39%` vs. `54.97%` bal acc; `69.28%` vs. `72.65%` 6-lab bal acc), ruling out lucky-split bias.

### 10b. Full 5-Fold Outer Prompt-Grouped CV (`GroupKFold`, All `N = 2,699`, Zero Prompt Overlap)

| Model (Identical 5 Prompt-Grouped Folds) | Original `75/25` (`N=684`) | **5-Fold Bal Acc (`Mean ± SD`)** | **5-Fold AUROC (`Mean ± SD`)** | **5-Fold Lab AUROC** | **5-Fold Top-3 (`Mean ± SD`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **M1: Char TF-IDF (`1–5g`, 200k)** | `0.3289` (`0.8575`) | `0.3297 ± 0.0239` | `0.8617 ± 0.0061` | `0.8847` | `0.6576 ± 0.0196` |
| **M2: Frozen Qwen Linear (`L5+L23`, `0.6/0.4`)** | `0.4357` (`0.9011`) | `0.4478 ± 0.0140` | `0.9067 ± 0.0100` | `0.9228` | `0.7447 ± 0.0107` |
| **M4: Champion `182k` Shrinkage LDA (`L5+L23`, `0.4/0.6`)** | **`0.5716`** (`0.9520`) | **`0.5731 ± 0.0178`** | **`0.9531 ± 0.0052`** | **`0.9590`** | **`0.8729 ± 0.0209`** |

- **Per-fold Champion (`M4`) consistency:** Fold 1 `57.6%`, Fold 2 `59.1%`, Fold 3 `55.4%`, Fold 4 `55.6%`, Fold 5 `58.9%` (`AUROC 0.944–0.957`, `Top-3 84.3%–89.8%`; pooled `N = 2,699` 6-Lab balanced accuracy = **`70.45%`**).
- **Depth Inversion confirmed across all `2,699` rows:** Pooled `L23` (`53.68%` / `0.9457` AUROC / `69.11%` lab) beats `L5` (`51.86%` / `0.9395` AUROC / `66.30%` lab), and blending adds `+3.63 pp`.

### 10c. Exact Ledoit–Wolf Shrinkage $\alpha$ Collapse & Blend-Weight Sensitivity
- **Empirical Ledoit–Wolf $\alpha$ (mean across 18 classes):**
  - `L5` (`14%` depth): `2k` real `0.4033` $\to$ `182k` pool **`0.0093`** (**43× drop**).
  - `L23` (`64%` depth): `2k` real `0.4876` $\to$ `182k` pool **`0.0138`** (**35× drop** — confirming `L23` required heavier shrinkage at `2k`, explaining why deep discourse features remained muffled until `182k` unlocked Mahalanobis whitening).
- **Blend-weight sensitivity on 5-fold pooled OOF (`N = 2,699`):**
  - Naive equal `0.50 / 0.50` (zero weight tuning): **`56.71%`** bal acc | **`0.9522`** AUROC | `70.07%` lab bal | `0.9586` lab AUROC.
  - `0.40 / 0.60`: **`57.31%`** bal acc | **`0.9523`** AUROC | `70.45%` lab bal | `0.9583` lab AUROC.
  - `0.30 / 0.70`: `56.68%` bal acc | `0.9517` AUROC | `70.11%` lab bal | `0.9574` lab AUROC.
  - Pre-inversion `0.60 / 0.40`: `55.83%` bal acc | `0.9513` AUROC.
  - **Hyperparameter-leakage takeaway:** All fitted scalers, analytical Ledoit–Wolf $\alpha$, and fold-specific logistic recalibration heads are strictly leak-free inside each fold. Indirect architectural choices informed by `va_684` (picking `L5+L23` and `0.40/0.60`) exhibit minimal sensitivity (`0.60 pp` bal / `0.0001` AUROC vs. untuned `0.50/0.50`), and zero-Kaggle-fit Pool-only LDA alone already hits `54.97% / 0.9497` on the `2,015` untouched evaluation passages.

---

## 11. Strictly Leak-Free 55 / 25 / 20 (`Train / Val / Untouched Held-Out Test`) Reevaluation (`run_split55_25_20_eval.py`)

> **Methodological Note:** To establish a genuinely untouched held-out test set while holding development validation (`va_684`) unchanged, we surgically carved `20.7%` of the corpus (`558` passages = `31` unseen prompts × `18` models) strictly from `tr_orig` (`2,015`) via prompt-grouped splitting (`GroupShuffleSplit`, `random_state=42`) and refit every core model, scaler, OOF router, and early-stopping schedule strictly on the remaining `1,457` training passages (`54.0%`, `81` prompts) plus external pool (`182,226` rows; `0` prompt overlaps across `tr/va/te` and `0` exact or normalized text overlaps with the pool).

All metrics below are reported as **`Val (n=684)` / `Untouched Test (n=558)`** to 4 decimal places (verified against `.dev/run/split55_25_20_summary.json`, runtime `232.24s`).

| Refit Model (`tr_1457` + Pool Only) | Bal Acc (`Val / Test`) | Macro AUROC (`Val / Test`) | Lab Bal Acc (`Val / Test`) | Lab AUROC (`Val / Test`) | Top-3 (`Val / Test`) | Top-5 (`Val / Test`) | True Lab Block (`Val / Test`) | Cross-Lab Miss (`Val / Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`word_tfidf`** (Word `1–2g`, 100k, LogReg) | `0.2442` / `0.2455` | `0.8027` / `0.7889` | `0.4254` / `0.4118` | `0.8308` / `0.8222` | `0.5322` / `0.4857` | `0.6871` / `0.6541` | `0.6082` / `0.5627` | `0.3918` / `0.4373` |
| **`style21`** (21-D Stylometrics, LogReg) | `0.2325` / `0.2294` | `0.7740` / `0.7957` | `0.3713` / `0.3954` | `0.8008` / `0.8132` | `0.4810` / `0.5394` | `0.6535` / `0.7097` | `0.5424` / `0.5591` | `0.4576` / `0.4409` |
| **`m1_char_tfidf`** (M1: Char `1–5g`, 200k, LogReg) | `0.2865` / `0.2903` | `0.8411` / `0.8397` | `0.4493` / `0.4578` | `0.8695` / `0.8692` | `0.5980` / `0.6004` | `0.7602` / `0.7742` | `0.6681` / `0.6487` | `0.3319` / `0.3513` |
| **`m2_qwen_linear`** (M2: Frozen Qwen `L5+L23`, `0.60/0.40`) | `0.3991` / `0.3763` | `0.8903` / `0.8865` | `0.6018` / `0.5608` | `0.9110` / `0.9008` | `0.7149` / `0.7115` | `0.8480` / `0.8602` | `0.7208` / `0.6774` | `0.2792` / `0.3226` |
| **`m3_supcon_7k`** (M3: Leak-Free `7.9k` SupCon `0.60/0.40`) | `0.4108` / `0.3674` | `0.9047` / `0.9089` | `0.5996` / `0.5734` | `0.9262` / `0.9289` | `0.7383` / `0.7401` | `0.8816` / `0.9014` | `0.7558` / `0.7330` | `0.2442` / `0.2670` |
| **`lda_7k`** (`lda_7k_blend_60_40`, `7.9k` LDA `0.60/0.40`) | `0.4795` / `0.4695` | `0.9260` / `0.9201` | `0.6860` / `0.6742` | `0.9390` / `0.9365` | `0.8099` / `0.7993` | `0.9254` / `0.8978` | `0.7763` / `0.7652` | `0.2237` / `0.2348` |
| **`m3b_moe_7k`** (M3b: `7.9k` 4-Expert 8-Param OOF MoE) | `0.4839` / `0.4803` | `0.9322` / `0.9287` | `0.6855` / **`0.6812`** | `0.9442` / `0.9430` | `0.8275` / `0.8082` | `0.9415` / `0.9194` | `0.7865` / `0.7742` | `0.2135` / `0.2258` |
| **`m4_lda_182k_l5`** (`182k` Shrinkage LDA — `L5` alone) | `0.4693` / `0.4982` | `0.9336` / `0.9379` | `0.6132` / `0.6677` | `0.9442` / `0.9462` | `0.8231` / `0.8100` | `0.9371` / `0.9373` | `0.7822` / `0.7814` | `0.2178` / `0.2186` |
| **`m4_lda_182k_l23`** (`182k` Shrinkage LDA — `L23` alone) | `0.5322` / `0.5251` | `0.9469` / `0.9405` | **`0.6939`** / `0.6664` | `0.9555` / `0.9443` | `0.8582` / `0.8315` | `0.9561` / `0.9355` | `0.8099` / `0.8082` | `0.1901` / `0.1918` |
| **`m4_lda_182k_champ_40_60`** (M4 Champion `0.40/0.60`) | **`0.5526`** / `0.5394` | **`0.9503`** / `0.9485` | `0.6673` / `0.6763` | **`0.9586`** / `0.9545` | `0.8567` / **`0.8548`** | **`0.9591`** / `0.9444` | **`0.8143`** / `0.8100` | **`0.1857`** / `0.1900` |
| **`m4_lda_182k_50_50`** (M4 Untuned Equal `0.50/0.50`) | `0.5512` / **`0.5502`** | `0.9492` / **`0.9487`** | `0.6515` / `0.6742` | `0.9577` / **`0.9555`** | **`0.8596`** / `0.8530` | **`0.9591`** / **`0.9480`** | `0.8099` / **`0.8118`** | `0.1901` / **`0.1882`** |

### Key Takeaways from the Untouched `55 / 25 / 20` Reevaluation
- **SupCon Early-Stopping Leakage Fix (`train_two_stage_head_leakfree`):** Earlier `75/25` SupCon runs selected Stage 2b checkpoint epochs directly on `va_684`. In `train_two_stage_head_leakfree`, `StandardScaler` is fit strictly on `[X_pool_7k, X_tr55]`, Stage 1 selects its checkpoint by transfer SupCon loss on real `tr_1457` (`L5` ep `15`, `tr_loss = 4.9231`; `L23` ep `8`, `tr_loss = 4.9501`), and Stage 2b selects its stopping epoch (`1..25`) via inner 5-fold prompt-grouped `GroupKFold` strictly inside `tr_1457` (`L5` ep `22`, inner OOF bal `0.3615`; `L23` ep `15`, inner OOF bal `0.3712`) before refitting on 100% of `tr_1457`. Removing validation-epoch peeking (alongside `28%` fewer real training rows) lowers `m3_supcon_7k` argmax (`0.4108` val / `0.3674` test) while preserving strong probability ranking (`0.9047 -> 0.9089` AUROC; `0.9262 -> 0.9289` Lab AUROC; `0.7383 -> 0.7401` Top-3) and cross-lab mirror separation (`L5` test `mir_gap = +0.2171`, `L23` test `mir_gap = +0.2406`, while `sib_gap` stays `-0.0322` / `-0.0316` at `7.9k`).
- **Tight Val-to-Test Agreement & Untuned `0.50/0.50` Robustness:** Champion `M4` (`0.40/0.60`) transfers cleanly from `va_684` to untouched `te_558` across every metric: Macro OvR AUROC `0.9503 -> 0.9485`, Top-3 Recall `85.7%` (`0.8567`) `-> 85.5%` (`0.8548`), True Lab Block `81.43% -> 81.00%` (Cross-Lab Miss `18.57% -> 19.00%`), and Balanced Accuracy `55.3%` (`0.5526`) `-> 53.9%` (`0.5394`). Crucially, the untuned equal `0.50/0.50` blend achieves **`55.02%` Bal Acc (`0.5502`) and `0.9487` Macro OvR AUROC (`0.9555` Lab AUROC, `85.30%` Top-3, `81.18%` True Lab Block)** on untouched `te_558`—confirming zero hyperparameter-leakage inflation.
- **Depth Inversion, Shrinkage Collapse & OOF MoE Confirmed on Untouched Test:** On `te_558`, `182k` `L23` (`0.5251 / 0.9405`) again outperforms `L5` (`0.4982 / 0.9379`), backed by Ledoit–Wolf $\alpha$ dropping from `0.1313 / 0.1832` (`7.9k`) to `0.0092 / 0.0136` (`182k`). The strictly `tr_1457`-fit 4-expert OOF MoE (`m3b_moe_7k`, inner OOF `0.4651 / 0.9330`, `w = [0.2081, 0.2914, 0.3148, 0.1857]`, `T = [0.7570, 0.7380, 0.4285, 0.9334]`) generalizes tightly (`0.4839 -> 0.4803` bal; `0.9322 -> 0.9287` AUROC), while single-backbone `182k` Shrinkage LDA still wins decisively by `+5.91` to `+6.99 pp` bal acc and `+0.0198` to `+0.0200` AUROC.

---

## 12. Full-`182k` Lightweight 3-Layer LoRA + `182k` Shrinkage LDA & Mirror-SupCon (`run_full182k_lora3_lda_supcon.py`)

> **Motivation:** Earlier `7.9k` QLoRA (`L0..5`, `r=16`, `lr=2e-4`) overfit the small pool and degraded downstream Shrinkage LDA (`0.4108` vs. `0.4459` frozen `L5`). For completeness on the full `182,226`-passage open pool, we tested whether lightweight LoRA (`r=8`, `alpha=16`, `dropout=0.05` on `q_proj, v_proj` across only the **first 3 transformer blocks `L1..L3`** of `Qwen/Qwen3-8B-Base[:3]` — **`319,488` trainable params = `0.0266%`**, native `bfloat16`, `4.00 GB` peak VRAM) improves downstream `182k` Shrinkage LDA and `182k` Mirror-SupCon when trained cleanly on all `182k` pool passages (`1` epoch, `ml=256`, joint label-smoothed CE + `0.50 ×` 512-queue Sibling-Weighted Mirror-SupCon) + `3` real calibration epochs early-stopped strictly inside `tr_1457` (zero leakage to `va_684` or `te_558`), followed by `merge_and_unload()` feature extraction (`ml=384`, `46.45 min` total wall-clock).

All metrics below are reported as **`Val (n=684)` / `Untouched Test (n=558)`** to 4 decimal places (verified against `.dev/run/lora3_full182k_55_25_20.json` and `.dev/run/lora3_full182k_55_25_20_preds.npz`).

| Model (`tr_1457` + Full `182k` Pool, `Qwen3-8B-Base[:3]` `r=8` LoRA) | Bal Acc (`Val / Test`) | Macro AUROC (`Val / Test`) | Lab Bal Acc (`Val / Test`) | Lab AUROC (`Val / Test`) | Top-3 (`Val / Test`) | Top-5 (`Val / Test`) | True Lab Block (`Val / Test`) | Cross-Lab Miss (`Val / Test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`froz_l3_real_lda`** (Frozen `L3` Real-only LDA, `1.5k`) | `0.3699` / `0.3244` | `0.8611` / `0.8563` | `0.6086` / `0.5616` | `0.8927` / `0.8761` | `0.6944` / `0.6756` | `0.8304` / `0.8100` | `0.6974` / `0.6559` | `0.3026` / `0.3441` |
| **`lora_l3_head`** (`3L` LoRA `L3` Direct Neural Head) | `0.4693` / `0.4928` | `0.9299` / `0.9317` | `0.6397` / `0.6640` | `0.9401` / `0.9451` | `0.7982` / `0.8011` | `0.9152` / `0.9247` | `0.7427` / `0.7545` | `0.2573` / `0.2455` |
| **`lora_l3_lda182k`** (`3L` LoRA `L3` alone $\to$ `182k` LDA, $\alpha=0.0138$) | `0.4854` / `0.5072` | `0.9302` / `0.9378` | `0.6410` / `0.6653` | `0.9390` / `0.9457` | `0.8099` / `0.8208` | `0.9181` / `0.9391` | `0.7719` / `0.7814` | `0.2281` / `0.2186` |
| **`lora_l3_froz_l23_lda40`** (`0.40` LoRA-`L3` + `0.60` Frozen-`L23`, `182k` LDA) | **`0.5804`** / `0.5502` | **`0.9508`** / **`0.9518`** | **`0.6897`** / `0.6887` | **`0.9584`** / `0.9562` | **`0.8728`** / `0.8602` | **`0.9532`** / **`0.9516`** | **`0.8289`** / **`0.8172`** | **`0.1711`** / **`0.1828`** |
| **`lora_l3_froz_l23_lda50`** (`0.50` LoRA-`L3` + `0.50` Frozen-`L23`, `182k` LDA) | `0.5643` / **`0.5573`** | `0.9492` / `0.9512` | `0.6743` / **`0.7008`** | `0.9570` / **`0.9567`** | `0.8699` / **`0.8656`** | **`0.9532`** / `0.9444` | `0.8173` / **`0.8172`** | `0.1827` / **`0.1828`** |
| **`lora_l3_supcon182k`** (`3L` LoRA `L3` alone $\to$ `182k` Baseline SupCon) | `0.4020` / `0.4516` | `0.9142` / `0.9187` | `0.5794` / `0.5917` | `0.9238` / `0.9336` | `0.7558` / `0.7814` | `0.8991` / `0.9122` | `0.7442` / `0.7634` | `0.2558` / `0.2366` |
| **`lora_l3_froz_l23_sup`** (`0.60` LoRA-`L3` + `0.40` Frozen-`L23`, `182k` SupCon) | `0.4664` / `0.4946` | `0.9315` / `0.9399` | `0.6151` / `0.6250` | `0.9381` / `0.9506` | `0.8085` / `0.8244` | `0.9284` / `0.9283` | `0.7807` / `0.7724` | `0.2193` / `0.2276` |
| **`lora_l3_supcon32x`** (`3L` LoRA `L3` alone $\to$ `182k` Joint `32×` SupCon) | `0.4971` / `0.5054` | `0.9297` / `0.9397` | `0.6750` / `0.6793` | `0.9338` / `0.9447` | `0.8012` / `0.8208` | `0.9137` / `0.9283` | `0.7792` / `0.7796` | `0.2208` / `0.2204` |

### Key Takeaways from Full-`182k` 3-Layer LoRA
- **Data Scale Flips LoRA From Overfitting (`7.9k`) to Genuine Lift (`182k`):** Whereas `7.9k` QLoRA degraded `L5` LDA, adapting just `319,488` parameters (`0.0266%`) across blocks `L1..L3` on all `182,226` pool passages pushes standalone `L3` `182k` LDA to **`50.72%`** untouched test bal acc (`0.9378` AUROC)—surpassing deeper frozen `L5` (`49.82%`) with **40% fewer transformer blocks**.
- **Consistent Lift Across Both Final Paradigms:** Replacing frozen `L5` with `3L` LoRA-`L3` lifts `182k` Shrinkage LDA (`0.40/0.60`) from `55.26% / 53.94%` (`0.9485` test AUROC) to **`58.04% / 55.02%` (`0.9518` test AUROC)**—and `50/50` from `55.02%` to **`55.73%` (`86.56%` Top-3, `70.08%` 6-Lab Bal Acc)**—while lifting `182k` Baseline Mirror-SupCon from `45.03% / 47.31%` (`0.9328` AUROC) to **`46.64% / 49.46%` (`0.9399` test AUROC, `te_sib_gap = +0.1076`)**.
- **Single-Layer `32×` Joint SupCon Matches `182k` LDA on `L3`:** With aggressive `32×` intra-lab sibling weighting on LoRA-`L3` alone, `lora_l3_supcon32x` reaches **`50.54%` bal acc (`0.9397` test AUROC)**—essentially tying `lora_l3_lda182k` (`50.72% / 0.9378`). Still, closed-form `182k` Shrinkage LDA (`L3` LoRA + frozen `L23`) stays `+4.5` to `+5.2 pp` ahead overall because deep `L23` discourse structure remains complementary and analytically whitened in zero SGD epochs.
