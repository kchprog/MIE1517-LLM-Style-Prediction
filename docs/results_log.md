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

## 5. Upcoming Experiments (Fill In After Colab Runs)

| Experiment | Split & Token Budget | Balanced Acc | Lab Bal Acc | Macro OvR AUROC | Lab OvR AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Qwen3-8B` Linear Probe (best layer) | 5-fold `GroupKFold`, `MAX_LEN=512` | *TBD* | *TBD* | *TBD* | *TBD* |
| `Qwen3-8B` Single-Layer `128->32` MLP | 5-fold `GroupKFold`, `MAX_LEN=512` | *TBD* | *TBD* | *TBD* | *TBD* |
| `Qwen3-8B` Multi-Depth + Discourse $\to$ In-Fold PLS-DA + MLP | 5-fold `GroupKFold`, `MAX_LEN=512` | *TBD* | *TBD* | *TBD* | *TBD* |
| `Qwen3-8B` Multi-Depth + Discourse $\to$ End-to-End MLP | 5-fold `GroupKFold`, `MAX_LEN=512` | *TBD* | *TBD* | *TBD* | *TBD* |
| `Qwen3-0.6B/8B` Micro-Signal BiLSTM (1D / 4D) | 5-fold `GroupKFold`, `MAX_LEN=512` | *TBD* | *TBD* | *TBD* | *TBD* |
