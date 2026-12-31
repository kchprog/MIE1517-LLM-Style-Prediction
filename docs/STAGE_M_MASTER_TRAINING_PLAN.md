# NameThatLLM VOX-V3 — Stage M Master Training Plan (Audited & Execution-Ready)

**Date:** December 30, 2026  
**Authors:** VOX-V3 Swarm (`codex-liaison` + OpenAI Codex `gpt-6.3-astra --effort high` read-only consultation)  
**Verbatim Codex Source:** [docs/CODEX_METICULOUS_TRAINING_PLAN_CONSULTATION.md](CODEX_METICULOUS_TRAINING_PLAN_CONSULTATION.md)  
**Target Metric:** `18-Class Macro Balanced Accuracy` (Primary optimization: Category-1-clean `Uneven [4..16]`; Secondary: `singleton_all_te_rows`, `singleton_m1`, `m=6`, `m=12`, `m=18`, `Fable_GLM_Kimi` & `Gemini 3.7/3.8` recall)  
**Kaggle Offline Contract:** `shuffled test_df[['id','text']] -> submission.parquet[['id','model']]`, `Internet Disabled`, mounted weights `< 12.0 GB` (decimal), single T4 peak VRAM `<= 11.5 GiB` (`< 12 GiB` hard ceiling), runtime `<= 540 min` (`9h`).  
**Available Compute:** `~2,473` pre-paid Colab CUs (`$0.00` marginal spend; T4 `2.17 CU/hr`, L4 `~4.82 CU/hr`, A100 `~13.08 CU/hr`; 1 active GPU VM cap).

---

## Executive Decision Summary

| Decision | Final Audited Verdict |
|---|---|
| Immediate action on live 6,000-row Qwen3-8B T4 pilot | **PRESERVE & INSPECT** untouched `val` BA + `Fable_GLM_Kimi` recall before spending `> 30` CU. **HOLD** full `243,475`-row launch until Phase 0 release blockers (`P0-R1..P0-R8`) are patched. |
| Primary deployable reader | `Qwen/Qwen3-8B-Base`, full-depth 4-bit NF4 `rsLoRA` (`r=16, alpha=24`), `Reader B` (`layers=[24, 30, 36]`, `512-D` proj/layer -> `768-D`), Stage-1 `100% CE` (`label_smoothing=0.015`). |
| Complementary deployable readers | Rebuilt deployable `answerdotai/ModernBERT-base` (`149M`) + `FacebookAI/roberta-base` (`125M`) on disjoint `90/7/3` Open Pool (eliminating `A3.3` model deletion & `A5.2` transductive `rms_comp`, exporting richer multi-layer `Z_white`). |
| 0-GPU structural reader | `UnifiedStructuralMarkovClassifier` (`58`-state 1st/2nd-order + Poisson + char features), zero-weight-permitted in stacker. |
| Downstream Stage-M fusion | `ExactTwoFactorLOOEMModel` (degree-binned EB) + `batched_exact_b3_subset_marginalized_permanent` (`Exact B3 2^18 DP`, Category-1 zero-hidden-peer) + gated twin refinement + `DegreeGatedUnifiedVOXV3Decoder`. |
| Preferred training hardware | **A100** if qualified at `>= 8.14 pass/s` (`~8.5h / ~111 CU` for `243k` rows), **L4** if `>= 3.00 pass/s` (`~22.5h / ~109 CU`), **Drive-resumed T4** (`1.35 pass/s` measured -> `~50.1h / ~109 CU` in ~7 two-slice sessions) as zero-risk fallback. |
| Total initial program CU cap | **`<= 510 CU`** (`~1,963 CU` uncommitted reserve for conditional Stage-2 twin continuation, 3rd orthogonal reader, or authentic likelihood panel). |

---

## Verification & Corrections Applied to Codex Output

Every file path, line citation, symbol name, equation, and CU/VRAM/runtime calculation in [CODEX_METICULOUS_TRAINING_PLAN_CONSULTATION.md](CODEX_METICULOUS_TRAINING_PLAN_CONSULTATION.md) was independently verified against the repository on disk (`0` edits to `.py` or `.ipynb` files):

1. **Confirmed 100% Real Release Blockers Caught by Codex in `scripts/colab_stage_m_qwen3_8b_qlora_270k.py`**:
   - **`P0-R1` (`:1098, 1138, 1238-1243`)**: `while not committed and attempts < max_batch_retries` exits silently when `attempts == 8` with `committed == False`, and `:1239` saves `(s_idx, b_idx + 1)` — silently skipping uncommitted rows. **Must `raise RuntimeError` with `(s_idx, b_idx)` preserved.**
   - **`P0-R2` (`:955-956, 1625-1628`)**: Under `--loss-mode ce`, `compute_stage_m_loss` returns `l_ce` immediately (leaving `pair_lin` completely untrained), yet `:1626` blends `0.55 * (P28_comp / rms_p28_neu) + 0.45 * fit_res["P_comp_28"]`. **Must zero neural pair weight (`0.0`) in CE mode.**
   - **`P0-R3` (`:1686-1688, 1747`)**: Fresh-model reload asserts `reload_max_diff < 8e-2` (`800x` looser than `< 1e-4`) and averages cosine similarity (`np.mean`) instead of checking `np.min > 0.999`.
   - **`P0-R4 / P0-R7` (`:1510, 1609-1613, 1672-1681`)**: `del opt, sched, scaler` and `del model, base_mod` leave `st` (`AtomicTrainState`) still referencing those GPU objects; reload uses `strict=False` without key-coverage checks and omits training-side `prepare_model_for_kbit_training` dtype alignment (the likely root cause of the loose `8e-2` tolerance).
   - **`P0-R5` (`:1192-1199`)**: On BF16 (L4/A100, where `GradScaler` is disabled), `clip_grad_norm_` return value is not checked for finiteness before `scaler.step(st.opt)`.
   - **FWL Covariance Residual (`:399-400`)**: `res_e = Xw - mu_cls[yw]` omits subtracting the prompt-subset mean `mu_bar_{S_g}` (unlike `src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py:136-141`), introducing subset-mean bias into `S_E` on incomplete Open Pool prompts.
   - **Resume Throughput Telemetry (`:1248`)**: Prints `st.rows_committed / el` (cumulative rows / session seconds), which inflates reported `pass/s` after resume (`:1258` already computes `sess_committed / el_tot` correctly).
2. **Confirmed Codebase Arithmetic & Citations**:
   - `results/vox_v2_final/stage_m_90pct_breakthrough_summary.json` self-tests (`b3_exact_mvn_dp_vs_bruteforce_err = 7.77e-16`, `b3_psi_zero_control_err = 0.0`, `unavailable_peer_1e6_corruption_err = 0.0`, `extra_stage_m_openpool_packs = []`) and M4/M5 20-rotation means verified exact.
   - `scripts/build_kaggle_offline_inference_notebook.py:1176-1180` `spow75_l2_rows(X, scale_views=10)` confirmed to scale by `1/sqrt(10) = 0.3162` vs `stage_m_spow75_unit_l2_rows` (unit norm) — namespace separation is mandatory.
   - All CU/hour, break-even throughput (`L4 >= 3.00 pass/s`, `A100 >= 8.14 pass/s`), step counts (`ceil(243,475/64) = 3,805`, warmup `190`), salami slice math (`282` batches = `18,048` rows = `3.71h/slice` on T4), and contextual recovery sensitivity math (`r_18 = 47.96%`, `r_unv = 28.80%`) independently re-derived and verified exact.
3. **Corrections / Tightening Applied to Codex's Draft**:
   - **Tightened Kaggle Live VRAM Ceiling (`12.5 GiB -> <= 11.5 GiB`)**: Codex's Section 2.2 listed `12.5 GiB` peak live GPU ceiling for Qwen3-8B NF4 on a `15.36 GiB` T4. To strictly satisfy our Kaggle `< 12 GB` VRAM contract, we tighten the inference ceiling to **`<= 11.5 GiB`** (already comfortably met by our live T4 pilot's `7.819 GiB` eval VRAM, leaving `~3.7 GiB` headroom for `eval_bs=8..12`).
   - **Quantified Kaggle 4,000-Row Extraction Speed from Pilot Lower Bound**: Codex noted `29,752 / (58 * 60) = 8.55 pass/s` upper bound on T4 extraction at `eval_bs=4`. Scaled to `4,000` Kaggle test rows, that projects `~8–15 min` (well inside the `90 min` ceiling), while tuning `eval_bs` from `4 -> 8..16` (using the `51%` free T4 VRAM) should cut Colab post-training extraction by `~2x`.
   - **Sorted Phase 5 Test Matrix**: Corrected the minor ordering typo (`126, 120` -> `120, 126`) in the batch-size matrix `N = 0, 1, 3, 18, 54, 120, 126, 360, 4000`.

---

## 1. Synthesis of Every Past Attempt & Root Causes

### 1.1 Verified Category-1-Clean Baseline (20 Rotations)

From [results/vox_v2_final/stage_m_90pct_breakthrough_summary.json](../results/vox_v2_final/stage_m_90pct_breakthrough_summary.json) (`extra_stage_m_openpool_packs: []`, `0` Cat-2/3 hidden-peer leaks, `+1e6` corruption err `= 0.0`, `B3` brute-force err `= 7.77e-16`):

| System | `m=1` | `m=6` | Uneven `[4..16]` | `m=12` | `m=18` | Gap to `90%` (Uneven / Full) |
|---|---:|---:|---:|---:|---:|---|
| `M0_Legacy` (prebaked ref) | 53.99% | 62.53% | 68.45% | 69.46% | 77.63% | 21.55 / 12.37 pp |
| `M0_Clean` (naïve FWL) | 53.89% | 61.39% | 67.20% | 68.09% | 76.17% | 22.80 / 13.83 pp |
| `M1_Clean` (Affine LOO-EM) | 53.89% | 63.04% | 67.81% | 68.67% | 76.17% | 22.19 / 13.83 pp |
| `M2_Clean` (Exact B3 only) | 53.89% | 62.83% | 67.81% | 68.54% | 76.17% | 22.19 / 13.83 pp |
| `M3_Clean` (EB + LOO-EM) | 60.11% | 67.67% | 71.66% | 71.39% | 79.15% | 18.34 / 10.85 pp |
| **`M4_Clean` (EB + Exact B3)** | **60.11%** | **67.79%** | **71.60%** | **71.47%** | **79.24%** | **18.40 / 10.76 pp** |
| **`M5_Clean` (Lean target)** | **60.04%** | **66.68%** | **70.35%** | **70.53%** | **78.10%** | **19.65 / 11.90 pp** |

- **Required error elimination from `M4_Clean` to `0.9000`**: `51.83%` at `m=18`, `64.79%` at `Uneven`, `68.95%` at `m=6`, `74.93%` at `m=1`.
- **Twin Bottleneck (`M4_Clean`)**: `Fable_GLM_Kimi` sits at `36.85%` (`m=1`) / `47.14%` (`Uneven`) / `51.30%` (`m=18`); `gemini-3.7-flash` (`39.39% / 59.94% / 68.39%`) & `gemini-3.8-flash` (`61.11% / 69.23% / 74.68%`). Even perfecting all 4 `Fable_GLM_Kimi` classes recovers at most `4*(100-47.14)/18 = 11.75 pp` on `Uneven`, leaving `~6.65 pp` still needed from the other 14 classes. **Stage M must raise general unary discrimination AND twin recall simultaneously.**

### 1.2 Lessons-Learned & Constraint Matrix

| Past Attempt / Finding | Measured Evidence | Root Cause | Hard Stage-M Engineering Constraint |
|---|---|---|---|
| `A3.3` Model deletion (`Stage K / L / BI`) | `K-Train:2182`, `L-Train:2495`, `BI:2230` deleted networks after `.npz` dump | Exported 2,699-row research caches instead of inference models | Every trainer MUST save deployable weights + tokenizer + head + `stage_m_v1` manifest + pass fresh-process raw-text reload (`<1e-4`, min cos `>0.999`). |
| `A5.2` Transductive `rms_comp` | `K-Train:917-920`, `BI:1035-1037` | Normalized competition logits by all 2,699 test rows | Freeze all RMS/calibration stats strictly on disjoint `head_fit` Open Pool partition (`Q:625-630`). |
| Historical `270k` Qwen4B dual-band LoRA | `lora_270k_summary.json:5-29`: Band A = `35,873`, Band B = `23,911` rows -> `57.57%` `m=1` | Partial depth (`L2-5`, `L20-23`) + `<15%` corpus coverage | Use **full-depth all-linear NF4 `rsLoRA`** on `243,475` disjoint rows (`Qwen3-8B-Base`). |
| `BERT-Base` vs `Qwen` complementarity (`B`, `BJ`) | `0.274B` BERT `57.83%` `m=1` (US labs `+2.3..+6.6 pp`), Qwen dominates Chinese labs (`+6.3..+12.3 pp`), residual `r = -0.069..-0.450`, Oracle Union `85.14%` (`m=18`) / `79.45%` (`Uneven`), `83.2 pp/GB` ROI | Orthogonal tokenization (`151k` Qwen BPE vs BERT) + bidirectional vs causal inductive bias | **Keep BOTH** `Qwen3-8B-Base` AND deployable `ModernBERT-base` + `RoBERTa-base` in the core portfolio. |
| `25,600-D` Qwen FWL vs `216-D` BERT (`BJ:7032-7050`) | Qwen FWL added `+5.33 pp` (`Uneven`) / `+5.46 pp` (`m=18`, 20/20 wins) vs BERT `+0.57 pp` | 10 high-D layer-role views vs compact 216-D subspace | Export **rich multi-layer role views** (`4x48=192D` Qwen, up to `16x48=768D` per compact BERT) for large-`m` FWL/EB. |
| Learned MoE routing / SetVoice-in-Perm / Stage-2 `train.csv` FT | MoE `-0.90 pp`; SetVoice-in-Perm `-3.95 pp`; forum Stage-2 `train.csv` FT `-2.9 pp` (`0.793->0.764`) | Routing hedge compression; double-counted competition; overfitting to 150 prompts | Monolithic degree-binned EB + single Exact B3 DP; **ZERO neural gradient updates on `train.csv`**. |
| Standalone Markov & Word Ontology (`A:1242-1253`) | Standalone `42.90%`, but only `-0.067 pp` (Lean) / `+0.037 pp` (Full) marginal lift | Neural readers subsume most shallow surface cadence | Keep existing `0-GPU` structural Markov as zero-weight-permitted candidate; freeze new ontology research. |
| Live T4 `Qwen3-8B` Pilot (`6,000` rows) | `1.35 pass/s`, `165 tok/s`, `8.075 GiB` train / `7.819 GiB` eval VRAM, `0` NaN/ovf/OOM | Full-depth 36-layer 8B QLoRA is compute-bound on T4 (`~50.1h` for `243k` rows) | Prefer A100/L4 if break-even qualified; maintain 2-generation atomic Drive checkpoints every `20 min` for T4 fallback. |

---

## 2. Target Deployable Model Portfolio & GPU-Tier Strategy

### 2.1 Kaggle Offline Resource Envelope (`4,000` Hidden Rows, Single T4)

All ceilings below are enforceable admission budgets (disk in decimal GB `< 12.00 GB`; live GPU VRAM in GiB `<= 11.5 GiB` sequential; total runtime `<= 540 min`):

| Component | Mounted Disk Ceiling (GB) | Peak Live GPU VRAM Ceiling (GiB) | Kaggle T4 Time Ceiling | Basis / Notes |
|---|---:|---:|---:|---|
| `Qwen/Qwen3-8B-Base` serialized NF4 base | 6.50 | <= 11.5 (with adapter + head) | 90 min (head+tail extract) | Live T4 pilot measured `7.819 GiB` eval (`eval_bs=4`); `<= 11.5 GiB` leaves headroom for `eval_bs=8..12`. **Must mount pre-serialized NF4 weights** (not 16 GB FP16). |
| Qwen `rsLoRA` adapter + `role_head.pt` + tokenizer + `openpool_multiview_head.npz` | 0.50 | Included above | Included above | `r=16`, `Reader B`, `stage_m_v1` manifest. |
| `ModernBERT-base` complete deployable reader | 0.40 | <= 4.0 | 8 min | Historical weights `290.1 MB`; `14.70s` for `2,699` rows. |
| `RoBERTa-base` complete deployable reader | 0.35 | <= 4.0 | 7 min | Historical weights `243.6 MB`; `7.41s` for `2,699` rows. |
| `0-GPU` Structural Markov / Poisson / char tables | 0.15 | 0.0 | 5 min | `UnifiedStructuralMarkovClassifier`. |
| EB, Fisher, Exact B3 `2^18` DP & Macro-BA assets | 0.20 | 0.0 | 25 min | `allow_pickle=False`, `max_chunk=8` DP, chunked SNN clustering (`N4000 = 7.3s`). |
| Startup, offline dependency & hash preflight | — | Within ceilings | 20 min | Zero internet, `local_files_only=True`, `trust_remote_code=False`. |
| **Core Portfolio Subtotal** | **8.10 GB** | **<= 11.5 GiB sequential** | **155 min** | Leaves **3.90 GB** disk & **385 min** time margin. |
| *Optional Conditional 3rd Reader*: `Qwen3-4B-Base` NF4 (or `DeBERTa-v3-large` / likelihood panel) | 3.40 | <= 10.0 | 120 min | Admitted ONLY if passing Section 2.3 gate (`>= +0.50 pp` Uneven & `>= +2.0 pp` FGK/Gemini recall). |
| **Expanded Portfolio Total** | **11.50 GB** | **<= 11.5 GiB sequential** | **275 min** | Hard guard: `sum(file_bytes) < 12,000,000,000`; `265 min` safety margin (`<= 540 min`). |

### 2.2 Solving the `50–54h` T4 Training Wall (GPU-Tier Policy)

Using live pilot telemetry (`6,000` rows, `734,009` non-pad tokens -> `122.335 tok/row`, `1.35 pass/s`, `243,475` train rows -> `~29.79M` non-pad tokens):

| GPU Tier | Colab CU/hr | Throughput Scenario | Hours (`243,475` rows) | Training CU | Break-Even vs T4 (`108.72 CU`) |
|---|---:|---|---:|---:|---|
| **T4 (`15.36 GiB`, FP16)** | 2.17 | `1.35 pass/s` **(measured)** | **50.10 h** | **108.72 CU** | Baseline (`~7` two-slice Drive sessions) |
| **L4 (`24 GiB`, BF16)** | 4.82 | `3.00 pass/s` *(estimate)* | 22.54 h | 108.66 CU | Break-even at **`>= 3.00 pass/s`** |
| **A100 (`40/80 GiB`, BF16)** | 13.08 | `8.00 pass/s` *(estimate)* | 8.45 h | 110.58 CU | Break-even at **`>= 8.14 pass/s`** (`<= 12h` at `>= 5.64 pass/s`) |

**Execution Policy**:
1. **Qualify A100/L4 at matched `max_tr_l=320`** (10 warmup + 50 measured steps — do NOT let auto-VRAM silently bump `max_tr_l` to `384/512` during hardware comparison!). Accept A100 at `>= 8.14 pass/s` (or `6.0–8.14 pass/s` to finish in one `<12h` session), L4 at `>= 3.00 pass/s`, else run Drive-resumed T4 salami (`2` slices = `36,096` rows = `~7.43h` per session, `20 min` atomic ckpts -> max `<= 0.72 CU` lost on preemption).
2. **Exploit `51%` Eval VRAM Headroom**: Release `st.opt/st.sched/st.scaler` before extraction (`P0-R4`), then sweep `--eval-bs 4 -> 8 -> 12 -> 16 -> 24` (requiring peak reserved `<= 13.5 GiB` on Colab T4, `<= 11.5 GiB` on Kaggle T4) to cut post-training extraction time (`29,752` base rows) by `~2x`.
3. **Defer Packing**: Keep length-sorted dynamic padding (rounded to multiples of 8) as the reference; only test sequence packing if block-diagonal attention + reset pos IDs pass bit-exact isolation tests.

### 2.3 Conditional 3rd-Reader Admission Gate

- **Rejected / Low-Priority**: `ModernBERT-large` (forum `0.528 < 0.589` base), `Qwen2.5-14B` alongside `8B` (exceeds `12 GB` mounted disk), `Gemma-2-9B` unless proving low residual correlation (`+0.644` when frozen).
- **Ranked Conditional Candidates**: (1) `Qwen3-4B-Base` NF4 (`~3.4 GB`, requires adding `qwen3_4b` to `Q:100-128`), (2) `DeBERTa-v3-large` (only if `Z_white` orthogonal lift exceeds `ModernBERT+RoBERTa`), (3) authentic quantized target-model log-likelihoods (`GLM-5.3`, `GLM-5.3-Flash`, `Kimi-K3`, `Qwen3.8-Max` — ONLY if authentic weights fit mounted byte & 9h budgets).
- **Admission Gate**: `>= +0.50 pp` paired `Uneven` BA, `>= +2.0 pp` `Fable_GLM_Kimi` or `Gemini 3.7/3.8` recall, `<= 0.50 pp` drop on `m=1` or `m=18`, total mounted bytes `< 12.0e9`, offline T4 rehearsal `<= 540 min`.

---

## 3. Exact Data, Partitioning, Decontamination & Cropping Spec

1. **Immutable Open Pool Manifest (`crtproduction/name-that-llm-open-pool`, v23, `270,528` clean rows)**:
   - Retain `Q:1274-1323` purification (`len > 20`, official 18 models, drop `flag_near_train_prompt` & `flag_train_prompt_regen`, `kimi-k3` `gen_reasoning == "high"`, sort desc `match_weight`, dedup `(prompt_canon, model)`, drop normalized `train.csv` matches, dedup normalized text).
   - **Required fix**: Replace warm-cache `>= 200,000` heuristic with an immutable `data_manifest.json` pinning `raw_parquet_sha256`, `purified_parquet_sha256`, `clean_row_count == 270,528`, singleton vs multi-model prompt counts (reconciling `44,054` vs `59,557`), per-class counts, all `153` unordered pair co-occurrence counts, and `split_membership_hashes`. Fail closed on mismatch.
2. **Leak-Free Disjoint `90 / 7 / 3` Prompt Split (`partition_open_pool_3way`, seed `202607`)**:
   - `train` (`~243,475` rows): neural SGD only.
   - `head_fit` (`~18,937` rows): 5-fold prompt-disjoint analytical Mirror-PLDA, Chernoff QDA, Pair-Fisher, and **frozen `rms_oof`** calibration.
   - `val` (`~8,116` rows): permanently untouched model selection & Go/No-Go gate (split deterministically into `monitor_val` and `locked_val` for mid-run checkpoints).
   - Assert pairwise empty prompt intersections + zero normalized text overlap with `train.csv`.
3. **Competition-Side Rules (`train.csv`, `150` prompts, `2,699` rows)**:
   - **ZERO neural gradient updates** on `train.csv` (disable `BI:1892-2054` Stage-2 competition FT).
   - Active-fold `tr_r` (`81` prompts / `1,457` rows) fits analytical EB/calibration; `va_r` (`38` / `684`) selects low-DoF decoder params (`psi`, `gamma`); `te_r` (`31` / `558`) is strictly blind evaluation.
4. **Byte-Preserving Cropping & Head/Tail Alignment**:
   - Keep `maybe_byte_preserving_crop_70_10_10_10` (`70%` natural, `10%` open, `10%` interior, `10%` close; `36–72` words preserving raw newlines/markdown/indentation).
   - **Upgrade for long passages (`> max_tr_l`)**: Tokenize without truncation, then sample opening window with `p=0.65` and closing window with `p=0.35` — matching `0.65 * head(384) + 0.35 * tail(384)` inference (`> 408` tokens) at zero extra compute.
   - Report all three quartile definitions separately: historical word cuts (`<=63 / 64-119 / 120-189 / >=190`), `val` token quartiles, and `tr_r` word cuts.

---

## 4. Per-Model Training Recipes & Mandatory Phase-0 Repairs

### 4.1 Causal `Qwen/Qwen3-8B-Base` `Reader B` (`scripts/colab_stage_m_qwen3_8b_qlora_270k.py`)

- **Architecture (`CausalSelectiveHookReader`, `Q:808-942`)**: NF4 double-quant base (`AutoModel`, `output_hidden_states=False`, `use_cache=False`), selective hooks at `[24, 30, 36]`, per-layer `LN -> Linear(4096->512)`, `[last; mean; learned_attn]` (`4,608-D`) -> `LN(Linear(4608->768))`, head `s_c = W_c z + b_c + clip(alpha_cos, -0.5, 0.5) * clip(s_cos, 2, 24) * cos(z, p_c)`.
- **LoRA & Optimizer**: All 7 linear modules (`q,k,v,o,gate,up,down_proj`) across all 36 layers, `rsLoRA r=16, alpha=24` (scale `6.0`), `dropout=0.04`, non-reentrant grad checkpointing. AdamW (`wd=0.02`, no decay on 1D/bias/norm/proto/attn_q), `lr_lora=6e-5`, `lr_head=2e-4`, `eff_bs=64`, `micro_bs=2` (T4) / `4` (L4) / `8` (A100), `max_tr_l=320`, `max_eval_l=384`, `clip_grad_norm=1.0`, `1` epoch = `3,805` steps, `5%` linear warmup (`190` steps) -> cosine decay to `0.10x`. Explicit CPU + CUDA RNG seeding.
- **Stage-1 Loss (Default)**: `100%` smoothed CE (`label_smoothing=0.015`, `--loss-mode ce`). **Zero neural pair blend (`0.0`)** in CE export (`P0-R2`).
- **Gated Stage-2 Continuation (ONLY after Stage-1 passes Phase-2 gate)**: Separate Open-Pool-only checkpoint, `761` steps (`20%` of Stage 1), `lr_lora=1.5e-5, lr_head=5e-5`, `eff_bs=64` (`48` natural CE + `16` explicit same-prompt pair rows = `8` pairs kept intact in the same microbatch forward graph!), `L2 = 0.80*L_CE + 0.10*softplus(0.5 - d_ij^ab) + 0.10*L_P28`, `50%` uniform intra-clade + `50%` `(C_ab+C_ba)^1.25` confusion-weighted (capped at `4x` uniform). Optional `0.05*L_SupCon` (`tau=0.10`, `4096` training-only queue) only after `L2` wins.
- **Analytical Open Pool Head (`Q:543-727`)**: 5-fold prompt-disjoint `head_fit`, `stage_m_spow75_unit_l2_rows`, exact FWL centroids + **repaired within-subset residual `E_i = (X_i - X_bar_g) - (mu_{y_i} - mu_bar_{S_g})`**, `48-D/view` SVD whitening (`192-D` total for 4 views), rank-capped `r <= 17` Chernoff QDA, cross-view PLDA, OOF `rms_oof` normalization, ablate pair-Fisher ridge (`2e-4, 2e-3, 2e-2, 0.24`) on `head_fit` folds.

### 4.2 Deployable `ModernBERT-base` + `RoBERTa-base`

- **Add explicit catalog keys** `modernbert_base` (`answerdotai/ModernBERT-base`, `149M`, `lr_top=2.8e-5, lr_head=1.68e-4`) and `roberta_base` (`FacebookAI/roberta-base`, `125M`, `lr_top=2.6e-5, lr_head=1.56e-4`) to `scripts/colab_stage_m_bidirectional_large_backbone.py` (with `--skip-stage2-oof`, `--partition-mode disjoint90_7_3`, `--save-deployable`, `--offline-only`).
- **Recipe**: FP32 master weights, FP16 (T4) / BF16 (L4/A100), `LLRD=0.92`, `wd=0.02`, `eff_bs=72`, `micro_bs=32`, `eval_bs=64`, `max_tr_l=320`, `max_eval_l=384` (head+tail with boundary tokens intact), `1` epoch = `3,382` steps (development `90%` split; `3,758` steps for optional locked full-270k refit), `5%` warmup + cosine, `5x` MSD, `100% CE` (`label_smoothing=0.015`).
- **Richer `Z_white` for Large-`m` FWL**: Export 5 role pools (`open32, close32, func, punct, lex`) across 3 layers (`L/3, 2L/3, L_final`) + `768-D` embedding -> `16 x 48 = 768-D` whitened coordinates/reader (`1,536-D` combined) without deleting the model (`A3.3` fixed) and using strictly `head_fit` `rms_oof` (`A5.2` fixed).
- **Cost**: Historical T4 pair took `3.29h / 7.14 CU`; budget `5–10h T4` (`10.85–21.70 CU`) for richer multi-view + reload verification.

### 4.3 Mandatory Phase-0 Release-Blocker Repairs (`P0-R1..P0-R8`)

1. **`P0-R1`**: Hard `raise RuntimeError` on `max_batch_retries` exhaustion with uncommitted `(s_idx, b_idx)` preserved.
2. **`P0-R2`**: Zero neural pair weight (`0.0`) when `loss_mode == "ce"`.
3. **`P0-R3`**: Strict fresh-process raw-text reload parity: `max_abs_diff < 1e-4` AND `min_row_cosine > 0.999` (NOT `8e-2` / `mean`).
4. **`P0-R4 / P0-R7`**: Explicitly clear `st.opt/st.sched/st.scaler/st.model` before extraction/reload; strict non-base head + PEFT adapter key-set verification; align inference dtypes between `prepare_model_for_kbit_training` and reload.
5. **`P0-R5`**: Check `torch.isfinite(grad_norm)` before `scaler.step` for BF16 runs where `GradScaler` is disabled.
6. **`P0-R6`**: Include `run_id`, `dataset_fingerprint`, `partition_fingerprint`, `training_config_hash`, `base_revision`, `tokenizer_revision` in checkpoint & `stage_m_v1` (`manifest_revision: 2`) manifest; retain **2 verified Drive checkpoint generations** every `20 min`.
7. **`P0-R8`**: Add `--offline-only` flag forbidding runtime `pip install` or network `from_pretrained`/`kagglehub` calls; fix resume `pass/s` print (`:1248`).

---

## 5. Downstream Stage-M Fusion & Honest Path to `0.9000`

1. **Exact Two-Factor EB + Degree-Binned Calibration (`src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py`)**:
   - Use `ExactTwoFactorLOOEMModel` (`beta_attn=0.0` default, exact FWL centroids, `clip_z=7.5`, modality dimensionality caps `96/192/384` ablated per fold on `81` `tr_r` prompts).
   - Replace `m=1 / m=18` binary interpolation (`D:679-685`, which saturates by `m=6`) with **5 degree bins** (`S: 1`, `P1: 2..6`, `P2: 7..12`, `P3: 13..17`, `F: 18`) regularized toward global simplex weights `w_0` via `lambda * ||w_b - w_0||_2^2` (`lambda in {0.06, 0.18, 0.54}`), permitting exact zero weights for weak streams.
2. **Exact B3 `2^18` Subset-Marginalized Permanent (`D:631-739, 976-1097`)**:
   - Jointly fuse `U_total = (1-gamma_m)*U_aff + 0.55*gamma_m*U_EB` and `G_total = (1-gamma_m)*G_aff + 0.55*gamma_m*G_EB` with matched modality weights; validate `psi in {0.0, 0.35, 0.65, 1.0}` on `va_r` (`psi=0.0` exact control).
   - Every pair refinement that updates unary scores MUST recompute marginals with the same B3 terminal potential.
3. **Honest Milestone Lift Budget & Sensitivity Math**:
   - Current M4 contextual error recovery fractions: `r_18 = (0.7924-0.6011)/(1-0.6011) = 47.96%`, `r_unv = (0.7160-0.6011)/(1-0.6011) = 28.80%`.
   - At an `80%` `m=1` reader, those recovery rates project **`~89.6%` (`m=18`)** and **`~85.8%` (`Uneven`)** — reaching `90.0%` `Uneven` requires either `m=1 ~ 86%` or substantially higher incomplete-group recovery (`~50%`).

| Milestone | `m=1` | `m=6` | `Uneven [4..16]` | `m=12` | `m=18` |
|---|---:|---:|---:|---:|---:|
| Current `M5_Clean` research reference | 60.0% | 66.7% | 70.4% | 70.5% | 78.1% |
| Phase 3: Deployable compact BERT + repaired calibration | 58–63% | 63–68% | 68–72% | 69–74% | 77–81% |
| Phase 2: First useful full-depth `Qwen3-8B` | 67–73% | 70–77% | 74–80% | 76–82% | 81–86% |
| Phase 2/4: Strong `Qwen3-8B` replication (`~79%` forum) | 76–80% | 78–83% | 81–86% | 83–88% | 86–90% |
| Phase 4: + Deployable BERT + Stage-2 twins + 3rd reader | 79–83% | 81–86% | 84–89% | 86–90% | 88–92% |
| Upside: + Authentic quantized target-model likelihoods | 82–86% | 84–89% | 87–91% | 89–93% | 91–94% |

- **Fallback Levers if `< 0.90`**: (A) 7-step Oracle decomposition (true groups / true subset / true twins / oracle union) to pinpoint exact regret source, (B) `Qwen3-4B` complementary full-depth reader, (C) authentic quantized target-model teacher-forced log-likelihoods (`b_c(x) = ell_c(x) / len(UTF8(x))`), (D) absent-twin-calibrated cross-encoder, (E) compiled B3 DP + shared-`F` evaluator speedup (`229s -> <25s/rot`).

---

## 6. Ordered Execution Runbook, CU Budget & Go/No-Go Gates

### 6.1 Phase Schedule & Spending Ceilings (`<= 510 CU` Initial Program / `1,963 CU` Reserve)

| Phase | Action & Key Deliverables | GPU CU Cap | Exit / Go-No-Go Gate |
|---|---|---:|---|
| **Phase 0** | Freeze `data_manifest.json`; patch `P0-R1..P0-R8` + FWL residual + new CLI flags (`--offline-only, --eval-bs, --micro-bs, --max-tr-l, --run-id, --require-drive`); `py_compile` + extended unit tests + step-20->40 forced-interruption resume test. | **0 CU** | All unit + interruption-equivalence tests PASS (`0` skipped rows). |
| **Phase 1** | Inspect live `6,000`-row T4 pilot `summary.json` (untouched `val` BA, `FGK` recall, `Q1` BA, reload parity); sweep `--eval-bs 4..24` on T4; qualify A100/L4 (`10+50` steps at `max_tr_l=320`). | **30 CU** | **GREEN**: Fused `val` BA `>= 45%`, Raw `>= 38%`, `FGK >= 25%`, `Q1 >= 32%`, strict reload `<1e-4` / min cos `>0.999`. **AMBER** (`35-45%` / `FGK 15-25%`): run 1 `18k`-row pilot (`~8 CU`, target `>= 52%` / `FGK >= 30%`). **RED** (`<35%` or any integrity fail): STOP & diagnose. |
| **Phase 2** | Launch full `243,475`-row `Qwen3-8B-Base` `Reader B` (`--pilot-rows 0 --loss-mode ce --ckpt-minutes 20`, 2-gen Drive ckpts) on qualified A100 (`~8.5h`), L4 (`~22.5h`), or Drive-resumed T4 (`~50.1h`). Monitor at steps `100, 380, 951, 1902, 2854, 3805`. | **200 CU** | Min useful: `val` BA `>= 65%`, `FGK >= 45%`, `Q1 >= 50%`, strict reload PASS. Strong: `val >= 75%`, `FGK >= 60%`. |
| **Phase 3** | Train deployable `modernbert_base` + `roberta_base` (`disjoint90_7_3`, `--skip-stage2-oof`, `--save-deployable`, richer `Z_white`) + verify `0-GPU` Markov tables. | **50 CU** | Compact pair `>= 56%` paired `m=1`, strict reload PASS, positive fusion lift with `Qwen3-8B`. |
| **Phase 4** | Run deployment-only + research 20-rotation Category-1 ablations (`D0..D12`) adding `singleton_all_te_rows` (`558` rows/rot) alongside `singleton_m1` (`31` rows/rot); conditionally execute Stage-2 twin continuation (`+0.50 pp` Uneven & `+2.0 pp` FGK gate) and/or 3rd reader. | **200 CU** | Every added stream/decoder beats simpler control on prompt-resampled paired CI with `0` Cat-2/3 leaks. |
| **Phase 5** | Update `export_kaggle_offline_weights_bundle.py` & `build_kaggle_offline_inference_notebook.py` (`stage_m_v1` manifest dispatch, Stage-M Qwen8B & custom BERT loaders, distinct `stage_m_spow75_unit_l2_rows`, Exact B3 DP, global `540m` deadline); full GPU offline rehearsal on `N = 0, 1, 3, 18, 54, 120, 126, 360, 4000`. | **30 CU** | Mounted bytes `< 12.0e9`, peak T4 VRAM `<= 11.5 GiB`, T4 runtime `<= 540 min`, raw-text notebook == reference predictions, real PyArrow `submission.parquet` readback PASS (`Internet Disabled`). |

### 6.2 Reference Post-Repair CLI Commands

- **Phase 2 (`Qwen3-8B-Base` Full Run — requires Phase-0 flags marked `*`)**:
  ```bash
  python scripts/colab_stage_m_qwen3_8b_qlora_270k.py \
    --backbone qwen3_8b --pool-mode reader_b --loss-mode ce --pilot-rows 0 \
    --ckpt-minutes 20 --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/q8b_full_ce \
    --train-csv /content/train.csv --out-dir /content/vox_full_results \
    --cache-dir /content/vox_full_cache --salami-slice-rows 18000 --seed 202607 \
    --max-tr-l 320 --eval-bs 12 --run-id q8b_ce_v1 --require-drive --offline-only   # *Phase-0 new flags
  ```
- **Phase 3 (Deployable Compact BERT Pair — requires Phase-0 catalog keys & flags)**:
  ```bash
  python scripts/colab_stage_m_bidirectional_large_backbone.py \
    --backbones modernbert_base,roberta_base --partition-mode disjoint90_7_3 \
    --pool-mode multilayer_roles --loss-mode ce --hard-mining-rounds 0 --skip-stage2-oof \
    --salami-slice-rows 18000 --seed 202607 --ckpt-minutes 20 \
    --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/bidir_base \
    --train-csv /content/train.csv --out-dir /content/vox_full_results \
    --cache-dir /content/vox_full_cache --offline-only --save-deployable
  ```
- **Phase 4 & 5 Verification**:
  ```bash
  python -m py_compile scripts/colab_stage_m_qwen3_8b_qlora_270k.py scripts/colab_stage_m_bidirectional_large_backbone.py scripts/evaluate_stage_m_90pct_breakthrough.py scripts/export_kaggle_offline_weights_bundle.py scripts/build_kaggle_offline_inference_notebook.py src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py
  python scripts/test_stage_m_qwen3_8b_qlora_270k.py
  python scripts/test_stage_m_bidirectional_large_backbone.py
  python scripts/evaluate_stage_m_90pct_breakthrough.py results/vox_v2_final_stage_m_q8b
  python scripts/export_kaggle_offline_weights_bundle.py
  python scripts/build_kaggle_offline_inference_notebook.py
  ```
