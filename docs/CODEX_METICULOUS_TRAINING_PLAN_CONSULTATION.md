# NameThatLLM VOX-V3 — Master Training Plan

**Stage M · December 30, 2026 · Engineering execution specification**

| Decision | Recommendation |
|---|---|
| Primary reader | `Qwen/Qwen3-8B-Base`, full-depth NF4 rsLoRA, Reader B |
| Complementary readers | Deployable `ModernBERT-base` and `RoBERTa-base` |
| CPU reader | Structural Markov, Poisson and character features |
| Decoder | Active-fold empirical Bayes, degree-calibrated Exact B3, selective twin refinement |
| Preferred training hardware | A100 for wall-clock speed, L4 for efficiency, Drive-resumed T4 as fallback |
| Primary optimization target | Category-1-clean Uneven `[4..16]` macro-BA |
| Secondary targets | Independent singleton BA, sampled `m=1`, `m=6`, `m=12`, `m=18`, twin recall |
| Deployment constraints | Internet disabled, mounted weights `<12 GB`, one T4, `≤540 minutes` |
| Remaining budget | Approximately **2,473 CU**, **$0 additional expenditure** |
| Immediate decision | **HOLD full-scale Qwen training pending pilot validation and release-blocker repairs** |

The 6,000-row pilot establishes that full-depth Qwen3-8B NF4 training is technically feasible on the T4. It does not yet establish that the resulting classifier is competitive. The next decision depends on its independent validation scores, checkpoint integrity and reproducible raw-text inference.

---

## Evidence conventions and source index

I directly inspected all eleven requested local files, additional training scripts, the evaluator, decoder implementations, historical experiment logs and offline bundle manifest. I performed no file modifications, Python execution, training, benchmarking or downloads.

The live Colab telemetry, remaining CU balance, GPU rates and previously verified forum intelligence are taken from your message. The local `results/vox_v2_final` directory does not currently contain the completed Stage M Qwen pilot summary or its validation scores.

**Evidence labels**

- **Measured** — recorded experimental result or supplied live telemetry.
- **Implemented** — current source-code behavior.
- **Derived** — arithmetic from recorded measurements or inspected code.
- **Proposed** — engineering specification, threshold or required implementation change.
- **Estimate** — unmeasured runtime, cost, memory or accuracy forecast.

All source references below use repository-relative paths and the inspected line numbering.

| Ref | Inspected source |
|---|---|
| N | [docs/VOX_NARRATIVE_GUIDE_AND_RESEARCH_LOG.md](docs/VOX_NARRATIVE_GUIDE_AND_RESEARCH_LOG.md) |
| R | [docs/results_log.md](docs/results_log.md) |
| B | [docs/BERT_VS_QWEN_BASE_MODEL_SELF_EVALUATION.md](docs/BERT_VS_QWEN_BASE_MODEL_SELF_EVALUATION.md) |
| BJ | [results/vox_v2_final/bert_vs_qwen_base_model_audit_summary.json](results/vox_v2_final/bert_vs_qwen_base_model_audit_summary.json) |
| M | [docs/STAGE_M_90PCT_BREAKTHROUGH_BLUEPRINT.md](docs/STAGE_M_90PCT_BREAKTHROUGH_BLUEPRINT.md) |
| MJ | [results/vox_v2_final/stage_m_90pct_breakthrough_summary.json](results/vox_v2_final/stage_m_90pct_breakthrough_summary.json) |
| A | [docs/CODEX_STAGE_M_AUDIT_AND_IDEAS.md](docs/CODEX_STAGE_M_AUDIT_AND_IDEAS.md) |
| C | [docs/CODEX_COURSE_CORRECTION_CONSULTATION.md](docs/CODEX_COURSE_CORRECTION_CONSULTATION.md) |
| Q | [scripts/colab_stage_m_qwen3_8b_qlora_270k.py](scripts/colab_stage_m_qwen3_8b_qlora_270k.py) |
| BI | [scripts/colab_stage_m_bidirectional_large_backbone.py](scripts/colab_stage_m_bidirectional_large_backbone.py) |
| K | [scripts/colab_stage_k_single_passage_reader.py](scripts/colab_stage_k_single_passage_reader.py) |
| KJ | [results/vox_v2_final/stage_k_openpool_single_reader_summary.json](results/vox_v2_final/stage_k_openpool_single_reader_summary.json) |
| E | [scripts/evaluate_stage_m_90pct_breakthrough.py](scripts/evaluate_stage_m_90pct_breakthrough.py) |
| BA | [scripts/evaluate_bert_vs_qwen_base_model_audit.py](scripts/evaluate_bert_vs_qwen_base_model_audit.py) |
| D | [src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py) |
| KD | [src/ntl_ext/stage_k_kaggle_uneven_batch_decoder.py](src/ntl_ext/stage_k_kaggle_uneven_batch_decoder.py) |
| LD | [src/ntl_ext/stage_l_unified_vox_v3_hyperopt.py](src/ntl_ext/stage_l_unified_vox_v3_hyperopt.py) |
| X | [scripts/export_kaggle_offline_weights_bundle.py](scripts/export_kaggle_offline_weights_bundle.py) |
| NB | [scripts/build_kaggle_offline_inference_notebook.py](scripts/build_kaggle_offline_inference_notebook.py) |
| BM | [results/kaggle_offline_bundle/vox_v3_offline_bundle_manifest.json](results/kaggle_offline_bundle/vox_v3_offline_bundle_manifest.json) |
| QT | [scripts/test_stage_m_qwen3_8b_qlora_270k.py](scripts/test_stage_m_qwen3_8b_qlora_270k.py) |
| BT | [scripts/test_stage_m_bidirectional_large_backbone.py](scripts/test_stage_m_bidirectional_large_backbone.py) |

---

# 1. Synthesis of every past attempt and root causes

## 1.1 The authoritative baseline

The current decision baseline is the **20-rotation Stage M scoreboard**, with the historical architectures evaluated under their respective evidence limitations.

### Verified Category-1 scoreboard

**Measured macro-BA, percentage points.** Columns are reordered by increasing practical context.

| System | `m=1` | `m=6` | Uneven | `m=12` | `m=18` |
|---|---:|---:|---:|---:|---:|
| M0 Legacy, prebaked | 53.99 | 62.53 | 68.45 | 69.46 | 77.63 |
| M0 Clean, naïve FWL | 53.89 | 61.39 | 67.20 | 68.09 | 76.17 |
| M1 Clean, affine LOO-EM | 53.89 | 63.04 | 67.81 | 68.67 | 76.17 |
| M2 Clean, Exact B3 | 53.89 | 62.83 | 67.81 | 68.54 | 76.17 |
| M3 Clean, EB + iterative LOO-EM | 60.11 | 67.67 | 71.66 | 71.39 | 79.15 |
| **M4 Clean, EB + Exact B3** | **60.11** | 67.79 | 71.60 | **71.47** | **79.24** |
| M4b Clean, hybrid | 60.11 | **67.80** | **71.75** | 71.42 | 79.21 |
| **M5 Clean, lean configuration** | **60.04** | **66.68** | **70.35** | **70.53** | **78.10** |

Sources: M:161–184, MJ:57–913.

M4 standard deviations are `7.54`, `3.79`, `2.52`, `2.70` and `1.70 pp` respectively. The singleton score is particularly noisy.

Three qualifications materially affect the training plan.

1. **The current M4 results contain no Stage M Qwen8B reader.** MJ:45–50 records `extra_stage_m_openpool_packs: []`, with Stage L H100 unary and edge artifacts also absent.
2. **M5 is a research configuration representing the lean deployment target.** Its score does not certify a working raw-text Kaggle notebook. The export and inference discrepancies remain consequential.
3. **The clean evaluator removes the major hidden-peer paths, but the inherited Stage K reader still carries the historical A5.2 normalization issue.** The replacement reader must eliminate that dependency before final certification.

### Distance from the target

| Layout | M4 BA | Gap to 90% | Fraction of current errors that must disappear |
|---|---:|---:|---:|
| Singleton | 60.11% | 29.89 pp | 74.93% |
| Sparse `m=6` | 67.79% | 22.21 pp | 68.95% |
| Uneven | 71.60% | 18.40 pp | 64.79% |
| Half `m=12` | 71.47% | 18.53 pp | 64.95% |
| Full `m=18` | 79.24% | 10.76 pp | 51.83% |

Derived using

\[
f_{\mathrm{required}}=\frac{0.90-A}{1-A}.
\]

This establishes the scale of the remaining problem. Small decoder adjustments alone cannot plausibly recover the required information.

---

## 1.2 Historical experiment and falsification ledger

Historical scores below retain their original experimental protocols. They should not be compared directly with the 20-rotation Stage M scoreboard.

| Attempt | Verified outcome | Root cause and Stage M constraint |
|---|---|---|
| Early Mirror-SupCon | Validation loss bottomed around epoch 11 before deteriorating through epoch 40. Early stopping improved the small-data probe to 25.56%. R:81–109 | Preserve independent selection prompts. Monitor actual generalization throughout training. |
| Joint CE + sibling SupCon | 44.44% validation, 44.88% with TF-IDF. Aggressive sibling margins gave 42.54%/41.67%. R:143–148 | Keep classification as the primary objective. Treat additional contrastive pressure as an ablation. |
| Truncated six-layer QLoRA | 27.92% direct, 41.08% after pool LDA, below frozen L5 at 44.59%. R:207–221 | Small-pool shallow adaptation can damage standalone features. Use full-depth adaptation and independent analytical heads. |
| Three-layer LoRA on 182k | 49.28% direct test, 50.72% LoRA-LDA, 55.73% blended with frozen L23. R:291–311 | Scale and complementary depth matter. Preserve multiple layer representations. |
| Raw LW-LDA | 39.62% validation, 39.07% test. N:108–114 | Transformer embeddings contain heavy-tailed prompt variance. Normalize before covariance estimation. |
| Raw OAS | Validation fell to 33.48%. N:113,435 | Avoid estimating shrinkage from untreated residual activations. |
| Signed-power and Woodbury | Test increased to 42.83%, +3.76 pp. N:114,405–406 | Retain signed-power geometry and explicit prompt nuisance models. |
| Full 270k naïve LDA | 53.22% validation, 54.48% test. N:115 | Access to more data alone does not eliminate prompt confounding. |
| Hard orthogonal topic stripping | 39.47% validation, 40.68% test. N:116,434 | Voice and topic overlap. Avoid irreversible orthogonal removal of author information. |
| Cross-view FWL and heteroscedastic PLDA | 59.36% validation, 58.78% test. N:117 | Use within-prompt normal equations, covariance shrinkage and multiple views. |
| In-sample PLDA fed to SupCon | Correcting leakage recovered 8.60 pp test BA. N:436 | All supervised downstream scores entering another learned stage must be cross-fitted. |
| Hard-contrastive XBM-4096 | 54.30% versus 49.82% test on the referenced 25k comparison. N:410 | Hard negatives contain useful information when isolated from evaluation and properly sampled. |
| Exemplar KV-cache reranking | −1.61 pp test. N:437 | Avoid conditioning passages on arbitrary exemplar topics. |
| Sinkhorn and prompt-shadow repulsion | Approximately 60–62% pointwise performance. N:118,411 | Weak mutual-exclusion interactions cannot replace reliable group identification. |
| Blind clustering + exact permanent | 59.36% → 77.63% validation. N:119,412 | Retain text-only clustering and explicit injective assignment. |
| Dual-band Qwen4B rsLoRA | Frozen + LoRA independent scoring improved 59.36% → 61.26%. N:413 | The adapter is useful, although the historical training coverage was partial. |
| Learned MoE routing | −0.73 pp validation and −0.90 pp test. Swap evidence compressed 8.17 → 5.49 nats. N:438 | Prefer calibrated monolithic fusion with a small number of predefined regimes. |
| SetVoice inside permanent | −3.95 pp. N:439 | Set-conditioned predictions already encode competition. Keep them out of the unary permanent. |
| Unnormalized additive scores | −2.90 pp. N:440 | Control overall logit scale separately from mixture weights. |
| Conditional Fisher and generative observers | Historical multi-observer fusion 81.36% test. N:415–416 | Preserve conditional evidence only when its incremental contribution survives deployment-equivalent tests. |
| 58-state structural Markov and Poisson | +0.44 pp validation, +0.72 pp test in the historical clade design. N:417 | Retain the CPU evidence as an inexpensive candidate stream. |
| Hodge and paired Fisher | 83.04% validation, 79.57% test, 81.48% over 1,242 unseen examples. N:419–421 | Use regularized, canonical pair orientation and regime-specific refinement. |
| Cross-passage twin attention | GLM/Flash swap improved 50.00% → 68.42%. N:239 | Test direct pair interactions when both rivals are observable. |
| Frozen value-free causal \(QK^\top\) | 65.79% GLM/Flash cross swap and 94.74% Fable/Kimi unary swap. N:239–244 | Preserve topology as a conditional specialist. Its unary classification strength is inadequate by itself. |
| Global addition of weak signals | −1.31 pp. N:442 | Require incremental OOF benefit before activating a modality. |
| Short-passage local Hodge | −1.17 pp Q1. N:443 | Protect short passages from unstable local permutation overrides. |
| Redundant hidden and attention channels | −0.58 pp. N:444 | Screen redundant features before increasing decoder dimensionality. |
| Higher-order word ontologies and Path-FWL | 42.90% full, 39.21% Uneven, 36.86% singleton standalone. N:378–386 | Keep the best deployable CPU stream. Additional ontology research has low demonstrated marginal return. |
| Bethe approximation | Toy permanent MAE 0.00777. BJ:19–23, BA:1102–1116 | Use Bethe for exploration. Certify final results with exact subset DP. |
| Exact B3 + EB | M4 gained 3.06 pp full, 4.40 pp Uneven and 6.21 pp singleton over M0 Clean. M:178–184 | Preserve active-fold analytical adaptation and improve the information supplied to it. |
| Current T4 Qwen8B pilot | 1.35 passages/s, 165 non-pad tokens/s, 8.075 GiB training VRAM. Live telemetry | A complete epoch requires durable multi-session training or a faster GPU. |

### Earlier LoRA results must be interpreted correctly

The historical `270k` dual-band artifact did not involve 270,528 gradient-trained examples in each band.

[results/vox_v2_final/lora_270k_summary.json](results/vox_v2_final/lora_270k_summary.json), lines 5–29, records:

- Band A, layers 2–5, **35,873 training passages**.
- Band B, layers 20–23, **23,911 training passages**.

The historical 57.57% singleton Qwen result therefore cannot establish a full-depth Qwen accuracy ceiling.

---

## 1.3 Why the compact BERT readers remain essential

### Independent single-passage comparison

| Reader | Parameters | BA | Q1 | Q4 |
|---|---:|---:|---:|---:|
| ModernBERT-base + RoBERTa-base | 0.274B | **57.83%** | **46.21%** | 66.61% |
| Compact pair + fold adaptation | 0.274B | 57.76% | 45.43% | 67.01% |
| Qwen3-4B partial rsLoRA | 4B | 57.57% | 45.59% | **67.48%** |
| ModernBERT-base | 0.149B | 56.33% | 45.34% | 65.11% |
| RoBERTa-base | 0.125B | 55.18% | 42.98% | 66.90% |
| Frozen Qwen8B + Gemma9B | 17B | 53.74% | 40.81% | 59.48% |
| Frozen Qwen8B | 8B | 52.20% | 40.04% | 59.56% |
| Frozen Qwen4B IndMLP | 4B | 50.72% | 39.36% | 60.88% |
| Frozen Qwen4B 25,600-D PLDA | 4B | 46.44% | 43.85% | 54.27% |

Sources: B:50–71, BJ:63–2601.

The audit's full-passage singleton protocol differs from the sampled singleton layout used in Stage M. In particular, `57.83%`, `62.88%` and `60.11%` refer to different scoring configurations and sampled populations.

### Lab-specific complementarity

| Lab or clade | BERT pair | Qwen4B rsLoRA | Difference, BERT minus Qwen |
|---|---:|---:|---:|
| Anthropic | 70.01% | 63.43% | +6.58 pp |
| Google | 59.03% | 58.83% | +0.20 pp |
| OpenAI | 59.19% | 56.87% | +2.32 pp |
| Qwen | 70.81% | 77.10% | −6.29 pp |
| Moonshot | 41.45% | 51.13% | −9.68 pp |
| ZAI | 23.31% | 35.56% | −12.25 pp |
| Fable/GLM/Kimi | 33.88% | 37.27% | −3.39 pp |
| Claude Opus/Sonnet | 75.65% | 72.58% | +3.07 pp |

Source: B:73–91.

Qwen3-8B is documented with a 151,936-entry vocabulary in [scripts/colab_stage_h1_frontier_8b_9b_open_pool.py](scripts/colab_stage_h1_frontier_8b_9b_open_pool.py):8.

The likely explanation involves multilingual tokenization, pretraining exposure and causal representations. The measured lab differences support complementarity. They do not independently prove tokenization is the causal mechanism.

### Residual diversity

| Pair | Difficulty-residual true-label log-likelihood correlation |
|---|---:|
| Qwen8B PLDA / Gemma9B PLDA | +0.6440 |
| ModernBERT / RoBERTa | +0.3053 |
| BERT / Qwen4B IndMLP | −0.0692 |
| BERT / Qwen4B rsLoRA | −0.0807 |
| BERT / Qwen4B PLDA | −0.4501 |
| BERT / symbolic word ontology | −0.4005 |

Sources: B:156–167, BJ:7671–7757, BA:2262–2267.

These are correlations after removing the shared per-passage mean log-likelihood. They are different from binary correctness correlations, which remain positive for several of the same pairs.

**Measured oracle union**

- Full `m=18`: **85.14%**, 11,155 pooled predictions.
- Uneven: **79.45%**, 6,261 pooled predictions.
- Independent BERT versus Qwen4B IndMLP: **66.58%**.

Sources: B:169–187, BJ:8757,8950–8962.

An oracle knows which reader was correct. The union measures recoverable diversity under an ideal selector. It is not an achievable ensemble score estimate.

### Hardware ROI

The audit reports

\[
\frac{65.42-100/18}{0.72}
\approx83.15\text{ excess BA pp per GB}.
\]

This is the origin of the approximately **83.2 pp/GB** figure.

BJ:9153–9169 and BA:2361–2373 show that the VRAM and timing inputs were supplied as hardware assumptions in the evaluation script. The underlying accuracy is measured. The ROI is a derived planning metric.

---

## 1.4 Why 25,600-dimensional FWL worked

The matched Qwen tests isolate the change.

| Representation | Singleton | Uneven | Full |
|---|---:|---:|---:|
| BERT 18-D unary | 62.88% | 65.42% | 71.84% |
| Qwen4B 18-D unary | 58.62% | 62.54% | 70.37% |
| Qwen4B 25,600-D linear FWL | 58.62% | **67.87%** | **75.83%** |
| BERT 216-D whitening + twins | 62.51% | 65.99% | 71.94% |

Source: B:97–122, BJ:7032–7050.

The Qwen FWL intervention produced:

- Singleton: `0.00 pp`.
- `m=6`: `+2.17 pp`.
- Uneven: `+5.33 pp`, 20/20 wins.
- `m=12`: `+5.35 pp`.
- Full: `+5.46 pp`, 20/20 wins.

The representation model is

\[
z_i=\mu_{y_i}+u_g+\epsilon_i.
\]

Subtracting the observed group centroid gives

\[
z_i-\bar z_g
=
\mu_{y_i}-\bar\mu_{S_g}
+\epsilon_i-\bar\epsilon_g.
\]

The common prompt term cancels. The remaining class-subset mean depends on which generators are observed. This dependency motivates the Exact B3 correction.

The historical Qwen representation supplied ten `2,560-D` layer-role views, with multiple length regimes and additional paired projections. The compact BERT representation supplied only 216 whitened coordinates.

**Stage M constraint:** preserve substantially richer independent hidden representations for every reader. Evaluate the same analytical decoder on matched representations before attributing an improvement to backbone architecture.

---

## 1.5 The remaining twin bottleneck

### Measured M4 clade and individual recalls

| Class or clade | Singleton | Uneven | Full |
|---|---:|---:|---:|
| **Fable_GLM_Kimi** | **36.85%** | **47.14%** | **51.30%** |
| `claude-fable-5` | 25.93% | 37.88% | 42.44% |
| `glm-5.3` | 36.11% | 38.71% | 41.61% |
| `glm-5.3-flash` | 42.11% | 50.74% | 48.71% |
| `kimi-k3` | 43.24% | 61.22% | 72.42% |
| `gemini-3.7-flash` | 39.39% | 59.94% | 68.39% |
| `gemini-3.8-flash` | 61.11% | 69.23% | 74.68% |

Source: MJ:1957–2101.

The full-group mutual confusion counts include:

- GLM versus GLM-Flash: `317`.
- Fable versus GLM: `310`.
- Fable versus GLM-Flash: `228`.
- Gemini 3.7 versus 3.8: `255`.

MJ:1966–1972.

The four-class Fable/GLM/Kimi group accounts for a maximum recoverable

\[
\frac{4(100-51.30)}{18}=10.82\text{ pp}
\]

at full multiplicity.

Perfecting those four classes alone would barely reach the full-group 90% target. At Uneven, even perfecting them would recover only

\[
\frac{4(100-47.14)}{18}=11.75\text{ pp},
\]

leaving approximately `6.65 pp` of the target gap.

These are approximate reconstructions using pooled clade recalls against rotation-mean BA.

**Conclusion:** Stage M requires general unary improvement alongside twin discrimination. A twin-only training strategy cannot close the Uneven gap.

---

# 2. Target deployable model portfolio

## 2.1 Production architecture

```text
Shuffled test_df[id, text]
           │
           ├── Sanitization and stable row-index mapping
           │
           ├── CPU structural / Markov / Poisson extraction
           ├── Blind AdaptiveDegreePromptClusterer
           │
           ├── Qwen3-8B NF4 + rsLoRA Reader B
           │       └── unary logits, independent views, Fisher pairs
           │
           ├── ModernBERT-base custom reader
           ├── RoBERTa-base custom reader
           │
           └── Optional validated complementary reader
                       │
             Frozen normalization and calibration
                       │
             Degree-calibrated analytical EB
                       │
              Exact B3 subset permanent
                       │
              Gated twin/Hodge refinements
                       │
              Macro-BA utility decoding
                       │
              submission.parquet[id, model]
```

Every neural model loads sequentially. Its outputs move to CPU before releasing its GPU allocations.

The production system must reconstruct every required feature directly from unseen text.

---

## 2.2 Mounted disk, VRAM and inference budgets

An exact measured Kaggle T4 resource table cannot yet be supplied for the proposed architecture because the serialized Stage M weights and complete offline implementation do not exist in the inspected workspace.

The following table gives **explicit engineering ceilings** for admission to the portfolio. These are enforceable budgets, with historical measurements separated from estimates.

### Proposed 4,000-row resource envelope

| Component | Mounted disk ceiling, decimal GB | Peak live GPU ceiling, GiB | T4 time ceiling | Evidence |
|---|---:|---:|---:|---|
| Qwen3-8B serialized NF4 base | 6.50 | 12.5 including adapter | 90 min including extraction | Live T4 pilot measured 7.819 GiB evaluation |
| Qwen adapter, custom head, tokenizer, analytical pack | 0.50 | Included above | Included above | Proposed allocation |
| ModernBERT-base complete reader | 0.40 | 4.0 | 8 min | Historical weights 290.1 MB |
| RoBERTa-base complete reader | 0.35 | 4.0 | 7 min | Historical weights 243.6 MB |
| Structural Markov, Poisson and character tables | 0.15 | 0 | 5 min | Proposed ceiling |
| EB, Fisher, normalization, DP and decoder assets | 0.20 | 0 | 25 min | Proposed ceiling |
| Startup, dependency checks, initialization | — | Within component ceilings | 20 min | C:2021–2051 |
| **Core portfolio** | **8.10** | **12.5 maximum sequential** | **155 min** | Proposed |
| Optional Qwen3-4B NF4 complete reader | 3.40 | 10.0 | 120 min | Proposed conditional ceiling |
| **Expanded portfolio** | **11.50** | **12.5 maximum sequential** | **275 min** | Proposed |
| Remaining margin | **0.50** | Approximately 2.86 on supplied T4 | **265 min** | Derived |

Relevant evidence: KJ:40–48,82–84,99–106,141–152, B:189–200, C:714–753,1939–1974,2021–2051.

The disk budget uses decimal bytes. Acceptance requires the actual mounted model asset total to satisfy

\[
\sum_f \operatorname{size}(f)<12,000,000,000.
\]

The maximum GPU allocation is measured separately in GiB.

### Important disk constraint

Qwen3-8B contains approximately 8.2 billion parameters. The idealized four-bit storage floor is

\[
8.2\times10^9\times0.5=4.10\text{ GB}.
\]

The input embedding alone contains

\[
151,936\times4,096=622,329,856
\]

parameters. C:714–735 derives approximately `5.85 GiB` for an illustrative configuration retaining FP32 embeddings and quantizing the remaining parameters.

A serialized NF4 model also needs quantization metadata, unquantized modules and compatible model configuration.

**Mandatory:** serialize and verify a compact inference-compatible NF4 base. Mounting the full FP16 checkpoint and requesting `load_in_4bit=True` still consumes the full mounted checkpoint size.

Sequential loading reduces peak GPU memory. It does not reduce mounted disk consumption.

### Historical offline budget limitations

BM:77–96 records a historical `11.44 GB` and `22-minute` portfolio. X:1488–1523 writes those timing constants directly. A:444–465 identifies the timing as an estimate.

The current notebook defaults to `wallclock_budget_min=42.0` at NB:2190. Its principal admission check protects only the cross-encoder at NB:2256–2263.

Replace that with a global nine-hour deadline and remaining-time checks before each optional component.

---

## 2.3 Solving the T4 training wall

### Pilot telemetry

| Metric | Measured |
|---|---:|
| GPU | Tesla T4 |
| GPU capacity | 15.36 GiB |
| Successful training rows | 6,000 |
| Effective optimizer steps | 94 |
| Non-pad tokens | 734,009 |
| Training loss | 2.1607 |
| Running training accuracy | 27.33% |
| Throughput | 1.35 passages/s |
| Token throughput | 165 non-pad tokens/s |
| Training VRAM | 8.075 GiB |
| Evaluation VRAM | 7.819 GiB |
| Nonfinite / overflow / OOM | 0 / 0 / 0 |

Source: supplied live telemetry.

### Derived full-pass requirements

Mean useful training length:

\[
734009/6000=122.335\text{ tokens per passage}.
\]

Estimated useful tokens at `243,475` training rows:

\[
243475\times122.335\approx29.79\text{ million}.
\]

At measured passage throughput:

\[
T_{\mathrm{train}}
=
\frac{243475}{1.35\times3600}
=
50.10\text{ hours}.
\]

Using your approximately 76-minute elapsed pilot:

\[
\frac{76}{60}\times\frac{243475}{6000}
=
51.40\text{ hours}.
\]

The planning range of **50–54 hours** is justified before extraction, servicing interruptions and additional checkpoint overhead.

At `2.17 CU/hour`:

\[
50.10\times2.17=108.72\text{ CU},
\]

\[
54\times2.17=117.18\text{ CU}.
\]

The fundamental problem is session durability and elapsed time. The available CU balance can comfortably support one well-controlled full run.

---

## 2.4 GPU-tier decision policy

The current trainer selects configuration from detected GPU capacity.

| Detected VRAM | Effective batch | Microbatch | Evaluation batch | Training cap |
|---|---:|---:|---:|---:|
| `<20 GiB` | 64 | 2 | 4 | 320 |
| `20–<35 GiB` | 64 | 4 | 8 | 384 |
| `35–<65 GiB` | 64 | 8 | 16 | 384 |
| `≥65 GiB` | 64 | 16 | 32 | 512 |

Implemented at Q:1526–1533.

Q:1481–1492 selects BF16 when CUDA capability major version is at least eight, otherwise FP16.

### Proposed allocation scenarios

L4 and A100 throughputs below are **engineering scenarios**, pending measurement on the identical training workload.

| GPU | CU/hour | Throughput scenario | Hours for 243,475 | Training CU |
|---|---:|---:|---:|---:|
| T4 | 2.17 | 1.35 measured | 50.10 | 108.72 |
| L4 | 4.82 | 2.5/s estimated | 27.05 | 130.40 |
| L4 | 4.82 | 3.0/s estimated | 22.54 | 108.66 |
| L4 | 4.82 | 4.0/s estimated | 16.91 | 81.50 |
| A100 | 13.08 | 6.0/s estimated | 11.27 | 147.44 |
| A100 | 13.08 | 8.0/s estimated | 8.45 | 110.58 |
| A100 | 13.08 | 10.0/s estimated | 6.76 | 88.46 |
| A100 | 13.08 | 12.0/s estimated | 5.64 | 73.72 |

Formula:

\[
T=\frac{N}{3600p},\qquad CU=T\,c_{\mathrm{hour}}.
\]

These figures exclude startup and extraction.

### CU break-even throughput

To match the measured T4's cost per training passage:

\[
p_{\mathrm{new}}
\ge
1.35\frac{c_{\mathrm{new}}}{2.17}.
\]

Therefore:

- **L4:** at least `3.00 passages/s`.
- **A100:** at least `8.14 passages/s`.

To complete the training partition within 12 hours:

\[
p\ge\frac{243475}{12\times3600}=5.64/s.
\]

### Recommended GPU selection

1. Request an A100 for the primary full-depth reader.
2. Run a bounded throughput qualification with identical `320`-token settings.
3. Prefer the A100 at `≥8.14/s`.
4. Accept `6–8.14/s` when elapsed time is more valuable than the additional CU cost.
5. Prefer an L4 at `≥3.00/s` when the A100 is unavailable.
6. Continue with a durable T4 run when neither faster tier is available.

**Proposed qualification protocol:** 10 warmup optimizer steps followed by 50 measured steps, identical row IDs, crops, precision-appropriate implementation and effective batch. Record useful tokens/s, padding ratio, allocated and reserved VRAM, cumulative successful examples and wall-clock CU.

A faster GPU must initially use the same sequence cap. The current automatic increase to 384 or 512 tokens changes the workload and confounds hardware comparisons.

---

## 2.5 Sequence bucketing, packing and extraction optimization

### Existing implementation

Q:1122–1162 already performs:

- One randomized crop per example.
- Tokenization before microbatch assembly.
- Stable length sorting inside the effective batch.
- Right padding rounded upward to a multiple of eight.
- Microbatch loss weighting by actual example count.

Q:1341–1399 already performs global length sorting, inference-mode extraction and automatic evaluation batch halving.

### Proposed optimization order

| Priority | Change | Acceptance criterion |
|---|---|---|
| 1 | Increase `eval_bs` experimentally | Higher sustained useful tokens/s within memory and parity limits |
| 2 | Cache tokenized evaluation inputs and lengths | Identical token IDs and restored output order |
| 3 | Release optimizer and training references before extraction | Verified reduction in allocated and reserved VRAM |
| 4 | Test train microbatch 4 on T4 | Higher useful tokens/s, zero coverage failures |
| 5 | Increase training bucketing window beyond 64 rows | Lower padding ratio without changing sampled training distribution |
| 6 | Implement variable-length packing | Only after attention isolation tests pass |
| 7 | Evaluate 320→384 curriculum | Independent BA improvement sufficient to justify additional tokens |

The current evaluation allocation is approximately

\[
7.819/15.36=50.91\%.
\]

Nominal unused memory is `7.541 GiB`. This is promising, although the relationship between batch size and total VRAM is nonlinear.

### T4 extraction sweep

**Proposed new override:** `--eval-bs`.

Test in this order:

```text
4 → 8 → 12 → 16 → 24 → 32
```

At each candidate:

- Use a fixed representative subset containing short, median and maximum-length passages.
- Include tail windows.
- Record peak allocated and reserved memory.
- Require peak reserved memory `≤13.5 GiB` as a proposed safety threshold.
- Compare raw logits and extracted views against the reference.
- Select the fastest passing configuration.
- Retain existing OOM backoff.

For reproducibility, compare the final chosen inference batching policy against the identically batched reference. Separately evaluate batch-size invariance, since mixed-precision kernels can produce small numerical changes.

### Existing extraction memory issue

Q:1609–1613 executes:

```python
del opt, sched, scaler
```

However, `AtomicTrainState` retains references to the optimizer, scheduler, scaler and model through Q:1567–1575.

The state can therefore continue retaining GPU resources. Similarly, deleting `model` and `base_mod` at Q:1672 may leave the original network referenced by `st` during fresh-model reload.

**Required repair:** finish checkpointing, preserve scalar telemetry, release all training-state references and optimizer parameter lists, then verify live CUDA memory before extraction and again before reloading the model in a fresh process.

### Packing restriction

Do not use naïve concatenation of unrelated passages.

Any proposed packed training implementation requires:

- Block-diagonal causal attention.
- Reset position IDs for each passage.
- Independent last-token positions.
- Segmented means and attention pooling.
- Independent classification losses.
- Equality against unpacked reader outputs under deterministic test settings.

Packing remains a conditional optimization. Existing dynamic padding is the reference implementation.

---

## 2.6 Qwen8B versus Qwen4B and optional readers

| Candidate | Decision | Rationale |
|---|---|---|
| Qwen3-8B-Base | **Primary** | Strongest available causal training hypothesis with a demonstrated feasible T4 pilot |
| Qwen3-4B-Base | **First fallback and conditional second causal reader** | Lower storage and likely lower training cost, with useful historical representation evidence |
| ModernBERT-large | Low priority | Forum comparison recorded 0.528 versus 0.589 for base. M:31–33 |
| DeBERTa-v3-large | Conditional | Potentially useful bidirectional diversity, with additional numerical and deployment complexity |
| Gemma-2-9B | Conditional substitution | Different lineage, but frozen Qwen8B/Gemma9B residual correlation was +0.644 |
| Llama-3.1-8B | Research candidate | No equivalent implemented Stage M recipe or measured local evidence identified |
| Qwen2.5-14B | Standalone replacement experiment | High mounted storage pressure alongside 8B |
| Authentic generator likelihoods | Conditional research | Potentially valuable, subject to actual compatible checkpoint availability and offline limits |

Q:100–128 currently supports `qwen3_8b`, `qwen25_14b` and `gemma2_9b`.

**Qwen3-4B is not presently an accepted Stage M backbone flag.** Add it explicitly before attempting a matched experiment.

### Qwen4B training comparison

**Proposed estimate:** if the full-depth 4B model achieves `2.0–3.0 passages/s` on T4:

\[
T_{4B}=22.54–33.82h,
\]

\[
CU_{4B}=48.92–73.39.
\]

These are scenario calculations. The historical dual-band speed cannot establish full-depth 4B throughput.

Compare models using:

\[
ROI_{\mathrm{train}}=
\frac{\Delta BA_{\mathrm{Uneven}}}{CU_{\mathrm{training}}},
\]

\[
ROI_{\mathrm{infer}}=
\frac{\Delta BA_{\mathrm{Uneven}}}
{\text{incremental inference minutes}}.
\]

Measure both as paired changes to an identical compact-reader baseline.

**Proposed additional-reader admission gate**

- At least `+0.50 pp` paired Uneven BA.
- At least `+2.0 pp` Fable/GLM/Kimi recall or Gemini pair recall.
- No decline exceeding `0.50 pp` in full-group or independent singleton BA.
- Positive marginal contribution after recalibrating the entire portfolio.
- Actual mounted size below the limit.
- Successful offline T4 rehearsal within the global deadline.

A model with strong standalone BA can still be rejected for redundant errors.

---

# 3. Exact data, partitioning, decontamination and cropping

## 3.1 Immutable data contract

The intended training source is:

```text
crtproduction/name-that-llm-open-pool
Version 23
Expected cleaned rows: 270,528
Competition rows: 2,699
Competition prompts: 150
Classes: 18
```

The pool version and absence of a larger verified clean source come from your supplied intelligence. KJ:2–9 confirms historical use of 270,528 cleaned examples.

### Current purification behavior

Q:1274–1323, `load_or_bootstrap_open_pool_270k`:

1. Reuse `pool_stage_m_purified_270k.parquet` or the Stage L equivalent if accepted.
2. Otherwise locate `ntl_open_pool.parquet`.
3. Require non-null text with more than 20 characters.
4. Keep only the official 18 models.
5. Remove `flag_near_train_prompt` when present.
6. Remove `flag_train_prompt_regen` when present.
7. Restrict `kimi-k3` to `gen_reasoning == "high"` when available.
8. Sort descending by `match_weight` when available.
9. Deduplicate by `(prompt_canon, model)`.
10. Remove normalized competition text matches.
11. Deduplicate normalized pool text.

Q:135–136 defines normalized text as stripped, lowercased text with consecutive whitespace collapsed to one space.

This normalization is for duplicate detection. Preserve the original text for neural training.

### Required improvements

The current warm-cache acceptance permits any qualifying file containing at least 200,000 rows. It does not enforce version 23, an immutable fingerprint or exactly 270,528 rows.

The current fallback also calls `kagglehub.dataset_download` at Q:1301 without pinning the source version.

**Required new data manifest**

```text
dataset_name
dataset_version
raw_parquet_sha256
purified_parquet_sha256
purification_code_sha256
competition_text_digest
class_order
raw_row_count
clean_row_count
rejections_by_reason
total_prompt_count
singleton_prompt_count
multi_model_prompt_count
prompt_degree_histogram
per_class_counts
pair_cooccurrence_counts
split_seed
split_membership_hashes
```

Require all 153 unordered class-pair counts.

A:691–715 identifies conflicting historical prompt totals of 44,054 and 59,557. KJ:7 records the latter. Do not assume the difference consists entirely of singleton prompts until the manifest confirms it.

Fail closed on an unrecognized dataset fingerprint or unexplained count change.

---

## 3.2 Prompt-disjoint 90/7/3 partition

Use `partition_open_pool_3way` at Q:212–302.

Current behavior:

- Group by `prompt_canon`.
- Allow at most one response per model per prompt.
- Remove duplicate normalized responses and responses matching competition text.
- Sort prompts by decreasing class coverage and canonical prompt.
- Apply `np.random.default_rng(202607)`.
- Assign the first rounded 3% of shuffled prompts to validation.
- Assign the next rounded 7% to head fitting.
- Assign all remaining prompts to neural training.

| Partition | Purpose | Nominal rows |
|---|---|---:|
| `train` | Neural SGD | 243,475 |
| `head_fit` | Analytical readout, calibration, paired Fisher | ≈18,937 |
| `val` | Independent reader evaluation and stage decisions | ≈8,116 |
| `comp` | Competition-side analytical CV and exported diagnostic arrays | 2,699 |

The exact split is by prompts. Row counts can differ from these nominal fractions. Record the actual counts returned by `partition_open_pool_3way`.

### Required assertions

\[
P_{\mathrm{train}}\cap P_{\mathrm{head}}=
P_{\mathrm{train}}\cap P_{\mathrm{val}}=
P_{\mathrm{head}}\cap P_{\mathrm{val}}=\varnothing.
\]

Additionally require:

- Zero normalized text overlap among partitions.
- Zero normalized competition-text overlap.
- No unresolved near-train prompt contamination flags.
- No duplicate `(prompt_canon, model)` pairs.
- All 18 classes represented in each partition.
- Stable class order across every artifact.
- Sufficient pair support for every learned specialist.

Q:282–284 already asserts the prompt-disjoint conditions.

### Critical distinction concerning full coverage

With permanent 90/7/3 separation, a single neural model receives SGD on approximately 243,475 examples.

The remaining examples contribute to head fitting and independent evaluation. Calling that configuration a 270,528-row SGD run would be inaccurate.

For full-pool neural coverage, use the controlled final-refit procedure in Section 4.6.

---

## 3.3 Competition-side data rules

The historical competition split is implemented in [src/ntl_ext/config_data.py](src/ntl_ext/config_data.py):249–266.

| Partition | Prompts | Reference row count |
|---|---:|---:|
| `tr_r` | 81 | 1,457 |
| `va_r` | 38 | 684 |
| `te_r` | 31 | 558 |

The reference counts correspond to the documented split. One missing class response in the full corpus can change exact row counts across rotations.

The implementation performs two grouped splits using `test_size=0.25` and `test_size=0.268`.

### Permitted competition-side use

- Fit analytical EB means and covariance structures on the active `tr_r`.
- Estimate regularized temperature and fusion parameters.
- Fit narrow, cross-fitted pair calibration.
- Evaluate registered decoder alternatives on `va_r`.
- Report results on `te_r`.
- After model selection is frozen, refit permitted analytical deployment parameters using all available labeled competition training prompts.

### Excluded use

- Neural gradient training on `train.csv`.
- LoRA competition-side adaptation.
- Competition-trained Stage-2 neural heads.
- Training hard-negative queues from validation or test classifications.
- Fitting a universal normalization from all 2,699 responses before rotation.
- Supplying true prompt identities to inference.

The recorded forum result is `0.793 → 0.764`, a `−2.9 pp` fresh-text degradation after competition-side gradient training. M:35–37 and C:1360–1362.

BI:1892–2054 contains the competition-domain Stage-2 neural routine. Disable it in the replacement training path.

---

## 3.4 Natural text and Q1 crop distribution

### Implemented Stage M crop

Q:147–170, `maybe_byte_preserving_crop_70_10_10_10`.

| Crop | Probability | Construction |
|---|---:|---|
| Natural | 70% | Untouched text before token cap |
| Opening | 10% | Original substring containing first sampled words |
| Interior | 10% | Random original substring |
| Closing | 10% | Original substring containing final sampled words |

Crop length is sampled inclusively from 36–72 whitespace-delimited words.

If the original passage contains fewer words than the sampled target, it remains natural.

The implementation preserves indentation, internal whitespace, punctuation, Markdown and newlines through substring selection.

### Training-window correction

The current code tokenizes training passages with truncation at Q:1128. Evaluation uses a different head-tail construction.

**Proposed change for naturally long training examples:**

- First apply the existing 70/10/10/10 policy.
- Tokenize the resulting passage without truncation.
- If its length exceeds the active training cap, select the opening window with probability `0.65` and closing window with probability `0.35`.
- Keep one training example per selected pool row.
- Preserve token positions and attention masks under the selected window.

This matches the expected evaluation weighting without doubling training compute.

### Evaluation window contract

Q:1326–1411:

| Passage token length | Inference behavior |
|---|---|
| `≤384` | Single complete extraction |
| `385–408` | First 384 tokens |
| `>408` | First 384 and final 384 tokens |

For long passages:

\[
S=0.65S_{\mathrm{head}}+0.35S_{\mathrm{tail}},
\]

\[
P=0.65P_{\mathrm{head}}+0.35P_{\mathrm{tail}},
\]

\[
V_k=0.65V_{k,\mathrm{head}}+0.35V_{k,\mathrm{tail}}.
\]

Apply the same aggregation to every exported view before whitening and downstream calibration.

For bidirectional encoders, construct windows with their required boundary tokens intact.

### Quartile reporting

The repository uses multiple quartile definitions. Preserve all three separately.

1. Historical word quartiles from B:177–180:
   - Q1 `≤63 words`.
   - Q2 `64–119`.
   - Q3 `120–189`.
   - Q4 `≥190`.
2. New reader token-length quartiles computed from independent Open Pool validation at Q:1697–1702.
3. Rotation-specific word cuts fitted on `tr_r` at E:2418.

The historical Hodge thresholds of 95 and 155 tokens are separate regime gates. They must not silently replace word quartiles.

---

## 3.5 Batching and twin classes

The official class order and pair definitions are implemented at Q:66–98.

| Clade | Integer IDs | Pair count |
|---|---|---:|
| Fable/GLM/Kimi | `(0,9,10,16)` | 6 |
| Claude Opus/Sonnet | `(1,2,3,4)` | 6 |
| Gemini | `(5,6,7,8)` | 6 |
| GPT | `(11,12,13,14,15)` | 10 |
| Qwen | `17` | 0 |
| **Total** | | **28** |

### Stage 1, CE

Use the current prompt-shuffled salami scheduler as the reference. Q:305–345 shuffles prompt groups and fills effective batches, potentially splitting a group at batch boundaries.

Within each effective batch, length sorting improves efficiency.

This is valid for independent CE. The loss does not depend on whether two siblings occupy the same microbatch.

Preserve natural class frequencies. Avoid unconditional Fable/GLM/Kimi oversampling.

### Stage 2, pair-sensitive training

An effective batch of 64 accumulated examples does not create a joint differentiable batch of 64 examples.

With microbatch two, ordinary length sorting can separate the intended sibling pairs.

For pair-dependent objectives, construct explicit same-prompt pair units before microbatch packing. Keep both members in the same forward graph, or implement a verified gradient-caching mechanism.

Use the natural CE stream for unbiased classification. Add specialist updates separately and calibrate against an independently sampled natural distribution.

---

# 4. Per-model training recipes

## 4.1 Qwen3-8B-Base Reader B

### Exact current baseline

| Parameter | Value | Source |
|---|---|---|
| Backbone | `Qwen/Qwen3-8B-Base` | Q:100–109 |
| Model loader | `AutoModel` | Q:1443,1499 |
| Quantization | Four-bit NF4, double quantization | Q:1487–1492 |
| LoRA | Rank-stabilized | Q:1513–1521 |
| Rank | 16 | Q:105 |
| Alpha | 24 | Q:106 |
| Scaling | \(24/\sqrt{16}=6\) | C:1328–1339 |
| LoRA dropout | 0.04 | Q:1517 |
| Bias | `none` | Q:1518 |
| Adapted modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Q:1519 |
| Adapted depth | All matching backbone layers | Q:1513–1521 |
| Gradient checkpointing | Enabled, non-reentrant | Q:1510–1512 |
| Reader | `reader_b` | Q:1417 |
| Layer indices | 24, 30, 36 on 36-layer model | Q:139–144 |
| Hidden width | 4,096 | C:718 |
| Projection width | 512 per selected layer | Q:824 |
| Embedding width | 768 | Q:825 |
| Effective batch | 64 | Q:1526–1533 |
| T4 microbatch | 2 | Q:1533 |
| T4 evaluation batch | 4 | Q:1533 |
| Training cap | 320 T4 | Q:1533 |
| Evaluation cap | 384 | Q:1615–1618 |
| Optimizer | PyTorch AdamW | Q:1544–1549 |
| LoRA LR | `6e-5` | Q:107 |
| Head LR | `2e-4` | Q:108 |
| Weight decay | 0.02 eligible parameters | Q:1535–1549 |
| Non-decay | 1-D, bias, norm, prototypes, scale and attention query parameters | Q:1539 |
| Gradient norm clipping | 1.0 | Q:1192 |
| FP16 scaler initial scale | 4,096 | Q:1561 |
| Label smoothing | 0.015 | Q:1573 |
| Initial loss | 100% CE | Q:945–956 |
| Warmup | 5%, minimum ten steps | Q:1556 |
| Schedule | Cosine decay to 10% LR | Q:1557–1560 |
| Seed | 202607 | Q:1427 |
| Salami target | 18,000 examples | Q:1426 |
| Checkpoint interval | 20 minutes and slice end | Q:1238–1243,1421 |
| Epochs | One pass through the training partition | Q:1551–1581 |
| EMA | Absent | Q:1535–1581 |

Do not reuse the earlier blueprint's rank 32 configuration or `[12,24,36]` layer prescription. M:121 describes an older design superseded by the current trainer.

### Required reproducibility improvement

The current entry point initializes the NumPy generator with the configured seed. Explicit global PyTorch initialization seeding is absent in the inspected training script.

Before constructing LoRA and custom-head parameters, initialize and record the CPU and CUDA RNG seeds. Persist every model and tokenizer revision.

---

## 4.2 Exact Reader B architecture

`CausalSelectiveHookReader`, Q:808–942.

For a 36-layer model, the reader registers selective hooks at layers 24 and 30 and obtains the final hidden state from `out.last_hidden_state`.

It calls the backbone with:

```python
output_hidden_states=False
use_cache=False
```

This avoids materializing every transformer layer for extraction.

For selected layer \(l\):

\[
H'_l=W_l\operatorname{LN}_l(H_l),
\qquad H'_l\in\mathbb R^{T\times512}.
\]

Compute:

\[
v_{l,\mathrm{last}}=H'_l[T_{\mathrm{valid}}-1],
\]

\[
v_{l,\mathrm{mean}}
=
\frac{\sum_t m_tH'_{l,t}}{\sum_t m_t},
\]

\[
a_{l,t}=
\operatorname{softmax}_t(q_l^\top H'_{l,t}),
\]

\[
v_{l,\mathrm{att}}=\sum_ta_{l,t}H'_{l,t}.
\]

Padding is masked before attention softmax.

The nine pooled vectors form

\[
3\times3\times512=4,608
\]

coordinates.

The reader computes

\[
z=\operatorname{LN}(W_o[v_{24};v_{30};v_{36}]),
\qquad z\in\mathbb R^{768}.
\]

Final logits combine linear classification and a learned cosine residual:

\[
s_c=W_cz+b_c+
\alpha_{\mathrm{cos}}\,
s_{\mathrm{cos}}
\frac{z^\top p_c}{\|z\|\|p_c\|}.
\]

Implemented constraints at Q:868–869,922–930:

- Initial cosine coefficient `0.05`.
- Coefficient clipped to `[-0.5,0.5]`.
- Initial logit scale `12`.
- Logit scale clipped to `[2,24]`.
- Auxiliary 28-pair head.
- Auxiliary four-family head.

The present extraction returns three 512-D attention-pooled views and the 768-D normalized embedding.

This represents `2,304` raw exported coordinates, followed by the per-view whitening pipeline.

The baseline uses discriminative causal hidden states. It does not compute authentic generator token log-likelihoods.

---

## 4.3 Exact optimizer schedule and coverage

For `243,475` training rows:

\[
N_{\mathrm{steps}}=
\left\lceil\frac{243475}{64}\right\rceil
=3,805.
\]

This consists of 3,804 full effective batches and a final batch of 19 examples.

Warmup:

\[
W=\max(10,\lfloor0.05\times3805\rfloor)=190.
\]

With scheduler step \(s\), Q:1555–1560 implements

\[
f(s)=
\begin{cases}
(s+1)/W,&s<W,\\
0.10+0.45\left[1+\cos\left(\pi\min\left(1,\frac{s-W}{N-W}\right)\right)\right],&s\ge W.
\end{cases}
\]

Apply the multiplier to each optimizer parameter group's configured base LR.

The final nominal LR floor is:

- Adapter: `6e-6`.
- Head: `2e-5`.

The 6,000-row pilot has 94 optimizer steps and a ten-step warmup.

**Important:** the pilot's schedule decays over 94 steps. It is a separate qualification model. Start the full training schedule from fresh initialization with the full-run scheduler, unless a deliberately redesigned continuation policy has been validated.

### EMA policy

**Proposed:** disable weight EMA in the reference experiment.

A second experiment may maintain EMA on trainable LoRA and custom-head parameters only:

\[
\theta_{\mathrm{EMA},t}
=
0.999\theta_{\mathrm{EMA},t-1}+0.001\theta_t.
\]

Update only after a committed optimizer step. Save it in the checkpoint. Compare EMA and ordinary weights on independent validation.

`0.999` is an engineering proposal. No weight EMA is implemented in Q.

The existing `C_live *= 0.996` confusion update at Q:1218 is unrelated to a parameter EMA.

---

## 4.4 Stage 1 CE and conditional Stage 2

### Stage 1

Use the existing smoothed 18-class CE.

\[
L_1=L_{\mathrm{CE}}(\epsilon=0.015).
\]

No hard mining, family loss, SupCon, swap loss or competition-side gradients.

This isolates the value of all-depth adaptation and natural cropping.

### Critical issue with the current CE export

Q:955–956 returns immediately under `loss_mode == "ce"`.

The neural `pair_lin` and `fam_lin` heads consequently receive no direct training supervision.

Nevertheless Q:1625–1628 computes

\[
P_{\mathrm{ens}}
=
0.55P_{\mathrm{neural}}^{\mathrm{normalized}}
+
0.45P_{\mathrm{Fisher}}.
\]

Q:768–772 repeats this mixture during replay.

**Required repair before using the CE reader's pair features:**

- When `loss_mode="ce"`, set the neural pair contribution to zero.
- Export the fitted analytical pair scores directly.
- Omit `rms_p28_neu` or explicitly serialize a zero neural-pair coefficient.
- Prevent the decoder from loading random auxiliary pair outputs.
- Verify saved-array and fresh-reload numerical equality.

The existing CE pilot remains useful for unary validation because its fused unary score is separately constructed.

### Existing alternative loss

Q:945–976 implements `--loss-mode full`:

\[
L_{\mathrm{full}}
=
0.85L_{\mathrm{CE}}
+
0.10L_{\mathrm{P28}}
+
0.05L_{\mathrm{family}}.
\]

The P28 loss selects members of each relevant pair and applies binary cross-entropy with logits.

The family target lookup is initialized to `−100`, correctly excluding Qwen class 17 from the four-family objective.

This objective does not implement a same-prompt swap margin or SupCon.

### Proposed Stage 2 experiment

Only initiate after the complete CE reader passes the Phase 2 gates.

Use a separate Open-Pool-only continuation checkpoint.

| Setting | Proposed value |
|---|---:|
| Additional updates | 20% of Stage 1, approximately 761 steps |
| Adapter LR | `1.5e-5` |
| Head LR | `5e-5` |
| Effective batch | 64 |
| Natural CE examples | 48 per update |
| Explicit same-prompt pair examples | 16, forming eight pairs |
| Warmup | 5%, minimum ten steps |
| Schedule | Same cosine form |
| Dropout | Unchanged |
| Global gradient clipping | 1.0 |

Initial objective follows the structure recommended at C:1350–1360:

\[
L_2=0.80L_{\mathrm{CE}}+
0.10L_{\mathrm{swap}}+
0.10L_{\mathrm{P28}}.
\]

For genuine same-prompt pair rows \(i,j\), with true labels \(a,b\):

\[
d_{ij}^{ab}
=
(s_{ia}-s_{ib})+(s_{jb}-s_{ja}),
\]

\[
L_{\mathrm{swap}}=
\operatorname{softplus}(0.5-d_{ij}^{ab}).
\]

The `0.5` margin is proposed.

Pair units are sampled from training prompts only. Initial mining weights may use the historical confusion construction

\[
w_{ab}\propto(C_{ab}+C_{ba})^{1.25}
\]

from N:425 and `compute_confusion_pair_weights` at BI:298.

For the first experiment, mix 50% uniform intra-clade pairs and 50% confusion-weighted pairs. Cap each pair's selection probability at four times its uniform intra-clade probability, then renormalize.

Keep the natural CE component separate from targeted pair sampling to control prior distortion.

### Optional SupCon experiment

Only after measured improvement from the pair objective:

\[
L_3=
0.75L_{\mathrm{CE}}+
0.10L_{\mathrm{swap}}+
0.10L_{\mathrm{P28}}+
0.05L_{\mathrm{SupCon}}.
\]

**Proposed settings**

- Temperature `0.10`.
- Normalized 768-D embeddings.
- Same-author positives across different prompts.
- Training-only detached queue of at most 4,096 embeddings.
- No validation or competition samples.
- Queue included in atomic checkpoints.

The historical queue and contrastive evidence is documented at N:410 and R:88–94.

Do not activate additional losses simply because they are available.

---

## 4.5 Analytical Open Pool head

The existing `fit_openpool_multiview_head_on_disjoint_partition` at Q:543–727 provides the best starting point.

### Exact fitting sequence

1. Generate five prompt-disjoint head-fit folds.
2. Row-center the neural logits.
3. Fit scalar temperature and class-bias corrections on each fold's training prompts.
4. Fit a separate two-factor Mirror-PLDA projection for each independent view.
5. Cross-fit whitened representations.
6. Concatenate whitened view coordinates.
7. Fit rank-capped Chernoff QDA.
8. Fit cross-view PLDA.
9. Estimate normalization from OOF streams.
10. Optimize nonnegative fusion coefficients.
11. Refit the analytical transforms on the full `head_fit` partition.
12. Apply the frozen pack to validation and competition passages.

### Implemented hyperparameters

| Parameter | Value | Source |
|---|---:|---|
| Signed power | 0.75 | Q:173–182 |
| FWL ridge | `1e-2` | Q:352–379 |
| Within covariance shrinkage | 0.14 | Q:388 |
| Prompt scale | 2.4 | Q:389 |
| Whitening width | 48 per view | Q:390 |
| Maximum QDA rank | 17 | Q:477–496 |
| QDA class shrinkage | 0.28 | Q:478 |
| Neural calibration scale | `[0.15,6.0]` | Q:570–580 |
| Neural bias regularization | `2e-3` | Q:575 |
| Fusion weight bounds | `[0,8]` | Q:637–642 |
| Fusion regularization | `1e-3` around 0.35 | Q:635 |
| Minimum genuine pair count | 24 | Q:665–670 |

For Reader B, four 48-D whitened views produce at most 192 coordinates.

The current head applies `rms_oof` to both OOF and deployment streams at Q:625–630, correctly avoiding A5.2 inside this replacement path.

### Additional FWL consistency repair

Q:352–379 correctly residualizes both the design matrix and representation to estimate class means.

However, Q:399–402 subsequently uses

```python
res_e = Xw - mu_cls[yw]
```

For incomplete prompts, the within-prompt class-mean contribution also needs its observed-subset mean removed.

The downstream implementation at D:136–141 uses the consistent residual

\[
E_i=
(X_i-\bar X_g)
-
(\mu_{y_i}-\bar\mu_{S_g}).
\]

**Required:** align the reader covariance residual with D's implementation, compare old and corrected heads on the same frozen embeddings, and retain an explicit version identifier.

### Pair-Fisher regularization

Q:677–685 currently uses a trace-scaled ridge involving

\[
n_{ab}\times0.24\times\operatorname{tr}(G_{ab})/n_{ab}.
\]

N:441 documents a historical failure where substantial trace-scaled regularization erased the discriminative spectrum.

The two feature systems differ. A direct transfer of the historical `2e-4` optimum is unjustified.

**Proposed control:** compare the current ridge with normalized Gram alternatives using `2e-4`, `2e-3`, `2e-2` and `0.24` under a clearly documented common Gram scaling. Select strictly on prompt-disjoint head-fit folds.

---

## 4.6 Deployable ModernBERT-base and RoBERTa-base

### Historical failure to eliminate

The historical Stage K trainer deletes the model at K:2182, then fits the analytical head using extracted arrays.

The Stage L trainer similarly deletes `core, head, tok, role_lut` at [scripts/colab_stage_l_full270k_90pct_push.py](scripts/colab_stage_l_full270k_90pct_push.py):2495.

The newer large bidirectional trainer also deletes its model at BI:2230 and computes `rms_comp` at BI:1035–1037.

A3.3 and A5.2 therefore remain relevant.

**The existing bidirectional trainer is not suitable for an unchanged production launch.**

### Proposed reader architecture

Reuse `MultiLayerRolePooledBidirectionalReader` from BI:1196–1324 with base-size backbones.

| Parameter | ModernBERT | RoBERTa |
|---|---|---|
| Repository | `answerdotai/ModernBERT-base` | `FacebookAI/roberta-base` |
| Model size | 149M | 125M |
| Master precision | FP32 | FP32 |
| T4 compute | FP16 autocast | FP16 autocast |
| L4/A100 compute | BF16 autocast | BF16 autocast |
| Top backbone LR | `2.8e-5` | `2.6e-5` |
| Head LR | `1.68e-4` | `1.56e-4` |
| Layer-wise decay | 0.92 | 0.92 |
| Eligible weight decay | 0.02 | 0.02 |
| Embedding width | 768 | 768 |
| Head dropout | 0.15 | 0.15 |
| Multi-sample dropout | Five samples | Five samples |
| Proposed effective batch | 72 | 72 |
| Proposed initial microbatch | 32 | 32 |
| Proposed initial evaluation batch | 64 | 64 |
| Training cap | 320 | 320 |
| Evaluation cap | 384 | 384 |
| CE smoothing | 0.015 | 0.015 |
| Gradient clipping | 1.0 | 1.0 |
| Initial epochs | One | One |

Backbone IDs and top LRs come from K:2381–2384. LLRD and head multiplier come from BI:1327–1371,2127. Combining these settings with the revised Stage M data and loss protocol is a proposed training recipe.

Historical KJ:46–48,105–106 records successful effective and microbatch sizes of 72 for both compact models. The new conservative starting microbatch accounts for the richer architecture and longer sequence policy.

Use the same five-percent warmup and cosine schedule as Qwen to simplify the reference experiments.

### Exact pooling

The existing bidirectional implementation selects hidden states at

\[
l_{\mathrm{early}}=\max(1,\lfloor L/3\rfloor),
\]

\[
l_{\mathrm{mid}}=\max(2,\lfloor2L/3\rfloor),
\]

and the final layer.

It constructs:

- 50% CLS and 50% opening-32 mean.
- Function-word representation with layer weights `0.35/0.35/0.30`.
- Punctuation representation with the same layer weights.
- Lexical representation with weights `0.25/0.35/0.40` and learned final-layer attention.
- Final-layer closing-32 mean.
- Normalized 768-D embedding.

BI:1255–1320.

The projection combines four hidden-width vectors. Its classifier averages five dropout samples, each using

\[
s=
\operatorname{clip}(e^\gamma,3,32)
\cdot\operatorname{cosine}(z,W)
+
0.35W_{\mathrm{linear}}h.
\]

The initial cosine scale is 14.

### Richer `Z_white` export

**Proposed primary bidirectional representation**

Export five distinct role pools for each of three layers:

1. Opening 32.
2. Closing 32.
3. Function words.
4. Punctuation and formatting.
5. Lexical content.

Also export the trained normalized embedding.

For hidden width 768:

\[
15\times768+768=12,288
\]

raw coordinates per reader.

Fit a maximum 48-dimensional supervised whitening transform per view using independent head-fit prompts:

\[
16\times48=768
\]

whitened coordinates per reader.

The two readers can therefore supply up to 1,536 combined whitened coordinates.

These dimensions are proposed. The current BI implementation returns six fused views at BI:1320.

Compare:

| Representation experiment | Per reader |
|---|---:|
| Existing compact reference | Historical 216-D configuration |
| Current richer six-view Stage M head | Up to 288-D |
| Proposed role-separated head | Up to 768-D |
| Proposed high-dimensional pair projections | Up to 12,288 raw coordinates before fitting |

Preserve the ability to project high-dimensional role features into low-rank pair and EB coordinates. Never construct a dense unrestricted covariance across the entire concatenated raw representation.

### Training coverage options

**Development configuration**

Use the same 90/7/3 prompt split as Qwen.

At 243,475 examples and effective batch 72:

\[
\left\lceil243475/72\right\rceil=3,382
\]

optimizer steps per reader.

**Final full-pool configuration**

Once development architecture and training duration are frozen:

1. Preserve the locked development checkpoint and its independent scores.
2. Reinitialize the chosen compact architecture.
3. Train one coverage-complete epoch on all 270,528 cleaned Open Pool rows.
4. The exact step count is

\[
\left\lceil270528/72\right\rceil=3,758.
\]

5. Export the complete neural model and independent raw representations.
6. Fit downstream competition-side calibration strictly within active folds.
7. Any Open Pool supervised head requiring independent representations must use independently cross-fitted neural features or a permanently disjoint calibration partition.
8. Evaluate the full-refit alternative independently using the 20 competition rotations.

The final full-pool model cannot reuse its former validation partition as independent validation after training on it.

The safer production default remains the locked 90/7/3 model unless the full-refit alternative shows a reproducible gain.

### Measured compact training cost

KJ:152 records `11,840.6 seconds` for the historical pair:

\[
11840.6/3600=3.289h,
\]

\[
3.289\times2.17=7.14\text{ CU}.
\]

KJ:82–84 and 141–143 record competition extraction times of 14.70 and 7.41 seconds, respectively.

Extrapolated historical combined 4,000-row extraction:

\[
(14.70+7.41)\frac{4000}{2699}
=32.77\text{ seconds}.
\]

The new multi-view architecture, longer windows, checkpointing and fresh reload introduce overhead.

**Planning estimate:** 5–10 T4 hours, approximately 10.85–21.70 CU for the new development pair. Budget additional time separately for the full-data refit.

---

## 4.7 Symbolic Markov reader

Use [src/ntl_ext/structural_markov_fingerprint.py](src/ntl_ext/structural_markov_fingerprint.py), specifically `UnifiedStructuralMarkovClassifier`:1845–1957.

Existing implementation includes:

- `TopicBlindStructuralAutomaton`.
- First-order generative model.
- Interpolated second-order model.
- `order2_weight=0.22`.
- `kappa1=18.0`.
- `kappa2=32.0`.
- `length_alpha=0.75`.
- Canonical Markov LDA with dimension 17.
- Prompt-OOF selection of the generative/analytical mixture.
- Temperature calibration.
- Training-side balanced marginal intercept calibration.

For higher-order ontology follow-up, [src/ntl_ext/stage_k_word_ontology_markov.py](src/ntl_ext/stage_k_word_ontology_markov.py) exposes:

- `OntologyAPragmaticAutomaton`:817.
- `OntologyBMorphRegisterAutomaton`:1221.
- `OntologyCVoiceIsotopeAutomaton`:1634.
- `OntologyDSubwordCadenceAutomaton`:2175.
- `UnifiedHigherOrderMarkovSuite`:4574.

The standalone Markov progression at N:378–386 culminated in 42.90% full-group BA.

However A:1242–1253 records only `−0.067 pp` Uneven contribution to Lean4B and `+0.037 pp` to the full council.

Therefore:

- Include the existing deployable structural reader in the controlled candidate set.
- Fit ontology-dependent learned mappings inside the appropriate training folds.
- Serialize tables, vocabulary maps, normalizations and analytical coefficients.
- Give the stacker permission to assign zero weight.
- Defer new Soft-DTW and trajectory work until a conditional benefit is established.

---

## 4.8 The five P0 repairs and remaining release blockers

C:885–901 records five severe defects in the earlier trainer.

| Original defect | Current repair | Remaining action |
|---|---|---|
| Failed updates counted as coverage | Q:1174–1223 stages updates until the optimizer succeeds | Abort if retries are exhausted |
| Incomplete resume | Q:1022–1091 saves optimizer, scheduler, scaler, RNG and coverage | Add data, config and schedule fingerprints, two generations |
| Same-prompt swap supervision fractured | Q:945–956 uses independent CE by default | Explicit pair construction before introducing swaps |
| Calibration subsequently trained on | Q:212–302 creates permanent prompt partitions | Assert disjointness and persist partition hashes |
| Qwen placed in the wrong family | Q:965–975 initializes ignored family targets with `−100` | Preserve existing behavior and add regression test |

### Remaining release blockers found in the current source

#### P0-R1 — Exhausted retries can still lose training rows

The optimization loop at Q:1138 is bounded by `max_batch_retries=8` at Q:1098.

Q:1238–1243 proceeds to checkpointing after the retry loop without a mandatory `if not committed: raise`.

The failed rows remain unvisited, but the cursor can advance.

**Required behavior:** abort the run with the unresolved batch cursor preserved. Never publish a successful coverage result unless all intended rows have committed exactly once during the reference pass.

QT:236–247 currently verifies that permanently nonfinite examples remain unvisited. Extend the test to require a hard failure and resumable cursor.

#### P0-R2 — CE exports an untrained neural pair head

Disable the `0.55` neural pair blend in CE mode, as described in Section 4.4.

#### P0-R3 — Raw-text reload tolerance is too loose

Q:1636–1637 enforces `<1e-4` for replay from the analytical NPZ using existing features.

Q:1747 allows:

```python
reload_max_diff < 8e-2 and reload_cos_sim > 0.999
```

The requested production threshold is:

```text
maximum absolute raw-text logit difference < 1e-4
minimum per-row cosine similarity > 0.999
```

Apply this gate to the same serialized model revision, tokenizer, precision, attention implementation and batching policy.

The current cosine calculation at Q:1686–1688 uses a mean. A mean can conceal an individual failing example.

#### P0-R4 — Incomplete model provenance and adapter loading checks

Q:1593–1607 writes a `stage_m_v1` manifest containing basic architecture information and a truncated head hash.

Extend it to cover all artifacts. Q:1681 currently loads with `strict=False`, so explicitly verify the complete expected set of non-base head parameters and exact PEFT adapter key coverage.

#### P0-R5 — Nonfinite gradient handling on BF16

The present trainer checks loss finiteness and detects FP16 scaler overflow.

BF16 training normally disables the scaler. A finite loss does not mathematically guarantee finite gradients.

Before committing the optimizer step, verify the unscaled gradient norm is finite. Reject any/nonfinite gradient update before modifying weights or coverage.

#### P0-R6 — Checkpoint and output collisions

Q:1564–1565 constructs names using the backbone stem, pilot-row count and pooling mode.

The filename does not encode the complete experiment configuration, including loss mode, crop policy, seed, optimizer changes and data fingerprint.

Use a unique run ID and verify its immutable configuration hash before resuming.

#### P0-R7 — Fresh-model reload may differ from training preparation

The training loader uses `prepare_model_for_kbit_training` at Q:1510. The reload path at Q:1678–1684 reconstructs the quantized model with a different setup sequence.

Record and reproduce the inference-relevant module dtypes, normalization behavior and parameter casting. Use a fresh process to prove equivalence.

#### P0-R8 — Offline dependency isolation

Q:1295–1302 and 1433–1438 can install packages or fetch data. Q:1498–1499 and 1678 can resolve model repositories remotely.

BI:1762–1764 and 2085–2090 have similar behavior.

Add an explicit offline mode that rejects missing assets. The production notebook must never attempt automatic package installation or network model resolution.

---

## 4.9 Atomic Drive checkpoint contract

The current implementation at Q:1022–1054 already stores:

- Format version.
- Next slice and batch.
- Trainable state.
- Optimizer state.
- Scheduler state.
- GradScaler state.
- NumPy, Torch and CUDA RNG states.
- Visited mask.
- Row margins and rivals.
- Live confusion matrix.
- Microbatch size.
- Successful steps.
- Attempted and committed counts.
- Token counters.
- NaN, overflow and OOM counters.

It writes a temporary checkpoint followed by `os.replace`.

### Required extensions

Following C:1557–1586, add:

```text
run_id
code_revision
base_revision
tokenizer_revision
dataset_fingerprint
partition_fingerprint
training_config_hash
batch_schedule_hash
phase
epoch
max_train_len
effective_batch_size
precision
successful_update_count
last_verified_checkpoint_hash
optional_ema_state
optional_queue_state
optional_pair_sampler_state
```

The existing Q:1057–1091 load routine restores state without validating those identities.

### Recovery protocol

1. Save every 20 minutes and at every completed slice.
2. Retain two independently verified checkpoint generations.
3. Write to a unique temporary file.
4. Complete the write and verify that the checkpoint can be reopened.
5. Compute and record a checksum.
6. Publish the completed generation.
7. Advance the latest-valid-generation pointer only after verification.
8. Keep the previous verified generation until its successor is confirmed.
9. After preemption, restore the newest valid matching generation.
10. Verify the dataset, partitions, model revision, loss, schedule and cursor.
11. Restore the optimizer and RNG states.
12. Resume from the first uncommitted batch.
13. Recheck that the visited-row count equals the successful committed-row count.

A Drive-mounted filesystem should not be assumed to provide crash durability merely because a local rename succeeded. The two-generation recovery test is mandatory.

### T4 salami arithmetic

An 18,000-row slice target and 64-row effective batch yield

\[
\lceil18000/64\rceil=282
\]

full batches per ordinary slice, covering 18,048 rows.

At `1.35 passages/s`:

\[
18048/(1.35\times3600)=3.71h.
\]

The full training partition contains approximately 14 slices.

A practical T4 schedule is two ordinary slices per planned session, approximately `7.43h` of training plus startup, verification and checkpoint overhead.

Allow approximately seven such sessions. Preemption can occur between them without losing the completed training history.

At a 20-minute checkpoint interval, the nominal maximum unsaved work under uninterrupted throughput is approximately

\[
1200\times1.35=1620\text{ passages}
\]

or `0.72 CU`, excluding checkpoint failures and the in-progress effective batch.

### Resume telemetry correction

Q:1248 computes throughput using cumulative committed rows divided by the current session's elapsed time. That can overstate speed after resuming.

Use the session-delta calculations at Q:1253–1262 for runtime forecasting.

---

## 4.10 Deployment artifact contract

### Qwen artifacts currently produced

Q:1585–1607,1627–1658.

```text
stage_m_qwen3_8b_qlora_adapter/
    adapter_config.json
    adapter_model.safetensors
    role_head.pt
    reader_manifest.json
    openpool_multiview_head.npz

stage_m_qwen3_8b_qlora_2699.npz
stage_m_qwen3_8b_qlora_summary.json
```

PEFT's serialized adapter filename should be verified against the actual output format.

For a pilot, the run stem becomes `stage_m_qwen3_8b_qlora_pilot6000`.

### Proposed extended `stage_m_v1` manifest

Preserve the current schema name with an explicit revision and required fields:

```json
{
  "schema_version": "stage_m_v1",
  "manifest_revision": 2,
  "reader_type": "causal_selective_hook",
  "backbone": "qwen3_8b",
  "repo": "Qwen/Qwen3-8B-Base",
  "base_revision": "<verified revision>",
  "tokenizer_revision": "<verified revision>",
  "pool_mode": "reader_b",
  "loss_mode": "ce",
  "layers": [24, 30, 36],
  "hidden_size": 4096,
  "projection_size": 512,
  "embedding_size": 768,
  "quantization": "nf4_double",
  "max_train_len": 320,
  "max_eval_len": 384,
  "tail_threshold": 408,
  "head_weight": 0.65,
  "tail_weight": 0.35,
  "neural_pair_weight": 0.0,
  "lora_r": 16,
  "lora_alpha": 24,
  "lora_dropout": 0.04,
  "class_order": "<official ordered array>",
  "pair_order": "<official ordered pair array>",
  "dataset_sha256": "<actual digest>",
  "assets": "<file paths, byte counts and SHA-256 digests>"
}
```

Fields containing angle brackets are required runtime values.

For the compact readers, save the complete backbone, tokenizer, custom projection, role lookup tables, classifier, whitening pack, calibration coefficients and manifest before releasing the model.

### Preserve the normalization namespace

Q:173–182 defines:

```python
stage_m_spow75_unit_l2_rows
```

NB:1176–1180 defines:

```python
spow75_l2_rows(X, scale_views=10)
```

The notebook helper multiplies the unit-normalized result by \(1/\sqrt{10}\).

Accidentally using it in Stage M introduces a magnitude discrepancy of approximately `3.162×`.

Keep the function names distinct. C:1790–1812 documents this collision.

---

# 5. Downstream Stage M fusion and the honest path to 0.9000

## 5.1 Category-1 zero-hidden-peer contract

For every simulated input batch:

1. Construct the observed sample.
2. Shuffle its rows.
3. Retain exactly `id` and `text`.
4. Generate pointwise reader features from those texts.
5. Run blind clustering on those observations alone.
6. Compute group-dependent features using only the inferred observed groups.
7. Apply frozen calibration.
8. Decode predictions.
9. Restore input order.
10. Score using labels outside the inference function.

E:1380–1387 constructs the shuffled test DataFrame. E:1877–1894 performs the current extraction and clustering.

A:107–221 describes the original leakage through cached SetVoice and nonlinear/bilinear features.

### Specifically excluded

- Full-group SetVoice caches.
- Precomputed hidden-peer nonlinear scores.
- Precomputed bilinear scores depending on removed peers.
- Context pair scores computed with unavailable passages.
- Stage-2 competition-trained neural feature packs.
- Universally fitted seed-42 competition calibrators.

Independent cached representations remain permissible for efficient research CV after proving pointwise invariance.

### Mandatory adversarial test

For each simulated partial group:

- Remove unavailable passages.
- Rebuild features from the observed subset.
- Independently replace unavailable passages with adversarial content before candidate cache construction.
- Require unchanged observed pointwise features.

The existing mathematical corruption test records exactly zero difference in MJ:35. C:2362–2389 explains why this must also be tested across the complete raw-text pipeline.

---

## 5.2 Exact evaluator integration

Current automatic artifact loading at E:829–852 recognizes:

```text
stage_m_qwen3_8b_qlora_2699.npz
stage_m_bidirectional_large_2699.npz
```

It expects:

```text
logits_2699_ens
logits_2699_plda                   optional
P_pairs28_2699_ens                 optional
pairs_28                          optional
Z_white_2699                      optional
Z_white_2699_<reader>             optional
```

Stage-2 whitened arrays are excluded by the current loader.

### Required additions

1. Accept manifest-defined compact-reader artifacts.
2. Validate row ID order, model/class order and pair orientation.
3. Validate all feature dimensions and fingerprints.
4. Reject incompatible schema versions.
5. Add a deployment-only mode using the exact mounted portfolio.
6. Produce separate research and deployment scoreboards.

E:703–782 and 854–865 currently load historical 4B, frontier and additional feature banks. E:1695–1713 constructs EB modality arrays using some of those features.

Simply adding the new NPZ to that evaluator would test an augmented historical system.

The production evaluator must also support a portfolio containing only:

```text
Qwen8B Reader B
ModernBERT-base
RoBERTa-base
Structural/Markov CPU features
Optional independently admitted reader
```

Every analytical and Hodge projection must be refitted for those actual streams.

---

## 5.3 Exact two-factor empirical Bayes

Use `ExactTwoFactorLOOEMModel` at D:167 onward.

### Reference constructor

```python
ExactTwoFactorLOOEMModel(
    n_classes=18,
    alpha_min=0.10,
    alpha_max=0.72,
    beta_prompt_scale=1.25,
    rho_prompt_min=0.20,
    rho_prompt_max=0.75,
    qda_shrink=0.68,
    qda_weight=0.18,
    beta_attn=0.0,
    clip_z=7.5,
    max_pca_dim=None,
)
```

Implemented defaults: D:182–206.

### Per-fold fitting

For each active training fold:

1. Fit the standardization mean and standard deviation.
2. Clip standardized features to `±7.5`.
3. Apply fold-fitted PCA when explicitly enabled.
4. Fit exact within-prompt FWL class means.
5. Estimate residual covariance with bounded shrinkage.
6. Whiten the class means.
7. Estimate prompt covariance.
8. Construct canonical QDA coordinates.
9. Generate five prompt-disjoint OOF predictions.
10. Fit OOF temperature and the regularized modality mixture.

D:235–274,525–597.

### Exact FWL

For prompt residual-maker \(M_P\):

\[
\tilde X=M_PX,\qquad
\tilde Y=M_PY.
\]

Estimate

\[
\hat B=
(\tilde Y^\top\tilde Y+0.01I)^{-1}
\tilde Y^\top\tilde X.
\]

This residualizes both class indicators and representations, correcting subset imbalance.

D:89–151.

### Proposed dimensionality controls

The competition `tr_r` contains approximately 1,457 examples and only 81 prompts. Richer BERT and Qwen features substantially increase covariance estimation risk.

Evaluate separate modality caps of `96`, `192` and `384` for the new high-dimensional streams, plus the full representation where feasible.

Fit every projection on the corresponding training fold.

Prefer separate EB modalities to unconstrained concatenation. Admit a joint modality only after its positive incremental benefit is demonstrated.

---

## 5.4 Degree-binned calibration

The current `fit_with_oof` fits singleton and full-prompt calibrations. D:679–685 interpolates to the full temperature by group size six.

C:270–305 identifies the resulting partial-group mismatch.

### Required new calibration regimes

| Bin | Group size |
|---|---|
| S | 1 |
| P1 | 2–6 |
| P2 | 7–12 |
| P3 | 13–17 |
| F | 18 |

Generate these regimes inside each OOF training fold by withholding different observed subsets of the fold's validation prompts.

A proposed minimum coverage schedule includes one subset at each feasible degree plus naturally complete prompts.

Use the same missing-class conventions as the registered evaluation layouts and retain the random seeds.

### Regularized fitting

D:1213–1224 provides `fit_tr_oof_simplex_blender` with:

- Nonnegative simplex weights.
- `lam_l2=0.06`.
- Scale bounds `[0.55,1.65]`.
- Class-balanced objective.

Fit global OOF modality weights \(w_0\) first.

For each degree bin, use a regularized deviation:

\[
\min_{w_b,\beta_b}
\operatorname{NLL}_b
\left(
\beta_b\sum_kw_{bk}S_k
\right)
+\lambda_b\|w_b-w_0\|_2^2,
\]

with

\[
w_{bk}\ge0,\quad
\sum_kw_{bk}=1.
\]

**Proposed:** test `λ=0.06,0.18,0.54`, with global pooling as the control.

This avoids fitting five independent high-dimensional stackers to 81 competition training prompts.

Report the zero-weight solution for unhelpful modalities. Historical EB weights should initialize or inform experiments, not dictate the new result.

MJ:1340–1370 records historical mean parameters including:

- Singleton EB blend `0.575`.
- Full-group EB blend `0.7874`.
- Partial B3 blend `0.8116`.
- Lean partial B3 blend `0.8202`.
- Mean B3 scale `0.78`.

---

## 5.5 Exact B3 subset marginalization

The core implementation is:

- `ExactTwoFactorLOOEMModel.compute_exact_b3_unary_and_gram`, D:631–739.
- `AffineLogitLOOEMDebiaser.compute_exact_b3_unary_and_gram`, D:923 onward.
- `batched_exact_b3_subset_marginalized_permanent`, D:976–1097.

Assume whitened features

\[
v_i=m_{y_i}+u_G+\epsilon_i,
\]

\[
u_G\sim\mathcal N(0,\Lambda_P),
\qquad
\epsilon_i\sim\mathcal N(0,I).
\]

For observed group size \(m\), define

\[
B_m=(\Lambda_P^{-1}+mI)^{-1}.
\]

The corresponding diagonal factor is

\[
b_d=\frac{\lambda_d}{1+m\lambda_d}.
\]

With \(z_\Sigma=\sum_i v_i\), the unary score is

\[
U_{ic}
=
t_m\left[
(v_i-B_mz_\Sigma)^\top m_c
-\frac12m_c^\top(I-B_m)m_c
\right].
\]

The subset interaction is

\[
G^{(m)}_{ab}=t_m m_a^\top B_m m_b.
\]

For an injective assignment \(\pi\):

\[
P(\pi\mid V)
\propto
\exp\left[
\frac1\tau\sum_iU_{i,\pi(i)}
+
\frac{\psi}{\tau}
\sum_{\substack{a<b\\a,b\in\operatorname{Im}(\pi)}}
G^{(m)}_{ab}
\right].
\]

### Exact limits

- `m=1`: singleton two-factor scoring, no subset interaction.
- `2≤m≤17`: marginalize over all injective class subsets.
- `m=18`: only one complete subset exists, so the terminal potential is constant.

This explains why B3 cannot independently deliver a large singleton or complete-group improvement.

### Existing fusion scale

The evaluator implements the following at E:2227–2266 for groups larger than one:

\[
U_{\mathrm{total}}
=
(1-\gamma_m)U_{\mathrm{aff}}
+
0.55\gamma_m U_{\mathrm{EB}},
\]

\[
G_{\mathrm{total}}
=
(1-\gamma_m)G_{\mathrm{aff}}
+
0.55\gamma_m G_{\mathrm{EB}}.
\]

The DP then uses `tau=0.55`.

E:1998–2018 applies matched modality coefficients to both EB unary and Gram terms.

Preserve the matching scales. Changing only the unary contribution breaks the interpretation of the joint potential.

### DP recurrence

For the 18-class space:

\[
2^{18}=262,144
\]

possible bitmask states.

Let

\[
W_{ic}=\exp(U_{ic}/\tau).
\]

The forward recurrence is

\[
F_{r+1}(S\cup\{c\})
\mathrel{+}=F_r(S)W_{rc}.
\]

The terminal backward condition becomes

\[
B_m(S)=
\exp\left(
\frac{\psi}{\tau}
\sum_{a<b\in S}G^{(m)}_{ab}
-\max_T\Psi(T)
\right).
\]

D:1025–1097 implements stable forward/backward evaluation, float64 by default.

Use the existing candidate scales:

```text
0.0, 0.35, 0.65, 1.0
```

E:2319–2321 selects on validation marginal NLL plus

\[
0.004(\psi-1)^2.
\]

Always include `psi=0` as the exact control.

### Numerical acceptance

Require:

- Brute-force toy agreement `<1e-12`.
- `psi=0` agreement with ordinary permanent.
- No nonfinite values.
- Row sums equal one within numerical tolerance.
- Column sums at most one for genuine injective groups.
- Full-group column sums equal one.
- No singleton perturbation from group operations.
- No unavailable-peer dependence.
- Row permutation equivariance.

MJ:27–43 records the historical brute-force discrepancy of `7.77e-16` and zero `psi=0` discrepancy.

---

## 5.6 Pair refinement and macro-balanced decoding

### Pair evidence

E:1166–1197 implements absent-rival corrections. E:1199–1234 applies observed-pair refinement.

The historical procedure uses posterior responsibility

\[
r_i=M_{ia}+M_{ib},
\]

conditional probability

\[
p_i=\frac{M_{ia}}{r_i},
\]

and ambiguity

\[
a_i=[4p_i(1-p_i)]^{0.45}.
\]

The absent-twin branch:

- Applies to incomplete groups.
- Requires exactly one candidate with pair responsibility at least `0.14`.
- Requires ambiguity at least `0.25`.
- Uses `LOOEMPairwiseSpecialistDebiaser`.

The observed-pair branch uses:

- Minimum total responsibility `0.68` for partial groups.
- Minimum total responsibility `0.80` for protected complete groups.
- Candidate row responsibility at least `0.10`.
- Up to two refinement rounds.

Retain these as the historical reference. Refit pair strengths using the new OOF reader outputs.

For Q1 short passages, compare global B3 alone against narrowly gated pair corrections. Do not activate the older local long-passage Hodge replacement by default.

### Macro-BA decoder

Use `DegreeGatedUnifiedVOXV3Decoder`, LD:1384–1682.

The Stage M evaluator initializes the clean decoder with:

```python
DegreeGatedUnifiedVOXV3Decoder(
    n_classes=18,
    setvoice_weight=0.0,
    enable_singleton_bayes_ca=True,
)
```

E:2383–2385.

Relevant current defaults:

| Parameter | Value |
|---|---:|
| `gamma_pb` | 0.70 |
| `gamma_batch` | 0.0 |
| `alpha_src` | 0.25 |
| `lambda_dup` | 0.0 |
| `dirichlet_alpha` | 36.0 |
| `min_cohesion_injective` | 0.092 |

LD:1399–1418.

For cohesive full groups, preserve direct Hungarian assignment:

\[
\hat\pi=
\arg\max_\pi\sum_iM_{i,\pi(i)}.
\]

For partial groups, the Poisson-binomial correction estimates inverse class counts:

\[
\xi_{gc}
=
E\left[\frac1{1+N_{-g,c}}\right].
\]

The corresponding integral is

\[
\xi_{gc}
=
\int_0^1
\prod_{h\ne g}(1-q_{hc}+q_{hc}t)\,dt.
\]

Compare the existing decoder with explicit MAP and uncorrected marginal controls.

NB:2033–2110 currently implements a different 128-node Poisson-binomial utility policy. Its default multiplier and cohesion thresholds differ from LD.

**Required:** port the selected evaluator policy exactly into the offline notebook. Validate numerical quadrature against explicit small-case calculations and representative large batches.

The small-batch behavior at LD:1643–1648 disables prior tilt for `N≤18`.

---

## 5.7 Honest accuracy budget

### Evidence-supported decoder lift

The actual Stage M ablations at M:178–184 show:

| Intervention | Singleton | Uneven | Full |
|---|---:|---:|---:|
| M1 LOO-EM over clean baseline | 0.00 | +0.61 | 0.00 |
| M2 Exact B3 over clean baseline | 0.00 | +0.61 | 0.00 |
| M4 EB + Exact B3 over clean baseline | +6.21 | +4.40 | +3.06 |
| M4 Exact B3 over M3 iterative | 0.00 | −0.07 | +0.08 |

The main historical improvement comes from the combined analytical adaptation. Exact B3 alone has a smaller measured marginal effect.

### Conditional milestone forecast

These are engineering ranges informed by C:2490–2503. They are contingent on the corresponding reader improvements and should not be treated as additive independent gains.

| Milestone | Singleton | Uneven | Full |
|---|---:|---:|---:|
| Current M5 research reference | 60.04 | 70.35 | 78.10 |
| Clean deployable compact recovery and calibration | 58–63 | 68–72 | 77–81 |
| First useful full-depth Qwen8B | 67–73 | 74–80 | 81–86 |
| Strong Qwen8B replication | 76–80 | 81–86 | 86–90 |
| Complementary reader and validated specialists | 79–83 | 84–89 | 88–92 |
| Exceptional likelihood or genuinely novel evidence | 82–86 | 87–91 | 91–94 |

The first engineering milestone is to establish a functioning 80%-class singleton reader. No existing local Stage M measurement establishes that result.

### Sensitivity calculation using the verified M4 scoreboard

Define the contextual recovery fraction

\[
r_m=\frac{A_m-A_1}{1-A_1}.
\]

Using the current M4 means:

\[
r_{18}=\frac{0.7924-0.6011}{1-0.6011}
\approx47.96\%,
\]

\[
r_{\mathrm{Uneven}}
=\frac{0.7160-0.6011}{1-0.6011}
\approx28.80\%.
\]

If a future singleton reader reaches 80% and retains those illustrative fractions:

\[
A_{18}\approx0.80+0.20(0.4796)=89.59\%,
\]

\[
A_{\mathrm{Uneven}}\approx0.80+0.20(0.2880)=85.76\%.
\]

At the same contextual recovery rate, the singleton BA required to reach 90% Uneven would be approximately

\[
A_1=
\frac{0.90-0.2880}{1-0.2880}
=85.96\%.
\]

These calculations compare different sampled layouts and therefore constitute sensitivity analysis, not a validated scaling law.

**An 80% singleton reader makes 90% full-group performance plausible. It leaves a substantial Uneven gap.**

---

## 5.8 Conditional fallback levers below 0.90

### Lever A — Oracle decomposition

Run the following comparisons on identical held-out IDs:

1. Independent unary prediction.
2. Blind-group ordinary permanent.
3. Blind-group Exact B3.
4. Oracle true grouping.
5. Oracle correct subset of generator classes.
6. Oracle correct twin-family assignment.
7. Oracle best-reader selection.

Oracle information is diagnostic only.

Interpretation:

- Large true-group lift identifies clustering errors.
- Large correct-subset lift identifies incomplete-group ambiguity.
- Large twin-family lift prioritizes specialist training.
- Low oracle-union headroom indicates a need for new independent evidence.

### Lever B — Qwen4B complementary full-depth reader

Train the matched 4B recipe only after establishing the 8B and compact-reader development baseline.

Compare conditional recovery

\[
R_{B|A}=P(B\text{ correct}\mid A\text{ wrong})
\]

and conditional harm

\[
H_{B|A}=P(B\text{ wrong}\mid A\text{ correct}).
\]

C:2470–2487.

Admission depends on the calibrated ensemble improvement and actual mounted bytes.

### Lever C — Authentic teacher-forced token likelihood

Your forum intelligence identifies candidate generators including GLM-5.3, GLM-5.3-Flash, Kimi-K3 and Qwen3.8-Max.

No compatible authentic mounted checkpoints for those models were established during this inspection.

When an authentic checkpoint satisfies the storage, licensing, architecture, reproducibility and runtime requirements, evaluate:

\[
\ell_c(x)=
\sum_{t=2}^{T}\log p_c(x_t\mid x_{<t}),
\]

\[
b_c(x)=
\frac{\ell_c(x)}
{\max(1,|\operatorname{UTF8}(x)|)}.
\]

C:1977–2017.

Implement:

- Correct tokenizer and shifted targets.
- Padding exclusion.
- FP32 or FP64 likelihood accumulation.
- Chunked vocabulary or token-position projections.
- Separate opening, body and closing likelihood features.
- Byte-normalized cross-tokenizer comparisons.
- Strictly OOF residual calibration.
- Original-row restoration.

Without the original generation prompt, this is a raw-text conditional likelihood proxy. Quantized likelihoods are also specific to the selected quantization.

Do not represent a small same-family proxy as the authentic target generator.

### Lever D — Targeted cross-encoder

The historical GLM/Flash swap improvement of 18.42 pp provides a credible research motivation.

Only add a pair cross-encoder if the previous steps demonstrate:

- Genuine remaining pair errors.
- Adequate probability that both rivals are present.
- Positive paired incomplete-group improvement.
- Enough disk and inference time for its complete weights.

Require explicit calibration for absent twins. Prevent a pair model from forcing both classes into a partial group.

### Lever E — Further mathematical acceleration

C:2140–2344 recommends:

- Exclusive per-component timing.
- Compiled exact recurrence.
- Shared forward arrays across multiple \(\psi\) candidates.
- Recomputing only changed groups after pair refinement.
- Caching singleton EB scores and feature projections.

MJ:2892–2897 records `4,581.64 seconds` for primary evaluation, approximately `229.08 seconds per rotation`.

This is a local research-evaluation measurement. It cannot directly predict Kaggle notebook inference.

---

# 6. Ordered execution runbook, CU/time budget and decision gates

## 6.1 Phase overview

All CU limits in this section are **proposed spending ceilings**, calculated against your remaining approximately 2,473 CU.

| Phase | Deliverable | CU ceiling | Mandatory gate |
|---|---|---:|---|
| 0 | Data manifest, P0 repairs, deployment interfaces | 0 GPU CU | Integrity tests pass |
| 1 | Pilot validation, recovery and hardware qualification | 30 | Pilot greenlight |
| 2 | Complete Qwen8B training and extraction | 200 | Independent reader improvement |
| 3 | Deployable compact readers and CPU features | 50 | Raw-text reload parity |
| 4 | Category-1 fusion, conditional Stage 2 and extra reader | 200 | Positive paired incremental contribution |
| 5 | Final export and offline rehearsal | 30 | Full deployment certification |
| **Maximum initial program** | | **510** | |
| **Uncommitted reserve** | | **1,963** | |

The 510-CU ceiling is intentionally conservative relative to the available balance. A failed hypothesis should not automatically consume its remaining allocation.

One GPU VM runs at a time.

---

## 6.2 Phase 0 — Preflight engineering

**GPU budget:** zero.

The following shell commands are future execution instructions. They were not run during this read-only inspection.

### Step 0.1 — Freeze data provenance

Produce the immutable dataset and split manifest described in Section 3.1.

Confirm the expected inputs exist in the authorized execution environment.

The current repository root did not contain `train.csv` during inspection. E:659–661 and X:814–817 contain fallback logic. Require an explicit verified input location in the production workflow.

### Step 0.2 — Implement mandatory repairs

Complete these before any expensive full training:

- Exhausted-retry hard failure.
- BF16 finite-gradient guard.
- Zero CE neural-pair contribution.
- Correct within-subset FWL residual.
- Complete reproducibility seeds.
- Configuration and dataset fingerprinting.
- Two-generation Drive recovery.
- Release optimizer and training-state references.
- Versioned artifact manifests.
- Strict raw-text reload parity.
- Offline-only dependency and model loading.
- Exact deployment-only evaluator.
- Explicit compact-reader backbone selection.

### Step 0.3 — Compile and regression tests

Run in the authorized development environment after the edits.

```bash
python -m py_compile \
  scripts/colab_stage_m_qwen3_8b_qlora_270k.py \
  scripts/colab_stage_m_bidirectional_large_backbone.py \
  scripts/evaluate_stage_m_90pct_breakthrough.py \
  scripts/export_kaggle_offline_weights_bundle.py \
  scripts/build_kaggle_offline_inference_notebook.py \
  src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py
```

```bash
python scripts/test_stage_m_qwen3_8b_qlora_270k.py
```

```bash
python scripts/test_stage_m_bidirectional_large_backbone.py
```

Existing test entry points: QT:276–279 and BT:304 onward.

The current tests cover crop behavior, partitioning, static invariants, analytical replay, NaN handling, coverage, pooling and OOM behavior. Extend them for the new failure and provenance requirements.

### Step 0.4 — Forced interruption rehearsal

**Proposed test:**

- Train a small deterministic qualification run.
- Save a checkpoint after optimizer step 20.
- Continue uninterrupted through step 40.
- Restore the step-20 checkpoint in a new process.
- Repeat steps 21–40.
- Compare visited masks, optimizer counts, schedule, sampled IDs, crop hashes, RNG progression and final predictions.

Allow only documented floating-point tolerance. The successful update sequence and visited row identities must match exactly.

---

## 6.3 Phase 1 — Finish and evaluate the 6,000-row pilot

### Existing baseline CLI

The actual Qwen parser at Q:1414–1428 accepts:

```text
--backbone
--pool-mode
--loss-mode
--allow-fallback
--pilot-rows
--ckpt-minutes
--ckpt-dir
--train-csv
--out-dir
--cache-dir
--salami-slice-rows
--seed
```

The following command reproduces the current requested baseline configuration using existing flags.

Run only with previously authorized, locally available data, models and dependencies, following the new offline preflight.

```bash
python scripts/colab_stage_m_qwen3_8b_qlora_270k.py \
  --backbone qwen3_8b \
  --pool-mode reader_b \
  --loss-mode ce \
  --pilot-rows 6000 \
  --ckpt-minutes 20 \
  --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/q8b_pilot6000_ce \
  --train-csv /content/train.csv \
  --out-dir /content/vox_full_results \
  --cache-dir /content/vox_full_cache \
  --salami-slice-rows 18000 \
  --seed 202607
```

The nested Drive directory is a proposed experiment-specific path.

Do not rerun an already completed 6,000-row pilot merely to reproduce its training telemetry. First preserve and inspect its existing output.

### Required pilot outputs

```text
stage_m_qwen3_8b_qlora_pilot6000_summary.json

stage_m_qwen3_8b_qlora_pilot6000_2699.npz

stage_m_qwen3_8b_qlora_pilot6000_adapter/
    reader_manifest.json
    role_head.pt
    openpool_multiview_head.npz
    PEFT adapter files
```

Q:1564,1585–1607,1643–1658,1713–1747.

Read these summary keys:

```text
partition_counts
train_telemetry
val_raw_neural_ba_pct
val_multiview_ens_ba_pct
val_quartile_ba_pct
val_per_class_recall_pct
val_top10_confusions
head_fit_oof_fused_acc_pct
comp_2699_extract_sec
reload_raw_text_max_diff
reload_raw_text_cos_sim
peak_vram_allocated_gb
peak_vram_reserved_gb
```

The summary's GPU peak fields are captured immediately after training at Q:1582–1583. Add dedicated evaluation and reload peak measurements.

### Calculate the pilot clade metric

Using `val_per_class_recall_pct`:

\[
R_{\mathrm{FGK}}=
\frac{
R_{\mathrm{Fable}}+
R_{\mathrm{GLM}}+
R_{\mathrm{Flash}}+
R_{\mathrm{Kimi}}
}{4}.
\]

Use exactly:

```text
claude-fable-5
glm-5.3
glm-5.3-flash
kimi-k3
```

Also calculate:

\[
R_{\mathrm{Gem}}=
\frac{R_{\mathrm{Gemini3.7}}+R_{\mathrm{Gemini3.8}}}{2}.
\]

Save the entire `18×18` confusion matrix. The current summary stores only the ten most frequent directed confusions.

### Exact pilot go/no-go thresholds

These are **proposed engineering thresholds**, selected before seeing the pilot validation output. They are not previously measured success criteria.

| Metric | GREEN | AMBER | RED |
|---|---:|---:|---:|
| Independent fused validation BA | ≥45% | 35–<45% | <35% |
| Independent raw neural BA | ≥38% | 30–<38% | <30% |
| Fable/GLM/Kimi macro recall | ≥25% | 15–<25% | <15% |
| Q1 validation BA | ≥32% | 22–<32% | <22% |
| Committed pilot rows | 6,000 | — | Anything else |
| Nonfinite or overflow skips | 0 | Recoverable with verified complete coverage | Persistent |
| Unresolved OOM | 0 | — | Any |
| Fresh reload maximum logit error | `<1e-4` | — | `≥1e-4` |
| Fresh reload minimum cosine | `>0.999` | — | `≤0.999` |
| Forced interruption recovery | Pass | — | Fail |

The 45% fused threshold corresponds to approximately 78% of the historical 57.83% compact-reader BA after only approximately 2.46% of the planned training examples. It is a spending heuristic, not a prediction of the full learning curve.

### Decision

**GREEN**

All integrity checks pass, all four classification metrics reach green and the loss/accuracy trajectory remains healthy.

Proceed to full-run hardware qualification.

**AMBER**

No integrity failure, no classification metric in red, but one or more quality metrics fall below green.

Run one additional bounded `18,000`-row pilot with a fresh matching schedule, preserving the same independent holdout.

At measured T4 throughput:

\[
18000/(1.35\times3600)=3.70h,
\]

\[
3.70\times2.17=8.04\text{ training CU}.
\]

Proposed qualification targets for the expanded pilot:

- Fused BA `≥52%`.
- Raw BA `≥46%`.
- FGK recall `≥30%`.
- Q1 BA `≥38%`.

Require increasing performance relative to the previous pilot. Limit total Phase 1 consumption to 30 CU.

**RED**

Stop full Qwen8B promotion. Diagnose data, labels, preprocessing, adapter training, gradients, head reconstruction and attention masks. Compare a matched 4B pilot and the compact-reader recovery experiment before allocating another long 8B run.

An integrity failure is always a stop condition regardless of apparent validation accuracy.

### Current pilot verdict

| Gate | Present status |
|---|---|
| Successful rows | PASS |
| Training memory | PASS |
| NaN/overflow/OOM telemetry | PASS |
| Sustained throughput measured | PASS |
| Independent fused BA | **Pending** |
| Independent FGK recall | **Pending** |
| Q1 validation BA | **Pending** |
| Strict fresh reload parity | **Pending** |
| Interrupted recovery | **Pending** |

The present `27.33%` running training accuracy is not an independent validation metric.

**Do not authorize the 100+ CU full training expenditure using that number alone.**

---

## 6.4 Phase 2 — Primary Qwen8B full run

### Existing baseline CLI

After implementing the required repairs and selecting the qualified GPU:

```bash
python scripts/colab_stage_m_qwen3_8b_qlora_270k.py \
  --backbone qwen3_8b \
  --pool-mode reader_b \
  --loss-mode ce \
  --pilot-rows 0 \
  --ckpt-minutes 20 \
  --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/q8b_full_ce \
  --train-csv /content/train.csv \
  --out-dir /content/vox_full_results \
  --cache-dir /content/vox_full_cache \
  --salami-slice-rows 18000 \
  --seed 202607
```

No `--allow-fallback`.

The existing `--pilot-rows 0` selects the complete training partition. Automatic checkpoint discovery occurs at Q:1576.

### Required new CLI controls

These options do **not** currently exist in Q:1414–1428.

| Proposed flag | Purpose |
|---|---|
| `--offline-only` | Require local dependencies, dataset, tokenizer and model |
| `--data-manifest` | Verify immutable data provenance |
| `--base-model-dir` | Explicit pre-staged local model |
| `--base-revision` | Pin model identity |
| `--run-id` | Unique experiment identity |
| `--micro-bs` | Override detected training microbatch |
| `--eval-bs` | Override evaluation batch |
| `--eff-bs` | Explicit effective batch |
| `--max-tr-l` | Control training cap independently of GPU |
| `--max-eval-l` | Control evaluation cap |
| `--eval-every-steps` | Scheduled independent monitoring |
| `--eval-only` | Extract from a complete existing checkpoint |
| `--require-drive` | Reject volatile checkpoints |
| `--resume-strict` | Verify all resume hashes and configuration |
| `--phase` | Distinguish CE and optional specialist continuation |
| `--ema-decay` | Optional trainable-parameter EMA |
| `--reader-manifest-revision` | Select the extended artifact contract |

The `--hard-mining-rounds` option mentioned in the Qwen script's introductory documentation is absent from the actual Qwen argument parser. Do not pass it to the existing Qwen trainer.

### Recommended monitoring checkpoints

**Proposed.**

| Successful updates | Approximate committed examples | Action |
|---:|---:|---|
| 100 | 6,400 | Confirm gradients, LR, coverage and throughput |
| 380 | 24,320 | Small fixed independent development probe |
| 951 | 60,864 | Confirm progress beyond compact reader |
| 1,902 | 121,728 | Evaluate continuation versus early stopping |
| 2,854 | 182,656 | Evaluate late-learning effectiveness |
| 3,805 | 243,475 | Full extraction and locked evaluation |

To avoid repeatedly tuning on the final validation examples, split the validation prompts deterministically into a monitoring subset and a locked confirmation subset before implementing checkpoint selection.

Use a small fixed monitor during training. Fit the complete analytical head only at selected checkpoints because the current full extraction is expensive.

### Proposed full-reader quality gates

| Metric | Minimum useful result | Strong result |
|---|---:|---:|
| Independent Open Pool fused BA | 65% | ≥75% |
| FGK macro recall | 45% | ≥60% |
| Q1 BA | 50% | ≥65% |
| Gemini 3.7/3.8 macro recall | 55% | ≥70% |
| Competition-side independent BA | Paired improvement over recovered compact baseline | ≥75% |
| Readout parity | Strict pass | Strict pass |

The Open Pool and competition percentages must be reported independently. Distribution shift can make them materially different.

### Full-run outcome policy

- Below 60% independent validation after complete healthy training: investigate fundamental training or data mismatch.
- Around 60–65%: compare 4B, pooling variants and calibration before more 8B epochs.
- Around 65–75%: proceed to analytical fusion and controlled twin experiments.
- Above 75%: prioritize raw-text deployment and exact structured evaluation.
- Around 79–81% on a comparable independent competition protocol: classify as successful forum-level replication.

Do not automatically train a second epoch. Require a positive held-out trajectory and enough room in the Phase 2 budget.

---

## 6.5 Phase 3 — Compact-reader recovery

The current BI parser at lines 2347–2356 accepts:

```text
--train-csv
--out-dir
--cache-dir
--backbones
--hard-mining-rounds
--salami-slice-rows
--n-calib-prompts
--skip-stage2-oof
```

Its catalog at BI:2397–2399 currently specifies large models. The ModernBERT-large entry has a base fallback, while the RoBERTa-large entry does not supply the required explicit base reader.

### Required implementation

Add exact catalog keys:

```text
modernbert_base
roberta_base
```

Reuse the Stage M three-way partition, corrected analytical head and atomic training engine.

Introduce required new controls for:

```text
--partition-mode
--pool-mode
--loss-mode
--seed
--ckpt-dir
--ckpt-minutes
--offline-only
--data-manifest
--save-deployable
```

### Proposed post-repair command

The following command requires the new catalog entries and flags.

```bash
python scripts/colab_stage_m_bidirectional_large_backbone.py \
  --backbones modernbert_base,roberta_base \
  --partition-mode disjoint90_7_3 \
  --pool-mode multilayer_roles \
  --loss-mode ce \
  --hard-mining-rounds 0 \
  --skip-stage2-oof \
  --salami-slice-rows 18000 \
  --seed 202607 \
  --ckpt-minutes 20 \
  --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/bidir_base \
  --train-csv /content/train.csv \
  --out-dir /content/vox_full_results \
  --cache-dir /content/vox_full_cache \
  --offline-only \
  --save-deployable
```

The compact interim target is to recover the historical independent singleton score of approximately 57.83% under the repaired normalization and deployment path.

**Proposed minimum promotion:** at least 56% paired independent competition BA for the compact ensemble, strict reload parity and positive incremental benefit when fused with the new Qwen reader.

A modest standalone regression is acceptable if deployment-equivalent fusion clearly improves.

---

## 6.6 Phase 4 — Category-1 evaluation and additional experiments

### Existing evaluator command

E:657–665 accepts the result directory as a positional argument.

```bash
python scripts/evaluate_stage_m_90pct_breakthrough.py \
  results/vox_v2_final
```

This existing entry point runs the Stage M mathematical self-tests and historical evaluation procedure.

It also writes the scoreboard to `stage_m_90pct_breakthrough_summary.json` at E:2617.

Use a separate versioned results directory for each new experiment to preserve the recorded baseline.

### Registered evaluation design

E:101–109 defines:

```text
full_m18
uneven_m4_16
half_m12
sparse_m6
singleton_m1
```

The 20 rotation seeds are:

```text
42, 101, 102, 103, 104, 105, 106, 107, 108, 109,
110, 111, 112, 113, 114, 115, 116, 117, 118, 119
```

The phrase “zero seed-42 leakage” refers to excluding fixed seed-42 supervised calibration from unrelated rotations. Seed 42 itself remains one legitimate outer rotation.

E:2418–2423 selects and shuffles the held-out rows.

KD:1088–1156 implements layout sampling, including:

- One row per prompt for sampled singleton evaluation.
- Six or twelve rows for fixed incomplete layouts.
- Uniform integer group degrees from 4 through 16 for Uneven.
- A simulated class propensity term using lognormal variation when labels are supplied to the evaluator's sampling function.

Labels used by the external evaluator to construct a simulation must never enter the deployed inference function.

### Mandatory additional singleton evaluation

For every rotation, evaluate **every held-out response independently**, with no actual or inferred peer interaction in its classification.

This provides approximately 558 independent-row predictions per rotation instead of roughly 31.

Report both:

```text
singleton_all_te_rows
singleton_m1
```

The former measures the reader. The latter measures the complete submission behavior under a sparse sampled batch.

C:117–139 documents that the historical BERT and Stage M evaluators selected different test rows. Use an immutable sample-ID ledger for paired model comparisons.

### Required ablation matrix

| ID | Configuration | Question |
|---|---|---|
| D0 | Reproduced historical M5 | Has the baseline changed? |
| D1 | New compact readers only | Does deployable BERT recover historical quality? |
| D2 | New Qwen8B only, independent | How strong is the neural reader? |
| D3 | Qwen8B + compact, unary | What is the architectural complementarity? |
| D4 | D3 + CPU Markov | Does symbolic evidence contribute? |
| D5 | D4 + within-group linear FWL | How much context benefit is recoverable? |
| D6 | D5 + active-fold EB | Is domain adaptation useful? |
| D7 | D6 + Exact B3, `psi=0` | Establish exact ordinary-permanent control |
| D8 | D6 + validated nonzero B3 | Is subset marginalization useful? |
| D9 | D8 + degree-specific calibration | Does incomplete-set calibration improve? |
| D10 | D9 + analytical pair specialists | Do twins improve? |
| D11 | D10 + gated CE/swap continuation | Is additional neural supervision valuable? |
| D12 | D10/D11 + optional reader | Does it justify its disk and runtime? |

Every configuration uses identical held-out IDs and shuffle order.

Report:

- Macro-BA mean and standard deviation.
- Per-class recall.
- FGK and Gemini recall.
- Q1–Q4 results.
- NLL and top-three accuracy.
- Paired wins, ties and losses.
- Raw versus calibrated scores.
- Blind clustering ARI and false merges.
- Per-module runtime and memory.
- Actual deployable disk cost.
- Marginal CU cost.

For uncertainty, use prompt-resampled paired confidence intervals. The twenty rotations reuse the same 150 prompts. C:2584–2586 warns that treating them as independent underestimates uncertainty.

### Conditional spending gates

**Twin continuation**

Require a positive paired contribution from analytical twin evidence or a clear twin-specific diagnostic deficit. Promote the neural continuation only if it achieves:

- At least `+0.50 pp` Uneven.
- At least `+2.0 pp` FGK or targeted twin recall.
- No decline larger than `0.50 pp` independent singleton.

**Additional reader**

Require the admission conditions in Section 2.6.

**Decoder expansion**

Require positive paired held-out benefit over the corresponding simpler system and inspect the prompt-level uncertainty interval. If the result is inconclusive, preserve the simpler deployment path.

---

## 6.7 Phase 5 — Offline Kaggle certification

### Required exporter changes

The current exporter entry point is `export_offline_bundle`, X:806 onward. Its existing command has no additional CLI arguments:

```bash
python scripts/export_kaggle_offline_weights_bundle.py
```

Before running it for Stage M production, modify it to export:

- Complete reader-manifest references.
- Independent neural calibration coefficients.
- All whitening projections.
- Pair projection matrices.
- Per-view normalization constants.
- Fold-final EB means, whitening matrices and prompt covariance parameters.
- Degree-specific simplex coefficients.
- Calibrated B3 interaction matrices.
- Twin calibration and orientation.
- Decoder parameters.
- CPU feature tables.
- Artifact byte counts and SHA-256 digests.

Remove dependencies on unavailable historical features and scratch-directory matrices.

X:898–913 currently depends on a historical `W_pairs_25600d_pool_only.npz` basis. Retain it only if the deployed reader actually generates the associated input features.

### Required notebook changes

The existing notebook builder is:

```bash
python scripts/build_kaggle_offline_inference_notebook.py
```

NB:63 specifies its output:

```text
notebooks/vox_v3_kaggle_offline_code_submission.ipynb
```

Required modifications:

1. Replace generic adapter filename discovery at NB:305–329 with reader-manifest dispatch.
2. Introduce the exact Stage M Qwen8B NF4 Reader B loader.
3. Introduce the exact custom compact-reader loader.
4. Preserve `stage_m_spow75_unit_l2_rows`.
5. Load only local assets with `local_files_only=True` and `trust_remote_code=False`.
6. Reconstruct the calibrated analytical head from the serialized NPZ.
7. Generate all independent views from raw text.
8. Integrate the selected `ExactTwoFactorLOOEMModel` inference path.
9. Integrate `batched_exact_b3_subset_marginalized_permanent`.
10. Port the selected macro-BA decoder unchanged.
11. Enforce the global remaining-runtime budget.
12. Reject missing mandatory components instead of silently weakening the portfolio.

The current compact-reader implementation at NB:1490–1538 uses `AutoModelForSequenceClassification` and averages logits. It cannot reconstruct the proposed custom pooling and whitening path.

The current generic adapter discovery can also misroute a Stage M `adapter_model.safetensors` into the historical Qwen4B loader.

### Mandatory parity ladder

| Test | Acceptance |
|---|---|
| Model artifact hashes | Exact match |
| Tokenizer and preprocessing | Identical token IDs for reference inputs |
| Class and pair order | Exact match |
| Saved analytical NPZ replay | Maximum logit and pair difference `<1e-4` |
| Fresh process, raw text | Maximum logit difference `<1e-4` |
| Fresh process cosine | Minimum per-row cosine `>0.999` |
| Independent pointwise features | Unchanged by unavailable peers |
| Row permutations | Identical predictions after inverse permutation |
| B3 toy recurrence | Maximum error `<1e-12` |
| Full-group injectivity | All cohesive complete groups unique |
| Partial-group feasibility | No illegal duplicated predictions in injective groups |
| Final submission parity | Identical reference and notebook predictions |
| Mounted assets | `<12,000,000,000` bytes |
| Internet disabled | Complete successful inference |
| T4 elapsed time | `≤540 min` |

If mixed-precision or quantization differences prevent strict reload parity, identify and eliminate the numerical mismatch. Do not silently weaken the release threshold.

### Test matrix

Use fixed raw-text cases containing:

- Empty strings, whitespace and missing values.
- Single short sentences.
- Markdown, code blocks and original indentation.
- Unicode and multilingual passages.
- Punctuation-heavy outputs.
- Exactly 384, 408 and 409 token examples.
- Very long passages requiring a tail crop.
- Full and severely incomplete prompt groups.
- Adversarially similar unrelated prompts.

Run batch-size cases:

```text
N = 0, 1, 3, 18, 54, 126, 120, 360, 4,000
```

NB:2416–2663 already contains multiple structural smoke tests. Its current end-to-end smoke invocations use `allow_gpu_backbones=False` at several locations, including NB:2490,2502,2514,2561,2638.

A passing CPU smoke suite does not certify neural inference.

### Submission contract

Input:

```python
test_df[["id", "text"]]
```

Output:

```python
submission_df[["id", "model"]]
```

Required file:

```text
submission.parquet
```

NB:2129–2179 implements the current strict PyArrow writer and round-trip checker.

Validate:

- Exact column names and ordering.
- Exactly one output per input.
- Matching ID order.
- No missing or invalid model values.
- Membership in the official 18-class set.
- All expected IDs and no duplicates.
- Injectivity where required.
- A real successful Parquet readback.

E:1418–1425 currently catches Parquet exceptions and continues. Remove that exception suppression from the production verification path.

### Global inference deadline

Proposed allocation following C:2021–2051:

| Stage | Minutes |
|---|---:|
| Startup and dependency verification | 20 |
| Primary Qwen8B | 90 |
| Compact readers | 15 |
| CPU, clustering, DP and submission | 30 |
| Optional second decoder | 120 |
| Optional likelihood experiment | 180 |
| Safety reserve | 85 |
| **Total** | **540** |

Optional branches require independent disk admission. Having sufficient unused minutes does not authorize an oversized weight bundle.

For 4,000 passages, the primary 90-minute allocation requires

\[
4000/(90\times60)=0.741
\]

effective passages per second, including head-tail overhead.

Measure actual end-to-end throughput on the target runtime before accepting the budget.

---

## 6.8 Consolidated CU and elapsed-time forecast

### Core program

The following estimates assume one primary Qwen8B run, one compact development pair and one extraction/verification cycle.

| Work | T4 fallback | L4 scenario | A100 scenario |
|---|---:|---:|---:|
| Primary training throughput | 1.35/s measured | 3.0/s estimate | 8.0/s estimate |
| Primary training time | 50.10 h | 22.54 h | 8.45 h |
| Primary training CU | 108.72 | 108.66 | 110.58 |
| Extraction, startup and checkpoint overhead, proposed allowance | 4 h | 3 h | 2 h |
| Primary total CU estimate | 117.40 | 123.12 | 136.74 |
| Compact development pair, T4 | 10.85–21.70 | 10.85–21.70 | 10.85–21.70 |
| Primary plus compact development | **128.25–139.10** | **133.97–144.82** | **147.59–158.44** |

The L4 and A100 rows use throughput scenarios, not measured hardware results. The overhead figures are proposed allowances and must be updated with actual extraction telemetry.

### Pilot extraction interpretation

Your recorded extraction covers approximately:

\[
270528-243475+2699=29,752
\]

base rows, plus any long-passage tail windows.

An elapsed time exceeding 58 minutes implies base-row throughput below approximately

\[
29752/(58\times60)=8.55/s.
\]

This is an upper bound on the observed base-row throughput from the supplied elapsed-time lower bound. It is insufficient to predict exact Kaggle runtime.

Measure three separate quantities in every future extraction:

1. Base passages per second.
2. Actual crop windows per second.
3. Non-padding tokens per second.

### CU accounting rules

For each session log:

```text
session_id
gpu_name
gpu_capacity_gib
cu_per_hour
start_utc
end_utc
elapsed_seconds
successful_updates
committed_rows
non_pad_tokens
checkpoint_count
training_cu
extraction_cu
idle_cu
total_cu
remaining_balance
```

Use

\[
CU_{\mathrm{session}}
=
\frac{\text{elapsed seconds}}{3600}
\times CU_{\mathrm{hour}}.
\]

Include startup, extraction and idle time while the GPU runtime remains allocated.

Run CPU-only evaluation outside a billed GPU session whenever possible.

---

# Final execution decision

## Immediate priority order

1. **Preserve the existing 6,000-row Qwen pilot and inspect its independent validation output.**
2. Repair the CE pair export, retry-exhaustion handling, strict reload parity and training-state memory retention.
3. Verify durable interrupted-session recovery.
4. Qualify an A100 or L4 using the same sequence-length workload.
5. Launch one full-depth CE run only after the pilot passes the explicit spending gate.
6. Rebuild ModernBERT-base and RoBERTa-base into complete deployable checkpoints.
7. Evaluate the exact deployment portfolio under all 20 Category-1 rotations.
8. Spend additional CU on twin refinement or an orthogonal reader only after measuring conditional benefit.
9. Export and certify the actual internet-disabled Kaggle notebook.

## Definition of success

| Milestone | Target | Current evidence |
|---|---:|---|
| Full-depth 8B fits T4 | Successful training | **Established** |
| Zero pilot training failures | NaN/overflow/OOM = 0 | **Established** |
| Independent pilot BA | ≥45% proposed | Pending |
| Pilot FGK recall | ≥25% proposed | Pending |
| Strict fresh reload parity | `<1e-4`, cosine `>0.999` | Pending |
| Full independent reader | 75–80% strong target | Unverified |
| Full-group macro-BA | ≥90% | Plausible conditional target |
| Uneven macro-BA | ≥90% | Stretch target requiring additional evidence |
| Mounted weights | `<12 GB` | Requires actual serialized-weight accounting |
| Offline single-T4 execution | `≤9h` | Requires full rehearsal |

**The engineering recommendation is to fund a controlled Qwen8B replication, recover the compact readers properly, and make the raw-text offline pipeline the canonical evaluation system.** The existing evidence supports that investment. It does not yet support a claim that 0.9000 Uneven macro-BA is attainable with the proposed core portfolio alone.

The remaining 2,473 CU provides ample room for verification and carefully selected follow-up experiments. The limiting factors are now reader quality, deployment fidelity, twin discrimination and reliable training recovery.