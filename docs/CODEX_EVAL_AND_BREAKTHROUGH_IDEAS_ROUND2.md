# NameThatLLM VOX-V3 — Round-2 Empirical Evaluation

**Recommendation: Do not commit the next 50 GPU-hours to the full Qwen3-8B run yet.** Run a repaired, 18,000-row Qwen3-8B-Base CE pilot immediately after Compact BERT v2, then make a conditional choice between 8B and 4B.

The strongest finding from this audit is that the reported **−15.71 pp PLDA collapse is substantially confounded by how PLDA accuracy is calculated**. It does not establish that CE destroyed the embedding geometry.

I inspected all nine requested files directly, together with the historical Stage-K trainer, Stage-J cross-encoder experiments, Stage-H1 frontier results, decoder implementation, deployment scripts and actual saved Compact BERT artifacts. No files were modified, and no Python, training or benchmark commands were executed.

Throughout this report:

- **Measured** means recorded experimental results or directly inspected artifact sizes.
- **Derived** means arithmetic or mathematical consequences of inspected implementations.
- **Forecast** means a prospective engineering estimate. These are planning assumptions, with explicit baselines and uncertainty.

The requested external public-weight verification requires separate download approval under your standing instructions. Approval was unavailable during this audit, so that portion is restricted to local evidence. I have not invented checkpoint availability or parameter counts.

---

# Part 1 — M3 vs M4 vs M5

## 1.1 The actual benchmark improvement

### Measured — latest 20 rotations

| System | m=1 | m=6 | Uneven | m=12 | m=18 |
|---|---:|---:|---:|---:|---:|
| M0 Clean | 53.89 | 61.39 | 67.20 | 68.09 | 76.17 |
| **M3 Clean** | 61.01 | 68.59 | **72.04** | **72.34** | **80.23** |
| M4 Clean | 61.01 | **68.71** | 71.88 | 72.06 | 80.06 |
| M5 Clean | **61.17** | 67.32 | 70.18 | 70.87 | 78.11 |

Source — [latest dev summary, lines 114–543](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

### Derived — change since the master training plan

| System | Δ m=1 | Δ m=6 | Δ Uneven | Δ m=12 | Δ m=18 |
|---|---:|---:|---:|---:|---:|
| M3 | +0.90 | +0.92 | +0.38 | +0.95 | **+1.08** |
| M4 | +0.90 | +0.92 | +0.28 | +0.59 | +0.82 |
| M5 | +1.13 | +0.64 | **−0.17** | +0.34 | +0.01 |

Historical comparison — [master plan, lines 51–65](docs/STAGE_M_MASTER_TRAINING_PLAN.md).

The new calibration improved the full research council substantially more than the lean configuration. In particular, **M5 has effectively stalled on full groups and regressed slightly on Uneven**.

The faster evaluator is valuable. The previous evaluation recorded 4,587.05 seconds, versus 546.87 seconds now, an **8.39× end-to-end reduction**. The old evaluation included more model variants, so this is an observed workflow speedup, not an isolated kernel benchmark.

---

## 1.2 Why M3 beats M4

### First finding — the difference is statistically weak

The paired results are already present in the JSON.

| Layout | M4 − M3 | Paired SD | SE | t-stat | M4 W/T/L |
|---|---:|---:|---:|---:|---:|
| m=18 | −0.171 | 0.525 | 0.117 | −1.455 | 7/1/12 |
| Uneven | −0.163 | 0.572 | 0.128 | −1.273 | 8/2/10 |
| m=12 | −0.275 | 0.547 | 0.122 | −2.247 | 6/0/14 |
| m=6 | +0.122 | 1.382 | 0.309 | +0.394 | 11/3/6 |
| m=1 | 0.000 | 0.000 | 0.000 | 0 | 0/20/0 |

Source — [dev summary, lines 639–685](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

The approximate conventional 95% intervals for M4 minus M3 are:

- m=18: **[−0.416, +0.074] pp**
- Uneven: **[−0.431, +0.105] pp**
- m=12: **[−0.530, −0.020] pp**

These are descriptive intervals. The 20 rotations reuse the same 150 prompts, making the usual independent-replicate interpretation optimistic.

**Verdict:** M3 deserves the default position. The experiment does not establish a fundamental superiority of iterative LOO-EM over exact marginalization.

### Second finding — `psi` cannot explain the difference on a genuinely complete group

The implemented B3 distribution is:

\[
P(\pi\mid X_G)\propto
\exp\left[
\frac{\sum_i U_{i,\pi(i)}}{\tau}
+\frac{\psi}{\tau}
\sum_{\substack{a<b\\a,b\in\operatorname{Im}(\pi)}}G^{(m)}_{ab}
\right].
\]

For \(m=C=18\), every feasible injective assignment has the same image:

\[
\operatorname{Im}(\pi)=\{1,\ldots,18\}.
\]

Consequently, the entire second term is constant across assignments and cancels during normalization.

The implementation correctly applies the terminal Gram potential only when `2 <= m < C`.

Sources:

- [Domain adaptation implementation, lines 1661–1684 and 2028–2035](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py)
- [Evaluator, lines 2202–2230 and 2491–2493](scripts/evaluate_stage_m_90pct_breakthrough.py)

There is one qualification. The nominal full layout has a measured blind-cluster average size of **17.1**, with ARI 0.99668. Fragmented groups can still invoke `psi`.

That makes `psi` a possible contributor to the aggregate full-layout result through clustering errors, but it cannot explain differences inside correctly recovered 18-way groups.

### Third finding — M4 inherits calibration fitted for M3

This is the most important mathematical discrepancy.

The shared EB models generate OOF predictions through `_score_with_pack`, using the LOO-EM scoring pathway and QDA:

[Domain adaptation, lines 680–700](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py).

The four temperature parameters are fitted from those scores at lines 722–745. The degree-binned simplex is then fitted from the same predictions at lines 2334–2375.

M4 subsequently calculates different unaries through `compute_exact_b3_unary_and_gram`, while reusing those temperatures and simplex weights.

That gives the following comparison.

| Component | M3 | M4 |
|---|---|---|
| OOF calibration target | LOO-EM | Inherited LOO-EM |
| Prompt correction | Posterior residuals, uncertainty-weighted | Closed-form Gaussian integration |
| Partial-group QDA | Enabled | Disabled |
| Full-group QDA | LOO residual coordinates | Group-sum-corrected coordinates |
| Second inference iteration | Optional | None |
| Subset Gram potential | Disabled | Enabled |

The QDA asymmetry is explicit:

- M3 applies `qda_weight * W_minus / (W_minus + 2)` at [lines 566–574](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py).
- M4 applies QDA exclusively when `m == C`, with weight \(0.18(17/19)=0.1611\), at [lines 964–974](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py).

Therefore M4 loses an entire heteroscedastic correction on incomplete groups.

**My diagnosis:** M3's advantage is plausibly a mixture of calibration alignment, uncertainty-weighted residual estimation and partial-group QDA. The current comparison cannot isolate their contributions.

### Fourth finding — M4's EB blending coefficient is hitting its ceiling

I counted the saved per-rotation parameters directly.

| Parameter | Mean | Rotations at 0.85 ceiling |
|---|---:|---:|
| M3 full-group γ | 0.8156 | 4/20 |
| M4 full-group γ | **0.8404** | **17/20** |
| M3 partial γ | 0.8140 | 8/20 |
| M4 partial γ | **0.8225** | **11/20** |

Sources — [dev summary, lines 734–750 and 1383–2644](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json), [evaluator, lines 536–558](scripts/evaluate_stage_m_90pct_breakthrough.py).

The optimizer's upper bound is hard-coded as `hi=0.85`.

M4 is repeatedly asking for more EB weight than it can receive. Whether that would improve final BA requires evaluation, since the current blending objective minimizes unary NLL rather than final assignment loss.

This is a higher-priority calibration experiment than expanding the `psi` search.

### Fifth finding — no convincing evidence of a B3 numerical bug

The existing self-test results are excellent:

| Test | Measured error |
|---|---:|
| Exact MVN versus brute-force B3 | \(6.94\times10^{-16}\) |
| Fast DP versus NumPy | \(2.22\times10^{-15}\) |
| Shared multi-psi forward pass | \(6.22\times10^{-15}\) |
| Zero-psi control | 0 |
| Unavailable-peer corruption | 0 |

[Dev summary, lines 28–69](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

The brute-force Gaussian test explicitly sets `qda_weight=0.0`, however, so it does not certify the full practical QDA interaction. See [domain adaptation, lines 2627–2659](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py).

The inspected scaling is internally consistent:

\[
U=(1-\gamma)U_{\rm aff}+0.55\gamma U_{\rm EB}
\]

\[
G=(1-\gamma)G_{\rm aff}+0.55\gamma G_{\rm EB}.
\]

Both enter the permanent at \(\tau=0.55\).

The saved `psi` selections were:

| ψ | Rotations |
|---:|---:|
| 0 | 1 |
| 0.35 | 1 |
| 0.65 | 8 |
| 1.0 | 10 |

Mean ψ is 0.7775. Half the rotations choose the largest available value. The objective also includes `0.004*(psi-1)^2`, encouraging values near one.

There is little evidence of systematic excessive shrinkage.

### Recommended zero-GPU ablation

Run these variants on identical layouts and cached features:

1. M3 current.
2. M4 current with `psi=0`.
3. M4 with independently fitted B3 OOF temperatures and modality weights.
4. Variant 3 with γ ceiling increased to 1.0.
5. Variant 4 with partial-group canonical QDA.
6. M3 and M4 with QDA disabled on both.
7. Matched full-group QDA coordinates, identical γ and identical downstream decoding.

Report assignment NLL, BA and pairwise swap accuracy separately for recovered groups of size 18 and fragmented groups.

**Forecast:** +0.00 / +0.15 / +0.15 pp on m=1 / Uneven / m=18 for the best calibration-only improvement over current M3. Plausible range is approximately −0.3 to +0.5 pp. This estimate is anchored in the observed M3/M4 differences and their paired variation.

---

## 1.3 Exactly what M5 loses

The clean stream definitions are at [evaluator, lines 1551–1586](scripts/evaluate_stage_m_90pct_breakthrough.py).

The three explicitly removed top-level streams are:

1. `Qwen3_8B_Within`
2. `Gemma2_9B_Within`
3. `CrossPerp`

Their downstream consequences are broader than three removed logits.

| Removed information | Full implementation | Lean consequence |
|---|---|---|
| Qwen3-8B within-prompt scores | `q8_wa`, `q8_ws`, `q8_wl`, `q8_wo` | Removed |
| Gemma2-9B within-prompt scores | `gm_wa`, `gm_ws`, `gm_wl`, `gm_wo` | Removed |
| Cross-perplexity | `xp`, `Zxp196` | Removed |
| Frontier hidden evidence | `Z_frontier144` | Removed |
| Frontier pair evidence | `Pq8_h1`, `Pgm_h1`, `Pfr` | Removed |
| High-D pair stack | `P_highD_full` | Reduced to `P_highD_lean` |
| Joint EB representation | `JointCrossModal_full` | Reduced to lean features |
| Hodge evidence | Channels 1, 2, 9, 12 | Removed |
| Relative length restoration | 70% IndMLP + 30% CrossPerp | IndMLP alone |

Code references — [lines 770–781, 873–912, 994–995, 1065–1113, 1665–1666, 1837–1846, 1909–1915, 2374–2390](scripts/evaluate_stage_m_90pct_breakthrough.py).

The historical frontier representation includes early, middle and deep layers, opening-token residuals, function words and punctuation. See [Stage-H1 trainer, lines 2–22](scripts/colab_stage_h1_frontier_8b_9b_open_pool.py).

### The calibrated weights explain why this matters

| EB modality | Singleton weight | m=13–18 weight |
|---|---:|---:|
| `Z640` | 9.35% | 10.99% |
| Structural | 4.75% | 0.60% |
| Compact BERT `Z_white` | 29.04% | 9.66% |
| `P_highD_full` | 24.00% | **30.46%** |
| `Zxp196` | 3.31% | 3.47% |
| `Z_frontier144` | 9.88% | **31.62%** |
| Joint cross-modal | 19.66% | 13.19% |

[Dev summary, lines 760–795](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

The two largest large-group streams together receive **62.08%** of EB simplex mass. One is removed entirely and the other is reduced.

These weights establish reliance, not causal lift per stream.

### Derived — isolate the observed portfolio gap

| Contrast | m=1 | Uneven | m=18 |
|---|---:|---:|---:|
| M3 − M4 | 0.00 | +0.16 | +0.17 |
| M4 − M5 | −0.16 | **+1.70** | **+1.95** |
| M3 − M5 | −0.16 | +1.86 | +2.12 |

Roughly **91–92% of the observed grouped gap** remains when holding the broad inference method fixed at B3.

An exact attribution among Qwen8B, Gemma9B and CrossPerp is impossible from these configurations alone. It requires independently removing each feature family, including its pair and joint-representation contributions.

### Where the accuracy is being lost

| Diagnostic | M3 | M5 | Difference |
|---|---:|---:|---:|
| Uneven Q1 | 61.76 | 59.05 | +2.71 |
| Uneven Q2 | 69.12 | 66.06 | +3.06 |
| Uneven Q4 | 78.93 | 78.31 | +0.62 |
| Uneven FGK | 47.19 | 43.83 | +3.36 |
| Uneven GLM-5.3-Flash | 49.26 | 42.14 | **+7.12** |
| Uneven Gemini-3.8 | 69.23 | 64.50 | **+4.73** |
| Full FGK | 53.68 | 50.24 | +3.44 |

Sources — dev summary lines 222–263, 436–477, 944–1014 and 1236–1306.

The new deployable reader needs to recover **short-passage discrimination, within-prompt class separation and signed sibling-pair evidence**. A stronger standalone classifier alone is insufficient.

### Critical deployment qualification

The latest evaluator reports:

- Stage-K compact reader loaded.
- Stage-L H100 artifacts absent.
- Additional Stage-M packs empty.

[Dev summary, lines 71–76](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

The auto-loader recognizes only two specific Stage-M filenames at [evaluator lines 848–870](scripts/evaluate_stage_m_90pct_breakthrough.py). Neither the 6k pilot nor the versioned CE-v1 filename matches.

Furthermore, M5 still consumes Stage-K research caches. Stage K normalized competition streams using competition-wide RMS at [Stage-K trainer lines 916–920](scripts/colab_stage_k_single_passage_reader.py), and deletes the trained model at line 2182.

Consequently, **78.11% / 70.18% is a research reference for a lean feature configuration. Its reproduction from the currently saved deployable readers remains unverified.** The historical RMS normalization also weakens the strict passage-independence claim despite the current evaluator's successful corruption tests.

---

# Part 2 — Compact BERT collapse and Qwen3-8B decision

## 2.1 The PLDA collapse needs reinterpretation

### Measured

| Metric | Stage K | CE v1 | Δ pp |
|---|---:|---:|---:|
| ModernBERT OOF neural | 58.78 | 56.58 | −2.20 |
| ModernBERT OOF PLDA | 56.93 | 41.22 | **−15.71** |
| ModernBERT OOF fused | 59.22 | 56.63 | −2.59 |
| RoBERTa OOF neural | 54.77 | 56.25 | **+1.48** |
| RoBERTa OOF PLDA | 55.15 | 40.97 | −14.18 |
| RoBERTa OOF fused | 56.23 | 57.10 | **+0.87** |
| Ensemble OOF accuracy | 60.00 | 58.35 | −1.65 |
| tr55 BA | 57.58 | 52.92 | −4.66 |
| va25 BA | 57.60 | 53.07 | **−4.53** |

Sources:

- [Compact CE-v1 summary, lines 15–135](results/vox_v2_final/stage_m_bidirectional_ce_v1_summary.json)
- [Stage-K summary, lines 26–167](results/vox_v2_final/stage_k_openpool_single_reader_summary.json)

RoBERTa's neural and fused OOF results actually improved despite a 14.18-point PLDA decline.

That observation immediately challenges the hypothesis that CE universally destroyed the representation.

### Root cause A — the reported PLDA score is a residual component of a larger optimization

**Confirmed implementation issue in the interpretation of this metric.**

Stage K optimizes seven streams:

\[
S_K=w_0S_{\rm neural}+\sum_{v=1}^{6}w_vS_v.
\]

Its reported PLDA score discards the neural stream and retains the corresponding fitted coefficients.

Stage M instead optimizes nineteen streams:

\[
S_M=w_0S_{\rm neural}+w_1S_{\rm crossview}
+w_2S_{\rm QDA}+\sum_{v=1}^{16}w_{v+2}S_v.
\]

It then calculates PLDA accuracy using only the last sixteen terms:

```python
w_plda = np.maximum(w_hat[3:], 1e-3)
oof_plda = sum(w_plda[vi] * norm_oof[3 + vi] for vi in range(n_views))
```

[Compact trainer, lines 1222–1250](scripts/colab_stage_m_bidirectional_large_backbone.py).

These coefficients were selected to complement neural, cross-view and QDA predictions.

### Derived — recorded PLDA coefficient mass

| Encoder | Stage-K PLDA coefficient sum | CE-v1 sum | CE-v1 zero-weight views |
|---|---:|---:|---:|
| ModernBERT | 1.7172 | 0.2176 | **13/16** |
| RoBERTa | 2.9192 | 0.2327 | **13/16** |

The coefficient magnitude itself does not change argmax under common scaling. The decisive issue is which views survive and their relative coefficients.

The CE-v1 optimizer has assigned almost all useful information to the three stronger heads and retained only three individual PLDA views per encoder.

Meanwhile:

| CE-v1 analytical head | ModernBERT | RoBERTa |
|---|---:|---:|
| Individual-view residual PLDA | 41.22 | 40.97 |
| Joint cross-view PLDA | **51.81** | **52.97** |
| Chernoff QDA | **53.56** | **54.46** |

The joint cross-view results exceed reported PLDA by 10.59 and 12.00 points respectively.

**Required correction:** independently optimize a PLDA-only blender on prompt-disjoint calibration predictions and evaluate it on the untouched validation partition. Also report equal-weight and best-single-view controls.

Until then, the −15.71 pp number cannot serve as an estimate of CE-induced geometric damage.

---

## 2.2 Root cause B — Stage-K OOF and Stage-M OOF are different experiments

Stage K's 18,079 calibration rows come from 1,100 especially rich prompts selected from the high-coverage portion of the corpus.

Those rows are included in first-pass SGD.

The trainer captures pre-gradient neural scores before the calibration slices, then trains through those slices. It excludes calibration prompts from subsequent mining.

[Stage-K trainer, lines 281–330, 513–518, 1685–1708 and 2158–2197](scripts/colab_stage_k_single_passage_reader.py).

Its analytical folds are disjoint at the head-fitting level, but its final encoder has seen those calibration passages.

Stage M instead uses:

- 243,578 SGD rows.
- 18,899 disjoint head-fitting rows.
- 8,051 disjoint validation rows.

[Compact trainer, lines 588–665](scripts/colab_stage_m_bidirectional_large_backbone.py).

Assuming the same 59,557 purified prompts recorded by Stage K, the new 7% partition contains approximately 4,169 prompts.

| Property | Stage K | Stage M |
|---|---:|---:|
| Calibration rows per prompt | **16.44** | **4.53** |
| Calibration rows seen in SGD | Yes, once | No |
| Prompt selection | Dense mirrors | Random prompt partition |
| Competition RMS | Competition-wide | Frozen head-fit OOF |

The calibration distribution has changed dramatically. Sparse prompts yield less within-prompt information and lower pair co-occurrence.

Some historical OOF inflation is plausible. Its magnitude cannot be identified from the summaries.

Importantly, the **−4.53 pp va25 decline remains a genuine observed transfer regression**. The OOF confound does not explain it away.

---

## 2.3 Root cause C — supervision and training exposure

The Stage-K hybrid objective contains substantially more than ordinary CE:

\[
L=0.45L_{\rm CE}+0.35L_{\rm swap}+0.20L_{\rm SupCon/XBM}.
\]

It includes Q1 weighting, same-prompt sibling margins, cross-batch negatives, and focal/prior-adjusted mining rounds.

[Stage-K trainer, lines 1348–1437](scripts/colab_stage_k_single_passage_reader.py).

CE v1 returns immediately at the CE branch, bypassing these mechanisms.

[Compact trainer, lines 1753–1817](scripts/colab_stage_m_bidirectional_large_backbone.py).

### Derived training exposure

Stage K:

\[
270,528+(827+527)\times72\approx368,016
\]

nominal row presentations per reader.

CE v1 used 243,578.

Therefore Stage K received approximately **51.1% more nominal training presentations**, including 97,488 targeted mining presentations.

V2's current defaults use 18% and 12% mining fractions, yielding approximately:

\[
243,578\times1.30=316,651.
\]

That remains below the historical Stage-K exposure.

**Diagnosis:** losing same-prompt supervision and targeted replay is a leading explanation for the real va25 decline. The existing experiments cannot separate those effects from the LR, pooling and sampling changes below.

---

## 2.4 Root cause D — `legacy_6view` does not reproduce Stage K

This is particularly important for the live v2 rerun.

| Property | Stage K | Stage-M `legacy_6view` |
|---|---|---|
| Intermediate layers | L/4, L/2, final | L/3, 2L/3, final |
| Pooling | Early, middle, final, opening, closing, embedding | CLS/open, function, punctuation, content, closing, embedding |
| Neural projection input | 5H | 4H |
| Linear/cosine head | Cosine + 0.35 linear | Same family plus MSD |
| Per-view whitened capacity | At most 18 | Up to 48 |
| Combined whitened dimension | 216 | Up to 576 |

References:

- [Stage-K trainer, lines 1302–1341 and 789–794](scripts/colab_stage_k_single_passage_reader.py)
- [Compact trainer, lines 1593–1677 and 971–1012](scripts/colab_stage_m_bidirectional_large_backbone.py)

More importantly, the Stage-M `pool_mode` branch occurs **after the neural logits have been computed**, at line 1667.

Switching from `multilayer_roles` to `legacy_6view` primarily changes the analytical views returned. It does not restore Stage K's neural pooling architecture.

If v2 improves, the result will support the changed recipe collectively. It will not isolate CE versus hybrid.

---

## 2.5 Root cause E — the LR discrepancy is substantial

Stage K uses a flat backbone LR and 8× head multiplier.

Stage M uses `LLRD=0.92` and a 6× head multiplier.

[Stage-K trainer, lines 2000–2006 and 2383–2384](scripts/colab_stage_k_single_passage_reader.py), [Compact trainer, lines 121–127, 1685–1728 and 2738–2739](scripts/colab_stage_m_bidirectional_large_backbone.py).

The saved configs confirm 22 ModernBERT layers and 12 RoBERTa layers.

### Derived LRs

| Encoder | Stage-K backbone | Stage-M lowest block | Stage-K head | Stage-M head |
|---|---:|---:|---:|---:|
| ModernBERT | 2.80e−5 | **4.86e−6** | 2.24e−4 | 1.68e−4 |
| RoBERTa | 2.60e−5 | **1.04e−5** | 2.08e−4 | 1.56e−4 |

ModernBERT's earliest block receives approximately **17.4% of its Stage-K LR**.

That is a credible under-adaptation mechanism, particularly for punctuation, token-boundary and lexical features.

Other differences include:

- First-pass label smoothing changed from 0.05 to 0.015.
- Maximum T4 training length changed from 224 to 320.
- Stage K reconstructed cropped whitespace, whereas Stage M preserves raw byte spans.
- Stage M adds occasional closing-window training.
- Effective batch size remains 72, but v1's actual microbatches were 16 and 32 versus Stage K's 72.

Cropping and LR are legitimate confounders. Neither can be assigned a specific share of the regression.

### My causal ranking

| Explanation | Assessment |
|---|---|
| PLDA residual-weight reporting | **Confirmed major metric confound** |
| Dense versus random calibration prompts | **Confirmed major distribution change** |
| Historical calibration exposure to SGD | Confirmed, uplift unknown |
| Removal of hybrid and mining | High-probability contributor to real transfer loss |
| LLRD and smaller head LR | High-priority confound |
| Changed neural pooling architecture | Material confound |
| 1,536-D competition-side FWL dilution | Plausible downstream problem, cannot cause original per-view OOF result |
| Cosine versus CE head | Incorrect distinction, both pipelines have cosine and linear heads |
| Cropping alone | Insufficient evidence |

---

## 2.6 Two additional Compact BERT findings

### A. The saved readers occupy 1.132 GB

I inspected the actual directories and tensor headers.

| Artifact | Measured unpacked bytes |
|---|---:|
| ModernBERT complete reader | 614,506,716 |
| RoBERTa complete reader | 517,015,922 |
| **Total** | **1,131,522,638** |

Both saved model configurations specify `float32`. The safetensors headers also contain `F32`.

- [ModernBERT config](results/stage_m_deployable/deployable_modernbert_base/hf_model/config.json)
- [RoBERTa config](results/stage_m_deployable/deployable_roberta_base/hf_model/config.json)

The trainer calculates hypothetical FP16 size using `numel()*2 / 1024²` at [line 2839](scripts/colab_stage_m_bidirectional_large_backbone.py), then saves the unconverted FP32 models at lines 2905–2927.

The reported 531.5 is therefore **MiB of hypothetical FP16 parameters**.

Converting just the two base tensor files to FP16 would project approximately **0.584 GB** total including the remaining existing files.

That conversion needs its own raw-text parity test and potentially a refitted analytical head.

### B. Verify v2 cache provenance immediately

The current trainer reuses completed backbone files by tag at [lines 3194–3210](scripts/colab_stage_m_bidirectional_large_backbone.py).

The checkpoint resume pathway checks partition identity but does not establish that loss, pooling and mining settings match the requested experiment.

For v2, inspect:

- Each encoder's own `loss_mode`.
- Each encoder's own `pool_mode`.
- Two nonempty mining reports.
- Unique training run and checkpoint directories.
- Actual elapsed time and visited rows.

The top-level summary writes several settings directly from CLI arguments. Those settings alone cannot prove a fresh v2 run occurred.

---

# 2.7 Qwen3-8B — retain CE for Stage 1?

## Yes. Retain CE for the next controlled experiment.

**Do not switch the full run to the current `--loss-mode full` implementation in response to Compact BERT's results.**

The causal trainer's full objective is:

\[
L_{\rm full}=0.85L_{\rm CE}+0.10L_{\rm P28}+0.05L_{\rm family}.
\]

It contains neither same-prompt swap loss nor SupCon nor hard-negative replay.

[Qwen trainer, lines 1407–1438](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

Consequently, changing this flag would not reproduce the most promising parts of Stage K.

### Measured — 6k pilot

| Metric | Result |
|---|---:|
| Rows committed | 6,000 |
| Training throughput | 1.345 passages/s |
| Training elapsed | 4,460.12 s |
| End-to-end elapsed | 10,256.63 s |
| Peak reserved | 7.74 GiB |
| Raw neural validation BA | 31.43% |
| Multiview validation BA | **43.19%** |
| Analytical improvement | **+11.76 pp** |
| Q1 → Q4 | 34.77 → 51.33% |
| FGK macro recall | 25.39% |
| tr55 / va25 | 43.11 / 42.84% |
| Reload maximum difference | **0.005248** |

[Pilot summary, lines 1–85](results/vox_v2_final/stage_m_qwen3_8b_qlora_pilot6000_summary.json).

Three important corrections:

1. The tr55–va25 difference is **−0.27 pp**, small but nonzero.
2. The pilot's reload error is **52.48×** the current `1e-4` requirement.
3. The large analytical improvement demonstrates useful recoverable geometry. It does not establish that the full-depth reader will reach the original 75–80% forecast.

### The pilot used an unusually short optimization schedule

The trainer constructs its cosine schedule from the number of batches actually selected by `pilot_rows`.

[Qwen trainer, lines 552–592 and 2287–2296](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

| Run | Optimizer steps | Warmup steps |
|---|---:|---:|
| 6,000 | 94 | 10 |
| 18,000 | 282 | 14 |
| 243,578 | **3,806** | **190** |

The 6k model was already near its cosine LR floor at step 94. The full model would still be warming up at that point.

The pilot is a short independently scheduled training experiment. Extrapolating its learning curve directly to 243k would be unreliable.

### My recommended Stage-1 configuration

| Setting | Recommendation |
|---|---|
| Backbone | Qwen3-8B-Base |
| Pooling | Reader B |
| Loss | CE, smoothing 0.015 |
| LoRA | r16, alpha24, rsLoRA |
| Adapter LR | 6e−5 |
| Head LR | 2e−4 |
| Training length | 320 |
| Effective / micro batch | 64 / 2 |
| Eval batch | **8**, using supplied live telemetry |
| Initial schedule | One epoch |
| Neural P28 contribution under CE | **Zero** |
| Extra gradient epochs | Conditional Stage 2 only |

The current trainer has already incorporated many Phase-0 repairs, including retry exhaustion, finite-gradient checks, dtype alignment, CE P28 exclusion and checkpoint generations.

References — [lines 808–828, 1096–1128, 1526–1587, 1774–1841 and 2345–2468](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

However, its resume-equivalence test uses a fake Torch implementation and a small CPU model. See [test file, lines 1048–1093](scripts/test_stage_m_qwen3_8b_qlora_270k.py). That provides useful logic coverage, with real NF4/T4 interruption equivalence still requiring verification.

The current fresh-model reload is also performed in the same process.

### Decision gate

Apply the original master plan's amber-pilot gate.

| 18k outcome | Decision |
|---|---|
| Fused ≥52%, FGK ≥30%, strict reload passes | Proceed to 8B full-run qualification |
| Fused 48–52% or FGK 25–30% | Run matched 4B challenger and targeted objective comparison |
| Fused <48% or FGK <25% | Hold 8B and investigate representation/schedule |
| Reload or checkpoint integrity failure | Stop progression regardless of BA |

The 52% and 30% targets come from [master plan line 206](docs/STAGE_M_MASTER_TRAINING_PLAN.md). The lower decision boundaries are my proposed operating thresholds.

---

# Part 3 — Breakthrough ideas under T4 constraints

## 3.1 Forecast methodology

The original plan's contextual recovery formula remains useful as a sensitivity model.

Using the latest M3 results:

\[
r_U=\frac{72.04-61.01}{100-61.01}=0.2829
\]

\[
r_{18}=\frac{80.23-61.01}{100-61.01}=0.4929.
\]

Holding those recovery rates constant gives:

\[
\Delta U\approx0.7171\Delta S_1
\]

\[
\Delta F_{18}\approx0.5071\Delta S_1.
\]

These are heuristic transfer multipliers. The singleton and grouped layouts involve different sampling and decoding mechanisms.

| Hypothetical singleton BA | Projected Uneven | Projected m=18 |
|---|---:|---:|
| 65% | 74.90% | 82.25% |
| 70% | 78.49% | 84.79% |
| 75% | 82.07% | 87.32% |
| 80% | 85.66% | 89.86% |
| 85% | 89.24% | 92.39% |

**Reaching 90% Uneven requires approximately 86.06% singleton BA at today's contextual recovery rate.**

Another route is materially improving the recovery rate itself.

The latest M3 still requires eliminating **64.24% of remaining Uneven errors** and **49.42% of remaining full-group errors**.

This is why I would treat 90% Uneven as an aspirational research target.

---

## Idea 1 — Full-depth Qwen3-8B versus Qwen3-4B

### Derived compute economics

Using the measured 1.345 passages/s and the plan's 2.17 CU/hour:

\[
T=\frac{N}{3600v},\qquad CU=2.17T.
\]

| Experiment | Throughput | Training hours | Training CU |
|---|---:|---:|---:|
| 8B 18k pilot | 1.345 measured | 3.72 | 8.07 |
| 8B full | 1.345 measured | **50.31** | **109.16** |
| 4B full, 1.5× | 2.018 estimated | 33.54 | 72.78 |
| 4B full, 2× | 2.690 estimated | **25.15** | **54.58** |

The current 4B catalog entry already exists at [Qwen trainer lines 128–136](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

The 6k experiment spent an additional 5,796.51 seconds outside the training loop. If that overhead remains unchanged, the complete 8B run becomes approximately **51.92 h / 112.66 CU**, before multi-session interruption overhead.

For seven resumed sessions, I would reserve **55–60 h / 119–130 CU**. This is a contingency budget, not a measured completion time.

### Kaggle economics

| Reader | Mounted disk budget | Peak VRAM | 4k extraction |
|---|---:|---:|---:|
| Qwen8B | 7.00 GB plan ceiling | 7.03 GiB supplied sweep | 10.84 min supplied-rate projection |
| Qwen8B historical pilot | Same budget | 7.74 GiB pilot peak | 12.79 min measured-rate projection |
| Qwen4B | 3.40 GB plan ceiling | ≤10 GiB admission ceiling | 5.4–8.5 min estimated |
| Compact BERT pair | **1.132 GB actual** | ≤4 GiB per-reader plan ceiling | 0.46 min projected |

The 8B pilot JSON records 517.72 seconds for 2,699 rows. The 6.15 passages/s and 7.03 GiB sweep were supplied separately by you and are not recorded in that JSON.

The 4B speed and VRAM assumptions still require a real pilot.

### Forecast — conditional improvement over current M5

The planning case assumes a genuinely useful 8B reader delivers a fused singleton score near 67%, corresponding to the lower end of the master plan's useful-reader target. For 4B, I use a more conservative 64% scenario, informed by the historical partial-band reader and complementarity results.

| Reader | Δ m=1 | Δ Uneven | Δ m=18 | Risk |
|---|---:|---:|---:|---|
| 8B full, useful-reader scenario | **+5.83** | **+4.18** | **+2.96** | Medium-high |
| 4B full, conservative useful scenario | +2.83 | +2.03 | +1.44 | Medium |
| Unsuccessful transfer | 0 or negative | 0 or negative | 0 or negative | Material |

These are conditional scenarios, not statistically estimated expected values. The current pilot does not establish the probability of either outcome.

Historical evidence supporting a 4B challenger includes the 57.57% singleton result from partial-band LoRA and the +5.33/+5.46 pp historical within-prompt FWL lift, documented at [BERT versus Qwen evaluation, lines 54–66 and 114–121](docs/BERT_VS_QWEN_BASE_MODEL_SELF_EVALUATION.md).

### Recommendation

Prefer 8B if the repaired 18k pilot clears its gate and demonstrates complementary FGK/Q1 errors.

Prefer 4B if its matched pilot delivers similar held-out quality and materially faster throughput.

With 2,460 CU available, the binding constraint is the **single active GPU VM and elapsed time**, followed by mounted disk.

---

## Idea 2 — Native Qwen token-surprisal, entropy and rank features

**Worth testing, but the proposed extraction is not currently available for free.**

The current trainer imports `AutoModel` and obtains `last_hidden_state` directly.

[Qwen trainer, lines 1345–1348 and 2198–2206](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

It does not instantiate the causal LM output head.

### Derived storage requirement

The inspected Stage-H1 architecture description gives:

\[
V=151,936,\quad d=4096.
\]

An untied dense FP16 vocabulary projection requires:

\[
151936\times4096\times2
=1,244,659,712\text{ bytes}.
\]

That is **1.245 GB mounted disk or 1.159 GiB resident memory**, assuming a separate FP16 head. Verify actual checkpoint tying before budgeting it.

At `eval_bs=8`, length 384, a naive FP32 logits tensor alone costs:

\[
8\times384\times151936\times4
=1.739\text{ GiB}.
\]

A 128-token FP32 vocabulary chunk costs **74.19 MiB** per logits-sized buffer.

### Implementation

Reuse the existing final hidden states and apply a separately loaded, verified output projection in 64–128-token chunks.

For valid shifted targets:

\[
s_t=\log\sum_v e^{z_{tv}}-z_{t,x_{t+1}}
\]

\[
H_t=\log\sum_v e^{z_{tv}}-\sum_vp_{tv}z_{tv}
\]

\[
r_t=1+\sum_v\mathbf1[z_{tv}>z_{t,x_{t+1}}].
\]

Extract:

- Mean, variance and quantiles of surprisal.
- Entropy and excess surprisal \(s_t-H_t\).
- Rank-1, top-5, top-20 and tail-rank frequencies.
- Opening, closing and interior statistics.
- Punctuation, whitespace and function-token conditional residuals.
- Byte-normalized likelihood.
- Surprisal autocorrelation and curvature.

The repository already contains much of this machinery:

- [Stage-E cross-perplexity trainer, lines 26–28 and 139–172](scripts/colab_stage_e_multilineage_cross_perplexity.py)
- [Full-vocabulary Fisher trainer, lines 541–563](scripts/colab_80pct_fisher_and_second_observer.py)

There is also a significant semantic issue. With the classification LoRA active, these are observer scores from a classifier-adapted model. If the objective is genuine frozen-base likelihood, an adapter-disabled second transformer pass may be necessary.

Intermediate-layer logit lenses additionally need compatible final normalization and separate calibration.

### Historical evidence

The historical full-vocabulary Qwen4B token-choice Fisher achieved **28.41% singleton BA**. The seven-observer Stage-E cross-perplexity panel achieved **22.81% va25 standalone**.

[Historical audit, line 69](docs/BERT_VS_QWEN_BASE_MODEL_SELF_EVALUATION.md) and [Stage-E summary, lines 1–36](results/vox_v2_final/stage_e_cross_perp_summary.json).

That supports investigating residual complementarity, with little basis for budgeting a multi-point breakthrough.

### Forecast

| Item | Estimate |
|---|---:|
| Incremental Δ m=1 / Uneven / m=18 | **+0.20 / +0.30 / +0.30 pp** |
| Plausible range | −0.3 to +0.8 pp |
| Additional SGD | 0 |
| T4 development extraction | 0.5–2 h / 1.09–4.34 CU, provisional |
| Mounted disk | +1.245 GB if separate FP16 head |
| Peak VRAM | Approximately 8.5–10 GiB with chunking |
| Kaggle incremental runtime | 2–10 min provisional |
| Risk | Medium-high |

Runtime estimates are engineering allowances. No inspected file contains a same-pass 8B vocabulary-head benchmark.

**Priority:** after reader and projection validation.

---

## Idea 3 — Same-prompt listwise and swap supervision

**This is the strongest objective-level research direction in the list.**

The causal trainer sorts rows by token length before splitting into microbatches:

[Qwen trainer, lines 1710–1756](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

With microbatch size two, ordinary gradient accumulation does not preserve pairwise computation graphs across microbatches.

### Recommended first implementation — explicit intact pairs

Use the master plan's Stage-2 allocation:

- 48 natural rows.
- Eight same-prompt pairs, comprising 16 rows.
- Effective batch 64.
- Preserve each pair inside one microbatch.
- Sort pairs by their maximum token length, never independently by row.
- Sample exclusively from the SGD partition.
- Construct confusion weights from training-only predictions.

For true labels \(a,b\):

\[
d_{ij}^{ab}=
\frac12[(s_{ia}-s_{ib})+(s_{jb}-s_{ja})].
\]

Use:

\[
L_{\rm swap}=\operatorname{softplus}(0.5-d_{ij}^{ab})
\]

and:

\[
L=0.80L_{\rm CE}+0.10L_{\rm swap}+0.10L_{\rm P28}.
\]

Normalize CE by the number of rows and swap loss by valid pairs. Accumulation weights must preserve those denominators.

The sampler should mix uniform intra-clade examples and clipped confusion-weighted pairs.

### Exact listwise alternative

For a selected prompt and its observed label set \(S_g\), use conditional assignment likelihood:

\[
L_g=
-\sum_i s_{i,y_i}/\tau+
\log\operatorname{perm}\left[\exp(S_{g,S_g}/\tau)\right].
\]

This directly optimizes assignment discrimination while CE retains information about class identity and absent rivals.

The existing exact subset-permanent machinery gives the conceptual basis. Its NumPy/native evaluator is not a differentiable training implementation.

A low-memory gradient-cache design would:

1. Fix the selected training rows and their crops.
2. Cache detached logits under training-mode dropout while retaining RNG states.
3. Compute the compact listwise loss and its logit derivatives.
4. Restore each microbatch RNG state.
5. Replay its transformer forward and backpropagate the cached output gradient.
6. Clip and commit only after all microbatches succeed.

For small clade subsets, a differentiable subset DP or exact permutation enumeration is practical at the loss layer. Full 18-way differentiation should wait until the small-clade version wins.

### Cost

The planned 761-step continuation contains 48,704 row presentations.

| Variant | T4 hours | CU |
|---|---:|---:|
| Simple intact-pair continuation | 10.06 baseline | 21.83 |
| With padding and sampling allowance | 11–13 | 23.87–28.21 |
| Gradient-cache listwise continuation | 12–16 estimated | 26.04–34.72 |

The cache forecast includes additional no-gradient forwards. At the supplied extraction throughput, replaying a separate 48,704-row no-gradient pass alone would require approximately 2.20 hours.

### Forecast

- Intact swap continuation: **+0.30 / +0.70 / +0.90 pp**.
- Plausible range: −0.5 to +1.5 pp.
- Additional mounted model disk: approximately zero if replacing the Stage-1 adapter.
- Additional Kaggle time and VRAM: approximately zero under the same inference architecture.
- Risk: medium.

These estimates are anchored in historical hybrid supervision and the measured sibling error burden. No isolated Qwen swap ablation exists yet.

---

## Idea 4 — Compact twin cross-encoder

You have already tested a meaningful version of this idea.

### Measured Stage-J results

| Pair | Historical va25 swap accuracy |
|---|---:|
| Fable / GLM | 76.32% |
| Fable / GLM-Flash | 68.42% |
| Fable / Kimi | 89.47% |
| GLM / GLM-Flash | 68.42% |
| Gemini 3.7 / 3.8 | 73.68% |
| Luna / Sol | 84.21% |

[Stage-J cross-encoder summary, lines 1–54](results/vox_v2_final/stage_j_cross_encoder_twins_summary.json).

The two 520-step readers consumed approximately 1,227 seconds of reported encoder time. Total experiment runtime was 1,836.58 seconds.

The more revealing historical ablation is:

| Historical 119-prompt rotated CV | BA |
|---|---:|
| Clean I4 Q4 Hodge | 78.24 |
| + Short Q1 cross-encoder | 78.29 |
| + Short Q1 cross-encoder and V-free QKT | 78.30 |

[Stage-J quadratic Hodge results, lines 2596–2764](results/vox_v2_final/stage_j_quadratic_hodge_va25_summary.json).

The isolated historical cross-encoder gain was **+0.05 pp**.

A good swap classifier does not automatically yield a useful system-level correction.

### Proposed improvement — train explicit absent-rival rejection

Use the existing antisymmetric architecture:

\[
e_{ij}^{ab}=\frac{f_{ab}(x_i,x_j)-f_{ab}(x_j,x_i)}{2}.
\]

Add a symmetric relevance head:

\[
q_{ij}^{ab}=P(\{y_i,y_j\}=\{a,b\}\mid x_i,x_j).
\]

Train three situations:

1. Both rivals present.
2. Exactly one rival present.
3. Neither rival present.

The latter two must suppress the edge contribution.

At inference:

- Use only visible members of the recovered group.
- Compute an initial permanent posterior.
- Select ambiguous pairs or clades.
- Apply clipped relevance-weighted edge corrections.
- Recompute the assignment with the existing B3 potential when enabled.
- Fit all thresholds and weights on disjoint analytical calibration prompts or active training folds.

The current evaluator already implements absent-twin single-row corrections for partial groups at [lines 1214–1249](scripts/evaluate_stage_m_90pct_breakthrough.py). The proposed relevance head should complement that mechanism without duplicating its correction.

### Derived workload

With 4,000 rows and groups capped at 18:

\[
\sum_g {m_g\choose2}\leq4000\times17/2=34,000
\]

unordered edges.

The historical experiment evaluated 18,173 tr55/va25 edges. Its elapsed-time residual after subtracting training telemetry is approximately 609 seconds, including other overhead.

Linear scaling gives a rough allowance of 2.24 minutes for 4,000 gated edges, or 19 minutes for 34,000 edges. These are not direct GPU throughput measurements.

### Forecast

| Item | Estimate |
|---|---:|
| Δ m=1 / Uneven / m=18 | **0.00 / +0.20 / +0.35 pp** |
| Historical replication | 0.51 h / 1.11 CU |
| Redesigned training allowance | 2–5 h / 4.34–10.85 CU |
| Mounted weights | 0.3–0.6 GB FP16 |
| Peak VRAM | 3–6 GiB estimated, sequential |
| Kaggle inference | 2–8 min gated |
| Risk | High |

I would defer this until the faster, representation-based sibling corrections have been exhausted.

---

## Idea 5 — Supervised multi-layer projection and FWL covariance repair

**Highest-priority analytical experiment.**

### The dimension problem is real

The active `tr_r` contains approximately 1,457 rows and 81 prompts.

After removing prompt means:

\[
\operatorname{rank}(X_{\rm within})\le1457-81=1376.
\]

A 1,536-dimensional concatenation therefore has at least 160 unidentifiable raw covariance directions before accounting for additional class-model degrees of freedom.

A five-fold training subset has an even tighter rank ceiling.

The current EB implementation already applies shrinkage and Woodbury-style low-rank projection, so this is primarily a generalization and conditioning problem.

[Domain adaptation, lines 240–319 and 387–418](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py).

Two important details:

- The available `max_pca_dim` option defaults to `None`.
- The evaluator constructs EB models without setting it at [lines 1827–1835](scripts/evaluate_stage_m_90pct_breakthrough.py).

The plan's 96/192/384 dimensionality ablation has not been enforced by this evaluator.

### Additional mathematical defect in Compact BERT

The compact trainer estimates class effects by averaging prompt-demeaned observations:

```python
mu_cls[c] = np.mean(Xw[mc], axis=0)
```

It fixes the subset mean in the covariance residual, but does not solve the complete FWL class-effect equations.

[Compact trainer, lines 932–952](scripts/colab_stage_m_bidirectional_large_backbone.py).

The Qwen trainer does solve them correctly at [lines 599–646](scripts/colab_stage_m_qwen3_8b_qlora_270k.py):

\[
\tilde X=M_PX,\qquad\tilde Y=M_PY
\]

\[
\hat B=(\tilde Y^\top\tilde Y+\lambda I)^{-1}
\tilde Y^\top\tilde X.
\]

This discrepancy becomes particularly relevant when average head-fit prompt coverage falls from approximately 16.44 to 4.53 rows.

A second issue is that compact Chernoff QDA requests 24 generalized eigenvectors at [lines 1053–1061](scripts/colab_stage_m_bidirectional_large_backbone.py). An 18-class centered between-class matrix has rank at most 17.

The Qwen implementation already caps the rank at 17 and checks numerical rank at [lines 754–762](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

### Implementation blueprint

1. Port the exact Qwen FWL centroid solver into Compact BERT.
2. Cap discriminative QDA rank at `min(17, numerical_rank)`.
3. Retain the class-discriminative whitened subspace.
4. Add independent within-clade pair axes.
5. Select residual axes using within-prompt covariance, rather than raw total variance alone.
6. Compare dimensions 96, 192 and 384 independently per reader.
7. Evaluate individual reader EB models separately before allowing a joint concatenation.
8. Fit every supervised projection on the applicable training fold.

Keep the old unrestricted representation as the control.

### Forecast

| Item | Estimate |
|---|---:|
| Δ m=1 / Uneven / m=18 | **+0.30 / +0.60 / +0.70 pp** |
| Plausible range | −0.4 to +1.2 pp |
| T4 training | 0 h / 0 CU |
| Additional disk | 0.6–2.4 MB for a single 1,536×96–384 FP32 projection |
| Additional VRAM | 0 if CPU-side |
| Kaggle time | Under 1 minute planning allowance |
| Risk | Low–medium |

The GPU cost assumes the necessary hidden views have been retained. Rebuilding raw Open Pool heads may require re-extraction because the saved deployment directories contain fitted heads rather than every head-fit passage representation.

---

## Idea 6 — Authentic target-model likelihoods

### Local checkpoint audit

The repository establishes the 18 class identities at [Qwen trainer lines 79–98](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

| Publisher | Exact competition labels | Authentic checkpoint verified locally |
|---|---|---|
| Anthropic | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` | None |
| Google | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` | None |
| OpenAI | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` | None |
| Z.ai | `glm-5.3`, `glm-5.3-flash` | None |
| Moonshot | `kimi-k3` | None |
| Alibaba | `qwen3.8-max` | None |

**Verified authentic candidates in the inspected workspace: 0/18.**

Current public availability remains externally unverified. The model names and release families alone cannot establish whether exact generator weights are public.

The seven models in [Stage-E's observer summary, lines 2–31](results/vox_v2_final/stage_e_cross_perp_summary.json) are proxy models.

### Hard physical bounds

Even if authentic weights become available, the mounted-disk contract imposes the following idealized limits.

| Quantization | Maximum total parameters under 12 GB | Maximum additional parameters with 8.482 GB core |
|---|---:|---:|
| FP16 | <6.00B | <1.76B |
| INT8 | <12.00B | <3.52B |
| INT4 | <24.00B | <7.04B |
| INT3 | <32.00B | <9.38B |
| INT2 | <48.00B | <14.08B |

Derived from \(D=Pq/8\), excluding quantization metadata, embeddings, tokenizer files and runtime overhead.

For mixture-of-experts models, mounted disk depends on **total stored parameters**, even when only a fraction are activated per token.

There is also a conditioning limitation. The competition supplies response text without the original generation prompt, system instructions or decoding settings. Teacher-forced response-only likelihood remains a useful statistic, with potentially substantial mismatch against the original generation process.

### Decision

| Item | Current admissible forecast |
|---|---:|
| Δ m=1 / Uneven / m=18 | **0 / 0 / 0 pp credited** |
| T4 training | 0 |
| CU allocation | 0 |
| Disk / VRAM / runtime | No verified feasible checkpoint |
| Risk | Very high |

Remove authentic target-model likelihoods from the committed 90% milestone budget until an actual checkpoint clears provenance, storage, numerical and inference requirements.

---

# 3.2 Two higher-ROI blind spots

## Blind spot A — recover frontier features from the same Reader-B forward

The current Reader-B implementation computes three statistics at every selected layer:

```python
pooled_all.extend([v_last, v_mean, v_att])
views_out.append(v_att)
```

It then appends `z_norm`.

[Qwen trainer, lines 1371–1393](scripts/colab_stage_m_qwen3_8b_qlora_270k.py).

The neural projection receives nine pooled vectors, while the analytical head receives only four views.

**Six already-computed vectors are discarded from analytical fitting.**

More importantly, Stage-H1's effective frontier features came from early/middle/deep and token-role differences. Current Reader B hooks approximately layers 24, 30 and 36, omitting early and middle layers entirely.

### Proposed Reader B+

Initially leave the trained network unchanged.

Export the already available:

- Three last-token vectors.
- Three mean vectors.
- Three attention vectors.
- Final normalized embedding.

Then experimentally collect compact inference-only opening, function and punctuation pools from layers 6 and 15 without retaining all token-level hidden states.

Perform streaming pooling inside hooks and immediately release each layer activation.

This directly targets the observed 31.62% large-group frontier EB weight.

### Forecast

- Δ m=1 / Uneven / m=18: **+0.25 / +0.85 / +1.00 pp**.
- Additional training: zero if collected during planned extraction.
- Re-extraction allowance: approximately 1.34–1.61 T4 hours / 2.91–3.49 CU at the observed 8B rates, excluding extra head fitting.
- Additional disk: approximately 5–30 MB for compact projection and analytical assets.
- Additional VRAM: under 0.5 GiB engineering target with streaming reductions.
- Kaggle incremental time: 0.5–3 minutes estimated.
- Risk: medium.

The grouped forecast corresponds to recovering approximately half the observed full-versus-lean portfolio gap. That fraction is an explicit research assumption.

I would test this before funding language-model vocabulary projection.

---

## Blind spot B — calibrate the actual deployment decoder

I found a concrete singleton-validation indexing mismatch.

The evaluator:

1. Creates a shuffled validation DataFrame at lines 2498–2500.
2. Produces singleton logits in that shuffled order.
3. Samples singleton indices using the original `va_r` ordering at line 2734.
4. Applies those original-order indices to shuffled logits and shuffled labels at lines 2737–2738.

[Evaluator source](scripts/evaluate_stage_m_90pct_breakthrough.py).

The shuffled labels remain aligned with their corresponding shuffled logits. The actual problem is that the selected subset no longer reliably contains the intended one-row-per-prompt, class-covered singleton layout.

The correct mapping is:

```text
selected_global = va_r[loc_va_s1]
selected_local  = inverse(tpk_va_m18["g_idx"])[selected_global]
```

Use `selected_local` consistently.

The current all-558 control also always invokes BayesMacroCA when its decoder exists, irrespective of the normal singleton validation gate.

### Measured all-558 ladder

| Control | BA | Increment |
|---|---:|---:|
| Raw BERT | 57.83 | — |
| Dedicated BERT adapter | 58.66 | +0.83 |
| Lean simplex | 59.14 | +0.48 |
| Full simplex | 59.43 | +0.29 |
| Full BayesMacroCA | **59.69** | +0.26 |

[Dev summary, lines 82–112](results/vox_v2_final/stage_m_90pct_breakthrough_dev_summary.json).

The all-558 MAP result of **59.43%** is the cleanest direct pointwise comparison here. BayesMacroCA uses batch-level decision information even though each group is a singleton.

The 31-row singleton metric has SD 7.79 pp, versus 1.28 pp for the all-558 Bayes control.

### Implementation

- Correct shuffled index selection.
- Report all-558 MAP, all-558 Bayes and actual gated singleton predictions separately.
- Add a genuine lean M3 configuration.
- Use the actual Stage-M deployment packs by explicit file selection.
- Compare replacement of Stage K with Stage-M BERT, rather than adding both.
- Independently calibrate B3 and LOO-EM.
- Split the existing 13–18 EB bin into 13–17 and exactly 18, as originally planned.
- Require prompt-resampled paired confidence intervals.

The current implementation has four EB bins at [domain adaptation lines 2324–2331](src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py), while the plan specifies five at [line 178](docs/STAGE_M_MASTER_TRAINING_PLAN.md).

### Forecast

- Δ m=1 / Uneven / m=18: **+0.10 / +0.20 / +0.15 pp**.
- T4 hours/CU: zero.
- Additional disk and VRAM: negligible.
- Incremental Kaggle runtime: negligible for the selected single decoder.
- Risk: low.

The main benefit is a reliable model-selection signal. Correcting the evaluation may lower reported accuracy.

---

# Part 4 — Ranked actionable roadmap

## 4.1 Top five

Forecasts are incremental against the relevant existing configuration. The full-reader scenario uses M5 as the research reference. Other rows represent conditional additions to the selected deployable reader. They are **not additive**.

| Rank | Intervention | Forecast pp m=1 / Uneven / m=18 | T4 hours / CU | Kaggle disk · peak VRAM · time | Risk | Immediate action |
|---:|---|---|---|---|---|---|
| **1** | Repair analytical FWL, rank caps and PLDA evaluation | +0.30 / +0.60 / +0.70 | 0 / 0 with retained views | MB-scale · CPU · <1 min | Low–medium | Compare v1/v2 with identical standalone PLDA controls |
| **2** | Qualify 8B Reader B CE, then conditional full training | +5.83 / +4.18 / +2.96 conditional | 3.72 / 8.07 pilot SGD, 50.31 / 109.16 full SGD | ≤7 GB · 7.03 GiB supplied · 10.84–12.79 min | Medium-high | Repaired 18k pilot |
| **3** | Reader B+ multi-layer and role export | +0.25 / +0.85 / +1.00 | 0 during planned extraction | +5–30 MB · +≤0.5 GiB target · +0.5–3 min | Medium | Retain nine existing pooled views and embedding |
| **4** | Matched full-depth 4B challenger | +2.83 / +2.03 / +1.44 conditional | 25.15–33.54 / 54.58–72.78 | ≤3.4 GB · ≤10 GiB gate · 5.4–8.5 min | Medium | Compare at matched 18k if 8B misses gate |
| **5** | Explicit same-prompt swap continuation | +0.30 / +0.70 / +0.90 | 11–13 / 23.87–28.21 | Approximately unchanged | Medium | Intact microbatch pairs, training-only mining |

The singleton-index repair, independent decoder calibration and cache validation are prerequisites to all five.

## 4.2 Corrected Kaggle resource portfolio

### Derived disk budget

Using actual CE-v1 BERT bytes and the master plan's other ceilings:

| Portfolio | Mounted GB | Remaining GB |
|---|---:|---:|
| 4B + compact BERT + analytical assets | 4.882 | 7.118 |
| 8B + compact BERT + analytical assets | **8.482** | **3.518** |
| 8B + BERT + separate FP16 LM head | 9.726 | 2.274 |
| 8B + 4B + BERT | **11.882** | **0.118** |
| 8B + 4B + BERT + separate LM head | **13.126** | **Fails** |

The assumed analytical and structural allowance is 0.35 GB, from [master plan lines 91–100](docs/STAGE_M_MASTER_TRAINING_PLAN.md).

The dual-Qwen configuration is too close to the ceiling to approve without exact serialized artifact accounting.

I would prioritize the 8B plus compact BERT configuration, with 4B as a competing primary reader until it demonstrates independent incremental utility.

### Deployment blocker

The existing Kaggle notebook generator still describes the historical FP16 Qwen4B plus dual-band adapter pathway. Its default wall-clock budget is 42 minutes at [line 2190](scripts/build_kaggle_offline_inference_notebook.py).

The current bundle's 11.44 GB and 22-minute values are hard-coded planning constants at [exporter lines 1505–1525](scripts/export_kaggle_offline_weights_bundle.py).

Before release, the system needs actual Stage-M loader dispatch, pre-serialized NF4 weights, fresh-process reload parity, and a complete offline 4,000-row rehearsal.

---

## 4.3 What to run the instant Compact BERT v2 finishes

### Step 1 — verify the v2 experiment

Inspect the saved encoder records and manifests. Confirm that both encoders trained with hybrid loss, two mining rounds, correct partition fingerprints and fresh cache locations.

Compare against the following thresholds:

| V2 va25 BA | Interpretation |
|---|---|
| ≥57.60% | Historical performance recovered under the cleaner pipeline |
| 56–57.59% | Useful deployment candidate |
| 54–55.99% | Partial recovery, investigate LLRD and actual Stage-K pooling |
| <54% | Material unresolved transfer problem |

Do not declare success from the PLDA residual metric alone.

### Step 2 — run the repaired Qwen3-8B 18k pilot

Recommended future invocation, assuming the required assets are already cached locally in Colab:

```bash
python scripts/colab_stage_m_qwen3_8b_qlora_270k.py \
  --backbone qwen3_8b \
  --pool-mode reader_b \
  --loss-mode ce \
  --pilot-rows 18000 \
  --seed 202607 \
  --max-tr-l 320 \
  --micro-bs 2 \
  --eval-bs 8 \
  --salami-slice-rows 18000 \
  --ckpt-minutes 20 \
  --ckpt-dir /content/drive/MyDrive/vox_stage_m_ckpts/q8b_ce_18k_r2 \
  --run-id q8b_ce_18k_r2 \
  --require-drive \
  --offline-only
```

This is a recommendation only. I did not execute it.

**Budget:** approximately 3.72 hours of SGD plus extraction, analytical fitting and reload. Using the previous pilot's non-training overhead gives an approximate end-to-end budget of **5.33 hours / 11.56 CU**.

Evaluate:

- Strict raw, fused and P28 parity.
- Independently calibrated neural, PLDA, cross-view and QDA results.
- FGK macro recall.
- Q1 using consistent word and token boundaries.
- Matched prediction disagreement with Compact BERT v2.
- Positive marginal lift on the deployment-only fusion evaluator.

The current pilot/full checkpoint integrity checks intentionally reject differing `pilot_rows`. Treat the 18k run as a separate qualification experiment.

### Step 3 — commit conditionally

If the 18k run clears the established gates, launch full-depth 8B CE with the same architecture.

If it misses them, spend approximately another **4–6 training CU**, plus extraction overhead, on the matched 4B pilot before committing further GPU time.

Do not simultaneously change the objective, neural head, pooling, optimizer and schedule again. That would recreate the attribution problem of the Compact BERT experiment.

---

# Final assessment

The strongest near-term opportunity is to combine the practical advantages of the compact bidirectional readers with the large-group feature geometry that the frontier research streams previously provided.

The empirical record currently supports five conclusions:

1. **M3 is the preferred default decoder.** Its advantage is small, and M4 deserves an independently calibrated comparison.
2. **The Compact BERT PLDA collapse is partly a measurement and experimental-design problem.** The va25 regression is real and deserves controlled recovery.
3. **Qwen3-8B should retain CE for its next Stage-1 experiment.** The existing full-loss option does not implement Stage K's successful same-prompt training recipe.
4. **Recover discarded multi-layer features before adding expensive new observers.**
5. **The 90% Uneven target remains substantially more difficult than 90% full-group accuracy.** The present data cannot support a confident 90% forecast.

My immediate allocation would be **approximately 12 CU for the repaired 18k Qwen8B pilot**, accompanied by CPU-only evaluator and calibration work. Preserve the remaining compute until those results establish whether the next 109-CU investment is justified.