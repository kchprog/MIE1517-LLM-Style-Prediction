# VOX-V3 Stage M — Course-Correction Consultation

**Verdict — December 30, 2026**

**Stop Stage L. Keep the T4 VM. Do not launch the current Stage M training script unmodified.**

The project has made meaningful progress on mathematical correctness and offline packaging. The remaining performance gap is enormous. The biggest opportunity is still the underlying single-passage reader, followed by deployment-equivalent calibration.

The current evidence does **not** support a reliable forecast of 90% accuracy.

I inspected all seven requested files directly, the BERT-vs-Qwen evaluator, relevant upstream producers, existing evaluation summaries, and current execution logs. I performed no Python execution, benchmarks, training, downloads, or file modifications.

---

## 0. Executive decisions

| Decision | Recommendation |
|---|---|
| Stop `-s stage-l-h100` immediately? | **YES** |
| Release the currently allocated T4? | **NO** |
| Launch the existing Stage M script unchanged? | **NO** |
| Continue the current 20-rotation CPU evaluation? | **YES**, unless it blocks higher-priority work |
| Make M3 EB+EM the production decoder? | **NO** |
| Continue developing Exact B3? | **YES**, with controlled ablations |
| Prioritize a larger bidirectional encoder? | **NO** |
| Prioritize Qwen3-8B OpenPool fine-tuning? | **YES** |
| Spend CUs training a second decoder immediately? | **NO** |
| Consider the current notebook deployment-equivalent? | **NO** |
| Is 0.9000 plausible on full groups eventually? | **Plausible, unproven** |
| Is 0.9000 plausible on uneven groups with current evidence? | **A stretch target** |

### Citation key

The following abbreviations refer to the exact current files inspected.

| Key | File |
|---|---|
| **Audit** | `docs/CODEX_STAGE_M_AUDIT_AND_IDEAS.md` |
| **M-Train** | `scripts/colab_stage_m_qwen3_8b_qlora_270k.py` |
| **L-Train** | `scripts/colab_stage_l_full270k_90pct_push.py` |
| **M-Eval** | `scripts/evaluate_stage_m_90pct_breakthrough.py` |
| **M-Math** | `src/ntl_ext/stage_m_set_transformer_and_domain_adapt.py` |
| **NB** | `scripts/build_kaggle_offline_inference_notebook.py` |
| **Export** | `scripts/export_kaggle_offline_weights_bundle.py` |
| **B-Audit** | `scripts/evaluate_bert_vs_qwen_base_model_audit.py` |
| **K-Train** | `scripts/colab_stage_k_single_passage_reader.py` |
| **K-Decode** | `src/ntl_ext/stage_k_kaggle_uneven_batch_decoder.py` |
| **L-Decode** | `src/ntl_ext/stage_l_unified_vox_v3_hyperopt.py` |
| **Manifest** | `results/kaggle_offline_bundle/vox_v3_offline_bundle_manifest.json` |
| **M-Log** | `results/vox_v2_final/_tmp_stageM_out.txt` |
| **B-Log** | `results/vox_v2_final/_tmp_audit_out.txt` |
| **K-CV** | `results/vox_v2_final/stage_k_kaggle_rotated_cv_summary.json` |
| **K-Markov** | `results/vox_v2_final/stage_k_markov_innovation_suite_summary.json` |

Numbers described as measured below come from those files or your explicitly supplied live telemetry. GPU projections and milestone forecasts are estimates. I have not independently accessed Kaggle discussions or the Colab VM.

---

# 1. How far are you really from 0.9000?

## 1.1 The arithmetic is brutal

The current log confirms the reported Rotation 01 numbers.

`M-Log:1–6`

| Layout | Current clean result | Gap to 90% | Remaining error that must disappear |
|---|---:|---:|---:|
| Full `m=18` | 78.14% | **11.86 pp** | **54.25%** |
| Uneven `m=4..16` | 68.53% | **21.47 pp** | **68.22%** |
| `m=12` | Pending | — | — |
| `m=6` | Pending | — | — |
| Singleton `m=1` | 56.48% | **33.52 pp** | **77.02%** |
| BERT singleton, separate audit | 58.80% | 31.20 pp | 75.73% |

The relevant equation is

\[
\text{Required error reduction}
=\frac{0.90-A}{1-A}.
\]

At approximately 4,000 balanced test passages, the uneven gap corresponds to roughly **859 additional correct predictions** in equivalent micro-accuracy terms.

The current Stage M log has no printed `m=6` or `m=12` results. The evaluator collects them but only prints the complete table after all rotations finish.

`M-Eval:2419–2425,2488–2504,2616–2637`

Historical reference points are available.

| Layout | Stage K practical M5 | Historical Markov V2 |
|---|---:|---:|
| `m=6` | 61.46% ± 4.12 | 65.298% |
| `m=12` | 67.36% ± 2.93 | 69.861% |
| Uneven | 68.15% ± 2.80 | 70.785% |
| `m=18` | 76.52% ± 2.59 | 78.450% |

`K-CV:836–958`, `K-Markov:316–319,637–640,958–960,1279–1281`

**My provisional planning range for the current clean system is 61–66% at `m=6` and 67–71% at `m=12`.** These are historical extrapolations pending measured Stage M results.

Even the optimistic end leaves approximately 24 pp at `m=6`.

## 1.2 One rotation is weak evidence

Historical singleton M5 has an extraordinary amount of variation.

- Mean 54.08%.
- Standard deviation 10.67 pp.
- Minimum 31.94%.
- Maximum 71.76%.

`K-CV:961–966`

There is an additional problem with comparing your two live audits.

### P0 diagnostic discrepancy — different test rows

Stage M generates layouts using

```python
seed = rot_i * 31 + lay_idx
```

followed by

```python
rng = np.random.default_rng(20270114 + 131 * int(seed))
```

`M-Eval:2419–2421`, `K-Decode:1101–1131`

The BERT audit uses

```python
20260901 + 977 * rot_idx + sum(ord(ch) for ch in layout)
```

`B-Audit:325–356,2060`

The uneven class-propensity distribution also changes from log-normal standard deviation **0.24** to **0.28**.

Therefore, the 56.48% versus 58.80% comparison is **unpaired**, despite the identical outer seed of 42.

The actual split implementation documents **81 training prompts, 38 validation prompts and 31 test prompts**, with 1,457, 684 and 558 passages respectively.

`src/ntl_ext/config_data.py:249–266`

The singleton sampler then selects only one passage per prompt.

With 31 observations covering 18 classes, one additional correct prediction from a class represented once changes macro BA by

\[
\frac{100}{18}=5.56\text{ pp}.
\]

Your entire reported 5.55 pp singleton improvement is equivalent to one such correction.

**Stop interpreting Rotation 01 singleton differences as reliable architecture rankings.**

---

# 2. Decoder diagnostic audit

## 2.1 Why M3 EB + LOO-EM regressed

The observed uneven results are

| Method | BA | Δ versus C0 |
|---|---:|---:|
| C0 | 67.76% | — |
| M1 affine EM | 68.22% | +0.46 |
| M2 affine B3 | 68.17% | +0.41 |
| M3 EB + EM | 67.05% | **−0.71** |
| M4 EB + B3 | 68.53% | +0.77 |

`M-Log:6`

The most important comparison is M3 versus M1.

\[
67.05-68.22=-1.17\text{ pp}.
\]

The additional EB, attention, QDA, feedback and decoder machinery collectively lost 1.17 pp on that rotation.

### Bug M3.1 — Validation and inference evaluate different models

**Severity: P0**

Validation computes the partial-group EB prediction using

```python
_predict_eb_looem(..., M0_va_unv_f, is_lean=False)
```

`M-Eval:2290–2294`

The default attention parameter is

```python
beta_attn: float = 0.0
```

`M-Eval:1966–1972`

Outer evaluation executes

```python
_fuse_clean_eb_looem(..., beta_attn=0.50)
```

`M-Eval:2458–2461`

The attention changes the peer-weight matrix to

\[
A_{ij}\propto
\exp\left(\beta\cos(T_i,T_j)\right)w_j,
\quad i\ne j.
\]

`M-Math:448–465`

At \(\beta=0.5\), the maximum relative attention multiplier between cosine similarities of +1 and −1 is

\[
e^{0.5-(-0.5)}=e\approx2.718.
\]

You calibrate EB without attention and then permit almost a threefold relative reweighting at inference.

That is an avoidable validation discrepancy.

**Correction:** set `beta_attn=0.0` throughout the first controlled comparison. Test `0.15`, `0.30`, and `0.50` separately using the identical validation and inference path.

### Bug M3.2 — Gamma is fitted to the wrong iteration

Validation combines:

- Two iterations of affine EM.
- One EB prediction initialized from the pointwise posterior.
- A scalar gamma optimized on independent row NLL.

`M-Eval:2290–2294,530–552`

Actual inference performs

\[
\begin{aligned}
L_0&=(1-g_s)L_{\mathrm{OP}}+g_sL_{\mathrm{EB,s}},\\
M_0&=\operatorname{softmax}(L_0),\\
M_1&=\operatorname{Permanent}\left(
(1-g)S_{\mathrm{aff}}(M_0)+0.55gL_{\mathrm{EB}}(M_0)
\right),\\
M_{1.5}&=0.30M_0+0.70M_1,
\end{aligned}
\]

then recomputes **both** EB and affine estimates.

`M-Eval:2194–2225`

An initially incorrect high-confidence sibling assignment can influence the estimated prompt effect, reinforce itself, and survive the second assignment.

This is exactly the self-reinforcement risk identified in `Audit:1834–1841`.

**Correction:** validate the entire candidate inference function. Start with one iteration and no attention. Admit a second iteration only after it improves held-out NLL and BA consistently.

### Bug M3.3 — The EB stacker is trained on full groups

`fit_with_oof()` produces two calibration regimes.

- Singleton predictions.
- Full-prompt group predictions.

`M-Math:545–565,586–597`

The evaluator then fits the group simplex using those full-group predictions.

`M-Eval:1745–1748,1768–1771`

There is no independently trained partial-group EB simplex.

The temperature interpolation reaches the full-group temperature at \(m=6\).

`M-Math:622–626`

\[
t(m)=(1-\rho)t_1+\rho t_{18},
\qquad
\rho=\min\left(\frac{m-1}{5},1\right).
\]

Thus a six-passage partial group receives the full-group temperature even though two-thirds of the candidate models are absent.

**Correction:** derive separate OOF calibration datasets for:

1. `m=1`
2. `m=2..6`
3. `m=7..12`
4. `m=13..17`
5. `m=18`

Use shared modality weights with small, regularized degree-dependent deviations. Do not fit five independent high-dimensional stackers on 81 prompts.

### M3.4 — The 630-dimensional joint model is risky, but its guilt is unproven

The current feature matrix concatenates:

- Independent SetVoice logits.
- 170 selected Z640 coordinates.
- Pair margins.
- Stage K reader logits and PLDA.
- Stage K whitened embeddings.
- Cross-perplexity.
- Frontier Qwen and Gemma views.

`M-Eval:854–894`

This creates overlapping representations that also enter the model as independent EB modalities.

With seed 42:

\[
D=630,\qquad P=81,\qquad N=1457.
\]

The within-prompt covariance benefits from approximately \(1457-81=1376\) residual degrees of freedom. The prompt covariance, however, has at most 80 independent centered prompt directions.

\[
\frac{630}{81}=7.78.
\]

`M-Math:254–295` already applies OAS and isotropic prompt shrinkage. Consequently, this is a regularized model, and the dimensionality alone does not establish overfitting.

However, the prior audit specifically recommended starting B3 in a **16–32-dimensional discriminative subspace**.

`Audit:1665–1681`

You jumped straight to a correlated, 630-dimensional joint representation.

**My recommendation:** remove both joint matrices from the default development candidate. Compare them as explicit ablations against a 32–64-dimensional fold-local discriminative projection.

Measure the delta. Do not assume the joint model caused the observed regression.

---

## 2.2 Why M4 singleton still underperforms

### M4 singleton does not execute B3

This is explicit.

```python
if lay == "singleton_m1":
    Su_m4, Mh_m4, pr_m4 = Su_m3, Mh_m3, pr_m3
```

`M-Eval:2464–2468`

The group inference function itself returns the blended singleton logits immediately when every group is a singleton.

`M-Eval:2195–2201`

The actual singleton path is

\[
L_{\text{sing}}=(1-\gamma_s)L_{\text{OP}}+
\gamma_sL_{\text{EB}}.
\]

The singleton problem therefore belongs to the reader, pointwise stacker and final macro decoder.

### Missing signal — dedicated BERT domain-adapted expert

The BERT audit explicitly includes

```python
"sing": ["bert_ens", "bert_dom", "bert_plda"]
```

`B-Audit:1830–1835`

It constructs a fold-specific shrinkage classifier from the 216-dimensional whitened BERT representation and calibrates its residual contribution.

`B-Audit:629–680,699–730,1558–1572`

Stage M includes:

- `skr`
- `skr_plda`
- A general EB branch built on `Z_white_reader`

`M-Eval:1540–1543,1680–1703`

The dedicated BERT domain-adaptation recipe is absent.

Likewise, the audit constructs a Qwen4B-specific pointwise domain-adapted stream from Z640.

`B-Audit:1562–1579`

Stage M substitutes its generalized EB combination.

**Implement the two dedicated pointwise adapters as explicit candidates.**

```python
singleton_streams = [
    bert_ens,
    bert_plda,
    bert_dom_oof,
    qwen4_ind,
    qwen4_dom_oof,
    qwen8_neural,
    qwen8_ensemble,
    crossperp_unary,
]
```

Each supervised feature must be cross-fitted inside the current rotation.

### Missing control — exclude weak experts completely

The Stage M simplex parametrizes weights as

\[
w=\operatorname{softmax}(\log w_0+\theta)
\]

with each parameter bounded to `[-1.8,1.8]`.

`M-Math:1246–1273`

Every included expert receives strictly positive weight.

For four streams with equal initial priors, the greatest possible individual weight is

\[
\frac{e^{3.6}}{e^{3.6}+3}=92.42\%.
\]

That can become a substantial problem when a genuinely superior 8B reader arrives.

Use a simplex solver that permits exact zero weights. Always include the strongest standalone reader as a candidate.

### Missing control — raw MAP versus Bayesian coordinate ascent

Stage M explicitly enables singleton Bayesian coordinate ascent.

`M-Eval:2384–2385`

The implementation uses:

- `gamma_pb=0.70`
- `eta_bal=0.14`
- `deconv_strength=0.30`
- `dirichlet_prior=27`
- Four coordinate-ascent sweeps.

`L-Decode:1442–1459`

It activates on singleton-dominant batches above 18 rows.

`L-Decode:1644–1659`

The current 31-row singleton evaluation is exactly the kind of small batch where a handful of prior-driven changes can dominate macro BA.

The decoder already provides a validation mechanism comparing singleton MAP against Bayesian decoding.

`L-Decode:1511–1525`

Stage M does not invoke that selection path.

**Run these four controls using identical rows.**

| Control | Purpose |
|---|---|
| BERT ensemble argmax | Establish the raw reader baseline |
| BERT dedicated domain adapter argmax | Isolate supervised calibration |
| Best pointwise simplex argmax | Evaluate incremental evidence |
| Same simplex with Bayesian CA | Measure the decoder contribution |

Additionally, evaluate every outer test passage independently, forcing `groups=[[i], ...]` and disabling cross-batch prior corrections. This provides approximately 558 unary observations per seed-42 split instead of only 31.

### One more P0 caveat

The Stage K reader producer still contains

```python
rms_comp = ...
norm_comp = [s / r for s, r in zip(stack_comp, rms_comp)]
```

`K-Train:917–920`

Stage M loads that reader's ensemble directly.

`M-Eval:790–803`

Consequently, the current clean evaluator removes the known category-2/3 contextual streams, but the inherited Stage K reader retains the competition-distribution normalization caveat identified in `Audit:614–634`.

The synthetic corruption test cannot certify upstream cached-feature provenance.

Regenerate that stream using pool-frozen normalization before declaring comprehensive unavailable-peer independence.

---

## 2.3 Why Exact B3 only added 0.41 pp

The DP mathematics is correct for its specified probabilistic model.

The terminal potential is

\[
P(\pi\mid X)\propto
\exp\left[
\frac1\tau
\left(
\sum_i U_{i,\pi(i)}
+\psi\sum_{a<b\in\mathrm{Im}(\pi)}G^{(m)}_{ab}
\right)
\right].
\]

`M-Math:976–995`

The brute-force verification is genuine.

`M-Math:1406–1454`, `M-Log:2`

However, its verified case is a synthetic Gaussian problem with **seven classes, four observations and 840 assignments**, with QDA disabled.

That establishes implementation correctness in the tested setting.

It does not establish that real authorship features obey the assumed Gaussian model.

### Four limitations explain the modest gain

**1. B3 cannot recover information absent from the reader.**

A model unable to distinguish the two GLM variants will remain uncertain when both variants have similar likelihoods and covariance structure.

**2. The affine Gram approximation is empirical.**

The affine branch estimates

\[
\widehat{\Delta}_{c,:}
=(1-0.06)\,
\mathbb E[S\mid y=c]
\]

and symmetrizes it.

`M-Math:804–817,946–965`

This estimate is not guaranteed to be a positive-semidefinite Gaussian class-mean Gram matrix.

**3. The unary and Gram mixture weights differ.**

The unary mixture uses passage-specific length gates.

The Gram mixture uses frozen average training gates.

`M-Eval:2038–2064`

This is a useful approximation, but the resulting ensemble is no longer the exact marginalization of one coherent shared-covariance Gaussian model.

**4. M2 is a confounded ablation.**

M2 changes:

- Within-group attenuation.
- Norm intercept.
- Subset terminal potential.
- Absent-twin updates.
- DP precision.
- Full-group protection behavior.

`M-Eval:2433–2456`

The 0.41 pp result cannot be attributed exclusively to the B3 terminal potential.

### The required ablation

Run this sequence with identical inputs and decoder settings.

| Variant | Change |
|---|---|
| B0 | Existing C0 |
| B1 | Remove `(m-1)/17` attenuation |
| B2 | Add Gaussian intercept |
| B3a | Set `psi_scale=0` |
| B3b | Set `psi_scale=1` |
| B3c | Validation-selected `psi_scale` |
| B4 | Add absent-twin correction |
| B5 | Add EB |
| B6 | Add Hodge and macro decoder |

The current evaluator already validates four B3 potential scales for M4.

`M-Eval:2316–2331`

M2 fixes the scale at 1.0.

### Full-group clarification

At \(m=18\), the only possible class subset is all 18 classes.

\[
\Psi_{18}(S)=\text{constant}.
\]

Accordingly, the B3 terminal potential contributes **zero discriminatory information** to a genuine full group.

The observed +1.80 pp full-group improvement must arise from other changes, including EB unary scoring, QDA, downstream decoding, or imperfectly recovered clusters.

---

# 3. Urgent Colab GPU allocation

## 3.1 Stop Stage L now

**YES.**

The decisive issue is artifact value.

Stage L:

1. Loads Qwen3-4B-Base.
2. Keeps layers 0 through 22.
3. Injects rank-16 adapters into layers 16 through 22.
4. Merges adapters.
5. Extracts the OpenPool mirror and competition features.
6. Deletes the actual network.

`L-Train:1880–1926,2417–2419,2488–2497`

The supposed checkpoint saves numeric result arrays **after** the trainer returns.

`L-Train:3771–3805`

The final artifact contains known-row logits, pair margins, whitened representations and edge arrays.

`L-Train:3980–4019`

There is no deployable trained reader in that path.

### Remaining time

Taking the reported five completed slices as approximately 90,000 passages:

\[
N_{\mathrm{remaining}}\approx270528-90000=180528
\]

\[
t_{\mathrm{pass1}}
=\frac{180528}{10.9\times3600}
=4.60\text{ hours}.
\]

Two further mining passes target up to 35% and 24% of prompts, subject to eligibility and a ten-row hard-prompt cap.

`L-Train:2000–2012,2283–2309`

The script also performs calibration and extraction over approximately 90,000 mirror passages plus 2,699 competition passages.

Your estimated **7–9 hours remaining** is plausible. Exact completion time depends on hard-group composition and extraction speed.

The elapsed 141 minutes are sunk cost.

### Important correction concerning A5.3

Your current command selects `--pillars qwen`.

`L-Train:3680–3682`

The triplet-overlap problem occurs in the cross-encoder trainer.

`L-Train:2928–2930,3301–3309,3332–3358`

**A5.3 does not directly affect this Qwen-only run.**

I would still stop it because the remaining GPU time buys a research cache with no direct inference path.

Stopping loses the in-progress training and eventual research arrays. I would accept that loss under the one-VM constraint.

---

## 3.2 Will Qwen3-8B QLoRA fit on the T4?

Probably, with careful memory management. The existing configuration has material OOM and interruption risk.

### The current T4 settings

`M-Train:1821–1862,1881–1888,1900–1936`

| Parameter | Current |
|---|---:|
| Storage | NF4 double quantization |
| Compute | FP16 |
| LoRA | Rank 32, alpha 32 |
| Target modules | All seven attention and MLP projections |
| Adapted layers | All transformer layers |
| Effective batch | 64 |
| Microbatch | 4 |
| Evaluation batch | 24 |
| Training length | 224 |
| Extraction length | 384 |
| Optimizer | AdamW |
| Gradient checkpointing | Enabled |

### The 5.5 GB claim is incomplete

`M-Train:5–7` advertises approximately 5.5 GB.

The repository describes this backbone as approximately 8.2B parameters, hidden dimension 4096, vocabulary size 151,936.

`scripts/colab_stage_h1_frontier_8b_9b_open_pool.py:7–13`

The input embedding alone contains

\[
151936\times4096=622329856
\]

parameters.

An approximate memory floor, assuming a retained FP32 embedding and packed 4-bit remaining parameters, is

\[
\frac{(8.2B-0.622B)\times0.5+
0.622B\times4}{2^{30}}
\approx5.85\text{ GiB}.
\]

Actual values depend on which tensors the installed quantization stack retains or promotes.

### Additional memory pressure

| Component | Planning estimate |
|---|---:|
| Quantized base plus nonquantized tensors | 5–6.5 GiB |
| Rank-32 adapters, gradients, Adam state | 1.2–1.8 GiB |
| Reader projection and optimizer state | 0.2–0.3 GiB |
| Activations, recomputation buffers, temporary dequantization | 1.5–4.0 GiB |
| CUDA context, workspaces, fragmentation | 0.8–1.8 GiB |
| **Likely training peak envelope** | **8.7–14.4 GiB** |

These are engineering allowances, not measurements.

### Specific OOM hazard — extraction

The reader requests every hidden state.

`M-Train:1289–1298`

A 36-layer model returns approximately 37 hidden-state tensors.

At the configured extraction batch of 24:

\[
37\times24\times384\times4096\times2
=2.60\text{ GiB}
\]

for FP16 hidden states alone.

At FP32, that becomes 5.20 GiB.

The optimizer remains resident during extraction.

`M-Train:1982–2014`

The extraction loop halves batches after OOM, but that is an expensive way to discover the feasible memory limit.

### My launch configuration

| GPU | Initial microbatch | Training cap | Evaluation batch | Effective batch |
|---|---:|---:|---:|---:|
| T4 14.6 GiB | **2** | **320** | **4** | 64 |
| L4 | 4 | 384 | 8 | 64 |
| A100 40 GB | 8 | 384 | 16 | 64 |
| H100 80 GB | 16 | 512 | 32 | 64 |

Use dynamic token budgeting. For a T4, start around 640 padded tokens per microbatch and expand only after measured headroom.

Reserve the ability to process long passages individually.

---

## 3.3 T4 throughput and wall-clock forecast

There is no measured full-depth Stage M QLoRA throughput on disk. Anyone quoting an exact value would be inventing it.

The current Stage L 10.9 passages/s measurement is a poor direct proxy.

Stage L detaches the first 16 transformer blocks and trains only seven.

`L-Train:1698–1733`

Stage M trains adapters throughout all 36 layers with checkpoint recomputation.

A deliberately coarse layer-compute extrapolation is

\[
r_M\approx10.9
\frac{23+2(7)}{3(36)}
\left(\frac{2560}{4096}\right)^2
=1.46\text{ passages/s}.
\]

This ignores differences in MLP widths, quantization kernels, padding, physical batch size and attention implementation. It establishes the correct order of magnitude for planning.

### Stage M currently schedules approximately 319k training examples

\[
270528+0.18(270528)\approx319223.
\]

The second round actually requests 761 effective batches, with a maximum of 48,704 rows.

`M-Train:586–588,1907–1916,1965–1980`

| Sustained throughput | Pass 1 | Pass 1 + mining |
|---:|---:|---:|
| 1.0 passages/s | 75.1 h | 88.7 h |
| 1.5 passages/s | 50.1 h | 59.1 h |
| 2.0 passages/s | 37.6 h | 44.3 h |
| 2.5 passages/s | 30.1 h | 35.5 h |
| 3.0 passages/s | 25.0 h | 29.6 h |
| 4.0 passages/s | 18.8 h | 22.2 h |

Extraction, CPU head fitting, initialization, checkpoint I/O and interruptions are additional.

**My T4 planning estimate is 1–3 passages/s, with a central assumption of approximately 1.5–2.0. Budget 45–65 hours for the current design including overhead.** A slower run could exceed 90 hours.

Changing the sequence-length distribution changes these numbers.

### Checkpoint danger

The default slice size is 18,000 rows, and checkpoints are written every three slices.

`M-Train:1589–1605,1771–1774`

At 1.5 passages/s:

\[
\frac{54000}{1.5\times3600}=10\text{ hours}
\]

between checkpoints.

The default checkpoint directory is local `/content/vox_full_cache`.

`M-Train:1768–1770,1922–1923`

A lost VM can therefore destroy the entire run.

**Do not start a multi-day T4 training run with this persistence design.**

### GPU retry strategy

1. Retain the existing T4 while preparing the corrected trainer.
2. Establish actual throughput with a bounded training pilot.
3. Persist a complete resumable checkpoint to durable storage.
4. Retry faster GPU allocation only once that checkpoint is verified.
5. Resume across GPU types with explicit dtype and optimizer-state handling.

With 2,479 CUs, budget is meaningful, but I found no reliable current CU/hour record on disk.

At a hypothetical 60-hour runtime, completing the run within that balance requires an average consumption below

\[
2479/60=41.32\text{ CU/hour}.
\]

Use the actual Colab billing display to make the final hardware-efficiency comparison.

---

# 4. Stage M Qwen3-8B training audit

## 4.1 Severity-ranked findings

| Severity | Finding | Source |
|---|---|---|
| **P0** | Skipped nonfinite gradients still count toward training coverage | M-Train:1518–1576 |
| **P0** | Resume omits optimizer, scaler, RNG, queue and mining state | M-Train:1589–1605,1939–1952 |
| **P0** | Same-prompt swap supervision is fractured by length sorting and microbatching | M-Train:1466–1516 |
| **P0** | Calibration rows subsequently enter SGD | M-Train:518–520,1440–1447,1958–1963 |
| **P0** | Auxiliary family labels silently misclassify Qwen | M-Train:85–96,1361–1366 |
| **P1** | Training and inference windows differ materially | M-Train:1466,1691–1697,1747–1762 |
| **P1** | Reader PLDA repeats incomplete FWL estimation | M-Train:662–675 |
| **P1** | Pregradient cap uses all calibration labels across OOF folds | M-Train:856–864,875–881 |
| **P1** | Excessive full hidden-state retention | M-Train:1289–1298 |
| **P1** | Reader replay tests bypass checkpoint reload | M-Train:1982–2028 |
| **P1** | Backbone silently falls back to a different model | M-Train:98–123,1833–1847 |
| **P1** | No genuine early stopping or best-model selection | M-Train:1958–1985 |
| **P2** | Advertised mining-round count differs from execution | M-Train:1771,1911,1966–1980 |

---

## 4.2 P0 — False training coverage

The training loop contains

```python
if bool(tm.isfinite(loss)):
    st.scaler.scale(loss).backward()
    did_bwd = True
```

It subsequently stages predictions regardless of whether backward succeeded.

```python
staged_updates.append(...)
```

`M-Train:1518–1529`

Then it commits the visitation mask before checking whether AdamW performed a step.

```python
st.visited_mask[rc_sub] = True
```

`M-Train:1545–1575`

Consequences:

- A NaN microbatch can count as trained.
- A GradScaler overflow can count as trained.
- Nonfinite predictions can contaminate confusion weights.
- Corrupted row margins can enter hard-negative mining.
- A partially successful effective batch receives an incorrect loss normalization.

The 100% coverage assertion checks visitation.

`M-Train:1961–1963`

The existing test only verifies that an all-NaN loss causes zero scaler steps.

`scripts/test_stage_m_qwen3_8b_qlora_270k.py:319–332`

It does not verify that those rows remain untrained.

### Required correction

Commit the effective batch atomically.

```python
for effective_batch in batches:
    while True:
        clear_gradients()
        staged = []

        finite = backward_all_microbatches(
            effective_batch, staged
        )

        if not finite:
            reset_and_retry_with_safe_settings()
            continue

        successful = unscale_clip_and_step()

        if not successful:
            reset_and_retry_with_safe_settings()
            continue

        commit_visited_rows(staged)
        commit_confusion_and_queue(staged)
        scheduler.step()
        break
```

Retry the same rows after reducing the scaler or microbatch. Abort with a recoverable checkpoint after bounded repeated failure.

Track separate counters for:

- Rows attempted.
- Rows in successful optimizer steps.
- Nonfinite losses.
- Gradient overflows.
- OOM retries.

The script header advertises an FP32 retry and NaN-streak guard.

`M-Train:16–17,1409`

The actual training body does not implement those advertised guards.

---

## 4.3 P0 — The effective batch is not the swap-loss batch

This is probably the most consequential training-objective mistake.

The script correctly packs prompt siblings into effective batches of up to 64.

`M-Train:497–520`

It then sorts all passages by token length and splits them into microbatches of four.

`M-Train:1466–1488`

The same-prompt swap loss is computed inside each microbatch.

`M-Train:1336–1347,1509–1516`

For an 18-passage group, there are

\[
\binom{18}{2}=153
\]

possible sibling comparisons.

Even if all 18 siblings remain contiguous in microbatches of four, at most

\[
4\binom42+\binom22=25
\]

comparisons survive.

That is **16.34%** of the original pair universe.

At microbatch size two, the upper bound falls to

\[
9/153=5.88\%.
\]

Length sorting across prompts can reduce it further.

And when no same-prompt pair survives, the implementation does this:

```python
l_swap = l_ce
```

The intended 28% swap-loss weight silently becomes additional classification loss.

### Required correction

For the initial strong reader, simplify the objective and eliminate this dependency.

For a later swap-loss experiment, use one of:

1. Explicit same-prompt pair microbatches.
2. Prompt-preserving token buckets.
3. A detached cross-microbatch bank for approximate pair supervision.
4. Exact two-pass gradient caching.

For exact gradient caching, collect detached effective-batch logits and embeddings, differentiate the full loss with respect to those tensors, then replay each neural microbatch with its corresponding upstream gradient and identical dropout state.

This costs extra forward computation. It restores the actual objective.

---

## 4.4 P0 — Family supervision assigns Qwen to the wrong family

The four clades cover class indices 0 through 16.

`M-Train:64–96`

Class 17 is `qwen3.8-max`.

The auxiliary family targets begin with

```python
fam_lut = torch.zeros(18, dtype=torch.long, ...)
```

Only listed clade members overwrite those zeros.

`M-Train:1361–1366`

Therefore, class 17 receives family label **0**, the Fable/GLM/Kimi family.

This is incorrect auxiliary supervision on every Qwen example.

Repair with either:

```python
fam_lut = torch.full((18,), -100, ...)
```

and ignore unassigned labels, or introduce a fifth singleton family.

My preference for the first baseline is to remove the family loss entirely.

---

## 4.5 Sequence length and cropping

### What works

The crop implementation now preserves raw formatting using regex character spans.

`M-Train:202–225`

That fixes the destructive whitespace reconstruction identified in `Audit:1561–1590`.

### What remains wrong

T4 training uses a maximum of 224 tokens.

Inference uses:

- First 384 tokens.
- Additional last 384 tokens for passages longer than 408.
- A 65/35 opening-to-tail blend.

`M-Train:1881–1888,1928,1747–1762`

Thus the reader is evaluated on windows up to

\[
384/224=1.714
\]

times its training maximum.

Moreover, short-crop augmentation occurs on 35% of Pass 1 and 40% of Round 2.

`M-Train:1958–1959,1977–1979`

A truncated opening is a different statistical object from a naturally short, completed response.

The observed Stage K reader gap demonstrates why this matters:

| Natural passage quartile | Stage K BA |
|---|---:|
| Q1 | 42.69% |
| Q2 | 52.63% |
| Q3 | 64.91% |
| Q4 | 70.18% |

`results/vox_v2_final/stage_k_openpool_single_reader_summary.json:154–163`

### Recommended training distribution

Start with the following experimental policy.

| Source | Sampling probability |
|---|---:|
| Natural response, no artificial crop | 70% |
| Formatting-preserving opening crop | 10% |
| Formatting-preserving interior crop | 10% |
| Ending-preserving crop | 10% |

For passages exceeding the training cap, select opening and tail windows with the same expected mixture used at inference.

Train at 320 tokens initially on the T4. Raise to 384 when the measured token budget allows.

Log actual token-length percentiles and truncation rates by class and word-length quartile. The repository does not currently establish what fraction of the 270k corpus exceeds 224 Qwen tokens.

Do not claim a specific improvement from increasing the cap before that measurement.

---

## 4.6 Pooling and classification head

### Current implementation

`M-Train:1185–1306`

The model pools:

- Last token.
- Mean token.
- Function-word tokens.
- Punctuation tokens.

Each pooled representation is a hard-coded mixture of layers 12, 24 and 36.

For example:

\[
v_{\mathrm{last}}=
0.15h_{12,\mathrm{last}}+
0.30h_{24,\mathrm{last}}+
0.55h_{36,\mathrm{last}}.
\]

`M-Train:1248–1267`

The four representations are concatenated and projected to 768 dimensions.

The final head is

\[
S=0.55S_{\cos}+0.45S_{\mathrm{linear}}.
\]

`M-Train:1273–1284`

### Problems

**First**, hidden states at different depths need not share a compatible scale or feature basis. Hard-coded addition assumes sufficient alignment.

**Second**, final-layer hidden states can have different normalization from intermediate residual states.

**Third**, the `close32` representation is extracted for downstream PLDA but does not enter the neural projection.

**Fourth**, the linear classifier receives a unit-normalized embedding while the cosine branch starts with a scale of 14. The nominal 55/45 mixture does not guarantee comparable realized contributions.

**Fifth**, training uses five dropout evaluations of the same embedding, while the underlying sequence aggregation remains rigid.

### Exact redesign

Establish a strong simple baseline first.

#### Reader A — reference classifier

\[
z=\operatorname{LayerNorm}(h_{36,\mathrm{last}})
\]

\[
S=Wz+b.
\]

This should be the first model evaluated against the forum-reported training regime.

#### Reader B — learned multiview pooling

For layers \(24,30,36\), independently project normalized token states:

\[
H'_\ell=W_\ell\operatorname{LN}(H_\ell).
\]

Construct three pooled representations:

\[
v_{\mathrm{last}},\quad
v_{\mathrm{mean}},\quad
v_{\mathrm{att}}=
\sum_t
\operatorname{softmax}_t(q^\top H'_t)H'_t.
\]

Then

\[
z=\operatorname{LN}
\left(
W_o[v_{\mathrm{last}};v_{\mathrm{mean}};v_{\mathrm{att}}]
\right).
\]

Use the linear classifier as the primary logit source. Introduce cosine logits through a learned, regularized residual.

#### Reader C — role augmentation

Add function-word, punctuation and closing-window features only after Reader B beats Reader A on held-out prompts.

The existing role vocabulary is heuristic and English-specific.

`M-Train:125–191`

It deserves an ablation.

### Memory correction

Use selective hooks on the desired transformer blocks and `out.last_hidden_state` for the final normalized state.

Stage L already demonstrates selective activation capture.

`L-Train:1687–1737`

For Stage M, preserve gradients through sampled trainable layers. Do not copy Stage L's `.detach()` behavior into the fully adapted reader.

Verify hidden-state index equivalence and gradient flow under non-reentrant checkpointing.

---

## 4.7 Loss, LR, rank and training duration

The current loss is

\[
\mathcal L=
0.42L_{\mathrm{CE}}+
0.28L_{\mathrm{swap}}+
0.14L_{\mathrm{SupCon}}+
0.10L_{\mathrm{pair}}+
0.06L_{\mathrm{family}}.
\]

`M-Train:1322–1370`

That is an unnecessarily complicated first experiment when the objective is replicating a strong single-passage reader.

The only current training stage consists of one complete pass and an optional 18% hard-mining round.

Passing `--hard-mining-rounds 2` does not execute two mining rounds.

`M-Train:1911,1965–1980`

### Recommended initial configuration

| Setting | Recommendation |
|---|---|
| Backbone | Exactly `Qwen/Qwen3-8B-Base` |
| Quantization | NF4, double quantization |
| LoRA rank | 16 initially |
| rsLoRA alpha | 24 |
| Targets | All attention and MLP projections |
| LoRA dropout | 0.03–0.05 |
| LoRA LR | \(6\times10^{-5}\) |
| Head LR | \(2\times10^{-4}\) |
| Effective batch | 64 |
| Warm-up | 5% |
| Scheduler | Cosine |
| Label smoothing | 0.01–0.02 |
| Gradient clipping | 1.0 |
| Initial objective | 100% CE |
| Initial training | One complete training partition |
| Mining | Disabled initially |
| Extra epoch | Conditional on held-out improvement |

The existing rank-32, alpha-32 configuration has rsLoRA scaling

\[
32/\sqrt{32}=5.657.
\]

Rank 16, alpha 24 gives

\[
24/\sqrt{16}=6.
\]

This preserves similar adapter scaling while approximately halving adapter parameters and their optimizer state.

It does **not** halve the full model's training time.

The existing LoRA LR of \(6.5\times10^{-5}\) and head LR of \(2.2\times10^{-4}\) are defensible starting values.

`M-Train:98–106,1854–1862,1900–1917`

I would spend the first expensive run testing data alignment, objective and pooling before chasing small LR differences.

### Second-stage objective

Only after establishing the CE baseline:

\[
L=0.80L_{\mathrm{CE}}+
0.10L_{\mathrm{swap}}+
0.10L_{\mathrm{pair}}.
\]

Add SupCon only if it improves independent singleton evaluation. Keep `train.csv` out of neural gradient updates.

The forum results are recorded in `docs/STAGE_M_90PCT_BREAKTHROUGH_BLUEPRINT.md:29–37`, including the reported 0.793 to 0.764 degradation after competition-side fine-tuning.

---

## 4.8 Calibration, whitening and downstream head audit

### P0 — Calibration rows are eventually trained on

The trainer chooses 1,800 calibration prompts, preferentially from the densest prompts.

`M-Train:399–410`

It extracts their neural logits immediately before training their slice.

`M-Train:1440–1445`

It then trains on those same examples and later extracts their representations again.

`M-Train:518–520,1958–1963,1999–2014`

The downstream PLDA, QDA and fusion heads are therefore trained using representations produced by a reader that has already learned those labels.

Holding calibration rows out of mining does not repair this.

**The pregradient neural score is useful. The downstream OOF score is optimistic with respect to an entirely unseen neural training partition.**

### `sc_cap` is a heuristic safeguard

The current formula is

\[
s_{\mathrm{cap}}=
\max\left(
0.25,
\min\left(
6,\,
1.15s_{\mathrm{pre}}
\frac{\mathrm{RMS}_{\mathrm{pre}}}
{\mathrm{RMS}_{\mathrm{post}}}
\right)\right).
\]

`M-Train:856–864`

This limits global scale inflation. It cannot repair class-specific memorization, changed feature geometry or downstream head overfitting.

Additionally, `sc_pre` is fitted using all calibration labels before fold-specific evaluation.

### Correct redesign

For the first serious training run:

- Reserve a permanently untouched OpenPool prompt partition for downstream fitting.
- Reserve a separate prompt partition for model selection.
- Stratify by prompt multiplicity, model coverage and natural response length.
- Freeze the reader before fitting any downstream head.

A reasonable initial division is 90% neural training, 7% head fitting and 3% independent selection, measured by prompt and checked for class coverage.

The insistence on 100% gradient exposure has become counterproductive for establishing clean generalization.

Once the training recipe is selected, full-data refitting is a separate decision.

### P1 — Repeat of the incomplete FWL bug

The reader still computes

```python
Xw = Xc[multi_m] - p_mean[p_inv_pool[multi_m]]
mu_cls[c] = np.mean(Xw[mc], axis=0)
```

`M-Train:662–675`

This repeats the problem documented in `Audit:815–861`.

For incomplete prompt groups, residualize the class design as well.

\[
\widetilde Y=M_PY,\qquad
\widetilde X=M_PX
\]

\[
\widehat B=
(\widetilde Y^\top\widetilde Y+\lambda I)^{-1}
\widetilde Y^\top\widetilde X.
\]

The correct implementation already exists.

`M-Math:89–151`

Reuse `_solve_exact_fwl_centroids()`.

### P1 — Nominal 24-dimensional QDA is overparameterized

The QDA implementation constructs

\[
S_B=\frac1{18}\mu^\top\mu
\]

from 18 class means and extracts 24 generalized eigenvectors.

`M-Train:752–770`

The between-class scatter has rank at most 18, normally at most 17 under centered class geometry.

At least six of the selected 24 directions lack independent between-class mean information.

Use numerical-rank selection, with an initial cap of 17. Additional covariance-discriminative directions must be justified separately.

### What is correctly fixed

The six-view reader uses OpenPool OOF RMS to scale competition and OpenPool streams.

`M-Train:926–932`

The pair-head RMS comes from OpenPool predictions.

`M-Train:2015–2017`

The whitening construction uses rank-revealing SVD and residual directions.

`M-Train:696–739`

The downstream replay helper reconstructs:

- Calibrated neural scores.
- Six feature-view scores.
- Cross-view PLDA.
- QDA.
- Pair projections.
- Whitened features.

`M-Train:1037–1092`

These are legitimate improvements.

### Remaining computational issue

The downstream trainer repeatedly constructs dense \(4096\times4096\) covariance matrices and performs eigendecompositions.

`M-Train:675–693,714–733`

One FP64 matrix consumes

\[
4096^2\times8=128\text{ MiB}.
\]

There are multiple simultaneous matrices and five-fold fits across six views.

Persist the extracted features before this CPU stage. Prefer training-only dimensionality reduction to 256–512 dimensions per raw 4096-dimensional view before repeated PLDA fitting. Validate the accuracy cost.

---

## 4.9 Checkpoint and export redesign

### Current resume is incomplete

Saved state includes:

- Trainable parameters.
- Scheduler.
- Visitation mask.
- Row margins and rivals.
- Confusion matrix.
- Pregradient calibration logits.

`M-Train:1589–1605`

Missing:

- AdamW moments and step counters.
- GradScaler.
- NumPy RNG.
- CPU and CUDA Torch RNG.
- Hard-negative queue and pointers.
- Impostor ring.
- Prior EMA.
- Current pair weights.
- Current microbatch.
- Exact mining batch schedule.
- Corpus and model revision fingerprints.

The loader restores only the listed subset.

`M-Train:1939–1952`

Round 2 can regenerate a different mining schedule because it consumes an unrestored impostor ring **before** loading the Round 2 checkpoint.

`M-Train:1967–1976`

### Required checkpoint contract

```python
checkpoint = {
    "format_version": 2,
    "model_revision": revision,
    "dataset_fingerprint": dataset_hash,
    "training_config": config,
    "trainable_sd": trainable_state,
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "scaler": scaler.state_dict(),
    "numpy_rng": rng.bit_generator.state,
    "torch_rng": torch.get_rng_state(),
    "cuda_rng": torch.cuda.get_rng_state_all(),
    "phase": phase,
    "next_batch": next_batch,
    "batch_schedule": batch_schedule,
    "queue": queue_state,
    "prior_ema": prior_ema,
    "pair_weights": pair_weights,
    "visited": visited_mask,
    "margins": row_margins,
    "rivals": row_rivals,
    "confusion": confusion,
    "microbatch": microbatch,
}
```

Save atomically every **20–30 minutes**, retain two generations, and verify restoration across an intentionally interrupted pilot.

### Export parity

The current adapter and custom-head save is a substantial improvement over Stage L.

`M-Train:1982–1997`

However, the current replay assertion operates on the same in-memory head pack and already extracted features.

`M-Train:2019–2028`

It does not verify:

- Reconstructing the quantized base.
- Reloading the PEFT adapter.
- Reloading the custom head.
- Tokenizer revision.
- Rebuilding role lookup arrays.
- Loading the serialized NPZ into a fresh process.

Also, the comment promises `<1e-5`, while the assertions permit `<1e-4`.

**Add a fresh-process, raw-text-to-logits round-trip test before any full run.**

---

# 5. Offline Kaggle integration

## 5.1 Reassessment of the current offline claim

I agree that several prior defects have been repaired.

The current exporter uses the Z29 branch with 25% unary and 75% within-group scores.

`Export:917–931,1052`

The notebook does the same for recovered multirow clusters.

`NB:1407–1419`

The exporter's Lean configuration excludes V-free attention, CrossPerp and frontier streams.

`Export:130`, `Manifest:26–45`

The bundle itself is recorded as 2,323.1 KB with `allow_pickle=False`.

`Manifest:1–15`

However, three deployment claims remain unverified.

### 1. The 22-minute runtime remains hard-coded

`Export:1505–1515`

The exporter writes fixed component budgets. There is no measured end-to-end Kaggle GPU run in that path.

### 2. The 268.8 MB measurement is CPU working-set memory

The local smoke test explicitly disables GPU backbones.

`NB:2490,2502,2514,2561,2638`

`results/vox_v2_final/_tmp_nb_out.txt:1` confirms the clustering runtime and process peak.

It provides no measurement of GPU VRAM.

### 3. The reported 79.39% grouped holdout uses a different inference path

The exporter groups evaluation passages using true prompt membership and applies Hungarian assignment to negative log-marginals.

`Export:1374–1393`

The notebook uses blind clustering, subsequent refinement, macro-aware unnormalized utility and cohesion-gated Hungarian assignment.

`NB:2216–2218,2295–2312,2083–2108`

Furthermore:

- The exporter uses cached `lora_270k_probs.npz` predictions.
- The exporter uses `stage_g_bidir_clade_probs.npz`.
- The notebook expects actual neural checkpoints with different interfaces.

`Export:1055–1079`, `NB:1257–1304,1477–1538`

The exporter also computes a holdout-label-dependent LoRA alignment check.

`Export:1060–1061`

Its five-fold auxiliary training population is constructed over all 150 prompts before the canonical holdout split is isolated.

`Export:821–837,866–890,924–933`

That makes the reported grouped holdout a useful research diagnostic, with additional caveats around nested holdout independence.

**The offline package is structurally improved. The 79.39% result still cannot certify the live notebook.**

---

## 5.2 Exact integration changes

### Change 1 — Introduce a versioned reader manifest

Replace the current filename heuristics for Stage M assets.

`NB:257–354`

Currently, any `adapter_model.safetensors` can be classified as the Qwen4B adapter.

`NB:315–322`

This will misroute the Stage M PEFT export.

Use a manifest such as

```json
{
  "schema_version": 2,
  "reader_type": "causal_multilayer_role",
  "backbone": "Qwen/Qwen3-8B-Base",
  "base_revision": "<pinned revision>",
  "hidden_size": 4096,
  "layers": [12, 24, 36],
  "embedding_size": 768,
  "quantization": "nf4_double",
  "max_length": 384,
  "tail_threshold": 408,
  "head_weight": 0.65,
  "tail_weight": 0.35,
  "adapter": "adapter_model.safetensors",
  "role_head": "role_head.pt",
  "multiview": "openpool_multiview_head.npz"
}
```

Include explicit class and pair order, tokenizer metadata, file hashes and role-LUT hashes.

Pin the successful backbone revision. The current fallback loop can silently substitute an alternative checkpoint.

`M-Train:98–123,1833–1847`

### Change 2 — Implement an independent Stage M reader runner

The existing Qwen4B runner assumes:

- Custom rank-16 toggle wrappers.
- Layers 2–5 and 20–23.
- A simple `head_W`.
- Mean pooling at L23.

`NB:1271–1298,1421–1448`

That interface is incompatible.

The new path should follow this structure.

```python
def run_stage_m_reader(texts, assets, device):
    tokenizer = load_local_tokenizer(assets)
    base = load_local_nf4_automodel(assets, device)

    base = load_local_peft_adapter(
        base, assets.adapter_dir
    )

    reader = construct_role_reader(
        base, tokenizer, assets.manifest
    )

    restore_role_head_strictly(reader, assets.role_head)
    reader.eval()

    S, P, views, lengths = extract_causal_corpus_gpu(
        reader,
        tokenizer,
        texts,
        device,
        torch.float16,
        True,
        batch_size=4,
        max_len=384,
    )

    with np.load(assets.multiview, allow_pickle=False) as f:
        pack = {k: f[k] for k in f.files}

    out = predict_openpool_multiview_from_pack(
        pack, views, S, P
    )

    return out, lengths
```

Reuse the tested implementations from:

- `M-Train:151–199`
- `M-Train:743–749`
- `M-Train:803–813`
- `M-Train:1037–1092`
- `M-Train:1185–1306`
- `M-Train:1675–1762`

All asset loading must resolve mounted local files. Preflight compatible local dependencies and disable automatic package/model fetching.

### Critical function-name collision

The notebook defines

```python
spow75_l2_rows(X, scale_views=10)
```

and scales its output by \(1/\sqrt{10}\).

`NB:1176–1180`

Stage M's function returns unit-norm features.

`M-Train:325–333`

Blindly copying the replay helper into the notebook risks changing feature magnitudes by a factor of

\[
\sqrt{10}=3.162.
\]

Give Stage M's helper a distinct name or encapsulate the reader implementation in its own namespace.

### Change 3 — Make the compact BERT readers genuinely deployable

The historical Stage K reader deletes its model.

`K-Train:2179–2188`

Its output NPZ contains logits, pair scores and whitened representations.

`K-Train:2269–2288`

The notebook's generic 18-class `AutoModelForSequenceClassification` runner cannot reconstruct that entire custom multiview pipeline.

`NB:1499–1538`

Either locate separately preserved compatible checkpoints or retrain the compact pair with:

- Encoder and tokenizer.
- Custom pooling/head.
- Downstream projection matrices.
- Frozen RMS and calibration.
- Class order and preprocessing.
- Reload verification.

The observed original T4 training elapsed time for both compact readers was approximately

\[
11840.6/3600=3.29\text{ hours}.
\]

`results/vox_v2_final/stage_k_openpool_single_reader_summary.json:151–157`

That gives the BERT recovery job a measured historical cost anchor.

### Change 4 — Refit the offline bundle around real Stage M outputs

Replace the fixed stream registry and proxy loading.

`Export:1055–1107,1148–1189,1395–1410`

Use separate registries for pointwise and within-group streams.

| Stream | Exposed outputs |
|---|---|
| Stage M Qwen8B | Neural logits, fused logits, 288-D Z, 28 margins |
| ModernBERT | Neural logits, embedding, twin margins |
| RoBERTa | Neural logits, embedding, twin margins |
| CPU structural | Unary, within, pair scores |
| Optional second decoder | Same interface as Qwen8B |
| Optional likelihood panel | Calibrated candidate residuals |

Export all fitted transformations required to generate \(U\) and \(G_m\):

- Means and scales.
- Whitening transforms.
- Class centroids.
- Prompt eigenvectors and eigenvalues.
- Temperature parameters.
- Modality weights.
- Affine intercept and Gram parameters.
- Degree-dependent gamma and selected `psi_scale`.
- Pair calibration coefficients.
- Optional QDA parameters.

A numeric implementation of these parameters is entirely feasible with `allow_pickle=False`.

Fit deployment coefficients on the exact frozen neural outputs that the notebook reconstructs.

### Change 5 — Wire the B3 DP

The current notebook calls the ordinary permanent.

`NB:2295–2297`

Add the implementation from `M-Math:976–1097` alongside the existing bitmask tables in `NB:1631–1658`.

For the selected production recipe:

```python
U, grams = build_b3_inputs(
    reader_outputs,
    groups,
    frozen_eb_pack,
    frozen_affine_pack,
)

M = batched_exact_b3_subset_marginalized_permanent(
    U,
    groups,
    G_by_m=grams,
    tau=0.55,
    psi_scale=selected_psi,
    dtype=np.float64,
)
```

Every subsequent unary-changing pair update must recompute its corresponding marginals with the **same B3 terminal potential**.

The evaluator already centralizes this behavior.

`M-Eval:1156–1163,1194–1197,1231–1234`

Do not apply an ordinary permanent to updated B3 logits and silently discard the terminal subset score.

### Change 6 — Preserve macro-BA and feasibility checks

Keep the corrected unnormalized assignment utility from `NB:2083–2108`.

However, one overstatement remains in the source.

`NB:2033–2055` describes 128-node Gauss–Legendre quadrature as exact even for 400+ groups.

A 128-node rule integrates polynomials of degree through 255 exactly. The relevant product has degree \(G-1\).

Therefore, the exact polynomial guarantee applies through 256 groups.

For larger batches, verify numerical convergence against count-distribution DP or higher-order quadrature.

Also check the evaluator's full-group refinement branch.

`M-Eval:1299–1305` replaces a submatrix using `MA * maximum(in_s, 0.5)`. This operation does not generally preserve both row and column totals.

Validate feasibility after every refinement, including protected full groups.

---

## 5.3 Can two decoders fit under 12 GB?

There are two distinct constraints.

1. Total mounted assets.
2. Peak live GPU memory.

The manifest explicitly describes a **12 GB mounted-weight budget**.

`Manifest:89–96`

Sequential loading solves the live-memory problem. It cannot reduce the total mounted model files.

| Model | Ideal packed 4-bit parameter floor |
|---|---:|
| 8.2B | 4.10 GB |
| 9.2B | 4.60 GB |
| 14B | 7.00 GB |
| 8.2B + 9.2B | 8.70 GB |
| 8.2B + 14B | 11.10 GB |

These floors exclude quantization metadata, unquantized embeddings, adapters, tokenizers and compact readers.

**Under a strict 12 GB total mounted budget, a practical 8B + 14B + BERT deployment is unlikely.**

A mounted 4-bit checkpoint must already be serialized in a compatible compact format. Loading a 16 GB FP16 model with `load_in_4bit=True` does not make its mounted files 4 GB.

### Recommended deployment priority

1. Qwen3-8B NF4.
2. ModernBERT-base and RoBERTa-base.
3. CPU and B3.
4. Optional second decoder only after actual byte accounting.

For a two-T4 environment, assign distinct readers to distinct GPUs when supported by the available assets. Do not assume combined VRAM makes a single oversized model automatically loadable.

---

## 5.4 Optional exact target-model likelihoods

This deserves investigation, subject to authentic, compatible checkpoints actually being available within the offline constraints.

The current cross-perplexity panel uses proxy observers such as GLM-Edge, Gemma2-2B, Phi and Qwen3-4B.

`scripts/colab_stage_e_multilineage_cross_perplexity.py:57–77`

Those are different from the claimed target generators.

For an authentic candidate model \(c\), compute teacher-forced likelihood

\[
\ell_c(x)=
\sum_{t=2}^{T}
\log p_c(x_t\mid x_{<t}).
\]

For cross-tokenizer comparisons, include byte-normalized likelihood

\[
b_c(x)=\frac{\ell_c(x)}
{\max(1,|\operatorname{UTF8}(x)|)}.
\]

### Required implementation

- Use the correct tokenizer and passage conditioning.
- Score shifted targets.
- Exclude padding and artificial context tokens.
- Chunk vocabulary projections or token positions to avoid retaining enormous logits.
- Accumulate log probabilities in FP32 or FP64.
- Restore original row order.
- Fit candidate-specific residual calibration using available training partitions.
- Include opening, body and closing likelihood features separately.

Use **raw-text likelihood** when original generation prompts are unavailable. This is an approximation to the original conditional generation likelihood.

Quantized scoring is also exact only with respect to the selected quantized checkpoint and numerical implementation.

If authentic GLM-5.3, Kimi-K3 or Qwen3.8-Max weights cannot satisfy the mounted-size, memory, architecture or runtime conditions, exclude those branches.

I found no on-disk evidence establishing that the named authentic checkpoints fit the proposed environment.

### Nine-hour runtime budget

The Kaggle budget recorded in the manifest is 540 minutes.

`Manifest:77–87`

I would allocate the following **engineering ceilings**, pending measured execution.

| Stage | Budget |
|---|---:|
| Startup, loading, dependency checks | 20 min |
| Primary Qwen8B | 90 min |
| Compact readers | 15 min |
| CPU, clustering, exact DP, postprocessing | 30 min |
| Optional second decoder | 120 min |
| Optional likelihood panel | 180 min |
| Safety reserve | 85 min |
| **Total** | **540 min** |

The notebook currently defaults to only 42 minutes and checks remaining runtime primarily before the twin cross-encoder.

`NB:2182–2191,2256–2263`

Replace this with a global deadline, per-stage measured throughput, and admission checks before starting optional readers.

For 4,000 rows, a 90-minute primary-reader budget requires only

\[
4000/5400=0.741\text{ passages/s}.
\]

That is a realistic engineering target to verify experimentally.

---

# 6. Fast clean local evaluator

## 6.1 The current evidence does not identify a measured single hotspot

The log measures 255.5 seconds for the entire rotation.

`M-Log:6`

It does not measure individual stages.

The claim that `JointFull=(2699,630)` causes the full slowdown is unsupported by the current telemetry.

I would investigate the repeated exact permanent calculations **before** blaming covariance estimation.

## 6.2 The most obvious computational hotspot — repeated DP

For \(C=18\), the number of transitions in one forward subset-DP pass is

\[
E(m)=\sum_{k=1}^{m}k\binom{18}{k}.
\]

| Group size | Forward transitions |
|---|---:|
| 6 | 169,236 |
| 12 | 2,190,060 |
| 18 | 2,359,296 |

For full groups:

\[
E(18)=18\cdot2^{17}.
\]

One forward/backward computation over 31 complete groups requires at least approximately

\[
2(31)(2359296)
=146.3\text{ million}
\]

edge traversals, excluding marginal reductions.

The current DP uses repeated indexed NumPy gather and scatter operations.

`M-Math:1050–1095`

The ordinary permanent path has similar loops.

`K-Decode:575–622`

Each `_run_hodge()` can trigger:

1. Initial permanent.
2. Absent-twin recalculation.
3. First pair correction.
4. Second pair correction.

`M-Eval:1163–1234`

That process repeats across multiple models and layouts.

Validation also executes eight separate B3 potential evaluations over the same uneven validation layouts.

`M-Eval:2316–2331`

### Additional overlooked RAM discrepancy

The B3 comments claim less than 1.6 MB of transient DP buffers.

`M-Math:990–992`

For four full-size FP64 groups, the stored forward arrays alone require

\[
2^{18}\times4\times8=8\text{ MiB}.
\]

This excludes backward arrays, transition tables and temporary indexed copies.

The stated buffer estimate is inaccurate.

---

## 6.3 Exact speedup plan

The required speedup is

\[
255.5/25=10.22\times.
\]

Twenty rotations currently project to 85.17 minutes. At 25 seconds per rotation, the target is 8.33 minutes.

### Step A — Add exclusive timing

Instrument these exact regions.

| Region | Lines |
|---|---|
| Detrending and affine fitting | M-Eval:1533–1580 |
| Swap optimizers | M-Eval:1660–1689 |
| Common EB fits | M-Eval:1715–1723 |
| Full EB extras | M-Eval:1725–1748 |
| Lean EB extras | M-Eval:1750–1776 |
| Pair calibration and Hodge fitting | M-Eval:1820–1872 |
| Validation gamma fitting | M-Eval:2280–2314 |
| Eight validation B3 sweeps | M-Eval:2316–2331 |
| Legacy decoder validation | M-Eval:2338–2356 |
| Outer scoring by model and layout | M-Eval:2419–2486 |
| Permanent kernel | M-Math:1025–1095 |

Record cumulative DP calls, exact transition counts, changed-group counts and elapsed time.

Use `time.perf_counter()` and avoid double-counting nested timers.

### Step B — Compile the exact recurrence

The most promising implementation is a compiled CPU kernel using precomputed bitmask transitions, contiguous arrays and a parallel loop over independent groups.

Keep FP64 for the reference B3 path.

\[
F_{r+1}(S\cup\{c\})
\mathrel{+}=F_r(S)W_{rc}
\]

\[
B_r(S)=
\sum_{c\notin S}W_{rc}B_{r+1}(S\cup\{c\})
\]

\[
B_m(S)=e^{\Psi_m(S)-\max_T\Psi_m(T)}.
\]

Then

\[
M_{rc}\propto
W_{rc}
\sum_{S:c\notin S}
F_r(S)B_{r+1}(S\cup\{c\}).
\]

A compiled implementation can use existing local Numba/Cython/C++ tooling if available. No such code was executed or installed during this consultation.

Retain the existing NumPy reference for verification.

**Do not substitute the BERT audit's fast permanent helper.**

Despite its function name, `B-Audit:533–575` delegates to `_bethe_clade_perm_same_size()`. Its global inference is approximate.

### Step C — Share forward arrays across `psi` candidates

The eight validation runs change only the terminal potential for each fixed full/lean configuration.

The forward tables depend on \(U\), not \(\psi\).

Therefore:

```python
F = forward_dp(U)

for psi in (0.0, 0.35, 0.65, 1.0):
    terminal = make_terminal(gram, psi)
    M = backward_and_marginals(F, terminal)
```

This eliminates six redundant forward sweeps across the full and lean candidates.

Cache mask membership matrices or generate terminal potentials recursively. The current code rebuilds them inside each call.

`M-Math:1025–1046`

### Step D — Recompute only changed groups

The absent-twin branch uses one Boolean for the entire partial layout.

`M-Eval:1168–1197`

If one group changes, it recomputes every partial group.

Replace it with a set of changed group indices.

```python
changed = set()

if accepted_update:
    changed.add(group_id)

if changed:
    recompute_only(changed)
```

Make the same optimization for subsequent pair updates.

### Step E — Cache singleton EB scores and feature projections

`_predict_eb_looem()` computes singleton scores even when callers discard those values.

`M-Eval:1980–1995,2218–2225`

Several paths independently recompute whitening.

`M-Math:353–358,378–390,664–674`

For each fitted modality and rotation:

```python
cache[tag] = {
    "singleton": singleton_logits,
    "parallel": projected_parallel,
    "perpendicular": projected_perpendicular,
    "grams": grams_by_degree,
}
```

Vectorize singleton scoring instead of executing a Python loop over hundreds of individual one-row groups.

`M-Math:411–423`

Cache only fold-fitted pointwise transformations. All peer-sensitive residuals must still use the current observed group.

### Step F — Eliminate unnecessary EB fitting

With the currently loaded Stage K reader and no extra Stage M reader, the evaluator fits:

- Three common EB modalities.
- Four full-only extras.
- Two lean-only extras.

Each runs five OOF fits and one full fit.

\[
9(5+1)=54
\]

EB core fits per rotation.

`M-Eval:1695–1766`, `M-Math:550–566`

The joint and Z640 covariance branches are the largest.

For development, retain:

- BERT whitened features.
- Qwen8B whitened features when available.
- One compact pointwise/structural adapter.
- One joint discriminative representation of at most 64 dimensions.

Do not simply set `max_pca_dim=64` and assume a cheap fit. The existing PCA path calls a full SVD before truncation.

`M-Math:244–249`

Use training-only low-rank supervision or a compact fixed projection followed by fold-local fitting.

Dropping modalities changes the model. Run it as a separately labeled experiment.

### Step G — Separate regression testing from full scientific evaluation

The current program calculates:

- Legacy reference.
- C0.
- M1.
- M2.
- M3.
- M4.
- M4b.
- M5.

`M-Eval:2427–2486`

Legacy streams are also prepared for each test pack even though the clean models do not consume them.

`M-Eval:1914–1921,1951–1954`

Introduce three modes.

| Mode | Models |
|---|---|
| `development` | C0, strongest singleton, M4 |
| `deployment` | Actual offline candidate and its principal control |
| `research` | Complete eight-model comparison |

The first two should omit legacy caches and their Hodge/decoder fits entirely.

### Target timing allocation

| Stage | Development target |
|---|---:|
| Fold preprocessing and stacker | 3 s |
| EB fitting | 4 s |
| Pair/Hodge fitting | 3 s |
| Validation | 4 s |
| Exact outer DP and refinement | 8 s |
| Diagnostics | 2 s |
| **Total** | **24 s** |

This is an acceptance budget, not measured performance.

I would consider **under 25 seconds per development rotation attainable** with compiled recurrence, caching and reduced candidate count. I cannot promise under 25 seconds for the complete eight-model evaluator on the current machine without profiling.

---

## 6.4 Additional correctness checks before calling it P0-clean

The synthetic unavailable-peer test constructs six clean observations and twelve corrupted rows in a separate group.

`M-Math:1462–1472`

That is a legitimate mathematical isolation test.

It does not execute the complete feature producer, stacker, blind clusterer, Hodge and submission pipeline.

Add the following end-to-end tests.

1. Rebuild all pointwise features from the observed passages alone.
2. Replace unavailable raw passages with adversarial text before cache construction.
3. Confirm observed unary features remain unchanged.
4. Confirm identical sampled IDs across evaluators.
5. Confirm identical predictions after undoing row permutations.
6. Confirm no supervised inner fit sees its own evaluation prompt labels.
7. Compare reference and optimized DP marginals on real `m=1..18` groups.
8. Assert finite scores and marginal row/column constraints.
9. Check actual checkpoint reload.
10. Validate a real Parquet round trip without swallowing failures.

The existing evaluator catches and ignores Parquet exceptions.

`M-Eval:1418–1425`

That should become a hard failure in release verification.

---

# 7. Updated ranked action plan

## 7.1 Starting immediately

### Priority 0 — Protect the available compute

**Today**

- Stop the Stage L job.
- Keep the VM allocation.
- Preserve any already completed artifacts.
- Allow the existing local evaluation to finish.
- Do not launch the full Stage M trainer unchanged.

### Priority 1 — Correct the trainer

Before the next expensive run:

1. Fix false gradient coverage.
2. Fix complete durable resume.
3. Pin the exact backbone and data revision.
4. Remove incorrect family supervision.
5. Disable hard mining initially.
6. Start with CE classification.
7. Introduce permanent calibration and validation prompts.
8. Establish raw-text checkpoint reload parity.

### Priority 2 — Establish a controlled Qwen8B baseline

Use a bounded pilot to measure:

- Sustained passages/s and non-padding tokens/s.
- Peak allocated and reserved VRAM.
- Nonfinite step frequency.
- Recovery after forced interruption.
- Validation BA by length quartile.
- Exact exported-checkpoint replay.
- Full 18-class confusion matrix.

Then authorize the complete run based on the measured throughput and stable learning curve.

Retry faster GPU allocation after establishing resume safety. I would favor A100/H100 for full-depth multi-epoch work and use the T4 for pilots, compact-reader recovery and inference validation.

### Priority 3 — Repair singleton evaluation

Use identical sampled rows and the dedicated BERT/Qwen domain experts.

Report both:

- All outer passages treated independently.
- The realistic singleton layout with blind clustering and macro decoding.

These answer different scientific questions.

### Priority 4 — Make the offline pipeline the development target

Create one shared inference implementation for:

- Local deployment-equivalent CV.
- Bundle fitting.
- Generated Kaggle notebook.
- Fresh-process replay.

Do not maintain three independently evolving implementations of the same reader and decoder.

### Priority 5 — Evaluate B3 gains with the new reader

Only after obtaining reliable Qwen8B unary scores:

- Refit temperatures.
- Refit all affected modality weights.
- Run the controlled B3 ablation.
- Reevaluate ambiguous twin pairs.
- Reevaluate true versus blind clustering.

### Priority 6 — Add a second expert conditionally

Train or deploy the second decoder only when it demonstrates complementary errors.

Measure conditional recovery:

\[
R_{B|A}=
P(B\text{ correct}\mid A\text{ wrong}).
\]

Measure the corresponding harm:

\[
H_{B|A}=
P(B\text{ wrong}\mid A\text{ correct}).
\]

Select the model by its cross-fitted ensemble contribution per unit of inference cost.

---

## 7.2 Realistic milestone forecasts

These are **conditional planning ranges**, not measured predictions. The first two rows are anchored to the available local results. Later rows assume the indicated unary reader milestones are actually achieved.

| Milestone | `m=1` | `m=6` | Uneven | `m=12` | `m=18` |
|---|---:|---:|---:|---:|---:|
| Current clean system, provisional | 55–60 | 61–66 | 67–70 | 67–71 | 76–79 |
| Dedicated singleton repair + calibrated B3 | 58–63 | 63–68 | 68–72 | 69–74 | 77–81 |
| First useful Qwen8B reader | 67–73 | 70–77 | 74–80 | 76–82 | 81–86 |
| Strong Qwen8B replication | 76–80 | 78–83 | 81–86 | 83–88 | 86–90 |
| Complementary decoder + validated specialists | 79–83 | 81–86 | 84–89 | 86–90 | 88–92 |
| Exceptional reader and authentic likelihood evidence | 82–86 | 84–89 | 87–91 | 89–93 | 91–94 |

The final row is an upside scenario. It depends on additional information sources that are currently unverified for deployment.

### Why 80% singleton does not automatically yield 90% uneven

Using the current Rotation 01 M4 results as a crude illustration, define the fraction of singleton errors recovered by context:

\[
r_m=\frac{A_m-A_1}{1-A_1}.
\]

For full groups:

\[
r_{18}=\frac{0.7814-0.5648}{1-0.5648}
=49.77\%.
\]

For uneven groups:

\[
r_{\mathrm{uneven}}
=\frac{0.6853-0.5648}{1-0.5648}
=27.69\%.
\]

If a hypothetical 80% reader retained those same recovery fractions:

\[
A_{18}\approx0.80+0.20(0.4977)=89.95\%
\]

\[
A_{\mathrm{uneven}}\approx
0.80+0.20(0.2769)=85.54\%.
\]

This is a sensitivity calculation across different sampled layouts, not a validated scaling law.

It nevertheless shows the size of the challenge.

At 80% singleton, reaching 90% uneven requires recovering **50% of the remaining errors**, almost twice the current illustrative uneven recovery fraction.

That is why the 0.85–0.87 uneven target is considerably more credible than 0.90.

---

## 7.3 Suggested CU allocation

Treat these numbers as spending ceilings. Actual costs depend on Colab's live billing rates.

| Workstream | Maximum initial allocation |
|---|---:|
| Trainer correction, pilot and recovery verification | 80 CU |
| Primary Qwen3-8B training | 850 CU |
| Compact-reader checkpoint recovery | 120 CU |
| Reader pooling and objective improvement | 350 CU |
| Conditional second decoder | 550 CU |
| Offline deployment and likelihood experiments | 200 CU |
| Failure and allocation reserve | 329 CU |
| **Total** | **2,479 CU** |

Do not automatically exhaust each allocation. Reallocate based on measured forward progress.

---

# 8. What would change my recommendation?

I would use the following release gates.

| Gate | Required evidence |
|---|---|
| Training integrity | 100% of intended rows committed in successful optimizer steps |
| Resume | Interrupted and uninterrupted pilot produce equivalent continuation |
| Primary reader viability | Clear, reproducible improvement over compact BERT on independent passages |
| Forum replication | Approximately 79–81% on a genuinely comparable singleton protocol |
| B3 contribution | Positive paired improvement against identical `psi=0` controls |
| EB complexity | Demonstrated incremental held-out benefit |
| Second decoder | Positive incremental OOF benefit and compatible resource budget |
| Deployment parity | Reloaded raw-text predictions match reference within predefined tolerance |
| Kaggle resources | Fresh offline execution, actual peak memory below limit and runtime below nine hours |

For the 20 rotations, retain mean deltas and win counts, but use prompt-resampled uncertainty where possible. The rotations repeatedly reuse the same 150 prompts. The current `sd / sqrt(20)` calculation does not account for that dependence.

`M-Eval:602–617`, `Audit:80–101`

---

# Final assessment

The most important discovery in this consultation is that the project is still spending disproportionate effort on increasingly sophisticated group inference while its foundational reader remains substantially below the reported competitive frontier.

Exact B3 is worth keeping. Its mathematical verification is real. Its observed incremental gain is modest.

The current Stage M trainer contains several defects serious enough to invalidate the interpretation of another expensive training run. Fix them before committing the GPU.

**My recommended sequence is unequivocal.**

1. **Stop Stage L now.**
2. Correct Stage M training integrity and resume.
3. Establish a simple, strong Qwen3-8B OpenPool classifier.
4. Recover deployable compact BERT checkpoints.
5. Establish honest, paired singleton evaluation.
6. Integrate and validate the actual offline inference path.
7. Add B3, EB and specialists according to measured incremental benefit.

**The next breakthrough milestone is a reproducible, deployable 0.75–0.80 single-passage reader.** Until that exists, 0.9000 remains a research objective with insufficient empirical support.