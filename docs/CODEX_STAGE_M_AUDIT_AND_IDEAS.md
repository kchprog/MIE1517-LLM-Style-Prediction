# NameThatLLM VOX-V3 — Technical Audit and Breakthrough Roadmap

**Audit date:** December 30, 2026  
**Target:** 0.9000 18-Class Macro Balanced Accuracy  
**Deployment:** Offline Kaggle notebook, approximately 4,000 passages, single T4, under 12 GB VRAM, nine-hour deadline.

I inspected all 13 requested files, together with the evaluation drivers, upstream feature-generation scripts, offline bundle exporter, deployment manifest, additional scoreboards, and local literature reviews.

This was a strictly read-only static audit. No files were modified, and no Python, training, benchmarks, or heavy computations were executed. External web research required separate download approval under your standing instructions. That approval was unavailable, so the literature assessment below uses the research already present on disk and mathematical analysis. I have not independently verified external papers, current Kaggle rules, or model documentation.

---

# Executive verdict

**VOX-V3 has a substantially more serious problem than insufficient model capacity. Its strongest validation results, trained artifacts, and submission notebook represent different systems.**

I would immediately suspend further expensive training until the deployment and validation discrepancies are resolved.

My five most consequential findings are:

1. **Uneven-cluster validation contains hidden-peer information leakage.** Several cached representations were computed using complete prompt groups before the simulated test subsampling.
2. **The offline notebook cannot faithfully reproduce the trained Stage K/L neural systems.** The architectures, layer selections, pooling heads, calibration, output dimensionality, and exported artifacts disagree.
3. **Stage K's claimed 60.00% Open-Pool OOF result is not genuinely out-of-sample at the representation level.** Stage L also has a separate calibration contamination path through triplets.
4. **The biggest mathematical opportunity is modeling which authors are present in each incomplete prompt group.** The existing system concentrates disproportionately on permutations conditional on a guessed subset.
5. **0.9000 uneven accuracy requires a major improvement in passage-level evidence.** The measured incremental contribution of most recent decoder and Markov innovations is considerably below one percentage point.

The most promising new mathematical direction is an **exact subset-dependent Gaussian prompt-marginalization decoder**, combined with substantially stronger, independently trained short-passage readers and a properly trained incomplete-set model.

---

## Evidence conventions

For readability, source references below use these abbreviations. Line numbers refer to the actual files inspected, including physical JSON lines in the notebook.

| Reference | File |
|---|---|
| `LOG` | `docs/VOX_NARRATIVE_GUIDE_AND_RESEARCH_LOG.md` |
| `K-CV` | `results/vox_v2_final/stage_k_kaggle_rotated_cv_summary.json` |
| `K-Reader` | `results/vox_v2_final/stage_k_openpool_single_reader_summary.json` |
| `J` | `results/vox_v2_final/stage_j_unified_synthesis_summary.json` |
| `K-Markov` | `results/vox_v2_final/stage_k_markov_innovation_suite_summary.json` |
| `K-Novel` | `results/vox_v2_final/stage_k_novel_methods_summary.json` |
| `K-Dec` | `src/ntl_ext/stage_k_kaggle_uneven_batch_decoder.py` |
| `L-Opt` | `src/ntl_ext/stage_l_unified_vox_v3_hyperopt.py` |
| `NB` | `notebooks/vox_v3_kaggle_offline_code_submission.ipynb` |
| `K-Train` | `scripts/colab_stage_k_single_passage_reader.py` |
| `L-Train` | `scripts/colab_stage_l_full270k_90pct_push.py` |
| `WO` | `src/ntl_ext/stage_k_word_ontology_markov.py` |
| `Path` | `src/ntl_ext/stage_k_nonequilibrium_path_fwl.py` |
| `K-Eval` | `scripts/evaluate_stage_k_kaggle_realistic_rotated_cv.py` |
| `L-Eval` | `scripts/evaluate_stage_l_unified_vox_v3_hyperopt.py` |
| `M-Eval` | `scripts/evaluate_stage_k_markov_innovation_suite.py` |
| `Export` | `scripts/export_kaggle_offline_weights_bundle.py` |
| `Manifest` | `results/kaggle_offline_bundle/vox_v3_offline_bundle_manifest.json` |

**Measured** means recorded in a local results artifact. **Derived** means calculated from those results or directly implied by the inspected implementation. **Forecast** means an engineering estimate for an unexecuted experiment.

---

# Part A — Ruthless audit

## A1. Establish the real empirical baseline

### A1.1 The reported scores belong to materially different systems

| System | Full \(m=18\) | Uneven \(m=4..16\) | Evidence |
|---|---:|---:|---|
| Frozen Stage J AllHybrid, pooled 69 prompts | **81.48%** | — | `stage_j_rotated_split_cv_summary.json:471–479,561–570` |
| Stage J unified 20-channel, 0-MoE | 77.53% | — | `J:3011–3013` |
| Stage J unified 22-channel, AllHybrid | 76.75% | — | `J:3113–3115` |
| Stage K original M0 | 76.92% | 68.58% | `K-CV:51–55,83–86` |
| Stage K M2 partial Hodge | 76.71% | 68.66% | `K-CV:365–368,397–400` |
| Stage K M3 soft macro decoder | 76.73% | **68.90%** | `K-CV:522–525,554–557` |
| Stage K M4 full council | 76.70% | 68.63% | `K-CV:679–684,711–715` |
| Stage K M5 practical Lean Triad | **76.52%** | **68.15%** | `K-CV:836–841,868–873` |
| Markov benchmark V0 Lean4B | 75.558% | 67.595% | `K-Markov:258–260,579–581` |
| Markov benchmark V2 Full Council | 78.450% | 70.785% | `K-Markov:316–319,637–640` |
| Markov benchmark V3 Full Council + Markov | 78.441% | **70.822%** | `K-Markov:345–348,666–669` |

Three conclusions follow.

**First**, the 81.48% result is genuine as a recorded pooled diagnostic. It represents 1,012 correct predictions among 1,242 passages from 69 prompts. The 1,000 random partitions repeatedly partition those same prompts. They do not constitute 1,000 independent validation datasets.

**Second**, the 70.822% result includes research streams from Qwen3-8B, Gemma-2-9B, the compact reader, cross-perplexity, and conditional specialists.

See `M-Eval:758–808,1572–1573,1663–1683`.

**Third**, even the 68.15% Lean Triad result is currently an imperfect deployment proxy for reasons demonstrated below.

The Stage K scoreboard explicitly reports:

```json
"stage_k_openpool_single_reader_included": true,
"stage_l_full270k_h100_included": false
```

`K-CV:38–48`

I found no completed Stage L hyperopt summary in `results/vox_v2_final` during this audit.

**My baseline for planning is approximately 0.68–0.71 uneven research accuracy, with actual deployment accuracy unestablished.**

---

## A2. Critical validation leakage

### A2.1 P0 — Hidden-peer leakage through cached SetVoice predictions

**Severity: Critical. Confirmed implementation discrepancy.**

This is the most important validation finding.

The Kaggle simulation genuinely strips the held-out rows to shuffled `id,text` inputs.

`K-Eval:1259–1270`

However, it subsequently converts IDs back into indices of the complete 2,699-row feature bank.

`K-Eval:1586–1596`

That is valid for genuinely pointwise frozen embeddings. It becomes invalid when the stored predictions depend on other passages that have been removed from the simulated test set.

The SetVoice producer explicitly:

- Clusters the original complete canonical splits.
- Computes group means and relative lengths.
- Runs cross-passage attention.
- Saves the resulting contextual logits.

`scripts/colab_stage_h2_setvoice_255k.py:154–185,337–347,436–459`

Stage K later retrieves those already-contextualized logits and computes a new subset permanent.

`K-Eval:718–725,1223–1256`

The Markov benchmark does the same.

`M-Eval:725–732,1367–1370,1386–1396`

The intended computation is

\[
S_i^{\mathrm{valid}}
=f_\theta\left(x_i,\{x_j:j\in G_{\mathrm{observed}}\}\right).
\]

The implemented computation effectively uses

\[
S_i^{\mathrm{cached}}
=f_\theta\left(x_i,\{x_j:j\in G_{\mathrm{original}}\}\right),
\]

followed by a new assignment over observed rows.

For a simulated group containing four passages, a cached prediction may already encode information from up to 14 unavailable peers.

This is **structural leakage**, even though no evaluation labels enter the neural network.

The exact score inflation is unknown. The SetVoice marginal mixture alone has small coefficients of 0.04–0.05, but other affected streams are more consequential.

---

### A2.2 P0 — Nonlinear and bilinear features contain the same leakage

The problem extends beyond SetVoice.

#### Nonlinear cross-view engine

`scripts/fit_255k_nonlinear_crossview_and_ctx_pairs.py:116–135,229–242,285–287,321–341`

The producer computes

\[
\tilde z_i =
\sqrt{\frac{m}{m-1}}(z_i-\bar z_G),
\]

then applies nonlinear random features

\[
\phi_i=\operatorname{ReLU}(\tilde z_iW+b).
\]

Its pair features also depend on group-specific context \(V_G\).

The cached arrays are subsequently retrieved in `K-Eval:693–699,1607–1625` and `M-Eval:739–745,1349–1368`.

Re-centering the cached nonlinear output does not repair this.

\[
M_S\operatorname{ReLU}(M_GZW+b)
\ne
M_S\operatorname{ReLU}(M_SZW+b).
\]

#### Bilinear prompt-voice engine

`scripts/fit_255k_bilinear_prompt_voice_interaction.py:198–214,278–298`

The interaction has the form

\[
s_{ic}=(z_i-\bar z_G)^\top A_cV_G.
\]

After subsampling to \(S\), another centering operation produces a score still conditioned on \(V_G\), when the available information permits only \(V_S\).

The producer also applies a degree-dependent shrinkage of

\[
\min\left(\frac{m-1}{17},1\right).
\]

That degree is the original group's degree.

**This is a direct violation of the intended uneven inference experiment.**

Pure linear centering is a special case where subsequent centering can eliminate a common offset. Nonlinear transformations, contextual attention, degree-dependent shrinkage, and bilinear interactions generally survive that correction.

### Required repair

Maintain two separate caches.

| Cache type | Permitted content |
|---|---|
| Passage cache | Raw embeddings, token trajectories, independently computed logits, text-only features |
| Layout cache | Group means, contextual embeddings, attention, PLDA residuals, pair features, assignment marginals |

The layout cache must be generated **after** subsampling and blind clustering.

Add a decisive invariance test:

1. Choose an observed subset \(S\).
2. Replace all excluded peers with unrelated passages.
3. Recompute all permitted inputs.
4. Require identical predictions and intermediate tensors for \(S\).

Existing permutation-invariance tests cannot detect omitted-peer leakage. A leaked contextual cache can be perfectly permutation invariant.

---

## A3. Offline submission fidelity

### A3.1 P0 — The exported Qwen ensemble differs from the notebook

The exporter defines its Qwen base score as

\[
S_{\mathrm{base}}=
0.50S_{\mathrm{joint5120}}
+0.35S_{\mathrm{SetVoice-ind}}
+0.15S_{Z29}.
\]

`Export:1050–1064`

The notebook computes

\[
S_{\mathrm{base}}^{\mathrm{NB}}
=
0.25S_{Z29,\mathrm{unary}}
+0.75S_{Z29,\mathrm{within}}.
\]

`NB:1322–1333`

These two expressions represent different classifiers.

The first two components account for **85% of the exporter's proxy Qwen base score**. The notebook does not reconstruct them.

Worse, the manifest assigns that stream substantial weight:

| Length regime | Qwen base | rsLoRA | Bidir readers | V-free attention |
|---|---:|---:|---:|---:|
| Short | 34.11% | 25.06% | 22.53% | 4.73% |
| Long | 35.52% | 24.43% | 22.56% | 4.84% |

`Manifest:26–45`

Therefore the stacker weights, RMS normalization and length detrending were fitted against representations that differ from those produced during actual submission.

**The reported 79.75% grouped holdout diagnostic cannot certify the notebook.**

---

### A3.2 P0 — Stage L Qwen architecture is incompatible with notebook rsLoRA inference

| Component | Stage L training | Offline notebook |
|---|---|---|
| Adapted layers | 16–22 | 2–5 and 20–23 |
| Early/mid/deep states | 6, 14, 22 | Different extraction and final layer |
| Classification pooling | Eight role-specific views | Final hidden-state mean |
| Projection | Nonlinear \(8D\rightarrow768\) | Direct matrix multiplication |
| Heads | Raw, within, 36 pair | `head_W`, optional `head_b` |
| Extraction length | 320 tokens | 512 tokens |

Evidence:

- `L-Train:1566–1592,1653–1674,1882–1925,2427–2436`
- `NB:1189–1217,1337–1362`

Only layers 20–22 overlap between the two adapter configurations.

The notebook accepts a checkpoint when `loaded_lora > 0` and a head exists. It does not enforce exact equality between required and supplied adapter parameters.

This creates two failure modes:

1. Pass 2 is skipped.
2. An incompletely loaded adapter is treated as available.

The historical dual-band LoRA is independently documented in `results/vox_v2_final/lora_270k_summary.json:5–29`. Its weights also require the matching trained scoring head.

**Recommendation:** Export the exact trained module graph, including role LUT, projections, normalization, layer indices, head weights, class mapping, and calibration. Reject partial checkpoint loading.

---

### A3.3 P0 — Training scripts export evaluation arrays instead of deployable neural networks

The Stage K training script deletes the trained model before fitting its downstream PLDA ensemble.

`K-Train:2179–2198`

The final payload contains logits, probabilities, pair scores and whitened representations for the known competition rows.

`K-Train:2257–2291`

The Stage L pipeline similarly:

- Merges LoRA and extracts representations.
- Deletes the core model and head.
- Saves numeric arrays.
- Deletes each cross-encoder after extracting known edges.

`L-Train:2413–2421,2490–2501,3780–3805,3897–3917,3980–4019`

The notebook expects Hugging Face sequence-classification directories and a usable Qwen adapter checkpoint.

`NB:1392–1453,1456–1493`

These training paths do not produce that deployment interface.

A 2,699-row score bank is useful for research CV. It provides no ability to classify an unseen passage.

**This is a release blocker.** Persisting complete checkpoints and validating their reload must happen before another expensive full-pool training run.

---

### A3.4 P0 — The Stage L cross-encoder is silently incompatible

Stage L trains a custom model with:

- Six pooled embedding views plus a scalar.
- A 512-dimensional projection.
- A 36-output pair head.
- An 18-output auxiliary head.

`L-Train:2656–2676`

Notebook discovery recognizes 28- and 36-label candidates.

`NB:243–247`

The actual loader then accepts only 28 labels.

```python
if int(getattr(cfg, "num_labels", 0) or 0) != 28:
    continue
```

`NB:1478–1482`

It also loads `AutoModelForSequenceClassification`, which does not reconstruct the custom six-view architecture.

A mounted Stage L 36-output classifier can therefore be discovered and silently excluded.

The classification head requires an explicit deployment implementation, followed by the trained `K28_IN_K36` mapping.

---

### A3.5 P0 — Advertised QKᵀ attention extraction is absent

The notebook describes three-band, value-free attention routing.

`NB:1110–1116`

The implementation initializes:

```python
vfree_ent_3band = np.zeros((N, 3), dtype=np.float32)
```

`NB:1227`

The hooks capture layer outputs, attention outputs and MLP outputs.

`NB:1234–1245`

They do not reconstruct the claimed value-free attention probabilities. The zero array is returned at `NB:1375`.

The active stream dictionary populates indices 0, 1, 2, 3 and 5. Index 4 is never activated.

`NB:2121–2159`

Similarly, the notebook discovers xperp observers but does not execute an xperp scoring path in the end-to-end runner.

**The V-free attention stream has positive trained ensemble weight and zero implemented contribution.**

Remove the stream from the fitted model or implement it faithfully.

---

### A3.6 Additional deployment discrepancies

| Severity | Finding | Evidence |
|---|---|---|
| High | Exported evaluation groups rows by true prompt and class dictionaries | `Export:1120–1126,1385–1396` |
| High | Exporter uses Hungarian on \(-\log M\), notebook uses \(-U\) | `Export:1393–1395`, `NB:1973–1993` |
| High | Exported bidirectional proxy uses Stage G within-group predictions, notebook averages raw classification logits | `Export:1074–1076`, `NB:1429–1453` |
| High | Zero-weight active streams can be resurrected with arbitrary 0.72/0.28 fallback weights | `NB:2174–2180` |
| High | Test CSV, model directories and adapter selection depend on recursive discovery order | `NB:163–249` |
| High | Class and pair ordering are exported but the notebook does not validate their semantic equality before scoring | `Export:1406–1412`, `NB:2106–2124` |
| High | Missing auto-discovered assets can result in a successfully completed notebook without a submission | `NB:2221–2227` |
| Medium | Manifest describes 8,192 character features while exporter generates 2,048 | `Manifest:7`, `Export:845–850` |
| Medium | Helmert fitting uses estimated token length \(1.32L_{\rm words}\), inference can use actual truncated Qwen lengths | `Export:757–779`, `NB:1781,1910–1914` |
| Medium | Training and submission use different token limits and pair truncation | `K-Train:2378,2445–2446`, `L-Train:1934,2432,2909–2920`, `NB:1107,1395,1460` |
| Medium | Missing text column silently becomes empty strings | `NB:2017–2022` |
| Medium | ID conversion forces strings without checking original ID type or uniqueness | `NB:2020,2041–2056` |
| Medium | \(N=0\) is advertised as supported, but `np.max(wm_row)` operates before the empty-batch guard | `NB:2089,2174–2182` |

The existing offline environment flags and `local_files_only=True` handling are good.

`NB:31–37,1157–1167,1417–1427`

The actual Parquet writer also performs meaningful readback validation.

`NB:2034–2056`

Retain both.

---

## A4. Runtime, OOM and resource audit

### A4.1 The 22-minute claim is a budget estimate

The manifest reports a 22-minute single-T4 execution plan.

`Manifest:77–87`

The exporter directly writes fixed timing constants.

`Export:1518–1523`

That does not establish an end-to-end measurement.

The reader's 32.76-second claim is better grounded, but still extrapolated. The recorded individual estimates are 21.78 and 10.98 seconds.

`K-Reader:83,142`

The extrapolation is

\[
t_{4000}
=t_{2699}\frac{4000}{2699}.
\]

`K-Train:2164–2170`

Those timings correspond to the base readers. They do not certify the large readers, deployment architecture, or cross-encoder.

### A4.2 Weight memory is not peak VRAM

`Manifest:89–96` reports 11.44 GB of mounted weights.

Sequential model loading makes the approach plausible. The relevant quantity is

\[
V_{\rm peak}
=
V_{\rm weights}
+V_{\rm activations}
+V_{\rm attention}
+V_{\rm workspace}
+V_{\rm allocator}.
\]

The notebook uses a Qwen batch of 16 and maximum sequence length 512.

`NB:1107–1108`

One FP16 hidden tensor occupies approximately

\[
16\times512\times2560\times2
=40\ \mathrm{MiB}.
\]

Seven captured tensors can retain approximately 280 MiB before other working buffers. Additional FP32 CPU transfers occur at `NB:1283–1290`.

The cross-encoder precomputation uses 32 undirected pairs, doubled for both orientations.

`NB:1498–1516,1828–1829`

For illustration, a 64-example, 16-head, 512-token FP32 attention matrix occupies

\[
64\times16\times512^2\times4
=1\ \mathrm{GiB}.
\]

Whether that full matrix is materialized depends on the installed attention implementation. This is a genuine risk, especially for DeBERTa in FP32.

The notebook has no equivalent of the training scripts' adaptive inference OOM retry.

### A4.3 Sparse clustering has quadratic worst-case behavior

The module computes chunked dense similarities.

`K-Dec:278–285,347–364`

The notebook additionally materializes

```python
S_snn_csr = (Un_csr @ Un_csr.T).tocsr()
```

`NB:896–911`

A sparse matrix product can become dense when many rows share the same neighbors.

The `<50 MB` assertion is a particular test result, recorded as 49.76 MB in `K-CV:12–15`. It is not a general bound.

At 4,000 passages, a dense \(4000^2\) FP32 array alone requires approximately 61 MiB. Sparse indices and Python adjacency dictionaries can increase the footprint further.

### A4.4 Permanent decoder memory can be substantially reduced

The notebook batches every group having the same cardinality.

`NB:1619–1657`

The forward DP storage is approximately

\[
4B\sum_{r=0}^{m}\binom{18}{r}
\]

bytes for FP32.

For 222 groups of 18, this is approximately 222 MiB for forward states alone.

This is CPU RAM, not GPU VRAM.

Stage L already contains a better chunking implementation using eight groups for \(m\ge12\).

`L-Opt:902–910`

Port it.

### A4.5 The program lacks a real deadline policy

The default wall-clock budget is 42 minutes, and its check occurs before loading the optional cross-encoder.

`NB:2085–2087,2152–2159`

There is no comprehensive deadline enforcement around Qwen, readers, pair batches, or artifact loading.

I would implement:

- A measured peak VRAM target of 10.5–11 GB.
- Length-bucketed dynamic batches.
- Individual model loading and unloading.
- Adaptive microbatch halving with replay of unprocessed rows.
- A valid baseline submission produced before optional refinement.
- A deadline reserve for final validation and output.

The nine-hour allowance is sufficiently generous that a carefully measured sequential ensemble deserves evaluation.

---

## A5. Training leakage and reproducibility

### A5.1 P0 — Stage K's Open-Pool OOF metric is contaminated

Stage K correctly captures pre-gradient calibration logits before the final calibration slice.

`K-Train:1688–1703`

However, after all training passes it extracts the calibration representations again using the trained model.

`K-Train:2158–2166`

Those post-training logits and representations are passed into the downstream fitting routine.

`K-Train:2188–2196`

The pre-gradient logits determine a scale cap.

`K-Train:861–869`

The actual neural OOF predictions then use the post-training logits.

`K-Train:880–891`

Consequently, the inner fold isolation applies to downstream calibration and PLDA fitting. The neural feature extractor has already trained on the supposedly held-out examples.

The report's 60.00% Open-Pool OOF accuracy at `K-Reader:151` should be relabeled as a **downstream cross-fitted diagnostic on training-exposed representations**.

The competition-side zero-fit 57.60% result remains more informative, subject to the separate batch-normalization limitation below.

### A5.2 Stage K violates its claimed passage independence

```python
rms_comp = np.array([
    max(float(np.sqrt(np.mean(s * s))), 1e-4)
    for s in stack_comp
])
```

`K-Train:917–920`

Each stream is normalized using the entire 2,699-row competition-side feature distribution.

This means a passage's fused score depends on other passages outside its current evaluation layout.

The historical log explicitly describes removing transductive RMS normalization as an earlier achievement.

`LOG:177–180`

This behavior has reappeared in the reader.

Freeze normalization on independent calibration data, or deliberately implement batch-dependent normalization in both CV and deployment and evaluate it as a transductive method.

---

### A5.3 P0 — Stage L triplets bypass prequential calibration isolation

Stage L correctly tags pairs and separates calibration pairs from ordinary training pairs.

`L-Train:896–918,1033–1035`

The triplet list is constructed for all prompts without a corresponding calibration flag.

`L-Train:948–953,1058–1062`

The trainer draws triplets from the entire list.

`L-Train:3301–3309,3351–3358`

This draw is enabled during Pass 1, before the prequential calibration evaluation at `L-Train:3332–3349`.

Therefore, calibration passages can have appeared in triplet gradient updates before being described as unseen.

The contamination is especially relevant because calibration selects high-density prompts containing the difficult twins.

`L-Train:826–842`

**Fix:** Partition prompts first, then construct every training object exclusively from its permitted prompt partition, including pairs, triplets, contrastive queues and mining pools.

---

### A5.4 Further Stage L calibration problems

1. **PLDA uses post-training representations.**  
   The prequential neural stream is mixed with PLDA predictions from representations extracted after training on calibration rows.  
   `L-Train:1274–1305,1326–1337,2488–2514`.

2. **Rare-pair fallback can include calibration labels.**  
   If there are fewer than 400 non-calibration training pairs, the Fisher fit falls back to all available pairs and can subsequently score the same calibration examples.  
   `L-Train:1375–1388,1422–1443`.

3. **Full coverage does not guarantee successful gradient updates.**  
   Rows are marked trained after backward, before the optimizer's scaler determines whether the update will be skipped.  
   `L-Train:3205–3219,3368–3379`.

4. **The cross-only CLI has a dangerous execution path.**  
   `--pillars cross` with the default `--only all` leaves `qwen_res` empty and can progress to an unconditional lookup of Qwen arrays.  
   `L-Train:3680–3683,3773–3781,3929–3933,3984–3999`.

5. **Hardware and model fallbacks change the actual experiment.**  
   The large-model catalog permits ModernBERT-base and RoBERTa-large fallback under other advertised names.  
   `L-Train:2868–2887,3827–3830`.

6. **Resume validation is insufficient.**  
   Existing checkpoint names and coverage fields are trusted without requiring a hash of data order, model revision, split membership, tokenizer and hyperparameters.  
   `K-Train:2406–2426`, `L-Train:3780–3805,3841–3856`.

---

### A5.5 The Open Pool prompt count requires reconciliation

| Artifact | Recorded prompts |
|---|---:|
| Narrative and intended multi-model pool | 44,054 |
| Stage J cross-encoder train | 43,154 |
| Stage J cross-encoder calibration | 900 |
| Stage K reader training | **59,557** |
| Stage K reader calibration | 1,100 |

`LOG:293–295`, `K-Reader:4–9`, `stage_j_cross_encoder_twins_summary.json:32–35`

The difference is 15,503 prompts.

A plausible explanation is that one count includes singleton groups while another counts only multi-model prompts. The current evidence does not establish that reconciliation.

This is consequential because the actual prompt-size distribution controls:

- Same-prompt pair coverage.
- Class co-occurrence.
- Effective FWL rank.
- Availability of genuine triplets.
- Exposure of the set decoder to incomplete groups.

Require one immutable data manifest reporting total prompts, multi-model prompts, singleton prompts, per-degree counts, per-class counts, and all 153 pair co-occurrence counts.

---

## A6. Mathematical audit of the decoder

### A6.1 The rectangular permanent is the right starting point

For a group of size \(m\), define

\[
\mathcal I_m=
\left\{y\in[18]^m:y_i\ne y_j,\ i\ne j\right\}.
\]

The implemented model is approximately

\[
p(y\mid x,G)
=
\frac{\exp\left(\sum_i s_{i,y_i}/\tau\right)}
{\sum_{y'\in\mathcal I_m}
\exp\left(\sum_i s_{i,y'_i}/\tau\right)}.
\]

The forward-backward subset DP in `K-Dec:575–623` and `NB:1588–1662` is appropriate for this model.

I do not see a fundamental recurrence error.

The major limitation is its statistical model. It does not explicitly represent:

- The distribution of present authors.
- Residual common prompt effects after incomplete centering.
- Posterior uncertainty over prompt cluster membership.
- Non-additive peer interactions.

Those omissions matter more as \(m\) decreases.

---

### A6.2 Incomplete centering remains biased

Consider

\[
x_i=u_g+\mu_{y_i}+\epsilon_i.
\]

The observed group mean is

\[
\bar x_g=u_g+\frac1m\sum_{c\in S_g}\mu_c+\bar\epsilon_g.
\]

The centered observation becomes

\[
x_i-\bar x_g
=
\mu_{y_i}-\bar\mu_{S_g}
+\epsilon_i-\bar\epsilon_g.
\]

For full groups with centered class means, \(\bar\mu_{S_g}=0\).

For incomplete groups it is generally nonzero.

Under uniform sampling without replacement,

\[
\operatorname{Cov}(\bar\mu_{S_g})
=
\frac{18-m}{17m}\Sigma_\mu,
\]

where \(\Sigma_\mu=18^{-1}\sum_c\mu_c\mu_c^\top\).

| Group size | Subset-mean variance multiplier |
|---:|---:|
| 4 | 0.2059 |
| 6 | 0.1176 |
| 10 | 0.0471 |
| 12 | 0.0294 |
| 16 | 0.00735 |
| 18 | 0 |

The existing multiplicity-shrunk FWL method applies

\[
a_m=\sqrt{\frac{m-1}{m}\frac{m-1}{17}}.
\]

`src/ntl_ext/stage_k_novel_methods.py:1093–1116`

This scales both genuine signal and contamination. It does not identify and remove \(\bar\mu_{S_g}\).

This is the mathematical motivation for my highest-ranked decoder upgrade in Part B.

---

### A6.3 The reader's PLDA centroid estimator is incomplete FWL

Stage K computes within-prompt centered features and then averages them by class.

`K-Train:748–765`

The estimator is effectively

\[
\hat\mu_c^{\mathrm{naive}}
=
\frac1{n_c}\sum_{i:y_i=c}(x_i-\bar x_{g(i)}).
\]

With uneven model incidence, the exact fixed-effects estimator requires residualizing the class design as well:

\[
\hat B
=
(Y^\top M_PY+\lambda R)^{-1}
Y^\top M_PX,
\]

subject to an identifying constraint such as

\[
\mathbf1^\top B=0.
\]

Here

\[
M_P=I-P(P^\top P)^{-1}P^\top.
\]

The narrative already describes this exact graph-Laplacian solution.

`LOG:74–85`

The reader implementation does not consistently use it.

Furthermore, the QR whitening construction has at most 18 columns, with the centered class-mean discriminative subspace normally having rank at most 17, regardless of the nominal `d_white=24`.

`K-Train:737,789–794`

Use rank-revealing eigendecomposition and explicitly test singular directions.

---

### A6.4 Posterior mixing can violate assignment feasibility

For valid rectangular assignment marginals,

\[
\sum_c M_{ic}=1,\qquad
\sum_iM_{ic}\le1.
\]

Stage K combines analytical and SetVoice marginals using a row-dependent length gate.

`K-Dec:919–937`

Consider two valid permutation matrices:

\[
A=
\begin{pmatrix}
1&0\\0&1
\end{pmatrix},
\quad
B=
\begin{pmatrix}
0&1\\1&0
\end{pmatrix}.
\]

Using row-dependent mixing weights \(w_1=0,\ w_2=1\) produces

\[
M=
\begin{pmatrix}
1&0\\1&0
\end{pmatrix}.
\]

The first column now sums to two.

Even small unequal weights can produce violations.

Related problems occur in:

- `L-Opt:1292–1314` — post-permanent log-probability updates followed by row softmax.
- `L-Opt:1478–1495` — row-dependent council fusion.
- `M-Eval:1386–1396` — length-dependent posterior blending.

The Poisson-binomial routine clips column sums to one.

`src/ntl_ext/stage_k_novel_methods.py:2614–2618`

Clipping does not reconstruct a valid joint posterior.

**Repair options:**

1. Use a common mixture weight per group.
2. Combine evidence before a single structured posterior.
3. Project approximate marginals onto the rectangular assignment polytope.

The second is preferable when the contributing scores are genuine unary or conditional evidence.

---

### A6.5 The macro-BA decoder is heuristic

The competition metric is

\[
\mathrm{BA}=
\frac1{18}\sum_c
\frac{\sum_i\mathbf1[\hat y_i=c,y_i=c]}{N_c}.
\]

For fixed predictions, its posterior expectation is linear in the decision indicators:

\[
\mathbb E[\mathrm{BA}\mid X]
=
\frac1{18}\sum_{i,c}
\mathbf1[\hat y_i=c]
\mathbb E\left[
\frac{\mathbf1[Y_i=c]}{N_c}\mid X
\right].
\]

Under independent groups and valid within-group exclusivity,

\[
U_{ic}
=
M_{ic}
\mathbb E\left[\frac1{1+N_{c,-g}}\right].
\]

With group presence probabilities \(p_{hc}\),

\[
U_{ic}
=
M_{ic}\int_0^1
\prod_{h\ne g}
(1-p_{hc}+p_{hc}t)\,dt.
\]

That is a coherent finite-sample utility model.

The notebook instead uses

\[
U_{ic}^{\mathrm{NB}}
=
\operatorname{softmax}_c
\left[
\log M_{ic}
-0.45g_N\log(18\hat\pi_c)
\right].
\]

`NB:1948–1978`

The final row normalization changes the relative importance of different rows in Hungarian assignment.

It preserves each row's argmax. It need not preserve the assignment maximizing expected macro recall.

Another distinction matters. If injectivity is a property of the hidden labels, it does not automatically follow that the optimal submitted predictions must themselves be injective. For expected per-row recall, unconstrained utility maximization can legitimately repeat a predicted class.

The notebook imposes additional injectivity assertions at `NB:2059–2065`.

The empirical scoreboard provides relevant evidence:

- M3 soft macro decoder: **68.90%**.
- M4 injective macro decoder: **68.63%**.

`K-CV:554–557,711–714`

I would retain both decision rules as competitors and select according to independently validated macro BA.

---

### A6.6 The 32-node quadrature is not universally exact

`src/ntl_ext/stage_k_novel_methods.py:2588–2625` describes exact Poisson-binomial integration using 32-node Gauss–Legendre quadrature.

A 32-node Gauss–Legendre rule integrates polynomials exactly through degree 63.

The product above has degree \(G-1\).

Consequently:

- With approximately 30 held-out prompt groups, the polynomial falls inside the exactness guarantee.
- With approximately 400 hidden prompt groups, the polynomial generally exceeds it.

The recorded numerical self-test error of \(2.78\times10^{-16}\) is credible for its synthetic test.

`K-Novel:39–44`

It does not establish the same accuracy at hidden-test scale.

Evaluate 32/64/128-node convergence against a count-distribution DP on representative 4,000-row layouts.

I expect very limited accuracy upside from this repair, given the empirical decoder deltas.

---

### A6.7 Sinkhorn and EM can overcorrect authentic class imbalance

The slack-Sinkhorn implementation defaults to an approximately uniform target count vector.

`src/ntl_ext/transductive_competition.py:484–501,637–673`

Under uneven sampling, the actual class count deviations can be genuine. Macro balanced accuracy does not require a uniform prediction histogram.

Also inspect the unfitted Saerens EM branch:

\[
Q_{\rm bal}
\propto
\frac{Q_{\rm post}}
{\hat\pi^{1+\mathrm{balance\_power}}}.
\]

`src/ntl_ext/transductive_competition.py:943–950`

The fitted branch uses only the `balance_power` exponent.

`src/ntl_ext/transductive_competition.py:952–955`

That extra inverse-prior factor requires its own justification.

Under standard label shift,

\[
P_t(c\mid x)
\propto
P_s(c\mid x)\frac{\pi_t(c)}{\pi_s(c)}.
\]

For population macro recall,

\[
\frac{P_t(c\mid x)}{\pi_t(c)}
\propto
\frac{P_s(c\mid x)}{\pi_s(c)}.
\]

The target prior cancels under ideal pointwise label shift. Repeated inverse-prior adjustments can therefore introduce bias.

The results support restraint.

| Uneven Lean4B decoder | BA | Delta vs micro Hungarian |
|---|---:|---:|
| Micro Hungarian | 69.083% | — |
| Heuristic inverse prior | 69.179% | +0.096 pp |
| Poisson-binomial only | 69.187% | +0.104 pp |
| BayesMacroCA | 68.972% | −0.111 pp |
| Full novel ensemble | 68.897% | −0.186 pp |

`K-Novel:811–812,840–841,927–928,956–957,985–986,1025–1077`

These are marginal adjustments. They do not support treating prevalence correction as the primary path to 90%.

---

## A7. Stage L hyperopt audit

The file name overstates the amount of optimization currently performed.

### Confirmed inactive or frozen mechanisms

| Mechanism | Actual behavior | Evidence |
|---|---|---|
| Inner cluster calibration | Disabled by default | `L-Opt:311–344` |
| Sparse degree optimizer | Aliased to dense optimizer | `L-Opt:689–704` |
| Sparse resimulation callback | Explicitly discarded | `L-Opt:689` |
| Length/temperature calibration | Arguments discarded and constants returned | `L-Opt:766–781` |
| Degree-dependent temperature grid | Disabled by default | `L-Opt:920–941` |
| Decoder hyperparameter search | Disabled by default | `L-Opt:1498–1517` |

The degree gating actually interpolates between singleton and dense classifiers with

\[
\rho_m=
\left(\frac{m-1}{11}\right)^\gamma,
\qquad 2\le m<12.
\]

`L-Opt:829–847`

That is a reasonable regularized heuristic. It is not a separately learned incomplete-set classifier.

Other findings:

- The temperature function documentation differs from its actual formula and clipping range. `L-Opt:867–895`.
- Source-attractor calibration receives `softmax(S_tr/0.55)` from fitted training logits instead of genuine cross-fitted permanent marginals. `L-Eval:1733–1752,2105–2132`.
- The diminishing-returns assignment routine limits class copies to six in common \(m>8\) cases despite claiming exact unconstrained optimization. An optimum assigning more than six rows to one class cannot be represented. `L-Opt:1356–1385`.
- The singleton Bayes branch is triggered using the average group size of the whole batch. An individual singleton in an otherwise dense batch receives a different policy. `L-Opt:1655–1663`.

I support the conservative intent of avoiding 38-prompt hyperparameter overfitting. I would move the optimization onto independent, full-scale Open Pool pseudo-test layouts.

---

## A8. Clustering and evaluation fidelity

### A8.1 Three different validation distributions

The Stage K evaluator implements a custom 82/38/30 prompt rotation.

`K-Eval:228–250`

The Markov and Stage L evaluators use the canonical group split implementation, with 81/38/31 prompts.

`src/ntl_ext/config_data.py:249–266`, `M-Eval:989–991`, `L-Eval:715–718`

Stage K uneven sampling uses lognormal class propensity dispersion 0.24.

`K-Dec:1131–1154`

Markov and novel-method evaluations use 0.28.

`M-Eval:227–248`, `scripts/evaluate_stage_k_novel_methods_rotated.py:183–200`

These choices are legitimate stress-test assumptions. They have not been established as the hidden evaluation sampling mechanism.

An \(m\sim U\{4,\dots,16\}\) evaluation with 30–31 prompts contains approximately 300–310 passages in expectation.

That is roughly one-thirteenth of the expected Kaggle batch.

It changes:

- TF-IDF statistics.
- Nearest-neighbor competition.
- False-merge density.
- Prevalence uncertainty.
- Effective Sinkhorn slack.
- Number of unrelated passages sharing common phrase templates.

### A8.2 The submission clusterer differs from the evaluated clusterer

`K-Dec:159–212` builds independently normalized unigram and bigram views with 80/20 weighting.

`NB:715–765` combines them in one `(1,2)` vectorizer.

The document-frequency thresholds also differ.

Furthermore, the notebook computes a local adaptive floor array, `floor_i`, at `NB:807–823`, but applies the constant `raw_edge_floor` at `NB:860`.

Its computed local threshold has no effect on that operation.

### A8.3 The low-cohesion safety gate appears effectively dormant

The notebook merges components using average affinity at least 0.11.

`NB:667,967–984,1013–1032`

The final injectivity threshold is 0.095.

`NB:1953–1955`

Because each accepted merge contributes cross-component mean affinity at least 0.11, the resulting non-singleton mean internal affinity is also at least that threshold, subject to numerical precision and the implemented accumulation.

The 0.095 escape threshold therefore cannot ordinarily identify questionable groups produced by this clusterer.

It needs calibration using actual merge errors or a different uncertainty statistic.

### A8.4 Parquet validation can silently pass after failure

Both evaluation drivers catch all Parquet roundtrip exceptions.

`K-Eval:1281–1289`, `L-Eval:1501–1509`

The scoreboard confirms:

```json
"kaggle_parquet_roundtrip_schema": "PASS_CSV_FALLBACK"
```

`K-CV:15`

A fallback CSV test cannot certify the actual Parquet submission path.

Additionally, `K-CV:46–48` records only **19/20** singleton zero-degradation passes.

### A8.5 Statistical uncertainty is understated

The Markov evaluation calculates

\[
SE=\frac{SD}{\sqrt{20}}
\]

and corresponding t-statistics.

`M-Eval:572–603`

The rotations reuse the same 150 prompts and substantially overlapping fitted models.

Treating the rotations as independent experimental units produces overly optimistic confidence statements.

Use paired prompt-block bootstrap, preserve all observations of the same prompt across rotations, and separately quantify layout sampling variation.

---

## A9. Markov ontology and path-FWL audit

### A9.1 The mathematical machinery is interesting, but its marginal contribution is negligible

| Method | Full | Uneven |
|---|---:|---:|
| 58-state baseline | 25.465% | 24.239% |
| Hodge thermodynamic path | 31.828% | 29.559% |
| + Path-FWL | 32.472% | 30.341% |
| + Soft-DTW | 32.552% | 30.376% |
| Word ontology | 39.382% | 36.267% |
| Three-agent fused Markov | **42.904%** | **39.206%** |

`K-Markov:55–230,376–551`

Those are substantial standalone improvements.

Their incremental contributions to VOX are:

| Addition | Full | Uneven |
|---|---:|---:|
| Markov suite to Lean4B | −0.036 pp | −0.067 pp |
| Markov suite to Full Council | −0.009 pp | +0.037 pp |

`K-Markov:1849–1867,1896–1914`

The uneven Full Council improvement consists of **three wins, sixteen ties and one loss**.

I would freeze this research direction for the competition unless a new experiment demonstrates conditional predictive information beyond existing neural features.

### A9.2 Composite Markov likelihood

The ontology classifier combines first-order, skip-two, and macro-conditioned higher-order transition likelihood ratios.

`WO:3110–3182,3315–3368`

The macro-conditioned component subtracts the first-order term, which is sensible.

The skip-two contribution still reuses overlapping observations.

The combined score is better understood as a composite discriminative likelihood:

\[
S_c
=
T^{-\alpha}
\left(
\ell_{1,c}
+w_s\ell_{\mathrm{skip},c}
+w_m\Delta\ell_{\mathrm{macro},c}
\right).
\]

It does not automatically correspond to a normalized generative sequence probability.

Further, the calibration forces the average training posterior toward uniformity.

`WO:3188–3209`

That deserves separate calibration under incomplete target groups.

### A9.3 Ontology inner-fold leakage risk

The label-dependent ontology correctly refits sub-automata inside prompt folds.

`WO:4383–4423`

However, the canonical coordinates use an alignment target generated by the outer model fitted on all training labels.

`WO:4401,4438–4447`

That makes the exported aligned OOF canonical representations potentially label-informed through their reference basis.

The direct held-out PLDA raw scores are computed separately, limiting the scope of this concern.

### A9.4 Physical interpretation of path features

The Hodge implementation correctly decomposes antisymmetric flux.

`Path:486–539`

The stated interpretation of entropy production warrants caution.

For an empirical sequence of length \(T\),

\[
J_{uv}
=
\frac{N_{uv}}{T-1}.
\]

Its divergence satisfies the identity

\[
\sum_v(J_{uv}-J_{vu})
=
\frac{\mathbf1[x_1=u]-\mathbf1[x_T=u]}{T-1}.
\]

Therefore, the gradient sector of a single contiguous passage is mathematically dominated by endpoints.

The entropy production estimator

\[
\hat\sigma
=
\sum_{u<v}(J_{uv}-J_{vu})
\log\frac{J_{uv}+\epsilon}{J_{vu}+\epsilon}
\]

uses \(\epsilon=10^{-9}\).

`Path:542–558,1120–1159`

On short sequences, numerous transitions occur once without a reverse occurrence. This creates large positive entropy-production values even for finite samples from reversible processes.

The statistic contains substantial finite-length and sparsity effects.

Finally, path-FWL computes a shrinkage mixture of a learned scaffold prediction and leave-one-out peer mean.

`Path:1191–1222`

That is a useful empirical-Bayes residual. It is not an exact FWL projection because the nuisance operator is neither an ordinary projection matrix nor generally idempotent.

---

# A10. Bidirectional encoders versus causal Qwen

## Verdict

**Your hypothesis is directionally reasonable, but the evidence currently available does not establish it.**

I would prioritize large bidirectional encoders for the discriminative branch while keeping a trained causal Qwen classifier as an active experimental competitor.

### What the measured evidence establishes

| Model | Validation result |
|---|---:|
| Stage G RoBERTa-large raw | 39.91% |
| Stage G RoBERTa-large PLDA | 42.98% |
| Stage G ModernBERT-base raw | 44.15% |
| Stage K ModernBERT-base | 54.24% |
| Stage K RoBERTa-base | 54.53% |
| Stage K combined reader | **57.60%** |
| Stage K domain-adapted reader | **58.04%** |
| Dual-band Qwen rsLoRA PLDA MoE | 55.85% |
| Frozen Qwen + dual-band fusion | 61.11% |

Sources:

- `results/vox_v2_final/stage_g_bidir_clade_summary.json:4–32`
- `K-Reader:153–167`
- `results/vox_v2_final/lora_270k_summary.json:142–166`

The Stage G report even contains a model tagged `deberta_v3_base` whose recorded repository is `answerdotai/ModernBERT-base`.

`stage_g_bidir_clade_summary.json:18–21`

These experiments differ in supervision, training scale, pooling, head architecture, hard-negative mining and calibration. They cannot isolate directionality.

## Where bidirectional encoders should help

1. **Local syntactic ambiguity.** Both preceding and following context can resolve function-word roles and punctuation.
2. **Distributed stylistic dependencies.** An opening can be interpreted relative to the conclusion.
3. **Short-passage evidence aggregation.** Every internal token can potentially participate in global classification.
4. **Full fine-tuning efficiency.** Several hundred million parameters are substantially more tractable to update than four billion.

## Where causal Qwen can still win

### Tokenization

A classifier sees a tokenizer-specific representation of text.

Its ability to preserve:

- Whitespace.
- Newlines.
- Markdown punctuation.
- Quotes and apostrophes.
- Unicode.
- Numbers.
- Code identifiers.

can matter more than attention direction.

The current Qwen role classifier itself simplifies several BPE conventions at `NB:1052–1091`.

### Pretraining exposure

A newer causal model may have richer representations of generated prose, contemporary stylistic conventions, code and instruction-following responses.

This remains a hypothesis requiring empirical testing. The inspected artifacts cannot establish the exact pretraining mixtures.

### Causal likelihood carries different information

A causal model can estimate

\[
-\log p_\theta(x_t\mid x_{<t}),
\]

providing local predictability, token rank, entropy and continuation preferences.

A bidirectional classifier does not directly reproduce this quantity.

### LoRA versus full fine-tuning

Comparing fully fine-tuned encoders to restricted-layer LoRA Qwen confounds attention direction with adaptation capacity.

The historical Qwen bands trained on 35,873 and 23,911 passages.

`lora_270k_summary.json:5–29`

The Stage K reader reports 270,528 visited passages.

`K-Reader:3–7`

The discrepancy alone prevents a clean architectural conclusion.

---

## A10.1 Controlled experiment that should settle the question

Use identical prompt partitions, natural-length distribution, training examples, loss functions, head capacity, augmentation, and evaluation layouts.

| Experiment | Backbone | Adaptation |
|---|---|---|
| E1 | ModernBERT-large | Full FT |
| E2 | RoBERTa-large | Full FT |
| E3 | DeBERTa-v3-large | Full FT |
| E4 | Best bidirectional encoder | Matched-rank LoRA |
| E5 | Qwen3-4B-Base | Matched-rank LoRA |
| E6 | Qwen3-4B-Base | Expanded-layer rsLoRA |
| E7 | Best encoder + Qwen causal features | Frozen causal observer |

For the clean architecture comparison, use a shared pooling design:

\[
z=
\operatorname{MLP}\left[
\bar h_{\rm early},
\bar h_{\rm mid},
\bar h_{\rm deep},
\bar h_{\rm opening},
\bar h_{\rm closing}
\right].
\]

Then

\[
s_c=\alpha
\frac{z^\top w_c}{\lVert z\rVert\lVert w_c\rVert}.
\]

Use the same crop policy and a common maximum **source-text span**, while logging tokenizer-specific truncation.

Add three representation controls:

- Raw text.
- Lexically masked text preserving byte-level formatting.
- Formatting-normalized text preserving lexical content.

Evaluate each using:

1. Independent passage BA.
2. Natural Q1 and Q2 BA.
3. Uneven structured BA.
4. Twin-pair conditional NLL.
5. Incremental ensemble gain.
6. Training CU and measured T4 inference cost.

The winner should be selected by **incremental out-of-prompt performance**, since a slightly weaker standalone backbone can be more valuable when its errors are complementary.

---

# Part B — Ranked breakthrough ideas

## B1. First quantify the 0.9000 problem

At the strongest recorded uneven result,

\[
A_0=0.70822.
\]

The required improvement is

\[
0.90-0.70822
=\boxed{0.19178}.
\]

This requires eliminating

\[
\frac{0.19178}{1-0.70822}
=\boxed{65.73\%}
\]

of the current macro error.

At approximately 4,000 balanced rows, that is roughly 767 additional correct predictions in equivalent micro-accuracy terms.

### B1.1 Where the errors actually reside

The practical Stage K M5 results are:

| Quartile | Full | Uneven | Degradation |
|---|---:|---:|---:|
| Q1 | 69.96% | **56.62%** | −13.34 pp |
| Q2 | 75.85% | **66.69%** | −9.16 pp |
| Q3 | 76.51% | 70.79% | −5.72 pp |
| Q4 | 85.36% | 77.19% | −8.17 pp |

`K-CV:843–854,874–885`

The single-passage reader reports:

| Quartile | Accuracy |
|---|---:|
| Q1 | 42.69% |
| Q2 | 52.63% |
| Q3 | 64.91% |
| Q4 | 70.18% |

`K-Reader:158–163`

One important caveat: the reader's quartiles use ordinary accuracy, while the grouped evaluation uses balanced accuracy.

`K-Train:2560–2566`, `K-Eval:540–552`

These figures establish a real short-text weakness, but their difference is not an exact measure of the value of group information.

---

## B2. Ranked method #1 — Train substantially stronger natural short-passage readers

**Expected impact: Highest.**

### The problem with current cropping

Stage K takes random 36–65-word crops, retaining the opening 70% of the time.

`K-Train:180–205`

Stage L jointly crops siblings to 36–105 words with the same opening preference.

`L-Train:647–680`

Both use whitespace splitting and reconstruction:

```python
" ".join(ws[...])
```

This destroys exactly the information the competition may reward:

- Original newline density.
- Paragraph boundaries.
- Bullet indentation.
- Consecutive spaces.
- Code formatting.
- Markdown structure.

It also makes artificial short crops systematically different from naturally short completed responses.

### Proposed training distribution

Construct four separately identified sources:

1. Naturally short complete outputs.
2. Original-byte prefix crops.
3. Original-byte interior crops.
4. Complete short synthetic views ending at natural sentence boundaries.

Preserve raw character offsets. Retain delimiters and whitespace.

Estimate the density ratio

\[
w(x)=
\frac{p_{\mathrm{competition}}(b(x))}
{p_{\mathrm{pool}}(b(x))},
\]

where \(b(x)\) includes length, paragraph count, ending punctuation, code fraction, list indicators and format features.

Use cross-fitted domain discrimination to estimate these weights, with clipping and effective-sample-size monitoring.

### Loss

\[
\mathcal L=
\mathcal L_{\rm CE}
+\lambda_s\mathcal L_{\rm swap}
+\lambda_c\mathcal L_{\rm contrast}
+\lambda_d\mathcal L_{\rm distill}.
\]

The existing Stage K loss already includes CE, swap, and supervised contrastive losses.

`K-Train:1371–1437`

The fundamental upgrade is the training distribution and distillation teacher.

For a complete answer \(x\) and its short view \(x'\),

\[
\mathcal L_{\rm distill}
=
T^2D_{\rm KL}
\left(
p_{\rm teacher}^{(T)}(\cdot\mid x)
\parallel
p_{\rm student}^{(T)}(\cdot\mid x')
\right).
\]

Weight the distillation term by teacher correctness and confidence.

Include a control using a teacher seeing only \(x'\), because the full answer can contain non-recoverable information.

### Why this ranks first

The current reader ensemble averages 57.60% on validation and 42.69% on Q1. There is considerable room for genuine new evidence.

A sustained 8-point improvement across half the passages would approximately translate to four points overall under balanced quartile contributions.

That is materially larger than the measured return from repeated decoder modifications.

---

## B3. Ranked method #2 — Exact subset-dependent prompt marginalization

**This is my strongest mathematical recommendation.**

The present decoder evaluates permutations of an incomplete group using additive row logits. Upgrade it to score both the assignment and the implied subset of authors.

### B3.1 Generative model

Take low-dimensional, independently extracted voice embeddings:

\[
z_i=\mu_{y_i}+u_g+\epsilon_i,
\]

with

\[
u_g\sim\mathcal N(0,\Sigma_P),
\qquad
\epsilon_i\sim\mathcal N(0,\Sigma_E).
\]

Start with shared covariance and a 16–32 dimensional discriminative subspace.

Let

\[
R=\Sigma_E^{-1},
\qquad
A_m=\Sigma_P^{-1}+mR.
\]

For a candidate assignment \(y\),

\[
r_i=z_i-\mu_{y_i}.
\]

Integrating out the unknown common prompt vector gives

\[
\log p(Z\mid y)
=
-\frac12\sum_i r_i^\top Rr_i
+\frac12
\left(\sum_iRr_i\right)^\top
A_m^{-1}
\left(\sum_iRr_i\right)
+\mathrm{const}.
\]

Because the assignment is injective, every selected class is used once.

Therefore

\[
\sum_iRr_i
=
R\left(
\sum_i z_i-
\sum_{c\in S}\mu_c
\right).
\]

**The second likelihood term depends only on the selected author subset \(S\).**

That is the key opportunity.

### B3.2 Add a terminal potential to the existing permanent DP

Define unary evidence

\[
s_{ic}
=
z_i^\top R\mu_c
-\frac12\mu_c^\top R\mu_c.
\]

Define

\[
B_m=RA_m^{-1}R,
\quad
v_S=\sum_{c\in S}\mu_c,
\quad
z_\Sigma=\sum_i z_i.
\]

The additional subset potential is

\[
\Phi_g(S)
=
\frac12(z_\Sigma-v_S)^\top
B_m(z_\Sigma-v_S)
+\log p(S\mid m).
\]

The exact partition function becomes

\[
Z_g=
\sum_{\substack{S\subseteq[18]\\ |S|=m}}
e^{\Phi_g(S)}
\operatorname{perm}
\left(e^{s_{i,c}}\right)_{c\in S}.
\]

The current subset permanent computes most of the necessary quantities.

Retain the existing forward recurrence

\[
F_r(S)=
\sum_{c\in S}
e^{s_{rc}}F_{r-1}(S\setminus c).
\]

Replace its terminal backward initialization

\[
B_m(S)=1
\]

with

\[
B_m(S)=
\exp\left(\Phi_g(S)-\max_T\Phi_g(T)\right).
\]

Continue normal backward marginalization.

The current notebook initializes the backward table to ones at `NB:1639–1640`.

### Why it is unusually attractive

- It directly models the incomplete-prompt nuisance.
- It avoids iterative hard pseudo-label feedback.
- It retains exact marginalization under the specified shared-covariance model.
- It requires no additional GPU inference.
- At \(m=18\), there is only one subset. The extra potential becomes constant and cannot change the assignment distribution.

Precompute \(v_S\) for all \(2^{18}=262,144\) subsets.

At rank 18, an FP32 subset-vector table occupies approximately 18 MiB.

### Safeguards

Fit

\[
S_{\rm total}
=
S_{\rm current}
+\eta\,
\left(
S_{\rm Gaussian}
-
S_{\rm Gaussian,baseline}
\right)
\]

or learn a constrained residual coupling, avoiding double-counting evidence already present in current logits.

Shrink covariance estimates and cap the subset contribution.

Test \(\eta=0\) as the exact control.

Where covariance depends on class or individual passage length, the simple subset-only factorization generally no longer holds. Start with group-level length regimes.

**Forecast:** +0.5 to +3.0 pp uneven, approximately zero direct full-group gain when isolated.

---

## B4. Posterior-debiased EM-Subset-FWL

### Verdict

**Promising, but the exact integrated model above should be the first experiment.**

EM is attractive when the desired feature model is too complex to admit exact integration. Its principal risk is confident self-reinforcement.

### B4.1 Update equations

Given provisional assignment marginals \(M_{ic}^{(t)}\), compute expected voice:

\[
v_i^{(t)}
=
\sum_c M_{ic}^{(t)}\mu_c.
\]

Allow length-dependent measurement covariance \(R_i^{-1}\).

The Gaussian posterior mean of the prompt effect is

\[
\hat u_g^{(t)}
=
\left(
\Sigma_P^{-1}+\sum_iR_i
\right)^{-1}
\sum_iR_i(z_i-v_i^{(t)}).
\]

Use leave-one-out correction for scoring passage \(i\):

\[
\hat u_{g,-i}^{(t)}
=
\left(
\Sigma_P^{-1}+\sum_{j\ne i}R_j
\right)^{-1}
\sum_{j\ne i}R_j(z_j-v_j^{(t)}).
\]

Then update

\[
s_{ic}^{(t+1)}
=
-\frac12
(z_i-\hat u_{g,-i}^{(t)}-\mu_c)^\top
R_i
(z_i-\hat u_{g,-i}^{(t)}-\mu_c).
\]

Finally,

\[
M^{(t+1)}
=
(1-\rho)M^{(t)}
+
\rho\,\operatorname{PermMarginals}
\left(S^{(t+1)}/\tau\right).
\]

### B4.2 Safeguards

- Initialize from independent pointwise evidence.
- Freeze \(\mu_c\), \(\Sigma_P\), and measurement covariance during inference.
- Use at most two or three updates initially.
- Tune damping on independent incomplete layouts.
- Disable corrections for low-confidence clusters.
- Reject prompt shifts exceeding a training-derived Mahalanobis threshold.
- Preserve the original prediction when updates become unstable.

The leave-one-out, damped procedure is an approximate fixed-point method. Standard EM monotonicity does not automatically apply.

### Main failure mode

Suppose the initial posterior incorrectly favors GLM over Fable. The estimated prompt nuisance absorbs part of the true Fable offset. The next iteration then finds that GLM fits better.

The initial error becomes stable.

This is exactly why the integrated subset likelihood is preferable as an initial implementation.

---

## B5. Ranked method #3 — A genuine incomplete-set transformer

The project already has a SetVoice architecture.

`scripts/colab_stage_h2_setvoice_255k.py:102–185`

It also already performs random thinning with probability 0.30.

`colab_stage_h2_setvoice_255k.py:363–386`

Simply training another set-attention model would be incremental.

The needed upgrade is a model that explicitly learns **author presence, row-to-author compatibility, and robustness to imperfect peer sets**.

### Architecture

Let \(h_i\) be independently extracted neural embeddings.

Use an equivariant encoder

\[
H_g=
\operatorname{SetAttention}
\left(
\{h_i,\ell_i,\mathrm{format}_i\}_{i\in G}
\right).
\]

Introduce 18 learned author queries \(q_c\).

\[
a_c=
\operatorname{Attention}
(q_c,H_g,H_g).
\]

Define author-presence evidence

\[
b_c=f_\theta(q_c,a_c,\bar h_g,m),
\]

and compatibility logits

\[
s_{ic}
=
h_i^\top Wq_c+
g_\theta(h_i,a_c,h_i-a_c).
\]

Then model

\[
p(y\mid H_g)
\propto
\exp\left\{
\sum_i s_{i,y_i}
+
\sum_{c\in S(y)}b_c
\right\}
\mathbf1[y\in\mathcal I_m].
\]

The presence term can be folded into the unary logits for the simple additive variant.

### Training objective

\[
\mathcal L_{\rm set}
=
-\sum_i s_{i,y_i}
-\sum_{c\in S^\star}b_c
+\log Z_g
+\lambda_p\mathcal L_{\rm presence}
+\lambda_u\mathcal L_{\rm unary}.
\]

Here,

\[
\mathcal L_{\rm presence}
=
-\sum_c
\left[
t_c\log p_c+
(1-t_c)\log(1-p_c)
\right].
\]

For an exact structured model,

\[
\frac{\partial\log Z_g}{\partial s_{ic}}
=M_{ic}.
\]

This enables direct training against the same inference model.

### Important identifiability constraint

Presence biases and compatibility logits are interchangeable under

\[
s_{ic}\leftarrow s_{ic}+d_c,\qquad
b_c\leftarrow b_c-d_c.
\]

Constrain the compatibility correction to have zero classwise group mean, and let the presence head own the shared class offset.

### Sampling curriculum

Train on four layout families:

- Uniform incomplete subsets.
- Class-skewed subsets.
- Hard missing-twin subsets.
- Corrupted clusters with accidental merges and splits.

Do not provide true degree or information about excluded authors beyond the observed input.

### Avoid repeating the SetVoice double-counting problem

`LOG:140–153` reports a −3.95 pp degradation from incorporating contextual SetVoice logits before another permanent.

This is an empirical result rather than a general impossibility theorem.

A jointly trained structured model can legitimately produce contextual assignment potentials followed by a permanent.

Use one of these internally coherent interfaces:

1. Learn potentials and apply a single structured posterior.
2. Learn final marginals and combine them with another council using a common group-level mixture.

**Forecast:** +0.5 to +2.5 pp full and +1.0 to +4.0 pp uneven.

---

## B6. Ranked method #4 — Distillation-twin specialists that model absent rivals

### B6.1 The actual twin bottleneck

The Full Council + Markov benchmark produces:

| Pair | Same-prompt swap accuracy |
|---|---:|
| Fable-5 ↔ GLM-5.3 | 68.29% |
| Fable-5 ↔ GLM-5.3-Flash | 75.61% |
| GLM-5.3 ↔ GLM-5.3-Flash | **58.06%** |
| Luna ↔ Sol | 90.97% |
| Gemini 3.7 ↔ 3.8 | 82.74% |
| Fable-5 ↔ Kimi-K3 | 91.71% |

`K-Markov:2194–2226`

These are conditional swap diagnostics calculated using the true same-prompt pair.

`M-Eval:546–569,1719–1725`

They are not end-to-end multiclass recall.

The corresponding eight-class uneven recall is only **54.49%**.

`K-Markov:2243–2254`

The Fable/GLM triangle alone obtains 35.701% recall under the Lean4B heuristic prior method.

`K-Novel:57–72`

### B6.2 Why pair specialists lose power under incomplete sampling

Under independent uniform subset sampling conditional on \(m\),

\[
P(a,b\in S\mid m)
=
\frac{m(m-1)}{18\cdot17}.
\]

For uniformly sampled \(m=4,\dots,16\),

\[
\mathbb E[m]=10,\qquad
\mathbb E[m(m-1)]=104.
\]

Therefore,

\[
P(a,b\in S)=\frac{104}{306}\approx34.0\%.
\]

Conditional on observing author \(a\),

\[
P(b\in S\mid a\in S)\approx61.2\%.
\]

Approximately 39% of observations of one twin would have no corresponding rival under this illustrative sampling model.

A pair-only architecture leaves substantial information unaddressed.

### Proposed three-head specialist

Train each difficult family using:

1. An independent unary discrimination head.
2. An antisymmetric same-prompt cross-encoder head.
3. A family-member presence head.

For twin pair \(a,b\),

\[
r_i^{ab}
=
\log\frac{p_\theta(a\mid x_i)}
{p_\theta(b\mid x_i)}.
\]

For two passages,

\[
d_{ij}^{ab}
=
\frac12
\left[
f_\theta(x_i,x_j,a,b)
-
f_\theta(x_j,x_i,a,b)
\right].
\]

Train the pair head to predict the residual beyond existing evidence:

\[
\mathcal L_{\rm pair}
=
\log\left(
1+
\exp[-t_{ij}(r_i^{ab}-r_j^{ab}+d_{ij}^{ab})]
\right).
\]

Here \(t_{ij}\) identifies the correct ordering.

This discourages the specialist from relearning a redundant unary decision boundary.

### Family-specific signals

| Family | Highest-priority experimental signals |
|---|---|
| Fable ↔ GLM ↔ Flash | Lexical-choice residuals conditioned on semantic context, punctuation transitions, connective selection, alternation between explanation and prescription |
| Luna ↔ Sol | Clause termination, hedge placement, sentence compression, formatting transitions, relative opening/closing structure |
| Gemini 3.7 ↔ 3.8 | Multi-layer residual geometry, role-conditioned attention, paragraph rhythm, local lexical alternatives and punctuation handling |

These are proposed signals, not established behavioral facts about the authors.

### Correct the current ambiguity gate

The notebook estimates conditional orientation from products of single-row marginals.

`NB:1821–1827,1884–1892`

\[
\hat p=
\frac{M_{ia}M_{jb}}
{M_{ia}M_{jb}+M_{ib}M_{ja}}.
\]

For a two-class assignment with orientation probability \(p\), this becomes

\[
\hat p=\frac{p^2}{p^2+(1-p)^2}.
\]

If \(p=0.8\),

\[
\hat p\approx0.9412.
\]

This incorrectly sharpens uncertainty.

Under the additive assignment model, conditional on the two rows receiving classes \(a,b\), the correct orientation is

\[
p=
\sigma\left(
\frac{s_{ia}+s_{jb}-s_{ib}-s_{ja}}{\tau}
\right).
\]

Use the true orientation probability together with the posterior probability that both authors occupy those two rows.

### Macro-safe specialist injection

Run specialist corrections only when the estimated conditional expected benefit exceeds a threshold learned from held-out predictions.

Require reporting:

- Net corrected versus broken rows.
- Changes in every affected class recall.
- Family-present and family-absent layouts.
- Short and long subgroup performance.
- Overall macro BA after integration.

The existing Hodge additive update preserves row and column totals.

`NB:1674–1705`

That makes it useful for swaps, but it also means it cannot change the estimated probability of class presence. A separate presence head is necessary for missing-author errors.

---

## B7. Ranked method #5 — Conditional causal surprisal as a stylistic residual

The current system already has cross-perplexity features and QKᵀ research.

The upgrade I would prioritize is **token-level conditional residual modeling**, particularly on Q1.

For observer model \(k\),

\[
\ell_{it}^{(k)}
=
-\log p_k(x_{it}\mid x_{i,<t}).
\]

Construct

\[
r_{it}^{(k)}
=
\ell_{it}^{(k)}
-
f_k(
\mathrm{role}_{it},
\mathrm{position}_{it},
\mathrm{frequency}_{it},
\mathrm{length}_i,
\mathrm{format}_i
).
\]

Train the nuisance regression on independent Open Pool folds.

Extract:

- Residual surprisal by syntactic role.
- Actual-token log-rank.
- Distribution entropy.
- Actual-token margin to the best alternative.
- Residual changes surrounding punctuation.
- Opening versus closing differences.
- Cross-observer residual disagreement.

For two observers,

\[
d_{it}^{(a,b)}
=
r_{it}^{(a)}-r_{it}^{(b)}.
\]

Align their measurements by character offsets or byte spans. Token-index alignment across different vocabularies is generally invalid.

### Inference strategy

The notebook already loads Qwen but removes its LM head.

`NB:1169–1173`

Retaining an appropriate causal scoring path would allow the model to supply discriminative embeddings and surprisal features sequentially.

Avoid allocating full \(B\times T\times V\) logits. Process vocabulary and token positions in chunks, accumulating the true-token logit and log-sum-exp.

The reward is potentially higher than another handcrafted ontology extension because this representation contains evidence that can be complementary to bidirectional classification.

**Forecast:** +0.3–1.5 pp full, +0.5–2.0 pp uneven.

---

## B8. Ranked method #6 — Conservative unsupervised test-time PLDA adaptation

### Verdict

I would investigate this only after fixing the preceding problems.

The approximately 4,000 unlabeled passages provide enough information to estimate a few shared domain parameters. They provide limited reliable supervision for independently adapting 18 author distributions.

### Fundamental identifiability problem

Suppose

\[
z_i=\mu_{y_i}+u_{g(i)}+B\delta+\epsilon_i.
\]

The observed global mean is

\[
\bar z
=
\sum_c \pi_c\mu_c+B\delta+\bar u.
\]

Changes in author prevalence, prompt composition and domain shift can produce similar observed differences.

An unconstrained EM algorithm can explain GLM prevalence by moving Fable's centroid, or vice versa.

### Proposed limited adaptation

Learn a low-rank nuisance basis \(B\) from source-domain shifts measured across Open Pool subsets.

Keep the author centroids frozen.

Estimate a shared domain offset:

\[
\delta^{(t+1)}
=
\left(
\lambda I+\sum_i B^\top R_iB
\right)^{-1}
\sum_i B^\top R_i
\left(
z_i-\sum_cM_{ic}^{(t)}\mu_c-\hat u_{g(i)}
\right).
\]

Apply damped updates and use a domain-shift prior derived from held-out source partitions.

For selection prevalence, model author inclusion with

\[
p_\theta(S\mid m)
=
\frac{\exp\left(\sum_{c\in S}\theta_c\right)}
{e_m(e^{\theta_1},\ldots,e^{\theta_{18}})},
\]

where \(e_m\) denotes the elementary symmetric polynomial.

Update \(\theta\) by maximizing

\[
\sum_{g,c}q_{gc}\theta_c
-
\sum_g\log e_{m_g}(e^\theta)
-\frac{\lambda_\theta}{2}\|\theta\|^2,
\]

with

\[
q_{gc}=\sum_{i\in g}M_{ic}.
\]

Impose

\[
\sum_c\theta_c=0.
\]

This explicitly respects incomplete, without-replacement author selection under the proposed subset model. The existing weighted sequential sampler does not necessarily induce this precise distribution, so evaluate misspecification carefully.

### Stability requirements

- Freeze author identities and class means.
- Estimate only a low-dimensional shared shift.
- Shrink twin-specific inclusion effects toward family effects.
- Cross-fit adaptation across inferred prompt groups.
- Stop after a small fixed number of iterations.
- Require improved held-out predictive likelihood on independently simulated shifts.
- Keep a frozen no-adaptation fallback.

I would reject any adaptation approach whose primary success criterion is lower entropy or a more uniform predicted class histogram.

---

# B9. High-value diagnostic experiments before spending 2,482 CUs

These experiments determine whether the remaining obstacle is feature discrimination, missing-author identification, or clustering.

## B9.1 Oracle decomposition

Run the same fixed model under four information conditions.

| Evaluation | Available information | Purpose |
|---|---|---|
| A | Independent passages | Unary discrimination |
| B | Blind inferred clusters | Actual competition proxy |
| C | True prompt membership | Clustering regret |
| D | True prompt membership and true present-author subset | Subset-identification regret |

Define

\[
\Delta_{\rm cluster}=A_C-A_B,
\]

\[
\Delta_{\rm subset}=A_D-A_C.
\]

The residual

\[
1-A_D
\]

measures remaining assignment errors for this model even with privileged information.

These are model-specific diagnostics, not information-theoretic upper bounds.

Also measure true-label top-\(k\) candidate coverage for \(k=2,3,5\).

If the true class rarely survives an initial candidate filter, no expensive clade mechanism downstream can repair that decision.

## B9.2 Realistic 4,000-row pseudo-tests

Use independently held-out Open Pool prompts to construct:

- Approximately 400 prompts per evaluation batch.
- Uniform and skewed incomplete subsets.
- Length-conditioned missingness.
- Entire absent-family cases.
- Difficult same-topic prompts.
- Duplicate and near-duplicate distractors.
- Singleton and low-degree tails.

The held-out prompts must be excluded from every upstream model supplying predictions for that experiment.

Use these pseudo-tests for hyperparameter selection. Keep competition prompts for transfer assessment.

## B9.3 Deployment-equivalence acceptance tests

Before accepting any new model:

| Invariant | Acceptance criterion |
|---|---|
| Unavailable-peer independence | Excluded rows cannot change observed predictions |
| Row permutation | Reordered predictions identical after undoing permutation |
| Checkpoint reload | Reconstructed logits agree within chosen precision tolerance |
| Class mapping | All labels and pair indices match explicitly |
| Full-cluster marginal sums | Rows and columns sum to one within tolerance |
| Incomplete marginal sums | Row sums one, column sums at most one |
| Artifact availability | Every required stream loaded and finite |
| Parquet | Actual successful serialization and readback |
| Offline execution | Fresh kernel without online dependencies |
| Resources | Measured peak VRAM under 12 GB and total runtime under nine hours |

---

# B10. Prioritized compute roadmap

The following are **forecasts**, not measured performance claims. The CU allocations are proposed spending limits because there is no verified CU-per-hour billing history in the inspected artifacts.

Expected gains are relative to a corrected, deployment-equivalent baseline. They overlap and should not be added mechanically.

| Rank | Experiment | Full Δ pp | Uneven Δ pp | Risk | CU allocation | Estimated extra T4 inference | VRAM strategy |
|---:|---|---:|---:|---|---:|---|---|
| 0 | Validation and deployment parity | Unknown | Unknown | Critical prerequisite | 80 | Establish baseline | Sequential |
| 1 | Controlled large-reader sweep and natural Q1/Q2 training | +1.5–4.5 | +2.0–6.0 | Medium | 650 | 3–20 min | One encoder at a time |
| 2 | Exact Gaussian subset marginalization | ~0 | +0.5–3.0 | Medium | 60 | 1–10 min CPU | Zero additional GPU |
| 3 | Structured missing-author Set Transformer | +0.5–2.5 | +1.0–4.0 | Medium-high | 350 | 1–10 min | Small head on cached embeddings |
| 4 | Residual unary and cross-passage twin specialists | +0.5–2.5 | +0.5–3.0 | Medium-high | 430 | 5–60 min | Sequential cross-encoders |
| 5 | Role-conditioned causal surprisal and routing | +0.3–1.5 | +0.5–2.0 | Medium-high | 300 | 20–120 min | Reuse Qwen, chunked scoring |
| 6 | Posterior-debiased EM-FWL | −0.3–0.5 | −0.5–1.5 | High | 60 | 1–15 min CPU | Zero additional GPU |
| 7 | Restricted unsupervised PLDA adaptation | −0.5–0.5 | −1.0–1.5 | High | 70 | 1–10 min CPU | Zero additional GPU |
| 8 | Clustering uncertainty and robust decoder calibration | 0–0.5 | 0–1.0 | Low-medium | 80 | 1–15 min CPU | Zero additional GPU |
| Reserve | Repeated winning seeds, reload verification, full offline rehearsals | — | — | Essential | 402 | Measure actual total | Enforce hard cap |
| | **Total** | | | | **2,482** | | |

The time estimates assume successful implementations and sequential model loading. They are deliberately broad because actual end-to-end timing is unavailable.

### Spending gates

**Gate 1 — 80 CUs**

Establish genuinely blind, deployment-equivalent performance. Resolve all P0 issues.

**Gate 2 — 710 additional CUs**

Run the controlled reader competition and exact subset decoder.

Determine:

- Whether bidirectional encoders actually beat causal Qwen.
- Whether short-passage accuracy improves materially.
- Whether true-subset oracle evaluation exposes substantial recoverable performance.

**Gate 3 — 780 additional CUs**

Commit to structured set training and twin specialists only after demonstrating complementary residual signal.

**Gate 4 — Remaining 912 CUs**

Spend on causal residuals, restricted adaptation, clustering refinement, repeated winning seeds and deployment verification.

---

# B11. Is 0.9000 realistically attainable?

## B11.1 The twin-class arithmetic

The six primary pairs involve eight distinct authors.

`Path:104–111`

The benchmark computes performance over the union of those classes.

`M-Eval:935,1700–1716`

Let \(A_8\) represent recall averaged over these eight classes, and \(A_{10}\) the remaining ten.

From the strongest recorded uneven result:

\[
A_8=54.49\%,\qquad A=70.822\%.
\]

Therefore, approximately,

\[
A_{10}
=
\frac{18(70.822)-8(54.49)}{10}
=
83.89\%.
\]

The following are derived scenarios.

| Eight difficult classes | Other ten | Overall macro BA |
|---:|---:|---:|
| 54.49% | 83.89% | 70.82% |
| 65% | 86% | 76.67% |
| 75% | 88% | 82.22% |
| 80% | 90% | 85.56% |
| 82% | 91% | 87.00% |
| 85% | 94% | **90.00%** |
| 90% | 90% | **90.00%** |
| 97.64% | 83.89% | **90.00%** |

Even perfect performance on the eight difficult classes with the remaining ten unchanged would yield approximately 91.05%.

Thus, 90% requires dramatic improvements across essentially the entire class set.

---

## B11.2 The information-theoretic limitation

For an isolated equal-prior binary classification problem, the Bayes-optimal accuracy is

\[
A^\star=\frac12\left(1+\operatorname{TV}(P_a,P_b)\right).
\]

If two authors generate nearly identical answer distributions conditional on a prompt, the Bayes error can remain large even with unlimited labeled training data.

An illustrative limiting case is three completely indistinguishable classes with equal priors. Even with all other 15 classes classified perfectly, the maximum macro accuracy would be

\[
\frac{15+3(1/3)}{18}
=
88.89\%.
\]

The actual Fable/GLM cluster is demonstrably distinguishable to some extent. Existing swap scores exceed chance in several settings.

However, observed classifier accuracy cannot establish Bayes-optimal accuracy. The available evidence is insufficient to claim a mathematically verified ceiling.

### My realistic planning ranges

These are judgment-based forecasts after the proposed repairs and research, conditional on recovering a comparable clean baseline.

| Scenario | Full clusters | Uneven clusters |
|---|---:|---:|
| Incremental engineering | 0.79–0.83 | 0.70–0.75 |
| Strong successful reader and decoder upgrades | 0.83–0.88 | **0.75–0.81** |
| Multiple genuinely complementary breakthroughs | 0.87–0.92 | **0.81–0.86** |
| Exceptional new attribution evidence | 0.90+ | 0.86–0.90+ |

These are neither confidence intervals nor mathematical ceilings.

**I would currently treat 0.9000 uneven as a low-probability stretch objective.** Reaching it likely requires discovering substantially more informative attribution evidence or exploiting a valid, previously unmodeled property of the competition's generation and sampling process.

---

# Final recommendation

If I were directing VOX-V3, I would make the following decisions immediately.

1. **Invalidate the current claim of Kaggle-exact uneven validation** until all contextual features are recomputed after subsampling.
2. **Build a single source of truth for training, export and submission inference.** Require checkpoint roundtrip equivalence before authorizing another full-scale training run.
3. **Implement the exact subset-dependent Gaussian terminal potential.** It is the cleanest mathematical upgrade to the current \(2^{18}\) decoder.
4. **Spend the largest training allocation on natural short-response discrimination**, including a controlled comparison of bidirectional encoders and Qwen.
5. **Train the set model to predict missing authors explicitly.**
6. **Target Fable/GLM/Flash through both unary and pairwise residual experts.**
7. **Freeze further standalone Markov and elaborate macro-calibration research** until the existing stronger opportunities have been evaluated.

The clearest strategic mistake would be spending the remaining 2,482 CUs optimizing another sophisticated posterior correction on top of an evaluation pipeline that has access to unavailable peer information and cannot be reproduced by its submission notebook.

The highest-value objective for the next experimental cycle is a **reproducible, genuinely blind 0.7800 uneven score**. Achieving that would provide meaningful evidence that the system is moving toward the 0.9000 target.