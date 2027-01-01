# Stage M — Oracle regret waterfall

Twenty prompt-disjoint rotations. Scores are mean fold balanced accuracy unless explicitly marked otherwise.

**Target 90.00%.** Oracle results use held-out labels only for diagnosis. They are ineligible as deployment estimates.

Phase 2 artifact present | **False**

Reference parity | **Matches historical rounding**

## Clean baselines

| Model | Layout | Replay BA | Historical BA | Gap (pp) | Errors to remove |
| --- | --- | --- | --- | --- | --- |
| M3 | m=18 | 80.10% | 80.10% | 9.90 | 49.76% |
| M3 | Uneven | 71.92% | 71.92% | 18.08 | 64.38% |
| M3 | m=1 | 61.29% | 61.29% | 28.71 | 74.17% |
| M4 | m=18 | 79.71% | 79.71% | 10.29 | 50.71% |
| M4 | Uneven | 71.94% | 71.94% | 18.06 | 64.37% |
| M4 | m=1 | 61.29% | 61.29% | 28.71 | 74.17% |
| M5 | m=18 | 78.01% | 78.01% | 11.99 | 54.53% |
| M5 | Uneven | 70.09% | 70.09% | 19.91 | 66.57% |
| M5 | m=1 | 61.17% | 61.17% | 28.83 | 74.25% |

The historical 80.10% full score is M3. The historical 71.94% Uneven score is M4. The pilot is independently audited as a reader.

## 1. Blind SNN clustering

| Model | Layout | ARI | Blind | True groups | Net pp | Fixed pp | Broken pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | m=18 | 0.99668 | 80.10% | 80.28% | +0.18 | 0.25 | 0.07 |
| M3 | Uneven | 0.99387 | 71.92% | 72.01% | +0.09 | 0.24 | 0.15 |
| M3 | m=1 | 0.95000 | 61.29% | 61.43% | +0.14 | 0.14 | 0.00 |
| M4 | m=18 | 0.99668 | 79.71% | 79.88% | +0.17 | 0.24 | 0.07 |
| M4 | Uneven | 0.99387 | 71.94% | 72.06% | +0.13 | 0.24 | 0.11 |
| M4 | m=1 | 0.95000 | 61.29% | 61.43% | +0.14 | 0.14 | 0.00 |
| M5 | m=18 | 0.99668 | 78.01% | 78.25% | +0.24 | 0.35 | 0.11 |
| M5 | Uneven | 0.99387 | 70.09% | 70.18% | +0.09 | 0.27 | 0.18 |
| M5 | m=1 | 0.95000 | 61.17% | 61.31% | +0.14 | 0.14 | 0.00 |

The true-group branch recomputes group-dependent features using only the visible rows. Cohesion remains text-derived.

## 2. Incomplete-subset uncertainty

| Model | Unknown S | Known S | Matched Δ pp | Refined known S | Refined Δ pp |
| --- | --- | --- | --- | --- | --- |
| M3 | 71.78% | 87.50% | +15.72 | 87.33% | +15.32 |
| M4 | 71.88% | 87.10% | +15.22 | 87.29% | +15.23 |
| M5 | 69.69% | 85.68% | +15.99 | 85.81% | +15.63 |

The matched comparison uses the same first-pass unary matrix and Hungarian decision rule. Conditioning on the exact active set makes the B3 subset potential constant.

## 3. Pure twin-clade ambiguity

| Model | Layout | Triad recall | Fable/GLM/Kimi pp | Gemini pp | GPT pp | Combined ceiling |
| --- | --- | --- | --- | --- | --- | --- |
| M3 | m=18 | 46.22% | 8.94 | 2.28 | 2.13 | 93.45% |
| M3 | Uneven | 42.53% | 7.87 | 2.83 | 2.93 | 85.56% |
| M3 | m=1 | 35.83% | 6.44 | 3.50 | 4.28 | 75.50% |
| M4 | m=18 | 44.87% | 9.16 | 2.32 | 2.20 | 93.38% |
| M4 | Uneven | 42.11% | 7.98 | 2.78 | 3.08 | 85.79% |
| M4 | m=1 | 35.83% | 6.44 | 3.50 | 4.28 | 75.50% |
| M5 | m=18 | 42.39% | 9.54 | 2.49 | 2.48 | 92.52% |
| M5 | Uneven | 38.97% | 8.49 | 2.90 | 3.09 | 84.57% |
| M5 | m=1 | 35.00% | 6.57 | 3.50 | 4.56 | 75.80% |

Pure confusion requires both the prediction and truth to belong to the same requested clade. Cross-clade errors remain untouched.

## 4. Singleton calibration

| Model | Deployed | MAP | T only | Train OOF | Oracle T + prior | OOF Δ pp | Oracle Δ pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | 61.29% | 60.25% | 60.25% | 61.17% | 85.62% | -0.12 | +24.34 |
| M4 | 61.29% | 60.25% | 60.25% | 61.17% | 85.62% | -0.12 | +24.34 |
| M5 | 61.17% | 60.45% | 60.45% | 61.62% | 85.55% | +0.45 | +24.38 |

Positive scalar temperature preserves MAP rankings. Class offsets can change rankings. The oracle MILP optimizes empirical BA on the sampled singleton fold and is strictly diagnostic.

## 5. Cross-reader complementarity

| Layout | BERT | Qwen4B_dom | Reader_B_plus_18k | Markov_unary | Reader union | Union + M4 |
| --- | --- | --- | --- | --- | --- | --- |
| m=18 | 57.83% | 53.77% | 51.42% | 31.79% | 78.71% | 91.08% |
| Uneven | 57.03% | 54.03% | 51.53% | 31.44% | 78.61% | 86.52% |
| m=1 | 58.06% | 54.09% | 50.20% | 31.04% | 78.00% | 78.98% |

Reader scores are independent unary MAP predictions. The Markov reader uses the rotation-specific unary archive. The Qwen4B reader uses the reference fold-local Z640 adapter.

### m=18 residual error correlations

| Reader | BERT | Qwen4B_dom | Reader_B_plus_18k | Markov_unary |
| --- | --- | --- | --- | --- |
| BERT | 1.000 | 0.471 | 0.482 | 0.195 |
| Qwen4B_dom | 0.471 | 1.000 | 0.454 | 0.214 |
| Reader_B_plus_18k | 0.482 | 0.454 | 1.000 | 0.201 |
| Markov_unary | 0.195 | 0.214 | 0.201 | 1.000 |

### Uneven residual error correlations

| Reader | BERT | Qwen4B_dom | Reader_B_plus_18k | Markov_unary |
| --- | --- | --- | --- | --- |
| BERT | 1.000 | 0.478 | 0.493 | 0.188 |
| Qwen4B_dom | 0.478 | 1.000 | 0.454 | 0.205 |
| Reader_B_plus_18k | 0.493 | 0.454 | 1.000 | 0.194 |
| Markov_unary | 0.188 | 0.205 | 0.194 | 1.000 |

### m=1 residual error correlations

| Reader | BERT | Qwen4B_dom | Reader_B_plus_18k | Markov_unary |
| --- | --- | --- | --- | --- |
| BERT | 1.000 | 0.485 | 0.459 | 0.215 |
| Qwen4B_dom | 0.485 | 1.000 | 0.472 | 0.239 |
| Reader_B_plus_18k | 0.459 | 0.472 | 1.000 | 0.224 |
| Markov_unary | 0.215 | 0.239 | 0.224 | 1.000 |

## 6. Length-quartile waterfall

| Model | Layout | Q | BA | Errors | Raw share | Macro share | Error pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | m=18 | Q1 | 75.51% | 691 | 31.15% | 31.16% | 6.20 |
| M3 | m=18 | Q2 | 78.36% | 612 | 27.59% | 27.58% | 5.49 |
| M3 | m=18 | Q3 | 81.26% | 537 | 24.21% | 24.21% | 4.82 |
| M3 | m=18 | Q4 | 85.04% | 378 | 17.04% | 17.05% | 3.39 |
| M3 | Uneven | Q1 | 61.85% | 598 | 34.39% | 34.12% | 9.58 |
| M3 | Uneven | Q2 | 68.78% | 474 | 27.26% | 27.68% | 7.77 |
| M3 | Uneven | Q3 | 76.25% | 374 | 21.51% | 21.41% | 6.01 |
| M3 | Uneven | Q4 | 78.80% | 293 | 16.85% | 16.79% | 4.71 |
| M3 | m=1 | Q1 | 49.27% | 87 | 37.18% | 37.12% | 14.37 |
| M3 | m=1 | Q2 | 58.11% | 60 | 25.64% | 27.41% | 10.61 |
| M3 | m=1 | Q3 | 70.25% | 48 | 20.51% | 20.11% | 7.79 |
| M3 | m=1 | Q4 | 73.12% | 39 | 16.67% | 15.36% | 5.94 |
| M4 | m=18 | Q1 | 75.32% | 700 | 30.96% | 30.96% | 6.28 |
| M4 | m=18 | Q2 | 77.98% | 622 | 27.51% | 27.50% | 5.58 |
| M4 | m=18 | Q3 | 80.72% | 550 | 24.33% | 24.33% | 4.94 |
| M4 | m=18 | Q4 | 84.55% | 389 | 17.20% | 17.21% | 3.49 |
| M4 | Uneven | Q1 | 62.01% | 600 | 34.54% | 34.21% | 9.60 |
| M4 | Uneven | Q2 | 68.97% | 471 | 27.12% | 27.55% | 7.73 |
| M4 | Uneven | Q3 | 76.16% | 372 | 21.42% | 21.30% | 5.98 |
| M4 | Uneven | Q4 | 78.75% | 294 | 16.93% | 16.94% | 4.76 |
| M4 | m=1 | Q1 | 49.27% | 87 | 37.18% | 37.12% | 14.37 |
| M4 | m=1 | Q2 | 58.11% | 60 | 25.64% | 27.41% | 10.61 |
| M4 | m=1 | Q3 | 70.25% | 48 | 20.51% | 20.11% | 7.79 |
| M4 | m=1 | Q4 | 73.12% | 39 | 16.67% | 15.36% | 5.94 |
| M5 | m=18 | Q1 | 72.83% | 778 | 31.74% | 31.74% | 6.98 |
| M5 | m=18 | Q2 | 75.60% | 686 | 27.99% | 27.98% | 6.15 |
| M5 | m=18 | Q3 | 78.94% | 588 | 23.99% | 23.99% | 5.28 |
| M5 | m=18 | Q4 | 83.95% | 399 | 16.28% | 16.29% | 3.58 |
| M5 | Uneven | Q1 | 58.91% | 648 | 35.05% | 34.84% | 10.42 |
| M5 | Uneven | Q2 | 66.07% | 505 | 27.31% | 27.61% | 8.26 |
| M5 | Uneven | Q3 | 74.45% | 397 | 21.47% | 21.46% | 6.42 |
| M5 | Uneven | Q4 | 78.45% | 299 | 16.17% | 16.09% | 4.81 |
| M5 | m=1 | Q1 | 48.52% | 88 | 37.61% | 37.49% | 14.56 |
| M5 | m=1 | Q2 | 58.94% | 59 | 25.21% | 27.15% | 10.54 |
| M5 | m=1 | Q3 | 70.25% | 48 | 20.51% | 20.05% | 7.79 |
| M5 | m=1 | Q4 | 73.12% | 39 | 16.67% | 15.31% | 5.94 |

Quartiles use training-fold word-count cuts with right-inclusive boundaries. Macro error contributions reconcile exactly to 100% minus the baseline BA.

## 7. Phase 2 sensitivity

The intervention adds correct-class log evidence to frozen unaries and reruns the complete decoder at each tested gain. The first crossing is exact on the declared grid. Future reader accuracy alone cannot identify a unique contextual threshold.

| Model | Layout | Gain | Grouped BA | Sampled m1 BA | All-row m1 Acc | All-row m1 twin recall | Grouped twin recall | Twin-only requirement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | m=18 | 0.50 | 91.78% | 73.54% | 74.16% | 61.38% | 79.65% | 105.65% |
| M3 | Uneven | 1.00 | 90.36% | 84.05% | 84.25% | 80.85% | 87.21% | 151.00% |
| M4 | m=18 | 0.50 | 90.74% | 73.54% | 74.16% | 61.38% | 76.74% | 106.61% |
| M4 | Uneven | 1.00 | 90.13% | 84.05% | 84.25% | 80.85% | 87.11% | 150.50% |
| M5 | m=18 | 0.75 | 94.19% | 80.11% | 79.86% | 72.54% | 86.84% | 114.35% |
| M5 | Uneven | 1.50 | 94.17% | 92.58% | 90.39% | 89.59% | 94.12% | 158.46% |

A twin-only requirement above 100% proves that correcting the reference triad alone cannot close the gap while other class recalls stay fixed.

### M4 sensitivity grid

| Gain | Independent m1 BA | m1 twin recall | Full BA | Uneven BA |
| --- | --- | --- | --- | --- |
| 0.00 | 59.36% | 31.89% | 79.71% | 71.94% |
| 0.25 | 66.93% | 47.58% | 85.70% | 78.26% |
| 0.50 | 74.15% | 61.38% | 90.74% | 83.30% |
| 0.75 | 79.92% | 72.70% | 94.36% | 87.13% |
| 1.00 | 84.25% | 80.85% | 96.47% | 90.13% |
| 1.50 | 90.45% | 89.64% | 98.62% | 94.44% |
| 2.00 | 93.82% | 93.95% | 99.44% | 96.69% |
| 2.50 | 95.99% | 96.05% | 99.69% | 97.80% |
| 3.00 | 97.66% | 97.73% | 99.79% | 98.31% |
| 4.00 | 99.28% | 99.51% | 99.87% | 99.07% |
| 5.00 | 99.64% | 99.95% | 99.95% | 99.46% |
| 6.00 | 99.80% | 100.00% | 99.96% | 99.76% |
| 8.00 | 99.96% | 100.00% | 99.97% | 99.82% |

## Exclusive regret accounting

Each baseline error is credited once using the declared first-rescue priority. Gross oracle rescue and net BA change answer different questions. Length and sensitivity describe the residual after the first five rescue tests.

| Model | Layout | SNN | Subset | Twins | Cal | Union | Residual | Signal | Error pp | Gap pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3 | m=18 | 0.25 | 0.00 | 13.26 | 0.00 | 3.43 | 1.34 | 1.61 | 19.90 | 9.90 |
| M3 | Uneven | 0.24 | 16.62 | 6.51 | 0.00 | 1.97 | 1.29 | 1.46 | 28.08 | 18.08 |
| M3 | m=1 | 0.14 | 0.00 | 14.21 | 17.38 | 2.36 | 2.21 | 2.41 | 38.71 | 28.71 |
| M4 | m=18 | 0.24 | 0.00 | 13.59 | 0.00 | 3.47 | 1.51 | 1.47 | 20.29 | 10.29 |
| M4 | Uneven | 0.24 | 16.73 | 6.52 | 0.00 | 1.89 | 1.37 | 1.31 | 28.06 | 18.06 |
| M4 | m=1 | 0.14 | 0.00 | 14.21 | 17.38 | 2.36 | 2.21 | 2.41 | 38.71 | 28.71 |
| M5 | m=18 | 0.35 | 0.00 | 14.44 | 0.00 | 4.13 | 1.09 | 1.98 | 21.99 | 11.99 |
| M5 | Uneven | 0.27 | 16.97 | 7.54 | 0.00 | 2.29 | 1.01 | 1.84 | 29.91 | 19.91 |
| M5 | m=1 | 0.14 | 0.00 | 14.63 | 17.22 | 2.22 | 1.98 | 2.64 | 38.83 | 28.83 |

The JSON includes a separate priority-capped 90% target budget, paired losses, individual fold scores and unresolved quartile mass.

## Phase 2 recommendations — gpt-6.3-astra

1. **Re-evaluate the full-depth Qwen reader immediately.** M4 currently needs 10.29 pp on full groups and 18.06 pp on Uneven. Use the same 20 folds, paired singleton controls, and frozen Category-1 input contract.

2. **Prioritize incomplete-group recovery according to its measured ceiling.** Revealing the active set changes the M4 matched Hungarian score by +15.22 pp. Evaluate presence priors and absent-twin specialists on inner validation folds before admitting them.

3. **Separate twin discrimination from general recognition.** Perfect within-clade resolution reaches 85.79% on Uneven. Measure cross-clade errors separately when selecting Phase 2 training examples.

4. **Target Q1 passages.** They contribute 9.60 pp of M4's Uneven macro error. Compare length-stratified sampling and crop policies using the same held-out prompts.

5. **Select additional readers by unique rescue.** BERT supplies the largest unique unary rescue at 5.58 pp. Recompute this ranking after the full-depth reader lands, then validate fusion gains using training-only fitted weights.

6. **Keep calibration evidence-based.** The fold-safe singleton adjustment changes BA by -0.12 pp. Require paired improvement before changing deployment calibration.

## Reproducibility

- Rotation seeds `[42, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119]`
- NumPy `1.24.1`, SciPy `1.10.0`, scikit-learn `1.2.0`
- Cached rotations reused `12/20`
- Elapsed through analysis `794.18s`
- Pickle disabled on every archive load
- Native permanent compilation disabled
- All numeric outputs checked for finiteness

Rotation samples overlap. Fold variability is descriptive and must not be interpreted as 20 independent experiments.
