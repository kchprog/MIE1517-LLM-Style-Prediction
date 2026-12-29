# Interpretable Non-MoE Geometric Methods for 18-LLM Voice Attribution

> [!IMPORTANT]
> **Design Thesis — Analytical Geometry Over Opaque MoE Hedging**  
> Mixture-of-Experts (MoE) routers and 360-dimensional stacked probability hedges obscure *why* a passage is attributed to a specific frontier LLM: an input-dependent gating network dynamically re-weights black-box sub-classifiers per passage, preventing global coordinate visualization and breaking exact additive attribution.  
> By contrast, a **Single Monolithic Canonical Discriminant (`InterpretableCanonicalVoiceClassifier`)** resolves all five empirical failure modes of 18-LLM attribution inside **one fixed $r = 24$ dimensional Chernoff–Fisher Canonical Voice Subspace** ($17$ mean-Fisher axes $+ 7$ heteroscedastic Chernoff variance-contrast axes) equipped with an exact $24 \times 24$ length-dependent measurement-error covariance $\boldsymbol{\Sigma}_c(L)$ and an exact four-term additive log-posterior decomposition (`0` MoE gates).

---

## 1. Mapping the Five Diagnosed Failure Modes to Closed-Form Analytical Mechanisms

| # | Diagnosed Failure Mode on 18-LLM Attribution | Why Naive Homoscedastic LDA / Orthogonal PCA Fails | Monolithic Non-MoE Analytical Solution |
| :-: | :--- | :--- | :--- |
| **1** | **Intra-lab sibling collisions** (`57.5%` of errors: `gemini-3.7-flash <-> 3.8-flash`, `glm-5.3 <-> glm-5.3-flash`, `gpt-5.6-luna <-> sol`) | Sibling checkpoints share near-collinear first-order centroids ($\|\boldsymbol{\mu}_a - \boldsymbol{\mu}_b\|$ small) while differing in distillation/RLHF second-order covariance ellipsoids, which Fisher LDA projects into its nullspace. | **Heteroscedastic Chernoff Subspace (Loog & Duin 2004; Kumar & Andreou 1998):** Augments the $17$ Fisher mean axes with $7$ orthogonal covariance log-ratio axes + full $24 \times 24$ per-class precision $\boldsymbol{\Sigma}_c(L)^{-1}$. |
| **2** | **Cross-lab style-twin collision** (`claude-fable-5 <-> glm-5.3*`) | Single-layer mean representations overlap along shared literary/formatting registers when prompt variance swamps fine syntactic-vs-discourse divergence. | **Joint Cross-Layer (`L5 + L23`) Spiked Reference-Antenna Precision:** Couples surface syntax (`L5`) and deep discourse (`L23`) via off-diagonal Schur-complement precision before canonical projection. |
| **3** | **Broad-attractor variance sinks** (`gpt-5.5` over-predicted, swallowing narrow RLHF-collapsed `kimi-k3`) | Homoscedastic shared covariance $\boldsymbol{\Sigma}_c \equiv \boldsymbol{\Sigma}_W$ applies equal linear slopes and omits $-\frac{1}{2}\log|\boldsymbol{\Sigma}_c|$, letting diffuse "generic prose" clouds claim neutral interstitial space; raw Open Pool prior skew compounds the bias. | **Exact $-\frac{1}{2}\log|\boldsymbol{\Sigma}_c(L)|$ Volume Penalty + Inductive Balanced-Marginal Dual Offset $b_c$:** Penalizes high-volume diffuse clouds, rewards tight RLHF-collapsed manifolds, and equalizes expected class marginals. |
| **4** | **Prompt-induced register stampedes** (nostalgia/math prompts pulling 15/18 models into 1–2 personas) | Prompt topic/register $\mathcal{S}$ correlates *obliquely* with authorial persona $\mathcal{H}$ ($\cos(\mathcal{S}, \mathcal{H}) \approx 0.45$); naive sample means absorb prompt imbalance and orthogonal PCA stripping $P_{\mathcal{S}}^\perp$ shrinks true voice vectors by $\sin\theta$. | **Exact 1-Pass $18 \times 18$ FWL Absorption + Voice-Guarded Oblique De-Biasing & DGJ Spiked Whitening:** Identifies $\hat{\boldsymbol{\mu}}_c$ free of prompt confounding and suppresses unseen prompt spikes without shrinking voice centroids. |
| **5** | **Short-passage (`< 65` words) token-sampling noise dilution** | Mean-pooling $L$ token hidden states injects $O(1/L)$ token-sampling variance; static covariances become overconfident on 40-word passages and underconfident on 220-word passages. | **Length-Heteroscedastic Measurement-Error Bayes:** $\boldsymbol{\Sigma}_c(L) = \boldsymbol{\Sigma}_c^{(\text{voice})} + \frac{\sigma_{\text{tok}}^2}{L_{\text{eff}}(L)} \boldsymbol{\Sigma}^{(\text{within})}$ inflates token uncertainty analytically on short texts and contracts on long texts with zero length-MoE gates. |

---

## 2. Pillar I: Voice-Guarded FWL Prompt Absorption, Oblique Erasure, & DGJ Spiked Whitening

### 2.1 Two-Way Unbalanced Generative Model & Exact 1-Pass $18 \times 18$ FWL Absorption

Let $\tilde{\mathbf{x}}_i \in \mathbb{R}^d$ denote the block-standardized representation (e.g., concatenated `Qwen3-4B-Base` `L5 + L23`, $d = 5,120$) of passage $i \in \{1, \dots, N\}$ authored by model $y_i = c \in \{1, \dots, C\}$ ($C = 18$) in response to prompt $p_i = p \in \{1, \dots, P\}$ with token count $L_i$:

$$\tilde{\mathbf{x}}_i = \boldsymbol{\mu}_c + \mathbf{u}_p + \mathbf{v}_{i, c} + \boldsymbol{\xi}_i(L_i), \qquad \sum_{c=1}^C \boldsymbol{\mu}_c = \mathbf{0},$$

where $\mathbf{u}_p \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_P)$ is the prompt/register shift, $\mathbf{v}_{i, c} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_{E, c}^{(\infty)})$ is intrinsic passage-level voice variability, and $\boldsymbol{\xi}_i(L_i) \sim \mathcal{N}\!\big(\mathbf{0}, \frac{\sigma_{\text{tok}}^2}{L_{\text{eff}}(L_i)} \boldsymbol{\Sigma}_E^{(0)}\big)$ is finite-token sampling noise.

In large community mirror pools ($N = 270,528$, $P \approx 59,500$), model prevalence across prompts is heavily unbalanced (e.g., `claude-sonnet-5` appears $\sim 9\times$ more frequently than `kimi-k3` on sparse tail prompts), and prompt register $\mathbf{u}_p$ correlates obliquely with model persona $\boldsymbol{\mu}_c$. Naive class averages $\bar{\mathbf{x}}_c = \frac{1}{n_c}\sum_{i \in c}\tilde{\mathbf{x}}_i = \boldsymbol{\mu}_c + \frac{1}{n_c}\sum_{i \in c}\mathbf{u}_{p_i} + \bar{\boldsymbol{\varepsilon}}_c$ therefore bake prompt-selection bias directly into the centroids.

By the **Frisch–Waugh–Lovell (FWL) Theorem** (Frisch & Waugh, *Econometrica* 1933; Abowd, Kramarz, & Margolis, *Econometrica* 1999), projecting out the $P$-dimensional prompt indicator matrix $\mathbf{P}$ via $\mathbf{M}_P = \mathbf{I}_N - \mathbf{P}(\mathbf{P}^\top \mathbf{P})^{-1}\mathbf{P}^\top$ reduces two-way fixed-effects estimation to an **exact $18 \times 18$ symmetric graph-Laplacian normal system** computable in one streaming pass:

$$\underbrace{\left(\operatorname{diag}(\mathbf{n}) - \mathbf{N}_{\text{inc}}^\top \operatorname{diag}(k_p^{-1}) \mathbf{N}_{\text{inc}}\right)}_{\mathbf{A}_{\text{FWL}} \in \mathbb{R}^{C \times C}} \hat{\boldsymbol{\mu}} = \mathbf{S}_C - \mathbf{N}_{\text{inc}}^\top \operatorname{diag}(k_p^{-1}) \mathbf{S}_P,$$

where $k_p = (\mathbf{P}^\top\mathbf{P})_{pp}$ is prompt multiplicity, $\mathbf{N}_{\text{inc}} = \mathbf{P}^\top \mathbf{C} \in \mathbb{R}^{P \times C}$ is the prompt–model incidence table, $\mathbf{S}_C = \mathbf{C}^\top \tilde{\mathbf{X}}$, and $\mathbf{S}_P = \mathbf{P}^\top \tilde{\mathbf{X}}$.
- **Automatic Singleton De-Confounding:** For any un-mirrored singleton prompt ($k_p = 1$) answered solely by class $c$, $(1 - k_p^{-1}) = 0$, so singletons contribute **identically zero** to both $\mathbf{A}_{\text{FWL}}$ and the right-hand side, preventing un-paired prompt corpora from contaminating $\hat{\boldsymbol{\mu}}$ or the within-prompt covariance $\hat{\boldsymbol{\Sigma}}_E$.
- **Unbiased Henderson-3 Variance Components:** Across the $P_2$ mirror prompts ($k_p \ge 2$, $N_2 = \sum_{p \in \mathcal{P}_2} k_p$), with fitted mirror shifts $\hat{\mathbf{u}}_p = k_p^{-1}(\mathbf{S}_{P, p} - \sum_c N_{p,c}\hat{\boldsymbol{\mu}}_c)$ and residuals $\mathbf{r}_i = \tilde{\mathbf{x}}_i - \hat{\boldsymbol{\mu}}_{y_i} - \hat{\mathbf{u}}_{p_i}$:

$$\hat{\boldsymbol{\Sigma}}_E = \frac{1}{df_E} \sum_{i \in \mathcal{M}_2} \mathbf{r}_i \mathbf{r}_i^\top, \qquad \mathbf{M}_P = \frac{1}{df_P} \sum_{p \in \mathcal{P}_2} k_p (\hat{\mathbf{u}}_p - \bar{\mathbf{u}})(\hat{\mathbf{u}}_p - \bar{\mathbf{u}})^\top,$$

where $df_E = N_2 - P_2 - (C - 1)$, $df_P = P_2 - 1$, and $\mathbb{E}[\mathbf{M}_P] = \bar{k}_{\text{eff}}\boldsymbol{\Sigma}_P + \boldsymbol{\Sigma}_E$ with $\bar{k}_{\text{eff}} = \frac{N_2 - \sum_{p \in \mathcal{P}_2} k_p^2 / N_2}{P_2 - 1}$.

### 2.2 Voice-Guarded Oblique Prompt De-Biasing vs. Orthogonal Stripping

Let $\mathcal{H} = \operatorname{col}(\mathbf{H})$ ($\mathbf{H}^\top \mathbf{H} = \mathbf{I}_{r_H}$, $r_H \le C - 1$) be the FWL-identified author-voice centroid span and $\mathcal{S} = \operatorname{col}(\mathbf{S})$ ($\mathbf{S}^\top \mathbf{S} = \mathbf{I}_k$) be the top-$k$ prompt-register subspace of $\hat{\boldsymbol{\Sigma}}_P$. When prompt register correlates obliquely with persona ($\cos\theta_1 = \sigma_{\max}(\mathbf{H}^\top \mathbf{S}) \in [0.25, 0.55]$):

1. **Failure of Orthogonal PCA Projection ($\mathbf{P}_{\mathcal{S}}^\perp = \mathbf{I}_d - \mathbf{S}\mathbf{S}^\top$):** Orthogonal stripping attenuates any voice vector $\mathbf{h} \in \mathcal{H}$ at angle $\theta$ to $\mathcal{S}$ down to $\|\mathbf{P}_{\mathcal{S}}^\perp \mathbf{h}\|_2 = \sin\theta \|\mathbf{h}\|_2$ and rotates it out of $\mathcal{H}$.
2. **Voice-Guarded Oblique Operator (Behrens & Scharf, *IEEE TSP* 1994; Belrose et al., *NeurIPS* 2023 LEACE):** Setting the LEACE Mahalanobis metric to $\mathbf{M} = \mathbf{P}_{\mathcal{H}}^\perp = \mathbf{I}_d - \mathbf{H}\mathbf{H}^\top$ yields the asymmetric idempotent oblique projector onto $\mathcal{H} \oplus (\mathcal{H} \oplus \mathcal{S})^\perp$ along nullspace $\mathcal{S}$:

$$\mathbf{E}_{\mathcal{H} \oplus \mathcal{W} \mid \mathcal{S}} = \mathbf{I}_d - \mathbf{S} \left(\mathbf{S}^\top \mathbf{P}_{\mathcal{H}}^\perp \mathbf{S}\right)^{-1} \mathbf{S}^\top \mathbf{P}_{\mathcal{H}}^\perp.$$

Because $\mathbf{P}_{\mathcal{H}}^\perp \mathbf{H} = \mathbf{0}$ sits on the right, $\mathbf{E}_{\mathcal{H} \oplus \mathcal{W} \mid \mathcal{S}}$ senses the unseen test prompt's coordinate $\mathbf{a}_{p^*}$ **strictly inside $\mathcal{H}^\perp$** and subtracts the full oblique vector $\mathbf{S}\mathbf{a}_{p^*}$ (including $\mathbf{P}_{\mathcal{H}}\mathbf{S}\mathbf{a}_{p^*}$), satisfying exact topic annihilation ($\mathbf{E}\mathbf{S} = \mathbf{0}$) and exact voice preservation ($\mathbf{E}\mathbf{H} = \mathbf{H}$).
3. **Bayesian Wiener Relaxation via Two-Stage Donoho–Gavish–Johnstone (2018) Spiked Precision:** Across multiple views (`L5 + L23`), the regularized unseen-prompt predictive precision $\hat{\boldsymbol{\Sigma}}_{\text{pred}}(\lambda_P)^{-1} = (\hat{\boldsymbol{\Sigma}}_E^* + \lambda_P \hat{\boldsymbol{\Sigma}}_P^*)^{-1}$ acts as the exact minimum-variance Bayesian counterpart to oblique cancellation (using `L23` prompt modes as Schur-complement reference antennas for `L5` and vice versa). Applying two-sided **Donoho–Gavish–Johnstone (*Ann. Stat.* 2018)** optimal Fisher-KL eigenvalue shrinkage to $\hat{\boldsymbol{\Sigma}}_E$ at $\gamma_E = D / df_E$ and to the whitened Fisher-$F$ prompt matrix $\tilde{\mathbf{S}}_P = \mathbf{W}_E \mathbf{M}_P \mathbf{W}_E^\top$ around known unit bulk $\sigma_{\text{bulk}}^2 \equiv 1$ at $\gamma_P = D / df_P$ avoids linear Ledoit–Wolf bulk under-shrinkage while producing the predictive whitener $\mathbf{W}_{\text{pred}} = \hat{\boldsymbol{\Sigma}}_{\text{pred}}(\lambda_P)^{-1/2}$.

---

## 3. Pillar II: Reduced-Rank Fisher & Heteroscedastic Chernoff Canonical Voice Subspace ($r \le 24$)

### 3.1 Reduced-Rank Fisher Canonical Coordinates (Hastie & Tibshirani, *JRSS-B* 1996)

In the predictive-whitened frame $\mathbf{u} = \mathbf{W}_{\text{pred}} \tilde{\mathbf{x}} \in \mathbb{R}^D$ (where pooled unseen-prompt covariance is $\boldsymbol{\Omega}_{\text{pool}} = \mathbf{I}_D$), let $\tilde{\boldsymbol{\mu}}_c = \mathbf{W}_{\text{pred}} \hat{\boldsymbol{\mu}}_c$ and $\bar{\boldsymbol{\mu}} = \sum_{c=1}^C w_c \tilde{\boldsymbol{\mu}}_c$ ($w_c = 1/C$). The between-class Fisher scatter matrix

$$\mathbf{S}_{\text{Fisher}} = \sum_{c=1}^C w_c (\tilde{\boldsymbol{\mu}}_c - \bar{\boldsymbol{\mu}})(\tilde{\boldsymbol{\mu}}_c - \bar{\boldsymbol{\mu}})^\top, \qquad \operatorname{rank}(\mathbf{S}_{\text{Fisher}}) \le C - 1 = 17,$$

admits $r_F = \min(C - 1, r) = 17$ orthonormal eigenvectors $\mathbf{U}_{\text{Fisher}} = [\mathbf{u}_1, \dots, \mathbf{u}_{17}] \in \mathbb{R}^{D \times 17}$ with eigenvalues $\lambda_1^{(F)} \ge \dots \ge \lambda_{17}^{(F)} > 0$. By the **Reduced-Rank LDA Sufficiency Theorem** (Hastie & Tibshirani, 1996), projecting from $\mathbb{R}^D$ onto $\mathbf{U}_{\text{Fisher}}$ incurs **zero loss** on the homoscedastic Bayes decision boundary: for every pair $(a, b)$, $\|\mathbf{U}_{\text{Fisher}}^\top(\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b)\|_2 \equiv \|\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b\|_2$.

### 3.2 Heteroscedastic Chernoff Subspace Extension (Kumar & Andreou 1998; Loog & Duin, *IEEE TPAMI* 2004)

Reduced-rank Fisher LDA is blind to second-order stylistic differences orthogonal to $\operatorname{col}(\mathbf{U}_{\text{Fisher}})$. Specifically, if two intra-lab sibling checkpoints (`gemini-3.7-flash` vs `3.8-flash` or `glm-5.3` vs `glm-5.3-flash`) share similar means along $\mathbf{v} \in \operatorname{col}(\mathbf{U}_{\text{Fisher}})^\perp$ while differing sharply in RLHF entropy collapse or decoding variance ($\mathbf{v}^\top \boldsymbol{\Omega}_a \mathbf{v} \neq \mathbf{v}^\top \boldsymbol{\Omega}_b \mathbf{v}$), then $\mathbf{S}_{\text{Fisher}}\mathbf{v} = \mathbf{0}$.

For Gaussian classes $\mathcal{N}(\tilde{\boldsymbol{\mu}}_a, \boldsymbol{\Omega}_a)$ and $\mathcal{N}(\tilde{\boldsymbol{\mu}}_b, \boldsymbol{\Omega}_b)$, the Bhattacharyya / symmetric Chernoff divergence ($\alpha = \frac{1}{2}$, $\boldsymbol{\Omega}_{ab} = \frac{1}{2}(\boldsymbol{\Omega}_a + \boldsymbol{\Omega}_b)$) is:

$$D_B(a, b) = \frac{1}{8}(\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b)^\top \boldsymbol{\Omega}_{ab}^{-1} (\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b) + \frac{1}{2}\log \frac{|\boldsymbol{\Omega}_{ab}|}{\sqrt{|\boldsymbol{\Omega}_a|\,|\boldsymbol{\Omega}_b|}}.$$

**Loog & Duin (*IEEE TPAMI* 2004, Section 3)** lift $D_B(a, b)$ into a symmetric positive semi-definite matrix scatter operator by replacing $\log|\cdot| = \operatorname{tr}(\log(\cdot))$ with the SPD matrix logarithm:

$$\mathbf{S}_{\text{Chernoff}}(a, b) = \boldsymbol{\Omega}_{ab}^{-1/2} (\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b)(\tilde{\boldsymbol{\mu}}_a - \tilde{\boldsymbol{\mu}}_b)^\top \boldsymbol{\Omega}_{ab}^{-1/2} + 4 \, \boldsymbol{\Omega}_{ab}^{-1/2} \left( \log \boldsymbol{\Omega}_{ab} - \frac{1}{2}\log \boldsymbol{\Omega}_a - \frac{1}{2}\log \boldsymbol{\Omega}_b \right) \boldsymbol{\Omega}_{ab}^{-1/2}.$$

By **Löwner–Heinz operator concavity** of $\log(\cdot)$ on the SPD cone, $\log\big(\frac{1}{2}(\boldsymbol{\Omega}_a + \boldsymbol{\Omega}_b)\big) - \frac{1}{2}\log\boldsymbol{\Omega}_a - \frac{1}{2}\log\boldsymbol{\Omega}_b \succeq \mathbf{0}$, vanishing **if and only if** $\boldsymbol{\Omega}_a = \boldsymbol{\Omega}_b$!

To construct the $r_C = r - r_F = 7$ variance-contrast canonical axes cleanly and scalably for $C = 18$ models across 6 labs:
1. Form each class's regularized whitened unseen-prompt covariance $\boldsymbol{\Omega}_c = \mathbf{I}_D + \gamma_{\text{sub}} \mathbf{W}_{\text{pred}}(\hat{\boldsymbol{\Sigma}}_{E, c} - \hat{\boldsymbol{\Sigma}}_E)\mathbf{W}_{\text{pred}}^\top \succ \mathbf{0}$, with pooled mixture $\bar{\boldsymbol{\Omega}} = \frac{1}{C}\sum_{c=1}^C \boldsymbol{\Omega}_c$.
2. Combine the **Global Kumar–Andreou / Jensen-LogDet Variance Scatter** (capturing global RLHF variance collapse vs. broad attractors, e.g., `kimi-k3` vs `gpt-5.5`) with the **Intra-Lab Sibling Pairwise Loog–Duin Chernoff Covariance Scatter** across all intra-lab sibling pairs $\mathcal{E}_{\text{sib}}$ (27 pairs across Anthropic, Google, OpenAI, and ZAI):

$$\mathbf{S}_{\text{Var}} = 4\,\bar{\boldsymbol{\Omega}}^{-1/2}\!\left(\log\bar{\boldsymbol{\Omega}} - \frac{1}{C}\sum_{c=1}^C \log\boldsymbol{\Omega}_c\right)\bar{\boldsymbol{\Omega}}^{-1/2} + \frac{4}{|\mathcal{E}_{\text{sib}}|}\sum_{(a,b)\in\mathcal{E}_{\text{sib}}} \boldsymbol{\Omega}_{ab}^{-1/2}\!\left(\log\boldsymbol{\Omega}_{ab} - \frac{1}{2}\log\boldsymbol{\Omega}_a - \frac{1}{2}\log\boldsymbol{\Omega}_b\right)\boldsymbol{\Omega}_{ab}^{-1/2}.$$

3. Project $\mathbf{S}_{\text{Var}}$ into the exact orthogonal complement $\mathbf{P}_{\text{Fisher}}^\perp = \mathbf{I}_D - \mathbf{U}_{\text{Fisher}}\mathbf{U}_{\text{Fisher}}^\top$ and extract its top $r_C = 7$ orthonormal eigenvectors $\mathbf{U}_{\text{Chernoff}} = [\mathbf{u}_{18}, \dots, \mathbf{u}_{24}] \in \mathbb{R}^{D \times 7}$:

$$\mathbf{U}_{r} = \big[\,\underbrace{\mathbf{U}_{\text{Fisher}}}_{17\text{ Mean-Fisher Axes}} \;\big\|\; \underbrace{\mathbf{U}_{\text{Chernoff}}}_{7\text{ Variance-Chernoff Axes}}\,\big] \in \mathbb{R}^{D \times 24}, \qquad \mathbf{U}_r^\top \mathbf{U}_r = \mathbf{I}_{24}.$$

Folding back through the predictive whitener and block subspace $\mathbf{Q} \in \mathbb{R}^{d \times D}$ produces **one single linear projection matrix** $\mathbf{W} = \mathbf{Q} \mathbf{W}_{\text{pred}}^\top \mathbf{U}_r \in \mathbb{R}^{d \times 24}$ (`transform_canonical(X) = X_std @ W`), where $\mathbf{W}^\top \hat{\boldsymbol{\Sigma}}_{\text{pred}} \mathbf{W} = \mathbf{I}_{24}$ and every single axis $k \in \{1, \dots, 24\}$ carries an explicit ANOVA attribution into between-lab clade variance, intra-lab sibling variance, per-class variance heterogeneity, and `L5` vs. `L23` layer energy share (`axis_summary()`).

---

## 4. Pillar III: Length-Heteroscedastic Measurement-Error Bayes & Broad-Attractor Volume Control

### 4.1 Analytical $1 / L_{\text{eff}}$ Token-Sampling Noise Model Inside $\mathbb{R}^{24}$

Inside the 24-D canonical subspace $\mathbf{z} = \tilde{\mathbf{x}}\mathbf{W} \in \mathbb{R}^{24}$, estimating a full-rank $24 \times 24$ covariance matrix per class requires only $\frac{24 \times 25}{2} = 300$ parameters per model—overdetermined by **$> 40\times$** at $N_c \approx 12,000\text{–}15,000$ passages/class ($\gamma_{c, 24} \approx 0.002$).

Crucially, because each passage representation $\tilde{\mathbf{x}}_i$ is pooled over $L_i$ BPE tokens (`tok_len`), its within-prompt residual variance obeys a sharp physical $1 / L_{\text{eff}}$ measurement-error law. On real `Qwen3-4B-Base` `L5 + L23` mirror residuals, weighted least-squares regression of squared residual norm against $1 / L$ confirms a $+56\%$ variance inflation from long (`> 195` tokens) to short (`< 80` tokens) passages (`tok_frac` $\approx 0.40$ at harmonic reference length $\ell_{\text{ref}} \approx 111$ tokens).

Rather than routing short and long texts to separate black-box length-MoE experts, we decompose each class's $24 \times 24$ canonical unseen-prompt covariance analytically into a length-invariant **intrinsic voice + unseen-prompt component** $\boldsymbol{\Sigma}_c^{(\text{voice})} \succ \mathbf{0}$ and a length-scaled **token-sampling measurement-error component** proportional to the pooled within-prompt canonical covariance $\boldsymbol{\Sigma}^{(\text{within})} = \mathbf{W}^\top \hat{\boldsymbol{\Sigma}}_E^* \mathbf{W} \succ \mathbf{0}$:

$$\boldsymbol{\Sigma}_c(L) = \boldsymbol{\Sigma}_c^{(\text{voice})} + \frac{\sigma_{\text{tok}}^2}{L_{\text{eff}}(L)} \boldsymbol{\Sigma}^{(\text{within})}, \qquad L_{\text{eff}}(L) = \max(L, L_{\min}).$$

At harmonic reference length $\ell_{\text{ref}} = \big(\mathbb{E}[L_{\text{eff}}^{-1}]\big)^{-1}$, $\boldsymbol{\Sigma}_c(\ell_{\text{ref}}) = \boldsymbol{\Sigma}_c^{\text{reg}} = \mathbf{I}_{24} + \gamma_{\text{qda}} \mathbf{W}^\top(\hat{\boldsymbol{\Sigma}}_{E,c} - \hat{\boldsymbol{\Sigma}}_E^*)\mathbf{W}$, with $\sigma_{\text{tok}}^2 = f_{\text{tok}} \ell_{\text{ref}}$ estimated directly by WLS on training mirror residuals and bounded so $\boldsymbol{\Sigma}_c^{(\text{voice})} = \boldsymbol{\Sigma}_c^{\text{reg}} - f_{\text{tok}} \boldsymbol{\Sigma}^{(\text{within})} \succeq \epsilon_{\text{min}}\mathbf{I}_{24}$.

### 4.2 Exact Simultaneous Congruence Diagonalization ($O(N C r)$ Continuous-Length Inference)

Inverting $18 \times N$ distinct $24 \times 24$ matrices $\boldsymbol{\Sigma}_c(L_i)$ naively per test passage would cost $O(N C r^3)$. Instead, let $\mathbf{L}_W = (\boldsymbol{\Sigma}^{(\text{within})})^{-1/2} \in \mathbb{R}^{24 \times 24}$ and eigendecompose $\mathbf{L}_W \boldsymbol{\Sigma}_c^{(\text{voice})} \mathbf{L}_W^\top = \mathbf{U}_c \operatorname{diag}(\mathbf{d}_c) \mathbf{U}_c^\top$ **once** at `fit()` time. Defining $\boldsymbol{\Phi}_c = \mathbf{L}_W^\top \mathbf{U}_c \in \mathbb{R}^{24 \times 24}$ simultaneously diagonalizes both matrices for all $L > 0$:

$$\boldsymbol{\Sigma}_c(L_i)^{-1} = \boldsymbol{\Phi}_c \operatorname{diag}\!\left(\frac{1}{d_{c, k} + \sigma_{\text{tok}}^2 / L_{\text{eff}}(L_i)}\right) \boldsymbol{\Phi}_c^\top, \qquad \log\left|\boldsymbol{\Sigma}_c(L_i)\right| = \log\left|\boldsymbol{\Sigma}^{(\text{within})}\right| + \sum_{k=1}^{r} \log\!\left(d_{c, k} + \frac{\sigma_{\text{tok}}^2}{L_{\text{eff}}(L_i)}\right).$$

**Exact Analytical Length Monotonicity ($L_{\text{short}} < L_{\text{long}}$):**
1. **Loewner Ordering:** $\boldsymbol{\Sigma}_c(L_{\text{short}}) \succ \boldsymbol{\Sigma}_c(L_{\text{long}})$ and $\boldsymbol{\Sigma}_c(L_{\text{short}})^{-1} \prec \boldsymbol{\Sigma}_c(L_{\text{long}})^{-1}$.
2. **Volume & Sharpness Monotonicity:** $-\frac{1}{2}\log|\boldsymbol{\Sigma}_c(L)|$ and Mahalanobis curvature both increase strictly monotonically with $L$, automatically softening noisy 40-word decisions and sharpening 220-word RLHF-collapse distinctions without any discrete length bins or gates.

### 4.3 Broad-Attractor Volume Penalty & Balanced-Marginal Dual Offset $b_c$

Under **18-Class Balanced Accuracy** $\frac{1}{C}\sum_{c=1}^C \text{Recall}_c$, the Bayes-optimal plug-in prior is uniform ($\pi_c = 1/C$; Menon et al., *ICML* 2013), eliminating raw Open Pool frequency bias. Combined with the Gaussian log-determinant penalty $-\frac{1}{2}\log|\boldsymbol{\Sigma}_c(L)|$, broad-variance clouds (`gpt-5.5`, $|\boldsymbol{\Sigma}_c| > 1$) pay a permanent negative log-volume cost while tight RLHF-collapsed voices (`kimi-k3`, $|\boldsymbol{\Sigma}_c| < 1$) receive a positive density-concentration bonus near their manifold. Finally, an optional inductive 18-parameter **Balanced-Marginal Dual Offset** $\mathbf{b} \in \mathbb{R}^C$ ($\sum_c b_c = 0$), solved via class-balanced log-domain dual ascent on training scores so $\frac{1}{C}\sum_{c'=1}^C \mathbb{E}_{x \sim c'}[P(y = c \mid x; \mathbf{b})] = \frac{1}{C}$, removes residual geometric hub skew while keeping single-passage inference 100% deterministic and self-contained.

---

## 5. Pillar IV: Exact Four-Term & Per-Axis Additive Attribution (`explain_prediction`)

```mermaid
flowchart LR
    X["Input Passage L5 + L23\n(x, tok_len L)"] --> STD["Block Pre-Norm & Single\nCanonical Projection\nz = x_std @ W in R^24\n(17 Fisher + 7 Chernoff)"]
    STD --> T1["1. Centroid Term\n-1/(2*tau) ||z - m_c||^2"]
    STD --> T2["2. Anisotropic Shape Term\n-1/(2*tau) (z-m_c)^T (Sigma_c(L)^-1 - I) (z-m_c)"]
    STD --> T3["3. Volume Penalty Term\n-1/(2*tau) log |Sigma_c(L)|"]
    STD --> T4["4. Prior + Dual Offset\nlog pi_c + b_c"]
    T1 --> SUM["Exact Additive Sum\nlogit_c(x, L) = T1 + T2 + T3 + T4\n(0 MoE Gates, < 1e-12 exactness)"]
    T2 --> SUM
    T3 --> SUM
    T4 --> SUM
```

For any passage $(\mathbf{x}_i, L_i)$ with canonical coordinates $\mathbf{z}_i = \tilde{\mathbf{x}}_i \mathbf{W} \in \mathbb{R}^r$, deviation $\boldsymbol{\delta}_{i, c} = \mathbf{z}_i - \mathbf{m}_c$, precision $\mathbf{K}_c(L_i) = \boldsymbol{\Sigma}_c(L_i)^{-1}$, and scalar inverse-temperature $\beta = \tau^{-1} > 0$, `explain_prediction(X, tok_len)` decomposes the exact monolithic log-posterior score $\ell_{i, c}$ into four transparent, closed-form terms:

$$\ell_{i, c}(\mathbf{x}_i, L_i) = \underbrace{-\frac{\beta}{2} \|\boldsymbol{\delta}_{i, c}\|_2^2}_{\texttt{centroid\_term}} + \underbrace{\left[-\frac{\beta}{2} \boldsymbol{\delta}_{i, c}^\top \big(\mathbf{K}_c(L_i) - \mathbf{I}_r\big) \boldsymbol{\delta}_{i, c}\right]}_{\texttt{anisotropic\_shape\_term}} + \underbrace{\left[-\frac{\beta}{2} \log\left|\boldsymbol{\Sigma}_c(L_i)\right|\right]}_{\texttt{volume\_penalty\_term}} + \underbrace{\big(\log \pi_c + b_c\big)}_{\texttt{prior\_offset\_term}}.$$

Furthermore, using the symmetric matrix logarithm identity $\log|\boldsymbol{\Sigma}_c(L_i)| \equiv \operatorname{tr}\big(\log\boldsymbol{\Sigma}_c(L_i)\big) = \sum_{k=1}^r \big(\log\boldsymbol{\Sigma}_c(L_i)\big)_{k, k}$, the likelihood resolves **basis-permutation-invariantly** across each individual canonical voice axis $k \in \{1, \dots, r\}$:

$$a_{i, c, k} = -\frac{\beta}{2}\delta_{i, c, k}^2 - \frac{\beta}{2}\delta_{i, c, k}\Big(\big(\mathbf{K}_c(L_i) - \mathbf{I}_r\big)\boldsymbol{\delta}_{i, c}\Big)_k - \frac{\beta}{2}\Big(\log\boldsymbol{\Sigma}_c(L_i)\Big)_{k, k},$$

guaranteeing the two exact machine-precision conservation laws:

$$\sum_{k=1}^{r} a_{i, c, k} \equiv \texttt{centroid\_term}_{i,c} + \texttt{anisotropic\_shape\_term}_{i,c} + \texttt{volume\_penalty\_term}_{i,c},$$
$$\log P(y = c \mid \mathbf{x}_i, L_i) \equiv \ell_{i, c}(\mathbf{x}_i, L_i) - \log\sum_{c'=1}^{C} \exp\big(\ell_{i, c'}(\mathbf{x}_i, L_i)\big).$$

---

## 6. Primary References

1. **Kumar, N., & Andreou, A. G. (1998).** *Heteroscedastic discriminant analysis and reduced rank HMMs for improved speech recognition.* Speech Communication, 26(4), 283–297.
2. **Loog, M., & Duin, R. P. W. (2004).** *Linear dimensionality reduction via a heteroscedastic extension of LDA: The Chernoff criterion.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 26(6), 732–739.
3. **Hastie, T., & Tibshirani, R. (1996).** *Discriminant analysis by Gaussian mixtures.* Journal of the Royal Statistical Society: Series B (Methodological), 58(1), 155–176.
4. **Frisch, R., & Waugh, F. V. (1933).** *Partial time regressions as compared with individual trends.* Econometrica, 1(4), 387–401.
5. **Abowd, J. M., Kramarz, F., & Margolis, D. N. (1999).** *High wage workers and high wage firms.* Econometrica, 67(2), 251–333.
6. **Behrens, R. T., & Scharf, L. L. (1994).** *Signal processing applications of oblique projection operators.* IEEE Transactions on Signal Processing, 42(6), 1413–1424.
7. **Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., & Biderman, S. (2023).** *LEACE: Perfect linear concept erasure in closed form.* Advances in Neural Information Processing Systems (NeurIPS), 36.
8. **Donoho, D. L., Gavish, M., & Johnstone, I. M. (2018).** *Optimal shrinkage of eigenvalues in the spiked covariance model.* The Annals of Statistics, 46(4), 1742–1778.
9. **Friedman, J. H. (1989).** *Regularized discriminant analysis.* Journal of the American Statistical Association (JASA), 84(405), 165–175.
10. **Menon, A. K., Narasimhan, H., Agarwal, S., & Chawla, S. (2013).** *On the statistical consistency of algorithms for binary classification under class imbalance.* Proceedings of ICML 2013, PMLR 28(3), 603–611.
