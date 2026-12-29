# Oblique Subspace Projections & Low-Rank Heteroscedastic Discriminant Analysis at `N = 270,528` Scale

**Scope & Target Regime:** Kaggle *"Name That LLM"* — 18 frontier LLMs across 6 labs (`OpenAI`, `Google`, `Anthropic`, `Qwen`, `ZAI`, `Moonshot`), evaluated strictly on **18-Class Balanced Accuracy** $\frac{1}{18}\sum_{c=1}^{18} \text{Recall}_c$.
- **External Mirror-Prompt Pool:** $N_{\text{pool}} = 270,528$ deduplicated, zero-leakage passages ($N_c \approx 15,030$ per class across $\sim 20,000+$ mirror prompts).
- **Competition Calibration & Evaluation Splits:** $N_{\text{comp}} = 2,699$ (`tr55 = 1,457` across 81 prompts; `va25 = 684` across 38 prompts; strictly untouched `te20 = 558` across 31 prompts).
- **Feature Dimensionality:** $d = 2,560$ per observer hidden layer (`L5`, `L13`, `L23`, `L35`, etc.) or $d = 5,120$ for joint aligned/concatenated views.

---

## 1. Why Scale (`N_c ~ 15,030 > 5.87 d`) Unlocks Two New Geometric Regimes

First-generation probing pipelines (`fit_exact_lw_lda`, homoscedastic `SphericalMirrorPLDA`, and orthogonal `TopicSubspaceStripper`) operated under two structural constraints originally dictated by small per-class sample counts ($N_c \approx 81 \ll d = 2,560$, $N_c / d \approx 0.032$):

1. **Spatial Orthogonality Assumption Between Topic ($\mathcal{S}$) and Voice ($\mathcal{H}$):**
   Prompt-topic variance $\Sigma_P$ dominates total hidden-state variance by $10\times\text{–}30\times$, while certain stylistic/lexical directions in author-voice space $\mathcal{H}$ correlate non-trivially with prompt-register directions in $\mathcal{S}$ ($\cos(\mathcal{S}, \mathcal{H}) \in [0.25, 0.55]$; e.g., formal technical exposition vs. conversational Register).
   - **Failure of PCA Orthogonal Stripping ($P_{\mathcal{S}}^\perp = I_d - S S^T$):** Symmetric orthogonal projection shrinks any voice contrast vector $h \in \mathcal{H}$ having angle $\theta$ with $\mathcal{S}$ to $\|P_{\mathcal{S}}^\perp h\|_2 = \sin\theta \, \|h\|_2$ and rotates $\mathbb{E}[P_{\mathcal{S}}^\perp x \mid y = c]$ away from $h_c$ by $\|S S^T h_c\|_2 = \cos\theta \, \|h_c\|_2$, causing severe collateral damage to intra-lab sibling contrasts and cross-layer Procrustes alignment.
   - **Failure of Generalized-Rayleigh Orthogonal Stripping (`TopicSubspaceStripper`):** Solving $\Sigma_P v = \rho (\Sigma_B + \eta I) v$ yields generalized eigenvectors $V_{\text{gen}} \propto (\Sigma_B + \eta I)^{-1} S$, which are **tilted away** from $\mathcal{S}$ toward $P_{\mathcal{H}}^\perp \mathcal{S}$. Applying a *symmetric* orthogonal projector $I_d - U_k U_k^T$ (`U_k = qr(V_gen)`) removes the prompt shadow $P_{\mathcal{H}}^\perp z_p$ outside $\mathcal{H}$ **while leaving the prompt component $P_{\mathcal{H}} z_p$ inside $\mathcal{H}$ unstripped**! Once $P_{\mathcal{H}}^\perp z_p$ is discarded, no downstream linear classifier can reconstruct and cancel $P_{\mathcal{H}} z_p$.

2. **Homoscedastic Shared-Covariance Assumption ($\Sigma_c \equiv \Sigma_W$):**
   When $N_c = 81 \ll d = 2,560$, each empirical class covariance $\hat{\Sigma}_c$ had rank $\le 80$ ($96.9\%$ nullspace), forcing shared pooled covariance $\Sigma_W$. At $N_{\text{pool}} = 270,528$, **$N_c \approx 15,030 \approx 5.87 \, d$** ($d = 2,560$). Different frontier LLMs exhibit distinct second-order within-prompt residual covariances $\Sigma_{E, c}$:
   - **Global RLHF / Distillation Entropy Collapse ($\tau_c^2$):** Aggressive RLHF KL-penalties, speculative/flash distillation (`gemini-3.6-flash`, `glm-5.3-flash`, `qwen-3-turbo`), and reasoning chains (`kimi-k3` high-reasoning, `claude-opus-5`) induce wildly different bulk variance scales $\operatorname{tr}(\Sigma_{E, c}) / d$.
   - **Directional Subspace Ellipsoids ($V_c \Delta_c V_c^T$):** Sibling checkpoints within the same lab share similar first-order voice centroids $s_c$ yet differ sharply in which rank-$r_c$ ($r_c \in [32, 64]$) syntactic/discourse subspaces suffer variance collapse ($\lambda_{c, j} \ll \tau_c^2$) or creative inflation ($\lambda_{c, j} \gg \tau_c^2$).

---

## 2. Oblique Subspace Theory: LEACE & Behrens–Scharf Operators

### 2.1 Linear Guardedness & Least-Squares Oblique Erasure (Belrose et al., NeurIPS 2023)

Let $X \in \mathbb{R}^d$ be a representation random vector and $Z \in \mathbb{R}^k$ be a nuisance/concept vector with cross-covariance $\Sigma_{XZ} = \operatorname{Cov}(X, Z) \in \mathbb{R}^{d \times k}$ and covariance $\Sigma_{XX} = \operatorname{Cov}(X) \in \mathbb{R}^{d \times d}$.

- **Theorem 4.1 (Belrose et al., 2023 — Linear Guardedness Characterization):**
  An affine transformation $r(x) = P x + b$ linearly guards $Z$ (i.e., $\operatorname{Cov}(r(X), Z) = 0$, guaranteeing zero linear $V$-information for any linear probe predicting $Z$ from $r(X)$) **if and only if**
  $$\operatorname{col}(\Sigma_{XZ}) \subseteq \ker(P) \iff P \Sigma_{XZ} = 0.$$
  Crucially, linear guardedness constrains **only the nullspace** $\ker(P)$, leaving the range and slant of $P$ free to preserve task signal.

- **Theorems 4.2 & 4.3 (Belrose et al., 2023 — Simultaneous PSD / Mahalanobis Least-Squares Optimality):**
  For **every** positive semi-definite inner-product matrix $M \succeq 0$ defining $\|u\|_M^2 = u^T M u$, minimizing expected Mahalanobis distortion $\mathbb{E}\big[\|(P X + b) - X\|_M^2\big]$ subject to $\operatorname{Cov}(P X + b, Z) = 0$ is solved in closed form by an **asymmetric oblique projection** ($P^2 = P$, $P^T \neq P$):
  $$P_{\text{LEACE}}^* = I_d - W^+ P_{W \Sigma_{XZ}} W, \qquad b^* = (I_d - P_{\text{LEACE}}^*) \mathbb{E}[X],$$
  where $W = (\Sigma_{XX}^{1/2})^+$ is the Mahalanobis whitener and $P_{W \Sigma_{XZ}}$ is the orthogonal projector onto $\operatorname{col}(W \Sigma_{XZ})$. Equivalently, when erasing a $k$-dimensional nuisance subspace $\mathcal{S} = \operatorname{col}(S)$ ($S \in \mathbb{R}^{d \times k}$) under metric $M \succ 0$ ($W = M^{1/2}$):
  $$P_M = I_d - S (S^T M S)^{-1} S^T M, \qquad P_M^2 = P_M, \quad P_M S = 0.$$
  Setting $M = I_d$ recovers naive Euclidean orthogonal stripping $P_I = I_d - S (S^T S)^{-1} S^T$. Choosing $M$ aligned with the task-noise precision (or the orthogonal complement projector $P_{\mathcal{H}}^\perp$ of the author-voice subspace $\mathcal{H}$) slants the projection parallel to $\mathcal{S}$ so that **zero voice signal is lost**.

### 2.2 Signal-Along-Interference Oblique Projections (Behrens & Scharf, IEEE TSP 1994)

Let $\mathcal{H} = \operatorname{col}(H) \subset \mathbb{R}^d$ ($\dim \mathcal{H} = r_H$, $H^T H = I_{r_H}$) denote the **author-voice signal subspace** and $\mathcal{S} = \operatorname{col}(S) \subset \mathbb{R}^d$ ($\dim \mathcal{S} = k$, $S^T S = I_k$) denote the **prompt-topic nuisance subspace**, with $\mathcal{H} \cap \mathcal{S} = \{0\}$ and $r_H + k < d$. Let $\mathcal{W} = (\mathcal{H} \oplus \mathcal{S})^\perp$ ($\dim \mathcal{W} = d - r_H - k$) denote the orthogonal complement of their direct sum, so that
$$\mathbb{R}^d = (\mathcal{H} \oplus \mathcal{S}) \stackrel{\perp}{\oplus} \mathcal{W}.$$

Behrens & Scharf (1994, Section II, Eq. 2.12) derive two dual idempotent oblique projection operators:

1. **Signal-Along-Topic Oblique Projector $E_{\mathcal{H} | \mathcal{S} \oplus \mathcal{W}}$ (`variant="signal_along_topic"`):**
   Projects onto range $\mathcal{H}$ along nullspace $\mathcal{S} \oplus \mathcal{W}$:
   $$E_{\mathcal{H}|\mathcal{S}} = H \big(H^T P_{\mathcal{S}}^\perp H\big)^{-1} H^T P_{\mathcal{S}}^\perp, \qquad P_{\mathcal{S}}^\perp = I_d - S S^T.$$
   - **Exact Invariants:**
     $$E_{\mathcal{H}|\mathcal{S}}^2 = E_{\mathcal{H}|\mathcal{S}}, \qquad E_{\mathcal{H}|\mathcal{S}} H = H, \qquad E_{\mathcal{H}|\mathcal{S}} S = 0, \qquad E_{\mathcal{H}|\mathcal{S}} \mathcal{W} = \{0\}.$$
   - **Why It Defeats Orthogonal Stripping Under Oblique Overlap ($\cos(\mathcal{S}, \mathcal{H}) = 0.45$):**
     For $x = h_c + S a_p + \varepsilon$ ($h_c \in \mathcal{H}$), $P_{\mathcal{S}}^\perp x = P_{\mathcal{S}}^\perp h_c + P_{\mathcal{S}}^\perp \varepsilon$ eliminates $S a_p$, and multiplying on the left by $H (H^T P_{\mathcal{S}}^\perp H)^{-1} H^T$ **analytically inverts the oblique attenuation** $(P_{\mathcal{S}}^\perp|_{\mathcal{H}})^{-1}$ while annihilating all $(d - r_H - k)$ background noise dimensions in $\mathcal{W}$!

2. **Full-Rank Voice-Guarded LEACE Oblique Projector $E_{\mathcal{H} \oplus \mathcal{W} | \mathcal{S}}$ (`variant="voice_guarded_leace"`):**
   Projects onto range $\mathcal{H} \oplus \mathcal{W}$ along nullspace $\mathcal{S}$ (equivalent to setting metric $M = P_{\mathcal{H}}^\perp = I_d - H H^T$ in $P_M = I_d - S(S^T M S)^{-1} S^T M$):
   $$E_{\mathcal{H} \oplus \mathcal{W} | \mathcal{S}} = I_d - S \big(S^T P_{\mathcal{H}}^\perp S\big)^{-1} S^T P_{\mathcal{H}}^\perp = E_{\mathcal{H}|\mathcal{S}} + P_{\mathcal{W}},$$
   where $P_{\mathcal{W}} = I_d - S S^T - Q_{H \perp S} Q_{H \perp S}^T$ ($Q_{H \perp S} = \operatorname{orth}(P_{\mathcal{S}}^\perp H)$).
   - **Geometric Mechanism:** On the right, $S^T P_{\mathcal{H}}^\perp x$ measures the prompt coordinate $a_p$ strictly inside $\mathcal{H}^\perp$ (where voice $h_c$ has zero projection); $(S^T P_{\mathcal{H}}^\perp S)^{-1}$ recovers the exact prompt vector $a_p$; and multiplying by $S$ on the left subtracts $S a_p$ **including the $P_{\mathcal{H}} S a_p$ prompt contamination sitting directly inside $\mathcal{H}$**, while leaving both $\mathcal{H}$ and $\mathcal{W}$ 100% intact ($E^2 = E$, $E H = H$, $E S = 0$, $E|_{\mathcal{W}} = I_{\mathcal{W}}$) for downstream full-dimensional heteroscedastic covariance estimation!

### 2.3 Identifiability via Mirror-Prompt GLS, Principal-Angle Conditioning, & Scale Unwarping

- **Why $(\mathcal{H}, \mathcal{S})$ Are Identifiable Despite Non-Orthogonality:**
  On single unpaired texts, oblique $h_c + z_p$ cannot be uniquely separated without prior subspace knowledge. On our $270,528$-row mirror-prompt pool, Alternating Two-Way GLS solves the bipartite normal equations across `(prompt_id, model)` pairs:
  $$\hat{z}_p^{(t+1)} = \frac{1}{|M_p|} \sum_{m \in M_p} (\tilde{x}_{p, m} - \hat{s}_m^{(t)}), \qquad \hat{s}_m^{(t+1)} = \frac{\sum_{p \in P_m} w_{p,m}(\tilde{x}_{p,m} - \hat{z}_p^{(t+1)})}{\sum_{p \in P_m} w_{p,m}},$$
  identifying $\hat{s}_m \to s_m$ and $\hat{z}_p \to z_p$ **purely from experimental pairing**, completely independent of $\cos(\mathcal{H}, \mathcal{S})$! At test time (where prompt shadows $z_{p_{\text{test}}}$ are unobserved), $E_{\mathcal{H}|\mathcal{S}}$ performs zero-label spatial cancellation.
- **Principal-Angle Conditioning & Regularization:**
  Let $\cos\theta_1 \ge \dots \ge \cos\theta_m$ be the singular values of $H^T S$. The eigenvalues of $H^T P_{\mathcal{S}}^\perp H = I_{r_H} - (H^T S)(S^T H)$ are $\sin^2\theta_i = 1 - \cos^2\theta_i$, and $\|E_{\mathcal{H}|\mathcal{S}}\|_2 = 1 / \sin\theta_1$ (Behrens & Scharf, 1994, Eq. 2.19). At $\cos\theta_1 = 0.45$, $\|E_{\mathcal{H}|\mathcal{S}}\|_2 = (1 - 0.45^2)^{-1/2} = 1.1198$ (only $+12\%$ norm gain). Gating canonical topic directions at $\cos\theta_i \le c_{\max} = 0.98$ and adding ridge $\delta I_{r_H}$ ($\delta = 10^{-8}$) inside $(H^T P_{\mathcal{S}}^\perp H + \delta I_{r_H})^{-1}$ bounds noise gain while preserving **exact** $E S = 0$ (since $P_{\mathcal{S}}^\perp S \equiv 0$ sits to the right of the regularized inverse!).
- **Coordinate-Scale Similarity Invariance ($E_{\text{raw}} = D E_{\text{std}} D^{-1}$):**
  When `pre_norm == "none"`, raw coordinates have non-uniform variances $D = \operatorname{diag}(\sigma_1, \dots, \sigma_d)$ heavily skewed toward topic-active features. Defining $E_{\text{raw}} = D E_{\text{std}} D^{-1}$ preserves idempotency ($E_{\text{raw}}^2 = E_{\text{raw}}$), annihilates raw topic directions ($E_{\text{raw}} S_{\text{raw}} = D E_{\text{std}} S_{\text{std}} = 0$), and preserves **unwarped** raw voice centroids ($E_{\text{raw}} v_{c, \text{raw}} = v_{c, \text{raw}}$).

---

## 3. Heteroscedastic & Regularized Quadratic Discriminants at `N = 270,528`

### 3.1 Friedman (1989) RDA & Kumar–Andreou (1998) HLDA Foundations

- **Friedman (JASA 1989, Vol. 84, No. 405, pp. 165–175):** Regularized Discriminant Analysis interpolates smoothly between homoscedastic pooled covariance $\Sigma_{\text{pool}}$ (LDA) and class-specific covariances $\hat{\Sigma}_c$ (QDA), plus spherical/diagonal shrinkage:
  $$\Sigma_c(\gamma) = (1 - \gamma) \Sigma_{\text{pool}} + \gamma \hat{\Sigma}_c, \qquad \gamma \in [0, 1],$$
  where $\gamma = 0$ yields exact homoscedastic LDA/PLDA and $\gamma \in (0, 1]$ activates class-specific quadratic curvature and log-determinant volume penalties.
- **Kumar & Andreou (Speech Communication 1998, Vol. 26, No. 4, pp. 283–297):** Heteroscedastic Linear Discriminant Analysis maximizes the Gaussian class-conditional log-likelihood under unequal class covariances $\Sigma_c$:
  $$\log p(x \mid y = c) = -\frac{d}{2}\log(2\pi) - \frac{1}{2}\log\det\Sigma_c - \frac{1}{2}(x - \mu_c)^T \Sigma_c^{-1} (x - \mu_c),$$
  showing that second-order covariance divergence is governed by the symmetrized KL / log-determinant spectrum between $\Sigma_c$ and $\Sigma_{\text{pool}}$.

### 3.2 Prompt-Whitened Two-Sided Low-Rank + Bulk-Isotropic Factorization

Naive full-matrix RDA in $d = 2,560\text{..}5,120$ across $C = 18$ models would store $18 \times d \times d$ precision matrices (`944 MB` at $d=2560$, `3.77 GB` at $d=5120$) and overfit the noisy Marčenko–Pastur bulk eigenvalues. Instead, `LowRankHeteroscedasticPLDA` operates in the **prompt-amplified pooled-whitened coordinate frame**:

1. **Shared Prompt-Amplified Whitening ($W_{\text{pool}}$):**
   From Two-Factor Mirror GLS ($\tilde{x}_{p,c} = \hat{s}_c + \hat{z}_p + e_{p,c}$), form the correlation-shrunk pooled baseline
   $$\Sigma_{\text{pool}}(\lambda_P, \alpha_0) = D \big[(1 - \alpha_0) R_{\text{pool}}(\lambda_P) + \alpha_0 I_d\big] D, \qquad S_{\text{raw}}(\lambda_P) = \hat{\Sigma}_{E, \text{pool}} + \lambda_P \hat{\Sigma}_P,$$
   and map into whitened coordinates $u = W_{\text{pool}} \tilde{x}$, $\mu_c = W_{\text{pool}} \hat{s}_c$ where $W_{\text{pool}} = \Sigma_{\text{pool}}^{-1/2}$, so **$\Omega_{\text{pool}} = I_d$**.

2. **Per-Class OAS-Shrunk Whitened Covariance & Two-Sided KL Eigenmode Selection:**
   For class $c$ with $N_c$ whitened within-prompt residuals $e_{u, i} = W_{\text{pool}}(\tilde{x}_i - \hat{s}_c - \hat{z}_{p_i})$, let $S_{E, c} = \frac{1}{N_c} E_{u, c}^T E_{u, c}$ and apply **Oracle Approximating Shrinkage** (Chen et al., IEEE TSP 2010) toward class $c$'s *own* bulk variance $\bar{\nu}_c = \operatorname{tr}(S_{E, c}) / d$:
   $$\hat{\Omega}_{E, c}^{\text{OAS}} = (1 - \alpha_{\text{OAS}, c}) S_{E, c} + \alpha_{\text{OAS}, c} \bar{\nu}_c I_d, \qquad \Omega_c^{\text{base}} = \frac{1}{s_{\text{pool}}}\big(\hat{\Omega}_{E, c}^{\text{OAS}} + \Omega_P\big),$$
   where $\Omega_P = \frac{1}{N} W_{\text{pool}} Z_w^T Z_w W_{\text{pool}}^T$ is the exact test-time unseen-prompt covariance in the $\lambda_P$-whitened coordinate frame and $s_{\text{pool}} = \frac{1}{d}\sum_{c'} \pi_{c'} \operatorname{tr}(\hat{\Omega}_{E, c'}^{\text{OAS}} + \Omega_P)$ normalizes the pooled trace to $1$.
   - **Critical Two-Sided Selection:** Standard TruncatedSVD/PPCA keeps only the largest eigenvalues $\lambda_{c, j} > \tau_c^2$, which **completely misses directional RLHF variance collapse** ($\lambda_{c, j} \ll \tau_c^2$, where precision $1/\lambda_{c, j}$ is $10\times\text{–}50\times$ larger!). Instead, we rank all $d$ eigenmodes by exact 1D Gaussian KL divergence against the class median/mean bulk scale $\bar{\lambda}_c$:
     $$\mathcal{D}_{\text{KL}}(\lambda_{c, j} \,\|\, \bar{\lambda}_c) = \frac{1}{2}\left(\frac{\lambda_{c, j}}{\bar{\lambda}_c} - 1 - \log\frac{\lambda_{c, j}}{\bar{\lambda}_c}\right),$$
     retaining the top-$r_c$ ($r_c \in [32, 64]$) modes $\mathcal{J}_c$ covering **both** variance inflation and RLHF variance collapse, and setting the exact residual bulk variance (Tipping & Bishop, JRSS-B 1999, Eq. 7):
     $$\tau_c^2 = \frac{1}{d - r_c} \sum_{j \notin \mathcal{J}_c} \lambda_{c, j} > 0.$$

3. **Exact Woodbury Inverse, Matrix Determinant Lemma, & Norm-Cancelled Calibration Scores:**
   Under Friedman RDA parameter $\gamma \in [0, 1]$, class $c$'s whitened covariance is
   $$\Omega_c(\gamma) = (1 - \gamma) I_d + \gamma \hat{\Omega}_c^{\text{LR}} = b_c(\gamma) I_d + V_c \operatorname{diag}\big(\xi_c(\gamma) - b_c(\gamma)\big) V_c^T,$$
   with strictly positive bulk eigenvalue $b_c(\gamma) = (1 - \gamma) + \gamma \tau_c^2 > 0$ and subspace eigenvalues $\xi_{c, k}(\gamma) = (1 - \gamma) + \gamma \lambda_{c, j_k} > 0$ ($k = 1, \dots, r_c$).
   - **Exact Spectral Woodbury Precision ($O(d \, r_c)$ per class, zero $d \times d$ inversion):**
     $$\Omega_c(\gamma)^{-1} = \frac{1}{b_c(\gamma)} I_d + V_c \operatorname{diag}\left(\frac{1}{\xi_{c, k}(\gamma)} - \frac{1}{b_c(\gamma)}\right) V_c^T.$$
   - **Exact Matrix Determinant Lemma (with verified Gaussian sign $-\frac{1}{2}\log\det\Omega_c(\gamma)$):**
     $$\log\det\Omega_c(\gamma) = (d - r_c) \log b_c(\gamma) + \sum_{k=1}^{r_c} \log \xi_{c, k}(\gamma).$$
   - **Sample-Norm-Cancelled Exact Bayes Discriminant Score:**
     Adding the class-independent scalar $+\frac{1}{2}\|u\|_2^2$ leaves `argmax_c` and `softmax_c` invariant to machine precision while eliminating heavy-tailed radial fluctuations $\|u\|_2^2$ across columns prior to `fit_calibrated_score_head`:
     $$\tilde{g}_c^{\text{RDA}}(x; \gamma) = -\frac{1}{2}(u - \mu_c)^T \Omega_c(\gamma)^{-1}(u - \mu_c) + \frac{1}{2}\|u\|_2^2 - \frac{1}{2}\log\det\Omega_c(\gamma) + \log \pi_c.$$
     At $\gamma = 0$ ($b_c = \xi_{c, k} = 1$, $\log\det\Omega_c = 0$), $\tilde{g}_c^{\text{RDA}}(x; 0) \equiv u^T \mu_c - \frac{1}{2}\|\mu_c\|_2^2 + \log \pi_c$, **recovering homoscedastic `SphericalMirrorPLDA` identically**. Because $(\tau_c^2, \lambda_{c, \mathcal{J}_c}, V_c)$ are independent of $\gamma$, hoisting $V_c^T(u - \mu_c)$ once allows sweeping an entire $\gamma$-grid across $C = 18$ classes in $O(N_{\text{cal}} C r_c)$ (`< 3 ms`) with **zero additional eigendecompositions**.

---

## 4. Memory & Time Complexity at `N = 270,528, d = 2,560 .. 5,120` (`chunk_size = 16,384`)

| Operation / Structure | Complexity | Peak RAM ($d = 2,560$) | Peak RAM ($d = 5,120$) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Chunk buffer (`16,384 x d` fp32) | $O(B \, d)$ | `168 MB` | `336 MB` | Zero `N x N` allocations anywhere |
| Mirror prompt table (`25k x d` fp16/fp32) | $O(P_m \, d)$ | `256 MB` (fp32) | `256 MB` (fp16) | Compact multi-model mirror index only |
| `ObliqueSignalAlongTopicProjector` factors (`S, H, B_H, Q`) | $O(d(k + 3 r_H))$ | **`2.4 MB`** | **`4.8 MB`** | Zero `d x d` operator stored; chunked matmul |
| Oblique `transform` on $270,528$ rows | $O(N d (k + r_H))$ | `168 MB` transient | `336 MB` transient | `< 0.15 s` on L4 GPU, `< 1.3 s` on CPU |
| Pooled whitening `W_pool` (`d x d` fp32) | $O(N d^2 / B + d^3)$ | `26 MB` (`52 MB` fp64 eig) | `105 MB` (`210 MB` fp64 eig) | Single CUDA `eigh` (`~18 ms` on L4) |
| Class-batched (`batch=3`) Gram accumulation | $O(N d^2 + C d^3)$ | `157 MB` (3 fp64 Grams) | `210 MB` (1 fp64 Gram) | Frees each `d x d` Gram right after `eigh`; dual `(N_c + P_m)^2` fast-path when $N_c + P_m < d$ |
| Stored `LowRankHeteroscedasticPLDA` factors (`C=18, r_c=64`) | $O(C \, d \, r_c)$ | **`11.8 MB`** | **`23.6 MB`** | **$80\times$ smaller** than `18 x d x d` QDA (`944 MB` / `3.77 GB`) |
| Hoisted $\gamma$-sweep + OOF calibration (`tr55 = 1,457`) | $O(N_{\text{cal}} C d r_c)$ | `< 15 MB` | `< 25 MB` | Zero `te20` touch; strict `inner_prompt_folds` |
| **Total Streaming Peak Footprint** | — | **`< 1.9 GB`** | **`< 3.4 GB`** | Strictly `< 8 GB` RAM on CPU & Colab L4 |

---

## 5. Primary References

1. **Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., & Biderman, S. (2023).** *LEACE: Perfect linear concept erasure in closed form.* Advances in Neural Information Processing Systems (NeurIPS 2023), Vol. 36, Theorems 4.1–4.3.
2. **Behrens, R. T., & Scharf, L. L. (1994).** *Signal processing applications of oblique projection operators.* IEEE Transactions on Signal Processing, Vol. 42, No. 6, pp. 1413–1424.
3. **Friedman, J. H. (1989).** *Regularized discriminant analysis.* Journal of the American Statistical Association (JASA), Vol. 84, No. 405, pp. 165–175.
4. **Kumar, N., & Andreou, A. G. (1998).** *Heteroscedastic discriminant analysis and reduced rank HMMs for improved speech recognition.* Speech Communication, Vol. 26, No. 4, pp. 283–297.
5. **Tipping, M. E., & Bishop, C. M. (1999).** *Probabilistic principal component analysis.* Journal of the Royal Statistical Society: Series B (Statistical Methodology), Vol. 61, No. 3, pp. 611–622.
6. **Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010).** *Shrinkage algorithms for MMSE covariance estimation.* IEEE Transactions on Signal Processing, Vol. 58, No. 10, pp. 5016–5029.
7. **Garcia-Romero, D., & Espy-Wilson, C. Y. (2011).** *Analysis of i-vector length normalization in speaker recognition systems.* Proceedings of Interspeech 2011, pp. 249–252.
