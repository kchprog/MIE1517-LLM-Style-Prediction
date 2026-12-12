# Final Report: Stats & Points to Add (Zero Prose)

*(Strict stats-only reference: facts, tables, equations, figure tags, and APA 7th citations. Zero prose, zero em dashes.)*

---

## 0. Intro: Points to Add
- **Scope:** 18-class, 6-lab closed-set passive LLM authorship attribution (`name-that-llm`); no target API access.
- **Core bottlenecks to flag:**
  1. Prompt-topic dominance in raw LLM hidden states (raw `L5` unseen-val 2D PCA EVR = `16.2%`, clustered by prompt).
  2. Intra-lab sibling overlap (6-lab AUROC = `0.960` vs. 18-class argmax = `57.2%`).
- **Headline stat progression:** Word TF-IDF `26.2%` $\to$ Char TF-IDF `32.9%` $\to$ Frozen `Qwen3-8B-Base` `L5` Linear `39.6%` $\to$ `7.9k` Mirror-SupCon `45.2%` $\to$ 4-Expert OOF Calibrated MoE `49.0%` (`0.934` AUROC) $\to$ Single-Backbone `182k` Shrinkage LDA **`57.2%`** (`10.3×` chance, `0.952` AUROC, `0.960` lab AUROC).
- **AI-use disclosure (1 sentence in intro):** State transparently that LLMs were used (as permitted by course policy) for conceptual exploration, Socratic checks, literature mapping, and code/figure scaffolding (full log + transcripts in `docs/ai_use_disclosure.md`), while all report prose is human-written with zero AI-generated text.

---

## 1. Dataset & Split Stats
- **Real set (`train.csv`):** `2,699` passages, `18` models, `6` labs (`Anthropic: 5`, `OpenAI: 5`, `Google: 4`, `Z.ai/GLM: 2`, `Moonshot/Kimi: 1`, `Alibaba/Qwen: 1`), `~150` prompts (`~1` response/model/prompt), `40-250` words (`230-1,900` chars).
- **Split:** 75/25 `GroupShuffleSplit(random_state=42)` grouped by `prompt_id` $\to$ `2,015` train / `684` unseen-prompt val (`38` unseen prompts). All scalers, PCA, PLS, LDA, and OOF routers fit without touching `va_idx`.
- **Passage-length gradient (5-fold Char TF-IDF OOF, `N=2,699`, Fig. `21`, `28`):**
  - Q1 `(230, 429]` (`n=678`, avg `346.1`): `0.264`
  - Q2 `(429, 670]` (`n=673`, avg `540.0`): `0.305`
  - Q3 `(670, 1027]` (`n=673`, avg `836.9`): `0.361`
  - Q4 `(1027, 1900]` (`n=675`, avg `1299.6`): `0.390` (`+12.6 pp` Q1 $\to$ Q4; motivates `MAX_LEN = 512` over `128`).
- **Auxiliary Community Open Pool (`ntl_open_pool.parquet`):** `237,743` raw $\to$ `kimi-k3` (`gen_reasoning=="high"`) + `(prompt_canon, model)` dedup by max `match_weight`. Tiers: `4,500` (`250/label`), `7,956` (`442 × 18` complete mirrors), `45k` ($\ge 16$/p), `100k` ($\ge 12$/p), `182,226` full deduped (`92` shards).
- **Chance baselines:** `0.0556` (18-class bal acc), `0.1667` (6-lab bal acc), `0.5000` (OvR AUROC).

---

## 2. Tabulated Results (`2,015` Train / `684` Unseen-Prompt Val, `MAX_LEN = 512`)

### Table A: Main Progression
| Model / Stage | Pool | Raw Dim $\to$ Head | 18-Bal Acc | 18-AUROC | 6-Lab Bal | 6-Lab AUROC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Chance Baseline | - | - | `0.0556` | `0.5000` | `0.1667` | `0.5000` |
| `lm_head` Logit Stats (Linear) | `0` | `12 -> 18` | `0.1272` | `0.6650` | `0.2561` | `0.6725` |
| Stylometrics Only (Linear) | `0` | `21 -> 18` | `0.2383` | `0.7925` | `0.3943` | `0.8143` |
| Naive Word TF-IDF (`1-2g`, LogReg) | `0` | `37,656 -> 18` | `0.2617` | `0.8218` | `0.4274` | `0.8505` |
| Char TF-IDF (`1-5g`, 200k, LogReg) | `0` | `114,220 -> 18` | `0.3289` | `0.8575` | `0.4511` | `0.8856` |
| `Qwen3-0.6B` Base / Inst / Diff (`L4`, 128t) | `0` | `1,024 -> 18` | `0.3465` / `0.3216` / `0.2807` | - | - | - |
| `Qwen3-8B-Base` Linear (`L5` / `L13` / `L23` / `L36`) | `0` | `4,096 -> 18` | `0.3962` / `0.3392` / `0.3830` / `0.3202` | `0.8858` / `0.8451` / `0.8742` / `0.8478` | `0.6092` / `0.5511` / `0.5879` / `0.5375` | `0.9004` / `0.8618` / `0.8923` / `0.8852` |
| Mode-B Multi-Depth Concat (PLS / E2E MLP) | `0` | `40,982 -> 16/128` | `0.3874` / `0.3977` | `0.8911` / `0.8953` | `0.5803` / `0.6044` | `0.9127` / `0.9180` |
| `L5` `128->32` MLP (Scratch / `Pool4.5k->Real`) | `0` / `4.5k` | `4,096 -> 128 -> 32` | `0.4225` / `0.4313` | `0.8993` / `0.9168` | `0.6522` / `0.6577` | `0.9224` / `0.9382` |
| Late Fusion: 2 Basic Linear Probes (`0.6 L5 + 0.4 L23`) | `0` | `36` probs | `0.4357` | `0.9011` | `0.6173` | `0.9160` |
| Whitened PCA-256 (`L5+L23`, SupCon) | `7.9k` | `256 -> 256 -> 32` | `0.4137` | `0.9069` | `0.4980` | `0.9255` |
| Sib-Mirror-SupCon: Stage 1 Frozen `h_256` MLP | `7.9k` | `4,108 -> 256` | `0.3070` | `0.8830` | `0.4932` | `0.9050` |
| Sib-Mirror-SupCon: Stage 2b (`L5` / `8k` Concat / `L5+L23` Late) | `7.9k` | `4k` / `8k` / `36` | `0.4444` / `0.4313` / `0.4518` | `0.9094` / `0.9108` / `0.9207` | `0.6224` / `0.6094` / `0.6200` | `0.9314` / `0.9277` / `0.9363` |
| Shrinkage LDA (`L5` / `L23` / `L5+L23` Late) | `7.9k` | `4,096 -> 18` | `0.4459` / `0.4371` / `0.4678` | `0.9020` / `0.9171` / `0.9270` | `0.6559` / `0.6414` / `0.6805` | `0.9141` / `0.9296` / `0.9397` |
| **4-Expert Frozen MoE (8-Param OOF Blend)** | `7.9k` | `72` probs (`8` params) | **`0.4898`** | **`0.9339`** | **`0.6807`** | **`0.9468`** |
| 4-Expert Input-Conditioned Router / PLS / Meta-LR | `7.9k` | `12` meta / `72 -> 16` | `0.4883` / `0.4678` / `0.4737` | `0.9253` / `0.9255` / `0.9303` | `0.6616` / `0.6419` / `0.6296` | `0.9357` / `0.9421` / `0.9454` |
| Truncated `L0..6` QLoRA (`r=8`, 4ep, 256t): Head / `+LDA` / 5-Exp | `7.9k` | `1.28M` LoRA | `0.3216` / `0.3787` / `0.4942` | `0.8834` / `0.8967` / `0.9367` | `0.4895` / `0.5987` / `0.6732` | `0.9019` / `0.9212` / `0.9500` |
| Full-Mirror QLoRA (`r=16`, 5ep, 384t): Head / `+LDA` / Self / Hybrid | `7.9k` | `2.56M` LoRA | `0.2792` / `0.4108` / `0.4240` / `0.5073` | `0.8644` / `0.9002` / `0.9092` / `0.9342` | `0.4564` / `0.6048` / `0.5807` / `0.6899` | `0.8775` / `0.9136` / `0.9205` / `0.9443` |
| `Full182k` Mirror-SupCon (`L5` / `L23` / `0.6 L5 + 0.4 L23`) | `182k` | `4,096 -> 512 -> 32` | `0.4137` / `0.4883` / `0.4898` | `0.9143` / `0.9269` / `0.9343` | `0.5954` / `0.6309` / `0.6254` | `0.9214` / `0.9340` / `0.9401` |
| **`Full182k` Shrinkage LDA (`0.4 L5 + 0.6 L23`, Champion)** | **`182k`** | **Single Frozen LLM (`36` probs)** | **`0.5716`** | **`0.9520`** | `0.6748` *(`L23`: `0.6978`)* | **`0.9600`** |

### Table B: Depth-vs-Data Inversion (`L5` vs. `L23` Bal Acc, Fig. `22`)
| Data Scale | Method | `L5` (~14%) | `L23` (~65%) | Delta (`L23 - L5`) |
| :--- | :--- | :---: | :---: | :---: |
| `2k` (Real only) | Linear Probe | **`0.3962`** | `0.3830` | `-1.32 pp` |
| `7.9k` + Real | Shrinkage LDA | **`0.4459`** | `0.4371` | `-0.88 pp` |
| `45k` + Real | Shrinkage LDA | `0.4854` | **`0.5351`** | **`+4.97 pp`** |
| `100k` + Real | Shrinkage LDA | `0.5044` | **`0.5629`** | **`+5.85 pp`** |
| `182k` + Real | Shrinkage LDA | `0.4912` | **`0.5526`** | **`+6.14 pp`** |
| `182k` + Real | Mirror-SupCon | `0.4137` | **`0.4883`** | **`+7.46 pp`** |

### Table C: Unseen-Val Geometry & Topic Removal (`N = 684`, Fig. `06`, `07`, `09`, `03b`)
| Space | PC1 / PC2 / PC3 EVR | 2D / 3D EVR | `pos_cos` | `mir_cos` (`mir_gap`) | `sib_mir_cos` (`sib_gap`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw Frozen `L5` (`4,096-D`) | `10.4% / 5.9% / 4.8%` | `16.2% / 21.0%` | - | - | - |
| `Pool7.9k` Sib-Mirror-SupCon `L5` (`32-D`) | `40.5% / 25.6% / 13.1%` | `66.0% / 79.2%` | `0.895` | `0.636` (`+0.259`) | `0.921` (`-0.025`) |
| `Pool7.9k` Agg. Margin `L5` / `L23` (`m=0.50`) | - | - | `0.762` / `0.811` | `0.536` (`+0.226`) / `0.577` (`+0.235`) | `0.795` (`-0.033`) / `0.821` (`-0.009`) |
| `Pool7.9k` Shrinkage LDA `L5` (`18-D`) | `70.2% / 18.1% / 2.5%` | **`88.3% / 90.8%`** | - | - | - |
| `Full182k` Mirror-SupCon `L23` (`32-D`) | - | - | `0.801` | `0.458` (**`+0.343`**) | `0.705` (**`+0.096`**) |

---

## 3. Auxiliary Diagnostic Stats
- **Prediction disagreement (orthogonality):**
  - `Qwen L5` Linear vs. `Char TF-IDF`: **`65.6%`** val disagreement.
  - `Qwen L5` vs. `Qwen L23`: **`50.3%`** val disagreement.
- **Top 10 stylometric features (`N=2,015` train ANOVA $F$-stat):** `em_dash_rate` (`70.9`), `word_len_mean` (`31.0`), `colon_rate` (`21.9`), `word_len_std` (`17.8`), `semicolon_rate` (`15.5`), `quote_rate` (`14.3`), `sent_len_mean` (`11.2`), `mattr_30` (`9.5`), `mattr_50` (`8.8`), `sent_len_std` (`8.6`); `MATTR-30/50 > raw TTR`.
- **OOF 8-param calibrated router (`7.9k` MoE):** `w = [L5: 0.168, L23: 0.255, TF-IDF: 0.427, Style: 0.149]`, `T = [L5: 0.696, L23: 0.728, TF-IDF: 0.483, Style: 0.606]`.
- **Input-conditioned router length shift (`va_idx`):**
  - Short ($\le$ median len): `[L5: 0.099, L23: 0.181, TF-IDF: 0.604, Style: 0.116]`.
  - Long ($>$ median len): `[L5: 0.195, L23: 0.229, TF-IDF: 0.477, Style: 0.100]`.
- **Zero-shot pool transfer (`4.5k` `pool_only` MLP):** `0.3406` bal acc (vs. `0.3289` real-trained Char TF-IDF).
- **Champion (`Full182k` Shrinkage LDA) recall & confusion (Fig. `16b`, `17b`):**
  - Top-$k$ recall ($k = 1\dots 5$): `[57.2%, 76.6%, 87.1%, 93.4%, 95.9%]`.
  - Lab-block hit rate: **`82.5%`** inside true lab block (`17.5%` cross-lab miss).
  - 5-fold Char TF-IDF per-class F1 extremes: highest `gemini-3.1-pro-preview` (`0.641`), `claude-opus-5` (`0.483`), `claude-opus-4-6` (`0.469`), `gpt-6-astra` (`0.444`); lowest `claude-fable-5` (`0.142`), `glm-5.3` (`0.165`), `gpt-5.6-sol` (`0.179`); `gemini-flash` trio `>160` intra-lab errors.
- **32-passage live demo sample (`08_attribution_demo.gif`, 4-Expert MoE):** `16/32` (`50.0%`) exact model, `9/32` (`28.1%`) intra-lab sibling (`25/32 = 78.1%` lab), `7/32` (`21.9%`) cross-lab miss.
- **Hardware / compute stats:** RTX 5070 (`12 GB` VRAM, CUDA 12.8); `Full182k` extraction = `92` cached shards (4-bit NF4); Full-Mirror QLoRA (`r=16`, `2.56M` params, `0.143%`, `MAX_LEN=384`) = `6.56 GB` peak VRAM, `25.3 min`.
- **Key limitations to note:** single 75/25 split (binomial SE $\approx \pm 1.9\text{ pp}$ at $n=684$); 4-bit NF4 extraction; pool routing/label noise (`gemini-3.7/3.8`); closed-set rank $C-1=17$ for LDA (vs. open-set capability for SupCon).

---

## 4. Typeset Math (Ready to Drop In)

- **Metrics & Sibling-Clique Theoretical Bound (6 labs $\times$ 3 random siblings):**
  $$\mathrm{BalAcc}_{18} = \frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}, \qquad P(\mathrm{lab}=g \mid x) = \sum_{m \in \mathcal{M}_g} P(\mathrm{model}=m \mid x)$$
  $$\mathbb{E}[\mathrm{BalAcc}_{18}] = \frac{1}{3} \approx 33.3\%, \qquad \mathbb{E}[\mathrm{AUROC}_{\mathrm{OvR}}] = \frac{15}{17}(1.0) + \frac{2}{17}(0.5) = \frac{16}{17} \approx 0.9412$$
- **Anisotropy Decomposition:**
  $$h \approx \underbrace{h_{\text{topic}}}_{\text{high var}} + \underbrace{h_{\text{lab}}}_{\text{mid var}} + \underbrace{h_{\text{sibling}}}_{\text{low var}}$$
- **Stylometrics (`MATTR-w`) & `lm_head` Curvature ($z_t$):**
  $$\mathrm{MATTR}_w(x) = \frac{1}{L-w+1}\sum_{t=1}^{L-w+1}\frac{|\{x_t,\dots,x_{t+w-1}\}|}{w}, \qquad z_t = \frac{\log p(x_t \mid x_{<t}) + H_t}{\sigma_t}$$
- **Residual Block Delta & Base-vs-Instruct Orthogonal Shift:**
  $$\Delta h_t^{(\ell)} = h_t^{(\ell)} - h_t^{(\ell-1)}, \qquad \delta_\ell^\perp = \delta_\ell - (\delta_\ell^\top \hat{h}_{\text{Base}})\,\hat{h}_{\text{Base}}$$
- **PCA Whitening (Negative Control) vs. Multiclass PLS-DA:**
  $$x_{\text{PCA-white}} = \Lambda_k^{-1/2} U_k^\top (x - \bar{x}), \qquad \max_{\|w\|_2=1}\operatorname{Cov}(Xw,\, Yq) \quad (\mathrm{rank} \le C-1)$$
- **Ledoit-Wolf Shrinkage LDA (Champion):**
  $$\hat{\Sigma}_W = (1-\alpha^*)S_W + \alpha^*\frac{\operatorname{tr}(S_W)}{d}I_d, \qquad \max_w \frac{w^\top S_B w}{w^\top \hat{\Sigma}_W w}, \qquad h_{\text{white}} = \hat{\Sigma}_W^{-1/2} h$$
  $$s_c(h) = \mu_c^\top \hat{\Sigma}_W^{-1} h - \tfrac{1}{2}\mu_c^\top \hat{\Sigma}_W^{-1}\mu_c + \log \pi_c$$
- **Sibling-Weighted Mirror-SupCon + Margin Repulsion ($\mathbb{S}^{31}$):**
  $$\mathcal{L}_{\text{SibSupCon}} = -\frac{1}{|B|}\sum_{i\in B}\frac{1}{|P(i)|}\sum_{p\in P(i)}\log\frac{\exp(z_i^\top z_p/\tau)}{\sum_{a\neq i} w_{ia}\exp(z_i^\top z_a/\tau)} + \beta\,\frac{\sum_{(i,a)\in S_{\text{sib}}}\gamma_{ia}\max(0, z_i^\top z_a - m)^2}{\sum_{(i,a)\in S_{\text{sib}}}\gamma_{ia}}$$
  $$w_{ia} \in \{1.0,\; 2.0_{\text{mirror}},\; 2.5\text{-}4.0_{\text{sibling}},\; 4.0\text{-}8.0_{\text{sib\_mirror}}\}, \qquad \mathcal{L}_{\text{joint}} = \mathcal{L}_{\text{CE}} + \lambda\mathcal{L}_{\text{SibSupCon}}$$
- **OOF Temperature-Calibrated Fusion & Truncated QLoRA:**
  $$\operatorname{logits}(x) = \sum_{k=1}^K w_k\,\frac{\log \operatorname{clip}(p_k(x), 10^{-7}, 1)}{T_k}, \qquad W' = W_0^{(\text{NF4})} + \frac{\alpha}{r}BA$$

---

## 5. References (APA 7th Edition)

- Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y. (2024). Fast-DetectGPT: Efficient zero-shot detection of machine-generated text via conditional probability curvature. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2310.05130
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, 1597–1607. https://arxiv.org/abs/2002.05709
- Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type-token ratio (MATTR). *Journal of Quantitative Linguistics*, *17*(2), 94–100.
- crtproduction. (2026). *Name That LLM Open Pool* [Data set]. Kaggle. https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, *36*. https://arxiv.org/abs/2305.14314
- Dugan, L., et al. [verify full co-authors] (2024). RAID: A shared benchmark for robust evaluation of machine-generated text detectors. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)*.
- Emi, B., & Spero, M. (2024). *Technical report on the Pangram AI-generated text classifier*. arXiv. https://arxiv.org/abs/2402.14873
- Gao, L., Zhang, Y., Han, J., & Callan, J. (2021). Scaling deep contrastive learning batch size under memory limited setup. *Proceedings of the 6th Workshop on Representation Learning for NLP (RepL4NLP)*, 316–321. https://arxiv.org/abs/2101.06983
- Gunel, B., Du, J., Conneau, A., & Stoyanov, V. (2021). Supervised contrastive learning for pre-trained language model fine-tuning. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2011.01403
- Guo, H., et al. [verify full co-authors] (2024). BiScope: AI-generated text detection by checking memorization of preceding tokens. *Advances in Neural Information Processing Systems (NeurIPS)*.
- Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024). Spotting LLMs with Binoculars: Zero-shot detection of machine-generated text. *Proceedings of the 41st International Conference on Machine Learning (ICML)*. https://arxiv.org/abs/2401.12070
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2106.09685
- Hu, H.-G., Wang, X., Zhang, Y., Chen, Q., & Guan, Q. (2024). A comprehensive survey on contrastive learning. *Neurocomputing*, *610*, 128645.
- Kaggle. (2026). *Name That LLM* [Competition data set]. Kaggle. https://www.kaggle.com/competitions/name-that-llm
- Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020). Supervised contrastive learning. *Advances in Neural Information Processing Systems (NeurIPS)*, *33*, 18661–18673. https://arxiv.org/abs/2004.11362
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, *88*(2), 365–411.
- Su, J., Zhuo, T. Y., Wang, D., & Nakov, P. (2023). DetectLLM: Leveraging log rank information for zero-shot detection of machine-generated text. *Findings of the Association for Computational Linguistics: EMNLP 2023*, 12395–12412. https://arxiv.org/abs/2306.05540
- Tulchinskii, E., Kuznetsov, K., Kushnareva, L., Cherniavskii, D., Nikolenko, S., Burnaev, E., Barannikov, S., & Piontkovskaya, I. (2023). Intrinsic dimension estimation for robust detection of AI-generated texts. *Advances in Neural Information Processing Systems (NeurIPS)*, *36*. https://arxiv.org/abs/2306.04723
- Wang, T., & Isola, P. (2020). Understanding contrastive representation learning through alignment and uniformity on the hypersphere. *Proceedings of the 37th International Conference on Machine Learning (ICML)*, 9929–9939. https://arxiv.org/abs/2005.10242
- Xu, Y., et al. [verify full co-authors] (2024). Detecting subtle differences between human and model languages using spectrum of relative likelihood. *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.
- Xu, Y., et al. [verify full co-authors] (2025). Training-free LLM-generated text detection by mining token probability sequences. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2410.06072
- Xu, Z., & Zubiaga, A. (2025). *Understanding the effects of RLHF on the quality and detectability of LLM-generated texts*. arXiv. https://arxiv.org/abs/2503.17965
- Yu, X., et al. [verify full co-authors] (2024). Text fluoroscopy: Detecting LLM-generated text through intrinsic features. *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.
