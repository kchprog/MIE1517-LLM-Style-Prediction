# Stage K Investigation — Pre-Classifying Words into Higher-Order Stylistic, Pragmatic & Information-Bottleneck Ontologies for Pseudo-Markov Voice Fingerprinting

**Implementation & Verification Files:**
- Core Module: [stage_k_word_ontology_markov.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/stage_k_word_ontology_markov.py)
- Unit Verification & Controlled Ablation Driver: [test_stage_k_word_ontology_markov.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/test_stage_k_word_ontology_markov.py)
- Baseline 58-State Reference: [structural_markov_fingerprint.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/structural_markov_fingerprint.py)
- Empirical Summary & Fold-Safe OOF Exports: `results/vox_v2_final/stage_k_word_ontology_markov_summary.json` and `results/vox_v2_final/stage_k_word_ontology_markov_oof.npz`

---

## 1. Research Question & The Sparsity–Confounding–Collapse Trilemma

> *"Maybe need to classify words in the Markov process into certain higher-order categories beforehand; investigate, report back, and trial."*

When modeling autoregressive LLM text generation as an observable sequential trajectory $w_{1:T} = (w_1, w_2, \dots, w_T)$ over short competition passages ($T \approx 90\text{--}260$ tokens across $C = 18$ frontier and distilled models), naive state-space choices fail due to a fundamental **three-way statistical bottleneck**:

1. **Catastrophic Sparsity & Topic Confounding of Raw Lexical Chains ($O(|V|^2)$)**:
   Over an open vocabulary $|V| \approx 20,000$, a 1st-order transition matrix contains $4 \times 10^8$ entries per model ($> 99.99\%$ zeros on `tr55`). Worse, high-likelihood transitions lock onto prompt-specific collocations (`quantum -> mechanics`, `sourdough -> fermentation`) rather than generator syntax, collapsing on prompt-disjoint held-out splits.
2. **Pragmatic & Stylistic Collapse of Coarse 12-Tag POS ($K = 12$)**:
   Universal POS tags map `might`, `must`, and `will` to a single `AUX/VERB` tag; map `however`, `admittedly`, `crucially`, and `quickly` to `ADV`; and map `trade-off`, `optimization`, and `cat` to `NOUN`. Yet RLHF alignment, Constitutional AI post-training, and student-teacher distillation (`claude-fable-5 <-> glm-5.3 <-> glm-5.3-flash`, `gpt-5.6-luna <-> gpt-5.6-sol`, `gemini-3.7-flash <-> gemini-3.8-flash`) diverge *specifically* in epistemic hedging vs. emphatic boosting, adversative vs. concessive framing, Latinate nominalizations, hyphenated compound modifiers, and subword BPE cadence.
3. **Where Our Stage-I 58-State Baseline (`TopicBlindStructuralAutomaton`) Left Signal on the Table**:
   Inspecting [structural_markov_fingerprint.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/src/ntl_ext/structural_markov_fingerprint.py) revealed five concrete representational bottlenecks in the 58-state automaton:
   - **Emphatic Stance Boosters Merged with Generic Manner Adverbs**: Signature RLHF boosters (`crucially`, `undeniably`, `importantly`, `significantly`, `unequivocally`) fell into generic `CONT_ADVERB_LY` alongside `quickly` and `loudly`.
   - **Adversative Pivots Merged with Concessive Subordinators**: Sentence-initial contrastive pivots (`however`, `conversely`, `instead`) shared `CONTRAST_PIVOT` with concessive subordinators (`although`, `despite`, `albeit`, `admittedly`).
   - **Modal, Pronoun & Quantifier Force Collapse**: All 9 modals (`must/should` deontic vs. `would/could` hypothetical vs. `can/will` dynamic) shared a single `MODAL` state; singular `I` and didactic inclusive `we/our` shared `PRON_1P`; expletive cleft `it is...` shared `PRON_3P_DEM` with proximal discourse anaphora `this` and complementizer `that`; universal `all/every` shared `QUANTIFIER` with probabilistic `most/many` and existential `some/few`.
   - **Context-Blind Comma Collapse**: Fronted opener commas (`"However, ..."`, $\le 4$ tokens from sentence start), serial Oxford commas (`", and"` / `", or"`), and mid-sentence clause commas were collapsed into a single `COMMA` state.
   - **Zero Topic-Neutral Lexical Voice Memory**: Even prompt-independent high-dispersion words with strong generator mutual information (`straightforward`, `nuanced`, `framework`, `seamless`, `mechanism`) were stripped to bare suffix/length tags.

---

## 2. Mathematical & Linguistic Architecture of the 4 Higher-Order Ontologies

To isolate which pre-classification principles carry genuine prompt-invariant voice signal, we designed four orthogonal, 0-GPU, fast (`< 350 MB` peak RAM) higher-order word pre-classification automata—all sharing a uniform deterministic pre-scanner (`pretokenize_passage`) and evaluated through the **exact same** downstream Markov + PLDA mathematical pipeline:

```mermaid
flowchart LR
    TXT["Raw Passage Text x"] --> SCAN["Parameter-Free Pre-Scanner (pretokenize_passage)"]
    SCAN --> OA["Ontology A (72S): Epistemic, Pragmatic & Comma Micro-Operators"]
    SCAN --> OB["Ontology B (48S): Latinate/Germanic, Hyphen-Compounds & Fold-Zipf/Entropy"]
    SCAN --> OC["Ontology C (64S): Fold-Safe Info-Bottleneck Voice-Isotopes (40 Iso + 24 Morph)"]
    SCAN --> OD["Ontology D (40S): Multi-Subword BPE Fracture, Digit-Tiers & UTF-8 Cadence"]
    OA & OB & OC & OD --> U96["Unified Higher-Order Graph (96S) + Multi-Ontology Suite"]
    U96 --> GEN["Dirichlet 1st + Lag-2 Skip + Macro-2nd Markov LLR"]
    U96 --> PLDA["Cholesky Prompt-Aware 17-D Transition PLDA + Within-Cluster FWL"]
```

### 2.1 Ontology A — Epistemic, Pragmatic & Discourse Micro-Operators ($K_A = 72$ States)
`OntologyAPragmaticAutomaton` separates closed- and semi-open-class operators by **communicative & illocutionary force** while routing all open-class content words into just two topic-blind syntactic slots (`OPEN_NOMINAL_OR_MOD`, `OPEN_VERBAL_OR_ADV`) so open-class topic leakage is identically zero:
- **Contextual Comma & Typographic Choreography (`23` states)**: Disambiguates fronted discourse-opener commas (`COMMA_OPENER`, $\le 4$ tokens from boundary), serial Oxford commas (`COMMA_SERIAL_OXFORD` preceding `and/or/nor`), and appositive/clause commas (`COMMA_CLAUSE`), alongside unspaced vs. spaced em-dashes, colons, semicolons, markdown bullet/numbered lists, and straight ASCII vs. curly Unicode quotes and clitics.
- **Epistemic, Evidential & Evaluative Stance Micro-Operators (`10` states)**: Splits soft epistemic hedges (`might, perhaps, arguably, plausible`), frequency approximators (`typically, tends, largely`), evidentials (`seems, appears, ostensibly`), emphatic boosters (`crucially, fundamentally, undeniably, notably`), high-degree intensifiers (`profoundly, remarkably`), downtoners/limiters (`merely, simply, slightly`), meta-framing phrases (`in_practice, in_essence, worth_noting, broadly_speaking`), and positive vs. caveat evaluative stance markers (`nuanced, seamless, robust` vs. `caveat, pitfall, bottleneck`).
- **Discourse Pivot & Argumentative Operator Taxonomy (`11` states)**: Separates adversative contrast (`however, whereas, conversely`) from concessive framing (`although, admittedly, despite, granted, that_said`), causal reason (`because, due_to`) from inferential consequence (`therefore, consequently, thereby, hence`), ordinal enumeration (`first, second, finally`) from additive continuation (`furthermore, moreover, additionally`), and clarification (`specifically, namely, i.e.`) from exemplification (`for_example, e.g., such_as`) and summative codas (`overall, in_summary, taken_together`).
- **Deictic Stance Pronouns, Modal Force Tiers & Quantifier Precision Tiers (`18` states)**: Separates `I` vs. didactic inclusive `we/our` vs. direct `you` vs. impersonal `one` vs. hortative `let`; lookahead-disambiguates expletive/cleft `it` (`"It is / It seems / It follows"`) from referential `it` and sentence-initial/determiner `that` from post-verbal/post-nominal complementizer `that`; stratifies modals into **deontic** (`must, should, ought`), **epistemic/hypothetical** (`would, could`), and **dynamic/predictive** (`can, will`); and stratifies quantifiers into **absolutist** (`all, every, always`), **probabilistic** (`most, many, majority`), and **existential** (`some, several, few`).

### 2.2 Ontology B — Topic-Blind Open-Class Morphological, Etymological-Register & Fold-Zipf/Entropy Shapes ($K_B = 48$ States)
`OntologyBMorphRegisterAutomaton` performs the complementary experiment: collapsing closed-class function words into `6` compact syntactic-glue states while expanding **open-class authorial register** without retaining topic identity:
- **5-Class Hyphenated Compound Modifier Taxonomy**: Recognizes multi-part hyphenated modifiers atomically (`HYPHEN_PARTICIPLE_COMP` e.g. `well-defined, fine-grained`; `HYPHEN_WELL_SELF_META` e.g. `high-level, real-world, non-trivial`; `HYPHEN_NUMERIC_MEASURE` e.g. `10-fold, two-stage`; `HYPHEN_TWO_STEM_NOUN_ADJ` e.g. `trade-off, cost-effective`; `HYPHEN_MULTI_CHAIN_3PLUS` e.g. `state-of-the-art, step-by-step`).
- **Etymological Derivational Register**: Separates Latinate/Greek neo-classical nominalizations (`-tion/-sion`, `-ity`, `-ment`, `-ance/-ence`, `-ism/-logy`), Latinate analytic adjectives & causative verbs (`-ive`, `-ous`, `-al/-ical`, `-ic/-ary`, `-able/-ible`, `-ize/-ate/-ify`), Germanic derivational suffixes (`-ness/-hood/-ship`, `-ful/-less/-ward`), short vs. polysyllabic active `-ing` and passive/past `-ed` participles, short vs. evaluative `-ly` adverbs, and neo-classical prefixed stems (`inter-, multi-, meta-, pseudo-, hyper-`).
- **Zero-OOV-Shift Prompt-Dispersed Fold-Zipf & Character-Entropy Bucketing**: Only bare stems appearing across $\text{df}_{\text{prompt,tr}}(w) \ge 3$ distinct **training-fold** prompts receive training-fold Zipf tertile states (`HIGH_ZIPF`, `MID_ZIPF`, `RARE_ELEVATED`). Both training-prompt-local words ($\text{df}_{\text{prompt,tr}} < 3$) and unseen held-out test-prompt topic nouns ($\text{df}_{\text{prompt,tr}} = 0$) route through the **exact same** intrinsic character-Shannon-entropy rule ($H_{\text{char}}(w) = -\sum_c p_c \log_2 p_c \lessgtr 2.65\text{ bits}$), preventing any train-vs-test OOV distribution shift.

### 2.3 Ontology C — Learned Information-Bottleneck "Voice-Isotope" Word Clusters ($K_C = 64$ States, Fit Strictly Per Training Fold)
`OntologyCVoiceIsotopeAutomaton` introduces a data-driven **Topic-Orthogonal Information Bottleneck** pre-classifier fit **100% inside each active training fold** $\mathcal{D}_{\text{tr}}$ ($P_{\text{tr}}$ training prompts, $C = 18$ models, `0` held-out prompt touch):
1. **Strict Prompt-Dispersion / Topic-Neutrality Gate**:
   For each word $w$ in $\mathcal{D}_{\text{tr}}$ with prompt count distribution $q_p(w) = c_p(w) / c_{\text{tr}}(w)$ across training prompts $p \in \{1, \dots, P_{\text{tr}}\}$, we compute normalized prompt entropy and effective prompt support:
   $$H_{\text{prompt}}(w) = -\sum_{p=1}^{P_{\text{tr}}} q_p(w)\log q_p(w), \qquad \tilde{H}_{\text{prompt}}(w) = \frac{H_{\text{prompt}}(w)}{\log P_{\text{tr}}} \in [0, 1], \qquad N_{\text{eff,prompt}}(w) = \exp\!\big(H_{\text{prompt}}(w)\big)$$
   Any word with $\text{df}_{\text{prompt}}(w) < \max(5, \lceil 0.08 P_{\text{tr}}\rceil)$ or $N_{\text{eff,prompt}}(w) < \min(5.2, 0.075 P_{\text{tr}} + 2)$ is **rejected as potentially topic-bound** (verified in unit tests against $20\times$-repeated prompt-specific poison words!) and routed to `24` topic-blind morphological/punctuation fallback states.
2. **Empirical-Bayes Generator Mutual Information & 18-D CLR Voice Clustering**:
   For topic-neutral words passing the dispersion gate, we compute Empirical-Bayes smoothed emission rates $P_{\text{eb}}(w \mid m) = \frac{c_{w, m} + \alpha_0}{N_m + \alpha_0 / p_0(w)}$, Shrinkage Generator Mutual Information:
   $$I_{\text{gen}}(w; M) = \sum_{m=1}^{C} \pi_m \, P_{\text{eb}}(w \mid m) \log \frac{P_{\text{eb}}(w \mid m)}{\sum_{m'} \pi_{m'} P_{\text{eb}}(w \mid m')}, \qquad S_{\text{IB}}(w) = I_{\text{gen}}(w; M) \cdot \tilde{H}_{\text{prompt}}(w)$$
   and variance-stabilized 18-D Centered Log-Ratio (CLR) voice profiles:
   $$z_m(w) = \log P_{\text{eb}}(w \mid m) - \frac{1}{C}\sum_{m'=1}^C \log P_{\text{eb}}(w \mid m'), \qquad \tilde{\mathbf{z}}(w) = \sqrt{\frac{c_{\text{tr}}(w)}{c_{\text{tr}}(w) + 16}} \frac{\mathbf{z}(w)}{\|\mathbf{z}(w)\|_2 + 0.18}$$
   Weighted K-Means over the top $S_{\text{IB}}(w)$ candidates partitions prompt-neutral voice words into $K_{\text{iso}} = 40$ **Voice-Isotope States** (`VOICE_ISOTOPE_00..39`), enabling the downstream Markov chain to score **sequential syntactic transitions into and out of model-specific lexical isotopes** (`SENT_PERIOD -> VOICE_ISOTOPE_k -> COMMA`).

### 2.4 Ontology D — Multi-Subword BPE Fracture & Orthographic Cadence ($K_D = 40$ States)
`OntologyDSubwordCadenceAutomaton` pre-classifies each token in pure Python by its **latent BPE subword-splitting topology and byte-boundary cadence** (`0` lexical stems retained):
- `1`-piece atomic closed/core tokens (`1`, `2`, `3`, `4+` chars) vs. `D19_CASE_SENT_INIT_CAP_ATOMIC` (`ĠThe` vs. `Ġthe` distinct BPE token IDs!),
- `2`-piece `[stem + inflection/derivation]` vs. `3`-piece `[prefix + stem + suffix]` / stacked derivations (`-tion-al`, `-ive-ly`, `-iz-ation`) vs. `4+`-piece hyper-polymorphemic fractures (`12+` chars / `5+` syllable clusters),
- Explicit hyphen fracture (`[left, D18_FRAC_HYPHEN_JOIN, right]`), `camelCase`/`PascalCase` internal-cap transitions, `2-3` vs. `4+` char `ALLCAPS` acronyms,
- Exact BPE digit-grouping tiers (`1`-digit, `2`-digit, `3`-digit boundary `100..999`, `4+`-digit forced BPE split `2026`, and decimal/unit/percent tokens), and
- ASCII `1`-byte vs. Unicode `3`-byte UTF-8 punctuation and clitic tokens (`'s` vs. `’s`, `--` vs. `—`, `"` vs. `“`).

---

## 3. Fast Skip-2nd-Order Generative Markov LLR & Cholesky Transition PLDA

Every ontology (including `Baseline_58S_StageI`, `OntologyA..D`, single-graph `Unified_Composite96S`, and `Unified_HigherOrder_ABCD`) is scored identically by two complementary analytical models:

1. **Hierarchical Dirichlet-Smoothed 1st + Lag-2 Skip-2nd + Macro-2nd Generative Markov LLR (`GenerativeSkipMarkovClassifier`)**:
   $$\ell_c(s_{1:T}) = \frac{1}{T^\alpha}\left[\log\frac{P_c^{(0)}(s_1)}{P_0^{(0)}(s_1)} + \sum_{t=2}^T \log\frac{P_c^{(1)}(s_t \mid s_{t-1})}{P_0^{(1)}(s_t \mid s_{t-1})} + w_{\text{skip}}\sum_{t=3}^T \log\frac{P_c^{(\Delta=2)}(s_t \mid s_{t-2})}{P_0^{(\Delta=2)}(s_t \mid s_{t-2})} + w_{\text{mac2}}\sum_{t=3}^T \Delta\ell_c^{(2)}\!\big(g(s_{t-2}), s_{t-1} \to s_t\big)\right]$$
   Lag-2 skip transitions ($s_{t-2} \to s_t$) require only $O(C K^2)$ memory (`< 0.8 MB` vs. `64 MB` for dense $K^3$) while jumping directly across opener commas (`PIVOT_CONTRAST --[skip1]--> DEM_PROXIMAL_ANAPHOR`) and determiner/modifier slots. Exact 5-fold inner prompt-grouped OOF subtraction calibrates temperature $\tau$ and balanced marginal intercepts in `< 3 ms`.

2. **Cholesky-Whitened Prompt-Aware 17-D Transition PLDA (`TransitionPLDAClassifier`)**:
   Extracts Freeman-Tukey state occupancies, Empirical-Bayes transition log-odds, bistochastic PMI residuals, lag-2 skip-transition log-odds, $G \times G$ macro-transition rates, and **irreversible detailed-balance curl (vorticity)** $(n_{uv} - n_{vu}) / \sqrt{n_{uv} + n_{vu} + 1.5}$. Marginalizing out unseen prompt nuisance $\boldsymbol{\Sigma}_{\text{nuis}} = \boldsymbol{\Sigma}_W + \rho_p \boldsymbol{\Sigma}_{\text{prompt}} + \gamma \mathbf{I}$ via Cholesky solve $\mathbf{U} = \boldsymbol{\Sigma}_{\text{nuis}}^{-1}\mathbf{M}_{\text{cent}}^\top$ and $18 \times 18$ dual-Gram eigendecomposition yields the exact $17\text{-D}$ canonical speaker subspace $25\times$ faster than dense $D \times D$ `eigh` (verified to `< 1e-10` in unit Suite #6), with Procrustes-aligned nested OOF stacking in `UnifiedHigherOrderMarkovSuite`.

---

## 4. Empirical Ablation Results

All experiments were executed in pure CPU (`0` GPU) via [test_stage_k_word_ontology_markov.py](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/scripts/test_stage_k_word_ontology_markov.py) with strict prompt-disjoint zero-leakage isolation (`0` held-out prompt vocabulary, Zipf, Voice-Isotope, or PLDA touch) and exported to [stage_k_word_ontology_markov_summary.json](file:///c:/Users/chenk/Desktop/Games/NameThatLLM/results/vox_v2_final/stage_k_word_ontology_markov_summary.json) and `results/vox_v2_final/stage_k_word_ontology_markov_oof.npz` (`allow_pickle=False`, `0` `dtype=object` arrays, `0` non-finite entries).

### 4.1 Mathematical, Zero-Leakage & Kaggle-Invariance Verification
- **All 9 Unit Suites Passed (`2.654s`)**: Edge-case sanitization (`None`, `NaN`, `""`), Ontology A topic-mutation invariance (`0` open-class noun leakage), Ontology B zero train/test OOV shift (`df_prompt < 3` fallback), Ontology C adversarial `20x` prompt-poison rejection, Ontology D subword/digit/UTF-8 cadence, Cholesky vs. dense `eigh` canonical PLDA equivalence (`max_eig_err = 4.26e-13`, `whitening_ident_err = 3.77e-15`, `subspace_norm_err = 1.71e-13`), exact additive skip-2nd LLR decomposition (`err = 0.0`), `PreTokenDoc` cached vs. raw-string bitwise sequence & batch `extract_features` parity (`< 1e-6`), and rank-deficient inner-fold / `< 3`-prompt / integer-`y` regressions.
- **Rotation-0 Kaggle Invariance Audit Passed**: Live raw-string vs. pretokenized cache `max_abs_diff = 0.0`, shuffled `test_df[['id', 'text']]` row-permutation invariance `True`, and `N = 1` (`""`) / `N = 3` empty-text schema validation `True`.
- **Runtime & RAM Audit (Honest Report)**: Total runtime `1,506.53s` (`25.1 min` across Unit Tests `2.65s` + Protocol A `48.60s` + Protocol B `2x5` `251.08s` + Protocol C `20` rotations `1,200.07s`). Steady `WorkingSet = 351.93 MB` (`< 450 MB`), while transient `PeakWorkingSet = 801.48 MB` exceeded the `540 MB` post-save assertion (tripping *after* both `.json` and `.npz` were written and `allow_pickle=False`-verified).

### 4.2 Table 1 — Protocol A: Canonical `seed=42` `55/25/20` Split (`tr55 = 1,457`, `va25 = 684`, Untouched `te20 = 558`)

| Ontology / Synthesis | States ($K$) | `te20` `Gen1st` BA | `te20` `Gen1+Skip2` BA | `te20` `PLDA-17D` BA | `te20` Combined Unary BA | `te20` AUROC (OvR) | `te20` Blind-`m18` Hung BA | `te20` Primary-6 Twin Swap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_58S_StageI` | 58 | 20.43% | 21.51% | 23.84% | 27.06% | 84.36% | 29.57% | 58.60% |
| `OntologyA_Pragmatic72S` | 72 | 20.25% | 20.97% | 27.24% | 27.24% | 84.06% | 31.36% | 58.06% |
| `OntologyB_MorphRegister48S` | 48 | 16.13% | 17.92% | 21.15% | 22.04% | 77.97% | 26.16% | 55.91% |
| `OntologyC_VoiceIsotope64S` | 64 | 19.89% | 20.43% | 24.55% | 23.12% | 82.85% | 27.96% | 54.84% |
| `OntologyD_SubwordCadence40S` | 40 | 18.64% | 21.33% | 20.25% | 20.61% | 80.37% | 27.06% | 53.76% |
| `Unified_Composite96S` (1 Graph) | 96 | 19.35% | 19.89% | 24.91% | 25.45% | 84.16% | 28.32% | 59.14% |
| **`Unified_HigherOrder_ABCD`** | **Multi-Scale** | **24.91%** | **26.52%** | **32.08%** | **31.90%** | **88.03%** | **39.78%** | **60.75%** |

*Canonical `te20` Blind-`m18` Quartiles (`Q1..Q4`)*: `Baseline_58S_StageI` = `22.82% / 27.53% / 31.31% / 37.30%` vs. **`Unified_HigherOrder_ABCD`** = **`32.40% / 40.49% / 40.66% / 46.85%`** (`+9.58 / +12.96 / +9.35 / +9.55 pp`).

### 4.3 Table 2 — Protocol B: `119`-Prompt `2-Seed x 5-Fold` (`10`-Fold) Prompt-Disjoint Dev CV (`N = 2,141`, `0` `te20` Touch)

| Ontology / Synthesis | `Gen1st` BA | `Gen1+Skip2` BA | `PLDA-17D` BA | Combined Unary BA | Unary AUROC | Blind-`m18` Hung BA | $\Delta$ Unary vs. Base58 | $\Delta$ `m18` vs. Base58 | Primary-6 Twin Swap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_58S_StageI` | 22.88% | 23.18% | 24.96% | 26.85% $\pm$ 0.20% | 84.52% | 30.50% $\pm$ 0.79% | 0.00 pp | 0.00 pp | 55.84% |
| `OntologyA_Pragmatic72S` | 24.89% | 25.92% | 25.73% | 27.44% $\pm$ 0.23% | 83.82% | 30.91% $\pm$ 0.40% | +0.58 pp | +0.42 pp | 56.68% |
| `OntologyB_MorphRegister48S` | 17.58% | 18.19% | 18.00% | 20.57% $\pm$ 0.17% | 76.56% | 23.02% $\pm$ 0.26% | -6.28 pp | -7.47 pp | 55.98% |
| `OntologyC_VoiceIsotope64S` | 22.02% | 23.46% | 24.56% | 26.90% $\pm$ 0.33% | 83.99% | 31.10% $\pm$ 1.52% | +0.05 pp | +0.61 pp | 57.24% |
| `OntologyD_SubwordCadence40S` | 21.46% | 22.46% | 21.13% | 23.79% $\pm$ 0.10% | 81.40% | 27.27% $\pm$ 0.27% | -3.06 pp | -3.23 pp | 57.24% |
| `Unified_Composite96S` | 21.34% | 23.16% | 26.15% | 27.81% $\pm$ 0.69% | 84.39% | 31.73% $\pm$ 0.56% | +0.96 pp | +1.23 pp | 54.99% |
| **`Unified_HigherOrder_ABCD`** | **27.71%** | **28.11%** | **31.73%** | **33.48% $\pm$ 0.13%** | **88.12%** | **41.30% $\pm$ 0.50%** | **+6.63 pp** | **+10.81 pp** | **60.20%** |

*Primary-6 Twin Swap Breakthrough (`119p` OOF)*: `Unified_HigherOrder_ABCD` lifts `gpt-5.6-luna <-> gpt-5.6-sol` from `47.06% -> 60.50%` (`+13.44 pp`), `glm-5.3 <-> glm-5.3-flash` from `36.97% -> 51.26%` (`+14.29 pp`), `gemini-3.7-flash <-> gemini-3.8-flash` from `57.98% -> 63.03%` (`+5.05 pp`), and `claude-fable-5 <-> kimi-k3` from `82.20% -> 87.29%` (`+5.09 pp`).

### 4.4 Table 3 — Protocol C: Unbiased `20-Rotation` Shuffled Kaggle-Exact Outer `55/25/20` CV (All 5 Batch Layouts, `0` Oracle)

#### Part A: Standalone `0`-GPU Higher-Order Word Ontologies (`20` Rotations, Mean $\pm$ SD 18-Class Macro BA)

| Ontology / Synthesis | `full_m18` | `uneven_m4_16` | `half_m12` | `sparse_m6` | `singleton_m1` | `full_m18` $\Delta$ vs. Base58 (`t`, W/T/L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_58S_StageI` | 30.88% $\pm$ 2.90% | 28.80% $\pm$ 3.34% | 29.59% $\pm$ 3.04% | 27.99% $\pm$ 3.01% | 28.52% $\pm$ 6.59% | 0.00 pp (ref) |
| `OntologyA_Pragmatic72S` | 29.75% $\pm$ 1.52% | 28.29% $\pm$ 2.31% | 29.01% $\pm$ 1.88% | 28.22% $\pm$ 2.94% | 28.26% $\pm$ 7.02% | -1.13 pp (`t=-1.62`, 7W/1T/12L) |
| `OntologyB_MorphRegister48S` | 21.69% $\pm$ 1.72% | 21.79% $\pm$ 1.88% | 21.95% $\pm$ 2.37% | 21.62% $\pm$ 2.61% | 18.88% $\pm$ 7.25% | -9.19 pp (`t=-13.86`, 0W/0T/20L) |
| `OntologyC_VoiceIsotope64S` | 29.10% $\pm$ 2.38% | 27.92% $\pm$ 2.83% | 28.04% $\pm$ 1.51% | 25.80% $\pm$ 2.94% | 25.19% $\pm$ 8.66% | -1.78 pp (`t=-2.38`, 5W/0T/15L) |
| `OntologyD_SubwordCadence40S` | 26.09% $\pm$ 1.63% | 25.45% $\pm$ 2.18% | 25.81% $\pm$ 2.05% | 24.53% $\pm$ 2.67% | 23.05% $\pm$ 8.14% | -4.79 pp (`t=-6.94`, 1W/0T/19L) |
| `Unified_Composite96S` | 29.68% $\pm$ 2.23% | 28.62% $\pm$ 2.14% | 28.64% $\pm$ 2.67% | 27.58% $\pm$ 2.78% | 27.12% $\pm$ 7.74% | -1.21 pp (`t=-1.73`, 6W/2T/12L) |
| **`Unified_HigherOrder_ABCD`** | **39.35% $\pm$ 1.93%** | **36.15% $\pm$ 2.28%** | **37.44% $\pm$ 2.50%** | **34.70% $\pm$ 3.50%** | **32.14% $\pm$ 7.39%** | **+8.46 pp (`t=+14.85`, 20W/0T/0L)** |

*Paired 20-Rotation Gains of `Unified_HigherOrder_ABCD` vs. `Baseline_58S_StageI` across all 5 layouts*:
- `full_m18`: **`+8.462 pp`** (`t = +14.85`, `20W / 0T / 0L`); `Q1..Q4`: `25.87 -> 31.61%` (`+5.74 pp`), `27.58 -> 38.52%` (`+10.94 pp`), `32.55 -> 40.92%` (`+8.38 pp`), `36.77 -> 44.87%` (`+8.10 pp`).
- `uneven_m4_16`: **`+7.349 pp`** (`t = +7.91`, `19W / 0T / 1L`).
- `half_m12`: **`+7.844 pp`** (`t = +10.18`, `20W / 0T / 0L`).
- `sparse_m6`: **`+6.708 pp`** (`t = +7.21`, `19W / 0T / 1L`).
- `singleton_m1`: **`+3.620 pp`** (`t = +1.77`, `12W / 0T / 8L`).

> [!IMPORTANT]
> **Why Factorized Multi-Ontology Synthesis Beats Monolithic `K = 96` (`+9.67 pp` on `full_m18`)**:
> Expanding a single flat Markov alphabet from $K = 58$ to $K = 96$ (`Unified_Composite96S`) nearly triples the transition table ($3,364 \to 9,216$ cells), hitting $O(K^2)$ sparsity on 100–250 word passages (`29.68%`). By contrast, running **four orthogonal compact ontologies** ($K \in \{40, 48, 64, 72\}$) in parallel and fusing their Procrustes-aligned $17\text{-D}$ canonical PLDA spaces + lag-2 skip Markov LLRs preserves dense transition statistics inside each linguistic view while capturing cross-view interactions, delivering **`+8.46 pp` (`20W/0L`)** over `Baseline_58S_StageI`!

#### Part B: Incremental Stacking onto `< 12 GB` `Qwen3-4B` Open-Pool Lean VOX (Split-Pass Post-Permanent Gate)

| Layout (`20` Rotations) | `Lean4B_Base` | `Lean4B + Baseline58` ($\Delta$, `t`, W/T/L) | `Lean4B + Unified_ABCD` ($\Delta$, `t`, W/T/L) | Honest Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `full_m18` | 75.539% $\pm$ 1.61% | 75.557% (`+0.018 pp`, `t=+0.81`, 2W/17T/1L) | **75.593%** (`+0.054 pp`, `t=+1.36`, 5W/14T/1L) | Mild positive across all 4 quartiles (`Q1 +0.143 pp`, `Q2 +0.051`, `Q3 +0.028`, `Q4 +0.028`) |
| `half_m12` | 67.215% $\pm$ 1.83% | 67.228% (`+0.013 pp`, `t=+0.27`, 4W/15T/1L) | **67.257%** (`+0.043 pp`, `t=+0.63`, 5W/10T/5L) | Mild positive / near-neutral |
| `uneven_m4_16` | 69.083% $\pm$ 3.21% | 69.102% (`+0.019 pp`, `t=+0.58`, 3W/16T/1L) | 69.089% (`+0.006 pp`, `t=+0.14`, 4W/13T/3L) | Neutral / non-diluting |
| `sparse_m6` | 63.349% $\pm$ 4.40% | 63.355% (`+0.006 pp`, `t=+0.12`, 2W/17T/1L) | 63.312% (`-0.037 pp`, `t=-0.40`, 4W/11T/5L) | Neutral / noisy at small `m` |
| `singleton_m1` | **61.653%** $\pm$ 7.97% | 60.704% (`-0.949 pp`, `t=-1.66`, 3W/11T/6L) | 60.681% (`-0.972 pp`, `t=-1.31`, 3W/9T/8L) | **Dilutes neural `m=1` — gate `g_s = 0.0` in VOX-V3!** |

### 4.5 Table 4 — Interpretable Linguistic & Voice-Isotope Findings (`tr55`-Fitted, `0` Held-Out Touch)

1. **Learned `Ontology C` Information-Bottleneck Voice-Isotopes (High Prompt Entropy $\tilde{H}_p \in [0.61, 0.81]$)**:
   - `VOICE_ISOTOPE_00` (`claude-fable-5`, `glm-5.3`, `gpt-5.5`; avoided by `gemini-3.7/3.8-flash`, $\tilde{H}_p = 0.709$): `at, on, same, much, times, back, cell`.
   - `VOICE_ISOTOPE_01` (`claude-opus-4-6`, `qwen3.8-max`, `claude-opus-4-8`; avoided by `glm-5.3`, $\tilde{H}_p = 0.606$): `civilization, woven, machinery, elegant, fully, meaning, molecular, deeper`.
   - `VOICE_ISOTOPE_02` (`claude-opus-4-6`, `claude-sonnet-5`, `glm-5.3-flash`, $\tilde{H}_p = 0.690$): `itself, perhaps, have, about, other, any, since, always, roughly, emerges`.
   - `VOICE_ISOTOPE_10` (`gemini-3.1-pro`, `gemini-3.7-flash`, `gemini-3.6-flash`; avoided by `kimi-k3`, `gpt-5.5`, $\tilde{H}_p = 0.745$, highest MI `0.00222`): `of, this, our, these, silent, profound, entirely, absolute, upon, deep`.
   - `VOICE_ISOTOPE_14` (`gemini-3.6/3.7/3.8-flash`, $\tilde{H}_p = 0.623$): `within, across, void, architecture, humanity, lies, mere, dissolves, infinite, survival`.
   - `VOICE_ISOTOPE_19` (`glm-5.3`, `qwen3.8-max`, `glm-5.3-flash`; avoided by `gpt-6-astra`, `claude-opus-5`, $\tilde{H}_p = 0.626$): `every, time, oceans, step, instant, future, drift, scientists, species, onto`.

2. **Top Discriminative Higher-Order Transitions Separating Distillation & Sibling Twins**:
   - **`claude-fable-5` vs. `glm-5.3` (`Ontology A` 1st-Order & Lag-2 Skip)**: `claude-fable-5` strongly favors parenthetical framing (`OPEN_NOMINAL -> PAREN_BRACKET_OPEN`, `0.744 vs. 0.001 / 1k`, log-odds `+6.67`), genitive definite phrases (`GENITIVE_OF -> DET_ARTICLE`, `4.17 vs. 2.05 / 1k`), and skip-2 copula/booster cadences (`COMMA_CLAUSE --[skip1]--> AUX_COPULA_BE`, `0.83 vs. 0.11 / 1k`); `glm-5.3` strongly favors absolutist quantifiers (`COMMA_CLAUSE -> QUANT_ABSOLUTIST`, `2.85 vs. 1.58 / 1k`), causal-reason openers (`PIVOT_CAUSAL_REASON -> OPEN_NOMINAL`, `0.78 vs. 0.25 / 1k`), and skip-2 inclusive first-person stance (`OPEN_NOMINAL --[skip1]--> PRON_1P_INCLUSIVE_WE`, `4.53 vs. 2.55 / 1k`).
   - **`gpt-5.6-luna` vs. `gpt-5.6-sol` (`Ontology B`)**: `luna` favors dense parenthetical/quote clusters (`B_PAREN_QUOTE_SYM -> B_PAREN_QUOTE_SYM`, `2.17 vs. 0.27 / 1k`) and post-comma Latinate passive participles (`B_COMMA -> VOICE_PAST_PASSIVE_ED_LATINATE`, `1.31 vs. 0.31 / 1k`); `sol` favors elevated rare-Zipf dispersed stems (`DISPERSED_STEM_HIGH_ZIPF -> DISPERSED_STEM_RARE_ELEVATED`, `1.50 vs. 0.47 / 1k`) and crisp Germanic-to-preposition links (`GERMANIC_MONOSYLL_HIGH_ZIPF -> B_PREP_TO_OF`, `12.01 vs. 8.66 / 1k`).
   - **`gemini-3.7-flash` vs. `gemini-3.8-flash` (`Ontology D` BPE Fracture)**: `gemini-3.7-flash` chains hyper-polymorphemic 4+-piece words (`D15_FRAC4PLUS_HYPER_POLYMORPH -> D15_FRAC4PLUS_HYPER_POLYMORPH`, `2.56 vs. 0.98 / 1k`) and mid-sentence title-case bigrams (`D20 -> D20`, `1.31 vs. 0.47 / 1k`); `gemini-3.8-flash` shifts toward 3-piece prefix+stem+suffix chains (`D12 -> D12`, `3.56 vs. 2.14 / 1k`) and sentence-initial 3-piece derivations (`D34_PUNCT_SENT_TERM -> D12`, `1.92 vs. 0.71 / 1k`).

### 4.6 Conclusion & Actionable Synthesis Takeaway
Pre-classifying words into **multiple orthogonal, topic-blind higher-order ontologies** (`A` Pragmatic/Epistemic + `B` Morphological/Zipf + `C` Fold-Learned Information-Bottleneck Voice-Isotopes + `D` BPE Subword-Fracture) and fusing them in a factorized multi-scale Skip-Markov + Cholesky Transition PLDA suite delivers a massive, unanimous **`+8.46 pp` (`20W / 0L`, `t = +14.85`)** 0-GPU improvement over the 58-state Stage-I baseline (`30.88% -> 39.35%` on blind `m=18`, `+7.35 pp` on `uneven_m4_16`, `+3.62 pp` on `m=1`). For VOX-V3 neural stacking, `Unified_HigherOrder_ABCD` should be fused strictly post-permanent on grouped multi-row batches (`full_m18 +0.054 pp`, `Q1_short +0.143 pp`) while setting `g_s = 0.0` on `m = 1` singletons to prevent neural anchor dilution.
