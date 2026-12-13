# Name That LLM — Multi-Model Authorship Attribution (MIE1517)

Fine-grained attribution of LLM-generated passages across **18 models from 6 frontier labs** (Anthropic, OpenAI, Google, Z.ai, Moonshot AI, Alibaba) using frozen intermediate representations of `Qwen/Qwen3-8B-Base`, closed-form Ledoit–Wolf Shrinkage LDA, and Sibling-Weighted Mirror-SupCon.

## Links
- **Interactive Final Report Notebook (Google Colab):** [name_that_llm_final_report.ipynb](https://colab.research.google.com/drive/1sS5ETdda-unWpxz2Y7sIO0bjknqgrcjR?usp=sharing)
- **Primary Competition Dataset (2,699 passages, 150 prompts):** [Kaggle — Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
- **External Open Pool (182,226 deduplicated passages, 0 prompt/text overlap):** [Kaggle — Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool)

---

## Leak-Free 55 / 25 / 20 Results Summary (`1,457` Train / `684` Val / `558` Untouched Test)

All scalers, classifiers, and early-stopping schedules are fit strictly on `tr_1457` (+ external open pool where noted) with zero prompt overlap across splits (`31` unseen test prompts × `18` models = `558` passages). Values reported as **Val (684) / Untouched Test (558)**:

| Model | 18-Bal Acc (Val / Test) | 18-AUROC (Val / Test) | 6-Lab Bal (Val / Test) | Top-3 (Val / Test) | True Lab Block (Val / Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Chance Baseline | 0.0556 / 0.0556 | 0.5000 / 0.5000 | 0.1667 / 0.1667 | 0.1667 / 0.1667 | 0.1667 / 0.1667 |
| **M1:** Char TF-IDF (1–5g, 200k, LogReg) | 0.2865 / 0.2903 | 0.8411 / 0.8397 | 0.4493 / 0.4578 | 0.5980 / 0.6004 | 0.6681 / 0.6487 |
| **M2:** Frozen Qwen3-8B-Base Linear (0.6 L5 + 0.4 L23) | 0.3991 / 0.3763 | 0.8903 / 0.8865 | 0.6018 / 0.5608 | 0.7149 / 0.7115 | 0.7208 / 0.6774 |
| **M3:** 182k Baseline Mirror-SupCon (0.6 L5 + 0.4 L23) | 0.4503 / 0.4731 | 0.9295 / 0.9328 | 0.6127 / 0.5871 | 0.7909 / 0.8029 | 0.7719 / 0.7455 |
| **M3+:** 182k Joint Mirror-SupCon (32× Intra-Lab, 0.4 L5 + 0.6 L23) | 0.5746 / **0.5609** | **0.9517** / 0.9484 | **0.7138** / **0.7097** | **0.8640** / **0.8674** | **0.8348** / 0.8100 |
| **M4:** 182k Shrinkage LDA (0.4 L5 + 0.6 L23, Closed-Form) | 0.5526 / 0.5394 | 0.9503 / 0.9485 | 0.6673 / 0.6763 | 0.8567 / 0.8548 | 0.8143 / 0.8100 |
| **M4 (50/50):** 182k Shrinkage LDA (Untuned Equal Blend) | 0.5512 / 0.5502 | 0.9492 / 0.9487 | 0.6515 / 0.6742 | 0.8596 / 0.8530 | 0.8099 / 0.8118 |
| **LoRA Check:** 3-Layer LoRA L3 (0.027% params) + Frozen L23 → 182k LDA | **0.5804** / 0.5573 *(50/50)* | 0.9508 / **0.9518** *(40/60)* | 0.6897 / 0.7008 | **0.8728** / 0.8656 | 0.8289 / **0.8172** |

---

## Repository Structure

```text
├── README.md
├── name_that_llm.ipynb                         # Core runnable experimental notebook
└── docs/
    ├── results_log.md                          # Full quantitative experiment log (Sections 1–12)
    ├── ai_use_disclosure.md                    # Course-policy AI disclosure & contribution log
    ├── README_TRANSCRIPTS_SUMMARY.md           # Summary index of sanitized research transcripts
    ├── conversation_transcript*.md             # Sanitized conceptual/engineering dialogue logs
    └── figures/                                # 17 final figures & architecture diagrams used in report
```

## Reproducing in Google Colab
1. Open the [Google Colab report notebook](https://colab.research.google.com/drive/1sS5ETdda-unWpxz2Y7sIO0bjknqgrcjR?usp=sharing) on a GPU runtime (T4 16 GB or L4 24 GB).
2. Add your Kaggle API credential (`KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` + `KAGGLE_KEY`) in Colab Secrets and accept the competition rules on Kaggle.
3. Run cells top-to-bottom (`FAST_DEBUG = True` for a quick smoke test; `FAST_DEBUG = False` for full extraction and fitting).

## Transparency & AI Use Disclosure
Full disclosure of LLM-assisted conceptual exploration, code scaffolding, and sanitized dialogue logs is provided in [`docs/ai_use_disclosure.md`](docs/ai_use_disclosure.md).
