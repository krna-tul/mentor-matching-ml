<div align="center">

# 🎓 Mentor–Mentee Competency Matching

### Comparing Machine Learning Methods for Matching Mentors’ Teaching Competencies With Mentees’ Professional Development Needs in Higher Education


<br>

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.24-FFD21E)](https://huggingface.co/docs/transformers)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data License: Apache 2.0](https://img.shields.io/badge/Data-Apache%202.0-blue.svg)](https://huggingface.co/datasets/nurlanm/UniSkill_dataset)

*K. Tulegenova · Astana IT University · 2026*

</div>

---

## ✨ TL;DR

> **The task.** Given a mentee's **competency** (a development need) and a mentor's **course text** (what they teach), decide whether the two are *relevant*. This is a proxy for recommending mentors to mentees.
>
> **The question.** Do **semantic** methods (sentence embeddings, fine-tuned BERT) actually beat **lexical** methods (TF-IDF, word overlap) on this task — and how much of any apparent gain is real rather than an artifact of how the data are split?
>
> **The honest answer.** Semantic features give a **real and significant** improvement to classical classifiers (**+0.06 macro-F1**). Fine-tuned **BERT looks best (0.758)** but its edge over a hybrid classifier is **not statistically significant** on the compute budget available, and part of the apparent benefit of embeddings disappears once splits stop leaking course text between train and test.

This repository is deliberately **transparent about its null results and caveats** — see [⚖️ Honesty & limitations](#️-honesty--limitations).

---

## 📑 Table of contents

- [🔬 What this study does](#-what-this-study-does)
- [🏆 Headline results](#-headline-results)
- [🧪 Methods compared](#-methods-compared)
- [📊 Data](#-data)
- [📁 Repository layout](#-repository-layout)
- [🚀 Quickstart (version 2)](#-quickstart-version-2)
- [🏫 Version 3: zero-shot check on AITU data](#-version-3-zero-shot-check-on-aitu-data)
- [⚖️ Honesty & limitations](#️-honesty--limitations)
- [🕰️ Version 1 vs Version 2](#️-version-1-vs-version-2)
- [🔒 Ethics](#-ethics)
- [📣 Citation](#-citation)
- [📜 License](#-license)

---

## 🔬 What this study does

The core classification problem is simple to state:

```
competency  ──┐
  (skill label + description)   ├──►  relevant?  (yes / no)
course text  ──┘
  (course title + matched sentence)
```

A competency–course pair is **relevant** when the course genuinely teaches what the competency needs. Because no real mentor–mentee pairings exist in public data, annotated competency↔course pairs act as a **proxy**. Version 3 then applies the trained models, without retraining, to anonymized data from the 2026–2027 faculty mentoring program of Astana IT University (AITU); those data are **not** included in this repository.

The repository ships **three versions**:

| | What it is | Where |
|---|---|---|
| 🔵 **Version 3** *(Part 2 of the paper)* | Final UniSkill models applied zero-shot to AITU mentoring data; analysis protocol, code and aggregate results only | [`v3_aitu/`](v3_aitu/) |
| 🟢 **Version 2** *(Part 1 of the paper)* | Clean Python scripts, an analysis protocol written before the results, corrected statistics, a BERT run, and leakage checks | [`v2_pipeline/`](v2_pipeline/) |
| 🟡 **Version 1** *(kept for transparency)* | The earlier coursework notebooks and their results | [`v1_notebooks/`](v1_notebooks/) |

---

## 🏆 Headline results

**Macro-F1** on **grouped splits** — no course title or sentence is shared between train / validation / test (mean ± SD):

| Method | 30 splits | First 10 splits |
|:---|:---:|:---:|
| 🔤 TF‑IDF cosine threshold | 0.628 ± 0.040 | 0.629 ± 0.032 |
| 🧠 MiniLM cosine threshold | 0.722 ± 0.035 | 0.726 ± 0.019 |
| 🌲 LR / RF / GB — **lexical** features | 0.681 / 0.672 / 0.666 | 0.686 / 0.677 / 0.665 |
| 🌲 LR / RF / GB — **hybrid** features | **0.738** / 0.730 / 0.728 | 0.728 / 0.728 / 0.727 |
| 🤖 BERT — manual pairs | *not run* | **0.758 ± 0.029** |
| 🤖 BERT + synthetic pairs | *not run* | 0.733 ± 0.028 |

What the statistics say (corrected resampled *t*-tests, Holm-adjusted):

- 🟰 **Classifier choice barely matters.** LR, RF and GB do **not** differ significantly on lexical features (Holm *p* ≥ 0.76). *(This does not prove they are equivalent.)*
- ✅ **Embeddings genuinely help classifiers.** Hybrid features lift all three classifiers by **0.057–0.063 macro-F1** (Holm *p* = 0.039 each).
- ❓ **BERT's extra edge is not proven.** BERT beats hybrid LR by **+0.030**, but 95% CI **[−0.029, 0.090]**, Holm *p* = 0.56. Adding synthetic pairs *hurts* (**−0.025**, CI **[−0.075, 0.026]**). Neither difference is significant; the intervals are wide.
- 🧩 **Split design matters for BERT.** On the *same* 10 seeds, BERT scored **0.809 on random** vs **0.758 on grouped** splits; for every other method the gap was ≤ 0.015.
- 🔎 **Error analysis (880 held-out pairs).** For relevant pairs with *no shared content words*, hybrid LR raises recall from **2% → 60%** — but its total false matches rise from 126 → 161 (most are *partially* relevant).
- 📈 **Ranking (MAP).** 0.819 (lexical LR) → 0.856 (hybrid LR); the 95% CI of the gain includes zero.

> 📷 Figures are regenerated into `v2_pipeline/results/fig1.png` and `fig2.png` by `step7_figures.py`.

---

## 🧪 Methods compared

<table>
<tr><th>Family</th><th>Methods</th><th>Features</th></tr>
<tr>
<td>📏 <b>Baselines</b></td>
<td>Majority class · TF‑IDF cosine threshold · MiniLM cosine threshold</td>
<td>—</td>
</tr>
<tr>
<td>🌲 <b>Classical classifiers</b></td>
<td>Logistic Regression · Random Forest · Gradient Boosting</td>
<td><b>Lexical (5):</b> TF‑IDF cosines (sentence, title, min) + Jaccard overlaps<br><b>Hybrid (8):</b> the 5 lexical + 3 MiniLM cosine similarities</td>
</tr>
<tr>
<td>🤖 <b>Deep</b></td>
<td>Fine-tuned <code>bert-base-uncased</code> (± UniSkill synthetic pairs)</td>
<td>Raw text</td>
</tr>
</table>

**Evaluation protocol** (full details in [`v2_pipeline/PROTOCOL.md`](v2_pipeline/PROTOCOL.md)):

- **Splits** — 30 *grouped* splits (seeds 1000–1029). Records sharing a course title or sentence are forced into the same group, so no course text leaks across train/val/test. A matched set of *random* splits with identical part sizes isolates the effect of the split design.
- **Tuning** — 3-fold inner cross-validation on the training part only, selected by average precision; balanced class weights; the decision threshold is picked on validation by macro-F1. **Test data are touched once per split.**
- **Statistics** — Nadeau–Bengio corrected resampled *t*-test with 95% CIs, Holm correction within each hypothesis family.

---

## 📊 Data

[`data/manual_records.csv`](data/manual_records.csv) holds **1,098 manually annotated** competency–course pairs (**1,096** after de-duplication: **396 relevant**, **700 non-relevant**) drawn from the public **UniSkill** dataset.

> 📚 N. Musazade, J. Mezei, and M. Zhang, *"UniSkill: A dataset for matching university curricula to professional competencies,"* **LREC 2026**, doi: [10.63317/2n39qzvk2eqe](https://doi.org/10.63317/2n39qzvk2eqe).
> 🤗 Dataset: <https://huggingface.co/datasets/nurlanm/UniSkill_dataset> *(Apache-2.0)*

- [`data/source_manifest.json`](data/source_manifest.json) records the source files, retrieval date (2026‑10‑14) and **SHA-256 checksums**; `v2_pipeline/data_and_features.py` verifies the checksum of `manual_records.csv` on every run. 🔐
- The three original `.xlsx` files are needed **only** for `step1_leakage_check.py` and for BERT-with-synthetic-pairs. Download them from the manifest URLs into a folder named **`uniskill_raw/`** in the repository root (or next to it) and check their checksums against the manifest. They are intentionally **not committed** here.

---

## 📁 Repository layout

```text
mentor-matching-ml/
│
├── 📊 data/                                 # shared, checksum-anchored data
│   ├── manual_records.csv                   #   1,096 annotated pairs
│   └── source_manifest.json                 #   provenance + SHA-256 checksums
│
├── 🟢 v2_pipeline/                          # the version used in the paper
│   ├── data_and_features.py                 #   data prep, grouped splits, lexical features, metrics
│   ├── splits.py                            #   grouped vs matched random splits
│   ├── step1_leakage_check.py               #   released-split overlap + v1 cross-check
│   ├── step2_embeddings.py                  #   MiniLM embeddings → minilm_features.npy
│   ├── step3_classical_models.py            #   LR / RF / GB on lexical & hybrid features
│   ├── step4_bert.py                        #   fine-tune bert-base-uncased (one split)
│   ├── step4_run_bert.sh                    #   run all three BERT experiments
│   ├── step5_posthoc_bert_overlap.py        #   post-hoc leakage probe on random splits
│   ├── step6_statistics.py                  #   corrected t-tests, CIs, Holm correction
│   ├── step7_figures.py                     #   fig1.png, fig2.png
│   ├── PROTOCOL.md                          #   analysis protocol + 2 amendments
│   ├── requirements.txt                     #   pinned dependencies
│   └── results/                             #   all v2 outputs (csv, json, logs, figures)
│
├── 🔵 v3_aitu/                              # zero-shot check on AITU data (Part 2 of the paper)
│   ├── PROTOCOL_AITU.md                     #   protocol: field mapping, filters, metrics
│   ├── aitu_data.py                         #   loading, vocabulary mapping, hard filters
│   ├── step1_train_final_models.py          #   final hybrid LR and BERT on UniSkill only
│   ├── step2_score_aitu.py                  #   score all same-school pairs (never reads assignments)
│   ├── step3_evaluate.py                    #   P@1, HR@3, MRR, bootstrap CIs, joint assignment
│   ├── step4_figures.py                     #   overview figure
│   └── results/                             #   aggregate metrics, BERT log, Fig. 1
│
├── 🟡 v1_notebooks/                         # original coursework (superseded, kept for transparency)
│   ├── 1_logistic_regression.ipynb
│   ├── 2_random_forest.ipynb
│   ├── 3_gradient_boosting.ipynb
│   ├── 4_model_comparison.ipynb
│   ├── 5_error_analysis.ipynb
│   ├── 6_matching_demo.ipynb
│   └── results/                             #   v1 figures, metrics, predictions
│
├── 📜 LICENSE                               # MIT (code)
└── 📖 README.md
```

> 🔗 The v2 scripts anchor every path to the repository root, so they run the same whether you launch them from the repo root (`python v2_pipeline/step3_classical_models.py`) or from inside `v2_pipeline/`.

---

## 🚀 Quickstart (version 2)

The reported numbers were computed with **Python 3.12** on an **Apple M4** (BERT on the MPS device). BERT results can vary slightly on other hardware.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r v2_pipeline/requirements.txt
cd v2_pipeline
```

Then run the pipeline in order (from inside `v2_pipeline/`). Outputs land in `v2_pipeline/results/`:

| # | Step | Command | Produces |
|:-:|:---|:---|:---|
| 1️⃣ | Released-split overlap + v1 cross-check | `python step1_leakage_check.py` | `released_split_overlap.json` |
| 2️⃣ | MiniLM embeddings | `python step2_embeddings.py` | `minilm_features.npy` |
| 3️⃣ | Classical classifiers | `python step3_classical_models.py` | `classical.csv` |
| 4️⃣ | Fine-tune BERT *(≈ 2.5 h on M4, needs zsh)* | `PYTHON=python ./step4_run_bert.sh` | `bert_*.csv`, `bert_*_preds.csv` |
| 5️⃣ | Post-hoc BERT overlap probe | `python step5_posthoc_bert_overlap.py` | `posthoc_bert_overlap.json` |
| 6️⃣ | Statistics & hypothesis tests | `python step6_statistics.py` | `analysis.json`, `confirm_oof.csv` |
| 7️⃣ | Figures | `python step7_figures.py` | `fig1.png`, `fig2.png` |

> 💡 **Caching.** The pretrained models (`bert-base-uncased`, `all-MiniLM-L6-v2`) download from Hugging Face on first use. Step 2 reuses `minilm_features.npy` if present, and step 4 skips seeds already in the CSVs. To recompute, move the existing files aside first.

---

## 🏫 Version 3: zero-shot check on AITU data

Only 11 real mentor–mentee pairs exist, too few for training. The final hybrid LR and BERT were trained on UniSkill only, frozen, and applied to the AITU forms through a fixed field mapping (see [`v3_aitu/PROTOCOL_AITU.md`](v3_aitu/PROTOCOL_AITU.md)). The department's assignments are read only by `step3_evaluate.py`, after all scores were saved.

| Method | P@1 | HR@3 | MRR [95% CI] | Joint assign. |
|:---|:-:|:-:|:-:|:-:|
| Random | 0.149 | 0.448 | 0.381 [0.37, 0.39] | 0.155 |
| Topic overlap | 0.091 | 0.455 | 0.345 [0.24, 0.49] | 0.234 |
| TF-IDF, UniSkill vocab. | 0.091 | 0.455 | 0.350 [0.23, 0.51] | 0.273 |
| MiniLM cosine | 0.182 | 0.455 | 0.409 [0.26, 0.60] | 0.091 |
| Hybrid LR | 0.273 | 0.545 | 0.478 [0.29, 0.69] | 0.182 |
| BERT | 0.182 | 0.727 | 0.465 [0.32, 0.64] | 0.273 |

11 mentees, 6–7 candidates each after the filters. The intervals include the random value, so the evidence is weak; the results support using the models to **shortlist** candidates for a coordinator, not to make assignments.

**Running it.** The AITU dataset is not public. With access to it, point `AITU_DATA` to the JSON file and run, from inside `v3_aitu/`:

```bash
python step1_train_final_models.py        # hybrid LR + BERT on UniSkill → models/ (not in the repo)
AITU_DATA=/path/to/mentorship_dataset_en.json python step2_score_aitu.py
AITU_DATA=/path/to/mentorship_dataset_en.json python step3_evaluate.py
```

Per-pair scores and per-mentee ranks are written to `results/` but are excluded from the repository by `.gitignore`; only the aggregate metrics are released.

---

## ⚖️ Honesty & limitations

This project treats **negative and ambiguous results as results**. In particular:

- 🚫 **This is not a blind study.** The v1 results on the same 1,096 pairs were known before v2 was computed.
- ⏱️ **BERT ran on 10 splits, not 30**, purely because of compute time (≈ 4.5 min/split). Comparisons involving BERT use those same 10 splits for every method. *(Protocol amendment 1.)*
- 🧪 **The BERT overlap check was added after the BERT results were known** and is reported whatever it showed. *(Protocol amendment 2.)*
- 🧩 **Leakage is real but not the whole story.** In the authors' *released* UniSkill split, **191 of 301 test pairs (63%)** share a course title or sentence with the manual training data. The released predictions score **0.862 on overlapping** pairs vs **0.873 on the rest** — so these numbers do **not** demonstrate that the published 0.87 is *caused* by leakage. On our own random splits, BERT scored 0.839 on overlapping test pairs vs 0.765 on the rest, but the subsets may simply differ in difficulty.
- 🎭 **The mentor demo (`6_matching_demo.ipynb`) is illustrative, not evidence.** Mentor profiles are built from course texts.

---

## 🕰️ Version 1 vs Version 2

Version 2 **revised** three Version 1 conclusions:

| Version 1 claim | Version 2 finding |
|:---|:---|
| "LR is significantly better than RF and GB" | ❌ **Not confirmed.** The v1 tests ignored the overlap between repeated splits, and the models were untuned. |
| Error category "paraphrase without shared terms" | ⚠️ **Mis-coded.** It swept up every missed match not placed elsewhere; some actually share words. v2 uses the v1 coding only to *form* hypotheses. |
| Mentor demo as a result | 📝 **Illustrative only.** v2 evaluates ranking on annotated course pairs instead. |

**Reproduction note.** In the v2 environment, LR and RF match v1 on all 30 splits. The GB mean is **0.6362** vs v1's **0.6374** (up to 0.050 on single splits); the cause was not established — differing library versions are one possibility. All v2 numbers come from a single environment.

> To re-run v1: open the notebooks in `v1_notebooks/` and run `4_model_comparison.ipynb` **before** `5_error_analysis.ipynb`. *(They were written for Google Colab; adjust the data path at the top of each notebook if you run them locally.)*

---

## 🔒 Ethics

Versions 1 and 2 use only **public data** (UniSkill). The mentor profiles in the matching demo (`6_matching_demo.ipynb`) are illustrative and built entirely from course texts.

Version 3 uses data from the AITU faculty mentoring program, obtained through the program coordinator with the approval of university management. Names, e-mail addresses, messenger contacts and signatures were removed before the analysis, and participants are coded as `Mentor_XX` / `Mentee_XX`. The data, per-pair scores and per-mentee results are **not released**; this repository contains only code, the protocol and aggregate results. The approach was not deployed, and the department made its assignments without it.

---

## 📣 Citation

If you use this code or the annotated pairs, please cite the study and the underlying UniSkill dataset:

```bibtex
@misc{tulegenova2026mentormatching,
  author       = {Tulegenova, Karina},
  title        = {Comparing Lexical and Semantic Machine Learning Methods for
                  Mentor--Mentee Competency Matching in Higher Education},
  year         = {2026},
  institution  = {Astana IT University},
  howpublished  = {\url{https://github.com/krna-tul/mentor-matching-ml}}
}

@inproceedings{musazade2026uniskill,
  author    = {Musazade, Nurlan and Mezei, J{\'o}zsef and Zhang, Man},
  title     = {UniSkill: A dataset for matching university curricula to professional competencies},
  booktitle = {LREC},
  year      = {2026},
  doi       = {10.63317/2n39qzvk2eqe}
}
```

---

## 📜 License

- **Code** — released under the [**MIT License**](LICENSE).
- **Data** — the pairs in `data/manual_records.csv` are derived from the **UniSkill** dataset by N. Musazade, J. Mezei and M. Zhang and remain under the **Apache License 2.0**.

<div align="center">
<br>
<sub>Built with scikit-learn, 🤗 Transformers and a bias toward reporting what actually happened.</sub>
</div>
