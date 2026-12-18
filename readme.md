# MMHD: Culture-Grounded Multimodal Humor Detection in Real-World Conversations

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Conference%20(8%20Pages)-1B365D.svg)](#citation)
[![Corpus](https://img.shields.io/badge/Corpus-7%2C289%20Scenes%20%7C%2024%20Videos-00798C.svg)](#corpus--human-gold-benchmark)
[![Gold%20Set](https://img.shields.io/badge/Human%20Gold-540%20Scenes%20(%CE%BA%3D0.2383)-1E7E5A.svg)](#corpus--human-gold-benchmark)
[![Live%20Demo](https://img.shields.io/badge/Live%20Demo-mmhd--one.vercel.app-C97A00.svg)](https://mmhd-one.vercel.app)

> **Official implementation, locked benchmarks, and Western Cultural Knowledge Base for:**  
> **MMHD: Culture-Grounded Multimodal Humor Detection in Real-World Conversations**  
> Mohd Adnan, Saurav Yadav, and Ringki Das\* — *Department of Computer Science and Engineering, IIIT Bhopal, India*  
> **Interactive Demo:** [https://mmhd-one.vercel.app](https://mmhd-one.vercel.app)

---

## Overview

Spotting humor in real, unscripted video conversations (late-night interviews, podcasts, stand-up sets, and sketch dialogue) is fundamentally different from classifying curated social-media images. While multi-image frameworks such as MMSD3.0 (CIRM) compare visual shifts across frames, spoken humor relies heavily on **vocal delivery (acoustic prosody)**, **multi-turn setup context**, **speaker–listener dynamics**, and **shared cultural knowledge**.

<p align="center">
  <img src="docs/paper_figures/fig1_problem_teaser.png" alt="MMHD Problem Teaser and Zero-Leakage Protocol" width="96%">
</p>

### Four Core Findings (Strictly Zero-Leakage Unseen-Video Evaluation)

1. **Voice Delivery Is the Strongest Generalizable Cue:** Removing 13 speaker-agnostic acoustic prosody features causes the largest performance drop across every metric (**−6.48 pts Accuracy**, **−7.50 pts Macro F1**, **−0.0652 ROC-AUC**; exact paired McNemar $p = 0.00027$). On 6 completely unseen out-of-distribution (OOD) creator channels ($N = 136$ Gold), audio prosody alone reaches **73.53% Acc / 67.64% Macro F1 / 0.7265 AUC** vs. **61.03% / 0.6309** for Text+OCR.
2. **Neural CIRM and Raw Zero-Shot MLLMs Struggle Alone:** Trained from scratch on unseen-video folds, end-to-end neural `CIRMNet` overfits (**44.07% Acc, 0.4552 AUC**), and raw zero-shot `Gemini 3.5 Flash-Lite` hits **59.63% Acc, 50.30% Macro F1, 0.5601 AUC**. MMHD's 12-stage fusion reaches **65.37% Acc, 62.43% Macro F1, and 0.6862–0.6965 AUC** ($p = 0.0263$ vs. raw MLLM; $p < 10^{-5}$ vs. neural CIRM).
3. **Class-Balanced Abstention Fixes Selective Metric Collapse:** Standard global confidence deferral hides an **−11.40 pt drop in Macro F1** (collapsing to **58.92%** at 25% coverage by retaining easy non-humorous clips). Keeping the top-$\rho$ highest-margin predictions *within each predicted class* raises every metric together to **75.00% Acc, 70.32% Macro F1, 71.83% Balanced Acc, and 0.7554 ROC-AUC** at 25% coverage ($N = 136$).
4. **Fast Zero-API Distilled Student with Fold-Only Bayes Prior Calibration:** Distilling the MLLM teacher onto raw inputs only (zero test-time API calls) achieves **73.26% Acc, 69.10% Macro F1, and 0.7733 ROC-AUC** across all 7,289 scenes. On Human Gold ($N = 540$), closed-form Bayes prior adjustment computed strictly inside each training fold recovers **+13.51 pts Accuracy** (**50.93% $\rightarrow$ 64.44%**) and reaches **0.7077 OOD Gold AUC** across 6 unseen channels.

---

## Unified 12-Stage Architecture

<p align="center">
  <img src="docs/paper_figures/fig2_mmhd_architecture.png" alt="Unified 12-Stage MMHD Architecture" width="96%">
</p>

| Block | Stages | Role |
| :--- | :--- | :--- |
| **A. Masked 5-Stream Inputs** | Stages 1–3 | Extracts synchronized speech transcripts (Faster-Whisper `tiny`), dual keyframes, 16 kHz mono audio (13 prosody features), EasyOCR screen text, and transcript emoji heuristics. Missing streams are explicitly masked—never synthetically fabricated. |
| **B. Cross-Modal & Cultural Context** | Stages 4–7 | Computes dual-frame ViT-B/16 cross-image shifts (plus CIRM neural/linear baselines), 3-turn sliding conversation memory, a directed speaker–listener turn graph, and sublinear TF-IDF cosine retrieval over the **5,125-entry Western Cultural KB**. |
| **C. Structured MLLM Reasoning** | Stages 8–11 | Prompts `Gemini 3.5 Flash-Lite` ($T = 0.2$, strict JSON schema + backoff checkpointing) for binary humor label, pragmatic intent (`humor`/`sarcasm`/`irony`/`none`), humor target, grounded cues, plain-English explanation, and minimal "what-if" counterfactual edit. |
| **D. Dual Deployment & Calibration** | Stage 12 | **Path 1 (Gold Meta-Stacker):** RobustScaler + 56-dim SVD + calibrated soft-voting ensemble (`0.40 LR + 0.35 ET + 0.25 GBDT`) with **class-balanced selective abstention**. **Path 2 (Zero-API Student):** Raw-input distilled student (`0.35 LR + 0.35 ET + 0.30 GBDT`) with **fold-only Bayes prior-shift calibration**. |

---

## Corpus & Human Gold Benchmark

| Asset / Stream | Validated Coverage | Notes |
| :--- | :--- | :--- |
| **Source Videos & Corpus Accounting** | **24 videos $\rightarrow$ 7,289 scenes** | 7,368 PySceneDetect (`threshold=27.0`) candidates $\rightarrow$ 79 exact-repeat rejections $\rightarrow$ 7,289 validated scenes (0 overlaps, 0 duplicate IDs). |
| **16 kHz Audio Waveform (13 Prosody)** | **86.3%** (6,290 / 7,289) | Duration, RMS (mean/std/90th), ZCR (mean/std), Spectral Centroid (mean/std), Bandwidth, 85% Roll-Off, Flatness (mean/std), Silence Ratio. |
| **Dual Ordered Keyframes** | **84.5%** (6,159 / 7,289) | Benchmarked across ViT-B/16, Swin-Tiny (+1D-FFT check), SigLIP-base, and DINOv2-small. |
| **Speech Transcript (Faster-Whisper)** | **77.8%** (5,674 / 7,289) | Unwrapped cleanly via `src/text_utils.py` prior to search or modeling. |
| **Screen Overlay Text (EasyOCR)** | **53.0%** (3,865 / 7,289) | Captions, comedy club banners, and on-screen graphics. |
| **Transcript Emoji Heuristic** | **3.7%** (273 / 7,289) | Derived strictly from transcripts; never fabricated from video frames. |
| **Western Cultural KB (`5,125` entries)** | **72.60%** (5,292 / 7,289) | 125 curated comedy tropes/idioms + 5,000 WordNet multi-word concepts (**87.31%** on non-empty text/OCR; median top-1 cosine `0.2051`). |
| **Human Gold Benchmark** | **540 scenes** (24 videos) | 240 pilot + 300 label-blind round-2 (**211** humorous = 39.07%, **329** non-humorous = 60.93%). |
| **Inter-Annotator Consistency Baseline** | **61.00%** ($N = 100$, $\kappa = 0.2383$) | 61/100 exact pairwise agreement; 39 disagreements adjudicated. Reported as a realistic human consistency baseline, not a hard ceiling. |

---

## Locked Experimental Results (Zero Speaker & Studio Leakage)

All text vectorizers, SVD layers, scalers, and prior counts are fit strictly inside each training fold under **5-Fold `GroupKFold` by `video_id`** (Protocol 1) or **18-Channel Train $\rightarrow$ 6-Channel OOD Holdout** (Protocol 2).

<p align="center">
  <img src="docs/paper_figures/fig4_quantitative_dashboard.png" alt="MMHD Quantitative Results Dashboard" width="96%">
</p>

### 1. Master Human Gold Benchmark ($N = 540$, Fixed Threshold $t = 0.50$)

| Model / Configuration (Zero Speaker & Studio Leakage) | Acc (%) | 95% Boot. CI | Macro F1 (%) | Bal. Acc (%) | ROC-AUC | McNemar $p$ vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline (Always `non_humorous`) | 60.93 | [56.75, 64.95]\* | 37.86 | 50.00 | 0.5000 | — |
| Human Pairwise Agreement Baseline ($N = 100$, $\kappa = 0.2383$) | 61.00 | — | 59.84 | — | — | — |
| End-to-End Neural `CIRMNet` (Real Dual-ViT + Text + OCR) | 44.07 | [38.67, 49.18] | 43.82 | 47.81 | 0.4552 | `<0.0001` |
| Unimodal Text + OCR Only (TF-IDF + Balanced LR) | 58.89 | [54.48, 63.12] | 58.14 | 58.78 | 0.6109 | `0.0072` |
| Raw Zero-Shot MLLM (`Gemini 3.5 Flash-Lite`, Stages 8–11) | 59.63 | [53.58, 65.69] | 50.30 | 52.68 | 0.5601 | `0.0263` |
| Linear Multi-Image Proxy (Dual-ViT Shift + Text + OCR) | 59.63 | [55.43, 63.60] | 59.16 | 60.16 | 0.6311 | — |
| Unimodal Acoustic Prosody Only (13 Voice Features) | 62.04 | [58.09, 65.87] | 61.58 | **62.64** | 0.6876 | `0.1592` |
| Raw Multimodal Ensemble (No MLLM, No Cultural RAG) | **65.93**† | [61.40, 69.85] | 61.98 | 61.84 | 0.6764 | — |
| Raw Multimodal + 5,125 Western Cultural RAG (No MLLM) | 64.81† | [59.96, 69.49] | 60.42 | 60.42 | 0.6835 | — |
| MMHD w/o Acoustic Prosody (13 Voice Features Removed) | 58.89 | [55.22, 62.36] | 54.93 | 55.04 | 0.6210 | **`0.00027`** |
| MMHD w/o Stage-4 Dual-ViT Cross-Image Shift | 65.37† | [62.34, 68.57] | **62.52** | 62.32 | 0.6778 | — |
| MMHD (12-Stage w/o Cultural RAG) | 65.37† | [61.72, 68.81] | 62.43 | 62.23 | **0.6965** | `1.0000` |
| **Full 12-Stage MMHD (+ 5,125 Western Cultural RAG)** | **65.37**† | **[62.38, 68.32]** | **62.43** | **62.23** | **0.6862** | — |

<sub>\* Wilson 95% binomial CI for deterministic majority class; all other CIs are 2,000-replicate paired video-cluster bootstraps. † denotes $p < 0.05$ above 61.00% human consistency baseline (one-sided binomial).</sub>

### 2. Zero-API Distilled Student ($N = 7,289$) & 6-Channel OOD Transfer

| Evaluation Split & Model (Zero MLLM Calls at Test Time) | Acc (%) | Macro F1 (%) | Bal. Acc (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **5-Fold GroupKFold Student — Full Corpus ($N = 7,289$)** | **73.26** | **69.10** | **68.71** | **0.7733** |
| 5-Fold GroupKFold Student — Gold OOF ($N = 540$, Uncalibrated) | 50.93 | 49.00 | 57.94 | 0.6975 |
| 5-Fold GroupKFold Student — Gold OOF ($N = 540$, +Bayes Prior Cal.) | **64.44** | 50.85 | 55.61 | 0.6803 |
| **6-Channel OOD Gold ($N = 136$) — Text + OCR Only** | 61.03 | 51.99 | 52.34 | 0.6309 |
| 6-Channel OOD Gold ($N = 136$) — Raw Multimodal Student (No RAG) | 68.38 | 44.70 | 52.22 | 0.6918 |
| 6-Channel OOD Gold ($N = 136$) — Raw Multimodal Student + Western RAG | 68.38 | 46.48 | 52.78 | 0.7077 |
| **6-Channel OOD Gold ($N = 136$) — Audio Prosody Only (13 Features)** | **73.53** | **67.64** | **66.74** | **0.7265** |

### 3. Acoustic Interpretability & Class-Balanced Selective Abstention

<p align="center">
  <img src="docs/paper_figures/fig5_interpretability_and_abstention.png" alt="Acoustic Prosody Effects and Selective Abstention Curves" width="96%">
</p>

* **Selective Abstention ($N = 540$):** At 25% coverage ($N = 136$), class-balanced abstention reaches **75.00% Acc** (Wilson 95% CI `[67.10, 81.52]`), **70.32% Macro F1** (+11.40 pts over global margin's 58.92%), **71.83% Bal. Acc**, and **0.7554 ROC-AUC**.
* **Pre-Registered Vision Encoder Ablation ($N = 391$, Holm–Bonferroni $\alpha = 0.05$):** `DINOv2-small` (**57.10% Macro F1, 0.5805 AUC**) beats handcrafted image cues (**49.78% F1, 0.4565 AUC**; $+0.1240$ AUC, 95% CI `[+0.0197, +0.2175]`), `ViT-base` (50.98% / 0.5020), and `SigLIP-base` (51.69% / 0.5003).
* **Stage-11 Explanations & Counterfactuals ($N = 7,289$):** **80.92%** complete explanations and **80.79%** complete counterfactual "what-if" edits. On a 50-scene audit, the automated structural baseline scores $4.80 \pm 0.40$ (cultural fit), $5.00 \pm 0.00$ (counterfactual structure), and $4.54 \pm 0.50$ (multimodal grounding) out of 5; a standalone offline browser rater (`build_blind_rater.py`) is included for blind dual-rater human verification.

---

## Repository Structure

```text
MMHD/
├── README.md                          # Paper-locked project documentation
├── build_blind_rater.py               # Offline single-file HTML blind rater & dual-rater alpha scorer
├── apply_sprint4_sync.py              # Local patch verifier & paper-consistency auditor
├── generate_paper_figures.py          # Reproducible camera-ready vector figure generator (Figs. 1–6)
├── docs/paper_figures/                # Display PNGs rendered from camera-ready vector PDFs
├── paper_figures/                     # Publication-grade Liberation-Sans TrueType vector PDFs
├── annotations/                       # Annotation guidelines and 540 Human Gold label metadata
├── src/
│   ├── text_utils.py                  # Shared clean dict-unwrapping, masking, Bayes prior & abstention helpers
│   ├── cultural_rag.py                # Stage 7: 5,125-entry Western Cultural KB TF-IDF retriever
│   ├── mllm_pipeline.py               # Stages 8–11: Gemini 3.5 Flash-Lite structured reasoning & checkpointing
│   ├── evaluate_proposed_540.py       # Stage 8–11 checkpointed evaluation runner on 540 Gold scenes
│   └── run_paper_final_locked.py      # Master zero-leakage benchmark reproducing Tables II–III & JSON lock
├── results/                           # Locked JSON audits (large CSV/joblib outputs gitignored)
└── sample_clips/                      # Local extracted media (gitignored to respect YouTube terms)
```

---

## Quickstart & Reproducing Locked Paper Numbers

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify repository sync & run unit checks on shared utilities
python apply_sprint4_sync.py --check

# 3. Reproduce the locked zero-leakage benchmark (Tables II & III, CIs, McNemar tests, OOD split)
python src/run_paper_final_locked.py

# 4. Regenerate all 6 publication-grade figures (PDF + PNG)
python generate_paper_figures.py

# 5. (Optional) Launch portable offline blind human audit pack for 50 explanations
python build_blind_rater.py
```

---

## Limitations, Ethics & Reproducibility

* **Limitations:** (1) 540 scenes carry Human Gold labels, and 81.5% (240 pilot + 200 single-rater round-2) were labeled by a single annotator; (2) the 5,125-entry KB targets Western English comedy matching the 24 source videos and requires regional KBs for non-Western humor; (3) the 50-scene explanation scores come from an automated rubric (blind dual-rater tooling is included via `build_blind_rater.py`); and (4) fine-grained pragmatic intent tags (`sarcasm`, `irony`) and humor targets are MLLM-derived helper features without separate human ground truth.
* **Ethics:** All 24 source videos are public YouTube clips used solely for non-commercial academic research. Raw video and extracted media files in `sample_clips/` are excluded from Git via `.gitignore` to respect platform terms.

---

## Citation

If you use MMHD, the 5,125-entry Western Cultural KB, or our zero-leakage evaluation protocols, please cite:

```bibtex
@inproceedings{adnan2026mmhd,
  author    = {Mohd Adnan and Saurav Yadav and Ringki Das},
  title     = {MMHD: Culture-Grounded Multimodal Humor Detection in Real-World Conversations},
  booktitle = {Proc. IEEE Conference},
  year      = {2026},
  note      = {Code and locked benchmarks: https://github.com/adnan36609/MMHD}
}
```
