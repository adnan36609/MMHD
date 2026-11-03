# Phase-II Experiment & Verification Log

This ledger records historical Phase-I experimental benchmarks, Milestone 0 verification runs, and future Phase-II experimental outcomes.

---

## 1. Phase-I Benchmark Baselines (Historical Reference)

### Experiment EXP-01: Primary Complete-Case Multimodal Evaluation
- **Date Recorded:** 18 October 2026
- **Dataset Subset:** 391 complete-case annotated samples from 24 source videos (179 humorous, 212 non-humorous). Excluded: 143 missing text, 6 missing visual features.
- **Evaluation Protocol:** 5-fold `GroupKFold` grouped by source video (`video_id`). Decision threshold: 0.5.
- **Artifacts:** `results/expanded_540/late_fusion/metrics.json`, `results/expanded_540/late_fusion/oof_predictions.csv`, `results/expanded_540/late_fusion/bootstrap_comparison.json`.

| Configuration | Model Architecture | Accuracy | Balanced Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Text-only | TF-IDF (word+char) + LogisticRegression | 54.99% | 55.45% | 0.5498 | 0.5482 |
| Audio-only | 13 Acoustic Features + StandardScaler + LogisticRegression | 62.66% | 62.52% | 0.6248 | 0.6596 |
| Feature-level Fusion | Concatenated TF-IDF + Acoustic Features + LogisticRegression | 61.89% | 61.51% | 0.6153 | 0.6438 |
| Equal-Weight Late Fusion | Deterministic 50:50 average of text & audio OOF probabilities | **63.17%** | **63.17%** | **0.6306** | 0.6507 |

- **Statistical Significance (Bootstrap Analysis):**
  - Observed Macro F1 Difference ($\Delta = \text{Late Fusion} - \text{Audio-only}$): **+0.005839** (+0.58%).
  - 5,000-replicate Paired Cluster Bootstrap 95% Confidence Interval: **$[-0.0270, +0.0390]$**.
  - Fraction of bootstrap replicates $\Delta > 0$: **65.32%**.
  - **Epistemic Conclusion:** The interval includes zero; late fusion does not establish a statistically significant gain over audio-only.

---

### Experiment EXP-02: Five-Stream Multimodal Common-Subset Ablation
- **Date Recorded:** 18 October 2026
- **Dataset Subset:** 343 complete-case annotated samples from 24 source videos (138 humorous, 205 non-humorous). Excluded: 197 samples lacking OCR text.
- **Evaluation Protocol:** 5-fold `GroupKFold` grouped by source video (`video_id`).
- **Artifacts:** `results/expanded_540/five_stream_comparison/metrics.json`, `results/expanded_540/five_stream_comparison/oof_predictions.csv`.

| Configuration | Modalities Included | Accuracy | Balanced Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Majority Baseline | Constant non-humorous prediction | 59.77% | 50.00% | 0.3741 | 0.5000 |
| Text-only | Speech transcript TF-IDF | 59.18% | 59.70% | 0.5885 | 0.6361 |
| Audio-only | 13 acoustic features | 60.93% | **61.16%** | **0.6047** | 0.6436 |
| Visual-only | 24 color/gradient statistics | 51.02% | 50.74% | 0.5038 | 0.4905 |
| OCR-only | Raw EasyOCR transcript TF-IDF | 61.81% | 55.50% | 0.5307 | 0.5735 |
| Text + OCR | Text + OCR TF-IDF | 62.39% | 57.64% | 0.5694 | 0.6277 |
| Text + Audio | Text + Audio features | 61.22% | 60.81% | 0.6045 | 0.6430 |
| Audio + OCR | Audio + OCR features | 60.06% | 58.53% | 0.5852 | 0.6206 |
| Text + Audio + Visual | Text + Audio + 24 visual features | 50.73% | 50.14% | 0.4990 | 0.5065 |
| Text + Audio + OCR | Text + Audio + OCR features | 59.77% | 58.53% | 0.5845 | 0.6231 |
| Text + Audio + Visual + OCR | Text + Audio + Visual + OCR | 52.48% | 51.13% | 0.5108 | 0.5235 |
| All Five Streams | Text + Audio + Visual + OCR + Emoji | 53.94% | 52.58% | **0.5253** | 0.5404 |

- **Key Finding:** Adding low-level visual and uncleaned OCR features strictly degraded audio-only classification (Macro F1 dropped from 0.6047 to 0.5253).

---

### Experiment EXP-03: Phase-I Exploratory Research Branches

| Run ID | Exploration Theme | Dataset Size | Architecture Tested | Metric (Macro F1) | Outcome & Key Limitation |
|---|---|---|---|---:|---|
| **EXP-03A** | Semantic Sentence Embeddings | 397 samples | Frozen `all-MiniLM-L6-v2` + LogisticRegression | 0.5755 | Outperformed TF-IDF (0.5416) by +0.0339 F1 across 397 text samples. |
| **EXP-03B** | Semi-Supervised Pseudo-Labeling | 397 labeled + 5,277 unlabeled | 1-round pseudo-labeling (0.9 confidence threshold) | 0.5755 | **0 pseudo-labels selected** across all folds; yielded identical score to supervised MiniLM ($\Delta = 0.0$). |
| **EXP-03C** | Chronological Scene Context | 391 samples | Target text + Neighboring scene text TF-IDF | 0.5471 | Underperformed baseline (0.6306) by -0.0835 F1; scene cuts are an unverified proxy for dialogue. |
| **EXP-03D** | Cross-Frame ViT Difference | 391 samples | Frozen `vit-base-patch16-224-in21k` frame difference | 0.5219 | Outperformed single frames (0.4575), but remained near random guessing ($<0.50$ AUC). |
| **EXP-03E** | Visual Late Fusion Weights | 391 samples | Text-Audio + ViT difference weighted blend | 0.6033 (wt 0.1) | Blending visual predictions strictly degraded baseline score at all tested weights (0.10–0.50). |
| **EXP-03F** | Text-Visual Cross-Attention | 391 samples | PyTorch 2-stage RoBERTa + ViT cross-attention | 0.5426 | Underperformed baseline by -0.0881 F1 ($95\%\,\text{CI}: [-0.1504, -0.0277]$); overfitted on small splits. |
| **EXP-03G** | OCR De-branding Sensitivity | 343 samples | Heuristic regex removal of channel watermarks | 0.4213 (OCR only) | The substantial performance reduction suggests that watermark or branding text may have contributed predictive signal. This experiment does not establish the causal source of that signal. |

---

## 2. Milestone 0 Verification Log

### Verification Run: V-01 (Automated Test Suite Execution)
- **Date:** 04 November 2026
- **Environment:** Windows 11, Intel 12th-Gen Core (12 logical cores), Python 3.15 standard library unittest.
- **Command:** `python -m unittest discover -s tests -p "test_*.py" -v`
- **Results:** 16 tests executed, **16 passed, 0 failed, 0 errors** (Elapsed runtime: 0.55s).

#### Independent Metric Recalculation Results:
1. **Primary Late Fusion (391 Samples):**
   - Recalculated Text-only Macro F1: `0.549846` (Matches saved `metrics.json` within $10^{-6}$)
   - Recalculated Audio-only Macro F1: `0.624809` (Matches saved `metrics.json` within $10^{-6}$)
   - Recalculated Equal-Weight Late Fusion Macro F1: `0.630648` (Matches saved `metrics.json` within $10^{-6}$)
   - Recalculated Balanced Accuracy: `0.631680` (Matches saved `metrics.json` within $10^{-6}$)
   - Recalculated Difference ($\Delta$): `+0.0058387` (Verified exact)
2. **Five-Stream Ablation (343 Samples):**
   - Recalculated Audio-only Macro F1: `0.604730` (Matches saved `metrics.json` within $10^{-6}$)
   - Recalculated All 5 Streams Macro F1: `0.525314` (Matches saved `metrics.json` within $10^{-6}$)
3. **Double-Annotation Agreement (100 Samples):**
   - Observed Agreement: `61.00%` (61/100 matches)
   - Expected Chance Agreement ($p_e$): `0.4880`
   - Cohen's Kappa: `0.2383` (Verified exact)

---

## 3. Phase-II Planned Experiment Register (Milestone 1+)

| Planned Run ID | Target Milestone | Objective & Hypothesis | Evaluation Protocol | Status |
|---|---|---|---|:---:|
| **EXP-P2-01** | Milestone 1 | Nested Source-Video Platt Scaling & Isotonic Calibration | Inner-OOF calibration evaluated on outer held-out folds (ECE, Brier) | Proposed — awaiting authorization |
| **EXP-P2-02** | Milestone 2 | Controlled Audio Encoder Ablation: 13 Features vs. Pretrained WavLM | 391 complete-case 5-fold GroupKFold with cluster bootstrap CI | Pending |
| **EXP-P2-03** | Milestone 2 | Controlled Vision Encoder Ablation: Color Stats vs. SigLIP / DINOv2 | 391 complete-case 5-fold GroupKFold with cluster bootstrap CI | Pending |
| **EXP-P2-04** | Milestone 3 | Gated Multimodal Alignment (GMU) vs. Fixed 50:50 Late Fusion | 343 complete-case 5-stream GroupKFold with modal dropout | Pending |
| **EXP-P2-05** | Milestone 4 | Multi-speaker & Dialogue Continuity Diagnostic | Audit of 540 scenes for speaker turns and listener reaction availability | Pending |
| **EXP-P2-06** | Milestone 5 | Grounded Rationale Generation & Extractive Target Evaluation | Precision/recall against verified target subset; non-causal evaluation | Pending |
| **EXP-P2-07** | Milestone 6 | External Benchmark Transfer Evaluation on UR-FUNNY | Cross-dataset zero-shot and fine-tuned transfer | Pending |
