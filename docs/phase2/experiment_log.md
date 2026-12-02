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

## 3. Phase-II Completed Experiments

### Experiment EXP-P2-01: Text + Audio Late-Fusion Nested Calibration
- **Date Completed:** 11 November 2026 (UTC: 2026-11-11T20:56:22)
- **Script:** `src/calibrate_late_fusion_nested.py` (untracked)
- **Artifacts:** `results/phase2_v09/exp_p2_01_nested_calibration/` (untracked)
  - `metrics.json`, `oof_predictions.csv`, `calibration_fit_predictions.csv`, `reliability_diagram.png`
- **Dataset Subset:** 391 complete-case annotated samples from 24 source videos (179 humorous, 212 non-humorous).
- **Base Predictor:** Fixed 50:50 arithmetic mean of TF-IDF + LogisticRegression text probability and 13-feature + StandardScaler + LogisticRegression audio probability (Phase-I equal-weight late fusion). Fusion weights not re-tuned.
- **Evaluation Protocol:** 5-fold outer `GroupKFold` / 5-fold inner `GroupKFold`, grouped by `video_id`. Calibrators fitted on inner OOF probabilities from outer-training videos only. Outer held-out videos not used to fit calibrators. Historical baseline parity check passed (max absolute probability difference: 9.8×10⁻⁷ < 2×10⁻⁶ tolerance).
- **Bootstrap:** 2,000-replicate paired source-video cluster bootstrap (seed 42). Delta = raw metric − calibrated metric; positive favours calibration.

**Primary Metric Results:**

| Metric | Raw | Platt | Isotonic |
|---|---:|---:|---:|
| Brier Score | 0.234841 | 0.234366 | 0.234011 |
| Log Loss | 0.662456 | 0.661571 | 0.747413 |
| ECE (10-bin equal-freq) | 0.055078 | 0.054799 | 0.058829 |

**Bootstrap Confidence Intervals (95th-percentile):**

| Metric | Platt CI | Isotonic CI |
|---|---|---|
| Brier Score Δ | [−0.00558, +0.00701] | [−0.00733, +0.00831] |
| Log Loss Δ | [−0.01156, +0.01419] | [−0.27837, +0.01650] |
| ECE Δ | [−0.03174, +0.04636] | [−0.03407, +0.06262] |

All 95% confidence intervals span zero. The proportion of bootstrap replicates with Δ > 0 ranged from 0.27 (isotonic log loss) to 0.76 (isotonic ECE).

**Conclusion:** Neither Platt scaling nor isotonic regression demonstrated a statistically reliable improvement in calibration quality relative to the raw probabilities. Isotonic calibration notably worsened log loss (raw 0.6625 → isotonic 0.7474); this worsening was not reliably excluded by the bootstrap CI due to the wide interval. Raw late-fusion probabilities are retained as the Phase-II confidence baseline.

**Caveats:**
1. Only 24 independent source-video clusters are available; bootstrap confidence intervals may be unstable.
2. Evaluation covers the 391-record complete-case subset only, not the full 7,289-record corpus.
3. Platt scaling is the pre-specified primary calibrator; isotonic regression was exploratory and may overfit at this sample size.
4. A calibration improvement does not by itself imply improved humor classification performance.

---

### Experiment EXP-P2-02: Audio-Only Model Nested Calibration
- **Date Completed:** 11 November 2026 (UTC: 2026-11-11T21:07:30)
- **Script:** `src/calibrate_audio_nested.py` (untracked)
- **Artifacts:** `results/phase2_v09/exp_p2_02_audio_calibration/` (untracked)
  - `metrics.json`, `oof_predictions.csv`, `calibration_fit_predictions.csv`, `fold_audit.csv`, `reliability_diagram.png`
- **Dataset Subset:** 391 complete-case annotated samples from 24 source videos (179 humorous, 212 non-humorous). Same cohort as EXP-P2-01.
- **Base Predictor:** 13 acoustic features + StandardScaler + class-weighted LogisticRegression (Phase-I audio-only baseline). Calibrated independently of the late-fusion predictor.
- **Evaluation Protocol:** 5-fold outer `GroupKFold` / 5-fold inner `GroupKFold`, grouped by `video_id`. Calibrators fitted on inner OOF probabilities from outer-training videos only. Fold audit confirmed `source_video_overlap = 0` across all five outer folds. Historical late-fusion parity check not applicable (audio-only experiment).
- **Bootstrap:** 2,000-replicate paired source-video cluster bootstrap (seed 42). Delta = raw metric − calibrated metric; positive favours calibration.

**Primary Metric Results:**

| Metric | Raw | Platt | Isotonic |
|---|---:|---:|---:|
| Brier Score | 0.233395 | 0.233114 | 0.233821 |
| Log Loss | 0.663435 | 0.659186 | 0.662617 |
| ECE (10-bin equal-freq) | 0.061943 | 0.059937 | 0.064401 |

**Bootstrap Confidence Intervals (95th-percentile):**

| Metric | Platt CI | Isotonic CI |
|---|---|---|
| Brier Score Δ | [−0.00895, +0.01014] | [−0.00720, +0.00648] |
| Log Loss Δ | [−0.01621, +0.02692] | [−0.01534, +0.01701] |
| ECE Δ | [−0.05088, +0.04898] | [−0.06056, +0.03551] |

All 95% confidence intervals span zero. Platt scaling showed marginally better point estimates across all three metrics, but no metric difference was reliably excluded from zero by the bootstrap.

**Conclusion:** Neither calibration method demonstrated a statistically reliable improvement over raw audio-only probabilities. Platt scaling has the best point estimates but the CI includes zero. Raw audio-only probabilities are retained as the Phase-II baseline for the audio-only fallback path. This experiment does not validate calibration quality for the separate audio-only fallback population (616 records) across the full corpus.

**Caveats:**
1. Only 24 independent source-video clusters are available; bootstrap confidence intervals may be unstable.
2. Evaluation covers the 391-record complete-case subset only, not the 616 audio-only fallback records.
3. Isotonic regression is exploratory and shows no reliable benefit at this sample size.
4. EXP-P2-02 does not supersede EXP-P2-01; the two experiments assess different predictors over the same cohort.

---

### Experiment EXP-P2-03: Controlled Vision Encoder Ablation (HISTORICAL – Pre‑evaluation)
- **Status:** IN PROGRESS (Feature extraction and independent artifact validation complete; nested cross-validation evaluation pending).
- **Date Updated:** 21 November 2026
- **Scripts:**
  - `src/extract_vision_embeddings_p2.py` (feature extraction entrypoint)
  - `src/evaluate_vision_ablation_p2.py` (5-fold GroupKFold evaluation with Holm-Bonferroni correction; not yet executed)
- **Artifacts:**
  - `results/phase2_v09/exp_p2_03_vision_ablation/siglip_mean_embeddings.csv` (complete, validated)
- **Model Checkpoint:** `google/siglip-base-patch16-224` (downloaded and cached; 768-dim pooled representations).
- **Dataset Subset:** 391 complete-case annotated samples from 24 source videos (179 humorous, 212 non-humorous). Exact 1:1 match with reference cohort `results/expanded_540/late_fusion/oof_predictions.csv`.
- **Extraction Specification:** Two keyframes per sample. Image-only pooling via `model.get_image_features(**inputs).pooler_output`. Temporal aggregation: mean pooling ($\frac{\text{embedding\_0} + \text{embedding\_1}}{2.0}$).
- **Validation Findings (Independent Validation Passed All 8 Checks):**
  1. Record count: Exactly 391 rows.
  2. Sample ID uniqueness: 391 unique sample IDs (0 duplicates).
  3. Reference cohort alignment: 100% exact set match and exact sequential order match with reference cohort.
  4. Embedding dimension: Exactly 768 dimensions across all frames (`embedding_0`, `embedding_1`) and aggregated vectors (`embedding`).
  5. Numerical integrity: 0 non-finite values (no NaN, Inf, or -Inf) across all 900,864 float values evaluated.
  6. Schema completeness: All required columns (`sample_id`, `video_id`, `embedding_0`, `embedding_1`, `embedding`) present with 0 nulls.
  7. Video ID alignment: 391/391 `video_id` mappings match reference cohort exactly (0 mismatches).
  8. Aggregation check: Mean aggregation verified within $10^{-5}$ floating-point tolerance across all 391 samples.
- **Unit Test Coverage:** 30 repository tests passing (including dedicated `tests/test_vision_ablation_p2.py` and `tests/test_siglip_inference.py`).
- **Methodological & Implementation Audit Corrections (Preparation Work):**
  - Evaluator updated to use an **approximate null-centred paired cluster bootstrap test** ($B=2,000$, seed 42), centering bootstrap errors under $H_0: \Delta=0$ via $\text{centered\_error} = \Delta^* - \hat{\Delta}$.
  - Pairing integrity assertions enforced before resampling (exact sample ID and video ID match, 0 duplicates, exactly 391 samples).
  - Holm-Bonferroni step-down procedure corrected to enforce the stopping rule via monotonic adjusted $p$-values and cumulative rejection gating.
  - Primary comparison family locked to $m=3$: {ViT-base (768-dim), SigLIP-base (768-dim), DINOv2-small (384-dim)} vs. Handcrafted baseline (24-dim) using mean temporal aggregation and Macro F1 metric ($\alpha=0.05$). Enforces native representation dimensions with zero padding, truncation, or projection.
  - Default handcrafted features path aligned to `results/phase2_v09/exp_p2_03_vision_ablation/handcrafted.csv`.
  - Test suite expanded with 10 dedicated tests covering fold disjointness, cluster multiplicity preservation, bootstrap determinism, integrity rejection, and Holm boundary stopping behavior.
- **Epistemic Note & Boundary:** Nested 5-fold `GroupKFold` evaluation has **not** been executed. No performance numbers, model superiority, or improvement claims are made. Handcrafted baseline, DINOv2, and ViT comparisons, secondary aggregations (diff/concat), and hypothesis testing remain pending. This work constitutes methodological preparation and evaluation hardening only.

---

## 4. Phase-II Experiment Register

| Run ID | Target Milestone | Objective & Hypothesis | Evaluation Protocol | Status |
|---|---|---|---|:---:|
| **EXP-P2-01** | Milestone 1 | Nested Source-Video Platt Scaling & Isotonic Calibration of Text+Audio Late Fusion | 5-fold outer / 5-fold inner GroupKFold; inner OOF calibration; ECE, Brier, Log Loss; 2,000-replicate cluster bootstrap | **COMPLETED** (inconclusive — retain raw probabilities) |
| **EXP-P2-02** | Milestone 1 | Nested Source-Video Platt Scaling & Isotonic Calibration of Audio-Only Baseline | 5-fold outer / 5-fold inner GroupKFold; inner OOF calibration; ECE, Brier, Log Loss; 2,000-replicate cluster bootstrap | **COMPLETED** (inconclusive — retain raw probabilities) |
| **EXP-P2-03** | Milestone 2 | Controlled Vision Encoder Ablation: Color Stats vs. SigLIP / DINOv2 / ViT | 391 complete-case 5-fold GroupKFold; mean pooling primary (Macro F1) with Holm-Bonferroni correction over {ViT, SigLIP, DINOv2} vs handcrafted baseline; 2,000-replicate cluster bootstrap CI | **IN PROGRESS** (SigLIP mean extraction & validation complete; evaluation pending) |
| **EXP-P2-04** | Milestone 3 | Gated Multimodal Alignment (GMU) vs. Fixed 50:50 Late Fusion | 343 complete-case 5-stream GroupKFold with modal dropout | Pending |
| **EXP-P2-05** | Milestone 4 | Multi-speaker & Dialogue Continuity Diagnostic | Audit of 540 scenes for speaker turns and listener reaction availability | Pending |
| **EXP-P2-06** | Milestone 5 | Grounded Rationale Generation & Extractive Target Evaluation | Precision/recall against verified target subset; non-causal evaluation | Pending |
| **EXP-P2-07** | Milestone 6 | External Benchmark Transfer Evaluation on UR-FUNNY | Cross-dataset zero-shot and fine-tuned transfer | Pending |
| **EXP-P2-08** | Milestone 2 | Controlled Audio Encoder Ablation: 13 Acoustic Features vs. Pretrained WavLM | 391 complete-case 5-fold GroupKFold with cluster bootstrap CI | Pending |

### Experiment EXP-P2-03: Controlled Vision Encoder Ablation (COMPLETED)

- **Date Completed:** 21 November 2026
- **Scripts:**
  - `src/extract_vision_embeddings_p2.py` (feature extraction entrypoint)
  - `src/evaluate_vision_ablation_p2.py` (5‑fold GroupKFold evaluation with Holm‑Bonferroni correction)
- **Artifacts:**
  - `results/phase2_v09/exp_p2_03_vision_ablation/handcrafted_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/vit_mean_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/siglip_mean_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/dinov2_mean_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/vit_diff_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/vit_concat_oof.csv`
  - `results/phase2_v09/exp_p2_03_vision_ablation/evaluation_summary.json`
- **Model Checkpoints:** `google/siglip-base-patch16-224`, `facebook/dinov2-small`, `google/vit-base-patch16-224-in21k`
- **Cohort:** 391 complete‑case samples (179 humorous, 212 non‑humorous) from 24 source videos.
- **Primary Metric:** Macro F1 (mean temporal aggregation).
- **Statistical Protocol:** Nested 5‑fold GroupKFold evaluation, 2,000‑replicate paired cluster bootstrap (seed 42), Holm‑Bonferroni correction (α = 0.05) across three primary comparisons.

#### Results Summary
| Representation | Dimensions | Fold Macro F1 mean ± SD | Pooled OOF Macro F1 | Pooled OOF ROC‑AUC |
|---|---:|---:|---:|---:|
| Handcrafted | 24 | 0.490396 ± 0.073460 | 0.497772 | 0.456493 |
| ViT mean | 768 | 0.506707 ± 0.041756 | 0.509840 | 0.501976 |
| SigLIP mean | 768 | 0.502332 ± 0.042022 | 0.516878 | 0.500264 |
| DINOv2 mean | 384 | 0.550110 ± 0.069795 | 0.570990 | 0.580531 |

**Statistical Comparisons vs. Handcrafted (Holm‑adjusted):**
- ViT mean: Δ = +0.012068, 95 % CI = [-0.102946, 0.116288], raw p = 0.827087, Holm p = 1.000 → not significant.
- SigLIP mean: Δ = +0.019106, 95 % CI = [-0.079139, 0.113027], raw p = 0.691654, Holm p = 1.000 → not significant.
- DINOv2 mean: Δ = +0.073218, 95 % CI = [-0.029169, 0.163440], raw p = 0.128436, Holm p = 0.385307 → not significant.

**Secondary Observation (Exploratory):** DINOv2 achieved the strongest ROC‑AUC (0.580531) with an observed difference of +0.124038 versus handcrafted (95 % CI = [0.019656, 0.217525]). Reported as exploratory.

**Interpretation:** DINOv2 shows the highest observed Macro F1, but statistical superiority over the handcrafted baseline was not established after Holm correction.
