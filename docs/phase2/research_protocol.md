# Phase-II Research Protocol & Methodological Standards

**Document Purpose:** This document defines the mandatory experimental rules, evaluation procedures, statistical standards, and scientific boundaries for all Phase-II research in MMHD v0.9.

---

## 1. Experimental Design & Cross-Validation Rules

### Rule 1.1: Source-Video-Grouped Outer Cross-Validation
All supervised models must be evaluated using **source-video-grouped cross-validation** (e.g. 5-fold `GroupKFold` grouped by `video_id`).
- Under no circumstances may scenes from the same source video appear in both the training set and the validation/test set of any fold.
- Automated tests (`tests/test_grouping_and_folds.py`) must verify that $\text{Train}_{\text{videos}} \cap \text{Val}_{\text{videos}} = \emptyset$ for every evaluation partition.

### Rule 1.2: Inner Grouped Validation for Hyperparameter & Architecture Selection
Model selection, regularization penalty tuning, dimensionality reduction, feature selection, and early stopping must be conducted strictly on an **inner grouped validation split** formed exclusively from the outer training videos.
- The outer test fold videos must remain completely untouched until model parameters and hyperparameters are frozen.

### Rule 1.3: Leakage-Free, Nested Probability Calibration Protocol
Probability calibrators (e.g., Platt Scaling via logistic calibration or Isotonic Regression) must **never be fit and evaluated on the same pooled out-of-fold predictions**.
- **Mandatory Procedure:**
  1. For each outer fold $k$, generate uncalibrated validation logits on inner folds using only outer training videos.
  2. Fit the calibration mapping $g: \hat{y} \mapsto P(Y=1 \mid \hat{y})$ strictly on these inner validation predictions.
  3. Apply the frozen mapping $g$ to the outer held-out validation fold.
  4. Evaluate calibration quality strictly on the outer folds using Expected Calibration Error (ECE) with equal-frequency binning, Brier Score, and reliability diagrams.

---

## 2. Statistical Rigor & Comparative Evaluation

### Rule 2.1: Controlled Comparisons on Identical Complete-Case Subsets
When comparing different modalities, encoders, or fusion strategies:
- Comparisons must be conducted on **identical complete-case subsets** (e.g., the 391-sample complete-case set with text, audio, and visual features, or the 343-sample set with OCR).
- Never rank or compare performance metrics across different evaluation subsets as though they were a single experiment.

### Rule 2.2: Uncertainty Estimation via Paired Video-Cluster Bootstrap
Point estimates of metrics (Macro F1, Accuracy, Balanced Accuracy) must not be reported without statistical uncertainty bounds.
- All pairwise model comparisons must report a **paired cluster bootstrap 95% confidence interval** (resampling source videos with $\ge 2,000$ replicates, seed-controlled).
- A candidate architecture or modality is considered to demonstrate a statistically meaningful gain only if the 95% bootstrap confidence interval for $\Delta = \text{Metric}_{\text{Candidate}} - \text{Metric}_{\text{Baseline}}$ lies strictly above zero ($P(\Delta > 0) \ge 0.95$).
**Small-cluster limitation:** The Phase-I dataset contains only 24 independent source-video groups. Cluster-bootstrap confidence intervals may therefore be unstable and must be interpreted cautiously. Failure to establish a statistically meaningful improvement does not establish equivalence between models.

### Rule 2.3: Removal of Arbitrary Performance Targets
Arbitrary performance targets (such as "Macro F1 > 0.52") are prohibited. Success is defined strictly through controlled comparisons against verified baselines, error analysis, and calibration reliability.

---

## 3. Modality & Architectural Disambiguation

### Rule 3.1: Pretrained Encoders as Controlled Hypotheses
Pretrained models (e.g., WavLM, HuBERT, SigLIP, DINOv2, DeBERTa-v3, MiniLM) must be treated as **candidate hypotheses requiring controlled ablation**, not predetermined architectural selections.
- Any proposed encoder must be directly benchmarked against the existing Phase-I baseline on the same source-video folds before adoption into the primary inference pipeline.

### Rule 3.2: Chronological Video Cuts vs. Conversational Dialogue Memory
- **Chronological Scene Context:** The textual/visual content of preceding and succeeding camera cuts ($N-1, N+1$) resulting from video editing. This is a descriptive scene-order proxy.
- **Conversational Memory:** Structured dialogue state tracking speaker turns, conversational topic call-backs, and audience interaction over a continuous temporal window ($\Delta t \le 60\,\text{s}$).
- Scene concatenation must be explicitly labeled as *"Adjacent Video-Cut Context"* and never claimed as verified conversational dialogue memory.

### Rule 3.3: Speaker-Listener Graph Feasibility Gating
Speaker-listener graph construction is deferred until its data prerequisites are verified:
- Run a quantitative feasibility diagnostic over the 540 annotated scenes measuring multi-speaker presence, dialogue continuity across scene cuts, and listener visual availability.
- If single-speaker monologues or rapid cutaways prevent reliable graph extraction, graph construction must be formally documented as infeasible for this dataset domain.

### Rule 3.4: Evidence-Grounded Rationales vs. Causal Explanations
LLMs do not possess causal access to human cognitive humor perception.
- Generated text must be designated as **"evidence-grounded rationales"** or **"interpretability rationales"**, not causal explanations.
- Every generated output must include an explicit disclaimer acknowledging its correlational, post-hoc nature.

### Rule 3.5: Validation Standards for Cultural RAG
Installing a vector database and indexing Wikipedia dumps does **not** constitute a validated cultural humor RAG system.
- Cultural RAG requires:
  1. Curated knowledge sources capturing comedic idioms, pop-culture tropes, and ConceptNet relations.
  2. Quantitative retrieval relevance evaluation (e.g., Hit@K) against human-annotated cultural reference tags.
  3. Controlled ablation proving that retrieved context improves held-out classification without introducing semantic drift.

---

## 4. Benchmark Disentanglement

### Rule 4.1: Sarcasm vs. Humor Benchmark Separation
- **MUStARD** is an external benchmark for multimodal *sarcasm* detection (ironic intent), not general humor detection. Conflating sarcasm with humor is scientifically invalid.
- General humor external benchmarking must use directly aligned humor datasets:
  - **UR-FUNNY:** Binary multimodal humor detection.
  - **M2H2:** Multimodal multiparty humor recognition.
- MUStARD may only be used for secondary, multi-task transfer studies exploring whether sarcasm-specific mechanisms generalize to sarcastic humor subcategories.

---

## 5. Artifact & Output Management

### Rule 5.1: Missing-Modality Integrity
When a modality is missing, damaged, or unextractable:
- The system must explicitly assign standard status flags (`empty` or `failed`).
- Fabricating synthetic text, average images, or silent audio is strictly prohibited.
- If primary inference cannot score a record, it must be explicitly labeled `unavailable` / `no_available_model`.

### Rule 5.2: Standardized Out-of-Fold Prediction Schema
All future Phase-II out-of-fold prediction files must serialize the following standardized schema:
```text
sample_id, video_id, fold, y_true, y_pred, p_humorous
```
- `sample_id`: Unique candidate/scene identifier.
- `video_id`: Source video identifier used for group splitting.
- `fold`: Outer fold number ($1 \dots K$) in which the sample was evaluated as held-out test data.
- `y_true`: Ground-truth human annotation label (`humorous` or `non_humorous`).
- `y_pred`: Model classification prediction at the 0.5 decision threshold.
- `p_humorous`: Predicted probability for the humorous class $\in [0.0, 1.0]$.
Additional auxiliary columns (such as modality-specific probabilities or raw logits) may be appended, but the core six fields are mandatory.

### Rule 5.3: Versioned Experiment Logging
All new experimental runs must:
1. Write outputs to dedicated, versioned subdirectories under `results/phase2_v09/`.
2. Save full metric JSONs with parameters, execution timestamps, software versions, and random seeds.
3. Register completed runs in [`experiment_log.md`](experiment_log.md).
