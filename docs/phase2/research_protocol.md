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

### Rule 2.4: Family-Wise Error Rate Control via Holm-Bonferroni Correction & Null-Centred Bootstrap
When evaluating multiple candidate pretrained backbones or representations against a common baseline:
- **Pre-Registration:** A single primary aggregation method (mean pooling) and a single primary outcome metric (Macro F1) must be pre-registered prior to hypothesis testing.
- **Locked Primary Hypothesis Family ($m=3$):**
  1. ViT-base (mean-pooled, 768 dimensions) vs. Handcrafted baseline (24 dimensions)
  2. SigLIP-base (mean-pooled, 768 dimensions) vs. Handcrafted baseline (24 dimensions)
  3. DINOv2-small (mean-pooled, 384 dimensions) vs. Handcrafted baseline (24 dimensions)
  *Dimensionality Specification:* Pretrained representations preserve their native dimensionality (768 for ViT-base and SigLIP-base, 384 for DINOv2-small, 24 for handcrafted statistics). DINOv2 embeddings must not be padded, truncated, or projected to 768 dimensions.
- **Correction Method:** The family-wise error rate ($\text{FWER} \le 0.05$) across the three primary comparisons is strictly controlled using the **Holm-Bonferroni step-down procedure**:
  - Rank unadjusted p-values ascending: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
  - Adjusted p-values: $p^{\text{adj}}_{(k)} = \min(1.0, \max_{j \le k} \{ (m - j + 1) \cdot p_{(j)} \})$.
  - Step-down stopping rule: A failed earlier rank ($p_{(k)} > \frac{\alpha}{m - k + 1}$ or $p^{\text{adj}}_{(k)} > \alpha$) halts rejection at all subsequent ranks $k' > k$.
- **Approximate Null-Centred Bootstrap Test:**
  Hypothesis test $p$-values are computed via a paired source-video cluster bootstrap ($B=2,000$ replicates, seed 42):
  1. Resample 24 `video_id` clusters with replacement, preserving cluster multiplicity (repeated cluster draws concatenate all associated sample indices without deduplication).
  2. Resample candidate and baseline predictions using the identical cluster draws.
  3. Recompute Macro F1 for both models on each replicate and calculate $\Delta^*_b = \text{MacroF1}^*_{\text{candidate}} - \text{MacroF1}^*_{\text{baseline}}$.
  4. Compute observed delta from original predictions: $\hat{\Delta} = \text{MacroF1}_{\text{candidate}} - \text{MacroF1}_{\text{baseline}}$.
  5. Centre bootstrap differences to impose the null hypothesis $H_0: \Delta = 0$:
     $$\text{centered\_error}_b = \Delta^*_b - \hat{\Delta}$$
  6. Calculate the two-sided approximate null-centred bootstrap $p$-value:
     $$p = \frac{1 + \sum_{b=1}^B \mathbb{I}(|\text{centered\_error}_b| \ge |\hat{\Delta}|)}{B + 1}$$
  *Methodological Classification:* This is an **approximate null-centred bootstrap test** (relying on translation invariance of the sampling distribution under $H_0$). It must **not** be described as an exact permutation test.
- **Decision Rule:** A candidate encoder is declared statistically superior to the handcrafted baseline if and only if its Holm-adjusted bootstrap $p$-value satisfies $p_{\text{adj}} \le 0.05$ and its 95% paired cluster bootstrap confidence interval strictly excludes zero.
- **Exploratory Analyses:** Secondary frame aggregations (such as absolute frame difference or concatenation) and secondary evaluation metrics (ROC-AUC, Brier score, Log loss) are designated as secondary exploratory analyses and must be reported as such without claiming primary superiority.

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
