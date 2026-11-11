# MMHD Phase-II — Session Handoff

**Document status:** Milestone 1 completed; handoff to Milestone 2
**Last updated:** 12 November 2026
**Current branch:** `feature/mentor-architecture-v0.9`
**Phase-I baseline:** `1835a07`
**Baseline tag:** `mmhd-phase1-baseline`

## 1. Current Project State

Phase-I is preserved as the frozen baseline. Phase-II work is being developed additively on `feature/mentor-architecture-v0.9`.

The baseline tag `mmhd-phase1-baseline` points to commit `1835a07`. The original `main` branch has not been modified by this work.

- **Milestone 0 (Baseline Hardening):** Completed and verified. Test suite (`tests/`, 16 tests) passing. 71 curated Phase-I artifacts cataloged.
- **Milestone 1 (Nested Probability Calibration):** Completed. Two nested source-video-grouped calibration experiments (EXP-P2-01 and EXP-P2-02) have finished execution and evaluation.
- **Milestone 2 (Controlled Encoder Ablations):** Next phase to be authorized.

## 2. Milestone Deliverables

### Milestone 0 Deliverables
* `docs/phase2/README.md` — Phase-II overview and navigation.
* `docs/phase2/implementation_status.md` — status assessment of the mentor's architecture.
* `docs/phase2/research_protocol.md` — evaluation, leakage prevention, calibration, ablation, and reporting rules.
* `docs/phase2/artifact_manifest.md` — curated inventory and artifact-preservation policy.
* `docs/phase2/experiment_log.md` — Phase-I results, verification records, and Phase-II experiment register.
* `results/phase1_artifact_inventory.json` — machine-readable curated artifact inventory (71 artifacts).
* `src/generate_artifact_inventory.py` — inventory generation script.
* `tests/` — standard-library automated checks (16 passing tests).

The inventory covers 71 curated primary artifacts identified during the audit. It is not an exhaustive inventory of every image, audio segment, or generated file.

### Milestone 1 Deliverables
* `src/calibrate_late_fusion_nested.py` — 5×5 nested GroupKFold calibration script for text+audio late fusion (EXP-P2-01).
* `src/calibrate_audio_nested.py` — 5×5 nested GroupKFold calibration script for audio-only fallback model (EXP-P2-02).
* `results/phase2_v09/exp_p2_01_nested_calibration/` — EXP-P2-01 outputs:
  * `metrics.json` (authoritative metrics, Brier, Log Loss, ECE, bootstrap CIs)
  * `oof_predictions.csv` (sample-level raw, Platt, isotonic predictions with outer fold assignments)
  * `calibration_fit_predictions.csv` (inner OOF fit predictions)
  * `reliability_diagram.png` (10-bin equal-frequency reliability curve)
* `results/phase2_v09/exp_p2_02_audio_calibration/` — EXP-P2-02 outputs:
  * `metrics.json` (authoritative metrics and bootstrap comparisons)
  * `oof_predictions.csv` (sample-level out-of-fold calibrated probabilities)
  * `calibration_fit_predictions.csv` (inner fold calibration fit predictions)
  * `fold_audit.csv` (outer/inner fold sample and cluster audit; confirms 0 group leakage)
  * `reliability_diagram.png` (reliability curves for audio-only model)

## 3. Verification Results & Historical Fold Limitations

The baseline verification reported:
* 16 automated tests passed.
* 0 test failures.
* 0 test errors.
* `git diff --check` reported no whitespace errors.
* No new dependencies or model downloads were required.
* No Phase-I source files, datasets, annotations, or results were modified.

Run the tests before staging or committing:
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

**Critical Caveat on Historical Folds:**
The historical Phase-I late-fusion OOF file does not contain a `fold` column. Therefore, exact historical sample-to-fold assignments cannot be independently recovered from that file. The grouping test in `tests/test_grouping_and_folds.py` checks a deterministic GroupKFold-style reconstruction, group separation, and aggregate fold-size agreement. It must not be described as proof of the exact original fold assignments.

**Mandatory Future OOF Schema:**
All future out-of-fold prediction outputs must include the standard six-column schema:
`sample_id, video_id, fold, y_true, y_pred, p_humorous`

## 4. Important Phase-I Findings

The following findings must remain accurately represented in future reports:
* 7,368 candidate records were processed.
* 7,289 records were accepted and 79 rejected.
* The dataset contains 24 source videos.
* The primary complete-case evaluation used 391 samples.
* Primary late-fusion macro F1 was 0.6306.
* Audio-only macro F1 was 0.6248.
* The late-fusion improvement over audio-only was small, and its reported bootstrap confidence interval included zero.
* The five-stream evaluation did not show that adding more modalities consistently improved performance.
* Annotation agreement was 61% raw agreement, with Cohen's kappa of 0.2383.

These results do not justify claiming that the full multimodal conversational architecture is already implemented or that additional modalities reliably improve humor detection.

## 5. Milestone 1 Experimental Findings & Scientific Conclusions

### Experiment EXP-P2-01: Text + Audio Late-Fusion Nested Calibration
* **Cohort:** 391 complete-case samples across 24 source videos (179 humorous, 212 non-humorous).
* **Protocol:** 5-fold outer `GroupKFold` / 5-fold inner `GroupKFold` grouped strictly by `video_id`. Calibrators fitted solely on inner OOF predictions from outer training groups. Outer test labels never seen during calibration fitting. Parity check vs. historical late-fusion baseline verified (max absolute error: $9.8 \times 10^{-7}$).
* **Primary Metrics:**
  * Raw: Brier = 0.234841, Log Loss = 0.662456, ECE = 0.055078
  * Platt: Brier = 0.234366, Log Loss = 0.661571, ECE = 0.054799
  * Isotonic: Brier = 0.234011, Log Loss = 0.747413, ECE = 0.058829
* **Bootstrap Comparison (2,000 paired video-cluster replicates, seed 42):**
  * All 95% percentile confidence intervals for $\Delta = \text{raw} - \text{calibrated}$ include zero:
    * Platt Brier Δ: $[-0.00558, +0.00701]$, Log Loss Δ: $[-0.01156, +0.01419]$, ECE Δ: $[-0.03174, +0.04636]$
    * Isotonic Brier Δ: $[-0.00733, +0.00831]$, Log Loss Δ: $[-0.27837, +0.01650]$, ECE Δ: $[-0.03407, +0.06262]$
* **Epistemic Conclusion:** Neither method achieved statistically reliable calibration improvement. Isotonic regression markedly worsened log loss (0.6625 → 0.7474). **Raw late-fusion probabilities are retained as the baseline.**

### Experiment EXP-P2-02: Audio-Only Baseline Nested Calibration
* **Cohort:** Same 391 complete-case samples across 24 source videos.
* **Protocol:** Identical 5×5 nested `GroupKFold` protocol applied to the 13-feature audio baseline. Zero video-group leakage verified (`source_video_overlap = 0` in all outer folds).
* **Primary Metrics:**
  * Raw: Brier = 0.233395, Log Loss = 0.663435, ECE = 0.061943
  * Platt: Brier = 0.233114, Log Loss = 0.659186, ECE = 0.059937
  * Isotonic: Brier = 0.233821, Log Loss = 0.662617, ECE = 0.064401
* **Bootstrap Comparison (2,000 paired video-cluster replicates, seed 42):**
  * All 95% percentile confidence intervals include zero:
    * Platt Brier Δ: $[-0.00895, +0.01014]$, Log Loss Δ: $[-0.01621, +0.02692]$, ECE Δ: $[-0.05088, +0.04898]$
    * Isotonic Brier Δ: $[-0.00720, +0.00648]$, Log Loss Δ: $[-0.01534, +0.01701]$, ECE Δ: $[-0.06056, +0.03551]$
* **Epistemic Conclusion:** Calibration gains are statistically inconclusive. Platt point estimates are slightly favorable, but no metric difference is reliably separated from zero. **Raw audio-only probabilities are retained as the baseline.**

### Critical Methodological Limitations
1. **Cluster size constraint:** Only 24 source videos exist in the dataset; cluster-bootstrap percentiles have inherent variance.
2. **Evaluation scope:** Experiments evaluated the 391 complete-case samples; they do **not** validate calibration across the entire 7,289 accepted corpus.
3. **Fallback population unverified:** EXP-P2-02 does not validate calibration on the 616 audio-only fallback records across the full corpus.
4. **Honest reporting:** Inconclusive calibration is a standard scientific finding for small, clustered datasets. It confirms the necessity of rigorous nested evaluation rather than unvalidated post-hoc scaling.

## 6. Architecture Status Summary

The implementation status codes (A–F only) remain:
* **A (Implemented and Verified):**
  * Component 9: Humor Detection Head (Primary text-audio late fusion baseline on 391 samples).
  * Component 13: Final Output (Structured full-corpus CSV exports and Streamlit dashboard).
* **C (Partially Implemented):**
  * Component 1: Multimodal Conversation Input (Media extraction exists; lacks speaker IDs and conversational turn structure).
* **D (Prototype / Exploratory):**
  * Component 2: Modality-Specific Encoders.
  * Component 3: Multimodal Alignment.
  * Component 4: Cross-Image Reasoning.
  * Component 5: Conversation Memory Module.
  * Component 10: Target Identification.
  * Component 11: Explanation Generator.
  * Component 12: Confidence Estimator — **Retains status D**. Nested calibration was formally evaluated in Milestone 1, but inconclusive results require retaining raw margins and raw probabilities as the baseline.
* **E (Not Implemented):**
  * Component 6: Speaker-Listener Graph.
  * Component 7: Cultural RAG Module.
  * Component 8: Multimodal Large Language Model (MLLM).

The current system must not be represented as having a validated speaker-listener graph, conversational memory, cultural RAG, or integrated MLLM pipeline.

## 7. Research and Implementation Safeguards

All future work must follow these principles:

1. Preserve the Phase-I baseline and its artifacts without modification.
2. Use source-video-grouped evaluation to prevent leakage between training and validation groups.
3. Use nested, group-aware procedures for tuning and probability calibration (never fit calibrators on test data or pooled unnested predictions).
4. Evaluate calibration using appropriate metrics such as Brier score, log-loss, ECE, and reliability diagrams.
5. Interpret statistical uncertainty cautiously because the dataset contains only 24 independent source-video groups.
6. Treat pretrained encoders (WavLM, HuBERT, SigLIP, DINOv2) as candidate hypotheses for controlled comparison, not guaranteed improvements.
7. Do not equate chronological neighboring scenes with conversational memory.
8. Implement a speaker-listener graph only if the available data supports reliable speaker, turn, and listener-interaction evidence.
9. Build cultural RAG from curated, relevant sources and evaluate retrieval quality.
10. Use structured, evidence-grounded MLLM outputs. Do not request hidden chain-of-thought or present generated rationales as causal explanations.
11. Preserve binary humor detection unless the research scope is explicitly changed.
12. Record unsuccessful experiments and negative results with equal rigor.

## 8. Next Steps — Milestone 2 Authorization

With Milestone 1 completed and documented, the following experiments are proposed for Milestone 2 and subsequent work. None is authorized for execution until the user explicitly approves it:
1. **EXP-P2-03 (Milestone 2):** Controlled Vision Encoder Ablation (Color/Gradient Stats vs. SigLIP / DINOv2 embeddings on 391 complete-case samples).
2. **EXP-P2-08 (Milestone 2):** Controlled Audio Encoder Ablation (13 Handcrafted Features vs. Pretrained WavLM embeddings on 391 complete-case samples).
3. **EXP-P2-04 (Milestone 3):** Gated Multimodal Alignment (GMU) vs. Fixed 50:50 Late Fusion.

Keep all Phase-II experiment outputs under `results/phase2_v09/`. Record code, configuration, metrics, and limitations for every experiment.
Do not begin model training, download large models, or install new dependencies without explicit task authorization.

## 9. Git Status and Preservation Instructions

### Current Working Tree State
* **Tracked, modified, and unstaged files:**
  * `docs/phase2/SESSION_HANDOFF.md`
  * `docs/phase2/artifact_manifest.md`
  * `docs/phase2/experiment_log.md`
  * `docs/phase2/implementation_status.md`
* **Untracked files:**
  * `src/calibrate_late_fusion_nested.py`
  * `src/calibrate_audio_nested.py`
  * `results/phase2_v09/`
* **Untracked and preserved backup:**
  * `docs/phase2_backup_20261112_024630/` (do not delete or modify)

### Commit and Push Instructions
Phase-I files remain completely untouched. No Milestone 1 commit or push has been made.

Before committing:
1. Run the complete test suite:
   ```powershell
   python -m unittest discover -s tests -p "test_*.py" -v
   ```
2. Run `git diff --check`.
3. Inspect `git status --short`.
4. Review every modified and untracked file.
5. Stage only the intended additions and documentation updates:
   ```powershell
   git add docs/phase2/ results/phase2_v09/ src/calibrate_late_fusion_nested.py src/calibrate_audio_nested.py
   ```
6. Inspect the staged changes with `git diff --cached`.
7. Commit only after the user explicitly approves.

Push only to the user's `origin` remote. Never push these changes to the `junior` remote.
Do not amend or rewrite the Phase-I baseline commit or move the baseline tag.

---

**Handoff boundary:** Milestone 1 nested calibration documentation and verification are complete. The next milestone requires a separate explicit user decision.
