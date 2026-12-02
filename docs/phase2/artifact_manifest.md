# Phase-I Curated Artifact Manifest & Provenance Catalog

**Scope Note:** This catalog documents a **curated inventory of 71 primary Phase-I research artifacts** (pipeline code, benchmark models, out-of-fold predictions, human annotations, and summary tables). It is intentionally **not an exhaustive listing of every generated file** in the repository (e.g. the 15,000+ extracted frame images and raw audio WAV slices stored across `sample_clips/` are tracked at the dataset level via their respective `dataset.json` manifests).

The complete machine-readable ledger is saved at:
[`results/phase1_artifact_inventory.json`](../../results/phase1_artifact_inventory.json).

---

## 1. Summary of Curated Inventory Audit

- **Total Curated Artifacts:** 71
- **Present Locally on Host:** 71 (100% verified on active filesystem)
- **Tracked in Git Repository:** 58
- **Locally Available but Git-Ignored:** 13 (Trained `.joblib` models, feature caches, raw annotation returns, and large prediction tables excluded per repository `.gitignore` policy)
- **Path Portability:** All 71 paths are strictly relative to the repository root (e.g. `src/candidate.py`, `results/full_corpus/humor_predictions.csv`). Zero machine-specific absolute paths, system usernames, or credentials exist in the inventory.

---

## 2. Curated Catalog by Functional Category

### A. Documentation & Configuration (Tracked & Manually Maintained)
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `readme.md` | Tracked | Present | Essential | Primary repository guide and workflow overview. |
| `MMHD_TECHNICAL_HANDOFF.md` | Tracked | Present | Essential | Technical source of truth for Phase-I metrics and guardrails. |
| `docs/research_results.md` | Tracked | Present | Reference | Early experimental findings and preliminary ablation notes. |
| `requirements.txt` | Tracked | Present | Essential | Direct package dependencies for the extraction pipeline. |
| `cpu_environment.yml` | Tracked | Present | Essential | Conda environment specification for CPU reproduction. |
| `.gitignore` | Tracked | Present | Essential | Exclusion policy for media, models, and large tables. |
| `urls.txt` | Tracked | Present | Essential | Initial seed URL list for video acquisition. |
| `batches/batch_01_standup.txt` | Tracked | Present | Reference | Batch 1 video URLs (stand-up comedy). |
| `batches/batch_02_sketches.txt` | Tracked | Present | Reference | Batch 2 video URLs (comedy sketches). |

### B. Pipeline & Experiment Code (Tracked & Manually Maintained)
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `validate_dataset.py` | Tracked | Present | Essential | Automated structural contract and candidate boundary validator. |
| `benchmark_cpu.py` | Tracked | Present | Verification | CPU benchmark utility. |
| `src/pipeline.py` | Tracked | Present | Essential | Main video ingestion and extraction entrypoint. |
| `src/segment.py` | Tracked | Present | Essential | PySceneDetect scene segmentation wrapper. |
| `src/candidate.py` | Tracked | Present | Essential | Natural scene ($\le 30\,\text{s}$) and window formation ($10\,\text{s}$). |
| `src/extract.py` | Tracked | Present | Essential | 5-modality feature extraction (Whisper, FFmpeg, EasyOCR, regex). |
| `src/train_text_baseline_540.py` | Tracked | Present | Essential | TF-IDF text baseline trainer. |
| `src/train_audio_baseline_540.py` | Tracked | Present | Essential | 13 acoustic feature extractor and logistic classifier. |
| `src/compare_multimodal_540.py` | Tracked | Present | Essential | Grouped multimodal comparison and out-of-fold inference. |
| `src/compare_late_fusion_540.py` | Tracked | Present | Essential | Primary 50:50 equal-weight late-fusion evaluation script. |
| `src/compare_five_streams_540.py`| Tracked | Present | Essential | 11-configuration 5-stream common-subset ablation. |
| `src/compare_minilm_text_540.py` | Tracked | Present | Exploratory | Frozen MiniLM sentence embedding comparison script. |
| `src/compare_cross_frame_vit_540.py` | Tracked | Present | Exploratory | ViT keyframe difference comparison script. |
| `src/train_cross_modal_attention_391.py` | Tracked | Present | Exploratory | 2-stage RoBERTa+ViT cross-attention model script. |
| `src/predict_full_corpus_humor.py` | Tracked | Present | Essential | Full-corpus batch inference pipeline. |
| `src/explain_full_corpus_humor.py` | Tracked | Present | Essential | Linear feature contribution explanation generator. |
| `src/identify_humor_targets.py` | Tracked | Present | Exploratory | Lexical cue and spaCy NER candidate target heuristic. |
| `src/enrich_structured_output_with_context.py` | Tracked | Present | Essential | Chronological adjacent-scene text lookup. |
| `src/mmhd_dashboard.py` | Tracked | Present | Essential | Streamlit interactive research dashboard. |

### C. Human Annotations & Guidelines
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `annotations/annotation_app.py` | Tracked | Present | Essential | Streamlit annotation tool. |
| `annotations/pilot/ANNOTATION_GUIDELINES.md` | Tracked | Present | Essential | Annotation instructions and class definitions. |
| `annotations/pilot/pilot_samples.json` | Tracked | Present | Essential | Initial 240 pilot sample metadata. |
| `annotations/pilot/pilot_annotations_second_completed.json` | Tracked | Present | Essential | Completed pilot annotations (82 humorous, 158 non-humorous). |
| `annotations/round2_300/annotation_batch_300.csv` | Tracked | Present | Essential | Second round prepared batch of 300 samples. |
| `annotations/round2_300/second_annotator_100.csv` | Tracked | Present | Essential | 100-sample independent review subset. |
| `annotations/round2_returns/primary_annotator_300.csv` | Ignored | Present | Essential | Primary annotator return (300 rows). |
| `annotations/round2_returns/independent_annotator_100.csv` | Ignored | Present | Essential | Independent annotator return (100 rows, 61% agreement, $\kappa=0.2383$). |
| `annotations/round2_returns/adjudication_required.csv` | Ignored | Present | Essential | 39 disagreement cases requiring review. |
| `annotations/round2_returns/adjudication_completed.csv` | Ignored | Present | Essential | Adjudication results completed. |
| `annotations/round2_returns/round2_annotations_300_final.csv` | Tracked | Present | Essential | Finalized adjudicated round-2 annotations. |
| `annotations/expanded_540/annotations_540.json` | Tracked | Present | Essential | Consolidated 540-sample humor labels. |
| `annotations/expanded_540/samples_540.json` | Tracked | Present | Essential | Consolidated 540-sample metadata and extraction paths. |
| `annotations/master_humor_annotations_540.csv` | Ignored | Present | Essential | Master tabular annotation ledger. |

### D. Benchmark Results & Out-of-Fold Predictions
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `results/expanded_540/late_fusion/metrics.json` | Tracked | Present | Baseline Ref | Primary benchmark metrics (391 samples: Text 0.5498, Audio 0.6248, Late 0.6306). |
| `results/expanded_540/late_fusion/oof_predictions.csv` | Tracked | Present | Baseline Ref | 391 out-of-fold sample probabilities and predictions. |
| `results/expanded_540/late_fusion/bootstrap_comparison.json` | Tracked | Present | Baseline Ref | 5,000-replicate cluster bootstrap CI ($[-0.0270, +0.0390]$). |
| `results/expanded_540/five_stream_comparison/metrics.json` | Tracked | Present | Ablation Ref | 11-configuration metrics on 343 complete cases (All 5 streams: 0.5253). |
| `results/expanded_540/five_stream_comparison/oof_predictions.csv` | Tracked | Present | Ablation Ref | Out-of-fold predictions across all 11 five-stream configurations. |
| `results/expanded_540/model_comparison_391/metrics.json` | Tracked | Present | Comparative | Paired comparison vs. context and cross-modal models. |
| `results/expanded_540/semantic_text_comparison/metrics.json` | Tracked | Present | Exploratory | MiniLM sentence embedding comparison metrics. |
| `results/expanded_540/semi_supervised_minilm/metrics.json` | Tracked | Present | Exploratory | Semi-supervised pseudo-labeling metrics (0 selected). |
| `results/expanded_540/cross_frame_vit/metrics.json` | Tracked | Present | Exploratory | ViT cross-frame visual metrics. |
| `results/expanded_540/visual_late_fusion/metrics.json` | Tracked | Present | Exploratory | Visual late fusion weight ablation metrics. |
| `results/expanded_540/cross_modal_reasoning/metrics.json` | Tracked | Present | Exploratory | PyTorch cross-modal attention metrics. |
| `results/expanded_540/cross_modal_reasoning/oof_predictions.csv` | Tracked | Present | Exploratory | Out-of-fold predictions from cross-modal attention. |
| `results/expanded_540/ocr_debranding/metrics.json` | Tracked | Present | Exploratory | OCR watermark cleaning sensitivity metrics. |

### E. Trained Models (Git-Ignored Local Binaries)
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `results/expanded_540/text_baseline/model.joblib` | Ignored | Present | Inference Dep | Trained TF-IDF + Logistic Regression model. |
| `results/expanded_540/audio_baseline/model.joblib` | Ignored | Present | Inference Dep | Trained StandardScaler + Logistic Regression audio model. |
| `results/expanded_540/multimodal_comparison/models/text_audio.joblib` | Ignored | Present | Reference | Feature-concatenation baseline model. |

### F. Full-Corpus Inference Outputs (7,289 Records)
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `results/full_corpus/humor_predictions.csv` | Ignored | Present | Inference Output | Primary full-corpus scored rows (6,290 scored, 999 unavailable). |
| `results/full_corpus/humor_predictions_summary.json` | Tracked | Present | Inference Summary | Summary statistics and method distribution. |
| `results/full_corpus/humor_structured_output.csv` | Tracked | Present | Inference Output | Structured output with 14 heuristic candidate targets. |
| `results/full_corpus/humor_structured_output_summary.json` | Tracked | Present | Inference Summary | Target candidate counts and entity frequencies. |
| `results/full_corpus/humor_context_enriched.csv` | Tracked | Present | Inference Output | Context-enriched output (`context_is_verified_dialogue == 'false'`). |
| `results/full_corpus/humor_context_enriched_summary.json` | Tracked | Present | Inference Summary | Adjacent-scene text availability summary. |
| `results/full_corpus/humor_explanations.csv` | Ignored | Present | Inference Output | Linear parameter evidence text strings. |
| `results/full_corpus/humor_explanations_summary.json` | Tracked | Present | Inference Summary | Explanation flag counts (2,159 near-threshold cases). |

### G. Feature Caches & Verification Logs
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `results/dataset_validation.log` | Ignored | Present | Verification Log | Structural and boundary validation execution log. |
| `results/modality_examples.csv` | Tracked | Present | Dataset | Modality example samples for dashboard demonstration. |
| `results/expanded_540/cross_modal_reasoning/text_token_embeddings.npz` | Ignored | Present | Feature Cache | Cached RoBERTa text token embeddings (391 samples). |
| `results/expanded_540/vit_keyframe_embeddings/embeddings.csv` | Ignored | Present | Feature Cache | Cached ViT keyframe embeddings (540 samples). |

---

## 3. Policy on Git-Ignored Artifacts

Large generated files (`results/**/*.csv`, `results/**/*.joblib`, `results/**/*.npz`, and extracted video clips in `sample_clips/`) are intentionally excluded from Git per repository policy.

* A fresh repository clone does not automatically contain all model binaries, large result tables, or extracted media assets.
* Tracked scripts and documented configurations provide reproduction procedures for the experiments. Exact reproduction may depend on the availability of ignored artifacts, source media, model weights, dependency versions, and the original execution environment.
* Automated tests in `tests/test_artifact_availability.py` check the presence and integrity of required Phase-I assets available on the active workstation. They do not guarantee that all assets are present in a fresh clone or that every experiment can be reproduced in a different environment.

---

## 4. Phase-II Artifact Register (Milestone 1+)

All Phase-II additions are stored under dedicated versioned paths (`results/phase2_v09/`, `src/calibrate_*.py`) to ensure zero modification of Phase-I assets.

### A. Phase-II Experiment Code
| Artifact Path | Git Status | Local Status | Target Milestone | Description |
|---|:---:|:---:|---|---|
| `src/calibrate_late_fusion_nested.py` | Untracked | Present | Milestone 1 (EXP-P2-01) | 5×5 nested GroupKFold calibration script for text+audio late fusion with paired cluster bootstrap. |
| `src/calibrate_audio_nested.py` | Untracked | Present | Milestone 1 (EXP-P2-02) | 5×5 nested GroupKFold calibration script for audio-only model with zero-leakage fold audit. |
| `src/extract_vision_embeddings_p2.py` | Untracked | Present | Milestone 2 (EXP-P2-03) | Extraction script for handcrafted and pretrained vision backbone embeddings (SigLIP, DINOv2). |
| `src/evaluate_vision_ablation_p2.py` | Untracked | Present | Milestone 2 (EXP-P2-03) | Evaluation script for 5-fold GroupKFold vision ablation with Holm-Bonferroni correction and cluster bootstrap. |
| `tests/test_vision_ablation_p2.py` | Untracked | Present | Milestone 2 (EXP-P2-03) | Dedicated unit test suite for vision extraction and evaluation contracts (13 tests). |
| `tests/test_siglip_inference.py` | Untracked | Present | Milestone 2 (EXP-P2-03) | Regression test verifying SigLIP image-only API call and 768-dim output structure. |

### B. Phase-II Experiment Outputs (`results/phase2_v09/`)
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `results/phase2_v09/exp_p2_01_nested_calibration/metrics.json` | Untracked | Present | EXP-P2-01 | Machine-readable metrics: Brier, Log Loss, ECE, bootstrap CIs, fold parameters. |
| `results/phase2_v09/exp_p2_01_nested_calibration/oof_predictions.csv` | Untracked | Present | EXP-P2-01 | 391 sample out-of-fold predictions (`sample_id, video_id, fold, y_true, y_pred, p_humorous`). |
| `results/phase2_v09/exp_p2_01_nested_calibration/calibration_fit_predictions.csv` | Untracked | Present | EXP-P2-01 | Inner OOF predictions from outer-training videos used solely to fit outer calibrators. |
| `results/phase2_v09/exp_p2_01_nested_calibration/reliability_diagram.png` | Untracked | Present | EXP-P2-01 | 10-bin equal-frequency reliability diagram (raw, Platt, isotonic curves). |
| `results/phase2_v09/exp_p2_02_audio_calibration/metrics.json` | Untracked | Present | EXP-P2-02 | Machine-readable audio calibration metrics: Brier, Log Loss, ECE, bootstrap comparisons. |
| `results/phase2_v09/exp_p2_02_audio_calibration/oof_predictions.csv` | Untracked | Present | EXP-P2-02 | 391 sample out-of-fold predictions for audio baseline with raw, Platt, isotonic probabilities. |
| `results/phase2_v09/exp_p2_02_audio_calibration/calibration_fit_predictions.csv` | Untracked | Present | EXP-P2-02 | Inner OOF fit predictions for audio calibrators. |
| `results/phase2_v09/exp_p2_02_audio_calibration/fold_audit.csv` | Untracked | Present | EXP-P2-02 | Audit verification verifying 0 source video overlap across all 5 outer folds. |
| `results/phase2_v09/exp_p2_02_audio_calibration/reliability_diagram.png` | Untracked | Present | EXP-P2-02 | 10-bin reliability diagram for audio-only raw vs. calibrated probabilities. |
| `results/phase2_v09/exp_p2_03_vision_ablation/siglip_mean_embeddings.csv` | Ignored | Present | EXP-P2-03 | 391-sample SigLIP mean keyframe embeddings (768-dim, validated across all 8 integrity checks). |
| `results/phase2_v09/exp_p2_03_vision_ablation/handcrafted.csv` | Ignored | Present | EXP-P2-03 | 391-sample handcrafted visual features (24-dim) for vision ablation.
| `results/phase2_v09/exp_p2_03_vision_ablation/dinov2_mean_embeddings.csv` | Ignored | Present | EXP-P2-03 | 391-sample DINOv2 mean keyframe embeddings (384-dim).
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/handcrafted_oof.csv` | Ignored | Present | EXP-P2-03 | OOF predictions for handcrafted representation (sample_id, video_id, fold, y_true, y_pred, p_humorous).
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/vit_mean_oof.csv` | Ignored | Present | EXP-P2-03 | OOF predictions for ViT mean representation.
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/siglip_mean_oof.csv` | Ignored | Present | EXP-P2-03 | OOF predictions for SigLIP mean representation.
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/dinov2_mean_oof.csv` | Ignored | Present | EXP-P2-03 | OOF predictions for DINOv2 mean representation.
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/vit_diff_oof.csv` | Ignored | Present | EXP-P2-03 | Exploratory OOF predictions for ViT diff aggregation.
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20251121_retry01/vit_concat_oof.csv` | Ignored | Present | EXP-P2-03 | Exploratory OOF predictions for ViT concat aggregation.
| `results/phase2_v09/exp_p2_03_vision_ablation/run_20261121_retry01/evaluation_summary.json` | Ignored | Present | EXP-P2-03 | Aggregated metrics, bootstrap comparisons, and Holm‑adjusted p‑values for vision ablation experiment.




### C. Preserved Backups
| Artifact Path | Git Status | Local Status | Role in Project | Description |
|---|:---:|:---:|---|---|
| `docs/phase2_backup_20261112_024630/` | Untracked | Present | Backup | Timestamped pre-experiment documentation snapshot (preserved; do not delete). |

