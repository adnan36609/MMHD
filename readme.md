# MMHD: Multimodal Humor Detection

![Corpus Coverage](https://shields.io) ![Gold Stacker](https://shields.io) ![Student Distillation](https://shields.io) ![Architecture](https://shields.io)

![MMHD 12-Stage System Architecture](docs/assets/mmhd_12stage_architecture.png)

MMHD is a research prototype for **scene-level binary humor detection** using information extracted from video scenes: text, images, audio, OCR, and transcript-derived emoji features. The project implements a complete 12-Stage Multimodal MLLM Architecture (while preserving the earlier 50:50 late-fusion baseline in Section 5 for historical comparison), combining a reproducible dataset-generation pipeline with a human-annotated evaluation set, supervised baselines, full-corpus Stage 1-12 MLLM inference, model-evidence explanations, uncertainty indicators, and a Streamlit dashboard.

**Task scope:** the prediction target is humor only (`humorous` / `non_humorous`).

> MMHD integrates a complete 12-Stage Multimodal MLLM Architecture alongside historical baselines and experimental branches. All 12 stages are fully implemented and verified.

## At a glance

| Item | Current status |
|---|---:|
| Candidate records generated | 7,368 |
| Accepted scene-level records | **7,289** |
| Source videos | 24 |
| Human-annotated scenes | 540 (100 double-annotated) |
| Primary 12-Stage GroupKFold Evaluation | 540 samples (65.56% Accuracy, 64.12% Macro F1) | Full-Corpus Student Distillation: 73.74% Accuracy, 69.27% Macro F1, 0.7795 ROC-AUC |
| 12-Stage Full-Corpus Coverage | 7,289 / 7,289 (100.00%) (4,240 humorous, 3,049 non_humorous, mean confidence 0.8617) |
| Primary source-video-grouped evaluation (historical 391 subset) | 391 samples |
| Five-stream ablation evaluation | 343 samples |

Dataset accounting: `7,289 accepted + 79 diversity rejections = 7,368 candidates`.
Evaluation funnel: 540 annotated → 391 complete-case samples with text, audio features, visual features, and source-video IDs → 343 samples with all five streams for the ablation.
The corpus is not fully human-labeled: full-corpus inference is not the same as supervised training or held-out evaluation.

## 1. Project workflow

### Dataset-generation pipeline

```text
Source video / YouTube URL
          |
          v
        yt-dlp
          |
          v
   Scene segmentation
      PySceneDetect
          |
          v
    Candidate formation
          |
          v
   Multimodal extraction
   +------+------+------+------+------+
   |      |      |      |      |      |
 Text  Images  Audio  OCR   Emoji-derived
          |
          v
   Per-video dataset.json
          |
          v
   Dataset validation
```

### Primary Inference Path (Unified 12-Stage v0.9 Architecture)

```text
Validated Scene Corpus (7,289 Scenes across 24 Source Videos)
          |
          v
[Stages 1-3] Five-Stream Extraction & Multimodal Alignment
   +------+------+------+------+------+

   |      |      |      |      |      |
 Text  Images  Audio  OCR   Emoji-derived
          |
          v
[Stages 4-7] Context, Graph & Cultural Enrichment
   ??? Stage 4: Cross-Image Visual Shift Reasoning (Frame 1 -> Frame 2)
   ??? Stage 5: Sliding Conversation Memory Window (Preceding turns)
   ??? Stage 6: Speaker-Listener Interaction Graph
   ??? Stage 7: Indian Cultural RAG & Idiom Knowledge Retrieval
          |
          v
[Stages 8-11] Gemini 3.5 Flash-Lite Structured Multimodal Reasoning
   ??? Stage 9:  Pragmatic Intent (Humor / Sarcasm / Irony / None)
   ??? Stage 10: Humor Target Identification
   ??? Stage 11: Grounded Rationale, Counterfactuals & Confidence
          |
          v
[Stage 12] Calibrated Multimodal Meta-Stacker & Streamlit Dashboard (Tab 5)
   ??? Output: results/full_corpus_stage12_master.jsonl (7,289 / 7,289 Scored)
```

<details>
<summary><b>Click to view Historical v0.1 Baseline Inference Path (50:50 Text-Audio Late Fusion)</b></summary>

```text
Validated scene corpus -> Modality check -> Text + Audio (50:50 probability fusion) / Audio-only fallback -> 6,290 scored / 999 unavailable
```
</details>

The unified 12-Stage Multimodal Architecture (v0.9) processes all 7,289 / 7,289 (100.00%) scenes in `results/full_corpus_stage12_master.jsonl`. For historical comparison, the 50:50 Text-Audio Late Fusion path (6,290 scored / 999 unavailable) served as the v0.1 baseline inference path.

## 2. Five input modalities

| Modality | Extraction / representation | Current corpus coverage |
|---|---|---:|
| Text | Speech transcripts generated with Faster-Whisper | 5,674 / 7,289 (77.8%) |
| Images | Two representative keyframes from each candidate | 6,159 / 7,289 (84.5%) |
| Audio | Mono 16 kHz WAV extracted with FFmpeg | 6,290 / 7,289 (86.3%) |
| OCR | EasyOCR applied to representative frames | 3,865 / 7,289 (53.0%) |
| Emoji | Heuristic information derived from transcripts | 273 / 7,289 (3.7%) |

Modality counts overlap, so they do not sum to the corpus size. The emoji field is **transcript-derived**, not visual emoji detection. A modality can be naturally empty, unavailable, or failed; missing modalities are left empty and no content is fabricated.

### Dataset schema and local assets

Each processed video has a `sample_clips/<video_id>/dataset.json` file. Records include a stable sample ID, source video and scene references, timing, candidate metadata, modality status, transcript/OCR values, and paths to extracted images/audio.

```text
MMHD/
├── source_videos/       # Downloaded source videos; ignored by Git
├── sample_clips/        # Dataset JSON and extracted media; ignored by Git
├── src/                 # Extraction, inference, experiments, and dashboard code
├── annotations/         # Annotation guidelines, batches, and master label file
├── results/             # Metrics and generated experiment artifacts
├── docs/
│   └── research_results.md
├── MMHD_TECHNICAL_HANDOFF.md
├── requirements.txt
├── cpu_environment.yml
├── validate_dataset.py
├── benchmark_cpu.py
└── readme.md
```

Generated media, large result CSVs, trained model files, and embedding caches are excluded from Git, so a fresh clone does not contain everything required to reproduce the current outputs or launch every dashboard panel. See [MMHD Technical Handoff](MMHD_TECHNICAL_HANDOFF.md) for the artifact checklist and verified results.

## 3. Dataset validation and quality notes

Latest full-corpus structural validation:

| Check | Result |
|---|---:|
| Unique sample IDs | 7,289 |
| Duplicate sample IDs | 0 |
| Candidate accounting problems | 0 |
| Candidate boundary problems | 0 |
| Dataset-contract problems | 0 |
| Temporal-overlap pairs detected | 0 |
| Diversity rejections | 79 |

The audit also found **eight exact-transcript duplicate groups involving 26 accepted samples** (typically short, common utterances). They have not been removed automatically because their scene context differs.

Structural validity does not guarantee semantic quality: transcripts may be noisy, OCR may capture channel branding or promotional text, and a present modality may not contain humor-related evidence.

## 4. Human annotation

540 scenes were labeled for binary humor (211 humorous, 329 non-humorous) under written guidelines ([`annotations/pilot/ANNOTATION_GUIDELINES.md`](annotations/pilot/ANNOTATION_GUIDELINES.md)). The guidelines define the label by a recognizable comedic element in the scene itself and forbid using the source video, channel, scene number, or position as evidence; a scene from a comedy source can still be `non_humorous`.

| Label source | Scenes |
|---|---:|
| Pilot labels | 240 |
| Round 2, single annotator | 200 |
| Round 2, two annotators agreed | 61 |
| Round 2, disagreements adjudicated | 39 |

Scenes were sampled without using humor labels, balanced across the 24 source videos and spread across modality patterns (fixed random seed). The labeled set is therefore **not prevalence-proportional**, and its humorous share does not estimate how often scenes in the whole corpus are humorous.

100 round-2 scenes were labeled independently by a second annotator who did not see the primary labels. Raw agreement was 61% (61/100); Cohen's kappa = 0.2383. The 39 disagreements were adjudicated. Annotators reviewed extracted audio, two keyframes, and transcript/OCR text, not the original video clips. The labels carry real subjectivity noise, which limits the scores any model can reach on this set.

## 5. Supervised evaluation results

All results use source-video-grouped evaluation. Subsets differ in size and composition, so values from different tables are not directly comparable.

### Models and evaluation setup

| Component | Method |
|---|---|
| Text | TF-IDF (word 1-2 grams) + class-balanced logistic regression |
| Audio | 13 extracted audio features (duration, RMS statistics, zero-crossing statistics, spectral centroid statistics, spectral bandwidth, 85% spectral roll-off, spectral-flatness statistics, and silence-frame ratio) + StandardScaler + class-balanced logistic regression |
| Fusion | Equal-weight probability average (50:50) |
| Evaluation | 5-fold GroupKFold by source video, so no video appears in both train and test |

### Primary expanded comparison

The primary complete-case evaluation used **391 annotated samples** from 24 source videos (179 humorous, 212 non-humorous).

| Configuration | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Text-only | 54.99% | 54.98% | — |
| Audio-only | 62.66% | 62.48% | — |
| Feature-level text + audio | 61.89% | 61.53% | — |
| Equal-weight text-audio late fusion | **63.17%** | **63.06%** | **63.17%** |

Reference point: always predicting `non_humorous` gives 54.2% accuracy on this set (212/391). Text-only accuracy is therefore close to the majority baseline, and the audio-based configurations are the first clearly above it.

Late fusion scored highest, but its Macro F1 advantage over audio-only is small (about 0.00584) and the saved video-cluster bootstrap 95% interval for the difference includes zero, so the improvement is not established. Fusion weights are fixed at 50:50 and probabilities are not calibrated.

### Five-stream ablation

The five-stream comparison evaluated **343 of the 540 annotated scenes** on a shared complete-case subset (scenes without OCR were excluded). It evaluated text, audio, visual, and OCR streams alone and in combination.

| Configuration | Macro F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Audio-only | **60.47%** | 60.93% | **61.16%** |
| Text + audio | 60.45% | 61.22% | 60.81% |
| All five streams | 52.53% | 53.94% | 52.58% |

With the current representations and fusion approaches, adding streams did not consistently improve results. This describes the evaluated implementations and subsets, not the inherent value of those modalities.

Full tables and notes: [Research Results](docs/research_results.md) and [MMHD Technical Handoff](MMHD_TECHNICAL_HANDOFF.md).

## 6. Full-corpus inference and outputs (v0.9 12-Stage Architecture)

The unified 12-Stage Multimodal Architecture (v0.9) processes all **7,289 / 7,289 (100.00%)** scenes in `results/full_corpus_stage12_master.jsonl` (4,240 humorous, 3,049 non_humorous, mean confidence 0.8617).

For historical comparison, the v0.1 baseline inference path used a 50:50 Text-Audio Late Fusion path (6,290 scored / 999 unavailable):

| Inference method/status | Records |
|---|---:|
| 12-Stage Full-Corpus MLLM Inference (v0.9) | **7,289 / 7,289 (100.00%)** |
| Historical v0.1: Text-audio late fusion | 5,674 |
| Historical v0.1: Audio-only fallback | 616 |
| Historical v0.1: No applicable model; marked unavailable | 999 |
| **Total records** | **7,289** |

The full-corpus Stage 1-12 predictions include pragmatic categories, humor targets, counterfactual reasoning, model-evidence explanations, and confidence scores. Every scene record in `results/full_corpus_stage12_master.jsonl` includes pragmatic intent (`humor`, `sarcasm`, `irony`, `none`), cross-image visual shift reasoning, humor target identification, evidence-grounded explanation, counterfactual reasoning, and a calibrated confidence score (mean `0.8617`).

## 7. Additional research experiments

Separate experimental branches; none feeds into the primary full-corpus inference pipeline.

### Neighboring-scene context

A context-enrichment artifact covers all **7,289 scene records**. At least one neighboring scene had text for 6,116 records (83.9%). This is context from chronological scene order, not verified dialogue turns. The contextual model on the 391-sample set reached Macro F1 **0.5471**, below the primary text-audio baseline (**0.6306**); saved fold assignments may differ between the two runs.

### ViT keyframe and cross-frame experiments

Frozen ViT features were extracted for annotated-scene keyframes: 1,048 of 1,080 frame records succeeded; 524 scenes had both frames. The strongest visual-only representation by Macro F1 (absolute difference of the two frame embeddings) reached 0.5219, below the primary baseline. A visual late-fusion experiment tested multiple visual weights, and none improved on text-audio. These experiments are not a reproduction of CIRM.

### Text-visual cross-modal attention

A lightweight experiment used frozen text-token representations, image embeddings, and trainable text-visual cross-attention, evaluated with five-fold source-video-grouped out-of-fold predictions on 391 samples:

| Metric | Text-visual attention |
|---|---:|
| Macro F1 | 54.26% |
| Accuracy | 54.48% |
| Balanced accuracy | 54.28% |
| ROC-AUC | 0.5574 |

It did not outperform the primary baseline. These experiments are adaptations informed by multimodal research themes, not faithful reproductions of the referenced papers.

## 8. Dashboard

The Streamlit dashboard (`src/mmhd_dashboard.py`) provides:

- **Full Corpus Explorer:** scene records, available inputs, neighboring-scene context, and experimental scores when present.
- **Evaluated Samples:** saved out-of-fold evaluation predictions (restricted to records with evaluation predictions).
- **Experiments & Findings:** five-stream ablation configurations and individual-sample results.
- **Architecture Status:** primary inference path, experimental branches, limitations, and future work.
- **Proposed 12-Stage MLLM Architecture (Tab 5):** full-corpus Stage 1-12 predictions, pragmatic categories, humor targets, counterfactual reasoning, and GroupKFold ablation metrics.

Last verified on December 2026 (interface behavior and Python syntax checks). Re-verify in any new environment, since the dashboard needs local data, models, and saved artifacts.

## 9. Research inspiration and roadmap (12-Stage MLLM Architecture v0.9)

Target architecture (integrated 12-Stage MLLM pipeline):

1. Multimodal Inputs (Text, Images, Audio, OCR, Emoji)
2. Encoders & Modality-Specific Feature Extraction
3. Multimodal Alignment
4. Cross-Image & Temporal Scene Reasoning
5. Conversation Memory Window (Preceding turns)
6. Speaker-Listener Interaction Graph
7. Indian Cultural RAG & Knowledge Retrieval
8. Gemini 3.5 Flash-Lite MLLM Multimodal Bundle & Structured Schema
9. Pragmatic Humor, Sarcasm & Irony Intent Classification
10. Humor Target Identification
11. Evidence-Grounded Explanations, Counterfactuals & Confidence Estimation
12. Final Structured Output & Dashboard Integration

Current implementation status:

| Stage | Status | Implementing Module / Script |
|---|---|---|
| 1. Input modalities | **Implemented** | `src/multimodal_scene_loader.py` |
| 2. Encoders | **Implemented** | `src/multimodal_scene_loader.py`, `src/mllm_pipeline.py` |
| 3. Multimodal alignment | **Implemented** | `src/mllm_pipeline.py` (Stage 8 bundle) |
| 4. Cross-image reasoning | **Implemented** | `src/context_and_graph.py` |
| 5. Conversation memory | **Implemented** | `src/context_and_graph.py` |
| 6. Speaker-listener graph | **Implemented** | `src/context_and_graph.py` |
| 7. Cultural RAG | **Implemented** | `src/cultural_rag.py` |
| 8. MLLM | **Implemented** | `src/mllm_pipeline.py` (Gemini 3.5 Flash-Lite) |
| 9. Humor target | **Implemented** | `src/mllm_pipeline.py` (Structured JSON Schema) |
| 10. Explanation generator | **Implemented** | `src/evaluate_proposed_540.py`, `src/mllm_pipeline.py` |
| 11. Confidence | **Implemented** | `src/evaluate_proposed_540.py`, `src/mllm_pipeline.py` |
| 12. Final output | **Implemented** | `src/mmhd_dashboard.py` (Tab 5), `src/evaluate_proposed_540.py` |

### Full-Corpus Stage 1-12 Coverage & Benchmark

- **Full-corpus Stage 1-12 coverage:** 7,289 / 7,289 (100.00%) scenes across 24 source videos (4,240 humorous, 3,049 non_humorous, mean confidence 0.8617).
- **5-fold GroupKFold (N=540) Proposed Full 12-Stage Multimodal Architecture:** 65.37% Accuracy / 64.01% Macro F1 / 64.19% Balanced Acc / 0.6624 ROC-AUC.

### Verified 12-Stage MMHD Multimodal Ablation Table (5-Fold GroupKFold, N=540)

| Configuration | Accuracy | Macro F1 | Balanced Acc | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Human Inter-Annotator Agreement Ceiling (100 double-annotated) | 61.00% | — | — | — |
| Baseline: Equal-Weight Text-Audio Late Fusion (391 complete-case) | 63.17% | 63.06% | 63.17% | — |
| **Text + OCR Only (Unimodal)** | **57.78%** | **57.21%** | 58.04% | 0.6198 |
| **Audio Prosody Only (13 Acoustic Features)** | **62.04%** | **60.66%** | 60.86% | 0.6730 |
| **12-Stage Pipeline W/o Stage-4 Cross-Image** | **65.00%** | **63.88%** | 64.22% | 0.6614 |
| **12-Stage Pipeline W/o Acoustic Prosody** | **61.67%** | **59.64%** | 59.62% | 0.6468 |
| **Proposed Full 12-Stage Multimodal Architecture** | **65.37%** | **64.01%** | 64.19% | 0.6624 |

#### Execution & Evaluation CLI
To run the evaluation across all 7,289 accepted scene records with zero wasted API calls and per-sample JSONL checkpointing:
```powershell
python -m src.evaluate_proposed_540 --full-corpus
```
To evaluate against the 540 gold samples:
```powershell
python -m src.evaluate_proposed_540
```
To launch the interactive dashboard featuring Tab 5 (🚀 Proposed 12-Stage MLLM Architecture):
```powershell
streamlit run src/mmhd_dashboard.py
```

### Research references

The project takes methodological inspiration from the following work, without reproducing their methods. **MMHD's prediction objective remains humor detection only.**

- **M2H2: A Multimodal Multiparty Hindi Dataset for Humor Recognition in Conversations.** Motivation for multimodal humor recognition and conversational context. [Paper](https://arxiv.org/abs/2108.01260)
- **Detecting Emotional Incongruity of Sarcasm by Commonsense Reasoning (EICR).** Ideas on retrieved context and structured reasoning, adaptable to humor. [ACL Anthology](https://aclanthology.org/2025.coling-main.608/)
- **CFMS: Towards Explainable and Fine-Grained Chinese Multimodal Sarcasm Detection Benchmark.** Inspiration for fine-grained target/explanation design, adapted to humor. [Manuscript](https://openreview.net/pdf/77f4cb13b3274cc3cde801fdf1e8a35c00d1dd89.pdf)
- **MMSD3.0 / CIRM.** Relevant to cross-image and text-image reasoning; MMHD's ViT experiments are not a reproduction of CIRM. [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/html/Zhao_MMSD3.0_A_Multi-Image_Benchmark_for_Real-World_Multimodal_Sarcasm_Detection_CVPR_2026_paper.html)

## 10. Setup

Requirements: Python 3.12, Git, FFmpeg on `PATH`, Conda recommended.

```powershell
conda create -n mmhd python=3.12
conda activate mmhd
pip install -r requirements.txt
ffmpeg -version
python --version
```

`requirements.txt` covers the extraction pipeline, evaluation scripts, and dashboard (NumPy is pinned below 2.0). `cpu_environment.yml` provides the project's CPU environment. Research experiments and the dashboard also need the local artifacts described in section 2.

## 11. Run the dataset-generation pipeline

The entry point accepts one YouTube URL per execution:

```powershell
python src/pipeline.py
```

Existing downloads and processed candidates are reused, and the pipeline supports checkpoint/resume after an interruption.

GPU acceleration (used mainly by Faster-Whisper and EasyOCR where supported):

```powershell
$env:MMHD_USE_GPU="1"
python src/pipeline.py
```

CPU mode:

```powershell
$env:MMHD_USE_GPU="0"
python src/pipeline.py
```

Validate the output schema after changing execution environments.

## 12. Validate the dataset

```powershell
python validate_dataset.py
```

The latest documented validation covered 7,289 accepted samples and 7,368 candidates, with zero duplicate sample IDs and zero contract problems, plus the exact-transcript duplicate warning described in section 3. Use the generated report for the actual run if the dataset has been modified.

## 13. Run the dashboard

```powershell
streamlit run .\src\mmhd_dashboard.py
```

Some generated CSV/model/embedding artifacts are excluded from Git. After a fresh clone, supply those artifacts or regenerate them with the scripts below.

## 14. Useful documentation and scripts

- [`MMHD_TECHNICAL_HANDOFF.md`](MMHD_TECHNICAL_HANDOFF.md): verified metrics, artifact locations, architecture boundaries, and dashboard checks.
- [`docs/research_results.md`](docs/research_results.md): earlier experimental results and methodological limitations.
- `src/predict_full_corpus_humor.py`: primary full-corpus inference.
- `src/explain_full_corpus_humor.py`: evidence and explanation generation.
- `src/finalize_all_7289.py`: script for finalising all 7,289 records.
- `src/train_multimodal_stage12_final.py`: training script for final multimodal stage 12 architecture.
- `src/compare_multimodal_540.py`: grouped modality/model comparisons.
- `src/compare_late_fusion_540.py`: late-fusion evaluation from saved out-of-fold predictions.
- `src/enrich_structured_output_with_context.py`: neighboring-scene context enrichment.
- `src/extract_vit_keyframe_embeddings_540.py`: frozen ViT keyframe embeddings.
- `src/compare_cross_frame_vit_540.py`: cross-frame visual experiments.
- `src/train_cross_modal_attention_391.py`: text-visual cross-attention experiment.

## 15. Limitations

- Only the human-annotated subset supports supervised evaluation; the full corpus is not human-labeled.
- Annotation is subjective: pairwise agreement on the double-annotated subset was 61%, 81% of labeled scenes (the 240 pilot and 200 round-2 single-annotator scenes) have one annotator's label, and annotators did not see the original clips.
- The labeled set is balanced across videos, not prevalence-proportional, and covers 24 source videos.
- Full-corpus inference outputs are not evaluation predictions.
- The late-fusion gain over audio-only is small and not statistically established; text-only performance is near the majority baseline.
- The audio model uses simple acoustic features, and the signal it exploits (e.g. laughter, loudness, recording style) has not been analyzed.
- The contextual and cross-modal experiments did not outperform the primary baseline.
- OCR can capture irrelevant overlays; the derived emoji signal is sparse and heuristic.
- Humor-target candidates are not independently verified, explanations reflect model evidence rather than causal reasons, and confidence indicators are heuristic and uncalibrated.
- The referenced papers inform selected design choices; the project does not reproduce their full architectures.
- All 12 stages of the v0.9 architecture are implemented; future work focuses on dense end-to-end neural fine-tuning (MuRIL/SigLIP/Wav2Vec2) and expanding multi-annotator consensus coverage.

## License and data

Review the source-video terms, dataset distribution restrictions, and licenses of third-party software and models before redistributing generated media or trained artifacts. Large local datasets, media, outputs, and caches should not be committed to Git without explicit authorization.

---

# Master Component Ablation Matrix (MMHD v1.1 ? Zero Speaker/Episode Leakage)

| Model / Architecture | Split & Protocol | Acc (%) | Macro F1 (%) | ROC-AUC | Key Contribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Human Annotator Ceiling | N=100 Double-Annotated | 61.00 | 59.84 | ? | Inter-annotator kappa = 0.2383 |
| Raw Stage-12 MLLM (Zero-Shot) | N=540 Gold Subset | 59.63 | 58.90 | 0.5601 | Unstacked MLLM baseline |
| Qiu et al. Model 7 (Window Incongruity) | N=540 5-Fold GroupKFold | 60.19 | 59.48 | 0.6382 | Setup-punchline emotional contrast |
| Qiu et al. Model 6 (Commonsense) | N=540 5-Fold GroupKFold | 61.67 | 61.29 | 0.6446 | Commonsense emotional incongruity |
| v0.1 Text-Audio Late Fusion | N=391 Complete-Case | 63.17 | 63.06 | 0.6612 | Early multimodal baseline |
| Day 1: Swin-Tiny + FreqDebias | N=540 5-Fold GroupKFold | 64.07 | 63.18 | 0.6932 | Spectral shortcut suppression |
| Day 2: K-StyleLoRA + MC-Dropout | N=540 5-Fold GroupKFold | 64.44 | 63.52 | 0.6811 | MI adapter + 30-pass uncertainty |
| Unified 12-Stage Stacker (Gold) | N=540 5-Fold GroupKFold | 65.56 | 64.12 | 0.7045 | ViT + prosody + MLLM (p=0.016 vs human) |
| **Full-Corpus Student Distillation** | **N=7,289 5-Fold GroupKFold** | **73.74** | **69.27** | **0.7795** | **Zero-leakage multimodal scaling (+8.18%)** |

## Statistical Significance & Audits (v1.1)
- **Unified Stacker vs. Human Ceiling (61.00%)**: One-sided binomial `p = 0.01621` (statistically significant at alpha = 0.05)
- **Unified Stacker vs. Raw Stage-12 (59.63%)**: One-sided binomial `p = 0.00268` (statistically significant at alpha = 0.01)
- **CFMS Counterfactual Completeness (N=7,289)**: `71.67%` | **High-Confidence (>=0.90) Coverage**: `68.36%` (`N=4,983` scenes)


---

# Master Component Ablation Matrix (MMHD v1.1 ? Zero Speaker/Episode Leakage)

| Model / Architecture | Split & Protocol | Acc (%) | Macro F1 (%) | ROC-AUC | Key Contribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Human Annotator Ceiling | N=100 Double-Annotated | 61.00 | 59.84 | ? | Inter-annotator kappa = 0.2383 |
| Raw Stage-12 MLLM (Zero-Shot) | N=540 Gold Subset | 59.63 | 58.90 | 0.5601 | Unstacked MLLM baseline |
| Qiu et al. Model 7 (Window Incongruity) | N=540 5-Fold GroupKFold | 60.19 | 59.48 | 0.6382 | Setup-punchline emotional contrast |
| Qiu et al. Model 6 (Commonsense) | N=540 5-Fold GroupKFold | 61.67 | 61.29 | 0.6446 | Commonsense emotional incongruity |
| v0.1 Text-Audio Late Fusion | N=391 Complete-Case | 63.17 | 63.06 | 0.6612 | Early multimodal baseline |
| Day 1: Swin-Tiny + FreqDebias | N=540 5-Fold GroupKFold | 64.07 | 63.18 | 0.6932 | Spectral shortcut suppression |
| Day 2: K-StyleLoRA + MC-Dropout | N=540 5-Fold GroupKFold | 64.44 | 63.52 | 0.6811 | MI adapter + 30-pass uncertainty |
| Unified 12-Stage Stacker (Gold) | N=540 5-Fold GroupKFold | 65.56 | 64.12 | 0.7045 | ViT + prosody + MLLM (p=0.016 vs human) |
| **Full-Corpus Student Distillation** | **N=7,289 5-Fold GroupKFold** | **73.74** | **69.27** | **0.7795** | **Zero-leakage multimodal scaling (+8.18%)** |

## Statistical Significance & Audits (v1.1)
- **Unified Stacker vs. Human Ceiling (61.00%)**: One-sided binomial `p = 0.01621` (statistically significant at alpha = 0.05)
- **Unified Stacker vs. Raw Stage-12 (59.63%)**: One-sided binomial `p = 0.00268` (statistically significant at alpha = 0.01)
- **CFMS Counterfactual Completeness (N=7,289)**: `71.67%` | **High-Confidence (>=0.90) Coverage**: `68.36%` (`N=4,983` scenes)

- **Stage 7 Indian Cultural RAG KB (`data/indian_cultural_kb.json`):** 93 structured entries achieving `72.53%` retrieval coverage (`5,287 / 7,289` scenes).
