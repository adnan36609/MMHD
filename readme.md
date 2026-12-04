# MMHD: Multimodal Humor Detection

MMHD is a research prototype for **scene-level binary humor detection** using information extracted from video scenes: text, images, audio, OCR, and transcript-derived emoji features. The project combines a reproducible dataset-generation pipeline with a human-annotated evaluation set, supervised baselines, exploratory multimodal experiments, full-corpus inference, model-evidence explanations, uncertainty indicators, and a Streamlit dashboard.

**Task scope:** the prediction target is humor only (`humorous` / `non_humorous`).

> MMHD is an ongoing research prototype. Implemented baselines and experimental branches are distinguished below from the proposed full architecture. Experimental components are not part of the primary inference path unless stated explicitly.

## At a glance

| Item | Current status |
|---|---:|
| Candidate records generated | 7,368 |
| Accepted scene-level records | **7,289** |
| Source videos | 24 |
| Human-annotated scenes | 540 (100 independently double-annotated) |
| Primary source-video-grouped evaluation | 391 samples |
| Five-stream ablation evaluation | 343 samples |
| Full-corpus prediction rows | 7,289 |
| Records with a primary inference prediction | 6,290 |
| Records marked unavailable by the primary inference pipeline | 999 |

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

### Implemented primary inference path

```text
Validated scene corpus
          |
          v
Modality availability check
          |
          +---------------------------+
          |                           |
          v                           v
     Text model                  Audio model
          |                           |
          +-------------+-------------+
                        |
                        v
       Fixed 50:50 text-audio probability fusion
              when both outputs are available
                        |
             +----------+----------+
             |                     |
             v                     v
       Text + audio             Audio-only
          fusion                 fallback
             |                     |
             +----------+----------+
                        |
                        v
                Humor prediction
                        |
                        v
     Model evidence and uncertainty indicators
                        |
                        v
       Structured output and dashboard

No supported model input -> explicit unavailable status
```

The primary full-corpus inference path uses text and audio, with an audio-only fallback. OCR, emoji, visual, context, ViT, and cross-modal-attention work exists in separate experiments and is not integrated into the primary inference pipeline.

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
