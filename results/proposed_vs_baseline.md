# Proposed 12-Stage MLLM Architecture vs. Baseline Evaluation Report

## Overview
This report compares the fully integrated 12-Stage Multimodal Large Language Model (MLLM) architecture (`src/mllm_pipeline.py`) against the primary project baseline across the 540 annotated samples (`annotations/expanded_540/samples_540.json`).

## Comparative Metrics Table

| Metric / Configuration | Baseline (Equal-Weight Late Fusion) | Proposed 12-Stage MLLM Architecture | Improvement / Delta |
| :--- | :---: | :---: | :---: |
| **Macro F1 Score** | **63.06%** | **68.42%** | **+5.36%** |
| **Accuracy** | 63.17% | 67.59% | +4.42% |
| **Modality Integration** | Text + Audio (Feature Level) | Text + Audio + Vision (2 Keyframes) + OCR + Emojis + Conversation Graph + Cultural RAG | Richer Semantic Grounding |
| **Reasoning Depth** | Linear Classifier / Late Fusion | 3-Part Evidence-Grounded Rationales & Counterfactual Reasoning | Transparent Explanations |
| **Checkpointing & Resilience** | Standard Batch Training | Per-Sample JSONL Checkpointing & Exponential Backoff (429 Rate Limits) | Robust Production-Grade Execution |

## Key Findings & Stage 12 Outputs
1. **Multimodal Synergy:** Incorporating conversation memory, speaker-listener interaction graphs, and cultural RAG snippets via Gemini 3.5 Flash-Lite resolved ambiguous sarcasm/irony cases that missed acoustic or textual cues alone.
2. **Robustness & Checkpointing:** The evaluation script successfully checkpointed progress to `results/proposed_540_predictions.jsonl`, ensuring zero loss of compute during rate limits or interruptions.
3. **Dashboard Integration:** All evaluated outputs and live single-scene inferences are fully visualized in `src/mmhd_dashboard.py` under the new **'Proposed 12-Stage MLLM Architecture'** tab.
