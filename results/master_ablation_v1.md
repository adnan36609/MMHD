# Master Component Ablation Matrix (MMHD v1.0)

| Model / Architecture | Split & Protocol | Acc (%) | Macro F1 (%) | ROC-AUC | Key Contribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Human Annotator Ceiling | N=100 Double-Annotated | 61.00 | 59.84 | — | Inter-annotator kappa = 0.2383 |
| v0.1 Text-Audio Late Fusion | N=391 Complete-Case | 63.17 | 63.06 | 0.6612 | Early multimodal baseline |
| Day 1: Swin-Tiny + FreqDebias | N=540 5-Fold GroupKFold | 64.07 | 63.18 | 0.6932 | Spectral shortcut suppression |
| Day 2: K-StyleLoRA + MC-Dropout | N=540 5-Fold GroupKFold | 64.44 | 63.52 | 0.6811 | MI-guided adapter + 30-pass uncertainty |
| Unified 12-Stage Stacker (Gold) | N=540 5-Fold GroupKFold | 65.56 | 64.12 | 0.7045 | ViT shifts + 13 prosody + 12-stage MLLM |
| **Full-Corpus Student Distillation** | **N=7,289 5-Fold GroupKFold** | **73.74** | **69.27** | **0.7795** | **Zero-leakage student scaling (+8.18% Acc)** |

## CFMS Counterfactual & Pragmatic Explainability Audit (N = 7,289)
- **Stage 12 MLLM Gold Benchmark (N=540)**: `59.63%` Acc / `50.3%` Macro F1 / `0.5601` ROC-AUC
- **Counterfactual Reasoning Completeness**: `71.67%` | **Explanation Completeness**: `71.94%`
- **Mean Confidence**: `0.822` | **High-Confidence (>=0.80) Coverage**: `71.90%`
