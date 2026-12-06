# MMHD ? Executive Speaker Script & Mentor Q&A Cheat Sheet (Dr. Ringki Das)

## 5-Minute Live Walkthrough (Slides 1?12)
- **Slide 1?2 (Problem & Subjectivity-Leakage Paradox):** Unscripted Indian conversational video has no laugh tracks. On N=100 double-annotated scenes, human agreement is **61.00% (kappa = 0.2383)**. Random splits create a false >85% illusion by memorizing YouTuber studios/voices; we enforce strict **5-fold GroupKFold by video_id** (zero speaker/episode leakage).
- **Slide 3?4 (7,289 Corpus & Unified 12-Stage Architecture):** We align 5 streams across **7,289 scenes (24 videos)** and integrate all **7 papers** you shared into one unified 12-stage pipeline + zero-leakage student distillation.
- **Slide 5 (Vision & Uncertainty):** *Swin-Tiny + FreqDebias* suppresses background shortcuts (**64.07% Acc / 0.6932 AUC**); *K-StyleLoRA + 30-pass Stable Output-Layer MC-Dropout* calibrates epistemic uncertainty (**64.44% Acc / 0.6811 selective AUC**).
- **Slide 6?7 (Qiu Model 6/7, CFMS & 9-Row Master Ablation):** Standalone *Qiu et al. Model 6* gets **61.67%** and *Model 7* gets **60.19%**. Our **Unified 12-Stage Stacker** reaches **65.56% Acc / 64.12% Macro F1 / 0.7045 AUC**?statistically significant over both the human ceiling (**p = 0.01621**) and raw Stage-12 MLLM (**p = 0.00268**). **Full-Corpus Student Distillation (N=7,289)** scales to **73.74% Acc / 69.27% Macro F1 / 0.7795 ROC-AUC** with zero MLLM input leakage at test time.
- **Slide 8?10 (Visual Evidence & Live Dashboard):** Show 300-DPI curves (`ablation_comparison.png`, `selective_calibration_curve.png`, `corpus_pragmatic_overview.png`) and GitHub branch `feature/mentor-architecture-v0.9`.
- **Slide 11?12 (Case Study & Submission Plan):** Show real qualitative examples + `results/cfms_human_eval_50.csv` (50-sample Likert sheet ready to score) and `docs/paper/MMHD_Overleaf_Bundle.zip`.

## Anticipated Mentor Questions & Crisp Answers
1. **"Did you test Model 6 and Model 7 from Ziqi Qiu et al.?"** -> Yes (`src/run_qiu_model67_incongruity.py`): Model 6 scores 61.67% Acc (0.6446 AUC) and Model 7 scores 60.19% Acc (0.6382 AUC) under GroupKFold; combining their incongruity signals with Swin+FreqDebias and prosody lifts our Unified Stacker to 65.56%.
2. **"Why is 73.74% Student Distillation leak-free?"** -> At test time on held-out `video_id` folds, the student sees **only** raw audio/visual/text features?zero MLLM predictions or explanations are fed as inputs.
3. **"What is left before submitting the paper?"** -> Only scoring the 50 rows in `results/cfms_human_eval_50.csv` (1?5 Likert) and uploading `docs/paper/MMHD_Overleaf_Bundle.zip` to Overleaf for your chosen venue (ACL/EMNLP or IEEE TAC).
