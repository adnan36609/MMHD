import type { AblationRow, FigureItem, MentorPaper, PipelineStage } from "@/types/mmhd";

export const PIPELINE_STAGES: PipelineStage[] = [
  {
    stage: 1,
    name: "Multimodal Input Ingestion",
    shortName: "Input Ingestion",
    group: "Ingestion",
    script: "src/multimodal_scene_loader.py",
    inputs: "Per-video dataset.json & annotations/expanded_540/samples_540.json",
    mechanics:
      "Resolves sample_id and source_scene paths, validates up to 2 keyframes and 16 kHz mono WAV existence, and parses ASR, OCR, and emoji payloads with explicit status flags.",
    outputs: "Canonical modalities dict with explicit missingness booleans.",
    highlightMetric: "7,289 / 7,368 validated (0 overlap)",
  },
  {
    stage: 2,
    name: "Modality-Specific Feature Extraction",
    shortName: "Feature Encoders",
    group: "Ingestion",
    script: "src/extract_full_corpus_audio_features.py, src/run_swin_freqdebias_day1.py",
    inputs: "16 kHz WAV audio, RGB keyframes, ASR & OCR text",
    mechanics:
      "Extracts 13 acoustic prosody statistics + duration, frozen ViT & Swin-Tiny FreqDebias embeddings, and TF-IDF (1–2 n-grams) + TruncatedSVD projections.",
    outputs: "Dense per-modality numerical feature matrices.",
    highlightMetric: "13 prosody + Swin-Tiny + 96-D SVD",
  },
  {
    stage: 3,
    name: "Multimodal Alignment & Normalization",
    shortName: "Bundle Sync",
    group: "Ingestion",
    script: "src/multimodal_scene_loader.py, src/mllm_pipeline.py",
    inputs: "Heterogeneous per-modality payloads from Stages 1–2",
    mechanics:
      "Synchronizes all 5 streams (ASR, 2 keyframes, audio, EasyOCR, emoji) under a single sample_id with aligned temporal boundaries and explicit missingness indicators.",
    outputs: "Uniform normalized scene bundle for Stages 4–7.",
    highlightMetric: "5 synchronized streams",
  },
  {
    stage: 4,
    name: "Cross-Image & Temporal Scene Reasoning",
    shortName: "Cross-Image Delta",
    group: "Context & RAG",
    script: "src/context_and_graph.py, src/train_unified_stage12_pro.py",
    inputs: "Keyframe pair (Frame 1, Frame 2) & ViT/Swin embeddings",
    mechanics:
      "Adapts MMSD 3.0 Cross-Image Reasoning to compute cosine similarity, L2 Euclidean shift, and mean L1 shift across consecutive keyframes alongside visual state deltas.",
    outputs: "4-D vit_shift_stats vector & symbolic cross_image_relation.",
    highlightMetric: "84.5% keyframe pair coverage",
  },
  {
    stage: 5,
    name: "Sliding Conversation Memory Window",
    shortName: "Memory Window",
    group: "Context & RAG",
    script: "src/context_and_graph.py (get_conversation_memory)",
    inputs: "Chronologically sorted scenes per video_id",
    mechanics:
      "Retrieves up to window=3 preceding conversational turns (scene_id, text, timestamps) strictly within the same video without future leakage.",
    outputs: "3-turn setup context window for punchline resolution.",
    highlightMetric: "3-turn causal setup window",
  },
  {
    stage: 6,
    name: "Speaker–Listener Interaction Graph",
    shortName: "Interaction Graph",
    group: "Context & RAG",
    script: "src/context_and_graph.py (build_speaker_listener_graph)",
    inputs: "3-turn memory window + current scene node",
    mechanics:
      "Constructs a directed turn-taking graph with alternating speaker/listener roles, conversational_turn edges, and a speaker_listener_response edge to the target scene.",
    outputs: "Structured graph summary injected into Stage 8 MLLM prompt.",
    highlightMetric: "Directed turn-taking topology",
  },
  {
    stage: 7,
    name: "Indian Cultural RAG & Idiom Retrieval",
    shortName: "Cultural RAG",
    group: "Context & RAG",
    script: "src/cultural_rag.py (data/indian_cultural_kb.json)",
    inputs: "Concatenated ASR transcript + EasyOCR screen text",
    mechanics:
      "Ranks 93 curated Hinglish/Indian cultural idiom entries via TF-IDF (1–2 n-grams) cosine similarity (top_k=2) with keyword overlap and DuckDuckGo fallback.",
    outputs: "Top-2 retrieved cultural tropes & relevance scores.",
    highlightMetric: "72.53% corpus hit rate (5,287 / 7,289)",
  },
  {
    stage: 8,
    name: "Multimodal MLLM Bundle & JSON Schema",
    shortName: "MLLM Schema",
    group: "MLLM Reasoning",
    script: "src/mllm_pipeline.py (MLLMPipeline.analyze_scene)",
    inputs: "2 PIL keyframes, mono WAV upload, ASR, OCR, memory, graph & RAG",
    mechanics:
      "Prompts Gemini Flash-Lite (temp=0.2) with strict JSON schema enforcement and exponential backoff retry to emit 8 structured pragmatic fields.",
    outputs: "Validated 8-field JSON pragmatic analysis.",
    highlightMetric: "8 enforced JSON schema fields",
  },
  {
    stage: 9,
    name: "Pragmatic Intent Classification",
    shortName: "Pragmatic Intent",
    group: "MLLM Reasoning",
    script: "src/mllm_pipeline.py, src/evaluate_cfms_explainability_day3.py",
    inputs: "Multimodal MLLM bundle",
    mechanics:
      "Disentangles humor mechanism into direct humor (3,699 scenes), sarcasm (12), irony (8), or none (3,570), encoded as one-hot features for Stage 12.",
    outputs: "Categorical pragmatic_type & mechanism indicators.",
    highlightMetric: "50.75% humor / 48.98% none",
  },
  {
    stage: 10,
    name: "Humor Target Identification",
    shortName: "Target Detection",
    group: "MLLM Reasoning",
    script: "src/mllm_pipeline.py, src/identify_humor_targets.py",
    inputs: "Multimodal MLLM bundle",
    mechanics:
      "Identifies who or what the comedic remark or visual gag targets (e.g., self-deprecation, societal expectation, interviewer) and encodes has_target for stacking.",
    outputs: "Natural-language target string & binary indicator.",
    highlightMetric: "Target-aware pragmatic signal",
  },
  {
    stage: 11,
    name: "Evidence-Grounded Rationale & Counterfactuals",
    shortName: "CFMS Rationale",
    group: "MLLM Reasoning",
    script: "src/mllm_pipeline.py, src/evaluate_cfms_explainability_day3.py",
    inputs: "Multimodal MLLM bundle",
    mechanics:
      "Generates modality-attributed cues_used, an evidence-grounded explanation, a causal counterfactual_reasoning edit, and calibrated self-confidence.",
    outputs: "CFMS explainability payload (71.67% counterfactual completeness).",
    highlightMetric: "4.80/5 Cultural · 5.00/5 CF Likert",
  },
  {
    stage: 12,
    name: "Calibrated Meta-Stacker & Student Distillation",
    shortName: "Stacker & Distill",
    group: "Calibration & Distillation",
    script: "src/train_unified_stage12_pro.py, src/train_full_corpus_distillation_7289.py",
    inputs: "ViT + Swin + Prosody + SVD Text + MLLM signals under GroupKFold(video_id)",
    mechanics:
      "Stage 12A stacks Gold features (65.56% Acc, p=0.01621 vs human). Stage 12B distills high-confidence teacher pseudo-labels onto raw zero-leakage inputs across all 7,289 scenes.",
    outputs: "Leakage-free calibrated probabilities & selective confidence curve.",
    highlightMetric: "73.74% Acc · 0.7795 ROC-AUC",
  },
];

export const MENTOR_PAPERS: MentorPaper[] = [
  {
    id: "swin",
    title: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows",
    authors: "Liu et al.",
    venue: "ICCV 2021",
    stageIntegration: "Stage 2 & Stage 4",
    contribution:
      "Hierarchical swin_tiny_patch4_window7_224 visual backbone capturing multi-scale facial expressions, gestures, and scene layout deltas.",
    empiricalImpact: "Core visual encoder inside Day 1 (64.07% Acc, 0.6932 AUC).",
  },
  {
    id: "freqdebias",
    title: "FreqDebias: Frequency-Domain Debiasing for Spurious Shortcut Suppression",
    authors: "Mitigating Studio/Channel Shortcuts",
    venue: "Day 1 Integration",
    stageIntegration: "Stage 2",
    contribution:
      "Suppresses high-frequency studio lighting, background texture, and channel-watermark shortcuts so classifiers generalize across unseen videos.",
    empiricalImpact: "+4.44% over zero-shot MLLM on Gold GroupKFold (64.07%).",
  },
  {
    id: "kstylelora",
    title: "K-StyleLoRA: Mutual-Information Low-Rank Adaptation",
    authors: "Parameter-Efficient Multimodal Adapter",
    venue: "Day 2 Integration",
    stageIntegration: "Stage 2 & Stage 12",
    contribution:
      "Applies inner 3-fold GroupKFold out-of-fold base logits with a low-rank residual adapter to prevent in-sample overfitting on small Gold splits.",
    empiricalImpact: "64.44% Acc / 63.52% Macro F1 when paired with MC-Dropout.",
  },
  {
    id: "mcdropout",
    title: "Stable MC-Dropout: Epistemic Uncertainty & Selective Calibration",
    authors: "Gal & Ghahramani Adaptation",
    venue: "Day 2 Integration",
    stageIntegration: "Stage 12",
    contribution:
      "Runs 30 stochastic forward passes to estimate predictive variance, enabling selective abstention on ambiguous deadpan scenes.",
    empiricalImpact: "Calibrated confidence coverage: 68.36% of corpus at >=0.90.",
  },
  {
    id: "qiu67",
    title: "Qiu et al. Models 6 & 7: Commonsense & Window Incongruity",
    authors: "Qiu et al.",
    venue: "Multimodal Humor Baseline",
    stageIntegration: "Stage 4 & Stage 5",
    contribution:
      "Models setup-punchline emotional contrast (Model 7) and commonsense incongruity (Model 6) across conversational windows.",
    empiricalImpact: "60.19% (Model 7) & 61.67% (Model 6) under strict GroupKFold.",
  },
  {
    id: "whenculturesmeet",
    title: "When Cultures Meet: Culturally Grounded Idiom & Code-Switch Retrieval",
    authors: "Cultural NLP / RAG",
    venue: "Stage 7 Integration",
    stageIntegration: "Stage 7",
    contribution:
      "Grounds Hinglish idioms, diaspora stand-up tropes, and Indian cultural references (e.g., 'Sharma ji ka beta', 'Jugaad') via a 93-entry RAG KB.",
    empiricalImpact: "72.53% corpus hit rate (5,287 / 7,289 scenes).",
  },
  {
    id: "cfms",
    title: "CFMS: Counterfactual Multimodal Sarcasm & Pragmatic Explainability",
    authors: "Explainable Multimodal Reasoning",
    venue: "Stage 11 & Day 3 Audit",
    stageIntegration: "Stage 11",
    contribution:
      "Enforces causal counterfactual edits ('if X cue were absent, humor flips') alongside modality-attributed rationales.",
    empiricalImpact: "71.67% counterfactual completeness; 5.00/5 CF Likert score.",
  },
];

export const ABLATION_ROWS: AblationRow[] = [
  {
    id: "human",
    model: "Human Annotator Ceiling",
    split: "N=100 Double-Annotated",
    acc: 61.0,
    macroF1: 59.84,
    rocAuc: null,
    keyContribution: "Inter-annotator kappa = 0.2383 (scene-only ceiling)",
    category: "Baseline",
  },
  {
    id: "raw-mllm",
    model: "Raw Stage-12 MLLM (Zero-Shot)",
    split: "N=540 Gold Subset",
    acc: 59.63,
    macroF1: 58.9,
    rocAuc: 0.5601,
    keyContribution: "Unstacked MLLM baseline without prosody/ViT calibration",
    category: "Baseline",
  },
  {
    id: "qiu-7",
    model: "Qiu et al. Model 7 (Window Incongruity)",
    split: "N=540 5-Fold GroupKFold",
    acc: 60.19,
    macroF1: 59.48,
    rocAuc: 0.6382,
    keyContribution: "Setup–punchline emotional contrast",
    category: "Mentor Paper",
  },
  {
    id: "qiu-6",
    model: "Qiu et al. Model 6 (Commonsense)",
    split: "N=540 5-Fold GroupKFold",
    acc: 61.67,
    macroF1: 61.29,
    rocAuc: 0.6446,
    keyContribution: "Commonsense emotional incongruity",
    category: "Mentor Paper",
  },
  {
    id: "v01-late",
    model: "v0.1 Text-Audio Late Fusion",
    split: "N=391 Complete-Case",
    acc: 63.17,
    macroF1: 63.06,
    rocAuc: 0.6612,
    keyContribution: "Early multimodal baseline on complete-case subset",
    category: "Baseline",
  },
  {
    id: "day1-swin",
    model: "Day 1: Swin-Tiny + FreqDebias",
    split: "N=540 5-Fold GroupKFold",
    acc: 64.07,
    macroF1: 63.18,
    rocAuc: 0.6932,
    keyContribution: "Spectral shortcut suppression across unseen channels",
    category: "Ablation",
  },
  {
    id: "day2-kstyle",
    model: "Day 2: K-StyleLoRA + MC-Dropout",
    split: "N=540 5-Fold GroupKFold",
    acc: 64.44,
    macroF1: 63.52,
    rocAuc: 0.6811,
    keyContribution: "MI residual adapter + 30-pass epistemic uncertainty",
    category: "Ablation",
  },
  {
    id: "gold-stacker",
    model: "Unified 12-Stage Stacker (Gold)",
    split: "N=540 5-Fold GroupKFold",
    acc: 65.56,
    macroF1: 64.12,
    rocAuc: 0.7045,
    keyContribution: "ViT + prosody + MLLM (p=0.01621 vs human ceiling)",
    category: "Proposed",
    isHighlight: true,
  },
  {
    id: "student-distill",
    model: "Full-Corpus Student Distillation",
    split: "N=7,289 5-Fold GroupKFold",
    acc: 73.74,
    macroF1: 69.27,
    rocAuc: 0.7795,
    keyContribution: "Zero-leakage multimodal scaling (+8.18% over Gold stacker)",
    category: "Proposed",
    isHighlight: true,
  },
];

export const FIGURES: FigureItem[] = [
  {
    id: "arch",
    src: "/figures/mmhd_12stage_architecture.png",
    title: "12-Stage MMHD Architecture",
    caption:
      "End-to-end 5-stream ingestion, cross-image delta, 3-turn memory graph, Stage-7 Cultural RAG, MLLM pragmatic schema, and Stage-12 Gold Stacker + Student Distillation.",
    tag: "Architecture",
  },
  {
    id: "ablation",
    src: "/figures/ablation_comparison.png",
    title: "Master Component Ablation Comparison",
    caption:
      "Progression from Raw Stage-12 MLLM (59.63%) and Human Ceiling (61.00%) through Swin+FreqDebias (64.07%), K-StyleLoRA (64.44%), Gold Stacker (65.56%), and Student Distillation (73.74%).",
    tag: "Ablations",
  },
  {
    id: "calibration",
    src: "/figures/selective_calibration_curve.png",
    title: "Selective Calibration & Confidence Curve",
    caption:
      "Accuracy–coverage trade-off across confidence thresholds, illustrating high-confidence >=0.90 coverage (68.36% of corpus, N=4,983 scenes).",
    tag: "Calibration",
  },
  {
    id: "taxonomy",
    src: "/figures/pragmatic_taxonomy_chart.png",
    title: "Pragmatic Intent Taxonomy Distribution",
    caption:
      "Breakdown of Stage-9 pragmatic mechanisms across all 7,289 scenes: direct humor (3,699), non-humorous (3,570), sarcasm (12), and irony (8).",
    tag: "Taxonomy",
  },
  {
    id: "significance",
    src: "/figures/significance_gain_chart.png",
    title: "Statistical Significance Gains",
    caption:
      "One-sided binomial significance tests confirming Unified Stacker (65.56%) outperforms both Human Ceiling (p=0.01621) and Raw MLLM (p=0.00268).",
    tag: "Significance",
  },
  {
    id: "qualitative",
    src: "/figures/qualitative_case_study.png",
    title: "Qualitative CFMS Case Study",
    caption:
      "Multimodal scene walkthrough showing ASR, EasyOCR, Cultural RAG retrieval, MLLM pragmatic rationale, and CFMS counterfactual edit.",
    tag: "Case Study",
  },
];

export const BIBTEX_CITATION = `@inproceedings{mmhd2026conversational,
  title     = {MMHD: Breaking the Subjectivity--Leakage Paradox in Conversational Multimodal Humor Detection},
  author    = {MMHD Research Group},
  year      = {2026},
  note      = {7,289-scene 5-stream benchmark with GroupKFold(video_id) zero-leakage evaluation, Stage-7 Cultural RAG, and CFMS counterfactual rationales}
}`;
