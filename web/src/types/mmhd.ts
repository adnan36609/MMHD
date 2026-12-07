export interface ShowcaseMetrics {
  corpus_n: number;
  videos: number;
  humorous: number;
  non_humorous: number;
  mean_conf: number;
  human_acc: number;
  human_kappa: number;
  gold_stacker_acc: number;
  gold_stacker_f1: number;
  gold_stacker_auc: number;
  p_vs_human: number;
  p_vs_mllm: number;
  distill_acc: number;
  distill_f1: number;
  distill_auc: number;
  stage7_kb_entries: number;
  stage7_hits: number;
  stage7_coverage: number;
  cfms_completeness: number;
  cfms_likert: {
    cultural: number;
    counterfactual: number;
    grounding: number;
  };
}

export interface OodAudit {
  train_videos: number;
  ood_heldout_videos: number;
  ood_test_scenes: number;
  ood_full_acc: number;
  ood_full_macro_f1: number;
  ood_full_roc_auc: number;
  ood_selective_65_acc: number;
  ood_selective_65_auc: number;
}

export interface RawSceneRecord {
  id: string;
  vid: string;
  t: string;
  ocr: string;
  p: "humorous" | "non_humorous" | string;
  pt: "humor" | "sarcasm" | "irony" | "none" | string;
  c: number;
  exp: string;
  cf: string;
}

export interface ShowcasePayload {
  metrics: ShowcaseMetrics;
  ood: OodAudit;
  scenes: RawSceneRecord[];
}

export interface PipelineStage {
  stage: number;
  name: string;
  shortName: string;
  group: "Ingestion" | "Context & RAG" | "MLLM Reasoning" | "Calibration & Distillation";
  script: string;
  inputs: string;
  mechanics: string;
  outputs: string;
  highlightMetric?: string;
}

export interface MentorPaper {
  id: string;
  title: string;
  authors: string;
  venue: string;
  stageIntegration: string;
  contribution: string;
  empiricalImpact: string;
}

export interface AblationRow {
  id: string;
  model: string;
  split: string;
  acc: number;
  macroF1: number;
  rocAuc: number | null;
  keyContribution: string;
  category: "Baseline" | "Mentor Paper" | "Ablation" | "Proposed";
  isHighlight?: boolean;
}

export interface FigureItem {
  id: string;
  src: string;
  title: string;
  caption: string;
  tag: string;
}
