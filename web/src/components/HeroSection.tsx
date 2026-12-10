import { ArrowUpRight, Database, GitBranch, Layers, Sparkles } from "lucide-react";
import type { ShowcaseMetrics } from "@/types/mmhd";

interface HeroSectionProps {
  metrics: ShowcaseMetrics;
}

export function HeroSection({ metrics }: HeroSectionProps) {
  const kpis = [
    {
      label: "Validated Corpus",
      value: metrics.corpus_n.toLocaleString("en-US"),
      unit: "Scenes",
      detail: `${metrics.humorous.toLocaleString("en-US")} humorous · ${metrics.non_humorous.toLocaleString("en-US")} non-humorous · ${metrics.videos} videos`,
      accent: "teal" as const,
      icon: Database,
    },
    {
      label: "Gold Meta-Stacker",
      value: `${metrics.gold_stacker_acc.toFixed(2)}%`,
      unit: `p = ${metrics.p_vs_human.toFixed(5)}`,
      detail: `Beats ${metrics.human_acc.toFixed(2)}% human ceiling · ${metrics.gold_stacker_auc.toFixed(4)} ROC-AUC`,
      accent: "teal" as const,
      icon: Layers,
    },
    {
      label: "Student Distillation",
      value: `${metrics.distill_acc.toFixed(2)}%`,
      unit: `${metrics.distill_auc.toFixed(4)} AUC`,
      detail: `Macro F1 ${metrics.distill_f1.toFixed(2)}% · Zero-leakage GroupKFold(video_id)`,
      accent: "amber" as const,
      icon: Sparkles,
    },
    {
      label: "Stage-7 Cultural RAG",
      value: `${metrics.stage7_coverage.toFixed(2)}%`,
      unit: `${metrics.stage7_kb_entries} KB entries`,
      detail: `${metrics.stage7_hits.toLocaleString("en-US")} corpus hits · ${metrics.cfms_completeness.toFixed(2)}% CFMS completeness`,
      accent: "amber" as const,
      icon: GitBranch,
    },
  ];

  return (
    <section
      id="overview"
      className="relative border-b border-[var(--border-hairline)] bg-[var(--bg-page)]"
    >
      <div className="editorial-grid absolute inset-0 opacity-40 pointer-events-none" />
      <div className="relative mx-auto max-w-7xl px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1 font-medium text-[var(--accent-teal)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent-teal)]" />
            STRICT GROUPKFOLD(VIDEO_ID) · ZERO SPEAKER LEAKAGE
          </span>
          <span className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1 text-[var(--text-secondary)]">
            5-Stream Multimodal Benchmark
          </span>
        </div>

        <h1 className="mt-6 max-w-4xl text-3xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-5xl sm:leading-[1.1]">
          Breaking the Subjectivity–Leakage Paradox in Conversational Multimodal Humor Detection
        </h1>

        <p className="mt-5 max-w-3xl text-base leading-relaxed text-[var(--text-secondary)] sm:text-lg">
          Random scene-level splits inflate humor accuracy above 85% by memorizing studio lighting,
          microphone timbre, and speaker identity. Under strict{" "}
          <code className="rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-sm text-[var(--text-primary)]">
            GroupKFold(video_id)
          </code>{" "}
          evaluation, isolated scenes exhibit a{" "}
          <span className="font-mono font-medium text-[var(--text-primary)]">
            {metrics.human_acc.toFixed(2)}%
          </span>{" "}
          human agreement ceiling (
          <span className="font-mono text-[var(--text-primary)]">
            κ = {metrics.human_kappa.toFixed(4)}
          </span>
          ). MMHD resolves this via a 12-stage pragmatic pipeline combining cross-image deltas,
          3-turn conversation graphs, Indian Cultural RAG, and CFMS counterfactual distillation.
        </p>

        <div className="mt-8 flex flex-wrap items-center gap-3">
          <a
            href="#explorer"
            className="inline-flex items-center gap-2 rounded-md bg-[var(--text-primary)] px-4 py-2 text-sm font-medium text-[var(--bg-page)] transition-opacity hover:opacity-90"
          >
            Explore 7,289 Scenes
            <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
          </a>
          <a
            href="#ablations"
            className="inline-flex items-center gap-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-card)] px-4 py-2 text-sm font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)]"
          >
            View Ablation Matrix
          </a>
        </div>

        {/* 4 Monospace KPI Cards */}
        <div className="mt-12 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {kpis.map((kpi) => {
            const Icon = kpi.icon;
            const accentColor =
              kpi.accent === "teal" ? "text-[var(--accent-teal)]" : "text-[var(--accent-amber)]";
            return (
              <div
                key={kpi.label}
                className="flex flex-col justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5 transition-colors hover:border-[var(--text-muted)]"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium uppercase tracking-wider text-[var(--text-secondary)]">
                    {kpi.label}
                  </span>
                  <Icon className={`h-4 w-4 ${accentColor}`} aria-hidden="true" />
                </div>

                <div className="mt-3 flex items-baseline gap-2">
                  <span className="font-mono text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
                    {kpi.value}
                  </span>
                  <span className={`font-mono text-xs font-medium ${accentColor}`}>
                    {kpi.unit}
                  </span>
                </div>

                <p className="mt-2 font-mono text-[11px] leading-relaxed text-[var(--text-muted)]">
                  {kpi.detail}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
