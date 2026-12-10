"use client";

import { useState } from "react";
import { BookOpen, Cpu, Maximize2 } from "lucide-react";
import { MENTOR_PAPERS, PIPELINE_STAGES } from "@/data/researchData";

interface ArchitectureSectionProps {
  onZoomDiagram: () => void;
}

export function ArchitectureSection({ onZoomDiagram }: ArchitectureSectionProps) {
  const [activeTab, setActiveTab] = useState<"stages" | "papers">("stages");
  const [selectedStageNum, setSelectedStageNum] = useState<number>(7);
  const [selectedPaperId, setSelectedPaperId] = useState<string>(MENTOR_PAPERS[0].id);

  const selectedStage =
    PIPELINE_STAGES.find((s) => s.stage === selectedStageNum) ?? PIPELINE_STAGES[0];
  const selectedPaper =
    MENTOR_PAPERS.find((p) => p.id === selectedPaperId) ?? MENTOR_PAPERS[0];

  return (
    <section
      id="architecture"
      className="border-b border-[var(--border-hairline)] bg-[var(--bg-page)] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Section 02 · Architecture & Literature Synthesis
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
              12-Stage Pipeline & 7 Foundational Papers
            </h2>
          </div>

          <div
            role="tablist"
            aria-label="Architecture explorer mode"
            className="inline-flex rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "stages"}
              onClick={() => setActiveTab("stages")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${activeTab === "stages"
                  ? "bg-[var(--text-primary)] text-[var(--bg-page)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
            >
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
              Stages 1–12
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "papers"}
              onClick={() => setActiveTab("papers")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${activeTab === "papers"
                  ? "bg-[var(--text-primary)] text-[var(--bg-page)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
            >
              <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
              7 Papers
            </button>
          </div>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
          {/* Left: Architecture Diagram */}
          <div className="lg:col-span-5">
            <div className="overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)]">
              <div className="flex items-center justify-between border-b border-[var(--border-hairline)] px-4 py-2.5">
                <span className="font-mono text-xs font-medium text-[var(--text-secondary)]">
                  figures/mmhd_12stage_architecture.png
                </span>
                <button
                  type="button"
                  onClick={onZoomDiagram}
                  className="inline-flex items-center gap-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-1 text-[11px] font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)]"
                >
                  <Maximize2 className="h-3 w-3" aria-hidden="true" />
                  Zoom
                </button>
              </div>
              <button
                type="button"
                onClick={onZoomDiagram}
                className="block w-full cursor-zoom-in bg-white p-2 text-left"
                aria-label="Open enlarged 12-stage architecture diagram"
              >
                <img
                  src="/figures/mmhd_12stage_architecture.png"
                  alt="MMHD 12-stage multimodal humor detection architecture diagram"
                  className="h-auto w-full rounded object-contain"
                />
              </button>
              <div className="border-t border-[var(--border-hairline)] px-4 py-3 text-xs leading-relaxed text-[var(--text-secondary)]">
                Five synchronized streams (ASR, 2 keyframes, 16 kHz audio, EasyOCR, emoji) flow
                through cross-image deltas, 3-turn memory graphs, Cultural RAG, and MLLM pragmatic
                JSON before Stage-12 Gold Stacking and Student Distillation.
              </div>
            </div>
          </div>

          {/* Right: Interactive Stage / Paper Explorer */}
          <div className="lg:col-span-7">
            {activeTab === "stages" ? (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5">
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4">
                  {PIPELINE_STAGES.map((stage) => {
                    const active = stage.stage === selectedStageNum;
                    return (
                      <button
                        key={stage.stage}
                        type="button"
                        onClick={() => setSelectedStageNum(stage.stage)}
                        className={`flex flex-col items-start rounded-md border p-2.5 text-left transition-colors ${active
                            ? "border-[var(--accent-teal)] bg-[var(--accent-teal-soft)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-page)] hover:border-[var(--text-muted)]"
                          }`}
                      >
                        <span
                          className={`font-mono text-[11px] font-semibold ${active ? "text-[var(--accent-teal)]" : "text-[var(--text-muted)]"
                            }`}
                        >
                          STAGE {String(stage.stage).padStart(2, "0")}
                        </span>
                        <span className="mt-0.5 text-xs font-medium text-[var(--text-primary)] line-clamp-1">
                          {stage.shortName}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {/* Selected Stage Detail */}
                <div className="mt-5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="font-mono text-xs font-medium text-[var(--accent-teal)]">
                        STAGE {String(selectedStage.stage).padStart(2, "0")} · {selectedStage.group}
                      </span>
                      <h3 className="mt-1 text-lg font-semibold text-[var(--text-primary)]">
                        {selectedStage.name}
                      </h3>
                    </div>
                    {selectedStage.highlightMetric && (
                      <span className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-1 font-mono text-xs font-medium text-[var(--accent-amber)]">
                        {selectedStage.highlightMetric}
                      </span>
                    )}
                  </div>

                  <p className="mt-3 text-sm leading-relaxed text-[var(--text-secondary)]">
                    {selectedStage.mechanics}
                  </p>

                  <dl className="mt-4 grid grid-cols-1 gap-3 border-t border-[var(--border-hairline)] pt-4 text-xs sm:grid-cols-3">
                    <div>
                      <dt className="font-mono uppercase tracking-wider text-[var(--text-muted)]">
                        Implementation
                      </dt>
                      <dd className="mt-1 font-mono text-[var(--text-primary)] break-all">
                        {selectedStage.script}
                      </dd>
                    </div>
                    <div>
                      <dt className="font-mono uppercase tracking-wider text-[var(--text-muted)]">
                        Inputs
                      </dt>
                      <dd className="mt-1 text-[var(--text-secondary)]">{selectedStage.inputs}</dd>
                    </div>
                    <div>
                      <dt className="font-mono uppercase tracking-wider text-[var(--text-muted)]">
                        Outputs
                      </dt>
                      <dd className="mt-1 text-[var(--text-secondary)]">{selectedStage.outputs}</dd>
                    </div>
                  </dl>
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {MENTOR_PAPERS.map((paper, idx) => {
                    const active = paper.id === selectedPaperId;
                    const isFullWidth = idx === 6; // 7th paper (idx 6) spans full width
                    return (
                      <button
                        key={paper.id}
                        type="button"
                        onClick={() => setSelectedPaperId(paper.id)}
                        className={`flex flex-col items-start rounded-md border p-3 text-left transition-colors ${isFullWidth ? "sm:col-span-2" : ""
                          } ${active
                            ? "border-[var(--accent-teal)] bg-[var(--accent-teal-soft)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-page)] hover:border-[var(--text-muted)]"
                          }`}
                      >
                        <div className="flex w-full items-center justify-between gap-2">
                          <span className="font-mono text-[11px] font-semibold text-[var(--accent-teal)]">
                            {paper.stageIntegration}
                          </span>
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            {paper.venue}
                          </span>
                        </div>
                        <span className="mt-1 text-xs font-medium text-[var(--text-primary)] line-clamp-1">
                          {paper.title}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {/* Selected Paper Detail */}
                <div className="mt-5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-[var(--accent-teal)]">
                      {selectedPaper.authors} · {selectedPaper.venue}
                    </span>
                    <span className="rounded-full border border-[var(--border-hairline)] bg-[var(--bg-card)] px-2.5 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                      Integrated in {selectedPaper.stageIntegration}
                    </span>
                  </div>
                  <h3 className="mt-2 text-lg font-semibold text-[var(--text-primary)]">
                    {selectedPaper.title}
                  </h3>
                  <p className="mt-3 text-sm leading-relaxed text-[var(--text-secondary)]">
                    {selectedPaper.contribution}
                  </p>
                  <div className="mt-4 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3.5 py-2.5">
                    <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--accent-amber)]">
                      Empirical Impact:{" "}
                    </span>
                    <span className="font-mono text-xs text-[var(--text-primary)]">
                      {selectedPaper.empiricalImpact}
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
