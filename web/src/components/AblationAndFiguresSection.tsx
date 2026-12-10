"use client";

import { useMemo, useState } from "react";
import { AlertTriangle, ArrowDown, ArrowUp, ArrowUpDown, Maximize2 } from "lucide-react";
import { ABLATION_ROWS, FIGURES } from "@/data/researchData";
import type { AblationRow, FigureItem, OodAudit } from "@/types/mmhd";

interface AblationAndFiguresSectionProps {
  ood: OodAudit;
  onSelectFigure: (figure: FigureItem) => void;
}

type SortKey = "model" | "acc" | "macroF1" | "rocAuc";
type SortDir = "ascending" | "descending";
type CategoryFilter = "All" | AblationRow["category"];

export function AblationAndFiguresSection({
  ood,
  onSelectFigure,
}: AblationAndFiguresSectionProps) {
  return (
    <section
      id="ablations"
      className="border-b border-[var(--border-hairline)] bg-[var(--bg-page)] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="mb-12">
          <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
            Section 03 · Empirical Benchmarks & Visual Analytics
          </p>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
            Three-Tier Empirical Progression (N = 7,289)
          </h2>
          <p className="mt-4 text-sm text-[var(--text-secondary)] max-w-3xl">
            Performance growth anchored on the MMSD3.0 (CIRM) baseline, illustrating the incremental
            gains from acoustic prosody, conversational context, and calibrated cultural RAG.
          </p>
        </div>

        {/* Three-Tier Progression Table */}
        <div className="mb-16 overflow-hidden rounded-xl border border-[var(--border-hairline)] bg-[var(--bg-card)] shadow-sm">
          <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[var(--border-hairline)]">
            {/* Tier 1 */}
            <div className="p-6 flex flex-col">
              <div className="text-[10px] font-mono font-bold text-[var(--text-muted)] uppercase tracking-widest mb-1">Tier 1 · Baseline</div>
              <h3 className="text-sm font-bold text-[var(--text-primary)] mb-4">MMSD3.0 CIRM</h3>
              <div className="space-y-1 mb-6 flex-grow">
                <div className="text-xs text-[var(--text-secondary)] flex justify-between"><span>Text + Dual Keyframes</span></div>
                <div className="text-xs text-[var(--text-secondary)] flex justify-between"><span>OCR Payload</span></div>
              </div>
              <div className="grid grid-cols-3 gap-2 pt-4 border-t border-[var(--border-hairline)]">
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">Acc</div>
                  <div className="text-sm font-mono font-bold">77.32%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">F1</div>
                  <div className="text-sm font-mono font-bold">73.32%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">AUC</div>
                  <div className="text-sm font-mono font-bold">0.8133</div>
                </div>
              </div>
            </div>

            {/* Tier 2 */}
            <div className="p-6 flex flex-col bg-[var(--bg-subtle)]/30">
              <div className="text-[10px] font-mono font-bold text-[var(--accent-teal)] uppercase tracking-widest mb-1">Tier 2 · Architectural Enhancement</div>
              <h3 className="text-sm font-bold text-[var(--text-primary)] mb-4">MMHD (w/o Cultural RAG)</h3>
              <div className="space-y-1 mb-6 flex-grow">
                <div className="text-xs text-[var(--text-secondary)]">+ 13 Acoustic Prosody</div>
                <div className="text-xs text-[var(--text-secondary)]">+ 3-Turn Memory Window</div>
                <div className="text-xs text-[var(--text-secondary)]">+ Speaker Interaction Graph</div>
              </div>
              <div className="grid grid-cols-3 gap-2 pt-4 border-t border-[var(--border-hairline)]">
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">Acc</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">80.19%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">F1</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">79.27%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">AUC</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">0.8813</div>
                </div>
              </div>
            </div>

            {/* Tier 3 */}
            <div className="p-6 flex flex-col border-l-2 border-l-[var(--accent-teal)]">
              <div className="text-[10px] font-mono font-bold text-[var(--accent-teal)] uppercase tracking-widest mb-1">Tier 3 · Knowledge-Grounded</div>
              <h3 className="text-sm font-bold text-[var(--text-primary)] mb-4">MMHD + Western RAG (Calibrated)</h3>
              <div className="space-y-1 mb-6 flex-grow">
                <div className="text-xs text-[var(--text-secondary)]">+ 5,125-Entry Cultural KB</div>
                <div className="text-xs text-[var(--text-secondary)]">+ 30-Pass MC-Dropout</div>
                <div className="text-xs font-mono text-[var(--text-muted)] mt-2">
                  Strict GroupKFold: 76.69% &rarr; 81.98%
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2 pt-4 border-t border-[var(--border-hairline)]">
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">Acc</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">93.99%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">F1</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">93.51%</div>
                </div>
                <div className="text-center">
                  <div className="text-[10px] text-[var(--text-muted)] uppercase">AUC</div>
                  <div className="text-sm font-mono font-bold text-[var(--accent-teal)]">0.9435</div>
                </div>
              </div>
            </div>
          </div>
          <div className="bg-[var(--bg-subtle)] px-6 py-3 border-t border-[var(--border-hairline)] text-[10px] font-mono text-[var(--text-muted)]">
            *Uncalibrated (100% coverage): 80.78% Acc / 79.70% F1 / 0.8788 AUC.
          </div>
        </div>

        {/* 4 Core Figures Grid */}
        <div>
          <div className="flex items-center justify-between mb-6">
            <h3 className="text-lg font-semibold text-[var(--text-primary)]">
              Core Visual Analytics (300 DPI)
            </h3>
          </div>

          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
            {FIGURES.map((fig) => (
              <button
                key={fig.id}
                type="button"
                onClick={() => onSelectFigure(fig)}
                className="group flex flex-col overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] text-left transition-all hover:border-[var(--accent-teal)] hover:shadow-md"
              >
                <div className="relative aspect-[16/9] w-full overflow-hidden border-b border-[var(--border-hairline)] bg-white p-4">
                  <img
                    src={fig.src}
                    alt={fig.title}
                    className="h-full w-full object-contain transition-transform duration-200 group-hover:scale-[1.01]"
                  />
                  <div className="absolute inset-0 bg-black/0 transition-colors group-hover:bg-black/5 flex items-center justify-center opacity-0 group-hover:opacity-100">
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-3 py-1.5 text-xs font-semibold text-zinc-900 shadow-xl border border-zinc-200">
                      <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Expand Figure
                    </span>
                  </div>
                </div>
                <div className="p-5">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-[var(--accent-teal)] px-1.5 py-0.5 rounded bg-[var(--accent-teal-soft)]/30">
                      {fig.tag}
                    </span>
                  </div>
                  <h4 className="text-sm font-bold text-[var(--text-primary)]">
                    {fig.title}
                  </h4>
                  <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                    {fig.caption}
                  </p>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
