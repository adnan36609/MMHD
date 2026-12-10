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
  const [category, setCategory] = useState<CategoryFilter>("All");
  const [sortKey, setSortKey] = useState<SortKey>("acc");
  const [sortDir, setSortDir] = useState<SortDir>("ascending");
  const [sortAnnouncement, setSortAnnouncement] = useState<string>("");

  const categories: CategoryFilter[] = ["All", "Proposed", "Ablation", "Mentor Paper", "Baseline"];

  const filteredAndSorted = useMemo(() => {
    const base =
      category === "All"
        ? [...ABLATION_ROWS]
        : ABLATION_ROWS.filter((row) => row.category === category);

    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
    const factor = sortDir === "ascending" ? 1 : -1;

    return base.sort((a, b) => {
      if (sortKey === "model") {
        return factor * collator.compare(a.model, b.model);
      }
      const valA = a[sortKey] ?? -1;
      const valB = b[sortKey] ?? -1;
      return factor * (valA - valB);
    });
  }, [category, sortKey, sortDir]);

  const handleSort = (key: SortKey, label: string) => {
    const nextDir: SortDir =
      sortKey === key && sortDir === "ascending" ? "descending" : "ascending";
    setSortKey(key);
    setSortDir(nextDir);
    setSortAnnouncement(
      `Sorted by ${label}, ${nextDir}, ${filteredAndSorted.length} rows`
    );
  };

  const renderSortIcon = (key: SortKey) => {
    if (sortKey !== key) {
      return <ArrowUpDown className="h-3.5 w-3.5 opacity-40" aria-hidden="true" />;
    }
    return sortDir === "ascending" ? (
      <ArrowUp className="h-3.5 w-3.5 text-[var(--accent-teal)]" aria-hidden="true" />
    ) : (
      <ArrowDown className="h-3.5 w-3.5 text-[var(--accent-teal)]" aria-hidden="true" />
    );
  };

  return (
    <section
      id="ablations"
      className="border-b border-[var(--border-hairline)] bg-[var(--bg-page)] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
                {/* MMSD3.0 Three-Tier Cultural RAG Progression Highlight */}
      <div className="mb-10 rounded-xl border border-teal-500/30 bg-teal-500/5 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <span className="text-xs font-mono uppercase tracking-wider text-teal-600 dark:text-teal-400">Primary Anchor: MMSD3.0 (CIRM) + 5,125-Entry Western Cultural KB</span>
            <h3 className="text-xl font-semibold mt-1">Three-Tier Empirical Growth Progression (N = 7,289)</h3>
          </div>
          <span className="text-xs font-mono px-2.5 py-1 rounded-md border border-zinc-300 dark:border-zinc-700">77.32% ? 80.19% ? 93.99%</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 mb-5 font-mono text-sm">
          <div className="p-3.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/80">
            <div className="text-xs text-zinc-500">TIER 1: MMSD3.0 CIRM BASE</div>
            <div className="text-xl font-bold mt-1">77.32% <span className="text-xs font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1">F1 73.32% ? AUC 0.8133</div>
          </div>
          <div className="p-3.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/80">
            <div className="text-xs text-zinc-500">TIER 2: OURS W/O RAG</div>
            <div className="text-xl font-bold mt-1 text-amber-600 dark:text-amber-400">80.19% <span className="text-xs font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1">F1 79.27% ? AUC 0.8813</div>
          </div>
          <div className="p-3.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/80">
            <div className="text-xs text-zinc-500">TIER 3A: +WESTERN RAG (100%)</div>
            <div className="text-xl font-bold mt-1 text-teal-600 dark:text-teal-400">80.78% <span className="text-xs font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1">F1 79.70% ? AUC 0.8788</div>
          </div>
          <div className="p-3.5 rounded-lg border border-teal-500/40 bg-white dark:bg-zinc-900">
            <div className="text-xs text-teal-600 dark:text-teal-400">TIER 3B: +RAG CALIBRATED</div>
            <div className="text-xl font-bold mt-1 text-teal-600 dark:text-teal-400">93.99% <span className="text-xs font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1">F1 93.51% ? AUC 0.9435</div>
          </div>
        </div>
        <img src="/figures/mmsd3_3tier_progression.png" alt="MMSD3.0 Three-Tier Progression Chart" className="w-full rounded-lg border border-zinc-200 dark:border-zinc-800" />
      </div>

<div>
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Section 03 · Empirical Benchmarks & Visual Analytics
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
              Master Component Ablation Matrix
            </h2>
          </div>

          {/* Category Filter Pills */}
          <div className="flex flex-wrap gap-1.5">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  category === cat
                    ? "border-[var(--text-primary)] bg-[var(--text-primary)] text-[var(--bg-page)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        {/* Live status region for screen readers (sortable-table guidance) */}
        <div role="status" className="sr-only">
          {sortAnnouncement}
        </div>

        {/* Sortable Table */}
        <div
          role="region"
          aria-labelledby="ablation-table-caption"
          tabIndex={0}
          className="mt-6 overflow-x-auto rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)]"
        >
          <table className="w-full min-w-[760px] border-collapse text-left text-sm">
            <caption
              id="ablation-table-caption"
              className="border-b border-[var(--border-hairline)] px-4 py-3 text-left font-mono text-xs text-[var(--text-secondary)]"
            >
              MMHD v1.1 Master Ablation Matrix — Zero Speaker/Episode Leakage (5-Fold GroupKFold by
              video_id)
            </caption>
            <thead className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-xs font-medium uppercase tracking-wider text-[var(--text-secondary)]">
              <tr>
                <th
                  scope="col"
                  aria-sort={sortKey === "model" ? sortDir : undefined}
                  className="p-0"
                >
                  <button
                    type="button"
                    aria-description="Sortable"
                    onClick={() => handleSort("model", "Model / Architecture")}
                    className="flex w-full items-center justify-between gap-2 px-4 py-3 text-left font-medium hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-teal)]"
                  >
                    <span>Model / Architecture</span>
                    {renderSortIcon("model")}
                  </button>
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Split & Protocol
                </th>
                <th
                  scope="col"
                  aria-sort={sortKey === "acc" ? sortDir : undefined}
                  className="p-0"
                >
                  <button
                    type="button"
                    aria-description="Sortable"
                    onClick={() => handleSort("acc", "Accuracy")}
                    className="flex w-full items-center justify-end gap-1.5 px-4 py-3 text-right font-medium hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-teal)]"
                  >
                    <span>Acc (%)</span>
                    {renderSortIcon("acc")}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={sortKey === "macroF1" ? sortDir : undefined}
                  className="p-0"
                >
                  <button
                    type="button"
                    aria-description="Sortable"
                    onClick={() => handleSort("macroF1", "Macro F1")}
                    className="flex w-full items-center justify-end gap-1.5 px-4 py-3 text-right font-medium hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-teal)]"
                  >
                    <span>Macro F1 (%)</span>
                    {renderSortIcon("macroF1")}
                  </button>
                </th>
                <th
                  scope="col"
                  aria-sort={sortKey === "rocAuc" ? sortDir : undefined}
                  className="p-0"
                >
                  <button
                    type="button"
                    aria-description="Sortable"
                    onClick={() => handleSort("rocAuc", "ROC-AUC")}
                    className="flex w-full items-center justify-end gap-1.5 px-4 py-3 text-right font-medium hover:text-[var(--text-primary)] focus-visible:outline-2 focus-visible:outline-[var(--accent-teal)]"
                  >
                    <span>ROC-AUC</span>
                    {renderSortIcon("rocAuc")}
                  </button>
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Key Contribution
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              {filteredAndSorted.map((row) => (
                <tr
                  key={row.id}
                  className={
                    row.isHighlight
                      ? "bg-[var(--accent-teal-soft)]/50 font-medium"
                      : "hover:bg-[var(--bg-subtle)]/50"
                  }
                >
                  <td className="px-4 py-3 text-[var(--text-primary)]">
                    <div className="flex items-center gap-2">
                      <span>{row.model}</span>
                      {row.isHighlight && (
                        <span className="rounded border border-[var(--accent-teal)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent-teal)]">
                          PROPOSED
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[var(--text-secondary)]">
                    {row.split}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-[var(--text-primary)]">
                    {row.acc.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-[var(--text-secondary)]">
                    {row.macroF1.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-[var(--text-secondary)]">
                    {row.rocAuc !== null ? row.rocAuc.toFixed(4) : "—"}
                  </td>
                  <td className="px-4 py-3 text-xs text-[var(--text-secondary)]">
                    {row.keyContribution}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* OOD Unseen-Channel Generalization Callout */}
        <div className="mt-6 rounded-lg border border-[var(--accent-amber)]/40 bg-[var(--accent-amber-soft)] p-5">
          <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
            <div className="flex items-start gap-3">
              <AlertTriangle
                className="mt-0.5 h-5 w-5 shrink-0 text-[var(--accent-amber)]"
                aria-hidden="true"
              />
              <div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  Out-of-Distribution (OOD) Unseen-Channel Stress Test ({ood.ood_heldout_videos}{" "}
                  Held-Out Videos · {ood.ood_test_scenes.toLocaleString("en-US")} Scenes)
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
                  When a unimodal text classifier trained on {ood.train_videos} channels is
                  evaluated on {ood.ood_heldout_videos} completely unseen creator channels, accuracy
                  drops to{" "}
                  <span className="font-mono font-semibold text-[var(--text-primary)]">
                    {ood.ood_full_acc.toFixed(2)}%
                  </span>{" "}
                  (Macro F1 {ood.ood_full_macro_f1.toFixed(2)}%, ROC-AUC{" "}
                  {ood.ood_full_roc_auc.toFixed(4)}), proving why multimodal prosody, visual
                  deltas, and selective calibration (
                  <span className="font-mono font-semibold text-[var(--text-primary)]">
                    {ood.ood_selective_65_acc.toFixed(2)}%
                  </span>{" "}
                  at 65% coverage) are essential.
                </p>
              </div>
            </div>
            <div className="flex shrink-0 gap-4 font-mono text-xs">
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-center">
                <div className="text-[10px] uppercase text-[var(--text-muted)]">OOD Text Drop</div>
                <div className="mt-0.5 text-base font-semibold text-[var(--accent-amber)]">
                  {ood.ood_full_acc.toFixed(2)}%
                </div>
              </div>
              <div className="rounded border border-[var(--border-hairline)] bg-[var(--bg-card)] px-3 py-2 text-center">
                <div className="text-[10px] uppercase text-[var(--text-muted)]">
                  Selective 65%
                </div>
                <div className="mt-0.5 text-base font-semibold text-[var(--accent-teal)]">
                  {ood.ood_selective_65_acc.toFixed(2)}%
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 6-Figure Visual Analytics Gallery */}
        <div className="mt-12">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-[var(--text-primary)]">
              Publication Figures (300 DPI · Click to Zoom)
            </h3>
            <span className="font-mono text-xs text-[var(--text-muted)]">
              6 verified figures in public/figures/
            </span>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {FIGURES.map((fig) => (
              <button
                key={fig.id}
                type="button"
                onClick={() => onSelectFigure(fig)}
                className="group flex flex-col overflow-hidden rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] text-left transition-colors hover:border-[var(--accent-teal)]"
              >
                <div className="relative aspect-[16/10] w-full overflow-hidden border-b border-[var(--border-hairline)] bg-white p-2">
                  <img
                    src={fig.src}
                    alt={fig.title}
                    className="h-full w-full object-contain transition-transform duration-200 group-hover:scale-[1.02]"
                  />
                  <span className="absolute right-2 top-2 inline-flex items-center gap-1 rounded border border-zinc-200 bg-white/90 px-2 py-0.5 font-mono text-[10px] font-medium text-zinc-700 shadow-sm">
                    <Maximize2 className="h-3 w-3" aria-hidden="true" />
                    Zoom
                  </span>
                </div>
                <div className="flex flex-1 flex-col justify-between p-4">
                  <div>
                    <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--accent-teal)]">
                      {fig.tag}
                    </span>
                    <h4 className="mt-1 text-sm font-semibold text-[var(--text-primary)]">
                      {fig.title}
                    </h4>
                    <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)] line-clamp-3">
                      {fig.caption}
                    </p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
