"use client";

import { useEffect, useMemo, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Filter,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { cleanTextField, parseStreamField } from "@/lib/parseScene";
import type { RawSceneRecord, ShowcasePayload } from "@/types/mmhd";

interface CorpusExplorerSectionProps {
  onSelectScene: (scene: RawSceneRecord) => void;
}

const PAGE_SIZE = 20;

export function CorpusExplorerSection({ onSelectScene }: CorpusExplorerSectionProps) {
  const [scenes, setScenes] = useState<RawSceneRecord[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [query, setQuery] = useState<string>("");
  const [labelFilter, setLabelFilter] = useState<"all" | "humorous" | "non_humorous">("all");
  const [videoFilter, setVideoFilter] = useState<string>("all");
  const [highConfOnly, setHighConfOnly] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);

  useEffect(() => {
    let cancelled = false;
    fetch("/data/mmhd_showcase.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<ShowcasePayload>;
      })
      .then((data) => {
        if (!cancelled) {
          setScenes(data.scenes ?? []);
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load corpus");
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const videoIds = useMemo(() => {
    const set = new Set<string>();
    for (const s of scenes) {
      if (s.vid) set.add(s.vid);
    }
    return Array.from(set).sort();
  }, [scenes]);

  const filteredScenes = useMemo(() => {
    const q = query.trim().toLowerCase();
    return scenes.filter((s) => {
      if (labelFilter !== "all" && s.p !== labelFilter) return false;
      if (videoFilter !== "all" && s.vid !== videoFilter) return false;
      if (highConfOnly && (typeof s.c !== "number" || s.c < 0.9)) return false;
      if (!q) return true;

      const t = parseStreamField(s.t).value.toLowerCase();
      const ocr = parseStreamField(s.ocr).value.toLowerCase();
      const exp = cleanTextField(s.exp).toLowerCase();
      const cf = cleanTextField(s.cf).toLowerCase();

      return (
        s.id.toLowerCase().includes(q) ||
        s.vid.toLowerCase().includes(q) ||
        s.pt.toLowerCase().includes(q) ||
        t.includes(q) ||
        ocr.includes(q) ||
        exp.includes(q) ||
        cf.includes(q)
      );
    });
  }, [scenes, query, labelFilter, videoFilter, highConfOnly]);

  const totalPages = Math.max(1, Math.ceil(filteredScenes.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageScenes = useMemo(() => {
    const start = (safePage - 1) * PAGE_SIZE;
    return filteredScenes.slice(start, start + PAGE_SIZE);
  }, [filteredScenes, safePage]);

  const resetFilters = () => {
    setQuery("");
    setLabelFilter("all");
    setVideoFilter("all");
    setHighConfOnly(false);
    setPage(1);
  };

  const hasActiveFilters =
    query.trim() !== "" || labelFilter !== "all" || videoFilter !== "all" || highConfOnly;

  return (
    <section
      id="explorer"
      className="border-b border-[var(--border-hairline)] bg-[var(--bg-page)] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Section 04 · Full-Corpus Interactive Explorer
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
              Explore All 7,289 Validated Scenes
            </h2>
            <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
              Client-side search &amp; filtering across ASR transcripts, EasyOCR overlays, MLLM
              pragmatic rationales, and CFMS counterfactual edits.
            </p>
          </div>

          <div className="font-mono text-xs text-[var(--text-secondary)]">
            {loading ? (
              <span>Loading 7,289 scenes…</span>
            ) : (
              <span>
                Showing{" "}
                <strong className="text-[var(--text-primary)]">
                  {filteredScenes.length.toLocaleString("en-US")}
                </strong>{" "}
                of {scenes.length.toLocaleString("en-US")} scenes
              </span>
            )}
          </div>
        </div>

        {/* Filter Bar */}
        <div className="mt-6 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
            {/* Search Input */}
            <div className="relative md:col-span-5">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setPage(1);
                }}
                placeholder="Search transcript, OCR, rationale, counterfactual, or scene ID…"
                aria-label="Search corpus scenes"
                className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] py-2 pl-9 pr-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-teal)] focus:outline-none"
              />
            </div>

            {/* Label Filter */}
            <div className="flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] p-1 md:col-span-3">
              {(
                [
                  { id: "all", label: "All" },
                  { id: "humorous", label: "Humorous" },
                  { id: "non_humorous", label: "Non-Humorous" },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setLabelFilter(opt.id);
                    setPage(1);
                  }}
                  className={`flex-1 rounded px-2 py-1 text-xs font-medium transition-colors ${
                    labelFilter === opt.id
                      ? "bg-[var(--text-primary)] text-[var(--bg-page)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {/* Video ID Dropdown */}
            <div className="md:col-span-2">
              <select
                value={videoFilter}
                onChange={(e) => {
                  setVideoFilter(e.target.value);
                  setPage(1);
                }}
                aria-label="Filter by Video ID"
                className="w-full rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-[var(--accent-teal)] focus:outline-none"
              >
                <option value="all">All Videos ({videoIds.length})</option>
                {videoIds.map((vid) => (
                  <option key={vid} value={vid}>
                    {vid}
                  </option>
                ))}
              </select>
            </div>

            {/* Confidence >= 0.90 Toggle */}
            <div className="flex items-center justify-between gap-2 md:col-span-2">
              <label className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--accent-teal)]">
                <input
                  type="checkbox"
                  checked={highConfOnly}
                  onChange={(e) => {
                    setHighConfOnly(e.target.checked);
                    setPage(1);
                  }}
                  className="h-3.5 w-3.5 rounded"
                />
                <span className="font-mono">Conf ≥ 0.90</span>
              </label>
            </div>
          </div>

          {hasActiveFilters && (
            <div className="mt-3 flex items-center justify-between border-t border-[var(--border-hairline)] pt-3 text-xs">
              <span className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
                <Filter className="h-3.5 w-3.5" aria-hidden="true" />
                Active filters applied
              </span>
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex items-center gap-1 font-mono text-xs text-[var(--accent-teal)] hover:underline"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
                Reset filters
              </button>
            </div>
          )}
        </div>

        {/* Results Grid */}
        {error ? (
          <div className="mt-6 rounded-lg border border-[var(--accent-amber)]/50 bg-[var(--accent-amber-soft)] p-6 text-sm text-[var(--text-primary)]">
            Unable to load corpus JSON: {error}
          </div>
        ) : loading ? (
          <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
            {Array.from({ length: 6 }).map((_, idx) => (
              <div
                key={idx}
                className="h-36 animate-pulse rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4"
              />
            ))}
          </div>
        ) : pageScenes.length === 0 ? (
          <div className="mt-6 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-10 text-center">
            <p className="text-sm font-medium text-[var(--text-primary)]">
              No scenes match your current search and filter criteria.
            </p>
            <button
              type="button"
              onClick={resetFilters}
              className="mt-3 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] px-3 py-1.5 font-mono text-xs text-[var(--accent-teal)] hover:border-[var(--accent-teal)]"
            >
              Clear all filters
            </button>
          </div>
        ) : (
          <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2">
            {pageScenes.map((scene) => {
              const asr = parseStreamField(scene.t);
              const ocr = parseStreamField(scene.ocr);
              const exp = cleanTextField(scene.exp);
              const isHumorous = scene.p === "humorous";

              return (
                <button
                  key={scene.id}
                  type="button"
                  onClick={() => onSelectScene(scene)}
                  className="flex flex-col justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4 text-left transition-colors hover:border-[var(--accent-teal)]"
                >
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                        {scene.id}
                      </span>
                      <div className="flex items-center gap-1.5 font-mono text-[11px]">
                        <span
                          className={`rounded-full px-2 py-0.5 font-medium ${
                            isHumorous
                              ? "bg-[var(--accent-teal-soft)] text-[var(--accent-teal)]"
                              : "bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
                          }`}
                        >
                          {isHumorous ? "humorous" : "non_humorous"}
                        </span>
                        {scene.pt && scene.pt !== "none" && (
                          <span className="rounded border border-[var(--border-hairline)] px-1.5 py-0.5 text-[var(--accent-amber)]">
                            {scene.pt}
                          </span>
                        )}
                        <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-1.5 py-0.5 text-[var(--text-secondary)]">
                          conf {typeof scene.c === "number" ? scene.c.toFixed(2) : "—"}
                        </span>
                      </div>
                    </div>

                    <p className="mt-2.5 text-sm text-[var(--text-primary)] line-clamp-2">
                      {asr.value ? (
                        <>“{asr.value}”</>
                      ) : (
                        <span className="italic text-[var(--text-muted)]">
                          [No ASR speech transcript]
                        </span>
                      )}
                    </p>

                    {ocr.value && (
                      <p className="mt-1.5 font-mono text-[11px] text-[var(--accent-amber)] line-clamp-1">
                        OCR: {ocr.value}
                      </p>
                    )}

                    {exp && (
                      <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)] line-clamp-2">
                        {exp}
                      </p>
                    )}
                  </div>

                  <div className="mt-3 flex items-center justify-between border-t border-[var(--border-hairline)] pt-2.5 font-mono text-[11px] text-[var(--text-muted)]">
                    <span>vid: {scene.vid}</span>
                    <span className="inline-flex items-center gap-1 text-[var(--accent-teal)]">
                      <Sparkles className="h-3 w-3" aria-hidden="true" />
                      Inspect CFMS &amp; Rationale
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}

        {/* Pagination */}
        {!loading && filteredScenes.length > 0 && (
          <div className="mt-6 flex flex-wrap items-center justify-between gap-4 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] px-4 py-3">
            <span className="font-mono text-xs text-[var(--text-secondary)]">
              Page <strong className="text-[var(--text-primary)]">{safePage}</strong> of{" "}
              <strong className="text-[var(--text-primary)]">
                {totalPages.toLocaleString("en-US")}
              </strong>{" "}
              ({PAGE_SIZE} scenes / page)
            </span>

            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] px-3 py-1.5 font-mono text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
                Prev
              </button>
              <button
                type="button"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="inline-flex items-center gap-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] px-3 py-1.5 font-mono text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)] disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
