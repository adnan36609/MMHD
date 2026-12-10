"use client";

import { useState } from "react";
import { AblationAndFiguresSection } from "@/components/AblationAndFiguresSection";
import { ArchitectureSection } from "@/components/ArchitectureSection";
import { CorpusExplorerSection } from "@/components/CorpusExplorerSection";
import { FigureModal } from "@/components/FigureModal";
import { HeroSection } from "@/components/HeroSection";
import { Navbar } from "@/components/Navbar";
import { ReproducibilitySection } from "@/components/ReproducibilitySection";
import { SceneDetailDialog } from "@/components/SceneDetailDialog";
import { FIGURES } from "@/data/researchData";
import type { FigureItem, OodAudit, RawSceneRecord, ShowcaseMetrics } from "@/types/mmhd";

interface ShowcaseClientProps {
  metrics: ShowcaseMetrics;
  ood: OodAudit;
}

export function ShowcaseClient({ metrics, ood }: ShowcaseClientProps) {
  const [selectedFigure, setSelectedFigure] = useState<FigureItem | null>(null);
  const [selectedScene, setSelectedScene] = useState<RawSceneRecord | null>(null);

  const archFigure: FigureItem = {
    id: "arch-diagram",
    src: "/figures/mmhd_12stage_architecture.png",
    title: "System Architecture",
    tag: "Architecture",
    caption:
      "Five synchronized streams (ASR, 2 keyframes, 16 kHz audio, EasyOCR, emoji) flow through cross-image deltas, 3-turn memory graphs, Cultural RAG, and MLLM pragmatic JSON.",
  };

  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1">
        <HeroSection />
        <ArchitectureSection onZoomDiagram={() => setSelectedFigure(archFigure)} />
        <AblationAndFiguresSection ood={ood} onSelectFigure={setSelectedFigure} />
        <CorpusExplorerSection onSelectScene={setSelectedScene} />
        <ReproducibilitySection />
      </main>
      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-card)] py-6">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 font-mono text-xs text-[var(--text-muted)] sm:flex-row sm:px-6 lg:px-8">
          <span>MMHD · 7,289 Scenes · GroupKFold(video_id)</span>
          <span>Editorial Research Showcase · Next.js App Router</span>
        </div>
      </footer>

      <FigureModal figure={selectedFigure} onClose={() => setSelectedFigure(null)} />
      <SceneDetailDialog scene={selectedScene} onClose={() => setSelectedScene(null)} />
    </div>
  );
}
