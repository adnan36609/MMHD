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

  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1">
        <HeroSection metrics={metrics} />
        <ArchitectureSection onZoomDiagram={() => setSelectedFigure(FIGURES[0])} />
        <AblationAndFiguresSection ood={ood} onSelectFigure={setSelectedFigure} />
        <CorpusExplorerSection onSelectScene={setSelectedScene} />
        <ReproducibilitySection />
      </main>
      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-card)] py-6">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 font-mono text-xs text-[var(--text-muted)] sm:flex-row sm:px-6 lg:px-8">
          <span>MMHD v1.1 · 7,289 Scenes · GroupKFold(video_id)</span>
          <span>Editorial Research Showcase · Next.js App Router</span>
        </div>
      </footer>

      <FigureModal figure={selectedFigure} onClose={() => setSelectedFigure(null)} />
      <SceneDetailDialog scene={selectedScene} onClose={() => setSelectedScene(null)} />
    </div>
  );
}
