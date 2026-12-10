"use client";

import { useState } from "react";
import { ArrowUp, GitBranch, Terminal } from "lucide-react";
import { BIBTEX_CITATION } from "@/data/researchData";

export function ReproducibilitySection() {
  const [copiedBib, setCopiedBib] = useState(false);

  const references = [
    {
      id: 1,
      citation: "Zhao et al. (2025)",
      title: "MMSD3.0: A Multi-Image Benchmark for Real-World Multimodal Sarcasm Detection",
      venue: "arXiv:2510.23299",
      url: "https://arxiv.org/pdf/2510.23299v2",
    },
    {
      id: 2,
      citation: "Chauhan et al. (2021)",
      title: "M2H2: A Multimodal Multiparty Hindi Dataset for Humor Recognition in Conversations",
      venue: "ICMI",
      url: "https://dl.acm.org/pdf/10.1145/3462244.3479959",
    },
    {
      id: 3,
      citation: "Qiu et al. (2023)",
      title: "Detecting Emotional Incongruity of Sarcasm by Commonsense Reasoning (EICR)",
      venue: "Findings of ACL",
      url: "https://aclanthology.org/2025.coling-main.608.pdf",
    },
    {
      id: 4,
      citation: "Li et al. (2024)",
      title: "CFMS: Towards Explainable and Fine-Grained Multimodal Sarcasm Detection Benchmark",
      venue: "Scientific Reports",
      url: "https://arxiv.org/pdf/2604.16372",
    },
    {
      id: 5,
      citation: "Liu et al. (2021)",
      title: "Swin Transformer + Frequency-Domain Shortcut Debiasing (FreqDebias)",
      venue: "ICCV",
      url: "https://openaccess.thecvf.com/content/CVPR2025/papers/Kashiani_FreqDebias_Towards_Generalizable_Deepfake_Detection_via_Consistency-Driven_Frequency_Debiasing_CVPR_2025_paper.pdf",
    },
    {
      id: 6,
      citation: "Gal & Ghahramani (2016)",
      title: "K-StyleLoRA + Output-Layer Monte Carlo Dropout Uncertainty Calibration",
      venue: "ICML",
      url: "https://openaccess.thecvf.com/content/ICCV2025W/WCCA/papers/Lee_K-StyleLoRA_Information-Guided_Image_Generation_via_Selective_Feature_Learning_ICCVW_2025_paper.pdf",
    },
  ];

  const copyText = async (text: string, setter: (v: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setter(true);
      setTimeout(() => setter(false), 2000);
    } catch {
      // Clipboard API unavailable
    }
  };

  return (
    <section id="reproducibility" className="bg-[var(--bg-page)] py-16 sm:py-20">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-12 lg:grid-cols-2">
          {/* Notable References */}
          <div>
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Section 05 · Notable References
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
              Foundational Research
            </h2>
            <div className="mt-8 space-y-6">
              {references.map((ref) => (
                <div key={ref.id} className="group">
                  <a
                    href={ref.url}
                    target="_blank"
                    rel="noreferrer"
                    className="flex items-baseline gap-3 group-hover:opacity-80 transition-opacity"
                  >
                    <span className="text-[10px] font-mono font-bold text-[var(--accent-teal)]">0{ref.id}</span>
                    <h3 className="text-sm font-bold text-[var(--text-primary)] group-hover:text-[var(--accent-teal)] transition-colors inline-flex items-center gap-1.5">
                      {ref.citation}
                      <ArrowUp className="h-3 w-3 rotate-45 opacity-0 group-hover:opacity-100 transition-all" />
                    </h3>
                  </a>
                  <p className="ml-7 mt-1 text-xs text-[var(--text-secondary)] italic">
                    {ref.title}
                  </p>
                  <p className="ml-7 mt-0.5 text-[10px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                    {ref.venue}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Open-Source Codebase & Artifacts */}
          <div className="flex flex-col">
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Open-Source Codebase & Artifacts
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
              Reproducibility Suite
            </h2>

            <div className="mt-8 flex flex-col h-full">
              <div className="relative flex-grow rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-6">
                <div className="flex items-center gap-4 mb-6">
                  <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-[var(--accent-teal-soft)] text-[var(--accent-teal)] border border-[var(--accent-teal)]/20">
                    <Terminal className="h-6 w-6" />
                  </div>
                  <div>
                    <h3 className="text-base font-bold text-[var(--text-primary)]">adnan36609/MMHD</h3>
                    <p className="text-xs text-[var(--text-secondary)]">Complete 12-Stage Pipeline & 7,289 Scene Corpus</p>
                  </div>
                </div>

                <div className="space-y-4">
                  <div className="p-4 rounded-md bg-[var(--bg-subtle)]/50 border border-[var(--border-hairline)]">
                    <div className="text-[10px] font-mono font-bold text-[var(--text-muted)] uppercase tracking-widest mb-2">Corpus Stats</div>
                    <div className="grid grid-cols-2 gap-4">
                      <div>
                        <div className="text-lg font-mono font-bold">7,289</div>
                        <div className="text-[10px] text-[var(--text-muted)]">Validated Scenes</div>
                      </div>
                      <div>
                        <div className="text-lg font-mono font-bold">5,125</div>
                        <div className="text-[10px] text-[var(--text-muted)]">KB Entries</div>
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-col gap-2">
                    <div className="text-[10px] font-mono font-bold text-[var(--text-muted)] uppercase tracking-widest">Dataset Artifacts</div>
                    <ul className="text-xs text-[var(--text-secondary)] space-y-1.5 list-inside list-disc">
                      <li>Synchronized Multi-Modal Feature Matrices</li>
                      <li>Pragmatic JSON Reasoning Ground-Truth</li>
                      <li>Zero-Leakage GroupKFold(video_id) Splits</li>
                    </ul>
                  </div>
                </div>

                <a
                  href="https://github.com/adnan36609/MMHD"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-8 flex items-center justify-center gap-2 w-full py-3 rounded-lg bg-[var(--text-primary)] text-[var(--bg-page)] text-sm font-bold transition-all hover:opacity-90 group"
                >
                  <GitBranch className="h-4 w-4" />
                  Clone Repository
                  <ArrowUp className="h-4 w-4 rotate-45 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                </a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
