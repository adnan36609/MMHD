"use client";

import { useState } from "react";
import { ArrowUp, Check, Copy, Terminal } from "lucide-react";
import { BIBTEX_CITATION } from "@/data/researchData";

export function ReproducibilitySection() {
  const [copiedBib, setCopiedBib] = useState(false);

  const references = [
    {
      id: 1,
      citation: "Zhao et al. (2025)",
      title: "MMSD3.0: A Multi-Image Benchmark for Real-World Multimodal Sarcasm Detection",
      venue: "arXiv:2510.23299",
    },
    {
      id: 2,
      citation: "Chauhan et al. (2021)",
      title: "M2H2: A Multimodal Multiparty Hindi Dataset for Humor Recognition in Conversations",
      venue: "ICMI",
    },
    {
      id: 3,
      citation: "Qiu et al. (2023)",
      title: "Detecting Emotional Incongruity of Sarcasm by Commonsense Reasoning (EICR)",
      venue: "Findings of ACL",
    },
    {
      id: 4,
      citation: "Li et al. (2024)",
      title: "CFMS: Towards Explainable and Fine-Grained Multimodal Sarcasm Detection Benchmark",
      venue: "Scientific Reports",
    },
    {
      id: 5,
      citation: "Liu et al. (2021)",
      title: "Swin Transformer + Frequency-Domain Shortcut Debiasing (FreqDebias)",
      venue: "ICCV",
    },
    {
      id: 6,
      citation: "Gal & Ghahramani (2016)",
      title: "K-StyleLoRA + Output-Layer Monte Carlo Dropout Uncertainty Calibration",
      venue: "ICML",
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
                  <div className="flex items-baseline gap-3">
                    <span className="text-[10px] font-mono font-bold text-[var(--accent-teal)]">0{ref.id}</span>
                    <h3 className="text-sm font-bold text-[var(--text-primary)] group-hover:text-[var(--accent-teal)] transition-colors">
                      {ref.citation}
                    </h3>
                  </div>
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

          {/* BibTeX & Link */}
          <div className="flex flex-col">
            <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
              Citation & Codebase
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
              Cite MMHD
            </h2>

            <div className="mt-8 flex flex-col h-full">
              <div className="relative flex-grow rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5">
                <div className="flex items-center justify-between mb-4">
                  <span className="font-mono text-[10px] font-bold text-[var(--text-muted)] uppercase tracking-widest">
                    BibTeX Citation
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText(BIBTEX_CITATION, setCopiedBib)}
                    className="inline-flex items-center gap-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-2.5 py-1 font-mono text-[10px] text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)]"
                  >
                    {copiedBib ? (
                      <>
                        <Check className="h-3 w-3 text-[var(--accent-teal)]" aria-hidden="true" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" aria-hidden="true" />
                        Copy
                      </>
                    )}
                  </button>
                </div>
                <pre className="overflow-x-auto font-mono text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  <code>{BIBTEX_CITATION}</code>
                </pre>
              </div>

              <a
                href="https://github.com/adnan36609/MMHD"
                target="_blank"
                rel="noopener noreferrer"
                className="mt-4 flex items-center justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-4 transition-all hover:border-[var(--accent-teal)] group"
              >
                <div className="flex items-center gap-3">
                  <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[var(--bg-subtle)] text-[var(--text-primary)] group-hover:bg-[var(--accent-teal-soft)] group-hover:text-[var(--accent-teal)] transition-colors">
                    <Terminal className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="text-sm font-bold text-[var(--text-primary)]">adnan36609/MMHD</div>
                    <div className="text-[10px] text-[var(--text-muted)]">github.com/adnan36609/MMHD</div>
                  </div>
                </div>
                <ArrowUp className="h-4 w-4 rotate-45 text-[var(--text-muted)] group-hover:text-[var(--accent-teal)] transition-colors" />
              </a>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
