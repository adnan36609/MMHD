"use client";

import { useState } from "react";
import { Check, Copy, FileCheck2, GitBranch, Terminal } from "lucide-react";
import { BIBTEX_CITATION } from "@/data/researchData";

export function ReproducibilitySection() {
  const [copiedBib, setCopiedBib] = useState(false);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const verifyCommands = `git clone https://github.com/your-org/MMHD.git
cd MMHD
pytest tests/test_v11_reproducibility.py -v`;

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
        <div>
          <p className="font-mono text-xs font-medium uppercase tracking-wider text-[var(--accent-teal)]">
            Section 05 · Reproducibility &amp; Citation
          </p>
          <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[var(--text-primary)] sm:text-3xl">
            Verify Leakage-Free Splits &amp; Cite MMHD
          </h2>
        </div>

        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Verification Suite */}
          <div className="flex flex-col justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5">
            <div>
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-2 font-mono text-xs font-semibold text-[var(--text-primary)]">
                  <Terminal className="h-4 w-4 text-[var(--accent-teal)]" aria-hidden="true" />
                  Reproducibility Verification Suite
                </span>
                <button
                  type="button"
                  onClick={() => copyText(verifyCommands, setCopiedCmd)}
                  className="inline-flex items-center gap-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-2.5 py-1 font-mono text-xs text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)]"
                >
                  {copiedCmd ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-[var(--accent-teal)]" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      Copy
                    </>
                  )}
                </button>
              </div>
              <pre className="mt-4 overflow-x-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4 font-mono text-xs leading-relaxed text-[var(--text-primary)]">
                <code>{verifyCommands}</code>
              </pre>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-4 border-t border-[var(--border-hairline)] pt-4 text-xs text-[var(--text-secondary)]">
              <span className="inline-flex items-center gap-1.5 font-mono">
                <FileCheck2 className="h-3.5 w-3.5 text-[var(--accent-teal)]" aria-hidden="true" />
                tests/test_v11_reproducibility.py
              </span>
              <span className="inline-flex items-center gap-1.5 font-mono">
                <GitBranch className="h-3.5 w-3.5 text-[var(--accent-amber)]" aria-hidden="true" />
                Zero-leakage GroupKFold(video_id)
              </span>
            </div>
          </div>

          {/* BibTeX Citation */}
          <div className="flex flex-col justify-between rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-card)] p-5">
            <div>
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                  BibTeX Citation
                </span>
                <button
                  type="button"
                  onClick={() => copyText(BIBTEX_CITATION, setCopiedBib)}
                  className="inline-flex items-center gap-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-2.5 py-1 font-mono text-xs text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)]"
                >
                  {copiedBib ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-[var(--accent-teal)]" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                      Copy BibTeX
                    </>
                  )}
                </button>
              </div>
              <pre className="mt-4 overflow-x-auto rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4 font-mono text-xs leading-relaxed text-[var(--text-primary)]">
                <code>{BIBTEX_CITATION}</code>
              </pre>
            </div>

            <p className="mt-4 border-t border-[var(--border-hairline)] pt-4 text-xs text-[var(--text-secondary)]">
              All metrics, ablation rows, and 7,289 scene predictions are served directly from{" "}
              <code className="font-mono text-[var(--text-primary)]">
                public/data/mmhd_showcase.json
              </code>
              .
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
