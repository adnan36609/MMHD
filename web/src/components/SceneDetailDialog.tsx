"use client";

import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { cleanTextField, parseStreamField } from "@/lib/parseScene";
import type { RawSceneRecord } from "@/types/mmhd";

interface SceneDetailDialogProps {
  scene: RawSceneRecord | null;
  onClose: () => void;
}

export function SceneDetailDialog({ scene, onClose }: SceneDetailDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (scene && !dialog.open) {
      dialog.showModal();
    } else if (!scene && dialog.open) {
      dialog.close();
    }
  }, [scene]);

  // Fallback for browsers without <dialog closedby="any">
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;

    let pressedOutside = false;
    const outside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = outside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && outside(e)) dialog.close();
    };
    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, []);

  const asr = scene ? parseStreamField(scene.t) : null;
  const ocr = scene ? parseStreamField(scene.ocr) : null;
  const exp = scene ? cleanTextField(scene.exp) : "";
  const cf = scene ? cleanTextField(scene.cf) : "";

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-labelledby="scene-dialog-title"
      onClose={onClose}
      className="m-auto w-[min(94vw,46rem)] max-h-[88vh] overflow-y-auto rounded-xl p-0 shadow-2xl"
    >
      {scene && (
        <div className="flex flex-col">
          <div className="sticky top-0 z-10 flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-card)] px-5 py-4">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--accent-teal)]">
                Scene Bundle · Video {scene.vid}
              </span>
              <h1
                id="scene-dialog-title"
                className="mt-0.5 font-mono text-base font-semibold text-[var(--text-primary)]"
              >
                {scene.id}
              </h1>
            </div>
            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              aria-label="Close scene inspector"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          <div className="space-y-4 p-5 text-sm">
            {/* Badges */}
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <span
                className={`rounded-full px-2.5 py-0.5 font-medium ${
                  scene.p === "humorous"
                    ? "bg-[var(--accent-teal-soft)] text-[var(--accent-teal)]"
                    : "bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
                }`}
              >
                Prediction: {scene.p}
              </span>
              <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-2.5 py-0.5 text-[var(--accent-amber)]">
                Pragmatic Type: {scene.pt || "none"}
              </span>
              <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-page)] px-2.5 py-0.5 text-[var(--text-primary)]">
                Confidence: {typeof scene.c === "number" ? scene.c.toFixed(2) : "—"}
              </span>
            </div>

            {/* ASR Transcript */}
            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Faster-Whisper ASR Transcript
              </div>
              <p className="mt-1.5 leading-relaxed text-[var(--text-primary)]">
                {asr?.value ? (
                  `“${asr.value}”`
                ) : (
                  <span className="italic text-[var(--text-muted)]">
                    No speech transcript extracted (status: {asr?.status}).
                  </span>
                )}
              </p>
            </div>

            {/* OCR Overlay */}
            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                EasyOCR Screen Overlay
              </div>
              <p className="mt-1.5 font-mono text-xs leading-relaxed text-[var(--text-primary)]">
                {ocr?.value ? (
                  ocr.value
                ) : (
                  <span className="italic text-[var(--text-muted)]">
                    No on-screen text detected (status: {ocr?.status}).
                  </span>
                )}
              </p>
            </div>

            {/* Stage-7 Cultural RAG Context */}
            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-teal)]">
                Stage-7 Cultural RAG Pipeline Context
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                During Stage 8 inference, this scene&apos;s concatenated ASR + OCR query is matched
                against the 93-entry Indian/Hinglish Cultural KB (72.53% corpus coverage, 5,287
                hits) before generating the structured pragmatic JSON below.
              </p>
            </div>

            {/* MLLM Pragmatic Rationale */}
            <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-page)] p-4">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                MLLM Pragmatic Rationale (Stage 11)
              </div>
              <p className="mt-1.5 leading-relaxed text-[var(--text-primary)]">
                {exp || (
                  <span className="italic text-[var(--text-muted)]">
                    No rationale recorded for this scene.
                  </span>
                )}
              </p>
            </div>

            {/* CFMS Counterfactual Edit */}
            <div className="rounded-lg border border-[var(--accent-amber)]/40 bg-[var(--accent-amber-soft)] p-4">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-amber)]">
                CFMS Counterfactual Edit
              </div>
              <p className="mt-1.5 leading-relaxed text-[var(--text-primary)]">
                {cf || (
                  <span className="italic text-[var(--text-muted)]">
                    No counterfactual edit recorded for this scene.
                  </span>
                )}
              </p>
            </div>
          </div>
        </div>
      )}
    </dialog>
  );
}
