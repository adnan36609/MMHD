"use client";

import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import type { FigureItem } from "@/types/mmhd";

interface FigureModalProps {
  figure: FigureItem | null;
  onClose: () => void;
}

export function FigureModal({ figure, onClose }: FigureModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (figure && !dialog.open) {
      dialog.showModal();
    } else if (!figure && dialog.open) {
      dialog.close();
    }
  }, [figure]);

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

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, string>)}
      aria-labelledby="figure-modal-title"
      onClose={onClose}
      className="m-auto w-[min(95vw,68rem)] max-h-[92vh] overflow-y-auto rounded-xl p-0 shadow-2xl"
    >
      {figure && (
        <div className="flex flex-col">
          <div className="flex items-center justify-between border-b border-[var(--border-hairline)] bg-[var(--bg-card)] px-5 py-3.5">
            <div>
              <span className="font-mono text-[11px] uppercase tracking-wider text-[var(--accent-teal)]">
                {figure.tag} · 300 DPI Figure
              </span>
              <h1
                id="figure-modal-title"
                className="text-base font-semibold text-[var(--text-primary)]"
              >
                {figure.title}
              </h1>
            </div>
            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              aria-label="Close figure zoom"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-page)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <div className="bg-white p-4">
            <img
              src={figure.src}
              alt={figure.title}
              className="mx-auto max-h-[70vh] w-auto object-contain"
            />
          </div>
          <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-card)] px-5 py-3 text-xs leading-relaxed text-[var(--text-secondary)]">
            {figure.caption}
          </div>
        </div>
      )}
    </dialog>
  );
}
