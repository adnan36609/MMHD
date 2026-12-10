"use client";

import { useEffect } from "react";
import { Moon, Sun, Terminal } from "lucide-react";

const NAV_LINKS = [
  { href: "#overview", label: "Overview" },
  { href: "#architecture", label: "12-Stage Pipeline" },
  { href: "#ablations", label: "Ablations & Figures" },
  { href: "#explorer", label: "Corpus Explorer" },
  { href: "#reproducibility", label: "Reproducibility" },
];

export function Navbar() {
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key !== "color-scheme") return;
      const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
      if (!meta) return;
      meta.content = e.newValue === "light" || e.newValue === "dark" ? e.newValue : "light dark";
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const handleToggleTheme = () => {
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (!meta) return;

    const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const currentRenderedDark =
      meta.content === "dark" || (meta.content === "light dark" && systemDark);
    const target = currentRenderedDark ? "light" : "dark";
    const systemScheme = systemDark ? "dark" : "light";

    try {
      if (target === systemScheme) {
        localStorage.removeItem("color-scheme");
        meta.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", target);
        meta.content = target;
      }
    } catch {
      meta.content = target;
    }
  };

  return (
    <header className="sticky top-0 z-40 border-b border-[var(--border-hairline)] bg-[var(--bg-page)]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <a
          href="#overview"
          className="flex items-center gap-2.5 text-sm font-semibold tracking-tight text-[var(--text-primary)]"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded border border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--accent-teal)]">
            <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
          </span>
          <span>MMHD</span>
          <span className="rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--text-secondary)]">
            v1.1
          </span>
        </a>

        <nav aria-label="Primary sections" className="hidden items-center gap-6 md:flex">
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="text-xs font-medium text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <a
            href="#explorer"
            className="hidden rounded-md border border-[var(--border-hairline)] bg-[var(--bg-card)] px-2.5 py-1.5 font-mono text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--accent-teal)] sm:inline-flex"
          >
            7,289 Scenes
          </a>
          <button
            type="button"
            onClick={handleToggleTheme}
            aria-label="Toggle color theme"
            title="Switch Light / Obsidian Dark theme"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-card)] text-[var(--text-secondary)] transition-colors hover:border-[var(--accent-teal)] hover:text-[var(--text-primary)]"
          >
            <span className="theme-icon-sun items-center justify-center">
              <Sun className="h-4 w-4" aria-hidden="true" />
              <span className="sr-only">Switch to light theme</span>
            </span>
            <span className="theme-icon-moon items-center justify-center">
              <Moon className="h-4 w-4" aria-hidden="true" />
              <span className="sr-only">Switch to dark theme</span>
            </span>
          </button>
        </div>
      </div>
    </header>
  );
}
