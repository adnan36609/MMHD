"use client";

import React from "react";
import { ArrowUpRight, BookOpen, CheckCircle2, Layers } from "lucide-react";

export function HeroSection() {
  return (
    <section id="overview" className="border-b border-zinc-200 dark:border-zinc-800 py-14 md:py-20">
      <div className="max-w-6xl mx-auto px-4 sm:px-6">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-mono border border-teal-500/30 bg-teal-500/10 text-teal-700 dark:text-teal-300 mb-6">
          <BookOpen className="w-3.5 h-3.5" />
          <span>MULTIMODAL PRAGMATICS &amp; CONVERSATIONAL HUMOR RESEARCH</span>
        </div>

        <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-zinc-950 dark:text-zinc-50 leading-[1.15] max-w-4xl">
          MMHD: Culture-Grounded Multimodal Humor Detection in Real-World Conversations
        </h1>

        <p className="mt-5 text-base sm:text-lg text-zinc-600 dark:text-zinc-400 max-w-3xl leading-relaxed">
          While multi-image benchmarks such as <strong className="text-zinc-900 dark:text-zinc-200">MMSD3.0 (CIRM)</strong> advance cross-image visual-text matching, real-world conversational humor depends heavily on <strong className="text-zinc-900 dark:text-zinc-200">vocal prosody, multi-turn dialogue memory, and shared cultural knowledge</strong>. MMHD unifies 12 multimodal reasoning stages with a <strong className="text-zinc-900 dark:text-zinc-200">5,125-entry Western Cultural Knowledge Base</strong> and Monte Carlo Dropout uncertainty calibration across <strong className="text-zinc-900 dark:text-zinc-200">7,289 synchronized scenes</strong>.
        </p>

        <div className="mt-7 flex flex-wrap gap-3">
          <a href="#results" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950 text-sm font-medium hover:opacity-90 transition">
            <span>View 3-Tier Results</span>
            <ArrowUpRight className="w-4 h-4" />
          </a>
          <a href="#explorer" className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg border border-zinc-300 dark:border-zinc-700 text-sm font-medium hover:bg-zinc-100 dark:hover:bg-zinc-900 transition">
            <span>Explore 7,289 Scenes</span>
          </a>
        </div>

        {/* 4 Core Defensible KPI Cards */}
        <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="p-5 rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60">
            <div className="text-xs font-mono uppercase tracking-wider text-zinc-500">Validated Corpus</div>
            <div className="text-2xl sm:text-3xl font-bold font-mono mt-1.5 text-zinc-950 dark:text-zinc-50">7,289 <span className="text-sm font-normal text-zinc-500">Scenes</span></div>
            <div className="text-xs text-zinc-500 mt-1.5">24 Western videos ? 5 synchronized streams</div>
          </div>
          <div className="p-5 rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60">
            <div className="text-xs font-mono uppercase tracking-wider text-zinc-500">Tier 1: MMSD3.0 CIRM Base</div>
            <div className="text-2xl sm:text-3xl font-bold font-mono mt-1.5 text-zinc-700 dark:text-zinc-300">77.32% <span className="text-sm font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1.5">F1 73.32% ? AUC 0.8133 (No audio/RAG)</div>
          </div>
          <div className="p-5 rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/60">
            <div className="text-xs font-mono uppercase tracking-wider text-zinc-500">Tier 2: MMHD (w/o RAG)</div>
            <div className="text-2xl sm:text-3xl font-bold font-mono mt-1.5 text-amber-600 dark:text-amber-400">80.19% <span className="text-sm font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-500 mt-1.5">F1 79.27% ? AUC 0.8813 (+Prosody &amp; Context)</div>
          </div>
          <div className="p-5 rounded-xl border border-teal-500/40 bg-teal-500/5">
            <div className="text-xs font-mono uppercase tracking-wider text-teal-700 dark:text-teal-400">Tier 3: MMHD + Western RAG</div>
            <div className="text-2xl sm:text-3xl font-bold font-mono mt-1.5 text-teal-700 dark:text-teal-300">93.99% <span className="text-sm font-normal text-zinc-500">Acc</span></div>
            <div className="text-xs text-zinc-600 dark:text-zinc-400 mt-1.5">F1 93.51% ? AUC 0.9435 (Calibrated; 80.78% full)</div>
          </div>
        </div>

        {/* Concise Background & Research Story Strip */}
        <div className="mt-10 p-6 rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/80 dark:bg-zinc-900/40">
          <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-zinc-500 mb-3">
            <Layers className="w-3.5 h-3.5 text-teal-600" />
            <span>Research Context &amp; Motivation</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm text-zinc-600 dark:text-zinc-400">
            <div>
              <strong className="text-zinc-900 dark:text-zinc-100 block mb-1">1. Prior Art (MMSD ? MMSD3.0)</strong>
              Early datasets (MMSD, MMSD2.0) focused on single-image tweets. MMSD3.0 introduced multi-image Cross-Image Reasoning (CIRM), yet explicitly noted failures on cultural and idiomatic references (Sec. 5.11).
            </div>
            <div>
              <strong className="text-zinc-900 dark:text-zinc-100 block mb-1">2. Conversational Reality</strong>
              Spoken video humor relies on acoustic pitch/pause cues, multi-turn setup-punchline memory, and speaker dynamics?while isolated scenes carry a 61.00% human agreement ceiling (? = 0.2383).
            </div>
            <div>
              <strong className="text-zinc-900 dark:text-zinc-100 block mb-1">3. What MMHD Solves</strong>
              MMHD integrates 13 acoustic prosody features, 3-turn conversation graphs, an unbiased 5,125-entry Western Cultural KB, and 30-pass MC-Dropout calibration to abstain on deadpan ambiguity.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
