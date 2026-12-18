#!/usr/bin/env python3
r"""
generate_paper_figures.py
Generates all 6 publication-grade, vector-crisp research figures (PDF + 300 DPI PNG)
for: "MMHD: Culture-Grounded Multimodal Humor Detection in Real-World Conversations".

Usage:
    Run inside the MMHD repository root (C:\Users\adnan\Desktop\MMHD) to automatically
    embed real video keyframes into Figure 6, OR run standalone anywhere (falls back cleanly
    to locked verified metrics embedded below).
"""

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ---------------------------------------------------------------------------
# Global Publication Typography & Colorblind-Safe Palette (IEEE / CVPR Grade)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C = {
    "navy":       "#1B365D",
    "navy_lt":    "#E8EEF5",
    "teal":       "#00798C",
    "teal_lt":    "#E3F4F6",
    "amber":      "#C97A00",
    "amber_lt":   "#FEF3DC",
    "crimson":    "#B83227",
    "crimson_lt": "#FCE8E6",
    "slate":      "#4A6FA5",
    "slate_lt":   "#ECF2FA",
    "green":      "#1E7E5A",
    "green_lt":   "#E5F6EE",
    "purple":     "#5B4B8A",
    "purple_lt":  "#F1EEF9",
    "gray_dk":    "#1E293B",
    "gray_md":    "#475569",
    "gray_lt":    "#94A3B8",
    "grid":       "#CBD5E1",
    "card":       "#F8FAFC",
}

OUT_DIR = Path("paper_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, stem):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  [OK] {pdf_p} & {png_p}")


def draw_box(ax, x, y, w, h, title="", body="", fc="white", ec="#1B365D",
             lw=1.1, title_color="#1B365D", body_color="#1E293B",
             title_fs=8.2, body_fs=7.0, radius=0.014, header_h=0.0,
             header_fc=None, align="center", pad_x=0.016, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    if header_h > 0 and header_fc:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f"round,pad=0.004,rounding_size={radius}",
            facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=zorder + 0.2
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title,
                ha="center", va="center", fontsize=title_fs, fontweight="bold",
                color="white", zorder=zorder + 0.5)
        if body:
            tx = x + w / 2 if align == "center" else x + pad_x
            ax.text(tx, y + (h - header_h) / 2, body,
                    ha=align, va="center", fontsize=body_fs,
                    color=body_color, linespacing=1.28, zorder=zorder + 0.5)
    else:
        if title and body:
            tx = x + w / 2 if align == "center" else x + pad_x
            ax.text(tx, y + h * 0.72, title,
                    ha=align, va="center", fontsize=title_fs, fontweight="bold",
                    color=title_color, zorder=zorder + 0.5)
            ax.text(tx, y + h * 0.32, body,
                    ha=align, va="center", fontsize=body_fs,
                    color=body_color, linespacing=1.24, zorder=zorder + 0.5)
        elif title:
            tx = x + w / 2 if align == "center" else x + pad_x
            ax.text(tx, y + h / 2, title,
                    ha=align, va="center", fontsize=title_fs, fontweight="bold",
                    color=title_color, linespacing=1.2, zorder=zorder + 0.5)
        elif body:
            tx = x + w / 2 if align == "center" else x + pad_x
            ax.text(tx, y + h / 2, body,
                    ha=align, va="center", fontsize=body_fs,
                    color=body_color, linespacing=1.25, zorder=zorder + 0.5)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.25, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)


def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color=C["grid"], alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


# ===========================================================================
# FIGURE 1: Problem Teaser & Subjectivity-Leakage Paradox
# ===========================================================================
def build_fig1():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.4, 5.1),
                                   gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.08})
    for ax in (axL, axR):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- Left Panel (a) ----
    draw_box(axL, 0.01, 0.02, 0.98, 0.96, fc=C["card"], ec=C["grid"], lw=1.0, radius=0.018, zorder=1)
    axL.text(0.50, 0.935, "(a) Cultural & Pragmatic Gap in Unscripted Video",
             ha="center", va="center", fontsize=9.8, fontweight="bold", color=C["navy"])

    draw_box(axL, 0.035, 0.64, 0.93, 0.25,
             title="Real Scene Input  (gYgveD5B-V0-Scene-035  |  Gold: Humorous)",
             body="3-Turn Setup [t-2]: \"You've abused me? ... I believe recently that was choked.\"\n"
                  "Current Turn: \"What do you think when I walk up and start choking you?\"\n"
                  "Prosody: RMS=0.096  |  Centroid=1,554 Hz  |  Silence=2.7%  |  Office Frames",
             fc="white", ec=C["slate"], lw=1.0, header_h=0.064, header_fc=C["navy"],
             title_fs=7.8, body_fs=6.85, align="left", pad_x=0.018, radius=0.014)

    draw_box(axL, 0.035, 0.34, 0.44, 0.24,
             title="Static Multi-Image (CIRM)",
             body="Sees: 2 Keyframes + Text/OCR only\n"
                  "Misses: Vocal timing, 3-turn setup,\n"
                  "and deadpan pragmatic contrast.\n"
                  "Pred: Non-Humorous (p = 0.00)",
             fc=C["crimson_lt"], ec=C["crimson"], lw=1.15, header_h=0.058, header_fc=C["crimson"],
             title_fs=7.7, body_fs=6.8, align="left", pad_x=0.016, radius=0.014)

    draw_box(axL, 0.525, 0.34, 0.44, 0.24,
             title="MMHD 12-Stage Framework",
             body="Fuses: 13 Prosody + 3-Turn Memory +\n"
                  "ViT Shift + Structured MLLM Cues.\n"
                  "Target: Absurd office interaction.\n"
                  "Pred: Humorous (p = 0.65) [Correct]",
             fc=C["green_lt"], ec=C["green"], lw=1.15, header_h=0.058, header_fc=C["green"],
             title_fs=7.7, body_fs=6.8, align="left", pad_x=0.016, radius=0.014)

    draw_arrow(axL, 0.29, 0.64, 0.255, 0.586, color=C["crimson"], lw=1.4)
    draw_arrow(axL, 0.71, 0.64, 0.745, 0.586, color=C["green"], lw=1.4)

    draw_box(axL, 0.035, 0.055, 0.93, 0.22,
             title="Grounded Counterfactual Rationale (Stage 11)",
             body="\"If Conan were conducting a serious review, the staffer would look nervous and\n"
                  "defensive rather than amused and relaxed — neutralizing the incongruity.\"\n"
                  "Finding: Acoustic prosody (-6.48% Acc ablated) drives non-visual humor.",
             fc=C["navy_lt"], ec=C["navy"], lw=1.0, title_fs=7.8, body_fs=6.8,
             align="left", pad_x=0.018, radius=0.014)
    draw_arrow(axL, 0.745, 0.34, 0.745, 0.281, color=C["navy"], lw=1.3)

    # ---- Right Panel (b) ----
    draw_box(axR, 0.01, 0.02, 0.98, 0.96, fc=C["card"], ec=C["grid"], lw=1.0, radius=0.018, zorder=1)
    axR.text(0.50, 0.935, "(b) Subjectivity–Leakage Paradox in Video Splits",
             ha="center", va="center", fontsize=9.8, fontweight="bold", color=C["navy"])

    draw_box(axR, 0.04, 0.59, 0.92, 0.29,
             title="Naive Random Scene Split  (Leaky Evaluation)",
             body="Train & Test share same speakers, voices & studios:\n"
                  "  [Vid A: S1, S3] -> Train   |   [Vid A: S2, S4] -> Test\n"
                  "Result: >85% inflated accuracy via voice/set shortcuts.\n"
                  "Failure: Collapses on unseen real-world creators.",
             fc=C["crimson_lt"], ec=C["crimson"], lw=1.15, header_h=0.064, header_fc=C["crimson"],
             title_fs=7.7, body_fs=6.85, align="left", pad_x=0.018, radius=0.014)

    draw_box(axR, 0.04, 0.26, 0.92, 0.275,
             title="Strict GroupKFold by video_id  (MMHD Protocol)",
             body="Whole videos held out (19–20 Train vs. 4–5 Test):\n"
                  "  Zero speaker timbre, studio backdrop, or episode overlap.\n"
                  "Human Overlap (N=100): 61.0% agreement (kappa=0.238)\n"
                  "MMHD Full: 65.4% (p=0.020) | Selective (25%): 75.0%.",
             fc=C["teal_lt"], ec=C["teal"], lw=1.15, header_h=0.064, header_fc=C["teal"],
             title_fs=7.7, body_fs=6.85, align="left", pad_x=0.018, radius=0.014)

    draw_arrow(axR, 0.50, 0.59, 0.50, 0.541, color=C["navy"], lw=1.4)

    draw_box(axR, 0.04, 0.055, 0.92, 0.155,
             title="Prior-Calibrated Zero-API Student Deployment",
             body="Closed-form Bayes prior correction recovers +13.5 pts Acc\n"
                  "on Gold (50.9% -> 64.4%) and achieves 0.708–0.727 AUC\n"
                  "on 6 completely unseen OOD creator channels.",
             fc=C["amber_lt"], ec=C["amber"], lw=1.05, title_fs=7.55, body_fs=6.7,
             align="left", pad_x=0.018, radius=0.014)
    draw_arrow(axR, 0.50, 0.26, 0.50, 0.216, color=C["amber"], lw=1.3)

    save_fig(fig, "fig1_problem_teaser")


# ===========================================================================
# FIGURE 2: Unified 12-Stage MMHD + Zero-API Distillation Architecture
# ===========================================================================
def build_fig2():
    fig, ax = plt.subplots(figsize=(13.4, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blocks = [
        (0.01,  0.05, 0.215, 0.88, "BLOCK A: STAGES 1–3\nMasked 5-Stream Inputs", C["slate_lt"], C["slate"]),
        (0.245, 0.05, 0.245, 0.88, "BLOCK B: STAGES 4–7\nCross-Modal & Cultural Context", C["teal_lt"], C["teal"]),
        (0.51,  0.39, 0.215, 0.54, "BLOCK C: STAGES 8–11\nStructured MLLM Reasoning", C["purple_lt"], C["purple"]),
        (0.745, 0.05, 0.245, 0.88, "BLOCK D: STAGE 12\nDual Deployment & Calibration", C["navy_lt"], C["navy"]),
    ]
    for x, y, w, h, lbl, fc, ec in blocks:
        draw_box(ax, x, y, w, h, fc=fc, ec=ec, lw=1.2, radius=0.016, zorder=1)
        ax.text(x + w / 2, y + h - 0.040, lbl, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=ec, linespacing=1.18, zorder=2)

    # ---- Block A ----
    mods = [
        ("Text (ASR)", "Faster-Whisper  |  77.8%", 0.72),
        ("Dual Keyframes", "ViT-B/16, Swin, DINOv2  |  84.5%", 0.59),
        ("Audio (16 kHz)", "13 Prosody Descriptors  |  86.3%", 0.46),
        ("Screen OCR", "EasyOCR Overlays  |  53.0%", 0.33),
        ("Emoji Cues", "Transcript Heuristic  |  3.7%", 0.20),
    ]
    for title, sub, y in mods:
        draw_box(ax, 0.024, y, 0.187, 0.105, title=title, body=sub,
                 fc="white", ec=C["slate"], lw=0.95, title_color=C["navy"],
                 title_fs=7.7, body_fs=6.7, radius=0.011, zorder=3)

    draw_box(ax, 0.024, 0.072, 0.187, 0.092,
             title="Stage 3: Explicit Masking",
             body="Missing streams masked;\nzero synthetic fabrication",
             fc=C["navy"], ec=C["navy"], title_color="white", body_color="#E2E8F0",
             title_fs=7.4, body_fs=6.55, radius=0.011, zorder=3)

    # ---- Block B ----
    b_stages = [
        ("Stage 4: Cross-Image & CIRM",
         "Frame shift ||v2-v1||, cos(v1,v2)\nDSBM Gated Bridge + SSM + RGF",
         0.68, C["teal"]),
        ("Stage 5: 3-Turn Sliding Memory",
         "Preceding window {x(i-3)..x(i-1)}\nwithin same video (setup context)",
         0.49, C["teal"]),
        ("Stage 6: Speaker–Listener Graph",
         "Directed turn graph G = (V, E)\nencoding speaker shifts & momentum",
         0.30, C["teal"]),
        ("Stage 7: Western Cultural RAG",
         "5,125-entry KB; Sublinear TF-IDF\nTop-3 cosine (87.3% non-empty hits)",
         0.095, C["amber"]),
    ]
    for title, body, y, ec in b_stages:
        draw_box(ax, 0.26, y, 0.215, 0.155, title=title, body=body,
                 fc="white", ec=ec, lw=1.05, title_color=ec,
                 title_fs=7.55, body_fs=6.6, radius=0.012, zorder=3)

    for y_m in (0.77, 0.64, 0.51, 0.38, 0.25):
        draw_arrow(ax, 0.214, y_m, 0.255, y_m, color=C["slate"], lw=1.0)

    # ---- Block C ----
    draw_box(ax, 0.524, 0.71, 0.187, 0.132,
             title="Stage 8: MLLM Bundle",
             body="Gemini 3.5 Flash-Lite (T=0.2)\nStrict JSON Schema + Backoff",
             fc="white", ec=C["purple"], lw=1.05, title_color=C["purple"],
             title_fs=7.6, body_fs=6.6, radius=0.012, zorder=3)

    draw_box(ax, 0.524, 0.555, 0.187, 0.125,
             title="Stages 9–10: Intent & Target",
             body="Pragmatic: humor / sarcasm /\nirony / none + Humor Target",
             fc="white", ec=C["purple"], lw=1.0, title_color=C["purple"],
             title_fs=7.5, body_fs=6.6, radius=0.012, zorder=3)

    draw_box(ax, 0.524, 0.41, 0.187, 0.118,
             title="Stage 11: CFMS Rationale",
             body="Grounded cues + Minimal\ncounterfactual edit + conf",
             fc="white", ec=C["purple"], lw=1.0, title_color=C["purple"],
             title_fs=7.5, body_fs=6.6, radius=0.012, zorder=3)

    draw_arrow(ax, 0.617, 0.71, 0.617, 0.684, color=C["purple"], lw=1.15)
    draw_arrow(ax, 0.617, 0.555, 0.617, 0.532, color=C["purple"], lw=1.15)

    for y_b in (0.76, 0.57, 0.38):
        draw_arrow(ax, 0.478, y_b, 0.520, 0.77 if y_b > 0.6 else (0.74 if y_b > 0.45 else 0.71),
                   color=C["teal"], lw=1.05)

    # Zero-API raw feature bus (clean white gap between Block C y=0.39 and Bus top y=0.295)
    draw_box(ax, 0.51, 0.065, 0.215, 0.23,
             title="Zero-API Raw Feature Bus",
             body="Bypasses MLLM at test time:\nText + OCR + 13 Prosody +\nWestern Cultural RAG only.\nTeacher distills onto N=7,289.",
             fc=C["green_lt"], ec=C["green"], lw=1.1, header_h=0.056, header_fc=C["green"],
             title_fs=7.4, body_fs=6.6, radius=0.012, zorder=3)
    draw_arrow(ax, 0.478, 0.175, 0.506, 0.175, color=C["green"], lw=1.35)
    draw_arrow(ax, 0.617, 0.388, 0.617, 0.300, color=C["purple"], lw=1.2, ls="--")
    ax.text(0.628, 0.345, "Teacher\ntargets", fontsize=6.6, fontweight="bold", color=C["purple"], va="center")

    # ---- Block D ----
    draw_box(ax, 0.76, 0.655, 0.215, 0.185,
             title="Path 1: Gold Meta-Stacker",
             body="RobustScaler + SVD(56) +\n0.40 LR + 0.35 ET + 0.25 GBDT\nGold (N=540): 65.4% Acc\n0.686–0.697 AUC (p=0.020)",
             fc="white", ec=C["navy"], lw=1.1, header_h=0.048, header_fc=C["navy"],
             title_fs=7.5, body_fs=6.6, radius=0.012, zorder=3)

    draw_box(ax, 0.76, 0.43, 0.215, 0.185,
             title="Class-Balanced Abstention",
             body="Margin |p-0.5| + 30-Pass\nMC-Dropout Uncertainty Gate\n25% Cov: 75.0% Acc | 70.3% F1\n(Zero majority-class collapse)",
             fc=C["teal_lt"], ec=C["teal"], lw=1.1, header_h=0.048, header_fc=C["teal"],
             title_fs=7.5, body_fs=6.6, radius=0.012, zorder=3)

    draw_box(ax, 0.76, 0.075, 0.215, 0.30,
             title="Path 2: Zero-API Student",
             body="0.35 LR + 0.35 ET + 0.30 GBDT\n+ Closed-Form Bayes Prior\n  Shift Correction (fold-only):\n  p_cal = (p*r1)/(p*r1+(1-p)*r0)\nCorpus (7,289): 73.3% / 0.773\nGold Recov: 50.9% -> 64.4%\n6-Ch OOD Gold: 0.708 AUC",
             fc=C["amber_lt"], ec=C["amber"], lw=1.15, header_h=0.052, header_fc=C["amber"],
             title_fs=7.5, body_fs=6.5, radius=0.012, zorder=3)

    draw_arrow(ax, 0.713, 0.77, 0.757, 0.76, color=C["navy"], lw=1.3)
    draw_arrow(ax, 0.713, 0.46, 0.757, 0.70, color=C["purple"], lw=1.1, rad=-0.12)
    draw_arrow(ax, 0.867, 0.653, 0.867, 0.620, color=C["teal"], lw=1.35)
    draw_arrow(ax, 0.728, 0.18, 0.757, 0.18, color=C["green"], lw=1.45)

    ax.text(0.50, 0.968, "Unified 12-Stage MMHD Architecture & Zero-API Prior-Calibrated Student Distillation Pipeline",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C["navy"])

    save_fig(fig, "fig2_mmhd_architecture")


# ===========================================================================
# FIGURE 3: Five-Stream Corpus Pipeline, Modality Coverage & Zero-Leakage Splits
# ===========================================================================
def build_fig3():
    fig = plt.figure(figsize=(12.8, 4.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.05], wspace=0.22)

    ax1 = fig.add_subplot(gs[0, 0])
    labels = [
        "16 kHz Audio\n(13 Prosody)",
        "Dual Keyframes\n(ViT / Swin / DINO)",
        "Speech Transcript\n(Faster-Whisper)",
        "Western Cultural KB\n(Clean TF-IDF Hits)",
        "Screen Overlay\n(EasyOCR)",
        "Transcript Emoji\n(Heuristic)",
    ][::-1]
    pcts = [86.3, 84.5, 77.8, 72.6, 53.0, 3.7][::-1]
    counts = [6290, 6159, 5674, 5292, 3865, 273][::-1]
    colors = [C["teal"], C["navy"], C["slate"], C["amber"], "#64748B", C["crimson"]][::-1]

    y = np.arange(len(labels))
    bars = ax1.barh(y, pcts, height=0.60, color=colors, edgecolor="none", alpha=0.92, zorder=3)
    clean_axes(ax1, grid_axis="x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0, color=C["gray_dk"])
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Coverage Across N = 7,289 Validated Scenes (%)")
    ax1.set_title("(a) Five-Stream Corpus & Clean Cultural KB Coverage", loc="left", color=C["navy"], pad=10)

    for b, p, cnt in zip(bars, pcts, counts):
        ax1.text(p + 1.5, b.get_y() + b.get_height() / 2,
                 f"{p:.1f}%  ({cnt:,})", va="center", ha="left",
                 fontsize=7.8, fontweight="bold", color=C["gray_dk"])

    ax1.text(0.0, -0.22,
             "Accounting: 24 YouTube videos -> 7,368 PySceneDetect candidates -> -79 exact-repeat rejections -> 7,289 validated scenes (0 overlaps).",
             transform=ax1.transAxes, fontsize=7.2, color=C["gray_md"], style="italic")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(b) Zero-Leakage Video-Grouped Evaluation Protocols", loc="left", color=C["navy"], pad=10)

    draw_box(ax2, 0.01, 0.71, 0.98, 0.27,
             title="Human Gold Benchmark (N = 540 across 24 Videos)",
             body="240 Pilot + 300 Label-Blind  |  211 Humorous (39.1%), 329 Non-Humorous\n"
                  "Double-Annotated (N=100): 61.0% Agreement, Cohen's kappa = 0.2383\n"
                  "39 disagreements adjudicated; annotators blinded to video metadata.",
             fc=C["navy_lt"], ec=C["navy"], lw=1.05, header_h=0.068, header_fc=C["navy"],
             title_fs=7.7, body_fs=6.65, align="left", pad_x=0.018, radius=0.014)

    ax2.text(0.01, 0.65, "Protocol 1: 5-Fold GroupKFold by video_id (Zero Speaker/Studio Leakage)",
             fontsize=7.6, fontweight="bold", color=C["teal"])
    for fold in range(5):
        fy = 0.57 - fold * 0.052
        ax2.text(0.02, fy + 0.018, f"Fold {fold+1}", fontsize=6.9, fontweight="bold", color=C["gray_md"], va="center")
        for blk in range(5):
            bx = 0.135 + blk * 0.17
            is_test = (blk == fold)
            fc_b = C["amber"] if is_test else C["teal"]
            rect = FancyBboxPatch((bx, fy), 0.156, 0.038,
                                  boxstyle="round,pad=0.002,rounding_size=0.006",
                                  facecolor=fc_b, edgecolor="white", linewidth=0.7,
                                  alpha=0.92 if is_test else 0.74)
            ax2.add_patch(rect)
            if fold == 0:
                ax2.text(bx + 0.078, fy + 0.019, "Unseen Test" if is_test else "Train",
                         ha="center", va="center", fontsize=6.4, fontweight="bold", color="white")

    ax2.text(0.01, 0.28, "Protocol 2: Strict 6-Channel Out-of-Distribution (OOD) Holdout",
             fontsize=7.6, fontweight="bold", color=C["purple"])
    r_tr = FancyBboxPatch((0.02, 0.17), 0.66, 0.08,
                          boxstyle="round,pad=0.003,rounding_size=0.01",
                          facecolor=C["slate_lt"], edgecolor=C["slate"], linewidth=1.0)
    r_te = FancyBboxPatch((0.70, 0.17), 0.28, 0.08,
                          boxstyle="round,pad=0.003,rounding_size=0.01",
                          facecolor=C["purple_lt"], edgecolor=C["purple"], linewidth=1.15)
    ax2.add_patch(r_tr); ax2.add_patch(r_te)
    ax2.text(0.35, 0.21, "18 Training Channels (5,873 Scenes)", ha="center", va="center",
             fontsize=7.3, fontweight="bold", color=C["navy"])
    ax2.text(0.84, 0.21, "6 Unseen Channels\n1,416 (136 Gold)", ha="center", va="center",
             fontsize=6.8, fontweight="bold", color=C["purple"])

    ax2.text(0.01, 0.068,
             "Statistical Rigor: 2,000-replicate paired video-cluster bootstrap CIs, exact paired McNemar\n"
             "tests, Wilson 95% intervals, and Holm-Bonferroni family-wise correction (alpha = 0.05).",
             fontsize=6.9, color=C["gray_md"], va="center", linespacing=1.25)

    save_fig(fig, "fig3_corpus_and_protocol")


# ===========================================================================
# FIGURE 4: Unified 2x2 Quantitative & Prior-Shift Discovery Dashboard
# ===========================================================================
def build_fig4():
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.44)

    # ---- Panel (a): Master N=540 Zero-Leakage Human Gold Benchmark ----
    ax = axes[0, 0]
    models = [
        "Neural\nCIRM",
        "Text +\nOCR",
        "Raw\nMLLM",
        "ViT+Text\n(Linear)",
        "Audio\nProsody",
        "Raw MM\n(No MLLM)",
        "MMHD\n(w/o RAG)",
        "Full MMHD\n(+5.1k RAG)",
    ]
    acc = [44.07, 58.89, 59.63, 59.63, 62.04, 65.93, 65.37, 65.37]
    f1  = [43.82, 58.14, 50.30, 59.16, 61.58, 61.98, 62.43, 62.43]
    auc = [45.52, 61.09, 56.01, 63.11, 68.76, 67.64, 69.65, 68.62]
    acc_lo = [44.07 - 38.67, 58.89 - 54.48, 59.63 - 53.58, 59.63 - 55.43,
              62.04 - 58.09, 65.93 - 61.40, 65.37 - 61.72, 65.37 - 62.38]
    acc_hi = [49.18 - 44.07, 63.12 - 58.89, 65.69 - 59.63, 63.60 - 59.63,
              65.87 - 62.04, 69.85 - 65.93, 68.81 - 65.37, 68.32 - 65.37]

    x = np.arange(len(models))
    w = 0.26
    ax.bar(x - w, acc, w, label="Accuracy (%) [95% CI]", color=C["navy"], zorder=3,
           yerr=[acc_lo, acc_hi], error_kw={"elinewidth": 0.9, "capsize": 2.2, "ecolor": "#0F172A"})
    ax.bar(x,     f1,  w, label="Macro F1 (%)", color=C["teal"], zorder=3)
    ax.bar(x + w, auc, w, label="ROC-AUC (x100)", color=C["amber"], zorder=3)

    ax.axhline(61.0, color=C["crimson"], ls="--", lw=1.1, zorder=4, label="Human Agreement (61.0%)")
    clean_axes(ax, "y")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.5)
    ax.set_ylim(34, 80)
    ax.set_ylabel("Score (%) / AUC x 100")
    ax.set_title("(a) Zero-Leakage Human Gold Benchmark (N = 540, t = 0.50)", loc="left", color=C["navy"])
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor=C["grid"], fontsize=7.2)

    ax.text(5 - w, 70.6, "65.9*", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C["navy"])
    ax.text(6 + w, 70.6, "69.7",  ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C["amber"])
    ax.text(7 - w, 69.2, "65.4*", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C["navy"])

    # ---- Panel (b): Controlled Component Ablations (Delta from Full MMHD) ----
    ax = axes[0, 1]
    # Ordered bottom (y=0) to top (y=3)
    ab_labels = [
        "Remove Western Cultural RAG\n(5,125-Entry TF-IDF)",
        "Remove ViT Cross-Image\n(Dual-Frame Shift)",
        "Remove MLLM Reasoning\n(Stages 8–11)",
        "Remove Acoustic Prosody\n(13 Descriptors, p=0.0003)",
    ]
    d_acc = [ 0.00,  0.00, -0.56, -6.48]
    d_f1  = [ 0.00, +0.09, -2.01, -7.50]
    d_auc = [+1.03, -0.84, -0.27, -6.52]

    y = np.arange(len(ab_labels))
    h = 0.25
    ax.barh(y + h, d_acc, h, label="Delta Acc (pts)", color=C["navy"], zorder=3)
    ax.barh(y,     d_f1,  h, label="Delta Macro F1 (pts)", color=C["teal"], zorder=3)
    ax.barh(y - h, d_auc, h, label="Delta AUC (x100)", color=C["amber"], zorder=3)
    ax.axvline(0, color=C["gray_dk"], lw=1.0, zorder=4)
    clean_axes(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels(ab_labels, fontsize=7.7)
    ax.set_xlim(-9.6, 3.6)
    ax.set_xlabel("Change Relative to Full MMHD (65.37% Acc / 62.43% F1 / 0.6862 AUC)")
    ax.set_title("(b) Controlled Component Ablations on Human Gold (N = 540)", loc="left", color=C["navy"])
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor=C["grid"], fontsize=7.4)

    # Exact aligned value callouts: top bar y=3 (Acoustic Prosody) & bottom bar y=0 (Cultural RAG)
    ax.text(-6.68, 3 + h, "-6.48", ha="right", va="center", fontsize=7.2, fontweight="bold", color=C["navy"])
    ax.text(-7.70, 3,     "-7.50", ha="right", va="center", fontsize=7.2, fontweight="bold", color=C["teal"])
    ax.text(-6.72, 3 - h, "-6.52", ha="right", va="center", fontsize=7.2, fontweight="bold", color=C["amber"])
    ax.text(1.20,  0 - h, "+1.03\n(TF-IDF\npolysemy)", ha="left", va="center", fontsize=6.9, color=C["amber"], fontweight="bold")
    ax.text(-2.22, 2,     "-2.01", ha="right", va="center", fontsize=7.1, fontweight="bold", color=C["teal"])

    # ---- Panel (c): Prior-Shift Calibration & 6-Channel OOD Generalization ----
    ax = axes[1, 0]
    cats = [
        "Student Gold\n(Uncalibrated)",
        "Student Gold\n(+Bayes Prior)",
        "OOD Gold (136)\nText + OCR",
        "OOD Gold (136)\nRaw MM + RAG",
        "OOD Gold (136)\nAudio Prosody",
    ]
    c_acc = [50.93, 64.44, 61.03, 68.38, 73.53]
    c_auc = [69.75, 68.03, 63.09, 70.77, 72.65]
    x = np.arange(len(cats))
    w = 0.34
    ax.bar(x - w/2, c_acc, w, label="Accuracy (%)", color=C["navy"], zorder=3)
    ax.bar(x + w/2, c_auc, w, label="ROC-AUC (x100)", color=C["teal"], zorder=3)
    ax.axhline(61.0, color=C["crimson"], ls="--", lw=1.0, zorder=4)
    ax.axvline(1.5, color=C["gray_lt"], ls=":", lw=1.1, zorder=2)

    for i, (va, vu) in enumerate(zip(c_acc, c_auc)):
        ax.text(i - w/2, va + 0.9, f"{va:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C["navy"])
        ax.text(i + w/2, vu + 0.9, f"{vu:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C["teal"])

    ax.annotate("+13.5 pts\nBayes Prior", xy=(1 - w/2, 66.8), xytext=(0.40, 77.2),
                ha="center", fontsize=7.3, fontweight="bold", color=C["amber"],
                arrowprops=dict(arrowstyle="->", color=C["amber"], lw=1.25))
    ax.text(3.0, 80.5, "6 Unseen OOD Channels (N = 136 Gold)", ha="center", fontsize=7.6,
            fontweight="bold", color=C["purple"],
            bbox=dict(boxstyle="round,pad=0.22", fc=C["purple_lt"], ec=C["purple"], lw=0.85))

    clean_axes(ax, "y")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylim(42, 85)
    ax.set_ylabel("Accuracy (%) / ROC-AUC x 100")
    ax.set_title("(c) Zero-API Student Prior Shift & 6-Channel OOD Transfer", loc="left", color=C["navy"])
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=C["grid"], fontsize=7.4)

    # ---- Panel (d): Pre-Registered Holm-Bonferroni Vision Ablation (N=391) ----
    ax = axes[1, 1]
    v_names = ["Handcrafted\nVisual Base", "ViT-base\n(Mean)", "SigLIP-base\n(Mean)", "DINOv2-small\n(Mean)"]
    v_f1  = [49.78, 50.98, 51.69, 57.10]
    v_auc = [45.65, 50.20, 50.03, 58.05]
    x = np.arange(len(v_names))
    w = 0.34
    ax.bar(x - w/2, v_f1,  w, label="Macro F1 (%)", color=C["slate"], zorder=3)
    ax.bar(x + w/2, v_auc, w, label="ROC-AUC (x100)", color=C["purple"], zorder=3)

    for i, (vf, vu) in enumerate(zip(v_f1, v_auc)):
        ax.text(i - w/2, vf + 0.8, f"{vf:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C["slate"])
        ax.text(i + w/2, vu + 0.8, f"{vu:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C["purple"])

    ax.annotate("Delta AUC = +12.4\n95% CI [+2.0, +21.8]\n(excludes zero)",
                xy=(3 + w/2, 59.5), xytext=(1.45, 64.0),
                ha="center", fontsize=7.3, fontweight="bold", color=C["green"],
                bbox=dict(boxstyle="round,pad=0.26", fc=C["green_lt"], ec=C["green"], lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C["green"], lw=1.25))

    clean_axes(ax, "y")
    ax.set_xticks(x)
    ax.set_xticklabels(v_names, fontsize=7.9)
    ax.set_ylim(38, 70)
    ax.set_ylabel("Macro F1 (%) / ROC-AUC x 100")
    ax.set_title("(d) Pre-Registered Vision Encoder Ablation (Holm-Bonferroni, N=391)", loc="left", color=C["navy"])
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=C["grid"], fontsize=7.4)

    save_fig(fig, "fig4_quantitative_dashboard")


# ===========================================================================
# FIGURE 5: Acoustic Prosody Interpretability & Selective Abstention Diagnostic
# ===========================================================================
def build_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1),
                                   gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.30})

    feats = [
        ("Spectral Centroid (Mean)", +1.1553),
        ("Scene Duration (s)",       +0.4483),
        ("Zero-Crossing Rate (Std)", +0.1018),
        ("RMS Energy (Mean)",        +0.0781),
        ("Spectral Centroid (Std)",  +0.0485),
        ("Spectral Flatness (Std)",  -0.00003),
        ("Spectral Bandwidth",       -0.0563),
        ("Spectral Roll-Off (85%)",  -0.0858),
        ("RMS Energy (Std)",         -0.1169),
        ("RMS Energy (90th Pct)",    -0.1968),
        ("Zero-Crossing Rate (Mean)",-0.3025),
        ("Silence-Frame Ratio",      -0.3812),
        ("Spectral Flatness (Mean)", -0.5061),
    ][::-1]

    names = [f[0] for f in feats]
    vals  = [f[1] for f in feats]
    y = np.arange(len(names))
    colors = [C["teal"] if v >= 0 else C["crimson"] for v in vals]

    ax1.hlines(y, 0, vals, color=colors, linewidth=2.6, zorder=3)
    ax1.scatter(vals, y, color=colors, s=44, zorder=4)
    ax1.axvline(0, color=C["gray_dk"], lw=1.0, zorder=2)
    clean_axes(ax1, "x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=7.9)
    ax1.set_xlim(-0.74, 1.44)
    ax1.set_xlabel("Standardized Logistic Coefficient Toward Humorous Class")
    ax1.set_title("(a) Acoustic Prosody Effects (13 Features, N=540)", loc="left", color=C["navy"])

    for yi, v in zip(y, vals):
        if abs(v) >= 0.07:
            ha = "left" if v > 0 else "right"
            dx = 0.04 if v > 0 else -0.04
            ax1.text(v + dx, yi, f"{v:+.2f}", va="center", ha=ha,
                     fontsize=7.2, fontweight="bold", color=C["teal"] if v > 0 else C["crimson"])

    ax1.text(0.80, 1.5, "Brighter harmonic voice &\nlaughter energy (+)",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["teal"],
             bbox=dict(boxstyle="round,pad=0.25", fc=C["teal_lt"], ec=C["teal"], lw=0.8))
    ax1.text(-0.37, 9.8, "Flat/noisy or\nsilent delivery (-)",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color=C["crimson"],
             bbox=dict(boxstyle="round,pad=0.25", fc=C["crimson_lt"], ec=C["crimson"], lw=0.8))

    # ---- Right Panel (b): Selective Abstention ----
    cov = np.array([100, 80, 60, 45, 35, 25])
    cb_acc = np.array([65.37, 68.68, 71.60, 72.02, 71.96, 75.00])
    cb_lo  = np.array([61.26, 64.15, 66.46, 66.06, 65.17, 67.10])
    cb_hi  = np.array([69.26, 72.87, 76.24, 77.28, 77.88, 81.52])
    cb_f1  = np.array([62.43, 65.33, 68.48, 69.24, 68.06, 70.32])
    cb_auc = np.array([68.62, 69.42, 70.96, 73.65, 74.27, 75.54])
    gl_f1  = np.array([62.43, 65.38, 66.89, 63.57, 62.21, 58.92])

    ax2.fill_between(cov, cb_lo, cb_hi, color=C["navy"], alpha=0.11, zorder=1, label="Class-Bal. Acc 95% Wilson CI")
    ax2.plot(cov, cb_acc, marker="o", ls="-",  color=C["navy"], lw=2.2, ms=5.5, zorder=4, label="Class-Balanced Acc (%)")
    ax2.plot(cov, cb_f1,  marker="s", ls="-",  color=C["teal"], lw=2.2, ms=5.2, zorder=4, label="Class-Balanced Macro F1 (%)")
    ax2.plot(cov, cb_auc, marker="^", ls="-.", color=C["amber"], lw=1.9, ms=5.4, zorder=3, label="Class-Balanced AUC (x100)")
    ax2.plot(cov, gl_f1,  marker="D", ls="--", color=C["crimson"], lw=2.0, ms=5.0, zorder=4, label="Global Margin Macro F1 (Collapse)")
    ax2.axhline(61.0, color=C["gray_lt"], ls=":", lw=1.1, zorder=2)

    ax2.text(23.0, 75.6, "75.0%", fontsize=7.6, fontweight="bold", color=C["navy"], va="center", ha="left")
    ax2.text(23.0, 70.3, "70.3%", fontsize=7.6, fontweight="bold", color=C["teal"], va="center", ha="left")
    ax2.text(23.0, 58.9, "58.9%", fontsize=7.6, fontweight="bold", color=C["crimson"], va="center", ha="left")
    ax2.text(98.5, 60.0, "Human Agreement (61.0%)", fontsize=7.1, color=C["gray_md"], ha="left", va="top")

    ax2.annotate("Majority-class skew\ncollapses Global F1\nby -11.4 pts vs. Class-Bal.",
                 xy=(25.5, 58.92), xytext=(54, 56.8),
                 ha="center", fontsize=7.2, fontweight="bold", color=C["crimson"],
                 bbox=dict(boxstyle="round,pad=0.25", fc=C["crimson_lt"], ec=C["crimson"], lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C["crimson"], lw=1.2))

    clean_axes(ax2, "both")
    ax2.set_xlim(105, 16)
    ax2.set_ylim(53, 84)
    ax2.set_xlabel("Retained Corpus Coverage (%)  [Deferring Uncertain Deadpan Scenes ->]")
    ax2.set_ylabel("Held-Out Gold Score (%) / AUC x 100")
    ax2.set_title("(b) Diagnosing Metric Collapse in Selective Abstention (N=540)", loc="left", color=C["navy"])
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor=C["grid"], fontsize=7.0)

    save_fig(fig, "fig5_interpretability_and_abstention")


# ===========================================================================
# FIGURE 6: Authentic Qualitative Case Studies & Error-Mode Matrix (2x2)
# ===========================================================================
def build_fig6():
    cases_path = Path("results/paper_final_cases.json")
    if cases_path.exists():
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
    else:
        cases = [
            {
                "case_type": "win_cultural_and_prosody",
                "sample_id": "gYgveD5B-V0-Scene-035",
                "gold_label": "humorous",
                "text": "So what do you think when I walk up to in the hallway and I jump on you and start choking you?",
                "prev_3_turns": [{"text": "You've abused me? ... I believe recently that was choked."}],
                "image_paths": [],
                "audio_prosody_key": {"duration_seconds": 4.47, "spectral_centroid_mean": 1553.5, "rms_mean": 0.0959, "silence_frame_ratio": 0.027},
                "cultural_rag_top3": [{"term": "long jump", "score": 0.199}],
                "cirm_neural_prob": 0.000, "text_only_prob": 0.573, "mmhd_full_prob": 0.649,
                "explanation": "Conan O'Brien asks an absurd, mildly threatening hypothetical in a cramped office, contrasting formal attire with unhinged deadpan behavior.",
                "counterfactual_reasoning": "If Conan were conducting a serious performance review, the staffer would look defensive rather than amused."
            },
            {
                "case_type": "win_false_positive_suppression",
                "sample_id": "hFPn3WRE18w-Scene-029",
                "gold_label": "non_humorous",
                "text": "I had my pinnicks out not long ago and",
                "prev_3_turns": [{"text": "I love you. Be guys right here about this."}],
                "image_paths": [],
                "audio_prosody_key": {"duration_seconds": 5.01, "spectral_centroid_mean": 1421.6, "rms_mean": 0.0542, "silence_frame_ratio": 0.0},
                "cultural_rag_top3": [{"term": "long haul", "score": 0.351}],
                "cirm_neural_prob": 0.997, "text_only_prob": 0.628, "mmhd_full_prob": 0.177,
                "explanation": "Sequential stand-up frames mid-transition (ASR slip: 'pinnicks' for appendix); setup narrative without a comedic punchline.",
                "counterfactual_reasoning": "Stage microphone and comedy backdrop trigger false positives in static visual models despite neutral transitional speech."
            },
            {
                "case_type": "smart_abstention_deadpan",
                "sample_id": "0drOTHHMwQk-Scene-309",
                "gold_label": "non_humorous",
                "text": "play a game where we look at a screen.",
                "prev_3_turns": [{"text": "Paul is an incredible actor... So we're going to..."}],
                "image_paths": [],
                "audio_prosody_key": {"duration_seconds": 2.24, "spectral_centroid_mean": 1281.1, "rms_mean": 0.0423, "silence_frame_ratio": 0.144},
                "cultural_rag_top3": [{"term": "computer screen", "score": 0.215}],
                "cirm_neural_prob": 0.997, "text_only_prob": 0.467, "mmhd_full_prob": 0.503,
                "explanation": "Deadpan contrast as Seth Meyers introduces a segment while Paul Rudd nonchalantly drinks; ambiguous standalone clip (margin = 0.003).",
                "counterfactual_reasoning": "If Paul Rudd were focused on the camera instead of drinking, the subtle deadpan tension disappears -> Stage 12 abstains."
            },
            {
                "case_type": "failure_mode_deadpan_irony",
                "sample_id": "75qGla8fZNw-Scene-044",
                "gold_label": "humorous",
                "text": "and i gotta make sure i watch what i eat",
                "prev_3_turns": [{"text": "It's really funny. I don't want to blow it."}],
                "image_paths": [],
                "audio_prosody_key": {"duration_seconds": 1.94, "spectral_centroid_mean": 1637.8, "rms_mean": 0.1113, "silence_frame_ratio": 0.063},
                "cultural_rag_top3": [{"term": "digital watch", "score": 0.160}],
                "cirm_neural_prob": 0.199, "text_only_prob": 0.423, "mmhd_full_prob": 0.232,
                "explanation": "Expressive podcast laughter reaction (MLLM intent=humor), but short plain transcript + TF-IDF polysemy ('watch' -> 'digital watch') depresses score.",
                "counterfactual_reasoning": "If the guest kept a neutral expression instead of laughing with closed eyes, the visual comedic cue would vanish."
            },
        ]

    meta_cards = [
        ("Case A: Multi-Turn & Prosody Win Over CIRM", C["green"], C["green_lt"], "CORRECT"),
        ("Case B: Studio Backdrop False-Positive Suppression", C["teal"], C["teal_lt"], "CORRECT"),
        ("Case C: Smart Stage-12 Abstention (Deadpan Setup)", C["amber"], C["amber_lt"], "ABSTAIN"),
        ("Case D: Honest Failure Mode (Lexical RAG Polysemy)", C["crimson"], C["crimson_lt"], "ERROR"),
    ]

    fig = plt.figure(figsize=(13.8, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.14, wspace=0.07)

    for idx, (case, (hdr_title, col, col_lt, badge)) in enumerate(zip(cases[:4], meta_cards)):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        draw_box(ax, 0.01, 0.02, 0.98, 0.96, fc=C["card"], ec=col, lw=1.2,
                 header_h=0.11, header_fc=col, title=f"{hdr_title}   [{badge}]",
                 title_fs=8.2, radius=0.016, zorder=1)

        # Dual Keyframes
        img_paths = [Path(p) for p in case.get("image_paths", []) if Path(p).exists()]
        for fi in range(2):
            fx = 0.032 + fi * 0.200
            fy, fw, fh = 0.565, 0.186, 0.275
            if fi < len(img_paths):
                try:
                    from PIL import Image
                    im = np.asarray(Image.open(img_paths[fi]).convert("RGB"))
                    ax_im = ax.inset_axes([fx, fy, fw, fh])
                    ax_im.imshow(im)
                    ax_im.set_xticks([]); ax_im.set_yticks([])
                    for sp in ax_im.spines.values():
                        sp.set_edgecolor(col); sp.set_linewidth(0.9)
                    ax_im.set_title(f"Frame {fi+1}", fontsize=6.6, color=C["gray_md"], pad=2)
                    continue
                except Exception:
                    pass
            draw_box(ax, fx, fy, fw, fh,
                     title=f"Keyframe {fi+1}",
                     body=f"{case['sample_id'].split('-')[0]}\nFrame {fi+1}",
                     fc="white", ec=C["grid"], lw=0.9, title_color=C["navy"],
                     title_fs=6.9, body_fs=6.2, radius=0.010, zorder=3)

        # Right metadata box (clean 5 short lines -> zero overflow!)
        p_cirm = case["cirm_neural_prob"]
        p_txt  = case["text_only_prob"]
        p_mmhd = case["mmhd_full_prob"]
        aud = case["audio_prosody_key"]
        rag_hit = case["cultural_rag_top3"][0] if case.get("cultural_rag_top3") else {"term": "none", "score": 0.0}
        gold_short = "HUMOROUS" if case["gold_label"] == "humorous" else "NON-HUMOROUS"

        meta_str = (
            f"Scene: {case['sample_id']}\n"
            f"Gold Label: {gold_short}\n"
            f"Prosody: {aud['duration_seconds']:.1f}s | {aud['spectral_centroid_mean']:.0f}Hz | sil {aud['silence_frame_ratio']*100:.1f}%\n"
            f"Top RAG: \"{rag_hit['term']}\" (cos={rag_hit['score']:.2f})\n"
            f"Scores: CIRM={p_cirm:.2f} | Text={p_txt:.2f} | MMHD={p_mmhd:.2f}"
        )
        draw_box(ax, 0.440, 0.560, 0.530, 0.285, body=meta_str,
                 fc="white", ec=C["grid"], lw=0.85, body_fs=6.55, align="left", pad_x=0.015, radius=0.011, zorder=3)

        # Dialogue + Previous turn context (strictly wrapped <= 72 chars)
        prev_txt = ""
        for pt in reversed(case.get("prev_3_turns", [])):
            if pt.get("text"):
                prev_txt = pt["text"]
                break
        prev_short = textwrap.shorten(prev_txt, width=66, placeholder="...") if prev_txt else "(Video opening)"
        curr_lines = textwrap.fill("Transcript: \"" + textwrap.shorten(case.get("text", ""), width=105, placeholder="...") + "\"", width=78)
        dlg_str = f"Prev Turn: \"{prev_short}\"\n{curr_lines}"
        draw_box(ax, 0.032, 0.355, 0.938, 0.180, body=dlg_str,
                 fc=col_lt, ec=col, lw=0.8, body_fs=6.6, align="left", pad_x=0.016, radius=0.011, zorder=3)

        # Explanation & Counterfactual (strictly wrapped <= 78 chars)
        expl_w = textwrap.fill("Rationale: " + textwrap.shorten(case.get("explanation", ""), width=148, placeholder="..."), width=82)
        cf_w   = textwrap.fill("Counterfactual: " + textwrap.shorten(case.get("counterfactual_reasoning", ""), width=140, placeholder="..."), width=82)
        draw_box(ax, 0.032, 0.048, 0.938, 0.285, body=expl_w + "\n" + cf_w,
                 fc="white", ec=C["grid"], lw=0.85, body_fs=6.45, align="left", pad_x=0.016, radius=0.011, zorder=3)

    fig.suptitle("Authentic Qualitative Case Studies & Failure Diagnostics Across Unseen-Video Gold Folds",
                 fontsize=11.0, fontweight="bold", color=C["navy"], y=0.965)
    save_fig(fig, "fig6_qualitative_case_studies")


if __name__ == "__main__":
    print("Generating all 6 publication-grade research figures (PDF + 300 DPI PNG)...")
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print(f"\nDONE! All 6 vector PDF + 300 DPI PNG figures saved in: {OUT_DIR.resolve()}")
