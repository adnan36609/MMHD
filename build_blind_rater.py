#!/usr/bin/env python3
r"""
MMHD Blind 50-Scene Explanation Rater Builder & Dual-Rater Scorer
=================================================================
Zero-install workflow so ANY friend can rate all 50 multimodal scenes
in Chrome/Edge/Safari (PC or phone) WITHOUT needing the MMHD folder or Python!

Step 1 (Your PC -- inside C:\Users\adnan\Desktop\MMHD):
    python build_blind_rater.py

    -> Generates ONE self-contained file: MMHD_Blind_Rater_Pack.html (~3-8 MB)
       embedding both keyframes, compressed audio, unwrapped transcript/OCR,
       explanation, and counterfactual for all 50 scenes (automated baseline
       scores & confidence are COMPLETELY STRIPPED for strict blinding).

Step 2 (Share with Friend):
    Send MMHD_Blind_Rater_Pack.html via WhatsApp / Telegram / Drive.
    - You open it in your browser, enter your name (e.g., Adnan), rate 50 clips (~12 min),
      and click "Download Ratings (.json)".
    - Your friend opens the EXACT same HTML file on their laptop or phone (no Python,
      no MMHD folder needed!), enters their name (e.g., Saurav), rates 50 clips,
      and WhatsApps the tiny ~12 KB .json file back to you.

Step 3 (Compute Publication-Ready Dual-Rater Stats):
    python build_blind_rater.py --score mmhd_blind_ratings_Adnan.json mmhd_blind_ratings_Saurav.json

    -> Computes Mean +/- SD, Ordinal Krippendorff's alpha, Quadratic Weighted Kappa,
       Within-1 Agreement, saves results/cfms_human_eval_50_dual_rater_summary.json,
       and prints the exact lines ready to drop into Section V-E of the paper.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import io
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    from PIL import Image
    HAS_PIL = True
except Exception:
    HAS_PIL = False


def unwrap_text(val: Any) -> str:
    """Cleanly unwrap Python dict repr strings like {'status': 'success', 'value': '...'}."""
    if val is None:
        return ""
    if isinstance(val, dict):
        return str(val.get("value", "") or "").strip()
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return ""
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return str(parsed.get("value", "") or "").strip()
            if isinstance(parsed, list):
                return " ".join(str(x) for x in parsed if x).strip()
        except Exception:
            pass
    return s


def find_eval_csv(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"Could not find CSV at: {p}")
    candidates = [
        Path("results/cfms_human_eval_50.csv"),
        Path("cfms_human_eval_50.csv"),
        Path("results/cfms_50_human_eval.csv"),
    ]
    for c in candidates:
        if c.exists():
            return c
    matches = list(Path(".").rglob("*cfms*50*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "Could not find cfms_human_eval_50.csv. Run this script from your MMHD root folder "
        "or pass --csv path/to/cfms_human_eval_50.csv"
    )


def build_media_index(root: Path) -> tuple[dict[str, list[Path]], dict[str, Path], dict[str, str]]:
    """Index image_paths, audio_path, and OCR text across sample_clips/*/dataset.json and audio_features.csv."""
    img_map: dict[str, list[Path]] = {}
    aud_map: dict[str, Path] = {}
    ocr_map: dict[str, str] = {}

    sample_clips = root / "sample_clips"
    if sample_clips.exists():
        for ds_file in sorted(sample_clips.glob("*/dataset.json")):
            try:
                data = json.loads(ds_file.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            scenes = data.get("scenes", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            for sc in scenes:
                if not isinstance(sc, dict):
                    continue
                sid = sc.get("sample_id") or sc.get("scene_id") or sc.get("source_scene")
                if not sid:
                    continue
                mods = sc.get("modalities") or {}

                raw_imgs = (
                    sc.get("image_paths")
                    or (mods.get("image", {}).get("paths") if isinstance(mods.get("image"), dict) else None)
                    or (mods.get("images") if isinstance(mods.get("images"), list) else None)
                    or []
                )
                if isinstance(raw_imgs, str):
                    raw_imgs = [raw_imgs]
                resolved_imgs = []
                for p_str in raw_imgs:
                    if not p_str:
                        continue
                    cand = Path(str(p_str).replace("\\", "/"))
                    if not cand.exists():
                        cand = root / cand
                    if cand.exists():
                        resolved_imgs.append(cand)
                if resolved_imgs:
                    img_map[sid] = resolved_imgs[:2]

                raw_aud = (
                    sc.get("audio_path")
                    or (mods.get("audio", {}).get("path") if isinstance(mods.get("audio"), dict) else None)
                )
                if raw_aud:
                    cand = Path(str(raw_aud).replace("\\", "/"))
                    if not cand.exists():
                        cand = root / cand
                    if cand.exists():
                        aud_map[sid] = cand

                raw_ocr = (
                    sc.get("ocr_text")
                    or (mods.get("ocr", {}).get("value") if isinstance(mods.get("ocr"), dict) else mods.get("ocr"))
                )
                ocr_clean = unwrap_text(raw_ocr)
                if ocr_clean:
                    ocr_map[sid] = ocr_clean

    af_csv = root / "results" / "full_corpus" / "audio_features.csv"
    if af_csv.exists():
        try:
            with af_csv.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    sid = row.get("sample_id")
                    ap = row.get("audio_path")
                    if sid and ap and sid not in aud_map:
                        cand = Path(str(ap).replace("\\", "/"))
                        if not cand.exists():
                            cand = root / cand
                        if cand.exists():
                            aud_map[sid] = cand
        except Exception:
            pass

    return img_map, aud_map, ocr_map


def fallback_find_media(root: Path, video_id: str, sample_id: str) -> tuple[list[Path], Path | None]:
    vdir = root / "sample_clips" / video_id
    imgs: list[Path] = []
    aud: Path | None = None
    if vdir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in sorted(vdir.rglob(f"{sample_id}*{ext[1:]}")):
                imgs.append(p)
        imgs = imgs[:2]
        for ext in (".wav", ".mp3", ".m4a", ".ogg"):
            hits = sorted(vdir.rglob(f"{sample_id}*{ext}"))
            if hits:
                aud = hits[0]
                break
    return imgs, aud


def encode_image_data_uri(path: Path, max_width: int = 440, jpeg_quality: int = 76) -> str:
    if HAS_PIL:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                if im.width > max_width:
                    ratio = max_width / float(im.width)
                    im = im.resize((max_width, max(1, int(im.height * ratio))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"
        except Exception:
            pass
    raw = path.read_bytes()
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def encode_audio_data_uri(path: Path, use_ffmpeg: bool = True) -> str:
    """Embed short scene audio; compress to compact 32 kbps MP3 if ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg") if use_ffmpeg else None
    if ffmpeg_bin:
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tmp_mp3 = Path(tf.name)
            cmd = [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-i", str(path),
                "-ac", "1", "-ar", "16000", "-b:a", "32k",
                str(tmp_mp3),
            ]
            r = subprocess.run(cmd, capture_output=True, timeout=20)
            if r.returncode == 0 and tmp_mp3.exists() and tmp_mp3.stat().st_size > 100:
                b64 = base64.b64encode(tmp_mp3.read_bytes()).decode("ascii")
                tmp_mp3.unlink(missing_ok=True)
                return f"data:audio/mpeg;base64,{b64}"
            tmp_mp3.unlink(missing_ok=True)
        except Exception:
            pass

    raw = path.read_bytes()
    ext = path.suffix.lower()
    mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}.get(ext, "audio/wav")
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

HTML_TEMPLATE = '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8" />\n<meta name="viewport" content="width=device-width, initial-scale=1.0" />\n<title>MMHD Blind Explanation Rating Studio (50 Scenes)</title>\n<style>\n  :root {\n    --navy: #1B365D;\n    --teal: #00798C;\n    --bg: #F1F5F9;\n    --card: #FFFFFF;\n    --border: #CBD5E1;\n    --ink: #0F172A;\n    --muted: #475569;\n    --green: #15803D;\n    --amber: #B45309;\n    --crimson: #B91C1C;\n  }\n  * { box-sizing: border-box; }\n  body {\n    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;\n    background: var(--bg); color: var(--ink); line-height: 1.45;\n  }\n  header {\n    background: var(--navy); color: #fff; padding: 14px 20px;\n    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;\n    position: sticky; top: 0; z-index: 20; box-shadow: 0 2px 10px rgba(15,23,42,0.18);\n  }\n  header h1 { margin: 0; font-size: 17px; letter-spacing: 0.2px; }\n  header .sub { font-size: 12px; color: #CBD5E1; }\n  .top-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }\n  .top-controls input {\n    padding: 7px 10px; border-radius: 6px; border: 1px solid #64748B;\n    font-size: 13px; width: 155px; background: #fff; color: var(--ink);\n  }\n  .btn {\n    border: none; border-radius: 7px; padding: 8px 13px; font-size: 13px; font-weight: 600;\n    cursor: pointer; transition: transform .05s, opacity .15s;\n  }\n  .btn:active { transform: scale(0.98); }\n  .btn-primary { background: #10B981; color: #fff; }\n  .btn-teal { background: var(--teal); color: #fff; }\n  .btn-ghost { background: rgba(255,255,255,0.14); color: #fff; border: 1px solid rgba(255,255,255,0.28); }\n  .btn-light { background: #E2E8F0; color: var(--ink); }\n  .btn:disabled { opacity: 0.45; cursor: not-allowed; }\n\n  .progress-wrap { background: #E2E8F0; height: 6px; width: 100%; }\n  .progress-bar { background: #10B981; height: 100%; width: 0%; transition: width .25s ease; }\n\n  main { max-width: 1180px; margin: 16px auto 40px; padding: 0 14px; }\n\n  .nav-strip {\n    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;\n    background: var(--card); border: 1px solid var(--border); border-radius: 10px;\n    padding: 10px 14px; margin-bottom: 14px;\n  }\n  .scene-meta { font-weight: 700; font-size: 15px; color: var(--navy); }\n  .badge {\n    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600;\n    background: #E2E8F0; color: var(--ink); margin-left: 6px;\n  }\n  .badge.done { background: #DCFCE7; color: #166534; }\n  .badge.todo { background: #FEF3C7; color: #92400E; }\n\n  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 14px; }\n  @media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }\n\n  .card {\n    background: var(--card); border: 1px solid var(--border); border-radius: 12px;\n    padding: 15px; box-shadow: 0 1px 4px rgba(15,23,42,0.05);\n  }\n  .card h2 {\n    margin: 0 0 10px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px;\n    color: var(--navy); border-bottom: 1px solid #E2E8F0; padding-bottom: 6px;\n  }\n\n  .frames { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }\n  .frame-box {\n    background: #0F172A; border-radius: 8px; overflow: hidden; text-align: center;\n    border: 1px solid var(--border); position: relative;\n  }\n  .frame-box img { width: 100%; height: 190px; object-fit: contain; display: block; cursor: zoom-in; }\n  .frame-box .lbl {\n    position: absolute; top: 6px; left: 6px; background: rgba(15,23,42,0.78);\n    color: #fff; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px;\n  }\n  .no-media {\n    height: 150px; display: flex; align-items: center; justify-content: center;\n    color: #94A3B8; font-size: 12px; background: #1E293B;\n  }\n\n  .audio-box {\n    background: #F0FDFA; border: 1px solid #99F6E4; border-radius: 8px;\n    padding: 9px 11px; margin-bottom: 12px;\n  }\n  .audio-box label { display: block; font-size: 12px; font-weight: 700; color: var(--teal); margin-bottom: 5px; }\n  audio { width: 100%; height: 36px; }\n\n  .text-box {\n    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;\n    padding: 10px 12px; margin-bottom: 10px; font-size: 14px;\n  }\n  .text-box .k { font-size: 11px; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 3px; }\n\n  .exp-box {\n    background: #EFF6FF; border-left: 4px solid var(--navy); border-radius: 8px;\n    padding: 11px 13px; margin-bottom: 10px; font-size: 14px;\n  }\n  .cf-box {\n    background: #FFFBEB; border-left: 4px solid #D97706; border-radius: 8px;\n    padding: 11px 13px; margin-bottom: 14px; font-size: 14px;\n  }\n  .exp-box .k, .cf-box .k {\n    font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.4px; margin-bottom: 4px;\n  }\n  .exp-box .k { color: var(--navy); }\n  .cf-box .k { color: var(--amber); }\n\n  .criterion {\n    border: 1.5px solid #E2E8F0; border-radius: 10px; padding: 10px 12px; margin-bottom: 10px;\n    transition: border-color .15s, background .15s;\n  }\n  .criterion.active { border-color: var(--teal); background: #F0FDFA; }\n  .criterion .ctitle { font-weight: 700; font-size: 14px; color: var(--navy); }\n  .criterion .cdesc { font-size: 12px; color: var(--muted); margin: 2px 0 8px; }\n  .pills { display: grid; grid-template-columns: repeat(5, 1fr); gap: 7px; }\n  .pill {\n    border: 1.5px solid #CBD5E1; background: #fff; border-radius: 8px;\n    padding: 8px 4px; text-align: center; cursor: pointer; font-weight: 700; font-size: 14px;\n    color: var(--ink); transition: all .12s;\n  }\n  .pill span { display: block; font-size: 10px; font-weight: 500; color: var(--muted); margin-top: 2px; }\n  .pill:hover { border-color: var(--teal); background: #ECFEFF; }\n  .pill.selected { background: var(--navy); color: #fff; border-color: var(--navy); }\n  .pill.selected span { color: #CBD5E1; }\n\n  .note-input {\n    width: 100%; padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px;\n    font-size: 13px; margin-top: 4px;\n  }\n  .shortcut-hint {\n    font-size: 12px; color: var(--muted); margin-top: 10px; background: #F8FAFC;\n    border-radius: 8px; padding: 8px 10px; border: 1px dashed #CBD5E1;\n  }\n  .dot-nav {\n    display: flex; flex-wrap: wrap; gap: 4px; margin-top: 14px;\n    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px;\n  }\n  .dot {\n    width: 28px; height: 26px; border-radius: 6px; border: 1px solid #CBD5E1;\n    background: #F8FAFC; font-size: 11px; font-weight: 700; cursor: pointer;\n    display: flex; align-items: center; justify-content: center; color: var(--muted);\n  }\n  .dot.done { background: #DCFCE7; border-color: #16A34A; color: #166534; }\n  .dot.current { outline: 2.5px solid var(--navy); background: var(--navy); color: #fff; }\n\n  .modal {\n    display: none; position: fixed; inset: 0; background: rgba(15,23,42,0.86);\n    z-index: 50; align-items: center; justify-content: center; padding: 18px;\n  }\n  .modal.open { display: flex; }\n  .modal img { max-width: 95vw; max-height: 90vh; border-radius: 8px; }\n</style>\n</head>\n<body>\n<header>\n  <div>\n    <h1>MMHD Blind Explanation Rating Studio</h1>\n    <div class="sub">Strictly blind human audit (50 scenes) &bull; Works 100% offline on PC or Phone &bull; Auto-saves every click</div>\n  </div>\n  <div class="top-controls">\n    <input id="raterName" type="text" placeholder="Your Name (e.g., Saurav)" />\n    <button class="btn btn-ghost" onclick="jumpNextUnrated()">Next Unrated</button>\n    <button class="btn btn-ghost" onclick="document.getElementById(\'importFile\').click()">Resume JSON</button>\n    <input id="importFile" type="file" accept=".json" style="display:none" onchange="importRatings(event)" />\n    <button class="btn btn-primary" onclick="downloadRatings()">Download Ratings (.json)</button>\n  </div>\n</header>\n<div class="progress-wrap"><div class="progress-bar" id="progressBar"></div></div>\n\n<main>\n  <div class="nav-strip">\n    <div>\n      <span class="scene-meta" id="sceneTitle">Scene 1 / 50</span>\n      <span class="badge todo" id="statusBadge">Unrated</span>\n      <span class="badge" id="progressText">0 / 50 completed</span>\n    </div>\n    <div style="display:flex; gap:8px;">\n      <button class="btn btn-light" id="prevBtn" onclick="go(-1)">&larr; Prev</button>\n      <button class="btn btn-teal" id="nextBtn" onclick="go(1)">Next &rarr;</button>\n    </div>\n  </div>\n\n  <div class="grid">\n    <div class="card">\n      <h2>1. Video Scene Evidence (Watch &amp; Listen)</h2>\n      <div class="frames" id="framesBox"></div>\n      <div class="audio-box" id="audioWrap">\n        <label>16 kHz Scene Audio (press Space to play/pause)</label>\n        <audio id="audioPlayer" controls preload="metadata"></audio>\n      </div>\n      <div class="text-box">\n        <div class="k">Speech Transcript</div>\n        <div id="transcriptBox"></div>\n      </div>\n      <div class="text-box" id="ocrWrap" style="display:none;">\n        <div class="k">On-Screen Text (OCR)</div>\n        <div id="ocrBox"></div>\n      </div>\n    </div>\n\n    <div class="card">\n      <h2>2. Rate the Model\'s Explanation (Blind 1&ndash;5 Scale)</h2>\n      <div class="exp-box">\n        <div class="k">Model Explanation</div>\n        <div id="explanationBox"></div>\n      </div>\n      <div class="cf-box">\n        <div class="k">Counterfactual ("What-If" Edit)</div>\n        <div id="counterfactualBox"></div>\n      </div>\n\n      <div class="criterion active" id="crit-cultural" onclick="setActiveCrit(0)">\n        <div class="ctitle">A. Cultural &amp; Context Accuracy (1&ndash;5)</div>\n        <div class="cdesc">Does the explanation correctly understand the joke, social cue, or cultural reference?</div>\n        <div class="pills" data-field="cultural_accuracy_1_5"></div>\n      </div>\n\n      <div class="criterion" id="crit-counterfactual" onclick="setActiveCrit(1)">\n        <div class="ctitle">B. Counterfactual Logic (1&ndash;5)</div>\n        <div class="cdesc">If the "what-if" change happened, would it genuinely remove or flip the humor?</div>\n        <div class="pills" data-field="counterfactual_validity_1_5"></div>\n      </div>\n\n      <div class="criterion" id="crit-grounding" onclick="setActiveCrit(2)">\n        <div class="ctitle">C. Multimodal Grounding (1&ndash;5)</div>\n        <div class="cdesc">Does it stay true to what is actually in the frames/audio/transcript (no made-up details)?</div>\n        <div class="pills" data-field="cross_modal_grounding_1_5"></div>\n      </div>\n\n      <input id="noteInput" class="note-input" type="text" placeholder="Optional note (e.g., audio noisy, hallucinated object)..." oninput="saveNote()" />\n\n      <div class="shortcut-hint">\n        <b>Fast Keys:</b> Press <b>1&ndash;5</b> to score the highlighted row (auto-moves A &rarr; B &rarr; C), <b>Enter</b> / <b>&rarr;</b> for next scene, <b>&larr;</b> for previous, <b>Space</b> to play audio.\n      </div>\n    </div>\n  </div>\n\n  <div class="dot-nav" id="dotNav"></div>\n</main>\n\n<div class="modal" id="imgModal" onclick="this.classList.remove(\'open\')">\n  <img id="modalImg" src="" alt="Zoomed keyframe" />\n</div>\n\n<script>\nconst SCENES = __SCENES_JSON__;\nconst LABELS = ["Poor", "Weak", "Fair", "Good", "Great"];\nconst FIELDS = ["cultural_accuracy_1_5", "counterfactual_validity_1_5", "cross_modal_grounding_1_5"];\nconst CRIT_IDS = ["crit-cultural", "crit-counterfactual", "crit-grounding"];\n\nlet idx = 0;\nlet activeCrit = 0;\nlet ratings = {};\n\nfunction storageKey() {\n  const name = (document.getElementById("raterName").value || "default").trim().toLowerCase();\n  return "mmhd_blind_eval_v1_" + name;\n}\n\nfunction loadSaved() {\n  try {\n    const raw = localStorage.getItem(storageKey());\n    ratings = raw ? JSON.parse(raw) : {};\n  } catch (e) { ratings = {}; }\n}\n\nfunction persist() {\n  try { localStorage.setItem(storageKey(), JSON.stringify(ratings)); } catch (e) {}\n}\n\nfunction isComplete(sid) {\n  const r = ratings[sid];\n  return r && r.cultural_accuracy_1_5 && r.counterfactual_validity_1_5 && r.cross_modal_grounding_1_5;\n}\n\nfunction countCompleted() {\n  return SCENES.filter(s => isComplete(s.sample_id)).length;\n}\n\nfunction setActiveCrit(c) {\n  activeCrit = c;\n  CRIT_IDS.forEach((id, i) => {\n    document.getElementById(id).classList.toggle("active", i === c);\n  });\n}\n\nfunction buildPills() {\n  document.querySelectorAll(".pills").forEach((box, cIdx) => {\n    const field = box.getAttribute("data-field");\n    box.innerHTML = "";\n    for (let v = 1; v <= 5; v++) {\n      const btn = document.createElement("button");\n      btn.type = "button";\n      btn.className = "pill";\n      btn.innerHTML = v + "<span>" + LABELS[v - 1] + "</span>";\n      btn.onclick = (e) => {\n        e.stopPropagation();\n        setScore(field, v, cIdx);\n      };\n      box.appendChild(btn);\n    }\n  });\n}\n\nfunction setScore(field, val, cIdx) {\n  const sid = SCENES[idx].sample_id;\n  if (!ratings[sid]) ratings[sid] = {};\n  ratings[sid][field] = val;\n  ratings[sid].rated_at = new Date().toISOString();\n  persist();\n  if (cIdx < 2) setActiveCrit(cIdx + 1);\n  renderStatusAndPills();\n}\n\nfunction saveNote() {\n  const sid = SCENES[idx].sample_id;\n  if (!ratings[sid]) ratings[sid] = {};\n  ratings[sid].note = document.getElementById("noteInput").value;\n  persist();\n}\n\nfunction renderStatusAndPills() {\n  const sc = SCENES[idx];\n  const r = ratings[sc.sample_id] || {};\n  document.querySelectorAll(".pills").forEach((box) => {\n    const field = box.getAttribute("data-field");\n    const cur = r[field] || 0;\n    [...box.children].forEach((b, i) => b.classList.toggle("selected", i + 1 === cur));\n  });\n  const done = countCompleted();\n  document.getElementById("progressBar").style.width = ((done / SCENES.length) * 100).toFixed(1) + "%";\n  document.getElementById("progressText").textContent = done + " / " + SCENES.length + " completed";\n\n  const badge = document.getElementById("statusBadge");\n  if (isComplete(sc.sample_id)) {\n    badge.textContent = "Rated";\n    badge.className = "badge done";\n  } else {\n    badge.textContent = "Unrated";\n    badge.className = "badge todo";\n  }\n\n  const nav = document.getElementById("dotNav");\n  [...nav.children].forEach((d, i) => {\n    d.className = "dot" + (isComplete(SCENES[i].sample_id) ? " done" : "") + (i === idx ? " current" : "");\n  });\n}\n\nfunction renderScene() {\n  const sc = SCENES[idx];\n  document.getElementById("sceneTitle").textContent = `Scene ${idx + 1} / ${SCENES.length}  (${sc.sample_id})`;\n  document.getElementById("prevBtn").disabled = idx === 0;\n  document.getElementById("nextBtn").textContent = idx === SCENES.length - 1 ? "Finish ✓" : "Next →";\n\n  const fb = document.getElementById("framesBox");\n  fb.innerHTML = "";\n  for (let k = 0; k < 2; k++) {\n    const wrap = document.createElement("div");\n    wrap.className = "frame-box";\n    const uri = (sc.images && sc.images[k]) ? sc.images[k] : "";\n    if (uri) {\n      wrap.innerHTML = `<span class="lbl">Frame ${k + 1}</span><img src="${uri}" alt="Frame ${k + 1}" />`;\n      wrap.querySelector("img").onclick = () => {\n        document.getElementById("modalImg").src = uri;\n        document.getElementById("imgModal").classList.add("open");\n      };\n    } else {\n      wrap.innerHTML = `<span class="lbl">Frame ${k + 1}</span><div class="no-media">No keyframe available</div>`;\n    }\n    fb.appendChild(wrap);\n  }\n\n  const ap = document.getElementById("audioPlayer");\n  const aw = document.getElementById("audioWrap");\n  if (sc.audio) {\n    aw.style.display = "block";\n    ap.src = sc.audio;\n  } else {\n    aw.style.display = "none";\n    ap.removeAttribute("src");\n  }\n\n  document.getElementById("transcriptBox").textContent = sc.text || "(No speech transcript detected)";\n  const ocrWrap = document.getElementById("ocrWrap");\n  if (sc.ocr) {\n    ocrWrap.style.display = "block";\n    document.getElementById("ocrBox").textContent = sc.ocr;\n  } else {\n    ocrWrap.style.display = "none";\n  }\n\n  document.getElementById("explanationBox").textContent = sc.explanation || "(Empty)";\n  document.getElementById("counterfactualBox").textContent = sc.counterfactual_reasoning || "(Empty)";\n  document.getElementById("noteInput").value = (ratings[sc.sample_id] && ratings[sc.sample_id].note) || "";\n  setActiveCrit(0);\n  renderStatusAndPills();\n}\n\nfunction go(delta) {\n  const next = idx + delta;\n  if (next >= 0 && next < SCENES.length) {\n    idx = next;\n    renderScene();\n  } else if (next >= SCENES.length) {\n    const done = countCompleted();\n    if (done === SCENES.length) {\n      alert("All 50 scenes rated! Click \'Download Ratings (.json)\' in the top-right bar to save your file.");\n    } else {\n      jumpNextUnrated();\n    }\n  }\n}\n\nfunction jumpNextUnrated() {\n  for (let offset = 1; offset <= SCENES.length; offset++) {\n    const j = (idx + offset) % SCENES.length;\n    if (!isComplete(SCENES[j].sample_id)) {\n      idx = j;\n      renderScene();\n      return;\n    }\n  }\n  alert("All " + SCENES.length + " scenes are rated! Click \'Download Ratings (.json)\' to export.");\n}\n\nfunction downloadRatings() {\n  const nameRaw = document.getElementById("raterName").value.trim();\n  if (!nameRaw) {\n    alert("Please type your name in the top box first (e.g., Adnan or Saurav).");\n    document.getElementById("raterName").focus();\n    return;\n  }\n  const done = countCompleted();\n  if (done < SCENES.length) {\n    if (!confirm(`You have rated ${done}/${SCENES.length} scenes. Download partial file anyway?`)) return;\n  }\n  const safeName = nameRaw.replace(/[^a-zA-Z0-9_-]+/g, "_");\n  const payload = {\n    rater_name: nameRaw,\n    exported_at: new Date().toISOString(),\n    total_scenes: SCENES.length,\n    completed_scenes: done,\n    ratings: SCENES.map(sc => {\n      const r = ratings[sc.sample_id] || {};\n      return {\n        sample_id: sc.sample_id,\n        video_id: sc.video_id,\n        cultural_accuracy_1_5: r.cultural_accuracy_1_5 || null,\n        counterfactual_validity_1_5: r.counterfactual_validity_1_5 || null,\n        cross_modal_grounding_1_5: r.cross_modal_grounding_1_5 || null,\n        note: r.note || ""\n      };\n    })\n  };\n  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });\n  const a = document.createElement("a");\n  a.href = URL.createObjectURL(blob);\n  a.download = `mmhd_blind_ratings_${safeName}.json`;\n  a.click();\n}\n\nfunction importRatings(ev) {\n  const f = ev.target.files[0];\n  if (!f) return;\n  const reader = new FileReader();\n  reader.onload = () => {\n    try {\n      const obj = JSON.parse(reader.result);\n      if (obj.rater_name) document.getElementById("raterName").value = obj.rater_name;\n      ratings = {};\n      (obj.ratings || []).forEach(r => {\n        if (r.sample_id) {\n          ratings[r.sample_id] = {\n            cultural_accuracy_1_5: r.cultural_accuracy_1_5,\n            counterfactual_validity_1_5: r.counterfactual_validity_1_5,\n            cross_modal_grounding_1_5: r.cross_modal_grounding_1_5,\n            note: r.note || ""\n          };\n        }\n      });\n      persist();\n      renderScene();\n      alert(`Loaded ${countCompleted()} completed ratings for ${obj.rater_name || "rater"}.`);\n    } catch (err) {\n      alert("Invalid JSON file: " + err.message);\n    }\n  };\n  reader.readAsText(f);\n}\n\n(function init() {\n  buildPills();\n  const nav = document.getElementById("dotNav");\n  SCENES.forEach((_, i) => {\n    const d = document.createElement("button");\n    d.type = "button";\n    d.className = "dot";\n    d.textContent = i + 1;\n    d.onclick = () => { idx = i; renderScene(); };\n    nav.appendChild(d);\n  });\n\n  const nameBox = document.getElementById("raterName");\n  const lastRater = localStorage.getItem("mmhd_blind_last_rater") || "";\n  if (lastRater) nameBox.value = lastRater;\n  nameBox.addEventListener("change", () => {\n    localStorage.setItem("mmhd_blind_last_rater", nameBox.value.trim());\n    loadSaved();\n    renderScene();\n  });\n\n  loadSaved();\n  renderScene();\n})();\n\ndocument.addEventListener("keydown", (e) => {\n  const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();\n  if (tag === "input" || tag === "textarea") return;\n\n  if (e.key >= "1" && e.key <= "5") {\n    e.preventDefault();\n    setScore(FIELDS[activeCrit], parseInt(e.key, 10), activeCrit);\n  } else if (e.key === "ArrowRight" || e.key === "Enter") {\n    e.preventDefault();\n    go(1);\n  } else if (e.key === "ArrowLeft") {\n    e.preventDefault();\n    go(-1);\n  } else if (e.key === " ") {\n    const ap = document.getElementById("audioPlayer");\n    if (ap && ap.src) {\n      e.preventDefault();\n      if (ap.paused) ap.play(); else ap.pause();\n    }\n  }\n});\n</script>\n</body>\n</html>\n'

def build_html_pack(csv_path: Path, out_html: Path, max_img_width: int, no_audio: bool) -> None:
    root = Path(".").resolve()
    img_map, aud_map, ocr_map = build_media_index(root)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No rows found in {csv_path}")

    scenes_payload = []
    imgs_found = 0
    auds_found = 0

    for row in rows:
        sid = (row.get("sample_id") or "").strip()
        vid = (row.get("video_id") or "").strip()
        if not sid:
            continue

        img_paths = img_map.get(sid)
        aud_path = aud_map.get(sid)
        if not img_paths or (not no_audio and not aud_path):
            fb_imgs, fb_aud = fallback_find_media(root, vid, sid)
            if not img_paths:
                img_paths = fb_imgs
            if not aud_path:
                aud_path = fb_aud

        encoded_imgs = []
        for ip in (img_paths or [])[:2]:
            if ip.exists():
                encoded_imgs.append(encode_image_data_uri(ip, max_width=max_img_width))
        if encoded_imgs:
            imgs_found += 1

        encoded_aud = ""
        if not no_audio and aud_path and aud_path.exists():
            encoded_aud = encode_audio_data_uri(aud_path)
            auds_found += 1

        # STRICTLY BLIND PAYLOAD: automated 1-5 scores & confidence are intentionally omitted!
        scenes_payload.append({
            "sample_id": sid,
            "video_id": vid,
            "text": unwrap_text(row.get("text")),
            "ocr": ocr_map.get(sid, ""),
            "explanation": (row.get("explanation") or "").strip(),
            "counterfactual_reasoning": (row.get("counterfactual_reasoning") or "").strip(),
            "images": encoded_imgs,
            "audio": encoded_aud,
        })

    safe_json = json.dumps(scenes_payload, ensure_ascii=False).replace("</", "<\\/")
    html_out = HTML_TEMPLATE.replace("__SCENES_JSON__", safe_json)
    out_html.write_text(html_out, encoding="utf-8")

    size_mb = out_html.stat().st_size / (1024 * 1024)
    print("\n" + "=" * 68)
    print(f"BUILT PORTABLE BLIND RATER PACK: {out_html} ({size_mb:.2f} MB)")
    print("=" * 68)
    print(f"  Scenes packed        : {len(scenes_payload)}")
    print(f"  Scenes with keyframes: {imgs_found} / {len(scenes_payload)}")
    print(f"  Scenes with audio    : {auds_found} / {len(scenes_payload)}")
    print("  Automated scores     : STRIPPED (100% blind)")
    print("\nHow to run with your friend (ZERO install needed on their end):")
    print(f"  1. Send '{out_html.name}' to your friend via WhatsApp / Drive.")
    print("  2. Both of you double-click it in Chrome/Edge/Safari (PC or phone),")
    print("     enter your name, rate all 50 scenes (~12 min), and click")
    print("     'Download Ratings (.json)'.")
    print("  3. Put both downloaded .json files in this folder and run:")
    print("     python build_blind_rater.py --score mmhd_blind_ratings_Rater1.json mmhd_blind_ratings_Rater2.json")


def ordinal_krippendorff_alpha(r1: list[int], r2: list[int], levels: tuple[int, ...] = (1, 2, 3, 4, 5)) -> float:
    """Exact Krippendorff's alpha for ordinal scale (2 raters, complete paired units)."""
    n = len(r1)
    if n == 0:
        return float("nan")
    K = len(levels)
    idx_of = {v: i for i, v in enumerate(levels)}

    O = [[0.0] * K for _ in range(K)]
    for a, b in zip(r1, r2):
        ia, ib = idx_of[a], idx_of[b]
        O[ia][ib] += 1.0
        O[ib][ia] += 1.0

    nc = [sum(O[i]) for i in range(K)]
    total = sum(nc)
    if total <= 1:
        return float("nan")

    def delta2(i: int, j: int) -> float:
        if i == j:
            return 0.0
        lo, hi = (i, j) if i < j else (j, i)
        s = sum(nc[g] for g in range(lo, hi + 1)) - 0.5 * (nc[lo] + nc[hi])
        return s * s

    Do = 0.0
    De = 0.0
    for i in range(K):
        for j in range(K):
            if i != j:
                d2 = delta2(i, j)
                Do += O[i][j] * d2
                De += nc[i] * nc[j] * d2

    if De == 0.0:
        return 1.0 if Do == 0.0 else 0.0
    return 1.0 - (total - 1.0) * (Do / De)


def quadratic_weighted_kappa(r1: list[int], r2: list[int], levels: tuple[int, ...] = (1, 2, 3, 4, 5)) -> float:
    n = len(r1)
    if n == 0:
        return float("nan")
    K = len(levels)
    idx_of = {v: i for i, v in enumerate(levels)}
    O = [[0.0] * K for _ in range(K)]
    h1 = [0.0] * K
    h2 = [0.0] * K
    for a, b in zip(r1, r2):
        ia, ib = idx_of[a], idx_of[b]
        O[ia][ib] += 1.0
        h1[ia] += 1.0
        h2[ib] += 1.0

    num = 0.0
    den = 0.0
    for i in range(K):
        for j in range(K):
            w = ((i - j) ** 2) / ((K - 1) ** 2)
            Eij = (h1[i] * h2[j]) / n
            num += w * O[i][j]
            den += w * Eij
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - (num / den)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
    return m, math.sqrt(var)


def load_rater_json(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    name = obj.get("rater_name") or path.stem
    mp = {}
    for row in obj.get("ratings", []):
        sid = row.get("sample_id")
        if sid:
            mp[sid] = row
    return name, mp


def score_raters(paths: list[Path], out_summary: Path) -> None:
    if len(paths) < 1 or len(paths) > 2:
        raise ValueError("Pass 1 or 2 rater JSON files to --score.")

    dims = [
        ("cultural_accuracy_1_5", "Cultural & Context Accuracy"),
        ("counterfactual_validity_1_5", "Counterfactual Logic"),
        ("cross_modal_grounding_1_5", "Multimodal Grounding"),
    ]

    r1_name, r1_map = load_rater_json(paths[0])
    r2_name, r2_map = load_rater_json(paths[1]) if len(paths) == 2 else (None, None)

    summary: dict[str, Any] = {
        "rater_1": r1_name,
        "rater_2": r2_name,
        "dimensions": {},
    }

    print("\n" + "=" * 72)
    print(f"MMHD BLIND HUMAN EXPLANATION AUDIT SUMMARY ({r1_name}" + (f" vs. {r2_name})" if r2_name else ")"))
    print("=" * 72)

    for key, label in dims:
        if r2_map is None:
            v1 = [int(r[key]) for r in r1_map.values() if r.get(key) in (1, 2, 3, 4, 5)]
            m1, s1 = mean_sd(v1)
            summary["dimensions"][key] = {"n": len(v1), "mean": round(m1, 2), "sd": round(s1, 2)}
            print(f"  {label:<28} (N={len(v1)}): {m1:.2f} +/- {s1:.2f}")
        else:
            common = sorted(set(r1_map) & set(r2_map))
            p1, p2 = [], []
            for sid in common:
                a, b = r1_map[sid].get(key), r2_map[sid].get(key)
                if a in (1, 2, 3, 4, 5) and b in (1, 2, 3, 4, 5):
                    p1.append(int(a))
                    p2.append(int(b))
            m1, s1 = mean_sd(p1)
            m2, s2 = mean_sd(p2)
            pooled = [(a + b) / 2.0 for a, b in zip(p1, p2)]
            mp, sp = mean_sd(pooled)
            exact_pct = 100.0 * sum(1 for a, b in zip(p1, p2) if a == b) / len(p1)
            within1_pct = 100.0 * sum(1 for a, b in zip(p1, p2) if abs(a - b) <= 1) / len(p1)
            alpha = ordinal_krippendorff_alpha(p1, p2)
            qwk = quadratic_weighted_kappa(p1, p2)
            summary["dimensions"][key] = {
                "n_paired": len(p1),
                "rater1_mean_sd": [round(m1, 2), round(s1, 2)],
                "rater2_mean_sd": [round(m2, 2), round(s2, 2)],
                "pooled_mean": round(mp, 2),
                "pooled_sd": round(sp, 2),
                "exact_agreement_pct": round(exact_pct, 1),
                "within_1_agreement_pct": round(within1_pct, 1),
                "krippendorff_alpha_ordinal": round(alpha, 4),
                "quadratic_weighted_kappa": round(qwk, 4),
            }
            print(
                f"  {label:<28} (N={len(p1)}): Pooled {mp:.2f} +/- {sp:.2f} | "
                f"alpha={alpha:.3f} | QWK={qwk:.3f} | Within-1={within1_pct:.1f}%"
            )

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON summary -> {out_summary}")

    if r2_map is not None:
        d = summary["dimensions"]
        c = d["cultural_accuracy_1_5"]
        cf = d["counterfactual_validity_1_5"]
        g = d["cross_modal_grounding_1_5"]
        print("\n--- READY-TO-PASTE SECTION V-E SENTENCE ---")
        print(
            f"On a blind 50-scene dual-rater human audit (N={c['n_paired']}), independent raters "
            f"scored explanations at {c['pooled_mean']:.2f} +/- {c['pooled_sd']:.2f} for cultural fit "
            f"(ordinal Krippendorff's alpha={c['krippendorff_alpha_ordinal']:.2f}, "
            f"within-1 agreement {c['within_1_agreement_pct']:.1f}%), "
            f"{cf['pooled_mean']:.2f} +/- {cf['pooled_sd']:.2f} for counterfactual logic "
            f"(alpha={cf['krippendorff_alpha_ordinal']:.2f}, within-1 {cf['within_1_agreement_pct']:.1f}%), "
            f"and {g['pooled_mean']:.2f} +/- {g['pooled_sd']:.2f} for multimodal grounding "
            f"(alpha={g['krippendorff_alpha_ordinal']:.2f}, within-1 {g['within_1_agreement_pct']:.1f}%)."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build portable blind HTML rater pack or score completed rater JSONs.")
    parser.add_argument("--csv", type=str, default=None, help="Path to cfms_human_eval_50.csv (auto-detected if omitted)")
    parser.add_argument("--out", type=str, default="MMHD_Blind_Rater_Pack.html", help="Output standalone HTML path")
    parser.add_argument("--max-width", type=int, default=440, help="Max keyframe width in px (keeps HTML compact)")
    parser.add_argument("--no-audio", action="store_true", help="Skip embedding audio (makes HTML < 2 MB)")
    parser.add_argument("--score", nargs="+", type=str, default=None, help="Score 1 or 2 exported rater JSON files")
    parser.add_argument("--summary-out", type=str, default="results/cfms_human_eval_50_dual_rater_summary.json")
    args = parser.parse_args()

    if args.score:
        score_raters([Path(p) for p in args.score], Path(args.summary_out))
    else:
        csv_path = find_eval_csv(args.csv)
        build_html_pack(csv_path, Path(args.out), max_img_width=args.max_width, no_audio=args.no_audio)


if __name__ == "__main__":
    main()
