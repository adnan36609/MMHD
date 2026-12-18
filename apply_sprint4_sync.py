#!/usr/bin/env python3
r"""
MMHD Sprint 4 GitHub Sync Verifier & Safe Patcher
=================================================
Run inside your MMHD repo root (C:\Users\adnan\Desktop\MMHD):
  - Check mode (read-only audit):  python apply_sprint4_sync.py --check
  - Apply safe text/UTF-8 fixes :  python apply_sprint4_sync.py --apply

Guarantees:
  * Creates `.bak` backups before modifying any `.py` file.
  * Runs Python `ast.parse()` on every modified file; rolls back immediately on any syntax error.
  * Audits README.md, src/, and .gitignore against the locked camera-ready paper numbers.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path


STALE_PATTERNS = [
    ("Human Inter-Annotator Agreement Ceiling", "Human Consistency Baseline (N=100, kappa=0.2383)"),
    ("Human Annotator Ceiling", "Human Consistency Baseline (N=100, kappa=0.2383)"),
    ("71.67%", "80.79% (locked Stage-11 counterfactual completeness)"),
    ("71.94%", "80.92% (locked Stage-11 explanation completeness)"),
]

REQUIRED_README_NUMBERS = [
    "7,289",
    "540",
    "61.00%",
    "0.2383",
    "65.37",
    "62.43",
    "0.6862",
    "0.6965",
    "0.00027",
    "75.00%",
    "70.32%",
    "0.7554",
    "73.26",
    "0.7733",
    "64.44",
    "73.53",
    "0.7265",
    "0.7077",
    "80.92%",
    "80.79%",
]


def test_text_utils() -> bool:
    sys.path.insert(0, str(Path(".").resolve()))
    try:
        from src.text_utils import (
            unwrap_modality_text,
            build_clean_rag_query,
            format_masked_stream,
            apply_bayes_prior_shift,
            select_class_balanced_indices,
        )
    except Exception as ex:
        print(f"  [FAIL] Could not import src/text_utils.py: {ex}")
        return False

    assert unwrap_modality_text("{'status': 'success', 'value': 'Hello world!'}") == "Hello world!"
    assert unwrap_modality_text({"status": "missing", "value": ""}) == ""
    assert build_clean_rag_query("{'status': 'success', 'value': 'watch'}", "OCR") == "watch OCR"
    assert format_masked_stream("", "transcript") == "[MISSING / MASKED: transcript]"

    cal = apply_bayes_prior_shift([0.58, 0.20, 0.90], pi_source=0.58, pi_target=0.39)
    assert 0.37 < cal[0] < 0.41, f"Unexpected Bayes prior shift output: {cal[0]}"

    idx = select_class_balanced_indices([0.1, 0.2, 0.4, 0.45, 0.55, 0.6, 0.8, 0.95], coverage=0.5)
    assert set(idx.tolist()) == {0, 1, 6, 7}, f"Unexpected class-balanced selection: {idx}"
    print("  [OK] src/text_utils.py unit tests passed (unwrap, masking, Bayes prior, class-balanced abstention).")
    return True


def audit_readme(root: Path) -> bool:
    p = root / "README.md"
    if not p.exists():
        print("  [WARN] README.md not found in repo root.")
        return False
    txt = p.read_text(encoding="utf-8", errors="replace")
    missing = [tok for tok in REQUIRED_README_NUMBERS if tok not in txt]
    stale = [old for old, _ in STALE_PATTERNS if old in txt]
    if missing:
        print(f"  [WARN] README.md missing locked paper metrics: {missing}")
    if stale:
        print(f"  [WARN] README.md still contains stale pre-lock strings: {stale}")
    if not missing and not stale:
        print("  [OK] README.md matches all 20 locked camera-ready metrics with zero stale v0.1/v1.1 contradictions.")
        return True
    return False


def audit_gitignore(root: Path) -> None:
    gi = root / ".gitignore"
    if not gi.exists():
        print("  [WARN] No .gitignore found -- make sure sample_clips/ and large CSV/joblib files are ignored!")
        return
    txt = gi.read_text(encoding="utf-8", errors="replace")
    has_clips = "sample_clips" in txt
    print(f"  [{'OK' if has_clips else 'WARN'}] .gitignore excludes sample_clips/: {has_clips}")


def inspect_or_patch_src(root: Path, apply: bool) -> None:
    targets = [
        root / "src" / "cultural_rag.py",
        root / "src" / "mllm_pipeline.py",
        root / "src" / "evaluate_proposed_540.py",
    ]
    for p in targets:
        if not p.exists():
            print(f"  [SKIP] {p.relative_to(root)} not present in current directory.")
            continue
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        notes = []
        updated = raw

        if p.name == "cultural_rag.py" and "unwrap_modality_text" not in raw and "build_clean_rag_query" not in raw:
            notes.append("Does not yet call unwrap_modality_text()/build_clean_rag_query() -- apply Patch 1 from SPRINT4_CODE_PATCHES.md.")

        if p.name == "mllm_pipeline.py" and "format_masked_stream" not in raw:
            notes.append("Does not yet use format_masked_stream()/unwrap_modality_text() -- apply Patch 2 from SPRINT4_CODE_PATCHES.md.")

        if p.name == "evaluate_proposed_540.py":
            if "Human Inter-Annotator Agreement Ceiling" in updated:
                updated = updated.replace("Human Inter-Annotator Agreement Ceiling", "Human Consistency Baseline (N=100, kappa=0.2383)")
                notes.append("Replaced stale 'Human Inter-Annotator Agreement Ceiling' phrasing.")
            if "Human Annotator Ceiling" in updated:
                updated = updated.replace("Human Annotator Ceiling", "Human Consistency Baseline (N=100, kappa=0.2383)")
                notes.append("Replaced stale 'Human Annotator Ceiling' phrasing.")
            if "load_jsonl_dedup" not in raw:
                notes.append("Optional: switch JSONL loader to load_jsonl_dedup() per Patch 3 in SPRINT4_CODE_PATCHES.md.")

        if apply and updated != raw:
            try:
                ast.parse(updated)
            except SyntaxError as sx:
                print(f"  [ERROR] Refusing to patch {p.name}; AST check failed: {sx}")
                continue
            bak = p.with_suffix(p.suffix + ".bak")
            shutil.copy2(p, bak)
            p.write_text(updated, encoding="utf-8")
            print(f"  [PATCHED] {p.relative_to(root)} (backup saved at {bak.name})")

        if notes:
            for n in notes:
                print(f"  [INFO] {p.name}: {n}")
        else:
            print(f"  [OK] {p.name} looks aligned.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MMHD Sprint 4 Repo Sync Checker & Safe Patcher")
    parser.add_argument("--check", action="store_true", help="Run read-only audit (default)")
    parser.add_argument("--apply", action="store_true", help="Apply safe, AST-verified text fixes with .bak backups")
    args = parser.parse_args()

    root = Path(".").resolve()
    print("=" * 68)
    print(f"MMHD Sprint 4 Sync Audit -- {root}")
    print("=" * 68)
    ok_utils = test_text_utils()
    ok_readme = audit_readme(root)
    audit_gitignore(root)
    inspect_or_patch_src(root, apply=args.apply)
    print("=" * 68)
    print("Status:", "READY TO COMMIT & PUSH" if (ok_utils and ok_readme) else "ACTION ITEMS ABOVE")


if __name__ == "__main__":
    main()
