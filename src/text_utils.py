"""
MMHD Shared Text, Masking, Calibration & Selective Abstention Utilities
=======================================================================
Centralizes the four paper-locked invariants across `src/cultural_rag.py`,
`src/mllm_pipeline.py`, and `src/evaluate_proposed_540.py`:
  1. Clean unwrapping of dict-string transcripts/OCR (prevents TF-IDF token pollution).
  2. Explicit missing-stream masking (zero synthetic modality fabrication).
  3. Deduplicated UTF-8-SIG JSONL loading (Windows-safe checkpoint recovery).
  4. Fold-isolated Bayes prior-shift calibration (Saerens et al., 2002) and
     class-balanced selective abstention (fixes global-margin Macro-F1 collapse).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np


_DICT_VALUE_RE = re.compile(r"""['"]value['"]\s*:\s*(['"])(.*?)\1""", re.DOTALL)


def unwrap_modality_text(val: Any) -> str:
    """Unwrap raw strings or serialized modality dicts like `{'status': 'success', 'value': '...'}`."""
    if val is None:
        return ""
    if isinstance(val, dict):
        return str(val.get("value", "") or "").strip()
    if isinstance(val, (list, tuple)):
        return " ".join(unwrap_modality_text(x) for x in val if x is not None).strip()

    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "n/a"}:
        return ""

    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return str(parsed.get("value", "") or "").strip()
            if isinstance(parsed, list):
                return " ".join(unwrap_modality_text(x) for x in parsed if x is not None).strip()
        except Exception:
            m = _DICT_VALUE_RE.search(s)
            if m:
                return m.group(2).strip()
    return s


def build_clean_rag_query(text: Any, ocr_text: Any = "") -> str:
    """Combine cleanly unwrapped speech transcript and EasyOCR overlay for Stage-7 RAG."""
    t_clean = unwrap_modality_text(text)
    o_clean = unwrap_modality_text(ocr_text)
    return f"{t_clean} {o_clean}".strip()


def format_masked_stream(val: Any, stream_name: str = "stream") -> str:
    """Return clean text or an explicit missing-stream mask token (Stage 3)."""
    cleaned = unwrap_modality_text(val)
    if not cleaned:
        return f"[MISSING / MASKED: {stream_name}]"
    return cleaned


def load_jsonl_dedup(path: str | Path, key: str = "sample_id") -> dict[str, dict[str, Any]]:
    """
    Read a JSONL checkpoint safely with UTF-8-SIG encoding and deduplicate by `key`,
    retaining the latest valid record if a scene was retried across interrupted runs.
    """
    p = Path(path)
    records: dict[str, dict[str, Any]] = {}
    if not p.exists():
        return records
    with p.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get(key):
                records[str(obj[key])] = obj
    return records


def apply_bayes_prior_shift(
    probs: Sequence[float] | np.ndarray,
    pi_source: float,
    pi_target: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Closed-form Bayes prior-shift calibration (Saerens et al., 2002; Paper Eq. 6).
    Compute `pi_source` and `pi_target` strictly inside each training fold to preserve
    zero-leakage GroupKFold and OOD validity.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    ps = float(np.clip(pi_source, eps, 1.0 - eps))
    pt = float(np.clip(pi_target, eps, 1.0 - eps))
    r1 = pt / ps
    r0 = (1.0 - pt) / (1.0 - ps)
    num = p * r1
    den = num + (1.0 - p) * r0
    return num / np.maximum(den, eps)


def select_class_balanced_indices(
    probs: Sequence[float] | np.ndarray,
    coverage: float,
    threshold: float = 0.50,
) -> np.ndarray:
    """
    Class-balanced selective abstention (Paper Eq. 5).
    Retains the top-`coverage` fraction of highest-margin predictions WITHIN each predicted
    class independently, preventing the majority-class Macro-F1 collapse caused by global
    confidence deferral.
    """
    p = np.asarray(probs, dtype=np.float64)
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    margin = np.abs(p - threshold)
    preds = (p >= threshold).astype(int)

    kept: list[int] = []
    for cls in (0, 1):
        cls_idx = np.where(preds == cls)[0]
        if len(cls_idx) == 0:
            continue
        k = max(1, int(round(len(cls_idx) * coverage)))
        order = cls_idx[np.argsort(-margin[cls_idx])]
        kept.extend(order[:k].tolist())
    return np.array(sorted(kept), dtype=int)
