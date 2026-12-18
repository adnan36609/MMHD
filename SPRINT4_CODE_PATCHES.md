# Sprint 4 Code Sync & Patch Guide (`src/` Hardening)

This guide lists the **three surgical fixes** that keep your live GitHub codebase 100% consistent with the locked 8-page camera-ready paper (`MMHD_Research_Paper_CameraReady.pdf`) and `results/paper_final_locked.json`.

All shared helpers now live in **`src/text_utils.py`** so you never duplicate parsing or calibration logic across scripts.

---

## Patch 1 — `src/cultural_rag.py` (Clean Dict-String Unwrapping Before TF-IDF)

**Why it matters:** Some scene transcripts/OCR rows are serialized as Python dict strings (`"{'status': 'success', 'value': '...'}"`). Feeding them raw into `TfidfVectorizer` injects `"status"`, `"success"`, and `"value"` tokens into cosine search. Unwrapping them reproduces the exact paper-locked clean KB coverage (**72.60%** corpus / **87.31%** non-empty / median top-1 cosine **0.2051**).

**Minimal change in `src/cultural_rag.py`:**
```python
from src.text_utils import build_clean_rag_query, unwrap_modality_text

# Inside your retrieve(text, ocr_text="", top_k=3) method, replace raw concatenation with:
query = build_clean_rag_query(text, ocr_text)
if not query:
    return []
```

---

## Patch 2 — `src/mllm_pipeline.py` (Explicit Missing-Stream Masking + Clean Prompting + UTF-8-SIG)

**Why it matters:** Ensures Stage 3 explicit masking and Stage 8 prompt construction match Section III–IV of the paper:
1. Unwrap `text` and `ocr` before constructing the Stage-7 RAG query and Stage-8 prompt.
2. Mark absent streams explicitly (`[MISSING / MASKED: transcript]`) instead of empty strings or raw dict reprs.
3. Read JSON / JSONL checkpoints with `encoding="utf-8-sig"` (Windows-safe) and keep temperature locked at `0.2`.

**Minimal change in `src/mllm_pipeline.py`:**
```python
from src.text_utils import format_masked_stream, unwrap_modality_text

# Where Stage 8 extracts text_val / ocr_val from modalities:
text_val = format_masked_stream(modalities.get("text", {}).get("value", ""), "transcript")
ocr_val = format_masked_stream(modalities.get("ocr", {}).get("value", ""), "ocr")

# When passing text to Stage-7 Cultural RAG:
rag_text = unwrap_modality_text(modalities.get("text", {}).get("value", ""))
rag_ocr = unwrap_modality_text(modalities.get("ocr", {}).get("value", ""))
```

---

## Patch 3 — `src/evaluate_proposed_540.py` (Checkpoint Deduplication + Paper-Aligned Reporting)

**Why it matters:**
1. Uses `load_jsonl_dedup()` so interrupted/retried runs never double-count a `sample_id` across `proposed_540_predictions.jsonl` and `proposed_7289_predictions.jsonl`.
2. Removes stale v0.1/v0.9 phrasing (specifically `"Human Inter-Annotator Agreement Ceiling"` $\rightarrow$ `"Human Consistency Baseline (61.00%, kappa=0.2383)"`).
3. Clearly labels the script's output as **Raw Zero-Shot MLLM Inference (Stages 8–11: 59.63% Acc / 50.30% Macro F1 / 0.5601 AUC)** and points readers to `src/run_paper_final_locked.py` for **Stage-12 5-Fold GroupKFold Meta-Stacker** results (**65.37% Acc / 62.43% Macro F1 / 0.6862–0.6965 AUC**).

**Minimal change in `src/evaluate_proposed_540.py`:**
```python
from src.text_utils import load_jsonl_dedup

# Replace custom JSONL loader calls with:
existing_540 = load_jsonl_dedup(RESULTS_DIR / "proposed_540_predictions.jsonl")
existing_7289 = load_jsonl_dedup(RESULTS_DIR / "proposed_7289_predictions.jsonl")
```
And in any generated Markdown summary header inside `src/evaluate_proposed_540.py`:
- Replace `"Human Annotator Ceiling"` / `"Human Inter-Annotator Agreement Ceiling"` with `"Human Consistency Baseline (N=100, kappa=0.2383)"`.
- Note explicitly: *"Raw Stage 8–11 zero-shot MLLM metrics; run `python src/run_paper_final_locked.py` for calibrated 5-fold GroupKFold Stage-12 results."*

---

## Safe Verification Before `git push`

Run the included audit script from `C:\Users\adnan\Desktop\MMHD`:
```powershell
python apply_sprint4_sync.py --check
```
To auto-fix stale `"Ceiling"` wording and UTF-8 encoding safely (with automatic `.bak` backups and AST syntax validation):
```powershell
python apply_sprint4_sync.py --apply
```
