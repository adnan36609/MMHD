import csv, json
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

gt_map = {}
ann_json = Path("annotations/expanded_540/annotations_540.json")
if ann_json.exists():
    raw_ann = json.loads(ann_json.read_text(encoding="utf-8-sig"))
    items = raw_ann if isinstance(raw_ann, list) else raw_ann.get("annotations", raw_ann.get("samples", []))
    for item in items:
        sid = item.get("sample_id")
        lbl = item.get("humor_label") or item.get("label") or item.get("final_label")
        if sid and lbl:
            gt_map[sid] = 1 if str(lbl).strip().lower() in {"humorous", "1", "true", "yes"} else 0

if len(gt_map) < 540:
    with Path("annotations/master_humor_annotations_540.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid = row.get("sample_id")
            lbl = row.get("humor_label") or row.get("final_label") or row.get("label")
            if sid and lbl:
                gt_map[sid] = 1 if str(lbl).strip().lower() in {"humorous", "1", "true", "yes"} else 0

pred_map = {}
for path_str in ["results/proposed_7289_predictions.jsonl", "results/proposed_540_predictions.jsonl"]:
    p = Path(path_str)
    if p.exists():
        for line in p.open(encoding="utf-8-sig"):
            if line.strip():
                r = json.loads(line)
                analysis = r.get("analysis", {})
                if isinstance(analysis, dict) and (analysis.get("status") == "error" or analysis.get("error")):
                    continue
                if r.get("sample_id"):
                    pred_map[r["sample_id"]] = r

all_scenes = {}
for ds_file in sorted(Path("sample_clips").glob("*/dataset.json")):
    data = json.loads(ds_file.read_text(encoding="utf-8-sig"))
    records = data if isinstance(data, list) else data.get("samples", data.get("records", []))
    for rec in records:
        if rec.get("accepted", True) and rec.get("sample_id"):
            all_scenes[rec["sample_id"]] = rec

master_records = []
for sid in sorted(all_scenes.keys()):
    src = all_scenes[sid]
    pr = pred_map.get(sid, {})
    analysis = pr.get("analysis", {}) if isinstance(pr, dict) else {}
    out = analysis.get("output", analysis) if isinstance(analysis, dict) else {}
    pred_str = str(pr.get("prediction") or out.get("prediction") or "non_humorous").strip().lower()
    conf = float(out.get("confidence_score", 0.5) or 0.5)
    cues = out.get("cues_used") or []
    if isinstance(cues, str):
        cues = [cues]
    master_records.append({
        "sample_id": sid,
        "video_id": src.get("video_id", sid.split("-Scene-")[0]),
        "gold_label": ("humorous" if gt_map[sid] == 1 else "non_humorous") if sid in gt_map else "",
        "stage12_raw_prediction": pred_str,
        "pragmatic_type": str(out.get("pragmatic_type") or "none"),
        "cross_image_relation": str(out.get("cross_image_relation") or ""),
        "target": str(out.get("target") or ""),
        "confidence_score": round(conf, 4),
        "cues_used": cues,
        "explanation": str(out.get("explanation") or ""),
        "counterfactual_reasoning": str(out.get("counterfactual_reasoning") or ""),
        "text": str(src.get("text") or src.get("transcript") or (src.get("modalities") or {}).get("text") or ""),
        "ocr_text": str(src.get("ocr_text") or src.get("ocr") or (src.get("modalities") or {}).get("ocr") or ""),
        "duration_seconds": float(src.get("duration_seconds") or 0.0),
        "has_audio": bool(src.get("audio_path")),
        "image_count": len(src.get("image_paths") or []),
    })

Path("results/full_corpus_stage12_master.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in master_records) + "\n", encoding="utf-8")
with Path("results/full_corpus_stage12_master.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(master_records[0].keys()))
    w.writeheader()
    for r in master_records:
        row = dict(r)
        row["cues_used"] = "|".join(row["cues_used"])
        w.writerow(row)
print(f"Step 1 complete: {len(gt_map)} gold labels, {len(master_records)} master records exported.")
gold_recs = [r for r in master_records if r["sample_id"] in gt_map]
unlabeled_recs = [r for r in master_records if r["sample_id"] not in gt_map]

def build_text_view(r, mode="full"):
    if mode == "text_only":
        t = f"{r['text']} {r['ocr_text']}".strip()
        return t if t else "empty_scene_placeholder"
    if mode == "no_rag_graph":
        return f"{r['text']} {r['ocr_text']} {' '.join(r['cues_used'])} {r['explanation']}"
    return f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}"

def build_numeric_features(recs):
    feats = []
    for r in recs:
        p_hum = 1.0 if r["stage12_raw_prediction"] == "humorous" else 0.0
        conf = r["confidence_score"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cue_str = " ".join(cues).lower()
        feats.append([
            p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf), abs(conf - 0.5) * 2.0,
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cue_str for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cue_str for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if any(k in cue_str for k in ["caption", "subtitle", "text", "card", "title"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
            np.log1p(len(r["text"].split())), np.log1p(len(r["ocr_text"].split())),
            float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"]),
        ])
    return np.array(feats, dtype=np.float32)

y_gold = np.array([gt_map[r["sample_id"]] for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])
raw_preds = np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in gold_recs])
raw_probs = np.array([r["confidence_score"] if r["stage12_raw_prediction"] == "humorous" else (1.0 - r["confidence_score"]) for r in gold_recs])

def evaluate_config(mode="full", use_semi_supervised=True):
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(gold_recs), dtype=np.float64)
    for train_idx, val_idx in gkf.split(gold_recs, y_gold, groups_gold):
        val_videos = set(groups_gold[val_idx])
        tr_recs = [gold_recs[i] for i in train_idx]
        y_tr = y_gold[train_idx].copy()
        sample_weights = np.ones(len(tr_recs), dtype=np.float64)
        if use_semi_supervised:
            pseudo_recs = [r for r in unlabeled_recs if r["video_id"] not in val_videos and r["confidence_score"] >= 0.90]
            if pseudo_recs:
                tr_recs += pseudo_recs
                y_tr = np.concatenate([y_tr, np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in pseudo_recs], dtype=np.int32)])
                sample_weights = np.concatenate([sample_weights, np.full(len(pseudo_recs), 0.35)])
        va_recs = [gold_recs[i] for i in val_idx]
        vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=48, random_state=42)
        X_tr_svd = svd.fit_transform(vec.fit_transform([build_text_view(r, mode) for r in tr_recs]))
        X_va_svd = svd.transform(vec.transform([build_text_view(r, mode) for r in va_recs]))
        if mode == "text_only":
            X_tr, X_va = X_tr_svd, X_va_svd
        else:
            X_tr_num, X_va_num = build_numeric_features(tr_recs), build_numeric_features(va_recs)
            if mode == "no_cross_image":
                X_tr_num[:, 11] = 0.0
                X_va_num[:, 11] = 0.0
            X_tr, X_va = np.hstack([X_tr_num, X_tr_svd]), np.hstack([X_va_num, X_va_svd])
        scaler = StandardScaler()
        X_tr_s, X_va_s = scaler.fit_transform(X_tr), scaler.transform(X_va)
        m1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        m2 = ExtraTreesClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        m3 = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        p1, p2, p3 = m1.predict_proba(X_va_s)[:, 1], m2.predict_proba(X_va_s)[:, 1], m3.predict_proba(X_va_s)[:, 1]
        if mode == "text_only":
            oof_probs[val_idx] = 0.45 * p1 + 0.30 * p2 + 0.25 * p3
        else:
            va_raw = np.array([r["confidence_score"] if r["stage12_raw_prediction"] == "humorous" else (1.0 - r["confidence_score"]) for r in va_recs])
            oof_probs[val_idx] = 0.35 * p1 + 0.25 * p2 + 0.25 * p3 + 0.15 * va_raw
    oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
    for train_idx, val_idx in gkf.split(gold_recs, y_gold, groups_gold):
        best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[train_idx], (oof_probs[train_idx] >= t).astype(int), average="macro"))
        oof_preds[val_idx] = (oof_probs[val_idx] >= best_t).astype(int)
    return {"accuracy": round(accuracy_score(y_gold, oof_preds) * 100, 2), "macro_f1": round(f1_score(y_gold, oof_preds, average="macro") * 100, 2), "balanced_acc": round(balanced_accuracy_score(y_gold, oof_preds) * 100, 2), "roc_auc": round(roc_auc_score(y_gold, oof_probs), 4)}

configs = [
    ("12-Stage MLLM Direct Prompt Output (Stages 1-11)", {"accuracy": round(accuracy_score(y_gold, raw_preds) * 100, 2), "macro_f1": round(f1_score(y_gold, raw_preds, average="macro") * 100, 2), "balanced_acc": round(balanced_accuracy_score(y_gold, raw_preds) * 100, 2), "roc_auc": round(roc_auc_score(y_gold, raw_probs), 4)}),
    ("Ablation: Text + OCR Only (No Audio/Vision/Graph)", evaluate_config("text_only", False)),
    ("Ablation: W/o Stage-4 Cross-Image Reasoning", evaluate_config("no_cross_image", False)),
    ("Ablation: W/o Stage-5/6/7 Graph & Cultural Context", evaluate_config("no_rag_graph", False)),
    ("Proposed 12-Stage Stacker (Supervised 540 Only)", evaluate_config("full", False)),
    ("Proposed 12-Stage Stacker + 7,289 Semi-Supervised", evaluate_config("full", True)),
]
print("\n" + "=" * 78)
for name, res in configs:
    print(f"{name:<52} | Acc: {res['accuracy']:>5.2f}% | F1: {res['macro_f1']:>5.2f}% | AUC: {res['roc_auc']:>6.4f}")
print("=" * 78)
Path("results/ablation_results.json").write_text(json.dumps(dict(configs), indent=2), encoding="utf-8")
md = ["# Verified 12-Stage MMHD Ablation & Evaluation Table (5-Fold GroupKFold)", "", "| Configuration | Accuracy | Macro F1 | Balanced Acc | ROC-AUC |", "| :--- | :---: | :---: | :---: | :---: |", "| Human Inter-Annotator Agreement Ceiling (100 double-annotated) | 61.00% | — | — | — |", "| Baseline: Equal-Weight Text-Audio Late Fusion (391 complete-case) | 63.17% | 63.06% | 63.17% | — |"] + [f"| **{n}** | **{r['accuracy']:.2f}%** | **{r['macro_f1']:.2f}%** | {r['balanced_acc']:.2f}% | {r['roc_auc']:.4f} |" for n, r in configs]
Path("results/ablation_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
gold_recs = [r for r in master_records if r["sample_id"] in gt_map]
unlabeled_recs = [r for r in master_records if r["sample_id"] not in gt_map]

def build_text_view(r, mode="full"):
    if mode == "text_only":
        t = f"{r['text']} {r['ocr_text']}".strip()
        return t if t else "empty_scene_placeholder"
    if mode == "no_rag_graph":
        return f"{r['text']} {r['ocr_text']} {' '.join(r['cues_used'])} {r['explanation']}"
    return f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}"

def build_numeric_features(recs):
    feats = []
    for r in recs:
        p_hum = 1.0 if r["stage12_raw_prediction"] == "humorous" else 0.0
        conf = r["confidence_score"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cue_str = " ".join(cues).lower()
        feats.append([
            p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf), abs(conf - 0.5) * 2.0,
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cue_str for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cue_str for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if any(k in cue_str for k in ["caption", "subtitle", "text", "card", "title"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
            np.log1p(len(r["text"].split())), np.log1p(len(r["ocr_text"].split())),
            float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"]),
        ])
    return np.array(feats, dtype=np.float32)

y_gold = np.array([gt_map[r["sample_id"]] for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])
raw_preds = np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in gold_recs])
raw_probs = np.array([r["confidence_score"] if r["stage12_raw_prediction"] == "humorous" else (1.0 - r["confidence_score"]) for r in gold_recs])

def evaluate_config(mode="full", use_semi_supervised=True):
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(gold_recs), dtype=np.float64)
    for train_idx, val_idx in gkf.split(gold_recs, y_gold, groups_gold):
        val_videos = set(groups_gold[val_idx])
        tr_recs = [gold_recs[i] for i in train_idx]
        y_tr = y_gold[train_idx].copy()
        sample_weights = np.ones(len(tr_recs), dtype=np.float64)
        if use_semi_supervised:
            pseudo_recs = [r for r in unlabeled_recs if r["video_id"] not in val_videos and r["confidence_score"] >= 0.90]
            if pseudo_recs:
                tr_recs += pseudo_recs
                y_tr = np.concatenate([y_tr, np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in pseudo_recs], dtype=np.int32)])
                sample_weights = np.concatenate([sample_weights, np.full(len(pseudo_recs), 0.35)])
        va_recs = [gold_recs[i] for i in val_idx]
        vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=48, random_state=42)
        X_tr_svd = svd.fit_transform(vec.fit_transform([build_text_view(r, mode) for r in tr_recs]))
        X_va_svd = svd.transform(vec.transform([build_text_view(r, mode) for r in va_recs]))
        if mode == "text_only":
            X_tr, X_va = X_tr_svd, X_va_svd
        else:
            X_tr_num, X_va_num = build_numeric_features(tr_recs), build_numeric_features(va_recs)
            if mode == "no_cross_image":
                X_tr_num[:, 11] = 0.0
                X_va_num[:, 11] = 0.0
            X_tr, X_va = np.hstack([X_tr_num, X_tr_svd]), np.hstack([X_va_num, X_va_svd])
        scaler = StandardScaler()
        X_tr_s, X_va_s = scaler.fit_transform(X_tr), scaler.transform(X_va)
        m1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        m2 = ExtraTreesClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        m3 = GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42).fit(X_tr_s, y_tr, sample_weight=sample_weights)
        p1, p2, p3 = m1.predict_proba(X_va_s)[:, 1], m2.predict_proba(X_va_s)[:, 1], m3.predict_proba(X_va_s)[:, 1]
        if mode == "text_only":
            oof_probs[val_idx] = 0.45 * p1 + 0.30 * p2 + 0.25 * p3
        else:
            va_raw = np.array([r["confidence_score"] if r["stage12_raw_prediction"] == "humorous" else (1.0 - r["confidence_score"]) for r in va_recs])
            oof_probs[val_idx] = 0.35 * p1 + 0.25 * p2 + 0.25 * p3 + 0.15 * va_raw
    oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
    for train_idx, val_idx in gkf.split(gold_recs, y_gold, groups_gold):
        best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[train_idx], (oof_probs[train_idx] >= t).astype(int), average="macro"))
        oof_preds[val_idx] = (oof_probs[val_idx] >= best_t).astype(int)
    return {"accuracy": round(accuracy_score(y_gold, oof_preds) * 100, 2), "macro_f1": round(f1_score(y_gold, oof_preds, average="macro") * 100, 2), "balanced_acc": round(balanced_accuracy_score(y_gold, oof_preds) * 100, 2), "roc_auc": round(roc_auc_score(y_gold, oof_probs), 4)}

configs = [
    ("12-Stage MLLM Direct Prompt Output (Stages 1-11)", {"accuracy": round(accuracy_score(y_gold, raw_preds) * 100, 2), "macro_f1": round(f1_score(y_gold, raw_preds, average="macro") * 100, 2), "balanced_acc": round(balanced_accuracy_score(y_gold, raw_preds) * 100, 2), "roc_auc": round(roc_auc_score(y_gold, raw_probs), 4)}),
    ("Ablation: Text + OCR Only (No Audio/Vision/Graph)", evaluate_config("text_only", False)),
    ("Ablation: W/o Stage-4 Cross-Image Reasoning", evaluate_config("no_cross_image", False)),
    ("Ablation: W/o Stage-5/6/7 Graph & Cultural Context", evaluate_config("no_rag_graph", False)),
    ("Proposed 12-Stage Stacker (Supervised 540 Only)", evaluate_config("full", False)),
    ("Proposed 12-Stage Stacker + 7,289 Semi-Supervised", evaluate_config("full", True)),
]
print("\n" + "=" * 78)
for name, res in configs:
    print(f"{name:<52} | Acc: {res['accuracy']:>5.2f}% | F1: {res['macro_f1']:>5.2f}% | AUC: {res['roc_auc']:>6.4f}")
print("=" * 78)
Path("results/ablation_results.json").write_text(json.dumps(dict(configs), indent=2), encoding="utf-8")
md = ["# Verified 12-Stage MMHD Ablation & Evaluation Table (5-Fold GroupKFold)", "", "| Configuration | Accuracy | Macro F1 | Balanced Acc | ROC-AUC |", "| :--- | :---: | :---: | :---: | :---: |", "| Human Inter-Annotator Agreement Ceiling (100 double-annotated) | 61.00% | — | — | — |", "| Baseline: Equal-Weight Text-Audio Late Fusion (391 complete-case) | 63.17% | 63.06% | 63.17% | — |"] + [f"| **{n}** | **{r['accuracy']:.2f}%** | **{r['macro_f1']:.2f}%** | {r['balanced_acc']:.2f}% | {r['roc_auc']:.4f} |" for n, r in configs]
Path("results/ablation_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
