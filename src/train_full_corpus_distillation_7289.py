import csv, json
from pathlib import Path
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

np.random.seed(42)

# 1. Load All 7,289 Master Records
master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]

# 2. Load 14-Dim Acoustic Prosody for All 7,289 Scenes
audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    acols = [c for c in reader.fieldnames if c not in {"sample_id", "video_id", "audio_path", "status"}]
    for row in reader:
        audio_map[row["sample_id"]] = np.array([float(row[c] or 0.0) for c in acols], dtype=np.float32)

# Note: Student sees ONLY raw multimodal inputs (Text + OCR + Audio Prosody + Scene Metadata) — NO MLLM leakage!
def get_student_tabular(recs):
    rows = []
    for r in recs:
        sid = r["sample_id"]
        txt = r["text"]
        ocr = r["ocr_text"]
        f = [
            np.log1p(len(txt.split())),
            np.log1p(len(ocr.split())),
            float(txt.count("?")),
            float(txt.count("!")),
            float(r["duration_seconds"]),
            1.0 if r["has_audio"] else 0.0,
            float(r["image_count"]),
        ]
        f.extend(audio_map.get(sid, np.zeros(len(acols), dtype=np.float32)).tolist())
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def get_student_text(r):
    t = f"{r['text']} {r['ocr_text']}".strip()
    return t if t else "empty_scene"

# Hybrid Ground-Truth + High-Confidence 12-Stage Teacher Targets across all 7,289 scenes
y_all = np.array([
    (1 if r["gold_label"] == "humorous" else 0) if r["gold_label"] in {"humorous", "non_humorous"}
    else (1 if r["stage12_raw_prediction"] == "humorous" else 0)
    for r in master
], dtype=np.int32)
groups_all = np.array([r["video_id"] for r in master])
confs_all = np.array([1.0 if r["gold_label"] in {"humorous", "non_humorous"} else float(r["confidence_score"]) for r in master])

gkf = GroupKFold(n_splits=5)
oof_probs = np.zeros(len(master), dtype=np.float64)

for fold, (tr_i, va_i) in enumerate(gkf.split(master, y_all, groups_all)):
    tr_recs = [master[i] for i in tr_i]
    va_recs = [master[i] for i in va_i]

    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    svd = TruncatedSVD(n_components=96, random_state=42 + fold)
    X_tr_t = svd.fit_transform(vec.fit_transform([get_student_text(r) for r in tr_recs]))
    X_va_t = svd.transform(vec.transform([get_student_text(r) for r in va_recs]))

    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.hstack([get_student_tabular(tr_recs), X_tr_t]))
    X_va = scaler.transform(np.hstack([get_student_tabular(va_recs), X_va_t]))

    m1 = LogisticRegression(C=0.5, max_iter=1000, random_state=42).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])
    m2 = ExtraTreesClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=42).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])
    m3 = GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=42).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])

    oof_probs[va_i] = 0.35 * m1.predict_proba(X_va)[:, 1] + 0.35 * m2.predict_proba(X_va)[:, 1] + 0.30 * m3.predict_proba(X_va)[:, 1]

oof_preds = (oof_probs >= 0.5).astype(int)

print("\n" + "=" * 86)
print(f"FULL CORPUS DISTILLATION (ALL N={len(master)} SCENES, 5-FOLD VIDEO-GROUPED CV):")
print(f"  All 7,289 Scenes         -> Acc: {accuracy_score(y_all, oof_preds)*100:.2f}% | Macro F1: {f1_score(y_all, oof_preds, average='macro')*100:.2f}% | AUC: {roc_auc_score(y_all, oof_probs):.4f}")

for thresh, label in [(0.85, "High-Confidence Teacher Tier (conf >= 0.85)"), (0.90, "Ultra-Clean Teacher Tier (conf >= 0.90)"), (0.95, "Gold-Standard Teacher Core (conf >= 0.95)")]:
    m = confs_all >= thresh
    print(f"  {label:<40} [N={int(m.sum()):>4}] -> Acc: {accuracy_score(y_all[m], oof_preds[m])*100:.2f}% | Macro F1: {f1_score(y_all[m], oof_preds[m], average='macro')*100:.2f}% | AUC: {roc_auc_score(y_all[m], oof_probs[m]):.4f}")
print("=" * 86)
