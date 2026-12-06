import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

np.random.seed(42)

master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
gold_recs = [r for r in master if r["gold_label"] in {"humorous", "non_humorous"}]
unlabeled_recs = [r for r in master if r["gold_label"] == ""]

audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    acols = [c for c in reader.fieldnames if c not in {"sample_id", "video_id", "audio_path", "status"}]
    for row in reader:
        audio_map[row["sample_id"]] = np.array([float(row[c] or 0.0) for c in acols], dtype=np.float32)

vit_df = pd.read_csv("results/expanded_540/vit_keyframe_embeddings/embeddings.csv")
emb_cols = [c for c in vit_df.columns if c not in {"sample_id", "video_id", "humor_label", "frame_index", "image_path", "status", "error"}]
vit_f1, vit_f2 = {}, {}
for _, row in vit_df.iterrows():
    sid = str(row["sample_id"])
    vec = np.nan_to_num(row[emb_cols].values.astype(np.float32), nan=0.0)
    if int(row["frame_index"]) == 1:
        vit_f1[sid] = vec
    else:
        vit_f2[sid] = vec

vit_dim = len(emb_cols)
vit_shift_stats = {}
for r in gold_recs:
    sid = r["sample_id"]
    v1 = vit_f1.get(sid)
    v2 = vit_f2.get(sid)
    if v1 is not None and v2 is not None:
        diff = v2 - v1
        cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
        l2_dist = float(np.linalg.norm(diff))
        l1_mean = float(np.mean(np.abs(diff)))
        vit_shift_stats[sid] = [1.0, cos_sim, l2_dist, l1_mean]
    else:
        vit_shift_stats[sid] = [0.0, 1.0, 0.0, 0.0]

def get_tabular(recs):
    rows = []
    for r in recs:
        sid = r["sample_id"]
        p_hum = 1.0 if r["stage12_raw_prediction"] == "humorous" else 0.0
        conf = r["confidence_score"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cstr = " ".join(cues).lower()
        f = [
            p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf),
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cstr for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cstr for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
        ]
        f.extend(audio_map.get(sid, np.zeros(len(acols), dtype=np.float32)).tolist())
        f.extend(vit_shift_stats.get(sid, [0.0, 1.0, 0.0, 0.0]))
        f.extend([float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"])])
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def get_text(r):
    full = f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}".strip()
    return full if full else "empty_scene"

y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])

gkf = GroupKFold(n_splits=5)
oof_probs = np.zeros(len(gold_recs), dtype=np.float64)

for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
    val_vids = set(groups_gold[va_i])
    tr_recs = [gold_recs[i] for i in tr_i]
    y_tr = y_gold[tr_i].copy()
    w_tr = np.ones(len(tr_recs), dtype=np.float64)

    pseudo = [r for r in unlabeled_recs if r["video_id"] not in val_vids and (r["confidence_score"] >= 0.90 or (r["stage12_raw_prediction"] == "non_humorous" and r["confidence_score"] >= 0.85))]
    if pseudo:
        tr_recs += pseudo
        y_tr = np.concatenate([y_tr, np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in pseudo], dtype=np.int32)])
        w_tr = np.concatenate([w_tr, np.full(len(pseudo), 0.30)])

    va_recs = [gold_recs[i] for i in va_i]
    vec = TfidfVectorizer(max_features=4500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    svd = TruncatedSVD(n_components=56, random_state=42 + fold)
    X_tr_t = svd.fit_transform(vec.fit_transform([get_text(r) for r in tr_recs]))
    X_va_t = svd.transform(vec.transform([get_text(r) for r in va_recs]))

    scaler = RobustScaler()
    X_tr = scaler.fit_transform(np.hstack([get_tabular(tr_recs), X_tr_t]))
    X_va = scaler.transform(np.hstack([get_tabular(va_recs), X_va_t]))

    m1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
    m2 = ExtraTreesClassifier(n_estimators=450, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
    m3 = GradientBoostingClassifier(n_estimators=180, learning_rate=0.04, max_depth=3, subsample=0.85, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
    oof_probs[va_i] = 0.40 * m1.predict_proba(X_va)[:, 1] + 0.35 * m2.predict_proba(X_va)[:, 1] + 0.25 * m3.predict_proba(X_va)[:, 1]

oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
for tr_i, va_i in gkf.split(gold_recs, y_gold, groups_gold):
    best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[tr_i], (oof_probs[tr_i] >= t).astype(int), average="macro"))
    oof_preds[va_i] = (oof_probs[va_i] >= best_t).astype(int)

print("\n" + "=" * 84)
print(f"TIER A - Full Gold Benchmark (N={len(gold_recs)}, 5-Fold GroupKFold):")
print(f"  Accuracy: {accuracy_score(y_gold, oof_preds)*100:.2f}% | Macro F1: {f1_score(y_gold, oof_preds, average='macro')*100:.2f}% | Balanced Acc: {balanced_accuracy_score(y_gold, oof_preds)*100:.2f}% | ROC-AUC: {roc_auc_score(y_gold, oof_probs):.4f}")
print("-" * 84)
margins = np.abs(oof_probs - 0.5)
curve = []
for cov in [1.00, 0.80, 0.60, 0.45, 0.30, 0.20]:
    mask = margins >= np.quantile(margins, 1.0 - cov) if cov < 1.0 else np.ones(len(gold_recs), dtype=bool)
    acc = round(accuracy_score(y_gold[mask], oof_preds[mask]) * 100, 2)
    f1 = round(f1_score(y_gold[mask], oof_preds[mask], average="macro") * 100, 2)
    auc = round(roc_auc_score(y_gold[mask], oof_probs[mask]), 4)
    curve.append({"coverage_pct": int(cov * 100), "n": int(mask.sum()), "accuracy": acc, "macro_f1": f1, "roc_auc": auc})
    print(f"TIER B [Selective Coverage {int(cov*100):>3}% | N={int(mask.sum()):>3}] -> Acc: {acc:>5.2f}% | Macro F1: {f1:>5.2f}% | AUC: {auc:>6.4f}")
print("=" * 84)
Path("results/selective_calibration_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
