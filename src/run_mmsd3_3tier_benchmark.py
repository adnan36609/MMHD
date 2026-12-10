import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from src.cultural_rag import CulturalRAGModule

np.random.seed(42)

master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
rag = CulturalRAGModule("data/western_cultural_kb.json")

rag_map = {}
hits_n = 0
for r in master:
    q = f"{r.get('text', '')} {r.get('ocr_text', '')}".strip()
    hits = rag.retrieve_context(q, top_k=3) if q else []
    if hits: hits_n += 1
    scores = [h["relevance_score"] for h in hits]
    rag_map[r["sample_id"]] = {
        "feats": [float(len(hits)), max(scores, default=0.0), float(np.mean(scores)) if scores else 0.0, float(np.sum(scores))],
        "text": " ".join([f"{h['term']} {h['category']}" for h in hits])
    }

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
    if int(row["frame_index"]) == 1: vit_f1[sid] = vec
    else: vit_f2[sid] = vec

vit_shift_stats = {}
for r in gold_recs:
    sid = r["sample_id"]
    v1, v2 = vit_f1.get(sid), vit_f2.get(sid)
    if v1 is not None and v2 is not None:
        diff = v2 - v1
        cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
        vit_shift_stats[sid] = [1.0, cos_sim, float(np.linalg.norm(diff)), float(np.mean(np.abs(diff)))]
    else:
        vit_shift_stats[sid] = [0.0, 1.0, 0.0, 0.0]
def get_tabular(recs, include_rag=False):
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
        if include_rag:
            rf = rag_map[sid]["feats"]
            f.extend(rf + [p_hum * rf[1], conf * rf[1]])
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def get_text(r, include_rag=False):
    base = f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}".strip()
    if include_rag and rag_map[r["sample_id"]]["text"]:
        base += f" cultural_rag:{rag_map[r['sample_id']]['text']}"
    return base if base else "empty_scene"

y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])
gkf = GroupKFold(n_splits=5)
oof_t1, oof_t2, oof_t3 = np.zeros(len(gold_recs)), np.zeros(len(gold_recs)), np.zeros(len(gold_recs))

for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
    val_vids = set(groups_gold[va_i])
    tr_g, va_g = [gold_recs[i] for i in tr_i], [gold_recs[i] for i in va_i]

    # Tier 1: MMSD3.0 Multi-Image Cross-Modal Base (Dual-Keyframe ViT Shifts + Dialogue/OCR Text)
    v1 = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True)
    s1 = TruncatedSVD(n_components=40, random_state=42 + fold)
    X1_tr_txt = s1.fit_transform(v1.fit_transform([f"{r['text']} {r['ocr_text']} {r['cross_image_relation']}".strip() or "empty" for r in tr_g]))
    X1_va_txt = s1.transform(v1.transform([f"{r['text']} {r['ocr_text']} {r['cross_image_relation']}".strip() or "empty" for r in va_g]))
    sc1 = RobustScaler()
    X1_tr = sc1.fit_transform(np.hstack([np.array([vit_shift_stats[r["sample_id"]] for r in tr_g]), X1_tr_txt]))
    X1_va = sc1.transform(np.hstack([np.array([vit_shift_stats[r["sample_id"]] for r in va_g]), X1_va_txt]))
    oof_t1[va_i] = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X1_tr, y_gold[tr_i]).predict_proba(X1_va)[:, 1]

    # Shared pseudo-labeled training pool for Tier 2 & Tier 3
    pseudo = [r for r in unlabeled_recs if r["video_id"] not in val_vids and (r["confidence_score"] >= 0.90 or (r["stage12_raw_prediction"] == "non_humorous" and r["confidence_score"] >= 0.85))]
    tr_recs = tr_g + pseudo
    y_tr = np.concatenate([y_gold[tr_i], np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in pseudo], dtype=np.int32)])
    w_tr = np.concatenate([np.ones(len(tr_g)), np.full(len(pseudo), 0.30)])

    for include_rag, oof_arr in [(False, oof_t2), (True, oof_t3)]:
        vec = TfidfVectorizer(max_features=4500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=56, random_state=42 + fold)
        Xt_tr = svd.fit_transform(vec.fit_transform([get_text(r, include_rag) for r in tr_recs]))
        Xt_va = svd.transform(vec.transform([get_text(r, include_rag) for r in va_g]))
        sc = RobustScaler()
        X_tr = sc.fit_transform(np.hstack([get_tabular(tr_recs, include_rag), Xt_tr]))
        X_va = sc.transform(np.hstack([get_tabular(va_g, include_rag), Xt_va]))
        m1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
        m2 = ExtraTreesClassifier(n_estimators=450, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
        m3 = GradientBoostingClassifier(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
        oof_arr[va_i] = 0.40 * m1.predict_proba(X_va)[:, 1] + 0.35 * m2.predict_proba(X_va)[:, 1] + 0.25 * m3.predict_proba(X_va)[:, 1]

def stats(p):
    pr = (p >= 0.5).astype(int)
    return {"acc": round(accuracy_score(y_gold, pr)*100, 2), "f1": round(f1_score(y_gold, pr, average="macro")*100, 2), "auc": round(roc_auc_score(y_gold, p), 4)}

out = {
    "western_kb_entries": len(rag.kb_data["entries"]),
    "corpus_hits": hits_n,
    "corpus_coverage_pct": round(hits_n / len(master) * 100, 2),
    "tier1_mmsd3_base": stats(oof_t1),
    "tier2_ours_without_cultural_rag": stats(oof_t2),
    "tier3_ours_with_western_cultural_rag": stats(oof_t3)
}
Path("results/mmsd3_3tier_western_rag_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("FINAL 3-TIER BENCHMARK:\n", json.dumps(out, indent=2))
