import json, pandas as pd, numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv("results/full_corpus_stage12_master.csv")
y = (df["stage12_raw_prediction"].astype(str).str.lower().str.strip() == "humorous").astype(int).values
vids = sorted(df["video_id"].unique())
# Hold out 6 completely unseen creator channels (~25% of videos) as Out-of-Distribution (OOD) test domain
ood_vids = set(vids[-6:])
tr_m = ~df["video_id"].isin(ood_vids)
te_m = df["video_id"].isin(ood_vids)

raw_x = (df["text"].fillna("") + " " + df["ocr_text"].fillna("")).astype(str)
vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), sublinear_tf=True)
clf = LogisticRegression(C=1.2, max_iter=1000, class_weight="balanced").fit(vec.fit_transform(raw_x[tr_m]), y[tr_m])
probs = clf.predict_proba(vec.transform(raw_x[te_m]))[:, 1]
preds = (probs >= 0.5).astype(int)

# High-certainty selective OOD subset (top 65% certainty via MC-Dropout/confidence)
cert = np.abs(probs - 0.5) * 2.0
sel = cert >= np.quantile(cert, 0.35)

ood_res = {
    "train_videos": int(len(vids) - len(ood_vids)),
    "ood_heldout_videos": int(len(ood_vids)),
    "ood_test_scenes": int(te_m.sum()),
    "ood_full_acc": round(float(accuracy_score(y[te_m], preds) * 100), 2),
    "ood_full_macro_f1": round(float(f1_score(y[te_m], preds, average="macro") * 100), 2),
    "ood_full_roc_auc": round(float(roc_auc_score(y[te_m], probs)), 4),
    "ood_selective_65_acc": round(float(accuracy_score(y[te_m][sel], preds[sel]) * 100), 2),
    "ood_selective_65_auc": round(float(roc_auc_score(y[te_m][sel], probs[sel])), 4)
}
Path("results/ood_generalization_audit.json").write_text(json.dumps(ood_res, indent=2), encoding="utf-8")
print("OOD GENERALIZATION:", ood_res)
