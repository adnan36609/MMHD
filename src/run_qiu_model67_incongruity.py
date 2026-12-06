import json, pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv("results/full_corpus_stage12_master.csv")
df["scene_idx"] = df.groupby("video_id").cumcount()
df["prev_text"] = df.groupby("video_id")["text"].shift(1).fillna("")
df["prev_prag"] = df.groupby("video_id")["pragmatic_type"].shift(1).fillna("none")
df["incongruity_pair"] = (
    "SETUP: " + df["prev_text"].astype(str) + " [" + df["prev_prag"].astype(str) + "] "
    "PUNCHLINE: " + df["text"].astype(str) + " [" + df["pragmatic_type"].astype(str) + "] "
    "REL: " + df["cross_image_relation"].fillna("none").astype(str)
)

gold = df[df["gold_label"].notna() & df["gold_label"].astype(str).str.lower().isin(["humorous", "non_humorous", "0", "1"])].copy()
y = gold["gold_label"].apply(lambda v: 1 if str(v).lower() in ["humorous", "1"] else 0).values
groups = gold["video_id"].values

def eval_text_col(col_series, C=1.0):
    gkf = GroupKFold(n_splits=5)
    oof_p = np.zeros(len(y))
    for tr, va in gkf.split(col_series, y, groups):
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
        Xtr = vec.fit_transform(col_series.iloc[tr])
        Xva = vec.transform(col_series.iloc[va])
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Xtr, y[tr])
        oof_p[va] = clf.predict_proba(Xva)[:, 1]
    preds = (oof_p >= 0.5).astype(int)
    return {
        "acc": round(float(accuracy_score(y, preds) * 100), 2),
        "macro_f1": round(float(f1_score(y, preds, average="macro") * 100), 2),
        "roc_auc": round(float(roc_auc_score(y, oof_p)), 4),
        "oof_probs": oof_p.tolist()
    }

m6 = eval_text_col(gold["text"].fillna("").astype(str) + " " + gold["explanation"].fillna("").astype(str), C=0.8)
m7 = eval_text_col(gold["incongruity_pair"] + " CF: " + gold["counterfactual_reasoning"].fillna("").astype(str), C=1.0)

res = {
    "gold_n": int(len(gold)),
    "qiu_model6_commonsense": {k: v for k, v in m6.items() if k != "oof_probs"},
    "qiu_model7_emotional_incongruity_window": {k: v for k, v in m7.items() if k != "oof_probs"},
    "m7_oof_probs": m7["oof_probs"]
}
Path("results/qiu_model67_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"QIU MODEL 6: Acc={m6['acc']}% F1={m6['macro_f1']}% AUC={m6['roc_auc']} | MODEL 7: Acc={m7['acc']}% F1={m7['macro_f1']}% AUC={m7['roc_auc']}")
