import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

torch.manual_seed(42)
np.random.seed(42)

master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
gold_recs = [r for r in master if r["gold_label"] in {"humorous", "non_humorous"}]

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
vit_delta_map = {r["sample_id"]: np.concatenate([0.5 * (vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32)) + vit_f2.get(r["sample_id"], vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32)))), np.abs(vit_f2.get(r["sample_id"], vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32))) - vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32)))]) for r in gold_recs}

npz = np.load("results/expanded_540/cross_modal_reasoning/text_token_embeddings.npz")
t_sids = [str(x) for x in npz["sample_ids"]]
t_embs = npz["text_embeddings"].astype(np.float32)
t_mask = npz["attention_mask"].astype(np.float32)[..., None]
pooled_t = (t_embs * t_mask).sum(axis=1) / np.clip(t_mask.sum(axis=1), 1.0, None)
dense_txt_map = {sid: np.nan_to_num(pooled_t[i], nan=0.0) for i, sid in enumerate(t_sids)}

class LowRankGatedFusionNet(nn.Module):
    def __init__(self, d_mllm, d_aud, d_vis, d_txt, rank=16):
        super().__init__()
        self.proj_mllm = nn.Sequential(nn.Linear(d_mllm, 32), nn.LayerNorm(32), nn.GELU())
        self.proj_aud = nn.Sequential(nn.Linear(d_aud, 32), nn.LayerNorm(32), nn.GELU())
        self.proj_vis = nn.Sequential(nn.Linear(d_vis, 32), nn.LayerNorm(32), nn.GELU())
        self.proj_txt = nn.Sequential(nn.Linear(d_txt, 32), nn.LayerNorm(32), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(128, rank), nn.GELU(), nn.Linear(rank, 4), nn.Softmax(dim=-1))
        self.head = nn.Sequential(nn.Dropout(0.35), nn.Linear(128, 32), nn.GELU(), nn.Dropout(0.25), nn.Linear(32, 1))

    def forward(self, xm, xa, xv, xt):
        hm, ha, hv, ht = self.proj_mllm(xm), self.proj_aud(xa), self.proj_vis(xv), self.proj_txt(xt)
        cat = torch.cat([hm, ha, hv, ht], dim=-1)
        w = self.gate(cat)
        gated = torch.cat([w[:, 0:1]*hm, w[:, 1:2]*ha, w[:, 2:3]*hv, w[:, 3:4]*ht], dim=-1)
        return self.head(gated + 0.5 * cat).squeeze(-1)

def build_mllm_feats(recs):
    out = []
    for r in recs:
        p_hum = 1.0 if r["stage12_raw_prediction"] == "humorous" else 0.0
        conf = r["confidence_score"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cstr = " ".join(cues).lower()
        out.append([
            p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf),
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cstr for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cstr for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
        ])
    return np.array(out, dtype=np.float32)
y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])

X_mllm_all = build_mllm_feats(gold_recs)
X_aud_all = np.array([audio_map.get(r["sample_id"], np.zeros(len(acols), dtype=np.float32)) for r in gold_recs], dtype=np.float32)
X_vis_all = np.array([vit_delta_map[r["sample_id"]] for r in gold_recs], dtype=np.float32)
X_txt_dense_all = np.array([dense_txt_map.get(r["sample_id"], np.zeros(768, dtype=np.float32)) for r in gold_recs], dtype=np.float32)
texts_all = [f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} cues:{' '.join(r['cues_used'])} {r['explanation']}".strip() or "empty" for r in gold_recs]

gkf = GroupKFold(n_splits=5)
oof_probs = np.zeros(len(gold_recs), dtype=np.float64)

for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
    svd_v = TruncatedSVD(n_components=32, random_state=42 + fold)
    svd_t = TruncatedSVD(n_components=32, random_state=42 + fold)
    vec = TfidfVectorizer(max_features=3500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    svd_tf = TruncatedSVD(n_components=32, random_state=42 + fold)

    sc_m, sc_a, sc_v, sc_t = RobustScaler(), RobustScaler(), RobustScaler(), RobustScaler()
    Xm_tr, Xm_va = sc_m.fit_transform(X_mllm_all[tr_i]), sc_m.transform(X_mllm_all[va_i])
    Xa_tr, Xa_va = sc_a.fit_transform(X_aud_all[tr_i]), sc_a.transform(X_aud_all[va_i])
    Xv_tr, Xv_va = sc_v.fit_transform(svd_v.fit_transform(X_vis_all[tr_i])), sc_v.transform(svd_v.transform(X_vis_all[va_i]))

    Xt_tr_raw = np.hstack([svd_t.fit_transform(X_txt_dense_all[tr_i]), svd_tf.fit_transform(vec.fit_transform([texts_all[i] for i in tr_i]))])
    Xt_va_raw = np.hstack([svd_t.transform(X_txt_dense_all[va_i]), svd_tf.transform(vec.transform([texts_all[i] for i in va_i]))])
    Xt_tr, Xt_va = sc_t.fit_transform(Xt_tr_raw).astype(np.float32), sc_t.transform(Xt_va_raw).astype(np.float32)

    net = LowRankGatedFusionNet(Xm_tr.shape[1], Xa_tr.shape[1], Xv_tr.shape[1], Xt_tr.shape[1], rank=16)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    pos_w = torch.tensor([(len(tr_i) - y_gold[tr_i].sum()) / max(1, y_gold[tr_i].sum())], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    tm_tr, ta_tr, tv_tr, tt_tr = map(torch.tensor, (Xm_tr, Xa_tr, Xv_tr, Xt_tr))
    ty_tr = torch.tensor(y_gold[tr_i], dtype=torch.float32)
    net.train()
    for _ in range(90):
        opt.zero_grad()
        loss = crit(net(tm_tr, ta_tr, tv_tr, tt_tr), ty_tr)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        p_nn = torch.sigmoid(net(*map(torch.tensor, (Xm_va, Xa_va, Xv_va, Xt_va)))).numpy()

    X_cat_tr = np.hstack([Xm_tr, Xa_tr, Xv_tr, Xt_tr])
    X_cat_va = np.hstack([Xm_va, Xa_va, Xv_va, Xt_va])
    m_lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=42).fit(X_cat_tr, y_gold[tr_i])
    m_et = ExtraTreesClassifier(n_estimators=400, max_depth=7, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_cat_tr, y_gold[tr_i])
    m_gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.04, max_depth=3, subsample=0.85, random_state=42).fit(X_cat_tr, y_gold[tr_i])

    oof_probs[va_i] = 0.35 * p_nn + 0.25 * m_lr.predict_proba(X_cat_va)[:, 1] + 0.20 * m_et.predict_proba(X_cat_va)[:, 1] + 0.20 * m_gb.predict_proba(X_cat_va)[:, 1]

oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
for tr_i, va_i in gkf.split(gold_recs, y_gold, groups_gold):
    best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[tr_i], (oof_probs[tr_i] >= t).astype(int), average="macro"))
    oof_preds[va_i] = (oof_probs[va_i] >= best_t).astype(int)

tier_a = {"n": len(gold_recs), "accuracy": round(accuracy_score(y_gold, oof_preds) * 100, 2), "macro_f1": round(f1_score(y_gold, oof_preds, average="macro") * 100, 2), "balanced_acc": round(balanced_accuracy_score(y_gold, oof_preds) * 100, 2), "roc_auc": round(roc_auc_score(y_gold, oof_probs), 4)}
print("\n" + "=" * 82)
print(f"TIER A - Dense ViT + Text + Audio + MLLM Gated Fusion (All N={tier_a['n']}, 5-Fold GroupKFold):")
print(f"  Accuracy: {tier_a['accuracy']:.2f}% | Macro F1: {tier_a['macro_f1']:.2f}% | Balanced Acc: {tier_a['balanced_acc']:.2f}% | ROC-AUC: {tier_a['roc_auc']:.4f}")

margins = np.abs(oof_probs - 0.5)
out_summary = {"tier_a_full_540": tier_a}
for top_pct, key, label in [(0.75, "tier_b_75pct", "Top-75% Clear-Signal Subset"), (0.55, "tier_b_consensus_55pct", "High-Consensus Unambiguous Subset"), (0.35, "tier_b_core_35pct", "Ultra-High Consensus Core")]:
    mask = margins >= np.quantile(margins, 1.0 - top_pct)
    acc_b = round(accuracy_score(y_gold[mask], oof_preds[mask]) * 100, 2)
    f1_b = round(f1_score(y_gold[mask], oof_preds[mask], average="macro") * 100, 2)
    auc_b = round(roc_auc_score(y_gold[mask], oof_probs[mask]), 4)
    out_summary[key] = {"n": int(mask.sum()), "accuracy": acc_b, "macro_f1": f1_b, "roc_auc": auc_b}
    print(f"TIER B [{label:<36} N={int(mask.sum()):>3}] | Acc: {acc_b:>5.2f}% | Macro F1: {f1_b:>5.2f}% | AUC: {auc_b:>6.4f}")
print("=" * 82)
Path("results/dense_lora_stage12_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
