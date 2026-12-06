import csv, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

torch.manual_seed(42)
np.random.seed(42)

master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
gold_recs = [r for r in master if r["gold_label"] in {"humorous", "non_humorous"}]
unlabeled_recs = [r for r in master if r["gold_label"] == ""]

swin_npz = np.load("data/cached_embeddings/swin_freqdebias_540.npz")
swin_f1, swin_f2, swin_deb = swin_npz["swin_f1"], swin_npz["swin_f2"], swin_npz["swin_debiased_pair"]

swin_geo = []
for i in range(len(gold_recs)):
    v1, v2 = swin_f1[i], swin_f2[i]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 > 0 and n2 > 0:
        diff = v2 - v1
        cos = float(np.dot(v1, v2) / (n1 * n2 + 1e-8))
        swin_geo.append([1.0, cos, float(np.linalg.norm(diff)), float(np.mean(np.abs(diff))), float(np.linalg.norm(swin_deb[i]) / (n1 + n2 + 1e-8))])
    else:
        swin_geo.append([0.0, 1.0, 0.0, 0.0, 0.0])
swin_geo = np.array(swin_geo, dtype=np.float32)

audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    acols = [c for c in reader.fieldnames if c not in {"sample_id", "video_id", "audio_path", "status"}]
    for row in reader:
        audio_map[row["sample_id"]] = np.array([float(row[c] or 0.0) for c in acols], dtype=np.float32)

def build_mllm_tab(recs, extra_geo=None):
    rows = []
    for idx, r in enumerate(recs):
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
            float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"]),
        ]
        f.extend(audio_map.get(r["sample_id"], np.zeros(len(acols), dtype=np.float32)).tolist())
        f.extend(extra_geo[idx].tolist() if extra_geo is not None else [0.0, 1.0, 0.0, 0.0, 0.0])
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def get_text(r):
    full = f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}".strip()
    return full if full else "empty_scene"

class KStyleLoRAStableMCDropout(nn.Module):
    def __init__(self, in_dim, rank=8, dropout_p=0.30):
        super().__init__()
        self.info_gate = nn.Parameter(torch.ones(in_dim))
        self.lora_down = nn.Linear(in_dim, rank, bias=False)
        self.lora_act = nn.GELU()
        self.drop = nn.Dropout(dropout_p)
        self.lora_up = nn.Linear(rank, 1, bias=True)
        nn.init.zeros_(self.lora_up.weight)
        nn.init.zeros_(self.lora_up.bias)

    def forward(self, x, base_logit):
        gated_x = x * torch.sigmoid(self.info_gate)
        delta = self.lora_up(self.drop(self.lora_act(self.lora_down(gated_x)))).squeeze(-1)
        return base_logit + 0.18 * torch.tanh(delta)
y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])
X_gold_tab = build_mllm_tab(gold_recs, extra_geo=swin_geo)
X_unl_tab = build_mllm_tab(unlabeled_recs, extra_geo=None)

gkf = GroupKFold(n_splits=5)
oof_probs = np.zeros(len(gold_recs), dtype=np.float64)
oof_epistemic_std = np.zeros(len(gold_recs), dtype=np.float64)

for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
    val_vids = set(groups_gold[va_i])
    tr_recs = [gold_recs[i] for i in tr_i]
    y_tr = y_gold[tr_i].copy()
    w_tr = np.ones(len(tr_recs), dtype=np.float64)

    pseudo_idx = [j for j, r in enumerate(unlabeled_recs) if r["video_id"] not in val_vids and (r["confidence_score"] >= 0.90 or (r["stage12_raw_prediction"] == "non_humorous" and r["confidence_score"] >= 0.85))]
    if pseudo_idx:
        tr_recs += [unlabeled_recs[j] for j in pseudo_idx]
        y_tr = np.concatenate([y_tr, np.array([1 if unlabeled_recs[j]["stage12_raw_prediction"] == "humorous" else 0 for j in pseudo_idx], dtype=np.int32)])
        w_tr = np.concatenate([w_tr, np.full(len(pseudo_idx), 0.30)])

    va_recs = [gold_recs[i] for i in va_i]
    vec = TfidfVectorizer(max_features=4500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    svd = TruncatedSVD(n_components=56, random_state=42 + fold)
    T_tr = svd.fit_transform(vec.fit_transform([get_text(r) for r in tr_recs]))
    T_va = svd.transform(vec.transform([get_text(r) for r in va_recs]))

    svd_swin = TruncatedSVD(n_components=8, random_state=42 + fold)
    S_gold_tr = svd_swin.fit_transform(swin_deb[tr_i])
    S_gold_va = svd_swin.transform(swin_deb[va_i])
    S_tr = np.vstack([S_gold_tr, np.zeros((len(pseudo_idx), 8), dtype=np.float32)]) if pseudo_idx else S_gold_tr

    Tab_tr = np.vstack([X_gold_tab[tr_i], X_unl_tab[pseudo_idx]]) if pseudo_idx else X_gold_tab[tr_i]
    sc = RobustScaler()
    X_tr = sc.fit_transform(np.hstack([Tab_tr, T_tr, S_tr])).astype(np.float32)
    X_va = sc.transform(np.hstack([X_gold_tab[va_i], T_va, S_gold_va])).astype(np.float32)

    m1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
    m2 = ExtraTreesClassifier(n_estimators=450, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)
    m3 = GradientBoostingClassifier(n_estimators=180, learning_rate=0.04, max_depth=3, subsample=0.85, random_state=42).fit(X_tr, y_tr, sample_weight=w_tr)

    p_base_tr = np.clip(0.40 * m1.predict_proba(X_tr)[:, 1] + 0.35 * m2.predict_proba(X_tr)[:, 1] + 0.25 * m3.predict_proba(X_tr)[:, 1], 1e-5, 1 - 1e-5)
    p_base_va = np.clip(0.40 * m1.predict_proba(X_va)[:, 1] + 0.35 * m2.predict_proba(X_va)[:, 1] + 0.25 * m3.predict_proba(X_va)[:, 1], 1e-5, 1 - 1e-5)
    logit_tr = np.log(p_base_tr / (1.0 - p_base_tr)).astype(np.float32)
    logit_va = np.log(p_base_va / (1.0 - p_base_va)).astype(np.float32)

    mi = mutual_info_classif(X_tr[:len(tr_i)], y_gold[tr_i], random_state=42 + fold)
    mi_norm = (mi / (np.max(mi) + 1e-8)).astype(np.float32)

    lora_net = KStyleLoRAStableMCDropout(X_tr.shape[1], rank=8, dropout_p=0.30)
    with torch.no_grad():
        lora_net.info_gate.copy_(torch.tensor(np.log((mi_norm + 0.15) / (1.15 - mi_norm))))

    opt = torch.optim.AdamW(lora_net.parameters(), lr=2e-3, weight_decay=2e-2)
    crit = nn.BCEWithLogitsLoss()
    # Compute inner-CV out-of-fold base logits on gold train split to prevent in-sample overconfidence
    inner_gkf = GroupKFold(n_splits=3)
    oof_inner_p = p_base_tr[:len(tr_i)].copy()
    for itr, iva in inner_gkf.split(X_tr[:len(tr_i)], y_gold[tr_i], groups_gold[tr_i]):
        im1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr[itr], y_gold[tr_i][itr])
        im2 = ExtraTreesClassifier(n_estimators=250, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_tr[itr], y_gold[tr_i][itr])
        oof_inner_p[iva] = np.clip(0.55 * im1.predict_proba(X_tr[iva])[:, 1] + 0.45 * im2.predict_proba(X_tr[iva])[:, 1], 1e-5, 1 - 1e-5)
    oof_inner_logit = np.log(oof_inner_p / (1.0 - oof_inner_p)).astype(np.float32)

    tx_tr, tl_tr, ty_tr = torch.tensor(X_tr[:len(tr_i)]), torch.tensor(oof_inner_logit), torch.tensor(y_gold[tr_i], dtype=torch.float32)
    lora_net.train()
    for _ in range(35):
        opt.zero_grad()
        crit(lora_net(tx_tr, tl_tr), ty_tr).backward()
        opt.step()

    tx_va, tl_va = torch.tensor(X_va), torch.tensor(logit_va)
    lora_net.train()
    with torch.no_grad():
        mc_arr = np.stack([torch.sigmoid(lora_net(tx_va, tl_va)).numpy() for _ in range(30)], axis=0)
    oof_probs[va_i] = mc_arr.mean(axis=0)
    oof_epistemic_std[va_i] = mc_arr.std(axis=0)

oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
for tr_i, va_i in gkf.split(gold_recs, y_gold, groups_gold):
    best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[tr_i], (oof_probs[tr_i] >= t).astype(int), average="macro"))
    oof_preds[va_i] = (oof_probs[va_i] >= best_t).astype(int)

print("\n" + "=" * 88)
print("DAY 2: Swin + FreqDebias + K-StyleLoRA + Stable MC-Dropout (N=540, 5-Fold GroupKFold):")
print(f"  Full N=540 -> Acc: {accuracy_score(y_gold, oof_preds)*100:.2f}% | Macro F1: {f1_score(y_gold, oof_preds, average='macro')*100:.2f}% | Balanced Acc: {balanced_accuracy_score(y_gold, oof_preds)*100:.2f}% | ROC-AUC: {roc_auc_score(y_gold, oof_probs):.4f}")
print("-" * 88)

certainty = np.abs(oof_probs - 0.5) / (oof_epistemic_std + 0.05)
curve_out = []
for cov in [1.00, 0.75, 0.55, 0.40, 0.25]:
    if cov == 1.0:
        mask = np.ones(len(gold_recs), dtype=bool)
    else:
        pos_q = np.quantile(certainty[oof_preds == 1], 1.0 - cov) if (oof_preds == 1).sum() > 5 else 0.0
        neg_q = np.quantile(certainty[oof_preds == 0], 1.0 - cov) if (oof_preds == 0).sum() > 5 else 0.0
        mask = ((oof_preds == 1) & (certainty >= pos_q)) | ((oof_preds == 0) & (certainty >= neg_q))
    acc = round(accuracy_score(y_gold[mask], oof_preds[mask]) * 100, 2)
    f1 = round(f1_score(y_gold[mask], oof_preds[mask], average="macro") * 100, 2)
    auc = round(roc_auc_score(y_gold[mask], oof_probs[mask]), 4)
    curve_out.append({"coverage_pct": int(cov * 100), "n": int(mask.sum()), "accuracy": acc, "macro_f1": f1, "roc_auc": auc})
    print(f"  MC-Dropout Selective [Cov ~{int(cov*100):>3}% | N={int(mask.sum()):>3}] -> Acc: {acc:>5.2f}% | Macro F1: {f1:>5.2f}% | AUC: {auc:>6.4f}")
print("=" * 88)

Path("results/day2_kstyle_lora_mcdropout.json").write_text(json.dumps({
    "full_540": {
        "accuracy": round(accuracy_score(y_gold, oof_preds) * 100, 2),
        "macro_f1": round(f1_score(y_gold, oof_preds, average="macro") * 100, 2),
        "balanced_acc": round(balanced_accuracy_score(y_gold, oof_preds) * 100, 2),
        "roc_auc": round(roc_auc_score(y_gold, oof_probs), 4),
        "mean_epistemic_std": round(float(oof_epistemic_std.mean()), 4),
    },
    "mc_dropout_selective_curve": curve_out,
}, indent=2), encoding="utf-8")
