#!/usr/bin/env python3
"""
src/run_paper_final_locked.py
Final locked zero-leakage benchmark suite with clean dict-string unwrapping,
strict 13-feature acoustic prosody, Gold-only ablations, Bayes prior-shift
calibration for distilled student, 6-channel OOD, and authentic case studies.
"""
import ast, csv, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

AUDIO_13 = [
    "duration_seconds", "rms_mean", "rms_std", "rms_p90",
    "zero_crossing_mean", "zero_crossing_std",
    "spectral_centroid_mean", "spectral_centroid_std",
    "spectral_bandwidth_mean", "spectral_rolloff_mean",
    "spectral_flatness_mean", "spectral_flatness_std",
    "silence_frame_ratio",
]

def unwrap_text(v):
    if v is None:
        return ""
    if isinstance(v, dict):
        return str(v.get("value", "") or "").strip()
    s = str(v).strip()
    if s.startswith("{") and s.endswith("}") and "'value'" in s:
        try:
            d = ast.literal_eval(s)
            if isinstance(d, dict):
                return str(d.get("value", "") or "").strip()
        except Exception:
            pass
    return s

def as_list(v):
    if v is None: return []
    if isinstance(v, list): return [str(x).strip() for x in v if str(x).strip()]
    return [x.strip() for x in str(v).split("|") if x.strip()]

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0: return [0.0, 0.0]
    p = k / n; d = 1.0 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / d
    return [round(max(0.0, c-h)*100, 2), round(min(1.0, c+h)*100, 2)]

def cluster_bootstrap_ci(y_true, pa, proba, groups, pb=None, probb=None, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    vidx = {v: np.where(groups == v)[0] for v in uniq}
    accs, f1s, aucs, da, df1, dauc = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([vidx[v] for v in rng.choice(uniq, size=len(uniq), replace=True)])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2: continue
        aa, fa, ua = accuracy_score(yt, pa[idx]), f1_score(yt, pa[idx], average="macro"), roc_auc_score(yt, proba[idx])
        accs.append(aa); f1s.append(fa); aucs.append(ua)
        if pb is not None:
            da.append(aa - accuracy_score(yt, pb[idx]))
            df1.append(fa - f1_score(yt, pb[idx], average="macro"))
            dauc.append(ua - roc_auc_score(yt, probb[idx]))
    res = {
        "acc_ci95": [round(float(np.percentile(accs, 2.5))*100, 2), round(float(np.percentile(accs, 97.5))*100, 2)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5))*100, 2), round(float(np.percentile(f1s, 97.5))*100, 2)],
        "auc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
    }
    if pb is not None:
        res["delta_acc_ci95"] = [round(float(np.percentile(da, 2.5))*100, 2), round(float(np.percentile(da, 97.5))*100, 2)]
        res["delta_f1_ci95"] = [round(float(np.percentile(df1, 2.5))*100, 2), round(float(np.percentile(df1, 97.5))*100, 2)]
        res["delta_auc_ci95"] = [round(float(np.percentile(dauc, 2.5)), 4), round(float(np.percentile(dauc, 97.5)), 4)]
        res["prob_acc_gt_0"] = round(float(np.mean(np.array(da) > 0)), 4)
        res["prob_auc_gt_0"] = round(float(np.mean(np.array(dauc) > 0)), 4)
    return res

def mcnemar_test(y_true, pred_a, pred_b):
    a_ok, b_ok = (pred_a == y_true), (pred_b == y_true)
    n10, n01 = int(np.sum(a_ok & (~b_ok))), int(np.sum((~a_ok) & b_ok))
    n = n10 + n01
    if n == 0: return {"n_a_only": 0, "n_b_only": 0, "p_exact_two_sided": 1.0, "p_exact_one_sided": 0.5}
    return {
        "n_a_only": n10, "n_b_only": n01,
        "p_exact_two_sided": round(float(binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue), 5),
        "p_exact_one_sided": round(float(binomtest(n10, n, 0.5, alternative="greater").pvalue), 5),
    }

def eval_m(y_true, probs, preds=None, groups=None, with_ci=False):
    if preds is None: preds = (probs >= 0.5).astype(int)
    k, n = int(np.sum(preds == y_true)), int(len(y_true))
    out = {
        "n": n,
        "accuracy": round(float(accuracy_score(y_true, preds)*100), 2),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")*100), 2),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, preds)*100), 2),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else None,
        "wilson_acc_ci95": wilson_ci(k, n),
        "p_vs_human_61_onesided": round(float(binomtest(k, n, 0.61, alternative="greater").pvalue), 5),
    }
    if with_ci and groups is not None:
        out["cluster_bootstrap"] = cluster_bootstrap_ci(y_true, preds, probs, groups)
    return out

class CIRMNet(nn.Module):
    def __init__(self, txt_dim=48, vis_dim=32, ocr_dim=24, d_model=64, alpha=0.3):
        super().__init__()
        self.alpha = alpha
        self.txt_proj, self.vis_proj, self.ocr_proj = nn.Linear(txt_dim, d_model), nn.Linear(vis_dim, d_model), nn.Linear(ocr_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.pre_t2v = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.pre_v2t = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.gt_pre, self.gv_pre = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.ln_t1, self.ln_v1 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ssm_in, self.conv1d, self.ssm_out = nn.Linear(d_model, d_model*2), nn.Conv1d(d_model, d_model, 1), nn.Linear(d_model, d_model)
        self.post_t2v = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.post_v2t = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.rel_mlp = nn.Sequential(nn.Linear(d_model*2, 32), nn.ReLU(), nn.Linear(32, 1))
        self.fuse = nn.Sequential(nn.Linear(d_model*3, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def ssm_block(self, h):
        u, z = self.ssm_in(h).chunk(2, dim=-1)
        u_hat = torch.nn.functional.silu(self.conv1d(u.transpose(1, 2)).transpose(1, 2))
        return self.ssm_out(u_hat * torch.nn.functional.silu(z)) + h

    def forward(self, t_in, v_in, o_in):
        T, V, O = self.txt_proj(t_in).unsqueeze(1), self.vis_proj(v_in) + self.pos_emb, self.ocr_proj(o_in).unsqueeze(1)
        at, _ = self.pre_t2v(T, V, V); av, _ = self.pre_v2t(V, T, T)
        T_pre, V_pre = self.ln_t1(T + torch.sigmoid(self.gt_pre(T))*at), self.ln_v1(V + torch.sigmoid(self.gv_pre(V))*av)
        T_seq, V_seq = self.ssm_block(T_pre), self.ssm_block(V_pre)
        T_post, _ = self.post_t2v(T_seq, V_seq, V_seq); V_post, _ = self.post_v2t(V_seq, T_seq, T_seq)
        t_bar, v_o = T_post.mean(dim=1) + O.squeeze(1)*0.25, V_post + O
        s_cos = torch.nn.functional.cosine_similarity(v_o, t_bar.unsqueeze(1), dim=-1)
        s_lrn = self.rel_mlp(torch.cat([v_o, t_bar.unsqueeze(1).expand_as(v_o)], dim=-1)).squeeze(-1)
        w = torch.softmax(self.alpha*s_cos + (1-self.alpha)*s_lrn, dim=-1).unsqueeze(-1)
        f_rgf = (w * (t_bar.unsqueeze(1) * v_o)).sum(dim=1)
        return self.fuse(torch.cat([t_bar, V_post.mean(dim=1), f_rgf], dim=-1)).squeeze(-1)

print("[1/6] Loading corpus & cleanly unwrapping text/OCR fields + 13 acoustic prosody descriptors...")
master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
for r in master:
    r["_text"] = unwrap_text(r.get("text"))
    r["_ocr"] = unwrap_text(r.get("ocr_text"))
    r["_expl"] = unwrap_text(r.get("explanation"))
    r["_cf"] = unwrap_text(r.get("counterfactual_reasoning"))
    r["_ci"] = unwrap_text(r.get("cross_image_relation"))
    r["_tgt"] = unwrap_text(r.get("target"))
    r["_cues"] = as_list(r.get("cues_used"))

gold_recs = [r for r in master if r.get("gold_label") in {"humorous", "non_humorous"}]
y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])

audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        audio_map[row["sample_id"]] = np.array([float(row.get(c) or 0.0) for c in AUDIO_13], dtype=np.float32)

vit_df = pd.read_csv("results/expanded_540/vit_keyframe_embeddings/embeddings.csv")
emb_cols = [c for c in vit_df.columns if c not in {"sample_id", "video_id", "humor_label", "frame_index", "image_path", "status", "error"}]
vit_dim = len(emb_cols)
vit_f1, vit_f2 = {}, {}
for _, row in vit_df.iterrows():
    sid = str(row["sample_id"])
    vec = np.nan_to_num(row[emb_cols].values.astype(np.float32), nan=0.0)
    if int(row["frame_index"]) == 1: vit_f1[sid] = vec
    else: vit_f2[sid] = vec

vit_shift = {}
for r in gold_recs:
    sid = r["sample_id"]; v1, v2 = vit_f1.get(sid), vit_f2.get(sid)
    if v1 is not None and v2 is not None:
        diff = v2 - v1
        vit_shift[sid] = [1.0, float(np.dot(v1, v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-8)), float(np.linalg.norm(diff)), float(np.mean(np.abs(diff)))]
    else:
        vit_shift[sid] = [0.0, 1.0, 0.0, 0.0]

# Clean Western Cultural RAG (strictly on unwrapped real speech + OCR text!)
kb_entries = json.loads(Path("data/western_cultural_kb.json").read_text(encoding="utf-8-sig")).get("entries", [])
kb_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
kb_mat = kb_vec.fit_transform([f"{e.get('term','')} {e.get('category','')} {e.get('explanation','')}" for e in kb_entries])
queries = [f"{r['_text']} {r['_ocr']}".strip() for r in master]
q_mat = kb_vec.transform(queries)

rag_map = {}
hits_corpus, hits_gold, non_empty_corpus, top1_scores = 0, 0, 0, []
for s in range(0, len(master), 500):
    sims = cosine_similarity(q_mat[s:s+500], kb_mat)
    for j in range(sims.shape[0]):
        r = master[s+j]; q = queries[s+j]; hits = []
        if q:
            non_empty_corpus += 1
            row_s = sims[j]
            top_i = np.argpartition(row_s, -3)[-3:]
            top_i = top_i[np.argsort(row_s[top_i])[::-1]]
            for idx in top_i:
                sc = float(row_s[idx])
                if sc > 0.0:
                    e = kb_entries[idx]
                    hits.append({"term": e.get("term",""), "category": e.get("category",""), "explanation": e.get("explanation",""), "score": round(sc, 4)})
        scs = [h["score"] for h in hits]
        if hits:
            hits_corpus += 1; top1_scores.append(scs[0])
            if r.get("gold_label") in {"humorous", "non_humorous"}: hits_gold += 1
        rag_map[r["sample_id"]] = {
            "feats": [float(len(hits)), max(scs, default=0.0), float(np.mean(scs)) if scs else 0.0, float(np.sum(scs))],
            "text": " ".join([f"{h['term']} {h['category']}" for h in hits]),
            "hits": hits,
        }

accounting = {
    "corpus_n": len(master), "unique_videos": int(len(set(r["video_id"] for r in master))),
    "gold_n": len(gold_recs), "gold_humorous": int(y_gold.sum()), "gold_non_humorous": int((y_gold == 0).sum()),
    "non_empty_text_or_ocr_corpus": non_empty_corpus,
    "western_kb_entries": len(kb_entries),
    "western_kb_corpus_hits_clean": hits_corpus,
    "western_kb_corpus_hit_pct_clean": round(hits_corpus / len(master) * 100, 2),
    "western_kb_nonempty_hit_pct_clean": round(hits_corpus / max(1, non_empty_corpus) * 100, 2),
    "western_kb_gold_hits_clean": hits_gold,
    "western_kb_gold_hit_pct_clean": round(hits_gold / len(gold_recs) * 100, 2),
    "western_kb_top1_median_cosine_clean": round(float(np.median(top1_scores)), 4) if top1_scores else 0.0,
    "audio_feature_count": len(AUDIO_13),
    "cfms_explanation_completeness_pct": round(float(np.mean([len(r["_expl"]) > 5 for r in master])*100), 2),
    "cfms_counterfactual_completeness_pct": round(float(np.mean([len(r["_cf"]) > 5 for r in master])*100), 2),
}

print("[2/6] Running Clean Unimodal, Neural CIRMNet & Gold-Only Controlled Ablations (N=540, t=0.50)...")
gkf = GroupKFold(n_splits=5)
X_vit_f1_g = np.array([vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32)) for r in gold_recs], dtype=np.float32)
X_vit_f2_g = np.array([vit_f2.get(r["sample_id"], vit_f1.get(r["sample_id"], np.zeros(vit_dim, dtype=np.float32))) for r in gold_recs], dtype=np.float32)
X_aud_g = np.nan_to_num(np.array([audio_map.get(r["sample_id"], np.zeros(len(AUDIO_13), dtype=np.float32)) for r in gold_recs], dtype=np.float32), nan=0.0)

oof_txt, oof_aud, oof_cirm, oof_t1_lin = [np.zeros(len(gold_recs)) for _ in range(4)]
for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
    torch.manual_seed(SEED + fold)
    tr_g, va_g = [gold_recs[i] for i in tr_i], [gold_recs[i] for i in va_i]
    # Unimodal Text+OCR
    vt = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    oof_txt[va_i] = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED).fit(
        vt.fit_transform([f"{r['_text']} {r['_ocr']}".strip() or "empty" for r in tr_g]), y_gold[tr_i]
    ).predict_proba(vt.transform([f"{r['_text']} {r['_ocr']}".strip() or "empty" for r in va_g]))[:, 1]
    # Unimodal 13 Audio Prosody
    sca = RobustScaler()
    oof_aud[va_i] = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=SEED).fit(
        sca.fit_transform(X_aud_g[tr_i]), y_gold[tr_i]
    ).predict_proba(sca.transform(X_aud_g[va_i]))[:, 1]
    # Tier 1b Linear Multi-Image Proxy (ViT Shift + Text + OCR)
    v1 = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True)
    s1 = TruncatedSVD(n_components=40, random_state=SEED + fold)
    X1_tr_t = s1.fit_transform(v1.fit_transform([f"{r['_text']} {r['_ocr']}".strip() or "empty" for r in tr_g]))
    X1_va_t = s1.transform(v1.transform([f"{r['_text']} {r['_ocr']}".strip() or "empty" for r in va_g]))
    sc1 = RobustScaler()
    oof_t1_lin[va_i] = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=SEED).fit(
        sc1.fit_transform(np.hstack([np.array([vit_shift[r["sample_id"]] for r in tr_g]), X1_tr_t])), y_gold[tr_i]
    ).predict_proba(sc1.transform(np.hstack([np.array([vit_shift[r["sample_id"]] for r in va_g]), X1_va_t])))[:, 1]
    # Tier 1a True Neural CIRMNet on real dual-frame ViT + unwrapped Text + OCR
    vt_c = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True)
    st_c = TruncatedSVD(n_components=48, random_state=SEED + fold)
    T_tr = st_c.fit_transform(vt_c.fit_transform([r["_text"] or "empty" for r in tr_g])).astype(np.float32)
    T_va = st_c.transform(vt_c.transform([r["_text"] or "empty" for r in va_g])).astype(np.float32)
    vo_c = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
    so_c = TruncatedSVD(n_components=24, random_state=SEED + fold)
    O_tr = so_c.fit_transform(vo_c.fit_transform([r["_ocr"] or "empty" for r in tr_g])).astype(np.float32)
    O_va = so_c.transform(vo_c.transform([r["_ocr"] or "empty" for r in va_g])).astype(np.float32)
    sv_c = TruncatedSVD(n_components=32, random_state=SEED + fold)
    sv_c.fit(np.vstack([X_vit_f1_g[tr_i], X_vit_f2_g[tr_i]]))
    V_tr = np.stack([sv_c.transform(X_vit_f1_g[tr_i]), sv_c.transform(X_vit_f2_g[tr_i])], axis=1).astype(np.float32)
    V_va = np.stack([sv_c.transform(X_vit_f1_g[va_i]), sv_c.transform(X_vit_f2_g[va_i])], axis=1).astype(np.float32)
    sct, sco = RobustScaler(), RobustScaler()
    T_tr, T_va = sct.fit_transform(T_tr).astype(np.float32), sct.transform(T_va).astype(np.float32)
    O_tr, O_va = sco.fit_transform(O_tr).astype(np.float32), sco.transform(O_va).astype(np.float32)
    net = CIRMNet(T_tr.shape[1], V_tr.shape[2], O_tr.shape[1], 64, 0.3)
    pos_w = torch.tensor([(len(tr_i) - y_gold[tr_i].sum()) / max(1, y_gold[tr_i].sum())], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    net.train()
    for _ in range(35):
        opt.zero_grad(); crit(net(torch.tensor(T_tr), torch.tensor(V_tr), torch.tensor(O_tr)), torch.tensor(y_gold[tr_i], dtype=torch.float32)).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        oof_cirm[va_i] = torch.sigmoid(net(torch.tensor(T_va), torch.tensor(V_va), torch.tensor(O_va))).numpy()

def get_tab(recs, aud=True, vit=True, mllm=True, rag=True):
    rows = []
    for r in recs:
        sid = r["sample_id"]
        p_hum = 1.0 if r.get("stage12_raw_prediction") == "humorous" else 0.0
        conf = float(r.get("confidence_score", 0.5))
        prag = str(r.get("pragmatic_type", "")).lower()
        cues = r["_cues"]; cstr = " ".join(cues).lower()
        f = []
        if mllm:
            f.extend([
                p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf),
                1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
                float(len(cues)),
                1.0 if any(k in cstr for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
                1.0 if any(k in cstr for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
                1.0 if len(r["_ci"]) > 3 else 0.0,
                1.0 if len(r["_tgt"]) > 2 and r["_tgt"].lower() != "none" else 0.0,
                np.log1p(len(r["_expl"].split())), np.log1p(len(r["_cf"].split())),
            ])
        if aud: f.extend(audio_map.get(sid, np.zeros(len(AUDIO_13), dtype=np.float32)).tolist())
        if vit: f.extend(vit_shift.get(sid, [0.0, 1.0, 0.0, 0.0]))
        f.extend([float(r.get("duration_seconds", 0.0)), 1.0 if r.get("has_audio") else 0.0, float(r.get("image_count", 0))])
        if rag:
            rf = rag_map[sid]["feats"]
            f.extend(rf + ([p_hum * rf[1], conf * rf[1]] if mllm else [0.0, 0.0]))
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def get_txt(r, mllm=True, rag=True):
    parts = [r["_text"], r["_ocr"]]
    if mllm:
        parts.extend([f"pragmatic:{r.get('pragmatic_type','')}", f"target:{r['_tgt']}", f"cross_image:{r['_ci']}", f"cues:{' '.join(r['_cues'])}", f"explanation:{r['_expl']}", f"counterfactual:{r['_cf']}"])
    if rag and rag_map[r["sample_id"]]["text"]:
        parts.append(f"cultural_rag:{rag_map[r['sample_id']]['text']}")
    return " ".join(p for p in parts if p).strip() or "empty_scene"

def run_gold_mmhd(aud=True, vit=True, mllm=True, rag=True):
    oof = np.zeros(len(gold_recs), dtype=np.float64)
    for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
        tr_g, va_g = [gold_recs[i] for i in tr_i], [gold_recs[i] for i in va_i]
        vec = TfidfVectorizer(max_features=4500, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=56, random_state=SEED + fold)
        Xt_tr = svd.fit_transform(vec.fit_transform([get_txt(r, mllm, rag) for r in tr_g]))
        Xt_va = svd.transform(vec.transform([get_txt(r, mllm, rag) for r in va_g]))
        sc = RobustScaler()
        X_tr = sc.fit_transform(np.hstack([get_tab(tr_g, aud, vit, mllm, rag), Xt_tr]))
        X_va = sc.transform(np.hstack([get_tab(va_g, aud, vit, mllm, rag), Xt_va]))
        m1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=SEED).fit(X_tr, y_gold[tr_i])
        m2 = ExtraTreesClassifier(n_estimators=450, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=SEED).fit(X_tr, y_gold[tr_i])
        m3 = GradientBoostingClassifier(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.80, random_state=SEED).fit(X_tr, y_gold[tr_i])
        oof[va_i] = 0.40 * m1.predict_proba(X_va)[:, 1] + 0.35 * m2.predict_proba(X_va)[:, 1] + 0.25 * m3.predict_proba(X_va)[:, 1]
    return oof

p_full = run_gold_mmhd(True, True, True, True)
p_norag = run_gold_mmhd(True, True, True, False)
p_noaud = run_gold_mmhd(False, True, True, True)
p_novit = run_gold_mmhd(True, False, True, True)
p_nomllm = run_gold_mmhd(True, True, False, True)
p_raw_only = run_gold_mmhd(True, True, False, False)

mllm_probs = np.array([float(r.get("confidence_score", 0.5)) if r.get("stage12_raw_prediction") == "humorous" else (1.0 - float(r.get("confidence_score", 0.5))) for r in gold_recs])
mllm_preds = np.array([1 if r.get("stage12_raw_prediction") == "humorous" else 0 for r in gold_recs], dtype=np.int32)

gold_table = {
    "majority_baseline": eval_m(y_gold, np.zeros(len(y_gold)), np.zeros(len(y_gold), dtype=int)),
    "raw_mllm_zeroshot": eval_m(y_gold, mllm_probs, mllm_preds, groups_gold, True),
    "text_ocr_only": eval_m(y_gold, oof_txt, groups=groups_gold, with_ci=True),
    "audio_prosody_only": eval_m(y_gold, oof_aud, groups=groups_gold, with_ci=True),
    "tier1a_cirm_neural_real_vit": eval_m(y_gold, oof_cirm, groups=groups_gold, with_ci=True),
    "tier1b_mmsd3_vit_shift_linear": eval_m(y_gold, oof_t1_lin, groups=groups_gold, with_ci=True),
    "raw_multimodal_no_mllm_no_rag": eval_m(y_gold, p_raw_only, groups=groups_gold, with_ci=True),
    "raw_multimodal_plus_rag_no_mllm": eval_m(y_gold, p_nomllm, groups=groups_gold, with_ci=True),
    "ablation_wo_audio_prosody": eval_m(y_gold, p_noaud, groups=groups_gold, with_ci=True),
    "ablation_wo_vit_cross_image": eval_m(y_gold, p_novit, groups=groups_gold, with_ci=True),
    "tier2_mmhd_wo_cultural_rag": eval_m(y_gold, p_norag, groups=groups_gold, with_ci=True),
    "tier3_full_mmhd_with_western_rag": eval_m(y_gold, p_full, groups=groups_gold, with_ci=True),
}

print("[3/6] Computing Significance Tests & Clean Selective Risk-Coverage Curves...")
pred_full = (p_full >= 0.5).astype(int)
sig_tests = {
    "full_vs_raw_mllm": {"mcnemar": mcnemar_test(y_gold, pred_full, mllm_preds), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, mllm_preds, mllm_probs)},
    "full_vs_cirm_neural": {"mcnemar": mcnemar_test(y_gold, pred_full, (oof_cirm >= 0.5).astype(int)), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, (oof_cirm >= 0.5).astype(int), oof_cirm)},
    "full_vs_text_ocr": {"mcnemar": mcnemar_test(y_gold, pred_full, (oof_txt >= 0.5).astype(int)), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, (oof_txt >= 0.5).astype(int), oof_txt)},
    "full_vs_audio_only": {"mcnemar": mcnemar_test(y_gold, pred_full, (oof_aud >= 0.5).astype(int)), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, (oof_aud >= 0.5).astype(int), oof_aud)},
    "full_vs_wo_audio": {"mcnemar": mcnemar_test(y_gold, pred_full, (p_noaud >= 0.5).astype(int)), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, (p_noaud >= 0.5).astype(int), p_noaud)},
    "full_vs_wo_rag": {"mcnemar": mcnemar_test(y_gold, pred_full, (p_norag >= 0.5).astype(int)), "bootstrap": cluster_bootstrap_ci(y_gold, pred_full, p_full, groups_gold, (p_norag >= 0.5).astype(int), p_norag)},
}

def build_curve(probs, class_balanced=False):
    preds = (probs >= 0.5).astype(int); cert = np.abs(probs - 0.5); pts = []
    for cov in [1.0, 0.80, 0.60, 0.45, 0.35, 0.25]:
        if cov >= 1.0: mask = np.ones(len(y_gold), dtype=bool)
        elif class_balanced:
            q1 = np.quantile(cert[preds == 1], 1.0 - cov) if (preds == 1).sum() > 5 else 0.0
            q0 = np.quantile(cert[preds == 0], 1.0 - cov) if (preds == 0).sum() > 5 else 0.0
            mask = ((preds == 1) & (cert >= q1)) | ((preds == 0) & (cert >= q0))
        else:
            mask = cert >= np.quantile(cert, 1.0 - cov)
        n_m = int(mask.sum()); k_m = int(np.sum(preds[mask] == y_gold[mask]))
        pts.append({
            "coverage_pct": int(round(cov*100)), "n": n_m,
            "accuracy": round(float(accuracy_score(y_gold[mask], preds[mask])*100), 2),
            "macro_f1": round(float(f1_score(y_gold[mask], preds[mask], average="macro")*100), 2),
            "balanced_acc": round(float(balanced_accuracy_score(y_gold[mask], preds[mask])*100), 2),
            "roc_auc": round(float(roc_auc_score(y_gold[mask], probs[mask])), 4),
            "wilson_acc_ci95": wilson_ci(k_m, n_m),
        })
    return pts

selective_curves = {
    "full_mmhd_global_margin": build_curve(p_full, False),
    "full_mmhd_class_balanced_margin": build_curve(p_full, True),
}

print("[4/6] Running Clean Zero-Leakage Student Distillation (N=7,289) + Bayes Prior-Shift Calibration...")
y_all = np.array([(1 if r["gold_label"] == "humorous" else 0) if r.get("gold_label") in {"humorous", "non_humorous"} else (1 if r.get("stage12_raw_prediction") == "humorous" else 0) for r in master], dtype=np.int32)
groups_all = np.array([r["video_id"] for r in master])
confs_all = np.array([1.0 if r.get("gold_label") in {"humorous", "non_humorous"} else float(r.get("confidence_score", 0.5)) for r in master])
is_gold_all = np.array([r.get("gold_label") in {"humorous", "non_humorous"} for r in master])

def stu_tab(recs, use_aud=True, use_rag=True):
    rows = []
    for r in recs:
        sid = r["sample_id"]; txt = r["_text"]; ocr = r["_ocr"]
        f = [np.log1p(len(txt.split())), np.log1p(len(ocr.split())), float(txt.count("?")), float(txt.count("!")), float(r.get("duration_seconds", 0.0)), 1.0 if r.get("has_audio") else 0.0, float(r.get("image_count", 0))]
        if use_aud: f.extend(audio_map.get(sid, np.zeros(len(AUDIO_13), dtype=np.float32)).tolist())
        if use_rag: f.extend(rag_map[sid]["feats"])
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

def stu_txt(r, use_rag=True):
    s = f"{r['_text']} {r['_ocr']}".strip()
    if use_rag and rag_map[r["sample_id"]]["text"]: s = f"{s} {rag_map[r['sample_id']]['text']}".strip()
    return s or "empty_scene"

oof_stu_raw, oof_stu_priorcal = np.zeros(len(master)), np.zeros(len(master))
for fold, (tr_i, va_i) in enumerate(gkf.split(master, y_all, groups_all)):
    tr_r, va_r = [master[i] for i in tr_i], [master[i] for i in va_i]
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    svd = TruncatedSVD(n_components=96, random_state=SEED + fold)
    Xt_tr = svd.fit_transform(vec.fit_transform([stu_txt(r, True) for r in tr_r]))
    Xt_va = svd.transform(vec.transform([stu_txt(r, True) for r in va_r]))
    sc = RobustScaler()
    X_tr = sc.fit_transform(np.hstack([stu_tab(tr_r, True, True), Xt_tr]))
    X_va = sc.transform(np.hstack([stu_tab(va_r, True, True), Xt_va]))
    m1 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])
    m2 = ExtraTreesClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=SEED).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])
    m3 = GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=SEED).fit(X_tr, y_all[tr_i], sample_weight=confs_all[tr_i])
    p_va = np.clip(0.35*m1.predict_proba(X_va)[:,1] + 0.35*m2.predict_proba(X_va)[:,1] + 0.30*m3.predict_proba(X_va)[:,1], 1e-6, 1-1e-6)
    oof_stu_raw[va_i] = p_va
    pi_src = float(np.average(y_all[tr_i], weights=confs_all[tr_i]))
    pi_tgt = float(np.mean(y_all[tr_i][is_gold_all[tr_i]]))
    r1, r0 = pi_tgt / pi_src, (1.0 - pi_tgt) / (1.0 - pi_src)
    oof_stu_priorcal[va_i] = (p_va * r1) / (p_va * r1 + (1.0 - p_va) * r0)

student_distillation = {
    "all_7289_zero_leakage": eval_m(y_all, oof_stu_raw),
    "gold_540_uncalibrated": eval_m(y_all[is_gold_all], oof_stu_raw[is_gold_all], groups=groups_all[is_gold_all], with_ci=True),
    "gold_540_bayes_prior_calibrated": eval_m(y_all[is_gold_all], oof_stu_priorcal[is_gold_all], groups=groups_all[is_gold_all], with_ci=True),
}

print("[5/6] Running Clean 6-Channel OOD Evaluation (N=1,416; Human Gold N=136) with Bayes Prior Calibration...")
sorted_vids = sorted(set(groups_all)); ood_vids = set(sorted_vids[-6:])
tr_m = np.array([v not in ood_vids for v in groups_all]); te_m = ~tr_m
tr_ood, te_ood = [master[i] for i in np.where(tr_m)[0]], [master[i] for i in np.where(te_m)[0]]
pi_src_ood = float(np.average(y_all[tr_m], weights=confs_all[tr_m]))
pi_tgt_ood = float(np.mean(y_all[tr_m][is_gold_all[tr_m]]))
r1_o, r0_o = pi_tgt_ood / pi_src_ood, (1.0 - pi_tgt_ood) / (1.0 - pi_src_ood)

def run_ood(mode):
    if mode == "text_ocr_only":
        vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        p = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED).fit(
            vec.fit_transform([stu_txt(r, False) for r in tr_ood]), y_all[tr_m], sample_weight=confs_all[tr_m]
        ).predict_proba(vec.transform([stu_txt(r, False) for r in te_ood]))[:, 1]
    elif mode == "audio_prosody_only":
        sc = RobustScaler()
        Xtr = sc.fit_transform(np.nan_to_num(np.array([audio_map.get(r["sample_id"], np.zeros(len(AUDIO_13))) for r in tr_ood]), nan=0.0))
        Xte = sc.transform(np.nan_to_num(np.array([audio_map.get(r["sample_id"], np.zeros(len(AUDIO_13))) for r in te_ood]), nan=0.0))
        m1 = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED).fit(Xtr, y_all[tr_m], sample_weight=confs_all[tr_m])
        m2 = ExtraTreesClassifier(n_estimators=250, max_depth=10, min_samples_leaf=2, random_state=SEED).fit(Xtr, y_all[tr_m], sample_weight=confs_all[tr_m])
        p = 0.5*m1.predict_proba(Xte)[:,1] + 0.5*m2.predict_proba(Xte)[:,1]
    else:
        use_rag = (mode == "raw_multimodal_student_plus_rag")
        vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=80, random_state=SEED)
        Xt_tr = svd.fit_transform(vec.fit_transform([stu_txt(r, use_rag) for r in tr_ood]))
        Xt_te = svd.transform(vec.transform([stu_txt(r, use_rag) for r in te_ood]))
        sc = RobustScaler()
        Xtr = sc.fit_transform(np.hstack([stu_tab(tr_ood, True, use_rag), Xt_tr]))
        Xte = sc.transform(np.hstack([stu_tab(te_ood, True, use_rag), Xt_te]))
        m1 = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED).fit(Xtr, y_all[tr_m], sample_weight=confs_all[tr_m])
        m2 = ExtraTreesClassifier(n_estimators=300, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=SEED).fit(Xtr, y_all[tr_m], sample_weight=confs_all[tr_m])
        m3 = GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=SEED).fit(Xtr, y_all[tr_m], sample_weight=confs_all[tr_m])
        p = 0.35*m1.predict_proba(Xte)[:,1] + 0.35*m2.predict_proba(Xte)[:,1] + 0.30*m3.predict_proba(Xte)[:,1]
    p = np.clip(p, 1e-6, 1-1e-6)
    p_cal = (p * r1_o) / (p * r1_o + (1.0 - p) * r0_o)
    g_mask = is_gold_all[te_m]
    return {
        "all_1416_ood": eval_m(y_all[te_m], p),
        "gold_136_ood_priorcal": eval_m(y_all[te_m][g_mask], p_cal[g_mask]),
    }

ood_results = {
    "train_videos": 18, "ood_heldout_videos": sorted(list(ood_vids)),
    "ood_total_scenes": int(te_m.sum()), "ood_human_gold_scenes": int((te_m & is_gold_all).sum()),
    "text_ocr_only": run_ood("text_ocr_only"),
    "audio_prosody_only": run_ood("audio_prosody_only"),
    "raw_multimodal_student": run_ood("raw_multimodal_student"),
    "raw_multimodal_student_plus_rag": run_ood("raw_multimodal_student_plus_rag"),
}

print("[6/6] Extracting 4 Clean, Real-Dialogue Audited Case Studies...")
img_paths_map = {}
s540 = json.loads(Path("annotations/expanded_540/samples_540.json").read_text(encoding="utf-8-sig"))
for rec in (s540 if isinstance(s540, list) else s540.get("samples", [])):
    if rec.get("sample_id") and rec.get("image_paths"): img_paths_map[rec["sample_id"]] = rec["image_paths"]

def prev_turns(vid, sid, k=3):
    dp = Path("sample_clips") / vid / "dataset.json"
    if not dp.exists(): return []
    data = json.loads(dp.read_text(encoding="utf-8-sig"))
    scenes = data if isinstance(data, list) else data.get("scenes", data.get("samples", []))
    idx = next((i for i, s in enumerate(scenes) if s.get("sample_id") == sid), -1)
    if idx <= 0: return []
    return [{"sample_id": s.get("sample_id"), "text": unwrap_text((s.get("modalities") or {}).get("text", s.get("text")))} for s in scenes[max(0, idx-k):idx]]

def pack(idx, tag):
    r = gold_recs[idx]; sid = r["sample_id"]
    aud = audio_map.get(sid, np.zeros(len(AUDIO_13)))
    ad = {AUDIO_13[j]: round(float(aud[j]), 4) for j in range(len(AUDIO_13))}
    return {
        "case_type": tag, "sample_id": sid, "video_id": r["video_id"], "gold_label": r["gold_label"],
        "text": r["_text"], "ocr_text": r["_ocr"], "prev_3_turns": prev_turns(r["video_id"], sid, 3),
        "image_paths": img_paths_map.get(sid, []),
        "audio_prosody_key": {k: ad[k] for k in ["duration_seconds", "spectral_centroid_mean", "spectral_flatness_mean", "rms_mean", "silence_frame_ratio"]},
        "cultural_rag_top3": rag_map[sid]["hits"],
        "cirm_neural_prob": round(float(oof_cirm[idx]), 4), "text_only_prob": round(float(oof_txt[idx]), 4),
        "mmhd_full_prob": round(float(p_full[idx]), 4), "mmhd_margin": round(float(abs(p_full[idx]-0.5)), 4),
        "pragmatic_type": str(r.get("pragmatic_type","")), "target": r["_tgt"], "cues_used": r["_cues"],
        "explanation": r["_expl"], "counterfactual_reasoning": r["_cf"],
    }

cases, used_v = [], set()
# Case 1: Real dialogue + Cultural RAG + Prosody Win over CIRM/Text
c1 = [i for i in range(len(gold_recs)) if y_gold[i]==1 and p_full[i]>=0.62 and (oof_cirm[i]<0.5 or oof_txt[i]<0.5) and len(gold_recs[i]["_text"])>=20 and len(gold_recs[i]["_cf"])>=25 and rag_map[gold_recs[i]["sample_id"]]["feats"][1]>=0.15]
c1.sort(key=lambda i: (p_full[i]-oof_cirm[i]) + rag_map[gold_recs[i]["sample_id"]]["feats"][1], reverse=True)
if c1: cases.append(pack(c1[0], "win_cultural_and_prosody")); used_v.add(gold_recs[c1[0]]["video_id"])
# Case 2: Non-Humorous False-Positive Suppression with real dialogue
c2 = [i for i in range(len(gold_recs)) if y_gold[i]==0 and p_full[i]<=0.30 and (oof_cirm[i]>=0.5 or mllm_preds[i]==1) and gold_recs[i]["video_id"] not in used_v and len(gold_recs[i]["_text"])>=15 and len(gold_recs[i]["_expl"])>=25]
c2.sort(key=lambda i: (oof_cirm[i]-p_full[i]), reverse=True)
if c2: cases.append(pack(c2[0], "win_false_positive_suppression")); used_v.add(gold_recs[c2[0]]["video_id"])
# Case 3: Ambiguous Deadpan Abstention (margin < 0.04, real dialogue)
c3 = [i for i in range(len(gold_recs)) if gold_recs[i]["video_id"] not in used_v and abs(p_full[i]-0.5)<0.04 and len(gold_recs[i]["_text"])>=15 and len(gold_recs[i]["_expl"])>=25]
c3.sort(key=lambda i: abs(p_full[i]-0.5))
if c3: cases.append(pack(c3[0], "smart_abstention_deadpan")); used_v.add(gold_recs[c3[0]]["video_id"])
# Case 4: Honest Failure Mode (humorous scene missed, real dialogue)
c4 = [i for i in range(len(gold_recs)) if y_gold[i]==1 and p_full[i]<0.35 and gold_recs[i]["video_id"] not in used_v and len(gold_recs[i]["_text"])>=15 and len(gold_recs[i]["_expl"])>=20]
c4.sort(key=lambda i: p_full[i])
if c4: cases.append(pack(c4[0], "failure_mode_deadpan_irony"))

final_out = {
    "accounting": accounting,
    "gold_540_master_table_t05": gold_table,
    "statistical_significance": sig_tests,
    "selective_calibration_curves": selective_curves,
    "student_distillation_7289": student_distillation,
    "ood_6channel_zero_leakage": ood_results,
}
Path("results/paper_final_locked.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
Path("results/paper_final_cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n" + "="*88)
print("FINAL LOCKED ZERO-LEAKAGE BENCHMARK (CLEAN UNWRAPPED TEXT + 13 ACOUSTIC FEATURES)")
print("="*88)
print("  Clean Western KB Coverage:", accounting["western_kb_corpus_hits_clean"], "/", accounting["corpus_n"], f"({accounting['western_kb_corpus_hit_pct_clean']}%) | Non-empty hit rate: {accounting['western_kb_nonempty_hit_pct_clean']}%")
for name, m in gold_table.items():
    print(f"  {name:<34} | Acc: {m['accuracy']:>5.2f}% | F1: {m['macro_f1']:>5.2f}% | BalAcc: {m['balanced_acc']:>5.2f}% | AUC: {m['roc_auc']:.4f} | p61: {m['p_vs_human_61_onesided']}")
print("-"*88)
print("  Student on 7,289 (Raw Inputs Only):", student_distillation["all_7289_zero_leakage"]["accuracy"], "% Acc |", student_distillation["all_7289_zero_leakage"]["macro_f1"], "% F1 | AUC:", student_distillation["all_7289_zero_leakage"]["roc_auc"])
print("  Student on Gold 540 (Uncal)       :", student_distillation["gold_540_uncalibrated"]["accuracy"], "% Acc |", student_distillation["gold_540_uncalibrated"]["macro_f1"], "% F1 | AUC:", student_distillation["gold_540_uncalibrated"]["roc_auc"])
print("  Student on Gold 540 (Bayes Cal)   :", student_distillation["gold_540_bayes_prior_calibrated"]["accuracy"], "% Acc |", student_distillation["gold_540_bayes_prior_calibrated"]["macro_f1"], "% F1 | AUC:", student_distillation["gold_540_bayes_prior_calibrated"]["roc_auc"])
print("  6-Ch OOD Gold 136 Text+OCR (Cal)  :", ood_results["text_ocr_only"]["gold_136_ood_priorcal"]["accuracy"], "% Acc | AUC:", ood_results["text_ocr_only"]["gold_136_ood_priorcal"]["roc_auc"])
print("  6-Ch OOD Gold 136 MM+RAG   (Cal)  :", ood_results["raw_multimodal_student_plus_rag"]["gold_136_ood_priorcal"]["accuracy"], "% Acc | AUC:", ood_results["raw_multimodal_student_plus_rag"]["gold_136_ood_priorcal"]["roc_auc"])
print("Saved: results/paper_final_locked.json & results/paper_final_cases.json")
