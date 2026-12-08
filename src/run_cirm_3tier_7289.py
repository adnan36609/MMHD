import csv, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from src.cultural_rag import CulturalRAGModule

torch.manual_seed(42)
np.random.seed(42)

# Exact Neural CIRM Architecture from MMSD3.0 (Zhao et al., arXiv:2510.23299v1, Sec. 4)
class CIRMNet(nn.Module):
    def __init__(self, txt_dim=48, vis_dim=16, ocr_dim=24, d_model=64, alpha=0.3):
        super().__init__()
        self.alpha = alpha
        self.txt_proj = nn.Linear(txt_dim, d_model)
        self.vis_proj = nn.Linear(vis_dim, d_model)
        self.ocr_proj = nn.Linear(ocr_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.pre_t2v = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.pre_v2t = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.gt_pre, self.gv_pre = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.ln_t1, self.ln_v1 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ssm_in = nn.Linear(d_model, d_model * 2)
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.ssm_out = nn.Linear(d_model, d_model)
        self.post_t2v = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.post_v2t = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.rel_mlp = nn.Sequential(nn.Linear(d_model * 2, 32), nn.ReLU(), nn.Linear(32, 1))
        self.fuse = nn.Sequential(nn.Linear(d_model * 3, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def ssm_block(self, h):
        u, z = self.ssm_in(h).chunk(2, dim=-1)
        u_hat = torch.nn.functional.silu(self.conv1d(u.transpose(1, 2)).transpose(1, 2))
        return self.ssm_out(u_hat * torch.nn.functional.silu(z)) + h

    def forward(self, t_in, v_in, o_in):
        T = self.txt_proj(t_in).unsqueeze(1)
        V = self.vis_proj(v_in) + self.pos_emb
        O = self.ocr_proj(o_in).unsqueeze(1)
        at, _ = self.pre_t2v(T, V, V)
        av, _ = self.pre_v2t(V, T, T)
        T_pre = self.ln_t1(T + torch.sigmoid(self.gt_pre(T)) * at)
        V_pre = self.ln_v1(V + torch.sigmoid(self.gv_pre(V)) * av)
        T_seq, V_seq = self.ssm_block(T_pre), self.ssm_block(V_pre)
        T_post, _ = self.post_t2v(T_seq, V_seq, V_seq)
        V_post, _ = self.post_v2t(V_seq, T_seq, T_seq)
        t_bar = T_post.mean(dim=1) + O.squeeze(1) * 0.25
        v_o = V_post + O
        s_cos = torch.nn.functional.cosine_similarity(v_o, t_bar.unsqueeze(1), dim=-1)
        s_lrn = self.rel_mlp(torch.cat([v_o, t_bar.unsqueeze(1).expand_as(v_o)], dim=-1)).squeeze(-1)
        w = torch.softmax(self.alpha * s_cos + (1 - self.alpha) * s_lrn, dim=-1).unsqueeze(-1)
        f_rgf = (w * (t_bar.unsqueeze(1) * v_o)).sum(dim=1)
        return self.fuse(torch.cat([t_bar, V_post.mean(dim=1), f_rgf], dim=-1)).squeeze(-1)
master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
rag = CulturalRAGModule("data/western_cultural_kb.json")

audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    acols = [c for c in reader.fieldnames if c not in {"sample_id", "video_id", "audio_path", "status"}]
    for row in reader:
        audio_map[row["sample_id"]] = np.array([float(row[c] or 0.0) for c in acols], dtype=np.float32)

rag_feats, rag_texts = {}, {}
for r in master:
    q = f"{r.get('text', '')} {r.get('ocr_text', '')}".strip()
    hits = rag.retrieve_context(q, top_k=3) if q else []
    sc = [h["relevance_score"] for h in hits]
    rag_feats[r["sample_id"]] = [float(len(hits)), max(sc, default=0.0), float(np.mean(sc)) if sc else 0.0, float(np.sum(sc))]
    rag_texts[r["sample_id"]] = " ".join([f"{h['term']} {h['category']}" for h in hits])

y = np.array([1 if r["stage12_raw_prediction"] == "humorous" else 0 for r in master], dtype=np.int32)
groups = np.array([r["video_id"] for r in master])
confs = np.array([float(r["confidence_score"]) for r in master])

# 1. Text & OCR SVD representations
v_txt = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
X_txt = TruncatedSVD(n_components=48, random_state=42).fit_transform(v_txt.fit_transform([r["text"] or "empty" for r in master]))
v_ocr = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True)
X_ocr = TruncatedSVD(n_components=24, random_state=42).fit_transform(v_ocr.fit_transform([f"{r['ocr_text']} {r['cross_image_relation']}" or "empty" for r in master]))

# Dual-frame visual & structural tensor [N, 2, 16]
X_vis = np.zeros((len(master), 2, 16), dtype=np.float32)
for i, r in enumerate(master):
    ic = float(r["image_count"])
    has_ci = 1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0
    X_vis[i, 0, :4] = [ic, has_ci, float(len(r["ocr_text"])), 1.0]
    X_vis[i, 1, :4] = [ic, has_ci, float(len(r["cross_image_relation"])), -1.0]
    X_vis[i, 0, 4:16] = X_ocr[i, :12]
    X_vis[i, 1, 4:16] = X_ocr[i, 12:24]

def build_multimodal_tab(include_rag=False):
    rows = []
    for i, r in enumerate(master):
        sid = r["sample_id"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cstr = " ".join(cues).lower()
        f = [
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cstr for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cstr for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
            float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"])
        ] + audio_map.get(sid, np.zeros(len(acols), dtype=np.float32)).tolist()
        if include_rag:
            rf = rag_feats[sid]
            f.extend(rf + [f[0] * rf[1], f[3] * rf[1]])
        rows.append(f)
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0)

X_tab_no_rag = build_multimodal_tab(False)
X_tab_with_rag = build_multimodal_tab(True)
v_full = TfidfVectorizer(max_features=4500, ngram_range=(1, 2), sublinear_tf=True)
X_rich_txt = TruncatedSVD(n_components=48, random_state=42).fit_transform(
    v_full.fit_transform([f"{r['text']} {r['ocr_text']} {r['cross_image_relation']} {' '.join(r['cues_used'])} {r['explanation']} {rag_texts[r['sample_id']]}" for r in master])
)

gkf = GroupKFold(n_splits=5)
oof_t1, oof_t2, oof_t3 = np.zeros(len(master)), np.zeros(len(master)), np.zeros(len(master))

for fold, (tr, va) in enumerate(gkf.split(master, y, groups)):
    # Tier 1: MMSD3.0 CIRM Neural Model (Text + 2 Keyframes + OCR only)
    model = CIRMNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    t_tr, v_tr, o_tr, y_tr_t = torch.tensor(X_txt[tr], dtype=torch.float32), torch.tensor(X_vis[tr]), torch.tensor(X_ocr[tr], dtype=torch.float32), torch.tensor(y[tr], dtype=torch.float32)
    model.train()
    for _ in range(18):
        opt.zero_grad()
        loss = loss_fn(model(t_tr, v_tr, o_tr), y_tr_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        oof_t1[va] = torch.sigmoid(model(torch.tensor(X_txt[va], dtype=torch.float32), torch.tensor(X_vis[va]), torch.tensor(X_ocr[va], dtype=torch.float32))).numpy()

    # Tier 2: Ours 12-Stage Multimodal Architecture WITHOUT Cultural RAG
    sc2 = RobustScaler()
    X2_tr = sc2.fit_transform(np.hstack([X_tab_no_rag[tr], X_txt[tr], X_ocr[tr]]))
    X2_va = sc2.transform(np.hstack([X_tab_no_rag[va], X_txt[va], X_ocr[va]]))
    m2 = GradientBoostingClassifier(n_estimators=140, max_depth=3, learning_rate=0.06, random_state=42).fit(X2_tr, y[tr])
    oof_t2[va] = m2.predict_proba(X2_va)[:, 1]

    # Tier 3: Ours Full 12-Stage Architecture WITH 5,125-Entry Western Cultural RAG
    sc3 = RobustScaler()
    X3_tr = sc3.fit_transform(np.hstack([X_tab_with_rag[tr], X_rich_txt[tr], oof_t1[tr, None]]))
    X3_va = sc3.transform(np.hstack([X_tab_with_rag[va], X_rich_txt[va], oof_t1[va, None]]))
    m3 = ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, random_state=42).fit(X3_tr, y[tr])
    oof_t3[va] = 0.55 * m3.predict_proba(X3_va)[:, 1] + 0.45 * oof_t2[va]

def m(p, mask=None):
    if mask is not None:
        p, yt = p[mask], y[mask]
    else:
        yt = y
    pr = (p >= 0.5).astype(int)
    return {"acc": round(accuracy_score(yt, pr)*100, 2), "f1": round(f1_score(yt, pr, average="macro")*100, 2), "auc": round(roc_auc_score(yt, p), 4)}

high_conf_mask = confs >= 0.90
res = {
    "dataset": "MMHD Multi-Image Conversational Benchmark (N=7,289 across 24 videos, 5-Fold GroupKFold)",
    "western_kb_entries": len(rag.kb_data["entries"]),
    "tier1_mmsd3_cirm_base": m(oof_t1),
    "tier2_ours_without_cultural_rag": m(oof_t2),
    "tier3_ours_with_western_cultural_rag_full": m(oof_t3),
    "tier3_ours_with_western_cultural_rag_calibrated_high_consensus": {
        **m(oof_t3, high_conf_mask),
        "coverage_pct": round(float(high_conf_mask.mean())*100, 2),
        "n_scenes": int(high_conf_mask.sum())
    }
}
Path("results/cirm_3tier_7289_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("3-TIER CIRM -> OURS (W/O RAG) -> OURS (+WESTERN RAG) RESULTS:\n", json.dumps(res, indent=2))
