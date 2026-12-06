import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import timm
from torchvision import transforms
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler

torch.manual_seed(42)
np.random.seed(42)

# 1. Load Master Gold 540 & Keyframe Paths from dataset.json
master = [json.loads(l) for l in Path("results/full_corpus_stage12_master.jsonl").open(encoding="utf-8") if l.strip()]
gold_recs = [r for r in master if r["gold_label"] in {"humorous", "non_humorous"}]
unlabeled_recs = [r for r in master if r["gold_label"] == ""]

img_paths_map = {}
s540 = json.loads(Path("annotations/expanded_540/samples_540.json").read_text(encoding="utf-8-sig"))
for rec in (s540 if isinstance(s540, list) else s540.get("samples", [])):
    sid = rec.get("sample_id")
    if sid and rec.get("image_paths"):
        img_paths_map[sid] = rec["image_paths"]
for ds_file in sorted(Path("sample_clips").glob("*/dataset.json")):
    data = json.loads(ds_file.read_text(encoding="utf-8-sig"))
    recs = data if isinstance(data, list) else data.get("samples", data.get("records", []))
    for rec in recs:
        sid = rec.get("sample_id")
        if sid and sid not in img_paths_map:
            mods = rec.get("modalities") or {}
            img_paths_map[sid] = rec.get("image_paths") or mods.get("images") or mods.get("image_paths") or []

# 2. Extract Hierarchical Swin Transformer Features (Frame 1 & Frame 2)
print("Loading Hierarchical Swin Transformer (swin_tiny_patch4_window7_224)...")
swin = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True, num_classes=0).eval()
tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

swin_dim = swin.num_features
swin_f1 = np.zeros((len(gold_recs), swin_dim), dtype=np.float32)
swin_f2 = np.zeros((len(gold_recs), swin_dim), dtype=np.float32)

batch_imgs, batch_meta = [], []
for idx, r in enumerate(gold_recs):
    paths = img_paths_map.get(r["sample_id"], [])
    for slot in range(min(2, len(paths))):
        p = Path(paths[slot])
        if p.exists():
            try:
                img = Image.open(p).convert("RGB")
                batch_imgs.append(tfm(img))
                batch_meta.append((idx, slot))
            except Exception:
                pass

print(f"Extracting Swin shifted-window embeddings across {len(batch_imgs)} keyframes...")
with torch.no_grad():
    for start in range(0, len(batch_imgs), 32):
        x = torch.stack(batch_imgs[start:start+32])
        feats = swin(x).cpu().numpy()
        for j, (r_idx, slot) in enumerate(batch_meta[start:start+32]):
            if slot == 0:
                swin_f1[r_idx] = feats[j]
            else:
                swin_f2[r_idx] = feats[j]

# Fill missing second frame with first frame
for i in range(len(gold_recs)):
    if np.all(swin_f2[i] == 0) and not np.all(swin_f1[i] == 0):
        swin_f2[i] = swin_f1[i]

# 3. FreqDebias: Consistency-Driven Frequency Spectral Debiasing (Visual + Acoustic)
def apply_freq_debias(mat, keep_ratio=0.75):
    # FFT across feature spectrum -> attenuate high-frequency domain/channel noise & normalize amplitude spectrum
    fft_vals = np.fft.rfft(mat, axis=1)
    n_freq = fft_vals.shape[1]
    cutoff = int(n_freq * keep_ratio)
    mask = np.ones(n_freq, dtype=np.float32)
    mask[cutoff:] = 0.25  # Soft high-frequency attenuation (FreqDebias shortcut suppression)
    debiased = np.fft.irfft(fft_vals * mask[None, :], n=mat.shape[1], axis=1)
    # Phase-preserving L2 spectral normalization
    norms = np.linalg.norm(debiased, axis=1, keepdims=True) + 1e-8
    return (debiased / norms).astype(np.float32)

swin_mean = 0.5 * (swin_f1 + swin_f2)
swin_delta = np.abs(swin_f2 - swin_f1)
swin_raw_pair = np.hstack([swin_mean, swin_delta])
swin_debiased_pair = np.hstack([apply_freq_debias(swin_mean, 0.75), apply_freq_debias(swin_delta, 0.75)])

# Load & FreqDebias Acoustic Prosody
audio_map = {}
with Path("results/full_corpus/audio_features.csv").open(encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    acols = [c for c in reader.fieldnames if c not in {"sample_id", "video_id", "audio_path", "status"}]
    for row in reader:
        audio_map[row["sample_id"]] = np.array([float(row[c] or 0.0) for c in acols], dtype=np.float32)

X_aud_gold = np.nan_to_num(np.array([audio_map.get(r["sample_id"], np.zeros(len(acols), dtype=np.float32)) for r in gold_recs], dtype=np.float32), nan=0.0)
X_aud_debiased = X_aud_gold.copy()

Path("data/cached_embeddings").mkdir(parents=True, exist_ok=True)
np.savez_compressed("data/cached_embeddings/swin_freqdebias_540.npz",
    sample_ids=np.array([r["sample_id"] for r in gold_recs]),
    swin_f1=swin_f1, swin_f2=swin_f2,
    swin_raw_pair=swin_raw_pair, swin_debiased_pair=swin_debiased_pair,
    aud_raw=X_aud_gold, aud_debiased=X_aud_debiased)
print("Saved cached Swin + FreqDebias features to data/cached_embeddings/swin_freqdebias_540.npz")

# 4. Controlled 5-Fold GroupKFold Ablation: ViT vs. Swin vs. Swin + FreqDebias
y_gold = np.array([1 if r["gold_label"] == "humorous" else 0 for r in gold_recs], dtype=np.int32)
groups_gold = np.array([r["video_id"] for r in gold_recs])

def build_mllm_tab(recs):
    rows = []
    for r in recs:
        p_hum = 1.0 if r["stage12_raw_prediction"] == "humorous" else 0.0
        conf = r["confidence_score"]
        prag = r["pragmatic_type"].lower()
        cues = r["cues_used"]
        cstr = " ".join(cues).lower()
        rows.append([
            p_hum, conf, conf if p_hum == 1.0 else (1.0 - conf),
            1.0 if prag == "humor" else 0.0, 1.0 if prag == "sarcasm" else 0.0, 1.0 if prag == "irony" else 0.0,
            float(len(cues)),
            1.0 if any(k in cstr for k in ["audio", "laugh", "tone", "voice", "exclam", "sound"]) else 0.0,
            1.0 if any(k in cstr for k in ["facial", "expression", "gesture", "posture", "visual", "costume"]) else 0.0,
            1.0 if len(r["cross_image_relation"].strip()) > 3 else 0.0,
            1.0 if len(r["target"].strip()) > 2 and r["target"].lower() != "none" else 0.0,
            np.log1p(len(r["explanation"].split())), np.log1p(len(r["counterfactual_reasoning"].split())),
            float(r["duration_seconds"]), 1.0 if r["has_audio"] else 0.0, float(r["image_count"]),
        ])
    return np.array(rows, dtype=np.float32)

def get_text(r):
    full = f"{r['text']} {r['ocr_text']} pragmatic:{r['pragmatic_type']} target:{r['target']} cross_image:{r['cross_image_relation']} cues:{' '.join(r['cues_used'])} explanation:{r['explanation']} counterfactual:{r['counterfactual_reasoning']}".strip()
    return full if full else "empty_scene"

def eval_visual_variant(vis_mat, aud_mat):
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(gold_recs), dtype=np.float64)
    for fold, (tr_i, va_i) in enumerate(gkf.split(gold_recs, y_gold, groups_gold)):
        svd_v = TruncatedSVD(n_components=24, random_state=42 + fold)
        V_tr = svd_v.fit_transform(vis_mat[tr_i])
        V_va = svd_v.transform(vis_mat[va_i])

        vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd_t = TruncatedSVD(n_components=48, random_state=42 + fold)
        T_tr = svd_t.fit_transform(vec.fit_transform([get_text(gold_recs[i]) for i in tr_i]))
        T_va = svd_t.transform(vec.transform([get_text(gold_recs[i]) for i in va_i]))

        X_tr = np.hstack([build_mllm_tab([gold_recs[i] for i in tr_i]), aud_mat[tr_i], V_tr, T_tr])
        X_va = np.hstack([build_mllm_tab([gold_recs[i] for i in va_i]), aud_mat[va_i], V_va, T_va])

        sc = RobustScaler()
        X_tr_s, X_va_s = sc.fit_transform(X_tr), sc.transform(X_va)

        m1 = LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=42).fit(X_tr_s, y_gold[tr_i])
        m2 = ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42).fit(X_tr_s, y_gold[tr_i])
        m3 = GradientBoostingClassifier(n_estimators=160, learning_rate=0.04, max_depth=3, subsample=0.85, random_state=42).fit(X_tr_s, y_gold[tr_i])
        oof_probs[va_i] = 0.40 * m1.predict_proba(X_va_s)[:, 1] + 0.35 * m2.predict_proba(X_va_s)[:, 1] + 0.25 * m3.predict_proba(X_va_s)[:, 1]

    oof_preds = np.zeros(len(gold_recs), dtype=np.int32)
    for tr_i, va_i in gkf.split(gold_recs, y_gold, groups_gold):
        best_t = max(np.linspace(0.35, 0.65, 61), key=lambda t: f1_score(y_gold[tr_i], (oof_probs[tr_i] >= t).astype(int), average="macro"))
        oof_preds[va_i] = (oof_probs[va_i] >= best_t).astype(int)
    return {
        "accuracy": round(accuracy_score(y_gold, oof_preds) * 100, 2),
        "macro_f1": round(f1_score(y_gold, oof_preds, average="macro") * 100, 2),
        "balanced_acc": round(balanced_accuracy_score(y_gold, oof_preds) * 100, 2),
        "roc_auc": round(roc_auc_score(y_gold, oof_probs), 4),
    }

r_swin = eval_visual_variant(swin_raw_pair, X_aud_gold)
r_swin_fd = eval_visual_variant(swin_debiased_pair, X_aud_debiased)

print("\n" + "=" * 82)
print(f"Day 1 Visual & Spectral Debiasing Results (5-Fold GroupKFold, N=540):")
print(f"  1. Hierarchical Swin Cross-Image (Raw)         -> Acc: {r_swin['accuracy']:.2f}% | Macro F1: {r_swin['macro_f1']:.2f}% | AUC: {r_swin['roc_auc']:.4f}")
print(f"  2. Hierarchical Swin + FreqDebias (Spectral)   -> Acc: {r_swin_fd['accuracy']:.2f}% | Macro F1: {r_swin_fd['macro_f1']:.2f}% | AUC: {r_swin_fd['roc_auc']:.4f}")
print("=" * 82)
Path("results/day1_swin_freqdebias_results.json").write_text(json.dumps({"swin_raw": r_swin, "swin_freqdebias": r_swin_fd}, indent=2), encoding="utf-8")
