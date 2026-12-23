"""Train the UrbanNoiseNet classifier on UrbanSound8K using the OFFICIAL 10 folds.

    python train_model.py /path/to/UrbanSound8K [--out DIR] [--only hgb|rf] [--quick] [--dataset-name NAME]
                          [--win 2.0] [--hop 1.0] [--augment 1] [--baseline 0.7404]

What is different from a plain MFCC model
  * Windows: each clip is cut into overlapping 2 s windows. The model trains on windows (about 3x more
    examples) and a clip's answer is the AVERAGE over its windows, so one odd moment cannot decide it.
  * Augmentation: every training window also gets a noisy copy (random white or pink noise, 8-25 dB SNR),
    so the model copes with real phone recordings. Held-out data is never augmented.
  * Calibration: a single temperature is fitted on the held-out predictions so "80% confident" means about
    80% of such answers are right. The uncertainty warning in the app depends on that.
  * Honest score: accuracy is per CLIP on the held-out fold, using the same averaging the server uses.

Writes into --out: noise_classifier_model.pkl, label_encoder.pkl, model_meta.json, metrics.txt
"""
import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import librosa
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from features import SR, V2, augment, calibrate, extract, window_slices

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="UrbanSound8K")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--only", choices=["hgb", "rf"])
ap.add_argument("--quick", action="store_true", help="tiny models, for smoke tests only")
ap.add_argument("--dataset-name", default="UrbanSound8K")
ap.add_argument("--jobs", type=int, default=-1)
ap.add_argument("--win", type=float, default=2.0, help="window length in seconds (0 = whole clip)")
ap.add_argument("--hop", type=float, default=1.0)
ap.add_argument("--augment", type=int, default=1, help="noisy copies per training window")
ap.add_argument("--baseline", type=float, default=0.7404, help="previous model's accuracy, for the comparison line")
args = ap.parse_args()

df = pd.read_csv(os.path.join(args.root, "metadata", "UrbanSound8K.csv"))


def clip_feats(i, row):
    path = os.path.join(args.root, "audio", f"fold{row.fold}", row.slice_file_name)
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=4)
        sl = window_slices(len(y), SR, args.win, args.hop)
        rng = np.random.default_rng(i)
        clean = [extract(y[a:b], SR, V2) for a, b in sl]
        noisy = [extract(augment(y[a:b], rng), SR, V2) for _ in range(args.augment) for a, b in sl]
        return i, clean, noisy, row["class"], int(row.fold)
    except Exception as e:
        print("skip", path, e)
        return None


print(f"extracting windowed features from {len(df)} clips (win={args.win}s, augment={args.augment}) ...")
res = [r for r in Parallel(n_jobs=args.jobs, verbose=5)(delayed(clip_feats)(i, r) for i, (_, r) in enumerate(df.iterrows())) if r]
le = LabelEncoder()
y_clip = le.fit_transform([r[3] for r in res])
fold_clip = np.array([r[4] for r in res])
n_clips, n_cls = len(res), len(le.classes_)
Xc = np.array([f for r in res for f in r[1]])
cid_c = np.array([k for k, r in enumerate(res) for _ in r[1]])
Xn = np.array([f for r in res for f in r[2]]) if args.augment else np.zeros((0, Xc.shape[1]), np.float32)
cid_n = np.array([k for k, r in enumerate(res) for _ in r[2]], dtype=int)
print(f"{n_clips} clips -> {len(Xc)} clean + {len(Xn)} noisy windows, {Xc.shape[1]} features, {n_cls} classes")

CANDIDATES = {
    "hgb": lambda: HistGradientBoostingClassifier(
        max_iter=40 if args.quick else 300, learning_rate=0.08, l2_regularization=1.0, early_stopping=False,
        class_weight="balanced", random_state=42),
    "rf": lambda: RandomForestClassifier(
        n_estimators=50 if args.quick else 300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
}
names = [args.only] if args.only else list(CANDIDATES)


def fit(name, train_clips):
    mc, mn = np.isin(cid_c, train_clips), np.isin(cid_n, train_clips)
    X = np.vstack([Xc[mc], Xn[mn]])
    y = np.concatenate([y_clip[cid_c[mc]], y_clip[cid_n[mn]]])
    return CANDIDATES[name]().fit(X, y)


def clip_probs(clf, clips):
    """Average window probabilities per clip: exactly what the server does."""
    m = np.isin(cid_c, clips)
    P = np.zeros((m.sum(), n_cls))
    P[:, clf.classes_] = clf.predict_proba(Xc[m])
    out = np.zeros((n_clips, n_cls))
    np.add.at(out, cid_c[m], P)
    counts = np.bincount(cid_c[m], minlength=n_clips)[:, None]
    return out[clips] / counts[clips]


results = {}
for name in names:
    oof, scores = np.zeros((n_clips, n_cls)), []
    for f in sorted(set(fold_clip)):
        test = np.where(fold_clip == f)[0]
        oof[test] = clip_probs(fit(name, np.where(fold_clip != f)[0]), test)
        scores.append(float(np.mean(oof[test].argmax(1) == y_clip[test])))
        print(f"[{name}] held-out fold {f}: {scores[-1]:.4f}")
    results[name] = {"scores": scores, "oof": oof}
    print(f"[{name}] mean {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

best = max(results, key=lambda n: np.mean(results[n]["scores"]))
scores, oof = results[best]["scores"], results[best]["oof"]


def ece(P):
    conf, ok = P.max(1), P.argmax(1) == y_clip
    edges, total = np.linspace(0, 1, 11), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(total)


T = float(minimize_scalar(lambda t: -np.mean(np.log(calibrate(oof, t)[np.arange(n_clips), y_clip] + 1e-9)),
                          bounds=(0.3, 6.0), method="bounded").x)
ece_before, ece_after = ece(oof), ece(calibrate(oof, T))
print(f"temperature {T:.2f}; calibration error {ece_before:.3f} -> {ece_after:.3f}")

final = fit(best, np.arange(n_clips))
os.makedirs(args.out, exist_ok=True)
model_path = os.path.join(args.out, "noise_classifier_model.pkl")
joblib.dump(final, model_path, compress=3)
joblib.dump(le, os.path.join(args.out, "label_encoder.pkl"))
size_mb = round(os.path.getsize(model_path) / 1e6, 2)

pred = oof.argmax(1)
report = classification_report(y_clip, pred, target_names=le.classes_, output_dict=True, zero_division=0)
acc = float(np.mean(scores))
meta = {
    "feature_version": V2, "sr": SR, "model": best, "classes": [str(c) for c in le.classes_],
    "dataset": args.dataset_name, "evaluation": "leave-one-official-fold-out (per clip, window-averaged)",
    "window": args.win, "hop": args.hop, "augment": args.augment, "temperature": round(T, 4),
    "ece_before": round(ece_before, 4), "ece_after": round(ece_after, 4),
    "accuracy_mean": round(acc, 4), "accuracy_std": round(float(np.std(scores)), 4),
    "fold_accuracy": [round(s, 4) for s in scores],
    "candidates": {n: round(float(np.mean(r["scores"])), 4) for n, r in results.items()},
    "per_class": {c: {k: round(float(report[c][k]), 3) for k in ("precision", "recall", "f1-score")} | {"support": int(report[c]["support"])}
                  for c in le.classes_},
    "confusion_matrix": confusion_matrix(y_clip, pred).tolist(),
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn": sklearn.__version__, "model_size_mb": size_mb, "clips": int(n_clips),
}
json.dump(meta, open(os.path.join(args.out, "model_meta.json"), "w"), indent=1)
verdict = (f"BETTER than the previous model ({args.baseline:.4f}) by {100 * (acc - args.baseline):+.1f} points: deploy it."
           if acc > args.baseline else f"NOT better than the previous model ({args.baseline:.4f}): keep the old files.")
summary = (f"Dataset: {args.dataset_name}  |  model: {best}  |  features: {V2}  |  window {args.win}s, augment x{args.augment}\n"
           f"10-fold mean accuracy: {acc:.4f} (+/- {meta['accuracy_std']:.4f})\n{verdict}\n"
           f"Calibration: temperature {T:.2f}, error {ece_before:.3f} -> {ece_after:.3f}\n"
           f"Candidates: {meta['candidates']}   Model size: {size_mb} MB\n\n"
           + classification_report(y_clip, pred, target_names=le.classes_, zero_division=0))
open(os.path.join(args.out, "metrics.txt"), "w").write(summary)
print("\n" + summary)
