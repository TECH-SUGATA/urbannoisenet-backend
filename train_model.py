"""Train the UrbanNoiseNet classifier on UrbanSound8K using the OFFICIAL 10 folds.

    python train_model.py /path/to/UrbanSound8K [--out DIR] [--only hgb|rf] [--quick] [--dataset-name NAME]

Why official folds: clips cut from one recording share a fold. A random split would put near-duplicates
in both train and test and inflate accuracy. Here each fold is held out once, and the reported number is
the mean over the 10 held-out folds.

Writes into --out (default: next to this script):
  noise_classifier_model.pkl, label_encoder.pkl, model_meta.json, metrics.txt
Copy the first three into the backend repo (same folder as main.py) to deploy the new model.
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from features import SR, V2, extract

ap = argparse.ArgumentParser()
ap.add_argument("root", nargs="?", default="UrbanSound8K")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--only", choices=["hgb", "rf"])
ap.add_argument("--quick", action="store_true", help="tiny models, for smoke tests only")
ap.add_argument("--dataset-name", default="UrbanSound8K")
ap.add_argument("--jobs", type=int, default=-1)
args = ap.parse_args()

meta_df = pd.read_csv(os.path.join(args.root, "metadata", "UrbanSound8K.csv"))


def features_for(row):
    path = os.path.join(args.root, "audio", f"fold{row.fold}", row.slice_file_name)
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=4)
        return extract(y, SR, V2), row["class"], row.fold
    except Exception as e:
        print("skip", path, e)
        return None


print(f"extracting features from {len(meta_df)} clips ...")
rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(features_for)(r) for _, r in meta_df.iterrows())
rows = [r for r in rows if r]
X = np.array([r[0] for r in rows])
le = LabelEncoder()
y = le.fit_transform([r[1] for r in rows])
folds = np.array([r[2] for r in rows])
print(f"{len(y)} clips, {X.shape[1]} features, classes: {list(le.classes_)}")

CANDIDATES = {
    "hgb": lambda: HistGradientBoostingClassifier(
        max_iter=40 if args.quick else 300, learning_rate=0.08, l2_regularization=1.0,
        class_weight="balanced", random_state=42),
    "rf": lambda: RandomForestClassifier(
        n_estimators=50 if args.quick else 300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42),
}
names = [args.only] if args.only else list(CANDIDATES)

results = {}
for name in names:
    scores, pred = [], np.zeros_like(y)
    for f in sorted(set(folds)):
        clf = CANDIDATES[name]().fit(X[folds != f], y[folds != f])
        pred[folds == f] = clf.predict(X[folds == f])
        scores.append(accuracy_score(y[folds == f], pred[folds == f]))
        print(f"[{name}] held-out fold {f}: {scores[-1]:.4f}")
    results[name] = {"scores": scores, "pred": pred}
    print(f"[{name}] mean {np.mean(scores):.4f} +/- {np.std(scores):.4f}")

best = max(results, key=lambda n: np.mean(results[n]["scores"]))
scores, pred = results[best]["scores"], results[best]["pred"]
final = CANDIDATES[best]().fit(X, y)

os.makedirs(args.out, exist_ok=True)
model_path = os.path.join(args.out, "noise_classifier_model.pkl")
joblib.dump(final, model_path, compress=3)
joblib.dump(le, os.path.join(args.out, "label_encoder.pkl"))
size_mb = round(os.path.getsize(model_path) / 1e6, 2)

report = classification_report(y, pred, target_names=le.classes_, output_dict=True, zero_division=0)
meta = {
    "feature_version": V2, "sr": SR, "model": best, "classes": [str(c) for c in le.classes_],
    "dataset": args.dataset_name, "evaluation": "leave-one-official-fold-out",
    "accuracy_mean": round(float(np.mean(scores)), 4), "accuracy_std": round(float(np.std(scores)), 4),
    "fold_accuracy": [round(float(s), 4) for s in scores],
    "candidates": {n: round(float(np.mean(r["scores"])), 4) for n, r in results.items()},
    "per_class": {c: {k: round(float(report[c][k]), 3) for k in ("precision", "recall", "f1-score")} | {"support": int(report[c]["support"])}
                  for c in le.classes_},
    "confusion_matrix": confusion_matrix(y, pred).tolist(),
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn": sklearn.__version__, "model_size_mb": size_mb, "clips": int(len(y)),
}
json.dump(meta, open(os.path.join(args.out, "model_meta.json"), "w"), indent=1)
summary = (f"Dataset: {args.dataset_name}  |  model: {best}  |  features: {V2}\n"
           f"10-fold mean accuracy: {meta['accuracy_mean']:.4f} (+/- {meta['accuracy_std']:.4f})\n"
           f"Candidates: {meta['candidates']}\nModel size: {size_mb} MB\n\n"
           + classification_report(y, pred, target_names=le.classes_, zero_division=0))
open(os.path.join(args.out, "metrics.txt"), "w").write(summary)
print("\n" + summary)
