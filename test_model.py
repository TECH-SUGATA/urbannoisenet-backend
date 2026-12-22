"""Tests for the model pipeline. The training test uses SYNTHETIC audio (tones with different patterns) laid out
like UrbanSound8K. It proves the code works end to end; it says nothing about accuracy on real sounds."""
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import main
from features import SR, V1, V2, extract
from sounds import SOUNDS, info_for
from test_civic import client  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = sorted(SOUNDS)          # the 10 UrbanSound8K classes


def clip(ci: int, seed: int, secs=2.0) -> np.ndarray:
    """A synthetic 'sound' per class: its own pitch, wobble speed and noise level."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * secs)) / SR
    tone = np.sin(2 * np.pi * (180 + ci * 330) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * (1 + ci) * t))
    return (0.3 * tone + (0.02 + 0.015 * ci) * rng.standard_normal(t.size)).astype(np.float32)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root, out = tmp_path_factory.mktemp("us8k"), tmp_path_factory.mktemp("model")
    (root / "metadata").mkdir()
    rows = []
    for fold in (1, 2, 3):
        (root / "audio" / f"fold{fold}").mkdir(parents=True)
        for ci, name in enumerate(CLASSES):
            for k in range(3):
                fn = f"{ci}-{fold}-{k}.wav"
                sf.write(root / "audio" / f"fold{fold}" / fn, clip(ci, ci * 100 + fold * 10 + k), SR)
                rows.append({"slice_file_name": fn, "fold": fold, "class": name})
    pd.DataFrame(rows).to_csv(root / "metadata" / "UrbanSound8K.csv", index=False)
    r = subprocess.run([sys.executable, os.path.join(HERE, "train_model.py"), str(root), "--out", str(out), "--quick",
                        "--dataset-name", "synthetic-test", "--jobs", "1"], capture_output=True, text=True, cwd=HERE)
    assert r.returncode == 0, r.stderr[-1500:]
    return str(out)


def test_feature_shapes_and_loudness_invariance():
    y = clip(3, 1)
    assert extract(y, SR, V1).shape == (40,)
    f = extract(y, SR, V2)
    assert f.shape == (286,) and np.isfinite(f).all()
    assert np.allclose(f, extract(y * 0.05, SR, V2), rtol=1e-2, atol=1e-2)     # quiet recording looks the same
    assert extract(y[:3000], SR, V2).shape == (286,)                            # very short clips still work
    with pytest.raises(ValueError):
        extract(y, SR, "nope")


def test_sound_guide_covers_every_class():
    assert len(SOUNDS) == 10
    for c in CLASSES:
        i = info_for(c)
        assert i and all(i[k] for k in ("title", "about", "typical_db", "tip"))
    assert info_for("not_a_class") is None


def test_training_writes_all_artifacts(trained):
    for f in ("noise_classifier_model.pkl", "label_encoder.pkl", "model_meta.json", "metrics.txt"):
        assert os.path.exists(os.path.join(trained, f)), f
    meta = json.load(open(os.path.join(trained, "model_meta.json")))
    assert meta["classes"] == CLASSES and meta["feature_version"] == V2 and meta["dataset"] == "synthetic-test"
    assert len(meta["fold_accuracy"]) == 3 and np.array(meta["confusion_matrix"]).shape == (10, 10)
    assert meta["accuracy_mean"] > 0.8        # the synthetic classes are easy to tell apart


def test_server_uses_the_new_model(trained, client, monkeypatch):      # noqa: F811
    monkeypatch.setattr(main, "model", main.load_model(trained)[0])
    monkeypatch.setattr(main, "label_encoder", main.load_model(trained)[1])
    monkeypatch.setattr(main, "meta", main.load_model(trained)[2])
    h = client.get("/health").json()
    assert len(h["classes"]) == 10 and h["model"]["features"] == V2 and "accuracy" in h["model"]
    for ci in (0, 4, 9):
        buf = io.BytesIO()
        sf.write(buf, clip(ci, 999 + ci), SR, format="WAV")
        r = client.post("/classify", files={"file": ("a.wav", buf.getvalue(), "audio/wav")}).json()
        assert r["classification"] == CLASSES[ci], (ci, r["top3"])
        assert r["info"]["title"] and r["info"]["tip"] and len(r["top3"]) == 3


def test_old_model_still_served_without_meta(client):                  # noqa: F811
    h = client.get("/health").json()
    assert h["model"]["features"] == V1 and "accuracy" not in h["model"]      # never claims an unmeasured accuracy
