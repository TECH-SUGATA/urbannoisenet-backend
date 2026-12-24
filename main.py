"""UrbanNoiseNet API (v1.1)

Endpoints
  GET  /          basic status
  GET  /health    status, the sound classes the model can recognise, and whether accounts are set up
  POST /auth/signup, POST /auth/login, GET /auth/me   accounts stored in Turso (see auth.py)
  POST /classify  multipart form: file (WAV), optional lat, lng, share, cal_offset (see civic.py for the rest)
  Community: /map/cells, /events, /zones, /complaints, /analytics
"""
import hashlib
import io
import json
import os
import secrets

import joblib
import librosa
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import auth
import civic
import rules
from features import V1, calibrate, extract, window_slices
from sounds import info_for
from acoustics import SILENCE_DBFS, a_weighted_levels
from store import now, q, zone_at

BASE = os.path.dirname(os.path.abspath(__file__))


def load_model(directory: str):
    """Load the classifier, its label encoder and (if present) model_meta.json written by train_model.py."""
    m = joblib.load(os.path.join(directory, "noise_classifier_model.pkl"))
    le = joblib.load(os.path.join(directory, "label_encoder.pkl"))
    path = os.path.join(directory, "model_meta.json")
    meta = json.load(open(path)) if os.path.exists(path) else {"feature_version": V1}
    return m, le, meta


model, label_encoder, meta = load_model(os.getenv("MODEL_DIR", BASE))

SR = 22050                     # must match the sample rate used for training
MAX_BYTES = 10 * 1024 * 1024
# Phone mics are uncalibrated. 94 dB SPL is the usual reference for a full-scale
# reading of -0 dBFS on a MEMS mic at 1 Pa; change MIC_REF_DB after you calibrate.
MIC_REF_DB = float(os.getenv("MIC_REF_DB", "94"))
UNCERTAIN_BELOW = float(os.getenv("UNCERTAIN_BELOW", "40"))  # % confidence under which we say "not sure"
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app = FastAPI(title="UrbanNoiseNet API", version="1.6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)
app.include_router(auth.router)
app.include_router(civic.router)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    """Return one readable sentence instead of pydantic's list of errors."""
    e = exc.errors()[0]
    msg = str(e.get("msg", "Invalid request"))
    if e.get("type") == "missing":
        msg = f"{e['loc'][-1]} is required"
    return JSONResponse(status_code=422, content={"detail": msg.removeprefix("Value error, ")})


def classes() -> list[str]:
    return [str(c) for c in label_encoder.classes_]


def to_db(amplitude: float) -> float:
    return 20.0 * float(np.log10(max(amplitude, 1e-9)))


@app.get("/")
def root():
    return {"status": "UrbanNoiseNet API is running", "version": app.version}


@app.get("/health")
def health():
    info = {"features": meta.get("feature_version", V1), "classes": len(classes())}
    if "accuracy_mean" in meta:      # only shown when train_model.py measured it
        info.update(accuracy=meta["accuracy_mean"], dataset=meta.get("dataset"), evaluation=meta.get("evaluation"))
    return {"status": "ok", "version": app.version, "classes": classes(), "auth": auth.configured(), "model": info}


def analyse(data: bytes) -> dict:
    """CPU-bound part of /classify (runs in a worker thread so it never blocks other requests)."""
    try:
        y, sr = librosa.load(io.BytesIO(data), sr=SR, mono=True, duration=4)
    except Exception:
        raise HTTPException(400, "Could not read the audio. Send a WAV file.")
    if y.size < SR // 4:
        raise HTTPException(400, "The clip is too short. Record at least 1 second.")
    y = y - float(np.mean(y))     # remove DC offset (a microphone start-up step) before measuring or classifying

    fv, win = meta.get("feature_version", V1), float(meta.get("window", 0))
    slices = window_slices(len(y), sr, win, float(meta.get("hop", 1.0))) if win > 0 else [(0, len(y))]
    P = model.predict_proba(np.vstack([extract(y[i:j], sr, fv) for i, j in slices]))     # one row per window
    T = float(meta.get("temperature", 1.0))
    proba = calibrate(P.mean(axis=0), T)                                                  # clip answer = window average
    order = np.argsort(proba)[::-1]
    names = label_encoder.inverse_transform(model.classes_[order])
    top = [
        {"label": str(n), "confidence": round(float(proba[i]) * 100, 2)}
        for n, i in list(zip(names, order))[:3]
    ]
    timeline = []
    if len(slices) > 1:                                                                    # what was heard, window by window
        W = calibrate(P, T)
        wl = label_encoder.inverse_transform(model.classes_[W.argmax(axis=1)])
        timeline = [{"start": round(i / sr, 1), "end": round(j / sr, 1), "label": str(l), "confidence": round(float(W[k].max()) * 100, 1)}
                    for k, ((i, j), l) in enumerate(zip(slices, wl))]
    clipped = bool(np.mean(np.abs(y) >= 0.98) > 0.001)                                     # the microphone ran out of range
    return {"top": top, "levels": a_weighted_levels(y, sr), "peak_dbfs": to_db(float(np.max(np.abs(y)))),
            "timeline": timeline, "clipped": clipped}


@app.post("/classify")
async def classify(
    file: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),  # accepted so older clients still work
    lat: float | None = Form(None),
    lng: float | None = Form(None),
    share: bool = Form(False),              # opt in to the anonymous community map
    cal_offset: float | None = Form(None),  # this phone's calibration: dB SPL at 0 dBFS
):
    upload = file or audio
    if upload is None:
        raise HTTPException(422, "Send the audio as the form field 'file'.")
    if (lat is None) != (lng is None) or (lat is not None and not (-90 <= lat <= 90 and -180 <= lng <= 180)):
        raise HTTPException(422, "lat and lng must be sent together and be valid coordinates.")
    if cal_offset is not None and not 40 <= cal_offset <= 140:
        raise HTTPException(422, "cal_offset must be between 40 and 140.")
    data = await upload.read()
    if not data:
        raise HTTPException(400, "The audio file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The audio file is too large (10 MB max).")

    r = await run_in_threadpool(analyse, data)
    top, lv = r["top"], r["levels"]
    offset = MIC_REF_DB if cal_offset is None else cal_offset
    level = round(lv["laeq"] + offset, 1)
    too_quiet = lv["laeq"] < SILENCE_DBFS
    uncertain = too_quiet or top[0]["confidence"] < UNCERTAIN_BELOW
    reason = "too_quiet" if too_quiet else "low_confidence" if uncertain else None
    peak_est = round(r["peak_dbfs"] + offset, 1)

    zone = limit = None
    if lat is not None:
        try:  # zones are optional: if the database is down, classification still works
            zone = await zone_at(lat, lng)
        except HTTPException:
            zone = None
    ts = now()
    if zone:
        limit = rules.limit_for(zone["zone_type"], ts)

    shared, reading_id, reading_token = False, None, None
    if share and lat is not None and not too_quiet:
        try:
            reading_token = secrets.token_urlsafe(16)        # only this device knows it, so only it can delete the reading
            await q(
                "INSERT INTO readings (ts, lat, lng, level_db, peak_db, label, confidence, calibrated, zone_id, limit_db, exceeded, delete_hash) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [ts, round(lat, 3), round(lng, 3), level, peak_est, "unknown" if uncertain else top[0]["label"],
                 top[0]["confidence"], int(cal_offset is not None), zone["id"] if zone else None, limit,
                 int(limit is not None and level > limit), hashlib.sha256(reading_token.encode()).hexdigest()],
            )
            reading_id = (await q("SELECT id FROM readings WHERE delete_hash = ?", [hashlib.sha256(reading_token.encode()).hexdigest()]))[0]["id"]
            shared = True
        except HTTPException:
            shared, reading_id, reading_token = False, None, None

    return {
        "classification": top[0]["label"],
        "confidence": top[0]["confidence"],
        "top3": top,
        "info": info_for(top[0]["label"]),
        "timeline": r["timeline"],
        "level_timeline_db": [round(v + offset, 1) for v in lv["timeline"]],
        "quality": {"clipped": r["clipped"], "too_quiet": too_quiet},
        "uncertain": uncertain,
        "uncertain_reason": reason,
        "level_db_est": level,        # A-weighted average level (LAeq) in dB(A), estimated
        "lamax_db_est": round(lv["lamax"] + offset, 1),
        "l10_db_est": round(lv["l10"] + offset, 1),
        "l90_db_est": round(lv["l90"] + offset, 1),
        "laeq_dbfs": round(lv["laeq"], 1),   # use with a reference meter: cal_offset = reference_dBA - laeq_dbfs
        "peak_db_est": peak_est,
        "peak_db": peak_est,          # kept for older clients
        "peak_dbfs": round(r["peak_dbfs"], 1),
        "calibrated": cal_offset is not None,
        "uncertainty_db": 3 if cal_offset is not None else 6,
        "severity": rules.severity(level, limit),
        "zone": None if not zone else {"id": zone["id"], "name": zone["name"], "type": zone["zone_type"],
                                       "limit_db": limit, "over_by_db": round(level - limit, 1)},
        "shared": shared,
        "reading_id": reading_id,
        "reading_token": reading_token,
        "gps": {"lat": lat, "lng": lng},
    }
