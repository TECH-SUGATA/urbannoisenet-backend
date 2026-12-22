import io
import json
import os
import sys

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_turso import TOKEN, FakeTurso  # noqa: E402

import auth  # noqa: E402
import db  # noqa: E402
import main  # noqa: E402
import store  # noqa: E402

LAT, LNG = 22.5726, 88.3639     # Kolkata


def wav(freq=1000, amp=0.1, secs=2.0, noise=0.0):
    sr = 22050
    t = np.arange(int(sr * secs)) / sr
    y = amp * np.sin(2 * np.pi * freq * t) + noise * np.random.default_rng(1).standard_normal(t.size)
    buf = io.BytesIO()
    sf.write(buf, y.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture()
def client(monkeypatch):
    fake = FakeTurso()

    def handler(request: httpx.Request):
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401)
        return httpx.Response(200, json=fake.pipeline(json.loads(request.content)))

    monkeypatch.setenv("TURSO_DATABASE_URL", "libsql://fake-db.turso.io")
    monkeypatch.setenv("TURSO_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("JWT_SECRET", "x" * 40)
    monkeypatch.setenv("OFFICER_CODE", "CITY-2026")
    monkeypatch.setattr(db, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(auth, "_schema_ready", False)
    monkeypatch.setattr(store, "_ready", False)
    auth._fails.clear()
    return TestClient(main.app)


def signup(c, role="citizen", email="a@example.com"):
    body = {"name": "Asha", "email": email, "password": "correct-horse", "role": role}
    if role == "officer":
        body["officer_code"] = "CITY-2026"
    r = c.post("/auth/signup", json=body)
    assert r.status_code == 201, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def classify(c, audio, **form):
    return c.post("/classify", files={"file": ("a.wav", audio, "audio/wav")}, data=form)


# ---------- loudness ----------
def test_level_is_a_weighted_and_calibratable(client):
    a = classify(client, wav(1000, 0.1)).json()
    assert abs(a["laeq_dbfs"] - (-23.0)) < 1.0                 # 0.1 amplitude sine = -23 dBFS at 1 kHz
    assert abs(a["level_db_est"] - (94 - 23.0)) < 1.0          # default offset 94
    low = classify(client, wav(100, 0.1)).json()
    assert a["laeq_dbfs"] - low["laeq_dbfs"] > 15              # A-weighting cuts low frequencies hard
    cal = classify(client, wav(1000, 0.1), cal_offset="100").json()
    assert cal["calibrated"] and abs(cal["level_db_est"] - 77.0) < 1.0 and cal["uncertainty_db"] == 3
    assert a["calibrated"] is False and a["uncertainty_db"] == 6
    assert {"lamax_db_est", "l10_db_est", "l90_db_est", "top3"} <= a.keys()


def test_silence_is_flagged_not_forced(client):
    r = classify(client, wav(1000, 0.0000005)).json()
    assert r["uncertain"] and r["uncertain_reason"] == "too_quiet"


def test_input_validation(client):
    assert classify(client, wav(), cal_offset="5").status_code == 422
    assert classify(client, wav(), lat="22.5").status_code == 422
    assert classify(client, wav(), lat="95", lng="88").status_code == 422
    assert classify(client, b"not audio").status_code == 400
    assert client.post("/classify").status_code == 422


# ---------- zones, limits, sharing, map ----------
def test_zone_limit_sharing_map_and_events(client):
    off = signup(client, "officer", "o@example.com")
    assert client.post("/zones", json={"name": "AMRI Hospital", "zone_type": "silence", "lat": LAT, "lng": LNG,
                                       "radius_m": 200}, headers=off).status_code == 201
    r = classify(client, wav(1000, 0.1), lat=str(LAT), lng=str(LNG), share="true").json()
    assert r["zone"]["name"] == "AMRI Hospital" and r["zone"]["limit_db"] in (50, 40)
    assert r["severity"] == "critical" and r["zone"]["over_by_db"] > 10     # about 71 dB in a silence zone
    assert r["shared"] is True
    far = classify(client, wav(1000, 0.1), lat="28.6", lng="77.2", share="true").json()
    assert far["zone"] is None and far["severity"] == "normal"      # ~71 dB, no zone: fixed 75 dB threshold
    assert classify(client, wav(), lat=str(LAT), lng=str(LNG)).json()["shared"] is False   # opt-in only

    m = client.get("/map/cells", params={"min_lat": 22.4, "max_lat": 22.7, "min_lng": 88.2, "max_lng": 88.5}).json()
    assert len(m["cells"]) == 1 and m["cells"][0]["n"] == 1
    assert client.get("/map/cells", params={"min_lat": 0, "max_lat": 50, "min_lng": 0, "max_lng": 50}).status_code == 422
    ev = client.get("/events").json()["events"]
    assert ev[0]["zone"] is None and ev[1]["zone"] == "AMRI Hospital" and ev[1]["exceeded"] is True   # newest first
    # stored coordinates are rounded, so a precise home location is never kept
    row = store_rows(client)[0]
    assert row["lat"] == round(LAT, 3)


def store_rows(client):
    import asyncio
    return asyncio.run(db.execute("SELECT * FROM readings"))


def test_zone_permissions_and_validation(client):
    cit = signup(client)
    body = {"name": "X", "zone_type": "residential", "lat": 1, "lng": 1, "radius_m": 100}
    assert client.post("/zones", json=body).status_code == 401
    assert client.post("/zones", json=body, headers=cit).status_code == 403
    off = signup(client, "officer", "o@example.com")
    assert client.post("/zones", json={**body, "zone_type": "moon"}, headers=off).status_code == 422
    assert client.post("/zones", json={**body, "radius_m": 5}, headers=off).status_code == 422
    z = client.post("/zones", json=body, headers=off).json()
    assert [x["id"] for x in client.get("/zones").json()["zones"]] == [z["id"]]
    assert client.delete(f"/zones/{z['id']}", headers=cit).status_code == 403
    assert client.delete(f"/zones/{z['id']}", headers=off).status_code == 200
    assert client.delete(f"/zones/{z['id']}", headers=off).status_code == 404
    assert client.get("/zones/limits").json()["limits"]["residential"] == {"day_db": 55, "night_db": 45}


# ---------- complaints ----------
def test_complaint_lifecycle_and_privacy(client):
    a, b = signup(client, email="a@example.com"), signup(client, email="b@example.com")
    off = signup(client, "officer", "o@example.com")
    good = {"kind": "Construction", "location": "Park Street, near the metro", "description": "Drilling at night"}
    assert client.post("/complaints", json=good).status_code == 401
    assert client.post("/complaints", json={**good, "kind": "Nope"}, headers=a).status_code == 422
    assert client.post("/complaints", json={**good, "location": "x"}, headers=a).status_code == 422
    c = client.post("/complaints", json=good, headers=a)
    assert c.status_code == 201 and c.json()["ref"] == "UNC-00001" and c.json()["status"] == "Received"
    assert len(client.get("/complaints/mine", headers=a).json()["complaints"]) == 1
    assert client.get("/complaints/mine", headers=b).json()["complaints"] == []       # no cross-user leaks
    assert client.get("/complaints", headers=a).status_code == 403
    assert client.patch("/complaints/1", json={"status": "Resolved"}, headers=a).status_code == 403
    allc = client.get("/complaints", headers=off).json()["complaints"]
    assert allc[0]["by"] == "Asha"
    u = client.patch("/complaints/1", json={"status": "Resolved", "officer_note": "Work stopped"}, headers=off)
    assert u.json()["status"] == "Resolved"
    assert client.get("/complaints/mine", headers=a).json()["complaints"][0]["officer_note"] == "Work stopped"
    assert client.patch("/complaints/1", json={"status": "Bad"}, headers=off).status_code == 422
    assert client.patch("/complaints/99", json={"status": "Resolved"}, headers=off).status_code == 404
    assert len(client.get("/complaints", params={"status": "Received"}, headers=off).json()["complaints"]) == 0


def test_complaint_rate_limit(client):
    a = signup(client)
    good = {"kind": "Other", "location": "Somewhere nearby"}
    codes = [client.post("/complaints", json=good, headers=a).status_code for _ in range(11)]
    assert codes[:10] == [201] * 10 and codes[10] == 429


# ---------- analytics ----------
def test_analytics_officer_only_and_content(client):
    cit = signup(client)
    off = signup(client, "officer", "o@example.com")
    client.post("/zones", json={"name": "Hospital", "zone_type": "silence", "lat": LAT, "lng": LNG, "radius_m": 200}, headers=off)
    for _ in range(3):
        classify(client, wav(1000, 0.1), lat=str(LAT), lng=str(LNG), share="true")
    client.post("/complaints", json={"kind": "Other", "location": "Somewhere nearby"}, headers=cit)
    assert client.get("/analytics", headers=cit).status_code == 403
    a = client.get("/analytics", headers=off).json()
    assert a["readings"] == 3 and a["exceedances"] == 3
    assert a["zones"][0]["zone"] == "Hospital" and a["zones"][0]["exceedances"] == 3
    assert a["complaints"] == {"Received": 1} and a["hourly_avg_db_ist"]


def test_features_degrade_without_database(monkeypatch):
    monkeypatch.delenv("TURSO_DATABASE_URL", raising=False)
    c = TestClient(main.app)
    r = classify(c, wav(), lat=str(LAT), lng=str(LNG), share="true")
    assert r.status_code == 200 and r.json()["shared"] is False and r.json()["zone"] is None
    assert c.get("/events").status_code == 503
