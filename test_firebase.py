import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import firebase_auth
from test_civic import client, signup  # noqa: F401  (fixtures and helpers)

PID = "urbannoise-test"
_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def fb_token(email="fb@example.com", verified=True, aud=PID, iss=None, exp=3600, name="Fiona", sub="uid-1"):
    now = int(time.time())
    claims = {"sub": sub, "email": email, "email_verified": verified, "name": name, "aud": aud,
              "iss": iss or f"https://securetoken.google.com/{PID}", "iat": now, "exp": now + exp}
    return {"Authorization": "Bearer " + jwt.encode(claims, _priv, algorithm="RS256", headers={"kid": "k1"})}


@pytest.fixture(autouse=True)
def firebase_on(monkeypatch):
    monkeypatch.setenv("FIREBASE_PROJECT_ID", PID)
    monkeypatch.setattr(firebase_auth, "_key_for", lambda token: _priv.public_key())


def test_valid_token_creates_then_reuses_user(client):
    a = client.get("/auth/me", headers=fb_token()).json()["user"]
    assert a["email"] == "fb@example.com" and a["name"] == "Fiona" and a["role"] == "citizen"
    assert client.get("/auth/me", headers=fb_token()).json()["user"]["id"] == a["id"]


@pytest.mark.parametrize("bad", [
    dict(verified=False),                                   # unverified email must never link to an account
    dict(aud="someone-elses-project"),
    dict(iss="https://securetoken.google.com/other"),
    dict(exp=-10),                                          # expired
])
def test_bad_tokens_are_rejected(client, bad):
    assert client.get("/auth/me", headers=fb_token(**bad)).status_code == 401


def test_forged_signature_and_garbage_rejected(client):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = jwt.encode({"sub": "x", "email": "a@b.co", "email_verified": True, "aud": PID,
                         "iss": f"https://securetoken.google.com/{PID}", "exp": int(time.time()) + 99}, other, algorithm="RS256")
    assert client.get("/auth/me", headers={"Authorization": "Bearer " + forged}).status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer nonsense"}).status_code == 401
    assert client.get("/auth/me").status_code == 401


def test_disabled_when_project_not_set(client, monkeypatch):
    monkeypatch.delenv("FIREBASE_PROJECT_ID")
    assert client.get("/auth/me", headers=fb_token()).status_code == 401


def test_officer_upgrade_and_permissions(client):
    h = fb_token()
    assert client.get("/analytics", headers=h).status_code == 403
    assert client.post("/auth/officer", json={"code": "wrong"}, headers=h).status_code == 403
    r = client.post("/auth/officer", json={"code": "CITY-2026"}, headers=h)
    assert r.status_code == 200 and r.json()["user"]["role"] == "officer"
    assert client.get("/analytics", headers=h).status_code == 200
    assert client.post("/auth/officer", json={"code": "CITY-2026"}).status_code == 401


def test_officer_code_attempts_are_limited(client):
    h = fb_token()
    codes = [client.post("/auth/officer", json={"code": f"bad{i}"}, headers=h).status_code for i in range(10)]
    assert 429 in codes


def test_firebase_user_can_file_complaints(client):
    h = fb_token()
    r = client.post("/complaints", json={"kind": "Other", "location": "Somewhere nearby"}, headers=h)
    assert r.status_code == 201
    assert len(client.get("/complaints/mine", headers=h).json()["complaints"]) == 1


def test_legacy_signup_closed_but_legacy_tokens_still_work(client, monkeypatch):
    monkeypatch.delenv("FIREBASE_PROJECT_ID")
    old = signup(client, email="old@example.com")                 # legacy account made before the switch
    monkeypatch.setenv("FIREBASE_PROJECT_ID", PID)
    assert client.get("/auth/me", headers=old).status_code == 200  # existing sessions keep working
    r = client.post("/auth/signup", json={"name": "Eve", "email": "v@example.com", "password": "longpassword"})
    assert r.status_code == 403                                    # can't pre-register someone else's email
