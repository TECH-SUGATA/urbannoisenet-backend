"""Community features: noise map, recent events, zones, complaints, officer analytics."""
import hashlib
import hmac
import statistics
from collections import Counter, defaultdict

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, field_validator

import auth
import rules
from store import haversine_m, now, q

router = APIRouter()
CELL_DEG = 0.0025        # about 275 m
KINDS = ["Loud music / event", "Construction", "Traffic / horns", "Industrial", "Other"]


def _cell(lat: float, lng: float) -> tuple[int, int]:
    return round(lat / CELL_DEG), round(lng / CELL_DEG)


# ---------- readings: map and events ----------
@router.get("/map/cells", tags=["map"])
async def map_cells(
    min_lat: float = Query(..., ge=-90, le=90), max_lat: float = Query(..., ge=-90, le=90),
    min_lng: float = Query(..., ge=-180, le=180), max_lng: float = Query(..., ge=-180, le=180),
    hours: int = Query(24, ge=1, le=168),
):
    """Anonymous readings grouped into ~275 m cells. Uses the median so one bad phone cannot skew a cell."""
    if max_lat < min_lat or max_lng < min_lng or (max_lat - min_lat) > 2 or (max_lng - min_lng) > 2:
        raise HTTPException(422, "Ask for a smaller map area (up to 2 degrees wide).")
    rows = await q(
        "SELECT lat, lng, level_db, label FROM readings WHERE ts >= ? AND lat BETWEEN ? AND ? "
        "AND lng BETWEEN ? AND ? LIMIT 5000",
        [now() - hours * 3600, min_lat, max_lat, min_lng, max_lng],
    )
    groups = defaultdict(list)
    for r in rows:
        groups[_cell(r["lat"], r["lng"])].append(r)
    cells = []
    for (i, j), rs in groups.items():
        levels = [r["level_db"] for r in rs]
        cells.append({
            "lat": round(i * CELL_DEG, 5), "lng": round(j * CELL_DEG, 5), "n": len(rs),
            "median_db": round(statistics.median(levels), 1), "max_db": round(max(levels), 1),
            "top_label": Counter(r["label"] for r in rs).most_common(1)[0][0],
        })
    return {"hours": hours, "cells": cells, "note": "Estimates from uncalibrated phones; treat as indicative."}


@router.get("/events", tags=["map"])
async def events(limit: int = Query(10, ge=1, le=50)):
    rows = await q(
        "SELECT r.id, r.ts, r.label, r.level_db, r.exceeded, r.limit_db, z.name AS zone "
        "FROM readings r LEFT JOIN zones z ON z.id = r.zone_id ORDER BY r.ts DESC, r.id DESC LIMIT ?", [limit])
    return {"events": [{"id": r["id"], "ts": r["ts"], "label": r["label"], "db": r["level_db"], "zone": r["zone"],
                        "limit_db": r["limit_db"], "exceeded": bool(r["exceeded"])} for r in rows]}


@router.delete("/readings/{rid}", tags=["map"])
async def delete_reading(rid: int, x_reading_token: str | None = Header(None), authorization: str | None = Header(None)):
    """Delete one reading. Allowed for the device that shared it (private token) and for officers."""
    rows = await q("SELECT id, delete_hash FROM readings WHERE id = ?", [rid])
    if not rows:
        raise HTTPException(404, "That reading is already gone.")
    user = await auth.user_from_header(authorization) if authorization else None
    owner = bool(x_reading_token and rows[0]["delete_hash"] and hmac.compare_digest(
        hashlib.sha256(x_reading_token.encode()).hexdigest(), rows[0]["delete_hash"]))
    if not (owner or (user and user["role"] == "officer")):
        raise HTTPException(403, "Only the person who shared this reading, or an officer, can delete it.")
    await q("DELETE FROM readings WHERE id = ?", [rid])
    return {"deleted": rid}


@router.delete("/readings", tags=["map"])
async def delete_all_readings(_: dict = Depends(auth.require_officer)):
    """Officer only: remove every shared reading (for example to clear test data)."""
    n = (await q("SELECT COUNT(*) AS n FROM readings"))[0]["n"]
    await q("DELETE FROM readings")
    return {"deleted": n}


# ---------- zones ----------
class ZoneIn(BaseModel):
    name: str
    zone_type: str
    lat: float
    lng: float
    radius_m: float

    @field_validator("name")
    @classmethod
    def _n(cls, v):
        v = v.strip()
        if not 1 <= len(v) <= 80:
            raise ValueError("Enter a zone name (up to 80 characters)")
        return v

    @field_validator("zone_type")
    @classmethod
    def _t(cls, v):
        if v not in rules.ZONE_TYPES:
            raise ValueError("Zone type must be one of: " + ", ".join(rules.ZONE_TYPES))
        return v

    @field_validator("lat")
    @classmethod
    def _lat(cls, v):
        if not -90 <= v <= 90:
            raise ValueError("Latitude must be between -90 and 90")
        return v

    @field_validator("lng")
    @classmethod
    def _lng(cls, v):
        if not -180 <= v <= 180:
            raise ValueError("Longitude must be between -180 and 180")
        return v

    @field_validator("radius_m")
    @classmethod
    def _r(cls, v):
        if not 20 <= v <= 5000:
            raise ValueError("Radius must be between 20 and 5000 metres")
        return v


@router.get("/zones/limits", tags=["zones"])
async def zone_limits():
    return {"source": "Noise Pollution (Regulation and Control) Rules, 2000 (Schedule III). Verify current notification.",
            "day": "06:00-22:00", "night": "22:00-06:00",
            "limits": {k: {"day_db": d, "night_db": n} for k, (d, n) in rules.ZONE_TYPES.items()}}


@router.get("/zones", tags=["zones"])
async def list_zones():
    rows = await q("SELECT id, name, zone_type, lat, lng, radius_m FROM zones ORDER BY id")
    t = now()
    return {"zones": [{**z, "limit_db_now": rules.limit_for(z["zone_type"], t)} for z in rows]}


@router.post("/zones", status_code=201, tags=["zones"])
async def create_zone(body: ZoneIn, officer: dict = Depends(auth.require_officer)):
    await q("INSERT INTO zones (name, zone_type, lat, lng, radius_m, created_by, created_at) VALUES (?,?,?,?,?,?,?)",
            [body.name, body.zone_type, body.lat, body.lng, body.radius_m, officer["id"], now()])
    row = (await q("SELECT id, name, zone_type, lat, lng, radius_m FROM zones ORDER BY id DESC LIMIT 1"))[0]
    return row


@router.delete("/zones/{zone_id}", tags=["zones"])
async def delete_zone(zone_id: int, _: dict = Depends(auth.require_officer)):
    if not await q("SELECT id FROM zones WHERE id = ?", [zone_id]):
        raise HTTPException(404, "Zone not found.")
    await q("UPDATE readings SET zone_id = NULL WHERE zone_id = ?", [zone_id])
    await q("DELETE FROM zones WHERE id = ?", [zone_id])
    return {"deleted": zone_id}


# ---------- complaints ----------
class ComplaintIn(BaseModel):
    kind: str
    location: str
    description: str = ""
    lat: float | None = None
    lng: float | None = None

    @field_validator("kind")
    @classmethod
    def _k(cls, v):
        if v not in KINDS:
            raise ValueError("Pick a complaint type from the list")
        return v

    @field_validator("location")
    @classmethod
    def _l(cls, v):
        v = v.strip()
        if not 3 <= len(v) <= 200:
            raise ValueError("Describe the location (3 to 200 characters)")
        return v

    @field_validator("description")
    @classmethod
    def _d(cls, v):
        v = v.strip()
        if len(v) > 1000:
            raise ValueError("Keep the description under 1000 characters")
        return v


class ComplaintUpdate(BaseModel):
    status: str
    officer_note: str = ""

    @field_validator("status")
    @classmethod
    def _s(cls, v):
        if v not in ("Received", "In review", "Resolved", "Rejected"):
            raise ValueError("Status must be Received, In review, Resolved or Rejected")
        return v

    @field_validator("officer_note")
    @classmethod
    def _o(cls, v):
        v = v.strip()
        if len(v) > 500:
            raise ValueError("Keep the note under 500 characters")
        return v


def _complaint(r: dict) -> dict:
    return {"id": r["id"], "ref": f"UNC-{r['id']:05d}", "kind": r["kind"], "location": r["location"],
            "description": r["description"], "status": r["status"], "officer_note": r["officer_note"],
            "created_at": r["created_at"], "updated_at": r["updated_at"], **({"by": r["name"]} if "name" in r else {})}


@router.post("/complaints", status_code=201, tags=["complaints"])
async def create_complaint(body: ComplaintIn, user: dict = Depends(auth.require_user)):
    recent = await q("SELECT COUNT(*) AS n FROM complaints WHERE user_id = ? AND created_at >= ?", [user["id"], now() - 3600])
    if recent[0]["n"] >= 10:
        raise HTTPException(429, "You have filed many complaints in the last hour. Try again later.")
    t = now()
    await q("INSERT INTO complaints (user_id, kind, location, lat, lng, description, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            [user["id"], body.kind, body.location, body.lat, body.lng, body.description, t, t])
    row = (await q("SELECT * FROM complaints WHERE user_id = ? ORDER BY id DESC LIMIT 1", [user["id"]]))[0]
    return _complaint(row)


@router.get("/complaints/mine", tags=["complaints"])
async def my_complaints(user: dict = Depends(auth.require_user)):
    rows = await q("SELECT * FROM complaints WHERE user_id = ? ORDER BY id DESC LIMIT 100", [user["id"]])
    return {"complaints": [_complaint(r) for r in rows]}


@router.get("/complaints", tags=["complaints"])
async def all_complaints(status: str | None = None, limit: int = Query(100, ge=1, le=300),
                         _: dict = Depends(auth.require_officer)):
    sql = "SELECT c.*, u.name FROM complaints c JOIN users u ON u.id = c.user_id"
    args: list = []
    if status:
        sql += " WHERE c.status = ?"
        args.append(status)
    rows = await q(sql + " ORDER BY c.id DESC LIMIT ?", args + [limit])
    return {"complaints": [_complaint(r) for r in rows]}


@router.patch("/complaints/{cid}", tags=["complaints"])
async def update_complaint(cid: int, body: ComplaintUpdate, _: dict = Depends(auth.require_officer)):
    if not await q("SELECT id FROM complaints WHERE id = ?", [cid]):
        raise HTTPException(404, "Complaint not found.")
    await q("UPDATE complaints SET status = ?, officer_note = ?, updated_at = ? WHERE id = ?",
            [body.status, body.officer_note, now(), cid])
    return _complaint((await q("SELECT * FROM complaints WHERE id = ?", [cid]))[0])


# ---------- officer analytics ----------
@router.get("/analytics", tags=["analytics"])
async def analytics(days: int = Query(7, ge=1, le=90), _: dict = Depends(auth.require_officer)):
    since = now() - days * 86400
    rows = await q("SELECT r.ts, r.level_db, r.label, r.exceeded, r.zone_id, z.name AS zone "
                   "FROM readings r LEFT JOIN zones z ON z.id = r.zone_id WHERE r.ts >= ? LIMIT 20000", [since])
    by_zone, hours = defaultdict(list), defaultdict(list)
    for r in rows:
        by_zone[r["zone"] or "Outside zones"].append(r)
        hours[((r["ts"] + 19800) // 3600) % 24].append(r["level_db"])
    zones = sorted(({"zone": k, "readings": len(v), "avg_db": round(sum(x["level_db"] for x in v) / len(v), 1),
                     "max_db": round(max(x["level_db"] for x in v), 1), "exceedances": sum(x["exceeded"] for x in v)}
                    for k, v in by_zone.items()), key=lambda z: -z["exceedances"])
    status = await q("SELECT status, COUNT(*) AS n FROM complaints GROUP BY status")
    return {
        "days": days, "readings": len(rows), "exceedances": sum(r["exceeded"] for r in rows),
        "zones": zones,
        "top_sounds": [{"label": k, "count": n} for k, n in Counter(r["label"] for r in rows).most_common(5)],
        "hourly_avg_db_ist": [{"hour": h, "avg_db": round(sum(v) / len(v), 1), "n": len(v)} for h, v in sorted(hours.items())],
        "complaints": {s["status"]: s["n"] for s in status},
    }
