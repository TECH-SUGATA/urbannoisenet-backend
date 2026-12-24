"""Tables for readings, zones and complaints, plus small database helpers."""
import math
import time

from fastapi import HTTPException

import db

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS zones (
      id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
      zone_type TEXT NOT NULL CHECK (zone_type IN ('industrial','commercial','residential','silence')),
      lat REAL NOT NULL, lng REAL NOT NULL, radius_m REAL NOT NULL,
      created_by INTEGER, created_at INTEGER NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS readings (
      id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL,
      lat REAL NOT NULL, lng REAL NOT NULL,
      level_db REAL NOT NULL, peak_db REAL, label TEXT NOT NULL, confidence REAL,
      calibrated INTEGER NOT NULL DEFAULT 0,
      zone_id INTEGER, limit_db REAL, exceeded INTEGER NOT NULL DEFAULT 0, delete_hash TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings (ts)",
    """CREATE TABLE IF NOT EXISTS complaints (
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
      kind TEXT NOT NULL, location TEXT NOT NULL, lat REAL, lng REAL,
      description TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'Received'
        CHECK (status IN ('Received','In review','Resolved','Rejected')),
      officer_note TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL)""",
]
_ready = False


async def q(sql: str, args=()):
    """Run a statement; turn database outages into a clean 503."""
    global _ready
    if not db.configured():
        raise HTTPException(503, "The database is not set up on the server yet.")
    try:
        if not _ready:
            for stmt in SCHEMA:
                await db.execute(stmt)
            try:   # databases created before delete tokens existed get the column added once
                await db.execute("ALTER TABLE readings ADD COLUMN delete_hash TEXT")
            except db.TursoError:
                pass   # already there
            _ready = True
        return await db.execute(sql, args)
    except db.TursoError:
        raise HTTPException(503, "The database is not reachable. Try again in a moment.")


def now() -> int:
    return int(time.time())


def haversine_m(lat1, lng1, lat2, lng2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lng2 - lng1) / 2) ** 2
    return 6371000.0 * 2 * math.asin(math.sqrt(a))


async def zone_at(lat: float, lng: float) -> dict | None:
    """The strictest zone (lowest night limit) that contains the point, or None."""
    from rules import ZONE_TYPES

    rows = await q("SELECT id, name, zone_type, lat, lng, radius_m FROM zones")
    inside = [z for z in rows if haversine_m(lat, lng, z["lat"], z["lng"]) <= z["radius_m"]]
    return min(inside, key=lambda z: ZONE_TYPES[z["zone_type"]][1]) if inside else None
