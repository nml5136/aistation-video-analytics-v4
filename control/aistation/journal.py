"""Durable event offsets and evidence access, always scoped by tenant and environment."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .common import check, confined, identifier, now_ms

ROOT = Path(__file__).resolve().parents[2]


@contextlib.contextmanager
def database(path: Path, *, write=False):
    with contextlib.closing(sqlite3.connect(path, timeout=5, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=5000")
        if write:
            db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            if write:
                db.commit()
        except BaseException:
            if write:
                db.rollback()
            raise


def initialize(home: Path):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with database(home / "events.db") as db:
        db.executescript((ROOT / "contracts/store.sql").read_text())
        check(
            db.execute("SELECT version FROM storage_version WHERE name='ais-events'").fetchone()[0] == 1,
            "unsupported event schema",
        )


@dataclass(frozen=True)
class Scope:
    tenant: str
    test: bool
    graph: str

    def __post_init__(self):
        identifier(self.tenant)
        identifier(self.graph)

    @property
    def key(self):
        return (self.tenant, int(self.test), self.graph)

    @property
    def prefix(self):
        return Path(self.tenant) / ("test" if self.test else "live") / self.graph


def unpack(row):
    obj = json.loads(row["payload"])
    if row["clip_failure"]:
        obj["body"]["clip_error"] = row["clip_failure"]
    obj.update(
        cursor=row["cursor"],
        revision=row["revision"],
        graph=row["graph"],
        test=bool(row["test"]),
        evidence=bool(row["evidence"]),
        clip=bool(row["clip_ready"]),
        clip_status=(
            "READY"
            if row["clip_ready"]
            else (
                "FAILED"
                if obj.get("body", {}).get("clip_error")
                else (
                    "UNAVAILABLE"
                    if row["clip"] and now_ms() - row["stored_ms"] > 210000
                    else "PENDING"
                    if row["clip"]
                    else "NONE"
                )
            )
        ),
        stored_ms=row["stored_ms"],
    )
    return obj


def live_source(status, plan, source, session):
    if not status or status.get("target") != "RUNNING" or status.get("revision") != plan["revision"]:
        return False
    node = status.get("node") or {}
    if node.get("state") != "RUNNING" or node.get("revision") != plan["revision"]:
        return False
    metrics = node.get("metrics", {})
    stamp = metrics.get("analysis", {}).get("latest", {}).get(source, {}).get("stamp", {})
    if stamp.get("session") != session:
        return False
    camera = metrics.get("sources", {}).get(source)
    return bool(
        camera and not camera.get("offline", True) and camera.get("linked") and camera.get("nvdec")
    )


class Journal:
    def __init__(self, home: Path):
        self.home = home
        self.path = home / "events.db"

    def events(
        self,
        scope: Scope,
        after: int = 0,
        limit: int = 100,
        consumer: str | None = None,
        kind: str | None = None,
    ):
        check(1 <= limit <= 500 and after >= 0, "invalid event cursor or limit")
        with database(self.path) as db:
            if consumer:
                saved = db.execute(
                    "SELECT cursor FROM consumer_offsets WHERE tenant=? AND test=? AND graph=? AND consumer=?",
                    (*scope.key, identifier(consumer)),
                ).fetchone()
                after = max(after, saved[0] if saved else 0)
            sql = """SELECT e.*,EXISTS(SELECT 1 FROM clips c WHERE c.token=e.clip AND c.tenant=e.tenant
                     AND c.test=e.test AND c.graph=e.graph) AS clip_ready,
                     (SELECT reason FROM clip_failures f WHERE f.token=e.clip AND f.tenant=e.tenant
                     AND f.test=e.test AND f.graph=e.graph) AS clip_failure
                     FROM events e WHERE tenant=? AND test=? AND graph=? AND cursor>?"""
            params = [*scope.key, after]
            if kind:
                sql += " AND kind=?"
                params.append(identifier(kind))
            rows = db.execute(sql + " ORDER BY cursor LIMIT ?", (*params, limit)).fetchall()
            return {"items": [unpack(r) for r in rows], "next": rows[-1]["cursor"] if rows else after}

    def ack(self, scope: Scope, consumer: str, cursor: int):
        identifier(consumer)
        with database(self.path, write=True) as db:
            check(
                db.execute(
                    "SELECT 1 FROM events WHERE tenant=? AND test=? AND graph=? AND cursor=?",
                    (*scope.key, cursor),
                ).fetchone()
                is not None,
                "cursor not present in this graph",
            )
            row = db.execute(
                """INSERT INTO consumer_offsets VALUES(?,?,?,?,?,?)
              ON CONFLICT(tenant,test,graph,consumer) DO UPDATE SET
              cursor=max(cursor,excluded.cursor),updated_ms=excluded.updated_ms RETURNING cursor""",
                (*scope.key, consumer, cursor, now_ms()),
            ).fetchone()
            return {"consumer": consumer, "cursor": row[0]}

    def get(self, scope: Scope, event_id: str):
        with database(self.path) as db:
            return db.execute(
                "SELECT * FROM events WHERE tenant=? AND test=? AND graph=? AND id=?",
                (*scope.key, event_id),
            ).fetchone()

    def evidence(self, scope: Scope, event_id: str, clip: bool = False):
        row = self.get(scope, event_id)
        if not row:
            raise FileNotFoundError("event not found")
        name = row["evidence"]
        if clip:
            with database(self.path) as db:
                item = db.execute(
                    "SELECT path FROM clips WHERE tenant=? AND test=? AND graph=? AND token=?",
                    (*scope.key, row["clip"]),
                ).fetchone()
                name = item[0] if item else None
        if not name:
            raise FileNotFoundError("evidence unavailable")
        root = self.home / ("clips" if clip else "evidence") / scope.prefix
        return confined(root, str(self.home / name))

    def readings(self, scope: Scope, plan: dict, status=None):
        active = {x["id"]: x for x in plan.get("points", {}).values()}
        timeouts = {}
        nodes = {n["id"]: n for n in plan["nodes"]}
        for b in plan["bindings"]:
            if b["mode"] == "sample":
                point = nodes[b["root"]]["args"]["point"]
                timeouts[point] = (b.get("limits") or {}).get("stale_ms", max(3 * b["period_ms"], 3000))
        with database(self.path) as db:
            rows = db.execute(
                """SELECT l.point,l.utc_ms,l.calibration,last.payload AS last,last.revision AS revision,last.session AS session,good.payload AS good
                FROM last_reading l JOIN events last ON last.id=l.last_event
                LEFT JOIN events good ON good.id=l.good_event
                WHERE l.tenant=? AND l.test=? AND l.graph=? ORDER BY l.point""",
                scope.key,
            )
            result = []
            saved = {row["point"]: row for row in rows}
            for name, point in sorted(active.items()):
                row = saved.get(name)
                matched = bool(row and row["calibration"] == point["version"])
                recent = json.loads(row["last"]) if matched else None
                good = json.loads(row["good"]) if matched and row["good"] else None
                state = "GOOD"
                if name not in timeouts:
                    state = "UNSAMPLED"
                elif not matched or row["revision"] != plan["revision"]:
                    state = "UNKNOWN"
                elif plan["live"] and not live_source(status, plan, point["source"], row["session"]):
                    state = "OFFLINE"
                elif plan["live"] and not 0 <= now_ms() - row["utc_ms"] <= timeouts[name]:
                    state = "STALE"
                elif not recent["body"]["valid"]:
                    state = "INVALID"
                result.append(
                    {
                        "point": name,
                        "calibration": point["version"],
                        "status": state,
                        "last": recent,
                        "last_good": good,
                        "stale": state in ("STALE", "OFFLINE", "UNKNOWN", "UNSAMPLED"),
                        "current": recent["body"] if state == "GOOD" else None,
                    }
                )
            return result

    def trace(self, scope: Scope, after: int, limit: int):
        check(scope.test and 1 <= limit <= 200 and after >= 0, "trace disabled")
        with database(self.path) as db:
            rows = db.execute(
                "SELECT cursor,revision,frame,facts FROM trace WHERE tenant=? AND test=? AND graph=? AND cursor>? ORDER BY cursor LIMIT ?",
                (*scope.key, after, limit),
            )
            return [
                {
                    "cursor": row[0],
                    "revision": row[1],
                    "frame": json.loads(row[2]),
                    "facts": json.loads(row[3]),
                }
                for row in rows
            ]

    def request_review(self, scope: Scope, event_id: str, task: str):
        from .common import random_id

        row = self.get(scope, event_id)
        check(bool(row and row["evidence"]), "review requires event evidence")
        key = random_id()
        with database(self.path, write=True) as db:
            previous = db.execute(
                "SELECT id,status FROM review_jobs WHERE event_id=? AND task=? AND status IN ('READY','RETRY','RUNNING','DONE') ORDER BY updated_ms DESC LIMIT 1",
                (event_id, identifier(task)),
            ).fetchone()
            if previous:
                return {"job": previous["id"], "status": previous["status"]}
            db.execute(
                """INSERT INTO review_jobs(id,event_id,status,task,due_ms,updated_ms)
                          VALUES(?,?,'READY',?,?,?)""",
                (key, event_id, identifier(task), now_ms(), now_ms()),
            )
        return {"job": key, "status": "READY"}

    def reviews(self, scope: Scope, event_id: str):
        with database(self.path) as db:
            rows = db.execute(
                """SELECT j.id,j.status,j.attempts,j.task,j.result,j.error,j.updated_ms FROM review_jobs j
              JOIN events e ON j.event_id=e.id WHERE e.tenant=? AND e.test=? AND e.graph=? AND e.id=? ORDER BY j.updated_ms""",
                (*scope.key, event_id),
            )
            return [
                {**dict(row), "result": json.loads(row["result"]) if row["result"] else None}
                for row in rows
            ]
