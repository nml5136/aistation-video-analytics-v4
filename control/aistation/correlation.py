"""Event-time joins of already persisted events. No frames, automatic control, or cross-camera identity inference."""

from __future__ import annotations

import json
from itertools import pairwise

from .assets import Correlation
from .common import canonical, check, now_ms, sha
from .journal import database


def mapping(db, scope, rule):
    revision = {}
    for port in rule.ports:
        row = db.execute(
            """SELECT d.revision,d.plan FROM desired w JOIN deployments d
             USING(tenant,test,graph,revision) WHERE w.target IN ('RUNNING','COMPLETED') AND
             d.status='ACCEPTED' AND d.tenant=? AND d.test=? AND d.graph=?""",
            (*scope, port.graph),
        ).fetchone()
        if not row:
            return None
        plan = json.loads(row["plan"])
        binding = next(
            (b for b in plan["bindings"] if b["source"] == port.source and b["id"] == port.binding), None
        )
        if not binding:
            return None
        if port.unit or port.state:
            root = next(n for n in plan["nodes"] if n["id"] == binding["root"])
            if port.unit and (
                root["op"] != "reading" or plan["points"][root["args"]["point"]]["unit"] != port.unit
            ):
                return None
            if port.state and root["op"] != "device":
                return None
        revision[port.graph] = row["revision"]
    return revision


def empty(revisions):
    return {"revisions": revisions, "sessions": {}, "watermark": -1, "values": {}, "late": 0}


def activate(home, db, scope, row, rule):
    live = mapping(db, scope, rule)
    check(live, "unknown, inactive or incompatible correlation port")
    with database(home / "events.db") as stream:
        start = stream.execute(
            "SELECT coalesce(max(cursor),0) FROM events WHERE tenant=? AND test=?", scope
        ).fetchone()[0]
    db.execute(
        "INSERT OR REPLACE INTO correlation_cursors VALUES(?,?,?,?,?,?)",
        (*scope, row["digest"], start, canonical(empty(live)), now_ms()),
    )


def consume(rule, state, row):
    if row["revision"] != state["revisions"].get(row["graph"]):
        return
    key = row["graph"] + "/" + row["source"]
    if key not in {p.graph + "/" + p.source for p in rule.ports}:
        return
    now = row["utc_ms"]
    parts = state["values"]
    session = state["sessions"].get(key)
    if row["kind"] == "stream":
        # Stream events have a synthetic session; never join an old window across an outage.
        parts.clear()
        state["sessions"].pop(key, None)
        return
    if session and session != row["session"]:
        parts.clear()
    state["sessions"][key] = row["session"]
    if not any(
        (row["graph"], row["source"], row["binding"]) == (p.graph, p.source, p.binding)
        for p in rule.ports
    ):
        return
    if now < state["watermark"] - rule.lateness_ms:
        state["late"] += 1
        return
    state["watermark"] = max(state["watermark"], now)
    for i, port in enumerate(rule.ports):
        if (row["graph"], row["source"], row["binding"]) != (port.graph, port.source, port.binding):
            continue
        pos = str(i)
        previous = parts.get(pos)
        if previous and previous["utc_ms"] > now:
            return
        if row["kind"] == "stale" and row["transition"] == "OPEN":
            parts.pop(pos, None)
            return
        if row["transition"] not in port.transitions:
            if row["transition"] in ("RECOVER", "INTERRUPTED", "INVALID"):
                parts.pop(pos, None)
            return
        body = json.loads(row["payload"])["body"]
        valid = True
        if port.state:
            valid = body.get("valid", True) is True and body.get("state") == port.state
        if port.unit:
            v = body.get("value")
            valid = (
                body.get("valid") is True
                and body.get("unit") == port.unit
                and type(v) in (float, int)
                and (v > port.above if port.above is not None else v < port.below)
            )
        if not valid:
            parts.pop(pos, None)
            return
        parts[pos] = {
            k: row[k]
            for k in ("id", "graph", "source", "session", "binding", "revision", "utc_ms", "cursor")
        }
        if len(parts) < len(rule.ports):
            return
        # Latest qualifying event on each port. One complete match consumes its inputs.
        values = [parts[str(j)] for j in range(len(parts))]
        times = [v["utc_ms"] for v in values]
        if max(times) - min(times) > rule.window_ms:
            return
        if rule.mode == "sequence" and any(a >= b for a, b in pairwise(times)):
            return
        parts.clear()
        return values


def correlate(home, batch=512):
    path = home / "control.db"
    with database(path) as db:
        keys = db.execute(
            """SELECT tenant,test,digest FROM assets WHERE kind='correlation' AND status='RELEASED'"""
        ).fetchall()
    backlog = False
    for entry in keys:
        key = tuple(entry)
        scope = key[:2]
        with database(path, write=True) as db:
            row = db.execute(
                """SELECT definition,offset,state FROM assets JOIN correlation_cursors USING(tenant,test,digest)
                WHERE tenant=? AND test=? AND digest=? AND status='RELEASED'""",
                key,
            ).fetchone()
            if row is None:
                continue
            check(sha(row["definition"]) == key[-1], "correlation definition drift")
            rule = Correlation.model_validate_json(row["definition"])
            revs = mapping(db, scope, rule)
            state = json.loads(row["state"])
            reset = state["revisions"] != revs
            if reset:
                state = empty(revs)
            with database(home / "events.db") as stream:
                events = stream.execute(
                    "SELECT * FROM events WHERE tenant=? AND test=? AND cursor>? ORDER BY cursor LIMIT ?",
                    (*scope, row["offset"], batch),
                ).fetchall()
            backlog |= len(events) == batch
            if not reset and not events:
                continue
            if revs:
                for ev in events:
                    matched = consume(rule, state, ev)
                    if not matched:
                        continue
                    record_id = sha(canonical([*key, [v["id"] for v in matched]]))
                    timestamp = max(v["utc_ms"] for v in matched)
                    body = {
                        "id": record_id,
                        "rule": rule.id,
                        "version": rule.version,
                        "digest": key[-1],
                        "code": rule.code,
                        "inputs": matched,
                        "utc_ms": timestamp,
                    }
                    db.execute(
                        "INSERT OR IGNORE INTO correlated(id,tenant,test,digest,body,utc_ms) VALUES(?,?,?,?,?,?)",
                        (record_id, *key, canonical(body), timestamp),
                    )
            db.execute(
                "UPDATE correlation_cursors SET offset=?,state=?,updated_ms=? WHERE tenant=? AND test=? AND digest=?",
                (events[-1]["cursor"] if events else row["offset"], canonical(state), now_ms(), *key),
            )
    return backlog


def results(home, tenant, test, after=0, limit=100):
    check(after >= 0 and 1 <= limit <= 500, "invalid correlation cursor")
    with database(home / "control.db") as db:
        rows = db.execute(
            "SELECT cursor,body FROM correlated WHERE tenant=? AND test=? AND cursor>? ORDER BY cursor LIMIT ?",
            (tenant, test, after, limit),
        ).fetchall()
        summary = db.execute(
            """SELECT a.id,a.version,c.offset,c.state FROM correlation_cursors c
           JOIN assets a USING(tenant,test,digest) WHERE a.tenant=? AND a.test=? AND a.status='RELEASED'""",
            (tenant, test),
        )
        return {
            "items": [json.loads(r["body"]) | {"cursor": r["cursor"]} for r in rows],
            "next": rows[-1]["cursor"] if rows else after,
            "rules": [
                {
                    "id": r["id"],
                    "version": r["version"],
                    "cursor": r["offset"],
                    "active": bool(json.loads(r["state"])["revisions"]),
                    "late": json.loads(r["state"])["late"],
                }
                for r in summary
            ],
        }
