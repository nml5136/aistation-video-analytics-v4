import json
import sqlite3

import pytest
from aistation.auth import Principal, authorize, issue
from aistation.common import now_ms
from aistation.controller import Conflict, Controller
from aistation.journal import Journal, Scope, database, initialize
from aistation.schema import Graph
from conftest import frame

from tools.panel_fixture import graph as panel


class TestNode:
    """Private transport test double, no deployment or media processing."""

    __test__ = False

    def __init__(self):
        self.owned = {}
        self.renewals = 0

    def preview(self, scope, revision, expected, data, digest, in_place=False):
        return {"action": "POLICY" if expected else "START", "in_place": bool(expected)}

    def deploy(self, scope, revision, expected, data, digest, in_place=False):
        assert self.owned.get(scope, {}).get("revision", 0) == expected
        result = {
            "graph": scope.graph,
            "test": scope.test,
            "digest": digest,
            "revision": revision,
            "state": "RUNNING",
            "lease_until_ms": now_ms() + 90000,
            "detail": "",
            "metrics": {},
        }
        self.owned[scope] = result
        return result

    def inspect(self, scope):
        return self.owned.get(scope)

    def renew(self, scope, revision):
        assert self.owned[scope]["revision"] == revision
        self.owned[scope]["lease_until_ms"] = now_ms() + 90_000
        self.renewals += 1

    def stop(self, scope, revision):
        assert self.owned[scope]["revision"] == revision
        self.owned[scope]["state"] = "STOPPED"
        return self.owned[scope]

    def close(self):
        pass


def test_control_cas(home, scene):
    c = Controller(home, TestNode())
    spec = Graph.model_validate(scene)
    key = Scope("lab", True, "gate")
    assert c.apply("lab", spec, 0)["revision"] == 1
    with pytest.raises(Conflict):
        c.apply("lab", spec, 0)
    with pytest.raises(Conflict):
        c.stop(key, 2)
    spec.bindings[0].hold_ms = 5_000
    c.apply("lab", spec, 1)
    assert c.rollback(key, 1, 2)["revision"] == 3
    assert json.loads(c.version(key)["plan"])["bindings"][0]["hold_ms"] == 800
    c.stop(key, 3)
    assert c.status(key)["target"] == "STOPPED"
    assert len(c.history(key)) == 3


def test_point_immutability(home):
    c = Controller(home, TestNode())
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"
    c.apply("lab", Graph.model_validate(spec), 0)
    spec["points"][0]["scale"] = 0.1
    with pytest.raises(Conflict):
        c.apply("lab", Graph.model_validate(spec), 1)
    spec["points"][0]["version"] = "r2"
    c.apply("lab", Graph.model_validate(spec), 1)
    assert c.rollback(Scope("lab", True, "panel"), 1, 2)["revision"] == 3


def test_recovery_of_live_only(home, scene):
    node = TestNode()
    c = Controller(home, node)
    c.apply("lab", Graph.model_validate(scene), 0)
    scene["graph"] = "gate2"
    scene["sources"][0]["ref"] = "cam2"
    c.apply("lab", Graph.model_validate(scene), 0)
    live = Scope("lab", True, "gate2")
    node.owned[live]["lease_until_ms"] = now_ms() + 20000
    c.reconcile_once()
    assert node.renewals == 1
    node.owned.clear()
    new = Controller(home, node)
    new.reconcile_once()
    assert set(node.owned) == {live}
    assert new.status(Scope("lab", True, "gate"))["target"] == "INTERRUPTED"
    node.owned[live]["state"] = "EXPIRED"
    new.reconcile_once()
    assert node.owned[live]["revision"] == 2


def test_lost_response_and_offline_rollback(home, scene):
    c = Controller(home, TestNode())
    spec = Graph.model_validate(scene)
    key = Scope("lab", True, "gate")
    c.apply("lab", spec, 0)
    with database(c.db, write=True) as db:
        db.execute("DELETE FROM desired")
        db.execute("UPDATE deployments SET status='PREPARED'")
    with pytest.raises(Conflict):
        c.apply("lab", spec, 0)
    c.reconcile_once()
    assert c.status(key)["revision"] == 1
    source = home / "sources/lab/cam1.json"
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError):
        c.rollback(key, 1, 1)


def test_credentials_separate_namespace(home):
    p = Principal(tenant="lab", test=True, role="read")
    path = issue(home, "readonly", p)
    assert path.stat().st_mode & 0o077 == 0
    secret = path.read_text().strip()
    assert authorize(home, secret) == p
    assert authorize(home, "impostor") is None
    issue(home, "readonly", p, True)
    assert authorize(home, secret) is None
    assert authorize(home, path.read_text().strip()) == p


def add_event(home, scope, event_id, picture=None, ready=False):
    initialize(home)
    f = frame(1000)
    payload = {"id": event_id, "frame": f, "body": {"value": 0}}
    with database(home / "events.db", write=True) as db:
        row = db.execute(
            """INSERT INTO events(id,tenant,test,graph,revision,source,session,seq,pts_ms,utc_ms,
             binding,code,kind,transition,subject,payload,evidence,stored_ms) VALUES(?,?,?,?,1,'A','one',1,1000,1000,
             'entry','V01','alarm','OPEN','t1',?,?,?)""",
            (event_id, *scope.key, json.dumps(payload), picture, now_ms()),
        )
        if ready:
            db.execute(
                "INSERT INTO review_jobs(id,event_id,status,task,due_ms,updated_ms) VALUES(?,?,'READY','event',0,0)",
                (event_id + "-job", event_id),
            )
        return row.lastrowid


def test_live_reading_is_not_reused_after_offline_stop_or_new_revision(home):
    scope = Scope("lab", True, "panel")
    add_event(home, scope, "read-1")
    payload = {"body": {"valid": True, "value": 0.79}}
    with database(home / "events.db", write=True) as db:
        db.execute("UPDATE events SET payload=? WHERE id='read-1'", (json.dumps(payload),))
        db.execute(
            "INSERT INTO last_reading VALUES(?,?,?,?,?,?,?,?)",
            (*scope.key, "PI", "read-1", "read-1", now_ms(), "v1"),
        )
    plan = {
        "revision": 1,
        "live": True,
        "points": {"PI": {"id": "PI", "version": "v1", "source": "A"}},
        "bindings": [{"root": "dial", "mode": "sample", "period_ms": 1000}],
        "nodes": [{"id": "dial", "args": {"point": "PI"}}],
    }
    camera = {"offline": False, "linked": True, "nvdec": True}
    status = {
        "revision": 1,
        "target": "RUNNING",
        "node": {"revision": 1, "state": "RUNNING", "metrics": {"sources": {"A": camera}}},
    }

    def verify(state):
        row = Journal(home).readings(scope, plan, status)[0]
        assert row["status"] == state and row["last_good"] == payload
        assert bool(row["current"]) == (state == "GOOD")

    stamp = {"session": "one"}
    status["node"]["metrics"]["analysis"] = {"latest": {"A": {"stamp": stamp}}}
    verify("GOOD")
    stamp["session"] = "two"
    verify("OFFLINE")
    stamp["session"] = "one"
    camera["offline"] = True
    verify("OFFLINE")
    camera["offline"] = False
    status["target"] = "STOPPED"
    verify("OFFLINE")
    status["target"] = "RUNNING"
    with database(home / "events.db", write=True) as db:
        db.execute("UPDATE last_reading SET utc_ms=?", (now_ms() - 5000,))
    verify("STALE")
    plan["revision"] = 2
    verify("UNKNOWN")
    plan["bindings"] = []
    verify("UNSAMPLED")


def test_journal_offsets_and_scope(home):
    journal = Journal(home)
    a = Scope("alpha", True, "gate")
    b = Scope("beta", True, "gate")
    c = Scope("alpha", False, "gate")
    n = add_event(home, a, "evt-one")
    m = add_event(home, a, "evt-two")
    q = add_event(home, b, "evt-hidden")
    assert [r["id"] for r in journal.events(a)["items"]] == ["evt-one", "evt-two"]
    assert not journal.events(c)["items"]
    assert journal.get(a, "evt-hidden") is None
    assert journal.ack(a, "rx", n)["cursor"] == n
    assert journal.events(a, consumer="rx")["items"][0]["id"] == "evt-two"
    journal.ack(a, "rx", m)
    assert journal.ack(a, "rx", n)["cursor"] == m
    with pytest.raises(ValueError):
        journal.ack(a, "rx", q)
    with pytest.raises(ValueError):
        journal.trace(c, 0, 1)
    assert len(journal.events(a, consumer="another")["items"]) == 2
    with pytest.raises(sqlite3.IntegrityError):
        add_event(home, a, "evt-one")


def test_confinement(home):
    j = Journal(home)
    s = Scope("lab", True, "gate")
    root = home / "evidence" / s.prefix
    root.mkdir(parents=True)
    private = home / "secret"
    private.write_text("must not be served")
    (root / "bad.jpg").symlink_to(private)
    add_event(home, s, "evt-one", str(root / "bad.jpg"))
    with pytest.raises(ValueError):
        j.evidence(s, "evt-one")


def test_control_api(home, scene):
    import asyncio

    import httpx
    from aistation.api import app_for

    c = Controller(home, TestNode())
    p = Principal(tenant="lab", test=True, role="admin")

    def headers(identity, name):
        return {"Authorization": "Bearer " + issue(home, name, identity).read_text().strip()}

    admin = headers(p, "admin")
    read = headers(p.model_copy(update={"role": "read"}), "reader")
    live = headers(p.model_copy(update={"test": False}), "live")
    payload = {"graph": scene, "expected": 0}
    app = app_for(home, c, False)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        ):
            assert (await client.get("/v4/graphs")).status_code == 401
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.post("/v4/graphs", headers=read, json=payload)).status_code == 403
            assert (await client.post("/v4/graphs", headers=live, json=payload)).status_code == 403
            assert (await client.post("/v4/graphs", headers=admin, json=payload)).status_code == 200
            assert (await client.post("/v4/graphs", headers=admin, json=payload)).status_code == 409
            assert (await client.get("/v4/graphs", headers=live)).json() == []
            assert (await client.get("/v4/graphs/gate", headers=read)).json()["revision"] == 1
            scene["sources"][0]["uri"] = "rtsp://secret:password@127.0.0.1"
            response = await client.post("/v4/graphs", headers=admin, json=payload)
            assert response.status_code == 422 and "password" not in response.text
            assert (
                await client.post("/v4/graphs/gate/stop", headers=admin, json={"expected": 1})
            ).status_code == 200

    asyncio.run(exercise())
